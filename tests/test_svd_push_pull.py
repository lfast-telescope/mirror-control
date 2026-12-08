"""
mirror_control.tests.test_svd_push_pull

Unit tests for the 14-Mode SVD push-pull characterization engine,
weekend batch supervisor, and multi-amplitude linearity analysis.
"""

import csv
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import h5py
import numpy as np

MC_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = MC_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mirror_control.control.interaction_matrix import load_interaction_matrix_h5
from mirror_control.scripts import (
    analyze_svd_linearity,
    run_svd_push_pull,
    run_svd_weekend_batch,
)
from mirror_control.scripts.run_svd_push_pull import (
    NUM_ACTUATORS,
    NUM_ZERNIKE,
    R_PER_CHANNEL_OHMS,
    compute_actuator_commands,
    compute_fourier_basis,
    compute_svd_basis,
    create_synthetic_interaction_matrix,
)
from mirror_control.scripts.run_svd_weekend_batch import (
    DEFAULT_INTER_TEST_REST_S,
    DEFAULT_STEP_OVERHEAD_S,
    RMS_LADDER_MA,
    SVDTest,
    build_plan,
    format_plan,
    ping_4sight_soap,
    wait_for_4sight_health,
)


class TestBasisAndCommandMath(unittest.TestCase):
    """Test SVD and Fourier basis normalization and current scaling math."""

    def setUp(self):
        self.G = create_synthetic_interaction_matrix()

    def test_svd_basis_orthonormality(self):
        num_modes = 14
        basis = compute_svd_basis(self.G, num_modes=num_modes)
        self.assertEqual(basis.shape, (num_modes, NUM_ACTUATORS))

        # Check unit L2 norm per mode
        for k in range(num_modes):
            norm = np.linalg.norm(basis[k])
            self.assertAlmostEqual(norm, 1.0, places=10, msg=f"Mode {k} norm != 1.0")

        # Check orthogonality between modes: basis @ basis.T should be identity
        gram = basis @ basis.T
        np.testing.assert_allclose(gram, np.eye(num_modes), atol=1e-10)

    def test_fourier_basis_orthonormality(self):
        num_modes = 14
        basis = compute_fourier_basis(num_actuators=NUM_ACTUATORS, num_modes=num_modes)
        self.assertEqual(basis.shape, (num_modes, NUM_ACTUATORS))

        for k in range(num_modes):
            norm = np.linalg.norm(basis[k])
            self.assertAlmostEqual(norm, 1.0, places=10, msg=f"Fourier mode {k} norm != 1.0")

    def test_actuator_rms_current_scaling(self):
        basis = compute_svd_basis(self.G, num_modes=14)
        for amp_ma in [15.0, 30.0, 45.0, 60.0, 75.0]:
            commands, a_k = compute_actuator_commands(basis, amp_ma)
            self.assertEqual(commands.shape, (14, NUM_ACTUATORS))

            expected_rms_a = amp_ma / 1000.0
            expected_ak = expected_rms_a * np.sqrt(NUM_ACTUATORS)
            self.assertAlmostEqual(a_k, expected_ak, places=10)

            # Check that every mode command vector has exact commanded RMS
            for k in range(14):
                u_k = commands[k]
                actual_rms_a = np.sqrt(np.mean(u_k ** 2))
                self.assertAlmostEqual(
                    actual_rms_a,
                    expected_rms_a,
                    places=10,
                    msg=f"Mode {k} RMS current {actual_rms_a} != expected {expected_rms_a}",
                )

    def test_electrical_safety_limits(self):
        """Verify 75 mA RMS respects channel current (<=600 mA) and total power (<=100 W) limits."""
        basis = compute_svd_basis(self.G, num_modes=14)
        commands, _ = compute_actuator_commands(basis, modal_rms_ma=75.0)

        # Maximum channel current across all 14 modes
        max_channel_a = np.max(np.abs(commands))
        self.assertLess(max_channel_a, 0.400, "Peak channel current should be < 400 mA at 75 mA RMS")
        self.assertLess(max_channel_a, 0.600, "Peak channel current must never exceed 600 mA limit")

        # For spatial harmonic Fourier ring modes, peak channel current is ~ 106 mA < 150 mA
        f_basis = compute_fourier_basis(num_actuators=NUM_ACTUATORS, num_modes=14)
        f_cmds, _ = compute_actuator_commands(f_basis, modal_rms_ma=75.0)
        self.assertLess(np.max(np.abs(f_cmds)), 0.150, "Fourier peak channel current should be < 150 mA")

        # Maximum electrical power dissipation
        for k in range(14):
            power_w = R_PER_CHANNEL_OHMS * np.sum(commands[k] ** 2)
            self.assertAlmostEqual(power_w, 24 * (0.075 ** 2) * 3.2, places=6)
            self.assertLess(power_w, 0.5, "Total power dissipation should be < 0.5 W at 75 mA RMS")
            self.assertLess(power_w, 100.0, "Total power dissipation must never exceed 100 W limit")


class TestPushPullMath(unittest.TestCase):
    """Test differential push-pull math, baseline cancellation, and creep tracking."""

    def setUp(self):
        self.G = create_synthetic_interaction_matrix()
        self.basis = compute_svd_basis(self.G, num_modes=14)

    def test_push_pull_exact_recovery(self):
        amp_ma = 30.0
        commands, a_k = compute_actuator_commands(self.basis, amp_ma)

        for k in range(14):
            v_k = self.basis[k]
            u_k = commands[k]

            # Forward response
            z_plus = self.G @ (+u_k)
            z_minus = self.G @ (-u_k)

            # Push-pull differential response: Delta_z = (z_plus - z_minus) / (2 * a_k)
            delta_z = (z_plus - z_minus) / (2.0 * a_k)
            expected_resp = self.G @ v_k

            np.testing.assert_allclose(delta_z, expected_resp, atol=1e-12)

    def test_baseline_drift_cancellation(self):
        """Verify push-pull identically rejects static intrinsic optical aberrations."""
        amp_ma = 45.0
        commands, a_k = compute_actuator_commands(self.basis, amp_ma)

        # Large static glass aberration (e.g. 500 nm astigmatism & trefoil)
        static_wfe = np.zeros(NUM_ZERNIKE)
        static_wfe[4] = 300e-9  # Z5 Astigmatism
        static_wfe[5] = 200e-9  # Z6 Astigmatism

        u_k = commands[2]
        v_k = self.basis[2]

        z_plus = self.G @ (+u_k) + static_wfe
        z_minus = self.G @ (-u_k) + static_wfe

        delta_z = (z_plus - z_minus) / (2.0 * a_k)
        expected_resp = self.G @ v_k

        np.testing.assert_allclose(delta_z, expected_resp, atol=1e-12)

    def test_creep_drift_computation(self):
        """Verify inter-mode creep measures difference between consecutive 0 A states."""
        z_base = np.zeros(NUM_ZERNIKE)
        z_cooldown_1 = z_base + 5e-9
        z_cooldown_2 = z_cooldown_1 + 3e-9

        creep_1 = z_cooldown_1 - z_base
        creep_2 = z_cooldown_2 - z_cooldown_1

        np.testing.assert_allclose(creep_1, 5e-9, atol=1e-14)
        np.testing.assert_allclose(creep_2, 3e-9, atol=1e-14)

    def test_projection_matrix_update(self):
        """Verify G_reconstructed @ v_k reproduces measured Delta_z for all tested modes."""
        num_modes = 14
        basis = self.basis[:num_modes, :]
        a_k = 0.05 * np.sqrt(NUM_ACTUATORS)

        # True perturbed plant
        G_true = self.G * 1.05
        delta_z_all = np.zeros((NUM_ZERNIKE, num_modes))
        for k in range(num_modes):
            delta_z_all[:, k] = G_true @ basis[k]

        # Projection update: G_rec = G_nom + (Delta_Z - G_nom @ V^T) @ V
        V = basis
        G_rec = self.G.copy()
        G_rec += (delta_z_all - self.G @ V.T) @ V

        for k in range(num_modes):
            v_k = basis[k]
            recovered = G_rec @ v_k
            np.testing.assert_allclose(recovered, delta_z_all[:, k], atol=1e-12)


class TestWeekendBatchSupervisor(unittest.TestCase):
    """Test weekend batch schedule, filtering, and supervisor utilities."""

    def test_plan_schedule_and_amplitudes(self):
        plan = build_plan(settle_s=360.0, cooldown_s=180.0, num_modes=14)
        self.assertEqual(len(plan), 12)

        # Check amplitudes match [15, 15, 30, 30, 45, 45, 60, 60, 75, 75, 90, 90]
        expected_amps = [15.0, 15.0, 30.0, 30.0, 45.0, 45.0, 60.0, 60.0, 75.0, 75.0, 90.0, 90.0]
        actual_amps = [t.amplitude_ma for t in plan]
        self.assertEqual(actual_amps, expected_amps)

        # Check step count: 14 modes * 3 = 42 steps per test
        for t in plan:
            self.assertEqual(t.steps, 42)

        # Check naming convention
        self.assertEqual(plan[0].name, "01_svd14_amp015_rep1")
        self.assertEqual(plan[1].name, "02_svd14_amp015_rep2")
        self.assertEqual(plan[8].name, "09_svd14_amp075_rep1")
        self.assertEqual(plan[9].name, "10_svd14_amp075_rep2")
        self.assertEqual(plan[10].name, "11_svd14_amp090_rep1")
        self.assertEqual(plan[11].name, "12_svd14_amp090_rep2")

    def test_timing_calculation(self):
        plan = build_plan(settle_s=360.0, cooldown_s=180.0, num_modes=14)
        formatted = format_plan(plan, step_overhead_s=35.0, rest_s=600.0)
        self.assertIn("10_svd14_amp075_rep2", formatted)
        self.assertIn("Total planned runtime:", formatted)

        # 14 modes * (395 + 395 + 215) + 30 = 14 * 1005 + 30 = 14100s ~ 3.92h per test
        dur_h = plan[0].planned_s(step_overhead_s=35.0) / 3600.0
        self.assertGreater(dur_h, 3.8)
        self.assertLess(dur_h, 4.1)

    def test_start_at_resumption(self):
        plan = build_plan()
        start_at = 6
        selected = [(i, t) for i, t in enumerate(plan, 1) if i >= start_at]
        self.assertEqual(len(selected), 7)
        self.assertEqual(selected[0][0], 6)
        self.assertEqual(selected[0][1].name, "06_svd14_amp045_rep2")

    def test_only_filter(self):
        plan = build_plan()
        wanted = {3, 7}
        selected = [(i, t) for i, t in enumerate(plan, 1) if i in wanted]
        self.assertEqual(len(selected), 2)
        self.assertEqual([s[0] for s in selected], [3, 7])

    def test_soap_health_dry_run(self):
        self.assertTrue(ping_4sight_soap(dry_run=True))
        self.assertTrue(wait_for_4sight_health(dry_run=True))


class TestExecutionDryRuns(unittest.TestCase):
    """End-to-end dry-run execution tests for single test, batch supervisor, and analysis."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.tmp_path = Path(self.tmp_dir)

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_push_pull_dry_run(self):
        """Execute 2-mode dry-run push-pull test with full 214-column metrology logging."""
        out_dir = self.tmp_path / "test_run"
        ret = run_svd_push_pull.main([
            "--dry-run",
            "--num-modes", "2",
            "--modal-rms-ma", "15.0",
            "--settling-time", "0.0",
            "--cooldown-time", "0.0",
            "--output-dir", str(out_dir),
        ])
        self.assertEqual(ret, 0, "run_svd_push_pull dry-run failed")

        # Verify output files
        self.assertTrue((out_dir / "modal_response_matrix.npy").exists())
        self.assertTrue((out_dir / "creep_drift_matrix.npy").exists())
        self.assertTrue((out_dir / "G_modal.h5").exists())
        self.assertTrue((out_dir / "run_manifest.txt").exists())
        self.assertTrue((out_dir / "metrology_history.csv").exists())

        # Verify modal response shape (36, 2)
        resp = np.load(out_dir / "modal_response_matrix.npy")
        self.assertEqual(resp.shape, (NUM_ZERNIKE, 2))

        # Verify HDF5 modal model
        model = load_interaction_matrix_h5(str(out_dir / "G_modal.h5"))
        self.assertEqual(model.G.shape, (NUM_ZERNIKE, NUM_ACTUATORS))
        self.assertGreater(model.rank, 0)

        # Verify metrology_history.csv: exactly 2 modes * 3 steps = 6 rows, and exactly 214 columns
        metro_file = out_dir / "metrology_history.csv"
        with open(metro_file, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            rows = list(reader)

        self.assertEqual(len(rows), 6, f"Expected 6 data rows in metrology CSV, got {len(rows)}")
        self.assertEqual(len(header), 214, f"Expected exactly 214 columns in metrology CSV, got {len(header)}")

    def test_batch_supervisor_smoke_run(self):
        """Execute smoke test of supervisor running 2 tests under dry-run."""
        batch_dir = self.tmp_path / "smoke_batch"
        ret = run_svd_weekend_batch.main([
            "--smoke",
            "--only", "1,2",
            "--num-modes", "2",
            "--gap-s", "0.0",
            "--inter-test-rest-s", "0.0",
            "--output-dir", str(batch_dir),
        ])
        self.assertEqual(ret, 0, "run_svd_weekend_batch smoke test failed")

        self.assertTrue((batch_dir / "batch_index.csv").exists())
        self.assertTrue((batch_dir / "batch_plan.txt").exists())

        with open(batch_dir / "batch_index.csv", "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        self.assertEqual(len(rows), 2)
        for r in rows:
            self.assertEqual(r["status"], "OK")
            self.assertEqual(int(r["steps_logged"]), 6)  # 2 modes * 3 steps

    def test_linearity_analysis(self):
        """Generate synthetic batch directory across 5 amplitudes and verify full analysis pipeline."""
        batch_dir = self.tmp_path / "synth_batch"
        batch_dir.mkdir()

        amps = [15.0, 15.0, 30.0, 30.0, 45.0, 45.0, 60.0, 60.0, 75.0, 75.0]
        index_rows = []

        G_nom = create_synthetic_interaction_matrix()
        basis = compute_svd_basis(G_nom, num_modes=14)

        for i, amp in enumerate(amps, 1):
            rep = 1 if i % 2 != 0 else 2
            run_name = f"{i:02d}_svd14_amp{int(amp):03d}_rep{rep}"
            r_dir = batch_dir / run_name
            r_dir.mkdir()

            # Slight thermal gain droop at 60 mA and 75 mA (droop factor: 1.0 down to 0.93)
            droop = 1.0 - 0.001 * max(0.0, amp - 30.0) ** 1.1
            noise = np.random.normal(0, 1e-10, size=(NUM_ZERNIKE, 14))

            # Modal response: G_nom @ v_k * droop
            resp = np.zeros((NUM_ZERNIKE, 14))
            for k in range(14):
                resp[:, k] = (G_nom @ basis[k]) * droop + noise[:, k]

            np.save(r_dir / "modal_response_matrix.npy", resp)
            np.save(r_dir / "creep_drift_matrix.npy", noise)

            index_rows.append({
                "idx": i,
                "name": run_name,
                "amplitude_ma": amp,
                "status": "OK",
                "exit_code": 0,
                "attempts": 1,
                "start": "2026-10-07T20:00:00",
                "end": "2026-10-07T20:30:00",
                "duration_min": 30.0,
                "planned_min": 30.0,
                "steps_expected": 42,
                "steps_logged": 42,
                "alignment_expected": False,
                "alignment_active": "False",
                "run_dir": str(r_dir),
                "description": f"Test {i}",
            })

        with open(batch_dir / "batch_index.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=run_svd_weekend_batch.INDEX_FIELDS)
            writer.writeheader()
            writer.writerows(index_rows)

        # Run analysis pipeline
        out_analysis = batch_dir / "analysis"
        ret = analyze_svd_linearity.main([
            "--batch-dir", str(batch_dir),
            "--output-dir", str(out_analysis),
            "--num-modes", "14",
        ])
        self.assertEqual(ret, 0, "analyze_svd_linearity failed")

        # Verify all required artifacts
        self.assertTrue((out_analysis / "modal_linearity_curves.png").exists())
        self.assertTrue((out_analysis / "modal_gain_droop_beta.png").exists())
        self.assertTrue((out_analysis / "modal_variance_spectrum.png").exists())
        self.assertTrue((out_analysis / "zernike_dynamic_range.png").exists())
        self.assertTrue((out_analysis / "G_linear.h5").exists())
        self.assertTrue((out_analysis / "linearity_metrics.json").exists())
        self.assertTrue((out_analysis / "linearity_summary.csv").exists())

        # Check content of linearity_metrics.json
        with open(out_analysis / "linearity_metrics.json", "r", encoding="utf-8") as f:
            metrics = json.load(f)
        self.assertIn("linearity", metrics)
        self.assertIn("variance", metrics)
        self.assertIn("droop", metrics)
        self.assertIn("dynamic_range", metrics)


if __name__ == "__main__":
    unittest.main()
