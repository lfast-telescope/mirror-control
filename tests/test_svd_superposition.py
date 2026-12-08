"""
Unit tests for mirror_control.scripts.run_svd_superposition and run_72h_weekend_suite.
"""

import json
from pathlib import Path
import h5py
import numpy as np
import pytest

from mirror_control.scripts.run_svd_push_pull import (
    NUM_ACTUATORS,
    NUM_ZERNIKE,
    compute_svd_basis,
    create_synthetic_interaction_matrix,
)
from mirror_control.scripts.run_svd_superposition import (
    build_command_vectors,
    compute_azimuthal_asymmetry,
    compute_surface_rms,
    parse_args,
    remove_low_order,
    main as run_superposition_main,
)
from mirror_control.scripts.run_72h_weekend_suite import (
    build_72h_plan,
    format_plan_table,
)


class TestSuperpositionMath:
    def test_remove_low_order(self):
        """Verify that piston, tip, tilt, and focus are cleanly subtracted."""
        ny, nx = 100, 100
        y, x = np.mgrid[:ny, :nx]
        xc, yc = 50.0, 50.0
        r_max = 40.0
        xn = (x - xc) / r_max
        yn = (y - yc) / r_max
        r2 = xn ** 2 + yn ** 2

        mask = r2 <= 1.0
        surface = np.full((ny, nx), np.nan)

        pure_low = 10.0 + 20.0 * xn + 30.0 * yn + 40.0 * (2.0 * r2 - 1.0)
        astig = 50.0 * (xn ** 2 - yn ** 2)

        surface[mask] = pure_low[mask] + astig[mask]
        cleaned = remove_low_order(surface)

        astig_zero_mean = astig[mask] - np.mean(astig[mask])
        np.testing.assert_allclose(cleaned[mask], astig_zero_mean, atol=1e-6)

    def test_azimuthal_asymmetry_metric(self):
        """Verify azimuthal asymmetry index detects asymmetric distortion."""
        ny, nx = 100, 100
        y, x = np.mgrid[:ny, :nx]
        xc, yc = 50.0, 50.0
        r = np.sqrt((x - xc) ** 2 + (y - yc) ** 2) / 40.0
        theta = np.arctan2(y - yc, x - xc)
        mask = r <= 1.0

        surf_sym = np.full((ny, nx), np.nan)
        surf_sym[mask] = np.cos(2 * theta[mask])
        asym_sym = compute_azimuthal_asymmetry(surf_sym, target_m=2)
        assert asym_sym < 0.05

        surf_asym = np.full((ny, nx), np.nan)
        surf_asym[mask] = np.cos(2 * theta[mask]) + 1.5 * np.cos(theta[mask])
        asym_distorted = compute_azimuthal_asymmetry(surf_asym, target_m=2)
        assert asym_distorted > 0.40

    def test_pairwise_command_vector_scaling(self):
        """Verify vector scaling maintains commanded RMS across modes and combinations."""
        G_nom = create_synthetic_interaction_matrix()
        basis = compute_svd_basis(G_nom, num_modes=NUM_ACTUATORS)

        args = parse_args(["--mode-a", "1", "--mode-b", "2", "--modal-rms-ma", "15.0"])
        cmds = build_command_vectors(basis, args)

        target_rms = 0.015
        assert np.isclose(np.sqrt(np.mean(cmds["A"] ** 2)), target_rms, rtol=1e-4)
        assert np.isclose(np.sqrt(np.mean(cmds["B"] ** 2)), target_rms, rtol=1e-4)
        assert np.isclose(np.sqrt(np.mean(cmds["comb"] ** 2)), target_rms, rtol=1e-4)

    def test_composite_and_single_actuator_vectors(self):
        """Verify composite vector and single-actuator poke scaling."""
        G_nom = create_synthetic_interaction_matrix()
        basis = compute_svd_basis(G_nom, num_modes=NUM_ACTUATORS)

        args_comp = parse_args(["--composite", "1,2,3,4", "--modal-rms-ma", "10.0"])
        cmds_comp = build_command_vectors(basis, args_comp)
        assert np.isclose(np.sqrt(np.mean(cmds_comp["A"] ** 2)), 0.010, rtol=1e-4)

        args_act = parse_args(["--single-actuator", "5", "--modal-rms-ma", "15.0"])
        cmds_act = build_command_vectors(basis, args_act)
        assert np.isclose(cmds_act["A"][4], 0.015 * np.sqrt(NUM_ACTUATORS), rtol=1e-4)
        assert np.sum(np.abs(cmds_act["A"][:4])) == 0.0
        assert np.sum(np.abs(cmds_act["A"][5:])) == 0.0


class TestSupervisorPlan:
    def test_72h_plan_structure(self):
        """Verify 72-hour supervisor plan builds 26 structured tests."""
        plan = build_72h_plan(settle_s=0.0, cooldown_s=0.0)
        assert len(plan) == 26

        for t in plan[:10]:
            assert "Phase 1" in t.phase
            assert t.module == "mirror_control.scripts.run_svd_push_pull"
            assert t.steps_expected == 42

        for t in plan[10:]:
            assert "Phase 2" in t.phase
            assert t.module == "mirror_control.scripts.run_svd_superposition"

        table_str = format_plan_table(plan)
        assert "Total Planned Duration" in table_str
        assert "Phase 1" in table_str
        assert "Phase 2" in table_str


class TestSuperpositionDryRun:
    def test_dry_run_execution(self, tmp_path):
        """Execute run_svd_superposition dry run and verify artifact generation."""
        out_dir = tmp_path / "superpos_test"
        rc = run_superposition_main([
            "--dry-run",
            "--mode-a", "1",
            "--mode-b", "2",
            "--modal-rms-ma", "15.0",
            "--settling-time", "0.0",
            "--cooldown-time", "0.0",
            "--output-dir", str(out_dir),
        ])
        assert rc == 0

        assert (out_dir / "superposition_data.h5").exists()
        assert (out_dir / "superposition_metrics.json").exists()
        assert (out_dir / "metrology_history.csv").exists()
        assert (out_dir / "run_manifest.txt").exists()

        with h5py.File(str(out_dir / "superposition_data.h5"), "r") as f:
            assert "diff_comb" in f
            assert "pred_comb" in f
            assert "error_comb" in f
            assert "even_comb" in f
            assert "metadata" in f

        with open(out_dir / "superposition_metrics.json", "r") as jf:
            met = json.load(jf)
            assert "rse_pct" in met
            assert "strehl_ratio_633nm" in met
            assert "polarity_asymmetry_comb" in met
            assert "spatial_asymmetry_comb" in met
            assert "delta_asymmetry_comb" in met
