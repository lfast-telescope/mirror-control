"""
mirror_control.tests.test_manifest_utils

Unit tests verifying:
- Generation of human-readable run_manifest.txt with sweep parameters
- Modular target representation for PURE modes
- Modular target representation for arbitrary multi-mode/superposition targets
- Round-trip exact floating-point fidelity of target reconstruction
"""

import tempfile
import unittest
from pathlib import Path
import numpy as np

from mirror_control.shared.manifest_utils import (
    save_run_manifest,
    load_run_manifest,
    get_noll_name,
)


class TestManifestUtils(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.manifest_dir = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_noll_name_resolution(self):
        self.assertEqual(get_noll_name(1), "Piston")
        self.assertEqual(get_noll_name(4), "Defocus")
        self.assertEqual(get_noll_name(5), "Astigmatism 45°")
        self.assertEqual(get_noll_name(6), "Astigmatism 0°")
        self.assertEqual(get_noll_name(11), "Primary Spherical")

    def test_pure_mode_manifest(self):
        z_target = np.zeros(36, dtype=np.float64)
        z_target[4] = 150e-9  # Z5 = 150 nm

        params = {
            "target_mode": "pure",
            "z_index": 5,
            "amplitude_nm": 150.0,
            "gain": 0.35,
            "leak": 1.0,
            "settling_time_s": 600.0,
            "max_iters": 5,
            "dry_run": False,
            "enable_alignment": True,
        }

        path = save_run_manifest(self.manifest_dir, params, z_target, mirror_num="10")
        self.assertTrue(Path(path).exists())

        loaded_params, loaded_z = load_run_manifest(self.manifest_dir)
        self.assertEqual(loaded_params["target_mode"], "pure")
        self.assertEqual(loaded_params["gain"], 0.35)
        self.assertEqual(loaded_params["max_iters"], 5)
        self.assertTrue(np.allclose(loaded_z, z_target))

    def test_modular_multimode_manifest(self):
        z_target = np.zeros(36, dtype=np.float64)
        z_target[4] = 100.5e-9   # Z5
        z_target[5] = -75.25e-9  # Z6
        z_target[8] = 42.0e-9    # Z9
        z_target[10] = -33.3e-9  # Z11

        params = {
            "target_mode": "modular",
            "gain": 0.25,
            "settling_time_s": 300.0,
            "max_iters": 3,
            "dry_run": True,
        }

        path = save_run_manifest(self.manifest_dir, params, z_target, mirror_num="10")
        self.assertTrue(Path(path).exists())

        loaded_params, loaded_z = load_run_manifest(self.manifest_dir)
        self.assertEqual(loaded_params["target_mode"], "modular")
        self.assertEqual(loaded_params["gain"], 0.25)
        self.assertTrue(np.allclose(loaded_z, z_target))

    def test_save_zernike_error_table(self):
        from mirror_control.shared.manifest_utils import save_zernike_error_table

        step_dir = self.manifest_dir / "step_2"
        z_meas = np.zeros(36)
        z_meas[5] = 52.0e-9  # Z6 = 52 nm
        z_target = np.zeros(36)
        z_target[5] = 120.0e-9  # Z6 = 120 nm
        z_base = np.zeros(36)  # unpowered base = 0 nm

        saved = save_zernike_error_table(
            step_dir=step_dir,
            z_measured=z_meas,
            z_target=z_target,
            z_base=z_base,
            step_num=2,
            context="Differential Deflection",
        )

        self.assertTrue(Path(saved["txt"]).exists())
        self.assertTrue(Path(saved["csv"]).exists())
        self.assertNotIn("png", saved)
        self.assertTrue((step_dir / "zernike_errors.txt").exists())
        self.assertTrue((step_dir / "zernike_errors.csv").exists())
        for unwanted in (
            "zernike_mode_errors.txt",
            "zernike_mode_errors.csv",
            "zernike_mode_errors.png",
            "zernike_table.png",
            "zernike_errors.png",
            "average_surface.png",
        ):
            self.assertFalse((step_dir / unwanted).exists(), unwanted)

        # Verify TXT content
        txt_content = (step_dir / "zernike_errors.txt").read_text(encoding="utf-8")
        self.assertIn("LFAST PRIMARY MIRROR CONTROL: ZERNIKE MODAL ERROR TABLE", txt_content)
        self.assertIn("Step: Step 2 | Differential Deflection", txt_content)
        self.assertIn("Differential Residual RMS (Z5..Z36)", txt_content)
        self.assertIn("Achievable Subspace Target RMS", txt_content)
        self.assertIn("Z6", txt_content)
        self.assertIn("Astigmatism 0°", txt_content)

        # Verify CSV content
        csv_content = (step_dir / "zernike_errors.csv").read_text(encoding="utf-8")
        self.assertIn("noll_index,mode_name,target_nm,measured_nm,error_nm,abs_error_nm,in_subspace", csv_content)
        self.assertIn("6,Astigmatism 0°,120.0000,52.0000,-68.0000,68.0000", csv_content)

    def test_save_step_metrology(self):
        import csv
        from mirror_control.shared.manifest_utils import save_step_metrology

        z = np.arange(36, dtype=float)
        for step in (1, 2):
            path = save_step_metrology(
                self.manifest_dir,
                {"step": step, "residual_rms_nm": 12.5},
                z_abs=z,
                z_diff=z * 2,
                error=z * 3,
                z_std=None,
                modal_error=np.ones(24),
                modal_cmd=np.zeros(24),
            )
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2)  # header written once, one row appended per call
        self.assertEqual(rows[1]["step"], "2")
        for i in range(1, 37):
            self.assertIn(f"zabs_Z{i}", rows[0])
            self.assertIn(f"zdiff_Z{i}", rows[0])
            self.assertIn(f"err_Z{i}", rows[0])
            self.assertIn(f"zstd_Z{i}", rows[0])
        self.assertEqual(float(rows[0]["zdiff_Z36"]), 70.0)
        self.assertEqual(rows[0]["zstd_Z1"].lower(), "nan")
        self.assertIn("merr_m23", rows[0])
        self.assertIn("mcmd_m0", rows[0])
    def test_save_step_currents(self):
        from mirror_control.shared.manifest_utils import save_step_currents
        import json

        currents_step1 = np.linspace(-0.2, 0.2, 24)
        step1_dir = self.manifest_dir / "step_1"

        saved1 = save_step_currents(
            step_dir=step1_dir,
            currents=currents_step1,
            manifest_dir=self.manifest_dir,
            step_num=1,
            power_watts=15.2,
            target_mode="pure",
            z_index=6,
            amplitude_nm=120.0,
            residual_rms_nm=95.0,
            subspace_residual_rms_nm=45.0,
        )

        self.assertTrue(Path(saved1["csv"]).exists())
        self.assertTrue(Path(saved1["json"]).exists())
        self.assertTrue(Path(saved1["npy"]).exists())
        self.assertTrue(Path(saved1["lookup_table"]).exists())

        # Check tec_currents.csv format: PMC_GUI compatible (TEC,cmd,enabled)
        csv_lines = (step1_dir / "tec_currents.csv").read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(csv_lines), 25)  # Header + 24 TECs
        self.assertEqual(csv_lines[0], "TEC,cmd,enabled")
        self.assertEqual(csv_lines[1], f"1,{currents_step1[0]:.6f},1")
        self.assertEqual(csv_lines[24], f"24,{currents_step1[23]:.6f},1")

        # Check tec_currents.json format
        with open(step1_dir / "tec_currents.json", "r", encoding="utf-8") as f:
            meta1 = json.load(f)
        self.assertEqual(meta1["step"], 1)
        self.assertEqual(meta1["z_index"], 6)
        self.assertEqual(meta1["amplitude_nm"], 120.0)
        self.assertEqual(len(meta1["currents_a"]), 24)
        self.assertAlmostEqual(meta1["currents_a"][0], currents_step1[0], places=5)

        # Check tec_currents.npy
        loaded_npy = np.load(step1_dir / "tec_currents.npy")
        self.assertTrue(np.allclose(loaded_npy, currents_step1))

        # Check multi-step append to lookup_table.csv
        currents_step2 = currents_step1 * 0.5
        step2_dir = self.manifest_dir / "step_2"
        saved2 = save_step_currents(
            step_dir=step2_dir,
            currents=currents_step2,
            manifest_dir=self.manifest_dir,
            step_num=2,
            power_watts=4.8,
            target_mode="pure",
            z_index=6,
            amplitude_nm=120.0,
            residual_rms_nm=14.2,
            subspace_residual_rms_nm=3.1,
        )

        lut_file = self.manifest_dir / "lookup_table.csv"
        self.assertTrue(lut_file.exists())
        lut_lines = lut_file.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lut_lines), 3)  # Header + 2 steps
        self.assertIn("step,timestamp,tec_1", lut_lines[0])
        self.assertTrue((self.manifest_dir / "tec_currents_history.csv").exists())


if __name__ == "__main__":
    unittest.main()



