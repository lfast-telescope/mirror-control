"""
mirror_control.tests.test_clocking_registration

Unit tests verifying:
- Mathematical properties of Zernike rotation matrix R(theta, P) (orthogonality, group composition, parity reflection)
- Unambiguous chirality of asymmetric TEC 1+11 registration poke
- 2D Spatial Centroiding: sub-pixel peak detection of TEC 1 and secondary peak TEC 11
- Full domain [-180, +180 deg) clocking angle and optical parity P in {+1, -1} recovery
- Immunity of 2D spatial centroiding to severe ambient thermal astigmatism and trefoil drift
- Negative/cooling poke polarity handling
- Differential surface extraction from WavefrontMeasurement and step folders
- Persistence: saving and loading clocking_calibration.json with method and spatial details
- Interaction matrix transformation invariance and controller closed-loop integration
- execute_registration_poke dry-run execution across estimator methods
"""

import tempfile
import unittest
from pathlib import Path
import numpy as np

from mirror_control.calibration.register_clocking import (
    build_zernike_rotation_matrix,
    correlate_poke_pattern,
    correlate_sequential_modal,
    find_single_actuator_centroid_2d,
    save_clocking_calibration,
    load_clocking_calibration,
    estimate_clocking_2d_spatial,
    extract_differential_surface,
    execute_registration_poke,
    get_nominal_actuator_config,
    SpatialCentroidingResult,
    ModalSequentialResult,
    RegistrationResult,
    DEFAULT_CHIRAL_POKE,
)
from mirror_control.interfaces.sensor import WavefrontMeasurement, BaseWavefrontSensor
from mirror_control.interfaces.driver import BaseMirrorDriver
from mirror_control.tests.test_mock_closed_loop import create_synthetic_interaction_matrix
from mirror_control.control.interaction_matrix import compute_modal_decomposition
from mirror_control.control.controller import DiscreteController


def create_synthetic_differential_surface(
    th_deg: float,
    parity: int,
    grid_size: int = 500,
    pupil_radius_px: float = 245.0,
    r_act_px: float = 220.0,
    primary_amp_nm: float = 200.0,
    secondary_amp_nm: float = 100.0,
    astig_drift_nm: float = 0.0,
    trefoil_drift_nm: float = 0.0,
    noise_nm: float = 0.0,
    seed: int = 42,
    primary_th_nom_deg: float = 75.0,
    secondary_th_nom_deg: float = -75.0,
) -> np.ndarray:
    """
    Generate a synthetic 2D differential surface map for an asymmetric chiral poke.
    TEC 1 at nominal +75 deg, TEC 11 at nominal -75 deg (150 deg separation).
    """
    ny, nx = grid_size, grid_size
    y0, x0 = (ny - 1) / 2.0, (nx - 1) / 2.0
    xx, yy = np.meshgrid(np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64))
    r_grid = np.hypot(yy - y0, xx - x0)
    pupil = r_grid <= pupil_radius_px

    th_rad = np.radians(th_deg)
    phi1 = parity * np.radians(primary_th_nom_deg) + th_rad
    phi_sec = parity * np.radians(secondary_th_nom_deg) + th_rad

    cx1 = x0 + r_act_px * np.cos(phi1)
    cy1 = y0 - r_act_px * np.sin(phi1)
    cx_sec = x0 + r_act_px * np.cos(phi_sec)
    cy_sec = y0 - r_act_px * np.sin(phi_sec)

    sigma_px = 14.0
    bump1 = (primary_amp_nm * 1e-9) * np.exp(-((xx - cx1)**2 + (yy - cy1)**2) / (2.0 * sigma_px**2))
    bump_sec = (secondary_amp_nm * 1e-9) * np.exp(-((xx - cx_sec)**2 + (yy - cy_sec)**2) / (2.0 * sigma_px**2))

    u_norm = (xx - x0) / pupil_radius_px
    v_norm = (yy - y0) / pupil_radius_px

    drift = np.zeros_like(xx)
    if astig_drift_nm > 0:
        drift += (astig_drift_nm * 1e-9) * (u_norm**2 - v_norm**2)
        drift += (astig_drift_nm * 0.5 * 1e-9) * (2.0 * u_norm * v_norm)
    if trefoil_drift_nm > 0:
        drift += (trefoil_drift_nm * 1e-9) * (u_norm**3 - 3.0 * u_norm * v_norm**2)

    noise = np.zeros_like(xx)
    if noise_nm > 0:
        rng = np.random.default_rng(seed)
        noise = rng.normal(0, noise_nm * 1e-9, size=(ny, nx))

    surface = np.where(pupil, bump1 + bump_sec + drift + noise, np.nan)
    return surface


def create_synthetic_single_actuator_surface(
    th_deg: float,
    parity: int,
    tec_nom_deg: float = 75.0,
    grid_size: int = 500,
    pupil_radius_px: float = 245.0,
    r_act_px: float = 220.0,
    amp_nm: float = 200.0,
    astig_drift_nm: float = 0.0,
    trefoil_drift_nm: float = 0.0,
    noise_nm: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate a synthetic 2D differential surface map for a single actuator poke.
    """
    ny, nx = grid_size, grid_size
    y0, x0 = (ny - 1) / 2.0, (nx - 1) / 2.0
    xx, yy = np.meshgrid(np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64))
    r_grid = np.hypot(yy - y0, xx - x0)
    pupil = r_grid <= pupil_radius_px

    th_rad = np.radians(th_deg)
    phi = parity * np.radians(tec_nom_deg) + th_rad
    cx = x0 + r_act_px * np.cos(phi)
    cy = y0 - r_act_px * np.sin(phi)

    sigma_px = 14.0
    bump = (amp_nm * 1e-9) * np.exp(-((xx - cx)**2 + (yy - cy)**2) / (2.0 * sigma_px**2))

    u_norm = (xx - x0) / pupil_radius_px
    v_norm = (yy - y0) / pupil_radius_px

    drift = np.zeros_like(xx)
    if astig_drift_nm > 0:
        drift += (astig_drift_nm * 1e-9) * (u_norm**2 - v_norm**2)
        drift += (astig_drift_nm * 0.5 * 1e-9) * (2.0 * u_norm * v_norm)
    if trefoil_drift_nm > 0:
        drift += (trefoil_drift_nm * 1e-9) * (u_norm**3 - 3.0 * u_norm * v_norm**2)

    noise = np.zeros_like(xx)
    if noise_nm > 0:
        rng = np.random.default_rng(seed)
        noise = rng.normal(0, noise_nm * 1e-9, size=(ny, nx))

    return np.where(pupil, bump + drift + noise, np.nan)


class TestClockingRegistration(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.calib_dir = Path(self.temp_dir.name)
        self.G_synth = create_synthetic_interaction_matrix()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_rotation_matrix_properties(self):
        # 1. Identity at 0 deg, P=+1
        R_id = build_zernike_rotation_matrix(0.0, parity=1)
        self.assertTrue(np.allclose(R_id, np.eye(36)), "R(0, 1) must be identity")

        # 2. Orthogonality: R.T @ R == I
        for th in [0.0, 15.0, 45.0, -73.2, 120.0]:
            for p in [1, -1]:
                R = build_zernike_rotation_matrix(th, parity=p)
                self.assertTrue(
                    np.allclose(R.T @ R, np.eye(36), atol=1e-10),
                    f"R({th}, {p}) must be orthogonal",
                )

        # 3. Group composition: R(th1) @ R(th2) == R(th1 + th2) for P=+1
        th1, th2 = 25.0, 40.0
        R1 = build_zernike_rotation_matrix(th1, 1)
        R2 = build_zernike_rotation_matrix(th2, 1)
        R_12 = build_zernike_rotation_matrix(th1 + th2, 1)
        self.assertTrue(np.allclose(R1 @ R2, R_12, atol=1e-10))

        # 4. Radially symmetric modes invariant
        for m0 in [1, 4, 11, 22]:
            idx = m0 - 1
            for th in [-45.0, 30.0]:
                for p in [1, -1]:
                    R = build_zernike_rotation_matrix(th, p)
                    self.assertAlmostEqual(R[idx, idx], 1.0)

    def test_chiral_poke_recovery_unambiguous(self):
        # Build predicted poke wavefront for TECs 1+11
        u_poke = np.zeros(24)
        for tec, amp in DEFAULT_CHIRAL_POKE.items():
            u_poke[tec - 1] = amp
        z_nom = self.G_synth @ u_poke

        test_cases = [
            (0.0, 1),
            (17.5, 1),
            (-32.0, 1),
            (78.25, 1),
            (-125.0, 1),
            (0.0, -1),
            (42.5, -1),
            (-65.0, -1),
            (110.0, -1),
            (-160.0, -1),
        ]

        for th_true, p_true in test_cases:
            R_true = build_zernike_rotation_matrix(th_true, p_true)
            z_meas = R_true @ z_nom

            # Add 1.5 nm noise
            rng = np.random.default_rng(abs(int(th_true * 100)) + 1)
            z_meas_noisy = z_meas + rng.normal(0, 1.5e-9, size=36)
            z_meas_noisy[0:4] = 0.0

            rec_th, rec_p, corr = correlate_poke_pattern(z_meas_noisy, z_nom)
            self.assertEqual(
                rec_p,
                p_true,
                f"Parity mismatch for true ({th_true} deg, P={p_true}): recovered ({rec_th} deg, P={rec_p})",
            )
            self.assertAlmostEqual(
                rec_th,
                th_true,
                delta=0.35,
                msg=f"Angle error for true ({th_true} deg, P={p_true}): got {rec_th} deg",
            )
            self.assertGreater(corr, 0.98, f"Correlation too low: {corr}")

    def test_spatial_centroiding_recovery_unambiguous(self):
        """
        Test 2D spatial centroiding across various clocking angles and optical parities.
        Verifies sub-pixel accuracy within 0.15 degrees and 100% correct parity resolution.
        """
        test_cases = [
            (0.0, 1),
            (35.0, 1),
            (-72.5, 1),
            (110.0, 1),
            (-155.0, 1),
            (0.0, -1),
            (-35.0, -1),
            (65.0, -1),
            (-112.5, -1),
            (160.0, -1),
        ]

        for th_true, p_true in test_cases:
            surf = create_synthetic_differential_surface(
                th_deg=th_true,
                parity=p_true,
                primary_amp_nm=200.0,
                secondary_amp_nm=100.0,
                noise_nm=5.0,
                seed=int(abs(th_true) * 10) + 1,
            )
            res = estimate_clocking_2d_spatial(surf)
            rec_th, rec_p, conf = res

            self.assertEqual(
                rec_p,
                p_true,
                f"Parity mismatch for true ({th_true} deg, P={p_true}): got {rec_p}",
            )
            ang_err = abs(((rec_th - th_true + 180.0) % 360.0) - 180.0)
            self.assertLess(
                ang_err,
                0.15,
                f"Angle error too large for ({th_true} deg, P={p_true}): got {rec_th} deg (err: {ang_err:.3f} deg)",
            )
            self.assertGreater(conf, 0.90, f"Confidence too low: {conf}")

    def test_spatial_centroiding_immunity_to_thermal_drift(self):
        """
        Test that 2D spatial centroiding with low-order polynomial subtraction
        maintains high accuracy despite severe ambient thermal astigmatism and trefoil drift
        that would otherwise corrupt raw modal correlation.
        """
        true_th = 48.0
        true_p = -1

        # 800 nm astigmatism + 400 nm trefoil drift on 200 nm poke signal (4x drift-to-signal ratio)
        surf_drift = create_synthetic_differential_surface(
            th_deg=true_th,
            parity=true_p,
            primary_amp_nm=200.0,
            secondary_amp_nm=100.0,
            astig_drift_nm=800.0,
            trefoil_drift_nm=400.0,
            noise_nm=10.0,
            seed=99,
        )

        res = estimate_clocking_2d_spatial(surf_drift, filter_thermal_drift=True)
        rec_th, rec_p, conf = res

        self.assertEqual(rec_p, true_p, "Spatial centroiding failed parity under thermal drift")
        ang_err = abs(((rec_th - true_th + 180.0) % 360.0) - 180.0)
        self.assertLess(
            ang_err,
            0.15,
            f"Angle error under severe thermal drift: got {rec_th} deg (true: {true_th} deg)",
        )
        self.assertGreater(conf, 0.85, f"Confidence score unexpectedly low under drift: {conf}")

    def test_spatial_centroiding_negative_cooling_poke(self):
        """
        Test that negative poke polarity (cooling deflections: -200 nm on TEC 1, -100 nm on TEC 11)
        is correctly detected and registered.
        """
        true_th = -28.0
        true_p = 1
        surf_neg = create_synthetic_differential_surface(
            th_deg=true_th,
            parity=true_p,
            primary_amp_nm=-200.0,
            secondary_amp_nm=-100.0,
            noise_nm=5.0,
        )

        res = estimate_clocking_2d_spatial(surf_neg)
        rec_th, rec_p, conf = res

        self.assertEqual(rec_p, true_p)
        ang_err = abs(((rec_th - true_th + 180.0) % 360.0) - 180.0)
        self.assertLess(ang_err, 0.15)
        self.assertEqual(res.details["poke_sign"], -1.0)

    def test_extract_differential_surface(self):
        """Test extraction of differential OPD from WavefrontMeasurement and step folders."""
        shape = (100, 100)
        surf1 = np.ones(shape) * 2.0
        surf2 = np.ones(shape) * 5.0
        z_dummy = np.zeros(36)

        m_base = WavefrontMeasurement(zernikes=z_dummy, opd_map=surf1, sensor_name="test")
        m_poke = WavefrontMeasurement(zernikes=z_dummy, opd_map=surf2, sensor_name="test")

        # 1. From WavefrontMeasurement opd_map
        diff = extract_differential_surface(meas_poke=m_poke, meas_base=m_base)
        self.assertIsNotNone(diff)
        self.assertTrue(np.allclose(diff, 3.0))

        # 2. From step folders containing averaged_surface.npy
        folder_base = self.calib_dir / "step_1"
        folder_poke = self.calib_dir / "step_2"
        folder_base.mkdir(parents=True)
        folder_poke.mkdir(parents=True)
        np.save(folder_base / "averaged_surface.npy", surf1)
        np.save(folder_poke / "averaged_surface.npy", surf2)

        diff_folder = extract_differential_surface(
            step_folder_poke=folder_poke,
            step_folder_base=folder_base,
        )
        self.assertIsNotNone(diff_folder)
        self.assertTrue(np.allclose(diff_folder, 3.0))

    def test_execute_registration_poke_dry_run_modes(self):
        """
        Verify that execute_registration_poke dry-run executes cleanly
        for both 2D spatial centroiding and modal correlation methods.
        """
        class DummySensor(BaseWavefrontSensor):
            mirror_num = "10"
            def acquire_wavefront(self):
                return WavefrontMeasurement(zernikes=np.zeros(36))
            def get_sensor_name(self):
                return "dummy"

        class DummyDriver(BaseMirrorDriver):
            def set_currents(self, currents): pass
            def get_currents(self): return np.zeros(24)
            def wait_for_settling(self, timeout_s=300.0): pass
            def emergency_stop(self): pass

        sensor = DummySensor()
        driver = DummyDriver()

        # Method auto / 2d_spatial
        th_spat, p_spat, c_spat = execute_registration_poke(
            sensor=sensor,
            driver=driver,
            G=self.G_synth,
            dry_run=True,
            nominal_clocking_deg=25.0,
            nominal_parity=-1,
            method="2d_spatial",
        )
        self.assertEqual(p_spat, -1)
        self.assertAlmostEqual(th_spat, 25.0, delta=0.25)
        self.assertGreater(c_spat, 0.80)

        # Method modal
        th_mod, p_mod, c_mod = execute_registration_poke(
            sensor=sensor,
            driver=driver,
            G=self.G_synth,
            dry_run=True,
            nominal_clocking_deg=25.0,
            nominal_parity=-1,
            method="modal",
        )
        self.assertEqual(p_mod, -1)
        self.assertAlmostEqual(th_mod, 25.0, delta=0.25)
        self.assertGreater(c_mod, 0.98)

    def test_spatial_centroiding_edge_cases(self):
        """Test edge cases: insufficient valid data, zero/flat signal, and invalid dimensions."""
        # 1. Non-2D input
        with self.assertRaises(ValueError):
            estimate_clocking_2d_spatial(np.zeros((10, 10, 10)))

        # 2. All NaNs / insufficient valid data
        all_nan = np.full((100, 100), np.nan)
        res_nan = estimate_clocking_2d_spatial(all_nan)
        self.assertEqual(res_nan.confidence, 0.0)

        # 3. Flat zero surface (no measurable signal)
        flat_zero = np.zeros((100, 100))
        res_flat = estimate_clocking_2d_spatial(flat_zero)
        self.assertEqual(res_flat.confidence, 0.0)

    def test_persistence_save_and_load(self):
        calib_file = self.calib_dir / "clocking_calibration.json"
        spatial_details = {
            "primary_peak_px": (150.2, 380.1),
            "secondary_peak_px": (220.5, 420.3),
            "peak1_snr": 18.5,
            "peak11_snr": 9.2,
        }
        saved_path = save_clocking_calibration(
            filepath=calib_file,
            theta_deg=-15.35,
            parity=-1,
            correlation=0.9912,
            mirror_num="10",
            poke_pattern=DEFAULT_CHIRAL_POKE,
            method="2d_spatial",
            spatial_details=spatial_details,
        )
        self.assertTrue(Path(saved_path).exists())

        loaded = load_clocking_calibration(calib_file)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["mirror_num"], "10")
        self.assertAlmostEqual(loaded["clocking_angle_deg"], -15.35)
        self.assertEqual(loaded["parity"], -1)
        self.assertAlmostEqual(loaded["correlation_score"], 0.9912)
        self.assertEqual(loaded["registration_method"], "2d_spatial")
        self.assertEqual(loaded["poke_pattern"]["1"], DEFAULT_CHIRAL_POKE[1])
        self.assertEqual(loaded["poke_pattern"]["11"], DEFAULT_CHIRAL_POKE[11])
        self.assertIn("spatial_details", loaded)
        self.assertEqual(loaded["spatial_details"]["peak1_snr"], 18.5)

    def test_controller_integration_with_rotated_matrix(self):
        # Rotate nominal G by 35 deg with parity +1
        th_rot = 35.0
        p_rot = 1
        R = build_zernike_rotation_matrix(th_rot, p_rot)
        G_rot = R @ self.G_synth

        model_nom = compute_modal_decomposition(self.G_synth, cutoff_ratio=0.02)
        model_rot = compute_modal_decomposition(G_rot, cutoff_ratio=0.02)
        self.assertEqual(model_rot.rank, model_nom.rank)
        self.assertAlmostEqual(model_rot.condition_number, model_nom.condition_number, delta=1.0)

        # Setup controller with rotated model
        config = {
            "control": {
                "gain": 0.35,
                "leak": 1.0,
                "current_limit_a": 0.6,
                "power_limit_w": 100.0,
                "resistance_ohm": 3.2,
            }
        }
        controller = DiscreteController(config, model=model_rot)

        # Closed-loop tracking on a rotated pure Z5 target
        z_target_unrot = np.zeros(36)
        z_target_unrot[4] = 150e-9  # Z5 = 150 nm
        z_target_rot = R @ z_target_unrot
        controller.set_modal_target(z_target_rot)

        # Simulated response with rotated plant
        u = np.zeros(24)
        for _ in range(15):
            z_meas = G_rot @ u
            u = controller.compute_step(z_meas)

        final_err = controller.get_residual_rms()
        self.assertLess(final_err, 5.0, f"Rotated controller failed to converge: {final_err:.2f} nm")

    def test_spatial_centroiding_isolated_artifact_immunity(self):
        """
        Verify that a large isolated artifact anywhere along the mirror perimeter ring
        (even with amplitude larger than the primary actuator poke) does not corrupt
        the chiral pair detection, optical parity, or clocking angle estimation.
        """
        true_th = 20.0
        true_p = 1
        surf = create_synthetic_differential_surface(
            th_deg=true_th,
            parity=true_p,
            primary_amp_nm=200.0,
            secondary_amp_nm=100.0,
            noise_nm=5.0,
        )

        # Inject a 250 nm isolated deflection artifact at 270 deg (opposite side of mirror, larger than 200 nm TEC 1)
        ny, nx = surf.shape
        y0, x0 = (ny - 1) / 2.0, (nx - 1) / 2.0
        xx, yy = np.meshgrid(np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64))
        cx_art = x0 + 220.0 * np.cos(np.radians(270.0))
        cy_art = y0 - 220.0 * np.sin(np.radians(270.0))
        surf += 250e-9 * np.exp(-((xx - cx_art)**2 + (yy - cy_art)**2) / (2.0 * (14.0**2)))

        res = estimate_clocking_2d_spatial(surf)
        rec_th, rec_p, conf = res

        self.assertEqual(rec_p, true_p, f"Parity incorrectly resolved under isolated artifact: got {rec_p}")
        ang_err = abs(((rec_th - true_th + 180.0) % 360.0) - 180.0)
        self.assertLess(
            ang_err,
            0.20,
            f"Angle error under isolated artifact too large: got {rec_th} deg (true: {true_th} deg)",
        )
        self.assertGreater(conf, 0.70, f"Confidence unexpectedly low: {conf}")

    def test_spatial_centroiding_high_fringe_dropout_rate(self):
        """
        Verify that normalized Gaussian smoothing maintains high sub-pixel centroiding accuracy
        and correct parity even when 45% of pixels are missing/NaN across the pupil.
        """
        true_th = -42.5
        true_p = -1
        surf = create_synthetic_differential_surface(
            th_deg=true_th,
            parity=true_p,
            primary_amp_nm=200.0,
            secondary_amp_nm=100.0,
            noise_nm=5.0,
            seed=77,
        )

        # Introduce 45% missing/dropped pixels
        rng = np.random.default_rng(2026)
        dropouts = rng.random(surf.shape) < 0.45
        surf[dropouts] = np.nan

        res = estimate_clocking_2d_spatial(surf)
        rec_th, rec_p, conf = res

        self.assertEqual(rec_p, true_p, f"Parity mismatch under 45% fringe dropouts: got {rec_p}")
        ang_err = abs(((rec_th - true_th + 180.0) % 360.0) - 180.0)
        self.assertLess(
            ang_err,
            0.25,
            f"Angle error under 45% fringe dropouts too large: got {rec_th} deg (true: {true_th} deg)",
        )
        self.assertGreater(conf, 0.70)

    def test_spatial_centroiding_mixed_poke_polarities(self):
        """
        Test mixed poke polarity where primary is heating (+1.0 A) and secondary is cooling (-0.5 A).
        """
        true_th = 60.0
        true_p = 1
        mixed_poke = {1: 1.0, 11: -0.5}
        surf_mixed = create_synthetic_differential_surface(
            th_deg=true_th,
            parity=true_p,
            primary_amp_nm=200.0,
            secondary_amp_nm=-100.0,
            noise_nm=3.0,
        )

        res = estimate_clocking_2d_spatial(surf_mixed, poke_pattern=mixed_poke)
        rec_th, rec_p, conf = res

        self.assertEqual(rec_p, true_p)
        ang_err = abs(((rec_th - true_th + 180.0) % 360.0) - 180.0)
        self.assertLess(ang_err, 0.20)
        self.assertGreater(conf, 0.70)

    def test_registration_result_dataclass_properties(self):
        """Test tuple unpacking, indexing, length, and attribute access for RegistrationResult."""
        res = RegistrationResult(
            clocking_angle_deg=18.5,
            parity=-1,
            score=0.975,
            method="2d_spatial",
            spatial_details={"peak1_snr": 12.0},
        )
        # Unpacking
        th, p, s = res
        self.assertEqual(th, 18.5)
        self.assertEqual(p, -1)
        self.assertEqual(s, 0.975)

        # Indexing & length
        self.assertEqual(len(res), 3)
        self.assertEqual(res[0], 18.5)
        self.assertEqual(res[1], -1)
        self.assertEqual(res[2], 0.975)

        # Attributes
        self.assertEqual(res.method, "2d_spatial")
        self.assertEqual(res.spatial_details["peak1_snr"], 12.0)

    def test_save_clocking_calibration_numpy_serialization(self):
        """Verify save_clocking_calibration handles complex nested dicts with numpy types without errors."""
        calib_file = self.calib_dir / "test_numpy_calib.json"
        spatial_details = {
            "primary_peak_px": (np.float64(150.2), np.float64(380.1)),
            "peak_vector": np.array([1.2, 3.4, 5.6]),
            "actuator_id": np.int64(1),
            "flags": [np.bool_(True), np.bool_(False)],
        }
        saved_path = save_clocking_calibration(
            filepath=calib_file,
            theta_deg=np.float64(-12.5),
            parity=np.int64(1),
            correlation=np.float64(0.985),
            mirror_num="10",
            poke_pattern={1: np.float64(1.0), 11: np.float64(0.5)},
            spatial_details=spatial_details,
        )
        self.assertTrue(Path(saved_path).exists())
        loaded = load_clocking_calibration(calib_file)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["clocking_angle_deg"], -12.5)
        self.assertEqual(loaded["spatial_details"]["actuator_id"], 1)

    def test_spatial_centroiding_custom_legacy_tec3_poke(self):
        """
        Verify that passing an explicit custom poke_pattern={1: 1.0, 3: 0.5} (or secondary_tec=3)
        still operates seamlessly and resolves clocking angle and parity accurately.
        """
        true_th = 22.5
        true_p = -1
        legacy_poke = {1: 1.0, 3: 0.5}
        surf_legacy = create_synthetic_differential_surface(
            th_deg=true_th,
            parity=true_p,
            primary_amp_nm=200.0,
            secondary_amp_nm=100.0,
            noise_nm=5.0,
            primary_th_nom_deg=75.0,
            secondary_th_nom_deg=45.0,
        )
        res = estimate_clocking_2d_spatial(surf_legacy, poke_pattern=legacy_poke)
        rec_th, rec_p, conf = res
        self.assertEqual(rec_p, true_p)
        ang_err = abs(((rec_th - true_th + 180.0) % 360.0) - 180.0)
        self.assertLess(ang_err, 0.15)
        self.assertGreater(conf, 0.85)
        self.assertEqual(res.details["secondary_tec"], 3)

    def test_run_goal1_interferometer_dry_run_pipeline(self):
        """
        Verify that run_goal1_interferometer dry-run with registration
        completes model transformation without UnboundLocalError on compute_modal_decomposition.
        """
        from mirror_control.hardware.mock_driver import MockMirrorDriver
        from mirror_control.sensors.mock_sensor import MockWavefrontSensor

        driver = MockMirrorDriver(simulate_settling_delay=False)
        sensor = MockWavefrontSensor(self.G_synth, driver=driver)

        # Execute registration
        reg_res = execute_registration_poke(
            sensor=sensor,
            driver=driver,
            G=self.G_synth,
            poke_pattern=DEFAULT_CHIRAL_POKE,
            settling_time_s=1.0,
            dry_run=True,
            nominal_clocking_deg=15.0,
            nominal_parity=1,
            method="2d_spatial",
        )
        th_det, p_det, c_det = reg_res
        self.assertEqual(p_det, 1)
        self.assertAlmostEqual(th_det, 15.0, delta=0.25)

        # Transform interaction matrix using compute_modal_decomposition
        R = build_zernike_rotation_matrix(th_det, p_det, n_modes=36)
        G_transformed = R @ self.G_synth
        model = compute_modal_decomposition(G_transformed, cutoff_ratio=0.02)
        model_nom = compute_modal_decomposition(self.G_synth, cutoff_ratio=0.02)
        self.assertEqual(model.rank, model_nom.rank)

    def test_spatial_centroiding_details_schema_tec11(self):
        """
        Verify that 2D spatial centroiding details schema for TEC 1+11 contains
        clean, non-conflicting keys: th11_clocking_cand_deg, peak11_snr,
        secondary_clocking_cand_deg, secondary_peak_snr, and does NOT inject
        phantom th3_clocking_cand_deg or peak3_snr when TEC 3 was not used.
        """
        surf = create_synthetic_differential_surface(th_deg=10.0, parity=1)
        res = estimate_clocking_2d_spatial(surf)

        self.assertEqual(res.details["primary_tec"], 1)
        self.assertEqual(res.details["secondary_tec"], 11)
        self.assertIn("th1_clocking_cand_deg", res.details)
        self.assertIn("th11_clocking_cand_deg", res.details)
        self.assertIn("secondary_clocking_cand_deg", res.details)
        self.assertIn("peak1_snr", res.details)
        self.assertIn("peak11_snr", res.details)
        self.assertIn("secondary_peak_snr", res.details)

        # Ensure no spurious TEC 3 keys when secondary is TEC 11
        self.assertNotIn("th3_clocking_cand_deg", res.details)
        self.assertNotIn("peak3_snr", res.details)

    def test_spatial_centroiding_legacy_tec3_by_secondary_tec_arg(self):
        """
        Verify that passing secondary_tec=3 as a direct function argument
        (without passing poke_pattern) correctly resolves TEC 3 nominal angle,
        estimates clocking and parity, and includes th3_clocking_cand_deg and peak3_snr.
        """
        true_th = -14.0
        true_p = 1
        surf_legacy = create_synthetic_differential_surface(
            th_deg=true_th,
            parity=true_p,
            primary_th_nom_deg=75.0,
            secondary_th_nom_deg=45.0,
        )
        res = estimate_clocking_2d_spatial(surf_legacy, primary_tec=1, secondary_tec=3)
        rec_th, rec_p, conf = res
        self.assertEqual(rec_p, true_p)
        ang_err = abs(((rec_th - true_th + 180.0) % 360.0) - 180.0)
        self.assertLess(ang_err, 0.15)
        self.assertEqual(res.details["secondary_tec"], 3)
        self.assertIn("th3_clocking_cand_deg", res.details)
        self.assertIn("peak3_snr", res.details)

    def test_spatial_centroiding_single_poke_pattern(self):
        """
        Verify that passing a single poke pattern {1: 1.0} correctly sets secondary
        amplitude to 0.0 (preventing phantom secondary weighting), falls back safely,
        and accurately estimates clocking angle from primary poke.
        """
        true_th = 33.0
        true_p = 1
        # Surface with only TEC 1 poked
        surf_single = create_synthetic_differential_surface(
            th_deg=true_th,
            parity=true_p,
            primary_amp_nm=200.0,
            secondary_amp_nm=0.0,
            noise_nm=2.0,
        )
        res = estimate_clocking_2d_spatial(surf_single, poke_pattern={1: 1.0})
        # For single poke, parity cannot be resolved (bilateral ambiguity), so confidence must be 0.0
        self.assertEqual(res.confidence, 0.0)
        # Clocking angle from primary peak must still match true_th
        ang_err = abs(((res.clocking_angle_deg - true_th + 180.0) % 360.0) - 180.0)
        self.assertLess(ang_err, 0.20)

    def test_spatial_centroiding_boundary_angles(self):
        """
        Verify robust recovery across boundary clocking angles:
        -180.0 deg, -179.9 deg, +179.9 deg, +90.0 deg, -90.0 deg for both parities.
        """
        boundary_cases = [
            (-180.0, 1),
            (-179.9, 1),
            (179.9, 1),
            (90.0, 1),
            (-90.0, 1),
            (-180.0, -1),
            (-179.9, -1),
            (179.9, -1),
            (90.0, -1),
            (-90.0, -1),
        ]
        for th_true, p_true in boundary_cases:
            surf = create_synthetic_differential_surface(
                th_deg=th_true,
                parity=p_true,
                noise_nm=3.0,
                seed=abs(int(th_true * 10)) + 7,
            )
            res = estimate_clocking_2d_spatial(surf)
            rec_th, rec_p, conf = res
            self.assertEqual(rec_p, p_true)
            # Normalize error across branch cut
            ang_err = abs(((rec_th - th_true + 180.0) % 360.0) - 180.0)
            self.assertLess(ang_err, 0.15)
            self.assertGreater(conf, 0.85)

    def test_spatial_centroiding_reversed_mixed_polarities(self):
        """
        Verify recovery when primary is cooling (-1.0 A) and secondary is heating (+0.5 A)
        on TECs 1 and 11.
        """
        true_th = -55.0
        true_p = -1
        rev_poke = {1: -1.0, 11: 0.5}
        surf_rev = create_synthetic_differential_surface(
            th_deg=true_th,
            parity=true_p,
            primary_amp_nm=-200.0,
            secondary_amp_nm=100.0,
            noise_nm=3.0,
        )
        res = estimate_clocking_2d_spatial(surf_rev, poke_pattern=rev_poke)
        rec_th, rec_p, conf = res
        self.assertEqual(rec_p, true_p)
        ang_err = abs(((rec_th - true_th + 180.0) % 360.0) - 180.0)
        self.assertLess(ang_err, 0.20)
        self.assertGreater(conf, 0.70)
        self.assertEqual(res.details["poke_sign"], -1.0)

    def test_find_single_actuator_centroid_2d(self):
        """
        Verify that find_single_actuator_centroid_2d accurately locates the actuator
        coordinates and polar angle even in the presence of severe thermal astigmatism drift.
        """
        true_th = 23.5
        true_p = 1
        tec1_nom = 75.0
        expected_phi = ((true_p * tec1_nom + true_th + 180.0) % 360.0) - 180.0

        # Surface with 300 nm astigmatism drift
        surf = create_synthetic_single_actuator_surface(
            th_deg=true_th,
            parity=true_p,
            tec_nom_deg=tec1_nom,
            amp_nm=200.0,
            astig_drift_nm=300.0,
            noise_nm=3.0,
        )
        res = find_single_actuator_centroid_2d(surf, filter_thermal_drift=True)
        self.assertGreater(res["snr"], 5.0)
        phi_err = abs(((res["phi_deg"] - expected_phi + 180.0) % 360.0) - 180.0)
        self.assertLess(phi_err, 0.15)
        self.assertAlmostEqual(res["r_px"], 220.0, delta=2.5)

    def test_spatial_centroiding_sequential_dual_maps(self):
        """
        Verify that estimate_clocking_2d_spatial with separate delta_map_primary and
        delta_map_secondary accurately recovers clocking angle, parity, and computes
        minimal disagreement between the two actuator deflections.
        """
        test_cases = [
            (0.0, 1),
            (25.5, 1),
            (-47.0, 1),
            (115.0, 1),
            (0.0, -1),
            (-32.0, -1),
            (68.5, -1),
            (-145.0, -1),
        ]
        for th_true, p_true in test_cases:
            map1 = create_synthetic_single_actuator_surface(
                th_deg=th_true,
                parity=p_true,
                tec_nom_deg=75.0,
                amp_nm=200.0,
                astig_drift_nm=150.0,
                noise_nm=2.0,
                seed=abs(int(th_true * 10)) + 1,
            )
            map2 = create_synthetic_single_actuator_surface(
                th_deg=th_true,
                parity=p_true,
                tec_nom_deg=-75.0,
                amp_nm=200.0,
                astig_drift_nm=180.0,
                noise_nm=2.0,
                seed=abs(int(th_true * 10)) + 2,
            )
            res = estimate_clocking_2d_spatial(
                delta_map_primary=map1,
                delta_map_secondary=map2,
                primary_tec=1,
                secondary_tec=11,
            )
            self.assertEqual(res.parity, p_true)
            ang_err = abs(((res.clocking_angle_deg - th_true + 180.0) % 360.0) - 180.0)
            self.assertLess(ang_err, 0.15, f"Failed for theta={th_true}, p={p_true}")
            self.assertLess(res.details["disagreement_deg"], 0.25)
            self.assertGreater(res.confidence, 0.85)

    def test_correlate_sequential_modal(self):
        """
        Verify that correlate_sequential_modal recovers clocking angle and optical parity
        from separate differential Zernike vectors with minimal disagreement.
        """
        g1 = self.G_synth[:, 0]
        g11 = self.G_synth[:, 10]

        test_cases = [
            (0.0, 1),
            (35.0, 1),
            (-62.5, 1),
            (0.0, -1),
            (-28.0, -1),
            (74.0, -1),
        ]
        for th_true, p_true in test_cases:
            R = build_zernike_rotation_matrix(th_true, p_true, n_modes=36)
            dz1 = R @ g1
            dz2 = R @ g11

            res = correlate_sequential_modal(
                delta_z_1=dz1,
                delta_z_2=dz2,
                g_col_1=g1,
                g_col_2=g11,
                primary_tec=1,
                secondary_tec=11,
            )
            self.assertEqual(res.parity, p_true)
            ang_err = abs(((res.clocking_angle_deg - th_true + 180.0) % 360.0) - 180.0)
            self.assertLess(ang_err, 0.10)
            self.assertLess(res.disagreement_deg, 0.15)
            self.assertGreater(res.correlation, 0.99)

    def test_least_disagreement_arbiter_decision(self):
        """
        Verify that execute_registration_poke dry-run under ambient thermal drift
        correctly identifies that 2D Spatial Centroiding has lower disagreement than
        Modal Correlation, selects 2D Spatial as the winner, and recovers ground truth.
        """
        from mirror_control.hardware.mock_driver import MockMirrorDriver
        from mirror_control.sensors.mock_sensor import MockWavefrontSensor

        driver = MockMirrorDriver(simulate_settling_delay=False)
        sensor = MockWavefrontSensor(self.G_synth, driver=driver)

        # 1. Auto mode under drift: 2D Spatial should win on least disagreement
        reg_res = execute_registration_poke(
            sensor=sensor,
            driver=driver,
            G=self.G_synth,
            poke_pattern={1: 1.0, 11: 1.0},
            settling_time_s=1.0,
            dry_run=True,
            nominal_clocking_deg=-12.5,
            nominal_parity=-1,
            method="auto",
        )
        th_det, p_det, score = reg_res
        self.assertEqual(p_det, -1)
        self.assertAlmostEqual(th_det, -12.5, delta=0.25)
        self.assertEqual(reg_res.method, "2d_spatial")
        self.assertLess(reg_res.disagreement_deg, 0.25)
        self.assertIn("Least disagreement", reg_res.winning_reason)

        # 2. Forced modal mode
        reg_res_modal = execute_registration_poke(
            sensor=sensor,
            driver=driver,
            G=self.G_synth,
            poke_pattern={1: 1.0, 11: 1.0},
            settling_time_s=1.0,
            dry_run=True,
            nominal_clocking_deg=20.0,
            nominal_parity=1,
            method="modal",
        )
        self.assertEqual(reg_res_modal.method, "modal")
        self.assertEqual(reg_res_modal.parity, 1)

    def test_save_and_load_sequential_registration_calibration(self):
        """
        Verify persistence of calibration metadata including modal_details,
        disagreement_deg, and winning_reason.
        """
        target_file = self.calib_dir / "test_seq_calib.json"
        saved_path = save_clocking_calibration(
            filepath=target_file,
            theta_deg=-3.45,
            parity=-1,
            correlation=0.965,
            mirror_num="10",
            poke_pattern={1: 1.0, 11: 1.0},
            method="2d_spatial",
            disagreement_deg=0.04,
            winning_reason="Least disagreement: 2D Spatial (0.04°) <= Modal (1.82°)",
            spatial_details={"empirical_separation_deg": 150.04},
            modal_details={"mean_correlation": 0.88},
        )
        self.assertTrue(Path(saved_path).is_file())

        loaded = load_clocking_calibration(target_file)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["clocking_angle_deg"], -3.45)
        self.assertEqual(loaded["parity"], -1)
        self.assertEqual(loaded["registration_method"], "2d_spatial")
        self.assertEqual(loaded["disagreement_deg"], 0.04)
        self.assertIn("Least disagreement", loaded["winning_reason"])
        self.assertIn("modal_details", loaded)
        self.assertEqual(loaded["modal_details"]["mean_correlation"], 0.88)



if __name__ == "__main__":
    unittest.main()

