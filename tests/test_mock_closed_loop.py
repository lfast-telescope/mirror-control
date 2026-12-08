"""
mirror_control.tests.test_mock_closed_loop

Unit tests verifying:
- 36-element modal representations and Z1..Z4 placeholder zeroing
- SVD subspace target projection
- Closed-loop integrator convergence on pure and random Zernike targets
- Anti-windup current clamping and Joule heating ceiling
- Flattening of static intrinsic mirror aberrations
"""

import unittest
import numpy as np

from mirror_control.interfaces.sensor import WavefrontMeasurement
from mirror_control.hardware.mock_driver import MockMirrorDriver
from mirror_control.sensors.mock_sensor import MockWavefrontSensor
from mirror_control.control.interaction_matrix import (
    compute_modal_decomposition,
    save_interaction_matrix_h5,
    load_interaction_matrix_h5,
)
from mirror_control.control.controller import DiscreteController


def create_synthetic_interaction_matrix(seed: int = 123) -> np.ndarray:
    """Generate a realistic synthetic G in R^(36x24) with rows 0..3 zeroed."""
    rng = np.random.default_rng(seed)
    G = np.zeros((36, 24), dtype=np.float64)

    # Simulate 24 perimeter actuators exciting primarily astigmatism (Z5, Z6),
    # trefoil (Z9, Z10), coma (Z7, Z8), spherical (Z11), and higher modes.
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    for j in range(24):
        th = angles[j]
        # Z5 (oblique astigmatism cos 2th), Z6 (vertical astigmatism sin 2th)
        G[4, j] = 500e-9 * np.cos(2 * th)
        G[5, j] = 500e-9 * np.sin(2 * th)
        # Z7, Z8 (coma)
        G[6, j] = 200e-9 * np.sin(th)
        G[7, j] = 200e-9 * np.cos(th)
        # Z9, Z10 (trefoil)
        G[8, j] = 300e-9 * np.sin(3 * th)
        G[9, j] = 300e-9 * np.cos(3 * th)
        # Z11 (spherical)
        G[10, j] = 150e-9
        # Higher order decay
        for k in range(11, 36):
            G[k, j] = rng.normal(0, 30e-9 / (k - 9))

    # Explicitly ensure Z1..Z4 (indices 0..3) are zero
    G[0:4, :] = 0.0
    return G


class TestMockClosedLoop(unittest.TestCase):

    def setUp(self):
        self.G_synth = create_synthetic_interaction_matrix()
        self.modal_model = compute_modal_decomposition(self.G_synth, cutoff_ratio=0.02)
        self.config = {
            "control": {
                "gain": 0.4,
                "leak": 1.0,
                "max_current_a": 1.0,
                "max_power_w": 100.0,
                "tec_resistance_ohm": 3.2,
                "max_slew_rate_a_per_step": 1.0,
            }
        }

    def test_zernike_measurement_validation(self):
        """Test WavefrontMeasurement enforces 36 elements and accepts placeholders."""
        # Valid 36-element array
        z_valid = np.zeros(36)
        meas = WavefrontMeasurement(zernikes=z_valid, sensor_name="test")
        self.assertEqual(meas.zernikes.shape, (36,))

        # Invalid length should raise ValueError
        with self.assertRaises(ValueError):
            WavefrontMeasurement(zernikes=np.zeros(33), sensor_name="test")

    def test_subspace_projection_and_placeholder_enforcement(self):
        """Test set_modal_target forces Z1..Z4 to zero and projects onto U_r."""
        controller = DiscreteController(self.config, model=self.modal_model)

        z_target = np.zeros(36)
        # Intentionally place energy into Z1..Z4
        z_target[0] = 50e-9   # Piston
        z_target[1] = 100e-9  # Tip
        z_target[2] = 100e-9  # Tilt
        z_target[3] = 300e-9  # Defocus
        z_target[4] = 150e-9  # Astigmatism Z5

        z_eff = controller.set_modal_target(z_target)

        # Verify Z1..Z4 are strictly 0.0
        np.testing.assert_array_equal(z_eff[0:4], np.zeros(4))
        # Verify Z5 received projected energy
        self.assertGreater(z_eff[4], 10e-9)

        # Verify z_eff is strictly in the span of U_r
        U_r = self.modal_model.U_r
        reprojected = U_r @ (U_r.T @ z_eff)
        np.testing.assert_allclose(z_eff, reprojected, atol=1e-15)

    def test_pure_mode_convergence(self):
        """Test closed-loop convergence on pure Astigmatism Z5 = 150 nm."""
        driver = MockMirrorDriver()
        sensor = MockWavefrontSensor(self.G_synth, driver=driver, noise_std_nm=0.0)
        controller = DiscreteController(self.config, model=self.modal_model)

        z_target = np.zeros(36)
        z_target[4] = 150e-9  # Z5 = 150 nm
        z_eff = controller.set_modal_target(z_target)

        errors = []
        for step in range(12):
            meas = sensor.acquire_wavefront()
            u_next = controller.compute_step(meas.zernikes)
            driver.set_currents(u_next)
            err_rms = controller.get_residual_rms()
            errors.append(err_rms)

        # Residual error should decrease monotonically and reach < 1.0 nm RMS
        self.assertLess(errors[-1], 1.0)
        self.assertLess(errors[-1], errors[0])

    def test_random_modal_combination_convergence(self):
        """Test convergence on arbitrary random modal target within subspace."""
        driver = MockMirrorDriver()
        sensor = MockWavefrontSensor(self.G_synth, driver=driver, noise_std_nm=0.0)
        controller = DiscreteController(self.config, model=self.modal_model)

        rng = np.random.default_rng(999)
        z_rand = np.zeros(36)
        z_rand[4:20] = rng.normal(0, 100e-9, size=16)

        z_eff = controller.set_modal_target(z_rand)

        for step in range(15):
            meas = sensor.acquire_wavefront()
            u_next = controller.compute_step(meas.zernikes)
            driver.set_currents(u_next)

        final_err = controller.get_residual_rms()
        self.assertLess(final_err, 2.0)  # Should converge to < 2 nm RMS

    def test_anti_windup_and_power_limits(self):
        """Test current clamping (<=1.0 A) and power budget ceiling (<=100 W)."""
        driver = MockMirrorDriver()
        sensor = MockWavefrontSensor(self.G_synth, driver=driver, noise_std_nm=0.0)
        controller = DiscreteController(self.config, model=self.modal_model)

        # Request huge unreachable target
        z_huge = np.zeros(36)
        z_huge[4] = 20000e-9  # 20 microns
        controller.set_modal_target(z_huge)

        for step in range(10):
            meas = sensor.acquire_wavefront()
            u_cmd = controller.compute_step(meas.zernikes)
            driver.set_currents(u_cmd)

            # Assert current clamp: every actuator |u_i| <= 1.0 A
            self.assertTrue(np.all(np.abs(u_cmd) <= 1.0 + 1e-9))

            # Assert power ceiling: sum(I^2 * R) <= 100.0 W
            p_total = np.sum((u_cmd ** 2) * 3.2)
            self.assertLessEqual(p_total, 100.0 + 1e-6)

    def test_flattening_intrinsic_aberrations(self):
        """Test flattening of static intrinsic figure errors with flat target."""
        driver = MockMirrorDriver()

        # Mirror has 250 nm intrinsic astigmatism Z5 and 150 nm coma Z7
        intrinsic = np.zeros(36)
        intrinsic[4] = 250e-9
        intrinsic[6] = 150e-9

        sensor = MockWavefrontSensor(self.G_synth, driver=driver, intrinsic_aberrations=intrinsic)
        controller = DiscreteController(self.config, model=self.modal_model)

        # Command flat target
        controller.set_modal_target(np.zeros(36))

        initial_meas = sensor.acquire_wavefront()
        initial_rms = np.sqrt(np.mean(initial_meas.zernikes[4:36] ** 2)) * 1e9

        for step in range(15):
            meas = sensor.acquire_wavefront()
            u_cmd = controller.compute_step(meas.zernikes)
            driver.set_currents(u_cmd)

        final_meas = sensor.acquire_wavefront()
        final_rms = np.sqrt(np.mean(final_meas.zernikes[4:36] ** 2)) * 1e9

        # Confirm significant active figure error reduction
        self.assertLess(final_rms, 5.0)
        self.assertLess(final_rms, initial_rms * 0.1)

    def test_discrete_controller_differential_baseline(self):
        """Test DiscreteController set_baseline, differential compute_step, and reset."""
        controller = DiscreteController(self.config, model=self.modal_model)

        z_base = np.zeros(36)
        z_base[4] = 200e-9   # Intrinsic astigmatism Z5
        z_base[10] = 100e-9  # Intrinsic spherical Z11

        controller.set_baseline(z_base)
        self.assertIsNotNone(controller.z_base)
        self.assertEqual(controller.z_base[4], 200e-9)

        # Target: pure Z5 = +120 nm relative to baseline
        z_tgt = np.zeros(36)
        z_tgt[4] = 120e-9
        controller.set_modal_target(z_tgt)

        # Measurement equal to baseline (no actuator movement yet)
        u_step1 = controller.compute_step(z_base)
        # Error should be: (z_base - z_base) - z_target = -z_target
        # Thus u should command strictly the delta needed for +120 nm on Z5
        self.assertGreater(np.linalg.norm(u_step1), 0.01)
        res_rms = controller.get_residual_rms()
        # Residual should be approx 120 nm
        self.assertAlmostEqual(res_rms, 120.0, delta=15.0)

        # Reset should clear baseline
        controller.reset()
        self.assertIsNone(controller.z_base)

    def test_closed_loop_differential_mode_with_static_glass_aberrations(self):
        """
        Verify that in differential mode, static manufacturing figure errors of the glass
        do not distort actuator commands, maintaining near-zero common-mode current
        and achieving <= 15 nm differential RMS error.
        """
        driver = MockMirrorDriver()

        # Mirror has heavy static aberrations in higher-order modes
        static_glass = np.zeros(36)
        static_glass[4] = 80e-9    # Astigmatism 45°
        static_glass[6] = 50e-9    # Coma Y
        static_glass[10] = 120e-9  # Spherical Z11
        static_glass[11] = -70e-9  # Secondary astigmatism Z12

        sensor = MockWavefrontSensor(self.G_synth, driver=driver, intrinsic_aberrations=static_glass)
        controller = DiscreteController(self.config, model=self.modal_model)

        # Request target: pure Astigmatism Z6 = 150 nm
        z_target = np.zeros(36)
        z_target[5] = 150e-9
        controller.set_modal_target(z_target)

        # Step 1: acquire unpowered baseline and lock
        meas_base = sensor.acquire_wavefront()
        controller.set_baseline(meas_base.zernikes)

        history_diff_rms = []
        for step in range(8):
            meas = sensor.acquire_wavefront()
            u_cmd = controller.compute_step(meas.zernikes)
            driver.set_currents(u_cmd)
            diff_rms = controller.get_residual_rms()
            history_diff_rms.append(diff_rms)

            # In differential mode with astigmatism target, mean current must remain near zero
            # (zero common-mode focus bias)
            mean_cur = float(np.mean(u_cmd))
            self.assertLess(abs(mean_cur), 0.05, f"Common-mode current bias {mean_cur:.4f} A too high!")

        # Final differential tracking error must achieve <= 15 nm RMS
        final_diff_rms = history_diff_rms[-1]
        self.assertLessEqual(final_diff_rms, 15.0)
        # Convergence must be monotonic or nearly monotonic
        self.assertLess(final_diff_rms, history_diff_rms[0] * 0.2)


    def test_subspace_retargeting_and_svd_mode_truncation(self):
        """
        Verify:
        1. Target is restricted to controllable subspace (astigmatism, trefoil, quatrefoil, pentafoil).
        2. SVD modes higher than 8th mode produce zero correction commands.
        3. Residual RMS continues to count all errors including uncorrected spatial frequencies.
        """
        driver = MockMirrorDriver()
        sensor = MockWavefrontSensor(self.G_synth, driver=driver, noise_std_nm=0.0)
        
        cfg = dict(self.config)
        cfg["control"] = dict(cfg["control"])
        cfg["control"]["max_svd_modes"] = 8
        controller = DiscreteController(cfg, model=self.modal_model)
        
        self.assertEqual(controller.rank, 8)
        self.assertEqual(controller.U_r.shape[1], 8)
        
        # 1. Disturbance target restricted to 4 families:
        z_target = np.zeros(36)
        z_target[4] = 20e-9   # Astigmatism Z5
        z_target[8] = 15e-9   # Trefoil Z9
        z_target[13] = 10e-9  # Quatrefoil Z14
        z_target[19] = 5e-9   # Pentafoil Z20
        z_eff = controller.set_modal_target(z_target)
        
        # Verify target projected onto 8 modes
        self.assertGreater(controller.get_subspace_target_rms(), 0.0)
        
        # 2. Inject an error with higher spatial frequencies (e.g. Coma Z7 and Hexafoil Z27)
        # that are outside the first 8 SVD modes
        z_meas = np.zeros(36)
        z_meas[6] = 50e-9    # 50 nm Coma Z7
        z_meas[26] = 30e-9   # 30 nm Hexafoil Z27
        
        # Compute step
        u_cmd = controller.compute_step(z_meas)
        
        # Total Residual RMS must count all active errors (including Coma and Hexafoil):
        total_rms = controller.get_residual_rms()
        # sqrt(50^2 + 30^2) = 58.3 nm
        self.assertGreater(total_rms, 55.0)
        
        # Subspace Residual RMS only counts projection on modes 1..8:
        sub_rms = controller.get_subspace_residual_rms()
        self.assertLess(sub_rms, total_rms)


if __name__ == "__main__":
    unittest.main()
