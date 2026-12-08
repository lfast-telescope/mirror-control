"""
mirror_control.tests.test_safety_and_shwfs_fixes

Unit tests verifying:
1. SafetySupervisor computes Joule heating P = sum((current_scale_a * cmd)^2 * R)
   with full-scale cmd=1.0 -> 1.20 A (eliminating the 1.44x underestimate).
2. DiscreteController forwards current_scale_a cleanly to SafetySupervisor.
"""

import unittest

import numpy as np

from mirror_control.control.controller import DiscreteController
from mirror_control.control.interaction_matrix import compute_modal_decomposition
from mirror_control.control.safety import SafetySupervisor
from mirror_control.tests.test_mock_closed_loop import create_synthetic_interaction_matrix


class TestSafetySupervisorPhysicalCurrentScale(unittest.TestCase):
    def test_power_uses_1p2a_full_scale_calibration(self):
        sup = SafetySupervisor(
            max_current_a=1.0,
            max_power_w=200.0,
            tec_resistance_ohm=3.2,
            max_slew_rate_a_per_step=1.0,
        )
        self.assertAlmostEqual(sup.current_scale_a, 1.20, places=9)
        u = np.ones(24, dtype=np.float64)
        # P = 24 * (1.20 * 1.0)^2 * 3.2 = 110.592 W (not 76.8 W)
        self.assertAlmostEqual(sup.compute_power(u), 24.0 * (1.20 ** 2) * 3.2, places=9)

    def test_enforce_limits_clamps_physical_power_at_100w(self):
        sup = SafetySupervisor(
            max_current_a=1.0,
            max_power_w=100.0,
            tec_resistance_ohm=3.2,
            max_slew_rate_a_per_step=1.0,
        )
        u_safe = sup.enforce_limits(np.ones(24, dtype=np.float64))
        expected_scale = np.sqrt(100.0 / (24.0 * (1.20 ** 2) * 3.2))
        np.testing.assert_allclose(u_safe, np.full(24, expected_scale), rtol=1e-9, atol=1e-9)
        self.assertAlmostEqual(sup.compute_power(u_safe), 100.0, places=9)

    def test_discrete_controller_forwards_current_scale(self):
        G = create_synthetic_interaction_matrix()
        model = compute_modal_decomposition(G, cutoff_ratio=0.02)
        cfg = {
            "control": {
                "gain": 0.08,
                "leak": 1.0,
                "max_current_a": 0.6,
                "current_scale_a": 1.20,
                "max_power_w": 100.0,
                "tec_resistance_ohm": 3.2,
                "max_slew_rate_a_per_step": 0.6,
            }
        }
        ctrl = DiscreteController(cfg, model=model)
        self.assertAlmostEqual(ctrl.safety.current_scale_a, 1.20, places=9)
        ctrl.u = np.full(24, 0.20)
        self.assertAlmostEqual(ctrl.get_current_power(), 24.0 * ((0.20 * 1.20) ** 2) * 3.2, places=9)


if __name__ == "__main__":
    unittest.main()
