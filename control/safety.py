"""
mirror_control.control.safety

Safety supervisor functions for primary mirror actuation:
- Current saturation clipping per channel
- Mirror cell Joule heating total power budget supervision
- Actuator command slew rate limiting
"""

import numpy as np


class SafetySupervisor:
    """
    Supervises actuator command proposals to protect the mirror substrate,
    TEC hardware, and electrical power supplies.
    """

    FULL_SCALE_CURRENT_A: float = 1.20

    def __init__(
        self,
        max_current_a: float = 1.0,
        max_power_w: float = 100.0,
        tec_resistance_ohm: float = 3.2,
        max_slew_rate_a_per_step: float = 1.0,
        current_scale_a: float = FULL_SCALE_CURRENT_A,
    ):
        self.max_current_a = float(max_current_a)
        self.max_power_w = float(max_power_w)
        self.tec_resistance_ohm = float(tec_resistance_ohm)
        self.max_slew_rate_a = float(max_slew_rate_a_per_step)
        self.current_scale_a = float(current_scale_a)

    def enforce_limits(
        self,
        u_proposed: np.ndarray,
        u_current: np.ndarray = None,
    ) -> np.ndarray:
        """
        Enforce slew rate, current limits, and total Joule heating ceiling.

        Args:
            u_proposed: Proposed normalized command vector of shape (24,).
            u_current: Current active command vector (optional, for slew limiting).

        Returns:
            Safe normalized command vector of shape (24,).
        """
        u = np.asarray(u_proposed, dtype=np.float64).copy()

        # 1. Slew rate limit (if previous command provided)
        if u_current is not None:
            delta = u - u_current
            delta_clamped = np.clip(delta, -self.max_slew_rate_a, self.max_slew_rate_a)
            u = u_current + delta_clamped

        # 2. Hard per-channel saturation
        u_clamped = np.clip(u, -self.max_current_a, self.max_current_a)

        # 3. Total Joule heating dissipation ceiling: P = sum(I^2 * R) <= P_max
        p_total = self.compute_power(u_clamped)
        if p_total > self.max_power_w and p_total > 1e-9:
            scale_factor = np.sqrt(self.max_power_w / p_total)
            u_safe = u_clamped * scale_factor
        else:
            u_safe = u_clamped

        return u_safe

    def compute_power(self, u: np.ndarray) -> float:
        """Calculate total instantaneous Joule heating power in Watts (I = current_scale_a * u)."""
        i_amps = np.asarray(u, dtype=np.float64) * self.current_scale_a
        return float(np.sum((i_amps ** 2) * self.tec_resistance_ohm))
