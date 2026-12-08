"""
mirror_control.hardware.mock_driver

Deterministic mock driver simulating 24-channel mirror actuation for software testing.
"""

from typing import Callable, List, Optional
import numpy as np

from ..interfaces.driver import BaseMirrorDriver


class MockMirrorDriver(BaseMirrorDriver):
    """
    Mock driver recording current commands in memory.
    """

    def __init__(self, simulate_settling_delay: bool = False):
        self.currents = np.zeros(24, dtype=np.float64)
        self.history: List[np.ndarray] = []
        self.simulate_settling_delay = simulate_settling_delay
        self.emergency_stop_called = False

    def set_currents(self, currents: np.ndarray) -> None:
        c = np.asarray(currents, dtype=np.float64)
        if c.shape != (24,):
            raise ValueError(f"Expected currents shape (24,), got {c.shape}")
        self.currents = c.copy()
        self.history.append(c.copy())

    def get_currents(self) -> np.ndarray:
        return self.currents.copy()

    def wait_for_settling(
        self,
        timeout_s: float = 600.0,
        alignment_callback: Optional[Callable[[], None]] = None,
        align_interval_s: float = 60.0,
        **kwargs,
    ) -> bool:
        if alignment_callback is not None:
            # Simulate invoking the alignment callback once during settling
            alignment_callback()
        return True


    def emergency_stop(self) -> None:
        self.currents.fill(0.0)
        self.history.append(self.currents.copy())
        self.emergency_stop_called = True
