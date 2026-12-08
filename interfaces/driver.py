"""
mirror_control.interfaces.driver

Abstract contract for primary mirror actuators (24-channel thermoelectric coolers).
"""

from abc import ABC, abstractmethod
from typing import Callable, Optional
import numpy as np


class BaseMirrorDriver(ABC):
    """
    Abstract base class for primary mirror actuator plant drivers.
    Manages 24-channel perimeter TEC current actuation and thermal settling.
    """

    @abstractmethod
    def set_currents(self, currents: np.ndarray) -> None:
        """
        Apply current command vector to the 24 TECs.

        Args:
            currents: 1D array of shape (24,) in Amperes.
        """
        pass

    @abstractmethod
    def get_currents(self) -> np.ndarray:
        """
        Query and return the currently commanded current vector.

        Returns:
            1D array of shape (24,) in Amperes.
        """
        pass

    @abstractmethod
    def wait_for_settling(
        self,
        timeout_s: float = 600.0,
        alignment_callback: Optional[Callable[[], None]] = None,
    ) -> bool:
        """
        Block until mirror thermal settling completes.

        Args:
            timeout_s: Total wait duration in seconds (default 600s, ~10 min).
            alignment_callback: Optional callable executed periodically (e.g. every 60s)
                               to correct tip/tilt/power under the interferometer.

        Returns:
            True if settling finished normally, False if interrupted or timed out.
        """
        pass

    @abstractmethod
    def emergency_stop(self) -> None:
        """
        Safely and immediately command all 24 actuator currents to zero.
        """
        pass
