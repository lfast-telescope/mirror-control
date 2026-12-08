"""
mirror_control.interfaces.sensor

Standard abstract interface and data structures for wavefront sensing modalities.
All sensors output a standard 36-element Noll Zernike vector in metres OPD,
where index k-1 represents Noll mode Z_k, with Z1..Z4 zeroed as placeholders.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import time
from typing import Any, Dict, Optional
import numpy as np


@dataclass
class WavefrontMeasurement:
    """
    Standard container for all wavefront sensing modalities.

    Attributes:
        zernikes: 1D array of shape (36,) for Noll modes Z1..Z36 in metres OPD.
                 Indices 0..3 (Z1 piston, Z2 tip, Z3 tilt, Z4 defocus) are kept
                 as 0.0 placeholders.
        timestamp: Epoch timestamp of measurement acquisition (seconds).
        sensor_name: Identifier string ('interferometer', 'neural_cwfs', 'hil_sim', 'shwfs', 'mock').
        opd_map: Optional 2D OPD map in metres (e.g. 500x500 grid from interferometer).
        raw_images: Optional dictionary of raw detector frames (e.g. {'I1': arr, 'I2': arr} from CWFS).
        quality_metric: Optional scalar metric (e.g. fringe contrast, Strehl ratio, inference confidence).
        metadata: Optional sensor-specific measurement diagnostics (e.g. per-acquisition scatter).
    """
    zernikes: np.ndarray
    timestamp: float = field(default_factory=time.time)
    sensor_name: str = "unknown"
    opd_map: Optional[np.ndarray] = None
    raw_images: Optional[Dict[str, Any]] = None
    quality_metric: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        self.zernikes = np.asarray(self.zernikes, dtype=np.float64)
        if self.zernikes.shape != (36,):
            raise ValueError(f"WavefrontMeasurement zernikes must have shape (36,), got {self.zernikes.shape}")


class BaseWavefrontSensor(ABC):
    """
    Abstract base class for wavefront sensors.
    Supports strict XOR active sensor execution and passive shadow telemetry.
    """

    @abstractmethod
    def acquire_wavefront(self) -> WavefrontMeasurement:
        """
        Acquire a single wavefront measurement.
        Blocks until acquisition and feature extraction are complete.

        Returns:
            WavefrontMeasurement with 36-element Zernikes in metres OPD.
        """
        pass

    @abstractmethod
    def get_sensor_name(self) -> str:
        """Return unique identifier string for this sensor."""
        pass
