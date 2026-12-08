"""
mirror_control.sensors.mock_sensor

Deterministic mock sensor simulating physical mirror response for unit testing.
"""

from typing import Optional
import numpy as np

from ..interfaces.sensor import BaseWavefrontSensor, WavefrontMeasurement
from ..interfaces.driver import BaseMirrorDriver


class MockWavefrontSensor(BaseWavefrontSensor):
    """
    Simulated wavefront sensor generating Zernikes from an interaction matrix G:
        z_meas = G @ u + z_intrinsic + noise
    Always returns a 36-element vector with Z1..Z4 set to 0.0 placeholders.
    """

    def __init__(
        self,
        G: np.ndarray,
        driver: Optional[BaseMirrorDriver] = None,
        intrinsic_aberrations: Optional[np.ndarray] = None,
        noise_std_nm: float = 0.0,
        random_seed: Optional[int] = 42,
    ):
        G = np.asarray(G, dtype=np.float64)
        if G.shape != (36, 24):
            raise ValueError(f"MockWavefrontSensor G must have shape (36, 24), got {G.shape}")
        self.G = G
        self.driver = driver
        self.noise_std_m = float(noise_std_nm) * 1e-9

        if intrinsic_aberrations is not None:
            self.intrinsic = np.asarray(intrinsic_aberrations, dtype=np.float64).copy()
            self.intrinsic[0:4] = 0.0
        else:
            self.intrinsic = np.zeros(36, dtype=np.float64)

        self.rng = np.random.default_rng(random_seed)

    def acquire_wavefront(self) -> WavefrontMeasurement:
        if self.driver is not None:
            u = self.driver.get_currents()
        else:
            u = np.zeros(24, dtype=np.float64)

        # Linear forward response
        z_response = self.G @ u

        # Add intrinsic aberrations
        z_total = z_response + self.intrinsic

        # Add Gaussian measurement noise (only to active modes Z5..Z36)
        if self.noise_std_m > 0:
            noise = self.rng.normal(0, self.noise_std_m, size=36)
            noise[0:4] = 0.0
            z_total += noise

        # Enforce zeroed placeholders
        z_total[0:4] = 0.0

        return WavefrontMeasurement(
            zernikes=z_total,
            sensor_name=self.get_sensor_name(),
            quality_metric=1.0,
        )

    def get_sensor_name(self) -> str:
        return "mock_sensor"
