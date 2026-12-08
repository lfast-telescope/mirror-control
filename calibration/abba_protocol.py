"""
mirror_control.calibration.abba_protocol

Drift-canceling OABBAO differential push-pull sequence runner:
    State O: I = 0 A (idle baseline)
    State A: +I (or +Delta_z modal push)
    State B: -I (or -Delta_z modal pull) maintained across both B1 and B2
Uniform temporal sampling ensures centroid(A) == centroid(B), exactly canceling linear drift.
"""

from dataclasses import dataclass
from typing import Optional, Union
import numpy as np

from ..interfaces.sensor import BaseWavefrontSensor, WavefrontMeasurement
from ..interfaces.driver import BaseMirrorDriver


@dataclass
class ABBAResult:
    delta_z_abba: np.ndarray      # Reconstructed differential Zernikes (36,)
    creep_z: np.ndarray           # Creep / thermal drift during B (W_B2 - W_B1)
    baseline_drift_z: np.ndarray  # Net baseline drift (W_O2 - W_O1)
    measurements: dict            # Raw measurements dict {'O1', 'A1', 'B1', 'B2', 'A2', 'O2'}


class ABBAProtocolRunner:
    """
    Executes an automated OABBAO differential sequence on physical or simulated mirror.
    """

    def __init__(
        self,
        sensor: BaseWavefrontSensor,
        driver: BaseMirrorDriver,
        settling_time_s: float = 60.0,
    ):
        self.sensor = sensor
        self.driver = driver
        self.settling_time_s = float(settling_time_s)

    def run_actuator_push_pull(
        self,
        tec_index: int,
        current_amplitude_a: float = 0.5,
    ) -> ABBAResult:
        """
        Execute push-pull on a single actuator (1-indexed).
        """
        u_push = np.zeros(24)
        u_push[tec_index - 1] = current_amplitude_a

        u_pull = np.zeros(24)
        u_pull[tec_index - 1] = -current_amplitude_a

        return self._execute_sequence(u_push, u_pull)

    def _execute_sequence(self, u_a: np.ndarray, u_b: np.ndarray) -> ABBAResult:
        u_zero = np.zeros(24)
        raw_meas = {}

        # State O1: baseline
        print("[ABBA] State O1: Idle baseline...")
        self.driver.set_currents(u_zero)
        self.driver.wait_for_settling(self.settling_time_s)
        raw_meas["O1"] = self.sensor.acquire_wavefront()

        # State A1: push (+I)
        print("[ABBA] State A1: Command +I...")
        self.driver.set_currents(u_a)
        self.driver.wait_for_settling(self.settling_time_s)
        raw_meas["A1"] = self.sensor.acquire_wavefront()

        # State B1: pull (-I)
        print("[ABBA] State B1: Command -I...")
        self.driver.set_currents(u_b)
        self.driver.wait_for_settling(self.settling_time_s)
        raw_meas["B1"] = self.sensor.acquire_wavefront()

        # State B2: pull (-I) hold
        print("[ABBA] State B2: Hold -I...")
        self.driver.wait_for_settling(self.settling_time_s)
        raw_meas["B2"] = self.sensor.acquire_wavefront()

        # State A2: push (+I)
        print("[ABBA] State A2: Command +I...")
        self.driver.set_currents(u_a)
        self.driver.wait_for_settling(self.settling_time_s)
        raw_meas["A2"] = self.sensor.acquire_wavefront()

        # State O2: baseline return
        print("[ABBA] State O2: Return to baseline...")
        self.driver.set_currents(u_zero)
        self.driver.wait_for_settling(self.settling_time_s)
        raw_meas["O2"] = self.sensor.acquire_wavefront()

        # Compute differential Zernikes
        zA1 = raw_meas["A1"].zernikes
        zA2 = raw_meas["A2"].zernikes
        zB1 = raw_meas["B1"].zernikes
        zB2 = raw_meas["B2"].zernikes
        zO1 = raw_meas["O1"].zernikes
        zO2 = raw_meas["O2"].zernikes

        # Delta_W = 0.5 * [(W_A1 + W_A2) - (W_B1 + W_B2)]
        delta_z = 0.5 * ((zA1 + zA2) - (zB1 + zB2))
        delta_z[0:4] = 0.0

        creep_z = zB2 - zB1
        creep_z[0:4] = 0.0

        drift_z = zO2 - zO1
        drift_z[0:4] = 0.0

        print(f"[ABBA Complete] Reconstructed Delta_z RMS: {np.sqrt(np.mean(delta_z[4:36]**2))*1e9:.1f} nm, Creep RMS: {np.sqrt(np.mean(creep_z[4:36]**2))*1e9:.1f} nm")

        return ABBAResult(
            delta_z_abba=delta_z,
            creep_z=creep_z,
            baseline_drift_z=drift_z,
            measurements=raw_meas,
        )
