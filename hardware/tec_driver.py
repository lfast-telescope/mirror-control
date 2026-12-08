"""
mirror_control.hardware.tec_driver

File-based CSV mirror driver interfacing with the lab's PMC_GUI application.
Commands the 24 perimeter TECs by updating a monitored CSV file (e.g. updating_eigenvalues.csv).
Includes configurable thermal settling with periodic Newport SMC100 alignment.
"""

import csv
import os
import re
import time
from typing import Callable, Optional
import numpy as np

from ..interfaces.driver import BaseMirrorDriver


class TecDriver(BaseMirrorDriver):
    """
    Physical driver for 24-channel mirror cell TECs via PMC_GUI CSV file handoff.
    """

    def __init__(
        self,
        csv_path: str = r"C:\Users\lfast-admin\Documents\LFAST_TEC\PMC_GUI\tables\updating_eigenvalues.csv",
        dry_run: bool = False,
    ):
        self.csv_path = csv_path
        self.dry_run = dry_run
        self.currents = np.zeros(24, dtype=np.float64)

        # Ensure destination directory exists
        os.makedirs(os.path.dirname(os.path.abspath(self.csv_path)), exist_ok=True)

    def set_currents(self, currents: np.ndarray) -> None:
        """
        Write current vector to CSV in PMC_GUI format:
            TEC,cmd,enabled
            1,0.50,1
            ...
        """
        c = np.asarray(currents, dtype=np.float64)
        if c.shape != (24,):
            raise ValueError(f"Expected currents shape (24,), got {c.shape}")

        self.currents = c.copy()

        if self.dry_run:
            print(f"[TecDriver DRY-RUN] Commanded currents (RMS: {np.std(c):.3f} A, max: {np.max(np.abs(c)):.3f} A)")
            return

        # Write CSV atomically or directly
        rows = [["TEC", "cmd", "enabled"]]
        for i in range(24):
            rows.append([str(i + 1), f"{c[i]:.6f}", "1"])

        temp_path = self.csv_path + ".tmp"
        with open(temp_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        # Atomic rename to prevent race conditions while PMC_GUI reads
        if os.path.exists(self.csv_path):
            try:
                os.replace(temp_path, self.csv_path)
            except OSError:
                with open(self.csv_path, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerows(rows)
                if os.path.exists(temp_path):
                    os.remove(temp_path)
        else:
            os.replace(temp_path, self.csv_path)

        # Also write synchronized alias file (updating_tec.csv <-> updating_eigenvalues.csv)
        csv_dir = os.path.dirname(os.path.abspath(self.csv_path))
        base_name = os.path.basename(self.csv_path)
        if base_name == "updating_eigenvalues.csv":
            alias_path = os.path.join(csv_dir, "updating_tec.csv")
        elif base_name == "updating_tec.csv":
            alias_path = os.path.join(csv_dir, "updating_eigenvalues.csv")
        else:
            alias_path = None

        if alias_path is not None:
            try:
                alias_tmp = alias_path + ".tmp"
                with open(alias_tmp, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerows(rows)
                if os.path.exists(alias_path):
                    try:
                        os.replace(alias_tmp, alias_path)
                    except OSError:
                        with open(alias_path, "w", newline="") as f:
                            writer = csv.writer(f)
                            writer.writerows(rows)
                        if os.path.exists(alias_tmp):
                            os.remove(alias_tmp)
                else:
                    os.replace(alias_tmp, alias_path)
            except Exception as e:
                print(f"[TecDriver Warning] Could not write alias CSV {alias_path}: {e}")

    def get_currents(self) -> np.ndarray:
        return self.currents.copy()

    def wait_for_settling(
        self,
        timeout_s: float = 600.0,
        alignment_callback: Optional[Callable[[], None]] = None,
        align_interval_s: float = 60.0,
    ) -> bool:
        """
        Block until mirror thermal settling completes.
        Periodically executes alignment_callback (e.g. every 60s) to hold tip/tilt/power.
        """
        start_time = time.time()
        next_align_time = start_time + align_interval_s

        print(f"[TecDriver] Starting thermal settling wait ({timeout_s:.0f}s)...")
        while time.time() - start_time < timeout_s:
            time.sleep(1.0)
            elapsed = time.time() - start_time

            if alignment_callback is not None and time.time() >= next_align_time:
                next_align_time = time.time() + align_interval_s
                try:
                    alignment_callback()
                except Exception as e:
                    print(f"[TecDriver WARNING] Periodic alignment check failed: {e}")

        print(f"[TecDriver] Thermal settling wait complete ({timeout_s:.0f}s).")
        return True

    def emergency_stop(self) -> None:
        """Command 0.0 A to all 24 channels."""
        print("[TecDriver] EMERGENCY STOP triggered. Setting all channels to 0 A.")
        self.set_currents(np.zeros(24, dtype=np.float64))


def parse_stage_position(raw) -> float:
    """Parse an SMC100 'TP' reply (e.g. '1TP-0.012345') into a float; NaN if unparseable."""
    match = re.search(r"TP\s*([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)", str(raw))
    if match:
        return float(match.group(1))
    try:
        return float(str(raw).strip())
    except ValueError:
        return float("nan")


def create_newport_alignment_callback(
    com_port: str = "COM3",
    num_channels: int = 3,
    gain: float = 0.5,
    frames_avg: int = 10,
) -> Optional[Callable[[], None]]:
    """
    Factory creating a pluggable Newport SMC100 alignment callback for use during settling.

    The returned callable also carries:
        .read_positions() -> list of per-channel stage positions (floats, NaN on read failure)
        .stage            -> the underlying smc100 object
    so a caller can log stage positions without driving any alignment.
    """
    try:
        from LFASTfiber.libs.libNewport import smc100
        from mirror_control.interferometer.interferometer_utils import start_alignment
    except ImportError:
        try:
            from ..interferometer.interferometer_utils import start_alignment
            from LFASTfiber.libs.libNewport import smc100
        except ImportError:
            print("[Warning] Newport SMC100 libraries not available. Alignment callback disabled.")
            return None

    try:
        stage = smc100(com_port, nchannels=num_channels)
    except Exception as e:
        print(f"[Warning] Could not initialize Newport stage on {com_port}: {e}. Alignment callback disabled.")
        return None

    def alignment_callback(*args, **kwargs):
        if hasattr(alignment_callback, "enabled") and not alignment_callback.enabled and not kwargs.get("force", False):
            return
        try:
            start_alignment(iterations=1, number_frames_avg=frames_avg, s=stage, s_gain=gain)
        except Exception as e:
            print(f"[Alignment Callback Warning] Transient alignment failure: {e}")

    def read_positions():
        positions = []
        for ch in range(1, num_channels + 1):
            try:
                positions.append(parse_stage_position(stage.getPosition(channel=ch)))
            except Exception as e:
                print(f"[Newport Warning] Could not read position on channel {ch}: {e}")
                positions.append(float("nan"))
        return positions

    alignment_callback.enabled = True
    alignment_callback.read_positions = read_positions
    alignment_callback.stage = stage
    alignment_callback.realign = lambda iterations=3: start_alignment(iterations=iterations, number_frames_avg=frames_avg, s=stage, s_gain=gain)
    return alignment_callback
