"""
mirror_control.scripts.run_goal2_hil_sim

Goal 2 Entry Point:
Hardware-in-the-Loop (HIL) Simulated PSF Control & Concurrent Shadow Telemetry.
Uses simulated seeing-degraded defocused PSFs generated in real-time from the mirror's
live interferogram OPD, reconstructed by nn_WFS (RODCNN), commanding physical or mock TECs,
while logging concurrent shadow telemetry against direct interferometric truth.
"""

import argparse
import datetime
import os
import sys
import time
from pathlib import Path
import numpy as np
import yaml

# Ensure mirror_control is on path
MC_ROOT = Path(__file__).resolve().parent.parent
if str(MC_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(MC_ROOT.parent))

from mirror_control.control.controller import DiscreteController
from mirror_control.control.interaction_matrix import load_interaction_matrix_h5
from mirror_control.hardware.tec_driver import TecDriver
from mirror_control.sensors.interferometer_sensor import InterferometerSensor
from mirror_control.sensors.neural_cwfs_sensor import NeuralCwfsSensor
from mirror_control.sensors.hil_sim_sensor import HilSimSensor
from mirror_control.hardware.mock_driver import MockMirrorDriver
from mirror_control.sensors.mock_sensor import MockWavefrontSensor


def parse_args():
    parser = argparse.ArgumentParser(description="Run Goal 2: HIL simulated PSF control with shadow telemetry.")
    parser.add_argument("--target-mode", type=str, choices=["pure", "random", "flat"], default="pure", help="Target type")
    parser.add_argument("--z-index", type=int, default=5, help="Noll Zernike index (5..36, Z4 omitted)")
    parser.add_argument("--amplitude", type=float, default=150.0, help="Target amplitude in nanometres")
    parser.add_argument("--gain", type=float, default=0.30, help="Closed loop integrator gain g")
    parser.add_argument("--leak", type=float, default=1.0, help="Integrator leak factor")
    parser.add_argument("--settling-time", type=float, default=600.0, help="Thermal settling wait time in seconds")
    parser.add_argument("--max-iters", type=int, default=5, help="Maximum closed-loop iterations")
    parser.add_argument("--dry-run", action="store_true", help="Simulate execution without touching active hardware")
    parser.add_argument("--config", type=str, default=str(MC_ROOT / "config" / "control_params.yaml"), help="Config YAML path")
    parser.add_argument("--pupil-config", type=str, default=str(MC_ROOT / "config" / "pupil_geometry.yaml"), help="Pupil YAML path")
    parser.add_argument("--model-h5", type=str, default=str(MC_ROOT / "config" / "interaction_matrix.h5"), help="Model H5 path")
    parser.add_argument("--checkpoint", type=str, default=r"C:\Users\lfast-admin\Documents\git\checkpoints\rodcnn\final_wfe32.0nm.pt", help="RODCNN checkpoint")
    return parser.parse_args()


def build_target_vector(mode: str, z_index: int, amplitude_nm: float, seed: int = 42) -> np.ndarray:
    z_target = np.zeros(36, dtype=np.float64)
    if mode == "pure":
        if z_index < 5 or z_index > 36:
            raise ValueError(f"Pure mode z-index must be between 5 and 36 (defocus Z4 is omitted), got {z_index}")
        z_target[z_index - 1] = float(amplitude_nm) * 1e-9
    elif mode == "random":
        rng = np.random.default_rng(seed)
        z_target[4:22] = rng.normal(0, float(amplitude_nm) * 1e-9, size=18)
    z_target[0:4] = 0.0
    return z_target


def main():
    args = parse_args()
    print("=" * 70)
    print(" LFAST Primary Mirror Control: Goal 2 (HIL Simulated PSF Control)")
    print("=" * 70)
    print(f"Target Mode: {args.target_mode.upper()} (Amplitude: {args.amplitude:.1f} nm)")
    print(f"RODCNN Checkpoint: {args.checkpoint}")
    print(f"Dry-Run Mode: {args.dry_run}")
    print()

    # Load configuration
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    config["control"]["gain"] = args.gain
    config["control"]["leak"] = args.leak

    # Load interaction matrix model
    if os.path.exists(args.model_h5):
        model = load_interaction_matrix_h5(args.model_h5)
    else:
        print(f"[Warning] Model file {args.model_h5} not found. Using synthetic fallback model for setup.")
        from mirror_control.tests.test_mock_closed_loop import create_synthetic_interaction_matrix
        from mirror_control.control.interaction_matrix import compute_modal_decomposition
        G_fallback = create_synthetic_interaction_matrix()
        model = compute_modal_decomposition(G_fallback, cutoff_ratio=0.02)

    controller = DiscreteController(config, model=model)

    # Initialize neural CWFS sensor
    neural_sensor = NeuralCwfsSensor(checkpoint_path=args.checkpoint)

    # Initialize Drivers & Sensors
    if args.dry_run:
        print("[Setup] Initializing MockMirrorDriver and MockWavefrontSensor for dry-run...")
        driver = MockMirrorDriver(simulate_settling_delay=False)
        # Mock interferometer sensor provides direct truth
        shadow_interf_sensor = MockWavefrontSensor(model.G, driver=driver)
        # Mock active sensor: uses neural sensor with mock synthetic PSF frames
        active_sensor = shadow_interf_sensor
    else:
        print("[Setup] Initializing physical TecDriver, InterferometerSensor, and HilSimSensor...")
        csv_path = config["control"].get("csv_command_path", r"C:\Users\lfast-admin\Documents\LFAST_TEC\PMC_GUI\tables\updating_eigenvalues.csv")
        driver = TecDriver(csv_path=csv_path, dry_run=False)
        shadow_interf_sensor = InterferometerSensor(mirror_num="10", num_avg=config["control"].get("align_frames_avg", 10))
        active_sensor = HilSimSensor(interferometer_sensor=shadow_interf_sensor, neural_sensor=neural_sensor)

    # Setup Target
    z_target_req = build_target_vector(args.target_mode, args.z_index, args.amplitude)
    z_target_eff = controller.set_modal_target(z_target_req)

    print()
    print(f"Target Subspace RMS (Z5..Z36): {np.sqrt(np.mean(z_target_eff[4:36]**2))*1e9:.2f} nm")
    print("-" * 70)

    history_err_cwfs = []
    history_err_interf = []
    history_discrepancy = []

    try:
        for k in range(1, args.max_iters + 1):
            print(f"\n[Iteration {k}/{args.max_iters}]")

            # 1. Acquire Wavefront from active sensor (CWFS / HIL)
            meas_active = active_sensor.acquire_wavefront()
            z_cwfs = meas_active.zernikes

            # 2. Acquire concurrent shadow telemetry from direct interferometer truth
            meas_shadow = shadow_interf_sensor.acquire_wavefront()
            z_interf = meas_shadow.zernikes

            # 3. Compute Control Feedback Step using active sensor
            u_next = controller.compute_step(z_cwfs)

            # 4. Comparative Telemetry Analysis
            err_cwfs = controller.get_residual_rms()
            # Modal discrepancy between CWFS estimate and interferometer ground truth
            discrepancy = float(np.sqrt(np.mean((z_cwfs[4:36] - z_interf[4:36])**2)) * 1e9)
            err_interf = float(np.sqrt(np.mean((z_interf[4:36] - z_target_eff[4:36])**2)) * 1e9)

            history_err_cwfs.append(err_cwfs)
            history_err_interf.append(err_interf)
            history_discrepancy.append(discrepancy)

            p_watts = controller.get_current_power()
            max_cur = float(np.max(np.abs(u_next)))

            print(f"  CWFS Active Residual RMS : {err_cwfs:.2f} nm")
            print(f"  Interferometer Truth RMS : {err_interf:.2f} nm")
            print(f"  CWFS vs. Truth Discrepancy : {discrepancy:.2f} nm")
            print(f"  Actuator Power: {p_watts:.1f} W (Max Current: {max_cur:.3f} A)")

            # Check convergence within 25 nm of ground truth
            if err_interf <= 25.0:
                print(f"  >>> Convergence achieved! Ground truth residual ({err_interf:.2f} nm) <= 25.0 nm threshold.")
                break

            # 5. Apply Actuator Currents & Wait for Settling
            driver.set_currents(u_next)
            if k < args.max_iters:
                driver.wait_for_settling(timeout_s=args.settling_time)

        print("\n" + "=" * 70)
        print(" Goal 2 HIL Closed-Loop Sequence Complete")
        print("=" * 70)
        print(f"Final Truth Residual RMS: {history_err_interf[-1]:.2f} nm")
        print(f"Final Sensor Discrepancy: {history_discrepancy[-1]:.2f} nm")

    except KeyboardInterrupt:
        print("\n[Aborted] Interrupted by user.")
        driver.emergency_stop()


if __name__ == "__main__":
    main()
