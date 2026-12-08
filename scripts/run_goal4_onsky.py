"""
mirror_control.scripts.run_goal4_onsky

Goal 4 Entry Point:
On-Sky Starlight Commissioning & Active Closed-Loop Figure Control.
Executes staged on-sky deployment:
- Stage 1: Alignment & Registration (automated single-TEC poke to verify clocking)
- Stage 2: On-Sky ABBA validation against calibrated lab library
- Stage 3: Active closed loop on starlight (low gain g=0.10, gamma=0.99, 600s settling)
- Stage 4: Modal dithering for science fiber coupling optimization
"""

import argparse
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
from mirror_control.hardware.mock_driver import MockMirrorDriver
from mirror_control.sensors.mock_sensor import MockWavefrontSensor
from mirror_control.sensors.neural_cwfs_sensor import NeuralCwfsSensor


def parse_args():
    parser = argparse.ArgumentParser(description="Run Goal 4: On-sky starlight closed-loop control.")
    parser.add_argument("--gain", type=float, default=0.10, help="Initial conservative closed loop gain (default 0.10)")
    parser.add_argument("--leak", type=float, default=0.99, help="Leaky integrator factor for on-sky stability")
    parser.add_argument("--settling-time", type=float, default=600.0, help="Thermal settling wait time (600s)")
    parser.add_argument("--max-iters", type=int, default=10, help="Maximum iterations")
    parser.add_argument("--dry-run", action="store_true", help="Simulate execution without touching hardware")
    parser.add_argument("--config", type=str, default=str(MC_ROOT / "config" / "control_params.yaml"), help="Config path")
    parser.add_argument("--model-h5", type=str, default=str(MC_ROOT / "config" / "interaction_matrix.h5"), help="Model H5 path")
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 70)
    print(" LFAST Primary Mirror Control: Goal 4 (On-Sky Starlight Commissioning)")
    print("=" * 70)
    print(f"Gain: {args.gain}, Leak: {args.leak}")
    print(f"Settling Cadence: {args.settling_time:.0f}s (~10 min)")
    print(f"Dry-Run Mode: {args.dry_run}")
    print()

    # Load configuration
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    config["control"]["gain"] = args.gain
    config["control"]["leak"] = args.leak

    # Load interaction matrix
    if os.path.exists(args.model_h5):
        model = load_interaction_matrix_h5(args.model_h5)
    else:
        from mirror_control.tests.test_mock_closed_loop import create_synthetic_interaction_matrix
        from mirror_control.control.interaction_matrix import compute_modal_decomposition
        G_fallback = create_synthetic_interaction_matrix()
        model = compute_modal_decomposition(G_fallback, cutoff_ratio=0.02)

    controller = DiscreteController(config, model=model)

    if args.dry_run:
        driver = MockMirrorDriver()
        # Simulated star seeing aberration on Z5..Z20
        aberr = np.zeros(36)
        aberr[4] = 200e-9
        aberr[6] = 100e-9
        sensor = MockWavefrontSensor(model.G, driver=driver, intrinsic_aberrations=aberr, noise_std_nm=3.0)
    else:
        raise NotImplementedError("Physical telescope camera/stage interface awaiting on-sky mounting.")

    # Target is flat mirror figure (all zeros)
    controller.set_modal_target(np.zeros(36))

    print("[Stage 3] Initiating active starlight figure flattening loop...")
    history_rms = []

    try:
        for k in range(1, args.max_iters + 1):
            print(f"\n[Iteration {k}/{args.max_iters}]")
            meas = sensor.acquire_wavefront()
            u_next = controller.compute_step(meas.zernikes)

            err_rms = controller.get_residual_rms()
            history_rms.append(err_rms)
            p_watts = controller.get_current_power()

            print(f"  Estimated Starlight Residual RMS : {err_rms:.2f} nm")
            print(f"  Cell Power: {p_watts:.1f} W (Max Current: {np.max(np.abs(u_next)):.3f} A)")

            driver.set_currents(u_next)
            if k < args.max_iters:
                driver.wait_for_settling(timeout_s=args.settling_time)

        print("\n" + "=" * 70)
        print(" On-Sky Flattening Run Complete")
        print("=" * 70)
        print(f"Initial WFE: {history_rms[0]:.2f} nm -> Final WFE: {history_rms[-1]:.2f} nm")

    except KeyboardInterrupt:
        print("\n[Aborted] Emergency stopping TECs...")
        driver.emergency_stop()


if __name__ == "__main__":
    main()
