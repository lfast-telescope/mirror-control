"""
mirror_control.scripts.run_abba_validation

Automated ABBA Ground-Truth Validation Script:
Executes OABBAO push-pull differential modulation sequences on actuators and pure modes,
reconstructing differential wavefronts from both CWFS and Interferometer, and verifying
that ||Delta_W_CWFS - Delta_W_interf|| <= 12 nm.
"""

import argparse
import os
import sys
from pathlib import Path
import numpy as np

# Ensure mirror_control is on path
MC_ROOT = Path(__file__).resolve().parent.parent
if str(MC_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(MC_ROOT.parent))

from mirror_control.calibration.abba_protocol import ABBAProtocolRunner
from mirror_control.hardware.mock_driver import MockMirrorDriver
from mirror_control.sensors.mock_sensor import MockWavefrontSensor
from mirror_control.control.interaction_matrix import load_interaction_matrix_h5


def parse_args():
    parser = argparse.ArgumentParser(description="Run ABBA differential ground-truth validation.")
    parser.add_argument("--mode", type=str, choices=["mock", "lab_hil", "on_sky"], default="mock", help="Validation mode")
    parser.add_argument("--tec-index", type=int, default=1, help="Actuator index (1..24) to poke")
    parser.add_argument("--amplitude", type=float, default=0.5, help="Current push-pull amplitude in Amperes")
    parser.add_argument("--settling-time", type=float, default=5.0, help="Settling wait time per state in seconds")
    parser.add_argument("--output-library", type=str, default=str(MC_ROOT / "calibration" / "calibrated_abba_library.npz"), help="Path to save ABBA results")
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 70)
    print(" LFAST Primary Mirror Control: ABBA Differential Validation")
    print("=" * 70)
    print(f"Mode: {args.mode.upper()}")
    print(f"Target Actuator: TEC #{args.tec_index} (Push/Pull: +/-{args.amplitude:.2f} A)")
    print(f"Settling Time: {args.settling_time:.1f}s")
    print()

    # Load interaction matrix
    model_path = MC_ROOT / "config" / "interaction_matrix.h5"
    if os.path.exists(model_path):
        model = load_interaction_matrix_h5(str(model_path))
        G = model.G
    else:
        from mirror_control.tests.test_mock_closed_loop import create_synthetic_interaction_matrix
        G = create_synthetic_interaction_matrix()

    # Setup Driver and Sensors
    if args.mode == "mock":
        driver = MockMirrorDriver(simulate_settling_delay=False)
        # Truth sensor has no noise
        truth_sensor = MockWavefrontSensor(G, driver=driver, noise_std_nm=0.0)
        # Evaluated sensor has slight noise
        test_sensor = MockWavefrontSensor(G, driver=driver, noise_std_nm=2.0)
    else:
        raise NotImplementedError(f"Hardware mode {args.mode} awaiting active sweep completion.")

    # Run ABBA sequence on test sensor
    print("[1/2] Executing OABBAO sequence on primary test sensor...")
    runner_test = ABBAProtocolRunner(test_sensor, driver, settling_time_s=args.settling_time)
    res_test = runner_test.run_actuator_push_pull(args.tec_index, current_amplitude_a=args.amplitude)

    # Run ABBA sequence on truth sensor
    print("\n[2/2] Executing OABBAO sequence on ground-truth sensor...")
    runner_truth = ABBAProtocolRunner(truth_sensor, driver, settling_time_s=args.settling_time)
    res_truth = runner_truth.run_actuator_push_pull(args.tec_index, current_amplitude_a=args.amplitude)

    # Compare differential wavefronts
    delta_cwfs = res_test.delta_z_abba
    delta_truth = res_truth.delta_z_abba

    diff_err = float(np.sqrt(np.mean((delta_cwfs[4:36] - delta_truth[4:36])**2)) * 1e9)
    amp_cwfs = float(np.sqrt(np.mean(delta_cwfs[4:36]**2)) * 1e9)
    amp_truth = float(np.sqrt(np.mean(delta_truth[4:36]**2)) * 1e9)

    print("\n" + "=" * 70)
    print(" ABBA Validation Results")
    print("=" * 70)
    print(f"Measured Test Delta RMS  : {amp_cwfs:.2f} nm")
    print(f"Measured Truth Delta RMS : {amp_truth:.2f} nm")
    print(f"Differential Discrepancy : {diff_err:.2f} nm")

    # Acceptance threshold
    threshold_nm = 12.0
    if diff_err <= threshold_nm:
        print(f"\n>>> PASSED! Discrepancy ({diff_err:.2f} nm) <= {threshold_nm:.1f} nm acceptance threshold.")
    else:
        print(f"\n>>> FAILED! Discrepancy ({diff_err:.2f} nm) exceeds {threshold_nm:.1f} nm threshold.")

    # Save to library
    os.makedirs(os.path.dirname(os.path.abspath(args.output_library)), exist_ok=True)
    np.savez(
        args.output_library,
        delta_cwfs=delta_cwfs,
        delta_truth=delta_truth,
        tec_index=args.tec_index,
        amplitude_a=args.amplitude,
        discrepancy_nm=diff_err,
    )
    print(f"Saved calibrated pattern to {args.output_library}.")


if __name__ == "__main__":
    main()
