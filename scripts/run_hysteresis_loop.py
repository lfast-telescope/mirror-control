"""
mirror_control.scripts.run_hysteresis_loop

Track 3 Diagnostic: Support Friction & Mechanical Hysteresis Diagnostic
Executes multi-level current staircase loops on specified SVD modes to isolate
elastostatic mirror response from Coulomb friction/stick-slip in the central
spherical bearing, whiffletree rocker pivots, and anti-rotation bracket.
"""

import argparse
import datetime
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Optional

import h5py
import numpy as np
import yaml

MC_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = MC_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mirror_control.control.interaction_matrix import load_interaction_matrix_h5
from mirror_control.hardware.mock_driver import MockMirrorDriver
from mirror_control.hardware.tec_driver import TecDriver, create_newport_alignment_callback
from mirror_control.interferometer.alignment_policy import AlignmentPolicyManager, AlignmentPolicy
from mirror_control.interferometer.config import get_mirror_params
from mirror_control.scripts.run_svd_push_pull import (
    NUM_ACTUATORS,
    NUM_ZERNIKE,
    R_PER_CHANNEL_OHMS,
    _NewportLog,
    _TeeStream,
    compute_svd_basis,
    create_synthetic_interaction_matrix,
)
from mirror_control.sensors.interferometer_sensor import InterferometerSensor
from mirror_control.sensors.mock_sensor import MockWavefrontSensor
from mirror_control.shared.manifest_utils import save_run_manifest


def compute_surface_rms(surface_map: np.ndarray) -> float:
    if surface_map is None:
        return 0.0
    valid = surface_map[np.isfinite(surface_map)]
    if len(valid) == 0:
        return 0.0
    return float(np.sqrt(np.mean((valid - np.mean(valid)) ** 2)))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Track 3: Support Friction & Mechanical Hysteresis Diagnostic.")
    p.add_argument("--mode", type=int, default=1, help="SVD mode to test (1-based, default 1)")
    p.add_argument("--max-current-ma", type=float, default=15.0, help="Maximum ladder current in mA (default 15.0)")
    p.add_argument("--current-steps", type=str, default="0,3,6,9,12,15", help="Comma-separated positive current levels in mA")
    p.add_argument("--settling-time", type=float, default=180.0, help="Settling delay per ladder step in seconds (default 180s)")
    p.add_argument("--alignment-policy", type=str, choices=["step-gated", "frozen", "continuous"], default="step-gated")
    p.add_argument("--watchdog-threshold-nm", type=float, default=10.0, help="Stroke watchdog threshold (nm) for currents >= 3 mA")
    p.add_argument("--dry-run", action="store_true", help="Run with mock drivers")
    p.add_argument("--output-dir", type=str, default="", help="Custom output directory")
    p.add_argument("--config", type=str, default=str(MC_ROOT / "config" / "control_params.yaml"))
    p.add_argument("--model-h5", type=str, default=str(MC_ROOT / "config" / "interaction_matrix.h5"))
    p.add_argument("--label", type=str, default="Track3_Hysteresis")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    t_run_start = time.time()

    print("=" * 85)
    print(f" TRACK 3: SUPPORT FRICTION & MECHANICAL HYSTERESIS DIAGNOSTIC (Mode {args.mode})")
    print("=" * 85)

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    ctrl_cfg = config.get("control", {})
    mirror_num = str(ctrl_cfg.get("mirror_num", "10"))
    csv_command_path = ctrl_cfg.get("csv_command_path", r"C:\Users\lfast-admin\Documents\LFAST_TEC\PMC_GUI\tables\updating_eigenvalues.csv")
    newport_port = ctrl_cfg.get("newport_port", "COM3")
    newport_channels = ctrl_cfg.get("newport_channels", 3)

    if os.path.exists(args.model_h5):
        nom_model = load_interaction_matrix_h5(args.model_h5)
        G_nom = nom_model.G.copy()
    else:
        G_nom = create_synthetic_interaction_matrix()

    basis_vectors = compute_svd_basis(G_nom, num_modes=NUM_ACTUATORS)
    v_mode = basis_vectors[args.mode - 1]

    stamp = datetime.datetime.now()
    if args.output_dir:
        run_dir = Path(args.output_dir)
    elif args.dry_run:
        run_dir = REPO_ROOT / "reports" / f"hysteresis_m{args.mode}_{stamp:%Y%m%d_%H%M%S}"
    else:
        try:
            mparams = get_mirror_params(mirror_num)
            base_dir = Path(mparams.get("base_path", "C:/Users/lfast-admin/Documents/mirrors/M10/"))
        except Exception:
            base_dir = REPO_ROOT / "reports"
        run_dir = base_dir / f"{stamp:%Y%m%d}" / f"hysteresis_m{args.mode}_{stamp:%H%M%S}"

    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Setup] Run manifest saved to: {run_dir / 'run_manifest.json'}")

    tee_out = _TeeStream(sys.stdout)
    sys.stdout = tee_out
    tee_out.attach(run_dir / "run_log.txt")

    align_cb = None
    newport_log = None
    if args.dry_run:
        driver = MockMirrorDriver(simulate_settling_delay=False)
        sensor = MockWavefrontSensor(G_nom, driver=driver, noise_std_nm=0.5)
    else:
        driver = TecDriver(csv_path=csv_command_path, dry_run=False)
        sensor = InterferometerSensor(
            mirror_num=mirror_num,
            session_dir=str(run_dir),
            num_avg=10,
            num_acquisitions=5,
            dry_run=False,
        )
        align_cb = create_newport_alignment_callback(com_port=newport_port, num_channels=newport_channels)
        if align_cb is not None and hasattr(align_cb, "read_positions"):
            newport_log = _NewportLog(align_cb.read_positions, run_dir, newport_channels, t_run_start)

    policy_mgr = AlignmentPolicyManager(policy=args.alignment_policy, align_cb=align_cb)

    # Build cyclic staircase ladder
    pos_levels = [float(x.strip()) for x in args.current_steps.split(",") if x.strip()]
    ladder_ma = []
    # 1. Ascending positive: 0 -> max
    for i in pos_levels:
        ladder_ma.append(i)
    # 2. Descending positive: max -> 0
    for i in reversed(pos_levels[:-1]):
        ladder_ma.append(i)
    # 3. Ascending negative: 0 -> -max
    for i in pos_levels[1:]:
        ladder_ma.append(-i)
    # 4. Descending negative: -max -> 0
    for i in reversed(pos_levels[:-1]):
        ladder_ma.append(-i)

    print(f"Staircase Steps ({len(ladder_ma)} steps): {ladder_ma}")

    # Step 0: Baseline 0 A
    driver.set_currents(np.zeros(NUM_ACTUATORS))
    meas_base = sensor.acquire_wavefront()
    z_base = meas_base.zernikes.copy()
    z_base[0:4] = 0.0
    base_surf = meas_base.opd_map.copy() if hasattr(meas_base, "opd_map") and meas_base.opd_map is not None else np.zeros((100, 100))

    results = []
    a_scale_unit = np.sqrt(NUM_ACTUATORS) / 1000.0  # converts mA to A * sqrt(24)

    for step_idx, i_ma in enumerate(ladder_ma, start=1):
        u_cmd = (i_ma * a_scale_unit) * v_mode
        is_active = bool(abs(i_ma) > 1e-3)
        policy_mgr.set_active_step(is_active, step_name=f"Step_{step_idx}_{i_ma}mA")

        print(f"\n[Step {step_idx}/{len(ladder_ma)}] Commanded: {i_ma:+.1f} mA RMS (Mode {args.mode})...")
        driver.set_currents(u_cmd)

        if not args.dry_run and args.settling_time > 0:
            driver.wait_for_settling(timeout_s=args.settling_time, alignment_callback=align_cb)

        meas = sensor.acquire_wavefront()
        policy_mgr.set_active_step(False)

        z_meas = meas.zernikes.copy()
        z_meas[0:4] = 0.0
        surf = meas.opd_map.copy() if hasattr(meas, "opd_map") and meas.opd_map is not None else np.zeros((100, 100))

        diff_surf_nm = (surf - base_surf) * 1000.0
        step_rms = compute_surface_rms(diff_surf_nm)
        print(f"  Measured surface deflection: {step_rms:.2f} nm")

        # Watchdog
        if abs(i_ma) >= 3.0 and step_rms < args.watchdog_threshold_nm and not args.dry_run:
            print("\n" + "!" * 80)
            print(f"[Hardware Watchdog CRITICAL FAULT] Measured deflection ({step_rms:.2f} nm) < threshold ({args.watchdog_threshold_nm:.1f} nm) for {i_ma:+.1f} mA command!")
            print("Likely Causes:")
            print("  1. PMC_GUI CSV Monitor: Ensure 'Monitor CSV' is active in PMC_GUI and pointing to updating_tec.csv.")
            print("  2. DC Power Supply: Check that the benchtop DC supply feeding Box B TEC H-bridges is ON and output enabled.")
            print("  3. Box B Connection: In PMC_GUI, ensure 'Connect B' (169.254.84.179:4600) is green/connected. (All 24 TECs are on Box B; Connect A is legacy/unused).")
            print("  4. Mirror Configuration: Ensure M10 mirror config is loaded in PMC_GUI and 24 actuators are enabled.")
            print("Halting test suite immediately to protect test integrity!")
            print("!" * 80 + "\n")
            driver.emergency_stop()
            return 2

        if not is_active and not args.dry_run:
            policy_mgr.evaluate_inter_test_alignment(meas.zernikes, context=f"step_{step_idx}_{i_ma}mA")

        results.append({
            "step": step_idx,
            "current_ma": i_ma,
            "surface_rms_nm": step_rms,
            "zernikes": z_meas,
        })

    # Emergency safe zeroing
    driver.set_currents(np.zeros(NUM_ACTUATORS))

    # Save results to H5
    out_h5 = run_dir / "hysteresis_data.h5"
    with h5py.File(out_h5, "w") as f:
        f.create_dataset("current_ma", data=[r["current_ma"] for r in results])
        f.create_dataset("surface_rms_nm", data=[r["surface_rms_nm"] for r in results])
        f.create_dataset("zernikes", data=np.array([r["zernikes"] for r in results]))

    print(f"\n[Complete] Track 3 Hysteresis sweep saved to: {out_h5}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
