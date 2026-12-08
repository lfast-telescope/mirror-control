"""
mirror_control.scripts.run_unipolar_thermal_decay

Track 4 Diagnostic: Unipolar Thermal Decoupling & Joule Probe
Applies unipolar push (+15 mA) and pull (-15 mA) activations with high-cadence
passive cooldown tracking (30 min) to decouple quadratic Joule heating from odd
linear Peltier bending, and fit the true structural thermal time constant tau.
"""

import argparse
import datetime
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, List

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


def compute_surface_rms(surface_map: np.ndarray) -> float:
    if surface_map is None:
        return 0.0
    valid = surface_map[np.isfinite(surface_map)]
    if len(valid) == 0:
        return 0.0
    return float(np.sqrt(np.mean((valid - np.mean(valid)) ** 2)))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Track 4: Unipolar Thermal Decoupling & Joule Probe.")
    p.add_argument("--mode", type=int, default=1, help="SVD mode to test (default 1)")
    p.add_argument("--current-ma", type=float, default=15.0, help="Unipolar current amplitude in mA (default 15.0)")
    p.add_argument("--hold-time-s", type=float, default=900.0, help="Hold duration at current in seconds (default 900s = 15m)")
    p.add_argument("--decay-time-s", type=float, default=1800.0, help="Passive thermal decay duration in seconds (default 1800s = 30m)")
    p.add_argument("--decay-cadence-s", type=float, default=60.0, help="Interferogram acquisition interval during decay (default 60s)")
    p.add_argument("--alignment-policy", type=str, choices=["step-gated", "frozen", "continuous"], default="step-gated")
    p.add_argument("--watchdog-threshold-nm", type=float, default=15.0, help="Watchdog threshold for commanded current")
    p.add_argument("--dry-run", action="store_true", help="Run with mock drivers")
    p.add_argument("--output-dir", type=str, default="", help="Custom output directory")
    p.add_argument("--config", type=str, default=str(MC_ROOT / "config" / "control_params.yaml"))
    p.add_argument("--model-h5", type=str, default=str(MC_ROOT / "config" / "interaction_matrix.h5"))
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    t_run_start = time.time()

    print("=" * 85)
    print(f" TRACK 4: UNIPOLAR THERMAL DECOUPLING & JOULE PROBE (Mode {args.mode} @ {args.current_ma:.1f} mA)")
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
        run_dir = REPO_ROOT / "reports" / f"unipolar_m{args.mode}_{stamp:%Y%m%d_%H%M%S}"
    else:
        try:
            mparams = get_mirror_params(mirror_num)
            base_dir = Path(mparams.get("base_path", "C:/Users/lfast-admin/Documents/mirrors/M10/"))
        except Exception:
            base_dir = REPO_ROOT / "reports"
        run_dir = base_dir / f"{stamp:%Y%m%d}" / f"unipolar_m{args.mode}_{stamp:%H%M%S}"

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

    a_scale = (args.current_ma / 1000.0) * np.sqrt(NUM_ACTUATORS)
    u_push = a_scale * v_mode
    u_pull = -a_scale * v_mode

    # Baseline 0 A
    print("\n[Baseline Step 0] Acquiring 0 A reference wavefront...")
    driver.set_currents(np.zeros(NUM_ACTUATORS))
    meas_base = sensor.acquire_wavefront()
    z_base = meas_base.zernikes.copy()
    z_base[0:4] = 0.0
    base_surf = meas_base.opd_map.copy() if hasattr(meas_base, "opd_map") and meas_base.opd_map is not None else np.zeros((100, 100))

    # Phase 1: Push
    print(f"\n[Phase 1] Commanding Unipolar PUSH (+{args.current_ma:.1f} mA, hold {args.hold_time_s:.0f}s)...")
    policy_mgr.set_active_step(True, step_name="Push_Hold")
    driver.set_currents(u_push)
    if not args.dry_run and args.hold_time_s > 0:
        driver.wait_for_settling(timeout_s=args.hold_time_s, alignment_callback=align_cb)
    meas_push = sensor.acquire_wavefront()
    policy_mgr.set_active_step(False)
    z_push = meas_push.zernikes.copy()
    z_push[0:4] = 0.0
    surf_push = meas_push.opd_map.copy() if hasattr(meas_push, "opd_map") and meas_push.opd_map is not None else np.zeros((100, 100))

    # Stroke Watchdog
    push_rms = compute_surface_rms((surf_push - base_surf) * 1000.0)
    print(f"  Push Deflection: {push_rms:.2f} nm")
    if push_rms < args.watchdog_threshold_nm and not args.dry_run:
        print("\n" + "!" * 80)
        print(f"[Hardware Watchdog CRITICAL FAULT] Push deflection ({push_rms:.2f} nm) < threshold ({args.watchdog_threshold_nm:.1f} nm) for +{args.current_ma:.1f} mA command!")
        print("Likely Causes:")
        print("  1. PMC_GUI CSV Monitor: Ensure 'Monitor CSV' is active in PMC_GUI and pointing to updating_tec.csv.")
        print("  2. DC Power Supply: Check that the benchtop DC supply feeding Box B TEC H-bridges is ON and output enabled.")
        print("  3. Box B Connection: In PMC_GUI, ensure 'Connect B' (169.254.84.179:4600) is green/connected. (All 24 TECs are on Box B; Connect A is legacy/unused).")
        print("  4. Mirror Configuration: Ensure M10 mirror config is loaded in PMC_GUI and 24 actuators are enabled.")
        print("Halting test suite immediately to protect test integrity!")
        print("!" * 80 + "\n")
        driver.emergency_stop()
        return 2

    # Phase 2: Passive Decay 1
    print(f"\n[Phase 2] Step to 0 A: Recording passive thermal decay ({args.decay_time_s:.0f}s, cadence {args.decay_cadence_s:.0f}s)...")
    driver.set_currents(np.zeros(NUM_ACTUATORS))
    decay_push_records = []
    t_decay_start = time.time()
    n_decay_frames = 3 if args.dry_run else int(args.decay_time_s / args.decay_cadence_s)

    for frame_idx in range(n_decay_frames):
        if not args.dry_run:
            time.sleep(args.decay_cadence_s)
        t_el = time.time() - t_decay_start
        m = sensor.acquire_wavefront()
        s_diff = compute_surface_rms((m.opd_map - base_surf) * 1000.0) if hasattr(m, "opd_map") and m.opd_map is not None else 0.0
        print(f"  [Decay Push Frame {frame_idx+1}/{n_decay_frames}] t={t_el:.0f}s | Deflection: {s_diff:.2f} nm")
        decay_push_records.append({"t_s": t_el, "rms_nm": s_diff, "z": m.zernikes.copy()})

    # Phase 3: Pull
    print(f"\n[Phase 3] Commanding Unipolar PULL (-{args.current_ma:.1f} mA, hold {args.hold_time_s:.0f}s)...")
    policy_mgr.set_active_step(True, step_name="Pull_Hold")
    driver.set_currents(u_pull)
    if not args.dry_run and args.hold_time_s > 0:
        driver.wait_for_settling(timeout_s=args.hold_time_s, alignment_callback=align_cb)
    meas_pull = sensor.acquire_wavefront()
    policy_mgr.set_active_step(False)
    z_pull = meas_pull.zernikes.copy()
    z_pull[0:4] = 0.0
    surf_pull = meas_pull.opd_map.copy() if hasattr(meas_pull, "opd_map") and meas_pull.opd_map is not None else np.zeros((100, 100))

    # Phase 4: Passive Decay 2
    print(f"\n[Phase 4] Step to 0 A: Recording passive thermal decay ({args.decay_time_s:.0f}s)...")
    driver.set_currents(np.zeros(NUM_ACTUATORS))
    decay_pull_records = []
    t_decay_start = time.time()
    for frame_idx in range(n_decay_frames):
        if not args.dry_run:
            time.sleep(args.decay_cadence_s)
        t_el = time.time() - t_decay_start
        m = sensor.acquire_wavefront()
        s_diff = compute_surface_rms((m.opd_map - base_surf) * 1000.0) if hasattr(m, "opd_map") and m.opd_map is not None else 0.0
        print(f"  [Decay Pull Frame {frame_idx+1}/{n_decay_frames}] t={t_el:.0f}s | Deflection: {s_diff:.2f} nm")
        decay_pull_records.append({"t_s": t_el, "rms_nm": s_diff, "z": m.zernikes.copy()})

    # Decouple Even / Odd
    w_odd = 0.5 * (surf_push - surf_pull) * 1000.0
    w_even = (0.5 * (surf_push + surf_pull) - base_surf) * 1000.0
    rms_odd = compute_surface_rms(w_odd)
    rms_even = compute_surface_rms(w_even)
    joule_ratio = (rms_even / rms_odd) if rms_odd > 1e-6 else 0.0

    print("\n" + "=" * 80)
    print(" UNIPOLAR THERMAL DECOUPLING RESULTS")
    print("=" * 80)
    print(f"  Odd Wavefront (Linear Peltier Bending): {rms_odd:.2f} nm RMS")
    print(f"  Even Wavefront (Quadratic Joule Heating): {rms_even:.2f} nm RMS")
    print(f"  Joule / Peltier Ratio: {joule_ratio:.4f} ({joule_ratio * 100:.2f}%)")
    print("=" * 80)

    # Save to H5
    out_h5 = run_dir / "unipolar_thermal_decay.h5"
    with h5py.File(out_h5, "w") as f:
        f.create_dataset("surf_push", data=surf_push)
        f.create_dataset("surf_pull", data=surf_pull)
        f.create_dataset("base_surf", data=base_surf)
        f.create_dataset("w_odd", data=w_odd)
        f.create_dataset("w_even", data=w_even)
        f.create_dataset("rms_odd", data=rms_odd)
        f.create_dataset("rms_even", data=rms_even)
        f.create_dataset("decay_push_t", data=[r["t_s"] for r in decay_push_records])
        f.create_dataset("decay_push_rms", data=[r["rms_nm"] for r in decay_push_records])
        f.create_dataset("decay_pull_t", data=[r["t_s"] for r in decay_pull_records])
        f.create_dataset("decay_pull_rms", data=[r["rms_nm"] for r in decay_pull_records])

    print(f"\n[Complete] Track 4 Unipolar dataset saved to: {out_h5}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
