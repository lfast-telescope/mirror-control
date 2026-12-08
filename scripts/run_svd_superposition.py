"""
mirror_control.scripts.run_svd_superposition

Superposition, Linearity, and Asymmetry Characterization Engine for the M10 active primary mirror.
Executes drift-immune push-pull triplet sequences (+u, -u, 0 A cooldown) for:
  1. Pairwise modal combinations (Mode A, Mode B, and Combined Mode A+B)
  2. Multi-mode composite wavefront vectors (e.g. gravity/thermal shapes, Kolmogorov vectors)
  3. Single-actuator boundary and mount impulse pokes
  4. Peltier/Joule even/odd decoupling probes

Measures:
  - Linear differential response: Delta_W_odd = 0.5 * (W^+ - W^-)
  - Quadratic Joule heating distortion: Delta_W_even = 0.5 * (W^+ + W^-) - W_0
  - Relative Superposition Error (RSE %): ||Delta_W_meas - Delta_W_pred|| / ||Delta_W_pred||
  - Push/Pull Polarity Asymmetry Ratio: eta_polarity = ||Delta_W_even|| / ||Delta_W_odd||
  - Coherent Joule Cross-Power: P_cross = sum(2 * I_{i,A} * I_{i,B} * R)
  - Peak actuator channel current and headroom factor

Usage:
    python -m mirror_control.scripts.run_svd_superposition --mode-a 1 --mode-b 2 --modal-rms-ma 15.0
    python -m mirror_control.scripts.run_svd_superposition --composite "1,2,3,4,7,8" --modal-rms-ma 15.0
    python -m mirror_control.scripts.run_svd_superposition --single-actuator 4 --modal-rms-ma 15.0
    python -m mirror_control.scripts.run_svd_superposition --dry-run --mode-a 1 --mode-b 2 --settling-time 0 --cooldown-time 0
"""

import argparse
import csv
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import h5py
import numpy as np
import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

MC_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = MC_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mirror_control.control.interaction_matrix import (
    compute_modal_decomposition,
    load_interaction_matrix_h5,
)
from mirror_control.hardware.mock_driver import MockMirrorDriver
from mirror_control.hardware.tec_driver import (
    TecDriver,
    create_newport_alignment_callback,
)
from mirror_control.interferometer.alignment_policy import (
    AlignmentPolicyManager,
    AlignmentPolicy,
)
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
from mirror_control.shared.manifest_utils import (
    save_run_manifest,
    save_step_metrology,
)


def remove_low_order(surface_map: np.ndarray) -> np.ndarray:
    """Fit and subtract piston, tip, tilt, and focus (Z1-Z4) across the valid pupil."""
    if surface_map is None:
        return surface_map
    valid = ~np.isnan(surface_map)
    if not np.any(valid):
        return surface_map.copy()

    ny, nx = surface_map.shape
    y, x = np.mgrid[:ny, :nx]
    x_valid = x[valid].astype(np.float64)
    y_valid = y[valid].astype(np.float64)

    xc = np.mean(x_valid)
    yc = np.mean(y_valid)
    r_max = np.max(np.sqrt((x_valid - xc) ** 2 + (y_valid - yc) ** 2))
    if r_max <= 0:
        return surface_map.copy()

    xn = (x_valid - xc) / r_max
    yn = (y_valid - yc) / r_max
    r2 = xn ** 2 + yn ** 2

    # Linear basis for Z1-Z4: 1, xn, yn, 2*r^2 - 1
    G = np.column_stack([np.ones_like(xn), xn, yn, 2.0 * r2 - 1.0])
    coeffs, _, _, _ = np.linalg.lstsq(G, surface_map[valid], rcond=None)

    cleaned = surface_map.copy()
    cleaned[valid] -= (G @ coeffs)
    return cleaned


def compute_surface_rms(surface_map: np.ndarray) -> float:
    """Compute RMS (standard deviation) over valid non-NaN pixels."""
    if surface_map is None:
        return 0.0
    valid = ~np.isnan(surface_map)
    if not np.any(valid):
        return 0.0
    vals = surface_map[valid]
    return float(np.sqrt(np.mean((vals - np.mean(vals)) ** 2)))


def compute_azimuthal_asymmetry(surface_map: np.ndarray, target_m: int = 2) -> float:
    """
    Compute spatial harmonic asymmetry index A_spatial.
    Measures power fraction leaking into non-target azimuthal harmonics.
    """
    if surface_map is None:
        return 0.0
    valid = ~np.isnan(surface_map)
    if not np.any(valid):
        return 0.0

    ny, nx = surface_map.shape
    y, x = np.mgrid[:ny, :nx]
    xc, yc = np.mean(x[valid]), np.mean(y[valid])
    r = np.sqrt((x - xc) ** 2 + (y - yc) ** 2)
    theta = np.arctan2(y - yc, x - xc)

    r_valid = r[valid]
    th_valid = theta[valid]
    vals = surface_map[valid]

    # Target harmonic projection
    c_target = np.sum(vals * np.cos(target_m * th_valid))
    s_target = np.sum(vals * np.sin(target_m * th_valid))
    p_target = c_target ** 2 + s_target ** 2

    # Total non-piston power
    p_total = np.sum((vals - np.mean(vals)) ** 2)
    if p_total < 1e-12:
        return 0.0

    # Fraction of variance outside target harmonic
    # Normalized so A_spatial in [0, 1]
    norm_factor = 2.0 / len(vals)
    p_target_norm = (p_target * norm_factor) / p_total
    asymmetry = max(0.0, min(1.0, 1.0 - p_target_norm))
    return float(asymmetry)


def build_command_vectors(
    basis_vectors: np.ndarray,
    args: argparse.Namespace,
) -> Dict[str, np.ndarray]:
    """
    Construct actuator current vectors u_A, u_B, and u_comb based on test arguments.
    Ensures exact scaling to commanded RMS or peak current.
    """
    num_actuators = NUM_ACTUATORS
    vectors: Dict[str, np.ndarray] = {}

    target_rms_a = (args.modal_rms_ma / 1000.0)
    a_scale = target_rms_a * np.sqrt(num_actuators)

    if args.single_actuator > 0:
        # Campaign D: Single actuator boundary poke
        act_idx = args.single_actuator - 1
        u = np.zeros(num_actuators, dtype=np.float64)
        u[act_idx] = target_rms_a * np.sqrt(num_actuators)
        vectors["A"] = u
        vectors["label_A"] = f"Actuator_{args.single_actuator}"
        return vectors

    if args.composite:
        # Campaign B: Multi-mode composite vector
        if args.composite == "full14":
            modes = list(range(1, 15))
            # Kolmogorov spectral roll-off c_k ~ 1 / k^(5/6)
            weights = [1.0 / (k ** (5.0 / 6.0)) for k in modes]
        elif args.composite == "full8":
            modes = list(range(1, 9))
            # Kolmogorov spectral roll-off c_k ~ 1 / k^(5/6)
            weights = [1.0 / (k ** (5.0 / 6.0)) for k in modes]
        else:
            modes = [int(m.strip()) for m in args.composite.split(",") if m.strip()]
            if args.composite_weights:
                weights = [float(w.strip()) for w in args.composite_weights.split(",") if w.strip()]
            else:
                # Realistic telescope shape roll-off ~ 1 / k^1.2
                weights = [1.0 / (k ** 1.2) for k in modes]

        u_comp = np.zeros(num_actuators, dtype=np.float64)
        for m_idx, w in zip(modes, weights):
            u_comp += w * basis_vectors[m_idx - 1]

        # Normalize to target RMS
        cur_rms = np.sqrt(np.mean(u_comp ** 2))
        if cur_rms > 1e-12:
            u_comp = (u_comp / cur_rms) * target_rms_a

        if args.peak_stress_ma > 0:
            # Scale to peak stress while respecting headroom
            peak_target_a = args.peak_stress_ma / 1000.0
            cur_peak = np.max(np.abs(u_comp))
            if cur_peak > 1e-12:
                u_comp = (u_comp / cur_peak) * peak_target_a

        vectors["A"] = u_comp
        vectors["label_A"] = f"Composite_{len(modes)}modes"
        return vectors

    # Pairwise superposition (Mode A and Mode B)
    idx_a = args.mode_a - 1
    idx_b = args.mode_b - 1

    v_a = basis_vectors[idx_a]
    v_b = basis_vectors[idx_b]

    if getattr(args, "iso_amplitude", False):
        # Iso-Amplitude Superposition:
        # Scale isolated modes to target_rms / sqrt(2) so each mode operates at identical
        # per-actuator amplitude in isolated vs combined states, eliminating saturation mismatch.
        u_a = (a_scale / np.sqrt(2.0)) * v_a
        u_b = (a_scale / np.sqrt(2.0)) * v_b
        u_comb = u_a + u_b
        print(f"[Setup] Iso-Amplitude Superposition active:")
        print(f"        Isolated Mode A: {np.sqrt(np.mean(u_a**2))*1000.0:.2f} mA RMS")
        print(f"        Isolated Mode B: {np.sqrt(np.mean(u_b**2))*1000.0:.2f} mA RMS")
        print(f"        Combined A+B:    {np.sqrt(np.mean(u_comb**2))*1000.0:.2f} mA RMS")
    else:
        # Command vectors for isolated modes
        u_a = a_scale * v_a
        u_b = a_scale * v_b

        # Combined command vector normalized so RMS(u_comb) == target_rms_a
        # For orthonormal vectors v_a, v_b: ||v_a + v_b||_2 = sqrt(2)
        u_comb = a_scale * (args.weight_a * v_a + args.weight_b * v_b)
        comb_rms = np.sqrt(np.mean(u_comb ** 2))
        if comb_rms > 1e-12:
            u_comb = (u_comb / comb_rms) * target_rms_a

    vectors["A"] = u_a
    vectors["B"] = u_b
    vectors["comb"] = u_comb
    vectors["label_A"] = f"Mode_{args.mode_a}"
    vectors["label_B"] = f"Mode_{args.mode_b}"
    vectors["label_comb"] = f"Comb_M{args.mode_a}+M{args.mode_b}"

    return vectors


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="M10 Active Mirror Superposition, Linearity, and Asymmetry Characterization Engine.")
    p.add_argument("--mode-a", type=int, default=1, help="First SVD mode (1-based, default 1)")
    p.add_argument("--mode-b", type=int, default=2, help="Second SVD mode (1-based, default 2)")
    p.add_argument("--weight-a", type=float, default=1.0, help="Weight for mode A in combination (default 1.0)")
    p.add_argument("--weight-b", type=float, default=1.0, help="Weight for mode B in combination (default 1.0)")
    p.add_argument("--composite", type=str, default="", help="Comma-separated mode indices or 'full14' for multi-mode composite")
    p.add_argument("--composite-weights", type=str, default="", help="Comma-separated modal weights for composite vector")
    p.add_argument("--single-actuator", type=int, default=0, help="Single actuator index (1-24) for boundary/mount impulse test")
    p.add_argument("--modal-rms-ma", type=float, default=15.0, help="Target uniform RMS current in mA (default 15.0)")
    p.add_argument("--peak-stress-ma", type=float, default=0.0, help="Optional peak actuator current target in mA")
    p.add_argument("--iso-amplitude", action="store_true", help="Scale isolated modes to target_rms / sqrt(2) to match per-mode amplitude of combination")
    p.add_argument("--alignment-policy", type=str, choices=["step-gated", "frozen", "continuous"], default="step-gated", help="Newport stage policy: 'step-gated' (default), 'frozen', or 'continuous'")
    p.add_argument("--watchdog-threshold-nm", type=float, default=12.0, help="Hardware stroke watchdog threshold (nm) for currents >= 3 mA (default 12.0 nm)")
    p.add_argument("--settling-time", type=float, default=360.0, help="Thermal settling delay for push/pull in seconds (default 360s)")
    p.add_argument("--cooldown-time", type=float, default=180.0, help="0 A cooldown between activations in seconds (default 180s)")
    p.add_argument("--decoupling-probe", action="store_true", help="Execute Block C3 Peltier/Joule even/odd decoupling probe")
    p.add_argument("--extended-decay-min", type=float, default=0.0, help="Extended post-test cooldown tracking in minutes (e.g. 45 min)")
    p.add_argument("--enable-alignment", dest="enable_alignment", action="store_true", default=True, help="Enable Newport SMC100 stage alignment according to policy (default: True)")
    p.add_argument("--no-alignment", dest="enable_alignment", action="store_false", help="Disable Newport SMC100 stage alignment")
    p.add_argument("--require-alignment", action="store_true", help="Abort with exit code 3 if Newport alignment fails")
    p.add_argument("--log-newport", action="store_true", help="Log Newport SMC100 stage positions each step")
    p.add_argument("--output-dir", type=str, default="", help="Run output folder")
    p.add_argument("--dry-run", action="store_true", help="Simulate hardware and interferometer for testing")
    p.add_argument("--config", type=str, default=str(MC_ROOT / "config" / "control_params.yaml"), help="Control params YAML path")
    p.add_argument("--model-h5", type=str, default=str(MC_ROOT / "config" / "interaction_matrix.h5"), help="Nominal interaction matrix H5 path")
    p.add_argument("--label", type=str, default="", help="Free-text label for manifest and logging")
    p.add_argument("--acquisitions-per-step", type=int, default=5, help="Number of 4Sight acquisitions averaged per step (default 5)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    t_run_start = time.time()

    print("=" * 85)
    print(" LFAST PRIMARY MIRROR CONTROL: MODAL SUPERPOSITION & ASYMMETRY CHARACTERIZATION")
    print("=" * 85)
    print(f"Target RMS Current: {args.modal_rms_ma:.2f} mA | Settling: {args.settling_time:.1f} s | Cooldown: {args.cooldown_time:.1f} s")
    if args.single_actuator > 0:
        print(f"Test Type: Single Actuator Boundary Poke (Actuator #{args.single_actuator})")
    elif args.composite:
        print(f"Test Type: Multi-Mode Composite Wavefront ({args.composite})")
    elif args.decoupling_probe:
        print(f"Test Type: Block C3 Peltier/Joule Decoupling Probe (Mode {args.mode_a})")
    else:
        print(f"Test Type: Pairwise Triplet Superposition (Mode {args.mode_a} + Mode {args.mode_b})")
    print(f"Dry Run: {args.dry_run} | Alignment: {args.enable_alignment}")
    print()

    # Load configuration
    config: Dict[str, Any] = {"control": {}}
    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}

    ctrl_cfg = config.get("control", {})
    mirror_num = str(ctrl_cfg.get("mirror_num", "10"))
    csv_command_path = ctrl_cfg.get("csv_command_path", r"C:\Users\lfast-admin\Documents\LFAST_TEC\PMC_GUI\tables\updating_eigenvalues.csv")
    newport_port = ctrl_cfg.get("newport_port", "COM3")
    newport_channels = ctrl_cfg.get("newport_channels", 3)

    # Load interaction matrix
    if os.path.exists(args.model_h5):
        nom_model = load_interaction_matrix_h5(args.model_h5)
        G_nom = nom_model.G.copy()
    else:
        G_nom = create_synthetic_interaction_matrix()

    U_svd, S_svd, Vt_svd = np.linalg.svd(G_nom, full_matrices=False)
    basis_vectors = compute_svd_basis(G_nom, num_modes=NUM_ACTUATORS)

    # Build commanded vectors
    cmd_dict = build_command_vectors(basis_vectors, args)

    # Output directory setup
    stamp = datetime.datetime.now()
    if args.output_dir:
        run_dir = Path(args.output_dir)
    elif args.dry_run:
        run_dir = REPO_ROOT / "reports" / f"superposition_{stamp:%Y%m%d_%H%M%S}"
    else:
        try:
            mparams = get_mirror_params(mirror_num)
            base_dir = Path(mparams.get("base_path", "C:/Users/lfast-admin/Documents/mirrors/M10/"))
        except Exception:
            base_dir = REPO_ROOT / "reports"
        run_dir = base_dir / f"{stamp:%Y%m%d}" / f"superpos_{stamp:%H%M%S}"

    run_dir.mkdir(parents=True, exist_ok=True)

    tee_out = _TeeStream(sys.stdout)
    tee_err = _TeeStream(sys.stderr, tee_out._shared)
    sys.stdout = tee_out
    sys.stderr = tee_err
    tee_out.attach(run_dir / "run_log.txt")

    # Drivers and Sensors setup
    alignment_active = False
    align_cb = None
    newport_log: Optional[_NewportLog] = None

    if args.dry_run:
        driver = MockMirrorDriver(simulate_settling_delay=False)
        sensor = MockWavefrontSensor(G_nom, driver=driver, noise_std_nm=0.5)
    else:
        driver = TecDriver(csv_path=csv_command_path, dry_run=False)
        sensor = InterferometerSensor(
            mirror_num=mirror_num,
            session_dir=str(run_dir),
            num_avg=10,
            num_acquisitions=args.acquisitions_per_step,
            dry_run=False,
        )

        if args.enable_alignment:
            align_cb = create_newport_alignment_callback(com_port=newport_port, num_channels=newport_channels)
            if align_cb is not None:
                alignment_active = True
                print("[Setup] Newport SMC100 stage alignment bound successfully.")
            elif args.require_alignment:
                print("[Setup ERROR] Newport alignment required but unavailable; aborting.")
                return 3

        if (args.log_newport or args.enable_alignment) and align_cb is not None and hasattr(align_cb, "read_positions"):
            newport_log = _NewportLog(align_cb.read_positions, run_dir, newport_channels, t_run_start)

    policy_mgr = AlignmentPolicyManager(
        policy=args.alignment_policy,
        align_cb=align_cb,
    )

    # Save manifest
    manifest_params = {
        "test_type": "MODAL_SUPERPOSITION",
        "mode_a": args.mode_a,
        "mode_b": args.mode_b,
        "modal_rms_ma": args.modal_rms_ma,
        "iso_amplitude": getattr(args, "iso_amplitude", False),
        "alignment_policy": args.alignment_policy,
        "settling_time_s": args.settling_time,
        "cooldown_time_s": args.cooldown_time,
        "composite": args.composite,
        "single_actuator": args.single_actuator,
        "decoupling_probe": args.decoupling_probe,
        "dry_run": args.dry_run,
        "label": args.label,
    }
    manifest_path = save_run_manifest(
        manifest_dir=str(run_dir),
        sweep_params=manifest_params,
        z_target=np.zeros(NUM_ZERNIKE),
        mirror_num=mirror_num,
    )
    print(f"[Setup] Run manifest saved to: {manifest_path}")

    # Initialize 0 A
    driver.set_currents(np.zeros(NUM_ACTUATORS, dtype=np.float64))

    # Pre-alignment passes
    if alignment_active and align_cb is not None:
        print("[Setup] Performing initial Newport alignment passes (11 passes)...")
        try:
            if hasattr(align_cb, "realign"):
                align_cb.realign(iterations=11)
            else:
                for _ in range(11):
                    align_cb(force=True)
        except Exception as e:
            print(f"[Setup Alignment Warning] Initial alignment error: {e}")

    # Step 0: Baseline 0 A
    print("\n[Baseline Step 0] Acquiring 0 A reference wavefront...")
    meas_base = sensor.acquire_wavefront()
    z_base = meas_base.zernikes.copy()
    z_base[0:4] = 0.0
    base_surf = meas_base.opd_map.copy() if hasattr(meas_base, "opd_map") and meas_base.opd_map is not None else None
    if base_surf is None:
        ny, nx = 100, 100
        y_grid, x_grid = np.mgrid[:ny, :nx]
        xn = (x_grid - 50.0) / 40.0
        yn = (y_grid - 50.0) / 40.0
        r2 = xn ** 2 + yn ** 2
        mask = r2 <= 1.0
        base_surf = np.full((ny, nx), np.nan, dtype=np.float64)
        base_surf[mask] = 0.0
    np.save(run_dir / "baseline_surface.npy", base_surf)
    np.save(run_dir / "z_base.npy", z_base)

    surfaces_data: Dict[str, Any] = {"base": base_surf}
    metrics: Dict[str, Any] = {}
    step_num = 1

    def execute_activation(u_cmd: np.ndarray, name: str, settle_s: float) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        nonlocal step_num
        p_watts = float(R_PER_CHANNEL_OHMS * np.sum(u_cmd ** 2))
        max_i_ma = float(np.max(np.abs(u_cmd))) * 1000.0
        is_active = bool(np.max(np.abs(u_cmd)) > 1e-6)
        print(f"\n[Step {step_num}] Command {name} (Peak: {max_i_ma:.1f} mA, Power: {p_watts * 1000.0:.1f} mW)...")

        if policy_mgr is not None:
            policy_mgr.set_active_step(is_active, step_name=name)

        driver.set_currents(u_cmd)
        t_cmd = time.time()
        if not args.dry_run and settle_s > 0:
            driver.wait_for_settling(timeout_s=settle_s, alignment_callback=align_cb)

        meas = sensor.acquire_wavefront()
        if policy_mgr is not None:
            policy_mgr.set_active_step(False, step_name=name)

        z_meas = meas.zernikes.copy()
        z_meas[0:4] = 0.0
        surf = meas.opd_map.copy() if hasattr(meas, "opd_map") and meas.opd_map is not None else None
        if surf is None:
            ny, nx = 100, 100
            y_grid, x_grid = np.mgrid[:ny, :nx]
            xn = (x_grid - 50.0) / 40.0
            yn = (y_grid - 50.0) / 40.0
            r2 = xn ** 2 + yn ** 2
            mask = r2 <= 1.0
            surf = np.full((ny, nx), np.nan, dtype=np.float64)
            surf[mask] = (
                z_meas[4] * (2.0 * xn[mask] * yn[mask]) +
                z_meas[5] * (xn[mask] ** 2 - yn[mask] ** 2) +
                z_meas[6] * (3.0 * r2[mask] - 2.0) * yn[mask] +
                z_meas[7] * (3.0 * r2[mask] - 2.0) * xn[mask]
            ) * 1e6

        # Hardware Stroke Watchdog Check
        cmd_rms_ma = float(np.sqrt(np.mean(u_cmd ** 2)) * 1000.0)
        if cmd_rms_ma >= 3.0:
            if surf is not None and base_surf is not None:
                # Both surf and base_surf are in micrometers; remove tilt/piston and convert to nm
                diff_surf_nm = remove_low_order((surf - base_surf) * 1000.0)
                step_diff_nm = compute_surface_rms(diff_surf_nm)
            else:
                step_diff_nm = 0.0
            print(f"[Watchdog] Commanded: {cmd_rms_ma:.2f} mA RMS | Measured deflection: {step_diff_nm:.2f} nm (threshold: {args.watchdog_threshold_nm:.1f} nm)")
            if step_diff_nm < args.watchdog_threshold_nm and not args.dry_run:
                print("\n" + "!" * 80)
                print(f"[Hardware Watchdog CRITICAL FAULT] Measured deflection ({step_diff_nm:.2f} nm) < threshold ({args.watchdog_threshold_nm:.1f} nm) for {cmd_rms_ma:.1f} mA command!")
                print("Likely Causes:")
                print("  1. PMC_GUI CSV Monitor: Ensure 'Monitor CSV' is active in PMC_GUI and pointing to updating_tec.csv.")
                print("  2. DC Power Supply: Check that the benchtop DC supply feeding Box B TEC H-bridges is ON and output enabled.")
                print("  3. Box B Connection: In PMC_GUI, ensure 'Connect B' (169.254.84.179:4600) is green/connected. (All 24 TECs are on Box B; Connect A is legacy/unused).")
                print("  4. Mirror Configuration: Ensure M10 mirror config is loaded in PMC_GUI and 24 actuators are enabled.")
                print("Halting test suite immediately to protect test integrity!")
                print("!" * 80 + "\n")
                driver.emergency_stop()
                sys.exit(2)

        # Step-Gated Alignment:
        # Stages are strictly frozen during all intra-test steps (push, pull, and intermediate cooldowns)
        # to ensure Mode A, Mode B, and Combined Mode share identical physical stage coordinates,
        # completely preventing stage-induced differential coma artifacts between trials.
        # Realignment is gated exclusively during the interval between suite tests (at final 0 A cooldown).
        align_passes_run = 0
        if not is_active and not args.dry_run and args.enable_alignment and policy_mgr is not None:
            if ("comb" in name or step_num >= 9) and args.alignment_policy == "step-gated":
                realigned = policy_mgr.evaluate_inter_test_alignment(meas.zernikes, context=f"step_{step_num}_{name}")
                if realigned:
                    align_passes_run = policy_mgr.passes_per_realign
                    # Re-acquire wavefront so final step data records the post-aligned optical baseline
                    meas_post = sensor.get_measurement()
                    if meas_post and meas_post.zernikes is not None:
                        meas = meas_post
                        z_meas = meas_post.zernikes.copy()
                        surf = meas_post.surface
            elif args.alignment_policy == "continuous":
                policy_mgr.evaluate_inter_test_alignment(meas.zernikes, context=f"step_{step_num}_{name}")

        pos = newport_log.record(name, step_num) if newport_log else None

        # Log step metrology
        _log_superposition_telemetry(
            run_dir=run_dir,
            step=step_num,
            meas=meas,
            z_meas=z_meas,
            z_base=z_base,
            u_cmd=u_cmd,
            t_run_start=t_run_start,
            t_last_cmd=t_cmd,
            align_count=align_passes_run,
            stage_pos=pos,
            config=config,
            tag=name,
        )

        step_dir = run_dir / f"step_{step_num}"
        step_dir.mkdir(parents=True, exist_ok=True)
        np.save(step_dir / "z_meas.npy", z_meas)
        if surf is not None:
            np.save(step_dir / "averaged_surface.npy", surf)

        step_num += 1
        return z_meas, surf

    try:
        if args.decoupling_probe:
            # Block C3: Decoupling probe for Mode A
            u_a = cmd_dict["A"]
            z_plus, s_plus = execute_activation(u_a, "push_modeA", args.settling_time)
            z_minus, s_minus = execute_activation(-u_a, "pull_modeA", args.settling_time)
            z_cool, s_cool = execute_activation(np.zeros(NUM_ACTUATORS), "cooldown_0A", args.cooldown_time)

            # In-Phase Symmetric Drive (+u, +u equivalent to heating both polarities)
            z_sym, s_sym = execute_activation(np.abs(u_a), "symmetric_joule_drive", args.settling_time)

            if s_plus is not None and s_minus is not None:
                # Odd Peltier component (in nm)
                diff_odd = 0.5 * (s_plus - s_minus) * 1000.0
                diff_odd = remove_low_order(diff_odd)

                # Even Joule component (in nm)
                if base_surf is not None:
                    diff_even = (0.5 * (s_plus + s_minus) - base_surf) * 1000.0
                    diff_even = remove_low_order(diff_even)
                else:
                    diff_even = 0.5 * (s_plus + s_minus) * 1000.0

                rms_odd = compute_surface_rms(diff_odd)
                rms_even = compute_surface_rms(diff_even)
                eta_pol = (rms_even / rms_odd) if rms_odd > 1e-12 else 0.0

                surfaces_data["diff_odd"] = diff_odd
                surfaces_data["diff_even"] = diff_even
                metrics["polarity_asymmetry_ratio"] = float(eta_pol)
                metrics["rms_odd_nm"] = float(rms_odd)
                metrics["rms_even_nm"] = float(rms_even)
                print(f"\n[Decoupling Probe] Odd Peltier RMS: {rms_odd:.2f} nm | Even Joule RMS: {rms_even:.2f} nm | Polarity Asymmetry eta: {eta_pol:.4f}")

            if args.extended_decay_min > 0:
                print(f"\n[Thermal Decay] Starting {args.extended_decay_min:.1f} minute post-test 0 A tracking...")
                is_mock = args.dry_run or args.settling_time <= 0
                decay_steps = 2 if is_mock else int(args.extended_decay_min * 6)  # every 10s
                decay_sleep = 0.0 if is_mock else 10.0
                for d_i in range(decay_steps):
                    if decay_sleep > 0:
                        time.sleep(decay_sleep)
                    meas_d = sensor.acquire_wavefront()
                    z_d = meas_d.zernikes.copy()
                    _log_superposition_telemetry(
                        run_dir=run_dir,
                        step=step_num,
                        meas=meas_d,
                        z_meas=z_d,
                        z_base=z_base,
                        u_cmd=np.zeros(NUM_ACTUATORS),
                        t_run_start=t_run_start,
                        t_last_cmd=time.time(),
                        align_count=0,
                        stage_pos=None,
                        config=config,
                        tag=f"decay_{d_i}",
                    )
                    step_num += 1

        elif "comb" in cmd_dict:
            # Pairwise Superposition Triplet (Mode A, Mode B, Combined A+B)
            # 1. Mode A
            print("\n>>> SUB-SEQUENCE 1: Mode A Push-Pull")
            z_a_p, s_a_p = execute_activation(cmd_dict["A"], "push_modeA", args.settling_time)
            z_a_m, s_a_m = execute_activation(-cmd_dict["A"], "pull_modeA", args.settling_time)
            z_a_0, s_a_0 = execute_activation(np.zeros(NUM_ACTUATORS), "cooldown_modeA", args.cooldown_time)

            # 2. Mode B
            print("\n>>> SUB-SEQUENCE 2: Mode B Push-Pull")
            z_b_p, s_b_p = execute_activation(cmd_dict["B"], "push_modeB", args.settling_time)
            z_b_m, s_b_m = execute_activation(-cmd_dict["B"], "pull_modeB", args.settling_time)
            z_b_0, s_b_0 = execute_activation(np.zeros(NUM_ACTUATORS), "cooldown_modeB", args.cooldown_time)

            # 3. Combined A+B
            print("\n>>> SUB-SEQUENCE 3: Combined Mode (A+B) Push-Pull")
            z_c_p, s_c_p = execute_activation(cmd_dict["comb"], "push_combAB", args.settling_time)
            z_c_m, s_c_m = execute_activation(-cmd_dict["comb"], "pull_combAB", args.settling_time)
            z_c_0, s_c_0 = execute_activation(np.zeros(NUM_ACTUATORS), "cooldown_combAB", args.cooldown_time)

            if s_a_p is not None and s_b_p is not None and s_c_p is not None:
                # Differential surfaces in nm
                diff_a = remove_low_order(0.5 * (s_a_p - s_a_m) * 1000.0)
                diff_b = remove_low_order(0.5 * (s_b_p - s_b_m) * 1000.0)
                diff_c = remove_low_order(0.5 * (s_c_p - s_c_m) * 1000.0)

                # Linear prediction for combination:
                # Based on vector projection factor alpha_a, alpha_b
                # u_comb = alpha_a * u_a + alpha_b * u_b
                # Here ||u_a||_rms = ||u_b||_rms = ||u_comb||_rms = I_target, so alpha_a = alpha_b = 1 / sqrt(2)
                alpha_a = np.dot(cmd_dict["comb"], cmd_dict["A"]) / np.dot(cmd_dict["A"], cmd_dict["A"])
                alpha_b = np.dot(cmd_dict["comb"], cmd_dict["B"]) / np.dot(cmd_dict["B"], cmd_dict["B"])

                pred_c = alpha_a * diff_a + alpha_b * diff_b
                error_c = diff_c - pred_c

                rms_pred = compute_surface_rms(pred_c)
                rms_meas = compute_surface_rms(diff_c)
                rms_error = compute_surface_rms(error_c)
                rse_pct = (rms_error / rms_pred * 100.0) if rms_pred > 1e-12 else 0.0

                # Even-order Joule distortion
                even_a = remove_low_order((0.5 * (s_a_p + s_a_m) - (base_surf if base_surf is not None else 0.0)) * 1000.0)
                even_b = remove_low_order((0.5 * (s_b_p + s_b_m) - (base_surf if base_surf is not None else 0.0)) * 1000.0)
                even_c = remove_low_order((0.5 * (s_c_p + s_c_m) - (base_surf if base_surf is not None else 0.0)) * 1000.0)

                eta_pol_a = compute_surface_rms(even_a) / max(compute_surface_rms(diff_a), 1e-12)
                eta_pol_b = compute_surface_rms(even_b) / max(compute_surface_rms(diff_b), 1e-12)
                eta_pol_c = compute_surface_rms(even_c) / max(compute_surface_rms(diff_c), 1e-12)

                # Spatial harmonic asymmetry
                asym_a = compute_azimuthal_asymmetry(diff_a, target_m=2)
                asym_b = compute_azimuthal_asymmetry(diff_b, target_m=2)
                asym_c = compute_azimuthal_asymmetry(diff_c, target_m=2)
                delta_asym = asym_c - 0.5 * (asym_a + asym_b)

                # Coherent Joule cross-power
                p_cross_w = float(np.sum(2.0 * cmd_dict["A"] * cmd_dict["B"] * R_PER_CHANNEL_OHMS))
                peak_i_ma = float(np.max(np.abs(cmd_dict["comb"]))) * 1000.0

                # Out-of-band and In-band modal leakage
                # Project error onto G_nom pseudo-inverse
                c_leak = np.linalg.pinv(G_nom) @ ((z_c_p - z_c_m) * 0.5 - (alpha_a * (z_a_p - z_a_m) * 0.5 + alpha_b * (z_b_p - z_b_m) * 0.5))
                leak_in_band_rms = float(np.sqrt(np.mean(c_leak[:14] ** 2)))
                leak_out_band_rms = float(np.sqrt(np.mean(c_leak[14:] ** 2))) if len(c_leak) > 14 else 0.0

                # Strehl penalty (Maréchal at 632.8 nm)
                lambda_nm = 632.8
                strehl_est = float(np.exp(-((2.0 * np.pi * rms_error) / lambda_nm) ** 2))

                surfaces_data.update({
                    "diff_a": diff_a,
                    "diff_b": diff_b,
                    "diff_comb": diff_c,
                    "pred_comb": pred_c,
                    "error_comb": error_c,
                    "even_comb": even_c,
                })

                metrics.update({
                    "rse_pct": float(rse_pct),
                    "rms_error_nm": float(rms_error),
                    "rms_pred_nm": float(rms_pred),
                    "rms_meas_nm": float(rms_meas),
                    "strehl_ratio_633nm": float(strehl_est),
                    "polarity_asymmetry_a": float(eta_pol_a),
                    "polarity_asymmetry_b": float(eta_pol_b),
                    "polarity_asymmetry_comb": float(eta_pol_c),
                    "spatial_asymmetry_a": float(asym_a),
                    "spatial_asymmetry_b": float(asym_b),
                    "spatial_asymmetry_comb": float(asym_c),
                    "delta_asymmetry_comb": float(delta_asym),
                    "coherent_cross_power_w": float(p_cross_w),
                    "peak_current_comb_ma": float(peak_i_ma),
                    "in_band_leakage": float(leak_in_band_rms),
                    "out_band_leakage": float(leak_out_band_rms),
                })

                print("\n" + "=" * 75)
                print(f" SUPERPOSITION RESULTS: Mode {args.mode_a} + Mode {args.mode_b} @ {args.modal_rms_ma:.1f} mA RMS")
                print("=" * 75)
                print(f"  Predicted RMS: {rms_pred:.2f} nm | Measured RMS: {rms_meas:.2f} nm")
                print(f"  Residual Superposition Error (RSE): {rse_pct:.2f}% ({rms_error:.2f} nm RMS)")
                print(f"  Delivered Strehl (632.8 nm): {strehl_est:.4f}")
                print(f"  Polarity Asymmetry eta (Even/Odd): Mode A={eta_pol_a:.3f}, Mode B={eta_pol_b:.3f}, Comb={eta_pol_c:.3f}")
                print(f"  Excess Combination Asymmetry Delta_A: {delta_asym:+.4f} (Comb: {asym_c:.3f} vs Mean: {0.5*(asym_a+asym_b):.3f})")
                print(f"  Peak Actuator Current: {peak_i_ma:.1f} mA | Coherent Cross-Power: {p_cross_w * 1000.0:.2f} mW")
                print("=" * 75)

        else:
            # Single mode, composite, or single actuator
            u_vec = cmd_dict["A"]
            lbl = cmd_dict.get("label_A", "activation")
            z_p, s_p = execute_activation(u_vec, f"push_{lbl}", args.settling_time)
            z_m, s_m = execute_activation(-u_vec, f"pull_{lbl}", args.settling_time)
            z_0, s_0 = execute_activation(np.zeros(NUM_ACTUATORS), f"cooldown_{lbl}", args.cooldown_time)

            if s_p is not None and s_m is not None:
                diff_surf = remove_low_order(0.5 * (s_p - s_m) * 1000.0)
                even_surf = remove_low_order((0.5 * (s_p + s_m) - (base_surf if base_surf is not None else 0.0)) * 1000.0)
                rms_diff = compute_surface_rms(diff_surf)
                rms_even = compute_surface_rms(even_surf)
                eta_pol = (rms_even / rms_diff) if rms_diff > 1e-12 else 0.0
                asym_val = compute_azimuthal_asymmetry(diff_surf, target_m=2)

                surfaces_data["diff"] = diff_surf
                surfaces_data["even"] = even_surf
                metrics.update({
                    "rms_deflection_nm": float(rms_diff),
                    "rms_even_distortion_nm": float(rms_even),
                    "polarity_asymmetry_ratio": float(eta_pol),
                    "spatial_asymmetry_index": float(asym_val),
                    "peak_current_ma": float(np.max(np.abs(u_vec)) * 1000.0),
                })
                print(f"\n[{lbl} Result] RMS Deflection: {rms_diff:.2f} nm | Polarity Asymmetry eta: {eta_pol:.4f} | Spatial Asymmetry: {asym_val:.4f}")

    except KeyboardInterrupt:
        print("\n[Superposition] Interrupted by user; triggering emergency stop...")
        driver.emergency_stop()
        return 130
    except Exception as e:
        print(f"\n[Superposition FATAL ERROR] {e}")
        try:
            driver.emergency_stop()
        except Exception:
            pass
        raise
    finally:
        try:
            driver.emergency_stop()
        except Exception:
            pass

    # Save output artifacts
    print("\n[Export] Saving Superposition Artifacts...")
    h5_path = run_dir / "superposition_data.h5"
    with h5py.File(str(h5_path), "w") as f:
        for k, v in surfaces_data.items():
            if v is not None:
                f.create_dataset(k, data=v)
        meta_grp = f.create_group("metadata")
        for mk, mv in metrics.items():
            meta_grp.attrs[mk] = mv
    print(f"Saved surfaces and metadata to: {h5_path}")

    json_path = run_dir / "superposition_metrics.json"
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(metrics, jf, indent=2)
    print(f"Saved metrics JSON to: {json_path}")

    total_time_min = (time.time() - t_run_start) / 60.0
    print(f"\n[Superposition COMPLETE] Run finished successfully in {total_time_min:.1f} minutes.")
    try:
        tee_out.close_log()
    except Exception:
        pass
    return 0


def _log_superposition_telemetry(
    run_dir: Path,
    step: int,
    meas: Any,
    z_meas: np.ndarray,
    z_base: np.ndarray,
    u_cmd: np.ndarray,
    t_run_start: float,
    t_last_cmd: float,
    align_count: int,
    stage_pos: Optional[List[float]],
    config: Dict[str, Any],
    tag: str,
) -> None:
    """Format and write step metrology row."""
    meta = getattr(meas, "metadata", None) or {}
    z_diff = z_meas - z_base
    p_watts = float(R_PER_CHANNEL_OHMS * np.sum(u_cmd ** 2))
    max_cur = float(np.max(np.abs(u_cmd)))
    mean_cur = float(np.mean(u_cmd))
    res_rms = float(np.sqrt(np.mean(z_diff[4:36] ** 2)) * 1e9)

    scalars: Dict[str, Any] = {
        "step": step,
        "timestamp": datetime.datetime.fromtimestamp(meas.timestamp).isoformat(timespec="seconds"),
        "elapsed_s": round(meas.timestamp - t_run_start, 1),
        "since_last_cmd_s": round(meas.timestamp - t_last_cmd, 1) if t_last_cmd is not None else "",
        "alignment_calls_since_last_step": align_count,
        "n_acquisitions": meta.get("n_acquisitions", 5),
        "surface_rms_nm": round(meta.get("surface_rms_nm", 0.0), 3),
        "surface_pv_nm": round(meta.get("surface_pv_nm", 0.0), 3),
        "valid_pixels": meta.get("valid_pixels", 500 * 500),
        "residual_rms_nm": round(res_rms, 4),
        "power_w": round(p_watts, 6),
        "max_current_a": round(max_cur, 6),
        "mean_current_a": round(mean_cur, 6),
        "tag": tag,
    }

    num_channels = config.get("control", {}).get("newport_channels", 3)
    for ch_i in range(1, num_channels + 1):
        scalars[f"newport_ch{ch_i}_pos"] = (
            f"{stage_pos[ch_i - 1]:.6f}"
            if stage_pos is not None and ch_i - 1 < len(stage_pos) and not np.isnan(stage_pos[ch_i - 1])
            else ""
        )

    z_raw = meta.get("zernikes_raw", z_meas)
    z_std = meta.get("zernikes_std")
    err_nm = z_diff * 1e9

    save_step_metrology(
        manifest_dir=run_dir,
        scalars=scalars,
        z_abs=z_raw * 1e9,
        z_diff=z_diff * 1e9,
        error=err_nm,
        z_std=None if z_std is None else np.asarray(z_std) * 1e9,
        modal_error=err_nm[:14],
        modal_cmd=u_cmd[:14] * 1e9,
        n_modal=14,
    )


if __name__ == "__main__":
    sys.exit(main())
