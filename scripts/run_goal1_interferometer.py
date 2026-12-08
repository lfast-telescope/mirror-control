"""
mirror_control.scripts.run_goal1_interferometer

Goal 1 Entry Point:
Closed-loop active mirror control under the 4D Technology interferometer.
Demonstrates driving the physical mirror to match requested pure Zernike modes
(Z5..Z36, with Z4 defocus omitted) or random modal combinations using unambiguous
interferogram wavefront feedback.
"""

import argparse
import csv
import datetime
import os
import sys
import time
from pathlib import Path
import numpy as np
import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

# Ensure mirror_control is on path
MC_ROOT = Path(__file__).resolve().parent.parent
if str(MC_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(MC_ROOT.parent))

from mirror_control.control.controller import DiscreteController
from mirror_control.control.interaction_matrix import load_interaction_matrix_h5, compute_modal_decomposition
from mirror_control.hardware.tec_driver import TecDriver, create_newport_alignment_callback
from mirror_control.sensors.interferometer_sensor import InterferometerSensor
from mirror_control.hardware.mock_driver import MockMirrorDriver
from mirror_control.sensors.mock_sensor import MockWavefrontSensor
from mirror_control.shared.manifest_utils import (
    save_run_manifest,
    load_run_manifest,
    save_zernike_error_table,
    save_step_currents,
    save_top_zernike_error_plot,
    save_svd_mode_map,
    save_step_metrology,
)
from mirror_control.calibration.register_clocking import (
    execute_registration_poke,
    build_zernike_rotation_matrix,
    save_clocking_calibration,
    load_clocking_calibration,
    DEFAULT_CHIRAL_POKE,
)
from mirror_control.interferometer.pupil_detector import restore_4sight_baseline



DEFAULT_CUTOFF_RATIO = 0.1


def _cutoff_ratio_arg(value: str) -> float:
    ratio = float(value)
    if not 0.0 <= ratio < 1.0:
        raise argparse.ArgumentTypeError(f"cutoff ratio must be in [0, 1), got {value}")
    return ratio


class _TeeStream:
    """
    Wrap a text stream so everything written to it is also appended to a run-folder log.
    Output produced before the run folder exists is buffered and flushed when attach() is called.
    """

    def __init__(self, stream, shared=None):
        self._stream = stream
        self._shared = shared if shared is not None else {"file": None, "buffer": []}

    def write(self, text):
        written = self._stream.write(text)
        if self._shared["file"] is not None:
            self._shared["file"].write(text)
        else:
            self._shared["buffer"].append(text)
        return written

    def flush(self):
        self._stream.flush()
        if self._shared["file"] is not None:
            self._shared["file"].flush()

    def attach(self, path):
        if self._shared["file"] is None:
            self._shared["file"] = open(path, "a", encoding="utf-8", buffering=1)
            self._shared["file"].write("".join(self._shared["buffer"]))
            self._shared["buffer"] = []

    def close_log(self):
        if self._shared["file"] is not None:
            self._shared["file"].close()
            self._shared["file"] = None

    def __getattr__(self, name):
        return getattr(self._stream, name)


class _NewportLog:
    """Record Newport stage positions (and the event that triggered each reading) to newport_positions.csv."""

    def __init__(self, read_positions, run_dir, num_channels, t0):
        self._read = read_positions
        self._n = num_channels
        self._t0 = t0
        self.path = os.path.join(run_dir, "newport_positions.csv")
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                ["timestamp", "elapsed_s", "event", "step"] + [f"ch{i}_pos" for i in range(1, num_channels + 1)]
            )

    def record(self, event, step=None):
        now = time.time()
        positions = self._read()
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [datetime.datetime.fromtimestamp(now).isoformat(timespec="seconds"), round(now - self._t0, 1),
                 event, "" if step is None else step] + [f"{p:.6f}" for p in positions]
            )
        print(f"[Newport] {event}" + (f" (step {step})" if step is not None else "")
              + ": " + ", ".join(f"ch{i + 1}={p:.6f}" for i, p in enumerate(positions)))
        return positions


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run Goal 1: Closed-loop control under interferometer.")
    parser.add_argument("--label", type=str, default="", help="Free-text test label recorded in the run manifest and log")
    parser.add_argument("--log-newport", action="store_true",
                        help="Connect to the Newport stage read-only and log positions each step (implied by --enable-alignment)")
    parser.add_argument("--require-alignment", action="store_true",
                        help="With --enable-alignment: abort (exit code 3) instead of running unaligned if the Newport stage cannot be bound")
    parser.add_argument("--no-early-stop", action="store_true",
                        help="Do not stop at the 15 nm acceptance threshold; always run --max-iters iterations")
    parser.add_argument("--cutoff-ratio", type=_cutoff_ratio_arg, default=None,
                        help=f"SVD truncation: keep modes with sigma_i/sigma_1 >= this ratio (default {DEFAULT_CUTOFF_RATIO} if omitted)")
    parser.add_argument("--acquisitions-per-step", type=int, default=5,
                        help="Number of onboard-averaged .h5 acquisitions saved and averaged per step (default 5)")
    parser.add_argument("--target-mode", type=str, choices=["pure", "random", "flat"], default="pure", help="Target type")
    parser.add_argument("--z-index", type=int, default=5, help="Noll Zernike index (5..36) for pure mode target (Z4 omitted)")
    parser.add_argument("--amplitude", type=float, default=150.0, help="Target amplitude in nanometres (for pure mode)")
    parser.add_argument("--gain", type=float, default=0.35, help="Closed loop integrator gain g")
    parser.add_argument("--leak", type=float, default=1.0, help="Integrator leak factor (1.0 for pure integral)")
    parser.add_argument("--settling-time", type=float, default=600.0, help="Thermal settling wait time in seconds (e.g. 600s)")
    parser.add_argument("--max-iters", "--iters", "-n", dest="max_iters", type=int, default=5, help="Maximum closed-loop iterations")
    parser.add_argument("--dry-run", action="store_true", help="Simulate execution without touching active hardware")
    parser.add_argument("--enable-alignment", action="store_true", help="Enable periodic Newport SMC100 alignment during settling")
    parser.add_argument("--register-clocking", action="store_true", help="Execute pre-flight chiral registration poke on TECs 1+11 before run")
    parser.add_argument("--clocking-calib-path", type=str, default=str(MC_ROOT / "config" / "clocking_calibration.json"), help="Path to clocking calibration JSON")
    parser.add_argument("--force-nominal-clocking", action="store_true", help="Enforce nominal mirror orientation (0 deg, parity +1) ignoring saved calibration")
    parser.add_argument("--config", type=str, default=str(MC_ROOT / "config" / "control_params.yaml"), help="Config YAML path")
    parser.add_argument("--model-h5", type=str, default=str(MC_ROOT / "config" / "interaction_matrix.h5"), help="Model H5 path")
    parser.add_argument(
        "--differential-target", "--relative-to-base",
        dest="differential_target",
        action="store_true",
        help="Differential tracking mode: track target relative to unpowered baseline (z_meas - z_base), isolating actuator modal response from static glass aberrations"
    )
    return parser.parse_args(argv)


def build_target_vector(mode: str, z_index: int, amplitude_nm: float, seed: int = 42) -> np.ndarray:
    """Build a 36-element target vector enforcing Z1..Z4 = 0."""
    z_target = np.zeros(36, dtype=np.float64)

    if mode == "pure":
        if z_index < 5 or z_index > 36:
            raise ValueError(f"Pure mode z-index must be between 5 and 36 (defocus Z4 is omitted), got {z_index}")
        # Array index is Noll index - 1
        z_target[z_index - 1] = float(amplitude_nm) * 1e-9
    elif mode == "random":
        rng = np.random.default_rng(seed)
        # Random distribution across Z5..Z22 with RMS ~ amplitude_nm
        z_target[4:22] = rng.normal(0, float(amplitude_nm) * 1e-9, size=18)
    elif mode == "flat":
        pass  # All zeros

    # Explicitly ensure Z1..Z4 are strictly 0.0
    z_target[0:4] = 0.0
    return z_target


def main():
    args = parse_args()

    # Mirror stdout/stderr into <run folder>/run_log.txt (buffered until the run folder exists)
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    tee_out = _TeeStream(orig_stdout)
    tee_err = _TeeStream(orig_stderr, shared=tee_out._shared)
    sys.stdout, sys.stderr = tee_out, tee_err
    try:
        _run(args, tee_out)
    finally:
        tee_out.close_log()
        sys.stdout, sys.stderr = orig_stdout, orig_stderr


def _run(args, tee_out):
    print("=" * 70)
    print(" LFAST Primary Mirror Control: Goal 1 (Interferometer Deployment)")
    print("=" * 70)
    print(f"Target Mode: {args.target_mode.upper()}")
    if args.label:
        print(f"Label: {args.label}")
    if args.target_mode == "pure":
        print(f"Target Mode Index: Z{args.z_index} = {args.amplitude:.1f} nm")
    track_mode_str = "DIFFERENTIAL (Relative to Unpowered Baseline)" if args.differential_target else "ABSOLUTE (Full Wavefront)"
    print(f"Tracking Mode: {track_mode_str}")
    print(f"Gain: {args.gain}, Leak: {args.leak}")
    print(f"Modal cutoff ratio: {DEFAULT_CUTOFF_RATIO if args.cutoff_ratio is None else args.cutoff_ratio:g}")
    print(f"Settling Time: {args.settling_time:.0f}s per iteration")
    print(f"Dry-Run Mode: {args.dry_run}")
    print()

    # Load configuration
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    config["control"]["gain"] = args.gain
    config["control"]["leak"] = args.leak

    # Check for interaction matrix model
    if os.path.exists(args.model_h5):
        model = load_interaction_matrix_h5(args.model_h5)
    else:
        print(f"[Warning] Model file {args.model_h5} not found. Using synthetic fallback model for setup.")
        from mirror_control.tests.test_mock_closed_loop import create_synthetic_interaction_matrix
        G_fallback = create_synthetic_interaction_matrix()
        model = compute_modal_decomposition(G_fallback, cutoff_ratio=0.02)

    # Initialize Hardware Driver & Wavefront Sensor
    driver = None
    sensor = None
    manifest_dir = None
    controller = None

    try:
        if args.dry_run:
            print("[Setup] Initializing MockMirrorDriver and MockWavefrontSensor...")
            driver = MockMirrorDriver(simulate_settling_delay=False)
            sensor = MockWavefrontSensor(model.G, driver=driver, intrinsic_aberrations=None)
            align_cb = None
            session_dir = (Path("reports") / "goal1_interferometer" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")).as_posix()
            os.makedirs(session_dir, exist_ok=True)
            sensor.session_dir = session_dir
            tee_out.attach(os.path.join(session_dir, "run_log.txt"))
        else:
            print("[Setup] Initializing physical TecDriver and 4Sight InterferometerSensor...")
            csv_path = config["control"].get("csv_command_path", r"C:\Users\lfast-admin\Documents\LFAST_TEC\PMC_GUI\tables\updating_eigenvalues.csv")
            driver = TecDriver(csv_path=csv_path, dry_run=False)
            sensor = InterferometerSensor(
                mirror_num="10",
                num_avg=config["control"].get("align_frames_avg", 10),
                num_acquisitions=args.acquisitions_per_step,
            )
            tee_out.attach(os.path.join(sensor.session_dir, "run_log.txt"))

            align_cb = None
            newport_com = config["control"].get("newport_com_port", "COM3")
            if args.enable_alignment:
                print("[Setup] Binding Newport SMC100 active alignment callback on COM3...")
            elif args.log_newport:
                print("[Setup] Binding Newport SMC100 stage on COM3 for read-only position logging (no alignment)...")
            if args.enable_alignment or args.log_newport:
                align_cb = create_newport_alignment_callback(
                    com_port=newport_com,
                    num_channels=config["control"].get("newport_channels", 3),
                    gain=config["control"].get("newport_gain", 0.5),
                )
                if align_cb is None:
                    print("[Setup] WARNING: Newport stage could not be bound; "
                          + ("this run will be UNALIGNED." if args.enable_alignment else "positions will not be logged."))
                    if args.enable_alignment and args.require_alignment:
                        print("[Setup] --require-alignment set: aborting run.")
                        raise SystemExit(3)

        # Newport position logging; the stage is only driven during settling when --enable-alignment is set
        newport_read = getattr(align_cb, "read_positions", None)
        newport_log = None
        if newport_read is not None and getattr(sensor, "session_dir", None):
            newport_log = _NewportLog(newport_read, sensor.session_dir, config["control"].get("newport_channels", 3), time.time())
            newport_log.record("setup")
        alignment_active = bool(args.enable_alignment and align_cb is not None)
        loop_state = {"step": 0}
        settle_cb = align_cb if args.enable_alignment else None

        # Count alignment callbacks fired during each settling period (logged with the step metrology)
        align_calls = {"count": 0}
        if settle_cb is not None:
            _raw_align_cb = settle_cb

            def settle_cb():
                align_calls["count"] += 1
                if newport_log is not None:
                    newport_log.record("align_before", loop_state["step"])
                try:
                    return _raw_align_cb()
                finally:
                    if newport_log is not None:
                        newport_log.record("align_after", loop_state["step"])

        # Resolve mirror clocking angle and optical parity
        clocking_angle_deg = 0.0
        clocking_parity = 1
        clocking_source = "nominal"
        clocking_corr = 1.0

        if args.register_clocking:
            print("\n" + "=" * 70)
            print(" [Pre-Flight Registration] Executing sequential registration on TECs 1 and 11...")
            print("=" * 70)
            reg_res = execute_registration_poke(
                sensor=sensor,
                driver=driver,
                G=model.G,
                poke_pattern=DEFAULT_CHIRAL_POKE,
                settling_time_s=60.0,
                dry_run=args.dry_run,
            )
            clocking_angle_deg, clocking_parity, clocking_corr = reg_res
            clocking_source = f"preflight_measured ({getattr(reg_res, 'method', '2d_spatial')})"
            save_clocking_calibration(
                filepath=args.clocking_calib_path,
                theta_deg=clocking_angle_deg,
                parity=clocking_parity,
                correlation=clocking_corr,
                mirror_num=getattr(sensor, "mirror_num", "10"),
                poke_pattern=DEFAULT_CHIRAL_POKE,
                method=getattr(reg_res, "method", "2d_spatial"),
                spatial_details=getattr(reg_res, "spatial_details", None),
                modal_details=getattr(reg_res, "modal_details", None),
                disagreement_deg=getattr(reg_res, "disagreement_deg", 0.0),
                winning_reason=getattr(reg_res, "winning_reason", ""),
            )
            print(f"[Pre-Flight Registration] Saved persistent reference to: {args.clocking_calib_path}\n")
        elif not args.force_nominal_clocking:
            saved_calib = load_clocking_calibration(args.clocking_calib_path)
            if saved_calib is not None:
                clocking_angle_deg = float(saved_calib.get("clocking_angle_deg", 0.0))
                clocking_parity = int(saved_calib.get("parity", 1))
                clocking_corr = float(saved_calib.get("correlation_score", 1.0))
                clocking_source = f"loaded ({os.path.basename(args.clocking_calib_path)})"
                print(f"[Setup] Loaded persistent clocking calibration from {args.clocking_calib_path}:")
                print(f"  Angle: {clocking_angle_deg:.2f}° | Parity: {clocking_parity:+d} (Corr: {clocking_corr:.3f})")
            else:
                print(f"[Setup] No existing clocking calibration at {args.clocking_calib_path}. Using nominal coordinates (0.0°, Parity +1).")
        else:
            print("[Setup] Enforcing nominal mirror coordinates (0.0°, Parity +1).")

        # Apply the clocking/parity coordinate transformation to G if the mirror is not in nominal orientation
        G_eff = model.G
        if abs(clocking_angle_deg) > 1e-3 or clocking_parity != 1:
            print(f"[Setup] Applying coordinate transformation R({clocking_angle_deg:.2f}°, Parity={clocking_parity:+d}) to interaction matrix...")
            R = build_zernike_rotation_matrix(clocking_angle_deg, clocking_parity, n_modes=36)
            G_eff = R @ model.G

        # Truncated SVD with the requested modal cutoff (always recomputed so the CLI value is what runs)
        cutoff_ratio = DEFAULT_CUTOFF_RATIO if args.cutoff_ratio is None else args.cutoff_ratio
        model = compute_modal_decomposition(G_eff, cutoff_ratio=cutoff_ratio)
        print(f"[Setup] Modal cutoff ratio {cutoff_ratio:g}: rank r={model.rank}, cond={model.condition_number:.1f}.")
        controller = DiscreteController(config, model=model)

        # Setup Target
        z_target_req = build_target_vector(args.target_mode, args.z_index, args.amplitude)
        z_target_eff = controller.set_modal_target(z_target_req)

        # Bind target to sensor for automated 2-column side-by-side surface plotting
        if hasattr(sensor, "set_target"):
            sensor.set_target(z_target_req)

        # Save run_manifest.txt containing sweep parameters and modular z_target (replaces z_target.npy)
        manifest_dir = getattr(sensor, "session_dir", None)
        if manifest_dir and os.path.exists(manifest_dir):
            sweep_params = {
                "target_mode": args.target_mode,
                "z_index": args.z_index,
                "amplitude_nm": args.amplitude,
                "gain": args.gain,
                "leak": args.leak,
                "settling_time_s": args.settling_time,
                "max_iters": args.max_iters,
                "dry_run": args.dry_run,
                "differential_target": args.differential_target,
                "enable_alignment": args.enable_alignment,
                "alignment_active": alignment_active,
                "newport_position_logging": newport_log is not None,
                "no_early_stop": args.no_early_stop,
                "label": args.label,
                "clocking_angle_deg": clocking_angle_deg,
                "clocking_parity": clocking_parity,
                "clocking_correlation": clocking_corr,
                "clocking_source": clocking_source,
                "config_path": args.config,
                "model_h5": args.model_h5,
                "cutoff_ratio": cutoff_ratio,
                "svd_rank": model.rank,
                "svd_condition_number": float(model.condition_number),
                "acquisitions_per_step": args.acquisitions_per_step,
                "frames_per_acquisition": getattr(sensor, "num_avg", None),
                "requested_target_rms_nm": float(np.sqrt(np.mean(z_target_req[4:36]**2)) * 1e9),
                "achievable_subspace_target_rms_nm": float(np.sqrt(np.mean(z_target_eff[4:36]**2)) * 1e9),
            }
            manifest_path = save_run_manifest(
                manifest_dir=manifest_dir,
                sweep_params=sweep_params,
                z_target=z_target_req,
                mirror_num=getattr(sensor, "mirror_num", "10"),
            )
            print(f"[Setup] Run manifest saved to: {manifest_path}")

        print()
        print(f"Requested Target RMS (Z5..Z36): {np.sqrt(np.sum(z_target_req[4:36]**2))*1e9:.2f} nm")
        print(f"Achievable Subspace Target RMS: {np.sqrt(np.sum(z_target_eff[4:36]**2))*1e9:.2f} nm")
        print("-" * 70)

        # Telemetry logging setup
        history_rms = []
        history_currents = []
        z_base = None
        best_u = None
        best_rms = float("inf")

        # Full SVD basis of G for logging error/command in modal coordinates
        U_svd, S_svd, Vt_svd = np.linalg.svd(controller.model.G, full_matrices=False)
        t_run_start = time.time()
        t_last_cmd = None
        align_calls_at_last_step = 0
        # Closed-loop control loop
        for k in range(1, args.max_iters + 1):
            print(f"\n[Iteration {k}/{args.max_iters}]")
            loop_state["step"] = k

            # Initial Newport alignment pass before freezing baseline at Step 1
            if k == 1 and alignment_active and settle_cb is not None:
                if not args.dry_run and hasattr(sensor, "identify_pupil") and not getattr(sensor, "pupil_calibrated", False):
                    print("  [Setup] Setting 4Sight ROUGH pupil and analysis masks before initial alignment...")
                    try:
                        sensor.identify_pupil(force_recalibrate=False)
                    except Exception as p_err:
                        print(f"  [Setup Warning] Could not calibrate/apply pupil before alignment: {p_err}")
                print("  Performing initial Newport alignment pass before baseline acquisition...")
                try:
                    settle_cb()
                except Exception as e:
                    print(f"  [Alignment Warning] Initial Newport alignment pass failed: {e}")

            # 1. Acquire Wavefront
            print("  Acquiring wavefront measurement...")
            meas = sensor.acquire_wavefront()
            z_meas = meas.zernikes
            stage_positions = newport_log.record("measure", k) if newport_log is not None else None

            # In differential mode, lock iteration 1 as the unpowered baseline
            if args.differential_target and z_base is None:
                z_base = z_meas.copy()
                z_base[0:4] = 0.0
                controller.set_baseline(z_base)
                base_wfe_rms = float(np.sqrt(np.sum(z_base[4:36]**2)) * 1e9)
                print(f"  [Differential Mode] Locked unpowered baseline (Static Glass WFE Z5..Z36: {base_wfe_rms:.1f} nm)")
                if hasattr(sensor, "set_differential_mode"):
                    sensor.set_differential_mode(enabled=True, base_surface=getattr(meas, "opd_map", None))

            # 2. Compute Closed-Loop Control Step
            # Pass the baseline every step so differential tracking can never silently lapse
            u_next = controller.compute_step(z_meas, z_base=z_base)
            if args.differential_target and controller.z_base is None:
                raise RuntimeError("Differential tracking requested but controller has no baseline set.")
            history_currents.append(u_next.copy())

            # 3. Report Current Residual Error
            err_rms = controller.get_residual_rms()
            subspace_target_rms = controller.get_subspace_target_rms()
            subspace_err_rms = controller.get_subspace_residual_rms()
            history_rms.append(err_rms)
            p_watts = controller.get_current_power()
            max_cur = float(np.max(np.abs(u_next)))
            mean_cur = float(np.mean(u_next))

            mode_label = "Differential Residual RMS" if args.differential_target else "Residual RMS"
            print(f"  {mode_label} (Z5..Z36): {err_rms:.2f} nm")
            print(f"  Achievable Subspace Target RMS: {subspace_target_rms:.2f} nm (Subspace Residual: {subspace_err_rms:.2f} nm)")
            print(f"  Actuator Power: {p_watts:.1f} W (Max Current: {max_cur:.3f} A, Mean: {mean_cur:+.3f} A)")

            # Per-step metrology: every Zernike mode plus measurement/loop diagnostics
            if manifest_dir:
                try:
                    meta = getattr(meas, "metadata", None) or {}
                    err_nm = controller.last_error * 1e9
                    z_eff = z_meas - (z_base if z_base is not None else 0.0)
                    z_abs_raw = meta.get("zernikes_raw", z_meas)
                    z_std = meta.get("zernikes_std")
                    scalars = {
                        "step": k,
                        "timestamp": datetime.datetime.fromtimestamp(meas.timestamp).isoformat(timespec="seconds"),
                        "elapsed_s": round(meas.timestamp - t_run_start, 1),
                        "since_last_cmd_s": round(meas.timestamp - t_last_cmd, 1) if t_last_cmd is not None else "",
                        "alignment_calls_since_last_step": align_calls["count"] - align_calls_at_last_step,
                        "n_acquisitions": meta.get("n_acquisitions", ""),
                        "acq_duration_s": round(meta["acquisition_end"] - meta["acquisition_start"], 1) if "acquisition_start" in meta else "",
                        "surface_rms_nm": round(meta["surface_rms_nm"], 3) if "surface_rms_nm" in meta else "",
                        "surface_pv_nm": round(meta["surface_pv_nm"], 3) if "surface_pv_nm" in meta else "",
                        "valid_pixels": meta.get("valid_pixels", ""),
                        "gain": args.gain,
                        "cutoff_ratio": cutoff_ratio,
                        "svd_rank": controller.model.rank,
                        "residual_rms_nm": round(err_rms, 4),
                        "subspace_residual_rms_nm": round(subspace_err_rms, 4),
                        "subspace_target_rms_nm": round(subspace_target_rms, 4),
                        "power_w": round(p_watts, 6),
                        "max_current_a": round(max_cur, 6),
                        "mean_current_a": round(mean_cur, 6),
                    }
                    for ch_i in range(1, config["control"].get("newport_channels", 3) + 1):
                        scalars[f"newport_ch{ch_i}_pos"] = (
                            f"{stage_positions[ch_i - 1]:.6f}"
                            if stage_positions is not None and ch_i - 1 < len(stage_positions) else ""
                        )
                    save_step_metrology(
                        manifest_dir,
                        scalars,
                        z_abs=z_abs_raw * 1e9,
                        z_diff=z_eff * 1e9,
                        error=err_nm,
                        z_std=None if z_std is None else np.asarray(z_std) * 1e9,
                        modal_error=U_svd.T @ err_nm,
                        modal_cmd=S_svd * (Vt_svd @ u_next) * 1e9,
                        n_modal=len(S_svd),
                    )
                    align_calls_at_last_step = align_calls["count"]
                except Exception as e:
                    print(f"  [Warning] Could not save metrology for step {k}: {e}")
            # Save Zernike modal error table in step directory alongside averaged_surface.png
            step_dir = os.path.join(manifest_dir, f"step_{k}") if manifest_dir else None
            if step_dir:
                try:
                    os.makedirs(step_dir, exist_ok=True)
                    step_ctx = "Differential Deflection" if (args.differential_target and k > 1) else ("Unpowered Baseline" if k == 1 else "Absolute Wavefront")
                    save_zernike_error_table(
                        step_dir=step_dir,
                        z_measured=z_meas,
                        z_target=z_target_req,
                        z_base=z_base,
                        U_r=controller.U_r,
                        step_num=k,
                        context=step_ctx,
                    )
                except Exception as e:
                    print(f"  [Warning] Could not save Zernike error table for step {k}: {e}")

                try:
                    save_step_currents(
                        step_dir=step_dir,
                        currents=u_next,
                        manifest_dir=manifest_dir,
                        step_num=k,
                        power_watts=p_watts,
                        target_mode=args.target_mode,
                        z_index=args.z_index if args.target_mode == "pure" else None,
                        amplitude_nm=args.amplitude if args.target_mode == "pure" else None,
                        residual_rms_nm=err_rms,
                        subspace_residual_rms_nm=subspace_err_rms,
                    )
                    print(f"  Actuator currents saved: {os.path.join(step_dir, 'tec_currents.csv')}")
                except Exception as e:
                    print(f"  [Warning] Could not save step currents for step {k}: {e}")

            # Track best command based on controllable subspace residual RMS
            if subspace_err_rms < best_rms:
                best_rms = subspace_err_rms
                best_u = u_next.copy()

            # Check acceptance criterion: <= 15 nm RMS
            if err_rms <= 15.0 or subspace_err_rms <= 15.0:
                qualifier = f"{mode_label} ({err_rms:.2f} nm)" if err_rms <= 15.0 else f"Subspace Residual ({subspace_err_rms:.2f} nm)"
                print(f"  >>> Target achieved! {qualifier} <= 15.0 nm acceptance threshold.")
                if not args.no_early_stop:
                    break
                print("  (--no-early-stop: continuing)")

            # 4. Command TECs
            print("  Applying actuator currents...")
            driver.set_currents(u_next)
            t_last_cmd = time.time()
            # 5. Wait for Thermal Settling
            if k < args.max_iters:
                driver.wait_for_settling(
                    timeout_s=args.settling_time,
                    alignment_callback=settle_cb,
                    align_interval_s=config["control"].get("align_period_s", 60.0),
                )

        if newport_log is not None:
            newport_log.record("end", loop_state["step"])

        print("\n" + "=" * 70)
        print(" Closed-Loop Sequence Complete")
        print("=" * 70)
        if history_rms:
            print(f"Final Residual RMS: {history_rms[-1]:.2f} nm (Initial: {history_rms[0]:.2f} nm)")
            print(f"RMS Error Progression: {' -> '.join([f'{r:.1f}nm' for r in history_rms])}")

        # Save best converged actuator currents to manifest directory as standard LUT
        if manifest_dir and best_u is not None:
            best_csv = os.path.join(manifest_dir, "best_currents.csv")
            try:
                with open(best_csv, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(["TEC", "cmd", "enabled"])
                    for i in range(24):
                        writer.writerow([i + 1, f"{best_u[i]:.6f}", 1])
                print(f"[Lookup Table] Best actuator command saved to: {best_csv} (Subspace Residual RMS: {best_rms:.2f} nm)")
            except Exception as e:
                print(f"[Lookup Table Warning] Could not save best_currents.csv: {e}")

        # Post-Processing: Compute all averaged_surface.png maps for the saved trials
        if not args.dry_run and hasattr(sensor, "compute_all_surface_plots"):
            print("\n[Post-Processing] Computing averaged_surface.png maps for all saved trials...")
            saved = sensor.compute_all_surface_plots()
            print(f"[Post-Processing] Successfully computed {len(saved)} surface map plots across trial steps.")

    except KeyboardInterrupt:
        print("\n[Aborted] Closed-loop execution interrupted by user (Ctrl+C).")
        if not args.dry_run and sensor is not None and hasattr(sensor, "compute_all_surface_plots"):
            print("[Post-Processing] Computing averaged_surface.png maps for completed trials...")
            try:
                sensor.compute_all_surface_plots()
            except Exception as e:
                print(f"[Post-Processing Warning] Surface map generation failed: {e}")
    finally:
        # Run summary plot: produced after every run (completed, converged, or aborted)
        if manifest_dir and os.path.isdir(manifest_dir):
            try:
                plot_path = save_top_zernike_error_plot(manifest_dir, top_n=10)
                if plot_path:
                    print(f"[Summary] Top-10 Zernike error plot saved to: {plot_path}")
            except Exception as e:
                print(f"[Summary Warning] Could not create top-10 Zernike error plot: {e}")
            if controller is not None:
                try:
                    svd_path = save_svd_mode_map(
                        controller.model.G,
                        controller.model.rank,
                        os.path.join(manifest_dir, "svd_mode_map.png"),
                        highlight=(5, 6, 7, 8, 11, 17, 29) if args.target_mode != "pure" else tuple(sorted({5, 6, 7, 8, 11, 17, 29, args.z_index})),
                    )
                    print(f"[Summary] SVD mode map saved to: {svd_path}")
                except Exception as e:
                    print(f"[Summary Warning] Could not create SVD mode map: {e}")

        print("\n" + "=" * 70)
        print(" [Teardown] Performing system cleanup & restoring baselines...")
        print("=" * 70)
        if driver is not None and not args.dry_run:
            try:
                print("[Teardown] Setting all actuator currents to 0.0 A...")
                driver.emergency_stop()
            except Exception as e:
                print(f"[Teardown Warning] Driver emergency stop failed: {e}")

        if not args.dry_run:
            try:
                print("[Teardown] Restoring 4Sight baseline parameters (mask & edge trim)...")
                restore_4sight_baseline()
            except Exception as e:
                print(f"[Teardown Warning] 4Sight baseline restoration failed: {e}")


if __name__ == "__main__":
    main()



