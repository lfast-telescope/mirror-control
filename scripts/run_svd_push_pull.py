"""
mirror_control.scripts.run_svd_push_pull

14-Mode SVD Push-Pull Calibration Engine around 0 A baseline for the M10 active primary mirror.
Executes symmetric push-pull sequences (+u_k, -u_k) with 0 A cooldown relaxation between modes.
Computes differential modal response vectors (in m OPD / A) and inter-mode creep / drift vectors.
Logs complete 214-column metrology telemetry to metrology_history.csv and exports G_modal.h5.

Sequence per mode k in 1..num_modes:
  1. Push (+u_k): Command +u_k, settle (360s), acquire 5 averaged frames -> W_k^+
  2. Pull (-u_k): Command -u_k, settle (360s), acquire 5 averaged frames -> W_k^-
  3. Cooldown (0 A): Command 0 A, settle (180s), acquire 5 averaged frames -> W_k^0
  4. Differential response: Delta_z_k = (z(W_k^+) - z(W_k^-)) / (2 * a_k) [m OPD / A]
  5. Creep / drift: Creep_k = z(W_k^0) - z(W_{k-1}^0) [m OPD]

Usage:
    python -m mirror_control.scripts.run_svd_push_pull --modal-rms-ma 15 --settling-time 360 --cooldown-time 180 --num-modes 14
    python -m mirror_control.scripts.run_svd_push_pull --dry-run --num-modes 2 --settling-time 0 --cooldown-time 0
"""

import argparse
import csv
import datetime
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
    save_interaction_matrix_h5,
    SVDModalModel,
)
from mirror_control.hardware.mock_driver import MockMirrorDriver
from mirror_control.hardware.tec_driver import (
    TecDriver,
    create_newport_alignment_callback,
    parse_stage_position,
)
from mirror_control.interferometer.alignment_policy import (
    AlignmentPolicyManager,
    AlignmentPolicy,
)
from mirror_control.interferometer.config import get_mirror_params
from mirror_control.sensors.interferometer_sensor import InterferometerSensor
from mirror_control.sensors.mock_sensor import MockWavefrontSensor
from mirror_control.shared.manifest_utils import (
    save_run_manifest,
    save_step_metrology,
)

NUM_ACTUATORS = 24
NUM_ZERNIKE = 36
R_PER_CHANNEL_OHMS = 3.2


class _TeeStream:
    """Wrap a text stream so all output is mirrored to a run-folder log file."""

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
    """Record Newport stage positions to newport_positions.csv."""

    def __init__(self, read_positions: Callable[[], List[float]], run_dir: Path, num_channels: int, t0: float):
        self._read = read_positions
        self._n = num_channels
        self._t0 = t0
        self.path = run_dir / "newport_positions.csv"
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                ["timestamp", "elapsed_s", "event", "step"] + [f"ch{i}_pos" for i in range(1, num_channels + 1)]
            )

    def record(self, event: str, step: Optional[int] = None) -> List[float]:
        now = time.time()
        positions = self._read()
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    datetime.datetime.fromtimestamp(now).isoformat(timespec="seconds"),
                    round(now - self._t0, 1),
                    event,
                    "" if step is None else step,
                ]
                + [f"{p:.6f}" if not np.isnan(p) else "" for p in positions]
            )
        pos_str = ", ".join(f"ch{i + 1}={p:.6f}" if not np.isnan(p) else f"ch{i + 1}=NaN" for i, p in enumerate(positions))
        print(f"[Newport] {event}" + (f" (step {step})" if step is not None else "") + f": {pos_str}")
        return positions


def compute_svd_basis(G: np.ndarray, num_modes: int = 14) -> np.ndarray:
    """
    Extract top num_modes right singular vectors (Vt rows) from interaction matrix G.
    Returns basis matrix of shape (num_modes, 24) where each row v_k has ||v_k||_2 = 1.
    """
    U, S, Vt = np.linalg.svd(G, full_matrices=False)
    k_max = min(num_modes, Vt.shape[0])
    basis = Vt[:k_max, :].copy()
    # Ensure exact unit normalization
    for i in range(basis.shape[0]):
        norm = np.linalg.norm(basis[i])
        if norm > 1e-12:
            basis[i] /= norm
    return basis


def compute_fourier_basis(num_actuators: int = NUM_ACTUATORS, num_modes: int = 14) -> np.ndarray:
    """
    Construct orthonormal azimuthal Fourier harmonic modes on a 24-actuator perimeter ring.
    Returns basis matrix of shape (num_modes, num_actuators) where each row has ||v_k||_2 = 1.
    """
    theta = 2.0 * np.pi * np.arange(num_actuators) / float(num_actuators)
    modes: List[np.ndarray] = []

    # Mode 0: Piston / uniform ring mode
    piston = np.ones(num_actuators, dtype=np.float64)
    modes.append(piston / np.linalg.norm(piston))

    harmonic = 1
    while len(modes) < num_modes:
        cos_mode = np.cos(harmonic * theta)
        sin_mode = np.sin(harmonic * theta)

        norm_cos = np.linalg.norm(cos_mode)
        if norm_cos > 1e-12 and len(modes) < num_modes:
            modes.append(cos_mode / norm_cos)

        norm_sin = np.linalg.norm(sin_mode)
        if norm_sin > 1e-12 and len(modes) < num_modes:
            modes.append(sin_mode / norm_sin)

        harmonic += 1

    return np.array(modes[:num_modes], dtype=np.float64)


def compute_actuator_commands(basis_vectors: np.ndarray, modal_rms_ma: float) -> Tuple[np.ndarray, float]:
    """
    Scale unit-norm modal basis vectors to achieve commanded uniform RMS current.

    For ||v_k||_2 = 1 across N=24 actuators:
        RMS(u_k) = sqrt((1/N) * sum(u_{k,i}^2)) = ||u_k||_2 / sqrt(N)
    Setting RMS(u_k) = I_rms gives:
        a_k = I_rms * sqrt(N)
        u_k = a_k * v_k

    Returns:
        commands: (num_modes, 24) array of commanded current vectors in Amperes.
        a_k: scalar modal amplitude in Amperes.
    """
    i_rms_a = float(modal_rms_ma) / 1000.0
    a_k = i_rms_a * np.sqrt(NUM_ACTUATORS)
    commands = a_k * basis_vectors
    return commands, a_k


def create_synthetic_interaction_matrix() -> np.ndarray:
    """Generate deterministic synthetic 36x24 interaction matrix matching hardware conventions."""
    rng = np.random.default_rng(2026)
    G = np.zeros((NUM_ZERNIKE, NUM_ACTUATORS), dtype=np.float64)
    # Z1..Z4 zeroed
    for i in range(4, NUM_ZERNIKE):
        scale = 750e-9 / (1.0 + 0.15 * (i - 4))
        raw = rng.normal(0.0, 1.0, size=NUM_ACTUATORS)
        G[i] = scale * (raw / np.linalg.norm(raw))
    return G


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="14-Mode SVD push-pull characterization engine around 0 A baseline.")
    p.add_argument("--num-modes", type=int, default=14, help="Number of modal basis vectors to calibrate (default 14)")
    p.add_argument("--modal-rms-ma", type=float, default=15.0, help="Commanded uniform RMS current in mA (e.g. 15, 30, 45, 60, 75)")
    p.add_argument("--settling-time", type=float, default=360.0, help="Thermal settling delay for push/pull states in seconds (default 360.0)")
    p.add_argument("--cooldown-time", type=float, default=180.0, help="Cooldown delay at 0 A between modes in seconds (default 180.0)")
    p.add_argument("--basis", type=str, choices=["svd", "fourier"], default="svd", help="Actuator modal basis (default 'svd')")
    p.add_argument("--enable-alignment", action="store_true", help="Pre-align Newport stage at step 0 and periodically hold during settling")
    p.add_argument("--require-alignment", action="store_true", help="Abort with exit code 3 if Newport alignment cannot be bound")
    p.add_argument("--log-newport", action="store_true", help="Log Newport SMC100 stage positions each step")
    p.add_argument("--output-dir", type=str, default="", help="Run output folder")
    p.add_argument("--dry-run", action="store_true", help="Simulate hardware and interferometer for software testing")
    p.add_argument("--config", type=str, default=str(MC_ROOT / "config" / "control_params.yaml"), help="Control params YAML path")
    p.add_argument("--model-h5", type=str, default=str(MC_ROOT / "config" / "interaction_matrix.h5"), help="Nominal interaction matrix H5 path")
    p.add_argument("--label", type=str, default="", help="Free-text label for manifest and logging")
    p.add_argument("--acquisitions-per-step", type=int, default=5, help="Number of 4Sight acquisitions averaged per step (default 5)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    t_run_start = time.time()

    print("=" * 80)
    print(" LFAST PRIMARY MIRROR CONTROL: 14-MODE SVD PUSH-PULL CALIBRATION ENGINE")
    print("=" * 80)
    print(f"Modes: {args.num_modes} ({args.basis.upper()} basis)")
    print(f"Commanded Modal RMS Current: {args.modal_rms_ma:.2f} mA")
    print(f"Settling Time: {args.settling_time:.1f} s | Cooldown Time: {args.cooldown_time:.1f} s")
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

    # Load nominal interaction matrix
    if os.path.exists(args.model_h5):
        nom_model = load_interaction_matrix_h5(args.model_h5)
        G_nom = nom_model.G.copy()
    else:
        G_nom = create_synthetic_interaction_matrix()

    # Precompute full SVD of G_nom for modal error/command projections
    U_svd, S_svd, Vt_svd = np.linalg.svd(G_nom, full_matrices=False)

    # Derive modal basis vectors
    if args.basis == "svd":
        basis_vectors = compute_svd_basis(G_nom, num_modes=args.num_modes)
    elif args.basis == "fourier":
        basis_vectors = compute_fourier_basis(num_actuators=NUM_ACTUATORS, num_modes=args.num_modes)
    else:
        raise ValueError(f"Unsupported basis: {args.basis}")

    commands, a_k = compute_actuator_commands(basis_vectors, args.modal_rms_ma)
    peak_current_ma = float(np.max(np.abs(commands))) * 1000.0
    nominal_power_w = float(R_PER_CHANNEL_OHMS * NUM_ACTUATORS * (args.modal_rms_ma / 1000.0) ** 2)

    print(f"[Basis] Derived {len(basis_vectors)} modes. Modal scaling a_k = {a_k * 1000.0:.2f} mA.")
    print(f"[Safety] Commanded RMS: {args.modal_rms_ma:.1f} mA | Peak channel: {peak_current_ma:.1f} mA | Dissipation: {nominal_power_w * 1000.0:.1f} mW")

    # Output directory setup
    stamp = datetime.datetime.now()
    if args.output_dir:
        run_dir = Path(args.output_dir)
    elif args.dry_run:
        run_dir = REPO_ROOT / "reports" / f"svd_push_pull_{stamp:%Y%m%d_%H%M%S}"
    else:
        try:
            mparams = get_mirror_params(mirror_num)
            base_dir = Path(mparams.get("base_path", "C:/Users/lfast-admin/Documents/mirrors/M10/"))
        except Exception:
            base_dir = REPO_ROOT / "reports"
        run_dir = base_dir / f"{stamp:%Y%m%d}" / f"run_{stamp:%H%M%S}"

    run_dir.mkdir(parents=True, exist_ok=True)

    # Tee console output to run_dir/run_log.txt
    tee_out = _TeeStream(sys.stdout)
    tee_err = _TeeStream(sys.stderr, tee_out._shared)
    sys.stdout = tee_out
    sys.stderr = tee_err
    tee_out.attach(run_dir / "run_log.txt")

    # Hardware Drivers and Sensors setup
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
            align_cb = create_newport_alignment_callback(
                com_port=newport_port,
                num_channels=newport_channels,
            )
            if align_cb is not None:
                alignment_active = True
                print("[Setup] Newport SMC100 stage alignment bound successfully.")
            elif args.require_alignment:
                print("[Setup ERROR] Newport alignment required but could not be bound; aborting.")
                return 3
            else:
                print("[Setup Warning] Newport stage unavailable; continuing unaligned.")

        if (args.log_newport or args.enable_alignment) and align_cb is not None and hasattr(align_cb, "read_positions"):
            newport_log = _NewportLog(align_cb.read_positions, run_dir, newport_channels, t_run_start)

        policy_mgr = None
        if alignment_active and align_cb is not None:
            policy_mgr = AlignmentPolicyManager(
                policy=AlignmentPolicy.STEP_GATED,
                align_cb=align_cb,
                tilt_deadband_waves=1.5,
                passes_per_realign=3,
            )

    # Build and save run manifest
    total_steps = args.num_modes * 3
    manifest_params = {
        "test_type": "SVD_PUSH_PULL",
        "num_modes": args.num_modes,
        "modal_rms_ma": args.modal_rms_ma,
        "peak_current_ma": peak_current_ma,
        "nominal_power_w": nominal_power_w,
        "settling_time_s": args.settling_time,
        "cooldown_time_s": args.cooldown_time,
        "basis": args.basis,
        "enable_alignment": args.enable_alignment,
        "alignment_active": alignment_active,
        "newport_position_logging": newport_log is not None,
        "total_steps": total_steps,
        "dry_run": args.dry_run,
        "label": args.label,
        "config_path": args.config,
        "model_h5": args.model_h5,
        "acquisitions_per_step": args.acquisitions_per_step,
    }
    manifest_path = save_run_manifest(
        manifest_dir=str(run_dir),
        sweep_params=manifest_params,
        z_target=np.zeros(NUM_ZERNIKE),
        mirror_num=mirror_num,
    )
    # Notice: This line is required for supervisor regex run_dir discovery!
    print(f"[Setup] Run manifest saved to: {manifest_path}")

    # Ensure clean 0 A state before baseline
    driver.set_currents(np.zeros(NUM_ACTUATORS, dtype=np.float64))

    # CRITICAL: Ensure 4Sight ROUGH pupil and analysis masks are set BEFORE Newport alignment passes
    if not args.dry_run and hasattr(sensor, "identify_pupil"):
        print("[Setup] Setting 4Sight ROUGH pupil and analysis masks before alignment...")
        try:
            sensor.identify_pupil(force_recalibrate=False)
        except Exception as p_err:
            print(f"[Setup Warning] Could not calibrate/apply pupil before alignment: {p_err}")

    # Pre-alignment passes before freezing baseline
    if alignment_active and align_cb is not None:
        print("[Setup] Performing initial Newport SMC100 prealignment passes (7 passes)...")
        try:
            if hasattr(align_cb, "realign"):
                align_cb.realign(iterations=7)
            else:
                for p in range(7):
                    align_cb()
            print("[Setup] Prealignment complete.")
        except Exception as e:
            print(f"[Setup Alignment Warning] Initial alignment pass error: {e}")

    # Baseline 0 A measurement (Step 0)
    print("\n[Baseline Step 0] Acquiring 0 A reference wavefront...")
    meas_base = sensor.acquire_wavefront()
    z_base = meas_base.zernikes.copy()
    z_base[0:4] = 0.0
    base_wfe_nm = float(np.sqrt(np.sum(z_base[4:36] ** 2)) * 1e9)
    print(f"  Unpowered Glass Static WFE (Z5..Z36): {base_wfe_nm:.2f} nm")
    np.save(run_dir / "z_base.npy", z_base)
    if hasattr(meas_base, "opd_map") and getattr(meas_base, "opd_map") is not None:
        np.save(run_dir / "baseline_surface.npy", meas_base.opd_map)

    # Metrology state
    align_count = 0
    t_last_cmd = time.time()
    delta_z_matrix = np.zeros((NUM_ZERNIKE, args.num_modes), dtype=np.float64)
    creep_matrix = np.zeros((NUM_ZERNIKE, args.num_modes), dtype=np.float64)
    z_last_cooldown = z_base.copy()

    try:
        for m_idx in range(args.num_modes):
            mode_num = m_idx + 1
            v_k = basis_vectors[m_idx]
            u_k = commands[m_idx]
            print("\n" + "=" * 75)
            print(f" Mode {mode_num}/{args.num_modes}: Push-Pull Calibration ({args.modal_rms_ma:.1f} mA RMS)")
            print("=" * 75)

            # -------------------------------------------------------------
            # 1. PUSH (+u_k)
            # -------------------------------------------------------------
            step_push = m_idx * 3 + 1
            print(f"\n[Step {step_push}/{total_steps}] Command PUSH (+u_{mode_num})...")
            if policy_mgr is not None:
                policy_mgr.set_active_step(True, f"push_m{mode_num}")
            driver.set_currents(u_k)
            t_last_cmd = time.time()
            if not args.dry_run and args.settling_time > 0:
                driver.wait_for_settling(timeout_s=args.settling_time, alignment_callback=None)

            meas_plus = sensor.acquire_wavefront()
            z_plus = meas_plus.zernikes.copy()
            z_plus[0:4] = 0.0
            stage_pos = newport_log.record(f"push_m{mode_num}", step_push) if newport_log else None

            # Metrology log for PUSH
            _log_step_telemetry(
                run_dir=run_dir,
                step=step_push,
                meas=meas_plus,
                z_meas=z_plus,
                z_base=z_base,
                u_cmd=u_k,
                t_run_start=t_run_start,
                t_last_cmd=t_last_cmd,
                align_count=align_count,
                num_modes=args.num_modes,
                U_svd=U_svd,
                S_svd=S_svd,
                Vt_svd=Vt_svd,
                stage_pos=stage_pos,
                config=config,
            )

            # -------------------------------------------------------------
            # 2. PULL (-u_k)
            # -------------------------------------------------------------
            step_pull = m_idx * 3 + 2
            print(f"\n[Step {step_pull}/{total_steps}] Command PULL (-u_{mode_num})...")
            if policy_mgr is not None:
                policy_mgr.set_active_step(True, f"pull_m{mode_num}")
            driver.set_currents(-u_k)
            t_last_cmd = time.time()
            if not args.dry_run and args.settling_time > 0:
                driver.wait_for_settling(timeout_s=args.settling_time, alignment_callback=None)

            meas_minus = sensor.acquire_wavefront()
            z_minus = meas_minus.zernikes.copy()
            z_minus[0:4] = 0.0
            stage_pos = newport_log.record(f"pull_m{mode_num}", step_pull) if newport_log else None

            # Metrology log for PULL
            _log_step_telemetry(
                run_dir=run_dir,
                step=step_pull,
                meas=meas_minus,
                z_meas=z_minus,
                z_base=z_base,
                u_cmd=-u_k,
                t_run_start=t_run_start,
                t_last_cmd=t_last_cmd,
                align_count=align_count,
                num_modes=args.num_modes,
                U_svd=U_svd,
                S_svd=S_svd,
                Vt_svd=Vt_svd,
                stage_pos=stage_pos,
                config=config,
            )

            # -------------------------------------------------------------
            # 3. COOLDOWN (0 A)
            # -------------------------------------------------------------
            step_cool = m_idx * 3 + 3
            print(f"\n[Step {step_cool}/{total_steps}] Command COOLDOWN (0 A)...")
            if policy_mgr is not None:
                policy_mgr.set_active_step(False, f"cooldown_m{mode_num}")
            driver.set_currents(np.zeros(NUM_ACTUATORS, dtype=np.float64))
            t_last_cmd = time.time()

            align_passes_run = 0
            if alignment_active and align_cb is not None and policy_mgr is not None and m_idx < args.num_modes - 1:
                realigned = policy_mgr.evaluate_inter_test_alignment(meas_minus.zernikes, context=f"inter_mode_{mode_num}")
                if realigned:
                    align_passes_run = policy_mgr.passes_per_realign
            align_count = align_passes_run

            if not args.dry_run and args.cooldown_time > 0:
                driver.wait_for_settling(timeout_s=args.cooldown_time, alignment_callback=None)

            meas_zero = sensor.acquire_wavefront()
            z_zero = meas_zero.zernikes.copy()
            z_zero[0:4] = 0.0
            stage_pos = newport_log.record(f"cooldown_m{mode_num}", step_cool) if newport_log else None

            # Metrology log for COOLDOWN
            _log_step_telemetry(
                run_dir=run_dir,
                step=step_cool,
                meas=meas_zero,
                z_meas=z_zero,
                z_base=z_base,
                u_cmd=np.zeros(NUM_ACTUATORS, dtype=np.float64),
                t_run_start=t_run_start,
                t_last_cmd=t_last_cmd,
                align_count=align_count,
                num_modes=args.num_modes,
                U_svd=U_svd,
                S_svd=S_svd,
                Vt_svd=Vt_svd,
                stage_pos=stage_pos,
                config=config,
            )

            # -------------------------------------------------------------
            # 4. Differential response & Creep computation
            # -------------------------------------------------------------
            # Delta_z_k = (z_plus - z_minus) / (2 * a_k) [m OPD / A]
            delta_z_k = (z_plus - z_minus) / (2.0 * a_k)
            delta_z_matrix[:, m_idx] = delta_z_k

            # Creep_k = z_zero - z_last_cooldown [m OPD]
            creep_k = z_zero - z_last_cooldown
            creep_matrix[:, m_idx] = creep_k
            z_last_cooldown = z_zero.copy()

            d_resp_rms_nm = float(np.sqrt(np.sum(delta_z_k[4:36] ** 2)) * 1e9)
            creep_rms_nm = float(np.sqrt(np.sum(creep_k[4:36] ** 2)) * 1e9)
            print(f"  [Mode {mode_num} Result] Differential Gain: {d_resp_rms_nm:.2f} nm/A | Inter-mode Creep: {creep_rms_nm:.2f} nm")

    except KeyboardInterrupt:
        print("\n[PushPull] Interrupted by user; triggering emergency stop...")
        driver.emergency_stop()
        return 130
    except Exception as e:
        print(f"\n[PushPull FATAL ERROR] {e}")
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
    print("\n" + "=" * 80)
    print(" Exporting Calibration Artifacts")
    print("=" * 80)

    # 1. Modal response matrix (36 x num_modes) in m OPD / A
    resp_path = run_dir / "modal_response_matrix.npy"
    np.save(resp_path, delta_z_matrix)
    print(f"Saved modal response matrix to: {resp_path}")

    # 2. Creep / drift matrix (36 x num_modes) in m OPD
    creep_path = run_dir / "creep_drift_matrix.npy"
    np.save(creep_path, creep_matrix)
    print(f"Saved creep drift matrix to: {creep_path}")

    # 3. Full reconstructed G (36 x 24) and G_modal.h5
    # Projection update: G_reconstructed = G_nom + (Delta_Z - G_nom @ V^T) @ V
    V = basis_vectors[:args.num_modes, :]  # (num_modes, 24)
    G_proj_update = G_nom.copy()
    G_proj_update += (delta_z_matrix - G_nom @ V.T) @ V
    G_proj_update[0:4, :] = 0.0  # Zero Z1..Z4

    model_decomp = compute_modal_decomposition(G_proj_update, cutoff_ratio=0.02)
    h5_path = run_dir / "G_modal.h5"
    save_interaction_matrix_h5(
        model=model_decomp,
        output_path=str(h5_path),
        metadata={
            "modal_rms_ma": float(args.modal_rms_ma),
            "num_modes": int(args.num_modes),
            "basis": str(args.basis),
            "settling_time_s": float(args.settling_time),
            "cooldown_time_s": float(args.cooldown_time),
            "total_elapsed_s": float(time.time() - t_run_start),
        },
    )

    # Also store extra datasets in G_modal.h5 for detailed post-processing
    with h5py.File(str(h5_path), "a") as f:
        f.create_dataset("modal_response", data=delta_z_matrix)
        f.create_dataset("creep", data=creep_matrix)
        f.create_dataset("modal_basis", data=V)

    print(f"Saved calibrated modal model to: {h5_path} (rank={model_decomp.rank}, cond={model_decomp.condition_number:.1f})")

    total_time_min = (time.time() - t_run_start) / 60.0
    print(f"\n[PushPull COMPLETE] {args.num_modes} modes completed successfully in {total_time_min:.1f} minutes.")
    try:
        tee_out.close_log()
    except Exception:
        pass
    return 0


def _log_step_telemetry(
    run_dir: Path,
    step: int,
    meas: Any,
    z_meas: np.ndarray,
    z_base: np.ndarray,
    u_cmd: np.ndarray,
    t_run_start: float,
    t_last_cmd: float,
    align_count: int,
    num_modes: int,
    U_svd: np.ndarray,
    S_svd: np.ndarray,
    Vt_svd: np.ndarray,
    stage_pos: Optional[List[float]],
    config: Dict[str, Any],
) -> None:
    """Format and write full 214-column metrology row via save_step_metrology."""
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
        "acq_duration_s": round(meta["acquisition_end"] - meta["acquisition_start"], 1) if "acquisition_start" in meta else "",
        "surface_rms_nm": round(meta["surface_rms_nm"], 3) if "surface_rms_nm" in meta else "",
        "surface_pv_nm": round(meta["surface_pv_nm"], 3) if "surface_pv_nm" in meta else "",
        "valid_pixels": meta.get("valid_pixels", 500 * 500),
        "gain": 0.0,
        "cutoff_ratio": 0.0,
        "svd_rank": num_modes,
        "residual_rms_nm": round(res_rms, 4),
        "subspace_residual_rms_nm": round(res_rms, 4),
        "subspace_target_rms_nm": round(res_rms, 4),
        "power_w": round(p_watts, 6),
        "max_current_a": round(max_cur, 6),
        "mean_current_a": round(mean_cur, 6),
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
        modal_error=U_svd.T @ err_nm,
        modal_cmd=S_svd * (Vt_svd @ u_cmd) * 1e9,
        n_modal=len(S_svd),
    )


if __name__ == "__main__":
    sys.exit(main())
