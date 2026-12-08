"""
mirror_control.scripts.run_72h_weekend_suite

Master Supervisor for the LFAST Calibration & Diagnostic Campaigns:
  - 30-Hour Diagnostic Plan (default, --plan 30h-diagnostic, Tracks 1-5, 14 Tests)
  - 72-Hour Weekend Plan (--plan 72h, 26 Tests across Phase 1 and Phase 2)
  - Repeat Phase 1 Sweep (--plan repeat-phase1, 14 Tests across 3 to 45 mA RMS)

Features:
  - Checkpoint and resume support (--start-at N, --only "1,2,5")
  - Subprocess isolation with automatic retry on transient failure
  - 4Sight SOAP health pinging before each test
  - 10-minute inter-test 0 A thermal rest
  - Centralized batch logging to weekend_72h_index.csv
  - Emergency hardware zeroing on interrupt or critical fault

Usage:
    python -m mirror_control.scripts.run_72h_weekend_suite --list
    python -m mirror_control.scripts.run_72h_weekend_suite --plan 30h-diagnostic --list
    python -m mirror_control.scripts.run_72h_weekend_suite --plan 30h-diagnostic --smoke
    python -m mirror_control.scripts.run_72h_weekend_suite --plan 30h-diagnostic --only 1
    python -m mirror_control.scripts.run_72h_weekend_suite --plan 30h-diagnostic --dry-run
"""

import argparse
import csv
import datetime
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MC_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = MC_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mirror_control.interferometer.config import get_mirror_params
from mirror_control.interferometer import foursight_manager


def zero_currents(reason: str = "fail-safe hold", dry_run: bool = False) -> None:
    """Command emergency stop on all TECs to hold 0 A."""
    if dry_run:
        print(f"[Supervisor] Zeroed TEC currents (dry-run: {reason}).")
        return
    try:
        from mirror_control.hardware.tec_driver import TecDriver
        TecDriver().emergency_stop()
        print(f"[Supervisor] Zeroed TEC currents ({reason}).")
    except Exception as e:
        print(f"[Supervisor WARNING] Could not zero TEC currents ({reason}): {e}")


STARTUP_S = 30.0
DEFAULT_STEP_OVERHEAD_S = 35.0
DEFAULT_INTER_TEST_REST_S = 600.0  # 10 minutes
DEFAULT_SETTLING_S = 360.0
DEFAULT_COOLDOWN_S = 180.0
RUN_DIR_RE = re.compile(r"Run manifest saved to:\s*(.+?)\s*$", re.MULTILINE)

INDEX_FIELDS = [
    "idx",
    "phase",
    "name",
    "module",
    "amplitude_ma",
    "status",
    "exit_code",
    "attempts",
    "start",
    "end",
    "duration_min",
    "planned_min",
    "steps_expected",
    "steps_logged",
    "run_dir",
    "description",
]


@dataclass
class SuiteTest:
    idx: int
    phase: str
    name: str
    module: str
    amplitude_ma: float
    description: str
    args: List[str]
    steps_expected: int
    planned_duration_s: float

    def child_args(self) -> List[str]:
        return self.args


def build_30h_diagnostic_plan(
    settle_s: float = DEFAULT_SETTLING_S,
    cooldown_s: float = DEFAULT_COOLDOWN_S,
    enable_alignment: bool = False,
    alignment_policy: str = "step-gated",
    acq_per_step: int = 5,
) -> List[SuiteTest]:
    """Construct the 30-Hour Diagnostic & Calibration Plan (Tracks 1-5, 14 Tests).
    
    Tracks:
      - Track 1 (Test 1): Metrology Health & Newport Policy Benchmark (1.5 h)
      - Track 2 (Tests 2-7): Decoupled Iso-Amplitude Superposition Benchmark (6.0 h)
      - Track 3 (Tests 8-9): Support Friction & Mechanical Hysteresis Diagnostic (6.0 h)
      - Track 4 (Tests 10-11): Unipolar Thermal Decoupling & Joule Probe (4.5 h)
      - Track 5 (Tests 12-14): Closed-Loop Wavefront Correction Architecture (10.0 h)
    """
    plan: List[SuiteTest] = []
    overhead = DEFAULT_STEP_OVERHEAD_S

    triplet_dur_s = STARTUP_S + 3 * ((settle_s + overhead) * 2) + (cooldown_s + overhead)

    # -------------------------------------------------------------
    # TRACK 1: Metrology Health & Newport Alignment Policy Benchmark (Test 1)
    # -------------------------------------------------------------
    t1_args = [
        "--mode-a", "1",
        "--mode-b", "2",
        "--modal-rms-ma", "6.0",
        "--iso-amplitude",
        "--alignment-policy", alignment_policy,
        "--settling-time", f"{settle_s:g}",
        "--cooldown-time", f"{cooldown_s:g}",
        "--label", "01_track1_newport_policy_benchmark",
        "--acquisitions-per-step", str(acq_per_step),
    ]
    if enable_alignment:
        t1_args += ["--enable-alignment"]

    plan.append(SuiteTest(
        idx=1,
        phase="Track 1 (Alignment Benchmark)",
        name="01_track1_newport_policy_benchmark",
        module="mirror_control.scripts.run_svd_superposition",
        amplitude_ma=6.0,
        description="Track 1: Socket watchdog, 1-hour drift baseline, and Step-Gated realignment validation",
        args=t1_args,
        steps_expected=9,
        planned_duration_s=triplet_dur_s if settle_s > 0 else 10.0,
    ))

    # -------------------------------------------------------------
    # TRACK 2: Decoupled Iso-Amplitude Superposition Benchmark (Tests 2-7)
    # -------------------------------------------------------------
    t2_pairs = [
        (2, 1, 2, "02_track2_iso_m01_m02", "Orthogonal astigmatism pair at 6.0 mA RMS (Iso-Amplitude)"),
        (3, 2, 3, "03_track2_iso_m02_m03", "Astigmatism + trefoil pair at 6.0 mA RMS (Iso-Amplitude)"),
        (4, 3, 4, "04_track2_iso_m03_m04", "Quadrature trefoil pair at 6.0 mA RMS (Iso-Amplitude)"),
        (5, 1, 6, "05_track2_iso_m01_m06", "Astigmatism + higher-order mode at 6.0 mA RMS (Iso-Amplitude)"),
        (6, 5, 6, "06_track2_iso_m05_m06", "Intermediate bending modes at 6.0 mA RMS (Iso-Amplitude)"),
        (7, 1, 8, "07_track2_iso_m01_m08", "Cross-spatial frequency pair at 6.0 mA RMS (Iso-Amplitude)"),
    ]
    for idx, ma, mb, name, desc in t2_pairs:
        t2_args = [
            "--mode-a", str(ma),
            "--mode-b", str(mb),
            "--modal-rms-ma", "6.0",
            "--iso-amplitude",
            "--alignment-policy", alignment_policy,
            "--settling-time", f"{settle_s:g}",
            "--cooldown-time", f"{cooldown_s:g}",
            "--label", name,
            "--acquisitions-per-step", str(acq_per_step),
        ]
        if enable_alignment:
            t2_args += ["--enable-alignment"]

        plan.append(SuiteTest(
            idx=idx,
            phase="Track 2 (Iso-Amplitude Superpos)",
            name=name,
            module="mirror_control.scripts.run_svd_superposition",
            amplitude_ma=6.0,
            description=f"Track 2: {desc}",
            args=t2_args,
            steps_expected=9,
            planned_duration_s=triplet_dur_s if settle_s > 0 else 10.0,
        ))

    # -------------------------------------------------------------
    # TRACK 3: Support Friction & Mechanical Hysteresis Diagnostic (Tests 8-9)
    # -------------------------------------------------------------
    t3_specs = [
        (8, 1, "08_track3_hysteresis_loop_m01", "Support friction staircase loop on Mode 1 (0 to +/-15 mA)"),
        (9, 3, "09_track3_hysteresis_loop_m03", "Support friction staircase loop on Mode 3 (0 to +/-15 mA)"),
    ]
    hyst_step_dur = (settle_s + overhead) if settle_s > 0 else 0.5
    hyst_dur_s = STARTUP_S + 21 * hyst_step_dur
    for idx, mode_num, name, desc in t3_specs:
        t3_args = [
            "--mode", str(mode_num),
            "--max-current-ma", "15.0",
            "--settling-time", f"{settle_s:g}",
            "--alignment-policy", alignment_policy,
            "--label", name,
        ]
        plan.append(SuiteTest(
            idx=idx,
            phase="Track 3 (Support Hysteresis)",
            name=name,
            module="mirror_control.scripts.run_hysteresis_loop",
            amplitude_ma=15.0,
            description=f"Track 3: {desc}",
            args=t3_args,
            steps_expected=21,
            planned_duration_s=hyst_dur_s if settle_s > 0 else 10.0,
        ))

    # -------------------------------------------------------------
    # TRACK 4: Unipolar Thermal Decoupling & Joule Probe (Tests 10-11)
    # -------------------------------------------------------------
    t4_specs = [
        (10, 1, "10_track4_unipolar_decay_m01", "Unipolar +/-15 mA step with 30m thermal decay tracking on Mode 1"),
        (11, 4, "11_track4_unipolar_decay_m04", "Unipolar +/-15 mA step with 30m thermal decay tracking on Mode 4"),
    ]
    decay_s = 2.0 if settle_s == 0 else 1800.0
    cadence_s = 1.0 if settle_s == 0 else 60.0
    unipolar_dur_s = STARTUP_S + 2 * (settle_s + overhead) + 2 * decay_s
    for idx, mode_num, name, desc in t4_specs:
        t4_args = [
            "--mode", str(mode_num),
            "--current-ma", "15.0",
            "--hold-time-s", f"{settle_s:g}",
            "--decay-time-s", f"{decay_s:g}",
            "--decay-cadence-s", f"{cadence_s:g}",
            "--alignment-policy", alignment_policy,
        ]
        plan.append(SuiteTest(
            idx=idx,
            phase="Track 4 (Unipolar Decoupling)",
            name=name,
            module="mirror_control.scripts.run_unipolar_thermal_decay",
            amplitude_ma=15.0,
            description=f"Track 4: {desc}",
            args=t4_args,
            steps_expected=4,
            planned_duration_s=unipolar_dur_s if settle_s > 0 else 10.0,
        ))

    # -------------------------------------------------------------
    # TRACK 5: Closed-Loop Wavefront Correction Architecture (Tests 12-14)
    # -------------------------------------------------------------
    t5_specs = [
        (12, "subspace", 25.0, 8, "12_track5_closed_loop_subspace", "Closed-loop correction of retargeted azimuthal subspace: astigmatism, trefoil, quatrefoil, pentafoil (25 nm RMS)"),
        (13, "kolmogorov", 35.0, 10, "13_track5_closed_loop_kolmogorov", "Closed-loop correction of Kolmogorov disturbance (35 nm RMS, 8 SVD modes corrected)"),
        (14, "soak", 0.0, 12, "14_track5_closed_loop_drift_soak", "Closed-loop steady-state thermal drift rejection soak test (2 hours)"),
    ]
    for idx, dist, target_rms, default_iters, name, desc in t5_specs:
        iters = 2 if settle_s == 0 else default_iters
        t5_dur_s = STARTUP_S + iters * (settle_s + overhead)
        t5_args = [
            "--disturbance", dist,
            "--target-rms-nm", str(target_rms),
            "--iterations", str(iters),
            "--gain", "0.08",
            "--settle-s", f"{settle_s:g}",
            "--max-svd-modes", "8",
            "--alignment-policy", alignment_policy,
        ]
        plan.append(SuiteTest(
            idx=idx,
            phase="Track 5 (Closed-Loop Correction)",
            name=name,
            module="mirror_control.scripts.run_closed_loop_demo",
            amplitude_ma=15.0,
            description=f"Track 5: {desc}",
            args=t5_args,
            steps_expected=iters,
            planned_duration_s=t5_dur_s if settle_s > 0 else 10.0,
        ))

    return plan


def build_72h_plan(
    settle_s: float = DEFAULT_SETTLING_S,
    cooldown_s: float = DEFAULT_COOLDOWN_S,
    enable_alignment: bool = False,
    acq_per_step: int = 5,
    repeat_phase1: bool = False,
) -> List[SuiteTest]:
    """Construct legacy weekend calibration plan (Phase 1 & Phase 2)."""
    plan: List[SuiteTest] = []
    overhead = DEFAULT_STEP_OVERHEAD_S

    if repeat_phase1:
        phase1_amps = [3.0, 3.0, 6.0, 6.0, 9.0, 9.0, 12.0, 12.0, 15.0, 15.0, 30.0, 30.0, 45.0, 45.0]
        time_per_mode = (settle_s + overhead) * 2 + (cooldown_s + overhead)
        phase1_dur_s = STARTUP_S + 14 * time_per_mode

        for i, amp in enumerate(phase1_amps, 1):
            rep = 1 if i % 2 != 0 else 2
            name = f"{i:02d}_svd14_amp{int(amp):03d}_rep{rep}"
            desc = f"Phase 1 Repeat: 14-mode SVD push-pull linearity sweep at {amp:.0f} mA RMS (duplicate #{rep})"
            args = [
                "--num-modes", "14",
                "--modal-rms-ma", f"{amp:g}",
                "--settling-time", f"{settle_s:g}",
                "--cooldown-time", f"{cooldown_s:g}",
                "--label", name,
                "--acquisitions-per-step", str(acq_per_step),
            ]
            if enable_alignment:
                args += ["--enable-alignment"]

            plan.append(SuiteTest(
                idx=i,
                phase="Phase 1 (Expanded Linearity)",
                name=name,
                module="mirror_control.scripts.run_svd_push_pull",
                amplitude_ma=amp,
                description=desc,
                args=args,
                steps_expected=42,
                planned_duration_s=phase1_dur_s,
            ))
        return plan

    # Phase 1: Fine-Grained Linearity (0-15 mA) — 10 Runs
    phase1_amps = [3.0, 3.0, 6.0, 6.0, 9.0, 9.0, 12.0, 12.0, 15.0, 15.0]
    time_per_mode = (settle_s + overhead) * 2 + (cooldown_s + overhead)
    phase1_dur_s = STARTUP_S + 14 * time_per_mode

    for i, amp in enumerate(phase1_amps, 1):
        rep = 1 if i % 2 != 0 else 2
        name = f"{i:02d}_svd14_amp{int(amp):03d}_rep{rep}"
        desc = f"Phase 1: 14-mode SVD push-pull linearity sweep at {amp:.0f} mA RMS (duplicate #{rep})"
        args = [
            "--num-modes", "14",
            "--modal-rms-ma", f"{amp:g}",
            "--settling-time", f"{settle_s:g}",
            "--cooldown-time", f"{cooldown_s:g}",
            "--label", name,
            "--acquisitions-per-step", str(acq_per_step),
        ]
        if enable_alignment:
            args += ["--enable-alignment"]

        plan.append(SuiteTest(
            idx=i,
            phase="Phase 1 (Linearity)",
            name=name,
            module="mirror_control.scripts.run_svd_push_pull",
            amplitude_ma=amp,
            description=desc,
            args=args,
            steps_expected=42,
            planned_duration_s=phase1_dur_s,
        ))

    # Phase 2: Lean Pathfinding Mission (16 diagnostic blocks)
    triplet_dur_s = STARTUP_S + 3 * ((settle_s + overhead) * 2) + (cooldown_s + overhead)
    single_dur_s = STARTUP_S + (settle_s + overhead) * 2 + (cooldown_s + overhead)

    p2_specs = [
        (11, "Campaign A", "11_superpos_m01_m02_amp006", 6.0, "Mode 1 + Mode 2 superposition at 6 mA RMS (linear regime)",
         ["--mode-a", "1", "--mode-b", "2", "--modal-rms-ma", "6.0"], 9, triplet_dur_s),
        (12, "Campaign A", "12_superpos_m01_m02_amp015", 15.0, "Mode 1 + Mode 2 superposition at 15 mA RMS (nominal)",
         ["--mode-a", "1", "--mode-b", "2", "--modal-rms-ma", "15.0"], 9, triplet_dur_s),
        (13, "Campaign A", "13_superpos_m03_m04_amp015", 15.0, "Mode 3 + Mode 4 trefoil superposition at 15 mA RMS",
         ["--mode-a", "3", "--mode-b", "4", "--modal-rms-ma", "15.0"], 9, triplet_dur_s),
        (14, "Campaign A", "14_superpos_m11_m14_amp015", 15.0, "Mode 11 + Mode 14 high-order edge mode superposition at 15 mA RMS",
         ["--mode-a", "11", "--mode-b", "14", "--modal-rms-ma", "15.0"], 9, triplet_dur_s),
        (15, "Campaign A", "15_superpos_m01_m14_amp015", 15.0, "Cross-scale: Mode 1 (global) + Mode 14 (edge) at 15 mA RMS",
         ["--mode-a", "1", "--mode-b", "14", "--modal-rms-ma", "15.0"], 9, triplet_dur_s),
        (16, "Campaign A", "16_superpos_collision_amp015", 15.0, "Actuator collision: Mode 1 + Mode 6 constructive interference",
         ["--mode-a", "1", "--mode-b", "6", "--modal-rms-ma", "15.0"], 9, triplet_dur_s),

        (17, "Campaign B", "17_comp_gravity_thermal_amp006", 6.0, "Synthesized gravity+thermal shape (6 modes) at 6 mA RMS",
         ["--composite", "1,2,3,4,7,8", "--modal-rms-ma", "6.0"], 3, single_dur_s),
        (18, "Campaign B", "18_comp_gravity_thermal_amp015", 15.0, "Synthesized gravity+thermal shape (6 modes) at 15 mA RMS",
         ["--composite", "1,2,3,4,7,8", "--modal-rms-ma", "15.0"], 3, single_dur_s),
        (19, "Campaign B", "19_comp_full14_kolmogorov_amp010", 10.0, "Full 14-mode SVD vector with Kolmogorov roll-off at 10 mA RMS",
         ["--composite", "full14", "--modal-rms-ma", "10.0"], 3, single_dur_s),
        (20, "Campaign B", "20_headroom_stress_vector", 12.0, "Headroom stress vector (Peak: 25 mA, RMS <= 12 mA)",
         ["--composite", "1,2,5,6", "--modal-rms-ma", "12.0", "--peak-stress-ma", "25.0"], 3, single_dur_s),

        (21, "Campaign C", "21_superpos_m01_m02_amp030", 30.0, "Mode 1 + Mode 2 transition threshold at 30 mA RMS",
         ["--mode-a", "1", "--mode-b", "2", "--modal-rms-ma", "30.0"], 9, triplet_dur_s),
        (22, "Campaign C", "22_superpos_m01_m02_amp045", 45.0, "Mode 1 + Mode 2 Joule-dominated regime at 45 mA RMS",
         ["--mode-a", "1", "--mode-b", "2", "--modal-rms-ma", "45.0"], 9, triplet_dur_s),
        (23, "Campaign C", "23_decoupling_probe_m01_amp030", 30.0, "Block C3 Peltier/Joule decoupling probe at 30 mA + 45m decay track",
         ["--mode-a", "1", "--modal-rms-ma", "30.0", "--decoupling-probe", "--extended-decay-min", "45.0"], 4, single_dur_s + 2700.0),

        (24, "Campaign D", "24_mount_anisotropy_m01_m02", 15.0, "Mount anisotropy: Mode 1 (0 deg) vs Mode 2 (45 deg) at 15 mA RMS",
         ["--mode-a", "1", "--mode-b", "2", "--modal-rms-ma", "15.0"], 9, triplet_dur_s),
        (25, "Campaign D", "25_mount_anisotropy_m03_m04", 15.0, "Degenerate trefoil mount anisotropy: Mode 3 vs Mode 4 at 15 mA RMS",
         ["--mode-a", "3", "--mode-b", "4", "--modal-rms-ma", "15.0"], 9, triplet_dur_s),
        (26, "Campaign D", "26_boundary_impulse_act04_act16", 15.0, "Boundary impulse: Inner TEC #4 vs Outer TEC #16 at 15 mA",
         ["--single-actuator", "4", "--modal-rms-ma", "15.0"], 3, single_dur_s),
    ]

    for idx, camp, name, amp, desc, extra_args, steps, dur in p2_specs:
        args = extra_args + [
            "--settling-time", f"{settle_s:g}",
            "--cooldown-time", f"{cooldown_s:g}",
            "--label", name,
            "--acquisitions-per-step", str(acq_per_step),
        ]
        if enable_alignment:
            args += ["--enable-alignment"]

        plan.append(SuiteTest(
            idx=idx,
            phase=f"Phase 2 ({camp})",
            name=name,
            module="mirror_control.scripts.run_svd_superposition",
            amplitude_ma=amp,
            description=f"{camp}: {desc}",
            args=args,
            steps_expected=steps,
            planned_duration_s=dur,
        ))

    return plan


def format_plan_table(plan: List[SuiteTest], rest_s: float = DEFAULT_INTER_TEST_REST_S) -> str:
    lines = [f"{'#':>2}  {'Phase':<32} {'Name':<38} {'mA':>4} {'min':>6} {'cum h':>6}"]
    lines.append("-" * 92)
    cum_s = 0.0
    for t in plan:
        cum_s += t.planned_duration_s
        lines.append(f"{t.idx:>2}  {t.phase:<32} {t.name:<38} {t.amplitude_ma:>4.0f} {t.planned_duration_s / 60.0:>6.1f} {cum_s / 3600.0:>6.2f}")
        cum_s += rest_s

    lines.append("-" * 92)
    lines.append(f"Total Planned Duration: {cum_s / 3600.0:.2f} hours (includes {rest_s / 60.0:.0f}m inter-test resting)")
    return "\n".join(lines)


def run_child_process(
    test: SuiteTest,
    log_path: Path,
    dry_run: bool = False,
    timeout_s: float = 24000.0,
) -> Tuple[int, Optional[Path], bool]:
    """Execute child test in isolated subprocess."""
    cmd = [sys.executable, "-u", "-m", test.module] + test.child_args()
    if dry_run and "--dry-run" not in cmd:
        cmd.append("--dry-run")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(REPO_ROOT),
        env=env,
        bufsize=1,
    )

    state: Dict[str, Optional[Path]] = {"run_dir": None}

    def _stream_and_capture():
        with open(log_path, "a", encoding="utf-8") as f_out:
            while True:
                line = proc.stdout.readline()
                if not line:
                    break
                sys.stdout.write(line)
                sys.stdout.flush()
                f_out.write(line)
                f_out.flush()

                m = RUN_DIR_RE.search(line)
                if m:
                    p = Path(m.group(1).strip())
                    state["run_dir"] = p.parent if p.is_file() or p.suffix else p

    reader = threading.Thread(target=_stream_and_capture, daemon=True)
    reader.start()

    deadline = time.time() + timeout_s
    timed_out = False

    try:
        while proc.poll() is None:
            if time.time() > deadline:
                timed_out = True
                proc.terminate()
                time.sleep(2.0)
                if proc.poll() is None:
                    proc.kill()
                break
            time.sleep(2.0)
    except BaseException:
        proc.kill()
        raise

    proc.wait()
    reader.join(timeout=10)
    return proc.returncode, state["run_dir"], timed_out


def inspect_run_dir(run_dir: Optional[Path]) -> Dict[str, Any]:
    info = {"rows": 0, "has_metro": False, "has_data": False}
    if run_dir is None or not run_dir.exists():
        return info

    metro = run_dir / "metrology_history.csv"
    if metro.exists():
        info["has_metro"] = True
        try:
            with open(metro, "r", encoding="utf-8") as f:
                info["rows"] = max(sum(1 for _ in f) - 1, 0)
        except Exception:
            pass

    info["has_data"] = (
        (run_dir / "superposition_data.h5").exists()
        or (run_dir / "G_modal.h5").exists()
        or (run_dir / "hysteresis_data.h5").exists()
        or (run_dir / "unipolar_thermal_decay.h5").exists()
        or (run_dir / "closed_loop_results.h5").exists()
        or (run_dir / "run_manifest.json").exists()
        or (run_dir / "run_log.txt").exists()
    )
    if info["rows"] == 0 and info["has_data"]:
        info["rows"] = 1
    return info


def write_index_csv(path: Path, rows: List[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="LFAST Calibration Campaign Master Supervisor.")
    p.add_argument("--plan", type=str, choices=["30h-diagnostic", "72h", "repeat-phase1"], default="30h-diagnostic", help="Execution plan: '30h-diagnostic' (default, Tracks 1-5, 14 tests) or '72h' (legacy 26 tests)")
    p.add_argument("--alignment-policy", type=str, choices=["step-gated", "frozen", "continuous"], default="step-gated", help="Newport stage alignment policy (default: step-gated)")
    p.add_argument("--list", action="store_true", help="Print planned test schedule and exit")
    p.add_argument("--smoke", action="store_true", help="Fast smoke test with mock hardware and 0s settling")
    p.add_argument("--dry-run", action="store_true", help="Run with mock hardware drivers and mock wavefront sensor")
    p.add_argument("--start-at", type=int, default=1, help="Test index to start or resume from (1-based, default 1)")
    p.add_argument("--only", type=str, default="", help="Comma-separated test indices to run, e.g. '1,2,11'")
    p.add_argument("--retries", type=int, default=2, help="Automatic retries per failed test (default 2)")
    p.add_argument("--inter-test-rest-s", type=float, default=DEFAULT_INTER_TEST_REST_S, help="0 A thermal rest pause (default 600s)")
    p.add_argument("--settling-time", type=float, default=DEFAULT_SETTLING_S, help="Settling time in seconds (default 360s)")
    p.add_argument("--cooldown-time", type=float, default=DEFAULT_COOLDOWN_S, help="0 A cooldown time in seconds (default 180s)")
    p.add_argument("--enable-alignment", action="store_true", help="Enable Newport SMC100 stage alignment for all tests")
    p.add_argument("--auto-analyze", action="store_true", default=True, help="Auto-run analysis on batch completion")
    p.add_argument("--repeat-phase1", action="store_true", help="Run expanded Phase 1 sweep: [3,3,6,6,9,9,12,12,15,15,30,30,45,45] mA")
    p.add_argument("--fail-fast", action=argparse.BooleanOptionalAction, default=True, help="Halt suite and hold 0 A on unrecoverable failure (default: True)")
    p.add_argument("--no-recycle", action="store_true", help="Disable automatic inter-test 4Sight recycling")
    p.add_argument("--output-dir", type=str, default="", help="Batch master directory")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    settle = 0.0 if args.smoke else args.settling_time
    cool = 0.0 if args.smoke else args.cooldown_time
    rest_s = 0.0 if args.smoke else args.inter_test_rest_s
    dry_run = args.dry_run or args.smoke

    if args.plan == "30h-diagnostic":
        plan = build_30h_diagnostic_plan(
            settle_s=settle,
            cooldown_s=cool,
            enable_alignment=args.enable_alignment,
            alignment_policy=args.alignment_policy,
        )
    elif args.plan == "repeat-phase1" or args.repeat_phase1:
        plan = build_72h_plan(
            settle_s=settle,
            cooldown_s=cool,
            enable_alignment=args.enable_alignment,
            repeat_phase1=True,
        )
    else:
        plan = build_72h_plan(
            settle_s=settle,
            cooldown_s=cool,
            enable_alignment=args.enable_alignment,
            repeat_phase1=args.repeat_phase1,
        )

    if args.list:
        print("\n" + "=" * 92)
        print(f" MASTER PLAN SCHEDULE (Plan: {args.plan.upper()})")
        print("=" * 92)
        print(format_plan_table(plan, rest_s=rest_s))
        return 0

    stamp = datetime.datetime.now()
    if args.output_dir:
        batch_dir = Path(args.output_dir)
    elif dry_run:
        batch_dir = REPO_ROOT / "reports" / f"batch_{args.plan}_{stamp:%Y%m%d_%H%M%S}"
    else:
        try:
            mparams = get_mirror_params("10")
            base_dir = Path(mparams.get("base_path", "C:/Users/lfast-admin/Documents/mirrors/M10/"))
        except Exception:
            base_dir = REPO_ROOT / "reports"
        batch_dir = base_dir / f"{stamp:%Y%m%d}" / f"batch_{args.plan}_{stamp:%H%M%S}"

    batch_dir.mkdir(parents=True, exist_ok=True)
    batch_log = batch_dir / "supervisor.log"
    index_csv = batch_dir / "suite_index.csv"

    print("=" * 92)
    print(f" LFAST MASTER BATCH SUPERVISOR (Plan: {args.plan})")
    print("=" * 92)
    print(f"Batch Folder: {batch_dir}")
    print(f"Total Tests Planned: {len(plan)}")
    print(f"Start Index: {args.start_at} | Dry Run: {dry_run} | Alignment: {args.enable_alignment} ({args.alignment_policy})")
    print()

    selected_indices = None
    if args.only:
        selected_indices = {int(x.strip()) for x in args.only.split(",") if x.strip()}

    index_rows: List[dict] = []
    overall_ok = True

    # Pre-flight 4Sight functional health verification
    if not dry_run:
        print("[Supervisor] Verifying 4Sight functional health (camera driver & WebServices)...")
        if not foursight_manager.ensure_healthy():
            print("[Supervisor ERROR] 4Sight functional health check failed before test 1.")
            if args.fail_fast:
                print("[Supervisor FAIL-FAST] Halting suite and commanding 0 A hold.")
                zero_currents("Pre-flight 4Sight health check failed", dry_run=dry_run)
                return 1

    try:
        for test in plan:
            if selected_indices is not None and test.idx not in selected_indices:
                continue
            if selected_indices is None and test.idx < args.start_at:
                continue

            print("\n" + "#" * 92)
            print(f" EXECUTION: Test {test.idx}/{len(plan)}: {test.name} [{test.phase}]")
            print(f" Description: {test.description}")
            print("#" * 92)

            row: Dict[str, Any] = {
                "idx": test.idx,
                "phase": test.phase,
                "name": test.name,
                "module": test.module,
                "amplitude_ma": test.amplitude_ma,
                "status": "RUNNING",
                "exit_code": "",
                "attempts": 0,
                "start": datetime.datetime.now().isoformat(timespec="seconds"),
                "end": "",
                "duration_min": "",
                "planned_min": round(test.planned_duration_s / 60.0, 1),
                "steps_expected": test.steps_expected,
                "steps_logged": 0,
                "run_dir": "",
                "description": test.description,
            }

            success = False
            last_rc = -1
            run_dir_found: Optional[Path] = None

            for attempt in range(1, args.retries + 2):
                row["attempts"] = attempt
                if attempt > 1:
                    print(f"\n[Supervisor] Retry attempt {attempt}/{args.retries + 1} for {test.name}...")
                    if not args.no_recycle and not dry_run:
                        print("[Supervisor] Executing emergency 4Sight recycle before retry...")
                        foursight_manager.recycle_4sight(dry_run=dry_run)
                    else:
                        time.sleep(10.0)

                t0 = time.time()
                rc, run_dir_found, timed_out = run_child_process(
                    test=test,
                    log_path=batch_log,
                    dry_run=dry_run,
                )
                t_dur_min = (time.time() - t0) / 60.0
                last_rc = rc

                if run_dir_found:
                    row["run_dir"] = str(run_dir_found)

                info = inspect_run_dir(run_dir_found)
                row["steps_logged"] = info["rows"]

                if rc == 0 and info["has_data"]:
                    success = True
                    row["status"] = "OK"
                    row["exit_code"] = 0
                    row["duration_min"] = round(t_dur_min, 1)
                    row["end"] = datetime.datetime.now().isoformat(timespec="seconds")
                    print(f"\n[Supervisor] Test {test.name} COMPLETED OK ({t_dur_min:.1f} min, {info['rows']} steps logged).")
                    break
                else:
                    status_lbl = "TIMEOUT" if timed_out else f"FAIL_RC_{rc}"
                    print(f"\n[Supervisor WARNING] Test {test.name} failed attempt {attempt} ({status_lbl}).")

            if not success:
                overall_ok = False
                row["status"] = f"FAIL_RC_{last_rc}"
                row["exit_code"] = last_rc
                row["end"] = datetime.datetime.now().isoformat(timespec="seconds")
                print(f"\n[Supervisor ERROR] Test {test.name} permanently failed after {row['attempts']} attempts.")
                index_rows.append(row)
                write_index_csv(index_csv, index_rows)
                if args.fail_fast:
                    print(f"\n[Supervisor FAIL-FAST] Halting master suite to protect hardware. Engaging 0 A hold.")
                    zero_currents(f"Permanent failure in test {test.name}", dry_run=dry_run)
                    return 1

            index_rows.append(row)
            write_index_csv(index_csv, index_rows)

            # Inter-test thermal rest & process recycle
            if test.idx < len(plan):
                t_rec_elapsed = 0.0
                if not args.no_recycle and not dry_run:
                    print("\n[Supervisor] Initiating inter-test 4Sight process & hardware driver recycle...")
                    t0_rec = time.time()
                    rec_ok = foursight_manager.recycle_4sight(dry_run=dry_run)
                    t_rec_elapsed = time.time() - t0_rec
                    if not rec_ok and args.fail_fast:
                        print("[Supervisor FAIL-FAST] Inter-test 4Sight recycle failed. Engaging 0 A hold.")
                        zero_currents("Inter-test 4Sight recycle failed", dry_run=dry_run)
                        return 1

                remaining_rest = max(0.0, rest_s - t_rec_elapsed)
                if remaining_rest > 0:
                    print(f"\n[Supervisor] Inter-test 0 A thermal resting for {remaining_rest / 60.0:.1f} minutes...")
                    time.sleep(remaining_rest)

    except KeyboardInterrupt:
        print("\n[Supervisor] Interrupted by user; batch aborted.")
        zero_currents("User keyboard interrupt", dry_run=dry_run)
        return 130

    print("\n" + "=" * 92)
    print(" BATCH CAMPAIGN FINISHED")
    print(f" Summary written to: {index_csv}")
    print("=" * 92)

    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
