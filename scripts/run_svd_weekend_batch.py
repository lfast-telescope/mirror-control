"""
mirror_control.scripts.run_svd_weekend_batch

10-Test Weekend Batch Supervisor for the M10 active primary mirror SVD linearity sweep:
    RMS Currents (mA) = [15, 15, 30, 30, 45, 45, 60, 60, 75, 75]

Orchestrates sequential execution of 14-mode SVD push-pull characterization runs across
5 current amplitude levels with duplicate runs for repeatability variance analysis.
Includes 4Sight SOAP WebServices health pinging, subprocess isolation with automatic retry,
inter-test 10-minute 0 A thermal resting, and hardware emergency stop handling.

Usage:
    python -m mirror_control.scripts.run_svd_weekend_batch --list
    python -m mirror_control.scripts.run_svd_weekend_batch --smoke
    python -m mirror_control.scripts.run_svd_weekend_batch --start-at 6
    python -m mirror_control.scripts.run_svd_weekend_batch --enable-alignment --settling-time 360 --cooldown-time 180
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

CHILD_MODULE = "mirror_control.scripts.run_svd_push_pull"
ALIGNMENT_UNAVAILABLE_EXIT = 3
STARTUP_S = 30.0
DEFAULT_STEP_OVERHEAD_S = 35.0
DEFAULT_INTER_TEST_REST_S = 600.0  # 10 minutes
DEFAULT_SETTLING_S = 360.0
DEFAULT_COOLDOWN_S = 180.0
DEFAULT_NUM_MODES = 14
RUN_DIR_RE = re.compile(r"Run manifest saved to:\s*(.+?)\s*$", re.MULTILINE)

RMS_LADDER_MA = [15.0, 15.0, 30.0, 30.0, 45.0, 45.0, 60.0, 60.0, 75.0, 75.0, 90, 90]

INDEX_FIELDS = [
    "idx",
    "name",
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
    "alignment_expected",
    "alignment_active",
    "run_dir",
    "description",
]


@dataclass
class SVDTest:
    idx: int
    name: str
    amplitude_ma: float
    num_modes: int
    settle_s: float
    cooldown_s: float
    alignment: bool
    description: str
    extra_args: List[str] = field(default_factory=list)

    @property
    def steps(self) -> int:
        return self.num_modes * 3

    def child_args(self) -> List[str]:
        args = [
            "--num-modes", str(self.num_modes),
            "--modal-rms-ma", f"{self.amplitude_ma:g}",
            "--settling-time", f"{self.settle_s:g}",
            "--cooldown-time", f"{self.cooldown_s:g}",
            "--label", self.name,
        ]
        if self.alignment:
            args += ["--enable-alignment", "--require-alignment"]
        return args + self.extra_args

    def planned_s(self, step_overhead_s: float = DEFAULT_STEP_OVERHEAD_S) -> float:
        # Per mode: Push (settle + acq) + Pull (settle + acq) + Cooldown (cool + acq)
        time_per_mode = (self.settle_s + step_overhead_s) + (self.settle_s + step_overhead_s) + (self.cooldown_s + step_overhead_s)
        return STARTUP_S + self.num_modes * time_per_mode


def build_plan(
    settle_s: float = DEFAULT_SETTLING_S,
    cooldown_s: float = DEFAULT_COOLDOWN_S,
    num_modes: int = DEFAULT_NUM_MODES,
    alignment: bool = False,
) -> List[SVDTest]:
    """Construct standard 10-test weekend sweep schedule across [15, 15, 30, 30, 45, 45, 60, 60, 75, 75] mA."""
    plan: List[SVDTest] = []
    for i, amp in enumerate(RMS_LADDER_MA, 1):
        rep = 1 if i % 2 != 0 else 2
        name = f"{i:02d}_svd{num_modes}_amp{int(amp):03d}_rep{rep}"
        desc = f"14-mode SVD push-pull sweep at {amp:.0f} mA RMS (duplicate #{rep})"
        test = SVDTest(
            idx=i,
            name=name,
            amplitude_ma=amp,
            num_modes=num_modes,
            settle_s=settle_s,
            cooldown_s=cooldown_s,
            alignment=alignment,
            description=desc,
        )
        plan.append(test)
    return plan


def format_plan(plan: List[SVDTest], step_overhead_s: float = DEFAULT_STEP_OVERHEAD_S, rest_s: float = DEFAULT_INTER_TEST_REST_S) -> str:
    lines = [f"{'#':>2}  {'name':<28} {'mA':>4} {'min':>6} {'cum h':>6}  command"]
    cum_s = 0.0
    for i, t in enumerate(plan, 1):
        dur_s = t.planned_s(step_overhead_s)
        cum_s += dur_s
        lines.append(f"{i:>2}  {t.name:<28} {t.amplitude_ma:>4.0f} {dur_s / 60.0:>6.1f} {cum_s / 3600.0:>6.2f}  {' '.join(t.child_args())}")
        lines.append(f"    {t.description}")
        if i < len(plan):
            cum_s += rest_s

    total_with_rest_h = cum_s / 3600.0
    lines.append("")
    lines.append(
        f"Total planned runtime: {total_with_rest_h:.2f} h "
        f"(assumes {step_overhead_s:.0f}s per-step overhead, {STARTUP_S:.0f}s startup, and {rest_s / 60.0:.0f}m inter-test resting)"
    )
    return "\n".join(lines)


_batch_log_path: Optional[Path] = None


def log(message: str) -> None:
    line = f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [svd_batch] {message}"
    print(line, flush=True)
    if _batch_log_path is not None:
        try:
            with open(_batch_log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass


def zero_currents(reason: str, config_path: Path) -> None:
    """Command 0 A to all 24 TECs independently of child processes."""
    try:
        import yaml
        from mirror_control.hardware.tec_driver import TecDriver

        csv_path = r"C:\Users\lfast-admin\Documents\LFAST_TEC\PMC_GUI\tables\updating_eigenvalues.csv"
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
                csv_path = cfg.get("control", {}).get("csv_command_path", csv_path)

        TecDriver(csv_path=csv_path, dry_run=False).emergency_stop()
        log(f"Zeroed TEC currents ({reason}).")
    except Exception as e:
        log(f"WARNING: Could not zero TEC currents ({reason}): {e}")


def ping_4sight_soap(timeout_s: float = 5.0, dry_run: bool = False) -> bool:
    """Probe 4Sight WebServices connectivity with end-to-end functional health check."""
    if dry_run:
        return True
    try:
        from mirror_control.interferometer import foursight_manager
        ok, _ = foursight_manager.ping_4sight_functional(timeout_s=timeout_s, dry_run=False)
        return ok
    except Exception:
        return False


def wait_for_4sight_health(
    max_retries: int = 3,
    retry_delay_s: float = 30.0,
    config_path: Optional[Path] = None,
    dry_run: bool = False,
) -> bool:
    """Verify 4Sight WebServices health before launching a test; engages 0 A hold on drop and attempts recovery."""
    if dry_run:
        return True

    from mirror_control.interferometer import foursight_manager

    for attempt in range(1, max_retries + 1):
        if ping_4sight_soap(timeout_s=5.0, dry_run=False):
            return True
        log(f"[Health Check] 4Sight functional health ping failed (attempt {attempt}/{max_retries}).")
        if config_path:
            zero_currents("4Sight SOAP unresponsive - fail-safe hold", config_path)
        if attempt < max_retries:
            log("[Health Check] Attempting automated 4Sight recycle recovery...")
            if foursight_manager.recycle_4sight(dry_run=False):
                if ping_4sight_soap(timeout_s=5.0, dry_run=False):
                    log("[Health Check] 4Sight successfully recovered via recycle.")
                    return True
            log(f"[Health Check] Retrying in {retry_delay_s:.0f}s...")
            time.sleep(retry_delay_s)

    log("[Health Check ERROR] 4Sight WebServices remained unresponsive after maximum retries.")
    return False


def kill_tree(proc: subprocess.Popen) -> None:
    """Terminate process tree cleanly."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        else:
            proc.kill()
    except Exception as e:
        log(f"Error terminating process {proc.pid}: {e}")


def run_child(
    test: SVDTest,
    extra_child_args: List[str],
    log_path: Path,
    timeout_s: float,
) -> Tuple[int, Optional[Path], bool]:
    """Run one SVD test in an isolated child subprocess with real-time log piping."""
    cmd = [sys.executable, "-u", "-m", CHILD_MODULE] + test.child_args() + extra_child_args
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", QT_QPA_PLATFORM="offscreen")

    with open(log_path, "a", encoding="utf-8") as f:
        f.write("COMMAND: " + " ".join(cmd) + "\n\n")

    proc = subprocess.Popen(
        cmd,
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    state: Dict[str, Optional[Path]] = {"run_dir": None}

    def pump():
        with open(log_path, "a", encoding="utf-8") as f:
            for line in proc.stdout:
                f.write(line)
                f.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
                match = RUN_DIR_RE.search(line)
                if match:
                    state["run_dir"] = Path(match.group(1).strip()).parent

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()

    deadline = time.time() + timeout_s
    timed_out = False

    try:
        while proc.poll() is None:
            if time.time() > deadline:
                timed_out = True
                log(f"TIMEOUT after {timeout_s / 60:.1f} min: killing {test.name}")
                kill_tree(proc)
                break
            time.sleep(2.0)
    except BaseException:
        kill_tree(proc)
        raise

    proc.wait()
    reader.join(timeout=15)
    if proc.stdout:
        try:
            proc.stdout.close()
        except Exception:
            pass
    return proc.returncode, state["run_dir"], timed_out


def inspect_run(run_dir: Optional[Path], test: SVDTest) -> Dict[str, Any]:
    """Inspect completed run folder to verify row count and artifacts."""
    info = {"rows": 0, "alignment_active": "False", "has_h5": False, "has_resp": False}
    if run_dir is None or not run_dir.exists():
        return info

    metro = run_dir / "metrology_history.csv"
    if metro.exists():
        try:
            with open(metro, "r", encoding="utf-8") as f:
                info["rows"] = max(sum(1 for _ in f) - 1, 0)
        except Exception:
            pass

    info["has_h5"] = (run_dir / "G_modal.h5").exists()
    info["has_resp"] = (run_dir / "modal_response_matrix.npy").exists()

    manifest = run_dir / "run_manifest.txt"
    if manifest.exists():
        match = re.search(r"^Alignment Active:\s*(\w+)", manifest.read_text(encoding="utf-8", errors="replace"), re.MULTILINE)
        if match:
            info["alignment_active"] = match.group(1)

    return info


def write_index(path: Path, rows: List[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Weekend 10-test SVD push-pull characterization batch supervisor.")
    p.add_argument("--list", action="store_true", help="Print planned test schedule and exit")
    p.add_argument("--smoke", action="store_true", help="Fast smoke test with mock hardware and 0s settling")
    p.add_argument("--dry-run", action="store_true", help="Run with mock hardware drivers and mock wavefront sensor")
    p.add_argument("--start-at", type=int, default=1, help="Test number to start or resume from (1-based, default 1)")
    p.add_argument("--only", type=str, default="", help="Comma-separated test numbers to run, e.g. '1,2,5'")
    p.add_argument("--retries", type=int, default=2, help="Number of automatic retries per failed test (default 2)")
    p.add_argument("--retry-delay-s", type=float, default=30.0, help="Wait before retrying a failed test (default 30s)")
    p.add_argument("--gap-s", type=float, default=15.0, help="Pause between subprocesses (default 15s)")
    p.add_argument("--inter-test-rest-s", type=float, default=DEFAULT_INTER_TEST_REST_S, help="0 A thermal rest pause between test blocks in seconds (default 600s)")
    p.add_argument("--step-overhead-s", type=float, default=DEFAULT_STEP_OVERHEAD_S, help="Estimated per-step acquisition overhead (default 35s)")
    p.add_argument("--settling-time", type=float, default=DEFAULT_SETTLING_S, help="Push/pull settling time in seconds (default 360s)")
    p.add_argument("--cooldown-time", type=float, default=DEFAULT_COOLDOWN_S, help="0 A inter-mode cooldown time in seconds (default 180s)")
    p.add_argument("--num-modes", type=int, default=DEFAULT_NUM_MODES, help="Number of SVD modes per test (default 14)")
    p.add_argument("--enable-alignment", action="store_true", help="Enable Newport SMC100 stage alignment for all tests")
    p.add_argument("--basis", type=str, choices=["svd", "fourier"], default="svd", help="Actuator modal basis (default 'svd')")
    p.add_argument("--model-h5", type=str, default="", help="Nominal interaction matrix H5 path")
    p.add_argument("--auto-analyze", action="store_true", default=True, help="Automatically run linearity analysis on batch completion (default True)")
    p.add_argument("--no-auto-analyze", dest="auto_analyze", action="store_false", help="Disable automatic post-processing")
    p.add_argument("--output-dir", type=str, default="", help="Batch output directory")
    p.add_argument("--config", type=str, default=str(MC_ROOT / "config" / "control_params.yaml"), help="Control configuration YAML")
    return p.parse_args(argv)


def main(argv=None) -> int:
    global _batch_log_path
    args = parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace", line_buffering=True)

    is_dry = args.dry_run or args.smoke
    if args.smoke:
        settle_s = 0.0
        cooldown_s = 0.0
        rest_s = 0.0
        gap_s = 0.0
    else:
        settle_s = args.settling_time
        cooldown_s = args.cooldown_time
        if is_dry and settle_s == 0.0 and args.inter_test_rest_s == DEFAULT_INTER_TEST_REST_S:
            rest_s = 0.0
        else:
            rest_s = args.inter_test_rest_s
        gap_s = 0.0 if (is_dry and settle_s == 0.0 and args.gap_s == 15.0) else args.gap_s

    plan = build_plan(
        settle_s=settle_s,
        cooldown_s=cooldown_s,
        num_modes=args.num_modes,
        alignment=args.enable_alignment,
    )

    extra_child_args: List[str] = []
    if is_dry:
        extra_child_args.append("--dry-run")
    if args.config:
        extra_child_args.extend(["--config", str(args.config)])
    if args.model_h5:
        extra_child_args.extend(["--model-h5", str(args.model_h5)])
    if args.basis:
        extra_child_args.extend(["--basis", str(args.basis)])

    if args.list:
        print("=" * 80)
        print(" SVD WEEKEND LINEARITY BATCH SCHEDULE")
        print("=" * 80)
        print(format_plan(plan, args.step_overhead_s, rest_s))
        return 0

    if args.only:
        wanted = {int(x.strip()) for x in args.only.split(",") if x.strip()}
        selected = [(i, t) for i, t in enumerate(plan, 1) if i in wanted]
    else:
        selected = [(i, t) for i, t in enumerate(plan, 1) if i >= args.start_at]

    if not selected:
        print("No tests selected.")
        return 1

    stamp = datetime.datetime.now()
    if args.output_dir:
        batch_dir = Path(args.output_dir)
    elif is_dry:
        batch_dir = REPO_ROOT / "reports" / f"svd_weekend_batch_smoke_{stamp:%Y%m%d_%H%M%S}"
    else:
        try:
            from mirror_control.interferometer.config import get_mirror_params
            base_dir = Path(get_mirror_params("10")["base_path"])
        except Exception:
            base_dir = REPO_ROOT / "reports"
        batch_dir = base_dir / f"{stamp:%Y%m%d}" / f"batch_{stamp:%H%M%S}"

    batch_dir.mkdir(parents=True, exist_ok=True)
    _batch_log_path = batch_dir / "batch_log.txt"
    (batch_dir / "batch_plan.txt").write_text(format_plan(plan, args.step_overhead_s, rest_s) + "\n", encoding="utf-8")
    index_path = batch_dir / "batch_index.csv"

    log("=" * 80)
    log(" LFAST PRIMARY MIRROR: SVD WEEKEND BATCH SUPERVISOR")
    log("=" * 80)
    log(f"Batch folder: {batch_dir}")
    log(f"Running {len(selected)} of {len(plan)} tests" + (" [DRY-RUN / SMOKE]" if is_dry else ""))

    config_path = Path(args.config)
    if not is_dry:
        zero_currents("batch initialization", config_path)

    index_rows: List[dict] = []
    t_batch_start = time.time()

    try:
        for idx_counter, (idx, test) in enumerate(selected):
            planned_s = test.planned_s(args.step_overhead_s)
            timeout_s = planned_s * 1.5 + 600.0
            attempts = 0

            log(f"\n{'='*75}")
            log(f"=== Test {idx}/{len(plan)}: {test.name} ({test.amplitude_ma:.0f} mA RMS) ===")
            log(f"{'='*75}")

            # 4Sight health ping before launching test
            if not is_dry:
                healthy = wait_for_4sight_health(
                    max_retries=3,
                    retry_delay_s=args.retry_delay_s,
                    config_path=config_path,
                    dry_run=is_dry,
                )
                if not healthy:
                    log(f"ABORTING batch: 4Sight WebServices unavailable prior to {test.name}.")
                    return 2

            while True:
                attempts += 1
                start = datetime.datetime.now()
                log_path = batch_dir / f"{idx:02d}_{test.name}.log"
                child_out = batch_dir / test.name
                child_args_with_out = extra_child_args + (["--output-dir", str(child_out)] if "--output-dir" not in extra_child_args else [])
                code, run_dir, timed_out = run_child(test, child_args_with_out, log_path, timeout_s)
                if run_dir is None and child_out.exists():
                    run_dir = child_out
                end = datetime.datetime.now()
                elapsed_s = (end - start).total_seconds()

                if timed_out:
                    status = "TIMEOUT"
                elif code == ALIGNMENT_UNAVAILABLE_EXIT:
                    status = "ALIGNMENT_UNAVAILABLE"
                elif code != 0:
                    status = f"FAILED({code})"
                else:
                    status = "OK"

                if code != 0 and not is_dry:
                    zero_currents(f"after {test.name} {status}", config_path)

                # Retry transient errors if attempts remain
                if status != "OK" and attempts <= args.retries:
                    log(f"{test.name}: {status}; retrying in {args.retry_delay_s:.0f} s (attempt {attempts + 1})...")
                    time.sleep(args.retry_delay_s)
                    continue

                break

            info = inspect_run(run_dir, test)
            if status == "OK" and not is_dry:
                if test.alignment and info["alignment_active"] != "True":
                    status = "UNALIGNED"
                elif info["rows"] != test.steps:
                    status = f"SHORT({info['rows']}/{test.steps})"

            row = {
                "idx": idx,
                "name": test.name,
                "amplitude_ma": test.amplitude_ma,
                "status": status,
                "exit_code": code,
                "attempts": attempts,
                "start": start.isoformat(timespec="seconds"),
                "end": end.isoformat(timespec="seconds"),
                "duration_min": round(elapsed_s / 60.0, 1),
                "planned_min": round(planned_s / 60.0, 1),
                "steps_expected": test.steps,
                "steps_logged": info["rows"],
                "alignment_expected": test.alignment,
                "alignment_active": info["alignment_active"],
                "run_dir": str(run_dir) if run_dir else "",
                "description": test.description,
            }
            index_rows.append(row)
            write_index(index_path, index_rows)
            log(f"{test.name}: {status} in {elapsed_s / 60.0:.1f} min -> {run_dir}")

            # Inter-test 0 A resting interlock (if another test follows)
            if idx_counter < len(selected) - 1 and rest_s > 0:
                if not is_dry:
                    zero_currents("inter-test thermal rest", config_path)
                log(f"[Thermal Interlock] Resting at 0 A for {rest_s / 60.0:.1f} minutes before next test...")
                time.sleep(rest_s)
            elif gap_s > 0:
                time.sleep(gap_s)

    except KeyboardInterrupt:
        log("Interrupted by user; halting batch safely.")
        return 130
    finally:
        if not is_dry:
            zero_currents("batch complete / exit", config_path)
        total_batch_h = (time.time() - t_batch_start) / 3600.0
        log(f"Batch execution ended after {total_batch_h:.2f} h. Index written to: {index_path}")

    failed = [r for r in index_rows if r["status"] != "OK"]
    if failed:
        log("Tests requiring investigation: " + ", ".join(f"{r['name']} [{r['status']}]" for r in failed))
    elif args.auto_analyze:
        log("\n" + "=" * 80)
        log(" Running automated post-processing linearity analysis...")
        log("=" * 80)
        try:
            from mirror_control.scripts.analyze_svd_linearity import analyze_svd_linearity
            out_analysis = batch_dir / "analysis"
            analyze_svd_linearity(
                batch_dir=batch_dir,
                output_dir=out_analysis,
                num_modes=args.num_modes,
                model_h5_path=Path(args.model_h5) if args.model_h5 else None,
            )
            log(f"Linearity analysis complete. Artifacts saved in: {out_analysis}")
        except Exception as e:
            log(f"WARNING: Automatic linearity analysis failed: {e}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
