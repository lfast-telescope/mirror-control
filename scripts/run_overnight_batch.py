"""
mirror_control.scripts.run_overnight_batch

Unattended batch of characterization runs for run_goal1_interferometer, executed sequentially:

  Must run
    #2  Fast back-to-back null (noise whiteness, within-step vs step-to-step scatter)
    #1  Slow null, Newport alignment OFF then ON (source of the coma drift / coma step)
    #4  Baseline closed loop (g=0.08, cutoff 0.1, alignment on), twice, with
    #3  a fast null right after the first one (thermal relaxation after release)
  Should run
    #5  Z5 amplitude ladder (40 nm and 360 nm) to test plant-gain linearity
    #6  Gain sweep (g=0.04 and g=0.15)
        each followed by a short fast null as a cool-down

Null runs use --gain 0 with the usual 120 nm Z5 target: currents stay at 0 A, and the residual stays
well above the 15 nm acceptance threshold, so nothing stops early. Every run also passes
--no-early-stop so step counts are predictable.

Each run writes its own run folder (run_log.txt, newport_positions.csv, metrology_history.csv, ...).
This script adds a batch folder with a plan, an index CSV mapping test -> run folder, and the full
console output of every child process. Currents are forced to 0 A before the batch, after any failed
or timed-out run, and at the end.

Usage:
    python -m mirror_control.scripts.run_overnight_batch --list
    python -m mirror_control.scripts.run_overnight_batch --smoke      # mock hardware, 3 steps per test
    python -m mirror_control.scripts.run_overnight_batch              # the real thing
    python -m mirror_control.scripts.run_overnight_batch --start-at 6 # resume from test 6
    python -m mirror_control.scripts.run_overnight_batch --only 4,5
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
from typing import List, Optional

MC_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = MC_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CHILD_MODULE = "mirror_control.scripts.run_goal1_interferometer"
ALIGNMENT_UNAVAILABLE_EXIT = 3     # run_goal1_interferometer exit code for --require-alignment failure
STARTUP_S = 30.0                   # pupil identification, model setup, teardown
DEFAULT_STEP_OVERHEAD_S = 35.0     # estimated 5-acquisition measurement + processing per step
FAST_NULL_STEPS = 60
COOLDOWN_STEPS = 20
RUN_DIR_RE = re.compile(r"Run manifest saved to:\s*(.+?)\s*$")


@dataclass
class Test:
    name: str
    description: str
    steps: int
    settle_s: float
    alignment: bool
    gain: float
    amplitude_nm: float = 120.0
    z_index: int = 5
    extra_args: List[str] = field(default_factory=list)

    def child_args(self) -> List[str]:
        args = [
            "--target-mode", "pure",
            "--z-index", str(self.z_index),
            "--amplitude", f"{self.amplitude_nm:g}",
            "--gain", f"{self.gain:g}",
            "--settling-time", f"{self.settle_s:g}",
            "--max-iters", str(self.steps),
            "--cutoff-ratio", "0.1",
            "--differential-target",
            "--no-early-stop",
            "--log-newport",
            "--label", self.name,
        ]
        if self.alignment:
            args += ["--enable-alignment", "--require-alignment"]
        return args + self.extra_args

    def planned_s(self, step_overhead_s: float) -> float:
        return STARTUP_S + self.steps * step_overhead_s + max(self.steps - 1, 0) * self.settle_s


def build_plan(cooldown_steps: int = COOLDOWN_STEPS) -> List[Test]:
    def null(name, desc, steps, settle, align=False):
        return Test(name, desc, steps, settle, align, gain=0.0)

    def closed(name, desc, gain, amplitude=120.0):
        return Test(name, desc, steps=8, settle_s=360.0, alignment=True, gain=gain, amplitude_nm=amplitude)

    def cooldown():
        return null("cooldown", "Fast null cool-down after a powered run", cooldown_steps, 0.0)

    plan = [
        null("null_fast", "#2 fast back-to-back null (noise whiteness)", FAST_NULL_STEPS, 0.0),
        null("null_slow_align_off", "#1a slow null, alignment OFF (drift source)", 28, 180.0),
        null("null_slow_align_on", "#1b slow null, alignment ON (alignment-induced coma?)", 28, 180.0, align=True),
        closed("baseline_g008_a", "#4a baseline closed loop g=0.08", 0.08),
        null("relax_null_fast60", "#3 thermal relaxation after release", FAST_NULL_STEPS, 0.0),
        closed("baseline_g008_b", "#4b baseline closed loop g=0.08 (repeat)", 0.08),
        cooldown(),
    ]
    for test in (
        closed("amp040_g008", "#5a amplitude ladder, Z5 = 40 nm", 0.08, amplitude=40.0),
        closed("amp360_g008", "#5b amplitude ladder, Z5 = 360 nm", 0.08, amplitude=360.0),
        closed("gain004", "#6a gain sweep g=0.04", 0.04),
        closed("gain015", "#6b gain sweep g=0.15", 0.15),
    ):
        plan += [test, cooldown()]

    count = 0
    for t in plan:
        if t.name == "cooldown":
            count += 1
            t.name = f"cooldown_{count:02d}"
    return plan


def format_plan(plan: List[Test], step_overhead_s: float) -> str:
    lines = [f"{'#':>2}  {'name':<22} {'min':>6} {'cum h':>6}  command"]
    cum = 0.0
    for i, t in enumerate(plan, 1):
        minutes = t.planned_s(step_overhead_s) / 60.0
        cum += minutes
        lines.append(f"{i:>2}  {t.name:<22} {minutes:>6.1f} {cum / 60.0:>6.2f}  {' '.join(t.child_args())}")
        lines.append(f"    {t.description}")
    lines.append(f"Total planned: {cum / 60.0:.1f} h (assumes {step_overhead_s:.0f} s per step overhead + {STARTUP_S:.0f} s startup per run)")
    return "\n".join(lines)


def zero_currents(reason: str, config_path: Path) -> None:
    """Command 0 A on all TECs, independently of any child process."""
    try:
        import yaml
        from mirror_control.hardware.tec_driver import TecDriver

        with open(config_path, "r") as f:
            csv_path = yaml.safe_load(f)["control"].get("csv_command_path")
        TecDriver(csv_path=csv_path, dry_run=False).emergency_stop()
        log(f"Zeroed TEC currents ({reason}).")
    except Exception as e:
        log(f"WARNING: could not zero TEC currents ({reason}): {e}")


_batch_log_path: Optional[Path] = None


def log(message: str) -> None:
    line = f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [batch] {message}"
    print(line, flush=True)
    if _batch_log_path is not None:
        with open(_batch_log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def kill_tree(proc: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        proc.kill()


def run_child(test: Test, extra_child_args: List[str], log_path: Path, timeout_s: float):
    """Run one test; returns (exit_code, run_dir or None, timed_out)."""
    cmd = [sys.executable, "-u", "-m", CHILD_MODULE] + test.child_args() + extra_child_args
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", QT_QPA_PLATFORM="offscreen")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("COMMAND: " + " ".join(cmd) + "\n")
    proc = subprocess.Popen(
        cmd, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    state = {"run_dir": None}

    def pump():
        with open(log_path, "a", encoding="utf-8") as f:
            for line in proc.stdout:
                f.write(line)
                f.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
                match = RUN_DIR_RE.search(line)
                if match:
                    state["run_dir"] = Path(match.group(1)).parent

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    deadline = time.time() + timeout_s
    timed_out = False
    try:
        while proc.poll() is None:
            if time.time() > deadline:
                timed_out = True
                log(f"TIMEOUT after {timeout_s / 60:.0f} min: killing {test.name}")
                kill_tree(proc)
                break
            time.sleep(2.0)
    except BaseException:
        kill_tree(proc)
        raise
    proc.wait()
    reader.join(timeout=15)
    return proc.returncode, state["run_dir"], timed_out


def inspect_run(run_dir: Optional[Path], test: Test) -> dict:
    """Quick sanity checks on a finished run folder."""
    info = {"rows": "", "alignment_active": "", "newport_rows": ""}
    if run_dir is None or not run_dir.exists():
        return info
    metro = run_dir / "metrology_history.csv"
    if metro.exists():
        info["rows"] = max(sum(1 for _ in open(metro, encoding="utf-8")) - 1, 0)
    newport = run_dir / "newport_positions.csv"
    if newport.exists():
        info["newport_rows"] = max(sum(1 for _ in open(newport, encoding="utf-8")) - 1, 0)
    manifest = run_dir / "run_manifest.txt"
    if manifest.exists():
        match = re.search(r"^Alignment Active:\s*(\w+)", manifest.read_text(encoding="utf-8", errors="replace"), re.MULTILINE)
        if match:
            info["alignment_active"] = match.group(1)
    return info


INDEX_FIELDS = ["idx", "name", "status", "exit_code", "attempts", "start", "end", "duration_min",
                "planned_min", "steps_expected", "steps_logged", "alignment_expected", "alignment_active",
                "newport_rows", "run_dir", "description"]


def write_index(path: Path, rows: List[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Overnight characterization batch for the M10 closed loop.")
    p.add_argument("--list", action="store_true", help="Print the plan and exit")
    p.add_argument("--smoke", action="store_true",
                   help="Smoke test: children run with --dry-run (mock hardware), settling 0, at most 3 steps; no TEC writes")
    p.add_argument("--start-at", type=int, default=1, help="First test number to run (1-based)")
    p.add_argument("--only", type=str, default="", help="Comma-separated test numbers to run, e.g. 4,5")
    p.add_argument("--retries", type=int, default=1,
                   help="Retries for startup failures and unavailable alignment (default 1)")
    p.add_argument("--gap-s", type=float, default=15.0, help="Pause between tests (lets COM/serial ports release)")
    p.add_argument("--retry-delay-s", type=float, default=30.0, help="Wait before retrying a failed start")
    p.add_argument("--step-overhead-s", type=float, default=DEFAULT_STEP_OVERHEAD_S,
                   help="Estimated per-step measurement time used for planning and timeouts")
    p.add_argument("--cooldown-steps", type=int, default=COOLDOWN_STEPS, help="Steps in each cool-down fast null")
    p.add_argument("--output-dir", type=str, default="", help="Batch folder (default: <mirror base path>/<date>/batch_<time>)")
    p.add_argument("--config", type=str, default=str(MC_ROOT / "config" / "control_params.yaml"))
    return p.parse_args(argv)


def main(argv=None) -> int:
    global _batch_log_path
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace", line_buffering=True)

    plan = build_plan(args.cooldown_steps)
    extra_child_args: List[str] = []
    if args.smoke:
        for t in plan:
            t.steps = min(t.steps, 3)
            t.settle_s = 0.0
        extra_child_args = ["--dry-run"]

    if args.list:
        print(format_plan(plan, args.step_overhead_s))
        return 0

    selected = [(i, t) for i, t in enumerate(plan, 1) if i >= args.start_at]
    if args.only:
        wanted = {int(x) for x in args.only.split(",") if x.strip()}
        selected = [(i, t) for i, t in selected if i in wanted]
    if not selected:
        print("No tests selected.")
        return 1

    stamp = datetime.datetime.now()
    if args.output_dir:
        batch_dir = Path(args.output_dir)
    elif args.smoke:
        batch_dir = REPO_ROOT / "reports" / f"overnight_batch_smoke_{stamp:%Y%m%d_%H%M%S}"
    else:
        from mirror_control.interferometer.config import get_mirror_params
        batch_dir = Path(get_mirror_params("10")["base_path"]) / f"{stamp:%Y%m%d}" / f"batch_{stamp:%H%M%S}"
    batch_dir.mkdir(parents=True, exist_ok=True)
    _batch_log_path = batch_dir / "batch_log.txt"
    (batch_dir / "batch_plan.txt").write_text(format_plan(plan, args.step_overhead_s) + "\n", encoding="utf-8")
    index_path = batch_dir / "batch_index.csv"
    log(f"Batch folder: {batch_dir}")
    log(f"Running {len(selected)} of {len(plan)} tests" + (" (SMOKE: mock hardware)" if args.smoke else ""))

    config_path = Path(args.config)
    if not args.smoke:
        zero_currents("batch start", config_path)

    index_rows: List[dict] = []
    t_batch = time.time()
    try:
        for idx, test in selected:
            planned_s = test.planned_s(args.step_overhead_s)
            timeout_s = planned_s * 1.5 + 600.0
            attempts = 0
            log(f"=== Test {idx}/{len(plan)}: {test.name} - {test.description} (planned {planned_s / 60:.1f} min) ===")
            while True:
                attempts += 1
                start = datetime.datetime.now()
                log_path = batch_dir / f"{idx:02d}_{test.name}.log"
                code, run_dir, timed_out = run_child(test, extra_child_args, log_path, timeout_s)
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
                if code != 0 and not args.smoke:
                    zero_currents(f"after {test.name} {status}", config_path)
                startup_failure = code not in (0, None) and not timed_out and elapsed_s < 180.0
                if status != "OK" and attempts <= args.retries and (status == "ALIGNMENT_UNAVAILABLE" or startup_failure):
                    log(f"{test.name}: {status}; retrying in {args.retry_delay_s:.0f} s (attempt {attempts + 1})")
                    time.sleep(args.retry_delay_s)
                    continue
                break

            info = inspect_run(run_dir, test)
            if status == "OK" and not args.smoke:
                if test.alignment and info["alignment_active"] != "True":
                    status = "UNALIGNED"
                elif info["rows"] != test.steps:
                    status = f"SHORT({info['rows']}/{test.steps})"
            index_rows.append({
                "idx": idx, "name": test.name, "status": status, "exit_code": code, "attempts": attempts,
                "start": start.isoformat(timespec="seconds"), "end": end.isoformat(timespec="seconds"),
                "duration_min": round(elapsed_s / 60.0, 1), "planned_min": round(planned_s / 60.0, 1),
                "steps_expected": test.steps, "steps_logged": info["rows"],
                "alignment_expected": test.alignment, "alignment_active": info["alignment_active"],
                "newport_rows": info["newport_rows"], "run_dir": str(run_dir) if run_dir else "",
                "description": test.description,
            })
            write_index(index_path, index_rows)
            log(f"{test.name}: {status} in {elapsed_s / 60:.1f} min -> {run_dir}")
            time.sleep(args.gap_s)
    except KeyboardInterrupt:
        log("Interrupted by user; stopping batch.")
        return 130
    finally:
        if not args.smoke:
            zero_currents("batch end", config_path)
        log(f"Batch finished after {(time.time() - t_batch) / 3600:.2f} h. Index: {index_path}")

    failed = [r for r in index_rows if r["status"] != "OK"]
    if failed:
        log("Tests needing attention: " + ", ".join(f"{r['name']} [{r['status']}]" for r in failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
