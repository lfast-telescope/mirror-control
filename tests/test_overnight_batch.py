"""
mirror_control.tests.test_overnight_batch

Plan structure and failure handling of the overnight batch runner (children are faked; no hardware).
"""

import csv
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from mirror_control.scripts import run_overnight_batch as batch


class TestPlan(unittest.TestCase):
    def setUp(self):
        self.plan = batch.build_plan()

    def test_order_and_cooldowns(self):
        names = [t.name for t in self.plan]
        self.assertEqual(names[:6], ["null_fast", "null_slow_align_off", "null_slow_align_on",
                                     "baseline_g008_a", "relax_null_fast60", "baseline_g008_b"])
        # Every powered run after the first baseline's relaxation null is followed by a 20-step fast null
        for i, t in enumerate(self.plan):
            if t.gain > 0 and t.name != "baseline_g008_a":
                follower = self.plan[i + 1]
                self.assertTrue(follower.name.startswith("cooldown_"), t.name)
                self.assertEqual((follower.steps, follower.settle_s, follower.gain), (20, 0.0, 0.0))
        self.assertEqual(self.plan[names.index("baseline_g008_a") + 1].name, "relax_null_fast60")

    def test_arguments(self):
        for t in self.plan:
            args = t.child_args()
            self.assertIn("--no-early-stop", args)
            self.assertIn("--log-newport", args)
            self.assertEqual(("--enable-alignment" in args), ("--require-alignment" in args))
            self.assertEqual(("--enable-alignment" in args), t.alignment)
            if t.gain == 0:
                self.assertEqual(args[args.index("--gain") + 1], "0")
        by_name = {t.name: t for t in self.plan}
        self.assertFalse(by_name["null_slow_align_off"].alignment)
        self.assertTrue(by_name["null_slow_align_on"].alignment)
        self.assertEqual(by_name["amp040_g008"].amplitude_nm, 40.0)
        self.assertEqual(by_name["amp360_g008"].amplitude_nm, 360.0)
        self.assertEqual(by_name["gain004"].gain, 0.04)
        self.assertEqual(by_name["gain015"].gain, 0.15)

    def test_total_time_is_about_ten_hours(self):
        total_h = sum(t.planned_s(batch.DEFAULT_STEP_OVERHEAD_S) for t in self.plan) / 3600.0
        self.assertTrue(9.5 < total_h < 11.0, total_h)


FAKE_CHILD = textwrap.dedent('''
    import os, sys
    from pathlib import Path

    out = Path(os.environ["FAKE_OUT"])
    counter = out / "calls.txt"
    calls = int(counter.read_text()) + 1 if counter.exists() else 1
    counter.write_text(str(calls))
    mode = os.environ["FAKE_MODE"]
    if mode == "align_once" and calls == 1:
        print("[Setup] WARNING: Newport stage could not be bound; this run will be UNALIGNED.")
        sys.exit(3)
    if mode == "always_fail":
        sys.exit(1)
    run_dir = out / f"run_{calls}"
    run_dir.mkdir()
    (run_dir / "run_manifest.txt").write_text("Alignment Active: True\\n")
    (run_dir / "metrology_history.csv").write_text("step\\n" + "1\\n" * int(os.environ.get("FAKE_ROWS", "3")))
    print(f"[Setup] Run manifest saved to: {run_dir / 'run_manifest.txt'}")
''')


class TestFailureHandling(unittest.TestCase):
    def run_batch(self, mode, only="3", rows="3"):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "fake_goal1_child.py").write_text(FAKE_CHILD)
            env = {"PYTHONPATH": tmp, "FAKE_OUT": tmp, "FAKE_MODE": mode, "FAKE_ROWS": rows}
            with mock.patch.dict(os.environ, env), mock.patch.object(batch, "CHILD_MODULE", "fake_goal1_child"), \
                    mock.patch.object(batch, "zero_currents") as zero:
                code = batch.main(["--smoke", "--only", only, "--gap-s", "0", "--retry-delay-s", "0",
                                   "--output-dir", str(tmp_path / "batch")])
            rows_out = list(csv.DictReader(open(tmp_path / "batch" / "batch_index.csv", encoding="utf-8")))
            calls = int((tmp_path / "calls.txt").read_text())
            return code, rows_out, calls, zero

    def test_alignment_unavailable_is_retried_once(self):
        code, rows, calls, zero = self.run_batch("align_once")
        self.assertEqual(code, 0)
        self.assertEqual((rows[0]["status"], rows[0]["attempts"]), ("OK", "2"))
        self.assertEqual(calls, 2)

    def test_persistent_failure_is_recorded_and_batch_continues(self):
        code, rows, calls, zero = self.run_batch("always_fail", only="3,4")
        self.assertEqual(code, 1)
        self.assertEqual([r["status"] for r in rows], ["FAILED(1)", "FAILED(1)"])
        self.assertEqual(calls, 4)  # one retry each (instant startup failures)


if __name__ == "__main__":
    unittest.main()
