"""
mirror_control.tests.test_goal1_cli_and_sensor

- run_goal1_interferometer CLI: modal cutoff is optional and defaults to 0.1
- InterferometerSensor: each measurement saves N onboard-averaged .h5 files, which are averaged together
"""

import csv
import io
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from mirror_control.scripts import run_goal1_interferometer as goal1


class TestGoal1Cli(unittest.TestCase):
    def test_cutoff_defaults_to_none_and_resolves_to_point_one(self):
        args = goal1.parse_args([])
        self.assertIsNone(args.cutoff_ratio)
        self.assertEqual(goal1.DEFAULT_CUTOFF_RATIO, 0.1)
        self.assertEqual(args.acquisitions_per_step, 5)

    def test_cutoff_can_be_set_and_is_validated(self):
        self.assertEqual(goal1.parse_args(["--cutoff-ratio", "0.05"]).cutoff_ratio, 0.05)
        with self.assertRaises(SystemExit):
            goal1.parse_args(["--cutoff-ratio", "1.5"])


class TestRunLogAndNewport(unittest.TestCase):
    def test_parse_stage_position(self):
        from mirror_control.hardware.tec_driver import parse_stage_position

        self.assertAlmostEqual(parse_stage_position("1TP-0.012345"), -0.012345)
        self.assertAlmostEqual(parse_stage_position("2TP12.5"), 12.5)
        self.assertAlmostEqual(parse_stage_position("0.25"), 0.25)
        self.assertTrue(np.isnan(parse_stage_position("garbage")))

    def test_callback_exposes_positions_and_log_records_them(self):
        import sys
        import types
        from mirror_control.hardware import tec_driver

        class FakeStage:
            def __init__(self, port, nchannels=1):
                print(f"Stage fake on {port}")

            def getPosition(self, channel=None):
                return f"{channel}TP{channel * 0.5}"

        fake_mod = types.ModuleType("LFASTfiber.libs.libNewport")
        fake_mod.smc100 = FakeStage
        with mock.patch.dict(sys.modules, {"LFASTfiber.libs.libNewport": fake_mod}):
            cb = tec_driver.create_newport_alignment_callback(com_port="COMX", num_channels=3)
        self.assertIsNotNone(cb)
        self.assertEqual(cb.read_positions(), [0.5, 1.0, 1.5])

        with tempfile.TemporaryDirectory() as tmp:
            log = goal1._NewportLog(cb.read_positions, tmp, 3, t0=0.0)
            log.record("setup")
            log.record("align_before", 2)
            lines = open(log.path, encoding="utf-8").read().strip().splitlines()
        self.assertEqual(lines[0].split(",")[-3:], ["ch1_pos", "ch2_pos", "ch3_pos"])
        self.assertEqual(len(lines), 3)
        self.assertIn("align_before,2,0.500000,1.000000,1.500000", lines[2])

    def test_tee_buffers_until_attached_and_captures_stderr(self):
        import io

        out, err = io.StringIO(), io.StringIO()
        tee_out = goal1._TeeStream(out)
        tee_err = goal1._TeeStream(err, shared=tee_out._shared)
        tee_out.write("before attach\n")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "run_log.txt")
            tee_out.attach(path)
            tee_err.write("warning line\n")
            tee_out.write("after attach\n")
            tee_out.close_log()
            text = open(path, encoding="utf-8").read()
        self.assertEqual(text, "before attach\nwarning line\nafter attach\n")
        self.assertEqual(out.getvalue(), "before attach\nafter attach\n")

    def test_dry_run_writes_run_log_in_run_folder(self):
        import sys
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                argv = ["run_goal1", "--dry-run", "--max-iters", "2", "--settling-time", "0",
                        "--label", "unit-test-label", "--no-early-stop"]
                with mock.patch.object(sys, "argv", argv):
                    goal1.main()
                logs = []
                for root, _, files in os.walk(tmp):
                    logs += [os.path.join(root, f) for f in files if f == "run_log.txt"]
                self.assertEqual(len(logs), 1)
                text = open(logs[0], encoding="utf-8").read()
                self.assertIn("LFAST Primary Mirror Control: Goal 1", text)  # buffered pre-folder output
                self.assertIn("Label: unit-test-label", text)
                self.assertIn("Closed-Loop Sequence Complete", text)
                self.assertIn("[Teardown]", text)
                manifest = open(os.path.join(os.path.dirname(logs[0]), "run_manifest.txt"), encoding="utf-8").read()
                self.assertIn("unit-test-label", manifest)
            finally:
                os.chdir(cwd)
        self.assertNotIsInstance(sys.stdout, goal1._TeeStream)  # streams restored


class TestPhysicalPathWiring(unittest.TestCase):
    """Exercise the non-dry-run branch with fake hardware: Newport binding, logging, and --require-alignment."""

    def _fakes(self, tmp, newport_cb):
        from mirror_control.interfaces.sensor import WavefrontMeasurement

        class FakeSensor:
            mirror_num = "10"
            num_avg = 10

            def __init__(self, **kwargs):
                self.session_dir = os.path.join(tmp, "run_fake")
                os.makedirs(self.session_dir, exist_ok=True)

            def set_target(self, z):
                pass

            def acquire_wavefront(self):
                return WavefrontMeasurement(zernikes=np.zeros(36), sensor_name="fake",
                                            metadata={"zernikes_raw": np.zeros(36)})

        class FakeDriver:
            def __init__(self, **kwargs):
                self.settles = 0

            def set_currents(self, u):
                pass

            def wait_for_settling(self, timeout_s=0, alignment_callback=None, align_interval_s=60.0):
                self.settles += 1
                if alignment_callback is not None:
                    alignment_callback()

            def emergency_stop(self):
                print("[FakeDriver] emergency stop")

        return [
            mock.patch.object(goal1, "InterferometerSensor", FakeSensor),
            mock.patch.object(goal1, "TecDriver", FakeDriver),
            mock.patch.object(goal1, "create_newport_alignment_callback", lambda **kw: newport_cb),
            mock.patch.object(goal1, "restore_4sight_baseline", lambda: None),
        ]

    def _run(self, argv, newport_cb):
        import contextlib
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            with contextlib.ExitStack() as stack:
                for patcher in self._fakes(tmp, newport_cb):
                    stack.enter_context(patcher)
                stack.enter_context(mock.patch.object(sys, "argv", ["run_goal1"] + argv))
                try:
                    goal1.main()
                    exit_code = 0
                except SystemExit as e:
                    exit_code = e.code
            run_dir = os.path.join(tmp, "run_fake")
            files = {f: open(os.path.join(run_dir, f), encoding="utf-8").read()
                     for f in os.listdir(run_dir) if f.endswith((".txt", ".csv"))}
            return exit_code, files

    def test_alignment_logging_and_positions(self):
        calls = []

        def cb():
            calls.append(1)

        cb.read_positions = lambda: [1.0, 2.0, 3.0]
        code, files = self._run(["--max-iters", "2", "--settling-time", "0", "--gain", "0", "--enable-alignment",
                                 "--require-alignment", "--no-early-stop", "--differential-target"], cb)
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 2)  # initial alignment before step 1 + settling wait after step 1
        self.assertIn("Binding Newport SMC100 active alignment callback", files["run_log.txt"])
        self.assertIn("Performing initial Newport alignment pass before baseline acquisition", files["run_log.txt"])
        self.assertIn("[Newport] align_before (step 1)", files["run_log.txt"])
        events = [line.split(",")[2] for line in files["newport_positions.csv"].strip().splitlines()[1:]]
        self.assertEqual(events, ["setup", "align_before", "align_after", "measure", "align_before", "align_after", "measure", "end"])
        self.assertIn("newport_ch3_pos", files["metrology_history.csv"].splitlines()[0])
        self.assertIn("Alignment Active: True", files["run_manifest.txt"])
        reader = list(csv.DictReader(io.StringIO(files["metrology_history.csv"])))
        self.assertEqual([int(r["alignment_calls_since_last_step"]) for r in reader], [1, 1])

    def test_initial_alignment_before_baseline_freezing(self):
        """Verify that the initial Newport alignment callback executes before the step 1 wavefront is acquired."""
        call_sequence = []

        def cb():
            call_sequence.append("alignment")

        cb.read_positions = lambda: [1.0, 2.0, 3.0]

        from mirror_control.interfaces.sensor import WavefrontMeasurement

        class SequencedFakeSensor:
            mirror_num = "10"
            num_avg = 10

            def __init__(self, **kwargs):
                self.session_dir = tempfile.mkdtemp()

            def set_target(self, z):
                pass

            def set_differential_mode(self, enabled=True, base_surface=None):
                pass

            def acquire_wavefront(self):
                call_sequence.append("acquire")
                return WavefrontMeasurement(zernikes=np.zeros(36), sensor_name="fake",
                                            metadata={"zernikes_raw": np.zeros(36)})

        class FakeDriver:
            def __init__(self, **kwargs):
                pass

            def set_currents(self, u):
                pass

            def wait_for_settling(self, timeout_s=0, alignment_callback=None, align_interval_s=60.0):
                if alignment_callback is not None:
                    alignment_callback()

            def emergency_stop(self):
                pass

        import contextlib
        import sys

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(goal1, "InterferometerSensor", SequencedFakeSensor))
            stack.enter_context(mock.patch.object(goal1, "TecDriver", FakeDriver))
            stack.enter_context(mock.patch.object(goal1, "create_newport_alignment_callback", lambda **kw: cb))
            stack.enter_context(mock.patch.object(goal1, "restore_4sight_baseline", lambda: None))
            stack.enter_context(mock.patch.object(sys, "argv", ["run_goal1", "--max-iters", "1", "--enable-alignment",
                                                                 "--differential-target", "--gain", "0"]))
            goal1.main()

        # Step 1 must execute alignment BEFORE acquire:
        self.assertEqual(call_sequence, ["alignment", "acquire"])

    def test_initial_alignment_failure_logs_warning_and_continues(self):
        """Verify that if initial alignment fails with an exception, a warning is logged and baseline acquisition proceeds."""
        calls = []

        def failing_cb():
            calls.append("failed")
            raise RuntimeError("Stage communication fault")

        failing_cb.read_positions = lambda: [1.0, 2.0, 3.0]
        code, files = self._run(
            ["--max-iters", "1", "--settling-time", "0", "--gain", "0", "--enable-alignment",
             "--differential-target"],
            failing_cb,
        )
        self.assertEqual(code, 0)
        self.assertEqual(calls, ["failed"])
        self.assertIn("[Alignment Warning] Initial Newport alignment pass failed: Stage communication fault", files["run_log.txt"])
        self.assertIn("Locked unpowered baseline", files["run_log.txt"])

    def test_read_only_logging_does_not_align(self):
        calls = []

        def cb():
            calls.append(1)

        cb.read_positions = lambda: [0.1, 0.2, 0.3]
        code, files = self._run(["--max-iters", "2", "--settling-time", "0", "--gain", "0", "--log-newport",
                                 "--no-early-stop"], cb)
        self.assertEqual(code, 0)
        self.assertEqual(calls, [])
        self.assertIn("read-only position logging", files["run_log.txt"])
        events = [line.split(",")[2] for line in files["newport_positions.csv"].strip().splitlines()[1:]]
        self.assertEqual(events, ["setup", "measure", "measure", "end"])
        self.assertIn("Alignment Active: False", files["run_manifest.txt"])

    def test_require_alignment_aborts_with_exit_code_3(self):
        code, files = self._run(["--max-iters", "2", "--enable-alignment", "--require-alignment"], None)
        self.assertEqual(code, 3)
        self.assertIn("could not be bound", files["run_log.txt"])
        self.assertIn("--require-alignment set: aborting run.", files["run_log.txt"])
        self.assertIn("emergency stop", files["run_log.txt"])  # teardown still ran

    def test_unaligned_run_continues_without_require_flag(self):
        code, files = self._run(["--max-iters", "1", "--enable-alignment", "--gain", "0"], None)
        self.assertEqual(code, 0)
        self.assertIn("this run will be UNALIGNED", files["run_log.txt"])
        self.assertIn("Alignment Active: False", files["run_manifest.txt"])


class TestSensorAcquisitions(unittest.TestCase):
    def test_five_acquisitions_are_saved_and_averaged(self):
        from mirror_control.sensors import interferometer_sensor as sens

        with tempfile.TemporaryDirectory() as tmp:
            sensor = sens.InterferometerSensor(mirror_num="10", session_dir=tmp)
            sensor.pupil_calibrated = True
            sensor.pupil_geometry = {}
            self.assertEqual(sensor.num_acquisitions, 5)

            saved = []

            def fake_take(path, num_avg, onboard_averaging, savefile):
                saved.append(savefile)
                open(os.path.join(path, f"{savefile}.h5"), "w").close()

            # Z5 (Noll) amplitude, um, differs per acquisition: 0.1 .. 0.5
            amps = {f"meas_1_{j}.h5": 0.1 * j for j in range(1, 6)}
            z5_ansi = sensor.Z[1][:, :, 3]

            def fake_measure(file, pupil_geom):
                return (os.path.basename(file),)

            def fake_format(data, *args, **kwargs):
                return None, amps[data] * z5_ansi

            with mock.patch.object(sens, "take_interferometer_measurements", fake_take), \
                 mock.patch.object(sens, "measure_h5_circle", fake_measure), \
                 mock.patch.object(sens, "format_data_from_avg_circle", fake_format):
                meas = sensor.acquire_wavefront()

            self.assertEqual(saved, [f"meas_1_{j}" for j in range(1, 6)])
            self.assertEqual(meas.metadata["n_acquisitions"], 5)
            # Average of the five acquisitions: mean amplitude 0.3 um, scatter std ~0.158 um
            z5 = meas.metadata["zernikes_raw"][4]
            self.assertAlmostEqual(abs(z5), 0.3e-6, delta=0.02e-6)
            self.assertAlmostEqual(meas.metadata["zernikes_std"][4], np.std([0.1, 0.2, 0.3, 0.4, 0.5], ddof=1) * 1e-6, delta=0.01e-6)
            self.assertEqual(meas.zernikes[0:4].tolist(), [0.0] * 4)


if __name__ == "__main__":
    unittest.main()
