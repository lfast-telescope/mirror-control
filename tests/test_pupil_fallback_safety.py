"""
Unit tests for pupil identification error handling and fallback safety.
"""

import unittest
from unittest.mock import patch, MagicMock
import numpy as np

from mirror_control.interferometer.surface_processing import measure_h5_circle
from mirror_control.sensors.interferometer_sensor import InterferometerSensor


class TestPupilFallbackSafety(unittest.TestCase):
    def test_measure_h5_circle_empty_circle_holder_safety(self):
        """Verify that when HoughCircles finds no circles, measure_h5_circle falls back cleanly without IndexError."""
        # Create a mock H5 file containing flat/noisy data
        import tempfile, h5py
        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp:
            tmp_name = tmp.name

        try:
            with h5py.File(tmp_name, "w") as f:
                grp = f.create_group("measurement0").create_group("genraw")
                # Array with no circular features (all zeros except small noise)
                data = np.zeros((1224, 1255), dtype=np.float32)
                data[500:600, 500:600] = 1.0  # tiny patch
                grp.create_dataset("data", data=data)

            # Calling measure_h5_circle should not raise IndexError
            data_out, circle_coord, ID = measure_h5_circle(tmp_name)
            self.assertEqual(len(circle_coord), 3)
            self.assertIsInstance(circle_coord[0], float)
            self.assertIsInstance(circle_coord[1], float)
            self.assertIsInstance(circle_coord[2], float)
        finally:
            import os
            if os.path.exists(tmp_name):
                os.remove(tmp_name)

    @patch("mirror_control.sensors.interferometer_sensor.calibrate_and_apply_pupil")
    def test_identify_pupil_handles_none_from_calibrate(self, mock_calibrate):
        """When calibrate_and_apply_pupil returns None, identify_pupil must not crash with TypeError."""
        mock_calibrate.return_value = None

        sensor = InterferometerSensor(
            mirror_num="10",
            num_avg=2,
            dry_run=False,
            session_dir="C:/Users/lfast-admin/Documents/mirrors/M10/test_session",
        )

        # Mock the fallback take_interferometer_measurements so hardware isn't called
        with patch("mirror_control.sensors.interferometer_sensor.take_interferometer_measurements") as mock_take:
            with patch("os.listdir", return_value=[]):
                # Even if fallback has no files, it should handle the exception without TypeError
                try:
                    sensor.identify_pupil(force_recalibrate=True)
                except Exception as e:
                    self.assertNotIsInstance(e, TypeError, "Must not crash with TypeError on NoneType geom assignment.")

    @patch("mirror_control.interferometer.pupil_detector.upload_4sight_mask")
    def test_restore_4sight_baseline_selects_mask_and_calls_upload(self, mock_upload):
        from mirror_control.interferometer.pupil_detector import restore_4sight_baseline
        import tempfile, os

        mock_upload.return_value = True

        with tempfile.NamedTemporaryFile(suffix=".mask", delete=False) as tmp:
            tmp.write(b"[Mask]\nShape0=circle|10,10,50,50|Mask Outside|1|0,0,100,100\n")
            tmp_path = tmp.name

        try:
            res = restore_4sight_baseline(mask_path=tmp_path, trim_pixels=6)
            self.assertTrue(res)
            mock_upload.assert_called_once_with(
                mask_path=tmp_path,
                trim_pixels=6,
                web_service_url="http://localhost/WebService4D/WebService4D.asmx",
                timeout=30,
            )
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    @patch("mirror_control.sensors.interferometer_sensor.restore_4sight_baseline")
    def test_sensor_restore_baseline(self, mock_restore):
        mock_restore.return_value = True
        sensor = InterferometerSensor(mirror_num="10", dry_run=False)
        self.assertTrue(sensor.restore_baseline())
        mock_restore.assert_called_once()


if __name__ == "__main__":
    unittest.main()

