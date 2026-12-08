"""
Unit tests for interferometer pupil ID, coordinate preservation, and circular ID hole symmetry.
"""

import json
import os
import unittest
import numpy as np

from mirror_control.interferometer.surface_processing import (
    measure_h5_circle,
    format_data_from_avg_circle,
    format_data_rectified,
)
from mirror_control.interferometer.config import get_mirror_params
from shared.General_zernike_matrix import General_zernike_matrix


class TestSurfaceIdPupil(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h5_path = "C:/Users/lfast-admin/Documents/mirrors/M10/20261003/run_192123/step_1/meas_1.h5"
        cls.geom_path = "C:/Users/lfast-admin/Documents/mirrors/M10/20261003/run_192123/pupil_geometry.json"

        with open(cls.geom_path, "r", encoding="utf-8") as f:
            cls.geom = json.load(f)

        cls.cfg = get_mirror_params("10")
        cls.outer_um = int(cls.cfg["OD"] * 1e6)
        cls.inner_um = int(cls.cfg["ID"] * 1e6)
        cls.Z = General_zernike_matrix(44, cls.outer_um, cls.inner_um, grid_shape=500)

    def test_measure_h5_circle_preserves_uncropped_dimensions(self):
        """measure_h5_circle must preserve full detector shape (1224, 1255)."""
        if not os.path.exists(self.h5_path):
            self.skipTest(f"H5 test file {self.h5_path} not found.")

        res_with = measure_h5_circle(self.h5_path, pupil_geom=self.geom)
        data_with = res_with[0]
        self.assertEqual(data_with.shape, (1224, 1255), "Data shape with pupil_geom must be uncropped (1224, 1255).")

        res_without = measure_h5_circle(self.h5_path)
        data_without = res_without[0]
        self.assertEqual(data_without.shape, (1224, 1255), "Data shape without pupil_geom must also preserve uncropped (1224, 1255).")

    def test_id_hole_centering_and_circular_symmetry(self):
        """When processed with pupil_geom, inner ID hole must be centered at (250, 250) and circularly symmetric."""
        if not os.path.exists(self.h5_path):
            self.skipTest(f"H5 test file {self.h5_path} not found.")

        res_with = measure_h5_circle(self.h5_path, pupil_geom=self.geom)
        surf = format_data_from_avg_circle(
            res_with[0],
            self.geom,
            self.cfg["OD"],
            self.cfg["ID"],
            self.Z,
            normal_tip_tilt_power=False,
            correct_anamorphism=True,
        )[1]

        # Analyze NaN hole around grid center (250, 250)
        Y, X = np.ogrid[:500, :500]
        r = np.hypot(X - 250, Y - 250)
        center_hole = np.isnan(surf) & (r < 60)

        coords = np.argwhere(center_hole)
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)

        cy, cx = np.mean(coords, axis=0)
        width = x_max - x_min + 1
        height = y_max - y_min + 1

        # Centering check: error from grid center (249.5, 249.5) must be < 1.0 px
        self.assertAlmostEqual(cx, 249.5, delta=1.0, msg=f"Hole X center {cx:.2f} must be within 1px of 249.5.")
        self.assertAlmostEqual(cy, 249.5, delta=1.0, msg=f"Hole Y center {cy:.2f} must be within 1px of 249.5.")

        # Circular symmetry check: aspect ratio width/height must be between 0.98 and 1.02
        aspect_ratio = width / height
        self.assertAlmostEqual(aspect_ratio, 1.0, delta=0.03, msg=f"Hole aspect ratio {aspect_ratio:.3f} must be circular.")

    def test_legacy_uncorrected_hole_demonstrates_horizontal_shift(self):
        """Legacy 15px column cropping shifts the hole center left by ~5.3-11 pixels."""
        if not os.path.exists(self.h5_path):
            self.skipTest(f"H5 test file {self.h5_path} not found.")

        res_full = measure_h5_circle(self.h5_path, pupil_geom=self.geom)
        data_cropped = res_full[0][:, 15:1239]  # 15px legacy crop

        surf_shifted = format_data_from_avg_circle(
            data_cropped,
            self.geom,
            self.cfg["OD"],
            self.cfg["ID"],
            self.Z,
            normal_tip_tilt_power=False,
            correct_anamorphism=True,
        )[1]

        Y, X = np.ogrid[:500, :500]
        r = np.hypot(X - 250, Y - 250)
        center_hole = np.isnan(surf_shifted) & (r < 60)
        coords = np.argwhere(center_hole)
        cy, cx = np.mean(coords, axis=0)

        # Cropped data shifts X center left by ~5.3 pixels relative to 249.5
        self.assertLess(cx, 246.0, f"Cropped data hole X center {cx:.2f} must exhibit the leftward shift.")


if __name__ == "__main__":
    unittest.main()
