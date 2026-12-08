"""
Unit tests for pupil identification plotting and optical anamorphism verification.
Ensures that when identify_pupil is called, pupil_identification.png is saved
to the measurement folder with all three diagnostic panels:
  1. The current "mod" array
  2. The drawn pupil geometry
  3. The anamorphism-corrected pupil
"""

import os
from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from mirror_control.sensors.interferometer_sensor import (
    InterferometerSensor,
    identify_pupil as identify_pupil_sensor,
)
from mirror_control.interferometer.interferometer_utils import (
    identify_pupil as identify_pupil_utils,
)
from mirror_control.interferometer.pupil_detector import (
    save_pupil_identification_plot,
    generate_synthetic_modulation,
)


def test_save_pupil_identification_plot(tmp_path):
    """Verify that save_pupil_identification_plot creates a 3-panel PNG in output_dir."""
    output_dir = str(tmp_path / "plot_test")
    pupil_geom = {
        "cx": 405.0,
        "cy": 395.0,
        "R0": 220.0,
        "a": 228.0,
        "b": 212.0,
        "phi": np.radians(25.0),
        "phi_deg": 25.0,
        "axis_ratio": 212.0 / 228.0,
        "pv_anamorphism": 16.0,
        "radial_trim_fraction": 0.98,
        "R_mask": 0.98 * 212.0,
        "R_id": 20.0,
        "image_shape": [800, 800],
    }

    synth_mod = generate_synthetic_modulation(pupil_geom, shape=(800, 800))
    save_path = save_pupil_identification_plot(
        mod=synth_mod,
        pupil_geom=pupil_geom,
        output_dir=output_dir,
        clear_outer=30.0 * 25.4e-3 / 2.0,
        clear_inner=3.0 * 25.4e-3 / 2.0,
        mirror_num="10",
    )

    assert os.path.exists(save_path)
    assert os.path.basename(save_path) == "pupil_identification.png"
    assert (Path(output_dir) / "pupil_calibration.png").exists()

    # Verify image dimensions and readability
    with Image.open(save_path) as img:
        width, height = img.size
        assert width > height * 2  # Must be wide 3-panel layout
        assert height > 400


def test_interferometer_sensor_identify_pupil_dry_run(tmp_path):
    """Verify InterferometerSensor.identify_pupil saves PNG and JSON to session_dir in dry-run mode."""
    session_dir = str(tmp_path / "dry_run_session")
    sensor = InterferometerSensor(
        mirror_num="10",
        session_dir=session_dir,
        dry_run=True,
    )

    geom = sensor.identify_pupil()
    assert geom is not None
    assert sensor.pupil_calibrated is True

    # Check that pupil_identification.png and pupil_geometry.json were created in session_dir
    png_path = Path(session_dir) / "pupil_identification.png"
    json_path = Path(session_dir) / "pupil_geometry.json"

    assert png_path.exists(), f"Expected {png_path} to exist"
    assert json_path.exists(), f"Expected {json_path} to exist"
    assert png_path.stat().st_size > 5000

    # Calling again without force_recalibrate returns cached geometry
    geom_cached = sensor.identify_pupil(force_recalibrate=False)
    assert geom_cached == geom


def test_interferometer_sensor_identify_pupil_custom_measurement_folder(tmp_path):
    """Verify passing measurement_folder dynamically to identify_pupil."""
    default_dir = str(tmp_path / "default_dir")
    custom_dir = str(tmp_path / "custom_measurement_folder")

    sensor = InterferometerSensor(
        mirror_num="10",
        session_dir=default_dir,
        dry_run=True,
    )

    geom = sensor.identify_pupil(measurement_folder=custom_dir)
    assert geom is not None

    png_path = Path(custom_dir) / "pupil_identification.png"
    assert png_path.exists()
    assert png_path.stat().st_size > 5000


def test_standalone_identify_pupil_function(tmp_path):
    """Verify module-level identify_pupil in interferometer_sensor."""
    meas_folder = str(tmp_path / "standalone_meas")
    geom = identify_pupil_sensor(
        measurement_folder=meas_folder,
        mirror_num="10",
        dry_run=True,
    )
    assert geom is not None
    png_path = Path(meas_folder) / "pupil_identification.png"
    assert png_path.exists()


def test_interferometer_utils_identify_pupil_callable():
    """Verify identify_pupil in interferometer_utils is callable with expected signature."""
    import inspect
    sig = inspect.signature(identify_pupil_utils)
    assert "measurement_folder" in sig.parameters
    assert "config" in sig.parameters


