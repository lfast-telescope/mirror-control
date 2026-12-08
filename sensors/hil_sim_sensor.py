"""
mirror_control.sensors.hil_sim_sensor

Hardware-in-the-Loop (HIL) Simulated Wavefront Sensor:
Takes physical mirror OPD map (from interferometer), combines with simulated HCIPy
atmosphere and 4-vane spider aperture, propagates through Fraunhofer propagator
to intra/extra-focal planes (+/-1.2 mm defocus), and feeds PSFs to RODCNN.
"""

import math
from typing import Optional, Tuple
import numpy as np

from ..interfaces.sensor import BaseWavefrontSensor, WavefrontMeasurement
from .interferometer_sensor import InterferometerSensor
from .neural_cwfs_sensor import NeuralCwfsSensor

try:
    from hcipy import (
        Field,
        FraunhoferPropagator,
        Wavefront,
        make_focal_grid,
        make_obstructed_circular_aperture,
        make_pupil_grid,
        make_zernike_basis,
        InfiniteAtmosphericLayer,
    )
except ImportError:
    pass


class HilSimSensor(BaseWavefrontSensor):
    """
    HIL Optical Simulator wrapping physical interferometer OPD into synthetic PSFs.
    """

    def __init__(
        self,
        interferometer_sensor: InterferometerSensor,
        neural_sensor: NeuralCwfsSensor,
        primary_diameter_m: float = 0.760,
        central_obscuration_m: float = 0.0762,
        focal_ratio: float = 3.5,
        wavelength_ref_m: float = 650.0e-9,
        delta_z_m: float = 0.0012,
        grid_dim_pupil: int = 256,
        grid_dim_detector: int = 256,
        r0_m: float = 0.12,
        spider_width_m: float = 0.015,
        spider_angles_deg: Tuple[float, ...] = (45.0, 135.0, 225.0, 315.0),
    ):
        self.interferometer_sensor = interferometer_sensor
        self.neural_sensor = neural_sensor
        self.OD = float(primary_diameter_m)
        self.ID = float(central_obscuration_m)
        self.focal_ratio = float(focal_ratio)
        self.focal_length = self.OD * self.focal_ratio
        self.wavelength = float(wavelength_ref_m)
        self.delta_z = float(delta_z_m)
        self.r0 = float(r0_m)
        self.grid_dim_pupil = int(grid_dim_pupil)
        self.grid_dim_detector = int(grid_dim_detector)
        self.spider_width = float(spider_width_m)
        self.spider_angles = spider_angles_deg

        # Build HCIPy grids and propagator
        self.pupil_grid = make_pupil_grid(self.grid_dim_pupil, self.OD)
        self.focal_grid = make_focal_grid(
            q=2,
            num_airy=self.grid_dim_detector // 4,
            spatial_resolution=self.wavelength / self.OD,
        )
        self.propagator = FraunhoferPropagator(self.pupil_grid, self.focal_grid, focal_length=self.focal_length)

        # Build obstructed circular aperture with 4 spider vanes
        circ = make_obstructed_circular_aperture(self.OD, self.ID / self.OD)(self.pupil_grid)
        mask = np.ones(self.pupil_grid.size, dtype=np.float64)
        for angle in self.spider_angles:
            th = np.deg2rad(angle)
            dist = np.abs(self.pupil_grid.x * np.sin(th) - self.pupil_grid.y * np.cos(th))
            mask[dist < (self.spider_width / 2.0)] = 0.0
        self.aperture = circ * mask

        # Defocus mode (Z4) on pupil grid: c4 = delta_z / (16 * f#^2 * sqrt(3))
        basis_3 = make_zernike_basis(3, self.OD, self.pupil_grid, starting_mode=2)
        self.defocus_mode = np.array(basis_3[2])
        self.c4_factor = 1.0 / (16.0 * (self.focal_ratio ** 2) * math.sqrt(3.0))

        # Optional atmospheric phase screen
        try:
            self.atm_layer = InfiniteAtmosphericLayer(self.pupil_grid, Cn_squared=1.0, L0=25.0, velocity=[10.0, 5.0])
        except Exception:
            self.atm_layer = None

    def acquire_wavefront(self) -> WavefrontMeasurement:
        """
        Query physical mirror OPD from interferometer, propagate to +/-dz,
        and reconstruct Zernikes via RODCNN.
        """
        # 1. Query physical mirror OPD
        interf_meas = self.interferometer_sensor.acquire_wavefront()
        opd_raw = interf_meas.opd_map

        # Resample OPD to pupil_grid if needed
        if opd_raw is not None:
            from scipy.ndimage import zoom
            zoom_factor = self.grid_dim_pupil / opd_raw.shape[0]
            opd_clean = np.nan_to_num(opd_raw, nan=0.0)
            opd_pupil = zoom(opd_clean, zoom_factor, order=1).flatten()
        else:
            opd_pupil = np.zeros(self.pupil_grid.size)

        # 2. Defocus amplitudes (+/- delta_z)
        c4_val = self.delta_z * self.c4_factor
        opd_plus_dz = opd_pupil + c4_val * self.defocus_mode
        opd_minus_dz = opd_pupil - c4_val * self.defocus_mode

        # 3. Propagate to focal plane
        k = 2 * np.pi / self.wavelength
        wf_plus = Wavefront(Field(self.aperture * np.exp(1j * k * opd_plus_dz), self.pupil_grid), self.wavelength)
        wf_minus = Wavefront(Field(self.aperture * np.exp(1j * k * opd_minus_dz), self.pupil_grid), self.wavelength)

        img_plus = self.propagator(wf_plus).intensity.shaped
        img_minus = self.propagator(wf_minus).intensity.shaped

        # Resize to 256x256 detector grid if needed
        if img_plus.shape != (256, 256):
            from scipy.ndimage import zoom
            z_foc = 256 / img_plus.shape[0]
            I1 = zoom(img_plus, z_foc, order=1)
            I2 = zoom(img_minus, z_foc, order=1)
        else:
            I1 = img_plus
            I2 = img_minus

        # 4. Predict Zernikes via neural CWFS
        meas = self.neural_sensor.predict_from_psf_frames(I1, I2)
        meas.opd_map = opd_raw
        meas.sensor_name = self.get_sensor_name()
        return meas

    def get_sensor_name(self) -> str:
        return "hil_sim"
