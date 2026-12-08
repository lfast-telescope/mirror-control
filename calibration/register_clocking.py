"""
mirror_control.calibration.register_clocking

Pre-flight mirror clocking angle and optical parity auto-registration.
Commands sequential single-actuator pokes (TECs 1 and 11 at +1.00 A each)
to eliminate nonlinear superposition errors, evaluate deflections separately via both
2D Spatial Centroiding and Modal Zernike Correlation, resolve optical parity from
relative angular geometry, and select the final rotation reference based on the
algorithm with the least disagreement between the two actuator predictions.

Supports two complementary estimator engines:
1. 2D Spatial Centroiding (Primary Estimator):
   Analyzes the differential surface maps Delta W(x, y) (or differential OPD) directly.
   Applies low-order 2D polynomial surface background subtraction to completely reject
   ambient thermal astigmatism drift, followed by localized center-of-mass sub-pixel peak
   finding for TEC 1 (resolving clocking angle theta_1) and secondary peak detection for TEC 11
   (resolving theta_11 and optical parity P).
2. Modal Zernike Correlation (Secondary Estimator / Cross-Check):
   Correlates the differential Zernike vectors against model predictions across a coarse-to-fine
   angular grid using the block-diagonal transformation matrix R(theta, P).

Includes persistent JSON calibration caching and backwards-compatible wrappers.
"""

from __future__ import annotations
import csv
from dataclasses import dataclass, field
import datetime
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import ndimage
try:
    from mirror_control.shared.zernike_utils import remove_modes, get_M_and_C
except ImportError:
    from shared.zernike_utils import remove_modes, get_M_and_C
from ..interfaces.sensor import BaseWavefrontSensor, WavefrontMeasurement
from ..interfaces.driver import BaseMirrorDriver

# Pre-flight registration poke pattern: TEC 1 and TEC 11
DEFAULT_CHIRAL_POKE: Dict[int, float] = {1: 1.0, 11: 1.0}

# 16 orthogonal Noll pairs (odd_sin, even_cos, azimuthal_order_m) for modes Z1..Z36
NOLL_AZIMUTHAL_PAIRS = [
    (3, 2, 1),    # Tip Y (sin th), Tilt X (cos th)
    (5, 6, 2),    # Astigmatism 45° (sin 2th), Astigmatism 0° (cos 2th)
    (7, 8, 1),    # Coma Y (sin th), Coma X (cos th)
    (9, 10, 3),   # Trefoil Y (sin 3th), Trefoil X (cos 3th)
    (13, 12, 2),  # Sec Astig 45° (sin 2th), Sec Astig 0° (cos 2th)
    (15, 14, 4),  # Tetrafoil Y (sin 4th), Tetrafoil X (cos 4th)
    (17, 16, 1),  # Sec Coma Y (sin th), Sec Coma X (cos th)
    (19, 18, 3),  # Sec Trefoil Y (sin 3th), Sec Trefoil X (cos 3th)
    (21, 20, 5),  # Pentafoil Y (sin 5th), Pentafoil X (cos 5th)
    (23, 24, 2),  # Tert Astig 45° (sin 2th), Tert Astig 0° (cos 2th)
    (25, 26, 4),  # Sec Tetrafoil Y (sin 4th), Sec Tetrafoil X (cos 4th)
    (27, 28, 6),  # Hexafoil Y (sin 6th), Hexafoil X (cos 6th)
    (29, 30, 1),  # Tert Coma Y (sin th), Tert Coma X (cos th)
    (31, 32, 3),  # Tert Trefoil Y (sin 3th), Tert Trefoil X (cos 3th)
    (33, 34, 5),  # Sec Pentafoil Y (sin 5th), Sec Pentafoil X (cos 5th)
    (35, 36, 7),  # Septafoil Y (sin 7th), Septafoil X (cos 7th)
]

RADIAL_SYMMETRIC_MODES = [1, 4, 11, 22]  # Piston, Defocus, Primary Spherical, Secondary Spherical (m=0)


@dataclass
class SpatialCentroidingResult:
    """
    Result container for 2D spatial centroiding clocking and parity estimation.

    Attributes:
        clocking_angle_deg: Recovered mirror clocking angle in [-180, +180 deg).
        parity: Optical coordinate parity: +1 (normal) or -1 (reflected).
        confidence: Normalized confidence metric in [0.0, 1.0].
        primary_peak_px: Sub-pixel (y, x) coordinates of primary actuator peak (TEC 1).
        secondary_peak_px: Sub-pixel (y, x) coordinates of secondary actuator peak (TEC 11).
        primary_angle_deg: Polar angle of primary peak from pupil center in degrees.
        secondary_angle_deg: Polar angle of secondary peak from pupil center in degrees.
        angular_separation_deg: Empirical angular separation (phi_secondary - phi_primary).
        radial_distance_px: Estimated radial ring distance of actuators from pupil center in pixels.
        method: Always '2d_spatial'.
        details: Comprehensive dictionary of intermediate fitting statistics.
    """
    clocking_angle_deg: float
    parity: int
    confidence: float
    primary_peak_px: Tuple[float, float] = (0.0, 0.0)
    secondary_peak_px: Tuple[float, float] = (0.0, 0.0)
    primary_angle_deg: float = 0.0
    secondary_angle_deg: float = 0.0
    angular_separation_deg: float = 0.0
    radial_distance_px: float = 0.0
    method: str = "2d_spatial"
    details: Dict[str, Any] = field(default_factory=dict)

    def __iter__(self):
        """Allows unpacking: theta_deg, parity, confidence = result"""
        return iter((self.clocking_angle_deg, self.parity, self.confidence))

    def __len__(self):
        return 3

    def __getitem__(self, idx):
        return (self.clocking_angle_deg, self.parity, self.confidence)[idx]


@dataclass
class ModalSequentialResult:
    """
    Result container for sequential modal Zernike correlation.
    """
    clocking_angle_deg: float
    parity: int
    correlation: float
    disagreement_deg: float
    theta_1_deg: float
    theta_2_deg: float
    corr_1: float
    corr_2: float
    method: str = "modal_sequential"
    details: Dict[str, Any] = field(default_factory=dict)

    def __iter__(self):
        return iter((self.clocking_angle_deg, self.parity, self.correlation))

    def __len__(self):
        return 3

    def __getitem__(self, idx):
        return (self.clocking_angle_deg, self.parity, self.correlation)[idx]


@dataclass
class RegistrationResult:
    """
    Result container returned by execute_registration_poke.
    Unpacks as (clocking_angle_deg, parity, score).
    """
    clocking_angle_deg: float
    parity: int
    score: float
    method: str = "2d_spatial"
    disagreement_deg: float = 0.0
    spatial_details: Optional[Dict[str, Any]] = None
    modal_details: Optional[Dict[str, Any]] = None
    winning_reason: str = ""

    def __iter__(self):
        return iter((self.clocking_angle_deg, self.parity, self.score))

    def __len__(self):
        return 3

    def __getitem__(self, idx):
        return (self.clocking_angle_deg, self.parity, self.score)[idx]


def get_nominal_actuator_config(
    mirror_num: Union[str, int] = "10",
    config_dir: Optional[Union[str, Path]] = None,
) -> Dict[int, Dict[str, float]]:
    """
    Load or synthesize nominal actuator coordinates for the specified mirror.
    Returns dict mapping tec_num -> {"theta": float (rad), "theta_deg": float, "rho": float (m), "x": float, "y": float}.

    For M10, 24 perimeter actuators are spaced at 15 deg intervals:
    TEC 1 at +75 deg (1.3090 rad), TEC 2 at +60 deg, TEC 3 at +45 deg, ..., TEC 24 at +90 deg.
    """
    mirror_str = str(mirror_num).upper().lstrip("MN")

    # 1. Search candidate CSV paths
    candidate_paths: List[Path] = []
    if config_dir is not None:
        candidate_paths.append(Path(config_dir) / f"M1_N{mirror_str}_Config.csv")

    repo_root = Path(__file__).resolve().parent.parent
    candidate_paths.extend([
        repo_root / "tec" / "tables" / f"M1_N{mirror_str}_Config.csv",
        Path(r"C:\Users\lfast-admin\Documents\LFAST_TEC\PMC_GUI\tables\mirror_configs") / f"M1_N{mirror_str}_Config.csv",
    ])

    for p in candidate_paths:
        if p.exists():
            try:
                coords: Dict[int, Dict[str, float]] = {}
                with open(p, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        tec_k = next((k for k in row.keys() if "tec" in k.lower()), "TEC")
                        tec_id = int(row[tec_k])
                        th_k = next((k for k in row.keys() if "th" in k.lower() or "ang" in k.lower()), "theta")
                        th_raw = float(row[th_k])
                        th_rad = float(np.radians(th_raw)) if abs(th_raw) > 2.0 * np.pi else float(th_raw)
                        th_deg = float(np.degrees(th_rad))
                        rho_k = next((k for k in row.keys() if "rho" in k.lower() or "rad" in k.lower()), "rho")
                        rho = float(row[rho_k])
                        coords[tec_id] = {
                            "theta": th_rad,
                            "theta_deg": th_deg,
                            "rho": rho,
                            "x": rho * np.cos(th_rad),
                            "y": rho * np.sin(th_rad),
                        }
                if coords:
                    return coords
            except Exception:
                pass

    # 2. Analytical fallback for M10 (24 perimeter actuators spaced by 15 deg = pi/12 rad)
    coords = {}
    rho_nom = 0.43871  # Perimeter ring radius in metres
    for k in range(1, 25):
        # TEC 1 is at +75 deg; each subsequent TEC decreases by 15 deg
        th_deg = ((75.0 - (k - 1) * 15.0 + 180.0) % 360.0) - 180.0
        th_rad = float(np.radians(th_deg))
        coords[k] = {
            "theta": th_rad,
            "theta_deg": th_deg,
            "rho": rho_nom,
            "x": rho_nom * np.cos(th_rad),
            "y": rho_nom * np.sin(th_rad),
        }
    return coords


def _load_surface_from_step_folder(folder: Union[str, Path]) -> Optional[np.ndarray]:
    """
    Attempt to load a 2D surface map from an InterferometerSensor step folder.
    Supports averaged_surface.npy, *.npy, or *.h5 data files.
    """
    p = Path(folder)
    if not p.is_dir():
        return None

    # Check averaged_surface.npy or average_surface.npy
    for fname in ["averaged_surface.npy", "average_surface.npy"]:
        target = p / fname
        if target.is_file():
            try:
                arr = np.load(target)
                if arr.ndim == 2:
                    return arr
            except Exception:
                pass

    # Try any .npy in step folder
    for npy_file in sorted(p.glob("*.npy")):
        try:
            arr = np.load(npy_file)
            if arr.ndim == 2:
                return arr
        except Exception:
            pass

    # Try load_single_surface from data_loader
    try:
        from ..interferometer.data_loader import load_single_surface
        surf = load_single_surface(str(p), recompute=False, save_png=False)
        if surf is not None and isinstance(surf, np.ndarray) and surf.ndim == 2:
            return surf
    except Exception:
        pass

    # Try .h5 files
    h5_files = sorted(p.glob("*.h5"))
    if h5_files:
        try:
            from ..interferometer.surface_processing import measure_h5_circle, format_data_from_avg_circle
            from ..shared.General_zernike_matrix import General_zernike_matrix
            from ..interferometer.data_loader import get_mirror_params

            # Try to load existing pupil_geom from step folder or parent
            pupil_geom = None
            try:
                from ..interferometer.pupil_detector import load_pupil_geometry
                pupil_geom = load_pupil_geometry(str(p))
            except Exception:
                pass

            if pupil_geom is None:
                for parent_depth in [p.parent, p.parent.parent]:
                    try:
                        from ..interferometer.pupil_detector import load_pupil_geometry
                        pupil_geom = load_pupil_geometry(str(parent_depth))
                        if pupil_geom:
                            break
                    except Exception:
                        pass

            res = measure_h5_circle(str(h5_files[0]), pupil_geom=pupil_geom)
            data = res[0]
            if pupil_geom is None and len(res) > 1 and isinstance(res[1], dict):
                pupil_geom = res[1]

            if pupil_geom is not None:
                params = get_mirror_params("10")
                clear_outer = params.get("OD", 30 * 25.4e-3) / 2.0
                clear_inner = params.get("ID", 3 * 25.4e-3) / 2.0
                Z = General_zernike_matrix(45, int(clear_outer * 1e6), int(clear_inner * 1e6))
                formatted = format_data_from_avg_circle(
                    data,
                    pupil_geom,
                    clear_outer,
                    clear_inner,
                    Z,
                    normal_tip_tilt_power=False,
                )[1]
                return np.flip(formatted, axis=0)
            if isinstance(data, np.ndarray) and data.ndim == 2:
                return data
        except Exception:
            pass

    return None


def extract_differential_surface(
    meas_poke: Optional[WavefrontMeasurement] = None,
    meas_base: Optional[WavefrontMeasurement] = None,
    step_folder_poke: Optional[Union[str, Path]] = None,
    step_folder_base: Optional[Union[str, Path]] = None,
    sensor: Optional[Any] = None,
) -> Optional[np.ndarray]:
    """
    Extract a 2D differential surface map Delta W(x, y) = W_poke - W_base.

    Sources checked in order:
    1. Direct opd_map fields on meas_poke and meas_base.
    2. Explicit step_folder_poke and step_folder_base paths.
    3. Session step directories on the sensor object (if an InterferometerSensor).

    Returns:
        2D numpy array of differential surface/OPD map, or None if unavailable.
    """
    # 1. From WavefrontMeasurement opd_map
    if (
        meas_poke is not None
        and meas_base is not None
        and meas_poke.opd_map is not None
        and meas_base.opd_map is not None
    ):
        try:
            p_arr = np.asarray(meas_poke.opd_map, dtype=np.float64)
            b_arr = np.asarray(meas_base.opd_map, dtype=np.float64)
            if sensor is not None and getattr(sensor, "Z", None) is not None:
                # Return difference of surfaces without piston/tip/tilt/focus
                [Mp, Cp] = get_M_and_C(p_arr, sensor.Z)
                p_arr = remove_modes(Mp, Cp, sensor.Z, [0, 1, 2, 4])
                [Mb, Cb] = get_M_and_C(b_arr, sensor.Z)
                b_arr = remove_modes(Mb, Cb, sensor.Z, [0, 1, 2, 4])
            if p_arr.shape == b_arr.shape and p_arr.ndim == 2:
                return p_arr - b_arr
        except Exception as e:
            print(f"[register_clocking Warning] Could not subtract opd_maps: {e}")
            if p_arr.shape == b_arr.shape and p_arr.ndim == 2:
                return p_arr - b_arr

    # 2. From explicit step folders
    if step_folder_poke is not None and step_folder_base is not None:
        surf_poke = _load_surface_from_step_folder(step_folder_poke)
        surf_base = _load_surface_from_step_folder(step_folder_base)
        if surf_poke is not None and surf_base is not None:
            try:
                return np.asarray(surf_poke, dtype=np.float64) - np.asarray(surf_base, dtype=np.float64)
            except Exception as e:
                print(f"[register_clocking Warning] Could not subtract surfaces from step folders: {e}")

    # 3. From sensor session directory
    if sensor is not None and hasattr(sensor, "session_dir") and hasattr(sensor, "acquisition_count"):
        try:
            count = int(sensor.acquisition_count)
            if count >= 2:
                s_dir = Path(sensor.session_dir)
                poke_dir = s_dir / f"step_{count}"
                base_dir = s_dir / f"step_{count - 1}"
                surf_poke = _load_surface_from_step_folder(poke_dir)
                surf_base = _load_surface_from_step_folder(base_dir)
                if surf_poke is not None and surf_base is not None:
                    return np.asarray(surf_poke, dtype=np.float64) - np.asarray(surf_base, dtype=np.float64)
        except Exception as e:
            print(f"[register_clocking Warning] Could not load step folders from sensor session: {e}")

    return None


def find_single_actuator_centroid_2d(
    delta_map: np.ndarray,
    pupil_center: Optional[Tuple[float, float]] = None,
    actuator_ring_radii: Optional[Tuple[float, float]] = None,
    filter_thermal_drift: bool = True,
    polynomial_order: int = 3,
    smoothing_sigma: float = 2.0,
    centroid_window_radius: int = 15,
    poke_sign: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Locate sub-pixel peak centroid of a single actuator on a differential surface map Delta W(x, y).

    Removes low-order 2D polynomial thermal drift background (power, astigmatism, coma, trefoil),
    applies Gaussian smoothing, and calculates sub-pixel center-of-mass within a local window.

    Returns:
        Dict with keys: 'cy', 'cx', 'phi_deg', 'r_px', 'snr', 'peak_val', 'pupil_center', 'pupil_radius'.
    """
    arr = np.asarray(delta_map, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"find_single_actuator_centroid_2d expects a 2D array, got shape {arr.shape}")

    ny, nx = arr.shape
    valid = np.isfinite(arr)
    n_valid = int(np.sum(valid))
    if n_valid < 100:
        return {
            "cy": 0.0, "cx": 0.0, "phi_deg": 0.0, "r_px": 0.0,
            "snr": 0.0, "peak_val": 0.0,
            "pupil_center": (ny / 2.0, nx / 2.0), "pupil_radius": min(ny, nx) / 2.0,
            "error": "Insufficient valid pixels",
        }

    xx, yy = np.meshgrid(np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64))

    # Pupil center and outer radius
    if pupil_center is not None:
        y0, x0 = float(pupil_center[0]), float(pupil_center[1])
    else:
        y0 = float(np.mean(yy[valid]))
        x0 = float(np.mean(xx[valid]))

    r_grid = np.hypot(yy - y0, xx - x0)
    pupil_radius = float(np.percentile(r_grid[valid], 99.0))
    if pupil_radius < 10.0:
        pupil_radius = float(min(ny, nx) / 2.0)

    # Perimeter ring search mask
    if actuator_ring_radii is not None:
        r_min, r_max = float(actuator_ring_radii[0]), float(actuator_ring_radii[1])
    else:
        r_min = 0.40 * pupil_radius
        r_max = 0.98 * pupil_radius

    ring_mask = valid & (r_grid >= r_min) & (r_grid <= r_max)
    if not np.any(ring_mask):
        ring_mask = valid

    # 1. Thermal drift & low-order background subtraction
    cleaned = np.copy(arr)
    if filter_thermal_drift and n_valid >= 30:
        u_norm = (xx[valid] - x0) / pupil_radius
        v_norm = (yy[valid] - y0) / pupil_radius
        if polynomial_order >= 3:
            terms = [
                np.ones_like(u_norm),
                u_norm, v_norm,
                u_norm**2, u_norm * v_norm, v_norm**2,
                u_norm**3, (u_norm**2) * v_norm, u_norm * (v_norm**2), v_norm**3,
            ]
        else:
            terms = [
                np.ones_like(u_norm),
                u_norm, v_norm,
                u_norm**2, u_norm * v_norm, v_norm**2,
            ]
        A = np.column_stack(terms)
        try:
            coeffs, _, _, _ = np.linalg.lstsq(A, arr[valid], rcond=None)
            u_full = (xx - x0) / pupil_radius
            v_full = (yy - y0) / pupil_radius
            if polynomial_order >= 3:
                bg = (
                    coeffs[0]
                    + coeffs[1] * u_full + coeffs[2] * v_full
                    + coeffs[3] * u_full**2 + coeffs[4] * u_full * v_full + coeffs[5] * v_full**2
                    + coeffs[6] * u_full**3 + coeffs[7] * (u_full**2) * v_full
                    + coeffs[8] * u_full * (v_full**2) + coeffs[9] * v_full**3
                )
            else:
                bg = (
                    coeffs[0]
                    + coeffs[1] * u_full + coeffs[2] * v_full
                    + coeffs[3] * u_full**2 + coeffs[4] * u_full * v_full + coeffs[5] * v_full**2
                )
            cleaned = np.where(valid, arr - bg, np.nan)
        except Exception:
            pass

    # 2. Gaussian smoothing to suppress speckle noise
    filtered = np.nan_to_num(cleaned, nan=0.0)
    if smoothing_sigma > 0:
        filtered = ndimage.gaussian_filter(filtered, sigma=float(smoothing_sigma))

    # Apply polarity sign (handling cooling or heating pokes)
    if poke_sign is not None:
        p_sign = 1.0 if poke_sign >= 0.0 else -1.0
    else:
        ring_vals = filtered[ring_mask] if np.any(ring_mask) else filtered[valid]
        pos_peak = float(np.max(ring_vals)) if len(ring_vals) > 0 else 0.0
        neg_peak = float(np.min(ring_vals)) if len(ring_vals) > 0 else 0.0
        p_sign = 1.0 if abs(pos_peak) >= abs(neg_peak) else -1.0
    signed_signal = p_sign * filtered

    # 3. Peak finding within ring mask
    iy, ix = np.unravel_index(np.argmax(np.where(ring_mask, signed_signal, -1e9)), signed_signal.shape)

    # 4. Local sub-pixel center of mass
    win_r = int(centroid_window_radius)
    sy, sx = np.ogrid[
        max(0, iy - win_r):min(ny, iy + win_r + 1),
        max(0, ix - win_r):min(nx, ix + win_r + 1),
    ]
    win_mask = (((sy - iy)**2 + (sx - ix)**2) <= win_r**2) & valid[sy, sx]
    vals = signed_signal[sy, sx]
    thresh = 0.5 * np.max(vals[win_mask]) if np.any(win_mask) else 0.0
    w = np.maximum(0.0, vals - thresh) * win_mask
    w_sum = float(np.sum(w))
    if w_sum > 0:
        cy = float(np.sum(sy * w) / w_sum)
        cx = float(np.sum(sx * w) / w_sum)
    else:
        cy, cx = float(iy), float(ix)

    phi_deg = float(np.degrees(np.arctan2(y0 - cy, cx - x0)))
    r_px = float(np.hypot(cx - x0, cy - y0))

    # 5. Background statistics and SNR
    dist_p = np.hypot(yy - cy, xx - cx)
    bg_mask = ring_mask & (dist_p > 25.0)
    bg_vals = signed_signal[bg_mask] if np.any(bg_mask) else signed_signal[ring_mask]
    bg_median = float(np.median(bg_vals))
    bg_mad = float(np.median(np.abs(bg_vals - bg_median)))
    bg_std = 1.4826 * bg_mad if bg_mad > 1e-12 else max(float(np.std(bg_vals)), 1e-12)

    peak_val = float(signed_signal[int(round(np.clip(cy, 0, ny - 1))), int(round(np.clip(cx, 0, nx - 1)))])
    snr = max(0.0, peak_val - bg_median) / bg_std

    return {
        "cy": cy,
        "cx": cx,
        "phi_deg": phi_deg,
        "r_px": r_px,
        "snr": snr,
        "peak_val": peak_val,
        "pupil_center": (y0, x0),
        "pupil_radius": pupil_radius,
    }


def estimate_clocking_2d_spatial(
    delta_map: Optional[np.ndarray] = None,
    delta_map_primary: Optional[np.ndarray] = None,
    delta_map_secondary: Optional[np.ndarray] = None,
    primary_tec: int = 1,
    secondary_tec: int = 11,
    mirror_num: Union[str, int] = "10",
    nominal_config: Optional[Dict[int, Dict[str, float]]] = None,
    pupil_center: Optional[Tuple[float, float]] = None,
    actuator_ring_radii: Optional[Tuple[float, float]] = None,
    filter_thermal_drift: bool = True,
    polynomial_order: int = 3,
    smoothing_sigma: float = 2.0,
    centroid_window_radius: int = 15,
    exclusion_radius: float = 30.0,
    poke_pattern: Optional[Dict[int, float]] = None,
) -> SpatialCentroidingResult:
    """
    Robust 2D Spatial Centroiding clocking angle and optical parity estimator.

    Supports both:
    1. Sequential mode: Two separate differential surface maps (delta_map_primary and delta_map_secondary).
    2. Single map mode: Combined differential surface map (delta_map) with dual peaks.

    Immunity to Ambient Thermal Astigmatism Drift:
    Ambient thermal fluctuation across the mirror substrate induces large, low-order
    aberrations (especially astigmatism Z5/Z6, power Z4, coma, trefoil). When filter_thermal_drift=True,
    a 2D polynomial surface of order 2 or 3 is fit to the valid pupil and subtracted.
    Because the localized actuator pokes occupy only a small fraction of the mirror area,
    this polynomial subtraction completely removes thermal drift while preserving the sharp
    actuator deflections for sub-pixel centroiding.
    """
    t1 = primary_tec
    t3 = secondary_tec
    amp1 = 1.0
    amp3 = 1.0
    if poke_pattern:
        sorted_tecs = sorted(poke_pattern.keys())
        if len(sorted_tecs) >= 1:
            t1 = sorted_tecs[0]
            amp1 = poke_pattern[t1]
        if len(sorted_tecs) >= 2:
            t3 = sorted_tecs[1]
            amp3 = poke_pattern[t3]
        elif len(sorted_tecs) == 1:
            amp3 = 0.0

    # Sequential dual-map processing branch
    if delta_map_primary is not None and delta_map_secondary is not None:
        p1_res = find_single_actuator_centroid_2d(
            delta_map_primary,
            pupil_center=pupil_center,
            actuator_ring_radii=actuator_ring_radii,
            filter_thermal_drift=filter_thermal_drift,
            polynomial_order=polynomial_order,
            smoothing_sigma=smoothing_sigma,
            centroid_window_radius=centroid_window_radius,
            poke_sign=amp1 if poke_pattern is not None else None,
        )
        p2_res = find_single_actuator_centroid_2d(
            delta_map_secondary,
            pupil_center=pupil_center,
            actuator_ring_radii=actuator_ring_radii,
            filter_thermal_drift=filter_thermal_drift,
            polynomial_order=polynomial_order,
            smoothing_sigma=smoothing_sigma,
            centroid_window_radius=centroid_window_radius,
            poke_sign=amp3 if poke_pattern is not None else None,
        )

        phi1_deg = p1_res["phi_deg"]
        phi2_deg = p2_res["phi_deg"]
        cy1, cx1 = p1_res["cy"], p1_res["cx"]
        cy2, cx2 = p2_res["cy"], p2_res["cx"]
        r1_px = p1_res["r_px"]
        r2_px = p2_res["r_px"]

        nom_cfg = nominal_config or get_nominal_actuator_config(mirror_num)
        default_th1 = ((75.0 - (t1 - 1) * 15.0 + 180.0) % 360.0) - 180.0
        default_th2 = ((75.0 - (t3 - 1) * 15.0 + 180.0) % 360.0) - 180.0
        nom_th1_deg = nom_cfg.get(t1, {}).get("theta_deg", default_th1)
        nom_th2_deg = nom_cfg.get(t3, {}).get("theta_deg", default_th2)
        delta_th_nom = ((nom_th2_deg - nom_th1_deg + 180.0) % 360.0) - 180.0

        delta_phi_emp = ((phi2_deg - phi1_deg + 180.0) % 360.0) - 180.0

        err_pos = abs(((delta_phi_emp - delta_th_nom + 180.0) % 360.0) - 180.0)
        err_neg = abs(((delta_phi_emp - (-delta_th_nom) + 180.0) % 360.0) - 180.0)
        parity = 1 if err_pos <= err_neg else -1
        disagreement_spatial = min(err_pos, err_neg)

        th1_cand = ((phi1_deg - parity * nom_th1_deg + 180.0) % 360.0) - 180.0
        th2_cand = ((phi2_deg - parity * nom_th2_deg + 180.0) % 360.0) - 180.0

        w_sum_s = np.sin(np.radians(th1_cand)) + np.sin(np.radians(th2_cand))
        w_sum_c = np.cos(np.radians(th1_cand)) + np.cos(np.radians(th2_cand))
        clocking_angle_deg = float(np.degrees(np.arctan2(w_sum_s, w_sum_c)))
        clocking_angle_deg = ((clocking_angle_deg + 180.0) % 360.0) - 180.0

        parity_contrast = abs(err_neg - err_pos) / (err_neg + err_pos + 1e-12)
        f_agree = np.exp(-(disagreement_spatial**2) / (2.0 * (4.0**2)))
        f_snr = min(1.0, p1_res["snr"] / 5.0) * min(1.0, p2_res["snr"] / 5.0)
        confidence = float(np.clip(f_agree * f_snr * parity_contrast, 0.0, 1.0))

        details = {
            "primary_tec": int(t1),
            "secondary_tec": int(t3),
            "nominal_primary_theta_deg": float(nom_th1_deg),
            "nominal_secondary_theta_deg": float(nom_th2_deg),
            "nominal_separation_deg": float(delta_th_nom),
            "empirical_separation_deg": float(round(delta_phi_emp, 4)),
            "primary_peak_px": (float(round(cy1, 2)), float(round(cx1, 2))),
            "secondary_peak_px": (float(round(cy2, 2)), float(round(cx2, 2))),
            "primary_angle_deg": float(round(phi1_deg, 3)),
            "secondary_angle_deg": float(round(phi2_deg, 3)),
            "th1_clocking_cand_deg": float(round(th1_cand, 3)),
            f"th{t3}_clocking_cand_deg": float(round(th2_cand, 3)),
            "secondary_clocking_cand_deg": float(round(th2_cand, 3)),
            "th_discrepancy_deg": float(round(disagreement_spatial, 3)),
            "disagreement_deg": float(round(disagreement_spatial, 3)),
            "angular_error_deg": float(round(disagreement_spatial, 3)),
            "parity_contrast": float(round(parity_contrast, 3)),
            "peak1_snr": float(round(p1_res["snr"], 2)),
            f"peak{t3}_snr": float(round(p2_res["snr"], 2)),
            "secondary_peak_snr": float(round(p2_res["snr"], 2)),
            "radial_distance_px": float(round(float(np.mean([r1_px, r2_px])), 2)),
            "pupil_center_px": (float(round(p1_res["pupil_center"][0], 2)), float(round(p1_res["pupil_center"][1], 2))),
            "pupil_radius_px": float(round(p1_res["pupil_radius"], 2)),
            "sequential_mode": True,
        }

        return SpatialCentroidingResult(
            clocking_angle_deg=clocking_angle_deg,
            parity=parity,
            confidence=confidence,
            primary_peak_px=(cy1, cx1),
            secondary_peak_px=(cy2, cx2),
            primary_angle_deg=phi1_deg,
            secondary_angle_deg=phi2_deg,
            angular_separation_deg=delta_phi_emp,
            radial_distance_px=float(np.mean([r1_px, r2_px])),
            method="2d_spatial",
            details=details,
        )

    if delta_map is None:
        raise ValueError("Must provide either delta_map or both delta_map_primary and delta_map_secondary")

    arr = np.asarray(delta_map, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"estimate_clocking_2d_spatial expects a 2D array, got shape {arr.shape}")

    ny, nx = arr.shape
    valid = np.isfinite(arr)
    n_valid = int(np.sum(valid))
    if n_valid < 100:
        return SpatialCentroidingResult(
            clocking_angle_deg=0.0,
            parity=1,
            confidence=0.0,
            details={"error": "Insufficient valid pixels in delta_map"},
        )

    xx, yy = np.meshgrid(np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64))

    # Determine pupil center and outer radius
    if pupil_center is not None:
        y0, x0 = float(pupil_center[0]), float(pupil_center[1])
    else:
        y0 = float(np.mean(yy[valid]))
        x0 = float(np.mean(xx[valid]))

    r_grid = np.hypot(yy - y0, xx - x0)
    pupil_radius = float(np.percentile(r_grid[valid], 99.0))
    if pupil_radius < 10.0:
        pupil_radius = float(min(ny, nx) / 2.0)

    # Actuator perimeter ring search mask
    if actuator_ring_radii is not None:
        r_min, r_max = float(actuator_ring_radii[0]), float(actuator_ring_radii[1])
    else:
        r_min = 0.40 * pupil_radius
        r_max = 0.98 * pupil_radius

    ring_mask = valid & (r_grid >= r_min) & (r_grid <= r_max)
    if not np.any(ring_mask):
        ring_mask = valid

    # 1. Thermal drift & low-order background subtraction
    cleaned = np.copy(arr)
    if filter_thermal_drift and n_valid >= 30:
        u_norm = (xx[valid] - x0) / pupil_radius
        v_norm = (yy[valid] - y0) / pupil_radius
        if polynomial_order >= 3:
            terms = [
                np.ones_like(u_norm),
                u_norm, v_norm,
                u_norm**2, u_norm * v_norm, v_norm**2,
                u_norm**3, (u_norm**2) * v_norm, u_norm * (v_norm**2), v_norm**3,
            ]
        else:
            terms = [
                np.ones_like(u_norm),
                u_norm, v_norm,
                u_norm**2, u_norm * v_norm, v_norm**2,
            ]
        A = np.column_stack(terms)
        try:
            coeffs, _, _, _ = np.linalg.lstsq(A, arr[valid], rcond=None)
            u_full = (xx - x0) / pupil_radius
            v_full = (yy - y0) / pupil_radius
            if polynomial_order >= 3:
                bg = (
                    coeffs[0]
                    + coeffs[1] * u_full + coeffs[2] * v_full
                    + coeffs[3] * u_full**2 + coeffs[4] * u_full * v_full + coeffs[5] * v_full**2
                    + coeffs[6] * u_full**3 + coeffs[7] * (u_full**2) * v_full
                    + coeffs[8] * u_full * (v_full**2) + coeffs[9] * v_full**3
                )
            else:
                bg = (
                    coeffs[0]
                    + coeffs[1] * u_full + coeffs[2] * v_full
                    + coeffs[3] * u_full**2 + coeffs[4] * u_full * v_full + coeffs[5] * v_full**2
                )
            cleaned = np.where(valid, arr - bg, np.nan)
        except Exception:
            pass

    # 2. Gaussian smoothing to suppress speckle noise
    filtered = np.nan_to_num(cleaned, nan=0.0)
    if smoothing_sigma > 0:
        filtered = ndimage.gaussian_filter(filtered, sigma=float(smoothing_sigma))

    # Polarity sign handling
    if poke_pattern is not None:
        poke_sign = 1.0 if amp1 >= 0.0 else -1.0
        rel_sec_sign = 1.0 if (amp1 * amp3) >= 0.0 else -1.0
    else:
        ring_vals = filtered[ring_mask] if np.any(ring_mask) else filtered[valid]
        pos_peak = float(np.max(ring_vals)) if len(ring_vals) > 0 else 0.0
        neg_peak = float(np.min(ring_vals)) if len(ring_vals) > 0 else 0.0
        poke_sign = 1.0 if abs(pos_peak) >= abs(neg_peak) else -1.0
        rel_sec_sign = 1.0
    signed_signal = poke_sign * filtered

    # 3. Nominal Actuator Geometry
    nom_cfg = nominal_config or get_nominal_actuator_config(mirror_num)
    max_val = np.max(signed_signal[ring_mask]) if np.any(ring_mask) else 1.0
    default_th1 = ((75.0 - (t1 - 1) * 15.0 + 180.0) % 360.0) - 180.0
    default_th_sec = ((75.0 - (t3 - 1) * 15.0 + 180.0) % 360.0) - 180.0
    nom_th1_deg = nom_cfg.get(t1, {}).get("theta_deg", default_th1)
    nom_th3_deg = nom_cfg.get(t3, {}).get("theta_deg", default_th_sec)
    delta_th_nom = ((nom_th3_deg - nom_th1_deg + 180.0) % 360.0) - 180.0

    # 4. Candidate Chiral Pair Search & Secondary Peak Resolution
    max_filtered = ndimage.maximum_filter(signed_signal, size=9)
    is_local_max = (signed_signal == max_filtered) & ring_mask & (signed_signal >= 0.15 * max_val)
    cand_coords = np.argwhere(is_local_max)

    if len(cand_coords) == 0:
        cand_coords = [np.unravel_index(np.argmax(np.where(ring_mask, signed_signal, -1e9)), signed_signal.shape)]
    else:
        cand_coords = sorted(cand_coords, key=lambda c: signed_signal[c[0], c[1]], reverse=True)[:8]

    win_r = int(centroid_window_radius)
    best_cand = None
    best_score = -1e9

    grid_angles = np.degrees(np.arctan2(y0 - yy, xx - x0))

    for iy, ix in cand_coords:
        sy1, sx1 = np.ogrid[
            max(0, iy - win_r):min(ny, iy + win_r + 1),
            max(0, ix - win_r):min(nx, ix + win_r + 1),
        ]
        win_mask1 = (((sy1 - iy)**2 + (sx1 - ix)**2) <= win_r**2) & valid[sy1, sx1]
        vals1 = signed_signal[sy1, sx1]
        t1_thresh = 0.5 * np.max(vals1[win_mask1]) if np.any(win_mask1) else 0.0
        w1 = np.maximum(0.0, vals1 - t1_thresh) * win_mask1
        w1_sum = float(np.sum(w1))
        if w1_sum > 0:
            cy1_c = float(np.sum(sy1 * w1) / w1_sum)
            cx1_c = float(np.sum(sx1 * w1) / w1_sum)
        else:
            cy1_c, cx1_c = float(iy), float(ix)

        phi1_c = float(np.degrees(np.arctan2(y0 - cy1_c, cx1_c - x0)))
        r1_c = float(np.hypot(cx1_c - x0, cy1_c - y0))
        s1_val = float(signed_signal[int(round(np.clip(cy1_c, 0, ny - 1))), int(round(np.clip(cx1_c, 0, nx - 1)))])

        sec_results = {}
        for p_cand in [1, -1]:
            phi_sec_exp = phi1_c + p_cand * delta_th_nom
            ang_diff = abs(((grid_angles - phi_sec_exp + 180.0) % 360.0) - 180.0)
            sec_mask = ring_mask & (ang_diff <= 14.0) & (abs(r_grid - r1_c) <= 35.0)
            sec_signal = rel_sec_sign * signed_signal

            if np.any(sec_mask):
                iy3_c, ix3_c = np.unravel_index(np.argmax(np.where(sec_mask, sec_signal, -1e9)), sec_signal.shape)
                sy3, sx3 = np.ogrid[
                    max(0, iy3_c - win_r):min(ny, iy3_c + win_r + 1),
                    max(0, ix3_c - win_r):min(nx, ix3_c + win_r + 1),
                ]
                win_mask3 = (((sy3 - iy3_c)**2 + (sx3 - ix3_c)**2) <= win_r**2) & valid[sy3, sx3]
                vals3 = sec_signal[sy3, sx3]
                t3_thresh = 0.5 * np.max(vals3[win_mask3]) if np.any(win_mask3) else 0.0
                w3 = np.maximum(0.0, vals3 - t3_thresh) * win_mask3
                w3_sum = float(np.sum(w3))
                if w3_sum > 0:
                    cy3_c = float(np.sum(sy3 * w3) / w3_sum)
                    cx3_c = float(np.sum(sx3 * w3) / w3_sum)
                else:
                    cy3_c, cx3_c = float(iy3_c), float(ix3_c)
                phi3_c = float(np.degrees(np.arctan2(y0 - cy3_c, cx3_c - x0)))
                r3_c = float(np.hypot(cx3_c - x0, cy3_c - y0))
                s3_val = float(sec_signal[int(round(np.clip(cy3_c, 0, ny - 1))), int(round(np.clip(cx3_c, 0, nx - 1)))])
                sec_results[p_cand] = {
                    "cy": cy3_c, "cx": cx3_c, "phi": phi3_c, "r": r3_c, "amp": s3_val
                }
            else:
                sec_results[p_cand] = {
                    "cy": 0.0, "cx": 0.0, "phi": 0.0, "r": r1_c, "amp": 0.0
                }

        val_pos = max(0.0, sec_results[1]["amp"])
        val_neg = max(0.0, sec_results[-1]["amp"])
        best_p_cand = 1 if val_pos >= val_neg else -1
        max_sec_amp = max(val_pos, val_neg)
        min_sec_amp = min(val_pos, val_neg)
        contrast = (max_sec_amp - min_sec_amp) / (max_sec_amp + min_sec_amp + 1e-12)

        ratio_penalty = 1.0 if max_sec_amp <= 1.25 * s1_val else (s1_val / max_sec_amp)
        cand_pair_score = s1_val * max_sec_amp * contrast * ratio_penalty

        if cand_pair_score > best_score:
            best_score = cand_pair_score
            best_cand = (cy1_c, cx1_c, phi1_c, r1_c, s1_val, best_p_cand, sec_results, val_pos, val_neg, contrast)

    # 5. Fallback if no candidate pair achieved positive score or single-poke pattern
    if best_cand is None or best_score <= 0.0 or abs(amp3) <= 1e-6:
        iy1, ix1 = np.unravel_index(np.argmax(np.where(ring_mask, signed_signal, -1e9)), signed_signal.shape)
        sy1, sx1 = np.ogrid[
            max(0, iy1 - win_r):min(ny, iy1 + win_r + 1),
            max(0, ix1 - win_r):min(nx, ix1 + win_r + 1),
        ]
        win_mask1 = (((sy1 - iy1)**2 + (sx1 - ix1)**2) <= win_r**2) & valid[sy1, sx1]
        vals1 = signed_signal[sy1, sx1]
        t1_thresh = 0.5 * np.max(vals1[win_mask1]) if np.any(win_mask1) else 0.0
        w1 = np.maximum(0.0, vals1 - t1_thresh) * win_mask1
        w1_sum = float(np.sum(w1))
        cy1 = float(np.sum(sy1 * w1) / w1_sum) if w1_sum > 0 else float(iy1)
        cx1 = float(np.sum(sx1 * w1) / w1_sum) if w1_sum > 0 else float(ix1)
        phi1_deg = float(np.degrees(np.arctan2(y0 - cy1, cx1 - x0)))
        r1_px = float(np.hypot(cx1 - x0, cy1 - y0))
        parity = 1
        cy3, cx3 = cy1, cx1
        phi3_deg = phi1_deg + delta_th_nom
        r3_px = r1_px
        val_pos, val_neg = 0.0, 0.0
        parity_contrast = 0.0
    else:
        cy1, cx1, phi1_deg, r1_px, s1_val, parity, sec_results, val_pos, val_neg, parity_contrast = best_cand
        sec_win = sec_results[parity]
        cy3 = sec_win["cy"]
        cx3 = sec_win["cx"]
        phi3_deg = sec_win["phi"]
        r3_px = sec_win["r"]

    # 6. Clocking Angle Estimation
    th1_cand = ((phi1_deg - parity * nom_th1_deg + 180.0) % 360.0) - 180.0
    th3_cand = ((phi3_deg - parity * nom_th3_deg + 180.0) % 360.0) - 180.0

    delta_phi_emp = ((phi3_deg - phi1_deg + 180.0) % 360.0) - 180.0
    ang_err = abs(((delta_phi_emp - parity * delta_th_nom + 180.0) % 360.0) - 180.0)
    th_discrepancy = abs(((th1_cand - th3_cand + 180.0) % 360.0) - 180.0)

    # Circular weighted mean of theta1 and theta3
    w_prim = abs(amp1)
    w_sec = abs(amp3)
    w_sum_s = w_prim * np.sin(np.radians(th1_cand)) + w_sec * np.sin(np.radians(th3_cand))
    w_sum_c = w_prim * np.cos(np.radians(th1_cand)) + w_sec * np.cos(np.radians(th3_cand))
    clocking_angle_deg = float(np.degrees(np.arctan2(w_sum_s, w_sum_c)))
    clocking_angle_deg = ((clocking_angle_deg + 180.0) % 360.0) - 180.0

    # 7. Background Noise & Confidence Metric
    dist_p1 = np.hypot(yy - cy1, xx - cx1)
    dist_p3 = np.hypot(yy - cy3, xx - cx3)
    bg_mask = ring_mask & (dist_p1 > 25.0) & (dist_p3 > 25.0)
    bg_vals = signed_signal[bg_mask] if np.any(bg_mask) else signed_signal[ring_mask]
    bg_median = float(np.median(bg_vals))
    bg_mad = float(np.median(np.abs(bg_vals - bg_median)))
    bg_std = 1.4826 * bg_mad if bg_mad > 1e-12 else max(float(np.std(bg_vals)), 1e-12)

    peak1_val = float(signed_signal[int(round(np.clip(cy1, 0, ny - 1))), int(round(np.clip(cx1, 0, nx - 1)))])
    peak3_val = rel_sec_sign * float(signed_signal[int(round(np.clip(cy3, 0, ny - 1))), int(round(np.clip(cx3, 0, nx - 1)))])
    snr1 = max(0.0, peak1_val - bg_median) / bg_std
    snr3 = max(0.0, peak3_val - bg_median) / bg_std

    f_ang = np.exp(-(ang_err**2) / (2.0 * (4.0**2)))
    f_agree = np.exp(-(th_discrepancy**2) / (2.0 * (4.0**2)))
    f_snr = min(1.0, snr1 / 5.0) * min(1.0, snr3 / 2.5)
    confidence = float(np.clip(f_ang * f_agree * f_snr * parity_contrast, 0.0, 1.0))
    if abs(amp3) <= 1e-9:
        confidence = 0.0

    details = {
        "primary_tec": int(t1),
        "secondary_tec": int(t3),
        "nominal_primary_theta_deg": float(nom_th1_deg),
        "nominal_secondary_theta_deg": float(nom_th3_deg),
        "nominal_separation_deg": float(delta_th_nom),
        "empirical_separation_deg": float(round(delta_phi_emp, 4)),
        "primary_peak_px": (float(round(cy1, 2)), float(round(cx1, 2))),
        "secondary_peak_px": (float(round(cy3, 2)), float(round(cx3, 2))),
        "primary_angle_deg": float(round(phi1_deg, 3)),
        "secondary_angle_deg": float(round(phi3_deg, 3)),
        "th1_clocking_cand_deg": float(round(th1_cand, 3)),
        f"th{t3}_clocking_cand_deg": float(round(th3_cand, 3)),
        "secondary_clocking_cand_deg": float(round(th3_cand, 3)),
        "th_discrepancy_deg": float(round(th_discrepancy, 3)),
        "disagreement_deg": float(round(th_discrepancy, 3)),
        "angular_error_deg": float(round(ang_err, 3)),
        "parity_contrast": float(round(parity_contrast, 3)),
        "val_pos": float(val_pos),
        "val_neg": float(val_neg),
        "peak1_snr": float(round(snr1, 2)),
        f"peak{t3}_snr": float(round(snr3, 2)),
        "secondary_peak_snr": float(round(snr3, 2)),
        "poke_sign": float(poke_sign),
        "radial_distance_px": float(round(float(np.mean([r1_px, r3_px])), 2)),
        "pupil_center_px": (float(round(y0, 2)), float(round(x0, 2))),
        "pupil_radius_px": float(round(pupil_radius, 2)),
    }

    return SpatialCentroidingResult(
        clocking_angle_deg=clocking_angle_deg,
        parity=parity,
        confidence=confidence,
        primary_peak_px=(cy1, cx1),
        secondary_peak_px=(cy3, cx3),
        primary_angle_deg=phi1_deg,
        secondary_angle_deg=phi3_deg,
        angular_separation_deg=delta_phi_emp,
        radial_distance_px=float(np.mean([r1_px, r3_px])),
        method="2d_spatial",
        details=details,
    )


def build_zernike_rotation_matrix(
    theta_deg: float,
    parity: int = 1,
    n_modes: int = 36,
) -> np.ndarray:
    """
    Construct the (n_modes x n_modes) block-diagonal transformation matrix R(theta, P)
    that rotates Noll Zernike coefficients by physical angle theta and applies optical parity P.

    Args:
        theta_deg: Counter-clockwise rotation angle in degrees.
        parity: Optical coordinate parity: +1 (normal) or -1 (reflected).
        n_modes: Number of modal terms (default 36).

    Returns:
        2D array R of shape (n_modes, n_modes) such that z_rotated = R @ z_nominal.
    """
    th = np.deg2rad(theta_deg)
    R = np.zeros((n_modes, n_modes), dtype=np.float64)

    # Radially symmetric modes (m=0) are invariant under rotation and parity
    for m0 in RADIAL_SYMMETRIC_MODES:
        if m0 <= n_modes:
            R[m0 - 1, m0 - 1] = 1.0

    for s_idx, c_idx, m in NOLL_AZIMUTHAL_PAIRS:
        if s_idx <= n_modes and c_idx <= n_modes:
            s_i = s_idx - 1
            c_i = c_idx - 1
            cos_mth = np.cos(m * th)
            sin_mth = np.sin(m * th)

            if parity == 1:
                R[c_i, c_i] = cos_mth
                R[c_i, s_i] = -sin_mth
                R[s_i, c_i] = sin_mth
                R[s_i, s_i] = cos_mth
            else:
                R[c_i, c_i] = cos_mth
                R[c_i, s_i] = sin_mth
                R[s_i, c_i] = sin_mth
                R[s_i, s_i] = -cos_mth

    return R


def correlate_poke_pattern(
    z_measured: np.ndarray,
    z_model_predicted: np.ndarray,
    coarse_step_deg: float = 1.0,
    fine_step_deg: float = 0.05,
    min_mode_idx: int = 4,
    max_mode_idx: int = 36,
) -> Tuple[float, int, float]:
    """
    Correlate measured differential Zernike vector against model prediction across
    all rotation angles in [-180, +180 deg) and parity flips P in {+1, -1}.
    Uses a fast two-stage coarse-to-fine grid search.
    """
    v_meas = np.asarray(z_measured[min_mode_idx:max_mode_idx], dtype=np.float64)
    norm_meas = np.linalg.norm(v_meas)
    if norm_meas < 1e-12:
        return 0.0, 1, 0.0

    coarse_angles = np.arange(-180.0, 180.0, coarse_step_deg)
    best_coarse_corr = -1e9
    best_coarse_th = 0.0
    best_coarse_parity = 1

    # Stage 1: Global coarse grid search
    for parity in [1, -1]:
        for th in coarse_angles:
            R = build_zernike_rotation_matrix(th, parity, n_modes=36)
            z_rot = R @ z_model_predicted
            v_cand = z_rot[min_mode_idx:max_mode_idx]
            norm_cand = np.linalg.norm(v_cand)
            if norm_cand > 1e-12:
                corr = float(np.dot(v_meas, v_cand) / (norm_meas * norm_cand))
            else:
                corr = 0.0

            if corr > best_coarse_corr:
                best_coarse_corr = corr
                best_coarse_th = float(th)
                best_coarse_parity = parity

    # Stage 2: Local fine refinement (+/- 1.5 deg around coarse peak)
    fine_angles = np.arange(
        best_coarse_th - 1.5 * coarse_step_deg,
        best_coarse_th + 1.5 * coarse_step_deg + 1e-6,
        fine_step_deg,
    )
    best_fine_corr = best_coarse_corr
    best_fine_th = best_coarse_th

    for th in fine_angles:
        R = build_zernike_rotation_matrix(th, best_coarse_parity, n_modes=36)
        z_rot = R @ z_model_predicted
        v_cand = z_rot[min_mode_idx:max_mode_idx]
        norm_cand = np.linalg.norm(v_cand)
        if norm_cand > 1e-12:
            corr = float(np.dot(v_meas, v_cand) / (norm_meas * norm_cand))
        else:
            corr = 0.0

        if corr > best_fine_corr:
            best_fine_corr = corr
            best_fine_th = float(th)

    final_th = ((best_fine_th + 180.0) % 360.0) - 180.0
    return final_th, best_coarse_parity, best_fine_corr


def _correlate_single_actuator_vector(
    delta_z: np.ndarray,
    g_col: np.ndarray,
    parity: int = 1,
    min_mode_idx: int = 4,
    max_mode_idx: int = 36,
    coarse_step_deg: float = 0.5,
    fine_step_deg: float = 0.05,
) -> Tuple[float, float]:
    """
    Find best clocking angle theta for a single actuator's differential Zernike response
    delta_z against reference column g_col under a given parity.
    """
    v_meas = np.asarray(delta_z[min_mode_idx:max_mode_idx], dtype=np.float64)
    norm_meas = np.linalg.norm(v_meas)
    if norm_meas < 1e-12:
        return 0.0, 0.0

    coarse_angles = np.arange(-180.0, 180.0, coarse_step_deg)
    best_coarse_corr = -1e9
    best_coarse_th = 0.0

    for th in coarse_angles:
        R = build_zernike_rotation_matrix(th, parity, n_modes=36)
        z_rot = R @ g_col
        v_cand = z_rot[min_mode_idx:max_mode_idx]
        norm_cand = np.linalg.norm(v_cand)
        if norm_cand > 1e-12:
            corr = float(np.dot(v_meas, v_cand) / (norm_meas * norm_cand))
        else:
            corr = 0.0

        if corr > best_coarse_corr:
            best_coarse_corr = corr
            best_coarse_th = float(th)

    fine_angles = np.arange(
        best_coarse_th - 1.5 * coarse_step_deg,
        best_coarse_th + 1.5 * coarse_step_deg + 1e-6,
        fine_step_deg,
    )
    best_fine_corr = best_coarse_corr
    best_fine_th = best_coarse_th

    for th in fine_angles:
        R = build_zernike_rotation_matrix(th, parity, n_modes=36)
        z_rot = R @ g_col
        v_cand = z_rot[min_mode_idx:max_mode_idx]
        norm_cand = np.linalg.norm(v_cand)
        if norm_cand > 1e-12:
            corr = float(np.dot(v_meas, v_cand) / (norm_meas * norm_cand))
        else:
            corr = 0.0

        if corr > best_fine_corr:
            best_fine_corr = corr
            best_fine_th = float(th)

    final_th = ((best_fine_th + 180.0) % 360.0) - 180.0
    return final_th, best_fine_corr


def correlate_sequential_modal(
    delta_z_1: np.ndarray,
    delta_z_2: np.ndarray,
    g_col_1: np.ndarray,
    g_col_2: np.ndarray,
    primary_tec: int = 1,
    secondary_tec: int = 11,
    mirror_num: Union[str, int] = "10",
    min_mode_idx: int = 4,
    max_mode_idx: int = 36,
    coarse_step_deg: float = 0.5,
    fine_step_deg: float = 0.05,
) -> ModalSequentialResult:
    """
    Correlate sequential single-actuator deflections against characterization matrix columns.

    Evaluates rotation angles theta_1 and theta_2 independently for parities P in {+1, -1},
    resolves parity based on minimum disagreement |theta_1 - theta_2|, and computes the
    circular average rotation.
    """
    cand = {}
    for p in [1, -1]:
        th1, c1 = _correlate_single_actuator_vector(
            delta_z_1, g_col_1, parity=p, min_mode_idx=min_mode_idx, max_mode_idx=max_mode_idx,
            coarse_step_deg=coarse_step_deg, fine_step_deg=fine_step_deg,
        )
        th2, c2 = _correlate_single_actuator_vector(
            delta_z_2, g_col_2, parity=p, min_mode_idx=min_mode_idx, max_mode_idx=max_mode_idx,
            coarse_step_deg=coarse_step_deg, fine_step_deg=fine_step_deg,
        )
        dis = abs(((th1 - th2 + 180.0) % 360.0) - 180.0)
        mean_c = 0.5 * (c1 + c2)
        cand[p] = {
            "th1": th1, "th2": th2, "disagreement": dis,
            "mean_corr": mean_c, "c1": c1, "c2": c2,
        }

    dis_pos = cand[1]["disagreement"]
    dis_neg = cand[-1]["disagreement"]
    if dis_pos < dis_neg - 0.2:
        best_p = 1
    elif dis_neg < dis_pos - 0.2:
        best_p = -1
    else:
        best_p = 1 if cand[1]["mean_corr"] >= cand[-1]["mean_corr"] else -1

    win = cand[best_p]
    th1 = win["th1"]
    th2 = win["th2"]
    disagreement = win["disagreement"]
    mean_corr = win["mean_corr"]

    w_sum_s = np.sin(np.radians(th1)) + np.sin(np.radians(th2))
    w_sum_c = np.cos(np.radians(th1)) + np.cos(np.radians(th2))
    clocking_angle_deg = float(np.degrees(np.arctan2(w_sum_s, w_sum_c)))
    clocking_angle_deg = ((clocking_angle_deg + 180.0) % 360.0) - 180.0

    details = {
        "primary_tec": int(primary_tec),
        "secondary_tec": int(secondary_tec),
        "theta_1_deg": float(round(th1, 3)),
        "theta_2_deg": float(round(th2, 3)),
        "corr_1": float(round(win["c1"], 4)),
        "corr_2": float(round(win["c2"], 4)),
        "parity": int(best_p),
        "disagreement_deg": float(round(disagreement, 3)),
        "mean_correlation": float(round(mean_corr, 4)),
        "cand_pos": {k: float(round(v, 4)) for k, v in cand[1].items()},
        "cand_neg": {k: float(round(v, 4)) for k, v in cand[-1].items()},
    }

    return ModalSequentialResult(
        clocking_angle_deg=clocking_angle_deg,
        parity=best_p,
        correlation=mean_corr,
        disagreement_deg=disagreement,
        theta_1_deg=th1,
        theta_2_deg=th2,
        corr_1=win["c1"],
        corr_2=win["c2"],
        details=details,
    )


def correlate_single_poke_orientation(
    z_measured_poke: np.ndarray,
    g_col_1: np.ndarray,
    grid_angles_deg: Optional[np.ndarray] = None,
) -> Tuple[float, int, float]:
    """
    Backwards-compatible wrapper correlating a single poke against column 1 of G.
    """
    return correlate_poke_pattern(z_measured_poke, g_col_1)


def save_clocking_calibration(
    filepath: Union[str, Path],
    theta_deg: float,
    parity: int,
    correlation: float,
    mirror_num: str = "10",
    poke_pattern: Optional[Dict[int, float]] = None,
    method: str = "2d_spatial",
    spatial_details: Optional[Dict[str, Any]] = None,
    modal_details: Optional[Dict[str, Any]] = None,
    disagreement_deg: float = 0.0,
    winning_reason: str = "",
) -> str:
    """
    Save clocking calibration metadata to a persistent JSON file.
    Also creates a mirror-specific backup copy if available.
    """
    p = Path(filepath).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)

    def _to_serializable(val: Any) -> Any:
        if isinstance(val, (bool, np.bool_)):
            return bool(val)
        if isinstance(val, (np.integer, int)):
            return int(val)
        if isinstance(val, (np.floating, float)):
            return float(val)
        if isinstance(val, (np.ndarray, list, tuple)):
            return [_to_serializable(x) for x in val]
        if isinstance(val, dict):
            return {str(k): _to_serializable(v) for k, v in val.items()}
        return val

    data = {
        "mirror_num": str(mirror_num),
        "calibrated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "clocking_angle_deg": float(round(theta_deg, 4)),
        "parity": int(parity),
        "correlation_score": float(round(correlation, 4)),
        "registration_method": str(method),
        "disagreement_deg": float(round(disagreement_deg, 4)),
        "winning_reason": str(winning_reason),
        "poke_pattern": {str(k): float(v) for k, v in (poke_pattern or DEFAULT_CHIRAL_POKE).items()},
        "status": "calibrated",
    }
    if spatial_details:
        data["spatial_details"] = _to_serializable(spatial_details)
    if modal_details:
        data["modal_details"] = _to_serializable(modal_details)

    with open(p, "w", encoding="utf-8") as f:
        json.dump(_to_serializable(data), f, indent=2)

    # Optional backup in mirror directory if present
    mirror_backup_dir = Path(f"C:/Users/lfast-admin/Documents/mirrors/M{mirror_num}")
    if mirror_backup_dir.exists():
        try:
            with open(mirror_backup_dir / "clocking_calibration.json", "w", encoding="utf-8") as f:
                json.dump(_to_serializable(data), f, indent=2)
        except Exception:
            pass

    return str(p)


def load_clocking_calibration(filepath: Union[str, Path]) -> Optional[Dict[str, Any]]:
    """
    Load clocking calibration metadata from a JSON file.
    Returns None if file does not exist or cannot be parsed.
    """
    p = Path(filepath)
    if not p.exists():
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data
    except Exception as e:
        print(f"[register_clocking Warning] Could not load clocking calibration from {filepath}: {e}")
        return None


def execute_registration_poke(
    sensor: BaseWavefrontSensor,
    driver: BaseMirrorDriver,
    G: np.ndarray,
    poke_pattern: Optional[Dict[int, float]] = None,
    settling_time_s: float = 60.0,
    dry_run: bool = False,
    nominal_clocking_deg: float = 0.0,
    nominal_parity: int = 1,
    method: str = "auto",
    subfolder_base: Optional[Union[str, Path]] = None,
    subfolder_poke: Optional[Union[str, Path]] = None,
    filter_thermal_drift: bool = True,
    primary_tec: int = 1,
    secondary_tec: int = 11,
    primary_current: float = 1.0,
    secondary_current: float = 1.0,
) -> RegistrationResult:
    """
    Execute pre-flight sequential dual-actuator registration (TECs 1 and 11)
    and determine mirror clocking angle and optical parity.

    To eliminate nonlinear superposition errors that occur when multiple TECs are powered
    simultaneously, this routine executes a 5-step sequence:
        0) Take meas_base of unpowered surface (all TECs = 0 A).
        1) Impose current on primary actuator (TEC 1) at 1 A. Wait settling time. Take measurement.
        2) Turn off primary actuator current. Wait settling time for thermal relaxation.
        3) Impose current on secondary actuator (TEC 11) at 1 A. Wait settling time. Take measurement.
        4) Turn off secondary actuator current (safety clamp to 0 A).

    The deflection caused by TEC 1 and TEC 11, evaluated separately, is analyzed using both:
    1. 2D Spatial Centroiding: sub-pixel peak finding of localized actuator bumps with
       low-order polynomial drift subtraction.
    2. Modal Zernike Correlation: correlating differential Zernikes against model response columns.

    Optical parity is evaluated from the relative angular positions of the two actuators.
    The ultimate decision about the mirror rotation is chosen based on the average rotation
    of the algorithm that exhibited the LEAST amount of disagreement between its two actuator predictions.

    Args:
        sensor: Active wavefront sensor.
        driver: Active mirror driver.
        G: Nominal interaction matrix in R^(36x24).
        poke_pattern: Optional dict mapping actuator index to current in Amperes.
                      Defaults to {1: 1.0, 11: 1.0}.
        settling_time_s: Settling soak duration in seconds per step (default 60s).
        dry_run: If True, simulates registration response without physical actuation.
        nominal_clocking_deg: Expected clocking angle for dry-run simulation.
        nominal_parity: Expected parity for dry-run simulation.
        method: Estimation strategy ('auto', '2d_spatial', or 'modal').
                'auto' selects the algorithm with the least actuator disagreement.
        subfolder_base: Optional path to unpowered baseline step folder.
        subfolder_poke: Optional path to poked measurement step folder.
        filter_thermal_drift: If True, fits and removes low-order thermal astigmatism drift.
        primary_tec: Primary actuator index (default 1).
        secondary_tec: Secondary actuator index (default 11).
        primary_current: Primary actuator current in Amperes (default 1.0 A).
        secondary_current: Secondary actuator current in Amperes (default 1.0 A).

    Returns:
        RegistrationResult containing (clocking_angle_deg, parity, score, method, disagreement_deg).
    """
    pattern = poke_pattern or DEFAULT_CHIRAL_POKE
    sorted_tecs = sorted(pattern.keys())
    t1 = sorted_tecs[0] if len(sorted_tecs) >= 1 else primary_tec
    amp1 = float(pattern[t1]) if t1 in pattern else primary_current
    if len(sorted_tecs) >= 2:
        t2 = sorted_tecs[1]
        amp2 = float(pattern[t2])
    else:
        t2 = secondary_tec if secondary_tec != t1 else 11
        amp2 = secondary_current

    mirror_num = getattr(sensor, "mirror_num", "10")

    print("\n" + "=" * 76)
    print(" [register_clocking] Starting Sequential Dual-Actuator Pre-Flight Registration")
    print(f" Actuators: TEC #{t1} ({amp1:+.2f} A) followed by TEC #{t2} ({amp2:+.2f} A)")
    print(f" Settling Soak Time: {settling_time_s:.0f}s per step | Estimator Mode: {method}")
    print("=" * 76)

    # Reference interaction matrix columns
    g_col_1 = G[:, t1 - 1] * float(amp1)
    g_col_2 = G[:, t2 - 1] * float(amp2)

    meas_base: Optional[WavefrontMeasurement] = None
    meas_tec1: Optional[WavefrontMeasurement] = None
    meas_tec2: Optional[WavefrontMeasurement] = None

    delta_map_1: Optional[np.ndarray] = None
    delta_map_2: Optional[np.ndarray] = None
    delta_z_1: Optional[np.ndarray] = None
    delta_z_2: Optional[np.ndarray] = None

    if dry_run:
        print("[register_clocking DRY-RUN] Simulating sequential 5-step registration...")

        # 1. Simulate modal prediction for separate pokes
        u1 = np.zeros(24, dtype=np.float64)
        u1[t1 - 1] = amp1
        z_pred_1 = G @ u1

        u2 = np.zeros(24, dtype=np.float64)
        u2[t2 - 1] = amp2
        z_pred_2 = G @ u2

        R_sim = build_zernike_rotation_matrix(nominal_clocking_deg, nominal_parity, n_modes=36)
        delta_z_1 = R_sim @ z_pred_1
        delta_z_2 = R_sim @ z_pred_2

        # 2. Simulate 2D surface maps for separate pokes
        ny, nx = 500, 500
        y0, x0 = (ny - 1) / 2.0, (nx - 1) / 2.0
        xx, yy = np.meshgrid(np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64))
        r_grid = np.hypot(yy - y0, xx - x0)
        pupil_radius = 245.0
        pupil = r_grid <= pupil_radius

        nom_cfg = get_nominal_actuator_config(mirror_num)
        r_act_px = 220.0
        sigma_px = 14.0

        # Simulate TEC 1 differential surface
        nom_th1 = nom_cfg[t1]["theta"]
        th_rot1 = nominal_parity * nom_th1 + np.radians(nominal_clocking_deg)
        cx1 = x0 + r_act_px * np.cos(th_rot1)
        cy1 = y0 - r_act_px * np.sin(th_rot1)
        bump1 = float(amp1) * 200e-9 * np.exp(-((xx - cx1)**2 + (yy - cy1)**2) / (2.0 * sigma_px**2))

        # Simulate TEC 11 differential surface
        nom_th2 = nom_cfg[t2]["theta"]
        th_rot2 = nominal_parity * nom_th2 + np.radians(nominal_clocking_deg)
        cx2 = x0 + r_act_px * np.cos(th_rot2)
        cy2 = y0 - r_act_px * np.sin(th_rot2)
        bump2 = float(amp2) * 200e-9 * np.exp(-((xx - cx2)**2 + (yy - cy2)**2) / (2.0 * sigma_px**2))

        # Ambient thermal drift (astigmatism + trefoil) across mirror blank
        u_norm = (xx - x0) / pupil_radius
        v_norm = (yy - y0) / pupil_radius
        drift1 = (
            250e-9 * (u_norm**2 - v_norm**2) +
            150e-9 * (2.0 * u_norm * v_norm) +
            80e-9 * (u_norm**3 - 3.0 * u_norm * v_norm**2)
        )
        drift2 = (
            270e-9 * (u_norm**2 - v_norm**2) +
            140e-9 * (2.0 * u_norm * v_norm) +
            75e-9 * (u_norm**3 - 3.0 * u_norm * v_norm**2)
        )
        delta_map_1 = np.where(pupil, bump1 + drift1, np.nan)
        delta_map_2 = np.where(pupil, bump2 + drift2, np.nan)

        # Set mock measurement objects with opd_maps
        meas_base = WavefrontMeasurement(zernikes=np.zeros(36), opd_map=np.where(pupil, 0.0, np.nan))
        meas_tec1 = WavefrontMeasurement(zernikes=delta_z_1, opd_map=delta_map_1)
        meas_tec2 = WavefrontMeasurement(zernikes=delta_z_2, opd_map=delta_map_2)

    else:
        # Hardware 5-step sequence
        try:
            # Step 0: Take meas_base of unpowered surface
            print("[register_clocking] Step 0/4: Acquiring unpowered baseline surface...")
            driver.set_currents(np.zeros(24))
            meas_base = sensor.acquire_wavefront()

            # Step 1: Impose current on TEC 1 at 1A. Wait settling time. Take measurement.
            print(f"[register_clocking] Step 1/4: Commanding TEC #{t1} = {amp1:+.2f} A...")
            u1 = np.zeros(24, dtype=np.float64)
            u1[t1 - 1] = float(amp1)
            driver.set_currents(u1)
            print(f"[register_clocking] Waiting {settling_time_s:.0f}s for TEC #{t1} thermal settling...")
            driver.wait_for_settling(timeout_s=settling_time_s)
            print(f"[register_clocking] Acquiring TEC #{t1} wavefront...")
            meas_tec1 = sensor.acquire_wavefront()

            # Step 2: Reverse TEC 1 current. Wait settling time for thermal relaxation.
            print(f"[register_clocking] Step 2/4: Reversing TEC #{t1} ({-amp1/2:+.2f} A) and cooling down...")
            u1_rev = np.zeros(24, dtype=np.float64)
            u1_rev[t1 - 1] = float(-amp1/2)
            driver.set_currents(u1_rev)
            print(f"[register_clocking] Waiting {settling_time_s:.0f}s for thermal relaxation...")
            driver.wait_for_settling(timeout_s=settling_time_s)

            # Step 3: Impose current on TEC 11 at 1A. Wait settling time. Take measurement.
            print(f"[register_clocking] Step 3/4: Commanding TEC #{t2} = {amp2:+.2f} A...")
            u2 = np.zeros(24, dtype=np.float64)
            u2[t2 - 1] = float(amp2)
            driver.set_currents(u2)
            print(f"[register_clocking] Waiting {settling_time_s:.0f}s for TEC #{t2} thermal settling...")
            driver.wait_for_settling(timeout_s=settling_time_s)
            print(f"[register_clocking] Acquiring TEC #{t2} wavefront...")
            meas_tec2 = sensor.acquire_wavefront()

        finally:
            # Step 4: Turn off TEC 11 currents (safety clamp to 0 A)
            print("[register_clocking] Step 4/4: Turning off all actuator currents (safety clamp)...")
            driver.emergency_stop()

        # Differential modal vectors
        delta_z_1 = meas_tec1.zernikes - meas_base.zernikes
        delta_z_2 = meas_tec2.zernikes - meas_base.zernikes

        # Differential surface maps
        delta_map_1 = extract_differential_surface(
            meas_poke=meas_tec1,
            meas_base=meas_base,
            sensor=sensor,
        )
        delta_map_2 = extract_differential_surface(
            meas_poke=meas_tec2,
            meas_base=meas_base,
            sensor=sensor,
        )

    # -------------------------------------------------------------------------
    # Evaluation 1: 2D Spatial Centroiding on Separate Deflections
    # -------------------------------------------------------------------------
    res_spatial: Optional[SpatialCentroidingResult] = None
    disagreement_spatial = 999.0
    if delta_map_1 is not None and delta_map_2 is not None:
        try:
            res_spatial = estimate_clocking_2d_spatial(
                delta_map_primary=delta_map_1,
                delta_map_secondary=delta_map_2,
                primary_tec=t1,
                secondary_tec=t2,
                mirror_num=mirror_num,
                filter_thermal_drift=filter_thermal_drift,
                poke_pattern={t1: amp1, t2: amp2},
            )
            disagreement_spatial = float(res_spatial.details.get("disagreement_deg", 999.0))
        except Exception as e:
            print(f"[register_clocking Warning] 2D spatial centroiding failed: {e}")

    # -------------------------------------------------------------------------
    # Evaluation 2: Modal Zernike Correlation on Separate Deflections
    # -------------------------------------------------------------------------
    res_modal: Optional[ModalSequentialResult] = None
    disagreement_modal = 999.0
    if delta_z_1 is not None and delta_z_2 is not None:
        try:
            res_modal = correlate_sequential_modal(
                delta_z_1=delta_z_1,
                delta_z_2=delta_z_2,
                g_col_1=g_col_1,
                g_col_2=g_col_2,
                primary_tec=t1,
                secondary_tec=t2,
                mirror_num=mirror_num,
            )
            disagreement_modal = float(res_modal.disagreement_deg)
        except Exception as e:
            print(f"[register_clocking Warning] Modal sequential correlation failed: {e}")

    # Fallback to single-vector modal correlation if sequential modal failed
    if res_modal is None and delta_z_1 is not None:
        try:
            th_m, p_m, c_m = correlate_poke_pattern(delta_z_1, g_col_1)
            res_modal = ModalSequentialResult(
                clocking_angle_deg=th_m,
                parity=p_m,
                correlation=c_m,
                disagreement_deg=999.0,
                theta_1_deg=th_m,
                theta_2_deg=th_m,
                corr_1=c_m,
                corr_2=c_m,
                details={"fallback_single_vector": True},
            )
            disagreement_modal = 999.0
        except Exception:
            pass

    # -------------------------------------------------------------------------
    # Decision Arbiter: Select Winner with Least Disagreement
    # -------------------------------------------------------------------------
    spatial_valid = (res_spatial is not None and res_spatial.confidence > 0.05 and disagreement_spatial < 90.0)
    modal_valid = (res_modal is not None and res_modal.correlation > 0.10 and disagreement_modal < 90.0)

    # Display comparison table
    print("\n" + "=" * 76)
    print("              PRE-FLIGHT CLOCKING REGISTRATION EVALUATION")
    print("=" * 76)
    sp_th1 = f"{res_spatial.details.get('th1_clocking_cand_deg', 0):+.2f} deg" if res_spatial else "N/A"
    sp_th2 = f"{res_spatial.details.get('secondary_clocking_cand_deg', 0):+.2f} deg" if res_spatial else "N/A"
    sp_par = f"{res_spatial.parity:+d}" if res_spatial else "N/A"
    sp_dis = f"{disagreement_spatial:.2f} deg" if res_spatial else "N/A"
    sp_avg = f"{res_spatial.clocking_angle_deg:+.2f} deg" if res_spatial else "N/A"
    sp_sc  = f"{res_spatial.confidence:.3f}" if res_spatial else "N/A"

    mo_th1 = f"{res_modal.theta_1_deg:+.2f} deg" if res_modal else "N/A"
    mo_th2 = f"{res_modal.theta_2_deg:+.2f} deg" if res_modal else "N/A"
    mo_par = f"{res_modal.parity:+d}" if res_modal else "N/A"
    mo_dis = f"{disagreement_modal:.2f} deg" if res_modal else "N/A"
    mo_avg = f"{res_modal.clocking_angle_deg:+.2f} deg" if res_modal else "N/A"
    mo_sc  = f"{res_modal.correlation:.3f}" if res_modal else "N/A"

    print(f" Actuator 1 (TEC #{t1:02d}):   Spatial theta = {sp_th1:<9}  |  Modal theta = {mo_th1:<9}")
    print(f" Actuator 2 (TEC #{t2:02d}):  Spatial theta = {sp_th2:<9}  |  Modal theta = {mo_th2:<9}")
    print(f" Detected Parity:       Spatial Parity = {sp_par:<8}  |  Modal Parity = {mo_par:<8}")
    print(f" Actuator Disagreement: Spatial = {sp_dis:<15}  |  Modal = {mo_dis:<15}")
    print(f" Average Rotation:      Spatial = {sp_avg:<15}  |  Modal = {mo_avg:<15}")
    print(f" Confidence / Metric:   Spatial Conf = {sp_sc:<12}  |  Modal Corr = {mo_sc:<12}")
    print("-" * 76)

    winner = "2d_spatial"
    winning_reason = ""

    if method == "2d_spatial":
        winner = "2d_spatial"
        winning_reason = "Explicit user request (method='2d_spatial')"
    elif method == "modal":
        winner = "modal"
        winning_reason = "Explicit user request (method='modal')"
    else:  # 'auto' -> least disagreement
        if spatial_valid and modal_valid:
            if disagreement_spatial <= disagreement_modal + 0.05:
                winner = "2d_spatial"
                winning_reason = (
                    f"Least disagreement: 2D Spatial ({disagreement_spatial:.2f} deg) <= Modal ({disagreement_modal:.2f} deg)"
                )
            else:
                winner = "modal"
                winning_reason = (
                    f"Least disagreement: Modal ({disagreement_modal:.2f} deg) < 2D Spatial ({disagreement_spatial:.2f} deg)"
                )
        elif spatial_valid:
            winner = "2d_spatial"
            winning_reason = f"Only 2D Spatial valid (Modal disagreement={disagreement_modal:.2f} deg)"
        elif modal_valid:
            winner = "modal"
            winning_reason = f"Only Modal valid (Spatial invalid or unavailable)"
        else:
            winner = "modal"
            winning_reason = "Fallback (both algorithms high disagreement)"

    if winner == "2d_spatial" and res_spatial is not None:
        final_th = res_spatial.clocking_angle_deg
        final_p = res_spatial.parity
        final_score = res_spatial.confidence
        final_dis = disagreement_spatial
    elif res_modal is not None:
        final_th = res_modal.clocking_angle_deg
        final_p = res_modal.parity
        final_score = res_modal.correlation
        final_dis = disagreement_modal
    else:
        final_th = 0.0
        final_p = 1
        final_score = 0.0
        final_dis = 999.0

    print(f" DECISION: Selected [{winner.upper()}] estimator")
    print(f" RATIONALE: {winning_reason}")
    print(f" FINAL:    Clocking Angle = {final_th:+.2f} deg, Parity = {final_p:+d} (Score: {final_score:.3f}, Disagreement: {final_dis:.2f} deg)")
    print("=" * 76 + "\n")

    return RegistrationResult(
        clocking_angle_deg=final_th,
        parity=final_p,
        score=final_score,
        method=winner,
        disagreement_deg=final_dis,
        spatial_details=res_spatial.details if res_spatial else None,
        modal_details=res_modal.details if res_modal else None,
        winning_reason=winning_reason,
    )
