"""
mirror_control/tec/sweep_analysis.py

Comprehensive analysis of TEC linear current sweeps for active primary mirror control.
Evaluates:
1. Baseline-subtracted surface change maps (using average of previous and next unpowered baselines).
2. Linearity, gain slope (um/A), and amplitude of mirror figure changes vs. TEC current.
3. Automated multi-criteria anomaly detection (coverage dropouts, baseline jumps, fit outliers).
4. Symmetricality of TEC response (+I vs. -I, spatial correlation, asymmetry fraction, gain ratio).
5. SVD modal analysis comparing heating, cooling, and unified symmetric influence matrices to
   evaluate the necessity of separate heating/cooling models.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage, optimize, stats

# Ensure mirror_control is on sys.path
MC_ROOT = Path(__file__).resolve().parent.parent
if str(MC_ROOT) not in sys.path:
    sys.path.insert(0, str(MC_ROOT))
if str(MC_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(MC_ROOT.parent))

from interferometer.config import get_mirror_params
from interferometer.data_loader import load_single_surface
from shared.General_zernike_matrix import General_zernike_matrix


# ==============================================================================
# 1. Data Structures & Loader
# ==============================================================================

@dataclass
class StepMetadata:
    step: int
    tec_num: int
    cmd: float
    duration: int
    run_date: str
    folder_path: str
    is_baseline: bool = False

    @classmethod
    def from_step_folder(cls, folder_path: str, run_date: str) -> Optional[StepMetadata]:
        import re
        info_file = os.path.join(folder_path, "step_info.txt")
        if os.path.exists(info_file):
            try:
                with open(info_file, "r", encoding="utf-8", errors="ignore") as f:
                    txt = f.read().strip()
                step_m = re.search(r'step[:\s]+(\d+)', txt, re.I)
                dur_m = re.search(r'duration[:\s]+(\d+)', txt, re.I)
                tec_m = re.search(r'tec[:\s]+(\d+)', txt, re.I)
                cmd_m = re.search(r'command[:\s]+([-\d.]+)', txt, re.I)

                folder_name = Path(folder_path).name
                step = int(step_m.group(1)) if step_m else (int(folder_name) if folder_name.isdigit() else 0)
                duration = int(dur_m.group(1)) if dur_m else 60
                tec_num = int(tec_m.group(1)) if tec_m else 1
                cmd = float(cmd_m.group(1)) if cmd_m else 0.0

                return cls(
                    step=step,
                    tec_num=tec_num,
                    cmd=cmd,
                    duration=duration,
                    run_date=run_date,
                    folder_path=folder_path,
                    is_baseline=(abs(cmd) < 1e-4),
                )
            except Exception as e:
                print(f"[Warning] Could not parse {info_file}: {e}")

        # Fallback: check .h5 filenames in folder
        try:
            h5_files = [f for f in os.listdir(folder_path) if f.endswith(".h5")]
            if h5_files:
                sample_file = h5_files[0]
                sample_file_base = sample_file[:-3] if sample_file.endswith(".h5") else sample_file
                tec_m = re.search(r'tec(\d+)_cmd([-\d.]+)', sample_file_base, re.I)
                folder_name = Path(folder_path).name
                step = int(folder_name) if folder_name.isdigit() else 0
                if tec_m:
                    tec_num = int(tec_m.group(1))
                    cmd_raw = tec_m.group(2).rstrip('._-')
                    if cmd_raw.startswith('-'):
                        cmd = -float(cmd_raw[1:].replace('-', '.'))
                    else:
                        cmd = float(cmd_raw.replace('-', '.'))
                    return cls(
                        step=step,
                        tec_num=tec_num,
                        cmd=cmd,
                        duration=60,
                        run_date=run_date,
                        folder_path=folder_path,
                        is_baseline=(abs(cmd) < 1e-4),
                    )
                else:
                    # Check for baseline / reference step
                    base_patterns = r'(baseline|ref|unpowered|zero|bg)'
                    is_base = bool(re.search(base_patterns, sample_file, re.I) or re.search(base_patterns, folder_name, re.I) or step == 0)
                    step_m = re.search(r'step[_\s]*(\d+)', sample_file, re.I) or re.search(r'step[_\s]*(\d+)', folder_name, re.I)
                    if step_m:
                        step = int(step_m.group(1))
                    return cls(
                        step=step,
                        tec_num=0,
                        cmd=0.0,
                        duration=60,
                        run_date=run_date,
                        folder_path=folder_path,
                        is_baseline=is_base,
                    )
        except Exception:
            pass

        return None


def load_mirror_actuator_config(
    mirror_num: str | int,
    config_dir: str = r"C:\Users\lfast-admin\Documents\LFAST_TEC\PMC_GUI\tables\mirror_configs",
    allow_in_repo_fallback: bool = False,
) -> Dict[int, Dict[str, float]]:
    """
    Load nominal actuator coordinates for the specified mirror.
    Returns dict mapping tec_num -> {"theta": float (rad), "rho": float, "x": float (m), "y": float (m)}.

    Rules:
    - Mirror 9 (N9 / M9): uses primary_mirror/TEC_centroids.csv.
    - All other mirrors: must have M1_N{mirror_num}_Config.csv in config_dir.
      If not present, raises FileNotFoundError and halts execution.
    - If config is present in config_dir, loads it; if opening the external path
      raises PermissionError (e.g. sandbox restriction), falls back to the in-repo replica.
    """
    mirror_str = str(mirror_num).upper().lstrip("MN")

    # 1. Mirror 9
    if mirror_str == "9":
        p1 = MC_ROOT.parent / "primary_mirror" / "TEC_centroids.csv"
        p2 = Path(r"c:\Users\lfast-admin\Documents\git\primary_mirror\TEC_centroids.csv")
        target_path = p1 if p1.exists() else p2
        if not target_path.exists():
            raise FileNotFoundError(f"Primary mirror TEC centroids not found: {target_path}")

        coords: Dict[int, Dict[str, float]] = {}
        with open(target_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                tec_key = next((k for k in row.keys() if "tec" in k.lower()), "TEC #")
                tec_id = int(row[tec_key])
                x_key = next((k for k in row.keys() if "x" in k.lower()), "X (m)")
                y_key = next((k for k in row.keys() if "y" in k.lower()), "Y (m)")
                x = float(row[x_key])
                y = float(row[y_key])
                rho = float(np.hypot(x, y))
                theta = float(np.arctan2(y, x))
                coords[tec_id] = {"theta": theta, "rho": rho, "x": x, "y": y}
        print(f"[ActuatorConfig] Loaded M9 config with {len(coords)} actuators from {target_path}")
        return coords

    # 2. General mirrors (besides N9)
    expected_file = os.path.join(config_dir, f"M1_N{mirror_str}_Config.csv")
    in_repo_file = MC_ROOT / "tec" / "tables" / f"M1_N{mirror_str}_Config.csv"

    # Enforce existence check in PMC_GUI mirror config directory
    if not os.path.exists(expected_file):
        if allow_in_repo_fallback and mirror_str == "10" and in_repo_file.exists():
            print(f"[ActuatorConfig] Note: {expected_file} not found; using in-repo replica {in_repo_file}")
            target_to_read = str(in_repo_file)
        else:
            raise FileNotFoundError(
                f"Mirror config file not found: '{expected_file}'. "
                f"Execution halted: Sweeps for mirror {mirror_str} (non-N9) require a configuration file in '{config_dir}'."
            )
    else:
        # File exists in config_dir; attempt to read, falling back to in-repo replica on PermissionError
        target_to_read = expected_file
        try:
            with open(expected_file, "r", encoding="utf-8") as f:
                f.readline()
        except PermissionError:
            if in_repo_file.exists():
                print(f"[ActuatorConfig] Permission denied for {expected_file}; falling back to in-repo replica {in_repo_file}")
                target_to_read = str(in_repo_file)
            else:
                raise

    coords = {}
    with open(target_to_read, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tec_key = next((k for k in row.keys() if "tec" in k.lower()), "TEC")
            tec_id = int(row[tec_key])
            th_key = next((k for k in row.keys() if "th" in k.lower() or "ang" in k.lower()), "theta")
            theta_raw = float(row[th_key])
            theta = float(np.radians(theta_raw)) if abs(theta_raw) > 2.0 * np.pi else float(theta_raw)
            rho_key = next((k for k in row.keys() if "rho" in k.lower() or "rad" in k.lower()), "rho")
            rho = float(row[rho_key])
            x = rho * np.cos(theta)
            y = rho * np.sin(theta)
            coords[tec_id] = {"theta": theta, "rho": rho, "x": x, "y": y}

    print(f"[ActuatorConfig] Loaded M{mirror_str} config with {len(coords)} actuators from {target_to_read}")
    return coords


def _load_single_step_worker(args: Tuple[str, float, float, Any, bool]) -> Tuple[str, Optional[np.ndarray]]:
    step_folder, clear_outer, clear_inner, Z, recompute = args
    try:
        surf = load_single_surface(
            step_folder,
            filename="averaged_surface.npy",
            clear_outer=clear_outer,
            clear_inner=clear_inner,
            Z=Z,
            recompute=recompute,
            save_png=True,
        )
        return step_folder, surf
    except Exception as e:
        print(f"[Error] Failed to load surface for {step_folder}: {e}")
        return step_folder, None


class LinearSweepLoader:
    """
    Ingests and stitches multiple linear sweep runs (e.g. 20260921 and 20260922),
    resolving step overlaps and loading surface maps.
    """

    def __init__(self, mirror_num: str = "10"):
        self.mirror_num = str(mirror_num)
        self.params = get_mirror_params(self.mirror_num)
        self.clear_outer = self.params["OD"] * 0.47
        self.clear_inner = self.params["ID"]
        self.Z = General_zernike_matrix(44, int(self.clear_outer * 1e6), int(self.clear_inner * 1e6))
        self.steps: Dict[int, StepMetadata] = {}
        self.surfaces: Dict[int, np.ndarray] = {}

    def discover_steps(self, run_dirs: List[Tuple[str, str]]) -> Dict[int, StepMetadata]:
        """
        Scan run directories in order. Later directories in the list override earlier
        directories for overlapping step numbers.
        """
        for run_date, base_path in run_dirs:
            if not os.path.isdir(base_path):
                print(f"[Warning] Run directory not found: {base_path}")
                continue

            # Prioritize folders containing step_info.txt
            step_info_folders = {root for root, dirs, files in os.walk(base_path) if "step_info.txt" in files}
            if step_info_folders:
                step_folders = step_info_folders
            else:
                # Fallback: folders directly containing .h5 files, avoiding nested subfolders
                h5_folders = {root for root, dirs, files in os.walk(base_path) if any(f.endswith(".h5") for f in files)}
                # Filter out descendants if ancestor is in set
                step_folders = {
                    f for f in h5_folders
                    if not any(Path(f) != Path(other) and Path(f).is_relative_to(Path(other)) for other in h5_folders)
                }

            # Sort step folders
            sorted_folders = sorted(list(step_folders), key=lambda p: (int(Path(p).name) if Path(p).name.isdigit() else 999999, p))
            for step_path in sorted_folders:
                meta = StepMetadata.from_step_folder(step_path, run_date)
                if meta is not None:
                    self.steps[meta.step] = meta

        print(f"[LinearSweepLoader] Discovered {len(self.steps)} total stitched steps across {len(run_dirs)} runs.")
        return self.steps

    def load_all_surfaces(
        self,
        parallel: bool = True,
        max_workers: int = 8,
        recompute: bool = False,
    ) -> Dict[int, np.ndarray]:
        """Load or compute averaged_surface.npy for all discovered steps."""
        sorted_steps = sorted(self.steps.keys())
        tasks = [
            (self.steps[s].folder_path, self.clear_outer, self.clear_inner, self.Z, recompute)
            for s in sorted_steps
            if (s not in self.surfaces or recompute)
        ]

        if not tasks:
            return self.surfaces

        print(f"[LinearSweepLoader] Loading surfaces for {len(tasks)} steps (parallel={parallel}, workers={max_workers}, recompute={recompute})...")
        if parallel and len(tasks) > 1:
            workers = min(max_workers, len(tasks), os.cpu_count() or 4)
            with mp.Pool(workers) as pool:
                results = pool.map(_load_single_step_worker, tasks)
        else:
            results = [_load_single_step_worker(t) for t in tasks]

        result_map = {res_folder: surf for res_folder, surf in results if surf is not None}
        for s in sorted_steps:
            folder = self.steps[s].folder_path
            if folder in result_map:
                self.surfaces[s] = result_map[folder]

        print(f"[LinearSweepLoader] Loaded {len(self.surfaces)} total surface maps.")
        return self.surfaces


# ==============================================================================
# 2. Surface Change & Linearity Evaluator (Req 1 & 2)
# ==============================================================================

@dataclass
class TECStepResponse:
    step: int
    tec_num: int
    cmd: float
    prev_baseline_step: int
    next_baseline_step: int
    surface_map: np.ndarray
    baseline_map: np.ndarray
    delta_map: np.ndarray
    local_deflection: float
    pv: float
    rms: float
    valid_pixel_count: int


@dataclass
class TECSweepResult:
    tec_num: int
    commands: np.ndarray
    steps: np.ndarray
    local_deflections: np.ndarray
    pvs: np.ndarray
    rmss: np.ndarray
    responses: List[TECStepResponse]
    # Linearity metrics (Full range)
    gain_slope_full: float
    intercept_full: float
    r2_full: float
    residual_rms_full: float
    # Linearity metrics (Subset [-0.5, 0.5])
    gain_slope_core: float
    intercept_core: float
    r2_core: float
    residual_rms_core: float
    # Centroid coordinate on grid (iy, ix)
    peak_coord: Tuple[int, int]


@dataclass
class RegistrationResult:
    clocking_angle_rad: float
    clocking_angle_deg: float
    parity: int  # +1 or -1
    radial_scale_pixels: float
    circular_variance: float
    inlier_tecs: List[int]
    actuator_centers: Dict[int, Tuple[float, float]]  # empirical (iy, ix)
    registered_coords: Dict[int, Tuple[float, float]]  # nominal registered (iy, ix) on grid


def find_global_rotation(
    responses_by_tec: Dict[int, List[TECStepResponse]],
    nominal_config: Dict[int, Dict[str, float]],
    grid_shape: Tuple[int, int] = (500, 500),
    min_cmd: float = 0.40,
    angle_tolerance_deg: float = 25.0,
) -> RegistrationResult:
    """
    Evaluates mirror clocking angle (Delta theta) and parity (P* = +1 or -1) for every sweep.
    Assumes the mirror was removed and reinstalled under the interferometer with a loose tolerance.
    """
    ny, nx = grid_shape
    y0, x0 = (ny - 1) / 2.0, (nx - 1) / 2.0
    yy, xx = np.ogrid[:ny, :nx]
    pupil_dist = np.hypot(yy - y0, xx - x0)
    valid_pupil = pupil_dist <= 0.98 * (min(ny, nx) / 2.0)

    actuator_centers: Dict[int, Tuple[float, float]] = {}
    empirical_angles: Dict[int, float] = {}
    empirical_radii: Dict[int, float] = {}

    for tec_num, resps in responses_by_tec.items():
        if not resps:
            continue

        # Matched projection across strong commands: sum(cmd * delta)
        strong_resps = [r for r in resps if abs(r.cmd) >= min_cmd]
        if not strong_resps:
            strong_resps = [max(resps, key=lambda r: abs(r.cmd))]

        proj = np.zeros(grid_shape, dtype=np.float64)
        for r in strong_resps:
            d = np.where(np.isfinite(r.delta_map), r.delta_map, 0.0)
            proj += r.cmd * d

        abs_proj = np.abs(proj)
        abs_proj[~valid_pupil] = 0.0
        smoothed = ndimage.gaussian_filter(abs_proj, sigma=2.0)

        iy, ix = np.unravel_index(np.argmax(smoothed), smoothed.shape)
        r_px = float(np.hypot(ix - x0, iy - y0))

        # Check that detected peak is in reasonable actuator ring (80 px <= r <= 265 px)
        if 80.0 <= r_px <= 265.0:
            actuator_centers[tec_num] = (float(iy), float(ix))
            phi = float(np.arctan2(iy - y0, ix - x0))
            empirical_angles[tec_num] = phi
            empirical_radii[tec_num] = r_px

    if len(empirical_angles) < 2:
        print("[Registration] Warning: Fewer than 2 empirical peaks detected. Falling back to default registration.")
        p_star = 1
        angle_rad = 0.0
        rho_grid = 230.0
        circ_var = 0.0
        inliers = list(nominal_config.keys())
    else:
        # Test parities P in {+1, -1}
        variances = {}
        mean_angles = {}
        for p in [+1, -1]:
            diffs = []
            for t, phi in empirical_angles.items():
                if t in nominal_config:
                    nom_th = nominal_config[t]["theta"]
                    diffs.append(phi - p * nom_th)

            diffs_arr = np.array(diffs)
            C = np.sum(np.cos(diffs_arr))
            S = np.sum(np.sin(diffs_arr))
            R = np.hypot(C, S) / len(diffs_arr)
            variances[p] = float(1.0 - R)
            mean_angles[p] = float(np.arctan2(S, C))

        # Select parity minimizing circular variance
        p_star = 1 if variances[1] <= variances[-1] else -1
        circ_var = variances[p_star]
        initial_mean_angle = mean_angles[p_star]

        # Outlier rejection with loose tolerance
        tol_rad = np.radians(angle_tolerance_deg)
        inliers = []
        for t, phi in empirical_angles.items():
            if t in nominal_config:
                nom_th = nominal_config[t]["theta"]
                diff = phi - p_star * nom_th
                res = (diff - initial_mean_angle + np.pi) % (2.0 * np.pi) - np.pi
                if abs(res) <= tol_rad:
                    inliers.append(t)

        if len(inliers) >= 3:
            diffs_inliers = [
                empirical_angles[t] - p_star * nominal_config[t]["theta"]
                for t in inliers
            ]
            C_in = np.sum(np.cos(diffs_inliers))
            S_in = np.sum(np.sin(diffs_inliers))
            angle_rad = float(np.arctan2(S_in, C_in))
            rho_grid = float(np.median([empirical_radii[t] for t in inliers]))
        else:
            angle_rad = initial_mean_angle
            rho_grid = float(np.median(list(empirical_radii.values()))) if empirical_radii else 230.0

    angle_deg = float(np.degrees(angle_rad))
    if p_star == -1:
        print("[Registration] Note: Solved mirror parity is P=-1 (parity inverted).")
    print(f"[Registration] Solved Clocking Angle: {angle_deg:.2f}° ({angle_rad:.4f} rad), Parity: {p_star:+d}, "
          f"Radial Anchor: {rho_grid:.1f} px, Circular Variance: {circ_var:.4f}, Inliers: {len(inliers)}/{len(empirical_angles)}")

    # Compute registered nominal coordinates for all actuators in nominal_config
    registered_coords: Dict[int, Tuple[float, float]] = {}
    mean_nom_rho = float(np.mean([nominal_config[k]["rho"] for k in nominal_config])) if nominal_config else 1.0
    for t, cfg in nominal_config.items():
        nom_th = cfg["theta"]
        th_reg = p_star * nom_th + angle_rad
        scale = (cfg["rho"] / mean_nom_rho) if mean_nom_rho > 0 else 1.0
        r_t = rho_grid * scale
        x_reg = x0 + r_t * np.cos(th_reg)
        y_reg = y0 + r_t * np.sin(th_reg)
        registered_coords[t] = (float(y_reg), float(x_reg))

    return RegistrationResult(
        clocking_angle_rad=angle_rad,
        clocking_angle_deg=angle_deg,
        parity=p_star,
        radial_scale_pixels=rho_grid,
        circular_variance=circ_var,
        inlier_tecs=inliers,
        actuator_centers=actuator_centers,
        registered_coords=registered_coords,
    )


class SweepSurfaceEvaluator:
    """
    Computes baseline-subtracted delta maps, local neighborhood deflections,
    PV/RMS amplitudes, and linearity statistics using centroid-anchored sampling.
    """

    def __init__(self, neighborhood_radius_pixels: int = 15):
        self.radius = neighborhood_radius_pixels

    def evaluate_deltas(
        self,
        steps: Dict[int, StepMetadata],
        surfaces: Dict[int, np.ndarray],
    ) -> Dict[int, List[TECStepResponse]]:
        """
        Evaluate surface delta for every non-zero step with respect to the
        interpolated unpowered baselines: baseline = 0.5 * (prev_zero + next_zero).
        """
        all_baseline_steps = np.array(sorted([s for s, m in steps.items() if m.is_baseline and s in surfaces]))
        if len(all_baseline_steps) == 0:
            raise ValueError("No baseline (cmd=0) steps available for unpowered reference.")

        responses_by_tec: Dict[int, List[TECStepResponse]] = {t: [] for t in range(1, 25)}

        for s, meta in sorted(steps.items()):
            if meta.is_baseline or s not in surfaces:
                continue

            # Find previous and subsequent unpowered baseline steps
            prev_cand = all_baseline_steps[all_baseline_steps < s]
            next_cand = all_baseline_steps[all_baseline_steps > s]

            prev_b = int(np.max(prev_cand)) if len(prev_cand) > 0 else int(next_cand[0])
            next_b = int(np.min(next_cand)) if len(next_cand) > 0 else int(prev_cand[-1])

            prev_surf = surfaces[prev_b]
            next_surf = surfaces[next_b]

            # Interpolate unpowered reference baseline
            if prev_b != next_b:
                baseline = np.nanmean([prev_surf, next_surf], axis=0)
            else:
                baseline = prev_surf

            surf = surfaces[s]
            delta = surf - baseline

            # Valid pixel count
            valid_count = int(np.sum(np.isfinite(delta)))
            pv = float(np.nanmax(delta) - np.nanmin(delta)) if valid_count > 0 else 0.0
            rms = float(np.sqrt(np.nanmean(delta**2))) if valid_count > 0 else 0.0

            resp = TECStepResponse(
                step=s,
                tec_num=meta.tec_num,
                cmd=meta.cmd,
                prev_baseline_step=prev_b,
                next_baseline_step=next_b,
                surface_map=surf,
                baseline_map=baseline,
                delta_map=delta,
                local_deflection=0.0,
                pv=pv,
                rms=rms,
                valid_pixel_count=valid_count,
            )
            responses_by_tec[meta.tec_num].append(resp)

        return responses_by_tec

    def analyze_tec_sweeps(
        self,
        responses_by_tec: Dict[int, List[TECStepResponse]],
        registration: Optional[RegistrationResult] = None,
    ) -> Dict[int, TECSweepResult]:
        """
        Locate peak deformation coordinate per TEC, compute local deflection,
        and perform linear regressions using registered actuator coordinates.
        """
        sweep_results: Dict[int, TECSweepResult] = {}

        for tec_num, resps in responses_by_tec.items():
            if not resps:
                continue

            max_cmd_resp = max(resps, key=lambda r: abs(r.cmd))
            d_map = max_cmd_resp.delta_map
            ny, nx = d_map.shape

            # Centroid-anchored sampling around registered coordinates (replaces lines 312-324)
            if registration is not None and tec_num in registration.registered_coords:
                reg_y, reg_x = registration.registered_coords[tec_num]
                iy, ix = int(round(reg_y)), int(round(reg_x))
            else:
                abs_d = np.abs(d_map)
                abs_d[~np.isfinite(abs_d)] = 0.0
                iy, ix = np.unravel_index(np.argmax(abs_d), abs_d.shape)

            # Circular neighborhood mask around registered coordinates
            yy, xx = np.ogrid[:ny, :nx]
            dist_sq = (yy - iy) ** 2 + (xx - ix) ** 2
            mask = dist_sq <= self.radius**2

            cmds = []
            steps_list = []
            local_defls = []
            pvs = []
            rmss = []

            for r in resps:
                vals = r.delta_map[mask]
                finite_vals = vals[np.isfinite(vals)]
                local_val = float(np.mean(finite_vals)) if len(finite_vals) > 0 else 0.0
                r.local_deflection = local_val
                cmds.append(r.cmd)
                steps_list.append(r.step)
                local_defls.append(local_val)
                pvs.append(r.pv)
                rmss.append(r.rms)

            cmds_arr = np.array(cmds)
            defls_arr = np.array(local_defls)

            # Full range linear regression
            slope_f, int_f, r2_f, res_rms_f = self._fit_line(cmds_arr, defls_arr)

            # Core range linear regression (abs(cmd) <= 0.5)
            core_mask = np.abs(cmds_arr) <= 0.51
            if np.sum(core_mask) >= 3:
                slope_c, int_c, r2_c, res_rms_c = self._fit_line(cmds_arr[core_mask], defls_arr[core_mask])
            else:
                slope_c, int_c, r2_c, res_rms_c = slope_f, int_f, r2_f, res_rms_f

            sweep_results[tec_num] = TECSweepResult(
                tec_num=tec_num,
                commands=cmds_arr,
                steps=np.array(steps_list),
                local_deflections=defls_arr,
                pvs=np.array(pvs),
                rmss=np.array(rmss),
                responses=resps,
                gain_slope_full=slope_f,
                intercept_full=int_f,
                r2_full=r2_f,
                residual_rms_full=res_rms_f,
                gain_slope_core=slope_c,
                intercept_core=int_c,
                r2_core=r2_c,
                residual_rms_core=res_rms_c,
                peak_coord=(int(iy), int(ix)),
            )

        return sweep_results

    @staticmethod
    def _fit_line(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float]:
        valid = np.isfinite(x) & np.isfinite(y)
        if np.sum(valid) < 2:
            return 0.0, 0.0, 0.0, 0.0
        x_clean = x[valid]
        y_clean = y[valid]
        try:
            slope, intercept, r_val, _, _ = stats.linregress(x_clean, y_clean)
            r2 = float(r_val**2) if np.isfinite(r_val) else 0.0
            residuals = y_clean - (slope * x_clean + intercept)
            res_rms = float(np.sqrt(np.mean(residuals**2)))
            return float(slope), float(intercept), r2, res_rms
        except Exception:
            return 0.0, 0.0, 0.0, 0.0


# ==============================================================================
# 3. Anomaly Detection (Req 3)
# ==============================================================================

@dataclass
class AnomalyRecord:
    step: int
    tec_num: int
    cmd: float
    category: str
    description: str
    metric_value: float
    threshold: float
    is_severe: bool = False


class SweepAnomalyDetector:
    """
    Detects erroneous data points across four independent criteria:
    1. Low interferometric valid pixel coverage (< 90% median coverage).
    2. Baseline drift jumps between consecutive unpowered maps.
    3. Severe linear regression outliers (> 3 * residual standard deviation).
    4. Centroid spatial displacement (> 30 mm displacement within local 50 mm window,
       gated to |I| >= 0.40 A).
    """

    def __init__(
        self,
        coverage_fraction_threshold: float = 0.90,
        residual_sigma_threshold: float = 3.0,
        baseline_drift_jump_sigma: float = 3.0,
        spatial_displacement_threshold_mm: float = 30.0,
        local_search_radius_mm: float = 50.0,
        min_eval_cmd: float = 0.40,
        mm_per_pixel: float = 1.4325,
    ):
        self.cov_thresh = coverage_fraction_threshold
        self.res_sigma = residual_sigma_threshold
        self.base_jump_sigma = baseline_drift_jump_sigma
        self.spatial_thresh_mm = spatial_displacement_threshold_mm
        self.local_radius_mm = local_search_radius_mm
        self.min_eval_cmd = min_eval_cmd
        self.mm_per_pixel = mm_per_pixel

    def detect_anomalies(
        self,
        sweep_results: Dict[int, TECSweepResult],
        steps: Dict[int, StepMetadata],
        surfaces: Dict[int, np.ndarray],
        registration: Optional[RegistrationResult] = None,
    ) -> List[AnomalyRecord]:
        anomalies: List[AnomalyRecord] = []

        # 1. Pixel coverage check
        all_counts = [r.valid_pixel_count for res in sweep_results.values() for r in res.responses]
        median_cov = float(np.median(all_counts)) if all_counts else 1.0

        for res in sweep_results.values():
            for r in res.responses:
                if r.valid_pixel_count < self.cov_thresh * median_cov:
                    anomalies.append(
                        AnomalyRecord(
                            step=r.step,
                            tec_num=r.tec_num,
                            cmd=r.cmd,
                            category="LOW_COVERAGE",
                            description=f"Valid pixel count ({r.valid_pixel_count}) < {self.cov_thresh*100:.0f}% median ({median_cov:.0f})",
                            metric_value=float(r.valid_pixel_count),
                            threshold=float(self.cov_thresh * median_cov),
                            is_severe=(r.valid_pixel_count < 0.75 * median_cov),
                        )
                    )

        # 2. Linear fit residual outlier check
        for res in sweep_results.values():
            pred = res.gain_slope_full * res.commands + res.intercept_full
            residuals = np.abs(res.local_deflections - pred)
            std_res = float(np.std(residuals))
            if std_res > 1e-6:
                for idx, r in enumerate(res.responses):
                    if residuals[idx] > self.res_sigma * std_res:
                        anomalies.append(
                            AnomalyRecord(
                                step=r.step,
                                tec_num=r.tec_num,
                                cmd=r.cmd,
                                category="FIT_OUTLIER",
                                description=f"Residual {residuals[idx]:.3f} um exceeds {self.res_sigma}*sigma ({self.res_sigma*std_res:.3f} um)",
                                metric_value=float(residuals[idx]),
                                threshold=float(self.res_sigma * std_res),
                                is_severe=(residuals[idx] > 5.0 * std_res),
                            )
                        )

        # 3. Baseline drift jump check
        baselines = sorted([s for s, m in steps.items() if m.is_baseline and s in surfaces])
        if len(baselines) >= 3:
            drift_rmss = []
            for i in range(len(baselines) - 1):
                diff = surfaces[baselines[i + 1]] - surfaces[baselines[i]]
                drift_rmss.append(float(np.sqrt(np.nanmean(diff**2))))
            med_drift = float(np.median(drift_rmss))
            std_drift = float(np.std(drift_rmss))
            for i, d_rms in enumerate(drift_rmss):
                if d_rms > med_drift + self.base_jump_sigma * std_drift:
                    b_step = baselines[i + 1]
                    anomalies.append(
                        AnomalyRecord(
                            step=b_step,
                            tec_num=steps[b_step].tec_num,
                            cmd=0.0,
                            category="BASELINE_JUMP",
                            description=f"Baseline drift RMS {d_rms:.3f} um exceeds {self.base_jump_sigma}*sigma ({med_drift + self.base_jump_sigma*std_drift:.3f} um)",
                            metric_value=d_rms,
                            threshold=med_drift + self.base_jump_sigma * std_drift,
                            is_severe=(d_rms > med_drift + 5.0 * std_drift),
                        )
                    )

        # 4. Centroid spatial displacement check (Criterion 4)
        local_rad_px = self.local_radius_mm / self.mm_per_pixel
        for t, res in sweep_results.items():
            if registration is not None and t in registration.registered_coords:
                anchor_y, anchor_x = registration.registered_coords[t]
            else:
                anchor_y, anchor_x = float(res.peak_coord[0]), float(res.peak_coord[1])

            if not res.responses:
                continue
            sample_shape = res.responses[0].delta_map.shape
            ny, nx = sample_shape
            yy, xx = np.ogrid[:ny, :nx]
            dist_anchor_px = np.hypot(yy - anchor_y, xx - anchor_x)
            local_mask = dist_anchor_px <= local_rad_px

            for r in res.responses:
                # Gated to |cmd| >= min_eval_cmd (0.40 A)
                if abs(r.cmd) < self.min_eval_cmd:
                    continue

                d_map = r.delta_map
                abs_d = np.abs(d_map)
                abs_d[~np.isfinite(abs_d)] = 0.0

                local_abs = np.where(local_mask, abs_d, 0.0)
                local_peak_val = float(np.nanmax(local_abs)) if np.any(local_mask) else 0.0
                if local_peak_val <= 1e-9:
                    anomalies.append(
                        AnomalyRecord(
                            step=r.step,
                            tec_num=r.tec_num,
                            cmd=r.cmd,
                            category="SPATIAL_DISPLACEMENT",
                            description=f"No local deflection detected at registered anchor under {r.cmd:.2f} A actuation",
                            metric_value=0.0,
                            threshold=self.spatial_thresh_mm,
                            is_severe=True,
                        )
                    )
                    continue

                loc_y, loc_x = np.unravel_index(np.argmax(local_abs), local_abs.shape)
                disp_px = float(np.hypot(loc_x - anchor_x, loc_y - anchor_y))
                disp_mm = float(disp_px * self.mm_per_pixel)

                if disp_mm > self.spatial_thresh_mm:
                    anomalies.append(
                        AnomalyRecord(
                            step=r.step,
                            tec_num=r.tec_num,
                            cmd=r.cmd,
                            category="SPATIAL_DISPLACEMENT",
                            description=f"Local peak displacement ({disp_mm:.1f} mm) exceeds {self.spatial_thresh_mm:.1f} mm threshold",
                            metric_value=disp_mm,
                            threshold=self.spatial_thresh_mm,
                            is_severe=(disp_mm > 1.5 * self.spatial_thresh_mm),
                        )
                    )
                else:
                    global_peak_val = float(np.nanmax(abs_d))
                    if global_peak_val > 2.0 * local_peak_val:
                        anomalies.append(
                            AnomalyRecord(
                                step=r.step,
                                tec_num=r.tec_num,
                                cmd=r.cmd,
                                category="SPATIAL_DISPLACEMENT",
                                description=f"Global peak ({global_peak_val:.2f} um) dominates local response ({local_peak_val:.2f} um) by >2x",
                                metric_value=float(global_peak_val / local_peak_val),
                                threshold=2.0,
                                is_severe=True,
                            )
                        )

        anomalies.sort(key=lambda a: a.step)
        print(f"[SweepAnomalyDetector] Detected {len(anomalies)} anomalies across all criteria.")
        return anomalies


# ==============================================================================
# 4. Symmetricality & SVD Modal Evaluator (Req 4 & 5)
# ==============================================================================

@dataclass
class TECSymmetryMetrics:
    tec_num: int
    paired_commands: np.ndarray
    spatial_correlations: np.ndarray
    asymmetry_fractions: np.ndarray
    amplitude_ratios: np.ndarray
    mean_spatial_correlation: float
    mean_asymmetry_fraction: float
    gain_ratio_slopes: float  # |slope_pos| / |slope_neg|


@dataclass
class SVDComparisonResult:
    singular_values_heat: np.ndarray
    singular_values_cool: np.ndarray
    singular_values_sym: np.ndarray
    condition_number_heat: float
    condition_number_cool: float
    condition_number_sym: float
    modal_cross_correlation: np.ndarray  # U_sym.T @ U_heat
    reconstruction_fidelity_error: float
    projected_degradation_pct: float


class TECSymmetryEvaluator:
    """
    Evaluates symmetricality of TEC response (+I vs. -I) and compares
    SVD modal properties of separate heating/cooling vs. unified symmetric matrices.
    """

    def evaluate_symmetry(self, sweep_results: Dict[int, TECSweepResult]) -> Dict[int, TECSymmetryMetrics]:
        symmetry_by_tec: Dict[int, TECSymmetryMetrics] = {}

        for tec_num, res in sweep_results.items():
            cmd_to_resp = {round(r.cmd, 2): r for r in res.responses}
            paired_cmds = []
            corrs = []
            asym_fracs = []
            amp_ratios = []

            pos_cmds = sorted([c for c in cmd_to_resp.keys() if c > 0.05])
            for pc in pos_cmds:
                nc = round(-pc, 2)
                if nc in cmd_to_resp:
                    d_pos = cmd_to_resp[pc].delta_map
                    d_neg = cmd_to_resp[nc].delta_map

                    valid = np.isfinite(d_pos) & np.isfinite(d_neg)
                    if np.sum(valid) < 100:
                        continue

                    v_pos = d_pos[valid]
                    v_neg = d_neg[valid]

                    # 1. Spatial correlation between Delta+ and -Delta-
                    norm_pos = np.linalg.norm(v_pos)
                    norm_neg = np.linalg.norm(v_neg)
                    if norm_pos > 1e-9 and norm_neg > 1e-9:
                        corr = float(np.dot(v_pos, -v_neg) / (norm_pos * norm_neg))
                    else:
                        corr = 1.0

                    # 2. Asymmetry fraction RMS(Delta+ + Delta-) / [RMS(Delta+) + RMS(Delta-)]
                    sum_rms = float(np.sqrt(np.mean((v_pos + v_neg) ** 2)))
                    diff_denom = float(np.sqrt(np.mean(v_pos**2)) + np.sqrt(np.mean(v_neg**2)))
                    asym_frac = sum_rms / diff_denom if diff_denom > 1e-9 else 0.0

                    # 3. Local amplitude ratio
                    l_pos = abs(cmd_to_resp[pc].local_deflection)
                    l_neg = abs(cmd_to_resp[nc].local_deflection)
                    amp_ratio = l_pos / l_neg if l_neg > 1e-9 else 1.0

                    paired_cmds.append(pc)
                    corrs.append(corr)
                    asym_fracs.append(asym_frac)
                    amp_ratios.append(amp_ratio)

            # Slope gain ratio |slope(+)| / |slope(-)|
            pos_mask = res.commands > 0.05
            neg_mask = res.commands < -0.05
            if np.sum(pos_mask) >= 2 and np.sum(neg_mask) >= 2:
                s_pos = float(np.polyfit(res.commands[pos_mask], res.local_deflections[pos_mask], 1)[0])
                s_neg = float(np.polyfit(res.commands[neg_mask], res.local_deflections[neg_mask], 1)[0])
                gain_ratio = abs(s_pos / s_neg) if abs(s_neg) > 1e-6 else 1.0
            else:
                gain_ratio = 1.0

            symmetry_by_tec[tec_num] = TECSymmetryMetrics(
                tec_num=tec_num,
                paired_commands=np.array(paired_cmds),
                spatial_correlations=np.array(corrs),
                asymmetry_fractions=np.array(asym_fracs),
                amplitude_ratios=np.array(amp_ratios),
                mean_spatial_correlation=float(np.mean(corrs)) if corrs else 1.0,
                mean_asymmetry_fraction=float(np.mean(asym_fracs)) if asym_fracs else 0.0,
                gain_ratio_slopes=gain_ratio,
            )

        return symmetry_by_tec

    def evaluate_svd_modal_comparison(
        self,
        sweep_results: Dict[int, TECSweepResult],
        nominal_current: float = 1.0,
    ) -> SVDComparisonResult:
        """
        Assemble heating (+1.0A) and cooling (-1.0A) influence function matrices,
        compute symmetric matrix A_sym = 0.5 * (A_heat - A_cool), and perform SVD modal analysis.
        """
        tecs = sorted(sweep_results.keys())
        n_tecs = len(tecs)

        # Identify valid pixel mask across all available max-command maps
        sample_map = sweep_results[tecs[0]].responses[0].delta_map
        valid_mask = np.ones(sample_map.shape, dtype=bool)

        heat_maps: Dict[int, np.ndarray] = {}
        cool_maps: Dict[int, np.ndarray] = {}

        for t in tecs:
            res = sweep_results[t]
            cmd_map = {round(r.cmd, 2): r.delta_map for r in res.responses}

            # Find closest positive and negative commands near nominal_current
            pos_avail = [c for c in cmd_map.keys() if c > 0.05]
            neg_avail = [c for c in cmd_map.keys() if c < -0.05]

            best_p = max(pos_avail, key=lambda c: (c == nominal_current, c)) if pos_avail else None
            best_n = min(neg_avail, key=lambda c: (c == -nominal_current, c)) if neg_avail else None

            if best_p is not None:
                # Normalize to unit 1.0A
                h_map = cmd_map[best_p] / best_p
                heat_maps[t] = h_map
                valid_mask &= np.isfinite(h_map)
            if best_n is not None:
                # Normalize to unit -1.0A
                c_map = cmd_map[best_n] / abs(best_n)
                cool_maps[t] = c_map
                valid_mask &= np.isfinite(c_map)

        valid_idx = np.where(valid_mask)
        n_pixels = len(valid_idx[0])

        A_heat = np.zeros((n_pixels, n_tecs), dtype=np.float64)
        A_cool = np.zeros((n_pixels, n_tecs), dtype=np.float64)

        for col, t in enumerate(tecs):
            if t in heat_maps:
                A_heat[:, col] = heat_maps[t][valid_idx]
            if t in cool_maps:
                # Cooling response to positive convention: opposite sign
                A_cool[:, col] = -cool_maps[t][valid_idx]

        # Unified symmetric matrix: A_sym = (A_heat + A_cool_flipped) / 2
        A_sym = 0.5 * (A_heat + A_cool)

        # Compute SVD: A = U @ diag(S) @ Vt
        U_h, S_h, _ = np.linalg.svd(A_heat, full_matrices=False)
        U_c, S_c, _ = np.linalg.svd(A_cool, full_matrices=False)
        U_s, S_s, _ = np.linalg.svd(A_sym, full_matrices=False)

        cond_h = float(S_h[0] / S_h[-1]) if (len(S_h) > 0 and S_h[-1] > 0) else np.inf
        cond_c = float(S_c[0] / S_c[-1]) if (len(S_c) > 0 and S_c[-1] > 0) else np.inf
        cond_s = float(S_s[0] / S_s[-1]) if (len(S_s) > 0 and S_s[-1] > 0) else np.inf

        # Cross-correlation between symmetric and heating modes
        modal_cross = np.abs(U_s.T @ U_h)

        # Expected model degradation / forward reconstruction error
        # Normalized difference norm ||A_heat - A_sym||_F / ||A_heat||_F
        norm_h = np.linalg.norm(A_heat)
        reconstruction_error = float(np.linalg.norm(A_heat - A_sym) / norm_h) if norm_h > 0 else 0.0
        degradation_pct = reconstruction_error * 100.0

        return SVDComparisonResult(
            singular_values_heat=S_h,
            singular_values_cool=S_c,
            singular_values_sym=S_s,
            condition_number_heat=cond_h,
            condition_number_cool=cond_c,
            condition_number_sym=cond_s,
            modal_cross_correlation=modal_cross,
            reconstruction_fidelity_error=reconstruction_error,
            projected_degradation_pct=degradation_pct,
        )


# ==============================================================================
# 5. Diagnostic Plotting & Export
# ==============================================================================

def plot_deflection_linearity(
    sweep_results: Dict[int, TECSweepResult],
    anomalies: List[AnomalyRecord],
    output_path: str,
):
    """Plot 24-panel subplots of local deflection vs. TEC current with linear fits."""
    fig, axes = plt.subplots(4, 6, figsize=(22, 14), sharex=True, sharey=True)
    axes = axes.flatten()

    outlier_steps = {a.step for a in anomalies if a.category == "FIT_OUTLIER"}

    for idx, tec_num in enumerate(range(1, 25)):
        ax = axes[idx]
        if tec_num not in sweep_results:
            ax.set_title(f"TEC {tec_num} (No data)")
            continue

        res = sweep_results[tec_num]
        x = res.commands
        y = res.local_deflections
        s_nums = res.steps

        # Plot data points
        ax.plot(x, y, "o", color="#1f77b4", label="Measurements", markersize=5)

        # Flag outliers
        out_mask = np.isin(s_nums, list(outlier_steps))
        if np.any(out_mask):
            ax.plot(x[out_mask], y[out_mask], "rx", markersize=9, markeredgewidth=2, label="Anomaly")

        # Plot linear fit
        x_fit = np.linspace(-1.0, 1.0, 50)
        y_fit = res.gain_slope_full * x_fit + res.intercept_full
        ax.plot(x_fit, y_fit, "--", color="#ff7f0e", label=f"Fit (R²={res.r2_full:.2f})")

        ax.set_title(f"TEC {tec_num}: {res.gain_slope_full:.2f} μm/A", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.6)
        if idx % 6 == 0:
            ax.set_ylabel("Deflection (μm)")
        if idx >= 18:
            ax.set_xlabel("Current (A)")

    fig.suptitle("M10 Primary Mirror: TEC Deflection vs. Current Linear Sweeps", fontsize=16, y=0.995)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[Plotting] Saved deflection linearity curves to {output_path}")


def plot_symmetry_maps(
    sweep_results: Dict[int, TECSweepResult],
    sample_tecs: List[int],
    output_path: str,
):
    """Plot spatial symmetry maps: Delta(+1A), -Delta(-1A), and Sum(Asymmetry) for sample TECs."""
    n_samples = len(sample_tecs)
    fig, axes = plt.subplots(n_samples, 3, figsize=(15, 4.5 * n_samples))
    if n_samples == 1:
        axes = np.expand_dims(axes, 0)

    for i, t in enumerate(sample_tecs):
        res = sweep_results.get(t)
        if res is None:
            continue
        cmd_dict = {round(r.cmd, 1): r.delta_map for r in res.responses}
        d_pos = cmd_dict.get(1.0, np.zeros((500, 500)))
        d_neg = cmd_dict.get(-1.0, np.zeros((500, 500)))

        vmax = max(np.nanmax(np.abs(d_pos)), np.nanmax(np.abs(d_neg)), 1.0)

        # Plot Delta(+1.0A)
        im0 = axes[i, 0].imshow(d_pos, cmap="coolwarm", vmin=-vmax, vmax=vmax, origin="lower")
        axes[i, 0].set_title(f"TEC {t}: +1.0A (Heating)")
        fig.colorbar(im0, ax=axes[i, 0], fraction=0.046, pad=0.04)

        # Plot -Delta(-1.0A)
        im1 = axes[i, 1].imshow(-d_neg, cmap="coolwarm", vmin=-vmax, vmax=vmax, origin="lower")
        axes[i, 1].set_title(f"TEC {t}: -(-1.0A Cooling) Inverted")
        fig.colorbar(im1, ax=axes[i, 1], fraction=0.046, pad=0.04)

        # Plot Asymmetry Sum: Delta(+1.0A) + Delta(-1.0A)
        diff = d_pos + d_neg
        im2 = axes[i, 2].imshow(diff, cmap="coolwarm", vmin=-vmax * 0.5, vmax=vmax * 0.5, origin="lower")
        axes[i, 2].set_title(f"TEC {t}: Asymmetry [Δ+ + Δ-]")
        fig.colorbar(im2, ax=axes[i, 2], fraction=0.046, pad=0.04)

    plt.suptitle("M10 TEC Response Symmetricality: Spatial Comparison at ±1.0A", fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[Plotting] Saved spatial symmetry maps to {output_path}")


def plot_svd_modal_comparison(
    svd_res: SVDComparisonResult,
    output_path: str,
):
    """Plot singular value spectra and modal cross-correlation matrix."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    modes = np.arange(1, len(svd_res.singular_values_heat) + 1)
    ax1.semilogy(modes, svd_res.singular_values_heat, "o-", label=f"Heating (+1A), Cond={svd_res.condition_number_heat:.1f}")
    ax1.semilogy(modes, svd_res.singular_values_cool, "s-", label=f"Cooling (-1A), Cond={svd_res.condition_number_cool:.1f}")
    ax1.semilogy(modes, svd_res.singular_values_sym, "^--", label=f"Symmetric Unified, Cond={svd_res.condition_number_sym:.1f}")
    ax1.set_xlabel("Mode Index")
    ax1.set_ylabel("Singular Value (Power / Efficiency)")
    ax1.set_title("Singular Value Falloff: Heating vs. Cooling vs. Symmetric")
    ax1.grid(True, which="both", linestyle=":", alpha=0.6)
    ax1.legend()

    # Modal cross-correlation matrix
    im = ax2.imshow(svd_res.modal_cross_correlation, cmap="viridis", vmin=0, vmax=1)
    ax2.set_xlabel("Heating SVD Mode Index")
    ax2.set_ylabel("Symmetric SVD Mode Index")
    ax2.set_title("Modal Overlap Matrix ($|U_{sym}^T U_{heat}|$)")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    plt.suptitle(
        f"SVD Influence Function Modal Analysis (Model Mismatch Degradation = {svd_res.projected_degradation_pct:.2f}%)",
        fontsize=14,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[Plotting] Saved SVD comparison figure to {output_path}")


def export_analysis_reports(
    sweep_results: Dict[int, TECSweepResult],
    symmetry_by_tec: Dict[int, TECSymmetryMetrics],
    anomalies: List[AnomalyRecord],
    svd_res: SVDComparisonResult,
    output_dir: str,
    registration: Optional[RegistrationResult] = None,
    mirror_num: str = "10",
    dataset_label: str = "",
):
    """Export summary metrics table in CSV and markdown report."""
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, f"m{mirror_num}_tec_sweep_summary.csv")
    md_path = os.path.join(output_dir, f"m{mirror_num}_tec_sweep_report.md")

    # 1. CSV Table
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "TEC",
            "Gain_Slope_Full_um_per_A",
            "R2_Full",
            "Residual_RMS_Full_um",
            "Gain_Slope_Core_um_per_A",
            "R2_Core",
            "Spatial_Corr_Plus_Minus",
            "Asymmetry_Fraction",
            "Slope_Gain_Ratio",
            "Anomalies_Count",
        ])
        for t in sorted(sweep_results.keys()):
            res = sweep_results[t]
            sym = symmetry_by_tec.get(t)
            anom_cnt = sum(1 for a in anomalies if a.tec_num == t)
            writer.writerow([
                t,
                f"{res.gain_slope_full:.4f}",
                f"{res.r2_full:.4f}",
                f"{res.residual_rms_full:.4f}",
                f"{res.gain_slope_core:.4f}",
                f"{res.r2_core:.4f}",
                f"{sym.mean_spatial_correlation:.4f}" if sym else "N/A",
                f"{sym.mean_asymmetry_fraction:.4f}" if sym else "N/A",
                f"{sym.gain_ratio_slopes:.4f}" if sym else "N/A",
                anom_cnt,
            ])

    # 2. Markdown Report
    mean_r2 = np.mean([r.r2_full for r in sweep_results.values()]) if sweep_results else 0.0
    mean_gain = np.mean([r.gain_slope_full for r in sweep_results.values()]) if sweep_results else 0.0
    mean_corr = np.mean([s.mean_spatial_correlation for s in symmetry_by_tec.values()]) if symmetry_by_tec else 1.0
    mean_asym = np.mean([s.mean_asymmetry_fraction for s in symmetry_by_tec.values()]) if symmetry_by_tec else 0.0

    clocking_info = ""
    if registration is not None:
        clocking_info = fr"""
- **Evaluated Clocking Angle ($\Delta\theta$)**: **{registration.clocking_angle_deg:.2f}°** ({registration.clocking_angle_rad:.4f} rad)
- **Evaluated Mirror Parity ($P^*$)**: **{registration.parity:+d}** (Circular Variance $V = {registration.circular_variance:.4f}$)
- **Radial Grid Scale ($\rho_{{\text{{grid}}}}$)**: **{registration.radial_scale_pixels:.1f} px**
"""

    report = f"""# M{mirror_num} Primary Mirror: TEC Linear Current Sweep Analysis Report

**Analysis Dataset**: {dataset_label or 'Linear Sweep'}  
**Mirror Geometry**: M{mirror_num} Primary Mirror  
{clocking_info}
---

## 1. Executive Summary & Findings

1. **Figure Change & Linearity**:
   - The TEC actuators display linearity with an average $R^2$ of **{mean_r2:.3f}** across channels.
   - The mean actuator gain slope is **{mean_gain:.3f} $\\mu\\text{{m}}/\\text{{A}}$**.
   - Deflection response follows the thermoelastic bending moment equation with centroid-anchored sampling.

2. **Erroneous Data Points (Anomalies)**:
   - A total of **{len(anomalies)} anomalies** were detected ({sum(1 for a in anomalies if a.is_severe)} severe).
   - Anomaly breakdown:
     - **Low Coverage**: {sum(1 for a in anomalies if a.category == "LOW_COVERAGE")} steps
     - **Fit Outliers (>3σ)**: {sum(1 for a in anomalies if a.category == "FIT_OUTLIER")} steps
     - **Baseline Drift Jumps**: {sum(1 for a in anomalies if a.category == "BASELINE_JUMP")} steps
     - **Spatial Displacement**: {sum(1 for a in anomalies if a.category == "SPATIAL_DISPLACEMENT")} steps

3. **Symmetricality (+I vs. -I)**:
   - Mean spatial shape correlation between $\\Delta_+$ and $-\\Delta_-$: **{mean_corr:.3f}**.
   - Mean asymmetry fraction $\\frac{{\\text{{RMS}}(\\Delta_+ + \\Delta_-)}}{{\\text{{RMS}}(\\Delta_+) + \\text{{RMS}}(\\Delta_-)}}$: **{mean_asym:.3f}**.

4. **SVD Influence Function Modal Analysis**:
   - SVD modal comparison between separate heating/cooling and unified symmetric matrices shows an expected model mismatch error of **{svd_res.projected_degradation_pct:.2f}%**.

---

## 2. Quantitative Summary Table

| TEC # | Gain (μm/A) | Full $R^2$ | Core $R^2$ | Spatial Corr | Asym Fraction | Anomalies |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
"""
    for t in sorted(sweep_results.keys()):
        res = sweep_results[t]
        sym = symmetry_by_tec.get(t)
        anom_cnt = sum(1 for a in anomalies if a.tec_num == t)
        report += (
            f"| {t} | {res.gain_slope_full:.2f} | {res.r2_full:.3f} | {res.r2_core:.3f} | "
            f"{sym.mean_spatial_correlation:.3f} | {sym.mean_asymmetry_fraction:.3f} | {anom_cnt} |\n"
        )

    report += """
---

## 3. Flagged Anomalies Detail Table

| Step | TEC | Current (A) | Category | Description | Severity |
|:---:|:---:|:---:|:---:|:---|:---:|
"""
    for a in anomalies:
        sev = "**SEVERE**" if a.is_severe else "Warning"
        report += f"| {a.step} | {a.tec_num} | {a.cmd:+.2f} | {a.category} | {a.description} | {sev} |\n"

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"[Report] Exported summary table to {csv_path}")
    print(f"[Report] Exported markdown analysis report to {md_path}")


# ==============================================================================
# 6. Main Pipeline Runner
# ==============================================================================

def run_linear_sweep_analysis(
    run_dirs: List[Tuple[str, str]],
    mirror_num: str = "10",
    output_dir: str = "",
    recompute: bool = False,
    parallel: bool = True,
    max_workers: int = 8,
    config_dir: str = r"C:\Users\lfast-admin\Documents\LFAST_TEC\PMC_GUI\tables\mirror_configs",
):
    print("=" * 80)
    print(f"Starting TEC Linear Sweep Analysis for Mirror M{mirror_num}")
    print(f"Runs: {[p for _, p in run_dirs]}")
    print(f"Output Directory: {output_dir}")
    print("=" * 80)

    # 1. Enforce actuator configuration loading & existence check in config_dir
    actuator_config = load_mirror_actuator_config(mirror_num, config_dir=config_dir)

    # 2. Discover steps and load surfaces
    loader = LinearSweepLoader(mirror_num=mirror_num)
    loader.discover_steps(run_dirs)
    surfaces = loader.load_all_surfaces(parallel=parallel, max_workers=max_workers, recompute=recompute)

    # 3. Evaluate baseline-subtracted deltas
    evaluator = SweepSurfaceEvaluator(neighborhood_radius_pixels=15)
    responses_by_tec = evaluator.evaluate_deltas(loader.steps, surfaces)

    # 4. Re-evaluate Clocking Angle & Parity for this specific sweep
    registration = find_global_rotation(responses_by_tec, actuator_config)

    # 5. Centroid-anchored deflection analysis around registered coordinates
    sweep_results = evaluator.analyze_tec_sweeps(responses_by_tec, registration=registration)

    # 6. Anomaly detection (Criteria 1-4)
    detector = SweepAnomalyDetector(
        mm_per_pixel=(2.0 * loader.clear_outer * 1000.0) / 500.0,
    )
    anomalies = detector.detect_anomalies(sweep_results, loader.steps, surfaces, registration=registration)

    # 7. Symmetricality & SVD modal analysis
    sym_evaluator = TECSymmetryEvaluator()
    symmetry_by_tec = sym_evaluator.evaluate_symmetry(sweep_results)
    svd_res = sym_evaluator.evaluate_svd_modal_comparison(sweep_results, nominal_current=1.0)

    # 8. Export plots and reports
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        plot_deflection_linearity(
            sweep_results,
            anomalies,
            os.path.join(output_dir, "figure1_deflection_linearity_curves.png"),
        )
        sample_tecs = [t for t in [1, 6, 12, 18] if t in sweep_results] or list(sweep_results.keys())[:4]
        plot_symmetry_maps(
            sweep_results,
            sample_tecs=sample_tecs,
            output_path=os.path.join(output_dir, "figure2_spatial_symmetry_maps.png"),
        )
        plot_svd_modal_comparison(
            svd_res,
            output_path=os.path.join(output_dir, "figure3_svd_modal_comparison.png"),
        )
        export_analysis_reports(
            sweep_results,
            symmetry_by_tec,
            anomalies,
            svd_res,
            output_dir,
            registration=registration,
            mirror_num=mirror_num,
            dataset_label=", ".join(d for d, _ in run_dirs),
        )

    print("=" * 80)
    print(f"Sweep Analysis for M{mirror_num} Completed Successfully!")
    if output_dir:
        print(f"All outputs saved to: {output_dir}")
    print("=" * 80)
    return sweep_results, symmetry_by_tec, anomalies, svd_res, registration


def run_m10_linear_sweep_analysis(
    output_dir: str = r"C:\Users\lfast-admin\Documents\mirrors\M10\sweep_analysis_20260921_22",
    parallel: bool = True,
    max_workers: int = 8,
    recompute: bool = False,
):
    run_dirs = [
        ("20260921", r"C:\Users\lfast-admin\Documents\mirrors\M10\20260921\20260921_103113"),
        ("20260922", r"C:\Users\lfast-admin\Documents\mirrors\M10\20260922\20260922_154258"),
    ]
    return run_linear_sweep_analysis(
        run_dirs=run_dirs,
        mirror_num="10",
        output_dir=output_dir,
        recompute=recompute,
        parallel=parallel,
        max_workers=max_workers,
    )[:4]


def run_all_requested_sweeps(
    recompute: bool = True,
    parallel: bool = True,
    max_workers: int = 8,
):
    """
    Executes sweep analysis across all 4 requested sweeps:
    1. M10 20260921-22 (stitched 289 steps)
    2. M10 20251028 (20251028_134756)
    3. M10 20250801 (20250801_154332)
    4. M9 20240928 (sweep_20240928)
    """
    configs = [
        {
            "mirror_num": "10",
            "run_dirs": [
                ("20260921", r"C:\Users\lfast-admin\Documents\mirrors\M10\20260921\20260921_103113"),
                ("20260922", r"C:\Users\lfast-admin\Documents\mirrors\M10\20260922\20260922_154258"),
            ],
            "output_dir": r"C:\Users\lfast-admin\Documents\mirrors\M10\sweep_analysis_20260921_22",
        },
        {
            "mirror_num": "10",
            "run_dirs": [
                ("20251028", r"C:\Users\lfast-admin\Documents\mirrors\M10\20251028\20251028_134756"),
            ],
            "output_dir": r"C:\Users\lfast-admin\Documents\mirrors\M10\20251028\20251028_134756\sweep_analysis",
        },
        {
            "mirror_num": "10",
            "run_dirs": [
                ("20250801", r"C:\Users\lfast-admin\Documents\mirrors\M10\20250801\20250801_154332"),
            ],
            "output_dir": r"C:\Users\lfast-admin\Documents\mirrors\M10\20250801\20250801_154332\sweep_analysis",
        },
        {
            "mirror_num": "9",
            "run_dirs": [
                ("20240928", r"C:\Users\lfast-admin\Documents\mirrors\M9\linear_sweep\sweep_20240928"),
            ],
            "output_dir": r"C:\Users\lfast-admin\Documents\mirrors\M9\linear_sweep\sweep_20240928\sweep_analysis",
        },
    ]

    all_results = {}
    for cfg in configs:
        m = cfg["mirror_num"]
        out = cfg["output_dir"]
        print(f"\n>>> Running analysis for Mirror M{m} -> {out}")
        try:
            res = run_linear_sweep_analysis(
                run_dirs=cfg["run_dirs"],
                mirror_num=m,
                output_dir=out,
                recompute=recompute,
                parallel=parallel,
                max_workers=max_workers,
            )
            all_results[f"M{m}_{cfg['run_dirs'][0][0]}"] = res
        except Exception as e:
            print(f"[ERROR] Sweep analysis failed for M{m}: {e}")
            raise
    return all_results


def _default_sweep_output_dir(run_dirs: List[Tuple[str, str]]) -> str:
    """Build a per-sweep-date output folder (e.g. M10\\sweep_analysis_20260926) under the mirror root."""
    mirror_root = Path(run_dirs[0][1]).parent.parent
    dates = sorted({date for date, _ in run_dirs})
    return str(mirror_root / f"sweep_analysis_{'_'.join(dates)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze TEC Linear Current Sweeps")
    parser.add_argument("--all", action="store_true", help="Run analysis on all 4 requested mirror sweeps")
    parser.add_argument("--mirror", type=str, default="10")
    parser.add_argument("--run-dirs", nargs="+", default=[
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20260921\20260921_103113",
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20260922\20260922_154258",
    ])
    parser.add_argument("--output", type=str, default=None, help="Defaults to a per-sweep-date folder under the mirror root")
    parser.add_argument("--recompute", action="store_true", help="Recompute surfaces from h5 and regenerate PNGs")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-parallel", action="store_true")
    args = parser.parse_args()

    if args.all:
        run_all_requested_sweeps(
            recompute=args.recompute,
            parallel=not args.no_parallel,
            max_workers=args.workers,
        )
    else:
        # Tolerate Python-list-style input (e.g. "[path1, path2]") pasted into a shell that doesn't expand it.
        cleaned_dirs = [p.strip("[],\"' ") for p in args.run_dirs]
        cleaned_dirs = [p for p in cleaned_dirs if p]
        run_tuples = [(Path(p).name.split("_")[0], p) for p in cleaned_dirs]
        output_dir = args.output or _default_sweep_output_dir(run_tuples)
        run_linear_sweep_analysis(
            run_dirs=run_tuples,
            mirror_num=args.mirror,
            output_dir=output_dir,
            recompute=args.recompute,
            parallel=not args.no_parallel,
            max_workers=args.workers,
        )
