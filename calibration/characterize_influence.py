"""
mirror_control.calibration.characterize_influence

Calculates the Zernike interaction matrix G in R^(36x24) from physical TEC current sweeps
using symmetric linear differential push-pull:
    Delta_W_diff = 0.5 * (Delta_+I - Delta_-I) / I_linear
This completely rejects static intrinsic mirror figure aberrations and linear thermal drift.
Preserves Z1..Z4 as zeroed placeholder rows in G in true Noll (1976) ordering.
"""

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

# Ensure mirror_control is on path
MC_ROOT = Path(__file__).resolve().parent.parent
if str(MC_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(MC_ROOT.parent))

from mirror_control.control.interaction_matrix import (
    compute_modal_decomposition,
    save_interaction_matrix_h5,
    SVDModalModel,
)
from mirror_control.calibration.register_clocking import build_zernike_rotation_matrix
from mirror_control.interferometer.config import get_mirror_params
from mirror_control.shared.General_zernike_matrix import General_zernike_matrix
from mirror_control.shared.zernike_utils import (
    get_M_and_C,
    ansi_to_noll_coefficients,
)


def project_delta_map_to_zernikes(
    delta_map_500x500: np.ndarray,
    Z_matrix: Tuple,
) -> np.ndarray:
    """
    Project a 2D surface deflection delta map (in micrometres) onto 36 Noll Zernikes in metres OPD.
    Converts from ANSI/OSA ordering (used by General_zernike_matrix) to Noll (1976) ordering,
    and enforces Z1..Z4 = 0.0.
    """
    M, C = get_M_and_C(delta_map_500x500, Z_matrix)
    c_ansi = C[2] if isinstance(C, tuple) else C
    
    # Convert ANSI coefficients to Noll (1976) basis
    c_noll = ansi_to_noll_coefficients(c_ansi, max_modes=36)
    
    # delta_map is in micrometres (um); convert to metres OPD
    z_36 = c_noll * 1e-6
    
    # Enforce zeroed placeholders for Z1..Z4 (piston, tip, tilt, defocus) in Noll basis
    z_36[0:4] = 0.0
    return z_36


def parse_step_info(info_file_path: str) -> Optional[Dict]:
    """Parse step_info.txt to extract step index, TEC number, command, and duration."""
    try:
        with open(info_file_path, "r", encoding="utf-8") as f:
            content = f.read().strip()
        m = re.search(r"Step:\s*(\d+).*?TEC:\s*(\d+).*?Command:\s*([-\d.]+)", content)
        if m:
            return {
                "step": int(m.group(1)),
                "tec": int(m.group(2)),
                "cmd": float(m.group(3)),
            }
    except Exception as e:
        print(f"[Warning] Could not parse {info_file_path}: {e}")
    return None


def characterize_from_run_dir(
    run_dir: str,
    output_h5: str = r"C:\Users\lfast-admin\Documents\git\mirror_control\config\interaction_matrix.h5",
    mirror_num: str = "10",
    cutoff_ratio: float = 0.02,
    nominal_current: float = 0.6,
    flip_vertical: bool = True,
    pre_rotate_deg: float = -2.28,
) -> SVDModalModel:
    """
    Directly ingest a 73-step sweep directory (e.g. M10/20261002/20261002_233444),
    apply symmetric linear differential push-pull with linear baseline drift subtraction,
    and compute the 36x24 interaction matrix G in metres OPD per Ampere in Noll basis,
    conforming to M1_N10_Config.csv.
    """
    print(f"[characterize_influence] Ingesting sweep run from {run_dir}...")
    config = get_mirror_params(mirror_num)
    OD = float(config["OD"])
    ID = float(config["ID"])
    clear_outer = OD / 2.0
    clear_inner = ID / 2.0

    # Build Zernike matrix for 500x500 grid
    print("[characterize_influence] Computing Zernike Gram matrix for 44 modes...")
    Z = General_zernike_matrix(
        44,
        int(clear_outer * 1e6),
        int(clear_inner * 1e6),
        grid_shape=500,
    )

    # Discover and index all steps
    steps = {}
    for item in os.listdir(run_dir):
        step_dir = os.path.join(run_dir, item)
        if os.path.isdir(step_dir) and item.isdigit():
            info_file = os.path.join(step_dir, "step_info.txt")
            npy_file = os.path.join(step_dir, "averaged_surface.npy")
            if os.path.exists(info_file) and os.path.exists(npy_file):
                info = parse_step_info(info_file)
                if info is not None:
                    steps[int(item)] = {
                        "tec": info["tec"],
                        "cmd": info["cmd"],
                        "npy": npy_file,
                    }

    print(f"[characterize_influence] Found {len(steps)} verified step folders with averaged_surface.npy.")

    G = np.zeros((36, 24), dtype=np.float64)

    for tec_num in range(1, 25):
        col = tec_num - 1

        # Locate heat (+nominal), cool (-nominal), prior baseline, and post baseline steps
        # Expected sequence: prior_baseline = 3*(tec-1), heat = 3*tec - 2, cool = 3*tec - 1, post_baseline = 3*tec
        heat_step = 3 * tec_num - 2
        cool_step = 3 * tec_num - 1
        prior_base_step = 3 * (tec_num - 1)
        post_base_step = 3 * tec_num

        # Verify steps exist in parsed steps
        if heat_step in steps and cool_step in steps:
            w_heat = np.load(steps[heat_step]["npy"])
            w_cool = np.load(steps[cool_step]["npy"])

            # Baseline drift subtraction
            w_base_prior = np.load(steps[prior_base_step]["npy"]) if prior_base_step in steps else None
            w_base_post = np.load(steps[post_base_step]["npy"]) if post_base_step in steps else None

            if w_base_prior is not None and w_base_post is not None:
                # Linear baseline interpolation for drift rejection
                b_heat = (2.0 / 3.0) * w_base_prior + (1.0 / 3.0) * w_base_post
                b_cool = (1.0 / 3.0) * w_base_prior + (2.0 / 3.0) * w_base_post
                d_heat = w_heat - b_heat
                d_cool = w_cool - b_cool
            elif w_base_prior is not None:
                d_heat = w_heat - w_base_prior
                d_cool = w_cool - w_base_prior
            elif w_base_post is not None:
                d_heat = w_heat - w_base_post
                d_cool = w_cool - w_base_post
            else:
                d_heat = w_heat
                d_cool = w_cool

            # Symmetric linear differential push-pull per Ampere
            diff_map = 0.5 * (d_heat - d_cool) / nominal_current
            if flip_vertical:
                diff_map = np.flip(diff_map, axis=0)
            z_col = project_delta_map_to_zernikes(diff_map, Z)
            G[:, col] = z_col

            rms_nm = np.sqrt(np.mean(z_col[4:] ** 2)) * 1e9
            print(f"  TEC {tec_num:2d}: Heat step {heat_step}, Cool step {cool_step} -> Response RMS = {rms_nm:.1f} nm/A")
        else:
            print(f"  [Warning] Missing heat or cool step for TEC {tec_num}; column will remain 0.")

    # Explicitly ensure Z1..Z4 placeholders are zero across all columns
    G[0:4, :] = 0.0

    if abs(pre_rotate_deg) > 1e-4:
        print(f"[characterize_influence] Pre-rotating interaction matrix by {pre_rotate_deg:+.2f} deg to match canonical CAD frame...")
        R_pre = build_zernike_rotation_matrix(theta_deg=pre_rotate_deg, parity=1, n_modes=36)
        G = R_pre @ G
        G[0:4, :] = 0.0

    print(f"[characterize_influence] Matrix G computed with shape {G.shape}.")
    print(f"[characterize_influence] Computing SVD modal model with cutoff ratio {cutoff_ratio}...")
    model = compute_modal_decomposition(G, cutoff_ratio=cutoff_ratio)

    print(f"[characterize_influence] Truncated to rank {model.rank} (condition number: {model.condition_number:.1f}).")
    os.makedirs(os.path.dirname(os.path.abspath(output_h5)), exist_ok=True)
    save_interaction_matrix_h5(
        model,
        output_h5,
        metadata={
            "mirror_num": mirror_num,
            "nominal_current": nominal_current,
            "cutoff_ratio": cutoff_ratio,
            "run_dir": run_dir,
            "flip_vertical": flip_vertical,
            "pre_rotate_deg": pre_rotate_deg,
            "description": "Symmetric linear differential push-pull interaction matrix in Noll basis conforming to M1_N10_Config.csv",
        },
    )
    print(f"[characterize_influence] Exported model successfully to {output_h5}.")
    return model


def characterize_symmetric_interaction_matrix(
    mirror_dir: str = r"C:\Users\lfast-admin\Documents\mirrors\M10\20261002\20261002_233444",
    output_h5: str = r"C:\Users\lfast-admin\Documents\git\mirror_control\config\interaction_matrix.h5",
    mirror_num: str = "10",
    cutoff_ratio: float = 0.02,
    nominal_current: float = 0.6,
    flip_vertical: bool = True,
    pre_rotate_deg: float = -2.28,
) -> SVDModalModel:
    """
    High-level entry point: detects directory structure and runs characterization.
    """
    # If mirror_dir points directly to a step-based run directory:
    if os.path.exists(os.path.join(mirror_dir, "0")) and os.path.exists(os.path.join(mirror_dir, "1")):
        return characterize_from_run_dir(
            run_dir=mirror_dir,
            output_h5=output_h5,
            mirror_num=mirror_num,
            cutoff_ratio=cutoff_ratio,
            nominal_current=nominal_current,
            flip_vertical=flip_vertical,
            pre_rotate_deg=pre_rotate_deg,
        )

    # Search for latest run subdirectory inside mirror_dir
    candidate_runs = []
    for root, dirs, files in os.walk(mirror_dir):
        if "0" in dirs and "1" in dirs and "72" in dirs:
            candidate_runs.append(root)

    if candidate_runs:
        latest_run = sorted(candidate_runs)[-1]
        print(f"[characterize_influence] Found sweep run directory: {latest_run}")
        return characterize_from_run_dir(
            run_dir=latest_run,
            output_h5=output_h5,
            mirror_num=mirror_num,
            cutoff_ratio=cutoff_ratio,
            nominal_current=nominal_current,
            flip_vertical=flip_vertical,
            pre_rotate_deg=pre_rotate_deg,
        )

    raise RuntimeError(f"Could not find valid sweep step directory with steps 0..72 in {mirror_dir}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Characterize symmetric linear differential push-pull interaction matrix.")
    parser.add_argument("--mirror-dir", type=str, default=r"C:\Users\lfast-admin\Documents\mirrors\M10\20261002\20261002_233444", help="Path to mirror dataset directory")
    parser.add_argument("--output", type=str, default=str(MC_ROOT / "config" / "interaction_matrix.h5"), help="Output HDF5 model path")
    parser.add_argument("--mirror", type=str, default="10", help="Mirror identifier number")
    parser.add_argument("--cutoff-ratio", type=float, default=0.02, help="SVD singular value cutoff ratio")
    parser.add_argument("--current", type=float, default=0.6, help="Nominal current for linear slope evaluation")
    parser.add_argument("--flip-vertical", action="store_true", default=True, help="Flip detector rows vertically to match right-handed Cartesian frame (+Y up)")
    parser.add_argument("--no-flip-vertical", dest="flip_vertical", action="store_false", help="Do not flip detector rows vertically")
    parser.add_argument("--pre-rotate-deg", type=float, default=-2.28, help="Pre-rotation angle in degrees to match M1_N10_Config.csv (default -2.28 deg)")
    args = parser.parse_args()

    characterize_symmetric_interaction_matrix(
        mirror_dir=args.mirror_dir,
        output_h5=args.output,
        mirror_num=args.mirror,
        cutoff_ratio=args.cutoff_ratio,
        nominal_current=args.current,
        flip_vertical=args.flip_vertical,
        pre_rotate_deg=args.pre_rotate_deg,
    )
