"""
mirror_control.shared.manifest_utils

Provides utilities for generating, saving, and reading run manifests ("run_manifest.txt").
Replaces legacy z_target.npy files by recording comprehensive sweep parameters along with
a modular Zernike target representation (supporting both pure modal targets and arbitrary/modular
multi-mode configurations).
"""

from __future__ import annotations
import csv
import datetime
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np


NOLL_MODE_NAMES: Dict[int, str] = {
    1: "Piston",
    2: "Tilt X",
    3: "Tip Y",
    4: "Defocus",
    5: "Astigmatism 45°",
    6: "Astigmatism 0°",
    7: "Coma Y",
    8: "Coma X",
    9: "Trefoil Y",
    10: "Trefoil X",
    11: "Primary Spherical",
    12: "Secondary Vertical Astigmatism",
    13: "Secondary Oblique Astigmatism",
    14: "Tetrafoil X",
    15: "Tetrafoil Y",
    16: "Secondary Horizontal Coma",
    17: "Secondary Vertical Coma",
    18: "Secondary Trefoil X",
    19: "Secondary Trefoil Y",
    20: "Pentafoil X",
    21: "Pentafoil Y",
    22: "Secondary Spherical",
    23: "Tertiary Vertical Astigmatism",
    24: "Tertiary Oblique Astigmatism",
    25: "Secondary Tetrafoil X",
    26: "Secondary Tetrafoil Y",
    27: "Hexafoil X",
    28: "Hexafoil Y",
    29: "Tertiary Vertical Coma",
    30: "Tertiary Horizontal Coma",
    31: "Tertiary Trefoil X",
    32: "Tertiary Trefoil Y",
    33: "Secondary Pentafoil X",
    34: "Secondary Pentafoil Y",
    35: "Septafoil X",
    36: "Septafoil Y",
}


def get_noll_name(noll_index: int) -> str:
    """Return descriptive name for Noll Zernike index (1-based)."""
    return NOLL_MODE_NAMES.get(noll_index, f"Zernike Mode {noll_index}")


def save_run_manifest(
    manifest_dir: Union[str, Path],
    sweep_params: Dict[str, Any],
    z_target: np.ndarray,
    mirror_num: str = "10",
    filename: str = "run_manifest.txt",
) -> str:
    """
    Save a human-readable and machine-parseable run_manifest.txt in manifest_dir.
    The saved target is modular: can represent pure single modes or arbitrary
    multi-mode superpositions with full floating-point precision.

    Args:
        manifest_dir: Directory where run_manifest.txt should be saved.
        sweep_params: Dictionary of sweep parameters (mode, gain, leak, settling_time, etc.).
        z_target: 1D array of 36 Noll coefficients in metres OPD.
        mirror_num: Mirror identifier (default '10').
        filename: Name of the manifest file (default 'run_manifest.txt').

    Returns:
        Absolute path to the created run_manifest.txt file.
    """
    manifest_dir = Path(manifest_dir)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / filename

    z_arr = np.asarray(z_target, dtype=np.float64)
    if z_arr.ndim != 1 or len(z_arr) < 36:
        padded = np.zeros(36, dtype=np.float64)
        padded[: min(len(z_arr), 36)] = z_arr[:36]
        z_arr = padded
    else:
        z_arr = z_arr[:36]

    # Evaluate target characteristics
    mode = str(sweep_params.get("target_mode", "custom")).lower()
    z_nm = z_arr * 1e9
    non_zero_indices = [i for i, val in enumerate(z_nm) if abs(val) > 1e-4]

    is_pure = (
        mode == "pure"
        or (len(non_zero_indices) == 1 and non_zero_indices[0] >= 4)
    )

    if is_pure and "z_index" in sweep_params:
        pure_idx = int(sweep_params["z_index"])
        pure_amp_nm = float(sweep_params.get("amplitude_nm", z_nm[pure_idx - 1]))
    elif is_pure and len(non_zero_indices) == 1:
        pure_idx = non_zero_indices[0] + 1
        pure_amp_nm = float(z_nm[non_zero_indices[0]])
    else:
        pure_idx = None
        pure_amp_nm = None

    timestamp = sweep_params.get("timestamp", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    lines = []
    lines.append("=" * 80)
    lines.append(" LFAST PRIMARY MIRROR CONTROL: RUN MANIFEST")
    lines.append("=" * 80)
    lines.append(f"Date & Time: {timestamp}")
    lines.append(f"Mirror: M{mirror_num}")
    lines.append(f"Manifest Directory: {manifest_dir.as_posix()}")
    lines.append("")

    # --- Sweep Parameters Section ---
    lines.append("[Sweep Parameters]")
    lines.append(f"Target Mode: {mode.upper()}")
    if is_pure and pure_idx is not None:
        lines.append(f"Pure Mode Target: Z{pure_idx} ({get_noll_name(pure_idx)}) = {pure_amp_nm:.3f} nm")

    for key, val in sweep_params.items():
        if key in ("target_mode", "z_index", "amplitude_nm", "timestamp"):
            continue
        formatted_key = key.replace("_", " ").title()
        if isinstance(val, float):
            lines.append(f"{formatted_key}: {val:.4f}" if abs(val) < 1000 else f"{formatted_key}: {val}")
        else:
            lines.append(f"{formatted_key}: {val}")
    lines.append("")

    # --- Modal Target Section ---
    lines.append("[Modal Target Vector]")
    target_repr = "PURE" if is_pure else "MODULAR"
    lines.append(f"Target Representation: {target_repr}")
    if is_pure and pure_idx is not None:
        lines.append(f"Pure Mode Index: {pure_idx}")
        lines.append(f"Pure Mode Name: {get_noll_name(pure_idx)}")
        lines.append(f"Pure Mode Amplitude (nm): {pure_amp_nm:.4f}")

    lines.append("Units: metres_opd")
    lines.append(f"Active Non-Zero Modes Count: {len(non_zero_indices)}")

    lines.append("Active Non-Zero Modes (Noll Index: Amplitude nm):")
    if non_zero_indices:
        for idx in non_zero_indices:
            k = idx + 1
            lines.append(f"  Z{k:<2d} ({get_noll_name(k)}): {z_nm[idx]:+.3f} nm")
    else:
        lines.append("  (All modes zero / Flat wavefront target)")
    lines.append("")

    # Machine-Parseable Array Representation (Modular: stores exact 36-element float array in metres)
    json_str = json.dumps([float(x) for x in z_arr.tolist()])
    lines.append(f"Z_TARGET_METRES_JSON: {json_str}")
    lines.append("")

    # Full 36-Term Reference Table
    lines.append("Z_TARGET_TABLE (Noll Index, Name, Amplitude nm, Amplitude m):")
    for k in range(1, 37):
        name = get_noll_name(k)
        amp_nm = z_nm[k - 1]
        amp_m = z_arr[k - 1]
        lines.append(f"  Z{k:<2d} - {name:<30s}: {amp_nm:10.3f} nm ({amp_m:14.6e} m)")

    lines.append("=" * 80)
    lines.append("")

    content = "\n".join(lines)
    manifest_path.write_text(content, encoding="utf-8")
    return str(manifest_path.resolve())


def load_run_manifest(manifest_path_or_dir: Union[str, Path]) -> Tuple[Dict[str, Any], np.ndarray]:
    """
    Parse a run_manifest.txt to extract sweep parameters and the 36-element z_target vector.
    Supports modular representations: both PURE single modes and arbitrary multi-mode targets.

    Args:
        manifest_path_or_dir: Directory containing run_manifest.txt or direct path to the file.

    Returns:
        Tuple of (sweep_params_dict, z_target_array_in_metres).
    """
    p = Path(manifest_path_or_dir)
    if p.is_dir():
        file_path = p / "run_manifest.txt"
    else:
        file_path = p

    if not file_path.exists():
        raise FileNotFoundError(f"Run manifest not found at: {file_path}")

    text = file_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    params: Dict[str, Any] = {}
    z_target = np.zeros(36, dtype=np.float64)
    target_parsed = False

    # 1. Attempt exact JSON array extraction first (most accurate and modular)
    for line in lines:
        if line.startswith("Z_TARGET_METRES_JSON:"):
            json_part = line.split(":", 1)[1].strip()
            try:
                arr = json.loads(json_part)
                z_target = np.array(arr, dtype=np.float64)
                target_parsed = True
                break
            except Exception:
                pass

    # 2. Extract key-value parameters
    for line in lines:
        line_clean = line.strip()
        if not line_clean or line_clean.startswith("=") or line_clean.startswith("["):
            continue
        if ":" in line_clean and not line_clean.startswith("Z_TARGET_"):
            parts = line_clean.split(":", 1)
            key = parts[0].strip().lower().replace(" ", "_")
            val_str = parts[1].strip()

            # Attempt numeric conversion
            val: Any = val_str
            if val_str.lower() == "true":
                val = True
            elif val_str.lower() == "false":
                val = False
            else:
                try:
                    val = int(val_str)
                except ValueError:
                    try:
                        val = float(val_str)
                    except ValueError:
                        pass
            if key == "target_mode" and isinstance(val, str):
                val = val.lower()
            params[key] = val

    # 3. Fallback target reconstruction if JSON extraction failed
    if not target_parsed:
        if params.get("target_representation") == "PURE" and "pure_mode_index" in params:
            pure_idx = int(params["pure_mode_index"])
            amp_nm = float(params.get("pure_mode_amplitude_(nm)", 0.0))
            if 1 <= pure_idx <= 36:
                z_target[pure_idx - 1] = amp_nm * 1e-9
        else:
            # Parse from Z_TARGET_TABLE lines
            in_table = False
            for line in lines:
                if "Z_TARGET_TABLE" in line:
                    in_table = True
                    continue
                if in_table and line.strip().startswith("Z"):
                    match = re.match(r"\s*Z(\d+)\s*-[^:]+:\s*([+-]?\d+\.?\d*)\s*nm", line)
                    if match:
                        idx = int(match.group(1)) - 1
                        amp_nm = float(match.group(2))
                        if 0 <= idx < 36:
                            z_target[idx] = amp_nm * 1e-9

    return params, z_target


def save_zernike_error_table(
    step_dir: Union[str, Path],
    z_measured: np.ndarray,
    z_target: np.ndarray,
    z_base: Optional[np.ndarray] = None,
    U_r: Optional[np.ndarray] = None,
    step_num: Optional[int] = None,
    context: Optional[str] = None,
) -> Dict[str, str]:
    """
    Save a comprehensive Zernike modal error table for a given control step.
    Produces:
      - zernike_errors.txt: formatted ASCII table
      - zernike_errors.csv: machine-readable CSV

    Args:
        step_dir: Target directory (e.g. step_k folder)
        z_measured: 36-element measured Zernike vector (metres or nm)
        z_target: 36-element target Zernike vector (metres or nm)
        z_base: Optional 36-element baseline Zernike vector (metres or nm)
        U_r: Optional (36, r) SVD left singular vectors
        step_num: Optional step integer index
        context: Optional descriptive context label

    Returns:
        Dict mapping format keys ('txt', 'csv') to saved file paths.
    """
    step_path = Path(step_dir)
    step_path.mkdir(parents=True, exist_ok=True)

    def _to_nm(vec: Optional[np.ndarray]) -> np.ndarray:
        if vec is None:
            return np.zeros(36, dtype=np.float64)
        v = np.asarray(vec, dtype=np.float64).flatten()
        if len(v) < 36:
            v_full = np.zeros(36, dtype=np.float64)
            v_full[:len(v)] = v
            v = v_full
        else:
            v = v[:36].copy()
        # If values are in metres (non-zero max < 0.01), convert to nm
        nonzero = np.abs(v[np.nonzero(v)])
        if len(nonzero) > 0 and np.max(nonzero) < 1e-2:
            return v * 1e9
        return v

    meas_nm = _to_nm(z_measured)
    tgt_req_nm = _to_nm(z_target)
    meas_nm[0:4] = 0.0
    tgt_req_nm[0:4] = 0.0

    is_diff = z_base is not None
    if is_diff:
        base_nm = _to_nm(z_base)
        base_nm[0:4] = 0.0
        eff_meas_nm = meas_nm - base_nm
    else:
        eff_meas_nm = meas_nm.copy()

    # Achievable subspace target
    if U_r is not None and U_r.shape[0] == 36:
        U_r_mat = np.asarray(U_r, dtype=np.float64)
        tgt_eff_nm = U_r_mat @ (U_r_mat.T @ tgt_req_nm)
        tgt_eff_nm[0:4] = 0.0
        subspace_weights = np.sum(U_r_mat**2, axis=1)
        in_subspace = subspace_weights > 0.05
    else:
        tgt_eff_nm = tgt_req_nm.copy()
        U_r_mat = None
        in_subspace = np.array([True if i >= 4 else False for i in range(36)])

    # Modal tracking error: e_k = z_eff - z_target_eff
    error_nm = eff_meas_nm - tgt_eff_nm
    error_nm[0:4] = 0.0

    # Summary Metrics across active modes Z5..Z36
    total_residual_rms = float(np.sqrt(np.sum(error_nm[4:36]**2)))
    subspace_target_rms = float(np.sqrt(np.sum(tgt_eff_nm[4:36]**2)))

    if U_r_mat is not None:
        subspace_err = U_r_mat @ (U_r_mat.T @ error_nm)
        subspace_err[0:4] = 0.0
        subspace_err_rms = float(np.sqrt(np.sum(subspace_err[4:36]**2)))
        null_err = error_nm - subspace_err
        null_err_rms = float(np.sqrt(np.sum(null_err[4:36]**2)))
    else:
        subspace_err_rms = total_residual_rms
        null_err_rms = 0.0

    step_label = f"Step {step_num}" if step_num is not None else step_path.name.replace("_", " ").title()
    tracking_str = "DIFFERENTIAL (Relative to Baseline)" if is_diff else "ABSOLUTE (Full Wavefront)"
    ctx_str = f" | {context}" if context else ""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 1. Generate text table
    txt_lines = [
        "=" * 106,
        " LFAST PRIMARY MIRROR CONTROL: ZERNIKE MODAL ERROR TABLE",
        "=" * 106,
        f" Step: {step_label}{ctx_str}",
        f" Tracking Mode: {tracking_str}",
        f" Date & Time: {now_str}",
        "=" * 106,
        f" {'Noll':^6} | {'Mode Name':<32} | {'Target (nm)':>12} | {'Measured (nm)':>14} | {'Error (nm)':>12} | {'Subspace':^10}",
        "-" * 106,
    ]

    for i in range(1, 37):
        name = NOLL_MODE_NAMES.get(i, f"Zernike {i}")
        t_val = tgt_eff_nm[i - 1]
        m_val = eff_meas_nm[i - 1]
        e_val = error_nm[i - 1]
        sub_str = "[Ignored]" if i <= 4 else ("Yes" if in_subspace[i - 1] else "No")
        txt_lines.append(f"  Z{i:<3} | {name:<32} | {t_val:>12.2f} | {m_val:>14.2f} | {e_val:>+12.2f} | {sub_str:^10}")

    txt_lines.extend([
        "=" * 106,
        " SUMMARY RESIDUAL METRICS (Active Modes Z5..Z36):",
        f"   Differential Residual RMS (Z5..Z36) : {total_residual_rms:8.2f} nm",
        f"   Achievable Subspace Target RMS      : {subspace_target_rms:8.2f} nm",
        f"   Subspace Residual RMS (Controllable): {subspace_err_rms:8.2f} nm",
        f"   Uncontrolled Null-Space Residual RMS: {null_err_rms:8.2f} nm",
        "=" * 106,
        "",
    ])

    txt_content = "\n".join(txt_lines)
    txt_path = step_path / "zernike_errors.txt"
    txt_path.write_text(txt_content, encoding="utf-8")

    # 2. Generate CSV file
    csv_path = step_path / "zernike_errors.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["noll_index", "mode_name", "target_nm", "measured_nm", "error_nm", "abs_error_nm", "in_subspace"])
        for i in range(1, 37):
            name = NOLL_MODE_NAMES.get(i, f"Zernike {i}")
            t_val = float(tgt_eff_nm[i - 1])
            m_val = float(eff_meas_nm[i - 1])
            e_val = float(error_nm[i - 1])
            writer.writerow([
                i,
                name,
                f"{t_val:.4f}",
                f"{m_val:.4f}",
                f"{e_val:.4f}",
                f"{abs(e_val):.4f}",
                bool(in_subspace[i - 1]) if i > 4 else False,
            ])

    saved_paths = {
        "txt": str(txt_path),
        "csv": str(csv_path),
    }

    return saved_paths


METROLOGY_FILENAME = "metrology_history.csv"


def save_step_metrology(
    manifest_dir: Union[str, Path],
    scalars: Dict[str, Any],
    z_abs: Optional[np.ndarray] = None,
    z_diff: Optional[np.ndarray] = None,
    error: Optional[np.ndarray] = None,
    z_std: Optional[np.ndarray] = None,
    modal_error: Optional[np.ndarray] = None,
    modal_cmd: Optional[np.ndarray] = None,
    n_modal: int = 24,
) -> str:
    """
    Append one row of per-step metrology to <manifest_dir>/metrology_history.csv.

    The row holds the scalar diagnostics in `scalars` (in the given order) followed by full
    vectors, all in nanometres: Z1..Z36 absolute measurement (`zabs_Z*`, incl. piston/tip/tilt/
    defocus when available), differential Zernikes (`zdiff_Z*`), the controller error (`err_Z*`),
    the scatter across acquisitions within the step (`zstd_Z*`), and the error and command in the
    SVD modal basis of G (`merr_m*`, `mcmd_m*`). Vectors that are None are written as NaN.
    The header is written when the file is created; every row of a run must use the same scalar keys.

    Returns:
        Path of the metrology CSV.
    """
    path = Path(manifest_dir) / METROLOGY_FILENAME

    def _vec(v: Optional[np.ndarray], n: int) -> np.ndarray:
        if v is None:
            return np.full(n, np.nan)
        arr = np.asarray(v, dtype=np.float64).ravel()
        if arr.size != n:
            raise ValueError(f"Expected {n} values, got {arr.size}")
        return arr

    groups = [
        ("zabs_Z", _vec(z_abs, 36), range(1, 37)),
        ("zdiff_Z", _vec(z_diff, 36), range(1, 37)),
        ("err_Z", _vec(error, 36), range(1, 37)),
        ("zstd_Z", _vec(z_std, 36), range(1, 37)),
        ("merr_m", _vec(modal_error, n_modal), range(n_modal)),
        ("mcmd_m", _vec(modal_cmd, n_modal), range(n_modal)),
    ]

    header = list(scalars.keys())
    row = [scalars[k] for k in header]
    for prefix, values, idx in groups:
        header += [f"{prefix}{i}" for i in idx]
        row += [f"{v:.4f}" for v in values]

    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(header)
        writer.writerow(row)
    return str(path)


def save_top_zernike_error_plot(
    manifest_dir: Union[str, Path],
    top_n: int = 10,
    filename: str = "top_zernike_errors.png",
) -> Optional[str]:
    """
    Plot the signed error of the `top_n` worst Zernike modes (Z5..Z36) versus run step.

    Modes are ranked by their peak |error| over all steps found in
    <manifest_dir>/step_*/zernike_errors.csv. The figure is saved in manifest_dir.

    Returns:
        Path of the saved PNG, or None if no step data was found.
    """
    run_dir = Path(manifest_dir)
    step_files = []
    for p in run_dir.glob("step_*/zernike_errors.csv"):
        m = re.fullmatch(r"step_(\d+)", p.parent.name)
        if m:
            step_files.append((int(m.group(1)), p))
    if not step_files:
        return None
    step_files.sort()

    steps = [s for s, _ in step_files]
    errors = np.zeros((len(steps), 36), dtype=np.float64)
    measured = np.zeros((len(steps), 36), dtype=np.float64)
    for row_idx, (_, path) in enumerate(step_files):
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            for rec in csv.DictReader(f):
                errors[row_idx, int(rec["noll_index"]) - 1] = float(rec["error_nm"])
                measured[row_idx, int(rec["noll_index"]) - 1] = float(rec["measured_nm"])

    # Older differential runs saved the absolute unpowered baseline in the step-1 table, while the
    # controller saw 0 deflection; subtract it (a no-op for tables that already hold 0).
    manifest_file = run_dir / "run_manifest.txt"
    if steps[0] == 1 and manifest_file.exists():
        manifest_text = manifest_file.read_text(encoding="utf-8", errors="replace")
        if re.search(r"^Differential Target:\s*True", manifest_text, flags=re.MULTILINE | re.IGNORECASE):
            errors[0] -= measured[0]

    active = errors[:, 4:36]
    top_n = max(1, min(int(top_n), active.shape[1]))
    top_idx = np.argsort(-np.max(np.abs(active), axis=0))[:top_n] + 4  # array indices (Noll - 1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=150)
    cmap = plt.get_cmap("tab10")
    for rank, idx in enumerate(top_idx):
        noll = int(idx) + 1
        name = NOLL_MODE_NAMES.get(noll, f"Zernike {noll}")
        ax.plot(steps, errors[:, idx], marker="o", ms=4, lw=1.6, color=cmap(rank % 10),
                label=f"Z{noll} {name} (peak {np.max(np.abs(errors[:, idx])):.0f} nm)")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xlabel("Run step")
    ax.set_ylabel("Zernike coefficient error (nm)")
    ax.set_title(f"Top {top_n} Zernike coefficient errors vs run step — {run_dir.name}")
    ax.set_xticks(steps)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    out_path = run_dir / filename
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def save_svd_mode_map(
    G: np.ndarray,
    rank: int,
    out_path: Union[str, Path],
    highlight: Tuple[int, ...] = (5, 6, 7, 8, 11, 17, 29),
    title: Optional[str] = None,
) -> str:
    """
    Plot how Zernike modes (Z5..Z36) distribute over the SVD modes of the interaction matrix G (36x24).

    Panels: singular-value spectrum with the retained/truncated split, a heatmap of U^2 (fraction of
    each SVD mode's energy in each Zernike), and cumulative Zernike capture versus retained rank.

    Args:
        G: Interaction matrix (36, 24) as used by the controller.
        rank: Number of retained SVD modes (cutoff rank).
        out_path: PNG path to write.
        highlight: Noll indices drawn in colour in the capture panel.
        title: Optional figure title.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    U, S, _ = np.linalg.svd(np.asarray(G, dtype=np.float64), full_matrices=False)
    n_modes = len(S)
    rank = max(1, min(int(rank), n_modes))
    P = (U[4:36, :] ** 2)  # (32, n_modes) energy fraction, rows Z5..Z36
    nolls = np.arange(5, 37)
    cum = np.cumsum(P, axis=1)  # captured fraction of a unit Zernike vs retained rank
    modes = np.arange(n_modes)
    cut_x = rank - 0.5

    fig = plt.figure(figsize=(15, 9), dpi=150)
    gs = GridSpec(2, 3, width_ratios=[1, 0.03, 0.62], height_ratios=[1, 2.6], wspace=0.22, hspace=0.08, figure=fig)
    ax_s = fig.add_subplot(gs[0, 0])
    ax_h = fig.add_subplot(gs[1, 0], sharex=ax_s)
    ax_c = fig.add_subplot(gs[1, 1])
    ax_r = fig.add_subplot(gs[1, 2])

    # Singular-value spectrum
    ratio = S / S[0]
    ax_s.bar(modes, ratio, color=["#1f4e79" if i < rank else "#b0b7bf" for i in modes])
    ax_s.set_yscale("log")
    ax_s.axvline(cut_x, color="crimson", ls="--", lw=1.4)
    ax_s.text(cut_x + 0.15, 0.9, f"rank {rank}  (last kept {ratio[rank - 1]:.3f}, cond {S[0] / S[rank - 1]:.1f})",
              color="crimson", fontsize=9, va="top", transform=ax_s.get_xaxis_transform())
    ax_s.set_ylabel(r"$\sigma_i/\sigma_1$")
    ax_s.grid(True, axis="y", alpha=0.3)
    ax_s.tick_params(labelbottom=False)
    ax_s.set_title(title or "Zernike content of the SVD modes of G", fontsize=12, fontweight="bold")

    # U^2 heatmap
    im = ax_h.imshow(P, aspect="auto", origin="upper", cmap="magma_r", vmin=0.0, vmax=1.0,
                     extent=(-0.5, n_modes - 0.5, 36.5, 4.5))
    for r_i in range(P.shape[0]):
        for c_i in range(n_modes):
            if P[r_i, c_i] >= 0.15:
                ax_h.text(c_i, nolls[r_i], f"{100 * P[r_i, c_i]:.0f}", ha="center", va="center", fontsize=6.5,
                          color="white" if P[r_i, c_i] > 0.5 else "black")
    ax_h.axvline(cut_x, color="crimson", ls="--", lw=1.4)
    ax_h.set_yticks(nolls)
    ax_h.set_yticklabels([f"Z{n} {NOLL_MODE_NAMES.get(int(n), '')}"[:28] for n in nolls], fontsize=6.5)
    ax_h.set_xticks(modes)
    ax_h.set_xlabel("SVD mode index (0-based, ordered by singular value)")
    ax_h.set_xlim(-0.5, n_modes - 0.5)
    fig.colorbar(im, cax=ax_c, label="fraction of SVD-mode energy in Zernike (U²)")

    # Cumulative capture vs rank
    ranks = np.arange(1, n_modes + 1)
    hl = set(int(h) for h in highlight)
    for r_i, n in enumerate(nolls):
        if int(n) not in hl:
            ax_r.plot(ranks, cum[r_i], color="#c5cbd1", lw=0.8)
    cmap = plt.get_cmap("tab10")
    for k, n in enumerate(sorted(hl)):
        if 5 <= n <= 36:
            ax_r.plot(ranks, cum[n - 5], lw=2.0, color=cmap(k % 10), label=f"Z{n} {NOLL_MODE_NAMES.get(n, '')}")
    ax_r.axvline(rank, color="crimson", ls="--", lw=1.4)
    ax_r.set_xlim(1, n_modes)
    ax_r.set_ylim(0, 1.02)
    ax_r.set_xlabel("Retained rank")
    ax_r.set_ylabel("Captured fraction of unit Zernike")
    ax_r.yaxis.set_label_position("right")
    ax_r.yaxis.tick_right()
    ax_r.grid(True, alpha=0.3)
    ax_r.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    ax_r.set_title("Capture vs rank (grey: other Z5-Z36)", fontsize=9)

    out = Path(out_path)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def save_step_currents(
    step_dir: Union[str, Path],
    currents: np.ndarray,
    manifest_dir: Optional[Union[str, Path]] = None,
    step_num: Optional[int] = None,
    power_watts: Optional[float] = None,
    target_mode: Optional[str] = None,
    z_index: Optional[int] = None,
    amplitude_nm: Optional[float] = None,
    residual_rms_nm: Optional[float] = None,
    subspace_residual_rms_nm: Optional[float] = None,
) -> Dict[str, str]:
    """
    Save TEC actuator currents at each step for lookup table (LUT) generation
    and on-sky feedforward comparison.

    Saves in step_dir:
      - tec_currents.csv: 24-actuator table in standard PMC_GUI format (TEC,cmd,enabled)
      - tec_currents.json: structured metadata with timestamps, currents, and metrics
      - tec_currents.npy: raw (24,) float64 numpy array

    Appends in manifest_dir (if provided):
      - lookup_table.csv (and alias tec_currents_history.csv): consolidated multi-step LUT table

    Returns:
        Dict mapping format keys ('csv', 'json', 'npy', 'lookup_table') to file paths.
    """
    step_path = Path(step_dir)
    step_path.mkdir(parents=True, exist_ok=True)

    u = np.asarray(currents, dtype=np.float64).flatten()
    if len(u) < 24:
        u_full = np.zeros(24, dtype=np.float64)
        u_full[:len(u)] = u
        u = u_full
    else:
        u = u[:24].copy()

    max_c = float(np.max(np.abs(u)))
    mean_c = float(np.mean(u))
    p_w = float(power_watts) if power_watts is not None else float(np.sum(u**2) * 3.2)
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 1. Save standard PMC_GUI tec_currents.csv
    csv_path = step_path / "tec_currents.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["TEC", "cmd", "enabled"])
        for i in range(24):
            writer.writerow([i + 1, f"{u[i]:.6f}", 1])

    # 2. Save structured JSON metadata
    json_path = step_path / "tec_currents.json"
    meta = {
        "step": step_num,
        "timestamp": now_str,
        "currents_a": [float(x) for x in u],
        "max_current_a": max_c,
        "mean_current_a": mean_c,
        "total_power_w": p_w,
        "target_mode": target_mode,
        "z_index": z_index,
        "amplitude_nm": amplitude_nm,
        "residual_rms_nm": residual_rms_nm,
        "subspace_residual_rms_nm": subspace_residual_rms_nm,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # 3. Save raw numpy array
    npy_path = step_path / "tec_currents.npy"
    np.save(npy_path, u)

    saved = {
        "csv": str(csv_path),
        "json": str(json_path),
        "npy": str(npy_path),
    }

    # 4. Append to consolidated lookup_table.csv in manifest_dir
    if manifest_dir is not None:
        man_path = Path(manifest_dir)
        man_path.mkdir(parents=True, exist_ok=True)
        lut_path = man_path / "lookup_table.csv"
        file_exists = lut_path.exists()

        lut_headers = (
            ["step", "timestamp"]
            + [f"tec_{i+1}" for i in range(24)]
            + [
                "max_current_a",
                "mean_current_a",
                "total_power_w",
                "target_mode",
                "z_index",
                "amplitude_nm",
                "residual_rms_nm",
                "subspace_residual_rms_nm",
            ]
        )

        with open(lut_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(lut_headers)
            row = (
                [step_num if step_num is not None else "", now_str]
                + [f"{u[i]:.6f}" for i in range(24)]
                + [
                    f"{max_c:.4f}",
                    f"{mean_c:+.4f}",
                    f"{p_w:.2f}",
                    target_mode or "",
                    z_index if z_index is not None else "",
                    f"{amplitude_nm:.2f}" if amplitude_nm is not None else "",
                    f"{residual_rms_nm:.2f}" if residual_rms_nm is not None else "",
                    f"{subspace_residual_rms_nm:.2f}" if subspace_residual_rms_nm is not None else "",
                ]
            )
            writer.writerow(row)

        (man_path / "tec_currents_history.csv").write_bytes(lut_path.read_bytes())
        saved["lookup_table"] = str(lut_path)

    return saved




