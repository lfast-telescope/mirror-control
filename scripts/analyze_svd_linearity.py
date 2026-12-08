"""
mirror_control.scripts.analyze_svd_linearity

Multi-amplitude post-processing tool evaluating 5-point linearity curves,
duplicate-test repeatability variance (sigma_k^2), modal plant gain droop factor (beta_k(I)),
and dynamic correction stroke at maximum current (75 mA RMS).

Generates:
  - modal_linearity_curves.png
  - modal_gain_droop_beta.png
  - modal_variance_spectrum.png
  - zernike_dynamic_range.png
  - G_linear.h5
  - linearity_metrics.json
  - linearity_summary.csv

Usage:
    python -m mirror_control.scripts.analyze_svd_linearity --batch-dir <path_to_batch>
    python -m mirror_control.scripts.analyze_svd_linearity --batch-dir <path> --output-dir <path> --num-modes 14
"""

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np

# Ensure headless matplotlib backend
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MC_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = MC_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mirror_control.control.interaction_matrix import (
    compute_modal_decomposition,
    load_interaction_matrix_h5,
    save_interaction_matrix_h5,
)
from mirror_control.scripts.run_svd_push_pull import (
    NUM_ACTUATORS,
    NUM_ZERNIKE,
    compute_svd_basis,
    create_synthetic_interaction_matrix,
)
from mirror_control.shared.manifest_utils import get_noll_name


def noll_to_n(j: int) -> int:
    """Return radial degree n for Noll index j (1-based)."""
    n = 0
    while (n + 1) * (n + 2) // 2 < j:
        n += 1
    return n


def noll_pv_to_rms_factor(j: int) -> float:
    """
    Theoretical PV-to-RMS conversion factor for Zernike mode j.
    Uses analytical approximation: sqrt(2 * (n + 1)).
    """
    n = noll_to_n(j)
    return float(np.sqrt(2.0 * (n + 1)))


def parse_batch_directory(batch_dir: Path) -> List[Dict[str, Any]]:
    """
    Discover completed SVD test runs from batch_index.csv or subdirectories.
    Returns list of run metadata dictionaries sorted by test index / amplitude.
    """
    runs: List[Dict[str, Any]] = []
    index_csv = batch_dir / "batch_index.csv"

    if index_csv.exists():
        with open(index_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                status = row.get("status", "")
                if status not in ("OK", "") and not status.startswith("SHORT"):
                    continue
                run_dir_str = row.get("run_dir", "")
                r_dir = Path(run_dir_str) if run_dir_str else batch_dir / row.get("name", "")
                if not r_dir.is_absolute():
                    r_dir = batch_dir / r_dir
                if not r_dir.exists():
                    candidate = batch_dir / row.get("name", "")
                    if candidate.exists():
                        r_dir = candidate
                if (r_dir / "modal_response_matrix.npy").exists():
                    try:
                        amp = float(row.get("amplitude_ma", 0.0))
                    except ValueError:
                        amp = 0.0
                    runs.append({
                        "idx": int(row.get("idx", len(runs) + 1)),
                        "name": row.get("name", r_dir.name),
                        "amplitude_ma": amp,
                        "run_dir": r_dir,
                    })

    if not runs:
        # Auto-discover run folders containing modal_response_matrix.npy
        for sub in sorted(batch_dir.iterdir()):
            if sub.is_dir() and (sub / "modal_response_matrix.npy").exists():
                amp = 0.0
                match = re.search(r"amp(\d+)", sub.name)
                if match:
                    amp = float(match.group(1))
                else:
                    man = sub / "run_manifest.txt"
                    if man.exists():
                        m_amp = re.search(r"Modal Rms Ma:\s*([\d\.]+)", man.read_text(encoding="utf-8", errors="replace"))
                        if m_amp:
                            amp = float(m_amp.group(1))
                runs.append({
                    "idx": len(runs) + 1,
                    "name": sub.name,
                    "amplitude_ma": amp,
                    "run_dir": sub,
                })

    runs.sort(key=lambda r: (r["amplitude_ma"], r["idx"]))
    return runs


def load_nominal_model(model_h5_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load nominal interaction matrix and compute SVD basis."""
    if model_h5_path.exists():
        try:
            model = load_interaction_matrix_h5(str(model_h5_path))
            G_nom = model.G.copy()
        except Exception:
            G_nom = create_synthetic_interaction_matrix()
    else:
        G_nom = create_synthetic_interaction_matrix()

    basis = compute_svd_basis(G_nom, num_modes=NUM_ACTUATORS)
    return G_nom, basis


def analyze_svd_linearity(
    batch_dir: Path,
    output_dir: Path,
    num_modes: int = 14,
    model_h5_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Main analytical routine executing 5-point linearity regression, repeatability
    variance estimation, modal droop mapping, and dynamic stroke calculation.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = parse_batch_directory(batch_dir)
    if not runs:
        raise RuntimeError(f"No valid SVD push-pull test runs found in {batch_dir}")

    if model_h5_path is None:
        model_h5_path = MC_ROOT / "config" / "interaction_matrix.h5"
    G_nom, basis_nom = load_nominal_model(model_h5_path)

    # Group runs by amplitude
    amp_groups: Dict[float, List[Dict[str, Any]]] = {}
    for r in runs:
        amp = r["amplitude_ma"]
        amp_groups.setdefault(amp, []).append(r)

    unique_amps = sorted(amp_groups.keys())
    print(f"[Analysis] Found {len(runs)} runs across {len(unique_amps)} amplitudes: {unique_amps} mA")

    # Load modal response matrices
    # resp_dict[amp] is a list of (36, K) arrays
    resp_by_amp: Dict[float, List[np.ndarray]] = {}
    for amp, group in amp_groups.items():
        resp_list = []
        for r in group:
            resp_file = r["run_dir"] / "modal_response_matrix.npy"
            data = np.load(resp_file)
            k_modes = min(num_modes, data.shape[1])
            resp_list.append(data[:, :k_modes])
        resp_by_amp[amp] = resp_list

    K = min(num_modes, min(arr.shape[1] for group in resp_by_amp.values() for arr in group))
    print(f"[Analysis] Analyzing top {K} SVD modes across {len(unique_amps)} amplitudes.")

    # -------------------------------------------------------------------------
    # 1. 5-Point Linearity Curves & R^2 Scores
    # -------------------------------------------------------------------------
    linearity_metrics: List[Dict[str, Any]] = []
    # For each mode k, collect (current_ma, deflection_nm)
    # Deflection = a_k * ||Delta_z_k[4:36]||_2 * 1e9, where a_k = (I_ma / 1000) * sqrt(24)
    # Alternatively: deflection_vector = a_k * Delta_z_k, RMS deflection = ||w_k[4:36]||_2 * 1e9
    mode_currents: List[List[float]] = [[] for _ in range(K)]
    mode_deflections_nm: List[List[float]] = [[] for _ in range(K)]
    mode_slopes: List[float] = []
    mode_intercepts: List[float] = []
    mode_r2: List[float] = []

    for k in range(K):
        cur_list = []
        def_list = []
        for amp in unique_amps:
            a_k = (amp / 1000.0) * np.sqrt(NUM_ACTUATORS)
            for resp in resp_by_amp[amp]:
                delta_zk = resp[:, k]
                defl_rms_nm = float(np.sqrt(np.sum(delta_zk[4:36] ** 2)) * a_k * 1e9)
                cur_list.append(amp)
                def_list.append(defl_rms_nm)

        cur_arr = np.array(cur_list, dtype=np.float64)
        def_arr = np.array(def_list, dtype=np.float64)
        mode_currents[k] = cur_list
        mode_deflections_nm[k] = def_list

        # Linear regression: defl = slope * cur + intercept
        if len(cur_arr) >= 2 and np.std(cur_arr) > 1e-6:
            slope, intercept = np.polyfit(cur_arr, def_arr, 1)
            pred = slope * cur_arr + intercept
            ss_tot = np.sum((def_arr - np.mean(def_arr)) ** 2)
            ss_res = np.sum((def_arr - pred) ** 2)
            r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 1e-12 else 1.0
            r2 = max(0.0, min(1.0, r2))
        else:
            slope = float(np.mean(def_arr) / np.mean(cur_arr)) if np.mean(cur_arr) > 0 else 0.0
            intercept = 0.0
            r2 = 1.0

        mode_slopes.append(float(slope))
        mode_intercepts.append(float(intercept))
        mode_r2.append(float(r2))

        linearity_metrics.append({
            "mode": k + 1,
            "r_squared": float(r2),
            "slope_nm_per_ma": float(slope),
            "intercept_nm": float(intercept),
        })

    # -------------------------------------------------------------------------
    # 2. Repeatability Variance (\sigma_k^2) Across Duplicate Tests
    # -------------------------------------------------------------------------
    variance_metrics: List[Dict[str, Any]] = []
    # For each mode k, compute variance between repetitions at each amplitude
    mode_variances_by_amp: Dict[float, List[float]] = {amp: [] for amp in unique_amps}
    mode_mean_variances_nm2: List[float] = []

    for k in range(K):
        var_per_amp = []
        for amp in unique_amps:
            reps = resp_by_amp[amp]
            if len(reps) >= 2:
                # Difference between first two reps (in m OPD / A)
                diff = reps[0][:, k] - reps[1][:, k]
                # Scale to deflection variance at this current level (in nm^2)
                a_k = (amp / 1000.0) * np.sqrt(NUM_ACTUATORS)
                diff_defl_nm = diff[4:36] * a_k * 1e9
                # Sample variance = 0.5 * ||diff||_2^2
                var_k = float(0.5 * np.sum(diff_defl_nm ** 2))
            else:
                var_k = 0.0
            var_per_amp.append(var_k)
            mode_variances_by_amp[amp].append(var_k)

        mean_var = float(np.mean(var_per_amp))
        mode_mean_variances_nm2.append(mean_var)
        variance_metrics.append({
            "mode": k + 1,
            "variance_nm2": mean_var,
            "std_nm": float(np.sqrt(mean_var)),
            "variances_by_amp": {f"{amp:.1f}": var_per_amp[i] for i, amp in enumerate(unique_amps)},
        })

    # -------------------------------------------------------------------------
    # 3. Modal Plant Gain Droop Factor \beta_k(I)
    # -------------------------------------------------------------------------
    droop_metrics: List[Dict[str, Any]] = []
    # beta_k(I) = ||\bar{Delta_z_k}(I)||_2 / ||G_nom @ v_k||_2
    # If G_nom is synthetic or nominal, we also compute beta relative to min amplitude (15 mA)
    min_amp = min(unique_amps)
    mode_droop_by_amp: Dict[float, List[float]] = {amp: [] for amp in unique_amps}
    mode_beta_75ma: List[float] = []

    for k in range(K):
        v_k = basis_nom[k]
        nom_gain = float(np.sqrt(np.sum((G_nom @ v_k)[4:36] ** 2)))
        base_resp = np.mean([r[:, k] for r in resp_by_amp[min_amp]], axis=0)
        base_gain = float(np.sqrt(np.sum(base_resp[4:36] ** 2)))
        ref_gain = base_gain if base_gain > 1e-12 else (nom_gain if nom_gain > 1e-12 else 1.0)

        beta_dict: Dict[str, float] = {}
        for amp in unique_amps:
            avg_resp = np.mean([r[:, k] for r in resp_by_amp[amp]], axis=0)
            cur_gain = float(np.sqrt(np.sum(avg_resp[4:36] ** 2)))
            beta = float(cur_gain / ref_gain) if ref_gain > 1e-12 else 1.0
            beta_dict[f"{amp:.1f}"] = beta
            mode_droop_by_amp[amp].append(beta)

        max_amp = max(unique_amps)
        b_75 = beta_dict.get(f"{max_amp:.1f}", 1.0)
        mode_beta_75ma.append(b_75)

        droop_metrics.append({
            "mode": k + 1,
            "beta_by_amplitude": beta_dict,
            "beta_75ma": b_75,
            "droop_pct_75ma": float(max(0.0, (1.0 - b_75) * 100.0)),
        })

    # -------------------------------------------------------------------------
    # 4. Dynamic Correction Stroke / Range at 75 mA
    # -------------------------------------------------------------------------
    max_amp = max(unique_amps)
    a_max = (max_amp / 1000.0) * np.sqrt(NUM_ACTUATORS)
    avg_resp_max = np.mean(resp_by_amp[max_amp], axis=0)  # (36, K) in m OPD / A

    # Modal strokes at 75 mA (nm RMS and PV)
    modal_stroke_rms_nm: List[float] = []
    modal_stroke_pv_nm: List[float] = []
    for k in range(K):
        resp_k = avg_resp_max[:, k]
        s_rms = float(np.sqrt(np.sum(resp_k[4:36] ** 2)) * a_max * 1e9)
        # Approximate PV for modal surface: typically ~3.5 to 4.5x RMS for low-order SVD modes
        s_pv = s_rms * 4.0
        modal_stroke_rms_nm.append(s_rms)
        modal_stroke_pv_nm.append(s_pv)

    # Per-Zernike dynamic correction stroke at 75 mA (Z5..Z36)
    zernike_stroke_metrics: List[Dict[str, Any]] = []
    for j in range(4, NUM_ZERNIKE):
        noll_idx = j + 1
        # Stroke achievable along Zernike j across the modal subspace:
        # z_j = a_max * sqrt(sum_{k=1}^K (Delta_z_{j,k})^2)
        z_rms = float(a_max * np.sqrt(np.sum(avg_resp_max[j, :K] ** 2)) * 1e9)
        factor = noll_pv_to_rms_factor(noll_idx)
        z_pv = z_rms * factor
        zernike_stroke_metrics.append({
            "noll": noll_idx,
            "name": get_noll_name(noll_idx),
            "radial_n": noll_to_n(noll_idx),
            "stroke_rms_nm": z_rms,
            "stroke_pv_nm": z_pv,
        })

    dynamic_range_metrics = {
        "modal_strokes": [
            {
                "mode": k + 1,
                "stroke_rms_nm": modal_stroke_rms_nm[k],
                "stroke_pv_nm": modal_stroke_pv_nm[k],
            }
            for k in range(K)
        ],
        "zernikes": zernike_stroke_metrics,
        "max_stroke_rms_nm": float(max(modal_stroke_rms_nm)) if modal_stroke_rms_nm else 0.0,
        "max_stroke_pv_nm": float(max(modal_stroke_pv_nm)) if modal_stroke_pv_nm else 0.0,
    }

    # -------------------------------------------------------------------------
    # 5. Master Small-Signal Matrix G_linear.h5
    # -------------------------------------------------------------------------
    # Average modal response across the linear regime (amplitudes <= 45 mA or all where droop < 5%)
    linear_amps = [a for a in unique_amps if a <= 45.0]
    if not linear_amps:
        linear_amps = [min_amp]

    linear_responses = []
    for a in linear_amps:
        for resp in resp_by_amp[a]:
            linear_responses.append(resp[:, :K])

    mean_linear_resp = np.mean(linear_responses, axis=0)  # (36, K) in m OPD / A

    # Subspace projection reconstruction: G_linear = G_nom + (Delta_Z - G_nom @ V^T) @ V
    V = basis_nom[:K, :]  # (K, 24)
    G_linear = G_nom.copy()
    G_linear += (mean_linear_resp - G_nom @ V.T) @ V
    G_linear[0:4, :] = 0.0

    model_linear = compute_modal_decomposition(G_linear, cutoff_ratio=0.02)
    h5_path = output_dir / "G_linear.h5"
    save_interaction_matrix_h5(
        model=model_linear,
        output_path=str(h5_path),
        metadata={
            "amplitudes_averaged": [float(a) for a in linear_amps],
            "num_modes": int(K),
            "mean_r_squared": float(np.mean(mode_r2)),
            "max_stroke_rms_nm": dynamic_range_metrics["max_stroke_rms_nm"],
        },
    )

    with h5py.File(str(h5_path), "a") as f:
        f.create_dataset("modal_response", data=mean_linear_resp)
        f.create_dataset("modal_basis", data=V)

    print(f"[Analysis] Saved master linear interaction matrix to: {h5_path} (rank={model_linear.rank}, cond={model_linear.condition_number:.1f})")

    # -------------------------------------------------------------------------
    # 6. Generate Figures
    # -------------------------------------------------------------------------
    # Plot 1: modal_linearity_curves.png
    _plot_linearity_curves(
        output_path=output_dir / "modal_linearity_curves.png",
        unique_amps=unique_amps,
        mode_currents=mode_currents,
        mode_deflections=mode_deflections_nm,
        mode_slopes=mode_slopes,
        mode_intercepts=mode_intercepts,
        mode_r2=mode_r2,
        K=K,
    )

    # Plot 2: modal_gain_droop_beta.png
    _plot_gain_droop(
        output_path=output_dir / "modal_gain_droop_beta.png",
        unique_amps=unique_amps,
        mode_droop_by_amp=mode_droop_by_amp,
        K=K,
    )

    # Plot 3: modal_variance_spectrum.png
    _plot_variance_spectrum(
        output_path=output_dir / "modal_variance_spectrum.png",
        unique_amps=unique_amps,
        mode_variances_by_amp=mode_variances_by_amp,
        mode_mean_variances=mode_mean_variances_nm2,
        K=K,
    )

    # Plot 4: zernike_dynamic_range.png
    _plot_dynamic_range(
        output_path=output_dir / "zernike_dynamic_range.png",
        zernike_strokes=zernike_stroke_metrics,
        modal_strokes_rms=modal_stroke_rms_nm,
        max_amp=max_amp,
        K=K,
    )

    # -------------------------------------------------------------------------
    # 7. Summaries & JSON Export
    # -------------------------------------------------------------------------
    all_metrics = {
        "linearity": {
            "modes": linearity_metrics,
            "mean_r_squared": float(np.mean(mode_r2)),
            "min_r_squared": float(np.min(mode_r2)),
        },
        "variance": {
            "modes": variance_metrics,
            "mean_variance_nm2": float(np.mean(mode_mean_variances_nm2)),
            "mean_std_nm": float(np.sqrt(np.mean(mode_mean_variances_nm2))),
        },
        "droop": {
            "modes": droop_metrics,
            "mean_droop_75ma": float(np.mean(mode_beta_75ma)),
            "min_droop_75ma": float(np.min(mode_beta_75ma)),
        },
        "dynamic_range": dynamic_range_metrics,
    }

    metrics_path = output_dir / "linearity_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"[Analysis] Saved detailed metrics JSON to: {metrics_path}")

    summary_path = output_dir / "linearity_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "mode",
            "r_squared",
            "slope_nm_per_ma",
            "intercept_nm",
            "repeatability_variance_nm2",
            "repeatability_std_nm",
            "droop_beta_75ma",
            "stroke_rms_75ma_nm",
            "stroke_pv_75ma_nm",
        ])
        for k in range(K):
            writer.writerow([
                k + 1,
                f"{mode_r2[k]:.5f}",
                f"{mode_slopes[k]:.4f}",
                f"{mode_intercepts[k]:.4f}",
                f"{mode_mean_variances_nm2[k]:.4f}",
                f"{np.sqrt(mode_mean_variances_nm2[k]):.4f}",
                f"{mode_beta_75ma[k]:.4f}",
                f"{modal_stroke_rms_nm[k]:.2f}",
                f"{modal_stroke_pv_nm[k]:.2f}",
            ])
    print(f"[Analysis] Saved linearity summary table to: {summary_path}")

    return all_metrics


def _plot_linearity_curves(
    output_path: Path,
    unique_amps: List[float],
    mode_currents: List[List[float]],
    mode_deflections: List[List[float]],
    mode_slopes: List[float],
    mode_intercepts: List[float],
    mode_r2: List[float],
    K: int,
) -> None:
    """Plot multi-mode 5-point optical deflection linearity curves."""
    ncols = 4
    nrows = int(np.ceil(K / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.2 * nrows), sharex=True)
    axes = np.array(axes).reshape(-1)

    cur_line = np.linspace(0, max(unique_amps) * 1.05, 50)
    for k in range(K):
        ax = axes[k]
        ax.plot(mode_currents[k], mode_deflections[k], "o", color="#1f77b4", markersize=6, alpha=0.85, label="Measured")
        pred_line = mode_slopes[k] * cur_line + mode_intercepts[k]
        ax.plot(cur_line, pred_line, "--", color="#d62728", linewidth=1.5, label=f"Fit (R²={mode_r2[k]:.4f})")
        ax.set_title(f"Mode {k + 1} (SVD)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Deflection (nm RMS)", fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", fontsize=8, framealpha=0.85)

    for i in range(K, len(axes)):
        fig.delaxes(axes[i])

    for ax in axes[max(0, K - ncols):K]:
        ax.set_xlabel("Modal RMS Current (mA)", fontsize=10)

    fig.suptitle("M10 Active Mirror: 14-Mode SVD 5-Point Linearity Curves", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"[Plot] Saved linearity curves: {output_path}")


def _plot_gain_droop(
    output_path: Path,
    unique_amps: List[float],
    mode_droop_by_amp: Dict[float, List[float]],
    K: int,
) -> None:
    """Plot modal plant gain droop factor beta_k(I) across spatial harmonics."""
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, K))

    amps_arr = np.array(unique_amps)
    for k in range(K):
        betas = [mode_droop_by_amp[a][k] for a in unique_amps]
        ax.plot(amps_arr, betas, "-o", linewidth=1.8, markersize=5, color=colors[k], label=f"Mode {k + 1}")

    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.2, alpha=0.7, label="Nominal (β=1.0)")
    ax.axhspan(0.95, 1.05, color="green", alpha=0.08, label="Linear Regime (±5%)")

    ax.set_title("M10 Modal Plant Gain Droop Factor β_k(I) Across Currents", fontsize=13, fontweight="bold")
    ax.set_xlabel("Commanded Modal Current (mA RMS)", fontsize=11)
    ax.set_ylabel("Gain Droop Factor β_k(I) = ||Δz_k(I)||_2 / ||Δz_k(15mA)||_2", fontsize=11)
    ax.set_xticks(unique_amps)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, ncol=1)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"[Plot] Saved gain droop plot: {output_path}")


def _plot_variance_spectrum(
    output_path: Path,
    unique_amps: List[float],
    mode_variances_by_amp: Dict[float, List[float]],
    mode_mean_variances: List[float],
    K: int,
) -> None:
    """Plot duplicate-test repeatability variance spectrum across modes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    modes = np.arange(1, K + 1)

    # Left: Pooled standard deviation
    stds = [np.sqrt(v) for v in mode_mean_variances]
    ax1.bar(modes, stds, color="#2ca02c", alpha=0.85, edgecolor="black", linewidth=0.8)
    ax1.set_title("Pooled Repeatability Standard Deviation per Mode", fontsize=11, fontweight="bold")
    ax1.set_xlabel("SVD Mode Index", fontsize=10)
    ax1.set_ylabel("Repeatability σ_k (nm RMS)", fontsize=10)
    ax1.set_xticks(modes)
    ax1.grid(True, linestyle=":", alpha=0.6, axis="y")

    # Right: Variance across amplitudes
    cmap = plt.cm.viridis(np.linspace(0.15, 0.85, len(unique_amps)))
    bar_width = 0.8 / len(unique_amps)
    for idx, amp in enumerate(unique_amps):
        vars_amp = [np.sqrt(mode_variances_by_amp[amp][k]) for k in range(K)]
        offset = (idx - len(unique_amps) / 2.0 + 0.5) * bar_width
        ax2.bar(modes + offset, vars_amp, width=bar_width, color=cmap[idx], label=f"{amp:.0f} mA", alpha=0.85)

    ax2.set_title("Repeatability σ_k Across Current Amplitudes", fontsize=11, fontweight="bold")
    ax2.set_xlabel("SVD Mode Index", fontsize=10)
    ax2.set_ylabel("Repeatability σ_k (nm RMS)", fontsize=10)
    ax2.set_xticks(modes)
    ax2.grid(True, linestyle=":", alpha=0.6, axis="y")
    ax2.legend(title="Amplitude", fontsize=8)

    fig.suptitle("M10 Active Mirror: Duplicate-Test Repeatability Variance", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"[Plot] Saved variance spectrum: {output_path}")


def _plot_dynamic_range(
    output_path: Path,
    zernike_strokes: List[Dict[str, Any]],
    modal_strokes_rms: List[float],
    max_amp: float,
    K: int,
) -> None:
    """Plot dynamic correction stroke (nm RMS and PV) at maximum current."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Left: SVD Mode Stroke
    modes = np.arange(1, K + 1)
    ax1.bar(modes, modal_strokes_rms, color="#1f77b4", edgecolor="black", alpha=0.85)
    ax1.set_title(f"SVD Mode Stroke at {max_amp:.0f} mA RMS", fontsize=11, fontweight="bold")
    ax1.set_xlabel("SVD Mode Index", fontsize=10)
    ax1.set_ylabel("Optical Stroke (nm RMS)", fontsize=10)
    ax1.set_xticks(modes)
    ax1.grid(True, linestyle=":", alpha=0.6, axis="y")

    # Right: Zernike Dynamic Range (top active Zernikes Z5..Z22)
    top_z = zernike_strokes[:18]  # Z5..Z22
    z_labels = [f"Z{z['noll']}\n{z['name'][:10]}" for z in top_z]
    x = np.arange(len(top_z))
    width = 0.38

    rms_vals = [z["stroke_rms_nm"] for z in top_z]
    pv_vals = [z["stroke_pv_nm"] for z in top_z]

    ax2.bar(x - width / 2, rms_vals, width, label="nm RMS", color="#3b528b", alpha=0.9)
    ax2.bar(x + width / 2, pv_vals, width, label="nm PV (analytical)", color="#5ec962", alpha=0.9)

    ax2.set_title(f"Zernike Available Dynamic Range at {max_amp:.0f} mA RMS", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Zernike Mode", fontsize=10)
    ax2.set_ylabel("Optical Stroke (nm)", fontsize=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(z_labels, rotation=45, ha="right", fontsize=8)
    ax2.grid(True, linestyle=":", alpha=0.6, axis="y")
    ax2.legend(loc="upper right", fontsize=9)

    fig.suptitle("M10 Active Mirror: Dynamic Correction Stroke & Range", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"[Plot] Saved dynamic range plot: {output_path}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Multi-amplitude SVD linearity and range post-processing tool.")
    p.add_argument("--batch-dir", type=str, required=True, help="Path to weekend batch directory or run collection")
    p.add_argument("--output-dir", type=str, default="", help="Path to write analysis artifacts (default <batch-dir>/analysis)")
    p.add_argument("--num-modes", type=int, default=14, help="Number of SVD modes to analyze (default 14)")
    p.add_argument("--model-h5", type=str, default=str(MC_ROOT / "config" / "interaction_matrix.h5"), help="Nominal interaction matrix HDF5")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    batch_dir = Path(args.batch_dir).resolve()
    if not batch_dir.exists():
        print(f"[Error] Batch directory not found: {batch_dir}")
        return 1

    out_dir = Path(args.output_dir).resolve() if args.output_dir else batch_dir / "analysis"
    model_h5 = Path(args.model_h5).resolve() if args.model_h5 else None

    print("=" * 80)
    print(" LFAST PRIMARY MIRROR: SVD LINEARITY & RANGE POST-PROCESSING")
    print("=" * 80)
    print(f"Batch Directory : {batch_dir}")
    print(f"Output Directory: {out_dir}")
    print(f"Modes Analyzed  : {args.num_modes}")
    print()

    try:
        analyze_svd_linearity(
            batch_dir=batch_dir,
            output_dir=out_dir,
            num_modes=args.num_modes,
            model_h5_path=model_h5,
        )
        print("\n[SUCCESS] SVD multi-amplitude linearity analysis complete.")
        return 0
    except Exception as e:
        print(f"\n[FATAL ERROR] Linearity analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
