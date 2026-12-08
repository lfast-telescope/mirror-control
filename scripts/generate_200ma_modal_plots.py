"""
mirror_control.scripts.generate_200ma_modal_plots

Generates comprehensive summary plots for the 200 mA SVD modal characterization
and collaborative multi-actuator evaluation:
  1. new_200ma_svd_modal_gain_and_multipliers.png:
     Collaborative sensitivity vs standalone singular values & collaborative multiplier kappa_k.
  2. new_200ma_svd_modes_surface_maps.png:
     2x4 grid of 2D interferometric differential surface change for Modes 1-8.
  3. new_200ma_svd_intermode_creep_and_drift.png:
     Inter-mode cooldown relaxation and thermal hysteresis suppression.
  4. new_200ma_modal_deflection_spectrum.png:
     Realized optical deflection (nm RMS) vs standalone prediction at 6.0 mA RMS.

Output is saved exclusively to:
  C:\\Users\\lfast-admin\\Documents\\mirrors\\M10\\summary_plots\\200mA
"""

import argparse
import os
from pathlib import Path
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NUM_ACTUATORS = 24
NUM_ZERNIKE = 36


def remove_low_order(diff_map: np.ndarray) -> np.ndarray:
    """Fit and subtract piston, tip, tilt, and focus (Z1-Z4) on valid pupil."""
    valid = ~np.isnan(diff_map) & (diff_map != 0)
    if not np.any(valid):
        return diff_map

    ny, nx = diff_map.shape
    y, x = np.mgrid[:ny, :nx]
    x_valid = x[valid]
    y_valid = y[valid]

    xc = float(np.mean(x_valid))
    yc = float(np.mean(y_valid))
    r_max = float(np.max(np.sqrt((x_valid - xc) ** 2 + (y_valid - yc) ** 2)))
    if r_max == 0:
        return diff_map

    xn = (x_valid - xc) / r_max
    yn = (y_valid - yc) / r_max
    r2 = xn ** 2 + yn ** 2

    G = np.column_stack([np.ones_like(xn), xn, yn, 2.0 * r2 - 1.0])
    coeffs, _, _, _ = np.linalg.lstsq(G, diff_map[valid], rcond=None)

    cleaned = diff_map.copy()
    cleaned[valid] -= (G @ coeffs)
    return cleaned


def main():
    parser = argparse.ArgumentParser(description="Generate 200 mA SVD Modal Summary Figures")
    parser.add_argument("--run-dir", type=str, default=r"C:\Users\lfast-admin\Documents\mirrors\M10\20261030\run_100633")
    parser.add_argument("--out-dir", type=str, default=r"C:\Users\lfast-admin\Documents\mirrors\M10\summary_plots\200mA")
    parser.add_argument("--model-0p2A", type=str, default=r"C:\Users\lfast-admin\Documents\git\mirror_control\config\interaction_matrix_0p2A.h5")
    parser.add_argument("--model-legacy", type=str, default=r"C:\Users\lfast-admin\Documents\git\mirror_control\config\interaction_matrix.h5")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(" LOADING DATA FOR 200 mA MODAL CHARACTERIZATION PLOTS")
    print(f" Run Directory: {run_dir}")
    print(f" Output Directory: {out_dir}")
    print("=" * 80)

    # 1. Load modal response matrix and creep matrix
    resp_path = run_dir / "modal_response_matrix.npy"
    creep_path = run_dir / "creep_drift_matrix.npy"
    hist_path = run_dir / "metrology_history.csv"

    if not resp_path.exists():
        raise FileNotFoundError(f"Missing {resp_path}. Test run may still be in progress.")

    resp_matrix = np.load(resp_path)  # (36, num_modes) in m OPD / A
    creep_matrix = np.load(creep_path) if creep_path.exists() else np.zeros_like(resp_matrix)
    df_hist = pd.read_csv(hist_path) if hist_path.exists() else None

    num_modes = resp_matrix.shape[1]
    modes_idx = np.arange(1, num_modes + 1)

    # Collaborative sensitivity (nm OPD / A, Z5-Z36)
    # Norm across Z5 to Z36 (indices 4:36)
    sens_collab = np.linalg.norm(resp_matrix[4:36, :], axis=0) * 1e9  # nm/A

    # 2. Load singular values from models
    with h5py.File(args.model_0p2A, "r") as hf:
        s_0p2A = hf["singular_values_all"][:num_modes] * 1e9  # nm/A
    with h5py.File(args.model_legacy, "r") as hf:
        s_leg = hf["singular_values_all"][:num_modes] * 1e9  # nm/A

    # Collaborative multiplier kappa_k = S_collab / S_standalone
    multipliers = sens_collab / s_0p2A

    # Modal RMS deflection at 6.0 mA RMS: a_k = 0.006 * sqrt(24) A
    a_k = 0.006 * np.sqrt(NUM_ACTUATORS)
    defl_collab = a_k * sens_collab  # nm RMS
    defl_standalone = a_k * s_0p2A  # nm RMS

    # Creep RMS (nm, Z5-Z36)
    creep_rms = np.linalg.norm(creep_matrix[4:36, :], axis=0) * 1e9  # nm RMS

    print("\n[Summary Metrics]")
    for m in range(num_modes):
        print(f"  Mode {m+1:2d}: Standalone = {s_0p2A[m]:7.1f} nm/A | Collab = {sens_collab[m]:7.1f} nm/A | "
              f"Multiplier kappa = {multipliers[m]:5.2f}x | Deflection = {defl_collab[m]:6.2f} nm | Creep = {creep_rms[m]:5.2f} nm")

    # =========================================================================
    # PLOT 1: new_200ma_svd_modal_gain_and_multipliers.png
    # =========================================================================
    print("\n[Plot 1] Generating new_200ma_svd_modal_gain_and_multipliers.png...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), dpi=300)

    # Panel 1: Sensitivities (Log scale)
    ax1.plot(modes_idx, sens_collab, "o-", color="#1f77b4", linewidth=2.2, markersize=7,
             label=r"Collaborative Realized Gain ($S_{k,\mathrm{collab}}$, 6 mA RMS)")
    ax1.plot(modes_idx, s_0p2A, "s--", color="#2ca02c", linewidth=2.0, markersize=6,
             label=r"Standalone SVD Model ($I_{\mathrm{choice}} = 0.20\ \mathrm{A}$)")
    ax1.plot(modes_idx, s_leg, "d:", color="#ff7f0e", linewidth=1.8, markersize=6, alpha=0.85,
             label=r"Legacy Standalone Model ($I_{\mathrm{choice}} = 0.60\ \mathrm{A}$)")

    ax1.set_xlabel("SVD Mode Index", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Optical Sensitivity (nm RMS / A, Z5–Z36)", fontsize=11, fontweight="bold")
    ax1.set_title("Modal Optical Gain: Collaborative vs. Standalone", fontsize=12, fontweight="bold")
    ax1.set_xticks(modes_idx)
    ax1.grid(True, which="both", linestyle=":", alpha=0.6)
    ax1.set_yscale("log")
    ax1.legend(loc="upper right", frameon=True, fontsize=9.2)

    # Panel 2: Collaborative Multiplier & Recommended Loop Gain
    bars = ax2.bar(modes_idx, multipliers, width=0.55, color="#3b528b", edgecolor="black", alpha=0.85,
                   label=r"Realized Multiplier $\kappa_k = S_{k,\mathrm{collab}} / \sigma_k$")
    ax2.axhline(1.0, color="gray", linestyle="--", linewidth=1.2, label=r"Standalone Baseline ($\kappa = 1.0$)")

    # Annotate multiplier values above bars
    for bar in bars:
        h = bar.get_height()
        ax2.annotate(f"{h:.2f}x",
                     xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 4), textcoords="offset points",
                     ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    # Highlight recommended loop gain
    g_opt = 0.70 / multipliers[0]
    ax2.text(0.04, 0.92,
             f"Primary Mode Multiplier: $\kappa_1 = {multipliers[0]:.2f}\\times$\n"
             f"Target Effective Closed-Loop Gain: $g_{{\mathrm{{eff}}}} \\approx 0.70$\n"
             f"$\mathbf{{Recommended\ On\text{{-}}Sky\ Loop\ Gain:\ g_{{\mathrm{{optimal}}}} = {g_opt:.3f}}}$",
             transform=ax2.transAxes, fontsize=10, fontweight="bold",
             verticalalignment="top",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#fff2cc", edgecolor="#d6b656", alpha=0.95))

    ax2.set_xlabel("SVD Mode Index", fontsize=11, fontweight="bold")
    ax2.set_ylabel(r"Collaborative Multiplier $\kappa_k$", fontsize=11, fontweight="bold")
    ax2.set_title("Collaborative Coupling Multiplier & Loop Gain Recommendation", fontsize=12, fontweight="bold")
    ax2.set_xticks(modes_idx)
    ax2.set_ylim(0, max(multipliers) * 1.25)
    ax2.grid(True, linestyle=":", alpha=0.6, axis="y")
    ax2.legend(loc="lower right", frameon=True, fontsize=9.2)

    fig.tight_layout()
    p1_path = out_dir / "new_200ma_svd_modal_gain_and_multipliers.png"
    fig.savefig(p1_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {p1_path}")

    # =========================================================================
    # PLOT 2: new_200ma_svd_modes_surface_maps.png (2x4 Grid)
    # =========================================================================
    print("\n[Plot 2] Generating new_200ma_svd_modes_surface_maps.png...")
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.5), dpi=250)
    axes_flat = axes.flatten()
    cmap = plt.cm.RdBu_r
    cmap.set_bad(color="white")

    # Extract differential surface maps from steps
    surfaces = []
    rms_vals = []
    pv_vals = []
    for m in range(num_modes):
        step_push = 3 * m + 1
        step_pull = 3 * m + 2
        p_push = run_dir / f"step_{step_push}" / "averaged_surface.npy"
        p_pull = run_dir / f"step_{step_pull}" / "averaged_surface.npy"

        if p_push.exists() and p_pull.exists():
            arr_push = np.load(p_push)
            arr_pull = np.load(p_pull)
            diff_nm = 0.5 * (arr_push - arr_pull) * 1000.0
            cleaned_nm = remove_low_order(diff_nm)
            valid = ~np.isnan(cleaned_nm)
            rms = float(np.sqrt(np.mean(cleaned_nm[valid] ** 2)))
            pv = float(np.max(cleaned_nm[valid]) - np.min(cleaned_nm[valid]))
        else:
            cleaned_nm = np.full((500, 500), np.nan)
            rms = 0.0
            pv = 0.0

        surfaces.append(cleaned_nm)
        rms_vals.append(rms)
        pv_vals.append(pv)

    # Use unified symmetric colorscale based on 98th percentile
    vmax = float(np.percentile([r for r in rms_vals if r > 0], 90) * 2.8) if any(r > 0 for r in rms_vals) else 250.0
    vmax = max(100.0, min(vmax, 800.0))

    im = None
    for m in range(num_modes):
        ax = axes_flat[m]
        data = surfaces[m]
        im = ax.imshow(data, cmap=cmap, vmin=-vmax, vmax=+vmax, origin="lower")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Mode {m+1}\nRMS: {rms_vals[m]:.1f} nm | PV: {pv_vals[m]:.1f} nm",
                     fontsize=10.5, fontweight="bold", pad=6)

    fig.subplots_adjust(left=0.04, right=0.89, top=0.88, bottom=0.06, wspace=0.10, hspace=0.25)
    cbar_ax = fig.add_axes([0.91, 0.15, 0.02, 0.70])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label(r"Differential Surface Change $\Delta W$ (nm, Z1–Z4 Subtracted)", fontsize=11, fontweight="bold", labelpad=10)
    cbar.ax.tick_params(labelsize=10)

    fig.suptitle("M10 Active Mirror: Calibrated 200 mA SVD Modes 1–8 Differential Surface Deflection\n"
                 "(Interferometric Push–Pull at 6.0 mA RMS, Unified Colorscale ±{:.0f} nm)".format(vmax),
                 fontsize=13, fontweight="bold", y=0.96)

    p2_path = out_dir / "new_200ma_svd_modes_surface_maps.png"
    fig.savefig(p2_path, dpi=250)
    plt.close(fig)
    print(f"Saved: {p2_path}")

    # =========================================================================
    # PLOT 3: new_200ma_svd_intermode_creep_and_drift.png
    # =========================================================================
    print("\n[Plot 3] Generating new_200ma_svd_intermode_creep_and_drift.png...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=300)

    # Subplot 1: Creep per Mode
    ax1.plot(modes_idx, creep_rms, "o-", color="#d62728", linewidth=2.0, markersize=7,
             label="Inter-Mode Cooldown Creep (Z5–Z36)")
    ax1.axhline(np.mean(creep_rms), color="black", linestyle="--", linewidth=1.2,
                label=f"Mean Creep: {np.mean(creep_rms):.1f} nm RMS")
    ax1.set_xlabel("SVD Mode Index", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Residual Creep / Drift (nm RMS)", fontsize=11, fontweight="bold")
    ax1.set_title("Inter-Mode Cooldown Relaxation Creep (0 A Cooldown)", fontsize=12, fontweight="bold")
    ax1.set_xticks(modes_idx)
    ax1.set_ylim(0, max(max(creep_rms) * 1.3, 100))
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", frameon=True, fontsize=9.5)

    # Subplot 2: Cumulative Baseline Evolution from Metrology History
    if df_hist is not None:
        t_min = df_hist["elapsed_s"].values / 60.0
        cool_mask = df_hist["step"] % 3 == 0
        df_cool = df_hist[cool_mask]
        t_cool_min = df_cool["elapsed_s"].values / 60.0
        surf_rms_cool = df_cool["residual_rms_nm"].values

        ax2.plot(t_cool_min, surf_rms_cool, "s-", color="#2ca02c", linewidth=2.0, markersize=6,
                 label="Cooldown Residual Surface RMS")
        ax2.set_xlabel("Elapsed Time (minutes)", fontsize=11, fontweight="bold")
        ax2.set_ylabel("Optical Residual (nm RMS)", fontsize=11, fontweight="bold")
        ax2.set_title("Baseline Surface Stability Across Modal Execution", fontsize=12, fontweight="bold")
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend(loc="upper right", frameon=True, fontsize=9.5)
    else:
        ax2.text(0.5, 0.5, "Metrology history telemetry not available", ha="center", va="center")

    fig.tight_layout()
    p3_path = out_dir / "new_200ma_svd_intermode_creep_and_drift.png"
    fig.savefig(p3_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {p3_path}")

    # =========================================================================
    # PLOT 4: new_200ma_modal_deflection_spectrum.png
    # =========================================================================
    print("\n[Plot 4] Generating new_200ma_modal_deflection_spectrum.png...")
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=300)
    width = 0.35
    ax.bar(modes_idx - width / 2, defl_collab, width, label=r"Measured Collaborative Deflection ($6.0\ \mathrm{mA\ RMS}$)",
           color="#1f77b4", edgecolor="black", alpha=0.85)
    ax.bar(modes_idx + width / 2, defl_standalone, width, label=r"Predicted Standalone Deflection ($a_k \cdot \sigma_k$)",
           color="#aec7e8", edgecolor="black", alpha=0.85)

    for i in range(num_modes):
        ax.annotate(f"{defl_collab[i]:.1f} nm",
                    xy=(modes_idx[i] - width / 2, defl_collab[i]),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xlabel("SVD Mode Index", fontsize=11, fontweight="bold")
    ax.set_ylabel("Modal Optical Deflection (nm RMS, Z5–Z36)", fontsize=11, fontweight="bold")
    ax.set_title("M10 Active Mirror: Modal Optical Authority at 6.0 mA RMS\n"
                 "(Collaborative Multi-Actuator Unison vs. Standalone Linear Prediction)",
                 fontsize=12, fontweight="bold", pad=10)
    ax.set_xticks(modes_idx)
    ax.set_ylim(0, max(defl_collab) * 1.22)
    ax.grid(True, linestyle=":", alpha=0.6, axis="y")
    ax.legend(loc="upper right", frameon=True, fontsize=9.5)

    fig.tight_layout()
    p4_path = out_dir / "new_200ma_modal_deflection_spectrum.png"
    fig.savefig(p4_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {p4_path}")

    print("\n" + "=" * 80)
    print(" ALL 200 mA MODAL PLOTS SUCCESSFULLY GENERATED IN:")
    print(f" {out_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
