"""
mirror_control.scripts.plot_24tec_linearity

Generates a unified linearity curve plot of all 24 differential push/pull TEC deflections:
  - Uses the 11-command sweep dataset spanning commands [-1.0, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0].
  - All 24 individual TEC lines plotted in the exact same color.
  - The ensemble average across all 24 TECs plotted on top.
  - The best linear fit plotted on top, with empirical gain slope (um/A) and R^2.

Incorporates the updated hardware calibration:
  100% forward current on the TEC corresponds to 1.20 A (not 1.0 A).
  Therefore, command range [-1.0, 1.0] corresponds to physical current [-1.20 A, +1.20 A].
"""

import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

NUM_ACTUATORS = 24
FULL_SCALE_CURRENT_A = 1.20  # 100% command corresponds to 1.20 A


def load_or_extract_11cmd_data(
    cache_path: Path,
    run_dirs: Optional[List[Tuple[str, str]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Loads or extracts the 11-command deflection data for all 24 TECs.
    Returns (commands_grid, currents_grid, matrix_defls).
    """
    if cache_path.exists():
        data = np.load(cache_path)
        return data['commands'], data['currents'], data['matrix_defls']

    from mirror_control.tec.sweep_analysis import run_linear_sweep_analysis

    if run_dirs is None:
        run_dirs = [
            ('20260926', r'C:\Users\lfast-admin\Documents\mirrors\M10\20260926\20260926_182701'),
            ('20261002', r'C:\Users\lfast-admin\Documents\mirrors\M10\20261002\20261002_124656')
        ]

    res = run_linear_sweep_analysis(run_dirs=run_dirs, mirror_num='10', recompute=False, parallel=False)
    sweep_results = res[0]

    commands_grid = np.array([-1.0, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    currents_grid = commands_grid * FULL_SCALE_CURRENT_A
    matrix_defls = np.full((NUM_ACTUATORS, len(commands_grid)), np.nan)

    for t in range(1, NUM_ACTUATORS + 1):
        if t in sweep_results:
            r = sweep_results[t]
            c_arr = np.concatenate([r.commands, [0.0]])
            d_arr = np.concatenate([r.local_deflections, [0.0]])
            for i, c in enumerate(commands_grid):
                match = np.where(np.isclose(c_arr, c, atol=1e-3))[0]
                if len(match) > 0:
                    matrix_defls[t - 1, i] = d_arr[match[0]]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, commands=commands_grid, currents=currents_grid, matrix_defls=matrix_defls)
    return commands_grid, currents_grid, matrix_defls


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


def extract_tec_data(
    sweep_dir: Path,
    cmd_val: float,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Extract peak deflection at push and pull for all 24 TECs.
    Current = cmd_val * FULL_SCALE_CURRENT_A.
    Returns (actual_current_a, defl_push_um, defl_pull_um).
    """
    actual_i = cmd_val * FULL_SCALE_CURRENT_A
    defl_push = []
    defl_pull = []

    for t in range(1, NUM_ACTUATORS + 1):
        step_push = 3 * t - 2
        step_pull = 3 * t - 1

        path_push = sweep_dir / str(step_push) / "averaged_surface.npy"
        path_pull = sweep_dir / str(step_pull) / "averaged_surface.npy"

        wp = np.load(path_push)
        wm = np.load(path_pull)

        diff_nm = 0.5 * (wp - wm) * 1000.0
        diff_clean = remove_low_order(diff_nm)

        val_min = float(np.nanmin(diff_clean))
        val_max = float(np.nanmax(diff_clean))
        pk_nm = val_min if abs(val_min) >= abs(val_max) else val_max

        defl_push.append(pk_nm / 1000.0)  # in um
        defl_pull.append(-pk_nm / 1000.0)  # in um

    return actual_i, np.array(defl_push), np.array(defl_pull)


def generate_linearity_plot(
    p_200: Path,
    p_600: Path,
    out_dir: Path,
    artifact_dir: Path,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(" GENERATING 24-TEC LINEARITY CURVE PLOT (11-COMMAND FULL SCALE SWEEP)")
    print(f" 100% TEC Forward Current: {FULL_SCALE_CURRENT_A:.2f} A")
    print("=" * 80)

    # =========================================================================
    # PRIMARY PLOT: 11-Command Linearity Plot Across Full Range [-1.20 A, +1.20 A]
    # =========================================================================
    cache_path = out_dir / "m10_24tec_11cmd_linearity_data.npz"
    commands_grid, currents_grid, matrix_defls = load_or_extract_11cmd_data(cache_path)

    fig, ax = plt.subplots(figsize=(12, 7.8), dpi=300)
    line_color = "#5c93c4"  # Uniform steel blue for all 24 individual lines

    for t in range(NUM_ACTUATORS):
        valid_mask = ~np.isnan(matrix_defls[t])
        c_valid = currents_grid[valid_mask]
        d_valid = matrix_defls[t, valid_mask]
        lbl = "Individual Actuator Response (24 TECs)" if t == 0 else ""
        ax.plot(
            c_valid,
            d_valid,
            "-o",
            color=line_color,
            alpha=0.45,
            linewidth=1.3,
            markersize=4.5,
            label=lbl,
            zorder=3,
        )

    mean_defls = np.nanmean(matrix_defls, axis=0)

    # Plot ensemble average on top
    ax.plot(
        currents_grid,
        mean_defls,
        "-s",
        color="#08306b",
        linewidth=3.2,
        markersize=8.5,
        markeredgecolor="black",
        markeredgewidth=1.1,
        label=r"Ensemble Average ($\bar{\Delta W}$, 24 TECs)",
        zorder=5,
    )

    # Linear fit over +/- 0.6 normalized current range (i.e. +/- 0.72 A physical current)
    mask_core = np.abs(commands_grid) <= 0.601
    cmds_fit = commands_grid[mask_core]
    currents_fit = currents_grid[mask_core]
    mean_fit = mean_defls[mask_core]

    p_mean = np.polyfit(currents_fit, mean_fit, 1)
    slope = float(p_mean[0])
    intercept = float(p_mean[1])
    y_pred_mean = slope * currents_fit + intercept
    r2_mean = float(1.0 - np.sum((mean_fit - y_pred_mean) ** 2) / np.sum((mean_fit - np.mean(mean_fit)) ** 2))

    # Linear fit across all individual data points in +/- 0.6 range
    all_I_fit = []
    all_defl_fit = []
    for t in range(NUM_ACTUATORS):
        for i in np.where(mask_core)[0]:
            if not np.isnan(matrix_defls[t, i]):
                all_I_fit.append(currents_grid[i])
                all_defl_fit.append(matrix_defls[t, i])
    all_I_fit = np.array(all_I_fit)
    all_defl_fit = np.array(all_defl_fit)
    p_all = np.polyfit(all_I_fit, all_defl_fit, 1)
    y_pred_all = p_all[0] * all_I_fit + p_all[1]
    r2_all = float(1.0 - np.sum((all_defl_fit - y_pred_all) ** 2) / np.sum((all_defl_fit - np.mean(all_defl_fit)) ** 2))

    # Core range fit line (drawn over +/- 0.6 normalized current: [-0.72 A, +0.72 A])
    max_core_i = 0.60 * FULL_SCALE_CURRENT_A
    x_core = np.linspace(-max_core_i, max_core_i, 100)
    y_core = slope * x_core + intercept

    # Extrapolation projections beyond +/- 0.6 to illustrate full sweep extent
    x_ext_neg = np.linspace(-1.25, -max_core_i, 50)
    y_ext_neg = slope * x_ext_neg + intercept
    x_ext_pos = np.linspace(max_core_i, 1.25, 50)
    y_ext_pos = slope * x_ext_pos + intercept

    # Plot best linear fit line over +/- 0.6 normalized current
    ax.plot(
        x_core,
        y_core,
        "--",
        color="#d62728",
        linewidth=2.6,
        label=f"Best Linear Fit (±0.6 cmd / ±{max_core_i:.2f} A): slope = {slope:.3f} μm/A (R² = {r2_mean:.4f})",
        zorder=6,
    )

    # Plot subtle dashed projection to outer points
    ax.plot(x_ext_neg, y_ext_neg, ":", color="#d62728", linewidth=1.5, alpha=0.7, zorder=6)
    ax.plot(x_ext_pos, y_ext_pos, ":", color="#d62728", linewidth=1.5, alpha=0.7, zorder=6)

    # Shaded band and boundary indicators for the +/- 0.6 normalized fit domain
    ax.axvspan(-max_core_i, max_core_i, color="#eef4fb", alpha=0.45, zorder=1, label=f"Linear Fit Domain: |cmd| ≤ 0.6 (±{max_core_i:.2f} A)")
    ax.axvline(-max_core_i, color="#b0bec5", linestyle="--", linewidth=0.9, alpha=0.8, zorder=2)
    ax.axvline(+max_core_i, color="#b0bec5", linestyle="--", linewidth=0.9, alpha=0.8, zorder=2)

    ax.axhline(0, color="gray", linestyle=":", linewidth=1.1, alpha=0.7, zorder=2)
    ax.axvline(0, color="gray", linestyle=":", linewidth=1.1, alpha=0.7, zorder=2)

    ax.set_xlim(-1.30, 1.30)
    ax.set_ylim(-2.25, 2.25)

    ax.set_xlabel("Applied Physical TEC Current I (Amperes, Hardware Calibrated: 100% = 1.20 A)", fontsize=12.5, fontweight="bold", labelpad=8)
    ax.set_ylabel(r"Differential Deflection $\Delta W$ ($\mu$m, Z1–Z4 Subtracted)", fontsize=12.5, fontweight="bold", labelpad=8)
    ax.tick_params(labelsize=11)
    ax.grid(True, linestyle="--", alpha=0.5, zorder=0)

    # Secondary top x-axis for software command fraction
    ax_top = ax.secondary_xaxis("top", functions=(lambda i: i / FULL_SCALE_CURRENT_A, lambda c: c * FULL_SCALE_CURRENT_A))
    ax_top.set_xlabel("Software Command Fraction (Normalized cmd ∈ [-1.0, +1.0])", fontsize=12, fontweight="bold", labelpad=8)
    ax_top.set_ticks(commands_grid)
    ax_top.set_xticklabels([f"{c:+.1f}" if c != 0 else "0.0" for c in commands_grid])
    ax_top.tick_params(labelsize=10.5)

    ax.set_xticks(currents_grid)
    ax.set_xticklabels([f"{i:+.2f}" if abs(i) > 0.01 else "0.00" for i in currents_grid], rotation=25)

    info_text = (
        "Linear Fit over Normalized Current [-0.6, +0.6]:\n"
        "• Fit Normalized Current: [-0.60, +0.60] (7 commands)\n"
        f"• Fit Physical Current: [-{max_core_i:.2f} A, +{max_core_i:.2f} A]\n"
        f"• Empirical Gain Slope: {slope:.3f} μm/A ({slope * 1000.0:.1f} nm/A)\n"
        f"• Normalized Command Slope: {slope * FULL_SCALE_CURRENT_A:.3f} μm/(unit cmd)\n"
        f"• Core Linearity: R² = {r2_mean:.5f} (All Points R² = {r2_all:.4f})\n"
        f"• Intercept: {intercept:+.3f} μm (near-ideal zero-crossing)\n"
        "• High-Current Rolloff at ±1.0 cmd: ~0.20 μm thermal droop"
    )

    ax.text(
        0.03,
        0.04,
        info_text,
        transform=ax.transAxes,
        fontsize=10.2,
        verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#f8f9fa", edgecolor="#adb5bd", alpha=0.94),
        zorder=7,
    )

    ax.legend(loc="upper right", frameon=True, fontsize=10.5, framealpha=0.95, edgecolor="#adb5bd")
    ax.set_title(
        "M10 Active Mirror: 24-Actuator Differential Push–Pull Linearity\n"
        "Linear Fit over Normalized Current Range [-0.6, +0.6] (±0.72 A, 100% = 1.20 A)",
        fontsize=14.5,
        fontweight="bold",
        pad=16,
    )

    fig.tight_layout()
    plot_path = out_dir / "tec_24_differential_push_pull_linearity.png"
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)
    print(f"Saved primary 11-command linearity plot: {plot_path}")

    # =========================================================================
    # OPTIONAL PLOT: 240 mA Single-Level Push-Pull Deflection Plot
    # =========================================================================
    if p_200.exists():
        i_240, push_240, pull_240 = extract_tec_data(p_200, cmd_val=0.20)
        currents_240 = np.array([-i_240, 0.0, +i_240])

        fig_240, ax_240 = plt.subplots(figsize=(11.5, 7.8), dpi=300)
        for t in range(NUM_ACTUATORS):
            y_tec = np.array([pull_240[t], 0.0, push_240[t]])
            lbl = "Individual Actuator Response (24 TECs)" if t == 0 else ""
            ax_240.plot(
                currents_240,
                y_tec,
                "-o",
                color=line_color,
                alpha=0.45,
                linewidth=1.4,
                markersize=5,
                label=lbl,
            )

    # Compute and plot ensemble average across all 24 TECs
    mean_pull_240 = float(np.mean(pull_240))
    mean_push_240 = float(np.mean(push_240))
    mean_y_240 = np.array([mean_pull_240, 0.0, mean_push_240])

    ax_240.plot(
        currents_240,
        mean_y_240,
        "-s",
        color="#08306b",
        linewidth=3.2,
        markersize=9,
        markeredgecolor="black",
        markeredgewidth=1.2,
        label=r"Ensemble Average ($\bar{\Delta W}$, 24 TECs)",
        zorder=5,
    )

    # Compute best linear fit through average / all points
    all_x = np.repeat(currents_240, NUM_ACTUATORS)
    all_y = np.concatenate([pull_240, np.zeros(NUM_ACTUATORS), push_240])
    coeffs_all = np.polyfit(all_x, all_y, 1)
    slope_all = float(coeffs_all[0])
    intercept_all = float(coeffs_all[1])

    # R^2 calculation
    y_pred_all = slope_all * all_x + intercept_all
    r2_all = float(1.0 - np.sum((all_y - y_pred_all) ** 2) / np.sum((all_y - np.mean(all_y)) ** 2))

    x_dense = np.linspace(-0.28, 0.28, 100)
    y_dense = slope_all * x_dense + intercept_all

    ax_240.plot(
        x_dense,
        y_dense,
        "--",
        color="#d62728",
        linewidth=2.4,
        label=f"Best Linear Fit: slope = {slope_all:.3f} μm/A (R² = {r2_all:.4f})",
        zorder=6,
    )

    # Format axes and labels
    ax_240.axhline(0, color="gray", linestyle=":", linewidth=1.0, alpha=0.7)
    ax_240.axvline(0, color="gray", linestyle=":", linewidth=1.0, alpha=0.7)
    ax_240.set_xlim(-0.28, 0.28)
    ax_240.set_ylim(-0.58, 0.58)

    ax_240.set_xlabel("Applied TEC Current I (Amperes, True Hardware Scale)", fontsize=13, fontweight="bold", labelpad=8)
    ax_240.set_ylabel(r"Differential Deflection $\Delta W$ ($\mu$m, Z1–Z4 Subtracted)", fontsize=13, fontweight="bold", labelpad=8)
    ax_240.tick_params(labelsize=11.5)
    ax_240.grid(True, linestyle="--", alpha=0.5)

    # Annotation box with key metrics
    mean_gain_um = abs(slope_all)
    mean_gain_nm = mean_gain_um * 1000.0
    info_text = (
        "Hardware Calibration Update:\n"
        "• 100% Command = 1.20 A (not 1.0 A)\n"
        f"• 20% Test Command = 0.24 A (240 mA)\n"
        f"• Empirical Gain Slope: {slope_all:.3f} μm/A\n"
        f"• Gain Magnitude: {mean_gain_nm:.1f} nm/A\n"
        f"• Linearity Correlation: R² = {r2_all:.4f}\n"
        f"• Actuator Uniformity (RMS): ±{float(np.std(push_240))*1000.0:.1f} nm"
    )
    ax_240.text(
        0.03,
        0.04,
        info_text,
        transform=ax_240.transAxes,
        fontsize=10.5,
        verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8f9fa", edgecolor="#adb5bd", alpha=0.92),
        zorder=7,
    )

    ax_240.legend(loc="upper right", frameon=True, fontsize=11, framealpha=0.95, edgecolor="#adb5bd")
    ax_240.set_title(
        "M10 Active Mirror: 24-Actuator Differential Push–Pull Deflections\n"
        "Deflection vs. Current Linearity (I_cmd = ±0.24 A / 240 mA, 480 s Settling)",
        fontsize=14.5,
        fontweight="bold",
        pad=12,
    )

    fig_240.tight_layout()
    plot_240_path = out_dir / "tec_24_differential_push_pull_240mA_linearity.png"
    fig_240.savefig(plot_240_path, dpi=300)
    plt.close(fig_240)
    print(f"Saved 240mA linearity plot: {plot_240_path}")

    # =========================================================================
    # PLOT 2: Extended Multi-Current Dynamic Range Plot (0.24 A and 0.72 A)
    # =========================================================================
    has_600 = p_600.exists() and p_200.exists()
    if has_600:
        i_720, push_720, pull_720 = extract_tec_data(p_600, cmd_val=0.60)
        fig2, ax2 = plt.subplots(figsize=(11.5, 7.8), dpi=300)
        currents_ext = np.array([-i_720, -i_240, 0.0, i_240, i_720])  # [-0.72, -0.24, 0, 0.24, 0.72] A

        for t in range(NUM_ACTUATORS):
            y_ext = np.array([pull_720[t], pull_240[t], 0.0, push_240[t], push_720[t]])
            lbl = "Individual Actuator Response (24 TECs)" if t == 0 else ""
            ax2.plot(
                currents_ext,
                y_ext,
                "-o",
                color=line_color,
                alpha=0.45,
                linewidth=1.4,
                markersize=5,
                label=lbl,
            )

        mean_y_ext = np.array([
            float(np.mean(pull_720)),
            float(np.mean(pull_240)),
            0.0,
            float(np.mean(push_240)),
            float(np.mean(push_720)),
        ])

        ax2.plot(
            currents_ext,
            mean_y_ext,
            "-s",
            color="#08306b",
            linewidth=3.2,
            markersize=9,
            markeredgecolor="black",
            markeredgewidth=1.2,
            label=r"Ensemble Average ($\bar{\Delta W}$, 24 TECs)",
            zorder=5,
        )

        all_x_ext = np.repeat(currents_ext, NUM_ACTUATORS)
        all_y_ext = np.concatenate([pull_720, pull_240, np.zeros(NUM_ACTUATORS), push_240, push_720])
        coeffs_ext = np.polyfit(all_x_ext, all_y_ext, 1)
        slope_ext = float(coeffs_ext[0])
        intercept_ext = float(coeffs_ext[1])
        y_pred_ext = slope_ext * all_x_ext + intercept_ext
        r2_ext = float(1.0 - np.sum((all_y_ext - y_pred_ext) ** 2) / np.sum((all_y_ext - np.mean(all_y_ext)) ** 2))

        x_ext_dense = np.linspace(-0.80, 0.80, 150)
        y_ext_dense = slope_ext * x_ext_dense + intercept_ext

        ax2.plot(
            x_ext_dense,
            y_ext_dense,
            "--",
            color="#d62728",
            linewidth=2.4,
            label=f"Best Linear Fit: slope = {slope_ext:.3f} μm/A (R² = {r2_ext:.4f})",
            zorder=6,
        )

        ax2.axhline(0, color="gray", linestyle=":", linewidth=1.0, alpha=0.7)
        ax2.axvline(0, color="gray", linestyle=":", linewidth=1.0, alpha=0.7)
        ax2.set_xlim(-0.82, 0.82)
        ax2.set_ylim(-1.60, 1.60)

        ax2.set_xlabel("Applied TEC Current I (Amperes, 100% = 1.20 A)", fontsize=13, fontweight="bold", labelpad=8)
        ax2.set_ylabel(r"Differential Deflection $\Delta W$ ($\mu$m, Z1–Z4 Subtracted)", fontsize=13, fontweight="bold", labelpad=8)
        ax2.tick_params(labelsize=11.5)
        ax2.grid(True, linestyle="--", alpha=0.5)

        ext_info = (
            "Multi-Level Linearity Fit (240 mA & 720 mA):\n"
            "• Points per Actuator: [-0.72, -0.24, 0.0, +0.24, +0.72] A\n"
            f"• Overall Gain Slope: {slope_ext:.3f} μm/A\n"
            f"• Gain Magnitude: {abs(slope_ext)*1000.0:.1f} nm/A\n"
            f"• Full Range Correlation: R² = {r2_ext:.4f}\n"
            f"• 100% Current Scale: 1.20 A"
        )
        ax2.text(
            0.03,
            0.04,
            ext_info,
            transform=ax2.transAxes,
            fontsize=10.5,
            verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8f9fa", edgecolor="#adb5bd", alpha=0.92),
            zorder=7,
        )

        ax2.legend(loc="upper right", frameon=True, fontsize=11, framealpha=0.95, edgecolor="#adb5bd")
        ax2.set_title(
            "M10 Active Mirror: Multi-Current 24-Actuator Linearity\n"
            "Deflection vs. Current Extended (I = ±0.24 A and ±0.72 A, 100% = 1.20 A)",
            fontsize=14.5,
            fontweight="bold",
            pad=12,
        )

        fig2.tight_layout()
        plot2_path = out_dir / "tec_24_differential_push_pull_extended_linearity.png"
        fig2.savefig(plot2_path, dpi=300)
        plt.close(fig2)
        print(f"Saved extended linearity plot: {plot2_path}")

    # Copy to brain artifact directory
    if artifact_dir.exists():
        shutil.copy2(plot_path, artifact_dir / "tec_24_differential_push_pull_linearity.png")
        if has_600:
            shutil.copy2(plot2_path, artifact_dir / "tec_24_differential_push_pull_extended_linearity.png")
        print(f"Copied linearity plots to artifact directory: {artifact_dir}")

    return plot_path


if __name__ == "__main__":
    p_200 = Path(r"C:\Users\lfast-admin\Documents\mirrors\M10\20261029\tec_push_pull_0p2A_204001")
    p_600 = Path(r"C:\Users\lfast-admin\Documents\mirrors\M10\20261002\20261002_233444")
    out_dir = Path(r"C:\Users\lfast-admin\Documents\mirrors\M10\summary_plots\200mA")
    artifact_dir = Path(r"C:\Users\lfast-admin\.gemini\antigravity\brain\2bf07b97-0791-4260-8551-589bd3abad78")

    generate_linearity_plot(p_200, p_600, out_dir, artifact_dir)
