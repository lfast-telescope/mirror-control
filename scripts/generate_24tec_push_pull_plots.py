"""
mirror_control.scripts.generate_24tec_push_pull_plots

Generates a publication-grade 24-panel figure displaying all 24 differential push-pull
actuator influence deflections from the 200 mA (240 mA actual) characterization sweep:
  tec_push_pull_0p2A_204001 (October 29-30, 2026).

Hardware Calibration Update:
  100% forward current on the TEC corresponds to 1.20 A (not 1.0 A).
  The 20% test command (0.2000) corresponds to 0.24 A (240 mA).

Each subplot displays the 2D interferometric differential deflection map:
    Delta W = 0.5 * (W_push - W_pull)
scaled to the exact same colorscale across all 24 panels.
"""

import argparse
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

NUM_ACTUATORS = 24
FULL_SCALE_CURRENT_A = 1.20  # 100% forward current corresponds to 1.2 A (not 1.0 A)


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


def find_actuator_peak(cleaned_map: np.ndarray) -> Tuple[int, int, float]:
    """Find peak deflection coordinate (row, col) and signed value."""
    v = ~np.isnan(cleaned_map)
    if not np.any(v):
        return (0, 0, 0.0)
    masked_zero = np.where(v, cleaned_map, 0.0)
    min_idx = np.unravel_index(np.argmin(masked_zero), cleaned_map.shape)
    max_idx = np.unravel_index(np.argmax(masked_zero), cleaned_map.shape)
    val_min = float(cleaned_map[min_idx])
    val_max = float(cleaned_map[max_idx])
    if abs(val_min) >= abs(val_max):
        return (int(min_idx[0]), int(min_idx[1]), val_min)
    else:
        return (int(max_idx[0]), int(max_idx[1]), val_max)


def generate_24tec_plots(
    sweep_dir: Path,
    out_dir: Path,
    vmax_cleaned: float = 350.0,
    flip_vertical: bool = True,
    cmd_val: float = 0.20,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    actual_i = cmd_val * FULL_SCALE_CURRENT_A
    actual_ma = actual_i * 1000.0

    print("=" * 80)
    print(" GENERATING 24-TEC DIFFERENTIAL PUSH-PULL DEFLECTION FIGURE")
    print(f" Sweep Directory: {sweep_dir}")
    print(f" Output Directory: {out_dir}")
    print(f" Hardware Calibration: 100% = {FULL_SCALE_CURRENT_A:.2f} A | Command {cmd_val:.2f} -> {actual_i:.2f} A ({actual_ma:.0f} mA)")
    print(f" Flip Vertical: {flip_vertical} (Canonical CAD/Mirror coordinate system)")
    print("=" * 80)

    # 1. Load push and pull wavefronts for all 24 TECs
    surfaces_cleaned = []
    surfaces_raw = []
    rms_cleaned_list = []
    pv_cleaned_list = []
    rms_raw_list = []
    pv_raw_list = []
    peak_coords = []

    for t in range(1, NUM_ACTUATORS + 1):
        step_push = 3 * t - 2
        step_pull = 3 * t - 1

        path_push = sweep_dir / str(step_push) / "averaged_surface.npy"
        path_pull = sweep_dir / str(step_pull) / "averaged_surface.npy"

        if not path_push.exists() or not path_pull.exists():
            raise FileNotFoundError(f"Missing data for TEC {t}: {path_push} or {path_pull}")

        w_push = np.load(path_push)
        w_pull = np.load(path_pull)

        # Differential push-pull deflection at actual current (0.24 A)
        # 0.5 * (push - pull) in nm
        diff_raw = 0.5 * (w_push - w_pull) * 1000.0
        if flip_vertical:
            diff_raw = np.flip(diff_raw, axis=0)

        # Cleaned: Z1-Z4 subtracted
        diff_cleaned = remove_low_order(diff_raw)

        # Statistics
        v_clean = ~np.isnan(diff_cleaned)
        rms_c = float(np.std(diff_cleaned[v_clean]))
        pv_c = float(np.ptp(diff_cleaned[v_clean]))
        peak_r, peak_c, peak_val = find_actuator_peak(diff_cleaned)

        v_raw = ~np.isnan(diff_raw)
        rms_r = float(np.std(diff_raw[v_raw]))
        pv_r = float(np.ptp(diff_raw[v_raw]))

        surfaces_cleaned.append(diff_cleaned)
        surfaces_raw.append(diff_raw)
        rms_cleaned_list.append(rms_c)
        pv_cleaned_list.append(pv_c)
        rms_raw_list.append(rms_r)
        pv_raw_list.append(pv_r)
        peak_coords.append((peak_r, peak_c, peak_val))

        print(f"  TEC {t:2d} (Steps {step_push:2d}/{step_pull:2d}): "
              f"Cleaned RMS = {rms_c:5.1f} nm, PV = {pv_c:5.1f} nm, Peak = {peak_val:6.1f} nm @ ({peak_r:3d}, {peak_c:3d}) | "
              f"Raw RMS = {rms_r:5.1f} nm, PV = {pv_r:6.1f} nm")

    # =========================================================================
    # FIGURE 1: 24-Panel Unified Cleaned Deflection Maps (Z1-Z4 Subtracted)
    # =========================================================================
    print(f"\n[Plotting] Generating 24-panel cleaned deflection figure (Colorscale: +/-{vmax_cleaned:.0f} nm)...")
    fig, axes = plt.subplots(4, 6, figsize=(24, 16.5), dpi=300)
    axes_flat = axes.flatten()

    cmap = plt.cm.RdBu_r
    cmap.set_bad(color="white")

    im = None
    for idx in range(NUM_ACTUATORS):
        ax = axes_flat[idx]
        t_num = idx + 1
        data = surfaces_cleaned[idx]
        im = ax.imshow(data, cmap=cmap, vmin=-vmax_cleaned, vmax=+vmax_cleaned, origin="lower")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

        # Mark actuator peak position with a small ring
        pr, pc, pval = peak_coords[idx]
        ax.plot(pc, pr, "o", markerfacecolor="none", markeredgecolor="#111111", markersize=7.5, markeredgewidth=1.4)
        ax.plot(pc, pr, ".", color="#d62728" if pval > 0 else "#08519c", markersize=4.5)

        rms = rms_cleaned_list[idx]
        pv = pv_cleaned_list[idx]
        ax.set_title(
            f"TEC {t_num:2d}\nRMS: {rms:.1f} nm | PV: {pv:.1f} nm",
            fontsize=12,
            fontweight="bold",
            pad=6
        )

    # Subplot positioning with generous top margin for supertitle
    fig.subplots_adjust(left=0.035, right=0.915, top=0.880, bottom=0.025, wspace=0.08, hspace=0.22)
    cbar_ax = fig.add_axes([0.930, 0.15, 0.015, 0.68])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label(
        r"Differential Surface Deflection $\Delta W$ (nm, Z1–Z4 Subtracted)",
        fontsize=13.5,
        fontweight="bold",
        labelpad=14
    )
    cbar.ax.tick_params(labelsize=12)

    title_str = (
        r"$\mathbf{M10\ Active\ Mirror:\ 24-Actuator\ Push\text{–}Pull\ Differential\ Deflection\ Maps\ (I_{\mathrm{actual}} = \pm " + f"{actual_i:.2f}" + r"\ A\ /\ " + f"{actual_ma:.0f}" + r"\ mA)}$" + "\n"
        rf"(Hardware Calibration: 100% Scale = 1.20 A | 20% Command = {actual_i:.2f} A | 480 s Settling)" + "\n"
        rf"(Interferometric Push–Pull $\Delta W = \frac{{1}}{{2}}(W_{{\mathrm{{push}}}} - W_{{\mathrm{{pull}}}})$, "
        rf"Unified Colorscale $\pm${vmax_cleaned:.0f} nm)"
    )
    fig.suptitle(title_str, fontsize=15.5, y=0.965)

    save_path_cleaned = out_dir / "new_200ma_24tec_differential_surface_maps.png"
    fig.savefig(save_path_cleaned, dpi=300)
    plt.close(fig)
    print(f"Saved: {save_path_cleaned}")

    # Also save as tec_24_differential_push_pull_deflections.png and new_240ma_24tec_differential_surface_maps.png
    alt_save_cleaned = out_dir / "tec_24_differential_push_pull_deflections.png"
    new_240ma_cleaned = out_dir / "new_240ma_24tec_differential_surface_maps.png"
    shutil.copy2(save_path_cleaned, alt_save_cleaned)
    shutil.copy2(save_path_cleaned, new_240ma_cleaned)

    # =========================================================================
    # FIGURE 2: 24-Panel Unified Raw Deflection Maps (Includes Cavity Tilt Drift)
    # =========================================================================
    vmax_raw = 800.0
    print(f"\n[Plotting] Generating 24-panel raw deflection figure (Colorscale: +/-{vmax_raw:.0f} nm)...")
    fig2, axes2 = plt.subplots(4, 6, figsize=(24, 16.5), dpi=300)
    axes2_flat = axes2.flatten()

    im2 = None
    for idx in range(NUM_ACTUATORS):
        ax = axes2_flat[idx]
        t_num = idx + 1
        data = surfaces_raw[idx]
        im2 = ax.imshow(data, cmap=cmap, vmin=-vmax_raw, vmax=+vmax_raw, origin="lower")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

        rms = rms_raw_list[idx]
        pv = pv_raw_list[idx]
        ax.set_title(
            f"TEC {t_num:2d}\nRaw RMS: {rms:.1f} nm | PV: {pv:.1f} nm",
            fontsize=12,
            fontweight="bold",
            pad=6
        )

    fig2.subplots_adjust(left=0.035, right=0.915, top=0.880, bottom=0.025, wspace=0.08, hspace=0.22)
    cbar_ax2 = fig2.add_axes([0.930, 0.15, 0.015, 0.68])
    cbar2 = fig2.colorbar(im2, cax=cbar_ax2)
    cbar2.set_label(
        r"Raw Differential Surface Change $\Delta W$ (nm, Unsubtracted)",
        fontsize=13.5,
        fontweight="bold",
        labelpad=14
    )
    cbar2.ax.tick_params(labelsize=12)

    title_str2 = (
        r"$\mathbf{M10\ Active\ Mirror:\ 24-Actuator\ Raw\ Push\text{–}Pull\ Differential\ Deflection\ Maps\ (I_{\mathrm{actual}} = \pm " + f"{actual_i:.2f}" + r"\ A\ /\ " + f"{actual_ma:.0f}" + r"\ mA)}$" + "\n"
        rf"(Hardware Calibration: 100% Scale = 1.20 A | 20% Command = {actual_i:.2f} A | 480 s Settling)" + "\n"
        rf"(Raw Differential $\Delta W = \frac{{1}}{{2}}(W_{{\mathrm{{push}}}} - W_{{\mathrm{{pull}}}})$, "
        rf"Unified Colorscale $\pm${vmax_raw:.0f} nm, Unsubtracted Cavity Tilt Drift)"
    )
    fig2.suptitle(title_str2, fontsize=15.5, y=0.965)

    save_path_raw = out_dir / "new_200ma_24tec_differential_surface_maps_raw.png"
    fig2.savefig(save_path_raw, dpi=300)
    plt.close(fig2)
    print(f"Saved: {save_path_raw}")

    # Copy to brain artifact directory for display
    artifact_dir = Path(r"C:\Users\lfast-admin\.gemini\antigravity\brain\2bf07b97-0791-4260-8551-589bd3abad78")
    if artifact_dir.exists():
        shutil.copy2(save_path_cleaned, artifact_dir / "new_200ma_24tec_differential_surface_maps.png")
        shutil.copy2(alt_save_cleaned, artifact_dir / "tec_24_differential_push_pull_deflections.png")
        shutil.copy2(new_240ma_cleaned, artifact_dir / "new_240ma_24tec_differential_surface_maps.png")
        shutil.copy2(save_path_raw, artifact_dir / "new_200ma_24tec_differential_surface_maps_raw.png")
        print(f"Copied updated figures to artifact directory: {artifact_dir}")

    return save_path_cleaned, save_path_raw


def main():
    parser = argparse.ArgumentParser(description="Generate 24-TEC Push-Pull Surface Deflection Figure")
    parser.add_argument(
        "--sweep-dir",
        type=str,
        default=r"C:\Users\lfast-admin\Documents\mirrors\M10\20261029\tec_push_pull_0p2A_204001",
        help="Path to 24-TEC characterization sweep directory"
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=r"C:\Users\lfast-admin\Documents\mirrors\M10\summary_plots\200mA",
        help="Path to summary plots directory"
    )
    parser.add_argument(
        "--vmax",
        type=float,
        default=350.0,
        help="Symmetric colormap limit (+/- vmax in nm)"
    )
    parser.add_argument(
        "--no-flip-vertical",
        dest="flip_vertical",
        action="store_false",
        help="Do not flip detector rows vertically"
    )
    parser.add_argument(
        "--cmd-val",
        type=float,
        default=0.20,
        help="Command fraction applied in sweep (default 0.20)"
    )
    args = parser.parse_args()

    generate_24tec_plots(
        sweep_dir=Path(args.sweep_dir),
        out_dir=Path(args.out_dir),
        vmax_cleaned=args.vmax,
        flip_vertical=args.flip_vertical,
        cmd_val=args.cmd_val,
    )


if __name__ == "__main__":
    main()

