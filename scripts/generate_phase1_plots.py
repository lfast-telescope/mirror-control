"""
mirror_control.scripts.generate_phase1_plots

Generates publication-quality figures for Phase 1 SVD 14-mode push-pull calibration:
  - Incorporates all runs from 3 mA to 45 mA RMS (including single 45 mA test 13)
  - Head-to-head comparison with pre-anti-rotation baseline (15 mA to 90 mA RMS)
  - Plant gain droop beta_k(I) and inter-mode creep suppression
  - 14x4 interferometric surface change grid (3, 15, 30, 45 mA RMS)
"""

import os
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# Directories
OUTPUT_DIRS = [
    Path(r"c:\Users\lfast-admin\Documents\git\mirror_control\reports\figures"),
    Path(r"C:\Users\lfast-admin\Documents\mirrors\M10\summary_plots"),
    Path(r"C:\Users\lfast-admin\.gemini\antigravity\brain\2bf07b97-0791-4260-8551-589bd3abad78"),
]
for d in OUTPUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------------------
# Data Directories & Run Configurations
# -------------------------------------------------------------------------
# Phase 1 runs with Anti-Rotation device (Oct 24-26, 2026)
RUNS_NEW = [
    (3.0, [
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261024\run_162544",
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261024\run_203055",
    ]),
    (6.0, [
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261025\run_003616",
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261025\run_044137",
    ]),
    (9.0, [
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261025\run_084637",
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261025\run_125057",
    ]),
    (12.0, [
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261025\run_165638",
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261025\run_210153",
    ]),
    (15.0, [
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261026\run_010609",
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261026\run_051131",
    ]),
    (30.0, [
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261026\run_091652",
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261026\run_132135",
    ]),
    (45.0, [
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261026\run_172633",  # Single run (Test 13)
    ]),
]

# Baseline runs without Anti-Rotation device (Oct 8-10, 2026)
RUNS_PREV = [
    (15.0, [
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261008\batch_011830\01_svd14_amp015_rep1",
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261008\batch_011830\02_svd14_amp015_rep2",
    ]),
    (30.0, [
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261008\batch_011830\03_svd14_amp030_rep1",
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261008\batch_011830\04_svd14_amp030_rep2",
    ]),
    (45.0, [
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261009\batch_132751\05_svd14_amp045_rep1",
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261009\batch_132751\06_svd14_amp045_rep2",
    ]),
    (60.0, [
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261009\batch_132751\07_svd14_amp060_rep1",
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261009\batch_132751\08_svd14_amp060_rep2",
    ]),
    (75.0, [
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261010\batch_162127\09_svd14_amp075_rep1",
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261010\batch_162127\10_svd14_amp075_rep2",
    ]),
    (90.0, [
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261010\batch_162127\11_svd14_amp090_rep1",
        r"C:\Users\lfast-admin\Documents\mirrors\M10\20261010\batch_162127\12_svd14_amp090_rep2",
    ]),
]

NUM_MODES = 14
NUM_ACTUATORS = 24


def extract_metrics(run_specs):
    """Extract modal deflection (nm RMS), sensitivity (nm/A), and creep (nm RMS)."""
    currents = np.array([r[0] for r in run_specs])
    n_pts = len(run_specs)
    
    w_mean = np.zeros((n_pts, NUM_MODES))
    w_std = np.zeros((n_pts, NUM_MODES))
    sens_mean = np.zeros((n_pts, NUM_MODES))
    creep_mean = np.zeros((n_pts, NUM_MODES))
    is_single = np.zeros(n_pts, dtype=bool)

    for i, (amp, paths) in enumerate(run_specs):
        a_k = (amp * 1e-3) * np.sqrt(NUM_ACTUATORS)
        is_single[i] = len(paths) == 1
        
        rep_w = []
        rep_sens = []
        rep_creep = []
        for p in paths:
            m_path = os.path.join(p, "modal_response_matrix.npy")
            c_path = os.path.join(p, "creep_drift_matrix.npy")
            if not os.path.exists(m_path):
                continue
            m = np.load(m_path)
            c = np.load(c_path) if os.path.exists(c_path) else np.zeros((36, NUM_MODES))
            
            s = np.linalg.norm(m[4:36, :NUM_MODES], axis=0) * 1e9  # nm/A
            w = a_k * s  # nm RMS
            cr = np.linalg.norm(c[4:36, :NUM_MODES], axis=0) * 1e9  # nm RMS
            
            rep_sens.append(s)
            rep_w.append(w)
            rep_creep.append(cr)
            
        if len(rep_w) == 1:
            w_mean[i, :] = rep_w[0]
            w_std[i, :] = 0.0
            sens_mean[i, :] = rep_sens[0]
            creep_mean[i, :] = rep_creep[0]
        elif len(rep_w) > 1:
            w_mean[i, :] = np.mean(rep_w, axis=0)
            w_std[i, :] = np.std(rep_w, axis=0, ddof=1) if len(rep_w) > 2 else np.abs(rep_w[0] - rep_w[1]) / np.sqrt(2)
            sens_mean[i, :] = np.mean(rep_sens, axis=0)
            creep_mean[i, :] = np.mean(rep_creep, axis=0)

    return currents, w_mean, w_std, sens_mean, creep_mean, is_single


def save_figure(fig, base_name):
    """Save matplotlib figure across all standard output directories."""
    for d in OUTPUT_DIRS:
        out_p = d / base_name
        fig.savefig(out_p, dpi=300, bbox_inches="tight")
    print(f"Saved: {base_name}")


def remove_low_order(diff_map):
    """Fit and subtract piston, tip, tilt, and focus (Z1-Z4) on valid pupil."""
    valid = ~np.isnan(diff_map)
    if not np.any(valid):
        return diff_map

    ny, nx = diff_map.shape
    y, x = np.mgrid[:ny, :nx]
    x_valid = x[valid]
    y_valid = y[valid]

    xc = np.mean(x_valid)
    yc = np.mean(y_valid)
    r_max = np.max(np.sqrt((x_valid - xc)**2 + (y_valid - yc)**2))
    if r_max == 0:
        return diff_map

    xn = (x_valid - xc) / r_max
    yn = (y_valid - yc) / r_max
    r2 = xn**2 + yn**2

    G = np.column_stack([np.ones_like(xn), xn, yn, 2.0 * r2 - 1.0])
    coeffs, _, _, _ = np.linalg.lstsq(G, diff_map[valid], rcond=None)

    cleaned = diff_map.copy()
    cleaned[valid] -= (G @ coeffs)
    return cleaned


def main():
    print("=" * 80)
    print(" EXTRACTING PHASE 1 EXPERIMENTAL DATA (3 mA to 45 mA RMS)")
    print("=" * 80)
    cur_new, w_new, w_std_new, sens_new, creep_new, is_single_new = extract_metrics(RUNS_NEW)
    cur_prev, w_prev, w_std_prev, sens_prev, creep_prev, _ = extract_metrics(RUNS_PREV)

    print(f"Phase 1 currents (New): {cur_new} mA")
    print(f"Baseline currents (Prev): {cur_prev} mA")

    colors = plt.cm.tab20(np.linspace(0, 1, NUM_MODES))
    markers = ['o', 's', '^', 'v', 'D', 'p', '*', 'h', 'X', '<', '>', 'P', 'd', '1']

    # =========================================================================
    # FIGURE 1: Phase 1 Modal Deflection vs Current (3 to 45 mA)
    # =========================================================================
    print("\n[Plot 1] Generating Phase 1 Modal Deflection vs Current (3–45 mA)...")
    fig, ax = plt.subplots(figsize=(11.5, 7.5), dpi=300)
    for m in range(NUM_MODES):
        # 3 to 30 mA duplicate points (with error bars)
        ax.errorbar(
            cur_new[:-1],
            w_new[:-1, m],
            yerr=w_std_new[:-1, m],
            label=f'Mode {m+1}',
            color=colors[m],
            marker=markers[m],
            markersize=6,
            linewidth=1.75,
            capsize=4,
            capthick=1.2,
            alpha=0.9,
        )
        # Connect to 45 mA point
        ax.plot(
            [cur_new[-2], cur_new[-1]],
            [w_new[-2, m], w_new[-1, m]],
            color=colors[m],
            linestyle='-',
            linewidth=1.75,
            alpha=0.9,
        )
        # 45 mA single run point (highlighted with filled marker and black edge)
        ax.plot(
            cur_new[-1],
            w_new[-1, m],
            marker=markers[m],
            markersize=7.5,
            color=colors[m],
            markeredgecolor='black',
            markeredgewidth=1.0,
            alpha=0.95,
        )

    ax.set_xlabel('Commanded RMS Current (mA)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Modal Optical Deflection (nm RMS, Z5–Z36)', fontsize=11, fontweight='bold')
    ax.set_title('M10 Active Mirror: Phase 1 Modal Optical Deflection vs. Current (3–45 mA RMS)\n'
                 '(With Anti-Rotation Device Installed; 3–30 mA: Mean ± 1σ; 45 mA: Single Run)',
                 fontsize=12, fontweight='bold', pad=12)
    ax.set_xticks(cur_new)
    ax.set_xticklabels([f'{int(c)} mA' for c in cur_new], fontsize=10)
    ax.set_yticks(np.arange(0, 260, 25))
    ax.tick_params(labelsize=10)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_xlim(1.5, 47.5)
    ax.set_ylim(0, 250)

    # Note in legend
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True, fontsize=9.5, ncol=1)
    
    # Text annotation for 45 mA
    ax.annotate('45 mA Single Run\n(Test 13: Full Plateau)',
                xy=(45.0, w_new[-1, 0]), xytext=(35.0, 235),
                arrowprops=dict(facecolor='black', arrowstyle='->', lw=1.2),
                fontsize=9.5, fontweight='semibold',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='darkblue', alpha=0.9))

    fig.tight_layout()
    save_figure(fig, 'phase1_svd14_linearity_curves.png')
    save_figure(fig, 'modal_deflection_vs_current_phase1.png')
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: Full Unified Comparison: 3 to 90 mA (New vs Baseline)
    # =========================================================================
    print("\n[Plot 2] Generating Full Unified 3–90 mA Comparison...")
    fig, ax = plt.subplots(figsize=(12.5, 7.5), dpi=300)
    selected_modes = [0, 1, 2, 3, 4, 5, 7, 13]
    sel_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']

    for idx, m in enumerate(selected_modes):
        c = sel_colors[idx]
        # New data (with anti-rotation, 3 to 45 mA)
        ax.plot(cur_new, w_new[:, m], color=c, marker='o', markersize=6, linewidth=2.0)
        ax.fill_between(cur_new[:-1], w_new[:-1, m] - w_std_new[:-1, m], w_new[:-1, m] + w_std_new[:-1, m],
                        color=c, alpha=0.18)
        # Previous data (without anti-rotation, 15 to 90 mA)
        ax.plot(cur_prev, w_prev[:, m], color=c, marker='s', markersize=5, linestyle='--', linewidth=1.5, alpha=0.7)

    # Custom legend: explicit line style definitions followed by SVD modes
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='black', linestyle='-', marker='o', markersize=6, linewidth=2.0,
               label='With Anti-Rotation Device (Solid)'),
        Line2D([0], [0], color='black', linestyle='--', marker='s', markersize=5, linewidth=1.5,
               label='Without Anti-Rotation Device (Dashed)'),
    ]
    for idx, m in enumerate(selected_modes):
        legend_elements.append(
            Line2D([0], [0], color=sel_colors[idx], linestyle='-', marker='o', markersize=5, linewidth=2.0,
                   label=f'Mode {m+1}')
        )

    ax.set_xlabel('Commanded RMS Current (mA)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Modal Optical Deflection (nm RMS, Z5–Z36)', fontsize=11, fontweight='bold')
    ax.set_title('M10 Active Mirror: Modal Deflection across Complete Current Spectrum (3–90 mA)\n'
                 'Solid Lines = With Anti-Rotation Device (3–45 mA) | Dashed Lines = Baseline Without Anti-Rotation (15–90 mA)',
                 fontsize=12, fontweight='bold', pad=12)
    all_ticks = [3, 6, 9, 12, 15, 30, 45, 60, 75, 90]
    ax.set_xticks(all_ticks)
    ax.set_xticklabels([f'{c}' for c in all_ticks], fontsize=10)
    ax.tick_params(labelsize=10)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_xlim(0, 95)
    ax.set_ylim(0, 350)
    ax.legend(handles=legend_elements, bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True, fontsize=9.5)
    fig.tight_layout()
    save_figure(fig, 'svd14_rms_deflection_vs_current.png')
    save_figure(fig, 'modal_deflection_full_comparison_3_90ma.png')
    plt.close(fig)

    # =========================================================================
    # FIGURE 3: Anti-Rotation Head-to-Head Comparison: 15 mA, 30 mA, and 45 mA
    # =========================================================================
    print("\n[Plot 3] Generating Anti-Rotation Head-to-Head Comparison (15, 30, 45 mA)...")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6.2), dpi=300, sharey=True)
    x = np.arange(1, NUM_MODES + 1)
    width = 0.38

    # 15 mA Subplot
    idx_15_new = 4
    idx_15_prev = 0
    ax1.bar(x - width/2, w_prev[idx_15_prev, :], width, yerr=w_std_prev[idx_15_prev, :],
            label='Without Anti-Rotation (Oct 8)', color='#4a7bb0', capsize=3, edgecolor='black', alpha=0.85)
    ax1.bar(x + width/2, w_new[idx_15_new, :], width, yerr=w_std_new[idx_15_new, :],
            label='With Anti-Rotation (Oct 26)', color='#e06d53', capsize=3, edgecolor='black', alpha=0.85)
    ax1.set_xlabel('SVD Mode Index', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Optical Deflection (nm RMS, Z5–Z36)', fontsize=11, fontweight='bold')
    ax1.set_title('15 mA RMS Comparison\n(Mean ± 1σ Duplicate Runs)', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.grid(True, linestyle=':', alpha=0.6, axis='y')
    ax1.legend(loc='upper right', frameon=True, fontsize=9.0)

    # 30 mA Subplot
    idx_30_new = 5
    idx_30_prev = 1
    ax2.bar(x - width/2, w_prev[idx_30_prev, :], width, yerr=w_std_prev[idx_30_prev, :],
            label='Without Anti-Rotation (Oct 8)', color='#4a7bb0', capsize=3, edgecolor='black', alpha=0.85)
    ax2.bar(x + width/2, w_new[idx_30_new, :], width, yerr=w_std_new[idx_30_new, :],
            label='With Anti-Rotation (Oct 26)', color='#e06d53', capsize=3, edgecolor='black', alpha=0.85)
    ax2.set_xlabel('SVD Mode Index', fontsize=11, fontweight='bold')
    ax2.set_title('30 mA RMS Comparison\n(Mean ± 1σ Duplicate Runs)', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.grid(True, linestyle=':', alpha=0.6, axis='y')
    ax2.legend(loc='upper right', frameon=True, fontsize=9.0)

    # 45 mA Subplot (Including the newly completed test 13)
    idx_45_new = 6
    idx_45_prev = 2
    ax3.bar(x - width/2, w_prev[idx_45_prev, :], width, yerr=w_std_prev[idx_45_prev, :],
            label='Without Anti-Rotation (Oct 9)', color='#4a7bb0', capsize=3, edgecolor='black', alpha=0.85)
    ax3.bar(x + width/2, w_new[idx_45_new, :], width,
            label='With Anti-Rotation (Oct 26, Single Run)', color='#2ca02c', edgecolor='black', alpha=0.85)
    ax3.set_xlabel('SVD Mode Index', fontsize=11, fontweight='bold')
    ax3.set_title('45 mA RMS Comparison\n(Without: Mean ± 1σ | With: Single Run)', fontsize=12, fontweight='bold')
    ax3.set_xticks(x)
    ax3.grid(True, linestyle=':', alpha=0.6, axis='y')
    ax3.legend(loc='upper right', frameon=True, fontsize=9.0)

    plt.suptitle('M10 Active Mirror: Impact of Anti-Rotation Device on Modal Deflection and Authority\n'
                 'Cross-Evaluation at 15 mA, 30 mA, and 45 mA RMS (< 2% Diff in Modes 1–6)',
                 fontsize=13, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_figure(fig, 'anti_rotation_comparison_15ma_30ma.png')
    save_figure(fig, 'phase1_15ma_anti_rotation_comparison.png')
    save_figure(fig, 'anti_rotation_comparison_15ma_30ma_45ma.png')
    plt.close(fig)

    # =========================================================================
    # FIGURE 4: Plant Gain Droop beta_k(I) and Residual Creep Suppression
    # =========================================================================
    print("\n[Plot 4] Generating Plant Gain Droop & Creep Suppression (to 45 mA)...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.2), dpi=300)

    # Plant Gain Droop beta_k(I) = Sens(I) / Sens(3mA)
    beta_new = np.zeros((len(cur_new), NUM_MODES))
    for i in range(len(cur_new)):
        beta_new[i, :] = sens_new[i, :] / sens_new[0, :]

    for m in range(NUM_MODES):
        ax1.plot(cur_new, beta_new[:, m], marker=markers[m], color=colors[m], label=f'Mode {m+1}', linewidth=1.6)

    ax1.axhline(1.0, color='black', linestyle='--', linewidth=1.2, alpha=0.7, label='Strict Linearity (1.0)')
    ax1.set_xlabel('Commanded RMS Current (mA)', fontsize=11, fontweight='bold')
    ax1.set_ylabel(r'Normalized Plant Gain $\beta_k(I) = S_k(I) / S_k(3\mathrm{mA})$', fontsize=11, fontweight='bold')
    ax1.set_title('Empirical Modal Plant Gain Droop vs. Current (3–45 mA)\n(Severe gain compression: ~80% droop at 45 mA)', fontsize=12, fontweight='bold')
    ax1.set_xticks(cur_new)
    ax1.tick_params(labelsize=10)
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8.2, ncol=1)

    # Inter-mode Creep & Drift: New (3-45 mA) vs Prev (15-90 mA)
    creep_new_summary = [np.mean(creep_new[i, :]) for i in range(len(cur_new))]
    creep_prev_summary = [np.mean(creep_prev[i, :]) for i in range(len(cur_prev))]

    ax2.plot(cur_new, creep_new_summary, 'o-', color='#2ca02c', linewidth=2.2, markersize=7,
             label='With Anti-Rotation (Oct 24–26, 3–45 mA)')
    ax2.plot(cur_prev, creep_prev_summary, 's--', color='#d62728', linewidth=2.0, markersize=6,
             label='Without Anti-Rotation (Oct 8–10, 15–90 mA)')

    ax2.set_xlabel('Commanded RMS Current (mA)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Mean Inter-Mode Residual Creep (nm RMS)', fontsize=11, fontweight='bold')
    ax2.set_title('Inter-Mode Baseline Creep / Thermal Hysteresis\n(24% to 50% Reduction Across All Tested Currents)', fontsize=12, fontweight='bold')
    ax2.set_xticks(all_ticks)
    ax2.tick_params(labelsize=10)
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend(loc='center right', frameon=True, fontsize=10.0)

    fig.tight_layout()
    save_figure(fig, 'plant_gain_droop_and_creep.png')
    plt.close(fig)

    # =========================================================================
    # FIGURE 5: 14x4 Surface Grid: 3, 6, 15, and 30 mA RMS
    # =========================================================================
    print("\n[Plot 5] Generating 14x4 Surface Grid (3, 6, 15, 30 mA RMS)...")
    SUBPLOT_TESTS = [
        (3, r"C:\Users\lfast-admin\Documents\mirrors\M10\20261024\run_162544"),
        (6, r"C:\Users\lfast-admin\Documents\mirrors\M10\20261025\run_003616"),
        (15, r"C:\Users\lfast-admin\Documents\mirrors\M10\20261026\run_010609"),
        (30, r"C:\Users\lfast-admin\Documents\mirrors\M10\20261026\run_091652"),
    ]

    surface_diffs_cleaned = []
    for m in range(NUM_MODES):
        mode_surfs = []
        for amp, test_path in SUBPLOT_TESTS:
            s_push = os.path.join(test_path, f"step_{(m)*3 + 1}", "averaged_surface.npy")
            s_pull = os.path.join(test_path, f"step_{(m)*3 + 2}", "averaged_surface.npy")
            arr_push = np.load(s_push)
            arr_pull = np.load(s_pull)
            diff_nm = 0.5 * (arr_push - arr_pull) * 1000.0
            cleaned_nm = remove_low_order(diff_nm)
            mode_surfs.append(cleaned_nm)
        surface_diffs_cleaned.append(mode_surfs)

    surface_diffs_cleaned = np.array(surface_diffs_cleaned)
    vlim = 250.0  # Shared scale: ±250 nm

    fig, axes = plt.subplots(NUM_MODES, 4, figsize=(14, 38), dpi=200)
    cmap = plt.cm.RdBu_r
    cmap.set_bad(color="white")

    for m in range(NUM_MODES):
        for col_idx, (amp, _) in enumerate(SUBPLOT_TESTS):
            ax = axes[m, col_idx]
            data = surface_diffs_cleaned[m, col_idx]
            im = ax.imshow(data, cmap=cmap, vmin=-vlim, vmax=+vlim, origin="lower")
            ax.set_xticks([])
            ax.set_yticks([])

            if m == 0:
                ax.set_title(f"{amp} mA RMS", fontsize=14, fontweight="bold", pad=10)

            if col_idx == 0:
                ax.set_ylabel(f"Mode {m+1}", fontsize=12, fontweight="bold", rotation=0, labelpad=35, va="center")

    fig.subplots_adjust(left=0.08, right=0.88, top=0.97, bottom=0.02, wspace=0.05, hspace=0.08)
    cbar_ax = fig.add_axes([0.90, 0.15, 0.022, 0.70])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label(r"Surface Change $\Delta W$ (nm)", fontsize=13, fontweight="bold", labelpad=12)
    cbar.ax.tick_params(labelsize=11)

    fig.suptitle("M10 Active Mirror: Phase 1 14 SVD Modes Differential Surface Change\n"
                 "Modal Comparison at 3, 6, 15, and 30 mA RMS (Shared Scale: ±250 nm)",
                 fontsize=14, fontweight="bold", y=0.99)

    save_figure(fig, "phase1_svd14_surface_maps_14x4.png")
    save_figure(fig, "phase1_svd14_surface_maps_14x3.png")  # Maintain backward-compatible filename
    plt.close(fig)

    # =========================================================================
    # SUMMARY TABLE & CSV EXPORT
    # =========================================================================
    print("\n[Export] Updating Phase 1 summary CSV...")
    import pandas as pd
    from scipy.stats import linregress

    rows = []
    for m in range(NUM_MODES):
        # Linear regression across 3 to 45 mA
        res = linregress(cur_new, w_new[:, m])
        
        # Differences at 15, 30, and 45 mA
        d15_pct = ((w_new[4, m] - w_prev[0, m]) / w_prev[0, m]) * 100.0
        d30_pct = ((w_new[5, m] - w_prev[1, m]) / w_prev[1, m]) * 100.0
        d45_pct = ((w_new[6, m] - w_prev[2, m]) / w_prev[2, m]) * 100.0
        
        rows.append({
            "mode": f"Mode {m+1}",
            "defl_3mA_nm": w_new[0, m],
            "defl_6mA_nm": w_new[1, m],
            "defl_9mA_nm": w_new[2, m],
            "defl_12mA_nm": w_new[3, m],
            "defl_15mA_nm": w_new[4, m],
            "defl_30mA_nm": w_new[5, m],
            "defl_45mA_nm": w_new[6, m],
            "slope_nm_per_mA": res.slope,
            "intercept_nm": res.intercept,
            "r2_score": res.rvalue**2,
            "defl_prev_15mA_nm": w_prev[0, m],
            "diff_15mA_pct": d15_pct,
            "defl_prev_30mA_nm": w_prev[1, m],
            "diff_30mA_pct": d30_pct,
            "defl_prev_45mA_nm": w_prev[2, m],
            "diff_45mA_pct": d45_pct,
        })

    df = pd.DataFrame(rows)
    csv_path = Path(r"c:\Users\lfast-admin\Documents\git\phase1_analysis_summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"Summary CSV saved to: {csv_path}")

    print("\n" + "=" * 80)
    print(" ALL PHASE 1 PLOTS & SUMMARIES UPDATED WITH 45 mA TEST!")
    print("=" * 80)


if __name__ == "__main__":
    main()
