"""Generate SVD 14-Mode Summary Figures for M10 Active Mirror Characterization.

Figure 1: Line plot of 14 SVD modes showing RMS deflection (nm) vs input RMS current (mA)
          with +/- 1 sigma error bars across duplicate runs.
Figure 2: 14x3 subplot grid of 2D mirror surface change (nm) at 15 mA, 45 mA, and 90 mA,
          with low-order optical aberrations (piston, tip, tilt, focus / Z1-Z4) subtracted,
          all displayed on the exact same colorscale with a shared colorbar.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Output directories
OUTPUT_DIRS = [
    r'C:\Users\lfast-admin\Documents\mirrors\M10\summary_plots',
    r'c:\Users\lfast-admin\Documents\git\mirror_control\reports\figures',
]
for d in OUTPUT_DIRS:
    os.makedirs(d, exist_ok=True)

# Test run paths
RUNS = [
    (15, r'C:\Users\lfast-admin\Documents\mirrors\M10\20261008\batch_011830\01_svd14_amp015_rep1',
         r'C:\Users\lfast-admin\Documents\mirrors\M10\20261008\batch_011830\02_svd14_amp015_rep2'),
    (30, r'C:\Users\lfast-admin\Documents\mirrors\M10\20261008\batch_011830\03_svd14_amp030_rep1',
         r'C:\Users\lfast-admin\Documents\mirrors\M10\20261008\batch_011830\04_svd14_amp030_rep2'),
    (45, r'C:\Users\lfast-admin\Documents\mirrors\M10\20261009\batch_132751\05_svd14_amp045_rep1',
         r'C:\Users\lfast-admin\Documents\mirrors\M10\20261009\batch_132751\06_svd14_amp045_rep2'),
    (60, r'C:\Users\lfast-admin\Documents\mirrors\M10\20261009\batch_132751\07_svd14_amp060_rep1',
         r'C:\Users\lfast-admin\Documents\mirrors\M10\20261009\batch_132751\08_svd14_amp060_rep2'),
    (75, r'C:\Users\lfast-admin\Documents\mirrors\M10\20261010\batch_162127\09_svd14_amp075_rep1',
         r'C:\Users\lfast-admin\Documents\mirrors\M10\20261010\batch_162127\10_svd14_amp075_rep2'),
    (90, r'C:\Users\lfast-admin\Documents\mirrors\M10\20261010\batch_162127\11_svd14_amp090_rep1',
         r'C:\Users\lfast-admin\Documents\mirrors\M10\20261010\batch_162127\12_svd14_amp090_rep2'),
]

currents_ma = np.array([r[0] for r in RUNS])
num_currents = len(currents_ma)
num_modes = 14

# -------------------------------------------------------------
# Figure 1: Line plot of RMS Deflection vs Input RMS Current
# -------------------------------------------------------------
print("Calculating modal RMS deflections...")
w_rep1 = np.zeros((num_currents, num_modes))
w_rep2 = np.zeros((num_currents, num_modes))

for i, (amp, p1, p2) in enumerate(RUNS):
    m1 = np.load(os.path.join(p1, 'modal_response_matrix.npy'))
    m2 = np.load(os.path.join(p2, 'modal_response_matrix.npy'))
    a_k = (amp * 1e-3) * np.sqrt(24)
    # Norm across Z5 to Z36 (indices 4:36)
    w_rep1[i, :] = a_k * np.linalg.norm(m1[4:36, :], axis=0) * 1e9
    w_rep2[i, :] = a_k * np.linalg.norm(m2[4:36, :], axis=0) * 1e9

w_mean = 0.5 * (w_rep1 + w_rep2)
w_std = np.abs(w_rep1 - w_rep2) / np.sqrt(2)

print("Plotting Figure 1: RMS Deflection vs Current...")
plt.figure(figsize=(11, 7.5), dpi=300)
colors = plt.cm.tab20(np.linspace(0, 1, num_modes))
markers = ['o', 's', '^', 'v', 'D', 'p', '*', 'h', 'X', '<', '>', 'P', 'd', '1']

for m in range(num_modes):
    plt.errorbar(
        currents_ma,
        w_mean[:, m],
        yerr=w_std[:, m],
        label=f'Mode {m+1}',
        color=colors[m],
        marker=markers[m],
        markersize=6,
        linewidth=1.75,
        capsize=4,
        capthick=1.2,
        alpha=0.9
    )

plt.xlabel('Input RMS Current (mA)', fontsize=12, fontweight='bold')
plt.ylabel('Modal Optical Deflection (nm RMS, Z5-Z36)', fontsize=12, fontweight='bold')
plt.title('M10 Active Mirror: 14-Mode SVD Optical Deflection vs. Input RMS Current\n'
          '(Mean ± 1σ across duplicate runs, 360s settling, 180s 0A cooldown)',
          fontsize=13, fontweight='bold', pad=12)
plt.xticks(currents_ma, [f'{int(c)} mA' for c in currents_ma], fontsize=10)
plt.yticks(fontsize=10)
plt.grid(True, linestyle='--', alpha=0.6)
plt.xlim(10, 95)
plt.ylim(0, 360)
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True, fontsize=9.5, ncol=1)
plt.tight_layout()

for d in OUTPUT_DIRS:
    out_path = os.path.join(d, 'svd14_rms_deflection_vs_current.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Saved Figure 1 to {out_path}")
plt.close()


def remove_low_order(diff_map):
    """Fit and subtract piston, tip, tilt, and focus (Z1-Z4) on the valid pupil."""
    valid = ~np.isnan(diff_map)
    if not np.any(valid):
        return diff_map

    ny, nx = diff_map.shape
    y, x = np.mgrid[:ny, :nx]
    x_valid = x[valid]
    y_valid = y[valid]

    # Normalize coordinates to unit circle centered at pupil centroid
    xc = np.mean(x_valid)
    yc = np.mean(y_valid)
    r_max = np.max(np.sqrt((x_valid - xc)**2 + (y_valid - yc)**2))
    if r_max == 0:
        return diff_map

    xn = (x_valid - xc) / r_max
    yn = (y_valid - yc) / r_max
    r2 = xn**2 + yn**2

    # Linear basis for Z1-Z4:
    # 1: Piston
    # xn: Tilt X
    # yn: Tilt Y
    # 2*r^2 - 1: Focus
    G = np.column_stack([np.ones_like(xn), xn, yn, 2.0 * r2 - 1.0])
    coeffs, _, _, _ = np.linalg.lstsq(G, diff_map[valid], rcond=None)

    cleaned = diff_map.copy()
    cleaned[valid] -= (G @ coeffs)
    return cleaned


# -------------------------------------------------------------
# Figure 2: 14x3 Surface Subplot Grid (Z1-Z4 Subtracted, Same Colorscale)
# -------------------------------------------------------------
print("Loading surface deflection maps and applying low-order subtraction (Z1-Z4)...")
SUBPLOT_TESTS = [
    (15, r'C:\Users\lfast-admin\Documents\mirrors\M10\20261008\batch_011830\01_svd14_amp015_rep1'),
    (45, r'C:\Users\lfast-admin\Documents\mirrors\M10\20261009\batch_132751\05_svd14_amp045_rep1'),
    (90, r'C:\Users\lfast-admin\Documents\mirrors\M10\20261010\batch_162127\11_svd14_amp090_rep1'),
]

surface_diffs_cleaned = [] # shape (14, 3, 500, 500)
for m in range(num_modes):
    mode_surfs = []
    for amp, test_path in SUBPLOT_TESTS:
        s_push = os.path.join(test_path, f'step_{(m)*3 + 1}', 'averaged_surface.npy')
        s_pull = os.path.join(test_path, f'step_{(m)*3 + 2}', 'averaged_surface.npy')
        arr_push = np.load(s_push)
        arr_pull = np.load(s_pull)
        # Differential surface change: 0.5 * (push - pull) in nm (file is in um)
        diff_nm = 0.5 * (arr_push - arr_pull) * 1000.0
        # Subtract piston, tip, tilt, and focus
        cleaned_nm = remove_low_order(diff_nm)
        mode_surfs.append(cleaned_nm)
    surface_diffs_cleaned.append(mode_surfs)

surface_diffs_cleaned = np.array(surface_diffs_cleaned)
print(f"Cleaned surface diffs loaded: shape {surface_diffs_cleaned.shape}")

# Symmetric color scale for low-order subtracted surfaces.
# 99.5th percentile across all 42 maps is ~298 nm, max is ~508 nm.
# A symmetric limit of +/- 300 nm provides optimal contrast across the modal set.
vlim = 300.0

print(f"Plotting Figure 2: 14x3 Grid (Z1-Z4 subtracted) with symmetric vlim = +/-{vlim} nm...")
fig, axes = plt.subplots(num_modes, 3, figsize=(11, 38), dpi=200)

im = None
cmap = plt.cm.RdBu_r
cmap.set_bad(color='white')

for m in range(num_modes):
    for col_idx, (amp, _) in enumerate(SUBPLOT_TESTS):
        ax = axes[m, col_idx]
        data = surface_diffs_cleaned[m, col_idx]
        im = ax.imshow(data, cmap=cmap, vmin=-vlim, vmax=+vlim, origin='lower')
        ax.set_xticks([])
        ax.set_yticks([])

        # Top column headers
        if m == 0:
            ax.set_title(f'{amp} mA RMS', fontsize=14, fontweight='bold', pad=10)

        # Left row headers
        if col_idx == 0:
            ax.set_ylabel(f'Mode {m+1}', fontsize=12, fontweight='bold', rotation=0, labelpad=35, va='center')

# Adjust layout to accommodate colorbar on the right
fig.subplots_adjust(left=0.08, right=0.86, top=0.97, bottom=0.02, wspace=0.05, hspace=0.08)

# Colorbar spanning the whole height
cbar_ax = fig.add_axes([0.88, 0.15, 0.025, 0.70])
cbar = fig.colorbar(im, cax=cbar_ax)
cbar.set_label('Surface Change $\\Delta W$ (nm, Low-Order Z1-Z4 Subtracted)', fontsize=13, fontweight='bold', labelpad=12)
cbar.ax.tick_params(labelsize=11)

fig.suptitle('M10 Active Mirror: 14 SVD Modes Differential Surface Change\n'
             'Comparison at 15 mA, 45 mA, and 90 mA RMS (Tip/Tilt/Piston/Focus Subtracted, Shared Colorscale: ±300 nm)',
             fontsize=14, fontweight='bold', y=0.99)

for d in OUTPUT_DIRS:
    out_path = os.path.join(d, 'svd14_surface_maps_14x3.png')
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    print(f"Saved Figure 2 to {out_path}")
plt.close()

print("All figures regenerated successfully.")

