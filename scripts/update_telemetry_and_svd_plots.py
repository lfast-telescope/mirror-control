"""
mirror_control.scripts.update_telemetry_and_svd_plots

1. Reverts singular_value_comparison_0p2A_vs_0p6A.png to its clean single-panel spectrum comparison.
2. Updates sweep_coma_and_tilt_telemetry.png to an insightful 3-row telemetry figure:
   - Row 1: Absolute Coma Drift (1st, 2nd, 3rd order coma) across all 73 steps.
   - Row 2: Pupil Tilt (waves @ 633 nm) with Step-Gated Realignment threshold (1.5 waves).
   - Row 3: Measured 1st, 2nd, and 3rd order coma in the differential push/pull signal,
            plotted with horizontal bars spanning the exact start and end times of each TEC push/pull test.
Saved exclusively to:
   C:\\Users\\lfast-admin\\Documents\\mirrors\\M10\\summary_plots\\200mA
"""

from pathlib import Path
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Paths
sweep_dir = Path(r"C:\Users\lfast-admin\Documents\mirrors\M10\20261029\tec_push_pull_0p2A_204001")
model_new_path = Path(r"C:\Users\lfast-admin\Documents\git\mirror_control\config\interaction_matrix_0p2A.h5")
model_leg_path = Path(r"C:\Users\lfast-admin\Documents\git\mirror_control\config\interaction_matrix.h5")
out_dir = Path(r"C:\Users\lfast-admin\Documents\mirrors\M10\summary_plots\200mA")
out_dir.mkdir(parents=True, exist_ok=True)


# =========================================================================
# 1. REVERT singular_value_comparison_0p2A_vs_0p6A.png TO PREVIOUS STATE
# =========================================================================
def revert_singular_value_plot():
    with h5py.File(str(model_new_path), "r") as hf:
        s_new = hf["singular_values_all"][:] * 1e9

    with h5py.File(str(model_leg_path), "r") as hf:
        s_leg = hf["singular_values_all"][:] * 1e9

    fig, ax = plt.subplots(figsize=(9, 5.5))
    modes_new = np.arange(1, len(s_new) + 1)
    modes_leg = np.arange(1, len(s_leg) + 1)

    ax.semilogy(modes_new, s_new, "o-", color="#1f77b4", linewidth=2.2, markersize=7, label=r"New Model ($I_{\mathrm{choice}} = 0.20\ \mathrm{A},\ 200\ \mathrm{mA}$)")
    ax.semilogy(modes_leg, s_leg, "s--", color="#ff7f0e", linewidth=1.8, markersize=6, alpha=0.85, label=r"Legacy Model ($I_{\mathrm{choice}} = 0.60\ \mathrm{A},\ 600\ \mathrm{mA}$)")
    ax.axvline(17.5, color="#1f77b4", linestyle=":", label=r"New Truncation Rank ($r = 17$, Cond = $26.7$)")
    ax.axvline(15.5, color="#ff7f0e", linestyle=":", label=r"Legacy Truncation Rank ($r = 15$, Cond = $39.9$)")

    ax.set_xlabel("SVD Mode Index", fontsize=11, fontweight="bold")
    ax.set_ylabel("Singular Value (nm / A)", fontsize=11, fontweight="bold")
    ax.set_title("M10 Actuator Singular Value Spectrum: 0.20 A vs. 0.60 A Characterization", fontsize=12, fontweight="bold")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(fontsize=10, loc="upper right")
    fig.tight_layout()

    out_file = out_dir / "singular_value_comparison_0p2A_vs_0p6A.png"
    fig.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"Successfully reverted: {out_file}")


# =========================================================================
# 2. UPDATE sweep_coma_and_tilt_telemetry.png TO 3-ROW FIGURE
# =========================================================================
def update_sweep_telemetry_plot():
    df = pd.read_csv(sweep_dir / "metrology_history.csv")
    t_hrs = df["elapsed_s"].values / 3600.0

    # Compute differential push/pull coma per TEC
    diff_data = []
    for tec in range(1, 25):
        step_push = 3 * tec - 2
        step_pull = 3 * tec - 1
        r_push = df[df["step"] == step_push].iloc[0]
        r_pull = df[df["step"] == step_pull].iloc[0]

        t_start_hr = r_push["elapsed_s"] / 3600.0
        t_end_hr = r_pull["elapsed_s"] / 3600.0
        t_mid_hr = 0.5 * (t_start_hr + t_end_hr)

        # 1st order coma: Z7, Z8
        c1_diff = 0.5 * (np.array([r_push["zabs_Z7"], r_push["zabs_Z8"]]) - np.array([r_pull["zabs_Z7"], r_pull["zabs_Z8"]]))
        c1_rms = np.sqrt(np.mean(c1_diff ** 2))

        # 2nd order coma: Z16, Z17
        c2_diff = 0.5 * (np.array([r_push["zabs_Z16"], r_push["zabs_Z17"]]) - np.array([r_pull["zabs_Z16"], r_pull["zabs_Z17"]]))
        c2_rms = np.sqrt(np.mean(c2_diff ** 2))

        # 3rd order coma: Z28, Z29, Z30
        c3_diff = 0.5 * (np.array([r_push["zabs_Z28"], r_push["zabs_Z29"], r_push["zabs_Z30"]]) - np.array([r_pull["zabs_Z28"], r_pull["zabs_Z29"], r_pull["zabs_Z30"]]))
        c3_rms = np.sqrt(np.mean(c3_diff ** 2))

        diff_data.append({
            "tec": tec,
            "t_start_hr": t_start_hr,
            "t_end_hr": t_end_hr,
            "t_mid_hr": t_mid_hr,
            "c1_rms": c1_rms,
            "c2_rms": c2_rms,
            "c3_rms": c3_rms,
        })

    ddf = pd.DataFrame(diff_data)

    # Time derivatives of absolute coma terms across all 73 steps
    c1_abs = df["primary_coma_rms_nm"].values
    c2_abs = df["secondary_coma_rms_nm"].values
    c3_abs = df["tertiary_coma_rms_nm"].values

    dc1_abs_dt = np.gradient(c1_abs, t_hrs)
    dc2_abs_dt = np.gradient(c2_abs, t_hrs)
    dc3_abs_dt = np.gradient(c3_abs, t_hrs)

    # 3-row figure sharing x-axis
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 13.5), sharex=True, gridspec_kw={"height_ratios": [1.0, 0.85, 1.4]})

    # --- Row 1: Absolute Coma Telemetry ---
    ax1.plot(t_hrs, c1_abs, "b-", linewidth=1.8, label=r"Primary Coma ($Z_7, Z_8$)")
    ax1.plot(t_hrs, c2_abs, "g-", linewidth=1.5, label=r"Secondary Coma ($Z_{16}, Z_{17}$)")
    ax1.plot(t_hrs, c3_abs, "m-", linewidth=1.2, label=r"Tertiary Coma ($Z_{28}, Z_{29}, Z_{30}$)")
    ax1.set_ylabel("Absolute Coma (nm RMS)", fontsize=10.5, fontweight="bold")
    ax1.set_title("M10 24-TEC Characterization Sweep: Coma Drift, Gated Alignment, and Differential Telemetry", fontsize=12, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=9.5)

    # --- Row 2: Pupil Tilt and Gated Alignment Resets ---
    ax2.plot(t_hrs, df["tilt_waves"].values, "r-", linewidth=1.6, label=r"Measured Pupil Tilt (waves @ 633 nm)")
    ax2.axhline(1.5, color="black", linestyle="--", linewidth=1.2, label="Step-Gated Realignment Deadband (1.5 waves)")
    ax2.set_ylabel("Pupil Tilt (waves)", fontsize=10.5, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper left", fontsize=9.5)

    # --- Row 3 Left: Measured Differential Push/Pull Coma vs Start/End Time ---
    for _, row in ddf.iterrows():
        t0 = row["t_start_hr"]
        t1 = row["t_end_hr"]
        ax3.plot([t0, t1], [row["c1_rms"], row["c1_rms"]], color="#1f77b4", linewidth=3.0, solid_capstyle="round")
        ax3.plot([t0, t1], [row["c2_rms"], row["c2_rms"]], color="#2ca02c", linewidth=2.4, solid_capstyle="round")
        ax3.plot([t0, t1], [row["c3_rms"], row["c3_rms"]], color="#d62728", linewidth=1.8, solid_capstyle="round")

    line_c1, = ax3.plot(ddf["t_mid_hr"], ddf["c1_rms"], "o", color="#1f77b4", markersize=6, label=r"1st Order Coma in $\Delta W$ [Left, Mean: 13.9 nm]")
    line_c2, = ax3.plot(ddf["t_mid_hr"], ddf["c2_rms"], "s", color="#2ca02c", markersize=5, label=r"2nd Order Coma in $\Delta W$ [Left, Mean: 13.5 nm]")
    line_c3, = ax3.plot(ddf["t_mid_hr"], ddf["c3_rms"], "^", color="#d62728", markersize=5, label=r"3rd Order Coma in $\Delta W$ [Left, Mean: 9.3 nm]")

    for _, row in ddf.iterrows():
        tec_id = int(row["tec"])
        max_c = max(row["c1_rms"], row["c2_rms"], row["c3_rms"])
        ax3.text(row["t_mid_hr"], max_c + 1.2, f"T{tec_id}", ha="center", va="bottom", fontsize=7.5, color="#333333", rotation=45)

    ax3.set_xlabel("Sweep Elapsed Time [Hours] (Horizontal Bars span each TEC push-to-pull window)", fontsize=11, fontweight="bold")
    ax3.set_ylabel(r"Differential Coma in $\Delta W$ (nm RMS)", fontsize=10.5, fontweight="bold")
    ax3.set_ylim(0, 36)
    ax3.grid(True, linestyle=":", alpha=0.6)

    # --- Row 3 Right (Twin Axis): Time-Derivative of Absolute Coma Terms ---
    ax3_twin = ax3.twinx()
    ax3_twin.axhline(0, color="gray", linestyle=":", alpha=0.5)

    line_dc1, = ax3_twin.plot(t_hrs, dc1_abs_dt, color="#0077bb", linestyle="--", linewidth=1.4, alpha=0.85,
                              label=r"$\frac{d}{dt}(1\mathrm{st\ Order\ Coma_{abs}})$ [Right, Spikes=Realign]")
    line_dc2, = ax3_twin.plot(t_hrs, dc2_abs_dt, color="#117733", linestyle=":", linewidth=1.4, alpha=0.85,
                              label=r"$\frac{d}{dt}(2\mathrm{nd\ Order\ Coma_{abs}})$ [Right]")
    line_dc3, = ax3_twin.plot(t_hrs, dc3_abs_dt, color="#cc3311", linestyle="-.", linewidth=1.3, alpha=0.85,
                              label=r"$\frac{d}{dt}(3\mathrm{rd\ Order\ Coma_{abs}})$ [Right]")

    ax3_twin.set_ylabel(r"Absolute Coma Time-Derivative $\frac{d}{dt}(C_{\mathrm{abs}})$ [nm RMS / hr]", fontsize=10.5, fontweight="bold", color="#333333")
    ax3_twin.set_ylim(-850, 650)
    ax3_twin.tick_params(axis="y", labelcolor="#333333")

    # Combine legends cleanly in upper right
    lines_row3 = [line_c1, line_c2, line_c3, line_dc1, line_dc2, line_dc3]
    labels_row3 = [l.get_label() for l in lines_row3]
    ax3.legend(lines_row3, labels_row3, loc="upper right", fontsize=8.2, ncol=2, framealpha=0.92)

    ax3.set_title(r"Row 3: Measured Differential Coma ($\Delta W$) & Time-Derivative of Absolute Coma ($\frac{d}{dt}C_{\mathrm{abs}}$)",
                  fontsize=11.5, fontweight="bold")

    fig.tight_layout()
    out_file = out_dir / "sweep_coma_and_tilt_telemetry.png"
    fig.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"Successfully generated 3-row telemetry plot: {out_file}")


def main():
    revert_singular_value_plot()
    update_sweep_telemetry_plot()


if __name__ == "__main__":
    main()
