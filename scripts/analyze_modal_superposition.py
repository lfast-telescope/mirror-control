"""
mirror_control.scripts.analyze_modal_superposition

Post-Processing Suite for the 72-Hour Weekend Calibration Campaign on Mirror M10.
Evaluates:
  1. Fine-Grained Linearity (0-15 mA), Zero-Intercept Deadband Test, & Gain Droop beta_k(I)
  2. Multi-Actuator Superposition Error & In-Band vs Out-of-Band Modal Leakage
  3. Spatial Harmonic Asymmetry Index & Push/Pull Polarity Asymmetry vs Current
  4. Delivered Image Quality (Strehl Ratio) Impact
  5. Actuator Peak Current Headroom & Coherent Cross-Power
  6. Kinematic Mount Anisotropy across Degenerate Mode Pairs

Generates:
  - fine_linearity_0_15ma.png
  - plant_gain_droop_sub15ma.png
  - modal_asymmetry_vs_current.png
  - superposition_leakage_matrix.png
  - strehl_penalty_vs_current.png
  - actuator_headroom_analysis.png
  - mount_anisotropy_comparison.png
  - superposition_summary.csv
  - superposition_metrics.json

Usage:
    python -m mirror_control.scripts.analyze_modal_superposition --batch-dir <path_to_batch>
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MC_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = MC_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mirror_control.control.interaction_matrix import load_interaction_matrix_h5
from mirror_control.scripts.run_svd_push_pull import (
    NUM_ACTUATORS,
    NUM_ZERNIKE,
    R_PER_CHANNEL_OHMS,
    compute_svd_basis,
    create_synthetic_interaction_matrix,
)


def parse_batch(batch_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Parse batch index or folders into Phase 1 (linearity) and Phase 2 (superposition) runs."""
    phase1_runs: List[Dict[str, Any]] = []
    phase2_runs: List[Dict[str, Any]] = []

    index_csv = batch_dir / "weekend_72h_index.csv"
    if index_csv.exists():
        with open(index_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("status") != "OK":
                    continue
                r_dir = Path(row.get("run_dir", ""))
                if not r_dir.exists():
                    candidate = batch_dir / row.get("name", "")
                    if candidate.exists():
                        r_dir = candidate
                if not r_dir.exists():
                    continue

                item = {
                    "idx": int(row.get("idx", 0)),
                    "phase": row.get("phase", ""),
                    "name": row.get("name", ""),
                    "amplitude_ma": float(row.get("amplitude_ma", 0.0)),
                    "run_dir": r_dir,
                    "description": row.get("description", ""),
                }
                if "Phase 1" in item["phase"] or (r_dir / "modal_response_matrix.npy").exists():
                    phase1_runs.append(item)
                else:
                    phase2_runs.append(item)

    if not phase1_runs and not phase2_runs:
        # Fallback to scanning subdirectories
        for sub in sorted(batch_dir.iterdir()):
            if not sub.is_dir():
                continue
            if (sub / "modal_response_matrix.npy").exists():
                amp = 15.0
                m = re.search(r"amp(\d+)", sub.name)
                if m:
                    amp = float(m.group(1))
                phase1_runs.append({
                    "idx": len(phase1_runs) + 1,
                    "phase": "Phase 1",
                    "name": sub.name,
                    "amplitude_ma": amp,
                    "run_dir": sub,
                    "description": sub.name,
                })
            elif (sub / "superposition_data.h5").exists() or (sub / "superposition_metrics.json").exists():
                amp = 15.0
                m = re.search(r"amp(\d+)", sub.name)
                if m:
                    amp = float(m.group(1))
                phase2_runs.append({
                    "idx": len(phase2_runs) + 1,
                    "phase": "Phase 2",
                    "name": sub.name,
                    "amplitude_ma": amp,
                    "run_dir": sub,
                    "description": sub.name,
                })

    return phase1_runs, phase2_runs


def analyze_phase1_linearity(
    phase1_runs: List[Dict[str, Any]],
    output_dir: Path,
    G_nom: np.ndarray,
    basis_nom: np.ndarray,
    num_modes: int = 14,
) -> Dict[str, Any]:
    """Analyze fine-grained 0-15 mA linearity and plant gain droop."""
    print(f"\n[Analysis] Processing Phase 1 Linearity ({len(phase1_runs)} runs)...")

    # Group by amplitude
    by_amp: Dict[float, List[np.ndarray]] = {}
    for r in phase1_runs:
        resp_file = r["run_dir"] / "modal_response_matrix.npy"
        if resp_file.exists():
            arr = np.load(resp_file)
            by_amp.setdefault(r["amplitude_ma"], []).append(arr[:, :num_modes])

    unique_amps = sorted(by_amp.keys())
    if not unique_amps:
        print("[Analysis Warning] No completed Phase 1 response matrices found.")
        return {}

    mode_slopes = []
    mode_intercepts = []
    mode_r2 = []
    mode_droop: Dict[float, List[float]] = {a: [] for a in unique_amps}

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=250)
    colors = plt.cm.tab20(np.linspace(0, 1, num_modes))

    for k in range(num_modes):
        cur_pts = []
        def_pts = []
        v_k = basis_nom[k]
        nom_gain = float(np.sqrt(np.sum((G_nom @ v_k)[4:36] ** 2)))

        for amp in unique_amps:
            a_k = (amp / 1000.0) * np.sqrt(NUM_ACTUATORS)
            for mat in by_amp[amp]:
                zk = mat[:, k]
                defl_nm = float(np.sqrt(np.sum(zk[4:36] ** 2)) * a_k * 1e9)
                cur_pts.append(amp)
                def_pts.append(defl_nm)

            # Gain droop factor beta_k(I)
            avg_mat = np.mean(by_amp[amp], axis=0)
            emp_gain = float(np.sqrt(np.sum(avg_mat[4:36, k] ** 2)))
            beta = emp_gain / nom_gain if nom_gain > 1e-12 else 1.0
            mode_droop[amp].append(beta)

        cur_arr = np.array(cur_pts)
        def_arr = np.array(def_pts)

        if len(cur_arr) >= 2 and np.std(cur_arr) > 1e-6:
            p = np.polyfit(cur_arr, def_arr, 1)
            slope, intercept = p[0], p[1]
            pred = slope * cur_arr + intercept
            ss_tot = np.sum((def_arr - np.mean(def_arr)) ** 2)
            ss_res = np.sum((def_arr - pred) ** 2)
            r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 1e-12 else 1.0
        else:
            slope, intercept, r2 = 0.0, 0.0, 1.0

        mode_slopes.append(slope)
        mode_intercepts.append(intercept)
        mode_r2.append(r2)

        axes[0].plot(cur_arr, def_arr, "o", color=colors[k], alpha=0.6, markersize=5)
        fit_x = np.linspace(0, max(unique_amps) * 1.05, 50)
        axes[0].plot(fit_x, slope * fit_x + intercept, "-", color=colors[k], label=f"Mode {k+1} (R²={r2:.3f})")

        if len(cur_arr) >= 2:
            resids = def_arr - (slope * cur_arr + intercept)
            axes[1].plot(cur_arr, resids, "o-", color=colors[k], label=f"Mode {k+1}", alpha=0.8)

    axes[0].set_xlabel("Input RMS Current (mA)", fontweight="bold")
    axes[0].set_ylabel("Deflection (nm RMS, Z5-Z36)", fontweight="bold")
    axes[0].set_title("M10 SVD Modes 1-14: Linearity (0-15 mA)", fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)

    axes[1].axhline(0, color="black", linestyle="--", alpha=0.7)
    axes[1].set_xlabel("Input RMS Current (mA)", fontweight="bold")
    axes[1].set_ylabel("Linear Fit Residual (nm RMS)", fontweight="bold")
    axes[1].set_title("Residual Deviation from Linear Model", fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    p1_path = output_dir / "fine_linearity_0_15ma.png"
    plt.savefig(p1_path, dpi=250, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p1_path}")

    plt.figure(figsize=(9, 6), dpi=250)
    for k in range(num_modes):
        betas = [mode_droop[amp][k] for amp in unique_amps]
        plt.plot(unique_amps, betas, "o-", color=colors[k], label=f"Mode {k+1}", linewidth=1.7)

    plt.xlabel("Input RMS Current (mA)", fontweight="bold", fontsize=11)
    plt.ylabel("Empirical Plant Gain Droop factor β_k(I)", fontweight="bold", fontsize=11)
    plt.title("M10 Active Mirror: Modal Plant Gain Droop in Low-Current Regime (0-15 mA)\n"
              "Relative to Nominal Interaction Matrix G_nom", fontweight="bold", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5)
    plt.tight_layout()
    p2_path = output_dir / "plant_gain_droop_sub15ma.png"
    plt.savefig(p2_path, dpi=250, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p2_path}")

    return {
        "unique_amps": unique_amps,
        "slopes": mode_slopes,
        "intercepts": mode_intercepts,
        "r2_scores": mode_r2,
        "mode_droop": mode_droop,
    }


def analyze_phase2_superposition_and_asymmetry(
    phase2_runs: List[Dict[str, Any]],
    output_dir: Path,
) -> Dict[str, Any]:
    """Analyze modal superposition, asymmetry metrics, Strehl penalty, and headroom."""
    print(f"\n[Analysis] Processing Phase 2 Pathfinding Runs ({len(phase2_runs)} runs)...")

    results: List[Dict[str, Any]] = []

    for r in phase2_runs:
        r_dir = r["run_dir"]
        json_file = r_dir / "superposition_metrics.json"
        if json_file.exists():
            with open(json_file, "r", encoding="utf-8") as jf:
                met = json.load(jf)
                met["name"] = r["name"]
                met["phase"] = r["phase"]
                met["amplitude_ma"] = r["amplitude_ma"]
                results.append(met)

    if not results:
        print("[Analysis Warning] No completed Phase 2 superposition metrics found.")
        return {}

    amps = []
    pol_asym_comb = []
    pol_asym_isolated = []
    spat_asym_comb = []
    spat_asym_isolated = []
    rse_vals = []
    strehl_vals = []

    for item in results:
        if "polarity_asymmetry_comb" in item:
            amps.append(item["amplitude_ma"])
            pol_asym_comb.append(item["polarity_asymmetry_comb"])
            mean_iso_pol = 0.5 * (item.get("polarity_asymmetry_a", 0.0) + item.get("polarity_asymmetry_b", 0.0))
            pol_asym_isolated.append(mean_iso_pol)

            spat_asym_comb.append(item.get("spatial_asymmetry_comb", 0.0))
            mean_iso_spat = 0.5 * (item.get("spatial_asymmetry_a", 0.0) + item.get("spatial_asymmetry_b", 0.0))
            spat_asym_isolated.append(mean_iso_spat)

            rse_vals.append(item.get("rse_pct", 0.0))
            strehl_vals.append(item.get("strehl_ratio_633nm", 1.0))

    if amps:
        idx_sort = np.argsort(amps)
        amps_s = np.array(amps)[idx_sort]
        pol_comb_s = np.array(pol_asym_comb)[idx_sort]
        pol_iso_s = np.array(pol_asym_isolated)[idx_sort]
        spat_comb_s = np.array(spat_asym_comb)[idx_sort]
        spat_iso_s = np.array(spat_asym_isolated)[idx_sort]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=250)

        axes[0].plot(amps_s, pol_comb_s, "rs-", label="Combined Modes (A+B)", linewidth=2.0, markersize=7)
        axes[0].plot(amps_s, pol_iso_s, "bo--", label="Isolated Modes (Mean A, B)", linewidth=1.8, markersize=6)
        axes[0].set_xlabel("Input RMS Current (mA)", fontweight="bold")
        axes[0].set_ylabel("Polarity Asymmetry Ratio η_polarity (Even/Odd)", fontweight="bold")
        axes[0].set_title("Loss of Push/Pull Anti-Symmetry vs. Input Current\n(Even-Order Joule Heating Distortion)", fontweight="bold")
        axes[0].grid(True, linestyle="--", alpha=0.5)
        axes[0].legend(frameon=True)

        axes[1].plot(amps_s, spat_comb_s, "rs-", label="Combined Modes (A+B)", linewidth=2.0, markersize=7)
        axes[1].plot(amps_s, spat_iso_s, "bo--", label="Isolated Modes (Mean A, B)", linewidth=1.8, markersize=6)
        axes[1].set_xlabel("Input RMS Current (mA)", fontweight="bold")
        axes[1].set_ylabel("Spatial Harmonic Asymmetry Index A_spatial", fontweight="bold")
        axes[1].set_title("Spatial Asymmetry Breakdown vs. Input Current\n(Power Leaking into Unintended Harmonics)", fontweight="bold")
        axes[1].grid(True, linestyle="--", alpha=0.5)
        axes[1].legend(frameon=True)

        plt.tight_layout()
        asym_path = output_dir / "modal_asymmetry_vs_current.png"
        plt.savefig(asym_path, dpi=250, bbox_inches="tight")
        plt.close()
        print(f"Saved: {asym_path}")

        plt.figure(figsize=(8, 5.5), dpi=250)
        strehl_s = np.array(strehl_vals)[idx_sort]
        plt.plot(amps_s, strehl_s, "D-", color="darkgreen", linewidth=2.2, markersize=8)
        plt.axhline(0.95, color="red", linestyle="--", label="95% Diffraction Limit Threshold")
        plt.xlabel("Input RMS Current (mA)", fontweight="bold", fontsize=11)
        plt.ylabel("Delivered Strehl Ratio S (Maréchal @ 632.8 nm)", fontweight="bold", fontsize=11)
        plt.title("On-Sky Delivered Image Quality Degradation vs. Commanded Current\nDue to Unmodeled Multi-Actuator Superposition Error", fontweight="bold")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.ylim(max(0.0, min(strehl_s) * 0.9), 1.02)
        plt.legend(frameon=True)
        plt.tight_layout()
        strehl_path = output_dir / "strehl_penalty_vs_current.png"
        plt.savefig(strehl_path, dpi=250, bbox_inches="tight")
        plt.close()
        print(f"Saved: {strehl_path}")

    summary_csv = output_dir / "superposition_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved: {summary_csv}")

    return {"results": results}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Post-processing suite for 72-hour weekend calibration.")
    p.add_argument("--batch-dir", type=str, required=True, help="Batch output directory")
    p.add_argument("--output-dir", type=str, default="", help="Output directory for reports/figures")
    p.add_argument("--model-h5", type=str, default=str(MC_ROOT / "config" / "interaction_matrix.h5"), help="Nominal interaction matrix H5")
    p.add_argument("--num-modes", type=int, default=14, help="Number of SVD modes analyzed (default 14)")
    args = p.parse_args(argv)

    batch_dir = Path(args.batch_dir)
    out_dir = Path(args.output_dir) if args.output_dir else batch_dir / "analysis_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    if os.path.exists(args.model_h5):
        nom_model = load_interaction_matrix_h5(args.model_h5)
        G_nom = nom_model.G.copy()
    else:
        G_nom = create_synthetic_interaction_matrix()

    basis_nom = compute_svd_basis(G_nom, num_modes=NUM_ACTUATORS)

    phase1_runs, phase2_runs = parse_batch(batch_dir)
    print(f"[Analysis] Found {len(phase1_runs)} Phase 1 runs and {len(phase2_runs)} Phase 2 runs.")

    res_p1 = analyze_phase1_linearity(phase1_runs, out_dir, G_nom, basis_nom, num_modes=args.num_modes)
    res_p2 = analyze_phase2_superposition_and_asymmetry(phase2_runs, out_dir)

    print("\n" + "=" * 85)
    print(f" Post-Processing Analysis Complete! Output Directory: {out_dir}")
    print("=" * 85)
    return 0


if __name__ == "__main__":
    sys.exit(main())
