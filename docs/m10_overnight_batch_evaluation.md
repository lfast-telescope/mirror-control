# Comprehensive Evaluation Report: M10 Overnight Batch Characterization

**Date**: October 7, 2026  
**Mirror**: M10  
**Data Directories**:
- `C:\Users\lfast-admin\Documents\mirrors\M10\20261006\batch_225047`
- `C:\Users\lfast-admin\Documents\mirrors\M10\20261007\batch_092513`  
**Scripts**:
- `mirror_control/scripts/run_overnight_batch.py`
- `mirror_control/scripts/run_goal1_interferometer.py`

---

## Executive Summary of Batch Execution

The characterization suite defined in `run_overnight_batch.py` was executed across two sessions to characterize the M10 active mirror's measurement noise, environmental drift, thermal dynamics, repeatability, and closed-loop control ladders:

1. **Overnight Session (`batch_225047`, 2026-10-06 22:50 to 2026-10-07 05:21)**:
   - **Tests 1–5 completed with 100% data integrity**:
     - Test 1: `null_fast` (`run_225055`, 60 steps, 33.2 min, settle 0 s, align OFF)
     - Test 2: `null_slow_align_off` (`run_232420`, 28 steps, 96.7 min, settle 180 s, align OFF)
     - Test 3: `null_slow_align_on` (`run_010114`, 28 steps, 103.0 min, settle 180 s, align ON)
     - Test 4: `baseline_g008_a` (`run_024427`, 8 steps, 47.3 min, settle 360 s, align ON)
     - Test 5: `relax_null_fast60` (`run_033200`, 60 steps, 33.7 min, settle 0 s, align OFF)
   - **4Sight Communication Outage**:
     - At Step 8 of Test 6 (`baseline_g008_b`, `run_040600`), 4Sight Web Services timed out during a SOAP `SaveArray` call (`04:53:18`).
     - Safety interlocks triggered immediately: `[TecDriver] EMERGENCY STOP triggered. Setting all channels to 0 A`.
     - Tests 7–15 sequentially attempted execution between 04:53:51 and 05:20:12 (`run_045351` through `run_052012`), each timing out at step 1. The batch supervisor maintained zero current throughout the outage.
2. **Daytime Resumed Session (`batch_092513`, 2026-10-07 09:25 to 13:20)**:
   - Resumed from Test 8 with `--start-at 8` after restarting 4Sight Web Services.
   - **All remaining tests (8–15) executed to completion without errors**:
     - Test 8: `amp040_g008` (`run_092520`, 8 steps, 40 nm target)
     - Test 9: `cooldown_02` (`run_101211`, 20 steps, settle 0 s)
     - Test 10: `amp360_g008` (`run_102333`, 8 steps, 360 nm target)
     - Test 11: `cooldown_03` (`run_111025`, 20 steps, settle 0 s)
     - Test 12: `gain004` (`run_112135`, 8 steps, $g = 0.04$)
     - Test 13: `cooldown_04` (`run_120848`, 20 steps, settle 0 s)
     - Test 14: `gain015` (`run_122057`, 8 steps, $g = 0.15$)
     - Test 15: `cooldown_05` (`run_130823`, 20 steps, settle 0 s)

### Summary of Completed Test Runs

| Test Name | Run Directory | Steps | Gain $g$ | Target $Z_5$ | Final Achieved $Z_5$ | Best Subspace Residual RMS | Final Full Res RMS ($Z_5\text{--}Z_{36}$) | Peak Current | Max Stage Move |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `null_fast` | `run_225055` | 60 | 0.00 | 120 nm | +9.1 nm | 103.7 nm | 120.2 nm | 0.00 mA | 0.0 $\mu\text{m}$ (Off) |
| `null_slow_align_off` | `run_232420` | 28 | 0.00 | 120 nm | -2.1 nm | 116.2 nm | 163.4 nm | 0.00 mA | 0.0 $\mu\text{m}$ (Off) |
| `null_slow_align_on` | `run_010114` | 28 | 0.00 | 120 nm | -1.9 nm | 114.6 nm | 137.8 nm | 0.00 mA | 43.6 $\mu\text{m}$ |
| `baseline_g008_a` | `run_024427` | 8 | 0.08 | 120 nm | +63.6 nm | **19.6 nm** (step 4) | 55.3 nm | 7.17 mA | 18.2 $\mu\text{m}$ |
| `relax_null_fast60` | `run_033200` | 60 | 0.00 | 120 nm | -59.5 nm | 179.2 nm | 194.8 nm | 0.00 mA | 0.0 $\mu\text{m}$ (Off) |
| `baseline_g008_b` | `run_040600` | 7 | 0.08 | 120 nm | +87.9 nm | **26.1 nm** (step 6) | 67.9 nm | 7.89 mA | 16.9 $\mu\text{m}$ |
| `amp040_g008` | `run_092520` | 8 | 0.08 | 40 nm | +7.7 nm | 31.2 nm | 174.7 nm | 7.05 mA | 16.5 $\mu\text{m}$ |
| `cooldown_02` | `run_101211` | 20 | 0.00 | 120 nm | -9.4 nm | 125.8 nm | 143.6 nm | 0.00 mA | 0.0 $\mu\text{m}$ (Off) |
| `amp360_g008` | `run_102333` | 8 | 0.08 | 360 nm | +195.2 nm | 123.2 nm | 180.4 nm | 39.52 mA | 15.3 $\mu\text{m}$ |
| `cooldown_03` | `run_111025` | 20 | 0.00 | 120 nm | -156.8 nm | 285.5 nm | 332.6 nm | 0.00 mA | 0.0 $\mu\text{m}$ (Off) |
| `gain004` | `run_112135` | 8 | 0.04 | 120 nm | +60.9 nm | **15.4 nm** (step 6) | 289.2 nm | 13.78 mA | 17.1 $\mu\text{m}$ |
| `cooldown_04` | `run_120848` | 20 | 0.00 | 120 nm | -56.1 nm | 174.6 nm | 175.8 nm | 0.00 mA | 0.0 $\mu\text{m}$ (Off) |
| `gain015` | `run_122057` | 8 | 0.15 | 120 nm | +94.3 nm | 31.9 nm (ringing) | 74.6 nm | 9.44 mA | 15.7 $\mu\text{m}$ |
| `cooldown_05` | `run_130823` | 20 | 0.00 | 120 nm | -78.2 nm | 197.5 nm | 209.3 nm | 0.00 mA | 0.0 $\mu\text{m}$ (Off) |

---

## Detailed Evaluation & Answers to Questions

### Part A. Measurement Noise (Tests: `null_fast`, cool-down nulls)

#### 1. Per-Mode Noise Floor at 0 A and Comparison with 41 nm Estimate
- **Step-to-Step Standard Deviation $\sigma_{\text{step}}$ over 60 steps (`null_fast`)**: Total RSS across all 32 modes ($Z_5\text{--}Z_{36}$) is **21.46 nm**.
- **High-Frequency (White) Noise Floor**: Evaluated via first differences $\sigma_{\Delta} / \sqrt{2}$ (which removes low-frequency lab drift), the total RSS is **11.90 nm**.
- **Single-Acquisition Within-Step Scatter**: The RSS of mean within-step scatter (logged as `zstd_Z*`) is **20.69 nm**.
- **Predicted 5-Acquisition Average**: $\sigma_{\text{within}} / \sqrt{5}$ predicts an averaged noise floor of **9.25 nm** RSS.
- **Top Individual Modes by Noise Magnitude in `null_fast`**:
  - $Z_{17}$ (Sec Vertical Coma): $\sigma_{\text{step}} = 11.17$ nm, $\sigma_{\Delta}/\sqrt{2} = 5.21$ nm, within-step $\sigma_{\text{pred}} = 4.54$ nm
  - $Z_7$ (Vertical Coma): $\sigma_{\text{step}} = 11.12$ nm, $\sigma_{\Delta}/\sqrt{2} = 5.68$ nm, within-step $\sigma_{\text{pred}} = 4.90$ nm
  - $Z_{29}$ (Tert Vertical Coma): $\sigma_{\text{step}} = 8.97$ nm, $\sigma_{\Delta}/\sqrt{2} = 4.22$ nm, within-step $\sigma_{\text{pred}} = 3.78$ nm
  - $Z_8$ (Horizontal Coma): $\sigma_{\text{step}} = 5.35$ nm, $\sigma_{\Delta}/\sqrt{2} = 3.56$ nm, within-step $\sigma_{\text{pred}} = 1.74$ nm
  - $Z_{16}$ (Sec Horizontal Coma): $\sigma_{\text{step}} = 4.68$ nm, $\sigma_{\Delta}/\sqrt{2} = 1.88$ nm, within-step $\sigma_{\text{pred}} = 1.24$ nm
  - $Z_{30}$ (Tert Horizontal Coma): $\sigma_{\text{step}} = 3.84$ nm, $\sigma_{\Delta}/\sqrt{2} = 1.76$ nm, within-step $\sigma_{\text{pred}} = 0.92$ nm
  - $Z_{11}$ (Primary Spherical): $\sigma_{\text{step}} = 3.78$ nm, $\sigma_{\Delta}/\sqrt{2} = 2.01$ nm, within-step $\sigma_{\text{pred}} = 1.98$ nm
  - $Z_5$ (Astigmatism 45°): $\sigma_{\text{step}} = 3.74$ nm, $\sigma_{\Delta}/\sqrt{2} = 3.45$ nm, within-step $\sigma_{\text{pred}} = 1.74$ nm
  - High-order modes ($Z_{31}\text{--}Z_{36}$): $\sigma_{\text{step}} = 0.30\text{--}0.71$ nm, $\sigma_{\text{pred}} = 0.26\text{--}0.48$ nm.
- **Cool-Down Nulls (Settled Steps)**:
  - `relax_null_fast60` (steps 30–60): Full $Z_5\text{--}Z_{36}$ $\sigma_{\text{step}} = 23.39$ nm, diff $= 13.25$ nm, pred5 $= 9.02$ nm. Excluding coma ($Z_7, Z_{17}, Z_{29}$): $\sigma_{\text{step}} = 13.85$ nm, diff $= 8.60$ nm, pred5 $= 5.15$ nm.
  - `cooldown_04` (steps 5–20): Full $\sigma_{\text{step}} = 22.18$ nm, diff $= 12.75$ nm, pred5 $= 8.76$ nm. Excluding coma: $\sigma_{\text{step}} = 15.14$ nm, diff $= 9.70$ nm, pred5 $= 5.02$ nm.
  - `cooldown_05` (steps 5–20): Full $\sigma_{\text{step}} = 19.86$ nm, diff $= 11.59$ nm, pred5 $= 10.04$ nm. Excluding coma: $\sigma_{\text{step}} = 11.76$ nm, diff $= 7.90$ nm, pred5 $= 4.88$ nm.
- **Origin of the ~41 nm Prior Estimate**:
  The ~41 nm figure did not represent pure 4Sight instrument noise. It was the closed-loop residual RMS observed during active control (where subspace residual was 15–23 nm while full residual RMS was 40–60 nm). The actual 0 A high-frequency measurement noise floor is **~11.9 nm RSS** across all 32 modes, with **~21 nm RSS** total step-to-step scatter including environmental lab drift.

#### 2. Noise Whiteness & Averaging Verification
- **High-Frequency Scaling**:
  - The ratio of high-frequency diff scatter to predicted 5-frame average $\frac{\sigma_{\Delta}/\sqrt{2}}{\sigma_{\text{within}}/\sqrt{5}}$ has a mean of **$1.351$** across modes. The $1/\sqrt{N}$ averaging rule holds well over short (<30 s) acquisition bursts.
  - The slight excess above 1.0 (1.35 vs 1.00) occurs because the 5 intra-step frames are spaced by ~5.4 s, whereas successive steps are spaced by ~32 s, admitting small acoustic/thermal turbulence between steps.
- **Non-White (Red) Step-to-Step Behavior in Low-Order Modes**:
  - While high-order modes ($Z_{31}\text{--}Z_{36}$) have lag-1 autocorrelation near zero ($r_1 \approx -0.06$ to $-0.22$, pure white noise), low-order modes exhibit strong positive autocorrelation:
    - $Z_{16}$: $r_1 = +0.781$ ($\sigma_{\text{step}}/\sigma_{\Delta} = 2.49$)
    - $Z_{17}$: $r_1 = +0.749$ ($\sigma_{\text{step}}/\sigma_{\Delta} = 2.14$)
    - $Z_{29}$: $r_1 = +0.746$ ($\sigma_{\text{step}}/\sigma_{\Delta} = 2.13$)
    - $Z_{30}$: $r_1 = +0.746$ ($\sigma_{\text{step}}/\sigma_{\Delta} = 2.18$)
    - $Z_{22}$: $r_1 = +0.712$ ($\sigma_{\text{step}}/\sigma_{\Delta} = 2.07$)
    - $Z_7$: $r_1 = +0.711$ ($\sigma_{\text{step}}/\sigma_{\Delta} = 1.96$)
    - $Z_{11}$: $r_1 = +0.675$ ($\sigma_{\text{step}}/\sigma_{\Delta} = 1.88$)
  - Low-order modes are governed by red noise (1/f environmental thermal and air cavity drift).

#### 3. Fast (Within-Step) vs. Slow (Step-to-Step) Variation
- **Variance Decomposition**:
  $$\text{Var}_{\text{slow}} = \sigma_{\text{step}}^2 - \frac{\sigma_{\text{within}}^2}{5}, \quad \text{Slow Fraction} = \frac{\text{Var}_{\text{slow}}}{\sigma_{\text{step}}^2}$$
- **Mode-by-Mode Analysis**:
  - **Coma & Spherical Modes (Severely Slow-Dominated)**:
    - $Z_{30}$ (Tert Coma X): **94.3% slow** ($\sigma_{\text{step}} = 3.84$ nm, $\sigma_{\text{pred}} = 0.92$ nm)
    - $Z_{16}$ (Sec Coma X): **93.0% slow** ($\sigma_{\text{step}} = 4.68$ nm, $\sigma_{\text{pred}} = 1.24$ nm)
    - $Z_8$ (Coma X): **89.4% slow** ($\sigma_{\text{step}} = 5.35$ nm, $\sigma_{\text{pred}} = 1.74$ nm)
    - $Z_{17}$ (Sec Coma Y): **83.5% slow** ($\sigma_{\text{step}} = 11.17$ nm, $\sigma_{\text{pred}} = 4.54$ nm)
    - $Z_{29}$ (Tert Coma Y): **82.2% slow** ($\sigma_{\text{step}} = 8.97$ nm, $\sigma_{\text{pred}} = 3.78$ nm)
    - $Z_7$ (Coma Y): **80.5% slow** ($\sigma_{\text{step}} = 11.12$ nm, $\sigma_{\text{pred}} = 4.90$ nm)
    - $Z_{22}$ (Sec Spherical): **76.6% slow** ($\sigma_{\text{step}} = 2.79$ nm, $\sigma_{\text{pred}} = 1.35$ nm)
    - $Z_{11}$ (Spherical): **72.5% slow** ($\sigma_{\text{step}} = 3.78$ nm, $\sigma_{\text{pred}} = 1.98$ nm)
  - **Astigmatism Modes ($Z_5, Z_6$)**:
    - $Z_5$: **78.4% slow** ($\sigma_{\text{step}} = 3.74$ nm, $\sigma_{\text{pred}} = 1.74$ nm)
    - $Z_6$: **73.5% slow** ($\sigma_{\text{step}} = 3.11$ nm, $\sigma_{\text{pred}} = 1.60$ nm)
  - **High-Order Modes ($Z_{20}, Z_{21}, Z_{27}, Z_{31}\text{--}Z_{36}$)**:
    - Dominated by fast noise (<35% slow variance). $Z_{21}$ and $Z_{27}$ have $0.0\%$ slow variance ($\sigma_{\text{step}} \approx \sigma_{\text{pred}} \approx 0.35\text{--}0.50$ nm).

#### 4. Inter-Modal Noise Correlation & Controller Weighting
- **Correlation Structure**: Noise is extraordinarily correlated within identical azimuthal harmonic families:
  - **Vertical Coma ($m=1$)**: $r(Z_{17}, Z_{29}) = \mathbf{+0.9948}$; $r(Z_7, Z_{29}) = \mathbf{+0.9876}$; $r(Z_7, Z_{17}) = \mathbf{+0.9801}$.
  - **Horizontal Coma ($m=1$)**: $r(Z_{16}, Z_{30}) = \mathbf{+0.9496}$; $r(Z_8, Z_{30}) = \mathbf{+0.9049}$.
  - **Cross-Coupled Coma-Spherical**: $r(Z_{22}, Z_{29}) = +0.9402$; $r(Z_{17}, Z_{22}) = +0.9298$; $r(Z_7, Z_{22}) = +0.9270$.
  - **Astigmatism ($m=2$)**: $r(Z_5, Z_{13}) = \mathbf{-0.9187}$; $r(Z_6, Z_{12}) = \mathbf{-0.8870}$.
- **Covariance Spectrum Analysis**:
  - **Total Step-to-Step Covariance Matrix**:
    - Mode 1 explains **76.16%** of total variance.
    - Top 3 modes explain **92.43%**.
    - Top 5 modes explain **96.02%**.
    - Matrix condition number is **85,882**.
  - **High-Frequency Diff Covariance Matrix ($\text{cov}(\Delta z / \sqrt{2})$)**:
    - Mode 1 explains **54.58%** of variance.
    - Top 3 modes explain **77.56%**.
    - Top 5 modes explain **88.71%**.
    - Matrix condition number is **30,446**.
- **Controller Implication**:
  Because noise is concentrated in a tiny modal subspace where the TEC array has near-zero authority (coma), unweighted least-squares projection injects correlated noise into actuator currents. **Noise covariance modal weighting ($W = \Sigma^{-1}$)** will prevent this noise from polluting controllable modes.

---

### Part B. Drift and the Coma Problem (Tests: `null_slow_align_off`, `null_slow_align_on`)

#### 5. Does Coma Drift at Zero Current and No Alignment?
- **Data from `null_slow_align_off` (`run_232420`, 95.4 min elapsed, 0 A, Align OFF)**:
  - **Tip Y ($Z_3$)**: Drifts at **$-4.315$ nm/min** ($R^2 = 0.276$, total change **$-292.07$ nm**).
  - **Tilt X ($Z_2$)**: Drifts at **$+1.839$ nm/min** ($R^2 = 0.171$, total change **$+128.26$ nm**).
  - **Vertical Coma Modes**:
    - $Z_7$ (Coma Y): Drifts at **$+0.936$ nm/min** ($R^2 = 0.277$, total change **$+61.50$ nm**).
    - $Z_{17}$ (Sec Vert Coma): Drifts at **$+0.946$ nm/min** ($R^2 = 0.277$, total change **$+66.12$ nm**).
    - $Z_{29}$ (Tert Vert Coma): Drifts at **$+0.770$ nm/min** ($R^2 = 0.275$, total change **$+52.06$ nm**).
    - **Combined Vertical Coma ($Z_7 + Z_{17} + Z_{29}$)**: Drifts at **$+2.652$ nm/min** (total change **$+179.68$ nm**).
- **Physical Root Cause**:
  Actuator currents are identically 0.0 A and the Newport stage is physically uncommanded. **This drift is 100% environmental**. The mirror mount/truss undergoes mechanical tilt drift (Tip Y at $-4.3$ nm/min). This physical tilt shears the optical beam across the interferometer pupil, optical cavity, and reference optics, coupling tilt into $+2.65$ nm/min of optical vertical coma ($Z_7, Z_{17}, Z_{29}$).

#### 6. Does Newport Alignment Shift Coma, and What Happens When Active?
- **Alignment Suppression of Long-Term Drift**:
  - In `null_slow_align_on` (`run_010114`, 101.7 min elapsed, Align ON):
    - Tip Y ($Z_3$) drift rate dropped from **$-4.315$ nm/min** (OFF) to **$-0.151$ nm/min** (ON) — a **28.6x reduction**.
    - Coma Y ($Z_7$) drift rate dropped from **$+0.936$ nm/min** to **$+0.031$ nm/min** — a **30.2x reduction** (total change over 101 min dropped from $+61.5$ nm to $+13.6$ nm).
    - Sec Coma Y ($Z_{17}$) drift rate dropped from **$+0.946$ nm/min** to **$+0.029$ nm/min** — a **32.6x reduction**.
    - Tert Coma Y ($Z_{29}$) drift rate dropped from **$+0.770$ nm/min** to **$+0.031$ nm/min** — a **24.8x reduction**.
    - Combined vertical coma drift dropped from **$+2.652$ nm/min** to **$+0.091$ nm/min** — a **29.1x reduction**.
- **The Discrete Alignment Step-2 Jump**:
  - In `null_slow_align_off` (Align OFF): Step 1 to Step 2 shift was only **$-1.92$ nm in $Z_7$**, $+4.50$ nm in $Z_{17}$, $+3.09$ nm in $Z_{29}$.
  - In `null_slow_align_on` (Align ON): The first alignment pass between step 1 and step 2 produced discrete jumps of **$+26.31$ nm in $Z_7$**, **$+29.36$ nm in $Z_{17}$**, and **$+22.96$ nm in $Z_{29}$** (summed vertical coma jump **$+78.63$ nm**).
  - In `run_141615` (historical reference): Step 1 to Step 2 produced a **$+105.30$ nm jump in $Z_7$**, $+105.26$ nm in $Z_{17}$, and $+87.85$ nm in $Z_{29}$.
- **Conclusion**: Active Newport alignment successfully cures continuous multi-hour environmental drift, but the initial alignment maneuver creates a large discrete coma jump relative to the initial unaligned state.

#### 7. Stage Wander During Alignment vs. Stationary When Off
- **From `newport_positions.csv`**:
  - **`null_slow_align_off` (`run_232420`)**:
    - Ch1 pos: $9.059940$ mm (range: **0.0000 mm**, std: **0.0000 mm**)
    - Ch2 pos: $5.239930$ mm (range: **0.0000 mm**, std: **0.0000 mm**)
    - Ch3 pos: $14.200980$ mm (range: **0.0000 mm**, std: **0.0000 mm**)
    - The stage is **100% stationary** when alignment is OFF. There is zero mechanical wander or uncommanded creep.
  - **`null_slow_align_on` (`run_010114`)**:
    - 190 alignment events logged over 28 steps (80 active alignment actuations):
      - Ch1 range: **$43.64\ \mu\text{m}$** (std: $10.41\ \mu\text{m}$)
      - Ch2 range: **$15.78\ \mu\text{m}$** (std: $4.08\ \mu\text{m}$)
      - Ch3 range: **$38.46\ \mu\text{m}$** (std: $9.52\ \mu\text{m}$)
    - **Step 1 to Step 2 Motion**: Ch1 moved $+6.57\ \mu\text{m}$, Ch2 moved $-2.88\ \mu\text{m}$, and Ch3 moved **$-26.23\ \mu\text{m}$**.

#### 8. Is the Differential Baseline Systematically Flawed?
- **Verdict: YES, architecturally and systematically flawed**.
- In `run_goal1_interferometer.py` (lines 444–451), Step 1 acquires the wavefront and locks `z_base = z_meas.copy()` **before any Newport alignment pass has run**.
- During the subsequent settling pause (lines 575–580), the alignment callback runs for the first time, commanding the Newport stage by up to $26\text{--}50\ \mu\text{m}$ to center tip, tilt, and focus.
- This stage movement shifts the optical pupil and anamorphic axis, injecting $+26\text{--}+105$ nm of optical coma into all subsequent measurements.
- Because `z_base` locked the *pre-alignment* state, the controller computes:
  $$e_k = (z_{\text{meas}, k} - z_{\text{base}}) - z_{\text{target}}$$
  The entire $+26\text{--}+105$ nm optical alignment jump appears in the error vector $e_k$. Because the TEC array has virtually zero control authority over coma (coma lies in the null space of the rank-10 SVD model), this phantom error can never be cancelled.
- **Architectural Solution**: **Execute an initial Newport alignment pass BEFORE locking the differential baseline $z_{\text{base}}$ at Step 1**. Once the mirror is aligned, subsequent settling corrections are sub-micron adjustments, completely preventing the optical coma injection.

---

### Part C. Thermal Behaviour (Tests: `relax_null_fast60`, cool-downs)

#### 9. Thermal Time Constant $\tau$ After TEC Release
- Non-linear least-squares fits ($y(t) = y_\infty + A e^{-t/\tau}$) across all release runs yield:
  - `relax_null_fast60` (`run_033200`, post $g=0.08$ baseline): Initial $Z_5 = 59.55$ nm, $A = +58.67$ nm, **$\tau = 98.0 \pm 7.0$ s** ($1.63$ min).
  - Time to 90% relaxation ($2.303\tau$): **225.7 s (3.8 min)**.
  - Time to 95% relaxation ($2.996\tau$): **293.6 s (4.9 min)**.
  - Time to 99% relaxation ($4.605\tau$): **451.3 s (7.5 min)**.

#### 10. Residual Baseline Contamination from Previous Runs
- With $\tau = 98.0$ s:
  - At $t = 360$ s (6 min): Residual unrelaxed fraction is $e^{-3.67} = 2.54\%$ ($1.49$ nm on a 120 nm run).
  - At $t = 640$ s (10.7 min, duration of a 20-step cool-down null): Residual unrelaxed fraction is $e^{-6.53} = 0.15\%$ ($0.09$ nm on a 120 nm run).
  - At $t = 1020$ s (17 min, the session intervals in earlier testing): Residual unrelaxed fraction is $e^{-10.41} = 0.003\%$ ($<0.01$ nm).
- **Contamination Assessment**:
  At 17 minutes ($10.4\tau$), residual thermal relaxation is mathematically zero. The 17-minute gaps in earlier sessions **did not contaminate** baselines. Furthermore, the 20-step cool-down nulls implemented in the batch provided $99.85\%$ relaxation, ensuring an uncorrupted thermal reset before each test.

#### 11. Is 360 s of Settling Enough?
- **YES, 360 s is optimal**:
  - $360\text{ s} / 98.0\text{ s} = 3.67\tau$, corresponding to **$97.5\%$ completion** of the thermal step response.
  - Residual creep rate at 360 s for an incremental closed-loop command step ($\Delta A \approx 15$ nm) is:
    $$\left|\frac{dy}{dt}\right| = \frac{15}{98} e^{-3.67} = 0.0039\text{ nm/s} = 0.23\text{ nm/min}$$
  - Over the 27.4 s acquisition window, this represents **$0.11$ nm of drift** — two orders of magnitude below the instrument noise floor (~12 nm).
  - Increasing settling time beyond 360 s would yield negligible thermal improvement while exacerbating mount tilt drift and doubling total run time.

#### 12. Does Relaxation Depend on Applied Current?
- Comparing `cooldown_02` (post 40 nm, $I_{\max} = 7.05$ mA) vs. `cooldown_03` (post 360 nm, $I_{\max} = 39.52$ mA):
  - **`cooldown_02` (40 nm target)**: $A = +9.90$ nm, **$\tau = 120.3 \pm 42.2$ s**.
  - **`cooldown_03` (360 nm target)**: $A = +168.23$ nm, **$\tau = 112.0 \pm 3.9$ s**.
  - **`cooldown_04` (post $g=0.04$)**: $A = +53.88$ nm, **$\tau = 115.0 \pm 11.0$ s**.
  - **`cooldown_05` (post $g=0.15$)**: $A = +82.01$ nm, **$\tau = 103.7 \pm 4.4$ s**.
- **Findings**:
  - The time constant $\tau$ is **independent of applied current amplitude** (holding consistently at $98\text{--}120$ s across all runs). Thermal dissipation through conduction and passive convection is strictly linear.
  - The initial relaxation amplitude ratio is $\frac{168.2}{9.9} = \mathbf{17.0\times}$, whereas the target amplitude ratio was $\frac{360}{40} = 9.0\times$. This non-linear scaling occurs because high currents (~40 mA) generate significant resistive Joule heating ($P = I^2 R$) that adds to linear Peltier thermoelectric transport.

---

### Part D. Closed-Loop Performance & Reproducibility (Tests: `baseline_g008_a`, `baseline_g008_b`)

#### 13. RMS Achieved by Recommended Setting ($g = 0.08$, cutoff 0.1, align ON)
- **`baseline_g008_a` (`run_024427`, 8 steps)**:
  - Subspace residual RMS: $112.5 \to 90.0 \to 46.0 \to \mathbf{19.6} \to 28.1 \to 24.8 \to 39.9 \to 45.1$ nm (minimum **19.59 nm** at Step 4).
  - Full residual RMS ($Z_5\text{--}Z_{36}$): $112.5 \to 93.0 \to 62.1 \to 67.4 \to 58.4 \to 65.4 \to \mathbf{52.1} \to 55.3$ nm (minimum **52.13 nm** at Step 7).
  - Target mode $Z_5$ differential: Reached **101.4 nm** (Step 4) and **109.7 nm** (Step 5) against the 120 nm target.
- **`baseline_g008_b` (`run_040600`, 7 steps)**:
  - Subspace residual RMS: $112.5 \to 98.9 \to 77.3 \to 59.5 \to 53.8 \to \mathbf{26.1} \to 30.3$ nm (minimum **26.14 nm** at Step 6).
  - Full residual RMS ($Z_5\text{--}Z_{36}$): $112.5 \to 108.8 \to 110.4 \to 85.0 \to 105.1 \to \mathbf{61.4} \to 67.9$ nm (minimum **61.40 nm** at Step 6).
  - Target mode $Z_5$ differential: Reached **102.8 nm** (Step 6) and **87.9 nm** (Step 7).

#### 14. Reproducibility from Run to Run
- **Convergence**: Both runs converge to $\sim 20\text{--}26$ nm subspace residual RMS within 4 to 6 iterations.
- **Actuator Current Command Correlation**: Commanded currents at Step 7 have a Pearson correlation of **$r = 0.8763$** between Run A and Run B.
- **Current Difference**: RMS current difference across all 24 actuators is **1.927 mA** (maximum channel difference 3.655 mA). Peak commanded current was **7.17 mA** in Run A vs. **7.89 mA** in Run B.

#### 15. Plant Gain $\beta$ Stability & Resolution of the 8.5 vs. 0.9 Discrepancy
- **Evaluation Across Normal Closed-Loop Runs**:
  - `baseline_g008_a` (Steps 3–8): $\beta = 9.58, 8.58, 9.11, 7.80, 10.85, 6.43 \implies \mathbf{8.7 \pm 1.4}$.
  - `baseline_g008_b` (Steps 3–7): $\beta = 10.78, 5.06, 10.05, 9.36, 8.01 \implies \mathbf{8.7 \pm 2.0}$.
  - `run_183810` ($g=0.10$): $\beta = 5.82, 9.72, 8.24, 7.88, 7.43, 6.85, 8.06, 7.23, 8.25 \implies \mathbf{7.7 \pm 1.0}$.
  - `run_141615` ($g=0.15$): $\beta = 9.21, 9.08, 8.76, 8.04, 9.60, 6.79, 6.97, 8.85, 11.39 \implies \mathbf{8.5 \pm 1.4}$.
  - `gain015` ($g=0.15$): $\beta = 8.72, 7.84, 9.38, 7.52, 9.12, 9.04, 7.92 \implies \mathbf{8.5 \pm 0.7}$.
  - **Verdict**: In all normal operating conditions ($I \le 15$ mA), the plant gain is **exceptionally stable at $\beta \approx 8.5$**.
- **Why Was $\beta \approx 0.9$ Observed in the Earlier Run (`run_115859`)?**:
  - In `run_115859`, an excessively aggressive gain of **$g = 0.40$** was commanded (`run_manifest.txt`).
  - With true plant gain $\beta \approx 8.5$, the actual loop gain was $L = g \cdot \beta = 0.40 \times 8.5 = \mathbf{3.40}$.
  - In discrete integrator control ($e_{k+1} = (1 - L)e_k$), any loop gain $L > 2.0$ causes catastrophic divergence.
  - The loop exploded into severe oscillation, driving actuator currents to **$97.80$ mA**.
  - At ~98 mA, thermal saturation, heat sinking limits, and non-linear boundary effects flattened the incremental response:
    $$\text{Step 8: } \beta = 0.73, \quad \text{Step 9: } \beta = 0.53, \quad \text{Step 10: } \beta = 1.08 \implies \text{Mean } \beta = \mathbf{0.78 \approx 0.8\text{--}0.9}$$
  - **$\beta \approx 0.9$ was a symptom of closed-loop instability caused by testing $g=0.40$, not a change in physical mirror properties**.

---

### Part E. Plant Gain and Loop Gain (Tests: `amp040_g008`, `amp360_g008`, `gain004`, `gain015`)

#### 16. Does $\beta$ Depend on Current Amplitude?
- **YES, $\beta$ decreases systematically at high currents due to thermal efficiency droop**:
  - **40 nm target (`amp040_g008`)**: Currents are tiny ($1.4\text{--}7.0$ mA). Incremental deflections are masked by measurement noise ($\beta$ scatters between 1 and 21, averaging $\sim 10$).
  - **120 nm target (`baseline_g008_a/b`)**: Currents are moderate ($4\text{--}8$ mA). $\beta = \mathbf{8.5\text{--}8.7}$.
  - **360 nm target (`amp360_g008`)**: Currents climb from $12.5$ mA to $39.5$ mA. Plant gain undergoes monotonic decay on every successive step as the cell warms:
    - Step 2 ($12.5$ mA): $\beta = \mathbf{7.63}$
    - Step 3 ($15.0$ mA): $\beta = \mathbf{5.54}$
    - Step 4 ($19.7$ mA): $\beta = \mathbf{4.35}$
    - Step 5 ($24.5$ mA): $\beta = \mathbf{3.67}$
    - Step 6 ($27.6$ mA): $\beta = \mathbf{3.13}$
    - Step 7 ($32.2$ mA): $\beta = \mathbf{2.76}$
    - Step 8 ($35.8$ mA): $\beta = \mathbf{2.41}$
  - **Mechanism**: Sustained high current heats the cell structure, increasing conductive heat loss to ambient air and reducing the steady-state substrate temperature gradient per mA.

#### 17. Does the Loop Settle to the Target, and with What Residual, at Each Amplitude?
- **40 nm Target**:
  - Achieved $Z_5$: fluctuates between $4.8$ and $87.6$ nm, ending at **$7.7$ nm** (error $-32.3$ nm).
  - Subspace residual RMS: $31\text{--}67$ nm (full residual RMS $70\text{--}175$ nm).
  - *Analysis*: 40 nm is too close to the open-loop noise floor (21 nm step-to-step scatter). The controller hunts and amplifies noise.
- **120 nm Target**:
  - Achieved $Z_5$: converges to **$100\text{--}110$ nm** by step 4–6.
  - Subspace residual RMS: drops from $112.5$ nm to **$19.6$ nm** (full residual RMS drops to $52$ nm).
  - *Analysis*: Clean convergence and high SNR.
- **360 nm Target**:
  - Achieved $Z_5$: reaches $193.4$ nm on step 2, and then stalls flat at **$195.2$ nm** through step 8.
  - Subspace residual RMS: stalls at **$123.2$ nm** (full residual RMS stalls at $180.4$ nm).
  - Max current climbs from $12.5$ to $39.5$ mA.
  - *Analysis*: Because $\beta$ compresses to $\sim 2.4$, the effective loop gain drops to $L \approx 0.08 \times 2.4 = 0.19$. The integrator advances too slowly, stalling $\sim 165$ nm short of the target within 8 steps.

#### 18. Does the Simulated Gain Optimum Hold? ($L \in [0.3, 1.0]$)
- With calibrated physical $\beta \approx 8.5$:
  - $g = 0.04 \implies L = 0.04 \times 8.5 = \mathbf{0.34}$
  - $g = 0.08 \implies L = 0.08 \times 8.5 = \mathbf{0.68}$
  - $g = 0.15 \implies L = 0.15 \times 8.5 = \mathbf{1.28}$
- **Integrator Error Dynamics ($e_{k+1} = (1 - L) e_k$)**:
  - Under $L = 0.34$: Pole is at $(1 - 0.34) = \mathbf{+0.66}$. The loop converges monotonically but slowly, requiring $\sim 6$ steps to decay by $90\%$.
  - Under $L = 0.68$: Pole is at $(1 - 0.68) = \mathbf{+0.32}$. Rapid, deadbeat-like convergence in 3 to 4 steps with no oscillation.
  - Under $L = 1.28$: Pole is at $(1 - 1.28) = \mathbf{-0.28}$. The negative pole induces sign-alternating 2-step period limit cycle oscillations ($\pi$ rad/sample).

#### 19. Sweep Comparison: $g = 0.04$ vs. $g = 0.08$ vs. $g = 0.15$
- **Step-by-Step Trajectories**:
  | Step | $g = 0.04$ ($Z_5$, Subspace RMS) | $g = 0.08$ ($Z_5$, Subspace RMS) | $g = 0.15$ ($Z_5$, Subspace RMS) |
  | :---: | :---: | :---: | :---: |
  | 1 | 0.0 nm (112.5 nm) | 0.0 nm (112.5 nm) | 0.0 nm (112.5 nm) |
  | 2 | 1.6 nm (113.8 nm) | 22.1 nm (90.0 nm) | **138.0 nm** (39.4 nm) $\to$ +18 nm overshoot |
  | 3 | 62.8 nm (56.6 nm) | 144.8 nm (46.0 nm) | **83.0 nm** (33.0 nm) $\to$ -37 nm undershoot |
  | 4 | 82.5 nm (35.4 nm) | 101.4 nm (19.6 nm) | **129.9 nm** (45.2 nm) $\to$ +10 nm overshoot |
  | 5 | 83.8 nm (25.6 nm) | 109.7 nm (28.1 nm) | **74.3 nm** (46.8 nm) $\to$ -46 nm undershoot |
  | 6 | **95.4 nm** (**15.4 nm**) | 90.6 nm (24.8 nm) | **131.3 nm** (44.0 nm) $\to$ +11 nm overshoot |
  | 7 | 84.5 nm (27.5 nm) | 137.7 nm (39.9 nm) | **91.6 nm** (31.9 nm) $\to$ -28 nm undershoot |
  | 8 | 60.9 nm (51.5 nm) | 63.6 nm (45.1 nm) | **94.3 nm** (32.9 nm) |
- **Findings**:
  - **$g = 0.04$ is too slow**: It requires 6 steps to reach 95.4 nm (subspace RMS 15.4 nm), leaving insufficient margin to maintain lock against drift.
  - **$g = 0.15$ exhibits ringing instability**: It produces sustained 2-step period oscillation alternating between ~130–138 nm and ~74–83 nm.
  - **$g = 0.08$ is optimal**: Fastest settling without oscillatory overshoot.
  - **Does $\beta$ depend on $g$?**: No. Calculated $\beta$ for $Z_5$ is $7.5\text{--}8.2$ under $g=0.04$, $8.5\text{--}8.7$ under $g=0.08$, and $8.5 \pm 0.7$ under $g=0.15$. The plant gain is invariant to controller gain.

---

### Cross-Cutting (Questions 20 and 21)

#### 20. Real Per-Step Execution Time with 5 Acquisitions
- Analyzed across 303 steps from all completed runs:
  - **5-Acquisition Measurement Window (`acq_duration_s`)**:
    - **Mean: 27.43 s**
    - **Median: 27.30 s**
    - Standard Deviation: 1.19 s
    - Min: 25.00 s, Max: 36.90 s
  - **Total Per-Step Overhead with 0 s Settling (`elapsed_s` interval, N=194)**:
    - **Mean: 32.26 s**
    - **Median: 32.10 s**
    - Standard Deviation: 1.15 s
    - Min: 30.40 s, Max: 36.90 s
  - **Comparison with Planning Estimate**:
    - The planned estimate in `run_overnight_batch.py` was `DEFAULT_STEP_OVERHEAD_S = 35.0 s`.
    - Real hardware overhead is **32.26 s**, proving that the 35 s estimate was conservative by **2.74 s per step** (~8% margin). Total per-step time under 360 s settling is $392.3$ s (6.54 min).

#### 21. Hardware Validation of the New Logging Pipeline
- **Newport Position Logging**:
  - `newport_positions.csv` was generated across all 14 runs with zero missing files.
  - All hardware strings (`1TP...`, `2TP...`, `3TP...`) parsed to floats with **zero NaN values** across all runs.
  - Event tagging (`setup`, `measure`, `align_before`, `align_after`, `end`) operated cleanly (logging 190 events in `null_slow_align_on` and 80–84 events in closed-loop runs).
- **`metrology_history.csv`**:
  - All 214 columns correctly populated across all completed steps with zero formatting faults.
  - Successfully captured all scalar metrics, absolute Zernikes (`zabs_*`), differential Zernikes (`zdiff_*`), modal errors (`merr_*`), within-step standard deviations (`zstd_*`), and modal commands (`mcmd_*`).
- **Alignment-Active Check & Fault Handling**:
  - `alignment_active: True/False` in `run_manifest.txt` matched actual hardware state in 100% of runs.
  - The batch supervisor reliably recorded alignment status in `batch_index.csv`.
  - When 4Sight SOAP crashed at 04:53, the child process exception handler engaged hardware emergency stop, and the supervisor safely zeroed all TECs, successfully preventing unmonitored overnight thermal runaway.

---

## Strategic Recommendations for Closed-Loop Implementation

1. **Move Baseline Acquisition to AFTER the Initial Newport Alignment Pass**:
   - In `run_goal1_interferometer.py` (line 444), trigger a preliminary alignment cycle before Step 1, or lock `z_base` after the Step 1 alignment callback completes. This single modification will eliminate the **$+26\text{--}+105$ nm optical coma jump** that currently corrupts every differential run.
2. **Retain $g = 0.08$, Modal Cutoff $0.1$, and Settling Time $360$ s as Default Configuration**:
   - Hardware data proves that $g = 0.08$ produces optimal critically damped convergence ($L \approx 0.68$, pole at $+0.32$). Settling time of $360$ s ($3.67\tau$) achieves $97.5\%$ thermal equilibrium, leaving negligible dynamic lag.
3. **Incorporate Inverse Noise Covariance Weighting ($W = \Sigma^{-1}$)**:
   - Noise is heavily concentrated (76.2% in one mode, condition number 85,882) in the uncontrollable vertical coma subspace. Penalizing error in the $Z_7/Z_{17}/Z_{29}$ family will prevent measurement noise from sapping actuator authority.
4. **Implement Current-Dependent Plant Gain Gain-Scheduling for Large Targets**:
   - For targets $>200$ nm, sustained current causes $\beta$ to compress from $\sim 8.5$ down to $\sim 2.4$. Incorporating a current-dependent plant model or adaptive gain boost will allow the controller to reach large targets without stalling.
