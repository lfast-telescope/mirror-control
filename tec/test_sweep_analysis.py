import os
import sys
from pathlib import Path
MC_ROOT = Path(__file__).resolve().parent.parent
GIT_ROOT = MC_ROOT.parent
if str(GIT_ROOT) not in sys.path:
    sys.path.insert(0, str(GIT_ROOT))
if str(MC_ROOT) not in sys.path:
    sys.path.insert(0, str(MC_ROOT))

import numpy as np
import pytest
from tec.sweep_analysis import (
    StepMetadata,
    SweepSurfaceEvaluator,
    SweepAnomalyDetector,
    TECSymmetryEvaluator,
    TECStepResponse,
    TECSweepResult,
    RegistrationResult,
    find_global_rotation,
    load_mirror_actuator_config,
)
from interferometer.surface_processing import define_ID
from interferometer.data_loader import load_single_surface


def test_step_metadata_parsing(tmp_path):
    info_file = tmp_path / "step_info.txt"
    info_file.write_text("Step: 14, Duration: 480 seconds  TEC: 2, Command: -1.0")

    meta = StepMetadata.from_step_folder(str(tmp_path), "20260921")
    assert meta is not None
    assert meta.step == 14
    assert meta.tec_num == 2
    assert meta.cmd == -1.0
    assert meta.duration == 480
    assert meta.is_baseline is False


def test_step_metadata_fallback_without_step_info(tmp_path):
    # Test baseline step discovery from .h5 filename
    base_dir = tmp_path / "0"
    base_dir.mkdir()
    (base_dir / "baseline_0.h5").touch()
    meta_base = StepMetadata.from_step_folder(str(base_dir), "20260921")
    assert meta_base is not None
    assert meta_base.step == 0
    assert meta_base.is_baseline is True

    # Test active commanded step discovery from .h5 filename
    active_dir = tmp_path / "14"
    active_dir.mkdir()
    (active_dir / "tec2_cmd-1-0.h5").touch()
    meta_active = StepMetadata.from_step_folder(str(active_dir), "20260921")
    assert meta_active is not None
    assert meta_active.step == 14
    assert meta_active.tec_num == 2
    assert np.isclose(meta_active.cmd, -1.0)
    assert meta_active.is_baseline is False


def test_baseline_interpolation_drift_cancellation():
    evaluator = SweepSurfaceEvaluator(neighborhood_radius_pixels=5)

    steps = {
        1: StepMetadata(step=1, tec_num=1, cmd=0.0, duration=60, run_date="test", folder_path="", is_baseline=True),
        2: StepMetadata(step=2, tec_num=1, cmd=1.0, duration=480, run_date="test", folder_path="", is_baseline=False),
        3: StepMetadata(step=3, tec_num=1, cmd=0.0, duration=60, run_date="test", folder_path="", is_baseline=True),
    }

    shape = (50, 50)
    base_surf = np.zeros(shape)
    drift_step1 = base_surf + 1.0
    drift_step3 = base_surf + 3.0
    poke = np.zeros(shape)
    poke[25, 25] = 1.5
    step2_surf = base_surf + 2.0 + poke

    surfaces = {
        1: drift_step1,
        2: step2_surf,
        3: drift_step3,
    }

    resps = evaluator.evaluate_deltas(steps, surfaces)
    assert 1 in resps
    assert len(resps[1]) == 1
    resp = resps[1][0]

    assert np.allclose(resp.baseline_map, 2.0)
    assert np.allclose(resp.delta_map, poke)


def test_linearity_fitting():
    evaluator = SweepSurfaceEvaluator()
    x = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    y = 2.5 * x + 0.1
    slope, intercept, r2, res_rms = evaluator._fit_line(x, y)

    assert np.isclose(slope, 2.5)
    assert np.isclose(intercept, 0.1)
    assert np.isclose(r2, 1.0)
    assert np.isclose(res_rms, 0.0)


def test_symmetry_evaluation():
    evaluator = TECSymmetryEvaluator()

    shape = (50, 50)
    poke_pos = np.zeros(shape)
    poke_pos[25, 25] = 2.0
    poke_neg = -poke_pos

    resps = [
        TECStepResponse(
            step=1, tec_num=1, cmd=1.0, prev_baseline_step=0, next_baseline_step=2,
            surface_map=poke_pos, baseline_map=np.zeros(shape), delta_map=poke_pos,
            local_deflection=2.0, pv=2.0, rms=0.1, valid_pixel_count=2500
        ),
        TECStepResponse(
            step=2, tec_num=1, cmd=-1.0, prev_baseline_step=0, next_baseline_step=2,
            surface_map=poke_neg, baseline_map=np.zeros(shape), delta_map=poke_neg,
            local_deflection=-2.0, pv=2.0, rms=0.1, valid_pixel_count=2500
        ),
    ]

    sweep_res = {
        1: TECSweepResult(
            tec_num=1,
            commands=np.array([1.0, -1.0]),
            steps=np.array([1, 2]),
            local_deflections=np.array([2.0, -2.0]),
            pvs=np.array([2.0, 2.0]),
            rmss=np.array([0.1, 0.1]),
            responses=resps,
            gain_slope_full=2.0, intercept_full=0.0, r2_full=1.0, residual_rms_full=0.0,
            gain_slope_core=2.0, intercept_core=0.0, r2_core=1.0, residual_rms_core=0.0,
            peak_coord=(25, 25),
        )
    }

    metrics = evaluator.evaluate_symmetry(sweep_res)
    assert 1 in metrics
    m = metrics[1]
    assert np.isclose(m.mean_spatial_correlation, 1.0)
    assert np.isclose(m.mean_asymmetry_fraction, 0.0)


def test_svd_modal_comparison():
    evaluator = TECSymmetryEvaluator()

    shape = (20, 20)
    m1_pos = np.zeros(shape); m1_pos[5, 5] = 1.0
    m1_neg = -m1_pos
    m2_pos = np.zeros(shape); m2_pos[15, 15] = 1.0
    m2_neg = -m2_pos

    res1 = TECSweepResult(
        tec_num=1, commands=np.array([1.0, -1.0]), steps=np.array([1, 2]),
        local_deflections=np.array([1.0, -1.0]), pvs=np.array([1.0, 1.0]), rmss=np.array([0.1, 0.1]),
        responses=[
            TECStepResponse(1, 1, 1.0, 0, 0, m1_pos, np.zeros(shape), m1_pos, 1.0, 1.0, 0.1, 400),
            TECStepResponse(2, 1, -1.0, 0, 0, m1_neg, np.zeros(shape), m1_neg, -1.0, 1.0, 0.1, 400),
        ],
        gain_slope_full=1.0, intercept_full=0.0, r2_full=1.0, residual_rms_full=0.0,
        gain_slope_core=1.0, intercept_core=0.0, r2_core=1.0, residual_rms_core=0.0,
        peak_coord=(5, 5),
    )

    res2 = TECSweepResult(
        tec_num=2, commands=np.array([1.0, -1.0]), steps=np.array([3, 4]),
        local_deflections=np.array([1.0, -1.0]), pvs=np.array([1.0, 1.0]), rmss=np.array([0.1, 0.1]),
        responses=[
            TECStepResponse(3, 2, 1.0, 0, 0, m2_pos, np.zeros(shape), m2_pos, 1.0, 1.0, 0.1, 400),
            TECStepResponse(4, 2, -1.0, 0, 0, m2_neg, np.zeros(shape), m2_neg, -1.0, 1.0, 0.1, 400),
        ],
        gain_slope_full=1.0, intercept_full=0.0, r2_full=1.0, residual_rms_full=0.0,
        gain_slope_core=1.0, intercept_core=0.0, r2_core=1.0, residual_rms_core=0.0,
        peak_coord=(15, 15),
    )

    svd_res = evaluator.evaluate_svd_modal_comparison({1: res1, 2: res2}, nominal_current=1.0)
    assert len(svd_res.singular_values_sym) == 2
    assert np.isclose(svd_res.projected_degradation_pct, 0.0)


# ==============================================================================
# New Feature Tests: Config Loader, Rotation Solver, Centroid Sampling, Criterion 4
# ==============================================================================

def test_actuator_config_loading(tmp_path):
    # 1. Test M10 loading from config_dir (hermetic with tmp_path)
    import shutil
    mock_config = tmp_path / "M1_N10_Config.csv"
    shutil.copy(MC_ROOT / "tec" / "tables" / "M1_N10_Config.csv", mock_config)

    m10_config = load_mirror_actuator_config("10", config_dir=str(tmp_path))
    assert len(m10_config) == 24
    for k in range(1, 25):
        assert k in m10_config
        assert "theta" in m10_config[k]
        assert "rho" in m10_config[k]
        assert "x" in m10_config[k]
        assert "y" in m10_config[k]
        assert np.isfinite(m10_config[k]["theta"])

    # 2. Test M9 loading (uses primary_mirror/TEC_centroids.csv)
    m9_config = load_mirror_actuator_config("9")
    assert len(m9_config) == 24
    assert 1 in m9_config
    assert np.isclose(m9_config[1]["rho"], 0.43871, atol=1e-3)

    # 3. Test halt on non-configured mirrors (both 10 and 99 must halt if config missing in config_dir)
    with pytest.raises(FileNotFoundError) as exc_info_10:
        load_mirror_actuator_config("10", config_dir="C:/nonexistent_dir_12345")
    assert "Execution halted" in str(exc_info_10.value)

    with pytest.raises(FileNotFoundError) as exc_info_99:
        load_mirror_actuator_config("99", config_dir="C:/nonexistent_dir_12345")
    assert "Execution halted" in str(exc_info_99.value)

    # 4. Test explicit in-repo fallback
    m10_fallback = load_mirror_actuator_config("10", config_dir="C:/nonexistent_dir_12345", allow_in_repo_fallback=True)
    assert len(m10_fallback) == 24


def test_find_global_rotation_synthetic():
    config = load_mirror_actuator_config("10", config_dir=str(MC_ROOT / "tec" / "tables"), allow_in_repo_fallback=True)
    shape = (500, 500)
    y0, x0 = 249.5, 249.5
    rho_grid = 230.0

    # Test true rotation by +45 degrees (0.7854 rad), Parity P = +1
    theta_rot = np.radians(45.0)
    p_true = 1

    responses_by_tec = {}
    for t in [1, 2, 3, 4, 5, 6]:
        nom_th = config[t]["theta"]
        ang = p_true * nom_th + theta_rot
        iy = int(round(y0 + rho_grid * np.sin(ang)))
        ix = int(round(x0 + rho_grid * np.cos(ang)))

        # Create poke
        d = np.zeros(shape)
        yy, xx = np.ogrid[:500, :500]
        dist_sq = (yy - iy)**2 + (xx - ix)**2
        d[dist_sq <= 15**2] = 2.0

        resp = TECStepResponse(
            step=t, tec_num=t, cmd=1.0, prev_baseline_step=0, next_baseline_step=0,
            surface_map=d, baseline_map=np.zeros(shape), delta_map=d,
            local_deflection=2.0, pv=2.0, rms=0.1, valid_pixel_count=1000
        )
        responses_by_tec[t] = [resp]

    reg = find_global_rotation(responses_by_tec, config, grid_shape=shape)
    assert reg.parity == 1
    # Check angle within 1.0 degree
    assert abs((reg.clocking_angle_deg - 45.0 + 180) % 360 - 180) < 1.0
    assert abs(reg.radial_scale_pixels - 230.0) < 5.0


def test_find_global_rotation_synthetic_negative_parity():
    config = load_mirror_actuator_config("10", config_dir=str(MC_ROOT / "tec" / "tables"), allow_in_repo_fallback=True)
    shape = (500, 500)
    y0, x0 = 249.5, 249.5
    rho_grid = 230.0

    # Test true rotation by -30 degrees (-0.5236 rad), Parity P = -1
    theta_rot = np.radians(-30.0)
    p_true = -1

    responses_by_tec = {}
    for t in [1, 2, 3, 4, 5, 6]:
        nom_th = config[t]["theta"]
        ang = p_true * nom_th + theta_rot
        iy = int(round(y0 + rho_grid * np.sin(ang)))
        ix = int(round(x0 + rho_grid * np.cos(ang)))

        d = np.zeros(shape)
        yy, xx = np.ogrid[:500, :500]
        dist_sq = (yy - iy)**2 + (xx - ix)**2
        d[dist_sq <= 15**2] = 2.0

        resp = TECStepResponse(
            step=t, tec_num=t, cmd=1.0, prev_baseline_step=0, next_baseline_step=0,
            surface_map=d, baseline_map=np.zeros(shape), delta_map=d,
            local_deflection=2.0, pv=2.0, rms=0.1, valid_pixel_count=1000
        )
        responses_by_tec[t] = [resp]

    reg = find_global_rotation(responses_by_tec, config, grid_shape=shape)
    assert reg.parity == -1
    # Check angle within 1.0 degree
    assert abs((reg.clocking_angle_deg - (-30.0) + 180) % 360 - 180) < 1.0
    assert abs(reg.radial_scale_pixels - 230.0) < 5.0


def test_centroid_anchored_sampling_rejects_edge_artifacts():
    evaluator = SweepSurfaceEvaluator(neighborhood_radius_pixels=10)
    shape = (500, 500)

    # Actuator 1 registered at center (250, 350)
    reg_coords = {1: (250.0, 350.0)}
    reg = RegistrationResult(
        clocking_angle_rad=0.0,
        clocking_angle_deg=0.0,
        parity=1,
        radial_scale_pixels=230.0,
        circular_variance=0.01,
        inlier_tecs=[1],
        actuator_centers={1: (250.0, 350.0)},
        registered_coords=reg_coords,
    )

    # True deflection at (250, 350) is 1.5 um
    # Corrupting boundary edge artifact at (10, 10) with 10.0 um
    d_map = np.zeros(shape)
    yy, xx = np.ogrid[:500, :500]
    # Local actuator response
    d_map[(yy - 250)**2 + (xx - 350)**2 <= 10**2] = 1.5
    # Severe edge artifact
    d_map[(yy - 10)**2 + (xx - 10)**2 <= 5**2] = 10.0

    resp = TECStepResponse(
        step=1, tec_num=1, cmd=1.0, prev_baseline_step=0, next_baseline_step=0,
        surface_map=d_map, baseline_map=np.zeros(shape), delta_map=d_map,
        local_deflection=0.0, pv=10.0, rms=0.5, valid_pixel_count=200000
    )

    # With centroid-anchored sampling around registered coordinates:
    res = evaluator.analyze_tec_sweeps({1: [resp]}, registration=reg)
    assert 1 in res
    # Should accurately sample 1.5 um and NOT 10.0 um
    assert np.isclose(res[1].local_deflections[0], 1.5, atol=0.05)


def test_anomaly_criterion_4_spatial_displacement():
    detector = SweepAnomalyDetector(
        spatial_displacement_threshold_mm=30.0,
        local_search_radius_mm=50.0,
        min_eval_cmd=0.40,
        mm_per_pixel=1.0,  # 1 mm per pixel for simple arithmetic
    )

    shape = (500, 500)
    reg_coords = {1: (250.0, 250.0)}
    reg = RegistrationResult(
        clocking_angle_rad=0.0, clocking_angle_deg=0.0, parity=1,
        radial_scale_pixels=230.0, circular_variance=0.0, inlier_tecs=[1],
        actuator_centers={1: (250.0, 250.0)}, registered_coords=reg_coords,
    )

    # Case 1: Normal step (peak at anchor 250, 250) -> No anomaly
    d_normal = np.zeros(shape)
    d_normal[250, 250] = 2.0
    r_normal = TECStepResponse(
        step=1, tec_num=1, cmd=1.0, prev_baseline_step=0, next_baseline_step=0,
        surface_map=d_normal, baseline_map=np.zeros(shape), delta_map=d_normal,
        local_deflection=2.0, pv=2.0, rms=0.1, valid_pixel_count=2000
    )

    # Case 2: Displaced peak (peak at 250, 290 -> displacement = 40 mm > 30 mm threshold)
    d_displaced = np.zeros(shape)
    d_displaced[250, 290] = 2.0
    r_displaced = TECStepResponse(
        step=2, tec_num=1, cmd=1.0, prev_baseline_step=0, next_baseline_step=0,
        surface_map=d_displaced, baseline_map=np.zeros(shape), delta_map=d_displaced,
        local_deflection=0.0, pv=2.0, rms=0.1, valid_pixel_count=2000
    )

    # Case 3: Low current step (cmd = 0.2A < 0.40A) -> Gated out even if peak is displaced
    r_gated = TECStepResponse(
        step=3, tec_num=1, cmd=0.2, prev_baseline_step=0, next_baseline_step=0,
        surface_map=d_displaced, baseline_map=np.zeros(shape), delta_map=d_displaced,
        local_deflection=0.0, pv=2.0, rms=0.1, valid_pixel_count=2000
    )

    # Case 4: Global dominance (local peak = 1.0, global peak at 100, 100 = 3.0 > 2x)
    d_dominated = np.zeros(shape)
    d_dominated[250, 250] = 1.0
    d_dominated[100, 100] = 3.0
    r_dominated = TECStepResponse(
        step=4, tec_num=1, cmd=1.0, prev_baseline_step=0, next_baseline_step=0,
        surface_map=d_dominated, baseline_map=np.zeros(shape), delta_map=d_dominated,
        local_deflection=1.0, pv=3.0, rms=0.1, valid_pixel_count=2000
    )

    # Case 5: Dead / inoperative actuator (zero deflection under 1.0 A command)
    d_dead = np.zeros(shape)
    r_dead = TECStepResponse(
        step=5, tec_num=1, cmd=1.0, prev_baseline_step=0, next_baseline_step=0,
        surface_map=d_dead, baseline_map=np.zeros(shape), delta_map=d_dead,
        local_deflection=0.0, pv=0.0, rms=0.0, valid_pixel_count=2000
    )

    sweep_res = {
        1: TECSweepResult(
            tec_num=1, commands=np.array([1.0, 1.0, 0.2, 1.0, 1.0]), steps=np.array([1, 2, 3, 4, 5]),
            local_deflections=np.array([2.0, 0.0, 0.0, 1.0, 0.0]), pvs=np.array([2.0, 2.0, 2.0, 3.0, 0.0]),
            rmss=np.array([0.1, 0.1, 0.1, 0.1, 0.0]),
            responses=[r_normal, r_displaced, r_gated, r_dominated, r_dead],
            gain_slope_full=1.0, intercept_full=0.0, r2_full=0.9, residual_rms_full=0.1,
            gain_slope_core=1.0, intercept_core=0.0, r2_core=0.9, residual_rms_core=0.1,
            peak_coord=(250, 250),
        )
    }

    steps = {
        1: StepMetadata(1, 1, 1.0, 60, "t", ""),
        2: StepMetadata(2, 1, 1.0, 60, "t", ""),
        3: StepMetadata(3, 1, 0.2, 60, "t", ""),
        4: StepMetadata(4, 1, 1.0, 60, "t", ""),
        5: StepMetadata(5, 1, 1.0, 60, "t", ""),
    }

    anomalies = detector.detect_anomalies(sweep_res, steps, {}, registration=reg)
    cat_steps = {a.step: a.category for a in anomalies}

    # Step 1 should pass Criterion 4
    assert cat_steps.get(1) != "SPATIAL_DISPLACEMENT"
    # Step 2 must be flagged for displacement
    assert cat_steps.get(2) == "SPATIAL_DISPLACEMENT"
    # Step 3 must be gated out
    assert cat_steps.get(3) != "SPATIAL_DISPLACEMENT"
    # Step 4 must be flagged for global dominance
    assert cat_steps.get(4) == "SPATIAL_DISPLACEMENT"
    # Step 5 must be flagged for inoperative actuator (no local deflection)
    assert cat_steps.get(5) == "SPATIAL_DISPLACEMENT"


def test_define_id_fixed_cad_masking():
    # Test CAD geometric masking: pix_ID_radius = int(round(clear_inner / (2.0 * clear_outer) * 500))
    # For clear_inner = 0.0762, clear_outer = 0.35814:
    # 0.0762 / (2 * 0.35814) * 500 = 53.19 -> 53 pixels
    data = np.ones((500, 500))
    circle_coord = [250, 250, 250]
    masked = define_ID(data, circle_coord, clear_inner=0.0762, clear_outer=0.35814)

    # Center must be NaN
    assert np.isnan(masked[250, 250])
    # Distance 40 px (< 53 px) must be NaN
    assert np.isnan(masked[250, 250 + 40])
    # Distance 60 px (> 53 px) must be 1.0
    assert masked[250, 250 + 60] == 1.0
