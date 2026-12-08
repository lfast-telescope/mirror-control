"""
mirror_control.sensors.interferometer_sensor

Concrete adapter wrapping the 4Sight WebServices interferometer for the M10 primary mirror.
Acquires real-time interferogram height maps, performs dynamic pupil identification at the start
of each control run (locking those values for the remainder of the sweep), applies optical anamorphism
correction by default, and decomposes cropped wavefronts into a 36-element Noll Zernike vector
(with Z1..Z4 zeroed).
"""

import datetime
import json
import os
import time
from pathlib import Path
from typing import Optional, Tuple, Union
import h5py
import numpy as np

from ..interfaces.sensor import BaseWavefrontSensor, WavefrontMeasurement
from ..interferometer.config import get_mirror_params
from ..interferometer.interferometer_utils import (
    take_interferometer_measurements,
    calibrate_and_apply_pupil,
)
from ..interferometer.surface_processing import measure_h5_circle, format_data_from_avg_circle
from ..interferometer.pupil_detector import (
    detect_pupil_geometry,
    save_pupil_geometry,
    load_pupil_geometry,
    save_pupil_identification_plot,
    generate_synthetic_modulation,
    extract_modulation,
    restore_4sight_baseline,
    generate_4sight_mask_file,
    upload_4sight_mask,
)
from ..shared.General_zernike_matrix import General_zernike_matrix
from ..shared.zernike_utils import (
    get_M_and_C,
    ansi_to_noll_coefficients,
    synthesize_zernike_surface,
)
from ..shared.manifest_utils import (
    save_run_manifest,
    load_run_manifest,
    save_zernike_error_table,
)
from ..interferometer.plotting_utils import save_surface_plot, _remove_piston_tilt_focus


class InterferometerSensor(BaseWavefrontSensor):
    """
    4D Technology 4Sight interferometer sensor adapter.
    Identifies pupil geometry dynamically at the start of each run without
    assuming consistency with previous runs.
    """

    def __init__(
        self,
        mirror_num: str = "10",
        session_dir: Optional[str] = None,
        num_avg: int = 10,
        grid_shape: int = 500,
        correct_anamorphism: bool = True,
        dry_run: bool = False,
        num_acquisitions: int = 5,
    ):
        self.mirror_num = str(mirror_num)
        self.config = get_mirror_params(self.mirror_num)
        self.OD = float(self.config["OD"])
        self.ID = float(self.config["ID"])
        self.num_avg = int(num_avg)
        # Each measurement = num_acquisitions separate onboard averages of num_avg frames, averaged together
        self.num_acquisitions = max(1, int(num_acquisitions))
        self.grid_shape = int(grid_shape)
        self.correct_anamorphism = correct_anamorphism
        self.dry_run = dry_run

        if session_dir is None:
            base_path = self.config.get("base_path", "C:/Users/lfast-admin/Documents/mirrors/M10/")
            date_str = datetime.datetime.now().strftime("%Y%m%d")
            time_str = datetime.datetime.now().strftime("%H%M%S")
            self.session_dir = (Path(base_path) / date_str / f"run_{time_str}").as_posix()
        else:
            self.session_dir = Path(session_dir).as_posix()

        os.makedirs(self.session_dir, exist_ok=True)

        # Precompute Zernike fitting basis (44 terms on 500x500 grid)
        self.clear_aperture_outer = self.OD / 2.0
        self.clear_aperture_inner = self.ID / 2.0
        self.Z = General_zernike_matrix(
            44,
            int(self.clear_aperture_outer * 1e6),
            int(self.clear_aperture_inner * 1e6),
            grid_shape=self.grid_shape,
        )

        # Locked pupil geometry (must be calibrated fresh for this run)
        self.pupil_calibrated = False
        self.pupil_geometry: Optional[dict] = None
        self.acquisition_count = 0

        # Modal target representation for side-by-side visualization
        self.z_target: Optional[np.ndarray] = None
        self.target_surface: Optional[np.ndarray] = None
        self.differential_mode: bool = False
        self.base_surface: Optional[np.ndarray] = None

    def set_differential_mode(
        self,
        enabled: bool = True,
        base_surface: Optional[np.ndarray] = None,
    ) -> None:
        """
        Enable or disable differential surface visualization mode.
        When enabled, side-by-side surface plots display the induced wavefront deformation
        (surf - base_surface) on the left against the modal target on the right.
        """
        self.differential_mode = bool(enabled)
        if base_surface is not None:
            self.base_surface = np.asarray(base_surface, dtype=np.float64).copy()

    def set_target(
        self,
        z_target: np.ndarray,
        target_surface: Optional[np.ndarray] = None,
    ) -> None:
        """
        Set active modal target (36-element Noll vector in metres OPD) and synthesize
        its 2D surface height map (in micrometres) for 2-column side-by-side plots.
        """
        self.z_target = np.asarray(z_target, dtype=np.float64).copy()
        if target_surface is not None:
            self.target_surface = target_surface.copy()
        elif hasattr(self, "Z") and self.Z is not None:
            # Convert metres to micrometres for plotting
            self.target_surface = synthesize_zernike_surface(self.Z[1], self.z_target * 1e6)

    def save_manifest(
        self,
        sweep_params: dict,
        z_target: Optional[np.ndarray] = None,
    ) -> str:
        """
        Save run_manifest.txt containing sweep parameters and modular z_target
        into the active session_dir.
        """
        target = z_target if z_target is not None else self.z_target
        if target is None:
            target = np.zeros(36, dtype=np.float64)
        return save_run_manifest(
            manifest_dir=self.session_dir,
            sweep_params=sweep_params,
            z_target=target,
            mirror_num=self.mirror_num,
        )

    def identify_pupil(
        self,
        force_recalibrate: bool = False,
        measurement_folder: Optional[str] = None,
    ) -> dict:
        """
        Dynamically detect and calibrate pupil geometry and optical anamorphism
        at the start of a control run, then lock those values for all subsequent
        steps of the run/sweep. Does NOT rely on historical pupil measurements.

        Saves a 3-panel PNG to the active measurement_folder showing:
          1. The current 'mod' array
          2. The drawn pupil geometry
          3. The anamorphism-corrected pupil
        """
        if measurement_folder is not None:
            self.session_dir = Path(measurement_folder).as_posix()
            os.makedirs(self.session_dir, exist_ok=True)

        if self.pupil_calibrated and not force_recalibrate and self.pupil_geometry is not None:
            # Ensure pupil identification PNG exists in session_dir
            png_check = os.path.join(self.session_dir, "pupil_identification.png")
            if not os.path.exists(png_check):
                try:
                    synth_mod = generate_synthetic_modulation(self.pupil_geometry, shape=(self.grid_shape, self.grid_shape))
                    save_pupil_identification_plot(
                        mod=synth_mod,
                        pupil_geom=self.pupil_geometry,
                        output_dir=self.session_dir,
                        clear_outer=self.clear_aperture_outer,
                        clear_inner=self.clear_aperture_inner,
                        mirror_num=self.mirror_num,
                    )
                except Exception as e:
                    print(f"[InterferometerSensor Warning] Could not save pupil identification plot: {e}")
            return self.pupil_geometry

        print(f"[InterferometerSensor] Starting dynamic pupil identification for mirror M{self.mirror_num}...")

        if self.dry_run:
            self.pupil_geometry = {
                "cx": 250.0,
                "cy": 250.0,
                "R0": 240.4,
                "a": 240.4,
                "b": 240.4,
                "phi": 0.0,
                "phi_deg": 0.0,
                "axis_ratio": 1.0,
                "pv_anamorphism": 0.0,
                "correct_anamorphism": self.correct_anamorphism,
                "radial_trim_fraction": 0.98,
            }
            self.pupil_calibrated = True
            geom_path = os.path.join(self.session_dir, "pupil_geometry.json")
            save_pupil_geometry(self.pupil_geometry, geom_path)

            try:
                synth_mod = generate_synthetic_modulation(self.pupil_geometry, shape=(self.grid_shape, self.grid_shape))
                save_pupil_identification_plot(
                    mod=synth_mod,
                    pupil_geom=self.pupil_geometry,
                    output_dir=self.session_dir,
                    clear_outer=self.clear_aperture_outer,
                    clear_inner=self.clear_aperture_inner,
                    mirror_num=self.mirror_num,
                )
            except Exception as e:
                print(f"[InterferometerSensor Warning] Could not save dry-run pupil identification plot: {e}")

            print("[InterferometerSensor DRY-RUN] Nominal pupil geometry initialized.")
            return self.pupil_geometry

        try:
            # 1. Execute live pupil detection and 4Sight mask upload via calibrate_and_apply_pupil
            geom = calibrate_and_apply_pupil(
                measurement_folder=self.session_dir,
                config=self.config,
                clear_outer=self.clear_aperture_outer,
                clear_inner=self.clear_aperture_inner,
                mirror_num=self.mirror_num,
            )
            if geom is None:
                raise RuntimeError("calibrate_and_apply_pupil returned None (live pupil calibration failed)")
            geom["correct_anamorphism"] = self.correct_anamorphism
            self.pupil_geometry = geom
            self.pupil_calibrated = True

            # Ensure plot is saved to self.session_dir
            png_check = os.path.join(self.session_dir, "pupil_identification.png")
            if not os.path.exists(png_check):
                try:
                    synth_mod = generate_synthetic_modulation(self.pupil_geometry, shape=(self.grid_shape, self.grid_shape))
                    save_pupil_identification_plot(
                        mod=synth_mod,
                        pupil_geom=self.pupil_geometry,
                        output_dir=self.session_dir,
                        clear_outer=self.clear_aperture_outer,
                        clear_inner=self.clear_aperture_inner,
                        mirror_num=self.mirror_num,
                    )
                except Exception as e:
                    print(f"[InterferometerSensor Warning] Could not save pupil identification plot: {e}")

            print(
                f"[InterferometerSensor] Dynamic pupil identification complete:\n"
                f"  Center: ({geom['cx']:.1f}, {geom['cy']:.1f}) px | a: {geom['a']:.1f} px | b: {geom['b']:.1f} px\n"
                f"  Axis Ratio: {geom.get('axis_ratio', 1.0):.4f} | Angle: {geom.get('phi_deg', 0.0):.1f}° | PV Anamorphism: {geom.get('pv_anamorphism', 0.0):.2f} px\n"
                f"  -> Pupil values locked for the remainder of this control run."
            )
            return self.pupil_geometry

        except Exception as e:
            print(f"[InterferometerSensor Warning] calibrate_and_apply_pupil failed: {e}")
            print("[InterferometerSensor] Attempting fallback single-frame pupil detection...")

            # Fallback: take a single unmasked frame directly to detect pupil
            step_dir = (Path(self.session_dir) / "_pupil_identification").as_posix()
            os.makedirs(step_dir, exist_ok=True)
            take_interferometer_measurements(
                path=step_dir + "/",
                num_avg=5,
                onboard_averaging=True,
                savefile="pupil_init",
            )
            h5_files = [os.path.join(step_dir, f) for f in os.listdir(step_dir) if f.endswith(".h5")]
            if h5_files:
                res = measure_h5_circle(h5_files[0], config=self.config)
                data, circle_coord = res[0], res[1]
                self.pupil_geometry = {
                    "cx": float(circle_coord[0]),
                    "cy": float(circle_coord[1]),
                    "R0": float(circle_coord[2]),
                    "a": float(circle_coord[2]),
                    "b": float(circle_coord[2]),
                    "phi": 0.0,
                    "phi_deg": 0.0,
                    "axis_ratio": 1.0,
                    "pv_anamorphism": 0.0,
                    "correct_anamorphism": self.correct_anamorphism,
                    "radial_trim_fraction": 0.98,
                }
                self.pupil_calibrated = True
                geom_path = os.path.join(self.session_dir, "pupil_geometry.json")
                save_pupil_geometry(self.pupil_geometry, geom_path)

                # Generate and upload 4Sight analysis mask for fallback geometry
                try:
                    mask_dir = r"C:\4d\Data" if os.path.exists(r"C:\4d") else DEFAULT_TMP_DIR
                    os.makedirs(mask_dir, exist_ok=True)
                    mask_path = os.path.join(mask_dir, "auto_analysis.mask")
                    generate_4sight_mask_file(
                        self.pupil_geometry,
                        mask_path,
                        clear_outer=self.clear_aperture_outer,
                        clear_inner=self.clear_aperture_inner,
                        radial_trim_fraction=0.98,
                    )
                    upload_4sight_mask(mask_path, trim_pixels=6)
                except Exception as mask_err:
                    print(f"[InterferometerSensor Warning] Could not upload fallback mask: {mask_err}")

                try:
                    mod = extract_modulation(h5_path=h5_files[0], use_4sight_native=True)
                except Exception:
                    mod = generate_synthetic_modulation(self.pupil_geometry, shape=(self.grid_shape, self.grid_shape))

                try:
                    save_pupil_identification_plot(
                        mod=mod,
                        pupil_geom=self.pupil_geometry,
                        output_dir=self.session_dir,
                        clear_outer=self.clear_aperture_outer,
                        clear_inner=self.clear_aperture_inner,
                        mirror_num=self.mirror_num,
                    )
                except Exception as plot_err:
                    print(f"[InterferometerSensor Warning] Could not save fallback pupil plot: {plot_err}")

                print(f"[InterferometerSensor] Fallback pupil calibrated: center=({circle_coord[0]:.1f}, {circle_coord[1]:.1f}), R={circle_coord[2]:.1f} px")
                return self.pupil_geometry
            else:
                restore_4sight_baseline()
                raise RuntimeError(f"Could not perform pupil identification in {self.session_dir}")

    def acquire_wavefront(self) -> WavefrontMeasurement:
        """
        Trigger 4Sight acquisition, process 2D OPD map using the run's locked pupil,
        and extract 36-element Zernikes (in metres OPD with Z1..Z4 zeroed).
        """
        self.acquisition_count += 1
        step_dir = (Path(self.session_dir) / f"step_{self.acquisition_count}").as_posix()
        os.makedirs(step_dir, exist_ok=True)
        file_prefix = f"meas_{self.acquisition_count}_"

        # Ensure pupil is identified prior to processing measurements
        if not self.pupil_calibrated or self.pupil_geometry is None:
            self.identify_pupil(force_recalibrate=False)

        if self.dry_run:
            z_synth = np.zeros(36, dtype=np.float64)
            return WavefrontMeasurement(
                zernikes=z_synth,
                timestamp=time.time(),
                sensor_name=self.get_sensor_name(),
                quality_metric=1.0,
            )

        # Trigger physical 4Sight WebService acquisitions: each saved .h5 is itself an onboard average of num_avg frames
        t_acq_start = time.time()
        for acq_idx in range(1, self.num_acquisitions + 1):
            take_interferometer_measurements(
                path=step_dir + "/",
                num_avg=self.num_avg,
                onboard_averaging=True,
                savefile=f"{file_prefix}{acq_idx}",
            )
        t_acq_end = time.time()

        # Find this step's saved .h5 measurement files
        h5_files = sorted(
            os.path.join(step_dir, f) for f in os.listdir(step_dir)
            if f.endswith(".h5") and f.startswith(file_prefix)
        )
        if not h5_files:
            raise FileNotFoundError(f"No .h5 measurement saved by 4Sight in {step_dir}")
        if len(h5_files) != self.num_acquisitions:
            print(f"[InterferometerSensor Warning] Expected {self.num_acquisitions} .h5 files in {step_dir}, found {len(h5_files)}")

        # Process each acquisition using the locked pupil geometry
        wf_maps = []
        used_files = []
        for file in h5_files:
            try:
                res = measure_h5_circle(file, pupil_geom=self.pupil_geometry)
                data = res[0]
                # Crop and format into standard 500x500 array with anamorphism correction
                formatted = format_data_from_avg_circle(
                    data,
                    self.pupil_geometry,
                    self.clear_aperture_outer,
                    self.clear_aperture_inner,
                    self.Z,
                    normal_tip_tilt_power=False,
                    correct_anamorphism=self.correct_anamorphism,
                )[1]
                wf_maps.append(formatted)
                used_files.append(os.path.basename(file))
            except Exception as e:
                print(f"[InterferometerSensor Warning] Could not process {file}: {e}")

        if not wf_maps:
            raise RuntimeError(f"Failed to process any .h5 measurements in {step_dir}")

        # Average the acquisitions into a single surface map (flipped vertically to match orientation convention)
        avg_surface = np.flip(np.nanmean(wf_maps, axis=0), axis=0)

        # Decompose surface into Zernikes: surface is in micrometres; convert to metres OPD
        z_raw = self._surface_to_zernikes(avg_surface)  # Noll Z1..Z36 incl. piston/tip/tilt/defocus, metres

        # Per-acquisition Zernikes give the within-step measurement scatter
        z_per_acq = np.array([self._surface_to_zernikes(np.flip(wf, axis=0)) for wf in wf_maps])
        z_std = z_per_acq.std(axis=0, ddof=1) if len(wf_maps) > 1 else np.zeros(36)

        # Form 36-element Zernike array in metres OPD
        z_36 = z_raw.copy()

        # Enforce zeroed placeholders for Z1..Z4 (piston, tilt X, tip Y, defocus)
        z_36[0:4] = 0.0

        surf_flat = _remove_piston_tilt_focus(avg_surface) * 1000.0  # nm
        valid = surf_flat[~np.isnan(surf_flat)]
        metadata = {
            "n_acquisitions": len(wf_maps),
            "num_avg_per_acquisition": self.num_avg,
            "acquisition_start": t_acq_start,
            "acquisition_end": t_acq_end,
            "h5_files": used_files,
            "zernikes_raw": z_raw,
            "zernikes_std": z_std,
            "surface_rms_nm": float(np.sqrt(np.mean(valid ** 2))) if valid.size else float("nan"),
            "surface_pv_nm": float(valid.max() - valid.min()) if valid.size else float("nan"),
            "valid_pixels": int(valid.size),
        }

        # Automatically save averaged_surface.npy, and zernike_errors table
        try:
            np.save(os.path.join(step_dir, "averaged_surface.npy"), avg_surface)
            step_name = os.path.basename(step_dir).replace("_", " ").title()

            # Determine plot surface & context based on tracking mode
            if self.differential_mode and self.base_surface is not None and self.acquisition_count > 1:
                plot_surf = avg_surface - self.base_surface
                step_context = f"{step_name} (Differential Deflection)"
                desired_eval = self.target_surface
            elif self.differential_mode and self.acquisition_count == 1:
                plot_surf = avg_surface
                step_context = f"{step_name} (Unpowered Baseline)"
                desired_eval = None
            else:
                plot_surf = avg_surface
                step_context = step_name
                desired_eval = self.target_surface

            save_surface_plot(
                plot_surf,
                step_dir,
                filename="averaged_surface.png",
                mirror_name=f"M{self.mirror_num}",
                context=step_context,
                desired_surface=desired_eval,
            )

            # Save Zernike modal error table alongside averaged_surface.png
            if self.z_target is not None:
                base_z = None
                if self.differential_mode:
                    if hasattr(self, "base_surface_zernikes"):
                        base_z = self.base_surface_zernikes
                    elif self.acquisition_count == 1:
                        self.base_surface_zernikes = z_36.copy()
                        base_z = self.base_surface_zernikes

                save_zernike_error_table(
                    step_dir=step_dir,
                    z_measured=z_36,
                    z_target=self.z_target,
                    z_base=base_z,
                    step_num=self.acquisition_count,
                    context=step_context,
                )
        except Exception as e:
            print(f"[InterferometerSensor Warning] Could not save surface plot / Zernike table in {step_dir}: {e}")

        return WavefrontMeasurement(
            zernikes=z_36,
            timestamp=time.time(),
            sensor_name=self.get_sensor_name(),
            opd_map=avg_surface,
            quality_metric=1.0,
            metadata=metadata,
        )

    def _surface_to_zernikes(self, surface: np.ndarray) -> np.ndarray:
        """Fit a surface map (micrometres) and return the 36 Noll coefficients in metres OPD (Z1..Z4 not zeroed)."""
        _, C = get_M_and_C(surface, self.Z)
        c_ansi = C[2] if isinstance(C, tuple) else C
        # Convert ANSI coefficients (from General_zernike_matrix) to true Noll (1976) basis
        return ansi_to_noll_coefficients(c_ansi, max_modes=36) * 1e-6

    def compute_all_surface_plots(
        self,
        session_dir: Optional[str] = None,
        desired_surface: Optional[np.ndarray] = None,
        z_target: Optional[np.ndarray] = None,
        force_recompute: bool = False,
    ) -> list:
        """
        Compute and save averaged_surface.png for all saved
        steps/trials in the session directory as a 2-column, 1-row subplot (Current Measurement vs Desired Surface).
        """
        target_dir = session_dir or self.session_dir
        if not target_dir or not os.path.exists(target_dir):
            return []

        # Ensure pupil geometry is loaded if not already initialized
        if self.pupil_geometry is None:
            geom_file = os.path.join(target_dir, "pupil_geometry.json")
            if os.path.exists(geom_file):
                try:
                    self.pupil_geometry = load_pupil_geometry(geom_file)
                except Exception as e:
                    print(f"[InterferometerSensor Warning] Could not load pupil_geometry.json: {e}")

        # Resolve target surface for comparison
        target_surf = desired_surface
        if target_surf is None and z_target is not None:
            target_surf = synthesize_zernike_surface(self.Z[1], np.asarray(z_target) * 1e6)
        elif target_surf is None and self.target_surface is not None:
            target_surf = self.target_surface
        manifest_file = os.path.join(target_dir, "run_manifest.txt")
        manifest_diff = False
        if os.path.exists(manifest_file):
            try:
                manifest_params, loaded_tgt = load_run_manifest(manifest_file)
                if manifest_params.get("differential_target", False):
                    manifest_diff = True
                if target_surf is None:
                    target_surf = synthesize_zernike_surface(self.Z[1], loaded_tgt * 1e6)
            except Exception as e:
                print(f"[InterferometerSensor Warning] Could not parse run_manifest.txt: {e}")

        if target_surf is None:
            tgt_file = os.path.join(target_dir, "z_target.npy")
            if os.path.exists(tgt_file):
                try:
                    loaded_tgt = np.load(tgt_file)
                    target_surf = synthesize_zernike_surface(self.Z[1], loaded_tgt * 1e6)
                except Exception:
                    pass

        is_differential = self.differential_mode or manifest_diff
        base_surf = self.base_surface
        if is_differential and base_surf is None:
            step1_npy = os.path.join(target_dir, "step_1", "averaged_surface.npy")
            if os.path.exists(step1_npy):
                try:
                    base_surf = np.load(step1_npy)
                except Exception:
                    pass

        saved_plots = []
        base_z = None  # absolute baseline Zernikes (metres); set only for differential runs
        if is_differential and base_surf is not None:
            try:
                _, C_base = get_M_and_C(base_surf, self.Z)
                c_base = C_base[2] if isinstance(C_base, tuple) else C_base
                base_z = ansi_to_noll_coefficients(c_base, max_modes=36) * 1e-6
                base_z[0:4] = 0.0
            except Exception as e:
                print(f"[InterferometerSensor Warning] Could not compute baseline Zernikes: {e}")

        for item in sorted(os.listdir(target_dir)):
            step_path = os.path.join(target_dir, item)
            if not os.path.isdir(step_path) or not item.startswith("step_"):
                continue

            npy_path = os.path.join(step_path, "averaged_surface.npy")
            if not force_recompute and os.path.exists(npy_path):
                surf = np.load(npy_path)
            else:
                h5_files = [os.path.join(step_path, f) for f in os.listdir(step_path) if f.endswith(".h5")]
                if not h5_files:
                    continue
                wf_maps = []
                for f in h5_files:
                    try:
                        res = measure_h5_circle(f, pupil_geom=self.pupil_geometry)
                        data = res[0]
                        formatted = format_data_from_avg_circle(
                            data,
                            self.pupil_geometry,
                            self.clear_aperture_outer,
                            self.clear_aperture_inner,
                            self.Z,
                            normal_tip_tilt_power=False,
                            correct_anamorphism=self.correct_anamorphism,
                        )[1]
                        wf_maps.append(formatted)
                    except Exception as e:
                        print(f"[InterferometerSensor Warning] Could not process {f}: {e}")
                if not wf_maps:
                    continue
                surf = np.flip(np.nanmean(wf_maps, axis=0), axis=0)
                np.save(npy_path, surf)

            if is_differential and base_surf is not None:
                if item == "step_1":
                    context = "Step 1 (Unpowered Baseline)"
                    surf_eval = surf
                    target_eval = None
                else:
                    context = f"{item.replace('_', ' ').title()} (Differential Deflection)"
                    surf_eval = surf - base_surf
                    target_eval = target_surf
            else:
                context = item.replace("_", " ").title()
                surf_eval = surf
                target_eval = target_surf

            try:
                M, C = get_M_and_C(surf_eval, self.Z)
                p2 = save_surface_plot(
                    surf_eval,
                    step_path,
                    filename="averaged_surface.png",
                    mirror_name=f"M{self.mirror_num}",
                    context=context,
                    desired_surface=target_eval,
                )
                saved_plots.extend([p2])

                # Save Zernike modal error table alongside averaged_surface.png
                eval_tgt = loaded_tgt if ("loaded_tgt" in locals() and loaded_tgt is not None) else self.z_target
                if eval_tgt is not None:
                    if base_z is not None:
                        # Tabulate absolute Zernikes and let the table subtract the baseline,
                        # so every step (including step 1 = 0 deflection) is labelled and computed differentially
                        _, C_abs = get_M_and_C(surf, self.Z)
                        c_ansi = C_abs[2] if isinstance(C_abs, tuple) else C_abs
                    else:
                        c_ansi = C[2] if isinstance(C, tuple) else C
                    c_noll = ansi_to_noll_coefficients(c_ansi, max_modes=36)
                    step_z = c_noll * 1e-6
                    step_z[0:4] = 0.0
                    step_idx_val = None
                    num_part = item.replace("step_", "")
                    if num_part.isdigit():
                        step_idx_val = int(num_part)
                    save_zernike_error_table(
                        step_dir=step_path,
                        z_measured=step_z,
                        z_target=eval_tgt,
                        z_base=base_z,
                        step_num=step_idx_val,
                        context=context,
                    )
            except Exception as e:
                print(f"[InterferometerSensor Warning] Could not save surface plot / Zernike table in {step_path}: {e}")

        return saved_plots

    def get_sensor_name(self) -> str:
        return "interferometer"

    def restore_baseline(self) -> bool:
        """
        Restore 4Sight baseline parameters (active analysis mask and edge trim).
        Safe to call during teardown, post-test, or Ctrl+C exception handling.
        """
        if self.dry_run:
            print("[InterferometerSensor DRY-RUN] Restored baseline parameters.")
            return True
        return restore_4sight_baseline()



def identify_pupil(
    measurement_folder: str,
    mirror_num: str = "10",
    config: Optional[dict] = None,
    clear_outer: Optional[float] = None,
    clear_inner: Optional[float] = None,
    correct_anamorphism: bool = True,
    dry_run: bool = False,
    force_recalibrate: bool = True,
) -> dict:
    """
    Stand-alone pupil identification and optical anamorphism calibration function.
    Saves a 3-panel PNG to measurement_folder showing:
      1. The current "mod" array
      2. The drawn pupil geometry
      3. The anamorphism-corrected pupil

    Returns pupil geometry dict.
    """
    sensor = InterferometerSensor(
        mirror_num=mirror_num,
        session_dir=measurement_folder,
        correct_anamorphism=correct_anamorphism,
        dry_run=dry_run,
    )
    if config:
        sensor.config.update(config)
    if clear_outer is not None:
        sensor.clear_aperture_outer = clear_outer
    if clear_inner is not None:
        sensor.clear_aperture_inner = clear_inner
    return sensor.identify_pupil(
        force_recalibrate=force_recalibrate,
        measurement_folder=measurement_folder,
    )





