"""
mirror_control.control.controller

Standalone discrete closed-loop mirror controller:
- Operates on standard 36-element Noll Zernike vectors (Z1..Z36)
- Enforces Z1..Z4 zeroed placeholders (omitting piston, tip, tilt, and defocus)
- Projects target vectors onto the controllable SVD subspace: z_eff = U_r @ U_r.T @ z_target
- Discrete leaky/pure integrator with anti-windup current clamping and Joule heating ceiling
"""

from typing import Dict, Optional, Union
import numpy as np

from .interaction_matrix import SVDModalModel, load_interaction_matrix_h5
from .safety import SafetySupervisor


class DiscreteController:
    """
    Closed-loop active mirror controller for 24 perimeter TEC actuators.
    """

    def __init__(
        self,
        config: Dict,
        model: Optional[SVDModalModel] = None,
        interaction_matrix_path: Optional[str] = None,
    ):
        ctrl_cfg = config.get("control", config)
        self.gain = float(ctrl_cfg.get("gain", 0.35))
        self.leak = float(ctrl_cfg.get("leak", 1.0))

        # Initialize safety supervisor
        max_current = float(ctrl_cfg.get("max_current_a", 1.0))
        max_power = float(ctrl_cfg.get("max_power_w", 100.0))
        r_tec = float(ctrl_cfg.get("tec_resistance_ohm", 3.2))
        slew_limit = float(ctrl_cfg.get("max_slew_rate_a_per_step", 1.0))
        current_scale_a = float(ctrl_cfg.get("current_scale_a", SafetySupervisor.FULL_SCALE_CURRENT_A))

        self.safety = SafetySupervisor(
            max_current_a=max_current,
            max_power_w=max_power,
            tec_resistance_ohm=r_tec,
            max_slew_rate_a_per_step=slew_limit,
            current_scale_a=current_scale_a,
        )

        # Load SVD model
        if model is not None:
            self.model = model
        elif interaction_matrix_path is not None:
            self.model = load_interaction_matrix_h5(interaction_matrix_path)
        else:
            raise ValueError("Either model or interaction_matrix_path must be provided to DiscreteController.")

        # Max SVD modes for active correction (default to 8 for astigmatism, trefoil, quatrefoil, pentafoil)
        max_svd = ctrl_cfg.get("max_svd_modes", 8)
        self.max_svd_modes = int(max_svd) if max_svd is not None else None

        self.G = self.model.G               # (36, 24)
        if (
            self.max_svd_modes is not None
            and hasattr(self.model, "U_r")
            and self.max_svd_modes < self.model.U_r.shape[1]
            and hasattr(self.model, "S_r")
            and hasattr(self.model, "Vt_r")
            and self.model.S_r is not None
            and self.model.Vt_r is not None
        ):
            r = self.max_svd_modes
            self.U_r = self.model.U_r[:, :r]
            self.S_r = self.model.S_r[:r]
            self.Vt_r = self.model.Vt_r[:r, :]
            # Reconstruct truncated pseudo-inverse using strictly the first r SVD modes
            # This ensures higher spatial frequencies (> r modes) produce zero correction command
            self.G_pinv = (self.Vt_r.T / self.S_r) @ self.U_r.T
            self.rank = r
        else:
            self.U_r = self.model.U_r           # (36, r)
            self.S_r = getattr(self.model, "S_r", None)
            self.Vt_r = getattr(self.model, "Vt_r", None)
            self.G_pinv = self.model.G_pinv     # (24, 36)
            self.rank = getattr(self.model, "rank", self.U_r.shape[1] if hasattr(self.model, "U_r") else 0)

        # Controller state vectors
        self.u = np.zeros(24, dtype=np.float64)
        self.z_target = np.zeros(36, dtype=np.float64)
        self.z_target_eff = np.zeros(36, dtype=np.float64)
        self.last_error = np.zeros(36, dtype=np.float64)
        self.z_base: Optional[np.ndarray] = None

    def set_modal_target(self, z_target: np.ndarray) -> np.ndarray:
        """
        Set requested target Zernikes and project onto the controllable SVD subspace.

        Args:
            z_target: 36-element Noll Zernike vector in metres OPD.

        Returns:
            Effective achievable target vector z_target_eff (36 elements).
        """
        z_t = np.asarray(z_target, dtype=np.float64).copy()
        if z_t.shape != (36,):
            raise ValueError(f"Target vector must have shape (36,), got {z_t.shape}")

        # Enforce zeroed placeholders for Z1 (piston), Z2 (tip), Z3 (tilt), Z4 (defocus)
        z_t[0:4] = 0.0
        self.z_target = z_t

        # SVD subspace projection: z_eff = U_r @ (U_r.T @ z_target)
        self.z_target_eff = self.U_r @ (self.U_r.T @ self.z_target)
        # Ensure placeholders remain strictly 0
        self.z_target_eff[0:4] = 0.0

        return self.z_target_eff.copy()

    def set_actuator_target(self, u_target: np.ndarray) -> np.ndarray:
        """
        Direct open-loop actuator target (for calibration pokes or reset).
        Clamps to safe limits and updates controller state.
        """
        u_t = np.asarray(u_target, dtype=np.float64)
        if u_t.shape != (24,):
            raise ValueError(f"Actuator target must have shape (24,), got {u_t.shape}")
        self.u = self.safety.enforce_limits(u_t, u_current=self.u)
        return self.u.copy()

    def set_baseline(self, z_base: Optional[np.ndarray]) -> None:
        """
        Set or clear unpowered baseline Zernike wavefront (in metres OPD).
        When set, compute_step operates in differential tracking mode:
            e_k = (z_measured - z_base) - z_target_eff
        """
        if z_base is None:
            self.z_base = None
        else:
            b = np.asarray(z_base, dtype=np.float64).copy()
            if b.shape != (36,):
                raise ValueError(f"Baseline Zernike vector must have shape (36,), got {b.shape}")
            b[0:4] = 0.0
            self.z_base = b

    def compute_step(
        self,
        z_measured: np.ndarray,
        z_base: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Compute next closed-loop current vector:
            If differential tracking mode (self.z_base or z_base is set):
                e_k = (z_meas - z_base) - z_target_eff
            Else (absolute tracking mode):
                e_k = z_meas - z_target_eff
            u_prop = gamma * u_k - gain * G_pinv @ e_k
            u_{k+1} = safety_enforce(u_prop)

        Args:
            z_measured: Measured 36-element Noll Zernike vector in metres OPD.
            z_base: Optional 36-element baseline to set or update.

        Returns:
            Safe commanded current vector u of shape (24,) in Amperes.
        """
        if z_base is not None:
            self.set_baseline(z_base)

        z_m = np.asarray(z_measured, dtype=np.float64).copy()
        if z_m.shape != (36,):
            raise ValueError(f"Measured Zernike vector must have shape (36,), got {z_m.shape}")

        # Zero placeholders in measurement so they do not produce error signals
        z_m[0:4] = 0.0

        # In differential tracking mode, subtract baseline wavefront
        if self.z_base is not None:
            z_effective = z_m - self.z_base
        else:
            z_effective = z_m

        # Modal tracking error: e_k in R^36
        self.last_error = z_effective - self.z_target_eff

        # Correction step: delta_u = -g * G†_r @ e_k (in R^24)
        delta_u = -self.gain * (self.G_pinv @ self.last_error)

        # Leaky integrator update
        u_proposed = self.leak * self.u + delta_u

        # Anti-windup current clamping & power budget ceiling
        self.u = self.safety.enforce_limits(u_proposed, u_current=self.u)

        return self.u.copy()

    def reset(self) -> None:
        """Reset currents, targets, baselines, and errors to zero."""
        self.u.fill(0.0)
        self.z_target.fill(0.0)
        self.z_target_eff.fill(0.0)
        self.last_error.fill(0.0)
        self.z_base = None

    def get_residual_rms(self) -> float:
        """Return RMS error across active modes Z5..Z36 in nanometres."""
        active_error = self.last_error[4:36]
        return float(np.sqrt(np.sum(active_error ** 2)) * 1e9)

    def get_subspace_residual_rms(self) -> float:
        """
        Compute root-mean-square residual error projected onto the controllable SVD subspace (U_r).
        e_sub = U_r @ (U_r.T @ last_error)
        Evaluates active modes Z5..Z36 in nanometres.
        """
        subspace_err = self.U_r @ (self.U_r.T @ self.last_error)
        active_sub = subspace_err[4:36]
        return float(np.sqrt(np.sum(active_sub ** 2)) * 1e9)

    def get_subspace_target_rms(self) -> float:
        """
        Compute root-mean-square amplitude of achievable subspace target (Z5..Z36) in nanometres.
        """
        active_tgt = self.z_target_eff[4:36]
        return float(np.sqrt(np.sum(active_tgt ** 2)) * 1e9)

    def get_mode_errors(self) -> np.ndarray:
        """
        Return the 36-element modal error vector (z_effective - z_target_eff) in nanometres.
        """
        return self.last_error * 1e9

    def get_current_power(self) -> float:
        """Return active power dissipation in Watts."""
        return self.safety.compute_power(self.u)

