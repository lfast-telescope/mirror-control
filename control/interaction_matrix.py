"""
mirror_control.control.interaction_matrix

Modal analysis, SVD truncation, and pseudo-inverse generation for the
36-element Zernike interaction matrix G in R^(36x24).
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import h5py
import numpy as np


@dataclass
class SVDModalModel:
    """Container for truncated SVD modal model."""
    G: np.ndarray             # Full (36, 24) matrix
    U_r: np.ndarray           # Truncated left singular vectors (36, r)
    S_r: np.ndarray           # Truncated singular values (r,)
    Vt_r: np.ndarray          # Truncated right singular vectors (r, 24)
    G_pinv: np.ndarray        # Truncated pseudo-inverse (24, 36)
    rank: int                 # Cutoff rank r
    singular_values_all: np.ndarray  # All 24 singular values
    condition_number: float   # sigma_1 / sigma_r


def compute_modal_decomposition(
    G: np.ndarray,
    cutoff_ratio: float = 0.02,
    fixed_rank: Optional[int] = None,
    tikhonov_reg: float = 0.0,
) -> SVDModalModel:
    """
    Perform SVD modal decomposition and compute the truncated pseudo-inverse.

    Args:
        G: Interaction matrix of shape (36, 24). Rows 0..3 (Z1..Z4) should be 0.
        cutoff_ratio: Truncation threshold sigma_r / sigma_1 (default 0.02, condition <= 50).
        fixed_rank: Optional explicit number of modes to retain (overrides cutoff_ratio).
        tikhonov_reg: Optional Tikhonov damping parameter lambda.

    Returns:
        SVDModalModel containing G, U_r, G_pinv, and diagnostics.
    """
    G = np.asarray(G, dtype=np.float64)
    if G.shape != (36, 24):
        raise ValueError(f"Expected G of shape (36, 24), got {G.shape}")

    U, S, Vt = np.linalg.svd(G, full_matrices=False)
    # S has length 24, U has shape (36, 24), Vt has shape (24, 24)

    s_max = S[0]
    if s_max < 1e-12:
        raise ValueError("Matrix G has zero or near-zero singular values.")

    if fixed_rank is not None:
        r = min(int(fixed_rank), len(S))
    else:
        # Retain singular values with ratio >= cutoff_ratio
        r = int(np.sum((S / s_max) >= cutoff_ratio))
        r = max(1, min(r, len(S)))

    U_r = U[:, :r]       # (36, r)
    S_r = S[:r]         # (r,)
    Vt_r = Vt[:r, :]     # (r, 24)
    V_r = Vt_r.T        # (24, r)

    # Invert singular values (with optional Tikhonov damping)
    if tikhonov_reg > 0.0:
        s_inv = S_r / (S_r ** 2 + tikhonov_reg ** 2)
    else:
        s_inv = 1.0 / S_r

    # G†_r = V_r @ diag(s_inv) @ U_r.T  -> (24, 36)
    G_pinv = (V_r * s_inv) @ U_r.T

    cond = float(S_r[0] / S_r[-1]) if S_r[-1] > 0 else np.inf

    return SVDModalModel(
        G=G,
        U_r=U_r,
        S_r=S_r,
        Vt_r=Vt_r,
        G_pinv=G_pinv,
        rank=r,
        singular_values_all=S,
        condition_number=cond,
    )


def save_interaction_matrix_h5(
    model: SVDModalModel,
    output_path: str,
    metadata: Optional[dict] = None,
) -> None:
    """Save SVD modal model to HDF5 file."""
    with h5py.File(output_path, "w") as h5f:
        h5f.create_dataset("G", data=model.G)
        h5f.create_dataset("U_r", data=model.U_r)
        h5f.create_dataset("S_r", data=model.S_r)
        h5f.create_dataset("Vt_r", data=model.Vt_r)
        h5f.create_dataset("G_pinv", data=model.G_pinv)
        h5f.create_dataset("singular_values_all", data=model.singular_values_all)
        h5f.attrs["rank"] = model.rank
        h5f.attrs["condition_number"] = model.condition_number
        if metadata:
            for k, v in metadata.items():
                try:
                    h5f.attrs[k] = v
                except Exception:
                    pass


def load_interaction_matrix_h5(filepath: str) -> SVDModalModel:
    """Load SVD modal model from HDF5 file."""
    with h5py.File(filepath, "r") as h5f:
        G = h5f["G"][:]
        U_r = h5f["U_r"][:]
        S_r = h5f["S_r"][:]
        Vt_r = h5f["Vt_r"][:]
        G_pinv = h5f["G_pinv"][:]
        s_all = h5f["singular_values_all"][:]
        rank = int(h5f.attrs.get("rank", U_r.shape[1]))
        cond = float(h5f.attrs.get("condition_number", S_r[0] / S_r[-1]))

    return SVDModalModel(
        G=G,
        U_r=U_r,
        S_r=S_r,
        Vt_r=Vt_r,
        G_pinv=G_pinv,
        rank=rank,
        singular_values_all=s_all,
        condition_number=cond,
    )
