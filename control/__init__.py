"""
mirror_control.control

Closed-loop active optics control algorithms, SVD modal subspace models,
and hardware safety supervision.
"""

from .controller import DiscreteController
from .interaction_matrix import (
    SVDModalModel,
    compute_modal_decomposition,
    load_interaction_matrix_h5,
    save_interaction_matrix_h5,
)
from .safety import SafetySupervisor

__all__ = [
    "DiscreteController",
    "SVDModalModel",
    "compute_modal_decomposition",
    "load_interaction_matrix_h5",
    "save_interaction_matrix_h5",
    "SafetySupervisor",
]
