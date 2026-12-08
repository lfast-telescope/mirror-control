"""
mirror_control.calibration

Actuator calibration, symmetric differential push-pull interaction matrix calculation,
pre-flight asymmetric chiral clocking registration (TECs 1+11), and ABBA drift-canceling validation protocols.
"""

from .characterize_influence import characterize_symmetric_interaction_matrix
from .register_clocking import (
    correlate_single_poke_orientation,
    correlate_poke_pattern,
    execute_registration_poke,
    estimate_clocking_2d_spatial,
    extract_differential_surface,
    SpatialCentroidingResult,
    RegistrationResult,
    DEFAULT_CHIRAL_POKE,
    save_clocking_calibration,
    load_clocking_calibration,
)
from .abba_protocol import ABBAProtocolRunner, ABBAResult

__all__ = [
    "characterize_symmetric_interaction_matrix",
    "correlate_single_poke_orientation",
    "correlate_poke_pattern",
    "execute_registration_poke",
    "estimate_clocking_2d_spatial",
    "extract_differential_surface",
    "SpatialCentroidingResult",
    "RegistrationResult",
    "DEFAULT_CHIRAL_POKE",
    "save_clocking_calibration",
    "load_clocking_calibration",
    "ABBAProtocolRunner",
    "ABBAResult",
]
