"""Clean-room open-source He+ HIL vs EBL Monte Carlo & 3D Percolation Lithography package."""

from .materials import PRESETS, ResistPreset, StoppingMaterial, get_resist_preset
from .metrology import (
    compute_one_sided_psd,
    compute_parratt_xrr_curve,
    fit_palasantzas_spectrum,
    forward_sem_metrology_envelope,
    measure_3d_height_field,
    palasantzas_psd,
)
from .percolation import ReactionParams, simulate_3d_line_exposure, simulate_nrt_contrast_curve
from .transport import EventTransportEngine, StackLayer, simulate_event_bank

__version__ = "0.1.0"
__all__ = [
    "EventTransportEngine",
    "PRESETS",
    "ReactionParams",
    "ResistPreset",
    "StackLayer",
    "StoppingMaterial",
    "compute_one_sided_psd",
    "compute_parratt_xrr_curve",
    "fit_palasantzas_spectrum",
    "forward_sem_metrology_envelope",
    "get_resist_preset",
    "measure_3d_height_field",
    "palasantzas_psd",
    "simulate_3d_line_exposure",
    "simulate_event_bank",
    "simulate_nrt_contrast_curve",
]
