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
from .visuals import (
    DEMOLAB_SKINS,
    DemoLabSkin,
    export_demolab_visual_suite,
    render_cascade_small_multiples_svg,
    render_parratt_xrr_svg,
    render_percolation_morphology_svg,
    render_sensitivity_and_psd_svg,
)

__version__ = "0.2.0"
__all__ = [
    "DEMOLAB_SKINS",
    "DemoLabSkin",
    "EventTransportEngine",
    "PRESETS",
    "ReactionParams",
    "ResistPreset",
    "StackLayer",
    "StoppingMaterial",
    "compute_one_sided_psd",
    "compute_parratt_xrr_curve",
    "export_demolab_visual_suite",
    "fit_palasantzas_spectrum",
    "forward_sem_metrology_envelope",
    "get_resist_preset",
    "measure_3d_height_field",
    "palasantzas_psd",
    "render_cascade_small_multiples_svg",
    "render_parratt_xrr_svg",
    "render_percolation_morphology_svg",
    "render_sensitivity_and_psd_svg",
    "simulate_3d_line_exposure",
    "simulate_event_bank",
    "simulate_nrt_contrast_curve",
]
