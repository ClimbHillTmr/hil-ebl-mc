#!/usr/bin/env python3
"""Command-line benchmark and DemoLab subtractive visual exporter for HIL-EBL-MC."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hil_ebl_mc import (  # noqa: E402
    DEMOLAB_SKINS,
    PRESETS,
    compute_one_sided_psd,
    compute_parratt_xrr_curve,
    export_demolab_visual_suite,
    fit_palasantzas_spectrum,
    get_resist_preset,
    measure_3d_height_field,
    simulate_3d_line_exposure,
    simulate_event_bank,
    simulate_nrt_contrast_curve,
)


def run_benchmark_with_artifacts(
    preset_name: str = "hsq",
    thickness_nm: float | None = None,
    ebl_energy_keV: float = 30.0,
    cad_width_nm: float = 8.0,
    histories: int = 120,
    repeats: int = 6,
    seed: int = 20261223,
) -> tuple[dict, dict]:
    """Run the full benchmark once and return ``(summary_dict, visual_artifacts)``."""
    spec = get_resist_preset(preset_name)
    h_nm = spec.default_thickness_nm if thickness_nm is None else float(thickness_nm)

    he_bank = simulate_event_bank(
        "He",
        histories,
        preset=spec,
        film_thickness_nm=h_nm,
        E0_eV=30000.0,
        seed=seed,
        record_full_stack=True,
    )
    e_bank = simulate_event_bank(
        "e",
        histories * 2,
        preset=spec,
        film_thickness_nm=h_nm,
        E0_eV=ebl_energy_keV * 1000.0,
        seed=seed + 100,
        record_full_stack=True,
    )

    he_nrt = simulate_nrt_contrast_curve(
        he_bank, np.geomspace(0.03, 10.0, 10), preset=spec, repeats_per_dose=3, seed=seed + 200
    )
    e_nrt = simulate_nrt_contrast_curve(
        e_bank, np.geomspace(1.5, 450.0, 10), preset=spec, repeats_per_dose=3, seed=seed + 300
    )

    line_summary = {}
    rep_lines = {}
    rep_mets = {}
    psd_bundles = {}
    freqs_shared = None

    for label, key, bank, nrt, b_off in [
        ("HIL_30keV", "he", he_bank, he_nrt, 0),
        (f"EBL_{int(ebl_energy_keV)}keV", "e", e_bank, e_nrt, 500),
    ]:
        d85 = nrt["d_85_particles_nm2"] or (0.45 if label.startswith("HIL") else 25.0)
        fluence = 3.0 * float(d85)
        cds, psds, freqs_ref = [], [], None
        collapse_flags = []
        for rep in range(repeats):
            sim = simulate_3d_line_exposure(
                bank,
                fluence_particles_nm2=fluence,
                cad_width_nm=cad_width_nm,
                preset=spec,
                seed=seed + 1000 + b_off + rep,
            )
            met = measure_3d_height_field(
                sim["height_fine_nm"],
                sim["x_fine_nm"],
                sim["y_fine_nm"],
                film_thickness_nm=h_nm,
                assoc_width_nm=max(6.0, cad_width_nm + 4.0),
            )
            if rep == 0:
                rep_lines[key] = sim
                rep_mets[key] = met
            collapse_flags.append(1.0 if sim["capillary_collapse_risk"] else 0.0)
            if met["intact_t2"]:
                cds.append(met["cd_nm"])
                fl, pl = compute_one_sided_psd(met["left_edge_nm"], 0.5)
                _, pr = compute_one_sided_psd(met["right_edge_nm"], 0.5)
                freqs_ref = fl
                psds.append(0.5 * (pl + pr))

        mean_psd = np.mean(psds, axis=0) if psds else None
        psd_fit = (
            fit_palasantzas_spectrum(freqs_ref, mean_psd)
            if (mean_psd is not None and freqs_ref is not None)
            else None
        )
        if freqs_ref is not None:
            freqs_shared = freqs_ref
        psd_bundles[key] = (mean_psd, psd_fit)

        line_summary[label] = {
            "fluence_particles_nm2": fluence,
            "fluence_uC_cm2": fluence * 16.02176634,
            "intact_count": len(cds),
            "repeats": repeats,
            "cd_mean_nm": float(np.mean(cds)) if cds else None,
            "unbiased_ler_3s_nm": psd_fit["unbiased_ler_3s_nm"] if psd_fit else None,
            "correlation_length_xi_nm": psd_fit["correlation_length_xi_nm"] if psd_fit else None,
            "collapse_risk_rate": float(np.mean(collapse_flags)),
        }

    d50_he = he_nrt["d_50_uC_cm2"]
    d50_e = e_nrt["d_50_uC_cm2"]
    xrr = compute_parratt_xrr_curve(spec, film_thickness_nm=h_nm)
    summary = {
        "preset": spec.key,
        "formula": spec.formula,
        "film_thickness_nm": h_nm,
        "density_g_cm3": spec.density_g_cm3,
        "literature_doi": spec.doi,
        "max_energy_balance_error_eV": max(
            he_bank["max_abs_balance_error_eV"], e_bank["max_abs_balance_error_eV"]
        ),
        "backscatter_fraction": {
            "HIL_30keV": he_bank["backscatter_fraction"],
            f"EBL_{int(ebl_energy_keV)}keV": e_bank["backscatter_fraction"],
        },
        "d50_uC_cm2": {"HIL_30keV": d50_he, f"EBL_{int(ebl_energy_keV)}keV": d50_e},
        "d50_sensitivity_ratio": (d50_e / d50_he) if (d50_he and d50_e) else None,
        "xrr_critical_angle_deg": xrr["critical_angle_theta_c_deg"],
        "forward_lines": line_summary,
    }
    artifacts = {
        "he_bank": he_bank,
        "e_bank": e_bank,
        "he_nrt": he_nrt,
        "e_nrt": e_nrt,
        "he_line": rep_lines["he"],
        "e_line": rep_lines["e"],
        "he_met": rep_mets["he"],
        "e_met": rep_mets["e"],
        "freqs": freqs_shared,
        "he_psd": psd_bundles["he"][0],
        "he_fit": psd_bundles["he"][1],
        "e_psd": psd_bundles["e"][0],
        "e_fit": psd_bundles["e"][1],
    }
    return summary, artifacts


def run_benchmark(
    preset_name: str = "hsq",
    thickness_nm: float | None = None,
    ebl_energy_keV: float = 30.0,
    cad_width_nm: float = 8.0,
    histories: int = 120,
    repeats: int = 6,
    seed: int = 20261223,
) -> dict:
    summary, _ = run_benchmark_with_artifacts(
        preset_name=preset_name,
        thickness_nm=thickness_nm,
        ebl_energy_keV=ebl_energy_keV,
        cad_width_nm=cad_width_nm,
        histories=histories,
        repeats=repeats,
        seed=seed,
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="hsq")
    parser.add_argument("--thickness-nm", type=float, default=None)
    parser.add_argument("--ebl-keV", type=float, default=30.0)
    parser.add_argument("--cad-nm", type=float, default=8.0)
    parser.add_argument("--histories", type=int, default=120)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--visuals-dir",
        type=Path,
        default=None,
        help="Optional directory to export DemoLab subtractive SVG figures and report.html",
    )
    parser.add_argument("--theme", choices=sorted(DEMOLAB_SKINS), default="light")
    args = parser.parse_args()

    summary, artifacts = run_benchmark_with_artifacts(
        preset_name=args.preset,
        thickness_nm=args.thickness_nm,
        ebl_energy_keV=args.ebl_keV,
        cad_width_nm=args.cad_nm,
        histories=args.histories,
        repeats=args.repeats,
        seed=args.seed,
    )
    if args.visuals_dir is not None:
        written = export_demolab_visual_suite(
            args.visuals_dir,
            preset_name=args.preset,
            ebl_keV=int(round(args.ebl_keV)),
            cad_width_nm=args.cad_nm,
            histories=args.histories,
            seed=args.seed,
            theme=args.theme,
            precomputed=artifacts,
        )
        summary["exported_visuals"] = {k: str(v.name) for k, v in written.items()}

    payload = json.dumps(summary, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
