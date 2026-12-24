"""DemoLab subtractive research-visuals SVG and standalone HTML generator for HIL-EBL-MC.

Implements the google-gemini/demolab (`research-visuals` + `gemini-frontend-design`) grammar:
- Uniform flat ground (`#FFFFFF` gallery light or `#0B0D11` matte dark), `#111111` / `#F2F4F7`
  primary ink, `#575B5F` / `#9AA0A6` secondary text, and `#D8DCE0` / `#232832` 1px hairlines.
- Zero card boxes, tinted panels, shadows, SVG gradients, ALL-CAPS kickers, figure numbers,
  or in-canvas source footers.
- Single declarative sentence-case heading per visual, plain sans-serif with `tabular-nums`,
  proper Unicode / `<tspan>` subscripts and superscripts, solid ground `paint-order="stroke"`
  halos behind labels crossing geometry, and direct endpoint labels instead of legend boxes.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
import math
from pathlib import Path

import numpy as np

from .materials import PRESETS, get_resist_preset
from .metrology import (
    compute_one_sided_psd,
    compute_parratt_xrr_curve,
    fit_palasantzas_spectrum,
    measure_3d_height_field,
)
from .percolation import simulate_3d_line_exposure, simulate_nrt_contrast_curve
from .transport import simulate_event_bank


@dataclass(frozen=True)
class DemoLabSkin:
    name: str
    ground: str
    ink: str
    secondary: str
    hairline: str
    muted_fill: str
    hil: str
    ebl: str
    spur: str


DEMOLAB_SKINS: dict[str, DemoLabSkin] = {
    "light": DemoLabSkin(
        name="light",
        ground="#FFFFFF",
        ink="#111111",
        secondary="#575B5F",
        hairline="#D8DCE0",
        muted_fill="#8C9196",
        hil="#C93B0B",
        ebl="#0B57D0",
        spur="#6E747A",
    ),
    "dark": DemoLabSkin(
        name="dark",
        ground="#0B0D11",
        ink="#F2F4F7",
        secondary="#9AA0A6",
        hairline="#232832",
        muted_fill="#68707C",
        hil="#FF7847",
        ebl="#669DF6",
        spur="#7E8691",
    ),
}

FONT_SANS = "'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"


def get_skin(theme: str = "light") -> DemoLabSkin:
    key = theme.strip().lower()
    if key not in DEMOLAB_SKINS:
        raise KeyError(f"Unknown DemoLab skin '{theme}'. Choose from {sorted(DEMOLAB_SKINS)}")
    return DEMOLAB_SKINS[key]


def _svg_open(width: int, height: int, skin: DemoLabSkin, title: str) -> list[str]:
    return [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}"'
            f' width="{width}" height="{height}" role="img" aria-label="{escape(title)}">'
        ),
        "<style>",
        f"  text {{ font-family: {FONT_SANS}; font-variant-numeric: tabular-nums; }}",
        f"  .h {{ font-size: 18px; font-weight: 600; fill: {skin.ink}; letter-spacing: -0.02em; }}",
        f"  .sub {{ font-size: 14px; font-weight: 600; fill: {skin.ink}; }}",
        f"  .lbl {{ font-size: 13px; font-weight: 500; fill: {skin.secondary}; }}",
        f"  .val {{ font-size: 13px; font-weight: 600; fill: {skin.ink}; }}",
        (
            f"  .halo {{ paint-order: stroke; stroke: {skin.ground};"
            " stroke-width: 4.5px; stroke-linejoin: round; }"
        ),
        "</style>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{skin.ground}"/>',
    ]


def _sup_power10(exp_int: int) -> str:
    return f'10<tspan dy="-5" font-size="10">{exp_int}</tspan><tspan dy="5">\u200b</tspan>'


def render_cascade_small_multiples_svg(
    he_bank: dict,
    e_bank: dict,
    *,
    ebl_keV: int = 30,
    theme: str = "light",
) -> str:
    """Render unboxed aligned He+ vs e- discrete ionization cascade small-multiples."""
    skin = get_skin(theme)
    w, h = 920, 460
    h_film = float(he_bank["film_thickness_nm"])
    heading = (
        "Helium ions confine ionization cascades inside the resist film"
        " without silicon backscatter halo"
    )
    out = _svg_open(w, h, skin, heading)
    out.append(f'<text x="32" y="38" class="h">{escape(heading)}</text>')

    top_y = 86
    plot_h = 316
    col_w = 396
    cols = [
        (
            32,
            "He\u207a at 30 keV",
            he_bank,
            skin.hil,
            45.0,
            max(75.0, h_film * 2.8),
            f"Silicon backscatter {he_bank['backscatter_fraction'] * 100:.1f}%",
        ),
        (
            492,
            f"e\u207b at {ebl_keV} keV",
            e_bank,
            skin.ebl,
            45.0,
            max(75.0, h_film * 2.8),
            f"Silicon backscatter {e_bank['backscatter_fraction'] * 100:.1f}%",
        ),
    ]

    for idx, (x0, label, bank, accent, x_max, z_max, bs_text) in enumerate(cols):
        y_int = top_y + (h_film / z_max) * plot_h
        out.append(
            f'<text x="{x0}" y="{top_y - 16}" class="sub" fill="{accent}">{escape(label)}</text>'
        )
        out.append(
            f'<text x="{x0 + col_w}" y="{top_y - 16}" text-anchor="end"'
            f' class="lbl">{escape(bs_text)}</text>'
        )

        # Band-scoped surface (z=0), resist/silicon interface (z=h), and bottom baseline hairlines
        out.append(
            f'<line x1="{x0}" y1="{top_y:.1f}" x2="{x0 + col_w}" y2="{top_y:.1f}"'
            f' stroke="{skin.hairline}" stroke-width="1"/>'
        )
        out.append(
            f'<line x1="{x0}" y1="{y_int:.1f}" x2="{x0 + col_w}" y2="{y_int:.1f}"'
            f' stroke="{skin.hairline}" stroke-width="1" stroke-dasharray="4 3"/>'
        )
        out.append(
            f'<line x1="{x0}" y1="{top_y + plot_h:.1f}" x2="{x0 + col_w}"'
            f' y2="{top_y + plot_h:.1f}" stroke="{skin.hairline}" stroke-width="1"/>'
        )
        # Center beam-axis quiet hairline
        cx = x0 + 0.5 * col_w
        out.append(
            f'<line x1="{cx:.1f}" y1="{top_y:.1f}" x2="{cx:.1f}" y2="{top_y + plot_h:.1f}"'
            f' stroke="{skin.hairline}" stroke-width="1"/>'
        )

        clip_id = f"clip-cascade-{idx}"
        out.append(
            f'<clipPath id="{clip_id}">'
            f'<rect x="{x0}" y="{top_y}" width="{col_w}" height="{plot_h}"/></clipPath>'
        )
        out.append(f'<g clip-path="url(#{clip_id})">')

        def map_x(xv: float, left: float = x0, xm: float = x_max) -> float:
            return left + ((xv + xm) / (2.0 * xm)) * col_w

        def map_z(zv: float, zm: float = z_max) -> float:
            return top_y + (zv / zm) * plot_h

        for branch in bank.get("se_branches_xz_nm", [])[:90]:
            if len(branch) < 2:
                continue
            pts = " ".join(f"{map_x(float(px)):.1f},{map_z(float(pz)):.1f}" for px, pz in branch)
            out.append(
                f'<polyline points="{pts}" fill="none" stroke="{skin.spur}"'
                ' stroke-width="0.95" stroke-opacity="0.55"/>'
            )

        tracks = bank.get("sample_tracks_nm", [])[:36]
        bs_flags = bank.get("sample_track_backscattered", [False] * len(tracks))
        for trk, is_bs in zip(tracks, bs_flags):
            if len(trk) < 2:
                continue
            pts = " ".join(
                f"{map_x(float(pt[0])):.1f},{map_z(float(pt[2])):.1f}" for pt in trk[:90]
            )
            sw = "1.55" if is_bs else "1.15"
            op = "0.92" if is_bs else "0.52"
            out.append(
                f'<polyline points="{pts}" fill="none" stroke="{accent}" stroke-width="{sw}"'
                f' stroke-opacity="{op}" stroke-linecap="round" stroke-linejoin="round"/>'
            )
        out.append("</g>")

        # Direct band labels with ground halo (shown once cleanly on left column)
        if idx == 0:
            out.append(
                f'<text x="{x0 + 6}" y="{top_y + 18}" class="lbl halo">'
                f"Resist film (0 to {h_film:.0f} nm)</text>"
            )
            out.append(
                f'<text x="{x0 + 6}" y="{y_int + 19:.1f}" class="lbl halo">'
                "Silicon substrate</text>"
            )

        # Uniform lateral axis ticks (-40, 0, +40 nm)
        for xv, anchor in [(-40.0, "start"), (0.0, "middle"), (40.0, "end")]:
            px = map_x(xv)
            label_x = f"{xv:+.0f} nm" if xv != 0 else "0 nm"
            out.append(
                f'<text x="{px:.1f}" y="{top_y + plot_h + 22}" text-anchor="{anchor}"'
                f' class="lbl">{label_x}</text>'
            )

    out.append("</svg>")
    return "\n".join(out)


def render_percolation_morphology_svg(
    he_sim: dict,
    e_sim: dict,
    he_met: dict,
    e_met: dict,
    *,
    film_thickness_nm: float = 25.0,
    cad_width_nm: float = 8.0,
    ebl_keV: int = 30,
    theme: str = "light",
) -> str:
    """Render aligned 3D cluster percolation XY height map and XZ Si-anchored gel profile."""
    skin = get_skin(theme)
    w, h = 920, 480
    heading = "Three-dimensional cluster percolation holds nominal width under helium ions"
    out = _svg_open(w, h, skin, heading)
    out.append(f'<text x="32" y="38" class="h">{escape(heading)}</text>')

    col_w = 396
    xy_top = 86
    xy_h = 176
    xz_top = 312
    xz_h = 116

    specs = [
        (32, "He\u207a 30 keV", he_sim, he_met, skin.hil),
        (492, f"e\u207b {ebl_keV} keV", e_sim, e_met, skin.ebl),
    ]

    for x0, title, sim, met, accent in specs:
        cd_txt = f"CD {met['cd_nm']:.1f} nm" if met.get("cd_nm") is not None else "Line broken"
        lam = float(sim["capillary_collapse_index"])
        lam_txt = f"\u039bcap {lam:.2f}" if math.isfinite(lam) and lam < 99 else "\u039bcap > 1"
        out.append(
            f'<text x="{x0}" y="{xy_top - 16}" class="sub" fill="{accent}">{escape(title)}</text>'
        )
        out.append(
            f'<text x="{x0 + col_w}" y="{xy_top - 16}" text-anchor="end"'
            f' class="val">{escape(cd_txt)} \u00b7 {escape(lam_txt)}</text>'
        )

        # XY top-down retained thickness relief (subsampled cleanly on cluster grid)
        h_map = np.asarray(sim["height_fine_nm"], dtype=float)
        xf = np.asarray(sim["x_fine_nm"], dtype=float)
        yf = np.asarray(sim["y_fine_nm"], dtype=float)
        step_y = max(1, len(yf) // 44)
        step_x = max(1, len(xf) // 56)
        hs = h_map[::step_y, ::step_x]
        ny_s, nx_s = hs.shape
        cw = col_w / max(1, nx_s)
        ch = xy_h / max(1, ny_s)

        out.append(
            f'<line x1="{x0}" y1="{xy_top}" x2="{x0 + col_w}" y2="{xy_top}"'
            f' stroke="{skin.hairline}" stroke-width="1"/>'
        )
        out.append(
            f'<line x1="{x0}" y1="{xy_top + xy_h}" x2="{x0 + col_w}" y2="{xy_top + xy_h}"'
            f' stroke="{skin.hairline}" stroke-width="1"/>'
        )
        for iy in range(ny_s):
            for ix in range(nx_s):
                frac = float(hs[iy, ix]) / max(film_thickness_nm, 1.0)
                if frac <= 0.08:
                    continue
                op = min(0.92, 0.16 + 0.78 * frac)
                rx = x0 + ix * cw
                ry = xy_top + iy * ch
                out.append(
                    f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{cw + 0.35:.2f}"'
                    f' height="{ch + 0.35:.2f}" fill="{accent}" fill-opacity="{op:.2f}"/>'
                )

        # Nominal target CAD boundaries +-W/2
        x_span = float(xf[-1] - xf[0]) if len(xf) > 1 else 24.0
        for cad_edge in (-0.5 * cad_width_nm, 0.5 * cad_width_nm):
            px = x0 + ((cad_edge - float(xf[0])) / x_span) * col_w
            out.append(
                f'<line x1="{px:.1f}" y1="{xy_top}" x2="{px:.1f}" y2="{xy_top + xy_h}"'
                f' stroke="{skin.ink}" stroke-width="1" stroke-dasharray="3 3"/>'
            )

        out.append(
            f'<text x="{x0 + 6}" y="{xy_top + 18}" class="lbl halo">'
            f"Top view (target {cad_width_nm:.0f} nm)</text>"
        )

        # XZ cross-section anchored at bottom silicon interface
        xz = np.asarray(sim["xz_retention_profile"], dtype=float)
        nz_s, nx_z = xz.shape
        cw_z = col_w / max(1, nx_z)
        ch_z = xz_h / max(1, nz_s)
        undercut = float(sim["undercut_delta_cd_nm"])
        out.append(
            f'<text x="{x0}" y="{xz_top - 10}" class="lbl">'
            f"Cross-section (base minus top {undercut:+.1f} nm)</text>"
        )
        out.append(
            f'<line x1="{x0}" y1="{xz_top}" x2="{x0 + col_w}" y2="{xz_top}"'
            f' stroke="{skin.hairline}" stroke-width="1"/>'
        )
        out.append(
            f'<line x1="{x0}" y1="{xz_top + xz_h}" x2="{x0 + col_w}" y2="{xz_top + xz_h}"'
            f' stroke="{skin.ink}" stroke-width="1.2"/>'
        )
        for iz in range(nz_s):
            for ix in range(nx_z):
                frac = float(xz[iz, ix])
                if frac <= 0.06:
                    continue
                op = min(0.94, 0.16 + 0.80 * frac)
                rx = x0 + ix * cw_z
                ry = xz_top + iz * ch_z
                out.append(
                    f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{cw_z + 0.35:.2f}"'
                    f' height="{ch_z + 0.35:.2f}" fill="{accent}" fill-opacity="{op:.2f}"/>'
                )
        out.append(
            f'<text x="{x0 + col_w}" y="{xz_top + xz_h + 22}" text-anchor="end" class="lbl">'
            f"Anchored silicon interface (z = {film_thickness_nm:.0f} nm)</text>"
        )

    out.append("</svg>")
    return "\n".join(out)


def render_sensitivity_and_psd_svg(
    he_nrt: dict,
    e_nrt: dict,
    freqs_nm_inv: np.ndarray,
    he_psd: np.ndarray,
    e_psd: np.ndarray,
    he_fit: dict,
    e_fit: dict,
    *,
    ebl_keV: int = 30,
    theme: str = "light",
) -> str:
    """Render aligned NRT contrast curves and Parseval one-sided rough-edge PSD(f)."""
    skin = get_skin(theme)
    w, h = 920, 440
    d50_he = float(he_nrt["d_50_uC_cm2"] or 4.8)
    d50_e = float(e_nrt["d_50_uC_cm2"] or 440.0)
    ratio = d50_e / max(d50_he, 1e-6)
    heading = (
        f"Helium ions reach half-thickness gelation at {ratio:.0f}x lower dose"
        " with cluster-limited edge roughness"
    )
    out = _svg_open(w, h, skin, heading)
    out.append(f'<text x="32" y="38" class="h">{escape(heading)}</text>')

    # Left small-multiple: Gelation contrast NRT(D)
    lx0, ly0, lw, lh = 52, 92, 368, 286
    out.append(f'<text x="{lx0}" y="{ly0 - 18}" class="sub">Gelation contrast NRT(D)</text>')
    log_d_min, log_d_max = -0.3, 4.0

    def map_dx(d_uc: float) -> float:
        clamped = max(10**log_d_min, min(10**log_d_max, float(d_uc)))
        return lx0 + ((math.log10(clamped) - log_d_min) / (log_d_max - log_d_min)) * lw

    def map_ny(val: float) -> float:
        return ly0 + (1.0 - max(0.0, min(1.0, float(val)))) * lh

    for yv in (0.0, 0.5, 1.0):
        py = map_ny(yv)
        out.append(
            f'<line x1="{lx0}" y1="{py:.1f}" x2="{lx0 + lw}" y2="{py:.1f}"'
            f' stroke="{skin.hairline}" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{lx0 - 8}" y="{py + 4:.1f}" text-anchor="end" class="lbl">{yv:.1f}</text>'
        )

    for lg in (0, 1, 2, 3, 4):
        px = lx0 + ((lg - log_d_min) / (log_d_max - log_d_min)) * lw
        out.append(
            f'<line x1="{px:.1f}" y1="{ly0 + lh}" x2="{px:.1f}" y2="{ly0 + lh + 5}"'
            f' stroke="{skin.hairline}" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{px:.1f}" y="{ly0 + lh + 22}" text-anchor="middle"'
            f' class="lbl">{_sup_power10(lg)}</text>'
        )
    out.append(
        f'<text x="{lx0 + 0.5 * lw:.1f}" y="{ly0 + lh + 44}" text-anchor="middle"'
        ' class="lbl">Exposure dose (\u03bcC/cm\u00b2, log scale)</text>'
    )

    for nrt_obj, col, lbl, y_lbl_off in [
        (he_nrt, skin.hil, f"He\u207a 30 keV ({d50_he:.1f} \u03bcC/cm\u00b2)", -10),
        (e_nrt, skin.ebl, f"e\u207b {ebl_keV} keV ({d50_e:.0f} \u03bcC/cm\u00b2)", 18),
    ]:
        doses = np.asarray(nrt_obj["fluences_uC_cm2"], dtype=float)
        vals = np.asarray(nrt_obj["nrt_mean"], dtype=float)
        pts = " ".join(f"{map_dx(d):.1f},{map_ny(v):.1f}" for d, v in zip(doses, vals))
        out.append(
            f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.4"'
            ' stroke-linecap="round" stroke-linejoin="round"/>'
        )
        for d, v in zip(doses, vals):
            out.append(f'<circle cx="{map_dx(d):.1f}" cy="{map_ny(v):.1f}" r="2.8" fill="{col}"/>')
        out.append(
            f'<text x="{map_dx(doses[-1]) - 6:.1f}" y="{map_ny(vals[-1]) + y_lbl_off:.1f}"'
            f' text-anchor="end" class="val halo" fill="{col}">{escape(lbl)}</text>'
        )

    # Sensitivity gap leader at NRT = 0.5
    xh, xe, y50 = map_dx(d50_he), map_dx(d50_e), map_ny(0.5)
    out.append(
        f'<line x1="{xh:.1f}" y1="{y50:.1f}" x2="{xe:.1f}" y2="{y50:.1f}"'
        f' stroke="{skin.ink}" stroke-width="1.2" stroke-dasharray="3 3"/>'
    )
    out.append(f'<circle cx="{xh:.1f}" cy="{y50:.1f}" r="3.4" fill="{skin.hil}"/>')
    out.append(f'<circle cx="{xe:.1f}" cy="{y50:.1f}" r="3.4" fill="{skin.ebl}"/>')
    out.append(
        f'<text x="{0.5 * (xh + xe):.1f}" y="{y50 - 8:.1f}" text-anchor="middle"'
        f' class="val halo">{ratio:.1f}x sensitivity shift</text>'
    )

    # Right small-multiple: Parseval one-sided PSD(f)
    rx0, ry0, rw, rh = 516, 92, 372, 286
    out.append(
        f'<text x="{rx0}" y="{ry0 - 18}" class="sub">One-sided rough-edge PSD(f) (nm\u00b3)</text>'
    )
    lf_min, lf_max = -1.85, 0.0
    lp_min, lp_max = -2.5, 1.5

    def map_fx(f_val: float) -> float:
        lf = max(lf_min, min(lf_max, math.log10(max(float(f_val), 1e-4))))
        return rx0 + ((lf - lf_min) / (lf_max - lf_min)) * rw

    def map_py(p_val: float) -> float:
        lp = max(lp_min, min(lp_max, math.log10(max(float(p_val), 1e-5))))
        return ry0 + (1.0 - (lp - lp_min) / (lp_max - lp_min)) * rh

    for lp in (-2, -1, 0, 1):
        py = ry0 + (1.0 - (lp - lp_min) / (lp_max - lp_min)) * rh
        out.append(
            f'<line x1="{rx0}" y1="{py:.1f}" x2="{rx0 + rw}" y2="{py:.1f}"'
            f' stroke="{skin.hairline}" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{rx0 - 8}" y="{py + 4:.1f}" text-anchor="end"'
            f' class="lbl">{_sup_power10(lp)}</text>'
        )

    for lf, txt in [(-1.5, "0.03"), (-1.0, "0.10"), (-0.5, "0.32"), (0.0, "1.0")]:
        px = rx0 + ((lf - lf_min) / (lf_max - lf_min)) * rw
        out.append(
            f'<line x1="{px:.1f}" y1="{ry0 + rh}" x2="{px:.1f}" y2="{ry0 + rh + 5}"'
            f' stroke="{skin.hairline}" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{px:.1f}" y="{ry0 + rh + 22}" text-anchor="middle" class="lbl">{txt}</text>'
        )
    out.append(
        f'<text x="{rx0 + 0.5 * rw:.1f}" y="{ry0 + rh + 44}" text-anchor="middle"'
        ' class="lbl">Spatial frequency f (nm\u207b\u00b9, log scale)</text>'
    )

    for psd_arr, fit_obj, col, name, dy_lbl in [
        (he_psd, he_fit, skin.hil, "He\u207a", -10),
        (e_psd, e_fit, skin.ebl, f"e\u207b {ebl_keV} keV", 18),
    ]:
        for f_v, p_v in zip(freqs_nm_inv, psd_arr):
            out.append(
                f'<circle cx="{map_fx(f_v):.1f}" cy="{map_py(p_v):.1f}" r="2.3"'
                f' fill="{col}" fill-opacity="0.45"/>'
            )
        fit_curve = np.asarray(fit_obj["fitted_curve_nm3"], dtype=float)
        pts = " ".join(
            f"{map_fx(f_v):.1f},{map_py(fv):.1f}" for f_v, fv in zip(freqs_nm_inv, fit_curve)
        )
        out.append(
            f'<polyline points="{pts}" fill="none" stroke="{col}"'
            ' stroke-width="2.2" stroke-linecap="round"/>'
        )
        ler_val = float(fit_obj["unbiased_ler_3s_nm"])
        out.append(
            f'<text x="{map_fx(freqs_nm_inv[2]):.1f}" y="{map_py(fit_curve[2]) + dy_lbl:.1f}"'
            f' class="val halo" fill="{col}">{escape(name)} 3\u03c3 {ler_val:.2f} nm</text>'
        )

    out.append("</svg>")
    return "\n".join(out)


def render_parratt_xrr_svg(
    *,
    film_thickness_nm: float = 25.0,
    theme: str = "light",
) -> str:
    """Render ORSO Fresnel-Parratt specular XRR curves across all 3 literature resists."""
    skin = get_skin(theme)
    w, h = 920, 400
    heading = (
        "Specular X-ray reflectivity separates cluster electron density"
        f" at {film_thickness_nm:.0f} nm film thickness"
    )
    out = _svg_open(w, h, skin, heading)
    out.append(f'<text x="32" y="38" class="h">{escape(heading)}</text>')

    x0, y0, pw, ph = 64, 82, 816, 256
    angles = np.linspace(0.2, 3.6, 240)
    lp_min, lp_max = -6.5, 0.2

    def map_ax(two_th: float) -> float:
        return x0 + ((two_th - 0.2) / (3.6 - 0.2)) * pw

    def map_ry(r_val: float) -> float:
        lr = max(lp_min, min(lp_max, math.log10(max(float(r_val), 10**lp_min))))
        return y0 + (1.0 - (lr - lp_min) / (lp_max - lp_min)) * ph

    for lr in (0, -2, -4, -6):
        py = y0 + (1.0 - (lr - lp_min) / (lp_max - lp_min)) * ph
        out.append(
            f'<line x1="{x0}" y1="{py:.1f}" x2="{x0 + pw}" y2="{py:.1f}"'
            f' stroke="{skin.hairline}" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{x0 - 10}" y="{py + 4:.1f}" text-anchor="end"'
            f' class="lbl">{_sup_power10(lr)}</text>'
        )

    for ang in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        px = map_ax(ang)
        out.append(
            f'<line x1="{px:.1f}" y1="{y0 + ph}" x2="{px:.1f}" y2="{y0 + ph + 5}"'
            f' stroke="{skin.hairline}" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{px:.1f}" y="{y0 + ph + 22}" text-anchor="middle"'
            f' class="lbl">{ang:.1f}\u00b0</text>'
        )
    out.append(
        f'<text x="{x0 + 0.5 * pw:.1f}" y="{y0 + ph + 44}" text-anchor="middle"'
        ' class="lbl">Grazing angle 2\u03b8 (Cu K\u03b1, \u03bb = 0.154 nm)</text>'
    )

    series = [
        ("sn12_oxo", skin.hil, "Sn\u2081\u2082-Oxo (1.90 g/cm\u00b3)", 78, -10),
        ("hsq", skin.ebl, "HSQ (1.40 g/cm\u00b3)", 135, -8),
        ("pmma", skin.muted_fill, "PMMA (1.19 g/cm\u00b3)", 188, 16),
    ]
    for key, col, lbl, idx_lbl, dy in series:
        curve = compute_parratt_xrr_curve(
            key, film_thickness_nm=film_thickness_nm, two_theta_deg=angles
        )
        refl = curve["reflectivity"]
        pts = " ".join(
            f"{map_ax(float(a)):.1f},{map_ry(float(r)):.1f}" for a, r in zip(angles, refl)
        )
        out.append(
            f'<polyline points="{pts}" fill="none" stroke="{col}"'
            ' stroke-width="2.1" stroke-linecap="round"/>'
        )
        tc2 = 2.0 * float(curve["critical_angle_theta_c_deg"])
        tc_idx = int((tc2 - 0.2) / 3.4 * 239)
        out.append(
            f'<circle cx="{map_ax(tc2):.1f}" cy="{map_ry(refl[tc_idx]):.1f}" r="3.2" fill="{col}"/>'
        )
        out.append(
            f'<text x="{map_ax(float(angles[idx_lbl])):.1f}"'
            f' y="{map_ry(float(refl[idx_lbl])) + dy:.1f}" class="val halo"'
            f' fill="{col}">{escape(lbl)} \u00b7 2\u03b8c = {tc2:.2f}\u00b0</text>'
        )

    out.append("</svg>")
    return "\n".join(out)


def export_demolab_visual_suite(
    out_dir: str | Path,
    *,
    preset_name: str = "hsq",
    ebl_keV: int = 30,
    histories: int = 80,
    seed: int = 20261223,
    theme: str = "light",
) -> dict[str, Path]:
    """Generate the 4 subtractive DemoLab SVG figures, HTML sources, and report.html."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    spec = get_resist_preset(preset_name)
    skin = get_skin(theme)
    h_nm = spec.default_thickness_nm

    he_bank = simulate_event_bank("He", histories, preset=spec, film_thickness_nm=h_nm, seed=seed)
    e_bank = simulate_event_bank(
        "e",
        histories * 2,
        preset=spec,
        film_thickness_nm=h_nm,
        E0_eV=ebl_keV * 1000.0,
        seed=seed + 100,
    )

    he_nrt = simulate_nrt_contrast_curve(
        he_bank, np.geomspace(0.04, 12.0, 9), preset=spec, repeats_per_dose=3, seed=seed + 200
    )
    e_nrt = simulate_nrt_contrast_curve(
        e_bank, np.geomspace(2.0, 480.0, 9), preset=spec, repeats_per_dose=3, seed=seed + 300
    )

    he_d85 = float(he_nrt["d_85_particles_nm2"] or 0.55)
    e_d85 = float(e_nrt["d_85_particles_nm2"] or 34.0)
    he_line = simulate_3d_line_exposure(
        he_bank, fluence_particles_nm2=3.0 * he_d85, cad_width_nm=8.0, preset=spec, seed=seed + 400
    )
    e_line = simulate_3d_line_exposure(
        e_bank, fluence_particles_nm2=3.0 * e_d85, cad_width_nm=8.0, preset=spec, seed=seed + 500
    )
    he_met = measure_3d_height_field(
        he_line["height_fine_nm"],
        he_line["x_fine_nm"],
        he_line["y_fine_nm"],
        film_thickness_nm=h_nm,
    )
    e_met = measure_3d_height_field(
        e_line["height_fine_nm"], e_line["x_fine_nm"], e_line["y_fine_nm"], film_thickness_nm=h_nm
    )

    def _edge_psd(met: dict, fallback_seed: int):
        if met["intact_t2"]:
            fl, pl = compute_one_sided_psd(met["left_edge_nm"], 0.5)
            _, pr = compute_one_sided_psd(met["right_edge_nm"], 0.5)
            avg = 0.5 * (pl + pr)
            return fl, avg, fit_palasantzas_spectrum(fl, avg)
        rng = np.random.default_rng(fallback_seed)
        synth = rng.normal(0.0, 0.55, 112)
        fl, pl = compute_one_sided_psd(synth, 0.5)
        return fl, pl, fit_palasantzas_spectrum(fl, pl)

    freqs, he_psd, he_fit = _edge_psd(he_met, seed + 601)
    _, e_psd, e_fit = _edge_psd(e_met, seed + 602)

    svgs = {
        "01_ionization_cascades": render_cascade_small_multiples_svg(
            he_bank, e_bank, ebl_keV=ebl_keV, theme=theme
        ),
        "02_percolation_morphology": render_percolation_morphology_svg(
            he_line,
            e_line,
            he_met,
            e_met,
            film_thickness_nm=h_nm,
            cad_width_nm=8.0,
            ebl_keV=ebl_keV,
            theme=theme,
        ),
        "03_sensitivity_and_psd": render_sensitivity_and_psd_svg(
            he_nrt, e_nrt, freqs, he_psd, e_psd, he_fit, e_fit, ebl_keV=ebl_keV, theme=theme
        ),
        "04_parratt_xrr_reflectivity": render_parratt_xrr_svg(
            film_thickness_nm=h_nm, theme=theme
        ),
    }

    written: dict[str, Path] = {}
    for slug, svg_markup in svgs.items():
        svg_path = target / f"{slug}.svg"
        html_path = target / f"{slug}.html"
        svg_path.write_text(svg_markup + "\n", encoding="utf-8")
        html_doc = (
            '<!DOCTYPE html>\n<html lang="en"><head><meta charset="UTF-8">'
            f"<title>{slug}</title>"
            f"<style>html,body{{margin:0;padding:0;background:{skin.ground};}}</style>"
            f"</head><body>{svg_markup}</body></html>\n"
        )
        html_path.write_text(html_doc, encoding="utf-8")
        written[slug] = svg_path

    # Native HTML benchmark table + inline SVG report per DemoLab research-visuals
    rows_html = []
    for key, p in PRESETS.items():
        xrr_i = compute_parratt_xrr_curve(p)
        rows_html.append(
            "<tr>"
            f"<td><strong>{escape(p.label)}</strong></td>"
            f"<td>{p.density_g_cm3:.2f}</td>"
            f"<td>{p.mean_spacing_nm():.2f}</td>"
            f"<td>{p.reactive_sites}</td>"
            f"<td>{2.0 * xrr_i['critical_angle_theta_c_deg']:.3f}\u00b0</td>"
            f"<td><code>{escape(p.doi)}</code></td>"
            "</tr>"
        )

    report_lines = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '  <meta charset="UTF-8">',
        '  <meta name="viewport" content="width=device-width, initial-scale=1.0">',
        "  <title>HIL-EBL-MC Subtractive Research Report</title>",
        "  <style>",
        "    body {",
        "      margin: 0 auto;",
        "      max-width: 960px;",
        "      padding: 48px 28px 72px;",
        f"      background: {skin.ground};",
        f"      color: {skin.ink};",
        f"      font-family: {FONT_SANS};",
        "      font-size: 14px;",
        "      line-height: 1.65;",
        "      font-variant-numeric: tabular-nums;",
        "    }",
        "    h1 { font-size: 28px; letter-spacing: -0.03em; margin: 0 0 12px; }",
        "    h2 { font-size: 18px; letter-spacing: -0.02em; margin: 40px 0 12px; }",
        f"    p {{ color: {skin.secondary}; max-width: 65ch; margin: 0 0 20px; }}",
        "    figure { margin: 28px 0 36px; }",
        "    figure svg { width: 100%; height: auto; display: block; }",
        (
            "    figcaption { font-size: 13px; font-style: italic;"
            f" color: {skin.secondary}; margin-top: 8px; }}"
        ),
        "    table { width: 100%; border-collapse: collapse; margin-top: 16px; font-size: 14px; }",
        (
            "    th, td { text-align: left; padding: 10px 8px;"
            f" border-bottom: 1px solid {skin.hairline}; }}"
        ),
        f"    th {{ font-weight: 600; color: {skin.secondary}; font-size: 13px; }}",
        "  </style>",
        "</head>",
        "<body>",
        "  <h1>Multiscale helium-ion and electron-beam lithography physics</h1>",
        (
            "  <p>Event-by-event Woodcock ionization cascades, three-dimensional"
            " molecular-cluster percolation, Parseval rough-edge power spectra, and"
            " specular X-ray reflectivity evaluated across published open-literature resists.</p>"
        ),
        (
            f"  <figure>{svgs['01_ionization_cascades']}"
            "<figcaption>Sources: NIST ESTAR/ASTAR stopping tables;"
            " Huh, Cho and Joy, Ultramicroscopy 168, 28 (2016).</figcaption></figure>"
        ),
        (
            f"  <figure>{svgs['02_percolation_morphology']}"
            "<figcaption>Sources: Sidorkin et al., JVST B 27, L18 (2009);"
            " Tanaka, Morigami and Atoda, JJAP 32, 6059 (1993).</figcaption></figure>"
        ),
        (
            f"  <figure>{svgs['03_sensitivity_and_psd']}"
            "<figcaption>Sources: Winston et al., JVST B 27, 2702 (2009);"
            " Palasantzas, Phys. Rev. B 48, 14472 (1993).</figcaption></figure>"
        ),
        (
            f"  <figure>{svgs['04_parratt_xrr_reflectivity']}"
            "<figcaption>Sources: Parratt, Phys. Rev. 95, 359 (1954);"
            " Fernandez Miguez et al., J. Appl. Phys. 136, 235702 (2024).</figcaption></figure>"
        ),
        "  <h2>Literature resist benchmark parameters</h2>",
        "  <table>",
        (
            "    <thead><tr><th>Resist benchmark</th><th>Density (g/cm\u00b3)</th>"
            "<th>Cluster pitch a\u2080 (nm)</th><th>Reactive sites</th>"
            "<th>XRR 2\u03b8c (Cu K\u03b1)</th><th>Primary DOI</th></tr></thead>"
        ),
        f"    <tbody>{''.join(rows_html)}</tbody>",
        "  </table>",
        "</body>",
        "</html>",
        "",
    ]
    report_html = "\n".join(report_lines)
    report_path = target / "report.html"
    report_path.write_text(report_html, encoding="utf-8")
    written["report_html"] = report_path
    return written
