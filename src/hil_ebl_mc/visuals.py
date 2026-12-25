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
    """Open a clean subtractive SVG where accent classes are never overridden by `.val`."""
    return [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}"'
            f' width="{width}" height="{height}" role="img" aria-label="{escape(title)}">'
        ),
        "<style>",
        (
            f"  text {{ font-family: {FONT_SANS}; font-variant-numeric: tabular-nums;"
            f" fill: {skin.ink}; }}"
        ),
        "  .h { font-size: 18px; font-weight: 600; letter-spacing: -0.02em; }",
        "  .sub { font-size: 14px; font-weight: 600; }",
        "  .lbl { font-size: 13px; font-weight: 500; }",
        "  .val { font-size: 13px; font-weight: 600; }",
        "  .sm { font-size: 11px; font-weight: 500; }",
        f"  .ink {{ fill: {skin.ink}; }}",
        f"  .sec {{ fill: {skin.secondary}; }}",
        f"  .hil {{ fill: {skin.hil}; }}",
        f"  .ebl {{ fill: {skin.ebl}; }}",
        f"  .mut {{ fill: {skin.muted_fill}; }}",
        (
            f"  .halo {{ paint-order: stroke; stroke: {skin.ground};"
            " stroke-width: 4.5px; stroke-linejoin: round; }"
        ),
        "</style>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{skin.ground}"/>',
    ]


def _sup_power10(exp_int: int) -> str:
    return f'10<tspan dy="-5" font-size="10">{exp_int}</tspan><tspan dy="5">\u200b</tspan>'


def _clip_track_to_depth(trk: np.ndarray, z_max: float, max_pts: int = 240) -> list[tuple]:
    """Clip a 3D primary track to ``z <= z_max`` with exact boundary interpolation."""
    if len(trk) < 2:
        return []
    clipped: list[tuple[float, float]] = []
    for i in range(len(trk)):
        x1 = float(trk[i][0])
        z1 = float(trk[i][2])
        if i == 0:
            if z1 <= z_max:
                clipped.append((x1, z1))
            continue
        x0 = float(trk[i - 1][0])
        z0 = float(trk[i - 1][2])
        in0 = z0 <= z_max
        in1 = z1 <= z_max
        if in0 and in1:
            clipped.append((x1, z1))
        elif in0 and not in1:
            frac = (z_max - z0) / max(z1 - z0, 1e-12)
            clipped.append((x0 + frac * (x1 - x0), z_max))
            break
        elif not in0 and in1:
            frac = (z_max - z0) / min(z1 - z0, -1e-12)
            clipped.append((x0 + frac * (x1 - x0), z_max))
            clipped.append((x1, z1))
    if len(clipped) > max_pts:
        idx = np.linspace(0, len(clipped) - 1, max_pts).round().astype(int)
        clipped = [clipped[k] for k in idx]
    return clipped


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
    out.append(f'<text x="32" y="38" class="h ink">{escape(heading)}</text>')

    top_y = 86
    plot_h = 316
    col_w = 396
    z_max_common = max(80.0, h_film * 3.0)
    cols = [
        (
            32,
            "He\u207a at 30 keV",
            he_bank,
            skin.hil,
            "hil",
            45.0,
            z_max_common,
            f"Silicon backscatter {he_bank['backscatter_fraction'] * 100:.1f}%",
        ),
        (
            492,
            f"e\u207b at {ebl_keV} keV",
            e_bank,
            skin.ebl,
            "ebl",
            45.0,
            z_max_common,
            f"Silicon backscatter {e_bank['backscatter_fraction'] * 100:.1f}%",
        ),
    ]

    for idx, (x0, label, bank, accent, acc_cls, x_max, z_max, bs_text) in enumerate(cols):
        y_int = top_y + (h_film / z_max) * plot_h
        out.append(
            f'<text x="{x0}" y="{top_y - 16}" class="sub {acc_cls}">{escape(label)}</text>'
        )
        out.append(
            f'<text x="{x0 + col_w}" y="{top_y - 16}" text-anchor="end"'
            f' class="lbl sec">{escape(bs_text)}</text>'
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

        for branch in bank.get("se_branches_xz_nm", [])[:140]:
            if len(branch) < 2:
                continue
            pts = " ".join(f"{map_x(float(px)):.1f},{map_z(float(pz)):.1f}" for px, pz in branch)
            out.append(
                f'<polyline points="{pts}" fill="none" stroke="{skin.spur}"'
                ' stroke-width="0.9" stroke-opacity="0.62"/>'
            )

        tracks = bank.get("sample_tracks_nm", [])[:40]
        bs_flags = bank.get("sample_track_backscattered", [False] * len(tracks))
        for trk, is_bs in zip(tracks, bs_flags):
            seg = _clip_track_to_depth(np.asarray(trk, dtype=float), z_max)
            if len(seg) < 2:
                continue
            pts = " ".join(f"{map_x(px):.1f},{map_z(pz):.1f}" for px, pz in seg)
            sw = "1.55" if is_bs else "1.1"
            op = "0.92" if is_bs else "0.52"
            out.append(
                f'<polyline points="{pts}" fill="none" stroke="{accent}" stroke-width="{sw}"'
                f' stroke-opacity="{op}" stroke-linecap="round" stroke-linejoin="round"/>'
            )
        out.append("</g>")

        if idx == 0:
            out.append(
                f'<text x="{x0 + 6}" y="{top_y + 18}" class="lbl sec halo">'
                f"Resist film (0 to {h_film:.0f} nm)</text>"
            )
            out.append(
                f'<text x="{x0 + 6}" y="{y_int + 19:.1f}" class="lbl sec halo">'
                f"Silicon substrate (to {z_max:.0f} nm)</text>"
            )

        for xv, anchor in [(-40.0, "start"), (0.0, "middle"), (40.0, "end")]:
            px = map_x(xv)
            label_x = f"{xv:+.0f} nm" if xv != 0 else "0 nm"
            out.append(
                f'<text x="{px:.1f}" y="{top_y + plot_h + 22}" text-anchor="{anchor}"'
                f' class="lbl sec">{label_x}</text>'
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
    w, h = 920, 500
    he_cd = he_met.get("cd_nm")
    e_cd = e_met.get("cd_nm")
    if he_cd is not None and e_cd is not None:
        heading = (
            f"Three-dimensional percolation resolves {cad_width_nm:.0f} nm target lines"
            f" ({he_cd:.1f} nm He\u207a vs {e_cd:.1f} nm e\u207b)"
        )
    elif he_cd is not None:
        heading = (
            f"Helium ions preserve a continuous {he_cd:.1f} nm line"
            f" while e\u207b breaks at {cad_width_nm:.0f} nm target width"
        )
    else:
        heading = f"Three-dimensional cluster percolation profiles at {cad_width_nm:.0f} nm target"

    out = _svg_open(w, h, skin, heading)
    out.append(f'<text x="32" y="38" class="h ink">{escape(heading)}</text>')

    col_w = 396
    xy_top = 86
    xy_h = 176
    xz_top = 312
    xz_h = 116

    specs = [
        (32, "He\u207a 30 keV", he_sim, he_met, skin.hil, "hil"),
        (492, f"e\u207b {ebl_keV} keV", e_sim, e_met, skin.ebl, "ebl"),
    ]

    for x0, title, sim, met, accent, acc_cls in specs:
        cd_txt = f"CD {met['cd_nm']:.1f} nm" if met.get("cd_nm") is not None else "Line broken"
        lam = float(sim["capillary_collapse_index"])
        lam_txt = f"\u039bcap {lam:.2f}" if math.isfinite(lam) and lam < 99 else "\u039bcap > 1"
        out.append(
            f'<text x="{x0}" y="{xy_top - 16}" class="sub {acc_cls}">{escape(title)}</text>'
        )
        out.append(
            f'<text x="{x0 + col_w}" y="{xy_top - 16}" text-anchor="end"'
            f' class="val ink">{escape(cd_txt)} \u00b7 {escape(lam_txt)}</text>'
        )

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

        # Extracted 50%-thickness left/right edge overlay when intact
        x_span = float(xf[-1] - xf[0]) if len(xf) > 1 else 24.0
        if met.get("intact_t2") and met.get("left_edge_nm") is not None:
            ys_m = np.asarray(met["samples_y_nm"], dtype=float)
            y_span = float(yf[-1] - yf[0]) if len(yf) > 1 else 60.0
            for edge_arr in (met["left_edge_nm"], met["right_edge_nm"]):
                e_pts = " ".join(
                    f"{x0 + ((float(ex) - float(xf[0])) / x_span) * col_w:.1f},"
                    f"{xy_top + ((float(ey) - float(yf[0])) / y_span) * xy_h:.1f}"
                    for ex, ey in zip(edge_arr, ys_m)
                )
                out.append(
                    f'<polyline points="{e_pts}" fill="none" stroke="{skin.ink}"'
                    ' stroke-width="1.15" stroke-opacity="0.82"/>'
                )

        for cad_edge in (-0.5 * cad_width_nm, 0.5 * cad_width_nm):
            px = x0 + ((cad_edge - float(xf[0])) / x_span) * col_w
            out.append(
                f'<line x1="{px:.1f}" y1="{xy_top}" x2="{px:.1f}" y2="{xy_top + xy_h}"'
                f' stroke="{skin.ink}" stroke-width="1" stroke-dasharray="3 3"/>'
            )

        out.append(
            f'<text x="{x0 + 6}" y="{xy_top + 18}" class="lbl sec halo">'
            f"Top view (target {cad_width_nm:.0f} nm)</text>"
        )

        # XZ cross-section anchored at bottom silicon interface
        xz = np.asarray(sim["xz_retention_profile"], dtype=float)
        nz_s, nx_z = xz.shape
        cw_z = col_w / max(1, nx_z)
        ch_z = xz_h / max(1, nz_s)
        undercut = float(sim["undercut_delta_cd_nm"])
        out.append(
            f'<text x="{x0}" y="{xz_top - 10}" class="lbl sec">'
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

        # Uniform lateral axis ticks under XZ panel
        x_lim_half = 0.5 * x_span
        for xv, anchor in [(-10.0, "middle"), (0.0, "middle"), (10.0, "middle")]:
            if abs(xv) > x_lim_half:
                continue
            px = x0 + ((xv - float(xf[0])) / x_span) * col_w
            lbl_x = f"{xv:+.0f} nm" if xv != 0 else "0 nm"
            out.append(
                f'<line x1="{px:.1f}" y1="{xz_top + xz_h}" x2="{px:.1f}"'
                f' y2="{xz_top + xz_h + 4}" stroke="{skin.hairline}" stroke-width="1"/>'
            )
            out.append(
                f'<text x="{px:.1f}" y="{xz_top + xz_h + 20}" text-anchor="{anchor}"'
                f' class="lbl sec">{lbl_x}</text>'
            )
        out.append(
            f'<text x="{x0 + col_w}" y="{xz_top + xz_h + 40}" text-anchor="end" class="lbl sec">'
            f"Anchored silicon interface (z = {film_thickness_nm:.0f} nm)</text>"
        )

    out.append("</svg>")
    return "\n".join(out)


def render_sensitivity_and_psd_svg(
    he_nrt: dict,
    e_nrt: dict,
    freqs_nm_inv: np.ndarray | None,
    he_psd: np.ndarray | None,
    e_psd: np.ndarray | None,
    he_fit: dict | None,
    e_fit: dict | None,
    *,
    ebl_keV: int = 30,
    theme: str = "light",
) -> str:
    """Render aligned NRT contrast curves and Parseval one-sided rough-edge PSD(f)."""
    skin = get_skin(theme)
    w, h = 920, 446
    d50_he = float(he_nrt["d_50_uC_cm2"] or 4.8)
    d50_e = float(e_nrt["d_50_uC_cm2"] or 440.0)
    ratio = d50_e / max(d50_he, 1e-6)
    heading = (
        f"Helium ions reach half-thickness gelation at {ratio:.0f}x lower dose"
        " with cluster-limited edge roughness"
    )
    out = _svg_open(w, h, skin, heading)
    out.append(f'<text x="32" y="38" class="h ink">{escape(heading)}</text>')

    # Left small-multiple: Gelation contrast NRT(D)
    lx0, ly0, lw, lh = 54, 96, 366, 282
    out.append(f'<text x="{lx0}" y="{ly0 - 20}" class="sub ink">Gelation contrast NRT(D)</text>')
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
            f'<text x="{lx0 - 8}" y="{py + 4:.1f}" text-anchor="end"'
            f' class="lbl sec">{yv:.1f}</text>'
        )

    for lg in (0, 1, 2, 3, 4):
        px = lx0 + ((lg - log_d_min) / (log_d_max - log_d_min)) * lw
        out.append(
            f'<line x1="{px:.1f}" y1="{ly0 + lh}" x2="{px:.1f}" y2="{ly0 + lh + 5}"'
            f' stroke="{skin.hairline}" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{px:.1f}" y="{ly0 + lh + 22}" text-anchor="middle"'
            f' class="lbl sec">{_sup_power10(lg)}</text>'
        )
    out.append(
        f'<text x="{lx0 + 0.5 * lw:.1f}" y="{ly0 + lh + 44}" text-anchor="middle"'
        ' class="lbl sec">Exposure dose (\u03bcC/cm\u00b2, log scale)</text>'
    )

    for nrt_obj, col, acc_cls, lbl, anchor_x, anchor_y, t_anchor in [
        (
            he_nrt,
            skin.hil,
            "hil",
            f"He\u207a 30 keV ({d50_he:.1f} \u03bcC/cm\u00b2)",
            min(lx0 + lw - 10, map_dx(d50_he) + 18),
            map_ny(0.76),
            "start",
        ),
        (
            e_nrt,
            skin.ebl,
            "ebl",
            f"e\u207b {ebl_keV} keV ({d50_e:.0f} \u03bcC/cm\u00b2)",
            max(lx0 + 140, map_dx(d50_e) - 16),
            map_ny(0.24),
            "end",
        ),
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
            f'<text x="{anchor_x:.1f}" y="{anchor_y:.1f}"'
            f' text-anchor="{t_anchor}" class="val {acc_cls} halo">{escape(lbl)}</text>'
        )

    # Sensitivity gap leader at NRT = 0.5
    xh, xe, y50 = map_dx(d50_he), map_dx(d50_e), map_ny(0.5)
    out.append(
        f'<line x1="{xh:.1f}" y1="{y50:.1f}" x2="{xe:.1f}" y2="{y50:.1f}"'
        f' stroke="{skin.ink}" stroke-width="1.2" stroke-dasharray="3 3"/>'
    )
    out.append(f'<circle cx="{xh:.1f}" cy="{y50:.1f}" r="3.6" fill="{skin.hil}"/>')
    out.append(f'<circle cx="{xe:.1f}" cy="{y50:.1f}" r="3.6" fill="{skin.ebl}"/>')
    out.append(
        f'<text x="{0.5 * (xh + xe):.1f}" y="{y50 - 9:.1f}" text-anchor="middle"'
        f' class="val ink halo">{ratio:.1f}x sensitivity shift</text>'
    )

    # Right small-multiple: Parseval one-sided PSD(f) with dynamic unclipped y-range
    rx0, ry0, rw, rh = 516, 96, 372, 282
    out.append(
        f'<text x="{rx0}" y="{ry0 - 20}" class="sub ink">'
        "One-sided rough-edge PSD(f) (nm\u00b3)</text>"
    )

    series_psd = [
        (he_psd, he_fit, skin.hil, "hil", "He\u207a"),
        (e_psd, e_fit, skin.ebl, "ebl", f"e\u207b {ebl_keV} keV"),
    ]
    valid_vals = []
    for psd_arr, fit_obj, _, _, _ in series_psd:
        if psd_arr is not None:
            pos = np.asarray(psd_arr, dtype=float)
            pos = pos[pos > 0]
            if len(pos):
                valid_vals.extend(np.log10(pos).tolist())
        if fit_obj is not None:
            fc = np.asarray(fit_obj["fitted_curve_nm3"], dtype=float)
            fc = fc[fc > 0]
            if len(fc):
                valid_vals.extend(np.log10(fc).tolist())

    if valid_vals and freqs_nm_inv is not None and len(freqs_nm_inv) > 1:
        lp_min = max(-4.5, float(math.floor(min(valid_vals)) - 0.25))
        lp_max = min(3.0, float(math.ceil(max(valid_vals)) + 0.25))
        if lp_max - lp_min < 2.0:
            lp_min -= 1.0
        lf_min = float(math.log10(max(float(freqs_nm_inv[0]) * 0.9, 1e-3)))
        lf_max = float(math.log10(max(float(freqs_nm_inv[-1]) * 1.05, 1.0)))

        def map_fx(f_val: float) -> float:
            lf = max(lf_min, min(lf_max, math.log10(max(float(f_val), 1e-4))))
            return rx0 + ((lf - lf_min) / (lf_max - lf_min)) * rw

        def map_py(p_val: float) -> float:
            lp = max(lp_min, min(lp_max, math.log10(max(float(p_val), 10**lp_min))))
            return ry0 + (1.0 - (lp - lp_min) / (lp_max - lp_min)) * rh

        for lp in range(int(math.ceil(lp_min)), int(math.floor(lp_max)) + 1):
            py = ry0 + (1.0 - (lp - lp_min) / (lp_max - lp_min)) * rh
            out.append(
                f'<line x1="{rx0}" y1="{py:.1f}" x2="{rx0 + rw}" y2="{py:.1f}"'
                f' stroke="{skin.hairline}" stroke-width="1"/>'
            )
            out.append(
                f'<text x="{rx0 - 8}" y="{py + 4:.1f}" text-anchor="end"'
                f' class="lbl sec">{_sup_power10(lp)}</text>'
            )

        for f_tick, txt in [
            (0.02, "0.02"),
            (0.05, "0.05"),
            (0.1, "0.10"),
            (0.2, "0.20"),
            (0.5, "0.50"),
            (1.0, "1.0"),
        ]:
            lf_t = math.log10(f_tick)
            if lf_min - 0.02 <= lf_t <= lf_max + 0.02:
                px = map_fx(f_tick)
                out.append(
                    f'<line x1="{px:.1f}" y1="{ry0 + rh}" x2="{px:.1f}" y2="{ry0 + rh + 5}"'
                    f' stroke="{skin.hairline}" stroke-width="1"/>'
                )
                out.append(
                    f'<text x="{px:.1f}" y="{ry0 + rh + 22}" text-anchor="middle"'
                    f' class="lbl sec">{txt}</text>'
                )
        out.append(
            f'<text x="{rx0 + 0.5 * rw:.1f}" y="{ry0 + rh + 44}" text-anchor="middle"'
            ' class="lbl sec">Spatial frequency f (nm\u207b\u00b9, log scale)</text>'
        )

        # Plot raw PSD points, Palasantzas fits, and non-overlapping right-aligned labels
        label_positions: list[tuple[float, float, str, str]] = []
        for psd_arr, fit_obj, col, acc_cls, name in series_psd:
            if psd_arr is None or fit_obj is None:
                continue
            for f_v, p_v in zip(freqs_nm_inv, psd_arr):
                if float(p_v) > 0:
                    out.append(
                        f'<circle cx="{map_fx(f_v):.1f}" cy="{map_py(p_v):.1f}" r="2.2"'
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
            anchor_idx = min(3, len(fit_curve) - 1)
            ly_est = map_py(float(fit_curve[anchor_idx]))
            label_positions.append(
                (
                    ly_est,
                    map_fx(float(freqs_nm_inv[anchor_idx])),
                    acc_cls,
                    f"{name} 3\u03c3 {ler_val:.2f} nm",
                )
            )

        # Enforce vertical separation in clean right-side negative space
        label_positions.sort(key=lambda item: item[0])
        if len(label_positions) == 2:
            y0_l, x0_l, c0_l, t0_l = label_positions[0]
            y1_l, x1_l, c1_l, t1_l = label_positions[1]
            y0_l = max(ry0 + 22, min(ry0 + 58, y0_l - 20))
            y1_l = max(y0_l + 32, min(ry0 + 108, y1_l - 8))
            label_positions = [(y0_l, x0_l, c0_l, t0_l), (y1_l, x1_l, c1_l, t1_l)]

        for ly_l, _, acc_cls, txt_l in label_positions:
            out.append(
                f'<text x="{rx0 + rw - 6:.1f}" y="{ly_l:.1f}" text-anchor="end"'
                f' class="val {acc_cls} halo">{escape(txt_l)}</text>'
            )

        missing_names = [
            name
            for psd_arr, fit_obj, _, _, name in series_psd
            if psd_arr is None or fit_obj is None
        ]
        if missing_names:
            note = f"No intact T2 edge: {', '.join(missing_names)}"
            out.append(
                f'<text x="{rx0 + 0.5 * rw:.1f}" y="{ry0 + rh - 14:.1f}" text-anchor="middle"'
                f' class="lbl sec halo">{escape(note)}</text>'
            )
    else:
        out.append(
            f'<line x1="{rx0}" y1="{ry0}" x2="{rx0 + rw}" y2="{ry0}"'
            f' stroke="{skin.hairline}" stroke-width="1"/>'
        )
        out.append(
            f'<line x1="{rx0}" y1="{ry0 + rh}" x2="{rx0 + rw}" y2="{ry0 + rh}"'
            f' stroke="{skin.hairline}" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{rx0 + 0.5 * rw:.1f}" y="{ry0 + 0.5 * rh:.1f}" text-anchor="middle"'
            ' class="lbl sec">Line broken (no intact T2 edge for PSD)</text>'
        )

    out.append("</svg>")
    return "\n".join(out)


def render_parratt_xrr_svg(
    *,
    film_thickness_nm: float = 25.0,
    theme: str = "light",
) -> str:
    """Render ORSO Fresnel-Parratt specular XRR curves with critical-angle zoom inset."""
    skin = get_skin(theme)
    w, h = 920, 412
    heading = (
        "Specular X-ray reflectivity separates cluster electron density"
        f" at {film_thickness_nm:.0f} nm film thickness"
    )
    out = _svg_open(w, h, skin, heading)
    out.append(f'<text x="32" y="38" class="h ink">{escape(heading)}</text>')

    x0, y0, pw, ph = 64, 82, 816, 266
    angles = np.linspace(0.2, 3.6, 280)
    lp_min, lp_max = -7.2, 0.2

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
            f' class="lbl sec">{_sup_power10(lr)}</text>'
        )

    for ang in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        px = map_ax(ang)
        out.append(
            f'<line x1="{px:.1f}" y1="{y0 + ph}" x2="{px:.1f}" y2="{y0 + ph + 5}"'
            f' stroke="{skin.hairline}" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{px:.1f}" y="{y0 + ph + 22}" text-anchor="middle"'
            f' class="lbl sec">{ang:.1f}\u00b0</text>'
        )
    out.append(
        f'<text x="{x0 + 0.5 * pw:.1f}" y="{y0 + ph + 46}" text-anchor="middle"'
        ' class="lbl sec">Grazing angle 2\u03b8 (Cu K\u03b1, \u03bb = 0.154 nm)</text>'
    )

    series = [
        ("sn12_oxo", skin.hil, "hil", "Sn\u2081\u2082-Oxo (1.90 g/cm\u00b3)"),
        ("hsq", skin.ebl, "ebl", "HSQ (1.40 g/cm\u00b3)"),
        ("pmma", skin.muted_fill, "mut", "PMMA (1.19 g/cm\u00b3)"),
    ]
    curves_data = {}
    for key, col, acc_cls, lbl in series:
        curve = compute_parratt_xrr_curve(
            key, film_thickness_nm=film_thickness_nm, two_theta_deg=angles
        )
        curves_data[key] = curve
        refl = curve["reflectivity"]
        pts = " ".join(
            f"{map_ax(float(a)):.1f},{map_ry(float(r)):.1f}" for a, r in zip(angles, refl)
        )
        out.append(
            f'<polyline points="{pts}" fill="none" stroke="{col}"'
            ' stroke-width="2.1" stroke-linecap="round"/>'
        )
        tc2 = 2.0 * float(curve["critical_angle_theta_c_deg"])
        tc_idx = int(np.argmin(np.abs(angles - tc2)))
        out.append(
            f'<circle cx="{map_ax(tc2):.1f}" cy="{map_ry(refl[tc_idx]):.1f}" r="3.0" fill="{col}"/>'
        )

    # Non-overlapping direct labels strictly inside canvas bounds & clear of zoom inset
    label_specs = [
        ("sn12_oxo", "hil", 1.44, 1.06, -42, "start", "Sn\u2081\u2082-Oxo (1.90 g/cm\u00b3)"),
        ("hsq", "ebl", 2.12, 2.38, -28, "start", "HSQ (1.40 g/cm\u00b3)"),
        ("pmma", "mut", 2.86, 3.56, -42, "end", "PMMA (1.19 g/cm\u00b3)"),
    ]
    for key, acc_cls, a_pt, a_tx, dy_tx, anchor, base_lbl in label_specs:
        curve = curves_data[key]
        tc2 = 2.0 * float(curve["critical_angle_theta_c_deg"])
        pt_idx = int(np.argmin(np.abs(angles - a_pt)))
        px_pt = map_ax(float(angles[pt_idx]))
        py_pt = map_ry(float(curve["reflectivity"][pt_idx]))
        tx = min(x0 + pw - 8, map_ax(a_tx))
        ty = max(y0 + 18, py_pt + dy_tx)
        out.append(
            f'<line x1="{px_pt:.1f}" y1="{py_pt:.1f}" x2="{tx:.1f}" y2="{ty + 4:.1f}"'
            f' stroke="{skin.hairline}" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}"'
            f' class="val {acc_cls} halo">{escape(base_lbl)}'
            f" \u00b7 2\u03b8c = {tc2:.2f}\u00b0</text>"
        )

    # Clean critical-angle zoom inset in upper-right negative space
    ix0, iy0, iw, ih = 594, 92, 268, 108
    out.append(
        f'<rect x="{ix0}" y="{iy0}" width="{iw}" height="{ih}"'
        f' fill="{skin.ground}" stroke="{skin.hairline}" stroke-width="1"/>'
    )
    out.append(
        f'<text x="{ix0 + 8}" y="{iy0 + 15}" class="sm sec">'
        "Critical-angle shoulder (0.22\u00b0\u20130.65\u00b0)</text>"
    )
    in_a_min, in_a_max = 0.22, 0.65
    in_r_min, in_r_max = -2.2, 0.1
    zoom_angles = np.linspace(in_a_min, in_a_max, 140)
    z_pad_t, z_pad_b, z_pad_l, z_pad_r = 24, 20, 12, 12
    zw = iw - z_pad_l - z_pad_r
    zh = ih - z_pad_t - z_pad_b

    def map_ix(a_v: float) -> float:
        return ix0 + z_pad_l + ((a_v - in_a_min) / (in_a_max - in_a_min)) * zw

    def map_iy(r_v: float) -> float:
        lr = max(in_r_min, min(in_r_max, math.log10(max(float(r_v), 10**in_r_min))))
        return iy0 + z_pad_t + (1.0 - (lr - in_r_min) / (in_r_max - in_r_min)) * zh

    for key, col, _, _ in series:
        zc = compute_parratt_xrr_curve(
            key, film_thickness_nm=film_thickness_nm, two_theta_deg=zoom_angles
        )
        pts_z = " ".join(
            f"{map_ix(float(a)):.1f},{map_iy(float(r)):.1f}"
            for a, r in zip(zoom_angles, zc["reflectivity"])
        )
        out.append(
            f'<polyline points="{pts_z}" fill="none" stroke="{col}"'
            ' stroke-width="1.65" stroke-linecap="round"/>'
        )
        tc2 = 2.0 * float(zc["critical_angle_theta_c_deg"])
        tx = map_ix(tc2)
        out.append(
            f'<line x1="{tx:.1f}" y1="{iy0 + z_pad_t}" x2="{tx:.1f}" y2="{iy0 + z_pad_t + zh}"'
            f' stroke="{col}" stroke-width="0.9" stroke-dasharray="2 2"/>'
        )

    for a_t in (0.3, 0.4, 0.5, 0.6):
        out.append(
            f'<text x="{map_ix(a_t):.1f}" y="{iy0 + ih - 6}" text-anchor="middle"'
            f' class="sm sec">{a_t:.1f}\u00b0</text>'
        )

    out.append("</svg>")
    return "\n".join(out)


def export_demolab_visual_suite(
    out_dir: str | Path,
    *,
    preset_name: str = "hsq",
    ebl_keV: int = 30,
    cad_width_nm: float = 8.0,
    histories: int = 80,
    seed: int = 20261223,
    theme: str = "light",
    precomputed: dict | None = None,
) -> dict[str, Path]:
    """Generate the 4 subtractive DemoLab SVG figures, HTML sources, and report.html."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    spec = get_resist_preset(preset_name)
    skin = get_skin(theme)
    h_nm = spec.default_thickness_nm

    if precomputed is not None:
        he_bank = precomputed["he_bank"]
        e_bank = precomputed["e_bank"]
        he_nrt = precomputed["he_nrt"]
        e_nrt = precomputed["e_nrt"]
        he_line = precomputed["he_line"]
        e_line = precomputed["e_line"]
        he_met = precomputed["he_met"]
        e_met = precomputed["e_met"]
        freqs = precomputed["freqs"]
        he_psd = precomputed["he_psd"]
        he_fit = precomputed["he_fit"]
        e_psd = precomputed["e_psd"]
        e_fit = precomputed["e_fit"]
        h_nm = float(he_bank["film_thickness_nm"])
    else:
        he_bank = simulate_event_bank(
            "He",
            histories,
            preset=spec,
            film_thickness_nm=h_nm,
            seed=seed,
            record_full_stack=True,
        )
        e_bank = simulate_event_bank(
            "e",
            histories * 2,
            preset=spec,
            film_thickness_nm=h_nm,
            E0_eV=ebl_keV * 1000.0,
            seed=seed + 100,
            record_full_stack=True,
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
            he_bank,
            fluence_particles_nm2=3.0 * he_d85,
            cad_width_nm=cad_width_nm,
            preset=spec,
            seed=seed + 400,
        )
        e_line = simulate_3d_line_exposure(
            e_bank,
            fluence_particles_nm2=3.0 * e_d85,
            cad_width_nm=cad_width_nm,
            preset=spec,
            seed=seed + 500,
        )
        he_met = measure_3d_height_field(
            he_line["height_fine_nm"],
            he_line["x_fine_nm"],
            he_line["y_fine_nm"],
            film_thickness_nm=h_nm,
            assoc_width_nm=max(6.0, cad_width_nm + 4.0),
        )
        e_met = measure_3d_height_field(
            e_line["height_fine_nm"],
            e_line["x_fine_nm"],
            e_line["y_fine_nm"],
            film_thickness_nm=h_nm,
            assoc_width_nm=max(6.0, cad_width_nm + 4.0),
        )

        def _edge_psd_real(met: dict):
            if not met["intact_t2"]:
                return None, None, None
            fl, pl = compute_one_sided_psd(met["left_edge_nm"], 0.5)
            _, pr = compute_one_sided_psd(met["right_edge_nm"], 0.5)
            avg = 0.5 * (pl + pr)
            return fl, avg, fit_palasantzas_spectrum(fl, avg)

        f_h, he_psd, he_fit = _edge_psd_real(he_met)
        f_e, e_psd, e_fit = _edge_psd_real(e_met)
        freqs = f_h if f_h is not None else f_e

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
            cad_width_nm=cad_width_nm,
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

    rows_html = []
    for _, p in PRESETS.items():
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
    report_path = target / "report.html"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    written["report_html"] = report_path
    return written
