"""Tests for the google-gemini/demolab subtractive research-visuals engine."""

from __future__ import annotations

from pathlib import Path

from hil_ebl_mc import DEMOLAB_SKINS, export_demolab_visual_suite, render_parratt_xrr_svg


def test_demolab_skins_and_parratt_svg_grammar():
    assert DEMOLAB_SKINS["light"].ground == "#FFFFFF"
    assert DEMOLAB_SKINS["dark"].ground == "#0B0D11"

    for theme, expected_bg in [("light", "#FFFFFF"), ("dark", "#0B0D11")]:
        svg = render_parratt_xrr_svg(film_thickness_nm=25.0, theme=theme)
        assert svg.startswith("<svg ")
        assert f'fill="{expected_bg}"' in svg
        assert "paint-order: stroke" in svg
        assert "tabular-nums" in svg
        assert "<linearGradient" not in svg
        assert "<radialGradient" not in svg
        assert "\u2014" not in svg


def test_export_demolab_visual_suite_end_to_end(tmp_path: Path):
    written = export_demolab_visual_suite(
        tmp_path,
        preset_name="hsq",
        ebl_keV=30,
        histories=24,
        seed=20261224,
        theme="light",
    )
    expected_keys = {
        "01_ionization_cascades",
        "02_percolation_morphology",
        "03_sensitivity_and_psd",
        "04_parratt_xrr_reflectivity",
        "report_html",
    }
    assert set(written) == expected_keys
    for key, path in written.items():
        assert path.is_file(), f"Missing exported visual {key}: {path}"
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text
        if path.suffix == ".svg":
            assert 'fill="#FFFFFF"' in text
            # Ensure .val/.sub do not hardcode fill and override accent classes
            assert ".val { font-size: 13px; font-weight: 600; fill:" not in text
        else:
            assert "<table>" in text and "Sources:" in text

    casc_svg = written["01_ionization_cascades"].read_text(encoding="utf-8")
    # Ensure clip-path tracks are present and penetrate well beyond resist bottom (z=25 nm -> y~191)
    assert "clip-cascade-0" in casc_svg
    assert ",402.0" in casc_svg
