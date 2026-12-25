"""Unit and physical-invariant tests for HIL-EBL-MC clean-room modules."""

from __future__ import annotations

import math

import numpy as np

from hil_ebl_mc import (
    PRESETS,
    StoppingMaterial,
    compute_one_sided_psd,
    compute_parratt_xrr_curve,
    fit_palasantzas_spectrum,
    get_resist_preset,
    measure_3d_height_field,
    palasantzas_psd,
    simulate_3d_line_exposure,
    simulate_event_bank,
    simulate_nrt_contrast_curve,
)


def test_all_literature_presets_and_stopping_laws():
    assert set(PRESETS) == {"hsq", "sn12_oxo", "pmma"}
    si = StoppingMaterial.silicon()
    assert si.electron_transport_cross_section(30000.0) > 0.0

    for key in PRESETS:
        spec = get_resist_preset(key)
        mat = StoppingMaterial.from_preset(spec)
        assert mat.ion_electronic_stopping(30000.0) > mat.ion_nuclear_stopping(30000.0) > 0.0
        assert mat.electron_stopping(30000.0) > 0.0
        assert mat.ion_electronic_stopping(30000.0) > 15.0 * mat.electron_stopping(30000.0)
        assert 0.50 < spec.mean_spacing_nm() < 1.60


def test_woodcock_energy_conservation_and_majorant_invariance():
    for preset in ("hsq", "sn12_oxo", "pmma"):
        he_a = simulate_event_bank("He", 80, preset=preset, seed=202601, majorant_multiplier=1.0)
        he_b = simulate_event_bank("He", 80, preset=preset, seed=202602, majorant_multiplier=2.0)
        e_a = simulate_event_bank("e", 80, preset=preset, seed=202603, majorant_multiplier=1.0)
        assert he_a["max_abs_balance_error_eV"] / 30000.0 <= 1e-10
        assert he_b["max_abs_balance_error_eV"] / 30000.0 <= 1e-10
        assert e_a["max_abs_balance_error_eV"] / 30000.0 <= 1e-10
        assert he_a["mean_film_energy_eV"] > 15.0 * e_a["mean_film_energy_eV"]
        core_a = float(np.mean(np.minimum(he_a["film_totals_eV"], 5000.0) ** 2))
        core_b = float(np.mean(np.minimum(he_b["film_totals_eV"], 5000.0) ** 2))
        assert 0.78 <= (core_b / core_a) <= 1.28


def test_3d_percolation_nrt_and_line_metrology():
    he_bank = simulate_event_bank("He", 40, preset="hsq", seed=202610)
    nrt = simulate_nrt_contrast_curve(
        he_bank, np.geomspace(0.2, 16.0, 6), preset="hsq", slab_width_nm=20.0, repeats_per_dose=2
    )
    assert nrt["nrt_mean"][-1] > nrt["nrt_mean"][0]
    assert nrt["nrt_mean"][-1] > 0.65

    line = simulate_3d_line_exposure(
        he_bank, fluence_particles_nm2=14.0, cad_width_nm=8.0, line_length_nm=68.0, seed=202611
    )
    met = measure_3d_height_field(
        line["height_fine_nm"], line["x_fine_nm"], line["y_fine_nm"], film_thickness_nm=25.0
    )
    assert met["intact_t2"] is True
    assert 4.5 <= met["cd_nm"] <= 18.0
    assert met["ler_3s_nm"] > 0.20


def test_parseval_psd_closure_and_noise_subtraction():
    rng = np.random.default_rng(202620)
    n, pitch = 200, 0.5
    df = 1.0 / (n * pitch)
    freqs = np.fft.rfftfreq(n, d=pitch)[1:]
    true_psd = palasantzas_psd(freqs, psd0_nm3=2.8, xi_nm=3.2, hurst=0.7)

    amps = np.sqrt(true_psd * df * 0.5) * n
    ph = rng.uniform(0.0, 2.0 * math.pi, len(freqs))
    spec = np.zeros(len(freqs) + 1, dtype=np.complex128)
    spec[1:] = amps * (np.cos(ph) + 1j * np.sin(ph))
    edge = np.fft.irfft(spec, n=n)

    f_out, psd_out = compute_one_sided_psd(edge, pitch)
    assert np.allclose(f_out, freqs)
    assert math.isclose(float(np.sum(psd_out) * df), float(np.var(edge, ddof=1)), rel_tol=1e-10)

    noisy_psds = []
    for _ in range(20):
        ph_i = rng.uniform(0.0, 2.0 * math.pi, len(freqs))
        sp_i = np.zeros(len(freqs) + 1, dtype=np.complex128)
        sp_i[1:] = amps * (np.cos(ph_i) + 1j * np.sin(ph_i))
        noisy = np.fft.irfft(sp_i, n=n) + rng.normal(0.0, 0.40, size=n)
        _, p_n = compute_one_sided_psd(noisy, pitch)
        noisy_psds.append(p_n)

    fit = fit_palasantzas_spectrum(freqs, np.mean(noisy_psds, axis=0), subtract_hf_noise=True)
    true_3s = 3.0 * math.sqrt(float(np.sum(true_psd) * df))
    assert fit["biased_ler_3s_nm"] > true_3s + 0.30
    assert abs(fit["unbiased_ler_3s_nm"] - true_3s) < 0.35


def test_parratt_xrr_critical_angle_ordering():
    xrr_pmma = compute_parratt_xrr_curve("pmma")
    xrr_hsq = compute_parratt_xrr_curve("hsq")
    xrr_sn = compute_parratt_xrr_curve("sn12_oxo")
    assert (
        xrr_pmma["critical_angle_theta_c_deg"]
        < xrr_hsq["critical_angle_theta_c_deg"]
        < xrr_sn["critical_angle_theta_c_deg"]
    )
    assert 0.90 < xrr_hsq["reflectivity"][0] <= 1.0


def test_backscatter_energy_accounting_and_no_floating_percolation_islands():
    from scipy.ndimage import label as nd_label

    from hil_ebl_mc.percolation import ReactionParams, _percolate_3d_lattice
    from hil_ebl_mc.transport import EventTransportEngine, StackLayer

    spec = get_resist_preset("hsq")
    layers = [
        StackLayer(0.0, spec.default_thickness_nm, StoppingMaterial.from_preset(spec)),
        StackLayer(
            spec.default_thickness_nm,
            spec.default_thickness_nm + 500000.0,
            StoppingMaterial.silicon(),
        ),
    ]
    engine = EventTransportEngine(layers, "e", E0_eV=30000.0)
    saw_bs = False
    for h in range(40):
        rec = engine.simulate_history(h, primary_seed=20261223)
        assert abs(rec.balance_error_eV) / 30000.0 <= 1e-10
        if rec.termination == "backscattered":
            saw_bs = True
            assert rec.residual_primary_eV == 0.0
            assert rec.escaped_top_eV > 0.0
    assert saw_bs

    rng = np.random.default_rng(42)
    grid = rng.uniform(3.0, 14.0, size=(10, 12, 12))
    perc = _percolate_3d_lattice(grid, 2.0, spec, ReactionParams.from_preset(spec), rng)
    ret = perc["retained_3d"]
    lbl, _ = nd_label(ret, structure=np.ones((3, 3, 3)))
    bot_ids = set(np.unique(lbl[-1])) - {0}
    floating = ret & ~np.isin(lbl, list(bot_ids))
    assert int(floating.sum()) == 0
