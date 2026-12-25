"""Parseval-exact one-sided PSD, Palasantzas unbiased LER & analytical ORSO Parratt XRR."""

from __future__ import annotations

import math

import numpy as np

try:
    from scipy.ndimage import binary_fill_holes, gaussian_filter1d, label
    from scipy.optimize import least_squares
except ImportError:  # pragma: no cover - pure NumPy fallback for minimal environments
    from collections import deque
    from types import SimpleNamespace

    def gaussian_filter1d(arr: np.ndarray, sigma: float, mode: str = "nearest") -> np.ndarray:
        x = np.asarray(arr, dtype=float)
        if sigma <= 1e-6:
            return x.copy()
        rad = max(1, int(math.ceil(3.5 * sigma)))
        k = np.arange(-rad, rad + 1, dtype=float)
        w = np.exp(-0.5 * (k / sigma) ** 2)
        w /= w.sum()
        pad_mode = "wrap" if mode == "wrap" else "edge"
        return np.convolve(np.pad(x, (rad, rad), mode=pad_mode), w, mode="valid")

    def label(mask: np.ndarray, structure: np.ndarray | None = None) -> tuple[np.ndarray, int]:
        m = np.asarray(mask, dtype=bool)
        h, w = m.shape
        out = np.zeros((h, w), dtype=np.int32)
        eight = structure is not None and int(np.sum(structure)) == 9
        nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        if eight:
            nbrs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        cid = 0
        for r in range(h):
            for c in range(w):
                if m[r, c] and out[r, c] == 0:
                    cid += 1
                    out[r, c] = cid
                    q = deque([(r, c)])
                    while q:
                        cr, cc = q.popleft()
                        for dr, dc in nbrs:
                            nr, nc = cr + dr, cc + dc
                            if 0 <= nr < h and 0 <= nc < w and m[nr, nc] and out[nr, nc] == 0:
                                out[nr, nc] = cid
                                q.append((nr, nc))
        return out, cid

    def binary_fill_holes(mask: np.ndarray, structure: np.ndarray | None = None) -> np.ndarray:
        m = np.asarray(mask, dtype=bool)
        inv = ~m
        bg_labels, _ = label(inv, structure=None)
        border_ids = (
            set(bg_labels[0, :].tolist())
            | set(bg_labels[-1, :].tolist())
            | set(bg_labels[:, 0].tolist())
            | set(bg_labels[:, -1].tolist())
        ) - {0}
        ext_bg = np.isin(bg_labels, list(border_ids))
        return ~ext_bg

    def least_squares(fun, x0, bounds=(-np.inf, np.inf), max_nfev: int = 800):
        lb = np.asarray(bounds[0], dtype=float)
        ub = np.asarray(bounds[1], dtype=float)
        x = np.clip(np.asarray(x0, dtype=float), lb, ub)
        r = np.asarray(fun(x), dtype=float)
        cost = float(np.dot(r, r))
        lam = 1e-2
        eps = 1e-5
        n = len(x)
        nfev = 1
        for _ in range(80):
            if nfev >= max_nfev:
                break
            jac = np.zeros((len(r), n), dtype=float)
            for j in range(n):
                step = eps * max(1.0, abs(x[j]))
                xp = x.copy()
                xp[j] = min(ub[j], xp[j] + step)
                if abs(xp[j] - x[j]) < 1e-12:
                    xp[j] = max(lb[j], x[j] - step)
                rp = np.asarray(fun(xp), dtype=float)
                nfev += 1
                jac[:, j] = (rp - r) / (xp[j] - x[j])
            jtj = jac.T @ jac + lam * np.eye(n)
            g = jac.T @ r
            try:
                dx = -np.linalg.solve(jtj, g)
            except np.linalg.LinAlgError:
                break
            cand = np.clip(x + dx, lb, ub)
            rc = np.asarray(fun(cand), dtype=float)
            nfev += 1
            cc = float(np.dot(rc, rc))
            if cc < cost:
                if abs(cost - cc) <= 1e-9 * max(1.0, cost):
                    x = cand
                    break
                x, r, cost = cand, rc, cc
                lam = max(1e-6, lam * 0.35)
            else:
                lam = min(1e6, lam * 4.0)
        return SimpleNamespace(x=x)

from .materials import NA_AVOGADRO, ResistPreset, get_resist_preset

_TRAPZ = getattr(np, "trapezoid", getattr(np, "trapz", None))


def _runs_per_row(mask: np.ndarray) -> np.ndarray:
    return np.count_nonzero(mask & ~np.pad(mask[:, :-1], ((0, 0), (1, 0))), axis=1)


def _spanning_component(mask: np.ndarray, x: np.ndarray, assoc_half_width_nm: float):
    regions, _ = label(mask)
    ids = (set(regions[0]) & set(regions[-1])) - {0}
    band = set(regions[:, np.abs(x) <= assoc_half_width_nm].ravel())
    ids &= band
    return len(ids), (regions == next(iter(ids)) if len(ids) == 1 else None)


def measure_3d_height_field(
    height_nm: np.ndarray,
    x_nm: np.ndarray,
    y_nm: np.ndarray,
    *,
    film_thickness_nm: float = 25.0,
    height_fraction_threshold: float = 0.50,
    assoc_width_nm: float = 10.0,
    length_nm: float = 56.0,
    pitch_nm: float = 0.5,
) -> dict:
    """Extract left/right spanning edges x_L(y), x_R(y) from a 3D developed height map."""
    h_thresh = film_thickness_nm * height_fraction_threshold
    n_samples = int(round(length_nm / pitch_nm))
    samples_y = -0.5 * length_nm + (np.arange(n_samples) + 0.5) * pitch_nm

    win = (y_nm >= -0.5 * length_nm) & (y_nm <= 0.5 * length_nm)
    native = height_nm[win] >= h_thresh
    assoc_hw = max(2.5, 0.75 * assoc_width_nm)
    count, selected = _spanning_component(native, x_nm, assoc_hw)

    base = {
        "intact_t2": False,
        "spanning_count": int(count),
        "failure_reason": "no_unique_spanning",
        "cd_nm": None,
        "ler_3s_nm": None,
        "lwr_3s_nm": None,
        "min_width_nm": None,
        "samples_y_nm": samples_y,
        "left_edge_nm": None,
        "right_edge_nm": None,
    }
    if selected is None:
        return base

    void = binary_fill_holes(selected, structure=np.ones((3, 3))) & ~native
    _, n_holes = label(void, structure=np.ones((3, 3)))
    censored = bool(selected[:, [0, -1]].any())
    multi_run = float(np.mean(_runs_per_row(selected) != 1))
    if censored or n_holes > 0 or multi_run > 0.0:
        base["failure_reason"] = (
            "boundary_censored"
            if censored
            else "enclosed_voids"
            if n_holes > 0
            else "multi_run_branching"
        )
        return base

    hi = np.clip(np.searchsorted(y_nm, samples_y, side="right"), 1, len(y_nm) - 1)
    frac = (samples_y - y_nm[hi - 1]) / (y_nm[hi] - y_nm[hi - 1])
    interp_h = height_nm[hi - 1] * (1.0 - frac[:, None]) + height_nm[hi] * frac[:, None]

    scount, chosen = _spanning_component(interp_h >= h_thresh, x_nm, assoc_hw)
    if scount != 1 or chosen[:, [0, -1]].any() or np.any(_runs_per_row(chosen) != 1):
        base["failure_reason"] = "sampled_profile_invalid"
        return base

    left_idx = np.argmax(chosen, axis=1)
    right_idx = len(x_nm) - 1 - np.argmax(chosen[:, ::-1], axis=1)
    row_i = np.arange(n_samples)

    denom_l = interp_h[row_i, left_idx] - interp_h[row_i, left_idx - 1]
    x_left = x_nm[left_idx - 1] + np.where(
        np.abs(denom_l) > 1e-12,
        (h_thresh - interp_h[row_i, left_idx - 1]) / denom_l,
        0.5,
    ) * (x_nm[left_idx] - x_nm[left_idx - 1])

    denom_r = interp_h[row_i, right_idx + 1] - interp_h[row_i, right_idx]
    x_right = x_nm[right_idx] + np.where(
        np.abs(denom_r) > 1e-12,
        (h_thresh - interp_h[row_i, right_idx]) / denom_r,
        0.5,
    ) * (x_nm[right_idx + 1] - x_nm[right_idx])

    widths = x_right - x_left
    ler_left_3s = 3.0 * float(np.std(x_left, ddof=1))
    ler_right_3s = 3.0 * float(np.std(x_right, ddof=1))

    base.update(
        intact_t2=True,
        failure_reason=None,
        cd_nm=float(np.mean(widths)),
        ler_3s_nm=0.5 * (ler_left_3s + ler_right_3s),
        lwr_3s_nm=3.0 * float(np.std(widths, ddof=1)),
        min_width_nm=float(np.min(widths)),
        left_edge_nm=x_left,
        right_edge_nm=x_right,
    )
    return base


def compute_one_sided_psd(edge_nm: np.ndarray, pitch_nm: float) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(freq_nm_inv, psd_nm3)`` satisfying exact Parseval variance closure."""
    edge = np.asarray(edge_nm, dtype=float)
    n = len(edge)
    if n < 8:
        raise ValueError("Need at least 8 edge points for spectral decomposition")
    residual = edge - np.mean(edge)
    fft_vals = np.fft.rfft(residual)
    freqs = np.fft.rfftfreq(n, d=pitch_nm)

    power = (np.abs(fft_vals[1:]) ** 2) * (pitch_nm / (n - 1.0))
    multiplicity = np.full(len(power), 2.0, dtype=float)
    if n % 2 == 0:
        multiplicity[-1] = 1.0
    return freqs[1:], power * multiplicity


def palasantzas_psd(
    freq_nm_inv: np.ndarray, psd0_nm3: float, xi_nm: float, hurst: float
) -> np.ndarray:
    """Analytical Palasantzas (Phys. Rev. B 48, 14472, 1993) 1D rough-edge PSD(f)."""
    return psd0_nm3 / np.power(1.0 + (2.0 * math.pi * freq_nm_inv * xi_nm) ** 2, hurst + 0.5)


def fit_palasantzas_spectrum(
    freq_nm_inv: np.ndarray,
    mean_psd_nm3: np.ndarray,
    *,
    subtract_hf_noise: bool = True,
) -> dict:
    """Fit Palasantzas PSD(0), xi, H, and subtract high-frequency white noise floor."""
    f = np.asarray(freq_nm_inv, dtype=float)
    p = np.asarray(mean_psd_nm3, dtype=float)
    df = float(f[1] - f[0]) if len(f) > 1 else float(f[0])

    total_var = float(np.sum(p) * df)
    biased_3s = 3.0 * math.sqrt(max(0.0, total_var))

    hf_mask = f >= 0.72 * float(f[-1])
    noise_floor = float(np.median(p[hf_mask])) if (subtract_hf_noise and np.any(hf_mask)) else 0.0
    unbiased_var = float(np.sum(np.maximum(p - noise_floor, 0.0)) * df)

    p_init = float(np.mean(p[: max(2, len(p) // 8)]))
    x0 = np.array(
        [math.log(max(p_init, 1e-6)), math.log(2.5), 0.65, math.log(max(noise_floor, 1e-7))]
    )
    lb = np.array([math.log(1e-8), math.log(0.25), 0.15, math.log(1e-10)])
    ub = np.array([math.log(1e4), math.log(40.0), 1.00, math.log(max(float(p.max()), 1e-5))])
    x0 = np.clip(x0, lb + 1e-4, ub - 1e-4)
    log_p = np.log(np.maximum(p, 1e-12))
    raw_w = 1.0 / np.sqrt(np.maximum(f, df))
    log_weights = raw_w / max(float(np.mean(raw_w)), 1e-12)

    def residuals(theta):
        nf = math.exp(theta[3]) if subtract_hf_noise else 0.0
        model = palasantzas_psd(f, math.exp(theta[0]), math.exp(theta[1]), theta[2]) + nf
        return log_weights * (np.log(np.maximum(model, 1e-12)) - log_p)

    opt = least_squares(residuals, x0, bounds=(lb, ub), max_nfev=800)
    psd0_fit = float(math.exp(opt.x[0]))
    xi_fit = float(math.exp(opt.x[1]))
    h_fit = float(opt.x[2])
    nf_fit = float(math.exp(opt.x[3])) if subtract_hf_noise else 0.0

    clean_psd = np.maximum(p - min(nf_fit, noise_floor * 1.25 if noise_floor > 0 else nf_fit), 0.0)
    clean_var = float(np.sum(clean_psd) * df)

    return {
        "df_nm_inv": df,
        "psd0_nm3": psd0_fit,
        "correlation_length_xi_nm": xi_fit,
        "hurst_exponent": h_fit,
        "fitted_noise_floor_nm3": nf_fit,
        "biased_ler_3s_nm": biased_3s,
        "unbiased_ler_3s_nm": 3.0 * math.sqrt(max(0.0, max(unbiased_var, clean_var))),
        "fitted_curve_nm3": (palasantzas_psd(f, psd0_fit, xi_fit, h_fit) + nf_fit).tolist(),
    }


def forward_sem_metrology_envelope(
    left_edges: list[np.ndarray],
    right_edges: list[np.ndarray],
    *,
    pitch_nm: float = 0.5,
    sem_probe_sigma_nm: float = 0.65,
    sem_edge_noise_1s_levels_nm: tuple[float, ...] = (0.0, 0.35, 0.65),
    fov_length_nm: float = 500.0,
    xi_nm: float = 2.5,
    hurst: float = 0.6,
    seed: int = 20261226,
) -> dict:
    """Forward SEM line-scan probe blur, pink scan noise, and finite-FOV scaling."""
    if not left_edges:
        return {}
    n = len(left_edges[0])
    l_sim = n * pitch_nm

    f_sim = np.linspace(1.0 / l_sim, 0.5 / pitch_nm, 2000)
    f_fov = np.linspace(1.0 / max(l_sim, fov_length_nm), 0.5 / pitch_nm, 4000)
    var_sim = float(_TRAPZ(palasantzas_psd(f_sim, 1.0, xi_nm, hurst), f_sim))
    var_fov = float(_TRAPZ(palasantzas_psd(f_fov, 1.0, xi_nm, hurst), f_fov))
    scale = math.sqrt(max(1.0, var_fov / max(var_sim, 1e-12)))

    rng = np.random.default_rng(seed)
    blur_vox = sem_probe_sigma_nm / pitch_nm if sem_probe_sigma_nm > 0 else 0.0
    envelope = {}
    for noise_1s in sem_edge_noise_1s_levels_nm:
        obs = []
        for xl, xr in zip(left_edges, right_edges):
            for edge in (xl, xr):
                blurred = (
                    gaussian_filter1d(edge, blur_vox, mode="nearest") if blur_vox > 0 else edge
                )
                intrinsic_sd = float(np.std(blurred, ddof=1)) * scale
                if noise_1s > 0:
                    pink = gaussian_filter1d(rng.normal(0.0, 1.0, len(edge)), 0.5, mode="wrap")
                    pink *= noise_1s / max(float(np.std(pink, ddof=1)), 1e-9)
                    noise_var = float(np.var(pink, ddof=1))
                else:
                    noise_var = 0.0
                obs.append(3.0 * math.sqrt(intrinsic_sd**2 + noise_var))
        envelope[f"sem_noise_{noise_1s:.2f}nm_3s"] = float(np.mean(obs))
    return {"finite_length_bandwidth_factor": scale, "observed_ler_3s_by_noise_nm": envelope}


def compute_parratt_xrr_curve(
    preset: str | ResistPreset = "hsq",
    *,
    film_thickness_nm: float | None = None,
    density_g_cm3: float | None = None,
    roughness_nm: float = 0.50,
    two_theta_deg: np.ndarray | None = None,
    wavelength_nm: float = 0.15406,
) -> dict:
    """Analytical ORSO Parratt + Nevot-Croce Cu K-alpha specular XRR slab reflectivity."""
    spec = get_resist_preset(preset) if isinstance(preset, str) else preset
    thickness = spec.default_thickness_nm if film_thickness_nm is None else float(film_thickness_nm)
    rho = spec.density_g_cm3 if density_g_cm3 is None else float(density_g_cm3)
    angles = np.linspace(0.2, 5.0, 241) if two_theta_deg is None else np.asarray(two_theta_deg)

    theta_rad = np.radians(0.5 * angles)
    qz = 4.0 * np.pi * np.sin(theta_rad) / wavelength_nm
    r_e_nm = 2.8179403262e-6

    n_e_film = rho * 1e-21 * NA_AVOGADRO * (spec.total_electrons_per_unit / spec.molar_mass_g_mol)
    n_e_si = 2.33 * 1e-21 * NA_AVOGADRO * (14.0 / 28.085)
    delta_f = (wavelength_nm**2 / (2.0 * math.pi)) * r_e_nm * n_e_film
    delta_s = (wavelength_nm**2 / (2.0 * math.pi)) * r_e_nm * n_e_si

    n0 = 1.0 + 0.0j
    n1 = 1.0 - delta_f + 1j * (delta_f * 0.015)
    n2 = 1.0 - delta_s + 1j * (delta_s * 0.024)
    k0 = 2.0 * math.pi / wavelength_nm

    kz0 = k0 * np.sqrt(n0**2 - np.cos(theta_rad) ** 2 + 0j)
    kz1 = k0 * np.sqrt(n1**2 - np.cos(theta_rad) ** 2 + 0j)
    kz2 = k0 * np.sqrt(n2**2 - np.cos(theta_rad) ** 2 + 0j)

    r01 = ((kz0 - kz1) / (kz0 + kz1)) * np.exp(-2.0 * kz0 * kz1 * roughness_nm**2)
    r12 = ((kz1 - kz2) / (kz1 + kz2)) * np.exp(-2.0 * kz1 * kz2 * roughness_nm**2)
    r_tot = (r01 + r12 * np.exp(2j * kz1 * thickness)) / (
        1.0 + r01 * r12 * np.exp(2j * kz1 * thickness)
    )
    crit_angle_deg = math.degrees(math.sqrt(2.0 * delta_f))

    return {
        "preset_key": spec.key,
        "film_thickness_nm": thickness,
        "density_g_cm3": rho,
        "critical_angle_theta_c_deg": crit_angle_deg,
        "qz_nm_inv": qz.tolist(),
        "reflectivity": (np.abs(r_tot) ** 2).tolist(),
    }
