"""3D molecular cage/cluster percolation dissolution & Tanaka-Mack collapse screening."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

try:
    from scipy.ndimage import gaussian_filter
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    _HAS_SCIPY = True
except ImportError:  # pragma: no cover - pure NumPy fallback for minimal environments
    _HAS_SCIPY = False

    def _gaussian_1d(arr: np.ndarray, sigma: float, axis: int, mode: str) -> np.ndarray:
        if sigma <= 1e-6:
            return arr.astype(float, copy=True)
        rad = max(1, int(math.ceil(3.5 * sigma)))
        k = np.arange(-rad, rad + 1, dtype=float)
        w = np.exp(-0.5 * (k / sigma) ** 2)
        w /= w.sum()
        pad_width = [(0, 0)] * arr.ndim
        pad_width[axis] = (rad, rad)
        if mode == "wrap":
            padded = np.pad(arr, pad_width, mode="wrap")
        elif mode == "nearest":
            padded = np.pad(arr, pad_width, mode="edge")
        else:
            padded = np.pad(arr, pad_width, mode="constant", constant_values=0.0)
        return np.apply_along_axis(lambda m: np.convolve(m, w, mode="valid"), axis, padded)

    def gaussian_filter(arr: np.ndarray, sigma, mode="constant") -> np.ndarray:
        sigs = (sigma,) * arr.ndim if isinstance(sigma, (int, float)) else tuple(sigma)
        modes = (mode,) * arr.ndim if isinstance(mode, str) else tuple(mode)
        out = np.asarray(arr, dtype=float)
        for ax, (s, m) in enumerate(zip(sigs, modes)):
            out = _gaussian_1d(out, float(s), ax, m)
        return out

from .materials import ResistPreset, get_resist_preset

ELEMENTARY_CHARGE_UC_NM2 = 16.02176634


@dataclass
class ReactionParams:
    """Beam-independent reaction & rinse mechanics parameters initialized from a preset."""

    activation_energy_eV: float = 8.0
    dea_boost_factor: float = 1.25
    radical_delocalization_nm: float = 0.55
    bond_coupling_kappa: float = 3.8
    amorphous_jitter_fraction: float = 0.15
    rinse_surface_tension_N_m: float = 0.028
    contact_angle_deg: float = 25.0
    gel_modulus_MPa: float = 650.0

    @classmethod
    def from_preset(cls, preset: str | ResistPreset = "hsq") -> ReactionParams:
        spec = get_resist_preset(preset) if isinstance(preset, str) else preset
        return cls(
            activation_energy_eV=spec.activation_energy_eV,
            dea_boost_factor=spec.dea_boost_factor,
            radical_delocalization_nm=spec.radical_delocalization_nm,
            bond_coupling_kappa=spec.bond_coupling_kappa,
            gel_modulus_MPa=spec.gel_modulus_MPa,
        )


def _sample_incident_cloud(
    fluence_particles_nm2: float,
    write_width_nm: float,
    write_length_nm: float,
    beam_sigma_nm: float,
    rng: np.random.Generator,
) -> np.ndarray:
    mean_n = fluence_particles_nm2 * write_width_nm * write_length_nm
    count = int(rng.poisson(mean_n)) if mean_n > 0 else 0
    if count == 0:
        return np.zeros((0, 2), dtype=float)
    x = rng.uniform(-0.5 * write_width_nm, 0.5 * write_width_nm, count)
    y = rng.uniform(-0.5 * write_length_nm, 0.5 * write_length_nm, count)
    if beam_sigma_nm > 0:
        x += rng.normal(0.0, beam_sigma_nm, count)
        y += rng.normal(0.0, beam_sigma_nm, count)
    return np.column_stack([x, y])


def _accumulate_3d_activation_field(
    bank: dict,
    cloud_xy: np.ndarray,
    mark_indices: np.ndarray,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    z_centers: np.ndarray,
    params: ReactionParams,
    periodic_xy: bool = False,
) -> np.ndarray:
    nx, ny, nz = len(x_centers), len(y_centers), len(z_centers)
    grid = np.zeros((nz, ny, nx), dtype=float)
    if len(cloud_xy) == 0:
        return grid

    a_x = float(x_centers[1] - x_centers[0]) if nx > 1 else 1.0
    a_y = float(y_centers[1] - y_centers[0]) if ny > 1 else 1.0
    a_z = float(z_centers[1] - z_centers[0]) if nz > 1 else 1.0
    x0, y0, z0 = float(x_centers[0]), float(y_centers[0]), float(z_centers[0])

    pts = bank["points_xyz_nm"]
    eng = bank["energy_eV"]
    ch = bank["channel"]
    offsets = bank["offsets"]

    order = np.argsort(mark_indices, kind="stable")
    sorted_marks = mark_indices[order]
    sorted_cloud = cloud_xy[order]
    unique_h, start_idx, counts = np.unique(sorted_marks, return_index=True, return_counts=True)

    for h, s_i, cnt in zip(unique_h, start_idx, counts):
        lo, hi = int(offsets[h]), int(offsets[h + 1])
        if lo == hi:
            continue
        h_pts = pts[lo:hi]
        h_w = eng[lo:hi] * np.where(ch[lo:hi] == 1, params.dea_boost_factor, 1.0)
        shifts = sorted_cloud[s_i : s_i + cnt]

        chunk = max(1, 200000 // max(1, hi - lo))
        for c0 in range(0, cnt, chunk):
            sub_s = shifts[c0 : c0 + chunk]
            px = (sub_s[:, None, 0] + h_pts[None, :, 0]).ravel()
            py = (sub_s[:, None, 1] + h_pts[None, :, 1]).ravel()
            pz = np.broadcast_to(h_pts[None, :, 2], (len(sub_s), hi - lo)).ravel()
            pw = np.broadcast_to(h_w[None, :], (len(sub_s), hi - lo)).ravel()

            if periodic_xy:
                ix = np.floor((px - x0 + 0.5 * a_x) / a_x).astype(np.int64) % nx
                iy = np.floor((py - y0 + 0.5 * a_y) / a_y).astype(np.int64) % ny
                iz = np.clip(np.floor((pz - z0 + 0.5 * a_z) / a_z).astype(np.int64), 0, nz - 1)
                np.add.at(grid, (iz, iy, ix), pw)
            else:
                ix = np.floor((px - x0 + 0.5 * a_x) / a_x).astype(np.int64)
                iy = np.floor((py - y0 + 0.5 * a_y) / a_y).astype(np.int64)
                iz = np.floor((pz - z0 + 0.5 * a_z) / a_z).astype(np.int64)
                valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
                if np.any(valid):
                    np.add.at(grid, (iz[valid], iy[valid], ix[valid]), pw[valid])

    sig_vox = (
        params.radical_delocalization_nm / a_z,
        params.radical_delocalization_nm / a_y,
        params.radical_delocalization_nm / a_x,
    )
    mode = ("nearest", "wrap", "wrap") if periodic_xy else "constant"
    return gaussian_filter(grid, sigma=sig_vox, mode=mode)


def _percolate_3d_lattice(
    eff_energy_grid: np.ndarray,
    a_z_nm: float,
    spec: ResistPreset,
    params: ReactionParams,
    rng: np.random.Generator,
    periodic_xy: bool = False,
) -> dict:
    nz, ny, nx = eff_energy_grid.shape
    n_sites = spec.reactive_sites

    mean_hits = eff_energy_grid / params.activation_energy_eV
    p_site = np.clip(1.0 - np.exp(-mean_hits / n_sites), 0.0, 1.0)
    activated_counts = rng.binomial(n_sites, p_site)
    frac = activated_counts / float(n_sites)
    eligible = activated_counts >= 2
    frac_eff = np.where(eligible, frac, 0.0)

    n_nodes = nz * ny * nx
    node_idx = np.arange(n_nodes, dtype=np.int32).reshape((nz, ny, nx))
    offsets_3d = [
        (0, 0, 1),
        (0, 1, 0),
        (1, 0, 0),
        (0, 1, 1),
        (0, 1, -1),
        (1, 0, 1),
        (1, 0, -1),
        (1, 1, 0),
        (1, -1, 0),
    ]
    rows_list, cols_list = [], []
    for dz, dy, dx in offsets_3d:
        dist_weight = 1.0 if math.sqrt(dz * dz + dy * dy + dx * dx) < 1.1 else 0.42
        z_src = slice(0, nz - dz) if dz > 0 else slice(0, nz)
        z_dst = slice(dz, nz) if dz > 0 else slice(0, nz)

        if periodic_xy:
            src = node_idx[z_src, :, :]
            dst = np.roll(np.roll(node_idx[z_dst, :, :], -dy, axis=1), -dx, axis=2)
            f_src = frac_eff[z_src, :, :]
            f_dst = np.roll(np.roll(frac_eff[z_dst, :, :], -dy, axis=1), -dx, axis=2)
        else:
            y_src = slice(0, ny - dy) if dy >= 0 else slice(-dy, ny)
            y_dst = slice(dy, ny) if dy >= 0 else slice(0, ny + dy)
            x_src = slice(0, nx - dx) if dx >= 0 else slice(-dx, nx)
            x_dst = slice(dx, nx) if dx >= 0 else slice(0, nx + dx)
            src = node_idx[z_src, y_src, x_src]
            dst = node_idx[z_dst, y_dst, x_dst]
            f_src = frac_eff[z_src, y_src, x_src]
            f_dst = frac_eff[z_dst, y_dst, x_dst]

        jitter_mod = np.clip(
            1.0 + rng.normal(0.0, params.amorphous_jitter_fraction, size=f_src.shape), 0.45, 1.55
        )
        coop = params.bond_coupling_kappa * dist_weight * jitter_mod * f_src * f_dst
        p_bond = 1.0 - np.exp(-coop)
        bonded = rng.random(size=p_bond.shape) < p_bond
        if np.any(bonded):
            rows_list.append(src[bonded].ravel())
            cols_list.append(dst[bonded].ravel())

    if rows_list:
        r_idx = np.concatenate(rows_list)
        c_idx = np.concatenate(cols_list)
        both_r = np.concatenate([r_idx, c_idx])
        both_c = np.concatenate([c_idx, r_idx])
        if _HAS_SCIPY:
            graph = coo_matrix(
                (np.ones(len(both_r), dtype=np.int8), (both_r, both_c)), shape=(n_nodes, n_nodes)
            )
            _, labels = connected_components(graph, directed=False)
        else:
            parent = np.arange(n_nodes, dtype=np.int32)
            for a, b in zip(r_idx.tolist(), c_idx.tolist()):
                ra = a
                while parent[ra] != ra:
                    parent[ra] = parent[parent[ra]]
                    ra = parent[ra]
                rb = b
                while parent[rb] != rb:
                    parent[rb] = parent[parent[rb]]
                    rb = parent[rb]
                if ra != rb:
                    if ra < rb:
                        parent[rb] = ra
                    else:
                        parent[ra] = rb
            for i in range(n_nodes):
                r = i
                while parent[r] != r:
                    r = parent[r]
                parent[i] = r
            labels = parent
        bond_degree = np.bincount(both_r, minlength=n_nodes).reshape((nz, ny, nx))
    else:
        labels = np.arange(n_nodes, dtype=np.int32)
        bond_degree = np.zeros((nz, ny, nx), dtype=np.int32)

    labels_3d = labels.reshape((nz, ny, nx))
    bottom_grafted = eligible[-1, :, :]
    anchored_ids = set(np.unique(labels_3d[-1, :, :][bottom_grafted]).tolist())
    retained_3d = np.isin(labels_3d, list(anchored_ids)) & eligible
    unanchored_gel = (~retained_3d) & (bond_degree >= 3)

    return {
        "activated_fraction_3d": frac,
        "retained_3d": retained_3d,
        "unanchored_gel_3d": unanchored_gel,
        "bond_degree_3d": bond_degree,
        "height_map_nm": retained_3d.sum(axis=0).astype(float) * a_z_nm,
    }


def simulate_nrt_contrast_curve(
    bank: dict,
    fluences_particles_nm2: np.ndarray,
    *,
    preset: str | ResistPreset | None = None,
    params: ReactionParams | None = None,
    slab_width_nm: float = 28.0,
    repeats_per_dose: int = 3,
    seed: int = 20261224,
) -> dict:
    """Simulate flood-exposure 3D percolation Normalized Remaining Thickness (NRT) curve."""
    spec = (
        get_resist_preset(bank.get("preset_key", "hsq"))
        if preset is None
        else (get_resist_preset(preset) if isinstance(preset, str) else preset)
    )
    params = params or ReactionParams.from_preset(spec)
    density = float(bank["resist_density_g_cm3"])
    thickness = float(bank["film_thickness_nm"])
    # Coarse-grain ultra-dense cages slightly (>0.95 nm lattice step) so 3D slabs stay compact
    a0 = max(0.95, spec.mean_spacing_nm(density))

    nx = max(12, int(round(slab_width_nm / a0)))
    ny = nx
    nz = max(6, int(round(thickness / a0)))
    a_z = thickness / nz
    x_c = (np.arange(nx) - 0.5 * (nx - 1)) * a0
    y_c = (np.arange(ny) - 0.5 * (ny - 1)) * a0
    z_c = (np.arange(nz) + 0.5) * a_z

    n_hist = int(bank["n_histories"])
    dose_children = np.random.SeedSequence(seed).spawn(len(fluences_particles_nm2))
    nrt_means, nrt_stds = [], []
    area_w = nx * a0

    for dose, child in zip(fluences_particles_nm2, dose_children):
        rep_vals = []
        for rep_ss in child.spawn(repeats_per_dose):
            rng = np.random.default_rng(rep_ss)
            cloud = _sample_incident_cloud(float(dose), area_w, area_w, 0.0, rng)
            marks = rng.integers(0, n_hist, len(cloud))
            eff = _accumulate_3d_activation_field(
                bank, cloud, marks, x_c, y_c, z_c, params, periodic_xy=True
            )
            perc = _percolate_3d_lattice(eff, a_z, spec, params, rng, periodic_xy=True)
            rep_vals.append(float(perc["retained_3d"].mean()))
        nrt_means.append(float(np.mean(rep_vals)))
        nrt_stds.append(float(np.std(rep_vals, ddof=1)) if repeats_per_dose > 1 else 0.0)

    doses = np.asarray(fluences_particles_nm2, dtype=float)
    nrt = np.asarray(nrt_means, dtype=float)
    nrt_mono = np.maximum.accumulate(nrt)

    def interp_dose(target: float) -> float | None:
        if nrt_mono.max() < target or nrt_mono.min() > target:
            return None
        idx = int(np.searchsorted(nrt_mono, target))
        if idx == 0:
            return float(doses[0])
        y0, y1 = nrt_mono[idx - 1], nrt_mono[idx]
        if y1 <= y0:
            return float(doses[idx])
        frac = (target - y0) / (y1 - y0)
        return float(
            math.exp(math.log(doses[idx - 1]) + frac * math.log(doses[idx] / doses[idx - 1]))
        )

    d_gel = interp_dose(0.05)
    d_50 = interp_dose(0.50)
    d_85 = interp_dose(0.85)
    gamma = (
        float(0.80 / math.log10(d_85 / d_gel)) if (d_gel and d_85 and d_85 > d_gel * 1.02) else None
    )

    return {
        "preset_key": spec.key,
        "fluences_particles_nm2": doses.tolist(),
        "fluences_uC_cm2": (doses * ELEMENTARY_CHARGE_UC_NM2).tolist(),
        "nrt_mean": nrt.tolist(),
        "nrt_std": nrt_stds,
        "d_gel_particles_nm2": d_gel,
        "d_50_particles_nm2": d_50,
        "d_85_particles_nm2": d_85,
        "d_50_uC_cm2": float(d_50 * ELEMENTARY_CHARGE_UC_NM2) if d_50 is not None else None,
        "contrast_gamma": gamma,
        "lattice_spacing_nm": a0,
        "layers_nz": nz,
    }


def simulate_3d_line_exposure(
    bank: dict,
    *,
    fluence_particles_nm2: float,
    cad_width_nm: float,
    line_length_nm: float = 80.0,
    beam_sigma_nm: float = 0.5,
    half_domain_x_nm: float = 20.0,
    preset: str | ResistPreset | None = None,
    params: ReactionParams | None = None,
    seed: int = 20261225,
    fine_xy_nm: float = 0.25,
) -> dict:
    """Simulate one 3D isolated-line exposure, percolation development & collapse gate."""
    spec = (
        get_resist_preset(bank.get("preset_key", "hsq"))
        if preset is None
        else (get_resist_preset(preset) if isinstance(preset, str) else preset)
    )
    params = params or ReactionParams.from_preset(spec)
    density = float(bank["resist_density_g_cm3"])
    thickness = float(bank["film_thickness_nm"])
    a0 = max(0.95, spec.mean_spacing_nm(density))

    nx = max(16, int(round(2.0 * half_domain_x_nm / a0)))
    if nx % 2 == 0:
        nx += 1
    ny = max(32, int(round((line_length_nm + 12.0) / a0)))
    if ny % 2 == 0:
        ny += 1
    nz = max(6, int(round(thickness / a0)))
    a_z = thickness / nz

    x_c = (np.arange(nx) - 0.5 * (nx - 1)) * a0
    y_c = (np.arange(ny) - 0.5 * (ny - 1)) * a0
    z_c = (np.arange(nz) + 0.5) * a_z

    rng = np.random.default_rng(seed)
    cloud = _sample_incident_cloud(
        fluence_particles_nm2, cad_width_nm, line_length_nm, beam_sigma_nm, rng
    )
    marks = rng.integers(0, int(bank["n_histories"]), len(cloud))

    eff_3d = _accumulate_3d_activation_field(
        bank, cloud, marks, x_c, y_c, z_c, params, periodic_xy=False
    )
    perc = _percolate_3d_lattice(eff_3d, a_z, spec, params, rng, periodic_xy=False)
    retained = perc["retained_3d"]

    ox = int(round(x_c[-1] / fine_xy_nm))
    oy = int(round(y_c[-1] / fine_xy_nm))
    xf = np.arange(-ox, ox + 1) * fine_xy_nm
    yf = np.arange(-oy, oy + 1) * fine_xy_nm

    ix_near = np.clip(np.round((xf - x_c[0]) / a0).astype(int), 0, nx - 1)
    iy_near = np.clip(np.round((yf - y_c[0]) / a0).astype(int), 0, ny - 1)
    raw_h = perc["height_map_nm"][np.ix_(iy_near, ix_near)]
    height_fine = gaussian_filter(raw_h, sigma=0.42 * a0 / fine_xy_nm, mode="constant")

    y_win = np.abs(y_c) <= 0.35 * line_length_nm
    xz_profile = retained[:, y_win, :].mean(axis=1)

    top_slice = retained[: max(1, nz // 3), y_win, :].mean(axis=0) >= 0.35
    bot_slice = retained[max(0, (2 * nz) // 3) :, y_win, :].mean(axis=0) >= 0.35
    w_top_nm = float(top_slice.sum(axis=1).mean() * a0)
    w_bot_nm = float(bot_slice.sum(axis=1).mean() * a0)
    mean_h_core = float(perc["height_map_nm"][y_win][:, np.abs(x_c) <= max(a0, cad_width_nm)].max())

    # Tanaka-Mack dimensionless cantilever elasto-capillary collapse number Lambda_cap
    e_pa = params.gel_modulus_MPa * 1e6
    cos_t = math.cos(math.radians(params.contact_angle_deg))
    if w_bot_nm >= 0.5 * a0 and mean_h_core >= 0.4 * thickness:
        w_m = w_bot_nm * 1e-9
        h_m = mean_h_core * 1e-9
        capillary_index = float(
            (6.0 * params.rinse_surface_tension_N_m * cos_t / (e_pa * w_m)) * (h_m / w_m) ** 3
        )
    else:
        capillary_index = math.inf

    return {
        "incident_count": int(len(cloud)),
        "a0_nm": a0,
        "x_cluster_nm": x_c,
        "y_cluster_nm": y_c,
        "z_cluster_nm": z_c,
        "x_fine_nm": xf,
        "y_fine_nm": yf,
        "height_fine_nm": height_fine,
        "xz_retention_profile": xz_profile,
        "retained_3d": retained,
        "w_top_nm": w_top_nm,
        "w_bot_nm": w_bot_nm,
        "undercut_delta_cd_nm": float(w_bot_nm - w_top_nm),
        "max_core_height_nm": mean_h_core,
        "capillary_collapse_index": capillary_index,
        "capillary_collapse_risk": bool(capillary_index > 1.0 and w_bot_nm > 0),
    }
