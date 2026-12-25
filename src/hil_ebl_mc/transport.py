"""Event-by-event Woodcock discrete ionization & 3D secondary-electron cascade transport."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from .materials import M_ELECTRON_AMU, M_HE_AMU, ResistPreset, StoppingMaterial, get_resist_preset

_TRAPZ = getattr(np, "trapezoid", getattr(np, "trapz", None))

LO_PHONON_LOSS_EV = 0.12
SI_GAP_EV = 1.12
SI_VALENCE_BINDING_EV = 8.2
SI_PLASMON_EV = 16.7
SI_PLASMON_GAMMA_EV = 3.8


def stream(seed: int, history_id: int, process: int) -> np.random.Generator:
    """Create an independent deterministic PRNG stream per (seed, history_id, process)."""
    return np.random.default_rng(
        np.random.SeedSequence([int(seed), int(history_id), int(process)])
    )


def rotate(direction: np.ndarray, theta: float, phi: float) -> np.ndarray:
    """Rotate a 3D unit vector by polar angle ``theta`` and azimuthal angle ``phi``."""
    if theta == 0.0:
        return direction
    x, y, z = direction
    if abs(z) < 0.9:
        norm = math.hypot(x, y)
        tx, ty, tz = -y / norm, x / norm, 0.0
    else:
        norm = math.hypot(y, z)
        tx, ty, tz = 0.0, -z / norm, y / norm
    nx, ny, nz = y * tz - z * ty, z * tx - x * tz, x * ty - y * tx
    c = math.cos(theta)
    a = math.sin(theta) * math.cos(phi)
    b = math.sin(theta) * math.sin(phi)
    out = np.array([c * x + a * tx + b * nx, c * y + a * ty + b * ny, c * z + a * tz + b * nz])
    return out / np.linalg.norm(out)


class StackLayer:
    """Planar horizontal slab ``[z_start, z_end)`` in nanometers."""

    def __init__(self, z_start: float, z_end: float, material: StoppingMaterial):
        if not np.isfinite(z_start) or not np.isfinite(z_end) or z_end <= z_start:
            raise ValueError("Layer bounds must be finite and increasing")
        self.z_start = float(z_start)
        self.z_end = float(z_end)
        self.material = material

    def contains(self, z: float) -> bool:
        return self.z_start <= z < self.z_end


@dataclass
class DiscreteEventHistory:
    """Complete event-by-event primary and secondary cascade record for one primary."""

    history_id: int
    primary_seed: int
    particle_type: str
    incident_energy_eV: float
    residual_primary_eV: float
    escaped_top_eV: float
    escaped_bottom_eV: float
    nuclear_recoil_eV: float
    substrate_electronic_eV: float
    film_points_nm: np.ndarray
    film_energy_eV: np.ndarray
    film_channel: np.ndarray  # 0=local_exc, 1=DEA_window, 2=DI_window
    se_initial_energies_eV: np.ndarray
    primary_track_nm: np.ndarray
    termination: str
    elastic_collisions: int
    inelastic_collisions: int
    stack_xz_points_nm: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2), dtype=np.float32)
    )
    stack_xz_energy_eV: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    se_branches_xz_nm: list[np.ndarray] = field(default_factory=list)
    max_depth_nm: float = 0.0
    max_radius_nm: float = 0.0
    first_interface_radius_nm: float | None = None

    @property
    def film_total_eV(self) -> float:
        return float(self.film_energy_eV.sum())

    @property
    def total_accounted_eV(self) -> float:
        return float(
            self.residual_primary_eV
            + self.escaped_top_eV
            + self.escaped_bottom_eV
            + self.nuclear_recoil_eV
            + self.substrate_electronic_eV
            + self.film_total_eV
        )

    @property
    def balance_error_eV(self) -> float:
        return float(self.incident_energy_eV - self.total_accounted_eV)


def _is_silicon(material: StoppingMaterial) -> bool:
    return set(material.fractions.keys()) == {"Si"}


class DiscreteCrossSectionTable:
    """Log-energy grid of single-event loss CDFs matching ``StoppingMaterial`` stopping."""

    def __init__(
        self,
        material: StoppingMaterial,
        particle_type: str,
        e_min_eV: float = 50.0,
        e_max_eV: float = 120000.0,
        n_energy: int = 96,
        n_loss_bins: int = 160,
    ):
        if particle_type not in ("He", "e"):
            raise ValueError("particle_type must be He or e")
        self.material = material
        self.particle_type = particle_type
        self.is_si = _is_silicon(material)
        p = material.preset
        self.gap_eV = SI_GAP_EV if self.is_si else (p.gap_eV if p else 4.2)
        self.binding_eV = SI_VALENCE_BINDING_EV if self.is_si else (p.binding_eV if p else 9.5)
        self.plasmon_eV = SI_PLASMON_EV if self.is_si else (p.plasmon_eV if p else 20.0)
        self.gamma_eV = SI_PLASMON_GAMMA_EV if self.is_si else (p.plasmon_gamma_eV if p else 10.0)
        self.work_function_eV = 4.5 if self.is_si else (p.work_function_eV if p else 4.5)

        self.energies = np.geomspace(e_min_eV, e_max_eV, n_energy)
        self.u_grid = np.linspace(0.0, 1.0, n_loss_bins)
        self.w_quantiles = np.zeros((n_energy, n_loss_bins), dtype=float)
        self.mean_w = np.zeros(n_energy, dtype=float)
        self.inel_rate = np.zeros(n_energy, dtype=float)
        self.el_rate = np.zeros(n_energy, dtype=float)

        for idx, e_val in enumerate(self.energies):
            w_q, w_bar = self._build_loss_cdf(float(e_val), n_loss_bins)
            self.w_quantiles[idx] = w_q
            self.mean_w[idx] = w_bar
            if particle_type == "He":
                s_elec = material.ion_electronic_stopping(float(e_val))
                el = material.ion_elastic_cross_section(float(e_val))
            else:
                s_elec = material.electron_stopping(float(e_val))
                el = material.electron_scattering_cross_section(float(e_val))
            self.inel_rate[idx] = s_elec / max(w_bar, 1e-9)
            self.el_rate[idx] = el

        self.log_energies = np.log(self.energies)

    def _build_loss_cdf(self, energy_eV: float, n_bins: int) -> tuple[np.ndarray, float]:
        w_min = self.gap_eV
        if self.particle_type == "He":
            t_kin = (4.0 * M_ELECTRON_AMU / M_HE_AMU) * energy_eV
            w_cut = self.binding_eV + max(t_kin, 2.5)
            w_max = min(energy_eV * 0.95, max(w_min + 2.0, self.binding_eV + 3.5 * max(t_kin, 4.0)))
            w = np.geomspace(w_min, w_max, 512)
            dipole = w / ((w - self.plasmon_eV) ** 2 + self.gamma_eV**2)
            rudd = w / (w + self.binding_eV) ** 3
            rolloff = 1.0 / (1.0 + np.exp((w - w_cut) / max(3.2, 0.35 * t_kin)))
            pdf = (0.35 * dipole + 0.65 * rudd * 120.0) * rolloff
        else:
            w_max = min(0.92 * energy_eV, max(w_min + 1.0, 0.5 * (energy_eV + self.binding_eV)))
            if w_max <= w_min * 1.02:
                q = np.full(n_bins, min(w_min, 0.5 * energy_eV))
                return q, float(q.mean())
            w = np.geomspace(w_min, w_max, 640)
            mermin_elf = (self.plasmon_eV**2 * self.gamma_eV * w) / (
                (w**2 - self.plasmon_eV**2) ** 2 + (self.gamma_eV * w) ** 2
            )
            q_factor = np.log(np.maximum(1.05, 2.0 * energy_eV / w))
            mott_knock = (
                1.0 / w**2
                + 1.0 / np.maximum(energy_eV - w, self.binding_eV) ** 2
                - 1.0 / (w * np.maximum(energy_eV - w, self.binding_eV))
            )
            mott_knock = np.maximum(mott_knock, 0.0) * np.where(w > self.binding_eV, 1.0, 0.2)
            pdf = 0.65 * mermin_elf * q_factor + 0.35 * self.plasmon_eV * mott_knock

        pdf = np.maximum(pdf, 1e-30)
        cdf = np.zeros_like(w)
        cdf[1:] = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(w))
        total = float(cdf[-1])
        cdf /= total
        mean_loss = float(_TRAPZ(w * pdf, w) / total)
        quantiles = np.interp(self.u_grid, cdf, w)
        q_mean = float(_TRAPZ(quantiles, self.u_grid))
        if q_mean > 0:
            quantiles *= mean_loss / q_mean
        return quantiles, mean_loss

    def rates(self, energy_eV: float) -> tuple[float, float]:
        le = math.log(min(max(energy_eV, float(self.energies[0])), float(self.energies[-1])))
        return (
            float(np.interp(le, self.log_energies, self.el_rate)),
            float(np.interp(le, self.log_energies, self.inel_rate)),
        )

    def max_total_rate(self, e_low_eV: float, e_high_eV: float) -> float:
        mask = (self.energies >= e_low_eV * 0.85) & (self.energies <= e_high_eV * 1.05)
        tot = self.el_rate[mask] + self.inel_rate[mask]
        return float(tot.max() * 1.08) if len(tot) else float((self.el_rate + self.inel_rate).max())

    def sample_energy_loss(self, energy_eV: float, rng: np.random.Generator) -> float:
        le = math.log(min(max(energy_eV, float(self.energies[0])), float(self.energies[-1])))
        pos = np.searchsorted(self.log_energies, le, side="right")
        i0 = min(max(int(pos) - 1, 0), len(self.energies) - 2)
        dl = self.log_energies[i0 + 1] - self.log_energies[i0]
        t = min(max((le - self.log_energies[i0]) / dl, 0.0), 1.0)
        u = float(rng.random()) * (len(self.u_grid) - 1)
        j0 = min(int(u), len(self.u_grid) - 2)
        fu = u - j0
        w0 = (1.0 - fu) * self.w_quantiles[i0, j0] + fu * self.w_quantiles[i0, j0 + 1]
        w1 = (1.0 - fu) * self.w_quantiles[i0 + 1, j0] + fu * self.w_quantiles[i0 + 1, j0 + 1]
        return min(float((1.0 - t) * w0 + t * w1), energy_eV)


def _track_low_energy_electron(
    spawn_pos: np.ndarray,
    kinetic_eV: float,
    layers: list[StackLayer],
    work_function_eV: float,
    film_gap_eV: float,
    rng: np.random.Generator,
    film_pts: list,
    film_eng: list,
    film_ch: list,
    stack_xz: list | None = None,
    stack_eng: list | None = None,
    branch_xz: list | None = None,
) -> tuple[float, float, float]:
    pos = spawn_pos.astype(float).copy()
    if branch_xz is not None and pos[2] <= 110.0:
        branch_xz.append((float(pos[0]), float(pos[2])))

    cos_t = 2.0 * float(rng.random()) - 1.0
    sin_t = math.sqrt(max(0.0, 1.0 - cos_t * cos_t))
    phi = 2.0 * math.pi * float(rng.random())
    direction = np.array([sin_t * math.cos(phi), sin_t * math.sin(phi), cos_t], dtype=float)

    film_top = layers[0].z_start
    film_bot = layers[0].z_end
    stack_bot = layers[-1].z_end
    rem = float(kinetic_eV)
    esc_top = 0.0
    esc_bot = 0.0
    sub_dep = 0.0

    for _ in range(512):
        if rem <= 1e-12:
            break
        in_film = film_top <= pos[2] < film_bot
        mfp = 0.52 + 0.014 * min(rem, 60.0) if in_film else 0.65 + 0.018 * min(rem, 60.0)
        step = float(rng.exponential(mfp))
        cz = direction[2]
        new_pos = pos + direction * step
        if new_pos[2] < film_top:
            normal_e = rem * cz * cz
            if rem > work_function_eV and normal_e > work_function_eV:
                esc_top += rem
                rem = 0.0
                break
            frac = (film_top - pos[2]) / cz if abs(cz) > 1e-12 else 0.0
            pos = pos + direction * max(0.0, frac)
            pos[2] = film_top + 1e-6
            direction[2] = abs(direction[2])
            if branch_xz is not None and pos[2] <= 110.0:
                branch_xz.append((float(pos[0]), float(pos[2])))
            continue
        if new_pos[2] >= stack_bot:
            esc_bot += rem
            rem = 0.0
            break

        pos = new_pos
        if branch_xz is not None and pos[2] <= 110.0:
            branch_xz.append((float(pos[0]), float(pos[2])))
        in_film = film_top <= pos[2] < film_bot
        gap = film_gap_eV if in_film else SI_GAP_EV

        if rem >= 7.5 and float(rng.random()) < 0.58:
            loss = min(rem, gap + float(rng.exponential(4.2)))
            channel = 2
        elif 0.5 <= rem < 15.0 and in_film and float(rng.random()) < 0.34:
            loss = rem
            channel = 1
        elif rem > LO_PHONON_LOSS_EV * 2.0:
            loss = min(rem, LO_PHONON_LOSS_EV * float(rng.integers(4, 11)))
            channel = 1 if (in_film and 0.8 <= rem <= 6.0) else 0
        else:
            loss = rem
            channel = 0

        rem -= loss
        if in_film:
            film_pts.append(pos.copy())
            film_eng.append(loss)
            film_ch.append(channel)
        else:
            sub_dep += loss
        if stack_xz is not None and stack_eng is not None:
            stack_xz.append((float(pos[0]), float(pos[2])))
            stack_eng.append(float(loss))

        c_ang = 2.0 * float(rng.random()) - 1.0
        s_ang = math.sqrt(max(0.0, 1.0 - c_ang * c_ang))
        az = 2.0 * math.pi * float(rng.random())
        direction = np.array([s_ang * math.cos(az), s_ang * math.sin(az), c_ang], dtype=float)

    if rem > 0.0:
        if film_top <= pos[2] < film_bot:
            film_pts.append(pos.copy())
            film_eng.append(rem)
            film_ch.append(0)
        else:
            sub_dep += rem
        if stack_xz is not None and stack_eng is not None:
            stack_xz.append((float(pos[0]), float(pos[2])))
            stack_eng.append(float(rem))
    return esc_top, esc_bot, sub_dep


class EventTransportEngine:
    """Woodcock delta-tracking event-by-event Monte Carlo engine for He+ and e-."""

    def __init__(
        self,
        layers: list[StackLayer],
        particle_type: str = "He",
        E0_eV: float = 30000.0,
        E_cut_eV: float = 100.0,
        majorant_multiplier: float = 1.0,
        max_events: int = 1500000,
    ):
        if (
            not layers
            or layers[0].z_start != 0
            or any(a.z_end != b.z_start for a, b in zip(layers, layers[1:]))
        ):
            raise ValueError("Layers must be contiguous and start at z=0")
        if particle_type not in ("He", "e"):
            raise ValueError("particle_type must be He or e")
        if E_cut_eV <= 0 or E0_eV <= E_cut_eV or majorant_multiplier < 1.0:
            raise ValueError("Invalid energy bounds or majorant_multiplier (<1.0)")

        self.layers = layers
        self.particle_type = particle_type
        self.E0_eV = float(E0_eV)
        self.E_cut_eV = float(E_cut_eV)
        self.majorant_multiplier = float(majorant_multiplier)
        self.max_events = int(max_events)

        self.tables = [
            DiscreteCrossSectionTable(
                layer.material, particle_type, e_min_eV=max(25.0, E_cut_eV * 0.5), e_max_eV=E0_eV
            )
            for layer in layers
        ]
        self.electron_tables = (
            self.tables
            if particle_type == "e"
            else [
                DiscreteCrossSectionTable(
                    layer.material, "e", e_min_eV=50.0, e_max_eV=max(500.0, E0_eV)
                )
                for layer in layers
            ]
        )
        self.film_wf = self.tables[0].work_function_eV
        self.film_gap = self.tables[0].gap_eV

    def _transport_fast_secondary_electron(
        self,
        start_pos: np.ndarray,
        start_dir: np.ndarray,
        kinetic_eV: float,
        rng: np.random.Generator,
        film_pts: list,
        film_eng: list,
        film_ch: list,
        stack_xz: list | None = None,
        stack_eng: list | None = None,
        branch_xz: list | None = None,
    ) -> tuple[float, float, float]:
        pending: list[tuple[np.ndarray, np.ndarray, float, list | None]] = [
            (start_pos.copy(), start_dir.copy(), float(kinetic_eV), branch_xz)
        ]
        esc_top, esc_bot, sub_dep = 0.0, 0.0, 0.0

        while pending:
            pos, direction, energy, cur_branch = pending.pop()
            if energy < 180.0:
                et, eb, sd = _track_low_energy_electron(
                    pos,
                    energy,
                    self.layers,
                    self.film_wf,
                    self.film_gap,
                    rng,
                    film_pts,
                    film_eng,
                    film_ch,
                    stack_xz=stack_xz,
                    stack_eng=stack_eng,
                    branch_xz=cur_branch,
                )
                esc_top += et
                esc_bot += eb
                sub_dep += sd
                continue

            if cur_branch is not None and pos[2] <= 110.0:
                cur_branch.append((float(pos[0]), float(pos[2])))

            li = 0
            for idx, lyr in enumerate(self.layers):
                if lyr.z_start <= pos[2] < lyr.z_end:
                    li = idx
                    break

            terminated = False
            for _ in range(50000):
                if energy < 180.0:
                    et, eb, sd = _track_low_energy_electron(
                        pos,
                        energy,
                        self.layers,
                        self.film_wf,
                        self.film_gap,
                        rng,
                        film_pts,
                        film_eng,
                        film_ch,
                        stack_xz=stack_xz,
                        stack_eng=stack_eng,
                        branch_xz=cur_branch,
                    )
                    esc_top += et
                    esc_bot += eb
                    sub_dep += sd
                    terminated = True
                    break

                lyr = self.layers[li]
                tbl = self.electron_tables[li]
                el_r, inel_r = tbl.rates(energy)
                maj = max((el_r + inel_r) * self.majorant_multiplier, 1e-9)
                ds = float(rng.exponential(1.0 / maj))
                cz = direction[2]
                boundary = lyr.z_end if cz > 0 else lyr.z_start
                bd = max(0.0, (boundary - pos[2]) / cz) if abs(cz) > 1e-14 else math.inf
                if ds >= bd:
                    pos = pos + direction * bd
                    next_li = li + (1 if cz > 0 else -1)
                    if next_li < 0:
                        esc_top += energy
                        terminated = True
                        break
                    if next_li >= len(self.layers):
                        esc_bot += energy
                        terminated = True
                        break
                    pos[2] = boundary
                    li = next_li
                    if cur_branch is not None and pos[2] <= 110.0:
                        cur_branch.append((float(pos[0]), float(pos[2])))
                    continue

                pos = pos + direction * ds
                tot_r = el_r + inel_r
                u = float(rng.random()) * maj
                if u >= tot_r:
                    continue
                if u < el_r:
                    theta = lyr.material.sample_electron_scattering_angle(energy, rng=rng)
                    direction = rotate(direction, theta, float(rng.uniform(0.0, 2.0 * math.pi)))
                    if cur_branch is not None and pos[2] <= 110.0:
                        cur_branch.append((float(pos[0]), float(pos[2])))
                else:
                    loss = tbl.sample_energy_loss(energy, rng)
                    energy -= loss
                    bind = min(loss, tbl.binding_eV)
                    sec_e = loss - bind
                    if li == 0:
                        film_pts.append(pos.copy())
                        film_eng.append(bind)
                        film_ch.append(2 if bind >= tbl.gap_eV else 0)
                    else:
                        sub_dep += bind
                    if stack_xz is not None and stack_eng is not None:
                        stack_xz.append((float(pos[0]), float(pos[2])))
                        stack_eng.append(float(bind))
                    if sec_e > 0.0:
                        near_if = abs(pos[2] - self.layers[0].z_end) < max(15.0, 0.04 * sec_e)
                        if li == 0 or near_if:
                            if sec_e >= 180.0:
                                cos_sec = math.sqrt(min(1.0, sec_e / max(energy + loss, sec_e)))
                                sec_dir = rotate(
                                    direction,
                                    math.acos(cos_sec),
                                    float(rng.uniform(0.0, 2.0 * math.pi)),
                                )
                                pending.append((pos.copy(), sec_dir, sec_e, None))
                            else:
                                et, eb, sd = _track_low_energy_electron(
                                    pos,
                                    sec_e,
                                    self.layers,
                                    self.film_wf,
                                    self.film_gap,
                                    rng,
                                    film_pts,
                                    film_eng,
                                    film_ch,
                                    stack_xz=stack_xz,
                                    stack_eng=stack_eng,
                                )
                                esc_top += et
                                esc_bot += eb
                                sub_dep += sd
                        else:
                            sub_dep += sec_e
                            if stack_xz is not None and stack_eng is not None:
                                stack_xz.append((float(pos[0]), float(pos[2])))
                                stack_eng.append(float(sec_e))

            if not terminated:
                sub_dep += energy
                if stack_xz is not None and stack_eng is not None and energy > 0:
                    stack_xz.append((float(pos[0]), float(pos[2])))
                    stack_eng.append(float(energy))
        return esc_top, esc_bot, sub_dep

    def simulate_history(
        self,
        history_id: int = 0,
        primary_seed: int = 20261223,
        x0: float = 0.0,
        y0: float = 0.0,
        *,
        record_full_stack: bool = False,
        record_se_branches: bool = False,
    ) -> DiscreteEventHistory:
        rng_flight = stream(primary_seed, history_id, 0)
        rng_int = stream(primary_seed, history_id, 1)
        rng_sec = stream(primary_seed, history_id, 2)

        pos = np.array([float(x0), float(y0), 0.0], dtype=float)
        direction = np.array([0.0, 0.0, 1.0], dtype=float)
        energy = self.E0_eV
        li = 0

        film_pts: list[np.ndarray] = []
        film_eng: list[float] = []
        film_ch: list[int] = []
        se_kin_film: list[float] = []
        stack_xz: list[tuple[float, float]] | None = [] if record_full_stack else None
        stack_eng: list[float] | None = [] if record_full_stack else None
        se_branches: list[np.ndarray] = []
        track = [(pos[0], pos[1], pos[2], energy)]

        esc_top, esc_bot, recoil_tot, sub_elec = 0.0, 0.0, 0.0, 0.0
        n_el, n_inel = 0, 0
        max_z, max_r = 0.0, math.hypot(pos[0], pos[1])
        first_if_r: float | None = None
        termination = "max_events"

        for _ in range(self.max_events):
            if energy <= self.E_cut_eV:
                termination = "cutoff"
                break

            lyr = self.layers[li]
            tbl = self.tables[li]
            el_now, inel_now = tbl.rates(energy)
            maj = max((el_now + inel_now) * self.majorant_multiplier, 1e-9)

            ds = float(rng_flight.exponential(1.0 / maj))
            cz = direction[2]
            boundary = lyr.z_end if cz > 0 else lyr.z_start
            bd = max(0.0, (boundary - pos[2]) / cz) if abs(cz) > 1e-14 else math.inf

            if ds >= bd:
                pos = pos + direction * bd
                next_li = li + (1 if cz > 0 else -1)
                if next_li < 0:
                    pos[2] = 0.0
                    max_r = max(max_r, math.hypot(pos[0], pos[1]))
                    track.append((pos[0], pos[1], pos[2], energy))
                    esc_top += energy
                    energy = 0.0
                    termination = "backscattered"
                    break
                if next_li >= len(self.layers):
                    pos[2] = self.layers[-1].z_end
                    max_z = max(max_z, pos[2])
                    max_r = max(max_r, math.hypot(pos[0], pos[1]))
                    track.append((pos[0], pos[1], pos[2], energy))
                    esc_bot += energy
                    energy = 0.0
                    termination = "transmitted"
                    break
                pos[2] = boundary
                if li == 0 and next_li == 1 and first_if_r is None:
                    first_if_r = math.hypot(pos[0], pos[1])
                li = next_li
                max_z = max(max_z, pos[2])
                max_r = max(max_r, math.hypot(pos[0], pos[1]))
                track.append((pos[0], pos[1], pos[2], energy))
                continue

            pos = pos + direction * ds
            tot_r = el_now + inel_now
            u = float(rng_flight.random()) * maj
            if u >= tot_r:
                continue

            max_z = max(max_z, pos[2])
            max_r = max(max_r, math.hypot(pos[0], pos[1]))

            if u < el_now:
                n_el += 1
                if self.particle_type == "He":
                    theta, recoil = lyr.material.sample_ion_elastic_collision(energy, rng=rng_int)
                    recoil = min(max(float(recoil), 0.0), energy)
                    energy -= recoil
                    recoil_tot += recoil
                else:
                    theta = lyr.material.sample_electron_scattering_angle(energy, rng=rng_int)
                direction = rotate(direction, theta, float(rng_int.uniform(0.0, 2.0 * math.pi)))
                stride = 3 if record_full_stack else 12
                if li == 0 or pos[2] <= 120.0 or n_el % stride == 0:
                    track.append((pos[0], pos[1], pos[2], energy))
            else:
                n_inel += 1
                loss = tbl.sample_energy_loss(energy, rng=rng_int)
                energy -= loss
                local_e = min(loss, tbl.binding_eV)
                sec_e = loss - local_e

                if li == 0:
                    film_pts.append(pos.copy())
                    film_eng.append(local_e)
                    film_ch.append(2 if loss >= 7.5 else 0)
                    if sec_e > 0.0:
                        se_kin_film.append(sec_e)
                else:
                    sub_elec += local_e
                if stack_xz is not None and stack_eng is not None:
                    stack_xz.append((float(pos[0]), float(pos[2])))
                    stack_eng.append(float(local_e))

                if sec_e > 0.0:
                    near_interface = abs(pos[2] - self.layers[0].z_end) < max(12.0, 0.04 * sec_e)
                    if li == 0 or near_interface:
                        cur_branch = (
                            []
                            if (record_se_branches and len(se_branches) < 36 and pos[2] <= 90.0)
                            else None
                        )
                        if self.particle_type == "e" and sec_e >= 180.0:
                            cos_sec = math.sqrt(min(1.0, sec_e / max(energy + loss, sec_e)))
                            sec_dir = rotate(
                                direction,
                                math.acos(cos_sec),
                                float(rng_sec.uniform(0.0, 2.0 * math.pi)),
                            )
                            et, eb, sd = self._transport_fast_secondary_electron(
                                pos,
                                sec_dir,
                                sec_e,
                                rng_sec,
                                film_pts,
                                film_eng,
                                film_ch,
                                stack_xz=stack_xz,
                                stack_eng=stack_eng,
                                branch_xz=cur_branch,
                            )
                        else:
                            et, eb, sd = _track_low_energy_electron(
                                pos,
                                sec_e,
                                self.layers,
                                self.film_wf,
                                self.film_gap,
                                rng_sec,
                                film_pts,
                                film_eng,
                                film_ch,
                                stack_xz=stack_xz,
                                stack_eng=stack_eng,
                                branch_xz=cur_branch,
                            )
                        if cur_branch is not None and len(cur_branch) >= 2:
                            se_branches.append(np.asarray(cur_branch, dtype=np.float32))
                        esc_top += et
                        esc_bot += eb
                        sub_elec += sd
                    else:
                        sub_elec += sec_e
                        if stack_xz is not None and stack_eng is not None:
                            stack_xz.append((float(pos[0]), float(pos[2])))
                            stack_eng.append(float(sec_e))

                stride_in = 4 if record_full_stack else 16
                if li == 0 or pos[2] <= 120.0 or n_inel % stride_in == 0:
                    track.append((pos[0], pos[1], pos[2], energy))

                if self.particle_type == "e" and energy > self.E_cut_eV:
                    sin2 = min(0.99, loss / max(energy + loss, 1.0))
                    theta_in = math.asin(math.sqrt(max(0.0, sin2)))
                    direction = rotate(
                        direction, theta_in, float(rng_int.uniform(0.0, 2.0 * math.pi))
                    )

        if termination == "cutoff" and stack_xz is not None and stack_eng is not None:
            stack_xz.append((float(pos[0]), float(pos[2])))
            stack_eng.append(float(energy))
        track.append((pos[0], pos[1], pos[2], energy))

        return DiscreteEventHistory(
            history_id=int(history_id),
            primary_seed=int(primary_seed),
            particle_type=self.particle_type,
            incident_energy_eV=self.E0_eV,
            residual_primary_eV=float(energy),
            escaped_top_eV=float(esc_top),
            escaped_bottom_eV=float(esc_bot),
            nuclear_recoil_eV=float(recoil_tot),
            substrate_electronic_eV=float(sub_elec),
            film_points_nm=(
                np.asarray(film_pts, dtype=float).reshape(-1, 3)
                if film_pts
                else np.zeros((0, 3), dtype=float)
            ),
            film_energy_eV=(
                np.asarray(film_eng, dtype=float) if film_eng else np.zeros(0, dtype=float)
            ),
            film_channel=(
                np.asarray(film_ch, dtype=np.int8) if film_ch else np.zeros(0, dtype=np.int8)
            ),
            se_initial_energies_eV=(
                np.asarray(se_kin_film, dtype=float) if se_kin_film else np.zeros(0, dtype=float)
            ),
            primary_track_nm=np.asarray(track, dtype=float),
            termination=termination,
            elastic_collisions=n_el,
            inelastic_collisions=n_inel,
            stack_xz_points_nm=(
                np.asarray(stack_xz, dtype=np.float32).reshape(-1, 2)
                if stack_xz
                else np.zeros((0, 2), dtype=np.float32)
            ),
            stack_xz_energy_eV=(
                np.asarray(stack_eng, dtype=np.float32)
                if stack_eng
                else np.zeros(0, dtype=np.float32)
            ),
            se_branches_xz_nm=se_branches,
            max_depth_nm=float(max_z),
            max_radius_nm=float(max_r),
            first_interface_radius_nm=first_if_r,
        )


def simulate_event_bank(
    particle_type: str,
    n_histories: int,
    *,
    preset: str | ResistPreset = "hsq",
    film_thickness_nm: float | None = None,
    resist_density_g_cm3: float | None = None,
    E0_eV: float = 30000.0,
    E_cut_eV: float = 100.0,
    seed: int = 20261223,
    majorant_multiplier: float = 1.0,
    record_full_stack: bool = False,
    n_sample_tracks: int = 40,
) -> dict:
    """Simulate an independent bank of discrete 3D primary + secondary event histories."""
    spec = get_resist_preset(preset) if isinstance(preset, str) else preset
    thickness = spec.default_thickness_nm if film_thickness_nm is None else float(film_thickness_nm)
    rho = spec.density_g_cm3 if resist_density_g_cm3 is None else float(resist_density_g_cm3)

    resist = StoppingMaterial.from_preset(spec, density_g_cm3=rho)
    silicon = StoppingMaterial.silicon()
    layers = [
        StackLayer(0.0, thickness, resist),
        StackLayer(thickness, thickness + 500000.0, silicon),
    ]
    engine = EventTransportEngine(
        layers,
        particle_type=particle_type,
        E0_eV=E0_eV,
        E_cut_eV=E_cut_eV,
        majorant_multiplier=majorant_multiplier,
    )
    histories = [
        engine.simulate_history(
            h,
            primary_seed=seed,
            record_full_stack=record_full_stack,
            record_se_branches=(record_full_stack and h < n_sample_tracks),
        )
        for h in range(n_histories)
    ]

    offsets = np.zeros(n_histories + 1, dtype=np.int64)
    pts_list, eng_list, ch_list, se_list = [], [], [], []
    stack_xz_list, stack_en_list, se_branch_list = [], [], []
    film_totals = np.zeros(n_histories, dtype=float)
    balance_errors = np.zeros(n_histories, dtype=float)
    backscatter = np.zeros(n_histories, dtype=np.int8)

    cursor = 0
    for i, hist in enumerate(histories):
        m = len(hist.film_energy_eV)
        offsets[i] = cursor
        cursor += m
        if m:
            pts_list.append(hist.film_points_nm)
            eng_list.append(hist.film_energy_eV)
            ch_list.append(hist.film_channel)
        if len(hist.se_initial_energies_eV):
            se_list.append(hist.se_initial_energies_eV)
        if record_full_stack and len(hist.stack_xz_energy_eV):
            stack_xz_list.append(hist.stack_xz_points_nm)
            stack_en_list.append(hist.stack_xz_energy_eV)
        if record_full_stack and hist.se_branches_xz_nm and len(se_branch_list) < 160:
            se_branch_list.extend(hist.se_branches_xz_nm[: max(0, 160 - len(se_branch_list))])
        film_totals[i] = hist.film_total_eV
        balance_errors[i] = abs(hist.balance_error_eV)
        backscatter[i] = 1 if hist.termination == "backscattered" else 0
    offsets[n_histories] = cursor

    out = {
        "preset_key": spec.key,
        "particle_type": particle_type,
        "n_histories": n_histories,
        "film_thickness_nm": thickness,
        "resist_density_g_cm3": rho,
        "E0_eV": E0_eV,
        "E_cut_eV": E_cut_eV,
        "seed": int(seed),
        "majorant_multiplier": majorant_multiplier,
        "points_xyz_nm": np.vstack(pts_list) if pts_list else np.zeros((0, 3), dtype=float),
        "energy_eV": np.concatenate(eng_list) if eng_list else np.zeros(0, dtype=float),
        "channel": np.concatenate(ch_list) if ch_list else np.zeros(0, dtype=np.int8),
        "offsets": offsets,
        "se_initial_energies_eV": np.concatenate(se_list) if se_list else np.zeros(0, dtype=float),
        "film_totals_eV": film_totals,
        "max_abs_balance_error_eV": float(balance_errors.max()) if n_histories else 0.0,
        "mean_film_energy_eV": float(film_totals.mean()) if n_histories else 0.0,
        "second_moment_film_energy_eV2": float(np.mean(film_totals**2)) if n_histories else 0.0,
        "zero_film_history_fraction": float(np.mean(film_totals == 0.0)) if n_histories else 0.0,
        "backscatter_fraction": float(backscatter.mean()) if n_histories else 0.0,
        "sample_tracks_nm": [h.primary_track_nm for h in histories[:n_sample_tracks]],
        "sample_track_backscattered": [
            int(h.termination == "backscattered") for h in histories[:n_sample_tracks]
        ],
    }
    if record_full_stack:
        out["stack_xz_points_nm"] = (
            np.vstack(stack_xz_list) if stack_xz_list else np.zeros((0, 2), dtype=np.float32)
        )
        out["stack_xz_energy_eV"] = (
            np.concatenate(stack_en_list) if stack_en_list else np.zeros(0, dtype=np.float32)
        )
        out["se_branches_xz_nm"] = se_branch_list
    return out
