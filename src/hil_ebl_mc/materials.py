"""Literature resist presets, NIST/ICRU-37 stopping powers, and elastic scattering laws.

All presets and constants derive strictly from published open academic literature:
- HSQ T8 cage (H8Si8O12): Sidorkin et al., JVST B 27, L18 (2009) (DOI: 10.1116/1.3182742);
  Winston et al., JVST B 27, 2702 (2009) (DOI: 10.1116/1.3250204).
- Sn12-Oxo nanocluster (C48H116O22Sn12): Fernandez Miguez, Bobbert & Coehoorn,
  J. Appl. Phys. 136, 235702 (2024) (DOI: 10.1063/5.0239120).
- PMMA organic reference ((C5H8O2)n): Huh, Cho & Joy, Ultramicroscopy 168, 28 (2016)
  (DOI: 10.1016/j.ultramic.2016.05.010); Joy, Monte Carlo Modeling (1995).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import re

import numpy as np

NA_AVOGADRO = 6.02214076e23
BOHR_RADIUS_NM = 0.0529177
E_SQ_EV_NM = 1.44
M_ELECTRON_AMU = 5.4858e-4
M_HE_AMU = 4.0026
Z_HE = 2

REFERENCE_ROOT = Path(__file__).resolve().parents[2] / "references/nist"
ARCHIVED_NIST_ELEMENTS = {"H": "H", "C": "C_amorphous", "O": "O", "Si": "Si"}
ELECTRON_LOW_EV = 1000.0
HELIUM_LOW_EV = 1000.0


@dataclass(frozen=True)
class ElementSpec:
    Z: int
    A: float
    mean_excitation_eV: float  # ICRU Report 37 / NIST Table 1


ELEMENTS: dict[str, ElementSpec] = {
    "H": ElementSpec(1, 1.008, 19.2),
    "C": ElementSpec(6, 12.011, 78.0),
    "N": ElementSpec(7, 14.007, 82.0),
    "O": ElementSpec(8, 15.999, 95.0),
    "Si": ElementSpec(14, 28.085, 173.0),
    "Sn": ElementSpec(50, 118.710, 488.0),
}


@dataclass(frozen=True)
class ResistPreset:
    """Published open-literature resist physical and dielectric parameters."""

    key: str
    label: str
    formula: str
    composition: dict[str, int]
    molar_mass_g_mol: float
    density_g_cm3: float
    reactive_sites: int
    default_thickness_nm: float
    gap_eV: float
    binding_eV: float
    plasmon_eV: float
    plasmon_gamma_eV: float
    work_function_eV: float
    activation_energy_eV: float
    dea_boost_factor: float
    radical_delocalization_nm: float
    bond_coupling_kappa: float
    gel_modulus_MPa: float
    doi: str

    def number_density_nm3(self, density_g_cm3: float | None = None) -> float:
        rho = self.density_g_cm3 if density_g_cm3 is None else float(density_g_cm3)
        return float(rho * NA_AVOGADRO / self.molar_mass_g_mol / 1e21)

    def mean_spacing_nm(self, density_g_cm3: float | None = None) -> float:
        return float(self.number_density_nm3(density_g_cm3) ** (-1.0 / 3.0))

    @property
    def total_electrons_per_unit(self) -> float:
        return float(sum(ELEMENTS[s].Z * c for s, c in self.composition.items()))


PRESETS: dict[str, ResistPreset] = {
    "hsq": ResistPreset(
        key="hsq",
        label="HSQ T8 Cage (H8Si8O12)",
        formula="H8 Si8 O12",
        composition={"H": 8, "Si": 8, "O": 12},
        molar_mass_g_mol=424.74,
        density_g_cm3=1.40,
        reactive_sites=8,
        default_thickness_nm=25.0,
        gap_eV=4.6,
        binding_eV=10.2,
        plasmon_eV=21.5,
        plasmon_gamma_eV=9.5,
        work_function_eV=4.6,
        activation_energy_eV=8.0,
        dea_boost_factor=1.25,
        radical_delocalization_nm=0.55,
        bond_coupling_kappa=3.8,
        gel_modulus_MPa=650.0,
        doi="10.1116/1.3182742",
    ),
    "sn12_oxo": ResistPreset(
        key="sn12_oxo",
        label="Sn12-Oxo Nanocluster (C48H116O22Sn12)",
        formula="C48 H116 O22 Sn12",
        composition={"C": 48, "H": 116, "O": 22, "Sn": 12},
        molar_mass_g_mol=2469.94,
        density_g_cm3=1.90,
        reactive_sites=12,
        default_thickness_nm=25.0,
        gap_eV=3.6,
        binding_eV=8.8,
        plasmon_eV=18.8,
        plasmon_gamma_eV=10.5,
        work_function_eV=4.3,
        activation_energy_eV=6.8,
        dea_boost_factor=1.40,
        radical_delocalization_nm=0.60,
        bond_coupling_kappa=3.7,
        gel_modulus_MPa=520.0,
        doi="10.1063/5.0239120",
    ),
    "pmma": ResistPreset(
        key="pmma",
        label="PMMA Reference ((C5H8O2)8)",
        formula="C40 H64 O16",
        composition={"C": 40, "H": 64, "O": 16},
        molar_mass_g_mol=800.96,
        density_g_cm3=1.19,
        reactive_sites=8,
        default_thickness_nm=30.0,
        gap_eV=5.2,
        binding_eV=10.5,
        plasmon_eV=21.0,
        plasmon_gamma_eV=11.0,
        work_function_eV=4.5,
        activation_energy_eV=11.5,
        dea_boost_factor=1.15,
        radical_delocalization_nm=0.85,
        bond_coupling_kappa=3.4,
        gel_modulus_MPa=280.0,
        doi="10.1016/j.ultramic.2016.05.010",
    ),
}


def get_resist_preset(name: str = "hsq") -> ResistPreset:
    key = name.strip().lower().replace("-", "_")
    if key not in PRESETS:
        raise KeyError(f"Unknown resist preset '{name}'. Available: {sorted(PRESETS)}")
    return PRESETS[key]


def _parse_nist_html(path: Path, ncol: int) -> np.ndarray:
    text = re.sub(r"<[^>]+>", " ", path.read_text(errors="replace"))
    pattern = r"(\d\.\d{3}E[+-]\d{2})((?:\s+[-\d.E+]+){%d})" % (ncol - 1)
    rows = [
        [float(m.group(1))] + [float(v) for v in m.group(2).split()]
        for m in re.finditer(pattern, text)
    ]
    data = np.asarray(rows, dtype=float)
    data = data[np.argsort(data[:, 0])]
    _, unique = np.unique(data[:, 0], return_index=True)
    return data[unique]


@lru_cache(maxsize=None)
def load_nist_element_table(program: str, symbol: str, root: str | None = None):
    """Load archived public NIST ESTAR/ASTAR table for H, C, O, or Si."""
    base = REFERENCE_ROOT if root is None else Path(root)
    name = ARCHIVED_NIST_ELEMENTS[symbol]
    path = base / f"{program}_{name}.html"
    if not path.is_file():
        raise FileNotFoundError(f"Missing archived NIST {program.upper()} table: {path}")
    data = _parse_nist_html(path, 7 if program == "astar" else 5)
    if len(data) < 50:
        raise ValueError(f"Unexpectedly short NIST table: {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return data, digest


def _energy(e_eV: float, floor: float = 1.0) -> float:
    val = float(e_eV)
    if not np.isfinite(val) or val <= 0:
        raise ValueError("Particle energy must be finite and positive")
    return max(val, floor)


def _log_interp(x: float, xs: np.ndarray, ys: np.ndarray) -> float:
    return float(np.exp(np.interp(math.log(x), np.log(xs), np.log(ys))))


def _relativistic_bethe_electron_mass_stopping(z: int, a: float, i_eV: float, e_eV: float) -> float:
    """Relativistic Bethe electron collision stopping [MeV cm^2 / g] with Joy-Luo I*."""
    e_val = _energy(e_eV, 50.0)
    mc2 = 510998.95
    tau = e_val / mc2
    beta2 = tau * (tau + 2.0) / (tau + 1.0) ** 2
    f_minus = 1.0 - beta2 + (tau**2 / 8.0 - (2.0 * tau + 1.0) * math.log(2.0)) / (tau + 1.0) ** 2
    i_star = i_eV / (1.0 + 0.85 * i_eV / e_val)
    bracket = math.log(tau**2 * (tau + 2.0) / (2.0 * (i_star / mc2) ** 2)) + f_minus
    return 0.153536 * z / (a * beta2) * max(bracket, 1e-6)


def _analytic_he_electronic_mass_stopping(z2: int, a2: float, i_eV: float, e_eV: float) -> float:
    """Ziegler-Biersack / Lindhard-Scharff + Bethe harmonic He+ stopping [MeV cm^2 / g]."""
    e_val = _energy(e_eV, 10.0)
    v_over_v0 = math.sqrt(e_val / (25000.0 * M_HE_AMU))
    xi_e = Z_HE ** (1.0 / 6.0)
    prefactor = xi_e * 8.0 * math.pi * E_SQ_EV_NM * BOHR_RADIUS_NM
    denom = (Z_HE ** (2.0 / 3.0) + z2 ** (2.0 / 3.0)) ** 1.5
    se_ls_ev_nm2 = prefactor * (Z_HE * z2 / denom) * v_over_v0

    # High-energy Bethe branch smoothly bridged via Biersack-Haggmark harmonic sum
    e_per_amu_ev = e_val / M_HE_AMU
    beta2 = min(0.95, 2.0 * e_per_amu_ev / 931.494e6)
    two_me_v2 = 2.0 * 510998.95 * beta2
    if two_me_v2 > 1.8 * i_eV:
        z_eff = Z_HE * (1.0 - math.exp(-0.92 * v_over_v0 * Z_HE ** (-2.0 / 3.0)))
        se_bethe_mev_cm2_g = (
            0.307075 * (z_eff**2) * z2 / (a2 * max(beta2, 1e-9)) * math.log(two_me_v2 / i_eV)
        )
        n_per_g_nm = NA_AVOGADRO / a2 / 1e21
        se_ls_mev_cm2_g = se_ls_ev_nm2 * n_per_g_nm * 10.0
        return (se_ls_mev_cm2_g * se_bethe_mev_cm2_g) / (se_ls_mev_cm2_g + se_bethe_mev_cm2_g)

    n_per_g_nm = NA_AVOGADRO / a2 / 1e21
    return se_ls_ev_nm2 * n_per_g_nm * 10.0


def _zbl_he_nuclear_mass_stopping(z2: int, a2: float, e_eV: float) -> float:
    """Universal ZBL nuclear mass stopping power [MeV cm^2 / g] for He+ on target (Z2, A2)."""
    e_val = _energy(e_eV, 1.0)
    a_u = 0.8854 * BOHR_RADIUS_NM / (Z_HE**0.23 + z2**0.23)
    eps = (a_u * a2 * e_val) / (Z_HE * z2 * E_SQ_EV_NM * (M_HE_AMU + a2))
    sn_red = math.log(1.0 + 1.1383 * eps) / (
        2.0 * (eps + 0.01321 * (eps**0.21226) + 0.19593 * math.sqrt(eps))
    )
    sn_ev_nm2 = 4.0 * math.pi * a_u * Z_HE * z2 * E_SQ_EV_NM * (M_HE_AMU / (M_HE_AMU + a2)) * sn_red
    n_per_g_nm = NA_AVOGADRO / a2 / 1e21
    return sn_ev_nm2 * n_per_g_nm * 10.0


class StoppingMaterial:
    """Compound/elemental material combining NIST tables, ICRU-37 Bethe/ZBL & Joy elastic laws."""

    def __init__(
        self,
        name: str,
        density_g_cm3: float,
        composition: dict[str, float],
        *,
        preset: ResistPreset | None = None,
        rng=None,
        reference_root: str | Path | None = None,
    ):
        if not np.isfinite(density_g_cm3) or density_g_cm3 <= 0:
            raise ValueError("Material density must be finite and positive")
        if not composition or any(k not in ELEMENTS for k in composition):
            raise ValueError("Composition must contain supported elements")
        if any(not np.isfinite(v) or v <= 0 for v in composition.values()):
            raise ValueError("Composition counts must be finite and positive")

        self.name = name
        self.density = float(density_g_cm3)
        self.composition = dict(composition)
        self.preset = preset
        self.rng = np.random.default_rng(rng)

        total_atoms = sum(composition.values())
        self.fractions = {k: v / total_atoms for k, v in composition.items()}
        self.avg_A = sum(self.fractions[k] * ELEMENTS[k].A for k in self.fractions)
        self.avg_Z = sum(self.fractions[k] * ELEMENTS[k].Z for k in self.fractions)

        self.N_density = self.density * 1e-21 * NA_AVOGADRO / self.avg_A
        self.elem_N = {k: self.fractions[k] * self.N_density for k in self.fractions}
        self.mass_fractions = {
            k: self.fractions[k] * ELEMENTS[k].A / self.avg_A for k in self.fractions
        }

        self._symbols = tuple(self.fractions)
        self._atomic_numbers = np.array([ELEMENTS[k].Z for k in self._symbols], dtype=float)
        self._atomic_masses = np.array([ELEMENTS[k].A for k in self._symbols], dtype=float)
        self._number_densities = np.array([self.elem_N[k] for k in self._symbols], dtype=float)

        root = None if reference_root is None else str(reference_root)
        self.source_sha256: dict[str, str] = {}
        self._estar: dict[str, np.ndarray] = {}
        self._astar: dict[str, np.ndarray] = {}
        for symbol in self.fractions:
            if symbol in ARCHIVED_NIST_ELEMENTS:
                e_data, e_dig = load_nist_element_table("estar", symbol, root)
                a_data, a_dig = load_nist_element_table("astar", symbol, root)
                self._estar[symbol] = e_data
                self._astar[symbol] = a_data
                self.source_sha256[f"estar_{symbol}"] = e_dig
                self.source_sha256[f"astar_{symbol}"] = a_dig

        self._electron_low_ratio = self._electron_mass_high(ELECTRON_LOW_EV) / self._bethe_mass(
            ELECTRON_LOW_EV
        )
        self._he_low_value = self._he_elec_mass_high(HELIUM_LOW_EV)

    def _bethe_mass(self, e_eV: float) -> float:
        return sum(
            self.mass_fractions[s]
            * _relativistic_bethe_electron_mass_stopping(
                ELEMENTS[s].Z, ELEMENTS[s].A, ELEMENTS[s].mean_excitation_eV, e_eV
            )
            for s in self.fractions
        )

    def _electron_mass_high(self, e_eV: float) -> float:
        total = 0.0
        for s, w in self.mass_fractions.items():
            if s in self._estar:
                d = self._estar[s]
                total += w * _log_interp(e_eV / 1e6, d[:, 0], d[:, 1])
            else:
                el = ELEMENTS[s]
                total += w * _relativistic_bethe_electron_mass_stopping(
                    el.Z, el.A, el.mean_excitation_eV, e_eV
                )
        return total

    def _he_elec_mass_high(self, e_eV: float) -> float:
        total = 0.0
        for s, w in self.mass_fractions.items():
            if s in self._astar:
                d = self._astar[s]
                total += w * _log_interp(e_eV / 1e6, d[:, 0], d[:, 1])
            else:
                el = ELEMENTS[s]
                total += w * _analytic_he_electronic_mass_stopping(
                    el.Z, el.A, el.mean_excitation_eV, e_eV
                )
        return total

    def _he_nuc_mass(self, e_eV: float) -> float:
        total = 0.0
        for s, w in self.mass_fractions.items():
            el = ELEMENTS[s]
            if s in self._astar and e_eV >= HELIUM_LOW_EV:
                d = self._astar[s]
                total += w * _log_interp(e_eV / 1e6, d[:, 0], d[:, 2])
            elif s in self._astar:
                d = self._astar[s]
                ref = _log_interp(HELIUM_LOW_EV / 1e6, d[:, 0], d[:, 2])
                ratio = ref / _zbl_he_nuclear_mass_stopping(el.Z, el.A, HELIUM_LOW_EV)
                total += w * ratio * _zbl_he_nuclear_mass_stopping(el.Z, el.A, e_eV)
            else:
                total += w * _zbl_he_nuclear_mass_stopping(el.Z, el.A, e_eV)
        return total

    def electron_stopping(self, e_eV: float) -> float:
        """Linear electron collision stopping power [eV/nm]."""
        e_val = float(e_eV)
        if not np.isfinite(e_val) or e_val <= 0:
            raise ValueError("Electron energy must be finite and positive")
        if e_val >= ELECTRON_LOW_EV:
            mass = self._electron_mass_high(e_val)
        else:
            mass = self._electron_low_ratio * self._bethe_mass(max(e_val, 50.0))
        return float(self.density * mass / 10.0)

    def _electron_elastic_components(self, e_eV: float):
        """Self-consistent relativistic screened-Rutherford rates [nm^-1] & screening."""
        e_keV = _energy(e_eV, 100.0) / 1000.0
        z = self._atomic_numbers
        alpha = 3.4e-3 * z**0.67 / e_keV
        rel = ((e_keV + 511.0) / (e_keV + 1024.0)) ** 2
        sigma_cm2 = 5.21e-21 * z**2 / e_keV**2 * 4.0 * np.pi / (alpha * (1.0 + alpha)) * rel
        return self._number_densities * sigma_cm2 * 1e14, alpha

    def electron_scattering_cross_section(self, e_eV: float) -> float:
        rates, _ = self._electron_elastic_components(e_eV)
        return float(rates.sum())

    def electron_transport_cross_section(self, e_eV: float) -> float:
        rates, alphas = self._electron_elastic_components(e_eV)
        mean = 2.0 * alphas * ((1.0 + alphas) * np.log1p(1.0 / alphas) - 1.0)
        return float(np.dot(rates, mean))

    def sample_electron_scattering_angle(self, e_eV: float, rng=None) -> float:
        rates, alphas = self._electron_elastic_components(e_eV)
        rng = self.rng if rng is None else rng
        idx = int(rng.choice(len(rates), p=rates / rates.sum()))
        alpha = alphas[idx]
        u = float(rng.random())
        cos_theta = 1.0 - (2.0 * alpha * u) / (1.0 + alpha - u)
        return float(np.arccos(np.clip(cos_theta, -1.0, 1.0)))

    def ion_electronic_stopping(self, e_eV: float) -> float:
        """Linear He+ electronic stopping power [eV/nm]."""
        e_val = _energy(e_eV)
        if e_val >= HELIUM_LOW_EV:
            mass = self._he_elec_mass_high(e_val)
        else:
            mass = self._he_low_value * math.sqrt(e_val / HELIUM_LOW_EV)
        return float(max(self.density * mass / 10.0, 1e-6))

    def ion_nuclear_stopping(self, e_eV: float) -> float:
        """Linear He+ nuclear stopping power [eV/nm]."""
        return float(max(self.density * self._he_nuc_mass(_energy(e_eV)) / 10.0, 1e-5))

    @staticmethod
    def _screened_mean_sin2(alpha: float) -> float:
        if alpha > 1e4:
            inv = 1.0 / alpha
            return 0.5 - inv / 6.0 + inv**2 / 12.0 - inv**3 / 20.0
        return alpha * ((1.0 + alpha) * np.log1p(1.0 / alpha) - 1.0)

    def _mean_sampled_recoil(self, e_eV: float) -> float:
        energy = _energy(e_eV)
        weighted, rate_sum = 0.0, 0.0
        for symbol, n_dens in self.elem_N.items():
            el = ELEMENTS[symbol]
            m2, z2 = el.A, el.Z
            e_cm = m2 * energy / (M_HE_AMU + m2)
            radius = 0.8854 * BOHR_RADIUS_NM / (Z_HE**0.23 + z2**0.23)
            alpha = (Z_HE * z2 * E_SQ_EV_NM / (4.0 * e_cm * radius)) ** 2
            rate = n_dens * 4.0 * math.pi * radius**2 / (1.0 + alpha)
            t_max = 4.0 * M_HE_AMU * m2 * energy / (M_HE_AMU + m2) ** 2
            weighted += rate * t_max * self._screened_mean_sin2(alpha)
            rate_sum += rate
        return weighted / max(rate_sum, 1e-300)

    def ion_elastic_cross_section(self, e_eV: float) -> float:
        energy = _energy(e_eV)
        mean_rec = max(self._mean_sampled_recoil(energy), 1e-12)
        return float(np.clip(self.ion_nuclear_stopping(energy) / mean_rec, 1e-4, 50.0))

    def sample_ion_elastic_collision(self, e_eV: float, rng=None) -> tuple[float, float]:
        """Sample He+ two-body screened-Rutherford lab scattering angle [rad] and recoil [eV]."""
        energy = _energy(e_eV)
        elems = list(self.fractions.keys())
        sigmas, alphas = [], []
        for elem in elems:
            el = ELEMENTS[elem]
            z2, m2 = el.Z, el.A
            e_cm = (m2 / (M_HE_AMU + m2)) * energy
            a_u = 0.8854 * BOHR_RADIUS_NM / (Z_HE**0.23 + z2**0.23)
            alpha = (Z_HE * z2 * E_SQ_EV_NM / (4.0 * e_cm * a_u)) ** 2
            alphas.append(alpha)
            sigmas.append(self.fractions[elem] * (4.0 * math.pi * a_u**2) / (1.0 + alpha))

        probs = np.array(sigmas) / sum(sigmas)
        rng = self.rng if rng is None else rng
        idx = int(rng.choice(len(elems), p=probs))
        alpha = alphas[idx]
        m2 = ELEMENTS[elems[idx]].A

        u = float(rng.random())
        cos_cm = float(np.clip(1.0 - (2.0 * alpha * u) / (1.0 + alpha - u), -1.0, 1.0))
        t_recoil = (4.0 * M_HE_AMU * m2 / (M_HE_AMU + m2) ** 2) * energy * (1.0 - cos_cm) / 2.0
        gamma = M_HE_AMU / m2
        cos_lab = (cos_cm + gamma) / math.sqrt(1.0 + 2.0 * gamma * cos_cm + gamma**2)
        return float(np.arccos(np.clip(cos_lab, -1.0, 1.0))), float(t_recoil)

    @classmethod
    def from_preset(cls, preset: str | ResistPreset = "hsq", *, density_g_cm3: float | None = None):
        spec = get_resist_preset(preset) if isinstance(preset, str) else preset
        rho = spec.density_g_cm3 if density_g_cm3 is None else float(density_g_cm3)
        return cls(spec.label, rho, spec.composition, preset=spec)

    @classmethod
    def silicon(cls):
        return cls("Si", 2.33, {"Si": 1})
