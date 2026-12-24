# HIL-EBL-MC · Helium-Ion vs Electron-Beam Multiscale Monte Carlo & 3D Percolation Workbench

Clean-room open-source multiscale lithography simulator and single-screen browser workbench comparing **`30 keV He+` Helium-Ion Lithography (`HIL`)** against **`30 / 100 keV e-` Electron-Beam Lithography (`EBL`)** across published ultrathin resist systems on silicon substrates.

**面向 `30 keV He+` 氦离子束光刻（HIL）与 `30 / 100 keV` 电子束光刻（EBL）物理机制对比的 Clean-Room 开源多尺度蒙特卡洛与三维分子团簇逾渗工作台（MIT 许可，零后端纯浏览器实时仿真 + 模块化 Python 科学计算包）。**

## Highlights · 核心特性

1. **Event-by-Event Woodcock Discrete Ionization Transport (`src/hil_ebl_mc/transport.py`)**
   Couples public [NIST ESTAR & ASTAR stopping-power tables](https://physics.nist.gov/PhysRefData/Star/Text/intro.html) (`references/nist/`) and ICRU Report 37 parameters with relativistic screened-Rutherford elastic scattering (Joy, 1995), Rudd soft-dipole / Mermin-plasmon single-event energy-loss sampling, `< 180 eV` 3D secondary-electron (SE) DEA/DI cascades, and fast $\delta$-ray branches—maintaining per-history energy closure within $\le 10^{-10}$ without fixed energy-packet variance artifacts.
2. **3D Molecular Cage/Cluster Percolation & Capillary Collapse Screening (`src/hil_ebl_mc/percolation.py`)**
   Models discrete 3D molecular cage/cluster activation, 18-neighbor cooperative crosslinking, Si-substrate-anchored connected-component gel survival, flood-exposure Normalized Remaining Thickness (NRT) contrast curves ($D_g, D_{50}, D_{85}, \gamma$), and the Tanaka–Mack dimensionless cantilever elasto-capillary collapse gate ($\Lambda_{\mathrm{cap}}$).
3. **Parseval-Exact One-Sided `PSD(f)` & Unbiased LER Metrology (`src/hil_ebl_mc/metrology.py`)**
   Extracts topological spanning line-edge contours $x_L(y), x_R(y)$, computes one-sided discrete $\mathrm{PSD}(f)$ satisfying exact Parseval variance closure, fits Palasantzas self-affine roughness parameters ($\mathrm{PSD}(0), \xi, H$) with high-frequency shot-noise floor subtraction, and provides an analytical [ORSO Parratt + Névot–Croce](https://www.reflectometry.org/learn/3_reflectometry_slab_models/how_we_calculate_the_reflectivity_of_a_slab_model.html) specular XRR slab calculator.
4. **Zero-Dependency `100dvh` Browser Live Workbench (`web/`)**
   Runs 100% client-side `Float64Array` Monte Carlo trajectories, 3D Union-Find gel percolation, flood NRT curves, and Radix-2 FFT `PSD(f)` spectral fitting in `< 100 ms` in the browser with Shoreline solar day/night themes, bilingual `ZH / EN` switching, and watermark-free `SVG / CSV / JSON` exports.

## Published Literature Resist Presets · 公开文献抗蚀剂基准

| Preset Key | Material System | Stoichiometry & Density | Effective Spacing & Sites | Primary Literature Reference |
| :--- | :--- | :--- | :--- | :--- |
| `hsq` *(default)* | Hydrogen Silsesquioxane T8 Cage | `H8Si8O12` (`424.74 g/mol`, `1.40 g/cm³`, `25 nm`) | `a0 = 0.80 nm`, `8` `Si–H` sites | Sidorkin et al., *JVST B* **27**, L18 (2009); Winston et al., *JVST B* **27**, 2702 (2009) |
| `sn12_oxo` | Tin-Oxo Nanocluster Cage | `C48H116O22Sn12` (`2469.94 g/mol`, `1.90 g/cm³`, `25 nm`) | `a0 = 1.29–1.32 nm`, `12` butyl ligands | [Fernández Míguez et al., *J. Appl. Phys.* **136**, 235702 (2024)](https://doi.org/10.1063/5.0239120) |
| `pmma` | PMMA Organic Reference | `(C5H8O2)8` (`800.96 g/mol`, `1.19 g/cm³`, `30 nm`) | `a0 = 1.04 nm` block (`0.52 nm` monomer) | [Huh, Cho & Joy, *Ultramicroscopy* **168**, 28–33 (2016)](https://doi.org/10.1016/j.ultramic.2016.05.010) |

Additional theoretical background: [Kozawa, *JJAP* **51**, 086504 (2012)](https://doi.org/10.1143/JJAP.51.086504); [Zhuang et al., *Nanotechnology* **35**, 495301 (2024)](https://doi.org/10.1088/1361-6528/ad6e88); Palasantzas, *Phys. Rev. B* **48**, 14472 (1993).

## Quick Start · 快速开始

```bash
# Install in editable mode with test/lint dependencies
pip install -e ".[dev]"

# Run a 30 keV He+ HIL vs 30 keV e- EBL benchmark on 25 nm HSQ
python3 scripts/cli.py --preset hsq --cad-nm 8 --ebl-keV 30

# Preview the zero-dependency interactive browser workbench locally
python3 -m http.server 8080 --directory web

# Run clean-room compliance audit, linter, JS syntax check, and unit tests
python3 scripts/audit_oss_compliance.py && ruff check src scripts tests && pytest -q && node --check web/app.js
```

## Clean-Room & Scientific Scope Notice · 开源与科学边界声明

This repository is an independent clean-room MIT open-source educational and mechanistic forward-modeling package built strictly from published academic equations and public [NIST Star](https://physics.nist.gov/PhysRefData/Star/Text/intro.html) reference tables (`references/README.md`). Reaction cross-sections and capillary collapse moduli are literature-informed mechanistic priors rather than foundry-calibrated process recipes. Author homepage: [climbhilltmr.github.io](https://climbhilltmr.github.io/).

## License

Released under the [MIT License](LICENSE).
