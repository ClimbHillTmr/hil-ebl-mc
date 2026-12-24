# HIL-EBL-MC (`v0.2.0`)

Clean-room open-source multiscale physics package and subtractive interactive workbench comparing sub-10 nm **30 keV He⁺ helium-ion lithography (HIL)** against **30 / 100 keV electron-beam lithography (EBL)** across event-by-event Woodcock ionization cascades, three-dimensional molecular-cluster percolation, Parseval rough-edge power spectra, and specular Parratt X-ray reflectivity.

The interactive web workbench (`web/`) and programmatic vector figure exporter (`hil_ebl_mc.visuals`) follow the **Google Gemini DemoLab** (`research-visuals` + `gemini-frontend-design`) subtractive visualization grammar: uniform `#FFFFFF` gallery light and `#0B0D11` matte dark grounds, `1px` quiet hairlines, two-font typography (`DM Sans` with `tabular-nums` plus `JetBrains Mono` strictly for code), `paint-order: stroke` ground halos, leader-dotted transparent hardware cutaways, and native Markdown/HTML benchmark matrices.

![Ionization cascades in resist and silicon (Gallery Light)](docs/assets/01_ionization_cascades.svg)

*Sources: Archived public NIST ESTAR/ASTAR stopping tables (`references/nist/`); Huh, Cho and Joy, Ultramicroscopy 168, 28 (2016).*

![Matte keynote dark sensitivity shift and Parseval PSD](docs/assets/00_keynote_dark_sensitivity_psd.svg)

*Matte keynote dark (`#0B0D11`) theme rendering the ~90x half-thickness gelation sensitivity shift and Parseval-calibrated rough-edge power spectrum.*

## Subtractive Physics Visual Suite (`hil_ebl_mc.visuals`)

All vector figures below are generated deterministically from `python3 scripts/cli.py --preset hsq --visuals-dir docs/assets` without external plotting frameworks, card cages, or raster chart boxes:

![Three-dimensional cluster percolation morphology](docs/assets/02_percolation_morphology.svg)

*Sources: Sidorkin et al., J. Vac. Sci. Technol. B 27, L18 (2009); Tanaka, Morigami and Atoda, Jpn. J. Appl. Phys. 32, 6059 (1993).*

![Gelation contrast shift and Parseval rough-edge PSD](docs/assets/03_sensitivity_and_psd.svg)

*Sources: Winston et al., J. Vac. Sci. Technol. B 27, 2702 (2009); Palasantzas, Phys. Rev. B 48, 14472 (1993).*

![Specular Parratt X-ray reflectivity across literature resists](docs/assets/04_parratt_xrr_reflectivity.svg)

*Sources: Parratt, Phys. Rev. 95, 359 (1954); Fernandez Miguez, Bobbert and Coehoorn, J. Appl. Phys. 136, 235702 (2024).*

## Published Literature Resist Benchmarks

| Resist benchmark | Formula | Density (g/cm³) | Cluster pitch a₀ (nm) | Reactive sites | Default h (nm) | Primary reference |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **HSQ T8 cage** | `H8Si8O12` | 1.40 | 0.80 | 8 `Si-H` | 25.0 | Sidorkin et al., *JVST B* **27**, L18 (2009) · [10.1116/1.3182742](https://doi.org/10.1116/1.3182742) |
| **Sn₁₂-Oxo cluster** | `C48H116O22Sn12` | 1.90 | 1.30 | 12 `Bu-Sn` | 25.0 | Fernandez Miguez et al., *J. Appl. Phys.* **136**, 235702 (2024) · [10.1063/5.0239120](https://doi.org/10.1063/5.0239120) |
| **PMMA reference** | `(C5H8O2)8` | 1.19 | 1.04 | 8 ester | 30.0 | Huh, Cho & Joy, *Ultramicroscopy* **168**, 28 (2016) · [10.1016/j.ultramic.2016.05.010](https://doi.org/10.1016/j.ultramic.2016.05.010) |

## Quick Start & Reproducible CLI

```bash
# Install package and dev tools
python3 -m pip install -e ".[dev]"

# Run physical invariant, DemoLab SVG grammar, and clean-room compliance tests
pytest -q
ruff check src scripts tests
python3 scripts/audit_oss_compliance.py

# Run benchmark and export subtractive SVG figures + standalone report.html
python3 scripts/cli.py --preset hsq --histories 120 --repeats 6 --visuals-dir docs/assets

# Serve the zero-dependency DemoLab browser workbench locally
python3 -m http.server 8080 --directory web
```

## Repository Layout

- `src/hil_ebl_mc/materials.py` : Literature resist presets, archived public NIST ESTAR/ASTAR stopping loaders (`H`, `C`, `O`, `Si`), relativistic Bethe / Lindhard-Scharff / ZBL stopping, and screened Rutherford scattering.
- `src/hil_ebl_mc/transport.py` : Woodcock rejection event-by-event discrete ionization transport with sub-$10^{-9}\text{ eV}$ per-history energy conservation.
- `src/hil_ebl_mc/percolation.py` : Three-dimensional lattice activation, substrate-anchored six-neighbor percolation dissolution, and Tanaka elasto-capillary collapse index $\Lambda_{\text{cap}}$.
- `src/hil_ebl_mc/metrology.py` : Spanning-contour extraction, Parseval-calibrated one-sided $\text{PSD}(f)$, Palasantzas shot-noise subtraction, and analytical ORSO Fresnel-Parratt Cu $K_\alpha$ XRR.
- `src/hil_ebl_mc/visuals.py` : Zero-DOM DemoLab (`research-visuals` + `gemini-frontend-design`) subtractive SVG and standalone HTML report generator (`light` `#FFFFFF` and `dark` `#0B0D11` skins).
- `web/` : Client-side Float64 interactive DemoLab browser workbench (`index.html`, `styles.css`, `app.js`, `assets/beam-stack-cutout.webp`).
- `docs/assets/` : Deterministically generated subtractive SVG figures and multi-theme workbench previews.
- `scripts/audit_oss_compliance.py` : Fail-closed clean-room compliance gate verifying orphan history, zero blocked SHA-256 digests across files and Git blobs, and resolving Markdown links.

## Clean-Room & License Scope

Released under the [MIT License](LICENSE). All physical constants, stopping tables, and resist presets derive exclusively from peer-reviewed open academic publications and public NIST reference data.
