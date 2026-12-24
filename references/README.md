# Public NIST ESTAR & ASTAR Stopping-Power Tables

`references/nist/` archives public standard elemental stopping-power tables from the [NIST Physical Measurement Laboratory Star Database](https://physics.nist.gov/PhysRefData/Star/Text/intro.html) for `H`, amorphous `C`, `O`, and `Si`:

- `estar_*.html` / `estar_*.csv`: NIST ESTAR electron collision and radiative stopping powers (`MeV cm^2 / g`).
- `astar_*.html` / `astar_*.csv`: NIST ASTAR helium-ion electronic and nuclear stopping powers (`MeV cm^2 / g`).
- `retrieval_manifest.json`: Source URLs, query grids, and SHA-256 checksums verified at runtime by `hil_ebl_mc.materials`.

For heavy metal-oxide cluster elements not included in the compact 4-element HTML archive (such as `Sn`, `Z = 50`, `A = 118.710`), `hil_ebl_mc.materials` uses the published ICRU Report 37 / NIST X-Ray Mass Attenuation Table 1 mean excitation energy (`I_Sn = 488.0 eV`) with relativistic Bethe collision stopping and universal ZBL nuclear stopping.
