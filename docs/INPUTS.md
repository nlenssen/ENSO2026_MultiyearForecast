# Inputs: the files the chain starts from

The chain (`steps/s00` to `s13`) reads 1,880 files, 95 GB in all, that were made or collected before this
repository. Each is pinned by path, size and sha256 in one of three lists in `inputs/`. No step looks for "the
latest file" in a folder: `enso2026/inputs.py` hands out the listed paths, and step `s00` checks every file against
its size and sha256; `jobs/submit_all.sh` runs the other steps only after it has passed.

The paths are those of NCAR's glade file system, where the paper was made. To run the chain elsewhere, obtain the
files (sources below), put your paths in the lists, set the paths of the six supplied files in
`enso2026/settings.py` (the block "Files supplied by other people") to the same ones, and run step `s00`: it passes only if every file is
byte-identical to the one used for the paper. The two figures and their numbers need none of this: they are made
from the data bundle alone (`docs/DATA_BUNDLE.md`, `docs/REPRODUCE.md`).

## `inputs/start_files.csv`: control runs (207 files, 60 GB)

Columns: `set, name, kind, field, path, bytes, sha256`.

| Set | Field | Files | What they are |
|---|---|---|---|
| `expanded` | `tos`, `zos` | 84 | Monthly SST and sea-level anomalies of the 42 piControl runs of the forecast library, global 2° grid. `kind` `paper2024`: the 9 files of Lenssen et al. (2024). `kind` `cmip6`: the 33 runs processed for this study |
| `toride_library` | `tos`, `zos` | 66 | The same for the 33 library runs of the cross-model test. `kind` `cmip6`: processed with `record/cmip6_process.py`, as the 33 of the forecast library (many are the same files). `kind` `toride`: processed with `record/process_run.py` for this set |
| `toride_library` | `d20` | 33 | Monthly depth of the 20 °C isotherm, mean over 5°S-5°N, 120°E-80°W (the thermocline index of the XRO). `kind` says where it comes from: potential temperature on `glade`, downloaded from ESGF (`download`) or read from ESGF through OPeNDAP (`esgf`); or the model's own `t20d` |
| `toride_validation` | `tos`, `zos` | 16 | The same anomalies for the 8 validation runs |
| `toride_validation` | `d20` | 8 | Their monthly thermocline index, from potential temperature |

Source: CMIP5 and CMIP6 piControl output (ESGF, the Pangeo cloud store, the mirror on glade), processed as
`docs/METHODS.md`, section 3, describes, by the scripts in `record/`. The anomaly files are not public; the model
output they are made from is.

## `inputs/raw_files.csv`: observations (1,667 files, 34 GB)

Columns: `group, path, bytes, sha256`.

| Group | Files | What they are | Source |
|---|---|---|---|
| `ersstv5` | 2 | ERSSTv5 monthly SST, January 1854 to September 2026 in one file, and October 2026 | NOAA NCEI (the first file is the copy of the NCAR Climate Analysis Section) |
| `oras5_zos_cas` | 1 | ORAS5 dynamic sea level 1958-2024 on the ORCA025 grid, global mean removed | ECMWF ORAS5; the file was prepared at NCAR (F. Castruccio) |
| `oras5_sossheig` | 34 | ORAS5 sea surface height, monthly files from January 2024 | Copernicus CDS, `reanalysis-oras5` |
| `oras5_sosstsst` | 826 | ORAS5 sea surface temperature, monthly files from January 1958 | Copernicus CDS, `reanalysis-oras5` |
| `oras5_z20` | 804 | ORAS5 depth of the 20 °C isotherm, monthly files 1958-2024 | ECMWF ORAS5 (copy of the NCAR Climate Analysis Section) |

## `inputs/third_party_files.csv`: files supplied by other people (6 files, 0.6 GB)

Columns: `group, path, bytes, sha256`.

| Group | File | What it is | In the data bundle |
|---|---|---|---|
| `toride` | `nino34_seasonal_month10_obs_fs30ext_pred48.nc` | K. Toride: AI-optimized analogs of every October start 1958-2026, to 48 months | Yes, unchanged |
| `toride` | `nino34_seasonal_month10_obs_fs30ext.nc` | K. Toride: the same, first delivery, to 36 months | Yes, unchanged |
| `toride` | `nino34_seasonal_month10_val.nc` | K. Toride: AI-optimized analogs of the October starts of his 8 validation runs | No (389 MB); the scores made from it are |
| `tongtong` | `xro_indices_1979_2026.nc` | T. Xu: the ten observed XRO indices, 1979 to October 2026 | No; the forecast made from it is |
| `tongtong` | `xro_real_time_2023-2026_1000Members.nc` | T. Xu: her XRO forecasts; read by `tests/test_xro_supplied.py` only | No |
| `nmme` | `ONI_OISST_ALLmodels_bystart.nc` | M. L'Heureux (NOAA Climate Prediction Center): NMME forecasts of the ONI by start month | Yes, unchanged |

One more thing is read by a test only and is pinned nowhere: the published CSLIM folder of Vimont, Zweifel and
Vizcarra (2026, Zenodo) for `tests/test_cslim_reference.py` (environment variable `VIMONT_CSLIM`).

## Vendored code

`third_party/XRO`: the XRO package of S. Zhao, version 1.0.4, unchanged (CC BY 4.0; `third_party/XRO/README.md`).
`third_party/fonts`: Liberation Sans 1.07.4 (`third_party/fonts/README.md`).
