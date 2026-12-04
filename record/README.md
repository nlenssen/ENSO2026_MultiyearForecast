# Record of the processing before this repository

The chain of this repository starts from the files pinned in `inputs/*.csv` (`docs/INPUTS.md`). The scripts in this
folder made those files, in the research repository of the study. They are copied unchanged, as a record of what
was done. They are not part of the chain, they are not tested here, and they do not run here: they import modules of
the research repository (`config`, `core`, `common`), read catalogs that are not included, and download from servers
whose content changes.

| Script | Made |
|---|---|
| `cmip6_process.py` | The 33 control runs of the forecast library that were processed for this study: monthly `tos` and `zos` of a piControl run to global 2° anomalies (`cdo remapcon`, longest common stretch of whole years, sea level minus its global mean, anomalies from the full-record mean of each calendar month) |
| `process_run.py` | The same chain for the runs of K. Toride's library and validation sets |
| `fetch_esgf.py` | Download of `tos` and `zos` from ESGF for the runs that neither the cloud store nor glade holds completely |
| `d20.py` | The thermocline index (depth of the 20 °C isotherm, 5°S-5°N, 120°E-80°W) of the 8 validation runs, from monthly potential temperature on the model grid |
| `library_d20.py` | The same index for the library runs: from potential temperature on glade or ESGF, or from the model's own `t20d` |
| `fetch_missing.py` | The one potential-temperature file of the validation runs that glade lacked |
| `fetch_obs.py` | Download of the ERSSTv5 months after the end of the copy on glade (and of GODAS sea level, which this study does not use) |

The nine library files of Lenssen et al. (2024) (`EXPANDED_FROM_PAPER2024` in `enso2026/settings.py`) were made
for that paper; no script for them is on record here (`docs/METHODS.md`, section 3).
