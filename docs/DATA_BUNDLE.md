# The data bundle: `figure_inputs/`

The bundle is the folder `figure_inputs/` of the repository, as step `s12` wrote it for the paper: 13 files, 72 MB,
and `SHA256SUMS`, their checksums (`sha256sum -c SHA256SUMS` in that folder). It holds everything the figure
step (`steps/s13_figures.py`) reads, so both figures and every number of `paper/numbers.txt` can be made from it
without the 95 GB of inputs (`docs/REPRODUCE.md`). Step `s12` is a mechanical reduction of the products of steps
`s01` to `s11`: it selects and copies, it computes nothing new.

All Niño3.4 values are in K (anomalies) or °C (full values). `lead` counts months from the October of a start to a
month or to the center month of a 3-month mean; `event` or `start` is the year of an October start. Winters are
indexed from 0 = the winter that begins with the start (winter 1 of the paper); the one exception is
`xro_hindcasts.nc`, whose `winter` coordinate holds the paper's numbers 2 and 3.

## Files made by this repository

| File | Variables | From |
|---|---|---|
| `observed_nino34.nc` | `nino34_raw (n34_time)`: monthly Niño3.4 of ERSSTv5 on the 2° grid, January 1854 to October 2026, full value, with `n34_year`, `n34_month`. `nino34_obs`, `nino34_obs_monthly (event, lead)`: 3-month means and monthly values from 33 months before to 63 months after every October start 1958-2026, anomalies from the 30 years before each year | `s02`, `s04` |
| `oras5_nino34.nc` | `nino34 (time)`: monthly Niño3.4 of the ORAS5 sea surface temperature, January 1958 to October 2026, full value | `s01` |
| `model_october_starts.nc` | Every October of the 42 control runs that leaves room for 63 leads after it (33,135 starts): `model_index`, `start_index`, `start_nino34`, `start_z` (size in the run's standard deviations), `truth_peak (start, winter)`: the NDJ means that followed | `s05` |
| `ma_forecasts.nc` | `nino34_analog (event, model, rank, lead)`: Niño3.4 (3-month means) of the 15 closest analogs in each of the 42 runs, for every October start 1958-2026, in each run's own kelvin | `s04` |
| `cslim_forecast_2026.nc` | The CSLIM forecast of October 2026 (trained 1958-2022, anomalies from 1991-2020): `nino34_member (event, member, lead_fc)`: 100,000 members, 3-month means (22 MB); `nino34_mean`: the deterministic forecast; `nino34_obs`, `nino34_obs_monthly`: the observed index around the start; `start_from_pcs`, `reference_offset`, `resid_sd`. The monthly values of the members are in the product of step `s07` only | `s07` |
| `cslim_crossval.nc` | `winter_member (start, member, winter)`: NDJ means of the 1,000 members of the cross-validated CSLIM forecasts of the October starts 1958-2022 (sliding climatology) | `s07` |
| `cslim_after_training.nc` | `nino34_member (event, member, lead_fc)`: CSLIM forecasts of the October starts after the training years (2023-2026), sliding climatology. Read by the code; nothing of it is drawn | `s07` |
| `xro_forecast_2026.nc` | `Nino34 (init, lead, member)`: monthly Niño3.4 of the 1,000 members of the XRO forecast of October 2026, to 48 months, anomalies from 1991-2020 | `s10` |
| `xro_hindcasts.nc` | `nino34 (start, member, winter)`: NDJ means of winters 2 and 3 of the 1,000 members of the XRO hindcasts of the October starts 1965, 1972, 1982, 1997, 2015, 2023; a dropped member is NaN | `s10` |
| `cross_model_scores.json` | Figure 2 (c): for each method, and for the MMM (the mean of the four methods' cross-model forecasts), the number of starts and the MSESS and RPSS of winters 2 and 3, each as value, 5 % and 95 %; the block `every_start` holds the same for every October start of the validation runs (the dashes of the panel); the names of the 33 library runs and of the run left out | `s11` |

These ten files are licensed under the Creative Commons Attribution 4.0 International license (CC BY 4.0). They
derive from ERSSTv5 (NOAA), ORAS5 (ECMWF / Copernicus), control runs of climate models (CMIP5, CMIP6 and three
models of the NMME), the observed index file of T. Xu (the XRO forecast) and K. Toride's forecasts of his
validation runs (the AI-MA row of `cross_model_scores.json`).

## Sources of the data and their terms

| Source | Where it enters the bundle | Terms and credit |
|---|---|---|
| ERSSTv5, NOAA National Centers for Environmental Information (Huang et al. 2017) | `observed_nino34.nc`; the observed values in the CSLIM files; the starts of the MA, CSLIM and XRO forecasts | Open data of a U.S. government agency; cite Huang et al. (2017) |
| ORAS5, ECMWF and the Copernicus Climate Change Service (Zuo et al. 2019) | `oras5_nino34.nc`; the sea level and thermocline depth behind the starts of the forecasts | Licence to use Copernicus products. Contains modified Copernicus Climate Change Service information (2026). Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains |
| CMIP6 piControl runs of 47 models (`inputs/start_files.csv`; Eyring et al. 2016) | `ma_forecasts.nc`, `model_october_starts.nc`, `cross_model_scores.json`: Niño3.4 series and scores derived from the runs | CC BY 4.0 for every model used here (GISS-E2-1-G: CC0 1.0), as registered in the CMIP6 controlled vocabulary (version 6.2.60.0). Many of these runs were first published under ShareAlike or NonCommercial-ShareAlike terms, which their centers relaxed in 2022; files downloaded earlier still carry the old text |
| The nine control-run files of Lenssen et al. (2024): five CMIP6 runs, one CMIP5 run (CESM1-CAM5; Taylor et al. 2012) and control runs of three models of the NMME (CCSM4, CESM1, CM2.1) | `ma_forecasts.nc`, `model_october_starts.nc` | Prepared for that paper by N. Lenssen, who shares the Niño3.4 series derived from them here |
| North American Multi-Model Ensemble (NMME; Kirtman et al. 2014): the forecasts of the ONI, in a file prepared by M. L'Heureux (NOAA Climate Prediction Center) | `ONI_OISST_ALLmodels_bystart.nc` | See the next section |
| The observed XRO indices of T. Xu | `xro_forecast_2026.nc`: the forecast made from them (the index file itself is not in the bundle) | Used with her permission |
| The AI-optimized model analogs of K. Toride | His two files of the next section; the AI-MA row of `cross_model_scores.json` | Included and used with his permission |

We acknowledge the World Climate Research Programme, which, through its Working Group on Coupled Modelling,
coordinated and promoted CMIP5 and CMIP6; the climate modeling groups for producing and making available their model
output; the Earth System Grid Federation (ESGF) for archiving the data and providing access; and the funding
agencies that support CMIP and ESGF. We thank the modeling centers of the NMME and the agencies that support it for
making the forecasts available.

- Eyring, V., et al. (2016): Overview of the Coupled Model Intercomparison Project Phase 6 (CMIP6) experimental design and organization. *Geoscientific Model Development*, 9, 1937-1958. https://doi.org/10.5194/gmd-9-1937-2016
- Huang, B., et al. (2017): Extended Reconstructed Sea Surface Temperature, version 5 (ERSSTv5): upgrades, validations, and intercomparisons. *Journal of Climate*, 30, 8179-8205. https://doi.org/10.1175/JCLI-D-16-0836.1
- Kirtman, B. P., et al. (2014): The North American Multimodel Ensemble: phase-1 seasonal-to-interannual prediction; phase-2 toward developing intraseasonal prediction. *Bulletin of the American Meteorological Society*, 95, 585-601. https://doi.org/10.1175/BAMS-D-12-00050.1
- Taylor, K. E., Stouffer, R. J., and Meehl, G. A. (2012): An overview of CMIP5 and the experiment design. *Bulletin of the American Meteorological Society*, 93, 485-498. https://doi.org/10.1175/BAMS-D-11-00094.1
- Zuo, H., Balmaseda, M. A., Tietsche, S., Mogensen, K., and Mayer, M. (2019): The ECMWF operational ensemble reanalysis-analysis system for ocean and sea ice: a description of the system and assessment. *Ocean Science*, 15, 779-808. https://doi.org/10.5194/os-15-779-2019

## Files of other people, included unchanged

| File | Author | Holds |
|---|---|---|
| `nino34_seasonal_month10_obs_fs30ext_pred48.nc` | K. Toride | AI-optimized model analogs of every October start 1958-2026: Niño3.4 (3-month means) of 272 members (8 from each of 34 piControl runs), leads -1 to 48 by the first month of the mean. The file documents itself in its attributes |
| `nino34_seasonal_month10_obs_fs30ext.nc` | K. Toride | The same starts, leads 0 to 36 (his first delivery) |
| `ONI_OISST_ALLmodels_bystart.nc` | M. L'Heureux (NOAA Climate Prediction Center) | NMME forecasts of the ONI by model, start month, member and lead; anomalies from each model's lead-dependent 1991-2020 climatology |

These three files are included with the permission of their authors and are credited to them. The CC BY 4.0
license of the bundle does not cover them: ask their authors before using them for anything else.

## Use

Run `PYTHONPATH=. python steps/s13_figures.py` in the folder of the repository (`docs/REPRODUCE.md`). The figure step
reads `<DATA>/figure_inputs`, and `DATA` in `enso2026/settings.py` is the folder of the repository unless it is
changed.
