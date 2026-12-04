# Methods, as the code implements them

This document describes what the code of this repository does, in the order of the build steps, and lists where
it departs from the published methods it follows. `enso2026/settings.py` holds every constant named here. The
numbers quoted are those of `paper/numbers.txt`.

Contents: [1 Conventions](#1-conventions) · [2 Observations](#2-observations) · [3 Control runs](#3-control-runs) ·
[4 Model analogs](#4-model-analogs-ma) · [5 AI-optimized model analogs](#5-ai-optimized-model-analogs-ai-ma) ·
[6 CSLIM](#6-cslim) · [7 XRO](#7-xro) · [8 NMME](#8-nmme) · [9 Figure 1](#9-figure-1) ·
[10 Figure 2](#10-figure-2) · [11 Random numbers](#11-random-numbers) ·
[12 Differences from the references](#12-differences-from-the-references) ·
[13 Known issues and open points](#13-known-issues-and-open-points) · [14 References](#14-references)

## 1 Conventions

| Term | Definition in the code |
|---|---|
| Grid | 2° x 2°, cell centers at odd degrees (`LON`, `LAT`). A domain holds the cells whose centers lie strictly inside it |
| Niño3.4 | Area mean of SST over 5°S-5°N, 170°W-120°W. On the 2° grid the rows centered on 5°S and 5°N count for their inner half (`grid.nino34_cells`). Unless "monthly" is said, Niño3.4 is the centered 3-month mean of the monthly index |
| Start | The state of October, the last observed month. The forecast of the paper starts in October 2026; starts of earlier years are October starts too. Figure 2 names the start by the day after that month, "November 1", the name the NMME gives its forecast with the same last observed month (section 8) |
| Lead | Months from the start month to a month, or to the center month of a 3-month mean |
| Winter value | The November-January (NDJ) mean of Niño3.4, the same season for every method, model and year |
| Winter 1, 2, 3 | Counted from the start: winter 1 begins with the forecast (for the 2026 start: NDJ 2026/27, the El Niño winter). Winters 2 and 3 (2027/28 and 2028/29) are the two that are forecast. The code counts from 0 (`winter` index 0 = winter 1) |
| La Niña, neutral, El Niño | Winter value below -0.5 K, between, above +0.5 K. The cut is applied to each quantity in its own kelvin (section 12.5) |
| A run's own kelvin | The anomalies of a control run as they are: not rescaled to the observed amplitude of ENSO, whatever the run's own |
| Strong start | An October start of 2 standard deviations or more (`STRONG_SD`); see the next two rows |
| Size of an observed start | The October Niño3.4 anomaly from the mean of the 30 years before its year, divided by one yardstick for the whole record: the standard deviation of the October anomalies of 1958-2025 (1.01 K). The standard deviation removes the mean of those anomalies (+0.18 K); the numerator keeps it. With the mean removed from both, 2026 would be 2.85 sd in place of 3.03 and 1965 would be 1.98 sd in place of 2.16 |
| Size of a model start | The run's monthly October Niño3.4 anomaly (from the run's own climatology) over the standard deviation of all its Octobers |
| Sliding climatology | Anomalies of observations are from the mean of the 30 years before each year, per calendar month (`CLIM_YEARS`). Where a record has fewer earlier years, its first 30 years are used |
| 1991-2020 | The 2026 forecasts of Figure 2 are shown as anomalies from 1991-2020 (`REFERENCE_CLIM`); section 10.1 says how each method gets there |

## 2 Observations

Steps `s01`, `s02`; modules `oras5.py`, `obs.py`.

- **Sea surface temperature: ERSSTv5**, January 1854 to October 2026 (the copy of the NCAR Climate Analysis
  Section to September 2026 and the NCEI file of October 2026). Remapped to the 2° grid with an area-conservative
  remap (`grid.regrid_to_2x2`). Anomalies from the sliding climatology.
- **Sea level: ORAS5 dynamic sea level**, January 1958 to October 2026: sea surface height minus each month's
  global mean. 1958-2024 is a copy on NCAR's glade file system with the global mean removed; later months are
  Copernicus CDS files (`reanalysis-oras5`, operational stream) whose global mean is removed here. The CDS months of
  2024 check the join: the step stops unless the glade field equals the CDS field minus one number per month and
  that number equals the global mean computed here to 0.5 mm. The native ORCA025 cells are binned into the 2° cells
  by area (`oras5.zos_2x2`). Anomalies from the sliding climatology; the years before 1988 therefore use 1958-1987,
  which lies partly after the starts of 1965, 1972 and 1982.
- **Normalization**: one pooled, area-weighted standard deviation per field over the tropical Indo-Pacific box and
  all months of 1958-2024 (`grid.pooled_sigma`), used for every start.
- **Observed Niño3.4** is the ERSSTv5 index on the 2° grid. It is 2 % smaller than the index on the native ERSSTv5
  grid (regression slope 0.98; October values of the five strong starts 0.05 to 0.06 K lower).
- **ORAS5 Niño3.4** (area mean of the ORAS5 sea surface temperature on its native grid) is used for one purpose:
  the zero line of the AI-optimized analogs (section 10.1).
- **ORAS5 thermocline index** (depth of the 20 °C isotherm, mean over 5°S-5°N, 120°E-80°W, 1958-2024) is the tenth
  XRO index for the hindcasts of section 7.2.

## 3 Control runs

Step `s03`; module `library.py`. The chain starts from monthly SST (`tos`) and sea-level (`zos`) anomalies of
CMIP piControl runs on the global 2° grid. Those files were made before this repository (`record/`, `docs/INPUTS.md`):
`cdo remapcon` to 2°, the longest stretch of whole years both fields have, sea level minus each month's global
mean, anomalies from the full-record mean of each calendar month. Nothing is detrended and no spin-up is removed.
One run (FGOALS-f3-L) was remapped bilinearly because its grid has no cell corners.
Step `s03` cuts the tropical Indo-Pacific box (30°S-30°N, 30°E-80°W) from them, with the run's ocean mask, its
monthly Niño3.4 and the pooled standard deviations of both fields.

| Set | Runs | Used for |
|---|---|---|
| Forecast library (`EXPANDED`) | 42 runs of at least 400 years. Nine are the files of Lenssen et al. (2024) under their names there (`EXPANDED_FROM_PAPER2024`); 33 were processed for this study | The MA forecast (Figure 2 (a), (b), (d)) and Figure 1 (c) |
| Toride's library (`TORIDE_LIBRARY`) | The 33 of the 34 library runs of K. Toride's AI-optimized analogs that have subsurface ocean data (NorESM1-F has none on ESGF) | Training of every method in the cross-model test (Figure 2 (c)) |
| Toride's validation runs (`TORIDE_VALIDATION`) | 8 runs of 7 other models (two members of CanESM5) | The starts and the truth of the cross-model test |

The forecast library was chosen before this repository, which starts from its 42 runs. The candidates were the 11
control runs of Lenssen et al. (2024) and every CMIP6 piControl run with at least 400 common years of monthly `tos`
and `zos` in the CMIP6 mirror on NCAR's glade file system or in the Pangeo cloud store. One screen was applied to
them: the share of La Niña events that last two or more winters, under six definitions (the winter peak or the DJF
mean; a threshold of -0.5 sd, of -0.5 K, or the lower quartile). A run was left out only if the observed share
(ERSSTv5, winters 1950/51 to 2025/26) lay outside the 5-95 % range of the 76-winter stretches of the run under all
six. Six runs failed, all with too few such events: CM2.5 (one of the 11), FGOALS-g3, ACCESS-CM2, BCC-CSM2-MR,
BCC-ESM1 and CNRM-CM6-1. NESM3 was left out because its run in the cloud store repeats seven years. The script
of the screen is not part of this repository.

The runs of Toride's two sets are cut to the years his library holds: his centered 31-year running climatology
costs 15 years at each end, and of longer runs he has the first N years of his table. They are made anomalies from
the mean of each calendar month over those years. The copy of CIESM here holds 334 of his 469 years.

The nine files of the 2024 paper differ from the other 33 in their processing: their sea level keeps its global
mean and their masks were made differently. The file of CanESM5 cannot be reproduced from public data, and four
of the nine have neither source data nor code on record. Five of the nine models are also in Toride's sets (CM4,
ESM4, CanESM5, MIROC6, CESM2), where they are read from files processed for this study.

## 4 Model analogs (MA)

Steps `s04`, `s05`; modules `grid.py`, `analogs.py`. The method is that of Ding et al. (2018) and Lenssen et al. (2024).

For the observed state of October of a year and one library run:

1. Candidates are all Octobers of the run that leave room for the 63 leads after them (`MONTHS_AHEAD`): 64 months
   of record, since the 3-month mean at lead 63 needs the month after it.
2. The distance between the observed state and a candidate is the sum over SST and sea level of the area-weighted
   mean squared difference of the normalized anomalies on the tropical Indo-Pacific box: observations divided by
   their pooled standard deviation, the run by its own, cos(latitude) weights over the run's ocean cells, cells
   missing on either side left out (`grid.analog_distance`). Both fields have equal weight.
3. The 50 closest candidates are saved (`ANALOG_SIZE`); the forecast uses the 15 closest (`ENSEMBLE_SIZE`).
4. The forecast of an analog is the run's own Niño3.4 after it, from 33 months before to 63 months after, in the
   run's own kelvin. Nothing is rescaled and nothing is anchored to the observed start.

The forecast ensemble is the 15 analogs of each of the 42 runs: 630 members, every run the same weight. Step `s04`
makes it for every October from 1958 to 2026.

## 5 AI-optimized model analogs (AI-MA)

No step: the forecasts are files supplied by K. Toride (Toride et al. 2025), used as they are. A U-Net gives a
weight map for each start state, and analogs are ranked by the weighted distance. His inputs are ORAS5 SST and
sea-level anomalies on a 5° grid, 50°S-50°N; his library has 34 piControl runs, 8 analogs from each (272 members).

| File | Holds | Used for |
|---|---|---|
| `nino34_seasonal_month10_obs_fs30ext_pred48.nc` | Members for every October start 1958-2026, 3-month means from SON of the start year to 48 months | Figure 2 (a), (b) and the 2026 band of (d) |
| `nino34_seasonal_month10_obs_fs30ext.nc` | The same starts, to 36 months (his first delivery) | The five hindcasts of Figure 2 (d) |
| `nino34_seasonal_month10_val.nc` | Members for the October starts of his 8 validation runs | Figure 2 (c) |

His lead L (the first month of a 3-month mean) is lead L + 1 here (its center month). His members are in each
library run's own kelvin. His observed anomalies are from the 30 years that end with the start month (a fixed
1958-1987 climatology before 1987).

## 6 CSLIM

Modules `cslim.py` (numerics), `cslim_obs.py`, `cslim_models.py`. The cyclostationary linear inverse model of
Vimont et al. (2026). `cslim.py` is a Python port of the MATLAB code the authors published;
`tests/test_cslim_reference.py` builds the operators from the published state vector and requires the published
operators to rounding.

State vector: 11 principal components of SST and 5 of sea level on 30°S-30°N (sea level 26°S-26°N), 100°E-80°W,
2° grid; each field weighted by the square root of cos(latitude) and scaled by the square root of its total
variance. Operators: twelve propagators G from the lag-0 and lag-1 covariances of each calendar month, smoothed
with a 3-month circular running mean; B = ln G; the noise covariance Q of eq. 4 of the paper, replaced by its
nearest symmetric positive definite matrix.

### 6.1 Trained on observations (step `s07`)

Fields: ERSSTv5 SST and ORAS5 dynamic sea level of section 2. Training years 1958-2022. No model data enters.

| Product | Baseline | Used for |
|---|---|---|
| The 2026 forecast | Fixed: anomalies from the 1958-2022 monthly means, as in the paper. The Niño3.4 forecast is moved to 1991-2020 by the difference of the two climatologies of the index, month by month (the paper's rule for its real-time forecasts) | Figure 2 (a), (b), the 2026 band of (d) |
| Forecasts of every October start | Sliding: the anomalies of section 2 | Read by the code of Figure 2 (d) for starts after the training years (2023 and later). None of them is a strong start with winters 2 and 3 observed, so nothing of it is drawn |
| Cross-validated forecasts of the October starts of 1958-2022 | Sliding. The training years are cut into 5-year blocks; the CSLIM that forecasts a block has its EOFs and operators from the training years without the block, the 2 years before it and the 4 years after it, and always without 1958 and 2022 (the published script's sample of years) | Figure 2 (d): the hindcasts of 1965, 1972, 1982, 1997, 2015 |

A forecast is the deterministic forecast (eq. 5: the start state propagated by G) plus noise members. The
noise members are the stochastic integration of eqs. 6-7 from a zero state with a 3-hour step and months of 30
days; they depend on the start month and the lead only. They are drawn in blocks of 1,000, each block from its own
stream of random numbers (section 11). The sliding and the cross-validated forecasts have one block. The 2026
forecast has 100 blocks (100,000 members), because its odds are quoted: with 1,000 members the share of a category
has a sampling standard deviation of about 1.5 points and the member mean one of 0.03 K, with 100,000 members 0.13
points and 0.003 K. The integration scheme is linear in Gaussian increments, so its distribution is known without
sampling (the covariance propagated step by step; computed once outside this repository): it gives a La Niña share
of 97.5 % in winter 2, 65.5 % in winter 3 and 63.5 % in both, which the 100,000 members reproduce to 0.1 point. Niño3.4 is read from the state vector by a fixed loading.
The start month and the month before it are the observed index, so the first two 3-month means of the CSLIM line in
Figure 2 (a) mix observed months with forecast months; in October 2026 the state vector holds 2.79 K of the observed
3.00 K.

The hindcasts of Figure 2 (d) and the 2026 forecast beside them come from two trainings (sliding against fixed
baseline). For the 2026 start the two differ by 0.31 K in winter 2 and 0.15 K in winter 3.

### 6.2 Trained on control runs (step `s08`)

For the cross-model test each of the 33 library runs gets one CSLIM: EOFs and operators from the whole run
(11 + 5 PCs, every pair of consecutive years). A validation run's October fields are projected on the library
run's EOFs as they are and propagated with the library run's operators; the noise is the library run's own, 1,000
members sampled month by month from the closed form of eqs. 6-7 (`cslim.noise_ensemble_exact`). Nothing is scaled
between the two runs.

## 7 XRO

Steps `s09`, `s10`; modules `xro_indices.py`, `xro_forecasts.py`. The extended nonlinear recharge oscillator of
Zhao et al. (2024); its code is vendored unchanged in `third_party/XRO` (version 1.0.4). Every XRO here is
`XRO(ncycle=12, ac_order=2)` fitted with `fit_matrix(maskb=['IOD'], maskNT=['T2', 'TH'])` and run with red noise.
The state has ten indices (`XRO_NAMES`, boxes `XRO_REGIONS`): Niño3.4, a thermocline index (WWV) and eight SST
indices of the other basins. Where the indices are made here (sections 7.2, 7.3) the thermocline index is the depth
of the 20 °C isotherm averaged over 5°S-5°N, 120°E-80°W. The supplied index file of section 7.1 has no attributes;
the definition and the source of its thermocline index are its author's.

### 7.1 The 2026 forecast

Trained on the observed indices of 1979-2022 supplied by T. Xu (anomalies from 1991-2020, not detrended), from
the state of October 2026: 1,000 members, 48 months, seed 1000. These are the settings of her operational forecast;
`tests/test_xro_supplied.py` reproduces the forecast file she supplied from her index file to 4e-11 K.

One index is changed. The eastern box of the South Atlantic subtropical dipole (SASD) ends at 360°E in her file
and in the public code; it should end at 20°E. Here SASD = her SASD + the ERSSTv5 mean of the box as it was
(40°W-0°) - the ERSSTv5 mean of the right box (40°W-20°E), both as anomalies from 1991-2020. The forecast of the
paper is the one made here from the corrected index. Against the forecast from her file as supplied, winter 2 moves
from -1.17 to -1.18 K and winter 3 from -0.76 to -0.74 K.

### 7.2 Hindcasts of the strong observed starts

For the October starts of 1965, 1972, 1982, 1997 and 2015 (and of 2023, which is not drawn): indices made here from 1958 (the nine SST
indices from ERSSTv5, the thermocline index from ORAS5), as anomalies from the sliding climatology. The XRO that
forecasts the start of year y is trained on 1979-2022 without the years y-2 to y+4. 1,000 members, 28 months, seed
1000 + position of the start. A member whose Niño3.4 is not finite or leaves ±5 K at any lead is dropped (0 to 14
of 1,000 per hindcast). The winter value is the mean of the monthly Niño3.4 of November to January.

### 7.3 Trained on control runs

Each of the 33 library runs gets one XRO, trained on all its kept years. The nine SST indices come from the run's
2° SST anomalies; the thermocline index comes from the run's monthly potential temperature on its native grid
(24 runs; the 8 validation runs too) or from the model's own depth of the 20 °C isotherm (`t20d`, 9 runs). Each XRO forecasts every
October start of the 8 validation runs (5,606 starts, 133 of them strong) from the validation run's own indices:
1,000 members, 28 months, the ±5 K rule of section 7.2. Nothing is scaled between the two runs.

## 8 NMME

No step: a file of the NMME forecasts of the ONI (3-month means of Niño3.4 on OISSTv2.1, anomalies from each
model's lead-dependent 1991-2020 climatology). Figure 2 (a) shows the forecast started in November 2026, which is
initialized with observations to the end of October: 5 of the 7 models have it, with 84 members. The line is the
mean of the models' ensemble means. The band is the 25-75 % range of the members with every model the same weight
(a member counts one over the members of its model; `fig2.weighted_quantile`). The forecast ends in ASO 2027, so
it says nothing about winters 2 and 3.

## 9 Figure 1

Module `fig1.py`; inputs `observed_nino34.nc`, `model_october_starts.nc`.

- **(a)** Observed October Niño3.4, 1958-2026, as anomalies from the sliding climatology. Strong starts (2 sd or
  more) are marked: 1965, 1972, 1982, 1997, 2015 and 2026 (3.05 K, 3.03 sd).
- **(b)** Observed Niño3.4 (3-month means) of those events, aligned on the January after the start. Every month
  is an anomaly from the 30 years before its own year. The winter values after a start are therefore not on the
  climatology of the start year: on that climatology they would be 0.03 to 0.12 K warmer. One category would
  change: winter 2 after the 2015 start is -0.56 K as drawn (La Niña) and -0.44 K on the climatology of 2015
  (neutral). The numbers file also gives how often two winters in a row are both La Niña in these observations: of
  the 76 pairs of winters in a row from 1950/51 to 2026/27, 10 (13 %). The winter 2026/27, not yet observed, is
  counted as not La Niña, and three La Niña winters in a row are two pairs. The count depends on the climatology:
  with one fixed climatology in place of the sliding one it is 12 of 76 (1950-2025) or 17 of 76 (1991-2020).
- **(c)** Every October of the 42 control runs of the forecast library that leaves room for 63 leads after it (33,135
  starts): its size and the winter values that followed. For a running window of start sizes (±0.25 sd, centers
  every 0.05 sd) the panel shows the share of starts followed by La Niña in winter 2 and in both winters 2 and 3;
  La Niña is a winter value below -0.5 K in the run's own kelvin. Every run has the same weight, as in the MA
  forecast: the share of a window is the mean of the runs' own shares, over the runs with at least one start in the
  window. The dashed lines are the same mean over all Octobers of each run. A window is drawn if it holds at least 30
  starts from at least 8 runs. Bands are the 5-95 % range of 2,000 resamples of whole runs. Above about 2.8 sd many
  runs have one or two starts in a window (at 3.05 sd: 24 runs, 7 with one start, 6 with two), so the curve is
  rougher there than a curve of pooled starts, and a share read at one size depends on the window: between 2.80 and
  3.30 sd the share for winter 2 runs from 69 to 82 % (the numbers file gives the range around the size of 2026).

## 10 Figure 2

Modules `fig2.py`, `observed_starts.py`, `cross_model.py`; inputs: the figure inputs (`docs/DATA_BUNDLE.md`).

### 10.1 Panels (a) and (b): the 2026 forecasts on 1991-2020

| Method | Members | Observations behind the start | How the forecast gets to 1991-2020 |
|---|---|---|---|
| MA | 630 (42 runs x 15) | ERSSTv5 SST, ORAS5 sea level; anomalies from 1996-2025 | Every member is moved by the difference of two climatologies of observed Niño3.4 (ERSSTv5): the 30 years before the start minus 1991-2020, month by month (-0.05 K in October, -0.11 K in the NDJ mean). The analogs are not selected again |
| AI-MA | 272 (34 runs x 8) | ORAS5 SST and sea level; anomalies from the 30 years that end with the start | The same, with ORAS5 Niño3.4 and his climatology: 1997-2026 for the calendar months up to October, 1996-2025 for the later ones (-0.12 K in the NDJ mean) |
| CSLIM | 100,000 | ERSSTv5 SST, ORAS5 sea level; trained on 1958-2022 | Section 6.1: the difference of the two climatologies of the index |
| XRO | 1,000 | T. Xu's index file (SASD corrected) | Trained on anomalies from 1991-2020; no shift |

The observed curve is ERSSTv5 Niño3.4 from 1991-2020 (October 2026: 3.00 K; on the sliding climatology of
Figure 1: 3.05 K; in the XRO index file: 2.95 K).

Panel (a) shows each method's mean and the 25-75 % range of its members (plain percentiles; the CSLIM line is the
deterministic forecast). The first point of a line (SON 2026) is a different quantity for each method: for MA and
AI-MA the mean SON of the analog states, for CSLIM and XRO two observed months and one forecast month. 3-month means
are drawn at the first day of their center month.

Panel (b): the odds of a method are the shares of its members below -0.5 K, between, and above +0.5 K in the
winter value. The dark part of a winter 3 bar is the share of members below -0.5 K in both winters. The MMM bar is
the mean of the four methods' shares, every method the same weight. Percentages in the bars are rounded one by one.

The numbers file also gives the sampling range of the MMM bar, which is not drawn (`fig2.mmm_sampling`). Every
method's members are drawn again with replacement, each method at its own size (630, 272, 100,000 and 1,000); the
shares and the MMM are formed as in the figure, so every method keeps the weight of one quarter; this is done
100,000 times. La Niña share of winter 2: 82.0 %, standard deviation 0.86 points, 5-95 % range 80.6 to 83.4 %; of
winter 3: 61.7 %, 0.97, 60.1 to 63.3 %; of both winters: 51.6 %, 0.97, 50.0 to 53.2 %. This is the spread of
ensembles of these sizes whose members are independent draws, and no more than that: the differences between the
methods are not in it (winter 2: 70 to 98 %), and the 15 or 8 analogs of one library run are not independent of
each other. Drawing MA and AI-MA as whole library runs gives standard deviations of 1.2 to 1.4 points in place of
0.9 to 1.0 (measured outside this repository).

### 10.2 Panel (c): cross-model skill

Steps `s06`, `s08`, `s10` (cross), `s11`. Every method is trained on the 33 library runs and forecasts the October
starts of 2 sd or more of the 8 validation runs: 133 starts. The validation runs are in no method's training (as
far as known here, K. Toride's networks were not tuned on them).

| Row | Forecast of a start |
|---|---|
| MA | The 15 closest analogs in each of the 33 runs, found as in section 4 with the validation run in the place of the observations. Forecast mean = the mean of the 33 runs' analog means; odds = the mean of their odds |
| AI-MA | K. Toride's members of the same starts, without the 8 that come from NorESM1-F: 264 members. His networks were trained on all 34 of his library runs |
| CSLIM | The 33 single-run CSLIMs of section 6.2: the mean of their forecast means and of their odds |
| XRO | The 33 single-run XROs of section 7.3, the same way |
| MMM | The mean of the four rows above, every method the same weight: the mean of their forecast means and of their odds (`cross_model.mmm_forecasts`). A start that lacks the forecast of any method would not be scored; all 133 strong starts and all 5,606 October starts have the four |

Truth: the validation run's own winter values, with categories at ±0.5 K in the validation run's own kelvin. The
members of MA and AI-MA are cut at ±0.5 K in each library run's own kelvin; the CSLIM and XRO forecasts start from
the validation run's state and are cut as they come out. The panel
shows the ranked probability skill score (RPSS) of the three-category odds against the validation run's own
frequencies of the three categories. The numbers file also gives the mean squared error skill score (MSESS) of the
forecast mean against a forecast of zero, with each validation run's squared errors in units of the variance of its
winter values. Scores average over the starts of a run and then sum over the 8 runs, so every run has the same
weight, whatever its number of strong starts. The 5-95 % ranges come from 300
resamples of the starts within each validation run; the runs themselves are fixed, and CanESM5 is two of the eight.

The panel scores, for every method, a different system from the one that issues the 2026 forecast of (a) and (b):
other libraries for MA, models trained on control runs for the CSLIM and the XRO. Most of the 133 starts are near
2 to 2.5 sd; the 2026 start is 3.03 sd.

The MMM (black star, drawn a little apart from the methods) is scored as a forecast of its own: for every start
the four cross-model forecasts are averaged first, as the MMM bar of (b) averages the four forecasts of 2026, and
the mean is scored like any row, with resamples of its own. It is not the mean of the four scores. RPSS of winter 2
/ winter 3: 0.41 [0.34, 0.48] / 0.17 [0.11, 0.22]; MSESS 0.44 [0.37, 0.51] / 0.22 [0.13, 0.30].

The dashes ("all Nov 1 inits." in the legend) are the RPSS of the same forecasts over every October start of the 8
validation runs, 5,606 starts, of any size and sign: the same libraries, the same rules, the same weight for every
run, and the validation run's own frequencies of the three categories as the reference, taken over the same starts.
Winter 2 / winter 3: MA 0.08 / 0.03, AI-MA 0.13 / 0.03, CSLIM 0.09 / 0.01, XRO 0.12 / 0.02, MMM 0.13 / 0.03; the 5-95 % ranges
(±0.01, in the numbers file) are not drawn. The strong starts are 2.4 % of all starts: without them the scores are
lower by 0.01 at most (a check outside the chain).

The ±5 K rule of the XRO: three library XROs lose all their members for a few starts (6 of the 33 x 133 x 2
combinations of library run, start and winter); the mean over the library runs is then taken over the others. With
the rule switched off the scores of the XRO row change by 0.003 at most. Over every start the rule drops 0.92 % of
the members, and 3 of the 33 x 5,606 pairs of library run and start are left without a member.

### 10.3 Panel (d): the strong observed starts

The October starts of 2 sd or more before 2026 with winters 2 and 3 observed: 1965, 1972, 1982, 1997, 2015. For
each start and method the panel shows the mean and the 25-75 % range of the members, and the observed value.

| Method | Hindcast of a past start | Has it seen what followed? |
|---|---|---|
| MA | As the 2026 forecast: 42 runs x 15 analogs | No: the libraries are control runs. The observed normalization (1958-2024) and the sea-level climatology before 1988 use later years |
| AI-MA | K. Toride's members (272), moved from his climatology to the 30 years before the start (below) | No: control runs. His climatology before 1987 is 1958-1987, which holds the years forecast from 1965, 1972 and 1982 |
| CSLIM | Section 6.1, cross-validated | The block of the start and 2 + 4 years around it are left out; other years after the start are in the training |
| XRO | Section 7.2 | The years y-2 to y+4 are left out; other years after the start are in the training |

The observed values are those of Figure 1 (b): each month an anomaly from the 30 years before its own year. The
MA hindcast starts from the state as an anomaly from the 30 years before the start; the CSLIM and the XRO are
trained on, and started from, anomalies from the sliding climatology. K. Toride's members belong to start states on
his own climatology: the fixed 1958-1987 means for the starts before 1987, afterward the 30 years that end with the
start. They are moved to the 30 years before the start by the difference of the two climatologies of observed
Niño3.4 (`observed_starts.toride_shift`), as his 2026 forecast is moved to 1991-2020; the analogs are not selected
again. The difference is taken from ERSSTv5, because ORAS5, his product, begins in 1958: +0.38 K (1965), +0.36 K
(1972), +0.14 K (1982), 0.00 K (1997), +0.02 K (2015); for the last two ORAS5 gives the same to 0.01 K. The
hindcasts are thus anomalies from the 30 years before the start, the observed values from the 30 years before each
month's own year, so hindcast and observation differ in their zero line by the 0.03 to 0.12 K of section 9. The last column of the panel shows the 2026
forecast of (a) and (b), on 1991-2020; for the CSLIM its marker is the mean of the members, which equals the
deterministic forecast of the line of (a) to 0.01 K (-2.27 / -0.92 K). The numbers file gives scores over the five starts
(RPSS, sign, category, coverage) that the figure does not draw. The reference of that RPSS is the frequencies of
the three categories among the observed winter 1 values of all October starts; where two categories tie for the
most likely one, the colder counts.

## 11 Random numbers

| Use | Seed |
|---|---|
| CSLIM noise members, sliding forecasts and block 0 of the 2026 forecast | `CSLIM_SEED` (20261123) |
| CSLIM noise members, block k = 1 to 99 of the 2026 forecast | (`CSLIM_SEED`, k) |
| CSLIM noise members of cross-validation fold k | `CSLIM_SEED` + 1 + k |
| CSLIM noise of a library run | From `CSLIM_SEED` and the name of the run (`cslim_models.seed`) |
| XRO, 2026 forecast | `XRO_SEED` (1000) |
| XRO hindcasts | `XRO_SEED` + position of the start. The 1965 hindcast and the 2026 forecast therefore share their random numbers |
| XRO cross-model forecasts | `XRO_SEED` + position of the start among all October starts of the validation runs (`validation_states.nc`) + 100000 x (200 + position of the library run) |
| Ranges of Figure 2 (c) | One stream per row, the MMM row included, from `CSLIM_SEED` and the row's label in `CROSS_MODEL_ROWS` (the XRO row: `CSLIM_SEED` alone) |
| Bands of Figure 1 (c) | `FIG1_SEED` (20261120) |
| Sampling range of the MMM bar (numbers file, section 10.1) | `MMM_SEED` (20261203): one stream, the methods in the order of the figure |

Each XRO number of the 2026 forecast is one draw of 1,000 members: the Monte Carlo standard deviation of a winter
mean is about 0.02 to 0.03 K, of a share about 1.5 points. The CSLIM forecast of 2026 has 100,000 members (section
6.1): 0.003 K and 0.13 points. The blocks of the CSLIM do not depend on the number of workers that make them.

## 12 Differences from the references

Deliberate choices, each with its size where one is known.

### 12.1 Model analogs, against Lenssen et al. (2024) and its R code

| Choice here | Reference | Size |
|---|---|---|
| Categories at ±0.5 K on the raw analog anomalies | Each model's quartiles | - |
| Observations: ERSSTv5 and ORAS5 dynamic sea level, one normalization from 1958-2024 | CERA-20C | - |
| Library: 42 runs of at least 400 years, equal weight per run. 9 of the paper's 11 files remain; GISS-E2-1-G was processed again; CM2.5 failed the screen of section 3 | 11 runs of at least 500 years | - |
| Niño3.4 box 5°S-5°N with half-weight edge rows | Cell centers strictly inside the box (4°S-4°N on this grid) | The reference index reads 0.13 to 0.20 K higher at the peak of a strong event |
| Candidates must leave room for 63 leads | 59 | One candidate per run |
| The pooled standard deviation leaves out missing cells | Counts them as zero anomaly | None for the 42 runs |
| The 2026 forecast is moved to 1991-2020 after the search | Not in the reference | -0.11 K on both winters |

The R code of the 2024 paper is not part of this repository and no test here compares against it. The Python
numerics were compared with it in the research repository of the study; this repository reproduces that code's
products exactly (`docs/REPRODUCE.md`).

### 12.2 CSLIM, against Vimont et al. (2026)

| Choice here | Reference | Size |
|---|---|---|
| Sea level: ORAS5 dynamic sea level without its global mean, 26°S-26°N, on the 2° grid | The paper's sea-level field: this one plus one spatially uniform time series | The published operators give -1.91 / -1.15 K for winters 2 / 3 of the 2026 forecast, against -2.27 / -0.92 K here (section 13) |
| Nothing is added for the part of Niño3.4 outside the 11 SST PCs | A random series for the unresolved variance | Spread of a winter mean under 1 % narrower |
| Members = deterministic forecast + noise integrated from zero | Eqs. 6-7 integrated from the start state | Mean within about 0.02 K |
| Covariance sample of the cross-validation folds and of the single-run CSLIMs: the years used, divided by their number | The published script: 2nd to 2nd-last year, divided by the number of years minus 3 (kept for the 2026 CSLIM) | 1.6 % in Q |
| Cross-validation: 5-year blocks, 2 years before and 4 after left out, EOFs recomputed per fold, sliding anomalies | 5-year blocks, 2 years on each side, one set of EOFs | Not measured |
| Single-run CSLIMs: noise from the closed form, month by month | 3-hour integration | Removes the time-step error |
| `nearest_spd` has a fallback for a smallest eigenvalue at or just above zero | `nearestSPD.m` would not end | Reaches no number here |

### 12.3 XRO, against Zhao et al. (2024) and the public code

| Choice here | Reference | Size |
|---|---|---|
| The observation-trained XRO follows T. Xu's operational setup: trained 1979-2022, no detrending, anomalies from 1991-2020, 1,000 members | The published XRO and the public real-time notebook differ from it | - |
| SASD eastern box 40°W-20°E | Ends at 0° in the public code and the supplied files | Section 7.1 |
| SIOD is west minus east, eastern box to 10°S; box means weight each cell by its area inside the box | Public `state.py` | 0.01 to 0.03 K rms against the supplied index file |
| Hindcasts: indices made here, sliding anomalies, years y-2 to y+4 left out | The 2026 forecast uses the supplied indices and a fixed climatology | Section 13 |
| Members beyond ±5 K are dropped in the hindcasts and the cross-model forecasts, not in the 2026 forecast | - | 2026 forecast: no member beyond 5 K to lead 28. Panel (c): 0.003 at most |
| Model thermocline index: from potential temperature by the rule of section 7.3, or the model's `t20d` | - | `t20d` against potential temperature for three runs: correlation 0.9999, means within 0.4 m |

The XRO package writes at lead L the mean over the ten substeps of the month before L, so each monthly value
stands for a time about 0.45 month before its label. This moves the winter means by 0.004 K and the odds by 0.5
point at most.

### 12.4 AI-optimized analogs, against the files and documents of K. Toride

| Choice here | His convention | Size |
|---|---|---|
| Winter value NDJ, zero line 1991-2020 by a shift of -0.12 K | DJF, his zero line | -1.17 / -0.54 K here against his -1.01 / -0.39 K |
| The shift assumes his climatology is the 30 years that end with the start month | - | With a plain "30 years before the start" the shift differs by 0.01 to 0.02 K |
| The hindcasts of Figure 2 (d) are moved to the 30 years before the start, with ERSSTv5 Niño3.4 | His zero line (1958-1987 before 1987) | +0.38, +0.36, +0.14, 0.00, +0.02 K for 1965, 1972, 1982, 1997, 2015 |
| Panel (c): his members are scored against truth values made here (fixed climatology of the kept years) | His members are anomalies from a 31-year running climatology | Truth series differ by 0.08 to 0.15 K rms per run; effect on the scores not measured |
| Panel (c): the library of the other three rows has 334 of his 469 years of CIESM | - | Not measured |

### 12.5 Across the methods

- The ±0.5 K cut is applied in each library run's kelvin for MA and AI-MA, and in observed kelvin for the
  CSLIM, the XRO and the observations. In panel (c) the truth is cut in the validation run's kelvin, the members of
  MA and AI-MA in each library run's, and the CSLIM and XRO forecasts as they come out of the validation run's state.
- The rows of panel (c) have different ensemble sizes: MA 495 analogs (33 x 15), AI-MA 264, CSLIM and XRO up to
  33 x 1,000 members.
- Figure 1 is on the sliding climatology (2026: 3.05 K), Figure 2 (a) and (b) on 1991-2020 (3.00 K).
- The NMME band is the ONI on OISSTv2.1 (about 0.1 K above ERSSTv5 at the start) and uses the weighted quantile
  rule of section 8; the bands of the four methods are plain percentiles of their members.

## 13 Changes since version 1.0.0, known issues and open points

The public repository starts at version 1.1.1; versions 1.0.0 and 1.1.0 are states of the development history,
which is not published. Version 1.0.0 reproduced the figures of the paper as they were on 2026-12-02. Version 1.1.0
held the changes made after it, each made as one commit:

| Change | In 1.0.0 | Now |
|---|---|---|
| Figure 1 (c): every run the same weight (section 9) | All starts of a window pooled, so long runs set the curve: at the size of 2026 one run (CM2.1-NMME) supplies 49 of the 113 starts. At 3.05 sd: 84 % (winter 2) / 58 % (winters 2 and 3) | At 3.05 sd: 72 % / 55 % |
| Figure 2 (d): K. Toride's hindcast members moved from his climatology to the 30 years before the start (section 10.3) | As supplied; only his 2026 forecast was moved. AI-MA means of winter 2: -0.78, -0.92, -1.00, -1.30, -1.11 K; winter 3: -0.32, -0.40, -0.44, -0.58, -0.44 K; observed within the 25-75 % range in 4 / 4 of 5 starts | Higher by 0.38 K (1965), 0.36 K (1972), 0.14 K (1982), 0.00 K (1997), 0.02 K (2015). Winter 2: -0.40, -0.56, -0.86, -1.29, -1.09 K; winter 3: 0.06, -0.04, -0.30, -0.58, -0.42 K; within the range in 4 / 3 of 5 |
| CSLIM forecast of 2026: 100,000 noise members (section 6.1) | 1,000 members, whose mean was off the deterministic forecast by -0.08 K in winter 3 (2.4 standard errors). La Niña share of winter 3 68.3 %, of both winters 66.0 %; 25-75 % range of winter 3 -1.76 to -0.27 K; marker of Figure 2 (d) -2.26 / -1.00 K; MMM bar of winter 3 62.4 / 27.4 / 10.2 %, both winters 52.2 % | 65.5 % and 63.5 % (the exact values of the scheme); -1.64 to -0.21 K; -2.27 / -0.92 K; MMM 61.7 / 28.2 / 10.1 %, both winters 51.6 %. The first 1,000 members are those of 1.0.0 |
| Figure 2 (c): the cross-model RPSS over every October start of the validation runs, as dashes (section 10.2) | Not drawn. The XRO step forecast the 133 strong starts only | The XRO step forecasts all 5,606 starts; the forecasts of the 133 strong starts and every score of 1.0.0 are unchanged in every value. The scores file has the block `every_start`, the numbers file nine lines more |
| Figure 2: the start is named "November 1" (section 1) | Title of (a) "Forecasts from October 2026", x label of (d) "Year of the October start" | "Forecasts from November 1, 2026", "Year of the November 1 initialization". No number changes |
| Numbers file: the sampling range of the MMM bar of Figure 2 (b) (section 10.1) | Not given | Six lines more in the numbers file. No figure and no other number changes |

Two more changes touch no number and, on the machine the figures were made on, no pixel: the figures take the font
files of `third_party/fonts` on every machine (1.0.0 took Arial or Helvetica first where installed), and the PBS
runner gives the steps the cores of their job as workers (in 1.0.0 they ran with one).

Version 1.1.1 changes no number of 1.1.0. It adds two things. The numbers file gains one line, the observed count
of La Niña in two winters in a row since 1950 (section 9). Figure 2 (c) gains the cross-model score of the MMM, the
mean of the four methods' cross-model forecasts (section 10.2): a black star with its range and a black dash for
the score over every start, one more legend entry, and the four methods' markers 0.03 closer to each other to make
room; the scores file gains the row `MMM, mean of the four methods` in both of its blocks, with the rows of the
four methods unchanged in every value, and the numbers file four lines. Panels (a), (b) and (d) of Figure 2 are
unchanged in every pixel. Figure 1 is laid out again at its printed size,
4.68 x 2.2 in (it was 4.68 x 2.8 in): (a) is a strip above (b) and (c) has the full height on the right; the years
of (b) are in one row, its y label reads "3-month mean Niño3.4 (°C)", and the tag of 2026 in (c) is left of its
line; no line or bar of it changed. The data bundle is part of the repository (`figure_inputs/`, with checksums), `DATA`
in `enso2026/settings.py` is the folder of the repository unless it is changed, and `docs/DATA_BUNDLE.md` names
the sources of the data and their terms.

The points below are known and unchanged.

| # | Point | Size |
|---|---|---|
| 1 | XRO hindcasts of Figure 2 (d): the sliding climatology of the thermocline index reaches into the years before 1979, where ORAS5's thermocline is deeper. The index sits 4.7 m lower in 1979-1987 than on a fixed 1979-2022 climatology (0.9 m after 1988; standard deviation 8.2 m) | With the index from a fixed 1979-2022 climatology the hindcast means move by up to 0.32 K (winter 2) and 0.22 K (winter 3), the La Niña odds by up to 12 points |
| 2 | The CSLIM's sea-level field (ORAS5 dynamic sea level, the global mean removed each month) differs from that of Vimont et al. (2026). The published sea-level PCs are those of this field plus one spatially uniform time series (standard deviation 24 mm over 1958-2022) | Measured outside this repository for the 2026 forecast, on 1991-2020, with the odds from the exact distribution of the noise. Here: -2.27 / -0.92 K in winters 2 / 3, La Niña 97.5 % / 65.5 %, both winters 63.5 %. The published operators, started from the published state vector continued to October 2026: -1.91 / -1.15 K, 93.7 % / 72.7 %, 67.4 %. This study's CSLIM with the uniform series added to its sea level (the series continued after 2022 with its 2013-2022 trend): -1.63 / -1.18 K, 89.5 % / 73.9 %, 65.2 %. The published state after 2022 and the series after 2022 are both extrapolations |
| 3 | Nine of the 42 library runs are the files of the 2024 paper (section 3) | Not measured. The four that can be reprocessed differ by 0.5 to 2.6 % of the sea-level standard deviation |
| 4 | Control runs are not detrended; a drift of 0.10 to 0.16 K in tropical SST between the first century and the rest is on record for five runs | Not measured |

## 14 References

- Ding, H., Newman, M., Alexander, M. A., and Wittenberg, A. T. (2018): Skillful climate forecasts of the tropical Indo-Pacific Ocean using model-analogs. *Journal of Climate*, 31, 5437-5459. https://doi.org/10.1175/JCLI-D-17-0661.1
- Lenssen, N., DiNezio, P., Goddard, L., Deser, C., Kushnir, Y., Mason, S. J., Newman, M., and Okumura, Y. (2024): Strong El Niño events lead to robust multi-year ENSO predictability. *Geophysical Research Letters*, 51, e2023GL106988. https://doi.org/10.1029/2023GL106988
- Toride, K., Newman, M., Hoell, A., Capotondi, A., Schlör, J., and Amaya, D. J. (2025): Using deep learning to identify initial error sensitivity for interpretable ENSO forecasts. *Artificial Intelligence for the Earth Systems*, 4, e240045. https://doi.org/10.1175/AIES-D-24-0045.1
- Vimont, D. J., Wang, Y., Wei, H.-H., Newman, M., Breeden, M., Kongkaeo, J., Reagan, K., Shin, S.-I., Vizcarra, A., Xu, T., and Zweifel, J. (2026, submitted): ENSO forecast seasonality using the UW-PSL cyclostationary linear inverse model. Code: Vimont, Zweifel and Vizcarra (2026), Zenodo.
- Zhao, S., Jin, F.-F., Stuecker, M. F., Thompson, P. R., Kug, J.-S., McPhaden, M. J., Cane, M. A., Wittenberg, A. T., and Cai, W. (2024): Explainable El Niño predictability from climate mode interactions. *Nature*, 630, 891-898. https://doi.org/10.1038/s41586-024-07534-6
