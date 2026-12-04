"""Every setting of the study, once: paths, grids, model lists, thresholds, periods, ensemble sizes, seeds.

No other module defines a path or a method constant, and nothing here depends on the environment.
The forecast is the one of the paper: started in October 2026, the last full month of observations.
"""
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------------------
CODE = Path(__file__).resolve().parents[1]
# DATA is the folder everything is written to.  As it stands it is the folder of the repository, which holds the data
# bundle (figure_inputs/), so the figure step runs from a clone as it is.  To run the whole chain, set DATA to a folder
# with room for 20 GB (docs/REPRODUCE.md): the chain then writes its own figure_inputs/ there and reads that one.
DATA = CODE
FIGURE_INPUTS = DATA / 'figure_inputs'                             # all the two figure scripts read: the data bundle
FIGURES = CODE / 'paper'                                           # the two figures and the numbers behind them

# The files the chain starts from are pinned by name, size and sha256 in inputs/*.csv (docs/INPUTS.md); inputs.py
# hands out their paths and step s00 checks them:
#   start_files.csv        monthly tos and zos anomalies of piControl runs on the 2x2 grid, 20 C isotherm depths
#   raw_files.csv          ERSSTv5 and ORAS5 as they lie on glade
#   third_party_files.csv  the files supplied by other people, named below
INPUT_LISTS = CODE / 'inputs'

# What the steps write.
ORAS5_ZOS_2X2 = DATA / 'oras5' / 'zos_2x2.nc'                      # s01: dynamic sea level on the 2x2 grid
ORAS5_NINO34 = DATA / 'oras5' / 'nino34_monthly.nc'                # s01: Nino3.4 of the ORAS5 sea surface temperature
ORAS5_THERMOCLINE = DATA / 'oras5' / 'thermocline_index.nc'        # s01: 20 C isotherm depth, equatorial Pacific
OBS_DIR = DATA / 'obs'                                             # s02: <product>.nc, observed anomalies on the 2x2 grid
LIBRARY_DIR = DATA / 'library'                                     # s03: <model or run>.nc, the Indo-Pacific box of a control run
MA_FORECAST = DATA / 'ma' / 'forecast_october.nc'                  # s04: analogs of every October start
MODEL_STARTS = DATA / 'model_world' / 'october_starts.nc'          # s05: every October of the 42 control runs
CSLIM_DIR = DATA / 'cslim'
CSLIM_FORECAST = CSLIM_DIR / 'obs_forecast_2026.nc'                # s07: the 2026 forecast (fixed baseline, moved to 1991-2020)
CSLIM_FORECAST_SLIDING = CSLIM_DIR / 'obs_forecast_sliding.nc'     # s07: every October start on the sliding baseline
CSLIM_CROSSVAL = CSLIM_DIR / 'obs_crossval.nc'                     # s07: cross-validated forecasts of the October starts
CSLIM_RUN_DIR = CSLIM_DIR / 'library'                              # s08: <run>.npz, the CSLIM of each of the 33 library runs
CSLIM_CROSS_DIR = CSLIM_DIR / 'cross_model'                        # s08: <validation run>.nc, its October starts forecast by those CSLIMs
XRO_DIR = DATA / 'xro'
XRO_OBS_INDICES = XRO_DIR / 'obs_indices.nc'                       # s09: the supplied observed indices, SASD corrected
XRO_SERIES_DIR = XRO_DIR / 'series'                                # s09: <run>.nc, the ten indices of each control run, monthly
XRO_STATES = XRO_DIR / 'validation_states.nc'                      # s09: every October start of the 8 validation runs
XRO_FORECAST = XRO_DIR / 'forecast_2026.nc'                        # s10: the 2026 forecast of the observation-trained XRO
XRO_HINDCAST = XRO_DIR / 'observed_hindcasts.nc'                   # s10: hindcasts of the strong observed starts, years held out
XRO_CROSS = XRO_DIR / 'cross_model.nc'                             # s10: every October start of the validation runs forecast by the 33 library XROs
CROSS_ANALOG_DIR = DATA / 'cross_model' / 'analogs'                # s06: <validation run>.nc, analogs of its October starts in the 33 runs
CROSS_SCORES = DATA / 'cross_model' / 'scores.json'                # s11: the cross-model scores of the four methods and of their mean (Figure 2 (c)): strong starts, every start
THIRD_PARTY = CODE / 'third_party'                                # code and fonts of other people, vendored unchanged
FONT_DIR = THIRD_PARTY / 'fonts'                                  # Liberation Sans 1.07.4, the font of the figures

# The figure inputs (s12, docs/DATA_BUNDLE.md): all that steps/s13_figures.py reads.
FI_OBSERVED = FIGURE_INPUTS / 'observed_nino34.nc'                 # ERSSTv5 Nino3.4: the whole record and around every October start
FI_ORAS5_NINO34 = FIGURE_INPUTS / 'oras5_nino34.nc'                # ORAS5 Nino3.4 (the climatology of the AI-optimized analogs)
FI_MODEL_STARTS = FIGURE_INPUTS / 'model_october_starts.nc'        # every October of the 42 control runs
FI_MA = FIGURE_INPUTS / 'ma_forecasts.nc'                          # the 15 analogs of each library for every October start
FI_CSLIM_2026 = FIGURE_INPUTS / 'cslim_forecast_2026.nc'           # the 2026 CSLIM forecast
FI_CSLIM_CROSSVAL = FIGURE_INPUTS / 'cslim_crossval.nc'            # cross-validated CSLIM forecasts of the October starts in the training years
FI_CSLIM_AFTER = FIGURE_INPUTS / 'cslim_after_training.nc'         # CSLIM forecasts of the October starts after the training years
FI_XRO_2026 = FIGURE_INPUTS / 'xro_forecast_2026.nc'               # the 2026 XRO forecast
FI_XRO_HINDCAST = FIGURE_INPUTS / 'xro_hindcasts.nc'               # XRO hindcasts of the strong observed starts
FI_SCORES = FIGURE_INPUTS / 'cross_model_scores.json'              # Figure 2 (c)

# Files supplied by other people.
_SUPPLIED = Path('/glade/u/home/lenssen/ModelAnalogENSO')
AI_FILE = _SUPPLIED / 'AI_Analogs' / 'nino34_seasonal_month10_obs_fs30ext_pred48.nc'    # K. Toride: AI-optimized analogs, leads -1..48
AI_FILE_FIRST = _SUPPLIED / 'AI_Analogs' / 'nino34_seasonal_month10_obs_fs30ext.nc'     # K. Toride: the first file, leads 0..36
AI_VALIDATION_FILE = Path('/glade/work/lenssen/ModelAnalogENSO/toride_test_forecasts/nino34_seasonal_month10_val.nc')
XRO_INDICES_FILE = _SUPPLIED / 'xro' / 'InputDataFromTongtong' / 'xro_indices_1979_2026.nc'       # T. Xu: observed XRO indices
XRO_SUPPLIED_FORECAST = _SUPPLIED / 'xro' / 'forecastData' / 'xro_real_time_2023-2026_1000Members.nc'
NMME_FILE = _SUPPLIED / 'NMME' / 'ONI_OISST_ALLmodels_bystart.nc'                       # NMME forecasts of the ONI
# ... and in the figure inputs, unchanged and under their own names
FI_AI, FI_AI_FIRST, FI_NMME = (FIGURE_INPUTS / f.name for f in (AI_FILE, AI_FILE_FIRST, NMME_FILE))

# --------------------------------------------------------------------------------------------------
# The forecast
# --------------------------------------------------------------------------------------------------
START_MONTH = 10                # October: the last observed month
START_LABEL = 'November 1'      # how Figure 2 names the start: the state of October is what the NMME calls the November 1 start
START_YEAR = 2026
FIRST_YEAR = 1958               # first October start (ORAS5 begins in 1958)
DOUBLE_FIRST_YEAR = 1950        # first winter (the year of its November) of the observed count of La Nina in two winters in a row
REFERENCE_CLIM = (1991, 2020)   # the 2026 forecast is shown as anomalies from this period
CLIM_YEARS = 30                 # every other anomaly of observations: from the 30 years before its year
WINTER_SEASON = 'NDJ'           # the winter value of Nino3.4: the November-January mean
N_WINTER = 4                    # winters followed from a start; index 0 is the winter that begins with the start
FORECAST_WINTERS = (1, 2)       # indices of the two forecast winters: "winter 2" and "winter 3" of the paper
STRONG_SD = 2.0                 # a strong El Nino start: October Nino3.4 of at least 2 standard deviations
HALF_K = 0.5                    # La Nina below -0.5 K, El Nino above +0.5 K
N_MIN = 5                       # a run is scored only with at least this many strong starts
N_BOOT = 300                    # resamples behind every 5-95 % range of a score
MMM_SEED = 20261203             # resampling of the members behind the sampling range of the MMM bar (Figure 2 (b); numbers file only)
MMM_N_BOOT = 100000             # its number of resamples
# The rows of the cross-model scores (Figure 2 (c)): method -> label.  The label also seeds the resampling of the
# row's range: default_rng([CSLIM_SEED, crc32(label)]); the XRO row was scored on its own with default_rng(CSLIM_SEED).
# The scores over every start: default_rng([CSLIM_SEED, crc32(label + ', every start')]) for every row.
# The MMM row is the mean of the four methods' forecasts, start by start (cross_model.mmm_forecasts).
CROSS_MODEL_ROWS = {'MA': 'MA, 15 per run', 'AI-MA': 'AI-MA, his members', 'CSLIM': 'CSLIM, mean of the single-run CSLIMs',
                    'XRO': 'XRO, mean of the XROs of 33 library runs', 'MMM': 'MMM, mean of the four methods'}

# --------------------------------------------------------------------------------------------------
# Observations: ERSSTv5 sea surface temperature and ORAS5 dynamic sea level
# --------------------------------------------------------------------------------------------------
# first year of the record used for the climatology rule, first year written, years that define sigma
OBS_PRODUCTS = {
    'ERSSTv5': {'var': 'tos', 'clim_first_year': 1854, 'out_first_year': 1950, 'sigma_years': (1958, 2024)},
    'ORAS5': {'var': 'zos', 'clim_first_year': 1958, 'out_first_year': 1958, 'sigma_years': (1958, 2024)},
}
OBS_SET = {'tos': 'ERSSTv5', 'zos': 'ORAS5'}        # the products of the observed start states
OBS_SET_NAME = 'ERSSTv5+ORAS5'
SIZE_YEARS = (1958, 2025)       # the size of an observed start: its anomaly over the standard deviation of that month's anomalies in these years
ORAS5_SSH_FIRST = (2024, 1)     # CDS sea surface height is read from this month: 2024 checks the processing, later months extend the glade copy
ORAS5_MAX_GLOBAL_MEAN_ERROR = 0.0005        # m; the global mean removed here against the one removed in the glade copy

# --------------------------------------------------------------------------------------------------
# Grid and domains.  The common grid is 2x2 with cell centers at odd degrees; a box holds the cells whose
# centers lie strictly inside it.
# --------------------------------------------------------------------------------------------------
LON = np.arange(1.0, 360.0, 2.0)
LAT = np.arange(-89.0, 90.0, 2.0)
TARGET_LON = (30.0, 280.0)      # tropical Indo-Pacific analog domain, 30E-80W
TARGET_LAT = (-30.0, 30.0)
NINO34_LON = (190.0, 240.0)     # 170W-120W
NINO34_LAT = (-5.0, 5.0)        # the rows centered on 5S and 5N count half
LON_SEL = np.where((LON > TARGET_LON[0]) & (LON < TARGET_LON[1]))[0]      # 125 cells
LAT_SEL = np.where((LAT > TARGET_LAT[0]) & (LAT < TARGET_LAT[1]))[0]      # 30 cells
BOX_LON = LON[LON_SEL]
BOX_LAT = LAT[LAT_SEL]
FIELDS = ('tos', 'zos')         # fields that rank analogs, equal weight after normalization

# --------------------------------------------------------------------------------------------------
# Model analogs (MA)
# --------------------------------------------------------------------------------------------------
ENSEMBLE_SIZE = 15              # analogs per library that make the forecast
ANALOG_SIZE = 50                # ranked analogs saved per start
MONTHS_BACK, MONTHS_AHEAD = 33, 63      # months kept before and after an October start

# The library of the forecast: 42 piControl runs, in the order that fixes the pooled order of the members.
# Nine are the files of Lenssen et al. (2024) under their names there; the others were processed for this study.
EXPANDED = ['CM4', 'ESM4', 'CanESM5', 'MIROC6', 'CESM1-1-CAM5-CMIP5', 'CESM2', 'GISS-E2-1-G', 'CESM1-NMME', 'CCSM4-NMME',
            'CM2.1-NMME', 'UKESM1-0-LL', 'EC-Earth3', 'INM-CM5-0', 'IPSL-CM6A-LR', 'MPI-ESM1-2-LR', 'ACCESS-ESM1-5',
            'MPI-ESM-1-2-HAM', 'MRI-ESM2-0', 'SAM0-UNICON', 'FIO-ESM-2-0', 'INM-CM4-8', 'NorESM2-LM', 'CanESM5-CanOE',
            'EC-Earth3-Veg-LR', 'CNRM-ESM2-1', 'HadGEM3-GC31-LL', 'CESM2-WACCM-FV2', 'CESM2-FV2', 'AWI-CM-1-1-MR',
            'EC-Earth3-Veg', 'MPI-ESM1-2-HR', 'CAMS-CSM1-0', 'NorESM2-MM', 'E3SM-1-0', 'MIROC-ES2L', 'NorCPM1', 'FGOALS-f3-L',
            'HadGEM3-GC31-MM', 'CIESM', 'CMCC-CM2-SR5', 'KIOST-ESM', 'CESM2-WACCM']
EXPANDED_FROM_PAPER2024 = ['CM4', 'ESM4', 'CanESM5', 'MIROC6', 'CESM1-1-CAM5-CMIP5', 'CESM2', 'CESM1-NMME', 'CCSM4-NMME', 'CM2.1-NMME']

# --------------------------------------------------------------------------------------------------
# The cross-model test: every method trained on the library runs of Toride's AI-optimized analogs and scored
# on the strong October starts of his independent validation runs.  (model, member, years in his table)
# --------------------------------------------------------------------------------------------------
TORIDE_LIBRARY = [
    ('CAS-ESM2-0', 'r1i1p1f1', 518), ('FGOALS-f3-L', 'r1i1p1f1', 469), ('FGOALS-g3', 'r1i1p1f1', 669),
    ('CESM2-FV2', 'r1i1p1f1', 469), ('CESM2-WACCM-FV2', 'r1i1p1f1', 469), ('CESM2-WACCM', 'r1i1p1f1', 468),
    ('CESM2', 'r1i1p1f1', 1169), ('CIESM', 'r1i1p1f1', 469), ('CMCC-CM2-SR5', 'r1i1p1f1', 469),
    ('CMCC-ESM2', 'r1i1p1f1', 469), ('CNRM-CM6-1-HR', 'r1i1p1f2', 269), ('CNRM-CM6-1', 'r1i1p1f2', 469),
    ('CNRM-ESM2-1', 'r1i1p1f2', 469), ('E3SM-1-0', 'r1i1p1f1', 469), ('E3SM-1-1-ECA', 'r1i1p1f1', 134),
    ('EC-Earth3-AerChem', 'r1i1p1f1', 280), ('EC-Earth3-CC', 'r1i1p1f1', 474), ('EC-Earth3-LR', 'r1i1p1f1', 170),
    ('EC-Earth3-Veg-LR', 'r1i1p1f1', 470), ('EC-Earth3-Veg', 'r1i1p1f1', 469), ('EC-Earth3', 'r1i1p1f1', 470),
    ('EC-Earth3', 'r2i1p1f1', 573), ('HadGEM3-GC31-LL', 'r1i1p1f1', 469), ('HadGEM3-GC31-MM', 'r1i1p1f1', 469),
    ('UKESM1-0-LL', 'r1i1p1f2', 1849), ('MIROC6', 'r1i1p1f1', 769), ('MPI-ESM-1-2-HAM', 'r1i1p1f1', 749),
    ('MPI-ESM1-2-LR', 'r1i1p1f1', 969), ('MRI-ESM2-0', 'r1i1p1f1', 670), ('MRI-ESM2-0', 'r1i2p1f1', 220),
    ('NorESM2-LM', 'r1i1p1f1', 470), ('NorESM2-MM', 'r1i1p1f1', 469), ('SAM0-UNICON', 'r1i1p1f1', 669)]
# His library has a 34th run, NorESM1-F r1i1p1f1 (169 years, between MRI-ESM2-0 r1i2p1f1 and NorESM2-LM).  It has no
# thermocline data on ESGF, so no method uses it here: the 33 runs above are the library of all four.
TORIDE_LEFT_OUT = ('NorESM1-F', 'r1i1p1f1', 169)
TORIDE_VALIDATION = [
    ('AWI-CM-1-1-MR', 'r1i1p1f1', 469), ('CAMS-CSM1-0', 'r1i1p1f1', 469), ('CanESM5', 'r1i1p1f1', 969),
    ('CanESM5', 'r1i1p2f1', 1020), ('GFDL-CM4', 'r1i1p1f1', 469), ('GFDL-ESM4', 'r1i1p1f1', 469),
    ('GISS-E2-1-G', 'r1i1p1f1', 820), ('IPSL-CM6A-LR', 'r1i1p1f1', 969)]
TORIDE_TRIM = 15                # years his 31-year running climatology costs at each end of a run
TORIDE_FIRST_YEAR_OF_COPY = {'CIESM_r1i1p1f1': 151}      # the year of his run with which the file here starts (1 otherwise)
AI_ANALOGS_PER_RUN = 8          # members per library run in Toride's ensembles
# His observed start states are anomalies from the 30 years that end with the start; for the starts before the last of
# these years, from the fixed monthly means of these years (the attributes of his files)
TORIDE_FIXED_CLIM = (1958, 1987)


def run_name(model, member):
    return f'{model}_{member}'


LIBRARY_RUNS = [run_name(m, v) for m, v, _ in TORIDE_LIBRARY]
VALIDATION_RUNS = [run_name(m, v) for m, v, _ in TORIDE_VALIDATION]

# --------------------------------------------------------------------------------------------------
# CSLIM (cyclostationary linear inverse model; Vimont et al. 2026)
# --------------------------------------------------------------------------------------------------
CSLIM_N_PC = {'tos': 11, 'zos': 5}
CSLIM_TRAIN_YEARS = (1958, 2022)
CSLIM_LON = (100.0, 280.0)
CSLIM_LAT = {'tos': (-30.0, 30.0), 'zos': (-26.0, 26.0)}
CSLIM_N_MEMBER = 1000           # noise members of a forecast, drawn as one block
CSLIM_BLOCKS_2026 = 100         # the 2026 forecast has this many blocks of them (100,000 members): its odds are quoted
CSLIM_SEED = 20261123           # also the seed of every score's resampling
CSLIM_STEPS_PER_MONTH = 240     # 3-hour time step of the stochastic integration, months of 30 days
CSLIM_CV_BLOCK = 5              # cross-validation of the observation-trained CSLIM: blocks of five years ...
CSLIM_CV_BUFFER = (2, 4)        # ... left out with this many years before and after; EOFs recomputed per fold

# --------------------------------------------------------------------------------------------------
# XRO (extended nonlinear recharge oscillator; Zhao et al. 2024)
# --------------------------------------------------------------------------------------------------
XRO_CLIM = (1991, 2020)
XRO_TRAIN_YEARS = (1979, 2022)
XRO_N_MEMBER = 1000
XRO_SEED = 1000
XRO_RUNAWAY_K = 5.0             # hindcasts and cross-model forecasts: a member whose Nino3.4 leaves +-5 K is dropped
XRO_FORECAST_MONTHS = 48        # the 2026 forecast: months integrated, as the supplied forecast file
XRO_HINDCAST_MONTHS = 28        # hindcasts and cross-model forecasts: months integrated, to the end of winter 3
XRO_HINDCAST_STARTS = (1965, 1972, 1982, 1997, 2015, 2023)        # strong observed October starts (2023: after the training)
XRO_HINDCAST_FIRST = 1958       # first year of the indices made here for the hindcasts (ORAS5 begins in 1958)
XRO_HOLD = (2, 4)               # hindcast of a start in year y: training without the years y-2 .. y+4 (as CSLIM_CV_BUFFER)
XRO_SEED_LIBRARY = 100000       # cross-model seed: XRO_SEED + start position + XRO_SEED_LIBRARY * (200 + library position)
# The state, in this order; the three dipoles are a western box minus an eastern one.
XRO_NAMES = ['Nino34', 'WWV', 'NPMM', 'SPMM', 'IOB', 'IOD', 'SIOD', 'TNA', 'ATL3', 'SASD']
XRO_DIPOLES = {'IOD': ('IOD_W', 'IOD_E'), 'SIOD': ('SIOD_W', 'SIOD_E'), 'SASD': ('SASD_W', 'SASD_E')}
XRO_SASD_E_SUPPLIED = ((-30, -20), (320, 360))     # the eastern SASD box of the supplied index file (should end at 20E)
# Boxes of the ten XRO indices: (south, north), (west, east) in degrees; east beyond 360 wraps.  WWV is the
# thermocline index (depth of the 20 C isotherm).
XRO_REGIONS = {
    'Nino34': ((-5, 5), (190, 240)), 'WWV': ((-5, 5), (120, 280)), 'NPMM': ((10, 25), (200, 240)),
    'SPMM': ((-25, -15), (250, 270)), 'IOB': ((-20, 20), (40, 100)), 'IOD_W': ((-10, 10), (50, 70)),
    'IOD_E': ((-10, 0), (90, 110)), 'SIOD_W': ((-25, -10), (65, 85)), 'SIOD_E': ((-30, -10), (90, 120)),
    'TNA': ((5, 25), (305, 345)), 'ATL3': ((-3, 3), (340, 360)), 'SASD_W': ((-45, -35), (300, 360)),
    'SASD_E': ((-30, -20), (320, 380))}                # the eastern SASD box is 40W-20E

# --------------------------------------------------------------------------------------------------
# NMME, Figure 1
# --------------------------------------------------------------------------------------------------
NMME_CLIM = (1991, 2020)
FIG1_SEED = 20261120            # resampling of the model curves of Figure 1 (c)
FIG1_HALF_WIDTH = 0.25          # (c): running window of start sizes, +- this many standard deviations
FIG1_CENTERS = np.arange(0.5, 3.76, 0.05)       # (c): centers of the window
FIG1_MIN_STARTS, FIG1_MIN_MODELS = 30, 8        # (c): a window is drawn with at least this many starts from this many runs
FIG1_N_BOOT = 2000              # (c): resamples of whole runs behind the 5-95 % bands
