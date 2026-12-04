"""XRO forecasts (Zhao et al. 2024; third_party/XRO, unchanged): every XRO here is XRO(ncycle=12, ac_order=2) fitted
with fit_matrix(maskb=['IOD'], maskNT=['T2', 'TH']), the control model of the XRO paper, and run with red noise.

    forecast_2026()     the XRO trained on the observed indices of 1979-2022 (xro_indices.observed: the supplied
                        file, SASD corrected) from the state of October 2026: XRO_N_MEMBER members, monthly, to
                        XRO_FORECAST_MONTHS months, seed XRO_SEED; the settings of the supplied forecast file
    hindcasts()         the strong observed October starts (XRO_HINDCAST_STARTS) forecast by XROs that have not seen
                        what followed: indices made here from 1958 (xro_indices.observed_monthly) as anomalies from
                        the 30 years before each year (the first 30 years of a record where fewer exist: the
                        thermocline index before 1988), training 1979-2022 without the years y-2 .. y+4 of a start
                        in year y (missing values, which the fit drops with the tendencies into them); seed XRO_SEED
                        + position of the start
    cross_model()       every October start of the validation runs (xro_indices.validation_states) forecast by the
                        XRO of each of the 33 library runs, trained on all its kept years; nothing scaled between
                        the two worlds; seed XRO_SEED + start position + XRO_SEED_LIBRARY x (200 + library position)

Hindcasts and cross-model forecasts integrate XRO_HINDCAST_MONTHS months; a member whose Nino3.4 is not finite or
leaves +-XRO_RUNAWAY_K at any lead is dropped.  Their winter value is the mean of the monthly Nino3.4 of the
November to January of each winter.
"""
import sys
import warnings
from multiprocessing import Pool

import netCDF4
import numpy as np
import xarray as xr

from . import winter, xro_indices
from .cross_model import truth as run_truth
from . import settings as S

sys.path.insert(0, str(S.THIRD_PARTY / 'XRO'))
from XRO.core import XRO                                      # noqa: E402

NAMES = S.XRO_NAMES
HALF = np.array([-S.HALF_K, S.HALF_K])
_SPAN = winter.winter_span()[:3]                              # (winter, 2): first lead of the season, lead after it
WINTER_MONTHS = np.array([np.arange(a, b) for a, b in _SPAN])  # (3, 3): monthly leads of the winters 1-3
if WINTER_MONTHS.max() > S.XRO_HINDCAST_MONTHS:
    raise ValueError('XRO_HINDCAST_MONTHS does not reach winter 3')


def fit_xro(ds):
    model = XRO(ncycle=12, ac_order=2)
    return model, model.fit_matrix(ds, maskb=['IOD'], maskNT=['T2', 'TH'])


def series_dataset(series, first_year=2001):
    """(month, 10) from a January -> the Dataset fit_matrix takes."""
    t = xr.date_range(f'{first_year}-01', periods=series.shape[0], freq='MS', use_cftime=True)
    return xr.Dataset({k: ('time', series[:, j]) for j, k in enumerate(NAMES)}, coords={'time': t})


def forecast(model, fit, state, n, seed, runaway=S.XRO_RUNAWAY_K):
    """One October start: (member, 3) winter values of winters 1-3, a dropped member NaN; and the number dropped."""
    init = xr.Dataset({k: ('time', [float(v)]) for k, v in zip(NAMES, state)},
                      coords={'time': np.array([f'2001-{S.START_MONTH:02d}-01'], dtype='datetime64[ns]')})
    out = model.reforecast(fit_ds=fit, init_ds=init, n_month=S.XRO_HINDCAST_MONTHS, ncopy=n, seed=seed, noise_type='red')
    x = out['Nino34'].transpose(..., 'member', 'lead').values.reshape(n, S.XRO_HINDCAST_MONTHS + 1)
    bad = ~np.isfinite(x).all(axis=1) | (np.abs(np.nan_to_num(x, nan=np.inf)) > runaway).any(axis=1)
    x[bad] = np.nan
    return x[:, WINTER_MONTHS].mean(axis=-1), int(bad.sum())


def summary(win, cuts):
    """win (member, 3) -> mean (3,), {cut: odds (3, 3)} over the members left (NaN if none)."""
    ok = np.isfinite(win[:, 0])
    if not ok.any():
        return np.full(3, np.nan), {c: np.full((3, 3), np.nan) for c in cuts}
    w = win[ok]
    return w.mean(axis=0), {c: np.stack([(w < lo).mean(axis=0), ((w >= lo) & (w <= hi)).mean(axis=0), (w > hi).mean(axis=0)], axis=-1)
                            for c, (lo, hi) in cuts.items()}


def _train_slice():
    return slice(f'{S.XRO_TRAIN_YEARS[0]}-01', f'{S.XRO_TRAIN_YEARS[1]}-12')


# --------------------------------------------------------------------------------------------------
# The 2026 forecast
# --------------------------------------------------------------------------------------------------
def forecast_2026():
    """S.XRO_FORECAST (the layout of XRO's reforecast: the ten indices (init, lead, member))."""
    inp = xr.open_dataset(S.XRO_OBS_INDICES).load().drop_vars('month', errors='ignore')[NAMES]
    model, fit = fit_xro(inp.sel(time=_train_slice()))
    at = np.where((inp.time.dt.year.values == S.START_YEAR) & (inp.time.dt.month.values == S.START_MONTH))[0]
    if at.size != 1:
        raise ValueError(f'{S.XRO_OBS_INDICES.name} has no {S.START_YEAR}-{S.START_MONTH:02d}')
    out = model.reforecast(fit_ds=fit, init_ds=inp.isel(time=at), n_month=S.XRO_FORECAST_MONTHS, ncopy=S.XRO_N_MEMBER,
                           seed=S.XRO_SEED, noise_type='red')
    for v in out.data_vars:                                   # one start: reforecast leaves init out of the variables
        if 'init' not in out[v].dims:
            out[v] = out[v].expand_dims('init').transpose('init', 'lead', 'member')
    out.attrs = dict(title=f'XRO forecast from {S.START_YEAR}-{S.START_MONTH:02d}, trained on {S.XRO_OBS_INDICES.name} (SASD corrected)',
                     settings=f"XRO(ncycle=12, ac_order=2); fit_matrix on {S.XRO_TRAIN_YEARS[0]}-01..{S.XRO_TRAIN_YEARS[1]}-12, maskb=['IOD'], "
                              f"maskNT=['T2','TH']; reforecast n_month={S.XRO_FORECAST_MONTHS}, ncopy={S.XRO_N_MEMBER}, seed={S.XRO_SEED}, noise_type='red'",
                     anomalies=f'from {S.XRO_CLIM[0]}-{S.XRO_CLIM[1]}', history='enso2026/xro_forecasts.py')
    out.to_netcdf(S.XRO_FORECAST)
    x = out.Nino34.isel(init=0).transpose('member', 'lead').values
    w = x[:, WINTER_MONTHS[1:]].mean(axis=-1)                 # winters 2 and 3
    far = int((np.abs(x[:, :S.XRO_HINDCAST_MONTHS + 1]) > S.XRO_RUNAWAY_K).any(axis=1).sum())
    return (f'XRO forecast from {S.START_YEAR}-{S.START_MONTH:02d}: start {x[0, 0]:.2f} K; winter 2 / 3 mean {w[:, 0].mean():.2f} / {w[:, 1].mean():.2f} K, '
            f'La Nina odds {100 * (w[:, 0] < -S.HALF_K).mean():.1f} / {100 * (w[:, 1] < -S.HALF_K).mean():.1f} %; members beyond {S.XRO_RUNAWAY_K:g} K '
            f'to lead {S.XRO_HINDCAST_MONTHS}: {far}; wrote {S.XRO_FORECAST}')


# --------------------------------------------------------------------------------------------------
# Hindcasts of the strong observed starts
# --------------------------------------------------------------------------------------------------
def _sliding(raw, year, month, n=S.CLIM_YEARS):
    """Anomaly from the n years before each year; a column with fewer earlier years uses its first n years."""
    out = np.full(raw.shape, np.nan)
    for j in range(raw.shape[1]):
        first = int(year[np.isfinite(raw[:, j])].min())
        for y in np.unique(year[year >= first]):
            y0 = max(y - n, first)
            for m in range(1, 13):
                now = (year == y) & (month == m)
                ref = (month == m) & (year >= y0) & (year <= y0 + n - 1)
                if now.any() and ref.sum() == n:
                    out[now, j] = raw[now, j] - raw[ref, j].mean()
    return out


def _fit_without(series, year, month, start):
    """The XRO trained on XRO_TRAIN_YEARS without the years start - XRO_HOLD[0] .. start + XRO_HOLD[1]."""
    keep = (year >= S.XRO_TRAIN_YEARS[0]) & (year <= S.XRO_TRAIN_YEARS[1])
    s, y, m = series[keep].copy(), year[keep], month[keep]
    if m[0] != 1 or np.any(np.diff(y * 12 + m) != 1):
        raise ValueError('a training series starts in January and has no gap')
    out = (y >= start - S.XRO_HOLD[0]) & (y <= start + S.XRO_HOLD[1])
    s[out] = np.nan
    model, fit = fit_xro(series_dataset(s, int(y[0])))
    return model, fit, int(out.sum() // 12)


def hindcast_indices():
    """year, month, (time, 10): the observed indices of the hindcasts, sliding anomalies, XRO_HINDCAST_FIRST to the
    last year of the thermocline index."""
    year, month, raw = xro_indices.observed_monthly()
    last = int(year[np.isfinite(raw[:, NAMES.index('WWV')])].max())
    use = (year >= S.XRO_HINDCAST_FIRST) & (year <= last)
    return year[use], month[use], _sliding(raw, year, month)[use]


def hindcasts(n=S.XRO_N_MEMBER):
    """S.XRO_HINDCAST: nino34 (start, member, winter) of winters 2 and 3."""
    year, month, series = hindcast_indices()
    members = np.full((len(S.XRO_HINDCAST_STARTS), n, 2), np.nan, dtype=np.float32)
    lines = []
    for si, start in enumerate(S.XRO_HINDCAST_STARTS):
        model, fit, n_out = _fit_without(series, year, month, start)
        state = series[np.where((year == start) & (month == S.START_MONTH))[0][0]]
        win, drop = forecast(model, fit, state, n, S.XRO_SEED + si)
        members[si] = win[:, 1:3]
        lines.append(f'  {start}: {n_out} training years held out; October Nino3.4 {state[0]:5.2f} K; winter 2 / 3 mean '
                     f'{np.nanmean(win[:, 1]):5.2f} / {np.nanmean(win[:, 2]):5.2f} K; members dropped {drop}')
    xr.Dataset(dict(nino34=(('start', 'member', 'winter'), members,
                            {'units': 'K', 'long_name': 'winter value of Nino3.4, anomaly from the 30 years before each year'})),
               coords=dict(start=list(S.XRO_HINDCAST_STARTS), winter=[2, 3]),
               attrs=dict(history='enso2026/xro_forecasts.py', training=f'{S.XRO_TRAIN_YEARS[0]}-{S.XRO_TRAIN_YEARS[1]}, sliding anomalies',
                          held_out=f'the years start-{S.XRO_HOLD[0]} .. start+{S.XRO_HOLD[1]} of the training data')).to_netcdf(S.XRO_HINDCAST)
    return '\n'.join([f'XRO hindcasts of {len(S.XRO_HINDCAST_STARTS)} observed October starts, {n} members:'] + lines + [f'wrote {S.XRO_HINDCAST}'])


# --------------------------------------------------------------------------------------------------
# Cross-model forecasts
# --------------------------------------------------------------------------------------------------
_G = {}


def _library_job(job):
    k, run = job
    states, starts, cuts, n, runaway = _G['states'], _G['starts'], _G['cuts'], _G['n'], _G['runaway']
    model, fit = fit_xro(series_dataset(xro_indices.load_series(run)))
    if not np.isfinite(fit['Lac'].values).all():
        raise ValueError(f'{run}: the fit is not finite')
    mean = np.full((starts.size, 3), np.nan)
    odds = {c: np.full((starts.size, 3, 3), np.nan) for c in ('half', 'quartile')}
    drop = 0
    for j, i in enumerate(starts):
        win, d = forecast(model, fit, states[j], n, S.XRO_SEED + int(i) + S.XRO_SEED_LIBRARY * (200 + k), runaway)
        mean[j], od = summary(win, cuts[j])
        for c in odds:
            odds[c][j] = od[c]
        drop += d
    return k, mean, odds, drop / (n * starts.size)


def cross_model(workers=1, n=S.XRO_N_MEMBER, runaway=S.XRO_RUNAWAY_K, out=S.XRO_CROSS):
    """out: mean (library, start, winter), odds_half and odds_quartile (library, start, winter, category), every
    start of XRO_STATES; odds_quartile on the quartiles of the truth run's winter values."""
    with netCDF4.Dataset(S.XRO_STATES) as nc:
        names = [str(s) for s in nc['run_name'][:]]
        run_of, state = np.array(nc['run'][:]), np.array(nc['state'][:])
    if names != S.VALIDATION_RUNS:
        raise ValueError(f'{S.XRO_STATES.name} does not hold the validation runs in their order')
    starts, cuts = [], []
    for k, run in enumerate(names):
        t = run_truth(run)
        sel = np.where(run_of == k)[0]
        if sel.size != t['start'].size:
            raise ValueError(f'{run}: {sel.size} starts in {S.XRO_STATES.name}, {t["start"].size} in the run')
        starts += [int(i) for i in sel]
        cuts += [{'half': HALF, 'quartile': t['peak_cut']}] * sel.size
    starts = np.array(starts)
    _G.update(states=state[starts], starts=starts, cuts=cuts, n=n, runaway=runaway)
    libs = S.LIBRARY_RUNS
    nl = len(libs)
    M = np.full((nl, starts.size, 3), np.nan)
    O = {c: np.full((nl, starts.size, 3, 3), np.nan) for c in ('half', 'quartile')}
    dropped = np.full(nl, np.nan)
    with Pool(min(workers, nl)) as pool:                       # forked: the workers hold _G
        for k, mean, odds, d in pool.imap_unordered(_library_job, list(enumerate(libs))):
            M[k], dropped[k] = mean, d
            for c in O:
                O[c][k] = odds[c]
    with netCDF4.Dataset(out, 'w') as nc:
        nc.title = 'Every October start of the validation runs forecast by the XRO of each library run (cross-model)'
        nc.settings = (f"XRO(ncycle=12, ac_order=2).fit_matrix(maskb=['IOD'], maskNT=['T2','TH']) on every kept year of the library run; reforecast "
                       f"n_month={S.XRO_HINDCAST_MONTHS}, ncopy={n}, seed={S.XRO_SEED} + start + {S.XRO_SEED_LIBRARY} x (200 + library), "
                       f"noise_type='red'; members beyond {runaway} K dropped")
        nc.history = 'enso2026/xro_forecasts.py'
        nc.createDimension('library', nl)
        nc.createDimension('start', starts.size)
        nc.createDimension('winter', 3)
        nc.createDimension('category', 3)
        v = nc.createVariable('library_name', str, ('library',))
        v[:] = np.array(libs, dtype=object)
        v = nc.createVariable('start', 'i4', ('start',))
        v[:] = starts
        v.long_name = f'position of the start in {S.XRO_STATES.name}'
        v = nc.createVariable('mean', 'f8', ('library', 'start', 'winter'))
        v[:] = M
        v.long_name, v.units = 'forecast mean of the winter value of Nino3.4, winters 1, 2, 3', 'K'
        for c in O:
            v = nc.createVariable(f'odds_{c}', 'f8', ('library', 'start', 'winter', 'category'))
            v[:] = O[c]
            v.long_name = 'odds of La Nina / neutral / El Nino' + (f' at -{S.HALF_K} / +{S.HALF_K} K' if c == 'half' else ", on the truth run's quartiles")
        v = nc.createVariable('dropped_share', 'f8', ('library',))
        v[:] = dropped
        v.long_name = f'share of the members dropped (Nino3.4 beyond {runaway} K at a lead, or not finite)'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mw = np.nanmean(np.nanmean(M, axis=0)[:, 1:], axis=0)
    return (f'{starts.size} October starts of {len(names)} validation runs forecast by {nl} library XROs, {n} members each; dropped '
            f'{100 * dropped.mean():.2f} % of the members; mean forecast winter 2 / 3 {mw[0]:.2f} / {mw[1]:.2f} K; wrote {out}')
