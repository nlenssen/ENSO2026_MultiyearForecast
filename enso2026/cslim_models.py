"""CSLIMs trained on control runs, for the cross-model skill of Figure 2 (c): the CSLIM of each of the 33 library
runs of Toride's set forecasts the October states of his 8 validation runs.  The forecast of the real world is the
observation-trained CSLIM (cslim_obs.py); no model information enters it.

    fit(run)            the CSLIM of a whole library run: EOFs of SST and sea level on the CSLIM domain (the cells of
                        the library file), 11 + 5 PCs, operators from every pair of years
    cross(truth, fits)  the validation run's October starts forecast by every library CSLIM, with no scaling between
                        the two worlds: the truth's fields are projected on the library's EOFs as they are, the
                        forecast Nino3.4 is read in kelvin, and the library's noise is its own

A forecast is the deterministic forecast (eq. 5 of Vimont et al. 2026) plus a noise ensemble sampled month by month
from the closed form (cslim.noise_ensemble_exact); nothing is added for the part of Nino3.4 the PCs leave out.  The
start month and the month before it are the truth's own.  The odds are the shares of the members below -0.5 K,
between, and above +0.5 K.
"""
import zlib

import netCDF4
import numpy as np
import xarray as xr

from . import cslim, grid, winter
from . import settings as S

N_LEAD = winter.N_LEAD           # 3-month-mean leads kept: 0..39
HALF = np.array([-S.HALF_K, S.HALF_K])
BOX_LON_SEL = np.where((S.BOX_LON > S.CSLIM_LON[0]) & (S.BOX_LON < S.CSLIM_LON[1]))[0]
BOX_LAT_SEL = {f: np.where((S.BOX_LAT > lo) & (S.BOX_LAT < hi))[0] for f, (lo, hi) in S.CSLIM_LAT.items()}
LAT = {f: S.BOX_LAT[BOX_LAT_SEL[f]] for f in S.FIELDS}
LON = S.BOX_LON[BOX_LON_SEL]
SEASON_POS = winter.SEASONS.index(S.WINTER_SEASON)


def load_run(name):
    """Anomaly fields of a control run on the CSLIM domain {field: (time, lat, lon) float32, NaN = land}."""
    fields = {}
    with netCDF4.Dataset(S.LIBRARY_DIR / f'{name}.nc') as nc:
        for f in S.FIELDS:
            a = np.ma.filled(nc[f'{f}_box'][:, BOX_LAT_SEL[f][0]:BOX_LAT_SEL[f][-1] + 1, BOX_LON_SEL[0]:BOX_LON_SEL[-1] + 1], np.nan)
            a = a.astype(np.float32)
            a[a > 1e30] = np.nan
            fields[f] = a
    return fields


def seed(*names):
    return [S.CSLIM_SEED] + [zlib.crc32(str(n).encode()) for n in names]


def noise_n34(ops, hx, rng):
    """Monthly Nino3.4 of the noise ensemble at leads 0..N_LEAD + 1, (member, lead); zero at lead 0."""
    step = np.stack([cslim.step_noise(ops['B'][m], ops['Q'][m]) for m in range(12)])
    return cslim.noise_ensemble_exact(ops['G'], step, S.START_MONTH, N_LEAD + 1, S.CSLIM_N_MEMBER, rng) @ hx


def _odds(mean, noise_sorted, cut):
    """mean (n, X), noise_sorted (member, X) sorted along members, cut (X, 2) -> (n, X, 3): shares of the members
    below cut[:, 0], between, above cut[:, 1]."""
    nm = noise_sorted.shape[0]
    out = np.empty(mean.shape + (3,), dtype=np.float32)
    for k in range(mean.shape[1]):
        lo = np.searchsorted(noise_sorted[:, k], cut[k, 0] - mean[:, k], side='left') / nm
        hi = 1.0 - np.searchsorted(noise_sorted[:, k], cut[k, 1] - mean[:, k], side='right') / nm
        out[:, k, 0], out[:, k, 1], out[:, k, 2] = lo, 1.0 - lo - hi, hi
    return out


def evaluate(monthly, start, mean_monthly, noise):
    """Forecasts of a truth run (monthly Nino3.4 `monthly`) from its states `start`.
    mean_monthly (n, N_LEAD + 2): deterministic monthly Nino3.4 at leads 0..N_LEAD + 1; noise (member, N_LEAD + 2).
    Returns season (n, lead): the mean forecast as centered 3-month means, prob (n, lead, 3), peak_mean (n, W),
    peak_prob (n, W, 3)."""
    mean = mean_monthly.copy()
    mean[:, 0] = monthly[start]
    season = grid.seasonal_mean(np.hstack([monthly[start - 1][:, None], mean]))[:, 1:-1]          # leads 0..N_LEAD
    zs = np.sort(grid.seasonal_mean(np.hstack([np.zeros((noise.shape[0], 1)), noise]))[:, 1:-1], axis=0)
    wl = winter.winter_leads()[:, SEASON_POS]
    return dict(season=season.astype(np.float32), prob=_odds(season, zs, np.tile(HALF, (N_LEAD + 1, 1))),
                peak_mean=season[:, wl].astype(np.float32),
                peak_prob=_odds(season[:, wl], zs[:, wl], np.tile(HALF, (wl.size, 1))))


def fit(name):
    """The CSLIM of a whole library run -> CSLIM_RUN_DIR/<name>.npz (G, B, Q, hx, n_negative and the EOF basis)."""
    fields = load_run(name)
    basis = cslim.fit_basis(fields, LAT, S.CSLIM_N_PC)
    x = cslim.state_of(basis, fields)
    hx = cslim.index_loading(basis, 'tos', cslim.box_weights(LAT['tos'], LON, S.NINO34_LAT, S.NINO34_LON))
    ops = cslim.build_cslim(x)              # no real logarithm: ValueError, the run has no CSLIM and the chain stops
    S.CSLIM_RUN_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(S.CSLIM_RUN_DIR / f'{name}.npz', G=ops['G'], B=ops['B'], Q=ops['Q'], hx=hx, n_negative=ops['n_negative'],
             **{f'{f}_{k}': np.asarray(b[k]) for f, b in basis.items() for k in ('cells', 'weight', 'eof', 'sigma', 'explained')})
    e = {f: basis[f]['explained'].sum() for f in S.FIELDS}
    return (f'{name:28s} {x.shape[0] // 12:5d} yr; variance in the PCs: SST {100 * e["tos"]:3.0f} %, sea level {100 * e["zos"]:3.0f} %; '
            f'negative eigenvalues of Q {int(ops["n_negative"].sum()):2d}')


def load_fit(name):
    z = np.load(S.CSLIM_RUN_DIR / f'{name}.npz')
    basis = {f: dict(cells=z[f'{f}_cells'], weight=z[f'{f}_weight'], eof=z[f'{f}_eof'], sigma=float(z[f'{f}_sigma']),
                     explained=z[f'{f}_explained']) for f in S.FIELDS}
    ops = dict(G=z['G'], B=z['B'], Q=z['Q'])
    return dict(basis=basis, ops=ops, hx=z['hx'], noise=noise_n34(ops, z['hx'], np.random.default_rng(seed(name, 'whole'))))


def cross(truth, fits):
    """The October starts of the validation run `truth` forecast by every library CSLIM of fits {run: load_fit(run)}
    -> CSLIM_CROSS_DIR/<truth>.nc."""
    info = winter.run_nino34(truth)
    start = grid.candidate_indices(info['nt'], S.START_MONTH, S.MONTHS_AHEAD)
    fields = {f: a[start] for f, a in load_run(truth).items()}
    leads = np.arange(N_LEAD + 1)
    ns, nl = start.size, len(fits)
    out = dict(ens_mean=np.empty((ns, nl, N_LEAD + 1), np.float32), prob=np.empty((ns, nl, N_LEAD + 1, 3), np.float32),
               peak_mean=np.empty((ns, nl, S.N_WINTER), np.float32), peak_prob=np.empty((ns, nl, S.N_WINTER, 3), np.float32))
    for j, (lib, L) in enumerate(fits.items()):
        mean = cslim.forecast_mean(L['ops']['G'], cslim.state_of(L['basis'], fields), S.START_MONTH, N_LEAD + 1) @ L['hx']
        ev = evaluate(info['monthly'], start, mean, L['noise'])
        out['ens_mean'][:, j], out['prob'][:, j], out['peak_mean'][:, j], out['peak_prob'][:, j] = ev['season'], ev['prob'], ev['peak_mean'], ev['peak_prob']
    truth_season = info['season'][start[:, None] + leads[None, :]].astype(np.float32)
    truth_peak = winter.winter_value(truth_season, winter.winter_leads())
    ds = xr.Dataset(
        data_vars=dict(
            ens_mean=(('start', 'library', 'lead'), out['ens_mean'], {'units': 'K', 'long_name': 'CSLIM mean forecast of 3-month-mean Nino3.4'}),
            prob=(('start', 'library', 'lead', 'cat'), out['prob']),
            peak_mean=(('start', 'library', 'winter'), out['peak_mean'], {'units': 'K'}),
            peak_prob=(('start', 'library', 'winter', 'cat'), out['peak_prob']),
            truth=(('start', 'lead'), truth_season, {'units': 'K'}),
            truth_peak=(('start', 'winter'), truth_peak.astype(np.float32), {'units': 'K'}),
            truth_peak_cat=(('start', 'winter'), np.where(truth_peak < HALF[0], -1, np.where(truth_peak > HALF[1], 1, 0)).astype(np.int8)),
            start_index=(('start',), start.astype(np.int32)),
            start_nino34=(('start',), info['monthly'][start].astype(np.float32)),
            start_z=(('start',), (info['monthly'][start] / info['sd_monthly'][S.START_MONTH - 1]).astype(np.float32))),
        coords=dict(library=list(fits), lead=leads, cat=['la_nina', 'neutral', 'el_nino'], winter=np.arange(S.N_WINTER)),
        attrs=dict(truth=truth, month=S.START_MONTH, n_member=S.CSLIM_N_MEMBER, n_pc=str(S.CSLIM_N_PC), winter_season=S.WINTER_SEASON))
    S.CSLIM_CROSS_DIR.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(S.CSLIM_CROSS_DIR / f'{truth}.nc', encoding={v: {'zlib': True, 'complevel': 1} for v in ('ens_mean', 'prob', 'peak_prob')})
    big = ds.start_z.values >= S.STRONG_SD
    return f'{truth:28s} {ns:5d} starts, {int(big.sum()):3d} of {S.STRONG_SD:g} sd or more'
