"""The cross-model skill of Figure 2 (c): every method trained on the 33 library runs of Toride's set (control runs
of other models) and scored on the strong October starts (STRONG_SD or more) of his 8 independent validation runs,
and on every October start of those runs.

    search(truth)       step s06: the analogs of every October start of a validation run in each library run, as
                        the forecast finds them for an observed state (analogs.py): SST and sea level on the
                        Indo-Pacific box, the truth's fields over its own sigma, the library's over its own, the
                        library's mask and weights, the same calendar month; the distances as matrix products
                        (|a|^2 + |b|^2 - 2 a.b over the cells both runs have).  One start per pair is redone with
                        grid.analog_distance as a check.
    scores()            step s11: the five rows of Figure 2 (c), over the strong starts and over every start,
                        written to CROSS_SCORES
        MA      15 analogs from each of the 33 runs, raw: the mean of the 33 runs' analog means, the odds the mean of
                their odds
        AI-MA   Toride's AI-optimized members of the same starts (AI_VALIDATION_FILE), without the 8 members that
                come from the run of his library no method here has (TORIDE_LEFT_OUT); his networks were trained on
                all 34 runs, which cannot be undone here
        CSLIM   the mean of the 33 single-run CSLIMs (cslim_models.cross): mean of their means and of their odds
        XRO     the mean of the 33 single-run XROs (xro_forecasts.cross_model), the same way; a library XRO that
                lost all its members for a start (XRO_RUNAWAY_K) is left out of that start's mean
        MMM     the mean of the four rows above, start by start, every method the same weight: the mean of their
                forecast means and of their odds (as the MMM bar of Figure 2 (b) is the mean of the methods'
                shares); a start that lacks the forecast of any method is not scored
Scores: MSESS of the forecast mean against a forecast of zero (per truth the mean squared error over its starts in
units of the truth's variance of the winter value, summed over the truths: every truth the same weight); RPSS of the odds of La Nina / neutral / El
Nino at -0.5 / +0.5 K against the truth run's own frequencies of the three; 5-95 % ranges from N_BOOT resamples of
the starts within each truth.  Winter values as everywhere: the NDJ mean.  The scores over every start are made the
same way from the same forecasts, with resamples of their own (seeded by the row's label + ', every start').
"""
import json
import warnings
import zlib

import netCDF4
import numpy as np
import xarray as xr

from . import grid, winter
from . import settings as S

HALF = np.array([-S.HALF_K, S.HALF_K])
NW = max(S.FORECAST_WINTERS) + 1          # winters scored, from index 0
W = list(S.FORECAST_WINTERS)


# --------------------------------------------------------------------------------------------------
# The truths
# --------------------------------------------------------------------------------------------------
def category(x, cut):
    return np.where(x < cut[0], -1, np.where(x > cut[1], 1, 0))


def truth(run):
    """The October starts of a validation run: start (positions in its months), z (size in sd of its October
    Nino3.4), o (start, N_WINTER) the winter values that followed, var (variance of its winter values), peak_cut
    (their quartiles), cat (start, N_WINTER) La Nina -1 / neutral 0 / El Nino 1 at +-HALF_K, clim (3,) how often
    the run's winter values fall in the three, wl and leads (to read winter values of a 3-month-mean series)."""
    info = winter.run_nino34(run)
    start = grid.candidate_indices(info['nt'], S.START_MONTH, S.MONTHS_AHEAD)
    wl = winter.winter_leads()
    leads = np.arange(wl.max() + 1)
    o = winter.winter_value(info['season'][start[:, None] + leads[None, :]], wl).astype(np.float64)
    w = info['peaks'][np.isfinite(info['peaks'])]
    return dict(run=run, start=start, z=info['monthly'][start] / info['sd_monthly'][S.START_MONTH - 1], o=o,
                var=info['peak_sd'] ** 2, peak_cut=info['peak_cut'], cat=category(o, HALF), wl=wl, leads=leads,
                clim=np.array([(w < HALF[0]).mean(), ((w >= HALF[0]) & (w <= HALF[1])).mean(), (w > HALF[1]).mean()]))


# --------------------------------------------------------------------------------------------------
# Step s06: the analog search
# --------------------------------------------------------------------------------------------------
def _load(run):
    with netCDF4.Dataset(S.LIBRARY_DIR / f'{run}.nc') as nc:
        mask = np.ma.filled(nc['mask_box'][:].astype(np.float64), np.nan)
        mask[mask > 1e30] = np.nan
        m = dict(name=run, mask=mask, nt=nc.dimensions['time'].size, x={}, finite={},
                 sigma={f: float(nc.getncattr(f'sigma_{f}')) for f in S.FIELDS})
        for f in S.FIELDS:
            v = np.ma.filled(nc[f'{f}_box'][:], np.nan).astype(np.float32)
            v[v > 1e30] = np.nan
            v = v.reshape(v.shape[0], -1)
            always, ever = np.isfinite(v).all(axis=0), np.isfinite(v).any(axis=0)
            if not np.array_equal(always, ever):
                raise ValueError(f'{run} {f}: {int((ever & ~always).sum())} cells are missing in some months only')
            m['x'][f], m['finite'][f] = v, always
    m['w'] = np.nan_to_num(grid.box_weights(mask)).ravel()
    m['idx'] = grid.candidate_indices(m['nt'], S.START_MONTH, S.MONTHS_AHEAD)
    m['z'] = {f: np.nan_to_num(m['x'][f][m['idx']].astype(np.float64)) / m['sigma'][f] for f in S.FIELDS}
    m['z2'] = {f: z * z for f, z in m['z'].items()}
    return m


def _check(T, L, s, top):
    """Start s of T against L with grid.analog_distance: (same ranked analogs, largest relative distance difference)."""
    shape = (S.BOX_LAT.size, S.BOX_LON.size)
    target = {f: T['x'][f][T['idx'][s]].astype(np.float64).reshape(shape) * L['mask'] for f in S.FIELDS}
    lib = {f: L['x'][f][L['idx']].reshape((-1,) + shape) for f in S.FIELDS}
    err = grid.analog_distance(target, T['sigma'], lib, L['sigma'], grid.box_weights(L['mask']))
    order, d = grid.rank_analogs(err, S.ANALOG_SIZE)
    return np.array_equal(L['idx'][order], L['idx'][top[0]]), float(np.max(np.abs(top[1] / d - 1)))


def search(truth_run, libraries=None):
    """S.CROSS_ANALOG_DIR/<truth_run>.nc: start_index (start,), analog_index and analog_distance (start, library,
    rank), the analogs best first as positions on the library's time axis.  Returns a line for the log."""
    libraries = libraries or [_load(r) for r in S.LIBRARY_RUNS]
    T = _load(truth_run)
    k, ns = S.ANALOG_SIZE, T['idx'].size
    out_i = np.full((ns, len(libraries), k), -1, dtype=np.int32)
    out_d = np.full((ns, len(libraries), k), np.nan, dtype=np.float32)
    same, worst = 0, 0.0
    s_check = int(np.argmax(np.nansum(T['x']['tos'][T['idx']], axis=1)))      # any start will do: the warmest
    for j, L in enumerate(libraries):
        D = 0.0
        for f in S.FIELDS:
            wc = L['w'] * (T['finite'][f] & L['finite'][f])
            D = D + (T['z2'][f] @ wc)[:, None] + (L['z2'][f] @ wc)[None, :] - 2.0 * (T['z'][f] @ (L['z'][f] * L['w'][None, :]).T)
        part = np.argpartition(D, k, axis=1)[:, :k]
        d_part = np.take_along_axis(D, part, axis=1)
        order = np.argsort(d_part, axis=1, kind='stable')
        top = np.take_along_axis(part, order, axis=1)
        out_i[:, j] = L['idx'][top]
        out_d[:, j] = np.take_along_axis(d_part, order, axis=1)
        ok, rel = _check(T, L, s_check, (top[s_check], out_d[s_check, j].astype(np.float64)))
        same += ok
        worst = max(worst, rel)
    S.CROSS_ANALOG_DIR.mkdir(parents=True, exist_ok=True)
    xr.Dataset(dict(start_index=(('start',), T['idx'].astype(np.int32), {'long_name': 'position of the start on the time axis of the run'}),
                    analog_index=(('start', 'library', 'rank'), out_i, {'long_name': 'position of the analog on the library time axis, best first'}),
                    analog_distance=(('start', 'library', 'rank'), out_d)),
               coords=dict(library=[L['name'] for L in libraries]),
               attrs=dict(truth=truth_run, month=S.START_MONTH, n_lead=S.MONTHS_AHEAD, history='enso2026/cross_model.py')).to_netcdf(
        S.CROSS_ANALOG_DIR / f'{truth_run}.nc', encoding={v: {'zlib': True, 'complevel': 1} for v in ('analog_index', 'analog_distance')})
    return (f'{truth_run:28s} {ns:5d} starts in {len(libraries)} library runs; check against grid.analog_distance: same ranked analogs '
            f'{same} of {len(libraries)}, largest relative distance difference {worst:.1e}')


# --------------------------------------------------------------------------------------------------
# Step s11: the scores
# --------------------------------------------------------------------------------------------------
def rps_of(p, ocum):
    """p (..., 3) odds, ocum (..., 2) what happened as cumulative indicators -> ranked probability score."""
    return ((np.cumsum(p, axis=-1)[..., :2] - ocum) ** 2).sum(axis=-1)


def skill(parts, rng):
    """parts: per truth dict(se (n, NW), rps (n, NW), o (n, NW), ocum (n, NW, 2), var, clim); rows with NaN are
    left out (no forecast).  Returns msess, rpss (NW, 3): value, 5 %, 95 %; and the numbers of truths and starts."""
    num = {'mse': 0.0, 'rps': 0.0}
    den = {'mse': 0.0, 'rps': 0.0}
    n_truth = n_start = 0
    for x in parts:
        ok = np.isfinite(x['se']).all(axis=1) & np.isfinite(x['rps']).all(axis=1)
        n = int(ok.sum())
        if n < S.N_MIN:
            continue
        n_truth, n_start = n_truth + 1, n_start + n
        w = np.concatenate([np.ones((1, n)), rng.multinomial(n, np.full(n, 1.0 / n), size=S.N_BOOT)]) / n
        num['mse'] = num['mse'] + w @ x['se'][ok] / x['var']
        den['mse'] = den['mse'] + w @ (x['o'][ok] ** 2) / x['var']
        num['rps'] = num['rps'] + w @ x['rps'][ok]
        den['rps'] = den['rps'] + w @ rps_of(x['clim'], x['ocum'][ok])
    out = []
    for k in ('mse', 'rps'):
        with np.errstate(invalid='ignore', divide='ignore'):
            s = np.where(den[k] > 1e-9, 1 - num[k] / den[k], np.nan)
        out.append(np.stack([s[0], *np.nanquantile(s[1:], [0.05, 0.95], axis=0)], axis=-1))
    return out[0], out[1], n_truth, n_start


def score(forecasts, truths, rng, strong=True):
    """forecasts {run: (mean (start, >= NW), odds (start, >= NW, 3))} over every start of the truth; the strong
    starts are scored, or every start (strong=False)."""
    parts = []
    for run, (mean, odds) in forecasts.items():
        t = truths[run]
        sel = t['z'] >= S.STRONG_SD if strong else np.ones(t['z'].size, dtype=bool)
        if sel.sum() < S.N_MIN:
            continue
        ocum = np.stack([t['cat'][sel] <= -1, t['cat'][sel] <= 0], axis=-1).astype(np.float64)[:, :NW]
        o = t['o'][sel][:, :NW]
        parts.append(dict(se=(mean[sel][:, :NW] - o) ** 2, rps=rps_of(odds[sel][:, :NW], ocum), o=o, ocum=ocum, var=t['var'], clim=t['clim']))
    return skill(parts, rng)


def _shares(x, cut):
    """x (n, member, winter), cut (2,) -> (n, winter, 3)"""
    return np.stack([(x < cut[0]).mean(axis=1), ((x >= cut[0]) & (x <= cut[1])).mean(axis=1), (x > cut[1]).mean(axis=1)], axis=-1)


def ma_forecasts(truths, k=S.ENSEMBLE_SIZE):
    info = {lib: winter.run_nino34(lib) for lib in S.LIBRARY_RUNS}
    out = {}
    for run, t in truths.items():
        a_all = xr.open_dataset(S.CROSS_ANALOG_DIR / f'{run}.nc')
        if not np.array_equal(a_all.start_index.values, t['start']):
            raise ValueError(f'{run}: the starts of the analog file are not those of the run')
        libs = [str(v) for v in a_all.library.values]
        analog = a_all.analog_index.values
        mean, odds = 0.0, 0.0
        for lib in S.LIBRARY_RUNS:
            a = analog[:, libs.index(lib), :k]
            pk = winter.winter_value(info[lib]['season'][a[:, :, None] + t['leads'][None, None, :]], t['wl'])        # (start, member, winter)
            mean = mean + pk.mean(axis=1)
            odds = odds + _shares(pk, HALF)
        out[run] = (mean / len(S.LIBRARY_RUNS), odds / len(S.LIBRARY_RUNS))
    return out


def ai_forecasts(truths, first_year=1001):
    """Toride's AI-optimized members of the validation starts (AI_VALIDATION_FILE).  His layout: sample = (run, year),
    the year counted from `first_year` within his anomaly file of the run, which starts with the first year of the
    library file here; lead = months from October to the first month of a 3-month season (NDJ of the winters: leads
    1, 13, 25); members: 8 analogs from each of his 34 runs, `model` = the member's run.  His October values must
    line up with the truth's (correlation largest with no shift of years)."""
    with netCDF4.Dataset(S.AI_VALIDATION_FILE) as nc:
        run = np.array([str(v) for v in nc['run'][:]])
        year = np.array(nc['year'][:], dtype=int)
        lead = [int(v) for v in nc['lead'][:]]
        season = [str(v) for v in nc['season'][:]]
        method = [str(v) for v in nc['method'][:]]
        model = np.array([str(v) for v in nc['model'][:]])
        init = np.ma.filled(nc['nino34_init'][:].astype(np.float64), np.nan)
        centers = winter.winter_leads()[:NW, winter.SEASONS.index(S.WINTER_SEASON)]
        il = [lead.index(int(c) - 1) for c in centers]
        if any(season[i] != S.WINTER_SEASON for i in il):
            raise ValueError(f'his leads {[lead[i] for i in il]} are not {S.WINTER_SEASON}')
        x = np.ma.filled(nc['nino34'][method.index('AI-optimized'), :, il, :].astype(np.float64), np.nan)     # (sample, winter, member)
    left_out = S.run_name(*S.TORIDE_LEFT_OUT[:2])
    unknown = sorted(set(model) - set(S.LIBRARY_RUNS) - {left_out})
    if unknown:
        raise ValueError(f'members from runs not in his library: {unknown}')
    out_member = model == left_out
    out = {}
    for r, t in truths.items():
        i = np.flatnonzero(run == r)
        pos = 12 * (year[i] - first_year) + S.START_MONTH - 1
        row = {int(p): k for k, p in enumerate(pos)}
        take = np.array([row.get(int(p), -1) for p in t['start']])
        if len(row) != i.size or (take < 0).any():
            raise ValueError(f'{r}: his starts do not cover the starts here')
        mon = winter.run_nino34(r)['monthly']
        shifted = []
        for d in (-1, 0, 1):
            q = pos + 12 * d
            ok = (q >= 0) & (q < mon.size) & np.isfinite(init[i])
            shifted.append(np.corrcoef(init[i][ok], mon[q[ok]])[0, 1])
        if int(np.argmax(shifted)) != 1:
            raise ValueError(f'{r}: his starts do not line up with the starts here')
        a = np.moveaxis(x[i[take]], 1, 2)                                    # (start, member, winter)
        a[:, out_member] = np.nan
        fin = np.isfinite(a)
        n = fin.sum(axis=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            mean = np.where(n > 0, np.where(fin, a, 0.0).sum(axis=1) / n, np.nan)
            odds = np.where((n > 0)[..., None], np.stack([(fin & (a < HALF[0])).sum(axis=1), (fin & (a >= HALF[0]) & (a <= HALF[1])).sum(axis=1),
                                                          (fin & (a > HALF[1])).sum(axis=1)], axis=-1) / n[..., None], np.nan)
        out[r] = (mean, odds)
    return out, int(out_member.sum()), out_member.size


def _library_mean(path_of, truths, mean_var, odds_var, start_check):
    """The mean over the library runs of their forecast means and odds, from files of (start, library, winter)."""
    out = {}
    for run, t in truths.items():
        d = xr.open_dataset(path_of(run))
        start_check(d, t)
        names = [str(v) for v in d.library.values]
        fm, fp = d[mean_var].values.astype(np.float64)[:, :, :NW], d[odds_var].values.astype(np.float64)[:, :, :NW]
        use = [names.index(m) for m in S.LIBRARY_RUNS if np.isfinite(fm[:, names.index(m)]).any()]
        if len(use) != len(S.LIBRARY_RUNS):
            raise ValueError(f'{run}: {len(S.LIBRARY_RUNS) - len(use)} library runs without a forecast')
        out[run] = (fm[:, use].mean(axis=1), fp[:, use].mean(axis=1))
    return out


def cslim_forecasts(truths):
    def check(d, t):
        if not np.array_equal(d.start_index.values, t['start']):
            raise ValueError(f'{d.attrs["truth"]}: the starts of the CSLIM file are not those of the run')
    return _library_mean(lambda run: S.CSLIM_CROSS_DIR / f'{run}.nc', truths, 'peak_mean', 'peak_prob', check)


def xro_forecasts(truths, path=S.XRO_CROSS):
    """The XRO forecasts of every start (xro_forecasts.cross_model, file `path`): per truth the mean over the library
    XROs of their forecast means and odds."""
    with netCDF4.Dataset(S.XRO_STATES) as nc:
        names = [str(v) for v in nc['run_name'][:]]
        run_of = np.array(nc['run'][:])
    with netCDF4.Dataset(path) as nc:
        if [str(v) for v in nc['library_name'][:]] != S.LIBRARY_RUNS:
            raise ValueError(f'{path.name}: not the library runs in their order')
        if not np.array_equal(np.array(nc['start'][:]), np.arange(run_of.size)):
            raise ValueError(f'{path.name}: not every start of {S.XRO_STATES.name} in its order')
        M, O = np.array(nc['mean'][:], dtype=np.float64), np.array(nc['odds_half'][:], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mean_all, odds_all = np.nanmean(M, axis=0), np.nanmean(O, axis=0)
    out = {}
    for k, run in enumerate(names):
        sel = np.flatnonzero(run_of == k)
        if sel.size != truths[run]['start'].size:
            raise ValueError(f'{run}: {sel.size} starts in {S.XRO_STATES.name}, {truths[run]["start"].size} in the run')
        out[run] = (mean_all[sel, :NW], odds_all[sel, :NW])
    return out


def mmm_forecasts(rows, truths):
    """The MMM row: rows [{run: (mean, odds)}] of the methods -> {run: (mean (start, NW), odds (start, NW, 3))}, the
    mean over the methods with the same weight for each; NaN where any method has no forecast of the start."""
    out = {}
    for run in truths:
        mean = np.stack([fc[run][0][:, :NW] for fc in rows])                 # (method, start, NW)
        odds = np.stack([fc[run][1][:, :NW] for fc in rows])                 # (method, start, NW, 3)
        out[run] = (mean.mean(axis=0), odds.mean(axis=0))
    return out


def _rng(label):
    return np.random.default_rng([S.CSLIM_SEED, zlib.crc32(label.encode())])


def scores(xro_path=S.XRO_CROSS, out_path=S.CROSS_SCORES):
    """out_path: {group, winters, stat, libraries, left_out, forecasts: {label: {starts, msess, rpss_half}},
    every_start: the same block over every October start}; returns the lines for the log."""
    truths = {run: truth(run) for run in S.VALIDATION_RUNS}
    ai, n_out, n_member = ai_forecasts(truths)
    rows = {'MA': (ma_forecasts(truths), _rng(S.CROSS_MODEL_ROWS['MA'])),
            'AI-MA': (ai, _rng(S.CROSS_MODEL_ROWS['AI-MA'])),
            'CSLIM': (cslim_forecasts(truths), _rng(S.CROSS_MODEL_ROWS['CSLIM'])),
            'XRO': (xro_forecasts(truths, xro_path), np.random.default_rng(S.CSLIM_SEED))}
    rows['MMM'] = (mmm_forecasts([fc for fc, _ in rows.values()], truths), _rng(S.CROSS_MODEL_ROWS['MMM']))
    stat = lambda v: [[float(x) for x in v[w]] for w in W]      # noqa: E731
    doc = dict(group=f'starts of {S.STRONG_SD:g} sd or more', winters=[w + 1 for w in W], stat=['value', 'p05', 'p95'],
               libraries=S.LIBRARY_RUNS, left_out=[S.run_name(*S.TORIDE_LEFT_OUT[:2])],
               note=f'AI-MA: his members without the {n_out} of {n_member} from the run left out; his networks as they are', forecasts={})
    lines = [f'cross-model scores, {doc["group"]} of {len(truths)} validation runs, {len(S.LIBRARY_RUNS)} library runs; winter 2 / winter 3, value [5 %, 95 %]']
    cell = lambda v: ' / '.join(f'{v[w, 0]:5.2f} [{v[w, 1]:5.2f}, {v[w, 2]:5.2f}]' for w in W)       # noqa: E731
    for key, (fc, rng) in rows.items():
        m, r, _, n = score(fc, truths, rng)
        doc['forecasts'][S.CROSS_MODEL_ROWS[key]] = dict(starts=int(n), msess=stat(m), rpss_half=stat(r))
        lines.append(f'  {key:6s} {n:4d} starts   MSESS {cell(m)}   RPSS {cell(r)}')
    doc['every_start'] = {}
    lines.append('the same over every October start of the validation runs:')
    for key, (fc, _) in rows.items():
        m, r, _, n = score(fc, truths, _rng(S.CROSS_MODEL_ROWS[key] + ', every start'), strong=False)
        doc['every_start'][S.CROSS_MODEL_ROWS[key]] = dict(starts=int(n), msess=stat(m), rpss_half=stat(r))
        lines.append(f'  {key:6s} {n:4d} starts   MSESS {cell(m)}   RPSS {cell(r)}')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=1))
    return '\n'.join(lines + [f'wrote {out_path}'])
