"""The observation-trained CSLIM: the procedure of Vimont et al. (2026) on this study's 2x2 observations.

    observed_fields(baseline)   SST and sea-level anomalies on the CSLIM domain, 'sliding' or 'fixed' baseline
    build(baseline)             EOFs, state vector, operators, Nino3.4 loading
    forecasts(...)              deterministic Nino3.4 forecasts and their noise members, from the starts given
    crossval()                  cross-validated forecasts of the October starts of the training years

Two forecast files are written (step s07):
    the 2026 forecast           build('fixed'): the CSLIM of the paper, trained on the anomalies from its 1958-2022
                                monthly means; its Nino3.4 forecast moved to 1991-2020 by the difference of the two
                                climatologies of the index, the paper's own rule for its real-time forecasts;
                                100,000 members (CSLIM_BLOCKS_2026 blocks of 1,000), because its odds are quoted:
                                with 1,000 the share of a category has a sampling error of about 1.5 points
    every October start         build('sliding'): the anomalies the MA forecasts start from (the 30 years before
                                each year); Figure 2 (d) reads it for starts after the training years only (the
                                hindcasts of the strong starts are those of crossval())
No model information enters an observation-trained CSLIM.
"""
import numpy as np
import xarray as xr

from . import cslim, grid, obs, winter
from . import settings as S

FIRST_YEAR = S.CSLIM_TRAIN_YEARS[0]
LON_SEL = np.where((S.LON > S.CSLIM_LON[0]) & (S.LON < S.CSLIM_LON[1]))[0]
LAT_SEL = {f: np.where((S.LAT > lo) & (S.LAT < hi))[0] for f, (lo, hi) in S.CSLIM_LAT.items()}
LAT = {f: S.LAT[LAT_SEL[f]] for f in S.FIELDS}
NINO34_WEIGHTS = cslim.box_weights(LAT['tos'], S.LON[LON_SEL], S.NINO34_LAT, S.NINO34_LON)


def _domain(a, f):
    return a[:, LAT_SEL[f][0]:LAT_SEL[f][-1] + 1, LON_SEL[0]:LON_SEL[-1] + 1]


def observed_fields(baseline):
    """SST and sea-level anomalies on the CSLIM domain (2x2 grid), from January 1958 to the last month both products
    have: dict(tos, zos (time, lat, lon), year, month).

    baseline 'sliding'   the anomalies of obs.build: from the 30 years before each year (the record's first 30 years
                         where fewer exist), the start states of the MA forecasts
             'fixed'     from the 1958-2022 monthly means, as in the paper"""
    import netCDF4
    raw = {}
    for f, p in S.OBS_SET.items():
        if baseline == 'sliding':
            with netCDF4.Dataset(S.OBS_DIR / f'{p}.nc') as nc:
                a = np.ma.filled(nc[f'{f}_anom'][:].astype(np.float32), np.nan)
                y, m = np.array(nc['year'][:]), np.array(nc['month'][:])
        else:
            a, lat, lon, y, m, _ = obs.READERS[p]()
            keep = y >= FIRST_YEAR
            a, y, m = a[keep], y[keep], m[keep]
            if not (lat.size == S.LAT.size and np.allclose(lat, S.LAT)):
                a = grid.regrid_to_2x2(a, lat, lon)
        a = _domain(a, f).astype(np.float64)
        a[np.abs(a) > 1e30] = np.nan
        raw[f] = (a[y >= FIRST_YEAR], y[y >= FIRST_YEAR], m[y >= FIRST_YEAR])
    n = min(v[0].shape[0] for v in raw.values())
    year, month = raw['tos'][1][:n], raw['tos'][2][:n]
    if (year[0], month[0]) != (FIRST_YEAR, 1) or not all(np.array_equal(v[1][:n] * 12 + v[2][:n], year * 12 + month)
                                                           for v in raw.values()):
        raise ValueError('the products do not share their months from January 1958')
    out = dict(year=year, month=month)
    train = year <= S.CSLIM_TRAIN_YEARS[1]
    for f, (a, _, _) in raw.items():
        a = a[:n]
        if baseline == 'fixed':
            a = a - np.stack([a[train & (month == m)].mean(axis=0) for m in range(1, 13)])[month - 1]
        out[f] = a
    return out


def nino34(tos):
    """Nino3.4 (time,) of SST anomalies on the CSLIM domain.  Every cell of the box must have a value."""
    inside = NINO34_WEIGHTS > 0
    if not np.isfinite(tos[:, inside]).all():
        raise ValueError('a Nino3.4 cell is missing: the box mean would be biased')
    return np.nansum(tos * NINO34_WEIGHTS, axis=(1, 2)) / NINO34_WEIGHTS.sum()


def build(baseline):
    """An observation-trained CSLIM: EOFs and CSLIM from 1958-2022, state vector of 11 SST and 5 sea-level PCs, each
    field weighted by sqrt(cos lat) and scaled by the square root of its total variance; the published script's
    sample of years.  Returns dict(basis, x (time, n): the state of every month to the latest, year, month, ops,
    hx (n,): Nino3.4 = hx . x, nino34 (time,): from the SST anomalies themselves, resid_var (12,), baseline)."""
    f = observed_fields(baseline)
    year, month = f['year'], f['month']
    train = year <= S.CSLIM_TRAIN_YEARS[1]
    fields = {k: f[k] for k in S.FIELDS}
    basis = cslim.fit_basis(fields, LAT, S.CSLIM_N_PC, train)
    x = cslim.state_of(basis, fields)
    ops = cslim.build_cslim(x[train], matlab_exact=True)
    hx = cslim.index_loading(basis, 'tos', NINO34_WEIGHTS)
    n34 = nino34(f['tos'])
    resid = n34 - x @ hx
    return dict(basis=basis, x=x, year=year, month=month, ops=ops, hx=hx, nino34=n34,
                resid_var=np.array([resid[train & (month == m)].var() for m in range(1, 13)]), baseline=baseline)


def reference_offset(m, reference):
    """(12,) by calendar month: what to add to a Nino3.4 anomaly of the fixed-baseline CSLIM m to make it an anomaly
    from the monthly means of the years reference = (first, last): the training climatology of the index minus the
    reference one (Vimont et al. 2026, section 2).  For a linear model a change of climatology after the forecast
    moves the zero line only."""
    if m['baseline'] != 'fixed':
        raise ValueError('a reference climatology needs the fixed baseline')
    ref = (m['year'] >= reference[0]) & (m['year'] <= reference[1])
    n = reference[1] - reference[0] + 1
    if any((ref & (m['month'] == k)).sum() != n for k in range(1, 13)):
        raise ValueError(f'the record does not hold every month of {reference[0]}-{reference[1]}')
    return -np.array([m['nino34'][ref & (m['month'] == k)].mean() for k in range(1, 13)])


def _noise_block(args):
    b, q, hx, month, n_lead, seed = args
    return cslim.noise_ensemble(b, q, month, n_lead, S.CSLIM_N_MEMBER, np.random.default_rng(seed)) @ hx


def noise_members(ops, hx, month, n_lead, seed=S.CSLIM_SEED, blocks=1):
    """The random part of a monthly Nino3.4 forecast from calendar month `month`, (member, n_lead + 1): the noise
    ensemble of eqs. 6-7 and nothing else (the part of Nino3.4 that the PCs leave out is not added).  It does not
    depend on the start state: the same members serve every start of that month.
    blocks: the members come in blocks of CSLIM_N_MEMBER, each from its own stream of random numbers: the first
    from `seed`, block k from (seed, k).  The blocks do not depend on their number or on the workers that make them
    (NCPUS of the environment)."""
    jobs = [(ops['B'], ops['Q'], hx, month, n_lead, seed if k == 0 else [seed, k]) for k in range(blocks)]
    if blocks == 1:
        return _noise_block(jobs[0])
    import os
    from multiprocessing import Pool
    with Pool(min(int(os.environ.get('NCPUS', 1)), blocks)) as pool:
        return np.vstack(pool.map(_noise_block, jobs))


def winter_cut(nino34, i0, n_min=20):
    """Lower and upper quartile of the observed winter values of the winters that were over at month i0 of the
    monthly series nino34 (which starts in a January), and their number; NaN if fewer than n_min winters."""
    season = grid.seasonal_mean(nino34)
    nov = np.arange(10, i0 - 2, 12)                      # November centers whose DJF mean ends by month i0
    trio = np.stack([season[nov], season[nov + 1], season[nov + 2]], axis=1)
    values = winter.of_trio(trio[np.isfinite(trio).all(axis=1)])
    return np.quantile(values, [0.25, 0.75]) if values.size >= n_min else np.full(2, np.nan), values.size


def forecasts(baseline, years, reference=None, blocks=1):
    """Forecasts of the October start of every year in `years` with the observation-trained CSLIM of `baseline`.
    reference = (first, last), fixed baseline only: every Nino3.4 value is an anomaly from the monthly means of
    those years (reference_offset).  blocks: blocks of CSLIM_N_MEMBER noise members (noise_members)."""
    month = S.START_MONTH
    m = build(baseline)
    n_back, n_lead = S.MONTHS_BACK, S.MONTHS_AHEAD
    random = noise_members(m['ops'], m['hx'], month, n_lead, blocks=blocks)
    offset = np.zeros(12) if reference is None else reference_offset(m, reference)      # by calendar month
    ahead = offset[(month - 1 + np.arange(n_lead + 1)) % 12]                             # by lead
    n34 = m['nino34'] + offset[m['month'] - 1]
    anomalies_from = (f'{reference[0]}-{reference[1]}' if reference is not None else 'the 30 years before each year'
                      if baseline == 'sliding' else f'{S.CSLIM_TRAIN_YEARS[0]}-{S.CSLIM_TRAIN_YEARS[1]}')
    events = [y for y in years if ((m['year'] == y) & (m['month'] == month)).any()]
    ne, nm = len(events), random.shape[0]
    mean_m = np.empty((ne, n_lead + 1))
    mean_s = np.empty((ne, n_lead + 1))
    mem_m = np.empty((ne, nm, n_lead + 1), dtype=np.float32)
    mem_s = np.empty((ne, nm, n_lead + 1), dtype=np.float32)
    cut = np.empty((ne, 2))
    n_winter = np.zeros(ne, dtype=np.int32)
    start_pcs = np.empty(ne)
    for k, y in enumerate(events):
        i0 = int(np.where((m['year'] == y) & (m['month'] == month))[0][0])
        mean = cslim.forecast_mean(m['ops']['G'], m['x'][i0], month, n_lead) @ m['hx'] + ahead
        start_pcs[k] = mean[0]
        mean[0] = n34[i0]                                 # the start month is observed
        members = mean[None, :] + random
        # 3-month means: the month before the start is observed too
        before = np.full((nm + 1, 1), n34[i0 - 1])
        both = grid.seasonal_mean(np.hstack([before, np.vstack([mean[None, :], members])]))[:, 1:]
        mean_m[k], mean_s[k], mem_m[k], mem_s[k] = mean, both[0], members, both[1:]
        cut[k], n_winter[k] = winter_cut(n34, i0)
    t0 = [int(np.where((m['year'] == y) & (m['month'] == month))[0][0]) for y in events]
    resid = m['nino34'] - m['x'] @ m['hx']
    train = m['year'] <= S.CSLIM_TRAIN_YEARS[1]
    ac1 = float(np.corrcoef(resid[train][:-1], resid[train][1:])[0, 1])
    ds = xr.Dataset(
        data_vars=dict(
            nino34_member=(('event', 'member', 'lead_fc'), mem_s, {'units': 'K', 'long_name':
                           'forecast Nino3.4, centered 3-month mean (months up to the start are observed)'}),
            nino34_member_monthly=(('event', 'member', 'lead_fc'), mem_m, {'units': 'K', 'long_name':
                                   'forecast monthly Nino3.4: deterministic forecast + noise ensemble (eqs. 6-7)'}),
            nino34_mean=(('event', 'lead_fc'), mean_s, {'units': 'K', 'long_name': 'deterministic forecast, centered 3-month mean'}),
            nino34_mean_monthly=(('event', 'lead_fc'), mean_m, {'units': 'K', 'long_name': 'deterministic forecast (eq. 5), monthly; lead 0 observed'}),
            nino34_obs=(('event', 'lead'), grid.trajectories(grid.seasonal_mean(n34), t0, n_back, n_lead), {'units': 'K'}),
            nino34_obs_monthly=(('event', 'lead'), grid.trajectories(n34, t0, n_back, n_lead), {'units': 'K'}),
            winter_cut=(('event', 'bound'), cut, {'units': 'K', 'long_name':
                        'quartiles of the observed NDJ means of the winters over at the start'}),
            n_winter=(('event',), n_winter),
            start_from_pcs=(('event',), start_pcs, {'units': 'K', 'long_name': 'Nino3.4 of the start month as the state vector holds it'}),
            resid_sd=(('calmonth',), np.sqrt(m['resid_var']), {'units': 'K', 'long_name':
                      'standard deviation of the part of Nino3.4 that the PCs leave out, by calendar month (not in the members)'}),
            reference_offset=(('calmonth',), offset, {'units': 'K', 'long_name':
                              'added to the Nino3.4 anomalies of the training climatology: its monthly means minus those of the '
                              'reference years (zero without a reference)'}),
        ),
        coords=dict(event=events, member=np.arange(nm), lead_fc=np.arange(n_lead + 1), lead=np.arange(-n_back, n_lead + 1),
                    bound=['q25', 'q75'], calmonth=np.arange(1, 13)),
        attrs=dict(init_month=month, baseline=baseline, anomalies_from=anomalies_from,
                   train_years=f'{S.CSLIM_TRAIN_YEARS[0]}-{S.CSLIM_TRAIN_YEARS[1]}', n_pc=str(S.CSLIM_N_PC),
                   explained=str({k: round(float(v['explained'].sum()), 3) for k, v in m['basis'].items()}),
                   resid_lag1_autocorrelation=ac1, winter_season=S.WINTER_SEASON,
                   members=f'{blocks} block(s) of {S.CSLIM_N_MEMBER} noise members; block 0 from the seed {S.CSLIM_SEED}, block k from ({S.CSLIM_SEED}, k)',
                   description='Nino3.4 forecasts of the observation-trained CSLIM; event = start year, lead_fc = months from the start month'))
    print(f'observation-trained CSLIM, {baseline} baseline, anomalies from {anomalies_from}: {ne} starts, {nm} members; variance kept '
          f'{ds.attrs["explained"]}; negative eigenvalues of Q {int(m["ops"]["n_negative"].sum())}')
    return ds


# --------------------------------------------------------------------------------------------------
# Cross-validation (Vimont et al. 2026, section 4a), the version of the paper's Figure 2 (d)
# --------------------------------------------------------------------------------------------------
def crossval():
    """Cross-validated forecasts of every October start of the training years whose winters 2 and 3 are observed,
    sliding baseline: the training years are cut into CSLIM_CV_BLOCK-year blocks, and the CSLIM that forecasts the
    starts of a block has its EOFs and operators from the training years without the block and CSLIM_CV_BUFFER years
    around it (the published script's sample of years, the plain normalization).  Members: the deterministic
    forecast plus the fold's own noise (seed CSLIM_SEED + 1 + fold).  Thresholds: cslim_obs.winter_cut."""
    month = S.START_MONTH
    m = build('sliding')
    f = observed_fields('sliding')
    fields = {k: f[k] for k in S.FIELDS}
    yr, mo, n34 = m['year'], m['month'], m['nino34']
    train = yr <= S.CSLIM_TRAIN_YEARS[1]
    n_lead = S.MONTHS_AHEAD
    wl = winter.winter_leads(month)
    season = grid.seasonal_mean(n34)
    starts = np.where(train & (mo == month))[0]
    starts = starts[(starts >= 1) & (starts + wl[2].max() + 1 < n34.size)]          # winters 2 and 3 observed
    years = yr[starts]
    observed = winter.winter_value(grid.trajectories(season, starts, 0, n_lead), wl)          # (start, W)
    cut = np.stack([winter_cut(n34, i)[0] for i in starts])
    z = n34[starts] / obs.size_sd(month)
    pos = yr - FIRST_YEAR

    ns, nw = starts.size, wl.shape[0]
    det = np.full((ns, nw), np.nan)
    prob = np.full((ns, nw, 3), np.nan)
    members = np.full((ns, S.CSLIM_N_MEMBER, nw), np.nan, dtype=np.float32)
    ny = int(train.sum()) // 12
    n_fold, failed = 0, []
    for k, b0 in enumerate(range(0, ny, S.CSLIM_CV_BLOCK)):
        b1 = min(b0 + S.CSLIM_CV_BLOCK, ny)
        use = np.arange(1, ny - 1)
        use = use[(use < b0 - S.CSLIM_CV_BUFFER[0]) | (use >= b1 + S.CSLIM_CV_BUFFER[1])]
        basis = cslim.fit_basis(fields, LAT, S.CSLIM_N_PC, train & np.isin(pos, use))
        x = cslim.state_of(basis, fields)
        hx = cslim.index_loading(basis, 'tos', NINO34_WEIGHTS)
        try:
            ops = cslim.build_cslim(x[train], years=use)
        except ValueError:
            failed.append(k)
            continue
        n_fold += 1
        noise = noise_members(ops, hx, month, n_lead, seed=S.CSLIM_SEED + 1 + k)
        for s in np.where(np.isin(pos[starts], np.arange(b0, b1)))[0]:
            i0 = starts[s]
            mean = cslim.forecast_mean(ops['G'], x[i0], month, n_lead) @ hx
            mean[0] = n34[i0]                                       # the start month is observed
            before = np.full((noise.shape[0] + 1, 1), n34[i0 - 1])
            both = grid.seasonal_mean(np.hstack([before, np.vstack([mean[None, :], mean[None, :] + noise])]))[:, 1:]
            mem = winter.winter_value(both[1:], wl)
            det[s], members[s] = winter.winter_value(both[0], wl), mem
            c = cut[s]
            prob[s] = np.stack([(mem < c[0]).mean(axis=0), ((mem >= c[0]) & (mem <= c[1])).mean(axis=0), (mem > c[1]).mean(axis=0)], axis=-1)
    print(f'cross-validation: {n_fold} folds with a CSLIM' + (f', folds without a real logarithm: {failed}' if failed else '') + f'; {ns} starts {years[0]}-{years[-1]}')
    return xr.Dataset(
        data_vars=dict(winter_mean=(('start', 'winter'), det, {'units': 'K', 'long_name': 'deterministic forecast of the winter value'}),
                       winter_odds=(('start', 'winter', 'cat'), prob),
                       winter_member=(('start', 'member', 'winter'), members, {'units': 'K', 'long_name': 'winter value of each member (deterministic forecast + noise)'}),
                       winter_obs=(('start', 'winter'), observed, {'units': 'K'}), winter_cut=(('start', 'bound'), cut, {'units': 'K'}),
                       start_z=(('start',), z)),
        coords=dict(start=years.astype(int), winter=np.arange(nw), cat=['la_nina', 'neutral', 'el_nino'], bound=['q25', 'q75']),
        attrs=dict(init_month=month, block_years=S.CSLIM_CV_BLOCK, buffer_years=str(S.CSLIM_CV_BUFFER), eofs='per fold',
                   winter_season=S.WINTER_SEASON, baseline='sliding', train_years=f'{S.CSLIM_TRAIN_YEARS[0]}-{S.CSLIM_TRAIN_YEARS[1]}'))
