"""The ten indices of the XRO state (settings.XRO_NAMES; boxes settings.XRO_REGIONS): observed, and monthly for the
control runs of the cross-model test.

    observed()          the supplied observed index file (T. Xu, 1979-2026, anomalies from 1991-2020) with its
                        SASD corrected: the file's eastern SASD box ends at 360E, the published one at 20E (380E).
                        SASD = supplied SASD + ERSSTv5 box (320-360E) - ERSSTv5 box (320-380E), both box means as
                        anomalies from the 1991-2020 mean of each calendar month; the other nine indices are copied.
    run_series(run)     a control run of Toride's set, every month of the years Toride's library holds (library.py):
                        the nine sea surface temperature indices from the run's 2x2 tos anomalies, the thermocline
                        index from its 20 C isotherm depth (inputs/start_files.csv, field d20), all as anomalies from
                        the run's own mean of each calendar month over those years.  Its Nino3.4 must be the
                        library file's to 1e-4 K.
    validation_states() every October start of the 8 validation runs: the state, the size of the start and the
                        winter values of winters 2 and 3 that followed

A box mean counts each cell of the regular grid with its area inside the box (a box edge may cut cells); missing
cells are left out.
"""
import re

import netCDF4
import numpy as np
import xarray as xr

from . import cross_model, inputs, library, obs, winter
from . import settings as S

NAMES = S.XRO_NAMES
SCORED = (1, 2)                     # winters 2 and 3 (index 0: the winter that begins with the start)


def _overlap(edges, lo, hi):
    """Length of each cell [edges[i], edges[i+1]] inside [lo, hi]."""
    return np.clip(np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo), 0.0, None)


def _edges(centers):
    c = np.asarray(centers, dtype=np.float64)
    mid = 0.5 * (c[1:] + c[:-1])
    return np.concatenate([[c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]])


def box_weights(lat, lon, region):
    """(lat, lon) weights of a regular grid (lat ascending, lon 0-360) for the area mean over a box."""
    (s, n), (w, e) = region
    if lat[0] > lat[-1]:
        raise ValueError('latitudes must ascend')
    le = np.clip(_edges(lat), -90, 90)
    wlat = _overlap(np.sin(np.deg2rad(le)), np.sin(np.deg2rad(s)), np.sin(np.deg2rad(n)))
    oe = _edges(lon)
    wlon = _overlap(oe, w, e) + _overlap(oe + 360.0, w, e) + _overlap(oe - 360.0, w, e)
    return wlat[:, None] * wlon[None, :]


def box_mean(field, weights):
    """Area mean of (..., lat, lon) with box_weights; missing cells are left out."""
    la, lo = np.where(weights.sum(axis=1) > 0)[0], np.where(weights.sum(axis=0) > 0)[0]
    x = np.asarray(field)[..., la[:, None], lo[None, :]].astype(np.float64)
    w = np.broadcast_to(weights[la[:, None], lo[None, :]], x.shape)
    ok = np.isfinite(x)
    den = np.where(ok, w, 0.0).sum(axis=(-2, -1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(ok, x * w, 0.0).sum(axis=(-2, -1)) / den


def sst_indices(tos, lat, lon):
    """{name: (time,)}: the nine sea surface temperature indices of the state from (time, lat, lon)."""
    box = {k: box_mean(tos, box_weights(lat, lon, r)) for k, r in S.XRO_REGIONS.items() if k != 'WWV'}
    out = {k: box[k] for k in NAMES if k in box}
    for k, (a, b) in S.XRO_DIPOLES.items():
        out[k] = box[a] - box[b]
    return {k: out[k] for k in NAMES if k != 'WWV'}


def _from_clim(x, year, month, clim=S.XRO_CLIM):
    out = np.array(x, dtype=np.float64)
    for m in range(1, 13):
        out[month == m] -= out[(month == m) & (year >= clim[0]) & (year <= clim[1])].mean()
    return out


def _by_month(x):
    """(month, ...) from a January: the mean of each calendar month taken out."""
    s = x.reshape(-1, 12, *x.shape[1:])
    return (s - s.mean(axis=0, keepdims=True)).reshape(x.shape)


# --------------------------------------------------------------------------------------------------
# Observed
# --------------------------------------------------------------------------------------------------
def observed():
    """S.XRO_OBS_INDICES: the supplied index file with the SASD corrected."""
    sup = xr.open_dataset(S.XRO_INDICES_FILE).load()
    hy, hm = sup.time.dt.year.values, sup.time.dt.month.values
    sst, lat, lon, year, month, source = obs.read_ersst()
    pos = np.searchsorted(year * 12 + month, hy * 12 + hm)
    if pos.max() >= year.size or not np.array_equal((year * 12 + month)[pos], hy * 12 + hm):
        raise ValueError('ERSSTv5 does not hold every month of the supplied index file')
    sst = sst[pos]

    def box(region):
        return _from_clim(box_mean(sst, box_weights(lat, lon, region)), hy, hm)

    west, e360, e380 = box(S.XRO_REGIONS['SASD_W']), box(S.XRO_SASD_E_SUPPLIED), box(S.XRO_REGIONS['SASD_E'])
    supplied = sup.SASD.values
    out = sup.copy(deep=True)
    out['SASD'] = ('time', supplied + (e360 - e380))
    out['SASD_as_supplied'] = ('time', supplied)
    out['SASD_ersst'] = ('time', west - e380)
    out.SASD.attrs = dict(long_name='SASD with the eastern box 40W-20E: SASD_as_supplied + ERSSTv5 (30-20S, 320-360E) - ERSSTv5 (30-20S, 320-380E)', units='K')
    out.SASD_as_supplied.attrs = dict(long_name=f'SASD of {S.XRO_INDICES_FILE.name}: the eastern box ends at 360E', units='K')
    out.SASD_ersst.attrs = dict(long_name='(45-35S, 300-360E) minus (30-20S, 320-380E) from ERSSTv5 alone; for comparison, not used', units='K')
    out.attrs = dict(title=f'Observed XRO indices: {S.XRO_INDICES_FILE.name} with the eastern SASD box corrected to 40W-20E',
                     anomalies=f'from the {S.XRO_CLIM[0]}-{S.XRO_CLIM[1]} mean of each calendar month; not detrended',
                     ersst=source, history='enso2026/xro_indices.py')
    S.XRO_DIR.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(S.XRO_OBS_INDICES)
    tr = (hy >= S.XRO_TRAIN_YEARS[0]) & (hy <= S.XRO_TRAIN_YEARS[1])
    d = out.SASD.values - supplied
    return (f'observed indices {hy[0]}-{hm[0]:02d} to {hy[-1]}-{hm[-1]:02d}: SASD corrected, change rms {np.sqrt(np.mean(d[tr] ** 2)):.3f} K over the '
            f'training years (sd of the index {out.SASD.values[tr].std():.3f} K); wrote {S.XRO_OBS_INDICES}')


def observed_monthly():
    """year, month, (time, 10): the indices made here from 1854 (ERSSTv5 box means; the thermocline index from ORAS5,
    NaN before it begins), not as anomalies.  For hindcasts of starts before the supplied file begins."""
    sst, lat, lon, year, month, _ = obs.read_ersst()
    idx = sst_indices(sst, lat, lon)
    d = xr.open_dataset(S.ORAS5_THERMOCLINE)
    wwv = np.full(year.size, np.nan)
    wwv[np.searchsorted(year * 12 + month, d.year.values * 12 + d.month.values)] = d.d20.values
    idx['WWV'] = wwv
    return year, month, np.stack([idx[k] for k in NAMES], axis=1)


# --------------------------------------------------------------------------------------------------
# Control runs
# --------------------------------------------------------------------------------------------------
def _group(run):
    return 'toride_validation' if run in S.VALIDATION_RUNS else 'toride_library'


def kept_years(run):
    """(first, last) model year of the years Toride's library holds, and the first model year of the 2x2 files."""
    with netCDF4.Dataset(inputs.start_file(_group(run), run, 'tos')) as nc:
        y0 = int(re.search(r'model years (\d+)-(\d+)', nc.title).group(1))
        years_here = nc.dimensions['time'].size // 12
    a, b = library.window(run, years_here)
    return y0 + a, y0 + b - 1, y0


def _tos(run, lo, hi, y0):
    ny, a = hi - lo + 1, lo - y0
    with netCDF4.Dataset(inputs.start_file(_group(run), run, 'tos')) as nc:
        v = nc['tos_anom']
        v.set_auto_mask(False)
        x = np.asarray(v[12 * a:12 * (a + ny)], dtype=np.float32)
        fill = getattr(v, '_FillValue', None)
    x[~np.isfinite(x) | (np.abs(x) > 1e3)] = np.nan
    if fill is not None:
        x[x == fill] = np.nan
    if x.shape[0] != 12 * ny:
        raise ValueError(f'{run}: tos has {x.shape[0]} months, {12 * ny} wanted')
    return x


def _d20(run, lo, hi):
    ny = hi - lo + 1
    with netCDF4.Dataset(inputs.start_file(_group(run), run, 'd20')) as nc:
        dy, dm, d = np.array(nc['year'][:]), np.array(nc['month'][:]), np.array(nc['d20'][:], dtype=np.float64)
    if not (np.array_equal(dy, np.repeat(np.arange(lo, hi + 1), 12)) and np.array_equal(dm, np.tile(np.arange(1, 13), ny))):
        raise ValueError(f'{run}: the months of the isotherm depth file are not the kept years')
    return d


def run_series(run):
    """S.XRO_SERIES_DIR/<run>.nc; returns a line for the log."""
    lo, hi, y0 = kept_years(run)
    ny = hi - lo + 1
    idx = sst_indices(_tos(run, lo, hi, y0), S.LAT, S.LON)
    d20 = _d20(run, lo, hi)
    idx['WWV'] = d20
    series = _by_month(np.stack([idx[n] for n in NAMES], axis=1))
    n34 = winter.run_nino34(run)['monthly']
    dn = float(np.abs(series[:, 0] - n34).max()) if n34.size == 12 * ny else np.inf
    if dn > 1e-4:
        raise ValueError(f'{run}: Nino3.4 made here differs from the library file by up to {dn:.2e} K')
    if not np.isfinite(series).all():
        raise ValueError(f'{run}: the indices are not all finite')
    S.XRO_SERIES_DIR.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(S.XRO_SERIES_DIR / f'{run}.nc', 'w') as nc:
        nc.title = f'{run} piControl: the ten indices of the XRO state, monthly, model years {lo}-{hi}'
        nc.anomalies = 'from the mean of each calendar month over these years'
        nc.history = 'enso2026/xro_indices.py'
        nc.createDimension('time', 12 * ny)
        nc.createDimension('index', len(NAMES))
        v = nc.createVariable('index_name', str, ('index',))
        v[:] = np.array(NAMES, dtype=object)
        nc.createVariable('year', 'i4', ('time',))[:] = np.repeat(np.arange(lo, hi + 1), 12)
        nc.createVariable('month', 'i4', ('time',))[:] = np.tile(np.arange(1, 13), ny)
        v = nc.createVariable('state', 'f8', ('time', 'index'))
        v[:] = series
        v.units = 'K (WWV: m)'
        v = nc.createVariable('d20', 'f8', ('time',))
        v[:] = d20
        v.long_name, v.units = 'depth of the 20 C isotherm, box mean, before the climatology is removed', 'm'
    octo = series[S.START_MONTH - 1::12]
    return (f'{run:28s} model years {lo:4d}-{hi:4d}; Nino3.4 against the library file {dn:.1e} K; mean isotherm depth {d20.mean():6.1f} m; '
            f'r(WWV, Nino3.4) in October {np.corrcoef(octo[:, 1], octo[:, 0])[0, 1]:5.2f}')


def load_series(run):
    with netCDF4.Dataset(S.XRO_SERIES_DIR / f'{run}.nc') as nc:
        return np.array(nc['state'][:])


def validation_states():
    """S.XRO_STATES: every October start of the validation runs (run, year, size, large, state, nino34_ndj)."""
    rows = []
    for run in S.VALIDATION_RUNS:
        t = cross_model.truth(run)
        lo, _, _ = kept_years(run)
        if not np.all(t['start'] % 12 == S.START_MONTH - 1):
            raise ValueError(f'{run}: a start is not in the start month')
        rows.append(dict(run=run, year=lo + t['start'] // 12, z=t['z'], state=load_series(run)[t['start']], o=t['o'][:, list(SCORED)]))
    n = sum(r['year'].size for r in rows)
    with netCDF4.Dataset(S.XRO_STATES, 'w') as nc:
        nc.title = 'The XRO state at every October start of the validation control runs, and the winter values that followed'
        nc.anomalies = "each run's own mean of each calendar month over the model years kept"
        nc.history = 'enso2026/xro_indices.py'
        nc.createDimension('start', n)
        nc.createDimension('index', len(NAMES))
        nc.createDimension('run', len(rows))
        nc.createDimension('winter', len(SCORED))
        v = nc.createVariable('run_name', str, ('run',))
        v[:] = np.array([r['run'] for r in rows], dtype=object)
        v = nc.createVariable('index_name', str, ('index',))
        v[:] = np.array(NAMES, dtype=object)
        for name, kind, dims, val, attrs in (
                ('run', 'i4', ('start',), np.concatenate([[k] * r['year'].size for k, r in enumerate(rows)]), dict(long_name='position of the run in run_name')),
                ('year', 'i4', ('start',), np.concatenate([r['year'] for r in rows]), dict(long_name='model year of the start')),
                ('size', 'f8', ('start',), np.concatenate([r['z'] for r in rows]), dict(long_name="October Nino3.4 of the start over the standard deviation of the run's October Nino3.4")),
                ('large', 'i1', ('start',), np.concatenate([r['z'] >= S.STRONG_SD for r in rows]).astype(np.int8), dict(long_name=f'1: a start of {S.STRONG_SD:g} standard deviations or more')),
                ('state', 'f8', ('start', 'index'), np.concatenate([r['state'] for r in rows]), dict(long_name='XRO state of the start month', units='K (WWV: m)')),
                ('winter', 'i4', ('winter',), np.array([w + 1 for w in SCORED]), dict(long_name='winter after the start (1 = the winter that begins with the start)')),
                ('nino34_ndj', 'f8', ('start', 'winter'), np.concatenate([r['o'] for r in rows]), dict(long_name='what followed: the winter value', units='K'))):
            var = nc.createVariable(name, kind, dims)
            var[:] = val
            var.setncatts(attrs)
    big = sum(int((r['z'] >= S.STRONG_SD).sum()) for r in rows)
    return f'{n} October starts of {len(rows)} validation runs, {big} of {S.STRONG_SD:g} sd or more; wrote {S.XRO_STATES}'
