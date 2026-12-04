"""ORAS5 on its native ORCA025 grid (1021 x 1442, about 0.25 degrees) -> what the methods need from it:

    zos_2x2()             dynamic sea level on the 2x2 grid, January 1958 to the latest month: the sea-level field
                          of the observed start states (model analogs, CSLIM)
    nino34()              monthly Nino3.4 of the ORAS5 sea surface temperature: the index behind the zero line of
                          Toride's AI-optimized analogs
    thermocline_index()   depth of the 20 C isotherm over the equatorial Pacific, 1958-2024: the tenth XRO index
                          of the hindcasts of the observed starts (every year of their training too)

Dynamic sea level, two sources:
    1958-2024   the copy on glade (F. Castruccio): the ORAS5 sea surface height minus each month's global mean
    2025-       Copernicus CDS files (reanalysis-oras5, operational, sea surface height).  Their global mean is
                removed here, with cell areas estimated from the cell centers.  The CDS months of 2024 check this:
                the function stops unless the glade field is the CDS field minus one number per month, and unless
                that number is the global mean computed here.
Remap to 2x2: each 2x2 cell is the area-weighted mean of the ORCA025 ocean cells whose centers lie in it.  Land
takes no part, and a 2x2 cell is filled if it holds any ocean cell (as cdo remapcon, which made the model files,
does).  With about 64 source cells per target cell this is a conservative remap up to the cells that straddle a
target edge.
"""
import re

import netCDF4
import numpy as np
import scipy.sparse as sp
import xarray as xr

from . import inputs
from . import settings as S

CHUNK = 24                         # months of the glade file read at a time (0.14 GB)
_MONTH = re.compile(r'_2D_(\d{4})(\d{2})_(CONS|OPER)_v0\.1\.nc$')


def label(k):
    return f'{k // 12}-{k % 12 + 1:02d}'


def _months(files):
    """Files sorted by name and their months as year * 12 + month - 1; they must be consecutive."""
    files = sorted(files, key=lambda f: f.name)
    ym = np.array([int(_MONTH.search(f.name).group(1)) * 12 + int(_MONTH.search(f.name).group(2)) - 1 for f in files])
    if np.any(np.diff(ym) != 1):
        raise ValueError(f'{files[0].parent}: months missing or twice')
    return files, ym


def cell_area(lat, lon):
    """Approximate T-cell areas on the unit sphere from the cell-center positions (e1 x e2 by centered
    differences).  Defined for the interior points only; the first and last column of ORCA025 repeat other
    columns and the last row is the north-fold copy, so the interior is also the set of unique cells."""
    la, lo = np.deg2rad(lat), np.deg2rad(lon)

    def dist(a1, o1, a2, o2):
        h = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2
        return 2 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))

    area = np.zeros(lat.shape)
    e1 = 0.5 * dist(la[1:-1, :-2], lo[1:-1, :-2], la[1:-1, 2:], lo[1:-1, 2:])
    e2 = 0.5 * dist(la[:-2, 1:-1], lo[:-2, 1:-1], la[2:, 1:-1], lo[2:, 1:-1])
    area[1:-1, 1:-1] = e1 * e2
    if not np.all(np.isfinite(area)):
        raise ValueError('cell positions are missing somewhere on the grid')
    return area


# --------------------------------------------------------------------------------------------------
# Dynamic sea level on the 2x2 grid
# --------------------------------------------------------------------------------------------------
def _read_cds_height():
    files, ym = _months(inputs.raw_files('oras5_sossheig'))
    if (ym[0] // 12, ym[0] % 12 + 1) != S.ORAS5_SSH_FIRST:
        raise ValueError(f'the CDS sea surface height starts in {label(ym[0])}')
    data = []
    for k, f in enumerate(files):
        with netCDF4.Dataset(f) as nc:
            when = netCDF4.num2date(nc['time_counter'][0], nc['time_counter'].units)
            if when.year * 12 + when.month - 1 != ym[k]:
                raise ValueError(f'{f.name}: time axis says {when.year}-{when.month:02d}')
            data.append(np.ma.filled(nc['sossheig'][0].astype(np.float32), np.nan))
            if k == 0:
                lat = np.ma.filled(nc['nav_lat'][:].astype(np.float64), np.nan)
                lon = np.ma.filled(nc['nav_lon'][:].astype(np.float64), np.nan)
    data = np.stack(data)
    data[np.abs(data) > 100] = np.nan
    return data, lat, lon, ym


def _global_mean(data, area):
    ok = np.isfinite(data)
    return (np.where(ok, data, 0.0) * area).sum(axis=(1, 2)) / (ok * area).sum(axis=(1, 2))


def _binning(lat, lon, area, valid):
    """Sparse matrix (2x2 cells x ocean cells) of ocean-cell areas, its row sums, the ocean cells' flat
    positions, and the ocean share of each 2x2 cell's source area."""
    use = (area > 0)
    row = (np.floor((lat + 90.0) / 2.0).clip(0, S.LAT.size - 1).astype(np.int64) * S.LON.size
           + np.floor(np.mod(lon, 360.0) / 2.0).clip(0, S.LON.size - 1).astype(np.int64))
    n2 = S.LAT.size * S.LON.size
    ocean = np.flatnonzero((use & valid).ravel())
    M = sp.csr_matrix((area.ravel()[ocean], (row.ravel()[ocean], np.arange(ocean.size))), shape=(n2, ocean.size))
    den = np.asarray(M.sum(axis=1)).ravel()
    total = np.bincount(row.ravel()[use.ravel()], weights=area.ravel()[use.ravel()], minlength=n2)
    with np.errstate(invalid='ignore', divide='ignore'):
        frac = np.where(total > 0, den / total, np.nan)
    return M, den, ocean, frac


def _to_2x2(fields, M, den, ocean):
    """fields: (time, y, x) with NaN on land -> (time, lat, lon) on the 2x2 grid."""
    x = fields.reshape(fields.shape[0], -1)[:, ocean].astype(np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError('missing values inside the ocean mask')
    num = (M @ x.T).T
    with np.errstate(invalid='ignore', divide='ignore'):
        out = np.where(den[None] > 0, num / den[None], np.nan)
    return out.reshape(fields.shape[0], S.LAT.size, S.LON.size).astype(np.float32)


def zos_2x2():
    raw, lat, lon, ym = _read_cds_height()
    print(f'CDS files: {len(ym)} months {label(ym[0])} to {label(ym[-1])}, grid {raw.shape[1:]}', flush=True)
    valid = np.isfinite(raw[0])
    if np.any(np.isfinite(raw) != valid[None]):
        raise ValueError('the ocean mask changes between months')
    area = cell_area(lat, lon)
    gm = _global_mean(raw, area)

    f_nat, = inputs.raw_files('oras5_zos_cas')
    cas = xr.open_dataset(f_nat)
    cas_ym = cas.time.dt.year.values * 12 + cas.time.dt.month.values - 1
    if cas_ym[0] != 1958 * 12 or np.any(np.diff(cas_ym) != 1):
        raise ValueError('unexpected time axis in the glade file')
    if np.nanmax(np.abs(cas.lat.values - lat)) > 1e-4:
        raise ValueError('the CDS files are not on the grid of the glade file')
    both = np.intersect1d(ym, cas_ym)
    new = ym > cas_ym[-1]
    print(f'glade copy {label(cas_ym[0])} to {label(cas_ym[-1])}; overlap {both.size} months; new months {int(new.sum())}', flush=True)
    if both.size == 0 or not new.any() or ym[new][0] != cas_ym[-1] + 1:
        raise ValueError('the CDS files must overlap the glade copy and continue it without a gap')

    # ---------------- check: glade field = CDS field minus one number per month = the global mean computed here ----------------
    print('\nCheck on the overlap, native grid: sossheig minus the glade dynamic sea level')
    print('month     glade offset   spread(sd)   my global mean   mine - glade (mm)')
    worst = 0.0
    for k in both:
        i, j = int(np.where(ym == k)[0][0]), int(np.where(cas_ym == k)[0][0])
        d = raw[i] - cas.zos.isel(time=j).values
        if np.any(np.isfinite(d) != valid):
            raise ValueError(f'{label(k)}: ocean mask differs from the glade file')
        off, sd = float(np.nanmean(d, dtype=np.float64)), float(np.nanstd(d, dtype=np.float64))
        worst = max(worst, abs(gm[i] - off))
        print(f'{label(k)}   {off:9.5f}    {sd:9.2e}    {gm[i]:9.5f}       {1000 * (gm[i] - off):7.3f}')
        if sd > 1e-4:
            raise ValueError('the glade field is not sossheig minus a constant: processing not understood')
    if worst > S.ORAS5_MAX_GLOBAL_MEAN_ERROR:
        raise ValueError(f'global mean off by up to {1000 * worst:.2f} mm')

    # ---------------- remap everything to 2x2 ----------------
    M, den, ocean, frac = _binning(lat, lon, area, valid)
    n_cells = np.asarray((M > 0).sum(axis=1)).ravel()
    print(f'\n2x2 cells with ocean: {(den > 0).sum()} of {den.size}; ORCA025 ocean cells per filled 2x2 cell: '
          f'median {int(np.median(n_cells[den > 0]))}, minimum {int(n_cells[den > 0].min())}', flush=True)
    parts = []
    for t0 in range(0, cas_ym.size, CHUNK):
        x = cas.zos.isel(time=slice(t0, t0 + CHUNK)).values
        if np.any(np.isfinite(x) != valid[None]):
            raise ValueError(f'glade file: ocean mask changes near {label(cas_ym[t0])}')
        parts.append(_to_2x2(x, M, den, ocean))
    dsl_new = raw[new] - gm[new][:, None, None].astype(np.float32)
    parts.append(_to_2x2(dsl_new, M, den, ocean))
    out2 = np.concatenate(parts)
    all_ym = np.concatenate([cas_ym, ym[new]])
    gm_all = np.concatenate([np.full(cas_ym.size, np.nan), gm[new]])

    S.ORAS5_ZOS_2X2.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(S.ORAS5_ZOS_2X2, 'w') as nc:
        nc.createDimension('time', all_ym.size)
        nc.createDimension('lat', S.LAT.size)
        nc.createDimension('lon', S.LON.size)
        nc.createVariable('lat', 'f8', ('lat',))[:] = S.LAT
        nc.createVariable('lon', 'f8', ('lon',))[:] = S.LON
        nc.createVariable('year', 'i4', ('time',))[:] = all_ym // 12
        nc.createVariable('month', 'i4', ('time',))[:] = all_ym % 12 + 1
        g = nc.createVariable('global_mean_removed', 'f8', ('time',), fill_value=1e32)
        g[:] = np.where(np.isfinite(gm_all), gm_all, 1e32)
        g.units = 'm'
        g.long_name = 'global-mean sea surface height removed here (months after the glade copy only)'
        fr = nc.createVariable('ocean_fraction', 'f4', ('lat', 'lon'), fill_value=np.float32(1e32))
        fr[:] = np.where(np.isfinite(frac), frac, 1e32).reshape(S.LAT.size, S.LON.size)
        fr.long_name = 'ocean share of the ORCA025 cell area binned into each 2x2 cell'
        v = nc.createVariable('zos', 'f4', ('time', 'lat', 'lon'), fill_value=np.float32(1e32), zlib=True, complevel=1)
        v[:] = np.where(np.isfinite(out2), out2, np.float32(1e32))
        v.units = 'm'
        v.long_name = 'ORAS5 dynamic sea level (sea surface height minus its global mean)'
        nc.source = (f'{f_nat} ({label(cas_ym[0])} to {label(cas_ym[-1])}); Copernicus CDS reanalysis-oras5, operational, '
                     f'sea surface height ({label(ym[new][0])} on)')
        nc.processing = ('area-weighted mean of the ORCA025 ocean cells with centers in each 2x2 cell; for the CDS '
                         'months the global mean is removed first (cell areas estimated from the cell centers)')
        nc.overlap_check = (f'{both.size} months {label(both[0])} to {label(both[-1])}: the glade field equals the CDS field '
                            f'minus one number per month, and that number is the global mean computed here within '
                            f'{1000 * worst:.3f} mm')
    print(f'\nwrote {S.ORAS5_ZOS_2X2}: {label(all_ym[0])} to {label(all_ym[-1])}')


# --------------------------------------------------------------------------------------------------
# Nino3.4 of the ORAS5 sea surface temperature
# --------------------------------------------------------------------------------------------------
def nino34():
    """The area-weighted mean of the ocean cells whose centers lie in 5S-5N, 170W-120W, as the full value in the
    file's unit, January 1958 to the latest month; anomalies are formed where it is used."""
    files, ym = _months(inputs.raw_files('oras5_sosstsst'))
    out, w = np.empty(len(files)), None
    for k, f in enumerate(files):
        with netCDF4.Dataset(f) as nc:
            if w is None:
                lat = np.ma.filled(nc['nav_lat'][:].astype(np.float64), np.nan)
                lon = np.mod(np.ma.filled(nc['nav_lon'][:].astype(np.float64), np.nan), 360.0)
                box = (lat >= S.NINO34_LAT[0]) & (lat <= S.NINO34_LAT[1]) & (lon >= S.NINO34_LON[0]) & (lon <= S.NINO34_LON[1])
                jj, ii = np.where(box)
                sl = (slice(jj.min(), jj.max() + 1), slice(ii.min(), ii.max() + 1))
                w = (cell_area(lat, lon) * box)[sl]
            x = np.ma.filled(nc['sosstsst'][0][sl].astype(np.float64), np.nan)
        ok = np.isfinite(x) & (np.abs(x) < 1e4) & (w > 0)
        out[k] = (x[ok] * w[ok]).sum() / w[ok].sum()
    S.ORAS5_NINO34.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(S.ORAS5_NINO34, 'w') as nc:
        nc.createDimension('time', out.size)
        nc.createVariable('year', 'i4', ('time',))[:] = ym // 12
        nc.createVariable('month', 'i4', ('time',))[:] = ym % 12 + 1
        v = nc.createVariable('nino34', 'f8', ('time',))
        v[:] = out
        v.long_name = 'ORAS5 SST averaged over 5S-5N, 170W-120W (full value)'
    print(f'Nino3.4 of the ORAS5 SST: {len(files)} months, {label(ym[0])} to {label(ym[-1])}; mean {out.mean():.2f}, cells in the box '
          f'{int((w > 0).sum())}; wrote {S.ORAS5_NINO34}')


# --------------------------------------------------------------------------------------------------
# The thermocline index
# --------------------------------------------------------------------------------------------------
def thermocline_index():
    """Depth of the 20 C isotherm (ORAS5's own monthly field so20chgt), area mean over 5S-5N, 120E-80W, 1958-01 to
    2024-12, and its anomaly from the 1991-2020 mean of each calendar month: the definition used for the control
    runs.  The index file supplied with the XRO starts in 1979 and is on a fixed climatology; the hindcasts of the
    observed starts (xro_forecasts.hindcasts) take this index for every year."""
    files, ym = _months(inputs.raw_files('oras5_z20'))
    year, month = ym // 12, ym % 12 + 1
    (s, n), (w, e) = S.XRO_REGIONS['WWV']
    with netCDF4.Dataset(files[0]) as nc:
        lat0, lon0 = np.array(nc['nav_lat'][:], dtype=np.float64), np.array(nc['nav_lon'][:], dtype=np.float64)
    lat, lon = lat0, lon0 % 360.0
    area = cell_area(lat0, lon0)
    inside = (lat >= s) & (lat <= n) & (lon >= w) & (lon <= e) & (area > 0)
    rows = np.where(inside.any(axis=1))[0]
    r0, r1 = rows[0], rows[-1] + 1
    wgt = np.where(inside, area, 0.0)[r0:r1]
    d20 = np.full(len(files), np.nan)
    share = np.full(len(files), np.nan)
    for i, f in enumerate(files):
        with netCDF4.Dataset(f) as nc:
            x = np.ma.filled(nc['so20chgt'][0, r0:r1, :].astype(np.float64), np.nan)
        x[np.abs(x) > 1e4] = np.nan
        ok = np.isfinite(x) & (wgt > 0)
        d20[i] = (np.where(ok, x, 0.0) * wgt).sum() / (ok * wgt).sum()
        share[i] = (ok * wgt).sum() / wgt.sum()
    anom = d20.copy()
    for m in range(1, 13):
        anom[month == m] -= d20[(month == m) & (year >= S.XRO_CLIM[0]) & (year <= S.XRO_CLIM[1])].mean()
    S.ORAS5_THERMOCLINE.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset(dict(d20=('time', d20, {'units': 'm', 'long_name': 'ORAS5 depth of the 20 C isotherm, mean over 5S-5N, 120E-80W'}),
                    d20_anom=('time', anom, {'units': 'm', 'long_name': f'anomaly from the {S.XRO_CLIM[0]}-{S.XRO_CLIM[1]} mean of each calendar month'}),
                    year=('time', year), month=('time', month))).to_netcdf(S.ORAS5_THERMOCLINE)
    print(f'ORAS5 isotherm depth {label(ym[0])} to {label(ym[-1])}: {inside.sum()} cells in the box, share of the box area with a value '
          f'{share.min():.3f} to {share.max():.3f}; mean {d20.mean():.1f} m, sd of the anomalies {anom.std():.2f} m; wrote {S.ORAS5_THERMOCLINE}')
