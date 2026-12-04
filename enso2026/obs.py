"""Observations: SST (ERSSTv5) and dynamic sea level (ORAS5) as anomalies on the 2x2 grid, the observed Nino3.4,
and the size of an observed start.

build(product) writes OBS_DIR/<product>.nc:
    <var>_anom (time, lat, lon)   anomalies from a sliding climatology: the 30 years before each year, per calendar
                                  month (the record's first 30 years where fewer exist)
    attribute sigma               the pooled standard deviation of the Indo-Pacific box, the normalization of the
                                  analog search
    nino34_raw (n34_time)         SST only: the monthly Nino3.4 of the whole record, not an anomaly
ERSSTv5 is remapped conservatively to the 2x2 grid; ORAS5 arrives on it (oras5.zos_2x2).

The size of a start (which starts are "strong", the sizes the figures and the text quote): the start month's
Nino3.4 anomaly from the mean of the 30 years before, over ONE standard deviation for the whole record, that of the
same calendar month's anomalies in the years SIZE_YEARS (October: 1.01 K).  A control-run start is sized against
its whole run.
"""
from functools import lru_cache

import netCDF4
import numpy as np
import xarray as xr

from . import grid, inputs, winter
from . import settings as S


# --------------------------------------------------------------------------------------------------
# Readers: return (data[time, lat, lon] float32 with NaN, lat ascending, lon 0-360, year, month, source)
# --------------------------------------------------------------------------------------------------
def read_ersst():
    base, *later = inputs.raw_files('ersstv5')                # the record to September 2026, then single months
    ds = xr.open_dataset(base, decode_times=False)
    if int(ds.time[0]) != 0 or 'months since 1854-01' not in ds.time.attrs['units']:
        raise ValueError('unexpected ERSSTv5 time axis')
    data = [ds.sst.values.astype(np.float32)]
    lat, lon = ds.lat.values, ds.lon.values
    ym = list(1854 * 12 + np.arange(ds.sizes['time']))        # year*12 + (month-1)
    for f in later:                                           # ersst.v5.YYYYMM.nc
        k = int(f.name[9:13]) * 12 + int(f.name[13:15]) - 1
        if k != ym[-1] + 1:
            raise ValueError(f'{f.name} does not continue the ERSSTv5 record')
        d = xr.open_dataset(f, decode_times=False)
        data.append(d.sst.values.reshape(1, lat.size, lon.size).astype(np.float32))
        ym.append(k)
    data = np.concatenate(data)
    data[(data < -5) | (data > 50)] = np.nan
    ym = np.array(ym)
    return data, lat, lon, ym // 12, ym % 12 + 1, f'{base.name}' + (f' + NCEI {", ".join(f.name for f in later)}' if later else '')


def read_oras5():
    """Already on the 2x2 grid (oras5.zos_2x2)."""
    with netCDF4.Dataset(S.ORAS5_ZOS_2X2) as nc:
        year, month = np.array(nc['year'][:]), np.array(nc['month'][:])
        if (year[0], month[0]) != (1958, 1) or np.any(np.diff(year * 12 + month) != 1):
            raise ValueError('unexpected ORAS5 time axis')
        if not (np.allclose(nc['lat'][:], S.LAT) and np.allclose(nc['lon'][:], S.LON)):
            raise ValueError('ORAS5 file is not on the 2x2 grid')
        data = np.ma.filled(nc['zos'][:].astype(np.float32), np.nan)
        data[np.abs(data) > 1e30] = np.nan
        return data, S.LAT, S.LON, year, month, f'{S.ORAS5_ZOS_2X2.name} <- {nc.source}'


READERS = {'ERSSTv5': read_ersst, 'ORAS5': read_oras5}


# --------------------------------------------------------------------------------------------------
def sliding_anomaly(data, year, month, first_year, n_clim=S.CLIM_YEARS):
    """Anomaly from the mean of the n_clim years before each year, per calendar month.
    Years within n_clim of first_year use first_year .. first_year + n_clim - 1."""
    anom = np.full(data.shape, np.nan, dtype=np.float32)
    for y in np.unique(year):
        y0 = max(y - n_clim, first_year)
        for m in range(1, 13):
            now = (year == y) & (month == m)
            if not now.any():
                continue
            ref = (month == m) & (year >= y0) & (year <= y0 + n_clim - 1)
            if ref.sum() != n_clim:
                raise ValueError(f'climatology for {y}-{m:02d} has {ref.sum()} years')
            anom[now] = data[now] - data[ref].mean(axis=0)
    return anom


def build(product):
    spec = S.OBS_PRODUCTS[product]
    var = spec['var']
    raw, lat, lon, year, month, source = READERS[product]()
    keep = year >= spec['clim_first_year']
    raw, year, month = raw[keep], year[keep], month[keep]
    on_grid = lat.size == S.LAT.size and lon.size == S.LON.size and np.allclose(lat, S.LAT) and np.allclose(lon, S.LON)
    field = raw if on_grid else grid.regrid_to_2x2(raw, lat, lon)
    anom = sliding_anomaly(field, year, month, spec['clim_first_year'])
    n34_raw = None
    if var == 'tos':                 # Nino3.4 of the whole record, not as an anomaly
        n34_raw = (year.copy(), month.copy(), grid.nino34_from_box(field[(slice(None),) + grid.BOX]))
    out_sel = year >= spec['out_first_year']
    anom, year, month = anom[out_sel], year[out_sel], month[out_sel]

    box = anom[(slice(None),) + grid.BOX]
    mask_box = np.where(np.all(np.isfinite(box), axis=0), 1.0, np.nan)
    s0, s1 = spec['sigma_years']
    sig = grid.pooled_sigma(box[(year >= s0) & (year <= s1)], mask_box)

    S.OBS_DIR.mkdir(parents=True, exist_ok=True)
    out = S.OBS_DIR / f'{product}.nc'
    with netCDF4.Dataset(out, 'w') as nc:
        nc.createDimension('time', anom.shape[0])
        nc.createDimension('lat', S.LAT.size)
        nc.createDimension('lon', S.LON.size)
        nc.createVariable('lat', 'f8', ('lat',))[:] = S.LAT
        nc.createVariable('lon', 'f8', ('lon',))[:] = S.LON
        nc.createVariable('year', 'i4', ('time',))[:] = year
        nc.createVariable('month', 'i4', ('time',))[:] = month
        v = nc.createVariable(f'{var}_anom', 'f4', ('time', 'lat', 'lon'), fill_value=np.float32(1e32), zlib=True, complevel=1)
        v[:] = np.where(np.isfinite(anom), anom, np.float32(1e32))
        v.units = 'K' if var == 'tos' else 'm'
        if n34_raw is not None:
            nc.createDimension('n34_time', n34_raw[0].size)
            nc.createVariable('n34_year', 'i4', ('n34_time',))[:] = n34_raw[0]
            nc.createVariable('n34_month', 'i4', ('n34_time',))[:] = n34_raw[1]
            v = nc.createVariable('nino34_raw', 'f8', ('n34_time',))
            v[:] = n34_raw[2]
            v.units = 'degC'
            v.long_name = 'monthly Nino3.4 (5S-5N, 170W-120W) of the whole record, not an anomaly'
        nc.product = product
        nc.source = source
        nc.processing = (f'{"on the 2x2 grid as read" if on_grid else "conservative remap to 2x2"}; anomalies from the {S.CLIM_YEARS} years '
                         f'before each year (first {S.CLIM_YEARS} years of the record from {spec["clim_first_year"]} where fewer exist)')
        nc.setncattr('sigma', sig)
        nc.sigma_years = f'{s0}-{s1}'
    n34 = f'  Nino3.4 last 3 months: {np.round(grid.nino34_from_box(box[-3:]), 2)}' if var == 'tos' else ''
    print(f'{product:8s} {var}  {year[0]}-{month[0]:02d} to {year[-1]}-{month[-1]:02d}  sigma({s0}-{s1})={sig:.5f}'
          f'  box cells valid {int(np.nansum(mask_box))}/{mask_box.size}{n34}', flush=True)


# --------------------------------------------------------------------------------------------------
# What the methods read
# --------------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def load(var):
    """dict(box=(time, lat, lon) float32 with NaN, year, month, sigma) of the observed field `var` on the
    Indo-Pacific box."""
    with netCDF4.Dataset(S.OBS_DIR / f'{S.OBS_SET[var]}.nc') as nc:
        box = np.ma.filled(nc[f'{var}_anom'][(slice(None),) + grid.BOX].astype(np.float32), np.nan)
        box[box > 1e30] = np.nan
        return dict(box=box, year=np.array(nc['year'][:]), month=np.array(nc['month'][:]), sigma=float(nc.getncattr('sigma')))


def time_index(o, year, month):
    """Position of (year, month) in a product; it must be there."""
    hit = np.where((o['year'] == year) & (o['month'] == month))[0]
    if hit.size != 1:
        raise ValueError(f'{year}-{month:02d} is not in the observed record')
    return int(hit[0])


@lru_cache(maxsize=None)
def raw_nino34():
    """(year, month, Nino3.4 in degC) of the whole ERSSTv5 record."""
    with netCDF4.Dataset(S.OBS_DIR / 'ERSSTv5.nc') as nc:
        return np.array(nc['n34_year'][:]), np.array(nc['n34_month'][:]), np.array(nc['nino34_raw'][:], dtype=np.float64)


def start_table(year, month, raw, start_month):
    """One row per start year that has CLIM_YEARS earlier years in the record: (year, size in standard deviations,
    anomaly of the start month in K, the winter values of winters 1, 2 and 3).  Anomalies are from the CLIM_YEARS
    years before each year, so a winter value is on the base of its own year, not of the start (docs/METHODS.md).
    year, month, raw: a monthly Nino3.4 record, not an anomaly."""
    n = S.CLIM_YEARS
    years = np.unique(year)
    full = np.array([(year == y).sum() == 12 for y in years])
    first = int(years[0])
    table = np.full((years.size, 12), np.nan)
    for i, y in enumerate(years):
        m = month[year == y]
        table[i, m - 1] = raw[year == y]
    anom = np.full(table.shape, np.nan)
    for i, y in enumerate(years):
        if y - n >= first:
            anom[i] = table[i] - table[i - n:i].mean(axis=0)
    flat_year = np.repeat(years, 12)
    season = grid.seasonal_mean(anom.ravel())
    rows = []
    for i, y in enumerate(years):
        if y - n < first or not np.isfinite(table[i, start_month - 1]) or not full[i - n:i].all():
            continue
        values = []
        for w in range(3):
            yw = y + w + (1 if start_month == 12 else 0)                 # year of the winter's November center
            pos = np.where(flat_year == yw)[0]
            if pos.size == 0 or pos[0] + 12 >= season.size:
                values.append(np.nan)
                continue
            trio = season[pos[0] + 10: pos[0] + 13]                      # Nov, Dec, Jan centers
            values.append(float(winter.of_trio(trio)) if np.isfinite(trio).all() else np.nan)
        rows.append((int(y), np.nan, float(anom[i, start_month - 1]), *values))
    out = np.array(rows)
    yard = (out[:, 0] >= S.SIZE_YEARS[0]) & (out[:, 0] <= S.SIZE_YEARS[1])
    if yard.sum() != S.SIZE_YEARS[1] - S.SIZE_YEARS[0] + 1:
        raise ValueError(f'the record does not hold every start of {S.SIZE_YEARS[0]}-{S.SIZE_YEARS[1]}')
    out[:, 1] = out[:, 2] / out[yard, 2].std()                        # the size: one yardstick for the whole record
    return out


@lru_cache(maxsize=None)
def size_sd(month):
    """The yardstick of a start's size: standard deviation (K) of calendar month `month`'s Nino3.4 anomalies over
    the years SIZE_YEARS, each anomaly from the mean of the CLIM_YEARS years before its year."""
    return size_sd_of(*raw_nino34(), month)


def size_sd_of(year, mon, raw, month):
    """size_sd() of a monthly Nino3.4 record (year, month, degC), such as the one in the figure inputs."""
    sel = mon == month
    x = [raw[sel & (year == y)][0] - raw[sel & (year >= y - S.CLIM_YEARS) & (year <= y - 1)].mean()
         for y in range(S.SIZE_YEARS[0], S.SIZE_YEARS[1] + 1)]
    return float(np.std(x))


# --------------------------------------------------------------------------------------------------
# A forecast on another climatology
# --------------------------------------------------------------------------------------------------
def reference_shift(series, start_year, start_month, reference, base='before', n_years=S.CLIM_YEARS):
    """(12,) by calendar month (K): what to add to a monthly Nino3.4 forecast that is an anomaly from a method's own
    base climatology to make it an anomaly from the monthly means of the years reference = (first, last): the base
    climatology minus the reference one, both of the record series = (year, month, Nino3.4 in degC).
    base 'before': the n_years years before the start year (the MA start states); 'latest': the latest n_years
    years on hand at the start, ending with the start year for the calendar months up to the start month and with
    the year before for the later months (the AI-optimized analogs); (first, last): those years, whatever the start
    (the AI-optimized analogs of the early starts)."""
    year, month, raw = series
    out = np.empty(12)
    for m in range(1, 13):
        if isinstance(base, str):
            last = start_year if base == 'latest' and m <= start_month else start_year - 1
            own = (month == m) & (year > last - n_years) & (year <= last)
            n_own = n_years
        else:
            own = (month == m) & (year >= base[0]) & (year <= base[1])
            n_own = base[1] - base[0] + 1
        ref = (month == m) & (year >= reference[0]) & (year <= reference[1])
        if own.sum() != n_own or ref.sum() != reference[1] - reference[0] + 1:
            raise ValueError(f'month {m:02d}: the record does not hold the base or the reference years')
        out[m - 1] = raw[own].mean() - raw[ref].mean()
    return out


def season_shift(shift, start_month, lead):
    """shift (12,) by calendar month -> the same for centered 3-month means at the leads `lead` (months from the
    start month to the center month)."""
    cal = (start_month - 1 + np.asarray(lead)) % 12
    return (shift[(cal - 1) % 12] + shift[cal] + shift[(cal + 1) % 12]) / 3.0
