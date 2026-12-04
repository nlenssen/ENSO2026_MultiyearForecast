"""CMIP6 library extension, step 2: one piControl run -> global 2x2 SST and sea-level anomalies.

For the model named on the command line (an entry of WORK/cmip6/candidates.json):
    1. get the monthly tos and zos fields: files on glade, or the cloud zarr store read over https and
       written to scratch in blocks (as the 2021 notebook did, without the Google client);
    2. remap to the 2x2 grid with `cdo remapcon` (the paper's regridding); the weights are made once per
       field (genycon).  If the grid has no cell corners, bilinear weights are used and that is recorded;
    3. keep the longest stretch of whole years that both fields have, starting in January;
    4. sea level: subtract each month's global mean (dynamic sea level, as for the ORAS5 observations;
       CMIP6 defines zos with zero global mean, so this is a no-op for models that follow the definition);
    5. anomalies from the full-record climatology of each calendar month.  No drift removal (user decision
       2026-11-19, as Ding et al. 2018 and the paper's library); drift is only measured and reported.
Cells that are missing in any month, or constant, are missing throughout, and sea level is kept only where
SST exists (some models give sea level over land, which would enter the global mean).

Output: WORK/cmip6/<model>/{tos,zos}_anomaly_<model>.nc in the layout of the paper's library files, and
status.json with what was done and the diagnostics.  Raw fields live on scratch and are removed at the end.

Usage:  python cmip6_process.py --model ACCESS-CM2 [--workers 4]      (needs `module load cdo/2.5.2`)
"""
import argparse
import concurrent.futures as cf
import json
import shutil
import subprocess
import threading
import time
import traceback
from pathlib import Path

import netCDF4
import numpy as np
import xarray as xr

import config as C
import core

GRID = str(C.LIB_SRC / 'mygrid_2x2')
SCRATCH = Path('/glade/derecho/scratch/lenssen/ModelAnalogENSO_cmip6')
OUT = C.WORK / 'cmip6'
MIN_YEARS = 400
WRITE_LOCK = threading.Lock()
CDO = shutil.which('cdo') or '/glade/u/apps/casper/25.10/spack/opt/spack/cdo/2.5.2/gcc/12.5.0/b6bq/bin/cdo'


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f'{" ".join(cmd[:4])} ... failed: {r.stderr.strip()[-400:]}')
    return r


def fetch_cloud(url, var, folder, workers):
    """Write a cloud zarr store to netCDF blocks on scratch; returns the block files."""
    ds = xr.open_zarr(url, consolidated=True, decode_times=False)
    keep = [var] + [v for v in ds.data_vars if v != var and 'time' not in ds[v].dims]      # cell corners etc.
    ds = ds[keep]
    nt, cells = ds.sizes['time'], int(np.prod([n for d, n in ds[var].sizes.items() if d != 'time']))
    block = max(12, int(4e8 // (cells * 4)) // 12 * 12)                  # about 0.4 GB of float32 per block
    for v in ds.variables:
        ds[v].encoding.pop('missing_value', None)
        for k in ('chunks', 'preferred_chunks', 'compressors', 'filters', 'serializer', 'compressor', 'shards'):
            ds[v].encoding.pop(k, None)
    files = []

    def one(a):
        f = folder / f'{var}_{a:06d}.nc'
        part = ds.isel(time=slice(a, min(a + block, nt))).load()         # the download, in parallel
        with WRITE_LOCK:                                                 # netCDF writing is not thread safe
            part.to_netcdf(f)
        return f

    with cf.ThreadPoolExecutor(workers) as ex:
        files = list(ex.map(one, range(0, nt, block)))
    return files


def remap(files, var, folder, workers):
    """cdo remap of every file to the 2x2 grid; returns (output files, method)."""
    weights = folder / f'{var}_weights.nc'
    method = 'conservative (cdo genycon)'
    try:
        run([CDO, '-s', f'genycon,{GRID}', '-seltimestep,1', f'-selname,{var}', str(files[0]), str(weights)])
    except RuntimeError as e:
        method = f'bilinear (cdo genbil; genycon failed: {str(e)[-160:]})'
        run([CDO, '-s', f'genbil,{GRID}', '-seltimestep,1', f'-selname,{var}', str(files[0]), str(weights)])

    def one(k):
        out = folder / f'{var}_2x2_{k:05d}.nc'
        run([CDO, '-s', '-f', 'nc4', f'remap,{GRID},{weights}', f'-selname,{var}', str(files[k]), str(out)])
        return out

    with cf.ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, range(len(files)))), method


def read_2x2(files, var):
    """Concatenate remapped files: data (time, lat, lon) float32 with NaN, ym = year * 12 + month - 1."""
    data, ym = [], []
    for f in files:
        with netCDF4.Dataset(f) as nc:
            if not (np.allclose(nc['lat'][:], C.LAT) and np.allclose(nc['lon'][:], C.LON)):
                raise ValueError('remapped file is not on the 2x2 grid')
            t = nc['time']
            when = netCDF4.num2date(t[:], t.units, getattr(t, 'calendar', 'standard'), only_use_cftime_datetimes=True)
            ym += [d.year * 12 + d.month - 1 for d in np.atleast_1d(when)]
            x = np.ma.filled(nc[var][:].astype(np.float32), np.nan)
            data.append(x.reshape((-1,) + x.shape[-2:]))
    data, ym = np.concatenate(data), np.array(ym)
    order = np.argsort(ym, kind='stable')
    data, ym = data[order], ym[order]
    first = np.concatenate([[True], np.diff(ym) > 0])                   # drop repeated months
    data, ym = data[first], ym[first]
    data[np.abs(data) > 1e10] = np.nan
    return data, ym


def longest_common_years(yms):
    """Longest run of consecutive months present in every field, cut to whole calendar years."""
    common = np.array(sorted(set.intersection(*(set(y.tolist()) for y in yms))))
    if common.size == 0:
        return None
    breaks = np.where(np.diff(common) != 1)[0]
    starts, ends = np.concatenate([[0], breaks + 1]), np.concatenate([breaks, [common.size - 1]])
    best = None
    for a, b in zip(starts, ends):
        lo, hi = common[a], common[b]
        lo += (-lo) % 12                                                  # first January
        hi -= (hi + 1) % 12                                               # last December
        if hi > lo and (best is None or hi - lo > best[1] - best[0]):
            best = (lo, hi)
    return best


def trend_per_century(series_annual):
    t = np.arange(series_annual.size) / 100.0
    return float(np.polyfit(t, series_annual, 1)[0])


def process(model, workers):
    t0 = time.time()
    entry = json.loads((OUT / 'candidates.json').read_text())[model]
    folder = SCRATCH / model
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    status = dict(model=model, role=entry['role'], paper_name=entry['paper_name'], source=entry['source'],
                  member=entry['member'], grid=entry['grid'], method={}, ok=False)
    fields, yms = {}, {}
    for var in C.FIELDS:
        t1 = time.time()
        if entry['source'] == 'cloud':
            files = fetch_cloud(entry['paths'][var], var, folder, workers)
        else:
            files = [Path(f) for f in entry['paths'][var]]
        t2 = time.time()
        out, status['method'][var] = remap(files, var, folder, workers)
        fields[var], yms[var] = read_2x2(out, var)
        for f in list(out) + (list(files) if entry['source'] == 'cloud' else []):
            Path(f).unlink()
        print(f'{model} {var}: {len(files)} files, {fields[var].shape[0]} months, fetch {t2 - t1:.0f} s, '
              f'remap {time.time() - t2:.0f} s, {status["method"][var].split(" (")[0]}', flush=True)

    span = longest_common_years(list(yms.values()))
    if span is None or (span[1] - span[0] + 1) // 12 < MIN_YEARS:
        raise ValueError(f'only {0 if span is None else (span[1] - span[0] + 1) // 12} common whole years')
    for var in C.FIELDS:
        sel = (yms[var] >= span[0]) & (yms[var] <= span[1])
        fields[var] = fields[var][sel]
    nt = fields['tos'].shape[0]
    status.update(years=nt // 12, first_year=int(span[0] // 12), last_year=int(span[1] // 12))
    area = np.cos(np.deg2rad(C.LAT))[:, None] * np.ones(C.LON.size)[None, :]
    box = (slice(None), slice(C.LAT_SEL[0], C.LAT_SEL[-1] + 1), slice(C.LON_SEL[0], C.LON_SEL[-1] + 1))
    month = np.arange(nt) % 12

    sea = None
    for var in C.FIELDS:
        x = fields[var]
        ok = np.isfinite(x).all(axis=0)
        ok &= np.where(ok, x.std(axis=0), 0) > 0
        if var == 'tos':
            sea = ok
        else:
            status['zos_cells_outside_tos_mask'] = int((ok & ~sea).sum())   # e.g. sea level given over land
            ok &= sea
        status[f'{var}_cells'] = int(ok.sum())
        status[f'{var}_cells_partly_missing'] = int((np.isfinite(x).any(axis=0) & ~np.isfinite(x).all(axis=0)).sum())
        x[:, ~ok] = np.nan
        if var == 'zos':
            gm = (np.where(ok, x, 0.0) * area).sum(axis=(1, 2), dtype=np.float64) / (ok * area).sum()
            x -= gm[:, None, None].astype(np.float32)
            status.update(zos_global_mean_sd_m=float(gm.std()), zos_global_mean_range_m=float(gm.max() - gm.min()),
                          zos_global_mean_trend_m_per_century=trend_per_century(gm.reshape(-1, 12).mean(axis=1)))
        for m in range(12):
            x[month == m] -= x[month == m].mean(axis=0, dtype=np.float64).astype(np.float32)

        (OUT / model).mkdir(parents=True, exist_ok=True)
        f_out = OUT / model / f'{var}_anomaly_{model}.nc'
        with netCDF4.Dataset(f_out, 'w') as nc:
            nc.createDimension('lon', C.LON.size)
            nc.createDimension('lat', C.LAT.size)
            nc.createDimension('time', None)
            nc.createVariable('lon', 'f8', ('lon',))[:] = C.LON
            nc.createVariable('lat', 'f8', ('lat',))[:] = C.LAT
            tv = nc.createVariable('time', 'f8', ('time',))
            tv[:] = np.arange(1, nt + 1)
            tv.units = 'months from start'
            v = nc.createVariable(f'{var}_anom', 'f4', ('time', 'lat', 'lon'), fill_value=np.float32(1e32), zlib=True,
                                  complevel=1, chunksizes=(120, C.LAT.size, C.LON.size))
            v[:] = np.where(np.isfinite(x), x, np.float32(1e32))
            v.units = 'K' if var == 'tos' else 'm'
            nc.title = f'{model} piControl {var} anomalies, {entry["member"]} {entry["grid"]}, model years ' \
                       f'{status["first_year"]}-{status["last_year"]}'
            nc.source = f'CMIP6 piControl from {entry["source"]}: ' + (entry['paths'][var] if entry['source'] == 'cloud'
                                                                      else str(Path(entry['paths'][var][0]).parent))
            nc.processing = (f'{status["method"][var]} to the 2x2 grid; '
                             + ('global mean removed each month; ' if var == 'zos' else '')
                             + 'full-record climatology of each calendar month removed; no drift removal')
            nc.history = 'cmip6_process.py'

    # ---------------- diagnostics (nothing here changes the data) ----------------
    tos_box = fields['tos'][box]
    n34 = core.nino34_from_box(tos_box)
    trop = np.abs(C.LAT) < 30
    w = area[trop]
    okc = np.isfinite(fields['tos'][0][trop])
    tropical = (np.where(okc, fields['tos'][:, trop], 0.0) * w).sum(axis=(1, 2), dtype=np.float64) / (okc * w).sum()
    annual = tropical.reshape(-1, 12).mean(axis=1)
    status.update(nino34_sd_K=float(n34.std()), nino34_sd_first_100yr_K=float(n34[:1200].std()),
                  nino34_sd_last_100yr_K=float(n34[-1200:].std()),
                  tropical_sst_trend_K_per_century=trend_per_century(annual),
                  tropical_sst_first_century_minus_rest_K=float(annual[:100].mean() - annual[100:].mean()),
                  tropical_sst_annual_sd_K=float(annual.std()),
                  box_cells_tos=int(np.isfinite(tos_box[0]).sum()), box_cells_zos=int(np.isfinite(fields['zos'][box][0]).sum()),
                  seconds=round(time.time() - t0), workers=workers, ok=True)
    return status


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    try:
        st = process(a.model, a.workers)
    except Exception as e:                                              # noqa: BLE001
        traceback.print_exc()
        st = dict(model=a.model, ok=False, error=f'{type(e).__name__}: {str(e)[:500]}')
    finally:
        shutil.rmtree(SCRATCH / a.model, ignore_errors=True)
    (OUT / a.model).mkdir(parents=True, exist_ok=True)
    (OUT / a.model / 'status.json').write_text(json.dumps(st, indent=1))
    print(json.dumps(st, indent=1))
