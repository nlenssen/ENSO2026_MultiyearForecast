"""The thermocline index of the XRO state for a validation run: the depth of the 20 C isotherm averaged over the
equatorial Pacific box (5S-5N, 120E-80W), from monthly thetao on the model's own grid.

Minimal by design (user, 2026-11-25): only the calendar month of the starts (October) of the years kept in the
study, which gives the index of every start and its October climatology.  --months 1 2 ... 12 would give the
whole series (twelve times the reading).

Depth of the isotherm in a column (as the NEMO diagnostic behind ORAS5's 20 C isotherm depth): the deepest
level of the upper Z_MAX metres at 20 C or warmer, and from there linearly to the next level below.
    surface colder than 20 C     depth 0 (the isotherm has outcropped)
    no colder level below        missing: the sea floor is above the isotherm (shelves, the Indonesian seas)
Box mean: every ocean cell with its center in the box, weighted by its area (cell areas of the model where
its files have them; of a regular grid the area of the cell inside the box; of AWI's unstructured grid the
area of each node's cell from its vertices); missing columns are left out.

Output: common.OUT/d20/<run>_m<months>.nc: year, month, d20 (m), and the share of the box area that is
missing or has outcropped.

Usage:  python xro_validation/d20.py --run GFDL-ESM4_r1i1p1f1 [--workers 8] [--months 10]
"""
import argparse
import glob
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import netCDF4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as X                                            # noqa: E402

T_ISO = 20.0
Z_MAX = 800.0
BOX = X.REGIONS['WWV']
LAT_NAMES, LON_NAMES = ('lat', 'latitude', 'nav_lat'), ('lon', 'longitude', 'nav_lon')


def isotherm_depth(T, z):
    """T (nz, ...) in C with NaN below the sea floor and on land, z (nz,) in m -> depth of T_ISO (...)."""
    nz = T.shape[0]
    warm = T >= T_ISO                                          # NaN compares False
    any_warm = warm.any(axis=0)
    k = nz - 1 - np.argmax(warm[::-1], axis=0)                  # deepest warm level
    k1 = np.minimum(k + 1, nz - 1)
    Tk = np.take_along_axis(T, k[None], axis=0)[0]
    Tn = np.take_along_axis(T, k1[None], axis=0)[0]
    with np.errstate(invalid='ignore', divide='ignore'):
        d = z[k] + (Tk - T_ISO) / (Tk - Tn) * (z[k1] - z[k])
    d = np.where(any_warm & (k < nz - 1) & np.isfinite(Tn), d, np.nan)     # no colder level below: missing
    return np.where(~any_warm & np.isfinite(T[0]), 0.0, d)                # surface colder than 20 C: 0


def polygon_area(lon_v, lat_v, lon_c):
    """Areas (relative) of cells from their vertices (cell, nv), near the equator: shoelace on a local plane."""
    x = ((lon_v - lon_c[:, None] + 180.0) % 360.0 - 180.0) * np.cos(np.deg2rad(lat_v))
    y = lat_v
    return 0.5 * np.abs(np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1))


def cell_area_file(run, shape):
    model, member = run.rsplit('_', 1)
    inst, grid = X.THETAO[run]
    fs = sorted(glob.glob(f'{X.GLADE}/{inst}/{model}/*/*/Ofx/areacello/{grid}/v*/areacello/*.nc'))
    fs = sorted(fs, key=lambda f: (f'piControl_{member}' not in f, 'piControl' not in f))
    for f in fs:
        with netCDF4.Dataset(f) as nc:
            if nc['areacello'].shape == shape:
                return f, np.ma.filled(nc['areacello'][:].astype(np.float64), 0.0)
    return None, None


def setup(run):
    """How to read the box of a run and weigh its cells."""
    f0 = X.thetao_files(run)[0][2]
    with netCDF4.Dataset(f0) as nc:
        v = nc['thetao']
        dims = v.dimensions
        zname = dims[1]
        z = np.array(nc[zname][:], dtype=np.float64)
        if getattr(nc[zname], 'units', 'm') not in ('m', 'meters', 'meter'):
            raise SystemExit(f'{run}: depth in {nc[zname].units}')
        nz = int(np.searchsorted(z, Z_MAX)) + 1                # one level below Z_MAX
        latn = next(n for n in LAT_NAMES if n in nc.variables)
        lonn = next(n for n in LON_NAMES if n in nc.variables)
        lat = np.array(nc[latn][:], dtype=np.float64)
        lon = np.array(nc[lonn][:], dtype=np.float64) % 360.0
        (s, n), (w, e) = BOX
        if lat.ndim == 1 and len(dims) == 4:                   # regular grid: the area of each cell inside the box
            wgt = X.box_weights(lat, lon, BOX)
            rows = np.where(wgt.sum(axis=1) > 0)[0]
            sel = (slice(rows[0], rows[-1] + 1), slice(None))
            return dict(kind='regular', z=z[:nz], nz=nz, sel=sel, weights=wgt[sel], area='the area of each cell inside the box')
        inside = (lat >= s) & (lat <= n) & (lon >= w) & (lon <= e)
        if len(dims) == 3:                                     # unstructured: nodes
            node = np.where(inside)[0]
            lav = np.array(nc[latn + '_bnds'][:], dtype=np.float64)[node]       # read whole: a list of nodes is read one by one
            lov = np.array(nc[lonn + '_bnds'][:], dtype=np.float64)[node]
            return dict(kind='nodes', z=z[:nz], nz=nz, sel=node, weights=polygon_area(lov, lav, lon[node]), area='node cells from their vertices')
        rows = np.where(inside.any(axis=1))[0]
        sel = (slice(rows[0], rows[-1] + 1), slice(None))
        if 'area' in nc.variables and nc['area'].shape == lat.shape:
            area, src = np.ma.filled(nc['area'][:].astype(np.float64), 0.0), 'the area variable of the thetao files'
        else:
            src, area = cell_area_file(run, lat.shape)
            if area is None:
                raise SystemExit(f'{run}: no cell areas')
        return dict(kind='curvilinear', z=z[:nz], nz=nz, sel=sel, weights=(area * inside)[sel], area=str(src))


def one_file(job):
    """The index of the wanted months of one file: [(year, month, d20, share missing, share outcropped)]."""
    run, first, last, path, months, lo, hi, S = job
    out = []
    with netCDF4.Dataset(path) as nc:
        v = nc['thetao']
        v.set_auto_mask(False)
        fill = getattr(v, '_FillValue', getattr(v, 'missing_value', 1e20))
        tm = nc['time']
        d0 = netCDF4.num2date(tm[0], tm.units, getattr(tm, 'calendar', 'standard'))
        nt = v.shape[0]
        if d0.month != 1 or d0.year != first or nt != 12 * (last - first + 1):
            raise RuntimeError(f'{path}: starts {d0}, {nt} months, name says {first}-{last}')
        for y in range(max(first, lo), min(last, hi) + 1):
            for m in months:
                t = 12 * (y - first) + m - 1
                if S['kind'] == 'nodes':
                    T = np.asarray(v[t, :S['nz'], :], dtype=np.float64)[:, S['sel']]
                else:
                    T = np.asarray(v[t, :S['nz'], S['sel'][0], S['sel'][1]], dtype=np.float64)
                T[(np.abs(T) > 1e3) | (T == fill)] = np.nan
                d = isotherm_depth(T, S['z'])
                w = S['weights']
                ocean = np.isfinite(T[0]) & (w > 0)
                ok = np.isfinite(d) & (w > 0)
                wsum = w[ocean].sum()
                out.append((y, m, float((d[ok] * w[ok]).sum() / w[ok].sum()), float(1.0 - w[ok].sum() / wsum), float(w[ok & (d == 0.0)].sum() / wsum)))
    return out


def main(run, workers, months):
    t0 = time.time()
    lo, hi, _ = X.kept_years(run)
    S = setup(run)
    files = [f for f in X.thetao_files(run) if f[1] >= lo and f[0] <= hi]
    have = set()
    for a, b, _f in files:
        have.update(range(a, b + 1))
    lack = [y for y in range(lo, hi + 1) if y not in have]
    if lack:
        raise SystemExit(f'{run}: no thetao file for the years {lack[0]}-{lack[-1]} (fetch_missing.py)')
    print(f'{run}: kept years {lo}-{hi}, {len(files)} files, months {months}; {S["kind"]} grid, {S["nz"]} levels to {S["z"][-1]:.0f} m, '
          f'{int((S["weights"] > 0).sum())} cells in the box; cell areas: {S["area"]}', flush=True)
    jobs = [(run, a, b, f, months, lo, hi, S) for a, b, f in files]
    rows = []
    with Pool(min(workers, len(jobs))) as pool:
        for k, r in enumerate(pool.imap_unordered(one_file, jobs)):
            rows += r
            if (k + 1) % max(1, len(jobs) // 5) == 0:
                print(f'  {k + 1} of {len(jobs)} files  [{time.time() - t0:.0f} s]', flush=True)
    rows.sort()
    a = np.array(rows)
    out = X.OUT / 'd20'
    out.mkdir(parents=True, exist_ok=True)
    f = out / f'{run}_m{"all" if len(months) == 12 else "-".join(f"{m:02d}" for m in months)}.nc'
    with netCDF4.Dataset(f, 'w') as nc:
        nc.title = f'{run} piControl: depth of the {T_ISO:.0f} C isotherm, mean over 5S-5N, 120E-80W, model years {lo}-{hi}'
        nc.method = (f'deepest level of the upper {Z_MAX:.0f} m at {T_ISO:.0f} C or warmer, linearly to the next level below; 0 where the surface is colder; '
                     'missing where no colder level lies below; area-weighted mean of the ocean cells with centers in the box')
        nc.source = str(Path(files[0][2]).parent)
        nc.cell_areas = S['area']
        nc.history = 'xro_validation/d20.py'
        nc.createDimension('time', a.shape[0])
        for name, col, kind, units in (('year', 0, 'i4', 'model year'), ('month', 1, 'i4', ''), ('d20', 2, 'f8', 'm'),
                                       ('share_missing', 3, 'f8', 'share of the box ocean area without a value'),
                                       ('share_outcropped', 4, 'f8', 'share of the box ocean area with the surface colder than 20 C')):
            var = nc.createVariable(name, kind, ('time',))
            var[:] = a[:, col]
            if units:
                var.units = units
    d = a[:, 2]
    print(f'{run}: {a.shape[0]} months -> {f}\n  d20 mean {d.mean():.1f} m, sd {d.std():.1f} m, range {d.min():.1f} to {d.max():.1f}; box area missing {100 * a[:, 3].mean():.1f} % '
          f'(largest {100 * a[:, 3].max():.1f} %), outcropped {100 * a[:, 4].mean():.2f} % (largest {100 * a[:, 4].max():.1f} %); {time.time() - t0:.0f} s on {workers} workers')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, choices=X.RUNS)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--months', type=int, nargs='+', default=[X.MONTH])
    a = ap.parse_args()
    main(a.run, a.workers, a.months)
