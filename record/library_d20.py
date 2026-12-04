"""The thermocline index of the XRO state for a LIBRARY run (one of Toride's 34 control runs), so that an XRO can be
trained on it (user, 2026-12-02: the model-to-model counterpart of the CSLIM row "mean of the CSLIMs of his 34
runs").  The index is that of d20.py: the depth of the 20 C isotherm, area mean over 5S-5N, 120E-80W, every month
of the years kept in the study.  Where it comes from, by run (SOURCE; scoped on 2026-12-02):

    glade    monthly thetao on glade (12 runs): d20.py's rule, column by column on the model grid
    esgf     monthly thetao on ESGF (12 runs): the same rule; only the equatorial box and the levels of the upper
             Z_MAX m are read, through OPeNDAP (server-side subsetting; user: "subset server side"), nothing is
             stored.  A file no OPeNDAP server gives is downloaded whole to scratch, read and deleted.
             --source download does that for every file of a run (user: the files can be deleted once the index
             is made): faster than OPeNDAP for the runs whose files hold 50 years (the server answers a box of
             such a file slowly), one stream per file.
    t20d     the model's own monthly depth of the 20 C isotherm (Emon t20d) on ESGF (9 runs; user: "accept the
             t20d"), box mean of the cells that have a value; read through OPeNDAP in the same way
    NorESM1-F has neither on ESGF and is left out (user).

Differences from d20.py (which stays as it is for the eight validation runs): the cells are read as a box of rows
AND columns; depths in cm are converted; cell areas come from the file, from an Ofx areacello on glade, from the
cell vertices, or from the spacing of the cell centers (the output names which); a file whose first time stamp is
not the January its name gives is read by its name, with a warning.

Output: library.OUT/d20[_<tag>]/<run>.nc: year, month, d20 (m), share of the box area missing / outcropped.

Usage:  python xro_validation/library_d20.py --run CESM2_r1i1p1f1 [--workers 6] [--source glade|esgf|t20d] [--tag t20dcheck] [--years 20]
"""
import argparse
import glob
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import netCDF4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as X                                            # noqa: E402
import d20 as D                                               # noqa: E402
import library as LB                                          # noqa: E402

CHUNK = 5                                                     # years read by one task
TRIES = 4
REQUEST = 6e6                                                 # bytes of one OPeNDAP request at most: the server gives up after 30 s (HadGEM3-GC31-MM: 58 MB failed, 15 MB took 22 s)
SCRATCH = Path('/glade/derecho/scratch/lenssen/ModelAnalogENSO_xro_library_esgf')


def span(name):
    """(first year, first month, last year, last month) from a CMIP file name (also SAM0's 028101_029012)."""
    m = re.search(r'_(\d{4})(\d{2})[-_](\d{4})(\d{2})$', Path(name).stem)
    return tuple(int(x) for x in m.groups()) if m else None


def glade_files(run, var='thetao', table='Omon'):
    """(grid, [file dict]) of the grid with most files on glade; every version, a later one replacing an earlier."""
    model, member = run.rsplit('_', 1)
    best = (None, {})
    for g in sorted(glob.glob(f'{X.GLADE}/*/{model}/piControl/{member}/{table}/{var}/*')):
        by = {}
        for f in sorted(glob.glob(g + '/**/*.nc', recursive=True)):         # sorted: a later version folder comes last
            s = span(f)
            if s:
                by[s[:2]] = dict(span=s, name=Path(f).name, paths=[f], recs=None)
        if len(by) > len(best[1]):
            best = (Path(g).name, by)
    return best[0], [best[1][k] for k in sorted(best[1])]


def esgf_files(run, var, table):
    """(grid, [file dict]) from the ESGF search: the OPeNDAP addresses of each file, the nodes in LB.NODES' order."""
    model, member = run.rsplit('_', 1)
    docs, offset = [], 0
    while True:
        q = dict(project='CMIP6', experiment_id='piControl', source_id=model, variant_label=member, variable_id=var, table_id=table,
                 type='File', distrib='true', limit=500, offset=offset, format='application/solr+json')
        if run not in LB.VERSION:
            q['latest'] = 'true'
        with urllib.request.urlopen(f'{LB.SEARCH}?{urllib.parse.urlencode(q)}', timeout=180) as r:
            resp = json.load(r)['response']
        docs += resp['docs']
        offset += len(resp['docs'])
        if not resp['docs'] or offset >= resp['numFound']:
            break
    if run in LB.VERSION:                                      # the version of the library's fields, not the latest
        docs = [d for d in docs if str(d.get('version')) == LB.VERSION[run]]
    grids = sorted({d['grid_label'][0] for d in docs})
    if not grids:
        raise SystemExit(f'{run}: no {table} {var} on ESGF')
    grid = 'gr' if 'gr' in grids else grids[0]
    by = {}
    for d in docs:
        if d['grid_label'][0] == grid and span(d['title']):
            by.setdefault(d['title'], []).append(d)
    rank = lambda d: LB.NODES.index(d['data_node']) if d['data_node'] in LB.NODES else len(LB.NODES)      # noqa: E731
    out = []
    for title in sorted(by, key=lambda t: span(t)):
        recs = sorted(by[title], key=rank)
        urls = [u.split('|')[0].removesuffix('.html') for d in recs for u in d.get('url', []) if u.endswith('OPENDAP')]
        out.append(dict(span=span(title), name=title, paths=urls, recs=[dict(title=d['title'], size=d['size'], checksum=d['checksum'], url=d['url'], data_node=d['data_node']) for d in recs]))
    return grid, out


def open_any(paths, tries=TRIES):
    """The first of the addresses that opens (a local path, or OPeNDAP addresses node by node)."""
    err = None
    for k in range(tries):
        for p in paths:
            try:
                return netCDF4.Dataset(p)
            except Exception as e:                            # noqa: BLE001
                err = e
        time.sleep(10 * (k + 1))
    raise RuntimeError(f'cannot open {paths[0]}: {err}')


def box_of(inside):
    rows, cols = np.where(inside.any(axis=1))[0], np.where(inside.any(axis=0))[0]
    return slice(int(rows[0]), int(rows[-1]) + 1), slice(int(cols[0]), int(cols[-1]) + 1)


def glade_area(run, grid, shape):
    model = run.rsplit('_', 1)[0]
    fs = sorted(glob.glob(f'{X.GLADE}/*/{model}/*/*/Ofx/areacello/{grid}/**/*.nc', recursive=True) +
                glob.glob(f'/glade/collections/cmip/CMIP6/*/*/{model}/*/*/Ofx/areacello/{grid}/**/*.nc', recursive=True))
    for f in sorted(fs, key=lambda f: 'piControl' not in f):
        try:
            with netCDF4.Dataset(f) as nc:
                if nc['areacello'].shape == shape:
                    return f, np.ma.filled(nc['areacello'][:].astype(np.float64), 0.0)
        except Exception:                                     # noqa: BLE001
            continue
    return None, None


def setup(run, files, var, grid):
    """How to read the box of a run and weigh its cells (d20.setup, generalized)."""
    with open_any(files[0]['paths']) as nc:
        v = nc[var]
        dims = v.dimensions
        S = dict(var=var, ndim=len(dims))
        if var == 'thetao':
            if len(dims) != 4:
                raise SystemExit(f'{run}: thetao has the dimensions {dims}')
            zv = nc[dims[1]]
            unit = getattr(zv, 'units', 'm')
            factor = {'m': 1.0, 'meters': 1.0, 'meter': 1.0, 'centimeters': 0.01, 'centimeter': 0.01, 'cm': 0.01}.get(unit)
            if factor is None:
                raise SystemExit(f'{run}: depth in {unit}')
            z = np.abs(np.array(zv[:], dtype=np.float64)) * factor
            if not np.all(np.diff(z) > 0):
                raise SystemExit(f'{run}: levels not from the surface down')
            nz = min(int(np.searchsorted(z, D.Z_MAX)) + 1, z.size)
            S.update(z=z[:nz], nz=nz)
        elif getattr(v, 'units', 'm') not in ('m', 'meters', 'meter'):
            raise SystemExit(f'{run}: t20d in {v.units}')
        latn = next(n for n in D.LAT_NAMES if n in nc.variables)
        lonn = next(n for n in D.LON_NAMES if n in nc.variables)
        lat = np.array(nc[latn][:], dtype=np.float64)
        lon = np.array(nc[lonn][:], dtype=np.float64) % 360.0
        (s, n), (w, e) = D.BOX
        if lat.ndim == 1:                                      # regular grid: the area of each cell inside the box
            wgt = X.box_weights(lat, lon, D.BOX)
            sel = box_of(wgt > 0)
            S.update(kind='regular', sel=sel, weights=wgt[sel], area='the area of each cell inside the box')
            return S
        inside = (lat >= s) & (lat <= n) & (lon >= w) & (lon <= e) & (np.abs(lat) <= 90)
        sel = box_of(inside)
        area, src = None, None
        if 'area' in nc.variables and nc['area'].shape == lat.shape:
            area, src = np.ma.filled(nc['area'][:].astype(np.float64), 0.0)[sel], 'the area variable of the files'
        if area is None:
            src, a = glade_area(run, grid, lat.shape)
            area = None if a is None else a[sel]
        if area is None:
            bl, bo = getattr(nc[latn], 'bounds', None), getattr(nc[lonn], 'bounds', None)
            if bl in nc.variables and bo in nc.variables and nc[bl].ndim == 3:
                lav = np.array(nc[bl][sel[0], sel[1], :], dtype=np.float64)
                lov = np.array(nc[bo][sel[0], sel[1], :], dtype=np.float64)
                shp = lav.shape[:2]
                area = D.polygon_area(lov.reshape(-1, lov.shape[-1]), lav.reshape(-1, lav.shape[-1]), lon[sel].reshape(-1)).reshape(shp)
                src = 'cells from their vertices'
        if area is None:                                       # the spacing of the cell centers
            dy = np.abs(np.gradient(lat, axis=0))
            dx = np.abs((np.gradient(lon, axis=1) + 180.0) % 360.0 - 180.0) * np.cos(np.deg2rad(lat))
            area, src = (dy * dx)[sel], 'the spacing of the cell centers'
        area = np.where(np.isfinite(area) & (np.abs(area) < 1e30), area, 0.0)        # land cells of an areacello: no weight
        if (area < 0).any() or (area[inside[sel]] > 0).mean() < 0.3:
            raise SystemExit(f'{run}: cell areas ({src}) negative, or positive in less than 30 % of the box')
        S.update(kind='curvilinear', sel=sel, weights=area * inside[sel], area=str(src))
        return S


def months_of(f, years, S):
    """One file, the years `years`: [(year, month, d20, share missing, share outcropped)]."""
    y0, m0, y1, m1 = f['span']
    out = []
    with open_any(f['paths']) as nc:
        v = nc[S['var']]
        v.set_auto_mask(False)
        fill = getattr(v, '_FillValue', getattr(v, 'missing_value', 1e20))
        nt = v.shape[0]
        if nt != 12 * (y1 - y0) + m1 - m0 + 1:
            raise RuntimeError(f'{f["name"]}: {nt} months, the name says {y0}-{m0:02d} to {y1}-{m1:02d}')
        warn = None
        try:
            tm = nc['time']
            d0 = netCDF4.num2date(tm[0], tm.units, getattr(tm, 'calendar', 'standard'))
            if (d0.year, d0.month) != (y0, m0):
                warn = f'{f["name"]}: first time stamp {d0}, read by its name'
        except Exception as e:                                # noqa: BLE001
            warn = f'{f["name"]}: time not read ({type(e).__name__}), read by its name'
        w = S['weights']
        remote = str(f['paths'][0]).startswith('http')
        step = max(1, min(12, int(REQUEST // (4 * np.prod(w.shape) * S.get('nz', 1))))) if remote else 12
        blocks = []
        for y in years:
            ta, tb = max(0, 12 * (y - y0) - (m0 - 1)), min(nt, 12 * (y - y0) - (m0 - 1) + 12)
            blocks += [(y, a, min(a + step, tb)) for a in range(ta, tb, step)]
        for y, ta, tb in blocks:
            if S['var'] == 'thetao':
                A = np.asarray(v[ta:tb, :S['nz'], S['sel'][0], S['sel'][1]], dtype=np.float64)
            else:
                A = np.asarray(v[ta:tb, S['sel'][0], S['sel'][1]], dtype=np.float64)
            A[(np.abs(A) > 1e4) | (A == fill)] = np.nan
            for k in range(tb - ta):
                month = (m0 - 1 + ta + k) % 12 + 1
                if S['var'] == 'thetao':
                    T = A[k]
                    if np.nanmax(T[0]) > 200:                  # kelvin
                        T = T - 273.15
                    d = D.isotherm_depth(T, S['z'])
                    ocean = np.isfinite(T[0]) & (w > 0)
                else:
                    d = A[k]
                    ocean = w > 0                              # the model's own field: every cell of the box
                ok = np.isfinite(d) & (w > 0)
                wsum = w[ocean].sum()
                out.append((y, month, float((d[ok] * w[ok]).sum() / w[ok].sum()), float(1.0 - w[ok].sum() / wsum), float(w[ok & (d == 0.0)].sum() / wsum)))
    return out, warn


def task(job):
    f, years, S = job
    err = None
    for k in range(TRIES):
        try:
            return months_of(f, years, S), None
        except Exception as e:                                # noqa: BLE001
            err = f'{type(e).__name__}: {str(e)[:200]}'
            time.sleep(15 * (k + 1))
    return None, (f, years, err)


def whole_file(job):
    """A file no OPeNDAP server gave: download it to scratch, read the years, delete it."""
    from ai_analogs import fetch_esgf as F
    F.NODES = LB.DOWNLOAD_NODES                                # whole files: the Globus endpoint first
    run, f, years, S = job
    folder = SCRATCH / run
    folder.mkdir(parents=True, exist_ok=True)
    path = F.fetch(f['name'], f['recs'], folder)
    try:
        local = dict(f, paths=[str(path)])
        if S is None:                                          # --source download: the grid from the file itself
            S = setup(run, [local], 'thetao', f['grid'])
        rows, warn = months_of(local, years, S)
        return rows, warn, {k: v for k, v in S.items() if k in ('kind', 'area', 'nz')} | dict(cells=int((S['weights'] > 0).sum()))
    finally:
        path.unlink(missing_ok=True)


def main(run, workers, source=None, tag=None, n_years=None):
    t0 = time.time()
    source = source or ('download' if run in LB.DOWNLOAD else LB.SOURCE[run])
    var, table = ('t20d', 'Emon') if source == 't20d' else ('thetao', 'Omon')
    lo, hi, _ = X.kept_years(run)
    if n_years:
        hi = min(hi, lo + n_years - 1)
    grid, files = glade_files(run, var, table) if source == 'glade' else esgf_files(run, var, table)
    files = [f for f in files if f['span'][2] >= lo and f['span'][0] <= hi]
    have = {}
    for f in files:
        for y in range(f['span'][0], f['span'][2] + 1):
            have[y] = f                                        # a year in two files: the later file
    lack = [y for y in range(lo, hi + 1) if y not in have]
    if lack:
        raise SystemExit(f'{run}: no {var} file ({source}) for the years {lack[0]}-{lack[-1]} ({len(lack)})')
    if any(not f['paths'] for f in files):
        raise SystemExit(f'{run}: {sum(not f["paths"] for f in files)} files without an OPeNDAP address')
    for f in files:
        f['grid'] = grid
    if source == 'download':                                  # nothing is asked of an OPeNDAP server: each file sets the grid up itself
        S = None
        print(f'{run}: {source} {table} {var} {grid}, kept years {lo}-{hi}, {len(files)} files', flush=True)
    else:
        S = setup(run, files, var, grid)
        print(f'{run}: {source} {table} {var} {grid}, kept years {lo}-{hi}, {len(files)} files; {S["kind"]} grid, '
              + (f'{S["nz"]} levels to {S["z"][-1]:.0f} m, ' if var == 'thetao' else '')
              + f'box of {S["weights"].shape} cells, {int((S["weights"] > 0).sum())} with weight; cell areas: {S["area"]}; first address {files[0]["paths"][0]}', flush=True)
    jobs = []
    for f in files:
        ys = [y for y in range(max(lo, f['span'][0]), min(hi, f['span'][2]) + 1) if have[y] is f]
        jobs += [(f, ys[k:k + CHUNK], S) for k in range(0, len(ys), CHUNK)]
    rows, failed, warned = [], [], set()
    n_down = 0
    if source == 'download':                                  # whole files, one stream each: download, read, delete
        by = {}
        for f, ys, _ in jobs:
            by.setdefault(f['name'], (f, []))[1].extend(ys)
        n_down, jobs = len(by), []
        print(f'  downloading {n_down} whole files to {SCRATCH / run} (read, then deleted), {min(workers, n_down)} at a time', flush=True)
        with Pool(min(workers, n_down)) as pool:
            for k, (res, warn, info) in enumerate(pool.imap_unordered(whole_file, [(run, f, ys, S) for f, ys in by.values()])):
                rows += res
                if warn:
                    warned.add(warn)
                if k == 0:
                    print(f'  grid: {info}', flush=True)
                    S = dict(area=info['area'])
                if (k + 1) % max(1, n_down // 10) == 0:
                    print(f'  {k + 1} of {n_down} files  [{time.time() - t0:.0f} s]', flush=True)
    with Pool(max(1, min(workers, len(jobs)))) as pool:
        for k, (res, bad) in enumerate(pool.imap_unordered(task, jobs)):
            if bad:
                failed.append(bad)
            else:
                rows += res[0]
                if res[1] and res[1] not in warned:
                    warned.add(res[1])
                    if len(warned) <= 3:
                        print('  WARNING', res[1], flush=True)
            if (k + 1) % max(1, len(jobs) // 10) == 0:
                print(f'  {k + 1} of {len(jobs)} tasks, {len(failed)} failed  [{time.time() - t0:.0f} s]', flush=True)
    if failed:
        print(f'  {len(failed)} tasks failed through OPeNDAP (first: {failed[0][2]})', flush=True)
        if source == 'glade':
            raise SystemExit(f'{run}: {len(failed)} tasks failed')
        by = {}
        for f, ys, _ in failed:
            by.setdefault(f['name'], (f, []))[1].extend(ys)
        if run in LB.NO_DOWNLOAD:
            raise SystemExit(f'{run}: {len(by)} files not read through OPeNDAP; whole files are not downloaded for this run (user: subset server side)')
        print(f'  downloading {len(by)} whole files to {SCRATCH / run} (read, then deleted)', flush=True)
        with Pool(min(workers, len(by))) as pool:
            for res, _warn, _info in pool.imap_unordered(whole_file, [(run, f, ys, S) for f, ys in by.values()]):
                rows += res
    rows.sort()
    a = np.array(rows)
    ny = hi - lo + 1
    if a.shape[0] != 12 * ny or not np.array_equal(a[:, 0], np.repeat(np.arange(lo, hi + 1), 12)) or not np.array_equal(a[:, 1], np.tile(np.arange(1, 13), ny)):
        raise SystemExit(f'{run}: {a.shape[0]} months made, {12 * ny} wanted')
    out = LB.OUT / ('d20' + (f'_{tag}' if tag else ''))
    out.mkdir(parents=True, exist_ok=True)
    fo = out / f'{run}.nc'
    with netCDF4.Dataset(fo, 'w') as nc:
        nc.title = f'{run} piControl: depth of the {D.T_ISO:.0f} C isotherm, mean over 5S-5N, 120E-80W, model years {lo}-{hi}'
        nc.source_kind = source
        nc.method = ("the model's own monthly depth of the 20 C isotherm (Emon t20d); area-weighted mean of the cells of the box that have a value" if var == 't20d' else
                     f'deepest level of the upper {D.Z_MAX:.0f} m at {D.T_ISO:.0f} C or warmer, linearly to the next level below; 0 where the surface is colder; '
                     'missing where no colder level lies below; area-weighted mean of the ocean cells with centers in the box')
        nc.source = files[0]['paths'][0]
        nc.grid = grid
        nc.cell_areas = S['area']
        nc.warnings = '; '.join(sorted(warned)[:3]) + (f' (and {len(warned) - 3} more files)' if len(warned) > 3 else '')
        nc.history = 'xro_validation/library_d20.py'
        nc.createDimension('time', a.shape[0])
        for name, col, kind, units in (('year', 0, 'i4', 'model year'), ('month', 1, 'i4', ''), ('d20', 2, 'f8', 'm'),
                                       ('share_missing', 3, 'f8', 'share of the box area without a value'),
                                       ('share_outcropped', 4, 'f8', 'share of the box area with depth 0')):
            v = nc.createVariable(name, kind, ('time',))
            v[:] = a[:, col]
            if units:
                v.units = units
    d = a[:, 2]
    print(f'{run}: {a.shape[0]} months -> {fo}\n  d20 mean {d.mean():.1f} m, sd {d.std():.1f} m, range {d.min():.1f} to {d.max():.1f}; box area missing {100 * a[:, 3].mean():.1f} % '
          f'(largest {100 * a[:, 3].max():.1f} %), depth 0 {100 * a[:, 4].mean():.2f} %; files with a time stamp unlike their name: {len(warned)}; '
          f'whole files downloaded: {n_down + len({f["name"] for f, _, _ in failed})}; {time.time() - t0:.0f} s on {workers} workers')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--source', choices=['glade', 'esgf', 't20d', 'download'], help='download: thetao from ESGF as whole files (read, then deleted) in place of OPeNDAP')
    ap.add_argument('--tag', help='the output goes to d20_<tag> (a check)')
    ap.add_argument('--years', type=int, help='only the first so many kept years (a test)')
    a = ap.parse_args()
    main(a.run, a.workers, a.source, a.tag, a.years)
