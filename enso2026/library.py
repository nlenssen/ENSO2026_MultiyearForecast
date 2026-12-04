"""The control runs as the methods read them: LIBRARY_DIR/<name>.nc per run, cut from the global 2x2 anomaly files
(inputs/start_files.csv; record/ holds the scripts that made those).

    tos_box, zos_box (time, lat, lon)   tropical Indo-Pacific box (30S-30N, 30E-80W), times the run's ocean mask
    nino34 (time)                       monthly Nino3.4 from tos, 5S-5N
    mask_box (lat, lon)                 1 / NaN, from the first tos time step
    attributes sigma_tos, sigma_zos     pooled standard deviations of the box, the normalization of the analog search

Two sets:
    build_expanded(model)   the 42 runs of the forecast library (settings.EXPANDED), each file as it is
    build_toride(run)       the 33 library and 8 validation runs of the cross-model test, each cut to the years
                            Toride's library holds and made anomalies from the mean of each calendar month over
                            those years.  His library is a run's years 16 to 15 + N (N: the years of his table;
                            his centered 31-year running climatology costs 15 years at each end, and of longer runs
                            he has the first N).  The copy of CIESM here starts in his year 151, so his years 151 to
                            484 are here (334 of his 469).
"""
import netCDF4
import numpy as np

from . import grid, inputs
from . import settings as S

TABLE = {S.run_name(m, v): n for m, v, n in S.TORIDE_LIBRARY + S.TORIDE_VALIDATION}        # run -> years in Toride's table


def read_boxes(files):
    """The Indo-Pacific box of the anomaly files {field: path} times the ocean mask, and the mask."""
    boxes = {}
    for f in S.FIELDS:
        with netCDF4.Dataset(files[f]) as nc:
            if not (np.allclose(nc['lon'][:], S.LON) and np.allclose(nc['lat'][:], S.LAT)):
                raise ValueError(f'{files[f]}: not on the 2x2 grid')
            v = nc[f'{f}_anom']
            nt = v.shape[0]
            if f == 'tos':
                mask_box = np.where(np.ma.filled(v[(0,) + grid.BOX].astype(np.float64), np.nan) < 1e30, 1.0, np.nan)
            box = np.empty((nt, S.BOX_LAT.size, S.BOX_LON.size), dtype=np.float32)
            for t0 in range(0, nt, 1200):
                part = np.ma.filled(v[(slice(t0, t0 + 1200),) + grid.BOX], np.nan).astype(np.float32)
                part[part > 1e30] = np.nan
                box[t0:t0 + part.shape[0]] = part
        boxes[f] = box * mask_box.astype(np.float32)
    return boxes, mask_box


def write(name, boxes, mask_box, source):
    """LIBRARY_DIR/<name>.nc from the box fields (time, lat, lon) of both variables; returns a line for the log."""
    if boxes['tos'].shape != boxes['zos'].shape:
        raise ValueError(f'{name}: tos and zos lengths differ')
    nt = boxes['tos'].shape[0]
    if nt % 12:
        raise ValueError(f'{name}: {nt} months is not a whole number of years')
    sigma = {f: grid.pooled_sigma(boxes[f], mask_box) for f in S.FIELDS}
    nino34 = grid.nino34_from_box(boxes['tos'])

    S.LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    out = S.LIBRARY_DIR / f'{name}.nc'
    tmp = out.with_suffix('.tmp.nc')
    with netCDF4.Dataset(tmp, 'w') as nc:
        nc.createDimension('time', nt)
        nc.createDimension('lat', S.BOX_LAT.size)
        nc.createDimension('lon', S.BOX_LON.size)
        nc.createVariable('lat', 'f8', ('lat',))[:] = S.BOX_LAT
        nc.createVariable('lon', 'f8', ('lon',))[:] = S.BOX_LON
        tv = nc.createVariable('time', 'i4', ('time',))
        tv[:] = np.arange(nt)
        tv.long_name = 'months from the start of the run as kept (0 = first January)'
        for f in S.FIELDS:
            v = nc.createVariable(f'{f}_box', 'f4', ('time', 'lat', 'lon'), fill_value=np.float32(1e32))
            v[:] = np.where(np.isfinite(boxes[f]), boxes[f], np.float32(1e32))
            v.long_name = f'{f} anomaly on the tropical Indo-Pacific box, times the ocean mask'
        nv = nc.createVariable('nino34', 'f8', ('time',))
        nv[:] = nino34
        nv.long_name = 'monthly Nino3.4 tos anomaly (5S-5N, 170W-120W, edge rows half weight)'
        mv = nc.createVariable('mask_box', 'f4', ('lat', 'lon'), fill_value=np.float32(1e32))
        mv[:] = np.where(np.isfinite(mask_box), 1.0, np.float32(1e32))
        nc.model = name
        nc.sigma_tos = sigma['tos']
        nc.sigma_zos = sigma['zos']
        nc.source = source
    tmp.replace(out)
    return f'{name:28s} nt={nt:6d} ({nt // 12} yr)  sigma tos={sigma["tos"]:.6f} zos={sigma["zos"]:.6f}  nino34 sd={nino34.std():.3f}'


def build_expanded(model):
    files = {f: inputs.start_file('expanded', model, f) for f in S.FIELDS}
    boxes, mask_box = read_boxes(files)
    return write(model, boxes, mask_box, str(files['tos'].parent))


def window(run, years_here):
    """[a, b): the years of the file here that Toride's library holds."""
    first = S.TORIDE_FIRST_YEAR_OF_COPY.get(run, 1)
    return max(0, S.TORIDE_TRIM + 1 - first), min(years_here, S.TORIDE_TRIM + TABLE[run] - first + 1)


def build_toride(run):
    group = 'toride_validation' if run in S.VALIDATION_RUNS else 'toride_library'
    files = {f: inputs.start_file(group, run, f) for f in S.FIELDS}
    boxes, mask_box = read_boxes(files)
    years_here = boxes['tos'].shape[0] // 12
    a, b = window(run, years_here)
    for f in S.FIELDS:
        x = boxes[f][12 * a:12 * b]
        x = x.reshape((b - a, 12) + x.shape[1:])
        boxes[f] = (x - x.mean(axis=0, keepdims=True)).reshape((-1,) + x.shape[2:]).astype(np.float32)
    line = write(run, boxes, mask_box, f'{files["tos"].parent}: years {a + 1} to {b} of the file ({b - a} of his {TABLE[run]}), anomalies from their own climatology')
    return f'{line}   file years {a + 1}-{b} of {years_here}'
