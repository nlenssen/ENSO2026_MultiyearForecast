"""Numerics on the 2x2 grid: box weights, normalization, Nino3.4, analog ranking, conservative regridding.

The analog search follows Lenssen et al. (2024) and Ding et al. (2018); docs/METHODS.md lists where it departs
from the code of the 2024 paper (the Nino3.4 box, the weight of missing cells in the normalization).
"""
import numpy as np

from . import settings as S

BOX = (slice(S.LAT_SEL[0], S.LAT_SEL[-1] + 1), slice(S.LON_SEL[0], S.LON_SEL[-1] + 1))      # the Indo-Pacific box on the 2x2 grid


# --------------------------------------------------------------------------------------------------
# Weights, sigma, Nino3.4
# --------------------------------------------------------------------------------------------------
def box_weights(mask_box):
    """cos(lat) weights on the Indo-Pacific box, times a 1/NaN mask, normalized to sum to 1."""
    w = np.cos(np.deg2rad(S.BOX_LAT))[:, None] * np.ones(S.BOX_LON.size)[None, :] * mask_box
    return w / np.nansum(w)


def pooled_sigma(box, mask_box):
    """Area-weighted standard deviation pooled over the box and all time steps: one number per field, and
    dividing by it gives the field unit variance.

    box: (time, lat, lon).  Cells inside the mask that are missing in the field are left out, weight included
    (the weighted standard deviation of the cells that exist).
    """
    w = np.nan_to_num(box_weights(mask_box))
    sw = swx = swxx = 0.0
    for t0 in range(0, box.shape[0], 2400):                 # in pieces, the long libraries are big
        x = np.asarray(box[t0:t0 + 2400], dtype=np.float64)
        ok = np.isfinite(x) & (w > 0)[None]
        x = np.where(ok, x, 0.0)
        wk = np.where(ok, w[None], 0.0)
        sw += wk.sum()
        swx += (wk * x).sum()
        swxx += (wk * x * x).sum()
    mu = swx / sw
    return float(np.sqrt(swxx / sw - mu * mu))


def nino34_cells():
    """(lat positions, lon positions, weights) of the Nino3.4 cells inside the Indo-Pacific box: the standard box
    5S-5N, 170W-120W, each 2x2 cell weighted by its area inside the box, so the rows centered on 5S and 5N count
    for their inner half."""
    lat_edges = np.sin(np.deg2rad(np.append(S.BOX_LAT - 1.0, S.BOX_LAT[-1] + 1.0)))
    lon_edges = np.append(S.BOX_LON - 1.0, S.BOX_LON[-1] + 1.0)
    wlat = _overlap(lat_edges, np.sin(np.deg2rad(np.array(S.NINO34_LAT))))[0]
    wlon = _overlap(lon_edges, np.array(S.NINO34_LON))[0]
    la, lo = np.where(wlat > 0)[0], np.where(wlon > 0)[0]
    return la, lo, wlat[la][:, None] * wlon[lo][None, :]


def nino34_from_box(box):
    """Monthly Nino3.4 from Indo-Pacific box fields (time, lat, lon) or (lat, lon); see nino34_cells."""
    la, lo, w = nino34_cells()
    sub = np.asarray(box, dtype=np.float64)[..., la[:, None], lo[None, :]]
    w = np.broadcast_to(w, sub.shape)
    ok = np.isfinite(sub)
    return np.where(ok, sub * w, 0.0).sum(axis=(-2, -1)) / np.where(ok, w, 0.0).sum(axis=(-2, -1))


def seasonal_mean(x):
    """Centered 3-month mean along the last axis, NaN at the two ends and next to missing months.
    The Nino3.4 of the paper is this."""
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.shape, np.nan)
    out[..., 1:-1] = (x[..., :-2] + x[..., 1:-1] + x[..., 2:]) / 3.0
    return out


# --------------------------------------------------------------------------------------------------
# Analog search
# --------------------------------------------------------------------------------------------------
def candidate_indices(nt, month, n_lead):
    """Time indices (0-based) of calendar month `month` (1-12) in a control run of nt months that leave room for
    n_lead leads after them: n_lead + 1 months, since the 3-month mean at the last lead needs the month after it.
    Every run starts in January."""
    idx = np.arange(month - 1, nt, 12)
    return idx[idx < nt - n_lead - 1]


def analog_distance(target, sigma_target, lib, sigma_lib, weights):
    """Distance between one target state and every library state, summed over the fields.

    target: {field: (lat, lon)} on the box, already multiplied by the library mask (NaN = not used)
    lib:    {field: (n, lat, lon)} library states of the same calendar month
    sigma_*: {field: float};  weights: (lat, lon) from box_weights(library mask)
    Cells missing in either the target or the library drop out of the sum.
    """
    err = 0.0
    for f in target:
        d = target[f][None].astype(np.float64) / sigma_target[f] - lib[f].astype(np.float64) / sigma_lib[f]
        err = err + np.nansum(weights[None] * d * d, axis=(1, 2))
    return err


def rank_analogs(err, n_keep):
    """Positions of the n_keep smallest distances, best first."""
    order = np.argsort(err, kind='stable')[:n_keep]
    return order, err[order]


def trajectories(series, idx, n_back, n_lead):
    """series[i - n_back : i + n_lead + 1] for every i in idx, NaN where the window leaves the record."""
    out = np.full((len(idx), n_back + n_lead + 1), np.nan)
    n = series.size
    for k, i in enumerate(idx):
        lo, hi = i - n_back, i + n_lead + 1
        a, b = max(lo, 0), min(hi, n)
        out[k, a - lo:b - lo] = series[a:b]
    return out


# --------------------------------------------------------------------------------------------------
# Conservative regridding from a regular lat-lon grid
# --------------------------------------------------------------------------------------------------
def _edges(centers, lo=None, hi=None):
    c = np.asarray(centers, dtype=np.float64)
    mid = 0.5 * (c[1:] + c[:-1])
    e = np.concatenate([[c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]])
    if lo is not None:
        e = np.clip(e, lo, hi)
    return e


def _overlap(src_edges, dst_edges):
    """W[i_dst, j_src] = length of the overlap of the two intervals."""
    lo = np.maximum(dst_edges[:-1, None], src_edges[None, :-1])
    hi = np.minimum(dst_edges[1:, None], src_edges[None, 1:])
    return np.clip(hi - lo, 0.0, None)


def regrid_to_2x2(field, src_lat, src_lon):
    """Area-conservative remap of (time, lat, lon) data to the 2x2 grid, normalized by the valid source area in
    each target cell (a target cell is filled if any source cell is valid, as cdo remapcon does).
    src_lat must be ascending and src_lon in 0-360.
    """
    src_lat = np.asarray(src_lat, dtype=np.float64)
    src_lon = np.asarray(src_lon, dtype=np.float64)
    if np.any(np.diff(src_lat) <= 0) or np.any(np.diff(src_lon) <= 0):
        raise ValueError('source lat/lon must be ascending')
    wlat = _overlap(np.sin(np.deg2rad(_edges(src_lat, -90.0, 90.0))),
                    np.sin(np.deg2rad(np.arange(-90.0, 91.0, 2.0))))
    se = _edges(src_lon)
    de = np.arange(0.0, 361.0, 2.0)
    wlon = sum(_overlap(se + s, de) for s in (-360.0, 0.0, 360.0))     # periodic in longitude
    out = np.empty((field.shape[0], S.LAT.size, S.LON.size), dtype=np.float32)
    for t in range(field.shape[0]):
        f = np.asarray(field[t], dtype=np.float64)
        ok = np.isfinite(f)
        num = wlat @ np.where(ok, f, 0.0) @ wlon.T
        den = wlat @ ok.astype(np.float64) @ wlon.T
        with np.errstate(invalid='ignore', divide='ignore'):
            out[t] = np.where(den > 0, num / den, np.nan)
    return out
