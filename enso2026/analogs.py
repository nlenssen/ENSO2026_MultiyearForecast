"""Model-analog (MA) forecasts of Nino3.4 (Ding et al. 2018; Lenssen et al. 2024).

For a start state and a library run: rank all states of the run in the same calendar month by their normalized
SST + sea-level distance to the start state on the tropical Indo-Pacific, keep the best ANALOG_SIZE, and follow
the Nino3.4 of each from MONTHS_BACK months before to MONTHS_AHEAD months after.  The forecast ensemble is the
first ENSEMBLE_SIZE analogs of each run.  The search uses monthly fields, each divided by its own pooled standard
deviation (observations by theirs, a run by its own), with the run's ocean mask and cos(latitude) weights.
Nino3.4 is the centered 3-month mean of the monthly index; the monthly index is stored next to it.
"""
import netCDF4
import numpy as np
import xarray as xr

from . import grid, obs
from . import settings as S


def forecast_observed(years, models=S.EXPANDED):
    """Analogs of the observed state of the start month in each of `years`, in every library run: the dataset that
    step s04 writes (event = start year, lead = months from the start month; for the 3-month means, the center month)."""
    month, n_back, n_lead = S.START_MONTH, S.MONTHS_BACK, S.MONTHS_AHEAD
    # ---------------- observed start states and Nino3.4 ----------------
    o = {f: obs.load(f) for f in S.FIELDS}
    n34_obs = grid.nino34_from_box(o['tos']['box'])
    events = []
    for y in years:
        ev = dict(year=y, target={}, sigma={})
        for f in S.FIELDS:
            ev['target'][f] = o[f]['box'][obs.time_index(o[f], y, month)].astype(np.float64)
            ev['sigma'][f] = o[f]['sigma']
        t0 = [obs.time_index(o['tos'], y, month)]
        ev['nino34_obs'] = grid.trajectories(grid.seasonal_mean(n34_obs), t0, n_back, n_lead)[0]
        ev['nino34_obs_monthly'] = grid.trajectories(n34_obs, t0, n_back, n_lead)[0]
        events.append(ev)
    ne, nm, nl = len(events), len(models), n_back + n_lead + 1

    idx = np.full((ne, nm, S.ANALOG_SIZE), -1, dtype=np.int32)
    dist = np.full((ne, nm, S.ANALOG_SIZE), np.nan)
    traj = np.full((ne, nm, S.ANALOG_SIZE, nl), np.nan, dtype=np.float32)
    traj_m = np.full((ne, nm, S.ANALOG_SIZE, nl), np.nan, dtype=np.float32)
    sig_lib = np.full((nm, len(S.FIELDS)), np.nan)
    n34_sd = np.full(nm, np.nan)
    n_cand = np.zeros(nm, dtype=np.int32)

    # ---------------- analog search, one library run at a time ----------------
    for j, model in enumerate(models):
        with netCDF4.Dataset(S.LIBRARY_DIR / f'{model}.nc') as nc:
            nt = nc.dimensions['time'].size
            cand = grid.candidate_indices(nt, month, n_lead)
            sl = slice(int(cand[0]), int(cand[-1]) + 1, 12)
            lib = {f: np.ma.filled(nc[f'{f}_box'][sl], np.nan) for f in S.FIELDS}
            mask = np.ma.filled(nc['mask_box'][:].astype(np.float64), np.nan)
            n34 = np.array(nc['nino34'][:])
            sigma_lib = {f: float(nc.getncattr(f'sigma_{f}')) for f in S.FIELDS}
        for f in S.FIELDS:
            lib[f][lib[f] > 1e30] = np.nan
        mask[mask > 1e30] = np.nan
        weights = grid.box_weights(mask)
        sig_lib[j] = [sigma_lib[f] for f in S.FIELDS]
        n34_season = grid.seasonal_mean(n34)
        n34_sd[j] = np.nanstd(n34_season[month - 1::12])
        n_cand[j] = cand.size
        for i, ev in enumerate(events):
            target = {f: ev['target'][f] * mask for f in S.FIELDS}
            err = grid.analog_distance(target, ev['sigma'], lib, sigma_lib, weights)
            order, d = grid.rank_analogs(err, S.ANALOG_SIZE)
            idx[i, j] = cand[order]
            dist[i, j] = d
            traj[i, j] = grid.trajectories(n34_season, cand[order], n_back, n_lead)
            traj_m[i, j] = grid.trajectories(n34, cand[order], n_back, n_lead)
        print(f'{model:20s} {cand.size:5d} candidate states', flush=True)

    return xr.Dataset(
        data_vars=dict(
            nino34_analog=(('event', 'model', 'rank', 'lead'), traj,
                           {'long_name': 'Nino3.4 of each analog, centered 3-month mean, library-model anomaly', 'units': 'K'}),
            nino34_analog_monthly=(('event', 'model', 'rank', 'lead'), traj_m,
                                   {'long_name': 'monthly Nino3.4 of each analog, library-model anomaly', 'units': 'K'}),
            analog_index=(('event', 'model', 'rank'), idx, {'long_name': '0-based month index of the analog in the library file'}),
            analog_distance=(('event', 'model', 'rank'), dist, {'long_name': 'normalized SST + sea-level distance'}),
            nino34_obs=(('event', 'lead'), np.array([e['nino34_obs'] for e in events]),
                        {'long_name': 'observed Nino3.4 (ERSSTv5), centered 3-month mean, anomaly from the 30 years before each year', 'units': 'K'}),
            nino34_obs_monthly=(('event', 'lead'), np.array([e['nino34_obs_monthly'] for e in events]),
                                {'long_name': 'observed monthly Nino3.4', 'units': 'K'}),
            obs_set=(('event',), np.array([S.OBS_SET_NAME for e in events])),
            sigma_obs=(('event', 'field'), np.array([[e['sigma'][f] for f in S.FIELDS] for e in events])),
            sigma_library=(('model', 'field'), sig_lib),
            nino34_sd_library=(('model',), n34_sd,
                               {'long_name': 'library Nino3.4 (3-month mean) standard deviation in the start month'}),
            n_candidates=(('model',), n_cand),
        ),
        coords=dict(event=[e['year'] for e in events], model=list(models), rank=np.arange(1, S.ANALOG_SIZE + 1),
                    lead=np.arange(-n_back, n_lead + 1), field=list(S.FIELDS)),
        attrs=dict(init_month=month, ensemble_size=S.ENSEMBLE_SIZE, anomalies_from='the 30 years before the start',
                   description='Model-analog forecasts of Nino3.4; event = start year, lead = months from the start month (for the '
                               '3-month means: the center month); forecast ensemble = ranks 1..ensemble_size'))
