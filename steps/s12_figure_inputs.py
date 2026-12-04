"""Step 12: the figure inputs, a mechanical reduction of the products of the earlier steps to what the two figure
scripts read (docs/DATA_BUNDLE.md).  This folder is the deposited data bundle.

    observed_nino34.nc          ERSSTv5: the monthly Nino3.4 of the whole record (not an anomaly), and the monthly values
                                and 3-month means around every October start as anomalies from the 30 years before each year
    oras5_nino34.nc             ORAS5: the monthly Nino3.4 of the whole record (not an anomaly)
    model_october_starts.nc     every October of the 42 control runs: size of the start, the winter values that followed
    ma_forecasts.nc             model analogs: the Nino3.4 of the 15 best analogs of each library, every October start
    cslim_forecast_2026.nc      the CSLIM forecast of 2026 (fixed baseline, from 1991-2020): the 3-month means of its members
    cslim_crossval.nc           the cross-validated CSLIM forecasts of the October starts of the training years
    cslim_after_training.nc     the CSLIM forecasts of the October starts after the training years (sliding baseline)
    xro_forecast_2026.nc        the XRO forecast of 2026: Nino3.4 of its 1,000 members
    xro_hindcasts.nc            the XRO hindcasts of the strong observed starts
    cross_model_scores.json     the cross-model scores of Figure 2 (c)
    and, unchanged, the files of K. Toride (AI-optimized analogs) and of the NMME
"""
import shutil

import netCDF4
import numpy as np
import xarray as xr

from enso2026 import settings as S

S.FIGURE_INPUTS.mkdir(parents=True, exist_ok=True)

with netCDF4.Dataset(S.OBS_DIR / 'ERSSTv5.nc') as nc, xr.open_dataset(S.MA_FORECAST) as ma:
    xr.Dataset(
        data_vars=dict(
            n34_year=(('n34_time',), np.array(nc['n34_year'][:])), n34_month=(('n34_time',), np.array(nc['n34_month'][:])),
            nino34_raw=(('n34_time',), np.array(nc['nino34_raw'][:], dtype=np.float64), {'units': 'degC', 'long_name': nc['nino34_raw'].long_name}),
            nino34_obs=ma.nino34_obs, nino34_obs_monthly=ma.nino34_obs_monthly),
        attrs=dict(source=nc.source, description='Observed Nino3.4 (ERSSTv5, 5S-5N, 170W-120W on the 2x2 grid); event = year of an October start, '
                   'lead = months from that October to the month (to the center of a 3-month mean)')).to_netcdf(S.FI_OBSERVED)
    k = int(ma.attrs['ensemble_size'])
    xr.Dataset(dict(nino34_analog=ma.nino34_analog.isel(rank=slice(0, k))),
               attrs=dict(ma.attrs, description=f'Model-analog forecasts of Nino3.4: the {k} best analogs of each library (rank 1 = closest); '
                          'event = start year, lead = months from the start month to the center of the 3-month mean')).to_netcdf(S.FI_MA)

with xr.open_dataset(S.CSLIM_CROSSVAL) as cv:
    xr.Dataset(dict(winter_member=cv.winter_member), attrs=cv.attrs).to_netcdf(S.FI_CSLIM_CROSSVAL)
with xr.open_dataset(S.CSLIM_FORECAST_SLIDING) as fc:
    last = int(fc.attrs['train_years'].split('-')[1])
    xr.Dataset(dict(nino34_member=fc.nino34_member.sel(event=fc.event.values[fc.event.values > last])), attrs=fc.attrs).to_netcdf(S.FI_CSLIM_AFTER)
with xr.open_dataset(S.CSLIM_FORECAST) as fc:                # without the monthly values of the members, which no figure reads
    keep = ['nino34_member', 'nino34_mean', 'nino34_obs', 'nino34_obs_monthly', 'start_from_pcs', 'resid_sd', 'reference_offset']
    fc[keep].to_netcdf(S.FI_CSLIM_2026, encoding={'nino34_member': {'zlib': True, 'complevel': 1}})
with xr.open_dataset(S.XRO_FORECAST) as fc:
    xr.Dataset(dict(Nino34=fc.Nino34), attrs=fc.attrs).to_netcdf(S.FI_XRO_2026)

for src, dst in ((S.MODEL_STARTS, S.FI_MODEL_STARTS), (S.ORAS5_NINO34, S.FI_ORAS5_NINO34),
                 (S.XRO_HINDCAST, S.FI_XRO_HINDCAST), (S.CROSS_SCORES, S.FI_SCORES),
                 (S.AI_FILE, S.FI_AI), (S.AI_FILE_FIRST, S.FI_AI_FIRST), (S.NMME_FILE, S.FI_NMME)):
    shutil.copyfile(src, dst)
print('wrote ' + ', '.join(f'{f.name} ({f.stat().st_size / 1e6:.1f} MB)' for f in sorted(S.FIGURE_INPUTS.iterdir())))
