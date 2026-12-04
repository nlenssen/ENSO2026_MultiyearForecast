"""Step 7: the observation-trained CSLIM: the 2026 forecast (fixed baseline, moved to 1991-2020; 100,000 members, made
by NCPUS workers), forecasts of every October start on the sliding baseline, and the cross-validated forecasts of the
October starts of the training years (1,000 members each)."""
from enso2026 import cslim_obs
from enso2026 import settings as S

S.CSLIM_DIR.mkdir(parents=True, exist_ok=True)
members = ('nino34_member', 'nino34_member_monthly')
for path, ds in ((S.CSLIM_FORECAST, cslim_obs.forecasts('fixed', [S.START_YEAR], reference=S.REFERENCE_CLIM, blocks=S.CSLIM_BLOCKS_2026)),
                 (S.CSLIM_FORECAST_SLIDING, cslim_obs.forecasts('sliding', list(range(S.FIRST_YEAR, S.START_YEAR + 1))))):
    ds.to_netcdf(path, encoding={v: {'zlib': True, 'complevel': 1} for v in members})
    print(f'wrote {path}')
cslim_obs.crossval().to_netcdf(S.CSLIM_CROSSVAL)
print(f'wrote {S.CSLIM_CROSSVAL}')
