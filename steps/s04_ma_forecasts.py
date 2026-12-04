"""Step 4: model-analog forecasts from the observed state of every October, 1958 to 2026, in the 42 library runs."""
from enso2026 import analogs
from enso2026 import settings as S

ds = analogs.forecast_observed(list(range(S.FIRST_YEAR, S.START_YEAR + 1)))
S.MA_FORECAST.parent.mkdir(parents=True, exist_ok=True)
ds.to_netcdf(S.MA_FORECAST)
print(f'wrote {S.MA_FORECAST}')
