"""Step 5: every October of the 42 control runs: the size of the start and the winter values that followed
(Figure 1 (c); the count of similar starts quoted with Figure 2)."""
import numpy as np
import xarray as xr

from enso2026 import settings as S
from enso2026 import winter

rows = [winter.october_starts(m) for m in S.EXPANDED]
ds = xr.Dataset(
    data_vars=dict(
        model_index=(('start',), np.concatenate([np.full(r['start_index'].size, i, dtype=np.int32) for i, r in enumerate(rows)]),
                     {'long_name': 'position of the run in the coordinate model'}),
        start_index=(('start',), np.concatenate([r['start_index'] for r in rows]), {'long_name': 'month of the start on the time axis of the run (0 = first January)'}),
        start_nino34=(('start',), np.concatenate([r['start_nino34'] for r in rows]), {'long_name': 'monthly Nino3.4 of the run in the start month', 'units': 'K'}),
        start_z=(('start',), np.concatenate([r['start_z'] for r in rows]), {'long_name': 'start_nino34 in standard deviations of the run for that calendar month'}),
        truth_peak=(('start', 'winter'), np.concatenate([r['truth_peak'] for r in rows]),
                    {'long_name': f'{S.WINTER_SEASON} mean of Nino3.4 in the winters after the start; winter 0 begins with the start', 'units': 'K'})),
    coords=dict(model=list(S.EXPANDED), winter=np.arange(S.N_WINTER)),
    attrs=dict(month=S.START_MONTH, description='Every start of the start month in the control runs of the forecast library that leaves 63 months after it'))
S.MODEL_STARTS.parent.mkdir(parents=True, exist_ok=True)
ds.to_netcdf(S.MODEL_STARTS)
print(f'{ds.sizes["start"]} starts of {ds.sizes["model"]} runs; of {S.STRONG_SD:g} sd or more: {int((ds.start_z.values >= S.STRONG_SD).sum())}; wrote {S.MODEL_STARTS}')
