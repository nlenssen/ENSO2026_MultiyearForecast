"""The vendored XRO against the forecast file T. Xu supplied: trained on the supplied index file (1979-2022) and
run from each of its starts with the file's settings (1,000 members, red noise, seed 1000), it must give the file's
Nino3.4 to rounding (values within 50 K: the file holds a few runaway members).
    python -m pytest tests/test_xro_supplied.py      or, without pytest:   python tests/test_xro_supplied.py
"""
import numpy as np
import xarray as xr

from enso2026 import settings as S
from enso2026 import xro_forecasts as XF

try:
    import pytest
except ImportError:                                          # run as a script (the npl environment has no pytest)
    pytest = None

if pytest is not None:
    pytestmark = pytest.mark.skipif(not S.XRO_SUPPLIED_FORECAST.exists(), reason='no supplied XRO forecast file')


def test_supplied_forecast():
    sup = xr.open_dataset(S.XRO_SUPPLIED_FORECAST).load()
    inp = xr.open_dataset(S.XRO_INDICES_FILE).load().drop_vars('month', errors='ignore')[S.XRO_NAMES]
    model, fit = XF.fit_xro(inp.sel(time=XF._train_slice()))
    out = model.reforecast(fit_ds=fit, init_ds=inp.sel(time=sup.init.values), n_month=int(sup.lead.values[-1]),
                           ncopy=sup.sizes['member'], seed=S.XRO_SEED, noise_type='red')
    a = sup.Nino34.transpose('init', 'member', 'lead').values.astype(np.float64)
    b = out.Nino34.transpose('init', 'member', 'lead').values.astype(np.float64)
    ok = np.isfinite(a) & np.isfinite(b) & (np.abs(a) < 50)
    d = float(np.abs(a - b)[ok].max())
    print(f'{sup.sizes["init"]} starts, {sup.sizes["member"]} members: largest difference in Nino3.4 {d:.1e} K; values compared {ok.mean():.4%}')
    assert d < 1e-9
    assert np.array_equal(np.isfinite(a), np.isfinite(b))


if __name__ == '__main__':
    test_supplied_forecast()
    print('PASS  test_supplied_forecast')
