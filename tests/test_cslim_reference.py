"""The CSLIM code against the operators Vimont et al. (2026) published (Zenodo: Vimont, Zweifel and Vizcarra 2026).

The published folder is not part of this repository: set VIMONT_CSLIM to the folder that holds state_vector_data.nc and
LIM_CSLIM_operators.nc.  The operators built here from the published state vector must equal the published ones to
rounding.  MATLAB writes arrays in column order, so every array is read with its dimensions reversed.
    python -m pytest tests/test_cslim_reference.py      or, without pytest:   python tests/test_cslim_reference.py
"""
import os
from pathlib import Path

import netCDF4
import numpy as np

from enso2026 import cslim

try:
    import pytest
except ImportError:                                          # run as a script (the npl environment has no pytest)
    pytest = None

SRC = Path(os.environ.get('VIMONT_CSLIM', '/glade/u/home/lenssen/ModelAnalogENSO/CSLIMCode_Vimont2026'))
if pytest is not None:
    pytestmark = pytest.mark.skipif(not (SRC / 'LIM_CSLIM_operators.nc').exists(), reason=f'no published CSLIM files in {SRC}')


def rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def _published():
    with netCDF4.Dataset(SRC / 'state_vector_data.nc') as nc:
        sst = np.array(nc['pcs_sst'][:], dtype=np.float64).T
        ssh = np.array(nc['pcs_ssh'][:], dtype=np.float64).T
        scale = np.array(nc['scaling'][:], dtype=np.float64)
    with netCDF4.Dataset(SRC / 'LIM_CSLIM_operators.nc') as nc:
        ops = dict(G_LIM=np.array(nc['G_LIM'][:], dtype=np.float64).T, Q_LIM=np.array(nc['Q_LIM'][:], dtype=np.float64).T,
                   G_CSLIM=np.transpose(np.array(nc['G_CSLIM'][:], dtype=np.float64), (2, 1, 0)),
                   Q_CSLIM_SPD=np.transpose(np.array(nc['Q_CSLIM_SPD'][:], dtype=np.float64), (2, 1, 0)))
    return np.hstack([sst / scale[0], ssh / scale[1]]), ops


if pytest is not None:
    published = pytest.fixture(scope='module')(_published)


def test_stationary_lim(published):
    """The script's stationary LIM (3-month lag; C0 over ntime - 1, the lagged covariance over ntime - lag)."""
    x, pub = published
    lag, nt = 3, x.shape[0]
    c0 = x.T @ x / (nt - 1)
    g = (x[lag:].T @ x[:-lag] / (nt - lag)) @ np.linalg.inv(c0)
    b = cslim.real_logm(g) / lag
    assert rel(g, pub['G_LIM']) < 1e-9
    assert rel(-b @ c0 - c0 @ b.T, pub['Q_LIM']) < 1e-9


def test_cslim(published):
    x, pub = published
    ops = cslim.build_cslim(x, matlab_exact=True)
    assert rel(ops['G'], pub['G_CSLIM']) < 1e-9
    assert rel(ops['Q'], pub['Q_CSLIM_SPD']) < 1e-7


def test_closed_form_noise(published):
    """The closed-form noise ensemble and the 3-hour integration of eqs. 6-7 have the same variance to sampling error."""
    x, _ = published
    ops = cslim.build_cslim(x, matlab_exact=True)
    step = np.stack([cslim.step_noise(ops['B'][m], ops['Q'][m]) for m in range(12)])
    a = cslim.noise_ensemble_exact(ops['G'], step, 10, 12, 4000, np.random.default_rng(1))[:, -1]
    b = cslim.noise_ensemble(ops['B'], ops['Q'], 10, 12, 4000, np.random.default_rng(2))[:, -1]
    assert np.allclose(a.var(axis=0), b.var(axis=0), rtol=0.1)


if __name__ == '__main__':
    data = _published()
    for test in (test_stationary_lim, test_cslim, test_closed_form_noise):
        test(data)
        print(f'PASS  {test.__name__}')
