"""Numerics of the cyclostationary linear inverse model (CSLIM): no paths, no data.

A Python port of LIM_CSLIM_construction.m and nearestSPD.m (Vimont, Zweifel and Vizcarra 2026, Zenodo, released under
CC BY 4.0; the CSLIM of Vimont et al. 2026), plus the parts of the paper that the published code does not contain: the stochastic
integration (eqs. 6-7), its closed form, and the EOFs of the state vector.  tests/test_cslim_reference.py checks
the operators against those the authors published.

State vector x (time, n): principal components, the record starting in a January.  Months are 1-12.
The CSLIM is linear, so a forecast ensemble is the deterministic forecast of the initial state plus the noise
ensemble of a zero initial state: the spread depends on the start month and the lead only.
"""
import numpy as np
from scipy import linalg

from . import settings as S


# --------------------------------------------------------------------------------------------------
# Small linear algebra
# --------------------------------------------------------------------------------------------------
def nearest_spd(a):
    """Nearest symmetric positive definite matrix in the Frobenius norm (Higham 1988); port of nearestSPD.m, with a
    fallback for a smallest eigenvalue of zero or just above, where nearestSPD.m would not end (docs/METHODS.md)."""
    if not np.all(np.isfinite(a)):
        raise ValueError('nearest_spd: the matrix is not finite')
    b = (a + a.T) / 2.0
    _, s, vt = np.linalg.svd(b)
    h = vt.T @ np.diag(s) @ vt
    out = (b + h) / 2.0
    out = (out + out.T) / 2.0
    k = 0
    while True:
        try:
            np.linalg.cholesky(out)
            return out
        except np.linalg.LinAlgError:
            k += 1
            if k > 100:
                raise ValueError('nearest_spd: no positive definite matrix after 100 corrections')
            mineig = np.min(np.linalg.eigvalsh(out))
            shift = -mineig * k ** 2 + np.spacing(abs(mineig))
            if shift <= 0 or k > 20:
                shift = abs(mineig) * k ** 2 + np.finfo(float).eps * np.trace(out) / a.shape[0]
            out = out + shift * np.eye(a.shape[0])


def real_logm(g, tol=1e-8):
    """Matrix logarithm of a propagator.  A propagator with a negative real eigenvalue has no real logarithm:
    ValueError."""
    if not np.all(np.isfinite(g)):
        raise ValueError('the propagator is not finite')
    b = linalg.logm(g)
    if not np.all(np.isfinite(b)):
        raise ValueError('the logarithm of the propagator is not finite')
    if np.iscomplexobj(b):
        if np.max(np.abs(b.imag)) > tol * max(1.0, np.max(np.abs(b.real))):
            raise ValueError('the propagator has no real logarithm')
        b = b.real
    return b


def noise_factor(q):
    """S with S S^T = Q, from the eigenvectors of the symmetric part (negative eigenvalues set to zero)."""
    d, v = np.linalg.eigh((q + q.T) / 2.0)
    return v * np.sqrt(np.clip(d, 0.0, None))[None, :]


# --------------------------------------------------------------------------------------------------
# CSLIM
# --------------------------------------------------------------------------------------------------
def monthly_covariances(x, matlab_exact=False, years=None):
    """C0[m] = <x_m x_m^T> and C1[m] = <x_(m+1) x_m^T> for the twelve calendar months (m = 0 is January;
    C1[11] pairs December with the January after it), before any smoothing.

    x: (time, n), whole years from a January.
    years: positions of the years to use (each must have a year after it); default all but the last.
    matlab_exact: the published script's sample, the 2nd to the 2nd-last year, divided by the number of years
    minus 3 instead of the number of years used.
    """
    nt, n = x.shape
    if nt % 12:
        raise ValueError('whole years only')
    ny = nt // 12
    if matlab_exact:
        years, denom = np.arange(1, ny - 1), ny - 3
    else:
        years = np.arange(ny - 1) if years is None else np.asarray(years)
        denom = years.size
    c0 = np.empty((12, n, n))
    c1 = np.empty((12, n, n))
    for m in range(12):
        a = x[12 * years + m]
        b = x[12 * years + m + 1]
        c0[m] = a.T @ a / denom
        c1[m] = b.T @ a / denom
    return c0, c1


def smooth3(c):
    """Three-month circular running mean over the calendar-month axis."""
    return (np.roll(c, 1, axis=0) + c + np.roll(c, -1, axis=0)) / 3.0


def cslim_from_cov(c0, c1):
    """CSLIM from the monthly covariances (smoothed here): dict(G, B, Q_raw, Q, C0, C1, n_negative).

    G[m] takes the state of month m to month m + 1 (mid-month to mid-month); B[m] = ln G[m]; Q_raw[m] is eq. 4 of
    the paper (forward difference of C0, C0 averaged over the two months); Q[m] is its nearest symmetric positive
    definite matrix; n_negative[m] counts the negative eigenvalues of Q_raw[m].
    """
    c0, c1 = smooth3(c0), smooth3(c1)
    n = c0.shape[1]
    g = np.stack([c1[m] @ np.linalg.inv(c0[m]) for m in range(12)])
    b = np.stack([real_logm(g[m]) for m in range(12)])
    q_raw = np.empty((12, n, n))
    q = np.empty((12, n, n))
    n_neg = np.zeros(12, dtype=int)
    for m in range(12):
        nxt = (m + 1) % 12
        cbar = (c0[m] + c0[nxt]) / 2.0
        q_raw[m] = (c0[nxt] - c0[m]) - (b[m] @ cbar + cbar @ b[m].T)
        n_neg[m] = int((np.linalg.eigvals(q_raw[m]).real < 0).sum())
        q[m] = nearest_spd(q_raw[m])
    return dict(G=g, C0=c0, C1=c1, B=b, Q_raw=q_raw, Q=q, n_negative=n_neg)


def build_cslim(x, matlab_exact=False, years=None):
    """CSLIM of a state-vector record (time, n) that starts in a January; see cslim_from_cov."""
    c0, c1 = monthly_covariances(x, matlab_exact=matlab_exact, years=years)
    return cslim_from_cov(c0, c1)


# --------------------------------------------------------------------------------------------------
# Forecasts
# --------------------------------------------------------------------------------------------------
def forecast_mean(g, x0, month, n_lead):
    """Deterministic forecast (eq. 5).  g: (12, n, n) propagators; x0: (..., n) states of calendar month `month`.
    Returns (..., n_lead + 1, n); lead 0 is x0."""
    x = np.asarray(x0, dtype=np.float64)
    out = np.empty(x.shape[:-1] + (n_lead + 1, x.shape[-1]))
    out[..., 0, :] = x
    for lead in range(1, n_lead + 1):
        x = x @ g[(month - 1 + lead - 1) % 12].T
        out[..., lead, :] = x
    return out


def noise_ensemble(b, q, month, n_lead, n_member, rng, steps_per_month=S.CSLIM_STEPS_PER_MONTH):
    """Stochastic integration of eqs. 6-7 (Penland and Matrosova 1994) from a zero state:
        y(t + dt) = (I + B dt) y(t) + sqrt(dt) S eta,        x = (y(t + dt) + y(t)) / 2
    with B and S of the calendar month the integration is in, dt = 1 / steps_per_month months, and x archived at
    the end of every month.  b, q: (12, n, n).  Returns (n_member, n_lead + 1, n)."""
    n = b.shape[-1]
    dt = 1.0 / steps_per_month
    y = np.zeros((n_member, n))
    out = np.empty((n_member, n_lead + 1, n))
    out[:, 0] = y
    for lead in range(1, n_lead + 1):
        m = (month - 1 + lead - 1) % 12
        a_t = (np.eye(n) + b[m] * dt).T
        s_t = (np.sqrt(dt) * noise_factor(q[m])).T
        for _ in range(steps_per_month):
            y_prev = y
            y = y @ a_t + rng.standard_normal((n_member, n)) @ s_t
        out[:, lead] = (y + y_prev) / 2.0
    return out


def step_noise(b, q):
    """Covariance of the noise accumulated over one month with constant B and Q:
    N = integral_0^1 exp(B s) Q exp(B^T s) ds  (Van Loan 1978)."""
    n = b.shape[0]
    f = linalg.expm(np.block([[-b, q], [np.zeros((n, n)), b.T]]))
    return f[n:, n:].T @ f[:n, n:]


def noise_ensemble_exact(g, noise, month, n_lead, n_member, rng):
    """The noise ensemble sampled month by month from the closed form: x(k + 1) = G x(k) + e, e ~ N(0, N) with
    N = step_noise(B, Q): the distribution of noise_ensemble without the time-step error of its Euler scheme, in
    n_lead steps instead of n_lead x 240.  g, noise: (12, n, n).  Returns (n_member, n_lead + 1, n)."""
    n = g.shape[-1]
    x = np.zeros((n_member, n))
    out = np.empty((n_member, n_lead + 1, n))
    out[:, 0] = x
    for lead in range(1, n_lead + 1):
        m = (month - 1 + lead - 1) % 12
        x = x @ g[m].T + rng.standard_normal((n_member, n)) @ noise_factor(noise[m]).T
        out[:, lead] = x
    return out


# --------------------------------------------------------------------------------------------------
# The state vector of the paper (eq. 8): leading PCs of each field over the square root of its total variance
# --------------------------------------------------------------------------------------------------
def eofs(field, n, chunk=2400):
    """Leading EOFs of a field (time, cell) that is already weighted (anomalies times the square root of the area
    weight) and has no missing values.  Returns dict(eof (n, cell) orthonormal, pc (time, n), variance (n,) of the
    PCs, total: the total variance).  The sign of each EOF makes its largest loading positive."""
    nt, nc = field.shape
    if nt < nc:                                             # a short record: eigenvectors of the time-by-time matrix
        x = np.asarray(field, dtype=np.float64)
        gram = x @ x.T / nt
        val, u = linalg.eigh(gram, subset_by_index=[nt - n, nt - 1])
        val, u = val[::-1], u[:, ::-1]
        vec = (x.T @ u / np.sqrt(val * nt)[None, :]).T
        total = float(np.trace(gram))
    else:
        cov = np.zeros((nc, nc))
        for t0 in range(0, nt, chunk):                      # in pieces: the long control runs are big
            part = np.asarray(field[t0:t0 + chunk], dtype=np.float64)
            cov += part.T @ part
        cov /= nt
        val, vec = linalg.eigh(cov, subset_by_index=[nc - n, nc - 1])
        val, vec = val[::-1], vec[:, ::-1].T
        total = float(np.trace(cov))
    vec = vec * np.sign(vec[np.arange(n), np.argmax(np.abs(vec), axis=1)])[:, None]
    pc = np.concatenate([np.asarray(field[t0:t0 + chunk], dtype=np.float64) @ vec.T for t0 in range(0, nt, chunk)])
    return dict(eof=vec, pc=pc, variance=val, total=total)


def box_weights(lat, lon, lat_range, lon_range, d=2.0):
    """(lat, lon) weights of a lat-lon box mean on a regular grid of d-degree cells: the area of each cell that
    lies inside the box (edge rows count for their inner part, as grid.nino34_cells)."""
    lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    s = lambda v: np.sin(np.deg2rad(v))                                               # noqa: E731
    wlat = np.clip(np.minimum(s(lat + d / 2), s(lat_range[1])) - np.maximum(s(lat - d / 2), s(lat_range[0])), 0, None)
    wlon = np.clip(np.minimum(lon + d / 2, lon_range[1]) - np.maximum(lon - d / 2, lon_range[0]), 0, None)
    return wlat[:, None] * wlon[None, :]


def fit_basis(fields, lat, n_pc, train=None, chunk=2400):
    """EOF basis of the state vector.  fields: {name: (time, nlat, nlon) anomalies, NaN = missing}; lat: {name:
    (nlat,)}; n_pc: {name: number of PCs kept}; train: (time,) bool, the months the EOFs are computed from (default
    all).  Each field is weighted by the square root of cos(lat); cells with a missing value in any training month
    are left out.

    Returns {name: dict(cells (nlat, nlon) bool, weight (cell,), eof (n, cell) orthonormal in the weighted space,
    sigma: square root of the total variance of the weighted field, explained (n,) variance shares)}, in the order
    of n_pc.  The state vector is [pc / sigma for each field] (state_of)."""
    basis = {}
    for name, n in n_pc.items():
        f = fields[name]
        sel = slice(None) if train is None else np.where(train)[0]
        cells = np.ones(f.shape[1:], dtype=bool)
        for t0 in range(0, f.shape[0], chunk):
            part = f[t0:t0 + chunk]
            if train is not None:
                part = part[train[t0:t0 + chunk]]
            cells &= np.isfinite(part).all(axis=0)
        w = np.sqrt(np.cos(np.deg2rad(np.asarray(lat[name], dtype=np.float64))))[:, None] * np.ones(f.shape[2])[None, :]
        w = w[cells]
        x = f[sel][:, cells] * w[None, :].astype(f.dtype)      # in the precision of the field (the long runs are float32)
        e = eofs(x, n, chunk)
        basis[name] = dict(cells=cells, weight=w, eof=e['eof'], sigma=float(np.sqrt(e['total'])),
                           explained=e['variance'] / e['total'])
    return basis


def state_of(basis, fields, chunk=2400):
    """State vectors (..., n) of fields {name: (..., nlat, nlon)}.  A cell of the basis that is missing in a field
    (NaN in its first state: a different ocean mask) is left out of the projection, which is then the least-squares
    fit of the EOFs on the cells that exist."""
    parts = []
    for name, b in basis.items():
        f = np.asarray(fields[name])
        lead = f.shape[:-2]
        f = f.reshape((-1,) + f.shape[-2:])
        have = np.isfinite(f[0][b['cells']])
        e = b['eof'] if have.all() else b['eof'][:, have]
        proj = e.T if have.all() else e.T @ np.linalg.inv(e @ e.T)
        pc = np.empty((f.shape[0], e.shape[0]))
        for t0 in range(0, f.shape[0], chunk):                  # in pieces: the long control runs are big
            x = f[t0:t0 + chunk][:, b['cells']].astype(np.float64) * b['weight'][None, :]
            pc[t0:t0 + chunk] = (x if have.all() else x[:, have]) @ proj
        parts.append((pc / b['sigma']).reshape(lead + (-1,)))
    return np.concatenate(parts, axis=-1)


def index_loading(basis, name, cell_weights):
    """h (n_total,) with h . x = the mean of field `name` weighted by cell_weights (nlat, nlon), as the state vector
    reconstructs it (other fields get zeros)."""
    out = []
    for key, b in basis.items():
        if key != name:
            out.append(np.zeros(b['eof'].shape[0]))
            continue
        cw = np.where(b['cells'], cell_weights, 0.0)[b['cells']]
        out.append(b['sigma'] * (b['eof'] / b['weight'][None, :]) @ cw / cw.sum())
    return np.concatenate(out)
