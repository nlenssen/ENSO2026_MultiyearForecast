"""Unit tests of the pure functions: the grid numerics, the winter rule, and the small statistics of the figures.
No data files are read.
    python -m pytest tests/test_units.py      or, without pytest:   python tests/test_units.py
"""
import numpy as np

from enso2026 import cross_model, fig2, grid, obs, observed_starts, winter
from enso2026 import settings as S


def test_seasonal_mean():
    x = np.array([1.0, 2.0, 6.0, np.nan, 4.0, 5.0, 6.0])
    out = grid.seasonal_mean(x)
    assert np.isnan(out[[0, 2, 3, 4, 6]]).all() and out[1] == 3.0 and out[5] == 5.0


def test_candidates_leave_room():
    idx = grid.candidate_indices(1200, 10, 63)
    assert (idx % 12 == 9).all() and idx[0] == 9 and idx[-1] + 63 < 1200 - 1 and idx[-1] + 12 + 63 >= 1200 - 1


def test_trajectories_pad_with_nan():
    out = grid.trajectories(np.arange(10.0), [1, 8], 2, 3)
    assert np.array_equal(out[0], [np.nan, 0, 1, 2, 3, 4], equal_nan=True) and np.array_equal(out[1], [6, 7, 8, 9, np.nan, np.nan], equal_nan=True)


def test_rank_analogs_is_stable():
    order, err = grid.rank_analogs(np.array([3.0, 1.0, 2.0, 1.0]), 3)
    assert order.tolist() == [1, 3, 2] and err.tolist() == [1.0, 1.0, 2.0]


def test_nino34_box():
    la, lo, w = grid.nino34_cells()
    assert np.allclose(S.BOX_LAT[la], [-5, -3, -1, 1, 3, 5]) and S.BOX_LON[lo][0] == 191 and S.BOX_LON[lo][-1] == 239
    edge, inner = np.sin(np.deg2rad(5)) - np.sin(np.deg2rad(4)), np.sin(np.deg2rad(4)) - np.sin(np.deg2rad(2))
    assert np.allclose(w[0] / w[1], edge / inner) and np.allclose(w[-1] / w[-2], edge / inner)      # the rows on 5S and 5N: their inner half
    box = np.full((S.BOX_LAT.size, S.BOX_LON.size), 2.5)
    assert abs(grid.nino34_from_box(box) - 2.5) < 1e-12


def test_winter_rule():
    wl = winter.winter_leads(10)                     # October start: November is 1 month ahead
    assert wl.tolist() == [[1, 2, 3], [13, 14, 15], [25, 26, 27], [37, 38, 39]]
    x = np.arange(40.0)                              # 3-month means by center month
    assert winter.winter_value(x, wl).tolist() == [2.0, 14.0, 26.0, 38.0]      # NDJ is centered on December
    assert winter.winter_span(10).tolist() == [[1, 4], [13, 16], [25, 28], [37, 40]]


def test_shares_and_two_year_share():
    peak = np.array([[0.0, -1.0, -1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 1.0, -0.6, 0.0], [0.0, -0.5, 0.5, 0.0]])
    odds = fig2.shares(peak, fig2.HALF)
    assert odds[1].tolist() == [0.5, 0.25, 0.25] and odds[2].tolist() == [0.5, 0.5, 0.0]      # -0.5 and +0.5 are neutral
    assert fig2.both_la_nina(peak) == 0.25
    assert np.allclose(observed_starts.shares(peak[None], fig2.HALF)[0], odds)


def test_mmm_is_the_mean_of_the_shares():
    rng = np.random.default_rng(1)
    data = [dict(peak=p, odds=fig2.shares(p, fig2.HALF)) for p in (rng.normal(-1, 1, (50, 4)), rng.normal(0, 1, (200, 4)))]
    odds, both, w = fig2.mmm_odds(data)
    assert w.tolist() == [0.5, 0.5] and np.allclose(odds, (data[0]['odds'] + data[1]['odds']) / 2)
    assert np.isclose(both, (fig2.both_la_nina(data[0]['peak']) + fig2.both_la_nina(data[1]['peak'])) / 2)


def test_mmm_sampling_is_the_binomial_spread():
    rng = np.random.default_rng(2)
    peaks = [rng.normal(-0.8, 1, (60, 4)), rng.normal(-0.3, 1, (400, 4))]
    peaks[0][0, fig2.WINTERS[1]] = np.nan                    # a member without a value in the second winter
    data = [dict(peak=p, odds=fig2.shares(p, fig2.HALF)) for p in peaks]
    names, draws = fig2.mmm_sampling(data, n_draw=40000, seed=3)
    assert len(names) == 5 and draws.shape == (40000, 5)
    share = [float((p[:, fig2.WINTERS[0]] < fig2.HALF[0]).mean()) for p in peaks]          # La Nina, first forecast winter
    assert abs(draws[:, 0].mean() - np.mean(share)) < 0.002
    sd = np.sqrt(sum(s * (1 - s) / p.shape[0] for s, p in zip(share, peaks))) / len(peaks)   # mean of independent binomial shares
    assert abs(draws[:, 0].std() / sd - 1) < 0.03
    both = np.mean([fig2.both_la_nina(p) for p in peaks])
    assert abs(draws[:, 2].mean() - both) < 0.002
    assert np.array_equal(draws, fig2.mmm_sampling(data, n_draw=40000, seed=3)[1])


def test_weighted_quantile():
    x = np.array([4.0, 1.0, 3.0, 2.0])
    assert np.isclose(fig2.weighted_quantile(x, np.ones(4), 0.5), 2.5)                      # equal weights: Hazen's rule
    assert np.isclose(fig2.weighted_quantile(x, np.ones(4), 0.125), 1.0)
    assert fig2.weighted_quantile(x, np.array([1.0, 1.0, 1.0, 5.0]), 0.5) < 2.5              # weight pulls the median to its value


def test_reference_shift():
    year, month = np.repeat(np.arange(1960, 2027), 12), np.tile(np.arange(1, 13), 67)
    raw = 27.0 + 0.01 * (year - 1960) + np.cos(2 * np.pi * month / 12)                      # a warming index with a seasonal cycle
    before = obs.reference_shift((year, month, raw), 2026, 10, (1991, 2020))
    latest = obs.reference_shift((year, month, raw), 2026, 10, (1991, 2020), base='latest')
    assert np.allclose(before, 0.05) and np.allclose(latest[:10], 0.06) and np.allclose(latest[10:], 0.05)
    fixed = obs.reference_shift((year, month, raw), 1995, 10, (1965, 1994), base=(1960, 1989))       # a fixed base climatology
    assert np.allclose(fixed, -0.05)
    # centered on October (Sep, Oct, Nov), November (Oct, Nov, Dec) and December (Nov, Dec, Jan); the shift is by
    # calendar month, so the January after the start has the shift of the Januaries up to the start year
    assert np.allclose(obs.season_shift(latest, 10, [0, 1, 2]), [(0.06 + 0.06 + 0.05) / 3, (0.06 + 0.05 + 0.05) / 3, (0.05 + 0.05 + 0.06) / 3])


def test_rps():
    ocum = observed_starts.ocum_of(np.array([-1, 0, 1]))
    assert cross_model.rps_of(np.array([1.0, 0.0, 0.0]), ocum).tolist() == [0.0, 1.0, 2.0]
    assert cross_model.category(np.array([-0.6, -0.5, 0.5, 0.6]), fig2.HALF).tolist() == [-1, 0, 0, 1]


if __name__ == '__main__':
    for name, f in sorted(globals().items()):
        if name.startswith('test_'):
            f()
            print('PASS', name)
