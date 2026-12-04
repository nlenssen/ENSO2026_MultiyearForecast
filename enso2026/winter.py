"""The winter value of Nino3.4 and the Nino3.4 statistics of a control run.

The winter value is the November-January mean (settings.WINTER_SEASON), the same season for every method, model and
year.  Winters are counted from the start: index 0 is the winter that begins with the forecast (the El Nino winter
of a start out of a strong El Nino), indices 1 and 2 are the two that are forecast.  Figures and text number the
same winters from 1: winter number = index + 1.
"""
import netCDF4
import numpy as np

from . import grid
from . import settings as S

SEASONS = ('OND', 'NDJ', 'DJF')                 # the three 3-month means around a winter, in the order of winter_leads
N_LEAD = 39                                     # leads followed from an October start: three winters and a fourth


def winter_leads(month=S.START_MONTH):
    """Leads (months from a start in calendar month `month`, 1-12) of the Nov, Dec, Jan centers of winters 0..N_WINTER-1."""
    first = (11 - month) % 12                                 # lead of the first November center at or after the start
    return np.array([[first + 12 * w + j for j in range(3)] for w in range(S.N_WINTER)])


def of_trio(trio):
    """trio (..., 3) = OND, NDJ, DJF means of a winter -> the winter value."""
    return trio[..., SEASONS.index(S.WINTER_SEASON)]


def winter_value(x, wl):
    """x: (..., lead) of 3-month means -> (..., winter): the winter value of each winter of wl = winter_leads()."""
    return of_trio(x[..., wl])                                # x[..., wl] is (..., winter, 3)


def winter_span(month=S.START_MONTH):
    """(winter, 2): the lead of the first month of the winter season and of the month after its last."""
    c = winter_leads(month)[:, SEASONS.index(S.WINTER_SEASON)]
    return np.stack([c - 1, c + 2], axis=1)


def run_nino34(name):
    """Nino3.4 of one control run of the library and what its own climatology gives: dict(monthly, season (centered
    3-month means), nt, sd_monthly (12,), sd_season (12,): standard deviations per calendar month; peak_cut (2,): the
    quartiles of the run's winter values, peak_sd: their standard deviation, peaks: the winter value of every year)."""
    with netCDF4.Dataset(S.LIBRARY_DIR / f'{name}.nc') as nc:
        monthly = np.array(nc['nino34'][:])
    season = grid.seasonal_mean(monthly)
    nt = monthly.size
    cal = np.arange(nt) % 12                                  # 0 = January
    nov = np.arange(10, nt - 2, 12)                           # the winter of every year: centers Nov, Dec of year y, Jan of y + 1
    peaks = of_trio(np.stack([season[nov], season[nov + 1], season[nov + 2]], axis=1))
    return dict(monthly=monthly, season=season, nt=nt,
                sd_season=np.array([np.nanstd(season[cal == m]) for m in range(12)]),
                sd_monthly=np.array([monthly[cal == m].std() for m in range(12)]),
                peak_cut=np.quantile(peaks, [0.25, 0.75]), peak_sd=float(peaks.std()), peaks=peaks)


def october_starts(name):
    """Every start of the start month in a control run that leaves MONTHS_AHEAD months after it: dict(start_index,
    start_nino34 (K), start_z (the same in standard deviations of that calendar month in the run), truth_peak
    (start, winter): the winter values that followed)."""
    info = run_nino34(name)
    start = grid.candidate_indices(info['nt'], S.START_MONTH, S.MONTHS_AHEAD)
    wl = winter_leads()
    if wl.max() > N_LEAD:
        raise ValueError(f'winter {S.N_WINTER - 1} needs lead {wl.max()}')
    leads = np.arange(N_LEAD + 1)
    truth = info['season'][start[:, None] + leads[None, :]].astype(np.float32)             # (start, lead)
    return dict(start_index=start.astype(np.int32), start_nino34=info['monthly'][start].astype(np.float32),
                start_z=(info['monthly'][start] / info['sd_monthly'][S.START_MONTH - 1]).astype(np.float32),
                truth_peak=winter_value(truth, wl).astype(np.float32))
