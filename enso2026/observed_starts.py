"""Figure 2 (d): the strong observed October starts before the latest one, what each method forecast for them and
what followed.

The starts are the October starts of STRONG_SD standard deviations or more (the size of obs.size_sd) before the
latest, with winters 2 and 3 observed: 1965, 1972, 1982, 1997, 2015.  The target is the NDJ mean of winters 2 and
3; the observed values are anomalies from the 30 years before each year (docs/METHODS.md).  The forecasts of each
start, as members:

    MA      the 15 best analogs of each of the 42 libraries, raw (each library's own kelvin)
    AI-MA   K. Toride's AI-optimized analogs of the start, his first file (8 from each of 34 runs), moved from his
            climatology to the 30 years before the start (toride_shift)
    CSLIM   trained on observations and cross-validated (the start's block of years and its buffer held out); a
            start after the training years from the forecast file, which is out of sample for it
    XRO     trained on observations without the years around the start (xro_forecasts.hindcasts)

scores() also gives what the text quotes and the figure does not draw: the RPSS of each method over the five
starts at -0.5 / +0.5 K (against the climatological frequencies of the observed winter 1 values), the starts
whose forecast mean had the sign of what followed, whose most likely category was the one that followed, and
whose observed value lay within the 25-75 % range of the members; and the same for "La Nina every time".
"""
import numpy as np
import xarray as xr

from . import obs, winter
from . import settings as S
from .cross_model import category, rps_of
from .plotstyle import INK, INK2, LW, MS

HALF = np.array([-S.HALF_K, S.HALF_K])
W = S.FORECAST_WINTERS
METHODS = [('MA', 'o'), ('AI-MA', 'D'), ('CSLIM', 's'), ('XRO', '^')]
GRAY = '#8a8985'


def marker_size(marker):
    return MS(5.5 if marker == 'o' else 4.6 if marker == 'D' else 5.0)


def shares(x, cut):
    """x (n, member, W), cut (2,) -> (n, W, 3)"""
    return np.stack([(x < cut[0]).mean(axis=1), ((x >= cut[0]) & (x <= cut[1])).mean(axis=1), (x > cut[1]).mean(axis=1)], axis=-1)


def ocum_of(cat):
    return np.stack([cat <= -1, cat <= 0], axis=-1).astype(np.float64)


def toride_shift(series, year, month=S.START_MONTH):
    """(2,) K: what to add to the winter 2 and 3 values of K. Toride's members of the start of `year` to put them on
    the zero line of the other hindcasts, the 30 years before the start.  His members belong to start states that
    are anomalies from his own climatology: the fixed means of TORIDE_FIXED_CLIM for the starts before its last
    year (a period that holds the years being forecast), afterward the 30 years that end with the start.  As for
    his 2026 forecast (fig2.gather_ai), the move is the difference of the two climatologies of observed Nino3.4;
    here of ERSSTv5 = series (year, month, degC), because ORAS5, his product, begins in 1958 and does not hold the
    30 years before the early starts.  The analogs are not selected again."""
    base = S.TORIDE_FIXED_CLIM if year < S.TORIDE_FIXED_CLIM[1] else 'latest'
    shift = obs.reference_shift(series, year, month, (year - S.CLIM_YEARS, year - 1), base=base)
    wl = winter.winter_leads(month)
    return winter.winter_value(obs.season_shift(shift, month, np.arange(wl.max() + 2)), wl)[list(W)]


def gather():
    """year (n,), z (n,) the size of each October start, o (n, 2) the observed winters 2 and 3, members {method:
    per start (member, 2)}, ndj0 (n,) the observed winter 1, ai_shift (n, 2) what was added to the AI-MA members."""
    o_ds = xr.open_dataset(S.FI_OBSERVED).load()
    ma = xr.open_dataset(S.FI_MA).load()
    year = ma.event.values.astype(int)
    if not np.array_equal(o_ds.event.values, ma.event.values):
        raise ValueError('the starts of the observed file are not those of the MA file')
    start = o_ds.nino34_obs_monthly.sel(lead=0).values.astype(np.float64)
    z = start / obs.size_sd_of(o_ds.n34_year.values, o_ds.n34_month.values, o_ds.nino34_raw.values, S.START_MONTH)
    wl = winter.winter_leads(S.START_MONTH)
    pos = wl + int(-ma.lead.values[0])
    o = winter.winter_value(o_ds.nino34_obs.values, pos)
    x = winter.winter_value(ma.nino34_analog.values.astype(np.float64), pos)[..., W]          # (start, library, analog, 2)
    members = {'MA': x.reshape(x.shape[0], -1, 2)}

    with xr.open_dataset(S.FI_AI_FIRST) as his:
        if not np.array_equal(his.year.values.astype(int), year):
            raise ValueError('the years of the AI-optimized analogs are not those of the MA file')
        x = his.nino34.values[[str(v) for v in his.method.values].index('AI-optimized')].astype(np.float64)       # (year, lead, member)
    x = np.moveaxis(x, 1, 2)                                     # (year, member, lead); his lead 0 = OND
    full = np.full(x.shape[:2] + (max(wl.max(), x.shape[2]) + 1,), np.nan)
    full[:, :, np.arange(x.shape[2]) + 1] = x                    # by center month, as the other methods
    ersst = (o_ds.n34_year.values, o_ds.n34_month.values, o_ds.nino34_raw.values.astype(np.float64))
    ai_shift = np.array([toride_shift(ersst, int(y)) for y in year])                          # (year, 2)
    members['AI-MA'] = winter.winter_value(full, wl)[..., W] + ai_shift[:, None, :]

    cv = xr.open_dataset(S.FI_CSLIM_CROSSVAL).load()
    fc = xr.open_dataset(S.FI_CSLIM_AFTER).load()
    lead0 = int(np.where(fc.lead_fc.values == 0)[0][0])
    last = int(cv.attrs['train_years'].split('-')[1])
    cs = np.full((year.size, cv.sizes['member'], 2), np.nan)
    for i, y in enumerate(year):
        if y in cv.start.values:
            cs[i] = cv.winter_member.sel(start=y).values[:, W]
        elif y > last and y in fc.event.values:
            j = list(fc.event.values).index(y)
            cs[i] = winter.winter_value(fc.nino34_member.values[j].astype(np.float64), wl + lead0)[:, W]
    members['CSLIM'] = cs

    with xr.open_dataset(S.FI_XRO_HINDCAST) as xro:
        members['XRO'] = [xro.nino34.sel(start=int(y)).values.astype(np.float64) if int(y) in xro.start.values else np.full((1, 2), np.nan)
                          for y in year]
    return year, z, o[:, W], members, o[:, 0], ai_shift


def scores():
    """The strong starts and what each method said of them: dict(year (n,), o (n, 2) observed NDJ of winters 2 and 3,
    cat (n, 2) its category, S {method: stat (n, 2, 5) mean and 5 / 25 / 75 / 95 %, rpss, sign, right, inside},
    clim, ai_shift (n, 2) what was added to the AI-MA members, and the scores of "La Nina every time")."""
    year, z, obs_w, members, ndj0, ai_shift = gather()
    g = np.where(np.isfinite(obs_w).all(axis=1) & (year < year.max()) & (z >= S.STRONG_SD))[0]
    o = obs_w[g]
    cat = category(o, HALF)                                                       # (start, 2) of -1, 0, 1
    ocum = ocum_of(cat)
    c0 = category(ndj0[np.isfinite(ndj0)], HALF)
    clim = np.array([(c0 == k).mean() for k in (-1, 0, 1)])
    ref = rps_of(clim[None, None, :], ocum)
    out = {}
    for key, _ in METHODS:
        x = [members[key][i][np.isfinite(members[key][i]).all(axis=1)] for i in g]
        f = np.array([m.mean(axis=0) for m in x])
        p = np.concatenate([shares(m[None], HALF) for m in x])                    # (start, 2, 3)
        out[key] = dict(stat=np.array([[[m[:, w].mean(), *np.percentile(m[:, w], [5, 25, 75, 95])] for w in range(2)] for m in x]),   # (start, 2, 5)
                        rpss=1 - rps_of(p, ocum).sum(axis=0) / ref.sum(axis=0),
                        sign=(np.sign(f) == np.sign(o)).sum(axis=0),
                        right=(p.argmax(axis=-1) - 1 == cat).sum(axis=0),             # the most likely category is the one that followed
                        inside=np.array([[np.percentile(m[:, w], 25) <= o[i, w] <= np.percentile(m[:, w], 75) for w in range(2)]
                                         for i, m in enumerate(x)]).sum(axis=0))
    always = 1 - rps_of(np.array([1.0, 0.0, 0.0])[None, None, :], ocum).sum(axis=0) / ref.sum(axis=0)
    return dict(year=year[g], o=o, cat=cat, S=out, clim=clim, always=always, ai_shift=ai_shift[g],
                always_right=(cat == -1).sum(axis=0),           # starts followed by La Nina: the category "La Nina every time" names
                always_sign=(o < 0).sum(axis=0))                # a La Nina forecast is a negative one


def draw_ranges(ax, R, extra, colors, band, surface='white'):
    """Per start and method the 25-75 % range of the members and the mean, the observed NDJ mean as a black bar;
    winter 2 on the left, winter 3 on the right.  extra = (label, {method: (2, 5) mean and 5 / 25 / 75 / 95 % of
    winters 2 and 3}): one more start without an observed value (the forecast of the figure), after the others in
    each winter, set apart by a gap and a band of the color `band` behind it."""
    gap, bar, spread, obs_half = 0.5, 4.6, 0.33, 0.46
    o, S_ = R['o'], R['S']
    n, nm = o.shape[0], len(METHODS)
    place = np.arange(n + 1).astype(float)
    apart = 0.3
    place[n:] += apart
    m = place.size
    centers = np.concatenate([place, m + apart + gap + place]) + 0.5
    off = np.linspace(-spread, spread, nm)
    ax.axhline(0, color=INK2, lw=LW(0.8), zorder=1)
    for v in (-HALF[1], HALF[1]):
        ax.axhline(v, color=GRAY, lw=LW(0.7), ls=(0, (4, 3)), zorder=1)
    drawn = [o.ravel()]                                          # every value in view, for the limits
    for w in range(2):
        for r in range(m):
            x0 = centers[w * m + r]
            if r < n:
                ax.plot([x0 - obs_half, x0 + obs_half], [o[r, w]] * 2, color=INK, lw=LW(2.4), solid_capstyle='butt', zorder=3)
            else:
                ax.axvspan(x0 - 0.5, x0 + 0.5, color=band, lw=0, zorder=0)
            for (key, marker), d in zip(METHODS, off):
                st = S_[key]['stat'][r, w] if r < n else extra[1][key][w]
                ax.plot([x0 + d] * 2, [st[2], st[3]], color=colors[key], lw=LW(bar), alpha=0.45, solid_capstyle='butt', zorder=2)
                ax.plot(x0 + d, st[0], marker, color=colors[key], ms=marker_size(marker), mec=surface, mew=LW(0.8), zorder=4)
                drawn.append(st[[0, 2, 3]])
    ax.axvline((centers[m - 1] + centers[m]) / 2, color=GRAY, lw=LW(0.7), zorder=1)      # between the winters
    drawn = np.concatenate(drawn)
    lo, hi = drawn.min() - 0.25, drawn.max() + 0.25
    ax.set_ylim(lo, hi)
    ax.set_xlim(-0.1, centers[-1] + 0.6)
    ax.set_xticks(centers)
    ax.set_xticklabels(([str(y) for y in R['year']] + [extra[0]]) * 2)
    ax.grid(axis='x', visible=False)
    ax.set_ylabel(f'Niño3.4, {S.WINTER_SEASON} mean (°C)')
    for w in range(2):
        x0 = (centers[w * m] + centers[w * m + m - 1]) / 2
        ax.text(x0, hi - 0.03 * (hi - lo), f'winter {W[w] + 1}', ha='center', va='top', color=INK2)
    return centers
