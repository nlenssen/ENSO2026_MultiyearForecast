"""Figure 2: the forecasts from October 2026 by four methods, their odds, their cross-model skill, and what they
forecast for the strong observed El Ninos before.

    (a) Nino3.4 (3-month means): observed, and each method's forecast mean with the 25-75 % range of its members;
        the NMME forecast of the ONI (mean of the models' means, 25-75 % of the members with every model the same
        weight); winters 2 and 3 shaded; dashed lines at -0.5 and +0.5 K
    (b) the odds of La Nina / neutral / El Nino (below -0.5 K, between, above +0.5 K) of the NDJ mean of winters 2
        and 3, one bar of 100 % per method and winter, and the MMM bar: the mean of the four methods' shares.  In
        winter 3 the La Nina share is split into La Nina in both winters (dark) and in winter 3 only
        (the numbers file adds the sampling range of the MMM bar, mmm_sampling; it is not drawn)
    (c) the cross-model RPSS at -0.5 / +0.5 K of each method on the strong starts of the 8 validation runs, every
        method trained on the same 33 library runs (cross_model.scores), with its 5-95 % range; a dash of the
        method's color = the same score over every October start of those runs; and the same for the MMM, the
        mean of the four methods' cross-model forecasts start by start (a black star, apart from the methods)
    (d) the strong observed starts before 2026 (observed_starts.py): per start and method the 25-75 % range of the
        members and their mean, and the observed value; then the start of 2026 on a band, with the forecast of (a)

The methods (each forecast of 2026 shown as anomalies from REFERENCE_CLIM, 1991-2020):
    MA      the 15 best analogs of each of the 42 libraries, raw (each library's own kelvin); made from the
            anomalies of the 30 years before the start and moved to 1991-2020 by the difference of the two
            climatologies of observed Nino3.4 (ERSSTv5), month by month
    AI-MA   K. Toride's AI-optimized analogs as supplied (34 runs x 8); his anomalies are from the 30 years that
            end with the start, moved to 1991-2020 in the same way with ORAS5 Nino3.4, his SST product
    CSLIM   the CSLIM trained on observations (1958-2022, fixed baseline), 100,000 members, already from 1991-2020
    XRO     the XRO trained on observations (1979-2022), 1,000 members, from 1991-2020; its 3-month means take the
            observed month before the start (ERSSTv5, the same climatology) as the first of the first one
draw() reads settings.FIGURE_INPUTS only, writes the figure as .png and .pdf and returns the numbers behind it.
"""
import calendar
import functools
import io
import json

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from . import grid, obs, observed_starts, plotstyle, winter
from . import settings as S
from .plotstyle import FS, INK, INK2, LW, MS

SURFACE = 'white'
GRAY, BAND = '#8a8985', '#efeeea'
COLORS = plotstyle.METHOD_COLORS
# the bars of (b), in the style of the NOAA CPC ENSO probability figure: fill and edge of La Nina, neutral, El Nino
CAT_FILL = ['dodgerblue', 'lightgray', 'tomato']
CAT_EDGE = ['blue', 'gray', 'red']
CAT_NAME = ['La Niña', 'Neutral', 'El Niño']
BOTH_FILL = '#0d4fa6'                        # (b): the part of the winter 3 La Nina share that is La Nina in both winters
MMM_NAME = 'MMM'                             # the combined bar
MMM_GAP = 0.25                               # room between the methods' bars and the combined bar (bar pitches)
MMM_HEIGHT = 0.21                            # what the room of the combined bar takes from the lower panel (inches)
WINTERS = S.FORECAST_WINTERS
NUMBERS = tuple(w + 1 for w in WINTERS)      # the same winters as they are named
HALF = np.array([-S.HALF_K, S.HALF_K])
ALPHA_BAND, ALPHA_INNER = 0.16, 0.32         # 25-75 % bands of (a); the opacity they had first (sets the legend patch)
LAST_LEAD = 41                               # (a) runs to this lead
SIZE = (7.08, 3.5)                           # full page width of a PNAS Brief Report (inches)
TITLE_SIZE = 7
TITLES = {'a': f'Forecasts from {S.START_LABEL}, {S.START_YEAR}', 'b': 'Forecast odds', 'c': 'Cross-model skill',
          'd': 'Past strong El Niños: forecasts and what followed'}
SKILL_NOTE = 'strong El Niños in test set'    # the second line of the header of (c), after the number of starts
EVERY_START_LABEL = 'all Nov 1 inits.'        # (c): the legend entry of the dashes, the scores over every October start
DASH_HALF_WIDTH = 0.055                      # (c): half the length of a dash, in the units of the x axis
SKILL_STEP = 0.15                            # (c): from one method's marker to the next, in the units of the x axis
MMM_STEP = 0.20                              # (c): from the last method's marker to that of the MMM
MMM_MARKER, MMM_MARKER_SIZE = '*', 9.5       # (c): the marker of the MMM, in its ink (INK)
WINTER_LABEL = f'{S.WINTER_SEASON} mean'
# (c): what each method's cross-model forecast is made of, as the numbers file says it (n = the library runs)
ROW_NOTE = {'MA': f'{S.ENSEMBLE_SIZE} analogs from each of the {{n}} library runs',
            'AI-MA': f'his members from the same {{n}} runs, {S.AI_ANALOGS_PER_RUN} per run; his networks were trained on all {{m}} of his library runs',
            'CSLIM': 'the mean of the single-run CSLIMs of the {n} runs', 'XRO': 'the mean of the single-run XROs of the {n} runs',
            MMM_NAME: 'the mean of the four methods\' forecast means and odds, start by start, every method the same weight'}
CLIM = f'{S.REFERENCE_CLIM[0]}-{S.REFERENCE_CLIM[1]}'


def winter_name(year, month, w):
    y = year + w + (1 if month == 12 else 0)
    return f'{y}/{(y + 1) % 100:02d}'


def panel_title(ax, letter, pad=None):
    ax.set_title(f'({letter}) {TITLES[letter]}', fontsize=TITLE_SIZE, linespacing=1.2, **({} if pad is None else dict(pad=pad)))


def shares(x, cut):
    """x (member, W) -> (W, 3): share below cut[0], between, above cut[1]."""
    return np.stack([(x < cut[0]).mean(axis=0), ((x >= cut[0]) & (x <= cut[1])).mean(axis=0), (x > cut[1]).mean(axis=0)], axis=1)


def both_la_nina(peak):
    """peak (member, W) -> the share of members below -0.5 K in both forecast winters (each member is one path);
    members without a value in one of them are left out."""
    x = peak[:, list(WINTERS)]
    x = x[np.isfinite(x).all(axis=1)]
    return float((x < HALF[0]).all(axis=1).mean())


def mmm_odds(data):
    """The MMM bar: the mean of the methods' shares, every method the same weight.  Returns (odds (W, 3), the share
    with La Nina in both winters, the weights)."""
    w = np.ones(len(data))
    w = w / w.sum()
    return (np.tensordot(w, np.stack([d['odds'] for d in data]), axes=1), float(sum(x * both_la_nina(d['peak']) for x, d in zip(w, data))), w)


def mmm_sampling(data, n_draw=None, seed=None):
    """How far the MMM bar moves when the members are drawn again: every method's members are drawn with replacement,
    each method at its own size, the shares are formed as in the figure (the share of the members with a value) and
    the MMM is the mean of the methods' shares, every method the same weight.  This is the sampling spread of
    ensembles of these sizes whose members are independent draws; the differences between the methods are not in it.

    Only the category of a member in each of the two winters matters (La Nina, neutral, El Nino, no value), so a
    resample of n members is one multinomial draw of the 16 joint categories.

    Returns (names, draws): draws (n_draw, 5) holds the La Nina share of the first winter, of the second, of both, and
    the El Nino share of the first and of the second."""
    if len(WINTERS) != 2:
        raise ValueError('mmm_sampling is written for two forecast winters')
    rng = np.random.default_rng(S.MMM_SEED if seed is None else seed)
    n_draw = S.MMM_N_BOOT if n_draw is None else n_draw
    out = np.zeros((n_draw, 5))
    for d in data:
        x = d['peak'][:, list(WINTERS)]
        code = np.where(np.isfinite(x), np.where(x < HALF[0], 0, np.where(x > HALF[1], 2, 1)), 3)        # 0 La Nina, 1 neutral, 2 El Nino, 3 no value
        p = np.bincount(4 * code[:, 0] + code[:, 1], minlength=16) / x.shape[0]
        c = rng.multinomial(x.shape[0], p, size=n_draw).reshape(n_draw, 4, 4).astype(float)             # (draw, first winter, second winter)
        first, second = c.sum(axis=2), c.sum(axis=1)
        n1, n2, n12 = first[:, :3].sum(axis=1), second[:, :3].sum(axis=1), c[:, :3, :3].sum(axis=(1, 2))
        out += np.stack([first[:, 0] / n1, second[:, 0] / n2, c[:, 0, 0] / n12, first[:, 2] / n1, second[:, 2] / n2], axis=1) / len(data)
    names = [f'La Nina winter {NUMBERS[0]}', f'La Nina winter {NUMBERS[1]}', 'La Nina in both winters', f'El Nino winter {NUMBERS[0]}', f'El Nino winter {NUMBERS[1]}']
    return names, out


# --------------------------------------------------------------------------------------------------
# Observed Nino3.4 and the change of climatology
# --------------------------------------------------------------------------------------------------
def observed_reference(series, start_year, start_month, reference, n_back, n_lead):
    """Observed Nino3.4 from n_back months before a start to n_lead after it, as anomalies from the monthly means of
    the years reference: (monthly, centered 3-month mean)."""
    year, month, raw = series
    ref = (year >= reference[0]) & (year <= reference[1])
    anom = raw - np.array([raw[ref & (month == m)].mean() for m in range(1, 13)])[month - 1]
    t0 = [int(np.where((year == start_year) & (month == start_month))[0][0])]
    return grid.trajectories(anom, t0, n_back, n_lead)[0], grid.trajectories(grid.seasonal_mean(anom), t0, n_back, n_lead)[0]


def series_of(path, y, m, v):
    with xr.open_dataset(path) as ds:
        return ds[y].values, ds[m].values, ds[v].values.astype(np.float64)


def describe(say, w, name, p, odds, mean=None):
    """One printed line per winter: mean, 25-75 % and 5-95 % of the members, odds."""
    head = f'{np.nanmean(p):5.2f} K' if mean is None else f'{mean:5.2f} K (deterministic; members {np.nanmean(p):5.2f})'
    say(f'  winter {w + 1} ({name}): {WINTER_LABEL} {head}, 25-75 % {np.nanpercentile(p, 25):5.2f} to {np.nanpercentile(p, 75):5.2f}, '
        f'5-95 % {np.nanpercentile(p, 5):5.2f} to {np.nanpercentile(p, 95):5.2f}; odds ' + ' / '.join(f'{100 * v:.0f}' for v in odds))


# --------------------------------------------------------------------------------------------------
# What each method brings to the figure: dict(name, lead (L,), pooled (member, L) the forecast 3-month means,
# mean (L,), obs_lead, obs (observed 3-month means around the start), peak (member, winter) winter values,
# odds (winter, 3), clim, report(say))
# --------------------------------------------------------------------------------------------------
def gather_ma(year, month, ersst):
    ds = xr.open_dataset(S.FI_MA).load()
    o_ds = xr.open_dataset(S.FI_OBSERVED).load()
    k = ds.sizes['rank']
    if k != S.ENSEMBLE_SIZE:
        raise ValueError(f'{S.FI_MA.name} holds {k} analogs per library, not {S.ENSEMBLE_SIZE}')
    i = int(np.where(ds.event.values == year)[0][0])
    lead = ds.lead.values
    names = {w: winter_name(year, month, w) for w in WINTERS}
    # the forecast, made from the anomalies of the 30 years before the start, moved to REFERENCE_CLIM by the
    # difference of the two climatologies of the index (ERSSTv5)
    shift = obs.reference_shift(ersst, year, month, S.REFERENCE_CLIM)         # by calendar month
    s_lead = obs.season_shift(shift, month, lead)                                  # the 3-month means, by lead
    s_winter = winter.winter_value(s_lead, winter.winter_leads(month) + int(-lead[0]))     # the winter values
    traj = ds.nino34_analog.isel(event=i).transpose('model', 'rank', 'lead').values           # (library, analog, lead)
    peak = winter.winter_value(ds.nino34_analog.values[i], winter.winter_leads(month) + int(-lead[0]))
    traj, peak = traj + s_lead, peak + s_winter
    pooled = traj.reshape(-1, lead.size)
    peak = peak.reshape(-1, peak.shape[-1])
    odds = shares(peak, HALF)
    obs_curve = observed_reference(ersst, year, month, S.REFERENCE_CLIM, int(-lead[0]), int(lead[-1]))[1]

    def report(say):
        start = float(o_ds.nino34_obs_monthly.sel(event=year, lead=0))
        z = start / obs.size_sd_of(*ersst, month)
        starts = xr.open_dataset(S.FI_MODEL_STARTS).load()
        big = np.bincount(starts.model_index.values[starts.start_z.values >= S.STRONG_SD], minlength=starts.sizes['model'])
        enough = big >= S.N_MIN                              # the runs that have N_MIN starts of STRONG_SD or more
        say(f'\nMA: analogs of the state as an anomaly from the 30 years before the start (start {start:.2f} K); forecast and observed curve moved to {CLIM}: '
            f'{WINTER_LABEL} {" and ".join(f"{s_winter[w]:+.2f}" for w in WINTERS)} K (winters {NUMBERS}), start month {shift[month - 1]:+.2f} K (start {start + shift[month - 1]:.2f} K)', end='')
        say(f'\n{year} forecast, {ds.sizes["model"]} libraries (expanded), {k} analogs each; start {z:.2f} sd; October starts of {S.STRONG_SD:g} sd or more in '
            f'the control runs: {int(big[enough].sum())} (in the {int(enough.sum())} of {enough.size} runs with {S.N_MIN} or more); shaded in (a): ' + ', '.join(f'winter {w + 1} = {names[w]}' for w in WINTERS)
            + ' (winter 1 = the winter that starts with the forecast)')
        for w in WINTERS:
            describe(say, w, names[w], peak[:, w], odds[w])
        say('  MA members: raw (the analogs\' own anomalies in each library\'s kelvin: no rescaling, no start anchor)')
        say('  categories: La Nina below -0.5 K, El Nino above +0.5 K')

    return dict(name='MA', clim=CLIM, lead=lead, pooled=pooled, mean=pooled.mean(axis=0), obs_lead=lead, obs=obs_curve, peak=peak, odds=odds,
                report=report)


def gather_ai(year, month):
    """K. Toride's AI-optimized model analogs as supplied: his own members, nothing rescaled or selected again.
    His 3-month means run from SON of the start year (his lead -1, lead 0 here) to 48 months from the start."""
    ds = xr.open_dataset(S.FI_AI)
    m = [str(v) for v in ds.method.values].index('AI-optimized')
    i = int(np.where(ds.year.values == year)[0][0])
    pooled = ds.nino34.values[m, i].astype(np.float64).T                            # (member, lead)
    model = ds.model.values.astype(str)
    lead = ds.lead.values.astype(int) + 1                                           # by center month, as the other methods
    wl = winter.winter_leads(month)
    full = np.full((pooled.shape[0], max(wl.max(), lead.max()) + 1), np.nan)
    full[:, lead] = pooled
    peak0 = winter.winter_value(full, wl)                                           # (member, W) as supplied
    # his members, anomalies from the 30 years that end with the start, moved to REFERENCE_CLIM by the difference of
    # the two climatologies of the index (ORAS5, his SST product)
    shift = obs.reference_shift(series_of(S.FI_ORAS5_NINO34, 'year', 'month', 'nino34'), year, month, S.REFERENCE_CLIM, base='latest')
    s_full = obs.season_shift(shift, month, np.arange(full.shape[1]))
    s_winter = winter.winter_value(s_full, wl)
    pooled, peak = pooled + s_full[lead], peak0 + s_winter
    odds = np.full((wl.shape[0], 3), np.nan)
    for w in range(wl.shape[0]):
        q = peak[:, w]
        if np.isfinite(q).any():                                                    # share of the finite members
            ok = np.isfinite(q)
            lo, hi = (ok & (q < HALF[0])).sum() / max(ok.sum(), 1), (ok & (q > HALF[1])).sum() / max(ok.sum(), 1)
            odds[w] = [lo, 1 - lo - hi, hi]
    names = {w: winter_name(year, month, w) for w in WINTERS}

    def report(say):
        say(f'\n{year} forecast, AI-optimized model analogs as supplied ({S.FI_AI.name}): {pooled.shape[0]} analogs = {np.unique(model).size} runs x '
            f'{pooled.shape[0] // np.unique(model).size}, library kelvin, not rescaled; La Nina / El Nino: below -0.5 K / above +0.5 K')
        say(f'  members as supplied are anomalies from the 30 years that end with the start; moved to {CLIM}: {WINTER_LABEL} '
            f'{" and ".join(f"{s_winter[w]:+.2f}" for w in WINTERS)} K (winters {NUMBERS}; ORAS5 Nino3.4)')
        for w in WINTERS:
            describe(say, w, names[w], peak[:, w], odds[w])

    return dict(name='AI-MA', clim=CLIM, lead=lead, pooled=pooled, mean=np.nanmean(pooled, axis=0), peak=peak, odds=odds, report=report)


def gather_cslim(year, month):
    fc = xr.open_dataset(S.FI_CSLIM_2026).load()
    i = int(np.where(fc.event.values == year)[0][0])
    members = fc.nino34_member.isel(event=i).values.astype(np.float64)               # (member, lead)
    wl = winter.winter_leads(month)
    peak = winter.winter_value(members, wl)                                          # (member, W)
    odds = shares(peak, HALF)
    names = {w: winter_name(year, month, w) for w in WINTERS}

    def report(say):
        say(f'\n{year} forecast, observation-trained CSLIM ({fc.attrs["baseline"]} baseline, trained {fc.attrs["train_years"]}; anomalies from {fc.attrs["anomalies_from"]}), '
            f'{members.shape[0]} members; start {float(fc.nino34_obs_monthly.isel(event=i).sel(lead=0)):.2f} K '
            f'({float(fc.start_from_pcs.isel(event=i)):.2f} K in the state vector); La Nina / El Nino thresholds {HALF[0]:.2f} / {HALF[1]:.2f} K (fixed)')
        det = winter.winter_value(fc.nino34_mean.isel(event=i).values, wl)
        for w in WINTERS:
            describe(say, w, names[w], peak[:, w], odds[w], mean=det[w])

    return dict(name='CSLIM', clim=fc.attrs['anomalies_from'], lead=fc.lead_fc.values, pooled=members, mean=fc.nino34_mean.isel(event=i).values,
                peak=peak, odds=odds, report=report)


def gather_xro(year, month, ersst):
    """The XRO forecast: 1,000 members of monthly Nino3.4 to 48 months from the start, anomalies from 1991-2020,
    lead 0 the observed start month.  The 3-month means are centered like the others' (the month before the start
    is the observed one, ERSSTv5 from the same climatology), so they end one month before the file does."""
    ds = xr.open_dataset(S.FI_XRO_2026)
    hit = np.where((ds.init.dt.year.values == year) & (ds.init.dt.month.values == month))[0]
    monthly = ds.Nino34.values[hit[0]].T.astype(np.float64)                          # (member, lead 0..last)
    obs_monthly, _ = observed_reference(ersst, year, month, S.XRO_CLIM, 1, 0)
    with_before = np.hstack([np.full((monthly.shape[0], 1), obs_monthly[-2]), monthly])
    pooled = grid.seasonal_mean(with_before)[:, 1:-1]                                # (member, lead 0..last-1)
    lead = ds.lead.values[:-1].astype(int)
    wl = winter.winter_leads(month)
    full = np.full((pooled.shape[0], max(wl.max(), lead.max()) + 1), np.nan)
    full[:, lead] = pooled
    peak = winter.winter_value(full, wl)                                             # (member, W)
    odds = np.full((wl.shape[0], 3), np.nan)
    for w in range(wl.shape[0]):
        if np.isfinite(peak[:, w]).all():
            odds[w] = shares(peak[:, [w]], HALF)[0]
    names = {w: winter_name(year, month, w) for w in WINTERS}

    def report(say):
        last = int(lead[-1])
        say(f'\n{year} forecast, XRO ({S.FI_XRO_2026.name}): {pooled.shape[0]} members, monthly values to {int(ds.lead.values[-1])} months from the start, '
            f'anomalies from {S.XRO_CLIM[0]}-{S.XRO_CLIM[1]}; start {monthly[0, 0]:.2f} K in the file ({obs_monthly[-1]:.2f} K in ERSSTv5 here); 3-month means to lead {last} '
            f'({(month - 1 + last) % 12 + 1:02d}/{year + (month - 1 + last) // 12}); La Nina / El Nino thresholds {HALF[0]:.2f} / {HALF[1]:.2f} K (fixed)')
        for w in WINTERS:
            describe(say, w, names[w], peak[:, w], odds[w])

    return dict(name='XRO', clim=f'{S.XRO_CLIM[0]}-{S.XRO_CLIM[1]}', lead=lead, pooled=pooled, mean=pooled.mean(axis=0), peak=peak, odds=odds,
                report=report)


def weighted_quantile(x, w, q):
    """Quantiles q (0-1) of the values x with weights w: the weighted empirical distribution with each value at the
    middle of its own weight, linear between values (with equal weights: Hazen's rule)."""
    order = np.argsort(x)
    x, w = np.asarray(x, dtype=np.float64)[order], np.asarray(w, dtype=np.float64)[order]
    at = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(q, at, x)


def gather_nmme(year, month):
    """The NMME forecast: the start of the month after `month` (initialized with the observations to the end of
    `month`), every season of the file, lead = L + 2 months from `month` as the other methods count (the center of
    the 3-month mean).  At each lead, with the models that have it: mean = the mean of the models' ensemble means
    (one model, one vote); q25, q75 = quantiles of the members, every model the same weight (a member counts 1 /
    the members of its model).  Anomalies from the lead-dependent climatology of 1991-2020; the first two seasons
    hold observed OISSTv2.1 months."""
    s_year, s_month = year + month // 12, month % 12 + 1
    with xr.open_dataset(S.FI_NMME) as ds:
        hit = np.where((ds.S.dt.year.values == s_year) & (ds.S.dt.month.values == s_month))[0]
        anom = ds.Anom.values[:, hit[0]].astype(np.float64)                          # (model, member, L)
        models = [str(m) for m in ds.model.values]
        L = ds.L.values.astype(int)
    count = np.isfinite(anom).sum(axis=1)                                            # (model, L): members with a value
    lead = L + 2
    mean, q25, q75 = (np.full(L.size, np.nan) for _ in range(3))
    for j in range(L.size):
        has = count[:, j] > 0
        if not has.any():
            continue
        mean[j] = np.mean([np.nanmean(anom[k, :, j]) for k in np.where(has)[0]])
        x = np.concatenate([anom[k, np.isfinite(anom[k, :, j]), j] for k in np.where(has)[0]])
        w = np.concatenate([np.full(count[k, j], 1.0 / count[k, j]) for k in np.where(has)[0]])
        q25[j], q75[j] = weighted_quantile(x, w, [0.25, 0.75])
    keep = np.isfinite(mean)
    lead, mean, q25, q75, count = lead[keep], mean[keep], q25[keep], q75[keep], count[:, keep]
    by_model = np.array([np.nanmean(anom[k], axis=0) if count[k].any() else np.full(L.size, np.nan) for k in range(len(models))])[:, keep]
    used = [k for k in range(len(models)) if count[k].any()]

    def report(say):
        def season(v):                                       # the 3-month mean centered `v` months from the start month
            c = month - 1 + v
            return ''.join(calendar.month_abbr[(c + k) % 12 + 1][0] for k in (-1, 0, 1)) + f' {year + c // 12}'
        say(f'\n{year} forecast, NMME ({S.FI_NMME.name}): start {s_year}-{s_month:02d} (initialized with observations to the end of '
            f'{calendar.month_name[month]}), ONI, anomalies from the lead-dependent climatology of {S.NMME_CLIM[0]}-{S.NMME_CLIM[1]}; '
            f'{len(used)} of {len(models)} models, {int(count[:, 0].sum())} members (' + ', '.join(f'{models[k]} {int(count[k].max())}' for k in used)
            + '; without a forecast of this start: ' + (', '.join(models[k] for k in range(len(models)) if k not in used) or 'none')
            + f'); seasons drawn {season(lead[0])} to {season(lead[-1])} (leads {lead[0]} to {lead[-1]} as the other methods count; the first two hold '
            'observed OISSTv2.1 months); mean = the mean of the models\' ensemble means, 25-75 % = of the members, every model the same weight; '
            'no forecast of winters 2 and 3, no skill shown')
        for k in used:
            n = count[k]
            if (n > 0).sum() < lead.size:
                say(f'  {models[k]} ends at {season(lead[n > 0][-1])}: {int((count[:, -1] > 0).sum())} models and {int(count[:, -1].sum())} members after it')
        for j, v in enumerate(lead):
            say(f'  {season(v)} (lead {v:2d}): mean {mean[j]:5.2f} K, 25-75 % {q25[j]:5.2f} to {q75[j]:5.2f}; {int((count[:, j] > 0).sum())} models, '
                f'{int(count[:, j].sum())} members')
        tail = slice(max(lead.size - 2, 0), None)
        say('  the models\' ensemble means in the last seasons (' + ', '.join(season(v) for v in lead[tail]) + '): '
            + '; '.join(f'{models[k]} ' + ' '.join(f'{x:.2f}' for x in by_model[k][tail]) for k in used if np.isfinite(by_model[k][tail]).any()))

    return dict(name='NMME', lead=lead, mean=mean, q25=q25, q75=q75, report=report)


def cross_model_skill(data):
    """The cross-model scores of panel (c): every method trained on the same library runs of other models.  Sets
    d['rpss'], d['msess'] (winter, value / 5 % / 95 %), d['starts'] and d['row'] (what the method is trained on, for
    the numbers file), and the same scores over every start as d['rpss_every'], d['msess_every'], d['starts_every'];
    returns the scores file and the same entries for the MMM row (the mean of the methods' cross-model forecasts)."""
    T = json.loads(S.FI_SCORES.read_text())
    if T['winters'] != list(NUMBERS):
        raise ValueError(f'{S.FI_SCORES.name} holds winters {T["winters"]}, the figure shows {NUMBERS}')
    n = len(T['libraries'])
    mmm = dict(name=MMM_NAME, color=INK)
    for d in data + [mmm]:
        row = S.CROSS_MODEL_ROWS[d['name']]
        x = T['forecasts'][row]
        d['rpss'], d['msess'], d['starts'] = np.array(x['rpss_half']), np.array(x['msess']), x['starts']
        d['row'] = ROW_NOTE[d['name']].format(n=n, m=n + len(T['left_out']))
        e = T['every_start'][row]
        d['rpss_every'], d['msess_every'], d['starts_every'] = np.array(e['rpss_half']), np.array(e['msess']), e['starts']
    return T, mmm


# --------------------------------------------------------------------------------------------------
def draw(out_png):
    text = io.StringIO()
    say = functools.partial(print, file=text)
    year, month = S.START_YEAR, S.START_MONTH
    ersst = series_of(S.FI_OBSERVED, 'n34_year', 'n34_month', 'nino34_raw')
    data = [gather_ma(year, month, ersst), gather_ai(year, month), gather_cslim(year, month), gather_xro(year, month, ersst)]
    nd = len(data)
    for d in data:
        d['color'] = COLORS[d['name']]
    T, skill_mmm = cross_model_skill(data)
    names = {w: winter_name(year, month, w) for w in WINTERS}

    font = plotstyle.apply()
    height = SIZE[1]
    fig = plt.figure(figsize=SIZE)
    outer = fig.add_gridspec(1, 2, width_ratios=[0.86, 1.0], wspace=0.17, left=0.052, right=0.995, top=0.94, bottom=0.115)
    x0 = outer[1].get_position(fig).x0                       # the column to the right of (a): odds and RPSS over the observed starts
    up_top, up_bottom, low_top = 3.13, 1.90 - MMM_HEIGHT, 1.38 - MMM_HEIGHT       # inches from the bottom of the figure
    upper = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.44, left=x0, right=0.995, top=up_top / height, bottom=up_bottom / height)
    lower = fig.add_gridspec(1, 1, left=x0, right=0.995, top=low_top / height, bottom=0.115)
    # (b), (c): the title on the line of (a)'s, and under it a second line (the legend of (b), what (c) is scored on)
    header_pad = 72 * (0.94 * height - up_top) + plt.rcParams['axes.titlepad']

    # ---------------- (a) the forecasts ----------------
    ax = fig.add_subplot(outer[0])
    for w in WINTERS:
        ax.axvspan(*(year + (month - 1 + v) / 12.0 for v in winter.winter_span(month)[w]), color=BAND, lw=0, zorder=0)
    ax.axhline(0, color=INK2, lw=LW(0.8), zorder=1)
    for v in HALF:                                           # the La Nina and El Nino lines
        ax.axhline(v, color=GRAY, lw=LW(0.7), ls=(0, (4, 3)), zorder=1)
    lo_a, hi_a = [], []
    for d in data:
        lead = d['lead']
        t = year + (month - 1 + lead) / 12.0
        ahead = (lead >= 0) & (lead <= LAST_LEAD)
        q25, q75 = np.nanpercentile(d['pooled'][:, ahead], [25, 75], axis=0)
        lo_a.append(min(q25.min(), np.nanmin(d['mean'][ahead])))
        hi_a.append(max(q75.max(), np.nanmax(d['mean'][ahead])))
        ax.fill_between(t[ahead], q25, q75, color=d['color'], alpha=ALPHA_BAND, lw=0, zorder=2)
        ax.plot(t[ahead], d['mean'][ahead], color=d['color'], lw=LW(2.0), zorder=4, label=d['name'])
    ax.plot(year + (month - 1 + data[0]['obs_lead']) / 12.0, data[0]['obs'], color=INK, lw=LW(2.2), zorder=5, label='observed')
    nmme = gather_nmme(year, month)
    t = year + (month - 1 + nmme['lead']) / 12.0
    ax.fill_between(t, nmme['q25'], nmme['q75'], color=COLORS['NMME'], alpha=ALPHA_BAND, lw=0, zorder=2)
    ax.plot(t, nmme['mean'], color=COLORS['NMME'], lw=LW(2.0), zorder=4, label=nmme['name'])
    lo_a.append(min(nmme['q25'].min(), nmme['mean'].min()))
    hi_a.append(max(nmme['q75'].max(), nmme['mean'].max()))
    ax.axvline(year + (month - 1) / 12.0, color=INK2, lw=LW(0.8), ls=(0, (2, 2)), zorder=1)
    x_lo, x_hi = year - 2, year + (month - 1 + LAST_LEAD) / 12.0
    ax.set_xlim(x_lo, x_hi)
    ax.set_xticks(np.arange(x_lo, np.floor(x_hi) + 1))
    ax.set_xticklabels([str(int(v)) for v in np.arange(x_lo, np.floor(x_hi) + 1)])
    room = 2.4 - 0.4                                         # room for the legend over the data (kept as first computed)
    ax.set_ylim(min(-3.2, np.floor(min(lo_a)) - 0.2), max(4.2, np.ceil(max(hi_a)) + room))
    ax.set_ylabel('Niño3.4, 3-month mean (°C)')
    handles, labels = ax.get_legend_handles_labels()         # the methods, observed, NMME
    order = [nd] + list(range(nd)) + [nd + 1]
    ax.legend([handles[k] for k in order] + [Patch(facecolor=GRAY, alpha=0.45 * ALPHA_BAND / ALPHA_INNER, lw=0)], [labels[k] for k in order] + ['25–75 %'],
              loc='upper left', ncol=1, frameon=False, fontsize=FS(8), handlelength=1.8, columnspacing=1.6)
    panel_title(ax, 'a')

    # ---------------- (b) the odds, NOAA CPC style: one bar of 100 % per method and winter ----------------
    ax = fig.add_subplot(upper[0])
    h = 0.70 / nd
    ticks = []
    odds_mmm, both_mmm, weight_mmm = mmm_odds(data)
    rows = [(d['name'], d['odds'], both_la_nina(d['peak']), 0.0) for d in data] + [(MMM_NAME, odds_mmm, both_mmm, MMM_GAP)]
    pitch = 1 + (1 + MMM_GAP) * h                            # from the first bar of a winter to the first bar of the next
    for j, w in enumerate(WINTERS):
        for k, (name, odds, both_share, apart) in enumerate(rows):
            y = j * pitch + 0.10 + (k + apart - (nd - 1) / 2) * h
            ticks.append((y, name))
            if not np.isfinite(odds[w]).all():
                raise ValueError(f'{name} has no forecast of winter {w + 1}')
            both = 100 * both_share if w == WINTERS[-1] else None
            left = 0.0
            for c in range(3):
                v = 100 * odds[w, c]
                ax.barh(y, v, left=left, height=0.8 * h, color=CAT_FILL[c], edgecolor=CAT_EDGE[c], linewidth=LW(0.9), label=CAT_NAME[c] if j + k == 0 else None, zorder=2)
                if c == 0 and both is not None:              # La Nina in both winters, and in this one only: each part with its own number
                    ax.barh(y, both, left=0, height=0.8 * h, color=BOTH_FILL, edgecolor=CAT_EDGE[c], linewidth=LW(0.9), zorder=2.2)
                    for a, b, ink in ((0, both, 'white'), (both, v, INK)):
                        if b - a >= 6:
                            ax.text((a + b) / 2, y, f'{b - a:.0f}', ha='center', va='center_baseline', fontsize=FS(7.5), color=ink, zorder=5)
                elif v >= 6:
                    ax.text(left + v / 2, y, f'{v:.0f}', ha='center', va='center_baseline', fontsize=FS(7.5), color=INK, zorder=5)
                left += v
        ax.text(0, j * pitch - 0.29, f'winter {w + 1}, {names[w]}', ha='left', va='bottom', fontsize=FS(8), color=INK2)
        if w == WINTERS[-1]:                                 # what the dark part is, on the line of the winter's name
            ax.text(100, j * pitch - 0.29, 'both winters', ha='right', va='bottom', fontsize=FS(8), color=INK2)
            ax.add_patch(Rectangle((57.5, j * pitch - 0.31), 5.0, -0.09, facecolor=BOTH_FILL, edgecolor=CAT_EDGE[0], linewidth=LW(0.9), clip_on=False, zorder=5))
    ax.set_xlim(0, 100)
    ax.set_xticks(np.arange(0, 101, 25))
    ax.set_ylim((len(WINTERS) - 1) * pitch + 0.56 + (pitch - 1), -0.52)
    ax.set_yticks([t[0] for t in ticks])
    ax.set_yticklabels([t[1] for t in ticks], fontsize=FS(8))
    for t, label in zip(ticks, ax.get_yticklabels()):        # the combined bar is not a fifth method
        if t[1] == MMM_NAME:
            label.set_fontweight('bold')
    ax.set_xlabel('Percent chance (%)')
    ax.grid(False)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=FS(8), handlelength=0.9, columnspacing=0.6,
              handletextpad=0.3, borderaxespad=0.1)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(True)
    panel_title(ax, 'b', header_pad)

    # ---------------- (c) cross-model RPSS ----------------
    ax = fig.add_subplot(upper[1])
    xs = np.arange(len(WINTERS))
    low = 0.0
    skill = data + [skill_mmm]                               # the methods, then the MMM a little apart
    at = np.append(SKILL_STEP * np.arange(nd), SKILL_STEP * (nd - 1) + MMM_STEP)
    at = at - (at[0] + at[-1]) / 2
    markers = dict(observed_starts.METHODS)
    for d, dx in zip(skill, at):
        v = d['rpss']
        marker, ms = (MMM_MARKER, MS(MMM_MARKER_SIZE)) if d is skill_mmm else (markers[d['name']], observed_starts.marker_size(markers[d['name']]))
        ax.vlines(xs + dx, v[:, 1], v[:, 2], color=d['color'], lw=LW(1.4), alpha=0.6, zorder=2)
        ax.plot(xs + dx, v[:, 0], marker, ms=ms, color=d['color'], mec=SURFACE, mew=LW(0.8), zorder=3, label=d['name'])
        e = d['rpss_every'][:, 0]                            # the same score over every start: a dash, no range drawn
        ax.hlines(e, xs + dx - DASH_HALF_WIDTH, xs + dx + DASH_HALF_WIDTH, color=d['color'], lw=LW(1.6), zorder=3)
        if min(np.nanmin(v), np.nanmin(e)) < 0:              # a value or range below zero
            low = min(low, 0.2 * np.floor(min(np.nanmin(v), np.nanmin(e)) / 0.2))
    if low < 0:
        ax.axhline(0, color=INK2, lw=LW(0.8), zorder=1)
    ax.set_ylim(low, 1)
    ax.set_yticks(np.arange(low, 1.01, 0.2))
    ax.set_xlim(-0.6, len(WINTERS) - 0.4)
    ax.set_xticks(xs)
    ax.set_xticklabels([f'winter {w + 1}' for w in WINTERS])
    ax.set_ylabel('RPSS')
    ax.grid(axis='x', visible=False)
    panel_title(ax, 'c', header_pad)
    n_starts = max(d['starts'] for d in data)
    ax.annotate(f'{n_starts} {SKILL_NOTE}', xy=(0, 1), xycoords='axes fraction', xytext=(0, plt.rcParams['axes.titlepad']),
                textcoords='offset points', ha='left', va='baseline', fontsize=FS(7.5), color=INK2)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], ls='None', marker='_', ms=1.25 * observed_starts.marker_size('o'), mew=LW(1.6), color=INK2))
    legend = ax.legend(handles, labels + [EVERY_START_LABEL], loc='upper right', frameon=False, fontsize=FS(7.5), handletextpad=0.2, borderaxespad=0.2,
                       labelspacing=0.3)
    for t in legend.get_texts():                             # as in (b): the MMM is not a fifth method
        if t.get_text() == MMM_NAME:
            t.set_fontweight('bold')

    # ---------------- (d) the strong observed starts: what each method said and what followed ----------------
    R = observed_starts.scores()
    ax = fig.add_subplot(lower[0])
    now = {}
    for d in data:
        pk = [d['peak'][:, w][np.isfinite(d['peak'][:, w])] for w in WINTERS]
        now[d['name']] = np.array([[v.mean(), *np.percentile(v, [5, 25, 75, 95])] for v in pk])
    observed_starts.draw_ranges(ax, R, extra=(str(year), now), colors={d['name']: d['color'] for d in data}, band=BAND, surface=SURFACE)
    ax.set_xlabel(f'Year of the {S.START_LABEL} initialization')
    panel_title(ax, 'd')

    fig.savefig(out_png, dpi=200)
    fig.savefig(out_png.with_suffix('.pdf'))
    plt.close(fig)

    # ---------------- the numbers ----------------
    say(f'layout for PNAS: {SIZE[0]} x {height:g} in, font {font}')
    say(f'the figure names the start "{S.START_LABEL}" (title of (a), x label of (d); "{EVERY_START_LABEL}" in the legend of (c)): every method forecasts from the '
        f'monthly mean state of {calendar.month_name[month]}, as the NMME forecast initialized with observations to the end of that month')
    for d in data + [nmme]:
        d['report'](say)
    say(f'\nLa Nina in both winters {NUMBERS} (the share of members below {HALF[0]} K in both; drawn in the bars of winter {NUMBERS[-1]}): '
        + ', '.join(f'{d["name"]} {100 * both_la_nina(d["peak"]):.0f} %' for d in data))
    say(f'\n{MMM_NAME}, the combined bar of (b) (the mean of the methods\' shares, every method the same weight: '
        + ', '.join(f'{d["name"]} {x:.3f}' for d, x in zip(data, weight_mmm)) + '): odds (La Nina / neutral / El Nino, %) '
        + '; '.join(f'winter {w + 1} ' + ' / '.join(f'{100 * v:.1f}' for v in odds_mmm[w]) for w in WINTERS)
        + f'; La Nina in both winters {100 * both_mmm:.1f}')
    names_s, draws = mmm_sampling(data)
    say(f'  sampling range of the {MMM_NAME} bar: every method\'s members drawn again with replacement, each method at its own size ('
        + ', '.join(f'{d["name"]} {d["peak"].shape[0]}' for d in data) + f'), every method the same weight; {draws.shape[0]} resamples, seed {S.MMM_SEED}; '
        'share, standard deviation, [5 %, 95 %], [2.5 %, 97.5 %] (%); the spread of ensembles of these sizes with independent members, not the differences between the methods')
    for name, v in zip(names_s, draws.T):
        q = 100 * np.percentile(v, [5, 95, 2.5, 97.5])
        say(f'    {name:24s} {100 * v.mean():5.1f}, sd {100 * v.std():.2f}, [{q[0]:.1f}, {q[1]:.1f}], [{q[2]:.1f}, {q[3]:.1f}]')
    counts = ', '.join(f'{d["name"]}: {d["starts"]} starts' for d in skill)
    say(f'\nPanel (c), cross-model skill: {T["group"]} of Toride\'s {len(S.VALIDATION_RUNS)} validation runs ({counts}); MSESS and RPSS against the climatology of '
        f'each validation run, winters {NUMBERS}, value [5 %, 95 %]; the MSESS is not drawn; each method forecasts from the same {len(T["libraries"])} library runs of other models '
        f'(AI-MA: its analogs come from those runs, its networks were trained on K. Toride\'s {len(T["libraries"]) + len(T["left_out"])} library runs, '
        f'the {len(T["libraries"])} and {", ".join(r.split("_")[0] for r in T["left_out"])})')
    for d in skill:
        for key in ('msess', 'rpss'):
            v = d[key]
            say(f'  {d["name"]:6s} {key.upper():5s} ' + ' / '.join(f'{v[k, 0]:.2f} [{v[k, 1]:.2f}, {v[k, 2]:.2f}]' for k in range(v.shape[0]))
                + f'   ({d["row"]})')
    say(f'  the same scores over every October start of the validation runs ({max(d["starts_every"] for d in data)} starts), the same forecasts; '
        f'the RPSS is drawn in (c) as a dash of the method\'s color ("{EVERY_START_LABEL}" in the legend), without its range; the MSESS is not drawn')
    for d in skill:
        for key in ('msess', 'rpss'):
            v = d[key + '_every']
            say(f'  {d["name"]:6s} {key.upper():5s} ' + ' / '.join(f'{v[k, 0]:.2f} [{v[k, 1]:.2f}, {v[k, 2]:.2f}]' for k in range(v.shape[0])))
    methods = [k for k, _ in observed_starts.METHODS]
    say(f'\nPanel (d): observed October starts of {S.STRONG_SD:g} sd or more, {", ".join(str(y) for y in R["year"])}; NDJ of winters {NUMBERS}; observed (K) '
        + ' / '.join(str(np.round(R['o'][:, w], 2)) for w in range(2)) + '; observed values: each month is an anomaly from the 30 years before its own year, not before the start year')
    say(f'  AI-MA: his members are moved from his climatology ({S.TORIDE_FIXED_CLIM[0]}-{S.TORIDE_FIXED_CLIM[1]} for the starts before {S.TORIDE_FIXED_CLIM[1]}, then the 30 years that end with the start) '
        f'to the 30 years before the start, by the difference of the two climatologies of observed Nino3.4 (ERSSTv5): '
        + ', '.join(f'{y}: {v:+.2f} K' for y, v in zip(R['year'], R['ai_shift'][:, 0])) + f' (NDJ, the same in winters {NUMBERS})')
    for key in methods:
        st = R['S'][key]['stat']
        say(f'  {key:6s} mean (K) ' + ' / '.join(str(np.round(st[:, w, 0], 2)) for w in range(2)) + f'; observed within 25-75 % {R["S"][key]["inside"][0]} / {R["S"][key]["inside"][1]} of {R["o"].shape[0]}')
    for key in methods:
        st = R['S'][key]['stat']
        say(f'  {key:6s} 25-75 % (K), ' + '; '.join(f'winter {NUMBERS[w]}: ' + ', '.join(f'{st[r, w, 2]:.2f} to {st[r, w, 3]:.2f}' for r in range(st.shape[0])) for w in range(2)))
    say(f'  the start of {year} on the band (the forecast of (a) and (b), anomalies from {data[0]["clim"]}; no observed value): mean and 25-75 % (K), winters {NUMBERS}')
    for key in methods:
        say(f'  {key:6s} ' + ' / '.join(f'{now[key][w, 0]:.2f} ({now[key][w, 2]:.2f} to {now[key][w, 3]:.2f})' for w in range(2)))
    say(f'  for the text, not drawn (the five observed starts, winters {NUMBERS}; enso2026/observed_starts.py): RPSS at -0.5 / +0.5 K; forecast mean of the right sign; '
        f'most likely category = the one that followed; observed within 25-75 %')
    for key in methods:
        q = R['S'][key]
        say(f'  {key:6s} RPSS {q["rpss"][0]:.2f} / {q["rpss"][1]:.2f}; right sign {q["sign"][0]} / {q["sign"][1]}; right category {q["right"][0]} / {q["right"][1]}; within 25-75 % {q["inside"][0]} / {q["inside"][1]}')
    say(f'  "La Nina every time": RPSS {R["always"][0]:.2f} / {R["always"][1]:.2f}; right sign {R["always_sign"][0]} / {R["always_sign"][1]}; right category {R["always_right"][0]} / {R["always_right"][1]}')
    if len({d['clim'] for d in data}) > 1:
        raise ValueError('the methods are anomalies from different climatologies: ' + '; '.join(f'{d["name"]}: {d["clim"]}' for d in data))
    return text.getvalue()
