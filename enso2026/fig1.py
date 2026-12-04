"""Figure 1: the 2026 El Nino among the observed strong events, how those events evolved, and how the chance of
La Nina afterward grows with the size of the El Nino in the models.

    (a) observed Nino3.4 (ERSSTv5) of the start month (October) in every year from FIRST_YEAR, as an anomaly from
        the 30 years before; the starts of STRONG_SD standard deviations or more (obs.start_table) are light red,
        the latest start is red; a dashed line marks STRONG_SD sd in kelvin
    (b) observed Nino3.4 (3-month means) of those events, aligned on the El Nino peak (0 = the January after the
        start, so winters 2 and 3 are centered on +1 and +2; the dotted line is the start): the latest in red, the
        earlier ones each in its own color; winters 2 and 3 are shaded as in Figure 2; thin dashed lines at -0.5
        and +0.5 K
    (c) every October of the control runs of the library: the share followed by La Nina in winter 2 ("1+ year La
        Nina"), and by La Nina in both winters 2 and 3 ("2+ year"), against the size of the start in the run's own
        standard deviations.  La Nina is a winter value below -0.5 K in the run's own kelvin.  Running window of
        +-FIG1_HALF_WIDTH sd; every run has the same weight, as in the MA forecast: the share of a window is the
        mean of the runs' own shares, over the runs with a start in it; bands = 5-95 % from resampling whole runs;
        dashed = the same shares over all Octobers; dashed red line = the size of the latest observed start
Winters are numbered from 1 = the winter that starts with the forecast.

draw() reads settings.FIGURE_INPUTS only, writes the figure as .png and .pdf and returns the numbers behind it.
"""
import functools
import io

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea

from . import grid, obs, plotstyle, winter
from . import settings as S
from .plotstyle import FS, INK2, LW, MONTH

RED, RED_LIGHT = '#e34948', '#f2a9a8'                         # El Nino: the latest start, the earlier strong starts
GRAY, GRAY_LINE, BAND = '#c9c8c3', '#8a8985', '#efeeea'
C_ONE, C_TWO = '#5598e7', '#0d366b'                           # La Nina: one winter, two winters (two steps of one blue)
WINTERS = S.FORECAST_WINTERS     # indices of the shaded winters: winters 2 and 3
TITLES = {'a': 'How extreme is the current El Niño?',
          'b': 'How have previous strong El Niños evolved?',
          'c': 'Does a strong El Niño\nincrease the chance of La\nNiñas in climate models?'}
TITLE_SIZE = 7
SIZE = (4.68, 2.2)               # the printed size (inches): the figure is placed at 1:1 in a PNAS Brief Report
# The panels in inches from the lower left corner of the figure (left, bottom, width, height): (a) is a strip above
# (b), (c) has the full height.  Placed by hand, so that the saved figure has exactly SIZE.
A_TICKS = (-1.5, 0, 1.5, 3)      # the labeled values of the strip of (a), in kelvin
BOX = {'a': (0.46, 1.595, 2.40, 0.42), 'b': (0.46, 0.29, 2.40, 0.97), 'c': (3.28, 0.29, 1.36, 1.49)}
OBSERVED = S.FI_OBSERVED
MODEL_STARTS = S.FI_MODEL_STARTS


def model_curves(rng):
    """Shares of La Nina against the size of the start, every run the same weight: in each window the mean, over
    the runs with a start in it, of each run's own share (a run with one start in the window counts as much as a
    run with fifty).  Bootstrap over runs: the same mean with whole runs drawn with replacement."""
    d = xr.open_dataset(MODEL_STARTS).load()
    cat = np.where(d.truth_peak.values < -S.HALF_K, -1, 0)
    z = d.start_z.values.astype(np.float64)
    one = cat[:, 1] == -1
    two = (cat[:, 1] == -1) & (cat[:, 2] == -1)
    three = (cat[:, 1] == -1) & (cat[:, 2] == -1) & (cat[:, 3] == -1)
    model = d.model_index.values.astype(np.int64)
    nm = d.sizes['model']
    centers = S.FIG1_CENTERS
    w = np.vstack([np.ones(nm), rng.multinomial(nm, np.full(nm, 1.0 / nm), size=S.FIG1_N_BOOT)])
    per_run = np.bincount(model, minlength=nm).astype(np.float64)
    clim = tuple(float((np.bincount(model, weights=x.astype(np.float64), minlength=nm) / per_run).mean()) for x in (one, two, three))
    out = dict(center=centers, n=np.zeros(centers.size, dtype=int), nm=np.zeros(centers.size, dtype=int),
               one=np.full((centers.size, 3), np.nan), two=np.full((centers.size, 3), np.nan),
               three=np.full((centers.size, 3), np.nan), clim=clim, n_all=z.size, n_models=nm, largest=[None] * centers.size)
    for k, c in enumerate(centers):
        sel = np.abs(z - c) <= S.FIG1_HALF_WIDTH
        cnt = np.bincount(model[sel], minlength=nm).astype(np.float64)
        has = cnt > 0
        out['n'][k] = sel.sum()
        out['nm'][k] = has.sum()
        out['largest'][k] = (str(d.model.values[int(cnt.argmax())]), int(cnt.max()))
        if out['n'][k] < S.FIG1_MIN_STARTS or out['nm'][k] < S.FIG1_MIN_MODELS:
            continue
        for name, x in (('one', one), ('two', two), ('three', three)):
            hit = np.bincount(model[sel], weights=x[sel].astype(np.float64), minlength=nm)
            share = np.where(has, hit / np.where(has, cnt, 1.0), 0.0)        # each run's own share; 0 where it has no start
            with np.errstate(invalid='ignore', divide='ignore'):
                r = (w @ share) / (w @ has.astype(np.float64))               # the mean over the runs that have one
            out[name][k] = r[0], *np.nanquantile(r[1:], [0.05, 0.95])
    return out


def la_nina_pairs(value, first, last):
    """value: {year of a winter's November: winter value in K}.  Over the winters first to last, where a winter
    without a value is not a La Nina: the number of winters, the number of La Nina winters, the winters without a
    value, and the first years of the pairs of winters in a row that are both La Nina (three in a row: two pairs)."""
    yrs = np.arange(first, last + 1)
    v = np.array([value.get(int(y), np.nan) for y in yrs])
    la = np.where(np.isfinite(v), v < -S.HALF_K, False)
    return yrs.size, int(la.sum()), int((~np.isfinite(v)).sum()), [int(y) for y, k in zip(yrs[:-1], la[:-1] & la[1:]) if k]


def fixed_winters(year, month, raw, first, last):
    """Observed winter values as anomalies from one fixed climatology, the years first to last:
    {year of the winter's November: value}.  year, month, raw: a monthly Nino3.4 record of whole years, not an anomaly."""
    years = np.unique(year)
    table = np.full((years.size, 12), np.nan)
    for i, y in enumerate(years):
        table[i, month[year == y] - 1] = raw[year == y]
    season = grid.seasonal_mean((table - table[(years >= first) & (years <= last)].mean(axis=0)).ravel())
    out = {}
    for i, y in enumerate(years):
        trio = season[i * 12 + 10: i * 12 + 13]                          # Nov, Dec, Jan centers
        if trio.size == 3 and np.isfinite(trio).all():
            out[int(y)] = float(winter.of_trio(trio))
    return out


def draw(out_png):
    text = io.StringIO()
    say = functools.partial(print, file=text)
    month = S.START_MONTH
    rng = np.random.default_rng(S.FIG1_SEED)
    # ---------------- observed ----------------
    ds = xr.open_dataset(OBSERVED).load()
    record = obs.start_table(ds.n34_year.values, ds.n34_month.values, ds.nino34_raw.values, month)      # year, size, anomaly, winters 1-3
    starts = record[record[:, 0] >= S.FIRST_YEAR]
    yrs, z, anom = starts[:, 0].astype(int), starts[:, 1], starts[:, 2]
    latest = int(yrs[-1])
    lead = ds.lead.values
    wl = winter.winter_leads(month)
    obs_of = lambda y: ds.nino34_obs.sel(event=y).values     # noqa: E731  observed 3-month means around a start
    obs_all = ds.nino34_obs.values
    events = [int(y) for y, s in zip(yrs, z) if s >= S.STRONG_SD and y != latest]
    if len(events) > len(plotstyle.EVENT_COLORS):
        raise ValueError('more earlier events than colors')
    color = {y: RED_LIGHT for y in events}
    color[latest] = RED

    font = plotstyle.apply()
    fig = plt.figure(figsize=SIZE)
    place = lambda k: fig.add_axes([BOX[k][0] / SIZE[0], BOX[k][1] / SIZE[1], BOX[k][2] / SIZE[0], BOX[k][3] / SIZE[1]])     # noqa: E731

    # ---------------- (a) the start month in every year ----------------
    ax = place('a')
    ax.axhline(0, color=INK2, lw=LW(0.8), zorder=1)
    ax.bar(yrs, anom, width=0.78, color=[color.get(int(y), GRAY) for y in yrs], lw=0, zorder=2)
    cutoff = S.STRONG_SD * float(anom[-1] / z[-1])           # the size that makes a start strong, in kelvin
    ax.axhline(cutoff, color=GRAY_LINE, lw=LW(0.7), ls=(0, (4, 3)), zorder=1)
    ax.text(S.FIRST_YEAR - 0.6, cutoff, f'{S.STRONG_SD:g} sd', ha='left', va='bottom', color=GRAY_LINE, fontsize=FS(7.5))
    ax.set_xlim(S.FIRST_YEAR - 1, latest + 1)
    ax.set_yticks(A_TICKS)
    ax.set_yticklabels([f'{v:g}'.replace('-', '−') for v in A_TICKS])
    ax.set_ylabel(f'{MONTH[month - 1]}\nNiño3.4 (°C)')
    ax.grid(axis='x', visible=False)
    ax.set_title(f'(a) {TITLES["a"]}', fontsize=TITLE_SIZE)

    # ---------------- (b) the events, aligned on the El Nino peak ----------------
    ax = place('b')
    peak = 1.0 + (1 if month == 12 else 0)                            # January after the start: the peak of the El Nino
    t = (month - 1 + lead) / 12.0 - peak                              # years from the El Nino peak
    for w in WINTERS:
        ax.axvspan(*((month - 1 + v) / 12.0 - peak for v in winter.winter_span(month)[w]), color=BAND, lw=0, zorder=0)
    ax.axhline(0, color=INK2, lw=LW(0.8), zorder=1)
    ax.axvline((month - 1) / 12.0 - peak, color=INK2, lw=LW(0.8), ls=(0, (2, 2)), zorder=1)
    for v in (-S.HALF_K, S.HALF_K):                                   # the La Nina and El Nino lines
        ax.axhline(v, color=GRAY_LINE, lw=LW(0.7), ls=(0, (4, 3)), zorder=1)
    ecolor = {y: plotstyle.EVENT_COLORS[k] for k, y in enumerate(events)}
    for y in events + [latest]:
        ax.plot(t, obs_of(y), color=RED if y == latest else ecolor[y], lw=LW(2.2 if y == latest else 1.4), zorder=5 if y == latest else 3)
    ax.text(0.03, 0.95, str(latest), transform=ax.transAxes, ha='left', va='top', color=RED, fontsize=FS(9), fontweight='bold')
    cells = []                                                        # the years in the colors of their lines, one row
    for k, y in enumerate(events):
        cells.append(TextArea(str(y), textprops=dict(color=ecolor[y], fontsize=FS(8.5), fontweight='bold')))
        if k < len(events) - 1:
            cells.append(TextArea(', ', textprops=dict(color=GRAY_LINE, fontsize=FS(8.5))))
    ax.add_artist(AnchoredOffsetbox(loc='upper right', child=HPacker(children=cells, pad=0, sep=0, align='baseline'), frameon=False,
                                    borderpad=0.55, pad=0))
    ax.set_xlim(-2, 3.2)
    ax.set_xticks(np.arange(-2, 4))
    ax.set_xticklabels(['−2', '−1', '0', '+1', '+2', '+3'])
    ax.set_xlabel('Year relative to El Niño peak')
    ax.set_ylabel('3-month mean\nNiño3.4 (°C)')
    ax.set_title(f'(b) {TITLES["b"]}', fontsize=TITLE_SIZE)

    # ---------------- (c) chance of La Nina against the size of the start, models ----------------
    M = model_curves(rng)
    ax = place('c')
    # "1+ year La Nina" = La Nina in winter 2 (whatever follows), "2+ year" = in winters 2 and 3 (whatever follows).
    # Three winters in a row (winters 2-4) are computed and printed, not drawn.
    for name, col, clim, label in (('one', C_ONE, M['clim'][0], '1+ year La Niña'), ('two', C_TWO, M['clim'][1], '2+ year La Niña')):
        v = 100 * M[name]
        ax.axhline(100 * clim, color=col, lw=LW(1.0), ls=(0, (2, 2)), alpha=0.8, zorder=1)
        ax.fill_between(M['center'], v[:, 1], v[:, 2], color=col, alpha=0.18, lw=0, zorder=2)
        ax.plot(M['center'], v[:, 0], color=col, lw=LW(2.0), zorder=3, label=label)
    z_latest = float(z[-1])
    ax.axvline(z_latest, color=RED, lw=LW(1.8), ls=(0, (4, 2)), zorder=4)
    ax.text(z_latest - 0.07, 22, f'{MONTH[month - 1]}\n{latest}', color=RED, fontsize=FS(8.5), fontweight='bold', ha='right', va='center',
            linespacing=1.15, zorder=5)
    ok = np.isfinite(M['one'][:, 0])
    ax.set_xlim(M['center'][ok][0], max(M['center'][ok][-1], z_latest + 0.1))
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_xticks(np.arange(1, 4))
    ax.set_xlabel(f'Year 0 {MONTH[month - 1]} Niño3.4 (sd)')
    ax.set_ylabel('Chance (%)')
    handles, labels = ax.get_legend_handles_labels()
    handles += [Line2D([], [], color=INK2, lw=LW(1.0), ls=(0, (2, 2)))]
    labels += ['climatology']
    ax.legend(handles, labels, loc='upper left', frameon=False, fontsize=FS(8), handlelength=1.8, borderaxespad=0.3)
    ax.set_title(f'(c) {TITLES["c"]}', fontsize=TITLE_SIZE, linespacing=1.2)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_png.with_suffix('.pdf'))
    plt.close(fig)

    # ---------------- the numbers behind the figure ----------------
    say(f'layout for PNAS: {SIZE[0]} x {SIZE[1]} in, font {font}')
    say(f'\n(a) ERSSTv5, {MONTH[month - 1]} {S.FIRST_YEAR}-{latest}; anomaly and size against the 30 years before each year')
    order = np.argsort(-anom)
    say('   largest: ' + ', '.join(f'{yrs[i]} {anom[i]:.2f} K ({z[i]:.2f} sd)' for i in order[:8]))
    say(f'   events of {S.STRONG_SD:g} sd or more before {latest}: ' + ', '.join(f'{y} ({z[list(yrs).index(y)]:.2f} sd)' for y in events)
        + f'; {latest}: {anom[-1]:.2f} K, {z_latest:.2f} sd')
    pos = wl + int(-lead[0])
    say(f'(b) {S.WINTER_SEASON} mean (K) of winters 2 and 3 (winter 1 = the El Nino winter; each month is an anomaly from the 30 years before its own year): '
        + '; '.join(f'{int(r[0])}: {r[4]:.2f}, {r[5]:.2f}' for r in starts if int(r[0]) in events))
    quart = np.quantile(winter.winter_value(np.nan_to_num(obs_all), pos)[np.isfinite(obs_all[:, pos[0]]).all(axis=-1), 0], [0.25, 0.75])
    la_nina = -S.HALF_K
    say(f'    observed winters 2, 3, 4 after each event (K; La Nina = below {la_nina:g} K; the lower quartile of the observed '
        f'{S.WINTER_SEASON} means is {quart[0]:.2f} K):')
    for y in events:
        pk = winter.winter_value(obs_of(y), pos)[1:]
        run = 0
        for x in pk:
            if x < la_nina:
                run += 1
            else:
                break
        say(f'      {y}: ' + ', '.join(f'{x:5.2f}' for x in pk) + f'   La Nina winters in a row from winter 2: {run}')
    # How often two winters in a row are both La Nina in the observations: every winter from DOUBLE_FIRST_YEAR to the
    # winter that begins with the latest start, which is not yet observed and is counted as not La Nina.
    first = S.DOUBLE_FIRST_YEAR
    name = lambda y: f'{y}/{(y + 1) % 100:02d}'                # noqa: E731  a winter by the year of its November
    n, n_la, n_missing, pairs = la_nina_pairs({int(r[0]): r[3] for r in record}, first, latest)
    fixed = [(a, b, len(la_nina_pairs(fixed_winters(ds.n34_year.values, ds.n34_month.values, ds.nino34_raw.values, a, b), first, latest)[3]))
             for a, b in ((first, latest - 1), S.REFERENCE_CLIM)]
    say(f'    observed La Nina in two winters in a row, winters {name(first)} to {name(latest)} ({n} winters, {n_missing} not yet observed and counted as '
        f'not La Nina; winter values as above, each month an anomaly from the 30 years before its own year): La Nina winters {n_la} of {n}; pairs of '
        f'winters in a row that are both La Nina: {len(pairs)} of {n - 1} ({100 * len(pairs) / (n - 1):.1f} %): '
        + ', '.join(f'{name(y)}+{name(y + 1)}' for y in pairs)
        + '; with one fixed climatology in place of the sliding one: ' + ', '.join(f'{a}-{b}: {k} of {n - 1}' for a, b, k in fixed))
    say(f'(c) {M["n_models"]} control runs (expanded), {M["n_all"]} Octobers; La Nina = below {la_nina:g} K in each run\'s own kelvin; '
        f'window +-{S.FIG1_HALF_WIDTH} sd; every run the same weight (the mean of the runs\' own shares, over the runs with a start in the window; '
        f'5-95 % from resampling whole runs); shares over all Octobers, the same way: '
        f'{100 * M["clim"][0]:.0f} % (winter 2), {100 * M["clim"][1]:.1f} % (winters 2-3), {100 * M["clim"][2]:.1f} % (winters 2-4)')
    say('   size   starts  models   1+ year [5 %, 95 %]     2+ year [5 %, 95 %]     3+ year [5 %, 95 %]')
    nearest = lambda c: int(np.argmin(np.abs(M['center'] - c)))     # noqa: E731  the window whose center is nearest a size
    k_latest = nearest(z_latest)
    for k in sorted({nearest(c) for c in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5)} | {k_latest}):
        a, b, d = 100 * M['one'][k], 100 * M['two'][k], 100 * M['three'][k]
        say(f'   {M["center"][k]:4.2f}  {M["n"][k]:6d}  {M["nm"][k]:6d}   {a[0]:5.0f} [{a[1]:3.0f}, {a[2]:3.0f}]       {b[0]:5.0f} [{b[1]:3.0f}, {b[2]:3.0f}]       '
            f'{d[0]:5.1f} [{d[1]:4.1f}, {d[2]:4.1f}]' + (f'   <- the window nearest the size of {latest}, {z_latest:.2f} sd' if k == k_latest else ''))
    near = [k for k in range(M['center'].size) if abs(M['center'][k] - M['center'][k_latest]) <= S.FIG1_HALF_WIDTH + 1e-9 and np.isfinite(M['one'][k, 0])]
    say(f'   the windows within {S.FIG1_HALF_WIDTH} sd of that one ({M["center"][near[0]]:.2f} to {M["center"][near[-1]]:.2f} sd): 1+ year from '
        f'{100 * M["one"][near, 0].min():.0f} to {100 * M["one"][near, 0].max():.0f} %, 2+ year from {100 * M["two"][near, 0].min():.0f} to {100 * M["two"][near, 0].max():.0f} %; '
        f'the run with most starts in the window of {latest}: {M["largest"][k_latest][0]}, {M["largest"][k_latest][1]} of {M["n"][k_latest]}')
    return text.getvalue()
