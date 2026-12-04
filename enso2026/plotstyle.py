"""Style of the two figures: built at their printed size for a PNAS Brief Report, with 6-8 pt type in Liberation
Sans (the metrics of Arial and Helvetica) and fonts embedded in the PDF as TrueType.  The font files are those of
third_party/fonts on every machine, so that the figures do not depend on the fonts installed.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                              # noqa: E402
from matplotlib import font_manager                          # noqa: E402

from . import settings as S                                  # noqa: E402

INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
# ColorBrewer's Set1: the four methods and NMME in Figure 2; the five earlier events of Figure 1 (b) in the order of
# their years (without the red, the color of the latest event there; the brown of the 9-class Set1 in its place)
METHOD_COLORS = {'MA': '#377eb8', 'AI-MA': '#ff7f00', 'CSLIM': '#984ea3', 'XRO': '#4daf4a', 'NMME': '#e41a1c'}
EVENT_COLORS = ['#377eb8', '#4daf4a', '#984ea3', '#ff7f00', '#a65628']
SEASON = ['DJF', 'JFM', 'FMA', 'MAM', 'AMJ', 'MJJ', 'JJA', 'JAS', 'ASO', 'SON', 'OND', 'NDJ']
MONTH = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October',
         'November', 'December']


def apply():
    """Set the matplotlib defaults of the figures; returns the name of the font in use."""
    fm = font_manager.fontManager
    fm.ttflist = [f for f in fm.ttflist if f.name != 'Liberation Sans']      # not a copy of the font installed on the machine
    for f in sorted(S.FONT_DIR.glob('LiberationSans-*.ttf')):
        fm.addfont(str(f))
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 8, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
        'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': GRID, 'grid.color': GRID,
        'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
        'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'axes.axisbelow': True, 'axes.linewidth': 0.6, 'grid.linewidth': 0.5,
        'xtick.major.size': 0, 'ytick.major.size': 0, 'xtick.major.pad': 2, 'ytick.major.pad': 2, 'axes.labelpad': 2.5, 'axes.titlepad': 3.5})
    return font_manager.FontProperties(fname=font_manager.findfont(font_manager.FontProperties(family=['sans-serif'], style='normal', weight='normal'))).get_name()


# The sizes in the figure scripts are those of a screen-size draft; these bring them to the printed size.
def FS(x):
    """Font size: type between 6 and 8 pt."""
    return float(min(max(round(0.78 * x, 1), 6.0), 8.0))


def LW(x):
    """Line width."""
    return max(0.72 * x, 0.4)


def MS(x):
    """Marker size."""
    return 0.72 * x
