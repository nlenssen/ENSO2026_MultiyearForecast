"""Step 13: the figures and the numbers behind them, from the figure inputs alone, into paper/."""
import datetime
import subprocess

from enso2026 import fig1, fig2
from enso2026 import settings as S


def code_version():
    git = lambda *a: subprocess.run(('git', '-C', str(S.CODE)) + a, capture_output=True, text=True)      # noqa: E731
    try:
        head = git('rev-parse', '--short', 'HEAD')
    except FileNotFoundError:                                # no git on this machine
        head = None
    if head is None or head.returncode != 0:                 # a copy of the files without their history
        return 'unknown (not a git checkout)'
    dirty = git('diff', '--quiet', 'HEAD', '--', '.', ':!paper').returncode != 0
    return head.stdout.strip() + (' + uncommitted changes' if dirty else '')


S.FIGURES.mkdir(parents=True, exist_ok=True)
text = (f'Numbers behind the two paper figures; written by steps/s13_figures.py on {datetime.date.today()}, code at commit {code_version()}\n'
        f'start month {S.START_MONTH:02d}, forecast year {S.START_YEAR}, library set expanded; winter 1 = the winter that starts with the forecast\n\n'
        '===================== Figure 1 (enso2026/fig1.py) =====================\n'
        + fig1.draw(S.FIGURES / 'fig1_context.png')
        + '\n===================== Figure 2 (enso2026/fig2.py) =====================\n'
        + fig2.draw(S.FIGURES / 'fig2_forecast.png'))
(S.FIGURES / 'numbers.txt').write_text(text)
print(text)
