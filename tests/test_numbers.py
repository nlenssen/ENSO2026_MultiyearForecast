"""The figures and the numbers file again from the figure inputs (settings.FIGURE_INPUTS, the deposited bundle): both
figures are drawn into a temporary folder and must have the pixels of paper/*.png, and the numbers must be the lines
of paper/numbers.txt (except its first line, which holds the date and the commit).
    python -m pytest tests/test_numbers.py      or, without pytest:   python tests/test_numbers.py
"""
import tempfile
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np

from enso2026 import fig1, fig2
from enso2026 import settings as S

try:
    import pytest
except ImportError:
    pytest = None

if pytest is not None:
    pytestmark = pytest.mark.skipif(not S.FI_SCORES.exists(), reason=f'no figure inputs in {S.FIGURE_INPUTS}')


def section(lines, n):
    """The lines of the section of Figure n in a numbers file."""
    at = [i for i, s in enumerate(lines) if s.startswith('===================== Figure')]
    part = lines[at[n - 1] + 1:at[n] if n < len(at) else len(lines)]
    while part and part[-1] == '':
        part.pop()
    return part


def test_figures_and_numbers():
    stored = (S.FIGURES / 'numbers.txt').read_text().splitlines()
    with tempfile.TemporaryDirectory() as tmp:
        for n, (module, name) in enumerate(((fig1, 'fig1_context'), (fig2, 'fig2_forecast')), start=1):
            text = module.draw(Path(tmp) / f'{name}.png').splitlines()
            while text and text[-1] == '':
                text.pop()
            assert text == section(stored, n), f'the numbers of Figure {n} are not those of paper/numbers.txt'
            a, b = mpimg.imread(S.FIGURES / f'{name}.png'), mpimg.imread(Path(tmp) / f'{name}.png')
            assert a.shape == b.shape and np.array_equal(a, b), f'{name}.png is not the stored figure'


if __name__ == '__main__':
    test_figures_and_numbers()
    print('PASS: both figures and the numbers file are those of paper/')
