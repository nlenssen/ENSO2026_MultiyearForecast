"""Step 10: XRO forecasts: the 2026 forecast of the observation-trained XRO, the hindcasts of the strong observed
starts, and every October start of the validation runs forecast by the 33 library XROs.
    python steps/s10_xro_forecasts.py [forecast] [hindcasts] [cross]      (all three without arguments)"""
import os
import sys

from enso2026 import xro_forecasts

if __name__ == '__main__':
    parts = sys.argv[1:] or ['forecast', 'hindcasts', 'cross']
    if 'forecast' in parts:
        print(xro_forecasts.forecast_2026(), flush=True)
    if 'hindcasts' in parts:
        print(xro_forecasts.hindcasts(), flush=True)
    if 'cross' in parts:
        print(xro_forecasts.cross_model(int(os.environ.get('NCPUS', 1))), flush=True)
