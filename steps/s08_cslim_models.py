"""Step 8: one CSLIM per library run of Toride's set (33), and the October starts of his 8 validation runs forecast by
each of them (the CSLIM part of the cross-model skill)."""
import os
from multiprocessing import Pool

from enso2026 import cslim_models
from enso2026 import settings as S

if __name__ == '__main__':
    with Pool(int(os.environ.get('NCPUS', 1))) as pool:
        for line in pool.imap(cslim_models.fit, S.LIBRARY_RUNS):
            print(line, flush=True)
    fits = {run: cslim_models.load_fit(run) for run in S.LIBRARY_RUNS}
    for truth in S.VALIDATION_RUNS:
        print(cslim_models.cross(truth, fits), flush=True)
