"""Step 9: the indices of the XRO state: the observed ones (supplied file, SASD corrected), the monthly series of the
33 library and 8 validation runs of Toride's set, and the state at every October start of the validation runs."""
import os
from multiprocessing import Pool

from enso2026 import xro_indices
from enso2026 import settings as S

if __name__ == '__main__':
    print(xro_indices.observed(), flush=True)
    with Pool(int(os.environ.get('NCPUS', 1))) as pool:
        for line in pool.imap(xro_indices.run_series, S.LIBRARY_RUNS + S.VALIDATION_RUNS):
            print(line, flush=True)
    print(xro_indices.validation_states())
