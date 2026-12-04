"""Step 3: the control runs on the tropical Indo-Pacific box: the 42 runs of the forecast library, and the 33 library
and 8 validation runs of the cross-model test."""
import os
from multiprocessing import Pool

from enso2026 import library
from enso2026 import settings as S

if __name__ == '__main__':
    with Pool(int(os.environ.get('NCPUS', 1))) as pool:
        for line in pool.imap(library.build_expanded, S.EXPANDED):
            print(line, flush=True)
        for line in pool.imap(library.build_toride, S.LIBRARY_RUNS + S.VALIDATION_RUNS):
            print(line, flush=True)
