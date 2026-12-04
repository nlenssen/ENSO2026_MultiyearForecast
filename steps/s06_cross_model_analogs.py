"""Step 6: the analogs of every October start of Toride's 8 validation runs in each of his 33 library runs (the MA
part of the cross-model skill)."""
from enso2026 import cross_model
from enso2026 import settings as S

if __name__ == '__main__':
    libraries = [cross_model._load(r) for r in S.LIBRARY_RUNS]
    for truth in S.VALIDATION_RUNS:
        print(cross_model.search(truth, libraries), flush=True)
