"""Monthly thetao files of the validation runs that glade lacks, from ESGF (size and SHA256 checked) into
common.EXTRA/<run>/thetao/.  Found 2026-11-25: one file, CanESM5 r1i1p2f1, years 5941-5950.

Usage:  python xro_validation/fetch_missing.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as X                                            # noqa: E402
from ai_analogs import fetch_esgf as F                        # noqa: E402

for run in X.RUNS:
    files = X.thetao_files(run)
    first, last, _ = X.kept_years(run)
    have = set()
    for a, b, _f in files:
        have.update(range(a, b + 1))
    lack = [y for y in range(first, last + 1) if y not in have]
    if not lack:
        print(f'{run}: every kept year {first}-{last} is on glade')
        continue
    print(f'{run}: years {lack[0]}-{lack[-1]} ({len(lack)}) are not on glade; asking ESGF')
    model, member = run.rsplit('_', 1)
    _grid, recs = F.records(model, member, 'thetao')
    for title, rs in sorted(recs.items()):
        span = Path(title).stem.rsplit('_', 1)[1]
        if any(int(span[:4]) <= y <= int(span[7:11]) for y in lack):
            folder = X.EXTRA / run / 'thetao'
            folder.mkdir(parents=True, exist_ok=True)
            f = F.fetch(title, rs, folder)
            print(f'  {f} ({f.stat().st_size / 1e9:.2f} GB, checksum right)')
