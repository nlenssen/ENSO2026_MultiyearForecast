"""Step 0: every file the chain starts from against its pinned size and sha256 (inputs/*.csv)."""
import os

from enso2026 import inputs

n, size, problems = inputs.check(workers=int(os.environ.get('NCPUS', 1)))
print(f'{n} files, {size / 1e9:.1f} GB: ' + ('all as pinned' if not problems else f'{len(problems)} problems'))
for p in problems:
    print('  ' + p)
raise SystemExit(1 if problems else 0)
