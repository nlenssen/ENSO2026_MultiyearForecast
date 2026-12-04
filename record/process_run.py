"""One piControl run of the AI-analog library -> global 2x2 SST and sea-level anomalies, with the MA library's
chain (cmip6_process.py: cdo remapcon to 2x2, longest common stretch of whole years, dynamic sea level,
full-record climatology) pointed at this library's folders and without the MA library's minimum length.
The 31-year running climatology of the method is applied later, when the library is put on the 5-degree grid.

Usage:  python ai_analogs/process_run.py --run EC-Earth3_r1i1p1f1 [--workers 4]      (needs `module load cdo/2.5.2`)
"""
import argparse
import json
import shutil
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # the project folder
import cmip6_process as P                                    # noqa: E402
import config as C                                           # noqa: E402

P.OUT = C.WORK / 'ai_analogs' / 'cmip6'
P.SCRATCH = Path('/glade/derecho/scratch/lenssen/ModelAnalogENSO_ai_analogs')
P.MIN_YEARS = 60

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    try:
        st = P.process(a.run, a.workers)
    except Exception as e:                                              # noqa: BLE001
        traceback.print_exc()
        st = dict(model=a.run, ok=False, error=f'{type(e).__name__}: {str(e)[:500]}')
    finally:
        shutil.rmtree(P.SCRATCH / a.run, ignore_errors=True)
    (P.OUT / a.run).mkdir(parents=True, exist_ok=True)
    (P.OUT / a.run / 'status.json').write_text(json.dumps(st, indent=1))
    print(json.dumps(st, indent=1))
