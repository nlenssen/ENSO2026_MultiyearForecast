"""Runs of the AI-analog library that neither the Pangeo cloud store nor the glade mirror holds completely
(sea level missing or short): download monthly tos and zos of the piControl run from ESGF, and enter the run
in WORK/ai_analogs/cmip6/candidates.json as local files, for process_run.py.

Files are found with the ESGF search API (the ORNL bridge), fetched over https from the first node that
answers, and checked against the size and SHA256 of their ESGF record.  They go to scratch
(RAW/<run>/<var>/) and can be deleted once the run is processed.

Usage:  python ai_analogs/fetch_esgf.py --runs EC-Earth3-LR_r1i1p1f1 CMCC-ESM2_r1i1p1f1 [--workers 6] [--version 20191228]
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

SEARCH = 'https://esgf-node.ornl.gov/esgf-1-5-bridge'
NODES = ('esgf-node.ornl.gov', 'eagle.alcf.anl.gov', 'esgf.ceda.ac.uk', 'esgf-data04.diasjp.net')     # in this order
RAW = Path('/glade/derecho/scratch/lenssen/ModelAnalogENSO_ai_analogs_esgf')
OUT = Path('/glade/work/lenssen/ModelAnalogENSO/ai_analogs/cmip6')
FIELDS = ('tos', 'zos')


def records(model, member, var, version=None):
    """{file name: [record of each node]} of the latest version (or of `version`), one grid (gr before gn)."""
    docs, offset = [], 0
    while True:
        q = dict(project='CMIP6', experiment_id='piControl', source_id=model, variant_label=member, variable_id=var,
                 table_id='Omon', type='File', distrib='true', limit=500, offset=offset, format='application/solr+json')
        if version is None:
            q['latest'] = 'true'
        with urllib.request.urlopen(f'{SEARCH}?{urllib.parse.urlencode(q)}', timeout=120) as r:
            resp = json.load(r)['response']
        docs += resp['docs']
        offset += len(resp['docs'])
        if not resp['docs'] or offset >= resp['numFound']:
            break
    if version is not None:
        docs = [d for d in docs if str(d.get('version')) == str(version)]
    grids = sorted({d['grid_label'][0] for d in docs})
    if not grids:
        raise ValueError(f'{model} {member} {var}: nothing on ESGF')
    grid = 'gr' if 'gr' in grids else grids[0]
    out = {}
    for d in docs:
        if d['grid_label'][0] == grid:
            out.setdefault(d['title'], []).append(d)
    return grid, out


def fetch(title, recs, folder):
    """Download one file from the first node that gives the right bytes; returns the path."""
    f = folder / title
    recs = sorted(recs, key=lambda d: NODES.index(d['data_node']) if d['data_node'] in NODES else len(NODES))
    size, sha = int(recs[0]['size']), recs[0]['checksum'][0].lower()
    if f.exists() and f.stat().st_size == size:
        return f
    err = ''
    for d in recs:
        url = next((u.split('|')[0] for u in d['url'] if u.endswith('HTTPServer')), None)
        if url is None:
            continue
        for attempt in range(2):
            try:
                h = hashlib.sha256()
                with urllib.request.urlopen(url, timeout=300) as r, open(f, 'wb') as o:
                    while True:
                        b = r.read(1 << 22)
                        if not b:
                            break
                        h.update(b)
                        o.write(b)
                if f.stat().st_size == size and h.hexdigest() == sha:
                    return f
                err = f'{d["data_node"]}: wrong size or checksum'
            except Exception as e:                                      # noqa: BLE001
                err = f'{d["data_node"]}: {type(e).__name__} {str(e)[:120]}'
                time.sleep(5)
    f.unlink(missing_ok=True)
    raise RuntimeError(f'{title}: {err}')


def main(runs, workers, version=None):
    for run in runs:
        model, member = run.rsplit('_', 1)
        entry = dict(model=run, member=member, source='glade', paths={}, role='ai_analogs', paper_name='', origin='ESGF download')
        grids = {}
        for var in FIELDS:
            t0 = time.time()
            grids[var], rec = records(model, member, var, version)
            folder = RAW / run / var
            folder.mkdir(parents=True, exist_ok=True)
            with cf.ThreadPoolExecutor(workers) as ex:
                files = list(ex.map(lambda kv: fetch(kv[0], kv[1], folder), sorted(rec.items())))
            entry['paths'][var] = [str(f) for f in sorted(files)]
            gb = sum(f.stat().st_size for f in files) / 1e9
            print(f'{run} {var}: {len(files)} files, {gb:.1f} GB, grid {grids[var]}, version {next(iter(rec.values()))[0].get("version")}, '
                  f'{time.time() - t0:.0f} s', flush=True)
        entry['grid'] = '/'.join(sorted(set(grids.values())))
        cand = json.loads((OUT / 'candidates.json').read_text())
        cand[run] = entry
        (OUT / 'candidates.json').write_text(json.dumps(cand, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--version', help='ESGF dataset version (e.g. 20191228) in place of the latest one')
    a = ap.parse_args()
    main(a.runs, a.workers, a.version)
