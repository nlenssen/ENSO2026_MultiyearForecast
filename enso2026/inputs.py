"""The files the chain starts from, as pinned in inputs/*.csv: their paths for the steps, and their check.

    start_files.csv         set, name, kind, field, path, bytes, sha256
    raw_files.csv           group, path, bytes, sha256
    third_party_files.csv   group, path, bytes, sha256
No step looks for "the latest file" in a folder: it reads the files listed here, and step s00 checks each of
them against its size and sha256.
"""
import csv
import hashlib
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

from . import settings as S

LISTS = ('start_files.csv', 'raw_files.csv', 'third_party_files.csv')


@lru_cache(maxsize=None)
def rows(name):
    with open(S.INPUT_LISTS / name, newline='') as f:
        return tuple(csv.DictReader(f))


def start_file(group, name, field):
    """The start file of one field ('tos', 'zos' or 'd20') of a model of the set `group` ('expanded') or of a run
    of Toride's sets ('toride_library', 'toride_validation')."""
    hit = [r for r in rows('start_files.csv') if (r['set'], r['name'], r['field']) == (group, name, field)]
    if len(hit) != 1:
        raise KeyError(f'start_files.csv: {len(hit)} files for {group} / {name} / {field}')
    return Path(hit[0]['path'])


def raw_files(group):
    """The raw observation files of a group, in the order of the list (by name: by month)."""
    hit = [Path(r['path']) for r in rows('raw_files.csv') if r['group'] == group]
    if not hit:
        raise KeyError(f'raw_files.csv: no group {group}')
    return hit


def _check(row):
    f = Path(row['path'])
    if not f.exists():
        return f'missing: {f}'
    if f.stat().st_size != int(row['bytes']):
        return f'size {f.stat().st_size} against {row["bytes"]}: {f}'
    h = hashlib.sha256()
    with open(f, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 24), b''):
            h.update(block)
    return None if h.hexdigest() == row['sha256'] else f'sha256 differs: {f}'


def check(workers=1):
    """Every pinned file against its size and sha256: (number of files, bytes, list of problems)."""
    todo = [r for name in LISTS for r in rows(name)]
    supplied = {r['path'] for r in rows('third_party_files.csv')}
    problems = [f'not in third_party_files.csv: {f}' for f in (S.AI_FILE, S.AI_FILE_FIRST, S.AI_VALIDATION_FILE, S.XRO_INDICES_FILE,
                                                               S.XRO_SUPPLIED_FORECAST, S.NMME_FILE) if str(f) not in supplied]
    with Pool(workers) as pool:
        problems += [p for p in pool.imap_unordered(_check, todo, chunksize=4) if p]
    return len(todo), sum(int(r['bytes']) for r in todo), problems
