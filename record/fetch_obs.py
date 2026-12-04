"""Download the observation files that are not on glade (public NOAA servers, no login).

    GODAS sea level   https://downloads.psl.noaa.gov/Datasets/godas/sshg.YYYY.nc   (1980-present)
    ERSSTv5 months    https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/netcdf/ersst.v5.YYYYMM.nc
                      (only months after the end of the CAS copy on glade)
Usage:  python fetch_obs.py --through 2026-11      # refreshes the current GODAS year and new ERSST months
        python fetch_obs.py --through 2026-10 --all-godas   # every GODAS year from 1980
"""
import argparse
import re
import urllib.request

import config as C


def get(url, dest):
    req = urllib.request.Request(url, headers={'User-Agent': 'python-urllib'})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
    except Exception as e:                                   # noqa: BLE001  (report and move on)
        print(f'  not available: {url}  ({e})')
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(f'  {dest}  {len(data) / 1e6:.2f} MB')
    return True


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--through', required=True, help='last month wanted, YYYY-MM')
    ap.add_argument('--all-godas', action='store_true', help='download every GODAS year, not just the last')
    a = ap.parse_args()
    y1, m1 = (int(x) for x in a.through.split('-'))

    for y in range(1980 if a.all_godas else y1, y1 + 1):
        get(f'https://downloads.psl.noaa.gov/Datasets/godas/sshg.{y}.nc', C.RAW / 'GODAS' / f'sshg.{y}.nc')

    base = sorted((C.CAS_OBS / 'sst').glob('ersstv5.185401-*.nc'))[-1]
    end = re.search(r'-(\d{4})(\d{2})\.nc$', base.name)
    k = int(end.group(1)) * 12 + int(end.group(2))           # first month after the glade copy
    while k <= y1 * 12 + m1 - 1:
        y, m = k // 12, k % 12 + 1
        get(f'https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/netcdf/ersst.v5.{y}{m:02d}.nc',
            C.RAW / 'ERSSTv5' / f'ersst.v5.{y}{m:02d}.nc')
        k += 1
