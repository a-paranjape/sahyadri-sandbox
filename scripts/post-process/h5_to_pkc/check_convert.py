#!/usr/bin/env python3
"""Independent check of h5_to_pkc: the HDF5 files decoded with Nbody_Compression.py against the .pkc read with pkcreader.py.

    check_convert.py <run>/compressed SNAP <pkc prefix> [--sources 1,3] [--same-ids <other pkc prefix>]

Compares, for every particle of the given HDF5 subsamples that is in the .pkc files present: position (within one step),
velocity x sqrt(a) (exact to float32) and that none is missing. --same-ids: the 1 % file holds the same IDs as that of
another run (consistent sampling).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import Nbody_Compression as nc  # noqa: E402
from pkcreader import PkcSnapshot  # noqa: E402


def main():
    """Command line; exit 1 on a difference."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dir')
    p.add_argument('snap', type=int)
    p.add_argument('prefix')
    p.add_argument('--sources', default='1')
    p.add_argument('--same-ids', default='')
    a = p.parse_args()
    s = PkcSnapshot(a.prefix, partial=True)
    H = json.load(open(f'{a.dir}/comp_snapshot_{a.snap:03d}_info.json'))['Header']
    N, L = 2048, H['BoxSize']
    print('header: z %.6f (HDF5 %.6f), a %.6f, percents %s, particles %d, mpart %.6g (HDF5 %.6g)' % (
        s.redshift, H['Redshift'], s.scale, s.percents, s.count(), s.mpart, H['MassTable'][1] * 1e10))
    ok = abs(s.redshift - H['Redshift']) < 1e-9 and abs(s.mpart / (H['MassTable'][1] * 1e10) - 1) < 1e-3
    d = s.read(fields=('pos', 'vel', 'ids'), dtype=np.float64)
    ids = d['ids'].astype(np.int64)
    order = np.argsort(ids)
    sid = ids[order]
    print('duplicate IDs in the .pkc files:', int((np.diff(sid) == 0).sum()))
    ok &= not (np.diff(sid) == 0).any()
    share = s.count() / float(N)**3
    for src in map(int, a.sources.split(',')):
        root = f'{a.dir}/subsample{src}/comp_snapshot_{a.snap:03d}_subsample{src}'
        at = nc.load_compressed_data(root, load_quant=['attributes'])
        g = nc.decompress_nbody_data(root, src, at, load_quant=['ids'])['ids'].astype(np.int64) - 1
        g = (g % N * N + g // N % N) * N + g // N**2
        k = np.minimum(np.searchsorted(sid, g), len(sid) - 1)
        hit = sid[k] == g
        i = order[k[hit]]
        print(f'HDF5 subsample {src}: {hit.mean():.5f} of its particles in the .pkc files (expected {share:.5f})')
        ok &= abs(hit.mean() - share) < 1e-3 if share < 1 else bool(hit.all())
        x = nc.decompress_nbody_data(root, src, at, load_quant=['positions'])['positions'][hit]
        dx = (d['pos'][i] - x + L / 2) % L - L / 2
        print('   position difference kpc/h: mean', np.round(dx.mean(0) * 1e3, 4), 'rms %.4f max %.4f' % (dx.std() * 1e3, abs(dx).max() * 1e3))
        ok &= abs(dx).max() < 0.98e-3 + 1e-6 and abs(dx.mean(0)).max() < 0.02e-3
        del x, dx
        v = nc.decompress_nbody_data(root, src, at, load_quant=['velocities'])['velocities'][hit] * np.sqrt(H['Time'])
        dv = abs(d['vel'][i] - v).max()
        print('   velocity difference max %.2e km/s (peculiar; rms velocity %.1f km/s)' % (dv, v.std()))
        ok &= dv < 1e-3
    if a.same_ids:
        o = PkcSnapshot(a.same_ids, partial=True).read(fields=('ids',), subsamples=[1])['ids'].astype(np.int64)
        m = np.sort(s.read(fields=('ids',), subsamples=[1])['ids'].astype(np.int64))
        same = len(o) == len(m) and bool((np.sort(o) == m).all())
        print('1 % IDs identical to', os.path.basename(a.same_ids), 'of', a.same_ids.split('/')[-4:-2], ':', same)
        ok &= same
    print('CHECK', 'OK' if ok else 'FAILED')
    sys.exit(not ok)


if __name__ == '__main__':
    main()
