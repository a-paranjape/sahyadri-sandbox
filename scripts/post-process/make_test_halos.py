#!/usr/bin/env python3
"""A small halo-stage input directory for testing compress_halo_outputs.py, check_compressed_halos.py and the Parquet
writer, made from the real 128^3 test catalogue in Test/halos/testTF128/r1 (1825 halos, 1825 trees, 5080 tree rows):

  <dst>/out_<snap>.trees     two snapshots (the second keeps the first 70 % of the halos)
  <dst>/out_<snap>.vahc      the real columns, rows in .trees order (the old test file was sorted differently)
  <dst>/out_<snap>.tens      synthetic tensor columns (fixed seed), rows in .trees order
  <dst>/out_<snap>.vpot      synthetic potential columns with a few NaN
  <dst>/trees/tree_0_0_<k>.dat  the trees split over NTILES files (as consistent-trees with BOX_DIVISIONS > 1),
  <dst>/trees/locations.dat, forests.list

usage: make_test_halos.py <dst> [--tiles N] [--text] [--src DIR]    (--text: .vahc/.tens/.vpot as text, default binary)
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import halo_table_io as H  # noqa: E402

SRC = os.path.join(HERE, '..', '..', 'Test', 'halos', 'testTF128', 'r1')


def read_text(path):
    """(header lines, rows as list of lines) of a text catalogue."""
    with open(path) as f:
        lines = f.read().splitlines()
    return [l for l in lines if l.startswith('#')], [l for l in lines if l and not l.startswith('#')]


def make(src, dst, tiles=3, binary=True, seed=7):
    """Write the test directory ``dst`` from the catalogue in ``src``; returns the list of snapshot numbers."""
    os.makedirs(os.path.join(dst, 'trees'), exist_ok=True)
    hdr, rows = read_text(os.path.join(src, 'out_9.trees'))
    ids = np.array([int(r.split()[1]) for r in rows])
    rng = np.random.default_rng(seed)
    snaps = {9: len(rows), 8: int(len(rows) * 0.7)}
    vh, vrows = read_text(os.path.join(src, 'out_9.vahc'))
    vnames = vh[1].lstrip('#').split()
    V = np.array([[float(x) for x in r.split()] for r in vrows])
    byid = {int(v[0]): v for v in V}
    for snap, n in snaps.items():
        with open(os.path.join(dst, 'out_%d.trees' % snap), 'w') as f:
            f.write('\n'.join(hdr + rows[:n]) + '\n')
        sid = ids[:n]
        # vahc: the real values in .trees order (float32 columns as vahc_fast writes them, ID as int64)
        dt = [(v, np.int64 if v == 'haloID' else np.float32) for v in vnames]
        arr = np.zeros(n, dtype=dt)
        for j, v in enumerate(vnames):
            arr[v] = [byid[int(i)][j] for i in sid]
        H.write(os.path.join(dst, 'out_%d.vahc' % snap), arr, vh[0] + '\n' + vh[1] + '\n', binary=binary)
        # tens: synthetic
        tn = ['haloID'] + ['T%s_%s' % (a, r) for r in ('R2', 'R4') for a in ('xx', 'xy', 'xz', 'yy', 'yz', 'zz')]
        arr = np.zeros(n, dtype=[(c, np.int64 if c == 'haloID' else np.float32) for c in tn])
        arr['haloID'] = sid
        for c in tn[1:]:
            arr[c] = rng.normal(size=n)
        H.write(os.path.join(dst, 'out_%d.tens' % snap), arr,
                '# Tidal tensors (synthetic test data)\n# ' + ' '.join(tn) + '\n', binary=binary)
        # vpot: synthetic, NaN in a few rows
        pn = ['haloID', 'Np_R1', 'phi_R1', 'phi_a0', 'phi_a1']
        arr = np.zeros(n, dtype=[(c, np.int64 if c in ('haloID', 'Np_R1') else np.float32) for c in pn])
        arr['haloID'] = sid
        arr['Np_R1'] = rng.integers(0, 10 ** 6, n)
        for c in pn[2:]:
            arr[c] = rng.normal(size=n)
        arr['phi_R1'][::97] = np.nan
        H.write(os.path.join(dst, 'out_%d.vpot' % snap), arr,
                '# Potential (synthetic test data)\n# ' + ' '.join(pn) + '\n', binary=binary)
    # trees: split the trees of tree_0_0_0.dat over tiles
    with open(os.path.join(src, 'trees', 'tree_0_0_0.dat')) as f:
        lines = f.read().splitlines()
    first = next(i for i, l in enumerate(lines) if l.strip().isdigit())      # the tree count line
    head = lines[:first]
    trees, cur = [], None
    for l in lines[first + 1:]:
        if l.startswith('#tree'):
            cur = [l]
            trees.append(cur)
        elif l.strip():
            cur.append(l)
    parts = np.array_split(np.arange(len(trees)), tiles)
    loc = ['#TreeRootID FileID Offset Filename Num_Halos Num_Bytes']
    for k, idx in enumerate(parts):
        name = 'tree_0_0_%d.dat' % k
        body, off = [], 0
        for i in idx:
            t = trees[i]
            txt = '\n'.join(t) + '\n'
            loc.append('%s %d %d %s %d %d' % (t[0].split()[1], k, off, name, len(t) - 1, len(txt)))
            off += len(txt)
            body += t
        with open(os.path.join(dst, 'trees', name), 'w') as f:
            f.write('\n'.join(head + ['%d' % len(idx)] + body) + '\n')
    with open(os.path.join(dst, 'trees', 'locations.dat'), 'w') as f:
        f.write('\n'.join(loc) + '\n')
    with open(os.path.join(src, 'trees', 'forests.list')) as f, open(os.path.join(dst, 'trees', 'forests.list'), 'w') as g:
        g.write(f.read())
    with open(os.path.join(dst, 'scales.txt'), 'w') as f:
        f.write('0.8\n1.0\n')
    return sorted(snaps)


def main():
    """Command line, see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument('dst')
    ap.add_argument('--tiles', type=int, default=3)
    ap.add_argument('--text', action='store_true')
    ap.add_argument('--src', default=SRC)
    a = ap.parse_args()
    print('snapshots', make(a.src, a.dst, a.tiles, binary=not a.text))


if __name__ == '__main__':
    main()
