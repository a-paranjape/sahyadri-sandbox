#!/usr/bin/env python3
"""Rebuild missing comp_snapshot_<NNN>_subsample<p>_velocities.h5 files from the raw Gadget-4 snapshot.

    rebuild_velocities.py --raw <snapdir_NNN> --comp <run>/compressed --snap 42 --make 15,20,25 --test 1 --out DIR

The order of the particles is taken from the ids file of each subsample; the velocity of each ID comes from the raw
snapshot (12-bit codes in a table over all IDs: 52 GB for 2048^3). --test: subsamples whose velocities exist are made
the same way and must be identical, element by element, to the existing file. Only DIR is written.
"""
import argparse
import glob
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import Nbody_Compression as nc  # noqa: E402

VMAX = 5000.0


def main():
    """Command line; exit 1 if a test file differs or an ID is missing."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('raw', 'comp', 'out'):
        p.add_argument('--' + k, required=True)
    p.add_argument('--snap', type=int, required=True)
    p.add_argument('--make', required=True)
    p.add_argument('--test', default='1')
    p.add_argument('--npart', type=int, default=2048**3)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    table = np.full((a.npart, 3), 65535, np.uint16)
    files = sorted(glob.glob(f'{a.raw}/snapshot_{a.snap:03d}.*.hdf5'))
    n = 0
    for f in files:
        with h5py.File(f, 'r') as h:
            g = h['PartType1']
            if n == 0:
                print('raw z', h['Header'].attrs['Redshift'], 'files', h['Header'].attrs['NumFilesPerSnapshot'], len(files))
            m = g['ParticleIDs'].shape[0]
            for i in range(0, m, 1 << 26):
                ids = g['ParticleIDs'][i:i + (1 << 26)].astype(np.int64) - 1
                v = g['Velocities'][i:i + (1 << 26)]
                # as compression12bit.compress_12bit: float32 input, max_value a Python float
                table[ids] = np.round(np.clip((v / VMAX + 1) * 2047, 0, 4095)).astype(np.uint16)
            n += m
        print(os.path.basename(f), m, flush=True)
    assert n == a.npart, n
    assert table.max() <= 4095, 'IDs without a velocity'
    bad = False
    for job, subs in (('test', a.test), ('make', a.make)):
        for s in map(int, subs.split(',')):
            root = f'{a.comp}/subsample{s}/comp_snapshot_{a.snap:03d}_subsample{s}'
            with h5py.File(root + '_ids.h5', 'r') as h:
                ids = h['compressed_ids'][:].astype(np.int64) - 1
                attrs = dict(h.attrs)
            packed = np.empty((ids.size // 2 * 3, 3), np.uint8)
            for d in range(3):
                q = table[ids, d]
                packed[0::3, d] = q[0::2] & 0xFF
                packed[1::3, d] = (q[0::2] >> 8 & 15) | (q[1::2] & 15) << 4
                packed[2::3, d] = q[1::2] >> 4
            if job == 'test':
                with h5py.File(root + '_velocities.h5', 'r') as h:
                    old = h['compressed_velocities'][:]
                    same_attrs = {k: str(v) for k, v in h.attrs.items()} == {k: str(v) for k, v in attrs.items()}
                same = old.shape == packed.shape and bool((old == packed).all())
                print(f'test subsample {s}: identical {same}, bytes that differ {int((old != packed).sum()) if old.shape == packed.shape else -1}'
                      f' of {old.size}, attributes identical {same_attrs}', flush=True)
                bad |= not same
                if bad:
                    break
            else:
                out = f'{a.out}/comp_snapshot_{a.snap:03d}_subsample{s}'
                nc.save_compressed_data(out, packed, attrs, quant='velocities', verbose=False)
                with h5py.File(out + '_velocities.h5', 'r') as h:
                    ok = bool((h['compressed_velocities'][:] == packed).all())
                    print(f'made {out}_velocities.h5', h['compressed_velocities'].shape, h['compressed_velocities'].chunks,
                          h['compressed_velocities'].compression, 'read back', ok, flush=True)
                bad |= not ok
        if bad:
            break
    print('REBUILD', 'FAILED' if bad else 'OK')
    sys.exit(bad)


if __name__ == '__main__':
    main()
