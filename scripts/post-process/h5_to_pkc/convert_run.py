#!/usr/bin/env python3
"""Convert the particle snapshots of an old Gadget r1 run (compressed HDF5) to .pkc with h5_to_pkc.

The HDF5 files are only read. Retention as for the pkdgrav3 runs: all particles of the snapshots in --full (the outputs
at z = 4.91 2.96 1.98 1.00 0.79 0.71 0.50 0.30 0.20 0.15 0.10 0.05 0), subsamples 1, 3 and 5 % of every other one.
Output: <out>/snap.<NNN>.s<PP>.0.pkc, NNN = snapshot number 000..100. A snapshot whose files all exist is skipped
(the converter gives a file its final name only after its checks passed), so an interrupted run is simply repeated. Checksums: sums/<NNN>.sha256.

    convert_run.py --run /storage/.../sims/sahyadri/default2048/r1 [--out DIR] [--snaps 0-100] [--threads 32]

Units in the files: positions Mpc/h (comoving), velocities peculiar km/s, IDs = pkdgrav3 lattice index. No potential.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

FULL = [10, 19, 28, 46, 52, 55, 64, 75, 82, 86, 90, 95, 100]
ALL = [1, 3, 5, 9, 10, 12, 15, 20, 25]
KEEP = [1, 3, 5]


def ranges(s):
    """'0-3,7' -> [0, 1, 2, 3, 7]."""
    out = []
    for t in s.replace('+', ',').split(','):
        a, _, b = t.partition('-')
        out += range(int(a), int(b or a) + 1)
    return out


def sha256(path):
    """SHA-256 of a file."""
    m = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''):
            m.update(b)
    return m.hexdigest()


def convert(a, snap):
    """Convert one snapshot; returns True on success (or if it is already there)."""
    src = os.path.join(a.run, 'compressed')
    keep = ALL if snap in a.full else KEEP
    prefix = os.path.join(a.out, f'snap.{snap:03d}')
    have = [p for p in keep if os.path.exists(f'{prefix}.s{p:02d}.0.pkc')]
    if len(have) == len(keep):
        print(f'snap {snap}: exists, skipped', flush=True)
        return True
    if have:
        print(f'snap {snap}: only subsamples {have} exist: not touched, check it', flush=True)
        return False
    j = json.load(open(os.path.join(src, f'comp_snapshot_{snap:03d}_info.json')))
    H, P = j['Header'], j['Parameters']
    cosmo = dict(h=P['HubbleParam'], H0=100 * P['HubbleParam'], Omega_m=P['Omega0'], Omega_lambda=P['OmegaLambda'],
                 Omega_b=P['OmegaBaryon'], redshift=H['Redshift'], scale_factor=H['Time'])
    note = {}
    if 'w0' in j['Config'] or 'w0' in P:
        # tabulated expansion history of the var_w runs: the header's w0 = -1, wa = 0 do not describe it
        note['dark_energy'] = f"tabulated E(a), parameter w0 = {P.get('w0', j['Config'].get('w0'))}; w0, wa of the header do not apply"
    info = json.dumps(dict(code='Gadget-4', code_git=H['Git_commit'], converter='h5_to_pkc', source=src, snapshot=snap,
                           sim=dict(name='/'.join(os.path.normpath(a.run).split('/')[-3:])),
                           ic=dict(seed=P['Seed'], power_spectrum=os.path.basename(P['PowerSpectrumFile'])),
                           position_note='rounded twice: HDF5 step 1.961 kpc/h, then this grid', cosmology=cosmo, **note))
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
        f.write(info)
    cmd = [a.tool, '--dir', src, '--snap', snap, '--out', prefix, '--keep', ','.join(map(str, keep)), '--a', repr(H['Time']),
           '--z', repr(H['Redshift']), '--om', P['Omega0'], '--ol', P['OmegaLambda'], '--h', P['HubbleParam'],
           '--ob', P['OmegaBaryon'], '--info', f.name, '--threads', a.threads, '--planes', a.planes]
    rc = subprocess.run([str(c) for c in cmd]).returncode
    os.unlink(f.name)
    if rc:
        return False
    names = [f'{prefix}.s{q:02d}.0.pkc' for q in keep]
    with cf.ThreadPoolExecutor(a.threads) as ex:
        sums = list(ex.map(sha256, names))
    with open(os.path.join(a.out, 'sums', f'{snap:03d}.sha256'), 'w') as f:
        f.writelines(f'{h}  {os.path.basename(n)}\n' for h, n in zip(sums, names))
    for n in names:
        os.chmod(n, 0o444)
    return True


def main():
    """Command line."""
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', required=True, help='run directory with compressed/')
    p.add_argument('--out', default='', help='output directory [<run>/pkc]')
    p.add_argument('--snaps', default='0-100')
    p.add_argument('--full', default=','.join(map(str, FULL)), help='snapshots kept with all particles')
    p.add_argument('--threads', type=int, default=int(os.environ.get('NCPUS', os.cpu_count())))
    p.add_argument('--planes', type=int, default=8)
    p.add_argument('--tool', default=os.path.join(here, 'h5_to_pkc'))
    a = p.parse_args()
    a.out = a.out or os.path.join(a.run, 'pkc')
    a.full = ranges(a.full)
    os.makedirs(os.path.join(a.out, 'sums'), exist_ok=True)
    bad = []
    for s in ranges(a.snaps):
        t = time.time()
        if not convert(a, s):
            bad.append(s)
        print(f'snap {s}: {time.time() - t:.0f} s', flush=True)
    print('CONVERT_RUN', 'FAILED ' + ','.join(map(str, bad)) if bad else 'OK', flush=True)
    sys.exit(bool(bad))


if __name__ == '__main__':
    main()
