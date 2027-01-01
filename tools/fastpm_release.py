#!/usr/bin/env python3
"""Move the products of a finished FastPM 2048^3 run into the Sahyadri archive layout.

    fastpm_release.py RR [--go]        (without --go: checks and the plan only)

From /storage/shadab/fastpm_dev/prod2048/r<RR>_v50 to /storage/shadab/sahyadri_sims/{sims,halos}/FastPM_L200N2048/default2048/r<RR>:
  run/snap.*.pkc  -> sims/.../compressed/    renamed (same file system), a symbolic link left at the old path
  pq/             -> halos/.../parquet/      renamed, the old pq becomes a link to it
  configuration, logs, P(k), comparisons     copied to sims/.../ (the originals stay)
The raw halo files (run/halos) stay in fastpm_dev. Refuses a run that is not complete, or a destination that exists.
Released files and directories are made read-only, as the archive's.
"""
import argparse
import glob
import os
import shutil
import sys
import time

DEV = '/storage/shadab/fastpm_dev/prod2048'
ROOT = '/storage/shadab/sahyadri_sims'
STEM = 'FastPM_L200N2048/default2048'
PKD = 'Sahyadri_L200N2048/default2048'
TABLES = ('basic', 'extended', 'vahc', 'tens')
NOUT, NPKC = 101, 101 * 3 * 128

README = """FastPM_L200N2048/default2048/r{rr}: FastPM run, the partner of the pkdgrav3 run {pkd}/r{rr}
Released {date} by tools/fastpm_release.py (repository sahyadri-sandbox) from {src}

Same as the pkdgrav3 run: cosmology, box (200 Mpc/h), 2048^3 particles, initial conditions (iSeed {seed}), the 101 outputs
(step numbers, output <snap> = line <snap> of snapnames.txt, a and z in output_steps.txt) and the particle IDs.

Code: FastPM with the on-the-fly halo finder halo_otf, build v50 (md5 of the sources and the binary: source_md5.txt), B = 2, 67 time steps
(run.lua). Approximate (particle-mesh) gravity: compare with the pkdgrav3 run before using small scales; cmp2048/, pkbins_tables/.

Here (sims/)
  compressed/       snap.<step>.s0p1|s0p2|s0p5.<rank>.pkc: 0.8 % of the particles (0.1 + 0.2 + 0.5 %, each in 128 files), the same
                    IDs at every output, all of them in the 1 % subsample (s01) of the pkdgrav3 run. No full snapshots.
                    Read: PkcSnapshot('compressed/snap.<step>', partial=True) (scripts/post-process/pkcreader.py)
  powerspec/        P(k) of the full particle set from FastPM, one file per time step (name = a)
  cmp2048/          comparison with the pkdgrav3 run: matter P(k), r(k), particle displacements and velocities, halos
  pkbins_tables/    host power in mass bins, both codes
  run.lua, tables.lua, source_md5.txt, run.log, run.time, mem*.tsv, convert.log, summary.txt
Halos ({halos}/parquet/)
  out_<snap>_basic|extended|vahc|tens.parquet, <snap> = 0-100 as for the pkdgrav3 run; the same table and column names, plus
  some FastPM columns. Not Rockstar, so read this before comparing:
  - haloes are FOF groups split and measured by halo_otf; FastPM has no subhalo finder (only a few % of the rows have pid >= 0);
  - Mvir, Rvir and Mpeak are calibrated to pkdgrav3/Rockstar with a mass map from 512^3 twin runs ({cal});
    Mvir_fastpm, Rvir_fastpm are FastPM's own. M200b, M200c, M500c, M2500c are FastPM's own, not calibrated;
  - rs (concentration) is drawn from the pkdgrav3 distribution at fixed mass and environment, not measured;
  - rows with Mvir = 0 did not reach the virial density: select Mvir > 0;
  - some columns are not available (T/|U|, Mvir_all).
  The origin of every column (fastpm, calibrated, painted, unavailable) is in the 'data_model' metadata of each file.
  Halo IDs are not those of the pkdgrav3 run. No merger trees, no FITS.
Not released: the raw halo files (fofso, links, vahc, vpot, tens), {src}/run/halos.
"""


def main():
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('rr', type=int)
    p.add_argument('--go', action='store_true')
    a = p.parse_args()
    src = '%s/r%d_v50' % (DEV, a.rr)
    sim, halo = ('%s/%s/%s/r%d' % (ROOT, t, STEM, a.rr) for t in ('sims', 'halos'))
    pkd = '%s/sims/%s/r%d' % (ROOT, PKD, a.rr)
    err = []
    rc = open(src + '/fastpm_rc').read().split() if os.path.exists(src + '/fastpm_rc') else ['none']
    if rc[0] != '0':
        err.append('fastpm_rc = %s' % rc[0])
    summ = open(src + '/summary.txt').read()
    for t in ('convert rc=0', ', 0 files differ', 'pk rc=0', 'halo rc=0', 'pkc_cmp_v2 rc=0', 'pkbins rc=0', ' done '):
        if t not in summ:
            err.append('summary.txt has no "%s"' % t)
    if 'local copy kept' in summ:
        err.append('the job kept its local copy: a copy to NFS was not complete')
    steps = open(src + '/run/snapnames.txt').read().split()
    if steps != open(pkd + '/snapnames.txt').read().split() or len(steps) != NOUT:
        err.append('snapnames.txt differs from the pkdgrav3 run')
    pkc = sorted(glob.glob(src + '/run/snap.*.pkc'))
    if len(pkc) != NPKC:
        err.append('%d .pkc files, expected %d' % (len(pkc), NPKC))
    if any(os.path.islink(f) for f in pkc) or os.path.islink(src + '/pq'):
        err.append('links found: released already?')
    for s in steps:
        if not os.path.exists('%s/run/snap.%s.done' % (src, s)):
            err.append('no snap.%s.done' % s)
    for t in TABLES:
        n = sum(os.path.getsize(f) > 0 for f in glob.glob('%s/pq/out_*_%s.parquet' % (src, t)))
        if n != NOUT:
            err.append('%d %s tables' % (n, t))
    if glob.glob(src + '/pq/*.part') + glob.glob(src + '/run/*.part'):
        err.append('.part files present')
    seed = [l.split('=')[1].strip() for l in open(src + '/run.lua') if l.startswith('pkdgrav3_seed')][0]
    pseed = [l.split()[2] for l in open(pkd + '/p.par') if l.split()[:1] == ['iSeed']][0]
    if seed != pseed:
        err.append('seed %s, pkdgrav3 iSeed %s' % (seed, pseed))
    for d in (sim, halo):
        if os.path.exists(d):
            err.append('%s exists' % d)
    if os.stat(src).st_dev != os.stat(ROOT).st_dev:
        err.append('not one file system')
    size = sum(os.path.getsize(f) for f in pkc)
    pqs = sorted(glob.glob(src + '/pq/*'))
    psize = sum(os.path.getsize(f) for f in pqs)
    print('r%d seed %s: %d .pkc files %d bytes -> %s/compressed; %d files of pq %d bytes -> %s/parquet' % (
        a.rr, seed, len(pkc), size, sim, len(pqs), psize, halo))
    if err:
        sys.exit('NOT RELEASED: ' + '; '.join(err))
    if not a.go:
        print('checks passed; add --go to move')
        return
    os.umask(0o022)
    os.makedirs(sim + '/compressed')
    os.makedirs(sim + '/powerspec')
    os.makedirs(halo)
    for f in pkc:
        new = '%s/compressed/%s' % (sim, os.path.basename(f))
        os.rename(f, new)
        os.symlink(new, f)
    os.rename(src + '/pq', halo + '/parquet')
    os.symlink(halo + '/parquet', src + '/pq')
    for f in ('run.lua', 'tables.lua', 'source_md5.txt', 'run.log', 'run.time', 'mem.tsv', 'meminfo.tsv', 'convert.log',
              'drain.log', 'summary.txt', 'run/snapnames.txt'):
        shutil.copy2('%s/%s' % (src, f), sim)
    shutil.copy2(pkd + '/output_steps.txt', sim)
    for f in glob.glob(src + '/run/powerspec_*.txt'):
        shutil.copy2(f, sim + '/powerspec')
    for d in ('cmp2048', 'pkbins_tables'):
        shutil.copytree('%s/%s' % (src, d), '%s/%s' % (sim, d))
    cal = [w for l in open(src + '/convert.log') for w in l.replace('"', ' ').split() if w.startswith('/') and 'cpaint' in w and w.endswith('.json')]
    txt = README.format(rr=a.rr, pkd=PKD, date=time.strftime('%Y-%m-%d'), src=src, seed=seed, halos=halo, cal=cal[0] if cal else 'see convert.log')
    for d in (sim, halo):
        with open(d + '/README.txt', 'w') as fh:
            fh.write(txt)
    new = glob.glob(sim + '/compressed/*.pkc')
    npq = glob.glob(halo + '/parquet/*')
    ok = (len(new), sum(map(os.path.getsize, new)), len(npq), sum(map(os.path.getsize, npq))) == (len(pkc), size, len(pqs), psize)
    ok &= all(os.path.exists(f) for f in pkc + pqs)        # the old paths, through the links
    for top in (sim, halo):
        for d, _, files in os.walk(top, topdown=False):
            for f in files:
                os.chmod(os.path.join(d, f), 0o444)
            os.chmod(d, 0o555)
    print('RELEASE', 'OK' if ok else 'FAILED: numbers or sizes differ')
    sys.exit(not ok)


if __name__ == '__main__':
    main()
