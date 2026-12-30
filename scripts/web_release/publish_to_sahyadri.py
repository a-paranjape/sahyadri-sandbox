#!/usr/bin/env python3
"""Prepare and send Sahyadri data (parquet halo catalogs, 1 % .pkc subsample) from the pawna archive to the
Sahyadri web server. Standard library only. Run on pawna.

Nothing is sent unless `push --execute` is given, and nothing goes live on its own: files land in a STAGING
directory on the server (mode 700, so Apache cannot serve it), and `promote` moves them into the served tree afterwards.
Nothing is ever deleted (no rsync --delete); the archive is only read. `promote` leaves files that are already live
alone; with --replace it overwrites them with the staged ones (corrected tables of a released run).

What is released
  legacy r1 (Gadget)   halos/sahyadri/<cosmo>/r1/parquet/out_<snap>_<type>.parquet        -> same path on the server
  covariance runs      halos/<STEM>/<cosmo>/r<N>/parquet/out_<snap>_<type>.parquet        -> halos/sahyadri/<cosmo>/r<N>/parquet/
  1 % subsample (pkc)  sims/<STEM>/<cosmo>/r<N>/snap.<step>.s01.<w>.pkc (step from snapnames.txt)
                                                                  -> sims/sahyadri/<cosmo>/r<N>/pkc/snap.<NNN>.s01.<w>.pkc
  NNN is the halo snapshot number (000..100), so users never see pkdgrav3 step numbers; the renamed files open with
  pkcreader.PkcSnapshot("snap.<NNN>", partial=True).

Commands (all take the same selection options)
  plan     list what would be sent: files, bytes, checksum source, missing files. No network.
  push     build a symlink farm of the selection and rsync it to the staging directory (dry run without --execute).
  verify   sha256sum -c of the staged files on the server (over ssh), against the checksums made by `plan`.
  promote  on the server: move the verified staged files into the served tree (dry run without --execute).
  catalog  write catalog.js for the website (what exists, per cosmology and realisation).

Selection
  --legacy COSMO[,COSMO...|all]   parquet of the r1 Gadget runs
  --cov r3,r4,r5 | r2-r9          covariance realisations (pkdgrav3); --cosmo default2048, --stem Sahyadri_L200N2048
  --snaps 0-100                   halo snapshot numbers
  --types basic,extended,vahc,tens  parquet types (those that exist are used)
  --full-snaps 82                 all subsample files (100 % of the particles) of these snapshots -> pkc_full/
  --no-parquet / --no-pkc
  --trees                         also parquet/trees/*.parquet (consistent-trees merger trees) of the legacy runs

Checksums come from the archive's state/<STEM>/<cosmo>/r<N>/SHA256SUMS where it has the file (all archived pkdgrav3
runs), and for the legacy r1 runs from SHA256SUMS and SHA256SUMS_trees beside their parquet/ directory, so no file is
read twice. Files without one are hashed only with --compute-missing (reads them once; cached in <work>/sums_cache.json).
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time

ARCHIVE = '/storage/shadab/sahyadri_sims'
SERVER = 'shadab@sahyadri.tifr.res.in'            # as in move_to_server.sh
LIVE = '/data/sahyadri_sims'                      # served tree (move_to_server.sh)
STAGING = '/data/.staging_sahyadri'                # mode 700 (Apache cannot read it), same filesystem as LIVE; /data is served
TYPES = ['basic', 'extended', 'vahc', 'tens']
LEGACY_COSMOS = ['default2048', 'var_As_m2048', 'var_As_p2048', 'var_h_m2048', 'var_h_p2048',
                 'var_ns_m2048', 'var_ns_p2048', 'var_Om_m2048', 'var_Om_p2048']


def parse_ranges(s, lo=0, hi=10**6):
    out = set()
    for tok in s.split(','):
        tok = tok.strip().lstrip('r')
        if not tok:
            continue
        m = re.fullmatch(r'(\d+)-r?(\d+)', tok)
        if m:
            out.update(range(int(m[1]), int(m[2]) + 1))
        else:
            out.add(int(tok))
    return sorted(v for v in out if lo <= v <= hi)


def read_sums(path):
    d = {}
    try:
        for line in open(path):
            h, _, p = line.rstrip('\n').partition('  ')
            if p:
                d[p] = h
    except OSError:
        pass
    return d


def legacy_sums(run_rel):
    """Checksums of a legacy r1 run ({archive path: sha256}) from the lists beside its parquet/ (paths relative to parquet/)."""
    d = {}
    for name in ('SHA256SUMS', 'SHA256SUMS_trees'):
        for p, h in read_sums(f'{ARCHIVE}/{run_rel}/{name}').items():
            d[f'{run_rel}/parquet/{os.path.normpath(p)}'] = h
    return d


def build(a):
    """-> (items, problems). item = dict(src, rel (archive path), dest (path under LIVE/STAGING), size, sha256|None, run)."""
    items, problems = [], []
    snaps = parse_ranges(a.snaps, 0, 100)
    types = a.types.split(',')
    runs = []   # (label, parquet_dir_rel, run_key, dest_cosmo, real, sums_path, snapnames_rel|None)
    if a.legacy:
        cosmos = LEGACY_COSMOS if a.legacy == 'all' else a.legacy.split(',')
        for c in cosmos:
            runs.append(dict(cosmo=c, real=1, legacy=True, pq=f'halos/sahyadri/{c}/r1/parquet', sums=None))
    for r in (parse_ranges(a.cov, 0) if a.cov else []):
        runs.append(dict(cosmo=a.cosmo, real=r, legacy=False, pq=f'halos/{a.stem}/{a.cosmo}/r{r}/parquet',
                         sums=f'{ARCHIVE}/state/{a.stem}/{a.cosmo}/r{r}/SHA256SUMS',
                         snapnames=f'sims/{a.stem}/{a.cosmo}/r{r}/snapnames.txt',
                         pkc=f'sims/{a.stem}/{a.cosmo}/r{r}/compressed'))
    cache = {}
    cpath = os.path.join(a.work, 'sums_cache.json')
    if os.path.exists(cpath):
        cache = json.load(open(cpath))
    for run in runs:
        tag = f"{run['cosmo']}/r{run['real']}"
        sums = read_sums(run['sums']) if run['sums'] else legacy_sums(os.path.dirname(run['pq']))
        if not a.no_parquet:
            for n in snaps:
                for t in types:
                    rel = f"{run['pq']}/out_{n}_{t}.parquet"
                    src = f'{ARCHIVE}/{rel}'
                    if not os.path.isfile(src):
                        if t != 'tens':      # tens parquet is not made for every run
                            problems.append(f'missing {rel}')
                        continue
                    items.append(dict(src=src, rel=rel, run=tag, size=os.path.getsize(src),
                                      dest=f"halos/sahyadri/{run['cosmo']}/r{run['real']}/parquet/out_{n}_{t}.parquet",
                                      sha256=sums.get(rel) or cache.get(rel)))
        if a.trees and run['legacy']:
            tdir = f"{ARCHIVE}/{run['pq']}/trees"
            found = sorted(f for f in os.listdir(tdir) if f.endswith('.parquet')) if os.path.isdir(tdir) else []
            if not found:
                problems.append(f'{tag}: no tree files')
            for f in found:
                rel = f"{run['pq']}/trees/{f}"
                items.append(dict(src=f'{ARCHIVE}/{rel}', rel=rel, run=tag, size=os.path.getsize(f'{ARCHIVE}/{rel}'),
                                  dest=f"halos/sahyadri/{run['cosmo']}/r{run['real']}/parquet/trees/{f}",
                                  sha256=sums.get(rel) or cache.get(rel)))
        if not a.no_pkc and not run['legacy']:
            try:
                names = [l.strip() for l in open(f"{ARCHIVE}/{run['snapnames']}") if l.strip()]
            except OSError:
                problems.append(f"no snapnames.txt for {tag}: 1 % subsample skipped")
                names = []
            for n in snaps:
                if n >= len(names):
                    problems.append(f'{tag}: snapnames.txt has no line for snapshot {n}')
                    continue
                step = names[n]
                found = sorted(f for f in os.listdir(f"{ARCHIVE}/{run['pkc']}") if re.fullmatch(rf'snap\.{step}\.s01\.\d+\.pkc', f)) \
                    if os.path.isdir(f"{ARCHIVE}/{run['pkc']}") else []
                if not found:
                    problems.append(f'{tag}: no 1 % file for snapshot {n} (step {step})')
                for f in found:
                    w = f.split('.')[3]
                    rel = f"{run['pkc']}/{f}"
                    src = f'{ARCHIVE}/{rel}'
                    items.append(dict(src=src, rel=rel, run=tag, size=os.path.getsize(src),
                                      dest=f"sims/sahyadri/{run['cosmo']}/r{run['real']}/pkc/snap.{n:03d}.s01.{w}.pkc",
                                      sha256=sums.get(rel) or cache.get(rel)))
        for n in (parse_ranges(a.full_snaps, 0, 100) if a.full_snaps and not run['legacy'] else []):
            # all subsamples (100 % of the particles) of one snapshot -> pkc_full/
            names = [l.strip() for l in open(f"{ARCHIVE}/{run['snapnames']}") if l.strip()]
            found = sorted(f for f in os.listdir(f"{ARCHIVE}/{run['pkc']}") if re.fullmatch(rf'snap\.{names[n]}\.s\d+\.\d+\.pkc', f))
            if len(found) < 9:
                problems.append(f'{tag}: full snapshot {n}: only {len(found)} subsample files')
            for f in found:
                _, _, sp, w, _ = f.split('.')
                rel = f"{run['pkc']}/{f}"
                src = f'{ARCHIVE}/{rel}'
                items.append(dict(src=src, rel=rel, run=tag, size=os.path.getsize(src),
                                  dest=f"sims/sahyadri/{run['cosmo']}/r{run['real']}/pkc_full/snap.{n:03d}.{sp}.{w}.pkc",
                                  sha256=sums.get(rel) or cache.get(rel)))
    return items, problems


def fill_sums(items, a):
    miss = [i for i in items if not i['sha256']]
    if not miss:
        return
    if not a.compute_missing:
        return
    os.makedirs(a.work, exist_ok=True)
    cpath = os.path.join(a.work, 'sums_cache.json')
    cache = json.load(open(cpath)) if os.path.exists(cpath) else {}

    def h(i):
        m = hashlib.sha256()
        with open(i['src'], 'rb') as f:
            for b in iter(lambda: f.read(8 << 20), b''):
                m.update(b)
        return i, m.hexdigest()
    done = 0
    with cf.ThreadPoolExecutor(a.threads) as ex:
        for i, s in ex.map(h, miss):
            i['sha256'] = cache[i['rel']] = s
            done += 1
            if done % 20 == 0:
                json.dump(cache, open(cpath, 'w'))
                print(f'  hashed {done}/{len(miss)}', file=sys.stderr)
    json.dump(cache, open(cpath, 'w'))


def write_lists(items, a):
    os.makedirs(a.work, exist_ok=True)
    sums = os.path.join(a.work, 'SHA256SUMS.release')
    with open(sums, 'w') as f:
        for i in sorted(items, key=lambda x: x['dest']):
            if i['sha256']:
                f.write(f"{i['sha256']}  {i['dest']}\n")
    return sums


def cmd_plan(a):
    items, problems = build(a)
    fill_sums(items, a)
    sums = write_lists(items, a)
    by = {}
    for i in items:
        b = by.setdefault(i['run'], dict(n=0, gb=0.0, nsum=0, pq=0, pkc=0))
        b['n'] += 1
        b['gb'] += i['size'] / 1e9
        b['nsum'] += bool(i['sha256'])
        b['pkc' if i['dest'].endswith('.pkc') else 'pq'] += 1
    print(f"{'run':24s} {'files':>6s} {'parquet':>8s} {'pkc':>5s} {'GB':>9s} {'checksums':>10s}")
    for k, b in by.items():
        print(f"{k:24s} {b['n']:6d} {b['pq']:8d} {b['pkc']:5d} {b['gb']:9.1f} {b['nsum']:5d}/{b['n']}")
    tot = sum(i['size'] for i in items) / 1e12
    print(f'total {len(items)} files, {tot:.2f} TB;  checksums: {sum(bool(i["sha256"]) for i in items)} known; list: {sums}')
    if any(not i['sha256'] for i in items):
        print('some files have no checksum (legacy r1): rerun with --compute-missing to hash them (reads each file once)')
    for p in problems[:30]:
        print('PROBLEM', p)
    if len(problems) > 30:
        print(f'... {len(problems) - 30} more problems')
    return items, problems


def farm(items, a):
    """Symlink tree of the selection under <work>/farm (dest layout); rsync -L follows the links."""
    root = os.path.join(a.work, 'farm')
    for i in items:
        d = os.path.join(root, i['dest'])
        os.makedirs(os.path.dirname(d), exist_ok=True)
        if os.path.islink(d):
            os.unlink(d)
        if not os.path.exists(d):
            os.symlink(i['src'], d)
    return root


def cmd_push(a):
    items, problems = cmd_plan(a)
    if problems and not a.allow_problems:
        sys.exit('refusing to push with problems (fix them or pass --allow-problems)')
    root = farm(items, a)
    sums = os.path.join(a.work, 'SHA256SUMS.release')
    cmd = ['rsync', '-rLt', '--partial', '--chmod=F644,D755', '--info=progress2,stats1', '--human-readable']
    if a.bwlimit:
        cmd += [f'--bwlimit={a.bwlimit}']
    if not a.execute:
        cmd += ['-n']
    dest = f'{a.staging}/' if a.server == 'local' else f'{a.server}:{a.staging}/'     # 'local': test into a directory
    cmd += ['-e', 'ssh -o ServerAliveInterval=30', root + '/', dest]
    print('\n' + ' '.join(shlex.quote(c) for c in cmd))
    if not a.execute:
        print('(dry run: rsync -n lists what it would send; add --execute to send)')
    r = subprocess.run(cmd)
    if r.returncode == 0 and a.execute:
        tgt = f'SHA256SUMS.release.{time.strftime("%Y%m%d_%H%M%S")}'
        subprocess.run(['rsync', '-t', sums, f'{a.staging}/{tgt}' if a.server == 'local' else f'{a.server}:{a.staging}/{tgt}'], check=True)
    return r.returncode


def cmd_verify(a):
    sums = os.path.join(a.work, 'SHA256SUMS.release')
    if not os.path.exists(sums):
        sys.exit('no checksum list: run plan first')
    remote = f'cd {shlex.quote(a.staging)} && sha256sum -c --quiet -'
    r = subprocess.run(['bash', '-c', remote] if a.server == 'local' else ['ssh', a.server, remote], stdin=open(sums))
    print('verify:', 'all staged files match' if r.returncode == 0 else 'MISMATCH or missing files (see above)')
    return r.returncode


def cmd_promote(a):
    items, _ = build(a)
    dests = sorted(i['dest'] for i in items)
    script = ('set -e\ncd %s\n' % shlex.quote(a.staging)
              + ''.join(f'D={shlex.quote(os.path.dirname(a.live + "/" + d))}; mkdir -p "$D" && chmod 755 "$D" "$D/.." && '
                        f'mv {"-f" if a.replace else "-n"} {shlex.quote(d)} {shlex.quote(a.live + "/" + d)}\n' for d in dests))
    if not a.execute:
        print(script[:2000], '...' if len(script) > 2000 else '')
        print(f'(dry run: {len(dests)} files would be moved from {a.staging} to {a.live}; '
              + ('--replace: live files of the same name are OVERWRITTEN)' if a.replace else 'mv -n never overwrites)'))
        return 0
    return subprocess.run(['bash', '-s'] if a.server == 'local' else ['ssh', a.server, 'bash -s'], input=script.encode()).returncode


def cmd_catalog(a):
    items, _ = build(a)
    runs = {}
    for i in items:
        c, r = i['run'].split('/')
        e = runs.setdefault(i['run'], dict(cosmo=c, real=int(r[1:]), parquet=set(), pkc=set(), snaps=set()))
        m = re.search(r'out_(\d+)_(\w+)\.parquet', i['dest'])
        if m:
            e['parquet'].add(m[2]); e['snaps'].add(int(m[1]))
        m = re.search(r'snap\.(\d+)\.s01', i['dest'])
        if m:
            e['pkc'].add(1); e['snaps'].add(int(m[1]))
    out = [dict(cosmo=e['cosmo'], real=e['real'], halos_parquet=sorted(e['parquet'], key=TYPES.index),
                pkc_sub=sorted(e['pkc']), snaps=[min(e['snaps']), max(e['snaps'])] if e['snaps'] else [])
           for e in runs.values()]
    path = a.out or os.path.join(a.work, 'catalog_new.json')
    json.dump(out, open(path, 'w'), indent=1)
    print(f'wrote {path}: {len(out)} runs')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd', choices=['plan', 'push', 'verify', 'promote', 'catalog'])
    p.add_argument('--legacy', default='', help='cosmologies of the r1 Gadget runs (comma list or "all")')
    p.add_argument('--cov', default='', help='covariance realisations, e.g. r3,r4,r5 or 2-9')
    p.add_argument('--cosmo', default='default2048')
    p.add_argument('--stem', default='Sahyadri_L200N2048')
    p.add_argument('--snaps', default='0-100')
    p.add_argument('--types', default=','.join(TYPES))
    p.add_argument('--full-snaps', default='', help='snapshots whose subsamples (100 %% of the particles) are sent to pkc_full/')
    p.add_argument('--no-parquet', action='store_true')
    p.add_argument('--no-pkc', action='store_true')
    p.add_argument('--trees', action='store_true', help='also the merger-tree parquet files of the legacy runs')
    p.add_argument('--replace', action='store_true', help='promote: overwrite files that are already live')
    p.add_argument('--compute-missing', action='store_true')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--work', default=os.path.expanduser('~/sahyadri_release'), help='scratch for lists, farm, cache')
    p.add_argument('--server', default=SERVER)
    p.add_argument('--staging', default=STAGING)
    p.add_argument('--live', default=LIVE)
    p.add_argument('--bwlimit', default='', help='rsync --bwlimit (KB/s or with suffix, e.g. 50M)')
    p.add_argument('--execute', action='store_true', help='really send / move (default is a dry run)')
    p.add_argument('--allow-problems', action='store_true')
    p.add_argument('--out', default='')
    a = p.parse_args()
    if not (a.legacy or a.cov):
        p.error('select something: --legacy and/or --cov')
    rc = {'plan': lambda: cmd_plan(a) and 0, 'push': lambda: cmd_push(a), 'verify': lambda: cmd_verify(a),
          'promote': lambda: cmd_promote(a), 'catalog': lambda: cmd_catalog(a) or 0}[a.cmd]()
    sys.exit(rc or 0)


if __name__ == '__main__':
    main()
