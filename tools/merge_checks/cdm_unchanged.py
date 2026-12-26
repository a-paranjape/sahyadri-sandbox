#!/usr/bin/env python3
"""After merging run-manager and run-manager-sidm: check that CDM set-ups and the manager's handling of the
production plan are what run-manager gives, and show what an SIDM set-up gets. Changes nothing outside a new
temporary directory (printed at the end; delete it afterwards).

    python3 tools/merge_checks/cdm_unchanged.py OLD NEW [--python PY] [--plan PLAN]

OLD: a checkout of run-manager before the merge (e.g. ``git worktree add /tmp/rm_old origin/run-manager``).
NEW: the merged checkout. PY: a Python with the pipeline's packages, for setup_production.py (default: this one).
PLAN: a copy of the production plan (pawna ``~/.sahyadri_mgr/planned_runs.txt``); without it check 2 is skipped.

1. ``setup_production.py`` of OLD and NEW for 11 CDM configurations (pawna, swarm, pegasus with GPUs, leap; doubles),
   every file written and the stdout, with checkout paths, roots and times normalised. Expected differences (25 Dec
   2026, run-manager 4326444 against run-manager-sidm): the run.conf lines ``DM_MODEL=cdm`` and ``DPROF=0`` and the
   ``dprof`` entry of postprocess.sh.
2. ``manager.py``: ``read_plan`` and ``Manager.plan_setup`` for every line of PLAN (ssh and subprocess stubbed:
   nothing runs). Expected: the same names and set-up commands for every line.
3. ``post_site_conf.py`` of OLD and NEW for their own swarm r81 run.conf of check 1 (post site pride). Expected
   differences: the comment that lists the stages, and NEW's DM_MODEL and DPROF lines of run.conf (``DPROF_NCPU``
   etc. rewritten for pride: 20 cores, 160gb).
4. NEW for the SIDM run ``default2048_sidm1/r81`` on swarm: the run.conf lines naming the install, the build and the
   resources, and the SIDM lines of p.par. Expected: ``PKD_IO_ROOT`` = the site's SIDM install (``SITES['swarm']
   ['pkd_sidm']``), ``SIM_BUILD`` commented out (an SIDM install has only ``build/``), ``DM_MODEL=sidm``.
"""
import argparse
import difflib
import importlib.util
import os
import re
import shlex
import subprocess
import sys
import tempfile
import types

KZ = '"0 0.05 0.1 0.15 0.2 0.3 0.5 0.7137 0.8 1.0 1.9821 2.9563 4.9089"'
CDM = [
    '--site pawna --cosmo default --N 2048 --L 200 --real 5 --keep-full-z %s --keep-pct 9' % KZ,
    '--site pawna --cosmo default --N 512 --L 200 --real 1 --keep-full-z %s --keep-pct 9' % KZ,
    '--site pawna --cosmo default --N 512 --L 1000 --real 1',
    '--site swarm --queue workq --cosmo default --N 2048 --L 200 --real 81',
    '--site swarm --queue workq --cosmo default --N 2048 --L 200 --real 6 --keep-full-z %s --keep-pct 9' % KZ,
    '--site swarm --queue workq --cosmo default --N 128 --L 100 --real 1 --sim-nodes 2 --rs-nodes 2',
    '--site swarm --queue workq --cosmo default --N 2048 --L 200 --real 7 --no-int-pos',
    '--site pegasus --queue regular --cosmo default --N 2048 --L 200 --real 2 --sim-nodes 4 --rs-batch 0',
    '--site pegasus --queue regular --cosmo default --N 1600 --L 200 --real 2 --sim-gpu --sim-nodes 2 --rs-batch 0 '
    '--keep-full-z %s' % KZ,
    '--site pegasus --queue regular --cosmo default --N 128 --L 100 --real 1 --sim-gpu --sim-nodes 2',
    '--site leap --queue workq --cosmo default --N 2048 --L 200 --real 91',
]
SIDM = '--site swarm --queue workq --cosmo default --N 2048 --L 200 --real 81 --sidm 1 --no-install-check'
TIME = re.compile(r'20\d\d-\d\d-\d\d[T ][0-9:]+')
SETUP = 'scripts/pkdgrav3_pipeline/production/setup_production.py'


def norm(text, src, root):
    return TIME.sub('TIME', text.replace(src, 'SANDBOX').replace(root, 'ROOT'))


def setup(py, src, args, root):
    """Run src's setup_production.py into root; return {relative path: normalised text} and normalised stdout."""
    os.makedirs(root)
    r = subprocess.run([py, os.path.join(src, SETUP)] + shlex.split(args) + ['--root', root],
                       capture_output=True, text=True, cwd=root)
    files = {}
    for d, _, names in os.walk(root):
        for n in names:
            p = os.path.join(d, n)
            try:
                files[os.path.relpath(p, root)] = norm(open(p, errors='replace').read(), src, root)
            except OSError as e:
                files[os.path.relpath(p, root)] = 'unreadable: %s' % e
    return files, norm(r.stdout + r.stderr, src, root) + 'rc=%d\n' % r.returncode


def diff_lines(a, b, name):
    return [l for l in difflib.unified_diff(a.splitlines(), b.splitlines(), name, name, n=0, lineterm='')
            if l[:1] in '+-' and not l.startswith(('+++', '---'))]


def check_setup(py, old, new, work):
    print('== 1. setup_production.py, CDM configurations')
    total = 0
    for i, args in enumerate(CDM, 1):
        fo, so = setup(py, old, args, os.path.join(work, 'old', 'c%d' % i))
        fn, sn = setup(py, new, args, os.path.join(work, 'new', 'c%d' % i))
        lines = diff_lines(so, sn, 'stdout')
        for name in sorted(set(fo) | set(fn)):
            if name not in fo or name not in fn:
                lines.append('%s only in %s' % (name, 'NEW' if name in fn else 'OLD'))
            else:
                lines += ['%s: %s' % (name, l) for l in diff_lines(fo[name], fn[name], name)]
        total += len(lines)
        print('c%d [%s] files %d / %d, differing lines %d, %s' % (i, args, len(fo), len(fn), len(lines), sn.strip().splitlines()[-1]))
        for l in lines[:12]:
            print('    ' + l[:200])
        if len(lines) > 12:
            print('    ... %d more' % (len(lines) - 12))
    print('differing lines in all: %d' % total)


def load_manager(src, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(src, 'tools/sahyadri_manager/manager.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def plan_commands(m, plan, sites):
    out, calls = [], []

    class R:
        stdout, stderr, returncode = 'EXISTS', '', 0
    m.ssh = lambda host, cmd, timeout=None: (calls.append((host, cmd)), R())[1]
    m.subprocess = types.SimpleNamespace(run=lambda *a, **k: (calls.append(('local', ' '.join(a[0]))), R())[1])
    fake = types.SimpleNamespace(cfg=dict(sites=sites, scratch_root='/user/shadab/sahyadri_scratch',
                                          local_python='/usr/bin/python3'))
    fake.plan_post_site = lambda P, conf: m.Manager.plan_post_site(fake, P, conf)
    for P in m.read_plan(plan):
        if P.get('error'):
            out.append(('error', P['lineno'], P['error']))
            continue
        del calls[:]
        try:
            conf, how = m.Manager.plan_setup(fake, P)
        except Exception as e:  # noqa: BLE001 - report, do not stop
            conf, how = 'EXC', str(e)
        out.append((P['name'], P['stem'], conf, how, list(calls)))
    return out


def check_manager(old, new, plan):
    print('== 2. manager.py on the production plan %s' % plan)
    sites = {k: dict(login='u@' + k, data='u@' + k, sandbox='/sb/' + k, scratch_root='/scratch/' + k, python='/py/' + k)
             for k in ('swarm', 'leap', 'pride', 'pegasus', 'swarajit-swarm', 'swarajit-pride', 'swarajit-pegasus')}
    for k in sites:
        if k.startswith('swarajit-'):
            sites[k]['kind'] = k.split('-')[1]
    A = plan_commands(load_manager(old, 'manager_old'), plan, sites)
    B = plan_commands(load_manager(new, 'manager_new'), plan, sites)
    nd = 0
    for a, b in zip(A, B):
        if repr(a).replace(old, 'X') != repr(b).replace(new, 'X'):
            nd += 1
            if nd <= 3:
                print('  OLD %r\n  NEW %r' % (a, b))
    print('entries %d / %d, differing %d' % (len(A), len(B), nd))


def check_post(old, new, work):
    print('== 3. post_site_conf.py, swarm r81 with post site pride')
    text = {}
    for v, src in (('old', old), ('new', new)):
        conf = None
        for d, _, names in os.walk(os.path.join(work, v, 'c4')):
            if 'run.conf' in names:
                conf = os.path.join(d, 'run.conf')
        if not conf:
            print('  no %s run.conf from check 1 (c4)' % v.upper())
            return
        r = subprocess.run([sys.executable, '-c', 'import sys, os; sys.path.insert(0, os.path.join(sys.argv[1], '
                            '"scripts/pkdgrav3_pipeline/production")); import post_site_conf as ps; '
                            't = open(sys.argv[2]).read(); print(ps.post_text(t, ps.load_kv(t), "pride", sys.argv[2]))',
                            src, conf], capture_output=True, text=True)
        text[v] = norm(r.stdout + r.stderr, src, work)
    lines = diff_lines(text['old'], text['new'], 'post')
    print('differing lines %d' % len(lines))
    for l in lines[:12]:
        print('    ' + l[:200])


def check_sidm(py, new, work):
    print('== 4. SIDM set-up of NEW: %s' % SIDM)
    files, out = setup(py, new, SIDM, os.path.join(work, 'sidm'))
    print('  ' + out.strip().splitlines()[-1])
    keys = re.compile(r'^#?(PKD_IO_ROOT|SIM_BUILD|DM_MODEL|DPROF|SIM_SELECT|SIM_NODES|SIM_MPIPROCS|SIM_NCPU|SIM_MEM|'
                      r'SIM_WALL|SIM_PLACE)\b')
    for name in sorted(files):
        if name.endswith('run.conf'):
            print('  %s:' % name)
            for l in files[name].splitlines():
                if keys.match(l):
                    print('    ' + l[:200])
        if name.endswith('p.par'):
            print('  %s:' % name)
            for l in files[name].splitlines():
                if 'SIDM' in l:
                    print('    ' + l[:200])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('old', help='checkout of run-manager before the merge')
    ap.add_argument('new', help='the merged checkout')
    ap.add_argument('--python', default=sys.executable, help='Python for setup_production.py')
    ap.add_argument('--plan', help='copy of the production plan (pawna ~/.sahyadri_mgr/planned_runs.txt)')
    a = ap.parse_args()
    old, new = os.path.realpath(a.old), os.path.realpath(a.new)
    work = tempfile.mkdtemp(prefix='merge_checks_')
    check_setup(a.python, old, new, work)
    if a.plan:
        check_manager(old, new, a.plan)
    else:
        print('== 2. skipped (no --plan)')
    check_post(old, new, work)
    check_sidm(a.python, new, work)
    print('set-ups written under %s (delete it when done)' % work)


if __name__ == '__main__':
    main()
