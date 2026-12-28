#!/usr/bin/env python3
"""
check_compressed_halos.py: independent check of compress_halo_outputs.py results against the ASCII files.

Parses the ASCII with numpy (not pandas, which the converter uses) and requires, for every column:
int64 columns equal exactly, float64 columns equal exactly, float32 columns equal float32(ASCII value).
Also checks .vahc alignment, readers.py-style access (ConvertToFITS.fits_to_record), tree files, the
FitsRow index of locations.fits.gz and forests.fits.gz, and that the headers read back (with the run's
SIM_STEM, SIM_REAL, SIM_IC_SEED). Run it before deleting any ASCII file.

--format parquet checks the Parquet files of the one-pass converter (compress_halo_outputs.py --format parquet|both,
halo_parquet.py) the same way against the ASCII (pyarrow instead of fitsio; the DATASUM checks become Parquet page
checksums, verified while reading); --format both checks both sets.

usage: check_compressed_halos.py <run dir with out_*.trees> [--snaps 0,5,99] [--outdir DIR] [--pqdir DIR] [--format fits|parquet|both]
                                 [--trees] [--nproc N] [--resume LOG ...]

--resume takes the logs of earlier runs of this check (a job stopped at its wall time, or a separate run for some
snapshots or the trees): a snapshot, or the tree check, that is complete there without a FAIL and whose files have not
changed since that log's last line is not checked again; its lines are copied. The tree check is one process (17 h for a
2048^3 run on pride) and its lines are printed last, so a stopped run has to do it again unless a separate run did it.
"""
import argparse
import itertools
import os
import re
import sys

import fitsio
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compress_halo_outputs as C  # noqa: E402
import halo_table_io as H  # noqa: E402

bad = 0
FMT = 'fits'     # 'fits' or 'parquet': the format being checked (a task of --format both runs once for each)
PREFIX = ''      # '[parquet] ' in the messages of a --format both run


class Rows(dict):
    """Columns of a block of rows, {name: array}; ``len`` is the number of rows (not of columns)."""

    def __len__(self):
        """Number of rows."""
        return len(next(iter(self.values()))) if dict.__len__(self) else 0


class PqStream:
    """A Parquet table read sequentially, a chunk of rows at a time, like ``C.StreamTable`` for FITS: ``nrows``,
    ``left``, ``read(n)`` (columns as {name: array}), ``card(key)`` (header value), ``finish()`` (rows still unread are
    read, so every page checksum is verified; returns the failures, [] if none)."""

    def __init__(self, path):
        """Open ``path`` (page checksums verified while reading, if this pyarrow can)."""
        import pyarrow.parquet as pq
        import halo_parquet as HP
        try:
            self.pf = pq.ParquetFile(path, page_checksum_verification=True)
        except TypeError:
            self.pf = pq.ParquetFile(path)
        self.HP, self.path, self.H = HP, path, HP.header(path)
        self.nrows = self.left = self.pf.metadata.num_rows
        self.it = self.pf.iter_batches(batch_size=1 << 20)
        self.buf = None

    def card(self, key):
        """Value of header card ``key`` (None if absent)."""
        return self.H.get(key)

    def read(self, n):
        """The next ``n`` rows (fewer at the end) as a ``Rows``."""
        n = min(int(n), self.left)
        out, got = [], 0
        while got < n:
            if self.buf is None or not len(self.buf):
                b = next(self.it)
                self.buf = Rows({c: b[c].to_numpy(zero_copy_only=False) if not self.HP.pa.types.is_string(b[c].type)
                                 else np.array(b[c].to_pylist()) for c in b.schema.names})
            k = min(n - got, len(self.buf))
            out.append(Rows({c: v[:k] for c, v in self.buf.items()}))
            self.buf = Rows({c: v[k:] for c, v in self.buf.items()})
            got += k
        self.left -= n
        if not out:
            return Rows({c: np.zeros(0) for c in self.pf.schema_arrow.names})
        return Rows({c: np.concatenate([o[c] for o in out]) for c in out[0]})

    def finish(self):
        """Read the rest of the file (verifies the page checksums); [] if it read cleanly, else [0]."""
        try:
            while self.left:
                self.read(min(self.left, 1 << 20))
            for _ in self.it:
                pass
        except Exception:  # noqa: BLE001  checksum failure or truncated file
            return [0]
        return []


def open_stream(out, name):
    """Stream of the tree file ``name`` (a .fits.gz or .parquet) in ``out``."""
    p = os.path.join(out, name)
    return PqStream(p) if p.endswith('.parquet') else C.StreamTable(p)


def table_file(out, snap, t):
    """Path of table ``t`` of snapshot ``snap`` in ``out`` in the format being checked."""
    return os.path.join(out, 'out_%s_%s.%s' % (snap, t, 'parquet' if FMT == 'parquet' else 'fits.gz'))


def load_table(out, snap, t):
    """The table as {name: array} (every column), FITS via fitsio, Parquet via pyarrow."""
    p = table_file(out, snap, t)
    if FMT == 'parquet':
        import halo_parquet as HP
        return HP.read_table(p)
    with fitsio.FITS(p) as f:
        d = f[1].read()
    return {c: d[c] for c in d.dtype.names}


def ok(cond, msg):
    """Print PASS/FAIL ``msg`` and count failures in the global ``bad``."""
    global bad
    print(('PASS ' if cond else 'FAIL ') + msg, flush=True)
    bad += (not cond)


def same(v, a):
    """True if FITS column ``v`` equals the text-table values ``a`` at the column's precision (int64, float64
    exactly, float32 after rounding; NaNs equal).
    """
    if v.dtype.kind == 'i':
        return np.array_equal(v, a.astype(np.int64))
    if v.dtype.itemsize == 8:
        return np.array_equal(v, a, equal_nan=True)
    return np.array_equal(v, a.astype(np.float32), equal_nan=True)


def check_snapshot(R, out, snap):
    """Compare the tables of snapshot ``snap`` in ``out`` (format ``FMT``) with the text outputs in run directory
    ``R``: row counts, every column, header cards and (FITS) checksums.
    """
    names = C.halo_header_names(os.path.join(R, 'out_%s.trees' % snap), 'trees')
    A = np.loadtxt(os.path.join(R, 'out_%s.trees' % snap), ndmin=2)
    got = {}
    for t in ('basic', 'extended'):
        got.update(load_table(out, snap, t))
    try:  # headers must read back and carry the run identity
        if FMT == 'parquet':
            import halo_parquet as HP
            h = HP.header(table_file(out, snap, 'basic'))
        else:
            h = fitsio.read_header(table_file(out, snap, 'basic'), 1)
        ident = ['%s=%s' % (k, h[k]) for k in ('SIM_STEM', 'SIM_REAL', 'SIM_IC_SEED') if k in h]
        ok(True, '%sout_%s: header readable (%s)' % (PREFIX, snap, ', '.join(ident) or 'no SIM_ cards'))
    except Exception as e:
        ok(False, '%sout_%s: header not readable: %s' % (PREFIX, snap, str(e).splitlines()[0]))
    ok(sorted(set(got) - {'b1'}) == sorted(names), '%sout_%s: basic + extended hold every .trees column (%d)' % (PREFIX, snap, len(names)))
    nb = [c for j, c in enumerate(names) if not same(got[c], A[:, j])]
    ok(not nb, '%sout_%s: %d columns x %d rows equal the ASCII%s' % (PREFIX, snap, len(names), len(A), (' (differ: %s)' % nb) if nb else ''))
    vahc = os.path.join(R, 'out_%s.vahc' % snap)
    if os.path.isfile(vahc) and os.path.isfile(table_file(out, snap, 'vahc')):
        vn = C.halo_header_names(vahc, 'vahc')
        V = H.read(vahc)   # text or binary
        d = load_table(out, snap, 'vahc')
        nb = [c for c in vn if c not in C.BASIC_COLS and (c not in d or not same(d[c], V[:, vn.index(c)]))]  # .vpot cols: below
        if 'b1' in vn:
            nb += [] if same(got['b1'], V[:, vn.index('b1')]) else ['b1 (basic)']
        ok(not nb, '%sout_%s: .vahc columns equal the ASCII%s' % (PREFIX, snap, (' (differ: %s)' % nb) if nb else ''))
        ok(np.array_equal(V[:, vn.index('haloID')], A[:, names.index('id')]), '%sout_%s: .vahc rows are the .trees halos in order' % (PREFIX, snap))
        vpot = os.path.join(R, 'out_%s.vpot' % snap)
        if os.path.isfile(vpot):
            pn = C.halo_header_names(vpot, 'vpot')
            P = H.read(vpot)
            nb = [c for c in pn if c != 'haloID' and (c not in d or not same(d[c], P[:, pn.index(c)]))]
            ok(not nb and np.array_equal(P[:, pn.index('haloID')], A[:, names.index('id')]),
               '%sout_%s: .vpot columns (%d) in the vahc file equal the ASCII, rows in order%s' % (
                   PREFIX, snap, len(pn) - 1, (' (differ: %s)' % nb) if nb else ''))
    tens = os.path.join(R, 'out_%s.tens' % snap)
    if os.path.isfile(tens) and os.path.isfile(table_file(out, snap, 'tens')):
        tn = C.halo_header_names(tens, 'tens')
        V = H.read(tens)
        d = load_table(out, snap, 'tens')
        nb = [c for c in d if not same(d[c], V[:, tn.index(c)])]
        ok(not nb and len(next(iter(d.values()))) == len(V),
           '%sout_%s: .tens columns equal the ASCII%s' % (PREFIX, snap, (' (differ: %s)' % nb) if nb else ''))
        ok(np.array_equal(V[:, tn.index('haloID')], A[:, names.index('id')]), '%sout_%s: .tens rows are the .trees halos in order' % (PREFIX, snap))
    if FMT == 'parquet':      # readers.py access: HaloReader.prep_halos(use_parquet=True) reads these files
        try:
            import halo_parquet as HP
            sel = HP.read_table(table_file(out, snap, 'basic'), ['pid'])['pid'] == -1
            ok(int(sel.sum()) == int((A[:, names.index('pid')] == -1).sum()),
               '%sout_%s: readers access (host halos of the basic table) works' % (PREFIX, snap))
        except Exception as e:  # noqa: BLE001
            ok(False, '%sout_%s: readers access failed: %s' % (PREFIX, snap, e))
        return
    # readers.py access (prep_halos_fits + ConvertToFITS.fits_to_record)
    try:
        import ConvertToFITS as Cfits
        fb = fitsio.FITS(os.path.join(out, 'out_%s_basic.fits.gz' % snap))
        fe = fitsio.FITS(os.path.join(out, 'out_%s_extended.fits.gz' % snap))
        idx = np.where(fb[1]['pid'][:] == -1)[0]
        rec = Cfits.fits_to_record([fb, fe], idx, list_sel_col=None)
        ok(rec.size == idx.size, '%sout_%s: readers.py access (fits_to_record on basic + extended) works' % (PREFIX, snap))
        fb.close()
        fe.close()
    except ImportError:
        print('skip readers.py access check (ConvertToFITS not importable)')


def tree_plan(T, out):
    """[(FITS tree file, [(ASCII tree file, first row, rows or None)])]: one tree_X_Y_Z.fits.gz per tree_X_Y_Z.dat,
    or the merged tree_0_0_0.fits.gz (header MERGED, TILEnnnn cards) holding several."""
    dats = sorted(f for f in os.listdir(T) if f.startswith('tree_') and f.endswith('.dat'))
    ext = 'parquet' if FMT == 'parquet' else 'fits.gz'
    mname = C.MERGED_STEM + '.' + ext
    merged = os.path.join(out, mname)
    if len(dats) > 1 and os.path.isfile(merged):
        st = open_stream(out, mname)
        if st.card('MERGED'):
            tiles = [str(st.card('TILE%04d' % i)).split() for i in range(int(st.card('NTILES') or 0))]
            close_stream(st)
            return [(mname, [(f, int(a), int(n)) for f, a, n, _t in tiles])], dats
        close_stream(st)
    return [(d.replace('.dat', '.' + ext), [(d, 0, None)]) for d in dats], dats


def close_stream(st):
    """Close a FITS (``C.StreamTable``) or Parquet (``PqStream``) stream."""
    if hasattr(st, 's'):
        st.s.close()


def ascii_tree_chunks(path, nskip, ncol, chunk):
    """Rows of a tree_X_Y_Z.dat parsed with numpy (independent of the converter's pandas), chunk lines at a time."""
    with open(path) as fh:
        for _ in range(nskip):
            fh.readline()
        while True:
            lines = list(itertools.islice(fh, chunk))
            if not lines:
                return
            rows = [l for l in lines if l.strip() and not l.startswith('#')]
            if rows:
                yield np.loadtxt(rows, ndmin=2).reshape(len(rows), ncol)


def load_aux(out, name):
    """locations / forests of the format being checked as {name: array}."""
    if FMT == 'parquet':
        import halo_parquet as HP
        return HP.read_table(os.path.join(out, name + '.parquet'))
    with fitsio.FITS(os.path.join(out, name + '.fits.gz')) as f:
        d = f[1].read()
    return {c: d[c] for c in d.dtype.names}


def check_trees(T, out, chunk=1000000):
    """Every tree file against the ASCII, both read a chunk at a time (memory bounded: the tree files of a 2048^3 run
    hold ~1e9 rows); the FITS file through C.StreamTable (its DATASUMs checked too). Then locations (FitsRow,
    FitsRows select exactly each tree: a run of equal Tree_root_ID starting there, of that length) and forests."""
    plan, dats = tree_plan(T, out)
    covered = sorted(d for _f, tl in plan for d, _a, _n in tl)
    ok(covered == dats, 'trees: %d ASCII tree files, all in %d FITS file(s)' % (len(dats), len(plan)))
    runs = {}                                   # FITS file -> (roots, first rows, lengths) of the runs of Tree_root_ID
    for fits, tiles in plan:
        p = os.path.join(out, fits)
        if not os.path.isfile(p):
            ok(False, '%s missing' % fits)
            continue
        st = open_stream(out, fits)
        roots, starts, lens = [], [], []
        for name, first, nrows in tiles:
            cols, _, nskip, ntrees = C.parse_tree_header(os.path.join(T, name))
            if st.nrows - st.left != first:
                ok(False, '%s: starts at row %d of %s, expected %d' % (name, st.nrows - st.left, fits, first))
                break
            n, nb = 0, set()
            for A in ascii_tree_chunks(os.path.join(T, name), nskip, len(cols), chunk):
                d = st.read(len(A))
                if len(d) != len(A):
                    nb.add('(rows)')
                    break
                nb |= {c for j, c in enumerate(cols) if not same(d[c], A[:, j])}
                r = np.asarray(d['Tree_root_ID']).astype(np.int64)
                new = np.flatnonzero(np.r_[True, r[1:] != r[:-1]])
                for k, i in enumerate(new):
                    j = new[k + 1] if k + 1 < len(new) else len(r)
                    if lens and roots[-1] == r[i] and starts[-1] + lens[-1] == first + n + i and i == 0:
                        lens[-1] += j - i          # a tree continued from the previous chunk
                    else:
                        roots.append(int(r[i])); starts.append(first + n + i); lens.append(j - i)
                n += len(A)
            if nrows is not None and n != nrows:
                nb.add('(%d rows, TILE card %d)' % (n, nrows))
            ok(not nb, '%s: %d rows x %d columns equal the ASCII (%s trees)%s' % (
                name, n, len(cols), ntrees, (' (differ: %s)' % sorted(nb)) if nb else ''))
        rest = st.left
        bad_sum = st.finish()
        ok(rest == 0 and not bad_sum, '%s: no rows beyond the ASCII (%d), %s%s' % (
            fits, rest, 'page checksums' if FMT == 'parquet' else 'DATASUM of every HDU',
            (' (differs in HDU %s)' % bad_sum) if bad_sum else ''))
        runs[fits] = (np.array(roots, np.int64), np.array(starts, np.int64), np.array(lens, np.int64))
    L = load_aux(out, 'locations')
    ff = (L['FitsFile'] if 'FitsFile' in L else
          np.char.replace(np.asarray(L['Filename']).astype('S'), b'.dat', b'.parquet' if FMT == 'parquet' else b'.fits.gz'))
    good, ntree = True, 0
    for fits, (roots, starts, lens) in runs.items():
        # locations made by a --format both run name the FITS file; accept the Parquet name of the same tree file
        names_ok = {fits.encode(), fits.replace('.parquet', '.fits.gz').encode()}
        sel = np.isin(np.char.strip(np.asarray(ff).astype('S')), list(names_ok))
        o = np.argsort(starts)
        i = np.searchsorted(starts[o], L['FitsRow'][sel])
        i = np.clip(i, 0, max(len(o) - 1, 0))
        j = o[i] if len(o) else i
        nr = L['FitsRows'][sel]                  # -1 when locations.dat has no Num_Halos: not checked
        good &= bool(len(o) and np.all(starts[j] == L['FitsRow'][sel]) and np.all(roots[j] == L['TreeRootID'][sel])
                     and np.all((nr < 0) | (lens[j] == nr)))
        good &= int(sel.sum()) == len(roots)        # every run of Tree_root_ID is one tree of locations
        ntree += int(sel.sum())
    nloc = len(L['TreeRootID'])
    ok(good and ntree == nloc, 'locations: FitsRow/FitsRows select exactly each tree (%d trees)' % nloc)
    Fo = load_aux(out, 'forests')
    FA = np.loadtxt(os.path.join(T, 'forests.list'), dtype=np.int64, ndmin=2)
    ok(np.array_equal(Fo['TreeRootID'], FA[:, 0]) and np.array_equal(Fo['ForestID'], FA[:, 1]), 'forests equal the ASCII')


LAST_SNAP = {'fits': 'readers.py access', 'parquet': 'readers access'}   # last check of a snapshot, by format


def newest(paths):
    """Newest modification time of ``paths``; infinity if one is missing or the list is empty."""
    try:
        return max(os.path.getmtime(p) for p in paths)
    except (OSError, ValueError):
        return float('inf')


def snap_files(rundir, out, snap):
    """The files that the check of ``snap`` reads: the ``.trees``, basic and extended table (always listed, so that a missing
    one counts as changed), and the ``.vahc``/``.vpot``/``.tens`` and their tables that exist."""
    P = [os.path.join(rundir, 'out_%s.trees' % snap)] + [table_file(out, snap, t) for t in ('basic', 'extended')]
    return P + [p for p in [os.path.join(rundir, 'out_%s.%s' % (snap, x)) for x in ('vahc', 'vpot', 'tens')] +
                [table_file(out, snap, t) for t in ('vahc', 'tens')] if os.path.exists(p)]


def tree_files(rundir, out):
    """The files that the tree check reads."""
    T, o = os.path.join(rundir, 'trees'), os.path.join(out, 'trees')
    return [os.path.join(d, f) for d in (T, o) if os.path.isdir(d) for f in os.listdir(d)
            if re.match(r'(tree_\d+_\d+_\d+|locations|forests)\.(dat|list|fits\.gz|parquet)$', f)]


def earlier(logs, tasks):
    """``{index of the task: its lines}`` for the ``tasks`` that one of the earlier ``logs`` shows as passed (``--resume``).
    All lines of a task must come from one log; a FAIL there, a missing last line or a file newer than the log means
    that the task is checked again."""
    global FMT
    done = {}
    for log in logs:
        try:
            t_log = os.path.getmtime(log)
            with open(log, errors='replace') as f:
                L = [x for x in f if x.startswith(('PASS ', 'FAIL '))]
        except OSError as e:
            print('resume: %s not used: %s' % (log, e))
            continue
        for i, (kind, rundir, out, snap, fmt, both) in enumerate(tasks):
            if i in done:
                continue
            FMT = fmt
            pre = '[%s] ' % fmt if both else ''
            if kind == 'snap':
                mine = [x for x in L if x[5:].startswith('%sout_%s: ' % (pre, snap))]
                full = bool(mine) and LAST_SNAP[fmt] in mine[-1]
                files = snap_files(rundir, out, snap)
            else:       # the tree lines carry no format: not reused in a --format both run
                mine = [] if both else [x for x in L if re.match(r'(trees: |tree_\d|locations: |forests )', x[5:])]
                full = bool(mine) and mine[0][5:].startswith('trees: ') and mine[-1][5:].startswith('forests equal')
                full = full and any(('tree_' in x and ('.parquet: no rows' if fmt == 'parquet' else '.fits.gz: no rows') in x) for x in mine)
                files = tree_files(rundir, out)
            if full and all(x.startswith('PASS ') for x in mine) and newest(files) < t_log:
                done[i] = ''.join(mine)
    return done


def _task(task):
    """One snapshot (or 'trees') in a worker: its PASS/FAIL lines and failure count."""
    global bad
    import contextlib
    import io
    global FMT, PREFIX
    kind, rundir, out, snap, FMT, both = task
    PREFIX = '[%s] ' % FMT if both else ''
    bad, buf = 0, io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            if kind == 'trees':
                check_trees(os.path.join(rundir, 'trees'), os.path.join(out, 'trees'))
            else:
                check_snapshot(rundir, out, snap)
        except Exception as e:  # a crash in one snapshot is a failure of that snapshot, not of the others
            ok(False, '%s: check raised %s: %s' % (snap if kind != 'trees' else 'trees', type(e).__name__, e))
    return buf.getvalue(), bad


def main():
    """Command line (see ``--help``): check the compressed halo tables and trees of a run directory; exits
    non-zero on any failure.
    """
    global bad
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('rundir')
    ap.add_argument('--outdir', help='FITS directory (default <rundir>/compressed)')
    ap.add_argument('--pqdir', help='Parquet directory (default <rundir>/parquet)')
    ap.add_argument('--format', choices=['fits', 'parquet', 'both'], default='fits', help='files to check')
    ap.add_argument('--snaps', default='all')
    ap.add_argument('--trees', action='store_true', help='also check <rundir>/trees against <outdir>/trees')
    ap.add_argument('--nproc', type=int, default=1,
                    help='snapshots checked in parallel (the tree check runs as one more task); memory per process '
                         'is about one snapshot: its .trees parsed as float64 (2048^3: ~15-30 GB)')
    ap.add_argument('--resume', nargs='*', default=[], metavar='LOG', help='logs of earlier runs of this check: what passed '
                    'there on unchanged files is copied, not checked again')
    a = ap.parse_args()
    outs = {'fits': a.outdir or os.path.join(a.rundir, 'compressed'), 'parquet': a.pqdir or os.path.join(a.rundir, 'parquet')}
    fmts = ['fits', 'parquet'] if a.format == 'both' else [a.format]
    tasks = []
    for fm in fmts:
        o = outs[fm]
        tasks += ([('trees', a.rundir, o, None, fm, a.format == 'both')] if a.trees else []) + \
                 [('snap', a.rundir, o, s, fm, a.format == 'both') for s in C.select_snaps(a.rundir, a.snaps)]
    done = earlier(a.resume, tasks)
    every, tasks = tasks, [t for i, t in enumerate(tasks) if i not in done]
    if a.resume:
        print('resume: %d of %d checks passed in earlier logs (%s), %d to do' % (
            len(done), len(every), ', '.join(os.path.basename(p) for p in a.resume), len(tasks)))
        for i in sorted(done, key=lambda i: every[i][0] == 'trees'):
            sys.stdout.write(done[i])
        sys.stdout.flush()
    if a.nproc <= 1 or len(tasks) <= 1:
        res = map(_task, tasks)
    else:
        import multiprocessing as mp
        pool = mp.Pool(min(a.nproc, len(tasks)), maxtasksperchild=1)
        res = pool.imap(_task, tasks)   # in order: the output reads as the serial run
    total, text_trees = 0, ''
    for t, (text, nbad) in zip(tasks, res):
        total += nbad
        if t[0] == 'trees':
            text_trees = text          # printed after the snapshots, as before
        else:
            sys.stdout.write(text)
            sys.stdout.flush()
    sys.stdout.write(text_trees)
    bad = total
    print('== %d failure(s)' % bad)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
