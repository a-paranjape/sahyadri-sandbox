#!/usr/bin/env python3
"""Tests of the one-pass Parquet output (halo_parquet.py, compress_halo_outputs.py --format, check_compressed_halos.py
--format, the Parquet readers, verify_run.check_parquet_onepass, the manager's stage chain).

  python3 scripts/post-process/test_onepass_parquet.py        (about 1 minute; unittest, no pytest needed)

Everything runs on the small catalogue of make_test_halos.py (two snapshots with .trees/.vahc/.tens/.vpot, three tree
tiles that are merged). What is tested, and what a failure would mean:
  equivalence   the one-pass Parquet files equal the old two-step ones (FITS, then fits_to_parquet.py): schema, every
                column (hashes), row groups, header cards and provenance; text and binary catalogues give the same files;
                the row groups do not depend on the parsing chunk
  checks        check_compressed_halos.py passes on fits, parquet and both; it FAILS on a changed value and on a
                corrupted file; the writer's read-back verification FAILS on a tampered hash
  header space  the late header cards of the merged tree FITS file do not move its data (no rewrite of the file)
  restart       a second run skips the finished files; a deleted locations.parquet is rebuilt from the Parquet tile rows
  readers       HaloReader.prep_halos(use_parquet=True) and the xcorr / ximult readers return what the FITS give
  pipeline      verify_run.check_parquet_onepass passes, and fails on a wrong row count, a file of the two-step
                converter and a missing file; retention and the manager choose the stages by HALO_FORMAT
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [HERE, os.path.join(ROOT, 'scripts', 'pkdgrav3_pipeline'), os.path.join(ROOT, 'tools', 'sahyadri_manager')]
import fits_to_parquet as FP  # noqa: E402
import halo_parquet as HP  # noqa: E402
import make_test_halos  # noqa: E402

TMP = None            # shared work directory
SKIP_HDR = {'XTENSION', 'BITPIX', 'NAXIS', 'NAXIS1', 'NAXIS2', 'PCOUNT', 'GCOUNT', 'TFIELDS', 'CHECKSUM', 'DATASUM',
            'EXTNAME', 'CONVDATE', 'FITSROW'}


def run(*args):
    """Run a script of this directory; returns (rc, output)."""
    p = subprocess.run([sys.executable] + list(args), capture_output=True, text=True, cwd=HERE)
    return p.returncode, p.stdout + p.stderr


def convert(src, dst, fmt, extra=()):
    """compress_halo_outputs.py all --format fmt: FITS in dst/compressed, Parquet in dst/parquet."""
    rc, out = run('compress_halo_outputs.py', 'all', '--indir', src, '--outdir', os.path.join(dst, 'compressed'),
                  '--format', fmt, '--nproc', '2', '--merge-trees', '--meta', 'SIM_STEM=testTF128', '--meta', 'SIM_REAL=1',
                  *extra)
    assert rc == 0, out
    return out


def chash(t, n):
    """BLAKE2b of column n of an Arrow table (the hash of the converter, chunking independent)."""
    h = hashlib.blake2b(digest_size=16)
    FP.col_hash_update(h, t[n])
    return h.digest()


def files(d):
    """Relative paths of the Parquet files under d."""
    return sorted(os.path.relpath(f, d) for f in glob.glob(d + '/*.parquet') + glob.glob(d + '/trees/*.parquet'))


def setUpModule():
    """Fixture and the conversions every test compares."""
    global TMP
    TMP = tempfile.mkdtemp(prefix='onepass_')
    make_test_halos.make(make_test_halos.SRC, TMP + '/R')                       # binary catalogues
    make_test_halos.make(make_test_halos.SRC, TMP + '/Rtext', binary=False)
    for fmt in ('fits', 'both', 'parquet'):
        convert(TMP + '/R', TMP + '/' + fmt, fmt)
    rc, out = run('fits_to_parquet.py', TMP + '/fits/compressed', TMP + '/fits/parquet', '--procs', '2')
    assert rc == 0, out


def tearDownModule():
    """Remove the work directory."""
    shutil.rmtree(TMP, ignore_errors=True)


class Equivalence(unittest.TestCase):
    """One-pass Parquet = FITS then fits_to_parquet.py."""

    def compare(self, ref, new, ignore_cols=()):
        """Same files, schemas, rows, column hashes, row groups, header cards and provenance."""
        self.assertEqual(files(ref), files(new))
        for rel in files(ref):
            a, b = pq.read_table(ref + '/' + rel), pq.read_table(new + '/' + rel)
            self.assertEqual(a.schema.remove_metadata(), b.schema.remove_metadata(), rel)
            self.assertEqual(a.num_rows, b.num_rows, rel)
            for n in a.column_names:
                if n not in ignore_cols:
                    self.assertEqual(chash(a, n), chash(b, n), '%s column %s' % (rel, n))
            ma, mb = pq.ParquetFile(ref + '/' + rel).metadata, pq.ParquetFile(new + '/' + rel).metadata
            self.assertEqual([ma.row_group(i).num_rows for i in range(ma.num_row_groups)],
                             [mb.row_group(i).num_rows for i in range(mb.num_row_groups)], rel)
            ha = {k: v for k, v in HP.header(ref + '/' + rel).items()
                  if k not in SKIP_HDR and not k.startswith(('TTYPE', 'TFORM', 'TUNIT', 'TZERO', 'TSCAL'))}
            hb = {k: v for k, v in HP.header(new + '/' + rel).items()
                  if k not in SKIP_HDR and not k.startswith(('TTYPE', 'TFORM', 'TUNIT', 'TZERO', 'TSCAL'))}
            self.assertEqual(ha, hb, rel)
            self.assertEqual(HP.provenance(ref + '/' + rel), HP.provenance(new + '/' + rel), rel)

    def test_both_equals_two_step(self):
        """--format both: the Parquet files equal the two-step copy."""
        self.compare(TMP + '/fits/parquet', TMP + '/both/parquet')

    def test_parquet_only_equals_two_step(self):
        """--format parquet: the same, except locations.FitsFile (names the Parquet merged tree)."""
        self.compare(TMP + '/fits/parquet', TMP + '/parquet/parquet', ignore_cols=('FitsFile',))
        L = pq.read_table(TMP + '/parquet/parquet/trees/locations.parquet')
        self.assertEqual(set(L['FitsFile'].to_pylist()), {'tree_0_0_0.parquet'})

    def test_both_fits_files_unchanged(self):
        """--format both writes the same FITS files as --format fits (same data in every column)."""
        import fitsio
        for f in sorted(glob.glob(TMP + '/fits/compressed/*.fits.gz') + glob.glob(TMP + '/fits/compressed/trees/*.fits.gz')):
            g = f.replace('/fits/', '/both/')
            a, b = fitsio.read(f, ext=1), fitsio.read(g, ext=1)
            self.assertEqual(a.dtype, b.dtype)
            for n in a.dtype.names:
                self.assertTrue(np.array_equal(a[n], b[n], equal_nan=a[n].dtype.kind == 'f'), (f, n))

    def test_text_catalogues_same_files(self):
        """Text and binary .vahc/.tens/.vpot give the same Parquet data."""
        convert(TMP + '/Rtext', TMP + '/text', 'parquet')
        self.compare(TMP + '/parquet/parquet', TMP + '/text/parquet')

    def test_row_groups_independent_of_chunk(self):
        """A parsing chunk smaller than a table does not change row groups, hashes or file contents."""
        convert(TMP + '/R', TMP + '/chunk', 'parquet', ['--chunk', '300'])
        self.compare(TMP + '/parquet/parquet', TMP + '/chunk/parquet')

    def test_small_row_groups(self):
        """Several row groups in a file: the writer cuts at its block size whatever the chunks, and reads back."""
        dt = np.dtype([('a', '>i8'), ('b', '>f4'), ('c', 'S4')])
        w = HP.PqTableWriter(TMP + '/rg.parquet.part', dt, 'T', [], block_mb=1)
        w.rg = 1000
        rng = np.random.default_rng(1)
        n = 0
        for k in (700, 1300, 50, 2500, 1):
            arr = np.zeros(k, dtype=dt)
            arr['a'], arr['b'], arr['c'] = np.arange(n, n + k), rng.normal(size=k), b'xy'
            w.append(arr)
            n += k
        prov = np.zeros(1, dtype=[('source', 'S1'), ('line', 'S1')])
        w.close(prov)
        self.assertEqual(HP.verify_parquet(w.part, w), 5)         # 4551 rows: 4 x 1000 + 551
        md = pq.read_metadata(w.part)
        self.assertEqual([md.row_group(i).num_rows for i in range(md.num_row_groups)], [1000] * 4 + [551])
        self.assertEqual(pq.read_table(w.part)['a'].to_pylist(), list(range(n)))


class Checks(unittest.TestCase):
    """The independent check against the ASCII, and the read-back verification."""

    def check(self, d, fmt):
        """check_compressed_halos.py --trees on directory d; (rc, output)."""
        return run('check_compressed_halos.py', TMP + '/R', '--outdir', d + '/compressed', '--pqdir', d + '/parquet',
                   '--format', fmt, '--trees', '--nproc', '2')

    def test_passes(self):
        """fits, parquet and both all pass, with no FAIL line."""
        for fmt, d in (('fits', 'fits'), ('parquet', 'parquet'), ('both', 'both')):
            rc, out = self.check(TMP + '/' + d, fmt)
            self.assertEqual(rc, 0, out)
            self.assertNotIn('FAIL', out)
            self.assertIn('== 0 failure(s)', out)

    def test_detects_changed_value(self):
        """One float changed in a basic table: the check fails (the file itself is a valid Parquet file)."""
        d = TMP + '/changed'
        shutil.copytree(TMP + '/parquet', d)
        f = d + '/parquet/out_9_basic.parquet'
        t = pq.read_table(f)
        col = t['Mvir'].to_numpy().copy()
        col[17] *= 1.0000001
        t = t.set_column(t.schema.get_field_index('Mvir'), 'Mvir', pa.array(col))
        pq.write_table(t.replace_schema_metadata(pq.read_schema(f).metadata), f)
        rc, out = self.check(d, 'parquet')
        self.assertNotEqual(rc, 0)
        self.assertIn('FAIL out_9: 83 columns', out)

    def test_detects_corrupt_bytes(self):
        """A flipped byte inside a data page of a tree file: the check fails (page checksum or decompression)."""
        d = TMP + '/corrupt'
        shutil.copytree(TMP + '/parquet', d)
        f = d + '/parquet/trees/tree_0_0_0.parquet'
        with open(f, 'rb') as fh:
            b = bytearray(fh.read())
        b[len(b) // 3] ^= 0x40
        with open(f, 'wb') as fh:
            fh.write(bytes(b))
        rc, out = self.check(d, 'parquet')
        self.assertNotEqual(rc, 0, out)
        self.assertIn('FAIL', out)

    def test_detects_missing_row(self):
        """A table with a row less than the ASCII."""
        d = TMP + '/short'
        shutil.copytree(TMP + '/parquet', d)
        f = d + '/parquet/out_8_extended.parquet'
        t = pq.read_table(f)
        pq.write_table(t.slice(0, t.num_rows - 1).replace_schema_metadata(pq.read_schema(f).metadata), f)
        rc, out = self.check(d, 'parquet')
        self.assertNotEqual(rc, 0)

    def test_verify_parquet_tampered_hash(self):
        """The writer's read-back check raises when the values written differ from the hash kept."""
        dt = np.dtype([('a', '>i8'), ('b', '>f8')])
        w = HP.PqTableWriter(TMP + '/t.parquet.part', dt, 'T', [])
        arr = np.zeros(100, dtype=dt)
        arr['a'], arr['b'] = np.arange(100), np.linspace(0, 1, 100)
        w.append(arr)
        w.close(np.zeros(1, dtype=[('source', 'S1'), ('line', 'S1')]))
        HP.verify_parquet(w.part, w)                                  # fine
        w.hash['b'].update(b'x')
        with self.assertRaises(RuntimeError):
            HP.verify_parquet(w.part, w)

    def test_page_checksums_written(self):
        """The files carry page CRCs (pyarrow >= 14): a flipped bit in a page is an error while reading."""
        f = TMP + '/parquet/parquet/out_9_extended.parquet'
        md = pq.read_metadata(f)
        self.assertGreater(md.num_rows, 0)
        with open(f, 'rb') as fh:
            b = bytearray(fh.read())
        b[len(b) // 2] ^= 0x01
        g = TMP + '/flipped.parquet'
        with open(g, 'wb') as fh:
            fh.write(bytes(b))
        with self.assertRaises(Exception):
            pq.ParquetFile(g, page_checksum_verification=True).read()


class Restart(unittest.TestCase):
    """Rerunning the converter."""

    def test_second_run_skips(self):
        """Every file of a finished run is skipped, none rewritten."""
        d = TMP + '/rerun'
        convert(TMP + '/R', d, 'parquet')
        before = {f: os.stat(d + '/parquet/' + f).st_mtime_ns for f in files(d + '/parquet')}
        out = convert(TMP + '/R', d, 'parquet')
        self.assertIn('0 files written, 3 skipped, 0 errors', out)      # 2 snapshots + the merged tree; locations, forests silent
        self.assertEqual(before, {f: os.stat(d + '/parquet/' + f).st_mtime_ns for f in files(d + '/parquet')})

    def test_locations_rebuilt_from_parquet_merged_tree(self):
        """locations.parquet deleted: a rerun rebuilds it (row of every tree) from the existing merged Parquet tree."""
        d = TMP + '/loc'
        convert(TMP + '/R', d, 'parquet')
        ref = pq.read_table(d + '/parquet/trees/locations.parquet')
        os.remove(d + '/parquet/trees/locations.parquet')
        out = convert(TMP + '/R', d, 'parquet')
        self.assertIn('1 files written', out)
        new = pq.read_table(d + '/parquet/trees/locations.parquet')
        for n in ref.column_names:
            self.assertEqual(chash(ref, n), chash(new, n), n)

    def test_stale_part_removed(self):
        """A .part left by a killed job is removed by the next run."""
        d = TMP + '/stale'
        os.makedirs(d + '/parquet/trees')
        for f in (d + '/parquet/out_9_basic.parquet.part', d + '/parquet/trees/tree_0_0_0.parquet.part'):
            with open(f, 'wb') as fh:
                fh.write(b'x')
        convert(TMP + '/R', d, 'parquet')
        self.assertEqual(glob.glob(d + '/parquet/*.part') + glob.glob(d + '/parquet/trees/*.part'), [])
        self.assertEqual(len(files(d + '/parquet')), 11)

    def test_partial_file_not_kept(self):
        """A failure in one file leaves no .part and no output of that file."""
        d = TMP + '/broken'
        shutil.copytree(TMP + '/R', d + '_R')
        with open(d + '_R/out_9.vahc', 'ab') as fh:           # binary catalogue with a stray byte: its reader fails
            fh.write(b'\x00')
        rc, out = run('compress_halo_outputs.py', 'halos', '--indir', d + '_R', '--outdir', d + '/compressed',
                      '--format', 'parquet', '--nproc', '1')
        self.assertNotEqual(rc, 0)
        self.assertEqual(glob.glob(d + '/parquet/*.part'), [])
        self.assertFalse(os.path.exists(d + '/parquet/out_9_vahc.parquet'))


class Readers(unittest.TestCase):
    """HaloReader and the xcorr / ximult readers."""

    def test_prep_halos_parquet_equals_fits(self):
        """prep_halos(use_parquet=True) = prep_halos(use_fits=True) for several cuts."""
        try:
            import readers
        except ImportError as e:
            self.skipTest('readers.py needs more modules: %s' % e)
        d = TMP + '/rd'
        os.makedirs(d)
        for f in glob.glob(TMP + '/both/compressed/out_9_*.fits.gz'):
            os.symlink(f, d + '/' + os.path.basename(f))
        os.symlink(TMP + '/both/parquet', d + '/parquet')
        R = readers.HaloReader.__new__(readers.HaloReader)
        R.halo_path, R.halocat_stem, R.mpart, R.Lbox, R.verbose, R.logfile = d + '/', 'out_9', 1e9, 500., False, None
        for kw in (dict(), dict(va=True), dict(ext=True, va=True), dict(sorthalos=False, QE=None, keep_subhalos=True),
                   dict(QE=None, keep_subhalos=True, ext=True, va=True, massdef='m200c', sortdef='Mvir')):
            f, p = R.prep_halos(Npmin=1, use_fits=True, **kw), R.prep_halos(Npmin=1, use_parquet=True, **kw)
            self.assertEqual(len(f), len(p))
            for a, b in zip(f, p):
                if a.dtype.names:
                    self.assertEqual(a.dtype.names, b.dtype.names)
                    for n in a.dtype.names:
                        self.assertTrue(np.array_equal(a[n], b[n], equal_nan=a[n].dtype.kind == 'f'), (kw, n))
                else:
                    self.assertTrue(np.array_equal(a, b))

    def test_xcorr_ximult_readers(self):
        """read_halos of the two analysis scripts: identical from the FITS and the Parquet tables."""
        import halo_potential_xcorr as X
        import halo_xi_multipoles as M

        def same(a, b):
            if isinstance(a, dict):
                return all(same(a[k], b[k]) for k in a)
            if isinstance(a, np.ndarray):
                return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
            return a == b or (a != a and b != b)

        phis = ['phi_R1', 'phi_a0']
        for host in (True, False):
            self.assertTrue(same(X.read_halos(TMP + '/both/compressed', '9', phis, 'Mvir', host),
                                 X.read_halos(TMP + '/both/parquet', '9', phis, 'Mvir', host)))
            self.assertTrue(same(M.read_halos(TMP + '/both/compressed', '9', 'Mvir', host, phis),
                                 M.read_halos(TMP + '/both/parquet', '9', 'Mvir', host, phis)))

    def test_header_two_formats(self):
        """HP.header: the same cards from a FITS file, a one-pass Parquet and a two-step Parquet file."""
        a = HP.header(TMP + '/both/compressed/out_9_basic.fits.gz')
        b = HP.header(TMP + '/both/parquet/out_9_basic.parquet')
        c = HP.header(TMP + '/fits/parquet/out_9_basic.parquet')
        for k in ('SIM_STEM', 'SIM_REAL', 'BOXSIZE', 'SCALE', 'OMEGA_M', 'SNAPNUM', 'CATTYPE', 'SIM_BOX_SIZE'):
            self.assertEqual(a.get(k), b.get(k), k)
            self.assertEqual(a.get(k), c.get(k), k)
        self.assertEqual(HP.table_rows(TMP + '/both/parquet/out_9_basic.parquet'),
                         HP.table_rows(TMP + '/both/compressed/out_9_basic.fits.gz'))


class Pipeline(unittest.TestCase):
    """verify_run, retention, manager."""

    class Rep:
        """Minimal stand-in for verify_run's report."""

        def __init__(self):
            self.errors, self.checks = [], {}

        def check(self, n):
            """The record of check n."""
            return self.checks.setdefault(n, {'info': {}, 'errors': [], 'warnings': []})

        def fail(self, n, msg):
            """Record a failure."""
            self.check(n)['errors'].append(msg)
            self.errors.append(msg)

    def verify(self, halo, fmt='parquet', nh=None):
        """check_parquet_onepass on a run directory ``halo``; the list of failures."""
        import verify_run
        R = self.Rep()
        pl = dict(tables=['basic', 'extended', 'vahc', 'tens'], trees=True, halo_format=fmt)
        ev = [dict(ev='fits_done', job='1.srv', rc=0, nfail=0, format=fmt)]
        verify_run.check_parquet_onepass(R, ev, dict(halo=halo), pl, nh or {8: 1277, 9: 1825}, [8, 9])
        return R.errors

    def test_verify_passes(self):
        """A one-pass run (parquet only, and both) verifies."""
        self.assertEqual(self.verify(TMP + '/parquet'), [])
        self.assertEqual(self.verify(TMP + '/both', 'both'), [])

    def test_verify_fails(self):
        """Wrong halo count, a two-step file, a missing file."""
        self.assertTrue(any('1825' in e or '1824' in e for e in self.verify(TMP + '/parquet', nh={8: 1277, 9: 1824})))
        d = TMP + '/vf'
        shutil.copytree(TMP + '/parquet', d)
        shutil.copy(TMP + '/fits/parquet/out_9_basic.parquet', d + '/parquet/out_9_basic.parquet')   # two-step file
        os.remove(d + '/parquet/out_8_tens.parquet')
        errs = self.verify(d)
        self.assertTrue(any('not written by the one-pass' in e for e in errs), errs)
        self.assertTrue(any('no parquet/out_8_tens.parquet' in e or 'out_8_tens' in e for e in errs), errs)

    def test_retention_and_manager(self):
        """HALO_FORMAT decides what is kept and which stages run; unknown values mean fits."""
        import retention
        for v, fmt in ((None, 'fits'), ('', 'fits'), ('fits', 'fits'), ('BOTH', 'both'), ('parquet', 'parquet'), ('x', 'fits')):
            self.assertEqual(retention.halo_format({'HALO_FORMAT': v} if v is not None else {}), fmt)
        self.assertTrue(retention.parquet_two_step({'PARQUET': '1'}))
        self.assertFalse(retention.parquet_two_step({'PARQUET': '1', 'HALO_FORMAT': 'both'}))
        self.assertFalse(retention.parquet_two_step({'PARQUET': '0'}))
        try:
            import manager
        except Exception as e:  # noqa: BLE001
            self.skipTest('manager not importable: %s' % e)
        self.assertEqual(manager.post_of({'PARQUET': '1'}), ['ctrees', 'vahc', 'fits', 'parquet', 'verify'])
        self.assertEqual(manager.post_of({'PARQUET': '1', 'HALO_FORMAT': 'parquet'}), ['ctrees', 'vahc', 'fits', 'verify'])
        self.assertEqual(manager.post_of({'PARQUET': '1', 'HALO_FORMAT': 'both'}), ['ctrees', 'vahc', 'fits', 'verify'])
        self.assertEqual(manager.stage_names({'PARQUET': '1', 'HALO_FORMAT': 'parquet'}), {'fits': 'parquet'})
        self.assertEqual(manager.stage_names({'HALO_FORMAT': 'both'}), {'fits': 'fits + parquet'})
        self.assertEqual(manager.stage_names({'PARQUET': '1'}), {})
        self.assertEqual(manager.post_of({}), ['ctrees', 'vahc', 'fits', 'verify'])
        plan = dict(full=[0], outputs=[0, 1], subsamples=[1], parquet=True, fits=True)
        E = dict(NPART=512)
        both = manager.archive_estimate(E, plan)
        only = manager.archive_estimate(E, dict(plan, fits=False))
        self.assertAlmostEqual((both - only) / 512 ** 3, 106.0, delta=0.01)


class FitsHeaderSpace(unittest.TestCase):
    """TableWriter(reserve=...): the 127 late cards of a 125-tile merged tree file must not move the table data."""

    def test_reserved_cards(self):
        """Data stay where they were; header cards, rows and checksums equal those written without reserve."""
        import fitsio
        import compress_halo_outputs as C
        rng = np.random.default_rng(1)
        arr = np.zeros(5000, dtype=[('id', 'i8'), ('m', 'f4'), ('x', 'f8')])
        arr['id'], arr['m'], arr['x'] = np.arange(5000), rng.random(5000), rng.random(5000)
        names = ['tree_%d_%d_%d.dat' % (i, j, k) for i in range(5) for j in range(5) for k in range(5)]
        # short numbers (one card) and long ones (value + comment need a CONTINUE card)
        final = C.merged_cards([(n, 8 * i if i < 20 else 1062058416 - i, 14594767, 129212) for i, n in enumerate(names)])
        prov = C.provenance_table([('a', 'b')])
        got = {}
        with tempfile.TemporaryDirectory() as d:
            for res in (False, True):
                p = os.path.join(d, 't%d.fits' % res)
                w = C.TableWriter(p, arr.dtype, 'HALOS', [C.card('K%d' % i, i) for i in range(70)],
                                  C.reserve_cards(names) if res else ())
                w.append(arr[:3000])
                w.f.reopen()                                 # get_offsets() is cached: read it afresh
                before = w.f[1].get_offsets()['data_start']
                w.append(arr[3000:])
                w.close(prov, final)
                C.verify_stream(p, w)
                with fitsio.FITS(p) as f:
                    self.assertEqual(f[1].get_offsets()['data_start'] == before, res)
                    for h in f:
                        h.verify_checksum()
                    cards = [sorted((r['name'], str(r['value']), r['comment']) for r in f[h].read_header().records()
                                    if r['name'] not in ('CHECKSUM', 'DATASUM')) for h in (0, 1)]
                    got[res] = (cards, f[1].read().tobytes())
        self.assertEqual(got[False], got[True])


if __name__ == '__main__':
    unittest.main(verbosity=2)
