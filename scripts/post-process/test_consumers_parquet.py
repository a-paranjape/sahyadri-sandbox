#!/usr/bin/env python3
"""Tests that the post-processing consumers read Parquet like FITS / ASCII (compare_vpot.py, compare_halos.py,
halo_potential_profile.py (vprof), postprocess.py's halo source, ConvertToFITS.convert_parquet).

  python3 scripts/post-process/test_consumers_parquet.py        (about 30 s)

The catalogue is the one of make_test_halos.py converted with --format both, so every table exists in FITS and Parquet.
What is tested: each consumer returns the same arrays from the Parquet (or FITS) tables as from the ASCII / the other
format, so a run without FITS (or without ASCII) gives the same results.
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
CMP = os.path.join(ROOT, 'scripts', 'gadget_pkdgrav3_compare')
sys.path[:0] = [HERE, CMP]
import halo_parquet as HP  # noqa: E402
import make_test_halos  # noqa: E402
import test_onepass_parquet as T1  # noqa: E402

TMP = None


def setUpModule():
    """Fixture: ASCII catalogues in TMP/R, converted with --format both into TMP/both."""
    global TMP
    TMP = tempfile.mkdtemp(prefix='consumers_')
    make_test_halos.make(make_test_halos.SRC, TMP + '/R')
    T1.convert(TMP + '/R', TMP + '/both', 'both')


def tearDownModule():
    """Remove the fixture."""
    shutil.rmtree(TMP, ignore_errors=True)


class CompareHalos(unittest.TestCase):
    """compare_halos.read_cat: ASCII, Parquet tables, FITS tables."""

    def test_tables_equal_ascii(self):
        """The catalogue from the Parquet tables (no ASCII in the directory) equals the one from out_<snap>.trees/.vahc."""
        import compare_halos
        a = compare_halos.read_cat(TMP + '/R', 8)
        self.assertEqual(a['kind'], 'trees')
        for sub in ('both', 'both/parquet', 'both/compressed'):
            b = compare_halos.read_cat(os.path.join(TMP, sub), 8)
            self.assertEqual(b['kind'], 'tables', sub)
            self.assertEqual(sorted(k for k in a if k != 'kind'), sorted(k for k in b if k != 'kind'), sub)
            for k in a:
                if k == 'kind':
                    continue
                np.testing.assert_allclose(np.asarray(a[k], float), np.asarray(b[k], float), rtol=1e-6, atol=0,
                                           equal_nan=True, err_msg='%s %s' % (sub, k))

    def test_fits_only_directory(self):
        """A directory with only FITS tables works too."""
        import compare_halos
        d = TMP + '/fitsonly'
        os.makedirs(d)
        for f in os.listdir(TMP + '/both/compressed'):
            if f.endswith('.fits.gz'):
                shutil.copy(os.path.join(TMP, 'both/compressed', f), d)
        b = compare_halos.read_cat(d, 9)
        self.assertEqual(b['kind'], 'tables')
        a = compare_halos.read_cat(TMP + '/R', 9)
        np.testing.assert_allclose(a['mvir'], b['mvir'])

    def test_missing(self):
        """No catalogue -> None."""
        import compare_halos
        self.assertIsNone(compare_halos.read_cat(TMP + '/R', 77))


class CompareVpot(unittest.TestCase):
    """compare_vpot.read on a synthetic basic + vahc pair in Parquet and in FITS."""

    RADII = None

    @classmethod
    def setUpClass(cls):
        """Synthetic tables with the .vpot columns, written in both formats."""
        import fitsio
        import compare_vpot
        cls.RADII = compare_vpot.RADII
        rng = np.random.default_rng(1)
        n = 50
        basic = {'id': np.arange(n, dtype=np.int64) + 100, 'pid': np.where(rng.random(n) < 0.2, 5, -1).astype(np.int64),
                 'Mvir': 10 ** rng.uniform(11, 14, n), 'Rvir': rng.uniform(100, 900, n),
                 'x': rng.uniform(0, 200, n), 'y': rng.uniform(0, 200, n), 'z': rng.uniform(0, 200, n)}
        order = rng.permutation(n)[:40]                    # vahc rows: a subset in another order
        vahc = {'haloID': basic['id'][order]}
        for r in cls.RADII:
            v = rng.normal(size=len(order))
            v[::7] = np.nan
            vahc['phi_' + r] = v
        cls.d = TMP + '/vpot'
        for fmt in ('parquet', 'fits'):
            os.makedirs(cls.d + '/' + fmt)
        for name, cols, cards in (('basic', basic, [('SCALE', 0.5)]), ('vahc', vahc, [('HAS_VPOT', True)])):
            tab = pa.table(cols)
            meta = {'sahyadri_header': json.dumps([{'name': k, 'value': v} for k, v in cards])}
            pq.write_table(tab.replace_schema_metadata(meta), '%s/parquet/out_3_%s.parquet' % (cls.d, name))
            rec = np.rec.fromarrays(list(cols.values()), names=list(cols))
            with fitsio.FITS('%s/fits/out_3_%s.fits.gz' % (cls.d, name), 'rw', clobber=True) as f:
                f.write(rec, header=dict(cards))
        cls.n, cls.basic = n, basic

    def test_parquet_equals_fits(self):
        """The potentials per host halo are the same from both formats, and NaN for halos without a value."""
        import compare_vpot
        p = compare_vpot.read(self.d + '/parquet', 3)
        f = compare_vpot.read(self.d + '/fits', 3)
        self.assertIsNotNone(p)
        self.assertEqual(sorted(p), sorted(f))
        for k in p:
            np.testing.assert_array_equal(np.asarray(p[k]), np.asarray(f[k]))
        self.assertAlmostEqual(p['a'], 0.5)
        self.assertEqual(len(p['x']), int((self.basic['pid'] == -1).sum()))
        self.assertTrue(np.isnan(p['rs']).any())

    def test_missing_and_no_vpot(self):
        """None when a table is missing or the vahc table has no .vpot columns."""
        import compare_vpot
        self.assertIsNone(compare_vpot.read(self.d + '/parquet', 4))
        d = TMP + '/novpot'
        shutil.copytree(self.d + '/parquet', d)
        t = pq.read_table(d + '/out_3_vahc.parquet')
        pq.write_table(t.replace_schema_metadata({'sahyadri_header': json.dumps([{'name': 'HAS_VPOT', 'value': False}])}),
                       d + '/out_3_vahc.parquet')
        self.assertIsNone(compare_vpot.read(d, 3))


class Vprof(unittest.TestCase):
    """halo_potential_profile.read_halos from a basic table."""

    def test_table_equals_hlist(self):
        """id, pid, positions and the mass column are the same from out_<snap>.trees and from the basic table."""
        try:
            import halo_potential_profile as hpp
        except ImportError as e:
            self.skipTest('needs h5py/scipy: %s' % e)
        a = hpp.read_halos(TMP + '/R/out_8.trees', 'mvir')
        for p in (TMP + '/both/parquet/out_8_basic.parquet', TMP + '/both/compressed/out_8_basic.fits.gz'):
            b = hpp.read_halos(p, 'mvir')
            for k in ('id', 'pid', 'x', 'y', 'z', 'rvir', 'mass'):
                np.testing.assert_allclose(a[k], b[k], rtol=1e-6, err_msg='%s %s' % (os.path.basename(p), k))

    def test_missing_mass_column(self):
        """A table without the requested mass column exits with a message."""
        try:
            import halo_potential_profile as hpp
        except ImportError as e:
            self.skipTest('needs h5py/scipy: %s' % e)
        with self.assertRaises(SystemExit):
            hpp.read_halos(TMP + '/both/parquet/out_8_basic.parquet', 'nonexistent')


class Convert(unittest.TestCase):
    """ConvertToFITS.convert_parquet and the HaloReader wrapper."""

    def test_convert_parquet(self):
        """convert_parquet writes the Parquet tables of one snapshot, equal to the ones of the pipeline."""
        try:
            import ConvertToFITS
        except ImportError as e:
            self.skipTest(str(e))
        d = TMP + '/conv'
        shutil.copytree(TMP + '/R', d)
        out = ConvertToFITS.convert_parquet(indir=d, snap=8, list_output_type=['basic', 'extended', 'vahc'])
        for k in ('basic', 'extended', 'vahc'):
            a = HP.read_table(os.path.join(out, 'out_8_%s.parquet' % k))
            b = HP.read_table(os.path.join(TMP, 'both/parquet/out_8_%s.parquet' % k))
            self.assertEqual(sorted(a), sorted(b))
            for c in a:
                np.testing.assert_array_equal(a[c], b[c])
        self.assertFalse(os.path.exists(os.path.join(out, 'out_9_basic.parquet')))


if __name__ == '__main__':
    unittest.main(verbosity=2)
