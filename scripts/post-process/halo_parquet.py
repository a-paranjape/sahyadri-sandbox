#!/usr/bin/env python3
"""One-pass Parquet output of the halo converter, and readers of the halo tables in either format.

``compress_halo_outputs.py --format parquet`` (or ``both``) writes the same tables and trees as the FITS stage, but
straight into Parquet from the arrays it has just parsed from the ASCII catalogues: no FITS file, no second pass over
the FITS (``fits_to_parquet.py`` decompresses, decodes and re-encodes every file again), no gzip of the merged tree.
The files have the layout of the two-step Parquet copy (same names, columns, types, values, encodings), so everything
that reads that copy reads these:

  <halo>/parquet/out_<snap>_<basic|extended|vahc|tens>.parquet     one row per halo
  <halo>/parquet/trees/tree_*.parquet, locations.parquet, forests.parquet

Integrity (replaces the FITS DATASUM and the FITS read-back of ``compress_halo_outputs.finish``):
  * per column, a BLAKE2b hash of the values as they are handed to the Parquet encoder (numbers as little-endian
    values, strings as length + UTF-8: the hash of ``fits_to_parquet.col_hash_update``, independent of how the rows are
    split into chunks) against the hash of the file read back row group by row group; row and column counts;
  * Parquet page checksums (CRC of every page, ``write_page_checksum``), verified on the read-back;
  * the independent check against the ASCII files (``check_compressed_halos.py --format parquet``), which runs in the
    fits stage after the conversion, as it does for FITS.

Metadata in the Parquet footer (key-value store):
  ``sahyadri_header``      JSON list of {name, value, comment}: every header card of the FITS table (run, simulation, catalogue
                           header, SNAPNUM, SCALE, REDSHIFT, NROWS, CATTYPE, HAS_VPOT, merged-tree TILEnnnn ...)
  ``sahyadri_provenance``  JSON list of {source, line}: rockstar.cfg, merger_tree.cfg, .pkc header info, ASCII headers
  ``source``               the ASCII files the table was made from; ``converter``; ``onepass`` = 1; ``extname``
Files made by ``fits_to_parquet.py`` carry ``fits_table_header`` / ``fits_provenance`` instead; :func:`header` and
:func:`provenance` read either.

Readers (used by readers.HaloReader.prep_halos(use_parquet=True), halo_potential_xcorr.py, halo_xi_multipoles.py):
:func:`table_path` (the FITS or the Parquet file of a table), :func:`read_table` (columns as numpy arrays),
:func:`header`, :func:`table_rows`.
"""
import hashlib
import json
import os
import queue
import re
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import fits_to_parquet as FP

CONVERTER = 'compress_halo_outputs.py --format parquet (one pass)'
BLOCK_MB = 256                 # row group size (the block of fits_to_parquet.py)


# ------------------------------------------------------------------------------------------------ writing
def arrow_type(dt):
    """Arrow type of one numpy field type: ``S<n>`` -> string, anything else its native-byte-order equivalent."""
    if dt.kind == 'S':
        return pa.string()
    return pa.from_numpy_dtype(dt.newbyteorder('='))


def to_arrow(arr, schema):
    """Structured array ``arr`` (FITS byte order) -> Arrow table of ``schema`` (native order, strings stripped of
    trailing blanks), the values the FITS reader of ``fits_to_parquet.decode`` would give."""
    cols = {}
    for n in arr.dtype.names:
        a = arr[n]
        if a.dtype.kind == 'S':
            v = np.char.rstrip(np.ascontiguousarray(a), b' ')
            cols[n] = pa.array(np.char.decode(v, 'ascii'), type=pa.string()) if len(v) else pa.array([], pa.string())
        else:
            cols[n] = pa.array(np.ascontiguousarray(a.astype(a.dtype.newbyteorder('='))))
    return pa.table(cols, schema=schema)


def writer_options(names, floats, split):
    """Keyword arguments of ``pq.ParquetWriter``: zstd level 3, statistics, page checksums (if this pyarrow has
    them); for the tens and vahc tables no dictionary and BYTE_STREAM_SPLIT on the float columns (smaller there,
    ``parquet_layout_test.py``), dictionary encoding for everything else."""
    kw = dict(compression='zstd', compression_level=3, write_statistics=True)
    if split:
        kw.update(use_dictionary=[n for n in names if n not in floats], use_byte_stream_split=floats)
    return kw


def _open_writer(part, schema, kw):
    """``pq.ParquetWriter`` with page checksums when supported by the installed pyarrow."""
    try:
        return pq.ParquetWriter(part, schema, write_page_checksum=True, **kw)
    except TypeError:       # pyarrow < 14: no page checksums
        return pq.ParquetWriter(part, schema, **kw)


class PqTableWriter:
    """Writes one table to a Parquet file ``part`` (same call pattern as ``compress_halo_outputs.TableWriter``:
    ``append`` chunks of a structured array, ``close`` with the provenance and extra header cards), keeping the
    per-column hashes of the values for the read-back check. Row groups are ``block_mb`` of rows whatever the size
    of the appended chunks; encoding and compression run in a thread of their own, overlapped with the caller."""

    def __init__(self, part, dtype, extname, cards, split=False, block_mb=BLOCK_MB, threads=4):
        """``dtype``: structured dtype of the table (FITS byte order); ``cards``: header cards (dicts name, value,
        comment); ``split``: tens/vahc layout (see :func:`writer_options`)."""
        self.part, self.dtype, self.extname, self.cards = part, dtype, extname, list(cards)
        self.nrows, self.split = 0, split
        self.schema = pa.schema([pa.field(n, arrow_type(dtype[n])) for n in dtype.names])
        floats = [f.name for f in self.schema if pa.types.is_floating(f.type)]
        self.w = _open_writer(part, self.schema.with_metadata({'converter': CONVERTER, 'extname': extname,
                                                               'onepass': '1'}),
                              writer_options(dtype.names, floats, split))
        self.hash = {n: hashlib.blake2b(digest_size=16) for n in dtype.names}
        self.rg = max(1, min(1 << 20, (block_mb << 20) // max(1, dtype.itemsize)))
        self.pending, self.npending = [], 0
        self.pool = ThreadPoolExecutor(max(1, threads))
        self.q, self.err = queue.Queue(2), []
        self.th = threading.Thread(target=self._writer, daemon=True)
        self.th.start()

    def _writer(self):
        """Thread: write the queued tables, one row group per ``self.rg`` rows, in order."""
        try:
            while True:
                x = self.q.get()
                if x is None:
                    return
                if not self.err:
                    self.w.write_table(x, row_group_size=self.rg)
        except BaseException as e:  # noqa: BLE001
            self.err.append(e)
            while True:                  # keep draining so the caller never blocks on a full queue
                if self.q.get() is None:
                    return

    def _check(self):
        """Raise the error of the writer thread, if any."""
        if self.err:
            raise self.err[0]

    def append(self, arr):
        """Append the rows ``arr`` (structured array of ``self.dtype``)."""
        self._check()
        if len(arr) == 0:
            return
        t = to_arrow(arr, self.schema)
        list(self.pool.map(lambda n: FP.col_hash_update(self.hash[n], t[n]), self.dtype.names))
        self.nrows += len(arr)
        self.pending.append(t)
        self.npending += len(arr)
        if self.npending >= self.rg:
            whole = pa.concat_tables(self.pending)
            k = whole.num_rows // self.rg * self.rg
            self.q.put(whole.slice(0, k))
            rest = whole.slice(k)
            self.pending, self.npending = ([rest], rest.num_rows) if rest.num_rows else ([], 0)

    def _drain(self):
        """Write the rows still pending, stop the thread."""
        if self.npending:
            self.q.put(pa.concat_tables(self.pending))
            self.pending, self.npending = [], 0
        self.q.put(None)
        self.th.join()
        self.pool.shutdown()

    def close(self, prov_arr, extra_cards=()):
        """Finish the file: an empty table if nothing was appended, the header cards (``cards`` + ``extra_cards`` +
        NROWS) and the provenance table into the footer."""
        self._drain()
        self._check()
        if not self.nrows:
            self.w.write_table(pa.table({n: pa.array([], f.type) for n, f in zip(self.dtype.names, self.schema)},
                                        schema=self.schema))
        cards = self.cards + list(extra_cards) + [{'name': 'NROWS', 'value': self.nrows, 'comment': 'rows in this table'}]
        prov = [{'source': bytes(s).decode('utf-8', 'replace'), 'line': bytes(l).decode('utf-8', 'replace')}
                for s, l in zip(prov_arr['source'], prov_arr['line'])]
        src = next((c['value'] for c in cards if c['name'] == 'SRCFILE'), '')
        self.w.add_key_value_metadata({'sahyadri_header': json.dumps(cards), 'sahyadri_provenance': json.dumps(prov),
                                       'source': str(src), 'nrows': str(self.nrows)})
        self.w.close()

    def abort(self):
        """Give up: stop the thread and remove the partial file."""
        try:
            self.q.put(None)
            self.th.join()
            self.pool.shutdown()
            self.w.close()
        finally:
            if os.path.isfile(self.part):
                os.remove(self.part)


def verify_parquet(part, writer, threads=4):
    """Read ``part`` back row group by row group (page checksums verified when supported) and compare the row
    and column counts and the per-column hashes with those of the values written; raises RuntimeError."""
    try:
        pf = pq.ParquetFile(part, page_checksum_verification=True)
    except TypeError:
        pf = pq.ParquetFile(part)
    if pf.metadata.num_rows != writer.nrows or pf.metadata.num_columns != len(writer.dtype.names):
        raise RuntimeError('%s: %d rows x %d columns read back, %d x %d written' % (
            part, pf.metadata.num_rows, pf.metadata.num_columns, writer.nrows, len(writer.dtype.names)))
    back = {n: hashlib.blake2b(digest_size=16) for n in writer.dtype.names}
    with ThreadPoolExecutor(max(1, threads)) as pool:
        for g in range(pf.num_row_groups):
            T = pf.read_row_group(g)
            list(pool.map(lambda n: FP.col_hash_update(back[n], T[n]), writer.dtype.names))
    bad = [n for n in writer.dtype.names if back[n].digest() != writer.hash[n].digest()]
    if bad:
        raise RuntimeError('%s: columns %s do not read back identically' % (part, bad[:5]))
    return pf.num_row_groups


# ------------------------------------------------------------------------------------------------ reading
def _fits_card_name(card):
    """Keyword and value text of an 80-character FITS card (HIERARCH cards: the keyword after 'HIERARCH')."""
    if card.startswith('HIERARCH '):
        k, _, v = card[9:].partition('=')
        return k.strip(), FP.card_value('K'.ljust(8) + '= ' + v.strip())
    return card[:8].strip(), FP.card_value(card)


def _meta(path):
    """Key-value metadata of a Parquet file (str -> str)."""
    m = pq.read_metadata(path).metadata or {}
    return {k.decode(): v.decode() for k, v in m.items() if k != b'ARROW:schema'}


def header(path):
    """Header of a table as a dict name -> value (the FITS cards of the table HDU): from a FITS file with fitsio,
    from a Parquet file of this module (``sahyadri_header``) or of ``fits_to_parquet.py`` (``fits_table_header``)."""
    if path.endswith('.parquet'):
        m = _meta(path)
        if 'sahyadri_header' in m:
            return {c['name']: c['value'] for c in json.loads(m['sahyadri_header'])}
        out = {}
        for card in json.loads(m['fits_table_header']):
            k, v = _fits_card_name(card)
            if k and v is not None:
                out[k] = v
        return out
    import fitsio
    h = fitsio.read_header(path, 1)
    return {k: h[k] for k in h.keys()}


def provenance(path):
    """[{source, line}] of a Parquet file's provenance table, either format."""
    m = _meta(path)
    if 'sahyadri_provenance' in m:
        return json.loads(m['sahyadri_provenance'])
    return json.loads(m.get('fits_provenance', '[]'))


def table_rows(path):
    """(rows, columns) of a table from its footer (Parquet) or FITS headers."""
    if path.endswith('.parquet'):
        md = pq.read_metadata(path)
        return md.num_rows, md.num_columns
    return FP.table_rows(path)


def read_table(path, columns=None, rows=None):
    """Columns of a table as {name: numpy array}: a Parquet file (``pyarrow``) or a FITS file (``fitsio``);
    ``columns`` None = all; ``rows``: an index array (FITS: ``fitsio`` row selection)."""
    if path.endswith('.parquet'):
        T = pq.read_table(path, columns=columns)
        out = {n: T[n].to_numpy() if not pa.types.is_string(T[n].type) else np.array(T[n].to_pylist())
               for n in T.column_names}
        if rows is not None:
            out = {n: v[rows] for n, v in out.items()}
        return out
    import fitsio
    with fitsio.FITS(path) as f:
        names = columns or list(f[1].get_colnames())
        return {n: (f[1][n][rows] if rows is not None else f[1][n][:]) for n in names}


def iter_columns(path, columns=None, batch_rows=1 << 20):
    """A Parquet table as dicts {name: numpy array}, ``batch_rows`` rows at a time (bounded memory)."""
    pf = pq.ParquetFile(path)
    for b in pf.iter_batches(batch_size=batch_rows, columns=columns):
        yield {n: (b[n].to_numpy(zero_copy_only=False) if not pa.types.is_string(b[n].type)
                   else np.array(b[n].to_pylist())) for n in b.schema.names}


def table_path(d, snap, kind, fmt='auto'):
    """File of table ``kind`` (basic, extended, vahc, tens) of snapshot ``snap`` in directory ``d``: for ``auto``
    the Parquet file ``d/out_<snap>_<kind>.parquet`` if present, else the FITS ``.fits.gz``, else ``d/parquet/``
    or ``d/compressed/`` of a run's halo directory; fmt 'parquet' / 'fits' restrict the search."""
    name = 'out_%s_%s' % (snap, kind)
    cand = []
    if fmt in ('auto', 'parquet'):
        cand += [os.path.join(d, name + '.parquet'), os.path.join(d, 'parquet', name + '.parquet')]
    if fmt in ('auto', 'fits'):
        cand += [os.path.join(d, name + '.fits.gz'), os.path.join(d, 'compressed', name + '.fits.gz')]
    for p in cand:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError('no table %s in %s (looked for %s)' % (name, d, ', '.join(os.path.relpath(c, d) for c in cand)))
