# One-pass Parquet output of the halo stage (branch `parquet-onepass`)

Status: **developed and tested on a branch, not deployed.** Nothing on the production installs or in running jobs
has been changed. Test results and the deployment recommendation are in sections 5 and 6.

## 1. What and why

Until now the fits stage writes `.fits.gz` tables and trees, and the optional stage `parquet` reads every FITS file again
(decompress, decode, re-encode, read back) to make the Parquet copy. For a 2048^3 run that is 0.8 TB of Parquet made from
1 TB of FITS, plus the FITS themselves on disk (106 B/particle FITS + 88 B/particle Parquet, `archive_estimate`).

`HALO_FORMAT` in `run.conf` selects what the fits stage writes:

| `HALO_FORMAT` | fits stage writes | stage `parquet` | disk (halo products) |
|---|---|---|---|
| `fits` (default, unchanged) | `compressed/*.fits.gz` | with `PARQUET=1`: copy made from the FITS | 106 B/particle, +88 with `PARQUET=1` |
| `both` | FITS and Parquet from the same arrays | not run | 194 B/particle |
| `parquet` | Parquet only, no FITS | not run | 88 B/particle |

The ASCII catalogues (`.trees`, `.vahc`, `.tens`, `.vpot`, `trees/tree_*.dat`) are parsed once, the arrays are written
to the formats wanted. The Parquet files have the layout and contents of the two-step copy (`parquet/out_<snap>_<table>.parquet`,
`parquet/trees/`), so the web release, the archive and every reader of the Parquet copy work unchanged.

## 2. Pieces (all in this branch)

| File | Change |
|---|---|
| `scripts/post-process/halo_parquet.py` (new) | `PqTableWriter` (row groups of 256 MB whatever the chunking, writer thread, zstd 3, page checksums, per-column BLAKE2b of the values), `verify_parquet` (read-back), readers `table_path`, `read_table`, `header`, `provenance`, `table_rows`, `iter_columns` for FITS and Parquet |
| `compress_halo_outputs.py` | `--format fits\|both\|parquet`, `--pqdir`; `OutWriter` writes the formats of the run; merged tree, locations, forests, restart (`merged_tile_rows_parquet`), stale `.part` removal |
| `check_compressed_halos.py` | `--format fits\|parquet\|both`, `--pqdir`: the independent check against the ASCII, on Parquet (`PqStream` for the trees, page checksums instead of DATASUM) |
| `job_fits.pbs` | `HALO_FORMAT` to the converter and the check; event `fits_done` carries `format`; `vpot` rewrite also removes the Parquet vahc table |
| `verify_run.py`, `retention.py` | `halo_format()`, plan fields `fits`, `parquet`, `parquet_stage`; verify accepts FITS, both or Parquet only (`check_parquet_onepass`) |
| `tools/sahyadri_manager/manager.py` | `post_of`: no stage `parquet` with `HALO_FORMAT` both/parquet; `archive_estimate` without the FITS bytes for `parquet`; postprocess chains |
| `readers.py` | `HaloReader.prep_halos(use_parquet=True)` (`prep_halos_parquet`, `parquet_file`); also `sortdef='mvir'` is now mapped to `Mvir` like `massdef` (it raised "no field mvir" with the default arguments) |
| `halo_potential_xcorr.py`, `halo_xi_multipoles.py`, `job_xcorr.pbs`, `job_ximult.pbs` | read FITS or Parquet (`halo_parquet.table_path`); the jobs use `parquet/` when `HALO_FORMAT` is not `fits` |
| `make_test_halos.py`, `test_onepass_parquet.py` (new) | test fixture and the regression tests |

## 3. Integrity chain with Parquet only

1. **Write side**: BLAKE2b per column of the values handed to the encoder.
2. **Read-back** (`verify_parquet`, in the converter): every row group read again with page-checksum verification,
   column hashes, row and column counts must equal the write side, else no file is moved into place.
3. **Independent check** (`check_compressed_halos.py --format parquet`, in the fits job): every column of every table and tree
   file against the ASCII parsed with numpy (not pandas), int64 and float64 exactly, float32 after rounding, the rows of
   `.vahc`/`.tens`/`.vpot` equal the `.trees` halos in order, locations (`FitsRow`, `FitsRows`) and forests, the Parquet
   page checksums while reading. Failures give a non-zero `nfail` in `fits_done`.
4. **verify** (`check_parquet_onepass`): the fits stage format equals `HALO_FORMAT`; every kept table and tree file exists as a
   Parquet file of the one-pass converter (footer key `onepass`), per-halo tables have the halo count of the basic table,
   the header `NROWS` equals the rows; with `both` the FITS and Parquet shapes agree; no catalogue is newer than its table.
5. **archive**: unchanged (kept files copied, checked, SHA-256 in `KEPT_FILES.json`).

What is lost with respect to FITS: the FITS `DATASUM`/`CHECKSUM` of a stored file. Parquet has per-page CRC32 (checked
on every read with `page_checksum_verification=True`) and the archive's SHA-256.

## 4. Metadata

One-pass files carry the header cards and the provenance in the footer: `sahyadri_header` (JSON list of `{name, value, comment}`),
`sahyadri_provenance` (JSON `{source, line}`), `source`, `nrows`, `converter`, `onepass=1`, `extname`. Files of the two-step
converter carry `fits_table_header` / `fits_provenance`. `halo_parquet.header(path)` and `provenance(path)` read FITS, one-pass
and two-step files alike.

Differences from the two-step copy (all intended): the `FITSROW` card text is not cut at 80 characters; `locations.FitsFile`
names `tree_0_0_0.parquet` with `HALO_FORMAT=parquet` (`tree_0_0_0.fits.gz` with `both`/`fits`, as before); no
`source_size`/`source_mtime` (nothing to be "current" against).

## 5. Tests

RESULTS_PLACEHOLDER

## 6. Recommendation

RECOMMENDATION_PLACEHOLDER
