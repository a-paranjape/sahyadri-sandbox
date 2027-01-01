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

### 5.1 Plan

| # | Test | Where | Passes when |
|---|---|---|---|
| 1 | **Equivalence with the old path**: the one-pass Parquet = FITS then `fits_to_parquet.py`, for `parquet` and `both` | fixture, Mac and pawna; real 2048^3 data on pawna | same files, schema, rows, per-column hashes, row groups, header cards, provenance |
| 2 | Same data from text and binary `.vahc/.tens/.vpot`; row groups independent of the parsing chunk; many row groups per file | fixture | identical files / hashes |
| 3 | `--format both` writes the same FITS as `--format fits` | fixture | every column equal |
| 4 | **Independent check** (`check_compressed_halos.py --format`) passes on fits, parquet, both | fixture; snapshot 100 of a 2048^3 run | 0 failures |
| 5 | **The check and the writer catch errors**: a changed value, a missing row, a flipped byte in a tree file, a flipped bit in a page, a tampered write-side hash | fixture | check or read-back fails (non-zero) |
| 6 | Restart: second run skips everything; deleted `locations.parquet` rebuilt from the Parquet merged tree; stale `.part` removed; a failing file leaves no output | fixture | as stated |
| 7 | Readers: `prep_halos(use_parquet=True)` = `use_fits=True` for 5 cut/sort combinations (also `ext`, `va`); xcorr and ximult `read_halos`; `header()` of FITS, one-pass and two-step files | fixture | identical arrays, dtypes, headers |
| 8 | **Real job script** `job_fits.pbs` for `HALO_FORMAT` fits, both, parquet through `pipeline_env.sh`, events, `check_compressed_halos`, `verify_run.check_parquet_onepass` | pawna, PBS (2540013) | rc 0, `fits_done` carries `format`, `nfail=0`, verify passes |
| 9 | verify fails on a wrong halo count, a two-step file, a missing file; retention and manager stage chain by `HALO_FORMAT` | unit | as stated |
| 10 | **Scale**: speed, memory, sizes and equality on snapshot 100 (10.39 M halos, 2048^3) and 3 merged-tree tiles (27.7 M rows) of the trashed run r12, read only; all variants on 2 cores of pawna | pawna, PBS (2540014) | equal, faster |
| 11 | Independent check against the ASCII of those Parquet tables | pawna, PBS (2540015) | 0 failures |

The 21 unit tests (`python3 scripts/post-process/test_onepass_parquet.py`, ~35 s) cover 1-3, 5-7 and 9; they pass on the Mac
(pyarrow 19) and on pawna (pyarrow 25, Python 3.10). All sites have pyarrow 25.0.1 (pawna, swarm/pride, pegasus).

### 5.2 Results

**Equivalence at scale (test 10).** Snapshot 100 of r12 (L200N2048, 10,390,186 halos; basic 21, extended 63, tens 43, vahc 45
columns): the one-pass Parquet files equal, column by column (BLAKE2b of the values, row group by row group), both (a) the Parquet
made now from FITS by `fits_to_parquet.py` and (b) the FITS written by the production pipeline weeks ago, converted by
`fits_to_parquet.py`. The merged tree of 3 tiles (27,700,417 rows): one-pass equals the two-step file.

**Speed, memory, size** (same node, 2 cores, one process; measured with `/usr/bin/time -v` around each command; job 2540014):

| Work | Variant | Wall | CPU (user+sys) | Peak RSS | Output |
|---|---|---|---|---|---|
| halo tables, snapshot 100 (4 tables) | FITS (as now) | 654.6 s | 694 s | 13.1 GB | 4.70 GB |
| | FITS + stage parquet (as now with `PARQUET=1`) | 654.6 + 152.8 = 807.4 s | 835 s | 13.1 / 1.5 GB | 4.70 + 3.76 GB |
| | **one pass, Parquet only** | **186.0 s** | 232 s | 16.6 GB | **3.76 GB** |
| merged tree, 3 tiles (14.4 GB ASCII) | FITS (as now) | 590.5 s | 829 s | 4.5 GB | 5.01 GB |
| | FITS + stage parquet | 590.5 + 92.7 = 683.2 s | 968 s | 4.5 / 1.5 GB | 5.01 + 3.38 GB |
| | **one pass, Parquet only** | **315.2 s** | 269 s | 4.5 GB | **3.38 GB** |

So with two cores the halo tables are 4.3 times faster than FITS plus the copy (3.5 times faster than the FITS alone), the tree
2.2 times faster; Parquet is 0.80 (tables) and 0.67 (tree) of the FITS size. The tree parse dominates what is left (515 s of
CPU for the tile parse against 24 s for the Parquet encoding of the merged file; the FITS path spends 157 s in pigz and more in its
read-back). Peak memory of the halo job is 3 GB above the FITS job (16.6 against 13.1 GB: four writers hold a 256 MB row group
and two queued ones each).

**What this means for a 2048^3 run** (extrapolated from the r6/r7 fits stage of 23-25 Dec: 15 h for the 404 halo tables with 16 processes,
then 9+ h of tree parsing, then the merge, gzip and read-back that did not finish in the 24 h walltime): the halo phase should take about
a quarter of the time and the part after the tile parse (merge, gzip, FITS read-back of a ~0.5 TB tree) becomes the Parquet encoding
plus read-back. The tile parse is unchanged and is now the main cost. These are extrapolations; the first real run will tell.

**Independent check against the ASCII** (test 11): snapshot 5 of r12 (2048^3, the 4 tables written by the one-pass converter with `--format parquet`, 102.6 s wall on 2 cores, 8.9 GB peak):
`check_compressed_halos.py --format parquet` against the `.trees/.vahc/.tens` ASCII reports **0 failures** (31 s, 7.7 GB); the files also equal
the production FITS of that snapshot converted by `fits_to_parquet.py` (4 files, 0 bad). Snapshot 100 (10,390,186 halos, job 2540015, 2 cores, 185 s wall, 25 GB peak) also reports **0 failures**.

**Real job script (test 8, job 2540013, 128^3 fixture, 2 cores):** `job_fits.pbs` returned rc 0 for fits (25 checks), both (43) and parquet (25),
each `fits_done` event carries `format`, `nfail=0`, and `verify_run.check_parquet_onepass` passes on both Parquet formats (11 files).
(A first attempt on the Mac failed only because its bash 3.2 rejects an empty array under `set -u`; the clusters have bash >= 5.)


## 6. Recommendation

**Yes, it can be deployed, in two steps.** Everything above passes, the output is byte-for-byte the same data as the current Parquet, and it
is 3-4 times faster than FITS plus the copy and 20-33 % smaller than the FITS alone.

1. **Pilot with `HALO_FORMAT=both`** on one new 2048^3 run (not on a running one; run.conf is read at the start of the stage). This keeps the FITS
   as the fallback while the first Parquet-only chain (fits job, verify, archive, web release, xcorr/ximult) is exercised on real, full-size
   data, including the 125-tile tree phase, which was tested here on 3 tiles only.
2. **Then `HALO_FORMAT=parquet`** as the default for new runs, once the pilot's verify and archive pass. FITS then no longer exists for those runs, so
   before switching: port `compare_vpot.py`, the notebooks and `ConvertToFITS.py` to `halo_parquet`/`HaloReader(use_parquet=True)` (they
   are FITS-only today) and agree who needs FITS for old runs (old runs keep theirs; `prep_halos` reads both).

Not done and not claimed: no real full-size tree phase (125 tiles, ~0.5 TB) was run; the 2048^3 timings are extrapolated; the snapshot-100
ASCII check was pending. Deployment to the site installs (`run-manager`) needs the user's approval and a merge of this branch; nothing was
merged.

## 7. Default for new runs (25 Dec 2026)

By decision of the user, `setup_production.py` writes `HALO_FORMAT=parquet` into the `run.conf` of every new run (any site). Runs that
already exist keep their `run.conf` (no `HALO_FORMAT` line = `fits`; pawna r13 = `both`, the pilot). Reason: the first new run
is much later than the r13 pilot, so problems found in r13 can be fixed before any Parquet-only run starts, and runs started in the
meantime need no change later. To keep FITS for a run, put `HALO_FORMAT=fits` or `both` in its `run.conf` before the fits stage.
Consumers that still need FITS (`compare_vpot.py`, notebooks, `ConvertToFITS.py`) must be ported before the first such run reaches
the fits stage.

## 8. Consumers ported to Parquet (branch `parquet-consumers`, 25 Dec 2026)

Every script that reads the halo tables or the catalogues of a run now reads Parquet as well as FITS (and, where it did before, the
ASCII). The rule: Parquet when `HALO_FORMAT` is `both` or `parquet`, else as before.

| Consumer | Change |
|---|---|
| xcorr, ximult (`halo_potential_xcorr.py`, `halo_xi_multipoles.py`, `job_xcorr.pbs`, `job_ximult.pbs`) | done earlier (section 2) |
| `HaloReader.prep_halos(use_parquet=True)` | done earlier; `postprocess.py` takes the halo source from the environment variable `HALO_SOURCE` (`ascii` default, `fits`, `parquet`; not for `add_value`, which needs the ASCII row order) |
| vprof (`halo_potential_profile.py`, `job_vprof.pbs`) | `read_halos` also reads a basic table (`out_<snap>_basic.parquet` or `.fits.gz`); the job uses `parquet/out_<snap>_basic.parquet` with `HALO_FORMAT` both/parquet, else `out_<snap>.trees`, else `compressed/out_<snap>_basic.fits.gz` when the ASCII is gone |
| `compare_vpot.py` | reads the basic and vahc tables through `halo_parquet` (either format, directory = a run's halo, `parquet/` or `compressed/` directory); also fixed to keep working with the dict that `read_table` returns |
| `compare_halos.py` | `read_cat` uses `out_<snap>.trees`/`.list` as before, else the basic, extended and vahc tables (Parquet or FITS); `b1` (stored in the basic table) is found there |
| `ConvertToFITS.py`, `HaloReader.convert_halos_parquet` | `convert_parquet(indir, snap, ...)` runs `compress_halo_outputs.py` for one snapshot with `--format parquet|both`; the FITS writer stays for old uses |
| `SahyadriCompression.ipynb` | commented examples for `use_parquet=True` and `convert_halos_parquet()` |
| web release, verify, archive, retention | already format-aware / Parquet-only (sections 2-3) |

Not touched: `job_compare.pbs` (the Gadget-vs-pkdgrav3 test runs at 32^3-256^3 keep their ASCII catalogues), `old/` scripts, and the
producers of the ASCII catalogues (vahc, vpot, Rockstar, consistent-trees), which come before the conversion.

Tests: `python3 scripts/post-process/test_consumers_parquet.py` (8 tests, ~20 s): the catalogue of `compare_halos.read_cat` from the
Parquet tables, the FITS tables and the ASCII is the same; `compare_vpot.read` and its command line give the same result from Parquet and
FITS; vprof's `read_halos` returns the same id, pid, positions, radius and mass from the hlist, the Parquet and the FITS basic table;
`convert_parquet` equals the pipeline's tables. Writing them found one bug of the port (`compare_vpot` indexed the table as an array).

## 9. Pilot result and switch of all pending runs (1 Jan 2027)

**Pilot, pawna r13 (2048^3, `both`, job 2540172):** 407 files in each format, 17 616 s to write, 42 286 s with the check; 1819 checks against
the ASCII, 0 failures, all 125 tree tiles (1 063 409 318 rows) included. Peak memory 181 GB (PSS). `verify`: `halos`, `fits` and `parquet` pass.
Size: Parquet 513 GB, FITS 640 GB (20 % smaller).

**Second check without pipeline code** (pandas on the consistent-trees ASCII, `fitsio` on the FITS, `pyarrow` on the Parquet; job 2540306):
snapshots 8, 60, 97: all 83 catalogue columns equal the ASCII, and basic, extended, vahc and tens equal the FITS bit for bit, every row; vahc and
tens in the row order of basic; halo ids unique. Trees: the 10 408 241 tree ids equal `locations.dat`, the lengths add up to the number of rows,
300 random trees equal the ASCII in all 60 columns.

**Switch (decision of the user):** `HALO_FORMAT=parquet` added to the `run.conf` (and `run.post_*.conf`) of every run that had no such line and had
not reached the fits stage; the old files are `*.bak_20270101_parquet`. pawna r14, r15; pegasus r2, r11, r50-r69; swarajit-pegasus r40, r41; swarm
r70, r81-r83; swarajit-swarm r70, r71; leap r100. These runs have no stage `parquet` and no FITS. Finished runs keep what they have.

**Names shown:** for these runs the manager page, `manager.py status` and the PBS job name call the stage `parquet`; no FITS stage is shown. Inside
the pipeline it is still the stage `fits` (`job_fits.pbs`, `fits_done`, `logs/fits.*`, `--stages fits`).
