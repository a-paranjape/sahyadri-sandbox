# Releasing runs to the Sahyadri website

How to put new simulation data (Parquet halo catalogs, 1 % `.pkc` subsamples, an optional 100 % snapshot) on
https://sahyadri.tifr.res.in/ and show it on the pages. Two parts: **data** (`scripts/web_release/publish_to_sahyadri.py`,
run on pawna) and **pages** (the `sahyadri_webpage` branch, deployed by copying files to the server).
Rules: nothing goes live by accident, nothing is ever deleted, never push to `master`.

## 0. Where things are
| What | Where |
|---|---|
| Web pages (static HTML) | repo `a-paranjape/sahyadri-sandbox`, branch `sahyadri_webpage`, folder `sahyadri_webpage/` |
| Live pages | server `/var/www/html` (Apache). The server copy is what visitors get, not GitHub. |
| Live data | server `/data/sahyadri_sims/{halos,sims}/sahyadri/<cosmo>/r<N>/...` (`/var/www/html/data` is a symlink to `/data`) |
| Staging (not served, mode 700) | server `/data/.staging_sahyadri` |
| Data catalogue the pages read | `sahyadri_webpage/resources/catalog.js` |
| Reader | `sahyadri_webpage/resources/pkcreader.py` (copy of `scripts/post-process/pkcreader.py`) |
| Note for users | `sahyadri_webpage/resources/reading_pkc.md` (source: `docs/reading_pkc.md`) |
| Example notebook (Colab opens it from GitHub) | `sahyadri_webpage/resources/Sahyadri_read_particles.ipynb` |

Layout on the server for new runs (the script creates it):
```
halos/sahyadri/<cosmo>/r<N>/parquet/out_<snap>_<type>.parquet     type = basic, extended, vahc, tens
sims/sahyadri/<cosmo>/r<N>/pkc/snap.<NNN>.s01.0.pkc               1 %, NNN = halo snapshot number 000..100
sims/sahyadri/<cosmo>/r<N>/pkc_full/snap.<NNN>.s<pct>.0.pkc       all nine subsamples of a chosen snapshot
```
`NNN` is the halo snapshot number, not the pkdgrav3 step; the script maps it with the run's `snapnames.txt`.

## 1. Data: `publish_to_sahyadri.py`
Run on pawna (standard library only; use the anaconda python). It reads the archive
(`/storage/shadab/sahyadri_sims`) and never changes it. Checksums are taken from the archive's
`state/<STEM>/<cosmo>/r<N>/SHA256SUMS`, so no file is read twice (legacy r1 runs: `SHA256SUMS` and `SHA256SUMS_trees` beside their `parquet/`; files without a checksum: `--compute-missing`).

Selection options are the same for every command:
```
--cov r3,r4,r5 | r2-r9     covariance realisations      --cosmo default2048   --stem Sahyadri_L200N2048
--legacy all | COSMO,...   Gadget r1 runs (parquet only)
--snaps 0-100              --types basic,extended,vahc,tens
--full-snaps 82            all subsample files (100 %) of these snapshots -> pkc_full/
--trees                    also parquet/trees/ (merger trees) of the legacy runs
--no-parquet / --no-pkc    --work DIR (checksum cache, symlink farm; use one per batch)
```

Steps (each is safe to re-run):
```bash
PY=/user/shadab/anaconda3/bin/python; P=scripts/web_release/publish_to_sahyadri.py
A="--cov r6,r7 --work $HOME/sahyadri_release/r6_7"          # example selection

$PY $P plan    $A                    # 1. what would go: files, GB, checksum source, missing files. No network.
$PY $P push    $A                    # 2. dry run of the rsync
$PY $P push    $A --execute          # 3. copy to the STAGING dir (not public yet); resumable (--partial)
$PY $P verify  $A                    # 4. sha256sum -c of every staged file on the server
$PY $P promote $A                    # 5. dry run of the move
$PY $P promote $A --execute          # 6. move into the served tree (now public by URL); uses mv -n, never overwrites
```
**Replacing files that are already live** (corrected tables): the same steps, with `promote --replace`, which overwrites
the live files with the verified staged ones. Say so on the downloads page: the download scripts use `wget -c`, which appends
to an old local file of the same name, so users must delete their old copies first.

**Halo catalogs are Parquet only since 31 Dec 2026.** The r1 FITS files (rounded tree IDs, R500c shapes) were withdrawn, see
`changelog.html#2026-12-31`; do not publish FITS halo catalogs again.

Check `plan` first: it stops on missing files unless `--allow-problems`. Use `--bwlimit KB/s` to throttle.
Throughput measured on 19 Dec: about 110 MB/s; one covariance run (parquet 4 types + 1 % pkc) is about 465 GB, about 70 min.
Run it in `screen`/`nohup`; a failed push can simply be repeated.

**ssh from pawna.** pawna cannot reach the server on its own. Authenticate by agent forwarding from a machine that can
(the Mac): `ssh-add` the key there, then `ssh -A pawna`, and run the commands in that session. For unattended runs, wrap
`push` in a retry loop (DNS failures happen); the chain used for r3 was `plan; push --execute (6 tries, 120 s apart);
verify; promote --execute`. Stop the agent afterwards (`kill $SSH_AGENT_PID`). Do not store the key on pawna.

**Before large copies** check server space (`df -h /data`) and the size from `plan`.
**Cleanup** of staging leftovers (`SHA256SUMS.release.*`, empty dirs) is deletion: ask first.

## 2. Pages: what to change for a new release
Work in a clone/worktree on a branch off `sahyadri_webpage`; push to `sahyadri_webpage` only (never `master`).

1. **`resources/catalog.js`**: add or edit the run entries:
   `{"cosmo":"default2048","real":6,"halos_parquet":["basic","extended","vahc","tens"],"pkc_sub":[1],"released":false}`.
   Add `"full_snaps":[82]` if a 100 % snapshot was sent. `"released": false` entries are shown by the download
   builder only with `downloads.html?preview=1`, so you can review before the public sees them; set `true` when the data
   is promoted and verified. `CATALOG.covariance.n_planned` is the planned total (100).
   (The `catalog` command of the script writes this file from what exists; review the output before using it, the
   `released` flags and `full_snaps` are hand-set.)
2. **`covariance.html`**: the table is built from the catalogue; edit text only if the description changes
   (number of runs, test data).
3. **`downloads.html`**: the builder is driven by the catalogue. The snapshot/redshift table inside it comes from the
   Gadget runs; pkdgrav3 files carry their own redshift in the header (snapshot 82 is z = 0.2013 there, 0.199 in the
   table). Do not quote redshifts from the table for pkdgrav3 data.
4. **Reader changes**: `scripts/post-process/pkcreader.py` is the master copy. After changing it run
   `python3 scripts/web_release/check_site_copies.py --web <checkout>/sahyadri_webpage` (add `--sync` to copy it over the
   site copy), commit on the web branch and deploy `resources/pkcreader.py`. Also run the check before every release.
   The two notes differ on purpose (`docs/reading_pkc.md` is developer-facing, `resources/reading_pkc.md` is the
   user-facing rewrite): update both by hand when facts change (options, file names, sizes).
5. **Notebook**: edit `Sahyadri_read_particles.ipynb`, validate (`python -c "import json;json.load(open(...))"`) and
   **run the new cells against the live server** before pushing (they download from it). The Parquet files need
   `pyarrow>=21` (pyarrow 19 fails with "Repetition level histogram size mismatch"); the notebook installs it.

6. **`changelog.html`** (linked from the footer and the downloads page): add an entry at the top for every change to the
   served data: new, replaced or removed files, what was wrong, and what users should do. `downloads.html` gets at most a
   short notice linking to the entry (`changelog.html#YYYY-MM-DD`).

Preview locally: `cd sahyadri_webpage && python3 -m http.server`, open `downloads.html?preview=1`
(the data URLs point at the live server, so only promoted files will actually download).

## 3. Deploy the pages
The live site is a plain copy, so deploy by hand and keep a backup:
```bash
D=$(date +%Y%m%d)
ssh shadab@sahyadri.tifr.res.in "cd /var/www/html && for f in downloads.html covariance.html resources/catalog.js; do cp -n \$f \$f.bak_$D; done"
# the live file may have been edited on the server: compare it with your base before overwriting
curl -s https://sahyadri.tifr.res.in/downloads.html | diff - <(git show <last-deployed-commit>:sahyadri_webpage/downloads.html)
scp downloads.html covariance.html changelog.html shadab@sahyadri.tifr.res.in:/var/www/html/
scp resources/catalog.js resources/reading_pkc.md resources/pkcreader.py shadab@sahyadri.tifr.res.in:/var/www/html/resources/
git push origin <branch>:sahyadri_webpage       # keeps GitHub (and the Colab notebook) in step
```
Then check: HTTP 200 for the pages and a sample of the new files, e.g.
`curl -sI https://sahyadri.tifr.res.in/data/sahyadri_sims/sims/sahyadri/default2048/r6/pkc/snap.082.s01.0.pkc`
(and that `/data/sahyadri_sims/` itself and `/data/.staging_sahyadri/` return 403).

## 4. Checklist for a release of runs rN..rM
1. `plan` (sizes, checksums, no missing files); server space OK.
2. `push --execute`, `verify`, `promote --execute`.
3. Sample URLs return 200 and file sizes match the archive.
4. `catalog.js`: new entries `released:false`; look at `downloads.html?preview=1` and `covariance.html`.
5. Add the `changelog.html` entry, set `released:true`, deploy (section 3), push to GitHub, load the pages once.
6. Tell users: base URL, the reading note, `partial=True` for 1 % only; 100 % snapshots are in `pkc_full/`.
