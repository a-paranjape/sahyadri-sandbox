# Releasing data and updating this site

The procedure for adding runs to the server and the matching page changes is in the `run-manager` branch:
`docs/web_release.md`
(https://github.com/a-paranjape/sahyadri-sandbox/blob/run-manager/docs/web_release.md).

Short version
- Data (parquet halo catalogs, 1 % `.pkc`, optional 100 % snapshot): `scripts/web_release/publish_to_sahyadri.py` on
  pawna: plan, push, verify, promote. Files land in a non-served staging directory first.
- Pages: edit `resources/catalog.js` (`"released": false` shows entries only with `downloads.html?preview=1`), review,
  set `true`, copy the changed files to `/var/www/html` on the server (keep `.bak_<date>`), push this branch.
- `resources/pkcreader.py` is a copy of `scripts/post-process/pkcreader.py` (run-manager). Check/sync with
  `scripts/web_release/check_site_copies.py --web <this folder>`.
- This branch is what the Colab notebook links to (raw GitHub URLs): keep its name.
