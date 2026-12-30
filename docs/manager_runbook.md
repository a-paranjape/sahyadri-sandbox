# Run manager runbook: submitting runs, clearing errors, where things are documented

For whoever operates the manager (`tools/sahyadri_manager`, branch `run-manager`, running on the pawna head node).
It collects what the page does not make obvious. Reference for the mechanisms stays in the README; this file says
what to do. Written 23 Dec 2026 from the code and from the incidents of 12-23 Dec 2026 (marked "seen").

## 1. Where is what documented

| Question | Document |
|---|---|
| What does the manager do, limits, queue, budgets, maintenance windows, watchdog alerts, restarts after a crash | `tools/sahyadri_manager/README.md` |
| Which file controls what (`~/.sahyadri_mgr/*`, per-run files, templates) | `tools/sahyadri_manager/CONTROL_FILES.md` |
| **Submitting runs of every kind, clearing errors without the page (this file)** | `docs/manager_runbook.md` |
| All manager actions and CLI commands (exact syntax) | `python3 tools/sahyadri_manager/manager.py` (prints the module docstring); `docs/api/tools/sahyadri_manager/manager.md` |
| The pipeline stages (sim, rockstar, ctrees, vahc, fits, parquet, verify, archive), configs, per-stage troubleshooting | `docs/pkdgrav3_pipeline_pawna.md` (sections 5, 10, 11, 13, 15-19) |
| Plan file columns and options | header of `scripts/pkdgrav3_pipeline/production/planned_runs.txt` (copy in use: `~/.sahyadri_mgr/planned_runs.txt`) |
| Queue states (open/drain/closed) and per-queue limits | `~/.sahyadri_mgr/queues.txt`; template `scripts/pkdgrav3_pipeline/production/queues.txt` |
| Cosmologies and their parameters | `scripts/pkdgrav3_pipeline/production/cosmologies/*.cosmo`, `docs/cosmology_overview.md` |
| Probe runs on pride, flock, leap, raft | `docs/handover_pride_probe_20261123.md` |
| Halo potential tools (xcorr, ximult, vprof), data paths, rules | `docs/handover_xcorr_vprof.md` |
| Reading `.pkc` files | `docs/reading_pkc.md` |
| Putting data on the website and the page changes | `docs/web_release.md` |
| Design report of the manager | `docs/reports/sim_manager.pdf` (source `.tex`) |
| Generated API reference of all scripts | `docs/api/README.md` (`python3 tools/gen_api_docs.py`) |
| Rules (branches, approvals, no deletion) | `CLAUDE.md` |

Memory notes of the assistant sessions (`~/.claude/projects/.../memory/`) are not documentation of record.

## 2. Looking at the state

On pawna (`ssh pawna`; PBS tools are in `/opt/pbs/bin`, not on the PATH of a plain ssh command):

```bash
cd /user/shadab/sahyadri_prod/sahyadri-sandbox/tools/sahyadri_manager
./start_manager.sh status               # is the manager running (screen "sahyadri_mgr")
python3 manager.py status               # one line per unfinished run, then failures, plan errors, unreadable budgets
python3 manager.py status --all         # every run
tail -50 ~/.sahyadri_mgr/manager.log    # what it did (every action of a run also appears under Notes on the page)
/opt/pbs/bin/qstat -a                   # pawna's PBS
```

Right after a start `status` says the manager is still starting; the first state is ready after about a minute.
Everything a run did is in `<SCRATCH>/state/<stem>/r<N>/events/*.jsonl` (one file per job) and `manager.json` (the
manager's notes, acknowledged jobs, schedule). Job logs: `<SCRATCH>/sims/<stem>/<cosmo>/r<N>/logs/`. For runs on
another site the logs are on that site (pegasus `/data/project/hpc2502016/shadab/sahyadri_scratch`, swarm/leap/pride
`/user1/shadab/sahyadri_scratch*`); the mirror on pawna (`~/sahyadri_mirror/<site>`) only has the events.

## 3. Submitting runs

### 3.1 Normal route: the plan file
Add a line to `~/.sahyadri_mgr/planned_runs.txt` (re-read every few minutes; the page's Upcoming tab shows it):

```
# site     queue    cosmology  N     L    realisations priority [options]
pawna      workq    default    2048  200  16-39        1
pegasus    regular  default    2048  200  50           0        nodes=4 rs_batch=0
```

The manager runs `setup_production.py` for a line only when it is next to start (a free simulation slot on its site,
first by priority, then line number), registers the run, queues its simulation and submits it when the limits,
scratch space and (pegasus) budget allow. Options: `hold` (set up at once, paused), `not_before=YYYY-MM-DDTHH:MM`,
`keep_full_z="..."`, `keep_pct=N`, `root=DIR`, `archive=DIR`, `nodes=N`, `gpu=1`, `rs_batch=0`, `rs_nodes=N`,
`post_site=pride` (halo stages elsewhere; `post_stages=rockstar`: only these there, the others on the run's site or `rest_site=swarm`), `rs_batch`. Full list in the plan file header. Priority: lower first.
Removing or moving a line that has not started un-plans it; a run that started is kept.

### 3.2 By kind of run
| Kind | How |
|---|---|
| 2048^3, L=200 covariance run on pawna | line `pawna workq default 2048 200 <N> <prio>`; ~170 h wall (jobs of 168 h), 700 GB node memory; checkpoints and restarts are automatic |
| another cosmology | `cosmology` column: `default`, `var_As_m`, `var_Om_p`, `var_*`, ... (files in `cosmologies/`) |
| high-redshift (JWST) run, z = 99 to 4, 100 outputs | set up by hand: `setup_production.py --cosmo jwst --N 2048 --L 50 --real R --outputs production/jwst_outputs_a.txt --step-da 4e-4 --steps-first 180 --keep-full-z "4 5 6 7 8 9 10 12 15 20"`, then `manager.py add` and `schedule`. Amplitude matched to CLASS at z = 10 (`make_backscaled_pk.py`). Checked 30 Dec 2026 with 128^3, L500 twins of the same seed (pawna jobs 2540248, 2540252; CIC P(k) of the full snapshots): power ratio to the z = 49 default start 0.9848 at k < 0.05 h/Mpc, expected 0.9849; near the particle grid the earlier start loses power (2.3 % at 0.13-0.25, 3.6 % at 0.25-0.37, 6 % at 0.37-0.62 of the Nyquist k, of which 1.5 % is the amplitude) |
| several realisations | `1,3` or `1-5` in the realisation column; each is its own run |
| smaller test (64^3-512^3) | same line with the smaller N; up to 512^3 needs no approval, larger needs it (CLAUDE.md) |
| pegasus (IUCAA) | site `pegasus`, queue `project` (project budget, 96 h) or `regular` (user budget, 48 h) or `debug` (4 h); GPU `gpu=1 nodes=2`. Needs `amgr login` for budgets (below) |
| second accounts | sites `swarajit-pegasus`, `swarajit-swarm`, `swarajit-pride` (README, "A second account") |
| swarm / leap | site `swarm` or `leap`, queue `workq`; Rockstar on pride, the other halo stages on swarm: swarm `post_site=pride post_stages=rockstar`, leap `post_site=pride post_stages=rockstar rest_site=swarm` |
| SIDM (self-interacting dark matter) | option `sidm=<sigma/m in cm^2/g>` [`sidm_w=<w km/s>`], e.g. `swarm workq default 2048 200 3 4 sidm=1 post_site=pride`: run `default2048_sidm1/r3`, twin of CDM `default2048/r3` (same ICs); swarm only (its SIDM install), 3 nodes x 60 cores at 2048^3; stage dprof in the chain. Guide section 20 |
| a run set up by hand | `python scripts/pkdgrav3_pipeline/production/setup_production.py --cosmo default --N 512 --L 200 --real 1 [--site S] [--schedule P]`, then `manager.py add <run.conf>` (or `add pegasus:<conf there>`; `--paused` to hold). `--schedule` registers and queues in one step |
| run only on one queue once | `manager.py queue-once <run> <queue> [project]` |
| halo jobs without core hours (pegasus) | `manager.py post-queue pegasus low_priority`; faster again: `manager.py post-queue pegasus -`; one run: `post-queue <run> <queue>` |
| start at a given time | `manager.py schedule <run> --priority P --at "YYYY-MM-DD HH:MM"` |
| submit now, ignoring the queue | page "Submit simulation", or `manager.py act submit_sim run=<run>` (add `force=1` to override the scratch-space check, `restart=1` to continue from the newest checkpoint) |
| stop it from starting | `manager.py unschedule <run>`; pause automation of a run: `manager.py pause <run>` / `resume` |
| change what runs at once | `manager.py limits max_sim_running=4 max_rockstar=2 ...`; close a queue: `manager.py queue <site> <queue> closed` (`drain`: running things go on, nothing new) |

Run names in commands: `Sahyadri_L200N2048/default2048/r15` for pawna, `<site>:Sahyadri_L200N2048/default2048/r81`
for other sites.

## 4. Doing what the page has no button for

The manager takes every action from one socket, `~/.sahyadri_mgr/gui.sock` on pawna. The page, the CLI and
`curl` use the same call, so anything the code can do is available:

```bash
python3 manager.py act <action> run=<name> key=value ...        # any action; values are strings
python3 manager.py retry|ack|pause|resume <run>                  # shortcuts
python3 manager.py postprocess <run> vpot|xcorr|vprof|parquet|all
# the same by hand:
curl -s --unix-socket ~/.sahyadri_mgr/gui.sock -H 'X-Sahyadri: 1' -H 'Content-Type: application/json' \
     -d '{"action":"retry","run":"swarm:Sahyadri_L200N2048/default2048/r6"}' http://localhost/api/action
curl -s --unix-socket ~/.sahyadri_mgr/gui.sock http://localhost/api/state     # all state as JSON
```

Actions (`manager.py` docstring and `Manager.action` in `manager.py` have the exact keys):
`add_run`, `remove_run`, `unretire`, `delete_preview`/`delete_run` (confirm by typing the run name), `pause`, `resume`,
`reload_conf`, `schedule`, `unschedule`, `set_priority`, `submit_sim`, `retry`, `ack`, `postprocess`, `queue_once`,
`set_queue`, `set_limits`, `set_maint`, `refresh`, `read_budgets`, `probe_nodes`, `dismiss_alert`, `plan_forget`,
`check_trash`, `trash_info`, `approve_trash`, `undo_trash`, `approve_purge`, `delete_leftover`, `rescue_leftovers`.
Deleting scratch data (`approve_trash`, `approve_purge`, `delete_run`) needs the user's approval (CLAUDE.md).

Restarting the manager is safe: state is in files and it catches up. `start_manager.sh stop` then `start`. A restart also
clears what the manager keeps only in memory (plan lines in error, the "back after shutdown" detection of a site; the
latter takes about 4 minutes, and a retry refused with "maintenance ... in progress" works after that). Jobs are not
touched. Do not edit `manager.json` of a run while the manager runs; stop it first, or use an action.

## 5. Errors: what they mean and what to do

First read the reason (`manager.py status`, the run's Notes, the log of the failed job). The three ways to resolve a
failed stage:

* **retry** (`manager.py retry <run>`): acknowledges the failure and submits the failed stage again, plus the stages
  after it. Use when the cause is gone or transient. vahc, rockstar and the archive continue where they stopped.
* **ack** (`manager.py ack <run>`): clears the red mark without submitting anything. Use for a failure that does not
  matter (a duplicate, a job you killed on purpose) when later stages can go on, or before doing the work by hand.
* **postprocess** (`manager.py postprocess <run> parquet|fits|...`): runs optional stages again (only before the
  archive; the archive is read-only afterwards).

| What you see | Meaning | Do |
|---|---|---|
| `sim ... stopped cleanly before the last output (wall time)` | pkdgrav3 wrote a checkpoint before the PBS wall time | nothing: restarted by itself, at most `max_sim_restarts` times (higher: `manager.py limits max_sim_restarts=10`) |
| sim failed, rc not 0 | pkdgrav3 crashed or a node problem | read `logs/sim.<run>.<job>.log` and `pbs.sim...out`; if the node was the cause, `manager.py act submit_sim run=<run> restart=1` (continues from the newest checkpoint); leap r92-r95 (seen, 27 Nov) exit 1 at start with no output and are not understood |
| `submit sim failed (rc 255): ssh: connect to host pegasus... timed out` | the manager could not reach the pegasus login node (seen 11-23 Dec from pawna) | check `ssh calam.shadab@pegasus.iucaa.in hostname` from pawna; when it works, `retry` the run (nothing had been submitted) |
| plan line `error ... setup_production.py on <site> failed ... Connection timed out/refused` | same cause, during set-up; errors are kept in memory and not retried until the line changes | when the site answers again: restart the manager (clears them), or edit the line |
| `amgr login needed ... token has expired` (budgets) | the amgr token of the pegasus account expired; the manager cannot read core-hours, runs keep their last estimate | interactive: `ssh -t calam.shadab@pegasus.iucaa.in amgr login` (and `cdhar.swarajit@...` for the second account); then "read now" on the page |
| `job vanished from PBS without an end event` | the job was deleted, lost in a node failure, or a duplicate was taken out | check `qstat`/events; if the stage did finish (`*_done` event) `ack` it; otherwise `retry` |
| `verify` passed but no archive starts (phase `post`) | seen 22 Dec (r9): a stale acknowledged duplicate job with a higher number hid the passed verify; fixed 23 Dec | update the install (`git pull`), restart the manager; or `retry` (runs verify again, about 1.5 h) |
| vahc killed at the wall time (rc 143, about 72 h) | long runs on pride need 2-3 jobs; vahc skips snapshots whose outputs exist | since 23 Dec resubmitted automatically (`wall_auto_retry` 3 per run); older failures: `retry` |
| vahc: `several .pkc snapshots for step NNNNN` | a copy of the snapshot outside `compressed/` (e.g. `compressed.lost_powercut_...`) was found | fixed 23 Dec (directories with `.lost_` are ignored): make sure the post site's checkout is up to date (pride: `/user1/shadab/sahyadri_pride/sahyadri-sandbox`, branch run-manager), then `retry` |
| rockstar batch failed | node hang, wall time | one automatic retry (`rs_auto_retry`); the finished snapshots are rescued first (`rs_salvage`); further failure: `retry` |
| `job ... did not start: node nodeN failed its check` | memory pressure or a leftover on the node | resubmitted on another node by itself; README "Node health"; `probe_nodes` re-reads them |
| `sim_stalled`, `drain_stalled`, `swap` alerts | watchdog (looks only, never acts) | README "Watchdog"; a hung drain may need the job to be stopped by the owner (`qdel`) and `retry`/`restart` |
| `archive paused` or `storage not responding` | queue `pawna archive` closed, or `/storage` hangs | `manager.py queue pawna archive open`; wait for storage, it resumes by itself |
| `maintenance of <site> ... in progress: nothing is submitted` | a window without an end (e.g. the pride/swarm cooling failure of 11 Dec) | if the site is up: wait for "is back" in the log (5-30 min after it answers), or `manager.py maint <site> clear`, then add the right window |
| run in phase `waiting to restart` | a simulation that stopped at its wall time waits for a slot or budget | check the site queue and budget; it goes by itself |
| `FAILED manager ... submit rockstar failed` | the manager itself could not reach the site | same as the ssh timeouts above; `retry` once reachable |
| failed run on a remote site after the site was fixed | the failure stays marked | `retry` |

Things not to do: delete or move scratch data by hand, `qdel` jobs of a running simulation without a reason (use
`pause` for the automation, or the STOP file route of the maintenance windows), run `qsub` yourself instead of through the
manager (CLAUDE.md: jobs only through PBS and the manager's submit scripts), change the install's branch (it stays
on `run-manager`), or approve a purge before the archive check passes.

## 6. When files must be cleaned or recreated to clear an error

Acknowledging or retrying only helps if the files the stage looks at are right. Stages skip work that looks done, so a
bad file left in place makes the retry fail again or silently keep wrong data. Rule: **look first, move aside rather than
delete when in doubt, and ask the user before deleting anything** (CLAUDE.md; this includes `.trash` purges,
`lost_after_chk*`, `*.left.*` and node leftovers). The manager never deletes on its own except what the page's own
buttons do after a typed confirmation.

What each stage skips on a rerun, and so what to remove to force it again:

| Stage | Skips | To redo | Notes |
|---|---|---|---|
| sim | restarts from the newest *complete* checkpoint (checked by `chk_complete.py`) | nothing to remove | incomplete checkpoints are ignored; outputs after the checkpoint are moved to `lost_after_chk<K>.<job>/` automatically |
| rockstar | a batch continues after its newest finished snapshot `m` (needs `out_A..out_<m-1>.list` and a whole `halos_<m>` set) | to redo snapshots, remove their `out_<n>.list` and `halos_<n>.*.bin` (snapshots the manager flags `rs_redo` after a restart rewrote outputs are rerun by it) and `retry` | after a node hang the finished snapshots are on the node's `/var/tmp`: *Rescue leftovers* (below) copies them to the halo directory first |
| ctrees | nothing: reruns the whole stage | remove nothing; it rewrites `out_<snap>.trees`, `hlists` | it deletes the Rockstar outputs when done, so a ctrees rerun after that needs them again |
| vahc | a snapshot whose `.vahc`, `.tens` (and `.vpot`) exist | remove those files for the snapshots, or set `PP_OVERWRITE=1` in `run.conf` (then `reload-conf` and `retry`): all are recomputed, the old ones copied to `halos/.../vahc_prev/`; `PP_SNAPS="0,5-10"` limits it | files are written via `.part` and renamed, so a killed job leaves no truncated output; a wrong output (made from the wrong snapshot files) is kept unless removed |
| fits | a table whose `compressed/out_<snap>_<table>.fits.gz` exists | delete that file (or run `compress_halo_outputs.py ... --overwrite` by hand) | `FITS_DELETE_ASCII=1` removes `.trees`/`.vahc` after a verified write, so the FITS cannot be remade without rerunning ctrees/vahc |
| fits with `HALO_FORMAT=both\|parquet` (branch `parquet-onepass`, `docs/parquet_onepass.md`) | a table or tree whose output files in every wanted format exist (`parquet/out_<snap>_<table>.parquet`, `parquet/trees/`) | delete that Parquet file (and the FITS with `both`); stale `*.parquet.part` of a killed job are removed at the start | there is no stage `parquet` then; verify's `parquet` check reads the files of the fits stage |
| parquet | a `.parquet` whose recorded FITS size and mtime still match | delete the file, or `manager.py postprocess <run> parquet` | files without a FITS source are removed by the stage itself |
| verify | caches `pkc_check` passes in `<state>/pkc_check_cache.json` by name, size, mtime | rerun after fixing the files | a wrong cache entry cannot arise from a changed file |
| reading an archived run | the archive holds only the kept particles (full snapshots at `KEEP_FULL_Z`, `KEEP_SUBSAMPLE_PCT` of the rest) | `PkcSnapshot(prefix, partial=True)` or `HaloReader(..., partial_pkc=True)`; strict by default so that scratch data cannot be read incomplete (`docs/reading_pkc.md`) |
| archive | files already copied and checked (same size and mtime) | nothing | a *read-only* archive file that differs from the source stops with "exists read-only in the archive and differs": never overwritten without the user's approval and a deliberate unlock |

Directories and files that cause or hide errors, and what to do with them:

| Where | What it is | Do |
|---|---|---|
| `<sim>/checkpoints/` of a run without staging (`SIM_STAGING=0`, the swarm runs) | pkdgrav3 writes there directly; since 25 Dec 2026 `job_sim.pbs` runs `prune_checkpoints.py` every `SIM_PRUNE_S` (30 min) and at the end, keeping the newest `SIM_KEEPCHK` complete ones. Earlier jobs did not: r6/r7/r70/r71/r81/r82 held 7-27 checkpoints (0.3 TB each), pruned by hand 25 Dec | `python3 scripts/pkdgrav3_pipeline/prune_checkpoints.py <sim>/checkpoints 2 --dry-run` shows what would go (drop `--dry-run` to delete; deleting needs the user's approval). A job already running keeps its old script: it prunes only after its next restart |
| `<sim>/lost_after_chk<K>.<job>/` | outputs of a rewound run (after a restart from checkpoint K); ignored by readers | keep until the run is verified; deleting needs the user's approval |
| `<sim>/compressed.lost_<why>/` (e.g. `compressed.lost_powercut_20261119`) | a copy of outputs lost in an incident, kept by hand | readers ignore it since 23 Dec (r6 vahc failed with "several .pkc snapshots for step 00124" before); no need to delete, but any other copy of a snapshot inside the run directory *outside* `lost_*` makes the reader refuse |
| node `/var/tmp/shadab_*` (staging, `shadab_rockstar_<job>`) | leftovers of killed jobs, can be hundreds of GB and hold the only copy of finished snapshots | Nodes card: *Rescue leftovers* (copies finished Rockstar snapshots back, then removes; keeps anything in use or unknown), or the leftover's own *delete* button (type the directory name); CLI: `manager.py act rescue_leftovers host=<node> confirm=<node>` and `act delete_leftover host=<node> dir=<dir> confirm=<dir>` |
| `<stage>.left.<job>` on the node | a stage set aside by the next job because an earlier job left it | may hold outputs never drained: look (`ls`, sizes) before deleting |
| `<sim>/snap.<step>.*` that are not planned outputs | written by a wall-time or STOP exit | ignored by the pipeline (the job log says "not used") |
| `<run>/STOP` | a stop request for pkdgrav3 (maintenance); pkdgrav3 deletes it | if a restart exits at once, check that no old `STOP` is there |
| `<SCRATCH>/.trash/<run>_<time>/` | data moved to trash with *approve trash* | *undo trash* restores it; purge only with the user's approval after the archive check |
| `~/.sahyadri_mgr/planned_runs.txt` lines in error | not files: kept in memory | restart the manager, or change the line |
| `<state>/manager.json` entries (`failed`, `acked`, `scheduled`) | the manager's memory of a run | change with actions; edit by hand only with the manager stopped |

Typical sequences:

1. *vahc output wrong for some snapshots* (e.g. made from the wrong files): fix the cause, move the bad
   `out_<snap>.vahc/.tens` aside (or `PP_SNAPS` + `PP_OVERWRITE=1`), `manager.py retry <run>`; then FITS and Parquet for
   those snapshots are stale too: delete their `compressed/out_<snap>_vahc.fits.gz`, `_tens`, `_basic` and the matching
   `parquet/` files and run `postprocess <run> all` or retry the chain (ask first: these are kept data).
2. *Rockstar batch keeps failing after a node hang*: *Rescue leftovers* on the node, then `retry`.
3. *Disk full on scratch*: do not delete run data to make room; close the queue (`manager.py queue <site> <queue>
   closed`), wait for finished runs to be archived and approved for purge, or ask the user.
4. *A restart refuses to run*: `ls <sim>/checkpoints`, check `chk_complete.py <sim>/checkpoints`; an incomplete
   newest checkpoint is skipped automatically, so a refusal usually means none is complete: do not delete the others.

## 7. After a run finishes

1. `verify` passes (all checks), then the archive copies and checks the kept data automatically.
2. `manager.py status --all` shows `archived`; check the run's card for the archive result.
3. Deleting scratch data is two steps on the page ("move to trash", then "purge"), each re-checking the archive; both
   need the user's approval.
4. Data for the website: `docs/web_release.md`.

## 8. Known open items (23 Dec 2026)

* pawna cannot reach `pegasus.iucaa.in` port 22 (the manager's connections to pegasus fail; pegasus r2 restart, r11,
  r63, swarajit-pegasus r40 and plan lines r50-r69 wait for it); the same host answers from a laptop.
* leap r91 (phase `simulation`, no job), r92-r95 (failed 27 Nov), r96 not started.
* pegasus r11, r63 never ran (submit failed); r2 waits for a restart.
* swarm r6 and r7 vahc retries running on pride (resubmitted 23 Dec).
