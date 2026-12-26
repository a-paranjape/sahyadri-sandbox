# Handover: deploy of the SIDM branch and the first SIDM 2048^3 run (from the SIDM session, 26 Dec 2026)

For the session that operates the run manager. Written by the SIDM session (pkdgrav3 fork, branch `sidm`;
sahyadri-sandbox, branch `run-manager-sidm`). On 26 Dec 2026 the user asked for the two steps below to be handed to
you. Both change production: do each when the user says so. Step 3 is a 2048^3 run, so it also needs the user's
approval of that run.

## 1. Where things stand

| Item | State (26 Dec 2026) |
|---|---|
| SIDM code | pkdgrav3 release `v3.5.1-sidm.1`: annotated tag on c8bb437c of github.com/shadaba/pkdgrav3, branch `sidm`. The release document is `docs/sidm.md` there; every test and measurement is in `tests/sidm/WORKLOG.md`. It has the same gravity fix as your CDM release v3.5.1-snapcomp.2: d760d07e and 5cfed5d9 change `gravity/grav2.cxx` line for line alike |
| SIDM install (swarm, production) | `/user1/shadab/sahyadri_pipeline/pkdgrav3_sidm`, next to `pkdgrav3_io`. Built from the tag by `install_sidm.sh` (26 Dec, 444 s; the first try hit the Lustre cmake error, the automatic retry passed). Its `README.txt` gives the release, the compiler and the flags: conda-forge gcc 15.3.0 of the production env (linked, unchanged), Release, icelake-server. Bitwise check `verify_bitwise.pbs` job 1803351 (compute-1-2, 16 cores, 21:47): PASS. Test 1 is bitwise identical on 1, 2 and 4 ranks and to the 23 Dec reference (16422 events); Test 5 gives the reference's z = 0 snapshot and all 3912 SIDM lines bitwise. No run uses it yet |
| Branch `run-manager-sidm` | pushed; 5938773 points `SITES['swarm']['pkd_sidm']` at the install above, and the next commit adds this file. Not merged, nothing deployed |
| Branch `run-manager` | 12 commits since the merge base 4326444 (one-pass Parquet, `HALO_FORMAT=parquet`, v3.5.1-snapcomp.2 with `SIM_BUILD=build_sc2`). A trial merge (`git merge-tree`, run-manager 56792ae with run-manager-sidm 8501b9c) conflicts in 4 files: `setup_production.py`, `manager.py`, `docs/api/README.md` and `docs/api/tools/sahyadri_manager/manager.md` |
| How a run names its code | the first line of every SIDM job's log, a restore too: `pkdgrav3 3.5.1 (git v3.5.1-sidm.1) using Python ...`. Every `.pkc` header: `sim.code_git` = `v3.5.1-sidm.1` and a `sidm` member with the model and parameters (pkcreader: `s.info['sidm']`) |

## 2. Step 2: merge `run-manager-sidm` into `run-manager` and deploy

What the branch brings: 17 commits since 4326444, described in guide section 20.
- **SIDM runs.**
  - Plan options `sidm=`, `sidm_w=`, `sidm_kappa=`, `sidm_pmax=`, `sidm_seed=`, `sidm_neighbors=`, `sidm_max_grav_steps=`, `int_pos=`, `pkd=` and `pkd_par=`. The same flags exist in `setup_production.py` (`--sidm`, ...).
  - Run names are `<cosmo><N>_sidm<sigma>[w<w>]`.
  - Each site's SIDM install is `SITES[site]['pkd_sidm']`; only swarm has one.
  - SIDM memory: +56 B per particle. Checkpoints: 72 B per particle.
  - swarm 2048^3 runs on 3 nodes × 60 cores (`sidm_cores`).
- **Stage dprof**, individual halo profiles (`job_dprof.pbs`, `postprocess.sh dprof`). On by default for SIDM runs, off for CDM (`DPROF=0`). `post_site_conf.py` sets `DPROF_*` for pride.
- **`install_sidm.sh`** (builds the SIDM install), guide sections 20 and 20.1, a runbook row, docs/api.
- **`tools/merge_checks/cdm_unchanged.py`**, the checks of item 2 below.
- **CDM runs.** New run.conf files get `DM_MODEL=cdm` and a DPROF block (`DPROF=0`), and `postprocess.sh` gets a `dprof` entry. Nothing else changes. Runs set up before keep their run.conf: the code that reads `DM_MODEL` defaults to `cdm`.

Procedure:
1. **Merge in a work checkout**, not in a production clone. Resolve the conflicts:
   - **`setup_production.py`: keep both sides.** Your `sim_build()` tests `a.pkd_io_root`. For `--sidm`, the argument handling has already set that to `pkd_sidm` before any file is written. The SIDM install has only `build/`, so an SIDM run.conf gets `SIM_BUILD` commented out, and `job_sim.pbs` runs `$PKD_IO_ROOT/build/pkdgrav3` of the SIDM install, as intended. Your `HALO_FORMAT=parquet` default then holds for SIDM runs too.
   - **`manager.py`:** keep both sides' changes.
   - **`docs/api`:** regenerate with `python3 tools/gen_api_docs.py`.
2. **Check the merge:**
   ```
   python3 tools/merge_checks/cdm_unchanged.py OLD NEW --python PY --plan PLAN
   ```
   - OLD: a checkout of run-manager before the merge.
   - NEW: the merged checkout.
   - PY: a Python with the pipeline's packages.
   - PLAN: a copy of `~/.sahyadri_mgr/planned_runs.txt`.

   On 26 Dec (4326444 against run-manager-sidm) it gave:
   - **Check 1:** 11 CDM configurations (pawna, swarm, pegasus with GPUs, leap; doubles). Each differs in 18 lines, only `DM_MODEL`/`DPROF` and the `dprof` entry.
   - **Check 2:** the manager's names and set-up commands are identical for all 107 lines of the production plan.
   - **Check 3:** the post-site file differs only in the stage list and the `DM_MODEL`/`DPROF` lines (20 cores on pride).
   - **Check 4:** the SIDM set-up of r81 has `PKD_IO_ROOT` = the SIDM install, 3 nodes × 60 cores, 480gb, `scatter:excl`, `DM_MODEL=sidm`.

   After the merge, expect the same, with check 4 also showing `#SIM_BUILD=...` commented out. The script writes only into a new temporary directory, which it names at the end.
3. **Deploy as in guide 15.5.**
   - Fast-forward `run-manager` to the merge and push.
   - Run `git pull --ff-only` in every install, each only while no vahc, fits or parquet job of that site is running:
     - pawna `/user/shadab/sahyadri_prod/sahyadri-sandbox`
     - swarm `/user1/shadab/sahyadri_pipeline/sahyadri-sandbox`
     - pride `/user1/shadab/sahyadri_pride/sahyadri-sandbox`
     - leap `/user1/shadab/sahyadri_c7/sahyadri-sandbox`
     - pegasus `~/sahyadri_pipeline/sahyadri-sandbox`
   - Then run `start_manager.sh stop` and `start` on pawna.

## 3. Step 3: the SIDM 2048^3 run (r81, sigma/m = 1 cm^2/g)

**The plan line**, for `~/.sahyadri_mgr/planned_runs.txt` on pawna:
```
swarm      workq    default    2048  200  81     4         sidm=1 post_site=pride
```
- **Run and twin.** The run is `Sahyadri_L200N2048/default2048_sidm1/r81`, the SIDM twin of CDM `default2048/r81` (sim_81, running). It has the same seed (964025), hence the same initial conditions and particle IDs. Priority 4 puts it ahead of the CDM r83–r90 (priority 5).
- **Resources** (from `setup_production.py`):
  - 3 exclusive nodes × 60 cores, 480gb each.
  - 2 MPI ranks per node (6 ranks × 30 threads), `place=scatter:excl`.
  - 72 h jobs, restarted from the newest checkpoint as for CDM.
- **PBS limits on swarm** (per user, `qstat -Bf`):
  - `max_run_res.ncpus` is 310 and `max_queued_res.ncpus` is 384 (queued plus running).
  - The SIDM job (180 cores) fits beside one CDM simulation (128): 308.
  - While two CDM simulations of the account run, as now (sim_81 and sim_82, 256 cores), PBS refuses even to queue it: 256 + 180 > 384.
  - `queues.txt` has no swarm limits. Check how the manager treats a refused qsub, or add the line with `hold` and start it from the page once one CDM simulation is done.
  - It also needs 3 nodes free at the same time.
- **Memory and disk**, projected from the 256^3 L200 runs on swarm (`/usr/bin/time` max RSS and pkdgrav3's resident-size lines):
  - About 120 B per particle (1.03 TB) at the end of a run.
  - A peak of about 126 B (1.08 TB) during the start-of-run rates pass: 360–385 GB of a node's 480.
  - Checkpoints: 72 B per particle = 618 GB each, the newest 2 kept, so about 1.24 TB on `/user1` besides the snapshots.
- **Time:**
  - Measured at 256^3 L200 on swarm, with both runs on the same gravity code (with the fix): SIDM / CDM wall 1.12 (7230 / 6456 s).
  - CDM r7 at 2048^3, before the fix, took 395 h on 128 cores = 50,500 core-hours. If the fix gains nothing at that size, SIDM needs about 56,600 core-hours: roughly 314 h on 180 cores, i.e. 5 jobs of 72 h.
  - The fix's gain at 2048^3 is not measured, nor what 6 ranks lose against 4.
- **What to look at in the first job:**
  - The job's line `pkdgrav3 binary /user1/shadab/sahyadri_pipeline/pkdgrav3_sidm/build/pkdgrav3`, and the log's first line `pkdgrav3 3.5.1 (git v3.5.1-sidm.1) ...`.
  - `SIDM: rates of 8589934592 particles (start of run)`.
  - Then one line per sub-step: `SIDM: active ... events ... (total ...) rounds ... max P ... passes ...`.
  - A sub-step whose largest pair probability would exceed 0.1 is scattered in several passes of dt/n (`passes` > 1), so `max P`, taken over the passes, stays below 0.1. `WARNING: SIDM: max P_ij = ... > 0.100` means a pass still exceeded the bound; it should not appear (at 256^3 L200 max P was 0.048, with no sub-step split).
  - Look out for `WARNING: SIDM: ... open candidates left after 64 rounds` and for any `assert` line. Neither should appear.
  - Memory: pkdgrav3's resident size after each gravity step, about 190 GB per rank at most (two ranks per node).
  - Speed: seconds per step against the CDM twin's at the same steps. sim_81 runs the older production build, without the fix.
- **Restarts:**
  - A restore draws new random numbers: the draws are keyed by the time, which a restore recomputes in its last bits. A restarted run is another, equally valid realisation, not bitwise the uninterrupted one. Totals of runs differ by about 1% (128^3 tests).
  - The first SIDM line after a restore shows the run's total as that sub-step's events.
  - Neither is an error.
- **The SIDM install:**
  - Do not rebuild it while a run names it (`install_sidm.sh` refuses without `FORCE=1`).
  - A new release goes into a new directory, is checked, and then `pkd_sidm` points to it (guide 20.1).
- **Matched SIDM/CDM profile ratios:** dprof runs for the SIDM run by itself. For the ratios, run `postprocess dprof` on the CDM twin `default2048/r81` while its kept full snapshots are still on scratch (guide 20, row "Stage dprof"). Otherwise, run the SIDM run's dprof again later.

## 4. References

- **SIDM physics, code and tests:** the fork's `docs/sidm.md` and `tests/sidm/WORKLOG.md`, or ask the SIDM session.
- **The install and its check:** guide 20.1. The check takes 16 cores, about 22 min:
  ```
  qsub -l select=1:ncpus=16:mpiprocs=4:mem=16gb:host=<node> -v PKD=<install>/build/pkdgrav3,NAME=<name>,REF=/user1/shadab/sidm_pkdgrav3/runs_swarm/test5_install49/s1m16k4,SRC=<install>/pkdgrav3 /user1/shadab/sidm_pkdgrav3/pkdgrav3/tests/sidm/swarm/verify_bitwise.pbs
  ```
- **Test areas** of the SIDM session on `/user1` (scratch_test, scratch_test2, the 3-node and restore tests, the test builds): the user decides when they are deleted. No production run uses them.
