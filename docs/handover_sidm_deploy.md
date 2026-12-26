# Handover: deploy of the SIDM branch and the first SIDM 2048^3 run (from the SIDM session, 26 Dec 2026)

For the session that operates the run manager. Written by the SIDM session (pkdgrav3 fork, branch `sidm`;
sahyadri-sandbox, branch `run-manager-sidm`). On 26 Dec 2026 the user asked for the two steps below to be handed to
you. Both change production: do each when the user says so. Step 3 is a 2048^3 run, so it also needs the user's
approval of that run, and it comes after step 2 (the manager must know the SIDM options).

## 1. Where things stand

| Item | State (26 Dec 2026) |
|---|---|
| SIDM code | pkdgrav3 release `v3.5.1-sidm.1`: annotated tag on c8bb437c of github.com/shadaba/pkdgrav3, branch `sidm`. The release document is `docs/sidm.md` there; every test and measurement is in `tests/sidm/WORKLOG.md`. It has the gravity fix of your CDM release v3.5.1-snapcomp.2: d760d07e (sidm) and 5cfed5d9 (the snapcomp.2 tag) add the same three lines to `gravity/grav2.cxx` |
| SIDM install (swarm, production) | `/user1/shadab/sahyadri_pipeline/pkdgrav3_sidm`, next to `pkdgrav3_io`, built from the tag by `install_sidm.sh` (26 Dec, 444 s; the first try hit the Lustre cmake error, the automatic retry passed). Its `README.txt` gives the release, the compiler and the flags: conda-forge gcc 15.3.0 of the production env (linked, unchanged), Release, icelake-server. It has `build/` (pkdgrav3) and `build_snapcomp/` (pkc tools), no `build_sc2/`. Bitwise check `verify_bitwise.pbs` job 1803351 (compute-1-2, 16 cores, 21:47): PASS. Test 1 is bitwise identical on 1, 2 and 4 ranks and to the 23 Dec reference (16422 events); Test 5 gives the reference's z = 0 snapshot and all 3912 SIDM lines bitwise. No run uses it yet |
| Branch `run-manager-sidm` | pushed. Since the merge base 4326444: the SIDM options, stage dprof, `install_sidm.sh`, guide sections 20 and 20.1, `tools/merge_checks/cdm_unchanged.py`, and `SITES['swarm']['pkd_sidm']` naming the install above (5938773). Not merged, nothing deployed |
| Branch `run-manager` | 14 commits since 4326444 (one-pass Parquet, `HALO_FORMAT=parquet`, v3.5.1-snapcomp.2 with `SIM_BUILD=build_sc2`, `set_sim_build.sh`). A trial merge (`git merge-tree`, run-manager 5862f4d with run-manager-sidm 5f44bdf) conflicts in two hunks each of `setup_production.py` and `manager.py`, and in the generated `docs/api/README.md` and `docs/api/tools/sahyadri_manager/manager.md` |
| How a run names its code | the first line of every SIDM job's log, a restore too: `pkdgrav3 3.5.1 (git v3.5.1-sidm.1) using Python ...`. Every `.pkc` header: `sim.code_git` = `v3.5.1-sidm.1` and a `sidm` member with the model and parameters (pkcreader: `s.info['sidm']`) |

## 2. Step 2: merge `run-manager-sidm` into `run-manager` and deploy

What the branch brings (guide section 20):
- **SIDM runs.**
  - Plan options `sidm=`, `sidm_w=`, `sidm_kappa=`, `sidm_pmax=`, `sidm_seed=`, `sidm_neighbors=`, `sidm_max_grav_steps=`, `int_pos=`, `pkd=` and `pkd_par=`. They match the `setup_production.py` flags (`--sidm`, ...).
  - Run names are `<cosmo><N>_sidm<sigma>[w<w>]`. The SIDM seed defaults to the realisation's initial-condition seed.
  - Each site's SIDM install is `SITES[site]['pkd_sidm']`; only swarm has one.
  - Memory: 56 B per particle over CDM (`SIDM_BPP`; 55.9 measured at 256^3). Checkpoints: 72 B per particle against CDM's 36.
  - On swarm, a 2048^3 run takes 3 whole nodes × 60 cores (`sidm_cores`).
- **Stage dprof**, individual halo profiles (`job_dprof.pbs`):
  - in the chain after vahc with `DPROF=1`, the default for SIDM runs (CDM: `DPROF=0`);
  - for any run, also `manager.py postprocess <run> dprof` or `postprocess.sh dprof`;
  - `post_site_conf.py` sets `DPROF_*` for pride.
- **`install_sidm.sh`** (builds an SIDM install), guide sections 20 and 20.1, a runbook row, docs/api.
- **`tools/merge_checks/cdm_unchanged.py`**, the checks of item 2 below.
- **CDM runs.** New run.conf files get `DM_MODEL=cdm` and a DPROF block (`DPROF=0`), and `postprocess.sh` gets a `dprof` entry. Nothing else changes. Runs set up before keep their run.conf: the code that reads `DM_MODEL` defaults to `cdm`.
- **Your `set_sim_build.sh`** leaves SIDM runs alone. It skips a run.conf whose `PKD_IO_ROOT` names another install, and an install without `build_sc2`.

Procedure:
1. **Merge in a work checkout**, not in a production clone. Resolve each conflict by keeping both sides:
   - **`setup_production.py`**, the run.conf template in `main()`:
     - Hunk 1: run-manager's `HALO_FORMAT` comment lines and `HALO_FORMAT=parquet`, then the SIDM side's `%(model)s`, then `%(potstats)s'''`. In the `% dict(` that follows, put the SIDM side's `model=model_block(a, seed) + '\n' + dprof_block(a, N, res),` before run-manager's arguments.
     - Hunk 2: take run-manager's line, and replace its `chk_bpp=48 if a.no_int_pos else 36` with the SIDM side's `chk_bpp=(48 if a.no_int_pos else 36) + (SIDM_CHK_BPP if a.sidm is not None else 0)`. The rest of the two lines is the same.
     - An SIDM run then keeps the SIDM install's own binary:
       - `--sidm` sets `a.pkd_io_root` to `pkd_sidm` right after `parse_args`, before the site defaults.
       - Your `sim_build(a)` runs when run.conf is written. It finds no `build_sc2/pkdgrav3` in the SIDM install, so it writes `#SIM_BUILD=build_sc2 ... build / build_gpu is used`.
       - `job_sim.pbs` therefore runs `$PKD_IO_ROOT/build/pkdgrav3`.
       - `HALO_FORMAT=parquet` applies to SIDM runs too.
   - **`manager.py`**:
     - Hunk 1, `post_of()`: keep run-manager's `onepass` (no stage parquet with `HALO_FORMAT=both|parquet`) and the SIDM side's dprof after vahc, and keep both docstring sentences:
       ```python
       onepass = (E.get('HALO_FORMAT') or 'fits').strip().lower() in ('both', 'parquet')
       out = ['ctrees', 'vahc', 'fits', 'parquet', 'verify'] if E.get('PARQUET', '0') == '1' and not onepass else list(POST)
       if E.get('DPROF', '0') == '1':
           out.insert(out.index('vahc') + 1, 'dprof')
       return out
       ```
     - Hunk 2, the `postprocess` chains: keep the SIDM side's `chains` (with `dprof='dprof,verify'`, and dprof in `all`) and run-manager's test `if 'parquet' in post_of(run.E):` with its comment.
   - **`docs/api`**: take either side, then run `python3 tools/gen_api_docs.py`. Afterwards, `--check` must report it up to date.
2. **Check the merge:**
   ```
   python3 tools/merge_checks/cdm_unchanged.py OLD NEW --python PY --plan PLAN
   ```
   - OLD: a checkout of run-manager before the merge.
   - NEW: the merged checkout.
   - PY: a Python with the pipeline's packages.
   - PLAN: a copy of `~/.sahyadri_mgr/planned_runs.txt`.

   On 26 Dec, before the merge (OLD 4326444, NEW run-manager-sidm), it gave:
   - **Check 1:** 11 CDM configurations (pawna, swarm, pegasus with GPUs, leap; doubles). Each differs in 18 lines, only `DM_MODEL`/`DPROF` and the `dprof` entry.
   - **Check 2:** the manager's names and set-up commands are identical for all 107 lines of the production plan.
   - **Check 3:** the post-site file differs only in the stage list and the `DM_MODEL`/`DPROF` lines (20 cores on pride).
   - **Check 4:** the SIDM set-up of r81 has `PKD_IO_ROOT` = the SIDM install, 3 nodes × 60 cores, 480gb, `scatter:excl`, `DM_MODEL=sidm`.

   After the merge (OLD = run-manager 5862f4d), expect the same.
   - Check 4 then also prints `#SIM_BUILD=build_sc2`. But on a machine without the SIDM install that line is commented anyway, so this is no test: the real test is the run.conf the manager writes on swarm (step 3).
   - The script writes only into a new temporary directory, which it names at the end.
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

**The plan line**, for `~/.sahyadri_mgr/planned_runs.txt` on pawna. With `hold`, the manager sets the run up at once and registers it paused, so it can be checked before you start it from the page:
```
swarm      workq    default    2048  200  81     4         sidm=1 post_site=pride hold
```
- **Run and twin.**
  - The run is `Sahyadri_L200N2048/default2048_sidm1/r81`, the SIDM twin of CDM `default2048/r81` (sim_81, running).
  - It has the same seed (964025, `config/sims/seeds.txt`), hence the same initial conditions and particle IDs.
  - Priority 4 puts it ahead of the CDM r83–r90 (priority 5).
- **Check before starting it**, in the run.conf the manager wrote on swarm:
  - `PKD_IO_ROOT=/user1/shadab/sahyadri_pipeline/pkdgrav3_sidm`, and `#SIM_BUILD=build_sc2` commented out;
  - `SIM_NCPU=60; SIM_MEM=480gb; SIM_WALL=72:00:00` and `SIM_NODES=3; SIM_MPIPROCS=2; SIM_PLACE=scatter:excl`;
  - `DM_MODEL=sidm; SIDM_SIGMA=1; SIDM_W=0; SIDM_SEED=964025` and `DPROF=1`;
  - `HALO_FORMAT=parquet`, the default for new runs. The CDM twin r81 was set up before that default, so it keeps FITS. Whether the twins' halo products should match (`both` or `fits` for the SIDM run) is the user's choice;
  - in p.par: `bDoSIDM`, `dSIDMCrossSection`, `dSIDMVelScale`, `dSIDMTimestepKappa`, `dSIDMMaxPairProb`, `nSIDMNeighbors`, `dSIDMMaxGravSteps`, `iSIDMSeed`.
- **When it can start.**
  - The manager runs at most 2 simulations on swarm, counting those waiting in PBS (`config.json`, sites.swarm: `max_sim_running` 2).
  - A wall-time restart is queued at priority -1, ahead of every plan line.
  - So while sim_81 and sim_82 run, the SIDM run starts only when one of them has finished its last job, or has been paused (the user's call). Their wall-time restarts do not give it a slot.
  - For scale: r81 is in its third job. Its first two ran 571 steps; r7 needed 2126 steps in 7 jobs.
  - It needs 3 nodes free at once. While it waits in PBS, it holds one of the 2 slots.
- **PBS limits on swarm** (per user, `qstat -Bf`): 310 cores running, 384 queued plus running.
  - The SIDM job (180) and one CDM simulation (128) make 308, within both limits.
  - A third simulation would exceed them (436), so keep `max_sim_running` at 2 on swarm while the SIDM run is in.
  - At 308, any other job of the account on swarm delays the next simulation start, including tests of the SIDM session.
  - The post-processing of these runs is on pride (`post_site=pride`), outside these limits.
- **Resources** (from `setup_production.py`):
  - 3 exclusive nodes × 60 cores, 480gb each.
  - 2 MPI ranks per node (6 ranks × 30 threads).
  - 72 h jobs, restarted from the newest checkpoint as for CDM. `max_sim_restarts` is 10 on swarm; about 5 jobs are expected.
- **Memory and disk.** The source is the WORKLOG of 25 Dec: production CDM r81's max RSS (80.7 B per particle) plus the SIDM record as measured at 256^3.
  - About 120 B per particle (1.03 TB) at the end of a run.
  - The start-of-run rates pass adds 14 B per particle while it runs, when the run's memory is about 8 B lower.
  - That gives a peak of about 126 B (1.08 TB): about 360 GB per node, of the 480gb asked. The WORKLOG's range of 360–385 GB includes the case without commit 70db032b, which the release has.
  - Checkpoints: 72 B per particle = 618 GB each. The newest 2 are kept (`SIM_KEEPCHK=2`): about 1.24 TB on `/user1` besides the snapshots.
- **Time:**
  - Measured at 256^3 L200 on swarm, both runs on the same gravity code (with the fix): SIDM / CDM wall 1.12 (7230 / 6456 s).
  - CDM r7 at 2048^3, before the fix: 395 h in 7 jobs on 128 cores, 50,500 core-hours.
  - If the fix gained nothing at that size, SIDM would need about 56,600 core-hours: roughly 314 h on 180 cores, 5 jobs of 72 h.
  - Not measured: the fix's gain at 2048^3, and what 6 ranks lose against 4.
- **What to look at in the first job:**
  - The job's line `pkdgrav3 binary /user1/shadab/sahyadri_pipeline/pkdgrav3_sidm/build/pkdgrav3`, and the log's first line `pkdgrav3 3.5.1 (git v3.5.1-sidm.1) ...`.
  - The line `SIDM: rates of 8589934592 particles (start of run), min dtSIDM ...`.
  - Then one line per sub-step: `SIDM: active ... events ... (total ...) rounds ... max P ... passes ...`.
  - **max P.** A sub-step whose largest pair probability would exceed 0.1 is scattered in several passes of dt/n (`passes` > 1), so `max P`, taken over the passes, stays below 0.1. The line `WARNING: SIDM: max P_ij = ... > 0.100` means a pass still exceeded the bound. It should not appear: at 256^3 L200, max P was 0.048, with no sub-step split.
  - Look out for `WARNING: SIDM: ... open candidates left after 64 rounds` and for any `assert` line. Neither should appear.
  - **Memory:** pkdgrav3's `resident size:` line after every gravity step (GiB per rank). Projected: about 168 GiB per rank during the start-of-run rates pass, about 160 GiB at the end of the run.
  - **Speed:** compare seconds per step with the CDM twin's only where both ran the same gravity code.
    - The production `build/` lacks the fix; `build_sc2` has it.
    - A CDM job's binary is given by its run.conf's `SIM_BUILD`, and, in jobs started after 26 Dec, by its `pkdgrav3 binary` line.
- **Restarts:**
  - A wall-time restart restores a checkpoint inside an output interval.
    - The random draws are keyed by the time. The restore recomputes the step size, whose last bits then differ, so the run goes on with new random numbers.
    - The result is another, equally valid realisation, not bitwise the uninterrupted run. (A restore at an output time does reproduce it: in a Mac test, 297 SIDM lines were identical.)
  - Event totals of equivalent runs differ by about 1%: 128^3 on swarm, three runs with and without restores, sd 0.97%.
  - The first SIDM line after a restore shows the run's total as that sub-step's events.
  - None of this is an error.
- **The SIDM install:**
  - Do not rebuild it while a run names it (`install_sidm.sh` refuses without `FORCE=1`).
  - A new release goes into a new directory, is checked, and then `pkd_sidm` points to it (guide 20.1, row Update).
- **Matched SIDM/CDM profile ratios** (guide 20, row "Stage dprof"):
  - The SIDM run's own dprof runs in its chain (`DPROF=1`), but the ratios need the CDM twin's profiles first.
  - So run dprof on `default2048/r81` while its kept full snapshots are still on scratch, before its archive. After the merge, the command is `manager.py postprocess <run> dprof`.
  - r81 was set up before the merge, so its run.conf has no `DPROF_*` lines.
    - Its dprof job then takes `PP_NCPU`, `PP_MEM` and 24 h (`submit_pipeline.sh`), not the 20 cores, 160gb and 72 h that `post_site_conf.py` gives new runs on pride.
    - No dprof job has been run yet on a run set up before the merge: check the first one.
  - Otherwise, run the SIDM run's dprof again later: finished snapshots are skipped, and the ratios are added.

## 4. References

- **SIDM physics, code and tests:** the fork's `docs/sidm.md` and `tests/sidm/WORKLOG.md`, or ask the SIDM session.
- **The install and its check:** guide 20.1. The check takes 16 cores, about 22 min:
  ```
  qsub -l select=1:ncpus=16:mpiprocs=4:mem=16gb:host=<node> -v PKD=<install>/build/pkdgrav3,NAME=<name>,REF=/user1/shadab/sidm_pkdgrav3/runs_swarm/test5_install49/s1m16k4,SRC=<install>/pkdgrav3 /user1/shadab/sidm_pkdgrav3/pkdgrav3/tests/sidm/swarm/verify_bitwise.pbs
  ```
- **Test areas** of the SIDM session on `/user1` (the test runs, scratch_test, scratch_test2, the 3-node and restore tests, the test installs and builds) were deleted on 26 Dec with the user's approval. No production run used them. Kept: the check's references `runs_swarm/test1_box` and `runs_swarm/test5_install49` (keep them while installs are still being checked), the check's output for the production install (`runs_swarm/verify_prod_sidm1.out`), `scratch_test2/outputs_test.txt` (the output list of the 128^3 test scripts), the work clones and the work-area install `sahyadri_sidm/pkdgrav3_io`.
