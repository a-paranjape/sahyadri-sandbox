"""Keep the newest N complete checkpoints of a run, delete the older ones.  prune_checkpoints.py <dir> <N> [--dry-run]

For runs without staging (SIM_STAGING=0: pkdgrav3 writes its checkpoints straight to <run>/checkpoints/), where nothing
else prunes them (the staging drain does it with KEEPCHK; swarm r81/r82/r70/r71 had 7-27 checkpoints of ~0.3 TB each on
25 Dec 2026). Called by job_sim.pbs while the simulation runs (SIM_KEEPCHK, SIM_PRUNE_S) and once when it ends.

* Complete means chk_complete.check (restart file, .pkl, every data piece, whole particle records).
* Everything older than the N-th newest complete checkpoint is removed: its files only, named <name>.<step>.chk*.
  A newer checkpoint that is not complete is being written (or broken): it stays, and does not count among the N.
* N = 0 or fewer than N complete checkpoints: nothing is removed.
* Nothing but those files in ``dir`` is ever touched (no recursion, no directories).
Standard library only. Prints one line per removed checkpoint.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chk_complete  # noqa: E402


def plan(d, keep):
    """(kept bases, [(base, files)] to remove) for checkpoint directory ``d`` keeping the newest ``keep`` complete."""
    bases = {}
    for f in os.listdir(d):
        m = re.match(r'^(.*\.(\d+)\.chk)(\..*)?$', f)
        if m and os.path.isfile(os.path.join(d, f)):
            bases.setdefault((int(m.group(2)), m.group(1)), []).append(f)
    order = sorted(bases)
    complete = [k for k in order if chk_complete.check(os.path.join(d, k[1]))[0]]
    if keep <= 0 or len(complete) < keep:
        return order, []
    cut = complete[-keep]
    drop = [(k, bases[k]) for k in order if k < cut]
    return [k for k in order if k >= cut], drop


def main(argv):
    dry = '--dry-run' in argv
    args = [a for a in argv if not a.startswith('--')]
    d, keep = args[0], int(args[1])
    kept, drop = plan(d, keep)
    for (step, base), files in drop:
        if not dry:
            for f in files:
                os.remove(os.path.join(d, f))
        print('%s %s: %d files' % ('would remove' if dry else 'removed', base, len(files)))
    print('kept: %s' % ' '.join(str(k[0]) for k in kept))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
