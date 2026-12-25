#!/bin/bash
# Separate pkdgrav3 install for SIDM runs (branch sidm of github.com/shadaba/pkdgrav3) next to a production install
# made by install_production.sh: the deploy of the sidm branch. setup_production.py --sidm uses the directory that
# SITES[site]['pkd_sidm'] names (run.conf PKD_IO_ROOT).
#   bash install_sidm.sh swarm [DIR]    DIR default /user1/$USER/sahyadri_sidm/pkdgrav3_io (work area); production
#                                       /user1/$USER/sahyadri_pipeline/pkdgrav3_sidm, next to pkdgrav3_io
#   PKD_COMMIT=<sha>   that commit of the branch, checked out detached (default: the branch head, fast-forwarded)
#   FORCE=1            rebuild DIR although runs in the site's production scratch name it (their restarts would get
#                      the new binary)
# What it does: clone (or fetch) the branch into DIR/pkdgrav3; link DIR/env to the production conda environment
# (<production>/pkdgrav3_io/env: compilers, MPI, HDF5, FFTW, Python; linked, not copied or changed); build with the
# clone's tools/pegasus/compile_pegasus.sh, the same recipe as the production pkdgrav3 (CMake Release,
# -DTARGET_ARCHITECTURE=$ARCH, the env's compilers and libraries; DIR/build/pkdgrav3, then the snapcomp tools in
# DIR/build_snapcomp); write DIR/README.txt (commit, compiler, flags) and DIR/install_sidm.<date>.log. On the login
# node, ~3 min from scratch (NJ=12). The production install is only read.
# A run uses the binary its run.conf names for all its jobs. Update: build a new directory (or this one when no run
# names it), check it with tests/sidm/swarm/verify_bitwise.pbs of the pkdgrav3 fork, then point SITES pkd_sidm at it;
# runs set up before keep theirs.
set -eu
SITE=${1:?usage: install_sidm.sh swarm [DIR]}
case $SITE in
  swarm) R=${2:-/user1/$USER/sahyadri_sidm/pkdgrav3_io}; PROD=${PROD:-/user1/$USER/sahyadri_pipeline/pkdgrav3_io}
         ARCH=icelake-server; SCR=/user1/$USER/sahyadri_scratch ;;
  *) echo "install_sidm.sh: no SIDM install recipe for $SITE yet"; exit 1 ;;
esac
BRANCH=${PKD_BRANCH:-sidm}
stamp() { echo "[$(date '+%F %T')] $*"; }
[ -d "$PROD/env" ] || { echo "no production environment $PROD/env (install_production.sh $SITE first)"; exit 1; }
mkdir -p "$R"; R=$(cd "$R" && pwd)
used=$(grep -l "^PKD_IO_ROOT=$R\([[:space:]#]\|$\)" "$SCR"/sims/*/*/r*/run.conf 2>/dev/null | wc -l)
if [ "$used" -gt 0 ] && [ -e "$R/build/pkdgrav3" ] && [ "${FORCE:-0}" != 1 ]; then
  echo "install_sidm.sh: $used run(s) under $SCR name $R (PKD_IO_ROOT): build another directory, or FORCE=1"; exit 1
fi
exec > >(tee -a "$R/install_sidm.$(date +%Y%m%d_%H%M).log") 2>&1
[ -e "$R/env" ] || ln -s "$PROD/env" "$R/env"
stamp "== pkdgrav3 ($BRANCH${PKD_COMMIT:+ at $PKD_COMMIT}) in $R on $(hostname)"
[ -d "$R/pkdgrav3/.git" ] || git clone -q -b "$BRANCH" https://github.com/shadaba/pkdgrav3.git "$R/pkdgrav3"
git -C "$R/pkdgrav3" fetch -q origin
if [ -n "${PKD_COMMIT:-}" ]; then
  git -C "$R/pkdgrav3" merge-base --is-ancestor "$PKD_COMMIT" "origin/$BRANCH" \
    || { echo "install_sidm.sh: $PKD_COMMIT is not on origin/$BRANCH"; exit 1; }
  git -C "$R/pkdgrav3" checkout -q --detach "$PKD_COMMIT"
else
  git -C "$R/pkdgrav3" checkout -q "$BRANCH" && git -C "$R/pkdgrav3" merge -q --ff-only "origin/$BRANCH"
fi
git -C "$R/pkdgrav3" log -1 --format='pkdgrav3 %h %s'
ulimit -n 8192 2>/dev/null || true   # swarm: the env's cmake fails at random module files with 1024 open files
export CONDA_BASE=${CONDA_BASE:-/user1/$USER/miniforge3}
PKD_IO_ROOT=$R ARCH=$ARCH NJ=${NJ:-12} bash "$R/pkdgrav3/tools/pegasus/compile_pegasus.sh"
CXX=$(sed -n 's/^CMAKE_CXX_COMPILER:FILEPATH=//p' "$R/build/CMakeCache.txt")
cat > "$R/README.txt" <<EOT
SIDM pkdgrav3 install on $SITE, written by install_sidm.sh on $(hostname) $(date '+%F %T')
  pkdgrav3/  github.com/shadaba/pkdgrav3 branch $BRANCH at $(git -C "$R/pkdgrav3" log -1 --format='%h (%ci) %s' | cut -c1-120)
  env        -> $PROD/env (the production conda environment, linked; $("$CXX" --version | head -1))
  build/     pkdgrav3: CMake $(sed -n 's/^CMAKE_BUILD_TYPE:STRING=//p' "$R/build/CMakeCache.txt"), TARGET_ARCHITECTURE=$(sed -n 's/^TARGET_ARCHITECTURE:STRING=//p' "$R/build/CMakeCache.txt") (tools/pegasus/compile_pegasus.sh)
  build_snapcomp/  pkc_check, pkc_to_gadget, snapcomp_test
Used by setup_production.py --sidm while SITES['$SITE']['pkd_sidm'] names this directory (run.conf PKD_IO_ROOT=$R).
A run uses it for all its jobs: do not rebuild it while a run names it (install_sidm.sh refuses unless FORCE=1).
Check a new build with tests/sidm/swarm/verify_bitwise.pbs of the pkdgrav3 fork (Test 1 on 1, 2, 4 ranks, Test 5).
EOT
stamp "done: $R"
