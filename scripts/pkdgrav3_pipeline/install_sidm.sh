#!/bin/bash
# Separate pkdgrav3 install for SIDM runs (branch sidm of github.com/shadaba/pkdgrav3) next to a production install
# made by install_production.sh: the deploy of the sidm branch. setup_production.py --sidm uses the directory that
# SITES[site]['pkd_sidm'] names (run.conf PKD_IO_ROOT).
#   bash install_sidm.sh swarm [DIR]    DIR default /user1/$USER/sahyadri_sidm/pkdgrav3_io (work area); production
#                                       /user1/$USER/sahyadri_pipeline/pkdgrav3_sidm2, next to pkdgrav3_io
#   bash install_sidm.sh pawna [DIR]    DIR default /user/$USER/sahyadri_prod/pkdgrav3_sidm2; built with
#                                       bench/phase0/compile_pawna.sh, DIR/venv linked to the production venv
#   bash install_sidm.sh pegasus [DIR]  DIR default ~/sahyadri_pipeline/pkdgrav3_sidm2; target skylake-avx512 as the
#                                       production build (runs on every node type)
#   PKD_COMMIT=<tag or sha>  that release tag (e.g. v3.5.1-sidm.2) or commit of the branch, checked out detached
#                      (default: the branch head, fast-forwarded)
#   FORCE=1            rebuild DIR although runs in the site's production scratch (SCR) name it: their restarts would
#                      get the new binary
# What it does: clone (or fetch) the branch into DIR/pkdgrav3; link DIR/env to the production conda environment
# (<production>/pkdgrav3_io/env: compilers, MPI, HDF5, FFTW, Python; linked, not copied or changed); build with the
# clone's tools/pegasus/compile_pegasus.sh, the recipe of the production pkdgrav3 (CMake Release,
# -DTARGET_ARCHITECTURE=$ARCH, the env's compilers and libraries: DIR/build/pkdgrav3, then the snapcomp tools in
# DIR/build_snapcomp), once more if that fails (cmake on swarm's Lustre /user1 fails at random under load, a retry
# passes; the failed try's logs go to DIR/build_failed); write DIR/README.txt (release = git describe, commit,
# compiler, flags) and DIR/install_sidm.<date>.log. A few minutes on the login node (NJ=12). Refuses the production
# install itself and a DIR whose clone is not the fork or has local changes; stops without README.txt when the binary
# does not carry the release (git describe, taken by CMake at configure time: the first line of every run's log and
# code_git in the .pkc headers name it). The production install is only read.
# A run uses the binary its run.conf names for all its jobs. Update: build a new directory (or this one when no run
# names it), check it with tests/sidm/swarm/verify_bitwise.pbs of the pkdgrav3 fork, then point SITES pkd_sidm at it;
# runs set up before keep theirs.
set -eu
SITE=${1:?usage: install_sidm.sh swarm|pawna|pegasus [DIR]}
case $SITE in
  swarm) R=${2:-/user1/$USER/sahyadri_sidm/pkdgrav3_io}; PROD=${PROD:-/user1/$USER/sahyadri_pipeline/pkdgrav3_io}
         ARCH=icelake-server; SCR=${SCR:-/user1/$USER/sahyadri_scratch} ;;
  pawna) R=${2:-/user/$USER/sahyadri_prod/pkdgrav3_sidm2}; PROD=${PROD:-/user/$USER/sahyadri_prod/pkdgrav3_io}
         ARCH=auto; SCR=${SCR:-/user/$USER/sahyadri_scratch} ;;
  pegasus) R=${2:-$HOME/sahyadri_pipeline/pkdgrav3_sidm2}; PROD=${PROD:-$HOME/sahyadri_pipeline/pkdgrav3_io}
         ARCH=skylake-avx512; SCR=${SCR:-/data/project/hpc2502016/shadab/sahyadri_scratch}
         CONDA_BASE=${CONDA_BASE:-$HOME/miniconda3} ;;
  *) echo "install_sidm.sh: no SIDM install recipe for $SITE yet"; exit 1 ;;
esac
BRANCH=${PKD_BRANCH:-sidm}
stamp() { echo "[$(date '+%F %T')] $*"; }
die() { echo "install_sidm.sh: $*"; exit 1; }
# pawna: system compilers + module openmpi-5.0.1 and the production venv (Python packages); swarm: conda environment
ENVD=env; [ "$SITE" = pawna ] && ENVD=venv
[ -d "$PROD/$ENVD" ] || die "no production environment $PROD/$ENVD (install_production.sh $SITE first)"
R=$(realpath -m "$R")
[ "$R" != "$(realpath -m "$PROD")" ] || die "$R is the production install (the CDM runs use it)"
if [ -d "$R/pkdgrav3/.git" ]; then
  git -C "$R/pkdgrav3" remote get-url origin 2>/dev/null | grep -q 'shadaba/pkdgrav3' \
    || die "$R/pkdgrav3 is not a clone of github.com/shadaba/pkdgrav3"
fi
used=$(grep -l "^PKD_IO_ROOT=$R\([[:space:]#]\|$\)" "$SCR"/sims/*/*/r*/run.conf 2>/dev/null | wc -l)
[ "$used" = 0 ] || [ ! -e "$R/build/pkdgrav3" ] || [ "${FORCE:-0}" = 1 ] \
  || die "$used run(s) under $SCR name $R (PKD_IO_ROOT): build another directory, or FORCE=1"
mkdir -p "$R"
exec > >(tee -a "$R/install_sidm.$(date +%Y%m%d_%H%M).log") 2>&1
[ -e "$R/$ENVD" ] || ln -s "$PROD/$ENVD" "$R/$ENVD"
stamp "== pkdgrav3 ($BRANCH${PKD_COMMIT:+ at $PKD_COMMIT}) in $R on $(hostname)"
[ -d "$R/pkdgrav3/.git" ] || git clone -q -b "$BRANCH" https://github.com/shadaba/pkdgrav3.git "$R/pkdgrav3"
git -C "$R/pkdgrav3" fetch -q --tags origin
[ -z "$(git -C "$R/pkdgrav3" status --porcelain --untracked-files=no)" ] \
  || die "$R/pkdgrav3 has local changes: the build would not be a commit of the fork"
if [ -n "${PKD_COMMIT:-}" ]; then
  git -C "$R/pkdgrav3" merge-base --is-ancestor "$PKD_COMMIT" "origin/$BRANCH" \
    || die "$PKD_COMMIT is not on origin/$BRANCH"
  git -C "$R/pkdgrav3" checkout -q --detach "$PKD_COMMIT"
else
  git -C "$R/pkdgrav3" checkout -q "$BRANCH" && git -C "$R/pkdgrav3" merge -q --ff-only "origin/$BRANCH"
fi
git -C "$R/pkdgrav3" log -1 --format='pkdgrav3 %h %s'
D=$(git -C "$R/pkdgrav3" describe --always --dirty --abbrev=12)   # as CMakeLists.txt takes it
stamp "release (git describe): $D"
export CONDA_BASE=${CONDA_BASE:-/user1/$USER/miniforge3}
[ "$SITE" = pawna ] && build() { PKD_IO_ROOT=$R bash -l "$R/pkdgrav3/bench/phase0/compile_pawna.sh"; }
[ "$SITE" = pawna ] || build() { PKD_IO_ROOT=$R ARCH=$ARCH NJ=${NJ:-12} bash "$R/pkdgrav3/tools/pegasus/compile_pegasus.sh"; }
build || { stamp "build failed (its logs: $R/build_failed): once more"; mkdir -p "$R/build_failed"
           cp "$R"/build*.log "$R/build_failed/"; build; }
grep -q -a -F "$D" "$R/build/pkdgrav3" || die "$R/build/pkdgrav3 does not carry $D (configured from another tree?)"
C=$R/build/CMakeCache.txt
cat > "$R/README.txt" <<EOT
SIDM pkdgrav3 install on $SITE, written by install_sidm.sh on $(hostname) $(date '+%F %T')
  release    $D (git describe: also on the first line of every run's log, and code_git in the .pkc headers)
  pkdgrav3/  github.com/shadaba/pkdgrav3 branch $BRANCH at $(git -C "$R/pkdgrav3" log -1 --format='%h (%ci) %s' | cut -c1-120)
  $ENVD        -> $PROD/$ENVD (the production environment, linked; $("$(sed -n 's/^CMAKE_CXX_COMPILER:FILEPATH=//p' "$C")" --version | head -1))
  build/     pkdgrav3: CMake $(sed -n 's/^CMAKE_BUILD_TYPE:STRING=//p' "$C"), TARGET_ARCHITECTURE=$(sed -n 's/^TARGET_ARCHITECTURE:STRING=//p' "$C") ($([ "$SITE" = pawna ] && echo bench/phase0/compile_pawna.sh || echo tools/pegasus/compile_pegasus.sh))
  build_snapcomp/  pkc_check, pkc_to_gadget, snapcomp_test
Used by setup_production.py --sidm while SITES['$SITE']['pkd_sidm'] names this directory (run.conf PKD_IO_ROOT=$R).
A run uses it for all its jobs: do not rebuild it while a run names it (install_sidm.sh refuses unless FORCE=1).
Check a new build with tests/sidm/swarm/verify_bitwise.pbs of the pkdgrav3 fork (Test 1 on 1, 2, 4 ranks, Test 5).
EOT
stamp "done: $R"
