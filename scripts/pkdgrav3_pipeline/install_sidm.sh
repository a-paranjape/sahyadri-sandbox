#!/bin/bash
# Separate pkdgrav3 install for SIDM runs (branch sidm of github.com/shadaba/pkdgrav3), next to a production install
# made by install_production.sh. setup_production.py --sidm uses it (SITES[site]['pkd_sidm']).
#   bash install_sidm.sh swarm          -> /user1/$USER/sahyadri_sidm/pkdgrav3_io/{pkdgrav3,env,build,build_snapcomp}
# The conda environment is the production one, linked (env -> <production>/pkdgrav3_io/env), not copied or changed: the
# sidm branch builds with the same toolchain. Rerun to update: fast-forward of the clone, then the same build. The
# production install is only read.
set -eu
SITE=${1:?site: swarm}
case $SITE in
  swarm) R=${R:-/user1/$USER/sahyadri_sidm/pkdgrav3_io}; PROD=${PROD:-/user1/$USER/sahyadri_pipeline/pkdgrav3_io}; ARCH=icelake-server ;;
  *) echo "install_sidm.sh: no SIDM install recipe for $SITE yet"; exit 1 ;;
esac
BRANCH=${PKD_BRANCH:-sidm}
stamp() { echo "[$(date '+%F %T')] $*"; }
[ -d "$PROD/env" ] || { echo "no production environment $PROD/env (install_production.sh $SITE first)"; exit 1; }
mkdir -p "$R"
[ -e "$R/env" ] || ln -s "$PROD/env" "$R/env"
stamp "== pkdgrav3 ($BRANCH) in $R"
[ -d "$R/pkdgrav3/.git" ] || git clone -q -b "$BRANCH" https://github.com/shadaba/pkdgrav3.git "$R/pkdgrav3"
git -C "$R/pkdgrav3" fetch -q origin && git -C "$R/pkdgrav3" merge -q --ff-only "origin/$BRANCH"
git -C "$R/pkdgrav3" log -1 --format='pkdgrav3 %h %s'
export CONDA_BASE=${CONDA_BASE:-/user1/$USER/miniforge3}
PKD_IO_ROOT=$R ARCH=$ARCH NJ=${NJ:-12} bash "$R/pkdgrav3/tools/pegasus/compile_pegasus.sh"
cat > "$R/README.txt" <<EOT
SIDM pkdgrav3 install on $SITE, written by install_sidm.sh $(date '+%F %T')
  pkdgrav3/  branch $BRANCH: $(git -C "$R/pkdgrav3" log -1 --format='%h %s')
  env        -> $PROD/env (the production conda environment, linked)
  build/, build_snapcomp/  ($ARCH)
Used by setup_production.py --sidm (run.conf PKD_IO_ROOT=$R).
EOT
stamp "done: $R"
