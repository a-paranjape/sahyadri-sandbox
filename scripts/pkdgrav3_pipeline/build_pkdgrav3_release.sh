#!/bin/bash
# Build a released (tagged) pkdgrav3 beside the existing build of an install, for the rollout of a new version:
#   build_pkdgrav3_release.sh <pkdgrav3_io dir> <env script> <git tag, branch or commit> <new build name> [old build name]
# e.g. on swarm:
#   build_pkdgrav3_release.sh /user1/$USER/sahyadri_pipeline/pkdgrav3_io .../swarm/env_swarm.sh v3.5.1-snapcomp.2 build_sc2
# Run it with plain bash: a login shell drops the arguments on some sites; /etc/profile is read here if the environment
# script needs the module command. Check the MPI library printed at the end: it must be the one of the old build.
# Source: a new clone in <pkdgrav3_io>/src_<new build name>. The CMake settings (compiler, target architecture, CUDA, conda
# prefix, Python) are read from the CMakeCache.txt of the old build (default "build"), the third-party sources from its _deps.
# Neither the old build nor the install's pkdgrav3/ checkout is changed: running jobs are not affected. A run uses the
# new binary with SIM_BUILD=<new build name> in its run.conf (from its next start); removing the line goes back.
set -eu
R=${1:?pkdgrav3_io directory}; ENVSH=${2:?environment script}; REF=${3:?tag or commit}; NEW=${4:?new build directory name}; OLD=${5:-build}
C=$R/$OLD/CMakeCache.txt
[ -f "$C" ] || { echo "no $C"; exit 1; }
[ ! -e "$R/$NEW/pkdgrav3" ] || { echo "$R/$NEW/pkdgrav3 exists: nothing done"; exit 1; }
export PKD_IO_ROOT=$R
if grep -q '^ *module ' "$ENVSH" && ! type module > /dev/null 2>&1; then
  a=("$@"); set +eu; source /etc/profile; set -eu; set -- "${a[@]}"
fi
set +eu; source "$ENVSH"; set -eu
command -v mpirun > /dev/null || { echo "no mpirun after $ENVSH"; exit 1; }
SRC=$R/src_$NEW
if [ ! -d "$SRC/.git" ]; then
  git clone -q https://github.com/shadaba/pkdgrav3.git "$SRC"
  (cd "$SRC" && git checkout -q "$REF" && git submodule update -q --init)
fi
(cd "$SRC" && git log -1 --format='source %h %s')
get() { sed -n "s/^$1:[A-Z]*=//p" "$C" | head -1; }
opt=()
for k in CMAKE_C_COMPILER CMAKE_CXX_COMPILER MPI_C_COMPILER MPI_CXX_COMPILER CMAKE_PREFIX_PATH TARGET_ARCHITECTURE Python3_EXECUTABLE \
         CMAKE_CUDA_COMPILER CMAKE_CUDA_HOST_COMPILER CMAKE_CUDA_ARCHITECTURES CUDAToolkit_ROOT CMAKE_CUDA_FLAGS CMAKE_CXX_FLAGS CMAKE_C_FLAGS; do
  v=$(get $k); case "$v" in ''|*NOTFOUND) ;; *) opt+=("-D$k=$v") ;; esac
done
for d in cpptrace libdwarf zstd; do
  [ -d "$R/$OLD/_deps/$d-src" ] && opt+=("-DFETCHCONTENT_SOURCE_DIR_$(echo $d | tr a-z A-Z)=$R/$OLD/_deps/$d-src")
done
CM=$(get CMAKE_COMMAND); [ -x "$CM" ] || CM=cmake
echo "cmake ${opt[*]}"
"$CM" -S "$SRC" -B "$R/$NEW" -DCMAKE_BUILD_TYPE=Release "${opt[@]}" > "$R/$NEW.cmake.log" 2>&1 || { tail -n 20 "$R/$NEW.cmake.log"; exit 1; }
nice "$CM" --build "$R/$NEW" -j "${JOBS:-8}" > "$R/$NEW.log" 2>&1 || { tail -n 20 "$R/$NEW.log"; exit 1; }
for k in TARGET_ARCHITECTURE CMAKE_CXX_COMPILER MPI_CXX_COMPILER CMAKE_CUDA_COMPILER; do
  echo "$k old=$(get $k) new=$(sed -n "s/^$k:[A-Z]*=//p" "$R/$NEW/CMakeCache.txt" | head -1)"
done
mpi() { ldd "$R/$1/pkdgrav3" | awk '/libmpi\.so/ {print $3}'; }
echo "libmpi old=$(mpi "$OLD") new=$(mpi "$NEW")"
[ "$(mpi "$OLD")" = "$(mpi "$NEW")" ] || { echo "different MPI library: build not usable"; exit 1; }
ls -la "$R/$NEW/pkdgrav3"; echo BUILD_DONE
