#!/bin/bash
# set_sim_build.sh <pkdgrav3_io> <run.conf>...: switch runs to the released pkdgrav3 from their next simulation start (backup kept)
R=$1; shift
for c in "$@"; do
  [ -f "$c" ] || { echo "no $c"; continue; }
  grep -q '^SIM_BUILD=' "$c" && { echo "already set: $c"; continue; }
  b=build_sc2; grep -q '^SIM_GPU=1' "$c" && b=build_gpu_sc2
  [ -x "$R/$b/pkdgrav3" ] || { echo "no $R/$b"; continue; }
  grep -q "^PKD_IO_ROOT=$R" "$c" || { echo "other PKD_IO_ROOT: $c"; continue; }
  cp -p "$c" "$c.bak_simbuild_$(date +%Y%m%d)"
  printf '\n# pkdgrav3 v3.5.1-snapcomp.2 from the next start on (26 Dec 2026; delete the line to go back to build/)\nSIM_BUILD=%s\n' $b >> "$c"
  ( set -a; . "$c" > /dev/null 2>&1; echo "$c -> $SIM_BUILD" )
done
