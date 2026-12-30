#!/bin/bash
# Build h5_to_pkc against the snapcomp library source of a pkdgrav3 checkout and an existing zstd build.
# usage: build.sh [output binary]     (pawna defaults; needs g++ with C++17, HDF5 >= 1.12.3 and zlib)
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$HERE/h5_to_pkc}
IO=${PKDGRAV3_IO:-/user/shadab/sahyadri_prod/pkdgrav3_io}
SC=${SNAPCOMP_SRC:-$IO/src_build_sc2/io/snapcomp}
ZSRC=${ZSTD_INC:-$IO/build_snapcomp/_deps/snapcomp_zstd_src-src/lib}
ZLIB=${ZSTD_LIB:-$IO/build_snapcomp/_deps/snapcomp_zstd_src-build/lib/libzstd.a}
H5I=${HDF5_INC:-/user/shadab/anaconda3/envs/sahyadri_pp/include}
H5L=${HDF5_LIB:-/user/shadab/anaconda3/envs/sahyadri_pp/lib}
/usr/bin/g++ -std=c++17 -O3 -march=native -Wall -Wextra -I"$SC" -I"$ZSRC" -idirafter "$H5I" "$HERE/h5_to_pkc.cxx" "$SC/snapcomp.cxx" "$ZLIB" \
    -L"$H5L" -Wl,-rpath,"$H5L" -lhdf5 -lz -lpthread -o "$OUT"
echo "built $OUT"
