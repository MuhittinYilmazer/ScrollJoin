#!/bin/sh
# Run in a private build directory with pinned Villa checked out.
set -eu
: "${VILLA:?Set VILLA to the pinned spiral-fitting directory}"
source_file="$VILLA/cpp/spiral_sampling.cpp"
test "$(git hash-object "$source_file")" = d4331c3b5864c20fd05df4a55a1c864004e964a0
mkdir -p vc_spiral
NB=$(python -c 'import pathlib,nanobind;print(pathlib.Path(nanobind.__file__).parent)')
inc=$(python -c "import sysconfig; print(sysconfig.get_path('include'))")
ext=$(python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
g++ -shared -O2 -fPIC -std=c++20 -fvisibility=hidden -fopenmp \
    -I"$inc" -I"$NB/include" -I"$NB/ext/robin_map/include" -I"$NB/src" \
    "$NB/src/nb_combined.cpp" "$source_file" -o "vc_spiral/spiral_sampling$ext"
