#!/bin/sh
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CXX=${CXX:-c++}
OUT=${1:-"$HERE/libvilla_inpaint.so"}

TEMP=$(mktemp -d)
trap 'rm -f "$TEMP/screened.cpp"; rmdir "$TEMP"' EXIT
python3 "$HERE/instrument.py" "$TEMP/screened.cpp"

if [ -d "$HERE/prefix/usr/include/opencv4" ]; then
    PREFIX="$HERE/prefix"
    LIBDIR="$PREFIX/usr/lib/x86_64-linux-gnu"
    "$CXX" -std=c++17 -O2 -fPIC -shared \
        -I"$PREFIX/usr/include" \
        -I"$PREFIX/usr/include/opencv4" \
        -I"$PREFIX/usr/include/eigen3" \
        -I"$HERE/upstream" \
        "$HERE/upstream/InpaintSurface.cpp" "$HERE/native.cpp" -I"$HERE" "$TEMP/screened.cpp" \
        -L"$LIBDIR" -Wl,--disable-new-dtags,-rpath,"$LIBDIR" \
        -Wl,-rpath-link,"$LIBDIR" \
        -lceres -l:libopencv_core.so.410 -l:libopencv_imgproc.so.410 \
        -o "$OUT"
else
    if pkg-config --exists opencv4 eigen3; then
        "$CXX" -std=c++17 -O2 -fPIC -shared \
            $(pkg-config --cflags opencv4 eigen3) \
            -I"$HERE/upstream" \
            "$HERE/upstream/InpaintSurface.cpp" "$HERE/native.cpp" -I"$HERE" "$TEMP/screened.cpp" \
            -lopencv_imgproc -lopencv_core -lceres -o "$OUT"
    else
        "$CXX" -std=c++17 -O2 -fPIC -shared \
            -I/usr/include/opencv4 -I/usr/include/eigen3 \
            -I"$HERE/upstream" \
            "$HERE/upstream/InpaintSurface.cpp" "$HERE/native.cpp" -I"$HERE" "$TEMP/screened.cpp" \
            -lopencv_imgproc -lopencv_core -lceres -o "$OUT"
    fi
fi
