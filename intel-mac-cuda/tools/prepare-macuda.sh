#!/bin/sh
# Prepare the CUDA headers and x86_64 LLVM demangler for build-engine.sh.
set -eu
repo=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
: "${BUILD:?Set BUILD to the absolute build workspace}"
: "${LLVM_PREFIX:?Set LLVM_PREFIX to LLVM 20.1.7}"
if [ ! -x "$LLVM_PREFIX/bin/clang" ] || [ ! -r "$LLVM_PREFIX/lib/libLLVMDemangle.a" ]; then
  echo "Set LLVM_PREFIX to the Intel LLVM 20 toolchain (including libLLVMDemangle.a)." >&2
  exit 1
fi

mkdir -p "$BUILD"
rsync -a --exclude .git "$repo/macuda/" "$BUILD/macuda/"
cp "$repo/fw_proto.h" "$BUILD/macuda/cuda-shim/libtinynv/src/fw_proto.h"
if [ "$LLVM_PREFIX" != "$BUILD/llvm" ]; then
  ln -sfn "$LLVM_PREFIX" "$BUILD/llvm"
fi

# The official LLVM release ships libLLVMDemangle.a as LLVM 20 ThinLTO bitcode, which Apple's ld (older libLTO) can't
# read ("Invalid summary version 12"). Compile it to a native x86_64 archive once.
D="$BUILD/native-demangle"
if [ ! -f "$D/libLLVMDemangle.a" ]; then
  rm -rf "$D" && mkdir -p "$D/o" && ( cd "$D/o" && ar x "$BUILD/llvm/lib/libLLVMDemangle.a" &&
    for f in *.o; do "$BUILD/llvm/bin/clang" -c -O2 -x ir "$f" -o "n_$f" 2>/dev/null; done && ar rcs ../libLLVMDemangle.a n_*.o )
fi

sh "$BUILD/macuda/cuda-shim/libtinynv/tools/fetch_nv_headers.sh"
sh "$BUILD/macuda/cuda-shim/build/fetch-cuda-headers.sh"
