#!/bin/sh
set -eu

die() { printf '%s\n' "$*" >&2; exit 1; }

root=$(CDPATH= cd -- "$(dirname "$0")/../.." && pwd)
work=${BUILD:-"$HOME/Library/Developer/llama-X86-mac-metal-cuda"}
out="$root/release"
jobs=${JOBS:-4}
targets="sm_86 sm_89 sm_120a"
check_only=0
link_only=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --check) check_only=1 ;;
        --link-only) link_only=1 ;;
        --arch)
            [ "$#" -ge 2 ] || die "--arch requires sm_86, sm_89, or sm_120a"
            case "$2" in sm_86|sm_89|sm_120a) targets=$2 ;; *) die "Unsupported CUDA build target: $2" ;; esac
            shift ;;
        -h|--help)
            echo "Usage: sh intel-mac-cuda/tools/build-engine.sh [--check|--link-only] [--arch sm_86|sm_89|sm_120a]"
            echo "Build one engine in release/engine with the requested CUDA plugins."
            echo "--link-only reuses the compiled archives and native binaries in BUILD."
            exit 0 ;;
        *) die "Unknown option: $1" ;;
    esac
    shift
done

case "$jobs" in ''|*[!0-9]*|0) die "JOBS must be a positive integer." ;; esac
case "$work" in /*) ;; *) die "BUILD must be an absolute path." ;; esac
case "$work" in *[[:space:]]*) die "BUILD must be a path without whitespace." ;; esac
[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = x86_64 ] || die "Use an Intel Mac."
export PATH="/Applications/Docker.app/Contents/Resources/bin:/Applications/CMake.app/Contents/bin:$PATH"
for command in git rsync xcrun codesign install_name_tool otool; do
    command -v "$command" >/dev/null || die "Missing build tool: $command"
done
xcrun --sdk macosx --show-sdk-path >/dev/null || die "Install Apple Command Line Tools with xcode-select --install."
if [ "$link_only" -eq 0 ]; then
    for command in cmake make xxd ar; do
        command -v "$command" >/dev/null || die "Missing build tool: $command"
    done
    command -v docker >/dev/null || die "Install Docker Desktop for Intel Mac."
    docker info >/dev/null 2>&1 || die "Start Docker Desktop and wait for docker info to succeed."

    if [ -z "${LLVM_PREFIX:-}" ]; then
        for candidate in "$root/.toolchain/llvm" /usr/local/opt/llvm@20 /usr/local/opt/llvm; do
            if [ -x "$candidate/bin/clang" ]; then LLVM_PREFIX=$candidate; break; fi
        done
    fi
    [ -x "${LLVM_PREFIX:-}/bin/clang" ] && [ -x "$LLVM_PREFIX/bin/llvm-ar" ] &&
        [ -r "$LLVM_PREFIX/lib/libLLVMDemangle.a" ] ||
        die "Set LLVM_PREFIX to the Intel LLVM 20.1.7 directory containing clang, llvm-ar and libLLVMDemangle.a."
    "$LLVM_PREFIX/bin/clang" --version | grep -q 'clang version 20\.1\.7' ||
        die "LLVM_PREFIX must point at LLVM 20.1.7."
    "$LLVM_PREFIX/bin/clang" -dumpmachine | grep -q '^x86_64-apple-' ||
        die "LLVM_PREFIX must point at an Intel macOS LLVM build."
fi

for file in CMakeLists.txt ggml/src/ggml-cuda/turbo4.cu intel-mac-cuda/fw_proto.h \
    intel-mac-cuda/macuda/cuda-shim/Makefile intel-mac-cuda/tools/prepare-macuda.sh intel-mac-cuda/bin/llama-server-mc; do
    [ -f "$root/$file" ] || die "Missing from the fork: $file"
done
printf 'Build prerequisites passed. Targets: %s\n' "$targets"
[ "$check_only" -eq 0 ] || exit 0

dest="$out/engine"
[ ! -e "$dest" ] || die "Output exists at $dest. Move it aside before rebuilding."
mkdir -p "$work" "$out"
work=$(CDPATH= cd -- "$work" && pwd -P)
case "$work/" in "$(CDPATH= cd -- "$root" && pwd -P)/"*) die "Set BUILD to a directory outside the checkout." ;; esac
case "$work" in *[[:space:]]*) die "The resolved BUILD path contains whitespace." ;; esac
mkdir "$work/.building" 2>/dev/null || die "Build directory is locked: $work/.building"
stage=
cleanup() {
    if [ -n "$stage" ]; then rm -rf "$stage"; fi
    rmdir "$work/.building"
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM

shim="$work/macuda/cuda-shim"
source="$work/llama.cpp"
build="$source/build-dl"
bin="$build/bin"
revision=$(git -C "$root" rev-parse --short HEAD 2>/dev/null || echo unknown)
branch=$(git -C "$root" symbolic-ref --quiet --short HEAD 2>/dev/null || echo detached)

if [ "$link_only" -eq 0 ]; then
    export CONTAINER_RUNTIME=docker JOBS="$jobs"
    export TINYCC_BACKEND=docker TINYCC_HOST= TINYCC_REUSE_FATBIN=0 ONLY=
    BUILD="$work" LLVM_PREFIX="$LLVM_PREFIX" sh "$root/intel-mac-cuda/tools/prepare-macuda.sh"
    export LLVM_PREFIX="$work/llvm"
    mkdir -p "$source"
    rsync -a --delete --exclude '/.git' --exclude '/.toolchain' --exclude '/intel-mac-cuda' \
        --exclude '/release' --exclude '/build*' "$root/" "$source/"
    number=$(git -C "$root" rev-list --count HEAD 2>/dev/null || echo 0)
    cmake -S "$source" -B "$build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_IS_DEV=OFF -DBUILD_SHARED_LIBS=ON \
        -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
        -DGGML_CUDA=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=ON -DLLAMA_BUILD_UI=OFF \
        -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 \
        "-DLLAMA_BUILD_COMMIT=$revision" "-DLLAMA_BUILD_NUMBER=$number"
    cmake --build "$build" -j"$jobs" --target llama-server llama-cli llama-bench
else
    [ -x "$bin/llama-server" ] && [ -r "$build/CMakeCache.txt" ] ||
        die "No native build found in $build."
    grep -Fxq "LLAMA_BUILD_COMMIT:UNINITIALIZED=$revision" "$build/CMakeCache.txt" ||
        die "The native build does not match the current source commit."
fi

sdk=$(sh "$shim/build/sdk.sh")
export TINYCC_GGML_MAC="$source/ggml" TINYCC_SYSROOT="$sdk"
export DEFS_EXTRA="-DGGML_BACKEND_DL -DGGML_BACKEND_SHARED -DGGML_BACKEND_BUILD -DGGML_SHARED -DGGML_CUDA_MACUDA"
stage=$(mktemp -d "$out/.engine.XXXXXX")
for file in "$bin"/llama-server "$bin"/llama-cli "$bin"/llama-bench "$bin"/*.dylib "$bin"/*.so; do
    [ "${file##*/}" = libggml-cuda.so ] || cp -pP "$file" "$stage/"
done
install -m 755 "$root/intel-mac-cuda/bin/llama-server-mc" "$stage/"
(
    cd "$stage"
    for file in llama-server llama-cli llama-bench *.dylib *.so; do
        [ ! -L "$file" ] || continue
        install_name_tool -delete_rpath "$bin" "$file" 2>/dev/null || true
        case "$file" in *.dylib|*.so) rpath=@loader_path ;; *) rpath=@executable_path ;; esac
        if ! otool -l "$file" | grep -Fq "path $rpath "; then
            install_name_tool -add_rpath "$rpath" "$file"
        fi
        codesign -f -s - "$file"
        codesign --verify "$file"
    done
)

for arch in $targets; do
    export ARCH="$arch" TINYCC_FATBIN_DIR="$work/fatbins/$arch"
    shim_build="build/shim-$arch"
    archive="$shim/build/libggml-cuda.$arch.a"
    if [ "$link_only" -eq 0 ]; then
        (cd "$shim" && make -j"$jobs" BUILD="$shim_build" CUBIN_ARCH="${arch%a}")
        (cd "$shim" && sh build/build-ggml-cuda.sh)
    fi
    [ -s "$archive" ] || die "Missing CUDA archive: $archive"
    plugin="$stage/cuda-backends/$arch/libggml-cuda.so"
    mkdir -p "$(dirname "$plugin")"
    /usr/bin/clang++ -isysroot "$sdk" -mmacosx-version-min=14.0 -dynamiclib \
        -install_name "@rpath/cuda-backends/$arch/libggml-cuda.so" -o "$plugin" \
        -Wl,-exported_symbol,_ggml_backend_init -Wl,-exported_symbol,_ggml_backend_macuda_set_device \
        -Wl,-force_load,"$archive" \
        "$shim/$shim_build/libtinycudart.a" "$shim/$shim_build/libtinycublas.a" \
        "$shim/$shim_build/nv/libtinynv.a" "$work/native-demangle/libLLVMDemangle.a" \
        -L"$bin" -lggml-base -lc++
    codesign -f -s - "$plugin"
    codesign --verify "$plugin"
    printf 'CUDA plugin linked: %s\n' "$arch"
done
printf 'Source branch: %s\nSource commit: %s\nCUDA targets: %s\n' "$branch" "$revision" "$targets" > "$stage/BUILD-INFO.txt"
mv "$stage" "$dest"
stage=
printf 'Engine built: %s/llama-server-mc\n' "$dest"
