# Build llama-mc on an Intel Mac

Install the Xcode Command Line Tools, CMake, Docker Desktop, and the x86_64 macOS distribution of LLVM 20.1.7. Start Docker Desktop before building. LLVM must include `clang`, `llvm-ar`, and `libLLVMDemangle.a`. Set `LLVM_PREFIX` to the absolute LLVM installation directory if the build script does not discover it.

From the repository root, run:

~~~sh
sh intel-mac-cuda/tools/build-engine.sh --check
sh intel-mac-cuda/tools/build-engine.sh
~~~

The script builds the Metal/CPU engine once, then builds and links one CUDA plugin per architecture using NVIDIA's pinned CUDA container. The first build downloads the container and the CUDA and NVIDIA driver headers. The driver and firmware are runtime dependencies for NVIDIA use and come from the separate intel-mac-cuda installation.

| GPU family | CUDA plugin target |
| --- | --- |
| RTX 30 series, Ampere | `sm_86` |
| RTX 40 series, Ada | `sm_89` |
| RTX 50 series, Blackwell | `sm_120a` |

Set `JOBS` to control parallelism. Set `BUILD` to choose an absolute workspace outside the checkout with no whitespace. The default is `$HOME/Library/Developer/llama-X86-mac-metal-cuda`. The assembled engine goes to `release/engine`. Move aside any previous engine at that path before building again. `--arch TARGET` produces a single-architecture build and `--link-only` assembles an engine from the matching cached build.

See the [release guide](docs/llama-mc-release.md) for packaging the full three-plugin build.
