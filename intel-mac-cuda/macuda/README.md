# macuda compatibility layer for llama-mc

The CUDA runtime, cuBLAS shim, TNRM client, and libtinynv sources in this directory come from the Intel `x86_64-port` snapshot at `da751a3147a6d30b78fff34f32d21ae72d07998a` with later Intel integration changes. The snapshot derives from [Davinchy's macuda](https://github.com/Davinchy/macuda), which builds on tinygrad. See [LICENSE](LICENSE), [LICENSE.tinygrad](LICENSE.tinygrad), and [NOTICE](NOTICE).

The build uses the [vendored protocol header](../fw_proto.h) to communicate with the firmware server from the separate intel-mac-cuda project. The copy and GEMM cubins are inputs that the shim Makefile embeds in the CUDA plugins. Their corresponding CUDA sources are included here. The [root build guide](../../BUILD_AGENT.md) covers the complete build.

The vendored Ampere GEMM cubin is built from `cuda-shim/libtinycublas/gemm.cu` with CUDA 13.0.3 using `nvcc -O3 -arch=sm_86 -cubin gemm.cu -o gemm.sm_86.cubin`.
