# Licenses and attribution

- **llama.cpp and ggml** provide the inference engine. Their MIT license and copyright notice are preserved in [licenses/LICENSE-llama.cpp](licenses/LICENSE-llama.cpp). The fork is based on upstream tag `v1.1.0` at `171527522610996f5f0acf12334e185156ca8f44`. [Upstream release](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.0)
- **ToshLLM** provides the AMD Metal engine patches adapted here, including the GCN/Vega wave64 implementation and TurboQuant KV cache. The patches are by Engelbert Delgado and contributors. These engine patches are GPL-3.0-or-later. The combined engine is distributed under those terms. See [LICENSE](LICENSE) and the [ToshLLM Authors and Licensing notice](https://github.com/engeldlgado/toshllm/blob/main/AUTHORS.md).
- **macuda and tinygrad** provide the CUDA compatibility shim and the lineage of its libtinynv client. Their MIT notices are preserved in the [vendored macuda directory](intel-mac-cuda/macuda/README.md) and included under `licenses/` in the release ZIP. [macuda](https://github.com/Davinchy/macuda) · [tinygrad](https://github.com/tinygrad/tinygrad)
- **TinyGPU** is part of the NVIDIA enablement this project builds on. The separate intel-mac-cuda project supplies the runtime kernel extension and firmware server. [TinyGPU releases](https://github.com/tinygrad/tinygpu_releases)
- **LLVM Demangle 20.1.7** is linked into the CUDA plugins. Its Apache-2.0 license with LLVM Exceptions is included in [licenses/LICENSE-llvm](licenses/LICENSE-llvm). [LLVM source and license](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.7/llvm/LICENSE.TXT)

The NVIDIA toolkit and driver headers are fetched by the build scripts under their respective terms. The separate driver installer fetches GPU firmware.
