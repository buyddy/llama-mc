# llama-mc

llama-mc runs GGUF models on Intel Macs using **AMD Metal and NVIDIA CUDA in the same llama.cpp server**. It is a fork of [llama.cpp v1.1.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.0), based on commit [171527522610996f5f0acf12334e185156ca8f44](https://github.com/ggml-org/llama.cpp/commit/171527522610996f5f0acf12334e185156ca8f44). Its AMD Metal backend incorporates [ToshLLM's engine patches](https://github.com/engeldlgado/toshllm/tree/main/patches/llama), including the wave64 implementation for GCN/Vega.

- **Split a model across AMD and NVIDIA GPUs.** One server process can distribute model layers across Metal GPUs and one CUDA GPU. You can also run on Metal or CUDA alone.
- **Mix GeForce RTX 30, 40, and 50 series cards.** Each NVIDIA card has its own CUDA device ID. Launch a server process per NVIDIA card. Each process selects the CUDA plugin for its card's architecture.
- **Use it directly in ToshLLM.** Set **External llama-server path** to the installed `llama-server-mc` launcher.
- **Use Turbo4 KV cache with Metal and CUDA.** The fork also includes automatic MoE expert placement and caching.

Hardware validation covered a GeForce RTX 3090 and a Radeon RX Vega 64, including a model split across both backends. Plugin selection for mixed RTX generations was simulated. Physical dual-NVIDIA setups and RTX 40- and 50-series inference remain unverified.

## Install

Download the `llama-X86-mac-metal-cuda-<version>.zip` and checksum from this repository's **Releases** tab. The ZIP includes one llama.cpp engine, the Metal backend, and the CUDA plugins for Ampere (`sm_86`), Ada (`sm_89`), and Blackwell (`sm_120a`).

For NVIDIA, install the separate **intel-mac-cuda** kernel extension, firmware server, and firmware first. Metal-only use works with the macOS AMD driver.

Extract the ZIP and run `sh install.sh` in the extracted directory. It installs to `~/.local/llama-mc` and links `~/.local/bin/llama-server-mc`. For a system-wide install, run `sudo sh install.sh` to install to `/usr/local/llama-mc` and link `/usr/local/bin/llama-server-mc`. See the [release guide](docs/llama-mc-release.md) for the command-line download and uninstall instructions.

## Run

List the visible devices before choosing a split. The NVIDIA device IDs follow the firmware server's enumeration order.

~~~sh
llama-server-mc --list-devices
llama-server-mc -m /path/to/model.gguf --device CUDA0,MTL0 --split-mode layer --tensor-split 3,1
~~~

The example assigns layers to the selected CUDA and Metal devices in a 3:1 ratio. Use `--device MTL0` for Metal only or select `CUDA0` or `CUDA1` for one NVIDIA GPU. Use a different `--port` for each server running concurrently.

In ToshLLM, point **External llama-server path** to `/Users/<your-user>/.local/bin/llama-server-mc` for a per-user install or `/usr/local/bin/llama-server-mc` for a system-wide install.

## Build from source

Use the [build instructions](BUILD_AGENT.md) to compile the package on an Intel Mac. See the [release guide](docs/llama-mc-release.md) for packaging and GitHub release assets.

## Credits and license

llama-mc builds on [llama.cpp](https://github.com/ggml-org/llama.cpp), [ToshLLM](https://github.com/engeldlgado/toshllm), [macuda](https://github.com/Davinchy/macuda), [tinygrad](https://github.com/tinygrad/tinygrad), and [TinyGPU](https://github.com/tinygrad/tinygpu_releases). The combined engine is distributed under GPL-3.0-or-later. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md) for attribution and component licenses.
