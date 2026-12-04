# llama-mc

llama-mc runs GGUF models on Intel Macs using **AMD Metal and NVIDIA CUDA in the same llama.cpp server**. It is a fork of [llama.cpp v1.1.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.0), based on commit [171527522610996f5f0acf12334e185156ca8f44](https://github.com/ggml-org/llama.cpp/commit/171527522610996f5f0acf12334e185156ca8f44). Its AMD Metal backend incorporates [ToshLLM's engine patches](https://github.com/engeldlgado/toshllm/tree/main/patches/llama), including the wave64 implementation for GCN/Vega.

llama-mc v1.1.1 uses the `codex/llama-mc` branch and backports upstream Qwen4 runtime support. [Qwen4 model support](https://github.com/ggml-org/llama.cpp/pull/33626)

- **Split a model across AMD and NVIDIA GPUs.** One server process can distribute model layers across Metal and CUDA devices. You can also run on Metal or CUDA alone.
- **Mix GeForce RTX 30, 40, and 50 series cards.** Each NVIDIA card has its own CUDA device ID and a CUDA plugin for its architecture. Use layer splitting to distribute a model across multiple NVIDIA cards.
- **Use it directly in ToshLLM.** Set **External llama-server path** to the installed `llama-server-mc` launcher.
- **Use Turbo4 KV cache with Metal and CUDA.** The fork also includes automatic MoE expert placement and caching.

Hardware validation covered a GeForce RTX 3090 and a Radeon RX Vega 64, including a model split across both backends. Plugin selection for mixed RTX generations was simulated. Physical dual-NVIDIA setups and RTX 40- and 50-series inference remain unverified.

## Qwen4-35B-A3B

The engine supports Qwen4-35B-A3B GGUFs for text generation, the optional vision projector, and a separate MTP sidecar. Use `--spec-type draft-mtp -md /path/to/mtp.gguf` to enable the sidecar. Select its device with `--spec-draft-device`. For an MTP draft on Vega (`MTL0`), add `--no-spec-draft-backend-sampling` to sample draft tokens on CPU.

The tested Heretic IQ4_NL model used 12 CPU threads, Q8_0 key and value caches, and a Q4_K_M MTP sidecar. For the benchmark below, the RTX 3090 ran the draft and the main model, and Vega held the first layer's routed-expert weights. The per-layer embedding table remained on CPU.

~~~sh
server="$HOME/.local/bin/llama-server-mc"
"$server" -m /path/to/Qwen4-35B-A3B-Heretic-IQ4_NL.gguf \
  --device CUDA0,MTL0 --split-mode layer --tensor-split 1,0 \
  -ngl 999 -ncmoe 0 --fit off -t 12 -tb 12 -np 1 -c 155648 \
  -ot 'per_layer_token_embd=CPU' \
  -ot '^blk[.]0[.]ffn_(gate|up|down)_exps[.]weight$=MTL0_Private' \
  -fa on -ctk q8_0 -ctv q8_0 --no-mmproj \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  -md /path/to/mtp-Qwen4-35B-A3B-Heretic-Q4_K_M.gguf \
  -devd CUDA0 -ngld 999 -td 12 -tbd 12 -ctkd q8_0 -ctvd q8_0
~~~

At 152,000 prompt tokens and 256 generated tokens, this text-only run reached **49.82 tok/s** with **72.64 s** of prefill. Moving the same expert weights to CPU gave **48.42 tok/s** with **97.14 s** of prefill. Expert placement on Vega changed greedy output on the benchmark prompt, including with MTP disabled.

For vision, pass the matching projector with `--mmproj /path/to/mmproj.gguf` in place of `--no-mmproj` to use CUDA or adding `--mmproj-device MTL0` to use AMD for vision.

## Install

Download the `llama-X86-mac-metal-cuda-v1.1.1.zip` and checksum from this repository's **Releases** tab. The ZIP includes one llama.cpp engine, the Metal backend, and the CUDA plugins for Ampere (`sm_86`), Ada (`sm_89`), and Blackwell (`sm_120a`).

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
