# llama-mc (Run local LLMs on Intel Macs with both Metal and CUDA! Together!)

 Now you can finally use Mac instead of Linux to run your local LLM! Split one model across multiple NVIDIA CUDA and AMD Metal GPUs in the same llama.cpp server. **No speed penalty comparing to Linux!**

NVIDIA CUDA requires the intel-mac-cuda kernel extension and firmware service. [intel-mac-cuda driver repository](https://github.com/buyddy/intel-mac-cuda)

The fork is based on **llama.cpp v1.1.0**, upstream commit `171527522610996f5f0acf12334e185156ca8f44` (`sync : ggml`). The AMD Metal backend incorporates Engelbert Delgado and the ToshLLM contributors' Metal implementation, including wave64 kernels for GCN and Vega. [llama.cpp base commit](https://github.com/ggml-org/llama.cpp/commit/171527522610996f5f0acf12334e185156ca8f44) · [ToshLLM engine credits](https://github.com/engeldlgado/toshllm/blob/main/AUTHORS.md) llama-mc v1.1.1 backports upstream Qwen4 runtime support. [Qwen4 model support](https://github.com/ggml-org/llama.cpp/pull/33626)

llama-mc targets **Intel macOS 14 or later (x86_64)** (tested on MacOS 15). Apple Silicon is NOT supported.


## What it does

- **Enable NVIDIA CUDA on Intel macOS.** The launcher selects a CUDA plugin for each chosen RTX card and connects to the intel-mac-cuda firmware service.
- **Split one model across multiple GPUs.** Use NVIDIA CUDA cards, AMD Metal devices, or a mix of both. NVIDIA cards can be from different RTX generations. The launcher selects the CUDA backend for each card's architecture. (Mix use of NV cards should work but yet to be tested.)
- **Use Turbo4 KV cache on CUDA and Metal.** Select `turbo4` for the key cache, value cache, or both. The fork also includes automatic MoE expert placement and caching.
- **Run as ToshLLM's inference engine.** On an Intel Mac, point ToshLLM at the `llama-server-mc` launcher.

All tests are done using one RTX 3090 (in PCIE slot) and on a Radeon RX Vega 64 (as eGPU but also drive the display together with iGPU). Splits across two separate NVIDIA cards and inference on RTX 40- and 50-series cards still need hardware verification.

## Qwen4-35B-A3B

The engine supports Qwen4-35B-A3B GGUFs for text generation, the optional vision projector, and a separate MTP sidecar. Use `--spec-type draft-mtp -md /path/to/mtp.gguf` to enable the sidecar. Select its device with `--spec-draft-device`. For an MTP draft on Vega (`MTL0`), add `--no-spec-draft-backend-sampling` to sample draft tokens on CPU.

### 256K ToshLLM run

Qwen4 35B-A3B (`IQ4_NL`) reached **79.9 tok/s** with MTP and a **256K-token context**. Vega 64 held the routed expert weights for blocks **0–3** and ran the vision projector. The RTX 3090 ran the rest of the model and the `Q4_K_M` MTP draft. The per-layer token embedding table stayed on the CPU. The measured request processed 1,270 prompt tokens, generated 484 tokens, and accepted 55.5% of the draft tokens.

![ToshLLM shows Qwen4 35B-A3B running at 79.9 tokens per second with a 256K context](assets/qwen4-35b-a3b-256k-79-9-toks.png)

Use the following model and inference settings with your local GGUF paths:

~~~sh
server="$HOME/.local/bin/llama-server-mc"
"$server" -m /path/to/Qwen4-35B-A3B-Heretic-IQ4_NL.gguf \
  -c 262144 -np 1 -t 12 -ub 128 --spec-draft-n-ubatch 128 \
  --device CUDA0,MTL0 --split-mode layer --tensor-split 1,0 \
  -ngl 999 -ncmoe 0 --fit off -fa on --load-mode none --jinja \
  -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 \
  -ot 'per_layer_token_embd=CPU' \
  -ot '^blk[.][0-3][.]ffn_(gate|up|down)_exps[.]weight$=MTL0_Private' \
  --mmproj /path/to/Qwen4-35B-A3B-Heretic-IQ4_NL.mmproj.gguf --mmproj-device MTL0 \
  --spec-type draft-mtp --spec-draft-sampling probabilistic --spec-draft-n-max 3 \
  -md /path/to/mtp-Qwen4-35B-A3B-Heretic-Q4_K_M.gguf -devd CUDA0 -ngld 999
~~~

With the main model on the RTX 3090, moving the MTP sidecar from CPU to Vega 64 raised decode speed from **27.59 to 48.28 tok/s at 1K** and from **13.15 to 19.28 tok/s at 152K**.

![Qwen4 benchmark comparing MTP draft placement on CPU, Vega 64, and RTX 3090](assets/qwen4-mtp-sidecar-comparison.png)

## Qwen3.8 performance with MTP

Qwen3.8 27B (`Q4_K_M`) reached **63.5 tok/s** on the last generation shown in ToshLLM, with a **128K-token context** and MTP speculative decoding enabled. The main model ran on the RTX 3090 using CUDA, and the vision encoder ran on the Radeon RX Vega 64 using Metal.

![ToshLLM shows Qwen3.8 27B running at 63.5 tokens per second with a 128K context](assets/qwen3.8-27b-128k-63-5-toks.png)

## Inkling performance

Inkling 2 Mini 26B (`Q4_K_M`) reached **100.5 tok/s** in ToshLLM with a **256K-token context**. The measured request processed 5,690 prompt tokens and generated 805 tokens. A single RTX 3090 ran the main model with CUDA graphs enabled, and a Radeon RX Vega 64 ran the vision projector using Metal.

![ToshLLM shows Inkling 2 Mini 26B running at 100.5 tokens per second with a 256K context](assets/inkling-2-mini-26b-256k-100-5-toks.png)

The following shell command reproduces the model and inference settings. Substitute your local GGUF paths.

~~~sh
unset GGML_CUDA_DISABLE_GRAPHS
"$HOME/.local/bin/llama-server-mc" \
  -m "/path/to/Inkling-2-Mini-26B-Q4_K_M.gguf" \
  --device CUDA0 -ngl 99 -c 262144 -t 10 -ub 128 -fa on \
  -ctk q8_0 -ctv turbo4 --fit off --load-mode none \
  --parallel 2 --kv-unified --cache-ram 2048 -n 8192 \
  --jinja --no-reasoning-preserve \
  --mmproj "/path/to/Inkling-2-Mini-26B.mmproj.gguf" \
  --mmproj-device MTL0 --image-min-tokens 1024 \
  --spec-type draft-dspark --spec-draft-n-max 3 \
  --spec-draft-model "/path/to/dspark-Inkling-2-Mini-Q8_0.gguf"
~~~

In a separate **200K-context** benchmark with the same GPU placement and KV cache types, short text requests decoded at a median of **60.3 tok/s for prose** and **60.8 tok/s for code** without speculative decoding.

## Gemma 4 performance with MTP

Gemma 4 26B-A4B (`Q5_K_M`) reached **145.3 tok/s** in ToshLLM with a **256K-token context**. A single RTX 3090 ran the main model and the separate `Q8_0` MTP draft model. A Radeon RX Vega 64 ran the vision projector.

The run used `q8_0` keys, `turbo4` values, a microbatch size of 128 (`-ub 128`), and up to three draft tokens (`--spec-type draft-mtp --spec-draft-n-max 3`). The measured request generated 1,772 tokens and accepted 73.6% of the drafted tokens.

![ToshLLM shows Gemma 4 26B-A4B running at 145.3 tokens per second with a 256K context](assets/gemma4-26b-a4b-256k-145-3-toks.png)

## Install

1. For NVIDIA CUDA, install the kernel extension and firmware service from the [intel-mac-cuda driver release](https://github.com/buyddy/intel-mac-cuda/releases/latest). AMD Metal uses the macOS AMD driver.
2. Download the engine ZIP and its checksum. The v1.1.1 package is `llama-X86-mac-metal-cuda-v1.1.1.zip`.
3. Extract the ZIP and run `sh install.sh` inside the extracted folder. The installer places the engine in `~/.local/llama-mc` and links `~/.local/bin/llama-server-mc`. Use `sudo sh install.sh` for a system-wide installation with the launcher at `/usr/local/bin/llama-server-mc`. [Install and uninstall guide](docs/llama-mc-release.md)

The ZIP bundles one Metal backend and separate CUDA plugins for RTX 30 (Ampere, `sm_86`), RTX 40 (Ada, `sm_89`), and RTX 50 (Blackwell, `sm_120a`). The launcher selects a plugin for each requested NVIDIA device.

## Run a split model

After a per-user installation, list the available CUDA and Metal devices:

~~~sh
server="$HOME/.local/bin/llama-server-mc"
"$server" --list-devices
~~~

![Available devices on macOS: Radeon RX Vega 64 on Metal and RTX 3090 on CUDA](assets/llama-available-devices-macos.png)

With an engine built from this revision, this command splits the model across two NVIDIA CUDA devices and one AMD Metal device, with Turbo4 for the value cache.

~~~sh
"$server" -m /path/to/model.gguf \
  --device CUDA0,CUDA1,MTL0 --split-mode layer --tensor-split 1,1,1 \
  -ngl all -ctk q8_0 -ctv turbo4
~~~

For two NVIDIA cards, use `--device CUDA0,CUDA1`. For one NVIDIA and one AMD card, use `--device CUDA0,MTL0`. For two AMD Metal devices, use `--device MTL0,MTL1`. When setting `--tensor-split`, give one weight per device in the same order. Omit it to have llama.cpp size the split by available VRAM. Transfers between CUDA cards use host memory.

Running multiple server instances works the same way as with llama.cpp on Linux.

## Use llama-mc in ToshLLM

In ToshLLM on an Intel Mac, set **External llama-server path** to the full path of `llama-server-mc`:

- Per-user install: `/Users/<your-user>/.local/bin/llama-server-mc`
- System-wide install: `/usr/local/bin/llama-server-mc`

Keep the installed engine folder together so the launcher can find the matching libraries.

## Build and package

See the [Intel Mac build instructions](BUILD_AGENT.md) and [release packaging guide](docs/llama-mc-release.md). The fork uses the release tag format `llama-mc-v1.1.1`. The upstream `v1.1.0` tag identifies the base.

## Credits and license

llama-mc builds on llama.cpp and ggml, ToshLLM's AMD Metal engine work, Davinchy's macuda, and the tinygrad and TinyGPU projects. The combined engine is distributed under GPL-3.0-or-later. The original ggml, macuda, and tinygrad components retain their MIT notices. [License](LICENSE) · [Component licenses and attribution](NOTICE.md)

Developed with AI-assisted coding and debugging using OpenAI Codex, Anthropic Claude, and Google Antigravity.
