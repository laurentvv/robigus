<p align="center">
  <img src="assets/banner.svg" alt="Robigus: local LLM inference in Rust and Vulkan" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-stable-B7410E?logo=rust&logoColor=white" alt="Rust stable">
  <img src="https://img.shields.io/badge/Vulkan-1.4-A41E22?logo=vulkan&logoColor=white" alt="Vulkan 1.4">
  <img src="https://img.shields.io/badge/tuned%20for-Windows%2011%20%2B%20Radeon-5C6B7A" alt="Tuned for Windows 11 and Radeon">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-3B3B3B" alt="MIT license"></a>
</p>

**Robigus is a local LLM inference engine and API server written in Rust.** It runs GGUF models on the GPU through its
own Vulkan compute shaders, including Mixture-of-Experts models larger than the card's memory, and serves OpenAI- and
Anthropic-compatible APIs.

It is tuned for one kind of machine: a Windows desktop with a 16 GB Radeon, very long prompts, models bigger than the
card, and frequent model switches.

*Why the name? Robigus is the Roman god of wheat rust, and the Rust language is named after rust fungi.*

## Speed compared with llama.cpp

Same PC, same GGUF files, same requests, same settings file for both servers. Core i7-13700KF, 32 GB DDR5-6000,
Radeon RX 6950 XT 16 GB, Windows 11, Vulkan backend on both sides.

**Versions tested:** Robigus 0.14.0 against llama.cpp 1.2.0-dev, build 13525, commit `a902b6a89` (`llama-server`, Vulkan build for Windows).

### A 33 GiB model on a 16 GB card

Qwen4-35B-A3B (IQ4_XS) with a 131,072-token context:

| Prompt | Prefill: Robigus | Prefill: llama.cpp | Decode: Robigus | Decode: llama.cpp | First token: Robigus | First token: llama.cpp |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,091 tokens | 954 tok/s | 590 tok/s | 68 tok/s | 40 tok/s | 2 s | 4 s |
| 37,929 tokens | 837 tok/s | 596 tok/s | 66 tok/s | 38 tok/s | 45 s | 64 s |
| 116,948 tokens | 1,093 tok/s | 474 tok/s | 21 tok/s | 39 tok/s | 107 s | 247 s |

At 117,000 tokens this run wrote at only 21 tokens per second, slower than llama.cpp: video memory ran
short when the context grew, and Robigus dropped its expert cache. Two earlier runs at 102,000 to 117,000 tokens, on
builds from the day before, wrote at 52 and 57. The published code now shrinks the cache in steps instead;
that change has unit tests but has not been run on the GPU yet.

### Every tested model

A prompt of about 2,000 to 2,700 tokens, then a short answer. Speeds are in tokens per second, on the second request, when
both engines are warm. A ratio above 1 means Robigus is faster.

| Model | Prefill: Robigus | Prefill: llama.cpp | Ratio | Decode: Robigus | Decode: llama.cpp | Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B | 1,128 | 658 | 1.71x | 77 | 29 | 2.66x |
| Gemma 4 12B | 750 | 441 | 1.70x | 46 | 36 | 1.27x |
| Ministral 3 8B | 1,292 | 534 | 2.42x | 75 | 64 | 1.16x |
| SmolSwarm 9B | 1,352 | 1,010 | 1.34x | 74 | 71 | 1.05x |
| Granite 4.2 8B | 1,178 | 501 | 2.35x | 69 | 69 | 1.00x |
| Gemma 4 E4B | 1,802 | 1,989 | 0.91x | 84 | 78 | 1.08x |
| Qwen3-VL 8B | 1,227 | 456 | 2.69x | 44 | 39 | 1.13x |
| MolmoWeb2 27B | 433 | 251 | 1.73x | 31 | 11 | 2.76x |
| Luciole 8B | 1,407 | 1,087 | 1.29x | 84 | 82 | 1.02x |
| LFM3 1.7B | 6,410 | 3,593 | 1.78x | 195 | 159 | 1.23x |
| LFM3-VL 2B | 6,448 | 3,585 | 1.80x | 195 | 154 | 1.27x |
| Nemotron 3 Nano 4B | 2,941 | 1,850 | 1.59x | 161 | 126 | 1.27x |
| Olmo 3 7B | 1,461 | 591 | 2.47x | 72 | 75 | 0.96x |
| Phi-4 mini | 2,687 | 1,005 | 2.67x | 124 | 116 | 1.06x |
| Mistral Nemo 12B | 966 | 418 | 2.31x | 54 | 54 | 0.99x |

Once both engines are warm, on these 15 models, Robigus reads prompts 0.91x (Gemma 4 E4B) to 2.69x (Qwen3-VL 8B) as fast as llama.cpp, and writes 0.96x (Olmo 3 7B) to 2.76x (MolmoWeb2 27B) as fast.

Method, versions, settings and limits: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Tested models

These models were loaded one after the other by a single server on the PC above, and each one had to find a code hidden
in its prompt, twice. **All 15 passed.**

| Model | File | Size | Architecture | Context used | Image input |
| :--- | :--- | ---: | :--- | ---: | :---: |
| Qwen4-35B-A3B | IQ4_XS | 33.0 GiB | `qwen4exp` | 131,072 |  |
| Gemma 4 12B | Q4_K_M | 6.6 GiB | `gemma4` | 114,688 |  |
| Ministral 3 8B | Q4_K_M | 4.8 GiB | `mistral3` | 114,688 |  |
| SmolSwarm 9B | Q4_K_M | 5.3 GiB | `qwen35` | 114,688 |  |
| Granite 4.2 8B | Q4_K_M | 5.0 GiB | `granite` | 65,536 |  |
| Gemma 4 E4B | Q4_K_M | 4.6 GiB | `gemma4` | 114,688 |  |
| Qwen3-VL 8B | Q4_K_M | 4.7 GiB | `qwen3vl` | 114,688 | yes, small images |
| MolmoWeb2 27B | IQ4_XS | 14.1 GiB | `qwen35` | 16,384 | unreliable |
| Luciole 8B | Q4_K_M | 4.6 GiB | `nemotron_h` | 32,768 |  |
| LFM3 1.7B | Q8_0 | 1.7 GiB | `lfm3` | 32,768 |  |
| LFM3-VL 2B | Q8_0 | 1.7 GiB | `lfm3` | 32,768 | yes |
| Nemotron 3 Nano 4B | Q4_K_M | 2.6 GiB | `nemotron_h` | 8,192 |  |
| Olmo 3 7B | Q4_K_M | 4.2 GiB | `olmo2` | 8,192 |  |
| Phi-4 mini | Q4_K_M | 2.3 GiB | `phi3` | 8,192 |  |
| Mistral Nemo 12B | Q4_K_M | 7.0 GiB | `llama` | 8,192 |  |

Image input, in the latest try:

- **LFM3-VL 2B** read the text, named the shapes and colours, and found a row in a 1920 x 1080 table.
- **Qwen3-VL 8B** read the text and named the shapes, but ran out of video memory on the 1920 x 1080 table.
- **MolmoWeb2 27B** ran out of video memory on the first image request and answered the second. It had read the same
  text correctly the day before.

## Integrated architectures

Robigus has native code for the architectures below. Those without a "tested" mark have not been run on this PC with the
current version, so treat them as unverified.

| Architecture | Models | Tested here |
| :--- | :--- | :---: |
| `qwen4exp` | Qwen4-35B-A3B (MoE, image input, built-in MTP drafting) | yes |
| `qwen35` | Qwen3.5 and Qwen3.8 dense models, SmolSwarm, MolmoWeb2, Ornith, Ternary-Bonsai, System One decision models (Kev-0.8B / 4B / 9B, Lev, OpenJev text via `POST /v1/systemone`) | yes (incl. Kev-4B, Kev-9B) |
| `qwen35moe` | Qwen3.5-35B-A3B, Qwen3.5-122B-A10B | |
| `qwen3vl` | Qwen3-VL 2B / 4B / 8B (image input), Qwen3-ASR (speech to text) | yes (8B) |
| `qwen3moe` | Qwen3-30B-A3B | |
| `llama`, `qwen2`, `qwen3` | Llama, Mistral Nemo, MiniCPM5, Qwen2, Qwen3 dense | yes (Mistral Nemo) |
| `mistral3` | Ministral 3 (3B / 8B / 14B), Mistral Small 3.1 / 3.2, Devstral | yes (8B) |
| `gemma4` | Gemma 4 E2B, E4B, 12B, 26B-A4B (MoE), 31B; image input, audio on E2B / E4B / 12B | yes (E4B, 12B; text) |
| `gemma3` | Gemma 3 1B / 4B / 27B | |
| `gemma2` | Gemma 2 2B / 9B (27B is refused) | |
| `granite` | Granite 4.2 8B (dense) | yes |
| `nemotron_h` | Nemotron 3 Nano 4B, Luciole 8B (hybrid Mamba-2) | yes |
| `nemotron_h_moe` | Nemotron 3 Nano 30B-A3B, Cascade-3 30B-A3B, Nemotron 3.5 Bolt 74B-A9B | |
| `olmo2` | OLMo 2, Olmo 3 7B | yes (Olmo 3) |
| `phi3` | Phi-3, Phi-3.5 mini, Phi-4-mini | yes (Phi-4-mini) |
| `lfm2`, `lfm3` | LFM2.5-2.6B, LFM3-1.7B, LFM3-VL-2B (image input) | yes (LFM3) |
| `glm4`, `glm4moe` | GLM-4 9B / 32B, GLM-4.5-Air, 4.5, 4.6, 4.7 | |
| `gpt-oss` | gpt-oss-20B, gpt-oss-120B | |
| `deepseek2` | DeepSeek-V2 / V2-Lite / V3 / R1, GLM-4.7-Flash, Kimi-K2 | |
| `minicpm5_moe` | MiniCPM5-15B-A2.5B (one precision test currently fails on this PC) | |
| `muse-glimmer` | Muse Glimmer 1.5 30B (image input, DFlash drafting) | |
| `nemochonk` | NemoChonk-Nano-95B-A7B | |
| `bienenelfe1` | Bienenelfe-Mini 12B | |
| `nanbeige` | Nanbeige4.3-3B | |
| `xing4_0` | Xing4.0-29B-A4B | |
| `inkling2_loop` | Inkling-2-Mini 26.4B | |

An architecture that is not in this list is refused with a clear message. It can still be served through a managed
`llama-server` bridge.

## Features

- **Own GPU kernels.** 136 GLSL compute shaders driven through raw Vulkan; no CUDA, ROCm or llama.cpp needed. An x86-64
  CPU backend serves as fallback.
- **Models larger than the VRAM.** MoE experts are split between VRAM, host memory and CPU, from the memory that is
  really free, after what other programs use. If Qwen4 still runs out of VRAM while loading, the load is retried with a smaller
  expert cache.
- **Long contexts.** 131,072 tokens by default for Qwen4, with a KV cache that grows on demand; 8-bit and 4-bit KV
  cache; the prefix of a conversation is reused between turns.
- **Speculative decoding.** Built-in MTP heads, DFlash drafters and prompt lookup.
- **Quick model switches.** One model is resident at a time. Idle models are unloaded, and loaded again on the next
  request.
- **API server.** OpenAI chat, completions, embeddings and audio; Anthropic Messages; streaming, tool calling, JSON mode,
  image, audio and document input, Prometheus metrics.
- **Moving from llama-server.** Router preset files (`--models-preset`) work with `robigusd --presets`, and `/props`,
  `/tokenize` and `/apply-template` are available.
- **Web UI and terminal tools.** Chat, live GPU dashboard, Hugging Face downloads, `robigus chat`, `robigus top`.

## Quick start

You need Rust (stable), a Vulkan 1.4 driver, and the [Vulkan SDK](https://vulkan.lunarg.com/) for `glslangValidator` or
`glslc`. There are no prebuilt binaries.

```bash
git clone https://github.com/laurentvv/robigus.git
cd robigus
cargo build --release
```

The binaries are `target/release/robigus` (command line) and `target/release/robigusd` (server). For a binary meant only
for your own PC, set `RUSTFLAGS="-C target-cpu=native"` and build with `--profile dist`.

The examples below call `robigus` from your PATH.

```bash
# Download a model into ~/models (owner/repo[:QUANT], default Q4_K_M)
robigus pull unsloth/Qwen3-4B-GGUF

# Chat in the terminal
robigus chat Qwen3-4B

# Will a model fit? VRAM and RAM split, KV cache and context, without loading it
robigus assess Qwen3-30B-A3B --ctx 32768

# Start the server
robigusd --models-dir ~/models --port 8090
```

Then point any OpenAI-compatible client at `http://127.0.0.1:8090/v1`, or open the dashboard at
`http://127.0.0.1:8090/ui`.

`robigus connect` writes the settings of a coding agent, and keeps a backup of the file it changes:

```bash
robigus connect claude --model Qwen3-4B   # Claude Code
robigus connect opencode                  # OpenCode
robigus connect pi                        # Pi
```

`robigus launch` does the same and then runs the agent in this terminal, starting a private robigusd when none is
answering and stopping it again when the agent exits (arguments after `--` go to the agent):

```bash
robigus launch claude --model Qwen3-4B
robigus launch opencode -- --continue
```

## Status and limits

- Robigus is developed and tested on one PC. Other Vulkan 1.4 GPUs with `shaderFloat16`, `shaderInt8` and 8-bit storage
  may work, but they are not checked.
- With the card almost full, image requests on Qwen3-VL 8B (large images) and MolmoWeb2 27B can fail for lack of video
  memory. The published code now leaves more room for the desktop; this has not been run on the GPU yet.
- One model is loaded at a time.
- The HIP (ROCm) backend is for Linux and is not tested on this PC.
- Power and temperature readings come from the Linux amdgpu driver and are not available on Windows.

## Documentation

| Document | Contents |
| :--- | :--- |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Measurements against llama.cpp: method, settings, full results |
| [docs/SERVER.md](docs/SERVER.md) | API endpoints, clients, tool calling, JSON mode, security, monitoring |
| [docs/CONFIGURATION.md](docs/CONFIGURATION.md) | Command-line options, model presets, environment variables |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Crates, backends, KV cache, speculative decoding, batching |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Building, testing, GPU checks |
| [docs/PERFORMANCE.md](docs/PERFORMANCE.md) | What was tried to go faster, what helped and what did not |

## License

MIT, see [LICENSE](LICENSE).
