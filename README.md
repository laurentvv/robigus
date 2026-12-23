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

It is built to get the most out of a single Windows desktop with a 16 GB Radeon: very long prompts, models bigger than the
card, and frequent model switches.

*Why the name? Robigus is the Roman god of wheat rust, and the Rust language is named after rust fungi.*

## What sets it apart

- **Long prompts on Windows.** The n-gram embedding rows of a whole Qwen4 prompt block are read ahead in one request
  and decoded in parallel, instead of token by token.
- **Memory budgets that match Windows.** The expert budget follows the driver's locked-memory limit and the RAM that is
  really free. Free VRAM also takes other programs into account, which the per-process budget Windows reports does not
  (new, covered by a unit test only so far).
- **131,072 tokens by default for Qwen4**, with a KV cache that grows on demand.
- **llama.cpp router presets.** A file written for `llama-server --models-preset` can be passed to `robigusd --presets`.
- **llama-server endpoints:** `/props`, `/tokenize` and `/apply-template`.
- **Vulkan 1.4** as the baseline, for the API and the shaders.

## Measured on the target PC

Core i7-13700KF, 32 GB DDR5-6000, Radeon RX 6950 XT 16 GB, Windows 11. Model: Qwen4-35B-A3B, IQ4_XS, about 35 GB on disk,
so more than twice the VRAM.

| Engine | Prompt | Prefill (tok/s) | Decode (tok/s) |
| :--- | ---: | ---: | ---: |
| **Robigus** | 80.7K tokens | **1465** | **55.8** |
| llama.cpp (Vulkan), best decode of the settings tried | 47.8K tokens | 495 | 36 |
| llama.cpp (Vulkan), same decode, shorter prompt | 22.6K tokens | 584 | 36 |

Read this as an order of magnitude, not a benchmark: each line is a single run, and the prompts differ in length
(Robigus had the longer one).

Older results on other hardware (RX 6700 XT 12 GB, Linux) are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [docs/COMPARISON.md](docs/COMPARISON.md).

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

### First steps

The examples call `robigus` from your PATH; use `./target/release/robigus` otherwise.

```bash
# Get a model from Hugging Face into ~/models (owner/repo[:QUANT], default Q4_K_M;
# a split GGUF, -00001-of-0000N, comes with all its parts)
robigus pull unsloth/Qwen3-4B-GGUF

# Chat in the terminal (starts a private robigusd if none is running;
# /help lists commands, Ctrl+C stops a reply, a line ending in \ continues)
robigus chat Qwen3-4B

# What does Robigus see?
robigus hw
robigus inspect --models-dir ~/models

# Will it fit? VRAM/RAM split, KV cache and the context a load gets, without loading it
# (--ctx N, --backend vk|hip|cpu, --vram GiB to plan for another card, --json)
robigus assess Qwen3-30B-A3B --ctx 32768

# Generate from the command line (raw prompt, no chat template applied)
robigus run --model ~/models/Qwen3.5-4B-Q4_K_M.gguf \
  --prompt "The three laws of thermodynamics are" --max-tokens 96

# Start the server
robigusd --models-dir ~/models --port 8090
```

Then point any OpenAI-compatible client at `http://127.0.0.1:8090/v1` or open the dashboard at
`http://127.0.0.1:8090/ui`. `robigus connect` writes the settings for coding agents:

```bash
robigus connect claude --model Qwen3.5-4B   # Claude Code, in ./.claude/settings.local.json (--global: ~/.claude)
robigus connect opencode                    # OpenCode: adds an "robigus" provider with your models
robigus connect pi                          # Pi: same, in ~/.pi/agent/models.json
robigus connect claude --remove             # undo
```

It reads the models and context size from the running server (or your models folder), keeps
everything else in the file, and saves a `.robigus-backup` copy before the first change. Use
`--dry-run` to see the result first. Codex is not supported (it needs the Responses API).

## Features

- **Own GPU kernels.** More than 100 GLSL compute shaders driven through raw Vulkan (`ash`); no CUDA, ROCm or llama.cpp
  needed. An x86-64 CPU backend serves as fallback.
- **Models larger than the VRAM.** Experts are split automatically between VRAM, host memory and CPU.
- **Speculative decoding.** Built-in MTP heads, DFlash drafters and prompt lookup, with unchanged greedy output.
- **Long contexts.** 8-bit and 4-bit KV cache, prefix reuse between chat turns, context shifting.
- **API server.** OpenAI chat, completions, embeddings and audio; Anthropic Messages; streaming, tool calling, JSON mode,
  image, audio and document input, continuous batching, Prometheus metrics.
- **Web UI and terminal tools.** Chat, live GPU dashboard, Hugging Face downloads, `robigus chat`, `robigus top`.
- **Idle unloading.** Idle models are unloaded, and loaded again on the next request.

## Supported models

<details>
<summary>All architectures, with example models. Speeds quoted here come from earlier versions, mostly on an RX 6700 XT 12 GB.</summary>

| Architecture | Example models | Notes |
| :--- | :--- | :--- |
| `gemma4` | Gemma 4 E2B, E4B, 12B, 26B-A4B (MoE), 31B | local/global layers with 256/512-wide heads, shared KV layers, per-layer embeddings, logit soft-cap; image input with the model's `mmproj` (Vulkan and HIP), audio input on E2B / E4B / 12B; Vulkan, HIP and CPU |
| `gemma3` | Gemma 3 1B / 4B / 27B (12B untested) | sliding-window + global layers, GeGLU, post-norms; image input on 4B+ with the model's `mmproj` (Vulkan and HIP) |
| `qwen4exp` | Qwen4-35B-A3B (256 experts, 8 + 1 shared) | gated DeltaNet + gated attention, 4-stream hyper-connections, n-gram PLE embeddings; Vulkan (about 79-84 tok/s decode on UD-IQ4_XS, about 58 after an 11k-token prompt, up to 109 on predictable text (VRAM expert caches, GPU PLE, adaptive 1-2 draft MTP speculative decoding) and about 800-1050 tok/s prefill on a 12 GB card (0.5K-16K-token prompts), experts split between VRAM and host memory, prefix reuse between chat turns) and a CPU reference executor; sparse-attention indexer (exact for any context), `reasoning_effort` levels, image input (put the model's `mmproj-*.gguf` next to it), prefix reuse, native MTP head (`mtp-*.gguf` next to the model, on by default), concurrent requests decoded as one batch instead of queueing (4 chats at once: about 1.4x the throughput of running them one after another) |
| `nemochonk` | Mistral 5 / NemoChonk-Nano-95B-A7B-Preview (512 experts, 10 + 1 shared) | Gated Delta Product (`r=3`) + no-RoPE MQA, 3-stream hyper-connections, Latent MoE (`768`-dim) with soft-capped `ReLU²`; automatic 3-tier VRAM + GTT + parallel CPU-mmap expert placement (runs 95B `IQ2_S` at ~39 tok/s decode / ~134 tok/s prefill in `robigus bench` on 12 GB RX 6700 XT + 32 GB RAM; slower until the page cache warms up); Vulkan and CPU reference |
| `nemotron_h_moe` | NVIDIA Nemotron 3 Nano 30B-A3B (128 experts, 6 + 1 shared), Nemotron-Labs-Cascade-3-30B-A3B (same 52-layer hybrid MoE), Nemotron 3.5 Bolt 74B-A9B (latent MoE, up to 496 experts per layer, 9 + 1 shared) | hybrid Mamba2 + no-RoPE GQA + `ReLU²` MoE, one op per block, optional latent experts and NVFP4 projections with per-tensor scales; experts placed in VRAM, then host memory (GTT) with Bonus-Clock LRFU slots in VRAM, then the CPU; lossless Mamba-2 state rollback + multi-token verify unlocks prompt-lookup speculative decoding (`Cascade-3` refactor `74.2 → 85.1 tok/s`, peak `107.4 tok/s`). On 12 GB RX 6700 XT + 32 GB RAM, `robigus bench` 512 tokens: Nano Q4_K_M 664 tok/s prefill / 62-66 tok/s decode (~51 on generated text; llama.cpp `-ncmoe 13`: 288 / 25), Cascade-3 IQ4_XS 860 / 102 (~78-80 on generated text), Bolt 74B 24GB GGUF 423 / 37 (llama.cpp `-ncmoe 28`: 90 / 14); own chat template with `<think>` reasoning and XML tool calls; Vulkan and CPU reference. Dense `nemotron_h` uses the same executors but is untested |
| `qwen3moe` | Qwen3-30B-A3B (128 experts, 8 used) | softmax router + routed experts; experts spill to host memory on small GPUs; Vulkan, HIP and CPU |
| `phi3` | Phi-3 / Phi-3.5 mini | fused QKV and gate/up, LongRoPE |
| `granite` | Granite 4.2 8B (dense) | attention multiplier folded into the RoPE magnitude; other scaling multipliers, partial RoPE and experts are refused at load; Vulkan and CPU |
| `nemotron_h` | Nemotron 3 Nano 4B, Luciole 8B | hybrid Mamba2 + GQA without experts; Vulkan and CPU |
| `olmo2` | OLMo 2 0425 1B (and larger) | no pre-norms, whole-vector QK-norm; Vulkan, HIP and CPU |
| `gemma2` | Gemma 2 2B / 9B (27B not supported) | attention and final logit soft-caps, local/global alternation; Vulkan, HIP and CPU |
| `llama`, `qwen2`, `qwen3` | MiniCPM5, Llama, Qwen2, Qwen3 (0.6B-32B dense) | dense GQA, QK-norm |
| `lfm2`, `lfm3` | LFM2.5-2.6B, LFM3-1.7B, LFM3-VL-2B | short convolutions + attention; image input with the `mmproj` on LFM3-VL |
| `qwen35` | Qwen3.5-4B, Qwen3.8-27B, Ornith, RVN, Ternary-Bonsai, MolmoWeb2-27B | Gated DeltaNet hybrid, NextN MTP; image input with the `mmproj` |
| `qwen35moe` | Qwen3.5-35B-A3B, Qwen3.5-122B-A10B | Gated DeltaNet hybrid, softmax MoE + sigmoid-gated shared expert; Vulkan, HIP and CPU |
| `glm4`, `glm4moe` | GLM-4-9B / 32B, GLM-4.5-Air / 4.5 / 4.6 / 4.7 | dense fused gate/up + post-norms (`glm4`), sigmoid MoE with selection bias + shared experts (`glm4moe`); Vulkan, HIP and CPU |
| `mistral3` | Ministral 3 (3B / 8B / 14B), Mistral Small 3.1 / 3.2, Devstral | dense/MoE GQA, sliding-window attention, native YaRN RoPE scaling; Vulkan, HIP and CPU |
| `minicpm5_moe` | MiniCPM5-15B-A2.5B (160 experts, 16 + 1 shared) | leading dense layer, gated GQA, sigmoid router with selection bias + shared expert, native XML tool calling; Vulkan, HIP and CPU |
| `bienenelfe1` | Bienenelfe-Mini (12B, 384 experts, 6 + 1 shared), Bienenelfe-1.1 (78B-A3.5B, untested) | 513-token sliding-window layers with RoPE + NoPE global layers, sandwich norms, QK-norm, sigmoid router with logit selection bias; Vulkan and CPU (HIP falls back to Vulkan) |
| `muse-glimmer` | Meta Muse Glimmer 1.5 30B (`meta-models/Muse-Glimmer-1.5-30B-GGUF`) | dense; 2048-token sliding-window layers with RoPE + NoPE global layers (3:1), sandwich norms, QK-norm, sigmoid output gate, normalized input embeddings, logit soft-cap; `self` / `user` / tool messages for reasoning and `<atem:...>` tool calls; image input with the model's `mmproj`; native DFlash / DFlash-2 block-diffusion speculative drafter (`dflash-*.gguf` sibling next to the model, auto-placed in GTT when VRAM is full); Vulkan and CPU. On a 12 GB card the 14.6 GiB Q4_K keeps ~12 of 52 layers in host memory (~6.4 tok/s plain, ~16.6–30.6 tok/s with lossless DFlash-2) |
| `nanbeige` | Nanbeige4.3-3B (22x2 looped layers) | looped dense GQA with inter-loop RMSNorm and per-logical-layer KV cache; Vulkan, HIP and CPU |
| `gpt-oss` | OpenAI gpt-oss-20B / 120B (32 / 128 experts, 4 active) | native `MXFP4` MoE with clamped SwiGLU, alternating SWA(128) + full attention with per-head attention sinks, YaRN RoPE, Q/K/V/O/router/expert biases, native Harmony `<|channel|>` reasoning & tool-call parsing; Vulkan (20B Q4_K_M: 1194 tok/s prefill / 112 tok/s decode), HIP (808 / 105 tok/s) and CPU |
| `deepseek2` | DeepSeek-V2 / V2-Lite / V3 / R1, GLM-4.7-Flash (30B-A3B), Kimi-K2 | Multi-head Latent Attention (MLA) with absorbed decode + generalized unabsorbed flash prefill (`192/128` and `256/256`: GLM-4.7-Flash 4K prefill 729 tok/s, `2.75×` vs absorbed), leading dense layers, softmax or sigmoid MoE with selection bias + shared expert, VRAM + GTT + Bonus-Clock LRFU expert cache (512/64: 789 tok/s prefill / 56 tok/s decode on 12 GB RX 6700 XT); Vulkan and CPU |
| `xing4_0` | Xing4.0-29B-A4B | 64-expert MoE, MLA attention, hyper-connections |
| `inkling2_loop` | Inkling-2-Mini (26.4B) | looped 128-expert MoE, NVFP4 |
| `qwen3a` + `qwen3vl` | Qwen3-ASR-1.7B | speech to text (`/v1/audio/transcriptions`) |

</details>

Other architectures can be served through a managed `llama-server` bridge.

## Status and limits

- Robigus is developed and tested on one PC. Other Vulkan 1.4 GPUs with `shaderFloat16`, `shaderInt8` and 8-bit storage
  may work, but they are not checked.
- One model is loaded at a time.
- The HIP (ROCm) backend is Linux-only and is not tested on the target PC.
- Power and temperature readings come from the Linux amdgpu driver and are not available on Windows.

## Documentation

| Document | Contents |
| :--- | :--- |
| [docs/SERVER.md](docs/SERVER.md) | API endpoints, clients, tool calling, JSON mode, security, monitoring |
| [docs/CONFIGURATION.md](docs/CONFIGURATION.md) | Command-line options, model presets, environment variables |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Crates, backends, KV cache, speculative decoding, batching |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Building, testing, GPU checks |
| [docs/PERFORMANCE.md](docs/PERFORMANCE.md) | What was tried to go faster, what helped and what did not |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md), [docs/COMPARISON.md](docs/COMPARISON.md) | Older measurements on an RX 6700 XT under Linux |

## License

MIT, see [LICENSE](LICENSE).
