# Development

## Requirements

- **Rust**, stable.
- **Vulkan 1.4** loader and driver with `shaderInt8`, `storageBuffer8BitAccess`, `shaderFloat16`
  and integer dot products. Developed on Windows with the AMD driver (RDNA 2), earlier on Mesa RADV; other drivers are untested.
- **Shader compiler**: `glslc` (shaderc) or `glslangValidator`; `build.rs` compiles all kernels to
  SPIR-V in parallel.
- *Optional* — HIP backend: the ROCm runtime and HIPRTC (`libamdhip64.so`, `libhiprtc.so` in the
  library path or `/opt/rocm/lib`; on Arch `hip-runtime-amd`). Nothing from ROCm is needed to
  build; it is loaded at run time. Tested on `gfx1031` (RX 6700 XT).
- *Optional* — parity oracle and llama.cpp bridge: a llama.cpp build in `$LLAMA_CPP_DIR`
  (default `~/llama.cpp`, needs `include/llama.h` and `build/bin/libllama.so`). Without it,
  `robigus parity-test` reports the oracle as unavailable and nothing else changes.

```bash
cargo build --release            # robigus and robigusd in target/release
```

## Tests

```bash
cargo test --release --workspace
```

This runs the unit tests and the GPU kernel tests (every Vulkan kernel against the CPU
reference; HIP kernels too when the ROCm runtime is present). Tests that need model files look
in `~/models` and skip when a model is missing.

## Before pushing GPU-related changes

There is no hosted CI: changes to kernels, executors, the engine or speculative decoding are checked
locally with

```bash
ci/gpu_check.sh            # build, all tests, count-test and MTP losslessness on Vulkan and HIP
ci/gpu_check.sh --bench    # also benchmark every model against ci/bench-baseline*.md
```

After changing the KV layout, attention or `kv_write` shaders, also run the Vulkan kernel tests on the 4-bit caches
(`ROBIGUS_KV_QUANT=q4` and `k8v4`, a process-wide switch, so a separate run each); the default run covers the 8-bit one:

```bash
cargo test --release -p robigus-vk                                             # Q8
ROBIGUS_KV_QUANT=k8v4 cargo test --release -p robigus-vk                          # K 8-bit, V 4-bit
ROBIGUS_KV_QUANT=q4 cargo test --release -p robigus-vk                            # Q4
```

The HIP layouts have their own test (`cargo test --release -p robigus-hip hip_kv_layout`, which covers Q8, K8+V4 and Q4 in one run: kv_write bytes against the Vulkan layout, then decode, split-K, prefill and multi-slot attention).

`robigus kv-probe [--backend vk|hip] --model M --prompt-file F --out X.bin` dumps the logits after prefilling 25 / 50 / 75 / 100% of a text, so two
KV variants (or any numerics change) can be compared by cosine and KL; `ROBIGUS_PARITY_CTX` enlarges the parity test's context.

Before a release (or after changing the server, model swapping or the multimodal paths), also soak the server:

```bash
ci/soak.sh 1                 # one hour of mixed load against its own robigusd (port 18110); ci/soak.sh 8 for overnight
ci/soak.sh 0.1 --only image-gemma4,audio-chat-gemma4 --workers 2    # a subset
```

It runs several workers over chats (streaming or not), images, audio, documents (text and scanned PDFs), speech to text,
attachments, estimates, admin calls and clients that hang up mid-stream, across four models so the server swaps models
constantly, and checks every answer for a keyword. It samples the server's memory, file descriptors, threads and VRAM and
probes decode speed every few minutes. It fails on wrong answers, errors, a dead server, or memory / fd / thread growth
or a decode slowdown over the run. It also logs GPU board power (sampled every 2 s) and reports average, peak and kWh at the end (GPU only, not CPU / RAM / fans). Logs go to `~/.local/state/robigus/soak-<date>.log`. (It found a race where a request
was rendered with another model's chat template when a model swap came between loading and rendering.)

The checks:

- **`robigus count-test`**: every native model must continue "Counting: 1, 2, …, N," correctly at
  N = 20 and 120 (catches broken attention, RoPE and KV handling at longer contexts).
- **`ci/mtp_lossless.sh vk|hip`**: greedy output must be identical with speculative decoding on
  and off. The decode and verify paths must stay bit-identical: same kernels, same reduction
  order (changing a norm kernel's thread count has broken this before).
- **Benchmarks** (`--bench`): fails when a model is more than 25% below its baseline. Run it with
  the GPU otherwise idle. Models that spill to host memory (Qwen3.8-27B, Xing, Inkling) depend on
  the VRAM free at load (desktop, browser): their baseline rows were re-measured with a desktop
  session running (2026-12-07), so a run with more free VRAM beats them and one with less can fall
  below them (Qwen3.8-27B Q2_K: 55.7 tok/s with all 64 layers resident, 30 with 53).

For kernel changes, also compare greedy output against the previous build on a few models
(numerics changes, e.g. a different summation order, may legitimately change the text; check it
stays coherent and `count-test` passes), and run once with `ROBIGUS_VK_VALIDATION=1` (Vulkan
validation layer) after changing pipelines, push constants or synchronization.

## Checks before a commit

There is no hosted CI: checks run locally. `scripts/check.ps1` (Windows) or the same cargo calls by hand; with `-Gpu` it
first refuses to start while the GPU is busy (an llama / robigus process, VRAM in use, engine load — the Windows
counter equivalent of `ci/nightly_gpu_check.sh`'s sysfs guards; `-Force` overrides). Besides the CPU tests and the
server's loopback tests (`cargo test -p robigus-server --lib loopback`), run clippy with warnings as errors:

```bash
cargo clippy --workspace --all-targets -- -A clippy::too_many_arguments \
  -A clippy::needless_range_loop -A clippy::type_complexity -D warnings
```

## Performance work

[PERFORMANCE.md](PERFORMANCE.md) is the log of every optimization tried, with measurements, and
describes the tools:

- `ROBIGUS_GPU_PROFILE=1` (or `=grid`) with `robigus run` / `robigus bench`: GPU time per kernel.
  Profiling serializes dispatches, so it understates gains that come from kernels overlapping;
  confirm with alternating wall-clock runs of the old and new build.
- `GGML_VK_PERF_LOGGER=1 llama-bench -p 512 -n 0` for llama.cpp's per-operation times on the
  same card.
- `cargo test --release -p robigus-vk vk_qmm_tiled_bench -- --ignored --nocapture` (matmul
  micro-benchmark; `ROBIGUS_BENCH_SHAPE=k,m,batch`, `ROBIGUS_BENCH_TYPES=Q4K,Q6K`).
- `MESA_SHADER_CACHE_DISABLE=true RADV_DEBUG=shaders,shaderstats` for register use and ISA.

Add a line to PERFORMANCE.md for every experiment, including the ones that did not work.

## Comparing tokenization with llama.cpp

Two checks cover the tokenizers, so a prompt that splits differently never reaches the engines:

- **Reference files** (offline, part of `cargo test -p robigus-tok`): a llama.cpp checkout carries
  `models/ggml-vocab-<family>.gguf.inp/.out` — the prompts and expected ids of its `test-tokenizer-0`.
  `tests/llama_vocab_golden.rs` reads them from `ROBIGUS_TOK_GOLDEN_DIR` (else `$LLAMA_CPP_DIR/models`,
  else `~/llama.cpp/models`) and skips when they are missing. Families must match llama.cpp id for id;
  the two documented gaps (`falcon`, `mpt`) are listed in the test, and any *other* family that
  loads and differs fails.
- **Live differential**: with a real model file, tokenize random text slices with both tools and diff
  the ids (the pattern of llama.blood's `check_tokenizer.py`):

```bash
cargo build -p robigus-cli --bin robigus
python ci/tok_diff.py ~/models/Qwen3.5-4B-Q4_K_M.gguf --llama-tokenize ~/llama.cpp/llama-tokenize
~/llama.cpp/build/bin/llama-tokenize -m ~/models/Qwen3.5-4B-Q4_K_M.gguf -p "नमस्ते दुनिया" --ids --no-bos --log-disable
```

- **`ROBIGUS_HIP_PROFILE=1`**: per-kernel wall time on the HIP backend (synchronizes after every launch, so it slows the run; the top kernels are printed at exit). The Vulkan equivalent is `ROBIGUS_GPU_PROFILE=1`.

## Nightly GPU check

There is no CI runner, so regressions in kernels, executors and MTP are caught by a nightly
`ci/gpu_check.sh` run from a systemd user timer:

```bash
mkdir -p ~/.config/systemd/user
cp packaging/systemd/robigus-gpu-check.{service,timer} ~/.config/systemd/user/
# edit the checkout path in the .service, and OnCalendar in the .timer (default 04:30)
systemctl --user daemon-reload
systemctl --user enable --now robigus-gpu-check.timer
systemctl --user list-timers robigus-gpu-check.timer      # next run
journalctl --user -u robigus-gpu-check.service            # last run
```

`ci/nightly_gpu_check.sh` skips the night (logged in `~/.local/state/robigus/nightly.log`) when the GPU is
more than 10% busy, more than 3000 MiB of VRAM is in use (`ROBIGUS_NIGHTLY_MAX_VRAM_MB`), or an `robigus` /
llama process is running; otherwise it writes the full log to `~/.local/state/robigus/gpu-check-DATE.log` and
sends a desktop notification on failure. Missed runs are not caught up after boot (`Persistent=false`),
because that is when the machine is in use.

## Known gaps

Decided against, or not possible here, with the reason:

- **Xing / Inkling concurrent requests**: separate MoE executors that keep no exportable recurrent state;
  batching them is a per-executor rewrite, and with experts partly in host memory a batch gains little.
- **HIP Q8 KV for head sizes that are not a multiple of 32**: the HIP Q8 KV layout is opt-in
  (`ROBIGUS_HIP_Q8_KV`) and falls back to FP16 for such heads (checked at load). Supporting them means a
  padded per-head layout in every writer and reader kernel, for models that are rare.
- **Vulkan `Recorder` buffer lifetimes**: a recording is consumed by `finish_and_wait` in the scope that
  owns its buffers. Making the compiler prove it (`&'a Buffer` on every op) was tried: it only fails on
  the read-back paths that mutate `self.logits` / `self.hidden` while the recorder borrows `self`, so it
  needs the decode paths restructured for no behavioural gain. Not done.
- **Vulkan / HIP executor duplication**: both backends implement the same layer loop against different
  kernel APIs; a shared layer-graph description would remove it but touches every hot path and both
  benchmarks' tuning. Not done.
- **Vision (Qwen3-VL)**: image requests draft with the executor's own MTP head (Qwen4: the drafter is warmed from the text after the last image, 82% of drafts accepted on a chart question against 87% on text; the separate `MtpDrafter` path still skips images), prompt-lookup speculation and slot batching work, and the GPU vision encoder is built for
  64- and 72-wide attention heads (Qwen3-VL 2B/4B and 8B; other widths fall back to the CPU encoder). See docs/VISION-PLAN.md.
- **Vision (Gemma 3 / Gemma 4)**: `vision_gemma.rs` (CPU reference for the `gemma4v`, `gemma4uv` and `gemma3`
  projectors, checked against llama.cpp `llama-mtmd-debug` to 0.005-0.03 % of the checksum) and `vision_gemma_vk.rs`
  (the transformer blocks on Vulkan; patch embedding, pooling and projection stay on the CPU). Image tokens take plain
  RoPE positions; on Gemma 3 and Gemma 4 12B+ they attend to each other in both directions (`vis_end` in the
  prefill attention kernels on Vulkan and HIP, llama.cpp `mtmd_decode_use_non_causal`), so one image must be a
  single prefill batch and is capped at 256 tokens. Gemma 4 image rows take the per-layer token row of token 0, as
  llama.cpp does. The CPU executor takes images too (`CpuExec::forward_image_batch`): a bidirectional block runs layer
  by layer (every token's key and value first, then every token attends to the whole block, `attention_swa_cap_vis`),
  causal blocks and audio go token by token; checked with Gemma 3 4B and Gemma 4 E2B (pictures, JFK clip), not with
  the 12B+ models, which are too slow there.
- **Audio (Gemma 4)**: `audio_gemma.rs` (CPU reference) and `audio_gemma_vk.rs` (the conformer blocks on Vulkan, cosine
  0.9998+ against the CPU; the log-mel, subsampling convolutions and output projections stay on the CPU): the `gemma4a` conformer (E2B / E4B: log-mel, two stride-2 convolutions,
  12 blocks of half-step FFN, chunked local attention with relative positions and a 50 soft cap, depthwise causal
  convolution) and the `gemma4ua` raw-frame embedder (12B), checked against libmtmd `mtmd_encode_chunk` embeddings
  (worst token cosine 0.99993 on an 11 s speech clip, also across the 30 s segment boundary). Audio rows are causal
  (`Executor::set_media_audio`), plain RoPE positions, `<|audio|>` expanded like the image placeholder. WAV through the
  built-in parser; MP3 / FLAC / Ogg Vorbis / AAC-LC / ALAC (MP4, raw ADTS) / WebM through `symphonia` and Opus (Ogg,
  WebM) through the pure-Rust `opus-decoder` on symphonia's packets, honouring the OpusHead pre-skip
  (`asr::decode_audio_mono_16k`; checked against ffmpeg's libopus decode: 78 dB SNR, SILK bit-exact, and against
  ffmpeg's AAC / Vorbis decodes at 44 dB; fixtures in `crates/robigus-engine/tests/fixtures/audio`). Known limits: MP4
  edit lists are not applied (M4A keeps its ~23 ms encoder delay), HE-AAC with implicit (in-band) SBR decodes at the
  core rate without a warning, and `opus-decoder` panics in debug builds on some 60 ms CELT frames (an overflowing
  shift in the collapse mask; harmless in release, and caught either way). The Qwen3-ASR
  `/v1/audio/transcriptions` route reads the multipart `file` part (or a raw body) with any of these. Encoding: ~0.3 s per 30 s on Vulkan, ~3.3 s on the CPU.
- **Qwen3-MoE (`qwen3moe`)**: runs on Vulkan (decode, prefill, slots, prompt-lookup drafts) and the CPU executor;
  `--backend hip` loads it on Vulkan because the HIP graph executor has no routed-experts path. On a 12 GB card the
  experts of the last N layers (N from free VRAM, `ROBIGUS_N_CPU_MOE` overrides) stay in host-visible memory and are
  read over PCIe by the small-batch matvecs; prefill (batches of 32+) DMA-copies a layer's experts into a VRAM
  staging buffer and runs the expert-grouped tiled matmuls. Qwen3-30B-A3B Q4_K_M with 24 of 48 layers host-resident:
  ~34 tok/s decode, ~480 tok/s prefill. Dense layers among the routed ones (`mlp_only_layers`) are rejected at load.
- **Nemotron-H (`nemotron_h_moe`, `nemotron_h`)**: `nemotron_h_exec.rs` (CPU reference) and `nemotron_h_vk.rs`
  (Vulkan): Mamba2 layers with `mamba2_conv` (strided xBC input, conv bias) and `mamba2_scan` (one workgroup per head,
  the state in registers, the `D` skip and `silu(z)` gate fused; head_dim <= 64, d_state <= 128), no-RoPE GQA on the
  paged KV kernels, `ReLU²` experts placed VRAM -> GTT -> CPU like NemoChonk. Nemotron 3 Nano 30B-A3B Q4_K_M against
  llama.cpp (oracle `parity-test`): logit cosine 0.997-0.9999 on four prompts for Vulkan and for the CPU (Vulkan vs CPU
  0.9988-0.9997; the three disagree by about the same amount, also with `ROBIGUS_QMV_INT8=0 ROBIGUS_MMQ=0`), same top-1
  except one near-tie on the CPU (0.1 logit gap; Vulkan and llama.cpp agree there); count-test, counting to 1500
  (7.9k tokens) and a 5.4k-token needle pass; greedy text is identical with every expert placement (LRU slots on
  and off, 7 layers on the CPU) and across server requests (the recurrent state is reset per request). Chat renders the model's own
  template (`<think>\n` opened by the prompt, the system turn always present, tools declared in its XML layout) and
  tool calls use the Qwen4 dialect; that template needed `none is iterable` to be false, as in Python Jinja. No HIP
  path (`--backend hip` loads Vulkan), no slots or MTP; prefill submissions split every 8 layers
  (`ROBIGUS_NEMOTRON_PREFILL_SPLIT`), chunk `ROBIGUS_NEMOTRON_PB` (512). Decode is bound by expert reads over PCIe, so VRAM
  layers are demoted to GTT until each GTT layer has `ROBIGUS_NEMOTRON_CACHE_SLOTS` (24) LRU slots: 7 VRAM + 16 GTT with
  30 slots decodes 51 tok/s on generated text against 42 with 10 + 13 and 7 slots, for ~10% of prefill. Dense
  `nemotron_h` is untested (no model here); Mamba2 shapes beyond the kernels (head_dim > 64 or d_state > 128)
  fall back to the CPU executor. Nemotron 3.5 Bolt 74B-A9B (NVIDIA's 24GB GGUF: NVFP4 `ssm_in` / `ssm_out` with
  scalar `.scale` tensors, IQ2_XXS latent experts, 240-496 experts and 1536-2560 FFN widths per layer, 9 used per
  layer given as an array) runs on the same executors: logit cosine 0.999998-0.999999 against llama.cpp on three
  prompts for Vulkan and the CPU, same top-3; count-test, counting to 1500 and the 5.4k needle pass; chat (391) and the
  full tool cycle work. Per-expert `.scale` tensors and differing per-layer `expert_used_count` are rejected at load.
- **Gemma 4 (`gemma4`)**: E2B, E4B, 12B, 26B-A4B (MoE), and 31B run on Vulkan, on the HIP executor (26B-A4B spills routed experts with the VRAM expert cache when needed; 31B dense falls back to Vulkan when it exceeds free VRAM) and on
  the CPU (HIP: wide-head kernels in a second `HipDenseOps` module compiled with `-DHD_WIDE`, 32-way split-K for the
  512-wide layers; E4B ~57 tok/s short / 44 tok/s at 8k tokens vs 78 / 71 on Vulkan, same text as llama.cpp).
  Every step, including single-token decode, goes through the batched layer loop (batch of
  one): prompt-lookup drafts work (3x on repetitive text) and concurrent requests decode as one batch, one row per slot with its own position and page table (split-K attention is on: 8k-token decode 24 -> 71 tok/s on E4B). The 512-wide
  global heads use `attention_wide.comp` (the plain attention kernel with 8 register slots per lane, one workgroup
  per head and token). The attention scale 1.0 is folded into the query-norm weights at load. Verified against
  llama.cpp (logit cosine > 0.9987, greedy text, tokenizer incl. the new `gemma4` BPE, sliding window past 512
  tokens). Image and audio input work (see the Gemma vision and audio entries below).
  26B-A4B (MoE: a dense MLP next to 128 fused gate|up experts, scaled-norm router, per-expert output scales) uses
  the Qwen3-MoE expert machinery on Vulkan and HIP (experts of the last N layers in host memory, grouped matmuls / expert caches):
  ~33 tok/s decode on Vulkan on the 12 GB card, same greedy text as llama.cpp up to near-ties; it needs Q5_1 (added to the
  CPU and Vulkan kernels) and runs on the CPU reference executor as well. 31B (18 GB dense) runs with the layers that do
  not fit in free VRAM kept in host-visible memory (`robigus: weights exceed free VRAM`, generic for every dense
  model): ~2.6 tok/s here, output identical to llama.cpp.
- **Bienenelfe (`bienenelfe1`, added 2026-12-19)**: Aleph Alpha's Bienenelfe-Mini (12B, 384 experts of width 192,
  6 routed + 1 shared) runs on Vulkan and the CPU executor (HIP falls back to Vulkan: its router kernel stops at 256
  experts). It reuses the `PeriodicSwa` layout with the per-layer `sliding_window_pattern` array: 513-token
  sliding-window layers with RoPE, global layers without positional encoding (`nope_global`: `n_rot = 0`, the rope
  dispatch is skipped), Gemma-style sandwich norms, QK-norm, and a sigmoid router whose selection bias is added to the
  raw logit (`router_bias_on_logit`, `moe_topk` mode 2) with unnormalized sigmoid weights. Verified against llama.cpp
  (logit cosine 0.9994-0.99995 Vulkan, 0.9996-0.9999 CPU over six prompts, one prompt at 0.998 Vulkan; CPU greedy text identical to
  llama.cpp's CPU run, greedy text unchanged with 20 layers' experts in host memory (expert cache on and off), needle 3.5k tokens back and counting to 1500 correct on
  both backends, chat template with reasoning and tool calls). Q4_K_M on the 12 GB card: 4.6k tok/s prefill at 512
  tokens, 4.1k at 4096 (llama.cpp 4.9k / 4.0k), ~198 tok/s decode (llama.cpp 263: the gap is launch-bound small
  matvecs, about 40 dispatches per layer). Bienenelfe-1.1 has the same architecture but was not run here.
- **Gemma 3**: 1B and 4B are verified against llama.cpp (greedy text, logits, sliding window past 1024 tokens,
  tokenizer, chat template). 27B is supported too (its query scale `1/sqrt(n_embd/n_head)` is folded into the
  query-norm weights at load; ~3.5 tok/s here with half the weights in host memory); the 4B+ models take images (see below). On HIP prompt-lookup drafts are off for
  models with post-norms (Gemma, LFM3): the decode path fuses post-norm + residual + norm + Q8 quantize and the
  batched verify pass does not reproduce it bit for bit, so drafts would not be lossless. Vulkan has no such gap.
- **Intel and NVIDIA GPUs**: never run (no hardware here). The Vulkan path pins subgroup sizes, which is
  the part most likely to need work there; HIP is AMD-only.
- **Phi-3, OLMo 2, Gemma 2 (added 2026-12-02, see docs/COMPATIBILITY.md)**: Phi-3, OLMo 2,
  and Gemma 2 all run on Vulkan, HIP and CPU. Attention logit soft-capping runs in all attention kernels on both Vulkan (including flash prefill `attention_prefill.comp`) and HIP (split-K, flash prefill, plain, and slots). Gemma 2 27B is rejected (its query scale cannot be folded into QK-norm weights
  because Gemma 2 has no QK-norm).
- **HIP on RDNA3 / RDNA4**: all kernel modules compile for gfx1100 and gfx1201 through a source rewrite applied only
  on those targets (`prelude::portable_for_rdna3`); never run on that hardware.
- **Vulkan memory sub-allocation** (suggested in a review): not done. The largest models here have ~1000 tensors, so
  ~1100 `vkAllocateMemory` calls against a driver limit of 4096 (NVIDIA, AMD and Intel all report at least that),
  and per-allocation padding is a fraction of a percent of VRAM. A sub-allocator also has to give blocks back when a
  model unloads (blocks referenced weakly, tails wasted), which costs about what it saves. Revisit if a model with
  more than ~3000 tensors shows up.
- **Vulkan `VkContext::begin`**: engine call sites now use `try_begin` and return an error on a lost device; the
  panicking `begin` remains for tests and one `()`-returning helper (`XingExec::mv_hybrid`).
