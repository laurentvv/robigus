# Benchmarks: Robigus and llama.cpp on the same PC

Measured on 2026-12-24 (llama.cpp long prompts: 2026-12-23). All numbers come from one PC and one or two runs per
line, so read differences under about 10% as noise.

| | |
| :--- | :--- |
| CPU, memory | Intel Core i7-13700KF, 32 GB DDR5-6000 |
| GPU | Radeon RX 6950 XT 16 GB (RDNA 2), AMD driver 26.12.1, Vulkan 1.4 |
| System | Windows 11, desktop in use |
| Robigus | version 0.14.0, Vulkan backend, `target-cpu=native`; `--release` build for the 15 models, `--profile dist` build for the long prompts |
| llama.cpp | version 1.2.0-dev, build 13525, commit `a902b6a89`, `llama-server`, Vulkan backend, built with Clang 22.1.8 for Windows x86_64 |

## Every tested model, prompts of about 2,000 to 2,700 tokens

Both servers were started from the same preset file, with one model loaded at a time, and received the same requests: a
system prompt, 100 lines of figures, a hidden code, and a request for a short opinion that quotes the code. Each model
got two different prompts. The answers were 50 to 400 tokens long, so decode speeds are approximate.

*Prefill* is how fast the prompt is read, *decode* how fast the answer is written, both in tokens per second as reported
by each server. The two values are the first and the second request. llama.cpp is often slower on the first one, while it
warms up, so the summary and the README use the second.

| Model | Prompt | Load s, Robigus | Prefill, Robigus | Prefill, llama.cpp | Decode, Robigus | Decode, llama.cpp |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B | 2,559 | 26.2 | 1,110 / 1,128 | 494 / 658 | 70.9 / 76.8 | 27.4 / 28.9 |
| Gemma 4 12B | 2,555 | 7.4 | 742 / 750 | 416 / 441 | 44.3 / 45.8 | 34.9 / 36.2 |
| Ministral 3 8B | 2,549 | 6.2 | 1,291 / 1,292 | 507 / 534 | 74.6 / 74.7 | 62.5 / 64.5 |
| SmolSwarm 9B | 2,538 | 8.2 | 1,350 / 1,352 | 717 / 1,010 | 71.5 / 74.4 | 51.4 / 70.8 |
| Granite 4.2 8B | 2,129 | 5.4 | 1,186 / 1,178 | 476 / 501 | 69.3 / 68.9 | 65.8 / 68.7 |
| Gemma 4 E4B | 2,547 | 6.1 | 1,774 / 1,802 | 1,382 / 1,989 | 83.1 / 84.1 | 79.1 / 78.1 |
| Qwen3-VL 8B | 2,690 | 5.8 | 1,288 / 1,227 | 436 / 456 | 74.0 / 44.4 | 37.8 / 39.2 |
| MolmoWeb2 27B | 2,547 | 17.6 | 433 / 433 | 216 / 251 | 30.9 / 30.6 | 10.3 / 11.1 |
| Luciole 8B | 2,538 | 19.8 | 1,402 / 1,407 | 772 / 1,087 | 82.8 / 84.0 | 61.8 / 82.0 |
| LFM3 1.7B | 2,007 | 1.8 | 6,264 / 6,410 | 1,996 / 3,593 | 192.3 / 195.2 | 149.4 / 159.2 |
| LFM3-VL 2B | 2,006 | 1.7 | 6,298 / 6,448 | 1,983 / 3,585 | 194.0 / 195.4 | 133.6 / 153.7 |
| Nemotron 3 Nano 4B | 2,568 | 3.7 | 2,915 / 2,941 | 1,196 / 1,850 | 157.9 / 161.0 | 77.4 / 126.5 |
| Olmo 3 7B | 2,151 | 4.0 | 1,490 / 1,461 | 512 / 591 | 71.5 / 71.8 | 75.0 / 74.8 |
| Phi-4 mini | 1,965 | 2.3 | 2,654 / 2,687 | 845 / 1,005 | 123.0 / 123.7 | 108.3 / 116.2 |
| Mistral Nemo 12B | 2,560 | 5.9 | 974 / 966 | 407 / 418 | 55.3 / 53.5 | 52.4 / 54.2 |

Once both engines are warm, on these 15 models, Robigus reads prompts 0.91x (Gemma 4 E4B) to 2.69x (Qwen3-VL 8B) as fast as llama.cpp, and writes 0.96x (Olmo 3 7B) to 2.76x (MolmoWeb2 27B) as fast.

*Load* is the time from the first request for a model until it is ready, unloading the previous model included. It
depends on what Windows still holds in its file cache, and some files are on a USB SSD, so do not compare load times
between the two engines.

### Settings

Both engines read the same settings. llama.cpp applies all of them. Robigus applies the model, context size, cache types
and chat template, and works out the placement of layers and experts by itself.

| Models | Settings |
| :--- | :--- |
| All | flash attention on, one slot, 8-bit KV cache (4-bit for Granite 4.2 8B), the model's own chat template, thinking off |
| Qwen4-35B-A3B | `ngl 99`, `n-cpu-moe 30`, `spec-type draft-mtp`, n-gram table on the CPU |
| Gemma 4, Ministral 3, SmolSwarm, Granite 4.2, Qwen3-VL, MolmoWeb2 | `fit on` (llama.cpp chooses how many layers go to the GPU) |
| The others | `ngl 99` (every layer on the GPU) |

With these context sizes and a 16 GB card, `fit` may leave some layers on the CPU, which costs llama.cpp speed. A smaller
context would narrow the gap on those models.

## Qwen4-35B-A3B, long prompts

A 33 GiB file on a 16 GB card, 131,072-token context, 8-bit KV cache. The prompts are C++ source code and documentation,
the same text for both engines, and the answer is up to 400 tokens long, thinking included. Speeds are measured by the
client.

| Prompt | Prefill: Robigus | Prefill: llama.cpp | Decode: Robigus | Decode: llama.cpp | First token: Robigus | First token: llama.cpp |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,091 tokens | 954 tok/s | 590 tok/s | 68 tok/s | 40 tok/s | 2 s | 4 s |
| 37,929 tokens | 837 tok/s | 596 tok/s | 66 tok/s | 38 tok/s | 45 s | 64 s |
| 116,948 tokens | 1,093 tok/s | 474 tok/s | 21 tok/s | 39 tok/s | 107 s | 247 s |

Robigus's prefill on long prompts depends on how much of the file Windows already holds in memory: on this 38,000-token
prompt, runs on December 23 and 24 gave from 837 to 1,446 tokens per second. The table shows the latest run, which is the
slowest.

At 117,000 tokens this run wrote at only 21 tokens per second, slower than llama.cpp: video memory ran
short when the context grew, and Robigus dropped its expert cache. Two earlier runs at 102,000 to 117,000 tokens, on
builds from the day before, wrote at 52 and 57.

After the long prompts, both engines were asked for a code hidden at the very beginning of the text: both found it each time.

llama.cpp was run with several hand-made settings, and the table shows the best one overall: `-ngl 99 -ncmoe 24
--spec-type draft-mtp`, with the n-gram table on the CPU. The others, on prompts of 37,000 to 48,000 tokens (each with
its own text):

| llama.cpp settings | Prompt | Prefill tok/s | Decode tok/s |
| :--- | ---: | ---: | ---: |
| `--fit on`, no hand tuning | 37,642 | 181 | 26.3 |
| `-ncmoe 20`, draft-mtp | 44,554 | 281 | 21.4 |
| `-ncmoe 24`, draft-mtp | 37,921 | 596 | 37.8 |
| `-ncmoe 24`, draft-mtp, `-ub 2048` | 36,815 | 886 | 7.2 |
| `-ncmoe 30`, draft-mtp | 47,829 | 495 | 36.3 |

## What these numbers do not say

- They were taken just before two changes to how Robigus uses video memory: it now leaves the desktop's memory alone, and
  shrinks the expert cache in steps when the context grows. Those changes have unit tests but no GPU run yet, so speeds
  may differ slightly.
- They were measured by the author of Robigus on the PC Robigus is tuned for. Other hardware can give another ranking.
- llama.cpp supports far more models and platforms than Robigus.
- Speed was compared, not answer quality. The only quality check is that the hidden code was found.

## Measure on your own PC

```bash
robigus bench --prompt-tokens 512 --decode-tokens 64                    # every model in ~/models
robigus bench --filter Qwen3-4B --prompt-tokens 512 --decode-tokens 64  # one model
```

`robigus bench` uses synthetic text, which favours speculative decoding. For real use, read the `timings` field that the
server returns with each answer. `ci/compare_llamacpp.sh` compares one model with `llama-bench` on Linux.
