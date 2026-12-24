#!/usr/bin/env bash
# End-to-end comparison with llama.cpp on the same GGUF files (see docs/BENCHMARKS.md).
#   LLAMA_BENCH=/path/to/llama-bench ci/compare_llamacpp.sh <robigus-model-filter> <gguf-file> [prompt-tokens]
# Runs llama-bench (3 repetitions, all layers on the GPU) and three `robigus bench` runs with
# speculative decoding off, so decode speed is comparable. One model per invocation: do not run
# several GPU jobs at once, and close other GPU users first (the numbers move by up to ~10%).
set -euo pipefail
LB=${LLAMA_BENCH:?set LLAMA_BENCH to a llama-bench binary built with Vulkan}
OC=${ROBIGUS:-${CARGO_TARGET_DIR:-target}/release/robigus}
DIR=${ROBIGUS_MODELS_DIR:-$HOME/models}
f=$1; g=$2; p=${3:-512}
echo "### $f  (prompt $p, decode 128)"
echo "robigus $(git rev-parse --short HEAD)   llama.cpp $("$LB" --version 2>&1 | grep -m1 -E 'commit' || echo '?')"
( cd "$DIR" && timeout 300 "$LB" -m "$g" -ngl 99 -p "$p" -n 128 -r 3 2>&1 \
    | grep -E '^\| .*(pp|tg)[0-9]+' | awk -F'|' '{printf "llama.cpp %s %s\n", $(NF-2), $(NF-1)}' )
for i in 1 2 3; do
  ROBIGUS_DISABLE_MTP=1 ROBIGUS_PROMPT_LOOKUP=0 timeout 300 "$OC" bench --filter "$f" --prompt-tokens "$p" --decode-tokens 128 2>/dev/null \
    | grep -iE "^\| $f" | awk -F'|' -v p="$p" '{printf "robigus vk    pp%s %s  tg128 %s\n", p, $6, $7}'
done
