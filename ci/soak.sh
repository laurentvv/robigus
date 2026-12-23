#!/usr/bin/env bash
# Server soak test: robigusd under sustained mixed load for HOURS (default 1). See ci/soak.py for what it does.
#   ci/soak.sh [hours] [extra soak.py options, e.g. --workers 6]
# Starts its own robigusd (release build) on port ${ROBIGUS_SOAK_PORT:-18110} with the models in ${ROBIGUS_MODELS_DIR:-~/models},
# so stop anything else using the GPU first. Logs: ~/.local/state/robigus/soak-<date>.{log,server.log,json}.
# Needs models: gemma-3-1b-it, gemma-4-E4B-it (with its mmproj), Qwen3.5-4B, Qwen3-ASR-1.7B; and ~/whisper.cpp/samples/jfk.wav.
set -uo pipefail
cd "$(dirname "$0")/.."
HOURS=${1:-1}; [ $# -gt 0 ] && shift
PORT=${ROBIGUS_SOAK_PORT:-18110}
MODELS=${ROBIGUS_MODELS_DIR:-$HOME/models}
STATE="${XDG_STATE_HOME:-$HOME/.local/state}/robigus"
mkdir -p "$STATE"
STAMP=$(date +%F-%H%M)
LOG="$STATE/soak-$STAMP.log"; SLOG="$STATE/soak-$STAMP.server.log"; JSON="$STATE/soak-$STAMP.json"
BIN=${ROBIGUSD:-target/release/robigusd}
[ -x "$BIN" ] || { echo "no $BIN: cargo build --release -p robigus-cli --bin robigusd"; exit 2; }
if curl -s -m 2 "localhost:$PORT/v1/models" >/dev/null; then echo "port $PORT is already in use"; exit 2; fi

"$BIN" --port "$PORT" --models-dir "$MODELS" > "$SLOG" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null' EXIT
for _ in $(seq 1 60); do curl -s -m 2 "localhost:$PORT/v1/models" >/dev/null && break; sleep 1; done
curl -s -m 2 "localhost:$PORT/v1/models" >/dev/null || { echo "robigusd did not start; see $SLOG"; exit 2; }
echo "soak: server pid $PID, log $LOG" | tee "$LOG"
python3 ci/soak.py --url "http://127.0.0.1:$PORT" --pid "$PID" --hours "$HOURS" --json "$JSON" "$@" 2>&1 | tee -a "$LOG"
exit "${PIPESTATUS[0]}"
