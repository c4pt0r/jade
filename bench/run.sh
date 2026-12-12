#!/bin/bash
# decode tok/s per category (total tokens / total decode seconds over 4 prompts, 400 tokens each). Args go to the engine.
[ -z "$GPU_LOCKED" ] && exec env GPU_LOCKED=1 flock /tmp/minillm-gpu.lock "$(realpath "$0")" "$@"
cd "$(dirname "$0")"
# one GPU: every run takes the lock (parallel experiments queue here); JADE_BIN (or QWEN4_BIN) picks the binary
BIN=${JADE_BIN:-${QWEN4_BIN:-../jade}}
for cat in think chat edit; do
  tt=0; ts=0
  for i in 0 1 2 3; do
    r=$(CUDA_VISIBLE_DEVICES=0 $BIN --ids $(cat $cat$i.ids) -n 400 "$@" 2>&1 >/dev/null | grep -oE "decode [0-9]+ tok [0-9.]+ s")
    tt=$((tt + $(echo $r | awk '{print $2}'))); ts=$(echo "$ts + $(echo $r | awk '{print $4}')" | bc -l)
  done
  printf "%-6s %6.1f tok/s  (%d tokens)\n" $cat $(echo "$tt / $ts" | bc -l) $tt
done
