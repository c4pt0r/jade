#!/bin/bash
# PPL on the three eval texts (code / zh / en, ~3k tokens each) and the geometric mean; extra env passes through
[ -z "$GPU_LOCKED" ] && exec env GPU_LOCKED=1 flock /tmp/minillm-gpu.lock "$(realpath "$0")" "$@"
cd "$(dirname "$0")"
# one GPU: every run takes the lock (parallel experiments queue here); JADE_BIN (or QWEN4_BIN) picks the binary
BIN=${JADE_BIN:-${QWEN4_BIN:-../jade}}
tot=0
for k in code zh en; do
  p=$(CUDA_VISIBLE_DEVICES=0 $BIN --ids $(cat $k.ids) --ppl 2>/dev/null | awk '/^ppl/{print $2}')
  printf "%-5s %s\n" $k $p
  tot=$(echo "$tot + l($p)" | bc -l)
done
echo "mean  $(echo "e($tot/3)" | bc -l | cut -c1-7)"
