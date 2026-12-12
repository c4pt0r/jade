#!/bin/bash
# The decode bench of run.sh (think / chat / edit, 4 prompts each, 400 tokens, tok/s = tokens / decode seconds) through
# one `--serve` process: the model loads once instead of 12 times (~2.5 min saved a run). Each request starts with a
# fresh draft policy and draft vocabulary, as a new process would; prompts share no prefix, so nothing is reused.
# JADE_BIN (or QWEN4_BIN) picks the binary; extra env passes through. Output lines match run.sh's.
[ -z "$GPU_LOCKED" ] && exec env GPU_LOCKED=1 flock /tmp/minillm-gpu.lock "$(realpath "$0")" "$@"
cd "$(dirname "$0")"
BIN=${JADE_BIN:-${QWEN4_BIN:-../jade}}
{
  id=0
  for cat in think chat edit; do
    for i in 0 1 2 3; do
      id=$((id + 1))
      echo "G id=$id max=400 ids=$(cat $cat$i.ids)"
    done
  done
} | CUDA_VISIBLE_DEVICES=0 $BIN --serve 2>/dev/null | awk '
  /^E / {
    for (i = 2; i <= NF; i++) { split($i, kv, "="); f[kv[1]] = kv[2] }
    c = int((f["id"] - 1) / 4); tok[c] += f["gen"]; ms[c] += f["gen_ms"]
  }
  END {
    split("think chat edit", name, " ")
    for (c = 0; c < 3; c++) printf "%-6s %6.1f tok/s  (%d tokens)\n", name[c + 1], tok[c] / (ms[c] / 1000), tok[c]
  }'
