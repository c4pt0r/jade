# Benchmarking and checks

Developer material: none of this is needed to run jade. The engine's developer modes are listed by
`./jade --help-dev`; the settings below are in docs/ENV.md, "Developer and benchmark settings". The prompts are
pre-tokenized `.ids` files (comma-separated token ids, `--ids @file`), so results do not depend on the tokenizer or
the chat template.

## The GPU lock

There is one 5090 and many things that want it. Every GPU command takes the lock:

    flock /tmp/minillm-gpu.lock <command>

- `bench/run.sh`, `bench/run_serve.sh` and `eval/ppl.sh` take it themselves (and set `GPU_LOCKED=1` so that nested
  scripts do not wait on themselves; set it yourself when you call them from a script that already holds the lock).
- The production service (`jade.service`) holds the lock for its whole life. Benches queue behind it: stop the service
  to measure (`sudo systemctl stop jade`) and start it again afterwards; pi depends on it.
- Hold the lock for one measurement at a time and put a `timeout` on GPU runs, so a hung run does not block the queue.
- Batch related runs into one locked script rather than taking the lock per command.
- The lock keeps the historical name `minillm-gpu.lock` so that every tool on the machine shares one queue.

## Decode speed

    bench/run_serve.sh                     # the bench to use: one --serve process, 12 prompts, ~2.5 min faster
    bench/run.sh --spec 15 --drafter hybrid   # the same prompts, one process per prompt (CLI path)

Both print tok/s per category, `think`, `chat` and `edit`, 4 prompts each, 400 tokens each, greedy, tok/s = tokens /
decode seconds (prefill excluded). `JADE_BIN` picks the binary. Since the policy became request-repeatable,
`run_serve.sh` repeats within ~1 tok/s; `run.sh` noise is about ±5%, so run it twice. The reference numbers are in
`bench/results/`.

The same prompts against any OpenAI-compatible endpoint (jade's own server, or any other server for a reference
point), measured in the same session as anything you compare it with (thermal state, clocks and other load move
numbers by several percent):

    python bench/openai_api.py http://localhost:8087 [MODEL]    # same yardstick: first 400 streamed tokens

`openai_api.py` asks for `max_tokens` 4096 and closes the stream after 400 tokens, so a server-side thinking budget
never cuts in (a budget that ends the reasoning early would overstate a server's speed).

Prefill speed: send one request per prompt length through `--serve` with `max=1` and read `prefill_ms` from the `E`
line (prompts in `/tmp/pf/p{1,4,16,30,64}k.ids` on this machine, or any id file):

    echo "G id=1 max=1 ids=$(cat p16k.ids)" | flock /tmp/minillm-gpu.lock ./jade --serve | grep '^E'

## Window cost

    QWEN4_TBENCH=1 QWEN4_TBENCH_CTX=1000 ./jade --ids $(cut -d, -f1-1200 eval/code.ids) -n 1

The cost of one verify window per width T as a CUDA graph (T=1 ~2.8 ms, T=8 ~5.2 ms). With `QWEN4_TBENCH=4
QWEN4_STAMP=1` the in-graph timeline of one width per kernel group; with `QWEN4_PROF=1` a per-group GPU-time table
without a graph. `QWEN4_TBENCH_CTX=0` uses the prompt itself, prefilled, as the context (long-context window costs).

## Determinism

Every change must keep logits bit-identical across two runs:

    for i in 1 2; do
      QWEN4_LOGITS_OUT=/tmp/l$i.bin flock /tmp/minillm-gpu.lock ./jade --ids @p16k.ids -n 1 --dump
    done
    cmp /tmp/l1.bin /tmp/l2.bin && echo DETERMINISTIC

`--dump` writes the last prompt row's fp32 logits. PPL cannot catch a race: a float-atomic race in the hc step once
moved logits by up to 4.4 while PPL stayed normal. Check the K/V formats too where a change touches attention
(`QWEN4_KV=bf16|int8|q4`).

Output repeatability (the serve path): the same request twice, in one process and in two, must give the same `T`
lines. `bench/run_serve.sh`'s prompts through `--serve` and a diff of the `T` lines does it.

A refactor (no intended change of behaviour) must match the previous build exactly: the same `--dump` md5, the same
`T` lines for the 12 bench prompts and for a long prompt (`QWEN4_MAX_CTX=1048576`, a 512K prompt), the same `ppl.sh`.

## Perplexity

    eval/ppl.sh                       # code / zh / en (~3k tokens each) and the geometric mean
    QWEN4_PPL_PF=1 eval/ppl.sh        # through the batched prefill path
    QWEN4_KV=q4 eval/ppl.sh           # a K/V format

Budget: the mean must stay within +2% of the unmodified weights' 4.830 (≤ 4.92). Today: 4.826–4.836 on the window
path, 4.863 on the prefill path. `QWEN4_PPL_T` sets the window width of the window path.

## Needles and long context

Long-context runs need `QWEN4_MAX_CTX` (the cache is sized at load) and enough patience for the prefill (512K: ~20 s).
A needle test hides facts at 10%, 50% and 90% depth of a long text and asks for them; send it through `--serve` (or
the server) and check the answer. Retrieval passes at 109K, 248K, 500K and 1M. For speed, the `E` line's
`prefill_ms` and `gen_ms` of a 256-token answer after the prompt.

## Drafter acceptance offline

    ./jade --ids @seq.ids --dfeval 1000     # draft at every 3rd position from 1000 on; accepted tokens per pass

Teacher-forces the sequence (prompt plus a greedy continuation), so drafter changes can be compared without running
the target's decode; it matches `tools/reference/dflash_ref.py`.

## Profiling

`nsys` on this machine cannot profile sm_120. Use the engine's own instruments: `QWEN4_PROF=1` (events per kernel
group: decode steps, prefills, TBENCH windows), `QWEN4_STAMP=1` (in-graph timelines), `QWEN4_SKIP=group` (a group's
cost inside the graph), `QWEN4_BENCH=1` (single kernels), `QWEN4_DF_STAMP=1` / `QWEN4_DF_BENCH=1` (the draft
block). docs/ENV.md lists them all.
