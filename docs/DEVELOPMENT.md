# Development rules

jade is measured, not guessed. A change lands when it is faster (or adds a feature) without moving anything else, and
the evidence is in the change's report.

## The rules

1. **Bit-identical determinism on every change.** Two runs of the same input give the same logits bit for bit
   (`--dump`, then `cmp` or md5; docs/BENCHMARKING.md). A change that is meant to keep behaviour (a refactor, a
   faster kernel computing the same sums in the same order) must also give the same logits and the same generated
   ids as the build before it. A change that is meant to change numerics (a new reduction order, a new kernel path)
   says so and passes the PPL budget instead. Never reduce floats across CTAs with atomics into an output: write
   partials to their own slots and sum them in a fixed order.
2. **Output repeats per request.** Nothing that decides the window sequence may depend on timing or on earlier
   requests: the draft policy's cost table is fixed and the policy, the n-gram index and the draft vocabulary restart
   with every request. A checkpoint is restored only onto K/V computed with the same prefill cuts.
3. **The PPL budget.** `eval/ppl.sh` mean ≤ 4.92 (+2% over the unmodified weights' 4.830). Check both paths
   (`QWEN4_PPL_PF=1`) and the K/V format a change touches.
4. **One GPU lock.** Every GPU command runs under `flock /tmp/minillm-gpu.lock`, with a `timeout`, one measurement at a
   time. Never start or stop services from an experiment; the production service holds the lock while it runs.
5. **Measure in the same session.** Speed claims compare before and after back to back on the same prompts with the
   same yardstick (`bench/run_serve.sh` / `bench/run.sh`; `bench/openai_api.py` for an HTTP endpoint). Numbers from
   different sessions are not comparable: noise is ±5% between sessions.
6. **Decode speed must not regress.** Run `bench/run_serve.sh` before and after; prefill changes also run the prefill
   lengths 1K .. 64K.

## Workflow

- Build with `make`; objects go to `build/`. `make test` runs the server's unit tests (mock engine, no GPU).
- Experiments work in their own copy of the tree, never in the production tree, and hand back a patch against the
  current tree (rebased if main moved on meanwhile).
- Keep a change atomic: one idea, its measurements (before / after, the same session), its quality checks, its limits.
  Remove the losing variant of an A/B before merging; an A/B switch stays only if it is cheap and still useful for
  measuring (docs/ENV.md lists the ones that exist). Dead experiments do not stay in the tree.
- Back up before a risky merge (the tree is not under version control on this machine: `tar czf
  ~/jade-backup/src-$(date +%m%d%H%M).tgz src`).

## Code style

- C11 (gnu11) for the host, C++17 CUDA for kernels, 4-space indent, lines up to ~140 columns, the formatting of the
  surrounding code.
- Comments in English, at the density of the existing code: every kernel says what it computes, its grid, and why it
  is shaped that way; every non-obvious decision (a PDL exception, a fixed order, a buffer alias, a measured constant)
  says why, with the measurement when there is one. Don't narrate what the code plainly does.
- Engine settings are `QWEN4_*` environment variables read once (a `static` cache); server settings go through
  `server/config.py` (`JADE_*`). Document every new one in docs/ENV.md.
- Host modules share types through `src/jade.h`; anything used by one module only stays `static` in it.
- Kernels are issued through `P("group", ...)` in the forward so that PROF / STAMP / SKIP / SYNC see them.

## Adding a kernel

1. Write it next to the kernels of its stage (`kernels.cu`: decode window; `prefill_kernels.cu`; `drafter_kernels.cu`).
2. Launch it with `launch()` / `launch_smem()` (PDL and the shared carveout), start it with `PDL_ENTRY()` or with
   `griddepcontrol.launch_dependents` / independent loads / `griddepcontrol.wait` if it can preload.
3. Measure the window with `QWEN4_TBENCH` and `QWEN4_STAMP` before and after, then the decode bench.
4. Check determinism, the reference build's ids (if no change is intended) or PPL (if it is).
