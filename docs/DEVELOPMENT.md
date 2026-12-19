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

- Build with `make` (`CUDA=/path` overrides the toolkit, default `/usr/local/cuda-13.4`); objects go to `build/`.
  `make test` runs the server's unit tests (mock engine, no GPU).
- Experiments work in their own copy of the tree, never in the production tree, and hand back a patch against the
  current tree (rebased if main moved on meanwhile).
- Keep a change atomic: one idea, its measurements (before / after, the same session), its quality checks, its limits.
  Remove the losing variant of an A/B before merging; an A/B switch stays only if it is cheap and still useful for
  measuring (docs/ENV.md lists the ones that exist). Dead experiments do not stay in the tree.
- Back up before a risky merge (the tree is not under version control on this machine: `tar czf
  ~/jade-backup/src-$(date +%m%d%H%M).tgz src`).

## Running the engine directly

Users run the server (`./run.sh`), which starts `jade --serve`. For benches and checks the engine also runs on its own,
with a prompt given as token ids (`./jade --help-dev` lists the modes, docs/ENV.md every setting):

    ./jade --ids 248045,846,198 -n 64                       # raw ids in, text out
    ./jade --ids @bench/chat0.ids -n 400 --spec 15 --drafter hybrid
    ./jade --ids @eval/code.ids --ppl                       # perplexity (eval/ppl.sh runs all three texts)

The `.ids` files in `bench/` and `eval/` are pre-tokenized prompts, comma-separated token ids, so that benches and
perplexity runs do not depend on the tokenizer or the chat template. Every GPU command on the reference machine takes
the GPU lock (`flock /tmp/minillm-gpu.lock <cmd>`; docs/BENCHMARKING.md).

## The data directory

`$JADE_DATA` (default `~/jade-data`; `-m DIR` overrides), filled by `tools/download.sh` (which `./setup.sh` runs; it
pins revisions and checks sha256s; `--model glimmer`, `--from DIR`, `--no-vision`, `--check`):

    Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf   the model (unsloth UD-Q4_K_XL, two shards)
    Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf   (shard 2 is the PLE table, kept in pinned RAM)
    requant/                    QWEN4_QUANT cache (routed experts as Q4_K by default; written on first load)
    dflash2/model.safetensors   DFlash2 drafter (RadixArk), the engine default (orig)
    dflash2/model-ft.safetensors   optional: the same, fine-tuned locally on the target's own outputs (ft; not published)
    dflash2/extra_vocab.txt     draft vocabulary supplement (from data/)
    dflash2/qwen4-mtp.txt       the base draft vocabulary list (from data/)
    vision/visual.safetensors   vision tower weights (image input only)
    glimmer/                    Muse Glimmer 1.5 30B (tools/download.sh --model glimmer):
      Muse-Glimmer-1.5-30B-NVFP4/   Meta's NVFP4 checkpoint: model-0000{1..4}-of-00005.safetensors (shard 5, the
                                    quantized vision encoder, is not used), config.json, tokenizer.json, licenses
      dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf   the DFlash-2 drafter
      vision/                   config.json and model.safetensors: the BF16 vision encoder (image input only;
                                tools/fetch_vision.py --model glimmer)

Pin the GGUF revision: unsloth's later commits (2026-12-07, "Official Qwen4 MTP update") rewrote shard 1, and jade is
verified with the earlier one (`85a5118`).

The fine-tuned drafter (`QWEN4_DF_WEIGHTS=ft`) was trained on the target's own greedy outputs over code, chat,
reasoning and pi sessions, and decodes 12.5% faster on held-out pi sessions. The engine's default stays `orig`, so
benches and verification runs compare like for like; the drafter only changes which drafts are proposed, never the
output distribution (greedy output can differ at near-ties).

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
