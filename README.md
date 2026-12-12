# jade

A fast inference engine for **Qwen4-35B-A3B on a single RTX 5090**, optimized for one user at a time (one session,
one request in flight), such as a coding agent. C/CUDA engine, OpenAI-compatible Python server, no framework
underneath. It was built for the pi coding agent.

Every design choice in jade optimizes the latency of one session: decode is a chain of ~500 dependent kernels per
verify pass launched with programmatic dependent launch and replayed as CUDA graphs, speculative decoding with two
drafters (prompt lookup and DFlash2), a batched tensor-core prefill, prefix checkpoints for multi-turn agent sessions,
and context up to 1M tokens. It does not batch requests from different users; see [Limitations](#limitations).

(jade was called minillm while it was being built; see "Rename" below.)

## Highlights

- **Built for latency, not throughput.** A decode step is ~500 dependent kernels; every one is launched with
  programmatic dependent launch and loads its weights before waiting on its predecessor, the whole pass is one CUDA
  graph, and the hottest chains are fused into single launches. Plain decode without speculation runs at 334 tok/s.
- **Verifying 8 tokens costs less than 2 steps.** Persistent int8 tensor-core GEMVs fed by TMA pipelines keep a
  verify window's cost nearly flat in its width (T=1 2.8 ms, T=8 5.2 ms), so speculative decoding pays.
- **Drafting tuned for a coding agent:** prompt lookup for edits that copy their context, a 0.4 ms DFlash2 block
  drafter (4-bit, reduced vocabulary) for the rest, and a window policy that maximizes tokens per millisecond.
  Sampling stays exact. A locally fine-tuned drafter adds 12.5% on pi sessions (not published, see Limitations).
- **Prefill as GEMMs:** expert-grouped MoE with fused SwiGLU, chunked DeltaNet on tensor cores, and two chunk lanes in
  a wavefront: 25k tok/s at 1K tokens, 34–37k tok/s from 4K to 64K.
- **Agent-session aware:** prefix checkpoints restore a conversation's state, and shared-prefix slots bring a new pi
  session's time to first token from 132 ms to 35 ms.
- **Up to 1M tokens** with int8 and Hadamard-rotated 4-bit K/V and a sparse top-512-block indexer; needle retrieval
  passes at 500K and 1M.
- **Repeatable output.** Identical requests give identical output across requests and processes, and every change is
  checked for bit-identical logits; PPL stays within +2% of the unmodified weights.
- **Small and self-contained:** ~10K lines of C/CUDA and a plain-Python server, no framework.

How it works and how it got here: [docs/DESIGN.md](docs/DESIGN.md).

## Measurements

jade's own numbers on the reference machine (RTX 5090, driver 580, CUDA 13.4), measured 2026-12-12 with the scripts
in `bench/` and `eval/`; raw data in [bench/results/](bench/results/). They depend on the prompts, the drafter and
the machine's state (clocks, temperature), so read them as one machine's figures, not as guarantees.

**Decode**, tok/s, speculative (hybrid drafter, the published `orig` DFlash2 weights), greedy, first 400 generated
tokens, 4 prompts per category, prefill excluded (`bench/run_serve.sh`, repeats within ~1 tok/s):

| category | tok/s |
|---|---|
| think (reasoning on) | 612 |
| chat | 507 |
| edit (replies that copy the context) | 1192 |

Without speculation, plain decode runs at 334 tok/s.

**Prefill**, tok/s, cold (no checkpoint reuse), through the serve path, 2 runs averaged:

| prompt | 1K | 4K | 16K | 30K | 64K |
|---|---|---|---|---|---|
| tok/s | 24.9k | 35.0k | 37.2k | 36.1k | 34.5k |

**Time to first token** of a new pi session whose system prompt and tools are already in a shared-prefix slot: 35 ms
(132 ms without the slot).

**Long context**, decode tok/s after a long prompt: 512–517 at 512K (int8 K/V), 490–614 at 1M (4-bit K/V). Needle
retrieval passes at 109K, 248K, 500K and 1M (6/6 at 500K and 1M).

**Quality**: PPL 4.836 on the decode path and 4.863 on the batched prefill path, against 4.830 for the unmodified
weights (geometric mean over code / Chinese / English texts, `eval/ppl.sh`; budget +2%).

Where it started: the first working decode did 213 tok/s and prefill about 1.4k tok/s. See
[docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md) for the steps in between.

## Limitations

jade is specialized on purpose, and the specialization has costs:

- **One request at a time.** The engine serves a single session; concurrent requests queue in the server and run one
  after another. There is no batching across sessions, so total throughput for many users is far below what a
  batching server reaches on the same GPU.
- **One model, one quantization.** Only Qwen4-35B-A3B, as unsloth's UD-Q4_K_XL GGUF at pinned revisions (the later
  revision of shard 1 is not verified). Kernels are written for this model's exact shapes; another model or
  quantization needs new code.
- **One GPU: the RTX 5090.** The kernels target sm_120 (TMA bulk copies, `mma.sync` int8, 99 KB of shared memory a
  block, 170 SMs) and assume its 32 GB. jade does not run on older GPUs, and it uses the whole card.
- **Memory.** About 21 GB of VRAM or more for weights and buffers before the K/V cache, plus host RAM for the 11.5 GB
  PLE table, which stays in pinned (page-locked) memory.
- **Long context trades a little quality for memory.** Past 256K the K/V cache is int8 (to 512K) and Hadamard-rotated
  4-bit beyond; this costs some precision against bf16 K/V (PPL on the short eval texts with the format forced: bf16
  4.826, int8 4.860, 4-bit 4.855; needle retrieval at 500K and 1M still 6/6). At 1M tokens VRAM is tight.
- **Repeatable, but not invariant.** Greedy output repeats exactly for identical requests, but the verify window
  width changes floating-point rounding, so a different drafter checkpoint (`orig` vs `ft`) or window policy can flip
  a token at a near-tie and change the continuation from there.
- **Slightly above the unmodified model's PPL:** 4.836 (decode path) and 4.863 (prefill path) against 4.830: the
  cost of int8 activations and of the routed experts' Q4_K copies.
- **Image input is optional** and runs the vision tower with torch on a second GPU (an RTX 3090) in the reference
  setup.
- **The fine-tuned drafter is not published.** The production setting (`QWEN4_DF_WEIGHTS=ft`) needs weights trained
  locally. The public RadixArk checkpoint works, and is what the measurements above use; the fine-tuned one decodes
  ~12.5% faster on pi sessions.
- **No authentication.** The server has no API keys or access control; it is meant for localhost.
- **Linux and CUDA 13.x only.**
- **Experimental, single maintainer.** Built in a few days for one machine and one workload; expect rough edges and
  breaking changes.

## Quick start

Requirements: an RTX 5090 (sm_120) with driver 580+, CUDA 13.4 at `/usr/local/cuda-13.4`, gcc with OpenMP, ample
RAM (the 11.5 GB PLE table lives in pinned host memory; this machine has 123 GB), Python 3.12 with `tokenizers` and `jinja2` (plus `torch`
and `Pillow` for image input).

    make                                   # builds ./jade (and the ./qwen4 compatibility symlink)
    tools/download.sh                      # weights into ~/jade-data (JADE_DATA), pinned revisions, sha256-checked
    export JADE_DATA=~/jade-data           # the default; the data directory layout is below
    ./jade --ids 248045,846,198 -n 64      # raw ids in, text out
    ./jade --ids @prompt.ids -n 400 --spec 15 --drafter hybrid
    server/run.sh                          # OpenAI-compatible server on 127.0.0.1:8088 (JADE_PORT)
    make test                              # server unit tests (no GPU)

Every GPU command on this machine takes the one GPU lock: `flock /tmp/minillm-gpu.lock <cmd>` (the bench and eval
scripts take it themselves). See [docs/BENCHMARKING.md](docs/BENCHMARKING.md).

### Weights

`tools/download.sh` fetches everything from Hugging Face at the revisions jade was verified with and checks each file's
sha256 (resumable; `--from DIR` reuses an existing data directory by hard links, `--no-vision` skips the tower,
`--check` only verifies):

| file | source | size |
|---|---|---|
| the model, two GGUF shards | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), `UD-Q4_K_XL/`, revision `85a5118` | 24.7 + 11.5 GB |
| DFlash2 drafter | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), revision `162f0a5` | 0.8 GB |
| vision tower | the `model.visual.*` tensors of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), revision `c93e56b`, cut out by range requests (`tools/fetch_vision.py`) | 0.9 GB |
| draft vocabulary lists | shipped in `data/dflash2/` (a base list under MIT, see NOTICE; our supplement) | 0.9 MB |
| fine-tuned drafter `model-ft.safetensors` | trained locally, not published: copy it with `--from` | 0.8 GB |

Pin the GGUF revision: unsloth's later commits (2026-12-07, "Official Qwen4 MTP update") rewrote shard 1, and jade is
verified with the earlier one. The engine writes the routed experts' Q4_K copies (`requant/`, ~11 GB) at its first
load. The tokenizer, chat template and HF config ship in `ref/`.

Data directory (`$JADE_DATA`, default `~/jade-data`; `-m DIR` overrides):

    Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf   the model (unsloth UD-Q4_K_XL, two shards)
    Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf   (shard 2 is the PLE table, kept in pinned RAM)
    requant/                    QWEN4_QUANT cache (routed experts as Q4_K by default; written on first load)
    dflash2/model.safetensors   DFlash2 drafter (RadixArk), the engine default
    dflash2/model-ft.safetensors   the same, fine-tuned on the target's own outputs (production, below)
    dflash2/extra_vocab.txt     draft vocabulary supplement
    dflash2/qwen4-mtp.txt       the base draft vocabulary list (from data/)
    vision/visual.safetensors   vision tower weights (image input only)

## Deployment and pi

Production runs as the systemd unit [deploy/jade.service](deploy/jade.service): the server on `:8087` with model id
`Qwen4-35B-A3B`, image input on (the vision tower on the 3090), the engine on the 5090. It holds the GPU lock for its
whole life, so benches queue behind it; stop it before measuring. Add any other service that uses the GPU to its
`Conflicts=` line.

The unit is a template (`@USER@`, `@HOME@`); install it with

    sed -e "s|@USER@|$USER|g" -e "s|@HOME@|$HOME|g" deploy/jade.service | sudo tee /etc/systemd/system/jade.service
    sudo systemctl daemon-reload && sudo systemctl enable --now jade

The unit sets **`QWEN4_DF_WEIGHTS=ft`** (the fine-tuned checkpoint is trained locally and not published; without
`<data>/dflash2/model-ft.safetensors`, remove that line and the engine uses `orig`): the DFlash2 drafter fine-tuned on the target's own greedy outputs over code,
chat, reasoning and pi sessions. It decodes 12.5% faster on held-out pi sessions. The engine's default stays `orig`
(RadixArk's checkpoint), so benches and the verification runs compare like for like; the drafter only changes which
drafts are proposed, never the output distribution (though greedy output can differ at near-ties, see Limitations).

pi needs no change: its default provider `qwen4-5090` already points at `http://127.0.0.1:8087/v1` with model id
`Qwen4-35B-A3B`, and the server speaks everything pi sends (`max_tokens`, `reasoning_effort`, tool calls,
`stream_options.include_usage`, replayed `reasoning_content`, images). Metrics are at `GET /metrics` (`jade_*`), with
a Grafana dashboard in [deploy/grafana-jade.json](deploy/grafana-jade.json).

## Layout

    src/          the engine: host modules (jade.h lists them) and CUDA kernels
    server/       the OpenAI-compatible HTTP server (Python): chat template, tool calls, reasoning, vision, metrics
    bench/        decode benches (run.sh, run_serve.sh), openai_api.py (any OpenAI-compatible endpoint), results/
    eval/         ppl.sh and its three texts
    tools/        download.sh and fetch_vision.py (weights); reference/: the Python reference implementation
                  (model.py, DFlash2 reference) used to validate the engine
    data/         small data files download.sh installs (draft vocabulary lists)
    ref/          the checkpoint's HF config, tokenizer and chat template; samples/: example server responses
    deploy/       jade.service, Grafana dashboard, scrape config
    docs/         DESIGN, ARCHITECTURE, VISION, ENV, BENCHMARKING, DEVELOPMENT, OPTIMIZATIONS, serve-protocol, drafters-spec

## Docs

- [docs/DESIGN.md](docs/DESIGN.md): the design ideas, the day-by-day record, what did not work, limitations.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): the model, the decode window path, speculative decoding, prefill,
  long context, serve, the server.
- [docs/ENV.md](docs/ENV.md): every environment variable and flag.
- [docs/BENCHMARKING.md](docs/BENCHMARKING.md): benches, determinism checks, PPL, needles, the GPU lock.
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): the rules every change follows.
- [docs/VISION.md](docs/VISION.md): image input: the vision encoder's configuration, parameters and data path.
- [docs/serve-protocol.md](docs/serve-protocol.md): the engine's stdin/stdout protocol.
- [docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md): the optimizations that got here, with numbers.

## Rename

Since the rename from minillm: the binary is `jade` (`qwen4` remains as a symlink), the data directory defaults to
`~/jade-data` (`JADE_DATA`), the server's settings are `JADE_*` and its metrics `jade_*`. The server still accepts
the old `MINILLM_*` names for one release, with a warning in its log; they will be removed in the next one. The
engine's `QWEN4_*` variables keep their names: they describe the model, not the project.
