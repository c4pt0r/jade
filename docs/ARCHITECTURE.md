# jade architecture

(The reasoning behind these choices, and their history, is in DESIGN.md.)

jade serves one session at a time on one RTX 5090. Everything below follows from that: at batch 1 the GPU is never
short of bandwidth or FLOPs for a decode step, it is short of *time between dependent kernels*. The engine is built to
shorten that chain, to verify several drafted tokens for the price of one step, and to keep a long agent session's
state so that each turn only reads its new tokens.

    pi ──HTTP──> server/ (Python: template, tokenizer, tool calls, vision) ──stdin/stdout──> jade --serve (C/CUDA)

## 1. The model

Qwen4-35B-A3B (GGUF architecture `qwen4exp`), unsloth UD-Q4_K_XL quantization, two shards (shard 2 is the 11.5 GB
PLE table).

- Hidden size 2048, vocabulary 248320, 40 layers: 30 Gated DeltaNet layers and 10 attention layers (the GGUF's
  `recurrent_layers` mask).
- **Hyper-connections**: the residual is 4 streams of 2048 (`h`, 8192 floats a token). Each sub-block reads
  `x = hc_read(h)` (an RMS norm, a down projection to 260 = rank 256 + 4 inject logits, an up projection, a sigmoid mix
  of the 4 streams) and writes back `h += inject * y`.
- **Gated DeltaNet** (recurrent): in-projection to q, k, v, z, beta, alpha (12352 columns), a 4-tap causal conv, L2
  norms, the gated delta rule on a 128 x 128 state per value head (32 heads, 16 key heads), a gated RMSNorm, the
  out-projection.
- **Attention**: 16 query heads, 2 K/V heads, head dim 256, an output gate, partial RoPE (64 of 256 dims, theta 1e7).
  A lightning indexer (QSA) scores 4-token key blocks; past 2051 tokens each query attends only to its top 512 blocks
  (2048 tokens).
- **MoE**: 256 routed experts, top 8, intermediate 512, plus a shared expert with a sigmoid gate.
- **PLE** (layer 1 only): an n-gram embedding of the last 1..3 tokens, gathered from the table in pinned host memory
  over PCIe, gated against `h` and passed through a dilated causal conv.
- Output: a final hyper-connection read, then the Q6_K LM head.

Weights stay in their GGUF formats, repacked at load into the layouts the kernels read (`src/model.c`): Q8_0 and Q6_K
as aligned planes, matrices that share an input stacked into one (q/gate/k/v; DeltaNet's qkvz with beta/alpha; each
expert's gate and up; the router with the shared expert's gate row). Defaults (`QWEN4_QUANT="exp=q4k,rt=q8"`): routed
experts requantized to Q4_K once (cached in `<data>/requant/`) and the router in Q8_0. Activations are int8 with a
scale per 32 columns (`QX`), quantized once by the kernel that produces them and shared by every consumer.

The Python reference in `tools/reference/` (`model.py`) is the fp32 ground truth the engine was validated against (3e-7
at layer 0; identical greedy text).

## 2. The decode window (src/forward.c, src/kernels.cu)

Every forward processes a **window** of T ≤ 16 rows: the pending token plus up to 15 drafted tokens. A window does not
write recurrent state: the DeltaNet kernel reads the committed state and leaves a per-row record, the conv histories
are untouched, and attention / indexer K/V rows are written at their positions (positional, so a rejected row's K/V is
simply overwritten later). `commit()` then replays the kept rows into the DeltaNet states and conv histories
(`k_commit`, two launches for the whole model) and advances `pos`.

A window is ~500 kernels. What makes it fast:

- **PDL everywhere.** Each kernel triggers its successor's launch first, loads what does not depend on its predecessor
  (weights; static plans), then waits. A PDL boundary in a graph costs ~0.5 µs, so a megakernel would not pay.
- **CUDA graphs.** One graph per (T, indexer grid); the host launches one graph per pass. The indexer grid is rounded
  up to 1024 tokens of context so a graph stays valid for many steps.
- **Fused launches.** One hyper-connection step is one kernel (`k_hc_step`: down items and up items in one grid, the
  up items preloading their weights before spinning on the down items); router GEMV and routing in one launch (the
  last CTA routes); shared expert and routed experts in one launch each for gate/up and down.
- **Tensor cores for verify widths.** `gemv_mmp_k`, `moe_gu_mmp_k`, `moe_dn_mmp_k`: persistent kernels where one warp
  streams 8-row weight tiles into shared memory with TMA bulk copies (mbarrier-tracked stages) and the others run
  `mma.sync` int8. The cost of a window grows slowly with T: about 2.8 ms at T=1, 3.3 at T=2, 4.0 at T=4, 5.2 at T=8.
  Narrow windows use dp4a kernels (`gemv_k`, `moe_small_k` for T ≤ 4).
- **Attention** (`attn2_k`): flash-decoding with K/V tiles staged once for all rows of the window; the split count
  adapts to the context on the device. Launched without PDL for T ≥ 2 (its large-shared-memory blocks would otherwise
  sit on the SMs early and slow the kernels before it).
- **Sampling** (`k_sample`): per row, greedy or temperature / top-k / top-p via a radix select over the vocabulary; the
  uniform is drawn from (seed, absolute position), which is what makes speculative sampling exact (below).

## 3. Speculative decoding (src/forward.c, src/policy.c, src/drafter.c)

A pass: commit the rows kept by the previous pass, verify a window of `1 + k` rows, compute the drafter's context K/V
of those rows, all in one graph (`pass_graph`). Drafts are accepted while they equal the target's own token for that
row; the first mismatch is replaced by the target's token, so a pass always yields at least one token. Because the
target's token at a position is drawn with a uniform that depends only on (seed, position), a re-verified position
draws the same token, and the loop samples exactly from the target distribution, greedy or not.

**Drafters** (`--drafter hybrid`, the serve default):

- **Prompt lookup** (`policy.c`, `ng_*`): the token history indexed by trigram; the draft is the continuation of the
  earlier occurrence that agrees longest further back. Coding agents repeat their context (file contents, edits, tool
  arguments), so this alone gives long accepted runs on edits.
- **DFlash2** (`drafter.c`, kernels in `drafter_kernels.cu`, spec in `docs/drafters-spec.md`): a 5-layer block drafter
  fed by the target's hc reads of layers 20, 24, 28, 32, 36 ("taps"). One draft = one graph: the pending token and 7
  mask tokens through the drafter (its MLPs in 4-bit `QT_Q4D`, the rest Q8_0), the target's head on a reduced draft
  vocabulary (a base frequency list + a local supplement + the prompt's tokens + every later anchor, with 4096 spare
  rows so tokens join without recapturing), top 16 per slot, and a learned selector that picks a path and a
  confidence per token. ~0.4 ms a draft.
- Hybrid rule: a lookup match of 8+ tokens is verified as is; otherwise DFlash2 drafts.

**Window policy** (a technique also used by other engines): choose the number of drafts that maximizes expected tokens per
millisecond, `(1 + Σ_i Π_{j≤i} p_j) / cost(1 + i)`. `cost(t)` is a fixed table of measured verify costs; `p` comes from
the drafter's confidence, calibrated online per bin, or for lookup drafts from per-match-length buckets.

**Repeatability.** The window width changes the kernel path and so the rounding of a row; near a tie that can flip a
token. So nothing that chooses windows may depend on timing or on earlier requests: the cost table is fixed
(`QWEN4_POL_LEARN=1` turns learning back on, for experiments), the policy is reset per request, and the draft
vocabulary goes back to its loaded state per request (`df_vocab_reset`, then one batched `df_add_tokens` of the
prompt). Greedy and seeded output then repeats exactly across requests and processes.

## 4. Prefill (src/prefill.c, src/prefill_kernels.cu)

Prompts longer than 16 tokens go through the batched path: chunks of up to 8192 tokens, every state written once (no
verify, no replay).

- **GEMMs** on int8 tensor cores (`mma m16n8k32`) over the GGUF codes; the dense Q8_0 matrices are rescaled at load to
  one scale per row, so their products accumulate the whole K in int32 (as other engines' int8 GEMMs do). BF16 matrices (PLE, the
  indexer projections) use bf16 tensor cores with x split into hi / lo bf16 planes.
- **MoE grouped by expert**: token rows sorted per expert into one tile list; gate/up with SwiGLU and the int8
  quantization of the hidden rows in the epilogue; down to bf16 rows.
- **DeltaNet chunked**: conv, norms and gates for the whole chunk, then the delta rule in 64-token blocks in WY form on
  fp16 tensor cores with the state in fp32 (16K: 141 → 47 ms).
- **Attention**: FlashAttention-style with the QSA selection as block-sparse tiles; the indexer's scores on tensor
  cores, top-512 per query.
- **Two lanes**: chunks alternate between two streams; chunk c+1's layer l waits only for chunk c's layer l, so
  latency-bound layers of one chunk overlap the GEMMs of the other (a wavefront). Every kernel computes what it would
  alone, so lanes change timing, not values. Buffers alias wherever lifetimes allow, which is what fits two
  8192-token lanes; the residual is fp16 between hc steps.
- The drafter's context is computed only for the last `DF_WIN` (2048) positions of the prompt, the only ones a draft
  can attend to.
- The prefill's rounding depends on where chunks start and end ("cuts"); prefix checkpoints record them (section 6).

`QWEN4_PREFILL=0` takes prompts through 16-row windows instead (the old path, 1.4k tok/s).

## 5. Long context

`QWEN4_MAX_CTX` (default 262144, at most 2047 × 1024) sizes every cache at load; nothing is allocated per request.

- **K/V formats** (`kernels.h`), chosen by the context limit so that weights, caches and both prefill lanes fit in
  32 GB: bf16 up to 256K; int8 with an fp16 scale per 64 values up to 512K; 4-bit beyond, with K and V rotated by a
  256-point Hadamard transform before quantization (q is rotated alike and the attention output rotated back), which
  spreads outliers so a scale per 32 holds. `QWEN4_KV` overrides. Codes are converted to fp16 / bf16 by byte permutes
  in the attention kernels.
- **Indexer**: block keys (`bkc`, one bf16 row per 4 tokens) for the whole context, plus a 64-row ring of raw keys for
  the open block. Scores on tensor cores; the top-512 selection runs on thread-block clusters (16 ranks past 256K).
  Selection bitmaps are `max_ctx / 128` words a row.
- **Drafter K/V** is a ring of 16384 positions; drafts read only the last 2048.
- **Prefill** past 512K uses 4096-token chunks (two lanes still fit beside the 4-bit caches), and past ~376K the
  indexer and attention take sub-batches of 2046 rows so the bitmaps fit.
- A block-index overflow past 256K (16-bit index) was found by needle tests and fixed; needles pass 6/6 at 500K and 1M.

## 6. Serve (src/serve.c, docs/serve-protocol.md)

`jade --serve` keeps the model loaded and speaks protocol v1 on stdin / stdout: `G` requests with sampling, stop ids,
shared-prefix positions and images; `T` lines per verify pass; `E` lines with timings; `C` cancels. Requests run one
at a time; lines that arrive meanwhile are read between verify passes, so a cancel takes effect within one pass.

**Prefix checkpoints.** After every prefill the recurrent state (DeltaNet states, conv histories, the PLE conv rows,
the indexer key rings) is copied into a checkpoint slot together with its tokens. Attention and indexer K/V are
positional and stay in the cache. A new prompt restores the longest checkpoint that

1. is a proper prefix of the prompt,
2. is still what the K/V cache holds below its position (`kv[0, n)` equals the checkpoint's tokens: no other prompt
   has written over them since),
3. was computed with the same prefill cuts as those K/V rows (`kv_at`: a hash chain of the cut positions; the
   prefill's rounding depends on them),
4. has the same images, by content hash,

and prefills only the rest. The checkpoint after the prompt is joined by one after the reply (prompt + emitted tokens:
the last pass's rows are committed once the reply ends), so the next turn of a conversation, which sends the reply back,
prefills only its new message. For condition 3 the reply counts as a cut of its own that no prefill makes: its state
and K/V come from decode windows, so such a turn repeats when the session is replayed, not when its prompt is
prefilled whole (`QWEN4_NOPOSTCK=1` turns it off, for bit-identity checks against a fresh engine). 4 conversation slots
(LRU; a request that reused a slot writes back into it; the post-reply checkpoint goes to another one) and 3
shared-prefix slots: the server names the end of the system prompt and tools (`ck=`), the engine stops the prefill
there and saves a prefix checkpoint that also keeps the drafter's K/V of the 2048 positions below it. A new pi session
then prefills only its own message (first-turn TTFT 132 → 35 ms) and drafts exactly as a cold start would.

Per request the draft policy and the draft vocabulary start afresh, so an identical request gives identical output.

## 7. Server (server/)

Plain Python (stdlib HTTP server, `tokenizers`, `jinja2`; `torch` for vision). `server/README.md` has the API.

- `chat.py`: renders messages with the official chat template, tokenizes by the segments of Qwen's own encoder so the
  ids match `apply_chat_template(tokenize=True)`, keeps control-token text in messages as text, keeps prompts
  byte-stable across turns so checkpoints hit, names the shared-prefix positions.
- `qwen4_text.py`: incremental detokenization; `<think>`, `</think>`, `<tool_call>` read by token id; tool calls parsed
  by the tools' schemas.
- `engine.py`: one child process (`JADE_ENGINE_CMD`), a FIFO of requests, cancel on client disconnect or stop string,
  restart with backoff if the engine dies.
- `vision.py`: the Qwen4 vision tower in PyTorch, optional, on a second GPU if there is one, else the CPU; its rows go to the engine in an image file
  (docs/VISION.md has its configuration and parameters).
- `metrics.py`: Prometheus text at `GET /metrics` (`jade_*`).
- `config.py`: settings from `JADE_*`, with `MINILLM_*` accepted as deprecated fallbacks.

## Source map

| file | role |
|---|---|
| `src/jade.h` | shared types (Model, Layer, Drafter, Img, Ngram, Policy), module interfaces, the `P()` instrumentation macro |
| `src/model.c` | GGUF load, repacking, requantization, K/V and activation buffers, detokenization |
| `src/forward.c` | `forward`, `commit`, `step`, `pass_graph` |
| `src/image.c` | image rows into the prompt, M-RoPE table rows |
| `src/prefill.c` | batched prefill driver (lanes, chunks, logits of chunk rows) |
| `src/drafter.c` | DFlash2 load, draft vocabulary, context K/V, the draft graph |
| `src/policy.c` | prompt-lookup drafter, draft-window policy |
| `src/serve.c` | the serve loop, checkpoints, cancel |
| `src/prof.c`, `src/tools.c` | profiling, kernel benches, TBENCH, CHECK, `--ppl`, `--dfeval` |
| `src/main.c` | command line, CLI generation loops |
| `src/kernels.cu` | decode-window kernels |
| `src/prefill_kernels.cu` | prefill kernels |
| `src/drafter_kernels.cu` | DFlash2 kernels |
| `src/gguf.c`, `src/safet.c`, `src/requant.c` | GGUF and safetensors readers, CPU (de)quantization |
