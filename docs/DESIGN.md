# Design: how jade gets its speed

jade went from a first correct decode at 213 tok/s to 612 / 507 / 1192 tok/s (think / chat / edit) and 25–37k tok/s
prefill in three days (2026-12-10 to 2026-12-12). This document explains the ideas behind that, in the order they
mattered, then the day-by-day record of what was built, what it bought, and what was tried and dropped, and ends with
the limitations that follow from the design. docs/ARCHITECTURE.md describes the result; docs/OPTIMIZATIONS.md is the
one-page summary with the numbers.

## The problem, stated precisely

One user (the pi coding agent), one session at a time, one RTX 5090, one model (Qwen4-35B-A3B, ~3B active parameters
a token). pi's traffic is long system prompts that repeat across sessions, long multi-turn conversations whose prompt
grows by a few hundred tokens a turn, and replies that are often code edits copying text from the context.

At batch 1 a decode step reads about 3.2 GB of weights; the 5090's bandwidth puts the floor for these GGUF weights near
470 steps a second (weight bytes per step over the card's measured bandwidth). The first engine did 213. The gap is
not bandwidth: a step is a chain of ~500 dependent kernels, and each one's launch, ramp-up and tail cost microseconds
the memory system spends idle. Requantizing dense weights to fewer bits gave no speed at all, which settled it: **decode is latency-bound**,
and every design decision below follows from taking that seriously. (Speculative decoding is what takes jade past
that floor: section 2-3.)

## 1. Make the dependent chain short and dense

- **Programmatic dependent launch on every kernel.** A kernel first lets its successor launch
  (`griddepcontrol.launch_dependents`), then loads everything that does not depend on its predecessor (weights,
  static routing plans, the shared expert's tiles), and only then waits (`griddepcontrol.wait`). The next kernel's
  blocks are resident and its weights are in flight while the current one drains. A PDL boundary inside a CUDA graph
  measured 0.48 µs, cheaper than a grid-wide barrier (1.0 µs), so a megakernel would not beat a well-fed PDL chain;
  jade never built one.
- **One graph per pass.** The whole verify pass (commit of the previous pass, the forward, the drafter's context) is
  one CUDA graph per window width, captured before the clock starts; the host does one launch and one copy-back per
  pass. The indexer's grid is rounded so a graph stays valid as the context grows.
- **Fewer, fatter kernels where the chain is long.** The hyper-connection step (norm, down projection, up projection,
  sigmoid mix of 4 streams) became one launch whose "up" CTAs load their weights and then wait on the "down" CTAs of
  the same grid; router GEMV and routing became one launch (the last CTA routes); shared and routed experts share one
  launch per projection. Plain decode went 277 → 334 tok/s without speculation.
- **The same shared-memory carveout for every launch,** so no SM drains to reconfigure between kernels.
- **One exception, measured:** the attention kernel is launched without PDL for windows of 2+ rows: its blocks need a
  lot of shared memory, and launched early they sat on the SMs and slowed the kernels before them by 70–90 µs a window.

## 2. Make verifying many tokens cost little more than one

Speculative decoding pays when a verify window of T rows costs far less than T steps. At batch 1 a GEMV reads each
weight once for all T rows, so in principle the extra rows are free; in practice the dp4a kernels became
compute-bound by T=8 (2.1x the cost of T=1).

- **Tensor cores for verify widths.** Persistent int8 `mma.sync` GEMVs (`gemv_mmp_k`; `moe_gu_mmp_k` and
  `moe_dn_mmp_k` for the experts): one warp streams 8-row weight tiles into shared memory with TMA bulk copies tracked
  by mbarriers, several stages ahead, while the other warps multiply. Window cost now: T=1 2.8 ms, T=2 3.3, T=4 4.0,
  T=8 5.2 (T=8 was 6.9 before).
- **int8 activations everywhere,** quantized once by the kernel that produces them (the norms, the DeltaNet window,
  the attention merge) and shared by all consumers, so no GEMV pays for quantization.
- **A window never writes recurrent state.** DeltaNet and conv states are read-only in a verify window; each row leaves
  a record and the next pass's commit replays only the kept rows. Rejected drafts cost nothing to undo.

## 3. Draft the way a coding agent writes

- **Two drafters, picked per pass.** Prompt lookup (the continuation of the longest earlier match of the last tokens)
  is nearly free and very good when the reply copies the context, which edits do (1153–1192 tok/s on the edit
  prompts). Otherwise DFlash2, a 5-layer block drafter fed by five of the target's hidden states, proposes 7 tokens
  with a confidence each.
- **A cheap drafter.** Its MLPs run in 4 bits (`QT_Q4D`), its head scores only a draft vocabulary (~40K frequent
  tokens + the prompt's tokens + anchors as they appear, with spare rows so the graph is never recaptured), and its
  context K/V is computed only for the last 2048 positions it can attend to. Draft cost 1.1 → 0.40 ms.
- **A window policy that maximizes tokens per millisecond** (a technique also used by other engines): expected
  accepted tokens from calibrated confidences (or per-match-length rates for lookup drafts), divided by the measured
  cost of that window width. Wide windows are used only when the drafts are likely to land.
- **A drafter trained for this target.** The fine-tuned checkpoint (trained on the target's own greedy outputs over
  code, chat, reasoning and pi sessions, with the taps exactly as jade computes them) decodes 12.5% faster on held-out
  pi sessions; production runs it.

The result is roughly 3 tokens per pass at about 5 ms a pass, against 1 token per ~2.8 ms without speculation.

## 4. Turn prefill into GEMMs

The first prefill ran prompts through the decode windows, 16 tokens at a time: 1.4k tok/s. The batched path does
34–37k tok/s.

- **Every matmul is a tensor-core GEMM over a chunk of up to 8192 tokens,** with dense Q8_0 weights rescaled at load
  to one scale a row so the whole K accumulates in int32 (no per-block float epilogue).
- **MoE grouped by expert:** token rows sorted per expert into one tile list; SwiGLU and the int8 quantization of the
  hidden rows done in the gate/up GEMM's epilogue, so no fp32 intermediate goes back to memory.
- **DeltaNet chunked:** the gated delta rule in 64-token blocks in WY form on fp16 tensor cores (16K prompt:
  141 → 47 ms).
- **Two lanes in a wavefront:** consecutive chunks on two streams, chunk c+1's layer l waiting only for chunk c's
  layer l, so the latency-bound layers of one chunk fill the gaps of the other's GEMMs (16K: 530 → 440 ms). Buffers
  alias wherever lifetimes allow, which is what made two 8192-token lanes fit; the residual is fp16 between layers.
- **Nothing lazy on the critical path:** all CUDA modules load eagerly at start (a lazy load at first use stalled a
  30K prefill by ~18 ms).

## 5. Never read the same prompt twice

An agent session re-sends its whole conversation every turn, and every session starts with the same ~4K-token system
prompt and tools.

- **Prefix checkpoints.** After every prefill the recurrent state (DeltaNet states, conv rows, indexer key rings) is
  saved with its tokens; attention K/V stays in the cache, positional. The next turn restores the checkpoint and
  prefills only the new tokens. A second checkpoint after the reply covers the generated tokens too, which the next
  turn sends back as part of its prompt: it prefills only the new message (a 2K-token reply: turn-2 TTFT ~70 → ~14 ms).
  That state comes from decode windows, so such a turn is reproduced by replaying the session, not by a fresh prefill.
- **Shared-prefix slots.** The server tells the engine where the system prompt and tools end (`ck=`); the engine
  stops the prefill there and keeps that state in slots of its own, with the drafter's context. A new pi session's
  first turn: 132 → 35 ms to first token.
- **Byte-stable prompts.** The server renders history from the same bytes every turn (tool order kept, reasoning
  replayed identically), so the prompt really is an extension of the previous one and checkpoints hit.

## 6. Specialize everything

jade serves one model on one GPU for one user, and uses that:

- Every shape is known at load: all buffers are allocated once, all window graphs captured once, no allocator and no
  scheduler run per request.
- Kernels are written for this model's exact dimensions (2048 hidden, 4 hyper-connection streams, 256 experts of 512,
  head dim 256, 128 x 128 DeltaNet states) and this GPU (sm_120, 170 SMs, 99 KB of shared memory a block).
- The 11.5 GB PLE table stays in pinned host memory and is read over PCIe: a token reads only a few of its rows, and
  keeping it off the GPU leaves room for the caches.
- Long context fits by format, not by paging: bf16 K/V to 256K, int8 to 512K, Hadamard-rotated 4-bit beyond, the
  QSA indexer reading only the top 512 blocks per query. At 1M tokens jade decodes at 490–614 tok/s.

## 7. Measure honestly

- **Bit-identical logits on every merge.** This rule found a float-atomic race in the fused hc step that moved logits
  by up to 4.4 while PPL, an average, looked fine. Cross-CTA sums now go through slots added in a fixed order.
- **Repeatable output.** The window width changes rounding, so anything that picks windows must not depend on timing
  or history: the policy's cost table is fixed and everything resets per request. Identical requests give identical
  output, which also makes benches repeat within ~1 tok/s.
- **A quality budget:** PPL within +2% of the unmodified weights (4.836 / 4.830 today).
- **Same-session comparisons only,** before and after a change on the same prompts with the same yardstick: numbers
  from different sessions move by several percent with clocks and temperature.
- **One GPU lock** so parallel experiments never measured each other.

## The three days

### 2026-12-10: a correct engine, then latency
- C/CUDA engine matching the fp32 reference (3e-7 at layer 0, identical greedy text); PDL and a CUDA graph: **213
  tok/s**.
- int8 activations with dp4a, quantization fused into producers: 232 tok/s; verify window T=8 from 3.47x to 2.09x of
  T=1.
- Fusion round, graph recapture bug in indexed mode fixed, indexer selection overflow past 2051 tokens fixed: 277.
- 306–314 tok/s plain; prompt-lookup speculation 878 tok/s on edits. Requantization infrastructure built and shown to
  buy no speed: the latency-bound diagnosis.
- DFlash2 drafter in C with an offline acceptance tool matching the Python reference; hybrid drafting.
- Cost-aware draft-window policy: think 499 / chat 413 / edit 1039.

### 2026-12-11: decode kernels, then production
- Draft vocabulary, tensor-core int8 GEMV, routed experts as Q4_K by default (PPL 4.850 vs 4.830).
- One-launch hc step: plain decode 334 tok/s without speculation.
- Four parallel experiments on separate copies (one GPU lock): persistent TMA + mma GEMV, 4-bit drafter GEMV (draft
  0.65 → 0.40 ms), the hc step with a fixed item per CTA; then the tensor-core MoE kernels. Bench think ~630–650 /
  chat ~495 / edit ~1220 (before the repeatability work below).
- Production: serve protocol v1 with sampling and exact speculative sampling, prefix checkpoints, cancel; the
  OpenAI-compatible server (tool calls, reasoning, queue, auto-restart) as a systemd service on pi's port; 256K
  context (block-key cache, cluster top-512 selection, drafter K/V ring; needles at 109K and 248K); the batched
  prefill (25–32k tok/s); the bit-identity rule and the hc race it found.
- Vision input on the 3090, wavefront prefill lanes, `moe_small_k` for narrow windows.

### 2026-12-12: prefill, repeatability, long context
- Drafter context only for the prompt's tail, eager module loading, 2 lanes x 8192-token chunks with buffer aliasing,
  fp16 residual in prefill: decode 612 / 502 / 1153 (`run.sh`), prefill 24.9k at 1K and 34.5k at 64K.
- Repeatable output: fixed policy costs, per-request policy and draft vocabulary reset (bench 620 / 510 / 1205).
- Shared-prefix checkpoints (`ck=`): first-turn TTFT 132 → 35 ms. Radix-select sampling: sampled decode +4.5%.
- Long context to 1M: a 16-bit block index overflow past 256K fixed; 512K decode 512–517, 1M 490–614; needles 6/6
  at 500K and 1M.
- Fine-tuned drafter: +12.5% on held-out pi sessions.
- The minillm tree became jade: modules, cleanup, docs, deploy files; bit-identical to the last minillm build.

## What did not work (and why it was dropped)

| idea | result |
|---|---|
| requantizing dense weights to fewer bits for decode | no speed: decode is latency-bound, not bandwidth-bound (kept only for the routed experts, where verify windows read many) |
| a megakernel / grid-wide sync instead of kernel boundaries | a PDL boundary (0.48 µs) is cheaper than a grid sync (1.0 µs) |
| an L2 weight-streaming side stream | a second stream does not run beside a PDL chain; TMA prefetch blocked kernel exit; in-kernel prefetch from few SMs too slow |
| fused hc norm + down | redundant recompute, slower |
| the fused one-launch MoE (`moe_k`) | never faster than the two-launch tensor-core path; removed |
| the one-launch DeltaNet chain (`k_dn_chain`) | +1.1–1.9 ms a window at T ≤ 4; removed |
| register-resident activations GEMV | no faster; removed |
| tensor-core GEMV below T=5 for the generic path | slower than dp4a there |
| drafter in Q4_K | no speedup (the 4-bit `QT_Q4D` layout with its own GEMV was) |
| learning window costs from wall-clock time | made output depend on timing; costs are a fixed measured table |
| an exact low-bit LM-head screen for sampling | infeasible below 5-bit copies; radix select over the full head instead |

## Limitations

The specialization above is also what limits jade. Each of these is a consequence of a choice made for single-session
latency, not an oversight, but they matter when deciding whether jade fits a use:

- **Single concurrency.** One request runs at a time; the server queues the rest. Buffers, graphs and caches are
  sized for one session, and there is no batching across sessions: batch 1 is the case every kernel is tuned for. For
  many concurrent users, a batching server makes far better use of the same GPU.
- **One model, one quantization, pinned weights.** Only Qwen4-35B-A3B in unsloth's UD-Q4_K_XL GGUF, at the revisions
  `tools/download.sh` pins (unsloth's later rewrite of shard 1 is not verified). Kernels hard-code this model's
  dimensions (section 6), so another model, size or quantization means new code, not a configuration change.
- **One GPU: an RTX 5090.** The kernels use sm_120 features (TMA bulk copies with mbarriers, int8 `mma.sync`,
  thread-block clusters) and are tuned for its 170 SMs, 99 KB of shared memory a block and 32 GB. jade does not run
  on older GPUs and does not split the model across cards.
- **Memory.** Weights and fixed buffers take about 21 GB of VRAM or more before the K/V cache, and the 11.5 GB PLE
  table lives in pinned host memory, so the host needs that much page-lockable RAM on top of the rest
  (`LimitMEMLOCK=infinity` in the unit).
- **Long context uses quantized K/V.** Past 256K the cache is int8 (to 512K), then Hadamard-rotated 4-bit. Needles
  pass at 500K and 1M, but the quantized formats lose some precision against bf16, and at 1M the cache, the weights
  and both prefill lanes only just fit in 32 GB.
- **Determinism has a scope.** Identical requests give identical output, greedy or seeded, across requests and
  processes (section 7). But the window width changes rounding, so anything that changes the windows (the drafter
  checkpoint, `orig` or `ft`, the policy's cost table, the draft vocabulary) can flip a token at a near-tie and change
  the rest of a greedy reply. The output distribution itself is exact.
- **PPL slightly above the unmodified model:** 4.836 on the decode path and 4.863 on the batched prefill path, against
  4.830 (budget +2%), from int8 activations and the routed experts' Q4_K copies.
- **Image input is optional.** It needs torch and runs the vision tower outside the engine: on a second GPU if there
  is one (an RTX 3090 in the reference setup), else on the CPU (~1.5 s for a 500-token screenshot); see VISION.md.
- **The fine-tuned drafter is not published.** The reference machine runs `QWEN4_DF_WEIGHTS=ft`, trained locally on the target's
  own outputs (+12.5% on pi sessions); everyone else uses RadixArk's public checkpoint, which the published
  measurements also use.
- **No authentication.** The server has no API keys, TLS or rate limits and binds to 127.0.0.1 by default; put it
  behind something that does if it must be reachable from elsewhere.
- **Linux and CUDA 13.x only** (built and tested with CUDA 13.4 and driver 580 on Ubuntu).
- **Experimental, single maintainer.** It was built in days for one machine and one workload; interfaces, variables
  and file formats may change without notice.
