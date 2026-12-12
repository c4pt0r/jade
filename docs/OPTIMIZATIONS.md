# Key optimizations

RTX 5090 · Qwen4-35B-A3B · single-session inference. (Ported from the summary published as
`minillm-optimizations.html` on 2026-12-12, when the engine was still called minillm.)

jade is a C/CUDA inference engine for one session at a time, built for the pi coding agent. This page lists the
optimizations that took it from a first correct decode (213 tok/s, prefill about 1.4k tok/s) to the numbers below,
with PPL within +2% of the unmodified weights and repeatable output.

Measured 2026-12-12 on one RTX 5090; decode averaged over 3 runs, prefill over 2; PPL 4.836 against a 4.830 baseline.

## Where it stands

| metric | jade |
|---|---|
| **Decode** (tok/s, speculative, greedy, first 400 tokens, `bench/run.sh`) | |
| think | 612 |
| chat | 502 |
| edit | 1153 |
| **Prefill** (tok/s, cold, no cache reuse, through the serve path) | |
| 1K | 24.9k |
| 4K | 35.0k |
| 16K | 37.2k |
| 30K | 36.1k |
| 64K | 34.5k |

With the request-repeatable policy (later the same day), `bench/run_serve.sh` gives think 612 / chat 507 / edit 1192.
Single `run.sh` runs vary by about ±5%, so read the averages.

## 1. Kernel foundations

### int8 activations throughout
- Decode matrix-vector kernels on dp4a and on the tensor cores (`mma.sync` s8).
- Dense Q8_0 weights are rescaled at load to one scale per row, so a whole row accumulates in int32 and the
  per-32-block float epilogue goes away (a technique also used by other engines' int8 GEMMs).

### Kernel overlap and graph capture
- Every kernel uses PDL: it loads its weights first, then waits for the previous kernel, so the loads overlap the
  previous kernel's tail.
- One CUDA graph per window width.

### Persistent tensor-core kernels
T=8 window: 6.93 → 5.20 ms.
- Weight tiles are bulk-copied into shared memory by TMA several steps ahead, so the cost of a verify window barely
  grows with its width.
- Covers the dense projections, both MoE projections and the small-window MoE.

### Fused hyper-connection step
- One persistent kernel per call.
- Partial sums go to their own slots and are added in a fixed order instead of float atomics, so results reproduce.

## 2. Speculative decoding

### DFlash2 block drafter
Draft: 0.65 → 0.40 ms a pass.
- 4-bit matrix products and a draft head filtered to a vocabulary subset.
- The drafter's context is computed only for the last 2048 positions (it looks back no further); drafts are unchanged.

### Hybrid drafting and the window policy
- Prompt lookup (n-gram) when the match is long enough, DFlash2 otherwise.
- The window policy (a technique also used by other engines): confidence bins calibrated online, n-gram buckets by match length, the
  window width chosen by expected tokens per millisecond.

### Exact speculative sampling
- Each position's random number comes from (seed, position), so the sampling distribution equals the target model's
  exactly.

### Reproducible output
- The window width affects the floating-point rounding of the logits, which can flip a token near a tie.
- The policy now uses a fixed table of measured costs and is reset per request; the draft vocabulary goes back to its
  loaded state for every request.
- Identical requests (greedy, or sampled with the same seed) give identical output across requests and processes.

## 3. Batched prefill

From 16-token windows to large batched chunks: 1.4k → 34–37k tok/s.

### Grouped-expert MoE
- Tokens sorted by expert, then grouped matrix products.
- SwiGLU and the int8 quantization fused into gate/up, which saves writing back an fp32 intermediate.

### Chunked DeltaNet
16K: 141 → 47 ms.
- The gated delta rule in WY form, in 64-token blocks, on the tensor cores.

### Prompt attention
- A FlashAttention-style kernel, with the QSA sparse block selection as block-sparse tiles.
- Indexer scoring as tensor-core matrix products.

### Two-lane wavefront and memory
16K: 530 → 440 ms.
- Adjacent chunks run on two streams, so compute-bound and latency-bound kernels overlap.
- Buffers share memory, which frees room for 8192-token chunks.
- The residual between layers is stored in fp16, halving the hc norm's memory traffic.

## 4. Production features

256K context (up to 1M) · OpenAI-compatible server · streaming · tool calls · separate reasoning · cancel · prefix
checkpoint reuse · image input (optional) · /metrics + Grafana.

- **256K context**: a block-key cache for attention; the indexer's top-512 selection spread over cooperating thread
  blocks; the drafter's K/V in a ring buffer. Needle tests pass at 109K and 248K. (Later: int8 and 4-bit K/V formats
  take it to 1M; needles 6/6 at 500K and 1M; decode at 512K 512–517 tok/s, at 1M 490–614.)
- **Prefix reuse**: 4 checkpoint slots; a checkpoint is reused only while the attention cache still holds its tokens.
  Later turns of a pi conversation prefill only what is new. (Later: shared-prefix slots for the system prompt and
  tools; a new pi session's first-turn TTFT 132 → 35 ms.)
- **Image input** (optional): the vision encoder runs on a second GPU (the 3090 here) or the CPU; image tokens take M-RoPE positions; the image content hash is
  part of the cache key.
- **Deployment**: a systemd service on :8087 (now `jade.service`), with the model id pi already uses, so pi needs no
  configuration change.

## 5. Engineering discipline

**Every merge requires bit-identical logits across two runs.** This check caught a float-atomic race in the
hyper-connection step: logits of the same input differed by up to 4.4, while PPL, being an average, looked normal.

**Quality budget**: PPL at most +2% over the baseline. Now 4.836 on the decode path and 4.863 on the prefill path,
against 4.830.

**Same-session measurement**: before / after numbers are measured back to back in the same session on the same
prompts with the same yardstick (first 400 generated tokens, prefill excluded).

**Parallel development**: several sub-agents each work on their own copy; GPU runs queue on a file lock; results are
verified one by one before merging.

The reasoning behind these optimizations and the day-by-day record: DESIGN.md.

Raw data: `bench/results/decode-prefill-20261212.txt` and `bench/results/baseline-run_serve-20261212.txt`.
