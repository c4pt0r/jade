# Muse Glimmer 1.5 in jade

Phase 1 of serving Meta's Muse Glimmer 1.5 (30B dense) on the RTX 5090: a correct, reasonably efficient forward pass
with a batched prefill, validated against a fp32 reference and against llama.cpp on the same weights. The goal of the
later phases is single-user throughput above vLLM and llama.cpp (decode think / chat / edit 234 / 165 / 354 tok/s,
TTFT 4K 380 ms, 16K 1.63 s, 64K 8.35 s, the best of the three engines on `~/glimmer/bench/glimmer_bench.py`).

    jade --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --ids @prompt.ids -n 256      # greedy, ids in, text out
    jade --model ... --ids @text.ids --ppl                                           # perplexity, llama-perplexity's way
    jade --model ... --ids @prompt.ids --dump                                        # last row's logits

## 1. The model

From `config.json` (text model) and checked against transformers' `modeling_muse_glimmer.py`, the vLLM PR's
`muse_glimmer.py` and llama.cpp's `muse-glimmer.cpp`:

- 52 layers, hidden 6656, SwiGLU FFN 19968, vocabulary 202,048. 30B parameters, all dense: a decode step reads all of
  them (14.9 GB as Q4_K without the embedding), which makes this a bandwidth-bound model, unlike Qwen4-35B-A3B.
- Attention: 32 query heads, 2 K/V heads (16 query heads per K/V head), head dim 128, no bias. Weightless QK-norm
  (eps 1e-5), then q *= 3.87 (`qk_scale_factor`); the softmax scale stays 1/sqrt(128). Output gate:
  `a * sigmoid(x W_gate)` before `o_proj`, element-wise over the 4096 outputs.
- 3 local : 1 global. Local layers: sliding window of 2048 keys (i-2047 .. i) and RoPE (theta 5e5). Global layers 3, 7,
  .., 51: all keys, no positional encoding (NoPE).
- Sandwich norms `x / rms * (1 + w)` before and after attention and the FFN; the two post-norms use eps 1e-8. The
  embedding is followed by a weightless RMSNorm; the final norm is plain `x / rms * w`.
- Logits: `20 tanh(lm_head(h) * 0.19611613 / 20)`.

What the official GGUF changes (llama.cpp's converter, `conversion/muse_glimmer.py`), and jade relies on:

- the four layer norms hold `1 + w` already, so every norm in the engine is `x / rms * w`;
- q / k rows are permuted from the checkpoint's rotate-half (NeoX) layout into the interleaved one, so RoPE rotates
  pairs (2i, 2i + 1). The permutation stays inside a head: the norms and `q . k` do not change, and NoPE layers do not
  care;
- `attn_q_norm` is synthesized as 3.87 everywhere and `attn_k_norm` as ones: the QK-norm is `rms * w` like the others.

## 2. How it fits into jade

A separate model path, chosen by the GGUF architecture: `jade --model FILE.gguf` reads `general.architecture`, and
`muse-glimmer` goes to `glimmer_main()`. Without `--model` jade is the Qwen4 engine, unchanged (its logits and ids are
bit-identical to the build before the Glimmer path, plain and speculative).

| file | role |
|---|---|
| `src/glimmer.h` | the model's constants, `GModel` / `GLayer`, the kernel interface |
| `src/glimmer.c` | GGUF load, the forward (decode window and prefill chunk), logits, `--ppl`, the CLI |
| `src/glimmer_kernels.cu` | embedding, fused norms + int8 quantization, QK prep + RoPE + K/V write, attention, merge + gate, softcap, NLL |
| `tools/glimmer_compare.py` | a run against the fp32 references (norms, residuals, logits, top-1, KL), optionally next to another engine |
| `tools/glimmer_llama_logits.cpp` | llama.cpp's logits for the same token ids, for that comparison |
| `tools/glimmer_q4k_reference.py` | the fp32 forward with the GGUF's own Q4_K weights dequantized (section 6) |

Shared with the Qwen4 path, unchanged: the GGUF reader and `mat_from` (weights stay in their GGUF formats on the
device), the int8 activation format `QX` (a scale per 32 columns and the sums per 16 that Q4_K's mins need), the
decode GEMVs `k_gemv` (dp4a; tensor cores from 5 rows) with their identity plans, the prefill GEMMs `k_pf_gemm` and
`k_pf_gemm_swiglu` (int8 `mma.sync` over Q4_K with TMA staging), `k_quant_x`, `k_argmax`, the PDL launch convention
and CUDA-graph capture. Every Glimmer matrix has K = 4096, 6656 or 19968, a multiple of 256, so all of them run on
these kernels as they are. The model-specific parts are the ~10 small kernels of `glimmer_kernels.cu`.

The Qwen4 `Model` struct, `forward.c` and the drafters are not shared: they are written around Qwen4's hyper-connections,
DeltaNet and MoE, and nothing in them carries over except the patterns. What phase 2 will share next: the serve loop
and protocol (`serve.c`), the prompt-lookup drafter and the window policy (`policy.c`, model-agnostic), the sampler
(`k_sample`, which takes the vocabulary size).

### One forward for both paths

`gl_forward(T, pf)` runs T rows at device position `*pos`:

    embed (Q4_K row, weightless RMSNorm)                       gl_embed
    x = norm(h) * w_attn -> int8                               gl_norm_quant
    per layer:
      [q k v gate] = x . W_qkvg            (8704 rows)         k_gemv / k_pf_gemm
      QK-norm, RoPE (local), K/V -> cache, q -> fp16           gl_qk_prep
      attention, merge splits, * sigmoid(gate) -> int8         gl_attention
      y = a . W_o                                              k_gemv / k_pf_gemm
      h += norm(y) * w_post_attn; x = norm(h) * w_ffn -> int8  gl_add_norm_quant
      decode:  gu = x . [W_gate; W_up]; silu(g) * u -> int8    k_gemv, k_quant_x
      prefill: the same with SwiGLU + int8 in the epilogue     k_pf_gemm_swiglu
      y = . W_down                                             k_gemv / k_pf_gemm
      h += norm(y) * w_post_ffn; x = norm(h) * w_next -> int8  gl_add_norm_quant
    logits = softcap(x . lm_head), argmax                      k_gemv, gl_softcap, k_argmax

10 launches a layer (`gl_attention` is two), 524 a step. A decode window (T <= 16) uses the GEMVs; a prefill chunk (up to 4096 rows by default)
the GEMMs. Everything between the matmuls is the same kernels on both paths, and the residual stays fp32.

**Decode windows.** jade's verify-window design carries over and is simpler here: the model has no recurrent state, so a
window writes its K/V rows at their positions and a rejected draft is simply overwritten by a later window; "commit" is
the position advancing. The attention kernel takes its key ranges and split sizes from `*pos` on the device, so one
captured graph per window width serves every position (the plain decode loop captures T = 1 once). Windows of 1..16
rows are already supported by every kernel; phase 2 adds the drafters and the policy.

**Prefill.** Chunks of `GLIMMER_PF_CHUNK` (4096) rows, in order, each a full forward at its position with the GEMMs;
attention reads the K/V written by earlier chunks and by the chunk itself. Correctness first: one lane, no overlap
between chunks, attention in one split per block of 8 rows. Only the last row's logits are computed (`--ppl` computes
all scored rows, in GEMMs of 512).

### Attention

`gl_attn_k`: block = (key split, K/V head, up to 8 rows); warp = one row = the 16 query heads of that K/V head for one
token, which is exactly one m16 tile of `mma.sync.m16n8k16` (fp16 in, fp32 accumulate), and all 16 rows share the
token's mask. Per 32-key tile staged in shared memory once for the block: S = Q K^T, mask and scale into the log2
domain, online softmax (FlashAttention-2: P stays in registers and becomes the A fragments of P V; V's fragments come
from `ldmatrix.trans`). Splits write normalized partials with their max and sum; `gl_merge_k` combines them, applies
the sigmoid gate and quantizes for `o_proj`. Decode uses 64 splits for local layers and 256 for global ones. A scalar
fp32 kernel (`GLIMMER_ATT_REF=1`) is kept for A/B checks.

## 3. Weight format: the official Q4_K GGUF now, NVFP4 later

Three checkpoints exist: BF16 (60 GB, does not fit), the official GGUF `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (15.7 GB)
and ModelOpt NVFP4 (17 GB: FFN W4A4, attention projections, embedding and lm_head W4A16, all QAD-trained).

**Phase 1 serves the Q4_K GGUF**, because:

- It is the model as trained: Meta's description is "INT4 quantization-aware-trained weights stored losslessly as
  Q4_K", so it carries no conversion loss, and everything in it is Q4_K (the 364 layer matrices, the embedding and
  lm_head), one format.
- jade already has every kernel it needs for Q4_K: int8-activation GEMVs for decode windows and int8 tensor-core GEMMs
  for prefill, tuned on the 5090. Phase 1 only had to write the model-specific glue.
- llama.cpp runs the same file, so jade can be compared with another engine on identical weights: that separates
  implementation error (jade vs llama.cpp) from quantization error (both vs the BF16 reference). Section 6 uses that.
- For decode both formats cost the same: Q4_K is 4.5 bits a weight, NVFP4 4.5 bits (e2m1 + an e4m3 scale per 16), and a
  dense 30B step is bound by those bytes.

**NVFP4 is the plan for a later phase**, mainly for prefill: sm_120 runs block-scaled FP4 `mma` (`kind::mxf4nvf4`) at
twice the int8 rate, and the FFN (75% of the FLOPs) is W4A4 in that checkpoint, so its GEMMs could run on FP4 tensor
cores with activations quantized to NVFP4 in the producers' epilogues, as the int8 copies are now. The prefill targets
(TTFT 64K 8.35 s, set by Muse's own NVFP4 engine) are about 2x the int8 GEMM throughput away (section 7). Quality is
the other reason to look: the NVFP4 weights were trained with distillation (QAD) and may track BF16 better than Q4_K
(QAT); that is measurable with the same tools (KL against the BF16 reference on the reference prompts) before
switching. The work: an NVFP4 safetensors loader (two-level scales), FP4 GEMM and GEMV kernels, W4A16 GEMVs for the
attention projections, the activation-scale handling (static, calibrated), and the same validation.

## 4. K/V cache

fp16 K and V, `[slot][2 K/V heads][128]` per layer (1 KB a position a layer), position p at slot `p % ring`:

| layers | slots (`ring`) | at 128K context |
|---|---|---|
| 13 global | `max_ctx` (`GLIMMER_MAX_CTX`, default 131072) | 1.75 GB |
| 39 local | 2048 + prefill chunk (6144 with the default chunk) | 0.25 GB |

- **Global layers** need every position: a plain array. 13 KB a token across the 13 layers, so 256K takes 3.4 GB and
  1M 13.6 GB; past ~512K the cache would move to jade's int8 (or Hadamard-rotated 4-bit) formats, which the Qwen4
  path already has.
- **Local layers** need only the last 2048 positions, so a ring. A decode window of T rows needs 2048 + T - 1 slots
  (row t still reads positions written over by rows after it otherwise); a prefill chunk writes all its rows before its
  attention reads them, so it needs 2048 + chunk - 1. The ring is 2048 + chunk: 39 rings of 6144 cost 240 MB, so
  there is no reason to make the prefill attention read its own chunk from a separate buffer to save them.
- **fp16, not jade's bf16**: k is RMS-normalized (|k_i| <= sqrt(128)), q is 3.87 times that, and v stays far inside
  fp16's range, so fp16's 3 extra mantissa bits are free precision for the QK products.
- Positional writes make rejected verify rows harmless, and make a prefix checkpoint (phase 2) a matter of tokens:
  the global caches hold every position, and a local ring holds the right rows below p as long as no later prompt
  overwrote them (the condition jade's checkpoints already check, `kv[0, n)` equals the tokens).

Memory at the default context: weights 15.7 GB (14.6 GiB; the embedding table stays on the device as Q4_K rows, 0.76
GB), K/V 2.0 GB, buffers ~1 GB (mostly the 4096-row prefill chunk): 18.5 GiB in all (measured 17.0 GiB at a 16K
context). That leaves room for a 256K context or the drafter, not both at fp16 K/V.

## 5. Determinism

As in the Qwen4 path: no float atomics, every reduction in a fixed order, split counts that depend only on the
position. Two runs of the same prompt give bit-identical logits, on the prefill path and on the window path
(`GLIMMER_PREFILL=0`). The two paths differ from each other by rounding (different kernels), as Qwen4's window widths
do.

## 6. Validation

References (`~/glimmer/reference`, made in phase 0): a fp32 forward from the BF16 weights, cross-checked against the
official transformers model in BF16; per prompt the residual norms after every layer, the full residual streams for
T <= 64 and the logits of the last 64 positions. Prompts: 8 and 64 tokens, and 2304 (crosses the 2048 window).

Added in phase 1 (`~/glimmer/reference-q4k`, `tools/glimmer_q4k_reference.py`): the same fp32 forward with the
**GGUF's own weights**, dequantized. The BF16 reference mixes two errors; this one isolates the implementation's.

### Logits (last 64 positions of each prompt)

Top-1 agreement and mean KL over the last 64 positions (all 8 for p8). "BF16 ref" is the phase 0 reference, "Q4_K
ref" the fp32 forward on the GGUF's weights. jade: commit 6f6ad4f, prefill path.

| prompt | | jade vs BF16 ref | llama.cpp vs BF16 ref | jade vs Q4_K ref | llama.cpp vs Q4_K ref | jade vs llama.cpp |
|---|---|---|---|---|---|---|
| p8 | top-1 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| | KL | 3.69e-2 | 3.68e-2 | 1.7e-4 | 1.3e-4 | 1.5e-4 |
| p64 | top-1 | 50/64 | 50/64 | 62/64 | 62/64 | 64/64 |
| | KL | 3.76e-1 | 3.75e-1 | 7.4e-4 | 6.5e-4 | 8.2e-4 |
| p2304 | top-1 | 63/64 | 63/64 | 63/64 | 63/64 | 64/64 |
| | KL | 1.27e-2 | 1.30e-2 | 2.2e-4 | 2.2e-4 | 2.3e-4 |

KL(ref || engine) in nats, mean over the rows. All three prompts predict the reference's last token (" lazy", " slots",
and the corpus continuation).

- **Implementation error** (vs the Q4_K reference) is ~1e-4 to 1e-3 nats, the same as llama.cpp's on the same file,
  and jade and llama.cpp agree on every greedy token. The 2304-token prompt, whose last 256 positions see a sliding
  window that no longer starts at 0, is as close as the short ones, so the window and the ring are right.
- **Quantization error** (Q4_K vs BF16) is 100x larger and the same for both engines: 0.04 / 0.37 / 0.013 nats. p64 is
  where Q4_K moves the model most (top-1 50/64 against BF16 for both engines).
- The two jade paths (prefill GEMMs vs decode windows, `GLIMMER_PREFILL=0`) and the two attention kernels
  (`GLIMMER_ATT_REF=1`) agree on every top-1 of p2304 with KL 1.7e-4 between them. Tail logits move by up to ~5
  between any two of these paths, and between the fp32 and the BF16 HF reference (max 4.95): this model's
  low-probability logits are sensitive to rounding, which is why the comparison is on KL and top-1.

### Residual stream

Against the Q4_K reference, jade's residual stream (relative L2 error per token, mean over tokens):

| after | embedding | layer 0 | 3 | 12 | 25 | 38 | 49 | 51 |
|---|---|---|---|---|---|---|---|---|
| p8 | 0.0000 | 0.0048 | 0.0076 | 0.0093 | 0.0115 | 0.0131 | 0.0175 | 0.0139 |
| p64 | 0.0000 | 0.0046 | 0.0079 | 0.0093 | 0.0109 | 0.0147 | 0.0279 | 0.0247 |

(the int8 activations put ~0.5% into the first layer, growing to 1.5-2.5% over 52 layers; residual norms per layer:
0.07% mean on p8 / p64, 0.4% on p2304). Against the BF16 reference the error is already 20-24% at the embedding (the
Q4_K token table) and the norms differ by 3-5%, for llama.cpp's weights as much as jade's: residual-level checks
against BF16 measure the quantization, not the port.

### Perplexity (llama-perplexity's procedure, same token ids)

`jade --ppl` copies llama-perplexity: chunks of `GLIMMER_PPL_CTX` tokens, each from an empty cache with its first token
replaced by BOS, scoring the second half. Texts: jade's eval texts (code / en / zh, decoded back to text and tokenized
with Glimmer's tokenizer; llama-tokenize gives the same ids) and the first 32K tokens of `~/glimmer/bench/corpus.txt`
with 4096-token chunks (scored positions 2048..4094: past the sliding window). llama.cpp: the same GGUF on the 3090
(`llama-perplexity -ngl 999 -fa on`, an sm_86 build).

| text | chunks | jade | llama.cpp | jade top-1 |
|---|---|---|---|---|
| code | 5 x 512 | 1.8366 | 1.8360 | 0.851 |
| en | 5 x 512 | 12.010 | 11.979 | 0.428 |
| zh | 5 x 512 | 6.2168 | 6.2200 | 0.578 |
| corpus | 8 x 4096 | 1.8482 | 1.8478 | 0.852 |

Within 0.26% on every text, on both sides of llama.cpp: the difference is rounding (jade quantizes activations to int8
per 32 columns, llama.cpp to q8_1 per 32 for its quantized matmuls, with different attention arithmetic).

### Generation

Greedy replies to chat-template prompts (`reasoning_effort` low) are coherent: the model reasons in its `to=self`
channel, ends it with `<|eom|>`, answers in `to=user` and stops at `<|eot|>`. Prompts and outputs:
`~/glimmer/jade/chat_*.ids`, `gen_chat_*.txt` (a two-sentence GIL explanation, a 5-7-5 haiku with syllable counting, a
C linked-list reversal, three sentences on the Great Wall in Chinese).

## 7. Speed (phase 1)

RTX 5090, commit 6f6ad4f, from the CLI (`--ids`, greedy, no drafter; the bench harness needs the server, phase 2).
Decode: 256 tokens after a prompt of the given length; prefill: the whole prompt, cold.

| | jade phase 1 | llama.cpp (no draft) | best engine (target) |
|---|---|---|---|
| decode T=1, short context | 77.6 tok/s | 90 | 234 / 165 / 354 think / chat / edit (with drafts) |
| decode at 4K / 16K / 64K context | 76.1 / 73.9 / 67.8 | | |
| prefill 4K (TTFT) | 4.77k tok/s (0.86 s) | 4.4k (0.94 s) | 380 ms |
| prefill 16K | 4.43k tok/s (3.70 s) | 4.5k (3.67 s) | 1.63 s |
| prefill 64K | 3.69k tok/s (17.8 s) | 4.1k (15.9 s) | 8.35 s |

Where a decode step goes (`GLIMMER_PROF=1`, short context, GPU time by events; the graph runs the step in 12.9 ms):

| group | ms | |
|---|---|---|
| FFN gate/up GEMV (39936 x 6656) | 5.35 | 1.45 TB/s |
| FFN down GEMV (6656 x 19968) | 2.86 | 1.36 TB/s |
| q/k/v/gate GEMV (8704 x 6656) | 1.51 | 1.12 TB/s |
| o_proj GEMV (6656 x 4096) | 0.69 | 1.15 TB/s |
| lm_head GEMV (202048 x 6656) | 0.47 | 1.60 TB/s |
| norms + quantization (104 launches) | 1.16 | |
| attention (local + global, + merge) | 0.97 + 0.72 | |
| QK prep, SwiGLU quantization, rest | 0.47 | |

The weights a step reads are 14.9 GB, so the 5090's ~1.79 TB/s puts T=1 decode at ~8.3 ms (~120 tok/s). The GEMVs
run at 1.1-1.45 TB/s; the rest (2.6 ms at short context, ~4.3 at 64K) is latency of small kernels. Prefill is at
llama.cpp's level: the Q4_K int8 GEMMs run at ~280 TOPS, and there is no overlap between chunks yet.

## 8. Known gaps

- **No serving yet**: the engine runs from the CLI (`--ids`, greedy). The serve protocol, the OpenAI server's chat
  template / channel parsing (`<|start|>assistant to=...`, tool calls) and sampling are phase 2.
- **No speculative decoding**: verify windows of 1..16 rows work (the window path is validated), but there is no
  drafter and no policy for Glimmer yet.
- **Decode kernels are generic**: the Q4_K GEMVs reach 60-80% of bandwidth, the tensor-core GEMV for verify windows
  falls back to dp4a at K = 19968 (`k_gemv` takes tensor cores up to K = 8192), and the decode attention runs one warp
  per block at T = 1 (local layers launch mostly empty splits at short context).
- **Prefill is one lane**: no wavefront between chunks, attention in one split per 8 rows, ~280 TOPS on the GEMMs.
  TTFT at 64K is 2x the target.
- **K/V is fp16 only**: 13 KB a token, so ~1M context would not fit next to the weights; the int8 / 4-bit formats of
  the Qwen4 path are not wired in. Prefix checkpoints are not implemented.
- **No image input** (the mmproj GGUF is not loaded). **sm_120 only**, like the rest of jade (the 3090 runs only
  llama.cpp, for the baselines).

## 9. Phase 2: fast decode and DFlash-2

Goal: beat 234 / 165 / 354 tok/s (think / chat / edit) with exact (greedy and seeded) output, in this order.

1. **Serve it.** `serve.c`'s protocol loop over the Glimmer forward (one graph per window width), `k_sample` with
   Glimmer's vocabulary, the server's template / tokenizer / channel and tool-call parsing for Glimmer's chat format,
   the bench harness (`~/glimmer/bench/glimmer_bench.py`) against it. Prefix checkpoints are simpler than Qwen4's: no
   recurrent state, only "the K/V below p still holds these tokens" (global caches always; local rings while no
   later prompt wrote over them).
2. **Make verify windows cheap.** A dense 30B step is bandwidth-bound, so a window of 8-16 rows should cost little more
   than one row, which is what speculation needs. Measure `cost(T)` for T = 1..16 first; then a persistent TMA tensor-
   core GEMV for Q4_K with any K (jade's `gemv_mmp_k` design, which today takes Q8_0 / Q6_K at K = 2048 / 4096), gate/up
   with SwiGLU + int8 quantization in its epilogue (one launch instead of three), the norms fused into the GEMV
   epilogues or prologues where the reduction allows, and a decode attention with several warps per block over the key
   range and splits sized to the context. Aim: T=1 at ~9 ms (110 tok/s), T=8 under ~11 ms.
3. **DFlash-2 for Glimmer.** The drafter (`Muse-Glimmer-1.5-30B-assistant`, also in the dflash GGUF as Q4_K, 1.9 GB):
   5 layers of the target's width (hidden 6656, FFN 19968, 32 / 8 heads, sliding window), fed by the target's hidden
   states at layers 1, 13, 25, 37, 49, a block of 16 positions (mask token 201818), a rank-256 selector over the top 16
   candidates a position. jade's DFlash2 implementation for Qwen4 (`drafter.c`, `docs/drafters-spec.md`) is the
   template: taps copied from the forward, context K/V only for the last 2048 positions, one graph per draft, a reduced
   draft vocabulary for the head. A draft reads ~2 GB of weights (about 1/7 of a target step), so its cost matters:
   Q4_K / NVFP4 weights and the same GEMVs as the target. Validate acceptance offline against the reference drafter
   (vLLM / Muse engine) before timing it.
4. **Prompt lookup + policy.** `policy.c` (n-gram drafts, the tokens-per-millisecond window policy with a fixed
   measured cost table) is model-agnostic and carries over; edits should come mostly from lookup, as on Qwen4.
5. **Then prefill**: two lanes in a wavefront, tensor-core attention with larger tiles and double buffering, and the
   NVFP4 FFN on FP4 tensor cores (section 3) for the 2x the TTFT targets need.

Rough budget for the decode targets: with ~9.5 ms windows of T = 8 and 2.5-3.5 accepted tokens a pass (DFlash-2's
reported acceptance on chat / reasoning; more on edits via lookup), 260-370 tok/s, against 165-354 to beat.
