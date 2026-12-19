# Muse Glimmer 1.5 in jade

Serving Meta's Muse Glimmer 1.5 (30B dense) on the RTX 5090, single user. The goal: throughput above vLLM, llama.cpp
and Meta's muse-inference (decode think / chat / edit 234 / 165 / 354 tok/s, TTFT 4K 380 ms, 16K 1.63 s, 64K 8.35 s:
the best of the three on `~/glimmer/bench/glimmer_bench.py`).

- Phase 1: a correct forward with a batched prefill, validated against a fp32 reference and llama.cpp (sections 1-6).
- Phase 2: serving, the DFlash-2 drafter and verify windows that cost little more than one row (sections 7-9). The
  decode targets are beaten through the server: **273 / 181 / 414 tok/s** (section 10).
- Phase 3: the NVFP4 checkpoint, FP4 / fp16 tensor-core prefill, long context, image input (sections 3, 11-16). Every target is
  beaten through the server: decode **257 / 186 / 450 tok/s**, TTFT **343 ms / 1.48 s / 7.48 s** (section 14); 1M
  tokens fit and a needle is found at 128K-1M (section 13).

    ./setup.sh --model glimmer && ./run.sh --model glimmer                         # the user path (README)
    jade --model Muse-Glimmer-1.5-30B-NVFP4 --ids @prompt.ids -n 256               # the NVFP4 checkpoint's directory
    jade --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --ids @prompt.ids -n 256      # or the Q4_K GGUF (phases 1-2)
    jade --model ... --ids @text.ids --ppl                                           # perplexity, llama-perplexity's way
    jade --model ... --ids @prompt.ids --dump                                        # last row's logits
    jade --model ... --draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec --ids @prompt.ids -n 400   # speculative
    JADE_FAMILY=glimmer JADE_ENGINE_CMD="jade --model ... --draft ... --serve" server/run.sh   # the OpenAI server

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
| `src/glimmer_kernels.cu` | embedding, fused norms + int8 quantization, QK prep + RoPE + K/V write, attention, merge + gate, softcap, NLL; the drafter's kernels |
| `src/glimmer_gemv.cu` | `gl_gemv`: the decode windows' Q4_K GEMV (tensor cores, TMA, persistent; section 7) |
| `src/glimmer_nv4.cu`, `glimmer_nv4.cuh` | the NVFP4 matmuls: W4A4 / W4A16 decode GEMVs and prefill GEMMs, NVFP4 conversions, NVFP4 K/V (section 11) |
| `src/glimmer_pfattn.cu` | the prefill attention (section 12) |
| `src/glimmer_draft.c` | the DFlash-2 drafter: load, context K/V, the draft graph (section 8) |
| `src/glimmer_serve.c` | `--serve`: protocol v1, prefix checkpoints (section 9) |
| `server/glimmer_chat.py` | the OpenAI server's Glimmer chat format: template, tokenizer, channels, ATEM tool calls (section 9), image parts (section 15) |
| `server/glimmer_vision.py` | the vision encoder for image input (section 15) |
| `tools/glimmer_bench_ids.py` | the bench's 12 decode prompts rendered to `.ids` for `--spec` runs |
| `tools/glimmer_compare.py` | a run against the fp32 references (norms, residuals, logits, top-1, KL), optionally next to another engine |
| `tools/glimmer_llama_logits.cpp` | llama.cpp's logits for the same token ids, for that comparison |
| `tools/glimmer_q4k_reference.py` | the fp32 forward with the GGUF's own Q4_K weights dequantized (section 6) |
| `tools/glimmer_stream_ref.py`, `glimmer_quant_kl.py` | a streaming fp32 forward (one layer on a 24 GB GPU at a time) of the BF16, NVFP4 or Q4_K checkpoint, prompts and perplexity chunks; KL between formats (section 3) |
| `tools/glimmer_nv4_test.cu` | the NVFP4 kernels against a double reference; `GLIMMER_NV4_BENCH=T`: the prefill GEMMs' speed |

Shared with the Qwen4 path, unchanged: the GGUF reader and `mat_from` (weights stay in their GGUF formats on the
device), the int8 activation format `QX` (a scale per 32 columns and the sums per 16 that Q4_K's mins need), the
prefill GEMMs `k_pf_gemm` and `k_pf_gemm_swiglu` (int8 `mma.sync` over Q4_K with TMA staging), `k_gemv` (the drafter's
Q8_0 selector projection), `k_quant_x`, `k_argmax`, `k_sample` (it takes the vocabulary size), the drafter's top-k
(`k_df_topk`), the prompt-lookup drafter and the window policy (`policy.c`), the serve protocol and the Python server,
the PDL launch convention and CUDA-graph capture. The Qwen4 `Model` struct, `forward.c` and its drafter are not shared:
they are written around Qwen4's hyper-connections, DeltaNet and MoE.

### One forward for both paths

`gl_forward(T, pf)` runs T rows at device position `*pos`:

    embed (Q4_K row, weightless RMSNorm)                       gl_embed
    x = norm(h) * w_attn -> int8                               gl_norm_quant
    per layer:
      [q k v gate] = x . W_qkvg            (8704 rows)         gl_gemv / k_pf_gemm
      QK-norm, RoPE (local), K/V -> cache, q -> fp16           gl_qk_prep
      attention, merge splits, * sigmoid(gate) -> int8         gl_attention
      y = a . W_o                                              gl_gemv / k_pf_gemm
      h += norm(y) * w_post_attn; x = norm(h) * w_ffn -> int8  gl_add_norm_quant
      decode:  gu = x . [W_gate; W_up]; silu(g) * u -> int8    gl_gemv, gl_swiglu_quant
      prefill: the same with SwiGLU + int8 in the epilogue     k_pf_gemm_swiglu
      y = . W_down                         (3 K slices)        gl_gemv / k_pf_gemm
      h += norm(y) * w_post_ffn; x = norm(h) * w_next -> int8  gl_add_norm_quant
    logits = softcap(x . lm_head), sampling                    gl_gemv, gl_softcap, k_sample

10 launches a layer (`gl_attention` is two), 524 a step. A decode window (T <= 16) uses the GEMVs; a prefill chunk (up to 4096 rows by default)
the GEMMs. Everything between the matmuls is the same kernels on both paths, and the residual stays fp32.

**Decode windows.** jade's verify-window design carries over and is simpler here: the model has no recurrent state, so a
window writes its K/V rows at their positions and a rejected draft is simply overwritten by a later window; "commit" is
the position advancing. The kernels take their positions from `*pos` on the device, so one captured graph per window
width serves every position of a 4096-token context bucket (the global layers' attention grid is sized per bucket).
Phase 2's window graph also computes the drafter's taps and context K/V (section 8) and samples every row.

**Prefill.** Chunks of `GLIMMER_PF_CHUNK` (4096) rows, in order, each a full forward at its position with the GEMMs;
attention reads the K/V written by earlier chunks and by the chunk itself. Correctness first: one lane, no overlap
between chunks, attention in one split per block of 8 rows. Only the last row's logits are computed (`--ppl` computes
all scored rows, in GEMMs of 512).

### Attention

`gl_attn_k`: block = (key split, K/V head, up to 8 rows); warp = one row = the 16 query heads of that K/V head for one
token, which is exactly one m16 tile of `mma.sync.m16n8k16` (fp16 in, fp32 accumulate), and all 16 rows share the
token's mask. Per 32-key tile staged in shared memory once for the block (cp.async, one tile ahead): S = Q K^T, mask
and scale into the log2 domain, online softmax (FlashAttention-2: P stays in registers and becomes the A fragments of
P V; V's fragments come from `ldmatrix.trans`). Splits write normalized partials with their max and sum; `gl_merge_k`
combines them, applies the sigmoid gate and quantizes for `o_proj`. Tiles and splits sit at absolute key positions
(tile k = keys 32k ..; a decode split = 2 tiles on local layers, 8 on global ones), so a row's arithmetic depends on
its position only, never on the window it is computed in (section 5). A scalar fp32 kernel (`GLIMMER_ATT_REF=1`) is
kept for A/B checks.

## 3. Weight format: NVFP4 (phase 3), the Q4_K GGUF still loads

Three checkpoints exist: BF16 (60 GB, does not fit), the official GGUF `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (15.7 GB,
QAT INT4 stored as Q4_K) and ModelOpt NVFP4 (17 GB with the vision tower: FFN W4A4, attention projections, embedding
and lm_head W4A16, all QAD-trained). Both 4-bit formats are 4.5 bits a weight, so decode reads the same bytes either
way; they differ in quality and in which tensor cores a prefill can use. Phases 1-2 served the Q4_K GGUF (one format,
kernels jade already had, llama.cpp on the same file as a second opinion: section 6); **phase 3 serves NVFP4**:

- **Prefill needs it.** At ~50 GFLOP a token, the TTFT targets need >= ~11K tok/s with overhead. Q4_K's int8 path
  cannot: even at 500 TOPS (jade's Q4_K GEMMs reach ~280) 4K tokens take 410 ms of matmuls alone. NVFP4's FFN (82% of
  the FLOPs) runs on the block-scaled FP4 mma (1970 TOPS peak, twice int8) with the activations quantized as the
  checkpoint was trained.
- **Quality is the same or slightly better.** fp32 references of all three checkpoints (`tools/glimmer_stream_ref.py`
  on the 3090, one layer at a time; the NVFP4 one quantizes the FFN inputs as served: gate/up per row, down with the
  checkpoint's static input scale) on the perplexity texts of section 6, and KL against BF16 over all 20,201 scored
  positions (`glimmer_quant_kl.py`):

  | | code | en | zh | corpus 4K | KL(BF16 \|\| x) | top-1 = BF16's |
  |---|---|---|---|---|---|---|
  | BF16 (reference) | 1.7867 | 11.187 | 5.8971 | 1.8186 | - | - |
  | NVFP4 reference | 1.8343 | 11.512 | 6.3390 | 1.8602 | 0.0313 | 95.56% |
  | **jade, NVFP4** | 1.8329 | 11.429 | 6.3857 | 1.8572 | | |
  | Q4_K reference | 1.8362 | 11.991 | 6.2228 | 1.8479 | 0.0326 | 95.10% |
  | jade, Q4_K | 1.8362 | 11.998 | 6.2083 | 1.8488 | | |

  NVFP4 is 4% closer to BF16 in KL and agrees on 0.46 points more top-1 tokens; perplexity is mixed (en +2.2% against
  Q4_K's +7.3%, zh +8.3% against +5.3%; mean over the four texts +3.8% against +4.3%). Meta reports 1.3% / 2.0% mean
  accuracy loss. The per-token dynamic scale of the trained recipe for the down projection's input instead of the
  static one is marginally better (corpus 1.8546 vs 1.8602, code 1.8393 vs 1.8343) but would need a second pass over
  the hidden rows at prefill; the static one is what vLLM serves.
- **Validation is statistical.** FP4 activations make an NVFP4 forward chaotic: any rounding difference upstream (fp16
  against bf16 attention inputs, another kernel's summation order) flips some FP4 roundings, each a whole FP4 step. So
  jade and the NVFP4 reference differ per prompt as two quantization draws do (KL 0.01-0.17 on the reference prompts,
  as large as between jade's own prefill and window paths), while perplexity matches within its noise (corpus
  1.8572 / 1.8602, the others within 0.6%). The kernels themselves are checked exactly (`tools/glimmer_nv4_test.cu`).
  The same chaos makes greedy continuations depend on a build's exact arithmetic, which moves the decode bench's
  per-prompt numbers between builds by more than the engine's speed does (section 14).

The Q4_K GGUF still loads (`--model FILE.gguf`): the phase-2 path, unchanged but for the shared kernels' changes.

## 4. K/V cache

fp16 K and V, `[slot][2 K/V heads][128]` per layer (1 KB a position a layer), position p at slot `p % ring`:

| layers | slots (`ring`) | at 128K context |
|---|---|---|
| 13 global | `max_ctx` (`GLIMMER_MAX_CTX`, default 131072) | 1.75 GB |
| 39 local | 2048 + prefill chunk (6144 with the default chunk) | 0.25 GB |

- **Global layers** need every position: a plain array. 13 KB a token across the 13 layers, so 256K takes 3.4 GB and
  1M 13.6 GB. With the NVFP4 checkpoint they can be NVFP4 instead (`GLIMMER_KV4`, by default past a 256K context):
  the checkpoint's QAT recipe trains exactly that ("unit global" KV: an e4m3 scale per 16 dimensions, K after the
  QK-norm, V as projected), 3.6 KB a token, 3.7 GB at 1M (section 13).
- **Local layers** need only the last 2048 positions, so a ring. A decode window of T rows needs 2048 + T - 1 slots
  (row t still reads positions written over by rows after it otherwise); a prefill chunk writes all its rows before its
  attention reads them, so it needs 2048 + chunk - 1. The ring is 2048 + chunk: 39 rings of 6144 cost 240 MB, so
  there is no reason to make the prefill attention read its own chunk from a separate buffer to save them.
- **fp16, not jade's bf16**: k is RMS-normalized (|k_i| <= sqrt(128)), q is 3.87 times that, and v stays far inside
  fp16's range, so fp16's 3 extra mantissa bits are free precision for the QK products.
- Positional writes make rejected verify rows harmless, and make a prefix checkpoint (phase 2) a matter of tokens:
  the global caches hold every position, and a local ring holds the right rows below p as long as no later prompt
  overwrote them (the condition jade's checkpoints already check, `kv[0, n)` equals the tokens).

Memory at the default context (Q4_K, phase 2): weights 15.7 GB (14.6 GiB; the embedding table stays on the device as
Q4_K rows, 0.76 GB), K/V 2.0 GB, buffers ~1 GB (mostly the 4096-row prefill chunk): 18.5 GiB in all. NVFP4 serving
(phase 3: 8192-row chunks, the drafter, the server's checkpoint slots): 20.1 GiB at 128K, 23.5 GiB at 1M (NVFP4 K/V).

## 5. Determinism

As in the Qwen4 path: no float atomics, every reduction in a fixed order. Two runs of the same prompt give bit-identical
logits, on the prefill path and on the window path (`GLIMMER_PREFILL=0`); the two paths differ from each other by
rounding (different kernels).

Unlike Qwen4's, Glimmer's decode windows are **width-invariant**: a row computes the same bits whether it is the only
row of a window or one of 16, and wherever in the window it sits. Every kernel between the matmuls works per row;
`gl_gemv` accumulates a token's sums in the same order for any width (its 8- and 16-row variants differ only in which
tokens they hold); attention's tiles and splits are at absolute key positions. So speculative decoding verifies exactly
what plain one-row decoding computes, and **greedy speculative output equals plain greedy output bit for bit** (as
does seeded sampling: a row draws with the uniform of (seed, position)). Checked through the server on the bench's 12
decode prompts and 4 sampled requests: identical text with and without speculation (section 10).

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

## 7. Cheap verify windows (phase 2)

A dense 30B step reads 14.9 GB of Q4_K weights, so a verify window of T rows should cost what one row costs; the
bandwidth floor is ~8.3 ms (1.79 TB/s). Window cost (`GLIMMER_TBENCH`: forward + head of T rows as one graph, 363-token
context, median of 20-30; "with drafter" adds the drafter's context K/V, as the serve loop runs it):

| T | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| phase 1 (jade's `k_gemv`) | 12.88 | 13.91 | 18.87 | 20.19 | 21.69 | 24.05 | 25.71 | 27.66 | 29.64 |
| + `gl_gemv` | 12.07 | 12.07 | 12.33 | 12.67 | 13.14 | 13.79 | 14.42 | 14.97 | 15.47 |
| + row kernels, RoPE table, splits, cp.async | **9.95** | 9.95 | 10.24 | 10.59 | **11.05** | 11.71 | 11.97 | 12.31 | **12.57** |
| with drafter (the policy's table) | 10.07 | 10.08 | 10.38 | 10.71 | 11.18 | 11.83 | 12.10 | 12.46 | 12.75 |

At 16K context: 10.25 / 11.40 / 13.27 ms (T = 1 / 8 / 16). The plain decode loop (one row a pass) runs at ~97 tok/s
through the server, against llama.cpp's 90 and vLLM's 82 without drafts.

**`gl_gemv` (`glimmer_gemv.cu`).** jade's generic GEMVs were the cost: the dp4a kernel issues another set of loads per
activation row, the tensor-core one loads fragments straight from global memory (8 rows x 32 bytes an instruction,
L1-bound), and K = 19968 (down) had no tensor-core path. `gl_gemv` follows the Qwen4 path's `gemv_mmp_k` for Q4_K:
tokens in M (`mma.sync m16n8k32 s8`, A = 16 activation rows, B = 8 weight rows), persistent blocks (one per SM) that
bulk-copy their 8-row tiles into shared memory two ahead (TMA + mbarrier), the first two before the grid-dependency
wait. The K range is cut into slices of 26 super-blocks (6656 columns; or all 4096): 13 warps, each owning 2
super-blocks, keep their activation fragments in registers for the whole kernel, the activations' per-32 scales and
sums sit in shared memory; a Q4_K chunk of 32 columns is one mma, scaled by dx * d * sc and corrected by dmin * m *
sum(x). Down (3 slices) and the drafter's fc (5) write partial outputs that their consumer adds in slice order.
Validated: KL against the Q4_K reference 7.8e-4 (p64) / 2.1e-4 (p2304), as phase 1's path.

**The small kernels.** `GLIMMER_SKIP` (drop a kernel group, measure the graph) showed 2.1 - 2.9 ms of a window in the
kernels between the GEMVs, 1.07 ms of it in the 104 add-norm kernels (7.7 us each, vs a 0.46 us launch floor): four
dependent memory round trips (y, then h after a block reduction, then the weights, then a shuffle-heavy quantization).
Now every row kernel loads all it needs in one round trip (the weights before the PDL wait), holds float4 columns
and quantizes in 8-lane groups (3.0 us). QK prep took its RoPE angles from double-precision sincos inline (1/64 rate on
this GPU: 8.5 us a launch at T = 8); a table filled once with the same arithmetic gives the same bits. Local-layer
attention splits shrank to 64 keys, K/V tiles are staged one ahead with cp.async, and the small kernels before each
GEMV prefetch its first rows into L2 (`GLIMMER_PF`, ~0.1 ms).

What is left above the floor (T = 1 / 8 / 16 at short context): attention 0.34 / 0.86 / 1.04 ms, the other small
kernels ~0.4 ms, and the GEMVs' fixed cost per launch (260 launches; a 16-row window also pays ~0.9 ms for every
block re-reading the 16 activation rows from L2, `gl_gemv`'s 16-row variant). Tried and dropped: an L2 prefetch of the
tiles past the shared-memory stages inside `gl_gemv` (slower at every depth), deeper local splits (1 tile) or shallower
global ones (4 tiles: faster at short context, slower at 16K).

## 8. DFlash-2 (phase 2)

`Muse-Glimmer-1.5-30B-assistant`, from `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (the QAT INT4 drafter as Q4_K;
its conv and selector projections BF16, requantized at load: conv kernel projections to Q4_K for `gl_gemv`, acceptance
unchanged against Q8_0; the selector's hidden projection to Q8_0). The computation follows vLLM's `qwen3_dflash2.py`
and llama.cpp's `dflash2.cpp`, which agree:

- **Taps**: the target's residual after layers 1, 13, 25, 37, 49 (0-based). The GGUF's `dflash.target_layers` [2, 14,
  26, 38, 50] are the *inputs* of those layers (llama.cpp's `t_layer_inp`; vLLM captures `layer_idx + 1` from the
  config's [1, 13, 25, 37, 49]). Concatenated in that order (33280 columns), int8 per 32.
- **Context K/V** of a position: c = RMSNorm(fc . taps) * hidden_norm (`enc.output_norm`); per layer k = k_norm(rms per
  head) of k_proj c with NeoX RoPE (theta 5e5), v = v_proj c (8 K/V heads x 128), fp16, by position mod 4096. Computed
  for every verify row inside the window graph (one stacked [k; v] matrix of all 5 layers), and for the last 2048
  positions of a prefill. A rejected row's entries sit at positions the next block or window writes again before any
  draft reads them: drafts read context keys below their anchor only.
- **Block**: the pending token and 15 mask tokens (201818) at positions p .. p + 15; the input is the target's *raw*
  token row (the drafter shares the embedding module, not the target's weightless norm). 5 layers of the target's
  width (32 query / 8 K/V heads, SwiGLU 19968), each sub-block wrapped in the grouped dynamic conv (2 taps, groups of
  16, coefficients from the sub-block's normed input, row % 16 the in-block position); attention non-causal over the
  block plus the context keys of each row's 2048-key window (tensor cores: a warp is one query head over the 16 rows).
- **Candidates**: rows 1..15 through the target's lm_head, raw logits (no softcap or scale: the drafter config sets
  none), top 16 each; the selector's greedy walk scores unary + <A[prev] * W_h h, B[cand]> (rank 256, prev = the anchor
  for slot 0) and gives each slot a confidence (the pick's softmax probability over the 16).

A draft is one CUDA graph, ~1.85 ms (2.2 GB of weights; the lm_head over 202048 rows is 0.48 ms of it). A reduced draft
vocabulary was considered: Qwen4's frequency list mapped into Glimmer's vocabulary covers only 93-96% of the generated
tokens, too many lost drafts for 0.3 ms.

**The loop** (`gl_pass`): a prompt-lookup match of 8+ tokens is verified as is (`pol_lookup` sizes it); otherwise
DFlash-2 drafts 15 and `pol_window` picks how many to verify (expected tokens per ms over the fixed cost table of
section 7 plus the draft, confidences calibrated per request). On the chat and think prompts the policy beats every
fixed draft count from 3 to 15.

Tokens a pass (glimmer_bench.py's prompts, 400 tokens, greedy; vLLM's mean acceptance length with DFlash-2 at 15
drafts in brackets):

| | prompts | mean |
|---|---|---|
| think | 4.35, 3.15, 3.85, 3.01 | 3.6 (3.4) |
| chat | 1.92, 2.84, 2.48, 2.33 | 2.4 (2.3) |
| edit | 7.02, 6.90, 4.60, 4.65 (with lookup) | 5.8 (4.4) |

## 9. Serving (phase 2)

`jade --model FILE.gguf --draft DFLASH.gguf --serve` speaks protocol v1 ([serve-protocol.md](serve-protocol.md)):
per-request sampling (`k_sample`, temperature / top-p / top-k, uniforms from (seed, position)), stop ids (always
`<|end_of_text|>` 200001 and `<|eot|>` 200008), cancel, length and context limits, one `T` line per pass. The server
(`JADE_FAMILY=glimmer`, `server/glimmer_chat.py`) renders the official chat template (`ref/glimmer`), maps
`reasoning_effort` low / medium / high / xhigh to "Reasoning strength: 8 / 32 / 256 / 512" (off reads as low, as the
bench does), and parses the reply's channels: `to=self` -> reasoning, `to=user` / `to=commentary` -> content, any other
recipient -> an ATEM tool call (`<atem:invoke name=..>` with `<atem:parameter>`s, typed by the tool's schema). The four
framing tokens reach the parser as marks of their own, never as text.

**Prefix reuse.** No recurrent state: a checkpoint is a token sequence the cache still holds, plus copies of what the
rings forget, the 39 local layers' and the drafter's K/V of the 2048 positions below it (78 + 40 MB a slot). A slot is
restored when its tokens are a proper prefix of the prompt, `kv[0, n)` still equals them and they were computed with
the same prefill cuts (`kv_at`, as `serve.c`). Slots: the prompt's end and, after the reply, prompt + reply (4, LRU),
and the server's shared prefixes (`ck=`, the end of the system turn; 3). A second turn reuses prompt + reply whole (the
template re-renders the reply as the same ids); a new session reuses the system turn.

## 10. Results (phase 2)

glimmer_bench.py, unchanged, through the server (`jade-glimmer-p2c`, RTX 5090; the other engines from
`~/glimmer/results/summary.md`):

| | think | chat | edit | TTFT 4K | 16K | 64K |
|---|---|---|---|---|---|---|
| **jade** | **273** | **181** | **414** | 887 ms | 3.72 s | 17.37 s |
| target (best engine) | 234 (vLLM) | 165 (vLLM) | 354 (vLLM) | 380 ms (muse) | 1.63 s (muse) | 8.35 s (muse) |
| llama.cpp, DFlash 15 | 200 | 137 | 297 | 955 ms | 3.80 s | 16.68 s |
| muse-inference NVFP4, DFlash 15 | 213 | 153 | 345 | 380 ms | 1.63 s | 8.35 s |
| vLLM NVFP4, DFlash 15 | 229 | 165 | 354 | 413 ms | 1.80 s | 9.01 s |
| jade phase 1 (CLI, no drafts) | 78 | 78 | 78 | 0.86 s | 3.70 s | 17.8 s |

Decode beats all three targets (+17%, +10%, +17%). TTFT is phase 1's (prefill is phase 3's work).

Quality checks:
- greedy and seeded output identical with and without speculation, through the server: the bench's 12 decode prompts
  (400 tokens) and 4 sampled ones (temperature 0.8, top-p 0.95, fixed seeds), 16 / 16; and in the CLI, plain vs
  `--spec`;
- repeatable: the same 16 requests twice, identical (a request served from a restored prefix and a fresh one too);
- the window path against the Q4_K reference after all kernel changes: KL 8.4e-4 (p64) / 1.5e-4 (p2304), top-1 62/64
  and 64/64;
- the bench's code questions (`merge_intervals` with asserts, the `malloc(strlen(s))` off-by-one, the 2nd-largest order
  per customer in SQL): correct answers; a tool call (`get_weather`) and a commentary message parse as such; a second
  conversation turn reuses prompt + reply (359 of 378 tokens).

## 11. The NVFP4 path (phase 3)

**Loading** (`--model DIR`, `gl_load_nv`): the safetensors shards of the ModelOpt checkpoint. A matrix row on the
device is `[e2m1 codes, cols / 2 bytes | e4m3 block scales, cols / 16 bytes]`, plus the fp32 tensor scale
(`weight_scale_2`, shared by the stacked [q; k; v; gate] and [gate; up] as the checkpoint states and the loader checks).
q / k rows are permuted to the interleaved RoPE layout as llama.cpp's converter does, so every kernel after the matmuls
is the Q4_K path's; the four layer norms become 1 + w; QK-norm weights are synthesized. The W4A16 matrices (attention
projections, lm_head) have their codes permuted inside each 64-value chunk into the fp16 mma fragment order
(`gn_perm`), so a lane's two 32-bit words hold exactly the bytes its fragments need. The vocabulary for printing comes
from `tokenizer.json`.

**Activations, per the checkpoint's recipe.** The FFN's input is NVFP4 with a dynamic per-row global scale (2688 /
row amax), written by the norm after o_proj; the down projection's input is NVFP4 with the layer's static global
scale (`input_scale`), quantized in the gate/up GEMM's epilogue at prefill and by `gl_swiglu_f4` at decode (the same
values). The attention projections and lm_head take fp16 rows: with a power-of-two row scale at prefill (|h| <= 1/4, so
the GEMM's fp16 partial sums cannot overflow), unscaled at decode (fp32 accumulation). Products:

| | W4A4 (gate/up, down) | W4A16 (q/k/v/gate, o, lm_head) |
|---|---|---|
| instruction | `mma.sync.m16n8k64 kind::mxf4nvf4 scale_vec::4X` (both operands' e4m3 scales applied by the tensor core) | `mma.sync.m16n8k16` f16: weights dequantized in registers (`cvt e2m1x2 -> f16x2` x the scale: exact) |
| decode GEMV | gl_gemv's design (tokens in M, 8 weight rows a tile, persistent, bulk copies, activations in registers): 1 slice of 6656 (gate/up), 3 (down) | the same; 2 K slices (fp16 fragments of a whole K would not fit the registers), added by the consumer |
| prefill GEMM | 256 rows x 128 tokens, 128-value stages through a 2-slot ring (TMA, 64B swizzle; scales by cp.async), 8 warps of 64 x 64 | 256 x 128, 64-value stages; each stage's 4 mmas accumulate in fp16 (twice the fp32-accumulating rate) and are added to fp32 |
| prefill speed (4096 tokens) | gate/up 1240, down 1340 TOPS | 347-354 TFLOPS |

The W4A4 GEMM is bound by its loads (without its mmas it ran as long): two ring slots instead of three loaded it faster
(990 -> 1240-1340 TOPS). A 2-CTA cluster sharing the weight tile by TMA multicast (half the weights' L2 traffic)
deadlocks on this GPU (the same cluster without multicast runs; ptxas warns that multicast on sm_120a is not meant to
be fast), so it is not used. Decode windows (graph, T = 1 / 8 / 16, with the drafter's context): **9.61 / 10.43 /
11.23 ms** against Q4_K's 10.07 / 11.18 / 12.75: the W4A4 GEMV's cost hardly grows with the width, and deeper rings
(5 tiles for W4A16, 3 / 2 for W4A4) issue more before the grid-dependency wait.

**The drafter** stays the dflash GGUF (Q4_K, QAT INT4): its target-side reads (the token rows, lm_head on its 15
candidates) are the NVFP4 target's. Acceptance on the bench's prompts is the same as on the Q4_K target (CLI, 400
tokens: think 3.64 / chat 2.44 / edit 5.66 tokens a pass against 3.60 / 2.39 / 5.79), above vLLM's with its own NVFP4
drafter (3.4 / 2.3 / 4.4). Speculative greedy output equals plain greedy output bit for bit, as in phase 2.

## 12. Prefill (phase 3)

One lane, chunks of 8192 rows (`GLIMMER_PF_CHUNK`; a 4K prompt is one chunk), every layer as in section 2 with the
GEMMs of section 11 and the prefill attention `gl_pf_attention` (`glimmer_pfattn.cu`):

- an item is 12 tokens x one K/V head (a warp = one token's 16 query heads = one m16 tile, q fragments in registers);
  items come from an atomic counter, the latest tokens (the most keys) first, to one persistent block an SM;
- K and V in 64-key tiles at absolute positions, staged one ahead; Q K^T in fp16 partial sums of 32 dimensions added to
  fp32 scores, P V of a tile's 64 keys in fp16 (P x 2^-6, so a partial stays within max |v|) folded into the fp32
  output with the online-softmax rescale; masks only on tiles that cross a row's range;
- output within 1.6e-3 of a double softmax on random inputs (the decode kernel: 1e-4; bf16 rounding is 4e-3).

Two lanes (Qwen4's wavefront) were not needed: the dense GEMMs fill the GPU, and the kernels between them are ~10%
of a chunk. Prefill time by kernel group (CLI, events, 4K / 16K / 64K tokens, ms):

| | qkvg | o_proj | gate/up | down | attention local / global | norms, QK prep, merge | total |
|---|---|---|---|---|---|---|---|
| 4K | 79 | 36 | 102 | 49 | 18 / 8 | 34 | 325 |
| 16K | 311 | 147 | 406 | 210 | 91 / 119 | 140 | 1426 |
| 64K | 1266 | 595 | 1640 | 854 | 397 / 1966 | 562 | 7281 |

How it got there (TTFT through the server, 4K / 16K / 64K): phase 2 887 ms / 3.72 s / 17.4 s; NVFP4 GEMMs (fp32
accumulation in W4A16) 383 ms / 1.68 s / 9.05 s; fp16-accumulated W4A16, the prefill attention, 2-slot rings and
8192-row chunks **343 ms / 1.48 s / 7.48 s**. Perplexity was rechecked after each step (corpus 1.8519-1.8597).

## 13. Long context (phase 3)

- **NVFP4 K/V for the global layers** (`GLIMMER_KV4`, default past 256K): QK prep quantizes K and V per 16 dimensions
  with a unit global scale (the checkpoint's trained recipe); both attention kernels load a tile's codes into registers
  one tile ahead and dequantize them into the fp16 shared-memory tile after the current tile's math, so it decodes as
  fast as fp16 K/V. Perplexity: 4K chunks 1.8572 -> 1.8609, one 128K chunk (65K tokens scored) 1.6616 -> 1.6649.
  1M tokens take 23.5 GiB beside the weights, the drafter and the server's checkpoint slots.
- **Decode splits.** Past 16K keys the global layers' splits grow (32 tiles to 128K, 128 beyond; `gl_gsplit_*`, still at
  absolute positions, so windows stay width-invariant), and a merge of many splits takes them in 8 warps by absolute
  group (`gl_merge2_k`): at 128K the merge went from 2.6 to 0.32 ms a one-row window.

Decode window cost (ms, graph, with the drafter's context; K/V fp16 up to 128K, NVFP4 at 256K):

| context | T = 1 | T = 8 | T = 16 |
|---|---|---|---|
| 2K | 9.61 | 10.43 | 11.23 |
| 16K | 9.75 | 10.75 | 11.88 |
| 64K | 10.35 | 11.73 | 13.41 |
| 128K | 10.95 | 12.51 | 14.91 |
| 256K | 13.69 | 16.70 | 19.76 |

(256K was measured before the last GEMV ring change, which took ~0.4 ms off the others.) Prefill: 128K 18.6 s,
256K 56 s, 512K 193 s, 1M 690 s (the global layers' attention is quadratic). Speculative output equals plain greedy
at 64K with either K/V format.

**Needle** (`~/glimmer/p3/needle.py`: a passphrase in a C comment inside the bench corpus, the question after it, through
the server, reasoning low): 128K and 256K at depths 0.1 / 0.5 / 0.9, 512K and 1M (the corpus repeated) at 0.5: **8 / 8
found**, with NVFP4 K/V.

## 14. Results (phase 3)

glimmer_bench.py, unchanged, through the server (`jade-glimmer-p3`, NVFP4 checkpoint, the dflash GGUF drafter, default
settings; the other engines from `~/glimmer/results/summary.md`):

| | think | chat | edit | TTFT 4K | 16K | 64K |
|---|---|---|---|---|---|---|
| **jade, phase 3** | **257** | **186** | **450** | **343 ms** | **1.48 s** | **7.48 s** |
| target (best engine) | 234 (vLLM) | 165 (vLLM) | 354 (vLLM) | 380 ms (muse) | 1.63 s (muse) | 8.35 s (muse) |
| jade, phase 2 (Q4_K) | 273 | 181 | 414 | 887 ms | 3.72 s | 17.37 s |
| muse-inference NVFP4, DFlash 15 | 213 | 153 | 345 | 380 ms | 1.63 s | 8.35 s |
| vLLM NVFP4, DFlash 15 | 229 | 165 | 354 | 413 ms | 1.80 s | 9.01 s |
| llama.cpp, DFlash 15 | 200 | 137 | 297 | 955 ms | 3.80 s | 16.68 s |

Decode +10% / +13% / +27% over the targets, TTFT 10% / 9% / 10% below them. Against phase 2, decode moved by the text
the model generates more than by the engine (windows are cheaper, section 11): the chaotic FP4 activations (section 3)
give different greedy continuations, and with them different draft acceptance (think's first prompt: 4.35 tokens a
pass with one build, 3.33 with the next, the same prompts and the same speed a window). An earlier build measured
274 / 183 / 394.

Quality checks:
- speculative greedy output equals plain greedy (CLI, chat prompts at short context and a 64K prompt; fp16 and NVFP4
  K/V); the CLI is deterministic run to run;
- perplexity and KL against BF16 (section 3); generations coherent (the chat prompts of section 6: GIL, haiku with
  syllable counting, linked-list reversal, the Great Wall in Chinese);
- the bench's code questions answered correctly (`merge_intervals` with asserts, the `malloc(strlen(s))` off-by-one with
  the fix, the 2nd-largest order per customer in SQL);
- Qwen4 unchanged: logits and ids bit-identical to the production binary, plain and speculative.

## 15. Image input (phase 3)

`JADE_VISION=1` with `JADE_FAMILY=glimmer` loads the checkpoint's perception encoder into the server
(`server/glimmer_vision.py`), on the second GPU (`JADE_VISION_DEVICE`, cuda:1 = the 3090), from the BF16 checkpoint's
weights (`JADE_GLIMMER_VISION_WEIGHTS`). The modules are transformers' own (`MuseGlimmerVisionModel`: a 50-layer
ViT-G/14 of width 1536 with windowed and full attention and 2-D RoPE; the adapter; the projection to 6656; the
weightless RMSNorm), so transformers >= 5.27 must be importable (`JADE_GLIMMER_TRANSFORMERS`: a directory put first on
sys.path). Preprocessing is `MuseGlimmerImageProcessor`'s without torchvision: RGB, the aspect-preserving resize to
whole 28-pixel cells under the 4096-row cap (Pillow's LANCZOS), mean = std = 0.5, 14-pixel patches.

- The chat template writes `<|patch|>` for an image part; the server expands it to `<|image_start|>`, one `<|patch|>`
  per encoder row, `<|image_end|>` (the checkpoint's processor) and writes the rows (bf16) into an `img=` file
  (serve protocol: `MGIMG1`). The engine maps the k-th run of `<|patch|>` ids to image k's rows: the embedding kernel
  reads a mapped position's row instead of its token's (the HF model scatters the encoder's rows over the embeddings
  the same way). Checkpoints never cover an image position (the ids say nothing of the image): a prompt with images
  reuses at most the prefix before its first one.
- Accuracy: in fp32 (the default) the rows match transformers' fp32 forward (cosine >= 0.99999, relative L2 1.7e-3);
  in bf16 some rows drift (cosine down to 0.35), TF32 to 0.965 (`JADE_VISION_DTYPE`). Time on the 3090: 0.36 s for a
  640 x 420 image (345 rows), 6.4 s at the 4096-row cap (bf16: 0.13 / 1.6 s).
- Checked through the server: shapes, colors and text of a drawn image; a landscape photo (Mount Fuji at dusk, its
  reflection); the jade README poster read back in full (title, every number of its charts).

Video input is refused (the template's `<|video|>`, frame sampling and the video tokens are not implemented).

## 16. Known gaps

- **Video input**, and images through the Q4_K GGUF (the mmproj GGUF is not loaded).
- **Prefill**: the W4A4 GEMM is bound by L2 traffic (1240-1340 TOPS of 1970); TMA multicast across a cluster, the usual
  fix, deadlocks here. The W4A16 GEMM runs at ~70% of the fp16-accumulating peak (dequantization and the fp32 folds).
  The norms (~7%) could be fused into the GEMMs' consumers. The global layers' attention dominates past 64K (the
  prefill attention reaches ~240 TFLOPS of a 335 TFLOPS mixed peak).
- **Decode**: the window's small kernels (~1.5 ms of ~9.6), the W4A16 GEMVs' two K slices (~1.1-1.3 TB/s against 1.6 for
  W4A4). The NVFP4 drafter (`Muse-Glimmer-1.5-30B-NVFP4-assistant`, W4A16) is not wired in: the INT4 one accepts as
  much on this target.
- **Validation**: FP4 activations rule out per-prompt logit agreement with a reference (section 3); checks are
  statistical (perplexity, KL over 20K positions) plus exact kernel tests.
- **sm_120 only**, like the rest of jade (`sm_120a` for the Glimmer kernels).

## 17. Final comparison

A same-session rerun of all four engines on the 5090 (2026-12-18, ~25 minutes), so that thermal and clock state cannot
explain the differences: jade, vLLM, muse-inference, llama.cpp, then the same order again, then a no-draft round, then
a third round of jade and vLLM (jade's TTFT and 32K decode moved by more than 3% between rounds 1 and 2). Each engine runs
its phase-0 best configuration (vLLM nightly NVFP4 + DFlash 15 with the PR #75696 model file; muse-inference NVFP4 +
DFlash 15; llama.cpp Q4_K + DFlash-2 n-max 7) and jade runs this branch's NVFP4 path with the INT4 drafter, defaults.
glimmer_bench.py unchanged; the 32K decode is a ~32.7K-token prompt then 400 tokens (`bench/longctx_decode.py`).
Everything (per round, GPU power and clocks, VRAM, the scripts) is in `~/glimmer/results/summary-final.md` and `~/glimmer/final/`.

Mean of the rounds (decode tok/s; no-draft = plain greedy decode, one round):

| | think | chat | edit | TTFT 4K | 16K | 64K | no-draft think / chat / edit | 32K decode |
|---|---|---|---|---|---|---|---|---|
| **jade** | **257.1** | **185.7** | **449.6** | **348 ms** | **1.50 s** | **7.57 s** | **105.0 / 103.2 / 103.0** | **242.2** |
| vLLM | 229.5 | 164.8 | 354.5 | 412 ms | 1.80 s | 9.02 s | 81.9 / 80.5 / 73.3 | 117.9 |
| muse-inference | 212.2 | 152.9 | 343.5 | 397 ms | 1.68 s | 8.56 s | 88.9 / 87.5 / 86.7 | - |
| llama.cpp | 211.3 | 145.3 | 320.8 | 947 ms | 3.80 s | 16.70 s | 90.3 / 88.6 / 87.0 | - |
| jade's margin | +12.0% | +12.7% | +26.8% | 14% faster | 12% faster | 13% faster | +16% / +16% / +18% | 2.05x |

(Margins are against the best other engine per column: vLLM for decode and the 32K decode, muse for TTFT, llama.cpp
for no-draft decode.)

- Phase 3's numbers reproduce: 257 / 186 / 450 and 341-351 ms / 1.47-1.52 s / 7.42-7.65 s. Decode varies by 0.2% or less
  between rounds for every engine; TTFT by up to 3.6% for jade (round 1 on a cold GPU at 69 C, rounds 2-3 within 0.7%),
  2% for the others. The 32K decode varies with the prompt's nonce (the text, and with it the acceptance): 208-294 tok/s
  a request for jade, 107-135 for vLLM.
- Plain decode is 103-105 tok/s, 16-18% above llama.cpp, the fastest other one without drafting; vLLM is slowest without drafting (73-82).
- At 32K jade keeps its short-context decode speed, while vLLM's halves (229 -> 118 tok/s).
  jade's TTFT at 32.7K is 3.31 s against vLLM's 3.92 s.
- Power: 445-490 W at 2780-2850 MHz SM for every engine on short-context decode (jade 451-478 W, vLLM 445-455 W); jade's 32K
  decode reaches the 575 W limit (~550 W mean, SM 2390-2580 MHz). Per joule jade is still ahead (think 0.55 tok/J against
  vLLM's 0.51; 32K 0.44 against 0.26). Peak VRAM: jade 21.5 GiB, llama.cpp 20.3, vLLM 29.6 and muse 30.4 (both
  reserve the card up front).
- Quality: the 3 code questions are answered correctly by all four engines, and every decode output is coherent. jade's
  DFlash output equals its plain greedy output on all 12 decode prompts (vLLM 0 / 12, muse 0 / 12, llama.cpp 7 / 12).
  jade's NVFP4 text differs from the Q4_K engines' (FP4 activations, section 3), at equivalent quality: KL against BF16
  0.0313 for NVFP4, 0.0326 for Q4_K.

jade wins every speed metric measured. Where it does not lead: peak VRAM (llama.cpp's Q4_K is 1.2 GiB smaller) and
power (at short context it draws ~3-5% more than vLLM, though it gets more tokens per joule; at 32K it runs at the power limit).
