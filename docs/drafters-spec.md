# Qwen4-35B-A3B drafters: native MTP layer and RadixArk DFlash2

Spec compiled 2026-12-10 from public sources. Every claim cites its source. Anything I
inferred rather than read in code is marked **UNVERIFIED**.

Pinned source revisions (all fetched 2026-12-10):

| Tag | Repo / commit |
|---|---|
| `[HF-Q4]` | https://huggingface.co/Qwen/Qwen4-35B-A3B (`config.json`, `model.safetensors.index.json`, safetensors headers) |
| `[HF-DF]` | https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 (`config.json`, `README.md`, `model.safetensors` header) |
| `[vLLM]` | https://github.com/vllm-project/vllm/tree/db95b5286215701ecb79dc8fd38dfbe3bdb4e88a |
| `[SGL]` | https://github.com/sgl-project/sglang/tree/249df173eac15813476a679f7c784f8b64ab984d |
| `[LCPP]` | https://github.com/ggml-org/llama.cpp/tree/62e9a6c5690a52758c4c0e0ae2512b3f5ddb6d1c |
| `[HF-TF]` | https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py |
| `[SF]` | https://github.com/sgl-project/SpecForge/tree/f0131016d5a04440548a7ac2c9e6b87ac213fdd2 |

Notation: `H = 2048` (hidden), `HC = 4` (`hc_count`), `R = 256` (`hc_lowrank`), `T` = tokens.
"Multi-stream" tensors are `[T, HC*H] = [T, 8192]`, **stream-major** (`HC` outer, `H` inner):
stream `s` is columns `s*2048 .. s*2048+2047` (`[vLLM] vllm/models/qwen4_exp/common/hyperconnection.py`
docstring: "HC outer, HS inner — checkpoint-native layout").

---

## 0. Shared building block: the gated hyper-connection (HC)

The MTP layer reuses the trunk's HC primitive. Written out here so the MTP section can
refer to it. Three independent implementations agree: `[HF-TF]` `Qwen4MoeTextGatedResidual`
(lines ~1494-1525), `[vLLM]` `vllm/models/qwen4_exp/common/hyperconnection.py` `GatedResidual`,
and `[LCPP]` `src/models/qwen4exp.cpp` `build_hc_mix` / `build_hc_combine`.

Per HC module: `hc_norm.weight [8192]`, `input_mix_weight_down [R, 8192]`,
`input_mix_weight_up [8192, R]`, and (except for the final "head" mixer)
`block_inject_weight [HC, 8192]` (shapes from `[HF-Q4]` safetensors headers).

```
# X: [T, 8192] multi-stream residual
mix(X):
  Xn[s]  = rms_norm(X[s]) * (1 + hc_norm.weight[s*H:(s+1)*H])   # RMS per stream (over 2048),
                                                                # affine per element of 8192 (Gemma 1+w)
  lo     = silu( (Xn @ input_mix_weight_down^T) / HC )          # [T, R]
  gate   = sigmoid( lo @ input_mix_weight_up^T )                # [T, 8192]
  y      = mean_s( gate[s] * Xn[s] )                            # [T, 2048]  block input
  inj    = (Xn @ block_inject_weight^T) / HC                    # [T, HC]  (absent for head mixer)
  return y, inj

combine(X, block_out, inj):   # block_out [T, 2048]
  X'[s] = X[s] + block_out * 2*sigmoid(inj[s])
  # if inj is None (vLLM "unit-weight combine"): X'[s] = X[s] + block_out
```

- `hc_per_branch_norm=True` for every Qwen4 HC module, i.e. normalize each 2048-stream separately
  with a full 8192 affine (`[vLLM] vllm/models/qwen4_exp/nvidia/model.py` ~L348-356 and `nvidia/mtp.py`
  `hc_config`; `[vLLM] nvidia/ops/hc.py` `_grouped_gemma_rmsnorm_kernel`; `[LCPP] qwen4exp.cpp`
  `build_hc_mix`: "grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma").
- Gemma `(1+w)` affine in the HF checkpoint; **llama.cpp's converter folds `+1` into every tensor whose
  name ends in `norm.weight`** (except `linear_attn.norm.weight`) (`[LCPP] conversion/qwen.py` L483-484;
  `qwen4exp.cpp` comment "the converter folded each gamma to (1 + w)"). So in a llama.cpp GGUF,
  `hc_*_norm`, `nextn.enorm`, `nextn.hnorm`, `nextn.hc_head_norm` are already `1+w` and are used as plain
  multipliers. Check your own loader treats them the same way you treat the trunk `hc_attn_norm`.
- The `1/HC` scaling is applied to both the down projection (before SiLU) and the inject logits
  (`[LCPP]`: "both lo and inject use 1/hc"; `[vLLM] nvidia/ops/hc.py` `_hc_silu_kernel` divides by `HC`,
  `_hc_combine_kernel` does `2.0 * tl.sigmoid(inj / HC)`).
- A layer = `X, y, inj_a = attn_hc.mix(X)`; `a = attn(y)`; `X = combine(X, a, inj_a)`;
  `y, inj_f = mlp_hc.mix(X)`; `m = moe(y)`; `X = combine(X, m, inj_f)` (`[LCPP] qwen4exp.cpp` trunk loop
  ~L505-560; vLLM fuses each combine into the next mix, `nvidia/model.py` `Qwen4ExpDecoderLayer.forward`).
- MoE block output = `routed + sigmoid(shared_expert_gate(y)) * shared_expert(y)` (`[vLLM] nvidia/ops/hc.py`
  `GatedSharedMoEOutput`; `[HF-TF]` L743).
- Trunk start: `X0 = [emb, emb, emb, emb]` (`[LCPP]` "the wide residual starts as hc identical copies of the
  embedding"; `[HF-TF]` L1665 `repeat(1,1,hc_count)`). Trunk end: there is **no separate final RMSNorm**;
  the final mixer `hyper_connection_mixer` (`mix` without inject) is the output norm, then `lm_head`
  (`[LCPP]` "the final mixer is the output norm: there is no separate one"; `[HF-Q4]` index has no
  `model.language_model.norm.weight`).

---

## 1. Qwen4 native MTP layer (`blk.40`, `nextn_predict_layers = 1`)

### 1.1 Config facts (`[HF-Q4]` `config.json` → `text_config`)

```
"mtp": {"hybrid": true, "layer_types": ["full_attention"], "mtp_use_hidden_state_from_layer": null,
        "num_hidden_layers": 1, "rope_theta": 10000000},
"mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false,
"hc_count": 4, "hc_lowrank": 256, "hidden_size": 2048, "head_dim": 256,
"num_attention_heads": 16, "num_key_value_heads": 2, "partial_rotary_factor": 0.25,
"rope_parameters": {"mrope_interleaved": true, "mrope_section": [11,11,10], "rope_theta": 10000000, ...},
"indexer_n_heads": 4, "indexer_head_dim": 128, "indexer_budget": 2048, "indexer_compress_ratio": 4,
"num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
"shared_expert_intermediate_size": 512, "output_gate_type": "sigmoid", "rms_norm_eps": 1e-06,
"tie_word_embeddings": false
```

`mtp_use_dedicated_embeddings: false` → the MTP layer uses the trunk's `embed_tokens` (`token_embd`)
and the trunk's `lm_head` (`output.weight`). vLLM installs both from the target
(`[vLLM] nvidia/mtp.py`: "Installed from the target by `load_eagle_model`"; `has_own_embed_tokens = False`).
SGLang builds an `lm_head` named `model.shared_head.head` that is loaded from the target head
(`[SGL] python/sglang/srt/models/qwen4_exp_mtp.py`).

### 1.2 Checkpoint tensors → GGUF names → shapes

Shapes read from the `[HF-Q4]` safetensors headers (PyTorch `[out, in]`). GGUF mapping from
`[LCPP] conversion/qwen4exp.py` (`_MTP_EXTRA`, `modify_tensors`) and `gguf-py/gguf/tensor_mapping.py`.

| HF checkpoint name | shape | GGUF (`blk.40.` prefix) | note |
|---|---|---|---|
| `mtp.pre_fc_norm_embedding.weight` | [2048] | `nextn.enorm` | Gemma, GGUF has `+1` folded |
| `mtp.pre_fc_norm_hidden.weight` | **[8192]** | `nextn.hnorm` | Gemma, **one RMS over all 8192**, GGUF `+1` folded |
| `mtp.fc_embedding.weight` | [2048, 2048] | `nextn.eh_proj` cols 0..2047 | |
| `mtp.fc_hidden.weight` | [2048, 2048] | `nextn.eh_proj` cols 2048..4095 | shared by all 4 streams |
| `mtp.hyper_connection_mixer.hc_norm.weight` | [8192] | `nextn.hc_head_norm` | per-stream RMS, GGUF `+1` folded |
| `mtp.hyper_connection_mixer.input_mix_weight_down.weight` | [256, 8192] | `nextn.hc_head_down` | |
| `mtp.hyper_connection_mixer.input_mix_weight_up.weight` | [8192, 256] | `nextn.hc_head_up` | |
| `mtp.layers.0.attn_hyper_connection.{hc_norm,input_mix_weight_down,input_mix_weight_up,block_inject_weight}` | [8192],[256,8192],[8192,256],[4,8192] | `hc_attn_{norm,down,up,inject}` (or merged `hc_attn_down_inject`) | |
| `mtp.layers.0.mlp_hyper_connection.*` | same | `hc_ffn_*` | |
| `mtp.layers.0.self_attn.q_proj.weight` | [8192, 2048] | `attn_q` | 16 heads × 256 × 2 (query + sigmoid output gate), same as trunk full-attn layers |
| `mtp.layers.0.self_attn.{k_proj,v_proj}.weight` | [512, 2048] | `attn_k`, `attn_v` | 2 KV heads × 256 |
| `mtp.layers.0.self_attn.o_proj.weight` | [2048, 4096] | `attn_output` | |
| `mtp.layers.0.self_attn.{q_norm,k_norm}.weight` | [256] | `attn_q_norm`, `attn_k_norm` | |
| `mtp.layers.0.self_attn.indexer.index_qk_proj.weight` | [640, 2048] | split → indexer q [512] + k [128] | `[LCPP]` "split it, as minimax-m3 does" |
| `mtp.layers.0.self_attn.indexer.{q_layernorm,k_layernorm}.weight` | [128] | indexer q/k norms | `+1` folded explicitly by converter |
| `mtp.layers.0.mlp.gate.weight` | [256, 2048] | `ffn_gate_inp` | |
| `mtp.layers.0.mlp.experts.gate_up_proj` | [256, 1024, 2048] | `ffn_gate_up_exps` / gate+up | |
| `mtp.layers.0.mlp.experts.down_proj` | [256, 2048, 512] | `ffn_down_exps` | |
| `mtp.layers.0.mlp.shared_expert.{gate,up,down}_proj.weight` | [512,2048],[512,2048],[2048,512] | `ffn_*_shexp` | |
| `mtp.layers.0.mlp.shared_expert_gate.weight` | [1, 2048] | `ffn_gate_inp_shexp` | |

Concat order of `eh_proj` (verbatim, `[LCPP] conversion/qwen4exp.py` L190-196):

```python
# eh_proj([e ; h_s]) = fc_embedding(e) + fc_hidden(h_s) for every hc stream s
...
eh = torch.cat([self._mtp_fc.pop("nextn_fc_embedding"), self._mtp_fc.pop("nextn_fc_hidden")], dim=1)
```

So **embedding first**: `eh_proj[:, 0:2048] = fc_embedding`, `eh_proj[:, 2048:4096] = fc_hidden`.
The MTP has **its own** HC head (`hyper_connection_mixer`, not the trunk's `output_hc_*`).
`hyper_connection_mixer.block_inject_weight` does not exist / is dropped (`[vLLM] nvidia/mtp.py`
mapper `{"hyper_connection_mixer.block_inject_weight": None}`).

### 1.3 Which hidden seeds the MTP layer

The **full 4-stream residual after the last trunk layer (layer 39) has been fully combined
(attn + FFN injections applied), before the trunk's final mixer**, `[T, 8192]`. Not the
post-mixer single stream, not the pre-combine state.

- `[LCPP] qwen4exp.cpp` trunk graph, after the layer loop: `// the MTP head reads the hc-wide residual, before
  the final mixer` → `res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, ...)`.
- `[vLLM] nvidia/model.py` `Qwen4ExpModel.forward`: `multi_hidden, sample_hidden_states, _ =
  final_mixer.combine_and_mix(hidden_states, block_output, injection)` then
  `self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)` ("Capture the pre-final-mixer multi-stream
  hidden state [T, hc_count*H] for the MTP drafter"). `combine_and_mix` returns the post-combine residual.
- `[SGL] models/qwen4_exp.py` `Qwen4ExpModel.forward`: `hc_hidden_states = hidden_states` taken before
  `residual_batch.final_norm(... _MixStreams(self.hyper_connection_mixer ...))`.
- `config.mtp.mtp_use_hidden_state_from_layer: null` (`[HF-Q4]`) — i.e. the default last-layer residual.

For draft step k ≥ 1 (chained MTP), the hidden is the **MTP layer's own post-combine 4-stream
residual from step k-1** (before its own head mixer):
`[vLLM] nvidia/mtp.py` docstring "a pre-final-mixer multi stream [T, hc_count*H] (fed to the next draft
step)"; `[LCPP]` graph_mtp "the next draft step reads this residual as its h"; `[SGL] qwen4_exp_mtp.py`
`_set_hc_logits_hidden_states` returns `hc_hidden_states` (asserted width `hc_count*hidden_size`).

### 1.4 Forward computation (one token row `t`)

Inputs: `h ∈ R^8192` (from 1.3), `x = token id` of the *next* token (see 1.5), position `p`.

```
e      = embed_tokens[x]                                   # [2048]
e_n    = rms_norm_2048(e)  * (1 + enorm)                   # RMS over 2048
h_n    = rms_norm_8192(h)  * (1 + hnorm)                   # ONE RMS over all 8192 (not per stream)
for s in 0..3:
    X[s] = fc_embedding @ e_n + fc_hidden @ h_n[s]         # == eh_proj @ concat(e_n, h_n[s])   [2048]
# X: [8192] multi-stream; note e_n is added to *every* stream, fc_hidden is shared by all streams

# one decoder layer, identical structure to a trunk full-attention (QSA) layer:
y, inj = mix_attn(X)                 # hc_attn_* (section 0)
a      = full_attention_QSA(y, p)    # same as trunk full-attn layer incl. indexer; its own KV/indexer cache
X      = combine(X, a, inj)
y, inj = mix_ffn(X)                  # hc_ffn_*
m      = moe_256x8 + gated shared expert (y)
X      = combine(X, m, inj)

h_next = X                           # [8192]  -> seeds next MTP step (1.3)
z, _   = mix_head(X)                 # hc_head_norm/down/up, mix() WITHOUT inject  -> [2048]
logits = output.weight @ z           # shared lm_head [248320, 2048]; no extra norm
```

Sources for each step:

- Norms and the shared-projection fusion, `[SGL] qwen4_exp_mtp.py` L110-121 (verbatim):

  ```python
  def _fuse_residual_linear_shared(self, input_embeds, hidden_states):
      input_embeds = self.fc_embedding(self.pre_fc_norm_embedding(input_embeds))
      orig_shape = hidden_states.shape
      hidden_states = self.pre_fc_norm_hidden(hidden_states)
      decoder_view = hidden_states.view(*hidden_states.shape[:-1], self.hc_count, self.hidden_size)
      encoder_inputs = self.fc_hidden(decoder_view)
      return (input_embeds.unsqueeze(-2) + encoder_inputs).view(orig_shape)
  ```
  with `self.pre_fc_norm_hidden = GemmaRMSNorm(hc_count * hidden_size)` (`_init_pre_fc_norms`).
- `[vLLM] nvidia/mtp.py` `Qwen4ExpMultiTokenPredictor.forward` L336-420: `fused_pre_fc_norms_split(...)`
  (both Gemma RMSNorms; the hidden one over the full `H_HID = 8192` row,
  `[vLLM] vllm/kernels/triton/fused_pre_fc_norms.py` `_fused_pre_fc_norms_split_kernel`), then
  `fc_embedding`, then `hidden_states.view(T, hc_count, H)` → `fc_hidden` → flatten, then the layer is called
  with `prev_block_output = fc_embedding(e_n)` and `prev_injection=None`, i.e. unit-weight combine
  `X[s] = fc_hidden(h_n[s]) + fc_embedding(e_n)` fused into the attn HC norm (`nvidia/hyperconnection.py`
  `combine_and_mix`: "A missing injection applies the block output to every stream with unit weight").
  Then `self.hyper_connection_mixer.combine_and_mix(hidden_states, block_output, injection)` returns
  `(multi_hidden, sample_hidden_states)`; `compute_logits` = `lm_head(sample_hidden_states)`.
- `[LCPP] src/models/qwen4exp.cpp` `graph_mtp` (~L591-680): `h_norm = build_norm(h, hnorm)` on the
  `n_embd*hc` row; `e_norm` repeated over `hc`; `eh_in = ggml_concat(e_norm, h_norm, 0)` → `eh_proj`;
  then `build_hc_mix/attn/combine/hc_mix/ffn/combine`; head `build_hc_mix(..., hc_head_norm, hc_head_down,
  hc_head_up, nullptr, nullptr)`; `build_lora_mm(model.output, cur)`. Loader comment: "one RMS over the
  whole hc*n_embd trunk residual, not per hc stream (as in the reference MTP)".
- The MTP layer is a full-attention layer with QSA indexer: SGLang forces
  `config.layer_types = ["full_attention"]`, `ple_layer_ids = []` (`[SGL] qwen4_exp_mtp.py` __init__);
  vLLM builds `Qwen4ExpDecoderLayer(layer_type="indexed_attention")` (`[vLLM] nvidia/mtp.py`);
  llama.cpp: "the MTP block is a full-attention QSA layer too" and sets its compress ratio = 4
  (`[LCPP] conversion/qwen4exp.py` `set_gguf_parameters`). **No PLE** in the MTP layer.
- No ngram/PLE input, no deepstack, no vision for the MTP (`[vLLM] nvidia/mtp.py` docstring).

### 1.5 Token / position alignment and state

- EAGLE/MTP convention, `[vLLM] vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py`
  `_prepare_prefill_inputs_kernel`: draft `input_ids` = target `input_ids` **shifted left by one**
  (last slot = newly sampled token), draft `positions` = **target positions unchanged** ("Copy positions").
  So the MTP row at position `p` combines `h_p` (trunk residual after processing token `x_p`) with
  `embed(x_{p+1})`, and its logits predict `x_{p+2}`. RoPE position for that row = `p`.
- Subsequent draft steps: `position = min(position + 1, max_model_len - 1)`, input id = previously drafted
  token, hidden = MTP's own `h_next` (same file, `_prepare_decode_inputs_kernel` /
  `_update_draft_inputs_kernel`).
- RoPE: same as trunk full-attn layers: `rope_theta = 1e7` (also `config.mtp.rope_theta`), partial rotary
  `0.25 × 256 = 64` dims, interleaved M-RoPE sections `[11,11,10]` (`[HF-Q4]`). For text-only tokens all
  three M-RoPE position components equal `p`, which reduces to ordinary 1-D RoPE on 64 dims
  (**UNVERIFIED** for your exact interleave layout — reuse the trunk's rope code path verbatim).
- KV/indexer state: the MTP attention layer has its **own** KV cache and own QSA indexer key cache,
  allocated like one more full-attention layer (vLLM: `prefix=f"{prefix}.layers.{mtp_start_layer_idx+idx}"`
  i.e. layer 40; llama.cpp: draft memory with no recurrent layer, `graph_mtp` asserts
  "the indexer cache must track the attention cache cell for cell"). The entry at position `p` stores K/V
  derived from `(h_p, x_{p+1})`. During prefill the MTP must be run over all prompt rows to fill its cache
  (standard MTP practice; vLLM `on_prefill_end` comment mentions step 0 processing "every query token in the
  multi-token batch").
- Optional optimization in vLLM: `index_share_for_mtp_iteration` (reuse step-0 indexer top-k on later draft
  steps). The key is **absent** from `[HF-Q4]` `config.json`, so default is off (`[vLLM] spec_decode/mtp/speculator.py`).

### 1.6 Still unknown / to verify on your side

- Whether your GGUF has `+1` folded into `nextn.enorm/hnorm/hc_head_norm` (llama.cpp's converter does;
  a quick check: those weights should average ≈1, not ≈0).
- Exact top-k/masking semantics of the QSA indexer for the MTP layer are assumed identical to the trunk
  (both vLLM and llama.cpp reuse the trunk layer class), not separately verified.

---

## 2. RadixArk DFlash2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`)

### 2.1 What is in the HF repo

Files: `.gitattributes`, `LICENSE`, `README.md`, `config.json`, `model.safetensors` (`[HF-DF]` API listing).
**There is no `trust_remote_code` Python.** The README says: "Serving also requires the target model, which
provides the embedding, output head, tokenizer, and chat template", the reference runtime is SGLang
(`--speculative-algorithm DFLASH ... --speculative-dflash-block-size 8 --speculative-use-block-verification`),
and "The SGLang build must capture the Qwen4 DFlash taps (`radixark/sglang-day0-qwen4` at `e5465283`)"
(that fork is not publicly reachable; its tap change was upstreamed as SGLang PR #55681, see 2.4).
`config.json` carries `"specforge_artifact": {"format": "sglang", ..., "sglang_commit": "c19e9c7d..."}`.
So the authoritative code is SGLang's `DFlash2DraftModel` (`[SGL] python/sglang/srt/models/dflash.py`)
plus the DFLASH worker (`[SGL] python/sglang/srt/speculative/dflash_worker_v2.py`). README numbers:
395,158,784 params / 81 BF16 tensors; "Verification width: 8 tokens, comprising an anchor and 7 proposals";
"Draft KV cache: 5,120 bytes per token at BF16" (= 5 layers × K,V × 2 heads × 128 × 2 B ✓).

### 2.2 `config.json` (verbatim, `[HF-DF]`)

```json
{
  "hidden_size": 2048, "vocab_size": 248320, "draft_vocab_size": 248320,
  "max_position_embeddings": 1048576, "initializer_range": 0.02, "num_hidden_layers": 5,
  "model_type": "qwen3", "tie_word_embeddings": false, "intermediate_size": 6144,
  "hidden_act": "silu", "rms_norm_eps": 1e-06, "use_gemma_norm": false,
  "num_attention_heads": 16, "attention_bias": false, "attention_dropout": 0.0, "is_causal": true,
  "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
  "sliding_window": 2048, "use_sliding_window": true, "max_window_layers": 5,
  "rope_theta": 10000000, "partial_rotary_factor": 1.0,
  "rope_scaling": {"rope_theta": 10000000, "partial_rotary_factor": 1.0, "rope_type": "default", "use_fope": false},
  "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 1.0, "rope_type": "default", "use_fope": false},
  "rope_is_neox_style": true, "is_neox_style": true, "attention_sink_bias": false,
  "pad_token_id": null, "bos_token_id": null, "eos_token_id": null,
  "num_key_value_heads": 2, "head_dim": 128, "block_size": 8, "num_target_layers": null,
  "has_embed_tokens": false,
  "dflash_config": {
    "block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35], "num_target_layers": null,
    "mask_token_id": 248077, "mask_token": "<|MASK|>", "attention_mode": "gqa",
    "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16,
    "output_multiplier": 1.0, "final_logit_softcapping": null, "projector_type": null,
    "attention_sink_bias": false, "attention_value_scale": null
  },
  "architectures": ["DFlash2DraftModel"], "torch_dtype": "bfloat16",
  "specforge_artifact": {"format": "sglang", "version": 1, "converter_version": 1,
                         "sglang_commit": "c19e9c7d19a873498c4fee1d789596c1a2b6e6f0"},
  "dtype": "bfloat16"
}
```

### 2.3 Parameter list (from the `[HF-DF]` safetensors header, all BF16)

| name | shape | role |
|---|---|---|
| `fc.weight` | [2048, 10240] | projects concat of 5 target taps (5×2048) → 2048 |
| `hidden_norm.weight` | [2048] | RMSNorm after `fc` (plain `x*w`, `use_gemma_norm=false`) |
| `norm.weight` | [2048] | final RMSNorm of the draft stack |
| `layers.{i}.input_layernorm.weight` | [2048] | i = 0..4 |
| `layers.{i}.post_attention_layernorm.weight` | [2048] | |
| `layers.{i}.self_attn.q_proj.weight` | [2048, 2048] | 16 heads × 128 |
| `layers.{i}.self_attn.k_proj.weight` | [256, 2048] | 2 KV heads × 128 |
| `layers.{i}.self_attn.v_proj.weight` | [256, 2048] | |
| `layers.{i}.self_attn.o_proj.weight` | [2048, 2048] | |
| `layers.{i}.self_attn.{q_norm,k_norm}.weight` | [128] | per-head RMSNorm |
| `layers.{i}.mlp.{gate_proj,up_proj}.weight` | [6144, 2048] | SwiGLU |
| `layers.{i}.mlp.down_proj.weight` | [2048, 6144] | |
| `layers.{i}.attention_conv.base_kernel` | [2, 2, 2048] | `[side(in/out), tap, channel]` |
| `layers.{i}.attention_conv.kernel_projection.weight` | [512, 2048] | 512 = 2 sides × 2 taps × 128 groups |
| `layers.{i}.mlp_conv.base_kernel` | [2, 2, 2048] | |
| `layers.{i}.mlp_conv.kernel_projection.weight` | [512, 2048] | |
| `candidate_selector.hidden_projection.weight` | [256, 2048] | |
| `candidate_selector.predecessor_codebook` | [248320, 256] | "A" table |
| `candidate_selector.successor_codebook` | [248320, 256] | "B" table |

No `embed_tokens`, no `lm_head`: the drafter uses the target's `token_embd` and `output.weight`
(`"has_embed_tokens": false`; `[SGL] dflash.py` `DFlash2DraftModel`: "The draft has no head of its own; the
worker points this at the target's before capture"). Total = 395,158,784 ✓ (README).

### 2.4 Target taps (what the 5 hidden states are)

- SGLang maps each `target_layer_id L` to capture at layer index `L+1`:
  `self.model.set_dflash_layers_to_capture([val + 1 for val in layer_ids])`
  (`[SGL] models/qwen3_vl.py` L1663-1671, inherited by `Qwen4ExpForConditionalGeneration`; same in
  `qwen3_next.py` L1466-1476). So taps are taken in **layers 20, 24, 28, 32, 36** (0-based).
- For Qwen4 the captured tensor is **the attention-stage input of that layer** = the HC attention mix output
  `y` (section 0: per-stream Gemma RMSNorm → low-rank sigmoid gate → mean over 4 streams), a single
  `[T, 2048]` row, computed from the residual that already contains the full output of layer `L`.
  Code: `[SGL] models/qwen4_exp.py` `_prepare_attn_stage` (L1958-1974):

  ```python
  hidden_states = self.attn_boundary.prepare(hidden_states, forward_batch)
  ...
  if captured is not None:
      captured.capture(hidden_states)
  ```
  and the readout is documented as "The normalized, gated mix of the streams, from streams that already hold
  the previous layer's output" (`[SGL] layers/layer_boundary/residual/gated.py` `_AttnReadout`). Added by
  https://github.com/sgl-project/sglang/pull/55681 ("Capture the attention-stage input of selected layers in
  Qwen4 linear and attention layers"; "Split out of #55182 (Qwen4 day-0 support)", merged 2026-12-09).
- SpecForge trains from hidden states captured by an SGLang server (`[SF] specforge/inference/capture.py`,
  `adapters/server_capture.py`), so the checkpoint was trained on SGLang's tap semantics.
- **Conflict to be aware of:** llama.cpp's Qwen4 trunk exports DFlash taps as the **plain mean of the 4
  un-normalized streams** of the layer input (`[LCPP] qwen4exp.cpp` L345-357 `hc_stream_mean`, used at
  L509-510 for `t_layer_inp[il]`; converter also uses `id+1`, `conversion/qwen.py` L996). That differs from
  SGLang (no RMSNorm, no gate). Since the checkpoint was produced via SGLang, follow SGLang;
  **UNVERIFIED** that the RadixArk training data used exactly the upstream #55681 readout (the fork commit
  `e5465283` is private), but the PR states it was split out of the day-0 Qwen4 branch.
- Both Qwen4 layers 20/24/28/32 (linear-attention/GDN layers) and 36 (full-attention, `(36+1)%4==0`) capture
  at the same point (`_prepare_attn_stage` is used by both layer classes, `[SGL] qwen4_exp.py` L2063 and L2266).
- Feature order into `fc`: concatenate in `target_layer_ids` order `[19, 23, 27, 31, 35]` along the feature
  dim → `[T, 10240]` (`[SGL] dflash.py` `project_target_hidden`; `AuxHiddenStatePacker` appends captures in
  layer order; llama.cpp comment "the fc input expects target_layer_ids order", `common/speculative.cpp` ~L1136).

### 2.5 Context projection and draft KV cache (per committed target token)

`[SGL] dflash.py` `project_target_hidden` (L1199-1230) and worker `_append_target_hidden_sequential`
(`dflash_worker_v2.py` L2841-2890):

```
c      = rms_norm(fc.weight @ concat(tap19, tap23, tap27, tap31, tap35)) * hidden_norm.weight   # [2048]
for each draft layer i:                                  # NO input_layernorm, NO conv on context rows
    k_ctx = rope( rms_norm_per_head(k_proj_i @ c) * k_norm_i , pos )     # [2, 128]
    v_ctx = v_proj_i @ c                                                  # [2, 128]
    write (k_ctx, v_ctx) to draft KV cache layer i at the token's position
```

Verbatim from the worker:

```python
k, v = attn.kv_proj_only(layer_ctx_hidden)
k = attn.apply_k_norm(k)
k = attn.apply_k_rope(ctx_positions, k)
```

(`prepare_context_hidden_for_kv` is the identity for this model, `dflash.py` L1179-1182.)
Which tokens: after prefill, all prompt tokens; after each verify, the committed tokens
(anchor + accepted drafts, `commit_lens=accept.accept_lens`) at their positions, using the target hidden taps
produced by the verify forward (`dflash_worker_v2.py` ~L4117-4135, "Materialize committed verify-input tokens
into draft KV cache"). The bonus token sampled by the target has no target hidden yet; it becomes the next
block's anchor.

### 2.6 Draft block forward (one pass, 8 rows per request)

Block construction (`[SGL] dflash_worker_v2.py` L3574-3622):

```python
block_ids.fill_(int(self._mask_token_id))           # 248077 "<|MASK|>"
block_ids[:, 0].copy_(draft_input.bonus_tokens)      # anchor = last verified/bonus token
positions_2d = prefix_lens.unsqueeze(1) + self._block_pos_offsets   # p .. p+7, p = committed length
noise_embedding = embed_module(block_ids)            # target embedding table
```

`noise_embed_scale` = 1.0 (Qwen4 target defines no `get_dflash_noise_embedding_scale`; checked by grep of
`[SGL] models/qwen4_exp.py`). No `mask_embedding.pt` ships in the HF repo, so the mask row is the target's
`token_embd[248077]` (`_maybe_merge_trained_mask_embedding` only applies if that file exists).

Rows must be laid out as contiguous blocks of 8 (anchor at block offset 0): the conv uses
`row_index % block_size` as the in-block position.

Layer stack (`[SGL] dflash.py` `DFlashDecoderLayer.forward` L895-958 and `DFlashDraftModel.forward`
L1258-1305), with `x0 = embed(block_ids)` `[8, 2048]`:

```
residual = x0
h = input_layernorm_0(x0)
for i in 0..4:
    if i > 0:  residual = h + residual;  h = input_layernorm_i(residual)       # fused add+RMSNorm
    # --- attention sub-block with grouped dynamic causal conv on input and output
    d      = kernel_projection_attn_i @ h                    # [8, 512] -> view [8, side=2, tap=2, group=128]
    h_in   = conv(h, d[:,0], base_attn_i[0])                 # side 0 = input conv
    a      = self_attn_i(h_in, positions)                    # see below
    a      = conv(a, d[:,1], base_attn_i[1])                 # side 1 = output conv, coeffs from the SAME d
    residual = a + residual;  h = post_attention_layernorm_i(residual)
    # --- MLP sub-block, same conv pattern
    d      = kernel_projection_mlp_i @ h
    h_in   = conv(h, d[:,0], base_mlp_i[0])
    m      = down_i( silu(gate_i h_in) * (up_i h_in) )
    h      = conv(m, d[:,1], base_mlp_i[1])
out = norm(h + residual)                                     # final RMSNorm, [8, 2048]
```

All RMSNorms here are plain `x * rsqrt(mean(x²)+1e-6) * w` (`use_gemma_norm: false` →
`RMSNorm`, `dflash.py` L873-874).

Grouped dynamic conv (verbatim, `[SGL] dflash.py` L709-723; `taps = conv_kernel_size = 2`,
`group_size = 16`, `num_groups = 128`):

```python
def _grouped_conv(hidden_states, delta, base, block_size, num_groups, group_size, taps):
    blocks = hidden_states.unflatten(-1, (num_groups, group_size))
    coefficients = base.view(1, taps, num_groups, group_size) + delta.unsqueeze(-1)
    out = coefficients[:, 0] * blocks
    position = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    if block_size & (block_size - 1) == 0:
        position = position & (block_size - 1)
    else:
        position = position % block_size
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        shifted = torch.where((position >= tap).view(-1, 1, 1), shifted, 0)
        out = out + coefficients[:, tap] * shifted
    return out.flatten(-2)
```

i.e. for row `r` with in-block offset `j`, channel `c`, group `g = c // 16`:
`out[r,c] = (base[side,0,c] + d[r,side,0,g]) * x[r,c] + [j ≥ 1] * (base[side,1,c] + d[r,side,1,g]) * x[r-1,c]`.
Coefficient split: `kernel_projection(h).reshape(..., 2, taps, num_groups)` → index `side*256 + tap*128 + g`
(`DFlashGroupedConv.prepare`, L800-807). Note the coefficients are computed from the row's **own** (normed)
input and used for both the input conv and, later, the output conv of that sub-block. Independent
confirmation: `[vLLM] vllm/models/beam/nvidia/dflash2_conv_ops.py` `_conv_residual_norm_kernel`
(`valid = row % QUERY >= tap`, `coefficient = BASE[tap*WIDTH+col] + DELTA[row, tap, group]`).
The conv applies only to block rows, never to context rows.

Attention (`[SGL] dflash.py` `DFlashAttention`, L169-420):

```
q = q_proj h_in -> [8, 16, 128];  k = k_proj h_in -> [8, 2, 128];  v = v_proj h_in -> [8, 2, 128]
q = rms_norm_per_head(q) * q_norm;  k = rms_norm_per_head(k) * k_norm          # eps 1e-6, plain w
q, k = rope_neox(q, k, positions)   # full 128 dims, theta 1e7, positions p..p+7, rope_type default
write block k, v into the draft KV cache at positions p..p+7 (save_kv_cache = True)
o = softmax(q·Kᵀ / sqrt(128)) V      # GQA 16 q heads / 2 kv heads
     keys = context K/V (positions < p, from 2.5) + block K/V with position ≤ query position (causal)
     sliding window 2048 on every layer
a = o_proj o
```

- Causal within the block: `is_causal: true` → `AttentionType.DECODER` (`_get_dflash_attention_type`,
  `_get_dflash_layer_attention_params` L127-162); every layer is `sliding_attention` with window 2048.
  Off-by-one of the window (whether the window counts 2048 or 2049 keys including self) is
  **UNVERIFIED**; irrelevant below ~2k context.
- Block K/V written at `p..p+7` are later overwritten by the context K/V for committed positions (2.5).

### 2.7 Candidates and the selector ("bilinear lattice")

Rows used: `shift_label` is `None` (only set for `projector_type == "domino"`,
`[SGL] speculative/dflash_utils.py` L834-845), so `_draft_rows` returns rows **1..7** (the mask rows);
row 0 (anchor) produces no proposal (`dflash_worker_v2.py` L307-309: "Row 0 is the anchor, unless
shift_label"). Slot `e = 0..6` ↔ block row `e+1` ↔ drafted token at position `p+1+e`.

Per slot (`compute_candidates`, `dflash.py` L1797-1825 and `speculative/dflash_candidate_topk.py`):

```
logits_e = output.weight @ out[e+1]                # TARGET lm_head on the draft's final-normed hidden
cand[e, 0..15], unary[e, 0..15] = top16(logits_e)  # raw logits; output_multiplier 1.0, no softcap
```

Lattice (verbatim docstring + code, `[SGL] dflash.py` L1601-1623, L1671-1693):

```python
def build_lattice(...):
    """score[b,e,p,c] = unary[b,e,c] + <A[pred[b,e,p]] * project(h[b,e]), B[c]>
    pred is cand[b,e-1], and the verified anchor for slot 0."""
    hidden = self.hidden_projection(hidden_states)
    ...
def _score_edges(*, predecessor_table, successor_table, candidate_ids, unary_logits, hidden,
                 anchor_token_ids, top_k):
    keys = successor_table[candidate_ids]
    predecessor_ids = torch.cat(
        [anchor_token_ids[:, None, None].expand(-1, 1, top_k), candidate_ids[:, :-1]], dim=1)
    predecessors = predecessor_table[predecessor_ids]
    return unary_logits[:, :, None] + torch.einsum(
        "blpr,blcr->blpc", predecessors * hidden[:, :, None], keys)
```

Written out, with `g_e = hidden_projection @ out[e+1]` (`[256]`), `A = predecessor_codebook`,
`B = successor_codebook`:

```
score[e, p, c] = unary[e, c] + Σ_r A[prev(e,p), r] · g_e[r] · B[cand[e,c], r]       # [7, 16, 16]
prev(0, p) = anchor token (same for all p);   prev(e≥1, p) = cand[e-1, p]
```

Path walk (`CandidateSelector.sample_path` torch reference, L1695-1755; CUDA uses an equivalent Triton
kernel `selector_walk_triton`):

```
greedy:   i0 = argmax_c score[0, 0, c];   i_e = argmax_c score[e, i_{e-1}, c]   for e = 1..6
sampling: q0 = softmax(score[0,0,:]/T);   i0 ~ q0   (inverse CDF with a uniform)
          q_e = softmax(score[e, i_{e-1}, :]/T);  i_e ~ q_e
draft tokens = cand[e, i_e];  q_rows (for rejection sampling) = [q0, q_1(·|i_0), ..., q_6(·|i_5)] over the 16 candidates
greedy rows get one-hot q at the argmax
```

This is a greedy/ancestral chain walk, not Viterbi. The 7 drafted tokens plus the anchor form the 8-token
verify block. Verification in the README run used SGLang `--speculative-use-block-verification` (a
rejection-sampling variant that consumes `q_rows` and `candidate_ids`); for greedy decoding, plain
prefix-match against the target argmax is equivalent.

### 2.8 "Confidence" outputs

Not part of the checkpoint. SGLang optionally computes per-slot acceptance predictions with an
**online** estimator fitted at serving time:
`p_k = sigmoid(slope * logit(q_max_k) + intercepts[k])`, features taken from the selector row the walk drew
from (`[SGL] speculative/online_acceptance_estimator.py` module docstring; `_walked_confidence` in
`dflash_worker_v2.py` L329-356). Used only to trim the verify budget; you can ignore it, or use
`max_c q_e(c)` as a confidence heuristic.

### 2.9 Still unknown / UNVERIFIED

- Exact tap semantics in the private `radixark/sglang-day0-qwen4@e5465283` build (assumed equal to upstream
  PR #55681: HC attention-readout of layer `L+1`). If acceptance comes out much lower than the README's
  AL ≈ 4.7 (greedy, pooled), try llama.cpp's stream-mean variant as an A/B.
- Sliding-window off-by-one (2.6).
- Behaviour for multimodal (M-RoPE) prompts: the drafter uses plain 1-D positions (`rope_dim` note in
  `DFlashAttention.__init__`: "drafts only see 1-D positions"); how SGLang assigns positions to drafter rows
  when the target uses M-RoPE positions for images was not checked.
- The `<|MASK|>` row of the target embedding (id 248077) was not inspected; it is whatever the Qwen4
  checkpoint holds (no trained replacement ships with the drafter).
