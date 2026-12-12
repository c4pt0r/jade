"""Qwen4-35B-A3B (GGUF arch "qwen4exp"): minimal inference implementation. Single sequence, single GPU (RTX 5090) + the large PLE table in host RAM.

Data flow of one decoder layer (the residual stream is a 4-way hyper-connection, width 4 x 2048 = 8192):

    h[8192] --(layer 1 only: h += PLE(h, token n-gram))
            --attn_hc--> x[2048] --(GatedDeltaNet or full attention w/ indexer)--> y[2048] --> h += inject[4] (x) y
            --ffn_hc --> x[2048] --(MoE: top-8 of 256 + shared expert)          --> y[2048] --> h += inject[4] (x) y
    final: mixer(h) -> [2048] -> lm_head

Layer types: in every 4 layers, 3 are GatedDeltaNet (linear attention, O(1) state) and the 4th is softmax attention (layers 3,7,...,39).
All weight layouts follow the Unsloth GGUF: RMSNorm weights are already 1+w, and DeltaNet value heads are in "tiled" order.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

import ggufio
import qkernels as kernels

BF16 = torch.bfloat16


class Config:
    def __init__(self, kv):
        a = "qwen4exp."
        self.vocab = 248320
        self.n_layer = kv[a + "block_count"] - kv[a + "nextn_predict_layers"]   # 41 = 40 + 1 MTP layer (unused)
        self.hidden = kv[a + "embedding_length"]                 # 2048
        self.n_head = kv[a + "attention.head_count"]             # 16
        self.n_kv_head = kv[a + "attention.head_count_kv"]       # 2
        self.head_dim = kv[a + "attention.key_length"]           # 256
        self.rope_dim = kv[a + "rope.dimension_count"]           # 64 (partial rotary: 256 * 0.25)
        self.rope_theta = kv[a + "rope.freq_base"]               # 1e7
        self.eps = kv[a + "attention.layer_norm_rms_epsilon"]
        self.n_expert = kv[a + "expert_count"]                   # 256
        self.n_expert_used = kv[a + "expert_used_count"]         # 8
        self.expert_ff = kv[a + "expert_feed_forward_length"]    # 512
        self.recurrent = kv[a + "attention.recurrent_layers"][:self.n_layer]
        # GatedDeltaNet
        self.ssm_k_heads = kv[a + "ssm.group_count"]             # 16 q/k heads
        self.ssm_v_heads = kv[a + "ssm.time_step_rank"]          # 32 v heads
        self.ssm_head_dim = kv[a + "ssm.state_size"]             # 128
        self.ssm_conv = kv[a + "ssm.conv_kernel"]                # 4
        # hyper-connections
        self.hc = kv[a + "hyper_connection.count"]               # 4 residual streams
        self.hc_rank = kv[a + "hyper_connection.low_rank"]       # 256
        # QSA indexer (sparse attention)
        self.idx_heads = kv[a + "attention.indexer.head_count"]  # 4
        self.idx_dim = kv[a + "attention.indexer.key_length"]    # 128
        self.idx_budget = kv[a + "attention.indexer.top_k"]      # 2048 tokens
        self.idx_ratio = 4                                       # 4 tokens pooled into one block
        # PLE: hashed n-gram embedding
        self.ple_layers = kv[a + "ple.layers"]                   # [1]
        self.ple_eos = kv[a + "ple.eos_token_id"]
        self.ple_mult = kv[a + "ple.layer_multipliers"]
        self.ple_offsets = kv[a + "ple.head_offsets"]
        self.ple_sizes = kv[a + "ple.head_vocab_sizes"]
        self.ple_ngram = kv[a + "ple.ngram_size"]                # 3 -> 2-gram and 3-gram
        self.ple_heads = kv[a + "ple.heads_per_ngram"]           # 8 heads per n-gram size
        self.ple_dim = kv[a + "embedding_length_per_layer_input"]  # 128 dims per head
        self.ple_kernel = kv[a + "ple.conv_kernel"]              # 4，dilation = ngram_size


def rms_norm(x, w, eps, group=None):
    """RMSNorm computed in fp32. group: split the last dim into groups normalized separately (each of the 4 hyper-connection streams)."""
    shape = x.shape
    x = x.float()
    if group:
        x = x.view(*shape[:-1], -1, group)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x.view(shape) * w


def rope(x, cos, sin):
    """NeoX-style RoPE, rotating only the first rope_dim dims (partial rotary). x: [T, H, D], cos/sin: [T, rope_dim]."""
    d = cos.shape[-1]
    xr, xp = x[..., :d].float(), x[..., d:]
    x1, x2 = xr[..., : d // 2], xr[..., d // 2:]
    rot = torch.cat([-x2, x1], -1)
    xr = xr * cos[:, None] + rot * sin[:, None]
    return torch.cat([xr.to(x.dtype), xp], -1)


def l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


class Weights:
    """Loads tensors from GGUF: small vectors -> fp32, dense matrices -> dequantized to resident bf16, experts -> raw quantized bytes kept resident."""

    def __init__(self, paths, dev):
        self.kv, self.t = ggufio.open_model(paths)
        self.dev = dev

    def raw(self, name, rows=None):
        t = self.t[name]
        rows = rows or int(np.prod(t.shape[:-1]))
        return torch.from_numpy(t.data).to(self.dev).view(rows, -1), t

    def vec(self, name):
        t = self.t[name]
        if t.type == "F32":
            a = torch.from_numpy(t.data.view(np.float32))
        elif t.type == "F16":
            a = torch.from_numpy(t.data.view(np.float16))
        elif t.type == "BF16":
            a = torch.from_numpy(t.data.view(np.int16)).view(torch.bfloat16)
        else:
            return self.mat(name)
        return a.to(self.dev).float().view(t.shape)

    def mat(self, name):
        t = self.t[name]
        if t.type in ("F32", "F16", "BF16"):
            return self.vec(name).to(BF16)
        raw, _ = self.raw(name)
        out = kernels.dequant_rows(raw, torch.arange(raw.shape[0], device=self.dev), t.shape[-1], t.type)
        return out.view(t.shape).to(BF16)

    def experts(self, name):
        """Quantized bytes of shape [n_expert * rows, row_bytes]; expert e occupies rows e*rows to (e+1)*rows."""
        t = self.t[name]
        raw, _ = self.raw(name, rows=t.shape[0] * t.shape[1])
        return dict(raw=raw, type=t.type, rows=t.shape[1], cols=t.shape[2])


class HyperConn:
    """Hyper-connection: reads a 2048-dim sublayer input from the 4 residual streams, then writes the sublayer output back to the 4 streams with 4 weights."""

    def __init__(self, W, prefix, cfg, combine=True):
        self.cfg = cfg
        self.norm = W.vec(prefix + "_norm.weight")                 # [8192], one group per 2048
        if combine:
            self.down = W.mat(prefix + "_down_inject.weight")      # [256 + 4, 8192]: low-rank down fused with inject
            self.up = W.mat(prefix + "_up.weight")                 # [8192, 256]
        else:                                                      # the final mixer has no inject
            self.down = W.mat("output_hc_down.weight")
            self.up = W.mat("output_hc_up.weight")
        self.combine = combine

    def read(self, h):
        c = self.cfg
        T = h.shape[0]
        hn = rms_norm(h, self.norm, c.eps, group=c.hidden)        # [T, 8192] fp32
        o = F.linear(hn.to(BF16), self.down).float()
        mix = torch.sigmoid(F.linear(F.silu(o[:, :c.hc_rank] / c.hc).to(BF16), self.up).float())
        x = (mix * hn).view(T, c.hc, c.hidden).mean(1)             # weighted mean over 4 streams -> [T, 2048]
        if not self.combine:
            return x
        inject = 2 * torch.sigmoid(o[:, c.hc_rank:] / c.hc)       # [T, 4]
        return x.to(BF16), inject

    @staticmethod
    def write(h, y, inject):
        return h + (inject[:, :, None] * y.float()[:, None, :]).flatten(1)


class Experts:
    """256 routed experts; quantized bytes stay resident in VRAM and are dequantized to bf16 on demand before matmul."""

    def __init__(self, W, L, cfg):
        p = f"blk.{L}."
        self.cfg = cfg
        self.router = W.vec(p + "ffn_gate_inp.weight")             # [256, 2048] fp32
        self.gate = W.experts(p + "ffn_gate_exps.weight")
        self.up = W.experts(p + "ffn_up_exps.weight")
        self.down = W.experts(p + "ffn_down_exps.weight")
        self.sh_gate = W.mat(p + "ffn_gate_shexp.weight")
        self.sh_up = W.mat(p + "ffn_up_shexp.weight")
        self.sh_down = W.mat(p + "ffn_down_shexp.weight")
        self.sh_g = W.vec(p + "ffn_gate_inp_shexp.weight")         # [2048] shared-expert gate

    def deq(self, e, ids):
        """Dequantize the weights of the given expert ids to [len(ids), rows, cols] bf16."""
        rows = (ids[:, None] * e["rows"] + torch.arange(e["rows"], device=ids.device)).flatten()
        return kernels.dequant_rows(e["raw"], rows, e["cols"], e["type"]).view(len(ids), e["rows"], e["cols"]).to(BF16)

    def __call__(self, x):
        c = self.cfg
        T = x.shape[0]
        probs = torch.softmax(F.linear(x.float(), self.router), -1)
        w, idx = probs.topk(c.n_expert_used, -1)
        w = w / w.sum(-1, keepdim=True)                            # [T, 8]

        shared = F.linear(F.silu(F.linear(x, self.sh_gate)) * F.linear(x, self.sh_up), self.sh_down)
        out = torch.sigmoid(x.float() @ self.sh_g)[:, None] * shared.float()

        if T == 1:   # decode: dequantize only these 8 experts, one bmm, no CPU sync
            ids = idx[0]
            g, u, d = self.deq(self.gate, ids), self.deq(self.up, ids), self.deq(self.down, ids)
            hmid = F.silu(g @ x[0]) * (u @ x[0])                   # [8, 512]
            y = (d @ hmid[:, :, None])[:, :, 0]                    # [8, 2048]
            return out + (w[0, :, None] * y.float()).sum(0, keepdim=True)

        # prefill: group tokens by expert, dequantize a batch of experts at a time
        flat = idx.flatten()
        order = flat.argsort()
        tok = order // c.n_expert_used
        counts = torch.bincount(flat, minlength=c.n_expert).tolist()
        starts = np.concatenate([[0], np.cumsum(counts)])
        used = [e for e in range(c.n_expert) if counts[e]]
        wf = w.flatten()[order]
        for i in range(0, len(used), 16):
            grp = used[i:i + 16]
            ids = torch.tensor(grp, device=x.device)
            G, U, D = self.deq(self.gate, ids), self.deq(self.up, ids), self.deq(self.down, ids)
            for j, e in enumerate(grp):
                s, t = starts[e], starts[e + 1]
                ti = tok[s:t]
                xs = x[ti]
                y = F.linear(F.silu(F.linear(xs, G[j])) * F.linear(xs, U[j]), D[j])
                out.index_add_(0, ti, y.float() * wf[s:t, None])
        return out


class DeltaNet:
    """Gated DeltaNet linear attention: each v head keeps a 128x128 state matrix S.

    S_t = exp(g_t) * S_{t-1} + beta_t * k_t (v_t - S^T k_t)^T     (delta rule: writes only the "prediction error")
    o_t = S_t^T q_t
    """

    def __init__(self, W, L, cfg):
        p = f"blk.{L}."
        self.cfg = cfg
        self.qkvz = W.mat(p + "attn_qkv_gate.weight")              # [8192 + 4096, 2048] = q,k,v + output gate z
        self.ba = W.mat(p + "ssm_beta_alpha.weight")               # [32 + 32, 2048]
        self.conv = W.vec(p + "ssm_conv1d.weight")                 # [8192, 4] causal depthwise conv
        self.A = W.vec(p + "ssm_a")                                # [32] = -exp(A_log)
        self.dt_bias = W.vec(p + "ssm_dt.bias")
        self.norm = W.vec(p + "ssm_norm.weight")                   # [128]
        self.out = W.mat(p + "ssm_out.weight")                     # [2048, 4096]

    def new_state(self, dev):
        c = self.cfg
        return dict(conv=torch.zeros(c.ssm_conv - 1, 8192, device=dev),
                    S=torch.zeros(c.ssm_v_heads, c.ssm_head_dim, c.ssm_head_dim, device=dev))

    def __call__(self, x, st):
        c = self.cfg
        T, Hk, Hv, D = x.shape[0], c.ssm_k_heads, c.ssm_v_heads, c.ssm_head_dim
        qkvz = F.linear(x, self.qkvz)
        qkv, z = qkvz[:, :8192].float(), qkvz[:, 8192:]
        ba = F.linear(x, self.ba).float()
        beta = torch.sigmoid(ba[:, :Hv])
        g = self.A * F.softplus(ba[:, Hv:] + self.dt_bias)         # log decay, <= 0

        # causal conv (kernel 4): prepend inputs of the previous 3 tokens
        buf = torch.cat([st["conv"], qkv], 0)
        st["conv"] = buf[-(c.ssm_conv - 1):]
        qkv = F.silu(sum(buf[k:k + T] * self.conv[:, k] for k in range(c.ssm_conv)))

        q = l2norm(qkv[:, :Hk * D].view(T, Hk, D)) * D ** -0.5
        k = l2norm(qkv[:, Hk * D:2 * Hk * D].view(T, Hk, D))
        v = qkv[:, 2 * Hk * D:].view(T, Hv, D)
        q, k = q.repeat(1, Hv // Hk, 1), k.repeat(1, Hv // Hk, 1)  # tiled: v head p uses k head p % 16

        if T == 1:
            S = st["S"] * g[0].exp()[:, None, None]
            delta = (v[0] - torch.einsum("hkv,hk->hv", S, k[0])) * beta[0][:, None]
            S = S + k[0][:, :, None] * delta[:, None, :]
            o = torch.einsum("hkv,hk->hv", S, q[0])[None]
            st["S"] = S
        else:
            o, st["S"] = chunk_delta_rule(q, k, v, g, beta, st["S"])

        o = rms_norm(o, self.norm, c.eps) * torch.sigmoid(z.float().view(T, Hv, D))   # gated RMSNorm (sigmoid gate)
        return F.linear(o.reshape(T, Hv * D).to(BF16), self.out)


def chunk_delta_rule(q, k, v, g, beta, S, C=64):
    """Chunked parallel delta rule (for prefill), equivalent to the per-token recurrence. From HF's torch_chunk_gated_delta_rule.
    q,k,v: [T, H, D]; g, beta: [T, H]; S: [H, D, D]. Within a chunk, the WY/UT transform turns C rank-1 updates into matmuls."""
    T = q.shape[0]
    pad = (C - T % C) % C
    q, k, v = (F.pad(t.transpose(0, 1), (0, 0, 0, pad)) for t in (q, k, v))   # [H, T', D]
    beta, g = (F.pad(t.transpose(0, 1), (0, pad)) for t in (beta, g))           # [H, T']
    H, Tp, D = q.shape
    n = Tp // C
    vb, kb = v * beta[..., None], k * beta[..., None]
    q, k, kb, vb = (t.view(H, n, C, D) for t in (q, k, kb, vb))
    g = g.view(H, n, C).cumsum(-1)
    upper = torch.ones(C, C, dtype=torch.bool, device=q.device).triu(1)
    decay = (g[..., :, None] - g[..., None, :]).masked_fill(upper, float("-inf")).exp()
    A = (kb @ k.transpose(-1, -2)) * decay
    u = torch.linalg.solve_triangular(A, vb, upper=False, unitriangular=True)
    w = torch.linalg.solve_triangular(A, kb * g.exp()[..., None], upper=False, unitriangular=True)
    attn = ((q @ k.transpose(-1, -2)) * decay).masked_fill(upper, 0)
    qg = q * g.exp()[..., None]
    kg = k * (g[..., -1:] - g).exp()[..., None]
    out = torch.empty_like(vb)
    for i in range(n):
        vn = u[:, i] - w[:, i] @ S
        out[:, i] = qg[:, i] @ S + attn[:, i] @ vn
        S = S * g[:, i, -1].exp()[:, None, None] + kg[:, i].transpose(-1, -2) @ vn
    return out.view(H, Tp, D)[:, :T].transpose(0, 1), S


class Attention:
    """GQA full attention (16 q heads / 2 kv heads, head_dim 256) with an output gate; beyond 2048 tokens the QSA indexer does sparse selection."""

    def __init__(self, W, L, cfg, max_ctx):
        p = f"blk.{L}."
        self.cfg = cfg
        self.wq = W.mat(p + "attn_q.weight")                       # [16 * (256 q + 256 gate), 2048]
        self.wk = W.mat(p + "attn_k.weight")
        self.wv = W.mat(p + "attn_v.weight")
        self.wo = W.mat(p + "attn_output.weight")
        self.q_norm, self.k_norm = W.vec(p + "attn_q_norm.weight"), W.vec(p + "attn_k_norm.weight")
        self.iq = W.mat(p + "indexer.q_proj.weight")               # [4 * 128, 2048]
        self.ik = W.mat(p + "indexer.k_proj.weight")               # [128, 2048]
        self.iq_norm, self.ik_norm = W.vec(p + "indexer.q_norm.weight"), W.vec(p + "indexer.k_norm.weight")
        self.max_ctx = max_ctx

    def new_state(self, dev):
        c = self.cfg
        return dict(k=torch.zeros(self.max_ctx, c.n_kv_head, c.head_dim, dtype=BF16, device=dev),
                    v=torch.zeros(self.max_ctx, c.n_kv_head, c.head_dim, dtype=BF16, device=dev),
                    ik=torch.zeros(self.max_ctx, c.idx_dim, dtype=BF16, device=dev))

    def __call__(self, x, st, pos0, cos, sin):
        c = self.cfg
        T = x.shape[0]
        S = pos0 + T
        qg = F.linear(x, self.wq).view(T, c.n_head, 2 * c.head_dim)
        q, gate = qg[..., :c.head_dim], qg[..., c.head_dim:].reshape(T, -1)
        k = F.linear(x, self.wk).view(T, c.n_kv_head, c.head_dim)
        v = F.linear(x, self.wv).view(T, c.n_kv_head, c.head_dim)
        q = rope(rms_norm(q, self.q_norm, c.eps).to(BF16), cos[pos0:S], sin[pos0:S])
        k = rope(rms_norm(k, self.k_norm, c.eps).to(BF16), cos[pos0:S], sin[pos0:S])
        st["k"][pos0:S], st["v"][pos0:S] = k, v
        st["ik"][pos0:S] = F.linear(x, self.ik)                    # indexer keys: store raw projections, pool at use time

        mask = self.index_mask(x, st, pos0, cos, sin)              # None = dense causal
        if mask is None and pos0 > 0 and T > 1:
            mask = torch.arange(S, device=x.device)[None] <= torch.arange(pos0, S, device=x.device)[:, None]
        o = F.scaled_dot_product_attention(
            q.transpose(0, 1)[None], st["k"][:S].transpose(0, 1)[None], st["v"][:S].transpose(0, 1)[None],
            attn_mask=mask, is_causal=(mask is None and T > 1), enable_gqa=True)
        o = o[0].transpose(0, 1).reshape(T, -1) * torch.sigmoid(gate)
        return F.linear(o, self.wo)

    def index_mask(self, x, st, pos0, cos, sin):
        """QSA: average every 4 keys into a block; each query scores blocks with 4 indexer heads and picks the top 512 blocks
        (= 2048 tokens) + the trailing tokens of an incomplete block. If visible tokens <= 2051 this selects everything, so return None."""
        c = self.cfg
        T, S, R = x.shape[0], pos0 + x.shape[0], c.idx_ratio
        nb, top = S // R, c.idx_budget // R
        if nb <= top:
            return None
        dev = x.device
        qi = F.linear(x, self.iq).view(T, c.idx_heads, c.idx_dim)
        qi = rope(rms_norm(qi, self.iq_norm, c.eps).to(BF16), cos[pos0:S], sin[pos0:S])
        bk = st["ik"][:nb * R].view(nb, R, c.idx_dim).float().mean(1).to(BF16)
        starts = torch.arange(nb, device=dev) * R
        bk = rope(rms_norm(bk, self.ik_norm, c.eps).to(BF16)[:, None], cos[starts], sin[starts])[:, 0]
        score = torch.relu(torch.einsum("thd,bd->thb", qi.float(), bk.float())).sum(1) / math.sqrt(c.idx_dim)
        pos = torch.arange(pos0, S, device=dev)
        nb_t = (pos + 1) // R                                      # number of complete blocks per query
        valid = torch.arange(nb, device=dev)[None] < nb_t[:, None]
        score = score.masked_fill(~valid, float("-inf"))
        sel = torch.zeros(T, nb, dtype=torch.bool, device=dev)
        sel.scatter_(1, score.topk(top, -1).indices, True)
        sel &= valid
        j = torch.arange(S, device=dev)[None]
        tok_sel = F.pad(sel.repeat_interleave(R, 1), (0, S - nb * R))
        causal = j <= pos[:, None]
        return causal & (tok_sel | (j >= (nb_t * R)[:, None]))


class PLE:
    """Per-Layer Embedding: at each position, form 2-gram/3-gram from the previous 1/2 tokens; 8 hash heads each look up a 160M-row table
    (IQ4_NL, 11.5 GB, mmapped in CPU RAM), giving a 16x128 = 2048-dim vector, injected into each of the 4 residual streams via key-query gating."""

    def __init__(self, W, L, cfg):
        p = f"blk.{L}."
        self.cfg = cfg
        t = W.t["per_layer_token_embd.weight"]
        self.table = t.data.reshape(t.shape[0], -1)                # CPU mmap [160M, 72 bytes]
        self.key = W.mat(p + "ple_key.weight")                     # [8192, 2048]
        self.value = W.mat(p + "ple_value.weight")                 # [2048, 2048]
        self.conv = W.vec(p + "ple_conv1d.weight")                 # [8192, 4]，dilation 3
        self.n_key, self.n_query, self.n_conv = (W.vec(p + f"ple_norm_{n}.weight") for n in ("key", "query", "conv"))
        self.mult = np.array(cfg.ple_mult, dtype=np.int64)
        self.offsets = np.array(cfg.ple_offsets, dtype=np.int64)
        self.sizes = np.array(cfg.ple_sizes, dtype=np.int64)
        self.dil = cfg.ple_ngram
        self.state_len = (cfg.ple_kernel - 1) * self.dil           # 9

    def new_state(self, dev):
        return dict(conv=torch.zeros(self.state_len, 8192, device=dev))

    def ngram_ids(self, tokens, pos0, T):
        """tokens: all tokens so far. n-grams do not cross EOS: context tokens across an EOS are replaced by EOS."""
        c = self.cfg
        hist = np.full(T + 2, c.ple_eos, dtype=np.int64)
        lo = max(0, pos0 - 2)
        hist[2 - (pos0 - lo):] = tokens[lo:pos0 + T]
        cur = hist[2:]
        s1 = hist[1:-1]
        s2 = hist[:-2].copy()
        # Rule: the token s positions back is valid iff [p-s, p-1] contains no EOS; otherwise use EOS.
        # For s=1, invalid means it is EOS itself, so the value is unchanged; for s=2 only check whether the middle token is EOS.
        s2[s1 == c.ple_eos] = c.ple_eos
        mixed2 = (cur * self.mult[0]) ^ (s1 * self.mult[1])
        mixed3 = mixed2 ^ (s2 * self.mult[2])
        H = c.ple_heads
        ids2 = np.remainder(mixed2[:, None], self.sizes[None, :H]) + self.offsets[None, :H]
        ids3 = np.remainder(mixed3[:, None], self.sizes[None, H:]) + self.offsets[None, H:]
        return np.concatenate([ids2, ids3], 1)                    # [T, 16]

    def __call__(self, h, tokens, pos0, st):
        c = self.cfg
        T = h.shape[0]
        ids = self.ngram_ids(tokens, pos0, T)
        raw = torch.from_numpy(self.table[ids.reshape(-1)]).to(h.device)   # CPU gather of 16T rows, 72 bytes each
        emb = kernels.dequant_rows(raw, torch.arange(raw.shape[0], device=h.device), c.ple_dim, "IQ4_NL")
        emb = emb.view(T, -1).to(BF16)                             # [T, 2048]

        key = rms_norm(F.linear(emb, self.key), self.n_key, c.eps, group=c.hidden).view(T, c.hc, c.hidden)
        query = rms_norm(h, self.n_query, c.eps, group=c.hidden).view(T, c.hc, c.hidden)
        gate = (key * query).sum(-1) / math.sqrt(c.hidden)         # [T, 4]: one scalar gate per residual stream
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        val = (torch.sigmoid(gate)[:, :, None] * F.linear(emb, self.value).float()[:, None, :]).flatten(1)
        vn = rms_norm(val, self.n_conv, c.eps, group=c.hidden)

        buf = torch.cat([st["conv"], vn], 0)                       # dilated causal depthwise conv
        st["conv"] = buf[-self.state_len:]
        conv = sum(buf[k * self.dil: k * self.dil + T] * self.conv[:, k] for k in range(c.ple_kernel))
        return h + val + F.silu(conv)


class Qwen4:
    def __init__(self, paths, max_ctx=32768, dev="cuda"):
        W = Weights(paths, dev)
        self.cfg = c = Config(W.kv)
        self.dev, self.max_ctx = dev, max_ctx
        self.embed, _ = W.raw("token_embd.weight")                 # kept resident as raw IQ4_NL, dequantized per token
        self.layers = []
        for L in range(c.n_layer):
            lay = dict(
                mixer=DeltaNet(W, L, c) if c.recurrent[L] else Attention(W, L, c, max_ctx),
                attn_hc=HyperConn(W, f"blk.{L}.hc_attn", c),
                ffn_hc=HyperConn(W, f"blk.{L}.hc_ffn", c),
                moe=Experts(W, L, c),
                ple=PLE(W, L, c) if L in c.ple_layers else None,
            )
            self.layers.append(lay)
            print(f"\rloading layer {L + 1}/{c.n_layer}  vram {torch.cuda.memory_allocated() / 2**30:.1f} GiB", end="", flush=True)
        self.out_hc = HyperConn(W, "output_hc", c, combine=False)
        self.lm_head = W.mat("output.weight")                      # [248320, 2048]
        print()
        inv = 1.0 / (c.rope_theta ** (torch.arange(0, c.rope_dim, 2, dtype=torch.float64) / c.rope_dim))
        f = torch.arange(max_ctx, dtype=torch.float64)[:, None] * inv[None]
        f = torch.cat([f, f], -1)
        self.cos, self.sin = f.cos().float().to(dev), f.sin().float().to(dev)
        self.reset()

    def reset(self):
        self.pos = 0
        self.tokens = np.zeros(self.max_ctx, dtype=np.int64)
        self.state = []
        for lay in self.layers:
            st = dict(mixer=lay["mixer"].new_state(self.dev))
            if lay["ple"]:
                st["ple"] = lay["ple"].new_state(self.dev)
            self.state.append(st)

    @torch.inference_mode()
    def forward(self, ids, all_logits=False):
        """Feed new tokens (appended to the existing context); return logits for the last (or all) positions."""
        c = self.cfg
        T, pos0 = len(ids), self.pos
        assert pos0 + T <= self.max_ctx, "context full"
        self.tokens[pos0:pos0 + T] = ids
        idt = torch.as_tensor(ids, device=self.dev, dtype=torch.int64)
        x = kernels.dequant_rows(self.embed, idt, c.hidden, "IQ4_NL").float()
        h = x.repeat(1, c.hc)                                      # all 4 residual streams start from the embedding
        for lay, st in zip(self.layers, self.state):
            if lay["ple"]:
                h = lay["ple"](h, self.tokens, pos0, st["ple"])
            x, inj = lay["attn_hc"].read(h)
            if isinstance(lay["mixer"], Attention):
                y = lay["mixer"](x, st["mixer"], pos0, self.cos, self.sin)
            else:
                y = lay["mixer"](x, st["mixer"])
            h = HyperConn.write(h, y, inj)
            x, inj = lay["ffn_hc"].read(h)
            h = HyperConn.write(h, lay["moe"](x), inj)
        self.pos += T
        if not all_logits:
            h = h[-1:]
        return F.linear(self.out_hc.read(h).to(BF16), self.lm_head).float()
