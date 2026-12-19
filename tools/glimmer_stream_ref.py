#!/usr/bin/env python3
"""Streaming fp32 reference forward of Muse Glimmer 1.5 on one GPU, from the BF16 or the ModelOpt NVFP4 checkpoint.

The model does not fit a 24 GB GPU, so the forward goes layer by layer: a layer's weights are loaded (and, for NVFP4,
dequantized), then every sequence of the run passes through it, and the next layer replaces it. All arithmetic is fp32
(TF32 off). Two kinds of sequences:

  --prompts REF_DIR p8 p64 p2304     the reference prompts (REF_DIR/fp32_{name}.ids.npy); writes
                                     OUT/{tag}_{name}.{ids,logits,resid_norms}.npy laid out as ~/glimmer/reference's
  --ppl NAME=IDS_FILE:NCTX ...       perplexity as llama-perplexity (and jade --ppl) computes it: chunks of NCTX ids,
                                     each from position 0 with its first id replaced by BOS, the second half scored

Formats (--fmt):
  bf16     the BF16 checkpoint, weights upcast to fp32: the unquantized model
  nvfp4    the NVFP4 checkpoint as its QAT recipe defines it (qat_quantization_spec.json): every weight e2m1 x e4m3
           block scale (16) x fp32 tensor scale; attention projections, embedding and lm_head W4A16 (activations
           rounded to bf16); the MLP's gate/up and down inputs quantized to NVFP4 (--ffn dyn: a per-token global
           scale 2688 / row amax, the trained recipe; static: the checkpoint's calibrated input_scale; none: fp32)

    python -I glimmer_stream_ref.py --model DIR --fmt nvfp4 --out OUT --tag nv4 --prompts REF p8 p64 p2304 \
        --ppl code=code.ids:512 --device cuda:1
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
from safetensors import safe_open

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
H, KV, D, HID, WIN, EPS, PEPS, BOS = 32, 2, 128, 6656, 2048, 1e-5, 1e-8, 200000
P = "model.language_model."
E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)


def deq_q4k(b, rows, cols):
    """Q4_K bytes (torch uint8 on the GPU) [rows, cols / 256 * 144] -> fp32 [rows, cols] (ggml's dequantize_row_q4_K)"""
    b = b.reshape(-1, 144)
    d = b[:, 0:2].contiguous().view(torch.float16).float()[:, 0]
    dm = b[:, 2:4].contiguous().view(torch.float16).float()[:, 0]
    q = b[:, 4:16].int()
    sc = torch.cat([q[:, :4] & 63, (q[:, 8:12] & 0xF) | ((q[:, 0:4] >> 6) << 4)], 1)
    mn = torch.cat([q[:, 4:8] & 63, (q[:, 8:12] >> 4) | ((q[:, 4:8] >> 6) << 4)], 1)
    qs = b[:, 16:].int().view(-1, 4, 32)
    nib = torch.stack([qs & 0xF, qs >> 4], 2).view(-1, 8, 32).float()
    v = d[:, None, None] * sc[:, :, None].float() * nib - dm[:, None, None] * mn[:, :, None].float()
    return v.reshape(rows, cols)


class GgufCkpt:
    """the official Q4_K GGUF behind the HF names: q / k rows back to the rotate-half layout, the four layer norms back
    to w (the GGUF holds 1 + w); the forward then runs unchanged"""
    N = {"input_layernorm": "attn_norm", "post_attention_layernorm": "post_attention_norm",
         "pre_feedforward_layernorm": "ffn_norm", "post_feedforward_layernorm": "post_ffw_norm",
         "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
         "self_attn.gate_proj": "attn_gate", "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate",
         "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}

    def __init__(self, path, dev):
        import sys
        sys.path.insert(0, os.environ.get("GGUF_PY", os.path.expanduser("~/glimmer/llama.cpp/gguf-py")))
        import gguf
        self.gguf, self.dev = gguf, dev
        self.r = gguf.GGUFReader(path)
        self.t = {t.name: t for t in self.r.tensors}

    def name(self, hf):
        if hf == "lm_head.weight":
            return "output.weight", None
        if hf == P + "embed_tokens.weight":
            return "token_embd.weight", None
        if hf == P + "norm.weight":
            return "output_norm.weight", None
        rest = hf[len(P + "layers."):]
        L, rest = rest.split(".", 1)
        base, suf = rest.rsplit(".", 1)
        return f"blk.{L}.{self.N[base]}.{suf}", base

    def vec(self, hf):
        n, base = self.name(hf)
        v = torch.from_numpy(np.array(self.t[n].data, dtype=np.float32)).to(self.dev)
        return v - 1.0 if base in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                                   "post_feedforward_layernorm") else v

    def mat(self, hf, rows=None):
        n, base = self.name(hf)
        t = self.t[n]
        cols, nrows = int(t.shape[0]), int(np.prod(t.shape[1:]))
        assert t.tensor_type == self.gguf.GGMLQuantizationType.Q4_K, (n, t.tensor_type)
        data = np.asarray(t.data).reshape(nrows, -1)
        if rows is not None:
            data, nrows = data[rows.numpy()], len(rows)
        out = torch.empty(nrows, cols, device=self.dev)
        for r0 in range(0, nrows, 16384):
            blk = torch.from_numpy(np.ascontiguousarray(data[r0:r0 + 16384])).to(self.dev)
            out[r0:r0 + 16384] = deq_q4k(blk, blk.shape[0], cols)
        if base in ("self_attn.q_proj", "self_attn.k_proj"):   # interleaved pairs (2i, 2i + 1) -> halves (i, 64 + i)
            out = out.view(-1, D // 2, 2, cols).transpose(1, 2).reshape(-1, cols)
        return out


class Ckpt:
    def __init__(self, d, dev):
        self.d, self.dev = d, dev
        self.map = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.files = {}

    def raw(self, name):
        fn = self.map[name]
        if fn not in self.files:
            self.files[fn] = safe_open(os.path.join(self.d, fn), "pt")
        return self.files[fn].get_tensor(name)

    def has(self, name):
        return name in self.map

    def vec(self, name):
        return self.raw(name).to(self.dev, torch.float32)

    def mat(self, name, rows=None):
        """fp32 weight [rows, cols]; NVFP4 dequantized: e2m1 x e4m3 x weight_scale_2."""
        if not self.has(name + "_scale"):
            w = self.raw(name)
            if rows is not None:
                w = w[rows]
            return w.to(self.dev, torch.float32)
        q = self.raw(name)
        s = self.raw(name + "_scale")
        if rows is not None:
            q, s = q[rows], s[rows]
        g = self.raw(name + "_scale_2").to(self.dev).float()
        lut = E2M1.to(self.dev)
        out = torch.empty(q.shape[0], q.shape[1] * 2, device=self.dev)
        for r0 in range(0, q.shape[0], 16384):   # (lm_head and the embedding in pieces: 5.4 GB in fp32 already)
            qq = q[r0:r0 + 16384].to(self.dev)
            ss = s[r0:r0 + 16384].to(self.dev).float()
            v = torch.stack([lut[(qq & 15).long()], lut[(qq >> 4).long()]], -1).reshape(qq.shape[0], -1)   # low nibble first
            out[r0:r0 + 16384] = (v.view(qq.shape[0], -1, 16) * ss[:, :, None]).reshape(qq.shape[0], -1) * g
        return out


def cast_e2m1(x):
    """round to the e2m1 grid, ties to even (vLLM's cast_to_fp4)"""
    s, a = torch.sign(x), torch.abs(x)
    out = torch.zeros_like(a)
    out = torch.where((a > 0.25) & (a < 0.75), 0.5, out)
    out = torch.where((a >= 0.75) & (a <= 1.25), 1.0, out)
    out = torch.where((a > 1.25) & (a < 1.75), 1.5, out)
    out = torch.where((a >= 1.75) & (a <= 2.5), 2.0, out)
    out = torch.where((a > 2.5) & (a < 3.5), 3.0, out)
    out = torch.where((a >= 3.5) & (a <= 5.0), 4.0, out)
    out = torch.where(a > 5.0, 6.0, out)
    return out * s


def nvfp4_qdq(x, gs):
    """NVFP4 quantize-dequantize of rows x [T, K] with global scale gs ([T, 1] or scalar), as ref_nvfp4_quant"""
    T, K = x.shape
    xb = x.view(T, K // 16, 16)
    amax = xb.abs().amax(-1, keepdim=True)
    gs = gs if torch.is_tensor(gs) else torch.tensor(gs, device=x.device)
    gs3 = gs.view(-1, 1, 1) if gs.dim() else gs
    sc = torch.clamp(gs3 * amax / 6.0, max=448.0).to(torch.float8_e4m3fn).float()
    inv = torch.where(sc > 0, gs3 / sc, torch.zeros_like(sc))
    q = cast_e2m1(torch.clamp(xb * inv, -6.0, 6.0))
    return (q * sc / gs3).view(T, K)


def rms(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def bf(x):
    return x.to(torch.bfloat16).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--fmt", choices=["bf16", "nvfp4", "q4k"], required=True)
    ap.add_argument("--save-final", action="store_true", help="ppl: also save the final-norm rows of the scored positions")
    ap.add_argument("--ffn", choices=["dyn", "static", "mixed", "none"], default="dyn")
    ap.add_argument("--attn-act", choices=["bf16", "fp32"], default="bf16", help="nvfp4: the W4A16 matmuls' input rounding")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--prompts", nargs="*", default=[])
    ap.add_argument("--ppl", nargs="*", default=[])
    ap.add_argument("--device", default="cuda:1")
    a = ap.parse_args()
    dev = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True)
    ck = GgufCkpt(a.model, dev) if a.fmt == "q4k" else Ckpt(a.model, dev)
    cfg = json.load(open(os.path.join(os.path.expanduser("~/glimmer/models/Muse-Glimmer-1.5-30B"), "config.json")))["text_config"]
    nv = a.fmt == "nvfp4"
    act = bf if nv and a.attn_act == "bf16" else (lambda x: x)

    # sequences: (kind, name, ids)
    seqs = []
    if a.prompts:
        ref_dir, names = a.prompts[0], a.prompts[1:]
        for n in names:
            seqs.append(("prompt", n, np.load(f"{ref_dir}/fp32_{n}.ids.npy").astype(np.int64)))
    for spec in a.ppl:
        name, rest = spec.split("=", 1)
        path, nctx = rest.rsplit(":", 1)
        nctx = int(nctx)
        ids = np.array([int(x) for x in open(path).read().replace("\n", "").split(",") if x], dtype=np.int64)
        for c in range(len(ids) // nctx):
            ch = ids[c * nctx:(c + 1) * nctx].copy()
            ch[0] = BOS
            seqs.append(("ppl", f"{name}:{c}", ch))
    print(f"{len(seqs)} sequences, {sum(len(s[2]) for s in seqs)} tokens", flush=True)

    emb = P + "embed_tokens.weight"
    hs = []
    for _, _, ids in seqs:
        rows = torch.from_numpy(ids)
        hs.append(rms(ck.mat(emb, rows), EPS))
    rnorm = [[h.norm(dim=-1).cpu()] for h in hs]
    inv = 1.0 / (500000.0 ** (torch.arange(0, D, 2, dtype=torch.float32, device=dev) / D))

    def rot(x, pos):
        f = pos.float()[:, None] * inv[None]
        e = torch.cat([f, f], -1)
        c, s = e.cos()[:, None], e.sin()[:, None]
        h2 = D // 2
        return x * c + torch.cat([-x[..., h2:], x[..., :h2]], -1) * s

    for L in range(cfg["num_hidden_layers"]):
        t0 = time.time()
        pre = P + f"layers.{L}."
        local = cfg["layer_types"][L] == "sliding_attention"
        an = 1.0 + ck.vec(pre + "input_layernorm.weight")
        pan = 1.0 + ck.vec(pre + "post_attention_layernorm.weight")
        fn = 1.0 + ck.vec(pre + "pre_feedforward_layernorm.weight")
        pfn = 1.0 + ck.vec(pre + "post_feedforward_layernorm.weight")
        wqkvg = torch.cat([ck.mat(pre + f"self_attn.{p}_proj.weight") for p in ("q", "k", "v", "gate")])
        wo = ck.mat(pre + "self_attn.o_proj.weight")
        wgu = torch.cat([ck.mat(pre + "mlp.gate_proj.weight"), ck.mat(pre + "mlp.up_proj.weight")])
        wd = ck.mat(pre + "mlp.down_proj.weight")
        if a.fmt == "q4k":
            pass
        elif nv and a.ffn in ("static", "mixed"):
            gs_gu = 1.0 / ck.raw(pre + "mlp.gate_proj.input_scale").float().item()
            gs_gu2 = 1.0 / ck.raw(pre + "mlp.up_proj.input_scale").float().item()
            assert abs(gs_gu - gs_gu2) <= 1e-6 * gs_gu, (gs_gu, gs_gu2)
            gs_d = 1.0 / ck.raw(pre + "mlp.down_proj.input_scale").float().item()
        for i, h in enumerate(hs):
            T = h.shape[0]
            pos = torch.arange(T, device=dev)
            x = rms(h, EPS) * an
            qkvg = act(x) @ wqkvg.T
            q = rms(qkvg[:, :H * D].view(T, H, D), EPS) * cfg["qk_scale_factor"]
            k = rms(qkvg[:, H * D:H * D + KV * D].view(T, KV, D), EPS)
            v = qkvg[:, H * D + KV * D:H * D + 2 * KV * D].view(T, KV, D)
            gate = qkvg[:, H * D + 2 * KV * D:]
            if local:
                q, k = rot(q, pos), rot(k, pos)
            k = k.repeat_interleave(H // KV, 1)
            v = v.repeat_interleave(H // KV, 1)
            att = torch.empty(T, H, D, device=dev)
            for r0 in range(0, T, 512):   # query blocks: scores [32][512][T] at most
                r1 = min(T, r0 + 512)
                sc = torch.einsum("thd,shd->hts", q[r0:r1], k) / math.sqrt(D)
                ii, jj = pos[r0:r1, None], pos[None]
                m = (jj <= ii) & ((ii - jj < WIN) if local else True)
                sc = sc.masked_fill(~m[None], float("-inf"))
                att[r0:r1] = torch.einsum("hts,shd->thd", sc.softmax(-1), v)
            o = act(att.reshape(T, H * D) * torch.sigmoid(gate)) @ wo.T
            h = h + rms(o, PEPS) * pan
            y = rms(h, EPS) * fn
            if nv and a.ffn != "none":
                y = nvfp4_qdq(y, 2688.0 / y.abs().amax(-1, keepdim=True).clamp(min=1e-12) if a.ffn != "static" else gs_gu)
            gu = y @ wgu.T
            hm = torch.nn.functional.silu(gu[:, :wgu.shape[0] // 2]) * gu[:, wgu.shape[0] // 2:]
            del gu
            if nv and a.ffn != "none":
                hm = nvfp4_qdq(hm, 2688.0 / hm.abs().amax(-1, keepdim=True).clamp(min=1e-12) if a.ffn == "dyn" else gs_d)
            mo = hm @ wd.T
            del hm
            h = h + rms(mo, PEPS) * pfn
            hs[i] = h
            rnorm[i].append(h.norm(dim=-1).cpu())
        del wqkvg, wo, wgu, wd
        torch.cuda.empty_cache()
        print(f"layer {L}: {time.time() - t0:.1f} s", flush=True)

    on = ck.vec(P + "norm.weight")
    lm = ck.mat("lm_head.weight")
    sc, mul = cfg["final_logit_softcapping"], cfg["output_multiplier"]

    def logits(x):
        return sc * torch.tanh((act(x) @ lm.T) * mul / sc)

    tot, finals = {}, []
    for i, (kind, name, ids) in enumerate(seqs):
        out = rms(hs[i], EPS) * on
        if kind == "prompt":
            lg = logits(out[-64:])
            p = f"{a.out}/{a.tag}_{name}"
            np.save(p + ".ids.npy", ids.astype(np.int32))
            np.save(p + ".logits.npy", lg.cpu().numpy())
            np.save(p + ".resid_norms.npy", torch.stack(rnorm[i]).numpy())
            print(f"{name}: argmax(last) {lg[-1].argmax().item()}", flush=True)
        else:
            T = len(ids)
            first = T // 2
            if a.save_final:
                finals.append(out[first:T - 1].cpu())
            tgt = torch.from_numpy(ids[first + 1:]).to(dev)
            nll, top = [], []
            for r0 in range(first, T - 1, 1024):
                r1 = min(T - 1, r0 + 1024)
                lg = logits(out[r0:r1])
                ls = torch.log_softmax(lg, -1)
                nll.append(-ls.gather(1, tgt[r0 - first:r1 - first, None])[:, 0])
                top.append(lg.argmax(-1) == tgt[r0 - first:r1 - first])
            nll, top = torch.cat(nll), torch.cat(top)
            base = name.split(":")[0]
            s = tot.setdefault(base, [0.0, 0, 0])
            s[0] += nll.double().sum().item()
            s[1] += len(nll)
            s[2] += int(top.sum().item())
    if finals:
        torch.save(torch.cat(finals), f"{a.out}/{a.tag}_final.pt")
    for base, (s, n, t) in tot.items():
        line = f"{a.tag} {base}: ppl {math.exp(s / n):.4f}  nll {s / n:.5f}  tokens {n}  top1 {t / n:.4f}"
        print(line, flush=True)
        with open(f"{a.out}/{a.tag}_ppl.txt", "a") as f:
            f.write(line + "\n")


if __name__ == "__main__":
    main()
