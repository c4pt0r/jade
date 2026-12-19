#!/usr/bin/env python3
"""fp32 reference forward of Muse Glimmer 1.5 with the GGUF's own (Q4_K) weights, dequantized to fp32.

The BF16 reference (~/glimmer/reference, make_reference.py) measures a port against the unquantized model, so its
differences mix quantization with implementation error. This one runs the same fp32 forward on the GGUF's weights,
so jade's distance from it is implementation error alone (int8 activations, fp16 attention, kernel order).

    python -I glimmer_q4k_reference.py MODEL.gguf REF_DIR OUT_DIR [p8 p64 p2304]

The prompts are REF_DIR/fp32_{name}.ids.npy; the outputs OUT_DIR/q4k_{name}.{ids,logits,resid_norms,resid}.npy are laid
out as the BF16 reference's (resid only for T <= 64; resid_norms index 52 = the raw output of layer 51). GGUF
conventions the forward follows: q / k rows in the interleaved RoPE layout (pairs 2i, 2i + 1), Gemma's 1 + w folded
into the four layer norms, the QK-norm weights holding qk_scale_factor (q) and ones (k). Needs gguf-py (from a
llama.cpp checkout, on PYTHONPATH or via GGUF_PY), torch and numpy; ~25 GB of RAM, ~10 min on 32 cores.
"""
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.environ.get("GGUF_PY", os.path.expanduser("~/glimmer/llama.cpp/gguf-py")))
import gguf  # noqa: E402

torch.set_num_threads(os.cpu_count())
H, KV, D, HID, WIN, EPS, PEPS = 32, 2, 128, 6656, 2048, 1e-5, 1e-8


def deq_q4k(raw: np.ndarray, rows: int, cols: int) -> torch.Tensor:
    """Q4_K bytes [rows, cols / 256 * 144] -> fp32 [rows, cols] (ggml's dequantize_row_q4_K)."""
    b = torch.from_numpy(np.ascontiguousarray(raw).reshape(-1, 144))
    d = b[:, 0:2].contiguous().view(torch.float16).float()[:, 0]
    dm = b[:, 2:4].contiguous().view(torch.float16).float()[:, 0]
    q = b[:, 4:16].to(torch.int32)
    sc = torch.empty(b.shape[0], 8, dtype=torch.int32)
    mn = torch.empty_like(sc)
    sc[:, :4] = q[:, :4] & 63
    mn[:, :4] = q[:, 4:8] & 63
    sc[:, 4:] = (q[:, 8:12] & 0xF) | ((q[:, 0:4] >> 6) << 4)
    mn[:, 4:] = (q[:, 8:12] >> 4) | ((q[:, 4:8] >> 6) << 4)
    qs = b[:, 16:].to(torch.int32).view(-1, 4, 32)
    nib = torch.stack([qs & 0xF, qs >> 4], 2).view(-1, 8, 32).float()   # sub-block 2j: low nibbles, 2j + 1: high
    v = d[:, None, None] * sc[:, :, None].float() * nib - dm[:, None, None] * mn[:, :, None].float()
    return v.reshape(rows, cols)


class Weights:
    def __init__(self, path):
        self.r = gguf.GGUFReader(path)
        self.t = {t.name: t for t in self.r.tensors}

    def get(self, name, rows=None):
        t = self.t[name]
        cols, nrows = int(t.shape[0]), int(np.prod(t.shape[1:]))
        if t.tensor_type == gguf.GGMLQuantizationType.F32:
            return torch.from_numpy(np.array(t.data, dtype=np.float32).reshape(nrows, cols) if nrows > 1 else np.array(t.data, dtype=np.float32))
        assert t.tensor_type == gguf.GGMLQuantizationType.Q4_K, (name, t.tensor_type)
        data = np.asarray(t.data).reshape(nrows, -1)
        if rows is not None:
            return deq_q4k(data[rows], len(rows), cols)
        return deq_q4k(data, nrows, cols)


def rms(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def rope_interleaved(x, pos, theta):
    inv = torch.tensor([1.0 / np.float32(theta) ** np.float32(2 * i / D) for i in range(D // 2)], dtype=torch.float32)
    ang = pos.float()[:, None] * inv[None]   # fp32 product, as transformers
    c, s = torch.cos(ang.double()).float()[:, None], torch.sin(ang.double()).float()[:, None]
    xe, xo = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = xe * c - xo * s
    out[..., 1::2] = xe * s + xo * c
    return out


def main():
    path, ref_dir, out_dir = sys.argv[1:4]
    names = sys.argv[4:] or ["p8", "p64", "p2304"]
    os.makedirs(out_dir, exist_ok=True)
    W = Weights(path)
    swa = [bool(x) for x in W.r.fields["muse-glimmer.attention.sliding_window_pattern"].contents()]
    theta = float(W.r.fields["muse-glimmer.rope.freq_base_swa"].contents())
    ids = {n: np.load(f"{ref_dir}/fp32_{n}.ids.npy") for n in names}
    h, resid = {}, {}
    for n, x in ids.items():
        h[n] = rms(W.get("token_embd.weight", rows=x.tolist()), EPS)
        resid[n] = [h[n].norm(dim=-1).clone()] if len(x) > 64 else [h[n].clone()]
    for L in range(52):
        t0 = time.time()
        g = lambda k: W.get(f"blk.{L}.{k}")  # noqa: E731
        wq, wk, wv, wg, wo = g("attn_q.weight"), g("attn_k.weight"), g("attn_v.weight"), g("attn_gate.weight"), g("attn_output.weight")
        wgate, wup, wdown = g("ffn_gate.weight"), g("ffn_up.weight"), g("ffn_down.weight")
        an, pan, fn, pfn = g("attn_norm.weight"), g("post_attention_norm.weight"), g("ffn_norm.weight"), g("post_ffw_norm.weight")
        qn, kn = g("attn_q_norm.weight"), g("attn_k_norm.weight")
        for n, x in ids.items():
            T = len(x)
            hh = h[n]
            xa = rms(hh, EPS) * an
            q = rms((xa @ wq.T).view(T, H, D), EPS) * qn
            k = rms((xa @ wk.T).view(T, KV, D), EPS) * kn
            v = (xa @ wv.T).view(T, KV, D)
            pos = torch.arange(T)
            if swa[L]:
                q, k = rope_interleaved(q, pos, theta), rope_interleaved(k, pos, theta)
            k = k.repeat_interleave(H // KV, 1)
            v = v.repeat_interleave(H // KV, 1)
            sc = torch.einsum("thd,shd->hts", q, k) / math.sqrt(D)
            i, j = pos[:, None], pos[None]
            mask = (j <= i) & ((i - j < WIN) if swa[L] else True)
            sc = sc.masked_fill(~mask[None], float("-inf"))
            a = torch.einsum("hts,shd->thd", sc.softmax(-1), v).reshape(T, H * D)
            a = (a * torch.sigmoid(xa @ wg.T)) @ wo.T
            hh = hh + rms(a, PEPS) * pan
            y = rms(hh, EPS) * fn
            m = (torch.nn.functional.silu(y @ wgate.T) * (y @ wup.T)) @ wdown.T
            hh = hh + rms(m, PEPS) * pfn
            h[n] = hh
            resid[n].append(hh.norm(dim=-1).clone() if T > 64 else hh.clone())
        print(f"layer {L}: {time.time() - t0:.1f} s", flush=True)
    lm, on = W.get("output.weight"), W.get("output_norm.weight")
    for n, x in ids.items():
        out = rms(h[n], EPS) * on
        raw = out[-64:] @ lm.T
        logits = 20.0 * torch.tanh(raw * 0.19611613513818404 / 20.0)
        p = f"{out_dir}/q4k_{n}"
        np.save(p + ".ids.npy", x)
        np.save(p + ".logits.npy", logits.numpy())
        if len(x) > 64:
            np.save(p + ".resid_norms.npy", torch.stack(resid[n]).numpy())
        else:
            r = torch.stack(resid[n])
            np.save(p + ".resid.npy", r.numpy())
            np.save(p + ".resid_norms.npy", r.norm(dim=-1).numpy())
        print(f"{n}: argmax(last) {logits[-1].argmax().item()}", flush=True)


if __name__ == "__main__":
    main()
