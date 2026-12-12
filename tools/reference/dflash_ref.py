"""Reference DFlash2 drafter (RadixArk/Qwen4-35B-A3B-Dflash2) and an offline acceptance test.

Follows docs/drafters-spec.md section 2 (SGLang's DFlash2DraftModel). Inputs come from the C engine:
  taps file  [N][5][2048] fp32: the hc read (attention-stage input) of target layers 20/24/28/32/36 per row
  seq file   comma-separated token ids: prompt + the target's own greedy continuation
For every anchor position p in the generated part, the drafter sees the context rows 0..p-1, drafts 7 tokens
after token p, and we count how many match the target's greedy tokens p+1..p+7.

usage: python dflash_ref.py TAPS SEQ PROMPT_LEN
"""
import os
import sys

os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-13.4")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
import numpy as np
import torch
from safetensors.torch import load_file

import ggufio
import qkernels

DEV = "cuda"
H, NL, NQ, NKV, HD, BLOCK, TOPK = 2048, 5, 16, 2, 128, 8, 16
MASK, EPS, THETA = 248077, 1e-6, 1e7
DATA = os.environ.get("JADE_DATA") or os.path.expanduser("~/jade-data")
GGUF = [f"{DATA}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", f"{DATA}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"]


def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rope(x, pos):
    """neox rope over the full head dim: x [n, heads, 128], pos [n]"""
    half = HD // 2
    inv = 1.0 / THETA ** (torch.arange(half, device=DEV, dtype=torch.float64) * 2 / HD)
    f = pos.double()[:, None] * inv[None]
    c, s = f.cos().float()[:, None, :], f.sin().float()[:, None, :]
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * c - b * s, b * c + a * s], -1)


class Target:
    """the target's token embedding and output head, dequantized from the GGUF"""

    def __init__(self):
        kv, ts = ggufio.open_model(GGUF)
        qkernels.F32_OUT = True
        self.emb_t = ts["token_embd.weight"]
        self.emb_raw = self.raw(self.emb_t)
        head = ts["output.weight"]
        self.head = qkernels.dequant_rows(self.raw(head), torch.arange(head.shape[0], device=DEV), head.shape[1], head.type)

    @staticmethod
    def raw(t):
        return torch.from_numpy(np.asarray(t.data)).view(t.shape[0], t.row_bytes).to(DEV)

    def embed(self, ids):
        return qkernels.dequant_rows(self.emb_raw, torch.tensor(ids, device=DEV), H, self.emb_t.type).float()


class DFlash2:
    def __init__(self, path):
        w = load_file(path, device=DEV)
        self.w = {k: v.float() for k, v in w.items()}

    def L(self, i, n):
        return self.w[f"layers.{i}.{n}"]

    def context(self, taps):
        """taps [n][5][2048] -> per layer (k, v) of the context rows at positions 0..n-1"""
        c = rms(taps.reshape(-1, 5 * H) @ self.w["fc.weight"].T, self.w["hidden_norm.weight"])
        pos = torch.arange(c.shape[0], device=DEV)
        kv = []
        for i in range(NL):
            k = (c @ self.L(i, "self_attn.k_proj.weight").T).view(-1, NKV, HD)
            k = rope(rms(k, self.L(i, "self_attn.k_norm.weight")), pos)
            v = (c @ self.L(i, "self_attn.v_proj.weight").T).view(-1, NKV, HD)
            kv.append((k, v))
        return kv

    def conv(self, x, d, base, side):
        """grouped dynamic causal conv (2 taps) over the 8 block rows; d [8, 512] from kernel_projection"""
        d = d.view(8, 2, 2, 128)[:, side]                              # [8, tap, group]
        coef = base[side].view(1, 2, 128, 16) + d[..., None]           # [8, tap, group, 16]
        blk = x.view(8, 128, 16)
        out = coef[:, 0] * blk
        prev = torch.cat([torch.zeros_like(blk[:1]), blk[:-1]], 0)     # row r-1; row 0 (offset 0) gets nothing
        out = out + coef[:, 1] * prev
        return out.reshape(8, H)

    def attn(self, i, h, ctx, p):
        pos = torch.arange(p, p + 8, device=DEV)
        q = rms((h @ self.L(i, "self_attn.q_proj.weight").T).view(8, NQ, HD), self.L(i, "self_attn.q_norm.weight"))
        k = rms((h @ self.L(i, "self_attn.k_proj.weight").T).view(8, NKV, HD), self.L(i, "self_attn.k_norm.weight"))
        v = (h @ self.L(i, "self_attn.v_proj.weight").T).view(8, NKV, HD)
        q, k = rope(q, pos), rope(k, pos)
        kc, vc = ctx[i]
        lo = max(0, p - 2048 + 8)   # sliding window 2048 (off-by-one unverified; irrelevant here)
        K = torch.cat([kc[lo:p], k], 0)                                # [n, 2, 128]
        V = torch.cat([vc[lo:p], v], 0)
        n = K.shape[0]
        s = torch.einsum("qhd,khd->hqk", q.view(8, NKV, NQ // NKV, HD).reshape(8, NQ, HD),
                         K.repeat_interleave(NQ // NKV, 1)) / HD ** 0.5
        causal = torch.ones(8, n, dtype=torch.bool, device=DEV)
        causal[:, n - 8:] = torch.tril(torch.ones(8, 8, dtype=torch.bool, device=DEV))
        s = s.masked_fill(~causal[None], float("-inf"))
        o = torch.einsum("hqk,khd->qhd", s.softmax(-1), V.repeat_interleave(NQ // NKV, 1)).reshape(8, NQ * HD)
        return o @ self.L(i, "self_attn.o_proj.weight").T

    def block(self, x0, ctx, p):
        residual = x0
        h = rms(x0, self.L(0, "input_layernorm.weight"))
        for i in range(NL):
            if i > 0:
                residual = h + residual
                h = rms(residual, self.L(i, "input_layernorm.weight"))
            d = h @ self.L(i, "attention_conv.kernel_projection.weight").T
            base = self.L(i, "attention_conv.base_kernel")
            a = self.attn(i, self.conv(h, d, base, 0), ctx, p)
            a = self.conv(a, d, base, 1)
            residual = a + residual
            h = rms(residual, self.L(i, "post_attention_layernorm.weight"))
            d = h @ self.L(i, "mlp_conv.kernel_projection.weight").T
            base = self.L(i, "mlp_conv.base_kernel")
            hi = self.conv(h, d, base, 0)
            m = (torch.nn.functional.silu(hi @ self.L(i, "mlp.gate_proj.weight").T) * (hi @ self.L(i, "mlp.up_proj.weight").T)) @ self.L(i, "mlp.down_proj.weight").T
            h = self.conv(m, d, base, 1)
        return rms(h + residual, self.w["norm.weight"])

    def select(self, out, head, anchor):
        """target head top-16 per mask row, then the bilinear lattice and a greedy chain walk"""
        logits = out[1:] @ head.T                                      # [7, V]
        unary, cand = logits.topk(TOPK, -1)                            # [7, 16]
        hid = out[1:] @ self.w["candidate_selector.hidden_projection.weight"].T   # [7, 256]
        A, B = self.w["candidate_selector.predecessor_codebook"], self.w["candidate_selector.successor_codebook"]
        path, prev = [], None
        for e in range(7):
            pred = anchor if e == 0 else cand[e - 1, prev]
            score = unary[e] + (A[pred] * hid[e]) @ B[cand[e]].T       # [16]
            prev = int(score.argmax())
            path.append(int(cand[e, prev]))
        top1 = [int(cand[e, 0]) for e in range(7)]
        return path, top1


@torch.no_grad()
def main():
    taps_f, seq_f, plen = sys.argv[1], sys.argv[2], int(sys.argv[3])
    seq = [int(x) for x in open(seq_f).read().split(",")]
    taps = torch.from_numpy(np.fromfile(taps_f, dtype=np.float32)).view(-1, 5, H).to(DEV)
    tgt = Target()
    dr = DFlash2(f"{DATA}/dflash2/model.safetensors")
    ctx = dr.context(taps)
    mask_e = tgt.embed([MASK])
    acc_sel, acc_top1, n = [], [], 0
    for p in range(plen, len(seq) - 8, 3):
        x0 = torch.cat([tgt.embed([seq[p]]), mask_e.expand(7, H)], 0)
        out = dr.block(x0, ctx, p)
        path, top1 = dr.select(out, tgt.head, seq[p])
        truth = seq[p + 1:p + 8]
        a = next((i for i in range(7) if path[i] != truth[i]), 7)
        b = next((i for i in range(7) if top1[i] != truth[i]), 7)
        acc_sel.append(a)
        acc_top1.append(b)
    print(f"{len(acc_sel)} anchors: accepted per pass (selector) {np.mean(acc_sel):.2f}, (top-1 per row) {np.mean(acc_top1):.2f}; "
          f"hist {np.bincount(acc_sel, minlength=8).tolist()}")


if __name__ == "__main__":
    main()
