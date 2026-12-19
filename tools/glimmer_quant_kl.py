#!/usr/bin/env python3
"""KL between formats over the scored positions of a perplexity run (glimmer_stream_ref.py --ppl ... --save-final).

    python -I glimmer_quant_kl.py OUT REF_TAG:REF_MODEL:REF_FMT TAG:MODEL:FMT ... [--device cuda:1]

Each TAG's OUT/TAG_final.pt holds the final-norm rows of the same positions; the logits are computed here with the
format's own lm_head (W4A16 for nvfp4: the rows rounded to bf16), softcapped, and KL(ref || tag) and top-1 agreement
are averaged over all rows.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glimmer_stream_ref as R  # noqa: E402


def main():
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    dev = torch.device(sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cuda:1")
    args = [x for x in args if x != str(dev)]
    out, specs = args[0], [x.split(":") for x in args[1:]]
    heads = []
    for tag, model, fmt in specs:
        ck = R.GgufCkpt(model, dev) if fmt == "q4k" else R.Ckpt(model, dev)
        heads.append((tag, fmt, ck.mat("lm_head.weight"), torch.load(f"{out}/{tag}_final.pt")))
        print(f"{tag}: {heads[-1][3].shape[0]} rows", flush=True)
    n = heads[0][3].shape[0]
    kl = [0.0] * len(heads)
    top = [0] * len(heads)

    def logp(fmt, lm, x):
        x = x.to(dev)
        if fmt == "nvfp4":
            x = R.bf(x)
        lg = 20.0 * torch.tanh((x @ lm.T) * 0.19611613513818404 / 20.0)
        return torch.log_softmax(lg.double(), -1)

    for r0 in range(0, n, 512):
        ref = logp(heads[0][1], heads[0][2], heads[0][3][r0:r0 + 512])
        for i, (tag, fmt, lm, fin) in enumerate(heads[1:], 1):
            lp = logp(fmt, lm, fin[r0:r0 + 512])
            kl[i] += (ref.exp() * (ref - lp)).sum(-1).sum().item()
            top[i] += (ref.argmax(-1) == lp.argmax(-1)).sum().item()
    for i, (tag, *_rest) in enumerate(heads[1:], 1):
        print(f"KL({heads[0][0]} || {tag}) mean {kl[i] / n:.4e} over {n} rows, top-1 agreement {top[i] / n:.4f}")


if __name__ == "__main__":
    main()
