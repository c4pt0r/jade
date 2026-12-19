#!/usr/bin/env python3
"""Compare a jade Muse Glimmer run against the fp32 reference (~/glimmer/reference, docs/GLIMMER.md "Validation").

    glimmer_compare.py REF_PREFIX [--rnorm FILE] [--logits FILE] [--resid FILE] [--other LOGITS --other-name NAME]

REF_PREFIX is e.g. ~/glimmer/reference/fp32_p64 (its .ids/.logits/.resid_norms/.resid .npy files). The jade files come
from GLIMMER_RNORM_OUT ([53][T] f32), GLIMMER_DUMP_LAST_OUT (the last n rows' logits, [n][202048] f32, n = the
reference's logit rows) and GLIMMER_RESID_OUT ([53][T][6656] f32). --other adds a second engine's logits (same layout,
e.g. llama.cpp's from tools/glimmer_llama_logits.cpp) to compare on the same rows.
"""
import argparse

import numpy as np

V = 202048


def logsoftmax(x):
    x = x.astype(np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def logit_stats(name, ref, got):
    lr, lg = logsoftmax(ref), logsoftmax(got)
    kl = (np.exp(lr) * (lr - lg)).sum(-1)
    top_r, top_g = ref.argmax(-1), got.argmax(-1)
    top5 = np.mean([top_r[i] in np.argsort(-got[i])[:5] for i in range(len(ref))])
    d = np.abs(ref - got)
    print(f"  {name:>14}: top1 {np.mean(top_r == top_g):.4f} ({int((top_r == top_g).sum())}/{len(ref)})  ref-top1 in top5 {top5:.3f}  "
          f"KL(ref||x) mean {kl.mean():.3e} max {kl.max():.3e}  |dlogit| mean {d.mean():.4f} max {d.max():.3f}  "
          f"last argmax {top_g[-1]} (ref {top_r[-1]})")
    return kl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("--rnorm")
    ap.add_argument("--logits")
    ap.add_argument("--resid")
    ap.add_argument("--other", action="append", default=[])
    ap.add_argument("--other-name", action="append", default=[])
    a = ap.parse_args()
    ids = np.load(a.ref + ".ids.npy")
    T = len(ids)
    print(f"{a.ref}: {T} tokens")
    if a.rnorm:
        rn_ref = np.load(a.ref + ".resid_norms.npy")
        rn = np.fromfile(a.rnorm, np.float32).reshape(53, T)
        rel = np.abs(rn - rn_ref) / rn_ref
        print("  residual-norm rel diff per layer output (0 = embedding): mean over tokens / max")
        for l0 in range(0, 53, 13):
            print("   " + "  ".join(f"{l:2d}:{rel[l].mean():.4f}/{rel[l].max():.4f}" for l in range(l0, min(53, l0 + 13))))
        print(f"  overall mean {rel.mean():.5f}, max {rel.max():.5f}; last layer mean {rel[52].mean():.5f}")
    if a.resid:
        r_ref = np.load(a.ref + ".resid.npy")
        r = np.fromfile(a.resid, np.float32).reshape(53, T, -1)
        e = np.linalg.norm(r - r_ref, axis=-1) / np.linalg.norm(r_ref, axis=-1)
        print("  residual rel L2 error per layer (mean over tokens): " + " ".join(f"{l}:{e[l].mean():.4f}" for l in [0, 1, 2, 3, 4, 8, 13, 26, 39, 50, 51, 52]))
    if a.logits:
        ref = np.load(a.ref + ".logits.npy")
        n = len(ref)
        got = np.fromfile(a.logits, np.float32).reshape(-1, V)[-n:]
        logit_stats("jade", ref, got)
        for f, nm in zip(a.other, a.other_name + ["other"] * len(a.other)):
            oth = np.fromfile(f, np.float32).reshape(-1, V)[-n:]
            logit_stats(nm, ref, oth)
            lj, lo = logsoftmax(got), logsoftmax(oth)
            kl = (np.exp(lo) * (lo - lj)).sum(-1)
            print(f"  {'jade vs ' + nm:>14}: top1 agree {np.mean(got.argmax(-1) == oth.argmax(-1)):.4f}  KL({nm}||jade) mean {kl.mean():.3e} max {kl.max():.3e}")


if __name__ == "__main__":
    main()
