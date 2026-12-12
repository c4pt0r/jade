"""CLI for the Python reference engine.

    python run.py chat  "prompt"         # chat template + sampling, streams the answer
    python run.py greedy "raw text" -n 64 # raw continuation, greedy (for diffing against other engines)
    python run.py ppl  file.txt           # perplexity of a text file (correctness check)
    python run.py bench                   # prefill / decode speed
"""
import argparse
import glob
import os
import time

import numpy as np
import torch
from tokenizers import Tokenizer

from model import Qwen4

DATA = os.environ.get("JADE_DATA") or os.path.expanduser("~/jade-data")
REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ref")
IM_END, EOT = 248046, 248044


def chat_prompt(user, effort="off"):
    """Minimal rendering of the official Qwen4 chat template (single user turn)."""
    s = f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
    s += f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>"
    return s + ("</think>" if effort == "off" else "")


def sample(logits, temp, top_k, top_p):
    if temp == 0:
        return int(logits.argmax())
    v, i = (logits / temp).topk(top_k)
    p = torch.softmax(v, -1)
    keep = p.cumsum(-1) - p < top_p
    p = p * keep
    return int(i[torch.multinomial(p / p.sum(), 1)])


def generate(m, tok, ids, n, temp=0.0, top_k=20, top_p=0.95, stream=True):
    t0 = time.time()
    logits = None
    for i in range(0, len(ids), 2048):                      # chunked prefill
        logits = m.forward(ids[i:i + 2048])[-1]
    torch.cuda.synchronize()
    t1 = time.time()
    out, text = [], ""
    for _ in range(n):
        nxt = sample(logits, temp, top_k, top_p)
        if nxt in (IM_END, EOT):
            break
        out.append(nxt)
        if stream:
            new = tok.decode(out)
            print(new[len(text):], end="", flush=True)
            text = new
        logits = m.forward([nxt])[-1]
    torch.cuda.synchronize()
    t2 = time.time()
    print(f"\n[prefill {len(ids)} tok {t1 - t0:.2f}s = {len(ids) / (t1 - t0):.0f} tok/s | "
          f"decode {len(out)} tok {t2 - t1:.2f}s = {len(out) / max(t2 - t1, 1e-9):.1f} tok/s]")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["chat", "greedy", "ppl", "bench"])
    ap.add_argument("text", nargs="?", default="")
    ap.add_argument("-n", type=int, default=256)
    ap.add_argument("--temp", type=float, default=None)
    ap.add_argument("--effort", default="off")
    ap.add_argument("--ctx", type=int, default=32768)
    a = ap.parse_args()

    tok = Tokenizer.from_file(f"{REF}/tokenizer.json")
    m = Qwen4(sorted(glob.glob(f"{DATA}/*.gguf")), max_ctx=a.ctx)
    if a.cmd == "chat":
        ids = tok.encode(chat_prompt(a.text, a.effort), add_special_tokens=False).ids
        generate(m, tok, ids, a.n, temp=1.0 if a.temp is None else a.temp)
    elif a.cmd == "greedy":
        ids = tok.encode(a.text, add_special_tokens=False).ids
        out = generate(m, tok, ids, a.n, temp=0.0)
        print("ids:", out[:32])
    elif a.cmd == "ppl":
        ids = tok.encode(open(a.text).read(), add_special_tokens=False).ids[:a.ctx]
        nll, n = 0.0, 0
        for i in range(0, len(ids) - 1, 1024):
            chunk = ids[i:i + 1024]
            lp = torch.log_softmax(m.forward(chunk, all_logits=True), -1)
            tgt = ids[i + 1:i + 1 + len(chunk)]
            lp = lp[:len(tgt)]
            nll -= lp[torch.arange(len(tgt)), torch.tensor(tgt, device=lp.device)].sum().item()
            n += len(tgt)
            print(f"{n} tokens  ppl {np.exp(nll / n):.3f}", flush=True)
    else:
        ids = tok.encode("The history of the transistor " * 200, add_special_tokens=False).ids[:2000]
        generate(m, tok, ids, 128, temp=0.0, stream=False)


if __name__ == "__main__":
    main()
