# Decode tok/s of any OpenAI-compatible endpoint on bench/prompts.json, with the same yardstick as run.sh: greedy,
# the first 400 generated tokens (max_tokens is large so a server-side thinking budget never cuts in; the stream is
# closed after 400 tokens). Per category: total tokens / total decode time (first token to the 400th).
#
#   python bench/openai_api.py URL [MODEL]      e.g. python bench/openai_api.py http://localhost:8087 Qwen4-35B-A3B
import json, os, sys, time, urllib.request
from tokenizers import Tokenizer
if len(sys.argv) < 2:
    sys.exit("usage: openai_api.py URL [MODEL]   (URL without /v1, e.g. http://localhost:8087)")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tok = Tokenizer.from_file(os.path.join(ROOT, 'ref', 'tokenizer.json'))
P = json.load(open(os.path.join(ROOT, 'bench', 'prompts.json')))
URL = sys.argv[1].rstrip("/")
MODEL = sys.argv[2] if len(sys.argv) > 2 else "Qwen4-35B-A3B"
N = 400
def one(user, effort):
    body = {"model": MODEL, "messages": [{"role": "user", "content": user}], "max_tokens": 4096, "temperature": 0,
            "stream": True, "reasoning_effort": effort}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    first = last = None; n = 0; text = ""
    r = urllib.request.urlopen(req, timeout=600)
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data:") or line == "data: [DONE]": continue
        ev = json.loads(line[5:])
        for ch in ev.get("choices", []):
            d = ch.get("delta", {})
            piece = d.get("content") or d.get("reasoning_content") or d.get("reasoning")
            if piece:
                if first is None: first = time.time()
                n += 1; last = time.time(); text += piece
        if n >= N: break
    r.close()
    return n - 1, last - first, len(tok.encode(text).ids)
for cat, ps in P.items():
    one(*ps[0])   # warm
    tt = ts = 0; chk = []
    for u, e in ps:
        n, s, nt = one(u, e); tt += n; ts += s; chk.append(f"{n + 1}/{nt}")
    print(f"{cat:6s} {tt / ts:6.1f} tok/s  ({tt} tokens; events/tokens per prompt {' '.join(chk)})")
