"""A stand-in for `c/qwen4 --serve` that speaks protocol v1 (docs/serve-protocol.md) with no model and no GPU.

Each request answers with a scripted reply: the text after the last `MOCK:` in the prompt (decoded), tokenized with
Qwen4's tokenizer, control-token text included, then <|im_end|>; without `MOCK:` it answers "mock reply". A prompt
whose last assistant turn already holds the start of the script (a forced call's opening) gets the rest of it. Tokens go out
in passes of up to PASS ids, PASS_MS apart, so cancel and streaming behave as with the engine. The prefix checkpoints
are modelled too: `reused` is the longest kept sequence that the new prompt strictly extends, the prompt itself and,
after the reply, prompt + emitted ids (the engine's post-reply checkpoint).

    MOCK_CTX=<n>        the max_ctx it announces (default 32768)
    MOCK_PASS=<n>       ids per T line (default 3)
    MOCK_PASS_MS=<f>    delay between T lines (default 2)
    MOCK_LOAD_MS=<f>    delay before R ready (default 0)
    MOCK_LOG=<file>     append every request line received (G and C) for tests to inspect
    MOCK_DIE_ON=<text>  exit(3) when a prompt contains this text (restart tests)
"""
from __future__ import annotations

import os
import queue
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chat  # noqa: E402

CTX = int(os.environ.get("MOCK_CTX", "32768"))
PASS = int(os.environ.get("MOCK_PASS", "3"))
PASS_MS = float(os.environ.get("MOCK_PASS_MS", "2"))
LOG = os.environ.get("MOCK_LOG")
DIE_ON = os.environ.get("MOCK_DIE_ON")
CHECKPOINTS = 4


def out(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def main() -> None:
    tok = chat.Tokenizer()
    time.sleep(float(os.environ.get("MOCK_LOAD_MS", "0")) / 1e3)
    out(f"R ready max_ctx={CTX}")
    lines: queue.Queue = queue.Queue()
    cancelled: set[str] = set()

    def reader():                       # cancels are seen while a request runs, like the engine's between passes
        for line in sys.stdin:
            if LOG:
                with open(LOG, "a") as f:
                    f.write(line)
            if line.startswith("C "):
                cancelled.add(line.split("=", 1)[1].strip())
            else:
                lines.put(line)
        lines.put(None)
    threading.Thread(target=reader, daemon=True).start()

    kept: list[list[int]] = []
    while True:
        line = lines.get()
        if line is None:
            return
        if not line.startswith("G "):
            continue
        head, ids_part = line.rstrip("\n").split(" ids=", 1)
        f = dict(w.split("=", 1) for w in head.split()[1:])
        rid, max_new = f["id"], int(f["max"])
        stop = {int(x) for x in f.get("stop", "").split(",") if x} | {chat.IM_END_ID, chat.EOT_ID}
        ids = [int(x) for x in ids_part.split(",") if x]
        t0 = time.time()
        text = tok.decode(ids)
        if DIE_ON and DIE_ON in text:
            sys.exit(3)
        if len(ids) + 16 >= CTX:
            out(f"E id={rid} reason=context reused=0 prompt={len(ids)} prefill_ms=0 gen=0 gen_ms=0")
            continue
        reused = max((len(k) for k in kept if len(k) < len(ids) and ids[:len(k)] == k), default=0)
        kept = [k for k in kept if k != ids][-(CHECKPOINTS - 1):] + [ids]
        script = text.rsplit("MOCK:", 1)[1] if "MOCK:" in text else "mock reply"
        script = script.split("<|im_end|>", 1)[0]
        after = text.rsplit("<|im_start|>assistant\n<think>", 1)[-1] if "<|im_start|>assistant\n<think>" in text else ""
        if after and script.startswith(after):     # a prompt that already holds part of the reply goes on from there
            script = script[len(after):]
        reply = tok.encode(script) + [chat.IM_END_ID]
        t1 = time.time()
        emitted, reason, k = 0, "length", 0
        while True:
            if rid in cancelled:
                reason = "cancel"
                break
            window = []
            while len(window) < PASS and k < len(reply) and emitted + len(window) < max_new:
                if reply[k] in stop:
                    break
                window.append(reply[k])
                k += 1
            if window:
                out(f"T id={rid} " + ",".join(map(str, window)))
                emitted += len(window)
            if k < len(reply) and reply[k] in stop:
                reason = "stop"
                break
            if emitted >= max_new:
                reason = "length"
                break
            if len(ids) + emitted + 16 >= CTX:
                reason = "context"
                break
            time.sleep(PASS_MS / 1e3)
        gen = reply[:emitted]
        if gen:                                     # the post-reply checkpoint: prompt + what was emitted
            kept = [k for k in kept if k != ids + gen][-(CHECKPOINTS - 1):] + [ids + gen]
        out(f"E id={rid} reason={reason} reused={reused} prompt={len(ids)} prefill_ms={(t1 - t0) * 1e3:.1f} "
            f"gen={emitted} gen_ms={(time.time() - t1) * 1e3:.1f}")


if __name__ == "__main__":
    main()
