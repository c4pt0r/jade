"""Smoke test against a running server with the real engine (not part of the unittest run):

    JADE_ENGINE_CMD="flock /tmp/minillm-gpu.lock timeout 900 $HOME/jade/jade --serve" ./run.sh &
    python tests/smoke_real.py [http://127.0.0.1:8088]

A plain answer, thinking off and on, a streamed tool call, the second turn of that conversation (its prompt should be
served from the engine's checkpoint), a stop string and a cancelled stream.
"""
from __future__ import annotations

import http.client
import json
import sys
import time
from urllib.parse import urlparse

URL = urlparse(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8088")
BASH = {"type": "function", "function": {"name": "bash", "description": "Run a shell command and return its output",
                                         "parameters": {"type": "object", "properties": {
                                             "command": {"type": "string", "description": "The command"}},
                                             "required": ["command"]}}}
SYSTEM = {"role": "system", "content": "You are a coding agent. Use the bash tool to inspect the machine."}


def post(body, stream=False):
    c = http.client.HTTPConnection(URL.hostname, URL.port, timeout=900)
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", json.dumps(dict(body, stream=stream)))
    r = c.getresponse()
    if not stream:
        out = json.loads(r.read())
        c.close()
        return out, time.time() - t0
    items, first = [], None
    for line in r:
        line = line.decode().strip()
        if line.startswith("data: ") and line != "data: [DONE]":
            items.append(json.loads(line[6:]))
            if first is None and len(items) > 1:
                first = time.time() - t0
    c.close()
    return items, first


def merged(items):
    out = {"reasoning": "", "content": "", "calls": {}, "finish": None, "usage": None}
    for c in items:
        out["usage"] = c.get("usage") or out["usage"]
        for ch in c.get("choices", []):
            d = ch["delta"]
            out["reasoning"] += d.get("reasoning_content") or ""
            out["content"] += d.get("content") or ""
            for tc in d.get("tool_calls") or []:
                cur = out["calls"].setdefault(tc["index"], {"id": "", "name": "", "arguments": ""})
                cur["id"] = tc.get("id") or cur["id"]
                cur["name"] += tc["function"].get("name") or ""
                cur["arguments"] += tc["function"].get("arguments") or ""
            out["finish"] = ch["finish_reason"] or out["finish"]
    return out


def show(name, body, dt):
    ch = body["choices"][0]
    m = ch["message"]
    print(f"--- {name}: finish={ch['finish_reason']} usage={body['usage']} {dt:.2f}s")
    if m.get("reasoning_content"):
        print("reasoning:", repr(m["reasoning_content"][:300]))
    print("content:", repr((m.get("content") or "")[:300]))
    for c in m.get("tool_calls") or []:
        print("call:", c["function"]["name"], c["function"]["arguments"])


def main():
    body, dt = post({"messages": [{"role": "user", "content": "What is the capital of France? One word."}],
                     "reasoning_effort": "none", "max_tokens": 50})
    show("thinking off", body, dt)
    body, dt = post({"messages": [{"role": "user", "content": "What is 17*23? Answer briefly."}],
                     "reasoning_effort": "low", "max_tokens": 2000})
    show("thinking low", body, dt)

    msgs = [SYSTEM, {"role": "user", "content": "How much free disk space is there on /? Check it."}]
    items, first = post({"messages": msgs, "tools": [BASH], "reasoning_effort": "low", "max_tokens": 4000,
                         "stream_options": {"include_usage": True}}, stream=True)
    m = merged(items)
    print(f"--- streamed tool call: finish={m['finish']} usage={m['usage']} first chunk {first:.2f}s "
          f"chunks={len(items)}")
    print("reasoning:", repr(m["reasoning"][:300]))
    print("content:", repr(m["content"][:300]))
    calls = [m["calls"][k] for k in sorted(m["calls"])]
    for c in calls:
        print("call:", c["name"], c["arguments"], "valid json:", bool(json.loads(c["arguments"])))
    if calls:
        msgs += [{"role": "assistant", "content": m["content"] or None, "reasoning_content": m["reasoning"],
                  "tool_calls": [{"id": c["id"], "type": "function",
                                  "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]}]
        msgs += [{"role": "tool", "tool_call_id": c["id"],
                  "content": "Filesystem  Size  Used Avail Use% Mounted on\n/dev/nvme0n1p2  1.8T  1.1T  640G  63% /\n"}
                 for c in calls]
        body, dt = post({"messages": msgs, "tools": [BASH], "reasoning_effort": "low", "max_tokens": 2000})
        show("second turn (cached_tokens should be the first turn's prompt)", body, dt)

    body, dt = post({"messages": [{"role": "user", "content": "Count from 1 to 30, comma separated."}],
                     "reasoning_effort": "none", "max_tokens": 200, "stop": ["12"]})
    show("stop string '12'", body, dt)

    c = http.client.HTTPConnection(URL.hostname, URL.port, timeout=60)
    c.request("POST", "/v1/chat/completions", json.dumps({"stream": True, "max_tokens": 3000, "messages": [
        {"role": "user", "content": "Write a 2000-word story about a lighthouse."}], "reasoning_effort": "none"}))
    r = c.getresponse()
    for _ in range(20):
        r.readline()
    c.close()
    t0 = time.time()
    body, dt = post({"messages": [{"role": "user", "content": "Say hi."}], "reasoning_effort": "none",
                     "max_tokens": 20})
    show(f"after a cancelled stream (waited {time.time() - t0:.2f}s in all)", body, dt)


if __name__ == "__main__":
    main()
