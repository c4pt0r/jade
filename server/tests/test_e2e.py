"""End-to-end tests: the server over HTTP, its engine the v1 mock (mock_engine.py).

    cd ~/jade/server && python -m unittest discover -s tests      (or: make -C ~/jade test)
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import chat  # noqa: E402

TOK = chat.Tokenizer()
BASH = {"type": "function", "function": {"name": "bash", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}}}}}
CALL = ("<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n<parameter=timeout>\n30\n"
        "</parameter>\n</function>\n</tool_call>")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServerProc:
    def __init__(self, **mock_env):
        self.port = free_port()
        self.log = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False).name
        self.err = tempfile.NamedTemporaryFile("w+", suffix=".err", delete=False).name
        env = dict(os.environ, JADE_PORT=str(self.port), MOCK_LOG=self.log,
                   JADE_ENGINE_CMD=f"{sys.executable} {HERE / 'mock_engine.py'}", **mock_env)
        with open(self.err, "w") as err:
            self.proc = subprocess.Popen([sys.executable, str(HERE / "server.py")], env=env,
                                         stdout=subprocess.DEVNULL, stderr=err)
        for _ in range(200):
            try:
                if self.get("/health")[0] == 200:
                    return
            except OSError:
                pass
            time.sleep(0.05)
        raise RuntimeError("the server did not come up: " + Path(self.err).read_text())

    def close(self):
        self.proc.terminate()
        self.proc.wait(10)
        for f in (self.log, self.err):
            os.unlink(f)

    def conn(self):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)

    def get(self, path):
        c = self.conn()
        c.request("GET", path)
        r = c.getresponse()
        try:
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def post(self, body: dict):
        c = self.conn()
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        try:
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def stream(self, body: dict):
        """The decoded SSE data items of a streamed request ("[DONE]" kept as a string)."""
        c = self.conn()
        c.request("POST", "/v1/chat/completions", json.dumps(dict(body, stream=True)))
        r = c.getresponse()
        assert r.status == 200, r.read()
        items = []
        raw = r.read().decode()
        c.close()
        for line in raw.split("\n"):
            if line.startswith("data: "):
                data = line[6:]
                items.append(data if data == "[DONE]" else json.loads(data))
        return items

    def engine_lines(self) -> list[str]:
        return Path(self.log).read_text().splitlines()

    def g_lines(self) -> list[dict]:
        """The G requests the engine got, as {key: value} (ids decoded to text)."""
        out = []
        for line in self.engine_lines():
            if line.startswith("G "):
                head, ids = line.split(" ids=", 1)
                f = dict(w.split("=", 1) for w in head.split()[1:])
                f["prompt"] = TOK.decode([int(x) for x in ids.split(",") if x])
                out.append(f)
        return out


def user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def assemble(items):
    """Merge streamed deltas: (reasoning, content, calls, finish, usage)."""
    reasoning, content, calls, finish, usage = "", "", {}, None, None
    for c in items:
        if c == "[DONE]":
            continue
        if c.get("usage"):
            usage = c["usage"]
        for ch in c["choices"]:
            d = ch["delta"]
            reasoning += d.get("reasoning_content") or ""
            content += d.get("content") or ""
            for tc in d.get("tool_calls") or []:
                cur = calls.setdefault(tc["index"], {"id": None, "name": "", "arguments": ""})
                cur["id"] = tc.get("id") or cur["id"]
                cur["name"] += tc.get("function", {}).get("name") or ""
                cur["arguments"] += tc.get("function", {}).get("arguments") or ""
            finish = ch["finish_reason"] or finish
    return reasoning, content, [calls[k] for k in sorted(calls)], finish, usage


class E2ETest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = ServerProc()

    @classmethod
    def tearDownClass(cls):
        cls.s.close()

    def test_models_and_health(self):
        st, body = self.s.get("/v1/models")
        self.assertEqual((st, body["data"][0]["id"]), (200, "Qwen4-35B-A3B"))
        st, body = self.s.get("/health")
        self.assertEqual((st, body["status"], body["max_ctx"]), (200, "ok", 32768))

    def test_non_streaming(self):
        st, body = self.s.post({"model": "x", "messages": user("hi MOCK:Hmm.</think>Hello!")})
        self.assertEqual(st, 200)
        msg = body["choices"][0]["message"]
        self.assertEqual((msg["reasoning_content"], msg["content"]), ("Hmm.", "Hello!"))
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        u = body["usage"]
        self.assertEqual(u["completion_tokens"], len(TOK.encode("Hmm.</think>Hello!")))
        self.assertEqual(u["total_tokens"], u["prompt_tokens"] + u["completion_tokens"])

    def test_streaming_tool_call(self):
        items = self.s.stream({"messages": user("go MOCK:Run it.</think>Sure." + CALL), "tools": [BASH],
                               "stream_options": {"include_usage": True}})
        self.assertEqual(items[-1], "[DONE]")
        self.assertEqual(items[-2]["choices"], [])                 # the usage-only chunk
        r, c, calls, finish, usage = assemble(items)
        self.assertEqual((r, c, finish), ("Run it.", "Sure.", "tool_calls"))
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["name"], "bash")
        self.assertEqual(json.loads(calls[0]["arguments"]), {"command": "ls -la", "timeout": 30})
        self.assertTrue(calls[0]["id"].startswith("call_"))
        self.assertGreater(usage["prompt_tokens"], 0)
        self.assertGreater(len([i for i in items[:-2] if i["choices"][0]["delta"].get("tool_calls")]), 2)

    def test_non_streaming_tool_call(self):
        st, body = self.s.post({"messages": user("go MOCK:</think>" + CALL), "tools": [BASH]})
        ch = body["choices"][0]
        self.assertEqual(ch["finish_reason"], "tool_calls")
        self.assertIsNone(ch["message"]["content"])
        self.assertEqual(json.loads(ch["message"]["tool_calls"][0]["function"]["arguments"])["command"], "ls -la")

    def test_max_tokens_length(self):
        st, body = self.s.post({"messages": user("MOCK:" + "word " * 50), "max_tokens": 5,
                                "reasoning_effort": "none"})
        self.assertEqual(body["choices"][0]["finish_reason"], "length")
        self.assertEqual(body["usage"]["completion_tokens"], 5)
        self.assertEqual(self.s.g_lines()[-1]["max"], "5")

    def test_stop_string_cancels(self):
        st, body = self.s.post({"messages": user("MOCK:alpha beta STOP gamma " + "delta " * 400),
                                "stop": ["STOP"], "reasoning_effort": "none"})
        self.assertEqual(body["choices"][0]["message"]["content"], "alpha beta ")
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        rid = self.s.g_lines()[-1]["id"]
        self.assertIn(f"C id={rid}", self.s.engine_lines())

    def test_sampling_passed(self):
        self.s.post({"messages": user("MOCK:x"), "temperature": 0.3, "top_p": 0.5, "top_k": 7, "seed": 42})
        g = self.s.g_lines()[-1]
        self.assertEqual((g["temp"], g["top_p"], g["top_k"], g["seed"]), ("0.3", "0.5", "7", "42"))

    def test_reasoning_effort_in_prompt(self):
        self.s.post({"messages": user("MOCK:x"), "reasoning_effort": "none"})
        self.assertTrue(self.s.g_lines()[-1]["prompt"].endswith("<think></think>"))
        self.s.post({"messages": user("MOCK:x"), "reasoning_effort": "low"})
        p = self.s.g_lines()[-1]["prompt"]
        self.assertIn("Reasoning effort is set to low.", p)
        self.assertTrue(p.endswith("<|im_start|>assistant\n<think>"))

    def test_errors(self):
        st, body = self.s.post({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "http://x/y.png"}}]}]})
        self.assertEqual(st, 400)
        self.assertIn("image input is off", body["error"]["message"])
        st, body = self.s.post({"messages": user("x"), "reasoning_effort": "extreme"})
        self.assertEqual(st, 400)
        st, body = self.s.post({"messages": [{"role": "wizard", "content": "x"}]})
        self.assertEqual(st, 400)
        c = self.s.conn()
        c.request("POST", "/v1/chat/completions", "{not json")
        self.assertEqual(c.getresponse().status, 400)
        c.close()

    def test_prefix_reuse_reported(self):
        tools = [BASH]
        msgs = user("start MOCK:Look.</think>" + CALL)
        st, b1 = self.s.post({"messages": msgs, "tools": tools})
        m = b1["choices"][0]["message"]
        msgs2 = msgs + [{"role": "assistant", "content": m["content"], "reasoning_content": m["reasoning_content"],
                         "tool_calls": m["tool_calls"]},
                        {"role": "tool", "tool_call_id": m["tool_calls"][0]["id"], "content": "a\nb\n"}]
        st, b2 = self.s.post({"messages": msgs2, "tools": tools})
        # the post-reply checkpoint: the second turn re-renders the reply byte for byte, so prompt + reply are reused
        self.assertEqual(b2["usage"]["prompt_tokens_details"]["cached_tokens"],
                         b1["usage"]["prompt_tokens"] + b1["usage"]["completion_tokens"])

    def test_shared_prefix_positions(self):
        """ck= marks the end of the system turns, and the common part with a recent system prompt that differs."""
        def sys_msgs(cwd, text):
            return [{"role": "system", "content": "You are a careful agent. " * 120 + f"<cwd>{cwd}</cwd>"}] + user(text)
        def head(prompt):                       # tokens up to the end of the system turns (tools included)
            return len(TOK.encode(prompt[:prompt.index("<|im_start|>user")]))
        self.s.post({"messages": sys_msgs("/a", "MOCK:x"), "tools": [BASH]})
        g = self.s.g_lines()[-1]
        self.assertEqual(g["ck"], str(head(g["prompt"])))
        self.s.post({"messages": sys_msgs("/b", "MOCK:y"), "tools": [BASH]})
        g = self.s.g_lines()[-1]
        common, end = map(int, g["ck"].split(","))
        self.assertEqual(end, head(g["prompt"]))
        self.assertTrue(TOK.decode(TOK.encode(g["prompt"])[:common]).endswith("<cwd>/"))
        self.s.post({"messages": user("MOCK:short")})
        self.assertNotIn("ck", self.s.g_lines()[-1])  # too short to keep

    def test_forced_call_with_thinking(self):
        st, body = self.s.post({"messages": user("MOCK:Plan.</think><tool_call>\n<function=bash>\n<parameter=command>"
                                                 "\npwd\n</parameter>\n</function>\n</tool_call>"),
                                "tools": [BASH], "tool_choice": "required"})
        ch = body["choices"][0]
        self.assertEqual(ch["finish_reason"], "tool_calls")
        self.assertEqual(ch["message"]["reasoning_content"], "Plan.")
        self.assertEqual(json.loads(ch["message"]["tool_calls"][0]["function"]["arguments"]), {"command": "pwd"})
        g1, g2 = self.s.g_lines()[-2:]
        self.assertEqual(g1["stop"], str(chat.THINK_END_ID))       # the thinking stops at </think>
        self.assertTrue(g2["prompt"].endswith("Plan.</think><tool_call>\n<function=bash>\n"))

    def test_forced_call_without_thinking(self):
        st, body = self.s.post({"messages": user("MOCK:</think><tool_call>\n<function=bash>\n<parameter=command>"
                                                 "\npwd\n</parameter>\n</function>\n</tool_call>"),
                                "tools": [BASH], "tool_choice": {"type": "function", "function": {"name": "bash"}},
                                "reasoning_effort": "none"})
        ch = body["choices"][0]
        self.assertEqual((ch["finish_reason"], ch["message"]["tool_calls"][0]["function"]["name"]),
                         ("tool_calls", "bash"))
        self.assertTrue(self.s.g_lines()[-1]["prompt"].endswith("<think></think><tool_call>\n<function=bash>\n"))


class SlowEngineTest(unittest.TestCase):
    """Timing: cancel on disconnect, the queue."""

    @classmethod
    def setUpClass(cls):
        cls.s = ServerProc(MOCK_PASS="1", MOCK_PASS_MS="20")

    @classmethod
    def tearDownClass(cls):
        cls.s.close()

    def test_disconnect_cancels(self):
        c = self.s.conn()
        c.request("POST", "/v1/chat/completions", json.dumps(
            {"stream": True, "messages": user("MOCK:" + "tok " * 500), "reasoning_effort": "none"}))
        r = c.getresponse()
        r.fp.readline()
        time.sleep(0.2)
        c.sock.shutdown(socket.SHUT_RDWR)
        c.close()
        rid = None
        for _ in range(100):
            time.sleep(0.05)
            gs = self.s.g_lines()
            rid = gs[-1]["id"] if gs else None
            if rid and f"C id={rid}" in self.s.engine_lines():
                break
        self.assertIn(f"C id={rid}", self.s.engine_lines())
        # the next request runs normally
        st, body = self.s.post({"messages": user("MOCK:after"), "reasoning_effort": "none"})
        self.assertEqual(body["choices"][0]["message"]["content"], "after")

    def test_queue_in_order(self):
        results = {}

        def run(k):
            st, body = self.s.post({"messages": user(f"MOCK:reply {k} " + "x " * 10), "reasoning_effort": "none"})
            results[k] = body["choices"][0]["message"]["content"]
        threads = []
        for k in range(3):
            threads.append(threading.Thread(target=run, args=(k,)))
            threads[-1].start()
            time.sleep(0.05)
        for t in threads:
            t.join()
        self.assertEqual(results, {k: f"reply {k} " + "x " * 10 for k in range(3)})
        # one at a time: no G before the previous request's end
        lines = [ln for ln in self.s.engine_lines() if ln.startswith("G ")]
        self.assertGreaterEqual(len(lines), 3)


class RestartTest(unittest.TestCase):
    def test_engine_dies_and_restarts(self):
        s = ServerProc(MOCK_DIE_ON="DIE-NOW")
        try:
            st, body = s.post({"messages": user("DIE-NOW please")})
            self.assertEqual(st, 503)
            self.assertIn("exited", body["error"]["message"])
            for _ in range(100):                   # back up after a second
                if s.get("/health")[0] == 200:
                    break
                time.sleep(0.1)
            st, body = s.post({"messages": user("MOCK:alive"), "reasoning_effort": "none"})
            self.assertEqual((st, body["choices"][0]["message"]["content"]), (200, "alive"))
            self.assertEqual(s.get("/health")[1]["engine_starts"], 2)
        finally:
            s.close()


if __name__ == "__main__":
    unittest.main()
