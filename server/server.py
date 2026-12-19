"""jade's OpenAI-compatible HTTP server: POST /v1/chat/completions (streaming and not), GET /v1/models, GET /health,
GET /metrics (Prometheus).

    python server.py [--host 127.0.0.1] [--port 8088]

The engine runs as one child process (engine.py); prompts are rendered and tokenized here (chat.py) and the reply is
parsed back into reasoning, content and tool calls (qwen4_text.py). The response shapes follow Basalt's
serve/api/openai.py (MIT, Copyright (c) 2026 Jesús Gulfo).
"""
from __future__ import annotations

import argparse
import json
import os
import select
import signal
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import chat
import metrics
import qwen4_text as qt
from config import env
from engine import End, Engine, EngineError, EngineUnavailable, from_env

METRICS = metrics.Metrics()
# JADE_FAMILY: the engine's model, qwen4 (default) or glimmer (Muse Glimmer 1.5: `jade --model FILE.gguf --serve`)
FAMILY = env("FAMILY", "qwen4")
if FAMILY not in ("qwen4", "glimmer"):
    raise SystemExit(f"JADE_FAMILY={FAMILY!r}: qwen4 or glimmer")
MODEL_ID = env("MODEL_ID", "Muse-Glimmer-1.5-30B" if FAMILY == "glimmer" else "Qwen4-35B-A3B")
MAX_BODY = 64 << 20
KEEPALIVE_S = 10.0                  # an SSE comment after this long without a write, so idle clients do not time out


def log(msg: str) -> None:
    print(f"[server] {msg}", file=sys.stderr, flush=True)


class BadRequest(ValueError):
    def __init__(self, status: int, message: str, kind: str = "invalid_request_error"):
        super().__init__(message)
        self.status, self.kind = status, kind


class ClientGone(Exception):
    pass


# ------------------------------------------------------------------------------------------------ one reply
class Reply:
    """One chat completion: the engine's ids decoded and parsed into events, then the finish."""

    def __init__(self, svc: "Service", prompt: chat.Prompt, gone, img: str | None = None):
        self.svc, self.prompt, self.gone, self.img = svc, prompt, gone, img
        self.completion = 0             # tokens the engine generated
        self.reused = 0
        self.prefill_ms = self.gen_ms = 0.0
        self.end: End | None = None
        self.stopped = False            # a stop string ended the answer
        self.finish = None              # the finish_reason sent

    def events(self):
        """Yield the parser's events (qwen4_text.Event) as the engine writes tokens."""
        svc, p = self.svc, self.prompt
        parser = svc.prompts.parser(p)
        detok = qt.Detokenizer(svc.tok.token_bytes, svc.marks)
        stops = qt.StopMatcher(p.stops) if p.stops else None

        def cut(evs):
            """The events with the answer text cut at a stop string (which never spans thinking or a call)."""
            if stops is None:
                return evs
            out = []
            for ev in evs:
                if stops.hit is not None:
                    break
                if ev.kind == "content":
                    text = stops.push(ev.text or "")
                    if text:
                        out.append(qt.Event("content", text))
                    continue
                held = stops.flush()
                if held:
                    out.append(qt.Event("content", held))
                out.append(ev)
            return out

        ids, budget = p.ids, p.max_new
        if p.forced_now:                # the prompt ends with the forced call's opening: read as the model's own
            yield from cut(parser.feed(svc.prompts.as_marked(p.force)))
        # a forced call with thinking on: the thinking ends at its </think> (a stop id), then the server writes the
        # call's opening and the engine goes on from there
        force = p.force if p.force and not p.forced_now else None
        while True:
            gen: list[int] = []
            ends: list[End] = []
            run = svc.engine.generate(ids, budget, p.sampling, [chat.THINK_END_ID] if force else (), self.gone, ends,
                                      self.img, p.shared)
            try:
                for item in run:
                    if isinstance(item, End):
                        break
                    gen += item
                    for t in item:
                        yield from cut(parser.feed(detok.push(t)))
                        if stops is not None and stops.hit is not None:
                            self.stopped = True
                            break
                    if self.stopped:
                        break
            finally:
                run.close()                     # an early stop cancels the request
            self.completion += len(gen)
            self.end = ends[-1] if ends else None
            if self.end is not None:
                if ids is p.ids:
                    self.reused = self.end.reused
                self.prefill_ms += self.end.prefill_ms
                self.gen_ms += self.end.gen_ms
            if self.stopped or self.end is None:
                break
            budget -= len(gen)
            if not (force and self.end.reason == "stop" and budget > 0):
                break
            opening = svc.tok.encode(force)
            ids = ids + gen + [chat.THINK_END_ID] + opening
            budget -= 1 + len(opening)
            if budget <= 0 or len(ids) + chat.CTX_SLACK >= svc.engine.max_ctx:
                self.end = End("length")
                break
            yield from cut(parser.feed(detok.flush() + svc.prompts.as_marked("</think>" + force)))
            force = None
        if not self.stopped:
            yield from cut(parser.feed(detok.flush()))
            yield from cut(parser.finish())
            if stops is not None and stops.hit is None:
                held = stops.flush()
                if held:
                    yield qt.Event("content", held)

    def finish_reason(self) -> str:
        if self.stopped or self.end is None:
            return "stop"
        return "length" if self.end.reason in ("length", "context") else "stop"

    def usage(self) -> dict:
        n = len(self.prompt.ids)
        return {"prompt_tokens": n, "completion_tokens": self.completion, "total_tokens": n + self.completion,
                "prompt_tokens_details": {"cached_tokens": min(self.reused, n)}}


def chunks(reply: Reply, cid: str, created: int, include_usage: bool):
    """OpenAI chat.completion.chunk objects for the reply."""
    def chunk(delta, finish=None):
        return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    yield chunk({"role": "assistant", "content": ""})
    calls = 0
    streamed = {}                       # tool call id -> index, for calls sent piece by piece
    finished = set()                    # ... and the ones whose final tool_call came
    for ev in reply.events():
        if ev.kind == "reasoning" and ev.text:
            yield chunk({"reasoning_content": ev.text})
        elif ev.kind == "content" and ev.text:
            yield chunk({"content": ev.text})
        elif ev.kind == "tool_start":
            streamed[ev.call.id] = calls
            calls += 1
            yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "id": ev.call.id, "type": "function",
                                         "function": {"name": ev.call.name, "arguments": ""}}]})
        elif ev.kind == "tool_args":
            yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "function": {"arguments": ev.text}}]})
        elif ev.kind == "tool_call" and ev.call.id in streamed:
            finished.add(ev.call.id)
        elif ev.kind == "tool_call":
            yield chunk({"tool_calls": [{"index": calls, "id": ev.call.id, "type": "function",
                                         "function": {"name": ev.call.name,
                                                      "arguments": json.dumps(ev.call.arguments, ensure_ascii=False)}}]})
            calls += 1
    # a call whose final tool_call never came was cut off: not "tool_calls"
    finish = reply.finish_reason()
    if calls and streamed.keys() <= finished and finish == "stop":
        finish = "tool_calls"
    reply.finish = finish
    last = chunk({}, finish)
    usage = reply.usage()
    if not include_usage:
        last["usage"] = usage
    yield last
    if include_usage:                   # OpenAI's shape: the counts in a chunk of their own
        yield {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID, "choices": [],
               "usage": usage}


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


def collect(chunk_iter) -> dict:
    """A non-streaming chat.completion from the chunks."""
    content, reasoning, by_index, last, usage = [], [], {}, None, None
    for c in chunk_iter:
        if c.get("usage"):
            usage = c["usage"]
        if not c["choices"]:
            continue
        d = c["choices"][0]["delta"]
        content.append(d.get("content") or "")
        reasoning.append(d.get("reasoning_content") or "")
        for tc in d.get("tool_calls") or []:            # streamed calls arrive in pieces: merge them by index
            cur = by_index.setdefault(tc["index"], {"id": None, "type": "function",
                                                     "function": {"name": "", "arguments": ""}})
            cur["id"] = tc.get("id") or cur["id"]
            fn = tc.get("function") or {}
            cur["function"]["name"] += fn.get("name") or ""
            cur["function"]["arguments"] += fn.get("arguments") or ""
        last = c
    calls = [by_index[i] for i in sorted(by_index)]
    finish = last["choices"][0].get("finish_reason") or "stop"
    if finish != "tool_calls":
        calls = [c for c in calls if _is_json(c["function"]["arguments"])]     # a call the output ended inside
    msg = {"role": "assistant", "content": "".join(content) or None}
    if "".join(reasoning):
        msg["reasoning_content"] = "".join(reasoning)
    if calls:
        msg["tool_calls"] = calls
    return {"id": last["id"], "object": "chat.completion", "created": last["created"], "model": MODEL_ID,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage}


# ------------------------------------------------------------------------------------------------ service
class Service:
    def __init__(self, engine: Engine, vision: bool = False):
        self.engine = engine
        if FAMILY == "glimmer":
            import glimmer_chat
            self.tok = chat.Tokenizer(glimmer_chat.REF / "tokenizer.json")
            self.prompts = glimmer_chat.GlimmerPrompts(self.tok)
        else:
            self.tok = chat.Tokenizer()
            self.prompts = chat.ChatPrompts(self.tok)
        self.marks = self.prompts.marks()
        self.started = time.time()
        self.vision = None                  # image input (JADE_VISION=1): the vision tower, on its own GPU
        if vision and FAMILY == "glimmer":   # the checkpoint's perception encoder (glimmer_vision.py)
            import glimmer_vision
            self.vision = glimmer_vision.GlimmerVision(env("GLIMMER_VISION_WEIGHTS", os.path.join(env("DATA", os.path.expanduser("~/jade-data")), "glimmer", "vision")))
            log(f"image input on: Muse Glimmer vision encoder on {self.vision.device}")
        elif vision:
            import vision as vision_mod     # torch is imported only with image input on
            self.vision = vision_mod.Vision(str(chat.REF))
            log(f"image input on: vision tower on {self.vision.tower.device}")


def make_handler(svc: Service):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "jade"
        sys_version = ""

        def log_message(self, fmt, *args):     # requests are logged by the chat path; errors still are
            pass

        # -------------------------------------------------------------------------------------- plumbing
        def send_json(self, status: int, obj) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_error_json(self, status: int, message: str, kind: str = "invalid_request_error") -> None:
            self.send_json(status, {"error": {"message": message, "type": kind, "code": status}})

        def peer_closed(self) -> bool:
            """The client closed its end: the socket reads as ready with nothing to read."""
            try:
                r, _, _ = select.select([self.connection], [], [], 0)
                return bool(r) and self.connection.recv(1, socket.MSG_PEEK) == b""
            except (OSError, ValueError):
                return True

        def write_chunk(self, data: bytes) -> None:
            try:
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                raise ClientGone() from None

        # -------------------------------------------------------------------------------------- routes
        def do_GET(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            if path in ("/v1/models", "/models"):
                self.send_json(200, {"object": "list", "data": [
                    {"id": MODEL_ID, "object": "model", "created": int(svc.started), "owned_by": "jade",
                     "max_model_len": svc.engine.max_ctx or None}]})
            elif path in ("/health", "/v1/health"):
                eng = svc.engine
                body = {"status": "ok" if eng.ready.is_set() else "loading", "model": MODEL_ID,
                        "max_ctx": eng.max_ctx, "queued": eng.turn.waiting(), "engine_starts": eng.starts}
                if not eng.ready.is_set() and eng.last_error:
                    body["error"] = eng.last_error
                self.send_json(200 if eng.ready.is_set() else 503, body)
            elif path == "/metrics":
                eng = svc.engine
                body = METRICS.render(model=MODEL_ID, up=eng.ready.is_set(), queued=eng.turn.waiting(),
                                      starts=eng.starts, max_ctx=eng.max_ctx or 0).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error_json(404, f"no route GET {path}", "not_found")

        def do_POST(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if n < 0 or n > MAX_BODY:
                self.close_connection = True
                self.send_error_json(413 if n > 0 else 400, "bad or too large Content-Length")
                return
            body = self.rfile.read(n)
            if path not in ("/v1/chat/completions", "/chat/completions"):
                self.send_error_json(404, f"no route POST {path}", "not_found")
                return
            try:
                req = json.loads(body)
                if not isinstance(req, dict):
                    raise ValueError("the body must be a JSON object")
            except ValueError as e:
                self.send_error_json(400, f"invalid JSON body: {e}")
                return
            self.chat(req)

        def chat(self, req: dict) -> None:
            t0 = time.time()
            eng = svc.engine
            stream = bool(req.get("stream"))
            if not eng.max_ctx:             # the context is known once the engine first loads: wait for it
                try:
                    eng.wait_ready(self.peer_closed)
                except EngineUnavailable as e:
                    self.send_error_json(503, str(e), "unavailable")
                    return
            try:
                prompt = svc.prompts.build(req, eng.max_ctx, svc.vision)
                opts = req.get("stream_options")
                include_usage = stream and isinstance(opts, dict) and bool(opts.get("include_usage"))
            except ValueError as e:
                self.send_error_json(400, str(e))
                return
            img = None
            if prompt.images:               # the tower's rows for the engine (cached per image)
                try:
                    img = svc.vision.rows_file(prompt.images)
                except Exception as e:      # noqa: BLE001 - the tower failed (out of memory, ...)
                    log(f"vision tower: {e!r}")
                    self.send_error_json(500, f"the vision tower failed: {e}", "server_error")
                    return
            try:
                self.reply(prompt, stream, include_usage, img, t0)
            finally:
                if img:
                    os.unlink(img)

        def reply(self, prompt: chat.Prompt, stream: bool, include_usage: bool, img: str | None, t0: float) -> None:
            cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
            last_write = [time.time()]

            def gone() -> bool:
                if stream and time.time() - last_write[0] > KEEPALIVE_S:
                    try:
                        self.write_chunk(b": keepalive\n\n")
                    except ClientGone:
                        return True
                    last_write[0] = time.time()
                return self.peer_closed()

            reply = Reply(svc, prompt, gone, img)
            outcome = "ok"
            try:
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    try:
                        for c in chunks(reply, cid, created, include_usage):
                            self.write_chunk(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                            last_write[0] = time.time()
                    except (EngineError, EngineUnavailable) as e:
                        outcome = f"error: {e}"
                        err = {"error": {"message": str(e), "type": "server_error", "code": 503}}
                        self.write_chunk(b"data: " + json.dumps(err).encode() + b"\n\n")
                    self.write_chunk(b"data: [DONE]\n\n")
                    self.write_chunk(b"")
                else:
                    try:
                        self.send_json(200, collect(chunks(reply, cid, created, False)))
                    except (EngineError, EngineUnavailable) as e:
                        outcome = f"error: {e}"
                        self.send_error_json(503, str(e), "server_error")
            except ClientGone:
                outcome = "client gone"
                self.close_connection = True
            except (BrokenPipeError, ConnectionResetError):
                outcome = "client gone"
                self.close_connection = True
            if reply.end is not None and reply.end.reason == "cancel":
                outcome = "cancelled"
            tps = reply.completion / (reply.gen_ms / 1e3) if reply.gen_ms > 0 else 0.0
            METRICS.observe(finish=reply.finish or "none",
                            outcome=outcome.split(":")[0].replace(" ", "_"), prompt=len(prompt.ids), reused=reply.reused,
                            completion=reply.completion, prefill_ms=reply.prefill_ms, gen_ms=reply.gen_ms,
                            duration_s=time.time() - t0)
            pics = f" images={len(prompt.images)}" if prompt.images else ""
            log(f"{cid} prompt={len(prompt.ids)}{pics} reused={reply.reused} prefill={reply.prefill_ms:.0f}ms "
                f"gen={reply.completion} ({tps:.0f} tok/s) finish={reply.finish} "
                f"total={time.time() - t0:.2f}s {outcome}")

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default=env("HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(env("PORT", "8088")))
    ap.add_argument("--vision", action="store_true", default=env("VISION", "0") not in ("", "0"),
                    help="image input (JADE_VISION=1): load the vision tower")
    args = ap.parse_args()
    engine = from_env()
    svc = Service(engine, args.vision)
    engine.start()
    httpd = Server((args.host, args.port), make_handler(svc))
    log(f"listening on http://{args.host}:{args.port} (model {MODEL_ID})")

    def stop(*_):
        threading.Thread(target=httpd.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        httpd.serve_forever()
    finally:
        engine.stop()
        httpd.server_close()


if __name__ == "__main__":
    main()
