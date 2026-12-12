"""The engine as one long-lived child process (`jade --serve`), spoken to over its stdin/stdout protocol
(docs/serve-protocol.md, v1), restarted when it dies.

Requests take turns: one generation runs at a time and the rest wait in arrival order here, so a client that leaves
while queued never reaches the engine. A request whose client leaves, or whose reply is complete early (a stop
string), is cancelled with `C id=` and drained to its `E` line before the next one starts.
"""
from __future__ import annotations

import os
import queue
import shlex
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from config import env

POLL_S = 0.25                       # how often a waiting request checks whether its client left


def log(msg: str) -> None:
    print(f"[engine] {msg}", file=sys.stderr, flush=True)


class EngineError(RuntimeError):
    """The engine failed this request (it died, or answered `reason=error`)."""


class EngineUnavailable(RuntimeError):
    """The engine is not up (yet): a 503."""


@dataclass
class End:
    reason: str                     # stop | length | context | cancel | error
    reused: int = 0
    prompt: int = 0
    prefill_ms: float = 0.0
    gen: int = 0
    gen_ms: float = 0.0


class FifoTurn:
    """One turn at a time, given in arrival order; a waiter can give up its place."""

    def __init__(self):
        self.cv = threading.Condition()
        self.line: list[object] = []
        self.busy = False

    def acquire(self, gone) -> bool:
        """Wait for the turn; False when `gone()` says the client left first."""
        me = object()
        with self.cv:
            self.line.append(me)
            try:
                while self.busy or self.line[0] is not me:
                    self.cv.wait(POLL_S)
                    if gone():
                        return False
                self.busy = True
                return True
            finally:
                self.line.remove(me)
                self.cv.notify_all()

    def release(self) -> None:
        with self.cv:
            self.busy = False
            self.cv.notify_all()

    def waiting(self) -> int:
        with self.cv:
            return len(self.line)


class Engine:
    def __init__(self, cmd: list[str], env: dict | None = None, ready_timeout: float = 600.0):
        self.cmd, self.env = cmd, env
        self.ready_timeout = ready_timeout
        self.proc: subprocess.Popen | None = None
        self.ready = threading.Event()
        self.max_ctx = 0
        self.turn = FifoTurn()
        self.lock = threading.Lock()            # guards the fields below and writes to the engine's stdin
        self.active: tuple[int, queue.Queue] | None = None
        self.next_id = 1
        self.starts = 0
        self.stopping = False
        self.last_error = ""
        self.thread = threading.Thread(target=self._supervise, name="engine", daemon=True)

    # ---------------------------------------------------------------------------------------------- process
    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stopping = True
        proc = self.proc
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()

    def _supervise(self) -> None:
        """Run the engine; when it exits, fail the request it held and start it again (backing off while it keeps
        dying right away)."""
        backoff = 1.0
        while not self.stopping:
            t0 = time.time()
            self.starts += 1
            log(f"starting: {shlex.join(self.cmd)}")
            try:
                self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=self.env,
                                             bufsize=1, text=True, encoding="ascii", errors="replace")
            except OSError as e:
                self.last_error = f"cannot start the engine: {e}"
                log(self.last_error)
            else:
                self._read(self.proc)
                code = self.proc.wait()
                self.ready.clear()
                self.last_error = f"the engine exited with status {code}"
                if not self.stopping:
                    log(self.last_error)
                self._fail_active(self.last_error)
            if self.stopping:
                return
            backoff = 1.0 if time.time() - t0 > 60 else min(backoff * 2, 30.0)
            time.sleep(backoff)

    def _read(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout:
            line = line.rstrip("\n")
            if not line:
                continue
            kind = line[0]
            if kind == "R":
                self._on_ready(line)
            elif kind in "TE":
                self._dispatch(kind, line)
            else:
                log(f"unexpected line: {line[:200]}")

    def _on_ready(self, line: str) -> None:
        fields = dict(w.split("=", 1) for w in line.split()[2:] if "=" in w)
        if "max_ctx" not in fields:
            log(f"no max_ctx in {line!r}: not protocol v1 (docs/serve-protocol.md); stopping it")
            self.proc.kill()
            return
        self.max_ctx = int(fields["max_ctx"])
        log(f"ready: max_ctx={self.max_ctx}")
        self.ready.set()

    def _dispatch(self, kind: str, line: str) -> None:
        with self.lock:
            active = self.active
        if active is None:
            log(f"output with no request: {line[:120]}")
            return
        rid, q = active
        words = line.split()
        got = words[1][3:] if len(words) > 1 and words[1].startswith("id=") else None
        if got != str(rid):
            log(f"output for request {got}, expected {rid}: {line[:120]}")
            return
        if kind == "T":
            q.put(("T", [int(x) for x in words[2].split(",") if x] if len(words) > 2 else []))
        else:
            f = dict(w.split("=", 1) for w in words[2:] if "=" in w)
            q.put(("E", End(f.get("reason", "error"), int(f.get("reused", 0)), int(f.get("prompt", 0)),
                            float(f.get("prefill_ms", 0)), int(f.get("gen", 0)), float(f.get("gen_ms", 0)))))

    def _fail_active(self, why: str) -> None:
        with self.lock:
            if self.active is not None:
                self.active[1].put(("X", why))

    def _send(self, line: str) -> None:
        with self.lock:
            proc = self.proc
            if proc is None or proc.poll() is not None:
                raise EngineError("the engine is not running")
            try:
                proc.stdin.write(line + "\n")
                proc.stdin.flush()
            except (BrokenPipeError, OSError) as e:
                raise EngineError(f"the engine stopped reading its input: {e}") from None

    # ---------------------------------------------------------------------------------------------- requests
    def wait_ready(self, gone, timeout: float | None = None) -> None:
        """Wait until the engine is loaded; EngineUnavailable after `timeout` or when the client left."""
        deadline = time.time() + (self.ready_timeout if timeout is None else timeout)
        while not self.ready.wait(POLL_S):
            if gone() or time.time() > deadline or self.stopping:
                raise EngineUnavailable("the engine is not ready" + (f" ({self.last_error})" if self.last_error
                                                                     else " (loading)"))

    def generate(self, ids: list[int], max_new: int, sampling: dict, stop_ids=(), gone=lambda: False, ends=None,
                 img: str | None = None, shared=()):
        """Yield lists of generated ids as the engine accepts them, then the End. `img`: the image rows file of a
        prompt with images (docs/serve-protocol.md). `shared`: ascending prompt positions other sessions share, which
        the engine keeps checkpoints of. `gone()` is polled: once it is
        true the request is cancelled and the generator ends with what the engine says. Closing the generator early
        cancels it too; the End it drains is appended to `ends` (a list) when given. Raises EngineUnavailable while
        the engine is down, EngineError when it fails mid-request."""
        if not self.turn.acquire(gone):
            return
        try:
            self.wait_ready(gone)
            yield from self._run(ids, max_new, sampling, stop_ids, gone, ends, img, shared)
        finally:
            self.turn.release()

    def _run(self, ids, max_new, sampling, stop_ids, gone, ends, img, shared):
        q: queue.Queue = queue.Queue()
        with self.lock:
            rid = self.next_id
            self.next_id += 1
            self.active = (rid, q)
        ended = cancelled = False
        try:
            words = [f"G id={rid}", f"max={max_new}", f"temp={sampling['temp']:g}", f"top_p={sampling['top_p']:g}",
                     f"top_k={sampling['top_k']}", f"seed={sampling['seed']}"]
            if stop_ids:
                words.append("stop=" + ",".join(map(str, stop_ids)))
            if img:
                words.append(f"img={img}")
            if shared:
                words.append("ck=" + ",".join(map(str, shared)))
            self._send(" ".join(words) + " ids=" + ",".join(map(str, ids)))
            while True:
                try:
                    kind, x = q.get(timeout=POLL_S)
                except queue.Empty:
                    if not cancelled and gone():
                        cancelled = True
                        self._cancel(rid)
                    continue
                if kind == "T":
                    if not cancelled:
                        yield x
                elif kind == "E":
                    ended = True
                    if ends is not None:
                        ends.append(x)
                    if x.reason == "error":
                        raise EngineError("the engine failed the request (reason=error)")
                    yield x
                    return
                else:
                    ended = True
                    raise EngineError(x)
        finally:
            if not ended:                       # closed early: cancel and drain to the E line, so turns stay in step
                if not cancelled:
                    self._cancel(rid)
                end = self._drain(q)
                if end is not None and ends is not None:
                    ends.append(end)
            with self.lock:
                self.active = None

    def _cancel(self, rid: int) -> None:
        try:
            self._send(f"C id={rid}")
        except EngineError:
            pass

    def _drain(self, q: queue.Queue) -> End | None:
        """Read to the request's E line (None when the engine died, or said nothing for a minute)."""
        while True:
            try:
                kind, x = q.get(timeout=60)
            except queue.Empty:
                log("no E line 60 s after a cancel; going on")
                return None
            if kind == "E":
                return x
            if kind == "X":
                return None


def from_env() -> Engine:
    """The engine command from JADE_ENGINE_CMD (a shell-quoted command line), else the build in JADE_ROOT (default: the
    tree this server lives in)."""
    root = env("ROOT", str(Path(__file__).resolve().parents[1]))
    cmd = env("ENGINE_CMD") or f"{root}/jade --serve"
    return Engine(shlex.split(cmd), env=dict(os.environ),
                  ready_timeout=float(env("READY_TIMEOUT", "600")))
