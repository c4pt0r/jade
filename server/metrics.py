"""Prometheus metrics for the jade server (GET /metrics, text exposition format 0.0.4).

Counters and histograms are updated once per finished chat completion (Metrics.observe); the gauges that describe
the engine (up, queue, starts, context) are read when /metrics is scraped.
"""
from __future__ import annotations

import threading

# histogram buckets
_SECONDS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120)
_TOKENS = (64, 256, 1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144)
_TPS = (50, 100, 200, 300, 400, 500, 600, 800, 1000, 1500, 2000)


class _Hist:
    def __init__(self, buckets):
        self.buckets = buckets
        self.counts = [0] * len(buckets)
        self.sum = 0.0
        self.n = 0

    def add(self, v: float) -> None:
        self.sum += v
        self.n += 1
        for i, b in enumerate(self.buckets):
            if v <= b:
                self.counts[i] += 1

    def render(self, name: str, out: list) -> None:
        for b, c in zip(self.buckets, self.counts):
            out.append(f'{name}_bucket{{le="{b}"}} {c}')
        out.append(f'{name}_bucket{{le="+Inf"}} {self.n}')
        out.append(f"{name}_sum {self.sum:.6f}")
        out.append(f"{name}_count {self.n}")


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests: dict[tuple[str, str], int] = {}   # (finish, outcome) -> count
        self.prompt_tokens = 0
        self.cached_tokens = 0
        self.completion_tokens = 0
        self.prefill_seconds = 0.0
        self.gen_seconds = 0.0
        self.h_prefill = _Hist(_SECONDS)
        self.h_duration = _Hist(_SECONDS)
        self.h_prompt = _Hist(_TOKENS)
        self.h_tps = _Hist(_TPS)
        self.last_tps = 0.0
        self.last_prompt = 0
        self.last_prefill_tps = 0.0

    def observe(self, *, finish: str, outcome: str, prompt: int, reused: int, completion: int,
                prefill_ms: float, gen_ms: float, duration_s: float) -> None:
        """One finished request. outcome: ok | client_gone | cancelled | error."""
        with self.lock:
            key = (finish or "none", outcome)
            self.requests[key] = self.requests.get(key, 0) + 1
            self.prompt_tokens += prompt
            self.cached_tokens += reused
            self.completion_tokens += completion
            self.prefill_seconds += prefill_ms / 1e3
            self.gen_seconds += gen_ms / 1e3
            self.h_prefill.add(prefill_ms / 1e3)
            self.h_duration.add(duration_s)
            self.h_prompt.add(prompt)
            self.last_prompt = prompt
            if prefill_ms > 0 and prompt > reused:
                self.last_prefill_tps = (prompt - reused) / (prefill_ms / 1e3)
            if gen_ms > 0 and completion > 1:
                tps = completion / (gen_ms / 1e3)
                self.h_tps.add(tps)
                self.last_tps = tps

    def render(self, *, model: str, up: bool, queued: int, starts: int, max_ctx: int) -> str:
        out: list[str] = []

        def head(name, kind, text):
            out.append(f"# HELP {name} {text}")
            out.append(f"# TYPE {name} {kind}")

        with self.lock:
            head("jade_info", "gauge", "Served model (value is always 1).")
            out.append(f'jade_info{{model="{model}"}} 1')
            head("jade_engine_up", "gauge", "1 when the engine is loaded and serving.")
            out.append(f"jade_engine_up {int(up)}")
            head("jade_engine_starts_total", "counter", "Engine processes started (restarts after a crash count).")
            out.append(f"jade_engine_starts_total {starts}")
            head("jade_queue_waiting", "gauge", "Requests waiting for the engine.")
            out.append(f"jade_queue_waiting {queued}")
            head("jade_max_context_tokens", "gauge", "The engine's context limit.")
            out.append(f"jade_max_context_tokens {max_ctx}")
            head("jade_requests_total", "counter", "Finished chat completions by finish reason and outcome.")
            for (finish, outcome), n in sorted(self.requests.items()):
                out.append(f'jade_requests_total{{finish="{finish}",outcome="{outcome}"}} {n}')
            head("jade_prompt_tokens_total", "counter", "Prompt tokens of finished requests.")
            out.append(f"jade_prompt_tokens_total {self.prompt_tokens}")
            head("jade_prompt_cached_tokens_total", "counter", "Prompt tokens restored from a checkpoint instead of prefilled.")
            out.append(f"jade_prompt_cached_tokens_total {self.cached_tokens}")
            head("jade_completion_tokens_total", "counter", "Generated tokens.")
            out.append(f"jade_completion_tokens_total {self.completion_tokens}")
            head("jade_prefill_seconds_total", "counter", "Engine time spent on prefill.")
            out.append(f"jade_prefill_seconds_total {self.prefill_seconds:.6f}")
            head("jade_generation_seconds_total", "counter", "Engine time spent generating.")
            out.append(f"jade_generation_seconds_total {self.gen_seconds:.6f}")
            head("jade_prefill_seconds", "histogram", "Prefill time per request (about the engine's time to first token).")
            self.h_prefill.render("jade_prefill_seconds", out)
            head("jade_request_duration_seconds", "histogram", "Wall time per request, from arrival to the last byte.")
            self.h_duration.render("jade_request_duration_seconds", out)
            head("jade_prompt_tokens", "histogram", "Prompt size per request.")
            self.h_prompt.render("jade_prompt_tokens", out)
            head("jade_decode_tokens_per_second", "histogram", "Decode speed per request (requests of 2+ tokens).")
            self.h_tps.render("jade_decode_tokens_per_second", out)
            head("jade_last_decode_tokens_per_second", "gauge", "Decode speed of the latest request.")
            out.append(f"jade_last_decode_tokens_per_second {self.last_tps:.1f}")
            head("jade_last_prefill_tokens_per_second", "gauge", "Prefill speed of the latest request (new tokens only).")
            out.append(f"jade_last_prefill_tokens_per_second {self.last_prefill_tps:.1f}")
            head("jade_last_prompt_tokens", "gauge", "Prompt size of the latest request.")
            out.append(f"jade_last_prompt_tokens {self.last_prompt}")
        return "\n".join(out) + "\n"
