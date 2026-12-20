"""An OpenAI chat request as the engine's prompt: messages rendered with the official Qwen4 chat template, tokenized,
and what the reply needs to be read back (thinking on or off, the tools, a forced call's opening, the stop strings,
the sampling).

Tokenizing: the template gives one flat string, and the comment at its top says re-tokenizing that string does not
give the ids the model was trained on. Qwen's own encoder (qwen4_encoding.py) renders the same text as segments, each
tokenized on its own, with control-token text in data kept as text. When its text equals the template's (it always
should), the prompt is tokenized by its segments; otherwise the template's string is tokenized whole, with the
control-token text inside messages kept as text."""
from __future__ import annotations

import json
import os
from array import array
import sys
import random
import threading
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path

from tokenizers import Tokenizer as HFTokenizer

import qwen4_encoding
import qwen4_text as qt
from config import env

REF = Path(env("REF", Path(__file__).resolve().parents[1] / "ref"))
IM_END_ID, EOT_ID = 248046, 248044          # the engine always stops on these
THINK_END_ID = 248069                       # </think>
IMAGE_PAD_ID = 248056                       # <|image_pad|>: one per image in the template, one per row in the prompt
CTX_SLACK = 16                              # the engine stops once host_pos + MAXT reaches the context
SHARED_RECENT = 8                           # system prefixes remembered for their common part with a new one
SHARED_MIN = 256                            # a shared prefix this short is not worth a checkpoint
SEG_CACHE_BYTES = 128 << 20                 # segment ids kept for the next request of a conversation (estimated bytes)


def _byte_decoder() -> dict[str, int]:
    """GPT-2's byte-level alphabet, inverted: the vocabulary's printable stand-in characters -> their bytes."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _seg_bytes(key, ids) -> int:
    """What a segment cache entry holds, roughly: its text (up to 4 bytes a character), its ids (an int object and a
    tuple slot each) and the entry's own overhead (key tuple, value tuple, dict slot)."""
    return 4 * len(key[1]) + 36 * len(ids) + 300


class Tokenizer:
    """Qwen4's tokenizer (tokenizer.json): encoding with control-token text parsed except in given plain spans, and
    each id's bytes for incremental decoding."""

    def __init__(self, path: str | Path = REF / "tokenizer.json"):
        self.tok = HFTokenizer.from_file(str(path))
        self.plain = HFTokenizer.from_file(str(path))
        self.plain.encode_special_tokens = True          # control-token text in data is text
        dec = _byte_decoder()
        vocab = self.tok.get_vocab(with_added_tokens=False)
        self.bytes: list[bytes] = [b""] * self.tok.get_vocab_size(with_added_tokens=True)
        for s, i in vocab.items():
            self.bytes[i] = bytes(dec[c] for c in s)
        self.controls = []                               # the added tokens: matched anywhere in text
        for t in json.loads(Path(path).read_text(encoding="utf-8"))["added_tokens"]:
            self.bytes[t["id"]] = t["content"].encode("utf-8")
            self.controls.append(t["content"])
        self.literals = qt.literal_tags(self.controls)
        self.seg_cache: OrderedDict = OrderedDict()      # (allow_special, text) -> ids: segments tokenize alone, so
        self.seg_cache_bytes = 0                         # a conversation's earlier turns need not be tokenized again
        self.seg_lock = threading.Lock()

    def encode(self, text: str, plain=()) -> list[int]:
        """`text` with control-token text read as tokens, except inside the (start, end) spans of `plain`."""
        if not plain:
            return self.tok.encode(text, add_special_tokens=False).ids
        ids, at = [], 0
        for a, b in plain:
            if a > at:
                ids += self.tok.encode(text[at:a], add_special_tokens=False).ids
            ids += self.plain.encode(text[a:b], add_special_tokens=False).ids
            at = b
        if at < len(text):
            ids += self.tok.encode(text[at:], add_special_tokens=False).ids
        return ids

    def encode_segments(self, segs) -> list[int]:
        """Each segment tokenized on its own: control-token text is a token only where the segment allows it."""
        return [t for ids in self.encode_each(segs) for t in ids]

    def encode_each(self, segs) -> list[list[int]]:
        """The ids of each segment, tokenized on its own (an empty segment has none). Segments seen recently come from
        a cache: a conversation resends all its earlier turns with every request."""
        segs = list(segs)
        out: list = [()] * len(segs)
        miss = []
        with self.seg_lock:
            for k, s in enumerate(segs):
                if s.text:
                    ids = self.seg_cache.get((s.allow_special, s.text))
                    if ids is None:
                        miss.append(k)
                    else:
                        self.seg_cache.move_to_end((s.allow_special, s.text))
                        out[k] = ids
        special = [k for k in miss if segs[k].allow_special]
        data = [k for k in miss if not segs[k].allow_special]
        for tok, idx in ((self.tok, special), (self.plain, data)):
            if idx:
                for k, enc in zip(idx, tok.encode_batch([segs[k].text for k in idx], add_special_tokens=False)):
                    out[k] = tuple(enc.ids)
        if miss:
            with self.seg_lock:
                for k in miss:
                    key = (segs[k].allow_special, segs[k].text)
                    if key not in self.seg_cache:
                        self.seg_cache[key] = out[k]
                        self.seg_cache_bytes += _seg_bytes(key, out[k])
                while self.seg_cache_bytes > SEG_CACHE_BYTES and self.seg_cache:
                    self.seg_cache_bytes -= _seg_bytes(*self.seg_cache.popitem(last=False))
        return out

    def token_bytes(self, t: int) -> bytes:
        return self.bytes[t] if 0 <= t < len(self.bytes) else b""

    def decode(self, ids) -> str:
        return b"".join(self.token_bytes(t) for t in ids).decode("utf-8", errors="replace")


class Defaults:
    """The sampling a request leaves out: generation_config.json's, each overridable from the environment
    (JADE_TEMPERATURE, JADE_TOP_P, JADE_TOP_K)."""

    def __init__(self, path: Path = REF / "generation_config.json"):
        try:
            gen = json.loads(path.read_text())
        except (OSError, ValueError):
            gen = {}
        self.temperature = float(env("TEMPERATURE", gen.get("temperature", 1.0)))
        self.top_p = float(env("TOP_P", gen.get("top_p", 0.95)))
        self.top_k = int(env("TOP_K", gen.get("top_k", 20)))


@dataclass
class Prompt:
    ids: list[int]
    thinking: bool                  # the reply opens inside its thinking
    tools: list[dict] | None
    force: str | None               # a forced call's opening, written after the thinking (or ending the prompt)
    forced_now: bool                # ... already at the end of the prompt (thinking off)
    max_new: int
    stops: list[str]
    sampling: dict = field(default_factory=dict)    # temp, top_p, top_k, seed
    images: list = field(default_factory=list)      # vision.Picture per image, in prompt order
    shared: list = field(default_factory=list)      # positions other sessions' prompts share (the engine's ck=)


def _number(req, key, kind, lo, hi):
    v = req.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (kind is int and not float(v).is_integer()):
        raise ValueError(f"{key}: expected a {'whole ' if kind is int else ''}number, not {v!r}")
    if not lo <= v <= hi:
        raise ValueError(f"{key}: {v} is out of range [{lo}, {hi}]")
    return kind(v)


def max_tokens_of(req: dict) -> int:
    """max_completion_tokens or max_tokens (OpenAI's two names); 0 when neither: the rest of the context."""
    for key in ("max_completion_tokens", "max_tokens"):
        v = req.get(key)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"{key}: expected a whole number >= 0, not {v!r}")
        if v:
            return v
    return 0


def sampling_of(req: dict, defaults: Defaults) -> dict:
    temp = _number(req, "temperature", float, 0.0, 2.0)
    top_p = _number(req, "top_p", float, 0.0, 1.0)
    top_k = _number(req, "top_k", int, 0, 1 << 20)
    seed = _number(req, "seed", int, -(1 << 63), (1 << 64) - 1)
    if top_p == 0.0:
        raise ValueError("top_p: must be above 0")
    return {"temp": defaults.temperature if temp is None else temp,
            "top_p": defaults.top_p if top_p is None else top_p,
            "top_k": defaults.top_k if top_k is None else top_k,
            "seed": random.getrandbits(32) if seed is None else seed % (1 << 32)}


def check_unsupported(req: dict) -> None:
    """Refuse what this server cannot honor, before anything runs, rather than answer something else."""
    n = req.get("n")
    if n is not None and n != 1:
        raise ValueError(f"n: only 1 choice per request, not {n!r}")
    if req.get("logprobs") or req.get("top_logprobs"):
        raise ValueError("logprobs are not supported by this server")
    fmt = req.get("response_format")
    if fmt is not None and not (isinstance(fmt, dict) and fmt.get("type") in (None, "text")):
        raise ValueError("response_format: only {\"type\": \"text\"} is supported (no JSON mode or schemas)")


def expand_images(ids: list[int], images: list) -> list[int]:
    """Each image's single pad id as its rows' pads (the processor's expansion, in token space)."""
    pads = [k for k, t in enumerate(ids) if t == IMAGE_PAD_ID]
    if len(pads) != len(images):
        raise ValueError(f"the prompt has {len(pads)} image placeholders for {len(images)} images")
    out, at = [], 0
    for k, pic in zip(pads, images):
        out += ids[at:k] + [IMAGE_PAD_ID] * pic.tokens
        at = k + 1
    return out + ids[at:]


def common_prefix(a: bytes, b: bytes) -> int:
    """How many leading int32 ids two id strings share: len(os.path.commonprefix) of the id lists, found by bisecting
    on byte-slice comparisons (memcmp) instead of a Python loop over thousands of ids."""
    n = min(len(a), len(b)) // 4 * 4
    if a[:n] == b[:n]:
        return n // 4
    lo, hi = 0, n                       # a[:lo] == b[:lo], a[:hi] != b[:hi]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo // 4


class ChatPrompts:
    """Builds the engine prompt of a chat request."""

    def __init__(self, tok: Tokenizer, template_path: Path = REF / "chat_template.jinja", defaults: Defaults = None):
        self.tok = tok
        self.template = qt.ChatTemplate.from_file(template_path)
        self.encoder = qwen4_encoding.Qwen4ChatEncoder()
        self.defaults = defaults or Defaults()
        self.recent: deque = deque(maxlen=SHARED_RECENT)   # recent system prefixes (ids as int32 bytes)
        self.lock = threading.Lock()

    def render_flat(self, messages, tools, kwargs) -> tuple[str, list]:
        """(prompt, plain spans): the template's string, with think, tool and other control-token text inside messages
        kept as text, only the template's own special."""
        marked, marked_tools, changed = qt.mark_think_literals(messages, tools, self.tok.literals)
        prompt = self.template.render(marked, tools=marked_tools, add_generation_prompt=True, **kwargs)
        if not changed:
            return prompt, []
        return qt.unmark_think_literals(prompt, self.tok.literals)

    def encode(self, messages, tools, kwargs) -> tuple[list[int], int]:
        """(ids, head): the prompt's ids, the template's text tokenized by the encoder's segments (see the module
        comment), and how many of them are the leading system turns (reasoning effort, system prompt, tools); 0 when
        the text was tokenized whole."""
        try:
            text = self.template.render(messages, tools=tools, add_generation_prompt=True, **kwargs)
        except qt.TemplateRequestError as e:
            raise ValueError(str(e)) from None
        try:
            segs = self.encoder.encode(messages, tools, add_generation_prompt=True, **kwargs)
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            segs, why = None, f"the encoder refused it ({e})"
        else:
            why = "its text differs from the template's"
        if segs is not None and "".join(s.text for s in segs) == text:
            k = next((i for i, s in enumerate(segs) if not s.tag.startswith(("sys/", "tools/"))), len(segs))
            each = self.tok.encode_each(segs)                                   # segments encode alone
            return [t for ids in each for t in ids], sum(len(ids) for ids in each[:k])
        print(f"[server] warning: prompt tokenized whole: {why}", file=sys.stderr, flush=True)
        return self.tok.encode(*self.render_flat(messages, tools, kwargs)), 0

    def shared(self, ids: list[int], head: int) -> list[int]:
        """The positions where this prompt's prefix is likely another session's too, for the engine's shared-prefix
        checkpoints: the end of its system turns, and before it the longest common part with a recent different
        system prefix (pi's differ in the working directory near their end, say)."""
        if head < SHARED_MIN or head >= len(ids):
            return []
        sys_ids = array("i", ids[:head]).tobytes()     # compared as bytes: equality and prefixes run as memcmp
        with self.lock:
            common = max((common_prefix(sys_ids, r) for r in self.recent if r != sys_ids), default=0)
            if sys_ids in self.recent:
                self.recent.remove(sys_ids)
            self.recent.append(sys_ids)
        return ([common] if SHARED_MIN <= common < head else []) + [head]

    def build(self, req: dict, max_ctx: int, vision=None) -> Prompt:
        """The prompt of a request. `vision` (vision.Vision) reads its images; without it image parts are a 400."""
        check_unsupported(req)
        messages, tools, kwargs = qt.openai_to_messages(req, images=vision is not None)
        if not messages:
            raise ValueError("messages: at least one message is required")
        tools, force = qt.forced_call(req.get("tool_choice"), tools)
        thinking = kwargs.get("enable_thinking", True) is not False
        ids, head = self.encode(messages, tools, kwargs)
        images = [vision.picture(src) for src in qt.image_sources(messages)] if vision is not None else []
        shared = self.shared(ids, head) if IMAGE_PAD_ID not in ids[:head] else []   # positions before any image
        if images:
            ids = expand_images(ids, images)
        forced_now = bool(force) and not thinking
        if forced_now:                              # the prompt ends <think></think>: the call opens right away
            ids += self.tok.encode(force)
        room = max_ctx - CTX_SLACK - len(ids)
        if room < 1:
            raise ValueError(f"request exceeds the context window: the prompt ({len(ids)} tokens) leaves no room "
                             f"to answer in the engine's context ({max_ctx} tokens)")
        asked = max_tokens_of(req)
        max_new = min(asked, room) if asked else room
        return Prompt(ids=ids, thinking=thinking, tools=tools, force=force, forced_now=forced_now, max_new=max_new,
                      stops=qt.stop_strings(req), sampling=sampling_of(req, self.defaults), images=images,
                      shared=shared)

    def parser(self, prompt: Prompt) -> qt.Qwen4Parser:
        return qt.Qwen4Parser(thinking=prompt.thinking, tools=prompt.tools, stream_tools=True)

    def marks(self) -> dict[int, str]:
        """{id: mark} of the control tokens the parser reads by id."""
        return {self.tok.tok.token_to_id(tag): mark for tag, mark in qt.MARK.items()}

    def as_marked(self, text: str) -> str:
        """Text the server writes for the model (a forced opening) as the detokenizer would have given it."""
        for tag, mark in qt.MARK.items():
            text = text.replace(tag, mark)
        return text
