"""Muse Glimmer 1.5's chat format for the server (JADE_FAMILY=glimmer): requests rendered with the official chat template
(ref/glimmer/chat_template.jinja), tokenized, and the reply parsed back into reasoning, content and tool calls.

The format (the template's comments and vLLM's muse reasoning / tool parsers):
  <|begin_of_text|><|start|>system<|message|>...<|eot|><|start|>user<|message|>...<|eot|><|start|>assistant
and the model continues the assistant turn with messages, each a header and a body:
   to=self<|message|>reasoning<|eom|>
  <|start|>assistant to=user<|message|>the answer<|eot|>
  <|start|>assistant to=commentary<|message|>a visible update before tool calls<|eom|>
  <|start|>assistant to=TOOL<|message|><atem:function_calls><atem:invoke name="TOOL">
      <atem:parameter name="k">v</atem:parameter>...</atem:invoke></atem:function_calls><|eot|>
<|eot|> ends the turn (the engine stops there), <|eom|> ends a message. reasoning_effort is low / medium / high /
xhigh ("Reasoning strength: 8 / 32 / 256 / 512" in the system turn); "off" and "none" are read as low (Glimmer has no
off). Control tokens in client text are escaped by the template ("<|" -> "< |"), so text tokenizes whole.

The detokenizer writes the four framing tokens as marks of their own (private-use characters), so the parser never
mistakes text the model writes for framing.
"""
from __future__ import annotations

import html
import json
import re
import threading
import time
from collections import deque
from pathlib import Path

import chat
import qwen4_text as qt
from config import env

REF = Path(env("GLIMMER_REF", Path(__file__).resolve().parents[1] / "ref" / "glimmer"))
EOS_ID, EOT_ID, EOM_ID, START_ID, MESSAGE_ID = 200001, 200008, 200007, 200022, 200023
PATCH_ID, IMAGE_START_ID, IMAGE_END_ID = 200092, 200080, 200081   # <|patch|>, <|image_start|>, <|image_end|>
IMAGE_TYPES = ("image_url", "input_image", "image")
BOS = "<|begin_of_text|>"
EFFORTS = ("low", "medium", "high", "xhigh")
EFFORT_ALIASES = {"off": "low", "none": "low", "minimal": "low", "max": "xhigh"}

# framing tokens -> marks (the detokenizer's output for them)
MARK = {"<|start|>": "", "<|message|>": "", "<|eom|>": "", "<|eot|>": ""}
M_START, M_MSG, M_EOM, M_EOT = (MARK[k] for k in ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>"))


def effort_of(req: dict) -> str:
    """The request's reasoning effort: reasoning_effort, or reasoning.effort (Responses style); default high."""
    e = req.get("reasoning_effort")
    if e is None and isinstance(req.get("reasoning"), dict):
        e = req["reasoning"].get("effort")
    if e is None:
        return env("GLIMMER_EFFORT", "high")
    if not isinstance(e, str):
        raise ValueError(f"reasoning_effort: expected a string, not {e!r}")
    e = EFFORT_ALIASES.get(e.lower(), e.lower())
    if e not in EFFORTS:
        raise ValueError(f"reasoning_effort: {e!r} is not one of low, medium, high, xhigh (off reads as low)")
    return e


def _arguments(args) -> dict:
    """A tool call's arguments as the template wants them (a mapping), from OpenAI's JSON string."""
    if isinstance(args, dict):
        return args
    if args in (None, ""):
        return {}
    try:
        v = json.loads(args)
    except (TypeError, ValueError):
        raise ValueError(f"tool_calls: arguments are not JSON: {str(args)[:200]!r}") from None
    if not isinstance(v, dict):
        raise ValueError("tool_calls: arguments must be a JSON object")
    return v


def image_url(part: dict) -> str:
    """The URL of an image part (image_url: {"url": ...} or a string; input_image / image: the same or "image_url")."""
    u = part.get("image_url", part.get("image", part.get("url")))
    if isinstance(u, dict):
        u = u.get("url")
    if not isinstance(u, str) or not u:
        raise ValueError("an image part without a URL (image_url.url: a data: URL or an http(s) URL)")
    return u


def to_messages(req: dict, images: bool = False) -> tuple[list[dict], list[dict] | None]:
    """OpenAI chat messages and tools as the template reads them (image parts only with images: the vision encoder
    is loaded; the template writes <|patch|> for each)."""
    msgs = req.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise ValueError("messages: at least one message is required")
    out = []
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError(f"messages: bad message {str(m)[:200]!r}")
        m = dict(m)
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                t = part.get("type") if isinstance(part, dict) else None
                if t in ("video_url", "video", "input_video"):
                    raise ValueError("video input is not supported by this server for Muse Glimmer")
                if t in IMAGE_TYPES and not images:
                    raise ValueError("image input is off (start the server with JADE_VISION=1)")
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = dict((tc or {}).get("function") or {})
                fn["arguments"] = _arguments(fn.get("arguments"))
                calls.append({**tc, "function": fn})
            m["tool_calls"] = calls
        out.append(m)
    tools = req.get("tools") or None
    if tools is not None and not isinstance(tools, list):
        raise ValueError("tools: expected a list")
    if req.get("tool_choice") not in (None, "auto", "none") and tools:
        raise ValueError("tool_choice: only \"auto\" and \"none\" are supported for Muse Glimmer")
    if req.get("tool_choice") == "none":
        tools = None
    return out, tools


class GlimmerPrompts:
    """Builds the engine prompt of a chat request (the ChatPrompts interface of chat.py)."""

    def __init__(self, tok: chat.Tokenizer, template_path: Path = REF / "chat_template.jinja"):
        self.tok = tok
        self.template = qt.ChatTemplate.from_file(template_path)
        self.defaults = chat.Defaults(REF / "generation_config.json")
        self.recent: deque = deque(maxlen=chat.SHARED_RECENT)
        self.lock = threading.Lock()

    def render(self, messages, tools, effort: str, date: str | None = None) -> str:
        try:
            return self.template.render(messages, tools=tools, add_generation_prompt=True, bos_token=BOS,
                                        reasoning_effort=effort,
                                        current_date=date or env("GLIMMER_DATE") or time.strftime("%Y-%m-%d"))
        except qt.TemplateRequestError as e:
            raise ValueError(str(e)) from None

    def encode(self, messages, tools, effort: str) -> tuple[list[int], int]:
        """(ids, head): the prompt's ids and how many of them are the system turn (a shared prefix)."""
        ids = self.tok.encode(self.render(messages, tools, effort))
        head = ids.index(EOT_ID) + 1 if EOT_ID in ids else 0
        return ids, head

    def shared(self, ids: list[int], head: int) -> list[int]:
        """The end of the system turn (and the longest common part with a recent different one): the engine keeps
        checkpoints there for other sessions."""
        if head < 64 or head >= len(ids):
            return []
        sys_ids = tuple(ids[:head])
        with self.lock:
            common = max((len(_common(sys_ids, r)) for r in self.recent if r != sys_ids), default=0)
            if sys_ids in self.recent:
                self.recent.remove(sys_ids)
            self.recent.append(sys_ids)
        return ([common] if chat.SHARED_MIN <= common < head else []) + [head]

    def build(self, req: dict, max_ctx: int, vision=None) -> chat.Prompt:
        chat.check_unsupported(req)
        messages, tools = to_messages(req, images=vision is not None)
        ids, head = self.encode(messages, tools, effort_of(req))
        pics = []
        if vision is not None:   # each image's <|patch|> becomes <|image_start|>, one <|patch|> per encoder row, <|image_end|>
            import vision as qv  # (its fetch: data: and http(s) URLs)
            urls = [image_url(p) for m in messages if isinstance(m.get("content"), list)
                    for p in m["content"] if isinstance(p, dict) and p.get("type") in IMAGE_TYPES]
            pics = [vision.picture(qv.fetch(u)) for u in urls]
            if pics:
                n = [vision.rows(p).shape[0] for p in pics]
                at = [i for i, t in enumerate(ids) if t == PATCH_ID]
                if len(at) != len(pics):
                    raise ValueError(f"the prompt has {len(at)} image placeholders for {len(pics)} images")
                out, prev = [], 0
                for i, k in zip(at, n):
                    out += ids[prev:i] + [IMAGE_START_ID] + [PATCH_ID] * k + [IMAGE_END_ID]
                    prev = i + 1
                ids = out + ids[prev:]
        room = max_ctx - chat.CTX_SLACK - len(ids)
        if room < 1:
            raise ValueError(f"request exceeds the context window: the prompt ({len(ids)} tokens) leaves no room "
                             f"to answer in the engine's context ({max_ctx} tokens)")
        asked = chat.max_tokens_of(req)
        return chat.Prompt(ids=ids, thinking=True, tools=tools, force=None, forced_now=False,
                           max_new=min(asked, room) if asked else room, stops=qt.stop_strings(req),
                           sampling=chat.sampling_of(req, self.defaults), shared=self.shared(ids, head), images=pics)

    def parser(self, prompt: chat.Prompt) -> "GlimmerParser":
        return GlimmerParser(prompt.tools)

    def marks(self) -> dict[int, str]:
        return {self.tok.tok.token_to_id(tag): mark for tag, mark in MARK.items()}

    def as_marked(self, text: str) -> str:
        for tag, mark in MARK.items():
            text = text.replace(tag, mark)
        return text


def _common(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return a[:n]


# ------------------------------------------------------------------------------------------------ reply parsing
_RECIPIENT = re.compile(r"to=([^\s<]+)")
_INVOKE = re.compile(r'<atem:invoke\s+name="([^"]*)"\s*>(.*?)</atem:invoke>', re.S)
_PARAM = re.compile(r'<atem:parameter\s+name="([^"]*)"\s*>(.*?)</atem:parameter>', re.S)
_PARTIAL_CALL = "<atem:function_calls>"


def _schema_types(tools) -> dict[str, dict[str, str]]:
    """{function name: {parameter: JSON type}} from the request's tools (namespaced ones as ns.fn)."""
    out: dict[str, dict[str, str]] = {}

    def add(name, fn):
        props = ((fn or {}).get("parameters") or {}).get("properties") or {}
        out[name] = {k: (v or {}).get("type", "") if isinstance(v, dict) else "" for k, v in props.items()}

    for t in tools or []:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "namespace":
            for m in t.get("tools") or []:
                fn = m.get("function", m)
                add(f"{t.get('name')}.{fn.get('name')}", fn)
        else:
            fn = t.get("function", t)
            add(fn.get("name"), fn)
    return out


def _value(raw: str, kind):
    """A parameter's text as JSON value: strings as written, everything else parsed (falling back to the text)."""
    if kind == "string" or (isinstance(kind, list) and kind == ["string"]):
        return raw
    s = raw.strip()
    try:
        return json.loads(s)
    except ValueError:
        return raw


def parse_calls(body: str, recipient: str, types: dict) -> list[qt.ToolCall]:
    """The ATEM calls in a tool message's body (one per message in practice)."""
    calls = []
    for name, inner in _INVOKE.findall(body):
        name = html.unescape(name) or recipient
        kinds = types.get(name, {})
        args = {}
        for k, v in _PARAM.findall(inner):
            k = html.unescape(k)
            args[k] = _value(v, kinds.get(k))
        calls.append(qt.ToolCall(name, args))
    return calls


class GlimmerParser:
    """Feeds on the detokenized reply (framing tokens as marks) and yields qwen4_text.Event's: reasoning (to=self),
    content (to=user, to=commentary, or a message without a recipient), tool_call (any other recipient, its ATEM
    body parsed once the message ends)."""

    def __init__(self, tools):
        self.types = _schema_types(tools)
        self.state = "header"          # header: before <|message|>; body: inside a message; done: after <|eot|>
        self.header = ""
        self.kind = None               # "reasoning" | "content" | "tool"
        self.recipient = None
        self.held = ""                 # body text held back (a tool body, or a tail of the answer)
        self.sent_any = False

    def _open(self):
        m = _RECIPIENT.search(self.header)
        self.recipient = m.group(1) if m else None
        if self.recipient == "self":
            self.kind = "reasoning"
        elif self.recipient in (None, "user", "commentary", "assistant", "developer"):
            self.kind = "content"
        else:
            self.kind = "tool"
        self.header = ""
        self.held = ""
        self.state = "body"

    def _close(self):
        evs = []
        if self.kind == "tool":
            calls = parse_calls(self.held, self.recipient, self.types)
            if calls:
                evs += [qt.Event("tool_call", call=c) for c in calls]
            elif self.held.strip():         # a tool message without a parseable call: show it as text
                evs.append(qt.Event("content", self.held))
        self.held = ""
        self.kind = None
        self.state = "header"
        return evs

    def feed(self, text: str) -> list:
        evs = []
        for piece in re.split(f"([{M_START}{M_MSG}{M_EOM}{M_EOT}])", text):
            if not piece:
                continue
            if piece == M_START:
                if self.state == "body":
                    evs += self._close()
                self.header = ""
                self.state = "header"
            elif piece == M_MSG:
                if self.state == "header":
                    self._open()
                elif self.kind != "tool":   # a stray <|message|> inside a body: keep it as text
                    evs.append(qt.Event(self.kind, "<|message|>"))
            elif piece in (M_EOM, M_EOT):
                if self.state == "body":
                    evs += self._close()
                if piece == M_EOT:
                    self.state = "done"
            elif self.state == "header":
                self.header += piece
                if len(self.header) > 512:      # no header after all: the model wrote plain text
                    self.kind, self.state = "content", "body"
                    evs.append(qt.Event("content", self.header))
                    self.header = ""
            elif self.state == "body":
                if self.kind == "tool":
                    self.held += piece
                else:
                    evs.append(qt.Event(self.kind, piece))
            # state done: nothing more (the engine stops at <|eot|>)
        return [e for e in evs if e.kind == "tool_call" or e.text]

    def finish(self) -> list:
        """The reply ended (length or stop): a message still open is flushed (an unfinished tool call as text)."""
        evs = []
        if self.state == "body" and self.kind == "tool":
            calls = parse_calls(self.held, self.recipient, self.types) if "</atem:invoke>" in self.held else []
            evs += [qt.Event("tool_call", call=c) for c in calls] if calls else (
                [qt.Event("content", self.held)] if self.held.strip() else [])
        elif self.state == "header" and self.header.strip() and M_MSG not in self.header:
            pass                                # a header cut off: nothing to show
        self.state = "done"
        return evs
