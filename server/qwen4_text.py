"""Text layer between OpenAI clients and the engine (no model, no GPU): the chat template, the request's messages in the
template's form, and the streamed reply parsed into reasoning, content and tool calls.

Vendored from Basalt v0.7.1 (serve/frontend.py, serve/models/qwen4.py, serve/util/text.py), MIT License,
Copyright (c) 2026 Jesús Gulfo. Pruned to what an OpenAI chat endpoint for Qwen4 needs: the Anthropic and Responses
shapes, media, documents and the structured-output pieces are gone; images are refused.
"""
from __future__ import annotations

import codecs
import functools
import json
import re
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import jinja2
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment


# ------------------------------------------------------------------------------------------------ template
class TemplateRequestError(jinja2.exceptions.TemplateError, ValueError):
    """The template refused the messages; a ValueError so the client gets a 400 with its message."""


class _Generation(Extension):
    """transformers' `{% generation %}` block (it marks the assistant's tokens for training masks): its body renders as
    it is."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

    def _body(self, caller):
        return caller()


class _Sandbox(ImmutableSandboxedEnvironment):
    """jinja2's immutable sandbox with its attribute check remembered per (type, attribute): the check reads only the
    object's type (isinstance tests) and the attribute's name, and a template asks the same few thousand times per
    render (every message's role, content, ...)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._safe: dict = {}

    def is_safe_attribute(self, obj, attr, value) -> bool:
        key = (type(obj), attr)
        safe = self._safe.get(key)
        if safe is None:
            safe = self._safe[key] = super().is_safe_attribute(obj, attr, value)
        return safe


class ChatTemplate:
    """The model's chat template, rendered with the Jinja settings of transformers' apply_chat_template."""

    @classmethod
    def from_file(cls, path: str | Path) -> "ChatTemplate":
        return cls(Path(path).read_text(encoding="utf-8"))

    def __init__(self, source: str):
        def raise_exception(message):
            raise TemplateRequestError(message)

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        env = _Sandbox(trim_blocks=True, lstrip_blocks=True,
                       extensions=["jinja2.ext.loopcontrols", _Generation])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        self.source = source
        self.template = env.from_string(self.source)

    def render(self, messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = True,
               **kwargs) -> str:
        return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                    **kwargs)



# ------------------------------------------------------------------------------------------------ requests
IMAGE_PARTS = ("image_url", "input_image", "image")
MEDIA_PARTS = IMAGE_PARTS + ("video_url", "input_video", "video", "input_audio", "audio")


def _image_source(part: dict):
    """An image part's URL: OpenAI's {"image_url": {"url": ...}} (or a bare string), the Responses API's
    {"image_url": "..."} and {"image": "..."}."""
    src = part.get("image_url", part.get("image", part.get("url")))
    if isinstance(src, dict):
        src = src.get("url")
    if not isinstance(src, str) or not src:
        raise ValueError(f"a {part.get('type')} content part needs an image URL (image_url.url)")
    return src


def _text_of(content, images: bool = False):
    """A message's content as the template's: a string, or the text parts joined. With `images`, content that has
    image parts is a list of text parts and {"type": "image", "source": url} items, which the template and the
    encoder render as one image placeholder each. Other media, and images without `images`, are a 400."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    elif not isinstance(content, list):
        raise ValueError("content must be a string, list, or object")
    out, has_image = [], False
    for part in content:
        if isinstance(part, str):
            out.append(part)
            continue
        if not isinstance(part, dict):
            raise ValueError("content parts must be objects")
        kind = part.get("type")
        if kind in IMAGE_PARTS and images:
            out.append({"type": "image", "source": _image_source(part)})
            has_image = True
            continue
        if kind in MEDIA_PARTS:
            why = "image input is off (JADE_VISION=1 turns it on)" if kind in IMAGE_PARTS else "no audio or video input"
            raise ValueError(f"a {kind} content part cannot be used: {why}")
        if kind not in ("text", "input_text", None):
            raise ValueError(f"unsupported content part type {kind!r}: use text")
        text = part.get("text")
        if text is not None and not isinstance(text, str):
            raise ValueError("content text must be a string")
        out.append(text or "")
    if not has_image:
        return "".join(out)
    parts = []
    for x in out:   # adjacent text joined, as the string form would have it
        if isinstance(x, str):
            if parts and parts[-1].get("type") == "text":
                parts[-1]["text"] += x
            elif x:
                parts.append({"type": "text", "text": x})
        else:
            parts.append(x)
    return parts


def image_sources(messages: list[dict]) -> list[str]:
    """The image URLs of rendered messages, in prompt order."""
    return [p["source"] for m in messages if isinstance(m.get("content"), list)
            for p in m["content"] if isinstance(p, dict) and p.get("type") == "image"]


# a client's thinking level -> the template's reasoning_effort (xhigh, high, low) or None for thinking off. The
# template knows three levels, so medium is high (its default) and minimal is off.
EFFORT = {"none": None, "off": None, "disabled": None, "false": None, "no_think": None, "minimal": None,
          "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh"}


def effort_kwargs(value) -> dict:
    """A client's reasoning effort as template kwargs; unknown values are a 400."""
    if value is None or value == "":
        return {}
    if value is False:
        return {"enable_thinking": False}
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use none, low, medium, high or xhigh")
    level = EFFORT[key]
    return {"enable_thinking": False} if level is None else {"reasoning_effort": level}


def preserve_kwargs(value) -> dict:
    """chat_template_kwargs.preserve_thinking (or llama.cpp's preserve_reasoning): keep earlier turns' thinking in
    the prompt (the template's default)."""
    if value is None:
        return {}
    if not isinstance(value, bool):
        raise ValueError(f"preserve_thinking: expected true or false, not {value!r}")
    return {"preserve_thinking": value}


# Literal think and vision tags in message text must stay plain text, but the tokenizer would turn them into
# special tokens. Before rendering they are swapped for these private-use marks and encoded as ordinary text.
THINK_TAGS = {"<think>": "\U000F0E01", "</think>": "\U000F0E02"}
# vision markers are special only where the template writes them for an image item
VISION_TAGS = {"<|vision_start|>": "\U000F0E03", "<|image_pad|>": "\U000F0E04", "<|vision_end|>": "\U000F0E05",
               "<|video_pad|>": "\U000F0E06"}
# The tool-call tags are special tokens the tokenizer matches in any text; a quoted one would hand the model the real
# marker. An assistant message keeps its own, since a client replaying raw call text sends the tokens the model wrote.
TOOL_LITERAL_TAGS = {"</tool_call>": "\U000F0E07", "<tool_call>": "\U000F0E08", "<tool_response>": "\U000F0E09",
                     "</tool_response>": "\U000F0E0A"}
LITERAL_TAGS = {**THINK_TAGS, **VISION_TAGS, **TOOL_LITERAL_TAGS}
CONTROL_MARK0 = 0xF0E10      # control-token marks start here


def literal_tags(controls) -> dict[str, str]:
    """LITERAL_TAGS plus a mark for each control token's text in `controls`, longest first like the tokenizer."""
    tags = {**LITERAL_TAGS, **{c: chr(CONTROL_MARK0 + k) for k, c in enumerate(c for c in controls
                                                                                if c not in LITERAL_TAGS)}}
    return dict(sorted(tags.items(), key=lambda t: -len(t[0])))


def _common_prefix(words: list[str]) -> str:
    prefix = words[0]
    for w in words[1:]:
        while prefix and not w.startswith(prefix):
            prefix = prefix[:-1]
        if not prefix:
            break
    return prefix


def _trie_regex(words: list[str]) -> re.Pattern[str]:
    """Compile a prefix-factored regex matching any non-empty literal in `words`."""
    trie: dict = {}
    for w in words:
        cur = trie
        for ch in w:
            cur = cur.setdefault(ch, {})
        cur[""] = None

    def emit(node: dict) -> str:
        if "" in node and len(node) == 1:
            return ""
        alts = []
        for ch, sub in node.items():
            if ch == "":
                continue
            s = ch
            while len(sub) == 1 and "" not in sub:
                c2, sub = next(iter(sub.items()))
                s += c2
            alts.append(re.escape(s) + emit(sub))
        if "" in node:
            return "(?:" + "|".join(alts) + ")?"
        return alts[0] if len(alts) == 1 else "(?:" + "|".join(alts) + ")"

    return re.compile(emit(trie))


def _can_single_pass(items: tuple[tuple[str, str], ...]) -> bool:
    """True when single-pass regex substitution is guaranteed identical to sequential str.replace for `items`."""
    tags = [t for t, _ in items]
    marks = [m for _, m in items]
    if any(not t for t in tags) or any(not m for m in marks):
        return False
    tag_chars = set("".join(tags))
    if any(ch in tag_chars for m in marks for ch in m):
        return False
    # Check whether any tag is a proper substring of another tag.
    tag_set = set(tags)
    lens = sorted({len(t) for t in tags})
    for t in tags:
        lt = len(t)
        for l in lens:
            if l >= lt:
                break
            for p in range(lt - l + 1):
                if t[p:p + l] in tag_set:
                    return False
    # Check whether a non-empty proper suffix of one tag equals a proper prefix of a different tag.
    prefixes: dict[str, int] = {}
    for idx, t in enumerate(tags):
        for k in range(1, len(t)):
            p = t[:k]
            prefixes[p] = idx if p not in prefixes else -1
    for idx, t in enumerate(tags):
        lt = len(t)
        for k in range(1, lt):
            owner = prefixes.get(t[k:])
            if owner is not None and owner != idx:
                return False
    return True


def _chars_regex(chars: list[str]) -> re.Pattern[str]:
    """Build a compact character-class regex with contiguous codepoint ranges for single-char marks."""
    ords = sorted(ord(c) for c in chars)
    parts: list[str] = []
    i = 0
    n = len(ords)
    while i < n:
        lo = hi = ords[i]
        while i + 1 < n and ords[i + 1] == hi + 1:
            i += 1
            hi = ords[i]
        if hi >= lo + 2:
            parts.append(f"{re.escape(chr(lo))}-{re.escape(chr(hi))}")
        elif hi == lo + 1:
            parts.append(re.escape(chr(lo)) + re.escape(chr(hi)))
        else:
            parts.append(re.escape(chr(lo)))
        i += 1
    return re.compile("[" + "".join(parts) + "]")


@functools.lru_cache(maxsize=64)
def _tag_matcher(items: tuple[tuple[str, str], ...]):
    if not items:
        return None, "", True
    tags = [t for t, _ in items]
    if any(not t for t in tags):
        return re.compile("|".join(re.escape(t) for t in tags)), "", False
    return _trie_regex(tags), _common_prefix(tags), _can_single_pass(items)


@functools.lru_cache(maxsize=64)
def _unmark_matcher(items: tuple[tuple[str, str], ...]):
    marks = {v: k for k, v in items}
    if not marks:
        return marks, None, False
    keys = list(marks)
    if all(len(m) == 1 for m in keys):
        return marks, _chars_regex(keys), all(ord(m) > 127 for m in keys)
    return marks, re.compile("|".join(map(re.escape, keys))), all(not m.isascii() for m in keys)


_LITERAL_MATCHER = _tag_matcher(tuple(LITERAL_TAGS.items()))
_LITERAL_UNMARK = _unmark_matcher(tuple(LITERAL_TAGS.items()))


def _matcher_for(tags: dict[str, str]):
    return _LITERAL_MATCHER if tags is LITERAL_TAGS else _tag_matcher(tuple(tags.items()))


def _mark_with(text: str, tags: dict[str, str], pat, prefix: str, single_pass: bool) -> str:
    if pat is None or (prefix and prefix not in text):
        return text
    if single_pass:
        return pat.sub(lambda m: tags[m.group(0)], text)
    if pat.search(text) is None:
        return text
    for tag, mark in tags.items():
        if tag in text:
            text = text.replace(tag, mark)
    return text


def _mark_deep_with(v, tags: dict[str, str], pat, prefix: str, single_pass: bool):
    if isinstance(v, str):
        return _mark_with(v, tags, pat, prefix, single_pass)
    if isinstance(v, dict):
        return {k: x if _is_source(v, k) else _mark_deep_with(x, tags, pat, prefix, single_pass) for k, x in v.items()}
    if isinstance(v, list):
        return [_mark_deep_with(x, tags, pat, prefix, single_pass) for x in v]
    return v


def _is_source(item: dict, key: str) -> bool:
    """An image or video item's source (a path, URL or base64 data URL) never reaches the prompt as text, so it is
    neither scanned nor marked."""
    return key == "source" and item.get("type") in ("image", "video")


def _has_tag_with(v, pat, prefix: str) -> bool:
    if isinstance(v, str):
        return (not prefix or prefix in v) and pat.search(v) is not None
    if isinstance(v, dict):
        return any(_has_tag_with(x, pat, prefix) for k, x in v.items() if not _is_source(v, k))
    if isinstance(v, list):
        return any(_has_tag_with(x, pat, prefix) for x in v)
    return False


_TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE = "<tool_response>", "</tool_response>"


def _keep_tool_result_wrap(content, tags: dict[str, str], matcher=None):
    """A user message whose whole text is <tool_response>...</tool_response> (a client that formats a tool result the way
    the template does) keeps that outer pair as the markers, since the template tells such a turn from a question by
    exactly that pair; only the text inside is marked. None: not such a message."""
    o, c = _TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE
    pat, prefix, single_pass = matcher if matcher is not None else _matcher_for(tags)

    def wrapped(text: str) -> bool:
        body = text.strip()
        return len(body) >= len(o) + len(c) and body.startswith(o) and body.endswith(c)

    def wrap(text: str, first: bool, last: bool) -> str:
        i = text.index(o) + len(o) if first else 0
        j = text.rindex(c) if last else len(text)
        head = _mark_with(text[:i - len(o)], tags, pat, prefix, single_pass) + o if first else ""
        tail = c + _mark_with(text[j + len(c):], tags, pat, prefix, single_pass) if last else ""
        return head + _mark_with(text[i:j], tags, pat, prefix, single_pass) + tail

    if isinstance(content, str):
        return wrap(content, True, True) if wrapped(content) else None
    if not (isinstance(content, list) and content and all(
            isinstance(x, dict) and (isinstance(x.get("text"), str) or x.get("type") == "image") for x in content)):
        return None
    texts = [x.get("text", "") for x in content]
    if not wrapped("".join(texts)) or not (texts[0].lstrip().startswith(o) and texts[-1].rstrip().endswith(c)):
        return None          # the pair is split inside a part: mark it all
    if len(content) == 1:
        return [{**content[0], "text": wrap(texts[0], True, True)}]
    return ([{**content[0], "text": wrap(texts[0], True, False)}] +
            [_mark_deep_with(x, tags, pat, prefix, single_pass) for x in content[1:-1]] +
            [{**content[-1], "text": wrap(texts[-1], False, True)}])


def mark_think_literals(messages: list[dict], tools: list[dict] | None, tags: dict[str, str] = LITERAL_TAGS):
    """(messages, tools, changed) with literal tags in their text swapped for `tags`' marks; unchanged objects come
    back when there are none. An assistant message opening with a whole <think>...</think> block keeps it, and its
    answer keeps the tool tags of a call a client replays; its thinking keeps every tag as text."""
    tags_m = _matcher_for(tags)
    pat, prefix, single_pass = tags_m
    if pat is None or (not _has_tag_with(messages, pat, prefix) and not _has_tag_with(tools, pat, prefix)):
        return messages, tools, False
    out = []
    own = {t: v for t, v in tags.items() if t not in TOOL_LITERAL_TAGS}     # what an assistant message keeps as written
    own_m = None
    for m in messages:
        m = dict(m)
        content = m.get("content")
        assistant = m.get("role") == "assistant"
        if assistant:
            if own_m is None:
                own_m = _matcher_for(own)
            mine, m_pat, m_pref, m_sp = own, *own_m
        else:
            mine, m_pat, m_pref, m_sp = tags, pat, prefix, single_pass
        for k, v in m.items():
            if k == "role":
                continue
            if assistant and k == "reasoning_content":      # its thinking is private text, never markup
                m[k] = _mark_deep_with(v, tags, pat, prefix, single_pass)
            else:
                m[k] = _mark_deep_with(v, mine, m_pat, m_pref, m_sp)
        if m.get("role") == "user":
            kept = _keep_tool_result_wrap(content, tags, tags_m)
            if kept is not None:
                m["content"] = kept
        if assistant and isinstance(content, str) and content.lstrip().startswith("<think>") \
                and "</think>" in content:
            i, j = content.index("<think>") + len("<think>"), content.index("</think>")
            m["content"] = (content[:i] + _mark_with(content[i:j], own, m_pat, m_pref, m_sp) + "</think>" +
                            _mark_with(content[j + len("</think>"):], own, m_pat, m_pref, m_sp))
        out.append(m)
    return out, _mark_deep_with(tools, tags, pat, prefix, single_pass), True


def unmark_think_literals(prompt: str, tags: dict[str, str] = LITERAL_TAGS) -> tuple[str, list[tuple[int, int]]]:
    """The prompt with marks restored to tag text, and those tags' (start, end) spans to encode as plain text."""
    marks, mark_re, all_non_ascii = _LITERAL_UNMARK if tags is LITERAL_TAGS else _unmark_matcher(tuple(tags.items()))
    if mark_re is None or (all_non_ascii and prompt.isascii()):
        return prompt, []
    out, spans, pos, n = [], [], 0, 0
    for m in mark_re.finditer(prompt):
        out.append(prompt[pos:m.start()])
        n += m.start() - pos
        tag = marks[m.group(0)]
        out.append(tag)
        spans.append((n, n + len(tag)))
        n += len(tag)
        pos = m.end()
    if not spans:
        return prompt, []
    out.append(prompt[pos:])
    return "".join(out), spans


def _late_system_to_user(messages: list[dict]) -> list[dict]:
    """Turn system messages after the first into user messages in place; the template allows system only first,
    and merging would change the prompt start and lose the cache."""
    return [dict(m, role="user") if m.get("role") == "system" and i > 0 else m for i, m in enumerate(messages)]


def _object_list(value, name: str) -> list[dict]:
    """A list of objects from `value` (a double-encoded JSON string is decoded); None is empty, anything else a
    ValueError naming `name`."""
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError(f"{name} must be a list of objects (a string was sent that is not JSON)") from None
    if not isinstance(value, list) or not all(isinstance(m, dict) for m in value):
        raise ValueError(f"{name} must be a list of objects")
    return value


_TOOL_ORDERS: "OrderedDict[tuple, None]" = OrderedDict()   # orders of tool names seen, least recently used first
_TOOL_ORDERS_LOCK = threading.Lock()
_TOOL_ORDERS_MAX = 64


def stable_tool_order(tools: list[dict], name_of) -> list[dict]:
    """Put `tools` in the order their names were first seen, so a client that lists the same tools in another order
    keeps the prompt prefix (the template renders tools before the system prompt, so one swap re-reads the whole
    conversation). The closest remembered order that shares at least half the names decides: its tools keep its
    order and tools it lacks follow in the order sent, which moves the prefix back the least. A tool set with no such
    relative, a single tool, or duplicate names is left as sent. Based on Strata 1a62f6d."""
    if len(tools) < 2:
        return tools
    names = [name_of(t) for t in tools]
    have = set(names)
    if len(have) != len(names):
        return tools
    with _TOOL_ORDERS_LOCK:
        best, shared = None, 0
        for order in reversed(_TOOL_ORDERS):         # most recent first, so ties go to the newest
            n = len(have.intersection(order))
            if n > shared:
                best, shared = order, n
        if best is None or shared * 2 < len(names):
            result = tuple(names)
        else:
            known = set(best)
            result = tuple([n for n in best if n in have] + [n for n in names if n not in known])
        _TOOL_ORDERS.pop(result, None)
        _TOOL_ORDERS[result] = None
        while len(_TOOL_ORDERS) > _TOOL_ORDERS_MAX:
            _TOOL_ORDERS.popitem(last=False)
    if list(result) == names:
        return tools
    pos = {n: k for k, n in enumerate(result)}
    return sorted(tools, key=lambda t: pos[name_of(t)])


def _tool_list(value, wrapper: str | None) -> list[dict]:
    """A request's tools as named objects, in the OpenAI shape (`wrapper` "function") or Anthropic's (None);
    anything else is a ValueError, no value is no tools. A tool's schema ("parameters" / "input_schema") is an object
    when it is there: a string or a list would otherwise fail on the model's first call of that tool."""
    if not value:
        return []
    shape = ('{"type": "function", "function": {"name": ..., "parameters": {...}}}' if wrapper else
             '{"name": ..., "input_schema": {...}}')
    try:
        tools = _object_list(value, "tools")
    except ValueError:
        raise ValueError(f"tools must be a list of tool objects, each {shape}") from None
    key = "parameters" if wrapper else "input_schema"
    for i, t in enumerate(tools):
        fn = t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise ValueError(f"tools[{i}] has no name: each tool must be {shape}")
        schema = fn.get(key)
        if schema is not None and not isinstance(schema, dict):
            raise ValueError(f'tools[{i}] ({fn["name"]}): "{key}" must be an object (the JSON schema of its '
                             f"parameters), not {type(schema).__name__}")
    return stable_tool_order(tools, lambda t: (t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t)["name"])


def _order_chat_tool_results(messages: list[dict]) -> None:
    """Restore a complete, unambiguous run of tool results to its assistant's call order."""
    i = 0
    while i < len(messages):
        if messages[i]["role"] != "tool":
            i += 1
            continue
        j = i + 1
        while j < len(messages) and messages[j]["role"] == "tool":
            j += 1
        prev = messages[i - 1] if i else {}
        calls = [c.get("_call_id") for c in prev.get("tool_calls") or []] if prev.get("role") == "assistant" else []
        results = [m.get("_call_id") for m in messages[i:j]]
        if len(calls) == len(results) and all(isinstance(cid, str) and cid for cid in calls + results):
            if len(set(calls)) == len(calls) and len(set(results)) == len(results) and set(calls) == set(results):
                rank = {cid: n for n, cid in enumerate(calls)}
                messages[i:j] = sorted(messages[i:j], key=lambda m: rank[m["_call_id"]])
        i = j
    for message in messages:
        message.pop("_call_id", None)
        for call in message.get("tool_calls") or []:
            call.pop("_call_id", None)


def _checked_tool_call(call: dict, label: str = "each tool call") -> dict:
    """Validate a tool call's function name and normalize non-dict arguments for Jinja templates."""
    fn = call["function"]
    name = fn.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError(f"{label} must have a string name")
    args = fn.get("arguments")
    if args is None:
        args = {}
    elif not isinstance(args, dict):
        args = {"arguments": args}
    return {**call, "function": {"name": name, "arguments": args}}


def openai_to_messages(req: dict, images: bool = False) -> tuple[list[dict], list[dict] | None, dict]:
    """OpenAI Chat Completions -> (template messages, template tools, template kwargs). `images`: image parts are
    read (see _text_of)."""
    messages = []
    for m in _object_list(req.get("messages"), "messages"):
        role = m.get("role")
        if not isinstance(role, str) or not role:
            raise ValueError("each message must have a string role")
        if role == "developer":
            role = "system"
        out = {"role": role, "content": _text_of(m.get("content"), images)}
        if role == "tool":
            out["_call_id"] = m.get("tool_call_id")
        rc = m.get("reasoning_content")
        if rc is None and isinstance(m.get("reasoning"), str):     # OpenRouter's name for it
            rc = m["reasoning"]
        if rc is not None:
            if not isinstance(rc, str):
                raise ValueError("reasoning_content must be a string")
            if rc:
                out["reasoning_content"] = rc
        if m.get("tool_calls"):
            calls = []
            for c in _object_list(m["tool_calls"], "tool_calls"):
                fn = c.get("function", c)
                if not isinstance(fn, dict):
                    raise ValueError("tool_calls must be a list of objects (each with a \"function\" object)")
                args = fn.get("arguments")
                if isinstance(args, str):               # the template needs a mapping
                    # a call the model left unparsable (cut off, unescaped) is history like any other: it goes to
                    # the template as written, beside the client's error result, so the model sees what it sent
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        pass
                calls.append(_checked_tool_call(
                    {"function": {"name": fn.get("name"), "arguments": args}, "_call_id": c.get("id")},
                    "each tool call"))
            out["tool_calls"] = calls
        messages.append(out)
    _order_chat_tool_results(messages)
    tools = [t.get("function", t) if t.get("type") == "function" else t
             for t in _tool_list(req.get("tools"), "function")] or None
    # Thinking, strongest first: off from any field (enable_thinking false, an effort of none, a "reasoning":
    # {"enabled": false}), then chat_template_kwargs.reasoning_effort, "reasoning_effort" or Responses-style
    # "reasoning": {"effort": ...}
    reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
    template_kw = req.get("chat_template_kwargs")
    if template_kw is None:
        template_kw = {}
    elif not isinstance(template_kw, dict):
        raise ValueError("chat_template_kwargs must be an object")
    kwargs = effort_kwargs(req.get("reasoning_effort") or reasoning.get("effort"))
    if reasoning.get("enabled") is False:                 # the generic off switch; true is the route's default
        kwargs["enable_thinking"] = False
    if req.get("enable_thinking") is False:               # the top-level switch (vLLM, DashScope); true is the default
        kwargs["enable_thinking"] = False
    if "reasoning_effort" in template_kw:
        kwargs.update(effort_kwargs(template_kw["reasoning_effort"]))
    # chat_template_kwargs.thinking is Qwen4's own name for enable_thinking and wins over it
    if "enable_thinking" in template_kw and "thinking" not in template_kw and not template_kw["enable_thinking"]:
        kwargs["enable_thinking"] = False
    elif "thinking" in template_kw and not template_kw["thinking"]:
        kwargs["enable_thinking"] = False
    if kwargs.get("enable_thinking") is False:
        kwargs = {"enable_thinking": False}
    kwargs.update(preserve_kwargs(template_kw.get("preserve_thinking", template_kw.get("preserve_reasoning"))))
    return _late_system_to_user(messages), tools, kwargs


# ------------------------------------------------------------------------------------------------ output parser
@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:24])


@dataclass
class Event:
    kind: str                     # "reasoning" | "content" | "tool_call"
    text: str = ""
    call: ToolCall | None = None


THINK_END = "</think>"
# How far back the quote of an escaped mention ("`\n</think>\n\n`") can sit from the tag.
THINK_QUOTE_WINDOW = 4
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"


PARAM_END = "</parameter>"
FUNC_END = "</function>"
PARAM_START = "<parameter="
FUNC_START = "<function="
_QUOTED_OPEN = re.compile(r"<function=[^<>\s]+>\s*(?:<parameter=|</function>)")
_DQUOTE = re.compile(r'(?<!\\)(?:\\\\)*"')        # a double quote behind an even run of backslashes
_QUOTE_OPENERS = (" ", "\t", "(", "[", "{", ":")      # a quote right after one of these opens a quotation


def _tail(text: str, tag: str) -> str:
    """The end of `text` that may still be the start of `tag`: its last len(tag) - 1 characters."""
    return text[len(text) - len(tag) + 1:] if len(tag) > 1 else ""


def _full_close_end(text: str, at: int, close: str = CALL_END) -> int:
    """For the `</parameter>` at `at`: the index just past the `</function>` and `</tool_call>` (`close`) that follow
    it (whitespace between), or -1 when the three are not all there."""
    s = text[at + len(PARAM_END):].lstrip()
    if not s.startswith(FUNC_END):
        return -1
    s = s[len(FUNC_END):].lstrip()
    return len(text) - len(s) + len(close) if s.startswith(close) else -1


def _closes_again(rest: str, final: bool, close: str = CALL_END, opener: str = CALL_START) -> bool | None:
    """The output after a whole `</parameter></function></tool_call>`: True when it reaches another whole close
    before any `<tool_call>` opens. The first close was then text inside the value: a string that holds the three
    tags on their own lines, whose real end comes later. False for a real end (output that ends, prose that never
    closes, a next call that opens first); None while the output so far cannot tell."""
    if not rest.strip():
        return False if final else None
    opens = rest.find(opener)
    at = rest.find(PARAM_END)
    while at >= 0 and (opens < 0 or at < opens):
        if _full_close_end(rest, at, close) >= 0:
            return True
        at = rest.find(PARAM_END, at + 1)
    return False if final or opens >= 0 else None


def _param_end_info(text: str, final: bool = False, name: str | None = None, close: str = CALL_END,
                    opener: str = CALL_START) -> tuple[int, bool]:
    """Like param_end, also returning whether a -2 result can only resolve on a future tag (<tool_call>,
    </tool_call>, or </parameter>; `opener` and `close` as the text spells the call's tags) or final=True."""
    at = text.find(PARAM_END)
    fallback = -1
    while at >= 0:
        after = text[at + len(PARAM_END):].lstrip()
        candidate = -1
        wait_tags = False
        if after.startswith(PARAM_START):
            gt = after.find(">")
            if gt < 0:
                candidate = at if final else -2
            elif name is None or after[len(PARAM_START):gt].strip() != name:
                candidate = at
        elif after.startswith(FUNC_END):
            end = _full_close_end(text, at, close)
            if end >= 0:
                again = _closes_again(text[end:], final, close, opener)
                if again is None:
                    candidate = -2
                    wait_tags = True
                else:
                    candidate = -1 if again else at
            else:
                tail = after[len(FUNC_END):].lstrip()
                # the </tool_call> may still be arriving: what follows it decides
                candidate = -2 if not final and (not tail or close.startswith(tail)) else at
        elif not after or PARAM_START.startswith(after) or FUNC_END.startswith(after):
            candidate = at if final else -2
        if candidate != -1:
            if len(_QUOTED_OPEN.findall(text, 0, at)) <= text.count(FUNC_END, 0, at):
                return candidate, wait_tags
            if fallback < 0:
                fallback = at
        at = text.find(PARAM_END, at + 1)
    # An unclosed quoted function must not hide the enclosing call at end of output.
    if final:
        return fallback, False
    return (-2, True) if fallback >= 0 else (-1, False)


def param_end(text: str, final: bool = False, name: str | None = None) -> int:
    """Find a structural parameter close, keeping quoted calls, a reopened parameter and a quoted whole call close
    inside its value. -1: none yet; -2: candidate awaiting more output. `final` falls back to the plain structural
    close."""
    return _param_end_info(text, final=final, name=name)[0]


def call_end(text: str, final: bool = False) -> int:
    """Where a call body ends: the `</tool_call>` after its own `</function>` (found via param_end); -1: incomplete.
    A body not in the call format ends at the first `</tool_call>`."""
    s = text.lstrip()
    pos = len(text) - len(s)
    if not s.startswith("<function="):
        return text.find(CALL_END) if not "<function=".startswith(s) else -1
    gt = text.find(">", pos)
    if gt < 0:
        return -1
    pos = gt + 1
    while True:
        rest = text[pos:]
        s = rest.lstrip()
        pos += len(rest) - len(s)
        if s.startswith("<parameter="):
            gt = text.find(">", pos)
            if gt < 0:
                return -1
            end = param_end(text[gt + 1:], final=final, name=text[pos:gt].split("=", 1)[1].strip())
            if end < 0:
                return -1
            pos = gt + 1 + end + len(PARAM_END)
        elif s.startswith(FUNC_END):
            rest = text[pos + len(FUNC_END):]
            s = rest.lstrip()
            if s.startswith(CALL_END):
                return pos + len(FUNC_END) + len(rest) - len(s)
            return -1 if CALL_END.startswith(s) else text.find(CALL_END, pos)
        elif not s or "<parameter=".startswith(s) or FUNC_END.startswith(s):
            return -1
        else:
            return text.find(CALL_END, pos)


def tool_choice_of(tool_choice) -> tuple[str, str | None]:
    """A client's `tool_choice` in any API's shape -> ("auto" | "none" | "required" | "named", name).
    OpenAI: "auto" / "none" / "required", {"type": "function", "function": {"name": N}} or the flat
    {"type": "function", "name": N} (Responses, with an optional "namespace"); Anthropic: {"type": "auto" | "any" |
    "none"} and {"type": "tool", "name": N}.  A value it does not know is a ValueError."""
    if tool_choice is None:
        return "auto", None
    if isinstance(tool_choice, str):
        if tool_choice in ("auto", "none", "required"):
            return tool_choice, None
    elif isinstance(tool_choice, dict):
        kind = tool_choice.get("type")
        if kind in ("auto", "none"):
            return kind, None
        if kind in ("any", "required"):
            return "required", None
        if kind in ("function", "tool", "custom"):
            fn = tool_choice.get("function")
            name = (fn.get("name") if isinstance(fn, dict) else None) or tool_choice.get("name")
            if isinstance(name, str) and name:
                space = tool_choice.get("namespace")
                return "named", f"{space}.{name}" if isinstance(space, str) and space else name
            raise ValueError("tool_choice: a named choice needs the tool's name")
    raise ValueError(f"tool_choice: unsupported value {json.dumps(tool_choice)[:120]}; use auto, none, required "
                     "(Anthropic: any) or a named tool")


def forced_call(tool_choice, tools: list[dict] | None, opening=None) -> tuple[list[dict] | None, str | None]:
    """`tool_choice` -> (the tools to offer, the text that opens the call the reply must make or None).
    "none" offers no tools.  There is no grammar: the server writes the opening itself, so the model can only go on
    with a call.  "required" / Anthropic "any": any tool (the only one is named); a named tool: that one.  A forced
    choice with no tools, or naming a tool the request lacks, is a ValueError."""
    kind, name = tool_choice_of(tool_choice)
    if kind == "none":
        return None, None
    if kind in ("auto", "none"):
        return tools, None
    names = [t.get("name") for t in tools or []]
    if kind == "required":
        if not names:
            raise ValueError("tool_choice: required needs at least one tool in the request")
        if len(names) == 1:
            name = names[0]
    elif name not in names:
        raise ValueError(f"tool_choice: the request has no tool named {name!r}")
    if opening is not None:
        return tools, opening(name)
    return tools, CALL_START + (f"\n<function={name}>\n" if name else "\n<function=")


def _text_kinds(schema) -> tuple[bool, bool]:
    """(text, null) for a parameter schema: whether the grammar lets the model write it as raw text (an all-string
    enum, type "string", a type list naming "string", or an anyOf/oneOf/one-branch allOf of plain strings and null),
    and whether null is one of its types."""
    if not isinstance(schema, dict):
        return False, False
    enum = schema.get("enum")
    if isinstance(enum, list) and enum:
        return all(isinstance(v, str) for v in enum), False
    t = schema.get("type")
    if isinstance(t, str):
        return t == "string", t == "null"
    if isinstance(t, list):
        return "string" in t, "null" in t
    if t is not None or any(k in schema for k in ("enum", "const", "properties", "items")):
        return False, False
    union = [schema[k] for k in ("anyOf", "oneOf", "allOf") if isinstance(schema.get(k), list)]
    if len(union) != 1 or not union[0] or ("allOf" in schema and len(union[0]) != 1):
        return False, False
    text = null = False
    for b in union[0]:
        bt = b.get("type") if isinstance(b, dict) else None
        types = bt if isinstance(bt, list) else [bt]
        if (not types or any(x not in ("string", "null") for x in types)
                or any(k in b for k in ("enum", "const", "anyOf", "oneOf", "allOf", "properties", "items", "$ref"))):
            return False, False
        text = text or "string" in types
        null = null or "null" in types
    return text, null


def _decode_param(value: str, schema) -> object:
    """A parameter's raw text as its declared value: kept as text when the schema allows a string (`null` is None only
    where null is a type), else JSON-decoded when it parses (text when it does not)."""
    text, null = _text_kinds(schema)
    if text:
        return None if null and value.strip() == "null" else value
    try:
        return json.loads(value)
    except ValueError:
        return value


def _deref(root: dict, schema):
    """Follows local $ref links ("#/a/b") to the schema they name; None if one does not resolve."""
    for _ in range(32):
        ref = schema.get("$ref") if isinstance(schema, dict) else None
        if not isinstance(ref, str):
            return schema
        if not ref.startswith("#/"):
            return None
        cur = root
        for part in ref[2:].split("/"):
            if isinstance(cur, dict):
                cur = cur.get(part)
            elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
                cur = cur[int(part)]
            else:
                return None
        schema = cur
    return schema


def _union_variants(root: dict, schema, out: list, depth: int = 0) -> None:
    """The object variants of a oneOf/anyOf union, nested unions flattened."""
    schema = _deref(root, schema)
    if not isinstance(schema, dict) or depth > 8:
        return
    unions = [schema[k] for k in ("oneOf", "anyOf") if isinstance(schema.get(k), list)]
    for alts in unions:
        for alt in alts:
            _union_variants(root, alt, out, depth + 1)
    if not unions and isinstance(schema.get("properties"), dict):
        out.append(schema)


def _tool_properties(tool: dict | None) -> dict:
    """A tool's parameter schemas by name. Parameters sent as a union ({"properties": {}, "oneOf": [...]}) take the
    properties of every variant, string enums united, as the tool-call grammar does."""
    params = (tool or {}).get("parameters") or {}
    props = params.get("properties") if isinstance(params, dict) else None
    if props or not isinstance(params, dict):
        return props or {}
    variants = []
    for k in ("oneOf", "anyOf"):
        for alt in params.get(k) if isinstance(params.get(k), list) else []:
            _union_variants(params, alt, variants)
    merged = {}
    for v in variants:
        for name, prop in v["properties"].items():
            value = _deref(params, prop)
            value = value if value is not None else {}
            cur = merged.get(name)
            if cur is None:
                merged[name] = value
            elif cur == value:
                continue
            elif all(isinstance(s, dict) and isinstance(s.get("enum"), list)
                     and all(isinstance(e, str) for e in s["enum"]) for s in (cur, value)):
                merged[name] = dict(cur, enum=cur["enum"] + [e for e in value["enum"] if e not in cur["enum"]])
            elif isinstance(cur, dict) and list(cur) == ["anyOf"]:
                merged[name] = {"anyOf": cur["anyOf"] + ([value] if value not in cur["anyOf"] else [])}
            else:
                merged[name] = {"anyOf": [cur, value]}
    return merged


def parse_tool_call(body: str, schema: dict | None = None) -> ToolCall:
    """`<function=NAME>...</function>` -> ToolCall. Values are JSON-decoded when the schema says non-string
    (without a schema: when they parse as JSON objects, arrays, numbers or booleans)."""
    body = body.strip()
    if not body.startswith("<function=") or ">" not in body:
        raise ValueError("malformed tool call: " + body[:80])
    name = body[len("<function="):body.index(">")]
    rest = body[body.index(">") + 1:]
    props = _tool_properties(schema)
    args = {}
    while "<parameter=" in rest:
        rest = rest[rest.index("<parameter=") + len("<parameter="):]
        pname = rest[:rest.index(">")]
        rest = rest[rest.index(">") + 1:]
        prop = props.get(pname)
        keep_reopen = prop is None or _text_kinds(prop)[0]
        # the body stops before its </tool_call>: put it back, so a quoted whole close inside a value is told from
        # the real one the same way as in the output; non-string schema types cannot contain a reopened tag, so a
        # repeated <parameter=X> ends the first one instead of merging them into a string (#523)
        end = param_end(rest + "\n" + CALL_END, final=True, name=pname.strip() if keep_reopen else None)
        end = end if end < len(rest) else -1
        value = rest[:end] if end >= 0 else rest
        rest = rest[end + len(PARAM_END):] if end >= 0 else ""
        if value.startswith("\n"):
            value = value[1:]
        if value.endswith("\n"):
            value = value[:-1]
        args[pname] = _decode_param(value, props.get(pname))
    return ToolCall(name=name, arguments=args)


@functools.lru_cache(maxsize=64)
def _hold_prefixes(tags: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """Proper non-empty prefixes of `tags`, grouped by their last character and ordered longest first."""
    buckets: dict[str, set[str]] = {}
    for tag in tags:
        for n in range(1, len(tag)):
            p = tag[:n]
            buckets.setdefault(p[-1], set()).add(p)
    return {ch: tuple(sorted(ps, key=len, reverse=True)) for ch, ps in buckets.items()}


def hold_back(text: str, tags: tuple[str, ...]) -> int:
    """Length of the longest suffix of `text` that is a proper prefix of one of `tags`: what a streaming parser holds
    back until it knows whether a tag follows."""
    if not text or not tags:
        return 0
    if not isinstance(tags, tuple):
        tags = tuple(tags)
    prefixes = _hold_prefixes(tags).get(text[-1])
    if prefixes is None:
        return 0
    for p in prefixes:
        if text.endswith(p):
            return len(p)
    return 0
class CodeTracker:
    """What the answer text that has gone out leaves open: a code fence, the current line, the backtick runs of the
    current paragraph, whether the current line is inside an indented code block, and the double quotes of the finished
    lines. A tag opening inside code is a quoted example, text."""

    fence, line, par_runs, par_open = "", "", 0, False
    _prev_blank, _indented = False, False
    fence_inherited = False       # the fence is the thinking's, still open where the answer began
    block_cont = False            # the answer wrote a line of that block (an indented one) since the thinking ended
    dquotes = 0                   # unescaped double quotes on the lines the text has finished

    def _reset_track(self, keep_fence: bool = False) -> None:
        """Forget the current line and the open spans; `keep_fence`: the fence the text is inside still holds, so the
        answer's fence lines pair up as the model wrote them. Such a fence is the thinking's and never hides a call."""
        self.fence = self.fence if keep_fence else ""
        self.fence_inherited = bool(self.fence)
        self.line, self.par_runs, self.par_open = "", 0, False
        self._prev_blank, self._indented = False, False
        self.block_cont = False
        self.dquotes = 0

    def _snap(self) -> tuple:
        return (self.fence, self.line, self.par_runs, self.par_open, self._prev_blank, self._indented,
                self.fence_inherited, self.block_cont, self.dquotes)

    def _restore(self, snap: tuple) -> None:
        self.fence, self.line, self.par_runs, self.par_open, self._prev_blank, self._indented, \
            self.fence_inherited, self.block_cont, self.dquotes = snap

    def _track(self, text: str) -> str:
        """Follow the answer text that has gone out: the open code fence (``` or ~~~), the current line, the runs of
        backticks the current paragraph holds, whether the run that opened the last one ended its line, and the
        unescaped double quotes of the finished lines. Returns the text."""
        parts = text.split("\n")
        for k, part in enumerate(parts):
            if k < len(parts) - 1:
                line, self.line = self.line + part, ""
                self.dquotes += len(_DQUOTE.findall(line))
                s = line.lstrip()
                was_fenced = bool(self.fence)
                if self.fence:
                    # CommonMark: a fence closes only against a line of at least as many of the same character as
                    # opened it, with no trailing non-whitespace text (so ``` inside ```` or ```python cannot close it).
                    run = len(s) - len(s.lstrip(self.fence[0]))
                    closes = run >= len(self.fence) and not s[run:].strip()
                    if closes and (not self.fence_inherited or self.block_cont):
                        # the thinking's block, picked up by the answer and closed where it wrote it. A bare marker
                        # after a line of the answer's own prose opens a block of its own instead.
                        self.fence, self.fence_inherited = "", False
                    elif s[:3] in ("```", "~~~"):
                        # the answer opens a block of its own -- another character, or a marker behind which the
                        # thinking's abandoned fence was: this one is the model's, so a call inside is an example
                        opener = len(s) - len(s.lstrip(s[0]))
                        if (s[0] * 3) not in s[opener:]:
                            self.fence, self.fence_inherited = s[0] * opener, False
                elif s[:3] in ("```", "~~~"):
                    run = len(s) - len(s.lstrip(s[0]))
                    if (s[0] * 3) not in s[run:]:
                        self.fence, self.fence_inherited = s[0] * run, False
                elif not s:
                    self.par_runs, self.par_open = 0, False   # a paragraph ends here
                else:
                    # The runs of backticks pair up across the paragraph, and a span stays open only while the run that
                    # opened it ENDED its line ("wrapped `example"). A run with text after it is a stray character:
                    # counting every backtick of the paragraph read each later line as inline code and hid a real call.
                    runs = self._backtick_runs(line)
                    self.par_runs += runs
                    if runs:                                  # a line without backticks does not move the last run
                        self.par_open = line.endswith("`")
                if self.fence_inherited and s:
                    # a line of the block the answer picked up, or a line of the answer's own prose: only the first
                    # lets a bare marker behind it close the thinking's block
                    self.block_cont = line[:1].isspace()
                # An indented (four spaces or a tab) code block starts after a blank line and runs until a line that is
                # not indented; a call written in one is an example, not a call.
                if was_fenced or self.fence:
                    self._prev_blank = self._indented = False
                elif not s:
                    self._prev_blank = True
                elif line.startswith(("    ", "\t")):
                    self._indented = self._prev_blank or self._indented
                    self._prev_blank = False
                else:
                    self._prev_blank = self._indented = False
            else:
                self.line += part
        return text

    @staticmethod
    def _backtick_runs(line: str) -> int:
        """How many runs of backticks the line holds: "a `b` c" has two, "``x``" has two, "``x" has one."""
        runs, in_run = 0, False
        for ch in line:
            if ch == "`":
                if not in_run:
                    runs += 1
                    in_run = True
            else:
                in_run = False
        return runs

    def _in_indented_block(self) -> bool:
        """The current line is part of an indented code block: four spaces or a tab, after a blank line or another such line."""
        return (self._prev_blank or self._indented) and self.line.startswith(("    ", "\t"))

    def _in_code(self, fences: bool = True) -> bool:
        """The text so far leaves the next character inside a code fence, an indented code block, or inline code. A
        fence the thinking left open does not count: that one is for pairing the answer's fence lines, and a call after
        it is the model's own."""
        if (fences and self.fence and not self.fence_inherited) or self._in_indented_block():
            return True
        line_runs = self._backtick_runs(self.line)
        if self.par_runs % 2 == 1 and self.par_open:
            return line_runs % 2 == 0
        return line_runs % 2 == 1


class OutputParser(CodeTracker):
    """Incremental parser of model text: feed deltas, get events; a split tag is held until complete."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False):
        self.state = "reasoning" if thinking else "content"
        self.buf = ""
        self.lead = False
        # A call written inside the thinking ends it (Qwen's own parsers take one). Text the model goes on to write
        # before its `</think>` is still its thinking, and that tag is not the answer's; the reply is past the thinking
        # all the same (the state is "content"), so a turn that ends on its call is not closed and written again.
        self.think_open = False      # a call ended the thinking before its `</think>`
        self.rtail = ""              # the last reasoning characters sent (the mention check's context)
        self.schemas = {t.get("name"): t for t in tools or []}
        # stream_tools: also report a call while it is written ("tool_start", "tool_args" pieces) before "tool_call"
        self.stream_tools = stream_tools
        self._reset_track()          # code fence, current line, backtick runs, indented-block state, double quotes
        self._reset_scan()

    trim_newlines = True        # newlines after </think> and before a call are not the answer's text (those after a call never are)
    think_close, call_open, call_close = THINK_END, CALL_START, CALL_END   # the tags as the fed text spells them
    # by_id: the tags are the Detokenizer's marks of control tokens, so each one is the model's token and text that
    # spells a tag is text: no tag is a mention (quoted or in code), a call opens on its tag and ends on the next close
    by_id = False

    _call_parts: list[str] | None = None
    _call_has_end: bool = False
    _call_check: bool = False
    _call_tail: str = ""
    _call_open_tail: str = ""
    _scan_tail: str | None = None
    _param_has_end: bool = False
    _param_wait_tags: bool = False
    _param_tail: str = ""

    def _reset_scan(self):
        self.sp = 0                  # consumed part of self.buf (the call body)
        self.ss = "name"             # name -> between -> str|raw -> ... -> done
        self.scall = None            # the ToolCall being streamed
        self.sfirst = True
        self.sval_started = False
        self.sdeclared = {}
        self.spname = ""
        self.svstart = 0
        self._call_parts = []
        self._call_has_end = False
        self._call_check = False
        self._call_tail = ""
        self._call_open_tail = ""
        self._scan_tail = None
        self._param_has_end = False
        self._param_wait_tags = False
        self._param_tail = ""

    @property
    def buf(self) -> str:
        if self._call_parts:
            self._buf += "".join(self._call_parts)
            self._call_parts.clear()
        return self._buf

    @buf.setter
    def buf(self, value: str) -> None:
        self._buf = value
        if self._call_parts:
            self._call_parts.clear()
        if self.state == "call":
            self._call_has_end = self.call_close in value
            self._call_check = self._call_has_end
            self._call_tail = _tail(value, self.call_close)
            self._call_open_tail = _tail(value, self.call_open)
            self._scan_tail = None
            rem = value[self.sp:]
            self._param_has_end = PARAM_END in rem
            self._param_wait_tags = False
            self._param_tail = rem[-(len(PARAM_END) - 1):]

    def _scan(self, final: bool = False) -> list[Event]:
        """Advance the streaming view of the call body."""
        if not final and self._param_wait_tags:
            return []
        out = []

        def args(s):
            if s:
                out.append(Event("tool_args", s, call=self.scall))
        while True:
            if self.ss == "done":
                return out
            if self.ss == "name":
                rest = self._scan_tail if self._scan_tail is not None else self.buf[self.sp:]
                a = rest.find("<function=")
                b = rest.find(">", a + 10) if a >= 0 else -1
                if b < 0:
                    return out
                name = rest[a + 10:b]
                self.scall = ToolCall(name=name, arguments={})
                self.sdeclared = _tool_properties(self.schemas.get(name))
                out.append(Event("tool_start", call=self.scall))
                args("{")
                self.sp += b + 1
                self.ss = "between"
                if self._scan_tail is not None:
                    self._scan_tail = rest[b + 1:]
            elif self.ss == "between":
                rest = self._scan_tail if self._scan_tail is not None else self.buf[self.sp:]
                stripped = rest.lstrip()
                self.sp += len(rest) - len(stripped)
                if self._scan_tail is not None:
                    self._scan_tail = stripped
                if stripped.startswith("<parameter="):
                    b = stripped.find(">")
                    if b < 0:
                        return out
                    pname = stripped[11:b]
                    args(("" if self.sfirst else ",") + json.dumps(pname) + ":")
                    self.sfirst = False
                    self.sp += b + 1
                    self.spname = pname
                    after_hdr = stripped[b + 1:]
                    text, null = _text_kinds(self.sdeclared.get(pname))
                    if text and not null:
                        args('"')
                        self.ss, self.sval_started = "str", False
                        self._param_has_end = False
                        self._param_wait_tags = False
                        self._scan_tail = after_hdr
                    else:
                        self.ss = "raw"
                        self._scan_tail = None
                        self._param_has_end = PARAM_END in after_hdr
                        self._param_wait_tags = False
                        self._param_tail = after_hdr[-(len(PARAM_END) - 1):]
                elif stripped.startswith("</function>"):
                    args("}")
                    self.sp += len("</function>")
                    self.ss = "done"
                    self._scan_tail = None
                    self._param_has_end = False
                    self._param_wait_tags = False
                    self._param_tail = ""
                else:
                    return out          # a tag still arriving: wait
            elif self.ss == "str":
                if not final and self._scan_tail is not None and not self._param_has_end:
                    rest = self._scan_tail
                    if not self.sval_started:
                        if not rest:
                            return out
                        if rest[0] == "\n":          # the leading newline is not part of the value
                            self.sp += 1
                            rest = rest[1:]
                        self.sval_started = True
                        self.svstart = self.sp
                    if PARAM_END not in rest:
                        safe = len(rest) - self._hold(rest, (PARAM_END,))
                        if safe > 0 and rest[safe - 1] == "\n":   # maybe the newline before </parameter>
                            safe -= 1
                        if safe > 0:
                            args(json.dumps(rest[:safe])[1:-1])
                            self.sp += safe
                            rest = rest[safe:]
                        self._scan_tail = rest
                        return out
                buf = self.buf
                rest = buf[self.sp:]
                if not self.sval_started:
                    if not rest:
                        return out
                    if rest[0] == "\n":          # the leading newline is not part of the value
                        self.sp += 1
                        rest = rest[1:]
                    self.sval_started = True
                    self.svstart = self.sp
                end, wait_tags = (_param_end_info(buf[self.svstart:], final=final, name=self.spname,
                                                  close=self.call_close, opener=self.call_open)
                                  if PARAM_END in rest else (-1, False))
                end = end - (self.sp - self.svstart) if end >= 0 else end
                if end >= 0:
                    value = rest[:end]
                    if value.endswith("\n"):
                        value = value[:-1]
                    args(json.dumps(value)[1:-1] + '"')
                    self.sp += end + len(PARAM_END)
                    self.ss = "between"
                    self._param_has_end = False
                    self._param_wait_tags = False
                    self._scan_tail = buf[self.sp:]
                    continue
                # an undecided </parameter> is held from its start
                safe = rest.find(PARAM_END) if end == -2 else len(rest) - self._hold(rest, (PARAM_END,))
                if safe > 0 and rest[safe - 1] == "\n":   # maybe the newline before </parameter>
                    safe -= 1
                if safe > 0:
                    args(json.dumps(rest[:safe])[1:-1])
                    self.sp += safe
                rem = buf[self.sp:]
                self._param_has_end = PARAM_END in rem
                self._param_wait_tags = bool(not final and end == -2 and wait_tags)
                self._param_tail = rem[-(len(PARAM_END) - 1):]
                self._scan_tail = None if self._param_has_end else rem
                return out
            elif self.ss == "raw":
                if not final and not self._param_has_end:
                    return out
                buf = self.buf
                rest = buf[self.sp:]
                prop = self.sdeclared.get(self.spname)
                keep_reopen = prop is None or _text_kinds(prop)[0]
                end, wait_tags = (_param_end_info(rest, final=final, name=self.spname if keep_reopen else None,
                                                  close=self.call_close, opener=self.call_open)
                                  if PARAM_END in rest else (-1, False))
                if end < 0:
                    if not final:
                        if end == -1:
                            self._param_has_end = False
                            self._param_wait_tags = False
                            self._param_tail = rest[-(len(PARAM_END) - 1):]
                        elif wait_tags:
                            self._param_wait_tags = True
                            self._param_tail = rest[-(len(PARAM_END) - 1):]
                    return out
                value = rest[:end]
                if value.startswith("\n"):
                    value = value[1:]
                if value.endswith("\n"):
                    value = value[:-1]
                args(json.dumps(_decode_param(value, self.sdeclared.get(self.spname)), ensure_ascii=False))
                self.sp += end + len(PARAM_END)
                self.ss = "between"
                self._param_has_end = False
                self._param_wait_tags = False
                self._scan_tail = buf[self.sp:]
            else:
                return out

    def _close_scan(self) -> list[Event]:
        """Close the JSON of a streamed call that ended without a clean </function>."""
        out = []
        if self.scall is None or self.ss == "done":
            return out
        tail = ""
        if self.ss == "str":
            tail += '"'
        elif self.ss == "raw":
            tail += json.dumps(self.buf[self.sp:].strip("\n"))
        tail += "}"
        out.append(Event("tool_args", tail, call=self.scall))
        self.ss = "done"
        return out

    def _reasoning(self, text: str) -> Event:
        """A reasoning event for text going out; remembers its last characters for the mention check, and tracks its
        fences and inline spans: the thinking's own code decides whether a call opener in it is a quotation."""
        self.rtail = (self.rtail + text)[-THINK_QUOTE_WINDOW:] if text else self.rtail
        if text:
            self._track(text)
        return Event("reasoning", text)

    def _quoted_think_end(self, i: int) -> bool | None:
        """Whether the `</think>` at self.buf[i] is the model mentioning the tag while it thinks: inside a pair of
        quotes, right after a quote that opens a quotation, or after a typed `\\n` with a quote just before it, where
        the model writes about the tag and the real end is elsewhere. A quote that closes a sentence precedes the
        real end. None while the character after it has not arrived."""
        context = self.buf[:i] if i >= 2 else self.rtail + self.buf[:i]
        # A tag inside a quoted string the thinking opened on its line, as in a quoted test string, can sit far from
        # its opening quote. A backtick is no such sign: a real close often follows a stray one.
        line = (self.line + self.buf[:i]).split("\n")[-1]
        if line.strip(" \t") and not self.fence and any(line.count(q) % 2 == 1 for q in ('"', "'")):
            after_here = self.buf[i + len(self.think_close):]
            if not after_here or "\\n".startswith(after_here):
                return None                      # the typed escape, or the character behind it, has not arrived
            if after_here.startswith("\\n"):
                return True                      # a typed escape inside the string: the tag is the model writing about it
        before = context[-1:]
        if before not in ('"', "'", "`"):
            # a real end is followed by a line break, never by a typed escape
            if context[-2:] == "\\n" and any(c in ('"', "'", "`")
                                             for c in context[-THINK_QUOTE_WINDOW:]):
                after = self.buf[i + len(self.think_close):]
                if not after:
                    return None
                return after[0] not in "\r\n"
            return False
        after = self.buf[i + len(self.think_close):]
        if not after:
            return None
        if after[0] == before:                    # the tag inside a pair of quotes
            if before == "`":
                # a fence opening right behind the tag is the answer starting a code block, not a quotation:
                # "`30 2 * * 0 job`" + tag + "```" and "```" + tag + "```\n". While the run behind the tag is
                # shorter than three and nothing else has arrived, it may still be a pair of quotes.
                run = len(after) - len(after.lstrip("`"))
                if run == len(after) and run < 3:
                    return None
                if run >= 3:
                    return False
            return True
        # only a quote that opens a quotation quotes the tag; one that closes a sentence precedes the real end
        opens = context[-2:-1] in ("", "\n", *_QUOTE_OPENERS)
        return opens and after[0] not in "\r\n"

    def _hold(self, text: str, tags: tuple[str, ...]) -> int:
        return hold_back(text, tags)

    def _call_end(self, final: bool) -> int:
        """Where the open call's body ends in self.buf (at its close tag); -1: not yet."""
        if self.by_id:
            return self.buf.find(self.call_close)
        return call_end(self.buf, final=final)

    def _open_call(self, i: int) -> None:
        """Enter the call whose opening tag is at self.buf[i]."""
        self.buf = self.buf[i + len(self.call_open):]
        self.state = "call"
        self._call_has_end = self.call_close in self._buf
        self._call_check = self._call_has_end
        self._call_tail = _tail(self._buf, self.call_close)
        self._call_open_tail = _tail(self._buf, self.call_open)
        self._scan_tail = self._buf

    def feed(self, delta: str, *, final: bool = False) -> list[Event]:
        if self.state == "call":
            if delta:
                chunk_end = self._call_tail + delta
                got_call_end = self.call_close in chunk_end
                if got_call_end:
                    self._call_has_end = True
                    self._call_check = True
                self._call_tail = _tail(chunk_end, self.call_close)
                chunk_open = self._call_open_tail + delta
                got_call_start = self.call_open in chunk_open
                if self._call_has_end and got_call_start:
                    self._call_check = True
                self._call_open_tail = _tail(chunk_open, self.call_open)
                self._call_parts.append(delta)
                if self.stream_tools:
                    if self._param_wait_tags:
                        pchunk = self._param_tail + delta
                        got_param_end = PARAM_END in pchunk
                        self._param_tail = pchunk[-(len(PARAM_END) - 1):]
                        if got_param_end or got_call_end or got_call_start:
                            self._param_wait_tags = False
                    elif self.ss == "raw":
                        if not self._param_has_end:
                            pchunk = self._param_tail + delta
                            if PARAM_END in pchunk:
                                self._param_has_end = True
                            self._param_tail = pchunk[-(len(PARAM_END) - 1):]
                    elif self._scan_tail is not None:
                        self._scan_tail += delta
                if not self.stream_tools and not final and not self._call_check:
                    return []
            elif not self.stream_tools and not final and not self._call_check:
                return []
        else:
            if self._call_parts:
                self._buf += "".join(self._call_parts)
                self._call_parts.clear()
            self._buf += delta
        out: list[Event] = []
        while True:
            if self.state == "reasoning" or (self.state == "content" and self.think_open):
                if self.lead:                                   # newlines after the call
                    stripped = self.buf.lstrip("\n")
                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                i = self.buf.find(self.think_close)
                c = self.buf.find(self.call_open)
                if 0 <= c and (i < 0 or c < i):
                    # A call the model wrote inside its thinking ends the thinking, as Qwen's own parsers take one:
                    # at the start of a line, outside code, with the `\n<function=` behind it. A tag the thinking
                    # mentions in a sentence, in code, or without a name behind it is text the model writes about.
                    snap = self._snap()
                    self._track(self.buf[:c])
                    opens = not self._in_code() and not self.line.strip()
                    self._restore(snap)
                    rest = self.buf[c + len(self.call_open):].lstrip() if opens else ""
                    if opens and len(rest) < len(FUNC_START) and FUNC_START.startswith(rest):
                        return out                  # the name has not arrived: hold until it does
                    if not (opens and rest.startswith(FUNC_START)):
                        out.append(self._reasoning(self.buf[:c + len(self.call_open)]))
                        self.buf = self.buf[c + len(self.call_open):]
                        continue
                    if c:
                        out.append(self._reasoning(self.buf[:c]))
                    self.state, self.lead, self.think_open = "content", False, True
                    self._reset_track()
                    self._open_call(c)
                    continue
                if i < 0:
                    keep = self._hold(self.buf, (self.think_close, self.call_open))
                    if len(self.buf) > keep:
                        out.append(self._reasoning(self.buf[:len(self.buf) - keep]))
                        self.buf = self.buf[len(self.buf) - keep:]
                    return out
                quoted = False if self.by_id else self._quoted_think_end(i)
                if quoted is None:                   # held like a partial tag until the character after it is here
                    if i:
                        out.append(self._reasoning(self.buf[:i]))
                        self.buf = self.buf[i:]
                    return out
                if quoted:                           # a quoted tag is reasoning text
                    out.append(self._reasoning(self.buf[:i + len(self.think_close)]))
                    self.buf = self.buf[i + len(self.think_close):]
                    continue
                if i:
                    out.append(self._reasoning(self.buf[:i]))
                self.buf = self.buf[i + len(self.think_close):]
                self.state, self.lead, self.think_open = "content", self.trim_newlines, False
                # The answer's own text starts here; a fence the thinking ended inside still holds it, so the
                # answer's fence lines pair up as the model wrote them. `</think>` ends the thinking's last line: a
                # closing fence written right before it ("```</think>") closes.
                self._track("\n")
                self._reset_track(keep_fence=True)
            elif self.state == "content":
                if self.lead:                                   # newlines after </think> or a call
                    stripped = self.buf.lstrip("\n")
                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                i = self.buf.find(self.call_open)
                if i < 0:
                    # hold a partial tag and the newlines before it: a following tool call drops them
                    j = len(self.buf) - self._hold(self.buf, (self.call_open,))
                    while self.trim_newlines and j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                # an opener inside a code fence or inline code is a quoted example: text, decided by the text before it.
                # A fence the thinking left open quotes nothing in the answer: a thinking cut inside a code block (at
                # its budget, or by the model) is followed by a real call far more often than the answer goes on in
                # that block to quote one, and the call went out as text (the agent stopped there). The answer's own
                # block, or a fence it closed after writing a line of the thinking's, counts again.
                if not self.by_id:
                    snap = self._snap()
                    self._track(self.buf[:i])
                    in_code = self._in_code()
                    self._restore(snap)
                    if in_code:
                        out.append(Event("content", self._track(self.buf[:i + len(self.call_open)])))
                        self.buf = self.buf[i + len(self.call_open):]
                        continue
                    rest = self.buf[i + len(self.call_open):].lstrip()
                    if len(rest) < len(FUNC_START) and FUNC_START.startswith(rest):
                        return out                  # the name has not arrived: hold until it does
                    if not rest.startswith(FUNC_START):
                        # a tag the answer names but no call follows: the text it writes, like a quoted one
                        out.append(Event("content", self._track(self.buf[:i + len(self.call_open)])))
                        self.buf = self.buf[i + len(self.call_open):]
                        continue
                if i and (self.buf[:i].strip() or not self.trim_newlines):
                    out.append(Event("content", self._track(self.buf[:i].rstrip("\n") if self.trim_newlines else self.buf[:i])))
                self._open_call(i)
            else:
                i = self._call_end(final) if self._call_has_end and (final or self._call_check) else -1
                if i < 0 and not final:
                    self._call_check = False
                if self.stream_tools:
                    if i >= 0:
                        # scan only the call, closed: its </tool_call> tells a quoted close inside a value
                        whole = self.buf
                        self._buf = whole[:i + len(self.call_close)]
                        self._scan_tail = None
                        self._param_has_end = True
                        self._param_wait_tags = False
                        out += self._scan(final=True)
                        out += self._close_scan()
                        self._buf = whole
                    else:
                        out += self._scan(final=final)
                if i < 0:
                    return out
                body = self.buf[:i]
                self._buf = self._buf[i + len(self.call_close):]
                name = body.strip()[len("<function="):].split(">", 1)[0]
                try:
                    call = parse_tool_call(body, self.schemas.get(name))
                except ValueError:
                    out.append(Event("reasoning" if self.think_open else "content", self.call_open + body + self.call_close))
                    self._reset_scan()
                    self.state, self.lead = "content", True
                    continue
                if self.scall is not None:
                    call.id = self.scall.id
                out.append(Event("tool_call", call=call))
                self._reset_scan()
                self.state, self.lead = "content", True

    def finish(self) -> list[Event]:
        """End of generation: flush what is held (an unterminated call becomes content; an announced one is left
        unfinished with no "tool_call")."""
        out = self.feed("", final=True)
        if self.state == "call" and self.stream_tools and self.scall is not None:
            if self.ss == "done":               # only </tool_call> is missing
                try:
                    call = parse_tool_call(self.buf, self.schemas.get(self.scall.name))
                    call.id = self.scall.id
                except ValueError:
                    call = self.scall
                out.append(Event("tool_call", call=call))
            self.buf = ""
            self._reset_scan()
            return out
        thinks = self.state == "reasoning" or (self.state == "content" and self.think_open)
        if thinks and self.buf == self.think_close:     # the output ends on a held tag: the thinking's end
            self.buf, self.state, self.think_open = "", "content", False
        if self.buf:
            kind = "reasoning" if thinks else "content"
            text = self.buf if self.state != "call" else self.call_open + self.buf
            out.append(Event(kind, text))
            self.buf = ""
        return out


# ------------------------------------------------------------------------------------------------ Qwen4 by token id
# The control tokens Qwen4's reference parser splits a reply on. The detokenizer writes each as its mark, so the
# parser tells the model's token from ordinary text that spells the tag.
MARKED = ("<think>", "</think>", "<tool_call>", "</tool_call>")
MARK = {tag: LITERAL_TAGS[tag] for tag in MARKED}
TAG_OF = {mark: tag for tag, mark in MARK.items()}


def _as_text(v):
    """`v` (a string, or the JSON of one, or a call's arguments) with each mark back as its tag's text."""
    if isinstance(v, str):
        for mark, tag in TAG_OF.items():
            if mark in v:
                v = v.replace(mark, tag)
            escaped = json.dumps(mark)[1:-1]
            if escaped in v:
                v = v.replace(escaped, tag)
        return v
    if isinstance(v, dict):
        return {_as_text(k): _as_text(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_as_text(x) for x in v]
    return v


def _event_text(e: Event) -> Event:
    """The event as the client reads it: a control token the reply holds as text (a `<tool_call>` inside the thinking,
    a call that does not parse) is its tag's text."""
    if e.call is not None:
        e.call.name, e.call.arguments = _as_text(e.call.name), _as_text(e.call.arguments)
    if e.text:
        e.text = _as_text(e.text)
    return e


class Qwen4Parser(OutputParser):
    """The reply as the model's reference parser reads it, by control token: reasoning ends at the `</think>` token,
    the answer and the text before a call are taken as written, and a call opens at the `<tool_call>` token and ends
    at the next `</tool_call>` token. The same characters written as ordinary text are text. Fed the Detokenizer's
    marks for those tokens.

    A call token the model writes inside its thinking, at the start of a line and outside code, is a call too: the
    thinking it goes on with up to its `</think>` token is reasoning, and the answer after that token is the answer."""
    trim_newlines = False
    by_id = True
    think_close, call_open, call_close = MARK["</think>"], MARK["<tool_call>"], MARK["</tool_call>"]

    def feed(self, delta: str, *, final: bool = False) -> list[Event]:
        return [_event_text(e) for e in super().feed(delta, final=final)]

    def finish(self) -> list[Event]:
        return [_event_text(e) for e in super().finish()]


# ------------------------------------------------------------------------------------------------ detokenizing, stops
class Detokenizer:
    """Constant-time incremental decode: token bytes go through an incremental UTF-8 decoder that holds a split
    multi-byte character. `marks` ({id: text}): control tokens written as a mark of their own."""

    def __init__(self, token_bytes, marks=None):
        self.token_bytes = token_bytes
        self.marks = marks or {}
        self.inc = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, t: int) -> str:
        mark = self.marks.get(t)
        if mark is not None:                # a split character before it is cut there
            return self.inc.decode(b"", final=True) + mark
        return self.inc.decode(self.token_bytes(t))

    def flush(self) -> str:
        return self.inc.decode(b"", final=True)


OPENAI_MAX_STOP = 4                                  # OpenAI's `stop` limit


def stop_strings(req: dict) -> list[str]:
    """The request's stop strings (OpenAI `stop`), empties dropped; ValueError if bad."""
    stop = (req or {}).get("stop")
    if stop is None:
        return []
    stop = [stop] if isinstance(stop, str) else stop
    if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
        raise ValueError("stop must be a string or a list of strings")
    if len(stop) > OPENAI_MAX_STOP:
        raise ValueError(f"stop takes at most {OPENAI_MAX_STOP} strings")
    return [x for x in stop if x]


class StopMatcher:
    """Cuts text at the first stop string, holding back only a tail that could start one."""

    def __init__(self, stops: list[str]):
        self.stops, self.held, self.hit = stops, "", None

    def push(self, text: str) -> str:
        """Return the text safe to send; after a match self.hit is the stop string and nothing more comes."""
        if self.hit is not None:
            return ""
        buf = self.held + text
        first = None
        for s in self.stops:
            i = buf.find(s)
            if i >= 0 and (first is None or i < first[0]):
                first = (i, s)
        if first is not None:
            self.held, self.hit = "", first[1]
            return buf[:first[0]]
        keep = 0                                      # longest end of buf that starts a stop string
        for s in self.stops:
            for k in range(min(len(s) - 1, len(buf)), keep, -1):
                if buf.endswith(s[:k]):
                    keep = k
                    break
        self.held = buf[len(buf) - keep:] if keep else ""
        return buf[:len(buf) - keep]

    def flush(self) -> str:
        held, self.held = self.held, ""
        return held
