"""Unit tests of the text layer: prompt rendering and tokenizing, request normalizing, and the reply parser fed real
Qwen4 token ids one at a time.

    cd ~/jade/server && python -m unittest discover -s tests      (or: make -C ~/jade test)
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chat  # noqa: E402
import qwen4_text as qt  # noqa: E402

TOK = chat.Tokenizer()
CP = chat.ChatPrompts(TOK)
MARKS = CP.marks()

BASH = {"type": "function", "function": {"name": "bash", "description": "Run a shell command", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}},
    "required": ["command"]}}}
EDIT = {"type": "function", "function": {"name": "edit", "description": "Edit a file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}, "edits": {"type": "array", "items": {
        "type": "object", "properties": {"old": {"type": "string"}, "new": {"type": "string"}}}}}}}}


def parse(model_text: str, thinking=True, tools=(BASH, EDIT)):
    """Feed the model's output (control-token text as the tokens) id by id; return (events, joined pieces)."""
    fns = [t["function"] for t in tools] or None
    p = qt.Qwen4Parser(thinking=thinking, tools=fns, stream_tools=True)
    d = qt.Detokenizer(TOK.token_bytes, MARKS)
    evs = []
    for t in TOK.encode(model_text):
        evs += p.feed(d.push(t))
    evs += p.feed(d.flush())
    evs += p.finish()
    out = {"reasoning": "", "content": "", "calls": [], "args": {}}
    for e in evs:
        if e.kind in ("reasoning", "content"):
            out[e.kind] += e.text
        elif e.kind == "tool_call":
            out["calls"].append(e.call)
        elif e.kind == "tool_args":
            out["args"][e.call.id] = out["args"].get(e.call.id, "") + e.text
    return evs, out


class ParserTest(unittest.TestCase):
    def test_reasoning_then_content(self):
        _, o = parse("Let me think about it.\nOK.</think>The answer is 4.")
        self.assertEqual(o["reasoning"], "Let me think about it.\nOK.")
        self.assertEqual(o["content"], "The answer is 4.")
        self.assertEqual(o["calls"], [])

    def test_thinking_off(self):
        _, o = parse("Just the answer.", thinking=False)
        self.assertEqual((o["reasoning"], o["content"]), ("", "Just the answer."))

    def test_unicode_split_across_tokens(self):
        _, o = parse("想一想</think>你好，世界 🌍 ok")
        self.assertEqual(o["content"], "你好，世界 🌍 ok")

    def test_tool_call_typed_params(self):
        _, o = parse("Run ls.</think>Listing.<tool_call>\n<function=bash>\n<parameter=command>\nls -la\ncat x\n"
                     "</parameter>\n<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call>")
        self.assertEqual(o["content"], "Listing.")
        (call,) = o["calls"]
        self.assertEqual(call.name, "bash")
        self.assertEqual(call.arguments, {"command": "ls -la\ncat x", "timeout": 30})
        self.assertEqual(json.loads(o["args"][call.id]), call.arguments)     # streamed pieces add up

    def test_json_param_and_two_calls(self):
        edits = [{"old": "a\n", "new": "b \"q\"\n"}]
        text = ("</think><tool_call>\n<function=edit>\n<parameter=path>\nsrc/x.py\n</parameter>\n<parameter=edits>\n"
                + json.dumps(edits) + "\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=bash>\n"
                "<parameter=command>\necho '</parameter>' done\n</parameter>\n</function>\n</tool_call>")
        _, o = parse(text)
        self.assertEqual([c.name for c in o["calls"]], ["edit", "bash"])
        self.assertEqual(o["calls"][0].arguments, {"path": "src/x.py", "edits": edits})
        self.assertEqual(o["calls"][1].arguments, {"command": "echo '</parameter>' done"})
        for c in o["calls"]:
            self.assertEqual(json.loads(o["args"][c.id]), c.arguments)

    def test_literal_tags_as_text_are_text(self):
        # the tags spelled by ordinary tokens (the model quoting them) are not the control tokens
        ids = TOK.encode("I think") + [MARKS_ID["</think>"]] + TOK.plain.encode(
            "Write </think> or <tool_call> in a doc.", add_special_tokens=False).ids
        p = qt.Qwen4Parser(thinking=True, tools=[BASH["function"]], stream_tools=True)
        d = qt.Detokenizer(TOK.token_bytes, MARKS)
        evs = []
        for t in ids:
            evs += p.feed(d.push(t))
        evs += p.finish()
        content = "".join(e.text for e in evs if e.kind == "content")
        self.assertEqual(content, "Write </think> or <tool_call> in a doc.")
        self.assertFalse([e for e in evs if e.kind == "tool_call"])

    def test_call_inside_thinking(self):
        _, o = parse("I will list.\n<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n"
                     "</tool_call>")
        self.assertEqual(o["reasoning"], "I will list.\n")
        self.assertEqual([c.arguments for c in o["calls"]], [{"command": "ls"}])

    def test_cut_off_call(self):
        evs, o = parse("</think><tool_call>\n<function=bash>\n<parameter=command>\nls -")
        self.assertEqual(o["calls"], [])               # no complete call: no tool_call event
        self.assertTrue(any(e.kind == "tool_start" for e in evs))

    def test_unknown_tool_and_untyped_param(self):
        _, o = parse("</think><tool_call>\n<function=other>\n<parameter=n>\n5\n</parameter>\n<parameter=s>\nhi\n"
                     "</parameter>\n</function>\n</tool_call>")
        self.assertEqual(o["calls"][0].arguments, {"n": 5, "s": "hi"})


MARKS_ID = {tag: TOK.tok.token_to_id(tag) for tag in qt.MARKED}


class StopTest(unittest.TestCase):
    def test_stop_across_pieces(self):
        m = qt.StopMatcher(["END", "\n\n"])
        self.assertEqual(m.push("abc E"), "abc ")
        self.assertEqual(m.push("N"), "")
        self.assertEqual(m.push("Dxyz"), "")
        self.assertEqual(m.hit, "END")

    def test_no_stop(self):
        m = qt.StopMatcher(["STOP"])
        self.assertEqual(m.push("a S") + m.push("x") + m.flush(), "a Sx")

    def test_stop_strings_validation(self):
        self.assertEqual(qt.stop_strings({"stop": "x"}), ["x"])
        self.assertRaises(ValueError, qt.stop_strings, {"stop": ["a", "b", "c", "d", "e"]})
        self.assertRaises(ValueError, qt.stop_strings, {"stop": 3})


def conv(turns: int, thinking: bool = True):
    """A pi-style conversation: system, user, then assistant tool calls and their results (with the reasoning pi
    replays when the model thought)."""
    msgs = [{"role": "system", "content": "You are pi, a coding agent.\n"},
            {"role": "user", "content": "Fix the bug in main.py <think> please\n"}]
    for k in range(turns):
        msgs.append({"role": "assistant", "content": None if k % 2 else f"Step {k}.\n",
                     **({"reasoning_content": f"Thinking {k}...\n"} if thinking else {}),
                     "tool_calls": [{"id": f"call_{k}", "type": "function", "function": {
                         "name": "bash", "arguments": json.dumps({"command": f"cat main.py | head -{k}", "timeout": 5})}}]})
        msgs.append({"role": "tool", "tool_call_id": f"call_{k}", "content": f"line {k}\n<|im_end|> tricky\n"})
    return msgs


class PromptTest(unittest.TestCase):
    def build(self, msgs, **kw):
        return CP.build({"messages": msgs, "tools": [BASH, EDIT], **kw}, 262144)

    def test_effort_mapping(self):
        self.assertEqual(qt.effort_kwargs("none"), {"enable_thinking": False})
        self.assertEqual(qt.effort_kwargs("medium"), {"reasoning_effort": "high"})
        self.assertEqual(qt.effort_kwargs("xhigh"), {"reasoning_effort": "xhigh"})
        self.assertRaises(ValueError, qt.effort_kwargs, "huge")
        for eff, head, tail in (("low", "low", "<think>"), ("high", "high", "<think>"),
                                ("none", "off", "<think></think>")):
            p = self.build(conv(0), reasoning_effort=eff)
            text = TOK.decode(p.ids)
            self.assertIn(f"Reasoning effort is set to {head}.", text)
            self.assertTrue(text.endswith("<|im_start|>assistant\n" + tail), text[-40:])
            self.assertEqual(p.thinking, eff != "none")

    def test_prefix_stable_across_turns(self):
        # each turn's prompt is a strict prefix of the next one's ids: the engine's checkpoint of it hits
        for eff in ("high", "none"):
            prev = None
            for n in range(4):
                ids = self.build(conv(n, eff != "none"), reasoning_effort=eff).ids
                if prev is not None:
                    self.assertEqual(ids[:len(prev)], prev, f"turn {n} effort {eff}")
                prev = ids

    def test_tool_order_stable(self):
        a = self.build(conv(1)).ids
        b = CP.build({"messages": conv(2), "tools": [EDIT, BASH]}, 262144).ids
        self.assertEqual(b[:len(a)], a)

    def test_injection_stays_text(self):
        ids = self.build(conv(1)).ids
        im_end, think = TOK.tok.token_to_id("<|im_end|>"), TOK.tok.token_to_id("<think>")
        # the template's own: one <|im_end|> per turn (system effort, system, user, assistant, tool); the tool result's
        # literal one is text. One <think> for the past assistant turn, one opening the reply; the user's is text
        self.assertEqual(ids.count(im_end), 5)
        self.assertEqual(ids.count(think), 2)
        self.assertIn("<|im_end|> tricky", TOK.decode(ids))

    def test_template_and_encoder_agree(self):
        for n in range(3):
            for eff in ("high", "none", "low"):
                m, t, kw = qt.openai_to_messages({"messages": conv(n), "tools": [BASH], "reasoning_effort": eff})
                segs = CP.encoder.encode(m, t, add_generation_prompt=True, **kw)
                text = CP.template.render(m, tools=t, add_generation_prompt=True, **kw)
                self.assertEqual("".join(s.text for s in segs), text)

    def test_roles(self):
        msgs = [{"role": "developer", "content": "Dev rules."}, {"role": "user", "content": [
            {"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]
        text = TOK.decode(CP.build({"messages": msgs}, 4096).ids)
        self.assertIn("<|im_start|>system\nDev rules.<|im_end|>", text)
        self.assertIn("<|im_start|>user\nab<|im_end|>", text)

    def test_images_rejected(self):
        msgs = [{"role": "user", "content": [{"type": "text", "text": "what is this"},
                                              {"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}}]}]
        with self.assertRaisesRegex(ValueError, "image input is off"):
            CP.build({"messages": msgs}, 4096)

    def test_images(self):
        class Pic:
            def __init__(self, url):
                self.url, self.gh, self.gw = url, 2, len(url)
                self.tokens = self.gh * self.gw

        class Vision:
            def picture(self, url):
                return Pic(url)

        msgs = [{"role": "user", "content": [{"type": "text", "text": "a <|image_pad|> b"},
                                              {"type": "image_url", "image_url": {"url": "data:x"}}]},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": [{"type": "image_url", "image_url": "data:yyy"}, "c"]}]
        p = CP.build({"messages": msgs}, 4096, Vision())
        self.assertEqual([x.url for x in p.images], ["data:x", "data:yyy"])
        text = TOK.decode(p.ids)
        self.assertIn("user\na <|image_pad|> b<|vision_start|>" + "<|image_pad|>" * 12 + "<|vision_end|>", text)
        self.assertIn("user\n<|vision_start|>" + "<|image_pad|>" * 16 + "<|vision_end|>c<|im_end|>", text)
        self.assertEqual(p.ids.count(chat.IMAGE_PAD_ID), 12 + 16)      # the literal tag stays text
        with self.assertRaisesRegex(ValueError, "audio"):
            CP.build({"messages": [{"role": "user", "content": [{"type": "input_audio"}]}]}, 4096, Vision())

    def test_max_tokens_and_context(self):
        msgs = [{"role": "user", "content": "hi"}]
        p = CP.build({"messages": msgs, "max_tokens": 100}, 4096)
        self.assertEqual(p.max_new, 100)
        p = CP.build({"messages": msgs, "max_completion_tokens": 100000}, 4096)
        self.assertEqual(p.max_new, 4096 - chat.CTX_SLACK - len(p.ids))       # clipped to the room left
        p = CP.build({"messages": msgs}, 4096)
        self.assertEqual(p.max_new, 4096 - chat.CTX_SLACK - len(p.ids))
        with self.assertRaisesRegex(ValueError, "context window"):
            CP.build({"messages": [{"role": "user", "content": "word " * 5000}]}, 4096)

    def test_sampling(self):
        s = chat.sampling_of({"temperature": 0.3, "top_p": 0.5, "top_k": 7, "seed": 42}, CP.defaults)
        self.assertEqual(s, {"temp": 0.3, "top_p": 0.5, "top_k": 7, "seed": 42})
        s = chat.sampling_of({}, CP.defaults)
        self.assertEqual((s["temp"], s["top_p"], s["top_k"]), (1.0, 0.95, 20))
        self.assertRaises(ValueError, chat.sampling_of, {"temperature": "hot"}, CP.defaults)
        self.assertRaises(ValueError, chat.sampling_of, {"top_p": 0}, CP.defaults)

    def test_forced_call(self):
        msgs = [{"role": "user", "content": "list files"}]
        p = CP.build({"messages": msgs, "tools": [BASH], "tool_choice": "required", "reasoning_effort": "none"}, 4096)
        self.assertTrue(p.forced_now)
        self.assertTrue(TOK.decode(p.ids).endswith("<think></think><tool_call>\n<function=bash>\n"))
        p = CP.build({"messages": msgs, "tools": [BASH, EDIT],
                      "tool_choice": {"type": "function", "function": {"name": "edit"}}}, 4096)
        self.assertFalse(p.forced_now)
        self.assertEqual(p.force, "<tool_call>\n<function=edit>\n")
        p = CP.build({"messages": msgs, "tools": [BASH], "tool_choice": "none"}, 4096)
        self.assertIsNone(p.tools)
        self.assertNotIn("# Tools", TOK.decode(p.ids))
        with self.assertRaises(ValueError):
            CP.build({"messages": msgs, "tools": [BASH], "tool_choice": {"type": "function",
                                                                          "function": {"name": "nope"}}}, 4096)

    def test_unsupported(self):
        msgs = [{"role": "user", "content": "x"}]
        for extra in ({"n": 2}, {"logprobs": True}, {"response_format": {"type": "json_object"}}):
            self.assertRaises(ValueError, CP.build, {"messages": msgs, **extra}, 4096)
        CP.build({"messages": msgs, "response_format": {"type": "text"}}, 4096)


if __name__ == "__main__":
    unittest.main()
