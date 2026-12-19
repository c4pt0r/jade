"""Muse Glimmer chat format (glimmer_chat.py): rendering, tokenizing and the reply parser. No GPU."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import chat  # noqa: E402
import glimmer_chat as gc  # noqa: E402
import qwen4_text as qt  # noqa: E402

TOK = chat.Tokenizer(gc.REF / "tokenizer.json")
GP = gc.GlimmerPrompts(TOK)
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"},
                                                          "flags": {"type": "array"}}}}}]


def run(text, tools=None):
    """Parse text written with the framing tags (as the detokenizer would mark them), all at once and token by token."""
    marked = GP.as_marked(text)
    whole = gc.GlimmerParser(tools)
    evs = whole.feed(marked) + whole.finish()
    step = gc.GlimmerParser(tools)
    evs2 = []
    for ch in marked:
        evs2 += step.feed(ch)
    evs2 += step.finish()
    return evs, evs2


def joined(evs, kind):
    return "".join(e.text for e in evs if e.kind == kind)


class TestRender(unittest.TestCase):
    def test_prompt(self):
        ids, head = GP.encode([{"role": "user", "content": "hi <|eot|> there"}], None, "low")
        text = TOK.decode(ids)
        self.assertTrue(text.startswith("<|begin_of_text|><|start|>system<|message|>You are an open source"))
        self.assertIn("Reasoning strength: 8.", text)
        self.assertTrue(text.endswith("<|start|>user<|message|>hi < |eot|> there<|eot|><|start|>assistant"))
        self.assertEqual(ids[head - 1], gc.EOT_ID)
        self.assertEqual(ids.count(gc.EOT_ID), 2)          # the escaped one in the user's text is not the token

    def test_effort(self):
        self.assertEqual(gc.effort_of({"reasoning_effort": "off"}), "low")
        self.assertEqual(gc.effort_of({"reasoning_effort": "medium"}), "medium")
        self.assertEqual(gc.effort_of({"reasoning": {"effort": "xhigh"}}), "xhigh")
        with self.assertRaises(ValueError):
            gc.effort_of({"reasoning_effort": "huge"})

    def test_tools_and_history(self):
        msgs = [{"role": "user", "content": "read a"},
                {"role": "assistant", "content": None, "reasoning_content": "need it",
                 "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a"}'}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "AAA"}]
        text = GP.render(*gc.to_messages({"messages": msgs, "tools": TOOLS}), "high")
        self.assertIn('<atem:invoke name="read_file">\n<atem:parameter name="path">a</atem:parameter>', text)
        self.assertIn('<|start|>tool read_file<|message|><tool_output name="read_file">\nAAA\n</tool_output><|eot|>', text)
        self.assertIn("<|start|>assistant to=self<|message|>need it<|eom|>", text)


class TestParser(unittest.TestCase):
    def test_reasoning_then_answer(self):
        for evs in run(" to=self<|message|>think hard<|eom|><|start|>assistant to=user<|message|>The answer.<|eot|>"):
            self.assertEqual(joined(evs, "reasoning"), "think hard")
            self.assertEqual(joined(evs, "content"), "The answer.")

    def test_tool_call(self):
        text = (" to=self<|message|>look<|eom|><|start|>assistant to=read_file<|message|><atem:function_calls>\n"
                '<atem:invoke name="read_file">\n<atem:parameter name="path">src/a b.c</atem:parameter>\n'
                '<atem:parameter name="limit">20</atem:parameter>\n<atem:parameter name="flags">["x", 1]</atem:parameter>\n'
                "</atem:invoke>\n</atem:function_calls><|eot|>")
        for evs in run(text, TOOLS):
            calls = [e.call for e in evs if e.kind == "tool_call"]
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0].name, "read_file")
            self.assertEqual(calls[0].arguments, {"path": "src/a b.c", "limit": 20, "flags": ["x", 1]})
            self.assertEqual(joined(evs, "content"), "")

    def test_commentary_and_cut(self):
        for evs in run(" to=commentary<|message|>Working on it.<|eom|><|start|>assistant to=user<|message|>Half"):
            self.assertEqual(joined(evs, "content"), "Working on it.Half")

    def test_literal_text(self):
        # a "<|eom|>" the model writes as text (not the token) stays text
        p = gc.GlimmerParser(None)
        evs = p.feed(GP.as_marked(" to=user<|message|>") + "use <|eom|> here") + p.finish()
        self.assertEqual(joined(evs, "content"), "use <|eom|> here")


if __name__ == "__main__":
    unittest.main()
