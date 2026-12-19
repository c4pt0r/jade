#!/usr/bin/env python3
"""Render glimmer_bench.py's decode prompts (bench/prompts.json) with the server's Glimmer chat format into .ids files,
for offline speculative-decoding runs (jade --model ... --spec --ids @FILE).

    glimmer_bench_ids.py PROMPTS_JSON OUT_DIR     (writes OUT_DIR/{think,chat,edit}{0..3}.ids)
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
import chat  # noqa: E402
import glimmer_chat as gc  # noqa: E402

prompts, out = sys.argv[1], sys.argv[2]
tok = chat.Tokenizer(gc.REF / "tokenizer.json")
gp = gc.GlimmerPrompts(tok)
for cat, items in json.load(open(prompts)).items():
    for i, (user, effort) in enumerate(items):
        ids, _ = gp.encode([{"role": "user", "content": user}], None, gc.EFFORT_ALIASES.get(effort, effort))
        open(os.path.join(out, f"{cat}{i}.ids"), "w").write(",".join(map(str, ids)))
        print(cat, i, len(ids))
