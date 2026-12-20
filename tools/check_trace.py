"""Check a JSON trace written by `diaphane --trace FILE`.

Usage:
    python tools/check_trace.py trace.json

Makes sure the file is valid JSON in the documented format
(docs/TRACE-FORMAT.md) and that the numbers make sense: every attention
row adds up to 1, positions count up, and so on.
"""

import json
import sys


def main():
    with open(sys.argv[1], encoding="utf-8") as f:
        trace = json.load(f)  # fails here if the JSON is broken

    assert trace["format"] == "diaphane-trace" and trace["version"] == 1
    m = trace["model"]
    steps = trace["steps"]
    assert steps, "no steps"

    for i, s in enumerate(steps):
        assert s["pos"] == i, f"step {i} has pos {s['pos']}"
        att = s["attention"]
        assert len(att) == m["n_layers"]
        for layer in att:
            assert len(layer) == m["n_heads"]
            for head in layer:
                assert len(head) == i + 1, "one weight per earlier position"
                assert abs(sum(head) - 1) < 1e-3, "attention must add up to 1"
        probs = [g["prob"] for g in s["top"]]
        assert probs == sorted(probs, reverse=True), "top guesses in order"
        assert len(s["ms"]["attention"]) == m["n_layers"]
        if i + 1 < len(steps):
            assert s["next"] == steps[i + 1]["token"], "next = the next token"

    sampled = sum(s["sampled"] for s in steps)
    print(f"PASS: {len(steps)} steps ({sampled} sampled), "
          f"{m['n_layers']} layers x {m['n_heads']} heads, "
          f"kv cache {steps[-1]['kv_cache_bytes'] // 1024} KB at the end")


if __name__ == "__main__":
    main()
