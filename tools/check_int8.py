"""Check that int8 weights barely change what the model predicts.

Runs Diaphane on some prompts twice, with float32 weights and with --int8,
and compares the logits at every position:
  - top-1 agreement: how often both pick the same most likely next token
  - the biggest logit difference

Usage:
    python tools/check_int8.py --exe build/diaphane \
        --model models/stories15M.bin --tokenizer models/tokenizer.bin

Exits with code 0 only if the top-1 agreement is at least --min-agree.
"""

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

PROMPTS = [
    "Once upon a time",
    "Lily and Ben went to the park. They saw a big dog",
    "The little cat was sad because",
    "One day, a boy named Tim found a shiny red ball in the garden. He",
    "The sun was hot, so the children went to the lake to swim and play",
]


def dump(exe, model, tokenizer, prompt, extra):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "dump.bin")
        subprocess.run([exe, "-m", model, "-t", tokenizer, "-p", prompt,
                        "--dump", path, *extra], check=True, capture_output=True)
        with open(path, "rb") as f:
            T, V = np.frombuffer(f.read(8), dtype="<i4")
            f.read(4 * T)  # skip the token ids
            return np.frombuffer(f.read(4 * T * V), dtype="<f4").reshape(T, V)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--exe", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--int8-model", help="an int8 file (from --save-int8) to "
                   "compare instead of --int8")
    p.add_argument("--min-agree", type=float, default=0.9)
    a = p.parse_args()

    same = total = 0
    worst = 0.0
    for prompt in PROMPTS:
        f32 = dump(a.exe, a.model, a.tokenizer, prompt, [])
        if a.int8_model:
            i8 = dump(a.exe, a.int8_model, a.tokenizer, prompt, [])
        else:
            i8 = dump(a.exe, a.model, a.tokenizer, prompt, ["--int8"])
        same += int((f32.argmax(1) == i8.argmax(1)).sum())
        total += f32.shape[0]
        worst = max(worst, float(np.abs(f32 - i8).max()))

    agree = same / total
    print(f"top-1 agreement: {same}/{total} = {agree:.1%}")
    print(f"biggest logit difference: {worst:.4f}")
    if agree < a.min_agree:
        print(f"FAIL: agreement below {a.min_agree:.0%}")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
