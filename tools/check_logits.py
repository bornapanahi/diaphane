"""Check Diaphane against the Hugging Face reference.

Runs the Diaphane program on some prompts, runs the same tokens through the
Hugging Face model, and compares every logit. Also checks that Diaphane's
tokenizer gives the same ids as SentencePiece.

Usage:
    python tools/check_logits.py --exe build/diaphane \
        --model models/stories15M.bin --tokenizer models/tokenizer.bin \
        --hf nickypro/tinyllama-15M --sp tokenizer.model

Exits with code 0 only if everything matches.
"""

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
from sentencepiece import SentencePieceProcessor
from transformers import AutoModelForCausalLM

PROMPTS = [
    "Once upon a time",
    "Lily and Ben went to the park. They saw a big dog",
    "The little cat was sad because",
    "Héllo, wörld! 123 \u2603",  # accents, digits and a snowman (byte fallback)
    "  Two  spaces,\na new line, and tabs\tand emoji \U0001F600.",
]


def run_diaphane(exe, model, tokenizer, prompt):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "dump.bin")
        subprocess.run([exe, "-m", model, "-t", tokenizer, "-p", prompt,
                        "--dump", path], check=True, capture_output=True)
        with open(path, "rb") as f:
            T, V = np.frombuffer(f.read(8), dtype="<i4")
            ids = np.frombuffer(f.read(4 * T), dtype="<i4")
            logits = np.frombuffer(f.read(4 * T * V), dtype="<f4").reshape(T, V)
    return ids.tolist(), logits


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--exe", required=True, help="path to the diaphane program")
    p.add_argument("--model", required=True, help="Diaphane model .bin")
    p.add_argument("--tokenizer", required=True, help="Diaphane tokenizer .bin")
    p.add_argument("--hf", required=True, help="Hugging Face model name or folder")
    p.add_argument("--sp", required=True, help="SentencePiece tokenizer.model")
    p.add_argument("--tol", type=float, default=1e-4,
                   help="largest allowed difference in any logit")
    args = p.parse_args()

    sp = SentencePieceProcessor(model_file=args.sp)
    hf = AutoModelForCausalLM.from_pretrained(args.hf, dtype=torch.float32).eval()

    ok = True
    for prompt in PROMPTS:
        ids, ours = run_diaphane(args.exe, args.model, args.tokenizer, prompt)
        want_ids = [sp.bos_id()] + sp.encode(prompt)
        if ids != want_ids:
            print(f"TOKENIZER MISMATCH for {prompt!r}\n  ours: {ids}\n  want: {want_ids}")
            ok = False
            continue
        with torch.no_grad():
            ref = hf(torch.tensor([ids])).logits[0].numpy()
        diff = float(np.abs(ours - ref).max())
        same_top = bool((ours.argmax(-1) == ref.argmax(-1)).all())
        status = "ok" if diff <= args.tol and same_top else "FAIL"
        if status == "FAIL":
            ok = False
        print(f"{status:4}  {len(ids):3} tokens  max diff {diff:.2e}  "
              f"same top token: {same_top}  {prompt!r}")

    print("PASS: logits match the reference" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
