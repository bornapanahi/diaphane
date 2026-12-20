"""Benchmark Diaphane against llama.cpp on the same model and machine.

Measures generation speed (new tokens per second, batch size 1) for
float32 and int8 weights, on 1 thread and on all threads. llama.cpp is
only used here, as an outside yardstick. It is never part of the engine.

Usage:
    python tools/benchmark.py --exe build/diaphane \
        --model models/stories15M.bin --tokenizer models/tokenizer.bin \
        [--llama-bench llama.cpp/build/bin/llama-bench \
         --gguf-f32 s15-f32.gguf --gguf-q8 s15-q8_0.gguf] \
        [--out benchmark.md]
"""

import argparse
import json
import os
import re
import statistics
import subprocess

N_TOKENS = 128
REPEATS = 5


def diaphane_speed(exe, model, tokenizer, threads, int8):
    """Median tokens/s over REPEATS runs."""
    cmd = [exe, "-m", model, "-t", tokenizer, "-n", str(N_TOKENS), "--temp",
           "0", "--ignore-eos", "--threads", str(threads)]
    if int8:
        cmd.append("--int8")
    speeds = []
    for _ in range(REPEATS):
        out = subprocess.run(cmd, check=True, capture_output=True, text=True,
                             errors="replace")  # random bytes are fine
        speeds.append(float(re.search(r"([\d.]+) tokens/s", out.stdout).group(1)))
    return statistics.median(speeds)


def llama_speed(bench, gguf, threads):
    """llama-bench: generate N_TOKENS tokens, no prompt, REPEATS times."""
    out = subprocess.run([bench, "-m", gguf, "-p", "0", "-n", str(N_TOKENS),
                          "-t", str(threads), "-r", str(REPEATS), "-o", "json"],
                         check=True, capture_output=True, text=True)
    return json.loads(out.stdout)[0]["avg_ts"]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--exe", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--llama-bench")
    p.add_argument("--gguf-f32")
    p.add_argument("--gguf-q8")
    p.add_argument("--threads", type=int, default=os.cpu_count())
    p.add_argument("--out")
    a = p.parse_args()

    rows = []
    for t in (1, a.threads):
        for label, int8, gguf in (("float32", False, a.gguf_f32),
                                  ("int8 (Q8_0)", True, a.gguf_q8)):
            ours = diaphane_speed(a.exe, a.model, a.tokenizer, t, int8)
            theirs = llama_speed(a.llama_bench, gguf, t) if a.llama_bench else None
            rows.append((label, t, ours, theirs))
            print(rows[-1], flush=True)

    lines = ["| Weights | Threads | Diaphane (tok/s) | llama.cpp (tok/s) | Diaphane / llama.cpp |",
             "|---|---:|---:|---:|---:|"]
    for label, t, ours, theirs in rows:
        if theirs:
            lines.append(f"| {label} | {t} | {ours:.0f} | {theirs:.0f} | {ours / theirs:.0%} |")
        else:
            lines.append(f"| {label} | {t} | {ours:.0f} | - | - |")
    table = "\n".join(lines)
    print(table)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(table + "\n")


if __name__ == "__main__":
    main()
