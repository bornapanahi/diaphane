# Diaphane

**An LLM inference engine you can see through.**

Diaphane runs a small open language model, written from scratch in C++17 with
only the standard library. Its "glass box" mode shows what happens inside while
text is generated: attention heatmaps, the top next-word guesses, the KV cache
growing, and how long each step takes.

*Diaphane* means "transparent", from the Greek for "shows through".

**[▶ Try the live demo in your browser](https://bornapanahi.github.io/diaphane/)**: the
engine compiled to WebAssembly, running on your own device. No server.

> **Status:** Phase 4 done. Diaphane runs a 15M-parameter story model on the
> CPU, every output score matches the Hugging Face reference to within
> 0.00007, it samples with temperature and top-p, keeps a KV cache, you can
> chat with it in the terminal, `--glass` shows what happens inside, int8
> weights and all CPU cores make it fast, and it runs in the browser.

![The glass box view: top guesses, attention and timings for each new token](docs/glass-box.png)

## Quick start

```
git clone https://github.com/bornapanahi/diaphane && cd diaphane
cmake -S . -B build && cmake --build build --config Release
pip install -r tools/requirements.txt && python tools/setup_model.py
```

Then run it (on Windows the program is `build\Release\diaphane.exe`):

```
build/diaphane -m models/stories15M.bin -t models/tokenizer.bin -p "Once upon a time"
build/diaphane -m models/stories15M.bin -t models/tokenizer.bin --chat
```

Useful options:

| Option | What it does |
|--------|--------------|
| `--temp 0.8` | temperature: lower = safer, higher = wilder, `0` = always the top word |
| `--top-p 0.9` | only pick from the top words whose chances add up to 90% |
| `--seed 42` | same seed, same story |
| `-n 256` | most new tokens per answer |
| `--chat` | type a line, the model continues it; `/reset` and `/quit` |
| `--glass` | see inside: top guesses, attention, KV cache and time for every token |
| `--trace out.json` | save every step of the glass box as JSON ([format](docs/TRACE-FORMAT.md)) |
| `--layer 3` | which layer's attention the glass box shows (default: the last) |
| `--int8` | int8 weights: 4x less memory, several times faster |
| `--threads 4` | CPU threads (default: one per core) |
| `--save-int8 out.bin` | save a small int8 copy of the model (61 MB → 17 MB) |

New to C++ on Windows? See [docs/SETUP-WINDOWS.md](docs/SETUP-WINDOWS.md).

## How it works

```
 text ──► tokenizer ──► token ids ──► transformer layers ──► next-word scores ──► sampler ──► text
                                       (attention + MLP)            │
                                              │                     │
                                              └──── glass box ◄─────┘
                                     (heatmaps, top guesses, cache, timings)
```

Each layer adds two things to every token's vector:

1. **Attention**: the token looks back at earlier tokens and borrows from the
   ones that matter. RoPE rotates queries and keys so position is known.
2. **Feed-forward (SwiGLU)**: the token "thinks" on its own.

Both start with RMSNorm, and almost all the work is matrix multiplication.

**KV cache.** A token's key and value never change once computed, because
tokens only look back. So Diaphane stores them, and each new token runs alone
through the model instead of redoing the whole text. Greedy output is
identical with and without the cache (CI checks this), and about 40 times
faster: 88 tokens/s instead of 2 on a GitHub Actions CPU, for 120 tokens.

**Glass box.** `forward_step` takes an optional pointer to a `StepTrace`.
When it is set, the engine records where every attention head looked and
how long each block took. When it is null (the normal case), nothing is
recorded and no clock is read. CI checks that tracing never changes the text.
`--glass` turns the trace into a card per token plus an attention heatmap;
`--trace` saves it as JSON for the browser demo.

```
build/diaphane -m models/stories15M.bin -t models/tokenizer.bin -p "Lily and Ben went to the park. Lily" -n 12 --temp 0 --glass
```

**int8.** Each row of a weight matrix is cut into groups of 32 numbers.
A group keeps one float scale and 32 whole numbers from -127 to 127
(`real ≈ int8 × scale`). The input vector is rounded the same way, so the
inner loop of matmul adds up whole numbers, which the CPU does much faster.
On the real model, int8 picks the same top token as float32 every time in
CI's check (`tools/check_int8.py`).

**Threads.** The rows of a matmul, and the heads of attention, don't depend
on each other, so a small thread pool (`std::thread`) splits them across the
CPU cores. The threads start once and wait for work, because starting a
thread costs more than a small matmul. CI checks that 1 thread and all
threads give the same text.

**Browser demo.** The same C++ code, compiled to WebAssembly with
Emscripten. `src/web_api.cpp` exposes four functions; the page
([web/](web/)) draws the glass box live: text shaded by attention, top 10
guesses, every layer × head, an attention map, time per step and the KV
cache.

**Sampling.** The model gives a score per word. Temperature reshapes the
scores, softmax turns them into chances, top-p drops the unlikely tail, and a
seeded random number picks one.

| File | What it does |
|------|--------------|
| `src/ops.cpp` | matmul, RMSNorm, softmax, SiLU, RoPE |
| `src/quant.cpp` | int8 quantization and int8 matmul |
| `src/threads.cpp` | thread pool and `parallel_for` |
| `src/model.cpp` | loads the weights file |
| `src/tokenizer.cpp` | text to token ids and back (BPE) |
| `src/transformer.cpp` | the forward pass: attention + feed-forward |
| `src/kv_cache.h` | stores keys and values of past tokens |
| `src/sampler.cpp` | temperature and top-p sampling |
| `src/trace.h` | what the glass box records in each step |
| `src/glassbox.cpp` | glass box views (cards, heatmap, timings) and JSON export |
| `src/main.cpp` | command line, generation and chat |
| `src/web_api.cpp` | the engine as plain functions for the browser |
| `web/` | the browser demo page |
| `tools/*.py` | export weights, check against Hugging Face, benchmark |

Written from scratch in C++17 with only the standard library. Python is used
only to export weights and to check results.

### Correctness check

`tools/check_logits.py` runs the same tokens through Diaphane and the Hugging
Face model and compares every logit (computed through the KV cache). CI runs
it on every pull request, and also checks that greedy text is the same with
`--no-cache`, that `--trace` changes nothing, and that the JSON trace is
valid (`tools/check_trace.py`).

## Benchmarks

Generation speed (new tokens per second, batch size 1) for stories15M on a
GitHub Actions runner (Intel Xeon 6975P-C, 4 threads), measured by
[`tools/benchmark.py`](tools/benchmark.py) in the
[benchmark workflow](.github/workflows/benchmark.yml). Both engines are
built for that CPU. [llama.cpp](https://github.com/ggml-org/llama.cpp)
(release b13538) is the yardstick, not a part of Diaphane.

| Weights | Threads | Diaphane (tok/s) | llama.cpp (tok/s) | Diaphane / llama.cpp |
|---|---:|---:|---:|---:|
| float32 | 1 | 146 | 443 | 33% |
| int8 (Q8_0) | 1 | 578 | 1372 | 42% |
| float32 | 4 | 298 | 819 | 36% |
| int8 (Q8_0) | 4 | 901 | 2227 | 40% |

From the start of Phase 4 (float32, 1 thread, 82 tokens/s) to int8 on 4
threads, Diaphane got about 11x faster.

llama.cpp has years of hand-tuned SIMD code. Diaphane is plain C++ loops
that the compiler vectorizes, so being within a few times of it is the goal
here, not beating it.

## Roadmap

- [x] **Phase 0:** toolchain, CMake build, repo skeleton
- [x] **Phase 1:** CPU engine: weight export, tokenizer, forward pass, generation (logits match the reference)
- [x] **Phase 2:** sampling (temperature, top-p), KV cache, command-line chat
- [x] **Phase 3:** glass box: trace hooks, attention / probability / timing views
- [x] **Phase 4:** speed and demo: int8, threads, benchmarks, WebAssembly browser demo
- [ ] **Phase 5:** stretch: train a tiny model and run it on Diaphane

## Credits

- **stories15M** by Andrej Karpathy, trained on TinyStories
  ([llama2.c](https://github.com/karpathy/llama2.c), MIT license). Diaphane
  loads the Hugging Face copy
  [nickypro/tinyllama-15M](https://huggingface.co/nickypro/tinyllama-15M).
- **llama.cpp** (MIT license) is built only inside the benchmark workflow,
  to compare speed. No llama.cpp code is in Diaphane.
- **Tokenizer**: the 32,000-token SentencePiece tokenizer shipped with llama2.c.
- **TinyStories** dataset by Ronen Eldan and Yuanzhi Li.

## License

[MIT](LICENSE) © 2026 Borna Panahi
