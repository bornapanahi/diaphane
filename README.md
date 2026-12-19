# Diaphane

**An LLM inference engine you can see through.**

Diaphane runs a small open language model, written from scratch in C++17 with
only the standard library. Its "glass box" mode shows what happens inside while
text is generated: attention heatmaps, the top next-word guesses, the KV cache
growing, and how long each step takes.

*Diaphane* means "transparent", from the Greek for "shows through".

> **Status:** Phase 0 (setup). The engine does not run a model yet.

<!-- Screenshot of the see-through view goes here (Phase 3). -->
<!-- Live browser demo link goes here (Phase 4). -->

## Quick start

```
git clone https://github.com/bornapanahi/diaphane
cmake -S diaphane -B diaphane/build
cmake --build diaphane/build --config Release
```

New to C++ on Windows? See [docs/SETUP-WINDOWS.md](docs/SETUP-WINDOWS.md).

## How it works

```
 text ──► tokenizer ──► token ids ──► transformer layers ──► next-word scores ──► sampler ──► text
                                       (attention + MLP)            │
                                              │                     │
                                              └──── glass box ◄─────┘
                                     (heatmaps, top guesses, cache, timings)
```

More detail arrives with each phase.

## Benchmarks

Coming in Phase 4 (int8, multithreading, comparison with llama.cpp).

## Roadmap

- [x] **Phase 0:** toolchain, CMake build, repo skeleton
- [ ] **Phase 1:** CPU engine: weight export, tokenizer, forward pass, generation (logits match the reference)
- [ ] **Phase 2:** sampling (temperature, top-p), KV cache, command-line chat
- [ ] **Phase 3:** glass box: trace hooks, attention / probability / timing views
- [ ] **Phase 4:** speed and demo: int8, threads, benchmarks, WebAssembly browser demo
- [ ] **Phase 5:** stretch: train a tiny model and run it on Diaphane

## Credits

Model credits will be listed here once models are added. Only permissively
licensed models are used.

## License

[MIT](LICENSE) © 2026 Borna Panahi
