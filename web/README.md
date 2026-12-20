# Browser demo

The same C++ engine, compiled to WebAssembly, running in a web page. No
server does any work: the model runs on your own computer, inside the
browser.

| File | What it does |
|------|--------------|
| `../src/web_api.cpp` | four plain functions JavaScript can call: `dp_load`, `dp_info`, `dp_start`, `dp_next` |
| `worker.js` | runs the engine in a background thread so the page stays smooth |
| `app.js` | draws the glass box: top guesses, attention, timings, KV cache |
| `index.html`, `style.css` | the page |

The `pages` workflow builds everything and publishes it to GitHub Pages.

## Build it yourself

You need [Emscripten](https://emscripten.org/docs/getting_started/downloads.html).

```
emcmake cmake -S . -B build-web -DCMAKE_BUILD_TYPE=Release
cmake --build build-web --target diaphane_web
build/diaphane -m models/stories15M.bin -t models/tokenizer.bin --save-int8 models/stories15M-int8.bin
```

Then put `web/*`, `build-web/diaphane_web.js`, `build-web/diaphane_web.wasm`
and a `models/` folder with `stories15M-int8.bin` and `tokenizer.bin` in one
folder, run `python -m http.server` there, and open http://localhost:8000.
