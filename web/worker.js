// worker.js: runs the engine (WebAssembly) off the main thread, so the page
// stays smooth while the model thinks.
//
// Messages in:   {type: "load"} | {type: "start", prompt, temp, topP, seed}
//                | {type: "next"}
// Messages out:  {type: "progress", loaded, total} | {type: "ready", info}
//                | {type: "prompt", data} | {type: "token", data}
//                | {type: "error", message}

importScripts("diaphane_web.js");

const MODEL_URL = "models/stories15M-int8.bin";
const TOKENIZER_URL = "models/tokenizer.bin";

let M = null;  // the WebAssembly module

// Download a file and report progress as it arrives.
async function download(url, onBytes) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`could not download ${url} (${res.status})`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    onBytes(loaded, total);
  }
  const out = new Uint8Array(loaded);
  let at = 0;
  for (const c of chunks) { out.set(c, at); at += c.length; }
  return out;
}

function call(name, types, args) {
  return M.ccall(name, "string", types, args);
}

onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.type === "load") {
      M = await createDiaphane();
      const tok = await download(TOKENIZER_URL, () => {});
      const model = await download(MODEL_URL, (loaded, total) =>
        postMessage({ type: "progress", loaded, total }));
      M.FS.writeFile("/tokenizer.bin", tok);
      M.FS.writeFile("/model.bin", model);
      const err = call("dp_load", ["string", "string"], ["/model.bin", "/tokenizer.bin"]);
      if (err) throw new Error(err);
      M.FS.unlink("/model.bin");  // the engine has its own copy now
      postMessage({ type: "ready", info: JSON.parse(call("dp_info", [], [])) });
    } else if (msg.type === "start") {
      const data = JSON.parse(call("dp_start", ["string", "number", "number", "number"],
                                   [msg.prompt, msg.temp, msg.topP, msg.seed]));
      if (data.error) throw new Error(data.error);
      postMessage({ type: "prompt", data });
    } else if (msg.type === "next") {
      const t0 = performance.now();
      const data = JSON.parse(call("dp_next", [], []));
      if (data.error) throw new Error(data.error);
      data.wallMs = performance.now() - t0;
      postMessage({ type: "token", data });
    }
  } catch (e) {
    postMessage({ type: "error", message: String(e.message || e) });
  }
};
