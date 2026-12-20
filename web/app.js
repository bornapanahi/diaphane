// app.js: the glass box in the browser. The engine runs in worker.js; this
// file only draws what it reports. Data format: docs/TRACE-FORMAT.md.

const $ = (id) => document.getElementById(id);
const worker = new Worker("worker.js");

let info = null;     // model shape
let steps = [];      // steps[i] chose the token of spans[i]
let spans = [];      // the token elements in the text
let selected = -1;   // selected token index, -1 = follow the newest
let layer = 0;       // which layer to show
let head = -1;       // which head, -1 = average of all heads
let running = false;
let made = 0;
let wallMs = [];

// ---------- talking to the worker ----------

worker.onmessage = (ev) => {
  const m = ev.data;
  if (m.type === "progress") {
    const pct = m.total ? (100 * m.loaded) / m.total : 0;
    $("load-bar").style.width = pct.toFixed(1) + "%";
    $("load-text").textContent =
      `Loading the model… ${(m.loaded / 1e6).toFixed(1)} of ${(m.total / 1e6).toFixed(1)} MB`;
  } else if (m.type === "ready") {
    info = m.info;
    layer = info.n_layers - 1;
    $("loading").hidden = true;
    $("controls").hidden = false;
    showStats();
  } else if (m.type === "prompt") {
    $("main").hidden = false;
    m.data.steps.forEach((s, i) => addToken(s, m.data.pieces[i], true));
    redraw();
    worker.postMessage({ type: "next" });
  } else if (m.type === "token") {
    const d = m.data;
    addToken(d.step, d.done && !d.text ? "⏎" : d.text, false);
    wallMs.push(d.wallMs);
    made++;
    redraw();
    if (d.done || !running || made >= Number($("maxn").value)) {
      finish();
    } else {
      setTimeout(() => worker.postMessage({ type: "next" }), $("slow").checked ? 350 : 0);
    }
  } else if (m.type === "error") {
    finish();
    $("load-text").textContent = "Error: " + m.message;
    $("loading").hidden = false;
  }
};

worker.postMessage({ type: "load" });

$("go").onclick = () => {
  steps = [];
  spans = [];
  selected = -1;
  made = 0;
  wallMs = [];
  $("text").textContent = "";
  running = true;
  $("go").disabled = true;
  $("stop").disabled = false;
  worker.postMessage({
    type: "start",
    prompt: $("prompt").value,
    temp: Number($("temp").value),
    topP: Number($("topp").value),
    seed: Math.floor(Math.random() * 1e9),
  });
};
$("stop").onclick = () => { running = false; };
$("temp").oninput = () => { $("temp-out").textContent = $("temp").value; };
$("topp").oninput = () => { $("topp-out").textContent = $("topp").value; };

function finish() {
  running = false;
  $("go").disabled = false;
  $("stop").disabled = true;
  showStats();
}

function showStats() {
  const mb = (info.weight_bytes / 1e6).toFixed(0);
  let s = `${info.n_layers} layers, ${info.n_heads} heads, dim ${info.dim}, ${mb} MB of weights in memory`;
  if (wallMs.length) {
    const avg = wallMs.reduce((a, b) => a + b, 0) / wallMs.length;
    s = `${made} tokens, ${(1000 / avg).toFixed(0)} tokens/s · ` + s;
  }
  $("stats").textContent = s;
}

// ---------- the text ----------

// How likely the model thought the chosen token was.
function chosenProb(step) {
  const g = step.top.find((t) => t.id === step.next);
  return g ? g.prob : 0;
}

// 0 = red (unsure) ... 1 = green (sure)
function sureColor(p) {
  const hue = Math.round(120 * Math.min(1, p / 0.8));
  return `hsl(${hue} 80% 55%)`;
}

function addToken(step, text, isPrompt) {
  const i = spans.length;
  const el = document.createElement("span");
  el.className = "tok" + (isPrompt ? " prompt" : "");
  el.textContent = text;
  el.style.borderBottomColor = sureColor(chosenProb(step));
  el.title = `${(100 * chosenProb(step)).toFixed(1)}% sure`;
  el.onclick = () => { selected = selected === i ? -1 : i; redraw(); };
  $("text").appendChild(el);
  steps.push(step);
  spans.push(el);
}

// Attention of one step: one number per earlier position (0 = <s>).
function attentionOf(step, l, h) {
  const heads = step.attention[l];
  if (h >= 0) return heads[h];
  const out = new Array(heads[0].length).fill(0);
  for (const w of heads) w.forEach((v, s) => { out[s] += v / heads.length; });
  return out;
}

function current() {
  return selected >= 0 ? selected : steps.length - 1;
}

// ---------- drawing ----------

function redraw() {
  if (!steps.length) return;
  const i = current();
  const step = steps[i];
  drawText(i, step);
  drawGuesses(step);
  drawHeads(step);
  drawMap(i);
  drawTiming(i);
  drawKV(i);
  showStats();
}

function drawText(i, step) {
  const w = attentionOf(step, layer, head);
  // Position s (s >= 1) is the token of span s - 1. Position 0 is <s>.
  let max = 1e-9;
  for (let s = 1; s < w.length; s++) max = Math.max(max, w[s]);
  spans.forEach((el, j) => {
    el.classList.toggle("sel", j === i && selected >= 0);
    const v = j + 1 < w.length ? w[j + 1] / max : 0;
    el.style.background = v > 0.02 ? `rgba(126,224,255,${(0.55 * v).toFixed(3)})` : "";
  });
}

function label(text) {
  if (text === null || text === undefined) return "";
  return text.replace(/<0x0A>/g, "↵").replace(/^ /, "␣");
}

function drawGuesses(step) {
  const word = label(step.next_text);
  $("guess-for").textContent = `when it wrote “${word}” (${(100 * chosenProb(step)).toFixed(1)}%)`;
  const box = $("guesses");
  box.textContent = "";
  for (const g of step.top) {
    const row = document.createElement("div");
    row.className = "g" + (g.id === step.next ? " chosen" : "");
    const w = document.createElement("span");
    w.className = "w";
    w.textContent = label(g.text);
    const b = document.createElement("div");
    b.className = "b";
    const fill = document.createElement("div");
    fill.style.width = (100 * g.prob).toFixed(1) + "%";
    b.appendChild(fill);
    const p = document.createElement("span");
    p.className = "p";
    p.textContent = (100 * g.prob).toFixed(1) + "%";
    row.append(w, b, p);
    box.appendChild(row);
  }
}

// Size a canvas for sharp drawing on high-density screens.
function setup(canvas, cssW, cssH) {
  const dpr = window.devicePixelRatio || 1;
  canvas.style.width = cssW + "px";
  canvas.style.height = cssH + "px";
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

const headBox = { x0: 26, cell: 0, gap: 3, cw: 0 };

function drawHeads(step) {
  const c = $("heads");
  const W = c.parentElement.clientWidth - 28;
  const L = info.n_layers, H = info.n_heads;
  headBox.cw = (W - headBox.x0) / H;
  headBox.cell = Math.min(34, headBox.cw * 0.6);
  const ctx = setup(c, W, L * (headBox.cell + headBox.gap) + 16);
  ctx.font = "11px system-ui";
  for (let h = 0; h < H; h++) {
    ctx.fillStyle = "#8b949e";
    ctx.fillText("h" + (h + 1), headBox.x0 + h * headBox.cw, 11);
  }
  for (let l = 0; l < L; l++) {
    const y = 16 + l * (headBox.cell + headBox.gap);
    ctx.fillStyle = "#8b949e";
    ctx.fillText("L" + (l + 1), 0, y + headBox.cell / 2 + 4);
    for (let h = 0; h < H; h++) {
      const w = step.attention[l][h];
      const x = headBox.x0 + h * headBox.cw;
      const cw = headBox.cw - 4;
      // One thin column per position; brightness = attention.
      const n = w.length;
      for (let s = 0; s < n; s++) {
        const v = Math.sqrt(w[s]);
        ctx.fillStyle = `rgba(126,224,255,${v.toFixed(3)})`;
        ctx.fillRect(x + (s * cw) / n, y, Math.max(1, cw / n), headBox.cell);
      }
      const on = l === layer && (head === h || head === -1);
      ctx.strokeStyle = on ? (head === h ? "#ffffff" : "rgba(255,255,255,.45)") : "rgba(255,255,255,.12)";
      ctx.lineWidth = on && head === h ? 2 : 1;
      ctx.strokeRect(x + 0.5, y + 0.5, cw - 1, headBox.cell - 1);
    }
  }
  $("head-label").textContent =
    `Showing layer ${layer + 1}, ${head < 0 ? "average of all heads" : "head " + (head + 1)}. ` +
    "Each box: left = start of the text, right = this token.";
}

$("heads").onclick = (ev) => {
  const r = ev.target.getBoundingClientRect();
  const x = ev.clientX - r.left, y = ev.clientY - r.top - 16;
  const l = Math.floor(y / (headBox.cell + headBox.gap));
  const h = Math.floor((x - headBox.x0) / headBox.cw);
  if (l < 0 || l >= info.n_layers || h < 0 || h >= info.n_heads) return;
  head = l === layer && head === h ? -1 : h;  // click again: average
  layer = l;
  redraw();
};

function drawMap(cur) {
  const c = $("map");
  const n = steps.length;
  const cols = steps[n - 1].pos + 1;
  const px = Math.max(3, Math.min(10, Math.floor(1000 / cols)));
  const ctx = setup(c, cols * px, n * px);
  for (let r = 0; r < n; r++) {
    const w = attentionOf(steps[r], layer, head);
    for (let s = 0; s < w.length; s++) {
      ctx.fillStyle = `rgba(126,224,255,${Math.sqrt(w[s]).toFixed(3)})`;
      ctx.fillRect(s * px, r * px, px, px);
    }
  }
  ctx.strokeStyle = "#ffffff";
  ctx.strokeRect(0.5, cur * px + 0.5, cols * px - 1, px - 1);
  $("map-label").textContent = `layer ${layer + 1}, ${head < 0 ? "all heads" : "head " + (head + 1)}`;
}

function sum(a) { return a.reduce((x, y) => x + y, 0); }

function drawTiming(cur) {
  const c = $("timing");
  const W = c.parentElement.clientWidth - 28, Hc = 150;
  const ctx = setup(c, W, Hc);
  const parts = steps.map((s) => [sum(s.ms.attention), sum(s.ms.ffn), s.ms.output]);
  const max = Math.max(...parts.map(sum), 1e-6);
  const bw = W / Math.max(steps.length, 40);
  const colors = ["#7ee0ff", "#c49bff", "#ffb86b"];
  parts.forEach((p, i) => {
    let y = Hc;
    p.forEach((v, k) => {
      const h = (v / max) * (Hc - 4);
      ctx.fillStyle = colors[k];
      ctx.globalAlpha = i === cur ? 1 : 0.55;
      ctx.fillRect(i * bw, y - h, Math.max(1, bw - 1), h);
      y -= h;
    });
  });
  ctx.globalAlpha = 1;
  const t = steps[cur].ms;
  $("time-total").textContent =
    `${t.total.toFixed(2)} ms for this token: attention ${sum(t.attention).toFixed(2)}, ` +
    `feed-forward ${sum(t.ffn).toFixed(2)}, output ${t.output.toFixed(2)}`;
}

function drawKV(cur) {
  const c = $("kv");
  const W = c.parentElement.clientWidth - 28, Hc = 150;
  const ctx = setup(c, W, Hc);
  const full = (info.max_seq_len * info.n_layers * 2 * (info.dim / info.n_heads) * info.n_kv_heads * 4);
  const x = (i) => (i / Math.max(info.max_seq_len - 1, 1)) * W;
  const y = (b) => Hc - 4 - (b / full) * (Hc - 8);
  ctx.strokeStyle = "rgba(255,255,255,.15)";
  ctx.strokeRect(0.5, 0.5, W - 1, Hc - 1);
  ctx.strokeStyle = "#7ee0ff";
  ctx.lineWidth = 2;
  ctx.beginPath();
  steps.forEach((s, i) => (i ? ctx.lineTo(x(s.pos), y(s.kv_cache_bytes)) : ctx.moveTo(x(s.pos), y(s.kv_cache_bytes))));
  ctx.stroke();
  const s = steps[cur];
  ctx.fillStyle = "#ffffff";
  ctx.beginPath();
  ctx.arc(x(s.pos), y(s.kv_cache_bytes), 4, 0, 7);
  ctx.fill();
  $("kv-now").textContent =
    `${(s.kv_cache_bytes / 1024).toFixed(0)} KB after ${s.pos + 1} tokens (full at ${info.max_seq_len}: ${(full / 1024).toFixed(0)} KB)`;
}

window.addEventListener("resize", redraw);
