"use strict";
// Static (GitHub Pages) version of app.py: downloads models/field_model.p, slices the two ONNX models and the
// Mahalanobis gate arrays out of it (offsets in web/model.json, written by scripts/export_web.py), and runs
// the same two-stage pipeline as field_model.predict() in the browser with onnxruntime-web.

const ORT_VERSION = "1.23.2";
ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
ort.env.logLevel = "error";

const COLORS = { human: "rgb(230,57,70)", animal: "rgb(255,183,3)" };
const $ = (id) => document.getElementById(id);
let M, gateSess, detSess, gateMean, gatePrecision;

async function fetchBytes(url, total, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const reader = res.body.getReader(), chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length; onProgress(got, total);
  }
  const buf = new Uint8Array(got);
  let at = 0;
  for (const c of chunks) { buf.set(c, at); at += c.length; }
  return buf;
}

async function loadModel() {
  M = await (await fetch("web/model.json")).json();
  renderSidebar();
  const raw = await fetchBytes(M.p_file, M.p_size, (got, total) => {
    $("progress-bar").style.width = `${Math.min(100, (100 * got) / total).toFixed(1)}%`;
    $("load-text").textContent = `Loading field_model.p … ${(got / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB`;
  });
  if (raw.length !== M.p_size) throw new Error(`field_model.p is ${raw.length} bytes but web/model.json expects ${M.p_size}; rerun scripts/export_web.py`);
  const part = (k) => raw.slice(M.parts[k].offset, M.parts[k].offset + M.parts[k].length);
  gateMean = new Float32Array(part("gate_mean").buffer);
  gatePrecision = new Float32Array(part("gate_precision").buffer);
  $("load-text").textContent = "Starting ONNX Runtime …";
  const opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
  gateSess = await ort.InferenceSession.create(part("gate_onnx"), opts);
  detSess = await ort.InferenceSession.create(part("detector_onnx"), opts);
}

function table(el, rows, key, cols) {
  const fmt = (v) => (typeof v === "number" ? String(Math.round(v * 1000) / 1000) : v);
  el.innerHTML = `<tr><th>${key}</th>${cols.map((c) => `<th>${c}</th>`).join("")}</tr>` +
    rows.map((r) => `<tr><td>${r[key]}</td>${cols.map((c) => `<td>${fmt(r[c])}</td>`).join("")}</tr>`).join("");
}

function renderSidebar() {
  $("model-gate").innerHTML = `Gate: <b>${M.gate.method}</b> on MobileNetV3-Large embeddings`;
  $("model-det").innerHTML = `Detector: <b>${M.detector.name}</b> at confidence ${M.detector.conf}`;
  table($("bench-det"), M.benchmarks.detector, "model", ["mAP50", "mAP50-95", "count exact", "empty-field acc", "CPU ms/img"]);
  table($("bench-gate"), M.benchmarks.gate, "method", ["in-domain pass", "off-topic reject", "AUROC"]);
  $("trained").textContent = `Trained ${M.created}`;
  const sel = $("sample"), gallery = $("gallery");
  for (const { file, label } of M.samples) {
    sel.add(new Option(label, file));
    const b = document.createElement("button");
    b.type = "button"; b.className = "thumb"; b.dataset.file = file; b.disabled = true;
    b.innerHTML = `<img src="samples/${file}" alt="" loading="lazy"><span>${label}</span>`;
    gallery.append(b);
  }
}

// PIL Image.resize(..., BILINEAR): separable triangle filter widened by the downscale factor (antialiased).
function filterWeights(inSize, outSize) {
  const scale = inSize / outSize, support = Math.max(scale, 1), out = [];
  for (let i = 0; i < outSize; i++) {
    const center = (i + 0.5) * scale;
    const lo = Math.max(0, Math.floor(center - support + 0.5)), hi = Math.min(inSize, Math.floor(center + support + 0.5));
    const w = [];
    let sum = 0;
    for (let j = lo; j < hi; j++) {
      const t = Math.abs((j - center + 0.5) / support), v = t < 1 ? 1 - t : 0;
      w.push(v); sum += v;
    }
    out.push([lo, w.map((v) => v / sum)]);
  }
  return out;
}

function resize(rgba, w, h, nw, nh) {
  const wx = filterWeights(w, nw), wy = filterWeights(h, nh);
  const tmp = new Uint8ClampedArray(nw * h * 3), out = new Uint8ClampedArray(nw * nh * 3);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < nw; x++) {
      const [lo, ws] = wx[x];
      let r = 0, g = 0, b = 0;
      for (let k = 0; k < ws.length; k++) {
        const p = (y * w + lo + k) * 4;
        r += rgba[p] * ws[k]; g += rgba[p + 1] * ws[k]; b += rgba[p + 2] * ws[k];
      }
      const q = (y * nw + x) * 3;
      tmp[q] = r; tmp[q + 1] = g; tmp[q + 2] = b;
    }
  }
  for (let y = 0; y < nh; y++) {
    const [lo, ws] = wy[y];
    for (let x = 0; x < nw; x++) {
      let r = 0, g = 0, b = 0;
      for (let k = 0; k < ws.length; k++) {
        const p = ((lo + k) * nw + x) * 3;
        r += tmp[p] * ws[k]; g += tmp[p + 1] * ws[k]; b += tmp[p + 2] * ws[k];
      }
      const q = (y * nw + x) * 3;
      out[q] = r; out[q + 1] = g; out[q + 2] = b;
    }
  }
  return out;
}

const pyRound = (v) => { const f = Math.floor(v), d = v - f; return d > 0.5 || (d === 0.5 && f % 2) ? f + 1 : f; };

function mahalanobis(emb) {
  const n = gateMean.length, d = new Float64Array(n);
  let norm = 0;
  for (let i = 0; i < n; i++) norm += emb[i] * emb[i];
  norm = Math.sqrt(norm) + 1e-8;
  for (let i = 0; i < n; i++) d[i] = emb[i] / norm - gateMean[i];
  let s = 0;
  for (let i = 0; i < n; i++) {
    let row = 0;
    for (let j = 0, off = i * n; j < n; j++) row += gatePrecision[off + j] * d[j];
    s += d[i] * row;
  }
  return Math.sqrt(Math.max(s, 0));
}

function nms(boxes, iou) {
  const order = boxes.map((_, i) => i).sort((a, b) => boxes[b].conf - boxes[a].conf), keep = [];
  const area = (b) => (b.x2 - b.x1) * (b.y2 - b.y1);
  const off = (b) => b.cls * 4096;  // per-class NMS, as in field_model.py
  while (order.length) {
    const i = order.shift(), a = boxes[i];
    keep.push(i);
    for (let k = order.length - 1; k >= 0; k--) {
      const b = boxes[order[k]], oa = off(a), ob = off(b);
      const iw = Math.max(0, Math.min(a.x2 + oa, b.x2 + ob) - Math.max(a.x1 + oa, b.x1 + ob));
      const ih = Math.max(0, Math.min(a.y2 + oa, b.y2 + ob) - Math.max(a.y1 + oa, b.y1 + ob));
      const inter = iw * ih;
      if (inter / (area(a) + area(b) - inter + 1e-9) >= iou) order.splice(k, 1);
    }
  }
  return keep;
}

async function predict(rgba, w, h) {
  const g = M.gate, d = M.detector, s = g.input_size;
  const small = resize(rgba, w, h, s, s), x = new Float32Array(3 * s * s);
  for (let i = 0; i < s * s; i++)
    for (let c = 0; c < 3; c++) x[c * s * s + i] = (small[i * 3 + c] / 255 - g.norm_mean[c]) / g.norm_std[c];
  const emb = (await gateSess.run({ [gateSess.inputNames[0]]: new ort.Tensor("float32", x, [1, 3, s, s]) }))[gateSess.outputNames[0]].data;
  const score = mahalanobis(emb);
  if (score > g.threshold) return { status: "off_topic", score, counts: {}, boxes: [] };

  const S = d.imgsz, r = Math.min(S / w, S / h), nw = pyRound(w * r), nh = pyRound(h * r);
  const px = Math.floor((S - nw) / 2), py = Math.floor((S - nh) / 2);
  const fit = resize(rgba, w, h, nw, nh), t = new Float32Array(3 * S * S).fill(114 / 255);
  for (let y = 0; y < nh; y++)
    for (let xx = 0; xx < nw; xx++)
      for (let c = 0; c < 3; c++) t[c * S * S + (py + y) * S + px + xx] = fit[(y * nw + xx) * 3 + c] / 255;
  const out = (await detSess.run({ [detSess.inputNames[0]]: new ort.Tensor("float32", t, [1, 3, S, S]) }))[detSess.outputNames[0]];
  const [, rows, N] = out.dims, o = out.data, cand = [];
  for (let i = 0; i < N; i++) {
    let cls = 0, conf = o[4 * N + i];
    for (let c = 1; c < rows - 4; c++) if (o[(4 + c) * N + i] > conf) { conf = o[(4 + c) * N + i]; cls = c; }
    if (conf < d.conf) continue;
    const cx = o[i], cy = o[N + i], bw = o[2 * N + i], bh = o[3 * N + i];
    cand.push({ cls, conf, x1: cx - bw / 2, y1: cy - bh / 2, x2: cx + bw / 2, y2: cy + bh / 2 });
  }
  const keep = nms(cand, d.iou), counts = {};
  for (const name of Object.values(M.class_names)) counts[name] = 0;
  const boxes = keep.map((i) => {
    const b = cand[i], label = M.class_names[b.cls];
    counts[label]++;
    return { label, conf: b.conf, box: [(b.x1 - px) / r, (b.y1 - py) / r, (b.x2 - px) / r, (b.y2 - py) / r] };
  });
  return { status: boxes.length ? "detected" : "empty_field", score, counts, boxes };
}

async function decode(blob) {
  const img = new Image(), url = URL.createObjectURL(blob);
  try { img.src = url; await img.decode(); } finally { URL.revokeObjectURL(url); }
  return img;
}

async function run(blob) {
  const result = $("result"), alert = $("alert");
  try {
    const img = await decode(blob), w = img.naturalWidth, h = img.naturalHeight;
    const canvas = $("canvas"), ctx = canvas.getContext("2d", { willReadFrequently: true });
    canvas.width = w; canvas.height = h;
    ctx.drawImage(img, 0, 0);
    const rgba = ctx.getImageData(0, 0, w, h).data, t0 = performance.now();
    const res = await predict(rgba, w, h), ms = performance.now() - t0;
    const lw = Math.max(2, Math.floor(w / 300)), fs = Math.max(12, Math.round(w / 60));
    ctx.font = `600 ${fs}px "Source Sans 3", sans-serif`;
    for (const { label, conf, box: [x1, y1, x2, y2] } of res.boxes) {
      ctx.strokeStyle = ctx.fillStyle = COLORS[label]; ctx.lineWidth = lw;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.fillText(`${label} ${conf.toFixed(2)}`, x1 + 2, Math.max(fs, y1 - 4));
    }
    const msg = {
      off_topic: ["error", "<b>Off-topic:</b> this doesn't look like a low-altitude drone view, so nothing was counted."],
      empty_field: ["success", "<b>Empty field:</b> no humans or animals found."],
      detected: ["warning", "<b>Detected</b> entities in the field."],
    }[res.status];
    alert.className = `alert ${msg[0]}`; alert.innerHTML = msg[1]; alert.dataset.status = res.status;
    $("metrics").hidden = res.status === "off_topic";
    $("humans").textContent = res.counts.human ?? ""; $("animals").textContent = res.counts.animal ?? "";
    $("score").textContent = `Gate distance ${res.score.toFixed(1)} (threshold ${M.gate.threshold.toFixed(1)}; higher means less like the drone training photos). Ran in your browser in ${Math.round(ms)} ms.`;
    $("score").dataset.score = res.score;
  } catch (e) {
    alert.className = "alert error"; alert.textContent = `Couldn't process this image: ${e.message}`; alert.dataset.status = "error";
    $("metrics").hidden = true; $("score").textContent = "";
  }
  result.hidden = false;
}

function wireUp() {
  const file = $("file"), sel = $("sample"), drop = $("drop");
  const useFile = (f) => { if (!f) return; sel.value = ""; $("file-name").textContent = f.name; run(f); };
  file.addEventListener("change", () => useFile(file.files[0]));
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); if (!file.disabled) useFile(e.dataTransfer.files[0]); });
  const thumbs = [...document.querySelectorAll(".thumb")];
  sel.addEventListener("change", async () => {
    file.value = ""; $("file-name").textContent = "JPG, PNG, WEBP · runs in your browser, nothing is uploaded";
    for (const t of thumbs) t.classList.toggle("active", t.dataset.file === sel.value);
    if (!sel.value) { $("result").hidden = true; return; }
    run(await (await fetch(`samples/${sel.value}`)).blob());
  });
  for (const t of thumbs) {
    t.disabled = false;
    t.addEventListener("click", () => { sel.value = t.dataset.file; sel.dispatchEvent(new Event("change")); $("result").scrollIntoView({ behavior: "smooth", block: "nearest" }); });
  }
  file.disabled = sel.disabled = false;
  const wanted = new URLSearchParams(location.search).get("sample");
  if (wanted && M.samples.some((s) => s.file === `${wanted}.jpg`)) { sel.value = `${wanted}.jpg`; sel.dispatchEvent(new Event("change")); }
}

loadModel()
  .then(() => { $("loading").hidden = true; wireUp(); })
  .catch((e) => { $("load-text").textContent = `Couldn't load the model: ${e.message}`; $("load-text").style.color = "#7d353b"; });
