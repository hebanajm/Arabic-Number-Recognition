import { createModel, segmentNumber, preprocessDigitCrop, toArabicIndic } from './engine.js';

const AR = ['٠','١','٢','٣','٤','٥','٦','٧','٨','٩'];
const $ = s => document.querySelector(s);

/* ------------------------------------------------------------ the model */
let model = null;
const statusEl = $('#status');
const setStatus = t => { statusEl.textContent = t; };

const modelReady = (async () => {
  const [meta, bin] = await Promise.all([
    fetch('model.json').then(r => r.json()),
    fetch('model.bin').then(r => r.arrayBuffer()),
  ]);
  model = createModel(meta, bin);
  setStatus('ready — draw or upload');
  return model;
})().catch(e => { setStatus('model failed to load'); console.error(e); });

/* -------------------------------------------------------------- drawing */
const pad = $('#pad');
const ctx = pad.getContext('2d');
const DPR = Math.min(window.devicePixelRatio || 1, 2);
pad.width = 420 * DPR; pad.height = 420 * DPR;
ctx.scale(DPR, DPR);

let strokes = [], current = null, drawing = false;
function blankPad() {
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, 420, 420);
}
function redraw() {
  blankPad();
  ctx.lineCap = 'round'; ctx.lineJoin = 'round'; ctx.strokeStyle = '#16120d';
  for (const s of strokes) {
    ctx.lineWidth = s.size;
    ctx.beginPath();
    s.pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
    if (s.pts.length === 1) ctx.lineTo(s.pts[0][0] + .1, s.pts[0][1]);
    ctx.stroke();
  }
  $('#padHint').classList.toggle('is-hidden', strokes.length > 0);
}
blankPad();

function pos(e) {
  const r = pad.getBoundingClientRect();
  const t = e.touches ? e.touches[0] : e;
  return [(t.clientX - r.left) * (420 / r.width), (t.clientY - r.top) * (420 / r.height)];
}
function start(e) {
  e.preventDefault(); drawing = true;
  current = { size: +$('#brush').value, pts: [pos(e)] };
  strokes.push(current); redraw();
}
function move(e) {
  if (!drawing) return;
  e.preventDefault();
  current.pts.push(pos(e)); redraw();
}
function end() { drawing = false; current = null; }

pad.addEventListener('mousedown', start);
pad.addEventListener('mousemove', move);
window.addEventListener('mouseup', end);
pad.addEventListener('touchstart', start, { passive: false });
pad.addEventListener('touchmove', move, { passive: false });
pad.addEventListener('touchend', end);
$('#clearBtn').addEventListener('click', () => { strokes = []; redraw(); reset(); });
$('#undoBtn').addEventListener('click', () => { strokes.pop(); redraw(); });
$('#readBtn').addEventListener('click', () => {
  if (!strokes.length) { setStatus('nothing drawn yet — write a digit first'); return; }
  const img = ctx.getImageData(0, 0, pad.width, pad.height);
  // The pad holds one number the visitor drew, so a single glyph may fill most
  // of the canvas; the photo path keeps the stricter cap.
  runRead(grayFrom(img.data, img.width, img.height), img.width, img.height,
    { minWRatio: 0.045, maxAreaRatio: 0.75, singleRow: true, dotFloorRatio: 0.0015, source: 'pad' });
});

/* ---------------------------------------------------------------- tabs */
document.querySelectorAll('.tab').forEach(t => t.addEventListener('click', () => {
  document.querySelectorAll('.tab').forEach(x => {
    const on = x === t;
    x.classList.toggle('is-active', on);
    x.setAttribute('aria-selected', String(on));
  });
  document.querySelectorAll('.tab-body').forEach(pnl => {
    pnl.classList.toggle('is-hidden', pnl.dataset.panel !== t.dataset.tab);
  });
}));

/* --------------------------------------------------------------- photos */
$('#pickBtn').addEventListener('click', () => $('#file').click());
$('#file').addEventListener('change', e => { if (e.target.files[0]) loadFile(e.target.files[0]); });
const drop = $('#drop');
['dragenter', 'dragover'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add('is-over'); }));
['dragleave', 'drop'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.remove('is-over'); }));
drop.addEventListener('drop', e => { const f = e.dataTransfer.files[0]; if (f) loadFile(f); });
$('#demoBtn').addEventListener('click', () => loadUrl('assets/demo-sheet.jpg'));

function loadFile(file) {
  const url = URL.createObjectURL(file);
  loadUrl(url, () => URL.revokeObjectURL(url));
}
function loadUrl(url, done) {
  const img = new Image();
  img.crossOrigin = 'anonymous';
  img.onload = () => {
    const max = 1400;
    const s = Math.min(1, max / Math.max(img.width, img.height));
    const w = Math.round(img.width * s), h = Math.round(img.height * s);
    const c = document.createElement('canvas'); c.width = w; c.height = h;
    const cx = c.getContext('2d', { willReadFrequently: true });
    cx.drawImage(img, 0, 0, w, h);
    const data = cx.getImageData(0, 0, w, h);
    runRead(grayFrom(data.data, w, h), w, h);
    done && done();
  };
  img.onerror = () => setStatus('could not open that image');
  img.src = url;
}

function grayFrom(rgba, w, h) {
  const g = new Uint8Array(w * h);
  for (let i = 0, p = 0; i < g.length; i++, p += 4) {
    g[i] = (rgba[p] * 0.299 + rgba[p + 1] * 0.587 + rgba[p + 2] * 0.114 + 0.5) | 0;
  }
  return g;
}

/* ---------------------------------------------------------------- read */
let busy = false;
const UNCERTAIN = 0.85;
let lastRead = null;   // below this the demo says it is not sure instead of showing a reading

async function runRead(gray, w, h, opts = {}) {
  const source = opts.source || 'photo';
  if (busy) return;
  busy = true;
  const t0 = performance.now();
  $('#readBtn').disabled = true;
  setStatus('segmenting…');
  await new Promise(r => setTimeout(r, 16));
  let seg;
  try {
    seg = segmentNumber(gray, w, h, opts);
  } catch (err) {
    console.error(err); setStatus('segmentation failed'); busy = false; $('#readBtn').disabled = false; return;
  }
  if (!seg.boxes.length) {
    setStatus(source === 'pad'
      ? 'no digit found — draw one digit, a little smaller, near the middle'
      : 'no digits found — try a sharper, higher-contrast image');
    $('#empty').style.display = ''; $('#lines').innerHTML = ''; busy = false; $('#readBtn').disabled = false;
    return;
  }
  const byRow = new Map();
  seg.boxes.forEach((b, i) => { if (!byRow.has(b.row)) byRow.set(b.row, []); byRow.get(b.row).push(i); });
  const rows = [...byRow.keys()].sort((a, b) => a - b);
  const total = seg.boxes.length;
  let done = 0;
  const lines = [];
  for (const row of rows) {
    const idx = byRow.get(row).sort((a, b) => seg.boxes[a].x - seg.boxes[b].x);
    const digits = [];
    for (const i of idx) {
      const img28 = preprocessDigitCrop(seg.crops[i]);
      const r = model.predict(img28);
      digits.push({ i, box: seg.boxes[i], img28, label: r.label, conf: r.conf, probs: r.probs });
      done++;
      setStatus(`reading ${done}/${total} digits…`);
      if (done % 4 === 0) await new Promise(r2 => setTimeout(r2, 0));
    }
    lines.push({ row, digits, text: digits.map(d => AR[d.label]).join(''), ascii: digits.map(d => d.label).join('') });
  }
  render(seg, lines);
  lastRead = { seg, lines };
  const btn = $('#cmpBtn'); if (btn) btn.disabled = false;
  const unsure = lines.reduce((n, l) => n + l.digits.filter(d => d.conf < UNCERTAIN).length, 0);
  const ms = Math.round(performance.now() - t0);
  setStatus(`done — ${total} digit${total === 1 ? '' : 's'}, ${lines.length} line${lines.length > 1 ? 's' : ''}`
    + (unsure ? ` · ${unsure} unsure` : '')
    + ` · ${ms} ms (${(ms / total).toFixed(1)} ms/digit)`);
  busy = false;
  $('#readBtn').disabled = false;
}

/* -------------------------------------------------------------- render */
function reset() {
  document.querySelector('.output-panel').classList.add('is-empty');
  const note = $('#unsureNote');
  note.classList.add('is-hidden'); note.innerHTML = '';
  $('#empty').style.display = '';
  $('#lines').innerHTML = '';
  $('#cropStrip').innerHTML = '<p class="tiny">Digit crops appear here after a read.</p>';
  $('#probRows').innerHTML = '';
  $('#probsFor').textContent = 'click a digit';
  const c = $('#viewBoxes').getContext('2d');
  c.clearRect(0, 0, $('#viewBoxes').width, $('#viewBoxes').height);
  $('#boxMeta').textContent = '';
}

function render(seg, lines) {
  $('#empty').style.display = 'none';
  document.querySelector('.output-panel').classList.remove('is-empty');
  showUnsure(lines);
  const wrap = $('#lines');
  wrap.innerHTML = '';
  lines.forEach((line, n) => {
    const div = document.createElement('div');
    div.className = 'line';
    div.innerHTML = `<span class="line-no">${String(n + 1).padStart(2, '0')}</span>
      <div><div class="line-value">${line.text}</div>
      <div class="line-digits"></div></div>
      <span class="line-ascii">${line.ascii}</span>`;
    const chips = div.querySelector('.line-digits');
    line.digits.forEach(d => {
      const b = document.createElement('button');
      b.className = 'digit-chip' + (d.conf < 0.7 ? ' low' : '') + (d.conf < UNCERTAIN ? ' unsure' : '');
      b.innerHTML = `<span class="d">${AR[d.label]}${d.conf < UNCERTAIN ? '<span class="q">?</span>' : ''}</span>
        <span class="bar"><i style="width:${(d.conf * 100).toFixed(0)}%"></i></span>
        <span class="c">${(d.conf * 100).toFixed(0)}%</span>`;
      b.addEventListener('click', () => showProbs(d, b));
      chips.appendChild(b);
    });
    wrap.appendChild(div);
  });
  showProbs(lines[0].digits[0], wrap.querySelector('.digit-chip'));
  drawCrops(lines);
  drawBoxes(seg, lines);
  $('#boxMeta').textContent = `${seg.boxes.length} digit${seg.boxes.length === 1 ? '' : 's'} · ${seg.angle ? `skew ${seg.angle.toFixed(1)}°` : 'no skew'}`;
}

// The last layer has to answer with one of ten digits, so a shape from outside
// ٠–٩ (a Latin 3, a squiggle) still comes back as a digit, at low confidence.
// Say so instead of showing the guess as a reading.
function showUnsure(lines) {
  const note = $('#unsureNote');
  const unsure = lines.flatMap(l => l.digits).filter(d => d.conf < UNCERTAIN);
  if (!unsure.length) { note.classList.add('is-hidden'); note.innerHTML = ''; return; }
  const parts = unsure.map(d => d.probs.map((p, i) => [p, i])
    .sort((a, b) => b[0] - a[0]).slice(0, 2)
    .map(([p, i]) => `${AR[i]} ${(p * 100).toFixed(0)}%`).join(' or '));
  note.innerHTML = '<strong>Not sure.</strong> '
    + 'The classifier must choose one of ٠–٩, and this shape sits between: '
    + parts.join('; ') + '. Draw it larger, or read a photo of a written number instead.';
  note.classList.remove('is-hidden');
}

function showProbs(d, chip) {
  document.querySelectorAll('.digit-chip.is-active').forEach(e => e.classList.remove('is-active'));
  if (chip) chip.classList.add('is-active');
  $('#probsFor').textContent = `digit ${AR[d.label]} · ${(d.conf * 100).toFixed(1)}%`;
  const rows = $('#probRows');
  rows.innerHTML = '';
  d.probs.forEach((p, i) => {
    const r = document.createElement('div');
    r.className = 'prob-row' + (i === d.label ? ' top' : '');
    r.innerHTML = `<span class="pl">${AR[i]}</span>
      <span class="pt"><i style="width:${(p * 100).toFixed(1)}%"></i></span>
      <span class="pv">${(p * 100).toFixed(1)}%</span>`;
    rows.appendChild(r);
  });
}

function drawCrops(lines) {
  const strip = $('#cropStrip');
  strip.innerHTML = '';
  lines.forEach(line => line.digits.forEach(d => {
    const cell = document.createElement('div');
    cell.className = 'crop-cell';
    const c = document.createElement('canvas');
    c.width = 28; c.height = 28;
    const cx = c.getContext('2d');
    const im = cx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) { const v = d.img28[i]; im.data[i * 4] = im.data[i * 4 + 1] = im.data[i * 4 + 2] = v; im.data[i * 4 + 3] = 255; }
    cx.putImageData(im, 0, 0);
    const lab = document.createElement('span');
    lab.textContent = AR[d.label];
    cell.appendChild(c); cell.appendChild(lab);
    strip.appendChild(cell);
  }));
}

function drawBoxes(seg, lines) {
  const cv = $('#viewBoxes');
  const c = cv.getContext('2d');
  const scale = Math.min(cv.width / seg.w, cv.height / seg.h);
  const dw = Math.round(seg.w * scale), dh = Math.round(seg.h * scale);
  cv.width = dw; cv.height = dh;
  const off = document.createElement('canvas'); off.width = seg.w; off.height = seg.h;
  const oc = off.getContext('2d');
  const im = oc.createImageData(seg.w, seg.h);
  for (let i = 0; i < seg.gray.length; i++) { const v = seg.gray[i]; im.data[i * 4] = im.data[i * 4 + 1] = im.data[i * 4 + 2] = v; im.data[i * 4 + 3] = 255; }
  oc.putImageData(im, 0, 0);
  c.imageSmoothingEnabled = true;
  c.drawImage(off, 0, 0, dw, dh);
  c.lineWidth = Math.max(1.2, dw / 420);
  c.strokeStyle = '#9e2b1f';
  c.font = `${Math.max(9, dw / 46)}px Inter, sans-serif`;
  c.fillStyle = '#9e2b1f';
  for (const b of seg.boxes) {
    c.strokeRect(b.x * scale, b.y * scale, b.w * scale, b.h * scale);
  }
}

/* --------------------------------------------- transfer model (ONNX/WASM) */
const ORT_VER = '1.20.1';
const ORT_URL = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VER}/dist/ort.min.js`;
const ORT_PATH = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VER}/dist/`;
const IM_MEAN = [0.485, 0.456, 0.406], IM_STD = [0.229, 0.224, 0.225];
let ORT = null, transferSession = null, transferLoading = null;

function loadScript(src) {
  return new Promise((res, rej) => {
    const el = document.createElement('script');
    el.src = src; el.async = true;
    el.onload = () => res();
    el.onerror = () => rej(new Error('could not load ' + src));
    document.head.appendChild(el);
  });
}

// 28x28 ink (0-255) -> 224x224x3 float32 NCHW, exactly the Python transform:
// /255, replicate to 3 channels, bilinear resize align_corners=false, ImageNet mean/std.
function toTransferInput(img28, size = 224) {
  const out = new Float32Array(3 * size * size);
  const scale = 28 / size;
  const src = (dst) => Math.max(0, (dst + 0.5) * scale - 0.5);
  for (let y = 0; y < size; y++) {
    const fy = src(y), y0 = Math.min(27, Math.floor(fy)), y1 = Math.min(27, y0 + 1), wy = fy - y0;
    for (let x = 0; x < size; x++) {
      const fx = src(x), x0 = Math.min(27, Math.floor(fx)), x1 = Math.min(27, x0 + 1), wx = fx - x0;
      const a = img28[y0 * 28 + x0], b = img28[y0 * 28 + x1];
      const c = img28[y1 * 28 + x0], d = img28[y1 * 28 + x1];
      const v = (((a * (1 - wx) + b * wx) * (1 - wy)) + ((c * (1 - wx) + d * wx) * wy)) / 255;
      const o = y * size + x, plane = size * size;
      out[o] = (v - IM_MEAN[0]) / IM_STD[0];
      out[plane + o] = (v - IM_MEAN[1]) / IM_STD[1];
      out[2 * plane + o] = (v - IM_MEAN[2]) / IM_STD[2];
    }
  }
  return out;
}

async function ensureTransfer() {
  if (transferSession) return transferSession;
  if (transferLoading) return transferLoading;
  const meta = $('#cmpMeta');
  transferLoading = (async () => {
    if (!ORT) {
      meta.textContent = 'loading onnxruntime-web…';
      await loadScript(ORT_URL);
      ORT = window.ort;
      if (!ORT) throw new Error('onnxruntime-web did not load');
      // GitHub Pages sends no COOP/COEP headers, so no SharedArrayBuffer:
      // single-threaded WASM only.
      ORT.env.wasm.numThreads = 1;
      ORT.env.wasm.wasmPaths = ORT_PATH;
    }
    meta.textContent = 'downloading the transfer model (11 MB)…';
    const res = await fetch('transfer.onnx');
    if (!res.ok) throw new Error('transfer.onnx not found (HTTP ' + res.status + ')');
    const bytes = new Uint8Array(await res.arrayBuffer());
    meta.textContent = 'starting the transfer model…';
    transferSession = await ORT.InferenceSession.create(bytes, {
      executionProviders: ['wasm'], graphOptimizationLevel: 'all',
    });
    return transferSession;
  })();
  try { return await transferLoading; }
  catch (e) { transferLoading = null; throw e; }
}

async function predictTransfer(img28) {
  const session = await ensureTransfer();
  const input = new ORT.Tensor('float32', toTransferInput(img28), [1, 3, 224, 224]);
  const out = await session.run({ input });
  const logits = Array.from(out.logits.data);
  let max = -Infinity;
  for (const v of logits) if (v > max) max = v;
  const p = logits.map(v => Math.exp(v - max));
  const sum = p.reduce((a, b) => a + b, 0);
  const probs = p.map(v => v / sum);
  let best = 0;
  for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
  return { label: best, conf: probs[best], probs };
}

function cmpRow(name, digits, meanConf) {
  const row = document.createElement('div');
  row.className = 'cmp-row';
  row.innerHTML = `<span class="cmp-model">${name}</span>
    <span class="cmp-value">${digits.map(d => AR[d.label]).join('')}</span>
    <span class="cmp-conf">${(meanConf * 100).toFixed(1)}% mean</span>`;
  const chips = document.createElement('div');
  chips.className = 'cmp-chips';
  digits.forEach(d => {
    const c = document.createElement('span');
    c.className = 'cmp-chip' + (d.conf < UNCERTAIN ? ' unsure' : '');
    c.textContent = `${AR[d.label]}${d.conf < UNCERTAIN ? '?' : ''} ${(d.conf * 100).toFixed(0)}%`;
    chips.appendChild(c);
  });
  const wrap = document.createElement('div');
  wrap.appendChild(row);
  wrap.appendChild(chips);
  return wrap;
}

let comparing = false;
async function compareModels() {
  if (!lastRead || comparing) return;
  const btn = $('#cmpBtn'), body = $('#cmpBody'), meta = $('#cmpMeta');
  comparing = true; btn.disabled = true;
  body.innerHTML = '';
  const t0 = performance.now();
  try {
    await ensureTransfer();
    const loadMs = Math.round(performance.now() - t0);
    const cnnDigits = lastRead.lines.flatMap(l => l.digits);
    const trDigits = [];
    for (let i = 0; i < cnnDigits.length; i++) {
      meta.textContent = `reading ${i + 1}/${cnnDigits.length} digits…`;
      const r = await predictTransfer(cnnDigits[i].img28);
      trDigits.push({ ...r, i });
      if (i % 3 === 2) await new Promise(r2 => setTimeout(r2, 0));
    }
    // one block per written line
    let k = 0;
    lastRead.lines.forEach((line, n) => {
      const cnn = line.digits;
      const tr = trDigits.slice(k, k + cnn.length);
      k += cnn.length;
      const mean = arr => arr.reduce((a, d) => a + d.conf, 0) / arr.length;
      const head = document.createElement('p');
      head.className = 'cmp-note';
      head.textContent = lastRead.lines.length > 1 ? `line ${n + 1}` : '';
      if (head.textContent) body.appendChild(head);
      body.appendChild(cmpRow('Custom CNN', cnn, mean(cnn)));
      body.appendChild(cmpRow('ResNet18', tr, mean(tr)));
    });
    const ms = Math.round(performance.now() - t0);
    meta.textContent = `loaded in ${loadMs} ms · ${ms} ms for ${trDigits.length} digits`;
  } catch (e) {
    console.error(e);
    meta.textContent = 'transfer model failed to load';
    body.innerHTML = `<p class="cmp-note">${e.message}. The page works without it: the custom CNN above runs locally with no download.</p>`;
  } finally {
    comparing = false; btn.disabled = false;
  }
}
if ($('#cmpBtn')) $('#cmpBtn').addEventListener('click', compareModels);

/* -------------------------------------------------------------- charts */
const NS = 'http://www.w3.org/2000/svg';
function svg(tag, attrs, text) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text != null) e.textContent = text;
  return e;
}
const CUSTOM = '#1f3f8f', TRANSFER = '#c98f1c';   // ultramarine / saffron

function niceTicks(lo, hi, n = 4) {
  const raw = (hi - lo) / n;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  let step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10) * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(6));
  return out;
}

function barPair(host, a, b, lo, hi, unit = '%') {
  const W = 460, H = 150, pad = 40;
  const s = svg('svg', { viewBox: `0 0 ${W} ${H}` });
  const span = hi - lo;
  const x = v => pad + ((v - lo) / span) * (W - pad - 60);
  [['Custom CNN', a, CUSTOM], ['ResNet18', b, TRANSFER]].forEach(([name, v, col], i) => {
    const y = 34 + i * 52;
    s.appendChild(svg('text', { x: 0, y: y - 8, 'font-size': 11, fill: '#6f6353' }, name));
    s.appendChild(svg('rect', { x: pad, y: y - 4, width: W - pad - 60, height: 16, rx: 8, fill: 'rgba(22,18,13,.06)' }));
    s.appendChild(svg('rect', { x: pad, y: y - 4, width: x(v) - pad, height: 16, rx: 8, fill: col }));
    s.appendChild(svg('text', { x: W - 52, y: y + 9, 'font-size': 13, 'font-family': 'Fraunces, serif', fill: '#16120d' }, `${v}${unit}`));
  });
  s.appendChild(svg('text', { x: pad, y: H - 8, 'font-size': 9.5, fill: '#8a7d6a' }, `axis ${lo}–${hi}${unit}`));
  host.appendChild(s);
}

function groupedBars(host, labels, series, lo, hi, unit = '%') {
  const W = 980, H = 260, L = 46, R = 16, T = 16, B = 46;
  const s = svg('svg', { viewBox: `0 0 ${W} ${H}` });
  const innerW = W - L - R, innerH = H - T - B;
  const n = labels.length, gw = innerW / n;
  const y = v => T + innerH - ((v - lo) / (hi - lo)) * innerH;
  niceTicks(lo, hi).forEach(v => {
    s.appendChild(svg('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: 'rgba(22,18,13,.08)' }));
    s.appendChild(svg('text', { x: L - 8, y: y(v) + 3.5, 'font-size': 9.5, fill: '#8a7d6a', 'text-anchor': 'end' }, String(v)));
  });
  labels.forEach((lab, i) => {
    const bw = Math.min(26, gw / (series.length + 1));
    series.forEach((se, j) => {
      const v = se.values[i];
      const x = L + gw * i + gw / 2 - (series.length * bw) / 2 + j * bw;
      s.appendChild(svg('rect', { x, y: y(v), width: bw - 3, height: Math.max(1, T + innerH - y(v)), rx: 3, fill: se.color }));
      if (n <= 10) s.appendChild(svg('text', { x: x + (bw - 3) / 2, y: y(v) - 4, 'font-size': 8.5, fill: '#6f6353', 'text-anchor': 'middle' }, `${v}`));
    });
    s.appendChild(svg('text', { x: L + gw * i + gw / 2, y: H - B + 18, 'font-size': 11, fill: '#3b342a', 'text-anchor': 'middle' }, lab));
  });
  s.appendChild(svg('text', { x: L, y: H - 6, 'font-size': 9.5, fill: '#8a7d6a' }, `axis ${lo}–${hi}${unit}`));
  // legend
  series.forEach((se, j) => {
    const x = W - R - 150 + j * 78;
    s.appendChild(svg('rect', { x, y: 2, width: 9, height: 9, rx: 2, fill: se.color }));
    s.appendChild(svg('text', { x: x + 13, y: 10, 'font-size': 9.5, fill: '#6f6353' }, se.name));
  });
  host.appendChild(s);
}

function heatmap(host, cm) {
  const cell = 34, L = 42, T = 34, W = L + cell * 10 + 8, H = T + cell * 10 + 26;
  const s = svg('svg', { viewBox: `0 0 ${W} ${H}` });
  let max = 0;
  cm.forEach((row, i) => row.forEach((v, j) => { if (i !== j && v > max) max = v; }));
  cm.forEach((row, i) => {
    s.appendChild(svg('text', { x: L - 8, y: T + i * cell + cell / 2 + 4, 'font-size': 12, fill: '#3b342a', 'text-anchor': 'end' }, AR[i]));
    s.appendChild(svg('text', { x: L + i * cell + cell / 2, y: T - 10, 'font-size': 12, fill: '#3b342a', 'text-anchor': 'middle' }, AR[i]));
    row.forEach((v, j) => {
      const diag = i === j;
      const a = diag ? 0.1 + 0.55 * (v / 1000) : Math.min(0.9, v / Math.max(max, 1));
      const fill = diag ? `rgba(30,92,88,${a.toFixed(2)})` : `rgba(180,69,31,${a.toFixed(2)})`;
      s.appendChild(svg('rect', { x: L + j * cell, y: T + i * cell, width: cell - 2, height: cell - 2, rx: 3, fill }));
      const txt = diag ? '' : String(v);
      if (txt && v > 0) s.appendChild(svg('text', { x: L + j * cell + (cell - 2) / 2, y: T + i * cell + cell / 2 + 3.5, 'font-size': 9, fill: v / Math.max(max, 1) > .5 ? '#fff' : '#16120d', 'text-anchor': 'middle' }, txt));
    });
  });
  s.appendChild(svg('text', { x: L, y: H - 8, 'font-size': 9.5, fill: '#8a7d6a' }, 'rows: true digit · columns: predicted · green diagonal = correct, cells show only errors'));
  host.appendChild(s);
}

fetch('assets/charts.json').then(r => r.json()).then(d => {
  barPair($('#chartAcc'), d.test.custom, d.test.transfer, 95, 100);
  barPair($('#chartHold'), d.holdout.custom, d.holdout.transfer, 95, 100);
  groupedBars($('#chartPerClass'), AR, [
    { name: 'Custom CNN', color: CUSTOM, values: d.per_class.custom },
    { name: 'ResNet18', color: TRANSFER, values: d.per_class.transfer },
  ], 94, 100);
  groupedBars($('#chartRobust'), d.robustness.map(r => r.name), [
    { name: 'Custom CNN', color: CUSTOM, values: d.robustness.map(r => r.custom) },
    { name: 'ResNet18', color: TRANSFER, values: d.robustness.map(r => r.transfer) },
  ], 0, 100);
  heatmap($('#chartConfusion'), d.confusion);
});

/* -------------------------------------------------------------- reveal */
const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } }), { threshold: .12 });
document.querySelectorAll('section > *, .chart, .card, .model-card, .steps li').forEach(el => {
  el.classList.add('reveal'); io.observe(el);
});

modelReady.then(() => { $('#readBtn').disabled = false; });
$('#readBtn').disabled = true;
