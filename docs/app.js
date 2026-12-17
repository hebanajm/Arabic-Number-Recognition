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
  ctx.lineCap = 'round'; ctx.lineJoin = 'round'; ctx.strokeStyle = '#14110f';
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
  if (!strokes.length) { setStatus('nothing drawn yet'); return; }
  const img = ctx.getImageData(0, 0, pad.width, pad.height);
  runRead(grayFrom(img.data, img.width, img.height), img.width, img.height, { minWRatio: 0.045 });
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
async function runRead(gray, w, h, opts = {}) {
  if (busy) return;
  busy = true;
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
    setStatus('no digits found — try a sharper, higher-contrast image');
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
  setStatus(`done — ${total} digits, ${lines.length} line${lines.length > 1 ? 's' : ''}`);
  busy = false;
  $('#readBtn').disabled = false;
}

/* -------------------------------------------------------------- render */
function reset() {
  document.querySelector('.output-panel').classList.add('is-empty');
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
      b.className = 'digit-chip' + (d.conf < 0.7 ? ' low' : '');
      b.innerHTML = `<span class="d">${AR[d.label]}</span>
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
  $('#boxMeta').textContent = `${seg.boxes.length} digits · ${seg.angle ? `skew ${seg.angle.toFixed(1)}°` : 'no skew'}`;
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
  c.strokeStyle = '#b4451f';
  c.font = `${Math.max(9, dw / 46)}px Inter, sans-serif`;
  c.fillStyle = '#b4451f';
  for (const b of seg.boxes) {
    c.strokeRect(b.x * scale, b.y * scale, b.w * scale, b.h * scale);
  }
}

/* -------------------------------------------------------------- charts */
const NS = 'http://www.w3.org/2000/svg';
function svg(tag, attrs, text) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text != null) e.textContent = text;
  return e;
}
const CUSTOM = '#b4451f', TRANSFER = '#1e5c58';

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
    s.appendChild(svg('text', { x: 0, y: y - 8, 'font-size': 11, fill: '#7b6f60' }, name));
    s.appendChild(svg('rect', { x: pad, y: y - 4, width: W - pad - 60, height: 16, rx: 8, fill: 'rgba(20,17,15,.06)' }));
    s.appendChild(svg('rect', { x: pad, y: y - 4, width: x(v) - pad, height: 16, rx: 8, fill: col }));
    s.appendChild(svg('text', { x: W - 52, y: y + 9, 'font-size': 13, 'font-family': 'Fraunces, serif', fill: '#14110f' }, `${v}${unit}`));
  });
  s.appendChild(svg('text', { x: pad, y: H - 8, 'font-size': 9.5, fill: '#a09585' }, `axis ${lo}–${hi}${unit}`));
  host.appendChild(s);
}

function groupedBars(host, labels, series, lo, hi, unit = '%') {
  const W = 980, H = 260, L = 46, R = 16, T = 16, B = 46;
  const s = svg('svg', { viewBox: `0 0 ${W} ${H}` });
  const innerW = W - L - R, innerH = H - T - B;
  const n = labels.length, gw = innerW / n;
  const y = v => T + innerH - ((v - lo) / (hi - lo)) * innerH;
  niceTicks(lo, hi).forEach(v => {
    s.appendChild(svg('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: 'rgba(20,17,15,.08)' }));
    s.appendChild(svg('text', { x: L - 8, y: y(v) + 3.5, 'font-size': 9.5, fill: '#a09585', 'text-anchor': 'end' }, String(v)));
  });
  labels.forEach((lab, i) => {
    const bw = Math.min(26, gw / (series.length + 1));
    series.forEach((se, j) => {
      const v = se.values[i];
      const x = L + gw * i + gw / 2 - (series.length * bw) / 2 + j * bw;
      s.appendChild(svg('rect', { x, y: y(v), width: bw - 3, height: Math.max(1, T + innerH - y(v)), rx: 3, fill: se.color }));
      if (n <= 10) s.appendChild(svg('text', { x: x + (bw - 3) / 2, y: y(v) - 4, 'font-size': 8.5, fill: '#7b6f60', 'text-anchor': 'middle' }, `${v}`));
    });
    s.appendChild(svg('text', { x: L + gw * i + gw / 2, y: H - B + 18, 'font-size': 11, fill: '#3f3830', 'text-anchor': 'middle' }, lab));
  });
  s.appendChild(svg('text', { x: L, y: H - 6, 'font-size': 9.5, fill: '#a09585' }, `axis ${lo}–${hi}${unit}`));
  // legend
  series.forEach((se, j) => {
    const x = W - R - 150 + j * 78;
    s.appendChild(svg('rect', { x, y: 2, width: 9, height: 9, rx: 2, fill: se.color }));
    s.appendChild(svg('text', { x: x + 13, y: 10, 'font-size': 9.5, fill: '#7b6f60' }, se.name));
  });
  host.appendChild(s);
}

function heatmap(host, cm) {
  const cell = 34, L = 42, T = 34, W = L + cell * 10 + 8, H = T + cell * 10 + 26;
  const s = svg('svg', { viewBox: `0 0 ${W} ${H}` });
  let max = 0;
  cm.forEach((row, i) => row.forEach((v, j) => { if (i !== j && v > max) max = v; }));
  cm.forEach((row, i) => {
    s.appendChild(svg('text', { x: L - 8, y: T + i * cell + cell / 2 + 4, 'font-size': 12, fill: '#3f3830', 'text-anchor': 'end' }, AR[i]));
    s.appendChild(svg('text', { x: L + i * cell + cell / 2, y: T - 10, 'font-size': 12, fill: '#3f3830', 'text-anchor': 'middle' }, AR[i]));
    row.forEach((v, j) => {
      const diag = i === j;
      const a = diag ? 0.1 + 0.55 * (v / 1000) : Math.min(0.9, v / Math.max(max, 1));
      const fill = diag ? `rgba(30,92,88,${a.toFixed(2)})` : `rgba(180,69,31,${a.toFixed(2)})`;
      s.appendChild(svg('rect', { x: L + j * cell, y: T + i * cell, width: cell - 2, height: cell - 2, rx: 3, fill }));
      const txt = diag ? '' : String(v);
      if (txt && v > 0) s.appendChild(svg('text', { x: L + j * cell + (cell - 2) / 2, y: T + i * cell + cell / 2 + 3.5, 'font-size': 9, fill: v / Math.max(max, 1) > .5 ? '#fff' : '#14110f', 'text-anchor': 'middle' }, txt));
    });
  });
  s.appendChild(svg('text', { x: L, y: H - 8, 'font-size': 9.5, fill: '#a09585' }, 'rows: true digit · columns: predicted · green diagonal = correct, cells show only errors'));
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
