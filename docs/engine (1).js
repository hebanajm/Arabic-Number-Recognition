/* Arabic-Indic handwritten digit reader - client-side engine.
   A faithful JavaScript port of the project's Python pipeline
   (vision/segmentation.py + preprocessing/preprocess.py) plus the custom CNN
   forward pass, so the whole demo runs in the browser with no server. */

/* ------------------------------------------------------------------ images */
export function grayFromRGBA(rgba, w, h) {
  const g = new Uint8Array(w * h);
  for (let i = 0, p = 0; i < g.length; i++, p += 4) {
    g[i] = (rgba[p] * 0.299 + rgba[p + 1] * 0.587 + rgba[p + 2] * 0.114 + 0.5) | 0;
  }
  return g;
}

function resizeArea(src, sw, sh, dw, dh) {
  const out = new Uint8Array(dw * dh);
  const xw = buildWeights(sw, dw), yw = buildWeights(sh, dh);
  for (let dy = 0; dy < dh; dy++) {
    const yl = yw[dy];
    for (let dx = 0; dx < dw; dx++) {
      const xl = xw[dx];
      let sum = 0, wsum = 0;
      for (let a = 0; a < yl.length; a += 2) {
        const sy = yl[a], wy = yl[a + 1];
        const row = sy * sw;
        for (let b = 0; b < xl.length; b += 2) {
          sum += src[row + xl[b]] * wy * xl[b + 1];
          wsum += wy * xl[b + 1];
        }
      }
      out[dy * dw + dx] = Math.round(sum / wsum);
    }
  }
  return out;
}

function buildWeights(sw, dw) {
  const scale = sw / dw, list = [];
  for (let d = 0; d < dw; d++) {
    const f0 = d * scale, f1 = f0 + scale, arr = [];
    const s0 = Math.floor(f0), s1 = Math.min(sw, Math.ceil(f1));
    for (let s = s0; s < s1; s++) {
      const lo = Math.max(f0, s), hi = Math.min(f1, s + 1);
      if (hi > lo) arr.push(s, hi - lo);
    }
    if (!arr.length) arr.push(Math.min(sw - 1, s0), 1);
    list.push(arr);
  }
  return list;
}

function resizeLinear(src, sw, sh, dw, dh) {
  const out = new Uint8Array(dw * dh);
  const sx = sw / dw, sy = sh / dh;
  for (let dy = 0; dy < dh; dy++) {
    let fy = (dy + 0.5) * sy - 0.5;
    if (fy < 0) fy = 0;
    const y0 = Math.floor(fy), y1 = Math.min(sh - 1, y0 + 1), wy = fy - y0;
    for (let dx = 0; dx < dw; dx++) {
      let fx = (dx + 0.5) * sx - 0.5;
      if (fx < 0) fx = 0;
      const x0 = Math.floor(fx), x1 = Math.min(sw - 1, x0 + 1), wx = fx - x0;
      const a = src[y0 * sw + x0], b = src[y0 * sw + x1];
      const c = src[y1 * sw + x0], d = src[y1 * sw + x1];
      out[dy * dw + dx] = Math.round((a * (1 - wx) + b * wx) * (1 - wy) + (c * (1 - wx) + d * wx) * wy);
    }
  }
  return out;
}

export function resize(src, sw, sh, dw, dh) {
  if (dw === sw && dh === sh) return src.slice();
  return (dw < sw || dh < sh) ? resizeArea(src, sw, sh, dw, dh) : resizeLinear(src, sw, sh, dw, dh);
}

/* --------------------------------------------------------------- filtering */
function gaussianKernel(ksize, sigma) {
  if (sigma <= 0) sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8;
  const k = new Float32Array(ksize), c = (ksize - 1) / 2;
  let sum = 0;
  for (let i = 0; i < ksize; i++) { k[i] = Math.exp(-((i - c) * (i - c)) / (2 * sigma * sigma)); sum += k[i]; }
  for (let i = 0; i < ksize; i++) k[i] /= sum;
  return k;
}

// reflect101 border index
function r101(i, n) {
  if (n === 1) return 0;
  while (i < 0 || i >= n) { if (i < 0) i = -i; if (i >= n) i = 2 * n - 2 - i; }
  return i;
}

export function gaussianBlur(src, w, h, ksize, sigma) {
  const k = gaussianKernel(ksize, sigma), r = (ksize - 1) >> 1;
  const tmp = new Float32Array(w * h), out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let i = -r; i <= r; i++) s += src[row + r101(x + i, w)] * k[i + r];
      tmp[row + x] = s;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let i = -r; i <= r; i++) s += tmp[r101(y + i, h) * w + x] * k[i + r];
      out[y * w + x] = Math.max(0, Math.min(255, Math.round(s)));
    }
  }
  return out;
}

function borderMean(gray, w, h) {
  let s = 0, n = 0;
  for (let x = 0; x < w; x++) { s += gray[x] + gray[(h - 1) * w + x]; n += 2; }
  for (let y = 0; y < h; y++) { s += gray[y * w] + gray[y * w + w - 1]; n += 2; }
  return s / n;
}

export function binarize(gray, w, h, { blurK = 5, blockSize = 31, C = 12, openK = 3 } = {}) {
  const blurred = blurK > 1 ? gaussianBlur(gray, w, h, blurK, 0) : gray;
  const lightBg = borderMean(gray, w, h) > 127;
  // adaptiveThreshold, ADAPTIVE_THRESH_GAUSSIAN_C
  const mean = gaussianBlur(blurred, w, h, blockSize, 0);
  const mask = new Uint8Array(w * h);
  for (let i = 0; i < mask.length; i++) {
    const t = mean[i] - C;
    const on = lightBg ? (blurred[i] <= t) : (blurred[i] > t);
    mask[i] = on ? 255 : 0;
  }
  return openK > 1 ? morphOpen(mask, w, h, openK) : mask;
}

function morph(mask, w, h, k, isErode) {
  const out = new Uint8Array(w * h), r = (k - 1) >> 1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = isErode ? 255 : 0;
      for (let dy = -r; dy <= r; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        for (let dx = -r; dx <= r; dx++) {
          const xx = x + dx;
          if (xx < 0 || xx >= w) continue;
          const p = mask[yy * w + xx];
          if (isErode) { if (p < v) v = p; } else if (p > v) v = p;
        }
      }
      out[y * w + x] = v;
    }
  }
  return out;
}
export function morphOpen(mask, w, h, k) { return morph(morph(mask, w, h, k, true), w, h, k, false); }

export function otsu(gray) {
  const hist = new Float64Array(256);
  for (let i = 0; i < gray.length; i++) hist[gray[i]]++;
  const total = gray.length;
  let sum = 0;
  for (let i = 0; i < 256; i++) sum += i * hist[i];
  let sumB = 0, wB = 0, best = 0, thr = 0;
  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;
    sumB += t * hist[t];
    const mB = sumB / wB, mF = (sum - sumB) / wF;
    const between = wB * wF * (mB - mF) * (mB - mF);
    if (between > best) { best = between; thr = t; }
  }
  return thr;
}

/* ------------------------------------------------------- connected pieces */
export function components(mask, w, h, conn8 = true) {
  const label = new Int32Array(w * h).fill(-1);
  const comps = [];
  const stack = new Int32Array(w * h);
  for (let i = 0; i < mask.length; i++) {
    if (mask[i] === 0 || label[i] !== -1) continue;
    const id = comps.length;
    let sp = 0;
    stack[sp++] = i;
    label[i] = id;
    let x0 = w, y0 = h, x1 = -1, y1 = -1, area = 0;
    while (sp > 0) {
      const p = stack[--sp];
      const x = p % w, y = (p - x) / w;
      area++;
      if (x < x0) x0 = x; if (x > x1) x1 = x;
      if (y < y0) y0 = y; if (y > y1) y1 = y;
      for (let dy = -1; dy <= 1; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (!conn8 && dx !== 0 && dy !== 0) continue;
          if (dx === 0 && dy === 0) continue;
          const xx = x + dx;
          if (xx < 0 || xx >= w) continue;
          const q = yy * w + xx;
          if (mask[q] !== 0 && label[q] === -1) { label[q] = id; stack[sp++] = q; }
        }
      }
    }
    comps.push({ x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1, area });
  }
  return { comps, label };
}

export function countNonZero(mask, w, x0, y0, x1, y1) {
  let n = 0;
  for (let y = y0; y < y1; y++) {
    const row = y * w;
    for (let x = x0; x < x1; x++) if (mask[row + x] !== 0) n++;
  }
  return n;
}

export function percentile(arr, q) {
  if (!arr.length) return 0;
  const a = Array.from(arr).sort((p, r) => p - r);
  const pos = (a.length - 1) * (q / 100), lo = Math.floor(pos), hi = Math.ceil(pos);
  if (lo === hi) return a[lo];
  return a[lo] + (a[hi] - a[lo]) * (pos - lo);
}

/* ------------------------------------------------------------ segmentation */
const ORDER_TOL = 0.40;

function findBoxes(binary, w, h, minWRatio = 0.12, maxAreaRatio = 0.30, dotFloorRatio = 0.02) {
  const { comps } = components(binary, w, h, true);
  const imgArea = w * h;
  const raw = [];
  for (const c of comps) {
    if (c.w <= 1 || c.h <= 1) continue;
    const area = c.w * c.h;
    if (area > maxAreaRatio * imgArea) continue;
    if (c.h > 0.95 * h || c.w > 0.9 * w) continue;
    const ink = countNonZero(binary, w, c.x, c.y, c.x + c.w, c.y + c.h) / area;
    if (ink < 0.04) continue;
    raw.push({ ...c, wasSplit: false, row: 0 });
  }
  if (!raw.length) return { boxes: [], dots: [] };
  const hRef = percentile(raw.map(b => b.h), 75);
  const minSide = Math.max(4, 0.015 * Math.max(h, w) * 0.25);
  const minArea = Math.max(9, 0.012 * hRef * hRef);
  // Arabic-Indic zero is a dot: solid, round-ish, far smaller than a digit but
  // above an absolute floor so dust and pen specks stay out. Whether a dot is
  // part of the number is decided later, against the line it sits on.
  const dotFloor = Math.max(9, dotFloorRatio * hRef * hRef);
  const kept = [], dots = [];
  for (const b of raw) {
    if (Math.max(b.w, b.h) < minSide) continue;
    const fill = countNonZero(binary, w, b.x, b.y, b.x + b.w, b.y + b.h) / (b.w * b.h);
    const tiny = b.h < 0.20 * hRef && b.w < 0.20 * hRef;
    if (b.h < 0.22 * hRef || tiny) {
      const aspect = b.w / b.h;
      if (b.w * b.h >= dotFloor && fill >= 0.55 && aspect >= 0.45 && aspect <= 2.4) dots.push(b);
      continue;
    }
    if (b.w * b.h < minArea) continue;
    if (b.h > 2.2 * hRef || b.w > 2.5 * hRef) continue;
    if (b.w < Math.max(2, minWRatio * hRef)) continue;
    if (b.w / b.h > 3.0) continue;
    kept.push(b);
  }
  return { boxes: kept, dots };
}

// A dot joins the written line it sits on. On the pad every dot is kept: the
// canvas carries no dust. In a photo a dot far from every line is a speck.
function attachDots(boxes, dots, singleRow, binary, w) {
  if (!dots.length) return boxes;
  // Ink within 2px of the dot's own box means the dot is a piece of a stroke
  // that broke off, not a separate zero. A real zero, however close, keeps a
  // clear gap of bare paper around it.
  const inkAround = (d) => {
    if (!binary) return 0;
    const x0 = Math.max(0, d.x - 2), y0 = Math.max(0, d.y - 2);
    const x1 = Math.min(w, d.x + d.w + 2), y1 = d.y + d.h + 2;
    const near = countNonZero(binary, w, x0, y0, x1, y1);
    const own = countNonZero(binary, w, d.x, d.y, d.x + d.w, d.y + d.h);
    return near - own;
  };
  const rows = new Map();
  for (const b of boxes) {
    if (!rows.has(b.row)) rows.set(b.row, []);
    rows.get(b.row).push(b);
  }
  const out = boxes.slice();
  const refH = boxes.length ? percentile(boxes.map(b => b.h), 50) : 0;
  const gapTo = (a, b) => {
    const gx = Math.max(0, Math.max(a.x - (b.x + b.w), b.x - (a.x + a.w)));
    const gy = Math.max(0, Math.max(a.y - (b.y + b.h), b.y - (a.y + a.h)));
    return Math.max(gx, gy);
  };
  for (const d of dots) {
    const cy = d.y + d.h / 2;
    // On the pad a small blob that hugs a digit is a broken piece of that
    // stroke, not a zero: a deliberate zero stands clear of its neighbours.
    if (boxes.length && inkAround(d) > 0) continue;
    // A small blob sitting inside another digit's box is that glyph's inner
    // piece (the counter of a 9, a hole in a 5), not a zero of its own.
    const insideOther = boxes.some(b =>
      d.x >= b.x - 1 && d.y >= b.y - 1 &&
      d.x + d.w <= b.x + b.w + 1 && d.y + d.h <= b.y + b.h + 1);
    if (insideOther) continue;
    let row = singleRow ? 0 : -1;
    if (!singleRow && rows.size) {
      let bestGap = Infinity;
      for (const [r, list] of rows) {
        const top = Math.min(...list.map(b => b.y));
        const bot = Math.max(...list.map(b => b.y + b.h));
        const pad = Math.max(6, 0.10 * (bot - top));
        const gap = Math.max(0, top - cy, cy - bot);
        if (gap <= pad && gap < bestGap) { bestGap = gap; row = r; }
      }
    }
    if (row < 0) continue;
    d.row = row;
    out.push(d);
  }
  out.sort((a, b) => a.row - b.row || a.x - b.x);
  return out;
}

function mergeOverlapping(boxes) {
  if (!boxes.length) return { boxes: [], merges: 0 };
  const ordered = boxes.slice().sort((a, b) => a.x - b.x);
  const merged = [{ ...ordered[0] }];
  let n = 0;
  for (let i = 1; i < ordered.length; i++) {
    const b = ordered[i], last = merged[merged.length - 1];
    const ix = Math.min(last.x + last.w, b.x + b.w) - Math.max(last.x, b.x);
    const iy = Math.min(last.y + last.h, b.y + b.h) - Math.max(last.y, b.y);
    if (ix > 0.45 * Math.min(last.w, b.w) && iy > 0.30 * Math.min(last.h, b.h)) {
      const x0 = Math.min(last.x, b.x), y0 = Math.min(last.y, b.y);
      const x1 = Math.max(last.x + last.w, b.x + b.w), y1 = Math.max(last.y + last.h, b.y + b.h);
      merged[merged.length - 1] = { x: x0, y: y0, w: x1 - x0, h: y1 - y0, area: 0,
        wasSplit: last.wasSplit || b.wasSplit, row: 0 };
      n++;
    } else merged.push({ ...b });
  }
  return { boxes: merged, merges: n };
}

export function orderBoxes(boxes, tolRatio = ORDER_TOL) {
  // Two boxes belong to the same written line when their vertical extents
  // overlap, not when their centres are close. Centre distance fails on real
  // handwriting: one tall glyph (a ٨ with a long descender, a ٧ whose stroke
  // dips) pulls the row's centre down and the rest of the line is cut off, so
  // one written number is reported as two. tolRatio is the share of the
  // shorter box that must overlap.
  if (!boxes.length) return [];
  const need = Math.max(tolRatio, 0.05);
  const ordered = boxes.slice().sort((a, b) => (a.y + a.h / 2) - (b.y + b.h / 2));
  const rows = [[ordered[0]]];
  const spans = [[ordered[0].y, ordered[0].y + ordered[0].h]];
  for (let i = 1; i < ordered.length; i++) {
    const b = ordered[i];
    const top = b.y, bot = b.y + b.h;
    let placed = false;
    for (let r = rows.length - 1; r >= 0; r--) {
      const [rTop, rBot] = spans[r];
      const overlap = Math.min(bot, rBot) - Math.max(top, rTop);
      const shorter = Math.min(b.h, rBot - rTop);
      if (shorter > 0 && overlap >= need * shorter) {
        rows[r].push(b);
        spans[r][0] = Math.min(rTop, top);
        spans[r][1] = Math.max(rBot, bot);
        placed = true;
        break;
      }
    }
    if (!placed) { rows.push([b]); spans.push([top, bot]); }
  }
  rows.sort((a, b) => mean(a.map(r => r.y + r.h / 2)) - mean(b.map(r => r.y + r.h / 2)));
  const out = [];
  rows.forEach((row, i) => {
    row.sort((a, b) => a.x - b.x);
    for (const b of row) { b.row = i; out.push(b); }
  });
  return out;
}
const mean = a => a.reduce((s, v) => s + v, 0) / (a.length || 1);

function estimateSkewFromBoxes(boxes, maxAngle = 12, minBoxes = 3) {
  if (!boxes || boxes.length < minBoxes) return 0;
  const grouped = orderBoxes(boxes);
  const byRow = new Map();
  for (const b of grouped) {
    if (!byRow.has(b.row)) byRow.set(b.row, []);
    byRow.get(b.row).push(b);
  }
  let biggest = [];
  for (const v of byRow.values()) if (v.length > biggest.length) biggest = v;
  const ordered = biggest.slice().sort((a, b) => (a.x + a.w / 2) - (b.x + b.w / 2));
  const xs = ordered.map(b => b.x + b.w / 2), ys = ordered.map(b => b.y + b.h / 2);
  if (Math.max(...xs) - Math.min(...xs) < 20) return 0;
  const n = xs.length;
  const mx = mean(xs), my = mean(ys);
  let num = 0, den = 0;
  for (let i = 0; i < n; i++) { num += (xs[i] - mx) * (ys[i] - my); den += (xs[i] - mx) ** 2; }
  const slope = den ? num / den : 0;
  const angle = Math.atan(slope) * 180 / Math.PI;
  if (Math.abs(angle) < 0.5 || Math.abs(angle) > maxAngle) return 0;
  return angle;
}

function rotateImage(gray, w, h, angle, lightBg) {
  const rad = angle * Math.PI / 180, cos = Math.cos(rad), sin = Math.sin(rad);
  const cx = w / 2, cy = h / 2;
  const m00 = cos, m01 = sin, m02 = (1 - cos) * cx - sin * cy;
  const m10 = -sin, m11 = cos, m12 = sin * cx + (1 - cos) * cy;
  const nw = Math.round(Math.abs(h * sin) + Math.abs(w * cos));
  const nh = Math.round(Math.abs(w * sin) + Math.abs(h * cos));
  const ox = nw / 2 - cx, oy = nh / 2 - cy;
  const t02 = m02 + ox, t12 = m12 + oy;
  // inverse of [[m00,m01],[m10,m11]]
  const det = m00 * m11 - m01 * m10;
  const i00 = m11 / det, i01 = -m01 / det, i10 = -m10 / det, i11 = m00 / det;
  const i02 = -(i00 * t02 + i01 * t12), i12 = -(i10 * t02 + i11 * t12);
  const out = new Uint8Array(nw * nh).fill(lightBg ? 255 : 0);
  for (let y = 0; y < nh; y++) {
    for (let x = 0; x < nw; x++) {
      const sx = i00 * x + i01 * y + i02, sy = i10 * x + i11 * y + i12;
      if (sx < -1 || sy < -1 || sx > w || sy > h) continue;
      const x0 = Math.floor(sx), y0 = Math.floor(sy), fx = sx - x0, fy = sy - y0;
      const x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1);
      const xa = Math.max(0, Math.min(w - 1, x0)), ya = Math.max(0, Math.min(h - 1, y0));
      const a = gray[ya * w + xa], b = gray[ya * w + x1], c = gray[y1 * w + xa], d = gray[y1 * w + x1];
      out[y * nw + x] = Math.round((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy);
    }
  }
  return { data: out, w: nw, h: nh };
}

function boxInk(binary, w, b) {
  const n = countNonZero(binary, w, b.x, b.y, b.x + b.w, b.y + b.h);
  return { n, ratio: n / (b.w * b.h) };
}

function looksLikeDigit(binary, w, box, refH, minWRatio = 0.12) {
  if (box.h <= 1 || box.w <= 1) return false;
  if (refH > 0 && box.h < 0.22 * refH) return false;
  if (refH > 0 && box.w < Math.max(2, minWRatio * refH)) return false;
  if (box.w / box.h > 2.5) return false;
  const { n, ratio } = boxInk(binary, w, box);
  if (ratio < 0.04) return false;
  if (refH > 0 && n < 0.01 * refH * refH) return false;
  return true;
}

function tightBox(binary, w, x0, y0, x1, y1) {
  let minX = 1e9, minY = 1e9, maxX = -1, maxY = -1;
  for (let y = y0; y < y1; y++) {
    const row = y * w;
    for (let x = x0; x < x1; x++) {
      if (binary[row + x]) {
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < 0) return null;
  return { x: minX, y: minY, w: maxX - minX + 1, h: maxY - minY + 1, area: 0, wasSplit: true, row: 0 };
}

function splitByProjection(binary, w, box, valleyRatio, minPieceW, refH) {
  const profile = new Float64Array(box.w);
  for (let x = box.x; x < box.x + box.w; x++) {
    let s = 0;
    for (let y = box.y; y < box.y + box.h; y++) if (binary[y * w + x]) s++;
    profile[x - box.x] = s;
  }
  let pmax = 0; for (const v of profile) if (v > pmax) pmax = v;
  if (pmax <= 0) return null;
  const lo = Math.max(minPieceW, Math.round(0.22 * box.w));
  const hi = Math.min(box.w - minPieceW, Math.round(0.78 * box.w));
  if (hi <= lo) return null;
  let cut = lo, best = Infinity;
  for (let i = lo; i < hi; i++) if (profile[i] < best) { best = profile[i]; cut = i; }
  const avg = mean(Array.from(profile));
  if (best > valleyRatio * avg) return null;
  const left = tightBox(binary, w, box.x, box.y, box.x + cut, box.y + box.h);
  const right = tightBox(binary, w, box.x + cut, box.y, box.x + box.w, box.y + box.h);
  if (!left || !right) return null;
  for (const p of [left, right]) {
    if (p.w < minPieceW) return null;
    if (!looksLikeDigit(binary, w, p, refH)) return null;
  }
  const parentInk = boxInk(binary, w, box).n;
  if (parentInk > 0) {
    for (const p of [left, right]) if (boxInk(binary, w, p).n < 0.20 * parentInk) return null;
  }
  return [left, right];
}

function splitByMorphology(binary, w, box, openK, minPieceW, refH) {
  const sub = new Uint8Array(box.w * box.h);
  for (let y = 0; y < box.h; y++)
    for (let x = 0; x < box.w; x++)
      sub[y * box.w + x] = binary[(box.y + y) * w + box.x + x];
  const eroded = morphOpen(sub, box.w, box.h, openK + 1);
  const { comps } = components(eroded, box.w, box.h, true);
  let pieces = [];
  for (const c of comps) {
    if (c.area < minPieceW * minPieceW || c.w < minPieceW || c.h < minPieceW) continue;
    if (c.h < 0.5 * box.h) continue;
    pieces.push({ x: box.x + c.x, y: box.y + c.y, w: c.w, h: c.h, area: 0, wasSplit: true, row: 0 });
  }
  if (pieces.length < 2) return null;
  pieces = pieces.filter(p => looksLikeDigit(binary, w, p, refH));
  if (pieces.length < 2) return null;
  return pieces.sort((a, b) => a.x - b.x);
}

function splitRecursive(binary, w, box, refH, maxAspect, widthRatio, valleyRatio,
                        minPieceW, maxSplits, openK, useMorph, depth) {
  if (depth >= maxSplits) return [box];
  const tooWide = (box.w / box.h > maxAspect) || (box.w > widthRatio * refH);
  if (!tooWide) return [box];
  const pair = splitByProjection(binary, w, box, valleyRatio, minPieceW, refH);
  if (pair) {
    const out = [];
    for (const p of pair) out.push(...splitRecursive(binary, w, p, refH, maxAspect, widthRatio,
      valleyRatio, minPieceW, maxSplits, openK, useMorph, depth + 1));
    return out;
  }
  if (useMorph) {
    let pieces = splitByMorphology(binary, w, box, openK, minPieceW, refH);
    if (pieces && pieces.length > 2) pieces = null;
    if (pieces) {
      const out = [];
      for (const p of pieces) out.push(...splitRecursive(binary, w, p, refH, maxAspect, widthRatio,
        valleyRatio, minPieceW, maxSplits, openK, useMorph, depth + 1));
      return out;
    }
  }
  return [box];
}

function splitTouching(binary, w, boxes, refH) {
  if (!boxes.length) return [];
  if (refH <= 0) return boxes.slice();
  const out = [];
  for (const b of boxes) {
    out.push(...splitRecursive(binary, w, b, refH, 1.30, 1.30, 0.25, 5, 4, 2, true, 0));
  }
  return out;
}

export function segmentNumber(grayIn, wIn, hIn, opts = {}) {
  const maxSide = opts.maxSide ?? 1200;
  const deskew = opts.deskew !== false;
  const minWRatio = opts.minWRatio ?? 0.12;
  let gray = grayIn, w = wIn, h = hIn, scale = 1;
  const longest = Math.max(w, h);
  if (maxSide && longest > maxSide) {
    scale = maxSide / longest;
    const nw = Math.round(w * scale), nh = Math.round(h * scale);
    gray = resize(gray, w, h, nw, nh); w = nw; h = nh;
  }
  let binary = binarize(gray, w, h);
  const maxAreaRatio = opts.maxAreaRatio ?? 0.30;
  const dotFloorRatio = opts.dotFloorRatio ?? 0.02;
  let found = findBoxes(binary, w, h, minWRatio, maxAreaRatio, dotFloorRatio);
  let boxes = found.boxes, dots = found.dots;
  let merges = 0, angle = 0, splits = 0;
  if (!boxes.length && !dots.length) return { boxes: [], crops: [], gray, binary, w, h, scale, angle, merges, splits };
  ({ boxes, merges } = mergeOverlapping(boxes));

  if (deskew) {
    angle = estimateSkewFromBoxes(boxes);
    if (Math.abs(angle) >= 0.5) {
      const rot = rotateImage(gray, w, h, angle, borderMean(gray, w, h) > 127);
      gray = rot.data; w = rot.w; h = rot.h;
      binary = binarize(gray, w, h);
      found = findBoxes(binary, w, h, minWRatio, maxAreaRatio, dotFloorRatio);
      boxes = found.boxes; dots = found.dots;
      ({ boxes, merges } = mergeOverlapping(boxes));
    }
  }
  if (!boxes.length && !dots.length) return { boxes: [], crops: [], gray, binary, w, h, scale, angle, merges, splits };

  const refH = percentile(boxes.map(b => b.h), 75);
  const before = boxes.length;
  boxes = splitTouching(binary, w, boxes, refH);
  splits = Math.max(0, boxes.length - before);
  boxes = boxes.filter(b => looksLikeDigit(binary, w, b, refH, minWRatio));
  if (opts.singleRow) {
    // The pad holds one number, so every digit joins one line read left to
    // right, wherever the visitor put it. A photo keeps real row grouping.
    boxes.sort((a, b) => a.x - b.x);
    boxes.forEach(b => { b.row = 0; });
  } else {
    boxes = orderBoxes(boxes);
  }
  boxes = attachDots(boxes, dots, !!opts.singleRow, binary, w);

  let crops = boxes.map(b => {
    const x0 = Math.max(0, b.x - 2), y0 = Math.max(0, b.y - 2);
    const x1 = Math.min(w, b.x + b.w + 2), y1 = Math.min(h, b.y + b.h + 2);
    const cw = x1 - x0, ch = y1 - y0;
    const data = new Uint8Array(cw * ch);
    for (let y = 0; y < ch; y++)
      data.set(gray.subarray((y0 + y) * w + x0, (y0 + y) * w + x0 + cw), y * cw);
    return { data, w: cw, h: ch };
  });
  // drop crops with no ink at all (Otsu-binarised crop is empty)
  const keep = [];
  crops.forEach((c, i) => {
    const b = binarizeCropOtsu(c);
    if (b.some(v => v !== 0)) keep.push(i);
  });
  if (keep.length !== crops.length) {
    boxes = keep.map(i => boxes[i]);
    crops = keep.map(i => crops[i]);
  }
  return { boxes, crops, gray, binary, w, h, scale, angle, merges, splits };
}

function binarizeCropOtsu(crop) {
  const g = crop.data;
  let lo = 255, hi = 0;
  for (let i = 0; i < g.length; i++) { if (g[i] < lo) lo = g[i]; if (g[i] > hi) hi = g[i]; }
  if (hi - lo <= 2) return new Uint8Array(g.length);
  const blurred = gaussianBlur(g, crop.w, crop.h, 3, 0);
  const t = otsu(blurred);
  const out = new Uint8Array(g.length);
  const light = borderMean(blurred, crop.w, crop.h) > 127;
  for (let i = 0; i < g.length; i++) out[i] = (light ? blurred[i] < t : blurred[i] > t) ? 255 : 0;
  return out;
}

/* ---------------------------------------------------------- preprocessing */
export function preprocessDigitCrop(crop, target = 28, boxSize = 20) {
  const blank = new Uint8Array(target * target);
  if (!crop || !crop.data.length) return blank;
  const g = crop.data, w = crop.w, h = crop.h;
  let lo = 255, hi = 0;
  for (let i = 0; i < g.length; i++) { if (g[i] < lo) lo = g[i]; if (g[i] > hi) hi = g[i]; }
  if (hi - lo <= 2) return blank;
  const blurred = gaussianBlur(g, w, h, 3, 0);
  const thresh = otsu(blurred);
  const darker = new Uint8Array(w * h);
  let nDarker = 0;
  for (let i = 0; i < blurred.length; i++) if (blurred[i] < thresh) { darker[i] = 1; nDarker++; }
  const fracDarker = nDarker / blurred.length;
  // Polarity: the crop is a tight box plus a 2px pad, so its outer ring is
  // background. Trust that ring, not which side of the threshold holds the
  // minority: a thick pen stroke fills most of a tight crop (fracDarker well
  // past 0.5), and a minority-based rule then reads the paper as the digit.
  const border = borderMean(blurred, w, h);
  let ink = border > 127 ? darker : darker.map(v => v ? 0 : 1);
  if (fracDarker < 0.005) ink = darker.map(v => v ? 0 : 1);
  else if (1 - fracDarker < 0.005) ink = darker;
  let inkCount = 0; for (const v of ink) if (v) inkCount++;
  if (inkCount / ink.length >= 0.98) return blank;

  // drop tiny connected components (< 10% of the largest)
  const mask = new Uint8Array(w * h);
  for (let i = 0; i < ink.length; i++) mask[i] = ink[i] ? 255 : 0;
  const { comps, label } = components(mask, w, h, true);
  if (comps.length > 1) {
    const maxArea = Math.max(...comps.map(c => c.area));
    const keepIds = new Set(comps.map((c, i) => (c.area >= 0.10 * maxArea ? i : -1)).filter(i => i >= 0));
    for (let i = 0; i < mask.length; i++) if (mask[i] && !keepIds.has(label[i])) mask[i] = 0;
  }
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (mask[y * w + x]) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  }
  if (x1 < 0) return blank;
  const dw = x1 - x0 + 1, dh = y1 - y0 + 1;
  const digit = new Uint8Array(dw * dh);
  for (let y = 0; y < dh; y++) for (let x = 0; x < dw; x++) digit[y * dw + x] = mask[(y0 + y) * w + x0 + x];
  const scaleF = boxSize / Math.max(dh, dw);
  const nw = Math.max(1, Math.round(dw * scaleF)), nh = Math.max(1, Math.round(dh * scaleF));
  const small = (scaleF < 1) ? resizeArea(digit, dw, dh, nw, nh) : resizeLinear(digit, dw, dh, nw, nh);
  const out = new Uint8Array(target * target);
  const oy = (target - nh) >> 1, ox = (target - nw) >> 1;
  for (let y = 0; y < nh; y++) out.set(small.subarray(y * nw, y * nw + nw), (oy + y) * target + ox);
  return out;
}

/* ---------------------------------------------------------------- the CNN */
export function createModel(meta, buffer) {
  const f32 = new Float32Array(buffer);
  const layers = meta.layers.map(l => {
    const o = { op: l.op };
    if (l.w) { o.wOff = l.w[0] / 4; o.wLen = l.w[1]; }
    if (l.b) { o.bOff = l.b[0] / 4; o.bLen = l.b[1]; }
    if (l.op === 'conv') { o.cin = l.cin; o.cout = l.cout; o.k = l.k; o.pad = l.pad; }
    if (l.op === 'fc') { o.nin = l.nin; o.nout = l.nout; }
    if (l.op === 'pool') { o.k = l.k; o.stride = l.stride; }
    return o;
  });

  function conv3x3(inp, cin, H, W, L) {
    const out = new Float32Array(L.cout * H * W);
    const Wt = f32.subarray(L.wOff, L.wOff + L.wLen);
    const Bt = f32.subarray(L.bOff, L.bOff + L.bLen);
    const plane = H * W;
    for (let co = 0; co < L.cout; co++) {
      const ob = co * plane, wBase = co * cin * 9;
      for (let y = 0; y < H; y++) {
        const y0 = y - 1, y2 = y + 1;
        const hasY0 = y0 >= 0, hasY2 = y2 < H;
        for (let x = 0; x < W; x++) {
          const x0 = x - 1, x2 = x + 1;
          const hasX0 = x0 >= 0, hasX2 = x2 < W;
          let s = 0;
          for (let ci = 0; ci < cin; ci++) {
            const ib = ci * plane, wc = wBase + ci * 9;
            const c = inp[ib + y * W + x];
            s += c * Wt[wc + 4];
            if (hasX0) s += inp[ib + y * W + x0] * Wt[wc + 3];
            if (hasX2) s += inp[ib + y * W + x2] * Wt[wc + 5];
            if (hasY0) {
              const r = ib + y0 * W;
              s += inp[r + x] * Wt[wc + 1];
              if (hasX0) s += inp[r + x0] * Wt[wc];
              if (hasX2) s += inp[r + x2] * Wt[wc + 2];
            }
            if (hasY2) {
              const r = ib + y2 * W;
              s += inp[r + x] * Wt[wc + 7];
              if (hasX0) s += inp[r + x0] * Wt[wc + 6];
              if (hasX2) s += inp[r + x2] * Wt[wc + 8];
            }
          }
          out[ob + y * W + x] = s + Bt[co];
        }
      }
    }
    return out;
  }

  function relu(a) { for (let i = 0; i < a.length; i++) if (a[i] < 0) a[i] = 0; return a; }

  function pool2(a, cin, H, W) {
    const oh = (H / 2) | 0, ow = (W / 2) | 0;
    const out = new Float32Array(cin * oh * ow);
    for (let c = 0; c < cin; c++) {
      for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) {
        const base = c * H * W + (2 * y) * W + 2 * x;
        let m = a[base];
        const v1 = a[base + 1], v2 = a[base + W], v3 = a[base + W + 1];
        if (v1 > m) m = v1; if (v2 > m) m = v2; if (v3 > m) m = v3;
        out[c * oh * ow + y * ow + x] = m;
      }
    }
    return out;
  }

  function dense(a, L, reluAfter) {
    const Wt = f32.subarray(L.wOff, L.wOff + L.wLen);
    const Bt = f32.subarray(L.bOff, L.bOff + L.bLen);
    const out = new Float32Array(L.nout);
    for (let o = 0; o < L.nout; o++) {
      let s = Bt[o];
      const wb = o * L.nin;
      for (let i = 0; i < L.nin; i++) s += a[i] * Wt[wb + i];
      out[o] = reluAfter && s < 0 ? 0 : s;
    }
    return out;
  }

  function forward(img28) {
    // normalise: /255 then (x-mean)/std
    const inp = new Float32Array(28 * 28);
    for (let i = 0; i < 784; i++) inp[i] = ((img28[i] / 255) - meta.mean) / meta.std;
    let a = inp, cin = 1, H = 28, W = 28;
    for (let i = 0; i < layers.length; i++) {
      const L = layers[i];
      if (L.op === 'conv') { a = conv3x3(a, cin, H, W, L); cin = L.cout; }
      else if (L.op === 'relu') { a = relu(a); }
      else if (L.op === 'pool') { a = pool2(a, cin, H, W); H = (H / 2) | 0; W = (W / 2) | 0; }
      else if (L.op === 'fc') {
        const next = layers[i + 1];
        a = dense(a, L, next && next.op === 'relu');
        if (next && next.op === 'relu') i++;
      }
    }
    return a;
  }

  function predict(img28) {
    const logits = forward(img28);
    let max = -Infinity;
    for (const v of logits) if (v > max) max = v;
    let sum = 0;
    const p = Array.from(logits, v => Math.exp(v - max));
    for (const v of p) sum += v;
    let best = 0;
    for (let i = 1; i < p.length; i++) if (p[i] > p[best]) best = i;
    return { label: best, conf: p[best] / sum, probs: p.map(v => v / sum) };
  }
  return { predict, forward };
}

const AR = '\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669';
export const toArabicIndic = n => AR[n] ?? '';

/* ------------------------------------------------------------- read number */
export function readNumber(gray, w, h, model, opts = {}) {
  const seg = segmentNumber(gray, w, h, opts);
  const byRow = new Map();
  seg.boxes.forEach((b, i) => {
    if (!byRow.has(b.row)) byRow.set(b.row, []);
    byRow.get(b.row).push(i);
  });
  const lines = [];
  for (const row of Array.from(byRow.keys()).sort((a, b) => a - b)) {
    const idx = byRow.get(row).sort((a, b) => seg.boxes[a].x - seg.boxes[b].x);
    const digits = idx.map(i => {
      const img28 = preprocessDigitCrop(seg.crops[i]);
      const r = model.predict(img28);
      return { box: seg.boxes[i], crop: seg.crops[i], img28, label: r.label, conf: r.conf, probs: r.probs };
    });
    lines.push({
      row, digits,
      text: digits.map(d => toArabicIndic(d.label)).join(''),
      ascii: digits.map(d => d.label).join(''),
    });
  }
  return { lines, seg };
}
