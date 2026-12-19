// Spine lines from elevation (DFM Build Spec, "Any topography").
//
//   linesFromElevation(grid, options)   streams with their Strahler order, ridge lines, and saddle
//                                       links between neighboring headwaters, from a grid of
//                                       elevations. The lines are a draft for a steward to
//                                       review: input to deriveSpine, never a check result.
//
// A river network is a terrain-routed tree, so it can be read off the terrain. Method: fill
// closed depressions so every cell drains to the grid's edge (priority-flood with a small
// gradient across each flat; Barnes, Lehman and Mulla 2014), send each cell's flow to its
// steepest downhill neighbor of eight (D8; O'Callaghan and Mark 1984), count the cells draining
// through each cell, and call a cell a stream where that area reaches a recorded threshold.
// Ridges are the same reading of the terrain turned upside down. A saddle link crosses the lowest
// pass on the divide between two headwater catchments.
//
// Invariants (tests in test/terrain.test.mjs):
//   EL1 The grid is rows of elevations in meters, north row first, on a regular WGS84 grid:
//       {west, south, cellDeg, cols, rows, values}, with optional nodata. From 3 x 3 to
//       MAX_CELLS cells and no wider than the engine's extent limit. Anything else is
//       'incomplete' with reasons, never a thrown error (I7).
//   EL2 options.streamAreaM2 (the area that must drain to a cell for it to be a stream) is
//       required with options.streamAreaSource: the threshold decides where streams begin, so
//       it is recorded, never defaulted.
//   EL3 Every cell drains: after filling, each cell with data has a path of non-increasing filled
//       elevation to the edge of the data. Flow never enters a cell without data.
//   EL4 Streams form a forest: each stream line runs from a head or a junction down to the next
//       junction or the edge, lines meet exactly at shared coordinates, and none crosses
//       another. stream_order is Strahler order: 1 at a head; where lines join, the highest
//       order, plus one when two or more of that order join. Order never decreases downstream.
//   EL5 A stream line's drainage_m2 is the area draining to its lower end, and is at least the
//       threshold. A larger threshold never adds a stream cell.
//   EL6 Ridges (options.ridges, default true) are lines of kind 'ridge' along the crests, by the
//       same method on the inverted terrain with options.ridgeAreaM2 (default: the stream
//       threshold). A ridge and a stream never share a cell.
//   EL7 Saddle links (options.saddles, a count, default 0) are lines of kind 'saddle' from one
//       stream head's reach up over the lowest pass on the divide and down to a neighboring
//       head's reach, lowest climb first. Each ends on a stream line's own coordinates, and no
//       two join the same pair of headwater catchments.
//   EL8 Flat and filled ground is reported, not hidden: summary.filledShare is the share of cells
//       raised by filling, and a warning is given when it passes FLAT_WARN_SHARE, because lines
//       there follow the fill and not the ground.
//   EL10 lineAgreement compares two sets of lines by length: the share of each set that lies within
//       toleranceM of the other. Identical sets agree fully both ways; sets farther apart than the
//       tolerance agree nowhere. With a bbox, only length inside it (less edgeM from each edge)
//       is counted, because a grid's streams are cut off at its edge. It measures position only:
//       it says nothing of which line is right.
//   EL9 Every line has a unique dfm_id, at least two distinct points and coordinates rounded to
//       1e-7 degrees, and the output is valid input to deriveSpine. Deterministic (I8).

import {canonicalHashSync} from './hash.mjs';
import {LIMITS} from './connectivity.mjs';

export const TERRAIN_VERSION = 'dfm-terrain-0.1.0';
export const MAX_CELLS = 400000;
export const FLAT_WARN_SHARE = 0.25;
const MAX_SADDLES = 50;
const M_PER_DEG = (2 * Math.PI * 6371008.8) / 360;
const EPS = 1e-4; // meters added per cell across a filled flat, so flow has a direction
// Eight neighbors, clockwise from north; ties in steepness go to the first.
const DR = [-1, -1, 0, 1, 1, 1, 0, -1], DC = [0, 1, 1, 1, 0, -1, -1, -1];
const hasText = s => typeof s === 'string' && s.trim().length > 0;
const round7 = v => Math.round(v * 1e7) / 1e7;

/** A binary min-heap of cell indexes keyed by (elevation, order of arrival). */
class Heap {
  constructor(key) { this.key = key; this.items = []; this.seq = new Map(); this.n = 0; }
  less(a, b) { const ka = this.key[a], kb = this.key[b]; return ka < kb || (ka === kb && this.seq.get(a) < this.seq.get(b)); }
  push(x) {
    this.seq.set(x, this.n++);
    const h = this.items; let i = h.length; h.push(x);
    while (i > 0) { const p = (i - 1) >> 1; if (!this.less(h[i], h[p])) break; [h[i], h[p]] = [h[p], h[i]]; i = p; }
  }
  pop() {
    const h = this.items, top = h[0], last = h.pop();
    if (h.length) {
      h[0] = last; let i = 0;
      for (;;) {
        const l = 2 * i + 1, r = l + 1; let m = i;
        if (l < h.length && this.less(h[l], h[m])) m = l;
        if (r < h.length && this.less(h[r], h[m])) m = r;
        if (m === i) break;
        [h[i], h[m]] = [h[m], h[i]]; i = m;
      }
    }
    return top;
  }
  get size() { return this.items.length; }
}

function validate(grid, options) {
  const errors = [];
  const g = grid ?? {};
  for (const k of ['west', 'south', 'cellDeg']) if (!Number.isFinite(g[k])) errors.push(`grid.${k} must be a number (WGS84 degrees).`);
  for (const k of ['cols', 'rows']) if (!Number.isInteger(g[k]) || g[k] < 3) errors.push(`grid.${k} must be a whole number of at least 3.`);
  if (errors.length) return errors;
  if (!(g.cellDeg > 0)) errors.push('grid.cellDeg must be above 0.');
  const n = g.cols * g.rows;
  if (n > MAX_CELLS) errors.push(`The grid has ${n.toLocaleString('en-US')} cells; this function reads at most ${MAX_CELLS.toLocaleString('en-US')}. Use a coarser grid or a smaller area.`);
  if (!(Array.isArray(g.values) || ArrayBuffer.isView(g.values)) || g.values.length !== n) errors.push(`grid.values must hold cols x rows = ${n} elevations, north row first.`);
  if (g.nodata != null && !Number.isFinite(g.nodata)) errors.push('grid.nodata must be a number.');
  if (errors.length) return errors;
  const north = g.south + g.rows * g.cellDeg, east = g.west + g.cols * g.cellDeg;
  if (!(g.west >= -180 && east <= 180 && g.south >= -85 && north <= 85)) errors.push('The grid must lie within longitude -180 to 180 and latitude -85 to 85.');
  if (g.cols * g.cellDeg > LIMITS.extentDegrees || g.rows * g.cellDeg > LIMITS.extentDegrees) errors.push(`The grid spans more than ${LIMITS.extentDegrees}° (about 50 km); use a smaller area.`);
  let data = 0;
  for (let i = 0; i < n; i++) {
    const v = g.values[i];
    if (v === g.nodata || v === null) continue;
    if (!Number.isFinite(v) || v < -12000 || v > 9000) { errors.push(`grid.values[${i}] is ${v}; elevations are meters between -12,000 and 9,000, or the nodata value.`); break; }
    data++;
  }
  if (!errors.length && data < 9) errors.push('The grid has fewer than nine cells with data.');
  const o = options ?? {};
  if (!(Number.isFinite(o.streamAreaM2) && o.streamAreaM2 > 0)) errors.push('options.streamAreaM2 is required: the area in square meters that must drain to a cell for it to be a stream.');
  if (!hasText(o.streamAreaSource)) errors.push('options.streamAreaSource must record where the stream threshold comes from, such as a comparison with mapped streams.');
  if (o.ridgeAreaM2 != null && !(Number.isFinite(o.ridgeAreaM2) && o.ridgeAreaM2 > 0)) errors.push('options.ridgeAreaM2 must be an area in square meters above 0.');
  if (o.ridges != null && typeof o.ridges !== 'boolean') errors.push('options.ridges must be true or false.');
  if (o.saddles != null && !(Number.isInteger(o.saddles) && o.saddles >= 0 && o.saddles <= MAX_SADDLES)) errors.push(`options.saddles must be a whole number from 0 to ${MAX_SADDLES}.`);
  return errors;
}

/**
 * Fill, route and accumulate one surface. `z` is a Float64Array with NaN where there is no data.
 * Returns {filled, to, acc, order}: filled elevations, each cell's receiver (-1 at an outlet),
 * cells draining through each cell (itself included), and the cells from highest to lowest.
 */
export function route(z, cols, rows, dx, dy) {
  const n = cols * rows, filled = new Float64Array(n).fill(NaN), closed = new Uint8Array(n);
  const heap = new Heap(filled);
  const ok = i => !Number.isNaN(z[i]);
  // Outlets: cells with data on the grid's edge or beside a cell without data.
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const i = r * cols + c;
    if (!ok(i)) continue;
    let edge = r === 0 || c === 0 || r === rows - 1 || c === cols - 1;
    for (let k = 0; k < 8 && !edge; k++) if (!ok((r + DR[k]) * cols + c + DC[k])) edge = true;
    if (edge) { filled[i] = z[i]; closed[i] = 1; heap.push(i); }
  }
  while (heap.size) {
    const i = heap.pop(), r = (i / cols) | 0, c = i - r * cols;
    for (let k = 0; k < 8; k++) {
      const rr = r + DR[k], cc = c + DC[k];
      if (rr < 0 || cc < 0 || rr >= rows || cc >= cols) continue;
      const j = rr * cols + cc;
      if (closed[j] || !ok(j)) continue;
      filled[j] = Math.max(z[j], filled[i] + EPS); closed[j] = 1; heap.push(j);
    }
  }
  // D8 on the filled surface: the steepest drop per meter. Every cell that is not an outlet has a lower neighbor.
  const to = new Int32Array(n).fill(-1), dist = [dy, Math.hypot(dx, dy), dx, Math.hypot(dx, dy), dy, Math.hypot(dx, dy), dx, Math.hypot(dx, dy)];
  for (let i = 0; i < n; i++) {
    if (!ok(i)) continue;
    const r = (i / cols) | 0, c = i - r * cols;
    let best = -1, steep = 0;
    for (let k = 0; k < 8; k++) {
      const rr = r + DR[k], cc = c + DC[k];
      if (rr < 0 || cc < 0 || rr >= rows || cc >= cols) continue;
      const j = rr * cols + cc;
      if (!ok(j)) continue;
      const s = (filled[i] - filled[j]) / dist[k];
      if (s > steep) { steep = s; best = j; }
    }
    to[i] = best; // -1 only at an outlet with no lower neighbor; an edge cell with one drains to it
  }
  const order = [];
  for (let i = 0; i < n; i++) if (ok(i)) order.push(i);
  order.sort((a, b) => filled[b] - filled[a] || a - b);
  const acc = new Float64Array(n);
  for (const i of order) { acc[i] += 1; if (to[i] >= 0) acc[to[i]] += acc[i]; }
  return {filled, to, acc, order};
}

/** Douglas-Peucker on cell indexes turned to [x, y] meters; pinned cells are always kept. */
function simplify(cells, xy, tolerance, pinned) {
  if (cells.length <= 2) return cells;
  const keep = new Uint8Array(cells.length); keep[0] = keep[cells.length - 1] = 1;
  cells.forEach((c, i) => { if (pinned.has(c)) keep[i] = 1; });
  const stack = []; let last = 0;
  for (let i = 1; i < cells.length; i++) if (keep[i]) { stack.push([last, i]); last = i; }
  while (stack.length) {
    const [a, b] = stack.pop();
    if (b - a < 2) continue;
    const [ax, ay] = xy(cells[a]), [bx, by] = xy(cells[b]), len = Math.hypot(bx - ax, by - ay) || 1;
    let far = -1, most = tolerance;
    for (let i = a + 1; i < b; i++) { const [px, py] = xy(cells[i]); const d = Math.abs((bx - ax) * (ay - py) - (ax - px) * (by - ay)) / len; if (d > most) { most = d; far = i; } }
    if (far >= 0) { keep[far] = 1; stack.push([a, far], [far, b]); }
  }
  return cells.filter((_, i) => keep[i]);
}

/**
 * Trace the channel network of one routed surface: cells where at least `minCells` drain through.
 * Returns segments [{cells, order, accEnd, head}] from upstream to downstream, each from a head or
 * a junction to the next junction or outlet (the junction cell is the last cell of the segment
 * above it and the first of the one below), with Strahler orders.
 */
function channels({to, acc, order}, minCells) {
  const n = to.length, on = new Uint8Array(n), up = new Uint8Array(n), strahler = new Uint8Array(n);
  for (let i = 0; i < n; i++) if (acc[i] >= minCells) on[i] = 1;
  for (let i = 0; i < n; i++) if (on[i] && to[i] >= 0 && on[to[i]]) up[to[i]]++;
  // Strahler order, cells from highest to lowest so every tributary is ordered before its confluence.
  const top = new Uint8Array(n), ties = new Uint8Array(n);
  for (const i of order) {
    if (!on[i]) continue;
    strahler[i] = up[i] === 0 ? 1 : top[i] + (ties[i] >= 2 ? 1 : 0);
    const j = to[i];
    if (j >= 0 && on[j]) { if (strahler[i] > top[j]) { top[j] = strahler[i]; ties[j] = 1; } else if (strahler[i] === top[j]) ties[j]++; }
  }
  const segments = [];
  for (const i of order) {
    if (!on[i] || !(up[i] === 0 || up[i] >= 2)) continue; // a segment starts at a head or a junction
    const cells = [i]; let c = i;
    while (to[c] >= 0 && on[to[c]]) { c = to[c]; cells.push(c); if (up[c] >= 2) break; }
    if (cells.length >= 2) segments.push({cells, order: strahler[i], accEnd: acc[c], head: up[i] === 0});
  }
  return {on, segments};
}

/**
 * Stream lines, ridge lines and saddle links from an elevation grid (EL1-EL9).
 * @param {{west: number, south: number, cellDeg: number, cols: number, rows: number, values: ArrayLike<number>, nodata?: number}} grid
 * @param {{streamAreaM2: number, streamAreaSource: string, ridges?: boolean, ridgeAreaM2?: number, saddles?: number}} options
 * @returns {{engine, inputChecksum, status, reasons, warnings, streams?, connectors?, summary?, parameters?, limitations?}}
 */
export function linesFromElevation(grid, options) {
  let base;
  try { base = {engine: TERRAIN_VERSION, inputChecksum: canonicalHashSync({grid: grid ? {...grid, values: Array.from(grid.values ?? [])} : null, options: options ?? null})}; }
  catch { base = {engine: TERRAIN_VERSION, inputChecksum: null}; }
  let errors;
  try { errors = validate(grid, options); } catch (e) { errors = [`Invalid input: ${e.message}`]; }
  if (errors.length) return {...base, status: 'incomplete', reasons: errors, warnings: []};
  try {
    const {west, south, cellDeg, cols, rows} = grid, n = cols * rows, north = south + rows * cellDeg;
    const dy = cellDeg * M_PER_DEG, dx = dy * Math.cos(((south + north) / 2) * Math.PI / 180), cellM2 = dx * dy;
    const z = new Float64Array(n);
    let lo = Infinity, hi = -Infinity, data = 0;
    for (let i = 0; i < n; i++) { const v = grid.values[i]; if (v === grid.nodata || v === null) z[i] = NaN; else { z[i] = v; data++; if (v < lo) lo = v; if (v > hi) hi = v; } }
    const warnings = [];
    const lonLat = i => { const r = (i / cols) | 0, c = i - r * cols; return [round7(west + (c + 0.5) * cellDeg), round7(north - (r + 0.5) * cellDeg)]; };
    const xy = i => { const r = (i / cols) | 0, c = i - r * cols; return [c * dx, -r * dy]; };
    const minCells = Math.max(1, options.streamAreaM2 / cellM2);
    if (minCells < 4) warnings.push(`The stream threshold is under four cells (${Math.round(cellM2).toLocaleString('en-US')} m² each); lines this fine follow the grid more than the ground.`);

    const down = route(z, cols, rows, dx, dy);
    let raised = 0;
    for (let i = 0; i < n; i++) if (!Number.isNaN(z[i]) && down.filled[i] > z[i] + EPS / 2) raised++;
    const filledShare = raised / data;
    if (filledShare > FLAT_WARN_SHARE) warnings.push(`${Math.round(filledShare * 100)} percent of the grid is flat or lies in closed depressions that were filled to make it drain. Lines there follow the fill, not the ground: check them against what is on the land, or map swales, levees and field margins as links instead.`);
    const net = channels(down, minCells);
    if (!net.segments.length) warnings.push('No cell drains as much as the stream threshold, so no stream is drawn. Lower options.streamAreaM2, or map this ground\'s lines as links.');

    // EL7: saddle links between neighboring headwater catchments, found before lines are simplified so their ends can be pinned.
    const pinned = new Set(), saddleLines = [];
    const want = options.saddles ?? 0;
    if (want > 0 && net.segments.length > 1) {
      // Label each cell with the stream segment its flow first reaches; each stream cell with its own segment.
      const label = new Int32Array(n).fill(-1);
      net.segments.forEach((s, k) => s.cells.forEach((c, m) => { if (m < s.cells.length - 1 || label[c] < 0) label[c] = k; }));
      for (let q = down.order.length - 1; q >= 0; q--) { const i = down.order[q]; if (label[i] < 0 && down.to[i] >= 0) label[i] = label[down.to[i]]; }
      const next = new Map(net.segments.map((s, k) => [s.cells[0], k])); // segment starting at a junction cell
      const below = k => next.get(net.segments[k].cells.at(-1)) ?? -1;
      const best = new Map();
      for (let i = 0; i < n; i++) {
        const a = label[i];
        if (a < 0 || !net.segments[a].head) continue;
        const r = (i / cols) | 0, c = i - r * cols;
        for (const [rr, cc] of [[r, c + 1], [r + 1, c]]) {
          if (rr >= rows || cc >= cols) continue;
          const j = rr * cols + cc, b = label[j];
          if (b < 0 || b === a || !net.segments[b].head || (below(a) >= 0 && below(a) === below(b))) continue; // siblings already meet just downstream
          const key = a < b ? `${a}|${b}` : `${b}|${a}`, pass = Math.max(z[i], z[j]);
          const was = best.get(key);
          if (!was || pass < was.pass) best.set(key, {pass, p: a < b ? i : j, q: a < b ? j : i});
        }
      }
      const walk = i => { const path = [i]; let c = i; while (!net.on[c] && down.to[c] >= 0) { c = down.to[c]; path.push(c); } return path; };
      const candidates = [];
      for (const [key, {pass, p, q}] of best) {
        const pa = walk(p), pb = walk(q), endA = pa.at(-1), endB = pb.at(-1);
        if (!net.on[endA] || !net.on[endB] || endA === endB) continue;
        candidates.push({key, pass, climb: pass - Math.max(z[endA], z[endB]), cells: [...pa.reverse(), ...pb]});
      }
      candidates.sort((a, b) => a.climb - b.climb || (a.key < b.key ? -1 : 1));
      for (const s of candidates.slice(0, want)) { pinned.add(s.cells[0]); pinned.add(s.cells.at(-1)); saddleLines.push(s); }
      if (candidates.length < want) warnings.push(`Only ${candidates.length} saddle link${candidates.length === 1 ? '' : 's'} could be drawn between neighboring headwaters; ${want} were asked for.`);
    }

    const tolerance = Math.min(dx, dy) * 0.5;
    const toLine = cells => { const pts = simplify(cells, xy, tolerance, pinned).map(lonLat); return pts.filter((p, i) => i === 0 || p[0] !== pts[i - 1][0] || p[1] !== pts[i - 1][1]); };
    const feature = (coords, properties) => ({type: 'Feature', geometry: {type: 'LineString', coordinates: coords}, properties});
    // Junction cells are pinned so lines that meet share a coordinate exactly (EL4).
    for (const s of net.segments) { pinned.add(s.cells[0]); pinned.add(s.cells.at(-1)); }
    const streams = net.segments.map((s, k) => feature(toLine(s.cells), {dfm_id: `stream-${k + 1}`, stream_order: s.order, drainage_m2: Math.round(s.accEnd * cellM2), derived: true}));

    const connectors = [];
    let ridgeCells = 0;
    if (options.ridges !== false) {
      const zi = new Float64Array(n);
      for (let i = 0; i < n; i++) zi[i] = -z[i];
      const upside = route(zi, cols, rows, dx, dy);
      const ridgeMin = Math.max(1, (options.ridgeAreaM2 ?? options.streamAreaM2) / cellM2);
      // EL6: a cell cannot be both crest and channel; the stream wins, and a ridge is cut there.
      const crest = {...upside, acc: upside.acc.map((a, i) => (net.on[i] ? 0 : a))};
      const ridgeNet = channels(crest, ridgeMin);
      const ridgePins = new Set(ridgeNet.segments.flatMap(s => [s.cells[0], s.cells.at(-1)]));
      ridgeNet.segments.forEach((s, k) => {
        const pts = simplify(s.cells, xy, tolerance, ridgePins).map(lonLat);
        if (pts.length >= 2) { connectors.push(feature(pts, {dfm_id: `ridge-${k + 1}`, kind: 'ridge', derived: true})); ridgeCells += s.cells.length; }
      });
    }
    saddleLines.forEach((s, k) => connectors.push(feature(toLine(s.cells), {dfm_id: `saddle-${k + 1}`, kind: 'saddle', pass_elevation_m: Math.round(s.pass * 10) / 10, climb_m: Math.round(s.climb * 10) / 10, derived: true})));

    return {
      ...base, status: 'ok', reasons: [], warnings,
      streams, connectors,
      summary: {
        cols, rows, cells: data, cellWidthM: Math.round(dx * 10) / 10, cellHeightM: Math.round(dy * 10) / 10, reliefM: Math.round((hi - lo) * 10) / 10, filledShare: Math.round(filledShare * 1e4) / 1e4,
        streams: streams.length, highestOrder: streams.reduce((m, f) => Math.max(m, f.properties.stream_order), 0), ridges: connectors.filter(f => f.properties.kind === 'ridge').length, saddles: saddleLines.length,
      },
      parameters: {streamAreaM2: options.streamAreaM2, streamAreaSource: options.streamAreaSource, ridges: options.ridges !== false, ridgeAreaM2: options.ridgeAreaM2 ?? options.streamAreaM2, saddles: want},
      limitations: [
        'The lines are read from the elevations supplied: a coarse or smoothed grid misses small streams, and culverts, ditches, drains and dams are not in it.',
        'Where a stream begins depends on the threshold recorded. Compare the lines with mapped streams or the ground before relying on them.',
        'Ridge lines and saddle links are where the terrain would carry a link; whether habitat is there, and how wide, is for the steward to map.',
        'A draft for review and for deriveSpine. It is not a hydrologic model and says nothing of flow, flooding or water rights.',
      ],
    };
  } catch (e) {
    return {...base, status: 'incomplete', reasons: [`Terrain engine error: ${e.message}`], warnings: []};
  }
}

const lineParts = f => (f?.geometry?.type === 'LineString' ? [f.geometry.coordinates] : f?.geometry?.type === 'MultiLineString' ? f.geometry.coordinates : []);
/**
 * How well two sets of lines agree in position (EL10): for instance streams read from elevation
 * against streams a state has mapped, to choose and record a stream threshold.
 * @param {object[]} lines GeoJSON LineString or MultiLineString features (WGS84)
 * @param {object[]} reference the lines to compare them with
 * @param {{toleranceM: number, bbox?: number[], edgeM?: number}} options bbox as [west, south, east, north]
 * @returns {{engine, status, reasons, toleranceM?, lines?: {lengthM, nearM, share}, reference?: {lengthM, nearM, share}}}
 */
export function lineAgreement(lines, reference, options) {
  const base = {engine: TERRAIN_VERSION}, errors = [], o = options ?? {};
  if (!Array.isArray(lines) || !Array.isArray(reference)) errors.push('lines and reference must be lists of GeoJSON line features.');
  if (!(Number.isFinite(o.toleranceM) && o.toleranceM >= 1 && o.toleranceM <= 1000)) errors.push('options.toleranceM must be between 1 and 1,000 m.');
  if (o.bbox != null && !(Array.isArray(o.bbox) && o.bbox.length === 4 && o.bbox.every(Number.isFinite) && o.bbox[0] < o.bbox[2] && o.bbox[1] < o.bbox[3])) errors.push('options.bbox must be [west, south, east, north].');
  if (o.edgeM != null && !(Number.isFinite(o.edgeM) && o.edgeM >= 0)) errors.push('options.edgeM must be 0 or more meters.');
  if (errors.length) return {...base, status: 'incomplete', reasons: errors};
  try {
    const all = [...lines, ...reference].flatMap(lineParts).flat();
    if (!all.length) return {...base, status: 'incomplete', reasons: ['Neither set holds a line.']};
    const lat0 = all.reduce((t, p) => t + p[1], 0) / all.length, k = Math.cos(lat0 * Math.PI / 180), lon0 = all[0][0];
    const toM = ([lon, lat]) => [(lon - lon0) * k * M_PER_DEG, (lat - lat0) * M_PER_DEG];
    const tol = o.toleranceM, step = Math.min(10, tol / 3), edge = o.edgeM ?? 0;
    const box = o.bbox ? [...toM([o.bbox[0], o.bbox[1]]), ...toM([o.bbox[2], o.bbox[3]])] : null;
    const inBox = p => !box || (p[0] >= box[0] + edge && p[1] >= box[1] + edge && p[0] <= box[2] - edge && p[1] <= box[3] - edge);
    // Each set as points a step apart, each standing for its share of the segment's length.
    const sample = set => {
      const pts = [];
      for (const f of set) for (const part of lineParts(f)) {
        const m = part.map(toM);
        for (let i = 1; i < m.length; i++) {
          const dx = m[i][0] - m[i - 1][0], dy = m[i][1] - m[i - 1][1], d = Math.hypot(dx, dy), n = Math.max(1, Math.ceil(d / step));
          for (let s = 0; s < n; s++) { const p = [m[i - 1][0] + dx * (s + 0.5) / n, m[i - 1][1] + dy * (s + 0.5) / n, d / n]; if (inBox(p)) pts.push(p); }
        }
      }
      return pts;
    };
    const near = (a, b) => {
      const cells = new Map();
      for (const p of b) { const key = `${Math.floor(p[0] / tol)},${Math.floor(p[1] / tol)}`; let c = cells.get(key); if (!c) cells.set(key, c = []); c.push(p); }
      // A point within the tolerance less half a step of a sample is within the tolerance of the line itself.
      const reach = tol + step / 2;
      let length = 0, hit = 0;
      for (const p of a) {
        length += p[2];
        const cx = Math.floor(p[0] / tol), cy = Math.floor(p[1] / tol);
        let found = false;
        for (let i = -2; i <= 2 && !found; i++) for (let j = -2; j <= 2 && !found; j++) for (const q of cells.get(`${cx + i},${cy + j}`) ?? []) if (Math.hypot(p[0] - q[0], p[1] - q[1]) <= reach) { found = true; break; }
        if (found) hit += p[2];
      }
      return {lengthM: Math.round(length), nearM: Math.round(hit), share: length ? Math.round((hit / length) * 1e4) / 1e4 : 0};
    };
    const A = sample(lines), B = sample(reference);
    return {...base, status: 'ok', reasons: [], toleranceM: tol, lines: near(A, B), reference: near(B, A)};
  } catch (e) {
    return {...base, status: 'incomplete', reasons: [`Terrain engine error: ${e.message}`]};
  }
}
