// A polygon cut by an axis-aligned box, without the general polygon clipper.
//
// The network analysis asks many local questions of one very large polygon (the whole spine as
// habitat): what remains of this core, does this piece reach that one, what does a disturbance
// here leave. The general clipper sweeps every edge of the large polygon for each question. A
// box is simple enough to cut by walking each ring once, so the questions are put to the small
// piece of the polygon near them instead. Internal to dfm-core.
//
// Invariants (test/boxclip.test.mjs):
//   BX1 insideBox(f, box) is f ∩ box and outsideBox(f, box) is f \ box, as the general clipper
//       gives them: the same area to rounding, the same number of parts.
//   BX2 Every vertex of the result is a vertex of f, a point where an edge of f crosses the
//       box's edge, or a corner of the box.
//   BX3 No guessing: when a vertex lies exactly on the box's edge line, a crossing passes
//       through a corner, or two crossings coincide, the answer is `undefined` and the caller
//       uses the general clipper. An empty result is `null`.
import * as turf from './turf.mjs';

const polygonsOf = f => (f.geometry.type === 'Polygon' ? [f.geometry.coordinates] : f.geometry.coordinates);
/** Even-odd test of a point against a list of rings. */
function within(x, y, rings) {
  let inside = false;
  for (const ring of rings) for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i], [xj, yj] = ring[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
const signedArea = ring => { let a = 0; for (let i = 1; i < ring.length; i++) a += ring[i - 1][0] * ring[i][1] - ring[i][0] * ring[i - 1][1]; return a / 2; };

/** Rings that do not touch or cross, as polygons by nesting depth (even: outer; odd: hole). */
function assemble(rings) {
  if (!rings.length) return null;
  const info = rings.map(ring => ({ring, area: Math.abs(signedArea(ring)), depth: 0}));
  for (const a of info) for (const b of info) if (a !== b && b.area > a.area && within(a.ring[0][0], a.ring[0][1], [b.ring])) a.depth++;
  const outers = info.filter(r => r.depth % 2 === 0).map(r => ({...r, holes: []}));
  for (const h of info.filter(r => r.depth % 2 === 1)) {
    let home = null;
    for (const o of outers) if (o.depth === h.depth - 1 && o.area > h.area && within(h.ring[0][0], h.ring[0][1], [o.ring]) && (!home || o.area < home.area)) home = o;
    if (!home) return undefined;
    home.holes.push(h.ring);
  }
  const coordinates = outers.map(o => [o.ring, ...o.holes]);
  return coordinates.length === 1 ? turf.polygon(coordinates[0]) : turf.feature({type: 'MultiPolygon', coordinates});
}

function cutByBox(f, box, keepInside) {
  if (!f) return null;
  const [x0, y0, x1, y1] = box;
  if (!(x1 > x0 && y1 > y0)) return undefined;
  const rings = polygonsOf(f).flat();
  const w = x1 - x0, h = y1 - y0;
  /** Position along the box's edge, counter-clockwise from the south-west corner, in [0, 4). */
  const along = ([x, y], side) => (side === 0 ? (x - x0) / w : side === 1 ? 1 + (y - y0) / h : side === 2 ? 2 + (x1 - x) / w : 3 + (y1 - y) / h);
  const closedRings = [], chains = [], crossings = [];
  for (const ring of rings) {
    const n = ring.length - 1; // closed: ring[n] equals ring[0]
    if (n < 3) return undefined;
    // Where each vertex lies: 0 inside, else which sides of the box it is beyond.
    const code = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const x = ring[i][0], y = ring[i][1];
      if (x === x0 || x === x1 || y === y0 || y === y1) return undefined; // BX3
      code[i] = (x < x0 ? 1 : x > x1 ? 2 : 0) | (y < y0 ? 4 : y > y1 ? 8 : 0);
    }
    // The crossings of the box's edge, in order along the ring.
    const events = [];
    for (let i = 0; i < n; i++) {
      const i2 = i + 1 === n ? 0 : i + 1, ca = code[i], cb = code[i2];
      if ((ca | cb) === 0 || (ca & cb) !== 0) continue; // both inside, or both beyond one side
      const a = ring[i], b = ring[i2];
      // Liang-Barsky: the stretch of a..b inside the box, as t0..t1, and the sides it enters and leaves by.
      const dx = b[0] - a[0], dy = b[1] - a[1];
      let t0 = 0, t1 = 1, sideIn = -1, sideOut = -1, miss = false;
      for (let c = 0; c < 4; c++) {
        const p = c === 0 ? -dx : c === 1 ? dx : c === 2 ? -dy : dy, q = c === 0 ? a[0] - x0 : c === 1 ? x1 - a[0] : c === 2 ? a[1] - y0 : y1 - a[1], side = c === 0 ? 3 : c === 1 ? 1 : c === 2 ? 0 : 2;
        if (p === 0) { if (q < 0) miss = true; continue; }
        const t = q / p;
        if (p < 0) { if (t > t0) { t0 = t; sideIn = side; } else if (t === t0 && sideIn >= 0) return undefined; }
        else if (t < t1) { t1 = t; sideOut = side; } else if (t === t1 && sideOut >= 0) return undefined;
      }
      if (miss || t0 > t1) continue;
      if (t0 === t1) return undefined; // through a corner
      const at = (t, side) => {
        const p = [a[0] + t * dx, a[1] + t * dy];
        if (side === 0) p[1] = y0; else if (side === 2) p[1] = y1; else if (side === 1) p[0] = x1; else p[0] = x0;
        if (p[0] < x0 || p[0] > x1 || p[1] < y0 || p[1] > y1) return null;
        return p;
      };
      if (ca !== 0) { // enters
        if (sideIn < 0) return undefined;
        const p = at(t0, sideIn); if (!p) return undefined;
        events.push({p, entering: true, t: along(p, sideIn), edge: i});
      }
      if (cb !== 0) { // leaves
        if (sideOut < 0) return undefined;
        const p = at(t1, sideOut); if (!p) return undefined;
        events.push({p, entering: false, t: along(p, sideOut), edge: i});
      }
    }
    if (!events.length) {
      if ((code[0] === 0) === keepInside) closedRings.push(ring);
      continue;
    }
    // Chains: from one crossing to the next, on the side that is kept, with the ring's own
    // vertices between them.
    const m = events.length, start = events.findIndex(e => e.entering === keepInside);
    if (start < 0 || m % 2) return undefined;
    for (let s = 0; s < m; s += 2) {
      const from = events[(start + s) % m], to = events[(start + s + 1) % m];
      if (from.entering !== keepInside || to.entering === keepInside) return undefined;
      const wraps = start + s + 1 >= m && (start + s) % m > (start + s + 1) % m;
      const count = wraps ? to.edge + n - from.edge : to.edge - from.edge;
      const points = [from.p];
      for (let c = 1; c <= count; c++) points.push(ring[(from.edge + c) % n]);
      points.push(to.p);
      const chain = {points, from, to};
      chains.push(chain); crossings.push(from, to); from.chain = chain; to.chain = chain;
    }
  }
  if (!crossings.length) {
    // The box's edge is wholly inside or wholly outside the polygon.
    const boxRing = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]];
    return assemble(within(x0, y0, rings) ? [boxRing, ...closedRings] : closedRings);
  }
  if (crossings.length % 2) return undefined;
  crossings.sort((p, q) => p.t - q.t);
  for (let i = 1; i < crossings.length; i++) if (crossings[i].t === crossings[i - 1].t) return undefined;
  // Stretches of the box's edge between crossings are alternately inside and outside the polygon.
  const k = crossings.length, mid = (crossings[0].t + crossings[1].t) / 2;
  const point = t => { const side = Math.floor(t) % 4, u = t - Math.floor(t); return side === 0 ? [x0 + u * w, y0] : side === 1 ? [x1, y0 + u * h] : side === 2 ? [x1 - u * w, y1] : [x0, y1 - u * h]; };
  const [mx, my] = point(mid);
  const firstInside = within(mx, my, rings);
  // partner[i]: the crossing at the other end of the polygon-side stretch that starts or ends at i.
  for (let i = 0; i < k; i++) {
    const forward = (i % 2 === 0) === firstInside; // stretch i..i+1 is inside the polygon
    crossings[i].index = i; crossings[i].partner = forward ? (i + 1) % k : (i - 1 + k) % k; crossings[i].forward = forward;
  }
  const corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
  const result = [...closedRings];
  const used = new Set();
  for (const first of chains) {
    if (used.has(first)) continue;
    const ring = [];
    let chain = first, end = first.to, guard = 0;
    for (;;) {
      if (used.has(chain) || guard++ > chains.length) return undefined;
      used.add(chain);
      const pts = end === chain.to ? chain.points : chain.points.slice().reverse();
      for (const p of pts) ring.push(p);
      // Along the box's edge to the partner crossing, passing any corners between.
      const next = crossings[end.partner];
      let from = end.t, to = next.t;
      if (end.forward) { if (to < from) to += 4; for (let c = Math.floor(from) + 1; c <= Math.floor(to); c++) if (c !== to) ring.push(corners[c % 4]); }
      else { if (to > from) to -= 4; for (let c = Math.ceil(from) - 1; c >= Math.ceil(to); c--) if (c !== to) ring.push(corners[((c % 4) + 4) % 4]); }
      chain = next.chain; end = next === chain.from ? chain.to : chain.from;
      if (chain === first) { if (next !== first.from) return undefined; break; }
    }
    ring.push(ring[0]);
    if (ring.length < 4) return undefined;
    result.push(ring);
  }
  return assemble(result);
}

/** f ∩ box. `null` when empty; `undefined` when the box must go to the general clipper (BX3). */
export const insideBox = (f, box) => cutByBox(f, box, true);
/** f \ box, with the same two special answers. */
export const outsideBox = (f, box) => cutByBox(f, box, false);

const PAD = 1e-6; // degrees, about 0.1 m: the box stands clear of the small shape's own edge
/** The part of `f` near `small` (inside its bounding box, padded); `f` itself when BX3 applies. */
export function near(f, small, box = turf.bbox(small)) {
  if (!f) return null;
  const cut = insideBox(f, [box[0] - PAD, box[1] - PAD, box[2] + PAD, box[3] + PAD]);
  return cut === undefined ? f : cut;
}
/** turf.booleanIntersects(large, small), asked of the part of `large` near `small`. */
export function meets(large, small, box) {
  const piece = near(large, small, box);
  return piece ? turf.booleanIntersects(piece, small) : false;
}
