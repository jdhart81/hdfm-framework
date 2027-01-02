// The farm tier: hedges and reserved corners across the fields between the corridors.
//
// The old-growth spine follows water, ridges and standing forest. Farmland between its branches
// is left blank by it, and a hedge 5 to 25 m wide can never be a corridor under its minimum
// width. This module plans that ground by rules of its own. It reads a grid of what the ground
// is today and proposes hedge lines along farmed ground, from cover to cover, with a small
// reserved corner at the point of each field block that lies farthest from any cover.
//
// Invariants (test/farm.test.mjs):
//   FM1 A hedge is never corridor. The result carries `countsAsCorridor: false`, no retained
//       habitat and no landscape share, and no other function of the engine reads it. The spine's
//       minimum width is neither read nor changed here.
//   FM2 Hedges and corners are proposed on farmed ground only. Cover, open ground that is not
//       farmed (native grassland among it) and blocked ground (buildings, water) never carry one.
//   FM3 Reach: after the plan no farmed cell that can be reached over farmed ground lies farther
//       than `reachM` from cover or a proposed hedge, unless the run stopped at its limit, which
//       is then said (`complete: false`). Ground that cannot be reached is reported, not hidden.
//   FM4 Every proposed line starts at a corner or a hedge and ends at cover or at a hedge already
//       proposed: nothing hangs in the air. A corner gets a second way out, leaving at least 60
//       degrees from the first, where one exists within `maxLinkM`.
//   FM5 Roads are breaks. Of the ways that could be taken the one that crosses fewer roads is
//       taken first, whatever its length (as BR2 in barriers.mjs); a hedge is cut where a road
//       runs and the break is counted.
//   FM6 Edges first: a line costs less along cells marked as an edge (`edgeFactor`), because a
//       hedge belongs on the side of a field and not across it. Field lines inside a cell are not
//       known here: a line is right to about one cell, and its owner places it.
//   FM7 `hedgeWidthM` and `reachM` are settings with recorded sources, never findings. Without a
//       source the run is `incomplete`.
//   FM8 Deterministic: the same input and options give the same lines, in the same order.
//   FM9 Structure only. That a bird rests on a hedge, or that what it drops grows, is not
//       established by anything here.

export const FARM_VERSION = 'dfm-farm-0.1.0';
/** What a cell of the grid can be. */
export const FARM_GROUND = Object.freeze({outside: 0, farmed: 1, cover: 2, open: 3, blocked: 4, road: 5});
export const FARM_LIMITS = Object.freeze({cells: 4_000_000, corners: 4000});

const fail = reasons => ({status: 'incomplete', engine: FARM_VERSION, reasons: [].concat(reasons)});
const round = (x, p = 0) => Math.round(x * 10 ** p) / 10 ** p;
const ROAD = 1e7; // FM5: one road outweighs any length a grid can hold
const STEPS = [[0, -1], [-1, 0], [1, 0], [0, 1], [-1, -1], [1, -1], [-1, 1], [1, 1]];

/** A heap of [cost, cell], smallest first; equal costs leave by cell number (FM8). */
class Heap {
  constructor() { this.k = []; this.v = []; }
  get size() { return this.k.length; }
  less(i, j) { return this.k[i] < this.k[j] || (this.k[i] === this.k[j] && this.v[i] < this.v[j]); }
  swap(i, j) { const k = this.k[i], v = this.v[i]; this.k[i] = this.k[j]; this.v[i] = this.v[j]; this.k[j] = k; this.v[j] = v; }
  push(k, v) { let i = this.k.push(k) - 1; this.v.push(v); while (i) { const p = (i - 1) >> 1; if (!this.less(i, p)) break; this.swap(i, p); i = p; } }
  pop() {
    const k = this.k[0], v = this.v[0], n = this.k.length - 1;
    this.swap(0, n); this.k.pop(); this.v.pop();
    for (let i = 0; ;) { let m = i; for (const c of [2 * i + 1, 2 * i + 2]) if (c < n && this.less(c, m)) m = c; if (m === i) break; this.swap(i, m); i = m; }
    return [k, v];
  }
}

/**
 * Plan hedges and reserved corners across farmed ground.
 * @param {{nx: number, ny: number, cellXM: number, cellYM: number, ground: ArrayLike<number>, edges?: ArrayLike<number>}} input
 *   the grid row by row from the north-west corner; `ground` holds FARM_GROUND codes, `edges` 1 where a field edge is likely
 * @param {{reachM: number, reachSource: string, hedgeWidthM: number, hedgeWidthSource: string, cornerHa?: number, minCoverHa?: number, maxLinkM?: number, edgeFactor?: number, maxCorners?: number}} options
 * @returns {object} {status, engine, countsAsCorridor: false, lines: [{id, to, points, lengthM, roads}], corners: [{id, x, y, areaHa, ways}], summary, settings, limitations}
 *   `points` and corner places are metres east and south of the grid's north-west corner
 */
export function farmNetwork(input, options = {}) {
  const {nx, ny, cellXM: cx, cellYM: cy, ground, edges = null} = input ?? {};
  const {reachM, reachSource, hedgeWidthM, hedgeWidthSource, cornerHa = 0.25, minCoverHa = 0.5, maxLinkM = 3000, edgeFactor = 0.6, maxCorners = FARM_LIMITS.corners} = options;
  const bad = [];
  if (!Number.isInteger(nx) || !Number.isInteger(ny) || nx < 1 || ny < 1 || nx * ny > FARM_LIMITS.cells) bad.push(`The grid must be whole cells, at most ${FARM_LIMITS.cells.toLocaleString('en-US')}.`);
  if (!(cx > 0 && cy > 0 && cx <= 200 && cy <= 200)) bad.push('cellXM and cellYM must be lengths up to 200 m.');
  if (!ground || ground.length !== nx * ny) bad.push('ground must hold one code for every cell.');
  if (edges && edges.length !== nx * ny) bad.push('edges must hold one value for every cell.');
  if (!(reachM >= 2 * Math.max(cx, cy) && reachM <= 5000)) bad.push('reachM must be a distance from two cells to 5,000 m.');
  if (!(hedgeWidthM >= 1 && hedgeWidthM <= 100)) bad.push('hedgeWidthM must be a width from 1 to 100 m.');
  for (const [name, v] of [['reachSource', reachSource], ['hedgeWidthSource', hedgeWidthSource]]) if (typeof v !== 'string' || !v.trim()) bad.push(`${name} must record where the setting comes from.`);
  if (!(cornerHa > 0 && cornerHa <= 10) || !(minCoverHa >= 0) || !(maxLinkM >= reachM) || !(edgeFactor > 0 && edgeFactor <= 1) || !(Number.isInteger(maxCorners) && maxCorners >= 0 && maxCorners <= FARM_LIMITS.corners)) bad.push('cornerHa, minCoverHa, maxLinkM, edgeFactor or maxCorners is out of range.');
  if (bad.length) return fail(bad);

  const G = FARM_GROUND, N = nx * ny, cellHa = (cx * cy) / 1e4, diag = Math.hypot(cx, cy), step = [cy, cx, cx, cy, diag, diag, diag, diag];
  const near = (i, f) => { const x = i % nx, y = (i - x) / nx; for (let s = 0; s < 8; s++) { const u = x + STEPS[s][0], v = y + STEPS[s][1]; if (u >= 0 && u < nx && v >= 0 && v < ny) f(v * nx + u, s); } };
  // Patches of cover. One smaller than minCoverHa anchors nothing.
  const patch = new Int32Array(N).fill(-1); let patches = 0;
  {
    const seen = new Uint8Array(N);
    for (let i = 0; i < N; i++) if (ground[i] === G.cover && !seen[i]) {
      const cells = [i]; seen[i] = 1;
      for (let q = 0; q < cells.length; q++) near(cells[q], j => { if (ground[j] === G.cover && !seen[j]) { seen[j] = 1; cells.push(j); } });
      if (cells.length * cellHa >= minCoverHa - 1e-9) { for (const c of cells) patch[c] = patches; patches++; }
    }
  }
  const passable = i => ground[i] === G.farmed || ground[i] === G.road;
  // How far each farmed cell is from cover or a hedge, over ground a hedge could take. A diagonal
  // step never slips between two cells that cannot be passed.
  const gap = new Float64Array(N).fill(Infinity), isHedge = new Uint8Array(N);
  const squeezes = (i, j, s) => s > 3 && !passable(i + STEPS[s][0]) && !passable(i + STEPS[s][1] * nx);
  const spread = seeds => {
    const h = new Heap();
    for (const i of seeds) { gap[i] = 0; h.push(0, i); }
    while (h.size) {
      const [d, i] = h.pop();
      if (d > gap[i]) continue;
      near(i, (j, s) => { if (!passable(j) || squeezes(i, j, s)) return; const e = d + step[s]; if (e < gap[j] - 1e-9) { gap[j] = e; h.push(e, j); } });
    }
  };
  const first = []; let farmed = 0;
  for (let i = 0; i < N; i++) { if (patch[i] >= 0) first.push(i); if (ground[i] === G.farmed) farmed++; }
  spread(first);
  const count = test => { let n = 0; for (let i = 0; i < N; i++) if (ground[i] === G.farmed && test(gap[i])) n++; return n; };
  const before = count(d => d <= reachM), noWay = count(d => d === Infinity);

  // The farthest cells, kept in order without sorting the grid again for every corner.
  const far = new Heap();
  for (let i = 0; i < N; i++) if (ground[i] === G.farmed && gap[i] > reachM && gap[i] < Infinity) far.push(-gap[i], i);
  const lines = [], corners = [], owner = new Int32Array(N).fill(-1);
  // groups: patches of cover first, then one for each line
  const up = Array.from({length: patches}, (_, i) => i), root = i => { while (up[i] !== i) i = up[i] = up[up[i]]; return i; };
  const at = i => { const x = i % nx; return [(x + 0.5) * cx, ((i - x) / nx + 0.5) * cy]; };
  const cost = new Float64Array(N).fill(Infinity), walked = new Float64Array(N), from = new Int32Array(N);
  /** The best way from a cell to cover or a hedge (FM5, FM6). `away` is a direction a second way must leave alone. */
  const way = (start, away, own = -1) => {
    const touched = [start], h = new Heap(); let hit = -1;
    cost[start] = 0; walked[start] = 0; from[start] = -1; h.push(0, start);
    while (h.size) {
      const [d, i] = h.pop();
      if (d > cost[i]) continue;
      if (i !== start && (patch[i] >= 0 || isHedge[i])) { hit = i; break; }
      near(i, (j, s) => {
        if (own >= 0 && owner[j] === own) return;                                  // a second way never falls back onto the first
        const goal = patch[j] >= 0 || (isHedge[j] && j !== start);
        if ((!goal && !passable(j)) || squeezes(i, j, s)) return;
        const m = walked[i] + step[s];
        if (m > maxLinkM) return;
        if (away) { const [ax, ay] = at(start), [bx, by] = at(j), u = bx - ax, v = by - ay, r = Math.hypot(u, v); if (r > 0 && (u * away[0] + v * away[1]) / r > 0.5 + 1e-9 && r < 2 * reachM) return; }
        const e = d + step[s] * (edges && edges[j] ? edgeFactor : 1) + (ground[j] === G.road && ground[i] !== G.road ? ROAD : 0);
        if (e < cost[j] - 1e-9) { if (cost[j] === Infinity) touched.push(j); cost[j] = e; walked[j] = m; from[j] = i; h.push(e, j); }
      });
    }
    const cells = []; for (let c = hit; c >= 0; c = from[c]) cells.push(c);
    for (const c of touched) cost[c] = Infinity;
    return cells.reverse();
  };
  const lay = (cells, name) => {
    const end = cells.at(-1), to = patch[end] >= 0 ? 'cover' : 'hedge', group = patch[end] >= 0 ? patch[end] : up.length && owner[end] >= 0 ? owner[end] : -1;
    let roads = 0, metres = 0, on = []; const points = [], fresh = [];
    const close = () => { if (on.length > 1) points.push(on); on = []; };
    cells.forEach((c, k) => {
      if (ground[c] === G.road) { if (!k || ground[cells[k - 1]] !== G.road) roads++; close(); return; }
      if (on.length) metres += Math.hypot(at(c)[0] - on.at(-1)[0], at(c)[1] - on.at(-1)[1]);
      on.push(at(c));
      if (ground[c] === G.farmed && !isHedge[c]) { isHedge[c] = 1; fresh.push(c); }
    });
    close();
    const mine = up.length; up.push(mine);
    for (const c of fresh) owner[c] = mine;
    if (group >= 0 && !roads) up[root(mine)] = root(group);
    lines.push({id: name, to, points: points.map(p => straighten(p, 0.6 * Math.max(cx, cy))), lengthM: round(metres), roads});
    spread(fresh);
    return mine;
  };
  // A cell too far from everything for one link waits until nearer ones have been laid.
  let complete = true, waiting = [], laid = 0;
  for (;;) {
    if (!far.size) { if (!waiting.length || !laid) break; for (const c of waiting) far.push(-gap[c], c); waiting = []; laid = 0; }
    const [d, i] = far.pop();
    if (gap[i] <= reachM) continue;
    if (-d !== gap[i]) { far.push(-gap[i], i); continue; }
    if (corners.length >= maxCorners) { complete = false; break; }
    const one = way(i, null);
    if (one.length < 2) { waiting.push(i); continue; }
    laid++;
    const n = corners.length + 1, [x, y] = at(i), [u, v] = at(one[Math.min(one.length - 1, Math.max(1, Math.round(reachM / 2 / Math.max(cx, cy))))]), r = Math.hypot(u - x, v - y);
    const mine = lay(one, `hedge-${n}a`); let ways = 1;
    const two = way(i, [(u - x) / r, (v - y) / r], mine);
    if (two.length > 1) { const other = lay(two, `hedge-${n}b`); if (!lines.at(-1).roads || !lines.at(-2).roads) up[root(other)] = root(mine); ways = 2; }
    corners.push({id: `corner-${n}`, x: round(x, 1), y: round(y, 1), areaHa: cornerHa, ways});
  }
  if (waiting.some(i => gap[i] > reachM)) complete = false;
  const groups = new Set(); for (let i = 0; i < patches; i++) groups.add(root(i));
  const km = lines.reduce((t, l) => t + l.lengthM, 0) / 1000, hedgeHa = (km * 1000 * hedgeWidthM) / 1e4, farmedHa = farmed * cellHa, pct = n => (farmed ? round(n / farmed, 4) : 0);
  return {
    status: 'ok', engine: FARM_VERSION, countsAsCorridor: false, complete, lines, corners,
    summary: {
      farmedHa: round(farmedHa, 1), coverPatches: patches, groupsBefore: patches, groupsAfter: groups.size,
      nearBefore: pct(before), nearAfter: pct(count(d => d <= reachM)), noWayHa: round(noWay * cellHa, 1),
      hedgeKm: round(km, 1), hedgeHa: round(hedgeHa, 1), corners: corners.length, cornersHa: round(corners.length * cornerHa, 1),
      shareOfFarmed: farmedHa ? round((hedgeHa + corners.length * cornerHa) / farmedHa, 4) : 0, roadBreaks: lines.reduce((t, l) => t + l.roads, 0),
    },
    settings: {reachM, reachSource, hedgeWidthM, hedgeWidthSource, cornerHa, minCoverHa, maxLinkM, edgeFactor},
    limitations: [
      'Hedges are not old-growth corridor and are not part of any corridor share.',
      `Lines are right to about ${Math.round(Math.max(cx, cy))} m. The owner places a hedge on the real edge of the field.`,
      'Structure only: this does not show that a bird, a seed or any animal uses a hedge.',
    ],
  };
}

/** A line of cells with the corners that matter: no dropped point lies farther than `off` from it. */
function straighten(pts, off) {
  if (pts.length < 3) return pts.map(p => p.map(v => round(v, 1)));
  const keep = new Uint8Array(pts.length), todo = [[0, pts.length - 1]]; keep[0] = keep[pts.length - 1] = 1;
  while (todo.length) {
    const [a, b] = todo.pop(), [x, y] = pts[a], [u, v] = pts[b], long = Math.hypot(u - x, v - y); let most = off, k = -1;
    for (let i = a + 1; i < b; i++) { const d = long < 1e-9 ? Math.hypot(pts[i][0] - x, pts[i][1] - y) : Math.abs((v - y) * pts[i][0] - (u - x) * pts[i][1] + u * y - v * x) / long; if (d > most) { most = d; k = i; } }
    if (k > 0) { keep[k] = 1; todo.push([a, k], [k, b]); }
  }
  return pts.filter((_, i) => keep[i]).map(p => p.map(v => round(v, 1)));
}
