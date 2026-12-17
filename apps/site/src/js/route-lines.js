// Where to draw a link between two core areas: the shortest way along the spine's own lines.
// The engine says which cores are linked (and, for a climate route, the chain of cores); it does
// not say which stretch of corridor carries the link. This draws the likely one, for the eye only.
// Studio drawing, in drawing units; not part of any check.

const inRing = ([x, y], ring) => {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i], [xj, yj] = ring[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
};
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

/**
 * A graph of the lines' own vertices. Lines that meet (an end within `snap` of another line's
 * vertex) are joined there. Vertices inside a `blocked` ring (a harvested stand) are left out.
 * @param {number[][][]} lines polylines in drawing units
 */
export function lineGraph(lines, {snap = 4, blocked = []} = {}) {
  const pts = [], adj = [];
  const add = p => { pts.push(p); adj.push([]); return pts.length - 1; };
  const join = (a, b, w) => { adj[a].push([b, w]); adj[b].push([a, w]); };
  const open = p => !blocked.some(ring => inRing(p, ring));
  const ids = lines.map(line => line.map(p => (open(p) ? add(p) : -1)));
  lines.forEach((line, k) => { for (let i = 1; i < line.length; i++) if (ids[k][i] >= 0 && ids[k][i - 1] >= 0) join(ids[k][i], ids[k][i - 1], dist(line[i], line[i - 1])); });
  // Junctions: each line end to the nearest vertex of every other line within the snap distance.
  lines.forEach((line, k) => {
    for (const end of [0, line.length - 1]) {
      if (ids[k][end] < 0) continue;
      lines.forEach((other, m) => {
        if (m === k) return;
        let best = -1, bestD = snap;
        other.forEach((p, i) => { const d = dist(p, line[end]); if (ids[m][i] >= 0 && d <= bestD) { best = ids[m][i]; bestD = d; } });
        if (best >= 0) join(ids[k][end], best, bestD);
      });
    }
  });
  return {pts, adj};
}

const toSegment = (p, a, b) => {
  const dx = b[0] - a[0], dy = b[1] - a[1], t = Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy || 1)));
  return dist(p, [a[0] + t * dx, a[1] + t * dy]);
};
const toRing = (p, ring) => Math.min(...ring.map((q, i) => toSegment(p, q, ring[(i + 1) % ring.length])));
/**
 * Which vertices count as being at a core: those inside it, or, for a core that sits beside its
 * corridor instead of on the line, those within `reach` of its edge.
 */
function atCore(pts, ring, reach) {
  const inside = pts.map(p => inRing(p, ring));
  return inside.some(Boolean) ? inside : pts.map(p => toRing(p, ring) <= reach);
}

/**
 * The shortest path from a vertex at core ring `a` to one at core ring `b`, as points; null if
 * there is none. `reach` is how far from a line a core may sit, in drawing units.
 */
export function pathBetween(graph, a, b, {reach = 24} = {}) {
  const {pts, adj} = graph, n = pts.length;
  const cost = new Array(n).fill(Infinity), prev = new Array(n).fill(-1), done = new Array(n).fill(false);
  const goal = atCore(pts, b, reach);
  atCore(pts, a, reach).forEach((at, i) => { if (at) cost[i] = 0; });
  for (;;) {
    let u = -1;
    for (let i = 0; i < n; i++) if (!done[i] && cost[i] < Infinity && (u < 0 || cost[i] < cost[u])) u = i;
    if (u < 0) return null;
    if (goal[u]) { const out = []; for (let x = u; x >= 0; x = prev[x]) out.unshift(pts[x]); return out; }
    done[u] = true;
    for (const [v, w] of adj[u]) if (cost[u] + w < cost[v]) { cost[v] = cost[u] + w; prev[v] = u; }
  }
}
