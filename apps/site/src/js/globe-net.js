// The picture on the home-page globe: a small branching network in each of the world's forest
// regions. It is an illustration of the aim. Region centers are approximate, node positions are
// drawn from a fixed seed, and no line is a mapped or proposed route. No DOM; tested in Node.

/** [longitude, latitude, radius in degrees, nodes]. Approximate centers of regions that still hold old forest. */
export const REGIONS = [
  [-131, 56, 3, 7], [-122.5, 46.5, 3, 7], [-96, 55, 9, 12], [-72, 45, 3, 7], [-83, 35.5, 3, 6],
  [-89.5, 16.5, 2.6, 6], [-62, -4, 10, 13], [-57, 4, 3.5, 7], [-49.5, -24, 3, 6], [-72.6, -41.5, 2.2, 6],
  [15.5, 63.5, 4, 7], [24.5, 53, 3, 6], [24.5, 47, 3, 7], [43, 42.6, 2.4, 6], [80, 60, 9, 12],
  [106, 58, 9, 12], [135, 47, 4, 8], [22, 0, 8, 12], [-8, 7, 3, 6], [30, -2.5, 3, 6],
  [76, 12.5, 2.4, 6], [93, 27.5, 3, 7], [107, 16, 2.6, 6], [114.5, 1.5, 3, 7], [141, -5, 3.2, 8],
  [138, 36.5, 2, 5], [145.3, -17.3, 1.8, 5], [146.3, -42, 1, 5], [168.5, -45, 1.4, 5], [47.8, -18.5, 2, 6],
];

/** Small seeded generator (mulberry32), so the picture is the same on every visit and in every test. */
function random(seed) {
  return () => { seed |= 0; seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const rad = Math.PI / 180;
/** Great-circle angle between two [lon, lat] points, in radians. */
export function angle(a, b) {
  const s = Math.sin(a[1] * rad) * Math.sin(b[1] * rad) + Math.cos(a[1] * rad) * Math.cos(b[1] * rad) * Math.cos((a[0] - b[0]) * rad);
  return Math.acos(Math.max(-1, Math.min(1, s)));
}

/**
 * One network per region: nodes on land, joined as a tree (shortest links first, as a spine grows
 * from its first woodlot) plus one loop, the shortest link the tree left out.
 * @param {(point: [number, number]) => boolean} onLand
 * @returns {{center, nodes: [number, number][], edges: {a, b, order, loop}[]}[]}
 */
export function networks(onLand = () => true, seed = 20261217) {
  const next = random(seed);
  return REGIONS.map(([lon, lat, r, n]) => {
    const nodes = [];
    for (let tries = 0; nodes.length < n && tries < n * 40; tries++) {
      const d = r * Math.sqrt(next()), t = next() * 2 * Math.PI;
      const p = [lon + (d * Math.cos(t)) / Math.max(0.35, Math.cos(lat * rad)), lat + d * Math.sin(t)];
      if (onLand(p) && nodes.every(q => angle(p, q) > (r * rad) / 5)) nodes.push(p);
    }
    // Prim's tree from the node nearest the center, recording the order links join.
    const dist = (i, j) => angle(nodes[i], nodes[j]);
    const root = nodes.reduce((best, p, i) => (angle(p, [lon, lat]) < angle(nodes[best], [lon, lat]) ? i : best), 0);
    const inTree = new Set([root]), edges = [];
    while (inTree.size < nodes.length) {
      let best = null;
      for (const i of inTree) for (let j = 0; j < nodes.length; j++) if (!inTree.has(j) && (!best || dist(i, j) < best.d)) best = {a: i, b: j, d: dist(i, j)};
      inTree.add(best.b); edges.push({a: best.a, b: best.b, order: edges.length, loop: false});
    }
    let loop = null;
    for (let i = 0; i < nodes.length; i++) for (let j = i + 1; j < nodes.length; j++)
      if (!edges.some(e => (e.a === i && e.b === j) || (e.a === j && e.b === i)) && (!loop || dist(i, j) < loop.d)) loop = {a: i, b: j, d: dist(i, j)};
    if (loop && nodes.length > 3) edges.push({a: loop.a, b: loop.b, order: edges.length, loop: true});
    return {center: [lon, lat], nodes, edges};
  });
}
