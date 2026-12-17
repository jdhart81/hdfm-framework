// Plain geometry for the Design Studio and the layout figure: how much of a landscape is retained,
// how much working ground lies within a set distance of retained ground, and how much retained
// ground is interior. Drawing units: x right, y down, 560 x 520, 5 m per unit (the fictional
// watershed in packages/dfm-core/fixtures/watershed.mjs). No DOM; runs in Node and the browser.
// These are studio measurements on a grid. They are not part of the dfm-core corridor check.
export const WIDTH = 560, HEIGHT = 520, M_PER_UNIT = 5;
const M_PER_DEG = (2 * Math.PI * 6371008.8) / 360;
/** [lon, lat] of the fixture back to drawing units. */
export const toDrawing = ([lon, lat]) => [(lon * M_PER_DEG) / M_PER_UNIT, HEIGHT - (lat * M_PER_DEG) / M_PER_UNIT];

function segDist(px, py, ax, ay, bx, by) {
  const dx = bx - ax, dy = by - ay, len2 = dx * dx + dy * dy;
  const t = len2 ? Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / len2)) : 0;
  return Math.hypot(px - ax - t * dx, py - ay - t * dy);
}
function lineDist(px, py, pts) {
  let d = Infinity;
  for (let i = 1; i < pts.length; i++) d = Math.min(d, segDist(px, py, pts[i - 1][0], pts[i - 1][1], pts[i][0], pts[i][1]));
  return d;
}
function inside(px, py, ring) {
  let hit = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i], [xj, yj] = ring[j];
    if ((yi > py) !== (yj > py) && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) hit = !hit;
  }
  return hit;
}

/**
 * Signed distance (drawing units) from a point to retained ground: negative inside, by depth.
 * Shapes: {line: [[x, y], ...], width}, {ring: [[x, y], ...]}, {circle: [x, y], r},
 * {box: [x0, y0, x1, y1]}. For overlapping shapes the depth inside is a lower bound.
 */
export function signedDistance(px, py, shapes) {
  let best = Infinity;
  for (const s of shapes) {
    let d;
    if (s.line) d = lineDist(px, py, s.line) - s.width / 2;
    else if (s.ring) { d = lineDist(px, py, [...s.ring, s.ring[0]]); if (inside(px, py, s.ring)) d = -d; }
    else if (s.circle) d = Math.hypot(px - s.circle[0], py - s.circle[1]) - s.r;
    else {
      const [x0, y0, x1, y1] = s.box, qx = Math.max(x0 - px, px - x1), qy = Math.max(y0 - py, py - y1);
      d = Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0);
    }
    if (d < best) best = d;
  }
  return best;
}

/**
 * Measure a layout on a grid.
 * @param {object[]} shapes retained ground
 * @param {{reachM: number, interiorM?: number, step?: number}} options step in drawing units
 * @returns {{retainedShare, retainedHa, reachShare, interiorShare, meanDistanceM}}
 *   reachShare: share of working ground within reachM of retained ground;
 *   interiorShare: share of retained ground more than interiorM from working ground.
 */
export function measure(shapes, {reachM, interiorM = 50, step = 4}) {
  const reach = reachM / M_PER_UNIT, interior = interiorM / M_PER_UNIT;
  let cells = 0, retained = 0, reached = 0, deep = 0, sum = 0;
  for (let y = step / 2; y < HEIGHT; y += step) for (let x = step / 2; x < WIDTH; x += step) {
    const d = signedDistance(x, y, shapes);
    cells++;
    if (d <= 0) { retained++; if (d <= -interior) deep++; }
    else { sum += d; if (d <= reach) reached++; }
  }
  const working = cells - retained, cellHa = (step * M_PER_UNIT) ** 2 / 10000;
  return {
    retainedShare: retained / cells, retainedHa: retained * cellHa,
    reachShare: working ? reached / working : 0,
    interiorShare: retained ? deep / retained : 0,
    meanDistanceM: working ? (sum / working) * M_PER_UNIT : 0,
  };
}

/** One square block of the given share of the landscape, centered. */
export function blockOf(share) {
  const side = Math.sqrt(share * WIDTH * HEIGHT);
  return [{box: [WIDTH / 2 - side / 2, HEIGHT / 2 - side / 2, WIDTH / 2 + side / 2, HEIGHT / 2 + side / 2]}];
}
