// Fit any mapped landscape into a drawing: an equirectangular projection scaled by the cosine of
// the middle latitude, which is true to shape and area to well under a percent across the 50 km
// the engine accepts. For drawing and for the plain areas the page reports; the engine measures
// its own areas.
const M_PER_DEG = (2 * Math.PI * 6371008.8) / 360;

function eachPosition(coords, visit) {
  if (typeof coords?.[0] === 'number') visit(coords);
  else for (const c of coords ?? []) eachPosition(c, visit);
}

/** [west, south, east, north] of GeoJSON features, or null when they hold no positions. */
export function extentOf(features) {
  let w = Infinity, s = Infinity, e = -Infinity, n = -Infinity;
  for (const f of features) eachPosition(f?.geometry?.coordinates, ([x, y]) => { if (Number.isFinite(x) && Number.isFinite(y)) { w = Math.min(w, x); e = Math.max(e, x); s = Math.min(s, y); n = Math.max(n, y); } });
  return Number.isFinite(w) ? [w, s, e, n] : null;
}

/** A drawing `width` units wide for an extent: toXY([lon, lat]), toLonLat([x, y]), its height and meters per unit. */
export function projector([w, s, e, n], {width = 560, pad = 14} = {}) {
  const k = Math.cos(((s + n) / 2) * Math.PI / 180);
  const spanX = Math.max((e - w) * k, 1e-9), spanY = Math.max(n - s, 1e-9);
  const scale = (width - 2 * pad) / Math.max(spanX, spanY * 0.6);
  const height = Math.round(spanY * scale + 2 * pad);
  const offX = (width - spanX * scale) / 2;
  return {width, height, mPerUnit: M_PER_DEG / scale, toXY: ([x, y]) => [offX + (x - w) * k * scale, pad + (n - y) * scale],
    /** The inverse: a point of the drawing as [lon, lat], to eight decimal places (about a millimeter). */
    toLonLat: ([x, y]) => [Math.round((w + (x - offX) / (k * scale)) * 1e8) / 1e8, Math.round((n - (y - pad) / scale) * 1e8) / 1e8]};
}

const r1 = v => Math.round(v * 10) / 10;
const ring = (pts, toXY, close) => 'M' + pts.map(p => { const [x, y] = toXY(p); return `${r1(x)} ${r1(y)}`; }).join('L') + (close ? 'Z' : '');
/** SVG path data for a polygon or line geometry ('' for anything else). */
export function pathOf(geometry, toXY) {
  const c = geometry?.coordinates;
  switch (geometry?.type) {
    case 'Polygon': return c.map(r => ring(r, toXY, true)).join('');
    case 'MultiPolygon': return c.map(poly => poly.map(r => ring(r, toXY, true)).join('')).join('');
    case 'LineString': return ring(c, toXY, false);
    case 'MultiLineString': return c.map(l => ring(l, toXY, false)).join('');
    default: return '';
  }
}

/** Area of a polygon geometry in square meters (holes subtracted), by the same projection. */
export function areaM2(geometry) {
  const polys = geometry?.type === 'Polygon' ? [geometry.coordinates] : geometry?.type === 'MultiPolygon' ? geometry.coordinates : [];
  let total = 0;
  for (const poly of polys) poly.forEach((pts, i) => {
    const k = Math.cos((pts.reduce((t, p) => t + p[1], 0) / pts.length) * Math.PI / 180);
    let a = 0;
    for (let j = 1; j < pts.length; j++) a += (pts[j - 1][0] * pts[j][1] - pts[j][0] * pts[j - 1][1]);
    total += (i ? -1 : 1) * Math.abs(a / 2) * k * M_PER_DEG * M_PER_DEG;
  });
  return total;
}

/** The middle of a polygon's outer ring, for a label. */
export function labelPoint(geometry, toXY) {
  const pts = geometry?.type === 'Polygon' ? geometry.coordinates[0] : geometry?.type === 'MultiPolygon' ? geometry.coordinates[0][0] : null;
  if (!pts?.length) return null;
  const xy = pts.slice(0, -1).map(toXY);
  return [xy.reduce((t, p) => t + p[0], 0) / xy.length, xy.reduce((t, p) => t + p[1], 0) / xy.length];
}
