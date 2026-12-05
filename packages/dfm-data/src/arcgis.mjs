// Read one layer of an ArcGIS REST service inside a bounding box, as GeoJSON features.
//
// Invariants (tests in test/arcgis.test.mjs):
//   DL1 A fetch is bounded: the box is at most MAX_BOX_DEG on a side and the layer returns at
//       most MAX_FEATURES. Anything larger is refused before a request is made, or stops with an
//       error, never a silently cut layer.
//   DL2 Complete or nothing. One query per box; when the service says it cut the answer short
//       (or returns as many rows as its limit), the box is split in four and each part is asked
//       again. Features that touch more than one part are kept once, by the layer's own stable
//       key. Object ids are not used: some services number rows afresh for every query.
//   DL3 Geometry is carried over unchanged: Esri points, polylines and polygons become GeoJSON
//       Point, (Multi)LineString and (Multi)Polygon with the same coordinates. Polygon rings are
//       grouped outer-with-holes by ring direction.
//   DL4 The network is only touched through the `fetch` passed in, so everything is testable
//       offline. Requests go to the layer's own URL and nowhere else.

export const MAX_BOX_DEG = 0.5;
export const MAX_FEATURES = 20000;
const MAX_SPLITS = 8;

export class FetchError extends Error {}

const ringArea = r => r.reduce((s, [x, y], i) => { const [x2, y2] = r[(i + 1) % r.length]; return s + (x * y2 - x2 * y); }, 0) / 2;

/** DL3: one Esri JSON geometry to GeoJSON, or null when it is empty. */
export function esriToGeoJSON(g) {
  if (!g) return null;
  if (Number.isFinite(g.x) && Number.isFinite(g.y)) return {type: 'Point', coordinates: [g.x, g.y]};
  if (Array.isArray(g.paths)) {
    const paths = g.paths.filter(p => p.length >= 2).map(p => p.map(([x, y]) => [x, y]));
    if (!paths.length) return null;
    return paths.length === 1 ? {type: 'LineString', coordinates: paths[0]} : {type: 'MultiLineString', coordinates: paths};
  }
  if (Array.isArray(g.rings)) {
    // Esri: outer rings run clockwise (negative signed area in x-east, y-north), holes counter-clockwise.
    const polys = [], holes = [];
    for (const ring of g.rings) {
      if (ring.length < 4) continue;
      const r = ring.map(([x, y]) => [x, y]);
      (ringArea(r) <= 0 ? polys : holes).push(ringArea(r) <= 0 ? [r] : r);
    }
    if (!polys.length && holes.length) for (const h of holes.splice(0)) polys.push([h]);
    for (const h of holes) {
      const [hx, hy] = h[0];
      const home = polys.find(([outer]) => inside(hx, hy, outer)) ?? polys[0];
      home.push(h);
    }
    if (!polys.length) return null;
    return polys.length === 1 ? {type: 'Polygon', coordinates: polys[0]} : {type: 'MultiPolygon', coordinates: polys};
  }
  return null;
}
function inside(x, y, ring) {
  let hit = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i], [xj, yj] = ring[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) hit = !hit;
  }
  return hit;
}

export function checkBox(bbox) {
  if (!Array.isArray(bbox) || bbox.length !== 4 || !bbox.every(Number.isFinite)) throw new FetchError('bbox must be [west, south, east, north] in degrees.');
  const [w, s, e, n] = bbox;
  if (!(w < e && s < n && w >= -180 && e <= 180 && s >= -90 && n <= 90)) throw new FetchError('bbox must be [west, south, east, north] with west < east and south < north.');
  if (e - w > MAX_BOX_DEG || n - s > MAX_BOX_DEG) throw new FetchError(`bbox is at most ${MAX_BOX_DEG} degrees on a side (DL1); fetch a larger area in tiles.`);
  return bbox;
}

async function getJSON(fetchFn, url, params) {
  const q = new URLSearchParams({...params, f: 'json'});
  const res = await fetchFn(`${url}?${q}`);
  if (!res.ok) throw new FetchError(`${url} answered ${res.status}.`);
  const body = await res.json();
  if (body.error) throw new FetchError(`${url}: ${body.error.message ?? 'query failed'}.`);
  return body;
}

/**
 * Fetch every feature of one layer that touches the box.
 * @param {object} o - {url (layer URL ending in /<layerId>), bbox, key (the layer's stable id
 *   field), fields?: string[], where?, fetch?}
 * @returns {Promise<object[]>} GeoJSON features (WGS84) with the layer's own attributes, sorted by key.
 */
export async function fetchLayer({url, bbox, key, fields = ['*'], where = '1=1', fetch: fetchFn = globalThis.fetch}) {
  if (typeof url !== 'string' || !/^https:\/\/[^?#]+\/\d+$/.test(url)) throw new FetchError('url must be an https layer URL ending in its layer number.');
  if (typeof key !== 'string' || !key) throw new FetchError('key must name the layer\'s stable id field (DL2).');
  checkBox(bbox);
  const info = await getJSON(fetchFn, url, {});
  const limit = Number.isInteger(info.maxRecordCount) && info.maxRecordCount > 0 ? info.maxRecordCount : 1000;
  const outFields = fields.includes('*') ? '*' : [...new Set([...fields, key])].join(',');
  const seen = new Map();
  const ask = async ([w, s, e, n], depth) => {
    const page = await getJSON(fetchFn, `${url}/query`, {geometry: `${w},${s},${e},${n}`, geometryType: 'esriGeometryEnvelope', inSR: '4326',
      spatialRel: 'esriSpatialRelIntersects', where, outFields, outSR: '4326', returnGeometry: 'true'});
    const rows = page.features ?? [];
    if (page.exceededTransferLimit || rows.length >= limit) {
      if (depth >= MAX_SPLITS) throw new FetchError(`${url}: still more than ${limit} features in a box ${(e - w).toFixed(5)} degrees wide (DL2).`);
      const mx = (w + e) / 2, my = (s + n) / 2;
      for (const part of [[w, s, mx, my], [mx, s, e, my], [w, my, mx, n], [mx, my, e, n]]) await ask(part, depth + 1);
      return;
    }
    for (const f of rows) {
      const k = f.attributes?.[key];
      const id = k == null || k === '' ? `geometry:${JSON.stringify(f.geometry)}` : `key:${k}`;
      if (!seen.has(id)) seen.set(id, {type: 'Feature', geometry: esriToGeoJSON(f.geometry), properties: {...f.attributes}});
      if (seen.size > MAX_FEATURES) throw new FetchError(`More than ${MAX_FEATURES} features in the box (DL1). Use a smaller box.`);
    }
  };
  await ask(bbox, 0);
  return [...seen.entries()].sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)).map(([, f]) => f);
}
