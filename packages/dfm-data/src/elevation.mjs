// Elevation for a bounding box, as the grid dfm-core's linesFromElevation reads, and a way to
// choose its stream threshold by comparison with streams someone has mapped.
//
// Source: Terrain Tiles on the AWS Open Data registry (Mapzen "terrarium" encoding), a global
// mosaic built from public elevation sources: in the United States mostly the USGS 3D Elevation
// Program. Free to use with attribution; see https://registry.opendata.aws/terrain-tiles/ and
// https://github.com/tilezen/joerd/blob/master/docs/attribution.md.
//
// Invariants (tests in test/elevation.test.mjs):
//   EV1 A terrarium pixel is elevation in meters: red * 256 + green + blue / 256 - 32768.
//   EV2 The grid is regular in WGS84 degrees with square cells, north row first, resampled from
//       the web-mercator tiles by bilinear interpolation. It covers the box, never more than
//       dfm-core's MAX_CELLS, and its cell size is chosen so it holds as much detail as the zoom
//       gives.
//   EV3 The box obeys the same size limit as every other loader (DL1), and zoom is 8 to 14.
//   EV4 A tile that cannot be fetched or read fails the load with a FetchError; a grid is never
//       returned with invented elevations.
//   EV5 The result carries a source record (publisher, title, URL, zoom, tiles, fetch date).
//   EV6 calibrateStreamArea runs linesFromElevation at each candidate threshold and reports, for
//       each, the share of mapped stream length it finds and the share of its own length that lies
//       on a mapped stream. It recommends the candidate where the two are closest (the balance
//       point: a lower threshold draws streams nobody mapped, a higher one misses mapped ones),
//       with a source line that says exactly that. It is a fit to the mapped layer, not a claim
//       that the layer is complete.
import zlib from 'node:zlib';
import {linesFromElevation, lineAgreement, MAX_CELLS} from '../../dfm-core/src/index.mjs';
import {checkBox, FetchError} from './arcgis.mjs';

export const TERRAIN_TILES = {
  title: 'Terrain Tiles (terrarium)', publisher: 'Mapzen / Tilezen, hosted on the AWS Open Data registry',
  url: 'https://s3.amazonaws.com/elevation-tiles-prod/terrarium', about: 'https://registry.opendata.aws/terrain-tiles/',
};
const TILE = 256, PNG_HEAD = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

/** Decode an 8-bit RGB or RGBA PNG (not interlaced) to {width, height, channels, data}. */
export function decodePng(bytes) {
  const buf = Buffer.from(bytes);
  if (buf.length < 33 || !buf.subarray(0, 8).equals(PNG_HEAD)) throw new FetchError('Not a PNG image.');
  let p = 8, width, height, channels; const idat = [];
  while (p + 12 <= buf.length) {
    const len = buf.readUInt32BE(p), type = buf.toString('ascii', p + 4, p + 8), d = buf.subarray(p + 8, p + 8 + len);
    if (type === 'IHDR') {
      width = d.readUInt32BE(0); height = d.readUInt32BE(4); channels = {2: 3, 6: 4}[d[9]];
      if (d[8] !== 8 || !channels || d[12] !== 0) throw new FetchError('Only 8-bit RGB or RGBA PNGs without interlacing are read.');
    } else if (type === 'IDAT') idat.push(d);
    p += 12 + len;
  }
  if (!width || !idat.length) throw new FetchError('The PNG has no image data.');
  let raw;
  try { raw = zlib.inflateSync(Buffer.concat(idat)); } catch { throw new FetchError('The PNG image data cannot be read.'); }
  const stride = width * channels;
  if (raw.length < height * (stride + 1)) throw new FetchError('The PNG image data is cut short.');
  const data = Buffer.alloc(height * stride);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)], row = y * (stride + 1) + 1;
    for (let x = 0; x < stride; x++) {
      const a = x >= channels ? data[y * stride + x - channels] : 0, b = y ? data[(y - 1) * stride + x] : 0, c = x >= channels && y ? data[(y - 1) * stride + x - channels] : 0;
      let v = raw[row + x];
      if (filter === 1) v += a; else if (filter === 2) v += b; else if (filter === 3) v += (a + b) >> 1;
      else if (filter === 4) { const q = a + b - c, pa = Math.abs(q - a), pb = Math.abs(q - b), pc = Math.abs(q - c); v += pa <= pb && pa <= pc ? a : pb <= pc ? b : c; }
      else if (filter !== 0) throw new FetchError('The PNG uses a filter this reader does not know.');
      data[y * stride + x] = v & 255;
    }
  }
  return {width, height, channels, data};
}

/** EV1: meters from one terrarium pixel. */
export const terrariumMeters = (r, g, b) => r * 256 + g + b / 256 - 32768;

const worldPx = zoom => TILE * 2 ** zoom;
const pxOfLon = (lon, zoom) => ((lon + 180) / 360) * worldPx(zoom);
const pxOfLat = (lat, zoom) => ((1 - Math.asinh(Math.tan((lat * Math.PI) / 180)) / Math.PI) / 2) * worldPx(zoom);
/** The tiles [x, y] that cover a box at a zoom, west to east then north to south. */
export function tilesFor([west, south, east, north], zoom) {
  const x0 = Math.floor(pxOfLon(west, zoom) / TILE), x1 = Math.floor((pxOfLon(east, zoom) - 1e-9) / TILE);
  const y0 = Math.floor(pxOfLat(north, zoom) / TILE), y1 = Math.floor((pxOfLat(south, zoom) - 1e-9) / TILE);
  const out = [];
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) out.push([x, y]);
  return out;
}

/**
 * Elevation for a box as a dfm-core grid (EV1-EV5).
 * @param {{bbox: number[], zoom?: number, fetch?: Function, today?: string}} o bbox as [west, south, east, north]
 * @returns {Promise<{grid: object, source: object}>}
 */
export async function loadElevation({bbox, zoom = 12, fetch: fetchFn = globalThis.fetch, today = new Date().toISOString().slice(0, 10)}) {
  checkBox(bbox);
  if (!Number.isInteger(zoom) || zoom < 8 || zoom > 14) throw new FetchError('zoom must be a whole number from 8 to 14.');
  const [west, south, east, north] = bbox, tiles = tilesFor(bbox, zoom);
  if (tiles.length > 64) throw new FetchError(`This box needs ${tiles.length} tiles at zoom ${zoom}; use a lower zoom or a smaller box.`);
  const images = new Map();
  for (const [x, y] of tiles) {
    const url = `${TERRAIN_TILES.url}/${zoom}/${x}/${y}.png`;
    let res;
    try { res = await fetchFn(url); } catch (e) { throw new FetchError(`${url}: ${e.message}`); }
    if (!res.ok) throw new FetchError(`${url}: HTTP ${res.status}`);
    const img = decodePng(new Uint8Array(await res.arrayBuffer()));
    if (img.width !== TILE || img.height !== TILE) throw new FetchError(`${url}: expected a ${TILE} by ${TILE} tile.`);
    images.set(`${x},${y}`, img);
  }
  const x0 = tiles[0][0] * TILE, y0 = tiles[0][1] * TILE, x1 = (tiles.at(-1)[0] + 1) * TILE - 1, y1 = (tiles.at(-1)[1] + 1) * TILE - 1;
  const at = (px, py) => {
    const cx = Math.min(Math.max(px, x0), x1), cy = Math.min(Math.max(py, y0), y1), tx = Math.floor(cx / TILE), ty = Math.floor(cy / TILE);
    const t = images.get(`${tx},${ty}`), i = ((cy - ty * TILE) * TILE + (cx - tx * TILE)) * t.channels;
    return terrariumMeters(t.data[i], t.data[i + 1], t.data[i + 2]);
  };
  // EV2: square cells in degrees, as fine as the tiles are north to south, coarsened only to stay within the engine's limit.
  let cellDeg = (north - south) / (pxOfLat(south, zoom) - pxOfLat(north, zoom));
  let cols = Math.ceil((east - west) / cellDeg), rows = Math.ceil((north - south) / cellDeg);
  if (cols * rows > MAX_CELLS) { cellDeg *= Math.sqrt((cols * rows) / MAX_CELLS) * 1.001; cols = Math.ceil((east - west) / cellDeg); rows = Math.ceil((north - south) / cellDeg); }
  const values = new Array(cols * rows);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    // A pixel's value is its center's, so pixel p is centered at p + 0.5.
    const fx = pxOfLon(west + (c + 0.5) * cellDeg, zoom) - 0.5, fy = pxOfLat(north - (r + 0.5) * cellDeg, zoom) - 0.5;
    const px = Math.floor(fx), py = Math.floor(fy), ax = fx - px, ay = fy - py;
    values[r * cols + c] = Math.round((at(px, py) * (1 - ax) * (1 - ay) + at(px + 1, py) * ax * (1 - ay) + at(px, py + 1) * (1 - ax) * ay + at(px + 1, py + 1) * ax * ay) * 10) / 10;
  }
  return {
    grid: {west, south: north - rows * cellDeg, cellDeg, cols, rows, values},
    source: {...TERRAIN_TILES, zoom, tiles: tiles.length, fetchedOn: today, line: `${TERRAIN_TILES.publisher}, ${TERRAIN_TILES.title}, zoom ${zoom}, fetched ${today} from ${TERRAIN_TILES.url}`},
  };
}

/**
 * EV6: the stream threshold that best matches a mapped stream layer.
 * @param {{grid: object, mapped: object[], candidatesHa?: number[], toleranceM?: number, mappedSource: string}} o
 * @returns {{status, reasons?, toleranceM?, table?, recommended?: {streamAreaM2, streamAreaSource}}}
 */
export function calibrateStreamArea({grid, mapped, candidatesHa = [3, 5, 8, 12, 20, 35, 60], toleranceM = 40, mappedSource}) {
  if (!Array.isArray(mapped) || !mapped.length) return {status: 'incomplete', reasons: ['Mapped stream lines are required to calibrate against.']};
  if (typeof mappedSource !== 'string' || !mappedSource.trim()) return {status: 'incomplete', reasons: ['mappedSource must name the mapped stream layer compared with.']};
  if (!Array.isArray(candidatesHa) || !candidatesHa.length || candidatesHa.some(h => !(h > 0))) return {status: 'incomplete', reasons: ['candidatesHa must be a list of areas in hectares above 0.']};
  const bbox = [grid.west, grid.south, grid.west + grid.cols * grid.cellDeg, grid.south + grid.rows * grid.cellDeg], table = [];
  for (const ha of [...candidatesHa].sort((a, b) => a - b)) {
    const r = linesFromElevation(grid, {streamAreaM2: ha * 1e4, streamAreaSource: 'calibration run', ridges: false});
    if (r.status !== 'ok') return {status: 'incomplete', reasons: r.reasons};
    const a = lineAgreement(r.streams, mapped, {toleranceM, bbox, edgeM: 4 * toleranceM});
    if (a.status !== 'ok') return {status: 'incomplete', reasons: a.reasons};
    table.push({streamAreaHa: ha, streams: r.summary.streams, highestOrder: r.summary.highestOrder, derivedKm: Math.round(a.lines.lengthM / 100) / 10, mappedKm: Math.round(a.reference.lengthM / 100) / 10,
      mappedFound: a.reference.share, derivedOnMapped: a.lines.share});
  }
  const best = table.reduce((x, y) => (Math.abs(y.mappedFound - y.derivedOnMapped) < Math.abs(x.mappedFound - x.derivedOnMapped) ? y : x));
  const pct = v => `${Math.round(v * 100)} percent`;
  return {status: 'ok', reasons: [], toleranceM, table,
    recommended: {streamAreaM2: best.streamAreaHa * 1e4, mappedFound: best.mappedFound, derivedOnMapped: best.derivedOnMapped,
      streamAreaSource: `Calibrated against ${mappedSource}: at ${best.streamAreaHa} ha the lines from elevation find ${pct(best.mappedFound)} of mapped stream length within ${toleranceM} m, and ${pct(best.derivedOnMapped)} of their own length lies on a mapped stream. A fit to that layer, not a claim that it is complete.`}};
}
