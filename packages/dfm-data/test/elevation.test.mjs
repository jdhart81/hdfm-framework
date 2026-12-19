// Elevation loader and stream-threshold calibration. Each test names the invariant in
// src/elevation.mjs it checks. No test touches the network: tiles are made here.
import test from 'node:test';
import assert from 'node:assert/strict';
import zlib from 'node:zlib';
import {loadElevation, calibrateStreamArea, decodePng, terrariumMeters, tilesFor, TERRAIN_TILES, FetchError} from '../src/index.mjs';
import {linesFromElevation} from '../../dfm-core/src/index.mjs';

const crcTable = Array.from({length: 256}, (_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
const crc = buf => { let c = 0xffffffff; for (const b of buf) c = crcTable[(c ^ b) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; };
const chunk = (type, data) => { const len = Buffer.alloc(4), body = Buffer.concat([Buffer.from(type, 'ascii'), data]), sum = Buffer.alloc(4); len.writeUInt32BE(data.length); sum.writeUInt32BE(crc(body)); return Buffer.concat([len, body, sum]); };
/** A PNG of `size` square from f(x, y) -> [r, g, b], each row with the filter given. */
function png(size, f, {filter = 0, alpha = false} = {}) {
  const ch = alpha ? 4 : 3, stride = size * ch, raw = Buffer.alloc(size * (stride + 1)), plain = Buffer.alloc(size * stride);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) { const rgb = f(x, y); for (let k = 0; k < ch; k++) plain[y * stride + x * ch + k] = k < 3 ? rgb[k] : 255; }
  for (let y = 0; y < size; y++) {
    raw[y * (stride + 1)] = filter;
    for (let x = 0; x < stride; x++) {
      const a = x >= ch ? plain[y * stride + x - ch] : 0, b = y ? plain[(y - 1) * stride + x] : 0, c = x >= ch && y ? plain[(y - 1) * stride + x - ch] : 0;
      const pred = filter === 1 ? a : filter === 2 ? b : filter === 3 ? (a + b) >> 1 : filter === 4 ? (() => { const q = a + b - c, pa = Math.abs(q - a), pb = Math.abs(q - b), pc = Math.abs(q - c); return pa <= pb && pa <= pc ? a : pb <= pc ? b : c; })() : 0;
      raw[y * (stride + 1) + 1 + x] = (plain[y * stride + x] - pred) & 255;
    }
  }
  const head = Buffer.alloc(13); head.writeUInt32BE(size, 0); head.writeUInt32BE(size, 4); head[8] = 8; head[9] = alpha ? 6 : 2;
  return Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk('IHDR', head), chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
}
const rgbOf = m => { const v = Math.round((m + 32768) * 256); return [(v >> 16) & 255, (v >> 8) & 255, v & 255]; };
const ZOOM = 12, WORLD = 256 * 2 ** ZOOM;
const lonOfPx = px => (px / WORLD) * 360 - 180, latOfPx = py => (Math.atan(Math.sinh(Math.PI * (1 - (2 * py) / WORLD))) * 180) / Math.PI;
/** A tile server for a terrain given as elevation(lon, lat). Records what was asked for. */
const server = (elevation, asked = []) => async url => {
  asked.push(url);
  const m = /\/(\d+)\/(\d+)\/(\d+)\.png$/.exec(url), x = +m[2], y = +m[3];
  const body = png(256, (px, py) => rgbOf(elevation(lonOfPx(x * 256 + px + 0.5), latOfPx(y * 256 + py + 0.5))));
  return {ok: true, status: 200, arrayBuffer: async () => body.buffer.slice(body.byteOffset, body.byteOffset + body.length)};
};
const BOX = [-72.80, 44.20, -72.74, 44.25];

test('EV1 a terrarium pixel is meters, and every PNG row filter decodes to the same image', () => {
  assert.equal(terrariumMeters(128, 0, 0), 0);
  assert.equal(terrariumMeters(129, 44, 128), 300.5);
  assert.equal(terrariumMeters(...rgbOf(884.25)), 884.25);
  const f = (x, y) => [(x * 7 + y) & 255, (x ^ y) & 255, (x * y) & 255];
  const plain = decodePng(png(16, f));
  for (const filter of [1, 2, 3, 4]) assert.deepEqual([...decodePng(png(16, f, {filter})).data], [...plain.data], `filter ${filter}`);
  assert.deepEqual([plain.width, plain.height, plain.channels], [16, 16, 3]);
  assert.equal(decodePng(png(16, f, {alpha: true})).channels, 4);
  assert.throws(() => decodePng(Buffer.from('not a png at all, just some text to be long enough')), FetchError);
  assert.throws(() => decodePng(png(16, f).subarray(0, 60)), FetchError);
});

test('EV2 the grid is square in degrees, covers the box, and recovers a known surface', async () => {
  // A plane tilted east and north: bilinear resampling must return it almost exactly.
  const plane = (lon, lat) => 500 + (lon + 72.8) * 4000 + (lat - 44.2) * 6000;
  const {grid} = await loadElevation({bbox: BOX, zoom: ZOOM, fetch: server(plane), today: '2026-12-18'});
  assert.equal(grid.values.length, grid.cols * grid.rows);
  assert.equal(grid.west, BOX[0]);
  assert.ok(Math.abs(grid.south + grid.rows * grid.cellDeg - BOX[3]) < 1e-12, 'the north edge is the box\'s');
  assert.ok(grid.west + grid.cols * grid.cellDeg >= BOX[2] && grid.south <= BOX[1], 'it covers the box');
  assert.ok(grid.cellDeg > 0.0002 && grid.cellDeg < 0.0003, 'about 27 m at zoom 12 and this latitude');
  let worst = 0;
  for (let r = 2; r < grid.rows - 2; r += 7) for (let c = 2; c < grid.cols - 2; c += 7) {
    const want = plane(grid.west + (c + 0.5) * grid.cellDeg, grid.south + (grid.rows - r - 0.5) * grid.cellDeg);
    worst = Math.max(worst, Math.abs(grid.values[r * grid.cols + c] - want));
  }
  assert.ok(worst < 0.15, `worst error ${worst} m`);
  // The engine reads it as it is.
  const lines = linesFromElevation(grid, {streamAreaM2: 100000, streamAreaSource: 'test'});
  assert.equal(lines.status, 'ok', lines.reasons.join(' '));
  // A box too big for the engine at this zoom is coarsened to fit, not refused and not truncated.
  const wide = await loadElevation({bbox: [-72.9, 44.1, -72.6, 44.4], zoom: 12, fetch: server(plane), today: '2026-12-18'});
  assert.ok(wide.grid.cols * wide.grid.rows <= 400000);
  assert.ok(wide.grid.west + wide.grid.cols * wide.grid.cellDeg >= -72.6 && wide.grid.south <= 44.1);
  assert.equal(linesFromElevation(wide.grid, {streamAreaM2: 1e6, streamAreaSource: 'test', ridges: false}).status, 'ok');
});

test('EV3, EV4 a box or zoom out of range, a missing tile and a broken tile all fail the load', async () => {
  const flat = server(() => 100);
  await assert.rejects(loadElevation({bbox: [-73, 44, -72, 45], fetch: flat}), FetchError);
  await assert.rejects(loadElevation({bbox: [1, 2, 3], fetch: flat}), FetchError);
  for (const zoom of [7, 15, 12.5]) await assert.rejects(loadElevation({bbox: BOX, zoom, fetch: flat}), /zoom must be a whole number from 8 to 14/);
  await assert.rejects(loadElevation({bbox: BOX, fetch: async () => ({ok: false, status: 404})}), /HTTP 404/);
  await assert.rejects(loadElevation({bbox: BOX, fetch: async () => { throw new Error('offline'); }}), /offline/);
  await assert.rejects(loadElevation({bbox: BOX, fetch: async () => ({ok: true, status: 200, arrayBuffer: async () => new TextEncoder().encode('<html>not found</html> padded out to a plausible length').buffer})}), /Not a PNG/);
  const small = png(64, () => [128, 0, 0]);
  await assert.rejects(loadElevation({bbox: BOX, fetch: async () => ({ok: true, status: 200, arrayBuffer: async () => small.buffer.slice(small.byteOffset, small.byteOffset + small.length)})}), /expected a 256 by 256 tile/);
  await assert.rejects(loadElevation({bbox: [-72.9, 44.1, -72.5, 44.5], zoom: 14, fetch: flat}), /use a lower zoom or a smaller box/);
});

test('EV5 the tiles asked for are the ones that cover the box, and the source says where and when', async () => {
  const asked = [];
  const {source} = await loadElevation({bbox: BOX, zoom: ZOOM, fetch: server(() => 100, asked), today: '2026-12-18'});
  const tiles = tilesFor(BOX, ZOOM);
  assert.deepEqual(asked, tiles.map(([x, y]) => `${TERRAIN_TILES.url}/${ZOOM}/${x}/${y}.png`));
  assert.ok(tiles.every(([x, y]) => lonOfPx(x * 256) <= BOX[2] && lonOfPx((x + 1) * 256) >= BOX[0] && latOfPx(y * 256) >= BOX[1] && latOfPx((y + 1) * 256) <= BOX[3]));
  assert.deepEqual([source.zoom, source.tiles, source.fetchedOn], [ZOOM, tiles.length, '2026-12-18']);
  assert.match(source.line, /Terrain Tiles \(terrarium\), zoom 12, fetched 2026-12-18 from https:\/\/s3\.amazonaws\.com\/elevation-tiles-prod\/terrarium/);
  assert.match(TERRAIN_TILES.about, /registry\.opendata\.aws\/terrain-tiles/);
});

test('EV6 calibration recommends the threshold where found and on-mapped shares are closest, and says what it is a fit to', async () => {
  // Two valleys joining, sloping south. "Mapped" streams are the engine's own reading at 20 ha, so 20 ha must win.
  const valley = (lon, lat) => { const x = (lon + 72.80) * 79000, y = (lat - 44.20) * 111000; return 300 + y * 0.04 + 0.25 * Math.min(Math.abs(x - 1500 - 40 * Math.sin(y / 400)), Math.abs(x - 3300 + 30 * Math.sin(y / 300))) + 12 * Math.sin(x / 170) * Math.sin(y / 190); };
  const {grid} = await loadElevation({bbox: BOX, zoom: ZOOM, fetch: server(valley), today: '2026-12-18'});
  const mapped = linesFromElevation(grid, {streamAreaM2: 20e4, streamAreaSource: 'stand-in for a mapped layer', ridges: false}).streams;
  const cal = calibrateStreamArea({grid, mapped, candidatesHa: [60, 5, 20], mappedSource: 'Test hydrography layer'});
  assert.equal(cal.status, 'ok', cal.reasons?.join(' '));
  assert.deepEqual(cal.table.map(t => t.streamAreaHa), [5, 20, 60], 'in order of threshold');
  const [fine, same, coarse] = cal.table;
  assert.deepEqual([same.mappedFound, same.derivedOnMapped], [1, 1]);
  assert.ok(fine.mappedFound === 1 && fine.derivedOnMapped < 1, 'a lower threshold finds every mapped stream and draws more besides');
  assert.ok(coarse.derivedOnMapped === 1 && coarse.mappedFound < 1, 'a higher threshold stays on mapped streams and misses some');
  assert.ok(fine.derivedKm > same.derivedKm && same.derivedKm > coarse.derivedKm);
  assert.equal(cal.recommended.streamAreaM2, 20e4);
  assert.match(cal.recommended.streamAreaSource, /^Calibrated against Test hydrography layer: at 20 ha the lines from elevation find 100 percent of mapped stream length within 40 m/);
  assert.match(cal.recommended.streamAreaSource, /A fit to that layer, not a claim that it is complete\.$/);
  // The recommendation is a valid threshold and source for the engine.
  assert.equal(linesFromElevation(grid, {streamAreaM2: cal.recommended.streamAreaM2, streamAreaSource: cal.recommended.streamAreaSource}).status, 'ok');
  for (const bad of [{grid, mapped: [], mappedSource: 'x'}, {grid, mapped, mappedSource: ' '}, {grid, mapped, mappedSource: 'x', candidatesHa: [0]}, {grid: {...grid, cols: 2}, mapped, mappedSource: 'x'}]) {
    const r = calibrateStreamArea(bad);
    assert.equal(r.status, 'incomplete');
    assert.ok(r.reasons.length);
  }
});
