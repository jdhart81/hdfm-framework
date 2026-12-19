// A small piece of real ground for "Open your own landscape": public elevation for part of the
// Mad River valley in Vermont, with the state's mapped streams to compare the engine's reading
// against. Written to src/vendor/real-terrain.js and committed, because the site makes no network
// request at run time.   npm run vendor:terrain   (needs the network; run by hand, rarely)
//
// Public data only: Terrain Tiles on the AWS Open Data registry (in the United States mostly the
// USGS 3D Elevation Program) and the Vermont Hydrography Dataset. No ownership, and nothing about
// anyone's land.
import {writeFile} from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const data = path.join(root, '..', '..', 'packages', 'dfm-data', 'src');
const {loadElevation, fetchLayer, mapStreams, VERMONT} = await import(path.join(data, 'index.mjs'));
const {sourceLine} = await import(path.join(data, 'vermont.mjs'));

const BBOX = [-72.800, 44.218, -72.754, 44.251], NAME = 'Mad River valley near Moretown, Vermont (real elevation)';
const today = new Date().toISOString().slice(0, 10);
const {grid, source} = await loadElevation({bbox: BBOX, zoom: 12, today});
const [w, s, e, n] = [grid.west, grid.south, grid.west + grid.cols * grid.cellDeg, grid.south + grid.rows * grid.cellDeg];
// Mapped streams, cut to the grid and rounded to about a meter.
const inside = ([x, y]) => x >= w && x <= e && y >= s && y <= n;
const mapped = [];
for (const f of mapStreams(await fetchLayer({...VERMONT.streams, bbox: BBOX})).features) {
  const parts = f.geometry.type === 'LineString' ? [f.geometry.coordinates] : f.geometry.coordinates;
  for (const part of parts) {
    let run = [];
    const flush = () => { if (run.length >= 2) mapped.push({type: 'Feature', geometry: {type: 'LineString', coordinates: run}, properties: {stream_order: f.properties.stream_order}}); run = []; };
    for (const p of part) { if (inside(p)) run.push([Math.round(p[0] * 1e5) / 1e5, Math.round(p[1] * 1e5) / 1e5]); else flush(); }
    flush();
  }
}
const out = {name: NAME, about: 'Real public elevation for 3.7 by 3.7 km of the Mad River valley in Vermont, with the streams the state has mapped drawn for comparison. No ownership and nothing private.',
  // Elevations in decimeters, to keep the file small.
  grid: {west: grid.west, south: grid.south, cellDeg: grid.cellDeg, cols: grid.cols, rows: grid.rows, decimeters: grid.values.map(v => Math.round(v * 10))},
  mapped, sources: {elevation: source.line, mapped: sourceLine(VERMONT.streams, today), attribution: 'Elevation: Terrain Tiles (Mapzen, AWS Open Data), from USGS 3DEP and other public sources. Streams: Vermont Center for Geographic Information.'}};
const text = `/* Real public elevation and mapped streams for a piece of the Mad River valley, Vermont. Written by scripts/vendor-terrain.mjs on ${today}. Do not edit. */\nexport const REAL_TERRAIN = ${JSON.stringify(out)};\n`;
await writeFile(path.join(root, 'src', 'vendor', 'real-terrain.js'), text);
console.log(`Wrote src/vendor/real-terrain.js (${Math.round(text.length / 1024)} kB): ${grid.cols} by ${grid.rows} cells, ${mapped.length} mapped stream lines.`);
