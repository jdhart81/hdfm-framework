#!/usr/bin/env node
// dfm-terrain vermont --bbox west,south,east,north --out DIR [--zoom 12] [--saddles 6]
// Fetches public elevation for the box, reads the stream lines off it at several thresholds,
// compares each reading with Vermont's mapped streams, and writes the best-matching lines, the
// elevation grid (an Esri ASCII file the website's "Open your own landscape" page opens) and the
// comparison. Public data only; nothing about anyone's land is fetched or kept.
import {mkdir, writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {loadElevation, calibrateStreamArea, fetchLayer, mapStreams, VERMONT, FetchError} from '../src/index.mjs';
import {sourceLine} from '../src/vermont.mjs';
import {linesFromElevation} from '../../dfm-core/src/index.mjs';

const args = process.argv.slice(2);
const opt = name => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : undefined; };
if (args[0] !== 'vermont' || !opt('bbox') || !opt('out')) {
  console.error('usage: dfm-terrain vermont --bbox west,south,east,north --out DIR [--zoom 12] [--saddles 6]');
  process.exit(2);
}
const fc = features => JSON.stringify({type: 'FeatureCollection', features});
const pct = v => `${Math.round(v * 100)}%`;
try {
  const bbox = opt('bbox').split(',').map(Number), today = new Date().toISOString().slice(0, 10);
  const {grid, source} = await loadElevation({bbox, zoom: opt('zoom') ? Number(opt('zoom')) : 12, today});
  const mapped = mapStreams(await fetchLayer({...VERMONT.streams, bbox}));
  const mappedSource = sourceLine(VERMONT.streams, today);
  const cal = calibrateStreamArea({grid, mapped: mapped.features, mappedSource});
  if (cal.status !== 'ok') { console.error(`not calibrated: ${cal.reasons.join(' ')}`); process.exit(1); }
  const started = performance.now();
  const lines = linesFromElevation(grid, {streamAreaM2: cal.recommended.streamAreaM2, streamAreaSource: cal.recommended.streamAreaSource, saddles: opt('saddles') ? Number(opt('saddles')) : 6});
  const ms = Math.round(performance.now() - started);
  if (lines.status !== 'ok') { console.error(`lines not read: ${lines.reasons.join(' ')}`); process.exit(1); }
  const out = opt('out');
  await mkdir(out, {recursive: false});
  const asc = [`ncols ${grid.cols}`, `nrows ${grid.rows}`, `xllcorner ${grid.west}`, `yllcorner ${grid.south}`, `cellsize ${grid.cellDeg}`, 'NODATA_value -9999',
    ...Array.from({length: grid.rows}, (_, r) => grid.values.slice(r * grid.cols, (r + 1) * grid.cols).join(' '))].join('\n') + '\n';
  await writeFile(join(out, 'elevation.asc'), asc);
  await writeFile(join(out, 'streams-from-elevation.geojson'), fc(lines.streams));
  await writeFile(join(out, 'links-from-elevation.geojson'), fc(lines.connectors));
  await writeFile(join(out, 'streams-mapped.geojson'), fc(mapped.features));
  await writeFile(join(out, 'terrain.json'), JSON.stringify({bbox, sources: {elevation: source, mappedStreams: mappedSource}, grid: {cols: grid.cols, rows: grid.rows, cellDeg: grid.cellDeg}, mapped: {streams: mapped.features.length, dropped: mapped.dropped},
    calibration: cal, lines: {engine: lines.engine, inputChecksum: lines.inputChecksum, summary: lines.summary, parameters: lines.parameters, warnings: lines.warnings, limitations: lines.limitations, ms}}, null, 1));
  console.log(`${grid.cols} by ${grid.rows} cells of about ${lines.summary.cellHeightM} m, ${lines.summary.reliefM} m of relief, ${pct(lines.summary.filledShare)} flat or filled. ${mapped.features.length} mapped streams.`);
  console.log('threshold  streams  order  derived km  mapped found  derived on mapped');
  for (const t of cal.table) console.log(`${String(t.streamAreaHa).padStart(6)} ha  ${String(t.streams).padStart(7)}  ${String(t.highestOrder).padStart(5)}  ${String(t.derivedKm).padStart(10)}  ${pct(t.mappedFound).padStart(12)}  ${pct(t.derivedOnMapped).padStart(17)}`);
  console.log(`Recommended: ${cal.recommended.streamAreaM2 / 1e4} ha. ${lines.summary.streams} streams to order ${lines.summary.highestOrder}, ${lines.summary.ridges} ridges, ${lines.summary.saddles} saddle links, read in ${ms} ms.`);
} catch (e) {
  if (e instanceof FetchError || e.code === 'EEXIST') { console.error(`not fetched: ${e.message}`); process.exit(1); }
  throw e;
}
