#!/usr/bin/env node
// dfm-fetch vermont --bbox west,south,east,north --out DIR [--match-m 30] [--unmatched none|assumed]
// Writes streams, roads, structures and crossings as GeoJSON, with sources.json and the crossing summary.
import {mkdir, writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {loadVermont, FetchError} from '../src/index.mjs';

const args = process.argv.slice(2);
const opt = name => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : undefined; };
if (args[0] !== 'vermont' || !opt('bbox') || !opt('out')) {
  console.error('usage: dfm-fetch vermont --bbox west,south,east,north --out DIR [--match-m 30] [--unmatched none|assumed]');
  process.exit(2);
}
const fc = features => JSON.stringify({type: 'FeatureCollection', features});
try {
  const r = await loadVermont({bbox: opt('bbox').split(',').map(Number), matchM: opt('match-m') ? Number(opt('match-m')) : undefined, unmatched: opt('unmatched')});
  const out = opt('out');
  await mkdir(out, {recursive: false});
  for (const k of ['streams', 'roads', 'structures']) await writeFile(join(out, `${k}.geojson`), fc(r[k]));
  await writeFile(join(out, 'crossings.geojson'), fc(r.crossings.crossings));
  await writeFile(join(out, 'sources.json'), JSON.stringify({sources: r.sources, crossings: {engine: r.crossings.engine, status: r.crossings.status, reasons: r.crossings.reasons, warnings: r.crossings.warnings, summary: r.crossings.summary, limitations: r.crossings.limitations}}, null, 2));
  const s = r.crossings.summary;
  console.log(`${r.streams.length} streams, ${r.roads.length} roads, ${r.structures.length} structures.`);
  console.log(s ? `${s.streamCrossings} stream crossings: ${s.verified} verified, ${s.assumed} assumed, ${s.none} no passage; ${s.toFieldCheck.length} to check in the field.` : `Crossings not built: ${r.crossings.reasons.join(' ')}`);
} catch (e) {
  if (e instanceof FetchError || e.code === 'EEXIST') { console.error(`not fetched: ${e.message}`); process.exit(1); }
  throw e;
}
