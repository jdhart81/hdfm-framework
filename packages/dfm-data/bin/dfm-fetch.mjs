#!/usr/bin/env node
// dfm-fetch vermont --bbox west,south,east,north --out DIR [--match-m 30] [--unmatched none|assumed]
// Writes streams, roads, structures and crossings as GeoJSON, with sources.json and the crossing summary.
import {mkdir, writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {readFile} from 'node:fs/promises';
import {loadVermont, loadPublicLand, publicLandAccount, FetchError} from '../src/index.mjs';

const args = process.argv.slice(2);
const opt = name => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : undefined; };
const fc = features => JSON.stringify({type: 'FeatureCollection', features});
if (args[0] === 'public-land' && opt('bbox') && opt('out')) {
  // dfm-fetch public-land --bbox west,south,east,north --out DIR [--landscape FILE.geojson] [--plan FILE.geojson] [--spacing-m 50]
  // Public and protected land anywhere in the United States (PAD-US), and who manages the ground inside a landscape or parcel.
  try {
    const bbox = opt('bbox').split(',').map(Number), out = opt('out');
    const r = await loadPublicLand({bbox});
    await mkdir(out, {recursive: false});
    await writeFile(join(out, 'public-land.geojson'), fc(r.units));
    const [w, s, e, n] = bbox;
    const landscape = opt('landscape') ? JSON.parse(await readFile(opt('landscape'), 'utf8')) : {type: 'Polygon', coordinates: [[[w, s], [e, s], [e, n], [w, n], [w, s]]]};
    const plan = opt('plan') ? JSON.parse(await readFile(opt('plan'), 'utf8')) : undefined;
    const account = publicLandAccount({units: r.units, landscape, plan, spacingM: opt('spacing-m') ? Number(opt('spacing-m')) : 50});
    await writeFile(join(out, 'public-land-account.json'), JSON.stringify({sources: r.sources, account}, null, 2));
    console.log(`${r.units.length} units. ${account.landscape.listedHa} of ${account.landscape.areaHa} ha listed in the national inventory.`);
    for (const c of account.landscape.byClass) console.log(`  ${c.class}: ${c.ha} ha`);
    process.exit(0);
  } catch (e) {
    if (e instanceof FetchError || e.code === 'EEXIST') { console.error(`not fetched: ${e.message}`); process.exit(1); }
    throw e;
  }
}
if (args[0] !== 'vermont' || !opt('bbox') || !opt('out')) {
  console.error('usage: dfm-fetch vermont --bbox west,south,east,north --out DIR [--match-m 30] [--unmatched none|assumed]\n       dfm-fetch public-land --bbox west,south,east,north --out DIR [--landscape FILE.geojson] [--plan FILE.geojson] [--spacing-m 50]');
  process.exit(2);
}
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
