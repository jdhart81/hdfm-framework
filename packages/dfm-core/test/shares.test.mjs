// Parcel shares. Each test names the invariant in src/outlook.mjs it checks.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import Ajv2020 from 'ajv/dist/2020.js';
import {deriveSpine, parcelShares, buildOutFrontier, checkConnectivitySync, canonicalJSON} from '../src/index.mjs';
import {watershed, withAges} from '../fixtures/watershed.mjs';
import {rect} from '../fixtures/woodlot.mjs';

const results = JSON.parse(await readFile(new URL('../../dfm-schema/spine-results.schema.json', import.meta.url), 'utf8'));
const ajv = new Ajv2020({allErrors: true, strict: false});
ajv.addSchema(results);
const valid = r => { const v = ajv.getSchema(`${results.$id}#/$defs/parcelShares`); assert.ok(v(r), JSON.stringify(v.errors)); };
const base = {...watershed(), retained: withAges(deriveSpine(watershed()).features)};
const banded = {...base, params: {...base.params, retainedShareBand: [0.2, 0.3], retainedShareBandSource: 'Fixture band'}};
const shares = parcelShares(base), withBand = parcelShares(banded);
const by = r => Object.fromEntries(r.parcels.map(p => [p.parcel, p]));

test('PS1 every parcel is listed once, in ID order, with its area, kept ground, spine and consent', () => {
  assert.equal(shares.status, 'ok', shares.reasons.join(' '));
  valid(shares); valid(withBand);
  assert.deepEqual(shares.parcels.map(p => p.parcel), base.parcels.map(f => f.properties.dfm_id).sort());
  assert.deepEqual(shares.parcels.filter(p => p.consent === 'covered').map(p => p.parcel), ['woodlot-1', 'woodlot-2', 'woodlot-3']);
  for (const p of shares.parcels) {
    assert.ok(p.areaM2 > 0 && p.keptM2 >= p.spineM2 && p.keptM2 <= p.areaM2, p.parcel);
    assert.equal(p.workingM2, p.areaM2 - p.keptM2);
    assert.ok(Math.abs(p.share - p.keptM2 / p.areaM2) < 1e-12);
    assert.equal(p.band, undefined, 'no band is judged unless one is recorded');
  }
  // The spine on parcels with consent is what the frontier reports as committed.
  const covered = shares.parcels.filter(p => p.consent === 'covered').reduce((t, p) => t + p.spineM2, 0);
  assert.ok(Math.abs(covered - buildOutFrontier(base).committed.spineM2) <= 3);
  // The north woodlot holds a core as well as spine, so it keeps more than its spine.
  assert.ok(by(shares)['woodlot-2'].keptM2 > by(shares)['woodlot-2'].spineM2);
});

test('PS2 a recorded band places each parcel and the total: the landscape can be within while holdings are not', () => {
  assert.equal(withBand.total.band, 'within');
  assert.ok(withBand.total.share > 0.2 && withBand.total.share < 0.3);
  const bands = by(withBand);
  assert.equal(bands['woodlot-1'].band, 'above');
  assert.ok(withBand.parcels.some(p => p.band === 'below') && withBand.parcels.some(p => p.band === 'within'));
  for (const p of withBand.parcels) assert.equal(p.band, p.share < 0.2 ? 'below' : p.share > 0.3 ? 'above' : 'within');
  assert.deepEqual(withBand.parameters, {retainedShareBand: [0.2, 0.3], retainedShareBandSource: 'Fixture band'});
  for (const bad of [[0.3, 0.2], [0.2], [-0.1, 0.3], [0.2, 1.2], 'wide', [0.2, 'x']]) {
    const r = parcelShares({...base, params: {...base.params, retainedShareBand: bad, retainedShareBandSource: 'x'}});
    assert.equal(r.status, 'incomplete', JSON.stringify(bad));
    assert.match(r.reasons.join(' '), /retainedShareBand must be \[min, max\]/);
  }
  assert.match(parcelShares({...base, params: {...base.params, retainedShareBand: [0.2, 0.3]}}).reasons.join(' '), /retainedShareBandSource must record where the band comes from/);
});

test('PS3 the total is measured on the union of the parcels, and overlapping parcels are named', () => {
  const sum = key => shares.parcels.reduce((t, p) => t + p[key], 0);
  assert.equal(shares.total.parcels, 9);
  assert.ok(Math.abs(shares.total.areaM2 - sum('areaM2')) <= 9, 'the fixture parcels tile the map');
  assert.ok(Math.abs(shares.total.keptM2 - sum('keptM2')) <= 9);
  assert.deepEqual(shares.warnings, []);
  // The same parcel mapped twice: listed twice, counted once in the total, with a warning.
  const twin = {...base.parcels[0], properties: {...base.parcels[0].properties, dfm_id: 'woodlot-1-again'}};
  const doubled = parcelShares({...base, parcels: [...base.parcels, twin]});
  assert.equal(doubled.parcels.length, 10);
  assert.ok(Math.abs(doubled.total.areaM2 - shares.total.areaM2) <= 2);
  assert.match(doubled.warnings.join(' '), /Parcels overlap by about [\d,]+ m² in all/);
});

test('PS4 additive: the check is unchanged, parcels with nothing kept report zero, and bad input is incomplete', () => {
  // A recorded band changes the input's checksum and nothing the check decides.
  const core = r => canonicalJSON({status: r.status, reasons: r.reasons, warnings: r.warnings, linkedBefore: r.linkedBefore, linkedAfter: r.linkedAfter, areas: r.areas});
  assert.ok(core(checkConnectivitySync(banded)) === core(checkConnectivitySync(base)), 'the check decides the same with a band recorded');
  const far = {type: 'Feature', geometry: rect(3000, 3000, 3200, 3200), properties: {dfm_id: 'far-lot', consent: 'none'}};
  const lone = by(parcelShares({...base, parcels: [...base.parcels, far]}))['far-lot'];
  assert.deepEqual([lone.keptM2, lone.spineM2, lone.share, lone.workingM2], [0, 0, 0, lone.areaM2]);
  for (const bad of [null, {}, {...base, parcels: []}]) { const r = parcelShares(bad); assert.equal(r.status, 'incomplete'); assert.ok(r.reasons.length); }
  assert.equal(canonicalJSON(parcelShares(structuredClone(base))), canonicalJSON(shares));
  assert.match(shares.limitations.join(' '), /A share is ground, not value/);
});
