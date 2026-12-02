// Crown trees are never cut inside corridors and cores (CC1 to CC5, docs/DFM_DEFINITION.md).
//   CC1  LIGHT_INTENSITIES holds no treatment that cuts crown trees.
//   CC2  A crown-cutting treatment is never a permitted light treatment, whatever permission
//        and reason are recorded: it removes habitat like any other harvest, and the result
//        says why.
//   CC3  Every other treatment is judged exactly as before.
//   CC4  A package that records a crown-cutting permission still reads and validates; the
//        engine does not honor the permission.
//   CC5  Results carry the 0.4.0 engine versions, because the answer for such a unit changed.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import Ajv2020 from 'ajv/dist/2020.js';
import {
  checkConnectivity, checkConnectivitySync, toLandscapePackage, fromLandscapePackage, deriveSpine, projectSpine,
  LIGHT_INTENSITIES, CROWN_CUT_INTENSITIES, CROWN_CUT_REASON, ENGINE_VERSION, SPINE_VERSION, OUTLOOK_VERSION,
} from '../src/index.mjs';
import {woodlot, UNITS} from '../fixtures/woodlot.mjs';

const linked = (r, a = 'core-A', b = 'core-B') => r.linkedAfter.some(p => p.a === a && p.b === b);
const withUnit = (unit, opts = {}) => { const input = woodlot({...opts, treatments: []}); input.treatments = [unit]; return input; };
const unit = (name, props = {}) => ({...UNITS[name], properties: {...UNITS[name].properties, ...props}});

test('CC1 no light treatment cuts crown trees', () => {
  assert.deepEqual(CROWN_CUT_INTENSITIES, ['single-tree-selection']);
  for (const t of CROWN_CUT_INTENSITIES) assert.ok(!LIGHT_INTENSITIES.includes(t), `${t} is not a light treatment`);
  assert.ok(LIGHT_INTENSITIES.includes('light-thinning'));
  assert.match(CROWN_CUT_REASON, /crown trees are never cut inside a corridor or core/);
});

test('CC2 single-tree selection across the only corridor fails, however it is permitted', async () => {
  const r = await checkConnectivity(woodlot({treatments: ['select-3']}));
  assert.equal(r.status, 'fail');
  assert.ok(!linked(r));
  assert.deepEqual(r.lostLinks[0].causes, ['select-3']);
  assert.match(r.warnings.join(' '), /Treatment select-3 is marked corridor_permitted but cuts crown trees, and crown trees are never cut inside a corridor or core; treated as not permitted\./);
  assert.match(r.reasons.join(' '), /Treatment select-3 overlaps retained habitat or a core by \d+ m²; its light-treatment permission does not hold because it cuts crown trees/);
});

test('CC2 the same answer as the clearcut on the same footprint', () => {
  const cut = checkConnectivitySync(woodlot({treatments: ['harvest-3']}));
  const sel = checkConnectivitySync(woodlot({treatments: ['select-3']}));
  assert.equal(sel.status, cut.status);
  assert.deepEqual(sel.linkedAfter, cut.linkedAfter);
  assert.equal(sel.areas.habitatAfterM2, cut.areas.habitatAfterM2, 'it removes exactly the habitat a clearcut would');
});

test('CC2 it fails by overlap even where the link itself survives', () => {
  const r = checkConnectivitySync(withUnit(unit('edge-cut', {intensity: 'single-tree-selection', corridor_permitted: true, reason: 'Selection harvest.'}), {corridorWidth: 400}));
  assert.equal(r.status, 'fail');
  assert.ok(linked(r), 'the link survives in a 400 m corridor');
  assert.match(r.reasons.join(' '), /edge-cut overlaps retained habitat or a core by \d+ m²; its light-treatment permission does not hold because it cuts crown trees/);
});

test('CC2 no reason and no wording rescues it', () => {
  for (const reason of ['Canopy retained above 90%.', 'Forester approved.', '']) {
    const r = checkConnectivitySync(withUnit(unit('select-3', {reason})));
    assert.equal(r.status, 'fail', `reason "${reason}"`);
    assert.match(r.warnings.join(' '), /cuts crown trees/);
  }
});

test('CC3 single-tree selection away from retained habitat is an ordinary treatment', () => {
  const r = checkConnectivitySync(withUnit(unit('harvest-1', {intensity: 'single-tree-selection'})));
  assert.equal(r.status, 'pass', r.reasons.join(' '));
  assert.doesNotMatch(r.warnings.join(' '), /crown trees/);
});

test('CC3 light thinning beneath the canopy is still a permitted light treatment', async () => {
  const r = await checkConnectivity(woodlot({treatments: ['thin-3']}));
  assert.equal(r.status, 'pass', r.reasons.join(' '));
  assert.ok(linked(r));
  assert.match(r.warnings.join(' '), /thin-3 overlaps retained habitat or a core as a permitted light treatment/);
  assert.doesNotMatch(r.warnings.join(' '), /crown trees/);
  for (const t of LIGHT_INTENSITIES.filter(x => x !== 'restoration-planting')) {
    const x = checkConnectivitySync(withUnit(unit('thin-3', {intensity: t})));
    assert.equal(x.status, 'pass', `${t}: ${x.reasons.join(' ')}`);
  }
});

test('CC3 an unpermitted crown cut reads as any unpermitted overlap', () => {
  const r = checkConnectivitySync(withUnit(unit('select-3', {corridor_permitted: undefined})));
  assert.equal(r.status, 'fail');
  assert.match(r.reasons.join(' '), /without a recorded light-treatment permission/);
  assert.doesNotMatch(r.warnings.join(' '), /crown trees/);
});

test('CC4 a package recording the old permission still validates and reads; the engine refuses it', async () => {
  const ajv = new Ajv2020({allErrors: true, strict: false});
  const valid = ajv.compile(JSON.parse(await readFile(new URL('../../dfm-schema/landscape-package.schema.json', import.meta.url), 'utf8')));
  const pkg = toLandscapePackage(woodlot({treatments: ['select-3']}), {name: 'Crown cut', generator: 'test', created: '2026-12-01T00:00:00.000Z'});
  assert.ok(valid(pkg), JSON.stringify(valid.errors));
  const r = checkConnectivitySync(fromLandscapePackage(pkg));
  assert.equal(r.status, 'fail');
  assert.match(r.warnings.join(' '), /cuts crown trees/);
});

test('CC5 results carry the 0.4.0 engine versions', () => {
  assert.equal(ENGINE_VERSION, 'dfm-connectivity-0.4.0');
  assert.equal(SPINE_VERSION, 'dfm-spine-0.4.0');
  assert.equal(OUTLOOK_VERSION, 'dfm-outlook-0.4.0');
  assert.equal(checkConnectivitySync(woodlot()).engine, ENGINE_VERSION);
});
