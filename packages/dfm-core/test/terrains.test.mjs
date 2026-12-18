// Any topography: the same functions, with no terrain-specific rule, on ground with no stream at
// all, on a mountain, a coast, a delta and lake country. Each landscape's results are computed
// once and shared. Invariants (T1-T6), stated here because they are about every module at once:
//   T1 Every function answers 'ok' on every terrain: nothing in the engine needs a stream, a
//      valley, a slope or a tree-shaped network.
//   T2 A spine can be made of links alone (SP3): with no stream, links carry it.
//   T3 A link's kind is a record, not a rule: changing every kind changes no result but the
//      recorded origin.
//   T4 Loops are found wherever they are, including in the streams themselves (a delta), and a
//      looped pair survives a single disturbance where a tree's would not.
//   T5 Open water is never habitat. Water the planned-for species cross joins a corridor only
//      within params.gapCrossingM; a core with no habitat to it is reported unlinked, not joined.
//   T6 Climate routes run to cooler ground wherever it lies: up a slope in mountains, and
//      nowhere when the only cooler core cannot be reached.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import Ajv2020 from 'ajv/dist/2020.js';
import {deriveSpine, spineNetwork, projectSpine, climateRoutes, buildOutFrontier, commitmentTerms, parcelShares, checkConnectivitySync,
  toLandscapePackage, fromLandscapePackage, canonicalJSON, SPINE_LINK_KINDS} from '../src/index.mjs';
import {TERRAINS, TERRAIN_NAMES} from '../fixtures/terrains.mjs';

const read = async name => JSON.parse(await readFile(new URL(`../../dfm-schema/${name}.schema.json`, import.meta.url), 'utf8'));
const results = await read('spine-results'), pkgSchema = await read('landscape-package');
const ajv = new Ajv2020({allErrors: true, strict: false});
ajv.addSchema(results);
const valid = (def, r) => { const v = ajv.getSchema(`${results.$id}#/$defs/${def}`); assert.ok(v(r), `${def}: ${JSON.stringify(v.errors)}`); };
const keys = list => (list ?? []).map(p => `${p.a}|${p.b}`).sort();

/** Draft the spine from a terrain's lines, save it as retained habitat, and run everything on it. */
function survey(base) {
  const draft = deriveSpine(base);
  const input = {...base, retained: [...base.retained, ...(draft.features ?? [])]};
  const check = checkConnectivitySync(input);
  return {base, draft, input, check, network: spineNetwork(input, {cuts: true}), climate: climateRoutes(input, check), frontier: buildOutFrontier(input),
    projection: projectSpine(input, {years: [2026, 2126]}), commitments: commitmentTerms(input), shares: parcelShares(input)};
}
const land = Object.fromEntries(TERRAIN_NAMES.map(n => [n, survey(TERRAINS[n]())]));

test('T1 every function answers on every terrain, and each result fits its schema', () => {
  assert.deepEqual(TERRAIN_NAMES, ['plateau', 'mountain', 'coast', 'delta', 'lakes']);
  for (const [name, s] of Object.entries(land)) {
    assert.equal(s.draft.status, 'ok', `${name} draft: ${s.draft.reasons?.join(' ')}`);
    assert.equal(s.check.status, 'pass', `${name} check: ${s.check.reasons?.join(' ')}`);
    for (const k of ['network', 'climate', 'frontier', 'projection', 'commitments', 'shares']) assert.equal(s[k].status, 'ok', `${name} ${k}: ${s[k].reasons?.join(' ')}`);
    valid('derivation', s.draft); valid('network', s.network); valid('climate', s.climate); valid('frontier', s.frontier); valid('projection', s.projection); valid('commitments', s.commitments); valid('parcelShares', s.shares);
    // The landscape travels as a Landscape Package and comes back the same.
    const pkg = toLandscapePackage(s.input, {name});
    assert.equal(canonicalJSON(checkConnectivitySync(fromLandscapePackage(pkg)).linkedAfter), canonicalJSON(s.check.linkedAfter), name);
    // Every section is at least the minimum width, whatever it follows (SP1).
    for (const f of s.draft.features) assert.ok(f.properties.width_m >= s.base.params.minWidthM, `${name} ${f.properties.dfm_id}`);
  }
});

test('T2 with no stream at all, links alone make the spine', () => {
  for (const name of ['plateau', 'coast', 'lakes']) {
    const s = land[name];
    assert.equal(s.base.streams.length, 0, name);
    assert.equal(s.draft.features.length, s.base.connectors.length, name);
    assert.ok(s.draft.features.every(f => f.properties.origin !== 'stream'), name);
    assert.ok(s.check.linkedAfter.length >= 1, name);
  }
  assert.deepEqual(keys(land.plateau.check.linkedAfter), ['core-e|core-n', 'core-e|core-w', 'core-n|core-w']);
  assert.deepEqual(land.plateau.draft.features.map(f => f.properties.origin), ['valley', 'ridge', 'escarpment']);
  // Neither streams nor links: there is nothing to draft, and the engine says what is needed.
  const none = deriveSpine({...TERRAINS.plateau(), connectors: []});
  assert.equal(none.status, 'incomplete');
  assert.match(none.reasons.join(' '), /Spine lines are required/);
});

test('T3 a link\'s kind is a record, not a rule: every kind is accepted and none changes a result', () => {
  for (const k of ['slope', 'contour', 'terrace', 'levee', 'dune']) assert.ok(SPINE_LINK_KINDS.includes(k), k);
  const kindEnum = pkgSchema.properties.layers.properties.connectors.items.properties.properties.properties.kind.enum;
  assert.deepEqual(kindEnum, SPINE_LINK_KINDS);
  const base = TERRAINS.plateau(), was = land.plateau;
  for (const kind of SPINE_LINK_KINDS) {
    const same = {...base, connectors: base.connectors.map(f => ({...f, properties: {...f.properties, kind}}))};
    const d = deriveSpine(same);
    assert.equal(d.status, 'ok', kind);
    assert.ok(d.features.every(f => f.properties.origin === kind), kind);
    assert.equal(canonicalJSON(d.features.map(f => f.geometry)), canonicalJSON(was.draft.features.map(f => f.geometry)), `${kind}: the corridors are the same`);
  }
  const relabelled = {...base, connectors: base.connectors.map(f => ({...f, properties: {...f.properties, kind: 'planned'}}))};
  const input = {...relabelled, retained: deriveSpine(relabelled).features};
  assert.deepEqual(keys(checkConnectivitySync(input).linkedAfter), keys(was.check.linkedAfter));
  assert.equal(deriveSpine({...base, connectors: base.connectors.map(f => ({...f, properties: {...f.properties, kind: 'cliff'}}))}).status, 'incomplete');
});

test('T4 loops are found where they are: ridges on a plateau, channels in a delta, shores round a lake', () => {
  const {plateau, delta, lakes, mountain, coast} = land;
  // Three links in a ring: every pair has a second way round, and no single disturbance separates any.
  assert.deepEqual([plateau.network.summary.loops, plateau.network.summary.dendritic, plateau.network.summary.robustPairs, plateau.network.singlePointsOfFailure.length], [1, false, 3, 0]);
  // A delta's channels split and rejoin: the loop is in the streams, with no link drawn to make it.
  assert.deepEqual([delta.network.summary.loops, delta.network.summary.dendritic], [1, false]);
  assert.deepEqual(keys(delta.check.linkedAfter).length, 6);
  assert.ok(delta.network.singlePointsOfFailure.length > 0, 'the river above the split, the mouth below it and each levee are still single');
  // Round a lake by the moraine or the terrace: the two shores survive losing either.
  assert.deepEqual([lakes.network.summary.loops, lakes.network.summary.robustPairs, lakes.network.singlePointsOfFailure.length], [1, 1, 0]);
  // A single valley and a single strand are trees: every pair hangs on one line.
  for (const tree of [mountain, coast]) assert.deepEqual([tree.network.summary.loops, tree.network.summary.dendritic, tree.network.summary.robustPairs], [0, true, 0]);
});

test('T5 open water is never habitat: an inlet is crossed only within the recorded gap, and an island with no habitat to it is unlinked', () => {
  // The 40 m inlet cuts the shoreline corridor. With a 60 m crossing distance the east head is still linked.
  assert.deepEqual(keys(land.coast.check.linkedAfter), ['back-dune|cove-w', 'back-dune|head-e', 'cove-w|head-e']);
  assert.match(land.coast.draft.warnings.join(' '), /link strand overlaps mapped open water inlet/);
  // With no crossing distance recorded, the same inlet separates it, and the check says which cores.
  const noGap = TERRAINS.coast({gap: 0});
  const cut = checkConnectivitySync({...noGap, retained: deriveSpine(noGap).features});
  assert.deepEqual(keys(cut.linkedAfter), ['back-dune|cove-w']);
  assert.match(cut.warnings.join(' '), /Cores cove-w and head-e are not linked/);
  // The island: 350 m of lake on every side. Nothing is drawn to it and nothing is claimed.
  assert.deepEqual(keys(land.lakes.check.linkedAfter), ['east-shore|west-shore']);
  assert.match(land.lakes.check.warnings.join(' '), /Cores island and west-shore are not linked/);
  assert.match(land.lakes.network.warnings.join(' '), /Core island is not reached by any spine line/);
  // Water never counts as kept ground or spine.
  for (const name of ['coast', 'lakes']) assert.ok(land[name].shares.total.share < 0.2, name);
});

test('T6 climate routes run to cooler ground wherever it lies: up a slope, or nowhere when it cannot be reached', () => {
  const by = s => Object.fromEntries(s.climate.cores.map(c => [c.id, c]));
  // Mountain: the valley floor and the mid slope both reach the alpine core, far cooler than the 2 °C planned for.
  const m = by(land.mountain);
  assert.deepEqual([m['valley-floor'].status, m['valley-floor'].coolest.id, m['mid-slope'].status, m.alpine.status], ['route', 'alpine', 'route', 'coolest']);
  assert.ok(m['valley-floor'].coolingC >= 7);
  assert.deepEqual(land.mountain.climate.flagged, []);
  // Flat coast and delta: cooler ground exists inside the landscape, but not cooler by enough. Flagged 'short', never 'route'.
  for (const name of ['coast', 'delta', 'plateau']) assert.ok(land[name].climate.cores.every(c => c.status === 'coolest' || c.status === 'short'), name);
  // Lakes: the island is the coolest ground and cannot be reached, so the west shore has no route.
  const l = by(land.lakes);
  assert.deepEqual([l.island.status, l['west-shore'].status, l['east-shore'].status], ['coolest', 'none', 'short']);
});
