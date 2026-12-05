// Wooded ground and inventory crossings. Each test names the invariant in src/ground.mjs it checks.
// Fixtures are drawn in local meters at the equator (fixtures/woodlot.mjs), so areas are hand-checkable.
import test from 'node:test';
import assert from 'node:assert/strict';
import {clipSpineToWooded, crossingsFromInventory, checkConnectivitySync, deriveSpine, spineNetwork, GROUND_VERSION, CROSSING_STATUS} from '../src/index.mjs';
import {intersect, difference, union, areaM2} from '../src/geo.mjs';
import {pt, rect, woodlot} from '../fixtures/woodlot.mjs';

const poly = (dfmId, x0, y0, x1, y1, extra = {}) => ({type: 'Feature', geometry: rect(x0, y0, x1, y1), properties: {dfm_id: dfmId, ...extra}});
const line = (dfmId, coords) => ({type: 'Feature', geometry: {type: 'LineString', coordinates: coords.map(([x, y]) => pt(x, y))}, properties: {dfm_id: dfmId}});
const at = (dfmId, x, y, extra = {}) => ({type: 'Feature', geometry: {type: 'Point', coordinates: pt(x, y)}, properties: {dfm_id: dfmId, ...extra}});
const near = (got, want, tol = 0.005) => assert.ok(Math.abs(got - want) <= Math.max(1, want * tol), `${got} vs ${want}`);
const SRC = 'Fixture canopy layer, 2026';

// Section a: 1000 x 100 m. Section b: 100 x 500 m, overlapping a by 100 x 100 m. Section c: 100 x 100 m in the open.
// Wooded w1 covers the first 600 m of a; w2 covers the top 200 m of b.
const ground = (extra = {}) => ({
  sections: [poly('a', 0, 0, 1000, 100, {spine: true, origin: 'stream', width_m: 100}), poly('b', 900, 0, 1000, 500, {spine: true}), poly('c', 700, 300, 800, 400)],
  wooded: [poly('w1', 0, -50, 600, 200), poly('w2', 900, 300, 1000, 600)],
  params: {woodedSource: SRC},
  ...extra,
});
const byId = r => Object.fromEntries(r.features.map(f => [f.properties.dfm_id, f]));

test('WG1: each clipped section lies inside its section and inside wooded ground, and keeps its properties', () => {
  const input = ground(), r = clipSpineToWooded(input);
  assert.equal(r.status, 'ok');
  assert.equal(r.engine, GROUND_VERSION);
  const woodedAll = union(input.wooded), f = byId(r);
  assert.deepEqual(Object.keys(f).sort(), ['a', 'b']);
  for (const [k, clipped] of Object.entries(f)) {
    const section = input.sections.find(s => s.properties.dfm_id === k);
    assert.ok(areaM2(clipped) <= areaM2(section) + 1);
    near(areaM2(intersect(clipped, section)), areaM2(clipped));
    near(areaM2(intersect(clipped, woodedAll)), areaM2(clipped));
  }
  near(areaM2(f.a), 60000); near(areaM2(f.b), 20000);
  assert.equal(f.a.properties.origin, 'stream');
  assert.equal(f.a.properties.width_m, 100);
  assert.equal(f.a.properties.core_class, undefined);
});

test('WG2: clipped part and gap add up to the drafted section and never overlap', () => {
  const input = ground(), r = clipSpineToWooded(input), f = byId(r);
  const gaps = Object.fromEntries(r.gaps.map(g => [g.properties.source_id, g]));
  for (const s of input.sections) {
    const k = s.properties.dfm_id, kept = f[k] ? areaM2(f[k]) : 0, gap = gaps[k] ? areaM2(gaps[k]) : 0;
    near(kept + gap, areaM2(s), 0.0001);
    if (f[k] && gaps[k]) assert.ok(areaM2(intersect(f[k], gaps[k])) < 1);
  }
  near(areaM2(gaps.a), 40000); near(areaM2(gaps.b), 30000); near(areaM2(gaps.c), 10000);
});

test('WG3: records areas, share and source; unwooded sections are left out and named; gaps are not habitat', () => {
  const r = clipSpineToWooded(ground()), f = byId(r);
  near(f.a.properties.drafted_m2, 100000); near(f.a.properties.wooded_m2, 60000);
  assert.ok(Math.abs(f.a.properties.wooded_share - 0.6) < 0.002);
  assert.ok(Math.abs(f.b.properties.wooded_share - 0.4) < 0.002);
  assert.equal(f.a.properties.wooded_source, SRC);
  assert.deepEqual(r.summary.sectionsUnwooded, ['c']);
  assert.ok(r.warnings.some(w => w.includes('no wooded ground') && w.includes('c')));
  for (const g of r.gaps) {
    assert.equal(g.properties.habitat, false);
    assert.equal(g.properties.core_class, undefined);
    assert.ok(g.properties.dfm_id.startsWith('gap-'));
  }
  // a fully wooded section has no gap and a share of 1
  const full = clipSpineToWooded({sections: [poly('s', 100, 0, 500, 100)], wooded: [poly('w', 0, -50, 600, 200)], params: {woodedSource: SRC}});
  assert.equal(full.features[0].properties.wooded_share, 1);
  assert.equal(full.gaps.length, 0);
});

test('WG4, I7: invalid input is incomplete with reasons, never thrown', () => {
  const bad = [
    [null, 'input object'], [{}, 'params must be an object'],
    [ground({params: {}}), 'woodedSource'], [ground({wooded: []}), 'wooded is required'], [ground({sections: []}), 'sections are required'],
    [ground({wooded: [line('l', [[0, 0], [10, 10]])]}), 'must be a polygon'],
    [ground({sections: [poly('', 0, 0, 10, 10)]}), 'dfm_id'], [ground({sections: [poly('x', 0, 0, 10, 10), poly('x', 20, 0, 30, 10)]}), 'unique'],
    [ground({wooded: 'forest'}), 'array of GeoJSON'],
    [ground({params: {woodedSource: SRC, targetShare: [0.3, 0.2], targetShareSource: 's'}}), 'targetShare'],
    [ground({params: {woodedSource: SRC, targetShare: [0.2, 0.3]}}), 'targetShareSource'],
    [ground({boundary: [poly('far', 5000, 5000, 6000, 6000)]}), 'does not overlap the boundary'],
  ];
  for (const [input, needle] of bad) {
    const r = clipSpineToWooded(input);
    assert.equal(r.status, 'incomplete', needle);
    assert.ok(r.reasons.some(x => x.includes(needle)), `${needle}: ${r.reasons}`);
    assert.deepEqual([r.features, r.gaps, r.summary], [[], [], null]);
  }
});

test('WG5: totals count overlapping ground once; the share of wooded ground respects the boundary', () => {
  const r = clipSpineToWooded(ground());
  near(r.summary.draftedM2, 150000);            // 100,000 + 50,000 + 10,000 - 10,000 overlap of a and b
  near(r.summary.woodedBackboneM2, 80000);
  near(r.summary.gapM2, 70000);
  near(r.summary.woodedGroundM2, 180000);       // 600 x 250 + 100 x 300
  assert.ok(Math.abs(r.summary.backboneShareOfWoodedGround - 80 / 180) < 0.002);
  assert.ok(Math.abs(r.summary.woodedShareOfBackbone - 80 / 150) < 0.002);
  assert.equal(r.summary.withinBoundary, false);
  const inside = clipSpineToWooded(ground({boundary: [poly('town', 0, -50, 1000, 500)]}));
  near(inside.summary.woodedGroundM2, 170000);  // w2 above y = 500 is outside the boundary
  assert.ok(Math.abs(inside.summary.backboneShareOfWoodedGround - 80 / 170) < 0.002);
  assert.equal(inside.summary.withinBoundary, true);
  // two identical sections are not counted twice
  const twice = clipSpineToWooded({sections: [poly('s1', 0, 0, 500, 100), poly('s2', 0, 0, 500, 100)], wooded: [poly('w', 0, 0, 500, 100)], params: {woodedSource: SRC}});
  near(twice.summary.woodedBackboneM2, 50000);
});

test('WG6: a target band is reported below, within or above, with its source and a caution', () => {
  const run = band => clipSpineToWooded(ground({params: {woodedSource: SRC, targetShare: band, targetShareSource: 'Planning figure'}}));
  assert.equal(run([0.5, 0.6]).summary.target.position, 'below');
  assert.equal(run([0.2, 0.3]).summary.target.position, 'above');
  const within = run([0.4, 0.5]);
  assert.deepEqual(within.summary.target, {low: 0.4, high: 0.5, source: 'Planning figure', position: 'within'});
  assert.ok(within.limitations.some(l => l.includes('not a field-tested threshold')));
  assert.equal(clipSpineToWooded(ground()).summary.target, null);
});

test('WG: works on a derived spine, and I8: deterministic with a checksum', () => {
  const streams = [{...line('main', [[0, 500], [2000, 500]]), properties: {dfm_id: 'main', stream_order: 1}}];
  const params = {minWidthM: 100, minWidthSource: 'Test value'};
  const spine = deriveSpine({streams, params});
  assert.equal(spine.status, 'ok');
  const input = {sections: spine.features, wooded: [poly('w', -100, 0, 1000, 1000)], params: {woodedSource: SRC}};
  const a = clipSpineToWooded(input), b = clipSpineToWooded(structuredClone(input));
  assert.deepEqual(a, b);
  assert.match(a.inputChecksum, /^sha256:[0-9a-f]{64}$/);
  assert.ok(Math.abs(a.features[0].properties.wooded_share - 0.5) < 0.03);   // half the stream's length is wooded
  assert.equal(a.features[0].properties.spine, true);
  assert.equal(a.features[0].properties.source_id, 'main');
});

// A road along x = 1000 and three streams across it, at y = 200, 500 and 800.
const xing = (structures, params) => ({
  streams: [line('low', [[0, 200], [2000, 200]]), line('mid', [[0, 500], [2000, 500]]), line('high', [[0, 800], [600, 800], [2000, 800]])],
  roads: [line('road', [[1000, 0], [1000, 1000]])],
  structures, ...(params ? {params} : {}),
});
const S = 'Fixture structure inventory, 2025';
const where = r => Object.fromEntries(r.crossings.map(c => [c.properties.stream_id, c]));

test('XR1: a crossing is placed where each stream line crosses a road line, and nowhere else', () => {
  const r = crossingsFromInventory(xing([]));
  assert.equal(r.status, 'ok');
  assert.equal(r.crossings.length, 3);
  const w = where(r);
  for (const [k, y] of [['low', 200], ['mid', 500], ['high', 800]]) {
    const [lon, lat] = w[k].geometry.coordinates, [elon, elat] = pt(1000, y);
    assert.ok(Math.abs(lon - elon) < 1e-9 && Math.abs(lat - elat) < 1e-9, k);
    assert.equal(w[k].properties.road_id, 'road');
  }
  const apart = crossingsFromInventory({streams: [line('s', [[0, 0], [400, 0]])], roads: [line('r', [[500, -100], [500, 100]])], structures: []});
  assert.equal(apart.crossings.length, 0);
  assert.ok(apart.warnings.some(x => x.includes('No stream crosses a road')));
  // a stream that crosses the same road twice gets two crossings
  const twice = crossingsFromInventory({streams: [line('s', [[0, 0], [600, 0], [600, 300], [0, 300]])], roads: [line('r', [[500, -100], [500, 400]])], structures: []});
  assert.equal(twice.crossings.length, 2);
});

test('XR2: passage never exceeds the evidence', () => {
  const cases = [
    [{kind: 'bridge', assessed_on: '2025-06-01'}, 'verified'],
    [{kind: 'bridge', passage_rating: 'full', assessed_on: '2025-06-01'}, 'verified'],
    [{kind: 'bridge'}, 'assumed'],
    [{kind: 'bridge', passage_rating: 'partial', assessed_on: '2025-06-01'}, 'assumed'],
    [{kind: 'bridge', passage_rating: 'none', assessed_on: '2025-06-01'}, 'none'],
    [{kind: 'culvert', passage_rating: 'full', assessed_on: '2024-09-12'}, 'verified'],
    [{kind: 'culvert', passage_rating: 'full'}, 'assumed'],
    [{kind: 'culvert', assessed_on: '2024-09-12'}, 'assumed'],
    [{kind: 'culvert', passage_rating: 'partial', assessed_on: '2024-09-12'}, 'assumed'],
    [{kind: 'culvert', passage_rating: 'unknown'}, 'assumed'],
    [{kind: 'culvert', passage_rating: 'none'}, 'none'],
  ];
  for (const [props, want] of cases) {
    const r = crossingsFromInventory(xing([at('st', 1005, 505, {...props, source: S})]));
    const c = where(r).mid;
    assert.equal(c.properties.passage, want, JSON.stringify(props));
    assert.equal(c.properties.structure_id, 'st');
    assert.ok(c.properties.passage_basis.includes(props.kind));
  }
});

test('XR3: each structure matches at most one crossing, the nearest, within matchM', () => {
  const structures = [
    at('br-near', 1004, 503, {kind: 'bridge', assessed_on: '2025', source: S}),      // 5 m from mid
    at('cv-far', 1020, 500, {kind: 'culvert', passage_rating: 'none', source: S}),   // 20 m from mid: loses to the bridge
    at('cv-out', 1000, 240, {kind: 'culvert', passage_rating: 'full', assessed_on: '2025', source: S}),  // 40 m from low: outside 30 m
    at('cv-lost', 1700, 950, {kind: 'culvert', source: S}),
  ];
  const r = crossingsFromInventory(xing(structures)), w = where(r);
  assert.equal(w.mid.properties.structure_id, 'br-near');
  assert.equal(w.mid.properties.match_m, 5);
  assert.equal(w.low.properties.structure_id, null);
  assert.deepEqual(r.summary.structuresUnmatched, ['cv-far', 'cv-lost', 'cv-out']);
  assert.ok(r.warnings.some(x => x.includes('3 structures')));
  assert.equal(where(crossingsFromInventory(xing(structures, {matchM: 50}))).low.properties.structure_id, 'cv-out');
  // one structure between two streams 20 m apart serves only the nearer one
  const pair = crossingsFromInventory({streams: [line('s1', [[0, 100], [200, 100]]), line('s2', [[0, 120], [200, 120]])], roads: [line('r', [[100, 0], [100, 300]])],
    structures: [at('one', 100, 108, {kind: 'bridge', assessed_on: '2025', source: S})]});
  const pw = where(pair);
  assert.equal(pw.s1.properties.structure_id, 'one');
  assert.equal(pw.s2.properties.structure_id, null);
  assert.equal(pair.summary.withStructure, 1);
});

test('XR3: a nearer unrated record never displaces a rated one', () => {
  const rated = at('rated', 1015, 500, {kind: 'culvert', passage_rating: 'none', assessed_on: '2024', source: S});     // 15 m
  const drain = at('drain', 1002, 501, {kind: 'culvert', passage_rating: 'unknown', source: S});                       // 2 m
  const bare = at('bare', 1003, 500, {kind: 'culvert', source: S});                                                    // 3 m, no rating at all
  for (const structures of [[rated, drain], [drain, rated], [bare, drain, rated]]) {
    const c = where(crossingsFromInventory(xing(structures))).mid;
    assert.deepEqual([c.properties.structure_id, c.properties.passage], ['rated', 'none']);
  }
  // with no rated record in reach, the nearest unrated one is used
  assert.equal(where(crossingsFromInventory(xing([drain, bare]))).mid.properties.structure_id, 'drain');
  // a bridge counts as saying something, and the nearer of two informative records still wins
  const bridge = at('bridge', 1004, 500, {kind: 'bridge', assessed_on: '2025', source: S});
  assert.equal(where(crossingsFromInventory(xing([rated, bridge, drain]))).mid.properties.structure_id, 'bridge');
});

test('XR4: a crossing with no recorded structure is no passage by default, assumed only when asked, and listed', () => {
  const r = crossingsFromInventory(xing([at('br', 1000, 500, {kind: 'bridge', assessed_on: '2025', source: S})]));
  const w = where(r);
  assert.deepEqual([w.low.properties.passage, w.mid.properties.passage, w.high.properties.passage], ['none', 'verified', 'none']);
  assert.deepEqual({verified: r.summary.verified, assumed: r.summary.assumed, none: r.summary.none}, {verified: 1, assumed: 0, none: 2});
  assert.deepEqual(r.summary.toFieldCheck.sort(), [w.high.properties.dfm_id, w.low.properties.dfm_id].sort());
  assert.ok(r.warnings.some(x => x.includes('severs the corridor')));
  assert.ok(w.low.properties.passage_basis.includes('no structure recorded'));
  const lenient = where(crossingsFromInventory(xing([], {unmatched: 'assumed'})));
  assert.deepEqual(Object.values(lenient).map(c => c.properties.passage), ['assumed', 'assumed', 'assumed']);
});

test('XR5: crossings are valid for the check: a recorded bridge carries the corridor, no structure severs it', () => {
  const base = woodlot({crossing: null});
  const streams = [line('brook', [[400, 500], [1600, 500]])];
  const roads = base.roads;
  const none = crossingsFromInventory({streams, roads, structures: []});
  const bridge = crossingsFromInventory({streams, roads, structures: [at('town-bridge-7', 1003, 498, {kind: 'bridge', assessed_on: '2025-08-14'})], params: {structuresSource: S}});
  for (const r of [none, bridge]) for (const c of r.crossings) {
    assert.ok(CROSSING_STATUS.includes(c.properties.passage));
    assert.ok(c.properties.dfm_id && c.properties.stream_id === 'brook' && c.properties.road_id === 'road-1');
    assert.ok(c.properties.source);
  }
  assert.equal(bridge.crossings[0].properties.source, S);
  const linked = input => checkConnectivitySync(input).linkedBefore.length;
  assert.equal(linked({...base, crossings: none.crossings}), 0);
  assert.equal(linked({...base, crossings: bridge.crossings}), 1);
  assert.deepEqual(checkConnectivitySync({...base, crossings: bridge.crossings}).linkedBefore, checkConnectivitySync(woodlot({crossing: 'verified'})).linkedBefore);
  // and the spine network reads them the same way
  const spineInput = {streams: [{...streams[0], properties: {dfm_id: 'brook', stream_order: 1}}], coreAreas: base.coreAreas, roads, params: {...base.params, roadWidthM: 6}};
  const open = spineNetwork({...spineInput, crossings: bridge.crossings}, {cuts: false});
  const shut = spineNetwork({...spineInput, crossings: none.crossings}, {cuts: false});
  assert.equal(open.status, 'ok');
  assert.equal(open.coreLinks.length, 1);
  assert.equal(shut.coreLinks.length, 0);
});

test('XR6, I7, I8: invalid input is incomplete with reasons; results are deterministic', () => {
  const ok = at('s', 1000, 500, {kind: 'bridge', source: S});
  const bad = [
    [null, 'input object'], [xing([], {matchM: 0}), 'matchM'], [xing([], {unmatched: 'verified'}), 'unmatched'],
    [{...xing([]), streams: []}, 'streams are required'], [{...xing([]), roads: []}, 'roads are required'],
    [{...xing([]), roads: [poly('p', 0, 0, 10, 10)]}, 'must be a line'],
    [xing([at('s', 1000, 500, {kind: 'ford', source: S})]), 'kind'],
    [xing([at('s', 1000, 500, {kind: 'culvert', passage_rating: 'good', source: S})]), 'passage_rating'],
    [xing([at('s', 1000, 500, {kind: 'culvert'})]), 'source'],
    [xing([at('', 1000, 500, {kind: 'culvert', source: S})]), 'dfm_id'],
    [xing([ok, ok]), 'unique'], [xing([{...ok, geometry: {type: 'LineString', coordinates: [pt(0, 0), pt(1, 1)]}}]), 'must be a point'],
    [{...xing([]), structures: 'none'}, 'array of GeoJSON'],
  ];
  for (const [input, needle] of bad) {
    const r = crossingsFromInventory(input);
    assert.equal(r.status, 'incomplete', needle);
    assert.ok(r.reasons.some(x => x.includes(needle)), `${needle}: ${r.reasons}`);
    assert.deepEqual([r.crossings, r.summary], [[], null]);
  }
  const input = xing([ok, at('c', 1002, 201, {kind: 'culvert', passage_rating: 'full', assessed_on: '2024', source: S})]);
  const a = crossingsFromInventory(input), b = crossingsFromInventory({...structuredClone(input), structures: structuredClone(input.structures).reverse()});
  assert.deepEqual(a.crossings, b.crossings);
  assert.match(a.inputChecksum, /^sha256:[0-9a-f]{64}$/);
});

test('additive: the check, the spine and the outlook do not read the new module', async () => {
  const {readFile} = await import('node:fs/promises');
  for (const f of ['connectivity', 'spine', 'outlook', 'robust', 'package'])
    assert.ok(!(await readFile(new URL(`../src/${f}.mjs`, import.meta.url), 'utf8')).includes('ground.mjs'), f);
});
