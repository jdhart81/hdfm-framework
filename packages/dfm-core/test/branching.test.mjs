// The loop design: where to add links to a stream backbone so it stops being a tree (LD1 to LD8).
import test from 'node:test';
import assert from 'node:assert/strict';
import {loopDesign, landscapePlan, BRANCHING_VERSION, LANDSCAPE_SHARE_BAND} from '../src/index.mjs';

// A flat map in metres at the equator, where a metre is the same east and north to a part in a thousand.
const M = 1 / 111320;
const at = (x, y) => [Math.round(x * M * 1e7) / 1e7, Math.round(y * M * 1e7) / 1e7];
const stream = (id, order, ...pts) => ({type: 'Feature', properties: {dfm_id: id, stream_order: order}, geometry: {type: 'LineString', coordinates: pts.map(p => at(...p))}});
const rect = (x0, y0, x1, y1) => ({type: 'Feature', properties: {dfm_id: 'landscape'}, geometry: {type: 'Polygon', coordinates: [[at(x0, y0), at(x1, y0), at(x1, y1), at(x0, y1), at(x0, y0)]]}});
const params = {minWidthM: 60, minWidthSource: 'fixture', spineWidthByOrderM: {1: 80, 3: 100}, spineWidthSource: 'fixture', connectorWidthM: 80, connectorWidthSource: 'fixture link width'};
const metres = ([lon, lat]) => [lon / M, lat / M];
const close = (a, b, tolerance, what) => assert.ok(Math.abs(a - b) <= tolerance, `${what}: ${a} is not within ${tolerance} of ${b}`);

// A trunk running east to its outlet, in three pieces, with two tributaries from the north
// 400 m apart. Lines are drawn upstream to downstream.
//
//        T1 tip (400,600)      T2 tip (800,600)
//            |                     |
//   (0,0)----+---------------------+------(1200,0) outlet
//     trunk-w      trunk-m            trunk-e
const two = {
  streams: [
    stream('trunk-w', 3, [0, 0], [400, 0]), stream('trunk-m', 3, [400, 0], [800, 0]), stream('trunk-e', 3, [800, 0], [1200, 0]),
    stream('T1', 1, [400, 600], [400, 0]), stream('T2', 1, [800, 600], [800, 0]),
  ],
  landscape: rect(-100, -200, 1300, 800),
  params,
};

test('LD1 to LD4, by hand: one link between the two tributary tips closes the loop through three lines', () => {
  const r = loopDesign(two, {maxLinkM: 500});
  assert.equal(r.status, 'ok', r.reasons.join(' '));
  assert.equal(r.engine, BRANCHING_VERSION);
  // LD1: the backbone as landscapePlan reads it.
  const plan = landscapePlan(two);
  assert.equal(r.before.share, plan.summary.planShare);
  assert.equal(r.before.planHa, plan.summary.planHa);
  assert.equal(r.before.bridges, 5);
  // LD2: the only pair of tips within 500 m with nothing between them: T1 and T2, 400 m apart.
  // (The trunk's west tip is 721 m from T1's tip; T1's tip is 600 m from the trunk.)
  assert.equal(r.counted.tips, 3);
  assert.equal(r.counted.candidates, 1);
  assert.equal(r.links.length, 1);
  const [a, b] = r.links[0].geometry.coordinates.map(metres);
  close(a[0], 400, 0.2, 'link start x'); close(a[1], 600, 0.2, 'link start y');
  close(b[0], 800, 0.2, 'link end x'); close(b[1], 600, 0.2, 'link end y');
  assert.deepEqual(r.chosen, [{id: 'loop-link-1', from: 'T1', to: 'T2', purpose: 'loop', joinsNetworks: false, lands: 'tip', lengthM: 400, widthM: 80, bridgesClosed: 3, exposureRemovedHa: 4.5}]);
  assert.deepEqual(r.links[0].properties, {dfm_id: 'loop-link-1', kind: 'ridge', width_m: 80, width_source: 'fixture link width', proposed_by: BRANCHING_VERSION, from: 'T1', to: 'T2'});
  // LD3, by hand. Corridor as length times width: each trunk piece 400 m x 100 m = 4 ha, each
  // tributary 600 m x 80 m = 4.8 ha. Upstream of each line, itself included:
  //   trunk-w 4, T1 4.8, trunk-m 4 + 4 + 4.8 = 12.8, T2 4.8, trunk-e 4 + 12.8 + 4.8 = 21.6.
  // Every line is a bridge: (400 x 4 + 600 x 4.8 + 400 x 12.8 + 600 x 4.8 + 400 x 21.6) / 2,400 m = 21,120 / 2,400 = 8.8 ha.
  assert.equal(r.before.exposureHa, 8.8);
  // LD4: the loop runs T1, the link, T2, down to the trunk, back along trunk-m. T1, T2 and
  // trunk-m stop being bridges; trunk-w and trunk-e remain: (1,600 + 8,640) / (2,400 + 400) m = 3.66 ha.
  assert.equal(r.after.bridges, 2);
  assert.equal(r.after.exposureHa, 3.7);
  // Named, largest exposure first: trunk-e carries 400 m x 21.6 ha, trunk-w 400 m x 4 ha.
  assert.deepEqual(r.stillBridges, ['trunk-e', 'trunk-w']);
});

test('LD5 the share is exact: landscapePlan with the links as connectors, in the same landscape, gives the same', () => {
  const r = loopDesign(two, {maxLinkM: 500});
  const check = landscapePlan({...two, connectors: r.links});
  assert.equal(check.status, 'ok', check.reasons.join(' '));
  assert.equal(r.after.share, check.summary.planShare);
  close(r.after.planHa, check.summary.planHa, 0.002, 'plan area with the link');
  // By hand, roughly: the link's corridor is 400 m x 80 m = 3.2 ha, of which the 40 m at each
  // end already lies in a tributary's corridor: about 2.6 ha is new (plus slivers at the round ends).
  close(r.after.planHa - r.before.planHa, 2.6, 0.25, 'corridor the link adds');
  assert.ok(r.after.share > r.before.share);
  // With no landscape given, the rectangle around the backbone is used, as landscapePlan uses it;
  // the links lie inside it, so the plan with them is measured in the same rectangle.
  const {landscape: _l, ...bare} = two;
  const open = loopDesign(bare, {maxLinkM: 500});
  assert.equal(open.status, 'ok');
  assert.equal(open.before.share, landscapePlan(bare).summary.planShare);
  assert.equal(open.after.share, landscapePlan({...bare, connectors: open.links}).summary.planShare);
  // Never above the band. In this smaller landscape the backbone alone is 27.1% and the link
  // would take it to 31.2%, so the link is left out and the result says so.
  const snug = rect(200, -100, 1000, 700);
  assert.equal(landscapePlan({...two, landscape: snug}).summary.planShare, 0.2706);
  assert.equal(landscapePlan({...two, landscape: snug, connectors: r.links}).summary.planShare, 0.3118);
  const small = loopDesign({...two, landscape: snug}, {maxLinkM: 500, targetShare: 0.3});
  assert.equal(small.status, 'ok', small.reasons.join(' '));
  assert.equal(small.links.length, 0);
  assert.equal(small.after.share, 0.2706);
  assert.equal(small.after.bridges, 5);
  assert.match(small.warnings.join(' '), /1 link was left out to keep the landscape's share at or below 30%/);
});

test('LD2 a link crosses no line of the backbone, and no link already chosen', () => {
  // A third tributary between the two, its tip 100 m farther north. The straight link from T1's
  // tip to T2's tip would cross it, so it is not a candidate. Each outer tip is linked to T3
  // instead: T2's tip to T3's tip (200 m east, 100 m north: 223.6 m), closing the loop through
  // T2, T3 and trunk-m2; then T1's tip straight across to T3's line (200 m), closing T1 and trunk-m1.
  const three = {...two, streams: [...two.streams.filter(s => s.properties.dfm_id !== 'trunk-m'), stream('trunk-m1', 3, [400, 0], [600, 0]), stream('trunk-m2', 3, [600, 0], [800, 0]), stream('T3', 1, [600, 700], [600, 0])]};
  const r = loopDesign(three, {maxLinkM: 500});
  assert.equal(r.status, 'ok', r.reasons.join(' '));
  assert.ok(!r.chosen.some(c => [c.from, c.to].sort().join() === 'T1,T2'));
  assert.deepEqual(r.chosen.map(c => [c.from, c.to, c.lands, c.bridgesClosed]), [['T2', 'T3', 'tip', 3], ['T1', 'T3', 'line', 2]]);
  close(r.chosen[0].lengthM, 223.6, 1, 'tip to tip'); close(r.chosen[1].lengthM, 200, 1, 'tip to line');
  assert.equal(r.before.bridges, 7);
  assert.equal(r.after.bridges, 2);
  // LD4b: the two other candidates run within a link width of a link already chosen, so they
  // are not added for cover even though the share is short of the target.
  assert.equal(r.counted.candidates, 4);
  assert.equal(r.counted.coverLinks, 0);
  // A link shorter than minLinkM or longer than maxLinkM is not a candidate.
  assert.equal(loopDesign(two, {maxLinkM: 399}).links.length, 0);
  assert.equal(loopDesign(two, {maxLinkM: 500, minLinkM: 401}).links.length, 0);
});

test('LD4b, LD6 cover links join separate networks, claim no exposure, and a target not reached is said', () => {
  // Two separate little networks side by side, each a single stream running south out of the landscape.
  const apart = {streams: [stream('west', 1, [0, 500], [0, 0]), stream('east', 1, [300, 500], [300, 0])], landscape: rect(-200, -100, 500, 700), params};
  const r = loopDesign(apart, {maxLinkM: 500});
  assert.equal(r.status, 'ok', r.reasons.join(' '));
  assert.equal(r.before.bridges, 2);
  assert.equal(r.chosen.length, 1);
  assert.deepEqual({purpose: r.chosen[0].purpose, joins: r.chosen[0].joinsNetworks, closed: r.chosen[0].bridgesClosed, removed: r.chosen[0].exposureRemovedHa, lengthM: r.chosen[0].lengthM}, {purpose: 'cover', joins: true, closed: 0, removed: 0, lengthM: 300});
  assert.equal(r.after.bridges, 2, 'a join between two outlets closes no loop');
  assert.match(r.warnings.join(' '), /drains to 2 separate outlets/);
  // LD6: the hand-drawn backbone cannot reach 25% with its one link, and the result says why.
  const short = loopDesign(two, {maxLinkM: 500});
  assert.ok(short.after.share < 0.25);
  assert.match(short.warnings.join(' '), /short of the 25% asked for: every usable link of 500 m or less from a branch tip is already in the design/);
  assert.match(short.warnings.join(' '), /below the 20 to 30 percent the method aims for/);
  const none = loopDesign(two, {maxLinkM: 300});
  assert.equal(none.links.length, 0);
  assert.match(none.warnings.join(' '), /no two branch tips lie between 80 m and 300 m of each other with nothing between them/);
  assert.deepEqual(none.after, {...none.before});
});

test('LD7, LD8 a proposal to walk, said plainly; the same input gives the same result; refusals', () => {
  const a = loopDesign(two, {maxLinkM: 500}), b = loopDesign(JSON.parse(JSON.stringify(two)), {maxLinkM: 500});
  assert.deepEqual(a, b);
  assert.match(a.inputChecksum, /^sha256:[0-9a-f]{64}$/);
  assert.notEqual(a.inputChecksum, loopDesign(two, {maxLinkM: 501}).inputChecksum);
  assert.match(a.limitations.join(' '), /straight line on the map/);
  assert.match(a.limitations.join(' '), /reads no elevation, roads, open water or ownership/);
  assert.match(a.limitations.join(' '), /proposal for a person to walk/);
  assert.match(a.limitations.join(' '), /nothing is claimed for species movement/);
  assert.deepEqual(a.band, LANDSCAPE_SHARE_BAND);
  assert.equal(a.target, 0.25);
  assert.match(loopDesign(two, {targetShare: 0.5}).reasons[0], /targetShare must be a share from 0\.2 to 0\.3/);
  assert.match(loopDesign(two, {maxLinkM: 5}).reasons[0], /maxLinkM must be a length from 50 to 10,000 m/);
  assert.match(loopDesign(two, {linkWidthM: 90}).reasons[0], /linkWidthSource must record where the link width comes from/);
  assert.match(loopDesign(two, {linkWidthM: 5, linkWidthSource: 'x'}).reasons[0], /linkWidthM must be a width from 10 to 2,000 m/);
  assert.equal(loopDesign({streams: [], params}).status, 'incomplete');
  // A stated link width is used and carried on the links.
  const wide = loopDesign(two, {maxLinkM: 500, linkWidthM: 120, linkWidthSource: 'County guidance'});
  assert.equal(wide.links[0].properties.width_m, 120);
  assert.equal(wide.links[0].properties.width_source, 'County guidance');
  assert.ok(wide.after.planHa > a.after.planHa);
});

test('LD5b candidates drafted in batches give the same design as one draft', () => {
  const whole = loopDesign(two);
  assert.equal(whole.status, 'ok');
  assert.ok(whole.counted.candidates > 1, 'more than one candidate, so batches of one differ from one draft');
  // the options are part of the input checksum, so that alone differs
  const but = r => ({...r, inputChecksum: null});
  assert.deepEqual(but(loopDesign(two, {_draftBatch: 1})), but(whole));
  assert.deepEqual(but(loopDesign(two, {_draftBatch: 2})), but(whole));
});

test('GU1 a union that fails in one pass is made by halves and covers the same ground', async () => {
  const {unionByHalves, union, areaM2} = await import('../src/geo.mjs');
  const turf = await import('../src/turf.mjs');
  const sq = (x0, x1) => rect(x0, 0, x1, 200);
  // three 200 m squares side by side, each overlapping the next by 100 m: together one 400 m by 200 m rectangle
  const three = [sq(0, 200), sq(100, 300), sq(200, 400)].map(f => turf.feature(f.geometry));
  const calls = [];
  const failsOverTwo = list => { calls.push(list.length); if (list.length > 2) throw new Error('Unable to complete output ring'); return turf.union(turf.featureCollection(list)); };
  const made = unionByHalves(three, failsOverTwo);
  assert.deepEqual(calls, [3, 2, 2], 'one failed pass, then the first two, then that result with the third');
  close(areaM2(made), areaM2(rect(0, 0, 400, 200)), 1, 'the 400 m by 200 m rectangle');
  close(areaM2(made), areaM2(union(three)), 1, 'the same as the union in one pass');
  assert.deepEqual(turf.bbox(made).map(v => Math.round(v / M)), [0, 0, 400, 200]);
  // a pair that fails still fails: nothing is guessed
  assert.throws(() => unionByHalves(three.slice(0, 2), () => { throw new Error('no'); }), /no/);
  assert.equal(unionByHalves([three[0]], failsOverTwo), three[0]);
});
