// The landscape plan (src/landscape.mjs, LS1 to LS11), on a fixture small enough to check by hand.
//
// Meters east (x) and north (y) of an origin on the equator; the outlet is at the east end.
//
//        U (order 1, 80 m)          y = 500   U runs west to east along y = 500, x = 100..500
//        ----------+
//                  | T (order 2, 80 m)        T runs south from (500, 500) to the trunk at (500, 0)
//          [parcel A: x 400..600, y 150..350]
//   V |            |
//     | (order 1)  |                          V runs south from (250, 300) to the trunk at (250, 0)
//  ---+------------+------------- trunk (order 3, 100 m), y = 0, x = 0..1000, drawn west to east
//
// Landscape: x -200..1200, y -200..700 (1,400 m by 900 m = 126 ha).
import test from 'node:test';
import assert from 'node:assert/strict';
import {landscapePlan, deriveSpine, LANDSCAPE_VERSION, LANDSCAPE_SHARE_BAND} from '../src/index.mjs';
import {union, areaM2, difference, intersect} from '../src/geo.mjs';

const M = 6371008.8 * Math.PI / 180; // meters per degree on the engine's sphere
const at = (x, y) => [x / M, y / M];
const line = (dfm_id, stream_order, ...pts) => ({type: 'Feature', properties: {dfm_id, stream_order}, geometry: {type: 'LineString', coordinates: pts.map(p => at(...p))}});
const box = (dfm_id, x0, y0, x1, y1, extra = {}) => ({type: 'Feature', properties: {dfm_id, ...extra}, geometry: {type: 'Polygon', coordinates: [[at(x0, y0), at(x1, y0), at(x1, y1), at(x0, y1), at(x0, y0)]]}});
const params = {minWidthM: 80, minWidthSource: 'Fixture', spineWidthByOrderM: {1: 80, 2: 80, 3: 100}, spineWidthSource: 'Fixture widths'};
const streams = [
  line('trunk-w', 3, [0, 0], [250, 0]), line('trunk-m', 3, [250, 0], [500, 0]), line('trunk-e', 3, [500, 0], [1000, 0]),
  line('T', 2, [500, 500], [500, 0]), line('U', 1, [100, 500], [500, 500]), line('V', 1, [250, 300], [250, 0]),
];
const landscape = box('landscape', -200, -200, 1200, 700);
const parcels = [box('A', 400, 150, 600, 350, {owner: 'Someone Private', note: 'never echoed'}), box('B', 150, 100, 350, 400), box('far', 900, 400, 1100, 600)];
const input = {streams, params, landscape, parcels};
const close = (actual, expected, tolerance, label) => assert.ok(Math.abs(actual - expected) <= tolerance, `${label}: ${actual} against ${expected}`);

test('LS1 + LS2 the plan is deriveSpine\'s corridors, and its share is of the landscape', () => {
  const plan = landscapePlan(input);
  assert.equal(plan.status, 'ok', plan.reasons.join(' '));
  assert.equal(plan.engine, LANDSCAPE_VERSION);
  const drafted = deriveSpine({streams, params});
  assert.equal(plan.features.length, drafted.features.length);
  for (const f of plan.features) {
    const d = drafted.features.find(x => x.properties.dfm_id === f.properties.dfm_id);
    assert.deepEqual(f.geometry, d.geometry);
    assert.equal(f.properties.state, 'joined');
  }
  assert.equal(plan.summary.landscapeHa, Math.round(areaM2(landscape) / 10) / 1000);
  close(plan.summary.landscapeHa, 126, 0.05, 'landscape');
  // By hand, overlaps counted once. Trunk: 1,000 m by 100 m and a half disc of radius 50 at each end.
  // T: from the trunk's edge (y = 50) to y = 500 at 80 m wide, and a half disc of radius 40 at the top.
  // U: from T's edge (x = 460) west to x = 100, 80 m wide, and a half disc at its west end.
  // V: from y = 50 to y = 300, 80 m wide, and a half disc on top.
  const trunk = 1000 * 100 + Math.PI * 50 ** 2, T = 450 * 80 + (Math.PI * 40 ** 2) / 2, U = 360 * 80 + (Math.PI * 40 ** 2) / 2, V = 250 * 80 + (Math.PI * 40 ** 2) / 2;
  close(plan.summary.planHa, (trunk + T + U + V) / 1e4, 0.15, 'plan area'); // within 0.15 ha: arcs are drawn as chords, corners differ slightly
  assert.equal(plan.summary.planShare, Math.round((plan.summary.planHa / plan.summary.landscapeHa) * 1e4) / 1e4);
  assert.deepEqual(plan.summary.band, [...LANDSCAPE_SHARE_BAND]);
  assert.equal(plan.summary.inBand, 'below'); // about 16%
  assert.equal(plan.summary.joinedHa, plan.summary.planHa);
  assert.equal(plan.summary.cutOffHa, 0);
  assert.equal(plan.summary.removedHa, 0);
  // With no landscape given the rectangle around the lines is used, and that is said.
  const bare = landscapePlan({streams, params});
  assert.equal(bare.status, 'ok');
  assert.match(bare.warnings.join(' '), /measured inside the rectangle around the lines/);
  close(bare.summary.landscapeHa, 50, 0.05, 'rectangle 1,000 m by 500 m');
});

test('LS3 branches form a tree from the outlet, read from how the lines are drawn', () => {
  const plan = landscapePlan(input), by = Object.fromEntries(plan.branches.map(b => [b.id, b]));
  assert.deepEqual(plan.summary.outlets, [{line: 'trunk-e', why: 'highest stream order, and its last point meets no other line'}]);
  assert.deepEqual(Object.fromEntries(plan.branches.map(b => [b.id, b.parent])), {'T': 'trunk-e', 'U': 'T', 'V': 'trunk-m', 'trunk-e': null, 'trunk-m': 'trunk-e', 'trunk-w': 'trunk-m'});
  assert.deepEqual(by['trunk-e'].children, ['T', 'trunk-m']);
  assert.equal(by.T.lengthM, 500);
  assert.equal(by.T.widthM, 80);
  assert.equal(by['trunk-e'].order, 3);
  // A named outlet overrides the reading.
  const named = landscapePlan(input, {outlet: 'trunk-w'});
  assert.equal(named.summary.outlets[0].why, 'named as the outlet');
  assert.equal(named.branches.find(b => b.id === 'trunk-e').parent, 'trunk-m');
  assert.equal(landscapePlan(input, {outlet: 'nope'}).status, 'incomplete');
  // A tributary that ends on the trunk between its vertices still joins it.
  const mid = landscapePlan({...input, streams: [line('trunk', 3, [0, 0], [1000, 0]), line('side', 1, [600, 300], [600, 0])]});
  assert.equal(mid.branches.find(b => b.id === 'side').parent, 'trunk');
  assert.equal(mid.summary.outlets.length, 1);
  // Lines that never meet are separate groups, and that is said.
  const apart = landscapePlan({...input, streams: [...streams, line('lost', 1, [900, 600], [1100, 600])]});
  assert.equal(apart.summary.outlets.length, 2);
  assert.match(apart.warnings.join(' '), /2 separate groups/);
});

test('LS4 an owner changes only their own node', () => {
  const refused = (options, pattern) => { const r = landscapePlan(input, options); assert.equal(r.status, 'incomplete'); assert.match(r.reasons.join(' '), pattern); };
  refused({changes: [{parcel: 'A', branch: 'V'}]}, /does not cross parcel "A": an owner can change only what is on their own land/);
  refused({changes: [{parcel: 'far', branch: 'T'}]}, /does not cross parcel "far"/);
  refused({changes: [{parcel: 'nobody', branch: 'T'}]}, /not among the parcels/);
  refused({changes: [{parcel: 'A', branch: 'nothing'}]}, /not a line of this landscape/);
  refused({changes: [{parcel: 'A', branch: 'T'}, {parcel: 'A', branch: 'T'}]}, /listed twice/);
  refused({changes: [{parcel: 'A'}]}, /names a parcel and a branch/);
  assert.equal(landscapePlan({...input, parcels: [parcels[0], parcels[0]]}).status, 'incomplete');
  // Touching is not crossing: a parcel whose edge runs along a corridor's edge carries none of it.
  const beside = landscapePlan({...input, parcels: [box('beside', 540, 150, 700, 350)]});
  assert.deepEqual(beside.parcels[0].branches, []);
  assert.equal(landscapePlan({...input, parcels: [box('beside', 540, 150, 700, 350)]}, {changes: [{parcel: 'beside', branch: 'T'}]}).status, 'incomplete');
});

test('LS5 + LS6 + LS7 a branch switched off on one parcel: removed there, cut off upstream, joined below', () => {
  const before = landscapePlan(input), after = landscapePlan(input, {changes: [{parcel: 'A', branch: 'T'}]});
  assert.equal(after.status, 'ok', after.reasons.join(' '));
  const s = after.summary, by = Object.fromEntries(after.branches.map(b => [b.id, b]));
  // LS5 by hand: T is an 80 m band through parcel A's 200 m of height: 80 x 200 = 1.6 ha removed.
  close(s.removedHa, 1.6, 0.01, 'removed');
  // LS6 by hand: cut off is T north of the parcel (y 350..500, less the 40 m U covers twice:
  // counted once) and U with its cap. T: 150 x 80 and a half disc of 40; U: 360 x 80 and a half disc.
  close(s.cutOffHa, (150 * 80 + (Math.PI * 40 ** 2) / 2 + 360 * 80 + (Math.PI * 40 ** 2) / 2) / 1e4, 0.08, 'cut off');
  // LS7
  close(s.joinedHa + s.cutOffHa + s.removedHa, s.planHa, 0.002, 'the three parts make the plan');
  assert.equal(s.planHa, before.summary.planHa);
  assert.equal(by.T.state, 'part');           // joined below the parcel, cut off above it
  assert.deepEqual(by.T.changedOn, ['A']);
  assert.equal(by.U.state, 'cut-off');        // reached the spine only through T
  assert.equal(by.V.state, 'joined');         // a different branch: untouched
  for (const id of ['trunk-w', 'trunk-m', 'trunk-e']) assert.equal(by[id].state, 'joined');
  // The pieces: T's joined piece runs from the trunk to the parcel's south edge; nothing is left inside A.
  const pieces = after.features.filter(f => f.properties.source_id === 'T');
  assert.deepEqual(pieces.map(f => f.properties.state).sort(), ['cut-off', 'joined']);
  const A = parcels[0];
  close(areaM2(intersect(union(after.features), A)), 0, 1, 'no corridor left on the parcel'); // m2
  // LS5: outside the parcel nothing changed.
  const outsideBefore = areaM2(difference(union(before.features), A)), outsideAfter = areaM2(difference(union(after.features), A));
  close(outsideAfter, outsideBefore, 1, 'corridor off the parcel is as it was');
  // The parcel's own account.
  const rowBefore = before.parcels.find(p => p.id === 'A'), row = after.parcels.find(p => p.id === 'A');
  close(rowBefore.areaHa, 4, 0.01, 'parcel A is 200 m by 200 m');
  close(rowBefore.planHa, 1.6, 0.01, 'the plan asks 1.6 ha of A');
  assert.equal(rowBefore.shareOfParcel, 0.4);
  assert.deepEqual(rowBefore.branches, ['T']);
  assert.equal(row.corridorHa, 0);
  assert.equal(row.shareOfParcel, 0);
  assert.deepEqual(row.changes, ['T']);
  assert.equal(row.cuts.branches, 2);          // T's upper part and U
  assert.equal(row.cuts.ha, s.cutOffHa);
  // Parcel B carries V and part of the trunk, and none of this touched it.
  assert.deepEqual(after.parcels.find(p => p.id === 'B'), before.parcels.find(p => p.id === 'B'));
  assert.deepEqual(before.parcels.find(p => p.id === 'far').branches, []);
  // A change on the branch at the junction itself cuts everything above, and leaves no joined piece.
  const atJunction = landscapePlan({...input, parcels: [box('J', 440, -60, 560, 100)]}, {changes: [{parcel: 'J', branch: 'T'}]});
  assert.equal(atJunction.branches.find(b => b.id === 'T').state, 'cut-off');
  assert.equal(atJunction.branches.find(b => b.id === 'U').state, 'cut-off');
  assert.equal(atJunction.branches.find(b => b.id === 'trunk-e').state, 'joined'); // only T was switched off there
});

test('LS8 + LS9 parcels are context and the answer is repeatable', () => {
  const a = landscapePlan(input, {changes: [{parcel: 'A', branch: 'T'}]});
  const text = JSON.stringify(a);
  assert.ok(!text.includes('Someone Private') && !text.includes('never echoed'), 'nothing about an owner comes back');
  assert.deepEqual(Object.keys(a.parcels[0]).sort(), ['areaHa', 'branches', 'changes', 'corridorHa', 'cuts', 'id', 'planHa', 'shareOfParcel', 'shareOfPlan']);
  const b = landscapePlan(structuredClone(input), {changes: [{parcel: 'A', branch: 'T'}]});
  assert.deepEqual(b, a);
  // The order lines and parcels arrive in does not change any number.
  const shuffled = landscapePlan({...input, streams: streams.slice().reverse(), parcels: parcels.slice().reverse()}, {changes: [{parcel: 'A', branch: 'T'}]});
  assert.deepEqual(shuffled.summary, a.summary);
  assert.deepEqual(shuffled.parcels, a.parcels);
  assert.deepEqual(shuffled.branches, a.branches);
  // Only the parcels asked for are reported.
  assert.deepEqual(landscapePlan(input, {parcelIds: ['B']}).parcels.map(p => p.id), ['B']);
  assert.equal(landscapePlan(input, {parcelIds: ['zzz']}).status, 'incomplete');
  // Bad input is refused, not guessed at.
  assert.equal(landscapePlan(null).status, 'incomplete');
  assert.equal(landscapePlan({streams, params: {}}).status, 'incomplete');
  assert.equal(landscapePlan({...input, landscape: streams[0]}).status, 'incomplete');
});

test('LS10 speed changes no answer: a rectangular landscape, a shape inside it, a tile of the plan, a plain part', () => {
  // The same rectangle given with one extra corner on its south side is no longer a plain
  // rectangle, so it is cut by the general clipper; the answers must agree.
  const [sw, se, ne, nw] = landscape.geometry.coordinates[0];
  const general = {type: 'Feature', properties: {dfm_id: 'landscape'}, geometry: {type: 'Polygon', coordinates: [[sw, at(500, -200), se, ne, nw, sw]]}};
  // Parcels that try each path: wholly inside a corridor (the trunk is 100 m wide: y -50..50),
  // clear of every corridor, crossed by two branches, and cut by the landscape's edge.
  const more = [...parcels, box('inside-trunk', 700, -20, 760, 20), box('clear', 700, 300, 800, 400), box('two', 420, 430, 560, 560), box('edge', 1100, -100, 1300, 100)];
  const fast = landscapePlan({...input, parcels: more});
  const slow = landscapePlan({...input, landscape: general, parcels: more});
  assert.equal(fast.status, 'ok', fast.reasons.join(' '));
  assert.equal(slow.status, 'ok', slow.reasons.join(' '));
  assert.deepEqual(fast.summary, slow.summary);
  assert.deepEqual(fast.parcels, slow.parcels);
  const row = id => fast.parcels.find(p => p.id === id);
  // By hand: a 60 m by 40 m parcel wholly inside the trunk's corridor is all corridor.
  close(row('inside-trunk').planHa, 0.24, 0.001, 'parcel inside the trunk');
  assert.equal(row('inside-trunk').planHa, row('inside-trunk').areaHa);
  assert.deepEqual(row('inside-trunk').branches, ['trunk-e']);
  assert.equal(row('clear').planHa, 0);
  assert.deepEqual(row('clear').branches, []);
  assert.deepEqual(row('two').branches, ['T', 'U']);
  // The parcel the edge cuts: only its half inside the landscape counts (x 1100..1200, 2 ha),
  // and of that the trunk's corridor reaches x = 1050, so none of it is corridor.
  close(row('edge').areaHa, 2, 0.001, 'parcel cut by the landscape edge');
  assert.equal(row('edge').planHa, 0);
  // With a change, the fast and the general paths still agree.
  const options = {changes: [{parcel: 'A', branch: 'T'}]};
  const a = landscapePlan({...input, parcels: more}, options), b = landscapePlan({...input, landscape: general, parcels: more}, options);
  assert.deepEqual(a.summary, b.summary);
  assert.deepEqual(a.parcels, b.parcels);
});

test('LS11 areaOnly: the same areas as a full row, no branches worked out, and no change may name it', () => {
  const more = [...parcels, box('inside-trunk', 700, -20, 760, 20), box('clear', 700, 300, 800, 400), box('two', 420, 430, 560, 560), box('edge', 1100, -100, 1300, 100)];
  const full = landscapePlan({...input, parcels: more});
  const ids = ['B', 'far', 'inside-trunk', 'clear', 'two', 'edge'];
  const light = landscapePlan({...input, parcels: more}, {areaOnly: ids});
  assert.equal(light.status, 'ok', light.reasons.join(' '));
  assert.deepEqual(light.summary, full.summary);
  for (const p of light.parcels) {
    const f = full.parcels.find(x => x.id === p.id);
    if (!ids.includes(p.id)) { assert.deepEqual(p, f); continue; }
    for (const k of ['areaHa', 'planHa', 'corridorHa', 'shareOfParcel', 'shareOfPlan']) assert.equal(p[k], f[k], `${p.id} ${k}`);
    assert.equal(p.branches, null);
    assert.deepEqual(p.changes, []);
    assert.deepEqual(p.cuts, {branches: 0, ha: 0});
  }
  // With another parcel's change, an areaOnly row still reports what is kept on it.
  const options = {changes: [{parcel: 'A', branch: 'T'}]};
  const changedFull = landscapePlan({...input, parcels: more}, options), changedLight = landscapePlan({...input, parcels: more}, {...options, areaOnly: ids});
  assert.deepEqual(changedLight.summary, changedFull.summary);
  for (const id of ids) for (const k of ['areaHa', 'planHa', 'corridorHa', 'shareOfParcel', 'shareOfPlan']) assert.equal(changedLight.parcels.find(p => p.id === id)[k], changedFull.parcels.find(p => p.id === id)[k], `${id} ${k}`);
  // Refusals.
  assert.match(landscapePlan({...input, parcels: more}, {areaOnly: ['A'], changes: [{parcel: 'A', branch: 'T'}]}).reasons[0], /asked for areas only, so no change may name it/);
  assert.match(landscapePlan(input, {areaOnly: ['nowhere']}).reasons[0], /areaOnly must name parcels of this input/);
  assert.match(landscapePlan(input, {areaOnly: 'A'}).reasons[0], /areaOnly must name parcels of this input/);
});

test('LS5, LS7 a change that cuts nothing off: a headwater branch switched off on the one parcel it crosses', () => {
  // V is a headwater: nothing hangs upstream of it. Parcel B (x 150..350, y 100..400) holds
  // V's corridor from y = 100 up to its round end. Switching V off there removes that corridor
  // and cuts off nothing; V's lowest 100 m stays joined to the trunk.
  const before = landscapePlan(input), after = landscapePlan(input, {changes: [{parcel: 'B', branch: 'V'}]});
  assert.equal(after.status, 'ok', after.reasons.join(' '));
  assert.equal(after.summary.cutOffHa, 0);
  // By hand: V's corridor is 80 m wide from y = 100 to y = 300 (1.6 ha) plus its round end, a
  // half disc of radius 40 m (0.25 ha): about 1.85 ha removed.
  close(after.summary.removedHa, 1.85, 0.03, 'removed on B');
  close(after.summary.joinedHa, before.summary.planHa - after.summary.removedHa, 0.002, 'joined = plan - removed');
  assert.equal(after.branches.find(b => b.id === 'V').state, 'part');
  assert.ok(after.branches.filter(b => b.id !== 'V').every(b => b.state === 'joined'));
  const row = after.parcels.find(p => p.id === 'B');
  close(row.planHa, 1.85, 0.03, 'the plan asks 1.85 ha of B');
  assert.equal(row.corridorHa, 0, 'nothing of the plan is kept on B');
  assert.deepEqual(row.cuts, {branches: 0, ha: 0});
});
