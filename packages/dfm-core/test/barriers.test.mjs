// Barriers: roads a link does not simply cross (BR1 to BR5).
import test from 'node:test';
import assert from 'node:assert/strict';
import {loopDesign, nodeTieIn, barrierCrossings, BARRIERS_VERSION} from '../src/index.mjs';

const M = 1 / 111320;
const at = (x, y) => [Math.round(x * M * 1e7) / 1e7, Math.round(y * M * 1e7) / 1e7];
const stream = (id, order, ...pts) => ({type: 'Feature', properties: {dfm_id: id, stream_order: order}, geometry: {type: 'LineString', coordinates: pts.map(p => at(...p))}});
const road = (id, kind, ...pts) => ({type: 'Feature', properties: {dfm_id: id, ...(kind ? {barrier: kind} : {})}, geometry: {type: 'LineString', coordinates: pts.map(p => at(...p))}});
const square = (id, x0, y0, x1, y1) => ({type: 'Feature', properties: {dfm_id: id}, geometry: {type: 'Polygon', coordinates: [[at(x0, y0), at(x1, y0), at(x1, y1), at(x0, y1), at(x0, y0)]]}});
const params = {minWidthM: 60, minWidthSource: 'fixture', spineWidthByOrderM: {1: 80, 3: 100}, spineWidthSource: 'fixture', connectorWidthM: 80, connectorWidthSource: 'fixture link width'};

// The trunk runs east along y = 0; tributaries T1 (x = 400) and T2 (x = 800) come down from y = 600.
const two = {
  streams: [
    stream('trunk-w', 3, [0, 0], [400, 0]), stream('trunk-m', 3, [400, 0], [800, 0]), stream('trunk-e', 3, [800, 0], [1200, 0]),
    stream('T1', 1, [400, 600], [400, 0]), stream('T2', 1, [800, 600], [800, 0]),
  ],
  landscape: square('landscape', -100, -200, 1300, 800),
  params,
};
// With a third tributary T3 (x = 600, tip at y = 700) between them.
const three = {...two, streams: [...two.streams.filter(s => s.properties.dfm_id !== 'trunk-m'), stream('trunk-m1', 3, [400, 0], [600, 0]), stream('trunk-m2', 3, [600, 0], [800, 0]), stream('T3', 1, [600, 700], [600, 0])]};

test('BR2, BR3 the loop design: a crossing is named, a barrier that blocks is never crossed', () => {
  // The one link runs tip to tip along y = 600 from x = 400 to x = 800. A road runs north along x = 600.
  const lane = road('lane', null, [600, 300], [600, 900]);
  const plain = loopDesign(two, {maxLinkM: 500});
  const r = loopDesign({...two, barriers: [lane]}, {maxLinkM: 500});
  assert.equal(r.status, 'ok', r.reasons.join(' '));
  assert.deepEqual(r.chosen[0].crossings, ['lane']);
  assert.deepEqual(r.barriers, {given: 1, linksBlocked: 0, linksCrossing: 1, crossings: 1});
  // Nothing else changes, and with no barriers the result carries no trace of them (BR3).
  const {crossings: _c, ...row} = r.chosen[0];
  assert.deepEqual(row, plain.chosen[0]);
  assert.deepEqual(r.after, plain.after);
  assert.equal('barriers' in plain, false);
  assert.equal('crossings' in plain.chosen[0], false);
  assert.notEqual(r.inputChecksum, plain.inputChecksum);
  // The same road as a barrier that blocks: the link is not proposed.
  const shut = loopDesign({...two, barriers: [road('highway', 'blocks', [600, 300], [600, 900])]}, {maxLinkM: 500});
  assert.equal(shut.status, 'ok');
  assert.equal(shut.links.length, 0);
  assert.deepEqual(shut.barriers, {given: 1, linksBlocked: 1, linksCrossing: 0, crossings: 0});
  assert.deepEqual(shut.after, shut.before);
});

test('BR2 a link that crosses no barrier is chosen before one that crosses, whatever else is true', () => {
  // Without barriers the first link chosen is T2's tip to T3's tip (800,600 to 600,700), which
  // closes three lines. A short road from (700,630) to (700,720) crosses that link at
  // (700,650) and no other candidate: the links along y = 600 pass 30 m south of its end.
  const plain = loopDesign(three, {maxLinkM: 500});
  assert.deepEqual([plain.chosen[0].from, plain.chosen[0].to, plain.chosen[0].lands], ['T2', 'T3', 'tip']);
  const r = loopDesign({...three, barriers: [road('lane', null, [700, 630], [700, 720])]}, {maxLinkM: 500});
  assert.equal(r.status, 'ok', r.reasons.join(' '));
  assert.ok(r.chosen.length >= 2);
  assert.ok(r.chosen.every(c => c.crossings.length === 0), JSON.stringify(r.chosen));
  assert.ok(r.chosen.some(c => c.from === 'T2' && c.to === 'T3' && c.lands === 'line'));
  assert.equal(r.barriers.linksCrossing, 0);
  // The loops are still closed, by the links that cross nothing.
  assert.equal(r.after.bridges, plain.after.bridges);
});

test('BR2 the tie-in: the tie goes the way that crosses nothing, even when it is longer', () => {
  // A 1 ha node 120 m east of T1 and 180 m west of T2. A road runs north along x = 460,
  // between the node and T1.
  const A = square('A', 520, 300, 620, 400);
  const plain = nodeTieIn({...two, nodes: [A]}, {maxLinkM: 500});
  assert.equal(plain.nodes[0].tie.to, 'T1');
  assert.equal('crossings' in plain.nodes[0].tie, false);
  const r = nodeTieIn({...two, nodes: [A], barriers: [road('lane', null, [460, 200], [460, 500])]}, {maxLinkM: 500});
  assert.equal(r.status, 'ok', r.reasons.join(' '));
  assert.deepEqual(r.nodes[0].tie, {id: 'node-tie-1', to: 'T2', toKind: 'line', lengthM: 180, widthM: 80, crossings: []});
  // The second way also goes where nothing is crossed: south to the trunk (y = 300 down to
  // y = 0, 298 m on this map's north-south scale), not the 120 m link across the road.
  assert.deepEqual(r.nodes[0].secondWay, {id: 'node-tie-2', to: 'trunk-m', toKind: 'line', lengthM: 298, widthM: 80, bridgesClosed: 0, crossings: []});
  assert.deepEqual({barriers: r.summary.barriers, linksCrossing: r.summary.linksCrossing, crossings: r.summary.crossings}, {barriers: 1, linksCrossing: 0, crossings: 0});
  // With links of at most 200 m the trunk is out of reach: the second way is the link across
  // the road, and it says so.
  const short = nodeTieIn({...two, nodes: [A], barriers: [road('lane', null, [460, 200], [460, 500])]}, {maxLinkM: 200});
  assert.equal(short.nodes[0].tie.to, 'T2');
  assert.deepEqual(short.nodes[0].secondWay, {id: 'node-tie-2', to: 'T1', toKind: 'line', lengthM: 120, widthM: 80, bridgesClosed: 1, crossings: ['lane']});
  assert.deepEqual({linksCrossing: short.summary.linksCrossing, crossings: short.summary.crossings}, {linksCrossing: 1, crossings: 1});
  // A road that blocks is never crossed: at 200 m there is then no second way at all.
  const shut = nodeTieIn({...two, nodes: [A], barriers: [road('highway', 'blocks', [460, 200], [460, 500])]}, {maxLinkM: 200});
  assert.equal(shut.nodes[0].tie.to, 'T2');
  assert.equal(shut.nodes[0].secondWay, null);
  // Walled in on every side by roads that block: out of reach, and the result says why it may be.
  const wall = [road('n', 'blocks', [500, 420], [640, 420]), road('s', 'blocks', [500, 280], [640, 280]), road('w', 'blocks', [500, 280], [500, 420]), road('e', 'blocks', [640, 280], [640, 420])];
  const boxed = nodeTieIn({...two, nodes: [A], barriers: wall}, {maxLinkM: 500});
  assert.equal(boxed.nodes[0].state, 'out of reach');
  assert.equal(boxed.links.length, 0);
  assert.match(boxed.warnings.join(' '), /1 node is cut off by a barrier that blocks, or farther than 500 m/);
});

test('BR4, BR5 where the backbone itself is crossed; refusals', () => {
  // A road along y = 300 from x = 300 to x = 900 crosses T1 and T2 once each. A second road
  // along y = -100 crosses nothing.
  const r = barrierCrossings({...two, barriers: [road('valley road', null, [300, 300], [900, 300]), road('back road', null, [0, -100], [1200, -100])]});
  assert.equal(r.status, 'ok', r.reasons.join(' '));
  assert.equal(r.engine, BARRIERS_VERSION);
  assert.deepEqual(r.lines, [{id: 'T1', crossings: 1, barriers: ['valley road']}, {id: 'T2', crossings: 1, barriers: ['valley road']}]);
  assert.deepEqual(r.summary, {lines: 5, linesCrossed: 2, crossings: 2, barriersCrossed: 1});
  assert.match(r.limitations.join(' '), /Whether an animal, a seed or the stream itself can pass under or over a given road is not known here/);
  assert.match(barrierCrossings({...two, barriers: []}).reasons[0], /Give at least one barrier/);
  assert.match(barrierCrossings({barriers: [road('r', null, [0, 0], [1, 1])]}).reasons[0], /Give the lines of the backbone/);
  const bad = [road('r', 'wall', [0, 0], [1, 1])];
  assert.match(loopDesign({...two, barriers: bad}).reasons[0], /barrier must be 'crossing' or 'blocks'/);
  assert.match(nodeTieIn({...two, nodes: [square('A', 520, 300, 620, 400)], barriers: bad}).reasons[0], /barrier must be 'crossing' or 'blocks'/);
  assert.match(barrierCrossings({...two, barriers: [road('r', null, [0, 0], [1, 1]), road('r', null, [0, 0], [1, 1])]}).reasons[0], /Two barriers share the id r/);
  assert.match(barrierCrossings({...two, barriers: [square('p', 0, 0, 1, 1)]}).reasons[0], /Barrier p must be a line/);
});
