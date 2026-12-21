// The tie-in: a node of kept ground off the backbone, and the links that join it (NT1 to NT7).
import test from 'node:test';
import assert from 'node:assert/strict';
import {nodeTieIn, landscapePlan, TIEIN_VERSION} from '../src/index.mjs';

// A flat map in metres at the equator.
const M = 1 / 111320;
const at = (x, y) => [Math.round(x * M * 1e7) / 1e7, Math.round(y * M * 1e7) / 1e7];
const stream = (id, order, ...pts) => ({type: 'Feature', properties: {dfm_id: id, stream_order: order}, geometry: {type: 'LineString', coordinates: pts.map(p => at(...p))}});
const square = (id, x0, y0, x1, y1) => ({type: 'Feature', properties: {dfm_id: id}, geometry: {type: 'Polygon', coordinates: [[at(x0, y0), at(x1, y0), at(x1, y1), at(x0, y1), at(x0, y0)]]}});
const params = {minWidthM: 60, minWidthSource: 'fixture', spineWidthByOrderM: {1: 80, 3: 100}, spineWidthSource: 'fixture', connectorWidthM: 80, connectorWidthSource: 'fixture link width'};
const metres = f => f.geometry.coordinates.map(([lon, lat]) => [Math.round(lon / M), Math.round(lat / M)]);

// The trunk runs east along y = 0 to its outlet at (1200, 0); two tributaries come down from the
// north at x = 400 and x = 800. Corridors: trunk 100 m wide, tributaries 80 m.
//
//        T1 (400,600)          T2 (800,600)
//            |      [A]            |                                      [B]
//            |                     |                         [C]
//   (0,0)----+---------------------+------(1200,0)
const backbone = {
  streams: [
    stream('trunk-w', 3, [0, 0], [400, 0]), stream('trunk-m', 3, [400, 0], [800, 0]), stream('trunk-e', 3, [800, 0], [1200, 0]),
    stream('T1', 1, [400, 600], [400, 0]), stream('T2', 1, [800, 600], [800, 0]),
  ],
  landscape: square('landscape', -200, -300, 2300, 800),
  params,
};
const A = square('A', 520, 300, 620, 400);   // 120 m east of T1, 180 m west of T2
const B = square('B', 2000, 300, 2100, 400); // 854 m from the outlet; 412 m from C
const C = square('C', 1500, 100, 1600, 200); // 316 m from the outlet
const D = square('D', 380, 200, 480, 300);   // T1 runs through it

test('NT3, NT4 by hand: a node between two tributaries is tied to the nearer and given a second way to the other', () => {
  const r = nodeTieIn({...backbone, nodes: [A]}, {maxLinkM: 500});
  assert.equal(r.status, 'ok', r.reasons.join(' '));
  assert.equal(r.engine, TIEIN_VERSION);
  // The tie: from A's west side (x = 520) straight to T1 (x = 400): 120 m.
  // The second way: from A's east side (x = 620) to T2 (x = 800): 180 m, the opposite direction.
  assert.deepEqual(r.nodes, [{id: 'A', areaHa: 0.998, state: 'tied', nearestM: 120,
    tie: {id: 'node-tie-1', to: 'T1', toKind: 'line', lengthM: 120, widthM: 80},
    secondWay: {id: 'node-tie-2', to: 'T2', toKind: 'line', lengthM: 180, widthM: 80, bridgesClosed: 1}}]);
  const [tie, second] = r.links.map(metres);
  assert.deepEqual([tie[0][0], tie[1][0]], [520, 400]); assert.equal(tie[0][1], tie[1][1]);
  assert.deepEqual([second[0][0], second[1][0]], [620, 800]); assert.equal(second[0][1], second[1][1]);
  assert.deepEqual(r.links[0].properties, {dfm_id: 'node-tie-1', kind: 'ridge', width_m: 80, width_source: 'fixture link width', proposed_by: TIEIN_VERSION, node: 'A', to: 'T1', purpose: 'tie'});
  // The loop runs T1, the tie, A, the second way, T2, and back along trunk-m. Only trunk-m is
  // counted: the two tributaries are landed on part-way along, so they are left out.
  assert.equal(r.summary.bridgesClosed, 1);
  assert.equal(r.summary.withSecondWay, 1);
  assert.equal(r.summary.linkKm, 0.3);
  // NT5: the share with the links is landscapePlan's for them.
  const {nodes: _n, ...plain} = {...backbone, nodes: [A]};
  assert.equal(r.summary.planShareBefore, landscapePlan(plain).summary.planShare);
  assert.equal(r.summary.planShareWithLinks, landscapePlan({...plain, connectors: r.links}).summary.planShare);
  assert.ok(r.summary.planHaWithLinks > r.summary.planHaBefore);
  // Without second ways.
  const one = nodeTieIn({...backbone, nodes: [A]}, {maxLinkM: 500, secondWay: false});
  assert.equal(one.links.length, 1);
  assert.equal(one.nodes[0].secondWay, null);
});

test('NT3 stepping stones: a node out of reach of the backbone is tied through a nearer node, whatever the order given', () => {
  // Alone, B is 854 m from the outlet (800 east, 300 north): out of reach at 500 m, and said so.
  const alone = nodeTieIn({...backbone, nodes: [B]}, {maxLinkM: 500});
  assert.equal(alone.status, 'ok');
  assert.deepEqual(alone.nodes, [{id: 'B', areaHa: 0.998, state: 'out of reach', nearestM: 854, tie: null, secondWay: null}]);
  assert.equal(alone.links.length, 0);
  assert.equal(alone.summary.planShareWithLinks, alone.summary.planShareBefore);
  assert.match(alone.warnings.join(' '), /1 node is farther than 500 m from the backbone and from every node that is tied \(B: 854 m\)\. A node kept between would be the stepping stone\./);
  // With C kept between: C is tied to the outlet (300 east, 100 north of it: 316 m), then B to C
  // corner to corner (400 east, 100 north: 412 m).
  const r = nodeTieIn({...backbone, nodes: [B, C]}, {maxLinkM: 500});
  assert.deepEqual(r.nodes.map(n => [n.id, n.state, n.tie.to, n.tie.toKind, n.tie.lengthM]), [['B', 'tied', 'C', 'node', 412], ['C', 'tied', 'trunk-e', 'line', 316]]);
  assert.deepEqual(r.links.map(metres), [[[1500, 100], [1200, 0]], [[2000, 300], [1600, 200]]]);
  // Neither has a second way within 500 m in another direction, and the result says so.
  assert.match(r.warnings.join(' '), /2 tied nodes hang on a single link: no second way out within 500 m in another direction \(B, C\)\./);
  // NT7: the order of the nodes changes nothing but the checksum's input.
  const {inputChecksum: _a, ...first} = r;
  const {inputChecksum: _b, ...second} = nodeTieIn({...backbone, nodes: [C, B]}, {maxLinkM: 500});
  assert.deepEqual(first, second);
  assert.deepEqual(nodeTieIn({...backbone, nodes: [B, C]}, {maxLinkM: 500}), r);
  assert.match(r.inputChecksum, /^sha256:[0-9a-f]{64}$/);
});

test('NT2 a node the backbone already reaches is joined and needs no link; a neighbour may tie to it', () => {
  const r = nodeTieIn({...backbone, nodes: [A, D]}, {maxLinkM: 500});
  const [a, d] = r.nodes;
  assert.deepEqual(d, {id: 'D', areaHa: 0.998, state: 'joined', nearestM: 0, tie: null, secondWay: null});
  // D's east side (x = 480) is 40 m from A's west side (x = 520): nearer than T1 at 120 m.
  assert.deepEqual(a.tie, {id: 'node-tie-1', to: 'D', toKind: 'node', lengthM: 40, widthM: 80});
  assert.equal(a.secondWay.to, 'T2');
  assert.deepEqual({joined: r.summary.joined, tied: r.summary.tied, out: r.summary.outOfReach, joinedHa: r.summary.joinedHa, tiedHa: r.summary.tiedHa}, {joined: 1, tied: 1, out: 0, joinedHa: 0.998, tiedHa: 0.998});
  // Within half the corridor's width counts as reached: T1's corridor is 80 m wide, so a node
  // whose side is 39 m from the line is joined, and one 42 m away is not.
  assert.equal(nodeTieIn({...backbone, nodes: [square('near', 439, 300, 500, 360)]}).nodes[0].state, 'joined');
  assert.equal(nodeTieIn({...backbone, nodes: [square('off', 442, 300, 500, 360)]}).nodes[0].state, 'tied');
  // A node that touches a tied node adjoins it: tied through it, with no link drawn. A2 sits
  // against A's east side and is 100 m from T2, nearer than A is to T1 (120 m): A2 is tied to
  // T2 first, and A adjoins it.
  const next = nodeTieIn({...backbone, nodes: [A, square('A2', 620, 300, 700, 400)]}, {maxLinkM: 500, secondWay: false});
  assert.deepEqual(next.nodes[1].tie, {id: 'node-tie-1', to: 'T2', toKind: 'line', lengthM: 100, widthM: 80});
  assert.deepEqual(next.nodes[0].tie, {id: null, to: 'A2', toKind: 'node', lengthM: 0, adjoins: true});
  assert.deepEqual(next.nodes.map(n => n.state), ['tied', 'tied']);
  assert.equal(next.links.length, 1);
});

test('NT6 said plainly, and refusals', () => {
  const r = nodeTieIn({...backbone, nodes: [A]});
  assert.match(r.limitations.join(' '), /straight line on the map/);
  assert.match(r.limitations.join(' '), /reads no elevation, roads, open water or ownership/);
  assert.match(r.limitations.join(' '), /The aim is that species and forest genetics can move between kept ground\. What is measured here is structure/);
  assert.match(r.limitations.join(' '), /Nothing is claimed for how any species moves/);
  assert.match(nodeTieIn(backbone).reasons[0], /Give at least one node/);
  assert.match(nodeTieIn({...backbone, nodes: [A, A]}).reasons[0], /Two nodes share the id A/);
  assert.match(nodeTieIn({...backbone, nodes: [{...A, properties: {dfm_id: 'T1'}}]}).reasons[0], /A node and a line share the id T1/);
  assert.match(nodeTieIn({...backbone, nodes: [{type: 'Feature', properties: {dfm_id: 'p'}, geometry: {type: 'Point', coordinates: at(1, 1)}}]}).reasons[0], /must be a single polygon/);
  assert.match(nodeTieIn({...backbone, nodes: [A]}, {maxLinkM: 5}).reasons[0], /maxLinkM must be a length from 50 to 10,000 m/);
  assert.match(nodeTieIn({...backbone, nodes: [A]}, {linkWidthM: 90}).reasons[0], /linkWidthSource must record where the link width comes from/);
  assert.equal(nodeTieIn({streams: [], params, nodes: [A]}).status, 'incomplete');
  const wide = nodeTieIn({...backbone, nodes: [A]}, {linkWidthM: 120, linkWidthSource: 'County guidance'});
  assert.equal(wide.links[0].properties.width_m, 120);
  assert.equal(wide.links[0].properties.width_source, 'County guidance');
});
