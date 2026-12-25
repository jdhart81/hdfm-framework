// Connected area (CA1 to CA7), on patches small enough to work by hand.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {connectedArea, connectedAreaChange, CONNECTED_VERSION} from '../src/index.mjs';

const eca = (patches, links, options) => connectedArea({patches, links}, options);
const near = (a, b, tol = 0.001) => assert.ok(Math.abs(a - b) <= tol, `${a} is not ${b}`);
const A = {id: 'a', areaHa: 3}, B = {id: 'b', areaHa: 4}, C = {id: 'c', areaHa: 12};

test('CA4: one patch is its own area', () => {
  const r = eca([{id: 'a', areaHa: 10}]);
  assert.equal(r.status, 'ok'); assert.equal(r.engine, CONNECTED_VERSION);
  assert.equal(r.summary.ecaHa, 10); assert.equal(r.summary.connectedShare, 1); assert.equal(r.summary.groups, 1);
});

test('CA4: two patches apart score sqrt(3^2 + 4^2) = 5; joined they score 3 + 4 = 7', () => {
  const apart = eca([A, B]);
  assert.equal(apart.summary.ecaHa, 5); assert.equal(apart.summary.groups, 2); near(apart.summary.connectedShare, 5 / 7, 0.0001);
  const joined = eca([A, B], [{from: 'a', to: 'b', joined: true}]);
  assert.equal(joined.summary.ecaHa, 7); assert.equal(joined.summary.connectedShare, 1); assert.equal(joined.summary.groups, 1); assert.equal(joined.summary.largestGroupHa, 7);
});

test('CA2: a stated probability, and a gap through the kernel', () => {
  // 9 + 16 + 2 x 3 x 4 x 0.5 = 37
  near(eca([A, B], [{from: 'a', to: 'b', p: 0.5}]).summary.ecaHa, Math.sqrt(37));
  // a 1,000 m gap: p = exp(-2); 9 + 16 + 24 exp(-2) = 28.248
  near(eca([A, B], [{from: 'a', to: 'b', distanceM: 1000}]).summary.ecaHa, Math.sqrt(25 + 24 * Math.exp(-2)));
  // the caller's kernel: alpha 1 over 500 m is the same as the default
  near(eca([A, B], [{from: 'a', to: 'b', distanceM: 1000}], {kernel: {alpha: 1, scaleM: 500}}).summary.ecaHa, Math.sqrt(25 + 24 * Math.exp(-2)));
  // a gap of nothing is a full join
  assert.equal(eca([A, B], [{from: 'a', to: 'b', distanceM: 0}]).summary.ecaHa, 7);
});

test('CA3: two patches are as well joined as their best path', () => {
  // a-b 0.5, b-c 0.5, a-c 0.1 direct: the way round gives 0.25, which beats 0.1.
  const r = eca([A, B, C], [{from: 'a', to: 'b', p: 0.5}, {from: 'b', to: 'c', p: 0.5}, {from: 'a', to: 'c', p: 0.1}]);
  // 9 + 16 + 144 + 2(3x4x0.5) + 2(4x12x0.5) + 2(3x12x0.25) = 247
  near(r.summary.ecaHa, Math.sqrt(247));
  // reach of a: 3 + 4x0.5 + 12x0.25 = 8
  assert.equal(r.patches.find(p => p.id === 'a').reachHa, 8);
  // two links between one pair: the better one counts
  near(eca([A, B], [{from: 'a', to: 'b', p: 0.2}, {from: 'b', to: 'a', p: 0.5}]).summary.ecaHa, Math.sqrt(37));
});

test('CA1: condition weights a patch; a patch not counted is listed and never scored', () => {
  // 4 ha at condition 0.5 weighs 2: joined to 3 ha gives 5, against an area of 7
  const r = eca([A, {id: 'b', areaHa: 4, condition: 0.5}], [{from: 'a', to: 'b', joined: true}]);
  assert.equal(r.summary.ecaHa, 5); assert.equal(r.summary.weightHa, 5); assert.equal(r.summary.areaHa, 7); near(r.summary.connectedShare, 5 / 7, 0.0001);
  const s = eca([A, B, {id: 'x', areaHa: 50, counted: false}], [{from: 'a', to: 'x', joined: true}, {from: 'x', to: 'b', joined: true}]);
  assert.equal(s.summary.ecaHa, 5, 'a join through ground that is not counted joins nothing');
  assert.deepEqual(s.notCounted.map(p => p.id), ['x']); assert.match(s.warnings[0], /2 links .* were ignored/);
});

test('CA5: adding a patch, enlarging one, adding a link or raising its probability never lowers the score', () => {
  const base = [A, B, C], links = [{from: 'a', to: 'b', p: 0.3}];
  const e0 = eca(base, links).summary.ecaHa;
  assert.ok(eca([...base, {id: 'd', areaHa: 0.5}], links).summary.ecaHa >= e0);
  assert.ok(eca([{id: 'a', areaHa: 3.5}, B, C], links).summary.ecaHa >= e0);
  assert.ok(eca(base, [...links, {from: 'b', to: 'c', distanceM: 4000}]).summary.ecaHa >= e0);
  assert.ok(eca(base, [{from: 'a', to: 'b', p: 0.31}]).summary.ecaHa >= e0);
  // and never above the summed weight
  assert.ok(eca(base, [{from: 'a', to: 'b', joined: true}, {from: 'b', to: 'c', joined: true}]).summary.ecaHa === 19);
});

test('CA7: the order given does not change the answer or the groups; the checksum follows the input', () => {
  const links = [{from: 'a', to: 'b', p: 0.5}, {from: 'b', to: 'c', distanceM: 250}];
  const r1 = eca([A, B, C], links), r2 = eca([C, A, B], [...links].reverse());
  assert.equal(r1.summary.ecaHa, r2.summary.ecaHa); assert.deepEqual(r1.patches, r2.patches);
  assert.equal(r1.inputChecksum, eca([A, B, C], links).inputChecksum);
  assert.notEqual(r1.inputChecksum, eca([A, B, C], [{from: 'a', to: 'b', p: 0.6}, links[1]]).inputChecksum);
});

test('what cannot be read is refused with the reason, never guessed', () => {
  assert.match(eca([]).reasons[0], /at least one patch/);
  assert.match(eca([A, {id: 'a', areaHa: 1}]).reasons[0], /given twice/);
  assert.match(eca([{id: 'a', areaHa: -1}]).reasons[0], /area in hectares/);
  assert.match(eca([{id: 'a', areaHa: 1, condition: 1.2}]).reasons[0], /condition outside/);
  assert.match(eca([A, B], [{from: 'a', to: 'z', joined: true}]).reasons[0], /not given/);
  assert.match(eca([A, B], [{from: 'a', to: 'b'}]).reasons[0], /exactly one of joined, p or distanceM/);
  assert.match(eca([A, B], [{from: 'a', to: 'b', p: 0.5, distanceM: 10}]).reasons[0], /exactly one/);
  assert.match(eca([A, B], [{from: 'a', to: 'b', p: 0}]).reasons[0], /above 0/);
  assert.match(eca([A, B], [{from: 'a', to: 'a', joined: true}]).reasons[0], /to itself/);
  assert.match(eca([A], [], {kernel: {alpha: 0}}).reasons[0], /kernel/);
  assert.equal(eca([{id: 'a', areaHa: 0}]).status, 'incomplete');
});

test('a change: twenty scattered pieces joined by a corridor', () => {
  // Twenty 5 ha pieces with nothing between them: sqrt(20 x 25) = 22.36 ha of 100. Joined by a 10 ha corridor: 110 ha.
  const pieces = Array.from({length: 20}, (_, i) => ({id: `p${String(i).padStart(2, '0')}`, areaHa: 5}));
  const r = connectedAreaChange({patches: pieces}, {patches: [...pieces, {id: 'corridor', areaHa: 10}], links: pieces.map(p => ({from: p.id, to: 'corridor', joined: true}))});
  near(r.before.ecaHa, Math.sqrt(500)); assert.equal(r.after.ecaHa, 110);
  assert.equal(r.change.areaRatio, 1.1); near(r.change.ecaRatio, 110 / Math.sqrt(500), 0.001);
  assert.equal(r.before.groups, 20); assert.equal(r.after.groups, 1);
  assert.match(r.limitations[0], /does not show that any plant or animal moves/);
});

test('it agrees with vef-method/0.1.0 on that package\'s own woodland example', () => {
  // viridis-eco-funding examples/data/woodland_site.json, verified patches only: 7.4 ha, 5.1 ha at 0.9, 0.9 ha at 0.7;
  // north to hedgerow joined, hedgerow to south across a 120 m gap. Worked by hand:
  // weights 7.4, 4.59, 0.63; p(n,h) = 1, p(h,s) = exp(-0.24), p(n,s) = exp(-0.24)
  const q = Math.exp(-0.24), w = [7.4, 4.59, 0.63];
  const want = Math.sqrt(w[0] ** 2 + w[1] ** 2 + w[2] ** 2 + 2 * w[0] * w[2] + 2 * w[2] * w[1] * q + 2 * w[0] * w[1] * q);
  const r = eca([{id: 'core-north', areaHa: 7.4}, {id: 'core-south', areaHa: 5.1, condition: 0.9}, {id: 'hedgerow-link', areaHa: 0.9, condition: 0.7}, {id: 'stepping-stone', areaHa: 1.6, condition: 0.8, counted: false}],
    [{from: 'core-north', to: 'hedgerow-link', joined: true}, {from: 'hedgerow-link', to: 'core-south', distanceM: 120}, {from: 'core-south', to: 'stepping-stone', distanceM: 300}]);
  near(r.summary.ecaHa, want); assert.equal(r.summary.areaHa, 13.4);
});
