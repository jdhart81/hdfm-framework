// Cores: what the corridors run through and what they join (CR1 to CR6).
import test from 'node:test';
import assert from 'node:assert/strict';
import {coreAccount, landscapePlan, CORES_VERSION} from '../src/index.mjs';

const M = 1 / 111320;
const at = (x, y) => [Math.round(x * M * 1e7) / 1e7, Math.round(y * M * 1e7) / 1e7];
const stream = (id, order, ...pts) => ({type: 'Feature', properties: {dfm_id: id, stream_order: order}, geometry: {type: 'LineString', coordinates: pts.map(p => at(...p))}});
const square = (id, x0, y0, x1, y1) => ({type: 'Feature', properties: {dfm_id: id}, geometry: {type: 'Polygon', coordinates: [[at(x0, y0), at(x1, y0), at(x1, y1), at(x0, y1), at(x0, y0)]]}});
const params = {minWidthM: 60, minWidthSource: 'fixture', spineWidthByOrderM: {1: 80, 3: 100}, spineWidthSource: 'fixture'};
const close = (a, b, tolerance, what) => assert.ok(Math.abs(a - b) <= tolerance, `${what}: ${a} is not within ${tolerance} of ${b}`);

// The trunk runs east along y = 0 (corridor 100 m wide); tributaries T1 (x = 400) and T2
// (x = 800) come down from y = 600 (corridors 80 m wide).
const backbone = {
  streams: [
    stream('trunk-w', 3, [0, 0], [400, 0]), stream('trunk-m', 3, [400, 0], [800, 0]), stream('trunk-e', 3, [800, 0], [1200, 0]),
    stream('T1', 1, [400, 600], [400, 0]), stream('T2', 1, [800, 600], [800, 0]),
  ],
  landscape: square('landscape', -200, -300, 1400, 900),
  params,
};
const west = square('west', 300, 100, 500, 500);   // around the middle of T1
const east = square('east', 700, 100, 900, 500);   // around the middle of T2
const far = square('far', 1000, 500, 1200, 700);   // touched by nothing
const south = square('south', 300, -40, 900, 40);  // along the trunk between the two confluences

test('CR3, CR4 by hand: corridor inside a core, corridor between, and a core nothing reaches', () => {
  const r = coreAccount({...backbone, cores: [east, far, west]});
  assert.equal(r.status, 'ok', r.reasons.join(' '));
  assert.equal(r.engine, CORES_VERSION);
  // T1's corridor is 80 m wide; the core holds 400 m of it (y = 100 to 500): 3.2 ha. The map's
  // north-south metre is 0.7% short of its east-west metre, so 3.18 ha.
  const [e, f, w] = r.cores;
  assert.deepEqual([e.id, f.id, w.id], ['east', 'far', 'west']);
  close(w.corridorHa, 3.18, 0.02, 'T1 corridor in west'); close(e.corridorHa, 3.18, 0.02, 'T2 corridor in east');
  assert.deepEqual([w.lines, e.lines, f.lines, f.corridorHa], [1, 1, 0, 0]);
  close(w.areaHa, 7.95, 0.05, 'west is 200 m by 400 m');
  assert.deepEqual(r.lines.find(l => l.id === 'T1').cores, ['west']);
  assert.deepEqual(r.lines.find(l => l.id === 'trunk-m').cores, []);
  // No line reaches two cores: nothing is joined yet.
  assert.deepEqual(r.joins, []);
  assert.deepEqual({cores: r.summary.cores, reached: r.summary.reached, unreached: r.summary.unreached, pairsJoined: r.summary.pairsJoined, linesInside: r.summary.linesInside, linesBetweenOnly: r.summary.linesBetweenOnly}, {cores: 3, reached: 2, unreached: 1, pairsJoined: 0, linesInside: 2, linesBetweenOnly: 3});
  // CR3: inside and between add up to the plan.
  assert.equal(r.summary.planHa, landscapePlan(backbone).summary.planHa);
  close(r.summary.insideHa, 6.36, 0.04, 'inside'); close(r.summary.insideHa + r.summary.betweenHa, r.summary.planHa, 0.0011, 'adds up');
  assert.match(r.warnings.join(' '), /1 of 3 cores is not reached by any corridor \(far\)\. The tie-in proposes links for them\./);
});

test('CR4 a line that reaches two cores joins them, and cores joined in a chain make one group', () => {
  // `south` lies along the trunk from x = 300 to 900, so trunk-m runs through it, and the lower
  // ends of T1 and T2 enter it (y < 40). T1 reaches west and south; T2 reaches east and south.
  const r = coreAccount({...backbone, cores: [west, east, south, far]});
  assert.deepEqual(r.joins, [{cores: ['east', 'south'], lines: ['T2']}, {cores: ['south', 'west'], lines: ['T1']}]);
  assert.deepEqual({reached: r.summary.reached, pairsJoined: r.summary.pairsJoined, largestJoinedGroup: r.summary.largestJoinedGroup, groups: r.summary.groups}, {reached: 3, pairsJoined: 2, largestJoinedGroup: 3, groups: 1});
  // Overlapping ground is counted once: where T1's corridor and the trunk's both lie in south.
  const south1 = r.cores.find(c => c.id === 'south');
  assert.ok(south1.corridorHa <= south1.areaHa);
  assert.ok(r.summary.insideHa <= r.summary.planHa);
  // A proposed link given as a connector is part of the backbone (CR1): a link from far to T2's tip.
  const link = {type: 'Feature', properties: {dfm_id: 'link-1', kind: 'ridge', width_m: 80, width_source: 'fixture'}, geometry: {type: 'LineString', coordinates: [at(1000, 600), at(800, 600)]}};
  const tied = coreAccount({...backbone, connectors: [link], cores: [west, east, south, far]});
  assert.equal(tied.status, 'ok', tied.reasons.join(' '));
  assert.equal(tied.summary.unreached, 0);
  assert.equal(tied.cores.find(c => c.id === 'far').lines, 1);
});

test('CR5, CR6 said plainly, the same every time, and refusals', () => {
  const a = coreAccount({...backbone, cores: [west, east]}), b = coreAccount({...backbone, cores: [east, west]});
  const {inputChecksum: _a, ...x} = a, {inputChecksum: _b, ...y} = b;
  assert.deepEqual(x, y);
  assert.match(a.inputChecksum, /^sha256:[0-9a-f]{64}$/);
  assert.match(a.limitations.join(' '), /Nothing here measures how old a forest is, how well it is protected, or whether anything moves along a corridor/);
  assert.match(coreAccount(backbone).reasons[0], /Give at least one core/);
  assert.match(coreAccount({...backbone, cores: [west, west]}).reasons[0], /Two cores share the id west/);
  assert.match(coreAccount({...backbone, cores: [stream('s', 1, [0, 0], [1, 1])]}).reasons[0], /Core s must be a polygon/);
  assert.equal(coreAccount({streams: [], params, cores: [west]}).status, 'incomplete');
});
