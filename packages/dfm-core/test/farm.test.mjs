// The farm tier (src/farm.mjs, FM1 to FM9) on grids small enough to check by hand.
import test from 'node:test';
import assert from 'node:assert/strict';
import {farmNetwork, deriveSpine} from '../src/index.mjs';

const CODE = {'.': 1, W: 2, g: 3, X: 4, R: 5, ' ': 0};
const grid = (rows, cell = 50) => ({nx: rows[0].length, ny: rows.length, cellXM: cell, cellYM: cell, ground: Uint8Array.from(rows.join(''), c => CODE[c])});
const SET = {reachM: 200, reachSource: 'test', hedgeWidthM: 10, hedgeWidthSource: 'test', minCoverHa: 0};
const field = (w, h, edit = () => null) => grid(Array.from({length: h}, (_, y) => Array.from({length: w}, (_, x) => edit(x, y) ?? '.').join('')));
/** Cells a line passes, worked out from its points alone. */
const cellsOf = (g, l) => { const out = new Set(); for (const p of l.points) for (let i = 1; i < p.length; i++) { const [a, b] = [p[i - 1], p[i]], n = Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 10); for (let k = 0; k <= n; k++) out.add(Math.floor((a[1] + (b[1] - a[1]) * k / n) / g.cellYM) * g.nx + Math.floor((a[0] + (b[0] - a[0]) * k / n) / g.cellXM)); } return out; };
/** Straight-line distance from every farmed cell to cover or a hedge: an independent, stricter-or-equal check of reach. */
function farthest(g, r) {
  const src = []; for (let i = 0; i < g.ground.length; i++) if (g.ground[i] === 2) src.push(i);
  for (const l of r.lines) src.push(...cellsOf(g, l));
  let worst = 0;
  for (let i = 0; i < g.ground.length; i++) if (g.ground[i] === 1) { let d = Infinity; for (const s of src) d = Math.min(d, Math.hypot((i % g.nx - s % g.nx) * g.cellXM, (Math.floor(i / g.nx) - Math.floor(s / g.nx)) * g.cellYM)); worst = Math.max(worst, d); }
  return worst;
}

test('a field by hand: woods on the west edge, one corner at the far side', () => {
  // 7 cells of 50 m in one row: woods, then six fields. The last is 300 m from the woods.
  const r = farmNetwork(grid(['W......']), SET);
  assert.equal(r.status, 'ok'); assert.equal(r.corners.length, 1);
  assert.deepEqual([r.corners[0].x, r.corners[0].y, r.corners[0].ways], [325, 25, 1]);
  assert.equal(r.lines.length, 1); assert.equal(r.lines[0].lengthM, 300); assert.equal(r.lines[0].to, 'cover');
  assert.equal(r.summary.farmedHa, 1.5); assert.equal(r.summary.hedgeHa, 0.3);
  assert.equal(r.summary.nearBefore, 0.6667); assert.equal(r.summary.nearAfter, 1);
});

test('FM1 a hedge is never corridor, and the spine is as it was', () => {
  const r = farmNetwork(field(30, 30, x => (x === 0 ? 'W' : null)), SET);
  assert.equal(r.countsAsCorridor, false);
  assert.ok(!JSON.stringify(r.summary).includes('orridor'));
  for (const key of ['retained', 'features', 'share', 'planHa']) assert.ok(!(key in r));
  assert.match(r.limitations[0], /not old-growth corridor/);
  const line = {type: 'Feature', properties: {dfm_id: 'h', kind: 'hedgerow', width_m: 10, width_source: 'x'}, geometry: {type: 'LineString', coordinates: [[0, 0], [0.01, 0]]}};
  assert.match(deriveSpine({streams: [], connectors: [line], params: {minWidthM: 60, minWidthSource: 'x'}}).reasons.join(' '), /narrower than the 60 m minimum/, 'the corridor rule still refuses a hedge');
});

test('FM2 farmed ground only: native grass, buildings and water carry nothing', () => {
  const g = field(40, 30, (x, y) => (x === 0 ? 'W' : x > 12 && x < 18 && y > 4 ? 'g' : x > 24 && x < 28 && y < 20 ? 'X' : null)), r = farmNetwork(g, SET);
  assert.ok(r.lines.length > 2);
  for (const c of r.corners) assert.equal(g.ground[Math.floor(c.y / 50) * g.nx + Math.floor(c.x / 50)], 1);
  for (const l of r.lines) for (const p of l.points) for (const [x, y] of p) assert.ok([1, 2].includes(g.ground[Math.floor(y / 50) * g.nx + Math.floor(x / 50)]));
});

test('FM3 no farmed cell is left beyond reach, checked from the drawn lines', () => {
  for (const reachM of [200, 400]) for (const edit of [(x, y) => (x === 0 && y === 0 ? 'W' : null), x => (x === 20 ? 'W' : null), (x, y) => (x === 30 ? 'R' : x < 2 ? 'W' : null)]) {
    const g = field(60, 40, edit), r = farmNetwork(g, {...SET, reachM, minCoverHa: 0});
    assert.equal(r.complete, true); assert.equal(r.summary.nearAfter, 1);
    assert.ok(farthest(g, r) <= reachM + 50, 'within reach, give or take the cell the line was straightened by');
  }
});
test('FM3 what cannot be reached, and a run that stopped, are said', () => {
  const r = farmNetwork(grid(['W...XX...', 'W...XX...']), {...SET, reachM: 100});
  assert.equal(r.summary.noWayHa, 1.5); assert.ok(r.summary.nearAfter < 1);
  const few = farmNetwork(field(60, 60, x => (x === 0 ? 'W' : null)), {...SET, maxCorners: 1});
  assert.equal(few.complete, false); assert.equal(few.corners.length, 1);
});

test('FM4 lines end at cover or a hedge, and a corner in the open has two ways out', () => {
  const g = field(41, 21, x => (x === 0 || x === 40 ? 'W' : null)), r = farmNetwork(g, SET);
  assert.equal(r.corners[0].ways, 2);
  assert.ok(r.lines.every(l => ['cover', 'hedge'].includes(l.to)));
  const [a, b] = r.lines; assert.equal(a.to, 'cover'); assert.equal(b.to, 'cover');
  assert.equal(r.summary.groupsBefore, 2); assert.equal(r.summary.groupsAfter, 1, 'the two woods are joined');
});

test('FM5 fewer roads first, and a road breaks the hedge', () => {
  // Woods 300 m west beyond a road, and 500 m east with none: the longer way is taken.
  const r = farmNetwork(grid(['W..R......W']), {...SET, reachM: 100});
  const line = r.lines.find(l => l.id === 'hedge-1a');
  assert.equal(line.roads, 0);
  const only = farmNetwork(grid(['W...R......']), {...SET, reachM: 100});
  assert.equal(only.lines[0].roads, 1); assert.equal(only.lines[0].points.length, 2, 'cut in two at the road');
  assert.equal(only.summary.roadBreaks, 1);
  const two = farmNetwork(grid(['W...R...R...W']), {...SET, reachM: 100});
  assert.equal(two.summary.groupsAfter, 2, 'woods with a road between them are not called joined');
});

test('FM6 a line follows a marked edge when it is not much longer', () => {
  const g = field(15, 9, x => (x === 0 ? 'W' : null)), edges = new Uint8Array(g.ground.length); for (let x = 0; x < 15; x++) edges[2 * 15 + x] = 1;
  const on = r => r.lines.flatMap(l => [...cellsOf(g, l)]).filter(i => edges[i]).length;
  assert.ok(on(farmNetwork({...g, edges}, SET)) > on(farmNetwork(g, SET)));
});

test('FM7 settings need a source, and bad input is refused', () => {
  const g = field(9, 9);
  assert.match(farmNetwork(g, {...SET, reachSource: ''}).reasons.join(' '), /reachSource/);
  assert.match(farmNetwork(g, {...SET, hedgeWidthM: 0}).reasons.join(' '), /hedgeWidthM/);
  assert.match(farmNetwork({...g, ground: g.ground.slice(1)}, SET).reasons.join(' '), /one code/);
  assert.equal(farmNetwork(undefined).status, 'incomplete');
});

test('FM8 the same ground gives the same plan, and nothing given is changed', () => {
  const g = field(50, 50, (x, y) => ((x * 7 + y * 3) % 41 === 0 ? 'W' : null)), was = g.ground.slice();
  const o = {...SET, minCoverHa: 0}; assert.deepEqual(farmNetwork(g, o), farmNetwork(g, o)); assert.deepEqual(g.ground, was);
});

test('no farmland, or no cover at all, is an answer and not a fault', () => {
  assert.equal(farmNetwork(grid(['WWW']), SET).lines.length, 0);
  const bare = farmNetwork(field(20, 20), SET);
  assert.equal(bare.status, 'ok'); assert.equal(bare.lines.length, 0); assert.equal(bare.summary.noWayHa, 100);
});
