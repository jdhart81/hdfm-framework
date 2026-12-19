// Spine lines from elevation. Each test names the invariant in src/terrain.mjs it checks.
// Terrains are small surfaces given by a formula, so the right answer is known by construction.
import test from 'node:test';
import assert from 'node:assert/strict';
import {linesFromElevation, lineAgreement, deriveSpine, canonicalJSON, TERRAIN_VERSION, MAX_CELLS, SPINE_LINK_KINDS} from '../src/index.mjs';
import {route} from '../src/terrain.mjs';

const M = (2 * Math.PI * 6371008.8) / 360, CELL = 25;
/** A grid of `size` x `size` cells, 25 m each, with f(x, y) in meters at each cell center (y north). */
const grid = (f, size = 41) => {
  const values = [];
  for (let r = 0; r < size; r++) for (let c = 0; c < size; c++) values.push(f((c + 0.5) * CELL, (size - r - 0.5) * CELL));
  return {west: 0, south: 0, cellDeg: CELL / M, cols: size, rows: size, values};
};
const meters = f => f.geometry.coordinates.map(([lon, lat]) => [Math.round(lon * M * 10) / 10, Math.round(lat * M * 10) / 10]);
const OPTIONS = {streamAreaM2: 60000, streamAreaSource: 'Test threshold'};
const key = p => `${p[0]},${p[1]}`;
const lengthM = f => meters(f).slice(1).reduce((t, p, i) => t + Math.hypot(p[0] - meters(f)[i][0], p[1] - meters(f)[i][1]), 0);
const AXIS = 512.5; // the center of column 20 of 41: a valley whose floor is exactly one cell wide

// One valley running south; two parallel valleys with a ridge between; a Y of two valleys that join.
const oneValley = grid((x, y) => 0.05 * y + 0.2 * Math.abs(x - AXIS));
const twoValleys = grid((x, y) => 0.05 * y + 0.2 * Math.min(Math.abs(x - 262.5), Math.abs(x - 762.5)));
const yValley = grid((x, y) => 0.05 * y + 0.2 * (y >= 500 ? Math.min(Math.abs(x - (AXIS - (y - 500) * 0.5)), Math.abs(x - (AXIS + (y - 500) * 0.5))) : Math.abs(x - AXIS)));
const one = linesFromElevation(oneValley, OPTIONS), two = linesFromElevation(twoValleys, {...OPTIONS, saddles: 1}), fork = linesFromElevation(yValley, OPTIONS);

/** EL4 as a property of any result: lines meet at shared coordinates, order never drops downstream, no id repeats. */
function wellFormed(r, name) {
  const starts = new Map(), ids = new Set();
  for (const f of r.streams) { const pts = meters(f); starts.set(key(pts[0]), f); assert.ok(!ids.has(f.properties.dfm_id), name); ids.add(f.properties.dfm_id); }
  for (const f of r.streams) {
    const pts = meters(f);
    assert.ok(pts.length >= 2 && key(pts[0]) !== key(pts.at(-1)), `${name} ${f.properties.dfm_id}: at least two distinct points`);
    assert.ok(Number.isInteger(f.properties.stream_order) && f.properties.stream_order >= 1);
    const next = starts.get(key(pts.at(-1)));
    if (next) assert.ok(next.properties.stream_order >= f.properties.stream_order, `${name}: order never decreases downstream`);
    for (const [lon, lat] of f.geometry.coordinates) assert.ok(Math.abs(lon * 1e7 - Math.round(lon * 1e7)) < 1e-6 && Math.abs(lat * 1e7 - Math.round(lat * 1e7)) < 1e-6);
  }
  for (const f of r.connectors) { assert.ok(SPINE_LINK_KINDS.includes(f.properties.kind)); assert.ok(!ids.has(f.properties.dfm_id)); ids.add(f.properties.dfm_id); assert.ok(f.geometry.coordinates.length >= 2); }
}

test('EL1, EL2 a grid that cannot be read, or a threshold with no source, is incomplete with reasons', () => {
  const why = (g, o = OPTIONS) => { const r = linesFromElevation(g, o); assert.equal(r.status, 'incomplete'); assert.equal(r.engine, TERRAIN_VERSION); return r.reasons.join(' '); };
  assert.match(why(null), /grid\.west must be a number/);
  assert.match(why({...oneValley, cols: 2}), /grid\.cols must be a whole number of at least 3/);
  assert.match(why({...oneValley, values: oneValley.values.slice(1)}), /must hold cols x rows = 1681 elevations, north row first/);
  assert.match(why({...oneValley, values: oneValley.values.map((v, i) => (i === 7 ? 'high' : v))}), /grid\.values\[7\] is high/);
  assert.match(why({...oneValley, values: oneValley.values.map((v, i) => (i === 7 ? 20000 : v))}), /between -12,000 and 9,000/);
  assert.match(why({...oneValley, cellDeg: 0.02}), /spans more than 0\.5°/);
  assert.match(why({...oneValley, south: 86}), /latitude -85 to 85/);
  assert.match(why({west: 0, south: 0, cellDeg: 1e-5, cols: 700, rows: 700, values: []}), new RegExp(`at most ${MAX_CELLS.toLocaleString('en-US')}`));
  assert.match(why({...oneValley, nodata: -9999, values: oneValley.values.map(() => -9999)}), /fewer than nine cells with data/);
  assert.match(why(oneValley, {streamAreaSource: 'x'}), /options\.streamAreaM2 is required/);
  assert.match(why(oneValley, {streamAreaM2: 60000}), /options\.streamAreaSource must record where the stream threshold comes from/);
  assert.match(why(oneValley, {...OPTIONS, saddles: 2.5}), /options\.saddles must be a whole number from 0 to 50/);
  assert.match(why(oneValley, {...OPTIONS, ridges: 'yes'}), /options\.ridges must be true or false/);
  assert.match(why(oneValley, {...OPTIONS, ridgeAreaM2: -1}), /options\.ridgeAreaM2/);
});

test('EL3 every cell drains to the edge, through a pit and across a flat, and never into a cell without data', () => {
  // A 6 m pit dug into the valley floor: without filling, the stream would end in it.
  const pit = grid((x, y) => 0.05 * y + 0.2 * Math.abs(x - AXIS) - (Math.hypot(x - AXIS, y - 500) < 80 ? 6 : 0));
  const size = 41, n = size * size;
  for (const [name, g] of [['valley', oneValley], ['pit', pit], ['flat', grid(() => 100)], ['hole', {...oneValley, nodata: -9999, values: oneValley.values.map((v, i) => (Math.abs((i % size) - 30) < 4 && Math.abs(((i / size) | 0) - 12) < 4 ? -9999 : v))}]]) {
    const z = Float64Array.from(g.values, v => (v === g.nodata ? NaN : v));
    const {filled, to} = route(z, size, size, CELL, CELL);
    for (let i = 0; i < n; i++) {
      if (Number.isNaN(z[i])) continue;
      assert.ok(filled[i] >= z[i], `${name}: filling never lowers the ground`);
      let c = i, steps = 0;
      while (to[c] >= 0) { assert.ok(!Number.isNaN(z[to[c]]), `${name}: flow never enters a cell without data`); assert.ok(filled[to[c]] < filled[c], `${name}: always downhill`); c = to[c]; assert.ok(++steps <= n, `${name}: no loop`); }
      const r = (c / size) | 0, col = c % size;
      const atEdge = r === 0 || col === 0 || r === size - 1 || col === size - 1 || [[-1, 0], [1, 0], [0, -1], [0, 1], [-1, -1], [-1, 1], [1, -1], [1, 1]].some(([a, b]) => Number.isNaN(z[(r + a) * size + col + b]));
      assert.ok(atEdge, `${name}: cell ${i} drains to the edge of the data`);
    }
  }
  // The stream runs through the pit to the south edge in one piece.
  const r = linesFromElevation(pit, OPTIONS);
  assert.equal(r.status, 'ok');
  const main = r.streams.reduce((a, b) => (b.properties.drainage_m2 > a.properties.drainage_m2 ? b : a));
  assert.equal(meters(main).at(-1)[1], 12.5, 'it ends in the southernmost row');
  assert.ok(r.summary.filledShare > 0);
});

test('EL4 one valley gives one stream down its floor; two that join give a second-order stream below the junction', () => {
  assert.equal(one.status, 'ok', one.reasons.join(' '));
  assert.deepEqual([one.streams.length, one.streams[0].properties.stream_order, one.summary.highestOrder], [1, 1, 1]);
  const line = meters(one.streams[0]);
  assert.ok(line.every(p => p[0] === AXIS), 'every point is on the valley floor');
  assert.ok(line[0][1] > line.at(-1)[1] && line.at(-1)[1] === 12.5, 'it runs south to the edge');
  wellFormed(one, 'one valley');

  assert.equal(fork.status, 'ok');
  assert.equal(fork.summary.highestOrder, 2);
  const second = fork.streams.filter(f => f.properties.stream_order === 2);
  assert.ok(second.length >= 1 && fork.streams.filter(f => f.properties.stream_order === 1).length >= 2);
  const trunk = second.reduce((a, b) => (b.properties.drainage_m2 > a.properties.drainage_m2 ? b : a)), pts = meters(trunk);
  assert.equal(pts.at(-1)[1], 12.5);
  assert.ok(pts.every(p => p[1] <= 525 && Math.abs(p[0] - AXIS) <= CELL), 'the second-order stream is the single valley below the fork');
  // Two lines end exactly where the trunk begins.
  const joining = fork.streams.filter(f => f !== trunk && key(meters(f).at(-1)) === key(pts[0]));
  assert.ok(joining.length >= 2, 'tributaries meet the trunk at a shared coordinate');
  wellFormed(fork, 'fork'); wellFormed(two, 'two valleys');
  assert.deepEqual(two.streams.map(f => f.properties.stream_order), [1, 1], 'parallel valleys never join, so both stay first order');
});

test('EL5 drainage is the area above a line\'s lower end, and a larger threshold never adds a stream', () => {
  // The whole 1,025 m square drains down the one valley, bar the bottom row's outer cells.
  const total = 41 * 41 * CELL * CELL, d = one.streams[0].properties.drainage_m2;
  assert.ok(d > total * 0.9 && d <= total + 1, String(d));
  for (const r of [one, two, fork]) for (const f of r.streams) assert.ok(f.properties.drainage_m2 >= OPTIONS.streamAreaM2 - 1);
  let last = Infinity;
  for (const area of [20000, 60000, 200000, 600000]) {
    const r = linesFromElevation(yValley, {...OPTIONS, streamAreaM2: area});
    const total2 = r.streams.reduce((t, f) => t + lengthM(f), 0);
    assert.ok(total2 <= last + 1e-6, `${area}: ${total2} <= ${last}`);
    last = total2;
  }
  // A threshold no cell reaches: no stream, and the answer says so.
  const none = linesFromElevation(oneValley, {...OPTIONS, streamAreaM2: 5e6});
  assert.deepEqual([none.status, none.streams.length], ['ok', 0]);
  assert.match(none.warnings.join(' '), /No cell drains as much as the stream threshold/);
  assert.match(linesFromElevation(oneValley, {...OPTIONS, streamAreaM2: 1000}).warnings.join(' '), /under four cells/);
});

test('EL6 a ridge is drawn along the crest between two valleys, and never through a stream', () => {
  const ridges = two.connectors.filter(f => f.properties.kind === 'ridge');
  const crest = ridges.filter(f => meters(f).every(p => p[0] === 512.5));
  assert.equal(crest.length, 1, 'one line down the middle crest, halfway between the valleys');
  assert.ok(lengthM(crest[0]) > 700);
  const wet = new Set(two.streams.flatMap(f => meters(f).map(key)));
  for (const f of ridges) for (const p of meters(f)) assert.ok(!wet.has(key(p)), 'no ridge point is a stream point');
  assert.equal(linesFromElevation(twoValleys, {...OPTIONS, ridges: false}).connectors.length, 0);
  // A finer ridge threshold draws more crest, never less.
  const fine = linesFromElevation(twoValleys, {...OPTIONS, ridgeAreaM2: 20000}).connectors, coarse = linesFromElevation(twoValleys, {...OPTIONS, ridgeAreaM2: 200000}).connectors;
  assert.ok(fine.reduce((t, f) => t + lengthM(f), 0) >= coarse.reduce((t, f) => t + lengthM(f), 0));
});

test('EL7 a saddle link joins two neighboring headwaters over the divide, ending on the streams\' own coordinates', () => {
  const saddles = two.connectors.filter(f => f.properties.kind === 'saddle');
  assert.equal(saddles.length, 1);
  const pts = meters(saddles[0]), xs = [pts[0][0], pts.at(-1)[0]].sort((a, b) => a - b);
  assert.deepEqual(xs, [262.5, 762.5], 'from one valley floor to the other');
  assert.ok(Math.abs(pts[0][1] - pts.at(-1)[1]) <= 2 * CELL, 'straight over the crest between them, which lies at x = 512.5');
  const onStream = new Set(two.streams.flatMap(f => meters(f).map(key)));
  assert.ok(onStream.has(key(pts[0])) && onStream.has(key(pts.at(-1))), 'both ends are vertices of a stream line');
  // The climb is from the higher valley floor up to the pass: 250 m of side slope at 0.2.
  assert.ok(Math.abs(saddles[0].properties.climb_m - 0.2 * 237.5) <= 0.2 * CELL + 0.1, String(saddles[0].properties.climb_m));
  assert.equal(two.summary.saddles, 1);
  // Asking for more than the ground offers gives what there is, and says so; one valley has none to give.
  const many = linesFromElevation(twoValleys, {...OPTIONS, saddles: 5});
  assert.equal(many.connectors.filter(f => f.properties.kind === 'saddle').length, 1);
  assert.match(many.warnings.join(' '), /Only 1 saddle link could be drawn/);
  assert.equal(linesFromElevation(oneValley, {...OPTIONS, saddles: 3}).summary.saddles, 0);
  // Two valleys that join just downstream are siblings: no link is drawn between them.
  assert.equal(linesFromElevation(yValley, {...OPTIONS, streamAreaM2: 200000, saddles: 3}).summary.saddles, 0);
});

test('EL8 flat and filled ground is reported and warned about, not hidden', () => {
  const flat = linesFromElevation(grid(() => 100), OPTIONS);
  assert.equal(flat.status, 'ok');
  assert.ok(flat.summary.filledShare > 0.9);
  assert.equal(flat.summary.reliefM, 0);
  assert.match(flat.warnings.join(' '), /percent of the grid is flat or lies in closed depressions that were filled/);
  assert.match(flat.warnings.join(' '), /map swales, levees and field margins as links instead/);
  assert.ok(one.summary.filledShare < 0.25);
  assert.ok(!one.warnings.some(w => /flat or lies in closed depressions/.test(w)));
});

test('EL9 the lines are valid input to deriveSpine, the same every time, and carry their limits', () => {
  for (const [name, r] of [['one', one], ['two', two], ['fork', fork]]) {
    const draft = deriveSpine({streams: r.streams, connectors: r.connectors, coreAreas: [], retained: [], roads: [], water: [], crossings: [], treatments: [],
      params: {minWidthM: 60, minWidthSource: 'Test', spineWidthByOrderM: {1: 80, 2: 100, 3: 120}, spineWidthSource: 'Test', connectorWidthM: 80, connectorWidthSource: 'Test'}});
    assert.equal(draft.status, 'ok', `${name}: ${draft.reasons.join(' ')}`);
    assert.equal(draft.features.length, r.streams.length + r.connectors.length);
  }
  assert.equal(canonicalJSON(linesFromElevation(structuredClone(twoValleys), {...OPTIONS, saddles: 1})), canonicalJSON(two));
  assert.match(two.inputChecksum, /^sha256:[0-9a-f]{64}$/);
  assert.deepEqual(two.parameters, {streamAreaM2: 60000, streamAreaSource: 'Test threshold', ridges: true, ridgeAreaM2: 60000, saddles: 1});
  assert.match(two.limitations.join(' '), /It is not a hydrologic model/);
  assert.match(two.limitations.join(' '), /culverts, ditches, drains and dams are not in it/);
  // A typed array works as well as a plain one, and a grid off the equator keeps its cell shape.
  const typed = linesFromElevation({...oneValley, values: Float32Array.from(oneValley.values)}, OPTIONS);
  assert.equal(typed.streams.length, 1);
  const north = linesFromElevation({...oneValley, south: 44}, OPTIONS);
  assert.equal(north.status, 'ok');
  assert.ok(north.summary.cellWidthM < north.summary.cellHeightM, 'a degree of longitude is shorter at 44° north');
});

test('EL10 line agreement is the share of each set of lines that lies within the tolerance of the other', () => {
  const line = (...pts) => ({type: 'Feature', geometry: {type: 'LineString', coordinates: pts.map(([x, y]) => [x / M, y / M])}, properties: {}});
  const a = line([0, 0], [1000, 0]);
  // The same line: full agreement both ways.
  const same = lineAgreement([a], [a], {toleranceM: 30});
  assert.deepEqual([same.status, same.lines.share, same.reference.share, same.lines.lengthM], ['ok', 1, 1, 1000]);
  // A parallel line 20 m off agrees at 30 m and not at 10 m.
  const beside = line([0, 20], [1000, 20]);
  assert.equal(lineAgreement([a], [beside], {toleranceM: 30}).lines.share, 1);
  assert.equal(lineAgreement([a], [beside], {toleranceM: 10}).lines.share, 0);
  // A reference half as long: all of it lies along the line, and half the line lies along it.
  const half = lineAgreement([a], [line([0, 0], [500, 0])], {toleranceM: 20});
  assert.equal(half.reference.share, 1);
  assert.ok(Math.abs(half.lines.share - 0.52) <= 0.02, String(half.lines.share));
  assert.deepEqual([half.lines.lengthM, half.reference.lengthM], [1000, 500]);
  // Far apart: nothing agrees. A MultiLineString counts all its parts.
  assert.equal(lineAgreement([a], [line([0, 5000], [1000, 5000])], {toleranceM: 100}).lines.share, 0);
  const multi = {type: 'Feature', geometry: {type: 'MultiLineString', coordinates: [a.geometry.coordinates, beside.geometry.coordinates]}, properties: {}};
  assert.equal(lineAgreement([multi], [a], {toleranceM: 30}).lines.lengthM, 2000);
  // Only length inside the box, less the edge margin, is counted.
  const boxed = lineAgreement([a], [a], {toleranceM: 30, bbox: [0, -100 / M, 600 / M, 100 / M], edgeM: 50});
  assert.ok(Math.abs(boxed.lines.lengthM - 500) <= 10, String(boxed.lines.lengthM));
  // The streams read from the forked valley, against themselves and against a coarser reading of the same ground.
  const coarse = linesFromElevation(yValley, {...OPTIONS, streamAreaM2: 300000}).streams;
  const cmp = lineAgreement(fork.streams, coarse, {toleranceM: 30});
  assert.equal(cmp.reference.share, 1, 'every coarse stream is also a fine one');
  assert.ok(cmp.lines.share < 1, 'the fine reading has headwaters the coarse one lacks');
  // Bad input is incomplete with reasons; the result is the same every time.
  for (const [l, r, o] of [[null, [], {toleranceM: 30}], [[a], [a], {}], [[a], [a], {toleranceM: 30, bbox: [1, 1, 0, 0]}], [[], [], {toleranceM: 30}], [[a], [a], {toleranceM: 30, edgeM: -1}]]) {
    const bad = lineAgreement(l, r, o);
    assert.equal(bad.status, 'incomplete');
    assert.ok(bad.reasons.length);
  }
  assert.equal(canonicalJSON(lineAgreement(fork.streams, coarse, {toleranceM: 30})), canonicalJSON(cmp));
});
