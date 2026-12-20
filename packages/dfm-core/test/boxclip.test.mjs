// A polygon cut by a box without the general clipper (src/boxclip.mjs, BX1 to BX3).
import test from 'node:test';
import assert from 'node:assert/strict';
import * as turf from '../src/turf.mjs';
import {insideBox, outsideBox} from '../src/boxclip.mjs';
import {intersect, difference, buffer, parts, areaM2} from '../src/geo.mjs';
import {deriveSpine} from '../src/index.mjs';
import {effectiveHabitat} from '../src/connectivity.mjs';
import {watershed} from '../fixtures/watershed.mjs';

const input = watershed({treatments: []});
const {habitat} = effectiveHabitat({...input, retained: deriveSpine(input).features, treatments: []}, [], []);
const eroded = buffer(habitat, -input.params.minWidthM / 2);
// A polygon with a hole, and an island inside the hole.
const sq = (x0, y0, x1, y1) => [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]];
const nested = turf.feature({type: 'MultiPolygon', coordinates: [[sq(0, 0, 0.01, 0.01), sq(0.002, 0.002, 0.008, 0.008).reverse()], [sq(0.004, 0.004, 0.006, 0.006)]]});
// Deterministic pseudo-random numbers, so a failure can be repeated.
let seed = 20261220;
const rand = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; };
const boxOf = (f, span) => {
  const [w, s, e, n] = turf.bbox(f), cx = w + rand() * (e - w), cy = s + rand() * (n - s), hw = (0.02 + rand() * span) * (e - w), hh = (0.02 + rand() * span) * (n - s);
  return [cx - hw, cy - hh, cx + hw, cy + hh];
};
const boxPolygon = ([x0, y0, x1, y1]) => turf.polygon([sq(x0, y0, x1, y1)]);
const same = (fast, exact, label) => {
  const a = areaM2(fast), b = areaM2(exact);
  assert.ok(Math.abs(a - b) <= 1e-6 * Math.max(1, b) + 0.01, `${label}: area ${a} against ${b}`);
  assert.equal(parts(fast).length, parts(exact).length, `${label}: parts`);
};

test('BX1 inside and outside a box, as the general clipper gives them, on the watershed habitat, its narrowed form and a nested polygon', () => {
  let answered = 0, empty = 0;
  for (const [name, f, span] of [['habitat', habitat, 0.3], ['narrowed habitat', eroded, 0.3], ['nested', nested, 0.6]]) for (let i = 0; i < 120; i++) {
    const box = boxOf(f, span), poly = boxPolygon(box);
    const fastIn = insideBox(f, box), fastOut = outsideBox(f, box);
    assert.notEqual(fastIn, undefined, `${name} ${i}: a box in general position is answered`);
    assert.notEqual(fastOut, undefined, `${name} ${i}`);
    same(fastIn, intersect(f, poly), `${name} ${i} inside ${box}`);
    same(fastOut, difference(f, poly), `${name} ${i} outside ${box}`);
    // The two pieces make up the whole.
    assert.ok(Math.abs(areaM2(fastIn) + areaM2(fastOut) - areaM2(f)) <= 1e-6 * areaM2(f) + 0.01);
    answered++; if (!fastIn) empty++;
  }
  assert.equal(answered, 360);
  assert.ok(empty > 0 && empty < 300, `${empty} boxes missed the polygon: both cases are covered`);
  // A box holding the whole polygon, and one wholly inside it.
  const all = turf.bbox(nested), big = [all[0] - 1, all[1] - 1, all[2] + 1, all[3] + 1];
  same(insideBox(nested, big), nested, 'whole');
  assert.equal(outsideBox(nested, big), null);
  const small = [0.0005, 0.0005, 0.0015, 0.0015];
  same(insideBox(nested, small), boxPolygon(small), 'box inside');
  same(outsideBox(nested, small), difference(nested, boxPolygon(small)), 'box as a hole');
});

test('BX2 every vertex is one of the polygon’s, a crossing of the box’s edge, or a corner of the box', () => {
  const original = new Set((habitat.geometry.type === 'Polygon' ? [habitat.geometry.coordinates] : habitat.geometry.coordinates).flat(2).map(p => p.join()));
  for (let i = 0; i < 40; i++) {
    const box = boxOf(habitat, 0.3), [x0, y0, x1, y1] = box;
    for (const f of [insideBox(habitat, box), outsideBox(habitat, box)]) for (const part of parts(f)) for (const ring of part.geometry.coordinates) for (const p of ring)
      assert.ok(original.has(p.join()) || p[0] === x0 || p[0] === x1 || p[1] === y0 || p[1] === y1, String(p));
  }
});

test('BX3 a box whose edge passes through a vertex is not guessed at', () => {
  const ring = habitat.geometry.type === 'Polygon' ? habitat.geometry.coordinates[0] : habitat.geometry.coordinates[0][0];
  const [x, y] = ring[Math.floor(ring.length / 3)];
  assert.equal(insideBox(habitat, [x, y - 0.001, x + 0.001, y + 0.001]), undefined);
  assert.equal(outsideBox(habitat, [x - 0.001, y - 0.001, x + 0.001, y]), undefined);
  assert.equal(insideBox(null, [0, 0, 1, 1]), null);
  assert.equal(insideBox(habitat, [1, 1, 1, 2]), undefined);
});
