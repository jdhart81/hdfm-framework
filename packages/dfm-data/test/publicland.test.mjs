// Public land: each test names the invariant it checks. Nothing here touches the network.
import test from 'node:test';
import assert from 'node:assert/strict';
import {PADUS, MANAGER_CLASSES, mapPublicLand, loadPublicLand, publicLandAccount, tileBox, FetchError} from '../src/index.mjs';

// A square of side `d` degrees with its south-west corner at (x, y).
const sq = (x, y, d) => ({type: 'Polygon', coordinates: [[[x, y], [x + d, y], [x + d, y + d], [x, y + d], [x, y]]]});
const pad = (id, geometry, p = {}) => ({type: 'Feature', geometry, properties: {OBJECTID: id, FeatClass: 'Fee', Mang_Type: 'FED', Mang_Name: 'USFS', GAP_Sts: '3', Unit_Nm: 'Example National Forest', ...p}});

test('PL1 to PL4: units keep the inventory\'s own id, manager and status; nothing is guessed', () => {
  const {units, dropped} = mapPublicLand([
    pad(1, sq(0, 0, 0.1)),
    pad(2, sq(0, 0, 0.1), {FeatClass: 'Designation', Des_Tp: 'WA', GAP_Sts: '1', Unit_Nm: 'Example Wilderness'}),
    pad(3, sq(0.2, 0, 0.1), {Mang_Type: 'STAT', Mang_Name: 'SFW', GAP_Sts: '2'}),
    pad(4, sq(0.4, 0, 0.1), {Mang_Type: 'ZZZ', Mang_Name: 'NEWCODE', GAP_Sts: ''}),
    pad(5, sq(0, 0, 0.5), {FeatClass: 'Proclamation'}),
    pad(6, {type: 'Point', coordinates: [0, 0]}),
    pad(null, sq(0, 0, 0.1)),
    pad(1, sq(0, 0, 0.1)),
    pad(7, sq(0, 0, 0.1), {FeatClass: 'Something new'}),
    pad(8, sq(0.6, 0, 0.1), {Mang_Type: 'UNK', Mang_Name: 'UNK', Des_Tp: 'SP', GAP_Sts: '1', Unit_Nm: 'Example State Park'}),
    pad(9, sq(0.8, 0, 0.1), {Mang_Type: 'UNK', Mang_Name: 'UNK', Des_Tp: 'LOTH'}),
  ]);
  assert.deepEqual(units.map(u => u.properties.dfm_id), ['padus-1', 'padus-2', 'padus-3', 'padus-4', 'padus-8', 'padus-9']);
  assert.deepEqual(units.map(u => u.properties.manager_class), ['federal', 'federal', 'state', 'unknown', 'state', 'local']);                 // PL2
  assert.deepEqual(units.map(u => u.properties.manager_class_from), ['manager type', 'manager type', 'manager type', null, 'designation type', 'designation type']);
  assert.equal(units[4].properties.manager, 'State land, agency not recorded');
  assert.deepEqual(units.map(u => u.properties.manager), ['U.S. Forest Service', 'U.S. Forest Service', 'State fish and wildlife agency', 'NEWCODE', 'State land, agency not recorded', 'Local government land, body not recorded']);
  assert.deepEqual(units.map(u => u.properties.gap_status), [3, 1, 2, null, 1, 3]);                                                 // PL4
  assert.equal(units[1].properties.designation, 'WA');
  assert.equal(units[0].properties.source_id, 1);                                                                             // PL1
  assert.deepEqual(dropped, {'planning boundary, not land (PL3)': 1, 'no area geometry': 1, 'no id': 1, 'duplicate id': 1, 'feature class not read': 1});
  assert.ok(MANAGER_CLASSES.includes('federal') && MANAGER_CLASSES.includes('state'));
});

test('PL5: ground is counted once, fee names the manager, and the strictest status wins', () => {
  // Landscape: a 0.1 degree square at the equator, about 11.1 km on a side.
  const landscape = sq(0, 0, 0.1);
  const {units} = mapPublicLand([
    pad(1, sq(0, 0, 0.05)),                                                                       // federal fee over the south-west quarter, GAP 3
    pad(2, sq(0, 0, 0.05), {FeatClass: 'Designation', Des_Tp: 'WA', GAP_Sts: '1'}),               // wilderness over the same quarter
    pad(3, sq(0.05, 0, 0.05), {Mang_Type: 'STAT', Mang_Name: 'SPR', GAP_Sts: '2'}),               // state fee over the south-east quarter
    pad(4, sq(0, 0.05, 0.05), {FeatClass: 'Easement', Mang_Type: 'NGO', Mang_Name: 'NGO', GAP_Sts: ''}),   // easement over the north-west quarter
    pad(5, sq(5, 5, 0.05)),                                                                       // far away
  ]);
  const a = publicLandAccount({units, landscape, plan: sq(0, 0, 0.1 * 0.5), spacingM: 100});
  const total = a.landscape.areaHa, q = total / 4, near = (v, t) => Math.abs(v - t) / t < 0.02;
  assert.ok(near(total, 111.32 * 111.32), `landscape ${total} ha`);
  const cls = Object.fromEntries(a.landscape.byClass.map(r => [r.class, r.ha]));
  assert.ok(near(cls.federal, q) && near(cls.state, q) && near(cls['private under easement'], q));
  assert.equal(a.landscape.byClass.reduce((s, r) => s + r.ha, 0) + a.landscape.notListedHa, total > 0 ? Math.round((a.points * a.haPerPoint) * 10) / 10 : 0);   // every point once
  assert.ok(near(a.landscape.notListedHa, q));
  assert.ok(near(a.landscape.byGapStatus[1], q) && a.landscape.byGapStatus[3] === 0, 'wilderness status overrides the fee unit\'s');
  assert.ok(near(a.landscape.byGapStatus[2], q) && near(a.landscape.byGapStatus.none, q));
  assert.ok(near(a.landscape.managedForBiodiversityHa, 2 * q) && near(a.landscape.wildernessHa, q));
  assert.ok(a.landscape.byManager.some(m => m.manager === 'private under easement: easement held by a private conservation body'));
  assert.ok(near(a.plan.areaHa, q) && near(a.plan.byClass[0].ha, q) && a.plan.byClass[0].class === 'federal' && a.plan.byClass.length === 1);
  assert.equal(a.unitsRead, 4);
  assert.throws(() => publicLandAccount({units, landscape}), /spacingM/);
  assert.throws(() => publicLandAccount({units, landscape: null, spacingM: 100}), /GeoJSON area/);
  assert.throws(() => publicLandAccount({units, landscape: sq(0, 0, 5), spacingM: 10}), /wider spacing/);
  // a single parcel reads the same way at a finer spacing
  const parcel = publicLandAccount({units, landscape: sq(0.049, 0.01, 0.002), spacingM: 10});
  assert.deepEqual(parcel.landscape.byClass.map(r => r.class).sort(), ['federal', 'state']);
  // a hole in a unit is not that unit's ground
  const holed = {type: 'Polygon', coordinates: [sq(0, 0, 0.1).coordinates[0], sq(0.04, 0.04, 0.02).coordinates[0]]};
  const h = publicLandAccount({units: mapPublicLand([pad(9, holed)]).units, landscape, spacingM: 100});
  assert.ok(Math.abs(h.landscape.notListedHa - total * 0.04) / (total * 0.04) < 0.1, `hole ${h.landscape.notListedHa} ha`);
});

test('PL6, PL7: a large box is fetched in tiles, each unit kept once, with a source record', async () => {
  assert.equal(tileBox([-73, 44, -72.76, 44.27]).length, 1);
  assert.equal(tileBox([-115, 47, -113.8, 48.2]).length, 9);
  assert.throws(() => tileBox([-125, 25, -66, 50]), FetchError);
  assert.throws(() => tileBox([1, 1, 1, 2]), FetchError);
  const rows = [
    {attributes: {OBJECTID: 11, FeatClass: 'Fee', Mang_Type: 'FED', Mang_Name: 'USFS', GAP_Sts: '3'}, geometry: {rings: sq(-114.6, 47.4, 0.3).coordinates.map(r => [...r].reverse())}, box: [-114.6, 47.4, -114.3, 47.7]},
    {attributes: {OBJECTID: 12, FeatClass: 'Proclamation', Mang_Type: 'FED', Mang_Name: 'USFS'}, geometry: {rings: sq(-114.9, 47.1, 1).coordinates.map(r => [...r].reverse())}, box: [-114.9, 47.1, -113.9, 48.1]},
  ];
  const calls = [];
  const fake = async url => {
    const u = new URL(url); calls.push(u);
    if (!u.pathname.endsWith('/query')) return {ok: true, json: async () => ({maxRecordCount: 2000})};
    const [w, s, e, n] = u.searchParams.get('geometry').split(',').map(Number);
    return {ok: true, json: async () => ({features: rows.filter(r => !(r.box[2] < w || r.box[0] > e || r.box[3] < s || r.box[1] > n)).map(({attributes, geometry}) => ({attributes, geometry}))})};
  };
  const {units, sources} = await loadPublicLand({bbox: [-115, 47, -113.8, 48.2], fetch: fake, today: '2026-12-26'});
  assert.deepEqual(units.map(u => u.properties.dfm_id), ['padus-11']);          // the fee unit spans four tiles and arrives once; the boundary is dropped
  assert.equal(sources.publicLand.tiles, 9);
  assert.equal(sources.publicLand.read, 2);
  assert.equal(sources.publicLand.kept, 1);
  assert.equal(sources.publicLand.fetched, '2026-12-26');
  assert.equal(sources.publicLand.url, PADUS.url);
  assert.match(sources.publicLand.publisher, /Geological Survey/);
  assert.ok(calls.every(u => u.href.startsWith(PADUS.url)));
});
