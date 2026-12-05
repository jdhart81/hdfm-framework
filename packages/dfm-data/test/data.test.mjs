// Loaders: each test names the invariant it checks. No test touches the network: a small fake
// service stands in for ArcGIS, including the behaviours that bite (row limits, per-query row numbers).
import test from 'node:test';
import assert from 'node:assert/strict';
import {fetchLayer, esriToGeoJSON, checkBox, FetchError, MAX_BOX_DEG, VERMONT, STRUCTURE_LAYERS, AOP_SCREEN, mapStreams, mapRoads, mapStructures, mapTransportStructures,
  mapSmallCulverts, mergeStructures, assessmentDate, inspectionMonth, sourceLine, loadVermont} from '../src/index.mjs';
import {CROSSING_STATUS} from '../../dfm-core/src/index.mjs';

const URL0 = 'https://example.test/arcgis/rest/services/Layer/FeatureServer/0';
const BOX = [-72.9, 44.8, -72.7, 44.95];

/** A fake layer: rows = [{attributes, geometry, at: [lon, lat]}]. Row numbers restart on every query, as on some real services. */
function service(layers, {limit = 1000, calls = []} = {}) {
  return async url => {
    const u = new URL(url);
    calls.push(u);
    const base = `${u.origin}${u.pathname}`.replace(/\/query$/, '');
    const rows = layers[base];
    if (!rows) return {ok: false, status: 404, json: async () => ({})};
    if (!u.pathname.endsWith('/query')) return {ok: true, json: async () => ({maxRecordCount: limit})};
    const [w, s, e, n] = u.searchParams.get('geometry').split(',').map(Number);
    const hit = rows.filter(r => r.at[0] >= w && r.at[0] <= e && r.at[1] >= s && r.at[1] <= n);
    const page = hit.slice(0, limit).map((r, i) => ({attributes: {...r.attributes, ROWNUM: i + 1}, geometry: r.geometry}));
    return {ok: true, json: async () => ({features: page, exceededTransferLimit: hit.length > limit})};
  };
}
const point = (id, lon, lat, extra = {}) => ({attributes: {ID: id, ...extra}, geometry: {x: lon, y: lat}, at: [lon, lat]});

test('DL1: the box is bounded and checked before any request', async () => {
  const calls = [];
  const f = service({[URL0]: []}, {calls});
  for (const bad of [[-73, 44, -72, 44.2], [-72.9, 44.8, -72.9, 44.9], [1, 2, 3], ['a', 0, 1, 1], [-72.7, 44.8, -72.9, 44.95]])
    await assert.rejects(fetchLayer({url: URL0, bbox: bad, key: 'ID', fetch: f}), FetchError);
  await assert.rejects(fetchLayer({url: 'http://example.test/x/0', bbox: BOX, key: 'ID', fetch: f}), /https layer URL/);
  await assert.rejects(fetchLayer({url: URL0, bbox: BOX, fetch: f}), /stable id field/);
  assert.equal(calls.length, 0);
  assert.deepEqual(checkBox([0, 0, MAX_BOX_DEG, MAX_BOX_DEG]), [0, 0, MAX_BOX_DEG, MAX_BOX_DEG]);
});

test('DL2: a cut answer is split and asked again; every feature arrives exactly once', async () => {
  const rows = [];
  for (let i = 0; i < 137; i++) rows.push(point(`s${String(i).padStart(3, '0')}`, -72.9 + 0.2 * ((i * 37) % 137) / 137, 44.8 + 0.15 * ((i * 59) % 137) / 137));
  const calls = [];
  const got = await fetchLayer({url: URL0, bbox: BOX, key: 'ID', fetch: service({[URL0]: rows}, {limit: 25, calls})});
  assert.equal(got.length, 137);
  assert.deepEqual(got.map(f => f.properties.ID), rows.map(r => r.attributes.ID).sort());
  assert.ok(calls.length > 6);                                  // it had to split
  assert.ok(calls.every(u => u.href.startsWith(URL0)));         // DL4: nowhere else
  // a feature on the dividing line is in two parts' answers but kept once
  const edge = [point('mid', -72.8, 44.875), ...Array.from({length: 30}, (_, i) => point(`p${i}`, -72.89 + i * 0.006, 44.81 + i * 0.004))];
  const once = await fetchLayer({url: URL0, bbox: BOX, key: 'ID', fetch: service({[URL0]: edge}, {limit: 10})});
  assert.equal(once.filter(f => f.properties.ID === 'mid').length, 1);
  assert.equal(once.length, 31);
  // a pile too dense to split apart is an error, not a short layer
  const pile = Array.from({length: 40}, (_, i) => point(`q${i}`, -72.8, 44.9));
  await assert.rejects(fetchLayer({url: URL0, bbox: BOX, key: 'ID', fetch: service({[URL0]: pile}, {limit: 10})}), /still more than 10/);
  await assert.rejects(fetchLayer({url: 'https://example.test/none/FeatureServer/0', bbox: BOX, key: 'ID', fetch: service({})}), /answered 404/);
  const broken = async () => ({ok: true, json: async () => ({error: {message: 'Failed to execute query.'}})});
  await assert.rejects(fetchLayer({url: URL0, bbox: BOX, key: 'ID', fetch: broken}), /Failed to execute query/);
});

test('DL3: geometry is carried over unchanged', () => {
  assert.deepEqual(esriToGeoJSON({x: -72.8, y: 44.9}), {type: 'Point', coordinates: [-72.8, 44.9]});
  assert.deepEqual(esriToGeoJSON({paths: [[[0, 0], [1, 1], [2, 1]]]}), {type: 'LineString', coordinates: [[0, 0], [1, 1], [2, 1]]});
  assert.deepEqual(esriToGeoJSON({paths: [[[0, 0], [1, 1]], [[5, 5], [6, 6]]]}).type, 'MultiLineString');
  const outer = [[0, 0], [0, 10], [10, 10], [10, 0], [0, 0]], hole = [[2, 2], [4, 2], [4, 4], [2, 4], [2, 2]];   // clockwise outer, counter-clockwise hole
  assert.deepEqual(esriToGeoJSON({rings: [outer, hole]}), {type: 'Polygon', coordinates: [outer, hole]});
  const second = [[20, 0], [20, 5], [25, 5], [25, 0], [20, 0]];
  const multi = esriToGeoJSON({rings: [outer, second, hole]});
  assert.equal(multi.type, 'MultiPolygon');
  assert.deepEqual(multi.coordinates, [[outer, hole], [second]]);
  for (const empty of [null, {}, {paths: [[[0, 0]]]}, {rings: [[[0, 0], [1, 1]]]}, {x: NaN, y: 1}]) assert.equal(esriToGeoJSON(empty), null);
});

const esriLine = coords => ({type: 'LineString', coordinates: coords});
const feat = (geometry, properties) => ({type: 'Feature', geometry, properties});

test('VT1, VT4, VT5: streams and roads get stable ids; ditches and broken rows are dropped and counted', () => {
  const g = esriLine([[-72.8, 44.9], [-72.79, 44.9]]);
  const s = mapStreams([
    feat(g, {COMID: 105, GNIS_NAME: ' Trout Brook ', FTYPE: 'StreamRiver', STREAM_ORDER: 2}),
    feat(g, {COMID: 101, GNIS_NAME: ' ', FTYPE: 'ArtificialPath', STREAM_ORDER: 0}),
    feat(g, {COMID: 300, FTYPE: 'CanalDitch', STREAM_ORDER: 1}), feat(g, {COMID: 301, FTYPE: 'Pipeline'}),
    feat(g, {FTYPE: 'StreamRiver'}), feat(null, {COMID: 9, FTYPE: 'StreamRiver'}), feat(g, {COMID: 105, FTYPE: 'StreamRiver'}),
  ]);
  assert.deepEqual(s.features.map(f => f.properties.dfm_id), ['vhd-101', 'vhd-105']);
  assert.deepEqual(s.features[1].properties, {dfm_id: 'vhd-105', comid: 105, name: 'Trout Brook', ftype: 'StreamRiver', stream_order: 2});
  assert.equal('stream_order' in s.features[0].properties, false);
  assert.deepEqual(s.dropped, {'not a natural channel': 2, 'no id': 1, 'no line geometry': 1, 'duplicate id': 1});
  const r = mapRoads([feat(g, {SEGMENTID: 7, PRIMARYNAME: 'MILL RD', RoadClass: 'Local', AOTCLASS: 3}), feat(g, {PRIMARYNAME: 'X'}), feat({type: 'Point', coordinates: [0, 0]}, {SEGMENTID: 8})]);
  assert.deepEqual(r.features.map(f => f.properties), [{dfm_id: 'rcl-7', segment_id: 7, name: 'MILL RD', road_class: 'Local', aot_class: 3}]);
  assert.deepEqual(r.dropped, {'no id': 1, 'no line geometry': 1});
});

test('VT2, VT3: structure evidence is never upgraded', () => {
  const at = {type: 'Point', coordinates: [-72.8, 44.9]};
  const row = (id, type, screen, date) => feat(at, {SgaID: id, STRUCTURETYPE: type, AOPCOURSESCREEN: screen, ASSESSMENTDate: date});
  const cases = [
    ['a', 'Culvert', 'Green', '07-17-2008', 'culvert', 'full', '2008-07-17'],
    ['b', 'Culvert', 'Gray', '7/3/2012', 'culvert', 'partial', '2012-07-03'],
    ['c', 'Culvert', 'Orange', '2015-06-30', 'culvert', 'none', '2015-06-30'],
    ['d', 'Culvert', 'Red', null, 'culvert', 'none', undefined],
    ['e', 'Culvert', 'Missing Data', '07-17-2008', 'culvert', 'unknown', '2008-07-17'],
    ['f', 'Arch', 'Missing Data', '', 'culvert', 'unknown', undefined],
    ['g', 'Arch', 'Green', '13-45-2008', 'culvert', 'full', undefined],
    ['h', 'Bridge', 'Missing Data', '09-08-2005', 'bridge', undefined, '2005-09-08'],
    ['i', 'Bridge', 'Red', '09-08-2005', 'bridge', 'none', '2005-09-08'],
  ];
  const m = mapStructures(cases.map(([id, type, screen, date]) => row(id, type, screen, date)), 'Test source');
  for (const [i, [id, , , , kind, rating, assessed]] of cases.entries()) {
    const p = m.features[i].properties;
    assert.deepEqual([p.dfm_id, p.kind, p.passage_rating, p.assessed_on, p.source], [`vt-${id}`, kind, rating, assessed, 'Test source'], id);
  }
  assert.deepEqual(AOP_SCREEN, {green: 'full', gray: 'partial', grey: 'partial', orange: 'none', red: 'none'});
  const bad = mapStructures([row('', 'Culvert', 'Green', null), row('z', 'Ford', 'Green', null), feat(esriLine([[0, 0], [1, 1]]), {SgaID: 'y', STRUCTURETYPE: 'Bridge'})], 's');
  assert.deepEqual([bad.features.length, bad.dropped], [0, {'no id': 1, 'unknown structure type': 1, 'no point geometry': 1}]);
  for (const [v, want] of [['07-17-2008', '2008-07-17'], ['2/29/2012', '2012-02-29'], ['2/30/2012', null], ['2008', null], ['', null], [null, null], [1215993600000, '2008-07-14'], ['01-01-1800', null]])
    assert.equal(assessmentDate(v), want, String(v));
});

test('VT7: transportation records say a structure exists, not how well it passes', () => {
  const at = {type: 'Point', coordinates: [-72.8, 44.9]};
  const t = mapTransportStructures([
    feat(at, {BID01_BrNum: 'B1', A800_BrTyp: 'ROLLED BEAM', N43B_TypofDesignConstMain: '2 - Stringer/Multi-beam or girder', N90_InspDateMMyyyy: '072025'}),
    feat(at, {BID01_BrNum: 'C1', A800_BrTyp: 'CGMPP', N43B_TypofDesignConstMain: '19 - Culvert', N90_InspDateMMyyyy: '132022'}),
    feat(at, {BID01_BrNum: 'X1', N43B_TypofDesignConstMain: null}), feat(at, {N43B_TypofDesignConstMain: '1 - Slab'}),
  ], 'T');
  assert.deepEqual(t.features.map(f => [f.properties.dfm_id, f.properties.kind, f.properties.passage_rating, f.properties.assessed_on]),
    [['vt-B1', 'bridge', undefined, '2025-07'], ['vt-C1', 'culvert', 'unknown', undefined]]);
  assert.deepEqual(t.dropped, {'no design type': 1, 'no id': 1});
  const line = {type: 'LineString', coordinates: [[-72.8, 44.9], [-72.7998, 44.9002]]};
  const c = mapSmallCulverts([feat(line, {PID: 5, MATERIAL: 'CMP', INSPECTION_DATE: 1215993600000}), feat(line, {PID: 6, RETIRE_DATE: 1215993600000}), feat(at, {PID: 7})], 'C');
  assert.equal(c.features.length, 1);
  const p = c.features[0];
  assert.deepEqual([p.properties.dfm_id, p.properties.kind, p.properties.passage_rating, p.properties.assessed_on], ['sci-5', 'culvert', 'unknown', '2008-07-14']);
  assert.ok(Math.abs(p.geometry.coordinates[0] + 72.7999) < 1e-9 && Math.abs(p.geometry.coordinates[1] - 44.9001) < 1e-9);   // the line's midpoint
  assert.deepEqual(c.dropped, {retired: 1, 'no line geometry': 1});
  for (const [v, want] of [['072025', '2025-07'], ['132022', null], ['2025', null], [null, null], ['001999', null]]) assert.equal(inspectionMonth(v), want, String(v));
});

test('VT8: a structure in two inventories is one record, and the assessment stands', () => {
  const at = {type: 'Point', coordinates: [-72.8, 44.9]};
  const assessed = mapStructures([feat(at, {SgaID: 'N1', STRUCTURETYPE: 'Culvert', AOPCOURSESCREEN: 'Red', ASSESSMENTDate: '07-17-2008'}),
    feat(at, {SgaID: 'N2', STRUCTURETYPE: 'Bridge', AOPCOURSESCREEN: 'Missing Data', ASSESSMENTDate: ''})], 'Assessed');
  const transport = mapTransportStructures([feat(at, {BID01_BrNum: 'N1', N43B_TypofDesignConstMain: '2 - Stringer/Multi-beam or girder', N90_InspDateMMyyyy: '072025'}),
    feat(at, {BID01_BrNum: 'N2', N43B_TypofDesignConstMain: '1 - Slab', N90_InspDateMMyyyy: '062024'}),
    feat(at, {BID01_BrNum: 'N3', N43B_TypofDesignConstMain: '19 - Culvert', N90_InspDateMMyyyy: '062024'})], 'Transport');
  const m = mergeStructures([assessed.features, transport.features]);
  assert.equal(m.merged, 2);
  assert.deepEqual(m.features.map(f => f.properties.dfm_id), ['vt-N1', 'vt-N2', 'vt-N3']);
  const [n1, n2, n3] = m.features.map(f => f.properties);
  assert.deepEqual([n1.kind, n1.passage_rating, n1.assessed_on, n1.source], ['culvert', 'none', '2025-07', 'Assessed; Transport']);   // the Red screen is not softened
  assert.deepEqual([n2.kind, n2.passage_rating, n2.assessed_on], ['bridge', undefined, '2024-06']);
  assert.deepEqual([n3.kind, n3.source], ['culvert', 'Transport']);
  assert.deepEqual(STRUCTURE_LAYERS, ['structures', 'transportStructures', 'smallCulverts']);
});

test('VT6: every Vermont layer names its publisher, title, https URL and stable key', () => {
  for (const [k, layer] of Object.entries(VERMONT)) {
    assert.match(layer.url, /^https:\/\/.+\/\d+$/, k);
    assert.ok(layer.publisher && layer.title && layer.key && layer.fields.includes(layer.key), k);
    assert.equal(sourceLine(layer, '2026-12-04'), `${layer.publisher}, ${layer.title}, fetched 2026-12-04 from ${layer.url}`);
  }
});

test('LD1, LD2: a box becomes layers, a sources record and crossings from the engine', async () => {
  // One stream running east along 44.9, one road running north along -72.8: they cross at (-72.8, 44.9).
  const line = (coords, at) => ({paths: [coords], at});
  const layers = {
    [VERMONT.streams.url]: [{attributes: {COMID: 1, FTYPE: 'StreamRiver', STREAM_ORDER: 1, GNIS_NAME: 'Brook'}, geometry: line([[-72.85, 44.9], [-72.75, 44.9]]), at: [-72.8, 44.9]},
      {attributes: {COMID: 2, FTYPE: 'CanalDitch'}, geometry: line([[-72.85, 44.85], [-72.75, 44.85]]), at: [-72.8, 44.85]}],
    [VERMONT.roads.url]: [{attributes: {SEGMENTID: 10, PRIMARYNAME: 'HILL RD', RoadClass: 'Local'}, geometry: line([[-72.8, 44.82], [-72.8, 44.94]]), at: [-72.8, 44.9]}],
    [VERMONT.structures.url]: [{attributes: {SgaID: 'S1', STRUCTURETYPE: 'Bridge', AOPCOURSESCREEN: 'Missing Data', ASSESSMENTDate: '07-17-2008'}, geometry: {x: -72.80005, y: 44.90003}, at: [-72.80005, 44.90003]},
      {attributes: {SgaID: 'S2', STRUCTURETYPE: 'Culvert', AOPCOURSESCREEN: 'Red', ASSESSMENTDate: '07-17-2008'}, geometry: {x: -72.78, y: 44.93}, at: [-72.78, 44.93]}],
    [VERMONT.transportStructures.url]: [], [VERMONT.smallCulverts.url]: [],
  };
  const r = await loadVermont({bbox: BOX, fetch: service(layers), today: '2026-12-04'});
  assert.deepEqual([r.streams.length, r.roads.length, r.structures.length], [1, 1, 2]);
  assert.deepEqual(Object.keys(r.sources).sort(), ['roads', 'smallCulverts', 'streams', 'structures', 'structuresMerged', 'transportStructures']);
  assert.deepEqual(r.sources.streams.dropped, {'not a natural channel': 1});
  assert.deepEqual([r.sources.streams.received, r.sources.streams.kept, r.sources.structures.fetched_on], [2, 1, '2026-12-04']);
  assert.equal(r.crossings.status, 'ok');
  assert.equal(r.crossings.crossings.length, 1);
  const c = r.crossings.crossings[0].properties;
  assert.deepEqual([c.passage, c.stream_id, c.road_id, c.structure_id], ['verified', 'vhd-1', 'rcl-10', 'vt-S1']);
  assert.ok(CROSSING_STATUS.includes(c.passage));
  assert.ok(c.source.includes('Vermont Agency of Natural Resources') && c.source.includes('2026-12-04'));
  assert.deepEqual(r.crossings.summary.structuresUnmatched, ['vt-S2']);
  // with the bridge gone the same crossing is no passage: the loader adds no rule of its own
  const bare = await loadVermont({bbox: BOX, fetch: service({...layers, [VERMONT.structures.url]: []}), today: '2026-12-04'});
  assert.equal(bare.crossings.crossings[0].properties.passage, 'none');
  const lenient = await loadVermont({bbox: BOX, fetch: service({...layers, [VERMONT.structures.url]: []}), today: '2026-12-04', unmatched: 'assumed'});
  assert.equal(lenient.crossings.crossings[0].properties.passage, 'assumed');
  const empty = await loadVermont({bbox: BOX, fetch: service({[VERMONT.streams.url]: [], [VERMONT.roads.url]: [], [VERMONT.structures.url]: [], [VERMONT.transportStructures.url]: [], [VERMONT.smallCulverts.url]: []}), today: '2026-12-04'});
  assert.equal(empty.crossings.status, 'incomplete');
});

test('LD3: the package writes nothing on import and holds no data files', async () => {
  const {readdir, readFile} = await import('node:fs/promises');
  const here = new URL('..', import.meta.url);
  const files = (await readdir(here, {recursive: true})).filter(f => !f.includes('node_modules'));
  assert.deepEqual(files.filter(f => /\.(geojson|gpkg|shp|tif|csv)$/i.test(f)), []);
  for (const f of ['src/arcgis.mjs', 'src/vermont.mjs', 'src/load.mjs'])
    assert.ok(!/from 'node:fs|writeFile/.test(await readFile(new URL(f, here), 'utf8')), f);
});
