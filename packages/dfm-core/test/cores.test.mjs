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

// ---- coreJoins (CJ1 to CJ4)
import {coreJoins, CORE_JOINS_VERSION} from '../src/index.mjs';
const withWidth = {...backbone, params: {...params, connectorWidthM: 80, connectorWidthSource: 'fixture link width'}};
const lane = kind => ({type: 'Feature', properties: {dfm_id: 'lane', ...(kind ? {barrier: kind} : {})}, geometry: {type: 'LineString', coordinates: [at(600, 0), at(600, 800)]}});
const xs = f => f.geometry.coordinates.map(([lon]) => Math.round(lon / M));

test('CJ2, CJ3 by hand: every gap within reach is listed, and links are proposed only where they join two groups', () => {
  // west and east are 200 m apart (x = 500 to 700). east's corner (900,500) is 100 m from
  // far's corner (1000,500). west and far are 500 m apart: out of reach at 400 m.
  const r = coreJoins({...withWidth, cores: [west, east, far]}, {maxLinkM: 400});
  assert.equal(r.status, 'ok', r.reasons.join(' '));
  assert.equal(r.engine, CORE_JOINS_VERSION);
  assert.deepEqual(r.gaps, [
    {cores: ['east', 'far'], gapM: 100, joinedByLines: 0, state: 'proposed', link: 'core-join-1'},
    {cores: ['east', 'west'], gapM: 200, joinedByLines: 0, state: 'proposed', link: 'core-join-2'},
  ]);
  // The narrowest first. Three cores apart become one group with 300 m of links.
  assert.deepEqual(r.summary, {cores: 3, pairsWithinReach: 2, adjoining: 0, groupsByBackbone: 3, groupsBefore: 3, largestBefore: 1, groupsAfter: 1, largestAfter: 3, proposed: 2, linkKm: 0.3});
  assert.deepEqual(r.links.map(xs), [[900, 1000], [700, 500]]);
  assert.deepEqual(r.links[0].properties, {dfm_id: 'core-join-1', kind: 'valley', width_m: 80, width_source: 'fixture link width', proposed_by: CORE_JOINS_VERSION, from: 'east', to: 'far'});
  assert.deepEqual(r.account, coreAccount({...withWidth, cores: [west, east, far]}).summary);
  // CJ4: the links are connectors landscapePlan takes.
  assert.equal(landscapePlan({...withWidth, connectors: r.links}).status, 'ok');
  // With `south` along the trunk the backbone already joins west, south and east (CJ1): the
  // 200 m gap is listed but no link is proposed across it; only far is joined in.
  const s = coreJoins({...withWidth, cores: [west, east, far, south]}, {maxLinkM: 400});
  assert.deepEqual(s.gaps.map(g => [g.cores.join('~'), g.gapM, g.joinedByLines, g.state]), [
    ['east~far', 100, 0, 'proposed'], ['east~south', 60, 1, 'joined by the backbone'], ['east~west', 200, 0, 'already one group'], ['south~west', 60, 1, 'joined by the backbone'],
  ]);
  assert.deepEqual({by: s.summary.groupsByBackbone, after: s.summary.groupsAfter, largest: s.summary.largestAfter, proposed: s.summary.proposed}, {by: 2, after: 1, largest: 4, proposed: 1});
  // Out of reach stays apart, and the result says so.
  const short = coreJoins({...withWidth, cores: [west, east, far]}, {maxLinkM: 150});
  assert.deepEqual({after: short.summary.groupsAfter, proposed: short.summary.proposed}, {after: 2, proposed: 1});
  assert.match(short.warnings.join(' '), /2 groups of cores remain apart, 1 of them a single core: no gap of 150 m or less joins them\./);
});

test('CJ1, CJ3 cores that touch are one group; fewest barriers first; a barrier that blocks is never crossed', () => {
  // A core against west's east side adjoins it: one group, nothing to draw.
  const beside = square('beside', 500, 100, 560, 500);
  const t = coreJoins({...withWidth, cores: [west, beside]}, {maxLinkM: 400});
  assert.deepEqual(t.gaps, [{cores: ['beside', 'west'], gapM: 0, joinedByLines: 0, state: 'adjoining', link: null}]);
  assert.deepEqual({by: t.summary.groupsByBackbone, before: t.summary.groupsBefore, proposed: t.summary.proposed}, {by: 2, before: 1, proposed: 0});
  // A lane along x = 600 lies in the gap between west and east. The link across it names it.
  const r = coreJoins({...withWidth, cores: [west, east, far], barriers: [lane()]}, {maxLinkM: 400});
  assert.deepEqual(r.gaps.map(g => [g.cores.join('~'), g.crossings, g.state]), [['east~far', [], 'proposed'], ['east~west', ['lane'], 'proposed']]);
  assert.deepEqual({barriers: r.summary.barriers, linksCrossing: r.summary.linksCrossing, crossings: r.summary.crossings}, {barriers: 1, linksCrossing: 1, crossings: 1});
  // The same lane as a barrier that blocks: west stays apart, and the result says where to look.
  const shut = coreJoins({...withWidth, cores: [west, east, far], barriers: [lane('blocks')]}, {maxLinkM: 400});
  assert.deepEqual(shut.gaps.map(g => g.state), ['proposed', 'blocked']);
  assert.equal(shut.summary.groupsAfter, 2);
  assert.match(shut.warnings.join(' '), /1 gap between cores in different groups is crossed at the narrowest place by a barrier that blocks \(east and west\)\. Only the narrowest place was tried/);
  // Refusals and plain words.
  assert.match(coreJoins({...backbone, cores: [west, east]}).reasons[0], /Give the width of a link/);
  assert.match(coreJoins({...withWidth, cores: [west, east]}, {maxLinkM: 0}).reasons[0], /maxLinkM must be a length from 1 to 10,000 m/);
  assert.match(coreJoins(withWidth).reasons[0], /Give at least one core/);
  assert.match(r.limitations.join(' '), /the best crossing may be elsewhere along the same boundary/);
  assert.deepEqual(coreJoins({...withWidth, cores: [far, east, west], barriers: [lane()]}, {maxLinkM: 400}).gaps, r.gaps);
});

// ---- crossingPlaces (CP1 to CP4)
import {crossingPlaces, CROSSING_PLACES_VERSION} from '../src/index.mjs';
const poly = (id, ...pts) => ({type: 'Feature', properties: {dfm_id: id}, geometry: {type: 'Polygon', coordinates: [[...pts, pts[0]].map(p => at(...p))]}});
const mAt = ([lon, lat]) => [Math.round(lon / M), Math.round(lat / M)];

test('CP1 to CP3 by hand: a stream place, and gap places narrowest first and spaced apart', () => {
  // Two cores face each other across a gap that runs north. `left` ends at x = 500. `right`
  // starts at x = 700 but has two teeth toward left: one reaching x = 560 at y = 400 to 440
  // (a 60 m gap) and one reaching x = 600 at y = 1000 to 1040 (a 100 m gap). Elsewhere the gap
  // is 200 m. A stream runs east along y = 700 from inside left to inside right.
  const left = square('left', 300, 0, 500, 1400);
  const right = poly('right', [700, 0], [900, 0], [900, 1400], [700, 1400], [700, 1040], [600, 1040], [600, 1000], [700, 1000], [700, 440], [560, 440], [560, 400], [700, 400]);
  const creek = stream('creek', 1, [400, 700], [450, 700], [550, 700], [650, 700], [750, 700], [800, 700]);
  const road = {type: 'Feature', properties: {dfm_id: 'valley road'}, geometry: {type: 'LineString', coordinates: [at(530, -100), at(530, 1500)]}};
  const r = crossingPlaces({streams: [creek], cores: [left, right], barriers: [road]}, {maxGapM: 150, spacingM: 200});
  assert.equal(r.status, 'ok', r.reasons.join(' '));
  assert.equal(r.engine, CROSSING_PLACES_VERSION);
  assert.equal(r.pairs.length, 1);
  assert.deepEqual(r.pairs[0].cores, ['left', 'right']);
  const places = r.pairs[0].places;
  // Every place crosses the valley road once, so the stream place comes first, then the gaps
  // narrowest first. The stream is outside both cores from its last point in left (450) to
  // its first in right (750): 300 m, the middle at x = 600.
  assert.deepEqual(places.map(p => [p.kind, p.gapM, p.crossings]), [['stream', 300, ['valley road']], ['gap', 60, ['valley road']], ['gap', 100, ['valley road']]]);
  assert.equal(places[0].line, 'creek');
  assert.deepEqual(mAt(places[0].at), [600, 700]);
  assert.equal(mAt(places[1].at)[0], 530); // between x = 500 and 560
  assert.equal(mAt(places[2].at)[0], 550); // between x = 500 and 600
  assert.deepEqual(r.summary, {cores: 2, pairs: 1, places: 3, streamPlaces: 1, gapPlaces: 2, barriers: 1, placesCrossingNothing: 0, pairsWithAPlaceCrossingNothing: 0});
  // The 200 m stretches are wider than maxGapM, so they are no place; at 250 m they would be.
  assert.ok(crossingPlaces({streams: [creek], cores: [left, right]}, {maxGapM: 250, spacingM: 200, perPair: 20}).summary.gapPlaces > 2);
  // Without barriers no crossings are reported, and a road that stops short of a place leaves it clear.
  assert.equal('crossings' in crossingPlaces({streams: [creek], cores: [left, right]}).pairs[0].places[0], false);
  const part = {...road, geometry: {type: 'LineString', coordinates: [at(530, -100), at(530, 800)]}};
  const clear = crossingPlaces({streams: [creek], cores: [left, right], barriers: [part]}, {maxGapM: 150, spacingM: 200});
  assert.deepEqual(clear.pairs[0].places.map(p => [p.kind, p.gapM, p.crossings.length]), [['gap', 100, 0], ['stream', 300, 1], ['gap', 60, 1]]);
  assert.deepEqual({nothing: clear.summary.placesCrossingNothing, pairs: clear.summary.pairsWithAPlaceCrossingNothing}, {nothing: 1, pairs: 1});
  // perPair, refusals, plain words.
  assert.equal(crossingPlaces({streams: [creek], cores: [left, right]}, {maxGapM: 150, spacingM: 200, perPair: 1}).pairs[0].places.length, 1);
  assert.match(crossingPlaces({streams: [creek], cores: [left]}).reasons[0], /Give at least two cores/);
  assert.match(crossingPlaces({streams: [creek], cores: [left, right]}, {maxGapM: 0}).reasons[0], /maxGapM must be a length from 1 to 5,000 m/);
  assert.match(r.limitations.join(' '), /Nothing is known here about the culvert or bridge, the traffic, the banks, or who owns the ground/);
  assert.deepEqual(crossingPlaces({streams: [creek], cores: [right, left], barriers: [road]}, {maxGapM: 150, spacingM: 200}).pairs, r.pairs);
});

test('CL1 with a landscape, cores are read only inside it', () => {
  // far lies at x = 1000 to 1200. A landscape that ends at x = 950 leaves it out: the 100 m gap
  // from east to far is no longer reported, and nothing is proposed toward ground the data does not cover.
  const inside = {...withWidth, landscape: square('landscape', -200, -300, 950, 900)};
  const r = coreJoins({...inside, cores: [west, east, far]}, {maxLinkM: 400});
  assert.equal(r.status, 'ok', r.reasons.join(' '));
  assert.deepEqual(r.gaps.map(g => g.cores.join('~')), ['east~west']);
  assert.equal(r.summary.cores, 2);
  // A core cut by the landscape's edge is read up to the edge: east ends at x = 800 here, so it
  // is still 200 m from west, and still listed.
  const cut = coreJoins({...withWidth, landscape: square('landscape', -200, -300, 800, 900), cores: [west, east]}, {maxLinkM: 400});
  assert.deepEqual(cut.gaps.map(g => [g.cores.join('~'), g.gapM]), [['east~west', 200]]);
  const left = square('left', 300, 0, 500, 1400), right = square('right', 560, 0, 900, 1400);
  const all = crossingPlaces({streams: [], cores: [left, right]}, {maxGapM: 150, spacingM: 200, perPair: 20});
  const some = crossingPlaces({streams: [], cores: [left, right], landscape: square('landscape', 0, 0, 1000, 500)}, {maxGapM: 150, spacingM: 200, perPair: 20});
  assert.ok(all.pairs[0].places.length >= some.pairs[0].places.length && some.pairs[0].places.length >= 1);
  assert.ok(some.pairs[0].places.every(p => p.at[1] / M <= 501), JSON.stringify(some.pairs[0].places));
  assert.match(coreJoins({...withWidth, landscape: square('landscape', 5000, 5000, 6000, 6000), cores: [west, east]}).status, /incomplete/);
});
