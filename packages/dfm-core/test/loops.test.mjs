// placeLoops: invariants LP1 to LP6 (src/loops.mjs), on the fictional watershed.
import test from 'node:test';
import assert from 'node:assert/strict';
import {placeLoops, spineNetwork, LOOPS_VERSION} from '../src/index.mjs';
import {watershed} from '../fixtures/watershed.mjs';

const base = () => watershed({crossingE: 'verified', treatments: []});
const input = base();
const result = placeLoops(input);

test('LP1: every proposal is verified by the network analysis, and the after figures are that analysis\'s own', () => {
  assert.equal(result.status, 'ok');
  assert.equal(result.engine, LOOPS_VERSION);
  assert.deepEqual([result.before.robustPairs, result.before.singlePointsOfFailure], [1, 3]);
  assert.equal(result.proposals.length, 3);
  assert.deepEqual(result.dropped, []);
  assert.ok(result.proposals.every(p => p.nowRobust.length === p.robustPairsGained && (p.robustPairsGained > 0 || p.separationsRemoved > 0)));
  assert.deepEqual([result.before.separations, result.after.separations], [10, 0]);
  const check = spineNetwork({...input, connectors: [...input.connectors, ...result.proposals.map(p => p.feature)]});
  assert.equal(check.summary.robustPairs, result.after.robustPairs);
  assert.equal(check.singlePointsOfFailure.length, result.after.singlePointsOfFailure);
  assert.deepEqual([result.after.robustPairs, result.after.totalPairs, result.after.rho2, result.unresolved.length], [6, 6, 1, 0]);
  assert.equal(result.before.robustPairs + result.proposals.reduce((t, p) => t + p.robustPairsGained, 0), result.after.robustPairs);
  assert.ok(result.trials >= result.proposals.length && result.trials <= result.parameters.maxTrials);
});

test('LP2, LP3: the input is untouched; generated links are straight, planned and marked proposed', () => {
  assert.deepEqual(input, base());
  for (const p of result.proposals) {
    assert.equal(p.source, 'generated');
    assert.deepEqual([p.feature.properties.kind, p.feature.properties.proposed, p.feature.properties.proposed_by], ['planned', true, LOOPS_VERSION]);
    assert.match(p.feature.properties.dfm_id, /^loop-\d+$/);
    assert.equal(p.feature.geometry.coordinates.length, 2);
    assert.ok(p.lengthM >= 10);
  }
  assert.deepEqual(result.proposals.map(p => p.feature.properties.dfm_id), ['loop-1', 'loop-2', 'loop-3']);
  assert.ok(result.limitations.some(l => /straight line/.test(l) && /walk it/.test(l)));
  assert.ok(!/committed|guarantee/i.test(JSON.stringify(result)));
});

test('LP4: parcels crossed are listed with their consent; coveredOnly keeps every proposal on covered ground', () => {
  const p = result.proposals.find(x => x.needsConsent.length);
  assert.ok(p, 'at least one default proposal crosses land without covering consent');
  for (const q of result.proposals) assert.deepEqual(q.needsConsent, q.crosses.filter(c => c.consent !== 'covered').map(c => c.parcel));
  const covered = placeLoops(input, {coveredOnly: true});
  assert.equal(covered.status, 'ok');
  assert.ok(covered.proposals.every(q => q.needsConsent.length === 0 && q.crosses.length > 0));
  assert.ok(covered.after.robustPairs <= result.after.robustPairs);
  if (covered.unresolved.length) assert.ok(covered.unresolved.every(u => typeof u.reason === 'string' && u.reason.length > 20));
  assert.match(placeLoops({...input, parcels: []}, {coveredOnly: true}).reasons.join(' '), /coveredOnly needs parcels/);
});

test('LP5, LP6: limits hold, and what is left is reported with a reason', () => {
  const one = placeLoops(input, {maxLinks: 1});
  assert.equal(one.proposals.length, 1);
  assert.ok(one.unresolved.length >= 1 && one.unresolved.every(u => /limit of 1 proposed link/.test(u.reason)));
  assert.equal(one.after.singlePointsOfFailure, one.unresolved.length);
  const short = placeLoops(input, {maxLengthM: 50, maxLengthSource: 'test: nothing this short exists'});
  assert.equal(short.proposals.length, 0);
  assert.deepEqual(short.after, short.before);
  assert.equal(short.unresolved.length, 3);
  assert.ok(short.unresolved.every(u => /50 m or less/.test(u.reason)));
  assert.equal(short.trials, 0);
  const budget = placeLoops({...input, connectors: []}, {maxTrials: 1});
  assert.ok(budget.trials <= 1 && budget.proposals.length <= 1);
  assert.ok(budget.unresolved.length >= 1);
});

test('A steward\'s candidate is tried first and kept unchanged; a robust spine gets no proposal', () => {
  const g = result.proposals[0].feature;
  const ridge = {type: 'Feature', geometry: g.geometry, properties: {dfm_id: 'ridge-offered', kind: 'ridge'}};
  const r = placeLoops(input, {candidates: [ridge], maxLinks: 1});
  assert.equal(r.proposals.length, 1);
  assert.equal(r.proposals[0].source, 'candidate');
  assert.deepEqual(r.proposals[0].feature, ridge);
  const done = placeLoops({...input, connectors: [...input.connectors, ...result.proposals.map(p => p.feature)]});
  assert.deepEqual([done.proposals.length, done.unresolved.length, done.trials, done.before.rho2], [0, 0, 0, 1]);
});

test('I7, I8: bad input is incomplete with reasons; the same input gives the same result', () => {
  assert.equal(placeLoops(null).status, 'incomplete');
  assert.equal(placeLoops({}).status, 'incomplete');
  for (const [options, re] of [[{maxLinks: 0}, /maxLinks/], [{maxTrials: 1.5}, /maxTrials/], [{maxLengthM: 500}, /maxLengthSource/], [{coveredOnly: 'yes'}, /coveredOnly/],
    [{candidates: [{type: 'Feature', geometry: {type: 'Point', coordinates: [0, 0]}, properties: {}}]}, /must be a line/],
    [{candidates: [{type: 'Feature', geometry: {type: 'LineString', coordinates: [[0, 0], [0.001, 0]]}, properties: {dfm_id: 'main', kind: 'ridge'}}]}, /already in the spine/],
    [{candidates: [{type: 'Feature', geometry: {type: 'LineString', coordinates: [[0, 0], [0.001, 0]]}, properties: {dfm_id: 'x', kind: 'tunnel'}}]}, /needs a kind/]]) {
    const r = placeLoops(input, options);
    assert.equal(r.status, 'incomplete');
    assert.match(r.reasons.join(' '), re);
  }
  assert.equal(placeLoops(input, []).status, 'incomplete');
  const again = placeLoops(base());
  assert.equal(again.inputChecksum, result.inputChecksum);
  assert.deepEqual(again.proposals, result.proposals);
  // The graph option adds to spineNetwork's result and changes nothing else.
  const plain = spineNetwork(input), withGraph = spineNetwork(input, {graph: true});
  const {graph, ...rest} = withGraph;
  assert.deepEqual(rest, plain);
  assert.equal(graph.zones.length, plain.singlePointsOfFailure.length);
  assert.ok(graph.sections.every(s => s.coordinates.length >= 2) && graph.attachments.length >= 4);
});

test('LP7: a proposal the others make unnecessary is dropped and named, and the figures are those of what is left', () => {
  const tree = {...input, connectors: []};
  const r = placeLoops(tree, {maxLinks: 8, maxTrials: 30});
  assert.equal(r.status, 'ok');
  assert.ok(r.dropped.length >= 1);
  const kept = r.proposals.map(p => p.feature.properties.dfm_id);
  assert.ok(r.dropped.every(d => !kept.includes(d)));
  const check = spineNetwork({...tree, connectors: r.proposals.map(p => p.feature)});
  assert.equal(check.summary.robustPairs, r.after.robustPairs);
  assert.equal(check.singlePointsOfFailure.length, r.after.singlePointsOfFailure);
  assert.ok(r.after.robustPairs > r.before.robustPairs && r.after.separations < r.before.separations);
  assert.equal(r.unresolved.length, r.after.singlePointsOfFailure);
  assert.ok(r.trials <= 30);
});
