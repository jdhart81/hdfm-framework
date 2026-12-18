// Commitment terms. Each test names the invariant in src/outlook.mjs it checks.
// The watershed results are computed once and shared: each takes a few seconds.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import Ajv2020 from 'ajv/dist/2020.js';
import {deriveSpine, commitmentTerms, buildOutFrontier, projectSpine, checkConnectivitySync, canonicalJSON, COMMITMENT_INSTRUMENTS} from '../src/index.mjs';
import {watershed, withAges, AS_OF} from '../fixtures/watershed.mjs';

const results = JSON.parse(await readFile(new URL('../../dfm-schema/spine-results.schema.json', import.meta.url), 'utf8'));
const pkgSchema = JSON.parse(await readFile(new URL('../../dfm-schema/landscape-package.schema.json', import.meta.url), 'utf8'));
const ajv = new Ajv2020({allErrors: true, strict: false});
ajv.addSchema(results);
const valid = r => { const v = ajv.getSchema(`${results.$id}#/$defs/commitments`); assert.ok(v(r), JSON.stringify(v.errors)); };
const keys = list => (list ?? []).map(p => `${p.a}|${p.b}`).sort();

const spine = withAges(deriveSpine(watershed()).features);
const base = {...watershed(), retained: structuredClone(spine)};
/** The watershed with commitment records laid over its parcels. */
const withRecords = (records, from = base) => ({...from, parcels: from.parcels.map(f => ({...f, properties: {...f.properties, ...(records[f.properties.dfm_id] ?? {})}}))});
const RECORDS = {
  'woodlot-1': {consent_instrument: 'easement', consent_permanent: true},
  'woodlot-2': {consent_instrument: 'carbon-contract', consent_term_years: 40},
  'woodlot-3': {consent_instrument: 'co-op-pledge', consent_term_years: 10},
};
const input = withRecords(RECORDS);
const terms = commitmentTerms(input);
const bare = commitmentTerms(base);
const by = r => Object.fromEntries(r.parcels.map(p => [p.parcel, p]));
const reasons = records => { const r = commitmentTerms(withRecords(records)); assert.equal(r.status, 'incomplete'); return r.reasons.join(' '); };

test('CM1 a commitment needs covering consent, a listed instrument, a reference and exactly one of a term or permanence', () => {
  assert.deepEqual(COMMITMENT_INSTRUMENTS, ['easement', 'covenant', 'carbon-contract', 'program-plan', 'co-op-pledge']);
  assert.match(reasons({'woodlot-1': {consent_instrument: 'easement'}}), /woodlot-1 records consent_instrument without a term/);
  assert.match(reasons({'woodlot-1': {consent_term_years: 40}}), /woodlot-1 records a commitment term without consent_instrument/);
  assert.match(reasons({'woodlot-1': {consent_permanent: true}}), /without consent_instrument/);
  assert.match(reasons({'woodlot-1': {consent_instrument: 'easement', consent_term_years: 40, consent_permanent: true}}), /both consent_term_years and consent_permanent/);
  assert.match(reasons({'woodlot-1': {consent_instrument: 'handshake', consent_term_years: 40}}), /consent_instrument "handshake"/);
  assert.match(reasons({'woodlot-4': {consent_instrument: 'easement', consent_permanent: true}}), /woodlot-4 records a commitment but its consent is not 'covered'/);
  assert.match(reasons({'woodlot-1': {consent_instrument: 'easement', consent_permanent: true, consent_ref: ' '}}), /record consent_ref/);
  for (const bad of [0, -5, 12.5, 1001, '40']) assert.match(reasons({'woodlot-1': {consent_instrument: 'covenant', consent_term_years: bad}}), /use whole years from 1 to 1,000/, String(bad));
  assert.match(reasons({'woodlot-1': {consent_instrument: 'covenant', consent_permanent: 'yes'}}), /consent_permanent must be true or false/);
});

test('CM2 only an instrument with a term is called committed; covering consent alone is consent-only', () => {
  assert.equal(terms.status, 'ok', terms.reasons.join(' '));
  valid(terms); valid(bare);
  const p = by(terms);
  assert.deepEqual(['woodlot-1', 'woodlot-2', 'woodlot-3'].map(k => p[k].status), ['committed', 'committed', 'committed']);
  assert.equal(p['woodlot-4'].status, 'none');
  assert.equal(p['woodlot-4'].instrument, null);
  // The same watershed with no records: the check and the frontier still count the consent, this function does not call it committed.
  assert.equal(bare.status, 'ok');
  assert.deepEqual(bare.parcels.filter(x => x.status === 'consent-only').map(x => x.parcel), ['woodlot-1', 'woodlot-2', 'woodlot-3']);
  assert.equal(bare.summary.committedM2, 0);
  assert.deepEqual(bare.summary.links, []);
  assert.deepEqual(bare.timeline, [{year: AS_OF, ended: [], parcels: [], spineM2: 0, links: []}]);
  assert.match(bare.warnings.join(' '), /covering consent with no instrument or term recorded/);
  assert.equal(bare.summary.consentOnlyM2, terms.summary.committedM2);
  // A term that has already ended is lapsed, with a warning, and holds nothing.
  const lapsed = commitmentTerms(withRecords({...RECORDS, 'woodlot-2': {consent_instrument: 'program-plan', consent_term_years: 1}}));
  assert.equal(by(lapsed)['woodlot-2'].status, 'lapsed');
  assert.ok(!lapsed.timeline[0].parcels.includes('woodlot-2'));
  assert.match(lapsed.warnings.join(' '), /woodlot-2's term ended in 2026/);
});

test('CM3 a term runs from consent_year and ends at the start of consent_year plus its length', () => {
  const p = by(terms);
  assert.deepEqual([p['woodlot-2'].startYear, p['woodlot-2'].endYear, p['woodlot-2'].termYears], [2025, 2065, 40]);
  assert.deepEqual([p['woodlot-3'].startYear, p['woodlot-3'].endYear], [2026, 2036]);
  assert.deepEqual([p['woodlot-1'].permanent, p['woodlot-1'].endYear, p['woodlot-1'].termYears], [true, null, null]);
  assert.equal(p['woodlot-1'].ref, 'fixture-woodlot-1');
});

test('CM4 the timeline shows what recorded commitments hold as each term ends, nested in the links after the plan and never increasing', () => {
  assert.deepEqual(terms.timeline.map(t => t.year), [2026, 2036, 2065]);
  assert.deepEqual(terms.timeline.map(t => t.ended), [[], ['woodlot-3'], ['woodlot-2']]);
  assert.deepEqual(terms.timeline.map(t => t.parcels), [['woodlot-1', 'woodlot-2', 'woodlot-3'], ['woodlot-1', 'woodlot-2'], ['woodlot-1']]);
  // Today the three woodlots hold what the frontier says they hold.
  const frontier = buildOutFrontier(base);
  assert.equal(terms.timeline[0].spineM2, frontier.committed.spineM2);
  assert.deepEqual(keys(terms.timeline[0].links), keys(frontier.committed.links));
  assert.deepEqual(keys(terms.timeline[0].links), ['core-n|core-s']);
  // The ten-year pledge on the south woodlot ends first, and the one link goes with it.
  assert.deepEqual(terms.timeline[1].links, []);
  assert.equal(terms.summary.firstTermEnds, 2036);
  const after = new Set(keys(checkConnectivitySync(input).linkedAfter));
  for (let i = 0; i < terms.timeline.length; i++) {
    const t = terms.timeline[i], prev = terms.timeline[i - 1];
    for (const k of keys(t.links)) assert.ok(after.has(k), `${t.year}: ${k} nests in the links after the plan`);
    if (prev) { assert.ok(t.spineM2 <= prev.spineM2); assert.ok(keys(t.links).every(k => keys(prev.links).includes(k))); assert.ok(t.parcels.every(x => prev.parcels.includes(x))); }
  }
  // What is left when every term has run is what is held permanently.
  assert.equal(terms.summary.permanentM2, by(terms)['woodlot-1'].spineM2);
  assert.deepEqual(terms.summary.permanentLinks, []);
  // With every joined woodlot permanent, nothing ends and the link is held for good.
  const forever = commitmentTerms(withRecords(Object.fromEntries(Object.keys(RECORDS).map(k => [k, {consent_instrument: 'easement', consent_permanent: true}]))));
  assert.equal(forever.timeline.length, 1);
  assert.equal(forever.summary.firstTermEnds, null);
  assert.deepEqual(keys(forever.summary.permanentLinks), ['core-n|core-s']);
  // A harvest plan applies in every year (the plan that cuts the main stem breaks the link the woodlots hold).
  const cut = commitmentTerms(withRecords(RECORDS, {...watershed({treatments: ['unit-a', 'cut-main']}), retained: structuredClone(spine)}));
  assert.deepEqual(cut.timeline[0].links, []);
});

test('CM5 each term is compared with the years its habitat needs to reach old-growth age', () => {
  // Fixture ages are 30 to 90 years against a threshold of 150: the shortest wait is 60 years.
  const p = by(terms);
  assert.equal(p['woodlot-1'].reachesOldGrowthAgeM2, p['woodlot-1'].spineM2, 'permanent: all of it gets there');
  assert.equal(p['woodlot-2'].reachesOldGrowthAgeM2, 0, 'forty years is shorter than the shortest wait');
  assert.equal(p['woodlot-2'].shortOfOldGrowthAgeM2, p['woodlot-2'].spineM2);
  assert.equal(p['woodlot-3'].reachesOldGrowthAgeM2, 0);
  assert.equal(terms.summary.reachesOldGrowthAgeM2, p['woodlot-1'].spineM2);
  assert.equal(terms.summary.shortOfOldGrowthAgeM2, p['woodlot-2'].spineM2 + p['woodlot-3'].spineM2);
  assert.equal(p['woodlot-4'].reachesOldGrowthAgeM2, undefined, 'only committed parcels are compared');
  // A hundred years reaches the stands that are 60 or more today and not the younger ones.
  const century = by(commitmentTerms(withRecords({'woodlot-1': {consent_instrument: 'covenant', consent_term_years: 100}})))['woodlot-1'];
  assert.ok(century.reachesOldGrowthAgeM2 > 0 && century.reachesOldGrowthAgeM2 <= century.spineM2);
  assert.equal(century.reachesOldGrowthAgeM2 + century.shortOfOldGrowthAgeM2 + century.unknownAgeM2, century.spineM2);
  // The last year a term covers is the year before it ends: 60 years from 2024 covers 2083, when a 90-year stand is 147.
  const sixty = by(commitmentTerms(withRecords({'woodlot-2': {consent_instrument: 'covenant', consent_term_years: 60}})))['woodlot-2'];
  const sixtyTwo = by(commitmentTerms(withRecords({'woodlot-2': {consent_instrument: 'covenant', consent_term_years: 62}})))['woodlot-2'];
  assert.equal(sixty.reachesOldGrowthAgeM2, 0);
  assert.ok(sixtyTwo.reachesOldGrowthAgeM2 > 0, '62 years from 2025 covers 2086, when a 90-year stand is 150');
  // Habitat with no recorded age is reported as unknown, never as reaching.
  const noAges = {...base, retained: base.retained.map(f => ({...f, properties: {...f.properties, stand_age: undefined}}))};
  const unknown = by(commitmentTerms(withRecords(RECORDS, noAges)))['woodlot-1'];
  assert.equal(unknown.reachesOldGrowthAgeM2, 0);
  assert.equal(unknown.unknownAgeM2, unknown.spineM2);
  // A plantation never counts (O2), even under a permanent commitment.
  const planted = {...base, retained: base.retained.map(f => ({...f, properties: {...f.properties, stand_origin: 'plantation', origin_source: 'Fixture'}}))};
  assert.equal(by(commitmentTerms(withRecords(RECORDS, planted)))['woodlot-1'].reachesOldGrowthAgeM2, 0);
  // Without a threshold the comparison is left out and said so.
  const noAge = commitmentTerms(withRecords(RECORDS, {...base, params: {...base.params, oldGrowthAgeYears: undefined, oldGrowthAgeSource: undefined}}));
  assert.equal(noAge.status, 'ok');
  assert.equal(noAge.summary.reachesOldGrowthAgeM2, undefined);
  assert.match(noAge.warnings.join(' '), /terms are not compared with the time to old-growth age/);
});

test('CM6 commitment records change no other result, and the package schema accepts them', () => {
  const strip = r => canonicalJSON({...r, inputChecksum: null});
  assert.equal(strip(checkConnectivitySync(input)), strip(checkConnectivitySync(base)));
  assert.equal(strip(buildOutFrontier(input)), strip(buildOutFrontier(base)));
  assert.equal(strip(projectSpine(input, {years: [2026, 2126]})), strip(projectSpine(base, {years: [2026, 2126]})));
  const props = pkgSchema.properties.layers.properties.parcels.items.properties.properties.properties;
  assert.deepEqual(props.consent_instrument.enum, COMMITMENT_INSTRUMENTS);
  assert.equal(props.consent_term_years.maximum, 1000);
  assert.equal(props.consent_permanent.type, 'boolean');
});

test('I7, I8 malformed input is incomplete with reasons, and results are deterministic', () => {
  for (const bad of [null, {}, {...base, parcels: []}, {...base, params: {...base.params, ageAsOfYear: undefined}}]) {
    const r = commitmentTerms(bad);
    assert.equal(r.status, 'incomplete');
    assert.ok(r.reasons.length);
  }
  assert.equal(canonicalJSON(commitmentTerms(structuredClone(input))), canonicalJSON(terms));
});
