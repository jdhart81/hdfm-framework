// The system engine behind the Design Studio: one design (spine settings, the woodlots that have
// joined, a harvest plan) in, and the answers of every dfm-core analysis out. It adds no ecology of
// its own. Every link, weak point, route and area comes from dfm-core; this file builds the inputs,
// calls the functions in order and shapes the results for the page. Shared by the worker and the
// site tests, so the page and the tests run exactly the same inputs through the engine.
import {UNITS} from './studio-units.js';

const NOTE = 'Design Studio setting on a fictional watershed, dendriticforest.com';
export const WOODLOTS = ['woodlot-1', 'woodlot-2', 'woodlot-3', 'woodlot-4', 'woodlot-5', 'woodlot-6', 'woodlot-7', 'woodlot-8', 'woodlot-9'];
/**
 * What a joined woodlot has signed, as the studio offers it. Instruments and lengths are examples to
 * reason with, not a survey of what is on offer anywhere; `record` is what goes on the parcel.
 */
export const TERMS = [
  {id: 'none', label: 'Agreed, nothing signed', record: null},
  {id: 'pledge', label: 'Co-op pledge, 10 years', record: {consent_instrument: 'co-op-pledge', consent_term_years: 10}},
  {id: 'contract', label: 'Carbon contract, 40 years', record: {consent_instrument: 'carbon-contract', consent_term_years: 40}},
  {id: 'covenant', label: 'Covenant, 100 years', record: {consent_instrument: 'covenant', consent_term_years: 100}},
  {id: 'easement', label: 'Permanent easement', record: {consent_instrument: 'easement', consent_permanent: true}},
];
export const DEFAULT_TERM = 'contract';
export const DEFAULT_DESIGN = {
  minWidthM: 100, scale: 1.15, links: {'saddle-nw': true, 'saddle-e': true}, crossingE: 'verified', units: [],
  joined: ['woodlot-1', 'woodlot-2', 'woodlot-3'], warmingC: 2,
  // The first three woodlots, each under a different instrument, so the terms can be compared.
  commit: {'woodlot-1': 'easement', 'woodlot-2': 'contract', 'woodlot-3': 'pledge'},
};

/** A harvest unit as a treatment feature. `light` is a recorded light treatment with its reason. */
export function unitFeature({id, mode}, fixture) {
  const unit = UNITS.find(u => u.id === id);
  if (!unit) throw new Error(`Unknown unit ${id}.`);
  const ring = unit.ring.map(([x, y]) => fixture.P(x, y));
  return {type: 'Feature', geometry: {type: 'Polygon', coordinates: [[...ring, ring[0]]]}, properties: mode === 'light'
    ? {dfm_id: id, period: '2027', intensity: 'light-thinning', corridor_permitted: true, reason: 'Thinning beneath the canopy to release understory regeneration (studio example)'}
    : {dfm_id: id, period: '2027', intensity: 'patch cut'}};
}

const termOf = id => TERMS.find(t => t.id === id) ?? TERMS[0];

/** Lines, cores, road, woodlots and parameters for a design; no retained habitat or treatments yet. */
export function inputFor(design, fixture) {
  const base = fixture.watershed({crossingE: design.crossingE, treatments: []});
  const head = Math.round(design.minWidthM * design.scale);
  const joined = new Set(design.joined ?? DEFAULT_DESIGN.joined);
  const commit = design.commit ?? {};
  return {
    ...base,
    connectors: base.connectors.filter(f => design.links[f.properties.dfm_id]),
    // Consent is the studio's: a woodlot is in the committed spine only when it has joined (S2).
    // It is committed only with an instrument and a term on record (S5); "agreed, nothing signed" records neither.
    parcels: base.parcels.map(p => ({...p, properties: joined.has(p.properties.dfm_id)
      ? {dfm_id: p.properties.dfm_id, consent: 'covered', consent_ref: `studio-${p.properties.dfm_id}`, consent_year: base.params.ageAsOfYear, ...termOf(commit[p.properties.dfm_id]).record}
      : {dfm_id: p.properties.dfm_id, consent: 'none'}})),
    params: {
      ...base.params,
      minWidthM: design.minWidthM, minWidthSource: NOTE,
      spineWidthByOrderM: {1: head, 2: Math.round(head * 1.22), 3: Math.round(head * 1.57)}, spineWidthSource: NOTE,
      connectorWidthM: head, connectorWidthSource: NOTE,
      climateWarmingC: design.warmingC ?? DEFAULT_DESIGN.warmingC, climateSource: NOTE,
    },
  };
}

/**
 * Draft the spine and check the plan. `onSpine` receives the draft before the slower check runs.
 * @returns {{spine, input?, result?}} result is absent when the spine could not be drafted.
 */
export function runDesign(design, engine, onSpine = () => {}) {
  const input = inputFor(design, engine.fixture);
  const spine = engine.deriveSpine(input);
  onSpine(spine, input);
  if (spine.status !== 'ok') return {spine};
  const full = {...input, retained: engine.fixture.withAges(spine.features), treatments: design.units.map(u => unitFeature(u, engine.fixture))};
  return {spine, input: full, result: engine.checkConnectivitySync(full)};
}

/** The network as a shape: loops, and the places where one disturbance would separate cores. */
export function runNetwork(input, engine) {
  const n = engine.spineNetwork({...input, treatments: []}, {cuts: true});
  if (n.status !== 'ok') return {status: n.status, reasons: n.reasons};
  return {
    status: 'ok', engine: n.engine, warnings: n.warnings,
    loops: n.summary.loops, dendritic: n.summary.dendritic, lengthM: n.summary.lengthM,
    linkedPairs: n.summary.linkedPairs, robustPairs: n.summary.robustPairs, totalPairs: n.summary.totalPairs,
    disturbanceWidthM: n.summary.disturbanceWidthM,
    // Null when the search could not run (no spine lines and no disturbance width to test with).
    weakPoints: n.singlePointsOfFailure?.map(w => ({location: w.location, separates: w.separates, nearLines: w.nearLines, extentM: w.extentM})) ?? null,
  };
}

/** Each core's linked route to cooler ground for the warming the design plans for. */
export function runClimate(input, result, engine) {
  const c = engine.climateRoutes(input, result);
  if (c.status !== 'ok') return {status: c.status, reasons: c.reasons};
  return {status: 'ok', engine: c.engine, warmingC: c.target?.warmingC, cores: c.cores, flagged: c.flagged};
}

/** What the joined woodlots hold today, and which neighbor would add the most. */
export function runFrontier(input, engine) {
  const f = engine.buildOutFrontier(input);
  if (f.status !== 'ok') return {status: f.status, reasons: f.reasons};
  return {status: 'ok', engine: f.engine, committed: f.committed, frontier: f.frontier};
}

/**
 * The same spine, asked of corridor users with different needs: how many core pairs are linked
 * when the corridor must be at least each width? No harvest plan; the spine as drawn.
 */
export function widthSweep(design, engine, widths = [50, 100, 150, 200]) {
  const {spine, input} = runDesign({...design, units: []}, engine);
  if (spine.status !== 'ok') return {status: spine.status, reasons: spine.reasons};
  return {status: 'ok', rows: widths.map(w => {
    const r = engine.checkConnectivitySync({...input, params: {...input.params, minWidthM: w}});
    const n = r.cores?.length ?? 0;
    return {widthM: w, status: r.status, linked: r.linkedBefore?.length ?? 0, pairs: (n * (n - 1)) / 2};
  })};
}

/**
 * What the recorded commitments hold: today, as each term ends, and against the years the spine
 * needs to reach old-growth age. Every figure is dfm-core's commitmentTerms.
 */
export function runCommitments(input, engine) {
  const c = engine.commitmentTerms(input);
  if (c.status !== 'ok') return {status: c.status, reasons: c.reasons};
  return {status: 'ok', engine: c.engine, warnings: c.warnings, asOf: c.parameters.ageAsOfYear, oldGrowthAgeYears: c.parameters.oldGrowthAgeYears,
    parcels: c.parcels.filter(p => p.status !== 'none'), timeline: c.timeline, summary: c.summary};
}

/** The design band the pages compare a share with when a file records none of its own. */
export const DESIGN_BAND = {retainedShareBand: [0.2, 0.3], retainedShareBandSource: 'DFM design band of 20 to 30 percent of the land (dendriticforest.com/why/): a design choice, not a tested threshold'};
/**
 * What the spine asks of each parcel: area, kept ground, working ground and the share kept, placed
 * against the file's own band or the DFM design band. Every figure is dfm-core's parcelShares.
 */
export function runShares(input, engine) {
  const own = input.params?.retainedShareBand != null;
  const r = engine.parcelShares(own ? input : {...input, params: {...input.params, ...DESIGN_BAND}});
  if (r.status !== 'ok') return {status: r.status, reasons: r.reasons};
  return {status: 'ok', engine: r.engine, warnings: r.warnings, band: r.parameters.retainedShareBand, bandSource: r.parameters.retainedShareBandSource, bandFromFile: own, parcels: r.parcels, total: r.total};
}
