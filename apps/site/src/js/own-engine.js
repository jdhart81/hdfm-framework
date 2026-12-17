// "Open your own landscape": read a DFM Landscape Package, apply the choices made on the page
// (which treatment units are in the plan, which parcels have joined and what they signed), and run
// the same dfm-core functions the studio runs on its example. It adds no ecology of its own.
// Shared by the worker and the site tests. Nothing here touches the network or storage.
import {TERMS} from './system-engine.js';

export const MAX_BYTES = 5_000_000;
const LAYERS = ['boundary', 'parcels', 'coreAreas', 'retained', 'roads', 'water', 'crossings', 'treatments', 'streams', 'connectors', 'exits'];
const idOf = f => f?.properties?.dfm_id ?? '';
const isFeature = f => f && typeof f === 'object' && f.type === 'Feature' && f.geometry && typeof f.geometry === 'object';

/**
 * Read the text of a file as a Landscape Package.
 * @returns {{status: 'ok', name, generator, created, input, counts, sources}|{status: 'unreadable', reasons: string[]}}
 */
export function readPackage(text, engine) {
  const no = (...reasons) => ({status: 'unreadable', reasons});
  if (typeof text !== 'string' || !text.trim()) return no('The file is empty.');
  if (text.length > MAX_BYTES) return no(`The file is larger than ${MAX_BYTES / 1e6} MB. The engine reads landscapes up to about 50 km across and 2,000 features.`);
  let data;
  try { data = JSON.parse(text); } catch { return no('The file is not JSON. A Landscape Package is a JSON file.'); }
  if (data && typeof data === 'object' && data.package?.dfm_package) data = data.package; // an agent-server example wraps its package
  if (!data || typeof data !== 'object' || Array.isArray(data)) return no('The file does not hold a Landscape Package.');
  if (data.type === 'FeatureCollection' || data.type === 'Feature') return no('This is plain GeoJSON. A Landscape Package groups GeoJSON features by layer (core areas, retained habitat, roads, treatments and so on) with the corridor width and its source. The data format page shows how to build one.');
  if (data.dfm_package == null) return no('The file has no dfm_package version, so it is not a Landscape Package.');
  let input;
  try { input = engine.fromLandscapePackage(data); } catch (e) { return no(e.message); }
  const bad = LAYERS.filter(k => input[k] != null && (!Array.isArray(input[k]) || input[k].some(f => !isFeature(f))));
  if (bad.length) return no(`These layers are not lists of GeoJSON features: ${bad.join(', ')}.`);
  if (typeof input.params !== 'object' || Array.isArray(input.params)) return no('params must be an object.');
  const text1 = v => (typeof v === 'string' ? v.slice(0, 200) : null);
  return {status: 'ok', name: text1(data.name) ?? 'Untitled landscape', generator: text1(data.generator), created: text1(data.created), input,
    sources: data.sources && typeof data.sources === 'object' ? data.sources : {}, counts: Object.fromEntries(LAYERS.map(k => [k, input[k]?.length ?? 0]))};
}

/** How a parcel's own commitment record reads, or null when it records none. */
function recordLabel(pr) {
  if (pr.consent_instrument == null) return null;
  return `${pr.consent_instrument}, ${pr.consent_permanent === true ? 'permanent' : `${pr.consent_term_years} years`}`;
}

/** What the page can change: the treatment units and the parcels, as the package records them. */
export function planOf(input) {
  return {
    treatments: (input.treatments ?? []).map(f => ({id: idOf(f), period: f.properties?.period ?? null, intensity: f.properties?.intensity ?? null, permitted: f.properties?.corridor_permitted === true})),
    parcels: (input.parcels ?? []).map(f => ({id: idOf(f), consent: f.properties?.consent === 'covered' ? 'covered' : 'none', recorded: recordLabel(f.properties ?? {})})),
  };
}

/** Parcel choices: as the file records it, no consent, or one of the studio's example terms. */
export const PARCEL_CHOICES = [{id: 'recorded', label: 'As the file records it'}, {id: 'out', label: 'No consent'}, ...TERMS.map(t => ({id: t.id, label: t.label}))];

/**
 * The input with the page's choices applied.
 * @param {{skip?: string[], parcels?: Record<string, string>, draft?: boolean}} plan `skip`: treatment IDs left out of
 *   the plan. `parcels`: a choice per parcel ID from PARCEL_CHOICES; a parcel not named stays as recorded.
 *   `draft` is read by runOwn, not here.
 */
export function applyPlan(input, plan = {}) {
  const skip = new Set(plan.skip ?? []), choice = plan.parcels ?? {};
  const parcels = (input.parcels ?? []).map(f => {
    const c = choice[idOf(f)], pr = f.properties ?? {};
    if (!c || c === 'recorded') return f;
    if (c === 'out') return {...f, properties: {dfm_id: pr.dfm_id, consent: 'none', ...(pr.planned_year != null ? {planned_year: pr.planned_year} : {})}};
    const term = TERMS.find(t => t.id === c);
    if (!term) return f;
    return {...f, properties: {dfm_id: pr.dfm_id, consent: 'covered', consent_ref: typeof pr.consent_ref === 'string' && pr.consent_ref.trim() ? pr.consent_ref : `studio-${pr.dfm_id}`,
      ...(pr.consent === 'covered' && pr.consent_year != null ? {consent_year: pr.consent_year} : {}), ...term.record}};
  });
  return {...input, parcels, treatments: (input.treatments ?? []).filter(f => !skip.has(idOf(f)))};
}

/** Whether a spine is drafted from the lines when the page has not said: only when nothing is retained yet. */
export const draftsByDefault = input => !(input.retained ?? []).length && (input.streams ?? []).length > 0;

/**
 * Run the check. With `draft` (default: when the package has spine lines and no retained habitat)
 * the spine is drafted from the lines first and added to whatever habitat the file retains.
 * `onDraft` receives the draft before the slower check runs.
 * @returns {{drafted: boolean, draft?: object, input?: object, result?: object}} result is absent when a needed draft failed.
 */
export function runOwn(input, engine, {draft = draftsByDefault(input), onDraft = () => {}} = {}) {
  if (!draft || !(input.streams ?? []).length) return {drafted: false, draft: null, input, result: engine.checkConnectivitySync(input)};
  const d = engine.deriveSpine(input);
  onDraft(d);
  if (d.status !== 'ok') return {drafted: true, draft: d};
  const full = {...input, retained: [...(input.retained ?? []), ...d.features]};
  return {drafted: true, draft: d, input: full, result: engine.checkConnectivitySync(full)};
}

/** Which params entry records the source of which parameter, where the name is not simply `<name>Source`. */
const SOURCE_KEY = {minWidthM: 'minWidthSource', spineWidthByOrderM: 'spineWidthSource', connectorWidthM: 'connectorWidthSource', oldGrowthAgeYears: 'oldGrowthAgeSource', climateWarmingC: 'climateSource', nativeShareMin: 'nativeShareSource', gapCrossingM: 'gapCrossingSource'};
/** The receipt: what is needed to run the check again and get the same answer (S3). */
export function receiptFor(input, result, engine, extra = {}) {
  const params = input.params ?? {};
  return {
    engine: result.engine, bundledFrom: engine.BUNDLED_FROM, schema: engine.SCHEMA_VERSION, inputChecksum: result.inputChecksum ?? null, ...extra,
    parameters: [...Object.entries(params).filter(([k]) => !/Source$/.test(k)).map(([k, v]) => ({name: k, value: v, source: params[SOURCE_KEY[k] ?? `${k}Source`] ?? null})),
      ...(params.coreTempSource ? [{name: 'core temp_c', value: 'one per core area', source: params.coreTempSource}] : [])],
  };
}
