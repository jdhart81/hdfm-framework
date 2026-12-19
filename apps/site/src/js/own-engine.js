// "Open your own landscape": read a DFM Landscape Package, apply the choices made on the page
// (which treatment units are in the plan, which parcels have joined and what they signed), and run
// the same dfm-core functions the studio runs on its example. It adds no ecology of its own.
// Shared by the worker and the site tests. Nothing here touches the network or storage.
import {TERMS} from './system-engine.js';
import {areaM2} from './map-fit.js';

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

/** What can be sketched onto an opened landscape, and how each is recorded. Every sketch is marked `sketched: true`. */
export const SKETCH_KINDS = {
  harvest: {label: 'Harvest unit', layer: 'treatments', properties: {intensity: 'harvest'}},
  light: {label: 'Light thinning, permitted', layer: 'treatments', properties: {intensity: 'light-thinning', corridor_permitted: true,
    reason: 'Sketched on dendriticforest.com to test a plan. Record the real reason for the permission before relying on this result.'}},
  retained: {label: 'Retained habitat', layer: 'retained', properties: {}},
  // A core sketched here is a candidate by definition: nobody has walked it.
  core: {label: 'Core area', layer: 'coreAreas', properties: {core_class: 'old-growth-candidate'}},
};
export const MAX_SKETCHES = 20, MAX_CORNERS = 60, MIN_SKETCH_M2 = 100;

const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
const crosses = (a, b, c, d) => cross(a, b, c) * cross(a, b, d) < 0 && cross(c, d, a) * cross(c, d, b) < 0;
/** Why a sketched ring of [lon, lat] corners cannot be used, or null when it can. */
export function ringProblem(ring) {
  if (!Array.isArray(ring) || ring.length < 3) return 'A shape needs at least three corners.';
  if (ring.length > MAX_CORNERS) return `A sketched shape can have at most ${MAX_CORNERS} corners.`;
  if (ring.some(p => !Array.isArray(p) || p.length !== 2 || !(Math.abs(p[0]) <= 180) || !(Math.abs(p[1]) <= 85))) return 'A corner is not a longitude and latitude.';
  if (ring.some((p, i) => { const q = ring[(i + 1) % ring.length]; return p[0] === q[0] && p[1] === q[1]; })) return 'Two corners in a row are in the same place.';
  const n = ring.length;
  for (let i = 0; i < n; i++) for (let j = i + 2; j < n; j++) {
    if (i === 0 && j === n - 1) continue; // neighbors across the closing edge
    if (crosses(ring[i], ring[(i + 1) % n], ring[j], ring[(j + 1) % n])) return 'The outline crosses itself. Place the corners in order around the shape.';
  }
  if (areaM2({type: 'Polygon', coordinates: [[...ring, ring[0]]]}) < MIN_SKETCH_M2) return `The shape is smaller than ${MIN_SKETCH_M2} square meters.`;
  return null;
}
/** A sketch as a GeoJSON feature, or null when its kind or ring cannot be used. */
export function sketchFeature({kind, id, ring}) {
  const k = SKETCH_KINDS[kind];
  if (!k || typeof id !== 'string' || !/^sketch-[a-z]+-\d+$/.test(id) || ringProblem(ring)) return null;
  return {type: 'Feature', geometry: {type: 'Polygon', coordinates: [[...ring, ring[0]]]}, properties: {dfm_id: id, ...k.properties, sketched: true}};
}

export const MAX_LOOPS = 8;
/** A proposed link the visitor added, as a connector: a straight planned line, marked proposed. Null when it cannot be used. */
export function loopFeature({id, line}) {
  if (typeof id !== 'string' || !/^loop-\d{1,3}$/.test(id) || !Array.isArray(line) || line.length < 2 || line.length > 200) return null;
  if (!line.every(c => Array.isArray(c) && c.length === 2 && Number.isFinite(c[0]) && Number.isFinite(c[1]) && Math.abs(c[0]) <= 180 && Math.abs(c[1]) <= 85)) return null;
  return {type: 'Feature', geometry: {type: 'LineString', coordinates: line.map(c => [c[0], c[1]])}, properties: {dfm_id: id, kind: 'planned', proposed: true}};
}

/** Parcel choices: as the file records it, no consent, or one of the studio's example terms. */
export const PARCEL_CHOICES = [{id: 'recorded', label: 'As the file records it'}, {id: 'out', label: 'No consent'}, ...TERMS.map(t => ({id: t.id, label: t.label}))];

/**
 * The input with the page's choices applied.
 * @param {{skip?: string[], parcels?: Record<string, string>, draft?: boolean, added?: object[]}} plan `skip`: treatment IDs left out of
 *   the plan. `parcels`: a choice per parcel ID from PARCEL_CHOICES; a parcel not named stays as recorded.
 *   `added`: sketches as {kind, id, ring}; see SKETCH_KINDS. `loops`: links the engine proposed and the visitor
 *   added, as {id, line}; see loopFeature. `draft` is read by runOwn, not here.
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
  // Sketches: at most MAX_SKETCHES, each valid, none reusing an ID the file or another sketch already has.
  const taken = new Set([...(input.treatments ?? []), ...(input.retained ?? []), ...(input.coreAreas ?? [])].map(idOf));
  const added = {treatments: [], retained: [], coreAreas: []};
  for (const sk of (Array.isArray(plan.added) ? plan.added : []).slice(0, MAX_SKETCHES)) {
    const f = sketchFeature(sk ?? {});
    if (!f || taken.has(idOf(f))) continue;
    taken.add(idOf(f)); added[SKETCH_KINDS[sk.kind].layer].push(f);
  }
  // Proposed links: at most MAX_LOOPS, each valid, none reusing a line's ID.
  const lineIds = new Set([...(input.streams ?? []), ...(input.connectors ?? [])].map(idOf)), loops = [];
  for (const l of (Array.isArray(plan.loops) ? plan.loops : []).slice(0, MAX_LOOPS)) {
    const f = loopFeature(l ?? {});
    if (!f || lineIds.has(idOf(f))) continue;
    lineIds.add(idOf(f)); loops.push(f);
  }
  return {...input, parcels, ...(loops.length ? {connectors: [...(input.connectors ?? []), ...loops]} : {}), coreAreas: [...(input.coreAreas ?? []), ...added.coreAreas], retained: [...(input.retained ?? []), ...added.retained], treatments: [...(input.treatments ?? []), ...added.treatments].filter(f => !skip.has(idOf(f)))};
}

/** Whether a spine is drafted from the lines when the page has not said: only when nothing is retained yet. */
/** Spine lines: streams, and links along any other landform or land use. Either alone can carry a spine. */
export const lineCount = input => (input.streams ?? []).length + (input.connectors ?? []).length;
export const draftsByDefault = input => !(input.retained ?? []).length && lineCount(input) > 0;

/**
 * Run the check. With `draft` (default: when the package has spine lines, streams or links, and no retained habitat)
 * the spine is drafted from the lines first and added to whatever habitat the file retains.
 * `onDraft` receives the draft before the slower check runs.
 * @returns {{drafted: boolean, draft?: object, input?: object, result?: object}} result is absent when a needed draft failed.
 */
export function runOwn(input, engine, {draft = draftsByDefault(input), onDraft = () => {}} = {}) {
  if (!draft || !lineCount(input)) {
    // Not drafting: the file's retained habitat stands as mapped. A proposed link still needs its corridor to count.
    const proposed = (input.connectors ?? []).filter(f => f.properties?.proposed === true);
    if (proposed.length) {
      const d = engine.deriveSpine({connectors: proposed, params: input.params});
      if (d.status === 'ok') input = {...input, retained: [...(input.retained ?? []), ...d.features]};
    }
    return {drafted: false, draft: null, input, result: engine.checkConnectivitySync(input)};
  }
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

// ---- Elevation: find a landscape's lines when no one has mapped them ----
const M_PER_DEG = (2 * Math.PI * 6371008.8) / 360;
/** The widest a page-side grid may be before it is coarsened; the engine's own limit is higher. */
export const PAGE_MAX_CELLS = 160000;

/**
 * Read an Esri ASCII grid (.asc): the plain-text elevation format every GIS exports.
 * The grid must be in WGS84 degrees. A grid larger than PAGE_MAX_CELLS is averaged down.
 * @returns {{status: 'ok', grid, coarsened: number}|{status: 'unreadable', reasons: string[]}}
 */
export function parseAsciiGrid(text) {
  const no = (...reasons) => ({status: 'unreadable', reasons});
  if (typeof text !== 'string' || !text.trim()) return no('The file is empty.');
  if (text.length > 30e6) return no('The elevation file is larger than 30 MB. Export a smaller area or a coarser grid.');
  const head = {}; let at = 0;
  const line = /([^\r\n]*)(\r?\n|$)/y;
  for (let k = 0; k < 8; k++) {
    line.lastIndex = at;
    const m = line.exec(text), h = /^\s*([A-Za-z_]+)\s+(-?[\d.eE+-]+)\s*$/.exec(m?.[1] ?? '');
    if (!h) break;
    head[h[1].toLowerCase()] = Number(h[2]); at = line.lastIndex;
  }
  const {ncols, nrows, cellsize} = head;
  if (!(Number.isInteger(ncols) && Number.isInteger(nrows) && ncols >= 3 && nrows >= 3)) return no('This is not an Esri ASCII grid: it needs ncols and nrows in its first lines.');
  if (ncols * nrows > 4e6) return no(`The grid has ${(ncols * nrows).toLocaleString('en-US')} cells. Export an area of at most four million cells.`);
  if (!(cellsize > 0)) return no('The grid needs a cellsize above 0.');
  if (head.dx != null || head.dy != null) return no('This grid has different cell sizes east and north; export square cells.');
  const center = head.xllcenter != null;
  const west = center ? head.xllcenter - cellsize / 2 : head.xllcorner, south = center ? head.yllcenter - cellsize / 2 : head.yllcorner;
  if (!Number.isFinite(west) || !Number.isFinite(south)) return no('The grid needs xllcorner and yllcorner (or xllcenter and yllcenter).');
  if (cellsize >= 0.5 || Math.abs(west) > 180 || Math.abs(south) > 90) return no('This grid is in projected coordinates (meters or feet). Export it in WGS84 longitude and latitude (EPSG:4326), with elevations in meters.');
  const nodata = head.nodata_value ?? -9999, n = ncols * nrows, values = new Float32Array(n);
  let i = 0;
  const num = /-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/g;
  num.lastIndex = at;
  for (let m; i < n && (m = num.exec(text)); i++) values[i] = Number(m[0]);
  if (i < n) return no(`The grid says ${ncols} by ${nrows} cells but holds only ${i.toLocaleString('en-US')} values.`);
  let grid = {west, south, cellDeg: cellsize, cols: ncols, rows: nrows, values, nodata}, coarsened = 1;
  while (grid.cols * grid.rows > PAGE_MAX_CELLS) { grid = halve(grid); coarsened *= 2; }
  return {status: 'ok', grid: {...grid, values: Array.from(grid.values)}, coarsened};
}
/** Average each 2 x 2 block of cells that has data into one. */
function halve(g) {
  const cols = g.cols >> 1, rows = g.rows >> 1, values = new Float32Array(cols * rows);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    let sum = 0, k = 0;
    for (const i of [2 * r * g.cols + 2 * c, 2 * r * g.cols + 2 * c + 1, (2 * r + 1) * g.cols + 2 * c, (2 * r + 1) * g.cols + 2 * c + 1]) if (g.values[i] !== g.nodata) { sum += g.values[i]; k++; }
    values[r * cols + c] = k ? sum / k : g.nodata;
  }
  // The top-left cell stays the top-left: the grid's north edge does not move.
  return {west: g.west, south: g.south + (g.rows - 2 * rows) * g.cellDeg, cellDeg: g.cellDeg * 2, cols, rows, values, nodata: g.nodata};
}

/** A fictional piece of hill country, by formula: ridges, valleys and a tilt to the south. Not a real place. */
export function fictionalHills(size = 140, cellM = 30) {
  const values = [];
  for (let r = 0; r < size; r++) for (let c = 0; c < size; c++) {
    const x = c * cellM, y = (size - r) * cellM;
    values.push(Math.round((420 + 0.022 * y + 70 * Math.sin(x / 760 + 0.4) * Math.cos(y / 940) + 28 * Math.sin(x / 250 + 1) * Math.sin(y / 330) + 9 * Math.sin(x / 95) * Math.cos(y / 75)) * 10) / 10);
  }
  return {west: 0, south: 0, cellDeg: cellM / M_PER_DEG, cols: size, rows: size, values};
}

/** Shaded relief for drawing: at most `max` cells a side, each 0 (dark) to 255 (light), lit from the northwest. */
export function reliefShade(grid, max = 70) {
  const step = Math.max(1, Math.ceil(Math.max(grid.cols, grid.rows) / max)), cols = Math.floor(grid.cols / step), rows = Math.floor(grid.rows / step);
  const at = (r, c) => { const v = grid.values[Math.min(grid.rows - 1, r * step) * grid.cols + Math.min(grid.cols - 1, c * step)]; return v === grid.nodata ? NaN : v; };
  const dy = grid.cellDeg * step * M_PER_DEG, dx = dy * Math.cos((grid.south + grid.rows * grid.cellDeg / 2) * Math.PI / 180), shade = [];
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const z = at(r, c), e = at(r, c + 1), s = at(r + 1, c);
    if (Number.isNaN(z)) { shade.push(-1); continue; }
    const gx = ((Number.isNaN(e) ? z : e) - z) / dx, gy = ((Number.isNaN(s) ? z : s) - z) / dy; // slope east, and south
    shade.push(Math.max(0, Math.min(255, Math.round(178 + 900 * (gx + gy)))));
  }
  return {cols, rows, step, shade};
}

export const ELEVATION_DEFAULTS = {streamAreaHa: 15, saddles: 3, ridges: true};
const ELEVATION_NOTE = 'Chosen on dendriticforest.com for a first look; compare the lines with mapped streams or the ground, and record your own source';
/**
 * A landscape made of nothing but the lines the terrain gives: read like a package, so the rest of
 * the page works on it. It has no core areas, parcels or retained habitat until they are sketched
 * or mapped.
 */
export function elevationLandscape(grid, options, engine, name = 'Landscape from elevation', compare = null) {
  const o = {...ELEVATION_DEFAULTS, ...options};
  const lines = engine.linesFromElevation(grid, {streamAreaM2: o.streamAreaHa * 1e4, streamAreaSource: ELEVATION_NOTE, ridges: o.ridges, saddles: o.saddles});
  if (lines.status !== 'ok') return {status: 'unreadable', reasons: lines.reasons};
  const input = {boundary: [], parcels: [], coreAreas: [], retained: [], roads: [], water: [], crossings: [], treatments: [], streams: lines.streams, connectors: lines.connectors,
    params: {minWidthM: 100, minWidthSource: 'Chosen on dendriticforest.com for a first look; record the width your own species and source call for'}};
  const extent = [grid.west, grid.south, grid.west + grid.cols * grid.cellDeg, grid.south + grid.rows * grid.cellDeg];
  const source = {title: `Lines read from an elevation grid by ${lines.engine}`, notes: `Streams where at least ${o.streamAreaHa} ha drain. ${ELEVATION_NOTE}. Input ${lines.inputChecksum}.`};
  return {status: 'ok', name, generator: lines.engine, created: null, input, sources: {streams: source, connectors: source},
    counts: Object.fromEntries(LAYERS.map(k => [k, input[k]?.length ?? 0])),
    elevation: {options: o, summary: lines.summary, warnings: lines.warnings, limitations: lines.limitations, checksum: lines.inputChecksum,
      extent, relief: reliefShade(grid), ...agreementWith(lines.streams, compare, extent, engine)}};
}

export const AGREEMENT_TOLERANCE_M = 40;
/**
 * Where streams someone has mapped come with the elevation: how the engine's reading compares with
 * them (dfm-core's lineAgreement), and the mapped lines themselves for drawing. Empty when there is
 * nothing to compare with.
 */
function agreementWith(streams, compare, extent, engine) {
  if (!compare?.mapped?.length) return {};
  const a = engine.lineAgreement(streams, compare.mapped, {toleranceM: AGREEMENT_TOLERANCE_M, bbox: extent, edgeM: 4 * AGREEMENT_TOLERANCE_M});
  return {mapped: compare.mapped, attribution: compare.attribution ?? null, mappedSource: compare.source ?? null,
    agreement: a.status === 'ok' ? {toleranceM: a.toleranceM, mappedKm: Math.round(a.reference.lengthM / 100) / 10, mappedFound: a.reference.share, derivedOnMapped: a.lines.share} : null};
}
/** The real-terrain example as a grid and what to compare it with. */
export function realTerrain(T) {
  return {name: T.name, grid: {west: T.grid.west, south: T.grid.south, cellDeg: T.grid.cellDeg, cols: T.grid.cols, rows: T.grid.rows, values: T.grid.decimeters.map(v => v / 10)},
    compare: {mapped: T.mapped, attribution: T.sources.attribution, source: T.sources.mapped}, options: {streamAreaHa: 10}};
}

/**
 * Loops for the weak points (dfm-core placeLoops): links proposed, re-tested and kept only when they help.
 * Trimmed to what the page shows. A candidate link already in the plan is part of the input, not proposed again.
 */
export function runLoops(input, engine, {coveredOnly = false} = {}) {
  const taken = (input.connectors ?? []).filter(f => /^loop-\d+$/.test(idOf(f))).length;
  const r = engine.placeLoops({...input, treatments: []}, {coveredOnly, maxLinks: Math.max(1, Math.min(4, MAX_LOOPS - taken)), maxTrials: 14});
  if (r.status !== 'ok') return {status: r.status, reasons: r.reasons};
  return {status: 'ok', engine: r.engine, coveredOnly, before: r.before, after: r.after, trials: r.trials, dropped: r.dropped,
    proposals: r.proposals.map(p => ({id: idOf(p.feature), line: p.feature.geometry.coordinates, lengthM: p.lengthM, robustPairsGained: p.robustPairsGained, separationsRemoved: p.separationsRemoved, crosses: p.crosses, needsConsent: p.needsConsent})),
    unresolved: r.unresolved.map(u => ({location: u.location, pairs: u.separates.length, reason: u.reason})), limitations: r.limitations, disturbanceWidthM: r.parameters?.disturbanceWidthM ?? null};
}
