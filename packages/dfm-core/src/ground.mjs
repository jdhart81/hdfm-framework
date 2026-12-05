// Ground truth for a drafted spine: what is wooded today, and where roads can be crossed.
//
// deriveSpine drafts corridors from stream and link lines alone. Two questions follow before a
// draft can be read as a map of the land:
//
//   clipSpineToWooded(input)       which part of each drafted section stands on wooded ground today,
//                                  which part is a gap to restore, and what share of the wooded
//                                  ground the backbone takes;
//   crossingsFromInventory(input)  where streams cross roads, and what a bridge and culvert
//                                  inventory records at each place, as `crossings` features the
//                                  connectivity check and spineNetwork read directly.
//
// Both are additive: nothing in the check, the spine or the outlook reads them, so every existing
// result is unchanged.
//
// Invariants (tests in test/ground.test.mjs):
//   WG1 A clipped section lies inside its drafted section and inside the wooded layer: its area is
//       never more than either, and it keeps the section's own properties.
//   WG2 Clipped part + gap = drafted section. The two never overlap; areas close to within 1 m2
//       or one part in 10,000.
//   WG3 Every clipped section records wooded_m2, drafted_m2, wooded_share and the wooded layer's
//       source. A section with no wooded ground is left out of the features and named in the
//       summary. Gaps are returned separately with habitat: false: a gap is ground to restore,
//       never retained habitat, and clipping never assigns a core class (I6).
//   WG4 The wooded layer is polygons and must carry a source (params.woodedSource). Anything else
//       is 'incomplete' with reasons, never a thrown error (I7).
//   WG5 Totals are measured on unions, so ground where two sections overlap at a junction is
//       counted once. backboneShareOfWoodedGround = wooded backbone / all wooded ground, inside
//       the boundary when one is given.
//   WG6 A target band (params.targetShare [low, high] with targetShareSource) is reported as
//       below, within or above. It is a recorded planning figure; the result says it is not a
//       field-tested threshold.
//   XR1 A crossing is placed only where a stream line crosses a road line, at that point.
//   XR2 Passage never exceeds the evidence. 'verified' needs a recorded structure that passes
//       (a bridge, or a culvert rated 'full') with the date it was assessed; a recorded structure
//       without that is 'assumed'; a structure rated 'none' is 'none'.
//   XR3 Each structure matches at most one stream crossing, within params.matchM (default 30 m).
//       A record that says something about passage (a bridge, or a culvert rated full, partial or
//       none) is matched before one that does not, so a nearer unrated record never displaces a
//       rated one; within each group the nearest wins. Structures that match nothing are listed,
//       not dropped silently.
//   XR4 A stream crossing with no recorded structure gets params.unmatched: 'none' by default (the
//       road severs the corridor there), or 'assumed' when the steward says so. Each is listed for
//       a field check.
//   XR5 Every crossing is a valid `crossings` feature (dfm_id, passage from CROSSING_STATUS) and
//       records its stream, road, structure and source.
//   XR6 Missing or invalid inputs are 'incomplete' with reasons (I7).
//   I8  Deterministic; an input checksum and engine version are recorded.

import * as turf from './turf.mjs';
import {canonicalHashSync} from './hash.mjs';
import {isPoly, isLine, id, union, intersect, difference, areaM2, lineParts} from './geo.mjs';
import {CROSSING_STATUS} from './connectivity.mjs';

export const GROUND_VERSION = 'dfm-ground-0.4.0';
export const STRUCTURE_KINDS = ['bridge', 'culvert'];
export const PASSAGE_RATINGS = ['full', 'partial', 'none', 'unknown'];
export const GROUND_LIMITS = {sections: 2000, wooded: 5000, lines: 2000, structures: 5000};
const MIN_PIECE_M2 = 1, DEFAULT_MATCH_M = 30, MAX_MATCH_M = 200, SAME_PLACE_M = 1;

const WOODED_LIMITATIONS = [
  'Wooded ground is whatever the supplied layer maps as wooded on its date. It says nothing about stand age, condition or species.',
  'A wooded section is structural: it is not a claim about species movement, genetics, regulatory compliance or old-growth condition.',
  'A gap is ground a corridor would need restored. It is not retained habitat until trees stand on it.',
];
const CROSSING_LIMITATIONS = [
  'An inventory records a structure and how it was rated. Whether habitat continues under or through it is confirmed in the field.',
  'Streams and roads are matched as drawn. A stream or road missing from the layers has no crossing here.',
];

const list = (input, k, errors) => {
  const v = input[k];
  if (v == null) return [];
  if (!Array.isArray(v)) { errors.push(`${k} must be an array of GeoJSON features.`); return []; }
  for (const [i, f] of v.entries())
    if (!f || typeof f !== 'object' || !f.geometry || !Array.isArray(f.geometry.coordinates)) { errors.push(`${k}[${i}] must be a GeoJSON feature with geometry coordinates.`); return []; }
  return v;
};
const text = v => typeof v === 'string' && v.trim().length > 0;
const round = (v, d = 1) => Math.round(v * 10 ** d) / 10 ** d;
const share = (a, b) => (b > 0 ? Math.round((a / b) * 1e4) / 1e4 : null);

function run(version, input, emptyResult, body) {
  let base;
  try { base = {engine: version, inputChecksum: canonicalHashSync(input ?? null)}; }
  catch (e) { return {engine: version, inputChecksum: null, status: 'incomplete', reasons: [`Invalid input: ${e.message}`], warnings: [], ...emptyResult}; }
  try {
    const out = body();
    return out.errors ? {...base, status: 'incomplete', reasons: out.errors, warnings: [], ...emptyResult} : {...base, status: 'ok', reasons: [], ...out};
  } catch (e) {
    return {...base, status: 'incomplete', reasons: [`Geometry engine error: ${e.message}`], warnings: [], ...emptyResult};
  }
}

/**
 * Clip drafted spine sections to wooded ground (WG1-WG6).
 * @param {object} input - {sections, wooded, boundary?, params: {woodedSource, targetShare?,
 *   targetShareSource?}}. sections are polygons such as deriveSpine's features, each with a dfm_id.
 * @returns {object} {engine, inputChecksum, status, reasons, warnings, features, gaps, summary,
 *   limitations}. features are the wooded parts (for review as retained habitat); gaps are the
 *   unwooded parts, marked habitat: false.
 */
export function clipSpineToWooded(input) {
  const empty = {features: [], gaps: [], summary: null, limitations: WOODED_LIMITATIONS};
  return run(GROUND_VERSION, input, empty, () => {
    const errors = [];
    if (!input || typeof input !== 'object') return {errors: ['An input object is required.']};
    const sections = list(input, 'sections', errors), wooded = list(input, 'wooded', errors), boundary = list(input, 'boundary', errors);
    const p = input.params;
    if (p == null || typeof p !== 'object' || Array.isArray(p)) errors.push('params must be an object.');
    if (errors.length) return {errors};
    if (!sections.length) errors.push('sections are required: the drafted spine polygons to clip.');
    if (!wooded.length) errors.push('wooded is required: polygons of ground that is wooded today.');
    if (!text(p.woodedSource)) errors.push('params.woodedSource must record where the wooded layer comes from and its date.');
    if (sections.length > GROUND_LIMITS.sections) errors.push(`At most ${GROUND_LIMITS.sections} sections.`);
    if (wooded.length > GROUND_LIMITS.wooded) errors.push(`At most ${GROUND_LIMITS.wooded} wooded polygons; dissolve the layer first.`);
    for (const [k, fs] of [['sections', sections], ['wooded', wooded], ['boundary', boundary]])
      for (const [i, f] of fs.entries()) if (!isPoly(f)) errors.push(`${k}[${i}] must be a polygon.`);
    const ids = sections.map(id);
    if (ids.some(x => !x)) errors.push('Every section needs properties.dfm_id.');
    else if (new Set(ids).size !== ids.length) errors.push('Section IDs must be unique.');
    let target = null;
    if (p.targetShare != null) {
      const t = p.targetShare;
      if (!Array.isArray(t) || t.length !== 2 || !t.every(Number.isFinite) || !(t[0] >= 0 && t[0] <= t[1] && t[1] <= 1)) errors.push('params.targetShare must be [low, high] as shares between 0 and 1.');
      else if (!text(p.targetShareSource)) errors.push('params.targetShareSource must record where the target band comes from.');
      else target = {low: t[0], high: t[1], source: p.targetShareSource};
    }
    if (errors.length) return {errors};

    const warnings = [];
    const edge = boundary.length ? union(boundary) : null;
    const woodedAll = union(wooded), woodedIn = edge ? intersect(woodedAll, edge) : woodedAll;
    if (!woodedIn) return {errors: ['The wooded layer does not overlap the boundary.']};
    const features = [], gaps = [], unwooded = [];
    for (const f of [...sections].sort((a, b) => (id(a) < id(b) ? -1 : 1))) {
      const drafted = areaM2(f);
      const kept = intersect(f, woodedIn);
      const keptM2 = kept ? areaM2(kept) : 0;
      const gap = keptM2 >= MIN_PIECE_M2 ? difference(f, kept) : f;
      const gapM2 = gap ? areaM2(gap) : 0;
      if (keptM2 >= MIN_PIECE_M2) features.push({type: 'Feature', geometry: kept.geometry, properties: {
        ...f.properties, drafted_m2: round(drafted), wooded_m2: round(keptM2), wooded_share: share(keptM2, drafted), wooded_source: p.woodedSource,
      }});
      else unwooded.push(id(f));
      if (gapM2 >= MIN_PIECE_M2) gaps.push({type: 'Feature', geometry: gap.geometry, properties: {
        dfm_id: `gap-${id(f)}`, source_id: id(f), habitat: false, gap: true, gap_m2: round(gapM2),
        note: 'Unwooded part of a drafted corridor: ground to restore, not retained habitat.',
      }});
    }
    const draftedAll = areaM2(union(sections));
    const backbone = features.length ? areaM2(union(features)) : 0;
    const ground = areaM2(woodedIn);
    const ofGround = share(backbone, ground);
    if (unwooded.length) warnings.push(`${unwooded.length} drafted section${unwooded.length === 1 ? ' has' : 's have'} no wooded ground and ${unwooded.length === 1 ? 'is' : 'are'} left out: ${unwooded.join(', ')}.`);
    if (edge && areaM2(intersect(union(sections), edge)) < draftedAll - MIN_PIECE_M2) warnings.push('Part of the drafted spine lies outside the boundary; wooded ground is only counted inside it.');
    return {warnings, features, gaps, limitations: [...WOODED_LIMITATIONS, ...(target ? ['The target band is a recorded planning figure, not a field-tested threshold.'] : [])], summary: {
      sections: sections.length, sectionsWooded: features.length, sectionsUnwooded: unwooded,
      draftedM2: round(draftedAll), woodedBackboneM2: round(backbone), gapM2: round(Math.max(0, draftedAll - backbone)),
      woodedShareOfBackbone: share(backbone, draftedAll),
      woodedGroundM2: round(ground), backboneShareOfWoodedGround: ofGround, withinBoundary: Boolean(edge),
      target: target && ofGround != null ? {...target, position: ofGround < target.low ? 'below' : ofGround > target.high ? 'above' : 'within'} : null,
      woodedSource: p.woodedSource,
    }};
  });
}

/** Where two lon/lat segments cross (planar; exact enough over a road's width), or null. */
function segmentCrossing([a, b], [c, d]) {
  const rx = b[0] - a[0], ry = b[1] - a[1], sx = d[0] - c[0], sy = d[1] - c[1];
  const den = rx * sy - ry * sx;
  if (den === 0) return null;
  const t = ((c[0] - a[0]) * sy - (c[1] - a[1]) * sx) / den, u = ((c[0] - a[0]) * ry - (c[1] - a[1]) * rx) / den;
  return t >= 0 && t <= 1 && u >= 0 && u <= 1 ? [a[0] + t * rx, a[1] + t * ry] : null;
}
const meters = (a, b) => turf.rhumbDistance(a, b, {units: 'meters'});

/** XR2: the passage a structure record supports. */
function passageOf(s) {
  const {kind, passage_rating: rating, assessed_on: assessed} = s.properties;
  if (rating === 'none') return {passage: 'none', basis: `${kind} rated as no passage`};
  const passes = kind === 'bridge' ? rating == null || rating === 'full' : rating === 'full';
  if (passes && text(assessed)) return {passage: 'verified', basis: `${kind}${rating ? ' rated full' : ''}, assessed ${assessed}`};
  if (passes) return {passage: 'assumed', basis: `${kind} recorded without an assessment date`};
  return {passage: 'assumed', basis: `${kind} ${rating ? `rated ${rating}` : 'not rated'}`};
}

/**
 * Crossings from a bridge and culvert inventory (XR1-XR6).
 * @param {object} input - {streams, roads, structures, params?: {structuresSource?, matchM?,
 *   unmatched?: 'none'|'assumed'}}. streams and roads are lines with a dfm_id. structures are
 *   points with dfm_id, kind ('bridge'|'culvert'), optional passage_rating ('full'|'partial'|
 *   'none'|'unknown') and assessed_on, and a source (their own, or params.structuresSource).
 * @returns {object} {engine, inputChecksum, status, reasons, warnings, crossings, summary,
 *   limitations}. crossings is ready to use as the `crossings` layer.
 */
export function crossingsFromInventory(input) {
  const empty = {crossings: [], summary: null, limitations: CROSSING_LIMITATIONS};
  return run(GROUND_VERSION, input, empty, () => {
    const errors = [];
    if (!input || typeof input !== 'object') return {errors: ['An input object is required.']};
    const streams = list(input, 'streams', errors), roads = list(input, 'roads', errors), structures = list(input, 'structures', errors);
    if (input.params != null && (typeof input.params !== 'object' || Array.isArray(input.params))) errors.push('params must be an object.');
    if (errors.length) return {errors};
    const p = input.params ?? {};
    const matchM = p.matchM ?? DEFAULT_MATCH_M, unmatched = p.unmatched ?? 'none';
    if (!(Number.isFinite(matchM) && matchM >= 1 && matchM <= MAX_MATCH_M)) errors.push(`params.matchM must be between 1 and ${MAX_MATCH_M} m.`);
    if (!['none', 'assumed'].includes(unmatched)) errors.push("params.unmatched must be 'none' or 'assumed'.");
    if (!streams.length) errors.push('streams are required.');
    if (!roads.length) errors.push('roads are required.');
    if (streams.length + roads.length > GROUND_LIMITS.lines) errors.push(`At most ${GROUND_LIMITS.lines} stream and road lines.`);
    if (structures.length > GROUND_LIMITS.structures) errors.push(`At most ${GROUND_LIMITS.structures} structures.`);
    for (const [k, fs] of [['streams', streams], ['roads', roads]]) {
      for (const [i, f] of fs.entries()) {
        if (!isLine(f)) errors.push(`${k}[${i}] must be a line.`);
        else if (!id(f)) errors.push(`${k}[${i}] needs properties.dfm_id.`);
      }
      const ids = fs.map(id).filter(Boolean);
      if (new Set(ids).size !== ids.length) errors.push(`${k} IDs must be unique.`);
    }
    for (const [i, s] of structures.entries()) {
      const q = s.properties ?? {}, name = id(s) || `[${i}]`;
      if (s.geometry.type !== 'Point' || !s.geometry.coordinates.slice(0, 2).every(Number.isFinite)) { errors.push(`structures[${i}] must be a point.`); continue; }
      if (!id(s)) errors.push(`structures[${i}] needs properties.dfm_id.`);
      if (!STRUCTURE_KINDS.includes(q.kind)) errors.push(`Structure ${name} needs a kind: ${STRUCTURE_KINDS.join(' or ')}.`);
      if (q.passage_rating != null && !PASSAGE_RATINGS.includes(q.passage_rating)) errors.push(`Structure ${name} passage_rating must be one of: ${PASSAGE_RATINGS.join(', ')}.`);
      if (q.assessed_on != null && !text(q.assessed_on)) errors.push(`Structure ${name} assessed_on must be a date.`);
      if (!text(q.source) && !text(p.structuresSource)) errors.push(`Structure ${name} needs a source (its own, or params.structuresSource).`);
    }
    const sids = structures.map(id).filter(Boolean);
    if (new Set(sids).size !== sids.length) errors.push('Structure IDs must be unique.');
    if (errors.length) return {errors};

    // XR1: every place a stream line crosses a road line.
    const places = [];
    const sorted = fs => [...fs].sort((a, b) => (id(a) < id(b) ? -1 : 1));
    for (const s of sorted(streams)) for (const r of sorted(roads)) {
      const [sw, ss, se, sn] = turf.bbox(s), [rw, rs, re, rn] = turf.bbox(r);
      if (sw > re || rw > se || ss > rn || rs > sn) continue;
      for (const sc of lineParts(s)) for (const rc of lineParts(r))
        for (let i = 0; i + 1 < sc.length; i++) for (let j = 0; j + 1 < rc.length; j++) {
          const at = segmentCrossing([sc[i], sc[i + 1]], [rc[j], rc[j + 1]]);
          if (at && !places.some(q => q.stream === id(s) && q.road === id(r) && meters(q.at, at) < SAME_PLACE_M)) places.push({at, stream: id(s), road: id(r)});
        }
    }
    // XR3: nearest structure first, each used once.
    const pairs = [];
    for (const [pi, place] of places.entries()) for (const s of structures) {
      const d = meters(place.at, s.geometry.coordinates);
      if (d <= matchM) pairs.push({pi, s, d});
    }
    const silent = s => (s.properties.kind === 'bridge' || ['full', 'partial', 'none'].includes(s.properties.passage_rating) ? 0 : 1);
    pairs.sort((a, b) => silent(a.s) - silent(b.s) || a.d - b.d || (id(a.s) < id(b.s) ? -1 : id(a.s) > id(b.s) ? 1 : a.pi - b.pi));
    const used = new Set();
    for (const {pi, s, d} of pairs) {
      if (places[pi].structure || used.has(id(s))) continue;
      places[pi].structure = s; places[pi].matchM = d; used.add(id(s));
    }
    const warnings = [], crossings = [];
    const count = Object.fromEntries(CROSSING_STATUS.map(k => [k, 0]));
    const toCheck = [];
    for (const [n, place] of places.entries()) {
      const s = place.structure;
      const {passage, basis} = s ? passageOf(s) : {passage: unmatched, basis: 'no structure recorded in the inventory at this crossing'};
      count[passage]++;
      const dfmId = `crossing-${place.stream}-${place.road}-${n + 1}`;
      if (!s || passage !== 'verified') toCheck.push(dfmId);
      crossings.push({type: 'Feature', geometry: {type: 'Point', coordinates: place.at}, properties: {
        dfm_id: dfmId, passage, passage_basis: basis, stream_id: place.stream, road_id: place.road,
        structure_id: s ? id(s) : null, structure_kind: s ? s.properties.kind : null, match_m: s ? round(place.matchM) : null,
        source: s ? (text(s.properties.source) ? s.properties.source : p.structuresSource) : 'Stream and road lines as drawn',
      }});
    }
    const loose = structures.filter(s => !used.has(id(s))).map(id).sort();
    if (!places.length) warnings.push('No stream crosses a road in these layers.');
    if (loose.length) warnings.push(`${loose.length} structure${loose.length === 1 ? '' : 's'} within no ${matchM} m of a stream crossing: ${loose.slice(0, 20).join(', ')}${loose.length > 20 ? ', ...' : ''}. Check that the stream or road is in the layers.`);
    if (count.none && unmatched === 'none') warnings.push('A stream crossing with no recorded structure is treated as no passage: the road severs the corridor there until a structure is recorded.');
    return {warnings, crossings, limitations: CROSSING_LIMITATIONS, summary: {
      streamCrossings: places.length, ...count, withStructure: places.filter(q => q.structure).length,
      structures: structures.length, structuresUnmatched: loose, toFieldCheck: toCheck, matchM, unmatched,
    }};
  });
}
