// Time, climate and build-out for the old-growth spine (DFM Build Spec, "Old-growth spine").
//
//   projectSpine(input, {years})   at each milestone year: core pairs linked through committed
//                                  habitat, and through habitat at old-growth age
//   climateRoutes(input, check?)   for each core, the coolest core or exit it can reach through
//                                  links that hold after the plan
//   buildOutFrontier(input)        neighbors whose land would extend the committed spine: the
//                                  links each would complete and its direction
//
// Invariants (tests in test/outlook.test.mjs):
//   PJ1 Commitment by year. A parcel counts from its consent_year when consent covers it (no
//       year: from params.ageAsOfYear; never later than it), or from its planned_year, which must be
//       after params.ageAsOfYear, when it plans to join. Consent never lapses in a projection;
//       revocation is a present-tense change the check handles.
//   PJ2 The proposed treatment units apply at every milestone, to links and to the areas reported.
//   PJ3 Old-growth age at year Y: stand_age + (Y - params.ageAsOfYear) >= params.oldGrowthAgeYears,
//       which needs a recorded source. A remnant (remnant: true with remnant_source: never plowed
//       or clear-cut) is at old-growth age in every year. Where features overlap, the youngest
//       recorded age applies, and a feature with neither an age nor remnant status counts as young
//       there and never as old. That applies to core areas too: a core is a link's endpoint whatever
//       its age, but a path runs only through old-age habitat. Age is reported, never condition (I6).
//   PJ4 Nesting: links at old-growth age ⊆ committed links ⊆ links after the plan, every year.
//   PJ5 Monotone in time: committed and old-growth-age links never decrease from one milestone to
//       the next (no loss to fire, storm, conversion or a new road is predicted).
//   CL1 Climate routes use only the links the check finds after the plan, chained through linked
//       cores. A supplied check must match the input's checksum; otherwise it is recomputed.
//   CL2 A core without temp_c is 'unknown'. Temperatures need params.coreTempSource; a warming
//       target (params.climateWarmingC) needs params.climateSource.
//   CL3 'route': a reachable core or exit is cooler by at least the warming target (by any amount
//       if no target is set); 'short': cooler, but by less; 'none': nothing reachable is cooler
//       although a cooler core or exit exists; 'coolest': every core has a temperature and nothing
//       is cooler; 'unknown': missing temperatures leave it undecided. 'none', 'short' and
//       'unknown' are flagged.
//   CL4 Exits (input.exits) are where the spine continues into a neighboring landscape, each with
//       the temp_c of the ground it leads to. In flat country cooler ground is usually beyond one
//       landscape, so routes chain across landscapes through exits. A core reaches an exit by the
//       same rule as another core (minimum width, stepping stones, half the exit remaining), on the
//       habitat after the plan. Exits end routes; they never pass one on and get no status.
//   FR1 Frontier parcels have no covering consent, hold mapped spine (retained habitat; only the
//       features marked spine when any are), and that spine touches the committed spine. With no
//       committed spine yet, every parcel holding spine is listed, without a direction.
//   FR2 Each lists the core pairs that would become linked through committed forest if it alone
//       joined now, its spine area, and its direction from the committed piece it adjoins.
//   FR3 Ordered by links completed, then spine area, then ID. Parcel IDs must be unique.
//   O1 Stand origin. Retained habitat and cores may record stand_origin: 'natural', 'planted' or
//      'plantation' (STAND_ORIGINS, as defined in FAO's Global Forest Resources Assessment), with
//      origin_source. Any other value, or an origin without a source, is 'incomplete'.
//   O2 A plantation never reaches old-growth age, whatever its stand_age: it never counts as old,
//      and where it overlaps other habitat it carves the old-age area like a younger stand (PJ3).
//      A remnant (never plowed or clear-cut) cannot also be a plantation; that is 'incomplete'.
//   O3 Native composition. native_share is the share (0-1) of a feature's cover or basal area in
//      species native to the place, with composition_source. With params.nativeShareMin (0-1,
//      with nativeShareSource), habitat counts at old-growth age only where it records a
//      native_share at or above it; habitat without a recorded share never counts as old.
//   O4 Structure is unchanged: stand origin and native share are never read by the check, the
//      spine network, climate routes or the frontier. They change what the spine can become in a
//      projection, not whether a link holds today.
//   O5 Each milestone reports plantationM2 (committed habitat outside cores recorded as plantation)
//      when any feature records stand_origin, and belowNativeShareM2 (committed habitat outside
//      cores that does not record a native_share at or above the minimum) when
//      params.nativeShareMin is set. Old-age links still nest and never decrease (PJ4, PJ5).
//   O6 Additive: without stand_origin, native_share or params.nativeShareMin, results are identical
//      to outlook 0.2.0 apart from the version string.
//   CM1 Commitment records. A parcel with covering consent may record consent_instrument (one of
//       COMMITMENT_INSTRUMENTS) with a consent_ref and exactly one of consent_term_years (whole
//       years, 1 to 1,000) or consent_permanent: true. An instrument without a term, a term without
//       an instrument, both a term and permanent, or any of them on a parcel without covering
//       consent, is 'incomplete'.
//   CM2 "Committed" means an instrument and a term are recorded. Covering consent without them is
//       'consent-only': it counts for the check, the projection and the frontier as before, and is
//       never called committed here. A term that ended on or before params.ageAsOfYear is 'lapsed'.
//   CM3 A term runs from consent_year (else params.ageAsOfYear) and ends at the start of
//       consent_year + consent_term_years: the parcel counts in every year before that one.
//   CM4 The timeline starts at params.ageAsOfYear and has one entry for each year a term ends.
//       Each lists the parcels still under a recorded commitment, the spine they hold, and the core
//       pairs linked through that ground with the treatment units applied. Links nest inside the
//       links after the plan, and parcels, spine and links never increase along the timeline: no
//       renewal and no new joining is predicted.
//   CM5 With params.oldGrowthAgeYears, each committed parcel reports how much of its spine reaches
//       old-growth age before its term ends (PJ3, O2 and O3 apply; for a permanent commitment, all
//       of it that records an age or remnant status and can ever qualify), how much does not, and
//       how much records no age. Age is reported, never condition.
//   CM6 Additive: these records are never read by the check, the spine network, the projection,
//       climate routes or the frontier.
//   PS1 Parcel shares list every parcel once, in ID order, with its area, the kept ground inside it
//       (retained habitat and core areas, as mapped, before any treatment), the spine inside it
//       (features marked spine: true when any are; else all retained habitat) and its consent.
//   PS2 share is kept ground over parcel area. With params.retainedShareBand ([min, max], shares
//       between 0 and 1, with retainedShareBandSource) each parcel and the total also report
//       'below', 'within' or 'above'. Without it no band is judged.
//   PS3 The total is measured on the union of the parcels, so ground two parcels share is counted
//       once; where parcels overlap by more than 1 m² a warning names how many do.
//   PS4 Additive, and structure only: nothing here says what a share is worth or costs.
//   I7, I8 Invalid inputs return 'incomplete' with reasons; results are deterministic.

import * as turf from './turf.mjs';
import {canonicalHashSync} from './hash.mjs';
import {id, isPoly, union, intersect, difference, areaM2, buffer, parts, centroid, compass} from './geo.mjs';
import {validateInput, effectiveHabitat, linkedPairs, pairObj, checkConnectivitySync, gapOf, LIMITS, STAND_ORIGINS} from './connectivity.mjs';

export const OUTLOOK_VERSION = 'dfm-outlook-0.4.0';
const MAX_MILESTONES = 12;
/** Instruments a commitment may be recorded under (CM1). What each is worth in law is for the parties and their counsel. */
export const COMMITMENT_INSTRUMENTS = ['easement', 'covenant', 'carbon-contract', 'program-plan', 'co-op-pledge'];
const MAX_TERM_YEARS = 1000, MAX_TERM_ENDS = 24;
const isYear = y => Number.isInteger(y) && y >= 1800 && y <= 3000;
const hasText = s => typeof s === 'string' && s.trim().length > 0;
const byId = (a, b) => (id(a) < id(b) ? -1 : id(a) > id(b) ? 1 : 0);
const hasAge = f => Number.isFinite(f?.properties?.stand_age);
/** Never plowed or clear-cut, as recorded: at old-growth age in every year (PJ3). */
const isRemnant = f => f?.properties?.remnant === true;
const hasAgeRecord = f => hasAge(f) || isRemnant(f);
/** Planted, intensively managed, one or two species, even-aged, regularly spaced: never old (O2). */
const isPlantation = f => f?.properties?.stand_origin === 'plantation';
const hasOrigin = f => f?.properties?.stand_origin != null;
const hasNativeShare = f => Number.isFinite(f?.properties?.native_share);
/** O3: with a minimum native share, only habitat that records one at or above it can count as old. */
const meetsNative = (f, min) => min == null || (hasNativeShare(f) && f.properties.native_share >= min);

/** Feature IDs for a warning: the first ten, then how many more. */
function names(features) {
  const ids = features.map(f => id(f) || '(no id)');
  return ids.length > 10 ? `${ids.slice(0, 10).join(', ')} and ${ids.length - 10} more` : ids.join(', ');
}

/** Clip features to an area, keeping their properties. */
function clip(features, area) {
  if (!area) return [];
  const out = [];
  for (const f of features) {
    const g = intersect(f, area);
    if (g) out.push({type: 'Feature', geometry: g.geometry, properties: f.properties});
  }
  return out;
}

/** Start the result: checksum first, so even malformed input gets a well-formed answer. */
function begin(engine, payload) {
  try { return {engine, inputChecksum: canonicalHashSync(payload ?? null)}; }
  catch { return {engine, inputChecksum: null}; }
}

/** Shared checks: the connectivity input, then (where parcels matter) unique parcel IDs. Never throws (I7). */
function validateBase(input, {parcels = true} = {}) {
  try {
    const v = validateInput(input);
    const ids = parcels ? (input?.parcels ?? []).map(id) : [];
    if (ids.some(x => !x)) v.errors.push('Every parcel needs properties.dfm_id.');
    else if (new Set(ids).size !== ids.length) v.errors.push('Parcel IDs must be unique.');
    return v;
  } catch (e) {
    return {errors: [`Invalid input: ${e.message}`], warnings: [], cores: []};
  }
}

/**
 * Habitat and links through the layers inside `area`, with the plan's treatment units applied.
 * Memoized by key. Returns {habitat, pairs}.
 */
function linker(input, cores) {
  const cache = new Map();
  const run = (key, retained, coreAreas, coreHabitat = null) => {
    if (cache.has(key)) return cache.get(key);
    let habitat = null, pairs = [];
    if (retained.length || coreAreas.length) {
      const e = effectiveHabitat({...input, retained, coreAreas}, input.treatments ?? [], []);
      habitat = e.habitat;
      pairs = linkedPairs(habitat, cores, input.params.minWidthM, {coreHabitat: coreHabitat ?? habitat, gapM: gapOf(input.params), barrier: e.barrier}).pairs;
    }
    const out = {habitat, pairs};
    cache.set(key, out);
    return out;
  };
  return {
    committed: (key, area) => run(`c:${key}`, clip(input.retained, area), clip(input.coreAreas, area)),
    // Paths only through old-age habitat (youngest age wins where features overlap); endpoints are
    // measured against the committed habitat, so a core need not itself be old to be reached.
    old: (key, area, qualifies, committedHabitat) => {
      const all = [...input.retained, ...input.coreAreas];
      const oldArea = difference(union(clip(all.filter(qualifies), area)), union(clip(all.filter(f => !qualifies(f)), area)));
      const retained = oldArea ? [{type: 'Feature', geometry: oldArea.geometry, properties: {}}] : [];
      return run(`o:${key}`, retained, [], committedHabitat);
    },
  };
}

/** Projection-specific checks on top of the connectivity input checks. */
function validateProjection(input, years, errors, warnings) {
  const p = input?.params ?? {};
  if (!isYear(p.ageAsOfYear)) errors.push('params.ageAsOfYear must be the year (1800-3000) that ages and consent are recorded for.');
  if (p.oldGrowthAgeYears != null) {
    if (!(Number.isFinite(p.oldGrowthAgeYears) && p.oldGrowthAgeYears > 0 && p.oldGrowthAgeYears <= 2000)) errors.push('params.oldGrowthAgeYears must be an age in years between 0 and 2,000.');
    if (!hasText(p.oldGrowthAgeSource)) errors.push('params.oldGrowthAgeSource must record where the old-growth age threshold comes from.');
  }
  if (!Array.isArray(years) || !years.length) errors.push('Milestone years are required: pass {years} or set params.milestoneYears.');
  else {
    if (years.length > MAX_MILESTONES) errors.push(`Use at most ${MAX_MILESTONES} milestone years.`);
    for (const y of years) if (!isYear(y)) errors.push(`Milestone ${y} is not a year between 1800 and 3000.`);
    for (let i = 1; i < years.length; i++) if (!(years[i] > years[i - 1])) errors.push('Milestone years must increase.');
    if (isYear(p.ageAsOfYear) && years.some(y => y < p.ageAsOfYear)) errors.push(`Milestone years must be ${p.ageAsOfYear} (params.ageAsOfYear) or later; the projection runs forward only.`);
  }
  if (p.nativeShareMin != null) {
    if (!(Number.isFinite(p.nativeShareMin) && p.nativeShareMin > 0 && p.nativeShareMin <= 1)) errors.push('params.nativeShareMin must be a share above 0 and at most 1, such as 0.9 for nine-tenths native.');
    if (!hasText(p.nativeShareSource)) errors.push('params.nativeShareSource must record where the minimum native share comes from, such as a state natural community classification or a co-op policy.');
  }
  for (const f of [...(input?.retained ?? []), ...(input?.coreAreas ?? [])]) {
    const pr = f?.properties ?? {}, a = pr.stand_age, rem = pr.remnant, name = id(f) || '(no id)';
    if (a != null && !(Number.isFinite(a) && a >= 0 && a <= 3000)) errors.push(`Feature ${name} has stand_age ${a}; use an age in years from 0 to 3,000.`);
    if (rem != null && typeof rem !== 'boolean') errors.push(`Feature ${name} remnant must be true or false.`);
    else if (rem === true && !hasText(pr.remnant_source)) errors.push(`Feature ${name} is marked remnant; record remnant_source, such as a survey or land record showing it was never plowed or clear-cut.`);
    else if (rem === true && a != null) warnings.push(`Feature ${name} is marked remnant and also records stand_age ${a}; remnant status applies.`);
    // O1, O2: how the habitat was established, with its source.
    if (pr.stand_origin != null) {
      if (!STAND_ORIGINS.includes(pr.stand_origin)) errors.push(`Feature ${name} has stand_origin "${pr.stand_origin}"; use ${STAND_ORIGINS.join(', ')}.`);
      else if (!hasText(pr.origin_source)) errors.push(`Feature ${name} records stand_origin; record origin_source, such as a stand inventory or planting record.`);
      else if (pr.stand_origin === 'plantation' && rem === true) errors.push(`Feature ${name} is marked both remnant (never plowed or clear-cut) and plantation; it cannot be both.`);
    }
    // O3: native composition, with its source.
    if (pr.native_share != null) {
      if (!(Number.isFinite(pr.native_share) && pr.native_share >= 0 && pr.native_share <= 1)) errors.push(`Feature ${name} has native_share ${pr.native_share}; use a share from 0 to 1.`);
      else if (!hasText(pr.composition_source)) errors.push(`Feature ${name} records native_share; record composition_source, such as a vegetation survey or stand inventory.`);
    }
  }
  for (const f of input?.parcels ?? []) {
    const pr = f?.properties ?? {}, name = id(f) || '(no id)';
    if (pr.consent_year != null) {
      if (!isYear(pr.consent_year)) errors.push(`Parcel ${name} consent_year must be a year.`);
      else if (pr.consent !== 'covered') errors.push(`Parcel ${name} has a consent_year but its consent is not 'covered'.`);
      else if (isYear(p.ageAsOfYear) && pr.consent_year > p.ageAsOfYear) errors.push(`Parcel ${name} has covering consent from ${pr.consent_year}, after params.ageAsOfYear ${p.ageAsOfYear}; use planned_year for a future join.`);
    }
    if (pr.planned_year != null) {
      if (!isYear(pr.planned_year)) errors.push(`Parcel ${name} planned_year must be a year.`);
      else if (pr.consent !== 'covered' && isYear(p.ageAsOfYear) && pr.planned_year <= p.ageAsOfYear) errors.push(`Parcel ${name} plans to join in ${pr.planned_year}, not after params.ageAsOfYear ${p.ageAsOfYear}; a parcel that has joined needs covering consent.`);
    }
  }
}

/**
 * Project the spine forward (PJ1-PJ5, O1-O6).
 * @param {object} input - connectivity input plus params.ageAsOfYear, optional
 *   params.oldGrowthAgeYears + oldGrowthAgeSource, params.milestoneYears, params.nativeShareMin +
 *   nativeShareSource; retained features and cores may carry stand_age, remnant, stand_origin
 *   (+ origin_source) and native_share (+ composition_source); parcels may carry consent_year
 *   (covered) or planned_year (joining later).
 * @param {{years?: number[]}} [options] milestone years (default params.milestoneYears)
 * Areas are retained habitat outside core areas, after the plan's treatment units, roads and open water.
 */
export function projectSpine(input, {years} = {}) {
  const list = years ?? input?.params?.milestoneYears;
  const base = begin(OUTLOOK_VERSION, {input: input ?? null, years: list ?? null});
  const {errors, warnings, cores} = validateBase(input);
  if (!errors.length) validateProjection(input, list, errors, warnings);
  if (errors.length) return {...base, status: 'incomplete', reasons: errors, warnings};
  try {
    const p = input.params, asOf = p.ageAsOfYear, ogAge = p.oldGrowthAgeYears ?? null, nMin = p.nativeShareMin ?? null;
    const parcels = (input.parcels ?? []).slice().sort(byId);
    const startOf = f => (f.properties?.consent === 'covered' ? (f.properties.consent_year ?? asOf) : (f.properties?.planned_year ?? null));
    if (!parcels.length) warnings.push('No parcels are mapped, so nothing is committed and no link is projected.');
    for (const f of parcels) if (f.properties?.consent === 'covered' && f.properties.planned_year != null) warnings.push(`Parcel ${id(f)} already has covering consent; its planned_year is ignored.`);
    if (ogAge == null) warnings.push('params.oldGrowthAgeYears is not set, so only committed links are projected.');
    else if (![...input.retained, ...input.coreAreas].some(hasAgeRecord)) warnings.push('No retained habitat or core records a stand_age or remnant status, so no habitat reaches old-growth age in the projection.');
    // O2, O3: what can never count as old, named once.
    const everything = [...input.retained, ...input.coreAreas];
    const tracksOrigin = everything.some(hasOrigin);
    const plantations = everything.filter(isPlantation);
    const short = nMin == null ? [] : everything.filter(f => !meetsNative(f, nMin));
    if (plantations.length) warnings.push(`${names(plantations)} ${plantations.length === 1 ? 'is' : 'are'} recorded as plantation, which never counts at old-growth age whatever its stand_age.`);
    if (short.length) warnings.push(`${names(short)} ${short.length === 1 ? 'does' : 'do'} not record a native_share of at least ${nMin} (params.nativeShareMin), so ${short.length === 1 ? 'it never counts' : 'they never count'} at old-growth age.`);

    const links = linker(input, cores);
    const coresUnion = union(input.coreAreas);
    const outsideCores = h => areaM2(difference(h, coresUnion));
    const eAfter = effectiveHabitat(input, input.treatments ?? [], []);
    const after = new Set(linkedPairs(eAfter.habitat, cores, p.minWidthM, {gapM: gapOf(p), barrier: eAfter.barrier}).pairs);
    const unknownGross = union(input.retained.filter(f => !hasAgeRecord(f)));
    const plantationGross = plantations.length ? union(plantations) : null;
    const shortGross = short.length ? union(short) : null;
    const conflicts = [];
    const milestones = [];
    let prevCommitted = new Set(), prevOld = new Set();
    for (const year of list) {
      const joined = parcels.filter(f => { const s = startOf(f); return s != null && s <= year; });
      const joinedKey = joined.map(id).join(',');
      const area = joined.length ? union(joined) : null;
      const committed = links.committed(joinedKey, area);
      // PJ4: a pair cannot be linked through part of the habitat unless it is linked through all of it.
      const anomalies = [];
      const committedPairs = committed.pairs.filter(k => after.has(k) || (anomalies.push(k), false));
      let old = null;
      if (ogAge != null) {
        // PJ3 by recorded age; O2 a plantation never qualifies; O3 nor does habitat below the native share.
        const ageQualifies = f => isRemnant(f) || (hasAge(f) && f.properties.stand_age + (year - asOf) >= ogAge);
        const qualifies = f => ageQualifies(f) && !isPlantation(f) && meetsNative(f, nMin);
        const all = everything;
        const young = union(all.filter(f => hasAgeRecord(f) && !ageQualifies(f)));
        if (young && areaM2(intersect(union(all.filter(ageQualifies)), young)) >= 1) conflicts.push(year);
        const keep = all.map((f, i) => (qualifies(f) ? i : -1)).filter(i => i >= 0).join(',');
        const r = links.old(`${joinedKey}:${keep}`, area, qualifies, committed.habitat);
        old = {pairs: r.pairs.filter(k => committedPairs.includes(k) || (anomalies.push(k), false)), m2: outsideCores(r.habitat)};
      }
      if (anomalies.length) warnings.push(`Year ${year}: ${[...new Set(anomalies)].join(', ')} linked only within numerical tolerance through part of the habitat; not counted.`);
      const cSet = new Set(committedPairs), oSet = new Set(old?.pairs ?? []);
      if ([...prevCommitted].some(k => !cSet.has(k)) || [...prevOld].some(k => !oSet.has(k))) warnings.push(`Year ${year}: a link projected earlier is missing; check consent and planned years.`);
      prevCommitted = cSet; prevOld = oSet;
      const milestone = {
        year, committedParcels: joined.map(id), committedLinks: committedPairs.map(pairObj), committedM2: outsideCores(committed.habitat),
        oldGrowthAgeLinks: old ? old.pairs.map(pairObj) : null, oldGrowthAgeM2: old ? old.m2 : null,
        unknownAgeM2: unknownGross && committed.habitat ? outsideCores(intersect(committed.habitat, unknownGross)) : 0,
      };
      // O5: reported only when recorded, so results without these records are unchanged (O6).
      if (tracksOrigin) milestone.plantationM2 = plantationGross && committed.habitat ? outsideCores(intersect(committed.habitat, plantationGross)) : 0;
      if (nMin != null) milestone.belowNativeShareM2 = shortGross && committed.habitat ? outsideCores(intersect(committed.habitat, shortGross)) : 0;
      milestones.push(milestone);
    }
    if (conflicts.length) warnings.push(`Features with different recorded ages overlap (milestones ${conflicts.join(', ')}); the youngest age applies where they overlap.`);
    return {
      ...base, status: 'ok', reasons: [], warnings: [...new Set(warnings)],
      parameters: {ageAsOfYear: asOf, oldGrowthAgeYears: ogAge, oldGrowthAgeSource: p.oldGrowthAgeSource ?? null, minWidthM: p.minWidthM, ...(nMin != null ? {nativeShareMin: nMin, nativeShareSource: p.nativeShareSource} : {})},
      linkedAfter: [...after].sort().map(pairObj),
      milestones,
      assumptions: [
        'Woodlots join in the years recorded (consent_year, planned_year) and consent does not lapse.',
        `Recorded ages grow one year per year from ${asOf} and remnants stay at old-growth age; no loss to fire, storm, pests, conversion or a new road is predicted.`,
        'The proposed treatment units apply at every milestone.',
      ],
      limitations: [
        'Old-growth age means a recorded age at or above the threshold, or recorded remnant status; where features overlap the youngest age applies, and features with neither never count. Old-growth condition needs field evidence.',
        'Areas are retained habitat outside core areas, after the treatment units, roads and open water.',
        gapOf(p) ? `Structural connectivity at the minimum width, with stepping stones up to ${gapOf(p)} m apart; not species movement or genetics.` : 'Structural connectivity at the minimum width only; not species movement or genetics.',
        ...(tracksOrigin ? ['Stand origin is as recorded: a plantation never counts at old-growth age; planted and naturally regenerating habitat count by recorded age.'] : []),
        ...(nMin != null ? [`Native share is as recorded: habitat counts at old-growth age only where at least ${nMin} of its cover or basal area is recorded as native species.`] : []),
      ],
    };
  } catch (e) {
    return {...base, status: 'incomplete', reasons: [`Geometry engine error: ${e.message}`], warnings: [...new Set(warnings)]};
  }
}

/** Exits (CL4): polygons where the spine leaves the landscape, each with the temp_c it leads to. */
function readExits(input, errors) {
  const list = input.exits ?? [];
  if (!Array.isArray(list)) { errors.push('exits must be an array of GeoJSON features.'); return []; }
  const coreIds = new Set((input.coreAreas ?? []).map(id)), out = [];
  for (const [i, f] of list.entries()) {
    if (!f?.geometry || !Array.isArray(f.geometry.coordinates) || !isPoly(f)) { errors.push(`exits[${i}] must be a polygon where the spine leaves the landscape.`); continue; }
    const x = id(f);
    if (!x || x.includes('|')) { errors.push(`exits[${i}] needs properties.dfm_id without a "|" character.`); continue; }
    if (coreIds.has(x)) { errors.push(`Exit ${x} has the same ID as a core area.`); continue; }
    const t = f.properties?.temp_c;
    if (!(Number.isFinite(t) && t >= -60 && t <= 60)) { errors.push(`Exit ${x} needs temp_c: the temperature of the ground the spine continues into, in °C between -60 and 60.`); continue; }
    let lonLat = true;
    turf.coordEach(f, c => { if (!(Math.abs(c[0]) <= 180 && Math.abs(c[1]) <= 85)) lonLat = false; });
    if (!lonLat || !turf.booleanValid(f)) { errors.push(`Exit ${x} needs valid WGS84 polygon geometry.`); continue; }
    out.push({id: x, feature: f, tempC: t, toward: hasText(f.properties.toward) ? f.properties.toward : null});
  }
  if (new Set(out.map(e => e.id)).size !== out.length) errors.push('Exit IDs must be unique.');
  if (out.length) {
    // Exits sit at the landscape's edge, so the landscape with its exits keeps the engine's extent limit.
    const layers = ['coreAreas', 'retained', 'roads', 'water', 'crossings', 'treatments', 'parcels'].flatMap(k => input[k] ?? []).filter(f => f?.geometry);
    const [w, s, e, n] = turf.bbox(turf.featureCollection([...layers, ...out.map(x => x.feature)]));
    if (e - w > LIMITS.extentDegrees || n - s > LIMITS.extentDegrees) errors.push(`With its exits the landscape spans more than ${LIMITS.extentDegrees}° (about 50 km); draw each exit where the spine leaves the mapped landscape.`);
  }
  return out.sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
}

/**
 * Climate routes for each core (CL1-CL4).
 * @param {object} input - connectivity input; cores may carry temp_c (with params.coreTempSource);
 *   optional params.climateWarmingC (degrees C) with params.climateSource; optional exits
 *   (polygons with dfm_id, temp_c and toward) where the spine continues into the next landscape.
 * @param {object} [check] - a checkConnectivity result for this same input, to avoid recomputing.
 */
export function climateRoutes(input, check = null) {
  const base = begin(OUTLOOK_VERSION, input);
  const {errors, warnings} = validateBase(input, {parcels: false}); // climate routes do not use parcels
  try {
    const p = input?.params ?? {};
    const temps = new Map();
    let exits = [];
    if (!errors.length) {
      for (const f of input.coreAreas ?? []) {
        const t = f?.properties?.temp_c;
        if (t == null) continue;
        if (!(Number.isFinite(t) && t >= -60 && t <= 60)) errors.push(`Core ${id(f) || '(no id)'} temp_c must be a temperature in °C between -60 and 60.`);
        else temps.set(id(f), t);
      }
      exits = readExits(input, errors);
      if (!temps.size) errors.push('No core records temp_c, so no climate route can be found.');
      else if (!hasText(p.coreTempSource)) errors.push('params.coreTempSource must record where core and exit temperatures come from.');
      if (p.climateWarmingC != null) {
        if (!(Number.isFinite(p.climateWarmingC) && p.climateWarmingC > 0 && p.climateWarmingC <= 10)) errors.push('params.climateWarmingC must be a warming in °C between 0 and 10.');
        if (!hasText(p.climateSource)) errors.push('params.climateSource must record where the warming target comes from.');
      }
    }
    if (errors.length) return {...base, status: 'incomplete', reasons: errors, warnings};

    let result = check;
    if (result && result.inputChecksum !== base.inputChecksum) { warnings.push('The supplied check was computed for different inputs; it was recomputed.'); result = null; }
    result ??= checkConnectivitySync(input);
    if (result.status === 'incomplete') return {...base, status: 'incomplete', reasons: result.reasons, warnings};

    const ids = (input.coreAreas ?? []).map(id).sort();
    const adj = new Map([...ids, ...exits.map(e => e.id)].map(c => [c, []]));
    const link = (a, b) => { adj.get(a)?.push(b); adj.get(b)?.push(a); };
    for (const {a, b} of result.linkedAfter) link(a, b);
    // CL4: links to exits by the same rule, on the habitat after the plan.
    const exitIds = new Set(exits.map(e => e.id)), exitOf = new Map(exits.map(e => [e.id, e]));
    if (exits.length) {
      const e = effectiveHabitat(input, input.treatments ?? [], []);
      const ends = [...(input.coreAreas ?? []).map(f => ({id: id(f), feature: f})), ...exits.map(x => ({id: x.id, feature: x.feature}))];
      for (const k of e.habitat ? linkedPairs(e.habitat, ends, p.minWidthM, {gapM: gapOf(p), barrier: e.barrier}).pairs : []) {
        const [a, b] = k.split('|');
        if (exitIds.has(a) !== exitIds.has(b)) link(a, b); // core to exit only: core links come from the check
      }
    }
    for (const nbrs of adj.values()) nbrs.sort();
    const known = new Map([...temps, ...exits.map(e => [e.id, e.tempC])]);
    const target = p.climateWarmingC ?? null, allKnown = ids.every(c => temps.has(c));
    const cores = ids.map(c => {
      if (!temps.has(c)) return {id: c, tempC: null, status: 'unknown', coolest: null, coolingC: null};
      const t = temps.get(c);
      // Breadth-first from the core, neighbors in ID order: shortest chains, deterministic ties. Exits end a chain.
      const parent = new Map([[c, null]]), order = [c];
      for (let i = 0; i < order.length; i++) {
        if (exitIds.has(order[i])) continue;
        for (const w of adj.get(order[i])) if (!parent.has(w)) { parent.set(w, order[i]); order.push(w); }
      }
      const reachable = order.slice(1);
      const cooler = reachable.filter(w => known.has(w) && known.get(w) < t);
      if (!cooler.length) {
        const status = reachable.some(w => !known.has(w)) ? 'unknown' : [...known.values()].some(x => x < t) ? 'none' : allKnown ? 'coolest' : 'unknown';
        return {id: c, tempC: t, status, coolest: null, coolingC: null};
      }
      const best = cooler.reduce((m, w) => (known.get(w) < known.get(m) ? w : m)); // first in breadth-first order wins ties
      const via = [];
      for (let x = best; x != null; x = parent.get(x)) via.unshift(x);
      const cooling = t - known.get(best);
      return {
        id: c, tempC: t, status: target == null || cooling >= target - 1e-9 ? 'route' : 'short',
        coolest: {id: best, tempC: known.get(best), via, exit: exitIds.has(best), toward: exitOf.get(best)?.toward ?? null},
        coolingC: Math.round(cooling * 100) / 100,
      };
    });
    if (target == null) warnings.push('No warming target is set (params.climateWarmingC); any cooler reachable core or exit counts as a route.');
    const exitList = exits.map(e => ({id: e.id, tempC: e.tempC, toward: e.toward, linkedCores: adj.get(e.id).filter(w => !exitIds.has(w))}));
    for (const e of exitList) if (!e.linkedCores.length) warnings.push(`Exit ${e.id} links to no core after the plan; draw it on the spine where the spine leaves the landscape.`);
    return {
      ...base, status: 'ok', reasons: [], warnings: [...new Set(warnings)],
      checkStatus: result.status,
      target: target == null ? null : {warmingC: target, source: p.climateSource},
      temperatureSource: p.coreTempSource,
      cores,
      exits: exitList,
      flagged: cores.filter(e => ['none', 'short', 'unknown'].includes(e.status)).map(e => e.id),
      limitations: [
        'Routes follow links that hold after the plan, chained through linked cores; they do not predict whether species move.',
        "A route is judged by its end cores' temperatures; the corridor between them may cross warmer ground.",
        'Core temperatures are as supplied; one value per core does not capture the microclimate within it.',
        ...(exits.length ? ['An exit stands for the spine continuing into the next landscape at the temperature supplied; the route beyond it is checked in that landscape, not here.'] : []),
      ],
    };
  } catch (e) {
    return {...base, status: 'incomplete', reasons: [`Invalid input or check result: ${e.message}`], warnings};
  }
}

/**
 * Neighbors whose land would extend the committed spine (FR1-FR3).
 * @param {object} input - connectivity input with parcels (consent 'covered' or not).
 */
export function buildOutFrontier(input) {
  const base = begin(OUTLOOK_VERSION, input);
  const {errors, warnings, cores} = validateBase(input);
  if (!errors.length && !(input.parcels ?? []).length) errors.push('Parcels are required to find the next woodlots.');
  if (errors.length) return {...base, status: 'incomplete', reasons: errors, warnings};
  try {
    const parcels = input.parcels.slice().sort(byId);
    const marked = input.retained.filter(f => f.properties?.spine === true);
    const spineFeatures = marked.length ? marked : input.retained;
    if (!marked.length) warnings.push('No retained feature is marked spine: true, so all retained habitat counts as spine.');
    const spine = union(spineFeatures);
    const covered = parcels.filter(f => f.properties?.consent === 'covered');
    const coveredArea = covered.length ? union(covered) : null;
    let committedSpine = coveredArea ? intersect(spine, coveredArea) : null;
    if (committedSpine && areaM2(committedSpine) < 1) committedSpine = null;
    if (!covered.length) warnings.push('No parcel has covering consent yet: every parcel holding spine can be the first.');
    else if (!committedSpine) warnings.push('Parcels with covering consent hold no mapped spine yet: every parcel holding spine can extend it.');
    const links = linker(input, cores);
    const now = links.committed('now', coveredArea).pairs;
    const nowSet = new Set(now);
    const committedPieces = committedSpine ? parts(committedSpine) : [];
    const frontier = [], later = [];
    for (const f of parcels) {
      if (f.properties?.consent === 'covered') continue;
      const piece = intersect(spine, f);
      const spineM2 = areaM2(piece);
      if (spineM2 < 1) continue;
      const near = committedSpine ? buffer(piece, 1) : null;
      const adjoining = near ? committedPieces.filter(c => turf.booleanIntersects(near, c)) : [];
      if (committedSpine && !adjoining.length) { later.push(id(f)); continue; }
      const withIt = links.committed(`with:${id(f)}`, coveredArea ? union([coveredArea, f]) : turf.feature(f.geometry)).pairs;
      const entry = {parcel: id(f), spineM2: Math.round(spineM2), completesLinks: withIt.filter(k => !nowSet.has(k)).map(pairObj)};
      if (adjoining.length) {
        const from = centroid(union(adjoining)), at = centroid(piece);
        const bearing = ((Math.round(turf.bearing(turf.point(from), turf.point(at))) % 360) + 360) % 360;
        Object.assign(entry, {direction: compass(bearing), bearingDeg: bearing, distanceM: Math.round(turf.rhumbDistance(from, at, {units: 'meters'}))});
      }
      frontier.push(entry);
    }
    frontier.sort((a, b) => b.completesLinks.length - a.completesLinks.length || b.spineM2 - a.spineM2 || (a.parcel < b.parcel ? -1 : 1));
    const mappedM2 = areaM2(spine), committedM2 = areaM2(committedSpine);
    return {
      ...base, status: 'ok', reasons: [], warnings: [...new Set(warnings)],
      committed: {parcels: covered.map(id), spineM2: Math.round(committedM2), mappedSpineM2: Math.round(mappedM2), share: mappedM2 ? committedM2 / mappedM2 : 0, links: now.map(pairObj)},
      frontier,
      laterParcels: later,
      limitations: [
        'Links a parcel would complete assume it alone joins now, with the proposed treatment units applied.',
        'Direction is from the committed piece of spine the parcel adjoins to the spine inside the parcel.',
      ],
    };
  } catch (e) {
    return {...base, status: 'incomplete', reasons: [`Geometry engine error: ${e.message}`], warnings: [...new Set(warnings)]};
  }
}

/** CM1: read one parcel's commitment record. Pushes errors; returns the record or null. */
function readCommitment(f, asOf, errors) {
  const pr = f?.properties ?? {}, name = id(f) || '(no id)';
  const inst = pr.consent_instrument, term = pr.consent_term_years, perm = pr.consent_permanent;
  if (inst == null && term == null && perm == null) return null;
  const before = errors.length;
  if (pr.consent !== 'covered') errors.push(`Parcel ${name} records a commitment but its consent is not 'covered'.`);
  if (inst == null) errors.push(`Parcel ${name} records a commitment term without consent_instrument; use ${COMMITMENT_INSTRUMENTS.join(', ')}.`);
  else if (!COMMITMENT_INSTRUMENTS.includes(inst)) errors.push(`Parcel ${name} has consent_instrument "${inst}"; use ${COMMITMENT_INSTRUMENTS.join(', ')}.`);
  if (perm != null && typeof perm !== 'boolean') errors.push(`Parcel ${name} consent_permanent must be true or false.`);
  if (term != null && !(Number.isInteger(term) && term >= 1 && term <= MAX_TERM_YEARS)) errors.push(`Parcel ${name} has consent_term_years ${term}; use whole years from 1 to ${MAX_TERM_YEARS.toLocaleString('en-US')}.`);
  if (term != null && perm === true) errors.push(`Parcel ${name} records both consent_term_years and consent_permanent; a commitment is one or the other.`);
  if (inst != null && term == null && perm !== true) errors.push(`Parcel ${name} records consent_instrument without a term; add consent_term_years or consent_permanent: true.`);
  if (inst != null && !hasText(pr.consent_ref)) errors.push(`Parcel ${name} records consent_instrument; record consent_ref, the reference of the signed instrument.`);
  if (pr.consent_year != null && !isYear(pr.consent_year)) errors.push(`Parcel ${name} consent_year must be a year.`);
  else if (pr.consent_year != null && isYear(asOf) && pr.consent_year > asOf) errors.push(`Parcel ${name} has covering consent from ${pr.consent_year}, after params.ageAsOfYear ${asOf}.`);
  if (errors.length > before) return null;
  const start = pr.consent_year ?? asOf, permanent = perm === true;
  return {instrument: inst, termYears: permanent ? null : term, permanent, startYear: start, endYear: permanent ? null : start + term, ref: pr.consent_ref};
}

/**
 * Commitment terms on the spine (CM1-CM6): which parcels are committed under a recorded instrument,
 * when each term ends, what the spine holds as terms end, and how each term compares with the time
 * its habitat needs to reach old-growth age.
 * @param {object} input - connectivity input with params.ageAsOfYear and parcels; parcels with
 *   covering consent may carry consent_instrument, consent_ref and consent_term_years or
 *   consent_permanent. Optional params.oldGrowthAgeYears (+ oldGrowthAgeSource) and
 *   params.nativeShareMin (+ nativeShareSource) as in projectSpine.
 */
export function commitmentTerms(input) {
  const base = begin(OUTLOOK_VERSION, input);
  const {errors, warnings, cores} = validateBase(input);
  const p = input?.params ?? {}, asOf = p.ageAsOfYear;
  const records = new Map();
  if (!errors.length) {
    if (!(input.parcels ?? []).length) errors.push('Parcels are required to read commitment terms.');
    // Ages, remnants, origin, native share, consent and planned years: the projection's rules.
    validateProjection(input, [isYear(asOf) ? asOf : 2000], errors, warnings);
    for (const f of input.parcels ?? []) { const r = readCommitment(f, asOf, errors); if (r) records.set(id(f), r); }
    const ends = new Set([...records.values()].filter(r => r.endYear != null && r.endYear > asOf).map(r => r.endYear));
    if (ends.size > MAX_TERM_ENDS) errors.push(`Terms end in ${ends.size} different years; this function reads at most ${MAX_TERM_ENDS}.`);
  }
  if (errors.length) return {...base, status: 'incomplete', reasons: [...new Set(errors)], warnings};
  try {
    const ogAge = p.oldGrowthAgeYears ?? null, nMin = p.nativeShareMin ?? null;
    const parcels = input.parcels.slice().sort(byId);
    const marked = input.retained.filter(f => f.properties?.spine === true);
    const spineFeatures = marked.length ? marked : input.retained;
    if (!marked.length) warnings.push('No retained feature is marked spine: true, so all retained habitat counts as spine.');
    if (ogAge == null) warnings.push('params.oldGrowthAgeYears is not set, so terms are not compared with the time to old-growth age.');
    const spine = union(spineFeatures);
    const statusOf = f => {
      if (f.properties?.consent !== 'covered') return 'none';
      const r = records.get(id(f));
      return !r ? 'consent-only' : r.endYear != null && r.endYear <= asOf ? 'lapsed' : 'committed';
    };
    const m2 = g => Math.round(areaM2(g));
    // CM5: spine in the parcel that is at old-growth age by `year` (Infinity: ever), youngest age winning overlaps.
    const ageQualifies = year => f => isRemnant(f) || (hasAge(f) && (year === Infinity || f.properties.stand_age + (year - asOf) >= ogAge));
    const ages = (f, r) => {
      const inside = clip(spineFeatures, f);
      const all = inside.length ? union(inside) : null;
      if (!all || ogAge == null) return {};
      // The last year the term covers is the year before it ends (CM3).
      const byAge = ageQualifies(r.permanent ? Infinity : r.endYear - 1);
      const qualifies = x => byAge(x) && !isPlantation(x) && meetsNative(x, nMin);
      const recorded = inside.filter(hasAgeRecord);
      const reaches = difference(union(recorded.filter(qualifies)), union(recorded.filter(x => !qualifies(x))));
      const unknown = difference(all, union(recorded));
      const reachesM2 = m2(reaches), unknownAgeM2 = m2(unknown);
      return {reachesOldGrowthAgeM2: reachesM2, unknownAgeM2, shortOfOldGrowthAgeM2: Math.max(0, m2(all) - reachesM2 - unknownAgeM2)};
    };
    const list = parcels.map(f => {
      const status = statusOf(f), r = records.get(id(f)) ?? null;
      const entry = {parcel: id(f), status, instrument: r?.instrument ?? null, termYears: r?.termYears ?? null, permanent: r?.permanent ?? false,
        startYear: status === 'none' ? null : (r?.startYear ?? f.properties.consent_year ?? asOf), endYear: r?.endYear ?? null, ref: r?.ref ?? null, spineM2: m2(intersect(spine, f))};
      return status === 'committed' ? {...entry, ...ages(f, r)} : entry;
    });
    for (const e of list) if (e.status === 'lapsed') warnings.push(`Parcel ${e.parcel}'s term ended in ${e.endYear}; it is not counted as committed.`);
    const consentOnly = list.filter(e => e.status === 'consent-only');
    if (consentOnly.length) warnings.push(`${consentOnly.map(e => e.parcel).join(', ')} ${consentOnly.length === 1 ? 'has' : 'have'} covering consent with no instrument or term recorded: counted by the check, not called committed here.`);

    // CM4: what the recorded commitments hold today and as each term ends.
    const links = linker(input, cores);
    const eAfter = effectiveHabitat(input, input.treatments ?? [], []);
    const after = new Set(linkedPairs(eAfter.habitat, cores, p.minWidthM, {gapM: gapOf(p), barrier: eAfter.barrier}).pairs);
    const committed = parcels.filter(f => statusOf(f) === 'committed');
    const years = [asOf, ...[...new Set(committed.map(f => records.get(id(f)).endYear).filter(y => y != null))].sort((a, b) => a - b)];
    const timeline = years.map(year => {
      const holding = committed.filter(f => { const r = records.get(id(f)); return r.endYear == null || r.endYear > year; });
      const area = holding.length ? union(holding) : null;
      const held = area ? intersect(spine, area) : null;
      const pairs = links.committed(holding.map(id).join(','), area).pairs.filter(k => after.has(k));
      return {year, ended: year === asOf ? [] : committed.filter(f => records.get(id(f)).endYear === year).map(id), parcels: holding.map(id), spineM2: m2(held), links: pairs.map(pairObj)};
    });
    const mappedM2 = m2(spine), now = timeline[0];
    const sum = key => list.filter(e => e.status === 'committed').reduce((t, e) => t + (e[key] ?? 0), 0);
    return {
      ...base, status: 'ok', reasons: [], warnings: [...new Set(warnings)],
      parameters: {ageAsOfYear: asOf, oldGrowthAgeYears: ogAge, oldGrowthAgeSource: p.oldGrowthAgeSource ?? null, minWidthM: p.minWidthM, ...(nMin != null ? {nativeShareMin: nMin, nativeShareSource: p.nativeShareSource} : {})},
      parcels: list,
      timeline,
      summary: {
        mappedSpineM2: mappedM2, committedM2: now.spineM2, share: mappedM2 ? now.spineM2 / mappedM2 : 0,
        consentOnlyM2: consentOnly.reduce((t, e) => t + e.spineM2, 0),
        links: now.links, firstTermEnds: timeline[1]?.year ?? null,
        permanentM2: timeline.at(-1).spineM2, permanentLinks: timeline.at(-1).links,
        ...(ogAge != null ? {reachesOldGrowthAgeM2: sum('reachesOldGrowthAgeM2'), shortOfOldGrowthAgeM2: sum('shortOfOldGrowthAgeM2'), unknownAgeM2: sum('unknownAgeM2')} : {}),
      },
      assumptions: [
        'Each term runs as recorded and is not renewed; no parcel joins later.',
        `Recorded ages grow one year per year from ${asOf}; no loss to fire, storm, pests, conversion or a new road is predicted.`,
        'The proposed treatment units apply in every year.',
      ],
      limitations: [
        'An instrument and a term are as recorded. Whether an instrument binds, and what it permits, is for the parties and their counsel; this function reads no document.',
        'Old-growth age means a recorded age at or above the threshold, or recorded remnant status. Old-growth condition needs field evidence.',
        gapOf(p) ? `Structural connectivity at the minimum width, with stepping stones up to ${gapOf(p)} m apart; not species movement or genetics.` : 'Structural connectivity at the minimum width only; not species movement or genetics.',
      ],
    };
  } catch (e) {
    return {...base, status: 'incomplete', reasons: [`Geometry engine error: ${e.message}`], warnings: [...new Set(warnings)]};
  }
}

/**
 * What the mapped spine asks of each parcel (PS1-PS4): its area, the kept ground and the spine
 * inside it, and the share of the parcel that is kept.
 * @param {object} input - connectivity input with parcels. Optional params.retainedShareBand
 *   ([min, max]) with params.retainedShareBandSource.
 */
export function parcelShares(input) {
  const base = begin(OUTLOOK_VERSION, input);
  const {errors, warnings} = validateBase(input);
  const p = input?.params ?? {}, band = p.retainedShareBand ?? null;
  if (!errors.length) {
    if (!(input.parcels ?? []).length) errors.push('Parcels are required to report what the spine asks of each.');
    if (band != null) {
      if (!(Array.isArray(band) && band.length === 2 && band.every(Number.isFinite) && band[0] >= 0 && band[1] <= 1 && band[0] < band[1])) errors.push('params.retainedShareBand must be [min, max] with 0 <= min < max <= 1, such as [0.2, 0.3].');
      if (!hasText(p.retainedShareBandSource)) errors.push('params.retainedShareBandSource must record where the band comes from.');
    }
  }
  if (errors.length) return {...base, status: 'incomplete', reasons: errors, warnings};
  try {
    const parcels = input.parcels.slice().sort(byId);
    const marked = input.retained.filter(f => f.properties?.spine === true);
    if (!marked.length && input.retained.length) warnings.push('No retained feature is marked spine: true, so all retained habitat counts as spine.');
    const spine = union(marked.length ? marked : input.retained);
    const kept = union([...input.retained, ...input.coreAreas]);
    const m2 = g => Math.round(areaM2(g));
    const place = share => (band == null ? {} : {band: share < band[0] ? 'below' : share > band[1] ? 'above' : 'within'});
    const list = parcels.map(f => {
      const area = m2(f), keptM2 = Math.min(area, m2(kept ? intersect(kept, f) : null)), share = area ? keptM2 / area : 0;
      return {parcel: id(f), consent: f.properties?.consent === 'covered' ? 'covered' : 'none', areaM2: area, keptM2, spineM2: Math.min(area, m2(spine ? intersect(spine, f) : null)), workingM2: area - keptM2, share, ...place(share)};
    });
    const all = union(parcels), allM2 = m2(all), allKept = Math.min(allM2, m2(kept ? intersect(kept, all) : null));
    const overlapM2 = list.reduce((t, e) => t + e.areaM2, 0) - allM2;
    if (overlapM2 > Math.max(1, parcels.length)) warnings.push(`Parcels overlap by about ${overlapM2.toLocaleString('en-US')} m² in all; shared ground is counted in each parcel and once in the total.`);
    const share = allM2 ? allKept / allM2 : 0;
    return {
      ...base, status: 'ok', reasons: [], warnings: [...new Set(warnings)],
      parameters: band == null ? {} : {retainedShareBand: band, retainedShareBandSource: p.retainedShareBandSource},
      parcels: list,
      total: {parcels: list.length, areaM2: allM2, keptM2: allKept, spineM2: Math.min(allM2, m2(spine ? intersect(spine, all) : null)), workingM2: allM2 - allKept, share, ...place(share)},
      limitations: [
        'Kept ground is retained habitat and core areas as mapped, before any treatment unit; areas are geodesic, rounded to the square meter.',
        'A share is ground, not value: it says nothing of timber volume, access, or what keeping the ground costs or earns.',
      ],
    };
  } catch (e) {
    return {...base, status: 'incomplete', reasons: [`Geometry engine error: ${e.message}`], warnings: [...new Set(warnings)]};
  }
}
