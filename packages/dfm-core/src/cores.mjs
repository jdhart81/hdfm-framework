// Cores: what the corridors run through and what they join.
//
// A corridor is worth what it joins. coreAccount takes the backbone and the cores (forest
// blocks, protected land, old stands: any ground worth joining, as polygons) and says how much
// of the corridor already lies inside them, how much lies in the open between them, and which
// cores each line joins.
//
// Invariants:
//   CR1 The backbone is the one landscapePlan reads from the same input; `connectors` (reviewed
//       links, or links proposed by the loop design or the tie-in) are part of it.
//   CR2 A core is a polygon or multipolygon with an id. Its area is counted whole, even where it
//       runs past the landscape.
//   CR3 `insideHa` is the plan's corridor that lies inside any core; `betweenHa` is the rest.
//       They add up to the plan's corridor area. Where corridors overlap, or cores overlap, the
//       ground is counted once.
//   CR4 A line reaches a core when at least 1 m2 of its corridor lies inside it. A line that
//       reaches two or more cores joins them: `joins` lists each pair of cores once, with the
//       lines that join it. A core no line reaches is `unreached`.
//   CR5 What a core is (how old the forest, how well protected) is whatever its source says.
//       Nothing here measures forest age or movement.
//   CR6 Deterministic: the same input gives the same result and checksum.
//
// Both readings below keep to the landscape when one is given (CL1): a core is read only inside
// `input.landscape`, so no gap or place is reported where the roads and streams given do not
// reach. With no landscape, cores are read whole, and the caller answers for the coverage.
//
// coreJoins: where cores that are not yet joined could be.
//   CJ1 Cores start in the groups coreAccount finds (joined by a line of the backbone), and two
//       cores less than 1 m apart adjoin: they are one group with no link to draw.
//   CJ2 For every two cores within options.maxLinkM of each other the narrowest gap between
//       their outlines is listed, with its length and the barriers a straight link across it
//       would cross. That list is the inventory of places to look at; it is given whole.
//   CJ3 A link is proposed across a gap only when it joins two groups. Gaps are taken fewest
//       barriers crossed first, then narrowest, so the groups are joined by the least crossing
//       and the least new corridor. A gap whose link would cross a barrier that blocks is never
//       proposed. Only the narrowest gap of a pair is tried: where that one is blocked, another
//       place along the same boundary may still serve, and the result says so.
//   CJ4 A proposed link is a connector with its own width and source, a straight map line to walk.
//
// crossingPlaces: along the boundary two cores share, the places a join could be made.
//   CP1 A stream place is where a line of the backbone leaves one core and enters the other:
//       the stretch of the line outside both, its length, its middle, and the barriers on it.
//       The water already passes there, by a bridge or a culvert.
//   CP2 A gap place is a narrow place between the two outlines, no wider than options.maxGapM.
//       Places are taken narrowest first and kept at least options.spacingM apart, so a long
//       shared boundary gives several places, not one.
//   CP3 Within a pair, places are ranked fewest barriers crossed first, then a stream place
//       before a gap place, then narrowest. At most options.perPair are given.
//   CP4 A place is a point on a map to go and look at. Nothing is known here about the
//       culvert, the traffic, the banks or who owns the ground.

import * as turf from './turf.mjs';
import {id, isPoly, areaM2, union, intersect, parts} from './geo.mjs';
import {near} from './boxclip.mjs';
import {canonicalHashSync} from './hash.mjs';
import {landscapePlan} from './landscape.mjs';
import {projector} from './branching.mjs';
import {segmentPair} from './tiein.mjs';
import {lineParts} from './geo.mjs';
import {barrierIndex, barrierProblem} from './barriers.mjs';

export const CORES_VERSION = 'dfm-cores-0.1.0';
export const CORE_LIMITS = Object.freeze({cores: 2000});

const fail = (reasons, warnings = []) => ({status: 'incomplete', engine: CORES_VERSION, reasons: [].concat(reasons), warnings});
const round3 = x => Math.round(x * 1e3) / 1e3;
/** CL1: the cores as read inside the landscape, when one is given. */
function coresWithin(coresIn, landscape) {
  if (!landscape) return coresIn;
  if (!isPoly(landscape)) throw new Error('landscape must be a polygon');
  return coresIn.map(f => { const piece = intersect(f, landscape); return piece && areaM2(piece) >= 1 ? {type: 'Feature', properties: {...f.properties}, geometry: piece.geometry} : null; }).filter(Boolean);
}
const boxesMeet = (a, b) => a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3];

/**
 * @param {object} input - as landscapePlan takes it, plus `cores`: polygon features with ids
 * @returns {object} {status, engine, cores: [{id, areaHa, corridorHa, lines}], lines: [{id, corridorHa, insideHa, cores}],
 *   joins: [{cores: [a, b], lines}], summary, reasons, warnings, limitations, inputChecksum}
 */
export function coreAccount(input) {
  try {
    const coresIn = input?.cores;
    if (!Array.isArray(coresIn) || !coresIn.length) return fail('Give at least one core: a polygon of ground worth joining.');
    if (coresIn.length > CORE_LIMITS.cores) return fail(`At most ${CORE_LIMITS.cores.toLocaleString('en-US')} cores in one run.`);
    const seen = new Set();
    for (const f of coresIn) {
      const name = f && id(f);
      if (!name) return fail('Every core needs an id.');
      if (!isPoly(f)) return fail(`Core ${name} must be a polygon.`);
      if (seen.has(name)) return fail(`Two cores share the id ${name}.`);
      seen.add(name);
    }
    const {cores: _c, ...plain} = input;
    const base = landscapePlan({...plain, parcels: []}); // CR1
    if (base.status !== 'ok') return {...fail(base.reasons, base.warnings), engine: CORES_VERSION};
    const cores = coresIn.map(f => ({id: id(f), f, box: turf.bbox(f), areaHa: round3(areaM2(f) / 1e4), pieces: [], lines: new Set()}))
      .sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
    const corridors = base.features.filter(f => f.properties?.state !== 'removed' && f.properties?.state !== 'cut off');
    const lineRows = [];
    for (const corridor of corridors) {
      const box = turf.bbox(corridor), name = String(corridor.properties.source_id ?? corridor.properties.dfm_id);
      const inside = [], reached = [];
      for (const core of cores) {
        if (!boxesMeet(core.box, box)) continue;
        const piece = intersect(corridor, near(core.f, corridor, box) ?? null);
        if (!piece || areaM2(piece) < 1) continue; // CR4
        inside.push(piece); core.pieces.push(piece); core.lines.add(name); reached.push(core.id);
      }
      lineRows.push({id: name, corridorHa: round3(areaM2(corridor) / 1e4), insideHa: round3(areaM2(inside.length > 1 ? union(inside) : inside[0]) / 1e4), cores: reached, pieces: inside});
    }
    // CR3: counted once, whatever overlaps.
    const allInside = lineRows.flatMap(r => r.pieces);
    const insideM2 = allInside.length ? areaM2(union(allInside)) : 0;
    const planHa = base.summary.planHa;
    const insideHa = Math.min(planHa, round3(insideM2 / 1e4));
    const pairs = new Map();
    for (const r of lineRows) for (let a = 0; a < r.cores.length; a++) for (let b = a + 1; b < r.cores.length; b++) {
      const key = JSON.stringify([r.cores[a], r.cores[b]].sort());
      if (!pairs.has(key)) pairs.set(key, []);
      pairs.get(key).push(r.id);
    }
    const joins = [...pairs].map(([key, lines]) => ({cores: JSON.parse(key), lines: lines.sort()})).sort((a, b) => (a.cores.join('|') < b.cores.join('|') ? -1 : 1));
    // Cores joined to one another, through any chain of lines.
    const group = new Map(cores.map(c => [c.id, c.id]));
    const find = x => { while (group.get(x) !== x) x = group.get(x); return x; };
    for (const j of joins) { const a = find(j.cores[0]), b = find(j.cores[1]); if (a !== b) group.set(a < b ? b : a, a < b ? a : b); }
    const reachedCores = cores.filter(c => c.lines.size);
    const groups = new Map(); for (const c of reachedCores) { const g = find(c.id); groups.set(g, (groups.get(g) ?? 0) + 1); }
    const coreRows = cores.map(c => ({id: c.id, areaHa: c.areaHa, corridorHa: round3(areaM2(c.pieces.length > 1 ? union(c.pieces) : c.pieces[0]) / 1e4), lines: c.lines.size}));
    const unreached = coreRows.filter(c => !c.lines);
    const warnings = [...base.warnings];
    if (unreached.length) warnings.push(`${unreached.length} of ${cores.length} cores ${unreached.length === 1 ? 'is' : 'are'} not reached by any corridor (${unreached.slice(0, 6).map(c => c.id).join(', ')}${unreached.length > 6 ? ', ...' : ''}). The tie-in proposes links for them.`);
    return {
      status: 'ok',
      engine: CORES_VERSION,
      cores: coreRows,
      lines: lineRows.map(({pieces: _p, ...r}) => r).sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0)),
      joins,
      summary: {
        cores: cores.length, coresHa: round3(coreRows.reduce((t, c) => t + c.areaHa, 0)),
        reached: reachedCores.length, unreached: unreached.length, unreachedHa: round3(unreached.reduce((t, c) => t + c.areaHa, 0)),
        pairsJoined: joins.length, largestJoinedGroup: Math.max(0, ...groups.values()), groups: groups.size,
        planHa, insideHa, betweenHa: round3(planHa - insideHa), insideShare: planHa ? Math.round((insideHa / planHa) * 1e4) / 1e4 : 0,
        linesInside: lineRows.filter(r => r.cores.length).length, linesBetweenOnly: lineRows.filter(r => !r.cores.length).length,
      },
      reasons: [],
      warnings,
      limitations: [
        'A core is whatever its source says it is. Nothing here measures how old a forest is, how well it is protected, or whether anything moves along a corridor.',
        'Corridor inside a core is ground that is already habitat by that source; corridor between cores is where the join has to be kept or restored. Both are areas on a map, to be checked on the ground.',
      ],
      inputChecksum: canonicalHashSync({input, engine: CORES_VERSION}),
    };
  } catch (error) {
    return fail(`The cores could not be read: ${error?.message ?? error}`);
  }
}

export const CORE_JOINS_VERSION = 'dfm-core-joins-0.1.0';
const JOIN_PREFIX = 'core-join-';

/**
 * Where cores that are not yet joined could be.
 * @param {object} input - as coreAccount takes it, plus optional `barriers`
 * @param {object} [options] - {maxLinkM?: widest gap considered (default 1500), linkWidthM?, linkWidthSource?}
 * @returns {object} {status, engine, links, gaps: [{cores, gapM, crossings, joinedByLines, state, link}], summary, reasons, warnings, limitations, inputChecksum}
 */
export function coreJoins(input, options = {}) {
  const failed = (reasons, warnings = []) => ({...fail(reasons, warnings), engine: CORE_JOINS_VERSION});
  try {
    const maxLinkM = options.maxLinkM ?? 1500;
    if (!Number.isFinite(maxLinkM) || maxLinkM < 1 || maxLinkM > 10000) return failed('maxLinkM must be a length from 1 to 10,000 m.');
    const {barriers, ...plain} = input ?? {};
    const trouble = barrierProblem(barriers);
    if (trouble) return failed(trouble);
    const account = coreAccount(plain);
    if (account.status !== 'ok') return failed(account.reasons, account.warnings);
    let linkWidthM = options.linkWidthM, linkWidthSource = options.linkWidthSource;
    if (linkWidthM != null) {
      if (!Number.isFinite(linkWidthM) || linkWidthM < 10 || linkWidthM > 2000) return failed('linkWidthM must be a width from 10 to 2,000 m.');
      if (typeof linkWidthSource !== 'string' || !linkWidthSource.trim()) return failed('linkWidthSource must record where the link width comes from.');
    } else if (plain.params?.connectorWidthM != null) { linkWidthM = plain.params.connectorWidthM; linkWidthSource = plain.params.connectorWidthSource; }
    else return failed('Give the width of a link: params.connectorWidthM with its source, or options.linkWidthM and linkWidthSource.');

    const coresIn = [...coresWithin(plain.cores, plain.landscape)].sort((a, b) => (id(a) < id(b) ? -1 : id(a) > id(b) ? 1 : 0));
    if (!coresIn.length) return failed('No core lies inside the landscape.');
    const all = turf.bbox(turf.featureCollection([...coresIn, ...(barriers ?? [])]));
    const map = projector((all[0] + all[2]) / 2, (all[1] + all[3]) / 2);
    const cores = coresIn.map(f => {
      const rings = parts(f).flatMap(p => p.geometry.coordinates).map(ring => ring.map(map.to));
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      const edges = [];
      for (const ring of rings) for (let k = 1; k < ring.length; k++) { const a = ring[k - 1], b = ring[k]; edges.push([a, b]); x0 = Math.min(x0, a[0], b[0]); x1 = Math.max(x1, a[0], b[0]); y0 = Math.min(y0, a[1], b[1]); y1 = Math.max(y1, a[1], b[1]); }
      return {id: id(f), edges, box: [x0, y0, x1, y1]};
    });
    const roads = barrierIndex(barriers, map);
    // CJ1: the groups the backbone already makes.
    const group = new Map(cores.map(c => [c.id, c.id]));
    const find = x => { while (group.get(x) !== x) x = group.get(x); return x; };
    const merge = (a, b) => { const x = find(a), y = find(b); if (x !== y) group.set(x < y ? y : x, x < y ? x : y); return x !== y; };
    const byLines = new Map(account.joins.map(j => [j.cores.join('|'), j.lines.length]));
    for (const j of account.joins) if (group.has(j.cores[0]) && group.has(j.cores[1])) merge(j.cores[0], j.cores[1]);
    const count = () => { const sizes = new Map(); for (const c of cores) { const g = find(c.id); sizes.set(g, (sizes.get(g) ?? 0) + 1); } return {groups: sizes.size, largest: Math.max(...sizes.values()), alone: [...sizes.values()].filter(n => n === 1).length}; };

    // CJ2: the narrowest gap of every pair within reach.
    const gaps = [];
    for (let i = 0; i < cores.length; i++) for (let j = i + 1; j < cores.length; j++) {
      const a = cores[i], b = cores[j];
      if (a.box[0] - b.box[2] > maxLinkM || b.box[0] - a.box[2] > maxLinkM || a.box[1] - b.box[3] > maxLinkM || b.box[1] - a.box[3] > maxLinkM) continue;
      let best = null;
      for (const [p, q] of a.edges) {
        // An edge farther from b's box than the best so far cannot improve on it.
        const reach = best ? best.d : maxLinkM;
        if (Math.min(p[0], q[0]) - b.box[2] > reach || b.box[0] - Math.max(p[0], q[0]) > reach || Math.min(p[1], q[1]) - b.box[3] > reach || b.box[1] - Math.max(p[1], q[1]) > reach) continue;
        for (const [r, t] of b.edges) {
          if (Math.min(r[0], t[0]) - Math.max(p[0], q[0]) > reach || Math.min(p[0], q[0]) - Math.max(r[0], t[0]) > reach || Math.min(r[1], t[1]) - Math.max(p[1], q[1]) > reach || Math.min(p[1], q[1]) - Math.max(r[1], t[1]) > reach) continue;
          const x = segmentPair(p, q, r, t);
          if (!best || x.d < best.d) best = x;
        }
      }
      if (!best || best.d > maxLinkM) continue;
      const crossed = best.d >= 1 && roads.size ? roads.crossed(best.p, best.q) : {ids: [], blocked: false};
      gaps.push({a: a.id, b: b.id, d: best.d, p: best.p, q: best.q, crossed, lines: byLines.get(`${a.id}|${b.id}`) ?? 0});
    }
    const before0 = count();
    for (const g of gaps) if (g.d < 1) { g.state = 'adjoining'; merge(g.a, g.b); }
    const before = count();
    // CJ3: fewest crossings, then narrowest, joining two groups each time.
    const order = gaps.filter(g => g.d >= 1).sort((x, y) => x.crossed.ids.length - y.crossed.ids.length || x.d - y.d || (x.a + x.b < y.a + y.b ? -1 : 1));
    let n = 0;
    for (const g of order) {
      if (g.crossed.blocked) { g.state = find(g.a) === find(g.b) ? 'already one group' : 'blocked'; continue; }
      if (merge(g.a, g.b)) { g.state = 'proposed'; g.link = `${JOIN_PREFIX}${++n}`; }
    }
    for (const g of order) {
      if (g.state) continue;
      g.state = g.lines ? 'joined by the backbone' : 'already one group';
    }
    for (const g of order) if (g.state === 'blocked' && find(g.a) === find(g.b)) g.state = 'already one group';
    const after = count();
    const point = c => map.from(c).map(v => Math.round(v * 1e6) / 1e6);
    const proposed = order.filter(g => g.state === 'proposed').sort((x, y) => Number(x.link.slice(JOIN_PREFIX.length)) - Number(y.link.slice(JOIN_PREFIX.length)));
    const links = proposed.map(g => ({
      type: 'Feature',
      properties: {dfm_id: g.link, kind: 'valley', width_m: linkWidthM, width_source: linkWidthSource, proposed_by: CORE_JOINS_VERSION, from: g.a, to: g.b},
      geometry: {type: 'LineString', coordinates: [point(g.p), point(g.q)]},
    }));
    const warnings = [...account.warnings.filter(w => !/not reached by any corridor/.test(w))];
    const blocked = gaps.filter(g => g.state === 'blocked');
    if (blocked.length) warnings.push(`${blocked.length} ${blocked.length === 1 ? 'gap' : 'gaps'} between cores in different groups ${blocked.length === 1 ? 'is' : 'are'} crossed at the narrowest place by a barrier that blocks (${blocked.slice(0, 6).map(g => `${g.a} and ${g.b}`).join('; ')}${blocked.length > 6 ? '; ...' : ''}). Only the narrowest place was tried: another place along the same boundary may serve.`);
    if (after.groups > 1) warnings.push(`${after.groups} groups of cores remain apart${after.alone ? `, ${after.alone} of them a single core` : ''}: no gap of ${Math.round(maxLinkM)} m or less joins them.`);
    return {
      status: 'ok',
      engine: CORE_JOINS_VERSION,
      links,
      // What coreAccount finds for the same input, so a caller need not run it again.
      account: account.summary,
      gaps: gaps.sort((x, y) => (x.a + '|' + x.b < y.a + '|' + y.b ? -1 : 1)).map(g => ({cores: [g.a, g.b], gapM: Math.round(g.d), ...(roads.size ? {crossings: g.crossed.ids} : {}), joinedByLines: g.lines, state: g.state, link: g.link ?? null})),
      summary: {
        cores: cores.length, pairsWithinReach: gaps.length, adjoining: gaps.filter(g => g.state === 'adjoining').length,
        groupsByBackbone: before0.groups, groupsBefore: before.groups, largestBefore: before.largest,
        groupsAfter: after.groups, largestAfter: after.largest,
        proposed: links.length, linkKm: Math.round(proposed.reduce((t, g) => t + g.d, 0) / 100) / 10,
        ...(roads.size ? {barriers: roads.size, linksCrossing: proposed.filter(g => g.crossed.ids.length).length, crossings: proposed.reduce((t, g) => t + g.crossed.ids.length, 0)} : {}),
      },
      reasons: [],
      warnings,
      limitations: [
        'A gap is the narrowest place between the outlines of two cores, and a proposed link is a straight line across it. The design reads no elevation, land cover or ownership in the gap: each one is a place for a person to look at, and the best crossing may be elsewhere along the same boundary.',
        'Cores are joined on the map. Whether anything can cross a given road or field is not known here, and nothing is claimed for how any species moves.',
      ],
      inputChecksum: canonicalHashSync({input, options: {maxLinkM, linkWidthM, linkWidthSource}, engine: CORE_JOINS_VERSION}),
    };
  } catch (error) {
    return failed(`The joins between cores could not be worked out: ${error?.message ?? error}`);
  }
}

export const CROSSING_PLACES_VERSION = 'dfm-crossing-places-0.1.0';

/**
 * Along the boundary two cores share, the places a join could be made.
 * @param {object} input - {streams, connectors?, cores, barriers?}
 * @param {object} [options] - {maxGapM?: widest gap that counts as a place (default 150), spacingM?: least distance between two places of a pair (default 300), perPair?: most places given for a pair (default 5)}
 * @returns {object} {status, engine, pairs: [{cores, places: [{kind, gapM, crossings?, at, line?}]}], summary, reasons, limitations, inputChecksum}
 */
export function crossingPlaces(input, options = {}) {
  const failed = reason => ({status: 'incomplete', engine: CROSSING_PLACES_VERSION, reasons: [reason], warnings: []});
  try {
    const maxGapM = options.maxGapM ?? 150, spacingM = options.spacingM ?? 300, perPair = options.perPair ?? 5;
    if (!Number.isFinite(maxGapM) || maxGapM < 1 || maxGapM > 5000) return failed('maxGapM must be a length from 1 to 5,000 m.');
    if (!Number.isFinite(spacingM) || spacingM < 1 || spacingM > 10000) return failed('spacingM must be a length from 1 to 10,000 m.');
    if (!Number.isInteger(perPair) || perPair < 1 || perPair > 50) return failed('perPair must be a whole number from 1 to 50.');
    const coresIn = input?.cores;
    if (!Array.isArray(coresIn) || coresIn.length < 2) return failed('Give at least two cores.');
    if (coresIn.length > CORE_LIMITS.cores) return failed(`At most ${CORE_LIMITS.cores.toLocaleString('en-US')} cores in one run.`);
    const seen = new Set();
    for (const f of coresIn) { const name = f && id(f); if (!name) return failed('Every core needs an id.'); if (!isPoly(f)) return failed(`Core ${name} must be a polygon.`); if (seen.has(name)) return failed(`Two cores share the id ${name}.`); seen.add(name); }
    const trouble = barrierProblem(input.barriers);
    if (trouble) return failed(trouble);
    const lines = [...(input.streams ?? []), ...(input.connectors ?? [])];
    const all = turf.bbox(turf.featureCollection([...coresIn, ...lines, ...(input.barriers ?? [])]));
    const map = projector((all[0] + all[2]) / 2, (all[1] + all[3]) / 2);
    const roads = barrierIndex(input.barriers, map);
    const inRing = (p, ring) => { let inside = false; for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) { const [xi, yi] = ring[i], [xj, yj] = ring[j]; if ((yi > p[1]) !== (yj > p[1]) && p[0] < ((xj - xi) * (p[1] - yi)) / (yj - yi) + xi) inside = !inside; } return inside; };
    const cores = [...coresWithin(coresIn, input.landscape)].sort((a, b) => (id(a) < id(b) ? -1 : id(a) > id(b) ? 1 : 0)).map(f => {
      const polys = parts(f).map(p => p.geometry.coordinates.map(ring => ring.map(map.to)));
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity; const edges = [];
      for (const poly of polys) for (const ring of poly) for (let k = 1; k < ring.length; k++) { const a = ring[k - 1], b = ring[k]; edges.push([a, b]); x0 = Math.min(x0, a[0], b[0]); x1 = Math.max(x1, a[0], b[0]); y0 = Math.min(y0, a[1], b[1]); y1 = Math.max(y1, a[1], b[1]); }
      const box = [x0, y0, x1, y1];
      const holds = p => p[0] >= x0 && p[0] <= x1 && p[1] >= y0 && p[1] <= y1 && polys.some(poly => inRing(p, poly[0]) && !poly.slice(1).some(h => inRing(p, h)));
      return {id: id(f), edges, box, holds};
    });
    const point = c => map.from(c).map(v => Math.round(v * 1e6) / 1e6);
    const found = new Map(); // "a|b" -> places
    const add = (a, b, place) => { const key = a < b ? `${a}|${b}` : `${b}|${a}`; if (!found.has(key)) found.set(key, []); found.get(key).push(place); };
    const crossedOn = pts => { if (!roads.size) return []; const ids = new Set(); for (let k = 1; k < pts.length; k++) for (const name of roads.crossed(pts[k - 1], pts[k]).ids) ids.add(name); return [...ids].sort(); };

    // CP1: where a line leaves one core and enters another.
    for (const f of lines) for (const part of lineParts(f)) {
      const pts = part.map(map.to);
      const where = pts.map(p => { for (let c = 0; c < cores.length; c++) if (cores[c].holds(p)) return c; return -1; });
      let last = -1, lastAt = -1;
      for (let k = 0; k < pts.length; k++) {
        if (where[k] < 0) continue;
        if (last >= 0 && where[k] !== last) {
          const stretch = pts.slice(lastAt, k + 1);
          let length = 0; for (let i = 1; i < stretch.length; i++) length += Math.hypot(stretch[i][0] - stretch[i - 1][0], stretch[i][1] - stretch[i - 1][1]);
          // The middle of the stretch, along the line.
          let run = 0, mid = stretch[0]; for (let i = 1; i < stretch.length; i++) { const step = Math.hypot(stretch[i][0] - stretch[i - 1][0], stretch[i][1] - stretch[i - 1][1]); if (run + step >= length / 2) { const t = step ? (length / 2 - run) / step : 0; mid = [stretch[i - 1][0] + (stretch[i][0] - stretch[i - 1][0]) * t, stretch[i - 1][1] + (stretch[i][1] - stretch[i - 1][1]) * t]; break; } run += step; }
          add(cores[last].id, cores[where[k]].id, {kind: 'stream', d: length, mid, cross: crossedOn(stretch), line: id(f)});
        }
        last = where[k]; lastAt = k;
      }
    }
    // CP2: narrow places between two outlines.
    for (let i = 0; i < cores.length; i++) for (let j = i + 1; j < cores.length; j++) {
      const a = cores[i], b = cores[j];
      if (a.box[0] - b.box[2] > maxGapM || b.box[0] - a.box[2] > maxGapM || a.box[1] - b.box[3] > maxGapM || b.box[1] - a.box[3] > maxGapM) continue;
      const nearB = b.edges.filter(([r, t]) => !(Math.min(r[0], t[0]) - a.box[2] > maxGapM || a.box[0] - Math.max(r[0], t[0]) > maxGapM || Math.min(r[1], t[1]) - a.box[3] > maxGapM || a.box[1] - Math.max(r[1], t[1]) > maxGapM));
      const candidates = [];
      for (const [p, q] of a.edges) {
        if (Math.min(p[0], q[0]) - b.box[2] > maxGapM || b.box[0] - Math.max(p[0], q[0]) > maxGapM || Math.min(p[1], q[1]) - b.box[3] > maxGapM || b.box[1] - Math.max(p[1], q[1]) > maxGapM) continue;
        let best = null;
        for (const [r, t] of nearB) {
          const reach = best ? best.d : maxGapM;
          if (Math.min(r[0], t[0]) - Math.max(p[0], q[0]) > reach || Math.min(p[0], q[0]) - Math.max(r[0], t[0]) > reach || Math.min(r[1], t[1]) - Math.max(p[1], q[1]) > reach || Math.min(p[1], q[1]) - Math.max(r[1], t[1]) > reach) continue;
          const x = segmentPair(p, q, r, t);
          if (!best || x.d < best.d) best = x;
        }
        if (best && best.d <= maxGapM) candidates.push(best);
      }
      // And from the other side: a long straight edge of one core faces many edges of the other.
      const nearA = a.edges.filter(([p, q]) => !(Math.min(p[0], q[0]) - b.box[2] > maxGapM || b.box[0] - Math.max(p[0], q[0]) > maxGapM || Math.min(p[1], q[1]) - b.box[3] > maxGapM || b.box[1] - Math.max(p[1], q[1]) > maxGapM));
      for (const [r, t] of nearB) {
        let best = null;
        for (const [p, q] of nearA) {
          const reach = best ? best.d : maxGapM;
          if (Math.min(r[0], t[0]) - Math.max(p[0], q[0]) > reach || Math.min(p[0], q[0]) - Math.max(r[0], t[0]) > reach || Math.min(r[1], t[1]) - Math.max(p[1], q[1]) > reach || Math.min(p[1], q[1]) - Math.max(r[1], t[1]) > reach) continue;
          const x = segmentPair(p, q, r, t);
          if (!best || x.d < best.d) best = x;
        }
        if (best && best.d <= maxGapM) candidates.push(best);
      }
      candidates.sort((x, y) => x.d - y.d || x.p[0] - y.p[0] || x.p[1] - y.p[1] || x.q[0] - y.q[0] || x.q[1] - y.q[1]);
      const kept = [];
      for (const c of candidates) {
        const mid = [(c.p[0] + c.q[0]) / 2, (c.p[1] + c.q[1]) / 2];
        if (kept.some(k => Math.hypot(k.mid[0] - mid[0], k.mid[1] - mid[1]) < spacingM)) continue;
        kept.push({kind: 'gap', d: c.d, mid, cross: c.d >= 1 && roads.size ? roads.crossed(c.p, c.q).ids : []});
        if (kept.length >= perPair * 4) break;
      }
      for (const k of kept) add(a.id, b.id, k);
    }
    // CP3
    const pairs = [...found].map(([key, places]) => {
      // A gap place within spacingM of a stream place of the same pair is the same place.
      const streams = places.filter(p => p.kind === 'stream');
      const list = places.filter(p => p.kind === 'stream' || !streams.some(s => Math.hypot(s.mid[0] - p.mid[0], s.mid[1] - p.mid[1]) < spacingM));
      list.sort((x, y) => x.cross.length - y.cross.length || (x.kind === y.kind ? 0 : x.kind === 'stream' ? -1 : 1) || x.d - y.d || x.mid[0] - y.mid[0] || x.mid[1] - y.mid[1]);
      return {cores: key.split('|'), places: list.slice(0, perPair).map(p => ({kind: p.kind, gapM: Math.round(p.d), ...(roads.size ? {crossings: p.cross} : {}), at: point(p.mid), ...(p.line ? {line: p.line} : {})}))};
    }).sort((x, y) => (x.cores.join('|') < y.cores.join('|') ? -1 : 1));
    const every = pairs.flatMap(p => p.places);
    return {
      status: 'ok',
      engine: CROSSING_PLACES_VERSION,
      pairs,
      summary: {
        cores: cores.length, pairs: pairs.length, places: every.length,
        streamPlaces: every.filter(p => p.kind === 'stream').length, gapPlaces: every.filter(p => p.kind === 'gap').length,
        ...(roads.size ? {barriers: roads.size, placesCrossingNothing: every.filter(p => !p.crossings.length).length, pairsWithAPlaceCrossingNothing: pairs.filter(p => p.places.some(x => !x.crossings.length)).length} : {}),
      },
      reasons: [],
      warnings: [],
      limitations: [
        'A place is a point on a map to go and look at. A stream place is where a mapped stream passes from one core to the next; a gap place is where the two outlines come close. Nothing is known here about the culvert or bridge, the traffic, the banks, or who owns the ground.',
        'Places are found from outlines and centre lines. Nothing is claimed for how any species moves.',
      ],
      inputChecksum: canonicalHashSync({input, options: {maxGapM, spacingM, perPair}, engine: CROSSING_PLACES_VERSION}),
    };
  } catch (error) {
    return failed(`The crossing places could not be worked out: ${error?.message ?? error}`);
  }
}
