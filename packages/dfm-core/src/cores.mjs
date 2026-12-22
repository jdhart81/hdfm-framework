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

import * as turf from './turf.mjs';
import {id, isPoly, areaM2, union, intersect, parts} from './geo.mjs';
import {near} from './boxclip.mjs';
import {canonicalHashSync} from './hash.mjs';
import {landscapePlan} from './landscape.mjs';
import {projector} from './branching.mjs';
import {segmentPair} from './tiein.mjs';
import {barrierIndex, barrierProblem} from './barriers.mjs';

export const CORES_VERSION = 'dfm-cores-0.1.0';
export const CORE_LIMITS = Object.freeze({cores: 2000});

const fail = (reasons, warnings = []) => ({status: 'incomplete', engine: CORES_VERSION, reasons: [].concat(reasons), warnings});
const round3 = x => Math.round(x * 1e3) / 1e3;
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

    const coresIn = [...plain.cores].sort((a, b) => (id(a) < id(b) ? -1 : id(a) > id(b) ? 1 : 0));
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
    for (const j of account.joins) merge(j.cores[0], j.cores[1]);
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
