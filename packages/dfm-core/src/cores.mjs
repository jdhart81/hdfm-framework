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

import * as turf from './turf.mjs';
import {id, isPoly, areaM2, union, intersect, parts} from './geo.mjs';
import {near} from './boxclip.mjs';
import {canonicalHashSync} from './hash.mjs';
import {landscapePlan} from './landscape.mjs';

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
