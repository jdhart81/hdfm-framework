// Loops by rule (DFM system design, S4: hierarchy, plus loops where one loss would split the network).
//
// spineNetwork finds the places where one disturbance separates cores. placeLoops proposes a link
// for each: it takes the stretch of spine the disturbance can cut, finds what lies on either side
// of it, and offers the shortest link between the two sides that stays clear of that stretch. It
// then runs spineNetwork again with the link added and keeps the link only if more core pairs are
// robust than before. Links a steward already has in mind (ridge lines read from elevation, a
// right-of-way) can be offered as candidates and are tried first.
//
// Invariants (tests in test/loops.test.mjs):
//   LP1 Verified or not proposed. Every proposed link was added to the input and re-tested by
//       spineNetwork under the same rules (roads, crossings, open water, minimum width, stepping
//       stones); it is kept only if more core pairs came out robust, or as many with fewer
//       separations (a weak point no longer parting a pair: a pair parted at two places needs two
//       links before it is robust). The before and after figures come from those runs, never
//       from the line graph.
//   LP2 Nothing existing is changed. The result holds proposals (connectors marked proposed: true
//       with kind 'planned', or the steward's own candidate unchanged); the input is not edited.
//   LP3 A generated link is a straight line between two points on the spine or on a core's edge.
//       It is a draft: no terrain, land cover or ownership went into its route, and the result
//       says so.
//   LP4 Consent. Each proposal lists the parcels it crosses and whether each has covering
//       consent. With options.coveredOnly, no generated or candidate link that leaves covered
//       parcels is tried. A proposal is never called committed.
//   LP5 What could not be fixed is reported, with the reason, for every single point of failure
//       left: no route clear of the weak stretch, none within maxLengthM, none that passed the
//       re-test, or the budget ran out. Robustness is never claimed beyond what the last run found.
//   LP7 No more ground than needed, within what was found: once the search ends, each proposal is
//       removed in turn (longest first) and stays removed if the rest leave as many robust pairs
//       and no more separations. Dropped links are named. This is not a search for the least
//       total length.
//   LP6 Bounded: at most options.maxLinks proposals and options.maxTrials re-tests.
//   I7  Bad input returns 'incomplete' with reasons, never a thrown error.
//   I8  Deterministic; an input checksum and engine version are recorded.

import * as turf from './turf.mjs';
import {canonicalHashSync} from './hash.mjs';
import {id, isLine, isPoly} from './geo.mjs';
import {spineNetwork, SPINE_LINK_KINDS} from './spine.mjs';

export const LOOPS_VERSION = 'dfm-loops-0.1.0';
const STEP_M = 25;       // spacing of the points a link may start or end at
const PER_ZONE = 3;      // generated links tried per weak stretch
const R = 6371008.8, D2R = Math.PI / 180;

const pairKey = p => `${p.a}|${p.b}`;

function unionFind(n) {
  const parent = Array.from({length: n}, (_, i) => i);
  const find = i => { while (parent[i] !== i) { parent[i] = parent[parent[i]]; i = parent[i]; } return i; };
  return {find, join: (a, b) => { const ra = find(a), rb = find(b); if (ra !== rb) parent[Math.max(ra, rb)] = Math.min(ra, rb); }};
}

/** Points every STEP_M along a line given in meters, ends included. */
function along(xy, step) {
  const out = [xy[0]];
  let carry = 0;
  for (let i = 1; i < xy.length; i++) {
    const [ax, ay] = xy[i - 1], [bx, by] = xy[i], len = Math.hypot(bx - ax, by - ay);
    let at = step - carry;
    while (at < len) { out.push([ax + ((bx - ax) * at) / len, ay + ((by - ay) * at) / len]); at += step; }
    carry = (carry + len) % step;
  }
  const last = xy[xy.length - 1], prev = out[out.length - 1];
  if (Math.hypot(last[0] - prev[0], last[1] - prev[1]) > 0.5) out.push(last); else out[out.length - 1] = last;
  return out;
}

/** A grid of points for "is anything within d of here" tests. */
function bins(points, size) {
  const map = new Map();
  for (const p of points) { const k = `${Math.floor(p[0] / size)},${Math.floor(p[1] / size)}`; if (!map.has(k)) map.set(k, []); map.get(k).push(p); }
  return (x, y, d) => {
    const n = Math.ceil(d / size), gx = Math.floor(x / size), gy = Math.floor(y / size);
    for (let i = -n; i <= n; i++) for (let j = -n; j <= n; j++)
      for (const p of map.get(`${gx + i},${gy + j}`) ?? []) if (Math.hypot(p[0] - x, p[1] - y) <= d) return true;
    return false;
  };
}

function validate(input, o) {
  const errors = [];
  for (const [k, lo, hi] of [['maxLinks', 1, 20], ['maxTrials', 1, 60]])
    if (!Number.isInteger(o[k]) || o[k] < lo || o[k] > hi) errors.push(`options.${k} must be a whole number from ${lo} to ${hi}.`);
  if (o.maxLengthM != null && !(Number.isFinite(o.maxLengthM) && o.maxLengthM >= 10 && o.maxLengthM <= 50000)) errors.push('options.maxLengthM must be a length in meters between 10 and 50,000.');
  if (o.maxLengthM != null && (typeof o.maxLengthSource !== 'string' || !o.maxLengthSource.trim())) errors.push('options.maxLengthSource must record where the longest allowed link comes from.');
  if (typeof o.coveredOnly !== 'boolean') errors.push('options.coveredOnly must be true or false.');
  if (o.coveredOnly && !(input?.parcels ?? []).length) errors.push('options.coveredOnly needs parcels with consent recorded.');
  if (!Array.isArray(o.candidates)) errors.push('options.candidates must be an array of link lines.');
  else {
    const taken = new Set([...(input?.streams ?? []), ...(input?.connectors ?? [])].map(f => id(f)));
    for (const [i, f] of o.candidates.entries()) {
      if (!f || !isLine(f)) { errors.push(`options.candidates[${i}] must be a line.`); continue; }
      if (!id(f) || id(f).includes('|')) errors.push(`options.candidates[${i}] needs properties.dfm_id without a "|" character.`);
      else if (taken.has(id(f))) errors.push(`Candidate ${id(f)} has the ID of a line already in the spine.`);
      else taken.add(id(f));
      if (!SPINE_LINK_KINDS.includes(f.properties?.kind)) errors.push(`Candidate ${id(f) || `[${i}]`} needs a kind: ${SPINE_LINK_KINDS.join(', ')}.`);
    }
  }
  for (const [i, f] of (Array.isArray(input?.parcels) ? input.parcels : []).entries()) if (!f || !isPoly(f) || !id(f)) errors.push(`parcels[${i}] must be a polygon with properties.dfm_id.`);
  return errors;
}

/**
 * Propose loops for a spine's single points of failure (LP1-LP6).
 * @param {object} input - as for spineNetwork, with parcels? (consent on each) for LP4.
 * @param {object} [options] - {candidates?: link lines to try first (dfm_id, kind), maxLinks = 4,
 *   maxTrials = 12, maxLengthM? + maxLengthSource, coveredOnly = false, cutBudget?}
 * @returns {object} {engine, inputChecksum, status, reasons, warnings, before, after, proposals,
 *   unresolved, dropped, trials, limitations}. before and after are {linkedPairs, robustPairs, totalPairs,
 *   rho2, loops, singlePointsOfFailure}. Each proposal: {feature, source: 'generated'|'candidate',
 *   lengthM, robustPairsGained, separationsRemoved, nowRobust: [{a, b}], crosses: [{parcel, consent}],
 *   needsConsent: [parcel]}.
 */
export function placeLoops(input, options = {}) {
  let base;
  try { base = {engine: LOOPS_VERSION, inputChecksum: canonicalHashSync({input: input ?? null, options: options ?? null})}; }
  catch (e) { return {engine: LOOPS_VERSION, inputChecksum: null, status: 'incomplete', reasons: [`Invalid input: ${e.message}`], warnings: []}; }
  try {
    if (!options || typeof options !== 'object' || Array.isArray(options)) return {...base, status: 'incomplete', reasons: ['options must be an object.'], warnings: []};
    const o = {candidates: [], maxLinks: 4, maxTrials: 12, coveredOnly: false, ...options};
    const errors = validate(input, o);
    if (errors.length) return {...base, status: 'incomplete', reasons: errors, warnings: []};
    const run = inp => spineNetwork(inp, {graph: true, ...(o.cutBudget ? {cutBudget: o.cutBudget} : {})});
    let net = run(input);
    if (net.status !== 'ok') return {...base, status: 'incomplete', reasons: net.reasons, warnings: net.warnings};
    const warnings = [...net.warnings];
    const figures = n => ({separations: n.singlePointsOfFailure ? n.singlePointsOfFailure.reduce((t, f) => t + f.separates.length, 0) : null, linkedPairs: n.summary.linkedPairs, robustPairs: n.summary.robustPairs, totalPairs: n.summary.totalPairs, rho2: n.summary.rho2, loops: n.summary.loops, singlePointsOfFailure: n.singlePointsOfFailure?.length ?? null});
    const before = figures(net);
    const limitations = [
      'A generated link is a straight line between two points on the spine or a core\'s edge. No terrain, land cover or ownership went into its route: walk it and redraw it on the ground before it is anyone\'s plan.',
      'Each proposal was re-tested by the network analysis and either made more core pairs robust or removed a place where one disturbance parts a pair; "robust" carries that analysis\'s meaning and limits (one disturbance of the stated width, not fire, storm or pests).',
      'A proposal is not a commitment and not consent: every parcel it crosses is listed with its consent as recorded.',
      'Proposals are found one at a time, the worst weak point first; a different order, or a link no rule here generates, may do better with less ground.',
    ];
    if (net.summary.robustPairs == null) return {...base, status: 'ok', reasons: [], warnings, before, after: before, proposals: [], unresolved: [], trials: 0, limitations: ['Robustness could not be tested on this spine (see warnings), so no loop is proposed.', ...limitations]};

    // A local frame in meters.
    const all = [...net.graph.nodes, ...(input.coreAreas ?? []).flatMap(c => turf.bbox(c)).reduce((t, v, i, a) => (i % 2 ? t : [...t, [v, a[i + 1]]]), [])];
    const lon0 = all.reduce((t, c) => t + c[0], 0) / all.length, lat0 = all.reduce((t, c) => t + c[1], 0) / all.length, k = Math.cos(lat0 * D2R);
    const toXY = c => [(c[0] - lon0) * D2R * R * k, (c[1] - lat0) * D2R * R], fromXY = ([x, y]) => [Math.round((lon0 + x / (D2R * R * k)) * 1e7) / 1e7, Math.round((lat0 + y / (D2R * R)) * 1e7) / 1e7];
    const parcels = (input.parcels ?? []).slice().sort((a, b) => (id(a) < id(b) ? -1 : 1));
    const crossed = line => parcels.filter(f => turf.booleanIntersects(line, f)).map(f => ({parcel: id(f), consent: f.properties?.consent === 'covered' ? 'covered' : 'none'}));
    const coveredParcels = parcels.filter(f => f.properties?.consent === 'covered');
    const allCovered = line => {
      // Every point sampled along the line (about every 10 m) lies in a parcel with covering consent.
      const xy = (line.geometry.type === 'LineString' ? [line.geometry.coordinates] : line.geometry.coordinates).flatMap(part => along(part.map(toXY), 10));
      return xy.every(q => { const pt = turf.point(fromXY(q)); return coveredParcels.some(f => turf.booleanIntersects(pt, f)); });
    };
    const linkWidth = input.params.connectorWidthM ?? (Math.floor((input.params.minWidthM * (1 + (input.params.pinchFraction ?? 0.1))) / 5) + 1) * 5;

    let current = input, trials = 0, outOfTrials = false;
    const proposals = [], given = new Map(), candidates = o.candidates.slice().sort((a, b) => (id(a) < id(b) ? -1 : 1));
    const taken = new Set([...(input.streams ?? []), ...(input.connectors ?? []), ...candidates].map(id));
    const robustSet = n => new Set(n.coreLinks.filter(l => l.robust).map(pairKey));
    const zoneKey = f => f.location.join(',');
    // How many (weak point, core pair) separations the analysis reports.
    const separations = n => n.singlePointsOfFailure.reduce((t, f) => t + f.separates.length, 0);

    while (proposals.length < o.maxLinks && net.singlePointsOfFailure.length) {
      const g = net.graph, rho = g.disturbanceWidthM / 2;
      // Anchor points: along every live section, and around every core's edge.
      const pts = [], uf = [];
      const nodeIx = new Map(), coreIx = new Map();
      const add = (xy, meta) => { pts.push({xy, ...meta}); return pts.length - 1; };
      const chains = [];
      for (const s of g.sections) {
        if (s.severed) continue;
        const line = along(s.coordinates.map(toXY), STEP_M).map(xy => add(xy, {half: s.widthM / 2}));
        chains.push({line, u: s.u, v: s.v});
      }
      const coreIds = (input.coreAreas ?? []).map(id).sort();
      const rings = [];
      for (const c of (input.coreAreas ?? []).slice().sort((a, b) => (id(a) < id(b) ? -1 : 1))) {
        const outer = (c.geometry.type === 'Polygon' ? [c.geometry.coordinates] : c.geometry.coordinates).map(poly => poly[0]);
        rings.push({core: id(c), ix: outer.flatMap(ring => along(ring.map(toXY), STEP_M).map(xy => add(xy, {half: 0, core: id(c)})))});
      }
      for (let i = 0; i < g.nodes.length; i++) nodeIx.set(i, add(toXY(g.nodes[i]), {half: 0, node: true}));
      for (const c of coreIds) coreIx.set(c, add([NaN, NaN], {half: 0, hub: true}));

      let accepted = null;
      const reasons = [];
      for (const [fi, failure] of net.singlePointsOfFailure.entries()) {
        if (given.has(zoneKey(failure))) continue;
        const centers = g.zones[fi].map(toXY), hit = bins(centers, Math.max(50, rho));
        const reachPad = (g.spacingM ?? 0) * Math.SQRT1_2;
        const cut = i => !pts[i].hub && !pts[i].core && hit(pts[i].xy[0], pts[i].xy[1], rho + pts[i].half + reachPad);
        const u = unionFind(pts.length);
        for (const ch of chains) {
          for (let i = 1; i < ch.line.length; i++) if (!cut(ch.line[i - 1]) && !cut(ch.line[i])) u.join(ch.line[i - 1], ch.line[i]);
          if (!cut(ch.line[0]) && !cut(nodeIx.get(ch.u))) u.join(ch.line[0], nodeIx.get(ch.u));
          if (!cut(ch.line.at(-1)) && !cut(nodeIx.get(ch.v))) u.join(ch.line.at(-1), nodeIx.get(ch.v));
        }
        // A disturbance does not remove core habitat: a core stays joined to its edge and to its attachments.
        for (const r of rings) for (const i of r.ix) u.join(i, coreIx.get(r.core));
        for (const a of g.attachments) if (!cut(nodeIx.get(a.node))) u.join(nodeIx.get(a.node), coreIx.get(a.core));
        const split = failure.separates.find(p => u.find(coreIx.get(p.a)) !== u.find(coreIx.get(p.b)));
        const tries = [];
        // The steward's candidates first: those whose ends land on the two sides.
        const sideOf = xy => { let best = null, bd = Infinity; for (let i = 0; i < pts.length; i++) { if (pts[i].hub || cut(i)) continue; const d = Math.hypot(pts[i].xy[0] - xy[0], pts[i].xy[1] - xy[1]); if (d < bd) { bd = d; best = i; } } return bd <= STEP_M + linkWidth / 2 ? u.find(best) : null; };
        for (const c of candidates) {
          if (proposals.some(p => id(p.feature) === id(c))) continue;
          const cs = c.geometry.type === 'LineString' ? c.geometry.coordinates : c.geometry.coordinates.flat();
          const a = sideOf(toXY(cs[0])), b = sideOf(toXY(cs.at(-1)));
          if (a == null || b == null || a === b) continue;
          if (o.coveredOnly && !allCovered(c)) continue;
          tries.push({feature: c, source: 'candidate', lengthM: turf.length(c, {units: 'meters'})});
        }
        if (split) {
          const A = u.find(coreIx.get(split.a)), B = u.find(coreIx.get(split.b));
          const sa = [], sb = [];
          for (let i = 0; i < pts.length; i++) { if (pts[i].hub || cut(i)) continue; const r = u.find(i); if (r === A) sa.push(i); else if (r === B) sb.push(i); }
          const pairs = [];
          for (const i of sa) for (const j of sb) {
            const d = Math.hypot(pts[i].xy[0] - pts[j].xy[0], pts[i].xy[1] - pts[j].xy[1]);
            if (d >= 10 && (o.maxLengthM == null || d <= o.maxLengthM)) pairs.push([d, i, j]);
          }
          pairs.sort((x, y) => x[0] - y[0] || x[1] - y[1] || x[2] - y[2]);
          const clear = rho + linkWidth / 2 + reachPad, chosen = [];
          let tooLong = !pairs.length && sa.length && sb.length;
          for (const [d, i, j] of pairs) {
            if (chosen.length >= PER_ZONE) break;
            const [ax, ay] = pts[i].xy, [bx, by] = pts[j].xy;
            // Different from the links already chosen, by at least a disturbance width at one end.
            if (chosen.some(c => Math.hypot(c[0] - ax, c[1] - ay) < 2 * rho && Math.hypot(c[2] - bx, c[3] - by) < 2 * rho)) continue;
            const n = Math.max(1, Math.ceil(d / 10));
            let ok = true;
            for (let s = 0; s <= n && ok; s++) if (hit(ax + ((bx - ax) * s) / n, ay + ((by - ay) * s) / n, clear)) ok = false;
            if (!ok) continue;
            const feature = {type: 'Feature', geometry: {type: 'LineString', coordinates: [fromXY([ax, ay]), fromXY([bx, by])]}, properties: {kind: 'planned', proposed: true, proposed_by: LOOPS_VERSION}};
            if (o.coveredOnly && !allCovered(feature)) continue;
            chosen.push([ax, ay, bx, by]);
            tries.push({feature, source: 'generated', lengthM: d});
          }
          if (!tries.length) reasons.push([failure, tooLong ? `No link of ${o.maxLengthM} m or less joins the two sides of this weak stretch.` : o.coveredOnly ? 'No straight link clear of this weak stretch stays on parcels with covering consent.' : 'No straight link between the two sides stays clear of this weak stretch.']);
        } else if (!tries.length) reasons.push([failure, 'The line graph does not show which lines lie on either side of this weak point (it may sit where corridors merge or at a core\'s edge), so no link is generated.']);

        let failedTest = false;
        for (const t of tries) {
          if (trials >= o.maxTrials) { outOfTrials = true; break; }
          let feature = t.feature;
          if (t.source === 'generated') { let n = proposals.length + 1; while (taken.has(`loop-${n}`)) n++; feature = {...feature, properties: {dfm_id: `loop-${n}`, ...feature.properties}}; }
          const trialInput = {...current, connectors: [...(current.connectors ?? []), feature]};
          trials++;
          const next = run(trialInput);
          if (next.status !== 'ok' || next.summary.robustPairs == null) { failedTest = true; continue; }
          const gained = next.summary.robustPairs - net.summary.robustPairs, removed = separations(net) - separations(next);
          if (gained < 0 || (gained === 0 && removed <= 0)) { failedTest = true; continue; }
          const was = robustSet(net), line = turf.feature(feature.geometry);
          const crosses = crossed(line);
          taken.add(id(feature));
          accepted = {next, trialInput, proposal: {feature, source: t.source, lengthM: Math.round(t.lengthM), robustPairsGained: gained, separationsRemoved: removed,
            nowRobust: next.coreLinks.filter(l => l.robust && !was.has(pairKey(l))).map(({a, b}) => ({a, b})),
            fixes: failure.location, crosses, needsConsent: crosses.filter(c => c.consent !== 'covered').map(c => c.parcel)}};
          break;
        }
        if (accepted || outOfTrials) break;
        if (tries.length && failedTest) reasons.push([failure, `${tries.length} link${tries.length === 1 ? '' : 's'} tried here; none removed a separation when re-tested (a road or open water may be in the way).`]);
      }
      // Zones that could not be fixed are not tried again while the network is unchanged.
      if (!accepted) { for (const [f, why] of reasons) given.set(zoneKey(f), why); break; }
      proposals.push(accepted.proposal); current = accepted.trialInput; net = accepted.next; given.clear();
    }

    // LP7: drop any proposal the rest make unnecessary, longest first.
    const dropped = [];
    if (proposals.length > 1) {
      for (const p of proposals.slice().sort((a, b) => b.lengthM - a.lengthM || (id(a.feature) < id(b.feature) ? -1 : 1))) {
        if (trials >= o.maxTrials) { warnings.push(`The limit of ${o.maxTrials} re-tests was reached before every proposal was tested for being unnecessary.`); break; }
        const without = {...current, connectors: current.connectors.filter(f => f !== p.feature)};
        trials++;
        const next = run(without);
        if (next.status !== 'ok' || next.summary.robustPairs == null || next.summary.robustPairs < net.summary.robustPairs || separations(next) > separations(net)) continue;
        dropped.push(id(p.feature)); proposals.splice(proposals.indexOf(p), 1); current = without; net = next;
      }
    }
    const after = figures(net);
    const unresolved = net.singlePointsOfFailure.map(f => ({location: f.location, separates: f.separates, nearLines: f.nearLines,
      reason: given.get(zoneKey(f)) ?? (outOfTrials ? `The limit of ${o.maxTrials} re-tests was reached before this weak point was tried.` : proposals.length >= o.maxLinks ? `The limit of ${o.maxLinks} proposed links was reached before this weak point was tried.` : 'Not tried: an earlier weak point could not be fixed, and the search stops there.')}));
    for (const w of net.warnings) if (!warnings.includes(w)) warnings.push(w);
    return {...base, status: 'ok', reasons: [], warnings, before, after, proposals, unresolved, dropped, trials,
      parameters: {maxLinks: o.maxLinks, maxTrials: o.maxTrials, maxLengthM: o.maxLengthM ?? null, maxLengthSource: o.maxLengthSource ?? null, coveredOnly: o.coveredOnly, candidates: candidates.map(id), anchorSpacingM: STEP_M, linkWidthM: linkWidth, disturbanceWidthM: net.graph.disturbanceWidthM},
      limitations};
  } catch (e) {
    return {...base, status: 'incomplete', reasons: [`Geometry engine error: ${e.message}`], warnings: []};
  }
}
