// The loop design: where to add links to a stream backbone so the corridor network stops being
// a tree. A dendritic network drains well and connects badly: every line is the only way to
// what lies upstream of it, so one cut anywhere cuts off everything above. The design adds
// links between the tips of neighbouring branches, across the divides between them. Each link
// closes a loop, and every line on a loop stops being a single point of failure. Links are
// added in order of how much exposure they remove for the corridor they cost, until the
// landscape's share reaches the target inside the method's 20 to 30 percent.
// Invariants (tests in test/branching.test.mjs):
//   LD1 The backbone is the input's lines, read as landscapePlan reads them (LS1, LS3): the
//       same corridors, the same tree, the same landscape and share.
//   LD2 A candidate link runs straight from the tip of a branch that nothing flows into, to
//       the tip of another such branch or to the nearest point of another line that is not on
//       the first tip's own way to the outlet. It is at least options.minLinkM and at most
//       options.maxLinkM long, it crosses no line of the backbone, and it crosses no link
//       already chosen.
//   LD3 Exposure is the corridor a single cut cuts off, averaged over every place on the
//       network a cut could fall: for each line that is the only way to what lies upstream of
//       it (a bridge), its length times the corridor upstream of it including itself, summed,
//       over the network's whole length. Corridor here is length times width; overlaps are not
//       removed (the shares in LD5 are exact).
//   LD4 A link takes off the bridge list every line on the way between its two ends through
//       the tree, short of the line where the two ways meet and short of a line it lands on
//       between that line's ends (so the count never flatters the design). Links are chosen
//       greedily: most exposure removed for each hectare of link corridor, ties to the shorter
//       link, then by id. A link that removes no exposure is never chosen.
//   LD4b When no link is left that removes exposure and the share is still short of the target,
//       links are added for cover: the candidate whose middle lies farthest from every line of
//       the backbone and every link already chosen, first, and only while that distance is
//       more than a link width, so a cover link's corridor is mostly new ground. These are second loops and joins
//       between the networks of separate outlets; they are marked `purpose: 'cover'`, and no
//       exposure is claimed for them.
//   LD5 Choosing stops when the landscape share reaches options.targetShare (default: the
//       middle of LANDSCAPE_SHARE_BAND) or no candidate is left, and the last links chosen are
//       dropped while the share is above the band's upper end. The share is exact, not an
//       estimate: each link's corridor is drafted as deriveSpine drafts a connector of that
//       width, and what it adds is its area inside the landscape less everything already
//       there. Handing the links to landscapePlan as connectors, with the same landscape,
//       gives the same share.
//   LD6 The result says what it could not do: a target not reached, and why.
//   LD7 A link is a straight line on the map between two points. It is a proposal for a person
//       to walk: the design does not know the ground between the tips (it reads no elevation,
//       roads, water or ownership), and nothing is claimed for species movement.
//   LD8 Deterministic: the same input and options give the same result and checksum.
import * as turf from './turf.mjs';
import {id, lineParts, areaM2, union, intersect, difference} from './geo.mjs';
import {near} from './boxclip.mjs';
import {deriveSpine} from './spine.mjs';
import {canonicalHashSync} from './hash.mjs';
import {landscapePlan, LANDSCAPE_SHARE_BAND} from './landscape.mjs';
import {barrierIndex, barrierProblem} from './barriers.mjs';

export const BRANCHING_VERSION = 'dfm-branching-0.1.0';
export const BRANCHING_LIMITS = Object.freeze({links: 400, candidatesPerTip: 6, draftBatch: 1500});
const LINK_PREFIX = 'loop-link-';

const fail = (reasons, warnings = []) => ({status: 'incomplete', engine: BRANCHING_VERSION, reasons: [].concat(reasons), warnings});

/** A local flat map in metres around a point: good to a part in a thousand over a landscape. */
export function projector(lon0, lat0) {
  const kx = Math.cos((lat0 * Math.PI) / 180) * 111320, ky = 110540;
  return {to: ([x, y]) => [(x - lon0) * kx, (y - lat0) * ky], from: ([x, y]) => [x / kx + lon0, y / ky + lat0]};
}
export const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
/** The nearest point of segment ab to p, and its distance. */
export function nearestOnSegment(p, a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1], l2 = dx * dx + dy * dy;
  const t = l2 ? Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2)) : 0;
  const q = [a[0] + t * dx, a[1] + t * dy];
  return {point: q, d: dist(p, q)};
}
/** Whether segments ab and cd cross or touch. */
export function segmentsMeet(a, b, c, d) {
  const o = (p, q, r) => (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
  const o1 = o(a, b, c), o2 = o(a, b, d), o3 = o(c, d, a), o4 = o(c, d, b);
  if ((o1 > 0) !== (o2 > 0) && (o3 > 0) !== (o4 > 0) && o1 !== 0 && o2 !== 0 && o3 !== 0 && o4 !== 0) return true;
  const on = (p, q, r) => Math.min(p[0], q[0]) <= r[0] && r[0] <= Math.max(p[0], q[0]) && Math.min(p[1], q[1]) <= r[1] && r[1] <= Math.max(p[1], q[1]);
  return (o1 === 0 && on(a, b, c)) || (o2 === 0 && on(a, b, d)) || (o3 === 0 && on(c, d, a)) || (o4 === 0 && on(c, d, b));
}

/**
 * Design loops for a stream backbone.
 * @param {object} input - as landscapePlan takes it: {streams, connectors?, water?, landscape?, params}
 * @param {object} [options] - {targetShare?: a share inside the band, maxLinkM?: longest link (default 1500),
 *   minLinkM?: shortest link (default the link width), linkWidthM?: width of a link's corridor
 *   (default params.connectorWidthM, else the narrowest corridor of the backbone),
 *   linkWidthSource?: where a stated linkWidthM comes from (required with linkWidthM), outlet?}
 * @returns {object} {status, engine, links: GeoJSON connector features to review, chosen: [{id, from, to,
 *   lengthM, widthM, bridgesClosed, exposureRemovedHa}], before, after, band, target, reasons, warnings, limitations, inputChecksum}
 */
export function loopDesign(given, options = {}) {
  try {
    // Barriers (BR1 to BR3 in barriers.mjs) shape the choice of links; the backbone is read without them.
    const {barriers, ...input} = given ?? {};
    const barrierTrouble = barrierProblem(barriers);
    if (barrierTrouble) return fail(barrierTrouble);
    const [low, high] = LANDSCAPE_SHARE_BAND;
    const target = options.targetShare ?? (low + high) / 2;
    if (!Number.isFinite(target) || target < low || target > high) return fail(`targetShare must be a share from ${low} to ${high}.`);
    const maxLinkM = options.maxLinkM ?? 1500;
    if (!Number.isFinite(maxLinkM) || maxLinkM < 50 || maxLinkM > 10000) return fail('maxLinkM must be a length from 50 to 10,000 m.');
    // LD1: the backbone as landscapePlan reads it.
    const base = landscapePlan({...input, parcels: []}, options.outlet != null ? {outlet: options.outlet} : {});
    if (base.status !== 'ok') return {...fail(base.reasons, base.warnings), engine: BRANCHING_VERSION};
    const lineFeatures = new Map([...(input.streams ?? []), ...(input.connectors ?? [])].map(f => [id(f), f]));
    const rows = base.branches, ix = new Map(rows.map((b, i) => [b.id, i]));
    const parent = rows.map(b => (b.parent == null ? -1 : ix.get(b.parent)));
    let linkWidthM = options.linkWidthM, linkWidthSource = options.linkWidthSource;
    if (linkWidthM != null) {
      if (!Number.isFinite(linkWidthM) || linkWidthM < 10 || linkWidthM > 2000) return fail('linkWidthM must be a width from 10 to 2,000 m.');
      if (typeof linkWidthSource !== 'string' || !linkWidthSource.trim()) return fail('linkWidthSource must record where the link width comes from.');
    } else if (input.params?.connectorWidthM != null) { linkWidthM = input.params.connectorWidthM; linkWidthSource = input.params.connectorWidthSource; }
    else { linkWidthM = Math.min(...rows.map(b => b.widthM)); linkWidthSource = `The narrowest corridor of the backbone (${linkWidthM} m)`; }
    const minLinkM = options.minLinkM ?? linkWidthM;
    if (!Number.isFinite(minLinkM) || minLinkM < 1 || minLinkM >= maxLinkM) return fail('minLinkM must be a length of at least 1 m and below maxLinkM.');

    // ---- the backbone on a flat map
    const all = turf.bbox(turf.featureCollection([...lineFeatures.values()]));
    const map = projector((all[0] + all[2]) / 2, (all[1] + all[3]) / 2);
    const parts = rows.map(b => lineParts(lineFeatures.get(b.id)).map(part => part.map(map.to)));
    const segments = []; // [line, a, b]
    parts.forEach((ps, i) => { for (const part of ps) for (let k = 1; k < part.length; k++) segments.push([i, part[k - 1], part[k]]); });
    const lengthM = parts.map(ps => ps.reduce((t, part) => t + part.slice(1).reduce((s, c, k) => s + dist(part[k], c), 0), 0));
    const nearestOnLine = (p, i) => { let best = null; for (const part of parts[i]) for (let k = 1; k < part.length; k++) { const n = nearestOnSegment(p, part[k - 1], part[k]); if (!best || n.d < best.d) best = n; } return best; };
    // A tip: the end of a line nothing flows into that is farther from the line it flows into.
    const leaf = rows.map(b => b.children.length === 0);
    const tips = [];
    rows.forEach((b, i) => {
      if (!leaf[i]) return;
      const ends = [parts[i][0][0], parts[i].at(-1).at(-1)];
      const tip = parent[i] < 0 ? ends[0] : ends.map(e => [nearestOnLine(e, parent[i]).d, e]).sort((x, y) => y[0] - x[0])[0][1];
      tips.push({line: i, point: tip});
    });

    // ---- the tree (LD3)
    const ha = i => (lengthM[i] * rows[i].widthM) / 1e4;
    const kids = rows.map(() => []);
    parent.forEach((p, i) => { if (p >= 0) kids[p].push(i); });
    const depthOrder = []; // parents before children
    { const queue = parent.map((p, i) => (p < 0 ? i : -1)).filter(i => i >= 0); while (queue.length) { const i = queue.shift(); depthOrder.push(i); queue.push(...kids[i]); } }
    const upstreamHa = rows.map((b, i) => ha(i));
    for (const i of [...depthOrder].reverse()) if (parent[i] >= 0) upstreamHa[parent[i]] += upstreamHa[i];
    const rootOf = rows.map(() => -1), depth = rows.map(() => 0);
    for (const i of depthOrder) { rootOf[i] = parent[i] < 0 ? i : rootOf[parent[i]]; depth[i] = parent[i] < 0 ? 0 : depth[parent[i]] + 1; }
    const isAncestor = (a, of) => { for (let x = of; x >= 0; x = parent[x]) if (x === a) return true; return false; };
    /** LD4: the lines on the way from line a (whole) to line b through the tree, short of where the ways meet. */
    const between = (a, b, wholeB) => {
      const wayA = [], wayB = [];
      let x = a, y = b;
      while (x !== y) {
        if (depth[x] >= depth[y]) { wayA.push(x); x = parent[x]; } else { wayB.push(y); y = parent[y]; }
        if (x < 0 || y < 0) return null;
      }
      return [...wayA, ...(wholeB ? wayB : wayB.filter(i => i !== b))];
    };
    const totalLengthM = lengthM.reduce((a, b) => a + b, 0);
    const bridge = rows.map(() => true);
    const exposure = () => rows.reduce((t, b, i) => t + (bridge[i] ? lengthM[i] * upstreamHa[i] : 0), 0);

    // ---- candidates (LD2)
    const tipOf = new Map(tips.map(t => [t.line, t]));
    const candidates = [];
    for (const t of tips) {
      const found = [];
      for (let j = 0; j < rows.length; j++) {
        if (j === t.line || isAncestor(j, t.line)) continue;
        const other = tipOf.get(j);
        if (other) {
          const d = dist(t.point, other.point);
          if (d <= maxLinkM && d >= minLinkM && rows[t.line].id < rows[j].id) found.push({d, to: j, point: other.point, tipToTip: true});
        }
        const n = nearestOnLine(t.point, j);
        // A landing between a line's ends; a landing on its tip is the tip-to-tip link above.
        if (n.d <= maxLinkM && n.d >= minLinkM && !(other && dist(n.point, other.point) < 1)) found.push({d: n.d, to: j, point: n.point, tipToTip: false});
      }
      found.sort((a, b) => a.d - b.d || (rows[a.to].id < rows[b.to].id ? -1 : 1));
      for (const f of found.slice(0, BRANCHING_LIMITS.candidatesPerTip)) candidates.push({from: t.line, a: t.point, ...f});
    }
    // A link crosses no line of the backbone: it may only touch the two lines it joins, at its ends.
    const shrink = (a, b, m) => { const l = dist(a, b), u = [(b[0] - a[0]) / l, (b[1] - a[1]) / l]; return [[a[0] + u[0] * m, a[1] + u[1] * m], [b[0] - u[0] * m, b[1] - u[1] * m]]; };
    const passable = candidates.filter(c => {
      const [a, b] = shrink(c.a, c.point, Math.min(2, c.d / 4));
      return !segments.some(([, p, q]) => segmentsMeet(a, b, p, q));
    }).map(c => ({...c, path: rootOf[c.from] === rootOf[c.to] ? between(c.from, c.to, c.tipToTip) ?? [] : []}));
    // BR2: no link across a barrier that blocks; the barriers each other link crosses are named.
    const roads = barrierIndex(barriers, map);
    let blockedLinks = 0;
    const usable = roads.size ? passable.filter(c => { const x = roads.crossed(c.a, c.point); c.cross = x.ids; if (x.blocked) blockedLinks++; return !x.blocked; }) : passable;
    if (!roads.size) for (const c of usable) c.cross = [];
    // LD5: each candidate's corridor, drafted as a connector of the link width is drafted.
    const featureOf = (c, name) => ({
      type: 'Feature',
      properties: {dfm_id: name, kind: 'ridge', width_m: linkWidthM, width_source: linkWidthSource, proposed_by: BRANCHING_VERSION, from: rows[c.from].id, to: rows[c.to].id},
      geometry: {type: 'LineString', coordinates: [map.from(c.a), map.from(c.point)].map(([x, y]) => [Math.round(x * 1e6) / 1e6, Math.round(y * 1e6) / 1e6])},
    });
    if (usable.length) {
      // LD5b: a whole watershed has more candidates than one draft takes (the engine's feature
      // limit), so they are drafted in batches. A candidate's corridor depends on that candidate
      // alone, so the batches give the same shapes as one draft would.
      const batch = Math.max(1, Math.floor(options._draftBatch ?? BRANCHING_LIMITS.draftBatch));
      const shapes = new Map();
      for (let at = 0; at < usable.length; at += batch) {
        const drafted = deriveSpine({streams: [], connectors: usable.slice(at, at + batch).map((c, k) => featureOf(c, `candidate-${at + k}`)), water: input.water ?? [], params: input.params});
        if (drafted.status !== 'ok') return {...fail(drafted.reasons, drafted.warnings), engine: BRANCHING_VERSION};
        for (const f of drafted.features) shapes.set(String(f.properties.source_id), f);
      }
      usable.forEach((c, k) => { c.shape = shapes.get(`candidate-${k}`); c.box = turf.bbox(c.shape); });
    }
    // The landscape, as landscapePlan takes it (LS2).
    let landscape = input.landscape ?? null;
    if (!landscape) {
      let w = Infinity, s = Infinity, e = -Infinity, n = -Infinity;
      for (const f of lineFeatures.values()) for (const part of lineParts(f)) for (const c of part) { w = Math.min(w, c[0]); e = Math.max(e, c[0]); s = Math.min(s, c[1]); n = Math.max(n, c[1]); }
      landscape = turf.polygon([[[w, s], [e, s], [e, n], [w, n], [w, s]]]);
    }
    const landscapeBox = turf.bbox(landscape);
    const inLandscape = (f, b) => (b[0] >= landscapeBox[0] && b[1] >= landscapeBox[1] && b[2] <= landscapeBox[2] && b[3] <= landscapeBox[3] && !input.landscape ? f : intersect(f, near(landscape, f) ?? null));
    const meets = (a, b) => a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3];
    const corridorBoxes = base.features.map(f => turf.bbox(f));
    const laid = []; // corridors of the links chosen so far
    /** What a link's corridor adds: its area inside the landscape, less everything already there. */
    const addedM2 = c => {
      const shape = inLandscape(c.shape, c.box);
      if (!shape) return 0;
      const there = [...base.features.filter((f, i) => meets(corridorBoxes[i], c.box)).map(f => near(f, c.shape, c.box)), ...laid.filter(l => meets(l.box, c.box)).map(l => l.shape)].filter(Boolean);
      const cover = union(there);
      return areaM2(cover ? difference(shape, cover) : shape);
    };
    usable.forEach(c => { c.key = `${rows[c.from].id}>${rows[c.to].id}${c.tipToTip ? '' : '*'}`; c.costHa = (Math.max(1, c.d - rows[c.from].widthM / 2 - rows[c.to].widthM / 2) * linkWidthM) / 1e4; });

    // ---- choosing (LD4, LD5)
    const before = {share: base.summary.planShare, planHa: base.summary.planHa, bridges: rows.length, exposureHa: Math.round((exposure() / totalLengthM) * 10) / 10};
    const chosen = [];
    let planM2 = base.summary.planHa * 1e4;
    const landscapeM2 = base.summary.landscapeHa * 1e4;
    const take = (c, more) => { const m2 = addedM2(c); laid.push({shape: c.shape, box: c.box}); planM2 += m2; chosen.push({c, m2, ...more}); };
    const left = new Set(usable);
    const clearance = new Map();
    let cleared = false;
    const grow = () => {
    while (chosen.length < BRANCHING_LIMITS.links && planM2 / landscapeM2 < target) {
      let best = null;
      for (const c of left) {
        const gain = c.path.reduce((t, i) => t + (bridge[i] ? lengthM[i] * upstreamHa[i] : 0), 0);
        if (!(gain > 0)) continue;
        const score = gain / c.costHa;
        const fewer = best ? c.cross.length - best.c.cross.length : -1;
        if (!best || fewer < 0 || (fewer === 0 && (score > best.score || (score === best.score && (c.d < best.c.d || (c.d === best.c.d && c.key < best.c.key)))))) best = {c, gain, score};
      }
      if (!best) break;
      const {c, gain} = best;
      left.delete(c);
      const [a, b] = shrink(c.a, c.point, Math.min(2, c.d / 4));
      for (const o of [...left]) { const [p, q] = shrink(o.a, o.point, Math.min(2, o.d / 4)); if (segmentsMeet(a, b, p, q)) left.delete(o); }
      const closed = c.path.filter(i => bridge[i]);
      for (const i of closed) bridge[i] = false;
      take(c, {closed: closed.length, removedHa: gain / totalLengthM, purpose: 'loop'});
    }
    // LD4b: cover, where no exposure is left to remove.
    const middle = c => [(c.a[0] + c.point[0]) / 2, (c.a[1] + c.point[1]) / 2];
    const clearOf = (m, a, b) => nearestOnSegment(m, a, b).d;
    const coverPhase = () => chosen.length < BRANCHING_LIMITS.links && planM2 / landscapeM2 < target && left.size;
    if (coverPhase() && !cleared) {
      cleared = true;
      for (const c of left) { const m = middle(c); let d = Infinity; for (const [i, p, q] of segments) { if (i === c.from || i === c.to) continue; const x = clearOf(m, p, q); if (x < d) d = x; } clearance.set(c, d); }
      for (const pick of chosen) for (const c of left) clearance.set(c, Math.min(clearance.get(c), clearOf(middle(c), pick.c.a, pick.c.point)));
    }
    while (coverPhase()) {
      let best = null;
      // BR2: fewest crossings first, among the links that would still add ground.
      for (const c of left) { const d = clearance.get(c); if (d <= linkWidthM) continue; const fewer = best ? c.cross.length - best.c.cross.length : -1; if (!best || fewer < 0 || (fewer === 0 && (d > best.d || (d === best.d && c.key < best.c.key)))) best = {c, d}; }
      // A link whose middle already lies inside a corridor adds nothing.
      if (!best || best.d <= linkWidthM) break;
      const {c} = best;
      left.delete(c);
      const [a, b] = shrink(c.a, c.point, Math.min(2, c.d / 4));
      for (const o of [...left]) { const [p, q] = shrink(o.a, o.point, Math.min(2, o.d / 4)); if (segmentsMeet(a, b, p, q)) left.delete(o); else clearance.set(o, Math.min(clearance.get(o), clearOf(middle(o), c.a, c.point))); }
      const closed = c.path.filter(i => bridge[i]);
      for (const i of closed) bridge[i] = false;
      take(c, {closed: closed.length, removedHa: 0, purpose: 'cover', joins: rootOf[c.from] !== rootOf[c.to]});
    }
    };
    grow();

    // ---- never above the band (LD5)
    const dropped = [];
    while (chosen.length && planM2 / landscapeM2 > high) {
      const last = chosen.pop();
      laid.pop();
      planM2 -= last.m2;
      dropped.push(last);
      for (const i of last.c.path) if (!chosen.some(p => p.c.path.includes(i))) bridge[i] = true;
    }
    const share4 = Math.round((planM2 / landscapeM2) * 1e4) / 1e4;
    const links = chosen.map((p, n) => featureOf(p.c, `${LINK_PREFIX}${n + 1}`));
    const linkLengthM = chosen.reduce((t, p) => t + p.c.d, 0);
    const after = {
      share: share4, planHa: Math.round(planM2 / 10) / 1e3, bridges: bridge.filter(Boolean).length,
      // The links are on loops, so a cut on one cuts nothing off: they add to the length a cut can fall on.
      exposureHa: Math.round((exposure() / (totalLengthM + linkLengthM)) * 10) / 10,
    };
    const reasons = [], warnings = [...base.warnings];
    // LD6
    if (after.share < target - 5e-5 && !dropped.length) {
      const why = !tips.length ? 'the backbone has no branch tip to link from'
        : !usable.length ? `no two branch tips lie between ${Math.round(minLinkM)} m and ${Math.round(maxLinkM)} m of each other with nothing between them`
        : `every usable link of ${Math.round(maxLinkM)} m or less from a branch tip is already in the design`;
      warnings.push(`The design reaches ${(after.share * 100).toFixed(1)}% of the landscape, short of the ${(target * 100).toFixed(0)}% asked for: ${why}. Longer links, wider corridors, or lines the backbone lacks (ridges, the streams of every order) would add more.`);
    }
    if (after.share < low) warnings.push(`At ${(after.share * 100).toFixed(1)}% the design is below the ${low * 100} to ${high * 100} percent the method aims for across a landscape.`);
    if (dropped.length) warnings.push(`${dropped.length} ${dropped.length === 1 ? 'link was' : 'links were'} left out to keep the landscape's share at or below ${high * 100}%.`);
    if (base.summary.outlets.length > 1) warnings.push(`The backbone drains to ${base.summary.outlets.length} separate outlets (streams that leave the landscape separately). Exposure is counted inside each one's network; a link that joins two of them is added only for cover.`);
    return {
      status: 'ok',
      engine: BRANCHING_VERSION,
      links,
      chosen: chosen.map((p, n) => ({id: `${LINK_PREFIX}${n + 1}`, from: rows[p.c.from].id, to: rows[p.c.to].id, purpose: p.purpose, joinsNetworks: !!p.joins, lands: p.c.tipToTip ? 'tip' : 'line', lengthM: Math.round(p.c.d), widthM: linkWidthM, bridgesClosed: p.closed, exposureRemovedHa: Math.round(p.removedHa * 10) / 10, ...(roads.size ? {crossings: p.c.cross} : {})})),
      before,
      after,
      // The lines that are still single points of failure, largest exposure first.
      stillBridges: rows.map((r, i) => ({id: r.id, i})).filter(r => bridge[r.i]).sort((a, b) => lengthM[b.i] * upstreamHa[b.i] - lengthM[a.i] * upstreamHa[a.i] || (a.id < b.id ? -1 : 1)).map(r => r.id),
      band: [low, high],
      target,
      counted: {tips: tips.length, candidates: usable.length, loopLinks: chosen.filter(p => p.purpose === 'loop').length, coverLinks: chosen.filter(p => p.purpose === 'cover').length, linkKm: Math.round(linkLengthM / 100) / 10},
      ...(roads.size ? {barriers: {given: roads.size, linksBlocked: blockedLinks, linksCrossing: chosen.filter(p => p.c.cross.length).length, crossings: chosen.reduce((t, p) => t + p.c.cross.length, 0)}} : {}),
      reasons,
      warnings,
      limitations: [
        'A link is a straight line on the map between two points of the backbone. The design reads no elevation, roads, open water or ownership between them: each link is a proposal for a person to walk and move to where the ground allows.',
        'Exposure counts corridor as length times width along the tree of the backbone, without removing overlaps, and treats a loop already drawn in the backbone as part of the tree. The landscape shares are exact.',
        'A line a link lands on between its ends is still counted as a single point of failure, so the design is never flattered.',
        'Structural connectivity only: nothing is claimed for species movement.',
      ],
      inputChecksum: canonicalHashSync({input: {...input, parcels: [], ...(barriers?.length ? {barriers} : {})}, options}),
    };
  } catch (e) {
    return fail(`The loop design could not be drawn: ${e.message}`);
  }
}
