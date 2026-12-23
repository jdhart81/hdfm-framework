// The landscape plan: the spine designed for a whole landscape first, and what each parcel's
// owner does to it second.
//
// Until now the engine answered questions about a spine someone had already drawn. This module
// starts from the other end. Given every mapped line of a landscape it drafts the ideal spine (a
// corridor on every line, as deriveSpine draws them), says what share of the landscape that is,
// and works out what the plan asks of each parcel. An owner's change is then a small thing with
// a visible cost: a branch switched off on one parcel removes the corridor on that parcel only,
// and everything that reached the spine through it is reported as cut off.
//
// Invariants (test/landscape.test.mjs):
//   LS1 The plan's corridors are deriveSpine's, one per line. This module draws no corridor.
//   LS2 Shares are landscape numbers: areas are measured inside `landscape`, and the plan's share
//       is the area of its corridors (overlaps counted once) over the landscape's area. The
//       20 to 30% band is reported against that, never against one parcel.
//   LS3 Branches form a tree per connected group of lines. A line runs from its first point
//       downstream to its last, as hydrography datasets draw them; the outlet is the
//       highest-order line whose last point meets no other line (or `options.outlet`). Which
//       line was taken as the outlet, and why, is reported.
//   LS4 A change names a parcel and a branch that crosses it (its corridor covers at least 1 m2
//       of the parcel; touching along a boundary is not crossing). Anything else is refused: an
//       owner changes only their own node.
//   LS5 A change removes the branch's corridor inside that parcel and nowhere else.
//   LS6 What a change cuts off is found by position, not by guess: a piece of a branch stays
//       joined if it holds the point where the branch meets the spine downstream; a branch
//       upstream stays joined if the point where it meets its parent lies on a joined piece.
//       Cut-off corridor stays in the plan and is counted separately.
//   LS7 joinedHa + cutOffHa + removedHa = planHa, each measured with overlaps counted once.
//   LS8 Parcels are context. Only a parcel's dfm_id and outline are read; nothing about an owner
//       is needed, read or returned.
//   LS9 Deterministic: the same input and options give the same result and checksum.
//   LS10 Speed changes no answer: a rectangular landscape is cut by walking rings, a shape wholly
//       inside it is not cut at all, the plan near a parcel is taken from a tile of the plan,
//       and a corridor's part of a parcel is given plainly only when no edge of one comes near
//       an edge of the other. Every other case goes to the general clipper, as before.
//   LS11 `options.areaOnly` names parcels for which only areas are wanted (public parcels by
//       the thousand). Their rows have the same areaHa, planHa, corridorHa and shares as a full
//       row; `branches` is null (not worked out), and no change may name them.
import * as turf from './turf.mjs';
import {canonicalHashSync} from './hash.mjs';
import {id, isLine, isPoly, union, intersect, difference, areaM2, parts, lineParts} from './geo.mjs';
import {near, insideBox} from './boxclip.mjs';
import {deriveSpine} from './spine.mjs';

export const LANDSCAPE_VERSION = 'dfm-landscape-0.1.0';
/** The share of a landscape the method aims to keep as connected old-growth corridor. */
export const LANDSCAPE_SHARE_BAND = Object.freeze([0.2, 0.3]);
/** Parcels and changes one call will take. */
export const LANDSCAPE_LIMITS = Object.freeze({parcels: 5000, changes: 2000});
/** An end within this distance of another line joins it there (meters). */
const TOUCH_M = 1;

const key = c => `${c[0].toFixed(6)},${c[1].toFixed(6)}`;
const ha = m2 => Math.round(m2 / 10) / 1000; // hectares to 3 places
const share = (a, b) => (b > 0 ? Math.round((a / b) * 1e4) / 1e4 : 0);
const boxesMeet = (A, B) => !(A[2] < B[0] || B[2] < A[0] || A[3] < B[1] || B[3] < A[1]);
const within = (f, landscape) => (f ? intersect(f, near(landscape, f) ?? null) : null);
// ---- a corridor's part of a parcel, without the general clipper when the answer is plain
// LS10: most questions of this kind have a plain answer: the two shapes are clear of each other,
// or the parcel lies wholly inside the corridor. Both can be told from the edges alone. Only
// when no edge of one comes near an edge of the other is the plain answer given; anything
// closer than CLEAR (in degrees squared of the cross products below) goes to the general
// clipper, so a touching or grazing case is never guessed (the same rule as BX3).
const ringsOf = f => (f.geometry.type === 'Polygon' ? f.geometry.coordinates : f.geometry.coordinates.flat());
const CLEAR = 1e-13;
/** 1 when segments ab and cd clearly cross, 0 when they are clearly apart, -1 when too close to say. */
function segmentsCross(a, b, c, d) {
  const o = (p, q, r) => (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
  const o1 = o(a, b, c), o2 = o(a, b, d), o3 = o(c, d, a), o4 = o(c, d, b);
  if (Math.abs(o1) < CLEAR || Math.abs(o2) < CLEAR || Math.abs(o3) < CLEAR || Math.abs(o4) < CLEAR) {
    // Near a line through the other segment: apart only if the boxes are clearly apart.
    const pad = 1e-7;
    if (Math.max(a[0], b[0]) < Math.min(c[0], d[0]) - pad || Math.max(c[0], d[0]) < Math.min(a[0], b[0]) - pad || Math.max(a[1], b[1]) < Math.min(c[1], d[1]) - pad || Math.max(c[1], d[1]) < Math.min(a[1], b[1]) - pad) return 0;
    return -1;
  }
  return (o1 > 0) !== (o2 > 0) && (o3 > 0) !== (o4 > 0) ? 1 : 0;
}
const pointIn = ([x, y], rings) => {
  let inside = false;
  for (const ring of rings) for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i], [xj, yj] = ring[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
};
/**
 * corridor ∩ parcel when it is plain: `null` (clear of each other), the parcel itself (wholly
 * inside the corridor), or `undefined` when the general clipper must answer.
 */
function plainPart(corridor, parcel) {
  if (parcel.geometry.type !== 'Polygon' || parcel.geometry.coordinates.length !== 1) return undefined;
  const A = ringsOf(corridor), ring = parcel.geometry.coordinates[0];
  for (const r of A) for (let i = 1; i < r.length; i++) for (let j = 1; j < ring.length; j++) if (segmentsCross(r[i - 1], r[i], ring[j - 1], ring[j]) !== 0) return undefined;
  // No edge meets an edge: one lies inside the other, or they are apart.
  if (pointIn(ring[0], A)) return parcel;
  for (const r of A) if (pointIn(r[0], [ring])) return undefined; // the corridor's piece, or a hole of it, lies inside the parcel
  return null;
}

/** The landscape's box when it is a rectangle with sides along the axes (the default one is), else null. */
function rectangleOf(landscape) {
  const g = landscape.geometry;
  if (g.type !== 'Polygon' || g.coordinates.length !== 1 || g.coordinates[0].length !== 5) return null;
  const box = turf.bbox(landscape), ring = g.coordinates[0];
  return ring.every(([x, y]) => (x === box[0] || x === box[2]) && (y === box[1] || y === box[3])) && areaM2(landscape) > 0 && new Set(ring.slice(0, 4).map(c => `${c[0]},${c[1]}`)).size === 4 ? box : null;
}
/** A branch crosses a parcel when its corridor covers at least this much of it (m2); touching along a boundary is not crossing. */
const CROSS_M2 = 1;
const crosses = (corridor, box, parcel, parcelBox) => boxesMeet(box, parcelBox) && areaM2(intersect(near(corridor, parcel, parcelBox) ?? null, parcel)) >= CROSS_M2;

/**
 * The ideal spine for a landscape, what it asks of each parcel, and what owners' changes cost.
 * @param {object} input - {streams, connectors?, params} as deriveSpine takes them, and
 *   landscape?: a Polygon or MultiPolygon feature areas are measured inside (default: the
 *   rectangle around the lines, with a warning), parcels?: polygon features with dfm_id.
 * @param {object} [options] - {changes?: [{parcel, branch}] (a branch switched off on a parcel;
 *   branch is the line's dfm_id), outlet?: a line's dfm_id, parcelIds?: report only these parcels,
 *   areaOnly?: parcel ids whose rows need areas only (LS11)}
 * @returns {object} {engine, inputChecksum, status, reasons, warnings, summary, branches,
 *   parcels, features, limitations}. summary: {landscapeHa, branches, planHa, planShare,
 *   joinedHa, joinedShare, cutOffHa, removedHa, band, inBand, outlets}. branches:
 *   [{id, corridor, order, widthM, parent, children, lengthM, state: 'joined'|'part'|'cut-off',
 *   changedOn: [parcel]}]. parcels: [{id, areaHa, planHa, corridorHa, shareOfParcel,
 *   shareOfPlan, branches: [id], changes: [id], cuts: {branches, ha}}]. features: corridor pieces
 *   with properties {dfm_id, source_id, state: 'joined'|'cut-off'}.
 */
export function landscapePlan(input, options = {}) {
  let base;
  try { base = {engine: LANDSCAPE_VERSION, inputChecksum: canonicalHashSync({input: input ?? null, options: options ?? null})}; }
  catch (e) { return {engine: LANDSCAPE_VERSION, inputChecksum: null, status: 'incomplete', reasons: [`Invalid input: ${e.message}`], warnings: []}; }
  const fail = (...reasons) => ({...base, status: 'incomplete', reasons, warnings: []});
  try {
    if (!input || typeof input !== 'object') return fail('input must be an object.');
    if (!options || typeof options !== 'object' || Array.isArray(options)) return fail('options must be an object.');
    const draft = deriveSpine({streams: input.streams, connectors: input.connectors, water: input.water, params: input.params});
    if (draft.status !== 'ok') return {...base, status: 'incomplete', reasons: draft.reasons, warnings: draft.warnings};
    const warnings = [...draft.warnings];
    const lines = [...(input.streams ?? []), ...(input.connectors ?? [])].filter(isLine).sort((a, b) => (id(a) < id(b) ? -1 : 1));
    const corridorOf = new Map(draft.features.map(f => [String(f.properties.source_id), f])); // LS1
    const ix = new Map(lines.map((f, i) => [id(f), i]));
    for (const f of lines) if (!corridorOf.has(id(f))) return fail(`No corridor was drafted for line "${id(f)}".`);

    // ---- parcels and changes (LS4, LS8)
    const parcels = (input.parcels ?? []).slice();
    if (!Array.isArray(input.parcels ?? [])) return fail('parcels must be a list of polygon features.');
    if (parcels.length > LANDSCAPE_LIMITS.parcels) return fail(`At most ${LANDSCAPE_LIMITS.parcels} parcels in one call.`);
    const parcelIx = new Map();
    for (const p of parcels) {
      if (!isPoly(p) || !id(p)) return fail('Every parcel must be a polygon with a dfm_id.');
      if (parcelIx.has(id(p))) return fail(`Parcel "${id(p)}" is listed twice.`);
      parcelIx.set(id(p), p);
    }
    const changes = options.changes ?? [];
    if (!Array.isArray(changes) || changes.length > LANDSCAPE_LIMITS.changes) return fail(`changes must be a list of at most ${LANDSCAPE_LIMITS.changes}.`);
    const seen = new Set();
    for (const c of changes) {
      if (!c || typeof c.parcel !== 'string' || typeof c.branch !== 'string') return fail('Each change names a parcel and a branch.');
      if (!parcelIx.has(c.parcel)) return fail(`Change names parcel "${c.parcel}", which is not among the parcels.`);
      if (!ix.has(c.branch)) return fail(`Change names branch "${c.branch}", which is not a line of this landscape.`);
      if (seen.has(`${c.parcel}\u0000${c.branch}`)) return fail(`The change to branch "${c.branch}" on parcel "${c.parcel}" is listed twice.`);
      seen.add(`${c.parcel}\u0000${c.branch}`);
    }
    if (options.areaOnly != null && (!Array.isArray(options.areaOnly) || options.areaOnly.some(p => !parcelIx.has(p)))) return fail('areaOnly must name parcels of this input.');
    const areaOnly = new Set(options.areaOnly ?? []);
    for (const c of changes) if (areaOnly.has(c.parcel)) return fail(`Parcel "${c.parcel}" is asked for areas only, so no change may name it.`);
    if (options.parcelIds != null && (!Array.isArray(options.parcelIds) || options.parcelIds.some(p => !parcelIx.has(p)))) return fail('parcelIds must name parcels of this input.');

    // ---- the landscape (LS2)
    let landscape = input.landscape ?? null;
    const corridors = lines.map(f => corridorOf.get(id(f)));
    const boxes = corridors.map(f => turf.bbox(f));
    if (landscape != null && !isPoly(landscape)) return fail('landscape must be a polygon feature.');
    if (!landscape) {
      let w = Infinity, s = Infinity, e = -Infinity, n = -Infinity;
      for (const f of lines) for (const part of lineParts(f)) for (const c of part) { w = Math.min(w, c[0]); e = Math.max(e, c[0]); s = Math.min(s, c[1]); n = Math.max(n, c[1]); }
      if (!(e > w && n > s)) return fail('The lines cover no area: give a landscape polygon.');
      landscape = turf.polygon([[[w, s], [e, s], [e, n], [w, n], [w, s]]]);
      warnings.push('No landscape outline was given, so areas are measured inside the rectangle around the lines. Give the landscape (a watershed, a town, a co-op\'s area) for a share that means something on the ground.');
    }
    const landscapeM2 = areaM2(landscape);
    // LS10 (speed, same answers): a rectangular landscape is cut by walking rings (boxclip),
    // and a shape wholly inside it needs no cutting at all. Anything boxclip will not answer
    // (BX3) goes to the general clipper as before.
    const rectangle = rectangleOf(landscape);
    const insideRectangle = b => rectangle && b[0] > rectangle[0] && b[1] > rectangle[1] && b[2] < rectangle[2] && b[3] < rectangle[3];
    // Nothing in, nothing out: a change that cuts nothing off has no cut-off shape to measure.
    const inLandscapeOf = (f, box) => {
      if (!f) return null;
      const b = box ?? turf.bbox(f);
      if (insideRectangle(b)) return f;
      if (rectangle) { const cut = insideBox(f, rectangle); if (cut !== undefined) return cut; }
      return within(f, landscape);
    };
    if (!(landscapeM2 > 0)) return fail('The landscape has no area.');

    // ---- the tree (LS3)
    const ends = lines.map(f => { const ps = lineParts(f); return [ps[0][0], ps.at(-1).at(-1)]; });
    const at = new Map(); // vertex -> lines through it
    lines.forEach((f, i) => { for (const part of lineParts(f)) for (const c of part) { const k = key(c); if (!at.has(k)) at.set(k, new Set()); at.get(k).add(i); } });
    const neighbours = lines.map(() => new Map()), touching = new Set(); // line -> (other line -> the point they meet at)
    lines.forEach((f, i) => { for (const c of ends[i]) for (const j of at.get(key(c))) if (j !== i) { if (!neighbours[i].has(j)) neighbours[i].set(j, c); if (!neighbours[j].has(i)) neighbours[j].set(i, c); } });
    // An end that lands on another line between its vertices (a link drawn to a stream, a
    // tributary snapped to a bank line) joins it there too, within TOUCH_M.
    const lineBoxes = lines.map(f => turf.bbox(f)), pad = 1e-4;
    lines.forEach((f, i) => {
      for (const c of ends[i]) {
        if (at.get(key(c)).size > 1) continue;
        for (let j = 0; j < lines.length; j++) {
          if (j === i || neighbours[i].has(j)) continue;
          const b = lineBoxes[j];
          if (c[0] < b[0] - pad || c[0] > b[2] + pad || c[1] < b[1] - pad || c[1] > b[3] + pad) continue;
          if (lineParts(lines[j]).some(part => turf.nearestPointOnLine(turf.lineString(part), c, {units: 'meters'}).properties.dist <= TOUCH_M)) { neighbours[i].set(j, c); neighbours[j].set(i, c); touching.add(key(c)); }
        }
      }
    });
    const order = i => Number(lines[i].properties?.stream_order ?? 0);
    const dangling = (i, c) => at.get(key(c)).size === 1 && !touching.has(key(c));
    const parent = lines.map(() => -2), meet = lines.map(() => null), outlets = [];
    const walk = (root, point, why) => {
      parent[root] = -1; meet[root] = point; outlets.push({line: id(lines[root]), why});
      const queue = [root];
      while (queue.length) {
        const i = queue.shift();
        for (const j of [...neighbours[i].keys()].sort((a, b) => order(b) - order(a) || (id(lines[a]) < id(lines[b]) ? -1 : 1)))
          if (parent[j] === -2) { parent[j] = i; meet[j] = neighbours[i].get(j); queue.push(j); }
      }
    };
    if (options.outlet != null) {
      if (!ix.has(options.outlet)) return fail(`outlet names "${options.outlet}", which is not a line of this landscape.`);
      const r = ix.get(options.outlet);
      walk(r, ends[r][1], 'named as the outlet');
    }
    for (;;) {
      const left = lines.map((f, i) => i).filter(i => parent[i] === -2);
      if (!left.length) break;
      // Of the lines not yet placed, those in one connected group around the highest-order line.
      const top = Math.max(...left.map(order));
      const best = left.filter(i => order(i) === top);
      const lastFree = best.filter(i => dangling(i, ends[i][1])), anyFree = best.filter(i => dangling(i, ends[i][0]));
      const r = (lastFree[0] ?? anyFree[0] ?? best[0]);
      const point = lastFree.length ? ends[r][1] : anyFree.length ? ends[r][0] : ends[r][1];
      walk(r, point, !top ? 'a line with no stream order that joins no line already placed' : lastFree.length ? 'highest stream order, and its last point meets no other line' : anyFree.length ? 'highest stream order; only its first point meets no other line, so it was read as drawn upstream' : 'highest stream order; neither end is free, so its last point was taken');
    }
    if (outlets.length > 1) warnings.push(`The lines form ${outlets.length} separate groups, each with its own outlet (${outlets.map(o => o.line).slice(0, 6).join(', ')}${outlets.length > 6 ? ', ...' : ''}). A group that should join another is missing a line between them, or drains out of the area mapped.`);
    const children = lines.map(() => []);
    parent.forEach((p, i) => { if (p >= 0) children[p].push(i); });

    // ---- changes applied (LS5, LS6)
    const changedOn = lines.map(() => []);
    for (const c of changes) {
      const b = ix.get(c.branch), p = parcelIx.get(c.parcel);
      if (!crosses(corridors[b], boxes[b], p, turf.bbox(p))) return {...base, status: 'incomplete', reasons: [`Branch "${c.branch}" does not cross parcel "${c.parcel}": an owner can change only what is on their own land.`], warnings};
      changedOn[b].push(c.parcel);
    }
    for (const list of changedOn) list.sort();
    const joined = lines.map(() => []), cut = lines.map(() => []), state = lines.map(() => 'joined');
    const holds = (pieces, point) => pieces.some(piece => turf.booleanIntersects(piece, turf.point(point)));
    const queue = parent.map((p, i) => (p === -1 ? i : -1)).filter(i => i >= 0);
    while (queue.length) {
      const i = queue.shift(), p = parent[i];
      const reaches = p === -1 ? true : holds(joined[p], meet[i]);
      if (!changedOn[i].length) { (reaches ? joined : cut)[i].push(corridors[i]); state[i] = reaches ? 'joined' : 'cut-off'; }
      else {
        let rest = corridors[i];
        for (const pid of changedOn[i]) rest = rest ? difference(rest, parcelIx.get(pid)) : null;
        for (const piece of parts(rest)) (reaches && turf.booleanIntersects(piece, turf.point(meet[i])) ? joined : cut)[i].push(piece);
        state[i] = joined[i].length ? 'part' : 'cut-off';
      }
      queue.push(...children[i]);
    }

    // ---- areas (LS2, LS7)
    const planAll = inLandscapeOf(union(corridors));
    const planM2 = areaM2(planAll);
    // LS10: a change takes corridor out of the plan only on its parcel, and cuts off only what
    // hangs upstream of it. Both are small shapes beside the whole plan, so they are worked out
    // where they are and subtracted, in place of joining every corridor together again twice.
    //   removed = on each changed parcel, the switched-off branches' corridor there, less what
    //             the other lines still keep there;
    //   cut off = the cut-off pieces, less what joined corridor covers.
    // LS7 holds by construction: joined = plan - removed - cut off.
    const notCovered = (shape, pieces) => {
      if (!shape) return null;
      const b = turf.bbox(shape);
      const cover = union(pieces.filter(piece => boxesMeet(turf.bbox(piece), b)));
      return cover ? difference(shape, cover) : shape;
    };
    let removedRegion = null, keptM2 = planM2, joinedM2 = planM2;
    if (changes.length) {
      const offOn = new Map();
      changedOn.forEach((list, b) => { for (const pid of list) { if (!offOn.has(pid)) offOn.set(pid, []); offOn.get(pid).push(b); } });
      const regions = [];
      for (const [pid, off] of offOn) {
        const p = parcelIx.get(pid), box = turf.bbox(p);
        const taken = union(off.map(b => intersect(near(corridors[b], p, box) ?? null, p)).filter(Boolean));
        const kept = lines.flatMap((f, i) => (off.includes(i) || !boxesMeet(boxes[i], box) ? [] : [...joined[i], ...cut[i]])).map(piece => near(piece, p, box)).filter(Boolean);
        const region = notCovered(taken, kept);
        if (region) regions.push(region);
      }
      removedRegion = inLandscapeOf(union(regions));
      keptM2 = planM2 - areaM2(removedRegion);
      joinedM2 = keptM2 - areaM2(inLandscapeOf(notCovered(union(cut.flat()), joined.flat())));
    }
    const removedBox = removedRegion ? turf.bbox(removedRegion) : null;
    /** What is kept of `planP` (the plan's area on a shape), once what was removed there is taken off. */
    const keptOn = (shape, box, planP) => (removedBox && shape && boxesMeet(removedBox, box) ? Math.max(0, planP - areaM2(intersect(near(removedRegion, shape, box) ?? null, shape))) : planP);
    const [low, high] = LANDSCAPE_SHARE_BAND;
    const joinedShare = share(joinedM2, landscapeM2);

    // ---- what the plan asks of each parcel
    const report = (options.parcelIds ?? [...parcelIx.keys()]).slice().sort();
    // Which change, if any, each cut-off branch hangs on: the nearest one downstream.
    const blamed = lines.map(() => null);
    const order2 = []; for (const r of parent.map((p, i) => (p === -1 ? i : -1)).filter(i => i >= 0)) { const q = [r]; while (q.length) { const i = q.shift(); order2.push(i); q.push(...children[i]); } }
    for (const i of order2) blamed[i] = changedOn[i].length ? changedOn[i] : parent[i] >= 0 && state[i] === 'cut-off' ? blamed[parent[i]] : null;
    // LS10: the plan near a parcel, from a tile of the plan when the parcel's box lies in one.
    const GRID = 8, TILE_PAD = 1e-5;
    let tiles = null;
    const tileIndex = whole => {
      const b = turf.bbox(whole), w = (b[2] - b[0]) / GRID, h = (b[3] - b[1]) / GRID;
      return {b, w, h, pieces: new Map()};
    };
    const nearPlan = (small, box) => {
      if (!planAll) return null;
      tiles ??= tileIndex(planAll);
      const {b, w, h, pieces} = tiles;
      if (!(w > 0 && h > 0)) return near(planAll, small, box);
      const cx = Math.floor((box[0] - b[0]) / w), cy = Math.floor((box[1] - b[1]) / h);
      const x0 = b[0] + cx * w, y0 = b[1] + cy * h;
      if (cx < 0 || cy < 0 || cx >= GRID || cy >= GRID || !(box[0] > x0 && box[1] > y0 && box[2] < x0 + w && box[3] < y0 + h)) return near(planAll, small, box);
      const k = cx * GRID + cy;
      if (!pieces.has(k)) pieces.set(k, insideBox(planAll, [x0 - TILE_PAD, y0 - TILE_PAD, x0 + w + TILE_PAD, y0 + h + TILE_PAD]));
      const tile = pieces.get(k);
      return tile === undefined ? near(planAll, small, box) : tile === null ? null : near(tile, small, box);
    };
    const partOf = (local, p) => { if (!local) return null; const plain = plainPart(local, p); return plain === undefined ? intersect(local, p) : plain; };
    const parcelRows = report.map(pid => {
      const p = parcelIx.get(pid), box = turf.bbox(p);
      const inLandscape = inLandscapeOf(p, box), areaP = areaM2(inLandscape);
      if (areaOnly.has(pid)) {
        // LS11: one question of the plan, none of each branch.
        const planP = inLandscape ? areaM2(partOf(nearPlan(inLandscape, inLandscape === p ? box : turf.bbox(inLandscape)), inLandscape)) : 0;
        const asked = planP >= CROSS_M2 ? planP : 0;
        const keptP = !asked ? 0 : keptOn(inLandscape, inLandscape === p ? box : turf.bbox(inLandscape), asked);
        return {id: pid, areaHa: ha(areaP), planHa: ha(asked), corridorHa: ha(keptP), shareOfParcel: share(keptP, areaP), shareOfPlan: share(asked, planM2), branches: null, changes: [], cuts: {branches: 0, ha: 0}};
      }
      // Each corridor's part of this parcel is worked out once, for the crossing test, and kept.
      const crossing = [], pieces = [];
      lines.forEach((f, i) => {
        if (!boxesMeet(boxes[i], box)) return;
        const piece = partOf(near(corridors[i], p, box) ?? null, p), m2 = areaM2(piece);
        if (m2 > 0) pieces.push(piece);
        if (m2 >= CROSS_M2) crossing.push(i);
      });
      const on = whole => (whole && inLandscape ? areaM2(intersect((whole === planAll ? nearPlan(inLandscape, turf.bbox(inLandscape)) : near(whole, inLandscape)) ?? null, inLandscape)) : 0);
      // The plan on a parcel wholly inside the landscape is the union of those parts: the whole
      // plan need not be searched for it. A parcel the landscape's edge cuts goes the long way.
      const planP = !crossing.length ? 0 : inLandscape === p ? areaM2(union(pieces)) : on(planAll);
      const keptP = !crossing.length ? 0 : keptOn(inLandscape, inLandscape === p ? box : turf.bbox(inLandscape), planP);
      const mine = crossing.filter(i => changedOn[i].includes(pid));
      const hung = lines.map((f, i) => i).filter(i => blamed[i]?.includes(pid) && cut[i].length);
      return {
        id: pid,
        areaHa: ha(areaP),
        planHa: ha(planP),
        corridorHa: ha(keptP),
        shareOfParcel: share(keptP, areaP),
        shareOfPlan: share(planP, planM2),
        branches: crossing.map(i => id(lines[i])),
        changes: mine.map(i => id(lines[i])),
        // Counted as the landscape counts it: corridor that is no longer joined once these are added.
        cuts: {branches: hung.length, ha: hung.length ? ha(areaM2(inLandscapeOf(notCovered(union(hung.flatMap(i => cut[i])), joined.flat())))) : 0},
      };
    });

    const features = [];
    lines.forEach((f, i) => {
      const c = corridors[i];
      const out = (pieces, s) => pieces.forEach((piece, k) => features.push({type: 'Feature', properties: {...c.properties, dfm_id: pieces.length > 1 || changedOn[i].length ? `${c.properties.dfm_id}-${s}-${k + 1}` : c.properties.dfm_id, state: s}, geometry: piece.geometry}));
      out(joined[i], 'joined'); out(cut[i], 'cut-off');
    });
    return {
      ...base,
      status: 'ok',
      reasons: [],
      warnings,
      summary: {
        landscapeHa: ha(landscapeM2),
        branches: lines.length,
        planHa: ha(planM2),
        planShare: share(planM2, landscapeM2),
        joinedHa: ha(joinedM2),
        joinedShare,
        cutOffHa: ha(keptM2 - joinedM2),
        removedHa: ha(planM2 - keptM2),
        band: [low, high],
        inBand: joinedShare < low ? 'below' : joinedShare > high ? 'above' : 'inside',
        outlets,
      },
      branches: lines.map((f, i) => ({
        id: id(f),
        corridor: corridors[i].properties.dfm_id,
        order: lines[i].properties?.stream_order ?? null,
        widthM: corridors[i].properties.width_m,
        parent: parent[i] >= 0 ? id(lines[parent[i]]) : null,
        children: children[i].map(j => id(lines[j])).sort(),
        lengthM: Math.round(turf.length(f, {units: 'meters'})),
        state: state[i],
        changedOn: changedOn[i],
      })),
      parcels: parcelRows,
      features,
      limitations: [
        'The plan is a corridor on every line given, at the widths given. It is the most this set of lines can carry, not a finding that all of it is needed: cores, stand age and what is actually wooded are not read here.',
        'Lines alone may not reach the 20 to 30% the method aims for. Ridge lines, links over saddles between valleys and wider corridors are how a plan gets the rest; add them as lines and connectors.',
        'A share is of the landscape given. One parcel may carry far more than the landscape\'s share and another none; that is reported per parcel and is not a target for any one owner.',
        'Which way a line drains is read from how it was drawn (first point upstream, last point downstream). A dataset drawn the other way needs `outlet` named.',
        'Cut off means no longer joined to the outlet through corridor; it says nothing about whether animals or seed still cross the gap.',
        'Parcel outlines are context. An outline from a public parcel map is approximate until its owner confirms it.',
      ],
    };
  } catch (e) {
    return {...base, status: 'incomplete', reasons: [`The landscape plan could not be worked out: ${e.message}`], warnings: []};
  }
}
