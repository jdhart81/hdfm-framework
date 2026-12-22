// The tie-in: when someone keeps a patch of ground off the backbone, how it joins the network.
//
// A landscape plan is a backbone of stream corridors. Land kept anywhere else is a node: it is
// worth having, and it is worth more joined. nodeTieIn takes the backbone and the nodes and
// proposes, for every node, the link that ties it back in, and where one exists a second way
// out in another direction so the node does not hang on a single link.
//
// Invariants:
//   NT1 The backbone is the one landscapePlan reads from the same input (its lines, widths and tree).
//   NT2 A node is a polygon with an id. A node the backbone already reaches needs no tie and is
//       `joined`: a line of the backbone runs through it, or passes within half that line's
//       corridor width of its outline.
//   NT3 Every other node gets a tie: the shortest straight line from its outline to a line of the
//       backbone, or to the outline of a node already tied when that is nearer (a stepping
//       stone). Nodes are tied nearest first, so the answer does not depend on the order given.
//       A node that touches one already tied (less than 1 m apart) adjoins it and needs no link.
//       A node farther than options.maxLinkM from everything tied is `out of reach`, with the
//       distance, and nothing is proposed for it.
//   NT4 A tied node gets a second way where one exists: the shortest link from its outline to a
//       different line or tied node that leaves in a direction at least 60 degrees from its tie,
//       is no longer than maxLinkM, and crosses no line of the backbone and no link already
//       proposed. When the tie and the second way land on two lines of one stream network, the
//       lines between them gain a second way round; they are counted in `bridgesClosed`, the
//       two lines landed on excluded so the count is never flattered.
//   NT5 Every link is a connector feature with its own width and where the width comes from, to
//       be reviewed like any connector. The share of the landscape with the links is the one
//       landscapePlan gives for them.
//   NT6 Nothing here is a route on the ground: a link is a straight map line. The aim is that
//       species and forest genetics can move; what is measured is whether ground is joined.
//   NT7 Deterministic: the same input and options give the same result and checksum.

import * as turf from './turf.mjs';
import {id, lineParts, areaM2} from './geo.mjs';
import {canonicalHashSync} from './hash.mjs';
import {landscapePlan} from './landscape.mjs';
import {projector, nearestOnSegment, segmentsMeet, dist} from './branching.mjs';
import {barrierIndex, barrierProblem} from './barriers.mjs';

export const TIEIN_VERSION = 'dfm-tiein-0.1.0';
export const TIEIN_LIMITS = Object.freeze({nodes: 500, secondWayDegrees: 60});
const LINK_PREFIX = 'node-tie-';

const fail = (reasons, warnings = []) => ({status: 'incomplete', engine: TIEIN_VERSION, reasons: [].concat(reasons), warnings});
const round = (x, p = 0) => Math.round(x * 10 ** p) / 10 ** p;

/** The closest pair of points between segments ab and cd: {d, p (on ab), q (on cd)}. */
export function segmentPair(a, b, c, d) {
  if (segmentsMeet(a, b, c, d)) {
    // They cross or touch: the meeting point.
    const r = [b[0] - a[0], b[1] - a[1]], s = [d[0] - c[0], d[1] - c[1]], den = r[0] * s[1] - r[1] * s[0];
    if (den !== 0) { const t = ((c[0] - a[0]) * s[1] - (c[1] - a[1]) * s[0]) / den; const m = [a[0] + t * r[0], a[1] + t * r[1]]; return {d: 0, p: m, q: m}; }
  }
  let best = null;
  const take = (p, q) => { const x = dist(p, q); if (!best || x < best.d) best = {d: x, p, q}; };
  take(a, nearestOnSegment(a, c, d).point); take(b, nearestOnSegment(b, c, d).point);
  take(nearestOnSegment(c, a, b).point, c); take(nearestOnSegment(d, a, b).point, d);
  return best;
}
const inRing = (p, ring) => {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i], [xj, yj] = ring[j];
    if ((yi > p[1]) !== (yj > p[1]) && p[0] < ((xj - xi) * (p[1] - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
};

/**
 * Tie nodes of kept ground back into the backbone.
 * @param {object} input - as landscapePlan takes it, plus `nodes`: polygon features with ids
 * @param {object} [options] - {maxLinkM?: longest link (default 1500), linkWidthM?, linkWidthSource?
 *   (default params.connectorWidthM, else the narrowest corridor of the backbone), secondWay?: false to leave second ways out}
 * @returns {object} {status, engine, links, nodes: [{id, areaHa, state, nearestM, tie, secondWay}], summary, reasons, warnings, limitations, inputChecksum}
 */
export function nodeTieIn(input, options = {}) {
  try {
    const maxLinkM = options.maxLinkM ?? 1500;
    if (!Number.isFinite(maxLinkM) || maxLinkM < 50 || maxLinkM > 10000) return fail('maxLinkM must be a length from 50 to 10,000 m.');
    const nodesIn = input?.nodes;
    if (!Array.isArray(nodesIn) || !nodesIn.length) return fail('Give at least one node: a polygon of ground that is kept.');
    if (nodesIn.length > TIEIN_LIMITS.nodes) return fail(`At most ${TIEIN_LIMITS.nodes} nodes in one run.`);
    const seen = new Set();
    for (const f of nodesIn) {
      const name = f && id(f);
      if (name == null || name === '') return fail('Every node needs an id.');
      if (f.geometry?.type !== 'Polygon') return fail(`Node ${name} must be a single polygon.`);
      if (seen.has(String(name))) return fail(`Two nodes share the id ${name}.`);
      seen.add(String(name));
    }
    const {nodes: _n, barriers, ...plain} = input;
    const barrierTrouble = barrierProblem(barriers);
    if (barrierTrouble) return fail(barrierTrouble);
    // NT1
    const base = landscapePlan({...plain, parcels: []});
    if (base.status !== 'ok') return {...fail(base.reasons, base.warnings), engine: TIEIN_VERSION};
    const lineFeatures = new Map([...(input.streams ?? []), ...(input.connectors ?? [])].map(f => [id(f), f]));
    const rows = base.branches, ix = new Map(rows.map((b, i) => [b.id, i]));
    for (const name of seen) if (ix.has(name) || lineFeatures.has(name)) return fail(`A node and a line share the id ${name}.`);
    const parent = rows.map(b => (b.parent == null ? -1 : ix.get(b.parent)));
    let linkWidthM = options.linkWidthM, linkWidthSource = options.linkWidthSource;
    if (linkWidthM != null) {
      if (!Number.isFinite(linkWidthM) || linkWidthM < 10 || linkWidthM > 2000) return fail('linkWidthM must be a width from 10 to 2,000 m.');
      if (typeof linkWidthSource !== 'string' || !linkWidthSource.trim()) return fail('linkWidthSource must record where the link width comes from.');
    } else if (input.params?.connectorWidthM != null) { linkWidthM = input.params.connectorWidthM; linkWidthSource = input.params.connectorWidthSource; }
    else { linkWidthM = Math.min(...rows.map(b => b.widthM)); linkWidthSource = `The narrowest corridor of the backbone (${linkWidthM} m)`; }

    // ---- everything on one flat map
    const all = turf.bbox(turf.featureCollection([...lineFeatures.values(), ...nodesIn]));
    const map = projector((all[0] + all[2]) / 2, (all[1] + all[3]) / 2);
    const parts = rows.map(b => lineParts(lineFeatures.get(b.id)).map(part => part.map(map.to)));
    const segments = []; // [line, a, b]
    parts.forEach((ps, i) => { for (const part of ps) for (let k = 1; k < part.length; k++) segments.push([i, part[k - 1], part[k]]); });
    const nodes = nodesIn.map(f => ({id: String(id(f)), ring: f.geometry.coordinates[0].map(map.to), areaHa: round(areaM2(f) / 1e4, 3)}))
      .sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
    const edges = n => n.ring.slice(1).map((c, k) => [n.ring[k], c]);
    /** The shortest link from a node's outline to a line: {d, p (on the node), q (on the line)}. */
    const toLine = (n, i) => { let best = null; for (const [a, b] of edges(n)) for (const part of parts[i]) for (let k = 1; k < part.length; k++) { const x = segmentPair(a, b, part[k - 1], part[k]); if (!best || x.d < best.d) best = x; } return best; };
    const toNode = (n, m) => { let best = null; for (const [a, b] of edges(n)) for (const [c, d] of edges(m)) { const x = segmentPair(a, b, c, d); if (!best || x.d < best.d) best = x; } return best; };
    const lineLinks = nodes.map(n => rows.map((b, i) => toLine(n, i)));
    // Barriers (BR1 to BR3 in barriers.mjs): a link within reach knows what it crosses.
    const roads = barrierIndex(barriers, map);
    const NONE = {ids: [], blocked: false};
    const crossing = x => { if (!x.cross) x.cross = roads.size && x.d <= maxLinkM && x.d >= 1 ? roads.crossed(x.p ?? x.a, x.q ?? x.b) : NONE; return x.cross; };
    /** Fewest barriers crossed first, then shortest. A link across a barrier that blocks is no link. */
    const better = (x, y) => { const cx = crossing(x), cy = crossing(y); return cx.ids.length - cy.ids.length || x.d - y.d; };
    const nodeLinks = new Map(); // "k>m" -> the shortest link between two nodes
    const linkToNode = (k, m) => { const g = `${k}>${m}`; if (!nodeLinks.has(g)) nodeLinks.set(g, toNode(nodes[k], nodes[m])); return nodeLinks.get(g); };

    // NT2
    const state = nodes.map((n, k) => (rows.some((b, i) => lineLinks[k][i].d <= b.widthM / 2 || parts[i].some(part => part.some(c => inRing(c, n.ring)))) ? 'joined' : 'apart'));
    const nearestLine = nodes.map((n, k) => { let best = 0; rows.forEach((b, i) => { if (lineLinks[k][i].d < lineLinks[k][best].d) best = i; }); return best; });

    // NT3: nearest first, to the backbone or to a node already tied or joined.
    const proposed = []; // {node, purpose, kind, to, a, b, d}
    const anchored = new Set(nodes.map((n, k) => k).filter(k => state[k] === 'joined'));
    const tieOf = new Map();
    for (;;) {
      let best = null;
      nodes.forEach((n, k) => {
        if (state[k] !== 'apart') return;
        let mine = null;
        const offer = (x, kind, to) => { if (x.d > maxLinkM || crossing(x).blocked) return; if (!mine || better(x, mine.x) < 0) mine = {node: k, kind, to, a: x.p, b: x.q, d: x.d, x}; };
        rows.forEach((b, i) => offer(lineLinks[k][i], 'line', i));
        for (const m of anchored) offer(linkToNode(k, m), 'node', m);
        if (mine && (!best || better(mine.x, best.x) < 0)) best = mine;
      });
      if (!best) break;
      state[best.node] = 'tied'; anchored.add(best.node); tieOf.set(best.node, best);
      // A node that touches one already tied adjoins it: joined through it, with no link to draw.
      if (best.d >= 1) proposed.push({...best, purpose: 'tie'});
    }
    nodes.forEach((n, k) => { if (state[k] === 'apart') state[k] = 'out of reach'; });

    // NT4: a second way out, in another direction.
    const depth = rows.map(() => 0), rootOf = rows.map(() => -1);
    { const kids = rows.map(() => []); parent.forEach((p, i) => { if (p >= 0) kids[p].push(i); }); const queue = parent.map((p, i) => (p < 0 ? i : -1)).filter(i => i >= 0); while (queue.length) { const i = queue.shift(); rootOf[i] = parent[i] < 0 ? i : rootOf[parent[i]]; depth[i] = parent[i] < 0 ? 0 : depth[parent[i]] + 1; queue.push(...kids[i]); } }
    const betweenLines = (a, b) => {
      if (a === b || rootOf[a] !== rootOf[b]) return [];
      const way = []; let x = a, y = b;
      while (x !== y) { if (depth[x] >= depth[y]) { way.push(x); x = parent[x]; } else { way.push(y); y = parent[y]; } }
      // The line where the two ways meet is downstream of the loop, not on it.
      return way.filter(i => i !== a && i !== b);
    };
    const shrink = (a, b) => { const d = dist(a, b), t = Math.min(1, d / 4) / (d || 1); return [[a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t], [b[0] + (a[0] - b[0]) * t, b[1] + (a[1] - b[1]) * t]]; };
    const turn = (u, v) => { const c = (u[0] * v[0] + u[1] * v[1]) / ((Math.hypot(...u) || 1) * (Math.hypot(...v) || 1)); return (Math.acos(Math.max(-1, Math.min(1, c))) * 180) / Math.PI; };
    if (options.secondWay !== false) {
      for (const first of [...tieOf.values()]) {
        const k = first.node, n = nodes[k], heading = [first.b[0] - first.a[0], first.b[1] - first.a[1]];
        const options2 = [];
        rows.forEach((b, i) => { if (first.kind === 'line' && first.to === i) return; const x = lineLinks[k][i]; if (x.d <= maxLinkM) options2.push({kind: 'line', to: i, a: x.p, b: x.q, d: x.d, x}); });
        for (const m of anchored) { if (m === k || (first.kind === 'node' && first.to === m)) continue; const x = linkToNode(k, m); if (x.d <= maxLinkM) options2.push({kind: 'node', to: m, a: x.p, b: x.q, d: x.d, x}); }
        options2.sort((x, y) => better(x.x, y.x) || (x.kind < y.kind ? -1 : x.kind > y.kind ? 1 : x.to - y.to));
        for (const o of options2) {
          if (crossing(o.x).blocked) continue;
          if (o.d < 1 || turn(heading, [o.b[0] - o.a[0], o.b[1] - o.a[1]]) < TIEIN_LIMITS.secondWayDegrees) continue;
          const [p, q] = shrink(o.a, o.b);
          if (segments.some(([, c, d]) => segmentsMeet(p, q, c, d))) continue;
          if (proposed.some(l => { const [c, d] = shrink(l.a, l.b); return segmentsMeet(p, q, c, d); })) continue;
          const closed = first.kind === 'line' && o.kind === 'line' ? betweenLines(first.to, o.to) : [];
          proposed.push({...o, node: k, purpose: 'second way', closed});
          break;
        }
      }
    }

    // NT5
    const point = c => map.from(c).map(v => Math.round(v * 1e6) / 1e6);
    const named = proposed.map(({x, ...l}) => ({...l, cross: x ? crossing(x).ids : []})).map((l, n) => ({...l, id: `${LINK_PREFIX}${n + 1}`, toId: l.kind === 'line' ? rows[l.to].id : nodes[l.to].id}));
    const links = named.map(l => ({
      type: 'Feature',
      properties: {dfm_id: l.id, kind: 'ridge', width_m: linkWidthM, width_source: linkWidthSource, proposed_by: TIEIN_VERSION, node: nodes[l.node].id, to: l.toId, purpose: l.purpose},
      geometry: {type: 'LineString', coordinates: [point(l.a), point(l.b)]},
    }));
    const row = l => (l ? {id: l.id, to: l.toId, toKind: l.kind, lengthM: Math.round(l.d), widthM: linkWidthM, ...(l.purpose === 'second way' ? {bridgesClosed: l.closed.length} : {}), ...(roads.size ? {crossings: l.cross} : {})} : null);
    const nodeRows = nodes.map((n, k) => ({
      id: n.id, areaHa: n.areaHa, state: state[k],
      nearestM: Math.round(Math.min(lineLinks[k][nearestLine[k]].d, ...[...anchored].filter(m => m !== k).map(m => linkToNode(k, m).d))),
      tie: row(named.find(l => l.node === k && l.purpose === 'tie')) ?? (tieOf.has(k) ? {id: null, to: nodes[tieOf.get(k).to].id, toKind: 'node', lengthM: 0, adjoins: true} : null),
      secondWay: row(named.find(l => l.node === k && l.purpose === 'second way')),
    }));
    const warnings = [...base.warnings];
    const reasons = [];
    let withLinks = null;
    if (links.length) {
      const planned = landscapePlan({...plain, parcels: [], connectors: [...(input.connectors ?? []), ...links]});
      if (planned.status === 'ok') withLinks = planned.summary;
      else warnings.push(`The share with the links could not be measured: ${planned.reasons.join(' ')}`);
    }
    const sum = which => round(nodeRows.filter(r => which.includes(r.state)).reduce((t, r) => t + r.areaHa, 0), 3);
    const out = nodeRows.filter(r => r.state === 'out of reach');
    if (out.length) warnings.push(`${out.length} ${out.length === 1 ? 'node is' : 'nodes are'} ${roads.size ? 'cut off by a barrier that blocks, or ' : ''}farther than ${Math.round(maxLinkM)} m from the backbone and from every node that is tied (${out.slice(0, 6).map(r => `${r.id}: ${r.nearestM} m`).join(', ')}${out.length > 6 ? ', ...' : ''}). A node kept between would be the stepping stone.`);
    const single = nodeRows.filter(r => r.state === 'tied' && !r.secondWay);
    if (single.length && options.secondWay !== false) warnings.push(`${single.length} tied ${single.length === 1 ? 'node hangs' : 'nodes hang'} on a single link: no second way out within ${Math.round(maxLinkM)} m in another direction (${single.slice(0, 6).map(r => r.id).join(', ')}${single.length > 6 ? ', ...' : ''}).`);
    return {
      status: 'ok',
      engine: TIEIN_VERSION,
      links,
      nodes: nodeRows,
      summary: {
        nodes: nodeRows.length, nodesHa: sum(['joined', 'tied', 'out of reach']),
        joined: nodeRows.filter(r => r.state === 'joined').length, joinedHa: sum(['joined']),
        tied: nodeRows.filter(r => r.state === 'tied').length, tiedHa: sum(['tied']),
        outOfReach: out.length, outOfReachHa: sum(['out of reach']),
        withSecondWay: nodeRows.filter(r => r.secondWay).length,
        linkKm: round(named.reduce((t, l) => t + l.d, 0) / 1000, 1),
        bridgesClosed: new Set(named.flatMap(l => l.closed ?? [])).size,
        ...(roads.size ? {barriers: roads.size, linksCrossing: named.filter(l => l.cross.length).length, crossings: named.reduce((t, l) => t + l.cross.length, 0)} : {}),
        planShareBefore: base.summary.planShare, planHaBefore: base.summary.planHa,
        planShareWithLinks: withLinks ? withLinks.planShare : base.summary.planShare, planHaWithLinks: withLinks ? withLinks.planHa : base.summary.planHa,
      },
      reasons,
      warnings,
      limitations: [
        'A link is a straight line on the map from a node\'s outline to the backbone or to another node. The design reads no elevation, roads, open water or ownership between them: each link is a proposal for a person to walk and move to where the ground allows.',
        'A node counts as joined when a line of the backbone runs through it or within half that line\'s corridor width of its outline. The areas of nodes are not added to the landscape share, which counts corridor.',
        'The aim is that species and forest genetics can move between kept ground. What is measured here is structure: whether ground is joined, and by how many ways. Nothing is claimed for how any species moves.',
      ],
      inputChecksum: canonicalHashSync({input, options: {maxLinkM, linkWidthM, linkWidthSource, secondWay: options.secondWay !== false}, engine: TIEIN_VERSION}),
    };
  } catch (error) {
    return fail(`The tie-in could not be worked out: ${error?.message ?? error}`);
  }
}
