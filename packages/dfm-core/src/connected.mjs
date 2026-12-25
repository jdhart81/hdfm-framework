// Connected area: how much of the kept ground works as one piece.
//
// A reserve of 100 ha in one block and a reserve of 100 ha in twenty scattered pieces are the same
// area and not the same thing. connectedArea gives the equivalent connected area (ECA): the size
// of a single unbroken patch that would be as well joined as the patches given. It is the number a
// corridor design moves, and the one a reserve can be held to year after year.
//
// Method: Saura and Pascual-Hortal 2007 (probability of connectivity) and Saura and others 2011
// (equivalent connected area). The same definition as vef-method/0.1.0 in viridis-eco-funding, so
// the two agree on the same patches and links.
//
// Invariants:
//   CA1 A patch is an id and an area in hectares, with an optional condition from 0 to 1 (default 1).
//       Its weight is area x condition. A patch with no area, or flagged `counted: false`, is listed
//       and never scored, and a link to it is ignored.
//   CA2 A link joins two patches with a probability in (0, 1], given one of three ways:
//       `joined: true` (a corridor that passes the corridor check at its minimum width; p = 1),
//       `p` (a stated probability), or `distanceM` (a gap; p = exp(-alpha d / scaleM), with
//       alpha = 2 and scaleM = 1000 unless options.kernel says otherwise). A link must say which.
//   CA3 Two patches are as well joined as their best path: the largest product of link
//       probabilities over every path between them. A patch is fully joined to itself.
//   CA4 ECA = sqrt(sum over every ordered pair of weight_i x weight_j x best_ij), in hectares.
//       So ECA is never more than the summed weight, and equals it when every patch is fully joined.
//       connectedShare = min(1, ECA / summed area).
//   CA5 Adding a patch, enlarging one, adding a link or raising a link's probability never lowers ECA.
//   CA6 This is structure. It does not show that any plant or animal moves along a link, or that
//       genes are exchanged. A stated probability or kernel is the caller's, and is echoed back.
//   CA7 Deterministic: the same input and options give the same result and checksum.

import {canonicalHashSync} from './hash.mjs';

export const CONNECTED_VERSION = 'dfm-connected-0.1.0';
export const CONNECTED_LIMITS = Object.freeze({patches: 3000, links: 200000});
export const CONNECTED_KERNEL = Object.freeze({alpha: 2, scaleM: 1000});

const fail = (reasons, warnings = []) => ({status: 'incomplete', engine: CONNECTED_VERSION, reasons: [].concat(reasons), warnings});
const round = (x, p = 0) => Math.round(x * 10 ** p) / 10 ** p;
const num = x => typeof x === 'number' && Number.isFinite(x);

/** CA2: the probability a link carries, or a reason it cannot be read. */
function linkP(link, kernel) {
  const ways = ['joined', 'p', 'distanceM'].filter(k => link[k] !== undefined && link[k] !== false);
  if (ways.length !== 1) return {why: 'needs exactly one of joined, p or distanceM'};
  if (link.joined === true) return {p: 1, basis: 'joined'};
  if (ways[0] === 'p') return num(link.p) && link.p > 0 && link.p <= 1 ? {p: link.p, basis: 'stated'} : {why: 'p must be above 0 and at most 1'};
  if (ways[0] === 'distanceM') return num(link.distanceM) && link.distanceM >= 0 ? {p: Math.exp(-kernel.alpha * link.distanceM / kernel.scaleM), basis: 'distance'} : {why: 'distanceM must be 0 or more'};
  return {why: 'joined must be true'};
}

/** CA3: best-path probability from one patch to every other (largest product; Dijkstra on the product). */
function bestFrom(start, n, adj) {
  const best = new Float64Array(n); best[start] = 1;
  const done = new Uint8Array(n);
  // A binary heap of [p, node], largest p first.
  const heap = [[1, start]];
  const up = i => { while (i > 0) { const k = (i - 1) >> 1; if (heap[k][0] >= heap[i][0]) break; [heap[k], heap[i]] = [heap[i], heap[k]]; i = k; } };
  const down = i => { for (;;) { let k = i; const l = 2 * i + 1, r = l + 1; if (l < heap.length && heap[l][0] > heap[k][0]) k = l; if (r < heap.length && heap[r][0] > heap[k][0]) k = r; if (k === i) break; [heap[k], heap[i]] = [heap[i], heap[k]]; i = k; } };
  while (heap.length) {
    const [p, u] = heap[0]; const last = heap.pop(); if (heap.length) { heap[0] = last; down(0); }
    if (done[u]) continue; done[u] = 1;
    for (const [v, w] of adj[u]) { const q = p * w; if (q > best[v]) { best[v] = q; heap.push([q, v]); up(heap.length - 1); } }
  }
  return best;
}

/**
 * The equivalent connected area of a set of patches and the links between them.
 * @param {{patches: Array<{id: string, areaHa: number, condition?: number, counted?: boolean}>, links?: Array<{from: string, to: string, joined?: true, p?: number, distanceM?: number}>}} input
 * @param {{kernel?: {alpha?: number, scaleM?: number}}} [options]
 * @returns {object} {status, engine, summary: {patches, counted, areaHa, weightHa, ecaHa, connectedShare, groups, largestGroupHa, links}, patches: [{id, areaHa, weightHa, group, reachHa}], notCounted, kernel, reasons, warnings, limitations, inputChecksum}
 */
export function connectedArea(input, options = {}) {
  const kernel = {alpha: options.kernel?.alpha ?? CONNECTED_KERNEL.alpha, scaleM: options.kernel?.scaleM ?? CONNECTED_KERNEL.scaleM};
  if (!num(kernel.alpha) || kernel.alpha <= 0 || !num(kernel.scaleM) || kernel.scaleM <= 0) return fail('The kernel needs alpha and scaleM above 0.');
  const given = input?.patches;
  if (!Array.isArray(given) || !given.length) return fail('Give at least one patch.');
  if (given.length > CONNECTED_LIMITS.patches) return fail(`Use at most ${CONNECTED_LIMITS.patches} patches.`);
  const links = input.links ?? [];
  if (!Array.isArray(links) || links.length > CONNECTED_LIMITS.links) return fail(`Use at most ${CONNECTED_LIMITS.links} links.`);

  const reasons = [], warnings = [], seen = new Set(), notCounted = [], kept = [];
  for (const p of given) {
    const pid = typeof p?.id === 'string' ? p.id : '';
    if (!pid) { reasons.push('Every patch needs an id.'); continue; }
    if (seen.has(pid)) { reasons.push(`Patch "${pid}" is given twice.`); continue; }
    seen.add(pid);
    if (!num(p.areaHa) || p.areaHa < 0) { reasons.push(`Patch "${pid}" needs an area in hectares, 0 or more.`); continue; }
    const condition = p.condition ?? 1;
    if (!num(condition) || condition < 0 || condition > 1) { reasons.push(`Patch "${pid}" has a condition outside 0 to 1.`); continue; }
    if (p.counted === false || p.areaHa === 0) { notCounted.push({id: pid, areaHa: p.areaHa, why: p.counted === false ? 'flagged not counted' : 'no area'}); continue; }
    kept.push({id: pid, areaHa: p.areaHa, weight: p.areaHa * condition});
  }
  if (reasons.length) return fail(reasons, warnings);
  if (!kept.length) return fail('No patch is counted.', warnings);

  kept.sort((a, b) => (a.id < b.id ? -1 : 1));   // CA7: the answer does not depend on the order given
  const index = new Map(kept.map((p, i) => [p.id, i])), n = kept.length;
  const adj = Array.from({length: n}, () => []), bestLink = new Map();
  let used = 0, ignored = 0;
  for (const l of links) {
    if (!seen.has(l?.from) || !seen.has(l?.to)) { reasons.push(`A link names a patch that was not given (${l?.from} to ${l?.to}).`); continue; }
    if (l.from === l.to) { reasons.push(`A link joins patch "${l.from}" to itself.`); continue; }
    const r = linkP(l, kernel);
    if (r.why) { reasons.push(`The link ${l.from} to ${l.to} ${r.why}.`); continue; }
    if (!index.has(l.from) || !index.has(l.to)) { ignored += 1; continue; }   // CA1
    const a = index.get(l.from), b = index.get(l.to), key = a < b ? `${a}|${b}` : `${b}|${a}`;
    if (!bestLink.has(key) || r.p > bestLink.get(key)) bestLink.set(key, r.p);   // two links between one pair: the better one
    used += 1;
  }
  if (reasons.length) return fail(reasons, warnings);
  for (const [key, p] of bestLink) { const [a, b] = key.split('|').map(Number); adj[a].push([b, p]); adj[b].push([a, p]); }
  if (ignored) warnings.push(`${ignored} link${ignored === 1 ? '' : 's'} to a patch that is not counted ${ignored === 1 ? 'was' : 'were'} ignored.`);

  // CA4, with groups: patches joined by any path at all share a group.
  let sum = 0; const group = new Int32Array(n).fill(-1), reach = new Float64Array(n); let groups = 0;
  for (let i = 0; i < n; i += 1) {
    const best = bestFrom(i, n, adj);
    if (group[i] < 0) { for (let j = 0; j < n; j += 1) if (best[j] > 0) group[j] = groups; groups += 1; }
    let r = 0; for (let j = 0; j < n; j += 1) r += kept[j].weight * best[j];
    reach[i] = r; sum += kept[i].weight * r;
  }
  const areaHa = kept.reduce((s, p) => s + p.areaHa, 0), weightHa = kept.reduce((s, p) => s + p.weight, 0), ecaHa = Math.sqrt(sum);
  const groupHa = new Float64Array(groups); kept.forEach((p, i) => { groupHa[group[i]] += p.areaHa; });

  return {
    status: 'ok',
    engine: CONNECTED_VERSION,
    summary: {patches: given.length, counted: n, areaHa: round(areaHa, 3), weightHa: round(weightHa, 3), ecaHa: round(ecaHa, 3), connectedShare: round(Math.min(1, ecaHa / areaHa), 4),
      groups, largestGroupHa: round(Math.max(...groupHa), 3), links: used},
    // reachHa: the weight a patch can reach, itself included, each other patch discounted by how well it is joined.
    patches: kept.map((p, i) => ({id: p.id, areaHa: round(p.areaHa, 3), weightHa: round(p.weight, 3), group: group[i], reachHa: round(reach[i], 3)})),
    notCounted,
    kernel,
    reasons: [],
    warnings,
    limitations: [
      'Connected area is structure: it does not show that any plant or animal moves along a link, or that genes are exchanged.',
      'A link\'s probability is the caller\'s: a stated value, a gap passed through the kernel, or a corridor said to pass the corridor check. It is echoed, not verified.',
      'A patch\'s area and condition are the caller\'s. Protected, wooded or reserved is not the same as old.'
    ],
    inputChecksum: canonicalHashSync({input: {patches: given, links}, options: {kernel}, engine: CONNECTED_VERSION})
  };
}

/**
 * What a change does to connected area: the same measure before and after, and the difference.
 * @returns {object} {status, engine, before, after, change: {areaHa, ecaHa, areaRatio, ecaRatio, connectedShare}, reasons, warnings}
 */
export function connectedAreaChange(before, after, options = {}) {
  const a = connectedArea(before, options), b = connectedArea(after, options);
  if (a.status !== 'ok' || b.status !== 'ok') return fail([...(a.reasons ?? []).map(r => `Before: ${r}`), ...(b.reasons ?? []).map(r => `After: ${r}`)]);
  const s = a.summary, t = b.summary;
  return {status: 'ok', engine: CONNECTED_VERSION, before: s, after: t,
    change: {areaHa: round(t.areaHa - s.areaHa, 3), ecaHa: round(t.ecaHa - s.ecaHa, 3), areaRatio: round(t.areaHa / s.areaHa, 3), ecaRatio: round(t.ecaHa / s.ecaHa, 3), connectedShare: round(t.connectedShare - s.connectedShare, 4)},
    reasons: [], warnings: [...a.warnings, ...b.warnings], limitations: b.limitations};
}
