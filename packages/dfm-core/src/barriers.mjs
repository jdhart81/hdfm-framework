// Barriers: the roads and other lines on the ground that a corridor does not simply cross.
//
// A link drawn across a highway is not a join. The loop design and the tie-in take
// `input.barriers` and choose their links with them in view, and barrierCrossings lists where the
// backbone itself is crossed.
//
// Invariants:
//   BR1 A barrier is a line feature with an id. `properties.barrier` is 'crossing' (the default:
//       it can be crossed, and every crossing is counted and named) or 'blocks' (no link is
//       proposed across it).
//   BR2 A link is never proposed across a barrier that blocks. Among the links that could be
//       chosen, one that crosses fewer barriers is chosen before one that crosses more, whatever
//       else is true of them. No weight or cost per crossing is invented.
//   BR3 Every proposed link names the barriers it crosses. With no barriers given, results are
//       exactly what they are without this file.
//   BR4 barrierCrossings counts the places where each line of the backbone crosses a barrier:
//       the bridges and culverts a walked review should look at first.
//   BR5 Crossings are of centre lines on the map. Whether an animal, a seed or a stream can pass
//       under or over a given road is not known here.

import * as turf from './turf.mjs';
import {id, lineParts} from './geo.mjs';
import {projector, segmentsMeet} from './branching.mjs';

export const BARRIERS_VERSION = 'dfm-barriers-0.1.0';
export const BARRIER_LIMITS = Object.freeze({barriers: 20000, cell: 250});

/** Check barrier features; returns a reason string or null. */
export function barrierProblem(features) {
  if (features == null) return null;
  if (!Array.isArray(features)) return 'barriers must be a list of line features.';
  if (features.length > BARRIER_LIMITS.barriers) return `At most ${BARRIER_LIMITS.barriers.toLocaleString('en-US')} barriers in one run.`;
  const seen = new Set();
  for (const f of features) {
    const name = f && id(f);
    if (name == null || name === '') return 'Every barrier needs an id.';
    if (!['LineString', 'MultiLineString'].includes(f.geometry?.type)) return `Barrier ${name} must be a line.`;
    const kind = f.properties?.barrier;
    if (kind != null && kind !== 'crossing' && kind !== 'blocks') return `Barrier ${name}: barrier must be 'crossing' or 'blocks'.`;
    if (seen.has(String(name))) return `Two barriers share the id ${name}.`;
    seen.add(String(name));
  }
  return null;
}

/**
 * Barriers on a flat map, indexed so a link is tested only against the pieces near it.
 * @returns {{size: number, crossed: (a, b) => {ids: string[], blocked: boolean}}}
 */
export function barrierIndex(features, map) {
  const list = features ?? [];
  const cell = BARRIER_LIMITS.cell, grid = new Map(), segs = [];
  const key = (i, j) => `${i},${j}`;
  list.forEach(f => {
    const name = String(id(f)), blocks = f.properties?.barrier === 'blocks';
    for (const part of lineParts(f)) {
      const pts = part.map(map.to);
      for (let k = 1; k < pts.length; k++) {
        const a = pts[k - 1], b = pts[k], n = segs.push({a, b, name, blocks}) - 1;
        for (let i = Math.floor(Math.min(a[0], b[0]) / cell); i <= Math.floor(Math.max(a[0], b[0]) / cell); i++) for (let j = Math.floor(Math.min(a[1], b[1]) / cell); j <= Math.floor(Math.max(a[1], b[1]) / cell); j++) { const g = key(i, j); if (!grid.has(g)) grid.set(g, []); grid.get(g).push(n); }
      }
    }
  });
  const near = (a, b) => {
    const out = new Set();
    for (let i = Math.floor(Math.min(a[0], b[0]) / cell); i <= Math.floor(Math.max(a[0], b[0]) / cell); i++) for (let j = Math.floor(Math.min(a[1], b[1]) / cell); j <= Math.floor(Math.max(a[1], b[1]) / cell); j++) for (const n of grid.get(key(i, j)) ?? []) out.add(n);
    return [...out].sort((x, y) => x - y);
  };
  return {
    size: list.length,
    crossed(a, b) {
      const ids = new Set(); let blocked = false;
      for (const n of near(a, b)) { const s = segs[n]; if (segmentsMeet(a, b, s.a, s.b)) { ids.add(s.name); if (s.blocks) blocked = true; } }
      return {ids: [...ids].sort(), blocked};
    },
    /** How many separate places segment ab is crossed, by barrier. */
    places(a, b) {
      const out = [];
      for (const n of near(a, b)) { const s = segs[n]; if (segmentsMeet(a, b, s.a, s.b)) out.push(s.name); }
      return out;
    },
  };
}

/**
 * Where the lines of the backbone cross barriers.
 * @param {object} input - {streams, connectors?, barriers}
 * @returns {object} {status, engine, lines: [{id, crossings, barriers: [ids]}], summary: {lines, linesCrossed, crossings, barriersCrossed}, reasons, limitations}
 */
export function barrierCrossings(input) {
  const fail = reason => ({status: 'incomplete', engine: BARRIERS_VERSION, reasons: [reason]});
  try {
    const problem = barrierProblem(input?.barriers);
    if (problem) return fail(problem);
    const lines = [...(input?.streams ?? []), ...(input?.connectors ?? [])];
    if (!lines.length) return fail('Give the lines of the backbone.');
    if (!input.barriers?.length) return fail('Give at least one barrier.');
    const all = turf.bbox(turf.featureCollection([...lines, ...input.barriers]));
    const map = projector((all[0] + all[2]) / 2, (all[1] + all[3]) / 2);
    const index = barrierIndex(input.barriers, map);
    const rows = lines.map(f => {
      const hits = [];
      for (const part of lineParts(f)) { const pts = part.map(map.to); for (let k = 1; k < pts.length; k++) hits.push(...index.places(pts[k - 1], pts[k])); }
      // A barrier met at a shared vertex of two segments of the line is one place, not two.
      const byBarrier = new Map(); for (const h of hits) byBarrier.set(h, (byBarrier.get(h) ?? 0) + 1);
      return {id: String(id(f)), crossings: hits.length, barriers: [...byBarrier.keys()].sort()};
    }).sort((a, b) => b.crossings - a.crossings || (a.id < b.id ? -1 : 1));
    return {
      status: 'ok', engine: BARRIERS_VERSION,
      lines: rows.filter(r => r.crossings),
      summary: {lines: rows.length, linesCrossed: rows.filter(r => r.crossings).length, crossings: rows.reduce((t, r) => t + r.crossings, 0), barriersCrossed: new Set(rows.flatMap(r => r.barriers)).size},
      reasons: [],
      limitations: ['Crossings are counted where centre lines cross on the map, once for each piece of a barrier a line crosses. Whether an animal, a seed or the stream itself can pass under or over a given road is not known here: each crossing is a place for a person to look at.'],
    };
  } catch (error) { return fail(`The crossings could not be counted: ${error?.message ?? error}`); }
}
