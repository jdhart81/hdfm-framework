// A design in a link: the studio's settings, packed into the address after "#d=". The fragment
// never leaves the browser (it is not sent to the server). Reading one back trusts nothing: every
// value is checked against the studio's own ranges and names, and anything else is dropped.

const b64 = {
  to: s => btoa(s).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, ''),
  from: s => atob(s.replace(/-/g, '+').replace(/_/g, '/')),
};
const RANGE = {minWidthM: [40, 160, 5], scale: [1, 2, 0.05], reachM: [25, 300, 25], years: [0, 120, 10], warmingC: [0.5, 4, 0.5]};
const CROSSINGS = ['verified', 'assumed', 'none'], LINKS = ['saddle-nw', 'saddle-e'];
const MAX_LENGTH = 2000;

/** The settings worth sharing, in a fixed order, as base64url JSON. */
export function encodeDesign(state) {
  const units = Object.fromEntries(Object.entries(state.units).filter(([, mode]) => mode !== 'off'));
  const commit = Object.fromEntries(state.joined.map(id => [id, state.commit[id]]).filter(([, t]) => t));
  return b64.to(JSON.stringify({v: 1, w: state.minWidthM, s: Math.round(state.scale * 100), l: LINKS.filter(k => state.links[k]), x: state.crossingE,
    r: state.reachM, y: state.years, c: state.warmingC, j: state.joined, k: commit, u: units, t: state.tab}));
}

/**
 * Read a design back from a location hash. Returns the valid settings found, or null when the hash
 * carries no design or one that cannot be read.
 * @param {{units: string[], modes: string[], lots: string[], terms: string[], tabs: string[]}} allowed
 */
export function decodeDesign(hash, allowed) {
  const m = /^#d=([A-Za-z0-9_-]+)$/.exec(hash ?? '');
  if (!m || m[1].length > MAX_LENGTH) return null;
  let d;
  try { d = JSON.parse(b64.from(m[1])); } catch { return null; }
  if (!d || typeof d !== 'object' || Array.isArray(d) || d.v !== 1) return null;
  const out = {};
  const num = (key, v) => { const [lo, hi, step] = RANGE[key]; if (typeof v === 'number' && v >= lo && v <= hi && Math.abs(v / step - Math.round(v / step)) < 1e-6) out[key] = v; };
  num('minWidthM', d.w); num('reachM', d.r); num('years', d.y); num('warmingC', d.c);
  if (Number.isInteger(d.s)) num('scale', d.s / 100);
  if (Array.isArray(d.l)) out.links = Object.fromEntries(LINKS.map(k => [k, d.l.includes(k)]));
  if (CROSSINGS.includes(d.x)) out.crossingE = d.x;
  if (Array.isArray(d.j)) {
    out.joined = allowed.lots.filter(id => d.j.includes(id));
    const k = d.k && typeof d.k === 'object' ? d.k : {};
    out.commit = Object.fromEntries(out.joined.filter(id => allowed.terms.includes(k[id])).map(id => [id, k[id]]));
  }
  if (d.u && typeof d.u === 'object' && !Array.isArray(d.u)) out.units = Object.fromEntries(allowed.units.map(id => [id, allowed.modes.includes(d.u[id]) ? d.u[id] : 'off']));
  if (allowed.tabs.includes(d.t)) out.tab = d.t;
  return out;
}
