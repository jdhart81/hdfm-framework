// Public and protected land anywhere in the United States, from the national inventory, and an
// account of who manages the ground inside a landscape or a single parcel.
//
// Invariants (tests in test/publicland.test.mjs):
//   PL1 One national source. Units come from the U.S. Geological Survey's Protected Areas Database
//       of the United States (PAD-US), so the same call works for a woodlot or a region in any
//       state. Each unit keeps the publisher's id, its name, its manager and its protection status
//       exactly as recorded.
//   PL2 A manager is classed only from the inventory's own record: its manager type (federal,
//       state, local, tribal, private conservation, private, joint) or, where that is recorded as
//       unknown, its designation type (a State Park is state land), and the unit says which was
//       used. A code this file does not know is unknown, never guessed. Land under a conservation
//       easement is private land whoever holds the easement, and is counted as its own class.
//   PL3 A planning boundary is not land. Proclamation and other planning boundaries (a National
//       Forest's outer boundary takes in private inholdings) are dropped and counted.
//   PL4 Protection is the inventory's GAP status, 1 to 4, carried as recorded. Only 1 and 2 are
//       called managed for biodiversity. A unit with no status has none; it is not given one.
//   PL5 Ground is counted once. The account samples the landscape on a square grid of points of
//       stated spacing. Each point belongs to one manager class (land held in fee first, then a
//       designation, then an easement) and takes the strictest protection status of the units
//       over it. Areas are points times the area one point stands for; the spacing is reported.
//   PL6 A larger box is fetched in tiles, each within the loader's limit, and a unit that crosses
//       tiles is kept once.
//   PL7 The layer has a source record: publisher, title, URL and the date it was fetched.

import {fetchLayer, MAX_BOX_DEG, FetchError} from './arcgis.mjs';

export const PADUS = {
  title: 'Protected Areas Database of the United States (PAD-US) 4.1, manager name layer',
  publisher: 'U.S. Geological Survey, Gap Analysis Project',
  url: 'https://services.arcgis.com/v01gqwM5QqNysAAi/ArcGIS/rest/services/Manager_Name_PADUS/FeatureServer/0',
  key: 'OBJECTID',
  fields: ['OBJECTID', 'FeatClass', 'Mang_Type', 'Mang_Name', 'Loc_Mang', 'Des_Tp', 'Unit_Nm', 'State_Nm', 'GAP_Sts', 'Pub_Access', 'Source_PAID'],
};

/** PL2: the inventory's manager types. */
export const MANAGER_CLASS = {FED: 'federal', STAT: 'state', LOC: 'local', DIST: 'local', TRIB: 'tribal', NGO: 'private conservation', PVT: 'private', JNT: 'joint', TERR: 'state', UNK: 'unknown'};
export const MANAGER_CLASSES = ['federal', 'state', 'local', 'tribal', 'private conservation', 'private under easement', 'private', 'joint', 'unknown'];
/** PL2: the inventory's designation types that say whose land it is, used only where the manager type is unknown. */
export const DESIGNATION_CLASS = {SP: 'state', SRMA: 'state', SCA: 'state', SW: 'state', SREC: 'state', SHCA: 'state', SOTH: 'state',
  LP: 'local', LCA: 'local', LRMA: 'local', LREC: 'local', LHCA: 'local', LOTH: 'local',
  PCON: 'private conservation', PFOR: 'private', PAGR: 'private', PRAN: 'private', PHCA: 'private conservation', PREC: 'private', POTH: 'private', TRIBL: 'tribal'};
const CLASS_LABEL = {state: 'State land, agency not recorded', local: 'Local government land, body not recorded', 'private conservation': 'Private conservation land', private: 'Private land', tribal: 'Tribal land'};
/** Plain names for the commonest manager codes; any other code is shown as recorded. */
export const MANAGER_NAME = {USFS: 'U.S. Forest Service', NPS: 'National Park Service', FWS: 'U.S. Fish and Wildlife Service', BLM: 'Bureau of Land Management',
  USBR: 'Bureau of Reclamation', DOD: 'Department of Defense', USACE: 'U.S. Army Corps of Engineers', NRCS: 'Natural Resources Conservation Service', ARS: 'Agricultural Research Service',
  TVA: 'Tennessee Valley Authority', NOAA: 'National Oceanic and Atmospheric Administration', DOE: 'Department of Energy', OTHF: 'Other federal agency',
  SFW: 'State fish and wildlife agency', SPR: 'State parks and recreation agency', SDNR: 'State natural resources agency', SLB: 'State land board', SDC: 'State conservation agency',
  SDOL: 'State lands agency', OTHS: 'Other state agency', CITY: 'City', CNTY: 'County', REG: 'Regional agency', RWD: 'Regional water district',
  NGO: 'Non-governmental organization', PVT: 'Private owner', TRIB: 'Tribal', JNT: 'Joint', UNK: 'Unknown', UNKL: 'Unknown local government'};
const FEAT_RANK = {fee: 0, designation: 1, easement: 2, marine: 3};
const clean = v => (typeof v === 'string' ? v.trim() : v);
const isArea = g => g && (g.type === 'Polygon' || g.type === 'MultiPolygon');

/** PL1 to PL4: PAD-US features to units the account reads. Pure. */
export function mapPublicLand(features) {
  const units = [], dropped = {}, seen = new Set();
  const drop = why => { dropped[why] = (dropped[why] ?? 0) + 1; };
  for (const f of features ?? []) {
    const p = f.properties ?? {};
    const id = p[PADUS.key];
    if (id == null || id === '') { drop('no id'); continue; }
    if (!isArea(f.geometry)) { drop('no area geometry'); continue; }
    const feat = String(clean(p.FeatClass) ?? '').toLowerCase();
    if (feat.startsWith('proclamation')) { drop('planning boundary, not land (PL3)'); continue; }
    if (!(feat in FEAT_RANK)) { drop('feature class not read'); continue; }
    const dfmId = `padus-${id}`;
    if (seen.has(dfmId)) { drop('duplicate id'); continue; }
    seen.add(dfmId);
    const type = String(clean(p.Mang_Type) ?? '').toUpperCase(), name = String(clean(p.Mang_Name) ?? '').toUpperCase();
    const gap = Number.parseInt(clean(p.GAP_Sts), 10), des = String(clean(p.Des_Tp) ?? '').toUpperCase();
    const fromType = MANAGER_CLASS[type], known = fromType && fromType !== 'unknown';
    const cls = known ? fromType : DESIGNATION_CLASS[des] ?? 'unknown';
    units.push({type: 'Feature', geometry: f.geometry, properties: {
      dfm_id: dfmId, source_id: id, kind: feat,
      manager_class: cls, manager_class_from: known ? 'manager type' : cls === 'unknown' ? null : 'designation type',
      manager_code: name || null, manager: !known && cls !== 'unknown' ? CLASS_LABEL[cls] : MANAGER_NAME[name] ?? (name || 'Unknown'),
      local_manager: clean(p.Loc_Mang) || null, unit_name: clean(p.Unit_Nm) || null, designation: clean(p.Des_Tp) || null, state: clean(p.State_Nm) || null,
      gap_status: gap >= 1 && gap <= 4 ? gap : null, public_access: clean(p.Pub_Access) || null,
    }});
  }
  return {units, dropped};
}

/** PL6: boxes of at most the loader's limit that cover a larger box. */
export function tileBox([w, s, e, n], max = MAX_BOX_DEG) {
  if (![w, s, e, n].every(Number.isFinite) || !(w < e && s < n)) throw new FetchError('bbox must be [west, south, east, north] with west < east and south < north.');
  const nx = Math.ceil((e - w) / max - 1e-9), ny = Math.ceil((n - s) / max - 1e-9), out = [];
  if (nx * ny > 400) throw new FetchError('The box needs more than 400 tiles. Fetch a region in parts.');
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) out.push([w + (e - w) * i / nx, s + (n - s) * j / ny, w + (e - w) * (i + 1) / nx, s + (n - s) * (j + 1) / ny]);
  return out;
}

/**
 * Fetch and map public and protected land for a box of any size in the United States.
 * @param {object} o - {bbox, fetch?, today?: 'YYYY-MM-DD'}
 * @returns {Promise<{units: object[], sources: object}>}
 */
export async function loadPublicLand({bbox, fetch: fetchFn = globalThis.fetch, today = new Date().toISOString().slice(0, 10)}) {
  const tiles = tileBox(bbox), byKey = new Map();
  for (const t of tiles) for (const f of await fetchLayer({url: PADUS.url, bbox: t, key: PADUS.key, fields: PADUS.fields, fetch: fetchFn})) byKey.set(f.properties[PADUS.key], f);
  const raw = [...byKey.entries()].sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)).map(([, f]) => f);
  const {units, dropped} = mapPublicLand(raw);
  return {units, sources: {publicLand: {title: PADUS.title, publisher: PADUS.publisher, url: PADUS.url, fetched: today, bbox, tiles: tiles.length, read: raw.length, kept: units.length, dropped}}};
}

// ---- the account (PL5)
const ringsOf = g => (g.type === 'Polygon' ? [g.coordinates] : g.type === 'MultiPolygon' ? g.coordinates : []);
function inRing(x, y, r) {
  let hit = false;
  for (let i = 0, j = r.length - 1; i < r.length; j = i++) {
    const xi = r[i][0], yi = r[i][1], xj = r[j][0], yj = r[j][1];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) hit = !hit;
  }
  return hit;
}
function prep(geometry) {
  const polys = ringsOf(geometry).map(rings => {
    let w = Infinity, s = Infinity, e = -Infinity, n = -Infinity;
    for (const [x, y] of rings[0]) { if (x < w) w = x; if (x > e) e = x; if (y < s) s = y; if (y > n) n = y; }
    return {rings, w, s, e, n};
  });
  return {polys, w: Math.min(...polys.map(p => p.w)), s: Math.min(...polys.map(p => p.s)), e: Math.max(...polys.map(p => p.e)), n: Math.max(...polys.map(p => p.n))};
}
function covers(shape, x, y) {
  if (x < shape.w || x > shape.e || y < shape.s || y > shape.n) return false;
  for (const p of shape.polys) {
    if (x < p.w || x > p.e || y < p.s || y > p.n || !inRing(x, y, p.rings[0])) continue;
    let hole = false;
    for (let k = 1; k < p.rings.length; k++) if (inRing(x, y, p.rings[k])) { hole = true; break; }
    if (!hole) return true;
  }
  return false;
}
const geomsOf = v => (v == null ? [] : Array.isArray(v) ? v.flatMap(geomsOf) : v.type === 'FeatureCollection' ? v.features.flatMap(geomsOf) : v.type === 'Feature' ? geomsOf(v.geometry) : isArea(v) ? [v] : []);

/**
 * PL5: who manages the ground inside a landscape (a region, a watershed or one parcel), and how
 * strictly it is protected; optionally the same for the ground a plan covers.
 * @param {object} o - {units (from mapPublicLand), landscape (GeoJSON area), plan? (GeoJSON areas), spacingM (grid spacing)}
 */
export function publicLandAccount({units, landscape, plan, spacingM}) {
  if (!(spacingM > 0)) throw new Error('spacingM, the grid spacing in metres, is required (PL5).');
  const land = geomsOf(landscape).map(prep);
  if (!land.length) throw new Error('landscape must be a GeoJSON area.');
  const planShapes = geomsOf(plan).map(prep);
  const w = Math.min(...land.map(l => l.w)), s = Math.min(...land.map(l => l.s)), e = Math.max(...land.map(l => l.e)), n = Math.max(...land.map(l => l.n));
  const lat0 = (s + n) / 2, mLat = 111320, mLon = 111320 * Math.cos(lat0 * Math.PI / 180);
  const dLat = spacingM / mLat, dLon = spacingM / mLon, ny = Math.max(1, Math.round((n - s) / dLat)), nx = Math.max(1, Math.round((e - w) / dLon));
  if (nx * ny > 4e6) throw new Error(`A ${spacingM} m grid over this landscape is ${nx * ny} points; use a wider spacing (PL5).`);
  const shapes = (units ?? []).map(u => ({...prep(u.geometry), p: u.properties, rank: FEAT_RANK[u.properties.kind] ?? 9}))
    .filter(u => !(u.e < w || u.w > e || u.n < s || u.s > n)).sort((a, b) => a.rank - b.rank || (a.p.dfm_id < b.p.dfm_id ? -1 : 1));
  const haPerPoint = spacingM * spacingM / 1e4;
  const blank = () => ({points: 0, byClass: Object.fromEntries(MANAGER_CLASSES.map(c => [c, 0])), byManager: {}, byGap: {1: 0, 2: 0, 3: 0, 4: 0, none: 0}, wilderness: 0, unlisted: 0});
  const all = blank(), onPlan = blank();
  for (let j = 0; j < ny; j++) {
    const y = s + (j + 0.5) * (n - s) / ny;
    for (let i = 0; i < nx; i++) {
      const x = w + (i + 0.5) * (e - w) / nx;
      if (!land.some(l => covers(l, x, y))) continue;
      let first = null, gap = null, wild = false;
      for (const u of shapes) {
        if (!covers(u, x, y)) continue;
        if (!first) first = u.p;                                  // shapes are sorted fee, designation, easement
        if (u.p.gap_status != null && (gap == null || u.p.gap_status < gap)) gap = u.p.gap_status;
        if (u.p.designation === 'WA') wild = true;
      }
      const inPlan = planShapes.length > 0 && planShapes.some(q => covers(q, x, y));
      for (const t of inPlan ? [all, onPlan] : [all]) {
        t.points++;
        if (!first) { t.unlisted++; continue; }
        const cls = first.kind === 'easement' ? 'private under easement' : first.manager_class;
        t.byClass[cls]++;
        const who = first.kind === 'easement' ? `private under easement: easement held by a ${first.manager_class} body` : `${cls}: ${first.manager}`;
        t.byManager[who] = (t.byManager[who] ?? 0) + 1;
        t.byGap[gap ?? 'none']++;
        if (wild) t.wilderness++;
      }
    }
  }
  const ha = v => Math.round(v * haPerPoint * 10) / 10;
  const tally = t => {
    const listed = t.points - t.unlisted;
    return {
      areaHa: ha(t.points), listedHa: ha(listed), listedShare: t.points ? Math.round(listed / t.points * 1000) / 1000 : 0, notListedHa: ha(t.unlisted),
      byClass: MANAGER_CLASSES.map(c => ({class: c, ha: ha(t.byClass[c]), share: t.points ? Math.round(t.byClass[c] / t.points * 1000) / 1000 : 0})).filter(r => r.ha > 0),
      byManager: Object.entries(t.byManager).map(([who, v]) => ({manager: who, ha: ha(v)})).sort((a, b) => b.ha - a.ha || (a.manager < b.manager ? -1 : 1)),
      byGapStatus: {1: ha(t.byGap[1]), 2: ha(t.byGap[2]), 3: ha(t.byGap[3]), 4: ha(t.byGap[4]), none: ha(t.byGap.none)},
      managedForBiodiversityHa: ha(t.byGap[1] + t.byGap[2]), wildernessHa: ha(t.wilderness),
    };
  };
  return {
    engine: 'dfm-public-land-0.1.0', spacingM, haPerPoint, points: all.points, unitsRead: shapes.length,
    landscape: tally(all), ...(planShapes.length ? {plan: tally(onPlan)} : {}),
    limitations: [
      `Areas are counted on a ${spacingM} m grid of points, so each figure is good to about one point's worth (${haPerPoint} ha) per boundary crossed.`,
      'The national inventory is incomplete for local, private and easement land; ground it does not list is reported as not listed, not as unprotected.',
      'GAP status is the inventory\'s own. Status 1 and 2 are managed for biodiversity; 3 allows extraction; 4 has no known mandate.',
      'Where units overlap, ground held in fee names the manager, and the strictest status over the point is used.',
    ],
  };
}
