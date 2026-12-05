// Vermont public layers, mapped to what dfm-core reads. The mapping functions are pure.
//
// Invariants (tests in test/vermont.test.mjs):
//   VT1 Every mapped feature has a unique dfm_id built from the publisher's own id, and keeps the
//       publisher's id so the record can be traced back.
//   VT2 Evidence is never upgraded. A structure's passage_rating comes only from the state's AOP
//       coarse screen: Green -> full, Gray -> partial, Orange and Red -> none. A culvert or arch
//       with no screen result is unknown. A bridge with none carries no rating, because the screen
//       is a culvert measure. assessed_on is set only from a real assessment date.
//   VT3 A Bridge is a bridge. A Culvert or an Arch is a culvert: an arch is rated by its screen
//       like any culvert, never assumed open.
//   VT4 Streams are natural channels and connectors only (canals, ditches and pipelines are left
//       out and counted), and carry stream_order. Roads keep their class.
//   VT5 Features with no usable geometry or id are dropped and counted, never guessed.
//   VT6 Each layer has a source record: publisher, title, URL and the date it was fetched.
//   VT7 The transportation inventories record that a structure exists and when it was inspected,
//       not how well it passes. A transportation bridge is a bridge with its inspection month; a
//       transportation culvert, of any size, is a culvert rated unknown.
//   VT8 One structure, one record. Where the assessed inventory and the transportation inventory
//       carry the same structure number, they are merged: the assessment's kind and rating stand,
//       the later date is kept, and both sources are named. Nothing is counted twice.

const VCGI = 'https://services1.arcgis.com/BkFxaEFNwHqX3tAw/arcgis/rest/services';

export const VERMONT = {
  streams: {
    title: 'VT Hydrography Dataset, cartographic extract lines', publisher: 'Vermont Center for Geographic Information',
    url: `${VCGI}/FS_VCGI_OPENDATA_Water_VHDCARTO_line_SP_v1/FeatureServer/0`,
    key: 'COMID', fields: ['COMID', 'GNIS_NAME', 'FTYPE', 'STREAM_ORDER'],
  },
  roads: {
    title: 'VT E911 Road Centerlines', publisher: 'Vermont Center for Geographic Information',
    url: `${VCGI}/FS_VCGI_OPENDATA_Emergency_RoadCenterLine_line_SP_v1_VIEW/FeatureServer/0`,
    key: 'SEGMENTID', fields: ['SEGMENTID', 'PRIMARYNAME', 'AOTCLASS', 'RoadClass'],
  },
  structures: {
    title: 'Stream Crossings (bridge and culvert assessments with the AOP coarse screen)', publisher: 'Vermont Agency of Natural Resources',
    url: 'https://anrmaps.vermont.gov/arcgis/rest/services/Open_Data/OPENDATA_ANR_FACILITIES_SP_NOCACHE_v2/MapServer/163',
    key: 'SgaID', fields: ['SgaID', 'STRUCT_NUM', 'STRUCTURETYPE', 'ASSESSMENTDate', 'AOPCOURSESCREEN', 'STREAMNAME', 'GISROADNAME'],
  },
  transportStructures: {
    title: 'VTrans Structures (bridges and culverts of 6 feet and over)', publisher: 'Vermont Agency of Transportation',
    url: 'https://services1.arcgis.com/NXmBVyW5TaiCXqFs/arcgis/rest/services/Structures_FLV_External/FeatureServer/0',
    key: 'BID01_BrNum', fields: ['BID01_BrNum', 'AssetTyp', 'A800_BrTyp', 'N43B_TypofDesignConstMain', 'N90_InspDateMMyyyy'],
  },
  smallCulverts: {
    title: 'VTrans Small Culvert Inventory, with latest inspection', publisher: 'Vermont Agency of Transportation',
    url: 'https://services1.arcgis.com/NXmBVyW5TaiCXqFs/arcgis/rest/services/VTrans_Small_Culvert_Inventory/FeatureServer/0',
    key: 'PID', fields: ['PID', 'STATUS', 'RETIRE_DATE', 'INSPECTION_DATE', 'MATERIAL'],
  },
};
export const STRUCTURE_LAYERS = ['structures', 'transportStructures', 'smallCulverts'];

// The state's AOP coarse screen: Green full passage, Gray reduced, Orange none except adult
// salmonids, Red none. A corridor reads the two "none" classes as no passage (VT2).
export const AOP_SCREEN = {green: 'full', gray: 'partial', grey: 'partial', orange: 'none', red: 'none'};
const STREAM_TYPES = new Set(['streamriver', 'artificialpath', 'connector']);
const clean = v => (typeof v === 'string' ? v.trim() : v);
const hasLine = f => f.geometry && (f.geometry.type === 'LineString' || f.geometry.type === 'MultiLineString');

function collect(features, make) {
  const out = [], seen = new Set(), dropped = {};
  const drop = why => { dropped[why] = (dropped[why] ?? 0) + 1; };
  for (const f of features) {
    const made = make(f, drop);
    if (!made) continue;
    if (seen.has(made.properties.dfm_id)) { drop('duplicate id'); continue; }
    seen.add(made.properties.dfm_id);
    out.push(made);
  }
  out.sort((a, b) => (a.properties.dfm_id < b.properties.dfm_id ? -1 : 1));
  return {features: out, dropped};
}

/** VT4: stream lines with dfm_id and stream_order. */
export function mapStreams(features) {
  return collect(features, (f, drop) => {
    const p = f.properties ?? {};
    if (!hasLine(f)) return drop('no line geometry');
    if (p.COMID == null) return drop('no id');
    if (!STREAM_TYPES.has(String(p.FTYPE ?? '').toLowerCase())) return drop('not a natural channel');
    const order = Number(p.STREAM_ORDER);
    return {type: 'Feature', geometry: f.geometry, properties: {
      dfm_id: `vhd-${p.COMID}`, comid: p.COMID, name: clean(p.GNIS_NAME) || null, ftype: p.FTYPE,
      ...(Number.isInteger(order) && order >= 1 ? {stream_order: order} : {}),
    }};
  });
}

/** VT4: road lines with dfm_id and class. */
export function mapRoads(features) {
  return collect(features, (f, drop) => {
    const p = f.properties ?? {};
    if (!hasLine(f)) return drop('no line geometry');
    if (p.SEGMENTID == null) return drop('no id');
    return {type: 'Feature', geometry: f.geometry, properties: {
      dfm_id: `rcl-${p.SEGMENTID}`, segment_id: p.SEGMENTID, name: clean(p.PRIMARYNAME) || null, road_class: clean(p.RoadClass) || null, aot_class: p.AOTCLASS ?? null,
    }};
  });
}

/** A real calendar date as YYYY-MM-DD, or null. Accepts M/D/YYYY, MM-DD-YYYY, YYYY-MM-DD and epoch milliseconds. */
export function assessmentDate(v) {
  let y, m, d;
  if (typeof v === 'number' && Number.isFinite(v) && v > 0) { const t = new Date(v); [y, m, d] = [t.getUTCFullYear(), t.getUTCMonth() + 1, t.getUTCDate()]; }
  else if (typeof v === 'string') {
    const a = v.trim().match(/^(\d{1,2})[\/-](\d{1,2})[\/-](\d{4})$/), b = v.trim().match(/^(\d{4})-(\d{2})-(\d{2})/);
    if (a) [m, d, y] = [+a[1], +a[2], +a[3]]; else if (b) [y, m, d] = [+b[1], +b[2], +b[3]]; else return null;
  } else return null;
  const t = new Date(Date.UTC(y, m - 1, d));
  if (t.getUTCFullYear() !== y || t.getUTCMonth() !== m - 1 || t.getUTCDate() !== d || y < 1990 || y > 2100) return null;
  return `${y}-${String(m).padStart(2, '0')}-${String(d).padStart(2, '0')}`;
}

/** VT2, VT3: structure points in the shape crossingsFromInventory reads. */
export function mapStructures(features, source) {
  return collect(features, (f, drop) => {
    const p = f.properties ?? {};
    if (!f.geometry || f.geometry.type !== 'Point') return drop('no point geometry');
    const sid = clean(p.SgaID) || clean(p.STRUCT_NUM);
    if (!sid) return drop('no id');
    const type = String(p.STRUCTURETYPE ?? '').trim().toLowerCase();
    const kind = type === 'bridge' ? 'bridge' : type === 'culvert' || type === 'arch' ? 'culvert' : null;
    if (!kind) return drop('unknown structure type');
    const assessed = assessmentDate(p.ASSESSMENTDate);
    // The screen is a culvert measure. A bridge with no screen result carries no rating (the engine reads an
    // assessed bridge as passing); a culvert or arch with none is 'unknown', never assumed open.
    const screened = AOP_SCREEN[String(p.AOPCOURSESCREEN ?? '').trim().toLowerCase()];
    const rating = screened ?? (kind === 'bridge' ? null : 'unknown');
    return {type: 'Feature', geometry: f.geometry, properties: {
      dfm_id: `vt-${sid}`, sga_id: clean(p.SgaID) || null, struct_num: clean(p.STRUCT_NUM) || null, kind, structure_type: clean(p.STRUCTURETYPE),
      ...(rating ? {passage_rating: rating} : {}), aop_coarse_screen: clean(p.AOPCOURSESCREEN) || null,
      ...(assessed ? {assessed_on: assessed} : {}),
      stream_name: clean(p.STREAMNAME) || null, road_name: clean(p.GISROADNAME) || null, source,
    }};
  });
}

/** MMYYYY (the transportation inspection month) as YYYY-MM, or null. */
export function inspectionMonth(v) {
  const m = typeof v === 'string' ? v.trim().match(/^(\d{2})(\d{4})$/) : null;
  if (!m || +m[1] < 1 || +m[1] > 12 || +m[2] < 1990 || +m[2] > 2100) return null;
  return `${m[2]}-${m[1]}`;
}

/** VT7: transportation bridges and large culverts. */
export function mapTransportStructures(features, source) {
  return collect(features, (f, drop) => {
    const p = f.properties ?? {};
    if (!f.geometry || f.geometry.type !== 'Point') return drop('no point geometry');
    const num = clean(p.BID01_BrNum);
    if (!num) return drop('no id');
    const design = String(p.N43B_TypofDesignConstMain ?? '').trim();
    if (!design) return drop('no design type');
    const kind = /^19\b/.test(design) ? 'culvert' : 'bridge';
    const inspected = inspectionMonth(p.N90_InspDateMMyyyy);
    return {type: 'Feature', geometry: f.geometry, properties: {
      dfm_id: `vt-${num}`, struct_num: num, kind, structure_type: clean(p.A800_BrTyp) || design,
      ...(kind === 'culvert' ? {passage_rating: 'unknown'} : {}), ...(inspected ? {assessed_on: inspected} : {}), source,
    }};
  });
}

/** VT7: small culverts (under 6 feet). Lines become their midpoint; retired culverts are left out. */
export function mapSmallCulverts(features, source) {
  return collect(features, (f, drop) => {
    const p = f.properties ?? {};
    if (!hasLine(f)) return drop('no line geometry');
    if (p.PID == null) return drop('no id');
    if (p.RETIRE_DATE != null) return drop('retired');
    const line = f.geometry.type === 'LineString' ? f.geometry.coordinates : f.geometry.coordinates[0];
    const [a, b] = [line[0], line[line.length - 1]];
    const inspected = assessmentDate(p.INSPECTION_DATE);
    return {type: 'Feature', geometry: {type: 'Point', coordinates: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]}, properties: {
      dfm_id: `sci-${p.PID}`, pid: p.PID, kind: 'culvert', structure_type: clean(p.MATERIAL) || 'small culvert', passage_rating: 'unknown',
      ...(inspected ? {assessed_on: inspected} : {}), source,
    }};
  });
}

/** VT8: one record per structure. Lists are given assessed inventory first. */
export function mergeStructures(lists) {
  const byId = new Map();
  let merged = 0;
  for (const list of lists) for (const f of list) {
    const k = f.properties.dfm_id, had = byId.get(k);
    if (!had) { byId.set(k, f); continue; }
    merged++;
    const a = had.properties, b = f.properties;
    const later = [a.assessed_on, b.assessed_on].filter(Boolean).sort().pop();
    byId.set(k, {...had, properties: {...a, ...(later ? {assessed_on: later} : {}), source: a.source === b.source ? a.source : `${a.source}; ${b.source}`}});
  }
  return {features: [...byId.values()].sort((x, y) => (x.properties.dfm_id < y.properties.dfm_id ? -1 : 1)), merged};
}

/** VT6: the source line recorded on a layer. */
export const sourceLine = (layer, fetchedOn) => `${layer.publisher}, ${layer.title}, fetched ${fetchedOn} from ${layer.url}`;
