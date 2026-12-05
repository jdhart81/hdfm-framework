// One call from a bounding box to the layers and crossings the engine reads.
//
//   LD1 The result holds streams, roads, structures and crossings, each as GeoJSON, plus a
//       sources record (publisher, title, URL, fetch date, counts in and out, what was dropped).
//   LD2 Crossings come from dfm-core's crossingsFromInventory, unchanged: this package adds no
//       rule of its own about passage.
//   LD3 Nothing is written and nothing is kept: the caller decides where files go. Layers for
//       someone's land stay out of this repository.
import {crossingsFromInventory} from '../../dfm-core/src/index.mjs';
import {fetchLayer} from './arcgis.mjs';
import {VERMONT, STRUCTURE_LAYERS, mapStreams, mapRoads, mapStructures, mapTransportStructures, mapSmallCulverts, mergeStructures, sourceLine} from './vermont.mjs';

const MAPPERS = {structures: mapStructures, transportStructures: mapTransportStructures, smallCulverts: mapSmallCulverts};

export async function loadVermont({bbox, fetch: fetchFn = globalThis.fetch, today = new Date().toISOString().slice(0, 10), matchM, unmatched}) {
  const raw = {}, mapped = {};
  for (const key of ['streams', 'roads', ...STRUCTURE_LAYERS]) raw[key] = await fetchLayer({url: VERMONT[key].url, bbox, key: VERMONT[key].key, fields: VERMONT[key].fields, fetch: fetchFn});
  mapped.streams = mapStreams(raw.streams);
  mapped.roads = mapRoads(raw.roads);
  for (const key of STRUCTURE_LAYERS) mapped[key] = MAPPERS[key](raw[key], sourceLine(VERMONT[key], today));
  const structures = mergeStructures(STRUCTURE_LAYERS.map(k => mapped[k].features));      // VT8: assessed inventory first
  const sources = Object.fromEntries(Object.entries(mapped).map(([k, m]) => [k, {
    publisher: VERMONT[k].publisher, title: VERMONT[k].title, url: VERMONT[k].url, fetched_on: today, bbox,
    received: raw[k].length, kept: m.features.length, dropped: m.dropped, source: sourceLine(VERMONT[k], today),
  }]));
  sources.structuresMerged = {kept: structures.features.length, sameStructureInTwoInventories: structures.merged};
  const params = {...(matchM != null ? {matchM} : {}), ...(unmatched != null ? {unmatched} : {})};
  const {streams, roads} = mapped;
  const crossings = streams.features.length && roads.features.length
    ? crossingsFromInventory({streams: streams.features, roads: roads.features, structures: structures.features, params})
    : {status: 'incomplete', reasons: ['No streams or no roads in the box.'], warnings: [], crossings: [], summary: null};
  return {streams: streams.features, roads: roads.features, structures: structures.features, crossings, sources};
}
