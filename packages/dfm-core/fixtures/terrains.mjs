// Fictional landscapes on five kinds of ground the watershed and the prairie do not cover, for the
// terrain tests (test/terrains.test.mjs). Local meters, placed at the equator like
// fixtures/woodlot.mjs so none can be mistaken for a real place. North is up. Each is small, so
// every engine function runs on it in a second or two.
//
//   plateau   Dry karst plateau: no surface stream at all. A ridge, an escarpment and a dry
//             valley join three cores in a loop.
//   mountain  One steep valley. A stream climbs from a warm valley-floor core; a slope link runs
//             on up to a cold alpine core, and a contour link reaches a core on the mid slope.
//   coast     Sea to the south. A shoreline link joins two coastal cores across a tidal inlet
//             (open water, 40 m wide); a dune link runs inland to a third.
//   delta     A river splits into two distributaries that rejoin: the streams themselves make a
//             loop. Levee links reach a core on each bank.
//   lakes     Glaciated lake country. A lake lies between two cores, with an island core in it;
//             a moraine and a terrace carry the spine round the lake.

import {pt, rect} from './woodlot.mjs';

export const AS_OF = 2026;
const feature = (geometry, properties) => ({type: 'Feature', geometry, properties});
const line = (coords, properties) => feature({type: 'LineString', coordinates: coords.map(([x, y]) => pt(x, y))}, properties);
const box = (x0, y0, x1, y1, properties) => feature(rect(x0, y0, x1, y1), properties);
const core = (id, x, y, temp, cls = 'old-growth-candidate', size = 150) => box(x - size, y - size, x + size, y + size, {dfm_id: id, core_class: cls, temp_c: temp, stand_age: 120});
const link = (id, kind, coords) => line(coords, {dfm_id: id, kind});
const stream = (id, order, coords) => line(coords, {dfm_id: id, stream_order: order});
const params = (extra = {}) => ({
  minWidthM: 60, minWidthSource: 'Fixture value for tests', roadWidthM: 8,
  spineWidthByOrderM: {1: 80, 2: 100, 3: 120}, spineWidthSource: 'Fixture widths by stream order',
  connectorWidthM: 80, connectorWidthSource: 'Fixture link width',
  ageAsOfYear: AS_OF, oldGrowthAgeYears: 150, oldGrowthAgeSource: 'Fixture threshold',
  coreTempSource: 'Fixture temperatures', climateWarmingC: 2, climateSource: 'Fixture warming target',
  ...extra,
});
const empty = {retained: [], roads: [], water: [], crossings: [], treatments: []};
/** Two holdings split at x: the west one has consent. */
const halves = (x, [x0, y0, x1, y1]) => [
  box(x0, y0, x, y1, {dfm_id: 'holding-west', consent: 'covered', consent_ref: 'fixture-west', consent_year: 2025}),
  box(x, y0, x1, y1, {dfm_id: 'holding-east', consent: 'none'}),
];

export const TERRAINS = {
  plateau: () => ({
    ...empty,
    streams: [],
    connectors: [
      link('rim', 'ridge', [[150, 300], [1000, 380], [1850, 300]]),
      link('scarp', 'escarpment', [[1850, 300], [1700, 1000], [1000, 1700]]),
      link('dry-valley', 'valley', [[1000, 1700], [400, 1000], [150, 300]]),
    ],
    coreAreas: [core('core-w', 150, 300, 11.0), core('core-e', 1850, 300, 11.2, 'reserve'), core('core-n', 1000, 1700, 10.8)],
    parcels: halves(1000, [-100, 0, 2100, 2000]),
    params: params(),
  }),
  mountain: () => ({
    ...empty,
    streams: [stream('brook', 1, [[1000, 1100], [1000, 700]]), stream('river', 2, [[1000, 700], [1000, 150]])],
    connectors: [
      link('headwall', 'slope', [[1000, 1100], [1000, 1850]]),
      link('bench', 'contour', [[1000, 1100], [1800, 1100]]),
    ],
    // Valley floor warm, mid slope cooler, alpine cold: about 6.5 °C per 1,000 m of climb.
    coreAreas: [core('valley-floor', 1000, 150, 12.0, 'riparian-core'), core('mid-slope', 1800, 1100, 8.5), core('alpine', 1000, 1850, 4.5, 'reserve')],
    parcels: halves(1400, [0, 0, 2000, 2000]),
    params: params(),
  }),
  coast: ({gap = 60} = {}) => ({
    ...empty,
    streams: [],
    connectors: [
      link('strand', 'shoreline', [[150, 500], [1850, 500]]),
      link('dune-ridge', 'dune', [[500, 500], [500, 1700]]),
    ],
    coreAreas: [core('cove-w', 150, 500, 10.0), core('head-e', 1850, 500, 10.1, 'reserve'), core('back-dune', 500, 1700, 9.9)],
    // The sea, and a tidal inlet 40 m wide that cuts the shoreline between the dune ridge and the east head.
    water: [box(-100, -300, 2100, 340, {dfm_id: 'sea'}), box(1180, 300, 1220, 900, {dfm_id: 'inlet'})],
    parcels: halves(1000, [-100, 340, 2100, 2000]),
    params: params(gap ? {gapCrossingM: gap, gapCrossingSource: 'Fixture value for tests: an open-water gap the planned-for species cross'} : {}),
  }),
  delta: () => ({
    ...empty,
    // The river splits at (1000, 1300) and its two channels rejoin at (1000, 500): a loop of streams.
    streams: [
      stream('river', 3, [[1000, 1900], [1000, 1300]]),
      stream('west-channel', 2, [[1000, 1300], [600, 900], [1000, 500]]),
      stream('east-channel', 2, [[1000, 1300], [1400, 900], [1000, 500]]),
      stream('mouth', 3, [[1000, 500], [1000, 150]]),
    ],
    connectors: [link('west-levee', 'levee', [[600, 900], [150, 900]]), link('east-levee', 'levee', [[1400, 900], [1850, 900]])],
    coreAreas: [core('upriver', 1000, 1900, 10.4), core('marsh', 1000, 150, 10.0, 'riparian-core'), core('west-bank', 150, 900, 10.2), core('east-bank', 1850, 900, 10.3, 'reserve')],
    parcels: halves(1000, [-100, 0, 2100, 2100]),
    params: params({disturbanceWidthM: 140}),
  }),
  lakes: () => ({
    ...empty,
    streams: [],
    connectors: [
      link('north-moraine', 'moraine', [[150, 1000], [400, 1700], [1600, 1700], [1850, 1000]]),
      link('south-terrace', 'terrace', [[150, 1000], [400, 300], [1600, 300], [1850, 1000]]),
    ],
    // The island core sits in the lake, 350 m of open water from either shore: nothing reaches it.
    coreAreas: [core('west-shore', 150, 1000, 9.0), core('east-shore', 1850, 1000, 9.1, 'reserve'), core('island', 1000, 1000, 8.8, 'old-growth-candidate', 100)],
    water: [feature({type: 'Polygon', coordinates: [[pt(550, 550), pt(1450, 550), pt(1450, 1450), pt(550, 1450), pt(550, 550)], [pt(900, 900), pt(900, 1100), pt(1100, 1100), pt(1100, 900), pt(900, 900)]]}, {dfm_id: 'lake'})],
    parcels: halves(1000, [-100, 0, 2100, 2000]),
    params: params(),
  }),
};
export const TERRAIN_NAMES = Object.keys(TERRAINS);
