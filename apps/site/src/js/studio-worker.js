// Design Studio worker: runs the bundled dfm-core engine on the fictional watershed, off the
// main thread. Every pass/fail, link, weak point, route and area comes from dfm-core through
// system-engine.js; nothing here recomputes it. Nothing leaves the browser.
import * as engine from '../vendor/dfm-engine.js';
import {runDesign, runNetwork, runClimate, runFrontier, runCommitments, widthSweep} from './system-engine.js';

const {fixture} = engine;
const SOURCE = {title: 'Fictional watershed from the dfm-core test fixtures', notes: 'Not a real place. For learning the method only.'};
/** Which params entry records the source of which parameter. */
const SOURCE_KEY = {minWidthM: 'minWidthSource', spineWidthByOrderM: 'spineWidthSource', connectorWidthM: 'connectorWidthSource', oldGrowthAgeYears: 'oldGrowthAgeSource', climateWarmingC: 'climateSource'};
let held = null; // the last checked design, so a later analysis does not repeat the check

self.onmessage = ({data}) => {
  const {seq, type, design, key, want = []} = data;
  const post = m => self.postMessage({seq, key, ...m});
  try {
    if (type === 'init') {
      const base = fixture.watershed({crossingE: 'verified', treatments: []});
      post({type: 'init', engine: engine.ENGINE_VERSION, spineEngine: engine.SPINE_VERSION, bundledFrom: engine.BUNDLED_FROM, ages: fixture.AGES, oldGrowthAge: base.params.oldGrowthAgeYears,
        layers: {streams: base.streams, connectors: base.connectors, coreAreas: base.coreAreas, parcels: base.parcels, roads: base.roads}});
      return;
    }
    if (type === 'sweep') { post({type: 'sweep', sweep: widthSweep(design, engine)}); return; }
    if (held?.key !== key) {
      const started = performance.now();
      const {spine, input, result} = runDesign(design, engine, (s, i) => post({type: 'spine', status: s.status, reasons: s.reasons, features: s.features, crossings: i.crossings}));
      if (spine.status !== 'ok') { held = null; post({type: 'done'}); return; }
      const pkg = engine.toLandscapePackage(input, {
        name: 'Design Studio plan on a fictional watershed', generator: 'dendriticforest.com Design Studio',
        sources: Object.fromEntries(['parcels', 'coreAreas', 'retained', 'roads', 'crossings', 'treatments', 'streams', 'connectors'].map(k => [k, SOURCE])),
      });
      held = {key, input, result};
      // The receipt: everything needed to run this check again and get the same answer (S3).
      const receipt = {
        engine: result.engine, spineEngine: spine.engine, bundledFrom: engine.BUNDLED_FROM, inputChecksum: result.inputChecksum, schema: pkg.schema ?? engine.SCHEMA_VERSION,
        parameters: [...Object.entries(input.params).filter(([k]) => !/Source$/.test(k)).map(([k, v]) => ({name: k, value: v, source: input.params[SOURCE_KEY[k]] ?? null})),
          {name: 'core temp_c', value: 'one per core area', source: input.params.coreTempSource ?? null}],
      };
      post({type: 'check', result, receipt, pkg: JSON.stringify(pkg, null, 1), ms: Math.round(performance.now() - started)});
    }
    for (const w of want) {
      if (w === 'commitments') post({type: 'commitments', commitments: runCommitments(held.input, engine)});
      if (w === 'frontier') post({type: 'frontier', frontier: runFrontier(held.input, engine)});
      if (w === 'climate') post({type: 'climate', climate: runClimate(held.input, held.result, engine)});
      if (w === 'network') post({type: 'network', network: runNetwork(held.input, engine)});
    }
    post({type: 'done'});
  } catch (e) {
    post({type: 'error', message: e.message});
  }
};
