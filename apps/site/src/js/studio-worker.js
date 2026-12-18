// Design Studio worker: runs the bundled dfm-core engine on the fictional watershed, off the
// main thread. Every pass/fail, link, weak point, route and area comes from dfm-core through
// system-engine.js; nothing here recomputes it. Nothing leaves the browser.
import * as engine from '../vendor/dfm-engine.js';
import {runDesign, runNetwork, runClimate, runFrontier, runCommitments, runShares, widthSweep} from './system-engine.js';
import {readPackage, planOf, applyPlan, runOwn, receiptFor, draftsByDefault, parseAsciiGrid, fictionalHills, elevationLandscape} from './own-engine.js';
import {EXAMPLES} from '../vendor/dfm-examples.js';

const {fixture} = engine;
const SOURCE = {title: 'Fictional watershed from the dfm-core test fixtures', notes: 'Not a real place. For learning the method only.'};
const HILLS = 'elevation-hills';
let own = null; // a landscape opened on the Open page: {read, key, input, result}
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
    if (type === 'own-examples') { post({type: 'own-examples', examples: [...EXAMPLES.map(e => ({id: e.id, name: e.package.name, about: e.about})), {id: HILLS, name: 'Fictional hills, from elevation alone', about: 'A fictional elevation grid with nothing mapped on it: the engine finds the streams, ridges and saddle links itself.'}]}); return; }
    const loaded = (read, extra = {}) => post({type: 'own-loaded', status: 'ok', name: read.name, generator: read.generator, created: read.created, counts: read.counts, plan: planOf(read.input), drafts: draftsByDefault(read.input),
      layers: Object.fromEntries(Object.keys(read.counts).map(k => [k, read.input[k] ?? []])), params: read.input.params, elevation: read.elevation ?? null, ...extra});
    if (type === 'own-elevation') {
      // An elevation grid (the file's text, the fictional example, or the grid already read with new settings): the engine finds the lines.
      let grid = own?.grid, coarsened = own?.coarsened ?? 1;
      if (data.text != null || data.example) {
        const parsed = data.example === HILLS ? {status: 'ok', grid: fictionalHills(), coarsened: 1} : parseAsciiGrid(data.text);
        if (parsed.status !== 'ok') { own = null; post({type: 'own-loaded', status: parsed.status, reasons: parsed.reasons}); return; }
        ({grid, coarsened} = parsed);
      }
      if (!grid) { post({type: 'error', message: 'No elevation grid is open.'}); return; }
      const read = elevationLandscape(grid, data.options, engine, data.example === HILLS || own?.hills ? 'Fictional hills, from elevation alone' : 'Landscape from elevation');
      if (read.status !== 'ok') { own = null; post({type: 'own-loaded', status: read.status, reasons: read.reasons}); return; }
      own = {read, grid, coarsened, hills: data.example === HILLS || (data.text == null && own?.hills)};
      if (!data.quiet) loaded(read, {coarsened, keepPlan: data.text == null && !data.example});
      return;
    }
    if (type === 'own-load') {
      // The file's text, or the ID of a bundled example. Read once; later runs apply the page's choices to it.
      const example = EXAMPLES.find(e => e.id === data.example);
      const read = readPackage(example ? JSON.stringify(example.package) : data.text, engine);
      own = read.status === 'ok' ? {read} : null;
      if (data.quiet) return; // reloaded after a restart: the page already has it
      if (read.status === 'ok') loaded(read); else post({type: 'own-loaded', status: read.status, reasons: read.reasons});
      return;
    }
    if (type === 'own-run') {
      if (!own) { post({type: 'error', message: 'No landscape is open.'}); return; }
      if (own.key !== key) {
        const started = performance.now();
        const input = applyPlan(own.read.input, data.plan);
        const r = runOwn(input, engine, {...(typeof data.plan?.draft === 'boolean' ? {draft: data.plan.draft} : {}), onDraft: d => post({type: 'own-draft', status: d.status, reasons: d.reasons, warnings: d.warnings, features: d.features})});
        if (!r.result) { own = {read: own.read, grid: own.grid, coarsened: own.coarsened, hills: own.hills}; post({type: 'done'}); return; }
        const pkg = engine.toLandscapePackage(r.input, {name: own.read.name, generator: 'dendriticforest.com Open your own landscape', sources: own.read.sources});
        Object.assign(own, {key, input: r.input, result: r.result});
        post({type: 'own-check', result: r.result, drafted: r.drafted, receipt: receiptFor(r.input, r.result, engine, r.drafted ? {spineEngine: r.draft.engine} : {}), pkg: JSON.stringify(pkg, null, 1), ms: Math.round(performance.now() - started)});
      }
      for (const w of want) {
        if (w === 'network') post({type: 'network', network: runNetwork(own.input, engine)});
        if (w === 'climate') post({type: 'climate', climate: runClimate(own.input, own.result, engine)});
        if (w === 'frontier') post({type: 'frontier', frontier: runFrontier(own.input, engine)});
        if (w === 'commitments') post({type: 'commitments', commitments: runCommitments(own.input, engine)});
        if (w === 'shares') post({type: 'shares', shares: runShares(own.input, engine)});
      }
      post({type: 'done'});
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
      const receipt = receiptFor(input, result, engine, {spineEngine: spine.engine});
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
