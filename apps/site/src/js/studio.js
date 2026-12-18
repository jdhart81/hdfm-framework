// Design Studio: draw the fictional watershed, let a person lay out a spine, stress it, sign up
// woodlots and plan a harvest, and show what the dfm-core engine says at each step. The worker
// runs the engine (system-engine.js); this file draws. Reach, interior and the block comparison
// are studio geometry (reach.js), labelled as such on the page.
import {UNITS, MODES, MODE_LABEL, PRESETS} from './studio-units.js';
import {measure, blockOf, toDrawing, WIDTH, HEIGHT, M_PER_UNIT} from './reach.js';
import {DEFAULT_DESIGN, DEFAULT_TERM, WOODLOTS, TERMS} from './system-engine.js';
import {lineGraph, pathBetween} from './route-lines.js';
import {encodeDesign, decodeDesign} from './share.js';

const SVG = 'http://www.w3.org/2000/svg';
const $ = id => document.getElementById(id);
const el = (name, attrs = {}, text) => { const n = document.createElementNS(SVG, name); for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v); if (text != null) n.textContent = text; return n; };
const html = (name, cls, text) => { const n = document.createElement(name); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };
const pct = n => `${Math.round(n * 100)}%`;
const r1 = n => Math.round(n * 10) / 10;
const xy = c => { const [x, y] = toDrawing(c); return `${r1(x)} ${r1(y)}`; };
const pathOf = rings => rings.map(ring => 'M' + ring.map(xy).join('L') + 'Z').join('');
const polyPath = g => (g.type === 'Polygon' ? pathOf(g.coordinates) : g.coordinates.map(pathOf).join(''));
const linePath = coords => 'M' + coords.map(xy).join('L');
const centre = f => { const p = f.geometry.coordinates[0].map(toDrawing); return [p.reduce((s, q) => s + q[0], 0) / p.length, p.reduce((s, q) => s + q[1], 0) / p.length]; };
const coreName = id => id.replace('core-', 'core ').toUpperCase();
const lotName = id => id.replace('woodlot-', 'Woodlot ');
const COMPASS = {N: 'north', NE: 'northeast', E: 'east', SE: 'southeast', S: 'south', SW: 'southwest', W: 'west', NW: 'northwest'};
const TABS = ['design', 'test', 'commit', 'harvest'];
const WANT = {design: [], test: ['climate', 'network'], commit: ['frontier', 'commitments'], harvest: []};
const STAGE = {climate: 'Tracing each core\'s route to cooler ground.', network: 'Testing every stretch for a single point of failure.', frontier: 'Working out which neighbor to invite next.', commitments: 'Reading what each commitment holds, and for how long.'};

const app = $('studio-app');
const state = {...structuredClone(DEFAULT_DESIGN), reachM: 100, years: 0, tab: 'design', units: Object.fromEntries(UNITS.map(u => [u.id, 'off']))};
const ha = m2 => Math.round(m2 / 10000);
const termOf = id => TERMS.find(t => t.id === id) ?? TERMS[0];
/** What each joined woodlot has signed, in woodlot order; a woodlot that has not joined has no entry. */
const commitOf = () => Object.fromEntries(state.joined.map(id => [id, termOf(state.commit[id]).id]));
const design = () => ({minWidthM: state.minWidthM, scale: state.scale, links: state.links, crossingE: state.crossingE, joined: state.joined, commit: commitOf(), warmingC: state.warmingC, units: UNITS.filter(u => state.units[u.id] !== 'off').map(u => ({id: u.id, mode: state.units[u.id]}))});
const keyOf = d => JSON.stringify(d);
// A shared link carries a design in the address. Anything in it that is not a known setting is dropped.
const shared = decodeDesign(location.hash, {units: UNITS.map(u => u.id), modes: MODES, lots: WOODLOTS, terms: TERMS.map(t => t.id), tabs: TABS});
if (shared) Object.assign(state, shared);
let base = null, spine = null, seq = 0, busy = false, pkgUrl = null, resultUrl = null, worker = null;
let got = {key: null}; // results for the current design: check, network, climate, frontier

function spawn() {
  worker = new Worker('/js/studio-worker.js', {type: 'module'});
  worker.onerror = () => fail('The engine could not start in this browser. The mapping workspace runs the same check on your own machine.');
  worker.onmessage = ({data}) => {
    if (data.type === 'init') { if (!base) { base = data; drawBase(); $('studio-engine').textContent = `${data.engine} and ${data.spineEngine}, bundled from ${data.bundledFrom}`; run(); } return; }
    if (data.type === 'error') { busy = false; fail(`The engine stopped: ${data.message}`); return; }
    if (data.type === 'sweep') { busy = false; showSweep(data.sweep); app.classList.remove('checking'); stage(''); run(); return; }
    if (data.key !== got.key) return;
    if (data.type === 'spine') { spine = data; drawSpine(); drawReach(); showGeometry(); if (data.status !== 'ok') showIncomplete(data.reasons); else stage('Checking every link between core areas.'); }
    else if (data.type === 'check') { got.check = data; showCheck(); const rest = WANT[state.tab].filter(w => !got[w]); stage(rest.length ? STAGE[rest[0]] : ''); }
    else if (data.type === 'done') { busy = false; app.classList.remove('checking'); stage(''); }
    else { got[data.type] = data[data.type]; ({network: showNetwork, climate: showClimate, frontier: showFrontier, commitments: showCommitments})[data.type](); const rest = WANT[state.tab].filter(w => !got[w]); if (rest.length) stage(STAGE[rest[0]]); }
  };
  worker.postMessage({type: 'init', seq: 0});
}
spawn();

/** Ask the engine for whatever the current design and step still need. A newer design replaces a run in flight. */
function run() {
  if (!base) return;
  const d = design(), key = keyOf(d);
  if (key !== got.key) { got = {key}; clearAnalyses(); }
  const want = WANT[state.tab].filter(w => !got[w]);
  if (got.check && !want.length) return;
  if (busy) { worker.terminate(); spawn(); }
  busy = true;
  app.classList.add('checking');
  if (!got.check) { $('studio-status').className = 'status working'; $('studio-status-word').textContent = 'Checking'; $('studio-status-note').textContent = 'The engine is testing every link between core areas.'; }
  stage(got.check ? STAGE[want[0]] : 'Drafting the spine along the streams.');
  worker.postMessage({type: 'run', seq: ++seq, key, design: d, want});
}
const stage = text => { $('studio-stage').textContent = text; };
function fail(message) { app.classList.remove('checking'); $('studio-status').className = 'status incomplete'; $('studio-status-word').textContent = 'Not run'; $('studio-status-note').textContent = message; }

// ---- Map ----
const layer = {};
function drawBase() {
  const svg = $('studio-svg');
  svg.replaceChildren();
  svg.append(el('rect', {class: 'ground', width: WIDTH, height: HEIGHT}));
  for (const name of ['parcels', 'reach', 'spine', 'wash', 'cores', 'streams', 'roads', 'crossings', 'loss', 'routes', 'weak', 'units', 'labels']) svg.append(layer[name] = el('g', {class: `l-${name}`}));
  for (const f of base.layers.parcels) {
    const id = f.properties.dfm_id, g = el('g', {class: 'lot', tabindex: -1, role: 'button', 'data-lot': id});
    g.append(el('title', {}, ''), el('path', {d: polyPath(f.geometry)}));
    g.addEventListener('click', () => toggleLot(id));
    g.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggleLot(id); } });
    layer.parcels.append(g);
  }
  for (const f of base.layers.streams) layer.streams.append(el('path', {d: linePath(f.geometry.coordinates), class: `o${f.properties.stream_order}`}));
  for (const f of base.layers.roads) layer.roads.append(el('path', {d: linePath(f.geometry.coordinates), class: 'road'}), el('path', {d: linePath(f.geometry.coordinates), class: 'road-edge'}));
  for (const f of base.layers.coreAreas) {
    layer.cores.append(el('path', {d: polyPath(f.geometry), 'data-core': f.properties.dfm_id}));
    const pts = f.geometry.coordinates[0].map(toDrawing), [cx, cy] = centre(f), top = Math.min(...pts.map(p => p[1]));
    layer.labels.append(el('text', {x: r1(cx), y: r1(top > 20 ? top - 6 : cy + 4), 'text-anchor': 'middle'}, coreName(f.properties.dfm_id)));
  }
  layer.labels.append(el('text', {x: 12, y: 306, class: 'quiet'}, 'town road'));
  for (const u of UNITS) {
    const g = el('g', {class: 'unit', tabindex: -1, role: 'button', 'data-unit': u.id});
    g.append(el('title', {}, ''), el('path', {d: 'M' + u.ring.map(p => p.join(' ')).join('L') + 'Z'}));
    const cx = u.ring.reduce((s, p) => s + p[0], 0) / u.ring.length, cy = u.ring.reduce((s, p) => s + p[1], 0) / u.ring.length;
    g.append(el('text', {x: r1(cx), y: r1(cy + 4), 'text-anchor': 'middle'}, String(UNITS.indexOf(u) + 1)));
    g.addEventListener('click', () => cycle(u.id));
    g.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); cycle(u.id); } });
    layer.units.append(g);
  }
  drawUnits(); drawLots(); setTab(state.tab);
}
function drawSpine() {
  layer.spine.replaceChildren(); layer.crossings.replaceChildren();
  for (const f of spine.features ?? []) {
    const age = base.ages[f.properties.source_id] + state.years;
    layer.spine.append(el('path', {d: polyPath(f.geometry), class: age >= base.oldGrowthAge ? 'old' : age >= base.oldGrowthAge * 0.6 ? 'mature' : 'young'}));
  }
  for (const f of spine.crossings ?? []) { const [x, y] = toDrawing(f.geometry.coordinates); layer.crossings.append(el('circle', {cx: r1(x), cy: r1(y), r: 6, class: f.properties.passage})); }
}
/** Lines and cores as reach.js shapes, at the widths the engine used. */
function shapes() {
  if (!spine?.features?.length) return [];
  const width = {}; for (const f of spine.features) width[f.properties.source_id] = f.properties.width_m / M_PER_UNIT;
  return [
    ...[...base.layers.streams, ...base.layers.connectors].filter(f => width[f.properties.dfm_id]).map(f => ({line: f.geometry.coordinates.map(toDrawing), width: width[f.properties.dfm_id]})),
    ...base.layers.coreAreas.map(f => ({ring: f.geometry.coordinates[0].slice(0, -1).map(toDrawing)})),
  ];
}
function drawReach() {
  layer.reach.replaceChildren();
  const grow = state.reachM / M_PER_UNIT;
  for (const s of shapes()) layer.reach.append(s.line
    ? el('path', {d: 'M' + s.line.map(p => `${r1(p[0])} ${r1(p[1])}`).join('L'), 'stroke-width': r1(s.width + 2 * grow), class: 'line'})
    : el('path', {d: 'M' + s.ring.map(p => `${r1(p[0])} ${r1(p[1])}`).join('L') + 'Z', 'stroke-width': r1(2 * grow)}));
}
function drawUnits() {
  for (const g of layer.units.children) {
    const u = UNITS.find(x => x.id === g.dataset.unit), mode = state.units[u.id];
    g.setAttribute('class', `unit ${mode}`);
    g.setAttribute('aria-label', `${u.name}: ${MODE_LABEL[mode]}. ${u.where}. Press to change.`);
    g.firstChild.textContent = `${u.name}: ${MODE_LABEL[mode]}`;
  }
  const list = $('studio-units');
  list.replaceChildren();
  UNITS.forEach((u, i) => {
    const li = html('li'), b = html('button', `unit-button ${state.units[u.id]}`);
    b.type = 'button';
    b.append(html('span', 'unit-number', String(i + 1)), html('span', 'unit-name', u.name), html('span', 'unit-mode', MODE_LABEL[state.units[u.id]]), html('span', 'unit-where', u.where));
    b.addEventListener('click', () => cycle(u.id));
    li.append(b); list.append(li);
  });
}
function drawLots() {
  for (const g of layer.parcels.children) {
    const id = g.dataset.lot, joined = state.joined.includes(id), term = termOf(state.commit[id]);
    const says = !joined ? 'not joined' : term.record ? `committed: ${term.label.toLowerCase()}` : 'agreed, nothing signed';
    g.setAttribute('class', `lot${joined ? (term.record ? ' joined' : ' joined agreed') : ''}`);
    g.setAttribute('aria-label', `${lotName(id)}: ${says}. Press to change.`);
    g.firstChild.textContent = `${lotName(id)}: ${says}`;
  }
  drawCommitList();
}
/** One row per joined woodlot: what it has signed. */
function drawCommitList() {
  const ul = $('c-commit-list');
  ul.replaceChildren();
  for (const id of state.joined) {
    const li = html('li'), label = html('label', '', lotName(id)), select = html('select');
    select.id = `c-commit-${id}`; label.htmlFor = select.id;
    for (const t of TERMS) { const o = html('option', '', t.label); o.value = t.id; o.selected = t.id === termOf(state.commit[id]).id; select.append(o); }
    select.addEventListener('change', () => { state.commit = {...state.commit, [id]: select.value}; drawLots(); run(); $(select.id)?.focus(); });
    li.append(label, select); ul.append(li);
  }
  $('c-commit-empty').hidden = state.joined.length > 0;
}
function setJoined(lots, commit) {
  state.joined = [...lots].sort();
  state.commit = Object.fromEntries(state.joined.map(id => [id, commit?.[id] ?? state.commit[id] ?? DEFAULT_TERM]));
  drawLots(); run();
}
function cycle(id) { if (state.tab !== 'harvest') return; state.units[id] = MODES[(MODES.indexOf(state.units[id]) + 1) % MODES.length]; drawUnits(); run(); }
function toggleLot(id) { if (state.tab !== 'commit') return; setJoined(state.joined.includes(id) ? state.joined.filter(x => x !== id) : [...state.joined, id]); }

// ---- Steps ----
function setTab(tab) {
  state.tab = tab; app.dataset.tab = tab;
  for (const t of TABS) {
    const on = t === tab, b = $(`tab-${t}`);
    b.setAttribute('aria-selected', String(on)); b.tabIndex = on ? 0 : -1;
    $(`panel-${t}`).hidden = !on;
  }
  // Stands are buttons on the harvest step, woodlots on the woodlots step; elsewhere the map is a picture.
  if (layer.units) for (const g of layer.units.children) g.tabIndex = tab === 'harvest' ? 0 : -1;
  if (layer.parcels) for (const g of layer.parcels.children) g.tabIndex = tab === 'commit' ? 0 : -1;
  run();
}
TABS.forEach((t, i) => {
  $(`tab-${t}`).addEventListener('click', () => setTab(t));
  $(`tab-${t}`).addEventListener('keydown', e => {
    const step = {ArrowRight: 1, ArrowLeft: -1}[e.key];
    if (!step) return;
    const next = TABS[(i + step + TABS.length) % TABS.length];
    setTab(next); $(`tab-${next}`).focus();
  });
});

// ---- Results ----
function clearAnalyses() {
  for (const id of ['m-weak', 'm-robust', 'm-climate', 'm-committed', 'm-held', 'm-next', 'm-term', 'm-signed', 'm-ends']) $(id).textContent = '–';
  for (const id of ['m-robust-note', 'm-climate-note', 'm-committed-note', 'm-held-note', 'm-next-note', 'm-term-note', 'm-signed-note', 'm-ends-note']) $(id).textContent = '';
  $('m-timeline').replaceChildren();
  $('m-weak-note').textContent = 'Searching for places where one disturbance separates core areas.';
  $('m-sweep-box').hidden = true;
  for (const name of ['routes', 'weak', 'wash']) layer[name]?.replaceChildren();
  for (const g of layer.parcels?.children ?? []) g.classList.remove('next');
  for (const p of layer.cores?.children ?? []) p.removeAttribute('class');
}
function showGeometry() {
  const s = shapes();
  if (!s.length) return;
  const m = measure(s, {reachM: state.reachM}), block = measure(blockOf(m.retainedShare), {reachM: state.reachM});
  $('m-reach').textContent = pct(m.reachShare);
  $('m-reach-block').textContent = pct(block.reachShare);
  $('m-interior').textContent = pct(m.interiorShare);
  $('m-interior-block').textContent = pct(block.interiorShare);
  $('m-distance').textContent = `${Math.round(m.meanDistanceM)} m`;
  for (const n of document.querySelectorAll('.reach-m')) n.textContent = state.reachM;
  state.reachShare = m.reachShare;
}
function list(node, items, limit = 6) {
  node.replaceChildren();
  for (const t of items.slice(0, limit)) node.append(html('li', '', t));
  if (items.length > limit) node.append(html('li', 'more', `and ${items.length - limit} more`));
  node.hidden = !items.length;
}
function showIncomplete(reasons) {
  $('studio-status').className = 'status incomplete';
  $('studio-status-word').textContent = 'Incomplete';
  $('studio-status-note').textContent = 'The engine could not draft this spine, so it reports no result.';
  list($('studio-reasons'), reasons); list($('studio-warnings'), []);
  layer.loss?.replaceChildren();
}
function showCheck() {
  const {result, ms, pkg} = got.check;
  const word = {pass: 'Pass', fail: 'Fail', incomplete: 'Incomplete'}[result.status];
  const before = result.linkedBefore?.length ?? 0, after = result.linkedAfter?.length ?? 0;
  const planned = UNITS.some(u => state.units[u.id] !== 'off');
  const note = {
    pass: before ? (before === 1 ? 'The one link between core areas holds' : `All ${before} links between core areas hold`) + (planned ? ' under this plan.' : '. No harvest is planned yet.') : 'Nothing is broken, but no core areas are linked at this width to begin with.',
    fail: 'This plan breaks a link or enters retained forest without a recorded permission.',
    incomplete: 'Inputs are missing or wrong, so the engine reports no result.',
  }[result.status];
  $('studio-status').className = `status ${result.status}`;
  $('studio-status-word').textContent = word;
  $('studio-status-note').textContent = note;
  list($('studio-reasons'), result.reasons ?? []);
  list($('studio-warnings'), result.warnings ?? [], 4);
  $('studio-warnings-box').hidden = !(result.warnings ?? []).length;
  const landscape = WIDTH * HEIGHT * M_PER_UNIT ** 2;
  if (result.areas) {
    const share = result.areas.habitatBeforeM2 / landscape;
    $('m-share').textContent = pct(share);
    $('m-share-ha').textContent = `${Math.round(result.areas.habitatBeforeM2 / 10000)} of ${Math.round(landscape / 10000)} hectares retained before the plan; ${Math.round(result.areas.habitatAfterM2 / 10000)} after it.`;
    $('m-share-mark').setAttribute('x', r1(Math.min(share, 0.5) * 400 - 1.5)); // the bar spans 0 to 50 percent
    $('m-share-band-note').textContent = share < 0.2 ? 'Below the 20 to 30 percent design band.' : share > 0.3 ? 'Above the 20 to 30 percent design band.' : 'Inside the 20 to 30 percent design band.';
    state.share = share;
  }
  $('m-links').textContent = `${after} of ${before}`;
  const n = result.cores?.length ?? 0, pairs = (n * (n - 1)) / 2;
  $('m-links-note').textContent = (after < before ? `${before - after} lost under this plan.` : 'None lost under this plan.')
    + (before < pairs ? ` Before any harvest, only ${before} of ${pairs} pairs of core areas are linked at this width: corridors drawn at or near the minimum leave the check no margin.` : '');
  layer.loss.replaceChildren(); layer.wash.replaceChildren();
  for (const f of result.geometry?.features ?? []) {
    if (f.properties?.dfm_layer === 'connectivity-loss') layer.loss.append(el('path', {d: polyPath(f.geometry)}));
    // Spine on woodlots that have not joined is a proposal: washed out, with a dashed edge.
    if (f.properties?.dfm_layer === 'corridor-proposed') layer.wash.append(el('path', {d: polyPath(f.geometry)}));
  }
  const culprits = new Set((result.lostLinks ?? []).flatMap(l => l.causes).concat((result.overlaps ?? []).filter(o => !o.permitted).map(o => o.unit)));
  for (const g of layer.units.children) g.classList.toggle('culprit', culprits.has(g.dataset.unit));
  $('studio-checksum').textContent = `${(result.inputChecksum ?? '').slice(0, 19)}… in ${(ms / 1000).toFixed(1)} s`;
  if (pkgUrl) URL.revokeObjectURL(pkgUrl);
  pkgUrl = URL.createObjectURL(new Blob([pkg], {type: 'application/json'}));
  const a = $('studio-download'); a.href = pkgUrl; a.removeAttribute('aria-disabled');
  if (state.share != null && state.reachShare != null) $('studio-to-why').href = `/why/?retained=${Math.round(state.share * 100)}&reach=${Math.round(state.reachShare * 100)}#explorer`;
  showReceipt();
}
function showNetwork() {
  const n = got.network;
  layer.weak.replaceChildren();
  if (n.status !== 'ok') { $('m-weak').textContent = '–'; $('m-weak-note').textContent = n.reasons?.[0] ?? 'The network could not be analyzed.'; return; }
  const r = n.disturbanceWidthM / 2 / M_PER_UNIT;
  for (const w of n.weakPoints) { const [x, y] = toDrawing(w.location); layer.weak.append(el('circle', {cx: r1(x), cy: r1(y), r: r1(Math.max(r, 12))})); }
  $('m-weak').textContent = String(n.weakPoints.length);
  $('m-weak-note').textContent = n.weakPoints.length
    ? `One disturbance up to ${n.disturbanceWidthM} m wide at any ring would separate core areas. The worst one splits ${Math.max(...n.weakPoints.map(w => w.separates.length))} pairs. ${n.loops ? `The network has ${n.loops} loop${n.loops === 1 ? '' : 's'}.` : 'With no loops this is a pure tree: every stretch is a weak point for whatever lies beyond it.'}`
    : `No single disturbance up to ${n.disturbanceWidthM} m wide separates any pair of core areas.`;
  $('m-robust').textContent = n.robustPairs == null ? '–' : `${n.robustPairs} of ${n.totalPairs}`;
  $('m-robust-note').textContent = n.loops ? 'Loops are what make a pair survive. Switch the ridge links off in step 1 and run this again.' : 'A tree has no second way round. Switch the ridge links on in step 1 and run this again.';
}
function showClimate() {
  const c = got.climate;
  layer.routes.replaceChildren();
  for (const p of layer.cores.children) p.removeAttribute('class');
  if (c.status !== 'ok') { $('m-climate').textContent = '–'; $('m-climate-note').textContent = c.reasons?.[0] ?? 'Climate routes could not be traced.'; return; }
  const at = Object.fromEntries(base.layers.coreAreas.map(f => [f.properties.dfm_id, centre(f)]));
  for (const core of c.cores) {
    const [x, y] = at[core.id];
    layer.routes.append(el('text', {x: r1(x), y: r1(y + 4), 'text-anchor': 'middle', class: 'temp'}, `${core.tempC} °C`));
    if (core.coolest && at[core.coolest.id]) for (const d of routePaths([core.id, ...core.coolest.via.slice(1)], at)) layer.routes.prepend(el('path', {d, class: core.status}));
    if (c.flagged.includes(core.id)) layer.cores.querySelector(`[data-core="${core.id}"]`)?.setAttribute('class', 'flagged');
  }
  const ok = c.cores.filter(x => x.status === 'route' || x.status === 'coolest').length;
  $('m-climate').textContent = `${ok} of ${c.cores.length}`;
  $('m-climate-note').textContent = (c.flagged.length
    ? `For ${c.warmingC} °C of warming, ${c.flagged.map(coreName).join(' and ')} can reach cooler ground, but not cooler by that much. Their routes are dashed.`
    : `For ${c.warmingC} °C of warming, every core is the coolest or is linked to ground at least that much cooler.`) + ' Each route is drawn along the spine it would follow.';
}
/**
 * A climate route as paths: along the spine's lines between each pair of cores in the chain the
 * engine reports, or a straight line where no line joins them. The drawing is the studio's.
 */
function routePaths(chain, at) {
  const ring = Object.fromEntries(base.layers.coreAreas.map(f => [f.properties.dfm_id, f.geometry.coordinates[0].slice(0, -1).map(toDrawing)]));
  const drawn = new Set((spine?.features ?? []).map(f => f.properties.source_id));
  const lines = [...base.layers.streams, ...base.layers.connectors].filter(f => drawn.has(f.properties.dfm_id)).map(f => f.geometry.coordinates.map(toDrawing));
  const graph = lineGraph(lines, {blocked: UNITS.filter(u => state.units[u.id] === 'harvest').map(u => u.ring)});
  const out = [];
  for (let i = 1; i < chain.length; i++) {
    const a = chain[i - 1], b = chain[i], path = ring[a] && ring[b] ? pathBetween(graph, ring[a], ring[b]) : null;
    out.push(path ? 'M' + path.map(p => `${r1(p[0])} ${r1(p[1])}`).join('L') : `M${r1(at[a][0])} ${r1(at[a][1])}L${r1(at[b][0])} ${r1(at[b][1])}`);
  }
  return out;
}
function showFrontier() {
  const f = got.frontier;
  for (const g of layer.parcels.children) g.classList.remove('next');
  if (f.status !== 'ok') { $('m-committed').textContent = '–'; $('m-committed-note').textContent = f.reasons?.[0] ?? 'The build-out could not be worked out.'; return; }
  const pairs = (base.layers.coreAreas.length * (base.layers.coreAreas.length - 1)) / 2;
  $('m-committed').textContent = pct(f.committed.share);
  $('m-committed-note').textContent = `${f.committed.parcels.length} of ${WOODLOTS.length} woodlots have joined, holding ${ha(f.committed.spineM2)} of ${ha(f.committed.mappedSpineM2)} hectares of mapped spine. The check counts their consent.`;
  $('m-held').textContent = `${f.committed.links.length} of ${pairs}`;
  $('m-held-note').textContent = f.committed.links.length ? `Linked through joined ground: ${f.committed.links.map(l => `${coreName(l.a)} and ${coreName(l.b)}`).join('; ')}.` : 'No pair of core areas is linked through joined ground yet.';
  const next = f.frontier[0];
  if (!next) { $('m-next').textContent = 'Every woodlot with spine has joined'; $('m-next-note').textContent = ''; return; }
  layer.parcels.querySelector(`[data-lot="${next.parcel}"]`)?.classList.add('next');
  $('m-next').textContent = next.direction ? `${lotName(next.parcel)}, to the ${COMPASS[next.direction] ?? next.direction}` : lotName(next.parcel);
  $('m-next-note').textContent = (next.completesLinks.length
    ? `Joining alone, it would complete ${next.completesLinks.length} link${next.completesLinks.length === 1 ? '' : 's'}: ${next.completesLinks.map(l => `${coreName(l.a)} and ${coreName(l.b)}`).join('; ')}.`
    : 'No single woodlot completes a link by itself yet; this one adds the most spine.') + ' It is outlined on the map.';
}
function showCommitments() {
  const c = got.commitments;
  if (c.status !== 'ok') { $('m-signed').textContent = '–'; $('m-signed-note').textContent = c.reasons?.[0] ?? 'The commitments could not be read.'; return; }
  const pairs = (base.layers.coreAreas.length * (base.layers.coreAreas.length - 1)) / 2;
  const signed = c.parcels.filter(p => p.status === 'committed'), only = c.parcels.filter(p => p.status === 'consent-only');
  const s = c.summary, names = list => list.map(p => lotName(p.parcel ?? p)).join(', ').replace(/, ([^,]*)$/, ' and $1');
  $('m-signed').textContent = pct(s.share);
  $('m-signed-note').textContent = (signed.length
    ? `${signed.length} of ${c.parcels.length} joined woodlot${c.parcels.length === 1 ? '' : 's'} ${signed.length === 1 ? 'has' : 'have'} an instrument and a term on record, holding ${ha(s.committedM2)} of ${ha(s.mappedSpineM2)} hectares of mapped spine and ${s.links.length} of ${pairs} links.`
    : 'No woodlot has an instrument and a term on record, so nothing here is called committed.')
    + (only.length ? ` ${names(only)} ${only.length === 1 ? 'has' : 'have'} joined with nothing signed: counted by the check, not called committed.` : '');
  // What the recorded commitments hold as each term ends.
  const ul = $('m-timeline');
  ul.replaceChildren();
  for (const t of c.timeline) ul.append(html('li', '', `${t.year === c.asOf ? `Today (${t.year})` : `From ${t.year}, after ${names(t.ended)} end${t.ended.length === 1 ? 's' : ''}`}: ${ha(t.spineM2)} hectares, ${t.links.length} of ${pairs} links.`));
  ul.hidden = !signed.length;
  if (!signed.length) { $('m-ends').textContent = 'Nothing is committed'; $('m-ends-note').textContent = ''; }
  else if (s.firstTermEnds == null) { $('m-ends').textContent = 'No term ends'; $('m-ends-note').textContent = `Every recorded commitment is permanent. It holds ${ha(s.permanentM2)} hectares and ${s.permanentLinks.length} of ${pairs} links for good.`; }
  else {
    const first = c.timeline[1];
    $('m-ends').textContent = String(s.firstTermEnds);
    $('m-ends-note').textContent = `${names(first.ended)}'s term ends first. Unless it is renewed, recorded commitments then hold ${first.links.length} of ${pairs} links instead of ${s.links.length}. Once every term has run, ${ha(s.permanentM2)} hectares and ${s.permanentLinks.length} links are held permanently.`;
  }
  if (!signed.length) { $('m-term').textContent = '–'; $('m-term-note').textContent = 'Record an instrument and a term to compare it with the years the spine needs.'; return; }
  $('m-term').textContent = `${ha(s.reachesOldGrowthAgeM2)} of ${ha(s.committedM2)} ha`;
  const wait = base.oldGrowthAge - Math.max(...Object.values(base.ages));
  $('m-term-note').textContent = `The example's old-growth age is ${c.oldGrowthAgeYears} years, and its oldest spine stands are ${wait} years short of it. ${s.shortOfOldGrowthAgeM2 ? `${ha(s.shortOfOldGrowthAgeM2)} committed hectares are under a term that ends before they get there.` : 'Every committed hectare is under a term long enough to get there.'} Age is not condition.`;
}
/** The receipt: what was run, on what, with which parameters from which source. */
function showReceipt() {
  const {receipt, result} = got.check, dl = $('studio-receipt-list');
  dl.replaceChildren();
  const row = (k, v) => dl.append(html('dt', '', k), html('dd', '', v));
  row('Check engine', receipt.engine); row('Spine engine', receipt.spineEngine); row('Bundled from', receipt.bundledFrom);
  row('Input checksum', receipt.inputChecksum ?? 'none');
  for (const p of receipt.parameters) row(p.name, `${typeof p.value === 'object' ? JSON.stringify(p.value) : p.value}${p.source ? ` (source: ${p.source})` : ''}`);
  $('studio-receipt').hidden = false;
  if (resultUrl) URL.revokeObjectURL(resultUrl);
  resultUrl = URL.createObjectURL(new Blob([JSON.stringify({receipt, result}, null, 1)], {type: 'application/json'}));
  const a = $('studio-download-result'); a.href = resultUrl; a.removeAttribute('aria-disabled');
}
function showSweep(sweep) {
  const svg = $('m-sweep'), title = svg.querySelector('title');
  svg.replaceChildren(title);
  if (sweep.status !== 'ok') { $('m-sweep-note').textContent = sweep.reasons?.[0] ?? 'The test could not run.'; $('m-sweep-box').hidden = false; return; }
  sweep.rows.forEach((row, i) => {
    const h = row.pairs ? (row.linked / row.pairs) * 44 : 0, x = 8 + i * 48;
    svg.append(el('rect', {class: 'sweep-track', x, y: 6, width: 36, height: 44}), el('rect', {class: 'sweep-bar', x, y: r1(50 - h), width: 36, height: r1(h)}));
    svg.append(el('text', {x: x + 18, y: 62, 'text-anchor': 'middle'}, `${row.widthM} m`), el('text', {x: x + 18, y: 72, 'text-anchor': 'middle', class: 'count'}, `${row.linked} of ${row.pairs}`));
  });
  const lost = sweep.rows.find(r => r.linked < r.pairs);
  $('m-sweep-note').textContent = lost ? `This spine serves a corridor user that needs up to ${sweep.rows.filter(r => r.linked === r.pairs).at(-1)?.widthM ?? 'under 50'} m. At ${lost.widthM} m, ${lost.pairs - lost.linked} of ${lost.pairs} links are gone, because the headwater corridors are narrower than that.` : 'Every link holds at all four widths.';
  $('m-sweep-box').hidden = false;
}

// ---- Controls ----
const bind = (id, read, show, engine = true) => {
  const input = $(id), out = $(`${id}-out`);
  const paint = () => { if (out) out.textContent = show(input); };
  input.addEventListener('input', () => { read(input); paint(); if (!engine) { drawReach(); showGeometry(); if (id === 'c-years') drawSpine(); } });
  if (engine) input.addEventListener('change', run);
  paint();
};
// A shared design sets the controls before they are read.
for (const [id, v] of [['c-min', state.minWidthM], ['c-scale', Math.round(state.scale * 100)], ['c-reach', state.reachM], ['c-years', state.years], ['c-warming', state.warmingC], ['c-crossing', state.crossingE]]) $(id).value = v;
for (const id of ['saddle-nw', 'saddle-e']) $(`c-${id}`).checked = !!state.links[id];
bind('c-min', i => { state.minWidthM = +i.value; }, i => `${i.value} m`);
bind('c-scale', i => { state.scale = +i.value / 100; }, i => `${Math.round(state.minWidthM * +i.value / 100)} m at headwaters, ${Math.round(Math.round(state.minWidthM * +i.value / 100) * 1.57)} m on the main river`);
$('c-min').addEventListener('input', () => $('c-scale').dispatchEvent(new Event('input')));
bind('c-reach', i => { state.reachM = +i.value; }, i => `${i.value} m`, false);
bind('c-years', i => { state.years = +i.value; }, i => (+i.value ? `${i.value} years on` : 'Today'), false);
bind('c-warming', i => { state.warmingC = +i.value; }, i => `${i.value} °C`);
for (const id of ['saddle-nw', 'saddle-e']) $(`c-${id}`).addEventListener('change', e => { state.links = {...state.links, [id]: e.target.checked}; run(); });
$('c-crossing').addEventListener('change', e => { state.crossingE = e.target.value; run(); });
$('c-term').addEventListener('change', e => { if (!e.target.value) return; setJoined(state.joined, Object.fromEntries(state.joined.map(id => [id, e.target.value]))); e.target.value = ''; });
$('c-sweep').addEventListener('click', () => {
  if (busy) { worker.terminate(); spawn(); }
  busy = true; app.classList.add('checking');
  $('m-sweep-box').hidden = false; $('m-sweep-note').textContent = 'Running the check at 50, 100, 150 and 200 m.'; stage('Running the check at four corridor widths.');
  worker.postMessage({type: 'sweep', seq: ++seq, design: design()});
});
for (const [key, preset] of Object.entries(PRESETS)) $(`p-${key}`).addEventListener('click', () => { for (const u of UNITS) state.units[u.id] = preset.units[u.id] ?? 'off'; drawUnits(); run(); });
$('p-clear').addEventListener('click', () => { for (const u of UNITS) state.units[u.id] = 'off'; drawUnits(); run(); });
for (const [id, lots, commit] of [['j-three', DEFAULT_DESIGN.joined, DEFAULT_DESIGN.commit], ['j-all', WOODLOTS], ['j-none', []]]) $(id).addEventListener('click', () => setJoined(lots, commit));
$('studio-download').addEventListener('click', e => { if (!pkgUrl) e.preventDefault(); });
$('studio-download-result').addEventListener('click', e => { if (!resultUrl) e.preventDefault(); });
// The printed plan carries its receipt, opened.
window.addEventListener('beforeprint', () => { $('studio-receipt').open = true; });
$('studio-print').addEventListener('click', () => { $('studio-receipt').open = true; window.print(); });
$('studio-share').addEventListener('click', async () => {
  const url = `${location.origin}${location.pathname}#d=${encodeDesign(state)}`, note = $('studio-share-note');
  history.replaceState(null, '', url);
  try { await navigator.clipboard.writeText(url); note.textContent = 'Link copied. It opens this design, on this example, in any browser.'; }
  catch { note.textContent = 'The link is now in the address bar. Copy it from there.'; }
});
// The guide: three presses that walk a new visitor through fail, why, and pass.
const plan = key => { for (const u of UNITS) state.units[u.id] = PRESETS[key].units[u.id] ?? 'off'; drawUnits(); };
const guide = {'g-break': () => { plan('fail'); setTab('harvest'); }, 'g-why': () => setTab('test'), 'g-fix': () => { plan('pass'); setTab('harvest'); }};
for (const [id, act] of Object.entries(guide)) $(id).addEventListener('click', () => { act(); $(id).classList.add('done'); $('studio-svg').scrollIntoView({block: 'nearest'}); });
$('g-close').addEventListener('click', () => { $('studio-guide').hidden = true; });
$('studio-guide').hidden = false;
document.documentElement.classList.add('studio-on');
