// Open your own landscape: read a Landscape Package the visitor chooses, draw it, and show what
// the dfm-core engine says about it. The worker reads the file and runs the engine
// (own-engine.js); this file draws. The file's contents never leave the page: nothing here makes
// a network request, and the site's Content-Security-Policy would refuse one.
import {extentOf, projector, pathOf, areaM2, labelPoint} from './map-fit.js';
import {PARCEL_CHOICES, MAX_BYTES, SKETCH_KINDS, MAX_SKETCHES, MAX_CORNERS, MAX_LOOPS, ringProblem, ELEVATION_DEFAULTS} from './own-engine.js';

const SVG = 'http://www.w3.org/2000/svg';
const $ = id => document.getElementById(id);
const el = (name, attrs = {}, text) => { const n = document.createElementNS(SVG, name); for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v); if (text != null) n.textContent = text; return n; };
const html = (name, cls, text) => { const n = document.createElement(name); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };
const pct = n => `${Math.round(n * 100)}%`;
const ha = m2 => (m2 >= 1e5 ? Math.round(m2 / 1e4).toLocaleString('en-US') : (Math.round(m2 / 1e3) / 10).toLocaleString('en-US'));
const r1 = n => Math.round(n * 10) / 10;
const and = list => list.join(', ').replace(/, ([^,]*)$/, ' and $1');
const pair = l => `${l.a} and ${l.b}`;
const WANTS = ['network', 'climate', 'frontier', 'commitments', 'shares', 'loops']; // loops runs only when asked for by its button
const BOXED = WANTS.filter(w => w !== 'shares' && w !== 'loops'); // shares has a table of its own under the map
const STAGE = {network: 'Testing every stretch for a single point of failure.', climate: 'Tracing each core\'s route to cooler ground.', frontier: 'Working out which holding to invite next.', loops: 'Trying links across each weak point and re-testing the network with each one. This can take a minute.', commitments: 'Reading what each commitment holds, and for how long.', shares: 'Measuring what the spine asks of each owner.'};

const app = $('open-app');
let worker = null, seq = 0, busy = false, file = null; // file: what the worker read
let plan = {skip: [], parcels: {}, draft: false, added: [], loops: []}, asked = new Set(), got = {key: null};
let elev = {...ELEVATION_DEFAULTS}, keepAdded = null; // elevation settings; sketches carried across a change of settings
const STREAM_HA = [2, 5, 10, 15, 25, 50, 100, 200]; // the stream threshold's steps, in hectares
let sketch = null, sketchCount = 0; // sketch: the shape being drawn, {kind, pts, cursor} in drawing units
let fit = null, pkgUrl = null, resultUrl = null, source = null; // source: {text} or {example}, to reload after a restart
const layer = {};

function spawn() {
  worker = new Worker('/js/studio-worker.js', {type: 'module'});
  worker.onerror = () => fail('The engine could not start in this browser. The mapping workspace runs the same check on your own machine.');
  worker.onmessage = ({data}) => {
    if (data.type === 'own-examples') { showExamples(data.examples); return; }
    if (data.type === 'own-loaded') { opened(data); return; }
    if (data.type === 'error') { busy = false; fail(`The engine stopped: ${data.message}`); return; }
    if (data.key !== got.key) return;
    if (data.type === 'own-draft') { if (data.status !== 'ok') incomplete('The engine could not draft a spine from this file\'s lines, so it reports no result.', data.reasons); else { drawDraft(data.features); stage('Checking every link between core areas.'); } }
    else if (data.type === 'own-check') { got.check = data; showCheck(); next(); }
    else if (data.type === 'done') { busy = false; app.classList.remove('checking'); stage(''); }
    else { got[data.type] = data[data.type]; show[data.type](); next(); }
  };
}
const next = () => { const rest = WANTS.filter(w => asked.has(w) && !got[w]); stage(rest.length ? STAGE[rest[0]] : ''); };
const stage = text => { $('o-stage').textContent = text; };
function status(cls, word, note) { $('o-status').className = `status ${cls}`; $('o-status-word').textContent = word; $('o-status-note').textContent = note; }
function fail(message) { app.classList.remove('checking'); status('incomplete', 'Not run', message); }
function list(node, items, limit = 8) {
  node.replaceChildren();
  for (const t of items.slice(0, limit)) node.append(html('li', '', t));
  if (items.length > limit) node.append(html('li', 'more', `and ${items.length - limit} more`));
  node.hidden = !items.length;
}
function incomplete(note, reasons) { status('incomplete', 'Incomplete', note); list($('o-reasons'), reasons ?? []); $('o-results').hidden = true; }

// ---- Opening ----
function load(what) {
  source = what; file = null; got = {key: null}; asked = new Set(); plan = {skip: [], parcels: {}, draft: false, added: [], loops: []}; endSketch(); if (!keepAdded) sketchCount = 0;
  if (busy) { worker.terminate(); spawn(); busy = false; }
  app.classList.add('checking');
  status('working', 'Reading', 'Reading the file in your browser.');
  list($('o-reasons'), []); $('o-warnings-box').hidden = true; $('o-results').hidden = true; $('o-plan').hidden = true; $('o-facts').hidden = true; $('o-owners').hidden = true; $('o-print-invite').hidden = true;
  worker.postMessage({type: 'own-load', seq: ++seq, ...what});
}
/** The same elevation grid with new settings; what was sketched stays. */
function reElevate() { if (!file?.elevation || !source) return; keepAdded = plan.added; load({...source, options: {...elev}, fresh: false}); }
async function openFile(f) {
  if (!f) return;
  if (f.size > MAX_BYTES) { fail(`That file is ${Math.round(f.size / 1e5) / 10} MB. This page reads packages up to ${MAX_BYTES / 1e6} MB.`); return; }
  const text = await f.text();
  // An Esri ASCII grid starts with its column count; anything else is read as a Landscape Package.
  if (/^\s*ncols\s/i.test(text)) { elev = {...ELEVATION_DEFAULTS}; load({type: 'own-elevation', text, options: {...elev}}); } else load({text});
}
function opened(data) {
  app.classList.remove('checking');
  if (data.status !== 'ok') { keepAdded = null; status('incomplete', 'Not opened', 'This file could not be read as a Landscape Package or an elevation grid.'); list($('o-reasons'), data.reasons); drawEmpty(); $('o-elev-box').hidden = true; return; }
  file = data; plan.draft = data.drafts;
  if (keepAdded) { plan.added = keepAdded; keepAdded = null; }
  showElevation();
  const facts = $('o-facts');
  facts.replaceChildren();
  const row = (k, v) => { if (v) facts.append(html('dt', '', k), html('dd', '', v)); };
  row('Landscape', data.name); row('Written by', data.generator); row('Created', data.created?.slice(0, 10));
  row('Layers', Object.entries(data.counts).filter(([, n]) => n).map(([k, n]) => `${k} ${n}`).join(', ') || 'none');
  facts.hidden = false;
  drawBase(); drawPlan(); drawSketches();
  $('o-plan').hidden = false;
  run();
}
function showExamples(examples) {
  const box = $('o-examples');
  box.replaceChildren();
  for (const e of examples) { const b = html('button', '', e.name); b.type = 'button'; b.title = e.about; b.addEventListener('click', () => { $('o-file').value = ''; if (e.id.startsWith('elevation-')) { elev = {...ELEVATION_DEFAULTS}; load({type: 'own-elevation', example: e.id, options: {...elev}, fresh: true}); } else load({example: e.id}); }); box.append(b); }
}

// ---- Running ----
function run() {
  if (!file) return;
  const key = JSON.stringify(plan);
  if (key !== got.key) { got = {key}; for (const w of BOXED) $(`o-${w}-box`).hidden = true; $('o-owners').hidden = true; $('o-print-invite').hidden = true; for (const name of ['weak', 'routes', 'loops']) layer[name]?.replaceChildren(); asked.delete('loops'); showLoopControls(); }
  const want = WANTS.filter(w => asked.has(w) && !got[w]);
  if (got.check && !want.length) return;
  if (busy) { worker.terminate(); spawn(); worker.postMessage({type: 'own-load', seq: ++seq, ...source, quiet: true}); }
  busy = true; app.classList.add('checking');
  if (!got.check) status('working', 'Checking', 'The engine is testing every link between core areas.');
  stage(got.check ? STAGE[want[0]] : plan.draft ? 'Drafting the spine along the lines.' : 'Checking every link between core areas.');
  worker.postMessage({type: 'own-run', seq: ++seq, key, plan, want, coveredOnly: $('o-loops-covered').checked});
}

// ---- Loops ----
/** The loop controls follow the weak points: offered when there are some, with what was added shown either way. */
function showLoopControls() {
  const weak = got.network?.status === 'ok' ? got.network.weakPoints?.length ?? 0 : 0, l = got.loops;
  $('o-loops-box').hidden = !file || (!weak && !plan.loops.length && !l);
  $('o-loops-go').hidden = !weak || plan.loops.length >= MAX_LOOPS;
  $('o-loops-covered-row').hidden = !weak || !file?.layers.parcels.length;
  $('o-loops-add').hidden = !(l?.status === 'ok' && l.proposals.length);
  $('o-loops-clear').hidden = !plan.loops.length;
  $('o-loops-added').textContent = plan.loops.length ? `${plan.loops.length} proposed link${plan.loops.length === 1 ? ' is' : 's are'} in the plan (${plan.loops.map(x => x.id).join(', ')}), drawn as retained habitat and saved in the package as planned connectors marked proposed.` : '';
  if (!l) { $('o-loops-out').hidden = true; }
}
function askLoops() { if (!file) return; got.loops = null; asked.add('loops'); run(); }
function addLoops() {
  const l = got.loops;
  if (l?.status !== 'ok' || !l.proposals.length) return;
  // The engine names each proposal clear of every line already in the plan.
  plan = {...plan, loops: [...plan.loops, ...l.proposals.slice(0, MAX_LOOPS - plan.loops.length).map(p => ({id: p.id, line: p.line}))]};
  asked.add('network');
  run();
}
function clearLoops() { plan = {...plan, loops: []}; run(); }

// ---- Map ----
function drawEmpty() {
  const svg = $('o-svg');
  svg.setAttribute('viewBox', '0 0 560 360');
  svg.replaceChildren(el('title', {id: 'o-svg-title'}, 'No landscape is open.'), el('rect', {class: 'ground', width: 560, height: 360}), el('text', {x: 280, y: 184, 'text-anchor': 'middle', class: 'empty'}, 'Open a file, or drop one here'));
}
function drawBase() {
  const all = Object.values(file.layers).flat(), e = file.elevation?.extent;
  const extent = e ? extentOf([{geometry: {coordinates: [[e[0], e[1]], [e[2], e[3]]]}}, ...all]) : extentOf(all);
  if (!extent) { drawEmpty(); return; }
  fit = projector(extent);
  const svg = $('o-svg'), to = fit.toXY, L = file.layers;
  svg.setAttribute('viewBox', `0 0 ${fit.width} ${fit.height}`);
  svg.replaceChildren(el('title', {id: 'o-svg-title'}, `Map of ${file.name}: ${L.coreAreas.length} core areas, ${L.parcels.length} parcels and ${L.treatments.length} treatment units.`), el('rect', {class: 'ground', width: fit.width, height: fit.height}));
  for (const name of ['relief', 'boundary', 'parcels', 'habitat', 'water', 'cores', 'streams', 'mapped', 'roads', 'crossings', 'units', 'loss', 'routes', 'weak', 'loops', 'labels', 'sketched', 'sketch']) svg.append(layer[name] = el('g', {class: `l-${name}`}));
  if (file.elevation) drawRelief(file.elevation);
  for (const f of file.elevation?.mapped ?? []) layer.mapped.append(el('path', {d: pathOf(f.geometry, to)}));
  $('o-key-mapped').hidden = !file.elevation?.mapped;
  for (const f of L.boundary) layer.boundary.append(el('path', {d: pathOf(f.geometry, to)}));
  for (const f of L.parcels) layer.parcels.append(el('path', {d: pathOf(f.geometry, to), 'data-parcel': f.properties?.dfm_id ?? ''}));
  for (const f of L.water) layer.water.append(el('path', {d: pathOf(f.geometry, to), class: /Line/.test(f.geometry.type) ? 'line' : 'area'}));
  for (const f of [...L.streams, ...L.connectors]) layer.streams.append(el('path', {d: pathOf(f.geometry, to), class: f.properties?.stream_order ? `o${Math.min(3, f.properties.stream_order)}` : 'link'}));
  for (const f of L.roads) layer.roads.append(el('path', {d: pathOf(f.geometry, to), class: 'road'}), el('path', {d: pathOf(f.geometry, to), class: 'road-edge'}));
  for (const f of L.coreAreas) {
    layer.cores.append(el('path', {d: pathOf(f.geometry, to), 'data-core': f.properties?.dfm_id ?? ''}));
    const at = labelPoint(f.geometry, to);
    if (at && L.coreAreas.length <= 24) layer.labels.append(el('text', {x: r1(at[0]), y: r1(at[1] + 4), 'text-anchor': 'middle'}, f.properties?.dfm_id ?? ''));
  }
  for (const f of L.crossings) if (f.geometry?.type === 'Point') { const [x, y] = to(f.geometry.coordinates); layer.crossings.append(el('circle', {cx: r1(x), cy: r1(y), r: 5, class: f.properties?.passage ?? ''})); }
  const km = n => (Math.round(n / 100) / 10).toLocaleString('en-US');
  $('o-caption').textContent = `Drawn by this page from the file: about ${km(fit.mPerUnit * (fit.width - 28))} km across at its widest. Nothing is uploaded.${file.elevation?.attribution ? ` ${file.elevation.attribution}` : ''}`;
  drawUnits();
}
/** Shaded relief under an elevation landscape: one rectangle per coarse cell, lit from the northwest. */
function drawRelief({extent: [w, s, e, n], relief}) {
  const dx = (e - w) / relief.cols, dy = (n - s) / relief.rows, [x0, y0] = fit.toXY([w, n]), [x1, y1] = fit.toXY([w + dx, n - dy]), cw = x1 - x0, ch = y1 - y0;
  let d = {};
  relief.shade.forEach((v, i) => { if (v < 0) return; const r = (i / relief.cols) | 0, c = i % relief.cols, tone = Math.round(v / 16); (d[tone] ??= []).push(`M${r1(x0 + c * cw)} ${r1(y0 + r * ch)}h${r1(cw + 0.3)}v${r1(ch + 0.3)}h${r1(-cw - 0.3)}z`); });
  for (const [tone, parts] of Object.entries(d)) layer.relief.append(el('path', {d: parts.join(''), class: `tone-${tone}`}));
}
/** The corridors the engine drafted, shown while the check runs or when it cannot (no core areas yet). */
function drawDraft(features) {
  layer.habitat?.replaceChildren();
  for (const f of features ?? []) layer.habitat.append(el('path', {d: pathOf(f.geometry, fit.toXY), class: 'proposed'}));
}
/** Elevation settings and what the terrain reading found. */
function showElevation() {
  const box = $('o-elev-box'), ev = file?.elevation;
  box.hidden = !ev;
  if (!ev) return;
  elev = {...ev.options};
  $('o-elev-area').value = String(Math.max(0, STREAM_HA.indexOf(elev.streamAreaHa)));
  $('o-elev-area-out').textContent = `${elev.streamAreaHa} ha`;
  $('o-elev-saddles').value = String(elev.saddles); $('o-elev-saddles-out').textContent = String(elev.saddles);
  $('o-elev-ridges').checked = elev.ridges;
  const s = ev.summary;
  $('o-elev-note').textContent = `${s.streams} stream line${s.streams === 1 ? '' : 's'} up to order ${s.highestOrder}, ${s.ridges} ridge line${s.ridges === 1 ? '' : 's'} and ${s.saddles} saddle link${s.saddles === 1 ? '' : 's'}, read from ${s.cols} by ${s.rows} cells of about ${Math.round(s.cellHeightM)} m with ${Math.round(s.reliefM)} m of relief.${file.coarsened > 1 ? ` The grid was averaged down ${file.coarsened} times to fit.` : ''} ${Math.round(s.filledShare * 100)} percent of the ground is flat or was filled to drain.`;
  const a = ev.agreement;
  $('o-elev-agree').hidden = !a;
  if (a) $('o-elev-agree').textContent = `Against the ${a.mappedKm} km of streams the state has mapped here: the engine's reading finds ${pct(a.mappedFound)} of that length within ${a.toleranceM} m, and ${pct(a.derivedOnMapped)} of its own stream length lies on a mapped stream. Move the threshold and watch both: lower finds more mapped streams and draws more that nobody mapped.`;
  list($('o-elev-warnings'), ev.warnings);
}
function drawUnits() {
  layer.units.replaceChildren();
  const skip = new Set(plan.skip);
  for (const f of file.layers.treatments) {
    const id = f.properties?.dfm_id ?? '';
    layer.units.append(el('path', {d: pathOf(f.geometry, fit.toXY), 'data-unit': id, class: `unit ${skip.has(id) ? 'off' : f.properties?.corridor_permitted === true ? 'light' : 'harvest'}`}));
  }
  // Sketches: units among the units, and every sketch outlined so it can be told from the file's own shapes.
  layer.sketched.replaceChildren();
  for (const sk of plan.added) {
    const geometry = {type: 'Polygon', coordinates: [[...sk.ring, sk.ring[0]]]};
    if (sk.kind === 'harvest' || sk.kind === 'light') layer.units.append(el('path', {d: pathOf(geometry, fit.toXY), 'data-unit': sk.id, class: `unit ${skip.has(sk.id) ? 'off' : sk.kind}`}));
    layer.sketched.append(el('path', {d: pathOf(geometry, fit.toXY), class: sk.kind}));
  }
}

// ---- Sketching ----
const svgPoint = e => { const svg = $('o-svg'), m = svg.getScreenCTM(); if (!m) return null; const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse()); return [p.x, p.y]; };
const inside = ([x, y]) => x >= 0 && y >= 0 && x <= fit.width && y <= fit.height;
function startSketch(kind) {
  if (!file || !fit) return;
  if (plan.added.length >= MAX_SKETCHES) { $('o-sketch-note').textContent = `This page keeps at most ${MAX_SKETCHES} sketches. Remove one to add another.`; return; }
  sketch = {kind, pts: [], cursor: [fit.width / 2, fit.height / 2]};
  const svg = $('o-svg');
  svg.classList.add('sketching'); svg.setAttribute('role', 'application'); svg.tabIndex = 0;
  svg.setAttribute('aria-label', `Sketching ${SKETCH_KINDS[kind].label.toLowerCase()}. Arrow keys move the cross, Space places a corner, Enter finishes, Escape cancels.`); svg.removeAttribute('aria-labelledby');
  $('o-sketch-tools').hidden = false;
  drawSketch(); svg.focus({preventScroll: true});
  $('o-drop').scrollIntoView({block: 'nearest'}); // on a narrow screen the map is above the controls
}
function endSketch() {
  sketch = null;
  const svg = $('o-svg');
  svg.classList.remove('sketching'); svg.setAttribute('role', 'img'); svg.tabIndex = -1; svg.removeAttribute('aria-label'); svg.setAttribute('aria-labelledby', 'o-svg-title');
  $('o-sketch-tools').hidden = true;
  layer.sketch?.replaceChildren();
}
function drawSketch() {
  if (!sketch) return;
  const {pts, cursor} = sketch, at = p => `${r1(p[0])} ${r1(p[1])}`;
  layer.sketch.replaceChildren();
  if (pts.length) layer.sketch.append(el('path', {d: 'M' + [...pts, cursor].map(at).join('L') + (pts.length > 1 ? 'Z' : ''), class: 'outline'}));
  for (const p of pts) layer.sketch.append(el('circle', {cx: r1(p[0]), cy: r1(p[1]), r: 3.5, class: 'corner'}));
  layer.sketch.append(el('path', {d: `M${r1(cursor[0] - 7)} ${r1(cursor[1])}h14M${r1(cursor[0])} ${r1(cursor[1] - 7)}v14`, class: 'cross'}));
  $('o-sketch-note').textContent = `${SKETCH_KINDS[sketch.kind].label}: ${pts.length} corner${pts.length === 1 ? '' : 's'} placed. Click or tap the map to place corners; finish with three or more.`;
}
function addCorner(p) {
  if (!sketch || !inside(p)) return;
  if (sketch.pts.length >= MAX_CORNERS) { $('o-sketch-note').textContent = `A sketched shape can have at most ${MAX_CORNERS} corners. Finish it or undo one.`; return; }
  sketch.pts.push(p); sketch.cursor = p; drawSketch();
}
function finishSketch() {
  if (!sketch) return;
  const ring = sketch.pts.map(fit.toLonLat), problem = ringProblem(ring);
  if (problem) { $('o-sketch-note').textContent = `${problem} The shape is still open.`; return; }
  const kind = sketch.kind, id = `sketch-${kind === 'light' ? 'thinning' : kind}-${++sketchCount}`;
  plan = {...plan, added: [...plan.added, {kind, id, ring}]};
  endSketch();
  $('o-sketch-note').textContent = `${SKETCH_KINDS[kind].label} ${id} added. The check is running with it.`;
  drawUnits(); drawSketches(); run();
}
function drawSketches() {
  const ul = $('o-sketches');
  ul.replaceChildren();
  for (const sk of plan.added) {
    const li = html('li', 'sketch-row'), b = html('button', '', 'Remove');
    b.type = 'button'; b.setAttribute('aria-label', `Remove ${sk.id}`);
    b.addEventListener('click', () => { plan = {...plan, added: plan.added.filter(x => x.id !== sk.id), skip: plan.skip.filter(x => x !== sk.id)}; $('o-sketch-note').textContent = `${sk.id} removed.`; drawUnits(); drawSketches(); run(); });
    li.append(html('span', '', `${sk.id}: ${SKETCH_KINDS[sk.kind].label.toLowerCase()}`), b); ul.append(li);
  }
}

// ---- The plan ----
function drawPlan() {
  const hasLines = file.counts.streams + file.counts.connectors > 0;
  $('o-draft-row').hidden = $('o-draft-hint').hidden = !hasLines;
  $('o-draft').checked = plan.draft;
  const units = $('o-units');
  units.replaceChildren();
  for (const u of file.plan.treatments) {
    const li = html('li'), label = html('label', 'check'), box = html('input');
    box.type = 'checkbox'; box.checked = !plan.skip.includes(u.id);
    box.addEventListener('change', () => { plan = {...plan, skip: box.checked ? plan.skip.filter(x => x !== u.id) : [...plan.skip, u.id].sort()}; drawUnits(); run(); });
    label.append(box, ` ${u.id}${u.intensity ? `: ${u.intensity}` : ''}${u.permitted ? ', permitted light treatment' : ''}${u.period ? ` (${u.period})` : ''}`);
    li.append(label); units.append(li);
  }
  $('o-units-box').hidden = !file.plan.treatments.length;
  const parcels = $('o-parcels');
  parcels.replaceChildren();
  for (const p of file.plan.parcels.slice(0, 60)) {
    const li = html('li'), label = html('label', '', p.id), select = html('select');
    select.id = `o-parcel-${parcels.children.length}`; label.htmlFor = select.id;
    for (const c of PARCEL_CHOICES) {
      const o = html('option', '', c.id === 'recorded' ? `As recorded: ${p.consent === 'covered' ? (p.recorded ?? 'consent, nothing signed') : 'no consent'}` : c.label);
      o.value = c.id; o.selected = (plan.parcels[p.id] ?? 'recorded') === c.id; select.append(o);
    }
    select.addEventListener('change', () => { plan = {...plan, parcels: {...plan.parcels, [p.id]: select.value}}; run(); });
    li.append(label, select); parcels.append(li);
  }
  if (file.plan.parcels.length > 60) parcels.append(html('li', 'more', `and ${file.plan.parcels.length - 60} more parcels, kept as the file records them`));
  $('o-parcels-box').hidden = !file.plan.parcels.length;
}

// ---- Results ----
function showCheck() {
  const {result, drafted, ms, pkg, receipt} = got.check;
  const before = result.linkedBefore?.length ?? 0, after = result.linkedAfter?.length ?? 0, n = result.cores?.length ?? 0, pairs = (n * (n - 1)) / 2;
  const planned = file.plan.treatments.length - plan.skip.length;
  const note = {
    pass: before ? `${before === 1 ? 'The one link between core areas holds' : `All ${before} links between core areas hold`}${planned ? ' under this plan.' : '. No treatment is in the plan.'}` : 'Nothing is broken, but no core areas are linked at this width to begin with. A core the corridors do not touch is not linked: where no line reaches one, the land needs a mapped link to it.',
    fail: 'This plan breaks a link or enters retained habitat without a recorded permission.',
    incomplete: 'Inputs are missing or wrong, so the engine reports no result.',
  }[result.status];
  const hint = !drafted && file.counts.streams + file.counts.connectors && before < pairs ? ' This file has spine lines: tick "Draft a spine" to add corridors along them.' : '';
  const noCores = result.status === 'incomplete' && (file.counts.coreAreas + plan.added.filter(k => k.kind === 'core').length) < 2;
  status(result.status, noCores ? 'Lines found' : {pass: 'Pass', fail: 'Fail', incomplete: 'Incomplete'}[result.status], noCores ? 'The check joins core areas, and this landscape has fewer than two. Sketch the old growth you want joined ("Sketch a core area") and the check will run.' : note + (drafted ? ' The spine was drafted from the file\'s lines for this run.' : hint));
  list($('o-reasons'), result.reasons ?? []);
  list($('o-warnings'), result.warnings ?? [], 12);
  $('o-warnings-box').hidden = !(result.warnings ?? []).length;
  $('o-results').hidden = result.status === 'incomplete';
  layer.loss.replaceChildren();
  if (result.geometry?.features?.length) layer.habitat.replaceChildren(); // else keep the draft on the map
  for (const f of result.geometry?.features ?? []) {
    const kind = f.properties?.dfm_layer;
    if (kind === 'connectivity-loss') layer.loss.append(el('path', {d: pathOf(f.geometry, fit.toXY)}));
    else if (kind === 'corridor-committed' || kind === 'corridor-proposed') layer.habitat.append(el('path', {d: pathOf(f.geometry, fit.toXY), class: kind === 'corridor-committed' ? 'committed' : 'proposed'}));
  }
  const culprits = new Set((result.lostLinks ?? []).flatMap(l => l.causes).concat((result.overlaps ?? []).filter(o => !o.permitted).map(o => o.unit)));
  for (const p of layer.units.children) p.classList.toggle('culprit', culprits.has(p.dataset.unit));
  if (result.status === 'incomplete') { if (noCores) list($('o-reasons'), []); return; }
  $('o-links').textContent = `${after} of ${before}`;
  $('o-links-note').textContent = (after < before ? `${before - after} lost under this plan: ${and((result.lostLinks ?? []).map(pair))}.` : 'None lost under this plan.')
    + (before < pairs ? ` Before any treatment, ${before} of ${pairs} pairs of core areas are linked at ${result.parameters?.minWidthM ?? file.params.minWidthM} m.` : '');
  if (result.areas) {
    const b = result.areas.habitatBeforeM2, a = result.areas.habitatAfterM2;
    const land = file.layers.boundary.length ? {m2: file.layers.boundary.reduce((t, f) => t + areaM2(f.geometry), 0), of: 'the mapped boundary'} : file.layers.parcels.length ? {m2: file.layers.parcels.reduce((t, f) => t + areaM2(f.geometry), 0), of: 'the mapped parcels'} : null;
    $('o-area').textContent = `${ha(b)} ha${land?.m2 ? `, ${pct(b / land.m2)} of ${land.of}` : ''}`;
    $('o-area-note').textContent = `${ha(a)} hectares after the plan.${land?.m2 ? ` The design band is 20 to 30 percent of the land; the share here is of ${land.of} (${ha(land.m2)} ha), measured by this page.` : ' The file maps no boundary or parcels, so no share of the land is given.'}`;
  }
  $('o-engine').textContent = `${receipt.engine}${receipt.spineEngine ? ` and ${receipt.spineEngine}` : ''}, bundled from ${receipt.bundledFrom}`;
  $('o-checksum').textContent = `${(result.inputChecksum ?? '').slice(0, 19)}… in ${(ms / 1000).toFixed(1)} s`;
  const dl = $('o-receipt-list');
  dl.replaceChildren();
  const row = (k, v) => dl.append(html('dt', '', k), html('dd', '', v));
  row('Check engine', receipt.engine); if (receipt.spineEngine) row('Spine engine', receipt.spineEngine); row('Bundled from', receipt.bundledFrom); row('Input checksum', receipt.inputChecksum ?? 'none');
  for (const p of receipt.parameters) row(p.name, `${typeof p.value === 'object' ? JSON.stringify(p.value) : p.value}${p.source ? ` (source: ${p.source})` : ''}`);
  $('o-receipt').hidden = false;
  for (const url of [pkgUrl, resultUrl]) if (url) URL.revokeObjectURL(url);
  pkgUrl = URL.createObjectURL(new Blob([pkg], {type: 'application/json'}));
  resultUrl = URL.createObjectURL(new Blob([JSON.stringify({receipt, result}, null, 1)], {type: 'application/json'}));
  for (const [id, url] of [['o-download', pkgUrl], ['o-download-result', resultUrl]]) { $(id).href = url; $(id).removeAttribute('aria-disabled'); }
}
const box = (name, value, note) => { $(`o-${name}-box`).hidden = false; $(`o-${name}`).textContent = value; $(`o-${name}-note`).textContent = note; };
const show = {
  network() {
    const n = got.network;
    layer.weak.replaceChildren();
    if (n.status !== 'ok') { box('network', '–', n.reasons?.[0] ?? 'The network could not be analyzed.'); return; }
    if (!n.weakPoints) { box('network', 'Not tested', n.warnings?.[0] ?? 'The file has no spine lines to test.'); return; }
    const r = Math.max(8, (n.disturbanceWidthM ?? 0) / 2 / fit.mPerUnit);
    for (const w of n.weakPoints) { const [x, y] = fit.toXY(w.location); layer.weak.append(el('circle', {cx: r1(x), cy: r1(y), r: r1(r)})); }
    box('network', String(n.weakPoints.length), n.weakPoints.length
      ? `One disturbance up to ${n.disturbanceWidthM} m wide at any ring would separate core areas. ${n.robustPairs ?? 0} of ${n.totalPairs} pairs survive any single one. ${n.loops ? `The network has ${n.loops} loop${n.loops === 1 ? '' : 's'}.` : 'With no loops it is a pure tree.'}`
      : `No single disturbance up to ${n.disturbanceWidthM} m wide separates any pair of core areas.`);
    showLoopControls();
  },
  loops() {
    const l = got.loops, out = $('o-loops-out');
    layer.loops.replaceChildren();
    out.hidden = false;
    if (l.status !== 'ok') { $('o-loops-note').textContent = l.reasons?.[0] ?? 'Loops could not be worked out.'; list($('o-loops-list'), []); showLoopControls(); return; }
    for (const p of l.proposals) layer.loops.append(el('path', {d: pathOf({type: 'LineString', coordinates: p.line}, fit.toXY)}));
    const m = l.proposals.reduce((t, p) => t + p.lengthM, 0);
    $('o-loops-note').textContent = l.proposals.length
      ? `${l.proposals.length} link${l.proposals.length === 1 ? '' : 's'} proposed, ${Math.round(m)} m in all. With ${l.proposals.length === 1 ? 'it' : 'them'}, ${l.after.robustPairs} of ${l.after.totalPairs} pairs of core areas survive any single disturbance (${l.before.robustPairs} now), and ${l.after.singlePointsOfFailure} weak point${l.after.singlePointsOfFailure === 1 ? '' : 's'} remain${l.after.singlePointsOfFailure === 1 ? 's' : ''} (${l.before.singlePointsOfFailure} now). The engine re-tested the network with each link and kept only those that helped. Each is a straight line on the map, not a route on the ground: walk it before it is anyone's plan.`
      : `No link the engine tried removed a weak point${l.coveredOnly ? ' while staying on land with consent' : ''}. ${l.trials} re-test${l.trials === 1 ? '' : 's'} run.`;
    list($('o-loops-list'), [
      ...l.proposals.map(p => `${p.id}: ${p.lengthM} m. ${p.robustPairsGained ? `Makes ${p.robustPairsGained} more pair${p.robustPairsGained === 1 ? '' : 's'} robust.` : 'Removes one of the weak points parting a pair; another link finishes the job.'} ${p.crosses.length ? (p.needsConsent.length ? `Crosses ${and(p.needsConsent)} with no consent recorded: those owners would need to be asked.` : 'Stays on land with consent recorded.') : 'The file maps no parcels along it.'}`),
      ...l.unresolved.map(u => `Weak point left, parting ${u.pairs} pair${u.pairs === 1 ? '' : 's'}: ${u.reason}`),
    ], 12);
    showLoopControls();
  },
  climate() {
    const c = got.climate;
    for (const p of layer.cores.children) p.removeAttribute('class');
    if (c.status !== 'ok') { box('climate', '–', c.reasons?.[0] ?? 'Climate routes could not be traced.'); return; }
    for (const id of c.flagged) layer.cores.querySelector(`[data-core="${CSS.escape(id)}"]`)?.setAttribute('class', 'flagged');
    const ok = c.cores.filter(x => x.status === 'route' || x.status === 'coolest').length;
    box('climate', `${ok} of ${c.cores.length}`, c.flagged.length ? `Flagged, with no linked route to ground cooler by ${c.warmingC ?? 'any amount'}${c.warmingC ? ' °C' : ''}: ${and(c.flagged)}. They are outlined on the map.` : 'Every core is the coolest or is linked to ground cooler by the target.');
  },
  frontier() {
    const f = got.frontier;
    for (const p of layer.parcels.children) p.classList.remove('next');
    if (f.status !== 'ok') { box('frontier', '–', f.reasons?.[0] ?? 'The build-out could not be worked out.'); return; }
    const first = f.frontier[0];
    if (!first) { box('frontier', 'None', 'No holding without consent touches the spine that has consent.'); return; }
    layer.parcels.querySelector(`[data-parcel="${CSS.escape(first.parcel)}"]`)?.classList.add('next');
    box('frontier', first.direction ? `${first.parcel}, to the ${first.direction}` : first.parcel,
      `${first.completesLinks.length ? `Joining alone, it would complete ${first.completesLinks.length} link${first.completesLinks.length === 1 ? '' : 's'}: ${and(first.completesLinks.map(pair))}.` : 'No single holding completes a link by itself yet; this one adds the most spine.'} ${pct(f.committed.share)} of the mapped spine is on parcels with consent. It is outlined on the map.`);
    inviteReady();
  },
  commitments() {
    const c = got.commitments, ul = $('o-timeline');
    ul.replaceChildren(); ul.hidden = true;
    if (c.status !== 'ok') { box('commitments', '–', c.reasons?.[0] ?? 'The commitments could not be read.'); return; }
    const signed = c.parcels.filter(p => p.status === 'committed'), only = c.parcels.filter(p => p.status === 'consent-only'), s = c.summary;
    box('commitments', pct(s.share), (signed.length ? `${signed.length} parcel${signed.length === 1 ? ' has' : 's have'} an instrument and a term on record, holding ${ha(s.committedM2)} of ${ha(s.mappedSpineM2)} hectares of mapped spine and ${s.links.length} link${s.links.length === 1 ? '' : 's'}.` : 'No parcel has an instrument and a term on record, so nothing here is called committed.')
      + (only.length ? ` ${only.length} ${only.length === 1 ? 'has' : 'have'} consent with nothing signed: counted by the check, not called committed.` : '')
      + (s.reachesOldGrowthAgeM2 != null && signed.length ? ` ${ha(s.reachesOldGrowthAgeM2)} committed hectares reach old-growth age before their term ends.` : ''));
    for (const t of c.timeline) ul.append(html('li', '', `${t.year === c.asOf ? `Today (${t.year})` : `From ${t.year}, after ${and(t.ended)} end${t.ended.length === 1 ? 's' : ''}`}: ${ha(t.spineM2)} hectares, ${t.links.length} link${t.links.length === 1 ? '' : 's'}.`));
    ul.hidden = !signed.length;
  },
  shares() {
    const sh = got.shares, body = $('o-owners-body');
    body.replaceChildren();
    $('o-owners').hidden = false;
    if (sh.status !== 'ok') { $('o-owners-lede').textContent = sh.reasons?.[0] ?? 'The shares could not be measured.'; $('o-owners-note').textContent = ''; return; }
    const [lo, hi] = sh.band, word = {below: 'below the band', within: 'within the band', above: 'above the band'};
    const cell = (tr, text, th) => { const c = html(th ? 'th' : 'td', '', text); if (th) c.scope = 'row'; tr.append(c); return c; };
    const row = (p, label, total) => {
      const tr = html('tr', total ? 'total' : '');
      cell(tr, label, true); cell(tr, total ? '' : p.consent === 'covered' ? 'Yes' : 'No');
      for (const v of [p.areaM2, p.keptM2, p.spineM2, p.workingM2]) cell(tr, `${ha(v)} ha`);
      cell(tr, `${pct(p.share)}, ${word[p.band]}`).className = `band-${p.band}`;
      body.append(tr);
    };
    for (const p of sh.parcels.slice(0, 200)) row(p, p.parcel);
    row(sh.total, `All ${sh.total.parcels} parcels`, true);
    const above = sh.parcels.filter(p => p.band === 'above'), below = sh.parcels.filter(p => p.band === 'below');
    $('o-owners-lede').textContent = `Across all parcels ${pct(sh.total.share)} of the ground is kept, ${word[sh.total.band]} of ${pct(lo)} to ${pct(hi)}. `
      + (above.length ? `${above.length === 1 ? 'One parcel keeps' : `${above.length} parcels keep`} more than ${pct(hi)}: ${and(above.slice(0, 6).map(p => `${p.parcel} (${pct(p.share)})`))}${above.length > 6 ? ' and others' : ''}. A spine follows the land's own lines, so it does not fall evenly on owners.` : `No parcel keeps more than ${pct(hi)}.`)
      + (below.length ? ` ${below.length} ${below.length === 1 ? 'keeps' : 'keep'} less than ${pct(lo)}.` : '');
    $('o-owners-note').textContent = `Kept ground is retained habitat and core areas as mapped, before any treatment. The band is ${sh.bandFromFile ? 'the one the file records' : 'the DFM design band, a design choice and not a tested threshold'} (${sh.bandSource}). A share is ground, not value: it says nothing of timber volume, access, or what keeping the ground costs or earns. An owner asked for more than the band is the case for the co-op to share income or cost.${sh.parcels.length > 200 ? ` The first 200 of ${sh.parcels.length} parcels are listed.` : ''}`;
    inviteReady();
  },
};
// ---- Printed sheets ----
/** What the spine follows on this landscape, in the file's own terms: "the streams and ridges", "the shoreline and dunes". */
const LINE_WORDS = {ridge: 'ridges', valley: 'valleys', saddle: 'saddles', slope: 'slopes', contour: 'contours', swale: 'swales', escarpment: 'escarpments', moraine: 'moraines', terrace: 'terraces', shoreline: 'shoreline', levee: 'levees', dune: 'dunes', 'right-of-way': 'rights-of-way', 'field-margin': 'field margins', hedgerow: 'hedgerows'};
function followed() {
  const kinds = [...new Set(file.layers.connectors.map(f => LINE_WORDS[f.properties?.kind]).filter(Boolean))];
  const words = [...(file.layers.streams.length ? ['streams'] : []), ...kinds].slice(0, 4);
  return words.length ? `along the ${and(words)}` : 'across the land';
}
const today = () => { const d = new Date(), two = n => String(n).padStart(2, '0'); return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())}`; }; // the reader's own date
/** A copy of the map as it stands, for a printed sheet. */
function mapCopy(label) {
  const map = $('o-svg').cloneNode(true);
  map.removeAttribute('id'); map.removeAttribute('aria-labelledby'); map.removeAttribute('tabindex'); map.setAttribute('role', 'img'); map.setAttribute('aria-label', label);
  map.querySelector('title')?.remove(); map.querySelector('.l-sketch')?.replaceChildren();
  return map;
}
const sheet = (id, build) => { const a = $(id); a.replaceChildren(); const add = (name, text, cls) => { const n = html(name, cls, text); a.append(n); return n; }; build(add, a); };
const lines = (add, labels) => { const box = add('div', null, 'sign'); for (const l of labels) { const p = html('p', '', l); box.append(p); } };
function printSheet(id) { document.body.dataset.print = id; window.print(); }
window.addEventListener('afterprint', () => { delete document.body.dataset.print; });
/** The plan appendix: the check, its inputs and its limits on paper, for a forester to attach to a plan. */
function buildAppendix() {
  const {result, receipt, drafted} = got.check;
  const before = result.linkedBefore?.length ?? 0, after = result.linkedAfter?.length ?? 0, skip = new Set(plan.skip);
  sheet('o-appendix', (add, a) => {
    add('p', 'Dendritic Forest Management', 'sheet-eyebrow');
    add('h1', 'Corridor check: plan appendix');
    add('p', `${file.name}. Printed ${today()}.`, 'sheet-lede');
    add('h2', `Result: ${{pass: 'Pass', fail: 'Fail', incomplete: 'Incomplete'}[result.status]}`);
    add('p', $('o-status-note').textContent);
    a.append(mapCopy(`Map of ${file.name} with the plan as checked`));
    add('p', 'Dark green: retained habitat on parcels with consent. Pale green, dashed: retained habitat without consent. Tan: treatment units. Red: corridor lost under the plan.', 'mono');
    const ul = (title, items) => { if (!items.length) return; add('h3', title); const u = html('ul'); for (const t of items) u.append(html('li', '', t)); a.append(u); };
    ul('Reasons', result.reasons ?? []);
    ul('Warnings from the engine', result.warnings ?? []);
    if (result.status !== 'incomplete') {
      add('h3', 'Links between core areas');
      add('p', `${after} of ${before} hold after the plan.${(result.lostLinks ?? []).length ? ` Lost: ${and(result.lostLinks.map(l => `${pair(l)} (caused by ${and(l.causes)})`))}.` : ''}`);
      if (result.areas) add('p', `Retained habitat and cores: ${ha(result.areas.habitatBeforeM2)} hectares before the plan, ${ha(result.areas.habitatAfterM2)} after it.`);
    }
    const units = [...file.plan.treatments.map(u => ({id: u.id, text: `${u.intensity ?? 'treatment'}${u.permitted ? ', permitted light treatment' : ''}${u.period ? `, ${u.period}` : ''}`})), ...plan.added.filter(k => k.kind !== 'retained').map(k => ({id: k.id, text: `${SKETCH_KINDS[k.kind].label.toLowerCase()}, sketched on screen and not surveyed`}))];
    ul('Treatment units in the plan', units.filter(u => !skip.has(u.id)).map(u => `${u.id}: ${u.text}`));
    ul('Units in the file left out of this run', units.filter(u => skip.has(u.id)).map(u => u.id));
    const changed = Object.entries(plan.parcels).filter(([, c]) => c !== 'recorded');
    ul('Changed from the file for this run', [...changed.map(([id, c]) => `${id}: ${PARCEL_CHOICES.find(x => x.id === c)?.label ?? c}`), ...plan.added.filter(k => k.kind === 'retained').map(k => `${k.id}: retained habitat sketched on screen, not surveyed`), ...(drafted ? ['The spine was drafted by the engine from the file\'s stream and link lines.'] : [])]);
    add('h3', 'Parameters and their sources');
    const dl = html('dl');
    for (const p of receipt.parameters) dl.append(html('dt', '', p.name), html('dd', '', `${typeof p.value === 'object' ? JSON.stringify(p.value) : p.value}${p.source ? ` (source: ${p.source})` : ' (no source recorded)'}`));
    a.append(dl);
    add('h3', 'Receipt');
    add('p', `Engine ${receipt.engine}${receipt.spineEngine ? ` and ${receipt.spineEngine}` : ''}, bundled from ${receipt.bundledFrom}. Input checksum ${receipt.inputChecksum ?? 'none'}. Anyone with the Landscape Package and this engine version gets the same checksum and the same answer.`, 'mono');
    add('h3', 'What this does and does not establish');
    add('p', 'A pass means the mapped corridors stay connected at the minimum width after the plan. It does not establish that wildlife moves through them, that genes flow, that a stand is old growth, or that the plan meets any regulation. The check is as good as the layers it was given.');
    lines(add, ['Prepared by', 'Reviewed by', 'Date']);
  });
}
/** A one-page ask for the owner the build-out order names next. Needs the frontier and the shares. */
function inviteReady() {
  const first = got.frontier?.status === 'ok' ? got.frontier.frontier[0] : null;
  $('o-print-invite').hidden = !(first && got.shares?.status === 'ok');
}
function buildInvite() {
  const f = got.frontier, first = f.frontier[0], sh = got.shares, mine = sh.parcels.find(p => p.parcel === first.parcel);
  sheet('o-invite', (add, a) => {
    add('p', 'An invitation', 'sheet-eyebrow');
    add('h1', 'Would you keep a strip of your land as it is, so the old habitat stays connected?');
    add('p', `About ${first.parcel}, in ${file.name}. Prepared ${today()}.`, 'sheet-lede');
    add('h2', 'What is being built');
    add('p', `Your neighbors are keeping connected strips of old habitat ${followed()}, so that what remains of it is joined instead of cut off. The rest of each holding goes on being worked. So far, parcels holding ${pct(f.committed.share)} of the mapped strip have agreed.`);
    add('h2', 'Why your land matters');
    add('p', first.completesLinks.length
      ? `Your parcel sits where the strip continues${first.direction ? ` to the ${first.direction}` : ''}. If you joined, ${first.completesLinks.length === 1 ? 'one more pair of core areas would be joined' : `${first.completesLinks.length} more pairs of core areas would be joined`} through ground whose owners have agreed: ${and(first.completesLinks.map(pair))}. No other single owner would add as much today.`
      : `Your parcel sits where the strip continues${first.direction ? ` to the ${first.direction}` : ''}. Joining would not complete a link by itself yet, but it adds more of the strip than any other single owner would today.`);
    a.append(mapCopy(`Map of ${file.name}; ${first.parcel} is outlined`));
    add('p', `Your parcel, ${first.parcel}, is outlined with a dashed blue line. Dark green strips are on land whose owners have agreed; pale strips are proposed.`, 'mono');
    add('h2', 'What it would ask of you');
    if (mine) add('p', `On the map as drawn, ${ha(mine.keptM2)} of your ${ha(mine.areaM2)} hectares (${pct(mine.share)}) would be kept, and ${ha(mine.workingM2)} hectares would stay working ground. The design aims at ${pct(sh.band[0])} to ${pct(sh.band[1])} of the land overall; ${mine.band === 'above' ? 'your share would be above that, which is a reason to ask what the group offers in return' : mine.band === 'below' ? 'your share would be below that' : 'your share would be within it'}.`);
    add('p', 'The line on the map is a proposal. Where it runs on your land, how wide it is, and what you may still do inside it are for you to settle before you agree to anything.');
    add('h2', 'What nobody can promise you');
    add('p', 'That wildlife will use the strip, or that it will raise the yield of the ground beside it. Those are the aims; they have not been measured here. What can be shown is the map: which core areas are joined, and what is kept.');
    add('h2', 'Questions worth asking');
    const ul = html('ul'); for (const q of ['What would I sign, and for how long?', 'What may I still cut, thin or build inside the strip?', 'Is there income or cost-share for the ground I keep, and who holds it?', 'What happens if I sell, or change my mind?']) ul.append(html('li', '', q)); a.append(ul);
    lines(add, ['From', 'Contact']);
    add('p', `Drawn from the corridor check on ${file.name}; engine ${got.check.receipt.engine}, input ${String(got.check.receipt.inputChecksum ?? '').slice(0, 19)}…. A structural map, not a survey and not an offer.`, 'mono');
  });
}

// ---- Controls ----
$('o-file').addEventListener('change', e => openFile(e.target.files?.[0]));
const drop = $('o-drop');
for (const type of ['dragenter', 'dragover']) drop.addEventListener(type, e => { e.preventDefault(); drop.classList.add('dropping'); });
for (const type of ['dragleave', 'drop']) drop.addEventListener(type, e => { e.preventDefault(); drop.classList.remove('dropping'); });
drop.addEventListener('drop', e => openFile(e.dataTransfer?.files?.[0]));
$('o-draft').addEventListener('change', e => { plan = {...plan, draft: e.target.checked}; run(); });
$('o-elev-area').addEventListener('input', e => { $('o-elev-area-out').textContent = `${STREAM_HA[+e.target.value]} ha`; });
$('o-elev-area').addEventListener('change', e => { elev.streamAreaHa = STREAM_HA[+e.target.value]; reElevate(); });
$('o-elev-saddles').addEventListener('input', e => { $('o-elev-saddles-out').textContent = e.target.value; });
$('o-elev-saddles').addEventListener('change', e => { elev.saddles = +e.target.value; reElevate(); });
$('o-elev-ridges').addEventListener('change', e => { elev.ridges = e.target.checked; reElevate(); });
for (const kind of Object.keys(SKETCH_KINDS)) $(`o-sketch-${kind}`).addEventListener('click', () => startSketch(kind));
$('o-loops-go').addEventListener('click', askLoops);
$('o-loops-add').addEventListener('click', addLoops);
$('o-loops-clear').addEventListener('click', clearLoops);
$('o-sketch-finish').addEventListener('click', finishSketch);
$('o-sketch-undo').addEventListener('click', () => { if (sketch) { sketch.pts.pop(); sketch.cursor = sketch.pts.at(-1) ?? sketch.cursor; drawSketch(); } });
$('o-sketch-cancel').addEventListener('click', () => { endSketch(); $('o-sketch-note').textContent = 'Sketch cancelled.'; });
$('o-svg').addEventListener('click', e => { if (sketch) { const p = svgPoint(e); if (p) addCorner(p); } });
$('o-svg').addEventListener('pointermove', e => { if (sketch) { const p = svgPoint(e); if (p && inside(p)) { sketch.cursor = p; drawSketch(); } } });
$('o-svg').addEventListener('keydown', e => {
  if (!sketch) return;
  const step = (e.shiftKey ? 0.05 : 0.01) * fit.width, move = {ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step]}[e.key];
  if (move) { e.preventDefault(); sketch.cursor = [Math.max(0, Math.min(fit.width, sketch.cursor[0] + move[0])), Math.max(0, Math.min(fit.height, sketch.cursor[1] + move[1]))]; drawSketch(); }
  else if (e.key === ' ') { e.preventDefault(); addCorner([...sketch.cursor]); }
  else if (e.key === 'Enter') { e.preventDefault(); finishSketch(); }
  else if (e.key === 'Escape') { e.preventDefault(); endSketch(); $('o-sketch-note').textContent = 'Sketch cancelled.'; }
  else if (e.key === 'Backspace') { e.preventDefault(); sketch.pts.pop(); drawSketch(); }
});
for (const w of WANTS.filter(x => x !== 'loops')) $(`o-ask-${w}`).addEventListener('click', () => { asked.add(w); if (w === 'frontier') asked.add('shares'); run(); if (w === 'shares') $('o-owners').scrollIntoView({block: 'nearest'}); });
for (const id of ['o-download', 'o-download-result']) $(id).addEventListener('click', e => { if ($(id).getAttribute('aria-disabled')) e.preventDefault(); });
$('o-print').addEventListener('click', () => { if (!got.check) return; buildAppendix(); printSheet('o-appendix'); });
$('o-print-invite').addEventListener('click', () => { if (!(got.frontier?.frontier?.[0] && got.shares?.status === 'ok' && got.check)) return; buildInvite(); printSheet('o-invite'); });
spawn();
worker.postMessage({type: 'own-examples', seq: 0});
document.documentElement.classList.add('studio-on');
