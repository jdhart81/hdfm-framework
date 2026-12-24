// The landscape page: run the engine on its fictional watershed and draw what it returns
// (landscape-engine.js, rules LP1 to LP4). Nothing here makes a network request.
import * as engine from '../vendor/dfm-engine.js';
import {extentOf, projector, pathOf} from './map-fit.js';
import {landscapeDemo, landscapeFigures} from './landscape-engine.js';

const SVG = 'http://www.w3.org/2000/svg';
const $ = id => document.getElementById(id);
const el = (name, attrs = {}) => { const n = document.createElementNS(SVG, name); for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v); return n; };

function draw() {
  const demo = landscapeDemo(engine);
  const {base, plan, loops, tie, patch} = demo;
  const svg = $('l-map');
  const fit = projector(extentOf([...base.parcels, ...base.streams, patch]), {width: 560, pad: 16});
  svg.setAttribute('viewBox', `0 0 ${fit.width} ${fit.height}`);
  const group = (cls, features) => {
    const g = el('g', {class: cls});
    for (const f of features) g.append(el('path', {d: pathOf(f.geometry, fit.toXY)}));
    svg.append(g);
    return g;
  };
  const woodlots = group('l-woodlots', base.parcels);
  group('l-plan', plan.features);
  group('l-streams', base.streams);
  const loopLinks = group('l-loops', loops.links);
  const ties = el('g', {class: 'l-tie-group'});
  svg.append(ties);
  const patchG = el('g', {class: 'l-patch'}); patchG.append(el('path', {d: pathOf(patch.geometry, fit.toXY)}));
  const tieG = el('g', {class: 'l-ties'});
  for (const f of tie.links) tieG.append(el('path', {d: pathOf(f.geometry, fit.toXY), class: f.properties.purpose === 'tie' ? 'tie' : 'second'}));
  ties.append(patchG, tieG);

  const n = landscapeFigures(demo);
  $('l-plan').textContent = `A band of forest along all ${n.lines} stream lines: ${n.planHa} ha, ${n.planPct}% of the ${n.landscapeHa} ha landscape. It crosses all ${n.woodlots} woodlots.`;
  $('l-weak').textContent = `It is a tree. All ${n.singleBefore} lines are a single way out: one break could cut off up to ${n.exposureBefore} ha of corridor.`;
  $('l-loops').textContent = `${n.links} links between branches (${n.linkKm} km) leave ${n.singleAfter} single way out and ${n.exposureAfter} ha at risk. The plan then covers ${n.pctAfter}% of the landscape, inside the 20 to 30 percent band.`;
  $('l-tie').textContent = n.patchState === 'tied'
    ? `A ${n.patchHa} ha patch the plan does not reach is tied in by a ${n.tieM} m link${n.secondM ? `, with a second way out of ${n.secondM} m` : ''}.`
    : 'The patch is already reached by the plan.';
  $('l-facts').hidden = false;
  $('l-status').textContent = `Drawn by ${engine.BUNDLED_FROM} in your browser.`;

  const bind = (id, node) => { const box = $(id); const set = () => { node.toggleAttribute('hidden', !box.checked); }; box.addEventListener('change', set); set(); };
  bind('l-show-loops', loopLinks);
  bind('l-show-tie', ties);
  bind('l-show-woodlots', woodlots);
}

try { draw(); } catch (e) {
  $('l-status').textContent = 'The engine could not run in this browser. The method is described in words on the method page.';
  console.error(e);
}
