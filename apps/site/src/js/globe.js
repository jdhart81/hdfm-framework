// The home-page globe: Earth turning, with a small branching network growing in each forest
// region. An illustration of what the method is building toward, not a map: see globe-net.js.
// Draws on a canvas, makes no network requests, and stands still for visitors who ask for
// reduced motion. Without this script the hero shows the watershed illustration instead.
import {geoOrthographic, geoPath, geoGraticule10, geoDistance, geoContains, land} from '../vendor/globe-kit.js';
import {networks} from './globe-net.js';

const canvas = document.getElementById('globe');
const ctx = canvas.getContext('2d');
const still = matchMedia('(prefers-reduced-motion: reduce)');
const nets = networks(p => geoContains(land, p));
const graticule = geoGraticule10();
const COLORS = {ocean: '#17312a', rim: '#0f241e', grid: 'rgba(196,210,162,.10)', land: '#33543a', coast: 'rgba(196,210,162,.35)', link: '#c4d2a2', loop: '#f6d36b', node: '#fbfbf8', halo: 'rgba(246,211,107,.28)'};
const GROW_S = 12, TURN_S = 150; // seconds for every network to finish growing; seconds per rotation
let size = 0, dpr = 1, rotation = [62, -22], dragging = null, visible = true, started = performance.now(), last = started, raf = 0;
const projection = geoOrthographic().clipAngle(90).precision(0.4);
const path = geoPath(projection, ctx);

function fit() {
  const box = canvas.getBoundingClientRect();
  dpr = Math.min(window.devicePixelRatio || 1, 2); size = Math.round(box.width);
  canvas.width = canvas.height = Math.round(size * dpr);
  projection.translate([size / 2, size / 2]).scale(size / 2 - 6);
  draw(performance.now());
}

/** How much of the picture has grown: all of it at once when motion is reduced. */
const grown = now => (still.matches ? 1 : Math.min(1, (now - started) / 1000 / GROW_S));

function draw(now) {
  const g = grown(now);
  projection.rotate(rotation);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, size, size);
  ctx.beginPath(); path({type: 'Sphere'}); ctx.fillStyle = COLORS.ocean; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = COLORS.rim; ctx.stroke();
  ctx.beginPath(); path(graticule); ctx.lineWidth = 0.6; ctx.strokeStyle = COLORS.grid; ctx.stroke();
  ctx.beginPath(); path(land); ctx.fillStyle = COLORS.land; ctx.fill(); ctx.lineWidth = 0.6; ctx.strokeStyle = COLORS.coast; ctx.stroke();
  const centre = [-rotation[0], -rotation[1]], scale = size / 520;
  nets.forEach((net, k) => {
    if (geoDistance(net.center, centre) > 1.75) return; // well behind the limb
    // Regions start one after another, so the picture spreads across the Earth as it turns.
    const local = Math.max(0, Math.min(1, (g * nets.length - k * 0.55) / (nets.length * 0.45)));
    const shown = local * net.edges.length;
    net.edges.forEach((e, i) => {
      const part = Math.max(0, Math.min(1, shown - i));
      if (!part) return;
      const a = net.nodes[e.a], b = net.nodes[e.b], end = [a[0] + (b[0] - a[0]) * part, a[1] + (b[1] - a[1]) * part];
      ctx.beginPath(); path({type: 'LineString', coordinates: [a, end]});
      ctx.lineWidth = (e.loop ? 1.3 : 1.9) * scale; ctx.strokeStyle = e.loop ? COLORS.loop : COLORS.link; ctx.lineCap = 'round'; ctx.stroke();
    });
    const reached = new Set([net.edges[0]?.a]);
    net.edges.forEach((e, i) => { if (shown - i >= 1) { reached.add(e.a); reached.add(e.b); } });
    net.nodes.forEach((p, i) => {
      if (geoDistance(p, centre) > Math.PI / 2 - 0.02) return;
      const [x, y] = projection(p), on = reached.has(i) && local > 0;
      if (on) { ctx.beginPath(); ctx.arc(x, y, 4.6 * scale, 0, 7); ctx.fillStyle = COLORS.halo; ctx.fill(); }
      ctx.beginPath(); ctx.arc(x, y, (on ? 2.1 : 1.5) * scale, 0, 7); ctx.fillStyle = on ? COLORS.node : COLORS.link; ctx.globalAlpha = on ? 1 : 0.55; ctx.fill(); ctx.globalAlpha = 1;
    });
  });
}

function frame(now) {
  raf = 0;
  if (!dragging && !still.matches) rotation = [rotation[0] + ((now - last) / 1000) * (360 / TURN_S), rotation[1]];
  last = now;
  draw(now);
  if (visible && !still.matches) raf = requestAnimationFrame(frame);
}
function wake() { if (!raf && visible) { last = performance.now(); raf = requestAnimationFrame(frame); } }

// Drag, or use the arrow keys, to turn the globe.
canvas.addEventListener('pointerdown', e => { dragging = {x: e.clientX, y: e.clientY, r: [...rotation]}; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener('pointermove', e => {
  if (!dragging) return;
  const k = 180 / (size || 1);
  rotation = [dragging.r[0] + (e.clientX - dragging.x) * k, Math.max(-70, Math.min(70, dragging.r[1] - (e.clientY - dragging.y) * k))];
  if (still.matches) draw(performance.now());
});
for (const type of ['pointerup', 'pointercancel']) canvas.addEventListener(type, () => { dragging = null; });
canvas.addEventListener('keydown', e => {
  const step = {ArrowLeft: [-12, 0], ArrowRight: [12, 0], ArrowUp: [0, 8], ArrowDown: [0, -8]}[e.key];
  if (!step) return;
  e.preventDefault();
  rotation = [rotation[0] + step[0], Math.max(-70, Math.min(70, rotation[1] + step[1]))];
  draw(performance.now());
});
new ResizeObserver(fit).observe(canvas);
new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; if (visible) wake(); }).observe(canvas);
still.addEventListener('change', () => { draw(performance.now()); wake(); });
document.documentElement.classList.add('globe-on');
fit();
wake();
