// A globe on a canvas: Earth with a small branching network growing in each forest region.
// An illustration of what the method is building toward, not a map: see globe-net.js.
// Makes no network requests, pauses off screen, and stands still for visitors who ask for
// reduced motion. Used by the home-page hero (globe.js) and the zoom through the scales (zoom.js).
import {geoOrthographic, geoPath, geoGraticule10, geoDistance, geoContains, land} from '../vendor/globe-kit.js';
import {networks} from './globe-net.js';

const nets = networks(p => geoContains(land, p));
const graticule = geoGraticule10();
const COLORS = {ocean: '#17312a', rim: '#0f241e', grid: 'rgba(196,210,162,.10)', land: '#33543a', coast: 'rgba(196,210,162,.35)', link: '#c4d2a2', loop: '#f6d36b', node: '#fbfbf8', halo: 'rgba(246,211,107,.28)'};
const GROW_S = 12, TURN_S = 150; // seconds for every network to finish growing; seconds per rotation
const clampLat = v => Math.max(-70, Math.min(70, v));
const ease = t => t * t * (3 - 2 * t);

/**
 * @param {HTMLCanvasElement} canvas
 * @param {{rotation?: [number, number], zoom?: number, spin?: boolean, grow?: boolean, drag?: boolean}} [options]
 *   rotation is d3's [lambda, phi]: the view is centered on [-lambda, -phi]. grow: false shows every network complete.
 * @returns {{setView(view: {rotation?, zoom?, spin?}, ms?: number): void, restart(): void}}
 */
/** Largest globe drawn, in CSS pixels. */
export const MAX_SIZE = 1000;

export function createGlobe(canvas, {rotation = [62, -22], zoom = 1, spin = true, grow = true, drag = true} = {}) {
  const ctx = canvas.getContext('2d');
  const still = matchMedia('(prefers-reduced-motion: reduce)');
  const projection = geoOrthographic().clipAngle(90).precision(0.4);
  const path = geoPath(projection, ctx);
  let size = 0, dpr = 1, dragging = null, visible = false, started = performance.now(), last = started, raf = 0, move = null;

  const grown = now => (!grow || still.matches ? 1 : Math.min(1, (now - started) / 1000 / GROW_S));

  function draw(now) {
    const g = grown(now);
    projection.rotate(rotation).translate([size / 2, size / 2]).scale((size / 2 - 6) * zoom);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size, size);
    ctx.save();
    // Zoomed in, the sphere is larger than the canvas: keep the picture inside a disc.
    ctx.beginPath(); ctx.arc(size / 2, size / 2, size / 2 - 1, 0, 7); ctx.clip();
    ctx.beginPath(); path({type: 'Sphere'}); ctx.fillStyle = COLORS.ocean; ctx.fill();
    ctx.beginPath(); path(graticule); ctx.lineWidth = 0.6; ctx.strokeStyle = COLORS.grid; ctx.stroke();
    ctx.beginPath(); path(land); ctx.fillStyle = COLORS.land; ctx.fill(); ctx.lineWidth = 0.6; ctx.strokeStyle = COLORS.coast; ctx.stroke();
    const centre = [-rotation[0], -rotation[1]], scale = (size / 520) * Math.sqrt(zoom);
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
    ctx.restore();
    ctx.beginPath(); ctx.arc(size / 2, size / 2, size / 2 - 2, 0, 7); ctx.lineWidth = 2; ctx.strokeStyle = COLORS.rim; ctx.stroke();
  }

  function fit() {
    const box = canvas.getBoundingClientRect();
    if (!box.width) return;
    // Never let the drawing size feed the layout size: if the stylesheet is missing or old, a canvas whose
    // pixel size sets its own width would double on every pass on a high-density screen. Bounded twice over.
    const next = Math.min(Math.round(box.width), MAX_SIZE);
    const nextDpr = Math.min(window.devicePixelRatio || 1, 2);
    if (next === size && nextDpr === dpr && canvas.width === Math.round(size * dpr)) return;
    dpr = nextDpr; size = next;
    canvas.width = canvas.height = Math.round(size * dpr);
    draw(performance.now());
  }
  function frame(now) {
    raf = 0;
    if (move) {
      const t = Math.min(1, (now - move.t0) / move.ms), k = ease(t);
      rotation = [move.from.rotation[0] + move.turn * k, move.from.rotation[1] + (move.to.rotation[1] - move.from.rotation[1]) * k];
      zoom = move.from.zoom + (move.to.zoom - move.from.zoom) * k;
      if (t === 1) move = null;
    } else if (spin && !dragging && !still.matches) rotation = [rotation[0] + ((now - last) / 1000) * (360 / TURN_S), rotation[1]];
    last = now;
    draw(now);
    if (visible && (move || (!still.matches && (spin || grown(now) < 1)))) raf = requestAnimationFrame(frame);
  }
  function wake() { if (!raf && visible) { last = performance.now(); raf = requestAnimationFrame(frame); } }

  if (drag) {
    // Drag, or use the arrow keys, to turn the globe.
    canvas.addEventListener('pointerdown', e => { dragging = {x: e.clientX, y: e.clientY, r: [...rotation]}; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener('pointermove', e => {
      if (!dragging) return;
      const k = 180 / ((size || 1) * zoom);
      rotation = [dragging.r[0] + (e.clientX - dragging.x) * k, clampLat(dragging.r[1] - (e.clientY - dragging.y) * k)];
      if (still.matches || !spin) draw(performance.now());
    });
    for (const type of ['pointerup', 'pointercancel']) canvas.addEventListener(type, () => { dragging = null; });
    canvas.addEventListener('keydown', e => {
      const step = {ArrowLeft: [-12, 0], ArrowRight: [12, 0], ArrowUp: [0, 8], ArrowDown: [0, -8]}[e.key];
      if (!step) return;
      e.preventDefault();
      rotation = [rotation[0] + step[0], clampLat(rotation[1] + step[1])];
      draw(performance.now());
    });
  }
  canvas.style.maxWidth = '100%'; canvas.style.height = 'auto';
  new ResizeObserver(fit).observe(canvas);
  new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; if (visible) wake(); }).observe(canvas);
  still.addEventListener('change', () => { draw(performance.now()); wake(); });
  fit();

  return {
    /** Move to a view over `ms` milliseconds, turning the short way round; at once under reduced motion. */
    setView(view, ms = 1400) {
      const to = {rotation: view.rotation ?? rotation, zoom: view.zoom ?? zoom};
      if (view.spin != null) spin = view.spin;
      const turn = ((to.rotation[0] - rotation[0]) % 360 + 540) % 360 - 180;
      if (still.matches || !ms || !size) { rotation = [rotation[0] + turn, to.rotation[1]]; zoom = to.zoom; move = null; draw(performance.now()); wake(); return; }
      move = {from: {rotation: [...rotation], zoom}, to, turn, t0: performance.now(), ms};
      wake();
    },
    restart() { started = performance.now(); wake(); },
  };
}
