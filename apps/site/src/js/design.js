// A design page: start the 3D model the page describes and wire its controls. Everything the
// model needs is written on the canvas as data attributes, so one module serves every design.
// Invariants (tests in test/site.test.mjs):
//  DP1 the page is complete without this module: the flat map, the figures and the limits are
//      in the HTML, and the model replaces the flat map only once its first frame is drawn;
//  DP2 the module makes no network request beyond the three images the canvas names.
import {terrainViewer} from './terrain3d.js';

/** The viewer's settings, read from a canvas's data attributes. Throws on a box that is not four numbers. */
export function settingsOf(data) {
  const box = String(data.box ?? '').split(',').map(Number);
  if (box.length !== 4 || box.some(v => !Number.isFinite(v)) || box[0] >= box[2] || box[1] >= box[3]) throw new Error('The design page names no valid box.');
  const lift = Number(data.lift);
  if (!(lift >= 1 && lift <= 40)) throw new Error('The design page names no valid lift.');
  return {heights: data.heights, box, maps: {plan: data.plan, ground: data.ground}, lift, datum: data.datum === 'low' ? 'low' : 'sea'};
}

if (typeof document !== 'undefined') {
  const $ = id => document.getElementById(id);
  const canvas = $('valley-3d'), status = $('valley-status');
  try {
    const viewer = await terrainViewer(canvas, {
      ...settingsOf(canvas.dataset),
      onFirstFrame: mesh => {
        $('valley-flat').hidden = true; canvas.hidden = false; $('valley-controls').hidden = false;
        status.textContent = `Drag to turn. The ground is ${Math.round(mesh.wKm)} km by ${Math.round(mesh.hKm)} km and rises from ${Math.round(mesh.lowM)} m to ${Math.round(mesh.highM).toLocaleString('en-US')} m; ${canvas.dataset.note}.`;
      },
    });
    $('valley-plan').addEventListener('change', e => viewer.show(e.target.checked ? 'plan' : 'ground'));
    $('valley-in').addEventListener('click', () => viewer.zoom(0.8));
    $('valley-out').addEventListener('click', () => viewer.zoom(1.25));
    $('valley-left').addEventListener('click', () => viewer.turn(0.35));
    $('valley-right').addEventListener('click', () => viewer.turn(-0.35));
  } catch (e) {
    status.textContent = 'The 3D model could not start in this browser, so the flat map is shown.';
    console.error(e);
  }
}
