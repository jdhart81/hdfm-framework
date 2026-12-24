// The mapping service page: start the 3D valley model and wire its controls.
import {terrainViewer} from './terrain3d.js';

const $ = id => document.getElementById(id);
const canvas = $('valley-3d'), status = $('valley-status');
try {
  const viewer = await terrainViewer(canvas, {
    heights: '/img/mad-river-heights.png',
    box: [-72.945, 44.02, -72.685, 44.31],
    maps: {plan: '/img/mad-river-plan.jpg', ground: '/img/mad-river-ground.jpg'},
    lift: 2,
    onFirstFrame: mesh => {
      $('valley-flat').hidden = true; canvas.hidden = false; $('valley-controls').hidden = false;
      status.textContent = `Drag to turn. The ground is ${Math.round(mesh.wKm)} km by ${Math.round(mesh.hKm)} km and rises from ${Math.round(mesh.lowM)} m to ${Math.round(mesh.highM).toLocaleString('en-US')} m; heights are drawn twice as tall as they are.`;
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
