// The zoom through the scales on the home page: tree, woodlot and watershed are drawings; region,
// continent and Earth are the globe at three distances. tour.js selects the step; this file moves
// the globe to match. Illustration of the aim, as the page says beside it.
import {createGlobe} from './globe-view.js';

const zoom = document.getElementById('zoom');
// Centered on the northeastern forest region the example watershed stands in for.
const VIEWS = {3: {rotation: [74, -44], zoom: 5.2, spin: false}, 4: {rotation: [92, -42], zoom: 1.9, spin: false}, 5: {rotation: [78, -24], zoom: 1, spin: true}};
const globe = createGlobe(document.getElementById('zoom-globe'), {...VIEWS[3], grow: false, drag: false});
zoom.addEventListener('tourstep', ({detail}) => { const view = VIEWS[detail.step]; if (view) globe.setView(view, 1600); });
