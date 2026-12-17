// The home-page hero: a turning globe. Without this script the hero shows the watershed illustration.
import {createGlobe} from './globe-view.js';
createGlobe(document.getElementById('globe'));
document.documentElement.classList.add('globe-on');
