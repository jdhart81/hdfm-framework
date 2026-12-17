// Bundle what the home-page globe needs into one first-party module, src/vendor/globe-kit.js:
// the d3-geo projection functions (ISC), topojson-client (ISC) and the 1:110m land outline from
// world-atlas (ISC; Natural Earth, public domain).   npm run vendor:globe
// The bundle is committed because the site makes no third-party requests at run time.
import {build} from 'esbuild';
import {writeFile} from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const entry = `
export {geoOrthographic, geoPath, geoGraticule10, geoDistance, geoContains} from 'd3-geo';
import {feature} from 'topojson-client';
import world from 'world-atlas/land-110m.json';
export const land = feature(world, world.objects.land);
`;
const out = await build({stdin: {contents: entry, resolveDir: root, loader: 'js'}, bundle: true, format: 'esm', platform: 'browser', target: 'es2022', minify: true, write: false, legalComments: 'none'});
await writeFile(path.join(root, 'src', 'vendor', 'globe-kit.js'), '/* d3-geo and topojson-client (ISC, Mike Bostock) with the world-atlas 1:110m land outline (Natural Earth, public domain), bundled by scripts/vendor-globe.mjs. Do not edit. */\n' + out.outputFiles[0].text);
console.log(`Wrote src/vendor/globe-kit.js (${Math.round(out.outputFiles[0].text.length / 1024)} kB).`);
