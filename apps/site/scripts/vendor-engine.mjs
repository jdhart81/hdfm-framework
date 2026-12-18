// Bundle the DFM engine for the Design Studio: dfm-core and its fictional watershed fixture as
// one first-party browser module, src/vendor/dfm-engine.js. Run from a full checkout after
// `npm ci` in packages/dfm-core:  npm run vendor:engine
// The bundle is committed because the container build copies apps/site alone. The site tests
// compare its recorded engine version with packages/dfm-core when that package is present.
import {build} from 'esbuild';
import {readFile, writeFile} from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const core = path.join(root, '..', '..', 'packages', 'dfm-core');
const pkg = JSON.parse(await readFile(path.join(core, 'package.json'), 'utf8'));
const entry = [
  `export * from ${JSON.stringify(path.join(core, 'src', 'index.mjs'))};`,
  `export * as fixture from ${JSON.stringify(path.join(core, 'fixtures', 'watershed.mjs'))};`,
  `export const BUNDLED_FROM = ${JSON.stringify(`${pkg.name}@${pkg.version}`)};`,
].join('\n');
const out = await build({
  stdin: {contents: entry, resolveDir: core, loader: 'js'},
  bundle: true, format: 'esm', platform: 'browser', target: 'es2022', minify: true, write: false, legalComments: 'none',
});
const banner = `/* ${pkg.name}@${pkg.version} and its fictional watershed fixture, bundled with Turf.js (MIT) by scripts/vendor-engine.mjs. Do not edit. */\n`;
await writeFile(path.join(root, 'src', 'vendor', 'dfm-engine.js'), banner + out.outputFiles[0].text);
console.log(`Wrote src/vendor/dfm-engine.js (${Math.round(out.outputFiles[0].text.length / 1024)} kB) from ${pkg.name}@${pkg.version}.`);

// Example Landscape Packages for "Open your own landscape": the agent server's examples, so the page,
// the agent and the docs all show the same files. Bundled as a module because the site's security
// policy allows no network requests from scripts.
const EXAMPLES = ['watershed-lines', 'woodlot-clearcut', 'prairie-stepping-stones'];
const examples = [];
for (const id of EXAMPLES) {
  const e = JSON.parse(await readFile(path.join(core, '..', 'dfm-mcp', 'examples', `${id}.json`), 'utf8'));
  examples.push({id, about: e.about, package: e.package});
}
// One fictional landscape for each kind of ground the terrain tests cover (packages/dfm-core/fixtures/terrains.mjs).
const {TERRAINS} = await import(path.join(core, 'fixtures', 'terrains.mjs'));
const {toLandscapePackage} = await import(path.join(core, 'src', 'index.mjs'));
const TERRAIN_EXAMPLES = {
  plateau: ['Fictional dry plateau, no streams', 'Fictional karst plateau with no surface stream: a ridge, an escarpment and a dry valley join three cores in a ring.'],
  mountain: ['Fictional mountain valley', 'Fictional mountain valley: a stream climbs from a warm valley floor, a slope link runs on to a cold alpine core, and a contour link reaches the mid slope.'],
  coast: ['Fictional coast with a tidal inlet', 'Fictional coast: a shoreline link joins two cores across a 40 m tidal inlet, crossed only within the recorded 60 m crossing distance; a dune link runs inland.'],
  delta: ['Fictional delta', 'Fictional delta: the river splits into two channels that rejoin, so the streams themselves make a loop; levee links reach a core on each bank.'],
  lakes: ['Fictional lake country', 'Fictional glaciated lake country: a moraine and a terrace carry the spine round a lake; an island core in the lake is reached by nothing.'],
};
const SOURCE = {title: 'Fictional landscape from the dfm-core terrain fixtures', notes: 'Not a real place. For learning the method only.'};
for (const [id, [name, about]] of Object.entries(TERRAIN_EXAMPLES)) {
  const input = TERRAINS[id]();
  const layers = ['parcels', 'coreAreas', 'retained', 'roads', 'water', 'crossings', 'treatments', 'streams', 'connectors'];
  examples.push({id: `terrain-${id}`, about, package: toLandscapePackage(input, {name, generator: 'dfm-core fixtures', created: '2026-12-17T00:00:00.000Z', sources: Object.fromEntries(layers.filter(k => input[k]?.length).map(k => [k, SOURCE]))})});
}
const text = `/* Example DFM Landscape Packages from packages/dfm-mcp/examples, written by scripts/vendor-engine.mjs. Fictional places. Do not edit. */\nexport const EXAMPLES = ${JSON.stringify(examples)};\n`;
await writeFile(path.join(root, 'src', 'vendor', 'dfm-examples.js'), text);
console.log(`Wrote src/vendor/dfm-examples.js (${Math.round(text.length / 1024)} kB): ${examples.map(e => e.id).join(', ')}.`);
