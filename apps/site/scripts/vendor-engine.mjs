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
const text = `/* Example DFM Landscape Packages from packages/dfm-mcp/examples, written by scripts/vendor-engine.mjs. Fictional places. Do not edit. */\nexport const EXAMPLES = ${JSON.stringify(examples)};\n`;
await writeFile(path.join(root, 'src', 'vendor', 'dfm-examples.js'), text);
console.log(`Wrote src/vendor/dfm-examples.js (${Math.round(text.length / 1024)} kB): ${EXAMPLES.join(', ')}.`);
