// Make one design into a single private file: node scripts/design-file.mjs <design.json> <image folder> <out.html> ["Prepared for"]
// The descriptor and images of a client's design live outside this repository and are never committed.
import {readFile, writeFile} from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {build} from 'esbuild';
import {designFile} from './design-page.mjs';
const [, , json, imgDir, out, preparedFor = ''] = process.argv;
if (!json || !imgDir || !out) { console.error('Usage: node scripts/design-file.mjs <design.json> <image folder> <out.html> ["Prepared for"]'); process.exit(2); }
const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const d = JSON.parse(await readFile(json, 'utf8'));
const images = {};
for (const f of [d.heights, d.plan, d.ground, ...(d.forest ? [d.forest.image, d.forest.sectionImage, d.forest.rotationImage].filter(Boolean) : []), ...(d.income ? [d.income.image] : [])]) images[f] = `data:image/${f.endsWith('.png') ? 'png' : 'jpeg'};base64,${(await readFile(path.join(imgDir, path.basename(f)))).toString('base64')}`;
const bundle = await build({entryPoints: [path.join(root, 'src/js/design.js')], bundle: true, format: 'esm', minify: true, write: false, target: 'es2022'});
await writeFile(out, designFile(d, {images, script: bundle.outputFiles[0].text, preparedFor}));
console.log(`Wrote ${out}`);
