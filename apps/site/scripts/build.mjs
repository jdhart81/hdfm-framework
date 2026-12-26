// Build the static site into dist/: front matter + includes. Pages are complete without JavaScript;
// the Design Studio and the break-even calculator add first-party modules named in front matter.
import {readFile, writeFile, mkdir, rm, cp, readdir} from 'node:fs/promises';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {designPage, designIndex} from './design-page.mjs';
const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const src = path.join(root, 'src'), dist = path.join(root, 'dist');
const config = JSON.parse(await readFile(path.join(root, 'site.config.json'), 'utf8'));
// The origin is set only in site.config.json: an https scheme and host, no path or trailing slash.
if (!/^https:\/\/[a-z0-9.-]+$/.test(config.origin)) throw new Error('site.config.json: origin must be https://host with no path');
if (!/^https:\/\/[a-z0-9.-]+\/$/.test(config.vergecommon ?? '')) throw new Error('site.config.json: vergecommon must be https://host/');
// VergeCommon's woodland page says whether woodland projects are open, so this site never has to;
// its #first-woodlot section is the Unbroken Woods pilot contact.
const vergecommonWoodland = new URL('woodland/', config.vergecommon).href;
const read = f => readFile(path.join(src, f), 'utf8');
/**
 * One short hash of every stylesheet and script in the release. It goes on the stylesheet and entry-script
 * addresses, so a page can only ever be drawn with the styles and scripts it was built with, whatever a
 * browser has kept from an earlier release.
 */
async function releaseVersion() {
  const h = createHash('sha256');
  h.update(await readFile(path.join(src, 'styles.css')));
  for (const dir of ['js', 'vendor', 'img']) for (const f of (await readdir(path.join(src, dir))).sort()) { h.update(f); h.update(await readFile(path.join(src, dir, f))); }
  return h.digest('hex').slice(0, 10);
}
const VERSION = await releaseVersion();
const [head, foot] = await Promise.all([read('partials/head.html'), read('partials/foot.html')]);
/** Front matter `scripts`: space-separated first-party module paths under /js/. Nothing else can be loaded. */
function scripts(list, page) {
  return (list ?? '').split(/\s+/).filter(Boolean).map(src => {
    if (!/^\/js\/[\w-]+\.js$/.test(src)) throw new Error(`${page}: script ${src} must be a first-party module under /js/`);
    return `<script type="module" src="${src}?v=${VERSION}"></script>\n`;
  }).join('');
}
const esc = s => s.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;');

/**
 * Expand <!--#include name.html key=value ...--> directives, recursively (depth <= 3).
 * Arguments replace {{arg:key}} inside the included partial before its own includes
 * expand, so one partial can be included several times with unique IDs.
 */
async function expand(text, depth = 0) {
  if (depth > 3) throw new Error('Includes nest more than 3 deep.');
  let out = '', last = 0;
  for (const m of text.matchAll(/<!--#include ([\w.-]+)((?: [\w-]+=[\w-]+)*)-->/g)) {
    let part = await read('partials/' + m[1]);
    for (const [, k, v] of m[2].matchAll(/ ([\w-]+)=([\w-]+)/g)) part = part.replaceAll(`{{arg:${k}}}`, v);
    if (part.includes('{{arg:')) throw new Error(`${m[1]}: an {{arg:...}} placeholder has no value in this include.`);
    out += text.slice(last, m.index) + await expand(part, depth + 1);
    last = m.index + m[0].length;
  }
  return out + text.slice(last);
}

async function pages(dir = src, rel = '') {
  const out = [];
  for (const e of await readdir(dir, {withFileTypes: true})) {
    if (e.name === 'partials') continue;
    if (e.isDirectory()) out.push(...await pages(path.join(dir, e.name), path.join(rel, e.name)));
    else if (e.name.endsWith('.html')) out.push(path.join(rel, e.name));
  }
  return out;
}

await rm(dist, {recursive: true, force: true});
await mkdir(path.join(dist, 'fonts'), {recursive: true});
const urls = [];
/** Write one page: the shared head and foot round a body, with every placeholder filled. */
async function emit(page, meta, body) {
  const nav = k => (meta.nav === k ? ' aria-current="page"' : '');
  const html = (head + body + foot)
    .replaceAll('{{title}}', esc(meta.title)).replaceAll('{{description}}', esc(meta.description)).replaceAll('{{path}}', meta.path)
    .replaceAll('{{nav-check}}', nav('check')).replaceAll('{{nav-unbroken}}', nav('unbroken')).replaceAll('{{nav-format}}', nav('format')).replaceAll('{{nav-mapping}}', nav('mapping')).replaceAll('{{nav-landscape}}', nav('landscape'))
    .replaceAll('{{version}}', VERSION).replaceAll('{{nav-why}}', nav('why')).replaceAll('{{nav-studio}}', nav('studio')).replaceAll('{{nav-system}}', nav('system')).replaceAll('{{nav-method}}', nav('method')).replaceAll('{{scripts}}', scripts(meta.scripts, page))
    .replaceAll('{{vergecommon}}', esc(config.vergecommon))
    .replaceAll('{{vergecommon-woodland}}', esc(vergecommonWoodland)).replaceAll('{{vergecommon-first-woodlot}}', esc(vergecommonWoodland + '#first-woodlot'))
    // The 404 page is served for every missing address: never indexed, no canonical.
    .replaceAll('{{canonical}}', page === '404.html' ? '<meta name="robots" content="noindex">' : `<link rel="canonical" href="${config.origin}${meta.path}">`);
  if (/\{\{[\w-]+\}\}/.test(html)) throw new Error(`${page}: unreplaced placeholder`);
  await mkdir(path.join(dist, path.dirname(page)), {recursive: true});
  await writeFile(path.join(dist, page), html);
  if (page !== '404.html') urls.push(config.origin + meta.path);
}
for (const page of await pages()) {
  const raw = await read(page);
  const m = raw.match(/^---\n([\s\S]*?)\n---\n/);
  if (!m) throw new Error(`${page}: missing front matter`);
  const meta = Object.fromEntries(m[1].split('\n').map(l => [l.slice(0, l.indexOf(':')).trim(), l.slice(l.indexOf(':') + 1).trim()]));
  await emit(page, meta, await expand(raw.slice(m[0].length)));
}
// Design pages: one per descriptor in designs/, and a list of them (scripts/design-page.mjs, DS1 to DS3).
const designs = [];
for (const f of (await readdir(path.join(root, 'designs'))).filter(f => f.endsWith('.json')).sort()) {
  const d = JSON.parse(await readFile(path.join(root, 'designs', f), 'utf8'));
  if (d.slug + '.json' !== f) throw new Error(`designs/${f}: the file name must be the slug.`);
  designs.push(d);
}
designs.sort((a, b) => (a.order ?? 99) - (b.order ?? 99));
for (const d of designs) { const {meta, body} = designPage(d); await emit(`designs/${d.slug}/index.html`, meta, body); }
{ const {meta, body} = designIndex(designs); await emit('designs/index.html', meta, body); }
for (const f of ['styles.css', 'favicon.svg']) await cp(path.join(src, f), path.join(dist, f));
// First-party modules and the bundled engine (scripts/vendor-engine.mjs). No third-party requests at run time.
// img: the pictures a page shows, served by this site (the Mad River model's heights and maps).
for (const d of ['js', 'vendor', 'img']) await cp(path.join(src, d), path.join(dist, d), {recursive: true});
// llms.txt: where a language model or agent should look, in the llms.txt layout (one H1, a summary
// quote, then sections of links). The origin and VergeCommon address come from site.config.json.
const repo = 'https://github.com/jdhart81/hdfm-framework';
await writeFile(path.join(dist, 'llms.txt'), [
  '# Dendritic Forest Management',
  '',
  '> Open-source (MIT) landscape planning that keeps working woods connected. The dfm-core engine checks a treatment or harvest plan against a landscape\'s retained corridors and reports which links between core areas it would break, and drafts an old-growth spine along streams, valleys and ridges that never counts a plantation as old growth. It checks structural connectivity only: it does not establish species movement, genetic exchange, regulatory compliance or old-growth condition.',
  '',
  'Agents: help a person understand the method, prepare a Landscape Package, or reproduce a check. Say what the check establishes and nothing more. dfm-core is on npm as @viridisconservation/dfm-core, and the MCP server runs with npx -y @viridisconservation/dfm-mcp; both are experimental 0.x releases. Plans for real land are run by the person or their forester, and woodland co-ops run them through VergeCommon.',
  '',
  '## Method and data',
  '',
  `- [The method](${config.origin}/): what the corridor check and the old-growth spine do, and what they do not establish`,
  `- [How the system works](${config.origin}/system/): the method as five layers (atlas, design, commit, pay, prove), which of them run today and which are still a design, shown on a fictional watershed`,
  `- [The landscape plan](${config.origin}/landscape/): the corridor plan drawn over a whole fictional watershed before anyone joins, with second ways round the stream network and a tie for a patch off the plan, run in the browser by dfm-core`,
  `- [The mapping service](${config.origin}/mapping/): commission a corridor design for a real landscape or ownership in any biome (forest, prairie, savanna, coast, dry country); prices; a 3D model of a reviewed design for the whole Mad River watershed in Vermont`,
  `- [Designs](${config.origin}/designs/): corridor designs with a page of their own, each a 3D model with its figures and limits; today two Viridis examples on public layers, a forested mountain watershed in Vermont and a tallgrass prairie unit in Kansas; a client's design is private unless the client agrees in writing to publish it`,
  `- [Why a spine](${config.origin}/why/): the working thesis for retaining 20 to 30 percent of a landscape as connected corridors, the evidence for each part, the open questions and a break-even calculator; a thesis, not a field result`,
  `- [The method in detail](${config.origin}/method/): the five steps of the corridor check, the rules for prairie and flat country, and how plantations and introduced species are kept from counting as old growth`,
  `- [Data format](${config.origin}/data-format/): the Landscape Package v1, one JSON file of WGS84 GeoJSON layers with the minimum corridor width and a source record per layer`,
  `- [dfm-core engine](${repo}/blob/main/packages/dfm-core/README.md): checkConnectivity, the old-growth spine, any biome, native planting rules and the package schema`,
  `- [Research status](${repo}/blob/main/docs/RESEARCH_STATUS.md): which claims are established and which are open questions`,
  '',
  '## Use it',
  '',
  `- [Quickstart](${repo}/blob/main/QUICKSTART.md): exact commands and expected output for a landscape assessment, a corridor check and the research toolkit`,
  `- [Design Studio](${config.origin}/studio/): set corridor widths and a harvest plan on a fictional watershed and run the corridor check in the browser; an example for learning, not a tool for real land`,
  `- [Open your own landscape](${config.origin}/studio/open/): open a DFM Landscape Package in the browser and run the corridor check, weak points, climate routes, next holdings and commitment terms on it; the file is not uploaded`,
  `- [Web workspace](${repo}/blob/main/web/README.md): draw or import layers, compare retention scenarios and export reports; runs locally with no account`,
  `- [MCP server](${repo}/blob/main/packages/dfm-mcp/README.md): run the corridor check and spine analyses from an AI agent on your own machine; read-only, with fictional examples to try`,
  `- [Woodland co-ops on VergeCommon](${vergecommonWoodland}): neighbors check every harvest plan against shared corridor layers; that page says whether woodland projects are open`,
  `- [Unbroken Woods](${config.origin}/unbroken/): the first-season campaign with consulting foresters and woodland owners`,
  '',
  '## Agent guide',
  '',
  `- [AGENTS.md](${repo}/blob/main/AGENTS.md): rules for agents helping people use DFM, and for coding agents contributing`,
  '',
  '## Optional',
  '',
  `- [Source code](${repo}): MIT; cite with CITATION.cff`,
  `- [VergeCommon](${config.vergecommon}): open-source software for anyone to start a conservation co-op; its agent index is at ${config.vergecommon}llms.txt`,
  '- [Global Soil Intelligence Project](https://globalsoilintelligence.com/llms.txt): open soil observation library with read-only agent interfaces',
  '',
].join('\n'));
await writeFile(path.join(dist, 'robots.txt'), `User-agent: *\nAllow: /\nSitemap: ${config.origin}/sitemap.xml\n`);
const fonts = {
  '@fontsource-variable/archivo/files': ['archivo-latin-wdth-normal.woff2'],
  '@fontsource/source-serif-4/files': ['source-serif-4-latin-400-normal.woff2', 'source-serif-4-latin-400-italic.woff2', 'source-serif-4-latin-600-normal.woff2'],
};
for (const [dir, files] of Object.entries(fonts)) for (const f of files) await cp(path.join(root, 'node_modules', dir, f), path.join(dist, 'fonts', f));
// SIL Open Font License notices travel with the font files.
await cp(path.join(root, 'node_modules/@fontsource-variable/archivo/LICENSE'), path.join(dist, 'fonts', 'Archivo-OFL.txt'));
await cp(path.join(root, 'node_modules/@fontsource/source-serif-4/LICENSE'), path.join(dist, 'fonts', 'SourceSerif4-OFL.txt'));
await writeFile(path.join(dist, 'sitemap.xml'), `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${urls.sort().map(u => `  <url><loc>${u}</loc></url>`).join('\n')}\n</urlset>\n`);
console.log(`Built ${urls.length + 1} pages into dist/.`);
