// Checks on the built site: structure, links, privacy and claims.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile, readdir, stat} from 'node:fs/promises';
import {existsSync} from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const dist = path.join(path.dirname(path.dirname(fileURLToPath(import.meta.url))), 'dist');
async function files(dir = dist) {
  const out = [];
  for (const e of await readdir(dir, {withFileTypes: true})) {
    const f = path.join(dir, e.name);
    if (e.isDirectory()) out.push(...await files(f)); else out.push(f);
  }
  return out;
}
const pages = (await files()).filter(f => f.endsWith('.html'));
const html = Object.fromEntries(await Promise.all(pages.map(async f => [path.relative(dist, f), await readFile(f, 'utf8')])));

test('every page has a language, one h1, a title, a description and a canonical URL', () => {
  assert.ok(pages.length >= 9);
  for (const [name, h] of Object.entries(html)) {
    assert.match(h, /<html lang="en">/, name);
    assert.equal((h.match(/<h1[\s>]/g) || []).length, 1, name);
    assert.match(h, /<title>[^<]{10,}<\/title>/, name);
    assert.match(h, /<meta name="description" content="[^"]{30,}">/, name);
    if (name === '404.html') {
      assert.match(h, /<meta name="robots" content="noindex">/, '404 page is not indexed');
      assert.doesNotMatch(h, /rel="canonical"/, '404 page has no canonical');
    } else assert.match(h, /<link rel="canonical" href="https:\/\/dendriticforest\.com\//, name);
  }
});

test('every internal link and asset resolves to a built file', async () => {
  for (const [name, h] of Object.entries(html))
    for (const [, url] of h.matchAll(/(?:href|src)="(\/[^"#?]*)/g)) {
      let target = path.join(dist, url);
      try { if ((await stat(target)).isDirectory()) target = path.join(target, 'index.html'); await stat(target); }
      catch { assert.fail(`${name} links to missing ${url}`); }
    }
});

// Pages work without JavaScript. Four pages add first-party modules: the home page's globe, the
// Design Studio, the system tour and the break-even calculator. Nothing else may load a script, and no script may come from elsewhere.
const SCRIPT_PAGES = {'designs/mad-river/index.html': ['/js/design.js'], 'designs/flint-hills/index.html': ['/js/design.js'], 'index.html': ['/js/globe.js', '/js/zoom.js', '/js/tour.js'], 'studio/index.html': ['/js/studio.js'], 'studio/open/index.html': ['/js/open.js'], 'why/index.html': ['/js/explorer.js', '/js/rotation.js'], 'system/index.html': ['/js/tour.js'], 'landscape/index.html': ['/js/landscape.js'], 'mapping/index.html': ['/js/mapping.js']};
const scriptTags = h => [...h.matchAll(/<script[^>]*>/gi)].map(m => m[0]);

test('no third-party requests: no external scripts, styles, fonts or images', () => {
  for (const [name, h] of Object.entries(html)) {
    assert.deepEqual(scriptTags(h).map(t => t.replace(/\?v=[0-9a-f]{10}"/, '"')), (SCRIPT_PAGES[name] ?? []).map(src => `<script type="module" src="${src}">`), `${name}: only its first-party modules`);
    const loaded = h.replace(/<link rel="canonical"[^>]*>/g, '');
    assert.doesNotMatch(loaded, /<(?:link|img|source)[^>]+(?:href|src)="https?:/i, name);
  }
});

test('claims stay within what the check establishes', () => {
  const banned = [/guarantee/i, /certif/i, /protects? (?:old growth|species|wildlife)/i, /carbon credits? (?:earned|issued)/i, /proven/i];
  for (const [name, h] of Object.entries(html)) {
    const text = h.replace(/<[^>]+>/g, ' ');
    for (const b of banned) assert.doesNotMatch(text, b, `${name}: ${b}`);
  }
  assert.match(html['index.html'], /does not establish/);
  assert.match(html['unbroken/index.html'], /We will not say/);
});

test('the campaign page and its pilot call to action exist', () => {
  const h = html['unbroken/index.html'];
  assert.match(h, /Every harvest\. Every woodlot\. One unbroken forest\./);
  assert.match(h, /id="pilot"/);
  assert.match(h, /href="https:\/\/[^"]+">Tell us about your woodlot/);
});

test('the map illustration is labelled for screen readers and marked as not a real site', () => {
  for (const name of ['index.html', 'unbroken/index.html']) {
    assert.match(html[name], /<svg[^>]+role="img"[^>]+aria-labelledby="map-title map-desc"/);
    assert.match(html[name], /Illustration, not a real site/);
  }
});

test('sitemap lists the public pages', async () => {
  const xml = await readFile(path.join(dist, 'sitemap.xml'), 'utf8');
  for (const u of ['/', '/unbroken/', '/data-format/', '/why/', '/studio/', '/studio/open/', '/system/', '/landscape/', '/mapping/', '/method/', '/designs/', '/designs/mad-river/', '/designs/flint-hills/']) assert.match(xml, new RegExp(`<loc>https://dendriticforest\\.com${u.replace(/\//g, '\\/')}</loc>`));
  assert.doesNotMatch(xml, /404/);
});

test('the site origin comes only from site.config.json and is used in canonicals, sitemap and robots', async () => {
  const {origin} = JSON.parse(await readFile(path.join(dist, '..', 'site.config.json'), 'utf8'));
  assert.equal(origin, 'https://dendriticforest.com');
  const robots = await readFile(path.join(dist, 'robots.txt'), 'utf8');
  assert.match(robots, new RegExp(`^Sitemap: ${origin.replace(/\./g, '\\.')}/sitemap\\.xml$`, 'm'));
  for (const f of await files()) {
    if (!/\.(html|xml|txt)$/.test(f) || f.includes(`${path.sep}fonts${path.sep}`)) continue;
    assert.doesNotMatch(await readFile(f, 'utf8'), /dendriticforest\.org/, path.relative(dist, f));
  }
});

test('every in-page and cross-page #fragment points at an element that exists', () => {
  const ids = page => new Set([...html[page].matchAll(/\sid="([^"]+)"/g)].map(m => m[1]));
  for (const [name, h] of Object.entries(html))
    for (const [, target, frag] of h.matchAll(/href="([^"#]*)#([^"]+)"/g)) {
      if (/^https?:/.test(target)) continue;
      const page = target === '' ? name : path.join(target.replace(/^\//, ''), target.endsWith('/') || target === '' ? 'index.html' : '');
      assert.ok(html[page], `${name}: ${target}#${frag} names a page that was not built`);
      assert.ok(ids(page).has(frag), `${name}: #${frag} not found on ${page}`);
    }
});

test('every page links to VergeCommon, and nothing promises what is not live yet', async () => {
  const {vergecommon} = JSON.parse(await readFile(path.join(dist, '..', 'site.config.json'), 'utf8'));
  for (const [name, h] of Object.entries(html)) {
    assert.ok(h.includes(`href="${vergecommon}"`), `${name} links to VergeCommon`);
    // Woodland projects are behind a feature flag in VergeCommon.
    assert.doesNotMatch(h, /Start a woodland project/i, name);
    assert.doesNotMatch(h, /with the VergeCommon conservation co-ops/i, name);
  }
  assert.match(html['data-format/index.html'], /@viridisconservation\/dfm-core/);
  // Whether woodland projects are open is said in one place, VergeCommon's woodland page (it
  // reads the service's flag), so this site stays true when they open.
  const woodland = new URL('woodland/', vergecommon).href;
  for (const page of ['index.html', 'unbroken/index.html'])
    assert.ok(html[page].includes(`href="${woodland}"`), `${page} links to VergeCommon's woodland page`);
  assert.ok(
    html['unbroken/index.html'].includes(`href="${woodland}#first-woodlot"`),
    'the pilot offer goes to the first-woodlot contact',
  );
  assert.match(html['method/index.html'], /woodland page says whether they are open yet/);
  assert.doesNotMatch(html['index.html'], /woodland projects are open/i);
});

test('no inline styles, inline scripts or event handlers, which the site CSP would block', () => {
  for (const [name, h] of Object.entries(html)) {
    assert.doesNotMatch(h, /\sstyle="/, `${name}: style attribute`);
    assert.doesNotMatch(h, /<style[\s>]/, `${name}: <style> element`);
    assert.doesNotMatch(h, /\son[a-z]+="/, `${name}: event handler attribute`);
    // A script element is a module with a src and no body, so nothing inline needs 'unsafe-inline'.
    assert.doesNotMatch(h.replace(/<script type="module" src="\/js\/[\w-]+\.js\?v=[0-9a-f]{10}"><\/script>/g, ''), /<script/i, `${name}: inline or non-module script`);
  }
});

test('every table sits in a keyboard-scrollable, labelled region', () => {
  for (const [name, h] of Object.entries(html)) {
    const tables = (h.match(/<table[\s>]/g) || []).length;
    const wrapped = (h.match(/<div class="table-scroll" role="region" aria-label="[^"]+" tabindex="0">\s*<table/g) || []).length;
    assert.equal(wrapped, tables, name);
  }
});

test('every id on a page is unique, including the reused spine geometry', () => {
  for (const [name, h] of Object.entries(html)) {
    const ids = [...h.matchAll(/\sid="([^"]+)"/g)].map(m => m[1]);
    const dupes = ids.filter((x, i) => ids.indexOf(x) !== i);
    assert.deepEqual(dupes, [], `${name} repeats ${dupes.join(', ')}`);
    for (const [, ref] of h.matchAll(/(?:href|url\()"?#([\w-]+)/g)) assert.ok(ids.includes(ref), `${name}: #${ref} has no target`);
  }
});

test('the spine section shows four stages in time order, decorative panels hidden from screen readers', () => {
  // Since the home page was rewritten around the mission (24 December 2026) the spine section is on /system/.
  const h = html['system/index.html'];
  const section = h.slice(h.indexOf('<section id="spine">'), h.indexOf('</section>', h.indexOf('<section id="spine">')));
  assert.deepEqual([...section.matchAll(/class="spine-map spine-panel stage-([a-d])"/g)].map(m => m[1]), ['a', 'b', 'c', 'd']);
  assert.equal((section.match(/aria-hidden="true" focusable="false"/g) || []).length, 4);
  assert.deepEqual([...section.matchAll(/<h3>([^<]+)<\/h3>/g)].map(m => m[1]), ['Map it whole', 'Build it piece by piece', 'Let it grow old', 'Plan for change']);
  assert.match(section, /Age is not condition/);
});

test('the hero map plays its sequence only for people who allow motion, and its final frame tells the whole story', async () => {
  const css = await readFile(path.join(dist, 'styles.css'), 'utf8');
  const motion = css.slice(css.indexOf('@media (prefers-reduced-motion:no-preference){'));
  assert.match(motion, /^@media \(prefers-reduced-motion:no-preference\)\{[^@]*\.spine-hero \.piece\{animation/);
  // Outside the motion block nothing is hidden for good: pieces, numbers and the later climate line show by default.
  const still = css.slice(0, css.indexOf('@media (prefers-reduced-motion:no-preference){'));
  assert.doesNotMatch(still, /\.spine-hero[^{]*\{[^}]*(?:opacity:0|display:none)/);
  assert.match(still, /\.spine-map \.yr\.final\{opacity:1\}/);
  const hero = html['index.html'];
  for (const n of [1, 2, 3, 4, 5, 6, 7, 8, 9]) assert.match(hero, new RegExp(`class="piece p${n}" clip-path="url\\(#pc${n}-hero\\)"`));
});

test('the data format page documents every layer and parameter in the package schema', async t => {
  let schema;
  try { schema = JSON.parse(await readFile(path.join(dist, '..', '..', '..', 'packages', 'dfm-schema', 'landscape-package.schema.json'), 'utf8')); }
  catch (e) {
    // The container build copies only apps/site; the repository's CI step runs this check.
    if (e.code === 'ENOENT') return t.skip('the schema is outside this build context');
    throw e;
  }
  const page = html['data-format/index.html'];
  for (const layer of Object.keys(schema.properties.layers.properties)) assert.ok(page.includes(`<code>${layer}</code>`), `layer ${layer}`);
  for (const param of Object.keys(schema.properties.params.properties)) assert.ok(page.includes(`<code>${param}</code>`), `parameter ${param}`);
  // Link kinds and permitted light treatments, so a new kind or treatment cannot go undocumented.
  const {layers} = schema.properties;
  const row = name => page.slice(page.indexOf(`<tr><td><code>${name}</code>`), page.indexOf('</tr>', page.indexOf(`<tr><td><code>${name}</code>`)));
  for (const kind of layers.properties.connectors.items.properties.properties.properties.kind.enum) assert.match(row('connectors'), new RegExp(`\\b${kind}\\b`), `connector kind ${kind}`);
  for (const intensity of layers.properties.treatments.items.properties.properties.then.properties.intensity.enum) assert.ok(row('treatments').includes(intensity), `light treatment ${intensity}`);
});

test('the biome section says what the engine does on flat land, and keeps roads as barriers', () => {
  const h = html['method/index.html'];
  const section = h.slice(h.indexOf('<section id="biomes">'), h.indexOf('</section>', h.indexOf('<section id="biomes">')));
  assert.ok(section.length > 100, 'the method page has a biome section');
  assert.deepEqual([...section.matchAll(/<dt>([^<]+)<\/dt>/g)].map(m => m[1]), ['Stepping stones', 'Links on flat land', 'Never-plowed ground', 'Fire and grazing', 'Beyond the map']);
  // Stepping stones never cross a road (B2), upkeep needs a recorded permission (B6), exits end routes (CL4).
  assert.match(section, /never crosses a road without a recorded crossing/);
  assert.match(section, /recorded permission and reason/);
  assert.match(section, /climate routes can end there/);
});

test('the spine section claims only what the engine tests', () => {
  assert.doesNotMatch(html['index.html'], /second way around/i);
  const home = html['system/index.html'];
  // Loops are tested for single points of failure; the page must not promise that a loop always gives a way around.
  assert.doesNotMatch(home, /second way around/i);
  assert.match(home, /shows where one disturbance/);
  assert.match(home, /Age is not condition/);
});

test('the hero states the aim, and the native section says what the engine does with plantations, native share and planting', () => {
  const h = html['index.html'];
  assert.match(h, /<h1>Keep the woods working\. <span class="sub">Reconnect old-growth genetics in a dendritic pattern\.<\/span><\/h1>/);
  // Genetics is the aim, not a result: the page says it is a question for field study (RESEARCH_STATUS.md).
  assert.match(h, /Whether genes then flow along the spine is a question for field study/);
  assert.match(h, /the check measures structure, not movement/);
  const m = html['method/index.html'];
  const section = m.slice(m.indexOf('<section id="native">'), m.indexOf('</section>', m.indexOf('<section id="native">')));
  assert.ok(section.length > 100, 'the method page has a native section');
  assert.deepEqual([...section.matchAll(/<dt>([^<]+)<\/dt>/g)].map(m => m[1]), ['Plantations', 'Native share', 'Native planting']);
  // O2: a plantation keeps today's link but never counts as old; O3: below the native share never counts; N1: introduced species are refused and named.
  assert.match(section, /A plantation still counts as a corridor today, but never counts at old-growth age/);
  assert.match(section, /Habitat below it never counts at old-growth age/);
  assert.match(section, /If one species is introduced, the planting is not permitted there, and the check names the unit/);
  assert.doesNotMatch(h, /Cut the woods/);
});

test('llms.txt tells agents where to look, in the llms.txt layout, and claims no more than the site', async () => {
  const {origin, vergecommon} = JSON.parse(await readFile(path.join(dist, '..', 'site.config.json'), 'utf8'));
  const llms = await readFile(path.join(dist, 'llms.txt'), 'utf8');
  const lines = llms.split('\n');
  assert.equal(lines[0], '# Dendritic Forest Management');
  assert.equal(lines.filter(l => l.startsWith('# ')).length, 1);
  assert.ok(lines.findIndex(l => l.startsWith('> ')) < lines.findIndex(l => l.startsWith('## ')), 'summary quote before sections');
  for (const l of lines.filter(l => l.startsWith('- '))) assert.match(l, /^- \[[^\]]+\]\(https:\/\/[^)\s]+\)/, l);
  // Links to this site name built pages; links into the repository name files that exist.
  // Repository links are checked from a full checkout; the container build copies apps/site alone.
  const repoRoot = path.join(dist, '..', '..', '..');
  const inRepo = existsSync(path.join(repoRoot, 'packages', 'dfm-core', 'package.json'));
  for (const [, url] of llms.matchAll(/\]\((https:\/\/[^)\s]+)\)/g)) {
    if (url.startsWith(origin)) assert.ok(html[path.join(new URL(url).pathname.slice(1), 'index.html')], `${url} is a built page`);
    const blob = url.match(/^https:\/\/github\.com\/jdhart81\/hdfm-framework\/blob\/main\/([^#]+)/);
    if (blob && inRepo) assert.ok((await stat(path.join(repoRoot, blob[1]))).isFile(), `${blob[1]} exists`);
  }
  assert.ok(llms.includes(new URL('woodland/', vergecommon).href), 'points to VergeCommon\'s woodland page');
  assert.match(llms, /does not establish species movement/);
  for (const b of [/guarantee/i, /certif/i, /proven/i, /Start a woodland project/i]) assert.doesNotMatch(llms, b);
});

test('the repository llms.txt is in the llms.txt layout, links to files that exist, and keeps the limits', async t => {
  // The repository's own llms.txt sits at the root of a full checkout; the container build copies apps/site alone.
  const repoRoot = path.join(dist, '..', '..', '..');
  if (!existsSync(path.join(repoRoot, 'llms.txt'))) return t.skip('not a full checkout');
  const llms = await readFile(path.join(repoRoot, 'llms.txt'), 'utf8');
  const lines = llms.split('\n');
  assert.equal(lines[0], '# Dendritic Forest Management');
  assert.equal(lines.filter(l => l.startsWith('# ')).length, 1);
  assert.ok(lines.findIndex(l => l.startsWith('> ')) < lines.findIndex(l => l.startsWith('## ')), 'summary quote before sections');
  assert.deepEqual(lines.filter(l => l.startsWith('## ')), ['## Start here', '## Use', '## Optional']);
  for (const [, file] of llms.matchAll(/\]\(https:\/\/github\.com\/jdhart81\/hdfm-framework\/blob\/main\/([^)#\s]+)/g))
    assert.ok((await stat(path.join(repoRoot, file))).isFile(), `${file} exists`);
  // The honest limits the README states travel with the index.
  for (const m of [/not peer reviewed and not field-validated/, /does not establish species movement/, /not an outcome/, /experimental and separate from the engine/, /@viridisconservation\/dfm-core/, /experimental \(0\.x\)/, /owner access/])
    assert.match(llms, m);
  for (const b of [/guarantee/i, /certif/i, /proven/i, /\u2014/]) assert.doesNotMatch(llms, b);
  // The README section it points to exists.
  assert.match(await readFile(path.join(repoRoot, 'README.md'), 'utf8'), /\n## Try it from your agent\n/);
});

test('every page links the related open projects and one labelled mapping service link; prices on the home offer and the mapping page only, and no purchase language', async () => {
  // Owner decision, 24 December 2026: mapping work is requested through this site (/mapping/), not
  // through viridisconservation.com. The method stays free here, and nothing is sold or paid for
  // on any page: a visitor writes, and is sent a quote.
  const {vergecommon} = JSON.parse(await readFile(path.join(dist, '..', 'site.config.json'), 'utf8'));
  for (const [name, h] of Object.entries(html)) {
    const foot = h.slice(h.indexOf('<footer class="site-foot">'));
    for (const url of ['https://globalsoilintelligence.com/', 'https://viridisconservation.com/ecosystem', '/mapping/', vergecommon]) {
      assert.ok(foot.includes(`href="${url}"`), `${name} footer links ${url}`);
    }
    assert.equal(foot.match(/Commission a corridor map/g)?.length, 1, `${name}: one service link`);
    assert.ok(!h.includes('viridisconservation.com/organizations'), `${name}: paid work is no longer sent to the Viridis organizations page`);
    // Prices are stated in the home page's offer (owner decision, 19 December 2026) and on the
    // mapping page (24 December 2026). They match Viridis Conservation's price list (26 December 2026). No other page carries a price, and no page carries
    // purchase language.
    const PRICE_LINE = 'A reviewed design is $1,200 for one ownership up to 1,000 acres, $1,500 for one co-op, and from $4,000 for a whole landscape. The first fit check is free.';
    const rest = name === 'index.html' ? h.replace(PRICE_LINE, '') : name === 'mapping/index.html' ? h.replace('<p class="chip live">$1,200 or $1,500</p>', '').replace('<p class="chip live">From $4,000</p>', '') : h;
    if (name === 'index.html') assert.equal(h.split(PRICE_LINE).length, 2, 'the price line appears exactly once');
    // A design page may carry one income comparison (DS6): published prices and growth for the
    // place, not a price of ours. It is checked on its own below; everything outside it stays price-free.
    const outside = rest.replace(/<section class="land-income">[\s\S]*?<\/section>/, '');
    if (outside !== rest) assert.ok(name.startsWith('designs/'), `${name}: only a design page carries an income comparison`);
    assert.doesNotMatch(outside, /[$€£]\s?\d|per month|subscribe|buy now|checkout/i, `${name}: no other price or purchase language`);
    assert.doesNotMatch(foot, /[?&]utm_|[?&]ref=/, `${name}: footer links carry no tracking`);
  }
});


test('the data format page says how a package moves to other tools, and what this tool does not do', () => {
  const page = html['data-format/index.html'];
  assert.ok(page.includes('href="https://viridisconservation.com/ecosystem/land-package"'));
  assert.ok(page.includes('href="https://github.com/viridisconservation/land-package"'));
  assert.ok(page.includes('land_package.py from-dfm') && page.includes('land_package.py to-dfm'));
  assert.match(page, /itself reads and writes Landscape Packages only/);
  assert.match(page, /records no sources is flagged/);
});

// ---------------------------------------------------------------------------
// The sales and design-hub pages: /why/ and /studio/.

const siteRoot = path.join(dist, '..');

test('the server policy allows first-party scripts only, and no network requests from them', async () => {
  const conf = await readFile(path.join(siteRoot, 'nginx.conf'), 'utf8');
  const csp = conf.match(/Content-Security-Policy "([^"]+)"/)[1];
  for (const d of ["default-src 'self'", "script-src 'self'", "worker-src 'self'", "connect-src 'none'", "style-src 'self'", "frame-ancestors 'none'", "form-action 'none'"]) assert.ok(csp.includes(d), d);
  assert.doesNotMatch(csp, /unsafe-inline|unsafe-eval|https?:|\*/);
  // The local preview serves the same policy, so a preview fails the way production would.
  assert.ok((await readFile(path.join(siteRoot, 'scripts', 'serve.mjs'), 'utf8')).includes(csp));
  for (const f of (await files(path.join(dist, 'js'))).concat(path.join(dist, 'vendor', 'dfm-engine.js'), path.join(dist, 'vendor', 'globe-kit.js'))) {
    const js = await readFile(f, 'utf8'), name = path.relative(dist, f);
    assert.doesNotMatch(js, /\bfetch\s*\(|XMLHttpRequest|WebSocket|sendBeacon|EventSource|localStorage|sessionStorage|document\.cookie|\beval\s*\(|new Function/, `${name}: no network, storage or eval`);
    assert.doesNotMatch(js, /from\s+['"]https?:|import\s*\(\s*['"]https?:/, `${name}: no remote imports`);
  }
});

test('the home page sells the method without overstating it, and leads to the studio and the case', () => {
  const h = html['index.html'];
  for (const href of ['/studio/', '/why/', '/why/#explorer']) assert.ok(h.includes(`href="${href}"`), href);
  assert.match(h, /A design target you set and record, not a rule in the engine/);
  assert.match(h, /The whole of it has not been tested on a working woodlot/);
  assert.match(h, /DFM supplies the map evidence; it sells and issues nothing/);
  // Every ledger carries its evidence status.
  const ledgers = h.slice(h.indexOf('<div class="ledgers">'), h.indexOf('</section>', h.indexOf('<div class="ledgers">')));
  assert.equal((ledgers.match(/class="ledger /g) || []).length, 3);
  assert.equal((ledgers.match(/class="chip (?:supported|mixed|depends)"/g) || []).length, 3);
});

test('the case page labels the thesis as untested, grades every claim, and cites its sources', () => {
  const h = html['why/index.html'];
  assert.match(h, /This is a working thesis/);
  assert.match(h, /has not been tested in the field/);
  assert.match(h, /Nothing here is a forecast for your land/);
  assert.match(h, /It is a design target, not a finding/);
  assert.match(h, /The engine has no built-in share/);
  const evidence = h.slice(h.indexOf('<div class="evidence">'), h.indexOf('</section>', h.indexOf('<div class="evidence">')));
  const articles = evidence.match(/<article>/g).length, chips = [...evidence.matchAll(/<article><p class="chip (\w+)">/g)].map(m => m[1]);
  assert.equal(chips.length, articles, 'every claim opens with its evidence status');
  for (const c of chips) assert.ok(['supported', 'mixed', 'cost', 'depends', 'open'].includes(c), c);
  // The costs and the open questions are on the page, not only the gains.
  for (const c of ['cost', 'open', 'mixed']) assert.ok(chips.includes(c), `a claim graded ${c}`);
  assert.match(evidence, /Retained strips lose trees to wind/);
  assert.match(evidence, /DFM issues no credits and makes no carbon claim/);
  assert.match(evidence, /That study has been designed and has not started/);
  // Each numbered source the text points to is in the list.
  const sources = h.slice(h.indexOf('<ol class="sources">'), h.indexOf('</ol>', h.indexOf('<ol class="sources">')));
  const count = (sources.match(/<li>/g) || []).length;
  assert.equal(count, 13);
  for (const [, n] of evidence.matchAll(/Sources? (\d+)/g)) assert.ok(+n >= 1 && +n <= count, `source ${n}`);
});

test('the layout figure is generated from the measured geometry and matches the committed partial', async () => {
  const {render, layouts} = await import(path.join(siteRoot, 'scripts', 'layout-figure.mjs'));
  assert.equal(await readFile(path.join(siteRoot, 'src', 'partials', 'layouts.html'), 'utf8'), render(), 'run npm run figure:layouts');
  const [block, patches, veins] = layouts();
  // Same area in each layout (within a grid cell's worth), so the comparison is fair.
  for (const l of [block, patches]) assert.ok(Math.abs(l.m.retainedShare - veins.m.retainedShare) < 0.005, l.name);
  // What the page says in words: veins reach about as much as patches and several times a block, at the cost of interior.
  assert.ok(veins.m.reachShare > 3 * block.m.reachShare);
  assert.ok(Math.abs(veins.m.reachShare - patches.m.reachShare) < 0.05);
  assert.ok(veins.m.interiorShare < patches.m.interiorShare && patches.m.interiorShare < block.m.interiorShare);
  assert.match(html['why/index.html'], /Veins put about as much working ground near retained forest as scattered patches do, and several times more than a single block/);
  assert.match(html['why/index.html'], /A network of corridors is mostly edge/);
  assert.match(html['why/index.html'], /they do not show that seedlings establish or that animals move/);
});

test('the break-even calculator predicts nothing, and its worked examples match its arithmetic', async () => {
  const {net, breakEvenIncome, breakEvenUplift} = await import(path.join(siteRoot, 'src', 'js', 'explorer.js'));
  const h = html['why/index.html'];
  assert.match(h, /This calculator does not predict a gain/);
  assert.match(h, /It is not financial advice/);
  assert.match(h, /Better regeneration alone is unlikely to pay for a quarter of the land/);
  const base = {r: 0.25, f: 0.35};
  // The page opens on the cost: a quarter retained, nothing back, three quarters of the income.
  assert.equal(net({...base, o: 0, g: 0, c: 0}), 0.75);
  assert.match(h, /<strong id="x-net">75%<\/strong>/);
  // The four rows of the worked-examples table.
  assert.ok(Math.abs(breakEvenIncome({...base, o: 0, g: 0}) - 1) < 1e-9);
  assert.equal(Math.round(breakEvenUplift({...base, o: 0, c: 0.5}) * 100), 48);
  assert.equal(Math.round(breakEvenUplift({...base, o: 0.5, c: 0}) * 100), 48);
  assert.ok(Math.abs(breakEvenUplift({...base, o: 0.5, c: 0.5})) < 1e-9);
  assert.equal((h.match(/yield on reached ground rises by 48 percent/g) || []).length, 2);
  // Break-even values put back into the model give exactly the baseline.
  const a = {r: 0.3, o: 0.2, f: 0.4, g: 0.1, c: 0.3};
  assert.ok(Math.abs(net({...a, c: breakEvenIncome(a)}) - 1) < 1e-9);
  assert.ok(Math.abs(net({...a, g: breakEvenUplift(a)}) - 1) < 1e-9);
});

test('the studio page says what it is: a fictional example, the real engine, and limits on what a pass means', () => {
  const h = html['studio/index.html'];
  assert.match(h, /running in your browser on a fictional watershed/);
  assert.match(h, /Nothing you do here leaves your device/);
  assert.match(h, /Not a real site/);
  assert.match(h, /It does not establish that wildlife moves through them, that genes flow, that a stand is old growth, or that a plan meets any regulation/);
  assert.match(h, /studio geometry on a 20 m grid; not part of the corridor check/);
  assert.match(h, /They do not predict whether species move/);
  assert.match(h, /Example instruments and lengths, to compare a term with the time old growth takes/);
  assert.match(h, /It is called committed only when an instrument and a term are on record/);
  assert.match(h, /Terms run as recorded, with no renewal and no new joining assumed\. The studio reads no document/);
  assert.match(h, /The studio needs JavaScript/);
  // Tools not built yet are marked planned, and the page says none is available.
  const bench = h.slice(h.indexOf('<section id="bench">'), h.indexOf('</section>', h.indexOf('<section id="bench">')));
  assert.match(bench, /None is available here yet/);
  // A tool the studio already has is never listed as planned.
  assert.doesNotMatch(bench, /Weak-point|Climate routes|Build-out|Commitment records/i);
  assert.equal((bench.match(/<div class="card planned"><p class="chip planned">Planned<\/p>/g) || []).length, (bench.match(/<div class="card[ "]/g) || []).length);
  // Every control the script binds exists once.
  for (const id of ['studio-app', 'studio-svg', 'studio-units', 'studio-status', 'studio-status-word', 'studio-status-note', 'studio-reasons', 'studio-warnings', 'studio-warnings-box', 'studio-engine', 'studio-checksum', 'studio-download', 'studio-download-result', 'studio-share', 'studio-share-note', 'studio-print', 'studio-receipt', 'studio-receipt-list', 'studio-to-why', 'c-commit-list', 'c-commit-empty', 'm-signed', 'm-signed-note', 'm-ends', 'm-ends-note', 'm-timeline', 'studio-guide', 'studio-stage', 'g-break', 'g-why', 'g-fix', 'g-close',
    'tab-design', 'tab-test', 'tab-commit', 'tab-harvest', 'panel-design', 'panel-test', 'panel-commit', 'panel-harvest',
    'c-min', 'c-min-out', 'c-scale', 'c-scale-out', 'c-saddle-nw', 'c-saddle-e', 'c-crossing', 'c-reach', 'c-reach-out', 'c-years', 'c-years-out', 'c-warming', 'c-warming-out', 'c-sweep', 'c-term',
    'p-pass', 'p-fail', 'p-light', 'p-clear', 'j-three', 'j-all', 'j-none',
    'm-share', 'm-share-mark', 'm-share-band-note', 'm-share-ha', 'm-links', 'm-links-note', 'm-reach', 'm-reach-block', 'm-interior', 'm-interior-block', 'm-distance',
    'm-weak', 'm-weak-note', 'm-robust', 'm-robust-note', 'm-climate', 'm-climate-note', 'm-sweep', 'm-sweep-box', 'm-sweep-note', 'm-committed', 'm-committed-note', 'm-held', 'm-held-note', 'm-next', 'm-next-note', 'm-term', 'm-term-note'])
    assert.equal((h.match(new RegExp(`\\sid="${id}"`, 'g')) || []).length, 1, id);
});

test('every element id the page scripts look up exists on their page', async () => {
  for (const [page, file, prefix] of [['index.html', 'globe.js', ''], ['index.html', 'zoom.js', ''], ['studio/index.html', 'studio.js', ''], ['why/index.html', 'explorer.js', ''], ['system/index.html', 'tour.js', ''], ['landscape/index.html', 'landscape.js', '']]) {
    for (const [, id] of (await readFile(path.join(dist, 'js', file), 'utf8')).matchAll(/getElementById\('([\w-]+)'\)/g)) assert.match(html[page], new RegExp(`\\sid="${id}"`), `${file}: #${id}`);
    const js = await readFile(path.join(dist, 'js', file), 'utf8');
    for (const [, id] of js.matchAll(/\$\('([\w-]+)'\)/g)) assert.match(html[page], new RegExp(`\\sid="${prefix}${id}"`), `${file}: #${id}`);
  }
  for (const id of ['retained', 'offlimits', 'reach', 'uplift', 'income']) for (const sfx of ['', '-out']) assert.match(html['why/index.html'], new RegExp(`\\sid="x-${id}${sfx}"`));
});

test('the studio runs the bundled engine: its presets pass and fail as the page says', async () => {
  const engine = await import(path.join(siteRoot, 'src', 'vendor', 'dfm-engine.js'));
  const {runDesign, DEFAULT_DESIGN} = await import(path.join(siteRoot, 'src', 'js', 'system-engine.js'));
  const {UNITS, PRESETS} = await import(path.join(siteRoot, 'src', 'js', 'studio-units.js'));
  const plan = key => ({...DEFAULT_DESIGN, units: Object.entries(PRESETS[key].units).map(([id, mode]) => ({id, mode}))});
  const landscape = 2800 * 2600;

  const pass = runDesign(plan('pass'), engine);
  assert.equal(pass.result.status, 'pass');
  assert.equal(pass.result.linkedBefore.length, 6, 'all four cores are linked at the default widths');
  // The default design sits inside the band the page describes ("about 22 percent").
  const share = pass.result.areas.habitatBeforeM2 / landscape;
  assert.ok(share > 0.2 && share < 0.3, `retained share ${share}`);
  assert.equal(Math.round(share * 100), 22);
  assert.match(html['why/index.html'], /come to about 22 percent of the land/);

  const fail = runDesign(plan('fail'), engine);
  assert.equal(fail.result.status, 'fail');
  assert.ok(fail.result.lostLinks.length > 0 && fail.result.lostLinks.every(l => l.causes.includes('main-stem')), 'the main-stem block is named');
  assert.ok(fail.result.geometry.features.some(f => f.properties.dfm_layer === 'connectivity-loss'), 'the lost corridor is mapped');

  // A recorded light thinning inside a corridor keeps the plan passing; the same stand harvested does not.
  assert.equal(runDesign(plan('light'), engine).result.status, 'pass');
  const brook = runDesign({...DEFAULT_DESIGN, units: [{id: 'west-brook', mode: 'harvest'}]}, engine);
  assert.equal(brook.result.status, 'fail');

  // The saddle block cuts a ridge link: the loop keeps every core joined, and the plan still fails for entering retained forest.
  const saddle = runDesign({...DEFAULT_DESIGN, units: [{id: 'saddle', mode: 'harvest'}]}, engine);
  assert.equal(saddle.result.status, 'fail');
  assert.equal(saddle.result.lostLinks.length, 0);
  assert.match(html['studio/index.html'], /the loop keeps the cores joined, yet the plan still fails/);

  // The six upland stands never touch the spine, as the page says.
  const uplands = UNITS.filter(u => u.where === 'Upland, clear of the spine');
  assert.equal(uplands.length, 6);
  const all = runDesign({...DEFAULT_DESIGN, units: uplands.map(u => ({id: u.id, mode: 'harvest'}))}, engine);
  assert.equal(all.result.status, 'pass');
  assert.equal(all.result.overlaps.length, 0);
});

test('the bundled engine is the repository engine', async t => {
  const core = path.join(siteRoot, '..', '..', 'packages', 'dfm-core');
  const bundle = await import(path.join(siteRoot, 'src', 'vendor', 'dfm-engine.js'));
  assert.match(bundle.BUNDLED_FROM, /^@viridisconservation\/dfm-core@\d+\.\d+\.\d+$/);
  // Results name the engine version whose answers they are. A patch release changes no answer
  // (0.4.1 only made the weak-point search faster), so the result version may trail the package
  // by patch number, never by minor.
  const [pMajor, pMinor, pPatch] = bundle.BUNDLED_FROM.split('@').at(-1).split('.').map(Number);
  const [eMajor, eMinor, ePatch] = bundle.ENGINE_VERSION.split('-').at(-1).split('.').map(Number);
  assert.deepEqual([eMajor, eMinor], [pMajor, pMinor]);
  assert.ok(ePatch <= pPatch);
  // The container build copies apps/site alone; a full checkout also checks the bundle is current.
  if (!existsSync(path.join(core, 'package.json'))) return t.skip('packages/dfm-core is outside this build context');
  const pkg = JSON.parse(await readFile(path.join(core, 'package.json'), 'utf8'));
  assert.equal(bundle.BUNDLED_FROM, `${pkg.name}@${pkg.version}`, 'run npm run vendor:engine');
  if (!existsSync(path.join(core, 'node_modules'))) return t.skip('dfm-core dependencies are not installed');
  const source = await import(path.join(core, 'src', 'index.mjs'));
  assert.equal(bundle.ENGINE_VERSION, source.ENGINE_VERSION);
  assert.equal(bundle.SPINE_VERSION, source.SPINE_VERSION);
});

test('the system engine: woodlots joining, weak points, climate routes and commitment terms come out as the pages say', async () => {
  const engine = await import(path.join(siteRoot, 'src', 'vendor', 'dfm-engine.js'));
  const S = await import(path.join(siteRoot, 'src', 'js', 'system-engine.js'));
  const base = S.runDesign(S.DEFAULT_DESIGN, engine);

  // Consent (S2): only joined woodlots are committed; the rest of the spine is reported as proposed.
  const three = S.runFrontier(base.input, engine);
  assert.deepEqual(three.committed.parcels, ['woodlot-1', 'woodlot-2', 'woodlot-3']);
  assert.ok(three.committed.share > 0.4 && three.committed.share < 0.6);
  assert.equal(three.committed.links.length, 1);
  assert.ok(base.result.geometry.features.some(f => f.properties.dfm_layer === 'corridor-proposed'));
  // The engine names the neighbor that completes the most links, and joining it adds them.
  assert.ok(three.frontier[0].completesLinks.length >= 2);
  const more = S.runFrontier(S.runDesign({...S.DEFAULT_DESIGN, joined: [...S.DEFAULT_DESIGN.joined, three.frontier[0].parcel]}, engine).input, engine);
  assert.ok(more.committed.links.length > three.committed.links.length);
  // Nobody joined: nothing is committed, and nothing is linked through committed ground.
  const none = S.runFrontier(S.runDesign({...S.DEFAULT_DESIGN, joined: []}, engine).input, engine);
  assert.equal(none.committed.share, 0);
  assert.equal(none.committed.links.length, 0);

  // Shape (S4): the /system/ page says seven weak points as a pure tree and three with both ridge links.
  const looped = S.runNetwork(base.input, engine);
  const tree = S.runNetwork(S.runDesign({...S.DEFAULT_DESIGN, links: {}}, engine).input, engine);
  assert.equal(tree.dendritic, true);
  assert.equal(tree.loops, 0);
  assert.equal(tree.robustPairs, 0);
  assert.equal(looped.loops, 2);
  assert.ok(looped.robustPairs > tree.robustPairs);
  assert.deepEqual([tree.weakPoints.length, looped.weakPoints.length], [7, 3]);
  assert.match(html['system/index.html'], /seven places where one disturbance separates core areas when the spine is a pure tree, and three once two ridge links are added/);

  // Climate routes follow the warming planned for: a smaller target flags fewer cores.
  const at2 = S.runClimate(base.input, base.result, engine);
  const at1 = S.runClimate(S.runDesign({...S.DEFAULT_DESIGN, warmingC: 1}, engine).input, null, engine);
  assert.equal(at2.warmingC, 2);
  assert.ok(at1.flagged.length < at2.flagged.length);

  // Commitment records: three woodlots under three instruments. Only an instrument with a term is called committed (S5).
  const c = S.runCommitments(base.input, engine);
  assert.equal(c.status, 'ok');
  assert.deepEqual(c.parcels.map(p => [p.parcel, p.status, p.instrument, p.endYear]), [['woodlot-1', 'committed', 'easement', null], ['woodlot-2', 'committed', 'carbon-contract', 2066], ['woodlot-3', 'committed', 'co-op-pledge', 2036]]);
  assert.deepEqual(c.timeline.map(t => [t.year, t.parcels.length, t.links.length]), [[2026, 3, 1], [2036, 2, 0], [2066, 1, 0]]);
  assert.equal(c.summary.firstTermEnds, 2036);
  assert.equal(Math.round(c.summary.share * 100), 50);
  // The oldest stands are 60 years short of old-growth age, so a 10- or 40-year term ends first; only the permanent easement gets there.
  assert.equal(c.summary.reachesOldGrowthAgeM2, c.parcels[0].spineM2);
  assert.equal(c.summary.shortOfOldGrowthAgeM2, c.parcels[1].spineM2 + c.parcels[2].spineM2);
  // The same woodlots having agreed with nothing signed: the check and the frontier are unchanged, and nothing is called committed.
  const agreed = S.runDesign({...S.DEFAULT_DESIGN, commit: {}}, engine);
  assert.equal(agreed.result.status, base.result.status);
  assert.deepEqual(agreed.result.linkedAfter, base.result.linkedAfter);
  assert.deepEqual(S.runFrontier(agreed.input, engine).committed, S.runFrontier(base.input, engine).committed);
  const unsigned = S.runCommitments(agreed.input, engine);
  assert.equal(unsigned.summary.committedM2, 0);
  assert.deepEqual(unsigned.parcels.map(p => p.status), ['consent-only', 'consent-only', 'consent-only']);
  // Every offered term is one the engine accepts, and the page offers the same list.
  const studio = html['studio/index.html'];
  for (const t of S.TERMS) {
    assert.ok(studio.includes(`<option value="${t.id}">${t.label}</option>`), t.label);
    if (t.record) assert.equal(S.runCommitments(S.runDesign({...S.DEFAULT_DESIGN, joined: ['woodlot-1'], commit: {'woodlot-1': t.id}}, engine).input, engine).parcels[0].status, 'committed', t.id);
  }
  assert.ok(S.TERMS.some(t => t.id === S.DEFAULT_TERM && t.record));

  // The width test asks the same spine of users with different needs; a wider need never finds more links.
  const sweep = S.widthSweep(S.DEFAULT_DESIGN, engine, [100, 150]);
  assert.equal(sweep.rows[0].linked, 6);
  assert.ok(sweep.rows[1].linked <= sweep.rows[0].linked);
});

test('the system page tells aim from result, and its figures are generated from the watershed', async () => {
  const h = html['system/index.html'];
  const {stage, loopFigure} = await import(path.join(siteRoot, 'scripts', 'system-figure.mjs'));
  assert.equal(await readFile(path.join(siteRoot, 'src', 'partials', 'system-stage.html'), 'utf8'), stage(), 'run npm run figure:system');
  assert.equal(await readFile(path.join(siteRoot, 'src', 'partials', 'loop-figure.html'), 'utf8'), loopFigure(), 'run npm run figure:system');
  assert.match(h, /<svg class="tour-stage"[^>]+role="img"[^>]+aria-labelledby="tour-title tour-desc"/);
  assert.match(h, /The moving dots in the last step show the aim; they are not a measurement/);
  assert.match(h, /Until it is, this is the aim and not a result/);
  assert.match(h, /No land is in the spine without its owner's consent/);
  // Six steps, each labelled with whether it runs today.
  const steps = h.slice(h.indexOf('<ol class="tour-steps"'), h.indexOf('</ol>', h.indexOf('<ol class="tour-steps"')));
  assert.equal((steps.match(/<li data-readout="[^"]+"><p class="chip (?:plain|planned|live|open)">/g) || []).length, 6);
  assert.match(steps, /Atlas: being designed/);
  assert.match(steps, /Prove: not started/);
  assert.match(h, /Two run today\. Three are a design we are building toward/);
  // Motion is opt-out: moving dots are hidden for people who ask for reduced motion, and the page needs no script to be read.
  const css = await readFile(path.join(dist, 'styles.css'), 'utf8');
  assert.match(css, /@media \(prefers-reduced-motion:reduce\)\{\.tour-stage \.s-flow,\.loop-map \.flow\{display:none!important\}/);
  assert.match(h, /<div class="tour-controls" hidden>/);
});

test('the globe is labelled as an illustration of the aim, and its picture is fixed and stays on land', async () => {
  const h = html['index.html'];
  assert.match(h, /<canvas id="globe"[^>]+role="img"[^>]+aria-label="[^"]{60,}"/);
  assert.match(h, /An illustration, not a map\. Places are approximate and no line is a mapped route/);
  // Without the script the hero shows the watershed illustration, so the page is never blank.
  assert.match(h, /<div class="globe-fallback"><figure class="map spine-map spine-hero">/);
  const scales = h.slice(h.indexOf('<section id="scales">'), h.indexOf('</section>', h.indexOf('<section id="scales">')));
  assert.deepEqual([...scales.matchAll(/<h3>([^<]+)<\/h3>/g)].map(m => m[1]), ['A tree', 'A woodlot', 'A watershed', 'A region', 'A continent', 'The Earth']);
  // The scales the software reaches today are marked so; the larger ones are marked as design or aim.
  assert.deepEqual([...scales.matchAll(/class="chip (\w+)"/g)].map(m => m[1]), ['live', 'live', 'live', 'planned', 'open', 'open']);
  assert.match(scales, /Nobody has mapped where the regional and continental corridors would run/);

  const kit = await import(path.join(siteRoot, 'src', 'vendor', 'globe-kit.js'));
  const {networks, REGIONS, angle} = await import(path.join(siteRoot, 'src', 'js', 'globe-net.js'));
  const onLand = p => kit.geoContains(kit.land, p);
  const nets = networks(onLand);
  assert.equal(nets.length, REGIONS.length);
  assert.deepEqual(networks(onLand), nets, 'the same picture on every visit');
  nets.forEach((net, i) => {
    const [lon, lat, r, n] = REGIONS[i];
    assert.equal(net.nodes.length, n, `region ${i} has its nodes`);
    for (const p of net.nodes) {
      assert.ok(onLand(p), `region ${i}: a node is in the sea`);
      // Networks stay inside their own region: nothing here joins one forest region to another.
      assert.ok(angle(p, [lon, lat]) < (r * 3.2 * Math.PI) / 180, `region ${i}: a node strays`);
    }
    // A tree plus one loop: every node is reached, with exactly one link more than a tree needs.
    assert.equal(net.edges.length, n);
    assert.equal(net.edges.filter(e => e.loop).length, 1);
    const seen = new Set([net.edges[0].a]);
    for (const e of net.edges.filter(e => !e.loop)) { assert.ok(seen.has(e.a), 'links join in growing order'); seen.add(e.b); }
    assert.equal(seen.size, n);
  });
});

test('the method page carries the detail the home page links to', () => {
  const m = html['method/index.html'], h = html['index.html'];
  for (const id of ['how', 'biomes', 'native']) assert.match(m, new RegExp(`<section id="${id}">`));
  for (const href of ['/method/#how', '/method/#biomes', '/method/#native']) assert.ok(h.includes(`href="${href}"`), href);
  assert.match(m, /It does not establish that wildlife moves, that genes flow, or that a stand is old growth/);
  assert.match(m, /A treatment that cuts crown trees is never one/);
});

test('the zoom through the scales and the tour readouts say only what the example shows', async () => {
  const h = html['index.html'], sys = html['system/index.html'];
  const {zoomScenes} = await import(path.join(siteRoot, 'scripts', 'system-figure.mjs'));
  assert.equal(await readFile(path.join(siteRoot, 'src', 'partials', 'zoom-scenes.html'), 'utf8'), zoomScenes(), 'run npm run figure:system');
  // Both stepped pictures use the shared markup tour.js drives, and read in full without it.
  for (const page of [h, sys]) {
    assert.match(page, /<div class="tour[^"]*" id="\w+" data-tour>/);
    for (const act of ['prev', 'play', 'next']) assert.match(page, new RegExp(`<button type="button" data-act="${act}"`));
    assert.match(page, /<div class="tour-controls" hidden>/);
  }
  assert.match(h, /The region, continent and Earth are illustrations of the aim, not maps/);
  assert.match(h, /<canvas id="zoom-globe"[^>]+role="img"[^>]+aria-label="[^"]{60,}"/);
  // The offer near the top sends paid work to the mapping service page and states its prices.
  const offer = h.slice(h.indexOf('<section class="offer"'), h.indexOf('</section>', h.indexOf('<section class="offer"')));
  assert.ok(offer.includes('href="/mapping/"'));
  assert.ok(offer.includes('A reviewed design is $1,200 for one ownership up to 1,000 acres, $1,500 for one co-op, and from $4,000 for a whole landscape. The first fit check is free.'));
  assert.ok(h.indexOf('<section id="valley"') < h.indexOf('<section class="offer"') && h.indexOf('<section class="offer"') < h.indexOf('<section id="scales">'), 'the offer comes straight after the real valley');

  // The tour's readouts, against the fixture and the engine.
  const engine = await import(path.join(siteRoot, 'src', 'vendor', 'dfm-engine.js'));
  const S = await import(path.join(siteRoot, 'src', 'js', 'system-engine.js'));
  const {UNITS} = await import(path.join(siteRoot, 'src', 'js', 'studio-units.js'));
  const base = engine.fixture.watershed({treatments: []});
  assert.deepEqual([base.coreAreas.length, base.streams.length, base.connectors.length, base.parcels.length], [4, 12, 2, 9]);
  assert.equal(UNITS.filter(u => u.where === 'Upland, clear of the spine').length, 6);
  const all = S.runDesign({...S.DEFAULT_DESIGN, joined: S.WOODLOTS}, engine);
  assert.equal(S.runFrontier(all.input, engine).committed.links.length, 6);
  assert.equal(all.result.linkedBefore.length, 6);
  for (const text of ['Four remnants. No pair of them is linked.', 'Fourteen candidate lines: twelve streams and two ridge links.', 'About 22 percent of the land. All six pairs linked on paper.',
    'Nine of nine woodlots joined. All six pairs linked through committed ground.', 'Six upland stands harvested. One stand stopped.', 'Gene flow: not yet measured.'])
    assert.ok(sys.includes(`data-readout="${text}"`), text);
});

test('pages, styles and scripts are revalidated on every visit, so a release is never seen half-updated', async () => {
  const conf = await readFile(path.join(siteRoot, 'nginx.conf'), 'utf8');
  const server = conf.replace(/^\s*location[^\n]*$/gm, '');
  assert.match(server, /add_header Cache-Control "no-cache" always;/);
  assert.match(conf, /location \/vendor\/ \{ add_header Cache-Control "no-cache" always;/);
  // Only the fonts, which never change under the same name, may be kept without asking.
  assert.equal((conf.match(/max-age/g) || []).length, 1);
  assert.match(conf, /location \/fonts\/ \{ add_header Cache-Control "public, max-age=31536000, immutable"/);
});

test('every page names the release on its stylesheet and scripts, and the globe cannot size itself', async () => {
  let version;
  for (const [name, h] of Object.entries(html)) {
    const css = h.match(/<link rel="stylesheet" href="\/styles\.css\?v=([0-9a-f]{10})">/);
    assert.ok(css, `${name}: versioned stylesheet`);
    version ??= css[1];
    assert.equal(css[1], version, `${name}: one version across the release`);
    for (const tag of scriptTags(h)) assert.ok(tag.includes(`?v=${version}"`), `${name}: ${tag}`);
    assert.doesNotMatch(h, /\{\{version\}\}/);
  }
  // A canvas whose pixel size set its own layout width doubled without end on a high-density screen
  // when the stylesheet was stale. The size is capped and the canvas is held to its container.
  const view = await readFile(path.join(siteRoot, 'src', 'js', 'globe-view.js'), 'utf8');
  assert.match(view, /Math\.min\(Math\.round\(box\.width\), MAX_SIZE\)/);
  assert.match(view, /canvas\.style\.maxWidth = '100%'/);
  const {MAX_SIZE} = await import(path.join(siteRoot, 'src', 'js', 'globe-net.js')).then(() => ({MAX_SIZE: Number(view.match(/MAX_SIZE = (\d+)/)[1])}));
  assert.ok(MAX_SIZE <= 1200);
});

test('a shared link restores only settings the studio knows, and a climate route is drawn along the spine', async () => {
  const {encodeDesign, decodeDesign} = await import(path.join(siteRoot, 'src', 'js', 'share.js'));
  const {lineGraph, pathBetween} = await import(path.join(siteRoot, 'src', 'js', 'route-lines.js'));
  const {UNITS, MODES} = await import(path.join(siteRoot, 'src', 'js', 'studio-units.js'));
  const S = await import(path.join(siteRoot, 'src', 'js', 'system-engine.js'));
  const allowed = {units: UNITS.map(u => u.id), modes: MODES, lots: S.WOODLOTS, terms: S.TERMS.map(t => t.id), tabs: ['design', 'test', 'commit', 'harvest']};
  const state = {minWidthM: 120, scale: 1.4, links: {'saddle-nw': false, 'saddle-e': true}, crossingE: 'assumed', reachM: 150, years: 40, warmingC: 1.5,
    joined: ['woodlot-1', 'woodlot-4'], commit: {'woodlot-1': 'easement', 'woodlot-4': 'none'}, units: {...Object.fromEntries(UNITS.map(u => [u.id, 'off'])), [UNITS[6].id]: 'harvest'}, tab: 'commit'};
  const code = encodeDesign(state);
  assert.match(code, /^[A-Za-z0-9_-]+$/);
  const back = decodeDesign(`#d=${code}`, allowed);
  for (const k of Object.keys(state)) assert.deepEqual(back[k], state[k], k);
  // No design, a broken one, or one from another version: nothing is restored.
  const pack = o => Buffer.from(JSON.stringify(o)).toString('base64url');
  for (const hash of ['', '#studio', '#d=', '#d=%%%', `#d=${pack({v: 2, w: 100})}`, `#d=${pack([1])}`, `#d=${'A'.repeat(2001)}`]) assert.equal(decodeDesign(hash, allowed), null, hash);
  // Values outside the studio's ranges and names it does not know are dropped, never passed on.
  const odd = decodeDesign(`#d=${pack({v: 1, w: 9999, s: 'wide', r: 110, y: -10, c: 2, x: '<script>', j: ['woodlot-2', 'woodlot-99', {a: 1}], k: {'woodlot-2': 'forever', 'woodlot-99': 'easement'}, u: {[UNITS[0].id]: 'burn', nope: 'harvest'}, t: 'admin'})}`, allowed);
  assert.deepEqual(odd, {warmingC: 2, joined: ['woodlot-2'], commit: {}, units: Object.fromEntries(UNITS.map(u => [u.id, 'off']))});

  // Route drawing: along the lines between two cores, never through a harvested stand, null when cut off.
  const engine = await import(path.join(siteRoot, 'src', 'vendor', 'dfm-engine.js'));
  const {toDrawing} = await import(path.join(siteRoot, 'src', 'js', 'reach.js'));
  const base = engine.fixture.watershed({treatments: []});
  const lines = [...base.streams, ...base.connectors].map(f => f.geometry.coordinates.map(toDrawing));
  const ring = Object.fromEntries(base.coreAreas.map(f => [f.properties.dfm_id, f.geometry.coordinates[0].slice(0, -1).map(toDrawing)]));
  const graph = lineGraph(lines);
  const length = pts => pts.slice(1).reduce((t, p, i) => t + Math.hypot(p[0] - pts[i][0], p[1] - pts[i][1]), 0);
  for (const a of Object.keys(ring)) for (const b of Object.keys(ring)) if (a < b) {
    const route = pathBetween(graph, ring[a], ring[b]);
    assert.ok(route && route.length > 2, `${a} to ${b}`);
    // It follows the lines: every step is a short one, not a jump across the map.
    for (let i = 1; i < route.length; i++) assert.ok(Math.hypot(route[i][0] - route[i - 1][0], route[i][1] - route[i - 1][1]) <= 12, `${a} to ${b} step ${i}`);
  }
  const unit = id => UNITS.find(u => u.id === id).ring;
  const within = ring => ([x, y]) => x >= Math.min(...ring.map(p => p[0])) && x <= Math.max(...ring.map(p => p[0])) && y >= Math.min(...ring.map(p => p[1])) && y <= Math.max(...ring.map(p => p[1]));
  // North to west goes over the ridge link; with the saddle block harvested the drawing goes round by the streams.
  const over = pathBetween(graph, ring['core-n'], ring['core-w']);
  assert.ok(over.some(within(unit('saddle'))), 'the direct way crosses the northwest ridge link');
  const round = pathBetween(lineGraph(lines, {blocked: [unit('saddle')]}), ring['core-n'], ring['core-w']);
  assert.ok(round && !round.some(within(unit('saddle'))) && length(round) > length(over));
  // North to south has only the main river: with that stand harvested there is no way to draw, as the check finds no link.
  assert.ok(pathBetween(graph, ring['core-n'], ring['core-s']).some(within(unit('main-stem'))));
  assert.equal(pathBetween(lineGraph(lines, {blocked: [unit('main-stem')]}), ring['core-n'], ring['core-s']), null);
  assert.equal(pathBetween(lineGraph(lines.slice(0, 2)), ring['core-n'], ring['core-s']), null);
});

test('Open your own landscape reads a package, applies the page\'s choices and runs the engine, and nothing leaves the page', async () => {
  const engine = await import(path.join(siteRoot, 'src', 'vendor', 'dfm-engine.js'));
  const O = await import(path.join(siteRoot, 'src', 'js', 'own-engine.js'));
  const S = await import(path.join(siteRoot, 'src', 'js', 'system-engine.js'));
  const {EXAMPLES} = await import(path.join(siteRoot, 'src', 'vendor', 'dfm-examples.js'));
  const by = Object.fromEntries(EXAMPLES.map(e => [e.id, e]));
  assert.deepEqual(Object.keys(by), ['watershed-lines', 'woodlot-clearcut', 'prairie-stepping-stones', 'terrain-plateau', 'terrain-mountain', 'terrain-coast', 'terrain-delta', 'terrain-lakes']);
  const open = id => { const r = O.readPackage(JSON.stringify(by[id].package), engine); assert.equal(r.status, 'ok', id); return r; };

  // What cannot be read says why, in words a landowner can act on, and never throws.
  const why = text => { const r = O.readPackage(text, engine); assert.equal(r.status, 'unreadable'); return r.reasons.join(' '); };
  assert.match(why(''), /empty/);
  assert.match(why('{nope'), /not JSON/);
  assert.match(why('[1,2]'), /does not hold a Landscape Package/);
  assert.match(why(JSON.stringify({type: 'FeatureCollection', features: []})), /plain GeoJSON/);
  assert.match(why(JSON.stringify({layers: {}})), /no dfm_package version/);
  assert.match(why(JSON.stringify({...by['woodlot-clearcut'].package, dfm_package: '9.0'})), /Unsupported DFM package version/);
  assert.match(why(JSON.stringify({...by['woodlot-clearcut'].package, crs: 'EPSG:3857'})), /WGS84/);
  assert.match(why(JSON.stringify({...by['woodlot-clearcut'].package, layers: {...by['woodlot-clearcut'].package.layers, roads: [{type: 'Road'}], parcels: 'all'}})), /not lists of GeoJSON features: parcels, roads/);
  assert.match(why('x'.repeat(O.MAX_BYTES + 1)), /larger than 5 MB/);
  // The agent server's example files wrap their package; they open as they are.
  assert.equal(O.readPackage(JSON.stringify({about: 'x', package: by['woodlot-clearcut'].package}), engine).status, 'ok');

  // The woodlot: a clearcut across the only corridor fails; left out of the plan, the same file passes.
  const lot = open('woodlot-clearcut');
  assert.equal(O.draftsByDefault(lot.input), false);
  const cut = O.runOwn(O.applyPlan(lot.input), engine);
  assert.deepEqual([cut.drafted, cut.result.status, cut.result.linkedBefore.length, cut.result.linkedAfter.length], [false, 'fail', 1, 0]);
  assert.equal(cut.result.inputChecksum, engine.checkConnectivitySync(engine.fromLandscapePackage(by['woodlot-clearcut'].package)).inputChecksum, 'unchanged choices leave the input exactly as the file has it');
  const plan = O.planOf(lot.input);
  assert.deepEqual(plan.treatments.map(t => t.id), ['harvest-3']);
  assert.deepEqual(plan.parcels.map(p => [p.id, p.consent, p.recorded]), [['parcel-west', 'covered', null], ['parcel-east', 'none', null]]);
  const spared = O.runOwn(O.applyPlan(lot.input, {skip: ['harvest-3']}), engine);
  assert.deepEqual([spared.result.status, spared.result.linkedAfter.length], ['pass', 1]);

  // Parcel choices: consent and what is signed, written as the engine's own records.
  const chosen = O.applyPlan(lot.input, {parcels: {'parcel-west': 'out', 'parcel-east': 'easement', 'no-such-parcel': 'easement'}});
  const props = Object.fromEntries(chosen.parcels.map(f => [f.properties.dfm_id, f.properties]));
  assert.deepEqual(props['parcel-west'], {dfm_id: 'parcel-west', consent: 'none'});
  assert.deepEqual(props['parcel-east'], {dfm_id: 'parcel-east', consent: 'covered', consent_ref: 'studio-parcel-east', consent_instrument: 'easement', consent_permanent: true});
  assert.equal(O.applyPlan(lot.input, {parcels: {'parcel-west': 'forever'}}).parcels[0], lot.input.parcels[0], 'an unknown choice changes nothing');
  assert.deepEqual(O.PARCEL_CHOICES.map(c => c.id), ['recorded', 'out', ...S.TERMS.map(t => t.id)]);

  // The watershed has lines and no retained habitat: the spine is drafted first, and the answer says so.
  const lines = open('watershed-lines');
  assert.equal(O.draftsByDefault(lines.input), true);
  let seen = null;
  const drafted = O.runOwn(O.applyPlan(lines.input), engine, {onDraft: d => { seen = d.status; }});
  assert.deepEqual([drafted.drafted, seen, drafted.result.status, drafted.result.linkedAfter.length], [true, 'ok', 'pass', 6]);
  assert.equal(drafted.input.retained.length, drafted.draft.features.length);
  // The further questions run on it as they do in the studio.
  assert.equal(S.runNetwork(drafted.input, engine).weakPoints.length, 3);
  assert.equal(S.runFrontier(drafted.input, engine).frontier[0].parcel, 'woodlot-4');
  // A file with no spine lines has no weak-point search to run, and says so instead of failing.
  const bare = S.runNetwork(cut.input, engine);
  assert.deepEqual([bare.status, bare.weakPoints], ['ok', null]);
  // The prairie keeps its own patches; drafting adds corridors along its lines to them.
  const prairie = open('prairie-stepping-stones');
  assert.equal(O.draftsByDefault(prairie.input), false);
  const added = O.runOwn(prairie.input, engine, {draft: true});
  assert.equal(added.input.retained.length, prairie.input.retained.length + added.draft.features.length);
  assert.equal(added.result.linkedBefore.length, 6);

  // The receipt names the engine, the checksum and each parameter's source.
  const receipt = O.receiptFor(drafted.input, drafted.result, engine, {spineEngine: drafted.draft.engine});
  assert.equal(receipt.inputChecksum, drafted.result.inputChecksum);
  assert.equal(receipt.bundledFrom, engine.BUNDLED_FROM);
  assert.ok(receipt.parameters.find(p => p.name === 'minWidthM').source);
  assert.ok(receipt.parameters.every(p => !/Source$/.test(p.name)));

  // Map fitting: a known square at the equator measures right and lands inside the drawing.
  const {extentOf, projector, pathOf, areaM2} = await import(path.join(siteRoot, 'src', 'js', 'map-fit.js'));
  const d = 1000 / 111195.08, square = {type: 'Polygon', coordinates: [[[0, 0], [d, 0], [d, d], [0, d], [0, 0]]]};
  assert.ok(Math.abs(areaM2(square) - 1e6) < 500);
  assert.ok(Math.abs(areaM2({type: 'Polygon', coordinates: [square.coordinates[0], [[d / 4, d / 4], [d / 2, d / 4], [d / 2, d / 2], [d / 4, d / 2], [d / 4, d / 4]]]}) - 937500) < 500, 'holes are subtracted');
  assert.equal(extentOf([]), null);
  const fit = projector(extentOf([{geometry: square}]));
  assert.ok(Math.abs(fit.mPerUnit * (fit.width - 28) - 1000) < 1);
  for (const [x, y] of square.coordinates[0].map(fit.toXY)) assert.ok(x >= 0 && x <= fit.width && y >= 0 && y <= fit.height);
  assert.match(pathOf(square, fit.toXY), /^M[\d. ]+(L[\d. ]+){4}Z$/);
  assert.equal(pathOf({type: 'Point', coordinates: [0, 0]}, fit.toXY), '');

  // The page: says where the file goes, offers every choice the script binds, and makes no request.
  const h = html['studio/open/index.html'];
  assert.match(h, /It is not uploaded: the site's security policy lets its scripts send nothing anywhere/);
  assert.match(h, /Roads, water and ownership still come from a file: this page shows no aerial imagery and does not draw them/);
  assert.match(h, /A sketch is as accurate as your hand on this map\. It is marked as sketched in the package, and is no substitute for a surveyed boundary/);
  assert.match(h, /It does not establish that wildlife moves through them, that genes flow, that a stand is old growth, or that a plan meets any regulation/);
  for (const id of ['open-app', 'o-file', 'o-examples', 'o-facts', 'o-plan', 'o-draft', 'o-draft-row', 'o-draft-hint', 'o-units', 'o-units-box', 'o-parcels', 'o-parcels-box', 'o-drop', 'o-svg', 'o-caption',
    'o-status', 'o-status-word', 'o-status-note', 'o-stage', 'o-reasons', 'o-warnings', 'o-warnings-box', 'o-results', 'o-links', 'o-links-note', 'o-area', 'o-area-note', 'o-timeline', 'o-engine', 'o-checksum',
    'o-download', 'o-download-result', 'o-print', 'o-receipt', 'o-receipt-list', 'o-sketch-box', 'o-sketch-harvest', 'o-sketch-light', 'o-sketch-retained', 'o-sketch-core', 'o-elev-box', 'o-elev-area', 'o-elev-area-out', 'o-elev-saddles', 'o-elev-saddles-out', 'o-elev-ridges', 'o-elev-note', 'o-elev-agree', 'o-key-mapped', 'o-elev-warnings', 'o-loops-box', 'o-loops-go', 'o-loops-add', 'o-loops-clear', 'o-loops-covered', 'o-loops-covered-row', 'o-loops-out', 'o-loops-note', 'o-loops-list', 'o-loops-added', 'o-sketch-note', 'o-sketch-tools', 'o-sketch-finish', 'o-sketch-undo', 'o-sketch-cancel', 'o-sketches',
    'o-ask-shares', 'o-owners', 'o-owners-lede', 'o-owners-table', 'o-owners-body', 'o-owners-note', 'o-appendix', 'o-invite', 'o-print-invite',
    ...['network', 'climate', 'frontier', 'commitments'].flatMap(w => [`o-ask-${w}`, `o-${w}-box`, `o-${w}`, `o-${w}-note`])])
    assert.equal((h.match(new RegExp(`\\sid="${id}"`, 'g')) || []).length, 1, id);
  for (const file of ['open.js', 'own-engine.js', 'map-fit.js', 'studio-worker.js']) {
    const src = await readFile(path.join(siteRoot, 'src', 'js', file), 'utf8');
    assert.doesNotMatch(src, /\bfetch\s*\(|XMLHttpRequest|sendBeacon|WebSocket|EventSource|localStorage|sessionStorage|indexedDB|document\.cookie/, `${file}: no network and no storage`);
  }
  assert.doesNotMatch(await readFile(path.join(siteRoot, 'src', 'js', 'open.js'), 'utf8'), /location\.(hash|search|href)|history\./, 'nothing about the file goes in the address');
});

test('a sketch on an opened landscape is checked like any other shape, and a bad sketch is refused with the reason', async () => {
  const engine = await import(path.join(siteRoot, 'src', 'vendor', 'dfm-engine.js'));
  const O = await import(path.join(siteRoot, 'src', 'js', 'own-engine.js'));
  const {extentOf, projector} = await import(path.join(siteRoot, 'src', 'js', 'map-fit.js'));
  const {EXAMPLES} = await import(path.join(siteRoot, 'src', 'vendor', 'dfm-examples.js'));
  const lot = O.readPackage(JSON.stringify(EXAMPLES.find(e => e.id === 'woodlot-clearcut').package), engine).input;
  // A rectangle across the woodlot's one corridor, west of the file's own clearcut.
  const [w, s, e, n] = extentOf(lot.retained), x0 = w + (e - w) * 0.08, x1 = w + (e - w) * 0.14, pad = (n - s) * 0.5;
  const across = [[x0, s - pad], [x1, s - pad], [x1, n + pad], [x0, n + pad]];
  const run = added => O.runOwn(O.applyPlan(lot, {skip: ['harvest-3'], added}), engine).result;

  // With the file's clearcut left out the plan passes; a sketched harvest across the corridor fails it, by name.
  assert.equal(run([]).status, 'pass');
  const cut = run([{kind: 'harvest', id: 'sketch-harvest-1', ring: across}]);
  assert.equal(cut.status, 'fail');
  assert.match(cut.reasons.join(' '), /sketch-harvest-1/);
  // The same footprint as a permitted light thinning passes, with a warning that names it.
  const thin = run([{kind: 'light', id: 'sketch-thinning-1', ring: across}]);
  assert.equal(thin.status, 'pass');
  assert.match(thin.warnings.join(' '), /sketch-thinning-1 overlaps retained habitat or a core as a permitted light treatment/);
  // Sketched retained habitat is added to the file's; a sketched unit can be taken out of the plan like any other.
  const kept = O.applyPlan(lot, {added: [{kind: 'retained', id: 'sketch-retained-1', ring: across}, {kind: 'harvest', id: 'sketch-harvest-2', ring: across}], skip: ['sketch-harvest-2']});
  assert.equal(kept.retained.length, lot.retained.length + 1);
  assert.deepEqual(kept.treatments.map(f => f.properties.dfm_id), ['harvest-3']);
  // Every sketch says it is one, in the feature and so in the downloaded package.
  const f = O.sketchFeature({kind: 'light', id: 'sketch-thinning-1', ring: across});
  assert.equal(f.properties.sketched, true);
  assert.match(f.properties.reason, /Record the real reason for the permission before relying on this result/);
  assert.deepEqual(f.geometry.coordinates[0][0], f.geometry.coordinates[0].at(-1), 'the ring is closed');
  const pkg = engine.toLandscapePackage(O.applyPlan(lot, {added: [{kind: 'harvest', id: 'sketch-harvest-1', ring: across}]}), {name: 'x'});
  assert.equal(pkg.layers.treatments.find(t => t.properties.dfm_id === 'sketch-harvest-1').properties.sketched, true);

  // Refused, each with its reason; nothing refused reaches the engine.
  const d = (e - w) / 10;
  assert.match(O.ringProblem([[w, s], [e, s]]), /at least three corners/);
  assert.match(O.ringProblem([[w, s], [e, n], [e, s], [w, n]]), /crosses itself/);
  assert.match(O.ringProblem([[w, s], [w, s], [e, n]]), /same place/);
  assert.match(O.ringProblem([[w, s], [w + 1e-7, s], [w, s + 1e-7]]), /smaller than 100 square meters/);
  assert.match(O.ringProblem([[w, s], [e, s], [e, 'north']]), /not a longitude and latitude/);
  assert.match(O.ringProblem(Array.from({length: O.MAX_CORNERS + 1}, (_, i) => [w + Math.cos(i) * d, s + Math.sin(i) * d])), /at most 60 corners/);
  assert.equal(O.ringProblem(across), null);
  for (const bad of [{kind: 'bonfire', id: 'sketch-harvest-1', ring: across}, {kind: 'harvest', id: 'harvest-3', ring: across}, {kind: 'harvest', id: 'sketch-harvest-1', ring: [[w, s], [e, n], [e, s], [w, n]]}, null, 7])
    assert.equal(O.applyPlan(lot, {added: [bad]}).treatments.length, lot.treatments.length, JSON.stringify(bad));
  // A second sketch with an ID already used is dropped, and no more than the limit are kept.
  assert.equal(O.applyPlan(lot, {added: [{kind: 'harvest', id: 'sketch-harvest-1', ring: across}, {kind: 'harvest', id: 'sketch-harvest-1', ring: across}]}).treatments.length, lot.treatments.length + 1);
  const many = Array.from({length: O.MAX_SKETCHES + 5}, (_, i) => ({kind: 'harvest', id: `sketch-harvest-${i + 1}`, ring: across}));
  assert.equal(O.applyPlan(lot, {added: many}).treatments.length, lot.treatments.length + O.MAX_SKETCHES);

  // A corner clicked on the map comes back as the same place on the ground, to within a few centimeters.
  const fit = projector(extentOf([...lot.coreAreas, ...lot.retained]));
  for (const p of across) { const q = fit.toLonLat(fit.toXY(p)); assert.ok(Math.abs(q[0] - p[0]) < 5e-7 && Math.abs(q[1] - p[1]) < 5e-7); }
});

test('the stylesheet\'s braces balance, so no rule is silently dropped', async () => {
  // A stray closing brace makes a browser discard the rule that follows it, with no error anywhere.
  const css = (await readFile(path.join(siteRoot, 'src', 'styles.css'), 'utf8')).replace(/\/\*[\s\S]*?\*\//g, '').replace(/"[^"\n]*"|'[^'\n]*'/g, '""');
  let depth = 0, line = 1;
  for (const ch of css) {
    if (ch === '\n') line++;
    else if (ch === '{') depth++;
    else if (ch === '}') { depth--; assert.ok(depth >= 0, `styles.css line ${line}: a closing brace with nothing open`); }
    assert.ok(depth <= 3, `styles.css line ${line}: nested deeper than expected`);
  }
  assert.equal(depth, 0, 'styles.css: a block is left open');
});

test('what the spine asks of each owner: shares from the engine against the design band, and sheets that claim no more', async () => {
  const engine = await import(path.join(siteRoot, 'src', 'vendor', 'dfm-engine.js'));
  const O = await import(path.join(siteRoot, 'src', 'js', 'own-engine.js'));
  const S = await import(path.join(siteRoot, 'src', 'js', 'system-engine.js'));
  const {EXAMPLES} = await import(path.join(siteRoot, 'src', 'vendor', 'dfm-examples.js'));
  const lines = O.runOwn(O.readPackage(JSON.stringify(EXAMPLES[0].package), engine).input, engine);
  const sh = S.runShares(lines.input, engine);
  assert.equal(sh.status, 'ok');
  // The landscape is inside the design band while three owners are asked for more than it.
  assert.deepEqual([sh.band, sh.bandFromFile, sh.total.band, Math.round(sh.total.share * 100)], [[0.2, 0.3], false, 'within', 22]);
  assert.deepEqual(sh.parcels.filter(p => p.band === 'above').map(p => [p.parcel, Math.round(p.share * 100)]), [['woodlot-1', 31], ['woodlot-2', 38], ['woodlot-3', 33]]);
  assert.match(sh.bandSource, /a design choice, not a tested threshold/);
  // A band the file records is used instead of the page's.
  const own = S.runShares({...lines.input, params: {...lines.input.params, retainedShareBand: [0, 0.5], retainedShareBandSource: 'Co-op policy'}}, engine);
  assert.deepEqual([own.bandFromFile, own.bandSource, own.parcels.filter(p => p.band !== 'within').length], [true, 'Co-op policy', 0]);
  // The owner named next is in the table, so an invitation can say what is asked of them.
  const next = S.runFrontier(lines.input, engine).frontier[0].parcel;
  const mine = sh.parcels.find(p => p.parcel === next);
  assert.deepEqual([next, Math.round(mine.share * 100), mine.band], ['woodlot-4', 27, 'within']);

  // The printed sheets: built from results, with the limits on them and nothing sold or promised.
  const src = await readFile(path.join(siteRoot, 'src', 'js', 'open.js'), 'utf8');
  assert.match(src, /It does not establish that wildlife moves through them, that genes flow, that a stand is old growth, or that the plan meets any regulation/);
  assert.match(src, /What nobody can promise you/);
  assert.match(src, /A structural map, not a survey and not an offer/);
  assert.match(src, /The line on the map is a proposal/);
  assert.doesNotMatch(src, /guarantee|certif|proven|[€£]\d|\$\d{2,}/i);
  const css = await readFile(path.join(siteRoot, 'src', 'styles.css'), 'utf8');
  assert.match(css, /\.print-sheet\{display:none\}/, 'sheets never show on screen');
  assert.match(css, /\.button\[hidden\]\{display:none\}/, 'a hidden button is hidden');
  const h = html['studio/open/index.html'];
  assert.match(h, /<article id="o-appendix" class="print-sheet" aria-hidden="true"><\/article>/);
  assert.match(h, /<article id="o-invite" class="print-sheet" aria-hidden="true"><\/article>/);
});

test('any topography: each terrain example opens, drafts and checks in the page\'s own code, and the method page says only what the engine finds', async () => {
  const engine = await import(path.join(siteRoot, 'src', 'vendor', 'dfm-engine.js'));
  const O = await import(path.join(siteRoot, 'src', 'js', 'own-engine.js'));
  const S = await import(path.join(siteRoot, 'src', 'js', 'system-engine.js'));
  const {EXAMPLES} = await import(path.join(siteRoot, 'src', 'vendor', 'dfm-examples.js'));
  const {terrainFigures, TERRAIN_NOTES} = await import(path.join(siteRoot, 'scripts', 'system-figure.mjs'));
  assert.equal(await readFile(path.join(siteRoot, 'src', 'partials', 'terrains.html'), 'utf8'), terrainFigures(), 'run npm run figure:system');
  const run = (id, change = x => x) => {
    const read = O.readPackage(JSON.stringify(EXAMPLES.find(e => e.id === id).package), engine);
    assert.equal(read.status, 'ok', id);
    const input = change(read.input);
    assert.equal(O.draftsByDefault(input), true, `${id}: lines and nothing retained, so the spine is drafted`);
    const r = O.runOwn(input, engine);
    assert.deepEqual([r.drafted, r.result.status], [true, 'pass'], id);
    return {...r, network: S.runNetwork(r.input, engine), climate: S.runClimate(r.input, r.result, engine), shares: S.runShares(r.input, engine), frontier: S.runFrontier(r.input, engine)};
  };
  const pairs = r => { const n = r.result.cores.length; return [r.result.linkedAfter.length, (n * (n - 1)) / 2]; };
  const land = Object.fromEntries(Object.keys(TERRAIN_NOTES).map(id => [id, run(id)]));
  for (const r of Object.values(land)) for (const k of ['network', 'climate', 'shares', 'frontier']) assert.equal(r[k].status, 'ok');

  // Dry plateau: a landscape with no stream is drafted from its links alone.
  const plateau = land['terrain-plateau'];
  assert.equal(O.lineCount(plateau.input), 3);
  assert.equal(plateau.input.streams?.length ?? 0, 0);
  assert.deepEqual([...pairs(plateau), plateau.network.loops, plateau.network.weakPoints.length, plateau.network.robustPairs], [3, 3, 1, 0, 3]);
  // Mountain: the valley floor's route runs upslope to the alpine core.
  const mountain = land['terrain-mountain'], floor = mountain.climate.cores.find(c => c.id === 'valley-floor');
  assert.deepEqual([...pairs(mountain), floor.status, floor.coolest.id, floor.coolingC], [3, 3, 'route', 'alpine', 7.5]);
  // Coast: linked across the inlet only within the recorded crossing distance.
  assert.deepEqual(pairs(land['terrain-coast']), [3, 3]);
  const noGap = run('terrain-coast', input => ({...input, params: Object.fromEntries(Object.entries(input.params).filter(([k]) => !k.startsWith('gapCrossing')))}));
  assert.deepEqual(pairs(noGap), [1, 3]);
  assert.equal(land['terrain-coast'].input.params.gapCrossingM, 60);
  // Delta: a loop in the streams, and weak points that remain.
  const delta = land['terrain-delta'];
  assert.deepEqual([...pairs(delta), delta.network.loops], [6, 6, 1]);
  assert.ok(delta.network.weakPoints.length > 0);
  // Lake country: the shores are robust; the island is unlinked.
  const lakes = land['terrain-lakes'];
  assert.deepEqual([...pairs(lakes), lakes.network.robustPairs, lakes.network.weakPoints.length], [1, 3, 1, 0]);
  assert.match(lakes.result.warnings.join(' '), /Cores island and west-shore are not linked/);

  // The page's captions are these findings, and it says what is not built.
  const h = html['method/index.html'];
  for (const [name, carries, found] of Object.values(TERRAIN_NOTES)) for (const text of [name, carries, found]) assert.ok(h.includes(text), text);
  assert.match(h, /Given a grid of elevations, the engine reads the lines off the terrain itself/);
  assert.match(h, /on flat land the lines follow the fill more than the ground, which the result reports/);
  assert.match(h, /Roads, open water, ownership and the old growth itself are not read from elevation/);
  assert.match(h, /It records why the line is there\. It never changes how the link is tested/);
  assert.match(html['index.html'], /<a href="\/method\/#terrain">/);
  // The invitation describes the land in the file's own terms, not as stream country.
  const src = await readFile(path.join(siteRoot, 'src', 'js', 'open.js'), 'utf8');
  assert.doesNotMatch(src, /along the streams and ridges|follows the streams/);
});

test('lines from elevation on the open page: an Esri grid is read, the engine finds the lines, and sketched cores make it checkable', async () => {
  const engine = await import(path.join(siteRoot, 'src', 'vendor', 'dfm-engine.js'));
  const O = await import(path.join(siteRoot, 'src', 'js', 'own-engine.js'));
  const M = (2 * Math.PI * 6371008.8) / 360;
  // The fictional hills, written out as the .asc a GIS would export, come back as the same grid.
  const hills = O.fictionalHills(60, 30);
  const asc = g => `ncols ${g.cols}\nnrows ${g.rows}\nxllcorner ${g.west}\nyllcorner ${g.south}\ncellsize ${g.cellDeg}\nNODATA_value -9999\n` + Array.from({length: g.rows}, (_, r) => g.values.slice(r * g.cols, (r + 1) * g.cols).join(' ')).join('\n') + '\n';
  const read = O.parseAsciiGrid(asc(hills));
  assert.equal(read.status, 'ok', read.reasons?.join(' '));
  assert.deepEqual([read.grid.cols, read.grid.rows, read.coarsened], [60, 60, 1]);
  assert.ok(read.grid.values.every((v, i) => Math.abs(v - hills.values[i]) < 0.06));
  // xllcenter grids, CRLF line ends and lower-case headers read the same.
  const centered = O.parseAsciiGrid(asc(hills).replace('xllcorner 0', `XLLCENTER ${hills.cellDeg / 2}`).replace('yllcorner 0', `YLLCENTER ${hills.cellDeg / 2}`).replace(/\n/g, '\r\n'));
  assert.equal(centered.status, 'ok');
  assert.ok(Math.abs(centered.grid.west) < 1e-12 && Math.abs(centered.grid.south) < 1e-12);
  // What cannot be read says why.
  const why = text => { const r = O.parseAsciiGrid(text); assert.equal(r.status, 'unreadable'); return r.reasons.join(' '); };
  assert.match(why(''), /empty/);
  assert.match(why('{"dfm_package": "1.0"}'), /not an Esri ASCII grid/);
  assert.match(why('ncols 3\nnrows 3\nxllcorner 500000\nyllcorner 4900000\ncellsize 30\n1 2 3 4 5 6 7 8 9\n'), /projected coordinates.*WGS84 longitude and latitude \(EPSG:4326\)/);
  assert.match(why('ncols 3\nnrows 3\nxllcorner 0\nyllcorner 0\ncellsize 0.001\n1 2 3 4 5\n'), /holds only 5 values/);
  assert.match(why('ncols 3000\nnrows 3000\nxllcorner 0\nyllcorner 0\ncellsize 0.0001\n'), /at most four million cells/);
  // A grid too large for the page is averaged down, and the north edge stays where it was.
  const big = {...O.fictionalHills(420, 10)}, coarse = O.parseAsciiGrid(asc(big));
  assert.equal(coarse.status, 'ok');
  assert.deepEqual([coarse.grid.cols, coarse.grid.rows, coarse.coarsened], [210, 210, 2]);
  assert.ok(coarse.grid.cols * coarse.grid.rows <= O.PAGE_MAX_CELLS);
  assert.ok(Math.abs((coarse.grid.south + coarse.grid.rows * coarse.grid.cellDeg) - (big.south + big.rows * big.cellDeg)) < 1e-12);

  // The landscape the page builds from the example: lines and nothing else, with its settings recorded.
  const land = O.elevationLandscape(O.fictionalHills(), {}, engine, 'Fictional hills');
  assert.equal(land.status, 'ok');
  assert.deepEqual([land.counts.coreAreas, land.counts.parcels, land.counts.retained], [0, 0, 0]);
  assert.ok(land.counts.streams > 10 && land.counts.connectors > 10);
  assert.deepEqual(land.elevation.options, O.ELEVATION_DEFAULTS);
  assert.equal(land.elevation.summary.saddles, O.ELEVATION_DEFAULTS.saddles);
  assert.match(land.sources.streams.notes, /Streams where at least 15 ha drain\. Chosen on dendriticforest\.com for a first look/);
  assert.match(land.input.params.minWidthSource, /record the width your own species and source call for/);
  assert.equal(land.elevation.relief.shade.length, land.elevation.relief.cols * land.elevation.relief.rows);
  assert.ok(land.elevation.relief.shade.every(v => v >= 0 && v <= 255));
  // A coarser threshold draws fewer streams from the same ground.
  assert.ok(O.elevationLandscape(O.fictionalHills(), {streamAreaHa: 100}, engine).counts.streams < land.counts.streams);
  // With no core areas the check cannot run, and says what is missing; the spine is still drafted from the lines.
  assert.equal(O.draftsByDefault(land.input), true);
  const bare = O.runOwn(O.applyPlan(land.input), engine);
  assert.equal(bare.draft.status, 'ok');
  assert.equal(bare.result.status, 'incomplete');
  assert.match(bare.result.reasons.join(' '), /At least two core areas are needed/);
  // Two core areas sketched across the largest stream, at its two ends: the check runs and finds them linked along it.
  const trunk = land.input.streams.reduce((a, b) => (b.properties.drainage_m2 > a.properties.drainage_m2 ? b : a)).geometry.coordinates;
  const square = ([lon, lat], half = 90) => { const d = half / M; return [[lon - d, lat - d], [lon + d, lat - d], [lon + d, lat + d], [lon - d, lat + d]]; };
  const added = [{kind: 'core', id: 'sketch-core-1', ring: square(trunk[0])}, {kind: 'core', id: 'sketch-core-2', ring: square(trunk.at(-1))}];
  const cores = O.applyPlan(land.input, {added});
  assert.deepEqual(cores.coreAreas.map(f => [f.properties.dfm_id, f.properties.core_class, f.properties.sketched]), [['sketch-core-1', 'old-growth-candidate', true], ['sketch-core-2', 'old-growth-candidate', true]]);
  const linked = O.runOwn(cores, engine);
  assert.deepEqual([linked.drafted, linked.result.status, linked.result.linkedAfter.length], [true, 'pass', 1]);
  // The page offers the control for every setting it sends.
  const h = html['studio/open/index.html'];
  assert.match(h, /open an elevation grid \(Esri ASCII, in WGS84 degrees\) and the engine finds the streams, ridges and saddles itself/);
  assert.match(h, /These settings are yours, and the package records them as chosen here/);
});

test('real ground: the bundled valley is read by the engine, compared with the state\'s mapped streams, and credited', async () => {
  const engine = await import(path.join(siteRoot, 'src', 'vendor', 'dfm-engine.js'));
  const O = await import(path.join(siteRoot, 'src', 'js', 'own-engine.js'));
  const {REAL_TERRAIN: T} = await import(path.join(siteRoot, 'src', 'vendor', 'real-terrain.js'));
  assert.equal(T.grid.decimeters.length, T.grid.cols * T.grid.rows);
  assert.ok(T.grid.cols * T.grid.rows <= O.PAGE_MAX_CELLS);
  assert.ok(T.mapped.length > 20 && T.mapped.every(f => f.geometry.type === 'LineString' && f.geometry.coordinates.length >= 2));
  // Public layers only, each named with where and when it was fetched; nothing about ownership.
  assert.match(T.sources.elevation, /Terrain Tiles \(terrarium\), zoom 12, fetched \d{4}-\d\d-\d\d/);
  assert.match(T.sources.mapped, /Vermont Center for Geographic Information, VT Hydrography Dataset/);
  assert.match(T.sources.attribution, /USGS 3DEP/);
  assert.deepEqual(Object.keys(T).sort(), ['about', 'grid', 'mapped', 'name', 'sources']);
  const real = O.realTerrain(T);
  const elevations = real.grid.values;
  assert.ok(Math.min(...elevations) > 100 && Math.max(...elevations) < 1400, 'Vermont elevations in meters');
  const land = O.elevationLandscape(real.grid, real.options, engine, real.name, real.compare);
  assert.equal(land.status, 'ok');
  const a = land.elevation.agreement;
  // The page states these shares; the method page's "about three quarters" is the wider measurement in docs/TERRAIN_VALIDATION.md.
  assert.deepEqual([a.toleranceM, Math.round(a.mappedFound * 100), Math.round(a.derivedOnMapped * 100)], [40, 71, 61]);
  assert.ok(a.mappedKm > 15 && a.mappedKm < 30);
  assert.equal(land.elevation.mapped, T.mapped);
  // Lowering the threshold finds more of the mapped streams and puts less of the reading on them.
  const fine = O.elevationLandscape(real.grid, {streamAreaHa: 5}, engine, real.name, real.compare).elevation.agreement;
  assert.ok(fine.mappedFound > a.mappedFound && fine.derivedOnMapped < a.derivedOnMapped);
  // Without a mapped layer there is nothing to compare, and nothing is claimed.
  assert.equal(O.elevationLandscape(O.fictionalHills(), {}, engine).elevation.agreement, undefined);
  const m = html['method/index.html'];
  assert.match(m, /75 percent of mapped length found in a mountain valley, 74 percent on a lowland plain/);
  assert.match(m, /Neither layer is the ground truth, and two boxes in one state is a start, not a validation/);
  const doc = await readFile(path.join(siteRoot, '..', '..', 'docs', 'TERRAIN_VALIDATION.md'), 'utf8').catch(() => null);
  if (doc) { assert.match(doc, /\| \*\*12 ha\*\* \| \*\*736\*\* \| \*\*5\*\* \| \*\*75%\*\* \| \*\*73%\*\* \|/); assert.match(doc, /\| \*\*5 ha\*\* \| \*\*1,814\*\* \| \*\*5\*\* \| \*\*74%\*\* \| \*\*75%\*\* \|/); }
});

test('loops: the engine proposes links for the weak points, the page adds them as planned connectors, and nothing is called committed', async () => {
  const engine = await import(path.join(siteRoot, 'src', 'vendor', 'dfm-engine.js'));
  const O = await import(path.join(siteRoot, 'src', 'js', 'own-engine.js'));
  const {EXAMPLES} = await import(path.join(siteRoot, 'src', 'vendor', 'dfm-examples.js'));
  const read = O.readPackage(JSON.stringify(EXAMPLES.find(e => e.id === 'watershed-lines').package), engine);
  assert.equal(read.status, 'ok');
  const first = O.runOwn(O.applyPlan(read.input, {}), engine, {draft: true});
  const loops = O.runLoops(first.input, engine);
  assert.equal(loops.status, 'ok');
  assert.ok(loops.proposals.length >= 1 && loops.proposals.length <= 4);
  assert.ok(loops.after.robustPairs > loops.before.robustPairs);
  assert.ok(loops.after.singlePointsOfFailure < loops.before.singlePointsOfFailure);
  for (const p of loops.proposals) { assert.match(p.id, /^loop-\d+$/); assert.equal(p.line.length, 2); assert.deepEqual(p.needsConsent, p.crosses.filter(c => c.consent !== 'covered').map(c => c.parcel)); }
  // Added to the plan: planned connectors marked proposed, and the next run agrees with what was promised.
  const plan = {loops: loops.proposals.map(p => ({id: p.id, line: p.line}))};
  const applied = O.applyPlan(read.input, plan);
  const added = applied.connectors.filter(f => f.properties.proposed);
  assert.equal(added.length, loops.proposals.length);
  assert.ok(added.every(f => f.properties.kind === 'planned' && Object.keys(f.properties).sort().join() === 'dfm_id,kind,proposed'));
  const second = O.runOwn(applied, engine, {draft: true});
  const net = engine.spineNetwork({...second.input, treatments: []});
  assert.equal(net.summary.robustPairs, loops.after.robustPairs);
  assert.equal(net.singlePointsOfFailure.length, loops.after.singlePointsOfFailure);
  // The plan takes only well-formed links, and no more than the limit.
  assert.equal(O.loopFeature({id: 'loop-1', line: [[0, 0]]}), null);
  assert.equal(O.loopFeature({id: 'main', line: [[0, 0], [0.01, 0]]}), null);
  assert.equal(O.loopFeature({id: 'loop-1', line: [[0, 0], [200, 0]]}), null);
  assert.equal(O.loopFeature({id: 'loop-1', line: [[0, 0], ['1', 0]]}), null);
  const many = O.applyPlan(read.input, {loops: Array.from({length: 20}, (_, i) => ({id: `loop-${i + 1}`, line: [[0.01, 0.01 + i * 1e-4], [0.012, 0.01 + i * 1e-4]]}))});
  assert.equal(many.connectors.filter(f => f.properties.proposed).length, O.MAX_LOOPS);
  assert.equal(O.applyPlan(read.input, {loops: [{id: 'loop-1', line: plan.loops[0].line}, {id: 'loop-1', line: plan.loops[0].line}]}).connectors.filter(f => f.properties.proposed).length, 1);
  // Where the file's habitat is already mapped (no draft), an added link still gets its corridor.
  const mapped = O.runOwn({...applied, retained: first.input.retained}, engine, {draft: false});
  assert.ok(mapped.input.retained.some(f => f.properties.source_id === plan.loops[0].id));
  const page = html['studio/open/index.html'];
  assert.match(page, /Propose loops/);
  assert.doesNotMatch(JSON.stringify(loops), /committed|guarantee/i);
  assert.match(loops.limitations.join(' '), /straight line/);
});

test('a first-time visitor is told the idea in plain words before any term is used', () => {
  const h = html['index.html'];
  const hero = h.slice(h.indexOf('id="top"'), h.indexOf('id="new-here"'));
  // The first paragraph names the problem and explains the project's own name.
  assert.match(hero, /what is left stands in scattered patches/);
  assert.match(hero, /branching the way a river does \(that is what "dendritic" means\)/);
  assert.match(hero, /href="#new-here">New here\?/);
  const primer = h.slice(h.indexOf('id="new-here"'), h.indexOf('id="scales"'));
  assert.ok(h.indexOf('id="new-here"') < h.indexOf('id="scales"'), 'the primer comes before anything else');
  for (const step of ['The problem', 'The idea', 'The deal for the owner', 'What the software does']) assert.match(primer, new RegExp(`<h3>${step}</h3>`));
  // Every term the site leans on is defined once, in the same place.
  for (const term of ['Old growth', 'Core area', 'Corridor', 'Spine', 'Link', 'Weak point', 'Loop', 'Consent']) assert.match(primer, new RegExp(`<dt>${term}</dt><dd>[^<]{20,}</dd>`));
  // A next step for each kind of visitor, and the owner's leads to VergeCommon's no-account try.
  for (const href of ['/system/', '/studio/', 'https://vergecommon.com/try', '/method/#use', '/why/']) assert.ok(primer.includes(`href="${href}"`), href);
  // Settled and open are told apart here too.
  assert.match(primer, /has not been tested in the field/);
  assert.doesNotMatch(primer, /guarantee|proven|certif/i);
});

test('the design pages hand a finished design to VergeCommon as a file the owner carries', () => {
  for (const page of ['studio/index.html', 'studio/open/index.html']) {
    const h = html[page];
    const box = h.slice(h.indexOf('class="handoff"'), h.indexOf('</aside>', h.indexOf('class="handoff"')));
    assert.ok(box.length > 200, page);
    assert.match(box, /It stays on your device; this page sends nothing/);
    assert.match(box, /Draw corridor layers/);
    assert.match(box, /Links the engine proposed arrive still marked proposed/);
    assert.match(box, /woodlots and consent, which each owner records there for their own land/);
    assert.ok(box.includes('href="https://vergecommon.com/woodland/"') && box.includes('href="https://vergecommon.com/try"'), page);
    // S7: the handoff is a download, never a link that carries the design.
    assert.doesNotMatch(box, /vergecommon\.com\/[^"]*[?#]/);
    assert.doesNotMatch(box, /committed|guarantee|certif/i);
  }
});

test('the design pages say in plain words what is on the screen before any control is used', () => {
  const studio = html['studio/index.html'], open = html['studio/open/index.html'];
  for (const h of [studio, open]) {
    const box = h.slice(h.indexOf('class="plain-words"'), h.indexOf('</details>', h.indexOf('class="plain-words"')));
    assert.ok(h.indexOf('class="plain-words"') > 0 && h.indexOf('class="plain-words"') < h.indexOf('<section id='), 'in the page head, before the tool');
    assert.ok(box.includes('href="/#new-here"'));
    assert.doesNotMatch(box, /guarantee|proven|certif/i);
  }
  assert.match(studio, /if this harvest goes ahead, are the old-forest patches still joined\?/);
  for (const term of ['core areas', 'corridors', 'spine']) assert.match(studio, new RegExp(`<strong>${term}</strong>`));
  assert.match(open, /<strong>No such file\?<\/strong> Most people do not have one\./);
  assert.ok(open.includes('href="https://vergecommon.com/try"'));
});

test('LP1 to LP4: the landscape page prints what the engine returns on its fictional watershed', async () => {
  const engine = await import(path.join(siteRoot, 'src', 'vendor', 'dfm-engine.js'));
  const {landscapeDemo, landscapeFigures, PATCH} = await import(path.join(siteRoot, 'src', 'js', 'landscape-engine.js'));
  const demo = landscapeDemo(engine);
  for (const r of [demo.plan, demo.loops, demo.tie]) assert.equal(r.status, 'ok', r.reasons?.join(' '));
  // LP1: the fixture's twelve stream lines and nine woodlots, no ridge links
  assert.equal(demo.plan.summary.branches, 12);
  assert.equal(demo.plan.parcels.length, 9);
  // LP2: second ways stop inside the band and leave fewer single ways out
  const n = landscapeFigures(demo);
  assert.ok(n.planPct < 20 && n.pctAfter >= 20 && n.pctAfter <= 30, `${n.planPct} -> ${n.pctAfter}`);
  assert.equal(n.singleBefore, 12);
  assert.ok(n.singleAfter < n.singleBefore && n.exposureAfter < n.exposureBefore);
  assert.equal(demo.loops.links.length, n.links);
  // LP3: one 300 m square (60 fixture units of 5 m), off the plan, tied in with a second way out
  assert.equal(PATCH.side, 60);
  assert.equal(n.patchHa, 9);
  assert.equal(n.patchState, 'tied');
  assert.ok(n.tieM > 0 && n.secondM > n.tieM);
  assert.deepEqual(demo.tie.links.map(f => f.properties.purpose).sort(), ['second way', 'tie'].sort());
  // LP4: the page holds no typed-in figure for these, and says what the drawing is not
  const h = html['landscape/index.html'];
  for (const id of ['l-map', 'l-plan', 'l-weak', 'l-loops', 'l-tie', 'l-status', 'l-facts', 'l-show-loops', 'l-show-tie', 'l-show-woodlots']) assert.match(h, new RegExp(`\\sid="${id}"`), id);
  assert.match(h, /<dd id="l-plan"><\/dd>/);
  assert.match(h, /A fictional watershed, not a real place\. The corridor widths are test values/);
  assert.match(h, /not evidence that any species moves along it/);
  assert.match(html['system/index.html'], /href="\/landscape\/"/);
});

test('the mapping service page: prices, a request by email, a real draft shown for what it is, and how the three places fit', async () => {
  const h = html['mapping/index.html'];
  // prices once each, a free fit check, and no way to pay here
  assert.equal(h.split('$1,200 or $1,500').length, 2); assert.equal(h.split('From $4,000').length, 2);
  assert.match(h, /Nothing is sold or paid for on this page: you write to us, and we reply with a quote\./);
  assert.equal(h.match(/href="mailto:justin@viridisconservation\.com\?subject=Corridor%20map%3A%20free%20fit%20check"/g).length, 2);
  assert.doesNotMatch(h, /<form|stripe|payment link/i);
  // the example is real ground, public layers only, and is called a draft
  assert.match(h, /This example has been reviewed and signed by Viridis\. Its corridor widths are our standard starting widths for temperate forest \(<a href="https:\/\/github\.com\/jdhart81\/hdfm-framework\/blob\/main\/docs\/CORRIDOR_WIDTHS\.md">version 1<\/a>\), a floor not tuned to this landscape, and nothing on it has been walked\./);
  assert.match(h, /carries no parcel lines: it asks nothing of any landowner/);
  assert.match(h, /not evidence that any species moves along these lines/);
  // Owner decision, 24 December 2026: Viridis is the reviewer; a client may commission a cross-check.
  assert.match(h, /Viridis reviews every design: we set the corridor widths with their sources, check the priority places and sign it\. You are free to have your own forester or ecologist cross-check it/);
  assert.doesNotMatch(h, /scheduling the first reviews|named reviewer/);
  // the model: a flat map first, a canvas that says what it shows, controls that are buttons
  assert.match(h, /<img id="valley-flat" src="\/img\/mad-river-plan\.jpg" width="1024" height="1592" alt="[^"]{120,}"/);
  assert.match(h, /<canvas id="valley-3d" hidden tabindex="0" role="img" aria-label="[^"]{160,}"><\/canvas>/);
  for (const id of ['valley-plan', 'valley-left', 'valley-right', 'valley-in', 'valley-out', 'valley-status', 'valley-controls']) assert.match(h, new RegExp(`\\sid="${id}"`), id);
  // how it fits: learn here, map here, act in VergeCommon, the company behind
  const fit = h.slice(h.indexOf('<section id="together">'));
  for (const step of ['Learn', 'Map', 'Act', 'Behind it']) assert.ok(fit.includes(`<span class="flow-step">${step}</span>`), step);
  assert.ok(fit.includes('href="https://vergecommon.com/woodland/"') && fit.includes('href="https://viridisconservation.com"'));
  // the pictures are this site's own files, and the figures on the page are the run's
  const {stat} = await import('node:fs/promises');
  for (const [f, max] of [['mad-river-heights.png', 600_000], ['mad-river-plan.jpg', 600_000], ['mad-river-ground.jpg', 600_000]]) {
    const size = (await stat(path.join(dist, 'img', f))).size; assert.ok(size > 50_000 && size < max, `${f}: ${size}`);
  }
  for (const figure of ['24.4%', '75%', '306', '138', '37,205 hectares', '1,152 mapped stream lines']) assert.ok(h.includes(figure), figure);
  // every page's navigation offers it
  for (const [name, page] of Object.entries(html)) assert.match(page, /<a href="\/mapping\/"[^>]*>Mapping service<\/a>/, name);
});

test('T3-1: the terrain mesh places heights from an image in kilometres, by hand', async () => {
  const {meshOf, metresOf, HEIGHT_SCALE} = await import(path.join(siteRoot, 'src', 'js', 'terrain3d.js'));
  assert.equal(HEIGHT_SCALE, 50);
  assert.equal(metresOf(0, 50), 1); assert.equal(metresOf(1, 0), 5.12); assert.equal(metresOf(195, 80), 1000);
  // a 3 by 3 image on the equator, 0.02 degrees each way: flat at 100 m with a 1,000 m middle
  const px = m => { const v = m * 50; return [v >> 8, v & 255, 0, 255]; };
  const data = Uint8ClampedArray.from([100, 100, 100, 100, 1000, 100, 100, 100, 100].flatMap(px));
  const mesh = meshOf({data, width: 3, height: 3}, [0, -0.01, 0.02, 0.01], {step: 1, lift: 2});
  assert.equal(mesh.cols, 3); assert.equal(mesh.rows, 3); assert.equal(mesh.idx.length, 24);
  assert.ok(Math.abs(mesh.wKm - 0.02 * 111.32) < 1e-6 && Math.abs(mesh.hKm - 0.02 * 110.95) < 1e-9);
  assert.equal(mesh.lowM, 100); assert.equal(mesh.highM, 1000);
  const at = k => [...mesh.pos.slice(k * 3, k * 3 + 3)].map(v => Math.round(v * 1e4) / 1e4);
  assert.deepEqual(at(4), [0, 2, 0], 'the middle: at the centre, 1,000 m drawn twice as tall, in km');
  assert.deepEqual(at(0), [-1.1132, 0.2, -1.1095], 'the north-west corner: west is negative x, north is negative z');
  assert.deepEqual(at(8), [1.1132, 0.2, 1.1095]);
  assert.deepEqual([...mesh.uv.slice(0, 2)], [0, 0]); assert.deepEqual([...mesh.uv.slice(16, 18)], [1, 1]);
  assert.throws(() => meshOf({data: new Uint8ClampedArray(4 * 300 * 300), width: 300, height: 300}, [0, 0, 1, 1], {step: 1}), /too fine/);
  // T3-2, T3-3 in the source: the size follows the container and is capped; motion stops for the reader
  const src = await readFile(path.join(siteRoot, 'src', 'js', 'terrain3d.js'), 'utf8');
  assert.match(src, /Math\.min\(window\.devicePixelRatio \|\| 1, 2\)/); assert.match(src, /Math\.min\(1600,/);
  assert.match(src, /prefers-reduced-motion: reduce/); assert.doesNotMatch(src, /fetch\(|XMLHttpRequest|addEventListener\('wheel'/);
});

test('UX review, 24 December 2026: the home page shows the real valley early, and the header carries what a first visitor needs', () => {
  const h = html['index.html'];
  // the real valley comes straight after the one-minute idea, before the scales and the case
  assert.ok(h.indexOf('id="new-here"') < h.indexOf('id="valley"') && h.indexOf('id="valley"') < h.indexOf('id="scales"'));
  const valley = h.slice(h.indexOf('<section id="valley"'), h.indexOf('<section id="scales">'));
  assert.match(valley, /The whole Mad River watershed in Vermont, planned from public maps/);
  assert.ok(valley.includes('href="/mapping/#model"') && valley.includes('href="/landscape/"'));
  assert.match(valley, /Reviewed and signed by Viridis, on our standard corridor widths, built from public layers with no parcel lines\. Nothing on it has been walked\./);
  assert.match(valley, /<img src="\/img\/mad-river-plan\.jpg" width="1024" height="1592" loading="lazy" alt="[^"]{80,}"/);
  // the hero says what is being built in under 90 words, and keeps the field-study caveat
  const lede = h.match(/<p class="lede">(Most old forest is gone[^<]+)<\/p>/)[1];
  assert.ok(lede.split(/\s+/).length < 90, `${lede.split(/\s+/).length} words`);
  assert.match(lede, /We plan that network for whole landscapes, in any biome and on any ground\./);
  assert.match(h, /Whether genes then flow along the spine is a question for field study/);
  // header: six links, the studio last; reference pages are in the footer of every page
  for (const [name, page] of Object.entries(html)) {
    const nav = page.slice(page.indexOf('<nav aria-label="Site">'), page.indexOf('</nav>', page.indexOf('<nav aria-label="Site">')));
    assert.deepEqual([...nav.matchAll(/href="([^"]+)"/g)].map(m => m[1]), ['/system/', '/why/', '/landscape/', '/mapping/', '/unbroken/', '/studio/'], name);
    const foot = page.slice(page.indexOf('<footer class="site-foot">'));
    assert.ok(foot.includes('href="/method/"') && foot.includes('href="/data-format/"'), `${name}: the method and the data format are in the footer`);
  }
  assert.match(html['landscape/index.html'], /<a href="\/landscape\/" aria-current="page">Landscape plan<\/a>/);
  assert.ok(html['landscape/index.html'].includes('href="/mapping/">See a real landscape mapped</a>'));
});

test('the home page is about the mission: whole landscapes first, nine sections, the harvest check as how a plan is kept', () => {
  const h = html['index.html'];
  // Owner decision, 24 December 2026: be clear about the mission. The home page tells one story.
  assert.match(h, /<p class="eyebrow mission">Our mission: reconnect the world's old growth, in every biome, one landscape at a time<\/p>\n<h1>Keep the woods working\./);
  const main = h.slice(h.indexOf('<main'), h.indexOf('</main>'));
  const ids = [...main.matchAll(/<section[^>]*?(?:id="([\w-]+)"|aria-label="([^"]+)")[^>]*>/g)].map(m => m[1] ?? m[2]);
  assert.deepEqual(ids, ['top', 'new-here', 'valley', 'offer', 'scales', 'case', 'The method in three numbers', 'ecosystem', 'limits', 'start']);
  for (const gone of ['studio-teaser', 'spine', 'check', 'use', 'who', 'research', 'everywhere']) assert.ok(!main.includes(`<section id="${gone}"`), gone);
  // what moved is still on the site, where a reader looking for detail goes
  for (const id of ['check', 'use', 'research']) assert.match(html['method/index.html'], new RegExp(`<section id="${id}">`), id);
  assert.match(html['system/index.html'], /<section id="spine">/);
  assert.match(html['why/index.html'], /<section id="who">/);
  // the three places to take part, then the check as the way a plan is kept
  const part = h.slice(h.indexOf('<section id="ecosystem">'), h.indexOf('</section>', h.indexOf('<section id="ecosystem">')));
  assert.deepEqual([...part.matchAll(/<span class="flow-step">([^<]+)<\/span>/g)].map(m => m[1]), ['Learn', 'Map', 'Act', 'Keep it']);
  for (const href of ['/system/', '/landscape/', '/studio/', '/mapping/', 'https://vergecommon.com/woodland/', '/method/#check', '/method/#how', '/data-format/']) assert.ok(part.includes(`href="${href}"`), href);
  // shorter than it was: under 1,900 words of text (it was about 2,600)
  const words = main.replace(/<svg[\s\S]*?<\/svg>/g, ' ').replace(/<[^>]+>/g, ' ').split(/\s+/).filter(Boolean).length;
  assert.ok(words < 1900, `${words} words`);
  assert.match(h, /the check measures structure, not movement/);
});

test('landscape agnostic: the mapping service is for any biome and any ground, and says what has and has not been mapped', () => {
  // Owner decision, 24 December 2026: the mapping business is landscape agnostic.
  const m = html['mapping/index.html'], h = html['index.html'];
  assert.match(m, /<h1>A corridor map for your landscape<\/h1>/);
  assert.match(m, /<title>Corridor mapping for any landscape, in any biome/);
  const any = m.slice(m.indexOf('<section id="anywhere">'), m.indexOf('</section>', m.indexOf('<section id="anywhere">')));
  assert.deepEqual([...any.matchAll(/<h3>([^<]+)<\/h3>/g)].map(x => x[1]), ['Mountains and valleys', 'Prairie, savanna and flat country', 'Coasts, deltas and lake country', 'Dry country with no streams']);
  assert.match(any, /nothing in the method needs a river, or a forest/);
  assert.match(any, /So far we have mapped two real landscapes: the forested mountain watershed above and a <a href="\/designs\/flint-hills\/">tallgrass prairie unit in Kansas<\/a>, with the same engine and no rule changed for grass\. Coast, delta and dry country are still run on fictional examples in the engine's tests/);
  assert.match(any, /a plantation is never counted, in any biome/);
  for (const href of ['/method/#terrain', '/method/#biomes', '/method/#native']) assert.ok(any.includes(`href="${href}"`), href);
  assert.ok(m.indexOf('id="model"') < m.indexOf('id="anywhere"') && m.indexOf('id="anywhere"') < m.indexOf('id="get"'));
  // no page offers the service for a valley, a watershed or a town alone
  for (const [name, page] of Object.entries(html)) assert.doesNotMatch(page, /for your valley|your real valley|whole watershed or town|one valley at a time|Start with one valley/, name);
  assert.match(h, /This one is a forested mountain watershed\. The same method runs on <a href="\/mapping\/#anywhere">prairie, savanna, coast and dry country<\/a>/);
  assert.match(h, /along the streams, ridges or whatever lines the land has/);
});

test('RT1 to RT4: a woodlot worked on rotation around a spine, and the shelter it casts, by hand', async () => {
  const R = await import(path.join(siteRoot, 'src', 'js', 'rotation.js'));
  // RT1, RT2: 100 ha, a quarter kept, 60 years, 6 m3 per ha a year
  const y = R.rotationYear({areaHa: 100, retained: 0.25, rotationYears: 60, mai: 6});
  assert.deepEqual([y.spineHa, y.workingHa, y.cutHaPerYear, y.volumeAllWorked, y.volumeWithSpine, y.kept], [25, 75, 1.25, 600, 450, 0.75]);
  // growth on sheltered ground is the visitor's figure: +10% on three quarters of 75 ha
  const g = R.rotationYear({areaHa: 100, retained: 0.25, rotationYears: 60, mai: 6, sheltered: 0.75, growthChange: 0.1});
  assert.ok(Math.abs(g.volumeWithSpine - 450 * 1.075) < 1e-9);
  // and it can be negative
  assert.ok(R.rotationYear({areaHa: 100, retained: 0.25, rotationYears: 60, mai: 6, sheltered: 0.75, growthChange: -0.1}).volumeWithSpine < 450);
  // break-even: 100/75 - 1 = a third more, spread over three quarters of the ground = 44%
  assert.ok(Math.abs(g.breakEvenChange - (1 / 3) / 0.75) < 1e-9);
  assert.equal(R.rotationYear({areaHa: 100, retained: 0.25, rotationYears: 60, mai: 6}).breakEvenChange, Infinity);
  // RT1: twelve stands cut in turn, one every five years of a sixty-year rotation; none is ever older than the rotation
  assert.deepEqual(R.standAges(0, 60, 12), [0, 55, 50, 45, 40, 35, 30, 25, 20, 15, 10, 5]);
  assert.deepEqual(R.standAges(5, 60, 12).slice(0, 3), [5, 0, 55]);
  assert.deepEqual(R.standAges(60, 60, 12), R.standAges(0, 60, 12));
  for (let year = 0; year <= 60; year++) assert.equal(R.standAges(year, 60, 12).filter(a => a === 0).length, year % 5 === 0 ? 1 : 0);
  // RT3: distances are multiples of tree height, from source 11
  assert.deepEqual(R.SHELTER_H, {strong: 10, measurable: 30, upwind: [2, 5]});
  assert.deepEqual(R.shelterDistances(25), {strongM: 250, measurableM: 750, upwindM: [50, 125]});
  // RT4: the measured curve, read between its points and never beyond them
  assert.equal(R.reachShare(250), 0.75); assert.equal(R.reachShare(0), 0); assert.equal(R.reachShare(5000), 1);
  assert.ok(Math.abs(R.reachShare(175) - 0.585) < 1e-9);
  for (let i = 1; i < R.MAD_RIVER_REACH.length; i++) assert.ok(R.MAD_RIVER_REACH[i][1] >= R.MAD_RIVER_REACH[i - 1][1]);
  // the page: the figure for sheltered growth starts at zero, the unknown is said, and the sources are listed
  const h = html['why/index.html'];
  assert.match(h, /<input type="range" id="rot-growth" min="-10" max="20" step="1" value="0">/);
  assert.match(h, /It starts at zero because nobody has measured it for a spine\. It can be negative/);
  assert.match(h, /What has not been measured is the step between: how much a retained corridor changes the growth of the working stand beside it/);
  assert.match(h, /It is not a yield forecast and not financial advice/);
  for (const cite of ['Brandle, J. R., Hodges, L., &amp; Zhou, X. H. (2004)', 'Chen, J., Franklin, J. F., &amp; Spies, T. A. (1993)', 'Worrell, R., &amp; Malcolm, D. C. (1990)']) assert.ok(h.includes(cite), cite);
  assert.equal([...h.slice(h.indexOf('<section id="sources">')).matchAll(/<li>/g)].length, 13);
  assert.ok(h.indexOf('id="rotation"') < h.indexOf('id="explorer"'));
  assert.ok(html['index.html'].includes('href="/why/#rotation"'));
});

test('DS1 to DS4, DP1, T3-4: every design has a page built from its descriptor, says where it stands, and can be made into one private file', async () => {
  const {checkDesign, designPage, designFile, standing} = await import('../scripts/design-page.mjs');
  const {settingsOf} = await import('../src/js/design.js');
  const {meshOf} = await import('../src/js/terrain3d.js');
  const root = path.dirname(dist);
  const load = async slug => JSON.parse(await readFile(path.join(root, 'designs', `${slug}.json`), 'utf8'));
  const mad = await load('mad-river'), flint = await load('flint-hills');
  for (const d of [mad, flint]) {
    const h = html[`designs/${d.slug}/index.html`];
    // DP1: complete without script: flat map, four figures, limits, sources
    assert.match(h, new RegExp(`<img id="valley-flat" src="/img/${d.plan}" width="${d.planSize[0]}" height="${d.planSize[1]}" alt="[^"]{120,}"`));
    assert.equal((h.match(/<dt>/g) ?? []).length, 4);
    for (const [n] of d.facts) assert.ok(h.includes(`<dt>${n}</dt>`), n);
    // DS2: status and standing, and never a claim of review
    // Owner decision, 24 December 2026: standard widths version 1 adopted for temperate forest only
    // (docs/CORRIDOR_WIDTHS.md). The forest design uses them; the prairie design stays on test widths.
    assert.ok(h.includes(d.slug === 'mad-river' ? '<span class="chip">Reviewed on standard widths, version 1</span> Reviewed for Viridis Conservation by Justin Hart, 2026-12-26.' : '<span class="chip">Draft on test widths</span> Not yet reviewed or signed.'));
    // DS2: only a design whose descriptor carries a review says so (the Mad River design, signed 26 December 2026).
    if (d.slug !== 'mad-river') assert.doesNotMatch(h, /Reviewed for Viridis Conservation by/);
    assert.match(h, d.slug === 'mad-river' ? /The corridor widths are Viridis standard widths, version 1: a floor drawn from published guidance, adopted for this design as they stand and not tuned to this landscape\.<\/li>\n<li>At these widths a corridor is mostly edge\./ : /The corridor widths are test values, not yet set for this landscape\./);
    assert.match(h, /not evidence that any species moves along these lines/);
    // DS3: says whose design it is; no parcel or owner detail; no price and no form
    assert.ok(h.includes('A Viridis example, built only from public layers. No client and no landowner data.'));
    assert.doesNotMatch(h.replace(/<section class="land-income">[\s\S]*?<\/section>/, ''), /\$\d|<form|parcel/i);
    // the canvas carries what the viewer needs, and the settings read back
    const data = Object.fromEntries([...h.match(/<canvas id="valley-3d"[^>]+>/)[0].matchAll(/data-(\w+)="([^"]*)"/g)].map(m => [m[1], m[2]]));
    const set = settingsOf(data);
    assert.deepEqual(set.box, d.box); assert.equal(set.lift, d.lift); assert.equal(set.heights, `/img/${d.heights}`);
    for (const f of [d.heights, d.plan, d.ground, ...(d.forest ? [d.forest.image, d.forest.sectionImage, d.forest.rotationImage] : []), ...(d.income ? [d.income.image] : [])]) { const size = (await stat(path.join(dist, 'img', f))).size; assert.ok(size > 50_000 && size < 600_000, `${f}: ${size}`); }
  }
  // the prairie page states its own limits, by hand from the run: 364 road crossings, 48 blocks, 3 outlets
  const f = html['designs/flint-hills/index.html'];
  for (const text of ['21.3%', '48 of 48', '364', '387', 'three outlets instead of one', 'They are not a map of prairie that has never been plowed', 'prairie kept old still needs fire and grazing', 'drawn twelve times as tall']) assert.ok(f.includes(text), text);
  // the list: both designs, and the three sharing rules
  const list = html['designs/index.html'];
  assert.ok(list.indexOf('/designs/mad-river/') < list.indexOf('/designs/flint-hills/'));
  assert.deepEqual([...list.slice(list.indexOf('<section id="sharing">')).matchAll(/<h3>([^<]+)<\/h3>/g)].map(m => m[1]), ['Private by default', 'Public only by written agreement', 'Never on a public page']);
  assert.match(list, /No client commissioned them and no landowner was asked for anything\./);
  // the mapping page offers it, and every footer links the list
  assert.match(html['mapping/index.html'], /The design is private by default: we send it as one file that opens in any browser and loads nothing from the internet\. If you agree in writing, it also gets <a href="\/designs\/">a public page like these<\/a>, with no parcel lines and no owners' names\./);
  for (const [name, page] of Object.entries(html)) assert.ok(page.slice(page.indexOf('<footer class="site-foot">')).includes('<a href="/designs/">Designs</a>'), name);
  // DS1: a bad descriptor is refused, each for its own reason
  assert.throws(() => checkDesign({...mad, slug: 'Mad River'}), /slug/);
  assert.throws(() => checkDesign({...mad, box: [1, 2, 0, 3]}), /box/);
  assert.throws(() => checkDesign({...mad, facts: mad.facts.slice(0, 3)}), /four figures/);
  assert.throws(() => checkDesign({...mad, limits: []}), /limit/);
  assert.throws(() => checkDesign({...mad, review: {by: 'A Person'}}), /ISO date/);
  assert.throws(() => settingsOf({box: '1,2,3', lift: '2'}), /box/);
  assert.throws(() => settingsOf({box: '0,0,1,1', lift: '99'}), /lift/);
  // DS2: a review is stated only when the descriptor carries it (fictional reviewer)
  // Owner decision, 26 December 2026: Justin Hart reviewed and signed the Mad River design.
  assert.equal(standing(mad), 'Reviewed for Viridis Conservation by Justin Hart, 2026-12-26.');
  assert.equal(standing({...mad, review: undefined}), 'Not yet reviewed or signed.');
  assert.equal(standing({...mad, review: {by: 'Example Reviewer', date: '2027-01-15'}}), 'Reviewed for Viridis Conservation by Example Reviewer, 2027-01-15.');
  assert.ok(designPage(mad).meta.path === '/designs/mad-river/');
  // DS4: the single file holds its images and script, names no address, and refuses anything else
  const px = 'data:image/png;base64,AAAA', jp = 'data:image/jpeg;base64,AAAA';
  const images = {[mad.heights]: px, [mad.plan]: jp, [mad.ground]: jp, [mad.forest.image]: px, [mad.forest.sectionImage]: px, [mad.forest.rotationImage]: jp, [mad.income.image]: px};
  const file = designFile(mad, {images, script: 'console.log(1)', preparedFor: 'Example Land Trust (fictional)'});
  assert.match(file, /Prepared for Example Land Trust \(fictional\)\. A private copy\. This file holds the whole design and loads nothing from the internet/);
  assert.match(file, /<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">/);
  assert.match(file, /<meta name="robots" content="noindex">/);
  assert.doesNotMatch(file.replace('dendriticforest.com', ''), /https?:\/\/|src="\/|href="/);
  assert.throws(() => designFile(mad, {images: {...images, [mad.plan]: '/img/x.jpg'}, script: ''}), /data: address/);
  assert.throws(() => designFile(mad, {images, script: 'fetch("x")'}), /must not import, fetch/);
  // T3-4 by hand: a 2 by 2 grid of 100 m, 100 m, 100 m and 150 m. From the sea at lift 10 the low
  // corner stands 1 km up; from the lowest point it stands at 0 and the high corner at 0.5 km.
  const grid = {width: 2, height: 2, data: new Uint8ClampedArray([19, 136, 0, 255, 19, 136, 0, 255, 19, 136, 0, 255, 29, 76, 0, 255])};
  const sea = meshOf(grid, [0, 0, 1, 1], {step: 1, lift: 10}), low = meshOf(grid, [0, 0, 1, 1], {step: 1, lift: 10, datum: 'low'});
  assert.deepEqual([sea.pos[1], sea.pos[10]].map(v => +v.toFixed(6)), [1, 1.5]);
  assert.deepEqual([low.pos[1], low.pos[10]].map(v => +v.toFixed(6)), [0, 0.5]);
  assert.equal(low.lowM, 100); assert.equal(low.highM, 150);
});

test('DS5: a ground view of the forest grown old is shown only from research on the design\'s own bioregion', async () => {
  const {checkForest, checkDesign, forestSection} = await import('../scripts/design-page.mjs');
  const root = path.dirname(dist);
  const mad = JSON.parse(await readFile(path.join(root, 'designs', 'mad-river.json'), 'utf8')), f = mad.forest;
  const h = html['designs/mad-river/index.html'], k = html['designs/flint-hills/index.html'];
  // the researched design: bioregion, drawing, the three states, measured apart from scenario
  assert.ok(h.includes('<p class="small">Bioregion: Adirondack and New England mixed forest (Green Mountains).</p>'));
  assert.match(h, /<img src="\/img\/mad-river-forest\.png" width="1747" height="856" loading="lazy" alt="[^"]{150,}">/);
  assert.ok(h.includes('The first two are measured; the last is one scenario, not a forecast.'));
  // the cross-section comes first, says what its trees are drawn from, and claims no measurement
  assert.match(h, /<img src="\/img\/mad-river-section\.png" width="2628" height="513" loading="lazy" alt="[^"]{150,}">/);
  assert.ok(h.indexOf('mad-river-section.png') < h.indexOf('mad-river-forest.png'));
  assert.ok(h.includes("Working stands carry today's shares of trees; the corridor carries the scenario's. Stand ages and tree sizes are drawn by rule, not measured. The far ridges are this place's own: looking north up the valley"));
  assert.throws(() => checkForest({...f, sectionSize: undefined}), /cross-section needs its size/);
  // the rotation drawing: the woodlot keeps working. Figures by hand: 100 ha, a quarter kept, 60 years:
  // 75 ha worked, 75 / 60 = 1.25 ha a year, 75 x 6 = 450 m3 against 100 x 6 = 600. No yield gain is claimed.
  assert.match(h, new RegExp(`<img src="/img/mad-river-rotation\\.jpg" width="${f.rotationSize[0]}" height="${f.rotationSize[1]}" loading="lazy" alt="[^"]{200,}">`));
  for (const text of ['<h3>The working woodlot keeps working</h3>', '75 hectares stay in production and about 1.25 hectares are harvested each year', 'that is 450 cubic metres a year, against 600 if every hectare were worked', 'These are example figures; <a href="/why/#rotation">set your own</a>.', 'Each age is drawn by rule, not from growth measurements, and no shelter effect is drawn.', 'Whether a retained corridor changes the growth of the forest stands beside it has not been measured.']) assert.ok(h.includes(text), text);
  assert.throws(() => checkForest({...f, rotationAlt: ''}), /rotation drawing needs its size/);
  assert.doesNotMatch(k, /The working woodlot keeps working/);
  assert.deepEqual(f.states.map(s => s.basis), ['record', 'inventory', 'scenario']);
  // by hand from the source table (Thompson and others 2013, Table 3, Adirondack-New England Mixed Forest):
  // beech 30.3 then 9.9; maple 12.2 then 32.4; spruce 15.4 then 6.6. The table rounds to whole percent.
  assert.match(h, /<tr><th scope="row">Beech<\/th><td>30<\/td><td>10<\/td><td>14<\/td><\/tr>/);
  assert.match(h, /<tr><th scope="row">Maples<\/th><td>12<\/td><td>32<\/td><td>36<\/td><\/tr>/);
  assert.match(h, /<tr><th scope="row">Spruces<\/th><td>15<\/td><td>7<\/td><td>3<\/td><\/tr>/);
  assert.match(h, /<tr><th scope="row">White pine<\/th><td>\u2013<\/td><td>\u2013<\/td><td>5<\/td><\/tr>/);
  for (const s of f.states) assert.ok(Math.abs(Object.values(s.mix).reduce((a, b) => a + b, 0) - 100) <= 0.6, s.key);
  // what is not known is said: the scenario's shares are ours, beech is the unknown, sources read by abstract are marked
  for (const text of ['The third state is a scenario with shares we chose.', 'covers the southeast of the state, not this watershed, and gives directions, not these shares.', 'In Vermont\'s own 97 surveyed towns beech was 36%', 'Beech is the largest unknown', 'Tree sizes, dead trees and logs in the drawing are drawn by rule, not measured.']) assert.ok(h.includes(text), text);
  assert.equal((h.match(/\(not read in full\)/g) ?? []).length, f.sources.filter(s => s.read !== 'full').length);
  assert.equal(f.sources.filter(s => s.read !== 'full').length, 5);
  assert.doesNotMatch(h, /species (will|do) move|genes (will )?(move|flow) along/i);
  // the design without the research says so and shows no drawing
  assert.ok(k.includes('<h2>What grows old here</h2>\n<p>Not yet researched for this bioregion.'));
  assert.doesNotMatch(k, /forest-figure|forest-table/);
  // each fault is refused for its own reason
  const bad = change => () => checkForest({...f, ...change});
  assert.throws(bad({bioregion: ' '}), /bioregion/);
  assert.throws(bad({states: [f.states[1], f.states[0], f.states[2]]}), /recorded past/);
  assert.throws(bad({states: [f.states[0], f.states[1]]}), /recorded past/);
  assert.throws(bad({states: [f.states[0], f.states[1], {...f.states[2], note: 'forecast'}]}), /called a scenario/);
  assert.throws(bad({states: [{...f.states[0], mix: {...f.states[0].mix, beech: 50}}, f.states[1], f.states[2]]}), /sum to 100/);
  assert.throws(bad({states: [{...f.states[0], sources: ['nobody1900']}, f.states[1], f.states[2]]}), /sources that are listed/);
  assert.throws(bad({sources: [{...f.sources[0], read: 'skimmed'}]}), /how it was read/);
  assert.throws(bad({limits: []}), /limits/);
  assert.throws(() => checkDesign({...mad, forest: {...f, bioregion: ''}}), /Design mad-river: the forest research names no bioregion/);
  // the private file carries the research without any address
  assert.doesNotMatch(forestSection(mad, x => x, false), /https?:\/\/|href=/);
  // the method is written down and names the owner's three questions
  // (the site's container build has only apps/site, so the repository's docs are checked where they exist)
  const doc = await readFile(path.join(root, '..', '..', 'docs', 'FOREST_TRAJECTORY.md'), 'utf8').catch(() => null);
  if (doc !== null) for (const text of ['what the traditional old-growth', 'in light of climate change', 'second old growth', 'It is\n   always labelled a scenario']) assert.ok(doc.includes(text), text);
});


test('DS6, LI1 to LI5: an income comparison is the place\'s own, sourced, and says what it is not', async () => {
  const {checkIncome, incomeSection} = await import('../scripts/design-page.mjs');
  const d = JSON.parse(await readFile(path.join(dist, '..', 'designs', 'mad-river.json'), 'utf8'));
  const h = html['designs/mad-river/index.html'];
  const sec = h.match(/<section class="land-income">[\s\S]*?<\/section>/)?.[0];
  assert.ok(sec, 'the Mad River page carries the comparison');
  assert.match(sec, /not an offer, a valuation or a forecast of income/);
  assert.match(sec, /Per acre, in today's dollars, not discounted/);
  assert.match(sec, /our assumption/);
  assert.match(sec, /a forecast/);
  assert.doesNotMatch(sec, /guarantee|will earn|you will|per month|subscribe|buy now|checkout/i);
  const r = d.income.results.runningTotal['60'];
  assert.ok(sec.includes(`$${r.creditsToday}`) && sec.includes('$1,170'), 'the page prints the results of the tool');
  assert.ok(r.creditsToday < r.timberMid, 'the page does not hide that carbon earns less than timber at current prices');
  assert.ok(!html['designs/flint-hills/index.html'].includes('land-income'), 'a design with no income block shows none');
  assert.equal(incomeSection({}, x => x), '');
  // LI1: an input with no source, or no results, is refused.
  const bad = structuredClone(d.income); bad.inputs.creditPrice.sources = [];
  assert.throws(() => checkIncome(bad), /names no listed source/);
  const bare = structuredClone(d.income); delete bare.results;
  assert.throws(() => checkIncome(bare), /land_income/);
});


test('DS7: checks by other software carry their date, agree as closely as the page says, and say what was not checked', async () => {
  const {checkChecks, checksSection, checkDesign} = await import('../scripts/design-page.mjs');
  const d = JSON.parse(await readFile(path.join(dist, '..', 'designs', 'mad-river.json'), 'utf8'));
  const h = html['designs/mad-river/index.html'];
  const sec = h.match(/<section class="design-checks" id="checks">[\s\S]*?<\/section>/)?.[0];
  assert.ok(sec, 'the Mad River page carries its checks');
  assert.match(sec, /These checks were run on 26 December 2026/);
  assert.match(sec, /6,642 of 11,814 ha/);
  assert.match(sec, /6,593 to 6,630 of 11,813 ha/);
  assert.match(sec, /All 5 agree within 1%/);
  assert.match(sec, /What the checks do not settle/);
  assert.match(sec, /Not yet checked/);
  assert.match(sec, /94%/);
  assert.doesNotMatch(sec, /\$\d/);
  assert.ok(h.indexOf('id="checks"') < h.indexOf('What it does not show'), 'the checks come before the limits');
  assert.ok(!html['designs/flint-hills/index.html'].includes('design-checks'), 'a design with no checks shows none');
  assert.equal(checksSection({}), '');
  assert.match(html['index.html'], /href="\/designs\/mad-river\/#checks"/);
  const c = d.checks;
  assert.throws(() => checkChecks({...c, read: ''}), /date they were run/);
  assert.throws(() => checkChecks({...c, notDone: []}), /what was not checked/);
  assert.throws(() => checkChecks({...c, connected: {...c.connected, rows: c.connected.rows.slice(0, 1)}}), /at least one other method/);
  const far = structuredClone(c); far.connected.rows[2].todayHa = 7000;
  assert.throws(() => checkChecks(far), /cannot say they agree/);
  const big = structuredClone(c); big.connected.rows[1].todayHa = 12000; big.connected.rows[1].todayAreaHa = 11814;
  assert.throws(() => checkChecks(big), /no larger than the area/);
  assert.match(sec, /Whose land it is/);
  assert.match(sec, /U\.S\. Forest Service \(Green Mountain National Forest\)<\/th><td>5,637 ha<\/td><td>1,216 ha/);
  assert.match(sec, /11,852 of 37,297 ha/);
  const short = structuredClone(c); short.land.rows.pop();
  assert.throws(() => checkChecks(short), /add up to the listed total/);
  const over = structuredClone(c); over.land.rows[0].planHa = 9000;
  assert.throws(() => checkChecks(over), /no more plan than land/);
  const other = structuredClone(d); other.checks.connected.rows[0].todayHa = 6641;
  assert.throws(() => checkDesign(other), /must be the connected area the design states/);
});


test('GV5, DS5: a ground view is drawn against the place\'s own skyline, or not at all', async () => {
  const {checkForest} = await import('../scripts/design-page.mjs');
  const d = JSON.parse(await readFile(path.join(dist, '..', 'designs', 'mad-river.json'), 'utf8'));
  const sc = d.forest.scenery;
  assert.ok(sc.skyline.length >= 12 && sc.shoulder.length === sc.skyline.length && sc.high > sc.low);
  assert.match(sc.view, /elevation data/);
  assert.ok(html['designs/mad-river/index.html'].includes(sc.view.split(';')[0]), 'the page says where the view looks');
  const none = structuredClone(d.forest); delete none.scenery;
  assert.throws(() => checkForest(none), /scenery/);
  const tool = await readFile(path.join(dist, '..', 'tools', 'ground_view.py'), 'utf8');
  assert.match(tool, /GV5/);
});


test('LI6: ecological services are listed by whether anyone pays them, and nothing unpaid carries a rate', async () => {
  const {checkIncome} = await import('../scripts/design-page.mjs');
  const d = JSON.parse(await readFile(path.join(dist, '..', 'designs', 'mad-river.json'), 'utf8'));
  const sec = html['designs/mad-river/index.html'].match(/<section class="land-income">[\s\S]*?<\/section>/)[0];
  assert.match(sec, /<h3>Payments for ecological services<\/h3>/);
  assert.match(sec, /Nothing is paid today for these services on a forest corridor acre, so none is counted above\./);
  assert.match(sec, /the figure is the size of the gap, not a price anyone has offered/);
  const sv = d.income.results.services, r = d.income.results.runningTotal['60'];
  // Hand check: the gap is average timber less carbon credits at today's price, spread over the horizon.
  assert.equal(sv.gapOverHorizon, r.timberMid - r.creditsToday);
  assert.equal(sv.neededPerAcreYear, Math.round((r.timberMid - r.creditsToday) / 60 * 10) / 10);
  assert.ok(sec.includes(`about $${sv.neededPerAcreYear} an acre a year`));
  assert.equal(sv.paidTodayHigh, 0, 'a farmland payment is not counted on a forest acre');
  const made = structuredClone(d.income); made.services.find(v => v.status === 'not paid today').low = 10;
  assert.throws(() => checkIncome(made), /carries no rate/);
  const bare = structuredClone(d.income); bare.services[0].sources = [];
  assert.throws(() => checkIncome(bare), /names no listed source/);
});


test('LI7: the premium target follows from the place\'s own figures and a stated margin, and is called a goal', async () => {
  const {checkIncome} = await import('../scripts/design-page.mjs');
  const d = JSON.parse(await readFile(path.join(dist, '..', 'designs', 'mad-river.json'), 'utf8'));
  const sec = html['designs/mad-river/index.html'].match(/<section class="land-income">[\s\S]*?<\/section>/)[0];
  const p = d.income.results.premium, r = d.income.results.runningTotal['60'];
  // Hand check: target = average timber x (1 + margin) less carbon credits at today's price, over the horizon.
  // (within a dollar: the tool works from unrounded totals, the page prints rounded ones)
  assert.ok(Math.abs(p.targetOverHorizon - (r.timberMid * (1 + d.income.premiumMargin.value) - r.creditsToday)) <= 1);
  assert.equal(p.targetPerAcreYear, Math.round(p.targetOverHorizon / 60 * 10) / 10);
  assert.ok(Math.abs(p.reservedAcreTotal - (r.creditsToday + p.targetOverHorizon)) <= 1);
  assert.ok(p.reservedAcreTotal > p.workingAcreTotal, 'with the target met, the reserved acre out-earns the working acre');
  assert.ok(sec.includes(`$${p.targetPerAcreYear.toFixed(2)} an acre a year`));
  assert.match(sec, /It is not a price, a valuation of any land, or a payment anyone has agreed to make\./);
  assert.match(sec, /margin over timber is our assumption/);
  const bad = structuredClone(d.income); bad.premiumMargin.basis = 'measured';
  assert.throws(() => checkIncome(bad), /marked as an assumption/);
});

test('LI8: the page says what closes the gap, names the biodiversity score, and prices nothing', async () => {
  const {checkIncome} = await import('../scripts/design-page.mjs');
  const d = JSON.parse(await readFile(path.join(dist, '..', 'designs', 'mad-river.json'), 'utf8'));
  const sec = html['designs/mad-river/index.html'].match(/<section class="land-income">[\s\S]*?<\/section>/)[0];
  const b = d.income.bridge;
  assert.match(sec, /id="closing-the-gap"/);
  for (const word of ['Connected', 'Biodiversity score', 'Held']) assert.ok(sec.includes(`<th scope="row">${word}</th>`), word);
  assert.match(sec, /kinds of species recorded, plant growth, and the height of the canopy/);
  const {incomeSection} = await import('../scripts/design-page.mjs');
  // measured here: the number comes with its rule, its parts, reference places read the same way, and its limits
  assert.equal(b.score.status, 'measured');
  assert.ok(sec.includes(`<strong>${b.score.value} of 100</strong>`));
  for (const q of b.score.references) assert.ok(sec.includes(`${q.place} ${q.value}`), q.place);
  for (const q of b.score.parts) assert.ok(sec.includes(`${q.name.toLowerCase()} ${q.value.toFixed(2)}`), q.name);
  assert.ok(sec.includes(b.score.limits.replace(/'/g, '&#39;')) || sec.includes(b.score.limits), 'the limits are printed whole');
  assert.match(b.score.limits, /no one outside Viridis has reviewed it/);
  // hand check: the weights add up to 1 and the score is the weighted sum of the parts
  assert.ok(Math.abs(b.score.parts.reduce((t, q) => t + q.weight, 0) - 1) < 1e-9);
  assert.ok(Math.abs(100 * b.score.parts.reduce((t, q) => t + q.weight * q.value, 0) - b.score.value) <= 1, 'the parts add up to the score');
  const off = structuredClone(d.income); off.bridge.score.value = b.score.value + 5;
  assert.throws(() => checkIncome(off), /weighted sum of its parts/);
  const heavy = structuredClone(d.income); heavy.bridge.score.parts[0].weight += 0.1;
  assert.throws(() => checkIncome(heavy), /weights of the parts/);
  // not measured: no number is printed
  const un = structuredClone(d); Object.assign(un.income.bridge.score, {status: 'not yet measured'}); for (const k of ['value', 'read', 'rule', 'parts', 'references', 'limits']) delete un.income.bridge.score[k];
  assert.match(incomeSection(un, x => x), /Not yet measured here\./, 'a score that has not been measured is not given a number');
  const noLimits = structuredClone(d.income); delete noLimits.bridge.score.limits;
  assert.throws(() => checkIncome(noLimits), /needs its rule and its limits/);
  const noRef = structuredClone(d.income); noRef.bridge.score.references = [];
  assert.throws(() => checkIncome(noRef), /beside at least one reference place/);
  assert.match(sec, /We state what was measured; the funder decides what it pays\./);
  assert.match(sec, /nothing on this page is a price or an offer/);
  assert.match(sec, /does not establish that species move along a corridor, that reserved ground is old, or any carbon outcome/);
  assert.doesNotMatch(sec.replace(/<[^>]+>/g, ' '), /D-Score(?! biodiversity index)|complexity-ha/, 'the research name appears only in the source line');
  // connected area can never exceed the area it is measured on
  assert.ok(b.connected.todayHa <= b.connected.todayAreaHa && b.connected.withPlanHa <= b.connected.withPlanAreaHa && b.connected.withPlanHa > b.connected.todayHa);
  const over = structuredClone(d.income); over.bridge.connected.todayHa = over.bridge.connected.todayAreaHa + 1;
  assert.throws(() => checkIncome(over), /can never exceed the area/);
  const made = structuredClone(d.income); made.bridge.score.status = 'not yet measured';
  assert.throws(() => checkIncome(made), /not yet measured carries no value/);
  const noTarget = structuredClone(d.income); delete noTarget.results.premium;
  assert.throws(() => checkIncome(noTarget), /needs a premium target|prints the premium target/);
  // the prairie design has no bridge and is not given one
  assert.doesNotMatch(html['designs/flint-hills/index.html'], /closing-the-gap/);
});
