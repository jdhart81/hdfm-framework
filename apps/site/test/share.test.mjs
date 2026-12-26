// Private share links: scripts/share.mjs (SH1 to SH6) and the web server's rules for /s/ in nginx.conf.
import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp, writeFile, readFile, readdir, stat} from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {TOKEN, newToken, checkShare, sharePage, createShare, listShares, revokeShare} from '../scripts/share.mjs';

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const spec = (over = {}) => ({title: 'Test valley corridor design', for: 'A. Reader <Example University>', status: 'Draft. Awaiting review.', contact: 'someone@example.org',
  publicLayersOnly: true, summary: ['One paragraph & a half.'], facts: [{value: '9,097 ha', label: 'corridor'}],
  files: [{file: 'design.pdf', label: 'The full design'}, {file: 'data pack.zip', label: 'Data pack', note: 'CSV and GeoJSON'}],
  image: {file: 'map.png', alt: 'A map'}, publicPage: 'https://dendriticforest.com/designs/mad-river/', ...over});
async function fixture() {
  const dir = await mkdtemp(path.join(os.tmpdir(), 'share-'));
  for (const f of ['design.pdf', 'data pack.zip', 'map.png', 'secret.txt']) await writeFile(path.join(dir, f), 'x'.repeat(f.length * 1000));
  return dir;
}

test('SH1: a token is 32 base-32 characters from 20 random bytes, and no two are alike', () => {
  const seen = new Set();
  for (let i = 0; i < 500; i++) { const t = newToken(); assert.match(t, TOKEN); seen.add(t); }
  assert.equal(seen.size, 500);
  assert.equal(newToken(Buffer.alloc(20, 0)), 'a'.repeat(32));
  assert.equal(newToken(Buffer.alloc(20, 255)), '7'.repeat(32));
  assert.throws(() => newToken(Buffer.alloc(8)), /20 random bytes/);
});

test('SH3: the page runs no script, loads nothing from another host, and asks not to be indexed or referred', () => {
  const html = sharePage(spec(), {'design.pdf': 7_133_066});
  assert.doesNotMatch(html, /<script|javascript:|\son\w+=|<iframe|<form|style=/i);
  assert.match(html, /<meta name="robots" content="noindex,nofollow,noarchive">/);
  assert.match(html, /<meta name="referrer" content="no-referrer">/);
  for (const [, , url] of html.matchAll(/\s(src|href)="([^"]+)"/g))
    assert.ok(!/^(https?:)?\/\//.test(url) || url === 'https://dendriticforest.com/designs/mad-river/', `loads or links ${url}`);
  assert.doesNotMatch(html, /\ssrc="(https?:)?\/\//, 'no image from another host');
  assert.match(html, /Shared privately with A\. Reader &lt;Example University&gt;/, 'the recipient is named and escaped');
  assert.match(html, /Anyone you pass it to can open it/, 'the page says what an unlisted link is');
  assert.match(html, /<a href="data%20pack\.zip" download>Data pack<\/a>/);
  assert.match(html, /PDF, 7\.1 MB/);
  assert.match(html, /One paragraph &amp; a half\./);
  assert.ok(html.indexOf('<h2>Files</h2>') < html.indexOf('<figure>'), 'the downloads come before the map, so a reader on a phone meets them first');
});

test('SH4 and SH6: a spec is refused for private data, a missing part, or a file that is not a plain name of a listed kind', () => {
  assert.throws(() => checkShare(spec({publicLayersOnly: undefined})), /SH6/);
  assert.throws(() => checkShare(spec({publicLayersOnly: 'yes'})), /SH6/);
  assert.throws(() => checkShare(spec({for: ' '})), /"for" is required/);
  assert.throws(() => checkShare(spec({contact: 'not an address'})), /email/);
  assert.throws(() => checkShare(spec({files: []})), /at least one file/);
  assert.throws(() => checkShare(spec({files: [{file: 'secret.txt', label: 'x'}]})), /SH4/);
  assert.throws(() => checkShare(spec({files: [{file: 'index.html', label: 'x'}]})), /SH4/);
  assert.throws(() => checkShare(spec({files: [{file: '.hidden.pdf', label: 'x'}]})), /SH4/);
  assert.throws(() => checkShare(spec({files: [{file: 'a.pdf', label: 'x'}, {file: 'dir/A.PDF', label: 'y'}]})), /named twice/);
  assert.throws(() => checkShare(spec({image: {file: 'map.png'}})), /alt/);
  assert.throws(() => checkShare(spec({publicPage: 'http://example.org/x?y=1'})), /publicPage/);
  // A path may lead anywhere on the maker's disk; only the file's own name reaches the share.
  assert.equal(checkShare(spec({files: [{file: '../../etc/design.pdf', label: 'x'}]})).files[0].name, 'design.pdf');
});

test('SH2, SH4, SH5: a share holds only the named files; its manifest is beside it, never in it; revoking removes it', async () => {
  const base = await fixture(), out = await mkdtemp(path.join(os.tmpdir(), 'shares-'));
  const a = await createShare(spec(), {out, base, today: '2026-12-26'});
  const b = await createShare(spec({for: 'Another Reader'}), {out, base, today: '2026-12-26'});
  assert.notEqual(a.token, b.token, 'one link per recipient');
  assert.equal(a.address, `https://dendriticforest.com/s/${a.token}/`);
  assert.deepEqual((await readdir(path.join(out, 's', a.token))).sort(), ['data pack.zip', 'design.pdf', 'index.html', 'map.png', 'share.css']);
  assert.deepEqual((await readdir(out)).sort(), ['manifests', 's']);
  assert.deepEqual((await readdir(path.join(out, 's'))).sort(), [a.token, b.token].sort(), 'nothing but token folders is served');
  const m = JSON.parse(await readFile(path.join(out, 'manifests', `${a.token}.json`), 'utf8'));
  assert.equal(m.for, 'A. Reader <Example University>');
  assert.equal(m.files.length, 3);
  assert.match(m.files[0].sha256, /^[0-9a-f]{64}$/);
  assert.equal((await stat(path.join(out, 'manifests', `${a.token}.json`))).mode & 0o077, 0, 'the manifest is the owner\'s alone');
  assert.equal((await listShares(out)).filter(x => x.live).length, 2);
  await revokeShare(a.token, {out, today: '2026-12-27'});
  const after = await listShares(out);
  assert.deepEqual(after.map(x => [x.for, x.live, x.revoked ?? null]).sort(), [['A. Reader <Example University>', false, '2026-12-27'], ['Another Reader', true, null]]);
  await assert.rejects(createShare(spec({files: [{file: 'missing.pdf', label: 'x'}]}), {out, base}), /ENOENT/);
});

test('the web server answers only /s/<token>/, lists nothing, and marks every share private', async () => {
  const conf = await readFile(path.join(root, 'nginx.conf'), 'utf8');
  const block = conf.match(/location ~ "\^\/s\/\[a-z2-7\]\{32\}\/" \{([\s\S]*?)\n    \}/)?.[1];
  assert.ok(block, 'the share location is keyed on the token pattern');
  assert.match(block, /root \/srv\/dfm;/);
  assert.match(block, /autoindex off;/);
  assert.match(block, /X-Robots-Tag "noindex, nofollow, noarchive" always/);
  assert.match(block, /Referrer-Policy no-referrer always/);
  assert.match(block, /Cache-Control "private, no-store" always/);
  assert.match(block, /Content-Security-Policy "default-src 'none'; img-src 'self'; style-src 'self';/);
  assert.match(block, /X-Content-Type-Options nosniff always/);
  assert.match(conf, /location \/s\/ \{ return 404; \}/, 'everything else under /s/ is the same 404');
  assert.doesNotMatch(conf, /autoindex on/);
  assert.equal(await stat(path.join(root, 'src', 's')).then(() => true, () => false), false, 'no share is ever part of the site source');
});
