// Private share links: one deliverable, one recipient, one unlisted address on this site.
//   node scripts/share.mjs create <spec.json> --out DIR      make a share; prints its address
//   node scripts/share.mjs list --out DIR                    every share and who it is for
//   node scripts/share.mjs revoke <token> --out DIR          switch one off (its folder is removed)
// DIR holds s/<token>/ (what the web server shows, mounted read-only) and manifests/<token>.json (never served).
// Neither is in this repository or in the site's image: a share is made on, or copied to, the server.
//
// Invariants (test/share.test.mjs; the web server's half is in nginx.conf):
//  SH1 a token is 32 characters of a-z and 2-7 from the system's random source (160 bits). It is the only key.
//  SH2 one share is for one named recipient, so one link can be switched off without touching another.
//  SH3 the page runs no script and loads nothing from another host; it asks search engines not to index it and
//      sends no referrer, so the address is not passed on by following a link from it.
//  SH4 only the files the spec names are copied, under plain names, of the kinds listed in KINDS.
//  SH5 the manifest (recipient, date, each file's size and SHA-256) sits beside the served folder, never in it.
//  SH6 an unlisted link is for material built from public layers only. The spec must say `"publicLayersOnly": true`;
//      a design holding private parcel or landowner data is refused here and needs a signed-in share instead.
// An unlisted link is not a lock: anyone the address is passed to can open it. The page says so.
import {readFile, writeFile, mkdir, rm, copyFile, readdir, stat} from 'node:fs/promises';
import {randomBytes, createHash} from 'node:crypto';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

export const TOKEN = /^[a-z2-7]{32}$/;
export const KINDS = Object.freeze(['.pdf', '.zip', '.csv', '.png', '.jpg', '.geojson']);
const NAME = /^[A-Za-z0-9][A-Za-z0-9 ._-]{0,118}[A-Za-z0-9]$/;
const B32 = 'abcdefghijklmnopqrstuvwxyz234567';

/** SH1: 20 random bytes as 32 base-32 characters. */
export function newToken(bytes = randomBytes(20)) {
  if (bytes.length !== 20) throw new Error('A token is made from exactly 20 random bytes.');
  let bits = 0n;
  for (const b of bytes) bits = (bits << 8n) | BigInt(b);
  let out = '';
  for (let i = 0; i < 32; i++) out = B32[Number(bits & 31n)] + out, bits >>= 5n;
  return out;
}

const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const size = n => n >= 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1e3))} kB`;

/** Refuse a spec that breaks a rule; returns the spec's parts in the form the page uses. */
export function checkShare(spec) {
  const fail = m => { throw new Error(`share: ${m}`); };
  if (spec?.publicLayersOnly !== true) fail('"publicLayersOnly": true is required. An unlisted link is not for private parcel or landowner data (SH6).');
  for (const k of ['title', 'for', 'status', 'contact']) if (typeof spec[k] !== 'string' || !spec[k].trim()) fail(`"${k}" is required.`);
  if (!/^[^@\s]+@[^@\s]+\.[a-z]+$/.test(spec.contact)) fail('"contact" must be an email address.');
  if (!Array.isArray(spec.summary) || !spec.summary.length || spec.summary.some(p => typeof p !== 'string' || !p.trim())) fail('"summary" needs at least one paragraph.');
  if (!Array.isArray(spec.files) || !spec.files.length) fail('"files" needs at least one file.');
  const seen = new Set();
  const named = f => {
    const name = path.basename(f.file ?? '');
    if (!NAME.test(name) || !KINDS.includes(path.extname(name).toLowerCase())) fail(`"${name}" must be a plain file name ending in one of ${KINDS.join(' ')} (SH4).`);
    if (seen.has(name.toLowerCase())) fail(`"${name}" is named twice.`);
    seen.add(name.toLowerCase());
    return name;
  };
  const files = spec.files.map(f => { if (typeof f.label !== 'string' || !f.label.trim()) fail('every file needs a "label".'); return {...f, name: named(f)}; });
  let image = null;
  if (spec.image) {
    if (typeof spec.image.alt !== 'string' || !spec.image.alt.trim()) fail('the image needs "alt" text.');
    const name = named(spec.image);
    if (!['.png', '.jpg'].includes(path.extname(name).toLowerCase())) fail('the image must be a .png or .jpg.');
    image = {...spec.image, name};
  }
  for (const f of spec.facts ?? []) if (!f.value || !f.label) fail('every fact needs a "value" and a "label".');
  if (spec.publicPage !== undefined && !/^https:\/\/[a-z0-9.-]+\/[\w\-/]*$/.test(spec.publicPage)) fail('"publicPage" must be an https address with no query.');
  return {files, image};
}

/** SH3: the page. `sizes` maps a file name to its size in bytes. */
export function sharePage(spec, sizes = {}) {
  const {files, image} = checkShare(spec);
  const link = f => `<li><a href="${encodeURI(f.name)}" download>${esc(f.label)}</a>${sizes[f.name] ? ` <span class="small">${esc(path.extname(f.name).slice(1).toUpperCase())}, ${size(sizes[f.name])}</span>` : ''}${f.note ? `<br><span class="small">${esc(f.note)}</span>` : ''}</li>`;
  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex,nofollow,noarchive"><meta name="referrer" content="no-referrer">
<title>${esc(spec.title)}</title><link rel="stylesheet" href="share.css"></head>
<body><main>
<p class="eyebrow">${esc(spec.eyebrow ?? 'Dendritic Forest Management')}</p>
<h1>${esc(spec.title)}</h1>
<p class="chip">${esc(spec.status)}</p>
<p class="private small">Shared privately with ${esc(spec.for)} by Viridis Conservation. This address is not listed or linked anywhere, and search engines are asked not to index it. Anyone you pass it to can open it. Write to <a href="mailto:${esc(spec.contact)}">${esc(spec.contact)}</a> to have it switched off.</p>
${spec.summary.map(p => `<p>${esc(p)}</p>`).join('\n')}
${(spec.facts ?? []).length ? `<dl class="facts">${spec.facts.map(f => `<div><dt>${esc(f.value)}</dt><dd>${esc(f.label)}</dd></div>`).join('')}</dl>` : ''}
<h2>Files</h2>
<ul class="files">
${files.map(link).join('\n')}
</ul>
${image ? `<figure><img src="${encodeURI(image.name)}" alt="${esc(image.alt)}">${image.caption ? `<figcaption class="small">${esc(image.caption)}</figcaption>` : ''}</figure>` : ''}
${spec.publicPage ? `<p>The short public page for this design, with a 3D model: <a href="${esc(spec.publicPage)}" rel="noreferrer">${esc(spec.publicPage.replace(/^https:\/\//, ''))}</a></p>` : ''}
<p class="small">Viridis Conservation. Comments and corrections are welcome: <a href="mailto:${esc(spec.contact)}">${esc(spec.contact)}</a>.</p>
</main></body></html>
`;
}

export const CSS = `:root{--ink:#1b2b24;--moss:#2f6b3a;--rule:#d9d6c8;--paper:#fbfaf5}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:17px/1.55 Georgia,'Times New Roman',serif}main{max-width:46rem;margin:0 auto;padding:1.5rem 1.25rem 4rem}h1,h2,.chip,.eyebrow,dt,.files a{font-family:system-ui,-apple-system,'Segoe UI',sans-serif}h1{font-size:2rem;line-height:1.15;margin:.3rem 0 .6rem}h2{font-size:1.25rem;margin:2rem 0 .5rem}.eyebrow{font-weight:600;font-size:.8rem;letter-spacing:.08em;text-transform:uppercase;color:var(--moss);margin:0}.chip{display:inline-block;border:1px solid var(--moss);color:var(--moss);padding:.1rem .5rem;font-size:.8rem;font-weight:700;margin:0}.small{font-size:.9rem;color:#4b5a52}.private{border:1px solid var(--rule);padding:.6rem .8rem;background:#fff}a{color:var(--moss)}.facts{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1.25rem;margin:1.25rem 0}.facts dt{font-weight:800;font-size:1.6rem;color:var(--moss);line-height:1.1}.facts dd{margin:.25rem 0 0;font-size:.95rem}figure{margin:1.5rem 0}img{max-width:100%;height:auto;border:1px solid var(--rule);display:block}.files{list-style:none;padding:0}.files li{border-top:1px solid var(--rule);padding:.7rem 0}.files a{font-weight:700;font-size:1.05rem}@media (max-width:600px){.facts{grid-template-columns:repeat(2,minmax(0,1fr))}h1{font-size:1.6rem}}`;

/** Make one share under `out`; returns {token, address, manifest}. File paths in the spec are relative to `base`. */
export async function createShare(spec, {out, base = '.', origin = 'https://dendriticforest.com', today = new Date().toISOString().slice(0, 10), token = newToken()}) {
  const {files, image} = checkShare(spec);
  if (!TOKEN.test(token)) throw new Error('share: bad token.');
  const dir = path.join(out, 's', token);
  await mkdir(dir, {recursive: true, mode: 0o755});
  await mkdir(path.join(out, 'manifests'), {recursive: true, mode: 0o700});
  const sizes = {}, record = [];
  for (const f of [...files, ...(image ? [image] : [])]) {
    const from = path.resolve(base, f.file);
    const data = await readFile(from);
    await copyFile(from, path.join(dir, f.name));
    sizes[f.name] = data.length;
    record.push({name: f.name, bytes: data.length, sha256: createHash('sha256').update(data).digest('hex')});
  }
  await writeFile(path.join(dir, 'share.css'), CSS);
  await writeFile(path.join(dir, 'index.html'), sharePage(spec, sizes));
  const manifest = {token, for: spec.for, title: spec.title, created: today, files: record};
  await writeFile(path.join(out, 'manifests', `${token}.json`), JSON.stringify(manifest, null, 2) + '\n', {mode: 0o600});
  return {token, address: `${origin}/s/${token}/`, manifest};
}

export async function listShares(out) {
  const dir = path.join(out, 'manifests');
  const names = await readdir(dir).catch(() => []);
  const rows = [];
  for (const n of names.filter(n => n.endsWith('.json')).sort()) {
    const m = JSON.parse(await readFile(path.join(dir, n), 'utf8'));
    m.live = await stat(path.join(out, 's', m.token, 'index.html')).then(() => true, () => false);
    rows.push(m);
  }
  return rows;
}

/** Switch a share off: its served folder goes; the manifest stays, marked with the date. */
export async function revokeShare(token, {out, today = new Date().toISOString().slice(0, 10)}) {
  if (!TOKEN.test(token)) throw new Error('share: bad token.');
  const file = path.join(out, 'manifests', `${token}.json`);
  const m = JSON.parse(await readFile(file, 'utf8'));
  await rm(path.join(out, 's', token), {recursive: true, force: true});
  m.revoked = today;
  await writeFile(file, JSON.stringify(m, null, 2) + '\n', {mode: 0o600});
  return m;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [cmd, ...rest] = process.argv.slice(2);
  const flag = k => { const i = rest.indexOf(k); return i < 0 ? undefined : rest.splice(i, 2)[1]; };
  const out = flag('--out'), origin = flag('--origin');
  if (!out || !['create', 'list', 'revoke'].includes(cmd)) { console.error('usage: share.mjs create <spec.json> --out DIR | list --out DIR | revoke <token> --out DIR'); process.exit(2); }
  if (cmd === 'create') {
    const specFile = rest[0];
    const spec = JSON.parse(await readFile(specFile, 'utf8'));
    const r = await createShare(spec, {out, base: path.dirname(specFile), ...(origin ? {origin} : {})});
    console.log(`${r.address}\tfor ${spec.for}`);
  } else if (cmd === 'list') {
    for (const m of await listShares(out)) console.log(`${m.token}\t${m.live ? 'live' : m.revoked ? `revoked ${m.revoked}` : 'missing'}\t${m.created}\t${m.for}\t${m.title}`);
  } else {
    const m = await revokeShare(rest[0], {out});
    console.log(`revoked ${m.token} (for ${m.for})`);
  }
}
