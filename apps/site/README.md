# dendriticforest.com

Static site for Dendritic Forest Management and the **Unbroken Woods** campaign (`/unbroken/`). Every page is complete without JavaScript and makes no third-party requests; fonts (Archivo, Source Serif 4, SIL OFL) are self-hosted. Two pages add first-party modules:

- `/`, the home page: a turning globe (`src/js/globe.js`) with a small branching network growing in each forest region. It is an illustration of the aim, drawn from a fixed seed (`src/js/globe-net.js`); no line is a mapped route, and the page says so. Without the script the hero shows the watershed illustration.
- `/studio/`, the **Design Studio**, in four steps on the fictional watershed from `packages/dfm-core/fixtures/watershed.mjs`: design the spine, stress-test it (weak points, climate routes, a width test), sign up woodlots, and plan a harvest. `src/js/system-engine.js` builds the inputs and calls dfm-core for every answer; it runs in a Web Worker. Nothing leaves the browser.
- `/system/`, the animated tour: six steps on the same watershed and the tree-against-loop figure. It reads in full with no script, and moving parts are hidden for visitors who ask for reduced motion.
- `/why/`, the case for a spine: the layout comparison, each claim with its evidence status and sources, and a break-even calculator that does arithmetic on the visitor's own assumptions.

```sh
npm ci
npm test          # builds dist/ and checks links, metadata, privacy and claims
npm run serve     # preview dist/ at http://127.0.0.1:4300
```

`npm run vendor:globe` rebuilds `src/vendor/globe-kit.js` (d3-geo, topojson-client and the Natural Earth 1:110m land outline). `npm run vendor:engine` rebuilds `src/vendor/dfm-engine.js` from `packages/dfm-core` (run `npm ci` there first, from a full checkout). The bundle is committed because the container build copies `apps/site` alone; the tests fail when it is older than the package. `npm run figure:layouts` regenerates the layout figure on `/why/` from `src/js/reach.js`, and `npm run figure:system` the two figures on `/system/`.

Pages live in `src/` with a small front-matter block; a page names its modules in `scripts:` (first-party files under `/js/` only); `src/partials/` holds the shared header, footer and map illustration. `site.config.json` sets the canonical origin and VergeCommon's address. The site links to VergeCommon's woodland page (`/woodland/`), which says whether woodland projects are open and is the Unbroken Woods pilot contact (`/woodland/#first-woodlot`); it links back here.

## Hosting

Production runs on the VergeCommon server as an unprivileged nginx container (`Dockerfile`, port 8080) on the private `vergecommon` Docker network. VergeCommon's Caddy terminates TLS for dendriticforest.com and redirects www.dendriticforest.com to it. The address is set once, in `site.config.json`. The deployment runbook is in the VergeCommon repository: `docs/DFM_SITE.md`.

## Content rules

Say what the corridor check establishes and nothing more: corridors kept connected at the minimum width, old-growth *candidates*. Do not claim protected or verified old growth, carbon outcomes or species benefits as results of DFM.

The case for a spine (`/why/` and the ledgers on the home page) is a thesis, and the pages say so. Each claim there carries an evidence status (supported, mixed, a cost, depends, open) and, where it reports research, a numbered source. Costs and open questions are listed beside the gains. The 20 to 30 percent share is a design target, never an engine rule. The calculator predicts nothing. No price or purchase language appears on this site; paid work lives on viridisconservation.com. `test/site.test.mjs` fails on the most common overclaims and on a figure or worked example that no longer matches its arithmetic.

## Security policy

`nginx.conf` sends `script-src 'self'; worker-src 'self'; connect-src 'none'`: first-party modules only, no inline script, no `eval`, and no network requests from scripts. `npm run serve` sends the same policy.
