# Releases

## Any topography

- New terrain tests (T1 to T6, `packages/dfm-core/test/terrains.test.mjs`): every engine function runs on five fictional landscapes besides the watershed and the prairie. A dry plateau with no stream at all, a mountain valley, a coast with a tidal inlet, a delta whose channels split and rejoin, and lake country with an island core. 6 new engine tests (177 in all).
- What they establish: links alone make a spine where no stream runs; a link's kind is a record and never changes a result; a loop is found wherever it is, including in the streams themselves; open water is never habitat and is crossed only within `params.gapCrossingM`; an island with no habitat to it is reported unlinked; climate routes run upslope where upslope is cooler.
- Five link kinds added for ground the list did not name: `slope` and `contour` (mountains), `terrace` (glaciated and river country), `levee` and `dune` (deltas and coasts). Additive: existing kinds and results are unchanged.
- Open your own landscape: a file with links and no streams now has its spine drafted (it was drafted only when streams were present); one fictional example for each of the five terrains; the invitation describes the land in the file's own terms.
- `/method/#terrain`: the five landscapes drawn from the examples, with what the engine finds on each, checked against the engine by the site tests.
- Not built: finding a landscape's streams and ridges from elevation. The lines are still supplied.
- 45 site tests (1 new).

## What the spine asks of each owner; a plan appendix and an invitation on paper

Engine (dfm-core, unreleased 0.4.0):

- `parcelShares(input)` (PS1 to PS4): each parcel's area, the kept ground and spine inside it, the working ground left and the share kept; with `params.retainedShareBand` each parcel and the total are placed below, within or above it. Additive. 4 new engine tests (171 in all).
- On the fictional watershed the landscape keeps 22 percent, inside a 20 to 30 percent band, while three central holdings keep 31 to 38 percent: a spine follows the streams and does not fall evenly on owners.

Open your own landscape:

- "What it asks of each owner": the engine's shares in a table, against the file's own band or the DFM design band (named as a design choice, not a tested threshold).
- "Print the plan appendix": the result, map, reasons, units, parameters with sources, receipt, limits and signature lines, for a forester to attach to a management plan.
- "Print an invitation for the next owner": a one-page plain-language ask for the holding the build-out order names next, with the map, what joining would complete, what it would ask of that owner, what nobody can promise, and questions worth asking.
- 44 site tests (1 new).

## Site: open your own landscape

- New page `/studio/open/`: choose or drop a DFM Landscape Package and the page draws it and runs the engine on it in the browser: the corridor check, a spine drafted from the file's stream and link lines, weak points, climate routes, the next holdings to invite and commitment terms. Treatment units can be taken in and out of the plan and each parcel's consent and commitment changed; the changed package, the check result and its receipt download from the page.
- The file is read by the page and never uploaded. The page makes no network request, uses no storage and puts nothing about the file in its address; a test holds its scripts to that, and the site's Content-Security-Policy (`connect-src 'none'`) refuses a request in any case.
- Three fictional example packages from the agent server are bundled (`npm run vendor:engine` writes `src/vendor/dfm-examples.js`).
- Sketch a harvest unit, a permitted light thinning or a patch of retained habitat onto the opened map, by mouse, touch or keyboard, and the check reruns with it. A sketch is validated (corners in order, no self-crossing, at least 100 m²), marked `sketched: true` in the package, and can be removed. A sketched light thinning carries a reason that says the real one must be recorded.
- Drawing a whole landscape on a blank map is not built, and the page shows no imagery; the page says so.
- A test now checks that the stylesheet's braces balance: a stray closing brace had silently dropped one rule.
- 43 site tests (3 new).

## Commitment records, and a studio that saves, shares and prints

Engine (dfm-core, unreleased 0.4.0):

- `commitmentTerms(input)` (CM1 to CM6): parcels with covering consent may record `consent_instrument`, `consent_ref` and `consent_term_years` or `consent_permanent`. The function reports which parcels are committed under a recorded instrument, what the spine and its links hold as each term ends, and how much committed spine reaches old-growth age before its term ends. Covering consent with nothing recorded is `consent-only` and is never called committed.
- Additive: no other function reads the new records, and every existing result is unchanged. The Landscape Package schema accepts the three new parcel properties; `spine-results` gains a `commitments` definition.
- 7 new engine tests (167 in all). Not yet exposed by the agent server, which runs the published 0.3.0.

Design Studio:

- Step 3 records what each joined woodlot has signed. The map and the results separate "joined, nothing signed" from "committed", show the year the first term ends and the links that go with it, and compare each term with the years the spine needs.
- Climate routes are drawn along the spine between the cores the engine chains, round a harvested stand where a loop allows it. The drawing is the studio's; the chain is the engine's.
- Copy a link that reopens a design (settings in the address fragment, validated on the way back in), print a plan with its receipt, and download the check result with its receipt: engine versions, input checksum, and every parameter with its source.
- 40 site tests (1 new, 1 rewritten).

## Site: release-versioned styles and scripts; the globe cannot size itself

- Fix: on a high-density screen, a browser that still held an older stylesheet drew the home page as a blank, enormously wide page. The globe canvas took its layout width from its own pixel size and doubled on every pass. Its size is now capped and held to its container.
- Every page now names the release on its stylesheet and script addresses (`?v=` plus a hash of all styles and scripts), so a page is only ever drawn with the files it was built with.

## Site: pages, styles and scripts revalidate on every visit

- Fix: a returning visitor could get a new page with the previous release's stylesheet or scripts for some minutes after a release, which drew the home page wrongly (the globe and its fallback map both showing, the tour not starting). The server now sends `Cache-Control: no-cache` for everything except fonts, so the browser checks each file before reuse. Unchanged files still come back as a short 304.

## Site: globe hero, the ladder of scales and a map-first studio (unreleased, not deployed)

- Home page hero is now a turning globe with a branching network growing in each of thirty forest regions, labelled as an illustration of the aim. Networks stay inside their own region and on land; the picture comes from a fixed seed and is tested. A new section walks the scales from one tree to the Earth and marks which the software reaches today.
- New `/method/` page takes the check's five steps, the biome rules and the native old-growth rules off the home page, which links to them. The header's "The check" link becomes "The method".
- Design Studio: the map now leads, with controls and results in a sidebar. A progress bar and a line saying what the engine is doing show during each run. A three-press guide (break the corridor, see what one loss does, fix the plan) greets new visitors.
- The ladder of scales is now a stepped zoom: tree, woodlot and watershed drawn from the fictional watershed, a sketched region, then the globe pulling back to the continent and the Earth. Each step marks where the step before sits.
- The six-step tour on `/system/` shows a one-line reading of the example at each step; every figure is tested against the fixture and the engine.
- A short offer near the top of the home page sends real-landscape work to Viridis. No price on this site.
- `npm run vendor:globe`; 37 site tests (3 new).

## Site: Design Studio and the case for a spine (unreleased, not deployed)

dendriticforest.com becomes a sales page and a design hub (`apps/site`).

- New `/studio/`, the Design Studio: corridor widths, ridge links, a road crossing and a nine-stand harvest plan on the fictional watershed, checked by the bundled dfm-core 0.4.0 engine in a Web Worker. Shows the share of land retained against the 20 to 30 percent band, the links held and lost, the lost corridor on the map, and downloads the design as a Landscape Package. Reach and interior measurements are studio geometry (`src/js/reach.js`), labelled as not part of the check.
- New `/why/`: the same area in three layouts (measured), each claim of the thesis with an evidence status and ten sources, where the 20 to 30 percent target comes from, and a break-even calculator on the visitor's own assumptions.
- Home page: new hero actions, three ledgers, audiences, the route from studio to workspace to VergeCommon to a Viridis review. Every sentence the existing tests pin is unchanged.
- **Policy change:** the site now serves first-party JavaScript. `nginx.conf` moves from `script-src 'none'` to `script-src 'self'; worker-src 'self'; connect-src 'none'`. Pages remain complete without scripts. The deployment runbook's header check must expect the new policy.
- **Content rule change:** the site now states a thesis about yield, carbon and biodiversity, each part graded and sourced, with costs listed. It still claims no outcome of DFM. See `apps/site/README.md`.
- New `/system/`: an animated six-step tour of the method as a system (today, atlas, design, commit, check, prove), each step labelled with whether it runs today, and a figure showing why the spine adds loops to a tree. Complete without scripts; motion is off for reduced-motion visitors.
- Studio system engine (`src/js/system-engine.js`): the studio now has four steps. Besides the harvest check it shows weak points and robust pairs (`spineNetwork`), climate routes for a chosen warming (`climateRoutes`), the committed share and the next neighbor to invite as woodlots join (`buildOutFrontier`), a check at four corridor widths, and commitment terms against the wait for old-growth age. All answers come from dfm-core.
- `npm run vendor:engine`, `npm run figure:layouts` and `npm run figure:system`; 34 site tests (12 new), including the studio presets and the system engine run through the bundled engine.

## dfm-core 0.4.0 — unreleased

Crown trees are never cut inside corridors and cores, as [docs/DFM_DEFINITION.md](docs/DFM_DEFINITION.md) defines.

- Breaking (CC1, CC2): `single-tree-selection` is no longer in `LIGHT_INTENSITIES`. A unit that records it with `corridor_permitted` and a `reason` passed as a warning in 0.3.0; it now removes habitat like any other harvest, and the check fails wherever it overlaps retained habitat or a core. The warning and the reason say why. New exports: `CROWN_CUT_INTENSITIES`, `CROWN_CUT_REASON`.
- Unchanged (CC3): every other treatment, and single-tree selection outside retained habitat. Compared with 0.3.0 on 31 fixture cases (woodlot, prairie, watershed check, spine, network, projection, climate routes and frontier): identical apart from the engine versions.
- Packages (CC4): the Landscape Package schema is unchanged at 0.3.0, so a package that records the old permission still validates and reads. Its `corridor_permitted` intensity list therefore still names `single-tree-selection`; the engine does not honor it.
- Versions (CC5): `dfm-connectivity-0.4.0`, `dfm-spine-0.4.0`, `dfm-outlook-0.4.0`.
- Fixtures: the woodlot's `thin-3` is now `light-thinning`; `select-3` is the same footprint as single-tree selection. The dfm-mcp thinning example is regenerated from it.
- Web workspace: vendors the 0.4.0 engine (`web/vendor`), as the release check requires. Its 33 tests pass unchanged.
- Not in this change: publishing 0.4.0 to npm, and VergeCommon's vendored copy. Until those follow, they behave as 0.3.0.
- Ground truth for a drafted spine (WG1-WG6, XR1-XR6), new in `src/ground.mjs`: `clipSpineToWooded` clips drafted sections to a wooded-ground layer, returns the unwooded parts as gaps that are never habitat, and reports the backbone's share of wooded ground against an optional target band. `crossingsFromInventory` places a crossing where each stream line crosses a road line and sets its passage from a bridge and culvert inventory: `verified` only for an assessed structure that passes, `none` where no structure is recorded. New exports: `clipSpineToWooded`, `crossingsFromInventory`, `GROUND_VERSION` (`dfm-ground-0.4.0`), `STRUCTURE_KINDS`, `PASSAGE_RATINGS`. Additive: the check, the spine and the outlook do not read the module, so their results are unchanged. The results schema in `packages/dfm-schema` does not cover the two new results yet.
- `crossingsFromInventory` matches a record that says something about passage (a bridge, or a culvert rated full, partial or none) before one that does not, so a nearer unrated drainage culvert never displaces a rated structure (XR3).
- 160 tests: 10 new in `test/crown.test.mjs`, 15 new in `test/ground.test.mjs`.
- New package `packages/dfm-data` (experimental, not published): loaders that turn public map services into the layers the engine reads. `dfm-fetch vermont --bbox ... --out DIR` writes streams, roads, structures from three state inventories merged into one record each, the crossings built from them, and a source record. The engine stays offline; evidence from the state's passage screen is never upgraded, and the transportation inventories count only as a recorded structure (DL1-DL4, VT1-VT8, LD1-LD3; 10 offline tests).

## npm release: dfm-core 0.3.0, dfm-mcp 0.1.0

- Published to npm under the `@viridisconservation` scope as `@viridisconservation/dfm-core` and `@viridisconservation/dfm-mcp` (`npx -y @viridisconservation/dfm-mcp`). The `@viridis` npm scope belongs to another account, so the earlier `@viridis/dfm-*` names in this file were never published. Imports change from `@viridis/dfm-core` to `@viridisconservation/dfm-core`; results are unchanged.
- dfm-mcp depends on the published `@viridisconservation/dfm-core` `^0.3.0` instead of `file:../dfm-core`.

## dfm-core 0.3.0 — published to npm (see the npm release above)

Native old growth, not plantations. The spine's aim is old growth of the place's own species, regrown along its rivers, valleys and ridges; this release records how habitat was established and what it is made of, and keeps plantations and introduced species out of the old-growth projection and out of corridor plantings. Whether a link holds today is unchanged.

- Stand origin (O1, O2): `stand_origin` (`natural`, `planted` or `plantation`, as defined in FAO's Global Forest Resources Assessment 2020) with `origin_source`, on retained habitat and cores. A plantation never reaches old-growth age in `projectSpine`, whatever its recorded age, and carves the old-age area where it overlaps other habitat. A remnant cannot also be a plantation.
- Native composition (O3): `native_share` (0 to 1, with `composition_source`). With `params.nativeShareMin` and `nativeShareSource`, habitat counts at old-growth age only where it records a share at or above the minimum; habitat without one never counts. A never-plowed remnant overrun by introduced grasses does not count either.
- Native planting (N1-N3): a corridor-permitted `restoration-planting` that lists `species: [{name, native}]` stays permitted only when every species is native and a native-status source is recorded (`native_status_source`, or `params.nativeStatusSource`). Otherwise it removes habitat like any other unit, and the check names it and says why. With `params.nativeStatusSource` every corridor planting must list its species.
- Structure is unchanged (O4): origin and composition are never read by the check, the network, climate routes or the frontier. Projections report `plantationM2` and `belowNativeShareM2` per milestone when these are recorded (O5).
- Additive (O6, N4): without the new records and parameters, every result is identical to 0.2.0 apart from the engine versions (`dfm-connectivity-0.3.0`, `dfm-spine-0.3.0`, `dfm-outlook-0.3.0`). Checked on every fixture against 0.2.0 before release, and the VergeCommon contract test still reproduces the stored check. `packages/dfm-schema` 0.3.0 adds the properties and parameters.
- 133 tests: 17 new in `test/origin.test.mjs`.

## dfm-core 0.2.0 — unreleased

Adds the old-growth spine to `packages/dfm-core`: the dendritic network of retained forest that follows a watershed's streams, valleys and ridges, mapped whole and built woodlot by woodlot.

- `deriveSpine`: drafts corridor polygons from stream lines (width by Strahler order, never narrower for a larger river, never below the minimum) and ridge, valley or saddle links, each with its width source.
- `spineNetwork`: tests the draft as a network under the connectivity check's own rules: core links, loops, road severing at each crossing place, and single points of failure. A pair reported robust cannot be separated by one disturbance of the stated width placed anywhere (a covering-grid search, checked against an independent exact test); each failure zone is re-tested at nominal width and marked verified or not. Reports rho2 (robust pairs over all pairs), pFail1 and exposed length. Robustness is `null`, never true, when the search is skipped or exceeds its cut budget.
- `projectSpine`: committed and old-growth-age links at milestone years from consent and planned join years and recorded stand ages. Nested (old-age ⊆ committed ⊆ after the plan) and never decreasing over time; the youngest recorded age applies where features overlap.
- `climateRoutes`: for each core, the coolest core it can reach through links that hold after the plan; flags cores with no route cool enough for a recorded warming target, or no temperature.
- `buildOutFrontier`: the woodlots whose land would extend the committed spine, with the links each would complete and its direction.
- Landscape Package: optional `streams`, `connectors` and `exits` layers and spine, age, remnant, consent-year and temperature properties and parameters. Packages without them, and their checksums, are unchanged. New `spine-results.schema.json` in `packages/dfm-schema` (0.2.0).
- The connectivity check's results are unchanged without stepping stones, apart from the engine version (`dfm-connectivity-0.2.0`); malformed layer types now return `incomplete` instead of throwing.

Any biome: the same rules run in forest, prairie, savanna, wetland and flat country. No rule reads a biome label; what differs is recorded data, each value with its source.

- Stepping stones: `params.gapCrossingM` (0 to 1,000 m, with `gapCrossingSource`) links pieces of habitat at least the minimum width across when the gap between them is at most that distance. A gap never crosses a road without a recorded crossing. Applies in the check, the network, projections, climate routes and the frontier. Unset or 0 gives exactly the results without it, and a longer distance never removes a link.
- Robustness with stepping stones stays sound: a pair reported robust cannot be separated by one disturbance under the stepping-stone rule, checked against the exact rule at sampled positions near and far from roads, at the equator and at 45° N. The default disturbance is wide enough to open a gap longer than the crossing distance.
- Flat-land links: connector kinds `swale`, `escarpment`, `moraine`, `shoreline`, `right-of-way`, `field-margin`, `hedgerow` and `planned`, besides ridge, valley and saddle. A link may record its own width, with a source.
- Remnants: `remnant: true` with `remnant_source` (never plowed or clear-cut, as recorded) counts at old-growth age in every projection year; restored habitat waits for its recorded age.
- Upkeep: `prescribed-burn`, `prescribed-grazing`, `late-season-mowing` and `brush-management` are permitted light treatments, on the same terms as forest ones.
- Exits: where the spine continues into the next landscape, with the temperature of the ground it leads to. In flat country cooler ground usually lies beyond the landscape, so climate routes can end at an exit; an exit that links no core warns.
- Spine network fixes from independent review: the disturbance raster no longer joins habitat across a pinch between raster rows (a rare case that could report a pair robust when it was not); distances are corrected for the map frame's distortion away from its center latitude; retained habitat already mapped (patches, remnants) counts in the network, and saved spine features are not counted twice. Spine and outlook engine versions are `dfm-spine-0.2.0` and `dfm-outlook-0.2.0`.
- 116 tests in all, on fictional fixtures: the woodlot, the watershed drawn on dendriticforest.com, a flat prairie with a creek, a railroad right-of-way, a moraine, wet-meadow stepping stones and an exit north, and a synthetic VergeCommon plan.
- Used by VergeCommon v0.10.0, which vendors a tarball byte-identical to `npm pack` of this package. A contract test (`test/vergecommon-contract.test.mjs`) reads the check package a steward downloads from a VergeCommon plan and must reproduce the result and input checksum VergeCommon stored, so a change here cannot silently break plans stored there.

## Site — unreleased

dendriticforest.com states the project's aim: keep the woods working, and reconnect old-growth genetics in a dendritic pattern. The hero says plainly that gene flow along the spine is a question for field study. A new section, "Old growth of the place's own species", covers plantations, native share and native planting as dfm-core 0.3.0 implements them, and the data format page documents the new properties and parameters (the schema test keeps it in step). The research section asks ecologists and geneticists to help with the field test in `docs/RESEARCH_STATUS.md`. CI's container smoke test looks for the new hero line.

dendriticforest.com: the home-page map shows the spine mapped along a watershed's rivers, built out woodlot by woodlot in four directions, aging toward old growth and keeping a route to cooler ground as climate lines move upslope. One orchestrated time-lapse that respects reduced motion, four static stages, and a section on the method. A section on prairie, savanna and flat country covers stepping stones, links on flat land, never-plowed ground, fire and grazing, and exits to the next landscape. The data format page documents the new layers, parameters, link kinds and treatments, and a test keeps it in step with the schema. The VergeCommon links go to its woodland page, which says whether woodland projects are open there, and the Unbroken Woods pilot offer goes to that page's first-woodlot contact.

## Web application 0.6.0 — unreleased

Corridor connectivity check in the workspace: core-area, road-crossing and treatment-unit layers; `POST /api/projects/:id/connectivity`; red lost-corridor overlay; DFM Landscape Package download for VergeCommon. Uses the vendored `@viridis/dfm-core`. Includes the phase 0 web hardening (#37).

## dfm-core 0.1.0 — unreleased

Adds `packages/dfm-core`, the shared analysis package for the DFM workspace and VergeCommon woodland projects, and `packages/dfm-schema`.

- Corridor connectivity check: compares the current state with proposed treatment units and fails when a link between core areas is lost or narrowed below the minimum width, naming the responsible units. Unpermitted treatment overlap with retained habitat also fails. Roads sever corridors except at recorded crossings. Reports pinch points, consent coverage (committed vs proposed habitat), engine version and input checksum.
- DFM Landscape Package v1 and connectivity-result JSON Schemas, with round-trip tests.
- 28 tests on fictional fixtures, each tied to a DFM Build Spec invariant or an independent-review finding.

Structural connectivity only; no claims about species movement, genetics or old-growth condition.

## Web application 0.3.0 — 2026-09-13

Adds the MIT-licensed planning workspace under `web/`: persistent owner-scoped projects, source records, GeoJSON import and drawing, reproducible geometric scenarios, map overlays, reports and self-hosting instructions.

Follow-up improvements group comparisons by saved input revision and calculation method, expose width assumptions, provide spreadsheet-safe CSV export, require forest data for new assessments, and add a bounded offline analysis command with a fictional fixture.

Public documentation now distinguishes software behavior, synthetic research, scientific validation and field outcomes. An unseeded test asserting composite-entropy optimality was replaced with a deterministic counterexample that verifies the narrower minimum-length guarantee. Experimental Python algorithms are not connected to the website's planning results; their unresolved defects are listed in `docs/RESEARCH_STATUS.md`.

A proposed landscape-assessment pilot is described without enabling billing, customer accounts, team access or public signup. The website's existing private audience is unchanged. PostgreSQL support is an optional storage adapter; no large-scale PostGIS processing is claimed.

Validation: application tests and offline fixture; Python implementation tests; Worker build. These checks do not establish ecological benefit. Docker and PostgreSQL integration still need runtime validation.
