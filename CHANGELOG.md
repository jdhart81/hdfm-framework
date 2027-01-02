# Releases

## dfm-core 0.4.18: the farm tier

The third tier of the system design (hedgerows, field margins, alley crops, stepping stones) had no code: farmland between the corridors was blank on every map. `farmNetwork` plans hedges and reserved corners across it, on a grid of what the ground is today.

- Rules FM1 to FM9 in `src/farm.mjs`. The first is that a hedge is never corridor: the 20 to 30% share, the minimum width and every earlier function are unchanged.
- Eleven tests, most on grids small enough to check by hand. Reach is checked from the drawn lines by a second method.

## dfm-core 0.4.0 on npm; dfm-mcp 0.2.0

- `@viridisconservation/dfm-core` 0.4.0 was published to npm on 19 December 2026. The registry tarball has the SHA-256 both sites pin (`bbfda240...e226`).
- dfm-mcp 0.2.0 depends on it and adds four read-only tools: `propose_loops`, `owner_shares`, `commitment_terms` and `lines_from_elevation`. Each relays the engine's result unchanged (tests compare against a direct engine call). `propose_loops` says whether its weak-point test ran, and never reports "no single point of failure" when it did not. 26 tests. Not yet published to npm or the MCP registry.

## dfm-core 0.4.17: connected area

A reserve of 100 ha in one block and 100 ha in twenty scattered pieces are the same area and not the same thing. `connectedArea` gives the equivalent connected area: the size of one unbroken patch that would be as well joined as the patches given (Saura and Pascual-Hortal 2007; Saura and others 2011). `connectedAreaChange` gives the same measure before and after a change.

- A patch is an id and hectares, with an optional condition. A link is a corridor that passes the corridor check (`joined`), a stated probability, or a gap passed through a kernel that is echoed back. Two patches are as well joined as their best path. Rules CA1 to CA7 in `src/connected.mjs`.
- Ten tests on patches small enough to work by hand: 3 ha and 4 ha apart score 5, joined 7; twenty 5 ha pieces score 22.4 ha, and 110 ha once a 10 ha corridor joins them.
- It gives the same answer as `vef-method/0.1.0` in viridis-eco-funding on that package's woodland example (11.981 ha), and on the Mad River watershed's protected land (6,641.891 ha today in 83 units; 18,253.436 ha with the design's corridor reserved, a hypothetical).
- Structure only: it does not show that any plant or animal moves along a link. Nothing else in the engine changed.

## dfm-core 0.4.16: a whole watershed runs

Found on the first whole watershed run (the Mad River, Vermont: 372 km2, 1,152 stream lines). Two faults, neither a change to any rule or result on smaller ground.

- **The landscape plan failed** with "Unable to complete output ring": uniting 1,152 corridors in one pass hit a known weakness of polygon clipping where many rounded corridor ends meet. A union that fails in one pass is now made by halves (rule GU1 in `src/geo.mjs`), and each operation retries on a 1 cm grid after the 1 mm grid. The result covers the same ground; a pair that still fails still fails.
- **The loop design refused** with "Use at most 2000 features": it drafted every candidate link in one draft. Candidates are now drafted in batches of 1,500 (rule LD5b); a candidate's corridor depends on that candidate alone, and a test shows batches give the same design.

On that watershed (test widths, development machine): the plan is 9,081 of 37,205 ha, 24.4%, in 23 s; the loop design with 634 public road lines takes it to 25.0% with 138 links (35.4 km), none across a public road, in 26 s.

## dfm-core 0.4.15: a change that cuts nothing off no longer fails the landscape plan

- Fixed: `landscapePlan` with an owner's change failed with "Cannot read properties of null (reading 'bbox')" when the change cut nothing off upstream: a headwater branch switched off on a parcel, or any change with no branch hanging above it. The fault came in with 0.4.6, which worked out the cut-off ground locally and measured an empty shape. A change that does cut branches off was not affected, which is the only case the tests had.
- Hand-checked (`test/landscape.test.mjs`): the headwater V switched off on the one parcel it crosses removes 1.85 ha there (80 m by 200 m and a half-disc end), cuts off nothing, and joined = plan - removed.

## dfm-core 0.4.14: coreJoins carries the core account

- `coreJoins` returns `account`, the summary `coreAccount` gives for the same input (corridor inside and between cores, cores reached), so a caller that wants both runs the plan once. Nothing else changes.

## dfm-core 0.4.13: cores are read inside the landscape, and the Moretown figures corrected

- Changed: `coreJoins` and `crossingPlaces` read cores only inside `input.landscape` when one is given (rule CL1 in `src/cores.mjs`). Before, a core that ran past the area the roads and streams cover could give a gap or a place out there, reported as crossing no road only because no road was given there.
- Correction to the Moretown figures in the two entries below, which were measured without that rule. Inside the rectangle the roads cover: six links (0.6 km, gaps of 36 to 174 m) still make the 20 habitat blocks one group, and all six cross a road, one of them a state highway. 26 pairs of blocks come within 150 m of each other, with 71 places: 12 where a stream passes and 59 narrow gaps. 5 places cross no mapped road; 13 are on a state highway.

## dfm-core 0.4.12: crossing places, where along a shared boundary two cores could be joined

- New: `crossingPlaces(input, options)` (`dfm-crossing-places-0.1.0`; rules CP1 to CP4 in `src/cores.mjs`). For every two cores that come within `maxGapM` (default 150 m) of each other it lists the places a join could be made: stream places, where a mapped stream leaves one core and enters the other (the water already passes there), and gap places, where the outlines come close, narrowest first and at least `spacingM` apart. Each place carries a point, its length and the barriers on it; within a pair, fewest barriers first, then stream before gap, then narrowest.
- Hand-checked (`test/cores.test.mjs`): two cores across a 200 m gap with teeth at 60 m and 100 m and a stream between them give three places in the order stream, 60 m, 100 m when a road runs the whole gap, and the 100 m gap first when the road stops short of it.
- On the Mad River at Moretown (data not in this repository): 33 pairs of the State's habitat blocks come within 150 m of each other, with 101 places between them: 12 where a stream passes, 89 narrow gaps. 34 places cross no mapped road, and 12 of the 33 pairs have at least one such place. 15 places are on a state highway.

## dfm-core 0.4.11: joins between cores, the few short links that matter most

- New: `coreJoins(input, options)` (`dfm-core-joins-0.1.0`; rules CJ1 to CJ4 in `src/cores.mjs`). Cores start in the groups the backbone already joins. For every two cores within `maxLinkM` the narrowest gap between their outlines is listed with the barriers a link across it would cross. A link is proposed only where it joins two groups, fewest barriers crossed first, then narrowest. A barrier that blocks is never crossed.
- Hand-checked (`test/cores.test.mjs`): three cores 100 m and 200 m apart become one group with two links, the narrower first; with a core along the trunk the backbone already joins three of four, and one 100 m link joins the last.
- On the Mad River at Moretown (data not in this repository): the State's 20 habitat blocks are 7 groups by the stream backbone alone. Six links across gaps of 20 to 144 m, 0.4 km in all, make them one group; four of the six cross a road. The 37 gaps under 300 m between blocks are mostly 8 to 60 m wide: a road and its verges.
- Said in every result: only the narrowest place between two cores is tried, and the best crossing may be elsewhere along the same boundary.

## dfm-core 0.4.10: cores, what the corridors run through and what they join

- New: `coreAccount(input)` (`dfm-cores-0.1.0`; rules CR1 to CR6 in `src/cores.mjs`). `input.cores` are polygons of ground worth joining: forest blocks, protected land, old stands. The result says how much of the plan's corridor lies inside cores and how much lies in the open between them (the two add up to the plan), which cores each line reaches, which pairs of cores a line joins, how many groups of joined cores there are, and which cores nothing reaches. Proposed links passed as `connectors` are counted as part of the backbone.
- Hand-checked (`test/cores.test.mjs`): an 80 m corridor through 400 m of a core is 3.2 ha inside; a core along the trunk is joined to the cores on both tributaries by the two lines that enter it, making one group of three.
- On the Mad River at Moretown with Vermont's public layers (data not in this repository): the State's 20 habitat blocks there hold 61% of the stream backbone's corridor (1,342 of 2,199 ha), the backbone reaches 16 of them and joins 18 pairs, and 857 ha of corridor lies between blocks. 12% of the corridor (274 ha) is on protected land. Of the loop design's 184 links, 107 lie wholly inside one block and 5 join two blocks.
- Said in every result: a core is whatever its source says it is; nothing here measures forest age, protection or movement.

## dfm-core 0.4.9: barriers, so a link across a road is not counted as a join

- New: `input.barriers` for `loopDesign` and `nodeTieIn` (rules BR1 to BR5 in `src/barriers.mjs`). A barrier is a line: `barrier: 'crossing'` (the default) is counted and named on every link that crosses it; `barrier: 'blocks'` is never crossed. Among the links that could be chosen, one that crosses fewer barriers is always chosen first. No cost per crossing is invented.
- New: `barrierCrossings(input)` lists where the lines of the backbone are themselves crossed: the bridges and culverts to look at first.
- With no barriers given, every result is exactly what it was (the 0.4.8 tests pass unchanged).
- Hand-checked (`test/barriers.test.mjs`): the one tip-to-tip link across a lane names it; the same lane as a block leaves no link; a node 120 m from one tributary across a road and 180 m from the next the other way is tied the 180 m way.
- On the Mad River at Moretown with Vermont's public road centre lines (427 segments; data not in this repository): the backbone's 246 stream lines are crossed by roads at 126 places. Without roads in view 51 of the loop design's 165 links crossed a road; with them 11 of 184 do, for the same 25% of the landscape and the same 9 single points of failure. Vermont's 81 public protected-land polygons there as nodes: the backbone already reaches 62 (1,099 ha); the other 19 (967 ha) can all be tied with 7.2 km of links.
- Said in every result: crossings are of centre lines on a map; whether anything can pass under or over a given road is not known here.

## dfm-core 0.4.8: the tie-in, how a node of kept ground off the backbone joins the network

- New: `nodeTieIn(input, options)` (`dfm-tiein-0.1.0`; invariants NT1 to NT7 in `src/tiein.mjs`). `input.nodes` are polygons of ground someone keeps. A node the backbone already reaches is `joined`. Every other node gets a tie: the shortest straight link from its outline to a line of the backbone, or to a node already tied when that is nearer, so nodes can be stepping stones for one another. A node that touches a tied node adjoins it and needs no link. A node beyond `maxLinkM` (default 1,500 m) of everything tied is `out of reach`, with the distance, and the result says a node kept between would be the stepping stone.
- A tied node also gets a second way out where one exists: the shortest link to a different line or node that leaves in a direction at least 60 degrees from its tie and crosses nothing. When the two land on lines of one stream network, the lines between them gain a second way round (`bridgesClosed`; the lines landed on are left out).
- Links are connector features with their own width and its source; the share with the links is `landscapePlan`'s for them. Node areas are reported apart (joined, tied, out of reach) and are not added to the landscape share.
- Hand-checked (`test/tiein.test.mjs`): a 1 ha node 120 m from one tributary and 180 m from the next is tied to the first and given a second way to the other, closing one line; a node 854 m from the outlet is out of reach at 500 m until a node 316 m from the outlet is kept, then it ties to that one at 412 m.
- On 246 Survey stream lines around the Mad River at Moretown with 23 parcel-sized nodes off the plan (data not in this repository): every node tied and given a second way, 11.4 km of links, 46 lines gaining a second way round, about 3 s.
- Said in every result: a link is a straight map line to walk; the aim is that species and forest genetics can move, and what is measured is whether ground is joined.

## dfm-core 0.4.7: the loop design, links that turn a stream backbone into a network with loops

- New: `loopDesign(input, options)` (`dfm-branching-0.1.0`; invariants LD1 to LD8 in `src/branching.mjs`). A stream backbone is a tree: every line is a bridge, so one break cuts off everything upstream. The loop design proposes straight links from the branch tips (the headwater ends) to a neighbouring tip or to the nearest point on a neighbouring line, chosen in order of the exposure each removes per hectare of link, until the landscape share reaches the target (default 25%, the middle of the 20 to 30 percent band) and never above 30%.
- Exposure is the corridor that sits upstream of a line with only that line to reach the outlet, averaged over the length of the network. A link that closes a loop takes every line on the loop off the list. When no link is left that removes exposure and the share is still short, links are added for cover: farthest from any line or link first, and only where the link's corridor is mostly new ground. Those are marked `purpose: 'cover'`; no exposure is claimed for them, and they may join the networks of two separate outlets.
- `stillBridges` names the lines that remain single points of failure, largest exposure first.
- The share is exact, not an estimate: handing `links` to `landscapePlan` as connectors in the same landscape gives the same share. Each link carries its own width and where the width comes from.
- Hand-checked (`test/branching.test.mjs`): a trunk with two tributaries 400 m apart has exposure 21,120 / 2,400 = 8.8 ha; the one 400 m link between the tips closes the loop through three lines, leaving two bridges and 3.7 ha.
- On 246 Survey stream lines around the Mad River at Moretown (not in this repository): 18.6% to 25.1% of the rectangle, bridges 246 to 9, exposure 145.3 ha to 7.9 ha, with 107 loop links and 58 cover links, 92.7 km in all.
- Limits, said in every result: a link is a straight line on the map; the design reads no elevation, roads, open water or ownership; it is a proposal for a person to walk; nothing is claimed for species movement.

## dfm-core 0.4.6: the landscape plan with owners' changes about three times faster

- With a change in play `landscapePlan` no longer joins every corridor together twice more to measure what is kept and what is joined. A change takes corridor out only on its parcel and cuts off only what hangs upstream of it, so both are worked out where they are and subtracted (LS10; LS7 holds by construction: joined = plan less removed less cut off). A parcel's kept corridor is its plan area less what was removed on it.
- The answers are the same: on 246 Survey stream lines around the Mad River at Moretown with 1,317 parcels and one, two and six changes, the summary, every parcel row and the corridor pieces are identical to 0.4.5's. Time on a development machine: 12.9 s before, 4.3 to 5.4 s after. The hand-checked fixture (a branch 80 m wide switched off across a 200 m parcel removes 1.6 ha) is unchanged.

## dfm-core 0.4.5: the landscape plan about four times faster, and areas only for parcels by the thousand

- `landscapePlan` gives the same answers faster (`dfm-landscape-0.1.0` unchanged; LS10 in `src/landscape.mjs`). With no change in play the joined corridor is the plan and is no longer worked out twice. A rectangular landscape is cut by walking rings, and a shape wholly inside it is not cut at all. A corridor's part of a parcel is worked out once and kept, and is given plainly when the two shapes are clear of each other or the parcel lies wholly inside the corridor; this is told from the edges alone, and any case where an edge of one comes near an edge of the other still goes to the general clipper. The plan near a parcel is taken from a tile of the plan.
- New: `options.areaOnly` (LS11) names parcels whose rows need areas only, for public parcels by the thousand. Those rows carry the same `areaHa`, `planHa`, `corridorHa` and shares as a full row; `branches` is `null`; no change may name them.
- Hand-checked (`test/landscape.test.mjs`): a 60 m by 40 m parcel wholly inside the 100 m trunk corridor is 0.24 ha of corridor; a parcel the landscape's edge cuts in half counts 2 ha. The fast paths and the general clipper are compared on the same fixture by giving the landscape as a rectangle and as the same rectangle with one extra corner.
- Measured on 246 Survey stream lines (all stream orders) around the Mad River at Moretown, Vermont, with 1,313 public parcel outlines, on a development machine: 15.9 s before, about 7 s after with full rows and 3.5 s with `areaOnly`; without parcels 4.5 s before, about 2 s after. The results are identical to 0.4.4's (same checksum of everything but the corridor outlines, and of the outlines), and the `areaOnly` rows equal the full rows on all 1,313 parcels. On those lines the plan is 18.6% of the rectangle around them (2,199 of 11,841 ha).

## dfm-core 0.4.4: the landscape plan

- New: `landscapePlan(input, options)` (`dfm-landscape-0.1.0`, invariants LS1 to LS9 in `src/landscape.mjs`). The engine used to answer questions about a spine someone had drawn. This starts from the landscape: given every mapped line it drafts the ideal spine (a corridor on every line, as `deriveSpine` draws them), reports its share of the landscape against the 20 to 30% the method aims for, builds the tree of branches from the outlet, and says what the plan asks of each parcel (area, corridor, share of the parcel, share of the plan, branches crossing it).
- An owner's change is a branch switched off on one parcel (`options.changes`). The corridor is removed on that parcel only; what reached the spine through it is reported as cut off, found by position (a piece stays joined if it holds the point where the branch meets the spine downstream), and stays in the plan. A change to a branch that does not cross the parcel is refused: an owner changes only their own node. Joined, cut-off and removed areas always add up to the plan.
- Parcels are context: only an outline and an id are read, and nothing about an owner is returned.
- Hand-checked fixture (`test/landscape.test.mjs`): a trunk, a tributary with its own tributary, a sibling, three parcels. A branch 80 m wide switched off across a 200 m parcel removes 1.6 ha, as computed by hand.
- Measured: the 171 mapped streams of the Mad River valley at Moretown, Vermont, with corridors 115 to 220 m wide, are 20.2% of the rectangle around them (1,542 of 7,615 ha), worked out in about 2 s on a development machine. With the 1,230 public parcel outlines on that map it takes about 11 s; the plan crosses 599 of them. One branch switched off on one 138 ha parcel removes 4.4 ha there and cuts off 31 ha in four branches upstream, taking the landscape from 20.2% to 19.8%.
- No other answer changes; results of the other analyses still carry their 0.4.0 version strings. 205 engine tests (5 new). Not on npm (needs the owner's one-time code). The site bundle and `web/` use this exact pack (sha256 `3bc5b369ee7606fb9641b46e4148ff17f76cbb5e686872d7a3e860d58c3d51f8`).

## dfm-core 0.4.3: loop proposals inside the deadline with a valley's branches

- Measured on VergeCommon's production server with 0.4.2: every job finished on a valley's trunk, but with two levels of branches (61 stream lines) a loop proposal took 27.0 s against a 25 s deadline. More of the same kind of change, none of which changes an answer:
  - A weak zone's extent compared every center with every other (thousands on a long branch); only the first and last center of each grid row can be farthest apart, so only those are compared.
  - The box cut no longer makes an object for every vertex of the spine: vertices beyond one side of the box are passed over, and chains are sliced from the ring.
  - A test disturbance fills in and links only the rows it changed, skips rows it does not reach and cores with no contact there, and reuses one row table.
  - The outer habitat is cut to a weak zone's box once per zone, not once per try.
- Development machine, CPU seconds, 61 lines with ages and twelve placed woodlots (`bench/jobs.mjs`): network 4.9 s to 3.2 s, loop proposal 11.6 s to 5.8 s, check 3.0 s to 2.3 s. The result hash of every job is the same as 0.4.2 gave, on both valley inputs.
- 200 engine tests (1 new: the 31-line valley's whole network result must hash to what 0.4.0 produced).
- Results still carry `dfm-connectivity-0.4.0`, `dfm-spine-0.4.0` and `dfm-outlook-0.4.0`. Not on npm (needs the owner's one-time code). The site bundle and `web/` use this exact pack (sha256 `f3abddd830d8cc89a11aab603b3c833a1061064d0484bfe9df0550c8ac757292`).

## dfm-core 0.4.2: the network analysis finishes on a real valley

- Measured on VergeCommon's production server with 0.4.1: the trunk of the Mad River valley at Moretown (31 stream lines) still took 38.6 s against a 25 s deadline, and trunk plus two levels of branches (61 lines) took 66.2 s. Three more changes, none of which changes an answer:
  - **Test disturbances link their own rows only.** Each one used to re-link the whole raster. The rows above and below are now summed up once, top down and bottom up (which runs already hang together, which cores each group has met, which pairs are joined by groups that ended), and a disturbance links its rows against those.
  - **A polygon is cut by a box by walking its rings** (`src/boxclip.mjs`, BX1 to BX3), without the general clipper, which sweeps every edge of the whole spine for each question. What remains of a core, whether a piece reaches a core, and the habitat around a disturbance are now asked of the small piece nearby. When a box edge meets a vertex exactly the general clipper is used, never a guess.
  - **Exact re-tests of one weak zone are local** (`prepareLocalCuts`, `exactCutLocal`): the narrowed habitat outside a box around the zone is cut out once, each try is applied to the habitat inside, and the two are joined where they overlap. Corridors only; with stepping stones each try still uses the whole habitat.
- Development machine, same inputs (`bench/network.mjs`): 31 lines 32.1 s (0.4.0), 8.4 s (0.4.1), 3.0 s (0.4.2); 61 lines 56 s, 15.7 s, 3.9 s. The result hash is the same in every column.
- 199 engine tests (5 new): the box cut against the general clipper on 360 boxes; the local link against the whole-raster link on up to 800 disturbances per case; local exact re-tests against whole ones on 320, on the watershed and on the real valley.
- Results still carry `dfm-connectivity-0.4.0`, `dfm-spine-0.4.0` and `dfm-outlook-0.4.0`. Not on npm (needs the owner's one-time code). The site bundle and `web/` use this exact pack (sha256 `2977daa2be59cc3d00f20c4e0b7a1cc534b57c82fa6fd300d6049f2fdeea1c32`).

## dfm-core 0.4.1: the weak-point search is about four times faster on real ground

- Found on the first real valley. With the Survey's streams for 7 km of the Mad River valley at Moretown, Vermont (31 stream lines, 6 placed test cores), the network analysis took 32 s on a development machine, past VergeCommon's 25 s deadline before the slower server is counted. Most of that time went to one step repeated for every exact re-test of a weak point: intersecting every core with the whole habitat to find what remains of it.
- A disturbance is applied outside the cores, so what remains of a core is the same after any cut. `prepareExactCuts` now works that out once per analysis (and the cores as one area), and `exactCut` and `linkedPairs` take it (`prepared`, `coreReach`). Measured on the same inputs: 32.1 s to 8.4 s (31 lines), and 56 s to 19 s (61 lines). The result is byte-for-byte the same.
- No answer changes, so results still carry `dfm-connectivity-0.4.0`, `dfm-spine-0.4.0` and `dfm-outlook-0.4.0`. Only the package version moves, to 0.4.1.
- 194 engine tests (1 new: the prepared re-test answers exactly as the plain one on the watershed, and some of the tested disturbances do separate a pair).
- Not on npm: publishing needs the owner's one-time code. The site bundle and `web/` use this exact pack (sha256 `45ed4e2fe63f276b9fb221b979b693026e57df1c12ee650eb5ce310d8995b209`). `dfm-mcp` from npm still runs 0.4.0 or 0.3.0, slower with the same answers.
- Still slow at valley scale: every test disturbance re-links the whole raster, and every exact re-test cuts and erodes the whole habitat. A valley with all its branches needs those made local.

## Plain words on the design pages

- The Design Studio opens with "What am I looking at?": what each shape on the map is, the one question the page answers, and where to start.
- "Open your own landscape" opens with "What is this page for?": what a Landscape Package is, that most people do not have one, the examples, and VergeCommon's no-account try for land of your own.
- 51 site tests (1 new).

## Continue in VergeCommon

- The Design Studio and "Open your own landscape" end with "Take this design to your neighbors": download the Landscape Package, open a woodland project on VergeCommon, upload it in Draw corridor layers. It says what comes across and what does not (woodlots and consent are recorded there by each owner; a lake with an island must be redrawn). The handoff is a file the owner carries; no link carries a design.
- VergeCommon's repository now runs packages written by this page through its importer in CI (its `tests/dfm-site-handoff.test.mjs`): every link kind imports, the check links the same core areas, and proposed loops arrive marked proposed.
- 50 site tests (1 new).

## A first screen for someone who has never heard of this

- The home page's opening paragraph now names the problem (old forest in scattered patches) and explains the project's own name ("dendritic": branching the way a river does) before any term is used.
- New section "The idea in one minute", ahead of everything else: the problem, the idea, the deal for the owner, what the software does; a glossary of the eight words the site leans on (old growth, core area, corridor, spine, link, weak point, loop, consent); and a next step for each kind of visitor. A landowner's next step is VergeCommon's no-account try.
- 49 site tests (1 new).

## dfm-core 0.4.0, ready to publish

- One wording change before release: the network analysis's budget warning says "test disturbances", not "cuts". On a client's page "cut" reads as logging (VergeCommon's alignment doc, gap 10).
- VergeCommon vendors this exact `npm pack` (sha256 `bbfda2404c016cd7887e4650f94a478f49755e2c5ed9a59f6fd149270ce1e226`) from its `engine/dfm-core-0.4.0` branch.
- Published to npm later the same day (see above).

## Loops by rule

Engine (dfm-core, unreleased 0.4.0):

- `placeLoops(input, options)` (LP1 to LP7, `dfm-loops-0.1.0`): for each place where one disturbance parts two core areas, proposes the shortest straight link between the two sides that stays clear of the weak stretch, re-runs `spineNetwork` with it, and keeps it only if more pairs come out robust or a separation is removed. A steward's own candidate lines (ridges read from elevation, a right-of-way) are tried first. Each proposal lists the parcels it crosses and their consent; `coveredOnly` keeps to land with covering consent. Proposals the others make unnecessary are dropped. What could not be fixed is reported with the reason.
- `spineNetwork(input, {graph: true})` also returns the line graph with geometry and each weak point's tested disturbance centers. Nothing else in its result changes.
- On the fictional watershed: three links, 1,158 m in all, take the network from 1 of 6 robust pairs and 3 weak points to 6 of 6 and none. Restricted to land with consent: two links, 837 m, 3 of 6 and one weak point left.
- A generated link is a straight line: no terrain, land cover or ownership goes into its route. Least-cost routing (D2) is not built.
- 8 new engine tests (193 in all).

Open your own landscape:

- "Propose loops" under the weak points, with "Only across land with consent recorded" where the file maps parcels. Proposals are drawn on the map and listed with length, effect and whose consent they need; "Add them to the plan" saves them in the package as `planned` connectors marked `proposed: true` and re-runs every check.
- 48 site tests (1 new).

## Lines from elevation

Engine (dfm-core, unreleased 0.4.0):

- `linesFromElevation(grid, options)` (EL1 to EL9, `dfm-terrain-0.1.0`): reads stream lines with their Strahler order, ridge lines and saddle links between neighboring headwaters off a grid of elevations, as input to `deriveSpine`. Depressions are filled so every cell drains (priority-flood), flow follows the steepest of eight neighbors (D8), and the stream threshold is required with its source. Flat and filled ground is reported and warned about. No dependency beyond the engine's own hashing. 8 new engine tests on surfaces whose answer is known by construction (185 in all).

Open your own landscape:

- Opens an Esri ASCII elevation grid (`.asc`, WGS84 degrees) as well as a Landscape Package. The engine finds the lines; the page draws them over shaded relief with settings for the stream threshold, saddle links and ridge lines. A projected grid is refused with what to export instead; a grid too large for the page is averaged down, and the page says so.
- "Sketch a core area": with cores sketched onto a landscape that has none, the check runs. Elevation, then cores, then the check, with nothing mapped beforehand.
- A fictional piece of hill country is bundled as an example, generated by formula.
- Not read from elevation: roads, open water, ownership and the old growth itself.

Tested on real ground (`docs/TERRAIN_VALIDATION.md`):

- dfm-core `lineAgreement` (EL10): the share of each of two sets of lines that lies within a tolerance of the other. 1 new engine test (186 in all).
- dfm-data `loadElevation` (public Terrain Tiles to the engine's grid, EV1 to EV5) and `calibrateStreamArea` (EV6: the stream threshold that best matches a mapped stream layer, with a source line that says so); `dfm-terrain vermont --bbox ... --out DIR`. 5 new tests, none touching the network.
- Measured 18 December 2026 on two 13 km boxes in Vermont against the state's mapped streams: at the balance point, about three quarters of stream length agrees within 40 m on a mountain valley (12 ha threshold) and on a lowland plain (5 ha). Each read in under a second.
- The open page bundles 3.7 km of the real Mad River valley with the state's streams drawn for comparison and the agreement shown as the threshold is moved (`npm run vendor:terrain`; loaded only when asked for).
- 47 site tests (2 new).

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
