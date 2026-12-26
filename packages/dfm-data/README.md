# dfm-data

Loaders that turn public map services into the layers [dfm-core](../dfm-core/README.md) reads, with a source record for each. Experimental; not published to npm.

The engine never touches the network. This package does the fetching, so a corridor check can start from real streams, roads and structures in place of assumptions.

## Vermont

```sh
cd packages/dfm-core && npm ci && cd ../dfm-data
node bin/dfm-fetch.mjs vermont --bbox -72.86,44.86,-72.76,44.93 --out ../../runs/example
```

writes, for a box up to half a degree on a side:

| File | From | Used as |
|---|---|---|
| `streams.geojson` | VT Hydrography Dataset, cartographic extract lines (Vermont Center for Geographic Information) | spine `streams`, with `stream_order` |
| `roads.geojson` | VT E911 Road Centerlines (Vermont Center for Geographic Information) | `roads` |
| `structures.geojson` | Three inventories merged into one record per structure: Stream Crossings with the AOP coarse screen (Vermont Agency of Natural Resources), VTrans Structures, and the VTrans Small Culvert Inventory (Vermont Agency of Transportation) | input to `crossingsFromInventory` |
| `crossings.geojson` | dfm-core's `crossingsFromInventory` on the three layers | the `crossings` layer |
| `sources.json` | | publisher, title, URL, fetch date, counts in and out, what was dropped, and the crossing summary |

How a structure record is read (invariants VT2 and VT3 in `src/vermont.mjs`):

| The state records | Rating passed to the engine |
|---|---|
| AOP coarse screen Green | `full` |
| Gray (reduced passage) | `partial` |
| Orange or Red (no passage) | `none` |
| A culvert or arch with no screen result | `unknown` |
| A bridge with no screen result | no rating: the screen is a culvert measure |

The transportation inventories record that a structure exists and when it was inspected, not how well it passes (VT7): a transportation bridge is a bridge with its inspection month, and a transportation culvert of any size is rated `unknown`. Where two inventories carry the same structure number they become one record and the assessment stands (VT8).

The engine then decides passage: `verified` only for an assessed bridge or a culvert rated `full`; `none` where a structure is rated `none` or where no structure is recorded at a stream crossing.

## Public land, anywhere in the United States

```sh
node bin/dfm-fetch.mjs public-land --bbox -72.95,44.02,-72.68,44.31 --out ../../runs/public-land \
  --landscape watershed.geojson --plan corridor.geojson --spacing-m 50
```

reads the U.S. Geological Survey's Protected Areas Database of the United States (PAD-US 4.1) and writes `public-land.geojson` (each unit with its manager, designation and GAP status as recorded) and `public-land-account.json`: who manages the ground inside the landscape, how strictly it is protected, and the same for the ground a plan covers. Without `--landscape` the box itself is the landscape. The same command serves a single parcel (a small box at `--spacing-m 10`) and a region (a box of any size is fetched in tiles; use a wider spacing).

How it reads the inventory (invariants PL1 to PL7 in `src/publicland.mjs`):

- A manager is classed from the inventory's manager type, or from its designation type where the manager is recorded as unknown (a State Park is state land). The unit says which was used.
- Proclamation and other planning boundaries are dropped: a National Forest's outer boundary takes in private inholdings.
- Land under a conservation easement is private land, counted as its own class whoever holds the easement.
- Ground is counted once, on a grid of points of the stated spacing. Land held in fee names the manager; the strictest GAP status over a point is used.
- Ground the inventory does not list is reported as not listed, not as unprotected. The inventory is incomplete for local, private and easement land.

Checked on 26 December 2026: for the Mad River watershed in Vermont it lists 11,852 ha, against 11,814 ha in Vermont's own protected lands database; a box of 1.6 million ha in north-west Montana ran in about a minute at 500 m spacing.

## What to know before using a result

- Even three inventories do not hold every structure: town and private crossings are often missing. A crossing with no record is treated as no passage until one is recorded; `--unmatched assumed` treats it as assumed. Either way it is listed for a field check.
- The AOP screen measures passage for aquatic organisms at low flow. It is used here as recorded evidence about the structure, not as a finding about wildlife movement.
- Canals, ditches and pipelines are left out of the streams and counted in `sources.json`.
- Layers for someone's land belong outside this repository. The command writes only where `--out` points and refuses an existing directory.

## Tests

`npm test` runs offline against a small fake service, including a service that cuts answers short and renumbers rows on every query (invariants DL1 to DL4, VT1 to VT6, LD1 to LD3, PL1 to PL7).

## Elevation

`loadElevation({bbox, zoom})` turns public Terrain Tiles (Mapzen terrarium tiles on the AWS Open Data registry; in the United States mostly USGS 3DEP) into the grid dfm-core's `linesFromElevation` reads, with a source record. `calibrateStreamArea({grid, mapped, mappedSource})` runs the engine at several stream thresholds, compares each reading with a mapped stream layer, and recommends the one where the two agree best, with a source line that says exactly that.

```sh
node bin/dfm-terrain.mjs vermont --bbox -72.86,44.15,-72.69,44.276 --out /tmp/madriver
```

writes the elevation as an Esri ASCII grid, the lines read from it, the mapped streams and the comparison. `docs/TERRAIN_VALIDATION.md` records what it found. Attribution for the tiles: https://github.com/tilezen/joerd/blob/master/docs/attribution.md.
