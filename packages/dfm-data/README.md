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

## What to know before using a result

- Even three inventories do not hold every structure: town and private crossings are often missing. A crossing with no record is treated as no passage until one is recorded; `--unmatched assumed` treats it as assumed. Either way it is listed for a field check.
- The AOP screen measures passage for aquatic organisms at low flow. It is used here as recorded evidence about the structure, not as a finding about wildlife movement.
- Canals, ditches and pipelines are left out of the streams and counted in `sources.json`.
- Layers for someone's land belong outside this repository. The command writes only where `--out` points and refuses an existing directory.

## Tests

`npm test` runs offline against a small fake service, including a service that cuts answers short and renumbers rows on every query (invariants DL1 to DL4, VT1 to VT6, LD1 to LD3).

## Elevation

`loadElevation({bbox, zoom})` turns public Terrain Tiles (Mapzen terrarium tiles on the AWS Open Data registry; in the United States mostly USGS 3DEP) into the grid dfm-core's `linesFromElevation` reads, with a source record. `calibrateStreamArea({grid, mapped, mappedSource})` runs the engine at several stream thresholds, compares each reading with a mapped stream layer, and recommends the one where the two agree best, with a source line that says exactly that.

```sh
node bin/dfm-terrain.mjs vermont --bbox -72.86,44.15,-72.69,44.276 --out /tmp/madriver
```

writes the elevation as an Esri ASCII grid, the lines read from it, the mapped streams and the comparison. `docs/TERRAIN_VALIDATION.md` records what it found. Attribution for the tiles: https://github.com/tilezen/joerd/blob/master/docs/attribution.md.
