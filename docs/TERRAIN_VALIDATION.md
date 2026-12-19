# Lines from elevation: how well they match mapped streams

Measured 18 December 2026 with `packages/dfm-data/bin/dfm-terrain.mjs`. This is a dated measurement on two pieces of public data, not a test that runs in CI: it needs the network. The tests that do run (`packages/dfm-core/test/terrain.test.mjs`, `packages/dfm-data/test/elevation.test.mjs`) use surfaces whose right answer is known by construction.

## What was compared

- **Read from elevation:** stream lines from dfm-core's `linesFromElevation` (`dfm-terrain-0.1.0`) on a grid of about 27 m cells, resampled from Terrain Tiles at zoom 12 (Mapzen "terrarium" tiles on the AWS Open Data registry; in the United States mostly USGS 3D Elevation Program data).
- **Mapped:** the Vermont Hydrography Dataset cartographic lines (Vermont Center for Geographic Information), natural channels only: canals, ditches and pipelines are left out, as in every DFM loader.
- **Measure:** `lineAgreement` at 40 m. "Mapped found" is the share of mapped stream length within 40 m of a line read from elevation. "On mapped" is the share of the engine's own stream length within 40 m of a mapped stream. Length within 160 m of the grid's edge is not counted.

## Results

Mad River valley, Vermont: mountain valley. Box -72.86, 44.15 to -72.69, 44.276 (about 13.5 by 14 km), 691 by 513 cells, 718 m of relief, under 1 percent flat or filled, 862 mapped stream lines.

| Stream threshold | Streams | Highest order | Mapped found | On mapped |
|---|---|---|---|---|
| 3 ha | 3,243 | 6 | 90% | 49% |
| 5 ha | 1,893 | 6 | 86% | 59% |
| 8 ha | 1,171 | 5 | 81% | 66% |
| **12 ha** | **736** | **5** | **75%** | **73%** |
| 20 ha | 478 | 5 | 68% | 81% |
| 35 ha | 266 | 4 | 59% | 88% |
| 60 ha | 154 | 4 | 49% | 93% |

Champlain valley near Vergennes, Vermont: low-relief farmland on clay plain. Box -73.32, 44.02 to -73.16, 44.14 (about 12.8 by 13.3 km), 649 by 487 cells, 363 m of relief, 4 percent flat or filled, 2,355 mapped stream lines.

| Stream threshold | Streams | Highest order | Mapped found | On mapped |
|---|---|---|---|---|
| 3 ha | 2,996 | 6 | 81% | 68% |
| **5 ha** | **1,814** | **5** | **74%** | **75%** |
| 8 ha | 1,132 | 5 | 66% | 81% |
| 12 ha | 769 | 5 | 58% | 84% |
| 20 ha | 439 | 5 | 48% | 88% |
| 35 ha | 259 | 4 | 39% | 91% |
| 60 ha | 145 | 4 | 32% | 94% |

Each grid was read in under a second on two CPU cores.

## What this shows

- At the balance point, the engine's streams and the state's agree on about three quarters of their length within 40 m, on both a mountain valley and a lowland plain.
- The threshold that balances differs by ground: 12 ha in the mountains, 5 ha on the plain. No single threshold is right everywhere, which is why the engine requires the threshold with its source and `calibrateStreamArea` exists to choose one against a mapped layer.
- A lower threshold finds more of the mapped streams and draws more that nobody mapped; a higher one stays on mapped streams and misses headwaters.

## What it does not show

- **That either layer is the ground truth.** The state's lines were compiled at 1:5,000 from imagery and older maps and leave out many headwater channels; a 27 m grid cannot see a brook a meter wide, a culvert or a ditch. Some of the disagreement is the grid's error and some is the map's.
- **Anything about habitat.** A stream line says where water gathers. Whether a corridor along it holds old forest is for the steward to map.
- **Other regions.** Two boxes in one state. Arid, karst, glaciated-flat and coastal ground are tested only on fictional surfaces so far.
- **Finer grids.** One-meter lidar would likely match better and is too large for the 400,000-cell limit without tiling, which is not built.

## Run it again

```sh
cd packages/dfm-data
node bin/dfm-terrain.mjs vermont --bbox -72.86,44.15,-72.69,44.276 --out /tmp/madriver
```

The output folder holds the elevation as an Esri ASCII grid (which the website's "Open your own landscape" page opens), the lines read from it, the mapped streams and `terrain.json` with the table above. The numbers will move a little as the source layers are updated.
