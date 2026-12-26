# Forest trajectory research: what a design must know before its ground view is drawn

Owner direction, Justin Hart, 25 December 2026: when the system draws what a corridor will look like
grown old, it first researches, for the design's own bioregion, what the traditional old-growth
ecosystem was, what the projected mix will be in light of climate change, and what natural regrowth
after even-aged stands (second old growth) is expected to hold.

The ground view (`apps/site/tools/ground_view.py`) refuses to draw without this research, and the
design page says "not yet researched" in its place (rules GV1 and DS5).

## The questions, in order

1. **Which bioregion.** Name the ecoregion the landscape lies in and the scheme used. Say if the
   placement is the designer's reading.
2. **What the old growth was.** Composition before settlement or large-scale clearing, from the
   best record that exists for that bioregion: land-survey witness trees, pollen or charcoal
   records, early inventories, surviving old-growth stands, Indigenous and historical accounts.
   Record the period, the place the record covers, and what the record cannot say.
3. **What stands there now.** The current forest or grassland inventory for the same area, in the
   same units as question 2 so the two can be compared.
4. **What old growth is structurally** in that ecosystem (in a prairie, unplowed sod and its fire
   and grazing regime; in a forest, large trees, many ages, dead wood, gaps), and how long it takes.
5. **What succession does** to today's stands if they are left alone.
6. **What climate projections say** for each main species or type: the model, the scenarios, the
   horizon, and what the model leaves out.
7. **Which pests, diseases, browsers or invaders** are present or arriving, from the state or
   national forest-health record, with dates.
8. **The scenario.** One projected composition for second old growth, written from 5 to 7. It is
   always labelled a scenario. Where no source gives shares, the shares are the designer's and the
   page says so. Name the largest unknown.

## Rules

- Sources specific to the bioregion come first; a source from a neighbouring region is named as such.
- Primary records and agency data before reviews; every figure carries its source.
- Each source records whether it was read in full or by abstract only, and the page shows the mark.
- Measured states and the scenario are never drawn or tabled without that distinction visible.
- No claim that any species will use, or genes will move along, the corridor.
- The research is redone when a design is revised more than five years after it, or when a new
  pest or a new projection for the bioregion is published.

## Where it goes

In the design's descriptor, as a `forest` block: `bioregion`, `states` (a recorded past, the present
inventory, a future scenario, each with `mix` shares summing to 100, a `period` and `sources`),
`findings`, `drivers`, `scenario`, `limits`, and `sources` (`id`, `cite`, `url`, `read`). See
`apps/site/designs/mad-river.json` for the first one.

## State

| Design | Bioregion | Research |
|---|---|---|
| Mad River, Vermont | Adirondack and New England mixed forest | Done 25 Dec 2026, eleven sources, five by abstract only |
| Diamond Creek and Cottonwood River, Kansas | Flint Hills tallgrass prairie | Not done. The drawing vocabulary is trees only; a grassland view is not built |

## The place's own background and trees (GV5)

A ground view is part of the deliverable engine, so nothing in it is stock. The far ridges are read from the design's own elevation data and stored in `forest.scenery` (`skyline`, `shoulder`, `low`, `high`, and a `view` sentence saying which way the drawing looks and where the line came from). The trees are drawn in the shares the research gives, in forms kept per kind of tree in `tools/ground_view.py`. A design with no `forest.scenery`, or with a kind of tree the tool has no form for, is refused: add the form first, with a note of what it was drawn from.

## The income comparison (DS6, LI1 to LI5)

`apps/site/tools/land_income.py` compares what a corridor acre left to grow old may earn from carbon with what a working acre earns from timber. Its inputs live in the design's `income` block and are the place's own: carbon uptake, credit price, programme terms, growth and stumpage. Each input names its source or is marked an assumption or a forecast; without that the tool refuses. Figures are per acre, in today's dollars, undiscounted. Credits are counted on new growth only and only the owner's share. The page says the comparison is not an offer, a valuation or a forecast of income, and that the corridor check does not establish carbon outcomes.

### Ecological services (LI6)

The `income.services` list records each payment for ecological services with its status: `paid today`, `tax treatment` or `not paid today`, the ground it applies to, and a source. Only a sourced payment made today on a forest corridor acre enters a total. Where nothing is paid, no rate is invented: the tool reports the payment per acre a year that would close the gap between carbon at today's price and average timber. A score-based payment (a biodiversity or condition score times a rate per point) enters the same way once it has a published method, a measured score for the place and a payer.

### The premium target (LI7)

`income.premiumMargin` states, as an assumption, how far above the average working acre a reserved acre should earn. The tool then reports the payment per acre a year that would do it, on top of carbon at today's price and any payment made today. It is a goal for a funder, worked out from the place's own timber and carbon figures; it is never called a price or a valuation.

### Closing the gap: the biodiversity score (LI8)

Carbon alone leaves a reserved acre earning less than the working acre beside it. The design page says what closes the gap in three measures a reviewed reserve record states: **connected** (hectares of reserved ground working as one piece, by the engine's `connectedArea`), the **biodiversity score** (0 to 100: kinds of species recorded, plant growth, canopy height and layers, variety of vegetation; from public species records and satellites, not a field survey) and **held** (yearly readings in a row). "Biodiversity score" is the public name; the method's research name, D-Score, appears only in the source line.

Rules, checked when the page is built (`income.bridge`):

- A score that has not been measured for the place carries no value and the page says "Not yet measured here". A measured one needs a value from 0 to 100 and the date it was read.
- A species count needs its kinds, observations, place, date and a listed source.
- Connected area can never exceed the area it is measured on, and names its engine.
- The block prints only with a premium target, and repeats that nothing on the page is a price or an offer and that no pool pays on these measures today.
- The page states the method's known weakness: its species part rises with the number of people recording, so a score is read beside reference forests of the same region.
- A measured score says by what rule it was read, lists its parts (each 0 to 1, with a source), stands beside at least one reference place read the same way, and states its limits. The Mad River score (64, 26 December 2026) is version 0.1 of a rule written at Viridis: species from rarefied verified iNaturalist records, growth from Sentinel-2, canopy from the Meta and WRI canopy height map, variety from Sentinel-2 spectra. It is not yet shown to rise as a forest grows old.
- Version 0.2 (26 December 2026): canopy from Vermont's 2023 lidar (mean of 25 m top heights), the variety part dropped, and the parts carry their weights in the descriptor (0.375 species, 0.3125 growth, 0.3125 canopy); the build checks the weights add to 1 and the score is their weighted sum. Mad River 73, beside three Vermont circles read the same way (Killington 70, Groton 69, Middlebury 64). Not comparable with version 0.1.
