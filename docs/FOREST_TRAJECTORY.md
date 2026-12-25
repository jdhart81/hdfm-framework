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
