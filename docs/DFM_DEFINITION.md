# What Dendritic Forest Management is

Version 1, 1 December 2026. Approved direction from the project owner. This is the governing definition of the method. It describes the design; it is not a claim that every part is built. The last table says what is.

## Definition

**Dendritic Forest Management (DFM) is a design method for laying out a connected backbone of no-cut forest through a working landscape. The backbone is dendritic: it branches like a river or a leaf vein, with a few wide trunks and many narrower branches. It takes 20 to 30 percent of the forest, runs where habitat value is highest and the cost to people is lowest, and is built parcel by parcel with each owner's consent.**

## The design philosophy

The dendritic pattern is the design philosophy. It is how a flow reaches every part of an area for the least material: rivers draining a watershed, veins in a leaf, vessels in a lung. A backbone built this way reaches the whole landscape while leaving most of it in production.

Three consequences follow, and they are what make a layout "dendritic":

1. **Hierarchy.** Trunks are wide, branches narrower, twigs narrowest. Width steps down with order.
2. **Reach.** Every core area and every willing parcel is on a branch.
3. **Economy.** The network uses the least land that achieves the reach.

A pure tree has one weakness: cut any branch and everything beyond it is cut off. DFM therefore adds a small number of loops where one loss would split the network. This is the entropy-against-robustness trade-off in the HDFM manuscript.

**Status of the claim.** The pattern is a design philosophy drawn from flow networks in nature. That it carries organisms and genes better than other layouts is the hypothesis DFM exists to test. It has not been shown in the field. [RESEARCH_STATUS.md](RESEARCH_STATUS.md) records that the manuscript's optimisation objective is unvalidated.

## Where the branches come from

No single feature defines the backbone. Each of these is one option, and a real landscape will use several:

| Source of a branch | When it fits |
|---|---|
| Streams and rivers | Usually the easiest start: the land supplies them, they already branch, and their banks are the least-worked ground |
| Ridges, saddles and valleys | Where the best habitat is upland and streams miss it |
| Existing forest and older stands | Where a route through standing forest costs nothing to keep |
| Least-cost routes between cores | Where two blocks need joining and no natural line runs between them |
| Hedgerows, field margins, alley crops | Across open farmland, where a no-cut band will not fit |
| Rights-of-way and trail corridors | Near settlement, where people already expect a strip of shared land |

## Routing rules

A route is chosen over a cost surface built from the land and the people on it.

- **Never routed through:** buildings and yards with a setback, road surfaces, open water, utility corridors.
- **Avoided where possible:** ground near homes, prime farmland, parcels whose owner has declined.
- **Preferred:** existing forest, older stands, steep or unworkable ground, conserved land, state priority blocks, willing owners.
- **Road crossings:** counted only where passage is verified; otherwise shown as a gap.
- **Consent re-routes:** a route across a parcel is a proposal. When an owner declines, that parcel becomes impassable and the route is recalculated around it. No one's land is in the backbone without their consent.

## Inside the backbone

- The crown trees, the tall trees that make the canopy, are never cut.
- Light thinning beneath them and light removal of blowdown are allowed.
- Recreation along the backbone is allowed where the people it crosses agree.
- Outside the backbone the land keeps working.

## Tests every layout must pass

- **Connection:** each pair of core areas is joined by forest of at least the stated minimum width.
- **Weak points:** the places where one loss would split the network are found and reported.
- **Budget:** the share of forest in the backbone is reported against the 20 to 30 percent target.
- **Age:** the year each stretch could reach old-forest age is reported. Age is reported, never condition.

## What is built and what is not

| Element | In the research | In the engine today (dfm-core 0.4.0, unreleased) |
|---|---|---|
| Dendritic hierarchy, width by order | Manuscript; 2025 planner | Yes, for streams |
| Branches from streams | System map, September 2026 | Yes |
| Branches from ridges, hedgerows, rights-of-way and other lines | System map | Yes, as links a person draws |
| Least-cost routing over a cost surface | 2025 planner and prototype, on synthetic rasters, for access roads | No |
| Habitat value in the cost surface | 2025 prototype, as one objective | No |
| Homes, yards, farmland and consent in the cost surface | Not in the research | No |
| Connection test, weak points, age projection | Engine specification | Yes |
| Loops for robustness | Manuscript | Reported, not designed |
| Consent re-routing | Not in the research | No |
| Crown trees never cut inside the backbone | Owner decision, 30 November 2026 | Yes, from 0.4.0: a treatment that cuts crown trees is never a permitted light treatment. The published 0.3.0 still permits single-tree selection; VergeCommon enforces the rule itself |
| Landscapes larger than one town | Not tested | Partly: the connection test and weak-point search need tiling first |

## Limits

Structural connectivity only. Not a claim about species movement, genetics, regulatory compliance or old-growth condition. The cost weights have no field basis, so a suggested route is a suggestion for a person to accept or change.

## Sources

- *Hierarchical Dendritic Forest Management: Mathematical Framework for Entropy-Minimizing Corridor Networks* (J. Hart), working paper, with [HDFM_MANUSCRIPT_ERRATUM.md](HDFM_MANUSCRIPT_ERRATUM.md).
- The 2025 DFM Project working papers and prototypes (genetic corridors principle, the DFM Planner paper, the one-file raster planner and the multi-objective prototype). Unpublished; synthetic data only.
- [SYSTEM_MAP.md](SYSTEM_MAP.md) (13 September 2026) and [RESEARCH_STATUS.md](RESEARCH_STATUS.md).
