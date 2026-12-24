// The landscape page's reading: the whole fictional watershed as one plan, then second ways
// round it, then a patch off the plan tied back in. It adds no ecology of its own: every area,
// link and count comes from dfm-core (landscapePlan, loopDesign, nodeTieIn). Shared by the page
// and the site tests, so both run the same inputs through the engine.
// Invariants (tests in test/site.test.mjs):
//  LP1 the ground is the engine's fictional watershed fixture, unchanged, with no ridge links:
//      the plan is the stream network alone;
//  LP2 "second ways" is loopDesign asked to stop at the top of the 20 to 30 percent band;
//  LP3 the patch is one fictional 300 m square set off the plan, and its tie is nodeTieIn's;
//  LP4 every figure the page prints is read from these results, never typed in.
// Fixture units are 5 m: a 60-unit side is 300 m.
export const PATCH = {id: 'patch-off-plan', x: 430, y: 470, side: 60};

export function landscapeDemo(engine) {
  const {fixture} = engine;
  const base = fixture.watershed({treatments: []});
  const lines = {streams: base.streams, connectors: [], water: base.water ?? [], params: base.params};
  const plan = engine.landscapePlan({...base, connectors: []});
  const loops = engine.loopDesign(lines, {targetShare: plan.summary.band[1]});
  const {x, y, side} = PATCH;
  const ring = [[x, y], [x + side, y], [x + side, y + side], [x, y + side], [x, y]].map(([a, b]) => fixture.P(a, b));
  const patch = {type: 'Feature', properties: {dfm_id: PATCH.id}, geometry: {type: 'Polygon', coordinates: [ring]}};
  const tie = engine.nodeTieIn({...lines, nodes: [patch]}, {maxLinkM: 1500});
  return {base, plan, loops, tie, patch};
}

/** The figures the page prints (LP4). */
export function landscapeFigures({plan, loops, tie}) {
  const node = tie.nodes[0];
  const pct = v => Math.round(v * 1000) / 10;
  return {
    landscapeHa: Math.round(plan.summary.landscapeHa), planHa: Math.round(plan.summary.planHa), planPct: pct(plan.summary.planShare),
    lines: plan.summary.branches, woodlots: plan.parcels.length,
    singleBefore: loops.before.bridges, singleAfter: loops.after.bridges, exposureBefore: loops.before.exposureHa, exposureAfter: loops.after.exposureHa,
    links: loops.chosen.length, linkKm: loops.counted.linkKm, pctAfter: pct(loops.after.share),
    patchHa: Math.round(node.areaHa * 10) / 10, patchState: node.state, tieM: node.tie ? Math.round(node.tie.lengthM) : null, secondM: node.secondWay ? Math.round(node.secondWay.lengthM) : null,
  };
}
