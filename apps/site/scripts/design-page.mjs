// One design, two ways to show it: a page on this site, and a single file a client can be sent.
// Both are written from the same descriptor (designs/<slug>.json), so they cannot disagree.
// Invariants (tests in test/site.test.mjs):
//  DS1 a descriptor is checked before anything is written: a slug of lowercase letters and
//      hyphens, a box of four numbers, four figures, at least one limit, and a status;
//  DS2 every design shows its status and its limits; the page never says a design is reviewed
//      or signed unless the descriptor carries the reviewer's name and the date;
//  DS3 a public page is written only for a descriptor in this repository, and this repository
//      holds only designs built from public layers or published with the client's written
//      agreement (`sharing` says which); a private design is made into a single file instead
//      and is never committed;
//  DS4 the single file loads nothing from anywhere: images and script are inside it;
//  DS5 the ground view of a forest growing old is drawn only from research on that design's own
//      bioregion (docs/FOREST_TRAJECTORY.md): a recorded past, the present inventory and a future
//      scenario, each with shares that sum to 100 and sources that exist; the future is always
//      marked a scenario; a source not read in full is marked so. A design without that research
//      says so in place of the drawing. The background is the place's own (`forest.scenery`, read
//      from the design's elevation data);
//  DS6 the income comparison is shown only from the place's own inputs, each with a source or marked
//      an assumption or a forecast (tools/land_income.py, LI1 to LI5); the page prints the tool's
//      results, says they are per acre in today's dollars, and says they are not an offer, a valuation
//      or a forecast of income.
//  DS7 checks of a design by other software are shown only with the date they were run, the engine's
//      own figure first and at least one other method, every figure no larger than the area it is
//      measured on and within the stated percentage of the engine's, and a list of what was not
//      checked. Where the design also states a connected area (LI8), the two must be the same figures.
const esc = s => String(s).replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;');

/** DS1 */
export function checkDesign(d) {
  const fail = why => { throw new Error(`Design ${d?.slug ?? '(no slug)'}: ${why}`); };
  if (!/^[a-z][a-z-]{2,40}$/.test(d.slug ?? '')) fail('the slug must be lowercase letters and hyphens.');
  for (const k of ['title', 'kind', 'status', 'sharing', 'lede', 'alt', 'label', 'heightNote', 'sources', 'heights', 'plan', 'ground']) if (typeof d[k] !== 'string' || !d[k].trim()) fail(`"${k}" is missing.`);
  if (!Array.isArray(d.box) || d.box.length !== 4 || d.box.some(v => !Number.isFinite(v)) || d.box[0] >= d.box[2] || d.box[1] >= d.box[3]) fail('the box must be [west, south, east, north].');
  if (!(d.lift >= 1 && d.lift <= 40)) fail('the lift must be between 1 and 40.');
  if (!Array.isArray(d.facts) || d.facts.length !== 4 || d.facts.some(f => !Array.isArray(f) || f.length !== 2)) fail('give four figures, each [number, what it counts].');
  if (!Array.isArray(d.limits) || d.limits.length < 1) fail('give at least one limit.');
  if (!Array.isArray(d.shows) || d.shows.length < 1) fail('say what the design shows.');
  if (!Array.isArray(d.planSize) || d.planSize.length !== 2) fail('give the plan image size.');
  if (d.forest) checkForest(d.forest, fail);
  if (d.income) checkIncome(d.income, fail);
  if (d.checks) checkChecks(d.checks, d, fail);
  if (d.review && !(d.review.by && /^\d{4}-\d{2}-\d{2}$/.test(d.review.date ?? ''))) fail('a review needs the reviewer and an ISO date.');
  return d;
}

/** DS5 */
export function checkForest(f, fail = why => { throw new Error(`Forest: ${why}`); }) {
  if (typeof f.bioregion !== 'string' || !f.bioregion.trim()) fail('the forest research names no bioregion.');
  if (!Array.isArray(f.sources) || !f.sources.length || f.sources.some(s => !s.id || !s.cite || !/^https:\/\//.test(s.url ?? '') || !['full', 'abstract'].includes(s.read))) fail('every forest source needs an id, a citation, an https address and how it was read.');
  const ids = new Set(f.sources.map(s => s.id)), bases = (f.states ?? []).map(s => s.basis);
  if (bases.length < 3 || bases[0] !== 'record' || !bases.includes('inventory') || bases.at(-1) !== 'scenario' || bases.slice(0, -1).includes('scenario')) fail('forest states must run: a recorded past, the present inventory, then one future scenario.');
  for (const s of f.states) {
    const sum = Object.values(s.mix ?? {}).reduce((a, b) => a + b, 0);
    if (!(Math.abs(sum - 100) <= 0.6) || Object.values(s.mix).some(v => !(v >= 0))) fail(`the shares of "${s.key}" must sum to 100.`);
    if (!Array.isArray(s.sources) || !s.sources.length || s.sources.some(id => !ids.has(id))) fail(`"${s.key}" must name sources that are listed.`);
    if (!s.title || !s.note || !s.period) fail(`"${s.key}" needs a title, a note and a period.`);
    if (s.basis === 'scenario' && !/scenario/i.test(s.note)) fail('the future state must be called a scenario where it is shown.');
  }
  for (const k of ['findings', 'drivers', 'limits']) if (!Array.isArray(f[k]) || !f[k].length) fail(`the forest research needs "${k}".`);
  if (f.sectionImage && !(Array.isArray(f.sectionSize) && typeof f.sectionAlt === 'string' && f.sectionAlt.trim())) fail('the cross-section needs its size and a description.');
  const sc = f.scenery;
  if (!sc || !Array.isArray(sc.skyline) || sc.skyline.length < 12 || !Array.isArray(sc.shoulder) || sc.shoulder.length !== sc.skyline.length || !(sc.high > sc.low) || typeof sc.view !== 'string' || !sc.view.trim()) fail('the ground view needs the place\'s own scenery (a skyline read from its elevation data), so the background is not a stock one.');
  if (f.rotationImage && !(Array.isArray(f.rotationSize) && typeof f.rotationAlt === 'string' && f.rotationAlt.trim())) fail('the rotation drawing needs its size and a description.');
  for (const k of ['image', 'alt', 'scenario']) if (typeof f[k] !== 'string' || !f[k].trim()) fail(`the forest research needs "${k}".`);
  return f;
}

const KIND = {beech: 'Beech', maple: 'Maples', birch: 'Birches', oak: 'Oaks', pine: 'White pine', hemlock: 'Hemlock', spruce: 'Spruces', fir: 'Fir', other: 'Other'};

/** DS5: the forest that was, is and may come, or a plain statement that the research is not done. */
export function forestSection(d, at, links = true) {
  const f = d.forest;
  if (!f) return `<h2>What grows old here</h2>
<p>Not yet researched for this bioregion. Before a ground view is drawn for a design, we research what the old growth of its own bioregion was, what stands there now, and what is projected under a changing climate. That work has not been done for this design, so no drawing is shown.</p>`;
  const kinds = [...new Set(f.states.flatMap(s => Object.keys(s.mix)))].sort((a, b) => (f.states[0].mix[b] ?? 0) - (f.states[0].mix[a] ?? 0)).sort((a, b) => (a === 'other') - (b === 'other'));
  return `<h2>The forest that was, is, and may come</h2>
<p class="small">Bioregion: ${esc(f.bioregion)}.</p>
${f.sectionImage ? `<figure class="forest-figure"><img src="${esc(at(f.sectionImage))}" width="${f.sectionSize[0]}" height="${f.sectionSize[1]}" loading="lazy" alt="${esc(f.sectionAlt)}"><figcaption>Walking across a first-order corridor, to scale: working stands at three points in their rotation beside old growth that is never cut. Working stands carry today's shares of trees; the corridor carries the scenario's. Stand ages and tree sizes are drawn by rule, not measured. The far ridges are this place's own: ${esc(f.scenery.view)}.</figcaption></figure>\n` : ''}<figure class="forest-figure"><img src="${esc(at(f.image))}" width="${f.imageSize[0]}" height="${f.imageSize[1]}" loading="lazy" alt="${esc(f.alt)}"><figcaption>The same streamside in three states. The first two are measured; the last is one scenario, not a forecast. Trees are placed in the proportions shown; their sizes, the dead trees and the logs are drawn by rule, not measured.</figcaption></figure>
<div class="table-scroll" role="region" aria-label="Share of trees by kind in three states" tabindex="0"><table class="forest-table"><caption>Share of trees by kind, percent</caption>
<thead><tr><th scope="col">Kind</th>${f.states.map(s => `<th scope="col">${esc(s.title)}<br><span>${esc(s.note)}</span></th>`).join('')}</tr></thead>
<tbody>${kinds.map(k => `<tr><th scope="row">${KIND[k] ?? esc(k)}</th>${f.states.map(s => `<td>${s.mix[k] === undefined ? '\u2013' : Math.round(s.mix[k])}</td>`).join('')}</tr>`).join('\n')}</tbody></table></div>
${f.findings.map(p => `<p>${esc(p)}</p>`).join('\n')}
${f.rotationImage ? `<h3>The working woodlot keeps working</h3>
<figure class="forest-figure"><img src="${esc(at(f.rotationImage))}" width="${f.rotationSize[0]}" height="${f.rotationSize[1]}" loading="lazy" alt="${esc(f.rotationAlt)}"><figcaption>The same ground through one 60-year rotation. Two working stands either side of the corridor are harvested 30 years apart and grow back; the corridor is never cut. Each age is drawn by rule, not from growth measurements, and no shelter effect is drawn.</figcaption></figure>
<p>On a 100 hectare woodlot with a quarter kept as corridor and a 60-year rotation, 75 hectares stay in production and about 1.25 hectares are harvested each year. At a growth of 6 cubic metres per hectare a year that is 450 cubic metres a year, against 600 if every hectare were worked. These are example figures${links ? '; <a href="/why/#rotation">set your own</a>' : ''}.</p>
<p>The corridor stands upwind or downwind of every stand beside it. On farmland, shelter from a belt of trees is strongest within about 10 tree heights and measurable to about 30. Whether a retained corridor changes the growth of the forest stands beside it has not been measured.</p>\n` : ''}<h3>What will shape the second old growth</h3>
<ul class="design-limits">
${f.drivers.map(p => `<li>${esc(p)}</li>`).join('\n')}
</ul>
<p>${esc(f.scenario)}</p>
<h3>What this is and is not</h3>
<ul class="design-limits">
${f.limits.map(p => `<li>${esc(p)}</li>`).join('\n')}
</ul>
<p class="small">Forest sources: ${f.sources.map(s => `${links ? `<a href="${esc(s.url)}">${esc(s.cite)}</a>` : esc(s.cite)}${s.read === 'full' ? '' : ' (not read in full)'}`).join(' ')}</p>`;
}

/** DS6 */
export function checkIncome(n, fail = why => { throw new Error(`Income: ${why}`); }) {
  const ids = new Set((n.sources ?? []).map(s => s.id));
  if (!n.place || !(n.horizonYears >= 10)) fail('the income comparison needs its place and horizon.');
  for (const [k, v] of Object.entries(n.inputs ?? {})) {
    if (typeof v.value !== 'number' || !v.unit || !v.note) fail(`income input "${k}" needs a value, a unit and a note.`);
    if (!['measured', 'market', 'programme', 'derived', 'assumption', 'forecast'].includes(v.basis)) fail(`income input "${k}" does not say what it rests on.`);
    if (v.basis !== 'assumption' && !((v.sources ?? []).length && v.sources.every(id => ids.has(id)))) fail(`income input "${k}" names no listed source.`);
  }
  for (const v of n.services ?? []) {
    if (!['paid today', 'tax treatment', 'not paid today'].includes(v.status)) fail(`service "${v.key}" does not say whether it is paid today.`);
    if (!v.label || !v.note || !['forest corridor', 'farmland crossing'].includes(v.appliesTo)) fail(`service "${v.key}" needs a label, a note and the ground it applies to.`);
    if (!((v.sources ?? []).length && v.sources.every(id => ids.has(id)))) fail(`service "${v.key}" names no listed source.`);
    if (v.status === 'not paid today' && ('low' in v || 'high' in v)) fail(`service "${v.key}" is not paid today, so it carries no rate.`);
    if (v.status === 'paid today' && !(v.high >= v.low && v.low >= 0)) fail(`service "${v.key}" needs a low and a high rate.`);
  }
  if (n.premiumMargin && !(n.premiumMargin.basis === 'assumption' && n.premiumMargin.note && n.premiumMargin.value >= 0 && n.premiumMargin.value <= 2)) fail('the premium margin must be marked as an assumption, with a note.');
  if (n.premiumMargin && !n.results?.premium) fail('run tools/land_income.py --write so the page prints the premium target.');
  if (n.bridge) {
    // LI8: how the gap is closed. Names what a reviewed reserve record states; never a price.
    const b = n.bridge, sc = b.score ?? {}, cn = b.connected ?? {};
    if (!n.results?.premium) fail('the bridge explains how the premium target is met, so the design needs a premium target.');
    if (sc.name !== 'biodiversity score' || !ids.has(sc.method)) fail('the bridge needs the biodiversity score with its method listed as a source.');
    if (!['not yet measured', 'measured'].includes(sc.status)) fail('the biodiversity score must say whether it has been measured here.');
    if (sc.status === 'measured' ? !(sc.value >= 0 && sc.value <= 100 && sc.read) : 'value' in sc) fail('a measured biodiversity score needs a value from 0 to 100 and the date it was read; one not yet measured carries no value.');
    if (sc.status === 'measured') {
      // a measured score says by what rule, what it is made of, what it is read beside, and what it cannot yet show
      if (!sc.rule || !sc.limits) fail('a measured biodiversity score needs its rule and its limits.');
      if (!(Array.isArray(sc.parts) && sc.parts.length >= 3 && sc.parts.every(q => q.name && q.how && q.value >= 0 && q.value <= 1 && q.weight > 0 && ids.has(q.source)))) fail('a measured biodiversity score lists its parts, each from 0 to 1 with a weight and a listed source.');
      if (Math.abs(sc.parts.reduce((t, q) => t + q.weight, 0) - 1) > 1e-9) fail('the weights of the parts of a biodiversity score add up to 1.');
      if (Math.abs(100 * sc.parts.reduce((t, q) => t + q.weight * q.value, 0) - sc.value) > 1) fail('a biodiversity score is the weighted sum of its parts.');
      if (!(Array.isArray(sc.references) && sc.references.length >= 1 && sc.references.every(q => q.place && q.value >= 0 && q.value <= 100))) fail('a measured biodiversity score is shown beside at least one reference place read the same way.');
    }
    if (sc.species && !(sc.species.kinds > 0 && sc.species.observations >= sc.species.kinds && sc.species.where && sc.species.read && ids.has(sc.species.source))) fail('the species count needs its kinds, observations, place, date and a listed source.');
    if (!(cn.todayHa > 0 && cn.todayHa <= cn.todayAreaHa && cn.withPlanHa >= cn.todayHa && cn.withPlanHa <= cn.withPlanAreaHa && cn.engine && cn.note)) fail('connected area can never exceed the area it is measured on, and needs its engine and a note.');
    if (!(Number.isInteger(b.held?.readings) && b.held.readings >= 0)) fail('the bridge needs the number of yearly readings on record.');
  }
  if (n.services && !n.results?.services) fail('run tools/land_income.py --write so the page prints the services result.');
  if (Object.keys(n.inputs ?? {}).length < 10) fail('the income comparison is missing inputs.');
  if (!n.results?.runningTotal?.[String(n.horizonYears)]) fail('run tools/land_income.py --write so the page prints the results of the tool.');
  for (const k of ['image', 'alt']) if (typeof n[k] !== 'string' || !n[k].trim()) fail(`the income comparison needs "${k}".`);
  return n;
}

const BASIS = {measured: 'measured', market: 'market price', programme: 'programme terms', derived: 'worked out from sources', assumption: 'our assumption', forecast: 'a forecast'};
const INPUT = {sequestrationStart: 'Carbon taken up today', sequestrationLate: 'Carbon taken up in old growth', decayYears: 'Slowing of growth', creditPrice: 'Carbon credit price', creditPriceForecast: 'Carbon credit price, forecast', ownerShare: 'Share reaching the owner', programPerAcreYear: 'Carbon programme payment', timberLow: 'Timber, low', timberMid: 'Timber, average', timberHigh: 'Timber, high'};
const money = v => `$${Math.round(v).toLocaleString('en-US')}`;

/** LI6: payments for ecological services, by whether anyone pays them today. */
function servicesBlock(n) {
  const sv = n.results.services, WHERE = {'forest corridor': 'Forest corridor', 'farmland crossing': 'Where a corridor crosses farmland'}, STATUS = {'paid today': 'Paid today', 'tax treatment': 'Tax treatment', 'not paid today': 'Not paid today'};
  return `<h3>Payments for ecological services</h3>
<p>A corridor does work a timber sale does not pay for: it shades and filters streams, slows floodwater, and gives plants and animals old forest to live in and move through. This is what is paid for that work here today, and what is not.</p>
<div class="table-scroll" role="region" aria-label="Payments for ecological services" tabindex="0"><table class="forest-table"><caption>Ecological services: what is paid today</caption>
<thead><tr><th scope="col">Payment</th><th scope="col">Ground</th><th scope="col">Status</th><th scope="col">Per acre a year</th><th scope="col">Notes</th></tr></thead>
<tbody>${n.services.map(v => `<tr><th scope="row">${esc(v.label)}</th><td>${WHERE[v.appliesTo]}</td><td>${STATUS[v.status]}</td><td>${v.status === 'paid today' ? `$${v.low} to $${v.high}` : 'none'}</td><td class="note">${esc(v.note)}.</td></tr>`).join('\n')}</tbody></table></div>
<p>${sv.paidTodayHigh > 0 ? `Payments made today on a forest corridor acre come to $${sv.paidTodayLow} to $${sv.paidTodayHigh} an acre a year.` : 'Nothing is paid today for these services on a forest corridor acre, so none is counted above.'} ${sv.gapOverHorizon > 0 ? `For a corridor acre earning carbon credits at today's price to match an average working acre, a payment for ecological services would need to be about $${sv.neededPerAcreYear} an acre a year (about $${sv.neededPerHectareYear} a hectare), every year for ${n.horizonYears} years. No such payment exists here yet; the figure is the size of the gap, not a price anyone has offered.` : 'Carbon and the payments made today already match an average working acre.'}</p>`;
}

/** LI7: what a reserved acre would have to be paid to out-earn the working acre beside it. */
function premiumBlock(n) {
  const p = n.results.premium, pct = Math.round(p.margin * 100);
  return `<h3>The premium target for a reserved acre</h3>
<p>Land reserved to grow old should earn more than the working acre beside it, or reserving it will always be the harder choice. On the figures above, that takes a payment of about <strong>$${p.targetPerAcreYear.toFixed(2)} an acre a year</strong> (about $${p.targetPerHectareYear} a hectare) on top of carbon credits at today's price, every year for ${n.horizonYears} years: $${p.reservedAcreTotal.toLocaleString('en-US')} an acre for the reserved acre against $${p.workingAcreTotal.toLocaleString('en-US')} for the working one. Matching timber exactly takes about $${p.parityPerAcreYear.toFixed(2)}.</p>
<p class="small">The ${pct}% margin over timber is our assumption: ${esc(n.premiumMargin.note)}. The target is a goal for a funder to meet, worked out from this place's own timber and carbon figures. It is not a price, a valuation of any land, or a payment anyone has agreed to make.</p>`;
}

/** LI8: what closes the gap between carbon alone and timber, in words a landowner can check. */
function bridgeBlock(n) {
  const b = n.bridge, sc = b.score, cn = b.connected, p = n.results.premium, end = n.results.runningTotal[String(n.horizonYears)], ha = v => v.toLocaleString('en-US');
  const src = id => n.sources.find(s => s.id === id);
  return `<h3 id="closing-the-gap">Closing the gap: what a reserve is paid for beyond carbon</h3>
<p>A carbon credit pays for one thing an old forest does: taking up carbon. On the figures above that is ${money(end.creditsToday)} an acre over ${n.horizonYears} years against ${money(end.timberMid)} from timber, so carbon alone leaves reserved land the poorer choice. An old reserve does more than hold carbon. It holds more kinds of life, it joins forest into one piece, and it is the part of the landscape the working stands are regrown around. Nobody pays for that today, because nobody has stated it in a form a funder can check year after year.</p>
<p>A reviewed reserve record states it as three measured things:</p>
<div class="table-scroll" role="region" aria-label="What a reviewed reserve record states" tabindex="0"><table class="forest-table words"><caption>What a reviewed reserve record states, and where this valley stands</caption>
<thead><tr><th scope="col">Measure</th><th scope="col">What it says</th><th scope="col">This valley</th></tr></thead>
<tbody><tr><th scope="row">Connected</th><td>How many hectares of reserved ground work as one piece, not as scattered patches.</td><td>Protected land today: ${ha(cn.todayHa)} ha of ${ha(cn.todayAreaHa)} ha works as one piece. With this plan's corridors reserved: ${ha(cn.withPlanHa)} of ${ha(cn.withPlanAreaHa)} ha. Measured on ${esc(cn.note)}.</td></tr>
<tr><th scope="row">Biodiversity score</th><td>How much life the ground holds, from 0 to 100: ${esc(sc.what ?? 'kinds of species recorded, plant growth, and the height of the canopy')}. Read from public species records, satellites and airborne laser survey, not a field survey on foot.</td><td>${sc.status === 'measured' ? `<strong>${sc.value} of 100</strong>, read ${esc(sc.read)} by ${esc(sc.rule)}. Read the same way: ${sc.references.map(q => `${esc(q.place)} ${q.value}`).join(', ')}. Its parts, each from 0 to 1: ${sc.parts.map(q => `${esc(q.name.toLowerCase())} ${q.value.toFixed(2)} (${esc(q.how)}; ${Math.round(q.weight * 1000) / 10}% of the score)`).join('; ')}.` : 'Not yet measured here.'}${sc.species ? ` Species records so far: ${ha(sc.species.kinds)} kinds of living things in ${ha(sc.species.observations)} observations in ${esc(sc.species.where)} (read ${esc(sc.species.read)}).` : ''}</td></tr>
<tr><th scope="row">Held</th><td>How many years in a row the reading has stood. A gain counts only once it has lasted a year; a loss counts at once.</td><td>${b.held.readings === 0 ? 'No yearly reading has been recorded yet.' : `${b.held.readings} yearly reading${b.held.readings === 1 ? '' : 's'} on record.`}</td></tr></tbody></table></div>
<p>A funder who wants old forest kept, such as a conservation fund, a town, a water utility or a company, pledges to a pool that pays reserved acres on those three numbers. The target above, about $${p.targetPerAcreYear.toFixed(2)} an acre a year, is what such a pool has to reach here for the reserved acre to out-earn the working acre beside it. We state what was measured; the funder decides what it pays.</p>
<p><strong>Why the reserve should be worth more than the stands it anchors.</strong> A working stand can be cut and regrown in one rotation. An old reserve cannot be bought back in less than centuries, and the connected area in the table rests on it: take the reserved corridors away and the same forest goes back to working as scattered pieces. A timber price counts neither.</p>
<p class="small">No pool pays on these measures here today, and nothing on this page is a price or an offer. Connected area is a measure of mapped shapes: it does not establish that species move along a corridor, that reserved ground is old, or any carbon outcome. The biodiversity score follows the idea of an earlier Viridis index (${esc(src(sc.method).cite)}) ${sc.status === 'measured' ? 'Every part of the score on this page was measured from open data. ' : ''}The method has not been peer reviewed. ${sc.status === 'measured' ? esc(sc.limits) + '.' : 'its species part rises with the number of people recording, so a score is read beside reference forests of the same region.'}</p>`;
}

/** DS6: what a corridor acre may earn from carbon against a working acre's timber. */
export function incomeSection(d, at, links = true) {
  const n = d.income; if (!n) return '';
  const r = n.results, H = String(n.horizonYears), end = r.runningTotal[H], marks = Object.keys(r.runningTotal);
  const row = (name, k) => `<tr><th scope="row">${name}</th>${marks.map(y => `<td>${money(r.runningTotal[y][k])}</td>`).join('')}</tr>`;
  return `<section class="land-income">
<h2>What a corridor acre may earn against a working acre</h2>
<p class="small">${esc(n.place)}. Per acre, in today's dollars, not discounted. This is a comparison of published prices and growth, not an offer, a valuation or a forecast of income. The corridor check does not establish carbon outcomes: these are state averages and market prices, not measurements of this land.</p>
<figure class="forest-figure"><img src="${esc(at(n.image))}" width="${n.imageSize[0]}" height="${n.imageSize[1]}" loading="lazy" alt="${esc(n.alt)}"><figcaption>Running total of income per acre. Carbon is counted on new growth only and only the share reaching the owner; the carbon programme line is solid only for the years its first contract covers.</figcaption></figure>
<div class="table-scroll" role="region" aria-label="Running total of income per acre by year" tabindex="0"><table class="forest-table"><caption>Dollars received per acre by the end of the year shown</caption>
<thead><tr><th scope="col">Income</th>${marks.map(y => `<th scope="col">Year ${y}</th>`).join('')}</tr></thead>
<tbody>${row('Timber, working acre (average)', 'timberMid')}
${row('Timber, poorer acre', 'timberLow')}
${row('Timber, productive acre', 'timberHigh')}
${row('Carbon credits at today\u2019s price', 'creditsToday')}
${row('Carbon programme, first contract only', 'programme')}
${row('Carbon programme, if renewed', 'programmeRenewed')}
${row('Carbon credits if the price rises as forecast', 'creditsRising')}</tbody></table></div>
<p>At today's prices a corridor acre's carbon earns less than an average working acre's timber: ${money(end.creditsToday)} against ${money(end.timberMid)} over ${H} years. The first year is ${money(r.firstYear.creditsToday)} from credits or ${money(r.firstYear.programme)} from a programme, against ${money(r.firstYear.timberMid)} from timber. Carbon on new growth alone would match average timber at a credit price of about $${r.breakEvenCreditPrice} a tonne.</p>
<p>What is not counted: carbon payments come every year while timber comes at harvest, some corridor ground is hard to log in any case, a corridor acre still earns its share of a co-op's programme income, and no value is put on the habitat itself. Timber prices, carbon prices and programme terms all change.</p>
${n.services ? servicesBlock(n) : ''}
${n.results.premium ? premiumBlock(n) : ''}
${n.bridge ? bridgeBlock(n) : ''}
<div class="table-scroll" role="region" aria-label="Inputs to the income comparison" tabindex="0"><table class="forest-table"><caption>What the comparison rests on</caption>
<thead><tr><th scope="col">Input</th><th scope="col">Value</th><th scope="col">Rests on</th></tr></thead>
<tbody>${Object.entries(n.inputs).map(([k, v]) => `<tr><th scope="row">${INPUT[k] ?? esc(k)}</th><td>${v.value} ${esc(v.unit)}</td><td class="note">${BASIS[v.basis]}: ${esc(v.note)}</td></tr>`).join('\n')}</tbody></table></div>
<p class="small">Income sources: ${n.sources.map(s => links ? `<a href="${esc(s.url)}">${esc(s.cite)}</a>` : esc(s.cite)).join(' ')}</p>
</section>`;
}

/** DS7 */
export function checkChecks(c, d = {}, fail = why => { throw new Error(`Checks: ${why}`); }) {
  if (typeof c.read !== 'string' || !c.read.trim()) fail('checks need the date they were run.');
  if (!Array.isArray(c.notDone) || !c.notDone.length) fail('checks must say what was not checked.');
  if (!Array.isArray(c.sources) || c.sources.some(s => !s.cite || !/^https:\/\//.test(s.url ?? ''))) fail('every check source needs a citation and an https address.');
  const k = c.connected;
  if (k) {
    const rows = k.rows ?? [], first = rows[0];
    if (rows.length < 2) fail('a connected-area check needs the engine and at least one other method.');
    if (!(k.withinPct > 0 && k.withinPct <= 5)) fail('a connected-area check states how closely the methods agree, as a percentage of at most 5.');
    for (const r of rows) {
      if (!r.how || !(r.todayHa > 0 && r.todayHa <= r.todayAreaHa)) fail(`check "${r.how ?? '?'}" needs a connected area no larger than the area it is measured on.`);
      if (r.todayToHa !== undefined && !(r.todayToHa >= r.todayHa && r.todayToHa <= r.todayAreaHa)) fail(`check "${r.how}" gives a range that is not in order.`);
      if (r.withPlanHa !== undefined && !(r.withPlanHa >= r.todayHa && r.withPlanHa <= r.withPlanAreaHa)) fail(`check "${r.how}" gives a with-plan figure out of range.`);
      const off = (v, ref) => Math.abs(v - ref) / ref * 100;
      if (off(r.todayHa, first.todayHa) > k.withinPct || (r.todayToHa !== undefined && off(r.todayToHa, first.todayHa) > k.withinPct) || (r.withPlanHa !== undefined && first.withPlanHa !== undefined && off(r.withPlanHa, first.withPlanHa) > k.withinPct)) fail(`check "${r.how}" is more than ${k.withinPct}% from the engine's figure, so the page cannot say they agree.`);
    }
    const cn = d.income?.bridge?.connected;
    if (cn && (first.todayHa !== cn.todayHa || first.todayAreaHa !== cn.todayAreaHa || first.withPlanHa !== cn.withPlanHa || first.withPlanAreaHa !== cn.withPlanAreaHa)) fail('the engine figure in the checks must be the connected area the design states.');
    if (!k.reach) fail('a connected-area check says what it does not settle.');
  }
  const l = c.land;
  if (l) {
    const sum = k => (l.rows ?? []).reduce((t, r) => t + (r[k] ?? 0), 0);
    if (!l.intro || !(l.rows ?? []).length || l.rows.some(r => !r.who || !(r.ha >= 0) || !(r.planHa >= 0 && r.planHa <= r.ha))) fail('an account of who manages the land needs an introduction and complete rows, with no more plan than land in any row.');
    if (!(l.listedHa <= l.areaHa && l.planListedHa <= l.planAreaHa && l.planAreaHa <= l.areaHa)) fail('listed land cannot exceed the land it is part of.');
    if (Math.abs(sum('ha') - l.listedHa) > 2 || Math.abs(sum('planHa') - l.planListedHa) > 2) fail('the rows of who manages the land must add up to the listed total.');
  }
  if (c.state && !(c.state.intro && (c.state.rows ?? []).length && c.state.rows.every(r => r.layer && r.inWatershed && r.shows))) fail('a comparison with public maps needs an introduction and complete rows.');
}

/** DS7: what other software and other maps say about this design. */
export function checksSection(d, links = true) {
  const c = d.checks; if (!c) return '';
  const ha = v => v.toLocaleString('en-US'), k = c.connected, st = c.state, l = c.land;
  const of = (v, to, a) => `${ha(v)}${to !== undefined ? ` to ${ha(to)}` : ''} of ${ha(a)} ha`;
  return `<section class="design-checks" id="checks">
<h2>How it was checked</h2>
<p>These checks were run on ${esc(c.read)}. Each can be rerun from public data with the open engine.</p>
${c.local ? `<p>${esc(c.local)}</p>` : ''}
${st ? `<h3>Against the State's own maps</h3>
<p>${esc(st.intro)}</p>
<div class="table-scroll" role="region" aria-label="The corridor against State map layers" tabindex="0"><table class="forest-table words wrap"><caption>The corridor laid over State map layers</caption>
<thead><tr><th scope="col">State layer</th><th scope="col">In the watershed</th><th scope="col">What the overlay shows</th></tr></thead>
<tbody>${st.rows.map(r => `<tr><th scope="row">${esc(r.layer)}</th><td>${esc(r.inWatershed)}</td><td>${esc(r.shows)}</td></tr>`).join('\n')}</tbody></table></div>` : ''}
${l ? `<h3>Whose land it is</h3>
<p>${esc(l.intro)}</p>
<div class="table-scroll" role="region" aria-label="Who manages the land" tabindex="0"><table class="forest-table words wrap"><caption>Who manages the protected land, and how much of the corridor is on it</caption>
<thead><tr><th scope="col">Manager</th><th scope="col">In the watershed</th><th scope="col">Under the corridor</th></tr></thead>
<tbody>${l.rows.map(r => `<tr><th scope="row">${esc(r.who)}</th><td>${ha(r.ha)} ha</td><td>${ha(r.planHa)} ha</td></tr>`).join('\n')}
<tr><th scope="row">All listed land</th><td>${ha(l.listedHa)} of ${ha(l.areaHa)} ha</td><td>${ha(l.planListedHa)} of ${ha(l.planAreaHa)} ha</td></tr></tbody></table></div>
${l.note ? `<p>${esc(l.note)}</p>` : ''}` : ''}
${k ? `<h3>Is the connected area worked out correctly?</h3>
<p>The connected area is the size of one unbroken patch that would be as well joined as the patches measured. It was worked out again with software Viridis did not write.</p>
<div class="table-scroll" role="region" aria-label="The connected area by other software" tabindex="0"><table class="forest-table words wrap"><caption>The connected area, worked out ${k.rows.length} ways</caption>
<thead><tr><th scope="col">How</th><th scope="col">Protected land today</th><th scope="col">With every corridor reserved</th></tr></thead>
<tbody>${k.rows.map(r => `<tr><th scope="row">${esc(r.how)}</th><td>${of(r.todayHa, r.todayToHa, r.todayAreaHa)}</td><td>${r.withPlanHa !== undefined ? of(r.withPlanHa, undefined, r.withPlanAreaHa) : 'not run'}</td></tr>`).join('\n')}</tbody></table></div>
<p>All ${k.rows.length} agree within ${k.withinPct}%. ${esc(k.why ?? '')}</p>
<p><strong>What the checks do not settle.</strong> ${esc(k.reach)}</p>` : ''}
<h3>Not yet checked</h3>
<ul class="design-limits">
${c.notDone.map(l => `<li>${esc(l)}</li>`).join('\n')}
</ul>
<p class="small">Sources for the checks: ${c.sources.map(s => links ? `<a href="${esc(s.url)}">${esc(s.cite)}</a>` : esc(s.cite)).join(' ')}</p>
</section>`;
}

/** DS2: the words for where a design stands. */
export const standing = d => d.review ? `Reviewed for Viridis Conservation by ${d.review.by}, ${d.review.date}.` : 'Not yet reviewed or signed.';

/** The model, figures, findings and limits: the part both forms share. `at` maps an image name to its address. */
export function designCore(d, at, links = true) {
  return `<div class="valley-frame">
<img id="valley-flat" src="${esc(at(d.plan))}" width="${d.planSize[0]}" height="${d.planSize[1]}" alt="${esc(d.alt)}">
<canvas id="valley-3d" hidden tabindex="0" role="img" aria-label="${esc(d.label)}" data-heights="${esc(at(d.heights))}" data-plan="${esc(at(d.plan))}" data-ground="${esc(at(d.ground))}" data-box="${d.box.join(',')}" data-lift="${d.lift}" data-datum="${d.datum === 'low' ? 'low' : 'sea'}" data-note="${esc(d.heightNote)}"></canvas>
</div>
<div class="valley-controls" id="valley-controls" hidden>
<label><input type="checkbox" id="valley-plan" checked> Show the corridor plan</label>
<span class="valley-buttons"><button type="button" id="valley-left" aria-label="Turn left">&#8592;</button><button type="button" id="valley-right" aria-label="Turn right">&#8594;</button><button type="button" id="valley-in" aria-label="Zoom in">+</button><button type="button" id="valley-out" aria-label="Zoom out">&#8722;</button></span>
</div>
<p id="valley-status" class="hint" aria-live="polite">Loading the 3D model…</p>
<dl class="valley-facts">
${d.facts.map(([n, t]) => `<div><dt>${esc(n)}</dt><dd>${esc(t)}</dd></div>`).join('\n')}
</dl>
<h2>What it shows</h2>
${d.shows.map(p => `<p>${esc(p)}</p>`).join('\n')}
${forestSection(d, at, links)}
${incomeSection(d, at, links)}
${checksSection(d, links)}
<h2>What it does not show</h2>
<ul class="design-limits">
${d.limits.map(l => `<li>${esc(l)}</li>`).join('\n')}
<li>It shows connection on a map, which is not evidence that any species moves along these lines.</li>
</ul>
<p class="small">Sources: ${esc(d.sources)}</p>`;
}

/** The page on this site. Returns {meta, body} for the build. */
export function designPage(d) {
  checkDesign(d);
  return {
    meta: {title: `${d.title}: corridor design`, description: `${d.kind}. ${d.lede}`.slice(0, 300), path: `/designs/${d.slug}/`, nav: 'mapping', scripts: '/js/design.js'},
    body: `<main id="main" class="system-page mapping-page design-page">
<section class="page-head">
<p class="eyebrow"><a href="/designs/">Designs</a> · ${esc(d.kind)}</p>
<h1>${esc(d.title)}</h1>
<p class="design-status"><span class="chip">${esc(d.status)}</span> ${esc(standing(d))} ${esc(d.sharing)}</p>
<p class="lede">${esc(d.lede)}</p>
</section>
<section id="model" aria-label="The design as a 3D model">
${designCore(d, f => `/img/${f}`)}
</section>
<section class="band cta-band" id="next">
<h2>Want one for your landscape?</h2>
<p class="lede">Any biome, any ground. The first fit check is free.</p>
<div class="actions"><a class="button primary" href="/mapping/">The mapping service</a> <a class="button" href="/designs/">Other designs</a></div>
</section>
</main>
`,
  };
}

/** The list of designs on this site. */
export function designIndex(list) {
  return {
    meta: {title: 'Corridor designs we can show', description: 'Dendritic Forest Management corridor designs published on this site: examples built from public layers, and client designs shared with the client\'s written agreement.', path: '/designs/', nav: 'mapping', scripts: ''},
    body: `<main id="main" class="system-page mapping-page">
<section class="page-head">
<p class="eyebrow">Designs</p>
<h1>Corridor designs we can show</h1>
<p class="lede">Each design has a page of its own: the plan as a 3D model, its figures, and what it does not show. The same engine and the same rules drew every one, whatever the country.</p>
</section>
<section id="list">
<div class="cards two design-cards">
${list.map(d => `<article class="card"><a class="valley-thumb" href="/designs/${d.slug}/"><img src="/img/${esc(d.plan)}" width="${d.planSize[0]}" height="${d.planSize[1]}" loading="lazy" alt="${esc(d.alt)}"></a><p class="chip">${esc(d.status)}</p><h3><a href="/designs/${d.slug}/">${esc(d.title)}</a></h3><p>${esc(d.kind)}. ${esc(d.facts[0][0])} ${esc(d.facts[0][1])}.</p></article>`).join('\n')}
</div>
</section>
<section id="sharing">
<h2>Who sees a design</h2>
<div class="cards three">
<article class="card"><h3>Private by default</h3><p>A client's design is theirs. We send it as one file that opens in any browser and loads nothing from the internet, with the document and the data. It is not put on this site.</p></article>
<article class="card"><h3>Public only by written agreement</h3><p>A client's design gets a page here only after the client says so in writing. They can ask us to take it down at any time.</p></article>
<article class="card"><h3>Never on a public page</h3><p>Parcel lines, owners' names and anything a landowner gave us in confidence. A public page shows the landscape, not who owns it.</p></article>
</div>
<p class="small">The designs on this page today are Viridis examples built only from public layers. No client commissioned them and no landowner was asked for anything.</p>
</section>
</main>
`,
  };
}

const CSS = `:root{--ink:#1b2b24;--moss:#2f6b3a;--rule:#d9d6c8;--paper:#fbfaf5}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:17px/1.55 Georgia,'Times New Roman',serif}main{max-width:62rem;margin:0 auto;padding:1.5rem 1.25rem 4rem}h1,h2,.chip,dt,.valley-controls{font-family:system-ui,-apple-system,'Segoe UI',sans-serif}h1{font-size:2rem;line-height:1.15;margin:.3rem 0}h2{font-size:1.25rem;margin:2rem 0 .5rem}.eyebrow{font:600 .8rem system-ui,sans-serif;letter-spacing:.08em;text-transform:uppercase;color:var(--moss);margin:0}.chip{display:inline-block;border:1px solid var(--moss);color:var(--moss);padding:.1rem .5rem;font-size:.8rem;font-weight:700}.lede{font-size:1.1rem}.small,.hint{font-size:.9rem;color:#4b5a52}.valley-frame{position:relative;aspect-ratio:16/11;background:linear-gradient(#eef0e6,#f7f6f1);border:1px solid var(--rule);overflow:hidden;margin-top:1.25rem}.valley-frame img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}.valley-frame canvas{position:absolute;inset:0;width:100%;height:100%;display:block;cursor:grab;touch-action:none}[hidden]{display:none!important}.valley-controls{display:flex;flex-wrap:wrap;gap:.75rem 1.5rem;align-items:center;justify-content:space-between;padding:.6rem 0}.valley-buttons{display:flex;gap:.4rem}.valley-buttons button{font:inherit;font-size:1.1rem;line-height:1;width:2.4rem;height:2.4rem;border:1px solid var(--rule);background:var(--paper);color:var(--ink);cursor:pointer}.valley-facts{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:1.25rem;margin:1.25rem 0}.valley-facts dt{font-weight:800;font-size:1.9rem;color:var(--moss);line-height:1.1}.valley-facts dd{margin:.25rem 0 0;font-size:.95rem}.private{border:1px solid var(--rule);padding:.6rem .8rem;background:#fff}@media (max-width:820px){.valley-frame{aspect-ratio:4/5}.valley-facts{grid-template-columns:repeat(2,minmax(0,1fr))}}@media print{.valley-controls,.hint{display:none}}`;

/**
 * DS4: the same design as one file. `images` maps each image name to a data: address and `script`
 * is the viewer bundled to one classic-free module with no imports.
 */
export function designFile(d, {images, script, preparedFor = ''}) {
  checkDesign(d);
  for (const f of [d.heights, d.plan, d.ground, ...(d.forest ? [d.forest.image, d.forest.sectionImage, d.forest.rotationImage].filter(Boolean) : []), ...(d.income ? [d.income.image] : [])]) if (!/^data:image\/(png|jpeg);base64,/.test(images[f] ?? '')) throw new Error(`Design ${d.slug}: ${f} must be given as a data: address.`);
  if (/\bimport\s|\bfetch\(|https?:\/\//.test(script)) throw new Error('The bundled viewer must not import, fetch or name an address.');
  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>${esc(d.title)}: corridor design</title><style>${CSS}</style></head><body><main>
<p class="eyebrow">Dendritic Forest Management · ${esc(d.kind)}</p>
<h1>${esc(d.title)}</h1>
<p><span class="chip">${esc(d.status)}</span> ${esc(standing(d))}</p>
<p class="private small">${preparedFor ? `Prepared for ${esc(preparedFor)}. ` : ''}A private copy. This file holds the whole design and loads nothing from the internet: opening it tells no one. It is yours to keep and to pass on as you choose. Viridis publishes a design only with your written agreement.</p>
<p class="lede">${esc(d.lede)}</p>
${designCore(d, f => images[f], false)}
<p class="small">Viridis Conservation · justin@viridisconservation.com · the method is open source at dendriticforest.com</p>
</main><script type="module">${script.replace(/<\/script/gi, '<\\/script')}</script></body></html>
`;
}
