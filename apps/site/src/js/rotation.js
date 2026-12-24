// A working woodlot on rotation around a spine, and the shelter a spine casts (/why/#rotation).
// Arithmetic on the visitor's own figures. It predicts nothing about any land.
// Invariants (tests in test/site.test.mjs):
//  RT1 area control: the working ground is cut in equal parts over the rotation, so each year
//      working hectares / rotation years are harvested, and the spine is never cut;
//  RT2 volume is the visitor's mean annual increment times the hectares that grow it; the only
//      effect a spine has on the working ground is the visitor's own figure for sheltered ground,
//      which starts at zero and can be negative;
//  RT3 shelter distances are multiples of tree height taken from the windbreak literature
//      (source 11): measurable to 30 heights downwind, strongest within about 10, and 2 to 5 upwind;
//  RT4 the share of working ground within a distance of the spine is read from the Mad River
//      plan's measured curve, never assumed.
export const SHELTER_H = Object.freeze({strong: 10, measurable: 30, upwind: [2, 5]});

// RT4: share of ground outside the corridor plan that lies within d metres of it, for the whole
// Mad River watershed draft (dfm-core 0.4.16, test widths), measured on a 10 m grid on
// 24 December 2026. Mean distance 176 m; none is farther than 1,150 m.
export const MAD_RIVER_REACH = Object.freeze([[0, 0], [50, 0.20], [100, 0.37], [150, 0.52], [200, 0.65], [250, 0.75], [300, 0.82], [400, 0.92], [500, 0.97], [600, 0.99], [750, 1], [1200, 1]]);

/** RT4: the measured share within `m` metres, read between the measured points. */
export function reachShare(m, curve = MAD_RIVER_REACH) {
  if (!(m > 0)) return 0;
  for (let i = 1; i < curve.length; i++) if (m <= curve[i][0]) { const [a, fa] = curve[i - 1], [b, fb] = curve[i]; return fa + ((m - a) / (b - a)) * (fb - fa); }
  return 1;
}

/** RT3: where a corridor of trees `heightM` tall slows the wind, in metres. */
export const shelterDistances = heightM => ({strongM: SHELTER_H.strong * heightM, measurableM: SHELTER_H.measurable * heightM, upwindM: SHELTER_H.upwind.map(k => k * heightM)});

/**
 * RT1, RT2: a year on a woodlot worked on rotation around a spine.
 * @param {{areaHa, retained, rotationYears, mai, sheltered?, growthChange?}} v retained and
 *   sheltered are shares (0 to 1); mai is cubic metres per hectare per year; growthChange is the
 *   visitor's own figure for the change in growth on sheltered working ground (0.05 is +5%).
 */
export function rotationYear({areaHa, retained, rotationYears, mai, sheltered = 0, growthChange = 0}) {
  const spineHa = areaHa * retained, workingHa = areaHa - spineHa;
  const cutHaPerYear = workingHa / rotationYears;
  const volumeAllWorked = areaHa * mai;
  const volumeWithSpine = workingHa * mai * (1 + sheltered * growthChange);
  // the growth change on sheltered ground at which the working ground alone matches working every hectare
  const breakEvenChange = sheltered > 0 && workingHa > 0 ? (areaHa / workingHa - 1) / sheltered : Infinity;
  return {spineHa, workingHa, cutHaPerYear, volumeAllWorked, volumeWithSpine, kept: volumeWithSpine / volumeAllWorked, breakEvenChange};
}

/** RT1: the age of each of `stands` equal stands in `year`, cut in turn; age 0 is the year it is cut. */
export function standAges(year, rotationYears, stands) {
  return Array.from({length: stands}, (_, i) => { const cut = Math.round((i * rotationYears) / stands); return (((year - cut) % rotationYears) + rotationYears) % rotationYears; });
}

if (typeof document !== 'undefined' && document.getElementById('rot-map')) {
  const $ = id => document.getElementById(id), SVG = 'http://www.w3.org/2000/svg';
  const el = (name, attrs = {}, text) => { const n = document.createElementNS(SVG, name); for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v); if (text != null) n.textContent = text; return n; };
  const num = (v, dp = 0) => v.toLocaleString('en-US', {maximumFractionDigits: dp, minimumFractionDigits: dp});
  const STANDS = 12;
  // twelve stands in a 4 by 3 block, with a trunk and one branch of spine between them
  const cells = []; for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++) cells.push([20 + c * 122 + (c >= 2 ? 34 : 0), 16 + r * 84 + (r >= 1 ? 30 : 0)]);
  const order = [0, 7, 9, 2, 4, 11, 1, 6, 8, 3, 5, 10]; // neighbours are not cut one after another
  const shade = (age, R) => { const t = Math.min(1, age / R), l = 88 - 46 * t, s = 30 + 14 * t; return `hsl(105 ${s}% ${l}%)`; };
  let timer = null;

  function read() {
    const v = {areaHa: +$('rot-area').value, retained: +$('rot-retained').value / 100, rotationYears: +$('rot-years').value, mai: +$('rot-mai').value, heightM: +$('rot-height').value, growthChange: +$('rot-growth').value / 100};
    v.sheltered = reachShare(shelterDistances(v.heightM).strongM);
    return v;
  }
  function drawMap(v, year) {
    const svg = $('rot-map'), title = svg.querySelector('title'); svg.replaceChildren(title);
    const ages = standAges(year, v.rotationYears, STANDS);
    order.forEach((cellIndex, stand) => {
      const [x, y] = cells[cellIndex], age = ages[stand];
      svg.append(el('rect', {x, y, width: 112, height: 76, rx: 2, fill: shade(age, v.rotationYears), class: age === 0 ? 'stand cut' : 'stand'}));
      svg.append(el('text', {x: x + 56, y: y + 42, class: 'age'}, age === 0 ? 'cut this year' : `${age} yr`));
    });
    svg.append(el('rect', {x: 264, y: 6, width: 26, height: 290, rx: 6, class: 'spine'}));
    svg.append(el('rect', {x: 10, y: 96, width: 524, height: 22, rx: 6, class: 'spine'}));
    svg.append(el('text', {x: 277, y: 310, class: 'spine-label'}, `Spine: never cut, now ${year} years older`));
  }
  function drawShelter(v) {
    const svg = $('rot-shelter'), title = svg.querySelector('title'); svg.replaceChildren(title);
    const d = shelterDistances(v.heightM), span = d.upwindM[1] + d.measurableM, X = m => 20 + ((m + d.upwindM[1]) / span) * 500, ground = 120, hpx = 30 + v.heightM;
    svg.append(el('rect', {x: X(-d.upwindM[1]), y: ground - 6, width: X(0) - X(-d.upwindM[1]), height: 6, class: 'zone upwind'}));
    svg.append(el('rect', {x: X(0), y: ground - 6, width: X(d.strongM) - X(0), height: 6, class: 'zone strong'}));
    svg.append(el('rect', {x: X(d.strongM), y: ground - 6, width: X(d.measurableM) - X(d.strongM), height: 6, class: 'zone weak'}));
    svg.append(el('line', {x1: 20, y1: ground, x2: 520, y2: ground, class: 'ground'}));
    for (const dx of [-9, 0, 9]) svg.append(el('path', {d: `M${X(0) + dx - 7} ${ground} L${X(0) + dx} ${ground - hpx} L${X(0) + dx + 7} ${ground}Z`, class: 'tree'}));
    svg.append(el('path', {d: `M24 ${ground - hpx + 8} H${X(0) - 26}`, class: 'wind'}));
    svg.append(el('path', {d: `M${X(0) + 22} ${ground - hpx - 4} C${X(d.strongM * 0.5)} ${ground - hpx - 10} ${X(d.strongM)} ${ground - 30} ${X(d.measurableM)} ${ground - 12}`, class: 'wind over'}));
    svg.append(el('text', {x: 26, y: ground - hpx - 2, class: 'label'}, 'Wind'));
    svg.append(el('text', {x: (X(0) + X(d.strongM)) / 2, y: ground + 16, class: 'label mid'}, `Strongest shelter: ${num(d.strongM)} m`));
    svg.append(el('text', {x: (X(d.strongM) + X(d.measurableM)) / 2, y: ground + 16, class: 'label mid'}, `Measurable to ${num(d.measurableM)} m`));
    svg.append(el('text', {x: X(-d.upwindM[1]) + 2, y: ground + 16, class: 'label'}, `${num(d.upwindM[0])} to ${num(d.upwindM[1])} m upwind`));
  }
  function update() {
    const v = read(), year = +$('rot-year').value, y = rotationYear(v), d = shelterDistances(v.heightM);
    $('rot-year').max = v.rotationYears; if (year > v.rotationYears) $('rot-year').value = v.rotationYears;
    for (const [id, text] of [['rot-area-out', `${num(v.areaHa)} ha`], ['rot-retained-out', `${Math.round(v.retained * 100)}%`], ['rot-years-out', `${v.rotationYears} years`], ['rot-mai-out', `${num(v.mai, 1)} m³ per ha a year`], ['rot-height-out', `${v.heightM} m`], ['rot-growth-out', `${v.growthChange > 0 ? '+' : ''}${Math.round(v.growthChange * 100)}%`], ['rot-year-out', `Year ${+$('rot-year').value}`]]) $(id).textContent = text;
    drawMap(v, +$('rot-year').value); drawShelter(v);
    $('rot-working').textContent = `${num(y.workingHa)} ha stay in production and ${num(y.spineHa)} ha stand as the spine. On a ${v.rotationYears}-year rotation that is ${num(y.cutHaPerYear, 1)} ha harvested every year, year after year. The picture shows it as twelve stands, one cut every ${num(v.rotationYears / STANDS, v.rotationYears % STANDS ? 1 : 0)} years.`;
    $('rot-volume').textContent = `${num(y.volumeWithSpine)} m³ a year from the working ground, against ${num(y.volumeAllWorked)} m³ if every hectare were worked: ${Math.round(y.kept * 100)}% of it.`;
    $('rot-sheltered').textContent = `Trees ${v.heightM} m tall cast their strongest shelter for about ${num(d.strongM)} m. In the Mad River plan about ${Math.round(v.sheltered * 100)}% of the working ground lies within ${num(d.strongM)} m of the spine.`;
    $('rot-breakeven').textContent = !Number.isFinite(y.breakEvenChange) ? 'No working ground is within that distance.'
      : `For timber alone to match working every hectare, growth on that sheltered ground would have to rise by ${Math.round(y.breakEvenChange * 100)}%. That is more than shelter is likely to give, which is why the carbon and the ground you could not harvest anyway matter.`;
  }
  for (const id of ['rot-area', 'rot-retained', 'rot-years', 'rot-mai', 'rot-height', 'rot-growth', 'rot-year']) $(id).addEventListener('input', update);
  $('rot-play').addEventListener('click', () => {
    if (timer) { clearInterval(timer); timer = null; $('rot-play').textContent = 'Play the rotation'; return; }
    $('rot-play').textContent = 'Pause';
    timer = setInterval(() => { const s = $('rot-year'); s.value = +s.value >= +s.max ? 0 : +s.value + 1; update(); }, 350);
  });
  update();
}
