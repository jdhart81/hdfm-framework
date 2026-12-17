// Break-even calculator on /why/. Arithmetic only, on the visitor's own assumptions:
//   with a spine:  (1 - r) * (1 + f * g) + r * c        r retained share, f share of working ground in reach,
//   without:        1 - r * o                             g yield change there, c retained-ground income, o off-limits share
// It predicts nothing. Exported functions are tested in test/site.test.mjs.
export const net = ({r, o, f, g, c}) => ((1 - r) * (1 + f * g) + r * c) / (1 - r * o);
export const breakEvenIncome = ({r, o, f, g}) => (1 - r * o - (1 - r) * (1 + f * g)) / r;
export const breakEvenUplift = ({r, o, f, c}) => (f > 0 ? ((1 - r * o - r * c) / (1 - r) - 1) / f : Infinity);

if (typeof document !== 'undefined') {
  const $ = id => document.getElementById(id), SVG = 'http://www.w3.org/2000/svg';
  const el = (name, attrs, text) => { const n = document.createElementNS(SVG, name); for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v); if (text != null) n.textContent = text; return n; };
  const ids = ['retained', 'offlimits', 'reach', 'uplift', 'income'];
  const query = new URLSearchParams(location.search);
  for (const id of ['retained', 'reach']) { const v = Number(query.get(id)), input = $(`x-${id}`); if (query.has(id) && v >= +input.min && v <= +input.max) input.value = Math.round(v); }
  const pct = n => `${Math.round(n * 100)}%`;
  // Chart: x is retained-ground income (0 to 150%), y is yield change on reached ground (-20 to 60%).
  const X = c => 40 + (c / 1.5) * 265, Y = g => 190 - ((g + 0.2) / 0.8) * 175;

  function update() {
    const v = Object.fromEntries(ids.map(id => [id, +$(`x-${id}`).value / 100]));
    const a = {r: v.retained, o: v.offlimits, f: v.reach, g: v.uplift, c: v.income};
    for (const id of ids) $(`x-${id}-out`).textContent = `${id === 'uplift' && v[id] > 0 ? '+' : ''}${Math.round(v[id] * 100)}%`;
    const n = net(a), bi = breakEvenIncome(a), bu = breakEvenUplift(a);
    $('x-net').textContent = pct(n);
    $('x-net').className = n >= 0.995 ? 'ahead' : 'behind';
    $('x-reading').textContent = n >= 0.995
      ? `With these inputs the spine plan earns ${n >= 1.005 ? `${pct(n - 1)} more than` : 'the same as'} working every available hectare. Every input is yours; the open question is whether land like yours can deliver them.`
      : `With these inputs the spine plan earns ${pct(1 - n)} less than working every available hectare. The two figures below show what would close the gap.`;
    $('x-be-income').textContent = bi <= 0 ? 'None needed' : `${pct(bi)} of a working hectare`;
    $('x-be-uplift').textContent = !Number.isFinite(bu) ? 'No working ground is in reach' : bu <= 0 ? 'None needed' : `+${pct(bu)}`;
    const svg = $('x-chart'), title = svg.querySelector('title');
    svg.replaceChildren(title);
    svg.append(el('rect', {class: 'plot', x: 40, y: 15, width: 265, height: 175}));
    // Break-even line g(c), clipped to the plot; the region above it is where the spine plan is ahead.
    const pts = []; for (let c = 0; c <= 1.5001; c += 0.05) pts.push([c, breakEvenUplift({...a, c})]);
    const clamp = g => Math.max(-0.2, Math.min(0.6, g));
    if (a.f > 0) {
      svg.append(el('path', {class: 'ahead-area', d: `M${X(0)} ${Y(0.6)}` + pts.map(([c, g]) => `L${X(c).toFixed(1)} ${Y(clamp(g)).toFixed(1)}`).join('') + `L${X(1.5)} ${Y(0.6)}Z`}));
      svg.append(el('path', {class: 'line', d: 'M' + pts.map(([c, g]) => `${X(c).toFixed(1)} ${Y(clamp(g)).toFixed(1)}`).join('L')}));
    }
    svg.append(el('line', {class: 'zero', x1: 40, x2: 305, y1: Y(0), y2: Y(0)}));
    for (const c of [0, 0.5, 1, 1.5]) svg.append(el('text', {x: X(c), y: 204, 'text-anchor': 'middle'}, pct(c)));
    for (const g of [-0.2, 0, 0.2, 0.4, 0.6]) svg.append(el('text', {x: 34, y: Y(g) + 4, 'text-anchor': 'end'}, pct(g)));
    svg.append(el('text', {x: 172, y: 217, 'text-anchor': 'middle', class: 'axis'}, 'Retained-ground income'));
    svg.append(el('text', {x: 44, y: 11, class: 'axis'}, 'Yield change on reached ground'));
    svg.append(el('text', {x: 300, y: 30, 'text-anchor': 'end', class: 'region'}, 'spine plan ahead'));
    svg.append(el('circle', {class: 'you', cx: X(Math.min(a.c, 1.5)), cy: Y(clamp(a.g)), r: 6}));
  }
  for (const id of ids) $(`x-${id}`).addEventListener('input', update);
  update();
}
