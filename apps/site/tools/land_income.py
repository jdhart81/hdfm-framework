"""Land income: what a corridor acre left to grow old may earn from carbon, against a working acre's timber.

Usage: python3 tools/land_income.py designs/<slug>.json src/img/<slug>-income.png [--write]
       --write stores the results in the design's `income.results`, which the design page prints.

Invariants:
  LI1 every input is the place's own and names its source, or is marked an assumption or a forecast;
      a design with no `income` block, or an input with neither, is refused;
  LI2 all figures are per acre, in today's dollars, with no discounting and no inflation;
  LI3 carbon credits are counted on new growth only, never on the standing stock, and only the share
      that reaches the owner is counted;
  LI4 a programme payment is drawn solid only for the years its first contract covers;
  LI5 nothing here is an offer, a valuation or a forecast of income: the page that shows it says so.
"""
import json, sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NEED = ('sequestrationStart', 'sequestrationLate', 'decayYears', 'creditPrice', 'creditPriceForecast', 'ownerShare', 'programPerAcreYear', 'timberLow', 'timberMid', 'timberHigh')

def check_income(inc):
    """LI1. Raises ValueError with the reason."""
    if not inc: raise ValueError('the design has no income block: gather the place\'s own prices and growth first')
    ids = {s['id'] for s in inc.get('sources', [])}
    for k in NEED:
        v = inc.get('inputs', {}).get(k)
        if not v or not isinstance(v.get('value'), (int, float)): raise ValueError(f'input "{k}" is missing')
        if v.get('basis') not in ('measured', 'market', 'programme', 'derived', 'assumption', 'forecast'): raise ValueError(f'input "{k}" does not say what it rests on')
        if v['basis'] not in ('assumption',) and not (set(v.get('sources', [])) and set(v['sources']) <= ids): raise ValueError(f'input "{k}" names no listed source')
    if not (10 <= inc.get('horizonYears', 0) <= 150): raise ValueError('the horizon must be 10 to 150 years')
    return inc

def model(inc):
    """Yearly and running totals per acre (LI2, LI3). Returns a dict of numpy arrays keyed by line."""
    i = {k: v['value'] for k, v in inc['inputs'].items()}; n = inc['horizonYears']; t = np.arange(0, n+1)
    seq = i['sequestrationLate'] + (i['sequestrationStart'] - i['sequestrationLate'])*np.exp(-t/i['decayYears'])
    yrs = inc['inputs']['creditPriceForecast']['yearsFromNow']
    rising = np.where(t <= yrs, i['creditPrice'] + (i['creditPriceForecast'] - i['creditPrice'])*t/yrs, i['creditPriceForecast'])
    g = inc['inputs']['programPerAcreYear']['guaranteedYears']
    ann = {'creditsToday': seq*i['creditPrice']*i['ownerShare'], 'creditsRising': seq*rising*i['ownerShare'],
           'programme': np.where(t < g, i['programPerAcreYear'], 0.0), 'programmeRenewed': np.full(t.shape, float(i['programPerAcreYear'])),
           'timberLow': np.full(t.shape, float(i['timberLow'])), 'timberMid': np.full(t.shape, float(i['timberMid'])), 'timberHigh': np.full(t.shape, float(i['timberHigh']))}
    cum = {k: np.concatenate([[0], np.cumsum(v[:-1])]) for k, v in ann.items()}
    return t, seq, ann, cum

def results(inc):
    t, seq, ann, cum = model(inc); i = {k: v['value'] for k, v in inc['inputs'].items()}; n = inc['horizonYears']
    marks = [y for y in (10, 20, 40, 60, 100) if y <= n]
    return {'firstYear': {k: round(float(v[0]), 1) for k, v in ann.items()},
            'runningTotal': {str(y): {k: int(round(float(v[y]))) for k, v in cum.items()} for y in marks},
            'carbonTonnesOverHorizon': int(round(float(seq[:n].sum()))),
            'breakEvenCreditPrice': round(i['timberMid']/(i['sequestrationStart']*i['ownerShare']), 1)}

def draw(inc, out):
    check_income(inc); t, seq, ann, c = model(inc); n = inc['horizonYears']; i = {k: v['value'] for k, v in inc['inputs'].items()}; g = inc['inputs']['programPerAcreYear']['guaranteedYears']
    INK, MUTE, GRID = '#191919', '#666666', '#e6e6e6'; ORANGE, BLUE, AQUA = '#f47230', '#257de0', '#00b894'
    plt.rcParams.update({'text.parse_math': False, 'font.size': 10, 'font.family': 'DejaVu Sans', 'axes.edgecolor': '#bdbdbd', 'savefig.dpi': 170})
    fig, ax = plt.subplots(figsize=(10.6, 5.6)); fig.subplots_adjust(left=0.075, right=0.585, top=0.84, bottom=0.11)
    ax.fill_between(t, c['timberLow'], c['timberHigh'], color=ORANGE, alpha=0.13, lw=0); ax.plot(t, c['timberMid'], color=ORANGE, lw=2)
    ax.plot(t, c['creditsRising'], color=BLUE, lw=2, ls=(0, (5, 3))); ax.plot(t, c['creditsToday'], color=BLUE, lw=2)
    ax.plot(t[:g+1], c['programme'][:g+1], color=AQUA, lw=2); ax.plot(t[g:], c['programmeRenewed'][g:], color=AQUA, lw=2, ls=(0, (1.5, 2.5)))   # LI4
    ax.plot([g], [c['programme'][g]], 'o', ms=6, color=AQUA, mec='white', mew=1.5)
    top = max(c['timberHigh'][n], c['creditsRising'][n])*1.1
    ax.set_xlim(0, n); ax.set_ylim(0, top); ax.set_xlabel('Years from now', color=MUTE); ax.set_ylabel('Dollars received per acre, running total', color=MUTE)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'${v:,.0f}')); ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTE, length=0)
    def lab(y, head, sub, col, dy=0):
        ax.annotate(head, (n, y), (8, dy), textcoords='offset points', va='center', fontsize=9.5, color=INK, fontweight='bold'); ax.annotate(sub, (n, y), (8, dy-12), textcoords='offset points', va='center', fontsize=8.5, color=MUTE); ax.plot([n], [y], 'o', ms=5, color=col, clip_on=False, zorder=5)
    lab(c['timberHigh'][n], f"${c['timberHigh'][n]:,.0f}", f"timber on a productive, well-run acre (${i['timberHigh']:g} a year)", ORANGE)
    lab(c['creditsRising'][n], f"Carbon credits, price rising  ${c['creditsRising'][n]:,.0f}", f"if credits reach ${i['creditPriceForecast']:g} a tonne: a forecast, not a price", BLUE, dy=-4)
    lab(c['timberMid'][n], f"Timber, working acre  ${c['timberMid'][n]:,.0f}", f"average growth here, about ${i['timberMid']:g} a year", ORANGE, dy=4)
    lab(c['programmeRenewed'][n], f"Carbon programme, if renewed  ${c['programmeRenewed'][n]:,.0f}", f"${i['programPerAcreYear']*g:,.0f} an acre per {g}-year contract; only the first is sure", AQUA, dy=2)
    lab(c['creditsToday'][n], f"Carbon credits, today's price  ${c['creditsToday'][n]:,.0f}", f"${i['creditPrice']:g} a tonne on new growth, {i['ownerShare']:.0%} reaching the owner", BLUE, dy=-6)
    ax.annotate('first contract ends here', (g, c['programme'][g]), (10, -24), textcoords='offset points', ha='left', fontsize=8.5, color=MUTE)
    fig.text(0.075, 0.94, 'A corridor acre left to grow old against a working acre', fontsize=13.5, fontweight='bold', color=INK)
    fig.text(0.075, 0.895, f"Running total of income per acre over {n} years, {inc['place']}. Today's dollars, not discounted. Shaded: timber from ${i['timberLow']:g} to ${i['timberHigh']:g} a year.", fontsize=9, color=MUTE)
    fig.savefig(out); plt.close(fig)

if __name__ == '__main__':
    if len(sys.argv) not in (3, 4): sys.exit(__doc__)
    d = json.load(open(sys.argv[1]))
    try: inc = check_income(d.get('income')); draw(inc, sys.argv[2])
    except ValueError as e: sys.exit(f'Not drawn: {e}')
    r = results(inc); print(json.dumps(r, indent=1))
    if len(sys.argv) == 4 and sys.argv[3] == '--write':
        d['income']['results'] = r; open(sys.argv[1], 'w').write(json.dumps(d, indent=2, ensure_ascii=False) + '\n')
