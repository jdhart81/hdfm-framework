"""Ground view: draw one streamside in three states from a design's researched forest block.

Usage: python3 tools/ground_view.py designs/<slug>.json src/img/<slug>-forest.png [src/img/<slug>-section.png [src/img/<slug>-rotation.png]]

Invariants:
  GV1 nothing is drawn unless the design carries a `forest` block that passes the same checks as
      scripts/design-page.mjs rule DS5: a named bioregion, at least a recorded past state, a
      present state and a future state, each with shares that sum to 100 and a source id that
      exists in `forest.sources`; a future state must be marked `basis: "scenario"`.
  GV2 trees are drawn in proportion to the shares given, and the shares are printed under each
      panel, so the picture never claims more than the numbers do.
  GV5 the background is the place's own: the far ridge lines are read from the design's elevation data
      (`forest.scenery`), and each kind of tree is drawn in the form this file holds for it; a kind
      with no form, or a design with no scenery, is refused, never given another place's look.
  GV4 every added detail (light, ferns, moss, stones, far trees, ridges) is scenery: none of it is
      placed from data, and none shows an animal or a named species that the research did not give.
  GV3 tree sizes, dead trees and logs are drawn by rule for "mature" and "old" stands; they are
      not measurements, and the caption on the page must say so.
The research that fills the block is described in docs/FOREST_TRAJECTORY.md.
"""
import json, sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Ellipse, Rectangle, FancyBboxPatch, Circle
from matplotlib.colors import to_rgb, LinearSegmentedColormap
INK = '#1b2b24'; MOSS = '#2f6b3a'
YOUNG = ('#8fc46a', '#74ad52', '#a9d684'); BARK = '#5b4636'; BARKL = '#7a6350'; DEAD = '#8c8478'; HAZE = '#dfe8e6'

def mixc(c, other, t):
    a, b = np.array(to_rgb(c)), np.array(to_rgb(other)); return tuple(a*(1-t)+b*t)
def dark(c, t=0.25): return mixc(c, '#10201a', t)
def light(c, t=0.25): return mixc(c, '#f4f2c8', t)

def ground(x):
    """Ground height in metres: a gentle fall to the stream at 0, with small hummocks."""
    x = np.asarray(x, float)
    return 0.9*(1-np.exp(-np.abs(x)/18.0)) + 0.004*np.abs(x) - 1.1*np.exp(-(x/2.6)**2) + 0.10*np.sin(x*0.41)*np.cos(x*0.13)

def trunk(ax, x, h, d, z, col=BARK, top=0.25, fade=0, rng=None, marks='bark'):
    g = float(ground(x)); w = d/2; c = mixc(col, HAZE, fade)
    flare = [(x-w*1.45, g-0.05), (x-w, g+0.9), (x-w*top, g+h), (x+w*top, g+h), (x+w, g+0.9), (x+w*1.45, g-0.05)]
    ax.add_patch(Polygon(flare, closed=True, fc=c, ec='none', zorder=z))
    ax.add_patch(Polygon([(x+w*0.15, g), (x+w*1.4, g-0.05), (x+w, g+0.9), (x+w*top, g+h), (x+w*top*0.2, g+h)], closed=True, fc=mixc(dark(col, 0.3), HAZE, fade), ec='none', alpha=0.55, zorder=z+0.01))
    if rng is not None and fade < 0.2 and d > 0.25:
        n = int(h*1.2)
        for _ in range(n):
            y = g + rng.uniform(0.3, h*0.95); t = (y-g)/h; ww = w*(1-(1-top)*t); xx = x + rng.uniform(-ww*0.8, ww*0.5)
            if marks == 'birch': ax.plot([xx, xx+ww*0.5], [y, y], color='#4a4038', lw=0.35, alpha=0.8, zorder=z+0.02)
            elif marks == 'smooth': continue
            else: ax.plot([xx, xx+rng.uniform(-0.03, 0.03)], [y, y+rng.uniform(0.25, 0.6)], color=dark(col, 0.45), lw=0.3, alpha=0.6, zorder=z+0.02)

def crown(ax, cx, cy, rx, ry, pal, rng, z, fade=0, n=9):
    """A broadleaf crown: shadowed masses low and right, lit masses high and left."""
    base, shade, lit = (mixc(c, HAZE, fade) for c in (pal[0], dark(pal[1], 0.28), light(pal[2], 0.22)))
    for k in range(n):
        a = rng.uniform(0, 2*np.pi); r = rng.uniform(0, 0.75); ex = cx + np.cos(a)*r*rx; ey = cy + np.sin(a)*r*ry*0.9
        ax.add_patch(Ellipse((ex+rx*0.10, ey-ry*0.14), rx*rng.uniform(0.7, 1.0), ry*rng.uniform(0.55, 0.8), fc=shade, ec='none', zorder=z))
    for k in range(n+2):
        a = rng.uniform(0, 2*np.pi); r = rng.uniform(0, 0.8); ex = cx + np.cos(a)*r*rx; ey = cy + np.sin(a)*r*ry
        ax.add_patch(Ellipse((ex, ey), rx*rng.uniform(0.55, 0.9), ry*rng.uniform(0.45, 0.7), fc=base if rng.random() < 0.6 else mixc(pal[1], HAZE, fade), ec='none', zorder=z+0.02))
    for k in range(max(3, n//2)):
        a = rng.uniform(1.6, 3.4); r = rng.uniform(0.2, 0.75); ex = cx + np.cos(a)*r*rx; ey = cy + abs(np.sin(a))*r*ry + ry*0.15
        ax.add_patch(Ellipse((ex, ey), rx*rng.uniform(0.3, 0.5), ry*rng.uniform(0.22, 0.36), fc=lit, ec='none', alpha=0.9, zorder=z+0.04))

def hardwood(ax, x, h, d, rng, z, pal, bark=BARK, fade=0, marks='bark'):
    g = float(ground(x)); cb = h*rng.uniform(0.42, 0.56); cw = h*rng.uniform(0.17, 0.24)
    trunk(ax, x, cb + (h-cb)*0.5, d, z, col=bark, fade=fade, rng=rng, marks=marks)
    bc = mixc(bark, HAZE, fade)
    for s in (-1, 1):                                   # two or three limbs into the crown
        for k in range(rng.integers(1, 3)):
            y0 = g + cb*rng.uniform(0.9, 1.15); L = cw*rng.uniform(0.45, 0.8)
            ax.plot([x, x+s*L*0.5, x+s*L], [y0, y0+L*0.45, y0+L*1.0], color=bc, lw=max(0.35, d*0.8), solid_capstyle='round', zorder=z+0.005)
    for k in range(3 if h > 26 else 2):                 # the crown in two or three stacked masses
        t = (k+0.5)/3; crown(ax, x + rng.normal(0, cw*0.25), g + cb + (h-cb)*(0.25+0.62*t), cw*(1.15-0.35*t), (h-cb)*0.30, pal, rng, z+0.1+k*0.01, fade, n=int(6+h/6))

def conifer(ax, x, h, d, rng, z, pal, sp, fade=0):
    g = float(ground(x)); trunk(ax, x, h*0.97, d, z, top=0.08, fade=fade, rng=rng)
    cb = h*rng.uniform(0.22, 0.35)*(1.6 if sp == 'pine' else 1); n = int(6+h/3.2)
    w0 = h*rng.uniform(0.14, 0.19)*{'hemlock': 1.25, 'pine': 1.2}.get(sp, 0.85); droop = {'hemlock': 0.30, 'spruce': 0.22}.get(sp, 0.12)
    for k in range(n):
        y0 = g + cb + (h-cb)*k/n; y1 = min(g + cb + (h-cb)*(k+2.0)/n, g+h); w = w0*(1-k/n)**0.75 + 0.25; dy = droop*(h-cb)/n*3
        jl, jr = rng.uniform(0.85, 1.1), rng.uniform(0.85, 1.1)
        if sp == 'pine' and k % 2: continue             # white pine carries open, plate-like tiers
        tier = [(x-w*jl, y0-dy), (x-w*0.45, y0+dy*0.2), (x, y0), (x+w*0.45, y0+dy*0.2), (x+w*jr, y0-dy), (x, y1)]
        ax.add_patch(Polygon(tier, closed=True, fc=mixc(pal[k % 3], HAZE, fade), ec='none', zorder=z+0.1+k*0.001))
        ax.add_patch(Polygon([(x, y0), (x+w*0.45, y0+dy*0.2), (x+w*jr, y0-dy), (x, y1)], closed=True, fc=mixc(dark(pal[1], 0.3), HAZE, fade), ec='none', alpha=0.55, zorder=z+0.1+k*0.001+0.0005))
        ax.add_patch(Polygon([(x-w*jl, y0-dy), (x-w*0.55, y0+dy*0.1), (x-w*0.2, y0+(y1-y0)*0.55)], closed=True, fc=mixc(light(pal[2], 0.25), HAZE, fade), ec='none', alpha=0.6, zorder=z+0.1+k*0.001+0.0007))

def snag(ax, x, h, d, rng, z):
    g = float(ground(x)); trunk(ax, x, h, d, z, col=DEAD, top=0.55, rng=rng)
    ax.add_patch(Polygon([(x-d*0.28, g+h), (x-d*0.1, g+h+0.9), (x+d*0.05, g+h+0.2), (x+d*0.2, g+h+0.6), (x+d*0.28, g+h)], closed=True, fc=DEAD, ec='none', zorder=z))   # broken top
    for k in range(3):
        y = g + h*rng.uniform(0.45, 0.9); s = rng.choice([-1, 1]); L = rng.uniform(1.2, 3)
        ax.plot([x, x+s*L], [y, y+L*0.5], color=DEAD, lw=1.1, zorder=z, solid_capstyle='round')
    for k in range(2): ax.add_patch(Ellipse((x+rng.uniform(-d/6, d/6), g+h*rng.uniform(0.5, 0.8)), 0.30, 0.42, fc='#2b2520', ec='none', zorder=z+0.05))   # cavities
    for k in range(rng.integers(2, 5)):                 # bracket fungi
        y = g + rng.uniform(1.0, h*0.5); s = rng.choice([-1, 1])
        ax.add_patch(Ellipse((x+s*d*0.42, y), 0.55, 0.16, fc='#d9c7a0', ec='#8a7350', lw=0.2, zorder=z+0.06))

def log(ax, x, L, d, z, rng=None, col=BARKL):
    g = float(ground(x+L/2))
    ax.add_patch(FancyBboxPatch((x, g-0.08), L, d, boxstyle=f'round,pad=0,rounding_size={d/2}', fc=col, ec='none', zorder=z))
    ax.add_patch(FancyBboxPatch((x, g-0.08), L, d*0.42, boxstyle=f'round,pad=0,rounding_size={d*0.2}', fc=dark(col, 0.35), ec='none', alpha=0.6, zorder=z+0.004))
    ax.add_patch(Ellipse((x+L, g-0.08+d/2), d*0.5, d, fc='#b89a73', ec=dark(col, 0.3), lw=0.3, zorder=z+0.006))        # the cut or broken end
    r = rng if rng is not None else np.random.default_rng(int(abs(x)*10))
    for k in range(int(L*1.2)):                         # moss cushions along the top
        mx = x + r.uniform(0.1, L*0.95); ax.add_patch(Ellipse((mx, g-0.08+d*0.98), r.uniform(0.5, 1.3), d*r.uniform(0.25, 0.5), fc=('#6f9c4c', '#86b25c', '#5a8a41')[k % 3], ec='none', zorder=z+0.01))
    for k in range(2): sapling(ax, x + r.uniform(0.3, L*0.9), r.uniform(0.5, 1.4), r, z+0.02, con=True, base=g-0.08+d)   # a nurse log

def sapling(ax, x, h, rng, z, con=False, base=None):
    g = float(ground(x)) if base is None else base; ax.plot([x, x], [g, g+h], color=BARK, lw=0.5, zorder=z)
    if con:
        for k in range(3): ax.add_patch(Polygon([(x-h*(.24-.06*k), g+h*(.18+.24*k)), (x+h*(.24-.06*k), g+h*(.18+.24*k)), (x, g+h*min(1, .62+.24*k))], closed=True, fc=('#3f7550', '#336544', '#4c8560')[k], ec='none', zorder=z))
    else:
        c = YOUNG[rng.integers(3)]
        ax.add_patch(Ellipse((x+h*0.05, g+h*0.70), h*0.55, h*0.55, fc=dark(c, 0.18), ec='none', zorder=z)); ax.add_patch(Ellipse((x-h*0.04, g+h*0.76), h*0.42, h*0.42, fc=c, ec='none', zorder=z+0.001))

def fern(ax, x, rng, z, s=1.0):
    g = float(ground(x)); c = ('#5f9a4a', '#77b35a', '#4d8a3c')[rng.integers(3)]
    for a in np.linspace(-1.1, 1.1, 5):
        L = s*rng.uniform(0.5, 0.95); t = np.linspace(0, 1, 6); ax.plot(x + np.sin(a)*L*t, g + np.cos(a)*L*t - 0.35*L*t**2*abs(np.sin(a)), color=c, lw=0.9, solid_capstyle='round', zorder=z)

def person(ax, x, z=60):
    g = float(ground(x)); c = '#c2452d'
    ax.plot([x-0.18, x], [g, g+0.85], color=INK, lw=1.3, zorder=z); ax.plot([x+0.18, x], [g, g+0.85], color=INK, lw=1.3, zorder=z)
    ax.plot([x, x], [g+0.85, g+1.5], color=c, lw=2.4, zorder=z, solid_capstyle='round'); ax.add_patch(Circle((x, g+1.66), 0.14, fc='#e8c9a8', ec=INK, lw=.3, zorder=z))

def scene(ax, x0, x1, top, rng, stream=True, floor='litter', scenery=None):
    """Sky, the place's own far ridges (GV5), soil and stream. GV4: scenery only."""
    xs = np.linspace(x0, x1, 900); gy = ground(xs)
    ax.imshow(np.linspace(0, 1, 96)[:, None], extent=(x0, x1, -3.4, top), cmap=LinearSegmentedColormap.from_list('sky', ['#f6f1df', '#e9efe6', '#cfe0ea']), aspect='auto', zorder=0, origin='lower')
    ax.add_patch(Circle((x0+(x1-x0)*0.22, top*0.80), top*0.20, fc='#fff7d6', ec='none', alpha=0.35, zorder=0.1)); ax.add_patch(Circle((x0+(x1-x0)*0.22, top*0.80), top*0.09, fc='#fffbe8', ec='none', alpha=0.6, zorder=0.11))
    if scenery:                                         # GV5: the skyline and shoulder of the design's own ground
        lo, hi = scenery['low'], scenery['high']; span = max(hi-lo, 1.0)
        relief = min(1.0, span/900.0)                   # low country stays low: a prairie horizon is not drawn as mountains
        for k, (key, col, base, amp) in enumerate((('skyline', '#c3d3cf', 0.20, 0.36), ('shoulder', '#a9c0b5', 0.14, 0.30))):
            prof = np.asarray(scenery[key], float); px = np.linspace(x0, x1, len(prof))
            ry = top*(base + amp*relief*(np.interp(xs, px, prof)-lo)/span)
            ax.fill_between(xs, ry, gy, color=col, lw=0, zorder=0.2+k*0.1)
    for band, (dy, col) in enumerate(((0.0, '#3f5a2f'), (0.28, '#5a4630'), (0.95, '#6f5a42'), (2.0, '#85705a'))):   # litter, topsoil, subsoil, till
        ax.fill_between(xs, gy-dy, -3.4, color=col, lw=0, zorder=40+band*0.1)
    for k in range(int((x1-x0)*0.7)):                   # stones in the till
        sx = rng.uniform(x0, x1); sy = float(ground(sx)) - rng.uniform(1.1, 2.9); r = rng.uniform(0.12, 0.4)
        ax.add_patch(Ellipse((sx, sy), r*2.2, r*1.3, angle=rng.uniform(-20, 20), fc='#a59a8a', ec='none', alpha=0.8, zorder=40.5))
    if stream:
        m = np.abs(xs) < 3.4; wl = -0.42
        ax.fill_between(xs[m], np.minimum(gy[m], wl), wl, where=gy[m] < wl, color='#5b9bc4', lw=0, zorder=42)
        ax.fill_between(xs[m], np.minimum(gy[m], wl), wl-0.12, where=gy[m] < wl-0.12, color='#3f7fab', lw=0, zorder=42.1)
        for sx, r in ((-1.9, 0.42), (1.5, 0.55), (0.2, 0.3)): ax.add_patch(Ellipse((sx, wl-0.02), r*2, r*1.1, fc='#8f8a80', ec='#6d685f', lw=0.3, zorder=42.3))
        for sx in (-1.1, 0.7, 2.2): ax.plot([sx-0.3, sx+0.3], [wl+0.01, wl+0.01], color='white', lw=0.5, alpha=0.8, zorder=42.4)
    for k in range(int((x1-x0)*(1.4 if floor == 'litter' else 3.0))):                            # ground cover
        gx = rng.uniform(x0, x1)
        if abs(gx) < 3: continue
        g = float(ground(gx)); ax.plot([gx, gx+rng.uniform(-0.12, 0.12)], [g, g+rng.uniform(0.12, 0.4)], color=('#6c9a48', '#88b35c', '#517f38')[k % 3], lw=0.5, zorder=41)
    ax.set_xlim(x0, x1); ax.set_ylim(-3.4, top); ax.set_aspect('equal'); ax.axis('off')

def shafts(ax, x0, x1, top, rng, n=3):
    """Light falling through canopy gaps."""
    for k in range(n):
        x = rng.uniform(x0+6, x1-6); w = rng.uniform(1.5, 3.5); lean = rng.uniform(4, 8)
        ax.add_patch(Polygon([(x-lean, top), (x-lean+w, top), (x+w*1.8, float(ground(x))), (x, float(ground(x)))], closed=True, fc='#fff6c9', ec='none', alpha=0.13, zorder=33))

LOOK = {  # kind, crown colours, trunk colour, bar colour
 'beech':  ('hard', ('#7fa35a', '#6a8f49', '#93b56c'), '#8d8f8a', '#6a8f49'),
 'maple':  ('hard', ('#5f9a4a', '#4a8139', '#7bb35f'), BARK, '#4a8139'),
 'birch':  ('hard', ('#a9c45a', '#93b048', '#bcd473'), '#c9b98a', '#93b048'),
 'oak':    ('hard', ('#55783a', '#46662f', '#668a48'), '#4a3a2c', '#46662f'),
 'other':  ('hard', ('#8fc46a', '#74ad52', '#a9d684'), BARK, '#a9a9a0'),
 'spruce': ('con', ('#244d33', '#1c3f29', '#2f5f3f'), BARK, '#1c3f29'),
 'fir':    ('con', ('#3f7550', '#336544', '#4c8560'), BARK, '#4c8560'),
 'hemlock':('con', ('#3d6b56', '#2f5a47', '#4b7c66'), BARK, '#2f5a47'),
 'pine':   ('con', ('#4f7f4a', '#41703d', '#5d9058'), BARK, '#5d9058'),
}
ORDER = ['beech', 'maple', 'birch', 'oak', 'other', 'pine', 'hemlock', 'spruce', 'fir']
NAME = {'beech': 'Beech', 'maple': 'Maples', 'birch': 'Birches', 'oak': 'Oaks', 'other': 'Other', 'pine': 'White pine', 'hemlock': 'Hemlock', 'spruce': 'Spruces', 'fir': 'Fir'}

def check_forest(f):
    """GV1. Raises ValueError with the reason."""
    sc = (f or {}).get('scenery') or {}
    if f and not (isinstance(sc.get('skyline'), list) and len(sc['skyline']) >= 12 and len(sc.get('shoulder', [])) == len(sc['skyline']) and sc.get('high', 0) > sc.get('low', 0) and str(sc.get('view', '')).strip()): raise ValueError('the design has no scenery read from its own elevation data (forest.scenery): the background is never borrowed from another place')
    if not f or not str(f.get('bioregion', '')).strip(): raise ValueError('the design has no forest block with a named bioregion: do the research first (docs/FOREST_TRAJECTORY.md)')
    ids = {s['id'] for s in f.get('sources', [])}
    bases = [s.get('basis') for s in f.get('states', [])]
    if bases[:1] != ['record'] or 'inventory' not in bases or bases[-1:] != ['scenario']: raise ValueError('states must run: a recorded past, the present inventory, a future scenario')
    for s in f['states']:
        if abs(sum(s['mix'].values()) - 100) > 0.6: raise ValueError(f"{s['key']}: shares must sum to 100")
        if any(k not in LOOK for k in s['mix']): raise ValueError(f"{s['key']}: unknown kind of tree for this drawing")
        if not set(s.get('sources', [])) <= ids or not s.get('sources'): raise ValueError(f"{s['key']}: every state names its sources")
        if s['structure'] not in ('mature', 'old'): raise ValueError(f"{s['key']}: structure is mature or old")
    return f

def tree(ax, sp, x, h, d, rng, z, fade):
    kind, pal, bark, _ = LOOK[sp]
    if kind == 'con': conifer(ax, x, h*(1.1 if sp == 'pine' else 1), d*0.9, rng, z, pal, sp, fade)
    else: hardwood(ax, x, h, d, rng, z, pal, bark, fade, marks={'birch': 'birch', 'beech': 'smooth'}.get(sp, 'bark'))

def stand2(ax, xa, xb, kind, mix, rng, stream_at=0.0, extras=True, grow=1.0, top=41):
    """GV2: species drawn in proportion to `mix`. Structure by rule (GV3): young, pole, mature or old."""
    sp, hr, dr = {'young': (2.2, (5, 9), (0.08, 0.14)), 'pole': (2.9, (14, 18), (0.16, 0.24)), 'mature': (4.2, (21, 25), (0.3, 0.42)), 'old': (6.6, (20, 36), (0.5, 1.15))}[kind]
    hr = (hr[0]*grow, hr[1]*grow); dr = (dr[0]*grow, dr[1]*grow)
    names = list(mix); p = np.array([mix[k] for k in names], float); p /= p.sum()
    for layer, fade, scale in ((-1, 0.62, 0.8), (0, 0.30, 0.93), (1, 0.0, 1.0)):     # far, middle and near ranks
        x = xa + rng.uniform(0, sp)
        while x < xb:
            if abs(x-stream_at) < 2.6: x += 1.5; continue
            h = rng.uniform(*hr)*scale; d = (dr[0]+(dr[1]-dr[0])*((h/scale-hr[0])/(hr[1]-hr[0]))**1.5)*scale
            if kind == 'old' and rng.random() < 0.3: h = rng.uniform(31, 38)*scale; d = rng.uniform(0.95, 1.35)*scale
            z = 10 + (layer+1)*8 + rng.uniform(0, 6)
            if kind == 'old' and layer == 1 and rng.random() < 0.10: snag(ax, x, h*rng.uniform(0.35, 0.7), d, rng, z)
            else: tree(ax, names[rng.choice(len(names), p=p)], x, h, d, rng, z, fade)
            x += sp*rng.uniform(0.6, 1.5)*(1.9 if layer < 1 else 1)
    if not extras: return
    if kind == 'old':
        shafts(ax, xa, xb, top, rng)
        for k in range(int((xb-xa)/9)):
            x = rng.uniform(xa, xb-6)
            if abs(x+3-stream_at) >= 7: log(ax, x, rng.uniform(4, 9), rng.uniform(0.45, 0.85), 38, rng)
        for x in np.arange(xa+1, xb, 2.2):
            if abs(x-stream_at) > 3: sapling(ax, x+rng.normal(0, .6), rng.uniform(0.8, 6), rng, 36+rng.uniform(0, 3), con=rng.random() < .35)
        for x in np.arange(xa+0.7, xb, 1.6):
            if abs(x-stream_at) > 2.8 and rng.random() < 0.8: fern(ax, x+rng.normal(0, .4), rng, 39.5, s=rng.uniform(0.8, 1.4))
        if xa < stream_at < xb: log(ax, stream_at-5.5, 10.5, 0.8, 43, rng, col='#6e5a48')
    elif kind == 'mature':
        for x in np.arange(xa+2, xb, 6.5):
            if abs(x-stream_at) > 3: sapling(ax, x+rng.normal(0, 1), rng.uniform(0.6, 1.8), rng, 36, con=rng.random() < .3)
        for x in np.arange(xa+1.5, xb, 5.0):
            if abs(x-stream_at) > 2.8: fern(ax, x+rng.normal(0, .8), rng, 39.5, s=0.7)

def stage(age):
    """GV3: the drawing rule for a working stand of a given age. Returns (kind, growth factor, words)."""
    if age < 5: return 'cut', 1.0, 'just harvested' if age == 0 else f'{age} years: seedlings'
    if age < 15: return 'young', 0.75 + 0.05*(age-5), f'{age} years: young growth'
    if age < 35: return 'pole', 0.80 + 0.02*(age-15), f'{age} years: growing'
    return 'mature', min(1.0, 0.88 + 0.006*(age-35)), f'{age} years: nearly ready' if age >= 50 else f'{age} years: maturing'

def cutover(ax, xa, xb, rng, road_side=1):
    """A stand just harvested: stumps, tops left on the ground, seedlings, and logs stacked at the edge."""
    for x in np.arange(xa+2, xb-1, 4.2):
        xx = x + rng.normal(0, .6); g = float(ground(xx)); w = rng.uniform(0.35, 0.6)
        ax.add_patch(Rectangle((xx-w/2, g-0.02), w, rng.uniform(0.3, 0.5), fc=BARKL, ec='none', zorder=37)); ax.add_patch(Ellipse((xx, g+0.42), w, 0.12, fc='#c9ad84', ec='none', zorder=37.1))
    for x in np.arange(xa+1, xb, 2.6):                  # tops and branches left to rot
        xx = x + rng.normal(0, .8); g = float(ground(xx))
        for k in range(3): ax.plot([xx, xx+rng.uniform(-1.4, 1.4)], [g+0.05, g+rng.uniform(0.15, 0.6)], color='#8a7355', lw=0.5, zorder=36.5)
    for x in np.arange(xa+0.8, xb, 1.3): sapling(ax, x+rng.normal(0, .3), rng.uniform(0.3, 1.3), rng, 36.8, con=rng.random() < .15)
    px = (xb-9) if road_side > 0 else (xa+3); g = float(ground(px+3))
    for row, n in enumerate((6, 5, 4)):                 # the log deck
        for k in range(n): ax.add_patch(Circle((px + 0.5*row + k*1.0, g + 0.5 + row*0.86), 0.5, fc='#b89a73', ec='#7a6350', lw=0.4, zorder=38+row*0.01))

def draw_rotation(forest, out, width_m=115, rotation=60, years=(0, 20, 40, 60)):
    """The same cross-section through one rotation: two working stands cut half a rotation apart,
    either side of a corridor that is never cut. Working stands carry today's shares (GV2)."""
    check_forest(forest); now = next(s for s in forest['states'] if s['basis'] == 'inventory')['mix']; nxt = forest['states'][-1]['mix']
    half = width_m/2; x0, x1, top = -140, 140, 46
    plt.rcParams.update({'font.size': 9, 'savefig.dpi': 220})
    fig = plt.figure(figsize=(11, 2.25*len(years)))
    for i, yr in enumerate(years):
        rng = np.random.default_rng(100); ax = fig.add_axes([0.07, 1-(i+1)/len(years)+0.004, 0.925, 1/len(years)-0.012]); scene(ax, x0, x1, top, rng, floor='grass', scenery=forest['scenery'])
        ages = (yr % rotation, (yr + rotation//2) % rotation)
        for (xa, xb), age, side in (((x0, -half-1), ages[0], -1), ((half+1, x1), ages[1], 1)):
            kind, grow, words = stage(age); rng = np.random.default_rng(1000 + age*2 + (side > 0))   # one look per stand and age
            if kind == 'cut': cutover(ax, xa, xb, rng, road_side=-side)
            else: stand2(ax, xa, xb, kind, now, rng, grow=grow, top=top)
            ax.plot([xa+1, xb-1], [top-4.4, top-4.4], color=INK, lw=.8, zorder=70)
            ax.text((xa+xb)/2, top-4.0, f"Stand {'A' if side < 0 else 'B'}, {words}", ha='center', va='bottom', fontsize=7.4, color=INK, zorder=75)
        stand2(ax, -half+1, half-1, 'old', nxt, np.random.default_rng(7), top=top)   # the corridor is the same old forest in every row
        ax.plot([-half+1, half-1], [top-4.4, top-4.4], color=MOSS, lw=1.6, zorder=70)
        ax.text(0, top-4.0, 'Old-growth corridor, never cut' + ('' if yr == 0 else f': {yr} years older'), ha='center', va='bottom', fontsize=7.4, color=MOSS, fontweight='bold', zorder=75)
        person(ax, -half-3)
        fig.text(0.005, 1-(i+0.5)/len(years), f'Year {yr}', fontsize=11, fontweight='bold', color=INK, va='center')
        if i == 0:
            ax.annotate('', (half+6, top-13), (x1-6, top-13), arrowprops=dict(arrowstyle='-|>', color='#4a6a8a', lw=1.2), zorder=76)
            ax.text((half+x1)/2+3, top-12.3, 'wind', ha='center', va='bottom', fontsize=7, color='#4a6a8a', zorder=76)
            ax.annotate('in the lee of the corridor', (-half-4, 9), (-half-48, 17), fontsize=7, color='#4a6a8a', zorder=76, arrowprops=dict(arrowstyle='-', color='#4a6a8a', lw=.6))
        if i == len(years)-1: ax.plot([x0+5, x0+55], [-2.7, -2.7], color='white', lw=1.4, zorder=80); ax.text(x0+30, -2.55, '50 m', color='white', fontsize=6.5, ha='center', va='bottom', zorder=80)
    fig.savefig(out, bbox_inches='tight', pad_inches=0.04); plt.close(fig)

def bars(bx, mix, note=None):
    bx.axis('off'); bx.set_xlim(0, 100); rows = [k for k in ORDER if mix.get(k, 0) > 0]; bx.set_ylim(len(ORDER)-0.3, -0.6)
    for r, k in enumerate(rows):
        v = mix[k]; bx.barh(r, v*1.6, height=0.62, left=34, color=LOOK[k][3], hatch='///' if LOOK[k][0] == 'con' else None, edgecolor='white', lw=0.3)
        bx.text(32, r, NAME[k], ha='right', va='center', fontsize=7); bx.text(34+v*1.6+1.5, r, f'{v:.0f}%', ha='left', va='center', fontsize=7)
    if note: bx.text(34, len(rows)+0.25, note, fontsize=7, color='#6B6B6B', va='center')

def draw(forest, out):
    """Three states of one streamside, each over the shares it was drawn from."""
    check_forest(forest); states = forest['states']
    plt.rcParams.update({'font.size': 9, 'savefig.dpi': 240})
    fig = plt.figure(figsize=(7.2, 4.0))
    gs = fig.add_gridspec(2, len(states), height_ratios=[1, 0.58], left=0.005, right=0.995, top=0.86, bottom=0.01, wspace=0.03, hspace=0.04)
    for i, s in enumerate(states):
        rng = np.random.default_rng(s.get('seed', i)); ax = fig.add_subplot(gs[0, i]); scene(ax, -34, 34, 41, rng, floor='litter', scenery=forest['scenery'])
        stand2(ax, -34, 34, s['structure'], s['mix'], rng); person(ax, -9)
        ax.text(0, 1.14, s['title'], transform=ax.transAxes, fontsize=9, va='bottom'); ax.text(0, 1.03, s['note'], transform=ax.transAxes, fontsize=7, color='#6B6B6B', va='bottom')
        ax.plot([-31, -21], [-2.5, -2.5], color='white', lw=1.2, zorder=80); ax.text(-19.5, -2.5, '10 m', color='white', fontsize=7, ha='left', va='center', zorder=80)
        bars(fig.add_subplot(gs[1, i]), s['mix'], 'share of trees; hatched = conifers' if i == 0 else None)
    fig.savefig(out, bbox_inches='tight', pad_inches=0.05); plt.close(fig)

def draw_section(forest, out, width_m=115):
    """Walking across a corridor: working stands at three points in the rotation beside old growth that is never cut.
    The working stands carry today's shares and the corridor the scenario's (GV2)."""
    check_forest(forest); now = next(s for s in forest['states'] if s['basis'] == 'inventory')['mix']; nxt = forest['states'][-1]['mix']
    half = width_m/2; x0, x1, top = -165, 105, 46; rng = np.random.default_rng(7)
    plt.rcParams.update({'font.size': 9, 'savefig.dpi': 240})
    fig = plt.figure(figsize=(11, 3.0)); ax = fig.add_axes([0.005, 0.02, 0.99, 0.96]); scene(ax, x0, x1, top, rng, floor='grass', scenery=forest['scenery'])
    stand2(ax, -165, -122, 'young', now, rng); stand2(ax, -121, -half-1, 'mature', now, rng); stand2(ax, -half+1, half-1, 'old', nxt, rng); stand2(ax, half+1, 105, 'pole', now, rng)
    for x in np.arange(-160, -124, 9): ax.add_patch(Rectangle((x-0.3, float(ground(x))), 0.6, 0.45, fc=BARKL, ec='none', zorder=37))    # stumps
    person(ax, -half-3); person(ax, -140)
    for a, b, t, c in ((-165, -122, 'Cut about 10 years ago\nyoung growth coming up', INK), (-121, -half, 'Working stand, about 55 years\nnext in the rotation', INK), (-half, half, f'Old-growth corridor: {width_m} m across, never cut', MOSS), (half, 105, 'Working stand, about 30 years', INK)):
        ax.plot([a+1, b-1], [top-4.4, top-4.4], color=c, lw=1.6 if c == MOSS else .8, zorder=70)
        ax.text((a+b)/2, top-4.0, t, ha='center', va='bottom', fontsize=7.2, color=c, fontweight='bold' if c == MOSS else 'normal', zorder=75)
    ax.annotate('stream', (0, -0.6), (9, -3.0), fontsize=6.5, color='white', zorder=80, arrowprops=dict(arrowstyle='-', color='white', lw=.6))
    ax.plot([-160, -110], [-2.7, -2.7], color='white', lw=1.4, zorder=80); ax.text(-135, -2.55, '50 m', color='white', fontsize=6.5, ha='center', va='bottom', zorder=80)
    fig.savefig(out, bbox_inches='tight', pad_inches=0.03); plt.close(fig)

if __name__ == '__main__':
    if len(sys.argv) not in (3, 4, 5): sys.exit(__doc__)
    try:
        forest = json.load(open(sys.argv[1])).get('forest'); draw(forest, sys.argv[2])
        if len(sys.argv) >= 4: draw_section(forest, sys.argv[3])
        if len(sys.argv) == 5: draw_rotation(forest, sys.argv[4])
    except ValueError as e: sys.exit(f'Not drawn: {e}')
    print('drew', *sys.argv[2:])
