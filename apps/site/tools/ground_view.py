"""Ground view: draw one streamside in three states from a design's researched forest block.

Usage: python3 tools/ground_view.py designs/<slug>.json src/img/<slug>-forest.png

Invariants:
  GV1 nothing is drawn unless the design carries a `forest` block that passes the same checks as
      scripts/design-page.mjs rule DS5: a named bioregion, at least a recorded past state, a
      present state and a future state, each with shares that sum to 100 and a source id that
      exists in `forest.sources`; a future state must be marked `basis: "scenario"`.
  GV2 trees are drawn in proportion to the shares given, and the shares are printed under each
      panel, so the picture never claims more than the numbers do.
  GV3 tree sizes, dead trees and logs are drawn by rule for "mature" and "old" stands; they are
      not measurements, and the caption on the page must say so.
The research that fills the block is described in docs/FOREST_TRAJECTORY.md.
"""
import json, sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Ellipse, Rectangle, FancyBboxPatch, Circle
INK='#1b2b24'; MOSS='#2f6b3a'
HARD=[('#5f9a4a','#4a8139','#7bb35f'),('#6ba652','#528c40','#8dc070'),('#77a84a','#5d8c38','#98c468')]
YOUNG=('#8fc46a','#74ad52','#a9d684'); CON=('#2f5f3f','#244d33','#3f7550'); BARK='#5b4636'; BARKL='#7a6350'; DEAD='#8c8478'

def ground(x):  # gentle fall to the stream at 0, m
    return 0.9*(1-np.exp(-np.abs(x)/18.0)) + 0.004*np.abs(x) - (1.1*np.exp(-(x/2.6)**2))

def trunk(ax,x,h,d,z,col=BARK,top=0.25):
    g=ground(x); w=d/2
    ax.add_patch(Polygon([(x-w,g),(x+w,g),(x+w*top,g+h),(x-w*top,g+h)],closed=True,fc=col,ec='none',zorder=z))

def hardwood(ax,x,h,d,rng,z,pal,fade=0):
    cb=h*rng.uniform(0.42,0.58); trunk(ax,x,cb+ (h-cb)*0.45,d,z)
    cw=h*rng.uniform(0.30,0.42)
    for k in range(int(6+h/5)):
        ex=x+rng.normal(0,cw*0.28); ey=ground(x)+cb+rng.uniform(0.05,1.0)*(h-cb)*0.95
        r=cw*rng.uniform(0.28,0.5)*(1-0.35*(ey-ground(x)-cb)/(h-cb+1e-6))
        c=pal[rng.choice(3,p=[.45,.3,.25])]
        ax.add_patch(Ellipse((ex,ey),2*r,1.5*r,fc=c,ec='none',alpha=1-fade,zorder=z+0.1))

def conifer(ax,x,h,d,rng,z,fade=0):
    trunk(ax,x,h*0.97,d,z,top=0.1); g=ground(x); cb=h*rng.uniform(0.22,0.35); n=int(5+h/4); w0=h*rng.uniform(0.14,0.19)
    for k in range(n):
        y0=g+cb+(h-cb)*k/n; y1=g+cb+(h-cb)*(k+1.9)/n; w=w0*(1-k/n)**0.75+0.25
        ax.add_patch(Polygon([(x-w,y0),(x+w,y0),(x,min(y1,g+h))],closed=True,fc=CON[k%3],ec='none',alpha=1-fade,zorder=z+0.1))

def snag(ax,x,h,d,rng,z):
    trunk(ax,x,h,d,z,col=DEAD,top=0.55); g=ground(x)
    for k in range(3):
        y=g+h*rng.uniform(0.45,0.9); s=rng.choice([-1,1]); L=rng.uniform(1.2,3)
        ax.plot([x,x+s*L],[y,y+L*0.5],color=DEAD,lw=1.1,zorder=z,solid_capstyle='round')
    for k in range(2): ax.add_patch(Circle((x+rng.uniform(-d/5,d/5),g+h*rng.uniform(0.5,0.8)),0.22,fc='#3a332c',ec='none',zorder=z+0.05))

def log(ax,x,L,d,z,col=BARKL):
    g=ground(x+L/2); ax.add_patch(FancyBboxPatch((x,g-0.05),L,d,boxstyle=f'round,pad=0,rounding_size={d/2}',fc=col,ec='none',zorder=z))
    ax.add_patch(Ellipse((x+L*0.4,g+d),L*0.5,d*0.5,fc='#7fae5a',ec='none',alpha=.8,zorder=z+0.01))

def sapling(ax,x,h,rng,z,con=False):
    g=ground(x); ax.plot([x,x],[g,g+h],color=BARK,lw=0.6,zorder=z)
    if con: ax.add_patch(Polygon([(x-h*.22,g+h*.2),(x+h*.22,g+h*.2),(x,g+h)],closed=True,fc=CON[2],ec='none',zorder=z))
    else: ax.add_patch(Ellipse((x,g+h*0.72),h*0.55,h*0.6,fc=YOUNG[rng.integers(3)],ec='none',zorder=z))

def person(ax,x,z=60):
    g=ground(x); c='#c2452d'
    ax.plot([x-0.18,x],[g,g+0.85],color=INK,lw=1.3,zorder=z); ax.plot([x+0.18,x],[g,g+0.85],color=INK,lw=1.3,zorder=z)
    ax.plot([x,x],[g+0.85,g+1.5],color=c,lw=2.4,zorder=z,solid_capstyle='round'); ax.add_patch(Circle((x,g+1.66),0.14,fc='#e8c9a8',ec=INK,lw=.3,zorder=z))

def scene(ax,x0,x1,top,rng,stream=True):
    xs=np.linspace(x0,x1,600)
    ax.imshow(np.linspace(0,1,64)[:,None],extent=(x0,x1,-3,top),cmap=matplotlib.colors.LinearSegmentedColormap.from_list('s',['#f4f1e6','#dfeaf0']),aspect='auto',zorder=0,origin='lower')
    ax.fill_between(xs,ground(xs),-3,color='#6b5b45',zorder=40,lw=0); ax.fill_between(xs,ground(xs),ground(xs)-0.5,color='#4d6b3a',zorder=41,lw=0)
    if stream:
        m=np.abs(xs)<3.2; ax.fill_between(xs[m],ground(xs[m]),-0.55,where=ground(xs[m])<-0.55,color='#5b9bc4',zorder=42,lw=0)
        ax.fill_between(xs[m],np.minimum(ground(xs[m]),-0.5)*0+np.minimum(-0.5,ground(xs[m])+0.6),ground(xs[m]),color='#5b9bc4',zorder=42,lw=0)
    ax.set_xlim(x0,x1); ax.set_ylim(-3,top); ax.set_aspect('equal'); ax.axis('off')

def stand(ax,xa,xb,kind,rng,z0=10):
    """kind: 'cut','young','pole','mature','old60','old'"""
    xs=[]
    if kind=='cut':
        for x in np.arange(xa+0.6,xb,1.1): sapling(ax,x+rng.normal(0,.3),rng.uniform(1.0,3.2),rng,z0+rng.uniform(0,5),con=rng.random()<.1)
        for x in np.arange(xa+4,xb-2,9): 
            g=ground(x); ax.add_patch(Rectangle((x-0.3,g),0.6,0.45,fc=BARKL,ec='none',zorder=z0+6))
        return
    spec={'young':(1.7,(7,11),(0.1,0.16),0.05),'pole':(2.6,(15,19),(0.18,0.26),0.08),'mature':(4.2,(21,25),(0.3,0.42),0.12),'old60':(5.0,(24,31),(0.38,0.65),0.2),'old':(6.6,(20,36),(0.5,1.15),0.38)}[kind]
    sp,hr,dr,pc=spec
    for layer,fade in ((0,0.3),(1,0.0)):
        x=xa+rng.uniform(0,sp)
        while x<xb:
            if abs(x)<2.6: x+=1.5; continue
            h=rng.uniform(*hr); d=dr[0]+(dr[1]-dr[0])*((h-hr[0])/(hr[1]-hr[0]))**1.5
            if kind=='old' and rng.random()<0.3: h=rng.uniform(31,38); d=rng.uniform(0.95,1.35)
            z=z0+layer*10+rng.uniform(0,8)
            near=abs(x)<9
            if kind in('old','old60') and rng.random()<(0.10 if kind=='old' else 0.05): snag(ax,x,h*rng.uniform(0.35,0.7),d,rng,z)
            elif rng.random()<((0.26 if kind=='old' else pc)+ (0.35 if near and kind in('old','old60') else 0)): conifer(ax,x,h,d*0.9,rng,z,fade)
            else: hardwood(ax,x,h,d,rng,z,HARD[rng.integers(3)],fade)
            x+=sp*rng.uniform(0.6,1.5)*(1.5 if layer==0 else 1)
    if kind in('old','old60'):
        n=(xb-xa)/ (9 if kind=='old' else 22)
        for k in range(int(n)):
            x=rng.uniform(xa,xb-6)
            if abs(x+3)<7: continue
            log(ax,x,rng.uniform(4,9),rng.uniform(0.4,0.8),38)
        for x in np.arange(xa+1,xb,2.2 if kind=='old' else 4.5):
            if abs(x)>3: sapling(ax,x+rng.normal(0,.6),rng.uniform(0.8,6 if kind=='old' else 3),rng,36+rng.uniform(0,3),con=rng.random()<.45)
    if kind=='old':
        log(ax,-5.5,10.5,0.75,43,col='#6e5a48')  # a log across the stream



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

def conifer2(ax, x, h, d, rng, z, pal, sp, fade=0):
    trunk(ax, x, h*0.97, d, z, top=0.1); g = ground(x); cb = h*rng.uniform(0.22, 0.35)*(1.6 if sp == 'pine' else 1); n = int(5+h/4)
    w0 = h*rng.uniform(0.14, 0.19)*{'hemlock': 1.25, 'pine': 1.15}.get(sp, 0.85)
    for k in range(n):
        y0 = g+cb+(h-cb)*k/n; y1 = g+cb+(h-cb)*(k+1.9)/n; w = w0*(1-k/n)**0.75+0.25
        ax.add_patch(Polygon([(x-w, y0), (x+w, y0), (x, min(y1, g+h))], closed=True, fc=pal[k % 3], ec='none', alpha=1-fade, zorder=z+0.1))

def tree(ax, sp, x, h, d, rng, z, fade):
    global BARK
    kind, pal, bark, _ = LOOK[sp]
    if kind == 'con': conifer2(ax, x, h*(1.1 if sp == 'pine' else 1), d*0.9, rng, z, pal, sp, fade)
    else:
        keep = BARK; BARK = bark; hardwood(ax, x, h, d, rng, z, pal, fade); BARK = keep

def stand2(ax, xa, xb, kind, mix, rng):
    """GV2: species drawn in proportion to `mix`."""
    sp, hr, dr = {'mature': (4.2, (21, 25), (0.3, 0.42)), 'old': (6.6, (20, 36), (0.5, 1.15))}[kind]
    names = list(mix); p = np.array([mix[k] for k in names], float); p /= p.sum()
    for layer, fade in ((0, 0.3), (1, 0.0)):
        x = xa + rng.uniform(0, sp)
        while x < xb:
            if abs(x) < 2.6: x += 1.5; continue
            h = rng.uniform(*hr); d = dr[0]+(dr[1]-dr[0])*((h-hr[0])/(hr[1]-hr[0]))**1.5
            if kind == 'old' and rng.random() < 0.3: h = rng.uniform(31, 38); d = rng.uniform(0.95, 1.35)
            z = 10+layer*10+rng.uniform(0, 8)
            if kind == 'old' and rng.random() < 0.10: snag(ax, x, h*rng.uniform(0.35, 0.7), d, rng, z)
            else: tree(ax, names[rng.choice(len(names), p=p)], x, h, d, rng, z, fade)
            x += sp*rng.uniform(0.6, 1.5)*(1.5 if layer == 0 else 1)
    if kind == 'old':
        for k in range(int((xb-xa)/9)):
            x = rng.uniform(xa, xb-6)
            if abs(x+3) >= 7: log(ax, x, rng.uniform(4, 9), rng.uniform(0.4, 0.8), 38)
        for x in np.arange(xa+1, xb, 2.2):
            if abs(x) > 3: sapling(ax, x+rng.normal(0, .6), rng.uniform(0.8, 6), rng, 36+rng.uniform(0, 3), con=rng.random() < .35)
        log(ax, -5.5, 10.5, 0.75, 43, col='#6e5a48')

def draw(forest, out):
    check_forest(forest); states = forest['states']
    plt.rcParams.update({'font.size': 9, 'savefig.dpi': 220})
    fig = plt.figure(figsize=(7.2, 3.85))
    gs = fig.add_gridspec(2, len(states), height_ratios=[1, 0.62], left=0.005, right=0.995, top=0.86, bottom=0.01, wspace=0.03, hspace=0.04)
    for i, s in enumerate(states):
        rng = np.random.default_rng(s.get('seed', i)); ax = fig.add_subplot(gs[0, i]); scene(ax, -34, 34, 41, rng)
        stand2(ax, -34, 34, s['structure'], s['mix'], rng); person(ax, -9)
        ax.text(0, 1.14, s['title'], transform=ax.transAxes, fontsize=9, va='bottom'); ax.text(0, 1.03, s['note'], transform=ax.transAxes, fontsize=7, color='#6B6B6B', va='bottom')
        ax.plot([-31, -21], [-2.3, -2.3], color='white', lw=1.2, zorder=80); ax.text(-19.5, -2.3, '10 m', color='white', fontsize=7, ha='left', va='center', zorder=80)
        bx = fig.add_subplot(gs[1, i]); bx.axis('off'); bx.set_xlim(0, 100); rows = [k for k in ORDER if s['mix'].get(k, 0) > 0]; bx.set_ylim(len(ORDER)-0.3, -0.6)
        for r, k in enumerate(rows):
            v = s['mix'][k]; bx.barh(r, v*1.6, height=0.62, left=34, color=LOOK[k][3], hatch='///' if LOOK[k][0] == 'con' else None, edgecolor='white', lw=0.3)
            bx.text(32, r, NAME[k], ha='right', va='center', fontsize=7); bx.text(34+v*1.6+1.5, r, f'{v:.0f}%', ha='left', va='center', fontsize=7)
        if i == 0: bx.text(34, len(rows)+0.25, 'share of trees; hatched = conifers', fontsize=7, color='#6B6B6B', va='center')
    fig.savefig(out, bbox_inches='tight', pad_inches=0.05); plt.close(fig)

if __name__ == '__main__':
    if len(sys.argv) != 3: sys.exit(__doc__)
    try: draw(json.load(open(sys.argv[1])).get('forest'), sys.argv[2])
    except ValueError as e: sys.exit(f'Not drawn: {e}')
    print('drew', sys.argv[2])
