#!/usr/bin/env python3
"""5 floor plans, one photo rule, checks. Usage: python3 halls.py  -> plans.json, plans.png, checks.json"""
import json, math, itertools, heapq, os
import numpy as np
OUT = os.path.dirname(os.path.abspath(__file__)); SEED = 2412; N = 1000
F = 185.; HALF_FOV = 57.; CAM = .3; CR = .45                       # px, deg, m, m
T = .05                                                           # half wall thickness
V, W_TURN, T_PHOTO = .52, 36., 5.4                                # fitted to one measured run
box = lambda cx, cy, w, h: [round(cx-w/2, 3), round(cy-h/2, 3), round(cx+w/2, 3), round(cy+h/2, 3)]

def wall(a, b, gaps=()):
    """Axis-parallel wall from a to b as rectangles; gaps = door openings (from, to) along the wall."""
    i = 0 if a[1] == b[1] else 1; lo, hi = sorted((a[i], b[i])); c = a[1-i]; out = []; p = lo-T
    for g0, g1 in sorted(gaps)+[(hi+T, None)]:
        if g0-p > 1e-6: out.append([p, c-T, g0, c+T] if i == 0 else [c-T, p, c+T, g0])
        p = g1
    return [[round(v, 3) for v in r] for r in out]
def outline(poly):
    return sum((wall(p, q) for p, q in zip(poly, poly[1:]+poly[:1])), [])
def area(name, rect, entry=None, end=None, via=None, door=None, front=None):
    """Lane area: entry + end waypoint. Front area: front = aisle waypoint, no lane."""
    return dict(name=name, rect=rect, entry=entry, end=end, via=via, door=door, front=front)

def plans():
    P = []
    # ---- 1 original (from pat.py / walkway report)
    names = ['rack-nw','rack-ne','rack-sw','rack-se','conveyor','santa','rework-bench','rework-cabinet','receipt-boxes','receipt-desk','cage','tree','packing-table','barrel-1','barrel-2']
    O = [(-2.6,2.3,.5,3.2),(2.6,2.3,.5,3.2),(-2.6,-2.7,.5,2.4),(2.6,-2.7,.5,2.4),(-.3,3.4,2.6,.7),(1.6,3.2,.8,.7),(-4.8,1.2,1.2,.5),(-4.6,3.45,1.6,.7),(4.8,1.6,1.1,1.1),(5.4,3.45,.9,.7),(-4.7,-2.2,1.2,.9),(-5.4,-.1,.8,.8),(4.7,-2.1,1.4,.7),(3.32,-3.5,.35,.35),(3.72,-3.5,.35,.35)]
    X = 3.45; o = [(-6,-4),(6,-4),(6,4),(-6,4)]
    P.append(dict(id='original', title='Original: cross aisle', outer=o, walls=outline(o), start=[0,-3,90],
      furniture=[dict(name=n, rect=box(*r)) for n, r in zip(names, O)],
      areas=[area('staging',[-2.3,.7,2.3,4],front=[0,-.1]),
             area('rework',[-6,.7,-2.9,4],[-X,-.1],[-X,2.1]), area('goods receipt',[2.9,.7,6,4],[X,-.1],[X,2.1]),
             area('blocked stock',[-6,-4,-2.9,-.5],[-X,-.1],[-X,-2.3]), area('packing',[2.9,-4,6,-.5],[X,-.1],[X,-2.3])],
      edges=[[[0,-3],[0,-.1]],[[0,-.1],[X,-.1]],[[0,-.1],[-X,-.1]]]+[[[s*X,-.1],[s*X,y]] for s in (1,-1) for y in (2.1,-2.3)]))
    # ---- 2 corridor, all rooms on one side
    o = [(0,0),(16,0),(16,5.2),(0,5.2)]; xs = [0,3.1,6.4,9.6,12.9,16]; nm = ['rework','blocked stock','staging','packing','goods receipt']
    w = outline(o); A = []; E = []; g = []; prev = [.9,.9]
    for i, n in enumerate(nm):
        x = xs[i]+.85; g.append((xs[i]+T, xs[i]+T+1.6))
        A.append(area(n,[xs[i]+T,1.8+T,xs[i+1]-T,5.2-T],[x,1.8],[x,3.45],door=[x-.8,1.8,x+.8,1.8]))
        E += [[prev,[x,.9]]] if prev != [x,.9] else []
        E += [[[x,.9],[x,1.8]],[[x,1.8],[x,3.45]]]; prev = [x,.9]
        if i: w += wall((xs[i],1.8),(xs[i],5.2))
    w += wall((0,1.8),(16,1.8),g)
    P.append(dict(id='corridor', title='Corridor: all rooms on one side', outer=o, walls=w, start=[.9,.9,0], areas=A, edges=E,
      furniture=[dict(name='bench',rect=box(2.75,2.55,.5,1.0)),dict(name='cage',rect=box(4.0,4.85,1.1,.5)),
                 dict(name='conveyor',rect=box(7.2,4.85,1.2,.5)),dict(name='table',rect=box(12.55,2.55,.5,1.0)),dict(name='desk',rect=box(13.6,4.85,1.1,.5))]))
    # ---- 3 rooms behind rooms, U-shaped outline
    o = [(0,0),(10.4,0),(10.4,8.6),(7,8.6),(7,5.2),(3.4,5.2),(3.4,8.6),(0,8.6)]
    w = outline(o)+wall((0,1.8),(10.4,1.8),[(T,T+1.6),(4.55-.8-.3,4.55+.8-.3),(8.75+T-.05,10.4-T)])
    w += wall((0,5.2),(3.4,5.2),[(T,T+1.6)])+wall((7,5.2),(10.4,5.2),[(8.75,10.4-T)])+wall((3.4,1.8),(3.4,5.2))+wall((7,1.8),(7,5.2))
    a, b, c = .85, 4.25, 9.55
    P.append(dict(id='nested', title='Rooms behind rooms: U-shaped hall', outer=o, walls=w, start=[5.2,.9,180],
      areas=[area('staging',[T,1.85,3.35,5.15],[a,1.8],[a,3.45],door=[a-.8,1.8,a+.8,1.8]),
             area('blocked stock',[T,5.25,3.35,8.55],[a,5.2],[a,6.85],via='staging',door=[a-.8,5.2,a+.8,5.2]),
             area('goods receipt',[3.45,1.85,6.95,5.15],[b,1.8],[b,3.45],door=[b-.8,1.8,b+.8,1.8]),
             area('rework',[7.05,1.85,10.35,5.15],[c,1.8],[c,3.45],door=[c-.8,1.8,c+.8,1.8]),
             area('packing',[7.05,5.25,10.35,8.55],[c,5.2],[c,6.85],via='rework',door=[c-.8,5.2,c+.8,5.2])],
      edges=[[[5.2,.9],[b,.9]],[[b,.9],[a,.9]],[[5.2,.9],[c,.9]],[[b,.9],[b,1.8]],[[b,1.8],[b,3.45]]]+
            [[[x,p],[x,q]] for x in (a,c) for p,q in ((.9,1.8),(1.8,3.45),(3.45,5.2),(5.2,6.85))],
      furniture=[dict(name='conveyor',rect=box(3.05,2.6,.5,1.1)),dict(name='cage',rect=box(1.0,8.25,1.2,.5)),
                 dict(name='desk',rect=box(6.65,2.6,.5,1.1)),dict(name='bench',rect=box(7.35,2.6,.5,1.1)),dict(name='table',rect=box(9.4,8.25,1.2,.5))]))
    # ---- 4 L-shaped hall, open staging bay, two rooms at the corridor ends
    o = [(0,0),(13.2,0),(13.2,12),(9.6,12),(9.6,8.6),(8,8.6),(8,4.4),(3.4,4.4),(3.4,3.4),(0,3.4)]
    w = outline(o)+wall((3.4,0),(3.4,3.4),[(T+.05,1.7)])+wall((8,1.8),(8,5.2))+wall((8,1.8),(11.4,1.8),[(8+T,8+T+1.6)])
    w += wall((8,5.2),(11.4,5.2))+wall((11.4,1.8),(11.4,8.6),[(5.25,6.85)])+wall((9.6,8.6),(13.2,8.6),[(11.5,13.1)])
    k = 12.3
    P.append(dict(id='l-shape', title='L-shaped hall: open bay, rooms at the ends', outer=o, walls=w, start=[k,.9,180],
      areas=[area('staging',[3.45,1.8,7.95,4.35],front=[5.7,.9]),
             area('goods receipt',[T,T,3.35,3.35],[3.4,.9],[1.75,.9],door=[3.4,.1,3.4,1.7]),
             area('rework',[8.05,1.85,11.35,5.15],[8.85,1.8],[8.85,3.45],door=[8.05,1.8,9.65,1.8]),
             area('blocked stock',[8.05,5.25,11.35,8.55],[11.4,6.05],[9.75,6.05],door=[11.4,5.25,11.4,6.85]),
             area('packing',[9.65,8.65,13.15,11.95],[k,8.6],[k,10.25],door=[11.5,8.6,13.1,8.6])],
      edges=[[[k,.9],[8.85,.9]],[[8.85,.9],[5.7,.9]],[[5.7,.9],[3.4,.9]],[[3.4,.9],[1.75,.9]],[[8.85,.9],[8.85,1.8]],[[8.85,1.8],[8.85,3.45]],
             [[k,.9],[k,6.05]],[[k,6.05],[11.4,6.05]],[[11.4,6.05],[9.75,6.05]],[[k,6.05],[k,8.6]],[[k,8.6],[k,10.25]]],
      furniture=[dict(name='conveyor',rect=box(5.7,4.1,1.4,.5)),dict(name='desk',rect=box(2.6,3.1,1.1,.5)),dict(name='bench',rect=box(11.1,2.6,.5,1.1)),
                 dict(name='cage',rect=box(10.6,8.3,1.1,.5)),dict(name='table',rect=box(9.9,9.4,.5,1.1))]))
    # ---- 5 hub with arms; two side rooms only through the north room
    q = 3.9; L, Rr = -.85, 2.95
    o = [(-1.8,-3.6),(1.8,-3.6),(1.8,-1.8),(5.2,-1.8),(5.2,1.8),(L+7.2,1.8),(L+7.2,q+2.55),(-4.25,q+2.55),(-4.25,1.8),(-5.2,1.8),(-5.2,-1.8),(-1.8,-1.8)]
    o = [(-1.8,-3.6),(1.8,-3.6),(1.8,-1.8),(5.2,-1.8),(5.2,1.8),(2.95,1.8),(2.95,q-.85),(6.35,q-.85),(6.35,q+2.55),(2.95,q+2.55),(2.95,q+1.75),(L,q+1.75),(L,q+2.55),(-4.25,q+2.55),(-4.25,q-.85),(L,q-.85),(L,1.8),(-5.2,1.8),(-5.2,-1.8),(-1.8,-1.8)]
    gapE, gapW = (q-.8,q+.8), (q-.8,q+.8)
    w = sum((wall(p,r) for p, r in zip(o,o[1:]+o[:1]) if not (p[0]==r[0] and p[0] in (L,2.95) )), [])
    w += wall((L,1.8),(L,q+2.55),[gapW])+wall((2.95,1.8),(2.95,q+2.55),[gapE])
    w += wall((-1.8,-1.8),(-1.8,1.8),[(-1.75,-.15)])+wall((1.8,-1.8),(1.8,1.8),[(-1.75,-.15)])+wall((L,1.8),(2.95,1.8),[(-.8,.8)])
    y = -.95
    P.append(dict(id='hub', title='Hub: two side rooms only through staging', outer=o, walls=w, start=[0,-2.7,90],
      areas=[area('staging',[-.8,1.85,2.9,q+1.7],[0,1.8],[0,q],door=[-.8,1.8,.8,1.8]),
             area('goods receipt',[1.85,-1.75,5.15,1.75],[1.8,y],[3.45,y],door=[1.8,-1.75,1.8,-.15]),
             area('rework',[-5.15,-1.75,-1.85,1.75],[-1.8,y],[-3.45,y],door=[-1.8,-1.75,-1.8,-.15]),
             area('packing',[3.0,q-.8,6.3,q+2.5],[2.95,q],[4.6,q],via='staging',door=[2.95,q-.8,2.95,q+.8]),
             area('blocked stock',[-4.2,q-.8,-.9,q+2.5],[L,q],[-2.5,q],via='staging',door=[L,q-.8,L,q+.8])],
      edges=[[[0,-2.7],[0,y]],[[0,y],[1.8,y]],[[1.8,y],[3.45,y]],[[0,y],[-1.8,y]],[[-1.8,y],[-3.45,y]],[[0,y],[0,1.8]],[[0,1.8],[0,q]],
             [[0,q],[2.95,q]],[[2.95,q],[4.6,q]],[[0,q],[L,q]],[[L,q],[-2.5,q]]],
      furniture=[dict(name='conveyor',rect=box(2.2,2.1,1.2,.4)),dict(name='desk',rect=box(2.6,1.45,1.1,.5)),dict(name='bench',rect=box(-2.6,1.45,1.1,.5)),
                 dict(name='table',rect=box(3.75,q+2.25,1.1,.4)),dict(name='cage',rect=box(-1.65,q+2.25,1.1,.4))]))
    for p in P:
        p['areas'] = [dict(a, photos=photo_rule(a)) for a in p['areas']]
    return P

def photo_rule(a):
    """Door room: one stop 0.8 m behind the door, lane heading then 90 deg inside.
    Area without a door keeps the old pattern."""
    x0, y0, x1, y1 = a['rect']
    f = lambda h: round((h+180) % 360-180, 1)
    if a.get('door') and a.get('entry') and a.get('end'):
        e, q = a['entry'], a['end']
        dx, dy = q[0]-e[0], q[1]-e[1]
        length = math.hypot(dx, dy) or 1.0
        px, py = e[0] + 0.8*dx/length, e[1] + 0.8*dy/length
        u = math.degrees(math.atan2(dy, dx))
        if abs(q[0]-e[0]) < 1e-6: left = (q[0]-x0) if q[1] > e[1] else (x1-q[0]); tot = x1-x0
        else: left = (y1-q[1]) if q[0] > e[0] else (q[1]-y0); tot = y1-y0
        s = 1 if left > tot/2 else -1
        return [
            [round(px, 3), round(py, 3), f(u)],
            [round(px, 3), round(py, 3), f(u+45*s)],
            [round(px, 3), round(py, 3), f(u+90*s)],
        ]
    if a['front']:
        p = a['front']; n = math.degrees(math.atan2((y0+y1)/2-p[1], (x0+x1)/2-p[0])); n = 90*round(n/90)
        return [[*p, n+d] for d in (-40, 0, 40)]
    e, q = a['entry'], a['end']; u = math.degrees(math.atan2(q[1]-e[1], q[0]-e[0]))
    if abs(q[0]-e[0]) < 1e-6: left = (q[0]-x0) if q[1] > e[1] else (x1-q[0]); tot = x1-x0
    else: left = (y1-q[1]) if q[0] > e[0] else (q[1]-y0); tot = y1-y0
    s = 1 if left > tot/2 else -1
    return [[*e, f(u+30*s)], [*q, f(u+30*s)], [*q, f(u+75*s)]]

# ---------- geometry checks
def obst(p): return np.array(p['walls']+[f['rect'] for f in p['furniture']])
def dseg(a, b, r):
    t = np.linspace(0, 1, 400); x = a[0]+(b[0]-a[0])*t; y = a[1]+(b[1]-a[1])*t
    return float(np.hypot(np.maximum(np.maximum(r[0]-x, x-r[2]), 0), np.maximum(np.maximum(r[1]-y, y-r[3]), 0)).min())
def clearance(p):
    O = obst(p); dv = .35; h = math.radians(12); hb, hl = .155, .35
    need_walk = dv+hb*math.cos(h)+hl*math.sin(h); need_turn = dv+math.hypot(hb, hl)
    names = [f'wall{i}' for i in range(len(p['walls']))]+[f['name'] for f in p['furniture']]
    w = min((dseg(a, b, r), n) for a, b in p['edges'] for r, n in zip(O, names))
    nodes = {tuple(q) for e in p['edges'] for q in e}
    t = min((dseg(q, q, r), n) for q in nodes for r, n in zip(O, names))
    return dict(walk_min=round(w[0],3), walk_at=w[1], walk_margin=round(w[0]-need_walk,3), turn_min=round(t[0],3), turn_at=t[1], turn_margin=round(t[0]-need_turn,3))

# ---------- routes and time
def graph(p):
    G = {}
    photos = []
    for area in p.get('areas') or []:
        for photo in area.get('photos') or []:
            photos.append((round(float(photo[0]), 3), round(float(photo[1]), 3)))
    def add(a, b):
        a, b = tuple(a), tuple(b); d = math.dist(a, b); G.setdefault(a, {})[b] = d; G.setdefault(b, {})[a] = d
    def on_edge(px, py, a, b):
        if abs(a[0]-b[0]) < 1e-6:
            return abs(px-a[0]) <= 0.08 and min(a[1], b[1])-0.08 <= py <= max(a[1], b[1])+0.08
        if abs(a[1]-b[1]) < 1e-6:
            return abs(py-a[1]) <= 0.08 and min(a[0], b[0])-0.08 <= px <= max(a[0], b[0])+0.08
        return False
    for a, b in p['edges']:
        a, b = tuple(a), tuple(b)
        pts = [a, b]
        for photo in photos:
            if on_edge(photo[0], photo[1], a, b):
                pts.append(photo)
        uniq = []
        for pt in pts:
            if pt not in uniq:
                uniq.append(pt)
        uniq.sort(key=lambda pt: (pt[0]-a[0])*(b[0]-a[0]) + (pt[1]-a[1])*(b[1]-a[1]))
        for u, v in zip(uniq, uniq[1:]):
            add(u, v)
    return G
def path(G, s, t):
    s, t = tuple(s), tuple(t); H = [(0, s, [s])]; seen = set()
    while H:
        d, u, q = heapq.heappop(H)
        if u == t: return d, q
        if u in seen: continue
        seen.add(u)
        for v, l in G[u].items():
            if v not in seen: heapq.heappush(H, (d+l, v, q+[v]))
    raise ValueError((s, t))
adiff = lambda a, b: abs((a-b+180) % 360-180)
def tour(p, order):
    """Travel metres, turn degrees, photos for visiting areas in this order; unvisited pass-through room first."""
    G = graph(p); A = {a['name']: a for a in p['areas']}; done = []; pos = tuple(p['start'][:2]); h = p['start'][2]; L = turn = n = 0
    todo = list(order)
    while todo:
        a = A[todo[0]]
        if a['via'] and a['via'] not in done: todo.remove(a['via']); todo.insert(0, a['via']); a = A[todo[0]]
        for x, y, hd in a['photos']:
            d, q = path(G, pos, (x, y)); L += d
            for u, v in zip(q, q[1:]):
                k = math.degrees(math.atan2(v[1]-u[1], v[0]-u[0])); turn += adiff(k, h); h = k
            turn += adiff(hd, h); h = hd; pos = (x, y); n += 1
        done.append(todo.pop(0))
    return L, turn, n, L/V+turn/W_TURN+n*T_PHOTO, done
def times(p):
    rest = [a['name'] for a in p['areas'] if a['name'] != 'staging']; G = graph(p); A = {a['name']: a for a in p['areas']}
    r = [tour(p, ('staging',)+o) for o in itertools.permutations(rest)]
    b, w = min(r, key=lambda z: z[3]), max(r, key=lambda z: z[3])
    return dict(best_order=b[4], best_m=round(b[0],1), best_s=round(b[3]), worst_order=w[4], worst_m=round(w[0],1), worst_s=round(w[3]))

# ---------- crates and visibility
def ddist(c, h, e):  # distance of crate square to walkway segment
    return dseg(e[0], e[1], [c[0]-h, c[1]-h, c[0]+h, c[1]+h])
def place(p, a, rng, others=()):
    O = obst(p); h = CR/2; x0, y0, x1, y1 = a['rect']
    for _ in range(4000):
        x, y = rng.uniform(x0+.25, x1-.25), rng.uniform(y0+.25, y1-.25)
        if ((x+h > O[:,0]) & (x-h < O[:,2]) & (y+h > O[:,1]) & (y-h < O[:,3])).any(): continue
        if any(ddist((x, y), h, e) < .8 for e in p['edges']): continue
        if any(math.hypot(x-u, y-v) < .75 for u, v in others): continue
        return x, y
    raise RuntimeError('no free place '+a['name'])
def width(O, pose, c):
    """(visible share, visible width px) of a crate at c from body pose."""
    x, y, h = pose; r = math.radians(h); px, py = x+CAM*math.cos(r), y+CAM*math.sin(r); d = math.hypot(c[0]-px, c[1]-py)
    if d < .3: return 0, 0
    b = math.atan2(c[1]-py, c[0]-px); ns = np.linspace(-CR/2, CR/2, 13); X = c[0]-ns*math.sin(b); Y = c[1]+ns*math.cos(b)
    ang = (np.degrees(np.arctan2(Y-py, X-px))-h+180) % 360-180; ok = abs(ang) < HALF_FOV
    # slab test ray/rectangle up to 93 % of the distance
    dx, dy = (X-px)*.93, (Y-py)*.93
    with np.errstate(divide='ignore', invalid='ignore'):
        a0, a1 = (O[:,None,0]-px)/dx, (O[:,None,2]-px)/dx; b0, b1 = (O[:,None,1]-py)/dy, (O[:,None,3]-py)/dy
    t0 = np.maximum(np.minimum(a0,a1), np.minimum(b0,b1)); t1 = np.minimum(np.maximum(a0,a1), np.maximum(b0,b1))
    ok &= ~((t1 >= np.maximum(t0, 0)) & (t0 <= 1)).any(0)
    if not ok.any(): return 0, 0
    u = F*np.tan(np.radians(ang[ok])); return ok.mean(), u.max()-u.min()
def err_nominal(ph, a, rng):
    return [(x+rng.uniform(-.2,.2), y+rng.uniform(-.2,.2), h+rng.uniform(-9,9)) for x, y, h in ph]
def err_measured(ph, a, rng):
    """As logged on 27 Dec: stops 0.20-0.35 m short, turns end 4-20 deg short of the target heading, +-0.12 m sideways."""
    out = []; s = rng.uniform(.2,.35), rng.uniform(.2,.35)
    if a['front']: d0 = h0 = ph[1][2]; u = math.radians(d0)
    else: u = math.atan2(a['end'][1]-a['entry'][1], a['end'][0]-a['entry'][0]); h0 = math.degrees(u)+rng.choice([-90, 0, 90] if a['via'] is None else [0])
    for i, (x, y, h) in enumerate(ph):
        k = s[0] if i == 0 else s[1]
        if i == 1 and not a['front']: h0 = math.degrees(u)
        if a['front']: k = s[0]
        dh = (h-h0+180) % 360-180; hd = h-math.copysign(min(rng.uniform(4,20), abs(dh)), dh); lat = rng.uniform(-.12,.12)
        out.append((x-k*math.cos(u)-lat*math.sin(u), y-k*math.sin(u)+lat*math.cos(u), hd)); h0 = hd
    return out
def visibility(p):
    rng = np.random.default_rng(SEED); O = obst(p); R = {}
    for a in p['areas']:
        c28 = c50 = m28 = m50 = 0; leak = 0; host = next((b for b in p['areas'] if b['name'] == a['via']), None)
        for _ in range(N):
            c = place(p, a, rng)
            n = [width(O, q, c) for q in err_nominal(a['photos'], a, rng)]; m = [width(O, q, c) for q in err_measured(a['photos'], a, rng)]
            g = lambda z, w: any(s >= .6 and v >= w for s, v in z)
            c28 += g(n,28); c50 += g(n,50); m28 += g(m,28); m50 += g(m,50)
            if host: leak += g([width(O, q, c) for q in err_nominal(host['photos'], host, rng)], 20)
        R[a['name']] = dict(ge28=round(c28/N,3), ge50=round(c50/N,3), measured_err_ge28=round(m28/N,3), measured_err_ge50=round(m50/N,3))
        if host: R[a['name']]['seen_from_pass_through_room'] = round(leak/N,3)
    return R
def layouts(p, M=600):
    """Whole random layout: right crate not in staging, two other crates and a barrel anywhere; do they hide the right one?"""
    rng = np.random.default_rng(SEED+1); O = obst(p); A = p['areas']; other = [a for a in A if a['name'] != 'staging']; k = k50 = 0
    for _ in range(M):
        a = other[rng.integers(len(other))]; pts = [place(p, a, rng)]
        for i in range(3): pts.append(place(p, A[rng.integers(len(A))], rng, pts))
        occ = [[x-CR/2, y-CR/2, x+CR/2, y+CR/2] for x, y in pts[1:3]]+[box(*pts[3], .8, .35)]
        z = [width(np.vstack([O, occ]), q, pts[0]) for q in err_measured(a['photos'], a, rng)]
        k += any(s >= .6 and v >= 28 for s, v in z); k50 += any(s >= .6 and v >= 50 for s, v in z)
    return dict(ge28=round(k/M,3), ge50=round(k50/M,3))

def draw(P):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Polygon
    sp = [(min(x for x,_ in p['outer']), max(x for x,_ in p['outer'])) for p in P]
    fig, ax = plt.subplots(1, 5, figsize=(34, 8.4), gridspec_kw=dict(width_ratios=[b-a+1 for a, b in sp]))
    for q, p, (a0, a1) in zip(ax, P, sp):
        ys = [y for _, y in p['outer']]; mid = (min(ys)+max(ys))/2
        q.add_patch(Polygon(p['outer'], fc='#f4f3ee', ec='none'))
        for a in p['areas']:
            x0,y0,x1,y1 = a['rect']; q.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fc='#dbe7f3' if not a['via'] else '#f6dfc3',ec='none'))
        for r in p['walls']: q.add_patch(Rectangle(r[:2],r[2]-r[0],r[3]-r[1],fc='#222',ec='none'))
        for f in p['furniture']: r=f['rect']; q.add_patch(Rectangle(r[:2],r[2]-r[0],r[3]-r[1],fc='#9a8f80',ec='none'))
        for (x,y),(u,v) in p['edges']: q.plot([x,u],[y,v],color='#e0a800',lw=3,solid_capstyle='round',zorder=2)
        for a in p['areas']:
            for i,(x,y,h) in enumerate(a['photos']):
                r=math.radians(h); q.annotate('',(x+.75*math.cos(r),y+.75*math.sin(r)),(x,y),arrowprops=dict(arrowstyle='-|>',color='#c0392b',lw=1.6),zorder=4); q.plot(x,y,'o',color='#c0392b',ms=5,zorder=5)
            x0,y0,x1,y1=a['rect']; xy=((x0+x1)/2,(y0+y1)/2+(.5 if a['front'] else 0))
            if a['entry']:  # label beside the lane, clear of the arrows
                (ex,ey),(qx,qy)=a['entry'],a['end']; m=((ex+qx)/2,(ey+qy)/2)
                xy=((x0+x1)/2+(.35 if m[0]<(x0+x1)/2 else -.35),m[1]+.12*(qy-ey)) if ex==qx else (m[0]+(-.0),(y0+y1)/2+.75)
            q.text(*xy,a['name'],ha='center',va='center',fontsize=10,weight='bold',zorder=6,bbox=dict(fc='white',ec='none',alpha=.75,pad=1.5))
        x,y,h=p['start']; q.plot(x,y,'s',color='#1a7f37',ms=11,zorder=6); q.text(x,y-.33,'start',ha='center',va='top',fontsize=10,color='#1a7f37')
        q.set_xlim(a0-.4,a1+.4); q.set_ylim(mid-6.5,mid+6.5); q.set_aspect('equal'); q.set_title(p['title'],fontsize=13); q.axis('off')
    fig.text(.5,.02,'yellow: walkway   red: photo point and heading   green: start   brown: furniture   orange area: reachable only through another area   all plans at the same scale (metres)',ha='center',fontsize=13)
    fig.tight_layout(rect=(0,.05,1,1)); fig.savefig(OUT+'/plans.png',dpi=85); plt.close(fig)

if __name__ == '__main__':
    P = plans(); C = {}
    draw(P)
    for p in P:
        C[p['id']] = dict(clearance=clearance(p), tour=times(p), visibility=visibility(p), random_layout_measured_err=layouts(p))
        print(p['id'], json.dumps(C[p['id']], indent=1))
    schema = {'units':'metres, degrees counter-clockwise from +x','outer':'polygon corners (wall centre lines)','walls':'[xmin,ymin,xmax,ymax], doors are already cut out',
      'furniture':'known on the map, same rectangle format','areas':'rect; entry = junction (open bay) or door centre (room); end = lane end; via = area that must be crossed; door = [x0,y0,x1,y1] opening; front = aisle waypoint of an area without lane; photos = [x,y,heading] of the body centre, derived by photo_rule()',
      'edges':'walkway segments between waypoints','start':'[x,y,heading]'}
    json.dump(dict(schema=schema, plans=P), open(OUT+'/plans.json','w'), indent=1); json.dump(C, open(OUT+'/checks.json','w'), indent=1)
