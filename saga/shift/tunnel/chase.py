"""C3, the chase: six seconds, six events. We travel with them, from the side and a little ahead. Outward (+y) is screen right.
Everything is in one space, bore's (radii of the way; 1 m = METRE): what hangs in the way stands still in the tunnel, and tunnel, rings and pieces all go by at the one speed V.
For others: Ring, Burst (what a ring becomes), flames (tongues of E from the two nozzles), arms (the right one hangs loose after the scrape), tug_light (a low body, a line of 9 on its edges, with Y.rim), camera. The pieces themselves are in shards.py."""
import sys, math, copy, pathlib
HERE = pathlib.Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parent / 'lamprey', HERE.parent / 'yard', HERE.parent / 'common', HERE):
    if str(_p) in sys.path: sys.path.remove(str(_p))
    sys.path.insert(0, str(_p))
import numpy as np, cv2
from scipy.interpolate import PchipInterpolator
from tools import sm, mix
import clock, burin, bore as B, tugx as T, tkit as Y, shards as Q
from sparks import Sparks
from bore import Cam, METRE, S, TH, TAU
LINB = burin.LIN; cue = clock.cue
D1, S1, D2, LU, D3, S2 = (cue(q) for q in ('dodge1', 'smash1', 'dodge2', 'lunge', 'dodge3', 'smash2'))
def unit(v): v = np.array(v, float); return v / np.linalg.norm(v)
def rot(fwd, roll=0.):
    """axes in the world: x nose, y left, z up; roll in degrees, + leans to its right: at 90 its roof is towards us, at 180 it is belly up, at 270 its belly is towards us"""
    f = unit(fwd); l = unit(np.cross((0, 0, 1), f)); u = np.cross(f, l); c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll)); return np.array([f, l * c + u * s, u * c - l * s])
def flow(*k):
    """through the keys (second, value) without stopping at any of them; it holds before the first and after the last"""
    k = np.array(k, float); f = PchipInterpolator(k[:, 0], k[:, 1]); return lambda t: float(f(min(max(t, k[0, 0]), k[-1, 0])))
# ------------------------------------------------------------------ the camera, and the page
V = .60                                                               # radii of the way a second: 97 m
BACK, UP, MM = 22., 7., 24.                                           # how far we look back along the way, and up, degrees; the lens
EYE = np.array((-.12, 0., -.05))
def _dir(back, up): a, b = math.radians(back), math.radians(up); return np.array((-math.cos(a) * math.cos(b), -math.sin(a) * math.cos(b), math.sin(b)))
STILL = Cam(EYE, EYE + _dir(BACK, UP), MM)                            # what the staging is laid out on: it never moves. The camera that films it leans after the tug, late
def put(x, y, d, cam=STILL):
    """the point that is at (x, y) on the page (widths from the middle, up +), d along the way we look"""
    q = 36 / cam.mm; return cam.eye + d * (cam.f + cam.r * x * q + cam.u * y * q)
def page(p, cam=STILL):
    v = np.asarray(p, float) - cam.eye; d = v @ cam.f; return np.stack([v @ cam.r / d, v @ cam.u / d], -1) * cam.mm / 36, d
def gone(t): return V * t                                             # how far the tunnel has gone past
# ------------------------------------------------------------------ the tug
_x = flow((0, .16), (.9, .150), (1.15, .180), (1.7, .185), (2.35, .160), (2.65, .190), (3.0, .165), (3.18, .140), (3.36, .150), (3.50, .290), (3.75, .300), (4.05, .225), (4.3, .250), (5., .215), (6., .200))
_y = flow((0, -.030), (.62, -.026), (.88, -.045), (1.08, .112), (1.24, .145), (1.5, .135), (2.05, .078), (2.28, .076), (2.40, .086), (2.58, -.090), (2.74, -.118), (2.92, -.105), (3.16, -.005), (3.32, .004), (3.48, -.050), (3.75, -.060), (4.04, -.028), (4.18, .000), (4.25, .017), (4.38, .011), (4.6, .015), (5.2, 0.), (6., -.012))
_roll = flow((0, 10), (.6, 2), (.88, -18), (1.10, 62), (1.26, 94), (1.55, 98), (2.2, 66), (2.40, 46), (2.58, 160), (2.74, 196), (3.0, 202), (3.28, 190), (3.46, 134), (3.7, 116), (4.02, 126), (4.18, 92), (4.34, 76), (4.8, 66), (5.25, 40), (5.55, 62), (5.8, 46), (6., 50))
SC = D3 + .01                                                         # the scrape
def arms(t):
    """(left, right): folded back, until the right one is caught. From then on nothing holds it: it is thrown out, swings, and is dragged back by the way"""
    u = t - SC; return (0., 0. if u <= 0 else sm(0, .09, u) * (.62 + .95 * math.exp(-u / .42) * math.cos(TAU * (u - .10) / .50) + .22 * math.sin(TAU * u / .31)))
_deep = flow((0, .222), (6., .222))
def tug(t):
    """where it is and its axes. The nose goes first, a tenth of a second before the body does"""
    at = put(_x(t), _y(t), _deep(t)); h = .05; vy = (_y(t + .10 + h) - _y(t + .10 - h)) / (2 * h); vx = (_x(t + .10 + h) - _x(t + .10 - h)) / (2 * h)
    pitch = math.radians(34) * math.tanh(vy * 1.5); yaw = math.radians(16 + 10 * math.tanh(vx * 2.)); return at, rot((math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)), _roll(t))
# ------------------------------------------------------------------ the mouth: on the page, and how far off
RB = .150                                                             # half its thickness
_hx = flow((0, -.33), (1.2, -.30), (1.84, -.310), (2.05, -.262), (2.3, -.315), (2.75, -.305), (2.94, -.325), (3.08, -.24), (3.18, -.10), (3.28, -.01), (3.42, .02), (3.66, .012), (3.9, -.10), (4.3, -.262), (4.7, -.285), (4.98, -.200), (5.2, -.245), (5.45, -.238), (5.75, -.200), (6., -.150))
_hy = flow((0, .01), (1.2, -.03), (1.9, -.06), (2.3, -.03), (2.75, -.10), (2.94, -.13), (3.10, -.09), (3.28, -.012), (3.42, -.004), (3.66, 0.), (3.95, -.01), (4.6, -.02), (5.1, -.03), (5.5, -.02), (6., -.005))
_hd = flow((0, .86), (1.2, .70), (1.84, .71), (2.05, .58), (2.3, .72), (2.75, .69), (2.94, .71), (3.08, .55), (3.18, .39), (3.28, .30), (3.42, .272), (3.66, .285), (3.9, .40), (4.3, .66), (4.7, .66), (4.98, .57), (5.2, .60), (5.45, .56), (5.75, .44), (6., .340))
SHUTS = LU + .02                                                      # it opens wide as it comes, has its teeth round their tail for a quarter of a second, and shuts on nothing, over five frames
def gape(t, k):
    """how far ring k of its mouth (0 the outermost) is open"""
    g = 1. + .25 * sm(0, 1.6, t) - .15 * sm(1.95, 2.2, t); g += .90 * sm(2.92, 3.18, t); g *= 1 - sm(SHUTS + .008 * k, SHUTS + .20 + .008 * k, t); return min(g + 1.15 * sm(LU + .42, LU + .95, t) + .80 * sm(5.25, 5.95, t), 1.6)        # wider than 1.6 the skin behind shows between its outer rings
def head(t): return put(_hx(t), _hy(t), _hd(t))
def spine(t):
    """its middle, head first"""
    h = head(t); cam_ = unit(STILL.eye - h); face = unit(mix(np.array((.25, 1., 0.)), cam_, .42)); w = lambda a, p, f: a * math.sin(TAU * (t / p + f)); L = 1.0
    A = [h, h - face * .16, h - face * .36 + np.array((-.02, 0, .05)), h + np.array((-.10 + w(.02, 2.3, 0), -.62, .20 + w(.03, 1.9, .3))), h + np.array((-.05, -1.0, .42 + w(.05, 2.3, .1))), h + np.array((.15, -1.6, .50)), h + np.array((.25, -2.6, .1))]
    return np.array(A), face
# ------------------------------------------------------------------ what hangs in the way
class Ring:
    """one ring that has come loose, or what is left of it. at: where its middle is when the clock says `when` (it stands in the tunnel, and goes by with it); n: the way through it; R, thick, wide; a0, a1: from where to where round it there is anything (degrees, 0 the side towards us, 90 the top); smash: the second at which it bursts"""
    def __init__(s, at, when, n, R, a0=0., a1=360., thick=.055, wide=TH, smash=None, up=(0, 0, 1)):
        s.at, s.when, s.R, s.a0, s.a1, s.thick, s.wide, s.smash = np.array(at, float), when, R, math.radians(a0), math.radians(a1), thick, wide, smash
        n = unit(n); u = np.array(up, float); s.up = unit(u - n * (u @ n)); m = np.cross(s.up, n); s.m = m if m[0] > 0 else -m; s.n = n
    drift = 1.                                                        # a loose ring may drift along: before `when` it comes at this share of V, after it at V (the tug has struck it)
    def mid(s, t): return s.at - np.array((0, (gone(t) - gone(s.when)) * (s.drift if t < s.when else 1.), 0))
    def point(s, t, deg, r=None): a = math.radians(deg); r = s.R if r is None else r; return s.mid(t) + r * (math.cos(a) * s.m + math.sin(a) * s.up)
def turned(deg, tilt=0.): a, b = math.radians(deg), math.radians(tilt); return np.array((math.sin(a) * math.cos(b), math.cos(a) * math.cos(b), math.sin(b)))
def by_top(x, y, d, when, n, R, deg=90., **k):
    """a ring whose edge at `deg` is at (x, y) of the page, d off, at second `when`"""
    q = Ring((0, 0, 0), when, n, R, **k); a = math.radians(deg); q.at = put(x, y, d) - R * (math.cos(a) * q.m + math.sin(a) * q.up); return q
O1 = by_top(.19, .020, .55, D1, turned(35), .35, smash=S1)
O2 = by_top(.20, .035, .36, D2, turned(20, -12), .42, deg=268., a0=165., a1=292., smash=3.11)
O3 = by_top(_x(D3), .004, .245, D3, turned(14), .27, deg=6., a0=22., a1=350., smash=S2)
RINGS = [O1, O2, O3]
for _r, _d, _c, _l in zip(RINGS, (0., 1., 2.), (1., 0., 0.), (0., 0., .95)): _r.d, _r.core, _r.line = _d, _c, _l                  # d: the colour of the place it hangs in: it does not change as it goes by, we come to it. core: see shards.py
O3.drift = .42
class Burst:
    """what a ring becomes. cuts: where it breaks (degrees). ways: for each piece (x, y, d, s, axis, turn): it is at (x, y) of the page, d off, s seconds after the blow, and turns `turn` degrees a second about `axis`; it keeps on like that. small: how many blocks fly from the place that was hit, `at` degrees round it"""
    def __init__(b, r, cuts, ways, small=16, at=90., spread=40., seed=5, pale=.75):
        b.r, b.t, b.cuts, b.ways, b.at, b.pale = r, r.smash, cuts, ways, at, pale; g = np.random.default_rng(seed); n = small
        b.w = np.radians(at + spread * (2 * g.random(n) - 1)); b.size = .018 + .034 * g.random(n) ** 2; b.along = (g.random(n) - .5) * r.wide * .7; b.wide = r.wide * (.18 + .34 * g.random(n)); b.thick = r.thick * (.35 + .6 * g.random(n)); b.out = .45 + .90 * g.random(n) ** 1.4; b.fwd = -.10 + .62 * g.random(n); b.rnd = g.normal(size=(n, 3)); b.ax = g.normal(size=(n, 3)); b.om = np.radians(240 + 520 * g.random(n))
    def base(b, d=0., **k): r = b.r; return Q.arc(r.mid(b.t), r.n, r.up, r.R, 0, 360, r.thick, r.wide, seed=11 + 7 * RINGS.index(r), d=d, e1=r.m, core=r.core, line=r.line, **k)
    def rows(b, t, d):
        u = t - b.t; o = []; hit = 1 + b.pale * math.exp(-(u / .055) ** 2); q0 = b.base(d, bright=hit)
        for i, (c0, c1, way) in enumerate(zip(b.cuts, b.cuts[1:], b.ways)):
            q = list(q0); q[15], q[16] = math.radians(c0), math.radians(c1); q[20:24] = Q._bound(q); g = Q.middle(q); x, y, z, s, ax, om = way; v = (put(x, y, z) - g) / s; o += Q.moved(Q.torn(q, 50 + 9 * i + round(b.at), reach=.05), g, Q.turn(ax, math.radians(om) * u), v * u, fast=float(np.linalg.norm(v)) / 24 / 1.5 / max(page(g + v * u)[1], .1))
        push = unit(head(b.t + .02) - head(b.t - .10) + np.array((0, .02, 0)))
        for i in range(len(b.w)):
            e = math.cos(b.w[i]) * b.r.m + math.sin(b.w[i]) * b.r.up; q = list(q0); h = b.size[i] / b.r.R; q[15], q[16] = b.w[i] - h / 2, b.w[i] + h / 2; q[13] = q[12] + b.thick[i]; q[14] = b.wide[i] / 2
            for c in range(3): q[c] += b.r.n[c] * b.along[i]
            q[20:24] = Q._bound(q); g = Q.middle(q); v = e * b.out[i] + push * b.fwd[i] + .16 * b.rnd[i]; o += Q.moved([q], g, Q.turn(b.ax[i], b.om[i] * u), v * u, fast=1., lamp=.5)
        return o
B1 = Burst(O1, (0, 46, 82, 118, 160, 205), ((-.66, -.60, .30, .52, (.3, 1., .5), 55), (-.42, .36, .30, .60, (1., -.3, .6), -62), (-.10, -.50, .30, .60, (-.4, .6, 1.), 66), (.06, -.62, .42, .68, (.2, -1., .4), 45), (.25, -.62, .70, .85, (.5, .4, -1.), 40)), at=92., spread=34., small=20, seed=5)
B3 = Burst(O2, (165, 198, 230, 262, 292), ((-.80, .30, .40, .32, (.3, 1., .2), 150), (-.62, .62, .34, .30, (1., .2, .5), -170), (-.34, .72, .32, .30, (.2, .6, 1.), 160), (-.05, .70, .36, .34, (-.5, 1., .3), -140)), at=236., spread=24., small=8, seed=3, pale=0.)
B2 = Burst(O3, (22, 70, 128, 190, 262, 350), ((-.52, .44, .33, .60, (.2, 1., .4), 58), (-.08, .60, .42, .56, (1., .1, .3), -62), (.44, .47, .60, .78, (.3, -.8, .5), 45), (.06, -.60, .42, .58, (-.6, .4, 1.), 60), (-.58, -.60, .33, .56, (.1, 1., -.6), -64)), at=200., spread=150., small=14, seed=8)
SCRAPE = Sparks(seed=6, n=300, t0=D3 - .055, t1=D3 + .065, at=lambda t: O3.point(t, 358, O3.R - .018), vel=(0, -V, 0), aim=(.25, -1., -.35), cone=(30, 14), side=(0, 0, 1), speed=(.12, 1.1), life=(.06, .30), g=(0, 0, -.5), carry=.6, size=.0010)
BURSTS = {id(O1): B1, id(O2): B3, id(O3): B2}
# ------------------------------------------------------------------ the camera that films it
def _late(f, t, by=.26, over=.30):
    """a thing as somebody sees it who is late: its mean over the last while"""
    q = np.linspace(0, 1, 9); return float(np.mean([f(max(t - by - over * (a - .5), 0.)) for a in q]))
def camera(t):
    y, x = _late(_y, t), _late(_x, t); sw = .004 * math.sin(TAU * t / 3.7) + sum(k * math.exp(-(t - u) / .10) * math.cos(TAU * (t - u) / .24) for u, k in ((S1, .012), (SHUTS + .14, .014), (S2, .012)) if t >= u); j = (t - SC) * 24; jump = (.024, -.016)[int(j)] if 0 <= j < 2 else 0.; near = .0035 * sm(5.3, 5.95, t); sw += jump + near * math.sin(TAU * t * 7.3); eye = EYE + np.array((0, .010 * math.sin(TAU * t / 4.3), .05 * y))
    look = eye + STILL.f + STILL.u * (.17 * y * 1.5 + sw) + STILL.r * (.08 * (x - .18) * 1.5 - .6 * jump + near * math.sin(TAU * t * 5.9 + 1)); return Cam(eye, look, MM, roll=-2. + 2.5 * math.sin(TAU * t / 5.1 + .8))
# ------------------------------------------------------------------ the same thing in wire: to get the staging and the rhythm right before anything is cut
def wire(t, W, H):
    cam = camera(t); im = np.zeros((H, W, 3), np.uint8); f = W * cam.mm / 36
    def P(p):
        v = np.atleast_2d(np.asarray(p, float)) - cam.eye; d = v @ cam.f; ok = d > .02; d = np.maximum(d, .02); return np.stack([W / 2 + f * (v @ cam.r) / d, H / 2 - f * (v @ cam.u) / d], -1), d, ok
    def line(p, c, w=1, close=False):
        q, d, ok = P(p); q = np.clip(q, -9999, 9999); n = len(q)
        for i in range(n if close else n - 1):
            a, b = i, (i + 1) % n
            if ok[a] and ok[b]: cv2.line(im, tuple(int(v) for v in q[a]), tuple(int(v) for v in q[b]), c, w, cv2.LINE_AA)
    def fill(p, c):
        q, d, ok = P(p)
        if ok.all(): cv2.fillPoly(im, [np.clip(q, -9999, 9999).astype(np.int32)], c)
    a = np.linspace(0, TAU, 72); at = gone(t) / S
    for k in range(-14, 8):
        y = (k - (at % 1)) * S; line(np.stack([np.cos(a), 0 * a + y, np.sin(a)], -1), (44, 30, 60) if round(k + math.floor(at)) % 3 else (110, 34, 66))
    jobs = []
    X, face = spine(t); q = np.linspace(0, 1, 40); s = np.linspace(0, 1, len(X)); C = np.stack([np.interp(q, s, X[:, c]) for c in range(3)], -1)
    def mouth():
        for c in C[::-2]:
            p, d, ok = P(c)
            if ok[0]: cv2.circle(im, tuple(int(v) for v in p[0]), max(int(f * RB / d[0]), 1), (60, 30, 70), 1, cv2.LINE_AA)
        h = head(t); u = unit(np.cross(face, (0, 0, 1))); v = np.cross(u, face); g = [gape(t, k) for k in (0, 6)]; D = RB * (1.12 + .30 * min(g[0], 1) + .06 * max(g[0] - 1, 0)); ring = lambda r: h + r * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v)
        fill(ring(D), (120, 20, 60)); fill(ring(D * .92), (30, 8, 18)); line(ring(D * (.7 + .15 * min(g[0], 2) * .6)), (200, 60, 110)); hole = D * np.interp(g[1], (0, 1, 2), (.02, .31, .57)); line(ring(hole * 1.5), (200, 60, 110)); fill(ring(hole), (0, 0, 0)); line(ring(hole), (240, 200, 200))
    jobs.append((np.linalg.norm(head(t) - cam.eye), mouth))
    for r in RINGS:
        if r.smash and t > r.smash + .5: continue
        b = np.linspace(r.a0, r.a1, 60); c = r.mid(t); e = np.cos(b)[:, None] * r.m + np.sin(b)[:, None] * r.up; hot = r.smash and t >= r.smash
        def one(r=r, c=c, e=e, hot=hot):
            for s_ in (-.5, .5):
                o, i = c + e * r.R + r.n * r.wide * s_, c + e * (r.R - r.thick) + r.n * r.wide * s_
                for k in range(len(e) - 1): fill(np.array([o[k], o[k + 1], i[k + 1], i[k]]), (150, 90, 40) if not hot else (255, 60, 60))
                line(o, (240, 180, 90)); line(i, (240, 180, 90))
            o0, o1 = c + e * r.R - r.n * r.wide * .5, c + e * r.R + r.n * r.wide * .5
            for k in range(0, len(e), 4): line(np.array([o0[k], o1[k]]), (150, 110, 60))
        d_ = np.linalg.norm(c + e * r.R - cam.eye, axis=1); jobs.append((float(np.median(d_)), one))
    p0, R = tug(t); m = lambda x, y, z: p0 + np.array((x, y, z)) @ R * METRE
    def boat():
        box = lambda x0, x1, y0, y1, z0, z1: [[m(x0, y0, z0), m(x1, y0, z0), m(x1, y1, z0), m(x0, y1, z0)], [m(x0, y0, z1), m(x1, y0, z1), m(x1, y1, z1), m(x0, y1, z1)], [m(x0, y0, z0), m(x1, y0, z0), m(x1, y0, z1), m(x0, y0, z1)], [m(x0, y1, z0), m(x1, y1, z0), m(x1, y1, z1), m(x0, y1, z1)], [m(x0, y0, z0), m(x0, y1, z0), m(x0, y1, z1), m(x0, y0, z1)], [m(x1, y0, z0), m(x1, y1, z0), m(x1, y1, z1), m(x1, y0, z1)]]
        F = []
        for b_, col in ((box(-8, 2, -3.3, 3.3, -2.6, 2.6), (90, 90, 130)), (box(0, 5, -2.7, 2.7, 0, 4.7), (150, 150, 190)), (box(-7.6, -3.2, 3.6, 6.2, 1.2, 3.8), (110, 70, 60)), (box(-7.6, -3.2, -6, -3.8, 1.3, 3.6), (110, 70, 60)), (box(1, 4, -5.4, -4, -3.4, -2.4), (70, 70, 90)), (box(1, 4, 4, 5.4, -3.4, -2.4), (70, 70, 90))): F += [(np.linalg.norm(np.mean(q, 0) - cam.eye), q, tuple(int(v * (.75 + .25 * (i % 3) / 2)) for v in col)) for i, q in enumerate(b_)]
        for _, q, col in sorted(F, key=lambda z: -z[0]): fill(np.array(q), col); line(np.array(q), (10, 10, 14), 1, True)
        l = m(*T.LAMP); q, d, _ = P(l); cv2.circle(im, tuple(int(v) for v in q[0]), 3, (255, 216, 112), -1); ax = aim(t, l); line(np.array([l, l + ax * .16]), (255, 216, 112), 2)
        for y in (-1.65, 1.65): line(np.array([m(-9.4, y, -.4), m(-20, y, -.4)]), (240, 138, 48), 2)
    jobs.append((np.linalg.norm(p0 - cam.eye), boat))
    for _, j in sorted(jobs, key=lambda z: -z[0]): j()
    ev = [n for n, q in (('OVER', D1), ('SMASH', S1), ('UNDER', D2), ('LUNGE', LU), ('GAP', D3), ('SMASH2', S2)) if abs(t - q) < .03]
    if ev: cv2.rectangle(im, (0, 0), (W - 1, H - 1), (255, 255, 255), 2); cv2.putText(im, ev[0], (W - 70, H - 8), 0, .4, (255, 255, 255), 1)
    return im
def _within(v, axis, deg):
    c = float(v @ axis); m = math.cos(math.radians(deg)); return v if c >= m else unit(axis * m + unit(v - axis * c) * math.sin(math.radians(deg)))
def aim(t, l):
    """where the lamp looks, from l"""
    q = sm(5.15, 5.45, t); ahead = unit((.12 + .10 * q * math.cos(6.3 * (t - 5.2)), 1., -.10 + .06 * math.sin(2.1 * t) + .27 * q * math.sin(7.4 * (t - 5.25)))); v = ahead
    for r, deg, a, b in ((O1, 80, D1 - .60, D1 - .17), (O2, 262, D2 - .50, D2 - .09), (O3, 26, D3 - .46, D3 - .08)):
        w = sm(a, a + .14, t) * (1 - sm(b, b + .10, t)); v = unit(mix(v, _within(unit(r.point(t, deg) - l), ahead, 62), w))
    w = sm(LU - .34, LU - .20, t) * (1 - sm(LU - .06, LU + .06, t)); return unit(mix(v, unit(head(t) - l), w))
# ------------------------------------------------------------------ colour: it drains as they go. 0 red-magenta, 1 violet, 2 grey, 3 nearly nothing
drain = flow((0, 0.), (.7, .05), (1.7, .55), (2.3, .95), (3.1, 1.25), (4.1, 1.85), (5.0, 2.3), (6., 3.))
STAGE = (.40, .45, .50, .55)                                          # the same four as bore's `d`, where its light does not depend on it
def _p(*rows): return np.array(rows, np.int64)
B.PALETTE['maw'] = (_p([[0, 0, 1, 13, 13, 9], [0, 0, 1, 3, 3, 9], [0, 0, 1, 8, 8, 9], [0, 0, 1, 1, 8, 9]], [[0, 0, 13, 13, 13, 13], [0, 0, 2, 3, 3, 3], [0, 0, 1, 8, 8, 8], [0, 0, 1, 1, 8, 8]], [[0, 0, 13, 13, 13, 13], [0, 0, 2, 3, 3, 3], [0, 0, 1, 8, 8, 8], [0, 0, 1, 1, 8, 8]]), np.array(STAGE))
RAMPS = _p([[0, 1, 13, 13, 13, 9], [0, 1, 2, 3, 3, 9], [0, 1, 1, 8, 8, 9], [0, 0, 1, 1, 8, 8]],                 # pieces of ring: a flat side
           [[0, 0, 1, 1, 13, 13], [0, 0, 1, 1, 2, 3], [0, 0, 1, 8, 8, 8], [0, 0, 0, 0, 1, 1]],                  # the edge towards the middle
           [[0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 1, 9], [0, 0, 0, 0, 1, 1]],                    # the edge outward
           [[0, 1, 13, 13, 9, 9], [0, 1, 2, 3, 3, 9], [0, 1, 1, 8, 8, 9], [0, 0, 1, 8, 8, 9]])                  # a fresh break
WALL = _p([[0, 0, 1, 2, 2, 2]] * 4, [[0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 1, 1]], [[0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 1, 1]], [[0, 0, 1, 1, 1, 2]] * 4)      # 1 and 2 on 0, never more: it goes by too often (flash.py)
KEYP = unit((.72, .30, .50))                                          # the light the pieces are seen by
KEY = unit(-.55 * STILL.f + .62 * STILL.u - .50 * STILL.r)
AT0 = 97.5
def pieces(t, cam):
    """every ring that hangs in the way, as it is now: whole, torn, or burst"""
    o = []; nx = t + 1 / 24
    for i, r in enumerate(RINGS):
        if r.smash and t >= r.smash:
            if t < r.smash + 1.3: o += BURSTS[id(r)].rows(t, r.d)
            continue
        c = r.mid(t)
        if abs(c[1]) > 3: continue
        a = page(r.point(t, 90), cam)[0] - page(r.point(nx, 90), cam)[0]; fast = float(np.hypot(*a)); whole = r.a1 - r.a0 > TAU - .01
        q = Q.arc(c, r.n, r.up, r.R, math.degrees(r.a0), math.degrees(r.a1), r.thick, r.wide, seed=11 + 7 * i, d=r.d, fast=fast, e1=r.m, core=r.core, line=r.line); o += [q] if whole else Q.torn(q, 31 + i)
    return o
VW = 1.25                                                             # the wall is a few broad pieces of ring, dim, and goes by faster than what hangs in the way: it is only there to be fast
def wall(t):
    """rows for shards.draw: far behind everything"""
    o = []; s = drain(t); y0 = VW * t; gap = .66
    for n in range(math.floor((y0 - 2.6) / gap), math.ceil((y0 + .5) / gap)):
        y = n * gap - y0; g = lambda k: float(B.hs(n, 60 + k)); when = n * gap / VW                    # when: the second at which it goes by us
        if g(0) < .36 + .40 * sm(3.0, 5.0, when) or 2.2 < when < 3.75: continue
        w = .20 + .18 * g(1); up_ = g(2) < .5; e = -14 + 40 * g(3); a0, a1 = (e, 120) if up_ else (-120, e)
        if g(4) < .35: a0, a1 = -120, 120
        q = Q.arc((0, y, 0), (0, 1, 0), (0, 0, 1), 1.06, a0, a1, .07, w, seed=200 + n, d=s, fast=1., bright=(.80 + .35 * g(5)) * (1 - .5 * sm(2., 5., when))); q[24] = 26; o += Q.torn(q, n + 900, reach=.12, cells=(1, 3))
    return o
def flames(pic, cam, at, R, t, power=1.):
    """what pushes: from each of the two nozzles three tongues of E with hard edges. They lick: a new shape every third of a second and the way there in between (a new one every frame is a flicker, flash.py says so)"""
    h, w = pic.Z.shape; T_ = t * 2.7; j = math.floor(T_); q_ = sm(0, 1, T_ - j); g = lambda k: float(B.hs(j, k)) * (1 - q_) + float(B.hs(j + 1, k)) * q_; f = w * cam.mm / 36; m = np.zeros((h, w), np.uint8); far = 0.
    for n, y in enumerate((-1.65, 1.65)):
        b = at + np.array((-9.0, y, -.4)) @ R * METRE; v = unit(b - cam.eye); d0 = -R[0]; side = unit(np.cross(d0, v)); far = max(far, np.linalg.norm(b - cam.eye))
        for k, (ang, long, wide) in enumerate(((0., 1., 1.05), (.10, .62, .62), (-.12, .50, .55))):
            L = METRE * (10.5 + 8. * power) * long * (.90 + .12 * g(n * 3 + k)); d = unit(d0 + side * (ang + .03 * (g(40 + n * 3 + k) - .5))); s = np.linspace(0, 1, 14); hw = METRE * wide * (1 - s) ** .85 * (.72 + .28 * np.minimum(s * 7, 1)); bend = side * (METRE * 1.1 * (g(80 + n * 3 + k) - .5))
            p = b + side * METRE * .55 * np.sign(ang) + d * (L * s)[:, None] + bend * (s ** 2)[:, None]; q = np.vstack([p + side * hw[:, None], (p - side * hw[:, None])[::-1]]) - cam.eye; z = np.maximum(q @ cam.f, .02)
            cv2.fillPoly(m, [np.round(np.stack([w / 2 + f * (q @ cam.r) / z, h / 2 - f * (q @ cam.u) / z], -1) * 16 - 8).astype(np.int32)], 255, cv2.LINE_AA, 4)
    a = (m / 255. * (pic.Z > far)).astype(np.float32)[..., None]; pic.img = pic.img * (1 - a) + LINB[14] * a
def tug_light(cam, s):
    """its body stays low (1, 2, a little 8), so that its flames, its windows and its lamp are the brightest things on it. The 9 is only a line along the edges that face the light (Y.rim, in C3)"""
    low = -.2 * cam.r - .75 * cam.u + .4 * cam.f; return [Y.sun(KEY, .185, 3), Y.sun(-.45 * cam.f + .80 * cam.u - .40 * cam.r, .255, 3), Y.sun(low, .40 * max(1 - s, 0), 13)]
def blank(cam, W, H, ss=B.SS):
    o = B.Pic(); o.W, o.H, o.ss, o.cam = W, H, ss, cam; o.img = np.zeros((H * ss, W * ss, 3), np.float32) + LINB[0]; o.Z = np.full((H * ss, W * ss), 1e9, np.float32); return o
def C3(t, W, H):
    from beast import Beast, draw, light
    cam = camera(t); s = drain(t); at, R = tug(t); lamp = at + np.array(T.LAMP) @ R * METRE; look = aim(t, lamp); cone = B.lamp(lamp, look, 14, 2.2, 1.0, wrap=.0)
    pic = blank(cam, W, H); Q.draw(pic, cam, wall(t), WALL, key=(.75, .45, .3), amb=(.42, .30, .3, .4), fog=.10, ref=.9, halo=0.)
    P, face = spine(t); sb = B.state('maw', d=.40 + .05 * s, at=AT0 + gone(t) / S, gain=0., black=None, glow=0., haze=.08, fill=.7, side=3.2, bend=0., lean=0., ahead=1.2, back=4.5, bright=1.15 - .22 * sm(5.0, 5.6, t)); lead = sm(LU - .32, LU - .20, t) * (1 - sm(LU - .08, LU + .02, t))
    be = Beast(P, RB, side=np.array(cam.eye) - P, gape=[gape(t, k) for k in range(7)], turn=.3 + .22 * t, tilt=(.07 * math.sin(1.7 * t), .07 * math.cos(1.3 * t))); fire = at + np.array((-13., 0, -.4)) @ R * METRE; glow = sm(5.35, 5.8, t); L = [light(fire, 1.15 * glow, .6, 14, aim=head(t) + .42 * RB * cam.r - fire, half=5, soft=10)] if glow > .02 else []
    if lead > .02: L.append(light(lamp, 1.7 * lead, 2.2, 15, aim=head(t) - lamp, half=17, soft=8))
    draw(pic.img, pic.Z, cam, be, st=sb, halo=6, mouth=.46, teeth=1.36, catch=[1.] * 7 if lead > .02 or glow > .02 else None, flank=.12, lights=L)
    Q.draw(pic, cam, pieces(t, cam), RAMPS, lights=[cone], key=KEYP, near=(.27, .40))
    B.beam(pic, cam, lamp, look, half=9, reach=.4, near=.007, end=1.1)
    yaw, pitch, _ = T.aim(at / METRE, R, (lamp + look) / METRE); A = T.state(arm=arms(t), yaw=yaw, pitch=pitch, load=0., left=1., right=1., crew=1.); cm = copy.copy(cam); cm.eye = cam.eye / METRE; h, w = pic.Z.shape
    tail = at / METRE + np.array((-10.5, 0, -.4)) @ R; low = -.2 * cam.r - .75 * cam.u + .4 * cam.f; L = tug_light(cam, s) + [Y.glow_at(tail, 1.1, 3.5, 14, .3)]
    hot, power = SCRAPE.light(t)
    if power > .02: L.append(Y.glow_at(hot / METRE, 1.6 * min(power, 1.), 3.0, 14, .2))
    rgb, a, z = Y.layer([Y.tug(at / METRE, R, A)], cm, L, w, h, ss=1, amb=.09, lines_from=60., pitch=6.5)
    z = np.where(a > 0, z, 1e9).astype(np.float32); rgb = np.ascontiguousarray(rgb, np.float32); q = B.project(cam, at + (.55 * cam.u - .22 * cam.r) * 1., 1920, 1080); Y.rim(rgb, z, q, wide=2.4, inner=0., gap=.8, regs=(9, 3))
    z = z * METRE; K = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    r = max(1, round(5. * w / 1920)); b = cv2.dilate(a, K(r)) * (cv2.erode(np.where(a > 0, z, 1e9).astype(np.float32), K(r)) < pic.Z); pic.img = pic.img * (1 - b[..., None]) + LINB[0] * b[..., None]
    k = a * (z < pic.Z); pic.img = pic.img * (1 - k[..., None]) + rgb * (k > 0)[..., None]; pic.Z = np.where(k > .5, z, pic.Z)
    flames(pic, cam, at, R, t); SCRAPE.draw(pic.img, pic.Z, cam, t)
    x, y = B.project(cam, lamp, w, h); xi, yi = int(np.clip(x, 0, w - 1)), int(np.clip(y, 0, h - 1))
    if pic.Z[yi, xi] > np.linalg.norm(lamp - cam.eye) - 1.6 * METRE: B.flame(pic, cam, lamp, 1., r=5.5, step_=6.)
    return B.done(pic)
