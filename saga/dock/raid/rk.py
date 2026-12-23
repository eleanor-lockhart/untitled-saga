"""rk: the people of the dock and the soldiers on one page, each in axes of its own, lit by the same lamps, printed like the lamp room.

    G = Layers(W, H).add(trace_..., cam, ...)      a set, kept with once(...)
    a = man(CR.BROAD, at, yaw, lamp=1, ...)        one of the six outlines (crew.py) with legs under the coat. R=axes(...) and piv=(0, 0, 1.0): whoever floats turns about their middle
    s = trooper(at, yaw, step=...)                 a soldier (army.py), in any axes
    page(G, cam, [a, s, ...])                      draws them; each has .caps, .lamp, .own, .w(p): a point of the body in the world
    finish(G, cam, bodies, lamps, ...)             light, cut, print; `after`: something laid on the linear page (white lines, beads)"""
import sys, pathlib, math, hashlib
HERE = pathlib.Path(__file__).resolve().parent
import crimson, old, clock
old.use('!shift/common', 'shift/lamps', 'shift/host', 'shift/window', 'designs/round2/anarchist')
from glim import *
import glim
HERE = pathlib.Path(__file__).resolve().parent                                                            # (glim has one too)
def jitdir(*files):
    """compiled code is kept in OUR cache, in a folder named after what is in these files"""
    h = hashlib.md5(b''.join(pathlib.Path(f).read_bytes() for f in files)).hexdigest()[:10]; d = HERE / 'cache/numba' / h; d.mkdir(parents=True, exist_ok=True); numba.config.CACHE_DIR = str(d)
LAMPS, HOST = SHIFT / 'lamps', SHIFT / 'host'
from lroom import put_lamp, handlamp, LI, LG, TI, TG
import crew as CR
jitdir(SAGA / 'burin.py', SHIFT / 'common/props.py', LAMPS / 'glim.py', LAMPS / 'crew.py', HOST / 'army.py', HOST / 'hkit.py', __file__)
import army as AR
from tools import sm, mix, two, keys, blink
SET, SOLD, MEN, STEPM, HANDB = 10, 20, 40, 12, 170                                                                # where materials begin: the set (a lamp on a hook has 5..8), soldiers, workers (12 each), hands
LEGW, BOOTW = 8, 9
# ------------------------------------------------------------------ bodies in any axes. P: the body's own numbers, then its axes (right, forward, up: rows) and its pivot
@njit(**J)
def _loc(x, y, z, P, o): return P[o] * x + P[o + 1] * y + P[o + 2] * z + P[o + 9], P[o + 3] * x + P[o + 4] * y + P[o + 5] * z + P[o + 10], P[o + 6] * x + P[o + 7] * y + P[o + 8] * z + P[o + 11]
@njit(fastmath=True)
def man_sd(x, y, z, P):
    a, b, c = _loc(x, y, z, P, 80); d, m = CR.crew_sd(a, b, c, P)
    if c < 1.25 and P[92] > 0:
        w = 1. if P[92] < 1.5 else P[CR.BULK] * .92                                   # legs=2: as narrow as the coat they are in, or the round top of the thigh comes out of it at the hip
        for q in range(2):
            g = 1. if q == 0 else -1.; k = 28 + 3 * q; f = 34 + 3 * q
            t = cap(a, b, c, P[4] + g * .088 * w, P[5], P[6] - .04, P[k] * w, P[k + 1], P[k + 2], .112 * w, .092 * w); t = smin(t, cap(a, b, c, P[k] * w, P[k + 1], P[k + 2], P[f], P[f + 1], P[f + 2] + .02, .092 * w, .078), .04)
            if t < d: d = t; m = LEGW
            t = cap(a, b, c, P[f], P[f + 1] - .035, P[f + 2] - .035, P[f] + g * .012, P[f + 1] + .150, P[f + 2] - .045, .062, .050)
            if t < d: d = t; m = BOOTW
    return d, m
@njit(fastmath=True)
def man_ph(x, y, z, m, P):
    a, b, c = _loc(x, y, z, P, 80)
    if m >= LEGW: return c * 118 + a * 12
    return CR.crew_ph(a, b, c, m, P)
@njit(fastmath=True)
def sol_sd(x, y, z, P): a, b, c = _loc(x, y, z, P, 16); return AR._body(-a, -b, c, P)
@njit(fastmath=True)
def sol_ph(x, y, z, m, P): a, b, c = _loc(x, y, z, P, 16); return AR._lines(-a, -b, c, 0., 0., 0., m, P)
tracer('man', 'man_sd', 'man_ph', globals()); tracer('sol', 'sol_sd', 'sol_ph', globals())
def axes(yaw=0., pitch=0., roll=0., R0=None):
    """the body's right, forward and up as rows. degrees: yaw turns to their left; pitch tips the head back (+) ; roll tips it to their right (+)"""
    y, p, r = math.radians(yaw), math.radians(pitch), math.radians(roll); X = np.array([math.cos(y), math.sin(y), 0.]); Y = np.array([-math.sin(y), math.cos(y), 0.]); Z = np.array([0, 0, 1.])
    Y, Z = Y * math.cos(p) + Z * math.sin(p), Z * math.cos(p) - Y * math.sin(p); X, Z = X * math.cos(r) - Z * math.sin(r), Z * math.cos(r) + X * math.sin(r); R = np.array([X, Y, Z]); return R if R0 is None else R @ R0
def spin(R, axis, a):
    """turned by a (radians) about an axis of the world"""
    u = np.asarray(axis, float); u = u / np.linalg.norm(u); c, s = math.cos(a), math.sin(a); K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]]); return R @ (np.eye(3) + s * K + (1 - c) * K @ K).T
def upto(up, fwd):
    """axes from which way is up and roughly which way is forward"""
    z = np.asarray(up, float); z = z / np.linalg.norm(z); y = np.asarray(fwd, float); y = y - z * (y @ z); y /= np.linalg.norm(y); return np.array([np.cross(y, z), y, z])
class Body:
    def w(s, p): return s.at + s.s * ((np.asarray(p, float) - s.piv) @ s.R)
    def inv(s, p): return s.R @ (np.asarray(p, float) - s.at) / s.s + s.piv
    def draw(s, G, cam):
        c = np.array([((s.lo, s.hi)[a][0], (s.lo, s.hi)[b][1], (s.lo, s.hi)[d][2]) for a in (0, 1) for b in (0, 1) for d in (0, 1)]); c = (c - s.piv) @ s.R; G.add(s.fn, cam, s.P, tuple(c.min(0)), tuple(c.max(0)), s.at, 0., s.s, s.base, s.own)
def man(kind, at=(0, 0, 0), yaw=0., R=None, piv=(0, 0, 0), n=1, lamp=1, lit=1., legs=1, tail=(.05, 0.), scale=None, **pose):
    """at: where the pivot is in the world. n: 1.. which one (their materials and their owner number). lit: how brightly their lamp burns"""
    b = Body(); b.kind, b.s = kind, scale or CR.SCALE[kind]; b.R = axes(yaw) if R is None else R; b.at, b.piv = np.asarray(at, float), np.asarray(piv, float); P = CR.worker(kind, lamp=lamp, tail=tail, **pose); b.P = np.concatenate([P[:80], b.R.ravel(), b.piv, [legs]]); b.fn = trace_man; b.base = MEN + STEPM * (n - 1); b.own = n; b.lit = lit
    b.lo, b.hi = (-.95, -.98, -.06), (.95, 1.0, 2.35); g = lambda i, d=(0, 0, 0): b.w(P[i:i + 3] + np.asarray(d)); b.g = g; s, w = b.s, P[CR.BULK]; o = n; sh = lambda i: b.w(P[i:i + 3] * (w, 1, 1)); hr = (.19, .14, .15, .16, .15, .12)[kind] * s
    c = [[*g(4, (0, 0, -.42)), *g(7), .21 * s * w, .165 * s * w, o], [*sh(10), *sh(13), .07 * s, .07 * s, o], [*g(40), *g(40, (0, 0, .02)), hr, hr, o], [*sh(10), *g(16), .07 * s, .06 * s, o], [*g(16), *g(22), .06 * s, .045 * s, o], [*sh(13), *g(19), .07 * s, .06 * s, o], [*g(19), *g(25), .06 * s, .045 * s, o]]
    if legs: c += [[*g(4, (.088, 0, -.05)), *g(28), .11 * s, .09 * s, o], [*g(28), *g(34), .09 * s, .075 * s, o], [*g(4, (-.088, 0, -.05)), *g(31), .11 * s, .09 * s, o], [*g(31), *g(37), .09 * s, .075 * s, o]]
    if kind == CR.TALL: c.append([*g(40, (0, 0, -.06)), *g(40, (0, 0, .14)), .15 * s, .15 * s, o])
    if kind == CR.BRIM: c.append([*g(40, (-.20, 0, .05)), *g(40, (.20, 0, .05)), .07 * s, .07 * s, o])
    b.caps = c; b.lamp = b.w(P[47:50]) if lamp else None; b.top = b.R[2]; b.chest = g(7); b.head = g(40); b.hr, b.hl = g(22), g(25); return b
def trooper(at=(0, 0, 0), yaw=0., R=None, piv=(0, 0, 0), k=0, step=0., walk=1., lamp=1., turn=0., nod=0., scale=1.):
    """yaw as for everybody here: 0 faces +y, + to its left"""
    b = Body(); b.kind, b.s = -1, scale; b.R = axes(yaw) if R is None else R; b.at, b.piv = np.asarray(at, float), np.asarray(piv, float); b.P = np.concatenate([AR.one(yaw=180, step=step, walk=walk, lamp=lamp, turn=turn, nod=nod), b.R.ravel(), b.piv]); b.fn = trace_sol; b.base = SOLD; b.own = 100 + k; b.lit = lamp; b.lo, b.hi = (-.42, -.48, -.02), (.42, .52, 1.88); s = scale; o = b.own
    b.caps = [[*b.w((0, 0, .30)), *b.w((0, 0, 1.38)), .235 * s, .165 * s, o], [*b.w((-.17, 0, 1.42)), *b.w((.17, 0, 1.42)), .08 * s, .08 * s, o], [*b.w((0, 0, 1.64)), *b.w((0, 0, 1.70)), .12 * s, .12 * s, o]]; b.lamp = b.w((0, .30, 1.245)); b.top = b.R[2]; b.chest = b.w((0, 0, 1.3)); b.head = b.w((0, 0, 1.66)); return b
def page(G, cam, bodies):
    for b in bodies: b.draw(G, cam)
    return G
# ------------------------------------------------------------------ light that is not a lamp's
@njit(parallel=True, fastmath=True, cache=True)
def _glows(M, Z, N, A, O, C, W, H, Q, L):
    """each soldier's own lamp on itself (army._glow). Q: a row for each: the body's numbers, its axes, pivot, place, scale, owner"""
    for j in prange(H):
        for i in range(W):
            o = O[j, i]; m = M[j * 2, i * 2]
            if m < SOLD or m >= SOLD + 6 or o < 100: continue
            k = o - 100
            if k >= Q.shape[0]: continue
            u, v = (i * 2 + .5 - W) / (2 * W), (H - j * 2 - .5) / (2 * W); dx = C[3] * C[12] + C[6] * u + C[9] * v; dy = C[4] * C[12] + C[7] * u + C[10] * v; dz = C[5] * C[12] + C[8] * u + C[11] * v; n = ln(dx, dy, dz); t = Z[j * 2, i * 2] / n; P = Q[k]; s = 1 / P[31]
            x, y, z = (C[0] + dx * t - P[28]) * s, (C[1] + dy * t - P[29]) * s, (C[2] + dz * t - P[30]) * s; a, b, c = _loc(x, y, z, P, 16); nx, ny, nz = N[j, i, 0], N[j, i, 1], N[j, i, 2]; p = P[16] * nx + P[17] * ny + P[18] * nz; q = P[19] * nx + P[20] * ny + P[21] * nz; r = P[22] * nx + P[23] * ny + P[24] * nz
            L[j, i, 0] += AR._glow(-a, -b, c, -p, -q, r, m - SOLD, P[7]) * (.45 + .55 * A[j, i]) * P[32]
def glows(G, cam, soldiers, L, k=1.):
    if not soldiers: return
    n = max(b.own - 100 for b in soldiers) + 1; Q = np.zeros((n, 33)); Q[:, 31] = 1.
    for b in soldiers: Q[b.own - 100] = np.concatenate([b.P, b.at, [b.s, b.own, k]])[[*range(28), 28, 29, 30, 31, 33]]
    _glows(G.M, G.Z, G.N, G.A, G.O, cam.row(), G.W, G.H, Q, L)
# ------------------------------------------------------------------ the printer
WHITE = [0, 1, 2, 8, 9, 10]
RAMP = {SOLD + AR.HELM: [0, 1, 8, 9, 10, 10], SOLD + AR.COAT: ([0, 0, 0, 1, 8, 9], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14]), SOLD + AR.GLOVE: [0, 0, 1, 8, 9], SOLD + AR.IRON: [0, 0, 1, 8], SOLD + AR.GLASS: [0, 1, 10, 10], SOLD + AR.BOOT: ([0, 0, 1, 8], [0, 0, 1, 2, 14]),
        LI: ([0, 0, 1, 8, 9], [0, 0, 1, 14], [0, 0, 1, 14]), LG: ([0, 14, 15],), TI: ([0, 0, 1, 8, 9], [0, 0, 1, 14], [0, 0, 1, 15]), TG: ([0, 15, 15],)}
CLOTHC, HEADC = [0, 0, 1, 2, 8, 9, 10], [0, 0, 1, 2, 8, 9, 10]                                             # a worker in white light
MAN = {CR.COATW: (CLOTHC, [0, 0, 1, 2, 14, 14], [0, 0, 1, 2, 14, 15]), CR.HEADW: (HEADC, [0, 0, 1, 2, 14, 14], [0, 0, 1, 2, 14, 15]), CR.DARKW: ([0, 0, 1, 2, 8], [0, 0, 1, 2, 14], [0, 0, 1, 2, 15]), CR.SCARFW: ([0, 1, 2, 8, 9, 10], [0, 0, 2, 14, 14], [0, 0, 2, 14, 15]), CR.HANDW: ([0, 1, 2, 9, 10], [0, 1, 2, 14, 14], [0, 1, 2, 14, 15]),
       CR.PLATEW: ([0, 1, 8, 9, 10], [0, 1, 8, 14, 14], [0, 1, 8, 14, 15]), CR.WLI: ([0, 0, 1, 8], [0, 0, 1, 14], [0, 0, 1, 14]), CR.WLG: ([0, 14, 15],), LEGW: ([0, 0, 1, 2, 8, 9], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14]), BOOTW: ([0, 0, 1, 8], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14])}
def heart(G, cam, T, mats, core=.62):
    """a lamp's glass as in the lamp room (R5, R8): yellow in the middle, orange where it turns away. Both fade when it goes out"""
    s = np.isin(G.M, mats)
    if not s.any(): return
    j, i = np.nonzero(s); n = G.N[j // 2, i // 2]; d = cam.f * cam.mm / 36 + ((i + .5) / G.w - .5)[:, None] * cam.r + ((G.h / 2 - j - .5) / G.w)[:, None] * cam.u; d /= np.linalg.norm(d, axis=1, keepdims=True); c = np.clip(-(n * d).sum(1), 0, 1); T[j, i] *= .5 + .5 * np.clip((c - core) / (1 - core) * 1.25, 0, 1)
def finish(G, cam, bodies, lamps, ramps, amb=.05, rimk=1.3, caps=(), lit={}, over=None, after=None, pitch=6.5, blur=.7, shoulder=True, weave=True, gk=1., nocaps=(), back=0, core=.62):
    """lamps: glim.lantern rows. The lamps people carry are lit by b.lit. over(L): more light on the small page. after(img, Z): on the big linear page"""
    W, H = G.W, G.H; L = np.zeros((H, W, 3), np.float32); c = [q for b in bodies if b not in nocaps for q in b.caps] + list(caps); shine(G.M, G.Z, G.N, G.A, G.O, cam.row(), W, H, np.array(lamps, float).reshape(-1, 20), np.array(c, float).reshape(-1, 9), amb, rimk, L)
    if over is not None: over(L)
    k = blur * H / 540
    if k > .3: L = soft(G.M, L, k)
    glows(G, cam, [b for b in bodies if b.kind < 0], L, gk); R = {**RAMP, **{m + SET if m < SET else m: r for m, r in ramps.items()}}; g = {LG: 1., TG: 1.}; g.update(lit)
    for b in bodies:
        if b.kind >= 0: R.update({b.base + m: r for m, r in MAN.items()}); g[b.base + CR.WLG] = max(.999 * min(b.lit, 1.), .02)
    inks = Inks(R, {m: v for m, v in g.items() if v > 0}); T, K = tones(G, L, inks, shoulder, weave); T = np.minimum(T, .9999, out=T); heart(G, cam, T, [LG] + [b.base + CR.WLG for b in bodies if b.kind >= 0], core)
    def last(im): im[G.M < 0] = burin.LIN[back]; return im if after is None else after(im, G.Z)
    return print_(G, T, K, inks, pitch, after=last)
def stage(W, H, cam, fn, P, lo, hi):
    """a set by itself on a new page"""
    return Layers(W, H).add(fn, cam, np.asarray(P, float), lo, hi, base=SET, owner=0)
_keep = {}
def once(key, f):
    """what stands still is worked out once for each size"""
    if key not in _keep: _keep[key] = f()
    return _keep[key]
def flame(p, power=1.17, reach=.36, cls=E_, holder=-9, axis=(0, 0, 1), **k): return lantern(p, power, cls, k.pop('hood', 0.), reach, holder, axis, **k)
def wash(p, power, reach, cls=0, only=ALL, wrap=.1): return lantern(p, power, cls, -1., reach, only=only, wrap=wrap)            # light with no shadows and no lantern round it
