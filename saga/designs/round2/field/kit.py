"""The cargo field: what floats in it, and how it is drawn. Metres; x right, y away, z up only for the camera's sake.

Nothing here rests on anything, so nothing is drawn as one scene. A picture is a list of separate things, each with its own axes (`thing`), and
`draw` finds each one in its own window of the page. The standard is not a box but an axle: every container, whatever its shape, has a post at each
end of its long axis (its x), disc to disc 13.8 m, and that is what a tug, a gantry or the next container takes hold of.

    cargo(kind, x, y, z, s)   kind DRUM TANKS POD SLAB NET PIPES -> (distance, material); s is a seed for its paint
    gantry(x, y, z, A)        a balance beam that hands containers out and in, two at a time; see its docstring"""
import sys, os, math, pathlib
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE), str(ROOT / 'saga')]
os.environ.setdefault('NUMBA_NUM_THREADS', '12')
import numpy as np, cv2
from numba import njit, prange
import burin, tug as TUG
from burin import Cam, ln, clamp, smin, smax, box, cyl, cap, h2, vn, LIN
from tug import tug_pose, beam, LAMP, LOAD
OUT = ROOT / 'out/designs2'; WIP = OUT / 'wip/field'; WIP.mkdir(parents=True, exist_ok=True)
DRUM, TANKS, POD, SLAB, NET, PIPES = range(6); TUGK, GANTRY, SPINE, HULK, LINE, ENGINE = 10, 11, 12, 13, 14, 15
# materials: 0-9 the tug's; then
C0, C1, C2, C3, C4, STEEL, RETRO, DISC, ROCK, CORD, G0, G1, G2, HP, HQ, HD, HE, LIT, PLANET, STAR = range(10, 30)
RAMPS = {**TUG.RAMP, C0: [0, 1, 2, 14, 14], C1: [0, 1, 2, 3, 3], C2: [0, 1, 8, 9, 10], C3: [0, 1, 2, 8, 9], C4: [0, 1, 1, 2, 3], STEEL: [0, 1, 2, 8, 9], RETRO: [0, 1, 2, 14, 14], DISC: [0, 1, 2, 14, 14], ROCK: [0, 1, 2, 3, 8], CORD: [0, 1, 8, 9],
         G0: [0, 1, 2, 14, 14], G1: [0, 1, 2, 8, 9], G2: [0, 1, 2], HP: [0, 1, 2, 8, 9, 10], HQ: [0, 1, 2, 3, 8], HD: [0, 1, 1, 2], HE: [0, 1, 2, 14, 14], LIT: [14, 14], PLANET: [0, 1, 2, 14], STAR: [9, 9]}
R = np.zeros((40, 8), np.int64); NR = np.full(40, 2, np.int64); OWN = np.zeros(40, np.int64)
for k_, v_ in RAMPS.items(): R[k_, :len(v_)] = v_; NR[k_] = len(v_)
OWN[TUG.OWN + [LIT, STAR, PLANET]] = 1; GLOW = np.zeros(40, np.int64); GLOW[TUG.OWN + [LIT]] = 1
CAPT = np.full(40, 9.); CAPT[[C0, C1, C4, G0, HE, TUG.PATCH, TUG.ARM]] = .77; CAPT[[RETRO, DISC]] = .77; CAPT[[HP, TUG.HULL]] = .93

@njit(fastmath=True)
def hyp(a, b): return math.sqrt(a * a + b * b)
@njit(fastmath=True)
def paint(s): q = h2(s * 3.1, s * 1.7 + 2.); return C0 if q < .34 else (C1 if q < .54 else (C2 if q < .74 else (C3 if q < .92 else C4)))
@njit(fastmath=True)
def ngon(y, z, n, r):
    """distance across to an n-sided prism wall of inradius r"""
    w = 2 * math.pi / n; a = math.atan2(z, y); a -= math.floor(a / w + .5) * w; return hyp(y, z) * math.cos(a) - r
@njit(fastmath=True)
def cargo(kind, x, y, z, s):
    ax = abs(x); r = hyp(y, z); m = paint(s); d = 1e9
    bd = max(ax - 7.1, r - 4.7)
    if bd > 2.: return bd, m
    if kind == DRUM:
        d = cyl(y, z, x, 2.35, 5.3, .55); t = max(abs(r - 2.42) - .13, abs(ax - math.floor(ax / 2.2 + .5) * 2.2) - .16)
        if ax < 4.9:
            if t < d: d = t; m = STEEL
        if ax > 2.45 and ax < 4.15 and x > 0: m = C2 if m == C0 else C0                                             # which family, told by a painted band
    elif kind == TANKS:
        u = x - clamp(math.floor(x / 3.7 + .5), -1., 1.) * 3.7; d = ln(u, y, z) - 1.82; m = C2 if m == C4 else m
        t = hyp(y, z) - .5; t = max(t, ax - 5.6); d = min(d, t)
        q = hyp(abs(y) - 1.72, abs(z) - 1.72) - .19; t = max(q, ax - 5.7)
        v = ax - clamp(math.floor(ax / 3.7), 0., 1.) * 3.7 - 1.85
        t = min(t, max(max(abs(max(abs(y), abs(z)) - 1.72) - .16, abs(v) - .17), 0. * v)); e = max(max(abs(max(abs(y), abs(z)) - 1.72) - .19, abs(ax - 5.55) - .2), -9.); t = min(t, e)
        t = min(t, max(hyp((abs(y) - abs(z)) * .7071, ax - 5.55) - .17, max(abs(y), abs(z)) - 1.8))
        if t < d: d = t; m = STEEL
    elif kind == POD:
        d = -9.; f = 0                                                                                               # six long sides, their ends cut back alternately, like a crystal
        for k in range(6):
            c, w = math.cos(k * math.pi / 3 + .26), math.sin(k * math.pi / 3 + .26); py = y * c + z * w; e = 1. if k & 1 else -1.
            t = max(py - (2.55 if k % 3 else 2.3), max(py * .74 + x * e * .673 - 4.55, py * .60 - x * e * .80 - 5.35))
            if t > d: d = t; f = k
        d = max(d, ax - 5.62)
        if f % 3 == 0 and ax < 1.7: m = C2 if m == C0 else C0
        if abs(ax - 1.7) < .10: m = C4
    elif kind == SLAB:
        d = box(x, y, z, 5.5, 3.9, .95, .22); d = max(d, (ax + abs(y) - 8.6) * .7071)
        u = x - clamp(math.floor(x / 2.1 + .5), -2., 2.) * 2.1; d = max(d, -box(u, y, abs(z) - 1.0, .78, 3.2, .22, .05))
        t = min(cyl(x, y, abs(z) - 1.6, .32, .8, .05), cyl(x, y, abs(z) - 2.3, .72, .12, .04))                      # and a post on each face, for stacking face to face
        if t < d: d = t; m = DISC
    elif kind == NET:
        l = 1e9
        for k in range(5):
            cx = (k - 2) * 1.9 + .5 * (h2(k + s, 3.) - .5); cy, cz = 1.1 * (h2(k + s, 5.) - .5), 1.1 * (h2(k + s, 7.) - .5); rr = 1.45 + .75 * h2(k, s + 1.) * (1 - abs(k - 2) * .25)
            px, py, pz = x - cx, y - cy, z - cz; q = ln(px, py, pz); f = max(abs(px * .8 + py * .6), max(abs(py * .8 - px * .5 + pz * .33), max(abs(pz * .9 + px * .3), (abs(px) + abs(py) + abs(pz)) * .62)))
            l = smin(l, max(q - rr, f - rr * .86), .25)
        m = ROCK; d = l; a = math.atan2(z, y) / (2 * math.pi) * 10
        g1, g2 = a + x * .62, a - x * .62; g = min(abs(g1 - math.floor(g1) - .5), abs(g2 - math.floor(g2) - .5)); t = max(abs(l - .10) - .07, (g - .055) * 1.0)
        if t < d: d = t; m = CORD
        d *= .85
        t = cap(ax, y, z, 3.6, 0., 0., 5.8, 0., 0., .9, .35)
        if t < d: d = t; m = CORD
    elif kind == PIPES:
        d = 1e9; q = max(r - .78, 0.); a = math.atan2(z, y); w = math.pi / 3; b = a - math.floor(a / w + .5) * w; py, pz = r * math.cos(b), r * math.sin(b)
        d = min(r, hyp(py - 1.62, pz)) - .80; d = max(d, ax - 5.2); d = max(d, -(min(r, hyp(py - 1.62, pz)) - .56 + max(5.0 - ax, 0.)))
        t = max(max(abs(ngon(y, z, 6, 2.36)) - .12, abs(ax - 3.1) - .42), -1.)
        if t < d: d = t; m = STEEL
        t = max(max(ngon(y, z, 6, 1.0), abs(ax - 5.25) - .18), -1.); d = min(d, t)
    # the axle: a post at each end, with a disc for a hand to close behind. The disc and a collar answer a lamp
    t = cyl(y, z, ax - 6.1, .34, .9, .05)
    if t < d: d = t; m = STEEL
    t = cyl(y, z, ax - 6.9, .80, .13, .05)
    if t < d: d = t; m = RETRO
    t = max(abs(r - .95) - .28, abs(ax - 5.62) - .14)
    if t < d: d = t; m = RETRO
    return d, m
@njit(fastmath=True)
def cargo_phase(kind, x, y, z, nx, ny, nz, m, s):
    if m == STEEL or m == RETRO or m == CORD: return x * 3.
    if kind == DRUM: return x * 2.2 if abs(nx) < .8 else hyp(y, z) * 3
    if kind == TANKS: return math.atan2(z, y) * 4 if m != STEEL else x * 3
    if kind == POD: return x * 1.6 + .5 * hyp(y, z)
    if kind == SLAB: return y * 2.4 if abs(nz) > .5 else x * 2.4
    if kind == NET: return (x * .5 + y * .8 + z * .4) * 3.2
    if kind == PIPES: return x * 1.2
    return x * 3
@njit(fastmath=True)
def truss(x, y, z, L, w, h, b, r):
    """an open box truss along x, 2L long, 2w by 2h, a bay every b"""
    bd = box(x, y, z, L + 1, w + 1, h + 1, .1)
    if bd > 2: return bd
    ci = math.floor(x / b); u = x - ci * b; um = min(u, b - u); py, pz = abs(y) - w, abs(z) - h; ez, ey = max(pz, 0.), max(py, 0.)
    d = hyp(py, pz) - r * 1.5; d = min(d, ln(um, py, ez) - r); d = min(d, ln(um, pz, ey) - r); l = hyp(2 * h, b); s = u if int(ci) & 1 else b - u
    d = min(d, ln((s * 2 * h - (z + h) * b) / l, py, ez) - r * .8); l = hyp(2 * w, b); d = min(d, ln((s * 2 * w - (y + w) * b) / l, pz, ey) - r * .7)
    return max(d, abs(x) - L - r)
@njit(fastmath=True)
def bar(x, y, z, ax, ay, az, bx, by, bz, r): return cap(x, y, z, ax, ay, az, bx, by, bz, r, r)
@njit(fastmath=True)
def gantry(x, y, z, A):
    """hands for a train. A hoop clamps round the train (which runs along y); across it lies a lattice beam, x from -L to L, out at z = 15. Whatever is pushed one way
    pushes back the other, so it always works in pairs: two carriages, at x = A[1] and A[2], each holding one container by its two discs at (x, 0, 8). A[0] is L"""
    L = A[0]; bd = box(x, y, z - 6, L + 3, 11., 22., .1)
    if bd > 5.: return bd, G0
    ax, ay = abs(x), abs(y); d = 1e9; m = G0
    d = max(abs(ngon(x, z, 8, 11.6)) - .55, ay - 1.5); d = max(d, -max(abs(ngon(x, z, 8, 11.6)) - .8, abs(ay - .75) - .35)); m = G1                                    # the hoop
    t = min(bar(ax, ay, z, 7.5, 1., 8.9, 5., 2., 12.6, .4), bar(ax, ay, z, 11.6, 1., 3., 26., 2., 12.6, .32))
    if t < d: d = t; m = G1
    t = truss(x, y, z - 15, L, 2.4, 2.4, 6.4, .26)
    if t < d: d = t; m = G0
    t = box(ax - L, y, z - 15, .7, 3., 3., .2)
    if t < d: d = t; m = G0
    t = box(x, y, z - 19.5, 4.6, 3.2, 2.1, .5)                                                                       # what drives it, and somebody's window
    if t < d: d = t; m = HP
    t = box(x - 1.6, y + 3.2, z - 19.7, 1.5, .12, .75, .1)
    if t < d: d = t; m = LIT
    t = min(bar(ax, ay, z, 1.5, 1., 21., .6, .4, 32., .30), bar(ax, ay, z, .6, .4, 32., L * .82, 2.2, 17.5, .13)); t = min(t, bar(ax, ay, z, .6, .4, 32., L * .42, 2.2, 17.5, .13))
    if t < d: d = t; m = G1
    for k in range(1, 3):
        u = x - A[k]; t = min(box(u, y, z - 12.0, 2.7, 3.4, .5, .1), box(u, ay - 5.2, z - 11.5, .7, 3.4, .5, .1)); t = min(t, box(u, ay - 8.15, z - 9.9, .75, .38, 2.1, .1))
        if t < d: d = t; m = G1
        t = min(box(abs(u) - 1.12, ay - 7.2, z - 8., .22, .9, .55, .08), box(u, ay - 8.1, z - 8., 1.34, .3, .6, .08))
        if t < d: d = t; m = HP
    return d, m
@njit(fastmath=True)
def spine(x, y, z, A):
    """what a train is hung on: a bare lattice along x, 2 A[0] long, and every 14.4 m a six-armed collar with a socket at the end of each arm. A string of cargo plugs in between"""
    L = A[0]; bd = max(abs(x) - L - 1, hyp(y, z) - 8.5)
    if bd > 3.: return bd, G1
    d = truss(x, y, z, L, 1.15, 1.15, 3.6, .17); m = G1; u = x - math.floor(x / 14.4 + .5) * 14.4; r = hyp(y, z); a = math.atan2(z, y); w = math.pi / 3; b = a - math.floor(a / w + .5) * w; p, q = r * math.cos(b), r * math.sin(b)
    t = min(box(p - 3.6, q, u, 3.0, .42, .30, .08), cyl(p - 6.2, q, u, 1.05, .34, .08)); t = max(t, abs(x) - L - .5)
    if t < d: d = t; m = HQ
    return d, m
@njit(fastmath=True)
def engine(x, y, z, A):
    """the cab at the head of a train: x forward, 34 m long, 17 across, 19 high. It pulls: two engines on the flanks, toed out so that nothing it breathes touches what it is
    pulling. A plain slab with a forehead, small eyes low down, and plate from four or five other ships"""
    bd = box(x + 2, y, z, 18.5, 17., 12.5, .1)
    if bd > 5.: return bd, HP
    ay = abs(y); d = box(x, y, z, 13.5, 8.2, 9.2, 1.4); d = max(d, (ay + abs(z - .4) - 14.6) * .7071); m = HP
    f = ((x - 11.2) - (z + 1.) * .24) * .972; d = smax(d, f, .9); d = max(d, (-(x - 1.) * .42 + z - 8.6) * .92)
    d = max(d, -box(x + 5.2, y, z, .35, 20., 20., .05) - 0. * f)
    if x > -4.8 and x < 1.6 and y > 0 and z > -4.6 and z < 3.6: m = HE
    if x < -5.4 and y < 0 and z > -2.2 and z < 5.: m = HE
    if x > 3.5 and x < 8.4 and z > 2.0 and y < 0: m = HQ
    if x < -5.4 and z < -3.: m = HQ
    if x > 1.6 and x < 5. and z < -2.: m = HD
    v = (z + 1. + (x - 11.2) * .24) * .972; t = box(f, ay - 3.0, v + 1.6, 1.0, 1.75, 1.35, .45); d = max(d, -t)
    t = box(f + .9, ay - 3.0, v + 1.6, .15, 1.7, 1.3, .4)
    if t < d: d = t; m = LIT if y < 0 or min(hyp(y - 3.5, v + 1.55) - .28, max(hyp(y - 3.5, v + 2.5) - .62, v + 2.05)) > 0 else HD
    t = box(f, y, v - .35, .7, 6.4, .22, .15)
    if t < d: d = t; m = HE
    t = cap(x, y, z, 10.6, -6.4, -6.9, 10.6, 6.4, -6.9, 1.5, 1.5); t = max(t, .2 - abs(y - math.floor(y / 2.6 + .5) * 2.6 + 1.3))                                     # a roll of fender at the chin
    if t < d: d = t; m = HD
    px, py = x + 6., ay - 12.2; c, s = .95, .312; u, w = px * c + py * s, -px * s + py * c; r = 3.5 if y > 0 else 3.0; k = z - .6
    t = max(cyl(w, k, u, r, 6.6, .7), -cyl(w, k, u + 6.6, r - .6, 2.5, .1)); t = max(t, -cyl(w, k, u - 6.6, r - .6, .7, .1))
    if t < d: d = t; m = HP if abs(u) > 2.6 else (HE if y > 0 else HQ)
    t = beam(x, ay, z, -5., 7., .6, -5.6, 11.6, .6, 2.6, 1.2, .2)
    if t < d: d = t; m = HD
    t = min(box(x + 3.5, y - 2.5, z - 9.9, 2.6, 2.0, 1.1, .3), cyl(x - 4, y + 3.2, z - 10., .9, 1.0, .2)); t = min(t, bar(x, y, z, -8., -4., 9., -8.6, -4.4, 15.5, .10))
    if t < d: d = t; m = HQ
    t = cyl(y, z, x + 15.5, 2.0, 3.0, .3)
    if t < d: d = t; m = HD
    return d, m
@njit(fastmath=True)
def field(kind, x, y, z, q):
    if kind < 10: return cargo(kind, x, y, z, q[0])
    if kind == TUGK: return tug_pose(x, y, z, (q[0], q[1], q[2]))
    if kind == GANTRY: return gantry(x, y, z, q)
    if kind == SPINE: return spine(x, y, z, q)
    if kind == ENGINE: return engine(x, y, z, q)
    if kind == LINE:                                                                                                   # a slack line from (-q0, 0, 0) to (q0, 0, 0). With nothing to pull it down it wanders
        u = clamp(x / q[0], -1., 1.); e = 1 - u * u; d = ln(max(abs(x) - q[0], 0.), y - q[1] * e * math.cos(u * q[3] + q[4]), z - q[2] * e * math.sin(u * q[3] * 1.3 + q[4] * 2)); return (d - .10) * .62, CORD
    return 1e9, 0
@njit(fastmath=True)
def phase(kind, x, y, z, nx, ny, nz, m, q):
    if kind < 10: return cargo_phase(kind, x, y, z, nx, ny, nz, m, q[0])
    if kind == TUGK:
        if m == TUG.HULL or m == TUG.PATCH: return z * 3.4 + .25 * x if abs(nz) < .75 else y * 3.4
        if m == TUG.POD: return x * 3.4
        return z * 5 + x * .7
    if kind == GANTRY: return x * 2.2 + z * .9 if m != HP else z * 3.
    if kind == ENGINE:
        if m == HP or m == HE or m == HQ: return z * 1.7 + .1 * x if abs(nz) < .75 else y * 1.7
        return z * 2 + x * .8
    return x * 3
# ------------------------------------------------------------------ a thing: kind, where, its axes (rows), a radius that holds it, up to eight numbers of its own
def turn(yaw=0., pitch=0., roll=0.):
    """rows: the thing's own x, y, z axes in the world, degrees"""
    a, b, c = (math.radians(v) for v in (yaw, pitch, roll)); X = np.array([math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b)]); Y = np.array([-math.sin(a), math.cos(a), 0.]); Z = np.cross(X, Y)
    return np.array([X, Y * math.cos(c) + Z * math.sin(c), Z * math.cos(c) - Y * math.sin(c)])
RAD = {TUGK: 12.5}
def thing(kind, at, rot=None, q=(), rad=None, fade=1.):
    M = np.eye(3) if rot is None else np.array(rot, float); M[0] /= np.linalg.norm(M[0]); M[1] -= M[0] * (M[1] @ M[0]); M[1] /= np.linalg.norm(M[1]); M[2] = np.cross(M[0], M[1])      # a far thing whose axes are a degree out of true is missed altogether
    v = np.zeros(24); v[0] = kind; v[1:4] = at; v[4:13] = M.ravel(); v[13] = rad or RAD.get(kind, 7.8); v[14:14 + len(q)] = q; v[22] = fade; return v
def line(a, b, s=1., wander=3.):
    a, b = np.array(a, float), np.array(b, float); X = b - a; L = np.linalg.norm(X); X /= L; Y = np.cross([0, 0, 1.], X); Y /= np.linalg.norm(Y); r = lambda k: h2(s, k * 1.7) - .5
    return thing(LINE, (a + b) / 2, np.array([X, Y, np.cross(X, Y)]), (L / 2, wander * (.6 + r(1)), wander * (.6 + r(2)), 2.2 + 2 * r(3), 6 * r(4)), rad=L / 2 + wander)
def toward(cam, px, py, W=1920, H=1080):
    """the direction of a place on the page"""
    v = cam.f * cam.mm / 36 + cam.r * (px - W / 2) / W + cam.u * (H / 2 - py) / W; return v / np.linalg.norm(v)
def held(tug_at, tug_rot, kind, seed, spin=0., k=1.):
    """a container where the tug's hands are"""
    X, Y, Z = tug_rot; c, s = math.cos(spin), math.sin(spin); return thing(kind, np.array(tug_at) + X * LOAD[0] + Z * LOAD[2], np.array([Y, X * c + Z * s, np.cross(Y, X * c + Z * s)]), (seed,))
def lamp_at(tug_at, tug_rot): return np.array(tug_at) + np.array(LAMP) @ np.asarray(tug_rot)
def aim_angles(tug_at, tug_rot, target):
    """lamp yaw and pitch, and the unit direction, that point the tug's lamp at something"""
    v = np.array(target, float) - lamp_at(tug_at, tug_rot); v /= np.linalg.norm(v); a, b, c = np.asarray(tug_rot) @ v; return math.atan2(b, a), math.asin(c), v
# ------------------------------------------------------------------ first pass: who is nearest
@njit(parallel=True, fastmath=True)
def _find(O, B, C, W, H, eps):
    I = np.full((H, W), -1, np.int32); Z = np.full((H, W), 1e9, np.float32); N = O.shape[0]
    for j in prange(H):
        for n in range(N):
            if j < B[n, 1] or j >= B[n, 3]: continue
            o = O[n]; kind = int(o[0]); rr = o[13]; wx, wy, wz = C[0] - o[1], C[1] - o[2], C[2] - o[3]; q = o[14:22]
            ex, ey, ez = o[4] * wx + o[5] * wy + o[6] * wz, o[7] * wx + o[8] * wy + o[9] * wz, o[10] * wx + o[11] * wy + o[12] * wz
            for i in range(int(B[n, 0]), int(B[n, 2])):
                sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W
                dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
                l = ln(dx, dy, dz); dx /= l; dy /= l; dz /= l
                vx, vy, vz = o[4] * dx + o[5] * dy + o[6] * dz, o[7] * dx + o[8] * dy + o[9] * dz, o[10] * dx + o[11] * dy + o[12] * dz
                b = ex * vx + ey * vy + ez * vz; c = ex * ex + ey * ey + ez * ez - rr * rr; D = b * b - c
                if D <= 0: continue
                D = math.sqrt(D); t = max(-b - D, .05); end = min(-b + D, float(Z[j, i]))
                for _ in range(260):
                    if t > end: break
                    d, m = field(kind, ex + vx * t, ey + vy * t, ez + vz * t, q)
                    if d < eps * t + 1e-4:
                        Z[j, i] = t; I[j, i] = n; break
                    t += d * .88
    return I, Z
# ------------------------------------------------------------------ second pass: light
@njit(fastmath=True)
def blocked(O, n0, N, wx, wy, wz, lx, ly, lz, D, e, near, self_only):
    for k in range(N):
        n = n0 if k == 0 else (k - 1 if k - 1 < n0 else k)
        if n >= N or (self_only and n != n0): continue
        o = O[n]; ax, ay, az = wx - o[1], wy - o[2], wz - o[3]; b = ax * lx + ay * ly + az * lz; c = ax * ax + ay * ay + az * az - o[13] * o[13]; q = b * b - c
        if q <= 0: continue
        q = math.sqrt(q); s = max(-b - q, 4 * e); end = min(-b + q, D - near)
        if s >= end: continue
        ex, ey, ez = o[4] * ax + o[5] * ay + o[6] * az, o[7] * ax + o[8] * ay + o[9] * az, o[10] * ax + o[11] * ay + o[12] * az
        vx, vy, vz = o[4] * lx + o[5] * ly + o[6] * lz, o[7] * lx + o[8] * ly + o[9] * lz, o[10] * lx + o[11] * ly + o[12] * lz
        for _ in range(120):
            if s > end: break
            d, m = field(int(o[0]), ex + vx * s, ey + vy * s, ez + vz * s, o[14:22])
            if d < .004 + e * .3: return True
            s += max(d * .9, .01 + e)
    return False
@njit(parallel=True, fastmath=True)
def _light(O, I, Z, C, W, H, eps, L, amb, haze, casters, capt, glow, ao):
    """L rows: 0 sun (direction toward it) or 1 lamp; x y z; power; class; reach; aim xyz; cos inner; cos outer; near"""
    M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); K = np.full((H, W), -1, np.int8); N = O.shape[0]
    for j in prange(H):
        for i in range(W):
            n = I[j, i]
            if n < 0: continue
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; t = float(Z[j, i])
            dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; l = ln(dx, dy, dz); dx /= l; dy /= l; dz /= l
            wx, wy, wz = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; o = O[n]; kind = int(o[0]); q = o[14:22]; ax, ay, az = wx - o[1], wy - o[2], wz - o[3]
            x, y, z = o[4] * ax + o[5] * ay + o[6] * az, o[7] * ax + o[8] * ay + o[9] * az, o[10] * ax + o[11] * ay + o[12] * az; e = max(4e-3, t * eps * 1.2)
            m = field(kind, x, y, z, q)[1]
            a = field(kind, x + e, y - e, z - e, q)[0]; b = field(kind, x - e, y - e, z + e, q)[0]; c = field(kind, x - e, y + e, z - e, q)[0]; g = field(kind, x + e, y + e, z + e, q)[0]
            u, v, w = a - b - c + g, -a - b + c + g, -a + b - c + g; l = ln(u, v, w) + 1e-12; u /= l; v /= l; w /= l
            nx, ny, nz = o[4] * u + o[7] * v + o[10] * w, o[5] * u + o[8] * v + o[11] * w, o[6] * u + o[9] * v + o[12] * w
            oc = 0.; k = 1.
            for h in range(1, 5):
                hh = ao * h; oc += max(hh - field(kind, x + u * hh, y + v * hh, z + w * hh, q)[0], 0.) / hh * k; k *= .6
            occ = clamp(1 - .45 * oc, .15, 1.); fade = math.exp(-t / haze) * o[22]; tone = amb * occ * fade; best = 0.; cls = -1; kept = 0.
            for l_ in range(L.shape[0]):
                p = L[l_]
                if p[0] == 0: lx, ly, lz, D = p[1], p[2], p[3], 3000.; at = fade
                else:
                    lx, ly, lz = p[1] - wx, p[2] - wy, p[3] - wz; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D; reach = p[6] * (3.2 if m == RETRO else 1.)
                    at = 1. / (1. + (D / reach) ** 2); co = -(lx * p[7] + ly * p[8] + lz * p[9])
                    if co < p[11]: continue
                    s = clamp((co - p[11]) / (p[10] - p[11]), 0., 1.); at *= s * s * (3 - 2 * s)
                nl = nx * lx + ny * ly + nz * lz
                if m == RETRO and p[0] == 1: nl = max(nl, .75)
                if nl <= 0: continue
                s = p[4] * at * nl
                if s < .01: continue
                if blocked(O, n, N, wx + nx * e * 3, wy + ny * e * 3, wz + nz * e * 3, lx, ly, lz, D, e, p[12], casters == 0): continue
                s *= .5 + .5 * occ
                if p[5] == 15: kept += s; continue
                tone += s
                if s > best: best = s; cls = int(p[5])
            tone = min(tone, capt[m]) + kept                                                       # what the kept light adds is the last thing cut, so its pool has an engraved edge
            if kept > .004: cls = 15
            elif best < .3 * tone: cls = -1
            if glow[m]: tone = 1.
            M[j, i] = m; T[j, i] = tone; K[j, i] = cls; F[j, i] = phase(kind, x, y, z, u, v, w, m, q)
    return M, T, F, K
def sun(d, power, cls=10): d = np.array(d, float); d /= np.linalg.norm(d); return [0, *d, power, cls, 1., 0, 0, 0, 0, 0, 0.]
def lampl(at, aim, power, reach, half=14., soft=7., cls=15, near=.7): a = np.array(aim, float); a /= np.linalg.norm(a); return [1, *at, power, cls, reach, *a, math.cos(math.radians(half)), math.cos(math.radians(half + soft)), near]
def windows(O, cam, W, H):
    """each thing's window of the page, and how many samples across a metre is there"""
    B = np.zeros((len(O), 4), np.int64); S = np.zeros(len(O)); f = W * cam.mm / 36
    for n, o in enumerate(O):
        v = o[1:4] - cam.eye; d = v @ cam.f; r = o[13]
        if d < r: B[n] = (0, 0, W, H) if d > -r else (0, 0, 0, 0); S[n] = f / max(d, 1.); continue
        k = f * r / math.sqrt(max(d * d - r * r, 1e-6)); k *= 1.25 if d < 4 * r else 1.04; X, Y = W / 2 + f * (v @ cam.r) / d, H / 2 - f * (v @ cam.u) / d; k += 1.5
        B[n] = max(int(X - k), 0), max(int(Y - k), 0), min(int(X + k) + 1, W), min(int(Y + k) + 1, H); S[n] = f / d
        if B[n, 0] >= B[n, 2] or B[n, 1] >= B[n, 3]: B[n] = 0
    return B, S
# ------------------------------------------------------------------ the engraver: tunnel/kit.py's, with a pitch for each point; a pitch of 0 has no line left in it, only steps
@njit(parallel=True, fastmath=True)
def cut(M, T, F, K, P, ramps, nr, own, gap, lin):
    H, W = M.shape; out = np.zeros((H, W, 3), np.float32)
    for j in prange(H):
        for i in range(W):
            m = M[j, i]
            if m < 0:
                for c in range(3): out[j, i, c] = lin[0, c]
                continue
            n = nr[m]; f = F[j, i]; gx = 1e9; gy = 1e9
            if i > 0 and M[j, i - 1] == m: gx = abs(f - F[j, i - 1])
            if i < W - 1 and M[j, i + 1] == m: gx = min(gx, abs(f - F[j, i + 1]))
            if j > 0 and M[j - 1, i] == m: gy = abs(f - F[j - 1, i])
            if j < H - 1 and M[j + 1, i] == m: gy = min(gy, abs(f - F[j + 1, i]))
            if gx > 1e8: gx = 0.
            if gy > 1e8: gy = 0.
            g = math.sqrt(gx * gx + gy * gy) + 1e-7; u = clamp(T[j, i], 0., .9999) * (n - 1); k = int(u); u -= k; u = clamp((u - gap) / (1 - 2 * gap), 0., 1.)
            lo = ramps[m, k]; hi = ramps[m, k + 1]
            if K[j, i] >= 0 and k == n - 2 and own[m] == 0: hi = K[j, i]
            if u <= 0: a = 0.
            elif u >= 1: a = 1.
            elif P[j, i] <= 0: a = 1. if u > .5 else 0.
            else:
                lv = math.log2(g * P[j, i]); o = math.floor(lv); fr = lv - o; s = f / 2.0 ** o * .5; r = s - math.floor(s); px = g / 2.0 ** o * .5
                wide = min(u * .25 * (1 + fr), .5); thin = u * .25 * (1 - fr); a1 = clamp((wide - min(r, 1 - r)) / px + .5, 0., 1.); a2 = clamp((thin - abs(r - .5)) / px + .5, 0., 1.) if thin > .15 * px else 0.; a = max(a1, a2)
                if px > .45: a = u
            for c in range(3): out[j, i, c] = lin[lo, c] * (1 - a) + lin[hi, c] * a
    return out
# ------------------------------------------------------------------ what is a long way off: a planet by direction, a few stars
@njit(fastmath=True)
def sm(a, b, x): x = clamp((x - a) / (b - a), 0., 1.); return x * x * (3 - 2 * x)
@njit(parallel=True, fastmath=True)
def _far(M, T, F, K, C, Q, dens):
    """Q: centre direction, angular radius, sun direction, brightness, how soft the limb is (a share of the radius), axis of its bands, lines from limb to middle"""
    H, W = M.shape
    for j in prange(H):
        for i in range(W):
            if M[j, i] >= 0: continue
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; l = ln(dx, dy, dz); dx /= l; dy /= l; dz /= l
            co = dx * Q[0] + dy * Q[1] + dz * Q[2]; D = 1 / math.sin(Q[3]); b = co * D; per2 = D * D - b * b
            if Q[7] > 0 and b > 0 and per2 < 1:
                t = b - math.sqrt(1 - per2); nx, ny, nz = dx * t - Q[0] * D, dy * t - Q[1] * D, dz * t - Q[2] * D; lit = nx * Q[4] + ny * Q[5] + nz * Q[6]; rho = math.sqrt(max(per2, 0.))
                lat = nx * Q[9] + ny * Q[10] + nz * Q[11]; e = .5 * vn(lat * 5 + 9, nx * 1.3 + nz) + .5 * vn(lat * 13 + 3, nx * 2.1 - nz * 1.7)
                M[j, i] = PLANET; T[j, i] = Q[7] * sm(-.25, .95, lit + .16 * (e - .5)) * sm(0., Q[8], 1 - rho) * (.90 + .2 * e); F[j, i] = lat * Q[12] + 1.2 * vn(nx * 4 + 5, nz * 4 + lat * 3); K[j, i] = -1; continue
            if dens <= 0: continue
            az = math.atan2(dx, dy); el = math.asin(clamp(dz, -1., 1.)); g = 22.; gi, gj = math.floor(az * g), math.floor(el * g)
            if h2(gi, gj) < dens and abs(el) < 1.2:
                ex = (gi + .2 + .6 * h2(gi + 7, gj)) / g; ey = (gj + .2 + .6 * h2(gi, gj + 9)) / g; big = h2(gi + 3, gj + 5)
                if math.hypot((az - ex) * math.cos(el), el - ey) * C[12] * W < (.7 + 1.1 * big ** 5) * W / 1920: M[j, i] = STAR; T[j, i] = 1.
def planet(at, radius, sun_dir, bright=.8, soft=.35, axis=(.3, .1, .95), lines=60):
    n = lambda v: np.array(v, float) / np.linalg.norm(v); return np.array([*n(at), math.radians(radius), *n(sun_dir), bright, soft, *n(axis), lines])
def project(cam, p, W, H):
    v = np.array(p, float) - cam.eye; d = v @ cam.f; f = W * cam.mm / 36; return W / 2 + f * (v @ cam.r) / d, H / 2 - f * (v @ cam.u) / d, d
# ------------------------------------------------------------------ the kept lamp and its beam
@njit(parallel=True, fastmath=True)
def _beam(img, Z, C, S, A, tanh, k, n, reach, col, near, stop):
    """tunnel/kit.py's beam: lines ruled from the lamp, stopped by whatever is there"""
    H, W = Z.shape
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; vx, vy, vz = C[3] * C[12] + C[6] * sx + C[9] * sy, C[4] * C[12] + C[7] * sx + C[10] * sy, C[5] * C[12] + C[8] * sx + C[11] * sy
            q = ln(vx, vy, vz); dx, dy, dz = vx / q, vy / q, vz / q; wx, wy, wz = C[0] - S[0], C[1] - S[1], C[2] - S[2]
            b = dx * A[0] + dy * A[1] + dz * A[2]; d0 = dx * wx + dy * wy + dz * wz; e = A[0] * wx + A[1] * wy + A[2] * wz; den = 1 - b * b
            if den < 1e-6: continue
            t = (b * e - d0) / den; u = (e - b * d0) / den
            if u <= near or t <= 0 or t > Z[j, i] or u > stop: continue
            cx, cy, cz = dy * A[2] - dz * A[1], dz * A[0] - dx * A[2], dx * A[1] - dy * A[0]; D = (cx * wx + cy * wy + cz * wz) / math.sqrt(den); q = D / (u * tanh)
            if abs(q) >= 1: continue
            c = k * math.sqrt(1 - q * q) * math.exp(-u / reach) * clamp((stop - u) / (.75 * stop), 0., 1.); f = (math.asin(q) / math.pi + .5) * n; r = abs(f - math.floor(f) - .5); px = n * (t / (C[12] * W)) / (u * tanh * 3.14) + 1e-9
            a = clamp((c * .5 - r) / px + .5, 0., 1.) * min(1., c * 9.) if px < .5 else c
            for h in range(3): img[j, i, h] = img[j, i, h] * (1 - a) + col[h] * a
def beamlines(img, Z, cam, at, aim, half=9., k=.45, n=9, reach=30., near=.8, reg=15, stop=None):
    a = np.array(aim, float); a /= np.linalg.norm(a); _beam(img, Z, cam.row(), np.array(at, float), a, math.tan(math.radians(half)), k, n, reach, LIN[reg], near, stop or reach * 6)
def lamp(img, Z, cam, at, r, rings=3, step=6., fat=1.5, reg=15, disc=True, hide=2.):
    """engraved rings round the kept light, thinning as they go. Sizes in pixels of a 1920 frame; things in front of it hide it"""
    H, W = img.shape[:2]; k = W / 1920; x, y, dist = project(cam, at, W, H)
    if dist < 0: return
    m = int((r + step * (rings + 1)) * k) + 2; x0, x1, y0, y1 = max(int(x) - m, 0), min(int(x) + m, W), max(int(y) - m, 0), min(int(y) + m, H)
    if x1 <= x0 or y1 <= y0: return
    jj, ii = np.mgrid[y0:y1, x0:x1]; d = np.hypot(ii + .5 - x, jj + .5 - y) / k; a = np.clip((r - d) * k + .5, 0, 1) if disc else np.zeros_like(d)
    for q in range(1, rings + 1): a = np.maximum(a, np.clip((fat * (1 - (q - 1) / rings) / 2 - abs(d - r - q * step)) * k + .5, 0, 1))
    a = a * (Z[y0:y1, x0:x1] > dist - hide); img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a[..., None]) + LIN[reg] * a[..., None]
# ------------------------------------------------------------------ a picture
def draw(things, cam, L, W, H, ss=2, amb=.05, haze=1e6, casters=True, pl=None, stars=.10, pitch=6.5, lines_from=26., after=None, ao=.22, raw=False):
    """lines_from: a container whose radius is under this many pixels (of 1920) is printed in flat steps; above it the lines come in"""
    O = np.array(things); w, h = W * ss, H * ss; C = cam.row(); B, S = windows(O, cam, w, h); keep = (B[:, 2] > B[:, 0]) & (B[:, 3] > B[:, 1])
    if not casters: O, B, S = O[keep], B[keep], S[keep]
    eps = .45 / cam.mm * 36 / w; I, Z = _find(O, B, C, w, h, eps); M, T, F, K = _light(O, I, Z, C, w, h, eps, np.array(L, float), amb, haze, int(casters), CAPT, GLOW, ao)
    size = S * np.array([o[13] for o in O]) * 1920 / w; pit = np.where(size < lines_from, 0., np.clip(size / 14., 3.4, pitch)) * ss * W / 1920; P = np.where(I >= 0, pit[np.maximum(I, 0)], pitch * 1.5 * ss * W / 1920).astype(np.float32)
    _far(M, T, F, K, C, planet((0, 1, 0), 1, (0, 0, 1), 0) if pl is None else pl, stars); img = cut(M, T, F, K, P, R, NR, OWN, .08, LIN)
    if after: after(img, Z, w, h)
    return img if raw else burin.down(img, ss)
def save(name, img): cv2.imwrite(str(name), img[..., ::-1])
def small(name, img): save(WIP / f'{name}.png', img); t = cv2.resize(img, (200, 200 * img.shape[0] // img.shape[1]), interpolation=cv2.INTER_AREA); save(WIP / f'{name}_200.png', cv2.resize(t, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))
