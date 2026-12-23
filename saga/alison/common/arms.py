"""Her weapons, the inhaler, the tags: distance fields. Metres, each in its own axes: +x the way it points (muzzle), +z up, y across; the middle of the grip is (0, 0, 0), so put that in a hand.

    inside numba:   d, m = arms.ion(x, y, z, lit)        an ion pistol, .33 long: a needle, three open rings, a skeleton of a grip. lit 0..3: how many rings glow C
                    d, m = arms.plasma(x, y, z)          a plasma pistol, .26: a fat glass bulb and a flared mouth. Its bulb is E
                    d, m = arms.rifle(x, y, z, k)        k 0..4: folded, a brick .30 long; four clicks (barrel swings out, muzzle slides out, stock swings back, sight and legs come up); 4: 1.25 m
                    d, m = arms.baton(x, y, z, out)      out 0..1: the rod slides out of the handle; .50 long, points along +x. Its rod is LIVE: paint it C (white core) when it is on, STEEL when it is off
                    d, m = arms.inhaler(x, y, z)         .10 high, the mouthpiece along +x, the can up; band D; on its +y and -y sides a window with five dots (which: arms.dot(x, z) -> 0..4 or -1)
                    d, m = arms.tag(x, y, z, burnt)      .050 x .030, flat across y, its hole at +x; burnt 0/1: a bitten, blackened one
    m is one of the numbers below, + whatever you add. For each a row of registers: arms.RAMPS[m]; arms.GLOWS: those that are light themselves (set T there to .9)
    outside:        Q = arms.put(at, fwd, up, scale)     13 numbers; inside numba: X, Y, Z = arms.loc(x, y, z, Q, o) are the thing's own axes, and distances come back times Q[o + 12]"""
import sys, math, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path[:0] = [str(ROOT / 'saga')]
import numpy as np
from numba import njit
from burin import ln, clamp, smin, smax, ell, cap, box, cyl
STEEL, DARK, RING, BULB, LIVE, BAND, WINDOW, SHELL, TAG, BURNT, GRIP, HOLE = range(12)
RAMPS = {STEEL: [0, 1, 8, 9, 10], DARK: [0, 1, 2, 8, 9], RING: [1, 2, 11, 12], BULB: [0, 13, 14, 15], LIVE: [1, 8, 12, 10], BAND: [0, 13, 13], WINDOW: [0, 0, 1], SHELL: [0, 1, 2, 9, 10], TAG: [1, 8, 9, 10], BURNT: [0, 0, 1, 8], GRIP: [0, 0, 1, 2, 8], HOLE: [0, 0]}
GLOWS = (RING, BULB, LIVE)
def put(at, fwd=(1, 0, 0), up=(0, 0, 1), scale=1.):
    f = np.asarray(fwd, float); f = f / np.linalg.norm(f); u = np.asarray(up, float); u = u - f * (u @ f); u /= np.linalg.norm(u); return np.concatenate([at, f, np.cross(u, f), u, [scale]])
@njit(inline='always', fastmath=True)
def loc(x, y, z, Q, o):
    x -= Q[o]; y -= Q[o + 1]; z -= Q[o + 2]; k = 1 / Q[o + 12]; return (x * Q[o + 3] + y * Q[o + 4] + z * Q[o + 5]) * k, (x * Q[o + 6] + y * Q[o + 7] + z * Q[o + 8]) * k, (x * Q[o + 9] + y * Q[o + 10] + z * Q[o + 11]) * k
@njit(fastmath=True, cache=True)
def tor(x, y, z, R, r): return math.hypot(math.hypot(y, z) - R, x) - r                 # a ring about the x axis
@njit(fastmath=True, cache=True)
def cyx(x, y, z, r, h, e): return cyl(y, z, x, r, h, e)                                 # a cylinder along x
@njit(fastmath=True, cache=True)
def _grip(x, y, z, w, t, lean):
    X = x - lean * z; d = box(X + .004, y, z + .012, w, t, .056, .012); return d + .0012 * abs(math.sin(z * 520.)) if z < .03 else d
@njit(fastmath=True, cache=True)
def ion(x, y, z, lit):
    d = _grip(x, y, z, .0165, .0125, .30); d = max(d, -box(x - .30 * z + .003, y, z + .014, .0065, .03, .030, .005)); m = GRIP
    q = box(x - .030, y, z - .068, .066, .0135, .0165, .006); q = min(q, cap(x, y, z, -.028, 0, .070, -.062, 0, .084, .0075, .0035)); q = min(q, box(x - .012, y, z - .092, .030, .004, .009, .002))
    if q < d: d = q; m = STEEL
    q = min(cap(x, y, z, .09, 0, .072, .262, 0, .072, .0062, .0040), cap(x, y, z, .09, 0, .056, .205, 0, .063, .0034, .0026)); q = min(q, ln(x - .262, y, z - .072) - .0062)
    if q < d: d = q; m = STEEL
    q = tor(z - .024, y, x - .040, .0215, .0030)                                             # (the guard lies in the plane of the gun)
    q = math.hypot(math.hypot(x - .040, z - .032) - .0205, y) - .0030
    if q < d: d = q; m = STEEL
    for i in range(3):
        q = tor(x - .118 - .045 * i, y, z - .072, .0245 - .0035 * i, .0042)
        if q < d: d = q; m = RING if lit > i else STEEL
        q = box(x - .118 - .045 * i, y, z - .072, .0022, .0018, .022 - .0035 * i, .0008)
        if q < d: d = q; m = STEEL
    return d, m
@njit(fastmath=True, cache=True)
def plasma(x, y, z):
    d = _grip(x, y, z, .0215, .0165, .22); m = GRIP; q = math.hypot(math.hypot(x - .042, z - .024) - .021, y) - .0042
    if q < d: d = q; m = DARK
    q = box(x + .010, y, z - .072, .046, .023, .024, .010); q = min(q, cyx(x + .058, y, z - .074, .020, .010, .004)); q = min(q, cyx(x - .126, y, z - .072, .026, .010, .004))
    if q < d: d = q; m = DARK
    for s in (-1, 1): q = cap(x, y, z, .02, s * .004, .072 + s * .043, .128, s * .004, .072 + s * .030, .0056, .0056); d = min(d, q); m = DARK if q <= d else m
    q = ell(x - .078, y, z - .072, .046, .036, .036)
    if q < d: d = q; m = BULB
    u = clamp((x - .134) / .056, 0., 1.); r = .017 + .027 * u * u; q = max(abs(math.hypot(y, z - .072) - r) - .0036, abs(x - .162) - .030)
    q *= .8
    if q < d: d = q; m = STEEL
    return d, m
@njit(fastmath=True, cache=True)
def _st(k, i): u = clamp((k - i) / .92, 0., 1.); return u * u * (3 - 2 * u)
@njit(fastmath=True, cache=True)
def rifle(x, y, z, k):
    a, b, c, e = _st(k, 0), _st(k, 1), _st(k, 2), _st(k, 3); d = _grip(x, y, z, .0185, .0145, .34); m = GRIP
    q = box(x - .055, y, z - .074, .125, .0190, .0250, .006); q = min(q, box(x - .105, y, z - .034, .020, .013, .026, .005)); q = min(q, math.hypot(math.hypot(x - .042, z - .030) - .021, y) - .0034)
    if q < d: d = q; m = DARK
    q = max(abs(y) - .0205, max(abs(x - .070) - .070, abs(z - .080) - .0028))
    if q < d: d = q; m = RING if k > 3.9 else STEEL
    # the barrel: hinged at the front, folded back over the top
    hx, hz = .185, .112 - .034 * a; t = math.pi * (1 - a); ca, sa = math.cos(t), math.sin(t); X, Zz = (x - hx) * ca + (z - hz) * sa, -(x - hx) * sa + (z - hz) * ca
    q = min(cyx(X - .135, y, Zz, .0115, .140, .003), cyx(X - .020, y, Zz, .0175, .026, .005)); q = min(q, box(X - .15, y, Zz + .014, .115, .006, .006, .002)); q = min(q, cap(x, y, z, hx, -.012, .078, hx, .012, .112, .010, .008))
    if q < d: d = q; m = STEEL
    mx = .10 + .29 * b; q = cyx(X - mx, y, Zz, .0078, .150, .002); q = min(q, cyx(X - mx - .165, y, Zz, .0150, .030, .004)); q = max(q, -(math.hypot(y, Zz) - .0042)) if X > mx + .16 else q
    if q < d: d = q; m = STEEL
    for i in range(2):
        q = tor(X - mx - .150 - .022 * i, y, Zz, .0165, .0034)
        if q < d: d = q; m = RING if k > 3.9 else STEEL
    # the stock: folded forward under the body, swings back
    hx, hz = -.074, .062; t = math.pi * (1 - c); ca, sa = math.cos(t), math.sin(t); X, Zz = -(x - hx) * ca - (z - hz) * sa * -1, -(x - hx) * sa * -1 + (z - hz) * ca
    X = -((x - hx) * ca + (z - hz) * sa); Zz = -(x - hx) * sa + (z - hz) * ca
    if c < .5: Zz = -Zz
    q = min(cap(X, y, Zz, 0, 0, .006, .235, 0, .010, .0060, .0060), cap(X, y, Zz, .02, 0, .0, .235, 0, -.075, .0050, .0050)); q = min(q, box(X - .243, y, Zz + .032, .010, .015, .056, .005))
    if q < d: d = q; m = DARK
    # the sight and the two legs
    q = min(cyx(x - .06, y, z - .100 - .042 * e, .0150, .085, .003), cyx(x - .14, y, z - .100 - .042 * e, .0215, .020, .004)) if k > .9 else 1e9; q = min(q, box(x - .05, y, z - .10 - .016 * e, .008, .006, .010 + .012 * e, .002)) if k > .9 else q
    if q < d: d = q; m = STEEL
    if k > .9:
        t = 1.35 * e; q = cap(x, abs(y), z, .30, .010, .066, .30 + .16 * math.cos(t), .010 + .055 * e, .066 - .19 * math.sin(t), .0046, .0040)
        if q < d: d = q; m = STEEL
    return d, m
@njit(fastmath=True, cache=True)
def baton(x, y, z, out):
    d = cyx(x, y, z, .0165, .080, .005) + .0014 * max(math.sin(x * 420.), -.2); m = GRIP; q = min(cyx(x - .084, y, z, .0215, .008, .003), cyx(x + .084, y, z, .0195, .007, .003))
    if q < d: d = q; m = STEEL
    e = .09 + .33 * out; q = cap(x, y, z, .08, 0, 0, max(e, .085), 0, 0, .0092, .0070)
    if q < d: d = q; m = LIVE
    for i in range(3):
        q = tor(x - .09 - .33 * out * (i + 1) / 3.2, y, z, .0098, .0034)
        if q < d and out > .1: d = q; m = STEEL
    return d, m
@njit(fastmath=True, cache=True)
def dot(x, z):
    """which of the five: they stand in a column on the can, the last one lowest"""
    i = int(math.floor((z - .0135) / .0080)); return i if 0 <= i < 5 and math.hypot(x, z - .0175 - .0080 * i) < .0029 else -1
@njit(fastmath=True, cache=True)
def inhaler(x, y, z):
    """a can standing in a bent sleeve"""
    d = box(x, y, z + .014, .0145, .0135, .024, .009); q = box(x - .024, y, z + .030 - .16 * x, .021, .0120, .0100, .006); d = smin(d, q, .010); d = max(d, -box(x - .046, y, z + .030 - .16 * x, .012, .0092, .0070, .004)); m = SHELL
    q = cyl(x, y, z - .030, .0122, .029, .003); q = min(q, cyl(x, y, z - .0615, .0070, .004, .001))
    if q < d: d = q; m = STEEL
    q = box(x, y, z - .0335, .0056, .0133, .0222, .003)
    if q < d: d = q; m = WINDOW
    q = box(x, y, z - .0035, .0156, .0146, .0052, .004)
    if q < d: d = q; m = BAND
    return d, m
@njit(fastmath=True, cache=True)
def tag(x, y, z, burnt):
    d = max(box(x, y, z, .025, .0013, .015, .0008), (x + abs(z)) * .7071 - .0215); d = max(d, -(math.hypot(x - .0185, z) - .0032)); q = max(abs(max(abs(x), abs(z) + .010) - .0225) - .0008, abs(y) - .0019); q = max(q, (x + abs(z)) * .7071 - .0215)
    if burnt > .5: d = max(d, -(math.hypot(x + .022, z - .014) - .0105 - .0016 * math.sin(math.atan2(z - .014, x + .022) * 6))); d = max(d, -(math.hypot(x + .004, z + .0165) - .0050)); return d, BURNT
    return min(d, q), TAG
