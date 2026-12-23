"""Her weapons, the inhaler, the tags: distance fields. Metres, each in its own axes: +x the way it points (muzzle), +z up, y across; the middle of the grip is (0, 0, 0), so put that in a hand.

    Every gun is a closed housing of flat plates with bevelled edges; awake, the plates stand a few millimetres apart and one strip of light shows between them; asleep they are shut
    inside numba:   d, m = arms.ion(x, y, z, lit)        an ion pistol, .33 long: long, low, square. lit 0..3: shut .. open, its strip C. (More: ion(x, y, z, lit, ex, turn): ex 0..1 it comes apart in the air)
                    d, m = arms.plasma(x, y, z)          a plasma pistol, .26: short, fat, heavy in front, three slots across it. Its strip is E. (plasma(x, y, z) is asleep and shut; plasma(x, y, z, 1.) awake)
                    d, m = arms.rifle(x, y, z, k)        k 0..4: folded, a brick .35 long; four clicks (stock back, barrel out, barrel out again, sight up); 4: 1.13 m, and awake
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
def _hull(*p, flat=()):
    """a convex outline in the plane of the gun, (x, z) counter-clockwise -> its edges as rows nx, nz, c, and how much of the bevel each one gets (flat: those that meet another plate, nearly none)"""
    p = np.array(p, float); q = np.roll(p, -1, 0) - p; n = np.stack([q[:, 1], -q[:, 0]], 1) / np.hypot(q[:, 0], q[:, 1])[:, None]; return np.column_stack([n, (n * p).sum(1), [.2 if i in flat else 1. for i in range(len(p))]])
@njit(fastmath=True, cache=True)
def plate(x, y, z, A, h, c):
    """that outline cut from a slab 2 h thick, every edge bevelled by c: all flats, no curve"""
    p = -1e9; e = -1e9
    for i in range(A.shape[0]):
        q = x * A[i, 0] + z * A[i, 1] - A[i, 2]; p = max(p, q); e = max(e, q + c * A[i, 3])
    q = abs(y) - h; return max(max(p, q), (e + q) * .70710678)
@njit(fastmath=True, cache=True)
def bar(x, y, z, x0, x1, h, v, c):
    """a square bar along x from x0 to x1, h x v half, its long edges cut by c"""
    a = abs(y) - h; b = abs(z) - v; return max(max(max(a, b), (a + b + c) * .70710678), max(x0 - x, x - x1))
@njit(fastmath=True, cache=True)
def _scr(x, z, ax, az, bx, bz): dx, dz = bx - ax, bz - az; t = clamp(((x - ax) * dx + (z - az) * dz) / (dx * dx + dz * dz), 0., 1.); return math.hypot(x - ax - t * dx, z - az - t * dz) - .0007 * (1.2 - t)      # a scratch
@njit(fastmath=True, cache=True)
def _grip(x, y, z, w, t, lean):
    """a slab, its corners cut, four grooves across it, a foot of steel"""
    X = x - lean * z + .004; a = abs(X) - w; b = abs(y) - t; d = max(max(a, b), (a + b + .008) * .70710678); d = max(d, abs(z + .010) - .056); g = z + .046; i = math.floor(g / .013 + .5); q = max(abs(g - i * .013) - .0011, -b - .0016) if 0 <= i < 5 else 1e9; return max(d, -q) if q < 1e8 else d
@njit(fastmath=True, cache=True)
def _foot(x, y, z, w, t, lean): X = x - lean * z + .004; a = abs(X) - w - .0015; b = abs(y) - t - .0012; return max(max(max(a, b), (a + b + .008) * .70710678), abs(z + .0635) - .0052)
# ---- the ion pistol: long, low, square. Its plates, and where each goes when it hangs open (x, y, z)
I_TOP = _hull((-.066, .0835), (.106, .0835), (.0960, .1085), (-.036, .1085), (-.070, .0945), flat=(0,)); I_FORE = _hull((.1090, .0835), (.2335, .0835), (.2335, .0930), (.2200, .1030), (.1012, .1030), flat=(0,)); I_SIDE = _hull((-.046, .0540), (-.014, .0450), (.112, .0450), (.1315, .0645), (.1315, .0815), (-.062, .0815), (-.062, .0700))
I_RAIL = _hull((.1160, .0390), (.2100, .0430), (.2335, .0590), (.2335, .0815), (.1350, .0815), (.1350, .0620)); I_NOSE = _hull((.2370, .0450), (.2540, .0490), (.2620, .0580), (.2620, .0880), (.2530, .0990), (.2370, .0990)); I_GUARD = _hull((.018, .0085), (.054, .0085), (.069, .0220), (.069, .0560), (.004, .0560))
@njit(fastmath=True, cache=True)
def ion(x, y, z, lit, ex=0., turn=0.):
    """ex 0..1: it hangs open, its seven plates off along their own axes; turn: its top plate turned on the upright, radians"""
    w = min(lit, 3.) / 3.; g = .0050 * w * (1 - ex) + .0004; d = _grip(x, y, z, .0165, .0125, .30); m = GRIP; q = _foot(x, y, z, .0165, .0125, .30)
    if q < d: d = q; m = STEEL
    q = abs(plate(x, y, z, I_GUARD, .0070, .002) + .0022) - .0022; q = max(q, abs(y) - .0070); q = min(q, bar(x, y, z - .038, .028, .034, .004, .013, .001))
    if q < d: d = q; m = DARK
    # the core, with the light along it
    q = bar(x, y, z - .0725, -.048, .240, .0118, .0150, .003)
    if q < d: d = q; m = RING if w > 0 and abs(z - .0830) < .0042 and -.030 < x < -.030 + .262 * (w if ex < .01 else 1.) else DARK
    # over it: two top plates
    X, Y, Z = x + .012 * ex, y, z - g - .062 * ex
    if turn != 0.: c, s = math.cos(turn), math.sin(turn); X -= .020; X, Y = X * c + Y * s + .020, -X * s + Y * c
    q = plate(X, Y, Z, I_TOP, .0160, .0060); q = max(q, -bar(X, Y, Z - .1085, .010, .062, .0040, .0022, .0005)); q = max(q, ((-X * .8 + Z * .6) - .0905 + abs(Y - .012) * .5) * .85)
    if q < d: d = q; m = DARK if _scr(X, Z, .052, .0900, .086, .0950) < 0 else STEEL
    q = plate(x - .022 * ex, y, z - g - .048 * ex, I_FORE, .0145, .0055)
    if q < d: d = q; m = STEEL
    # two sides
    q = abs(y) - .062 * ex - .0142 + .0; q = plate(x + .004 * ex, q, z + .010 * ex, I_SIDE, .0036, .0026); X = x + .004 * ex; q = max(q, -max(bar(X, 0., z + .010 * ex - .0655, .078, .110, .01, .0016, 0.), .0155 + .062 * ex - abs(y))) 
    if q < d: d = q; m = DARK if y > 0 and min(_scr(X, z + .010 * ex, -.012, .0600, .030, .0745), _scr(X, z + .010 * ex, .018, .0620, .034, .0665)) < 0 else STEEL
    # under the barrel, and the nose with its square hole
    q = plate(x - .030 * ex, y, z + .046 * ex, I_RAIL, .0150, .0055)
    if q < d: d = q; m = STEEL
    X = x - .070 * ex - .0016 * w; q = plate(X, y, z, I_NOSE, .0165, .0050); q = max(q, -box(X - .262, y, z - .0735, .014, .0062, .0062, .0002)); q = max(q, -bar(X, 0., z - .0735, .243, .2465, .1, .013, 0.) if abs(y) > .0145 else q)
    if q < d: d = q; m = STEEL
    return d, m
# ---- the plasma pistol: short, fat, heavy in front, three slots across its top
P_BACK = _hull((-.052, .0500), (.050, .0500), (.050, .1000), (-.040, .1000), (-.068, .0850), (-.068, .0660)); P_UP = _hull((.0360, .0755), (.1920, .0755), (.1920, .0920), (.1680, .1190), (.0640, .1190), (.0360, .0990), flat=(0,)); P_JAW = _hull((.0760, .0230), (.1480, .0230), (.1860, .0480), (.1860, .0735), (.0560, .0735), (.0560, .0420), flat=(3,)); P_GUARD = _hull((.016, .0060), (.050, .0060), (.064, .0180), (.064, .0560), (.004, .0560))
@njit(fastmath=True, cache=True)
def plasma(x, y, z, w=0.):
    """w 0..1: asleep and shut .. awake, its jaws a finger's breadth apart and E between them"""
    d = _grip(x, y, z, .0215, .0165, .22); m = GRIP; g = .0042 * w + .0002; q = _foot(x, y, z, .0215, .0165, .22)
    if q < d: d = q; m = DARK
    q = abs(plate(x, y, z, P_GUARD, .0090, .002) + .0026) - .0026; q = max(q, abs(y) - .0090); q = min(q, bar(x, y, z - .036, .030, .037, .005, .014, .001))
    if q < d: d = q; m = DARK
    q = plate(x, y, z, P_BACK, .0215, .0080); q = max(q, -max(max(abs(z - .0750) - .0016, abs(x + .012) - .034), .0195 - abs(y)))
    if q < d: d = q; m = DARK
    q = bar(x, y, z - .0745, .030, .180, .0265, .0130, .003)
    if q < d: d = q; m = BULB if w > .02 and abs(z - .0745) < .0062 else HOLE
    Z = z - g; q = plate(x, y, Z, P_UP, .0335, .0110)
    for i in range(3): q = max(q, -bar((x - .084 - .026 * i) - .55 * (Z - .108), y, Z - .1150, -.0038, .0038, .05, .0125, 0.) * .87)
    q = max(q, ((x * .6 + Z * .8) - .1960 - abs(y - .024) * .6) * .85)
    if q < d: d = q; m = DARK if min(_scr(x, Z, .120, .0830, .172, .0900), _scr(x, Z, .132, .0820, .158, .0850)) < 0 and y > 0 else STEEL
    q = plate(x, y, z + g, P_JAW, .0315, .0110)
    if q < d: d = q; m = STEEL
    q = box(x - .190, y, z - .0745, .016, .0150, .0135, .0005)
    if -q > d - .0: d = -q; m = HOLE
    return d, m
# ---- the rifle: a brick; the stock goes back, the barrel goes out in two square stages, the sight comes up
R_UP = _hull((-.1130, .0830), (.1740, .0830), (.1740, .1120), (.1620, .1230), (-.0980, .1230), (-.1130, .1120), flat=(0,)); R_LOW = _hull((-.1130, .0520), (-.0900, .0400), (.1480, .0400), (.1740, .0560), (.1740, .0812), (-.1130, .0812), flat=(4,)); R_MAG = _hull((.0780, .0040), (.1240, .0110), (.1380, .0420), (.0720, .0420)); R_GUARD = _hull((.018, .0060), (.056, .0060), (.076, .0200), (.076, .0500), (.004, .0500))
R_NOSE = _hull((.1760, .0520), (.1980, .0520), (.2100, .0630), (.2100, .1000), (.1990, .1120), (.1760, .1120)); R_BUTT = _hull((-.1420, .0400), (-.1150, .0400), (-.1150, .1230), (-.1300, .1230), (-.1420, .1130)); R_STOCK = _hull((-.118, .0480), (-.040, .0560), (.110, .0560), (.110, .1080), (-.118, .1080)); R_EYE = _hull((-.0300, .1070), (.0780, .1070), (.0880, .1160), (.0880, .1220), (.0780, .1310), (-.0180, .1310), (-.0300, .1220))
@njit(fastmath=True, cache=True)
def _st(k, i): u = clamp((k - i) / .92, 0., 1.); return u * u * (3 - 2 * u)
@njit(fastmath=True, cache=True)
def rifle(x, y, z, k):
    a, b, c, e = _st(k, 0), _st(k, 1), _st(k, 2), _st(k, 3); on = k > 3.9; g = .0034 * e; d = _grip(x, y, z, .0185, .0145, .34); m = GRIP; q = _foot(x, y, z, .0185, .0145, .34)
    if q < d: d = q; m = DARK
    q = abs(plate(x, y, z, R_GUARD, .0080, .002) + .0024) - .0024; q = max(q, abs(y) - .0080); q = min(q, bar(x, y, z - .038, .030, .036, .004, .014, .001)); q = min(q, plate(x, y, z, R_MAG, .0140, .0050))
    if q < d: d = q; m = DARK
    q = bar(x, y, z - .0815, -.106, .170, .0190, .0200, .002)
    if q < d: d = q; m = RING if on and abs(z - .0815) < .0060 else HOLE
    q = plate(x, y, z - g, R_UP, .0230, .0080); q = max(q, -bar(x, y, z - g - .1230, -.034, .092, .0135, .0140, 0.)); q = max(q, -max(max(abs(z - g - .0980) - .0016, abs(x - .118) - .030), .0210 - abs(y)))
    if q < d: d = q; m = DARK if y > 0 and _scr(x, z - g, -.080, .0900, -.030, .1080) < 0 else STEEL
    q = plate(x, y, z, R_LOW, .0230, .0080)
    if q < d: d = q; m = STEEL
    # the stock: a slab out of the back, the butt slides down as it goes
    X = x + .235 * a; q = plate(X, y, z + .020 * a, R_BUTT, .0215, .0060)
    if q < d: d = q; m = DARK
    q = plate(X, y, z, R_STOCK, .0150, .0050); q = max(q, -max(max(abs(z - .0820) - .0060, abs(X + .030) - .050), .0115 - abs(y)))
    if q < d: d = q; m = STEEL
    # the barrel
    X = x - .270 * b; q = bar(X, y, z - .0820, -.100, .170, .0180, .0250, .0080)
    for i in range(3): q = max(q, -max(max(abs(X - .075 - .030 * i) - .0085, abs(z - .0820) - .0060), .0150 - abs(y)))
    if q < d: d = q; m = DARK
    X -= .285 * c; q = bar(X, y, z - .0820, -.115, .176, .0130, .0165, .0055)
    if q < d: d = q; m = STEEL
    q = plate(X, y, z, R_NOSE, .0200, .0070); q = max(q, -box(X - .210, y, z - .0820, .016, .0080, .0095, .0003)); q = max(q, -max(max(abs(X - .1865) - .0022, abs(z - .0820) - .0160), .0175 - abs(y)))
    if q < d: d = q; m = STEEL
    # the sight
    Z = z + .0080 - .0340 * e; q = plate(x, y, Z, R_EYE, .0130, .0045); q = max(q, -box(x + .030, y, Z - .1190, .006, .0085, .0070, .0003))
    if q < d: d = q; m = STEEL
    q = bar(x, y, z - .1170 - .012 * e, .006, .052, .0070, .0060 + .014 * e, .001)
    if q < d: d = q; m = DARK
    return d, m
@njit(fastmath=True, cache=True)
def baton(x, y, z, out):
    """its handle is of the same family: a square bar with its edges cut, a block at each end, a gap behind the front one where the light comes out first"""
    d = bar(x, y, z, -.072, .062, .0158, .0158, .0085); i = math.floor(x / .015 + .5); d = max(d, -max(abs(x - i * .015) - .0012, .0145 - max(abs(y), abs(z)))) if abs(i) < 4 else d; m = GRIP
    q = min(bar(x, y, z, -.090, -.070, .0190, .0190, .0080), bar(x, y, z, .068 + .003 * out, .090, .0190, .0190, .0080))
    if q < d: d = q; m = STEEL
    e = .075 + .345 * out; q = cap(x, y, z, .05, 0, 0, e, 0, 0, .0092, .0070); q = min(q, bar(x, y, z, .055, .080, .0140, .0140, .006)) if out > .1 else q
    if q < d: d = q; m = LIVE
    for i in range(3):
        c = .09 + .33 * out * (i + 1) / 3.2; q = bar(x, y, z, c - .0045, c + .0045, .0118, .0118, .004)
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
