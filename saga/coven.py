"""One witch, one lamp, one nave of worm-ribs, one waste. In metres; everything in the film is this model looked at again.

P, the pose (see pose()): every number that can move."""
import math
import numpy as np
from numba import njit
from burin import ln, clamp, smin, smax, ell, cap, box, cyl, h2, vn, J

SKIN, HAT, BAND, CLOAK, HAIR, EYE, METAL, GLASS, GROUND, RIB, MESA, NAIL, IRIS, PUPIL, LID, STONE, FARLAMP = range(10, 27)
NAMES = ['hx', 'hy', 'hz', 'yaw', 'pitch', 'scale', 'open', 'gx', 'gz', 'lx', 'ly', 'lz', 'shut', 'hand', 'hax', 'hay', 'haz', 'bx', 'by', 'byaw', 'witch', 'ribs', 'land', 'roll', 'jaw', 'curl', 'far']
IX = {n: i for i, n in enumerate(NAMES)}
REST = dict(hx=0, hy=.0, hz=1.12, yaw=180, pitch=8, scale=.135, open=.55, gx=0, gz=0, lx=.0, ly=-.70, lz=.42, shut=1, hand=0, hax=0, hay=0, haz=0,
            bx=0, by=.10, byaw=180, witch=1, ribs=1, land=1, roll=0, jaw=0, curl=0, far=0)
FARS = ((-11., 26.), (31., 34.), (-22., 48.), (62., 74.), (-24., 88.))                                    # where the other lamps are
def pose(**k):
    d = dict(REST); d.update(k); p = np.array([d[n] for n in NAMES], np.float64)
    for n in ('yaw', 'pitch', 'byaw', 'roll', 'gx', 'gz'): p[IX[n]] *= math.pi / 180
    return p

@njit(**J)
def to_head(x, y, z, P):
    x -= P[0]; y -= P[1]; z -= P[2]; c, s = math.cos(P[3]), math.sin(P[3]); a, b = x * c - y * s, x * s + y * c
    c, s = math.cos(P[4]), math.sin(P[4]); b, z = b * c - z * s, b * s + z * c
    c, s = math.cos(P[23]), math.sin(P[23]); a, z = a * c - z * s, a * s + z * c
    return a / P[5], b / P[5], z / P[5]

@njit(fastmath=True, cache=True)
def head(x, y, z, P):
    """skull units: 1 is half the height of a head. x her right-left, y forward, z up."""
    ax = abs(x)
    # --- flesh
    d = ell(x, y + .08, z - .30, .68, .78, .66)
    d = smin(d, ell(x, y - .22, z + .30, .50, .52, .82), .30)
    d = smin(d, cap(ax, y, z, .10, .60, -.84, .46, .10, -.42, .13, .15), .16)                           # the jaw, a hard line
    d = smin(d, ln(x, y - .74, z + 1.04 + P[24] * .06) - .135, .20)                                      # the chin, forward
    d = smin(d, ell(ax - .43, y - .44, z + .10, .19, .21, .12), .14)                                      # cheekbones
    d = smax(d, -ell(ax - .52, y - .60, z + .50, .17, .30, .27), .20)                                     # what is under them
    d = smax(d, -ell(ax - .285, y - .83, z - .04, .20, .20, .14), .13)                                   # sockets
    d = smin(d, cap(ax, y, z, .09, .73, .155, .50, .50, .33, .085, .06), .09)                             # a brow that has decided
    n = cap(x, y, z, .0, .70, .16, .0, .94, -.10, .060, .085); n = smin(n, cap(x, y, z, .0, .94, -.10, .0, 1.06, -.36, .085, .070), .07)
    n = smin(n, cap(x, y, z, .0, 1.06, -.36, .0, 1.00, -.47, .060, .028), .05)                            # the hook
    n = smin(n, cap(x, y, z, .0, .52, .10, .0, .72, -.34, .10, .15), .10); n = smin(n, ell(ax - .095, y - .84, z + .37, .070, .11, .065), .06); d = smin(d, n, .07)
    d = smax(d, -(ln(ax - .075, y - .93, z + .435) - .032), .03)
    d = smin(d, cap(ax, y, z, .0, .755, -.615, .21, .66, -.665, .042, .018), .035)                         # thin lips, turned down
    d = smin(d, cap(ax, y, z, .0, .745, -.715, .17, .665, -.715, .046, .018), .04)
    d = smax(d, -cap(ax, y, z, .0, .80, -.662, .25, .665, -.700, .012 + .03 * P[24], .010), .018)
    d = smax(d, -cap(ax, y, z, .19, .82, -.40, .30, .72, -.76, .012, .008), .06)                           # the line from nose to mouth
    d = smin(d, cap(x, y, z, .0, -.10, -.55, .0, -.35, -1.9, .30, .34), .22)
    d = max(d, z - .74); m = 10
    # --- the eye, and a lid that is a shell with a slot in it
    ex, ey, ez = ax - .275, y - .565, z - .045; e = ln(ex, ey, ez) - .158
    lid = ln(ex, ey, ez) - .172; slot = P[6] * .115
    up = ez + .10 * ex - slot * .62; dn = -(ez + .02 * ex) - slot * .62
    lid = max(lid, min(min(-up, -dn), ey))                                                                  # keep the shell outside the slot
    if lid < d: d = lid; m = 24
    if e < d:
        d = e; m = 15; g = math.copysign(1., x); r = .158
        qx, qz = ex - math.sin(P[7]) * r * g, ez - math.sin(P[8]) * r; rr = math.hypot(qx, qz)
        if rr < .088: m = 22
        if (qx / .030) ** 2 + (qz / .034) ** 2 < 1: m = 23
    # --- hair: a curtain, combed by phase
    a = math.atan2(ax, -(y - .1)); st = .030 * math.sin(a * 17 + 1.2 * math.sin(z * 1.3))
    hr = ell(x, y + .20, z - .20, .84, .86, .86); w = .62 + .10 * math.sin(z * 1.3)
    cu = cap(ax, y, z, .58, -.02, .20, .70, .08, -1.5, .16, .17); cu = smin(cu, cap(ax, y, z, .70, .08, -1.5, .62, .26, -2.6, .17, .05), .2)
    bk = cap(x, y, z, .0, -.45, .1, .0, -.60, -1.9, .72, .62); hr = smin(smin(hr, bk, .3), cu, .16) + st
    hr = max(hr, y - (.36 + .10 * z)); hr = max(hr, z - .7)
    if hr < d: d = hr; m = 14
    return d, m

@njit(fastmath=True, cache=True)
def hat(x, y, z):
    r = math.hypot(x, y + .05); a = math.atan2(x, y + .05)
    zb = .60 + .10 * math.sin(2 * a + .9) * (r / 1.9) ** 2 - .13 * (r / 1.9) ** 2 + .05 * math.sin(3 * a + 2.2) * (r / 1.9) ** 3
    rim = 1.92 + .06 * math.sin(3 * a + 1) + .04 * math.sin(7 * a)
    b = max(abs(z - zb) - .035, r - rim) * .8
    c = cap(x, y, z, .0, -.08, .62, .06, -.16, 1.45, .80, .50); c = smin(c, cap(x, y, z, .06, -.16, 1.45, .02, -.42, 2.20, .50, .27), .10)
    c = smin(c, cap(x, y, z, .02, -.42, 2.20, .26, -.86, 2.62, .27, .13), .08); c = smin(c, cap(x, y, z, .26, -.86, 2.62, .62, -1.20, 2.52, .13, .025), .06)
    c += .025 * math.sin(z * 9 + 2.2 * math.sin(a + z)) * clamp(z - .9, 0., 1.)                             # old creases
    c = max(c, .52 - z); m = 11
    if .74 < z < 1.02 and c < b + .05: m = 12
    return smin(b, c, .10), m

@njit(fastmath=True, cache=True)
def hand(x, y, z, P):
    """a right hand laid over the top of something at the origin, fingers toward -y; curl 0 (laid flat) .. 1 (gripping)"""
    k = P[25]; x *= 1.; d = ell(x + .002, y - .055, z - .030, .042, .052, .017)
    d = smin(d, cap(x, y, z, .0, .09, .035, .03, .34, .10, .024, .034), .03)                                 # the wrist
    m = 10; nd = 1e9
    for q in range(4):
        u = (q - 1.5) * .0235; L = .050 - .004 * (q - 1.4) ** 2; s = u * .35
        x1, y1, z1 = u, .012, .036; x2, y2, z2 = u + s * .5, y1 - L, z1 + .012 - .012 * k; x3, y3, z3 = x2 + s * .3, y2 - L * .62, z2 - .024 - .012 * k
        x4, y4, z4 = x3, y3 - L * .22, z3 - .040
        f = cap(x, y, z, x1, y1, z1, x2, y2, z2, .0098, .0082); f = smin(f, cap(x, y, z, x2, y2, z2, x3, y3, z3, .0092, .0070), .003)
        f = smin(f, cap(x, y, z, x3, y3, z3, x4, y4, z4, .0076, .0054), .003); f = smin(f, ln(x - x2, y - y2, z - z2) - .0104, .005)
        d = smin(d, f, .008); nd = min(nd, cap(x, y, z, x4, y4 - .003, z4 + .004, x4, y4 - .006, z4 - .026, .0052, .0012))
    f = cap(x, y, z, -.034, .060, .026, -.066, .018, .016, .0125, .010); f = smin(f, cap(x, y, z, -.066, .018, .016, -.070, -.026, -.012, .010, .0065), .004); d = smin(d, f, .010)
    nd = min(nd, cap(x, y, z, -.070, -.028, -.012, -.069, -.040, -.034, .0055, .0012))
    sl = cap(x, y, z, .022, .27, .078, .05, .62, .02, .055, .13) + .006 * math.sin(math.atan2(x, z) * 9); 
    if nd < d: d = nd; m = 21
    if sl < d: d = sl; m = 13
    return d, m

@njit(fastmath=True, cache=True)
def lamp(x, y, z, P):
    """a storm lantern: a base, a flame behind glass, an iron sleeve that comes down over it. shut: 1 is open."""
    s = P[12]; d = cyl(x, y, z - .025, .085, .025, .006); d = min(d, cyl(x, y, z - .058, .066, .010, .004)); m = 16
    drop = .150 * (1 - s); zt = .245 - drop
    a = math.atan2(y, x); c = math.cos(a * 4)
    d = min(d, max(max(abs(math.hypot(x, y) - .074) - .003, abs(z - .15) - .10), .055 - abs(math.sin(a * 2)) * -.0 - .0 if False else (abs(math.sin(a * 2)) * .074 - .005)))   # four posts
    sl = max(abs(math.hypot(x, y) - .080) - .004, abs(z - zt - .0) - .085 + .0)                              # the sleeve
    sl = max(sl, z - zt - .085); d = min(d, sl)
    d = min(d, cap(x, y, z, 0., 0., zt + .085, 0., 0., zt + .115, .082, .040)); d = min(d, cyl(x, y, z - zt - .155, .020, .012, .005))
    g = cyl(x, y, z - .115, .050, .052, .012)
    if s > .02 and g < d: d = g; m = 17
    return d, m

@njit(**J)
def ribarch(x, y, z, hw, ht, r):
    """half a pointed arch: a worm's rib, which is also a nave. hw half-width at the ground, ht height of the crown"""
    R = (hw * hw + ht * ht) / (2 * hw); q = abs(x) + R - hw; a = math.atan2(z, q); amax = math.atan2(ht, R - hw); u = clamp(a / amax, 0., 1.)
    seg = u * 11; k = seg - math.floor(seg); th = r * (1.25 - .62 * u) * (1 + .20 * math.sin(math.pi * k) ** .5 - .10)
    aa = clamp(a, -.2, amax); cx, cz = R * math.cos(aa), R * math.sin(aa); 
    dx = ln((q - cx), 0., (z - cz)); return math.sqrt(dx * dx + (y * .72) ** 2) - th

@njit(fastmath=True, cache=True)
def land(x, y, z):
    """the ground within forty metres; past that it is level, and burin.trace solves for it"""
    r = math.hypot(x, y)
    if r > 44: return max(r - 42., 1.) if z > -.5 else 1e5
    if z > .55: return z - .32
    a = clamp(r * .5 - .2, .12, 1.) * clamp((42 - r) / 14, 0., 1.)
    return (z - (.05 * vn(x * .9, y * .9) + .018 * vn(x * 4.1, y * 4.1) + .5 * vn(x * .05 + 3, y * .05) - .27) * a) * .85

@njit(fastmath=True, cache=True)
def mesas(x, y, z):
    d = 1e9
    for q in range(6):
        cx, cy, rx, ry, h = ((-620., 1900., 330., 200., 150.), (760., 2300., 420., 240., 190.), (-1750., 2900., 560., 300., 230.), (1900., 2600., 380., 260., 150.), (150., 3900., 900., 300., 120.), (-230., 1500., 34., 30., 105.))[q]
        h *= .55; px, py = x - cx, y - cy; far = max(math.hypot(px, py) - max(rx, ry) * 1.7, z - h - 5)
        if far > 60: d = min(d, far); continue
        a = math.atan2(py, px); fl = 1 + .06 * math.sin(a * 9 + q) + .03 * math.sin(a * 23 + q * 2) + .015 * math.sin(a * 51)
        u = clamp(z / h, 0., 1.); talus = .45 * max(.55 - u, 0.) + .06 * (1 if u < .74 else 0)
        rr = math.hypot(px / rx, py / ry) - fl - talus; d = min(d, max(rr * min(rx, ry), z - h) * .55)
    return d

@njit(fastmath=True)
def scene(x, y, z, P):
    d = 1e9; m = -1
    if P[22] > 0:
        d = land(x, y, z); m = 18
        if y > 160:
            q = mesas(x, y, z)
            if q < d: d = q; m = 20
        elif P[22] > 0: pass
    bb = max(max(abs(x) - 4., z - 7.), max(-3.2 - y, y - 18.6)) if P[21] > 0 else 1e9
    if bb > .5: d = min(d, bb)
    elif P[21] > 0:
        for k in range(7):
            yy = y - (-1.6 + 3.1 * k); s = 1 - .045 * k
            if abs(yy) - 1.2 < d:
                brk = 0.
                hx = 3.0 * s; ht = 6.4 * s
                q = ribarch(x, yy + .10 * math.sin(z * .8 + k * 2.), z + .1, hx, ht, .19 * s)
                if k == 1: q = max(q, -(ln(x - 1.35, yy, z - 5.6) - 1.7 - .1 * math.sin(z * 9)))              # one is broken
                if k == 4: q = max(q, -(ln(x + 2.0, yy, z - 5.0) - 2.4 - .1 * math.sin(z * 9)))
                if q * .8 < d: d = q * .8; m = 19
    q = ln(x - P[9], y - P[10], z - P[11] - .15) - .30
    if q < d:
        if q > .1: d = q
        else:
            q, mm = lamp(x - P[9], y - P[10], z - P[11], P)
            if q < d: d = q; m = mm
    q = cyl(x - P[9], y - P[10], z - P[11] + .30, .21 - .012 * abs(math.sin(math.atan2(y - P[10], x - P[9]) * 8)), .30, .015)
    if q < d: d = q; m = 25
    if P[13] > 0:
        q = ln(x - P[14], y - P[15] - .2, z - P[16]) - .55
        if q < d:
            if q > .1: d = q
            else:
                q, mm = hand(x - P[14], y - P[15], z - P[16], P)
                if q < d: d = q; m = mm
    if P[20] > 0:
        q = ln(x - P[17], y - P[18], z - .7) - 1.15
        if q < d:
            if q > .15: d = q
            else:
                X, Y, Z = to_head(x, y, z, P); s = P[5]
                b = ln(X, Y, Z - .1) - 3.1
                if b * s < d:
                    if b > .5: d = b * s
                    else:
                        q, mm = head(X, Y, Z, P)
                        if q * s < d: d = q * s; m = mm
                        q, mm = hat(X, Y, Z)
                        if q * s < d: d = q * s; m = mm
                bx, by = x - P[17], y - P[18]; c, s2 = math.cos(P[19]), math.sin(P[19]); X, Y = bx * c - by * s2, bx * s2 + by * c
                a = math.atan2(X, Y); r = math.hypot(X, Y); u = clamp(1 - z / .92, 0., 1.)
                fold = (.030 * math.sin(a * 9 + 1.2 * math.sin(z * 3)) + .014 * math.sin(a * 21 + z * 2)) * u
                q = cap(X, Y, z, .0, -.02, .74, .0, .10, .02, .20, .50); q = smin(q, ell(X, Y - .02, z - .82, .285, .150, .105), .12)
                q = smin(q, cap(abs(X), Y, z, .14, .10, .40, .20, .44, .42, .13, .12), .14); q = smin(q, cap(abs(X), Y, z, .20, .44, .42, .20, .50, .0, .12, .15), .14)
                q = smin(q, cap(abs(X), Y, z, .26, .0, .78, .30, .22, .52, .070, .065), .05) + fold
                q = smin(q, max(abs(ln(X * .95, Y - .0, (z - .90) * 1.5) - .165) - .014, z - .99), .03)       # the collar
                if q * .8 < d: d = q * .8; m = 13
    if P[26] > 0:                                                                                              # the others
        for k in range(5):
            fx, fy = FARS[k]
            if P[26] > k:
                q = ln(x - fx, y - fy, z - .35 - fy * .004) - (.06 + fy * .0024)
                if q < d: d = q; m = 26
    return d, m

@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    if m in (10, 24, 15, 22, 23, 14, 11, 12):
        if P[13] > 0 and P[20] <= 0: return (y * .8 + z * .5 + x * .12) * 420
        if m == 10 and math.hypot(x - P[14], y - P[15]) < .3 and P[13] > 0 and z < P[2] - .3: return (y * .8 + z * .5 + x * .12) * 420
        X, Y, Z = to_head(x, y, z, P)
        if m == 14: return math.atan2(X, -(Y - .1)) * 24 + .6 * math.sin(Z * 1.3)
        if m == 11 or m == 12: r = math.hypot(X, Y + .05); return r * 13 if (Z < .72 and r > .8) else (Z * 12 + X * 2)
        return (Z * 1.0 - Y * .42 + .10 * abs(X)) * 34
    if m == 13: bx, by = x - P[17], y - P[18]; return z * 46 + 1.5 * math.sin(math.atan2(bx, by) * 9) * .8 + math.hypot(bx, by) * 26
    if m == 21: return z * 500
    if m == 16: return z * 300 + math.hypot(x - P[9], y - P[10]) * 200
    if m == 25: return math.atan2(y - P[10], x - P[9]) * 14 if nz < .7 else math.hypot(x - P[9], y - P[10]) * 160
    if m == 18: return math.hypot(x - P[9], y - P[10] + .0) * 16 + 1.1 * vn(x * 1.2, y * 1.2) if y < 500 else y * .02
    if m == 19: return math.atan2(z, abs(x) + 2.) * 95 + y * 3
    if m == 20: return z * .16 + 2.0 * vn(x * .01, y * .01)
    return z * 40

RAMPS = {SKIN: [0, 4, 5, 6, 7], LID: [0, 4, 5, 6], HAT: [0, 1, 2, 3], BAND: [0, 2, 3, 13], CLOAK: [0, 1, 2, 3], HAIR: [0, 0, 1, 8, 9], EYE: [0, 4, 5, 6], IRIS: [5, 7, 7], PUPIL: [0, 0],
         METAL: [0, 1, 8, 9], GLASS: [15, 15], GROUND: [0, 1, 2, 3], RIB: [0, 1, 8, 9], MESA: [0, 1, 2], NAIL: [0, 4, 6, 7], STONE: [0, 1, 8, 9], FARLAMP: [15, 15],
         0: [0, 1, 2, 3], 1: [0, 1, 2, 3, 8, 9], 2: [9, 9], 3: [1, 11, 12], 4: [10, 10]}
def table():
    R = np.zeros((32, 8), np.int64); n = np.full(32, 2, np.int64)
    for k, v in RAMPS.items(): R[k, :len(v)] = v; n[k] = len(v)
    return R, n
