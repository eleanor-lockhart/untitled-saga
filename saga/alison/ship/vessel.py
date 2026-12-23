"""vessel.py: everything solid in the ship's shots, in one file so that numba can keep it. Metres.
The Aurora Sunset is a copy of ../design/ship/hulls.py (sunset) with states: P[0] how hard the engine burns 0..1.
    trace(kind, W, H, win, C, P, L, far, amb, eps)     burin.trace for a window (x0, y0, x1, y1) of the page.   kind 0 the ship, 1 the tank and the bitten cage, 2 the wall of folds with the Anarchist, 3 the navigator, loose, 4 one container of the ship's cargo
    ship(img, Z, cam, at, A, sc, ...)                  the ship over a picture. at: its middle in your world, A: rows, its x (nose) y z there, sc: your units in a metre"""
import sys, os, math, pathlib
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[2]
for _p in (ROOT / 'saga/designs/round2/field', ROOT / 'saga/shift/common', HERE.parent / 'common', ROOT / 'saga'):
    if str(_p) not in sys.path: sys.path.insert(0, str(_p))
import crimson
import numpy as np, cv2, burin, props
from numba import njit, prange
from burin import ln, clamp, smax, smin, box, cyl, cap, h2, vn, ell, LIN, light
import kit as F
from kit import cargo, cargo_phase, truss, ngon, hyp
from props import mini
HULL, TRIM, DARK, WIN, BLIND, FIN, COLD, BELL, LATT, TUBE, THROAT, WALKER, FRAME, DECK, SEEN, BACK, LACQ, SHIELD = range(40, 58)
TANK, BAND, CAGE, RAW = 60, 61, 62, 63
PALE, FLOOR = 64, 65
SKIN, HAIR, JACK, TAG, BOOT = 66, 67, 68, 69, 70
MINI0, NM = 72, 90
R = np.zeros((NM, 8), np.int64); NR = np.full(NM, 2, np.int64); OWN = np.zeros(NM, np.int64)
_d = dict(F.RAMPS); _d.update({F.C0: [0, 1, 2, 3, 8], F.C1: [0, 1, 2, 3, 3], F.C2: [0, 1, 2, 8, 9], F.C3: [0, 1, 2, 8, 9], F.STEEL: [0, 1, 2, 8, 9], F.RETRO: [0, 1, 2, 8, 9],
    HULL: [0, 1, 2, 8, 9, 10], TRIM: [0, 1, 8, 9, 10], DARK: [0, 1, 2, 3], WIN: [14, 15, 15], BLIND: [0, 1, 1, 2], FIN: [1, 2, 3, 13, 14, 15, 10], COLD: [0, 1, 1, 2], LACQ: [0, 1, 1, 2, 8, 9], SHIELD: [0, 1, 2, 3, 8], BELL: [0, 1, 2, 8, 9],
    LATT: [0, 1, 2, 8, 9], TUBE: [14, 15], THROAT: [0, 1, 13, 14, 15, 10, 10], WALKER: [0, 0], FRAME: [0, 1, 2, 3, 8], DECK: [0, 1, 2, 3], SEEN: [0, 1, 13, 12], BACK: [0, 1, 2],
    TANK: [0, 1, 2, 14, 14, 15], BAND: [0, 1, 8, 9, 10], CAGE: [0, 1, 2, 8, 9], RAW: [0, 1, 8, 9, 10], PALE: [0, 1, 8, 9, 10], FLOOR: [0, 1, 8, 9, 10], SKIN: [0, 1, 2, 14], HAIR: [8, 9, 10, 10], JACK: [0, 1, 2, 3], TAG: [9, 15, 10], BOOT: [0, 1, 2]})
_d.update({MINI0 + a: b for a, b in props.MINI_RAMPS.items()})
_d[MINI0 + props.SLEEVE] = [2, 14, 14, 14]                                    # the one orange sleeve, whoever lights it
for k, v in _d.items(): R[k, :len(v)] = v; NR[k] = len(v)
OWN[[WIN, BLIND, FIN, TUBE, THROAT, SEEN, BACK, COLD, TAG, MINI0 + 13, MINI0 + props.SLEEVE] + [k for k in range(30) if F.OWN[k]]] = 1
@njit(fastmath=True)
def bell(u, r, L, r0, r1):
    """u from the throat (0) to the lip (L), r from the axis -> distance, and the inside or not"""
    q = clamp(u / L, 0., 1.); w = r0 + (r1 - r0) * q ** .62; t = max(abs(r - w) * .72 - .28, max(-u, u - L)); inn = r < w
    k = u - math.floor(u / 4. + .5) * 4.
    if not inn and u > 2: t = min(t, max(abs(r - w - .35) * .72 - .3, max(abs(k) - .22, u - L)))
    t = min(t, max(abs(r - w) - .7, abs(u - L) - .35)); return t, inn
# ------------------------------------------------------------------ the sunset
CX = -54.; ROOTR = 9.5; NF_ = 9; A0 = 25 * math.pi / 180; AW = (180 - 50) * math.pi / 180 / NF_
@njit(fastmath=True)
def flen(i): return 47. if i == 4 else (29. if i == 6 else (46. - .35 * (i - 4) ** 2 + 1.2 * (h2(i, 3.) - .5)))         # the seventh is broken off short
@njit(fastmath=True)
def sunset(x, y, z, P):
    bd = box(x - 2., y, z - 5., 98., 14.5, 46., .1); lost = 1e9; lm = 0
    if False:                                                                                                          # one container has come loose: it did not slow when the ship did
        a, b, c = x + 104., y + 14., z - 45.; lost = ln(a, b, c) - 8.
        if lost < 2.: lost, lm = cargo(0, a * .8 + c * .6, b, c * .8 - a * .6, 1.)
    if bd > 4.: return (bd, HULL) if bd < lost else (lost, lm)
    r = hyp(y, z); ax = abs(x - CX); d = 1e9; m = HULL
    # ---- where they live: a tower of four storeys, lying down. A burning engine makes its foot the floor
    if x > 28.:
        g = ngon(y, z, 8, 0.)
        for k in range(4):
            c, h, w = (43., 7., 10.2) if k == 0 else ((57., 7.6, 7.8) if k == 1 else ((69.5, 5.2, 5.4) if k == 2 else (77., 3.4, 3.2)))
            t = max(g - w, abs(x - c) - h)
            if t < d: d = t; m = HULL
            t = max(abs(g - w - .1) - .55, abs(x - c - h + .4) - .5)                                                      # a cornice at the head of each storey
            if t < d: d = t; m = TRIM
        a = math.atan2(z, y); q = a - math.floor(a / (math.pi / 4) + .5) * (math.pi / 4) - math.pi / 8 * (1 if a - math.floor(a / (math.pi / 4) + .5) * (math.pi / 4) > 0 else -1)
        t = max(abs(r * math.sin(q)) - .28, max(abs(x - 58.) - 23., r - (11.9 - .26 * max(x - 40., 0.) + .9)))              # ribs up the eight corners
        t = max(t, 2. - r)
        if t < d: d = t; m = TRIM
        t = cap(x, y, z, 80., 0., 0., 99., 0., 0., 1.3, .12)
        if t < d: d = t; m = TRIM
        # eight tall windows, one a berth, and the bridge
        u = x - 50.9 - clamp(math.floor((x - 50.9) / 1.75 + .5), 0., 7.) * 1.75; i = int(clamp(math.floor((x - 50.9) / 1.75 + .5), 0., 7.))
        t = max(box(u, 0., z, .52, 1., 2.7, .5), abs(abs(y) - 7.8) - .25)
        if t < d: d = t - .02; m = BLIND if i == 5 else WIN
        t = max(max(g - 5.75, 5. - g), abs(x - 70.4) - 1.9); t = max(t, abs(z) - 3.6)
        if t < d: d = t; m = WIN
        t = max(max(g - 5.95, 5. - g), max(abs(x - 70.4) - 2., min(abs(abs(z) - 1.2) - .16, abs(x - 70.9) - .15)))
        if t < d: d = t; m = DARK
    # ---- the lattice, the cargo in two rows either side of it, and the tube that goes through it all
    if x > -46. and x < 42.:
        t = truss(x + 2., y, z, 38., 1.5, 1.5, 4.8, .22)
        if t < d: d = t; m = LATT
        t = cyl(y, z, x + 4., .75, 42., .1)
        if t < d: d = t; m = TUBE
        i = clamp(math.floor((x + 1.) / 14.4 + .5), -2., 2.); u = x + 1. - i * 14.4; s = i * 2 + (1. if z > 0 else 0.) + (.5 if y > 0 else 0.)
        if not (i == 1. and z > 0):
            t, mm = cargo(int(h2(s, 4.) * 3.99), u, abs(y) - 4.4, abs(z) - 5.4, s + 3.)
            if t < d: d = t; m = mm
        v = x + 1. - clamp(math.floor((x + 1.) / 14.4) + .5, -2.5, 2.5) * 14.4
        t = max(box(v, abs(y) - 3.6, abs(z) - 4.4, .5, 1.6, 4.2, .1), -9.); t = min(t, box(v, y, z, .5, 4.6, .7, .1))
        if t < d: d = t; m = LATT
    if x < -20.:
        t = cyl(y, z, x + 41.5, 12.2, 1.0, .3)                                                                           # the shield: they live in its shadow
        if t < d: d = t; m = SHIELD
        t = max(abs(r - 12.2) - .4, abs(x + 41.5) - 1.3)
        if t < d: d = t; m = TRIM
        # the reactor
        t = max(ln(x - CX, y, z) - 8.4, -max(abs(ax - 3.) - .3, 7.9 - ln(x - CX, y, z)))
        if t < d: d = t; m = BELL
        # ---- the half sun: nine blades
        X, Z = x - CX, z; rho = hyp(X, Z)
        if Z > 0 and abs(y) < 4.:
            th = math.atan2(Z, X); i = int(clamp(math.floor((th - A0) / AW), 0., NF_ - 1.)); a = th - A0 - (i + .5) * AW; L = flen(i); u, v = rho * math.cos(a), rho * math.sin(a)
            w = u * math.tan(AW / 2) - .38; tip = (abs(v) * .72 + (u - L) * .69) if i != 6 else u - L - 2.2 * math.sin(v * 2.1) - v * .6
            t = max(max(abs(v) - w, tip), max(ROOTR - u, abs(y) - .3)); mm = COLD if i == 2 else FIN
            if t < d: d = t; m = mm
            t = max(max(abs(abs(v) - w) - .16, max(tip, ROOTR - u)), abs(y) - .55); t = min(t, max(max(abs(tip) - .2, abs(v) - w), max(abs(y) - .5, 12. - u)))
            if t < d: d = t; m = FRAME
            t = max(abs(v) - .26, max(abs(y) - .75, max(tip + .5, ROOTR - 2. - u)))
            if t < d: d = t; m = FRAME
            if i == 2:                                                                                                    # the cold one was split across and laced
                q = abs((u - 27. + v * .35)) - .28; e = abs(v * 1.1 - math.floor(v * 1.1 + .5)); t = max(max(abs(u - 27. + v * .35) - 1.5, e - .2), max(abs(y) - .8, abs(v) - w))
                d = max(d, -max(q, abs(v) - w)) if m == COLD else d
                if t < d: d = t; m = TRIM
        if abs(y) >= 4.: d = min(d, abs(y) - 3.2)
        elif Z <= 0: d = min(d, max(.3 - Z, 0.) + 8.)
        # ---- and under it, as on water, a ladder of bars
        if z < -9. and abs(y) < 4.:
            k = clamp(math.floor((-z - 15.) / 4.6 + .5), 0., 5.); w = 25. - 3.6 * k + (4. if k == 2 else 0.); X = x - CX - 2.2 * (h2(k, 9.) - .5) * k
            t = max(max(abs(X) - w - (.6 * (z + 15. + 4.6 * k)), abs(z + 15. + 4.6 * k) - 1.45), abs(y) - .3)
            if t < d: d = t; m = FIN
            t = max(max(abs(abs(z + 15. + 4.6 * k) - 1.45) - .16, abs(X) - w - .6), abs(y) - .5)
            if t < d: d = t; m = FRAME
        t = max(box(ax - 5.5, y, z + 22., .45, .7, 17.5, .1), -99.)
        if t < d: d = t; m = FRAME
        # ---- the engine
        t = min(cyl(y, z, x + 64., 3.6, 3.2, .4), cap(x, abs(y), abs(z), -60., 4., 4., -74., 5., 5., .3, .3))
        if t < d: d = t; m = LATT
        t, inn = bell(-66. - x, r, 27., 2.6, 13.2)
        if t < d: d = t; m = THROAT if inn else BELL
    return (d, m) if d < lost else (lost, lm)
@njit(fastmath=True)
def sunset_phase(x, y, z, nx, ny, nz, m, P):
    if m < 30: return cargo_phase(1 if m == F.C2 else 0, x, y, z, nx, ny, nz, m, 0.)
    if m == FIN or m == COLD: return hyp(x - CX, z) * 2.2 if z > 0 else z * 4.
    if m == HULL: return x * 2. if abs(nx) < .8 else hyp(y, z) * 2.5
    if m == BELL or m == THROAT: return x * 1.8 if x < -64. else z * 2.
    return x * 2. + z * .7
# ------------------------------------------------------------------ who stands in the window of the bridge: u to the right, v up, metres, seen from outside with the nose up
@njit(fastmath=True)
def people(u, v, s):
    """-> 0 nobody, 1 a dark body, 2 red hair, 3 the baton. s: how far it has begun to glow"""
    a = u + 1.75                                                                       # the captain: very tall and thin, rings up the neck
    if ell(a, 0., v - .98, .30, 1., .40) < 0 or (abs(a) < .17 + .05 * (math.sin(v * 38.) > 0) and -.4 < v < .8) or (v < -.2 and abs(a) < .55 + .10 * (-.2 - v)): return 1
    a = u - .15                                                                        # the engineer: broad, flat cap
    if ell(a, 0., v + .02, .38, 1., .42) < 0 or (abs(v - .33) < .13 and -.62 < a < .46) or (v < -.42 and abs(a) < .95 - .5 * max(v + .62, 0.) * 4): return 1
    a = u - 2.05                                                                       # behind them the girl: bob, collar
    if s > 0 and abs(a + .98 + (v + .9) * .12) < .05 and -1.35 < v < -1.35 + 1.15 * s: return 3
    f = ell(a, 0., v - .05, .24, 1., .30); h = max(ell(a, 0., v - .12, .42, 1., .44), -(v + .22 + .10 * math.sin(a * 17.)))
    if f < 0 and v < .16: return 1
    if h < 0: return 2
    if v < -.12 and v > -.75 and abs(a) < .52 + .35 * (v + .12) * -.4 and abs(a) > .10 - .3 * (v + .12): return 1
    if v <= -.6 and abs(a) < .62: return 1
    return 0
# ------------------------------------------------------------------ 1: one tank, whole; and the cage it was in
@njit(fastmath=True)
def salvage(x, y, z, P):
    """the cage lies along x round (0, 0, 0), its -x end bitten open; the tank floats at P[0..2], turned by P[3]"""
    a, b, c = x - P[0], y - P[1], z - P[2]; cs, sn = math.cos(P[3]), math.sin(P[3]); a, c = a * cs - c * sn, a * sn + c * cs; cs, sn = math.cos(P[4]), math.sin(P[4]); a, b = a * cs - b * sn, a * sn + b * cs
    r = ln(a, b, c); d = 1e9; m = TANK
    if r > 4.5: d = r - 3.6
    else:
        d = r - 1.95; m = TANK; g = hyp(b, c)
        d = max(d, -max(abs(abs(a) - .62) - .035, 1.90 - r))
        t = max(abs(r - 1.98) - .10, abs(a) - .22)
        if t < d: d = t; m = BAND
        t = min(cyl(b, c, abs(a) - 2.0, .62, .22, .06), cyl(b, c, abs(a) - 2.35, .26, .30, .04))
        if t < d: d = t; m = BAND
        t = max(abs(r - 2.05) - .09, min(abs(b), abs(c)) - .09)                          # straps
        if t < d: d = t; m = BAND
        t = box(a, abs(b) - 2.18, c, .42, .12, .42, .05)
        if t < d: d = t; m = BAND
    ax = abs(x); w = hyp(y, z)
    if max(ax - 7.1, w - 3.2) > 4.: e = max(ax - 7.1, w - 3.2) - 2.2; return (d, m) if d < e else (e, CAGE)
    g = 1.; bt = 1.; side = P[5]; X, Y, Z_ = x, y, z
    if x < -.6:
        u = min((-.6 - x) / 4.6, 1.5); q = bt * u ** 1.6 * (.62 + .60 * math.cos(math.atan2(z, y) - side) + .22 * math.sin(3 * math.atan2(z, y) + 1.)); g = 1 + max(q, -.3); Y /= g; Z_ /= g; X += .9 * u * u * (1 if y > 0 else -.4); ax = abs(X); w = hyp(Y, Z_)
    e = hyp(abs(Y) - 1.72, abs(Z_) - 1.72) - .19; end = 5.7 if x > 0 else 4.9 + 1.3 * math.sin(Y * 2.3 + Z_ * 1.1); t = max(e, ax - end); s = max(abs(Y), abs(Z_))
    v = ax - clamp(math.floor(ax / 3.7), 0., 1.) * 3.7 - 1.85; t = min(t, max(abs(s - 1.72) - .16, max(abs(v) - .17, ax - end)))
    if x < -1.2: t = max(t, 1.5 - ln(x + 3.9, y - 2.2 * math.cos(side), z - 2.2 * math.sin(side)))    # what the mouth took
    if x > 0:
        t = min(t, max(abs(s - 1.72) - .19, abs(ax - 5.55) - .2)); t = min(t, max(hyp((abs(Y) - abs(Z_)) * .7071, ax - 5.55) - .17, s - 1.8)); t = min(t, max(w - .95, abs(ax - 6.2) - .15))
    if x < -.6: t *= .5
    return (t, CAGE) if t < d else (d, m)
# ------------------------------------------------------------------ 2: a wall folded like a letter, one fold of it open; the ground; the Anarchist
WX = np.array([-30., -12.5, -9.4, -7.9, -4.9, -3.3, -.75, .95, 9.4, 10.3, 2.35, 4.3, 5.9, 8.8, 10.4, 30.])
WY = np.array([ 6.,    3.6,  1.2,  3.9,  1.9, 4.6,  2.3, 2.2, 15., 14.4,  2.05, 3.9, 1.3, 3.6, 1.0, 4.])
@njit(fastmath=True)
def folds(x, y):
    """distance to a broken line in the plan, + in front of it"""
    n = WX.shape[0]; b = 1e18; c = False
    for i in range(n - 1):
        ax, ay = WX[i], WY[i]; ux, uy = WX[i + 1] - ax, WY[i + 1] - ay; px, py = x - ax, y - ay; t = clamp((px * ux + py * uy) / (ux * ux + uy * uy), 0., 1.); q = (px - ux * t) ** 2 + (py - uy * t) ** 2; b = min(b, q)
        if (ax > x) != (WX[i + 1] > x) and y > ay + uy * (x - ax) / ux: c = not c
    d = math.sqrt(b); return -d if c else d
@njit(fastmath=True)
def cliff(x, y, z, P):
    d = z; m = FLOOR
    xx = x + .10 * z; t = folds(xx, y - .05 * z)
    top = (z - (4.1 + .42 * (x + 1.))) * .92; t = max(t, top) * .97
    t = max(t, -max(abs(z - 2.95 - .10 * x) - .012, -.10 - t)) if t < .3 else t          # the sheet is made of sheets: one thin joint
    if t < d: d = t; m = PALE
    if P[53] > 0:
        t, k = mini(x, y, z, P)
        if t < d: d = t; m = MINI0 + k
    return d, m
# ------------------------------------------------------------------ 3: the navigator, let go. Local axes: x her left, y ahead, z up her spine
@njit(fastmath=True)
def limb2(x, y, z, sx, sy, sz, a, b, l1, l2, r0, r1, r2, out):
    """two bones from s: a pitch forward of the first, b of the second beyond it (0 hangs straight down), out: how far to the side"""
    kx, ky, kz = sx + out * l1, sy + l1 * math.sin(a), sz - l1 * math.cos(a); ex, ey, ez = kx + out * .6 * l2, ky + l2 * math.sin(b), kz - l2 * math.cos(b)
    return min(cap(x, y, z, sx, sy, sz, kx, ky, kz, r0, r1), cap(x, y, z, kx, ky, kz, ex, ey, ez, r1, r2)), kx, ky, kz, ex, ey, ez
@njit(fastmath=True)
def adrift(x, y, z, P):
    s = P[0]; b = ln(x, y, z - .1) - 1.25
    if b > .5: return b, JACK
    d = smin(cap(x, y, z, 0., .02, -.02, 0., -.02, .12, .125, .10), cap(x, y, z, 0., -.02, .28, 0., -.03, .44, .15, .14), .10); m = JACK if z > .16 else (SKIN if z > .06 else JACK)
    for k in range(2):
        g = 1. if k == 0 else -1.; w = math.sin(s * 1.1 + k * 2.4) * .10
        t, a1, a2, a3, e1, e2, e3 = limb2(x, y, z, g * .17, -.03, .46, 1.05 + .3 * k + w, 1.75 - .5 * k + w * 2, .29, .27, .062, .048, .034, g * .62)
        if t < d: d = t; m = JACK
        t = ln(x - e1, y - e2, z - e3) - .052
        if t < d: d = t; m = SKIN
        t, a1, a2, a3, e1, e2, e3 = limb2(x, y, z, g * .085, 0., -.06, .75 - .45 * k + w, .10 - .75 * k + w, .44, .43, .092, .066, .045, g * .22)
        if t < d: d = t; m = BOOT
        t = cap(x, y, z, e1, e2, e3, e1, e2 + .16, e3 - .10, .048, .036)
        if t < d: d = t; m = BOOT
    t = min(cap(x, y, z, 0., -.03, .52, 0., .03, .60, .05, .05), ell(x, y - .05, z - .70, .085, .10, .12))
    if t < d: d = t; m = SKIN
    a = math.atan2(x, z - .74); t = ell(x * (1 + .10 * math.sin(a * 7 + s)), y + .10, z - .80 - .05 * math.sin(a * 5.), .40, .32, .36) * .7
    if t < d and not (y > .06 and abs(x) < .09 and z < .80): d = t; m = HAIR
    return d, m
# ------------------------------------------------------------------ all of it
@njit(fastmath=True)
def scene(kind, x, y, z, P):
    if kind == 0: return sunset(x, y, z, P)
    if kind == 1: return salvage(x, y, z, P)
    if kind == 2: return cliff(x, y, z, P)
    if kind == 4: return cargo(int(P[0]), x, y, z, P[1])
    return adrift(x, y, z, P)
@njit(fastmath=True)
def phase(kind, x, y, z, nx, ny, nz, m, P):
    if kind == 0: return sunset_phase(x, y, z, nx, ny, nz, m, P)
    if kind == 1:
        if m == TANK: return ((x - P[0]) * math.sin(P[3]) + (z - P[2]) * math.cos(P[3])) * 9.
        return (x + z * .3 + y * .3) * 6.
    if kind == 2:
        if m == PALE: return (z + .35 * x) * 13.
        if m == FLOOR: return (x * .30 + y) * 11.
        return z * 60.
    if kind == 4: return cargo_phase(1 if m == F.C2 else 0, x, y, z, nx, ny, nz, m, 0.)
    return (z + .4 * x) * 40.
@njit(parallel=True, fastmath=True, cache=True)
def trace(kind, W, H, win, C, P, L, far, amb, eps, t0):
    x0, y0, x1, y1 = win; M = np.full((y1 - y0, x1 - x0), -1, np.int16); T = np.zeros(M.shape, np.float32); Fz = np.zeros(M.shape, np.float32); K = np.full(M.shape, -1, np.int8); Z = np.full(M.shape, 1e9, np.float32)
    for jj in prange(y1 - y0):
        for ii in range(x1 - x0):
            j = jj + y0; i = ii + x0; sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W
            dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t = t0; m = -1; mm = -1
            for _ in range(260):
                d, mm = scene(kind, C[0] + dx * t, C[1] + dy * t, C[2] + dz * t, P)
                if d < eps * t + 1e-5: m = mm; break
                t += d * .86
                if t > far: mm = -1; break
            if m < 0: m = mm
            if m < 0: continue
            x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = max(4e-4, t * eps * 1.5)
            a = scene(kind, x + e, y - e, z - e, P)[0]; b = scene(kind, x - e, y - e, z + e, P)[0]; c = scene(kind, x - e, y + e, z - e, P)[0]; g = scene(kind, x + e, y + e, z + e, P)[0]
            nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n
            oc = 0.; w = 1.; s = .02 * (1 + min(t, 60) * .3)
            for q in range(1, 4): hh = s * q * 1.9; oc += max(hh - scene(kind, x + nx * hh, y + ny * hh, z + nz * hh, P)[0], 0.) / hh * w; w *= .6
            ao = clamp(1 - .5 * oc, .15, 1.); tone = amb * ao * (.65 + .35 * nz); best = 0.; cls = -1
            for l in range(L.shape[0]):
                q = L[l]
                if q[4] <= 0: continue
                if q[0] == 0: lx, ly, lz, D = q[1], q[2], q[3], far * .5; at = 1.
                else:
                    lx, ly, lz = q[1] - x, q[2] - y, q[3] - z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D; at = 1. / (1. + (D / q[6]) ** 2); co = -(lx * q[7] + ly * q[8] + lz * q[9])
                    if co < q[11]: continue
                    if q[10] > q[11]: at *= clamp((co - q[11]) / (q[10] - q[11]), 0., 1.)
                nl = nx * lx + ny * ly + nz * lz
                if nl <= 0: continue
                v = q[4] * at * nl
                if v < .02: continue
                sh = 1.; s = max(.004, 4 * e); ox, oy, oz = x + nx * e * 3, y + ny * e * 3, z + nz * e * 3
                for _ in range(60):
                    if s > D - q[13]: break
                    d, mm = scene(kind, ox + lx * s, oy + ly * s, oz + lz * s, P)
                    if d < .0006 + e * .2: sh = 0.; break
                    sh = min(sh, 26 * d / s); s += max(d * .95, .004 + e * 1.5)
                v *= clamp(sh, 0., 1.) * (.5 + .5 * ao); tone += v
                if v > best: best = v; cls = int(q[5])
            M[jj, ii] = m; T[jj, ii] = tone; K[jj, ii] = cls if best > .3 * tone else -1; Z[jj, ii] = t; Fz[jj, ii] = phase(kind, x, y, z, nx, ny, nz, m, P)
    return M, T, Fz, K, Z
@njit(parallel=True, fastmath=True, cache=True)
def heat(M, T, K, Z, C, W, H, x0, y0, burn, dim, folk, bat):
    """what glows by itself. dim: how bright the windows are. folk 1: somebody stands in the bridge window"""
    for j in prange(M.shape[0]):
        for i in range(M.shape[1]):
            m = M[j, i]
            if m < 0: continue
            sx, sy = (i + x0 + .5 - W / 2) / W, (H / 2 - j - y0 - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            q = Z[j, i] / ln(dx, dy, dz); x, y, z = C[0] + dx * q, C[1] + dy * q, C[2] + dz * q
            if m == WIN:
                if x < 66.: M[j, i] = BLIND; T[j, i] = .30 + .3 * vn(x * 2., z * .8); continue               # the berths are asleep; one window is lit, the bridge
                T[j, i] = clamp(.55 + .30 * (x - 68.5) / 3.8 + .5 * (vn(x * 1.3, z * 1.3 + 7.) - .5) * (1 - .7 * folk), .05, .97) * dim
                if folk > 0:
                    k = people(-z * .92 if y > 0 else z * .92, (x - 70.1) * .92, bat)
                    if k > 0: M[j, i] = SEEN; T[j, i] = .22 if k == 1 else (.70 if k == 2 else 1.)
            elif m == TUBE: T[j, i] = .97 * dim
            elif m == THROAT: u = clamp((-66. - x) / 27., 0., 1.); T[j, i] = clamp(burn * (1.25 - .35 * u) + .0, .03, .98)
            elif m == FIN:
                if z > 0:
                    th = math.atan2(z, x - CX); n = int(clamp(math.floor((th - A0) / AW), 0., NF_ - 1.)); u = (hyp(x - CX, z) - ROOTR) / 37.; k = .05 * (h2(n, 5.) - .5)
                else: n = int(math.floor((-z - 15.) / 4.6 + .5)); u = (-z - 10.) / 31. + .010 * abs(x - CX); k = .0
                t = (1 - clamp(u, 0., 1.) ** .85) * .97 + .03 + k; T[j, i] = clamp(t * .84 * (1 - burn) + (t * .52 + .50) * burn, .02, .985)
            else: continue
            K[j, i] = -1
@njit(parallel=True, fastmath=True, cache=True)
def jet(img, Z, C, S0, A, tanh, k, n, lin, reg, near, reach, end=1e9):
    """a ruled fan of fire (plates.shaft2). Lengths in the picture's units"""
    H, W = Z.shape
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; vx, vy, vz = C[3] * C[12] + C[6] * sx + C[9] * sy, C[4] * C[12] + C[7] * sx + C[10] * sy, C[5] * C[12] + C[8] * sx + C[11] * sy
            q = ln(vx, vy, vz); dx, dy, dz = vx / q, vy / q, vz / q; wx, wy, wz = C[0] - S0[0], C[1] - S0[1], C[2] - S0[2]
            b = dx * A[0] + dy * A[1] + dz * A[2]; d0 = dx * wx + dy * wy + dz * wz; e = A[0] * wx + A[1] * wy + A[2] * wz; den = 1 - b * b
            if den < 1e-6: continue
            t = (b * e - d0) / den; u = (e - b * d0) / den
            if u <= near or t <= 0 or t > Z[j, i] or u > end: continue
            cx, cy, cz = dy * A[2] - dz * A[1], dz * A[0] - dx * A[2], dx * A[1] - dy * A[0]; q = (cx * wx + cy * wy + cz * wz) / math.sqrt(den) / (u * tanh)
            if abs(q) >= 1: continue
            c = k * math.sqrt(1 - q * q) * math.exp(-(u - near) / reach) * min(1., 2.2 * (1 - u / end)); f = (math.asin(q) / math.pi + .5) * n; r = abs(f - math.floor(f) - .5); px = n * (t / (C[12] * W)) / (u * tanh * 3.14) + 1e-9
            a = clamp((c * .5 - r) / px + .5, 0., 1.) if px < .5 else min(c, 1.)
            for h in range(3): img[j, i, h] = img[j, i, h] * (1 - a) + lin[reg, h] * a
def seen(cam, at, A, sc): return np.concatenate([A @ (cam.eye - np.asarray(at, float)) / sc, A @ cam.f, A @ cam.r, A @ cam.u, [cam.mm / 36]])      # the camera in a thing's own axes and metres
def window(C, W, H, lo, hi, pad=6):
    """the part of the page a box can be in"""
    P = np.array([[(lo, hi)[a][0], (lo, hi)[b][1], (lo, hi)[c][2]] for a in (0, 1) for b in (0, 1) for c in (0, 1)], float) - C[:3]; d = P @ C[3:6]
    if d.max() <= 0: return None
    if d.min() < .5: return (0, 0, W, H)
    x = W / 2 + W * C[12] * (P @ C[6:9]) / d; y = H / 2 - W * C[12] * (P @ C[9:12]) / d; r = (max(int(x.min()) - pad, 0), max(int(y.min()) - pad, 0), min(int(x.max()) + pad, W), min(int(y.max()) + pad, H)); return r if r[2] > r[0] and r[3] > r[1] else None
def lay(img, Z, r, im, M, z, halo):
    """into the picture, nearest wins, a dark line round it"""
    x0, y0, x1, y1 = r; I, D = img[y0:y1, x0:x1], Z[y0:y1, x0:x1]; on = (M >= 0) & (z < D)
    if halo > 0: k = cv2.dilate(on.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(halo * Z.shape[1] / 3840)) + 1,) * 2)) > 0; I[k & ~on] = LIN[0]
    I[on] = im[on]; D[on] = z[on]
SUNS = lambda k=1.: [light(1, (-46, s * 9, 26), 1.25 * k, 14, 42.) for s in (1, -1)] + [light(1, (-46, s * 9, -20), .8 * k, 14, 34.) for s in (1, -1)]
def ship(img, Z, cam, at, A, sc=1., burn=0., lights=(), amb=.10, dim=1., folk=0, bat=0., halo=5., pitch=6.5, far=2500., glow=1.):
    H, W = Z.shape; A = np.asarray(A, float); C = seen(cam, at, A, sc); r = window(C, W, H, (-94, -15, -42), (100, 15, 48))
    if r is None: return None
    q = np.maximum(np.maximum(np.array([-94, -15, -42.]) - C[:3], C[:3] - np.array([100, 15, 48.])), 0); L = np.array([*(SUNS(glow) if glow > 0 else []), *lights], float)
    M, T, Fz, K, z = trace(0, W, H, r, C, np.array([burn]), L, far, amb, .45 / C[12] / W, max(.02, float(np.linalg.norm(q)) * .98)); heat(M, T, K, z, C, W, H, r[0], r[1], burn, dim, folk, bat)
    lay(img, Z, r, burin.engrave(M, T, Fz, K, R, NR, OWN, pitch * W / 1920, .10, LIN), M, z * sc, halo); return C
def solid(kind, img, Z, cam, P, lights, lo, hi, at=(0, 0, 0), A=np.eye(3), sc=1., amb=.08, far=400., halo=0., pitch=6.5, tweak=None):
    H, W = Z.shape; C = seen(cam, at, np.asarray(A, float), sc); r = window(C, W, H, lo, hi)
    if r is None: return
    M, T, Fz, K, z = trace(kind, W, H, r, C, np.asarray(P, float), np.array(lights, float), far, amb, .45 / C[12] / W, .02)
    if tweak: tweak(M, T, K, z)
    lay(img, Z, r, burin.engrave(M, T, Fz, K, R, NR, OWN, pitch * W / 1920, .10, LIN), M, z * sc, halo)
