"""Two freighters, each one distance field in metres. x forward (the nose), y across, z up only for the picture's sake.

    sunset(x, y, z, P)   190 m. A stepped tower lying on its side (crew), a lattice with cargo and the lit tube, a shield, a half sun of radiators over a ladder of bars, one bell
    aurora(x, y, z, P)   about 100 m. A six-sided house, an open deck, a hanging fold of radiator standing on it for its whole length, cargo under it, two bells
    heat(...)            what glows by itself: written over trace's tone afterwards, from where on the ship a point is
P[0]: 1 while the engine burns. P[1]: how far the tug still has to bring its container (aurora)."""
import sys, os, math, pathlib
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[3]
os.environ.setdefault('NUMBA_NUM_THREADS', '8')
sys.path[:0] = [str(ROOT / 'saga'), str(ROOT / 'saga/designs/round2/field')]
import numpy as np
from numba import njit, prange
import burin
from burin import ln, clamp, smax, smin, box, cyl, cap, h2, vn
import kit as F                                  # the cargo field: containers with an axle, the lattice, the tug
from kit import cargo, cargo_phase, truss, ngon, hyp
from tug import tug_pose
HULL, TRIM, DARK, WIN, BLIND, FIN, COLD, BELL, LATT, TUBE, THROAT, WALKER, FRAME, DECK, SEEN, BACK, LACQ, SHIELD = range(40, 58)
NM = 64
def tables(burn=False):
    R = np.zeros((NM, 8), np.int64); NR = np.full(NM, 2, np.int64); OWN = np.zeros(NM, np.int64)
    d = dict(F.RAMPS); d.update({F.C0: [0, 1, 2, 3, 8], F.C1: [0, 1, 2, 3, 3], F.C2: [0, 1, 2, 8, 9], F.C3: [0, 1, 2, 8, 9], F.STEEL: [0, 1, 2, 8, 9], F.RETRO: [0, 1, 2, 8, 9]})
    d.update({HULL: [0, 1, 2, 8, 9, 10], TRIM: [0, 1, 8, 9, 10], DARK: [0, 1, 2, 3], WIN: [14, 15, 15], BLIND: [0, 0], FIN: [13, 14, 15, 10, 10] if burn else [1, 2, 3, 13, 14, 15, 15], COLD: [0, 1, 1, 2], LACQ: [0, 1, 1, 2, 8, 9], SHIELD: [0, 1, 2, 3, 8], BELL: [0, 1, 2, 8, 9],
              LATT: [0, 1, 2, 8, 9], TUBE: [14, 15], THROAT: [14, 15, 10, 10] if burn else [0, 0, 1], WALKER: [0, 0], FRAME: [0, 1, 2, 3, 8], DECK: [0, 1, 2, 3], SEEN: [0, 0], BACK: [0, 1, 2]})
    for k, v in d.items(): R[k, :len(v)] = v; NR[k] = len(v)
    OWN[[WIN, BLIND, FIN, TUBE, THROAT, WALKER, SEEN, BACK, COLD] + [k for k in range(30) if F.OWN[k]]] = 1
    return R, NR, OWN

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
    if P[0] > 0:                                                                                                          # one container has come loose: it did not slow when the ship did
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
# ------------------------------------------------------------------ the aurora
@njit(fastmath=True)
def fold(x): return -1.1 + 1.5 * math.sin(.46 * x + 1.1 * math.sin(.15 * x))
@njit(fastmath=True)
def high(x):
    x -= 14.; return 15. + 5. * math.sin(.075 * x - 1.9) + 1.6 * math.sin(.23 * x + 1.) - .010 * max(x + 16., 0.) ** 2
@njit(fastmath=True)
def person(x, y, z):
    """somebody walking, 1.8 m, going toward -x; feet on z = 0"""
    if z > 3. or abs(x) > 2. : return max(z - 2., abs(x) - 1.)
    d = min(cap(x, y, z, 0., .1, .98, -.27, .1, .54, .095, .07), cap(x, y, z, -.27, .1, .54, -.33, .1, .12, .065, .045)); d = min(d, cap(x, y, z, -.33, .1, .10, -.50, .1, .04, .05, .035))
    d = min(d, min(cap(x, y, z, 0., -.1, .98, .16, -.1, .55, .095, .07), cap(x, y, z, .16, -.1, .55, .46, -.1, .22, .065, .045))); d = min(d, cap(x, y, z, .46, -.1, .22, .38, -.1, .05, .05, .035))
    d = smin(d, cap(x, y, z, .0, 0., 1.0, -.05, 0., 1.42, .12, .15), .05); d = min(d, cap(x, y, z, -.05, 0., 1.45, -.08, 0., 1.58, .06, .06)); d = min(d, burin.ell(x + .10, y, z - 1.70, .115, .10, .145))
    d = min(d, min(cap(x, y, z, -.05, .2, 1.42, .16, .24, 1.12, .055, .045), cap(x, y, z, .16, .24, 1.12, .02, .24, .86, .045, .035))); d = min(d, min(cap(x, y, z, -.05, -.2, 1.42, -.24, -.24, 1.14, .055, .045), cap(x, y, z, -.24, -.24, 1.14, -.46, -.22, 1.06, .045, .035)))
    return d
@njit(fastmath=True)
def house(X, y, z):
    d = 1e9; m = LACQ
    ax = abs(X); s = max(z - 17.5, -13.5 - z); s = max(s, (ax - 8.2) * .856 + (z - 9.5) * .52); s = max(s, (ax - 8.2) * .985 - (z - 9.5) * -.172 * -1. )
    t = smax(s, abs(y) - 5., .5); d = t; m = LACQ
    t = max(max(abs(s + .1) - .42, abs(abs(y) - 5.) - .22), -9.)                                                     # chrome along the edges
    if t < d: d = t; m = TRIM
    i = int(clamp(math.floor((6.2 - z) / 3.5 + .5), 0., 3.)); u, v = ax - 2.1, z - 6.2 + 3.5 * i; q = hyp(u, v)
    if y > 0:
        d = max(d, -max(q - 1.2, 4.55 - y))
        t = max(abs(q - 1.3) - .16, abs(y - 5.05) - .18)
        if t < d: d = t; m = TRIM
        t = max(q - 1.25, abs(y - 4.5) - .1)
        if t < d:
            d = t; m = WIN; k = i * 2 + (1 if X > 0 else 0)
            if k == 5: m = BLIND
            if k == 2 and min(hyp(u + .05, v + .1) - .36, max(hyp(u + .05, v + 1.15) - .78, v + .4)) < 0: m = SEEN      # somebody is awake
    t = max(box(X, y, z - 12.4, 4.1, 5.3, .85, .3), -(abs(y) - 4.9))                                                   # the bridge
    if t < d: d = t; m = WIN
    t = box(X + 8.0, y, z - 6.0, 1.1, 2.6, 2.4, .5)                                                                    # a bay to look out of: aft, along the light
    if t < d: d = t; m = TRIM
    t = box(X + 8.6, y, z - 6.1, .62, 2.25, 1.9, .3); t = min(t, box(X + 8.1, y, z - 6.1, .95, 2.75, 1.75, .3))
    if t < d: d = t; m = WIN
    t = box(X + 7.4, y - .8, z - 2.0, .8, .75, 1.35, .3)                                                              # the door on to the deck
    if t < d: d = t; m = WIN
    return d, m
@njit(fastmath=True)
def aurora(x, y, z, P):
    bd = box(x + 5., y, z, 50., 13., 31., .1)
    if bd > 4.: return bd, HULL
    d = 1e9; m = HULL; r = hyp(y, z)
    # ---- the house: six sides, high shoulders, black and chrome. Eight round windows are the eight berths
    e = box(x - 35., y, z - 1.5, 8., 5.6, 14., .1)
    if e < 3.: d, m = house((x - 35.) / .8, y / .8, (z - .4) / .8); d *= .8
    else: d = e
    # ---- the deck between the house and the engine, open; and what stands on it
    t = box(x - 1.3, y, z, 28.7, 2.7, .7, .1)
    if t < d: d = t; m = DECK
    t = box(x - 1.3, abs(y) - 2.7, z, 28.7, .16, .85, .05)
    if t < d: d = t; m = TRIM
    h = x + .5 - math.floor(x / 7.2 + .5) * 7.2
    if y > 0 and x > -27. and x < 28.: 
        t = min(cap(x, y, z, -26., 2.75, 2., 27., 2.75, 2., .045, .045), box(h, y - 2.75, z - 1.3, .05, .05, .75, .01))
        if t < d: d = t; m = TRIM
    H = high(x); yc = fold(x)
    t = max(max(abs(y - yc) * .80 - .14, .7 - z), max((z - H) * .8, abs(x + 1.5) - 23.5)); hole = box(x - 8.4 - .12 * z, y, z - 9., 1.0, 9., 20., .1)
    t = max(t, -hole)
    if t < d: d = t; m = FIN
    t = max(max(abs(y - yc) * .8 - .30, .7 - z), max((z - H) * .8, abs(x + 1.5) - 23.6)); k = x + 1.5 - math.floor((x + 1.5) / 4.7 + .5) * 4.7                 # battens, and a hem of pipe along the top
    k = max(t, min(abs(k) - .13, (H - z) * .8 - .28)); k = max(k, -hole)
    if k < d: d = k; m = FRAME
    if abs(hole) < 2. and z < H - 1. and z > 1.:                                                                          # a tear from top to bottom, laced
        k = (z - 1.) / 2.3; f = k - math.floor(k); s = 1. if int(math.floor(k)) & 1 else -1.; u = (x - 8.4 - .12 * z) * s; t = max(hyp((u - (f - .5) * 3.2) * .58, y - yc) - .13, abs(u) - 1.7); t = max(t, abs(hole + .0) - 1.6)
        if t < d: d = t * .8; m = TRIM
    # ---- under it the cargo, and the tug with the last one
    if z < 0:
        i = clamp(math.floor((x + 5.) / 14.6 + .5), -1., 1.); u = x + 5. - i * 14.6
        if i != 0.:
            t, mm = cargo(int((1, 0, 9, 2)[int(i) + 2]) , u, y, z + 5.2, i + 7.)
            if t < d: d = t; m = mm
        k = abs(u) - 6.35; t = min(box(k, y, z + 2.9, .24, 1.0, 2.5, .1), box(k, abs(y) - .75, z + 5.2, .24, .22, .9, .1))
        if t < d: d = t; m = LATT
        q = P[1]; u, v, w = z + 5.2 + q + 5.9, x + 5., y + 2.                                                             # the tug's x is up, its y along the ship, its z toward us
        t, mm = tug_pose(u, v, w, (1., 0., -.1))
        if t < d: d = t; m = mm
        t, mm = cargo(0, x + 5., y, z + 5.2 + q, 1.)
        if t < d: d = t; m = F.C4 if False else mm
    t = person(x - P[2], y - 1.7, z - .75)
    if t < d: d = t; m = WALKER
    # ---- the engine
    if x < -16.:
        x -= 14.6
        t = cyl(y, z, x + 41.5, 7.6, .7, .2)
        if t < d: d = t; m = SHIELD
        t = max(abs(r - 7.6) - .3, abs(x + 41.5) - .95)
        if t < d: d = t; m = TRIM
        t = cyl(y, z, x + 47.5, 5.4, 5., 1.5); t = max(t, -max(abs(abs(x + 47.5) - 1.8) - .25, 5. - r))
        if t < d: d = t; m = HULL
        t, inn = bell(-52. - x, hyp(y, abs(z) - 4.2), 13., 1.6, 5.2)
        if t < d: d = t; m = THROAT if inn else BELL
        t = cap(x, y, abs(z), -48., 0., 2.5, -53., 0., 4.2, 1.8, 1.8)
        if t < d: d = t; m = LATT
    return d, m
@njit(fastmath=True)
def aurora_phase(x, y, z, nx, ny, nz, m, P):
    if m < 10: return y * 5. + x * .5
    if m < 30: return x * 2.2 if abs(nx) < .8 else hyp(y, z) * 3
    if m == FIN: return (x + 1.4 * (y - fold(x))) * 5. + .1 * z                                                           # an aurora is ruled upright
    if m == LACQ: return z * 3.
    if m == HULL: return x * 3.
    if m == BELL or m == THROAT: return x * 3.
    if m == SHIELD: return r2(y, z) * 3.
    return x * 3. + z
@njit(fastmath=True)
def r2(a, b): return math.sqrt(a * a + b * b)
# ------------------------------------------------------------------ what glows by itself
@njit(parallel=True, fastmath=True)
def heat(M, T, K, Z, C, which, burn):
    H, W = M.shape
    for j in prange(H):
        for i in range(W):
            m = M[j, i]
            if m < 0: continue
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            q = Z[j, i] / ln(dx, dy, dz); x, y, z = C[0] + dx * q, C[1] + dy * q, C[2] + dz * q
            if m == WIN or m == TUBE: T[j, i] = .97 if m == TUBE else clamp(.70 + .45 * (vn(x * 1.3, z * 1.3 + 7.) - .3), .05, .97)
            elif m == THROAT and burn > 0: T[j, i] = clamp(1.1 - .03 * (-66. - x), .1, .98)
            elif m == FIN:
                if which == 0:
                    if z > 0:
                        th = math.atan2(z, x - CX); n = int(clamp(math.floor((th - A0) / AW), 0., NF_ - 1.)); u = (hyp(x - CX, z) - ROOTR) / 37.; k = .05 * (h2(n, 5.) - .5)
                    else: n = int(math.floor((-z - 15.) / 4.6 + .5)); u = (-z - 10.) / 31. + .010 * abs(x - CX); k = .0
                    t = (1 - clamp(u, 0., 1.) ** .85) * .97 + .03 + k; T[j, i] = clamp(t * .75 + .30 if burn > 0 else t, .02, .985)
                else:
                    top = high(x); ray = .74 + .17 * math.sin(.46 * x + 1.1 * math.sin(.15 * x) + .9) + .12 * vn(x * 1.1, 8.) + .10 * vn(x * 5., 4.); u = (z - .7) / (top * ray); T[j, i] = clamp((1 - clamp(u, 0., 1.) ** .62) * .93 + .03, .02, .985)
                K[j, i] = -1
