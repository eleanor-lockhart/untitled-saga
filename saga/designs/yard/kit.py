"""The yard: one model in metres. x along the piers, y away from the ships' side, z up; the deck is z = 0.
Container 12.19 x 2.44 x 2.59. Crane after a small panamax ship-to-shore gantry: gauge 30, lift 40, outreach 43 (Liebherr, Konecranes sheets)."""
import math
import numpy as np
from numba import njit
from burin import ln, clamp, smin, smax, box, cyl, cap, ell, h2
TRUSS, DECK, CRANE, C0, C1, C2, C3, C4, LAMP, CABIN, PANE, SUIT, HELM = range(10, 23)
HULL, ROOF, SHIPWIN, DARK, METAL, FLAME, CAGE, HOOP, HOLE = range(23, 32)
@njit(fastmath=True)
def hyp(a, b): return math.sqrt(a * a + b * b)
@njit(fastmath=True)
def bx(x, y, z, a, b, c):
    qx, qy, qz = abs(x) - a, abs(y) - b, abs(z) - c
    return ln(max(qx, 0.), max(qy, 0.), max(qz, 0.)) + min(max(qx, max(qy, qz)), 0.)
@njit(fastmath=True)
def bar(x, y, z, ax, ay, az, bx_, by, bz, r):
    ux, uy, uz = bx_ - ax, by - ay, bz - az; px, py, pz = x - ax, y - ay, z - az
    t = clamp((px * ux + py * uy + pz * uz) / (ux * ux + uy * uy + uz * uz), 0., 1.); return ln(px - ux * t, py - uy * t, pz - uz * t) - r
@njit(fastmath=True)
def truss(x, y, z, L, w, h, b, r):
    """an open box truss lying along x, 2L long, 2w wide, 2h deep, a bay every b"""
    bd = bx(x, y, z, L + 1, w + 1, h + 1)
    if bd > 3: return bd
    ci = math.floor(x / b); u = x - ci * b; um = min(u, b - u); py, pz = abs(y) - w, abs(z) - h; ez, ey = max(pz, 0.), max(py, 0.)
    d = hyp(py, pz) - r * 1.5
    d = min(d, ln(um, py, ez) - r); d = min(d, ln(um, pz, ey) - r)
    l = hyp(2 * h, b); s = u if int(ci) & 1 else b - u
    d = min(d, ln((s * 2 * h - (z + h) * b) / l, py, ez) - r * .8)
    l = hyp(2 * w, b); d = min(d, ln((s * 2 * w - (y + w) * b) / l, z + h, ey) - r * .7)
    return max(d, abs(x) - L - r)
@njit(fastmath=True)
def paint(i, j, k):
    q = h2(i * 3.1 + k * 1.7, j * 2.3 + k * 5.1); return C0 if q < .30 else (C1 if q < .52 else (C2 if q < .70 else (C3 if q < .88 else C4)))
@njit(fastmath=True)
def stacks(x, y, z, L, seed, gap0, gap1):
    """containers on the deck: bays along x, eight rows, six to ten high, with teeth missing. nothing between gap0 and gap1"""
    bd = bx(x, y, z - 13, L, 10.5, 13.)
    if bd > 2: return bd, C0
    PX, PY, PZ = 13.1, 2.62, 2.59
    i, j = math.floor(x / PX), math.floor(y / PY); cx, cy = x - (i + .5) * PX, y - (j + .5) * PY
    base = math.floor(5.5 + 4.4 * h2(i + seed, 3.)); n = base - (math.floor(3.5 * h2(i + seed, j + 9.)) if h2(j + seed, i * 1.7) > .45 else 0.)
    if h2(i + seed, j + 31.) > .93: n = 1.
    if int(i + seed) % 6 == 0 or j < -4 or j > 3 or abs((i + .5) * PX) > L - 6: n = 0.
    if (i + 1) * PX > gap0 and i * PX < gap1: n = 0.
    wall = min(PX * .5 - abs(cx), PY * .5 - abs(cy)) + .5
    if n <= 0: return max(wall, bd), C0
    k = clamp(math.floor(z / PZ), 0., n - 1.); d = bx(cx, cy, z - n * PZ * .5, 6.095, 1.22, n * PZ * .5)
    return min(d, wall), paint(i + seed, j, k)
@njit(fastmath=True)
def crane(x, y, z, up, ty, drop):
    """stands with a rail either side of the pier, boom out over -y. up: boom angle (radians); ty: where the trolley is; drop: height of what it carries (0: nothing)"""
    bd = bx(x, y + 12, z - 48, 12.5, 48., 50.)
    if bd > 4: return bd, CRANE
    ax = abs(x); ay = abs(y)
    d = bx(ax - 9, ay - 15, z - 22.5, .85, 1.0, 21.5)                                         # legs
    d = min(d, bx(ax, ay - 15, z - 2.2, 9.5, .9, 1.0)); d = min(d, bx(ax - 9, ay - 15, z - .6, 2.6, .7, .6))
    d = min(d, bx(ax - 9, y, z - 29, .7, 15., 1.1)); d = min(d, bx(ax - 9, y, z - 44, .8, 15.5, 1.2)); d = min(d, bx(ax, ay - 15, z - 44, 9.5, .8, 1.2))
    d = min(d, bar(ax, y, z, 9., -15., 44., 9., 15., 29., .45))
    d = min(d, bx(ax - 3.2, y - 8, z - 46.6, .6, 23., 1.3))                                    # the fixed girder and its house
    d = min(d, bx(x, y - 19, z - 50.6, 4.6, 7., 3.0))
    d = min(d, bar(ax, y, z, 9., -15., 44., 1.6, -12., 72., .75)); d = min(d, bar(ax, y, z, 9., 15., 44., 1.6, -12., 72., .6)); d = min(d, bx(x, y + 12, z - 72, 2.4, 1.2, 1.))
    c, s = math.cos(up), math.sin(up); oy, oz = -(y + 15), z - 46.6; v, w = oy * c + oz * s, -oy * s + oz * c                # the boom, hinged at the front leg
    d = min(d, bx(ax - 3.2, v - 21.5, w, .6, 21.5, 1.2)); um = v - math.floor(v / 7.) * 7.; d = min(d, max(ln(um - 3.5, w, max(ax - 3.2, 0.)) - .35, abs(v - 21.5) - 21.5))
    for t in (22., 40.):
        by, bz = -15 - t * c, 46.6 + t * s; d = min(d, bar(ax, y, z, 1.8, -12., 72., 3.2, by, bz, .28))
    d = min(d, bar(ax, y, z, 1.8, -12., 72., 3.2, 28., 47.5, .28)); m = CRANE
    if up < .2:
        d = min(d, bx(x, y - ty, z - 45, 4., 2.6, .7)); t = bx(x + 5.2, y - ty, z - 42.2, 1.1, 1.3, 1.5)
        if t < d: d = t; m = CABIN
        if drop > 0:
            t = bar(ax, abs(y - ty), z, 2., 1., 45., 5., 1., drop + 3.6, .13); t = min(t, bx(x, y - ty, z - drop - 3.3, 6., 1.1, .35))
            if t < d: d = t; m = CRANE
            t = bx(x, y - ty, z - drop - 1.3, 6.095, 1.22, 1.295)
            if t < d: d = t; m = C0
    return d, m
@njit(fastmath=True)
def cabin(x, y, z):
    """the office: a plain shed on short legs, one pane, a stovepipe that is really an aerial. The pane faces -y"""
    bd = bx(x, y, z - 4, 7., 5., 6.)
    if bd > 2: return bd, CABIN
    d = bx(x, y, z - 3.2, 5.2, 2.8, 2.0); m = CABIN
    t = max(bx(x, y, z - 6.0, 5.9, 3.6, 1.2), abs(y) * .30 + (z - 6.1) * .954)
    if t < d: d = t; m = ROOF
    d = min(d, bx(abs(x) - 4.6, abs(y) - 2.4, z - .7, .2, .2, .7)); t = cyl(x - 3.6, y - 1., z - 7, .22, 3.6, .05)
    if t < d: d = t; m = TRUSS
    t = bx(x - .8, y + 2.85, z - 3.7, 1.9, .12, 1.0)
    if t < d: d = t; m = PANE
    return d, m
@njit(fastmath=True)
def person(x, y, z):
    """1.8 m in a suit, feet at 0, facing -y, one hand up on a hip"""
    bd = ln(x, y, z - .9) - 1.3
    if bd > 2.5: return bd, SUIT
    ax = abs(x); d = cap(ax, y, z, .10, 0., .95, .17, 0., .10, .13, .10); d = smin(d, cap(x, y, z, 0., 0., .95, 0., 0., 1.40, .20, .24), .08); d = min(d, cap(ax, y, z, .27, 0., 1.42, .38, -.03, .95, .10, .08)); d = min(d, bx(x, y - .25, z - 1.2, .20, .12, .30) - .03); m = SUIT
    t = ln(x, y, z - 1.66) - .19
    if t < d: d = t; m = HELM
    return d, m
@njit(fastmath=True)
def pier(x, y, z, L, seed, gap0, gap1):
    """truss, plate, lamps on both edges, stacks"""
    bd = bx(x, y, z - 10, L + 2, 18., 22.)
    if bd > 4: return bd, TRUSS
    d = truss(x, y, z + 5.6, L, 15., 4.8, 12., .42); m = TRUSS
    t = bx(x, y, z + .25, L, 11.6, .25)
    if t < d: d = t; m = DECK
    t = bx(x, abs(y) - 15, z - .0, L, .35, .45)
    if t < d: d = t; m = DECK
    t, mm = stacks(x, y, z, L, seed, gap0, gap1)
    if t < d: d = t; m = mm
    u = x - math.floor(x / 13.1 + .5) * 13.1; t = max(ln(u, abs(y) - 15.7, z + 1.4) - .60, abs(x) - L)
    if t < d: d = t; m = LAMP
    return d, m
@njit(fastmath=True)
def yard(x, y, z, P):
    """P: 0-3 the person's feet and heading; 4-6 first crane x, trolley, drop; 7-8 second crane x, boom angle; 9: how far the near pier's stacks run (bare deck beyond)"""
    bd = bx(x + 20, y - 75, z - 40, 270., 150., 65.)
    c, s = math.cos(P[3]), math.sin(P[3]); a, b = x - P[0], y - P[1]; e, me = person(a * c + b * s, -a * s + b * c, z - P[2])      # who may be standing on a ship, well off the pier
    if bd > 20: return (e, me) if e < bd else (bd, TRUSS)
    d, m = pier(x, y, z, 208., 1., P[9], 400.)
    t, mm = pier(x + 60, y - 150, z, 200., 23., 175., 400.)
    if t < d: d = t; m = mm
    t = truss(y - 75, x + 75, z + 5.6, 60., 8., 4., 12., .42)
    if t < d: d = t; m = TRUSS
    t, mm = crane(x - P[4], y, z, 0., P[5], P[6])
    if t < d: d = t; m = mm
    t, mm = crane(x - P[7], y, z, P[8], -10., 0.)
    if t < d: d = t; m = mm
    t, mm = cabin(x - 178, y + 7, z)
    if t < d: d = t; m = mm
    if e < d: d = e; m = me
    return d, m
RAMP = {TRUSS: [0, 1, 2, 8, 9], DECK: [0, 1, 2, 8, 9], CRANE: [0, 1, 2, 14, 14], C0: [0, 1, 2, 14, 14], C1: [0, 1, 2, 3, 3], C2: [0, 1, 8, 9, 9], C3: [0, 1, 2, 8, 8], C4: [0, 1, 1, 2, 2], LAMP: [14, 14], CABIN: [0, 1, 2, 8, 9], PANE: [15, 15],
        SUIT: [0, 1, 14, 14], HELM: [1, 8, 10], HULL: [0, 1, 2, 8, 9], ROOF: [0, 1, 2, 3], SHIPWIN: [14, 14], DARK: [0, 1, 2], METAL: [0, 1, 8, 9], FLAME: [15, 15], HOLE: [0, 0], CAGE: [0, 1, 8, 9], HOOP: [0, 1, 2, 8, 9]}
CAP = {CRANE: .79, C0: .81, C1: .81, C2: .81, C3: .81, C4: .81, HULL: .94, CABIN: .9, ROOF: .84, DECK: .8, TRUSS: .95, METAL: .93}      # raw sun never takes a thing past this, or its lines would close up
OWN = [LAMP, HOLE, PANE, SHIPWIN, FLAME]
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    """boxes are cut the way they were made: corrugations upright, plate along its length"""
    if m >= C0 and m <= C4: return x * 3.4 if abs(ny) > .6 else (y * 3.4 if abs(nx) > .6 else y * 4.)
    if m == CRANE: return z * 3 + (x + y) * .8
    if m == DECK: return x * 2
    if m == HULL: return z * 2.
    return z * 6 + x * .7
