"""The one who leads them: army.soldier, a hand taller, and on the blank of his helmet, from edge to edge, a thin red cross. For glim's pages (Layers, shine, print_).

    import leader as LD
    Q = LD.lead(at, yaw, step, walk, turn, nod, hold)        yaw 0 faces +y, turning to its left with + (-90 looks to +x), as in army.one. step: whole strides (two paces each). turn, nod: the head, degrees, to its left + and up +
                                                             hold: None, both hands under the lamp; or (c, n): his right hand has a small plate with the sign cut out of it, its middle at c and its face along n, in the world
    LD.put(G, cam, Q, base, owner) -> capsules               LD.lamp(Q) its lamp, LD.head(Q) the middle of its helmet, in the world
    LD.walk(d) -> (step, how far his boots have really come)  magnets: a foot goes down, holds, and only then the other lifts
Materials: HELM COAT GLOVE IRON GLASS BOOT CROSS PLATE = 0..7; RAMPS by white light, by E, by F."""
import sys, math, pathlib
import old; old.use('!shift/common', 'shift/lamps', 'shift/host', 'shift/window')
import glim, numpy as np
MINE = pathlib.Path(__file__).resolve().parent; glim.CACHE = MINE / 'cache'
from glim import *
from props import _ik
import sign
jitdir(SAGA / 'burin.py', SHIFT / 'lamps/glim.py', MINE.parent / 'common/sign.py', __file__)
HELM, COAT, GLOVE, IRON, GLASS, BOOT, CROSS, STENCIL = range(8)
STRIDE, LAMP, TALLER = 1.30, np.array([0., -.30, 1.245]), 1.065                                          # LAMP in his own axes: he faces -y, x is his left
AT, CS, SN, PH, WK, HC, HS, NC, NS, SC, HOLD, EL, WR, PC, PN, PU = 0, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 17, 20, 23, 26
NQ = 29
PL = .088                                                                                                # half the plate
def lead(at=(0, 0, 0), yaw=180., step=0., walk=0., turn=0., nod=0., scale=TALLER, hold=None):
    a = math.radians(yaw - 180); t, q = math.radians(turn), math.radians(nod); Q = np.zeros(NQ); Q[:3] = at; Q[CS], Q[SN], Q[PH], Q[WK] = math.cos(a), math.sin(a), 2 * math.pi * step, walk; Q[HC], Q[HS], Q[NC], Q[NS], Q[SC] = math.cos(t), math.sin(t), math.cos(q), math.sin(q), scale
    if hold is not None:
        c, n = own(Q, hold[0]), own(Q, hold[1], True); n /= np.linalg.norm(n); u = np.array([0, 0, 1.]) - n * n[2]; u /= np.linalg.norm(u); w = c - u * (PL + .035) + np.array([-.015, -.0, -.012]); e, w = _ik(np.array([-.185, .005, 1.425]), w, .30, .30, (-.7, .35, -.9)); Q[HOLD] = 1.; Q[EL:EL + 3] = e; Q[WR:WR + 3] = w; Q[PC:PC + 3] = c; Q[PN:PN + 3] = n; Q[PU:PU + 3] = u
    return Q
def own(Q, p, way=False): d = np.asarray(p, float) - (0 if way else Q[:3]); return np.array([d[0] * Q[CS] + d[1] * Q[SN], -d[0] * Q[SN] + d[1] * Q[CS], d[2]]) / (1 if way else Q[SC])
def world(Q, p): p = np.asarray(p, float) * Q[SC]; return Q[:3] + np.array([p[0] * Q[CS] - p[1] * Q[SN], p[0] * Q[SN] + p[1] * Q[CS], p[2]])
def lamp(Q): return world(Q, LAMP)
def head(Q): return world(Q, (0, -.01, 1.665))
def looks(Q): d = np.array([Q[HS] * Q[NC], -Q[HC] * Q[NC], Q[NS]]); return np.array([d[0] * Q[CS] - d[1] * Q[SN], d[0] * Q[SN] + d[1] * Q[CS], d[2]])
def walk(n):
    """n paces, as a real number: magnets hold each foot till the other has clicked down -> (step for lead(), paces really gone)"""
    i = math.floor(n); u = n - i; e = min(max((u - .10) / .62, 0.), 1.); e = e * e * (3 - 2 * e); return (i + e) / 2, i + e
@njit(fastmath=True)
def lead_sd(x, y, z, Q):
    r = math.hypot(x, y * .9); far = max(r - .52, z - 1.86)
    if far > .25: return far, COAT
    w = Q[WK]; s, c = math.sin(Q[PH]), math.cos(Q[PH]); d = 1e9; m = COAT
    a = math.atan2(x, -y); k = clamp((1.05 - z) / .8, 0., 1.); f = .013 * math.sin(a * 6 + .6) * k
    t = cap(x, y, z, 0., .015, 1.38, 0., .03, .30, .150, .235) + f; t = smin(t, ell(x, y - .01, z - 1.430, .226, .126, .112), .09)
    if z < 1.1:
        for q in range(2):
            g = -1. if q == 0 else 1.; ph = g * s; lift = max(g * c, 0.) * w; fy = -.255 * ph * w; fz = .075 + .085 * lift * w; hx = g * .085
            t = smin(t, cap(x, y, z, hx, .01, .86, hx, fy * .80, max(fz + .20, .30), .10, .115), .07)
            b = cap(x, y, z, hx, fy + .03, fz + .02, hx, fy - .145, fz - .010 + .030 * lift, .062, .050); b = max(b, -(z - .010)); b = min(b, cap(x, y, z, hx, fy + .02, fz, hx, fy * .8, fz + .25, .055, .06)); b = min(b, box(x - hx, y - fy + .055, z - fz + .055, .066, .125, .014, .006))      # (the magnet: a thick plate under each boot)
            if b < d: d = b; m = BOOT
    hem = .185 + .020 * math.sin(a * 3 + s * w); t = smax(t, hem - z, .015)
    ax = x if Q[HOLD] > .5 else abs(x); e = cap(ax, y, z, .185, .005, 1.425, .240, -.020, 1.170, .074, .064); e = smin(e, cap(ax, y, z, .240, -.020, 1.170, .070, -.262, 1.145, .064, .050), .03); t = smin(t, e, .035)
    if Q[HOLD] > .5: e = cap(x, y, z, -.185, .005, 1.425, Q[EL], Q[EL + 1], Q[EL + 2], .076, .064); e = smin(e, cap(x, y, z, Q[EL], Q[EL + 1], Q[EL + 2], Q[WR], Q[WR + 1], Q[WR + 2], .064, .048), .03); t = smin(t, e, .03)
    t *= .88
    if t < d: d = t; m = COAT
    if z > 1.35:
        t = cap(x, y, z, 0., .01, 1.46, 0., .005, 1.57, .092, .078)
        if t < d: d = t; m = COAT
    hx, hy, hz = x, y - .005, z - 1.655; q = ln(hx, hy, hz) - .19
    if q < d:
        if q > .05: d = q
        else:
            a1, b1 = hx * Q[HC] + hy * Q[HS], -hx * Q[HS] + hy * Q[HC]; b2, c2 = b1 * Q[NC] + hz * Q[NS], -b1 * Q[NS] + hz * Q[NC]
            t = ell(a1, b2 - .022, c2 - .016, .112, .136, .134); t = smin(t, ell(a1, b2 + .046, c2 + .030, .087, .086, .138), .085); t = max(t, -(c2 + .165))
            if t < d: d = t; m = CROSS if (abs(a1) < .0078 and b2 < .04) or (abs(c2 - .012 - .10 * a1 * a1) < .0078 and b2 < .055) else HELM
    lx, ly, lz = x, y + .30, z - 1.245; q = ln(lx, ly, lz) - .16
    if q < d:
        if q > .05: d = q
        else:
            t = cyl(lx, ly, lz, .041, .046, .012)
            if t < d: d = t; m = GLASS
            t = min(cyl(lx, ly, lz - .056, .052, .009, .004), cyl(lx, ly, lz + .058, .055, .012, .004)); t = min(t, cap(lx, ly, lz, 0., 0., .06, 0., 0., .082, .030, .012)); t = min(t, max(math.hypot(abs(lx) - .034, abs(ly) - .034) - .0045, abs(lz) - .055))
            if t < d: d = t; m = IRON
            g = lx if Q[HOLD] > .5 else abs(lx); t = cap(g, ly, lz, .066, .035, -.095, .020, -.010, -.088, .034, .026); t = smin(t, cap(g, ly, lz, .062, .0, -.080, .050, -.026, -.028, .017, .013), .018)
            if t < d: d = t; m = GLOVE
    if Q[HOLD] > .5:
        px, py, pz = x - Q[PC], y - Q[PC + 1], z - Q[PC + 2]; q = ln(px, py, pz) - .22
        if q > .05: return min(d, q) * .95 if q < d else d * .95, m
        nx, ny, nz, ux, uy, uz = Q[PN], Q[PN + 1], Q[PN + 2], Q[PU], Q[PU + 1], Q[PU + 2]; sx, sy, sz = uy * nz - uz * ny, uz * nx - ux * nz, ux * ny - uy * nx
        u, v, n = px * sx + py * sy + pz * sz, px * ux + py * uy + pz * uz, px * nx + py * ny + pz * nz; t = box(u, v, n, PL, PL, .0035, .002); au, av = abs(u) / PL, abs(v) / PL; h = max(max(au, av) - .84, .085 - abs(au - av) * .7071) * PL; t = max(t, -h)     # the four holes
        if t < d: d = t; m = STENCIL
        gx, gy, gz = Q[WR], Q[WR + 1], Q[WR + 2]; t = cap(x, y, z, gx, gy, gz, Q[PC] - ux * PL * 1.02, Q[PC + 1] - uy * PL * 1.02, Q[PC + 2] - uz * PL * 1.02, .040, .022); t = smin(t, cap(x, y, z, Q[PC] - ux * PL * 1.2 + sx * .02, Q[PC + 1] - uy * PL * 1.2 + sy * .02, Q[PC + 2] - uz * PL * 1.2 + sz * .02, Q[PC] - ux * PL * .78 + sx * .03 - nx * .014, Q[PC + 1] - uy * PL * .78 + sy * .03 - ny * .014, Q[PC + 2] - uz * PL * .78 + sz * .03 - nz * .014, .015, .011), .012)
        if t < d: d = t; m = GLOVE
    return d * .95, m
@njit(fastmath=True)
def lead_ph(x, y, z, m, Q):
    if m == HELM or m == CROSS: hx, hy = x * Q[HC] + (y - .005) * Q[HS], -x * Q[HS] + (y - .005) * Q[HC]; return (z + .22 * hy) * 150
    if m == COAT:
        ax = abs(x); q = cap(ax, y, z, .240, -.020, 1.170, .070, -.262, 1.145, .064, .050)
        if q < .03 and y < -.06: return (ax * .69 + y * .72) * 75
        return z * 75 + .5 * math.sin(math.atan2(x, -y) * 6)
    return z * 150 + x * 20
tracer('lead', 'lead_sd', 'lead_ph', globals())
def put(G, cam, Q, base=0, owner=30):
    s = Q[SC]; hold = Q[HOLD] > .5; lo, hi = (-.46, -.56, 0.), (.40, .36, 1.87)
    if hold: lo = tuple(np.minimum(lo, np.minimum(Q[EL:EL + 3], Q[PC:PC + 3]) - .20)); hi = tuple(np.maximum(hi, np.maximum(Q[EL:EL + 3], Q[PC:PC + 3]) + .20))
    G.add(trace_lead, cam, Q, lo, hi, Q[:3], math.atan2(Q[SN], Q[CS]), s, base, owner); return caps(Q, owner)
def caps(Q, owner):
    g = lambda *p: world(Q, p); s = Q[SC]; r = [[*g(0, .015, 1.38), *g(0, .03, .30), .15 * s, .24 * s, owner], [*g(-.15, .01, 1.42), *g(.15, .01, 1.42), .09 * s, .09 * s, owner], [*g(0, .0, 1.71), *g(0, -.02, 1.62), .118 * s, .10 * s, owner], [*g(.21, -.01, 1.40), *g(.24, -.02, 1.17), .07 * s, .062 * s, owner], [*g(.24, -.02, 1.17), *g(.07, -.24, 1.145), .06 * s, .05 * s, owner]]
    if Q[HOLD] > .5: r += [[*g(-.19, .0, 1.42), *g(*Q[EL:EL + 3]), .07 * s, .062 * s, owner], [*g(*Q[EL:EL + 3]), *g(*Q[WR:WR + 3]), .06 * s, .05 * s, owner]]
    else: r += [[*g(-.21, -.01, 1.40), *g(-.24, -.02, 1.17), .07 * s, .062 * s, owner], [*g(-.24, -.02, 1.17), *g(-.07, -.24, 1.145), .06 * s, .05 * s, owner]]
    return r
RAMPS = {HELM: ([0, 1, 8, 9, 10, 10], [0, 1, 8, 9, 14, 14], [0, 1, 8, 9, 10, 15]), COAT: ([0, 0, 0, 1, 8, 9], [0, 0, 0, 1, 2, 14], [0, 0, 0, 1, 14, 15]), GLOVE: ([0, 0, 1, 8], [0, 0, 1, 14], [0, 0, 1, 14]), IRON: ([0, 0, 1, 8], [0, 0, 1, 14], [0, 0, 1, 14]), GLASS: ([10, 10],), BOOT: ([0, 0, 1, 8], [0, 0, 1, 2], [0, 0, 1, 2]), CROSS: ([0, 13, 13, 13], [0, 13, 13, 13], [0, 13, 13, 13]), STENCIL: ([0, 0, 1, 8], [0, 0, 1, 14], [0, 0, 1, 14])}
