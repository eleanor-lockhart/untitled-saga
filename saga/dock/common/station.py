"""The space dock from outside: one model for K2, Y7, K8 (orbit) and R4, R7 (raid). Metres.

It turns about one axis, its own y. Its front is -y: there the great window looks out, there ships come in; seen from the front it turns clockwise. A round hub, and in front of it a spindle that does NOT turn (ships tie up to it); between the two the
great bearing. Three open lattice arms, 0 1 2: arm 0 points up (+z) at turn = 0, arm 1 is 120 degrees on, clockwise, arm 2 is 240. At the end of each a block of rooms, 198 to 240 m from the middle. In the rooms DOWN IS OUTWARD: people stand with
their feet away from the hub. Arm 0 has the great window, with the keeper's rack of lamps behind it. Arm 2 has a crane; what hangs on it hangs outward.

    import station as S
    P = S.state(turn=20., t=t)                              turn: degrees. t: seconds, for what the people in the windows do (they change on twos)
    P = S.state(turn=20., stopped=.5)                       0 whole .. 1: the arm `bent` (1) has a corner in it, and every window and lamp is out, from the hub outward
    P = S.state(turn=20., lit=L)                            L = S.lit() changed by hand: L[arm][floor], 8 floors, 0 nearest the hub, 7 the lowest (the great window is arm 0 floor 6). 0 dark .. 1 warm; below 0 it is white light, -1 full
             folk=1. how many people (0 none), keeper=1 (she stands in the great window and looks at her lamps; 1..2: she turns her head to us), scale=1.35 how much bigger than life people are drawn, every=False (True: no window is dark by chance)
    S.draw(img, Z, cam, P, lights, at=(0, 0, 0), A=np.eye(3), amb=.10, halo=4.)      into a picture at TWICE its size: img (2H, 2W, 3) float32 linear, Z (2H, 2W) float32 with 1e9 where nothing is yet. Afterwards burin.down(img, 2)
             lights: rows of burin.light in the world's axes and metres; at, A: where its middle is, and its own x y z axes there as rows (A = S.tip(yaw, pitch, roll) in degrees)
    img8 = S.over(img8, cam, P, lights, ...)                the same, straight over a finished uint8 picture
    S.arm(img, Z, cam, k, P, lights, at, A)                 one arm by itself, for R7: at is where the HUB's middle would be, A rows: clockwise, away from the front, outward. S.end_of(at, A) is the middle of its block
    S.bearing(img, Z, cam, turn, lights)                    for R4: only the great bearing, r 10 to 30 m, seen along +y. The outer ring turns by `turn`, the inner one stands. S.charge(i, n) gives n places round it
    S.where(P, k, r, side=0, front=0)                       a place on arm k, r metres out, in the station's axes (for things that fly off it); S.away(P, k, r): the speed it has there, metres a second

Everything solid is in this one file, so that numba can keep it."""
import sys, os, math, pathlib
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[2]
for _p in (ROOT / 'saga/designs/round2/field', ROOT / 'saga'):
    if str(_p) not in sys.path: sys.path.append(str(_p))
import crimson
import numpy as np, cv2, burin
from numba import njit, prange
from burin import ln, clamp, smax, smin, box, cyl, cap, h2, vn, LIN, light
STEEL, PIPE, TUBE, LAMP, HULL, RING, WALL, LEDGE, PANE, WHITE, BLIND, FOLK, TANKM, CRANE, FIXED, PLATE, OUT, SILL, DOTS = range(19)
NM = 24; R = np.zeros((NM, 8), np.int64); NR = np.full(NM, 2, np.int64); OWN = np.zeros(NM, np.int64)
for _k, _v in {STEEL: [0, 1, 2, 3, 8, 9], PIPE: [0, 1, 2, 3, 8], TUBE: [0, 1, 1, 2, 3], LAMP: [2, 14, 15], HULL: [0, 1, 2, 3, 8, 9], RING: [0, 1, 2, 3, 8, 9], WALL: [0, 1, 2, 2, 3, 8], LEDGE: [0, 1, 2, 3, 8, 9], PANE: [1, 2, 14, 14, 15, 15], WHITE: [1, 8, 9, 10, 10],
               BLIND: [0, 1, 1, 2], FOLK: [0, 1, 1], TANKM: [0, 1, 2, 3, 8, 9], CRANE: [0, 1, 2, 3, 8, 9], FIXED: [0, 1, 2, 8, 9, 10], PLATE: [0, 1, 2, 8, 8], OUT: [0, 1, 1], SILL: [1, 2, 14, 14], DOTS: [14, 15, 15]}.items(): R[_k, :len(_v)] = _v; NR[_k] = len(_v)
OWN[[LAMP, PANE, WHITE, BLIND, FOLK, OUT, SILL, DOTS]] = 1
NF = 8; Z0 = 198.; FH = 6.; KNEE = 104.; END = 240.; BENT = 1; TURN = 4.
# the rooms: middle and half size of three boxes for each arm (x clockwise, y away from the front, z outward), floors, windows in a row, 1 the great window
BX = np.array([[[-1., 0., 213., 15., 10., 15., 5, 6, 0], [0., -.5, 234., 20., 12., 6., 1, 5, 1], [19.5, 1., 219., 5.5, 7., 6., 2, 2, 0]],
               [[1., 0., 214.5, 10., 9., 16.5, 5, 4, 0], [-12., -1., 213., 3., 5.5, 9., 3, 1, 0], [0., 0., 235.5, 14., 11., 4.5, 1, 5, 0]],
               [[-7., 0., 207., 10.5, 9., 9., 3, 4, 0], [4., -1., 228., 13., 10., 12., 4, 5, 0], [8.5, 1., 207., 4.5, 5.5, 8., 2, 2, 0]]])
TR = np.array([[5., 5., 10.5, .46], [4.2, 6.2, 13., .42], [6., 4.6, 9., .44]])                       # the lattice: half width, half depth, bay, bar
GW, GH, GR = 9.3, 3.16, 1.5                                                                           # the great window, half its size, and its round corners: twice the one that is seen from inside (keeper/kwin.py, WIN)
@njit(fastmath=True)
def hyp(a, b): return math.sqrt(a * a + b * b)
@njit(fastmath=True)
def pane(x, z): a, b = abs(x) - GW + GR, abs(z) - GH + GR; return hyp(max(a, 0.), max(b, 0.)) + min(max(a, b), 0.) - GR
@njit(fastmath=True)
def truss(x, y, z, L, w, h, b, r):
    """an open lattice along x, 2L long, 2w by 2h, a bay every b (round2/field/kit.py)"""
    bd = box(x, y, z, L + 1, w + 1, h + 1, .1)
    if bd > 2.5: return bd
    ci = math.floor(x / b); u = x - ci * b; um = min(u, b - u); py, pz = abs(y) - w, abs(z) - h; ez, ey = max(pz, 0.), max(py, 0.)
    d = hyp(py, pz) - r * 1.5; d = min(d, ln(um, py, ez) - r); d = min(d, ln(um, pz, ey) - r); l = hyp(2 * h, b); s = u if int(ci) & 1 else b - u
    d = min(d, ln((s * 2 * h - (z + h) * b) / l, py, ez) - r * .8); l = hyp(2 * w, b); d = min(d, ln((s * 2 * w - (y + w) * b) / l, pz, ey) - r * .7)
    return max(d, abs(x) - L - r)
@njit(fastmath=True)
def rooms(k, x, y, z, P):
    d = 1e9; m = WALL
    for n in range(3):
        q = BX[k, n]; a, b, c = x - q[0], y - q[1], z - q[2]; bd = box(a, b, c, q[3] + 2.6, q[4] + 2.6, q[5] + 1., .1)
        if bd > 2.:
            if bd < d: d = bd
            continue
        t = box(a, b, c, q[3], q[4], q[5], .5)
        if t < d: d = t; m = WALL
        fh = 2 * q[5] / q[6]; f = (c + q[5]) / fh; f = abs(f - math.floor(f + .5)) * fh; t = max(box(a, b, c, q[3] + .6, q[4] + .6, q[5] + .25, .05), f - .30)     # a ledge at every floor
        if t < d: d = t; m = LEDGE
        t = min(cyl(a - q[3] * .66, b + q[4] + .7, c, .36, q[5] + 1., .1), cyl(a + q[3] * .97, b - q[4] * .5, c, .8, q[5] + .6, .1))
        if t < d: d = t; m = PIPE
        if n == 0 and a > q[3] - .5:                                                                  # the outside stair: one flight a floor, there and back
            i = math.floor((c + q[5]) / fh); ly = q[4] * .72; u = clamp((b + ly) / (2 * ly), 0., 1.); u = u if int(i) & 1 else 1 - u; e = (c + q[5]) - (i + u) * fh; sl = 1 / math.sqrt(1 + (fh / (2 * ly)) ** 2)
            t = max(max(abs(e) * sl - .22, abs(b) - ly), max(abs(a - q[3] - 1.) - .9, abs(c) - q[5])) * .8; t = min(t, max(max(abs(e + 1.1) * sl - .09, abs(b) - ly), max(abs(a - q[3] - 1.9) - .09, abs(c) - q[5])) * .8)
            if t < d: d = t; m = PIPE
        if q[8] > 0:                                                                                  # round the great window a thick lip
            e = pane(a, c); t = max(abs(e - .55) - .55, abs(b + q[4] + .5) - .8); u = a - clamp(math.floor(a / 1.95 + .5), -4., 4.) * 1.95     # with bolts
            t = min(t, max(min(hyp(u, abs(c) - GH - .55), hyp(abs(a) - GW - .55, abs(c) - .8)) - .20, abs(b + q[4] + 1.3) - .22))
            if t < d: d = t; m = RING
            e = c - math.floor(c / .72 + .5) * .72; u = abs(a + 13.4) - .62                             # a ladder beside it, two plates that were put on later
            t = max(min(hyp(u, b + q[4] + .75) - .11, max(hyp(e, b + q[4] + .75) - .075, u)), abs(c) - q[5]); t = min(t, max(max(abs(abs(c) - 3.6) - .1, abs(u) - .1), abs(b + q[4] + .3) - .5))
            if t < d: d = t; m = PIPE
            t = min(box(a + 17., b + q[4], c - 2.6, 1.7, .16, 1.9, .05), box(a - 16.7, b + q[4], c + 1.2, 1.5, .16, 2.4, .05))
            if t < d: d = t; m = LEDGE
    # what stands on the roofs and hangs under the floors
    if k == 0:
        t = min(cyl(y + 3., z - 194., x + 6., 3.4, 5., .4), box(x - 9., y - 2., z - 195.5, 3., 4., 2.6, .3))
        if t < d: d = t; m = TANKM
        t = cap(x, y, z, 12., 3., 240., 12., 3., 249.4, .30, .16)
        if t < d: d = t; m = STEEL
        t = ln(x - 12., y - 3., z - 250.2) - .80
        if t < d: d = t; m = LAMP
    elif k == 1:
        t = min(cyl(x - 14.6, y - 1., z - 213., 3.4, 9., 1.2), min(cyl(x - 14.6, y - 1., z - 208., 3.7, .3, .1), cyl(x - 14.6, y - 1., z - 218., 3.7, .3, .1)))
        if t < d: d = t; m = TANKM
        t = min(cap(x, y, z, -9., 0., 240., -9., 0., 249., .3, .16), cap(x, y, z, 9., 4., 240., 9., 4., 246., .3, .2))
        if t < d: d = t; m = STEEL
        t = ln(x + 9., y, z - 249.6) - .85
        if t < d: d = t; m = LAMP
    else:
        t = min(ln(x + 13., y - 1., z - 193.5) - 4.4, ln(x + 3.6, y - 1., z - 193.5) - 4.4)
        if t < d: d = t; m = TANKM
        t = cap(x, y, z, 0., 0., 240., 0., 0., 251., .34, .16)
        if t < d: d = t; m = STEEL
        t = ln(x, y, z - 251.6) - .9
        if t < d: d = t; m = LAMP
    return d, m
@njit(fastmath=True)
def armsd(part, k, x, y, z, P):
    """part 0: from the hub to the knee; 1: from the knee outward, with the rooms"""
    a, b = (20., KNEE) if part == 0 else (KNEE, 192.); w, h, bay, r = TR[k, 0], TR[k, 1], TR[k, 2], TR[k, 3]
    d = truss(z - (a + b) / 2, x, y, (b - a) / 2, w, h, bay, r); m = STEEL
    t = cyl(x - (.0 if k == 0 else 1.2), y, z - (a + b) / 2, 1.7, (b - a) / 2, .1)                    # the way up and down
    if t < d: d = t; m = TUBE
    i = math.floor((z - 10.) / 16. + .5); u = z - 10. - i * 16.; t = max(cyl(x - (.0 if k == 0 else 1.2), y, u, 2.3, .55, .1), abs(z - (a + b) / 2) - (b - a) / 2)
    if t < d: d = t; m = RING
    t = max(ln(x + w * .9, y + h + 1.2, u) - .85, abs(z - (a + b) / 2) - (b - a) / 2)                 # its lamps
    if t < d: d = t; m = LAMP
    if part == 0:
        t = max(box(x, y, z - 27., w + 2.4, h + 1.8, 5., .6), -99.)
        if t < d: d = t; m = HULL
    if k == 0:
        t = cap(x, y, z, w + 1.1, -1.5, a, w + 1.1, -1.5, b, .55, .55); t = min(t, cap(x, y, z, w + 1.1, 1., a, w + 1.1, 1., b, .38, .38))
        if t < d: d = t; m = PIPE
        if part == 0:
            t = min(ln(x + 10.6, y, z - 70.) - 5.6, cap(x, y, z, -5., 0., 70., -10., 0., 70., .8, .8))
            if t < d: d = t; m = TANKM
    elif k == 1:
        if part == 0:
            for q in range(2):
                e = z - 58. - 21. * q; t = min(box(x + 8.6, y, e, 3.1, 3.4, 8.6, .4), max(box(x + 8.6, y, e, 3.4, 3.7, 8.6, .1), abs(abs(e) - 5.) - .4))
                if t < d: d = t; m = PLATE if q == 0 else TANKM
        else:
            t = box(x, y - 1., z - 150., 7.6, 4.2, 6.5, .5)                                          # a landing on the way
            if t < d: d = t; m = HULL
    else:
        if part == 1:
            t = max(abs(abs(x) - w - .25) - .16, box(0., y, z - 126., 9., h + .2, 11., .1)); t = min(t, max(abs(y + h + .25) - .16, box(x, 0., z - 121., w * .6, 9., 6., .1)))        # where it broke once, plates
            if t < d: d = t; m = PLATE
            t = min(box(x - 7.5, y, z - 158., 3.4, 3.4, 3.2, .4), truss(x - 27., y, z - 158., 18., 1.2, 1.2, 3.2, .20)); t = min(t, min(cap(x, y, z, 8., 0., 146., 8., 0., 158., .5, .5), cap(x, y, z, 8., 0., 146., 38., 0., 157., .14, .14)))
            if t < d: d = t; m = CRANE
            s = P[19]; t = cap(x, y, z, 43., 0., 158., 43. + s * 26., 0., 184., .11, .11); a_, c_ = x - 43. - s * 26., z - 186.6; t = min(t, max(abs(hyp(a_, c_) - 1.5) - .34, abs(y) - .34)) if not (a_ < 0 and c_ < 0) else t
            if t < d: d = t; m = CRANE
        else:
            t = max(abs(abs(y) - h - .4) - .5, box(x, 0., z - 74., 3., 9., 12., .1))
            if t < d: d = t; m = PLATE
    if part == 1:
        t = max(box(x, y, z - 190., w + 1.6, h + 1.6, 3., .4), -99.)
        if t < d: d = t; m = HULL
        t, q = rooms(k, x, y, z, P)
        if t < d: d = t; m = q
    return d, m
@njit(fastmath=True)
def hubsd(x, y, z, P):
    r = hyp(x, z)
    if max(r - 27., abs(y - 4.) - 26.) > 4.: return max(r - 27., abs(y - 4.) - 26.) - 1.5, HULL
    d = cyl(x, z, y, 21., 11.5, 1.6); m = HULL
    a = math.atan2(z, x); w = math.pi / 15; q = a - math.floor(a / w + .5) * w; t = max(max(abs(r * math.sin(q)) - .42, r - 21.9), max(abs(y) - 12.3, 11.4 - r))              # ribs
    if t < d: d = t; m = RING
    t = max(abs(r - 21.4) - .9, min(abs(abs(y) - 11.) - .6, abs(y) - .7))
    if t < d: d = t; m = RING
    t = cyl(x, z, y, 24.6, 4.8, .8)                                                                    # the collar the arms are set in
    if t < d: d = t; m = HULL
    t = max(abs(r - 16.2) - .9, abs(y + 13.4) - 2.6)                                                   # the turning half of the great bearing
    if t < d: d = t; m = RING
    w = math.pi / 3; q = a - math.floor(a / w + .5) * w; t = ln(r * math.cos(q) - 12.4, r * math.sin(q), y - 15.) - 5.2
    if t < d: d = t; m = TANKM
    t = min(cyl(x, z, y - 14., 7., 8., .6), cap(x, z, y, 0., 0., 22., 0., 0., 29.5, .6, .3))
    if t < d: d = t; m = HULL
    return d, m
@njit(fastmath=True)
def spinsd(x, y, z, P):
    """what does not turn"""
    r = hyp(x, z); d = max(abs(r - 13.4) - 1.3, abs(y + 14.6) - 1.8); m = FIXED; a = math.atan2(z, x); w = math.pi / 12; q = a - math.floor(a / w + .5) * w
    t = box(r * math.cos(q) - 15.0, r * math.sin(q), y + 16.4, .8, .9, .8, .2)
    if t < d: d = t; m = FIXED
    t = cyl(x, z, y + 31., 6.2, 16.5, .5)
    if t < d: d = t; m = HULL
    w = math.pi / 4; q = a - math.floor(a / w + .5) * w; t = max(abs(r * math.sin(q)) - .35, max(abs(y + 31.) - 16., abs(r - 6.) - 1.2)); t = min(t, max(abs(r - 6.6) - .5, abs(abs(y + 31.) - 8.) - .6))
    if t < d: d = t; m = RING
    t = max(abs(r - 8.4) - 1.5, abs(y + 48.) - 1.6)                                                    # where a ship puts its nose
    if t < d: d = t; m = FIXED
    ax, az = abs(x), abs(z); t = min(cap(ax, y, z, 6., -40., 0., 19., -44., 0., .7, .5), cap(ax, y, z, 19., -44., 0., 19., -51., 0., .5, .5)); t = min(t, min(cap(x, y, az, 0., -40., 6., 0., -44., 15., .7, .5), cap(x, y, az, 0., -44., 15., 0., -51., 15., .5, .5)))
    if t < d: d = t; m = CRANE
    t = min(ln(ax - 19., y + 51.8, z) - .8, ln(x, y + 51.8, az - 15.) - .8)
    if t < d: d = t; m = LAMP
    return d, m
@njit(fastmath=True)
def bearsd(x, y, z, P):
    """the great bearing by itself, seen from inside along +y. P[5] is how far the outer ring has turned, radians"""
    r = hyp(x, z); a = math.atan2(z, x) + P[5]; d = max(abs(r - 24.5) - 4., abs(y - 2.) - 3.); m = HULL; w = 2 * math.pi / 36; q = a - math.floor(a / w + .5) * w
    t = box(r * math.cos(q) - 21., r * math.sin(q), y - 1.2, 1.2, .95, 3., .15)                        # its teeth
    if t < d: d = t; m = RING
    w = 2 * math.pi / 12; q = a - math.floor(a / w + .5) * w; t = max(abs(r * math.sin(q)) - .7, max(abs(r - 25.) - 4.2, abs(y - 1.6) - 3.6)); t = min(t, max(abs(abs(r - 24.6) - 3.) - .3, abs(y - 1.4) - 3.4))
    if t < d: d = t; m = STEEL
    b = math.atan2(z, x) + P[5] * .5; w = 2 * math.pi / 24; q = b - math.floor(b / w + .5) * w; t = cyl(r * math.cos(q) - 18.2, r * math.sin(q), y - 1., 1.35, 2.2, .2)          # rollers: they go round at half its speed
    if t < d: d = t; m = TANKM
    t = max(abs(r - 14.4) - 2.2, abs(y - 1.) - 2.6)                                                    # what stands
    if t < d: d = t; m = FIXED
    b = math.atan2(z, x); w = 2 * math.pi / 16; q = b - math.floor(b / w + .5) * w; t = max(abs(r * math.sin(q)) - .35, max(abs(r - 14.) - 2.9, abs(y - .8) - 3.)); t = min(t, max(abs(r - 12.) - .5, abs(y - .6) - 3.2))
    if t < d: d = t; m = FIXED
    return d, m
@njit(fastmath=True)
def scene(kind, x, y, z, P):
    if kind < 6: return armsd(kind // 3, kind % 3, x, y, z, P)
    if kind == 6: return hubsd(x, y, z, P)
    if kind == 7: return spinsd(x, y, z, P)
    return bearsd(x, y, z, P)
@njit(fastmath=True)
def phase(kind, x, y, z, nx, ny, nz, m, P):
    if kind < 6:
        if m == WALL or m == HULL or m == PLATE: return z * 2.6 + .0 * x if abs(nz) < .7 else x * 2.6
        if m == TANKM: return z * 3.2
        return z * 3. + x * .7
    r = hyp(x, z)
    if abs(ny) > .7: return r * 2.4
    return y * 2.6 + .4 * math.atan2(z, x)
# ------------------------------------------------------------------ who is in the windows. x to one side, y above the floor, metres; s: which of the six (0 round helmet, 1 tall box, 2 brim, 3 short with a pack, 4 broad with a scarf, 5 slim), 6 the keeper
@njit(fastmath=True)
def seg(x, y, ax, ay, bx, by, r): ux, uy = bx - ax, by - ay; t = clamp(((x - ax) * ux + (y - ay) * uy) / (ux * ux + uy * uy + 1e-9), 0., 1.); return hyp(x - ax - ux * t, y - ay - uy * t) - r
@njit(fastmath=True)
def folk(x, y, s, st, arm):
    """-> 0 nobody, 1 somebody, 2 the lamp in their hand. st: the stride, -1..1; arm: 1 it is lifted"""
    if s == 6:
        # side on, as one sees her a moment later from inside (keeper/film.py, K3): 1.75 m, a round hood, a long narrow smock, the end of the scarf down her back. st: 0 she looks at her lamps, 1 her head is turned to us. 3: the plate that is her face
        u = -x; c, n = math.cos(1.5708 * st), math.sin(1.5708 * st)
        if n > .05 and hyp((u - .02 - .14 * c) / (.02 + .145 * n), (y - 1.55) / .145) < 1: return 1 if abs(u - .02 - .165 * c) < .064 * n and abs(y - 1.482) < .040 else 3
        if hyp((u - .02) / .205, (y - 1.56) / .19) < 1 or seg(u, y, -.10, 1.365, .145, 1.345, .088) < 0 or (u > 0 and u < .02 + .228 * c and abs(y - 1.545) < .105) or hyp((u + .01) / .205, (y - 1.24) / .15) < 1: return 1      # hood, scarf, shoulders
        w = clamp((1.3 - y) / 1.04, 0., 1.)
        if y > .26 and y < 1.3 and u < .135 + .045 * w * w and u > -.155 - .025 * w * w: return 1       # smock
        if min(seg(u, y, .02, 1.20, .13, .95, .062), seg(u, y, .13, .95, .29, 1.02, .042)) < 0: return 1
        w = (1.40 - y) / 1.07
        if w > 0 and w < 1 and abs(u + .12 + .26 * w) < .075 + .022 * w and not (w > .955 and abs(u * 18. - math.floor(u * 18.) - .5) > .3): return 1            # the end of the scarf, with its fringe
        return 1 if y > 0 and (y < .3 and abs(abs(u) - .062) < .052 or y < .09 and u > -.12 and u < .17) else 0
    if s == 3: x /= .82; y /= .82
    w = 1.32 if s == 4 else (.80 if s == 5 else 1.)
    if min(seg(x, y, .05, .85, .06 + .24 * st, .06, .075), seg(x, y, -.05, .85, -.06 - .24 * st, .06, .075)) < 0: return 1
    if y > .52 and y < 1.44 and abs(x) < (.17 + .13 * (1.44 - y)) * w: return 1
    hx, hy = (.30, 1.02) if arm < .5 else (.42, 1.62)
    if min(seg(x, y, .17 * w, 1.36, .27, 1.12 if arm < .5 else 1.45, .055), seg(x, y, .27, 1.12 if arm < .5 else 1.45, hx, hy, .05)) < 0 or seg(x, y, -.17 * w, 1.36, -.25 * w, .86, .055) < 0: return 1
    if hyp(x - hx - .02, y - hy + .16) < .095: return 2
    if s == 0 and hyp(x, y - 1.62) < .20: return 1
    if s == 1 and abs(x) < .135 and y > 1.42 and y < 1.98: return 1
    if s == 2 and (hyp(x, y - 1.60) < .125 or abs(y - 1.69 + .45 * x * x * 3) < .04 and abs(x) < .34): return 1
    if s == 3 and (hyp(x, y - 1.60) < .15 or abs(x + .30) < .15 and abs(y - 1.18) < .25): return 1
    if s == 4 and (hyp(x, y - 1.62) < .14 or hyp(x / .27, (y - 1.44) / .11) < 1): return 1
    if s == 5 and (hyp(x, y - 1.63) < .115 or abs(x) < .05 and y > 1.4 and y < 1.6): return 1
    return 0
@njit(fastmath=True)
def look_in(a, c, da, dc, hw, hh, room, up, deep, seed, b, P, great):
    """through a pane into the room behind it. a: across, from the pane's middle; c: DOWN, from its middle; da, dc: how the ray goes on for each metre inward -> material, tone. The floor is just under the pane"""
    fl = hh + .15; ce = -hh - up; white = b < 0; b = abs(b); t2 = P[1]; sc = P[4]
    n = 1 if not great else 5
    for i in range(n):                                                                                 # people stand near the glass
        s0 = seed + i * 13.7; near = 1.1 + 1.2 * h2(s0, 5.)
        if great and i == 0: near = .9
        x, y = a + da * near, c + dc * near; act = h2(s0, 11.); who = int(h2(s0, 3.) * 5.99); st = .35; ar = 0.; px = (h2(s0, 7.) - .5) * 1.5 * hw
        if great:
            if i > 0: break
            if P[18] <= 0: break
            who = 6; px = .9; st = clamp(P[18] - 1., 0., 1.)                                         # where she stands in K3
        elif h2(s0, 1.) > P[3] * .62: continue
        elif act < .30: q = t2 * 1.05 + 40. * h2(s0, 9.); L = 2 * room + 3.; u = q - math.floor(q / L) * L; px = u - L / 2; st = math.sin(q * 4.2)       # goes across
        elif act < .48: ar = 1.
        if h2(s0, 21.) > .5 and not great: x = -x; px = -px
        z_ = sc * (1.605 if who == 6 else 1.); g = folk((x - px) / z_, (fl - y) / z_, who, st, ar)              # she is six tenths as high as her window
        if g == 3: return LEDGE, .54 * math.sin(1.5708 * st)
        if g == 1: return FOLK, .25 + (.35 if white else .0)
        if g == 2 and not white: return DOTS, .98
    sa = 1e9 if abs(da) < 1e-6 else ((room if da > 0 else -room) - a) / da; sc_ = 1e9 if abs(dc) < 1e-6 else ((fl if dc > 0 else ce) - c) / dc; s = min(deep, min(max(sa, 0.), max(sc_, 0.)))
    x, y = a + da * s, c + dc * s; lx = (h2(seed, 31.) - .5) * room * .9
    if great:
        for i in range(12):                                                                            # the keeper's rack: three rails of four lamps, then a bare wall
            q = hyp(x + 7.0 - 1.55 * (i % 4), y + 1.75 - 1.7 * (i // 4))
            if q < .33: return DOTS, .99
            if q < .47 or (abs(x + 7.0 - 1.55 * (i % 4)) < .06 and y + 1.75 - 1.7 * (i // 4) < 0. and y + 1.75 - 1.7 * (i // 4) > -.85): return PANE, .12 * b
            if abs(y + 2.55 - 1.7 * (i // 4)) < .07 and x < -1.6: return PANE, .12 * b
        if hyp(x + .9, y - .05) < .62 and hyp(x + .9, y - .05) > .42 and y > .05 or (abs(x + .38) < .10 and y < .05 and y > -1.35) or hyp(x + .38, y + 1.35) < .2: return PANE, .12 * b                # and one hook with no lamp
        if s >= deep - 1e-3: v = .47 + .34 * math.exp(-((x + 4.6) / 3.6) ** 2 - ((y + .1) / 2.6) ** 2)
        elif s == sc_ and dc > 0: v = .42 + .22 * math.exp(-((x + 4.) / 5.) ** 2)
        else: v = .36
        v -= .13 * clamp((x - 2.) / 8., 0., 1.) ** 1.5                                                    # the far end of it gets less of their light
        return PANE, clamp(v * b, .02, .99)
    q = hyp(a + da * deep * .5 - lx, c + dc * deep * .5 - ce - .75)
    if q < .34: return (WHITE if white else PANE), clamp(.99 * b, .02, .99)                            # the lamp over the table
    v = .52 + .38 * math.exp(-q * q / 5.) if s >= deep - 1e-3 else (.36 + .2 * math.exp(-q * q / 8.) if s == sc_ and dc > 0 else .46)
    if s >= deep - 1e-3 and h2(seed, 41.) > .4 and abs(x - lx * .5 + 1.) < .9 and y > fl - 2.: v = .22    # something against the back wall
    return (WHITE if white else PANE), clamp(v * b * (1.08 if white else 1.), .02, .99)
@njit(fastmath=True)
def windows_of(k, x, y, z, nx, ny, nz, dx, dy, dz, P):
    """is there a window at this place of the walls? -> material (-1: only wall), tone"""
    for n in range(3):
        q = BX[k, n]; a, b, c = x - q[0], y - q[1], z - q[2]
        if abs(a) > q[3] + .3 or abs(b) > q[4] + .3 or abs(c) > q[5] + .1: continue
        fh = 2 * q[5] / q[6]; f = clamp(math.floor((c + q[5]) / fh), 0., q[6] - 1); w = c + q[5] - (f + .5) * fh; far = z - w                    # w: down from the middle of the floor
        if ny < -.8: across, inn, da, side, half, cols = a, dy, dx, 0., q[3], q[7]
        elif abs(nx) > .8 and n != 1: across, inn, da, side, half, cols = b, (-dx if nx > 0 else dx), dy, (1. if nx > 0 else 2.), q[4], 3.
        else: return -1, 0.
        if inn < 1e-3: return -1, 0.
        fi = int(clamp((far - Z0) / FH, 0., NF - 1.)); lit = P[6 + fi]
        if hyp(far, 0.) < P[2]: lit = 0.
        if q[8] > 0 and side == 0:
            hw, hh = GW, GH; e = pane(across, w)                                                       # one pane, no bars
            if e < 0:
                if lit == 0: return BLIND, .4
                return look_in(across, w, da / inn, dz / inn, hw, hh, hw + 1., .6, 7., 77., lit * 1.12, P, True)
            return -1, 0.
        p = 2 * half / cols; j = clamp(math.floor((across + half) / p), 0., cols - 1); u = across + half - (j + .5) * p; hw = min(.35 * p, 2.1); hh = min(.32 * fh, 2.0); e = max(abs(u) - hw, abs(w) - hh); s = h2(k * 7. + n * 3. + side * 11. + f * 1.7, j + 2.)
        if e > .45: return -1, 0.
        dark = P[17] <= 0 and s < .24
        if e > 0: return (-1, 0.) if dark or lit <= 0 else (SILL, .50 * lit * (1 - e / .45))
        if dark or lit == 0: return BLIND, .25 + .5 * s
        return look_in(u, w, da / inn, dz / inn, hw, hh, p * .5 - .15, .9, 4.4, s * 91. + f + j * 5., lit * (.86 + .22 * s), P, False)
    return -1, 0.
@njit(parallel=True, fastmath=True, cache=True)
def trace(kind, W, H, win, C, P, L, far, amb, eps, t0):
    x0, y0, x1, y1 = win; M = np.full((y1 - y0, x1 - x0), -1, np.int16); T = np.zeros(M.shape, np.float32); Fz = np.zeros(M.shape, np.float32); K = np.full(M.shape, -1, np.int8); Z = np.full(M.shape, 1e9, np.float32)
    for jj in prange(y1 - y0):
        for ii in range(x1 - x0):
            j = jj + y0; i = ii + x0; sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W
            dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t = t0; m = -1; mm = -1
            for _ in range(240):
                d, mm = scene(kind, C[0] + dx * t, C[1] + dy * t, C[2] + dz * t, P)
                if d < eps * t + 1e-5: m = mm; break
                t += d * .86
                if t > far: mm = -1; break
            if m < 0: continue
            x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = max(4e-4, t * eps * 1.5)
            a = scene(kind, x + e, y - e, z - e, P)[0]; b = scene(kind, x - e, y - e, z + e, P)[0]; c = scene(kind, x - e, y + e, z - e, P)[0]; g = scene(kind, x + e, y + e, z + e, P)[0]
            nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n
            if m == LAMP:
                out = (abs(z) if kind < 6 else (3. if kind == 6 else 0.)) < P[2] or P[16] <= 0; M[jj, ii] = OUT if out else LAMP; T[jj, ii] = .5 if out else .97 * P[16]; Z[jj, ii] = t; Fz[jj, ii] = z; continue
            glow = 0.
            if m == WALL and kind < 6:
                q, v = windows_of(kind % 3, x, y, z, nx, ny, nz, dx, dy, dz, P)
                if q == SILL: glow = v
                elif q >= 0: M[jj, ii] = q; T[jj, ii] = v; Z[jj, ii] = t; Fz[jj, ii] = z * 5.; continue
            if kind == 6 and m == HULL and ny < -.8:                                                    # a ring of windows round the hub's front
                r = hyp(x, z); w = 2 * math.pi / 20; q = math.atan2(z, x); v = math.floor(q / w + .5); u = r * math.sin(q - v * w); g = max(abs(u) - 1.35, abs(r - 18.6) - .95)
                if g < 0 and P[14] > 0 and P[2] < r and h2(v, 5.) > .16: M[jj, ii] = PANE; T[jj, ii] = clamp(P[14] * (.60 + .3 * h2(v, 9.)), 0., .99); Z[jj, ii] = t; Fz[jj, ii] = r * 5; continue
                elif g < 0: M[jj, ii] = BLIND; T[jj, ii] = .4; Z[jj, ii] = t; Fz[jj, ii] = r * 5; continue
            oc = 0.; w = 1.; s = .05 * (1 + min(t, 200) * .03)
            for q in range(1, 4): hh = s * q * 1.9; oc += max(hh - scene(kind, x + nx * hh, y + ny * hh, z + nz * hh, P)[0], 0.) / hh * w; w *= .6
            ao = clamp(1 - .5 * oc, .15, 1.); tone = amb * ao; best = 0.; cls = -1
            for l in range(L.shape[0]):
                q = L[l]
                if q[4] <= 0: continue
                if q[0] == 0: lx, ly, lz, D = q[1], q[2], q[3], 400.; at = 1.
                else:
                    lx, ly, lz = q[1] - x, q[2] - y, q[3] - z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D; at = 1. / (1. + (D / q[6]) ** 2); co = -(lx * q[7] + ly * q[8] + lz * q[9])
                    if co < q[11]: continue
                    if q[10] > q[11]: at *= clamp((co - q[11]) / (q[10] - q[11]), 0., 1.)
                nl = nx * lx + ny * ly + nz * lz
                if nl <= 0: continue
                v = q[4] * at * nl
                if v < .02: continue
                sh = 1.; s = max(.02, 4 * e); ox, oy, oz = x + nx * e * 3, y + ny * e * 3, z + nz * e * 3
                for _ in range(50):
                    if s > D - q[13]: break
                    d, mm = scene(kind, ox + lx * s, oy + ly * s, oz + lz * s, P)
                    if d < .002 + e * .2: sh = 0.; break
                    s += max(d * .95, .02 + e * 1.5)
                    if s > 120.: break
                v *= sh * (.5 + .5 * ao); tone += v
                if v > best: best = v; cls = int(q[5])
            if glow > 0: M[jj, ii] = SILL; T[jj, ii] = clamp(max(tone, glow), 0., .95); K[jj, ii] = -1
            else: M[jj, ii] = m; T[jj, ii] = tone; K[jj, ii] = cls if best > .3 * tone else -1
            Z[jj, ii] = t; Fz[jj, ii] = phase(kind, x, y, z, nx, ny, nz, m, P)
    return M, T, Fz, K, Z
# ------------------------------------------------------------------ what one asks for
def sm(a, b, x): q = min(max((x - a) / (b - a), 0.), 1.); return q * q * (3 - 2 * q)
def lit(v=.95): return np.full((3, NF), v)
def tip(yaw=0., pitch=0., roll=0.):
    """rows: x, y, z axes of a station that has been turned to the left by yaw, nodded back by pitch, leaned over clockwise by roll. Degrees"""
    a, b, c = (math.radians(v) for v in (yaw, pitch, roll)); Y = np.array([-math.sin(a) * math.cos(b), math.cos(a) * math.cos(b), math.sin(b)]); X = np.array([math.cos(a), math.sin(a), 0.]); Z = np.cross(X, Y); return np.array([X * math.cos(c) - Z * math.sin(c), Y, Z * math.cos(c) + X * math.sin(c)])
class State(dict): __getattr__ = dict.__getitem__
def state(turn=0., stopped=0., lit=None, t=0., folk=1., keeper=1, scale=1.35, every=False, bent=BENT, by=27., back=9., lamps=1., hub=.9, dark=None):
    """by, back: degrees the bent arm is bent, sideways and away from us. dark: metres from the hub to which all light is out; if not given, `stopped` says it"""
    L = np.full((3, NF), .95) if lit is None else np.array(lit, float); return State(turn=float(turn), stopped=float(stopped), lit=L, t=math.floor(t * 12 + 1e-6) / 12, folk=folk, keeper=keeper, scale=scale, every=every, bent=bent, by=by, back=back, lamps=lamps, hub=hub, dark=(-1. if stopped <= 0 else stopped * 262.) if dark is None else dark)
def _numbers(S, k):
    P = np.zeros(20); P[0] = k; P[1] = S.t; P[2] = S.dark; P[3] = S.folk; P[4] = S.scale; P[5] = math.radians(S.turn); P[6:6 + NF] = S.lit[k] if k < 3 else 0.; P[14] = S.hub; P[16] = S.lamps; P[17] = 1. if S.every else 0.; P[18] = S.keeper; P[19] = .05 * math.sin(S.t * .7); return P
def axes_of(S, k):
    """rows: arm k's own axes (clockwise, away from the front, outward) in the station's"""
    a = math.radians(S.turn + 120 * k); return np.array([[math.cos(a), 0, -math.sin(a)], [0, 1., 0], [math.sin(a), 0, math.cos(a)]])
def _bend(S):
    a, b = math.radians(S.by * sm(0., 1., S.stopped)), math.radians(S.back * sm(0., 1., S.stopped)); X = np.array([math.cos(a), 0, -math.sin(a)]); Z = np.array([math.sin(a) * math.cos(b), math.sin(b), math.cos(a) * math.cos(b)]); return np.array([X, np.cross(Z, X), Z])
def _arm_frames(S, k, B):
    """(place, axes) of the inner and of the outer half of arm k; B: the arm's own axes in the world"""
    if k != S.bent or S.stopped <= 0: return (np.zeros(3), B), (np.zeros(3), B)
    Q = _bend(S) @ B; return (np.zeros(3), B), (B[2] * KNEE - Q[2] * KNEE, Q)
def where(S, k, r, side=0., front=0.):
    """a place on arm k, in the station's axes: r metres out, `side` metres clockwise, `front` metres toward the front"""
    B = axes_of(S, k); o, Q = _arm_frames(S, k, B)[1 if r > KNEE else 0]; return o + np.array([side, -front, r]) @ Q
def away(S, k, r): return axes_of(S, k)[0] * math.radians(TURN) * r
def end_of(at, A): return np.asarray(at, float) + np.asarray(A, float)[2] * 219.
def charge(i, n=12, r=18.2): a = 2 * math.pi * i / n; return np.array([r * math.sin(a), -2.4, r * math.cos(a)])
def seen(cam, at, A): return np.concatenate([A @ (cam.eye - np.asarray(at, float)), A @ cam.f, A @ cam.r, A @ cam.u, [cam.mm / 36]])
def window(C, W, H, lo, hi, pad=6):
    P = np.array([[(lo, hi)[a][0], (lo, hi)[b][1], (lo, hi)[c][2]] for a in (0, 1) for b in (0, 1) for c in (0, 1)], float) - C[:3]; d = P @ C[3:6]
    if d.max() <= 0: return None
    if d.min() < .5: return (0, 0, W, H)
    x = W / 2 + W * C[12] * (P @ C[6:9]) / d; y = H / 2 - W * C[12] * (P @ C[9:12]) / d; r = (max(int(x.min()) - pad, 0), max(int(y.min()) - pad, 0), min(int(x.max()) + pad, W), min(int(y.max()) + pad, H)); return r if r[2] > r[0] and r[3] > r[1] else None
LO = {0: (-17., -9., 18.), 1: (-14., -9., 18.), 2: (-9., -8., 18.), 3: (-22., -15., 102.), 4: (-17., -14., 102.), 5: (-20., -14., 102.), 6: (-27., -18., -27.), 7: (-21., -54., -21.), 8: (-31., -6., -31.)}
HI = {0: (9., 9., 106.), 1: (9., 9., 106.), 2: (9., 8., 106.), 3: (28., 14., 256.), 4: (20., 13., 252.), 5: (48., 12., 254.), 6: (27., 31., 27.), 7: (21., -11., 21.), 8: (31., 8., 31.)}
def _part(kind, img, Z, cam, P, lights, at, A, amb, halo, pitch, tweak=None):
    H, W = Z.shape; A = np.asarray(A, float); C = seen(cam, at, A); r = window(C, W, H, LO[kind], HI[kind])
    if r is None: return
    q = np.maximum(np.maximum(np.array(LO[kind]) - C[:3], C[:3] - np.array(HI[kind])), 0); L = np.zeros((max(len(lights), 1), 14))
    for n, l in enumerate(lights): L[n, :len(l)] = l; L[n, 1:4] = A @ (np.array(l[1:4], float) - (0. if l[0] == 0 else np.asarray(at, float))); L[n, 7:10] = A @ np.array(l[7:10], float)
    M, T, F, K, z = trace(kind, W, H, r, C, P, L, 1000. + 1.2 * float(np.linalg.norm(C[:3])), amb, .45 / C[12] / W, max(.05, float(np.linalg.norm(q)) * .98))
    if tweak: tweak(M, T, K, z)
    im = burin.engrave(M, T, F, K, R, NR, OWN, pitch * W / 1920, .10, LIN); x0, y0, x1, y1 = r; I, D = img[y0:y1, x0:x1], Z[y0:y1, x0:x1]; on = (M >= 0) & (z < D)
    if halo > 0: k = cv2.dilate(on.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(halo * W / 3840)) + 1,) * 2)) > 0; I[k & ~on] = LIN[0]
    I[on] = im[on]; D[on] = z[on]
def arm(img, Z, cam, k, S, lights, at=(0, 0, 0), A=np.eye(3), amb=.10, halo=4., pitch=6.5, tweak=None, parts=(0, 1)):
    A = np.asarray(A, float); P = _numbers(S, k)
    for h, (o, Q) in enumerate(_arm_frames(S, k, A)):
        if h in parts: _part(h * 3 + k, img, Z, cam, P, lights, np.asarray(at, float) + o, Q, amb, halo, pitch, tweak)
def draw(img, Z, cam, S, lights, at=(0, 0, 0), A=np.eye(3), amb=.10, halo=4., pitch=6.5, tweak=None, arms=(0, 1, 2)):
    A = np.asarray(A, float); at = np.asarray(at, float)
    for k in arms: arm(img, Z, cam, k, S, lights, at, axes_of(S, k) @ A, amb, halo, pitch, tweak)
    P = _numbers(S, 3); _part(6, img, Z, cam, P, lights, at, axes_of(S, 0) @ A, amb, halo, pitch, tweak); _part(7, img, Z, cam, P, lights, at, A, amb, halo, pitch, tweak)
def bearing(img, Z, cam, turn, lights, at=(0, 0, 0), A=np.eye(3), amb=.10, halo=4., pitch=6.5): P = np.zeros(20); P[5] = math.radians(turn); _part(8, img, Z, cam, P, lights, at, A, amb, halo, pitch)
def over(img8, cam, S, lights, **k):
    H, W = img8.shape[:2]; x = np.repeat(np.repeat(img8, 2, 0), 2, 1).astype(np.float32) / 255; x = np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4).astype(np.float32); Z = np.full((2 * H, 2 * W), 1e9, np.float32); draw(x, Z, cam, S, lights, **k); return burin.down(x, 2)
if __name__ == '__main__':
    import time; W = int(sys.argv[1]) if len(sys.argv) > 1 else 640; H = W * 9 // 16; o = []; out = ROOT / 'out/dock/wip/orbit'; out.mkdir(parents=True, exist_ok=True)
    LG = [light(0, (-.55, -.45, .70), .52, -1), light(0, (.8, -.1, -.5), .16, -1)]
    for cam, P, only in ((burin.Cam((0, -560, 0), (0, 0, 0), 35), state(8.), None), (burin.Cam((60, -400, 250), (0, 0, 20), 35), state(8., .9), None), (burin.Cam((25, -75, 205), (0, 0, 216), 35), state(0.), 0), (burin.Cam((25, -75, 205), (0, 0, 216), 35), state(0.), 1), (burin.Cam((25, -75, 205), (0, 0, 216), 35), state(0.), 2), (burin.Cam((30, -90, 40), (0, 0, 0), 35), state(8.), None)):
        im = np.zeros((2 * H, 2 * W, 3), np.float32); im[:] = LIN[0]; Z = np.full((2 * H, 2 * W), 1e9, np.float32); q = time.time()
        if only is None: draw(im, Z, cam, P, LG)
        else: arm(im, Z, cam, only, P, LG)
        print('%.1f s' % (time.time() - q), flush=True); o.append(burin.down(im, 2))
    cv2.imwrite(str(out / 'station.png'), np.vstack([np.hstack(o[:3]), np.hstack(o[3:])])[..., ::-1])
