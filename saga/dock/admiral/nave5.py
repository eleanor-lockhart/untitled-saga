"""B1: the inside of the warship, as the nave of a church. One half is traced and the other is its mirror: it is dead symmetrical.
Metres; x across, y towards the window, z up. The soldiers sit in two ranks and face each other over the aisle; at the end a round window, which is the Pastor's sun from inside, and before it, on three steps, the admiral."""
import math, numpy as np, burin
from numba import njit, prange
import army as AR
from hkit import see, shift, light, Cam, ln, clamp, smin, smax, ell, cap, box, cyl, LIN
FLOOR, RIB, VAULT, WALL, SLIT, DESK, TOP, ADM, STEP, BENCH = range(6, 16)
YW, ZC, RD = 19.5, 3.42, 2.75                                            # the wall with the window; the window's middle and radius
WN, ZN, CN = 4.8, 2.6, 1.9; RN = WN + CN                                 # half the width of the nave where the arch begins, how high that is, how pointed
S0, SS_, NS = 2.55, 1.22, 11                                             # the first soldier, from one to the next, how many
XS, DN = 1.70, .40                                                       # where they sit, how much lower than standing
X2, UP2 = 2.95, .58                                                      # the rank behind them, and how much higher
DK0, DK1, DKH = 1.03, 1.34, .80                                           # the desk
YA, ZA, KA = 16.7, .54, 1.66                                             # the admiral: where, on what height, how large
RS, R0, NR = 2.44, 1.1, 8                                                       # from rib to rib, and where one of them is
# ------------------------------------------------------------------ one of them, sitting: army._body with a neck that bends
@njit(fastmath=True)
def seat(x, y, z, Q):
    """faces -y, x its left. Q: 0 cos, 1 sin of the turn, 2 cos, 3 sin of the nod"""
    r = math.hypot(x, y); far = max(r - .46, z - 1.90)
    if far > .22: return far, AR.COAT
    d = 1e9; m = AR.COAT
    t = cap(x, y, z, 0., .03, 1.36, 0., .05, .60, .150, .215); t = smin(t, ell(x, y - .01, z - 1.425, .232, .128, .112), .09)
    ax = abs(x); e = cap(ax, y, z, .195, .005, 1.420, .262, -.060, 1.190, .076, .066); e = smin(e, cap(ax, y, z, .262, -.060, 1.190, .070, -.262, 1.145, .066, .050), .03); t = smin(t, e, .035) * .88
    if t < d: d = t; m = AR.COAT
    if z > 1.30:
        px, py, pz = x, y - .030, z - 1.520; b1 = py * Q[2] + pz * Q[3]; c1 = -py * Q[3] + pz * Q[2]                 # the nod turns about the root of the neck, then the turn about the neck itself
        t = cap(px, b1, c1, 0., 0., -.05, 0., -.02, .06, .092, .080)
        if t < d: d = t; m = AR.COAT
        hx, hy, hz = px, b1 + .025, c1 - .135; q = ln(hx, hy, hz) - .19
        if q < d:
            if q > .05: d = q
            else:
                a1, b2 = hx * Q[0] + hy * Q[1], -hx * Q[1] + hy * Q[0]
                t = ell(a1, b2 - .022, hz - .016, .112, .136, .134); t = smin(t, ell(a1, b2 + .046, hz + .030, .087, .086, .138), .085); t = max(t, -(hz + .165))
                if t < d: d = t; m = AR.HELM
    lx, ly, lz = x, y + .30, z - 1.245; q = ln(lx, ly, lz) - .16
    if q < d:
        if q > .05: d = q
        else:
            t = cyl(lx, ly, lz, .041, .046, .012)
            if t < d: d = t; m = AR.GLASS
            t = min(cyl(lx, ly, lz - .056, .052, .009, .004), cyl(lx, ly, lz + .058, .055, .012, .004)); t = min(t, cap(lx, ly, lz, 0., 0., .06, 0., 0., .082, .030, .012))
            if t < d: d = t; m = AR.IRON
            g = abs(lx); t = cap(g, ly, lz, .066, .035, -.095, .020, -.010, -.088, .034, .026)
            if t < d: d = t; m = AR.GLOVE
    return d, m
@njit(fastmath=True)
def where(x, y):
    """which of them is nearest: its row, its own axes"""
    row = 0 if x < (XS + X2) * .5 else 1; j = clamp(math.floor((y - S0) / SS_ + .5), 0., NS - 1.); Y = y - S0 - j * SS_; X = x - (XS if row == 0 else X2); return row, j, X, Y
@njit(fastmath=True)
def soldiers(x, y, z, P):
    row, j, X, Y = where(x, y); up = UP2 if row else 0.; d, m = seat(-Y, X, z + DN - up, P); b = SS_ * .5 - abs(Y); e = .29                # he faces -x
    if 0 < y - S0 + SS_ * .5 < NS * SS_: d = min(d, b + e)
    o = (XS + X2) * .5 - x; return min(d, abs(o) + .26), m
# ------------------------------------------------------------------ she: cap, collar, greatcoat over the shoulders. Faces -y
HALF = np.array([(0, 2.008), (.070, 2.005), (.140, 1.994), (.186, 1.974), (.194, 1.962), (.187, 1.950), (.150, 1.932), (.124, 1.910), (.111, 1.890), (.110, 1.858), (.098, 1.848), (.105, 1.820), (.104, 1.790), (.092, 1.776), (.086, 1.746), (.070, 1.710), (.057, 1.692), (.058, 1.674), (.096, 1.688), (.124, 1.656), (.130, 1.606), (.250, 1.572), (.345, 1.548), (.470, 1.560), (.478, 1.530), (.420, 1.490), (.428, 1.200), (.450, .800), (.492, .235),
 (.330, .262), (.215, .275), (.205, .110), (.262, .030), (.255, 0), (.075, 0), (.080, .200), (.060, .285), (0, .290)], float)
OUT = np.concatenate([HALF, (HALF * (-1, 1))[-2:0:-1]])                   # she is a black outline and nothing else: a plate cut out of steel
@njit(fastmath=True)
def she(x, y, z):
    far = max(abs(x) - .55, max(z - 2.02, -z - .05))
    if far > .25 or abs(y) > .4: return max(far, abs(y) - .10)
    d = 1e9; s = 1.; n = OUT.shape[0]; j = n - 1
    for i in range(n):
        ex, ey = OUT[j, 0] - OUT[i, 0], OUT[j, 1] - OUT[i, 1]; wx, wy = x - OUT[i, 0], z - OUT[i, 1]; h = clamp((wx * ex + wy * ey) / (ex * ex + ey * ey), 0., 1.); bx, by = wx - ex * h, wy - ey * h; d = min(d, bx * bx + by * by)
        a, b, c = z >= OUT[i, 1], z < OUT[j, 1], ex * wy > ey * wx
        if (a and b and c) or (not a and not b and not c): s = -s
        j = i
    return max(s * math.sqrt(d), abs(y) - .10)
# ------------------------------------------------------------------ all of it
@njit(fastmath=True)
def arch(x, z): return math.hypot(x + CN, z - ZN) - RN if z > ZN else x - WN
@njit(fastmath=True)
def b2(u, v, a, b): u = abs(u) - a; v = abs(v) - b; return math.hypot(max(u, 0.), max(v, 0.)) + min(max(u, v), 0.)
@njit(fastmath=True)
def scene(x, y, z, P):
    x = abs(x); d = z; m = FLOOR
    a = arch(x, z); t = max(.34 - a, y - YW - .6)
    if t < d: d = t; m = VAULT
    Y = y - R0 - RS * min(math.floor((y - R0) / RS + .5), NR - 1.); t = min(b2(a + .30, Y, .045, .230), min(b2(a, Y, .32, .055), b2(a + .05, Y, .05, .15)))
    if t < d: d = t; m = RIB
    t = max(abs(y - YW - .3) - .3, RD - math.hypot(x, z - ZC))
    if t < d: d = t; m = WALL
    ye = S0 + (NS - .5) * SS_; y0 = -4.
    if x < X2 + 1.:
        t = b2(x - (DK0 + DK1) * .5, z - DKH * .5, (DK1 - DK0) * .5, DKH * .5); q = b2(x - DK0, z - DKH + .030, .022, .030); t = min(t, q)
        t = min(t, b2(x - (DK0 + DK1 + X2 - XS) * .5 - (X2 - XS) * .5 , z - (DKH + UP2) * .5, (DK1 - DK0) * .5, (DKH + UP2) * .5))
        t = max(t, y - ye)
        if t < d: d = t; m = DESK
        t, mm = soldiers(x, y, z, P)
        if t < d: d = t; m = mm
    t = 1e9
    for k in range(3): t = min(t, max(z - ZA * (k + 1) / 3, YA - 1.35 + .36 * k - y))
    t = max(t, x - 3.4)
    if t < d: d = t; m = STEP
    t = she(x / KA, (y - YA) / KA, (z - ZA) / KA) * KA
    if t < d: d = t; m = ADM
    return d, m
RINGAT, RAYFROM = 1.155, 1.29
@njit(fastmath=True)
def paint(x, y, z, nx, ny, nz, m, P):
    if m == WALL and ny < -.5:                                              # the ring and the rays of the sun are cut through the steel
        u, v = x / RD, (z - ZC) / RD; r = math.hypot(u, v)
        if abs(r - RINGAT) < .016: return SLIT, 1.
        q = (math.atan2(u, v) / 6.283185307) * 72 + .5; k = math.floor(q); L = 1.52 if int(k) % 2 == 0 else .79; w = .30 * clamp(1 - (r - RAYFROM) / L, 0., 1.)
        if r > RAYFROM and abs(q - k - .5) < w: return SLIT, 1.
    if m == DESK and abs(z - (DKH - .030)) < .010 and x < DK0: return TOP, 1.
    return m, 1.
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    if m == FLOOR: return y * 11.
    if m == STEP: return y * 14. if nz > .5 else z * 60.
    if m == VAULT: return y * 7.
    if m == RIB:
        a = math.atan2(z - ZN, x + CN) * RN if z > ZN else z - ZN
        return a * 9. if abs(ny) < .7 else arch(x, z) * 34.
    if m == WALL: return math.hypot(x, z - ZC) * 13.
    if m == DESK: return z * 36. if abs(nx) > .5 else y * 20.
    if m == ADM: return z * 40.
    if m < 6:
        row, j, X, Y = where(x, y); up = UP2 if row else 0.; X, Y, z = -Y, X, z + DN - up
        if m == AR.HELM: hy = -X * P[1] + (Y - .005) * P[0]; return (z + .22 * hy) * 120
        if m == AR.COAT: return z * 60 + .5 * math.sin(math.atan2(X, -Y) * 6)
        return z * 130 + X * 20
    return z * 30.
@njit(fastmath=True)
def own(x, y, z, nx, ny, nz, m, P):
    """what a man's own lamp and the light of his desk do to him"""
    if m == SLIT or m == TOP: return 1.
    if m > 5: return 0.
    if m == AR.GLASS: return 1.
    row, j, X, Y = where(x, y); up = UP2 if row else 0.; lx, lz = (DK1 + (X2 - XS if row else 0.)) - .03 - x, DKH + up + .02 - z; D = math.hypot(lx, lz) + 1e-6
    v = max((nx * lx + nz * lz) / D * .85 + .10, 0.) / (1 + (D / .40) ** 2) * 3.1
    return v * (1. if m == AR.HELM else .55) * P[4]
RAMPS = {AR.HELM: [0, 1, 8, 9, 10, 10], AR.COAT: [0, 0, 1, 8, 9], AR.GLOVE: [0, 0, 1, 8], AR.IRON: [0, 0, 1, 8], AR.GLASS: [0, 1, 10, 10], AR.BOOT: [0, 0, 1], FLOOR: [0, 1, 8, 9, 10], RIB: [0, 1, 8, 9, 10], VAULT: [0, 0, 1, 8], WALL: [0, 1, 8, 9], SLIT: [10, 10], DESK: [0, 0, 1, 8, 9],
         TOP: [9, 9], ADM: [0, 0, 0, 1, 8, 9], STEP: [0, 1, 8, 9, 10]}
def view(eye, mm, horizon, W, H):
    """a level camera with its film moved up, and only its right half: -> camera row for a picture W / 2 wide"""
    cam = Cam(eye, (eye[0], eye[1] + 10, eye[2]), mm * 2); return shift(cam, -.5, (.5 - horizon) * H / (W / 2))
def picture(W, H, eye=(0, 0, .70), mm=30.6, horizon=.72, turn=0., nod=0., glow=1., ss=2, sun=1., pitch=6.5):
    a, b = math.radians(turn), math.radians(nod); P = np.array([math.cos(a), math.sin(a), math.cos(b), math.sin(b), glow]); w = W // 2 + W % 2; C = view(eye, mm, horizon, w * 2, H)
    L = [light(0, (0, .972, .234), 1.05, -1), light(1, (0, YW - .7, ZC), 1.5, -1, 9., near=99)]
    S = see(scene, phase, w, H, C, P, L, ss=ss, far=60., hard=40., reach=30., own=own, paint=paint); S.T = S.tone([sun, 1.], .035); q = S.M == FLOOR; S.T[q] = np.minimum(S.S[0][q] * 5.4 * np.clip(1.10 - (YA - 1.5 - (eye[1] + S.Z[q])) / 22., .30, 1.) + .02 + .10 * S.S[1][q], .999); return S
def finish(S, W, pitch=6.5):
    L = S.cut(RAMPS, S.T, pitch, gap=.08); im = L.img; im[S.M < 0] = LIN[10]; h = burin.down(im, S.ss); return np.concatenate([h[:, ::-1], h], 1)[:, :W]
