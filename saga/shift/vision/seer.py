"""coven.py, copied and changed for the dream. The witch, her hat, her face and her lamp are the same numbers. What is new here:

    the nave is a row of rings that can stand up and become ribs (tables(), ribs());  each of her eyes has its own axis (aim());
    her hand is jointed (claw.py);  her lamp's light can be shut in a band (light(..., gate));  look(): the camera's pass, walked through a grid first.

Axes: x right, y away, z up. She sits at the origin facing -y, so her right hand is on the left of the screen."""
import sys, math, pathlib
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[2]
for _p in (str(ROOT / 'saga'), str(ROOT / 'saga/shift/common'), str(HERE)):
    if _p not in sys.path: sys.path.insert(0, _p)
import numpy as np
from numba import njit, prange
import burin, coven as CV, claw as CL
from burin import ln, clamp, smin, smax, ell, cap, box, cyl, h2, vn, Cam, LIN
from coven import SKIN, HAT, BAND, CLOAK, HAIR, EYE, METAL, GLASS, GROUND, RIB, MESA, NAIL, IRIS, PUPIL, LID, STONE, FARLAMP
HSKIN, HNAIL, HLINE, SLEEVE = 28, 29, 30, 31                                             # her hand, near
NAMES = CV.NAMES + ['rx', 'rz', 'lx_', 'lz_', 'level', 'nrib', 'camy', 'dusk', 'near', 'lidr', 'lidl', 'reachin', 'breath', 'sand', 'gnd', 'brow', 'lips']
IX = {n: i for i, n in enumerate(NAMES)}
REST = {**CV.REST, 'rx': 0., 'rz': 0., 'lx_': 0., 'lz_': 0., 'level': 0., 'nrib': 0, 'camy': 0., 'dusk': 1., 'near': 0, 'lidr': 0., 'lidl': 0., 'reachin': 0., 'breath': 0., 'sand': 9., 'gnd': 1., 'brow': 0., 'lips': 0.}                 # brow: 0 as it is, decided .. 1 lifted, the inner ends most; lips: 0 closed and turned down .. 1 parted, the corners let go
EYES = np.array([[.275, .565, .045], [-.275, .565, .045]]); EYER = .158                      # her right, her left, in skull units
def pose(**k):
    d = dict(REST); d.update(k); p = np.array([d[n] for n in NAMES], np.float64)
    for n in ('yaw', 'pitch', 'byaw', 'roll'): p[IX[n]] *= math.pi / 180
    return p
IX_nrib = IX['nrib']; IX_lv = IX['level']; IX_r = IX['rx']; IX_near = IX['near']; IX_camy = IX['camy']; IX_dusk = IX['dusk']; IX_lidr = IX['lidr']; IX_br = IX['breath']; IX_sand = IX['sand']; IX_gnd = IX['gnd']; IX_brow = IX['brow']; IX_lips = IX['lips']
# ------------------------------------------------------------------ where she looks
def headframe(P):
    """rows: her right, her forward, her up, in the world"""
    a, b, c = P[IX['yaw']], P[IX['pitch']], P[IX['roll']]
    Y = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.]]); X = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]]); Z = np.array([[math.cos(c), 0, -math.sin(c)], [0, 1, 0], [math.sin(c), 0, math.cos(c)]])
    return Z @ X @ Y
def eye_at(P, k): return P[0:3] + P[5] * (EYES[k] @ headframe(P))                              # k 0 her right eye (left of the screen when she faces us), 1 her left
def aim(P, target, limit=None):
    """both pupils on a point of the world. -> degrees each eye is turned from straight ahead (right +, up +)"""
    R = headframe(P); out = []
    for k, (i, j) in enumerate((('rx', 'rz'), ('lx_', 'lz_'))):
        d = R @ (np.asarray(target, float) - eye_at(P, k)); d /= np.linalg.norm(d); P[IX[i]], P[IX[j]] = d[0], d[2]; out.append((math.degrees(math.atan2(d[0], d[1])), math.degrees(math.asin(d[2]))))
    return out
def axes(P):
    """the way each eye really points, read back from the numbers the model is drawn with"""
    R = headframe(P); o = []
    for i, j in (('rx', 'rz'), ('lx_', 'lz_')): a, c = P[IX[i]], P[IX[j]]; o.append(np.array([a, math.sqrt(max(1 - a * a - c * c, 0)), c]) @ R)
    return o
def miss(P, target):
    """degrees between each eye's axis and the way to the target"""
    o = []
    for k, a in enumerate(axes(P)): d = np.asarray(target, float) - eye_at(P, k); d /= np.linalg.norm(d); o.append(math.degrees(math.acos(min(1., float(a @ d)))))
    return o
# ------------------------------------------------------------------ rings and ribs. A half ring, from its crown (s 0) round to the bottom (s 1), and a half rib, from its crown to its buried foot, point for point
LV, NXT, NZT, CT, ZT = 25, 108, 196, .05, -1.4                                                # levels of change; the table: x from 0, z from ZT, cells of CT metres
RC, ZC = 3.12, 3.02                                                                         # the ring: radius to its middle line, height of its middle
HW, HT = 3.0, 6.4                                                                           # the rib: half as wide as this at the sand, this high (coven.py)
def curve(m, n=72):
    s = np.linspace(0, 1, n); C = np.stack([RC * np.sin(math.pi * s), ZC + RC * np.cos(math.pi * s)], 1); R = (HW * HW + HT * HT) / (2 * HW); a1 = math.atan2(HT, R - HW); a = a1 + (-.075 - a1) * s
    A = np.stack([R * np.cos(a) - R + HW, R * np.sin(a) - .1], 1); e = lambda a, b, x: (lambda q: q * q * (3 - 2 * q))(np.clip((x - a) / (b - a), 0, 1))
    w = e(.30, .62, s); u = (e(.42, 1., m) * (1 - w) + e(0., .60, m) * w)[:, None]; return C * (1 - u) + A * u                       # the bottom opens into feet first; then the top draws up to a point
@njit(parallel=True, fastmath=True, cache=True)
def _table(K, nx, nz, c, z0):
    L, n = K.shape[0], K.shape[1]; Q = np.zeros((L, nx, nz, 2), np.float32)
    for l in prange(L):
        for i in range(nx):
            for j in range(nz):
                x, z = i * c, z0 + j * c; best = 1e9; su = 0.; sg = 1.
                for k in range(n - 1):
                    ax, az = K[l, k, 0], K[l, k, 1]; ux, uz = K[l, k + 1, 0] - ax, K[l, k + 1, 1] - az; px, pz = x - ax, z - az; t = clamp((px * ux + pz * uz) / (ux * ux + uz * uz), 0., 1.); d = (px - ux * t) ** 2 + (pz - uz * t) ** 2
                    if d < best: best = d; su = (k + t) / (n - 1); sg = 1. if ux * pz - uz * px > 0 else -1.
                Q[l, i, j, 0] = math.sqrt(best) * sg; Q[l, i, j, 1] = su
    return Q
_Q = None
def tables():
    global _Q
    if _Q is None: _Q = _table(np.array([curve(l / (LV - 1)) for l in range(LV)]), NXT, NZT, CT, ZT)
    return _Q
RY, RM, RSX, RSZ, RLEAN, RDX, RSEED, RBS, RBU, RFLAT, RJ, RTH = range(12); NB = 12                             # what a rib is: where, how far it has changed 0..1, its size, how it leans, off the line, seed, broken side and how much of it is left, how flat it still is (+ the lighter violet, - the darker: as the rings are in the lens), where its three joints are, how thick it is (1: as in the nave)
def rib_rows(n):
    """the nave of Found (seven, going back from her; the second and the fifth are broken), and in front of her as many again as anybody dreams. Row 0 is the far end"""
    o = []
    for k in range(n):
        i = 6 - k; s = 1 - .045 * max(i, 0); o.append([-1.6 + 3.1 * i, 1., s, s, .0, .0, i, 1. if i == 1 else -1. if i == 4 else 0., .64 if i == 1 else .55 if i == 4 else 1., 0., 0., 1.])
    return np.array(o, np.float64)
@njit(fastmath=True, cache=True)
def wave(x): x = clamp(x, 0., 1.); return x * x * (3 - 2 * x)
@njit(fastmath=True, cache=True)
def sand(y, P):
    """how far the sand has come up at y: 0 not yet .. 1 there. It comes from us and runs away down the row"""
    return wave((P[IX_sand] - clamp(y - P[IX_camy], 0., 40.) * .032) / .60)
@njit(fastmath=True, cache=True)
def rib(x, y, z, b, Q):
    """-> distance, how far from the crown 0..1, out of its middle line (outward +)"""
    m = b[RM]; mc = wave((m - .08) / .80); X = (x - b[RDX]) / b[RSX]; Z = z / b[RSZ]; yy = y - b[RY] - b[RLEAN] * (z - 2.) + m * .10 * math.sin(z * .8 + b[RSEED] * 2.); aX = abs(X)
    fx, fz = aX / CT, (Z - ZT) / CT; cx, cz = clamp(fx, 0., NXT - 1.001), clamp(fz, 0., NZT - 1.001); off = math.hypot(fx - cx, fz - cz) * CT; i, j = int(cx), int(cz); u, v = cx - i, cz - j
    lv = clamp(m, 0., 1.) * (LV - 1); l = min(int(lv), LV - 2); w = lv - l; n = 0.; s = 0.
    for q in range(2):
        g = w if q else 1 - w
        if g <= 0: continue
        A = Q[l + q]; a00, a10, a01, a11 = (1 - u) * (1 - v) * g, u * (1 - v) * g, (1 - u) * v * g, u * v * g
        n += A[i, j, 0] * a00 + A[i + 1, j, 0] * a10 + A[i, j + 1, 0] * a01 + A[i + 1, j + 1, 0] * a11; s += A[i, j, 1] * a00 + A[i + 1, j, 1] * a10 + A[i, j + 1, 1] * a01 + A[i + 1, j + 1, 1] * a11
    an = abs(n) + off; up = clamp((1 - s) * 1.06, 0., 1.); seg = (1 - s) * 11.66; k = seg - math.floor(seg)
    th = .19 * (1.25 - .62 * up) * (.90 + .20 * math.sqrt(math.sin(math.pi * k) + 1e-6)) * b[RTH]; d1 = math.sqrt(an * an + (yy * .72) ** 2) - th
    e = .035 * clamp(1 - abs(k - .5) / .5 * 1. + .0, 0., .12) / .12; q1, q2 = an - .23 - e, abs(yy) - .74; d0 = min(max(q1, q2), 0.) + math.hypot(max(q1, 0.), max(q2, 0.)) - .03
    d = d0 * (1 - mc) + d1 * mc
    if b[RBS] != 0. and X * b[RBS] > -.3: d = max(d, ((1 - b[RBU]) * wave((m - .5) / .5) - s) * 9. + .1 * math.sin(X * 19 + yy * 7))                     # one is broken
    return d, s, n
@njit(fastmath=True, cache=True)
def ribs(x, y, z, P, B, Q):
    n = int(P[IX_nrib]); y0 = B[0, RY]; st = B[0, RY] - B[1, RY]; k0 = int(math.floor((y0 - y) / st + .5)); d = 1e9; K = 0; S = 0.; N = 0.
    o = max(max(abs(x) - 4.2, z - 7.6), max(y - y0 - 1.4, y0 - st * (n - 1) - 1.4 - y))
    if o > .6: return o, 0, 0., 0.
    for k in range(max(k0 - 1, 0), min(k0 + 2, n)):
        a = abs(y - B[k, RY]) - 1.35
        if a > d: continue
        e, s, q = rib(x, y, z, B[k], Q)
        if e < d: d = e; K = k; S = s; N = q
    return d, K, S, N
# ------------------------------------------------------------------ her
@njit(fastmath=True, cache=True)
def to_head(x, y, z, P):
    x -= P[0]; y -= P[1]; z -= P[2]; c, s = math.cos(P[3]), math.sin(P[3]); a, b = x * c - y * s, x * s + y * c
    c, s = math.cos(P[4]), math.sin(P[4]); b, z = b * c - z * s, b * s + z * c
    c, s = math.cos(P[23]), math.sin(P[23]); a, z = a * c - z * s, a * s + z * c
    return a / P[5], b / P[5], z / P[5]
@njit(fastmath=True, cache=True)
def head(x, y, z, P):
    """coven.head, line for line, but for the eyes: each has its own axis (P rx rz: her right eye; lx_ lz_: her left)"""
    ax = abs(x); bw = P[IX_brow]; lp = P[IX_lips]
    d = ell(x, y + .08, z - .30, .68, .78, .66)
    d = smin(d, ell(x, y - .22, z + .30, .50, .52, .82), .30)
    d = smin(d, cap(ax, y, z, .10, .60, -.84, .46, .10, -.42, .13, .15), .16)
    d = smin(d, ln(x, y - .74, z + 1.04 + P[24] * .06) - .135, .20)
    d = smin(d, ell(ax - .43, y - .44, z + .10, .19, .21, .12), .14)
    d = smax(d, -ell(ax - .52, y - .60, z + .50, .17, .30, .27), .20)
    d = smax(d, -ell(ax - .285, y - .83, z - .04, .20, .20, .14), .13)
    d = smin(d, cap(ax, y, z, .09, .73, .155 + .15 * bw, .50, .50, .33 + .07 * bw, .085, .06), .09)
    n = cap(x, y, z, .0, .70, .16, .0, .94, -.10, .060, .085); n = smin(n, cap(x, y, z, .0, .94, -.10, .0, 1.06, -.36, .085, .070), .07)
    n = smin(n, cap(x, y, z, .0, 1.06, -.36, .0, 1.00, -.47, .060, .028), .05)
    n = smin(n, cap(x, y, z, .0, .52, .10, .0, .72, -.34, .10, .15), .10); n = smin(n, ell(ax - .095, y - .84, z + .37, .070, .11, .065), .06); d = smin(d, n, .07)
    d = smax(d, -(ln(ax - .075, y - .93, z + .435) - .032), .03)
    d = smin(d, cap(ax, y, z, .0, .755, -.615 + .012 * lp, .21 - .025 * lp, .66, -.665 + .040 * lp, .042, .018), .035)
    d = smin(d, cap(ax, y, z, .0, .745, -.715 - .050 * lp, .17 - .015 * lp, .665, -.715 + .010 * lp, .046, .018), .04)
    d = smax(d, -cap(ax, y, z, .0, .80, -.662 - .018 * lp, .25 - .07 * lp, .665, -.700 + .035 * lp, .012 + .03 * P[24] + .024 * lp, .010), .018)
    d = smax(d, -cap(ax, y, z, .19, .82, -.40, .30, .72, -.76, .012, .008), .06)
    d = smin(d, cap(x, y, z, .0, -.10, -.55, .0, -.35, -1.9, .30, .34), .22)
    d = max(d, z - .74); m = 10
    ex, ey, ez = ax - .275, y - .565, z - .045; e = ln(ex, ey, ez) - .158
    lid = ln(ex, ey, ez) - .172; slot = P[6] * .115; lo = P[IX_lidr] * .115
    up = ez + .10 * ex - slot * .62; dn = -(ez + .02 * ex) - (slot + lo) * .62
    lid = max(lid, min(min(-up, -dn), ey))
    if lid < d: d = lid; m = 24
    if e < d:
        d = e; m = 15; r = .158; q = IX_r if x > 0 else IX_r + 2; g = 1. if x > 0 else -1.
        qx, qz = ex - P[q] * r * g, ez - P[q + 1] * r; rr = math.hypot(qx, qz)
        if rr < .088: m = 22
        if (qx / .030) ** 2 + (qz / .034) ** 2 < 1: m = 23
    a = math.atan2(ax, -(y - .1)); st = .030 * math.sin(a * 17 + 1.2 * math.sin(z * 1.3))
    hr = ell(x, y + .20, z - .20, .84, .86, .86)
    cu = cap(ax, y, z, .58, -.02, .20, .70, .08, -1.5, .16, .17); cu = smin(cu, cap(ax, y, z, .70, .08, -1.5, .62, .26, -2.6, .17, .05), .2)
    bk = cap(x, y, z, .0, -.45, .1, .0, -.60, -1.9, .72, .62); hr = smin(smin(hr, bk, .3), cu, .16) + st
    hr = max(hr, y - (.36 + .10 * z)); hr = max(hr, z - .7)
    if hr < d: d = hr; m = 14
    return d, m
@njit(fastmath=True, cache=True)
def body(x, y, z, P):
    bx, by = x - P[17], y - P[18]; c, s2 = math.cos(P[19]), math.sin(P[19]); X, Y = bx * c - by * s2, bx * s2 + by * c
    a = math.atan2(X, Y); u = clamp(1 - z / .92, 0., 1.); z = z - .010 * P[IX_br] * clamp(z / .8, 0., 1.)
    fold = (.030 * math.sin(a * 9 + 1.2 * math.sin(z * 3)) + .014 * math.sin(a * 21 + z * 2)) * u
    q = cap(X, Y, z, .0, -.02, .74, .0, .10, .02, .20, .50); q = smin(q, ell(X, Y - .02, z - .82, .285, .150, .105), .12)
    q = smin(q, cap(abs(X), Y, z, .14, .10, .40, .20, .44, .42, .13, .12), .14); q = smin(q, cap(abs(X), Y, z, .20, .44, .42, .20, .50, .0, .12, .15), .14)
    q = smin(q, cap(abs(X), Y, z, .26, .0, .78, .30, .22, .52, .070, .065), .05) + fold
    return smin(q, max(abs(ln(X * .95, Y - .0, (z - .90) * 1.5) - .165) - .014, z - .99), .03) * .8
HN = CL.N; ARM0 = HN                                                                        # what follows the hand's own numbers: shoulder, elbow, where the sleeve ends (9 numbers)
@njit(fastmath=True, cache=True)
def sleeve(x, y, z, A):
    d1 = cap(x, y, z, A[0], A[1], A[2], A[3], A[4], A[5], .098, .078); ux, uy, uz = A[6] - A[3], A[7] - A[4], A[8] - A[5]; L = ln(ux, uy, uz); ux /= L; uy /= L; uz /= L; px, py, pz = x - A[3], y - A[4], z - A[5]; t = px * ux + py * uy + pz * uz
    ax, ay = uy, -ux; n = math.hypot(ax, ay) + 1e-9; ax /= n; ay /= n; a = px * ax + py * ay; bx, by, bz = ay * uz, -ax * uz, ax * uy - ay * ux; b = px * bx + py * by + pz * bz; th = math.atan2(a, b); r = math.hypot(a, b); h = clamp(t / L, 0., 1.)
    hang = .020 * h * h * max(math.cos(th), 0.) ** 2                                                          # wider toward the wrist, and it hangs
    rr = .070 + .010 * h + hang + (.0030 * math.sin(th * 3 + 2 * math.sin(h * 5)) + .0010 * math.sin(th * 11 + 9 * h)); q = r - rr
    d2 = max(q, max(-t, t - L + .030 * math.cos(th))); d2 = max(d2, -max(r - rr + .011, L * .70 - t))
    return min(smin(d1, d2, .05) if h < .6 else d2, d1) * .8
@njit(fastmath=True, cache=True)
def scene(x, y, z, P, B, Q, HP):
    d = 1e9; m = -1
    if P[IX_near] > 0:
        q, k = CL.hand(x, y, z, HP); d = q * .92; m = 28 if k == 0 or k == 4 else 29 if k == 1 else 30
        q = min(ln(x - HP[ARM0 + 3], y - HP[ARM0 + 4], z - HP[ARM0 + 5]) - .52, 1e9)
        if q < d:
            if q > .08: d = q
            else:
                q = sleeve(x, y, z, HP[ARM0:])
                if q < d: d = q; m = 31
    if P[IX_nrib] > 0:
        q, k, s, n = ribs(x, y, z, P, B, Q)
        if q * .85 < d: d = q * .85; m = 19
    q = ln(x - P[9], y - P[10], z - P[11] - .15) - .30
    if q < d:
        if q > .1: d = q
        else:
            q, mm = CV.lamp(x - P[9], y - P[10], z - P[11], P)
            if q < d: d = q; m = mm
    q = cyl(x - P[9], y - P[10], z - P[11] + .30, .21 - .012 * abs(math.sin(math.atan2(y - P[10], x - P[9]) * 8)), .30, .015)
    if q < d: d = q; m = 25
    if P[13] > 0:
        q = ln(x - P[14], y - P[15] - .2, z - P[16]) - .55
        if q < d:
            if q > .1: d = q
            else:
                q, mm = CV.hand(x - P[14], y - P[15], z - P[16], P)
                if q < d: d = q; m = mm
    if P[20] > 0:
        q = ln(x - P[17], y - P[18], z - .7) - 1.15
        if q < d:
            if q > .15: d = q
            else:
                X, Y, Z = to_head(x, y, z, P); s = P[5]; b = ln(X, Y, Z - .1) - 3.1
                if b * s < d:
                    if b > .5: d = b * s
                    else:
                        q, mm = head(X, Y, Z, P)
                        if q * s < d: d = q * s; m = mm
                        q, mm = CV.hat(X, Y, Z)
                        if q * s < d: d = q * s; m = mm
                q = body(x, y, z, P)
                if q < d: d = q; m = 13
    return d, m
@njit(fastmath=True, cache=True)
def phase(x, y, z, nx, ny, nz, m, P, B, Q, HP):
    """-> which engraved line; what the light is multiplied by; what the thing shines by itself"""
    if m == 19:
        q, k, s, n = ribs(x, y, z, P, B, Q); u = B[k, RM]; yy = y - B[k, RY]; D = max(y - P[IX_camy], 0.); f = math.exp(-max(D - 3., 0.) / 13.)
        front = clamp(-ny, 0., 1.); seg = (1 - s) * 11.66; j = abs(seg - math.floor(seg) - .5); o = B[k, RFLAT]; cut = 1. if j < .485 - .020 * abs(o) else .25 * (1 - abs(o))
        if u < 1 and abs(math.sin((math.atan2(z - ZC, x) - B[k, RJ]) * 1.5)) < .046 * (1 - wave(u * 2.5)): cut = 0.                              # broken at three joints, as the rings of the tunnel are
        glow = (.33 + .27 * front ** .7) * f * cut
        if o != 0: glow = glow * (1 - abs(o)) + abs(o) * (.6 if o > 0 else .4) * cut
        w = P[IX_dusk] * u; return (n - yy * .55) * 46, w * (.45 + .55 * f), glow * (1 - w)
    if m == 18: return math.hypot(x - P[9], y - P[10]) * 16 + 1.1 * vn(x * 1.2, y * 1.2) if y < 500 else y * .02, wave((P[IX_sand] - .05 - clamp(y - P[IX_camy], 0., 40.) * .032) / .9) * P[IX_gnd], 0.
    if m == 20: return z * .16 + 2.0 * vn(x * .01, y * .01), P[IX_dusk], 0.
    if m == 13: bx, by = x - P[17], y - P[18]; return z * 46 + 1.5 * math.sin(math.atan2(bx, by) * 9) * .8 + math.hypot(bx, by) * 26, 1., 0.
    if m in (10, 24, 15, 22, 23, 14, 11, 12):
        if m == 10 and math.hypot(x - P[14], y - P[15]) < .3 and P[13] > 0 and z < P[2] - .3: return (y * .8 + z * .5 + x * .12) * 420, 1., 0.
        X, Y, Z = to_head(x, y, z, P)
        if m == 14: return math.atan2(X, -(Y - .1)) * 24 + .6 * math.sin(Z * 1.3), 1., 0.
        if m == 11 or m == 12: r = math.hypot(X, Y + .05); return r * 13 if (Z < .72 and r > .8) else (Z * 12 + X * 2), 1., 0.
        lp = P[IX_lips]; alb = 1.
        if m == 10 and lp > 0 and Y > .4 and Z < -.5:                                                                                        # between lips that have parted it is dark
            e = abs(X) / (.215 - .02 * lp)
            if e < 1: alb = 1 - .97 * clamp(((.031 - .028 * e * e) * lp - abs(Z + .684 - .022 * e * e)) / .010 + .5, 0., 1.) * min(lp * 2, 1.)
        return (Z * 1.0 - Y * .42 + .10 * abs(X)) * 34, alb, 0.
    if m == 21: return z * 500, 1., 0.
    if m >= 28 and m <= 30: return CL.hand_phase(x, y, z, nx, ny, nz, 0 if m == 28 else 1 if m == 29 else 3, HP), 1., 0.
    if m == 31: A = ARM0; ux, uy, uz = HP[A + 6] - HP[A + 3], HP[A + 7] - HP[A + 4], HP[A + 8] - HP[A + 5]; return ((x - HP[A + 3]) * ux + (y - HP[A + 4]) * uy + (z - HP[A + 5]) * uz) / ln(ux, uy, uz) * 150 + z * 60, 1., 0.
    if m == 16: return z * 300 + math.hypot(x - P[9], y - P[10]) * 200, 1., 0.
    if m == 25: return math.atan2(y - P[10], x - P[9]) * 14 if nz < .7 else math.hypot(x - P[9], y - P[10]) * 160, 1., 0.
    return z * 40, 1., 0.
# ------------------------------------------------------------------ light. burin.light, and the band of heights (sines) it is let out through, and a material it does not reach (-n: it reaches only materials from n on; 100 + n: only those before n)
def light(kind, pos, power, cls, reach=1.0, aim=(0, 0, -1), cone=(180, 181), skip=-1, near=0.0, gate=(-2., 2.), soft=.02, but=-9): return [*burin.light(kind, pos, power, cls, reach, aim, cone, skip, near), gate[0], gate[1], soft, but]
@njit(fastmath=True, cache=True)
def ground(x, y, P):
    """how high the sand is (coven.land, as a height)"""
    r = math.hypot(x, y); h = 0. if P[IX_sand] >= 9 else -1.5 * (1 - sand(y, P))
    if r < 42: h += (.05 * vn(x * .9, y * .9) + .018 * vn(x * 4.1, y * 4.1) + .5 * vn(x * .05 + 3, y * .05) - .27) * clamp(r * .5 - .2, .12, 1.) * clamp((42 - r) / 14, 0., 1.)
    return h
@njit(parallel=True, fastmath=True, cache=True)
def fill(g, nx, ny, nz, P, B, Q, HP):
    """what is certainly free round the middle of every cell of a box: most steps of a ray are then one look in a table. g: corner x, y, z, cell"""
    G = np.empty((nx, ny, nz), np.float32); h = g[3]
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz): G[i, j, k] = scene(g[0] + (i + .5) * h, g[1] + (j + .5) * h, g[2] + (k + .5) * h, P, B, Q, HP)[0] - .867 * h
    return G
@njit(fastmath=True, inline='always')
def free(x, y, z, G, g):
    i, j, k = int((x - g[0]) / g[3]), int((y - g[1]) / g[3]), int((z - g[2]) / g[3])
    return G[i, j, k] if 0 <= i < G.shape[0] and 0 <= j < G.shape[1] and 0 <= k < G.shape[2] else 0.
@njit(fastmath=True, inline='always')
def slab(x, y, z, dx, dy, dz, G, g):
    a, b = 0., 1e9
    for o, d, lo, hi in ((x, dx, g[0], g[0] + g[3] * G.shape[0]), (y, dy, g[1], g[1] + g[3] * G.shape[1]), (z, dz, g[2], g[2] + g[3] * G.shape[2])):
        if abs(d) < 1e-9:
            if o < lo or o > hi: return 1e9, -1e9
            continue
        u, v = (lo - o) / d, (hi - o) / d; a = max(a, min(u, v)); b = min(b, max(u, v))
    return (a, b) if b > a else (1e9, -1e9)
@njit(fastmath=True, inline='always')
def about(x, y, z, G, g):
    """the distance as the table has it, between its cells"""
    u, v, w = clamp((x - g[0]) / g[3] - .5, 0., G.shape[0] - 1.001), clamp((y - g[1]) / g[3] - .5, 0., G.shape[1] - 1.001), clamp((z - g[2]) / g[3] - .5, 0., G.shape[2] - 1.001); i, j, k = int(u), int(v), int(w)
    u -= i; v -= j; w -= k
    return ((G[i, j, k] * (1 - u) + G[i + 1, j, k] * u) * (1 - v) + (G[i, j + 1, k] * (1 - u) + G[i + 1, j + 1, k] * u) * v) * (1 - w) + ((G[i, j, k + 1] * (1 - u) + G[i + 1, j, k + 1] * u) * (1 - v) + (G[i, j + 1, k + 1] * (1 - u) + G[i + 1, j + 1, k + 1] * u) * v) * w + .867 * g[3]
SLOPE = .22                                                                                 # the sand is nowhere steeper
@njit(fastmath=True, cache=True)
def ray(i, j, W, H, C, P, B, Q, HP, L, far, amb, eps, G, g):
    """one point of the picture -> material, tone, line, whose light, how far. burin.trace, but that the things are walked through a table of free space, and the sand is a height and is met by its slope"""
    sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; land = P[22] > 0; tight = .6 * g[3]
    dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
    n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t = 0.02; m = -1; ta, tb = slab(C[0], C[1], C[2], dx, dy, dz, G, g); low = land and dz < SLOPE; fall = SLOPE - dz
    for _ in range(500):
        x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; st = 1e9
        if low:
            f = z - .33
            if f < .5:
                f = z - ground(x, y, P)
                if f < eps * t * .5 + 1e-5: m = 18; break
            st = f / fall
        if ta <= t <= tb:
            f = free(x, y, z, G, g)
            if f > tight: st = min(st, f)
            else:
                d, mm = scene(x, y, z, P, B, Q, HP)
                if d < eps * t + 1e-5: m = mm; break
                st = min(st, d * .82)
        elif t < ta < 1e8: st = min(st, ta - t + 1e-4)
        elif not low or (z - C[2] < 0 and x * x + y * y > 1800): break
        t += st
        if t > 400: break
    flat = False
    if m < 0 and land:
        t = -(C[2] - P[IX_lv]) / dz if dz < 0 else 1e9
        if t < far * 3: m = 18; flat = True
        if P[22] > 1 and dy > 0 and -.01 < dz < .047:
            q = max((1000 - C[1]) / dy, 0.); e = min(t, far)
            for _ in range(140):
                if q > e: break
                d = CV.mesas(C[0] + dx * q, C[1] + dy * q, C[2] + dz * q)
                if d < eps * q: m = 20; t = q; flat = False; break
                q += d * .82
    if m < 0: return -1, 0., 0., -1, 1e9
    x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = max(4e-4, t * eps * 1.5)
    if flat: nx = ny = 0.; nz = 1.
    elif m == 18: h = ground(x, y, P); e = max(e, .004); nx = (h - ground(x + e, y, P)) / e; ny = (h - ground(x, y + e, P)) / e; nz = 1.; n = ln(nx, ny, nz); nx /= n; ny /= n; nz /= n; z = h
    elif m == 20: a = CV.mesas(x, y, z); nx = CV.mesas(x + e, y, z) - a; ny = CV.mesas(x, y + e, z) - a; nz = CV.mesas(x, y, z + e) - a; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n
    else:
        a = scene(x + e, y - e, z - e, P, B, Q, HP)[0]; b = scene(x - e, y - e, z + e, P, B, Q, HP)[0]; c = scene(x - e, y + e, z - e, P, B, Q, HP)[0]; h = scene(x + e, y + e, z + e, P, B, Q, HP)[0]
        nx, ny, nz = a - b - c + h, -a - b + c + h, -a + b - c + h; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n
    F, alb, glow = phase(x, y, z, nx, ny, nz, m, P, B, Q, HP)
    if alb <= 0: return m, glow, F, -1, t
    oc = 0.; w = 1.; s = .02 * (1 + min(t, 30) * .3); inside = m != 20 and not flat
    if inside:
        for q in range(1, 5):
            hh = s * q * 1.6; X, Y, Z = x + nx * hh, y + ny * hh, z + nz * hh; d = 1e9
            if free(X, Y, Z, G, g) < hh:
                d = about(X, Y, Z, G, g)
                if d < 1.2 * g[3]: d = scene(X, Y, Z, P, B, Q, HP)[0]
            if land and m != 18: d = min(d, (Z - .0) * .85 if Z < .5 else 1e9)
            oc += max(hh - d, 0.) / hh * w; w *= .6
    ao = clamp(1 - .45 * oc, 0.15, 1.); tone = amb * ao * (.65 + .35 * nz); best = .0; cls = -1
    for l in range(L.shape[0]):
        q = L[l]
        if q[4] <= 0 or q[17] == m or (q[17] < -10 and m < -q[17]) or (q[17] > 100 and m >= q[17] - 100): continue
        if q[0] == 0: lx, ly, lz, D = q[1], q[2], q[3], far * .5; at = 1.
        else:
            lx, ly, lz = q[1] - x, q[2] - y, q[3] - z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D; at = 1. / (1. + (D / q[6]) ** 2); co = -(lx * q[7] + ly * q[8] + lz * q[9])
            if co < q[11]: continue
            if q[10] > q[11]: at *= clamp((co - q[11]) / (q[10] - q[11]), 0., 1.)
            if q[14] > -1.5 or q[15] < 1.5: at *= clamp((-lz - q[14]) / q[16] + .5, 0., 1.) * clamp((q[15] + lz) / q[16] + .5, 0., 1.)
        nl = nx * lx + ny * ly + nz * lz
        if nl <= 0: continue
        v = q[4] * at * nl
        if v < .01: continue
        sh = 1.; ox, oy, oz = x + nx * e * 3, y + ny * e * 3, z + nz * e * 3; sa, sb = slab(ox, oy, oz, lx, ly, lz, G, g); s = max(.004, 4 * e, sa); sb = min(sb, D - q[13])
        for _ in range(160):
            if s > sb: break
            X, Y, Z = ox + lx * s, oy + ly * s, oz + lz * s; f = free(X, Y, Z, G, g)
            if f > tight:
                if 26 * f < s * sh: sh = min(sh, 26 * about(X, Y, Z, G, g) / s)
                s += f; continue
            d, mm = scene(X, Y, Z, P, B, Q, HP)
            if d < .0006 + e * .2:
                if mm != q[12]: sh = 0.; break
                d = .02
            if mm != q[12]: sh = min(sh, 26 * d / s)
            s += max(d * .9, .003 + e)
        v *= clamp(sh, 0., 1.) * (.5 + .5 * ao); tone += v
        if v > best: best = v; cls = int(q[5])
    return m, tone * alb + glow, F, cls if best > .3 * tone else -1, t
@njit(parallel=True, fastmath=True, cache=True)
def trace(W, H, C, P, B, Q, HP, L, far, amb, eps, D0, D1, DX, DY, G, g, quick):
    """every sample inside the ellipse D (middle, half axes). quick: every second one each way is traced; between four that agree the rest are laid by a ruler, and only where they do not agree is anything traced again"""
    M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); K = np.full((H, W), -1, np.int8); Z = np.full((H, W), 1e9, np.float32); st = 2 if quick else 1
    for jj in prange((H + st - 1) // st):
        j = jj * st
        for i in range(0, W, st):
            if ((i - D0) / (DX + 3.)) ** 2 + ((j - D1) / (DY + 3.)) ** 2 > 1: continue
            M[j, i], T[j, i], F[j, i], K[j, i], Z[j, i] = ray(i, j, W, H, C, P, B, Q, HP, L, far, amb, eps, G, g)
    if not quick: return M, T, F, K, Z
    for j in prange(H):
        for i in range(W):
            oi, oj = i & 1, j & 1
            if not (oi or oj) or ((i - D0) / (DX + 3.)) ** 2 + ((j - D1) / (DY + 3.)) ** 2 > 1: continue
            i0, i1, j0, j1 = i - oi, i + oi, j - oj, j + oj; ok = i1 < W and j1 < H
            if ok:
                m = M[j0, i0]; k = K[j0, i0]; ok = M[j0, i1] == m and M[j1, i0] == m and M[j1, i1] == m and K[j0, i1] == k and K[j1, i0] == k and K[j1, i1] == k
                if ok and m >= 0:
                    a, b, c, d = T[j0, i0], T[j0, i1], T[j1, i0], T[j1, i1]; ok = max(max(a, b), max(c, d)) - min(min(a, b), min(c, d)) < .07; a2, b2, c2, d2 = Z[j0, i0], Z[j0, i1], Z[j1, i0], Z[j1, i1]
                    if ok: e, f, u, v = F[j0, i0], F[j0, i1], F[j1, i0], F[j1, i1]; ok = max(max(e, f), max(u, v)) - min(min(e, f), min(u, v)) < 6. and max(max(a2, b2), max(c2, d2)) < 1.15 * min(min(a2, b2), min(c2, d2))
                    if ok: M[j, i] = m; K[j, i] = k; T[j, i] = (a + b + c + d) * .25; F[j, i] = (e + f + u + v) * .25; Z[j, i] = (a2 + b2 + c2 + d2) * .25
            if not ok: M[j, i], T[j, i], F[j, i], K[j, i], Z[j, i] = ray(i, j, W, H, C, P, B, Q, HP, L, far, amb, eps, G, g)
    return M, T, F, K, Z
