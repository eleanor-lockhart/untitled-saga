"""Bullet time: what my shots share. The bridge in the dark, the one thread of light, rings and sheets of glass hung in the air, and the slow clock.

    thread(img, Z, cam, a, b, ...)      the shot: one straight line of C from a (its root, white) to b (its head, a little white dart), thin, hidden by what is before it
    rings(M, T, F, K, Z, cam, rows, L)  metal rings: rows of place, axis, radius, thickness (as crew5.hoops gives them)
    sheet(M, T, F, K, Z, cam, X, t, f, m)   a curved surface given as a grid of points [i, j, 3] with a tone and a phase at each
    edge(M, T, F, K, Z, cam, d=, at=)   a hard edge of light on people, heads too, on the side that faces the light
    crawl(t, hit)                       seconds that have passed for the things, when the shot has struck at `hit`: a quick start, then nearly nothing"""
import sys, math, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[3]
for q in (ROOT / 'saga/dock', ROOT / 'saga/dock/common', ROOT / 'saga', ROOT / 'saga/kit'):
    if str(q) not in sys.path: sys.path.insert(0, str(q))
import crimson, old; old.use('alison/common')
import numpy as np, cv2, burin, beads, clock
from clock import cue, VENT, PLACE
from numba import njit, prange
from burin import Cam, light, ln, clamp, smin, smax, ell, cap, box, cyl
from ease import sm, mix, two, keys
A_ = np.array
FLOOR, WALL, FRAME, DESK, GLOWM, TRIMM, LAMPM, TUN, STEELM, DARKM, GLASS, CAPM_, BANDM, SLAT, HOLLOW = range(15)
MINE = {FLOOR: [0, 1, 2, 3], WALL: [0, 0, 1, 2], FRAME: [0, 0, 1, 2], DESK: [0, 0, 1, 2], GLOWM: [1, 11, 12], TRIMM: [0, 1, 8, 9], LAMPM: [14, 15], TUN: [0, 1, 2, 3, 3], STEELM: [0, 1, 8, 9, 10], DARKM: [0, 0, 1, 8], GLASS: [0, 4, 11, 12, 10], CAPM_: [0, 1, 2, 8], BANDM: [1, 11, 12], SLAT: [0, 0, 1, 2, 8], HOLLOW: [0, 0], 28: beads.RAMPS[28], 29: beads.RAMPS[29]}
OWNS = [FLOOR, WALL, FRAME, DESK, GLOWM, LAMPM, TUN, GLASS, BANDM, HOLLOW, 28, 29]
def unit(v): v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-12)
def crawl(t, hit, jump=.16, a=2.0, creep=.012): q = max(t - hit, 0.); return jump * (1 - math.exp(-a * q)) + creep * q
def arc(c, R, az, h, look=None, mm=32, roll=0.):
    """a camera on a circle round c: az degrees, 0 looks towards +y (the window), 90 looks towards -x; h: its height over c"""
    a = math.radians(az); d = A_([-math.sin(a), math.cos(a), 0]); return Cam(A_(c, float) - d * R + A_([0, 0, h]), c if look is None else look, mm, roll)
# ------------------------------------------------------------------ the bridge, in the dark: only its large planes (metres of saga/alison/deck/film.py)
@njit(fastmath=True)
def room(x, y, z):
    d = z; m = FLOOR; u = x / 1.2; e = abs(u - math.floor(u) - .5) * 1.2; v = y / 1.2; e = max(e, abs(v - math.floor(v) - .5) * 1.2); d += .012 * clamp((e - .585) * 200, 0., 1.)
    q = min(4.2 - abs(x), 3.15 - z); q = min(q, (4.2 - abs(x) + 3.15 - z) * .7071 - .55); d = max(d, y - 4.25); q = min(max(q, y - 4.15), y + 4.4)
    if q < d: d = q; m = WALL
    q = max(abs(y - 4.0) - .16, -box(x, y - 4., z - 1.78, 3.55, 1., .86, .22)); q = min(q, max(max(abs(abs(x) - 1.25) - .045, abs(y - 4.0) - .10), abs(z - 1.78) - .95))
    if q < d: d = q; m = FRAME
    q = box(x, y - 3.45, z - .42, 3.4, .38, .42, .06); q = max(q, -(3.10 + (z - .1) * .22 - y) * .97)
    if q < d: d = q; m = DESK
    return d, m
@njit(fastmath=True)
def room_phase(x, y, z, m):
    if m == FLOOR: return math.hypot(x, y - 1) * 26
    return z * 30 if m in (WALL, FRAME) else z * 40 + y * 20
def tunnel(t, k=.75, v=1.5, dist=7.5):
    """outside the long window: the wall of the tunnel, going by (nearly standing still: give it a slow t). k: how bright"""
    def sky(M, T, F, K, Z, cam):
        h, w = M.shape; b = M < 0
        if not b.any(): return
        r = burin.rays(cam, w, h); s = (4. + dist - cam.eye[1]) / np.maximum(r[..., 1], 1e-3); X = cam.eye[0] + r[..., 0] * s; Zz = cam.eye[2] + r[..., 2] * s; pool = np.exp(-((X - 1.5) / 6.5) ** 2); X = X + v * t; c = X + .085 * (Zz + 1.5) ** 2; u = c / 5.2; f = u - np.floor(u); n = np.floor(u); rg = np.clip(f * 1.05, 0, 1)
        a = c * .75 + Zz * .55; q = (Zz * .8 - c * .16) / 1.15 + .13 * n; row = np.floor(q); g = q - row; ln1 = a / 3.1 + .37 * row; kk = np.floor(ln1); e = ln1 - kk; gouge = np.clip(1 - np.abs(g - .5 - .30 * (e - .5)) * 9, 0, 1) * np.clip(np.sin(np.pi * np.clip(e * 1.35, 0, 1)) * 2.2, 0, 1)
        tt = (.22 + .62 * np.sin(np.pi * rg ** .7) ** .9) * (.42 + .75 * pool) - .42 * gouge - .5 * (f > .955); M[b] = TUN; T[b] = np.clip(tt * k, .03, .93)[b]; F[b] = (Zz * 8 + 2.2 * np.sin(rg * 3))[b]; K[b] = -1; Z[b] = np.minimum(Z[b], 60.)
    return sky
# ------------------------------------------------------------------ the thread
@njit(parallel=True, fastmath=True, cache=True)
def _thread(img, Z, C, p, q, r, lo, hi, root, dart, ink, lin, c0, c1, through):
    """p, q: right, up, away of both ends"""
    H, W = Z.shape; f = C[12] * W; x0, y0, x1, y1 = W / 2 + f * p[0] / p[2], H / 2 - f * p[1] / p[2], W / 2 + f * q[0] / q[2], H / 2 - f * q[1] / q[2]; i0, i1 = 1 / p[2], 1 / q[2]; ux, uy = x1 - x0, y1 - y0; L = math.sqrt(ux * ux + uy * uy) + 1e-6; ux /= L; uy /= L; S = math.sqrt((q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 + (q[2] - p[2]) ** 2); pad = hi * 3.4 + ink + 2
    for j in prange(max(int(min(y0, y1) - pad), 0), min(int(max(y0, y1) + pad) + 1, H)):
        y = j + .5; a, b = min(x0, x1) - pad, max(x0, x1) + pad
        if abs(uy) > 1e-4: c = x0 + (y - y0) * ux / uy; e = pad / abs(uy) + 1; a, b = max(a, c - e), min(b, c + e)
        for i in range(max(int(a), 0), min(int(b) + 1, W)):
            x = i + .5; s = (x - x0) * ux + (y - y0) * uy; v = abs((x - x0) * uy - (y - y0) * ux); k = clamp(s / L, 0., 1.); o = max(s - L, -s, 0.); v = math.sqrt(v * v + o * o); iz = i0 + (i1 - i0) * k; d = 1 / iz; u = k * i1 / iz * S                                # metres from the root
            sx, sy = (x - W / 2) / f, (H / 2 - y) / f
            hid = d * math.sqrt(1 + sx * sx + sy * sy) > Z[j, i] + .004
            if hid and through <= 0: continue
            w = clamp(r * f / d, lo, hi); e = S - u; w0 = w * max(1 - u / root, 0.) if root > 0 else 0.
            if dart > 0 and e < dart: g = e / dart; w *= (1 + 1.9 * math.sin(3.1416 * min(g * 1.0, 1.)) ** .8) * min(1., .25 + g * 5); w0 = w * .72
            A = clamp(w - v + .5, 0., 1.); B = clamp(w + ink - v + .5, 0., 1.); D = clamp(w0 - v + .5, 0., 1.)
            if hid: A *= through; B *= through; D = 0.
            for c in range(3): z = img[j, i, c] * (1 - B) + lin[0, c] * B; z = z * (1 - A) + lin[c1, c] * A; img[j, i, c] = z * (1 - D) + lin[c0, c] * D
def thread(img, Z, cam, a, b, r=.0013, lo=1.15, hi=4.2, root=1.1, dart=.05, ink=1.3, reg=12, through=0.):
    """a, b: world. r: half its thickness, metres; but never under lo nor over hi pixels at 1920. root: how many metres of it have a white heart, thinning out. dart: how long its head is (0: none)"""
    C = cam.row(); g = lambda v: A_([(A_(v, float) - C[:3]) @ C[6:9], (A_(v, float) - C[:3]) @ C[9:12], (A_(v, float) - C[:3]) @ C[3:6]]); p, q = g(a), g(b); n = .05
    if p[2] < n and q[2] < n: return
    cut = 0.
    if p[2] < n: k = (n - p[2]) / (q[2] - p[2]); cut = np.linalg.norm(q - p) * k; p = p + (q - p) * k
    if q[2] < n: q = q + (p - q) * (n - q[2]) / (p[2] - q[2]); dart = 0.
    s = Z.shape[1] / 1920.; _thread(img, Z, C, p, q, r, lo * s, hi * s, max(root - cut, 0.), dart, ink * s, burin.LIN, 10, reg, through)
# ------------------------------------------------------------------ the porcelain face
def speck(M, T, F, K, base=192):
    """the net of the steward's porcelain half leaves one dark cell beside the end of the mouth: what is dark and has nothing but glaze round it is glazed over. After the heads, before engraving. base: where his materials begin (crew5.ACT 192, act5.SLOT 64)"""
    glaze, gap = base + 16, base + 18; n, lab, st, _ = cv2.connectedComponentsWithStats((M == gap).astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, w, h, _a = st[i]; s = slice(max(y - 2, 0), y + h + 2), slice(max(x - 2, 0), x + w + 2); q = lab[s] == i; o = ~q
        if (M[s][o] == glaze).all(): T[s][q] = np.median(T[s][o]); F[s][q] = np.median(F[s][o]); K[s][q] = K[s][o][0]; M[s][q] = glaze
# ------------------------------------------------------------------ rings, sheets
def rings(M, T, F, K, Z, cam, rows, L, mat=STEELM, amb=.10, nl=1.6, n=44):
    """rows: place x y z, axis x y z, radius, thickness (its half). Round bars bent to a circle; ruled along"""
    from people import ribbons
    rows = np.atleast_2d(A_(rows, float))
    if not len(rows): return
    a = np.linspace(0, 2 * math.pi, n + 1); P, R = [], []
    for q in rows:
        x = unit(q[3:6]); u = unit(np.cross(x, (.31, .17, .93))); v = np.cross(x, u); P.append(q[:3] + q[6] * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v)); R.append(np.full(n + 1, q[7]))
    k = len(rows); ribbons(M, T, F, K, Z, cam.row(), A_(P), A_(R), np.ones((k, n + 1)), np.full(k, mat) if np.isscalar(mat) else A_(mat), A_(L, float), amb, nl)
@njit(parallel=True, fastmath=True, cache=True)
def _sheet(M, T, F, K, Z, C, X, tt, ff, m, seen, glass):
    H, W = M.shape; f = C[12] * W; I, J, _ = X.shape; S = np.zeros((I, J, 3))
    for i in range(I):
        for j in range(J):
            a, b, c = X[i, j, 0] - C[0], X[i, j, 1] - C[1], X[i, j, 2] - C[2]; d = a * C[3] + b * C[4] + c * C[5]; S[i, j, 2] = d; d = max(d, .02); S[i, j, 0] = W / 2 + f * (a * C[6] + b * C[7] + c * C[8]) / d; S[i, j, 1] = H / 2 - f * (a * C[9] + b * C[10] + c * C[11]) / d
    B = 48
    for q in prange(B):
        y0, y1 = q * H // B, (q + 1) * H // B
        for i in range(I - 1):
            for j in range(J - 1):
                if not seen[i, j]: continue
                for h in range(2):
                    a, b, c = ((i, j), (i + 1, j), (i, j + 1)) if h == 0 else ((i + 1, j + 1), (i, j + 1), (i + 1, j)); p0, p1, p2 = S[a[0], a[1]], S[b[0], b[1]], S[c[0], c[1]]
                    if min(p0[2], p1[2], p2[2]) < .04: continue
                    ar = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
                    if abs(ar) < 1e-9: continue
                    for y in range(max(int(min(p0[1], p1[1], p2[1]) - .5), y0), min(int(max(p0[1], p1[1], p2[1]) + .5) + 1, y1)):
                        for x in range(max(int(min(p0[0], p1[0], p2[0]) - .5), 0), min(int(max(p0[0], p1[0], p2[0]) + .5) + 1, W)):
                            u, v = x + .5, y + .5; w0 = ((p1[0] - u) * (p2[1] - v) - (p1[1] - v) * (p2[0] - u)) / ar; w1 = ((p2[0] - u) * (p0[1] - v) - (p2[1] - v) * (p0[0] - u)) / ar; w2 = 1 - w0 - w1
                            if min(w0, w1, w2) < -1e-4: continue
                            w0 /= p0[2]; w1 /= p1[2]; w2 /= p2[2]; g = w0 + w1 + w2; d = 1 / g; sx, sy = (u - W / 2) / f, (H / 2 - v) / f; r = d * math.sqrt(1 + sx * sx + sy * sy)
                            if r >= Z[y, x]: continue
                            tn = (w0 * tt[a[0], a[1]] + w1 * tt[b[0], b[1]] + w2 * tt[c[0], c[1]]) * d
                            if glass > 0 and tn < glass: continue                                  # what is clear in the glass is not there
                            M[y, x] = m; Z[y, x] = r; K[y, x] = -1; T[y, x] = tn; F[y, x] = (w0 * ff[a[0], a[1]] + w1 * ff[b[0], b[1]] + w2 * ff[c[0], c[1]]) * d
def sheet(M, T, F, K, Z, cam, X, t, f, m, seen=None, glass=0.):
    X = np.asarray(X, float); s = np.ones((X.shape[0], X.shape[1]), np.bool_) if seen is None else seen; _sheet(M, T, F, K, Z, cam.row(), X, np.asarray(t, float), np.asarray(f, float), m, s, glass)
@njit(parallel=True, fastmath=True, cache=True)
def _edge(M, T, K, Z, C, dx, dy, dz, pw, reg, hard, near, reach, ok):
    H, W = M.shape; f = C[12] * W; o = np.zeros((H, W), np.float32); a = max(1, W // 1300)
    for j in prange(a, H - a):
        for i in range(a, W - a):
            m = M[j, i]
            if m < 32 or not ok[m]: continue
            z = Z[j, i]; l, r_, u, d = z - Z[j, i - a], Z[j, i + a] - z, z - Z[j - a, i], Z[j + a, i] - z; lim = z * .05; gx = l if abs(l) < abs(r_) else r_; gy = u if abs(u) < abs(d) else d
            if abs(gx) > lim or abs(gy) > lim: continue
            q = a * z / f; nx, ny, nz = gx / q, -gy / q, 1.; n = ln(nx, ny, nz); nx /= n; ny /= n; nz /= n                    # right, up, towards us: it turns away to the right where it gets farther to the right
            ex, ey, ez, g = dx, dy, dz, 1.
            if near: px, py = (i + .5 - W / 2) / f * z, (H / 2 - j - .5) / f * z; ex, ey, ez = dx - px, dy - py, z - dz; q = ln(ex, ey, ez) + 1e-6; ex /= q; ey /= q; ez = ez / q * .4; g = clamp(2 - q / reach, 0., 1.)
            o[j, i] = g * pw * clamp((nx * ex + ny * ey + nz * ez - hard) / (1 - hard) * 1.6, 0., 1.)
    for j in prange(H):
        for i in range(W):
            if o[j, i] > 0:
                if o[j, i] > T[j, i] and reg >= 0: K[j, i] = reg
                T[j, i] = max(T[j, i], o[j, i])
def edge(M, T, F, K, Z, cam, d=None, at=None, reach=1., power=.97, reg=12, hard=.35, only=None, but=()):
    """d: where the light is, as the picture has it (right, up, towards us); or at: a place in the world, whole up to reach metres, gone at twice that. Call it when people have their heads on: in sky= or extra=. only: a list of materials; but: some to leave out (hair)"""
    ok = np.ones(400, np.bool_) if only is None else np.isin(np.arange(400), list(only)); ok[list(but)] = False
    if at is None: v = unit(d); _edge(M, T, K, Z, cam.row(), v[0], v[1], v[2], power, reg, hard, False, 1., ok)
    else: v = A_(at, float) - cam.eye; _edge(M, T, K, Z, cam.row(), v @ cam.r, v @ cam.u, v @ cam.f, power, reg, hard, True, reach, ok)
BUCK, STRAP = 28, 29; BUCKLE = {BUCK: [10, 10], STRAP: [0, 1, 2]}
def buckle(M, T, F, K, Z, cam, p, size=1.12):
    """the white square buckle that closes Alison's collar, on a body of crew5: size and place as the face kit has it (36 mm, 156 mm under her eyes). Add BUCKLE to your ramps, BUCK to own; take the body's own one off"""
    from crew5 import head_at
    C, s = p['Cx'], p['s']; at = C @ (head_at(p) - p['chest']) / s; z = at[2] - .156; r_ = .066 + .45 * max(z - .150, 0.) + .008; P = lambda x, y, h: p['chest'] + (np.stack([x + 0. * h, y + 0. * h, h + 0. * x], -1) @ C) * s
    a = np.radians(np.linspace(-42, 42, 25))[None]; h = np.linspace(-.010, .010, 5)[:, None]; sheet(M, T, F, K, Z, cam, P(r_ * np.sin(a), (r_ + h * .45) * np.cos(a) - .012, z + h), np.broadcast_to(.42 + .30 * np.cos(a * 2), (5, 25)), np.broadcast_to(h * 900, (5, 25)), STRAP)
    k = size / 1000.
    for x, h, hx, hz in ((-15, 0, 3, 18), (15, 0, 3, 18), (0, 15, 18, 3), (0, -15, 18, 3), (0, 0, 14, 1.8)):
        u, v = np.meshgrid([x - hx, x + hx], [h - hz, h + hz]); sheet(M, T, F, K, Z, cam, P(u * k, r_ - .012 + .004 + v * k * .20, z + v * k), np.full((2, 2), .98), np.zeros((2, 2)), BUCK)
LIT, SHADE = 30, 31; LAMPS = {LIT: [1, 14, 14, 15], SHADE: [0, 1, 2, 8]}
def lamp5(M, T, F, K, Z, cam, hook, at, bow=(0, 0, 0), size=1.):
    """a hanging lamp of the bridge: a dish of dark tin on a cable from `hook` in the ceiling, a bulb (F) in it, its rim and inside E, a cage of wire before it. at: where the bulb is; bow: how far the cable's middle hangs out. Add LAMPS to your ramps, LIT to own"""
    from people import ribbons
    hook, at = A_(hook, float), A_(at, float); a = unit(at - hook); b = unit(np.cross(a, (.1, 1, .05))); c = np.cross(a, b); q = np.linspace(0, 2 * math.pi, 49); C, S_ = np.cos(q)[None, :, None], np.sin(q)[None, :, None]; k = size
    turn_ = lambda r, h: at + (a[None, None] * A_(h)[:, None, None] + (b * C + c * S_) * A_(r)[:, None, None]) * k
    pr = A_([(.020, -.135), (.034, -.125), (.040, -.100), (.075, -.070), (.125, -.030), (.170, .022), (.172, .030)]); u = np.linspace(0, 1, len(pr)); v = np.linspace(0, 1, 26); R, h = np.interp(v, u, pr[:, 0]), np.interp(v, u, pr[:, 1])
    X = turn_(R, h); nr = np.cross(np.gradient(X, axis=1), np.gradient(X, axis=0)); nr /= np.linalg.norm(nr, axis=2, keepdims=True) + 1e-12; out = (nr * (X - at)).sum(2); nr *= np.sign(out.mean() + 1e-9); vw = cam.eye - X; vw /= np.linalg.norm(vw, axis=2, keepdims=True); rim = 1 - np.abs((nr * vw).sum(2)); sheet(M, T, F, K, Z, cam, X, np.clip(.18 + .55 * rim ** 2 + .25 * (nr @ A_([-.5, -.3, .8])), .02, .9), np.broadcast_to((v * 9)[:, None], X.shape[:2]), SHADE)
    sheet(M, T, F, K, Z, cam, turn_(np.maximum(R - .004, .001), h + .004), np.broadcast_to(np.clip(.97 - (R / .172)[:, None] ** 1.5 * .55, .3, .97), X.shape[:2]), np.broadcast_to((v * 9)[:, None], X.shape[:2]), LIT)
    w = np.linspace(0, math.pi, 15); sheet(M, T, F, K, Z, cam, turn_(.036 * np.sin(w) + 1e-5, -.020 - .040 * np.cos(w)), np.full((15, 49), .985), np.zeros((15, 49)), LIT)
    g = np.linspace(-1, 1, 25); wires = [at + (a[None] * (.030 + .075 * (1 - g ** 2) ** .6)[:, None] + (b * math.cos(o) + c * math.sin(o))[None] * (.170 * g)[:, None]) * k for o in (.4, .4 + math.pi / 3, .4 + 2 * math.pi / 3)]
    L = A_([light(1, tuple(at), .9, 14, .22, skip=-2)], float); ribbons(M, T, F, K, Z, cam.row(), A_(wires), np.full((3, 25), .0032 * k), np.ones((3, 25)), A_([SHADE] * 3), L, .25, 1.)
    rings(M, T, F, K, Z, cam, [(*(at + a * .030 * k), *a, .171 * k, .0060 * k)], L, mat=LIT, amb=.55)
    top = at - a * .130 * k; g = np.linspace(0, 1, 30); line = hook + (top - hook) * g[:, None] + A_(bow, float) * (np.sin(math.pi * g) * g ** .5)[:, None]; ribbons(M, T, F, K, Z, cam.row(), line[None], np.full((1, 30), .0060 * k), np.ones((1, 30)), A_([SHADE]), L, .42, 1.)
def project(cam, p, W, H): v = A_(p, float) - cam.eye; d = v @ cam.f; f = W * cam.mm / 36; return W / 2 + f * (v @ cam.r) / d, H / 2 - f * (v @ cam.u) / d, d
