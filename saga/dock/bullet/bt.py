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
# ------------------------------------------------------------------ the round screen, and its sweep that leaves the glass (A12)
@njit(parallel=True, fastmath=True)
def sweep(scene, who_, M, T, K, Z, C, V, S, N, X, Y, th, tail, line, lp, pw, reach, room_, folk, china, white):
    """what the sheet of light has touched: the half plane through the screen's axis, th on the clock (0 up, then to the right). Its edge is bright; behind it the light falls off over `tail` radians, on the room (material room_) and on people (folk; what is of `china` becomes white). line: how thick the sheet is, metres. lp: the lamp"""
    H, W = M.shape; f = C[12] * W; P = V[V.shape[0] - 1]; a = max(1, W // 1900); O = np.full((H, W), -1., np.float32); tau = 2 * math.pi; none = V[0]
    def at(i, j):
        sx, sy = (i + .5 - W / 2) / f, (H / 2 - j - .5) / f; q = Z[j, i] / math.sqrt(1 + sx * sx + sy * sy); return C[0] + (C[3] + C[6] * sx + C[9] * sy) * q, C[1] + (C[4] + C[7] * sx + C[10] * sy) * q, C[2] + (C[5] + C[8] * sx + C[11] * sy) * q
    for j in prange(a, H - a):
        for i in range(a, W - a):
            if M[j, i] < 0 or Z[j, i] > 40: continue
            x, y, z = at(i, j); vx, vy, vz = x - S[0], y - S[1], z - S[2]
            if vx * N[0] + vy * N[1] + vz * N[2] < .01: continue
            pa, pb = vx * X[0] + vy * X[1] + vz * X[2], vx * Y[0] + vy * Y[1] + vz * Y[2]; dd = th - math.atan2(pa, pb); dd -= tau * math.floor(dd / tau)
            if dd > tail: continue
            man = M[j, i] >= 32
            if man:                                                                    # heads and hair are not in the scene: their shape is in Z
                zz = Z[j, i]; l, r = Z[j, i - a], Z[j, i + a]; u, d = Z[j - a, i], Z[j + a, i]
                if abs(l - zz) < abs(r - zz): px, py, pz = at(i - a, j); hx, hy, hz = x - px, y - py, z - pz
                else: px, py, pz = at(i + a, j); hx, hy, hz = px - x, py - y, pz - z
                if abs(u - zz) < abs(d - zz): px, py, pz = at(i, j - a); kx, ky, kz = px - x, py - y, pz - z
                else: px, py, pz = at(i, j + a); kx, ky, kz = x - px, y - py, z - pz
                nx, ny, nz = hy * kz - hz * ky, hz * kx - hx * kz, hx * ky - hy * kx
            else: e = .012; q0 = scene(x + e, y - e, z - e, none)[0]; q1 = scene(x - e, y - e, z + e, none)[0]; q2 = scene(x - e, y + e, z - e, none)[0]; q3 = scene(x + e, y + e, z + e, none)[0]; nx, ny, nz = q0 - q1 - q2 + q3, -q0 - q1 + q2 + q3, -q0 + q1 - q2 + q3
            n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n; lx, ly, lz = lp[0] - x, lp[1] - y, lp[2] - z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D; nl = nx * lx + ny * ly + nz * lz; v = pw / (1 + (D / reach) ** 2) * (max(nl + .30, 0.) / 1.3 if man else .34 + .66 * max(nl, 0.)); O[j, i] = 0.
            if v < .02 or (nl < -.05 and not man): continue
            sh = 1.; s = .02; ox, oy, oz = x + nx * .008, y + ny * .008, z + nz * .008
            if man: s = .16                                                         # nobody shades himself: his edge is lit all along
            Q = V[who_(ox, oy, oz, lx, ly, lz, D, P, .04)]
            for _ in range(80):
                if s > D - .12: break
                q, m = scene(ox + lx * s, oy + ly * s, oz + lz * s, Q)
                if q < .0015: sh = 0.; break
                sh = min(sh, q / max(s / 40., .004)); s += max(q * .9, .006)
            if man: gx, gy, gz = C[0] - x, C[1] - y, C[2] - z; g = 1 - abs(nx * gx + ny * gy + nz * gz) / ln(gx, gy, gz); v = v * .8 + 1.5 * g ** 4 * clamp(nl * 3 + 1.2, 0., 1.)          # and a bright edge
            v = min(v, 1.) * clamp(sh, 0., 1.); u_ = 1 - dd / tail; w = v * (.62 * u_ ** .7 + .38 * math.exp(-dd / .15)) if man else v * (.33 * u_ ** .8 + .36 * math.exp(-dd / .42) + .31 * math.exp(-dd / .06))          # people keep the light longer than the room does
            if dd * math.sqrt(pa * pa + pb * pb) < line and sh > .2 and (not man or nl > .05): w = .995
            O[j, i] = w
    for j in prange(H):
        for i in range(W):
            if O[j, i] > .03 and O[j, i] > T[j, i] * .5 - .02: T[j, i] = O[j, i]; M[j, i] = (white if china[M[j, i]] else folk) if M[j, i] >= 32 else room_; K[j, i] = -1
    return O
def rimline(M, T, K, who, n, reg, side=(1, .35), power=.97, only=None):
    """one thin line of light along an outline, on the side `side` looks away from (right, down): who: True where it is him. n: how thick, pixels"""
    dx, dy = int(round(side[0] * n)), int(round(side[1] * n)); h, w = who.shape; q = np.zeros_like(who); y0, y1, x0, x1 = max(dy, 0), h + min(dy, 0), max(dx, 0), w + min(dx, 0); q[y0:y1, x0:x1] = who[y0 - dy:y1 - dy, x0 - dx:x1 - dx]; r = who & ~q
    if only is not None: r &= only
    T[r] = power; K[r] = reg; return r
def dial(M, T, F, K, Z, cam, S, N, X, Y, R, th, mats, tail=1.15, dots=()):
    """the round screen as a thing in the room: rings, marks, the hand with its tail. mats: dark, faint, ring, light. dots: [(clock angle, radius 0..1, how bright 0..1)]"""
    h, w = M.shape; f = w * cam.mm / 36; c = project(cam, S, w, h); r_ = f * R * 1.12 / c[2]; i0, i1, j0, j1 = max(int(c[0] - r_), 0), min(int(c[0] + r_) + 2, w), max(int(c[1] - r_), 0), min(int(c[1] + r_) + 2, h)
    if i1 <= i0 or j1 <= j0: return
    J, I = np.mgrid[j0:j1, i0:i1].astype(np.float32); sx, sy = (I + .5 - w / 2) / f, (h / 2 - J - .5) / f; d = cam.f + sx[..., None] * cam.r + sy[..., None] * cam.u; t = ((S - cam.eye) @ N) / (d @ N); p = cam.eye + d * t[..., None] - S; a, b = p @ X / R, p @ Y / R; r = np.hypot(a, b); z = t * np.sqrt(1 + sx * sx + sy * sy); px = c[2] / f / R      # one pixel, in radii
    s = slice(j0, j1), slice(i0, i1); ok = (z < Z[s]) & (r < 1.07); an = np.arctan2(a, b); lag = (th - an) % (2 * math.pi); m = np.full(r.shape, mats[1]); tn = np.clip(.90 - .34 * r * r, .3, .9).astype(np.float32); ph = b * R * 260
    m[r > 1.] = mats[0]
    line = lambda q, wd: np.abs(q) < max(wd, 1.0 * px)
    for q in (.30, .60, .90): m[line(r - q, .008)] = mats[2]
    m[line(r - 1.0, .014)] = mats[3]; q = np.abs((an / (math.pi / 6) + .5) % 1 - .5) * (math.pi / 6) * r; m[line(q, .010) & (r > .82) & (r < .90)] = mats[2]
    g = (an * 60) % 1; fan = (lag < tail) & (r < 1) & (np.abs(g - .5) * 2 < np.clip(1 - lag / tail, 0, 1) * .9); m[fan] = mats[2]; m[(lag * r < max(.022, 1.5 * px)) & (r < 1)] = mats[3]
    for q, u, k in dots:
        if k > .05: m[np.hypot(a - u * math.sin(q), b - u * math.cos(q)) < max(.020, 1.6 * px) * (.6 + .5 * k)] = mats[3] if k > .45 else mats[2]
    M[s][ok] = m[ok]; T[s][ok] = tn[ok]; F[s][ok] = ph[ok]; K[s][ok] = -1; Z[s][ok] = z[ok]
def collar_up(M, T, F, K, Z, cam, p, lights, mat, lining, size=1.12, gap=34., amb=.05, steep=.7, low=0.):
    """the young one's collar, turned up: a funnel round the neck, high behind, open before (the numbers of faces5's coat, a little larger). lights: [(direction to it, power)]; mat: its outside, lining: its inside"""
    from crew5 import head_at
    C, s = p['Cx'], p['s'] * size; o = head_at(p); a = np.radians(np.linspace(gap, 360 - gap, 73)); v = np.linspace(0, 1, 15); A, V_ = np.meshgrid(a, v, indexing='ij'); back = .5 - .5 * np.cos(A); hi = -.088 - low * (1 - back ** steep) + .058 * back ** steep + .016 * np.exp(-((A - a[0]) / .22) ** 2) + .016 * np.exp(-((A - a[-1]) / .22) ** 2); r = V_ ** 1.25
    x = -(.074 + .066 * r) * np.sin(A); y = (.074 + .056 * r) * np.cos(A) - .012; z = -.186 + (hi + .186) * V_; X = o + (np.stack([x, y, z], -1) @ C) * s; n = np.cross(np.gradient(X, axis=0), np.gradient(X, axis=1)); n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-12; mid = X.mean((0, 1)); n *= np.sign(((X - mid) * n).sum(2).mean() + 1e-9); see = (n * (cam.eye - X)).sum(2) > 0
    tone = amb + sum(k * np.clip(n @ unit(d), 0, 1) for d, k in lights); tin = amb + .30 + sum(.5 * k * np.clip(-(n @ unit(d)), 0, 1) for d, k in lights); q = see[:-1, :-1]
    sheet(M, T, F, K, Z, cam, X, np.clip(tone, .02, .97), V_ * 14 + A * 1.0, mat, seen=q); sheet(M, T, F, K, Z, cam, X + n * -.0015, np.clip(tin, .02, .97), V_ * 14, lining, seen=~q)
    e = np.repeat(X[:, -1][:, None], 2, 1); from people import ribbons; ribbons(M, T, F, K, Z, cam.row(), X[:, -1][None], np.full((1, 73), .0030 * s), np.ones((1, 73)), A_([lining]), A_([light(0, tuple(unit(d)), k, -1) for d, k in lights], float), .42, 1.)
def wisp(M, T, F, K, Z, cam, p, mat, lights, pts, r=.0068, amb=.30, taper=0.):
    """one lock of hair that floats: pts in the axes of the head (right, forward, up; metres), from its root to its tip; five hairs' breadths that part at the end"""
    from people import ribbons
    q = np.asarray(pts, float); n = len(q); u = np.linspace(0, n - 1, 40); i = np.clip(u.astype(int), 0, n - 2); f = (u - i)[:, None]; pad = np.vstack([2 * q[0] - q[1], q, 2 * q[-1] - q[-2]]); a, b, c, d = pad[i], pad[i + 1], pad[i + 2], pad[i + 3]; C = .5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - a - 3 * c + d) * f ** 3); w = np.linspace(0, 1, 40); P, R = [], []
    for k in range(5): o = A_([(k - 2) * .0026, 0, (k - 2) * .0034]) * (.35 + 1.7 * w[:, None] ** 2.4); P.append(p['H'] + ((C + o) @ p['Hx']) * p['s']); R.append(r * p['s'] * (.55 + .45 * np.sin(np.pi * np.clip(w * 1.3 + .12, 0, 1))) * np.clip((1.02 - w) * 3.2, 0, 1) ** .8 * (1 - .1 * abs(k - 2)) * (1 - taper * w))
    ribbons(M, T, F, K, Z, cam.row(), A_(P), A_(R), np.ones((5, 40)), np.full(5, mat), A_([light(0, tuple(unit(d)), k, -1) for d, k in lights], float), amb, 1.6)
def cloud_hair(M, T, F, K, Z, cam, p, mat, lights=(), t=0., seed=4, long=.255, r=.0125, amb=.06, groups=36, free=62., drag=None):
    """the young one's hair as F1 and X7 have it, for a picture from the side: a big cloud of floating spikes in tufts, each a thick curved lock that thins out to a point; they leave the skull to all sides, go back a little and turn up. free: degrees to each side of her nose that stay empty, so that one sees her face. drag: (an axis in the world, degrees): it stays behind a turn of the head, nothing at the root and all of it at the tips"""
    from people import ribbons
    g = np.random.default_rng(seed); k = np.linspace(0, 1, 18); X, s = p['Hx'], p['s']; o = p['H'] + (X[1] * -.010 + X[2] * .026) * s; P, R = [], []; tu = []
    for i in range(900):
        f = g.uniform(-180, 180); e = math.degrees(math.asin(g.uniform(-.55, 1.)))
        if abs(f) < free + 30 * (e < 10) and e < 58: continue
        d = A_([math.sin(math.radians(f)) * math.cos(math.radians(e)), math.cos(math.radians(f)) * math.cos(math.radians(e)), math.sin(math.radians(e))])
        if all(d @ q < .90 for q in tu): tu.append(d)
        if len(tu) >= groups: break
    for f, e in ((-52, 40), (-26, 52), (4, 46), (30, 54), (58, 42)): tu.append(A_([math.sin(math.radians(f)) * math.cos(math.radians(e)), math.cos(math.radians(f)) * math.cos(math.radians(e)), math.sin(math.radians(e)), 1.]))                              # what falls over her forehead: short
    for i, d in enumerate(tu):
        short = len(d) == 4; d = d[:3]; L0 = long * g.uniform(.72, 1.15) * (1 - .30 * max(d[2], 0)) * (.42 if short else 1.); end = unit(d * .55 + (A_([0, .55, -.25]) if short else A_([0, -.35, .75])) + g.normal(size=3) * .30); ph = g.uniform(0, 6)
        for j in range(5):
            v = unit(d + g.normal(size=3) * .16); e = unit(end + g.normal(size=3) * .20); L_ = L0 * (1., .86, .72, .58, .45)[j] * g.uniform(.9, 1.1); q = k[:, None]; u = v * (1 - q) ** 1.5 + e * q ** 1.1 + np.cross(d, [0, 0, 1.]) * (.10 * math.sin(t * .6 + ph) * q); u /= np.linalg.norm(u, axis=1, keepdims=True); c = v * .078 * A_([.95, 1.06, 1.06]) + np.vstack([[0, 0, 0], np.cumsum((u[1:] + u[:-1]) / 2, 0)]) * L_ / 17
            P.append(o + (c @ X) * s); R.append(r * s * (1., .85, .8, .75, .7)[j] * np.clip(1.06 - k ** 1.25, 0, 1) * np.clip(.55 + k * 3, 0, 1) * (k < .999))
    n = len(P)
    if drag is not None: a_ = unit(A_(drag[0], float)); g_ = (np.radians(drag[1]) * k ** 1.2)[:, None]; v = A_(P) - o; P = o + v * np.cos(g_) + np.cross(a_, v) * np.sin(g_) + (v @ a_)[..., None] * a_ * (1 - np.cos(g_))
    ribbons(M, T, F, K, Z, cam.row(), A_(P), A_(R), np.ones((n, 18)), np.full(n, mat), A_([light(0, tuple(unit(d)), q, -1) for d, q in lights] or [light(0, (0, 0, 1), 0., -1)], float), amb, 1.2)
