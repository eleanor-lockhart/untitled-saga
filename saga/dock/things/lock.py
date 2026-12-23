"""The lock of the Aurora (A10): a wall seen from straight in front, as the lamp room is in K1; at the left the outer door, violet behind it; and what she takes with her: a mask with a small lamp at the mouth, a line, a hook with nothing on it.
Metres. x right, y away, z up; her floor is z = 0. The wall's face is y = WY. The people are crew5.py."""
import crimson, math, numpy as np, cv2, burin
from numba import njit, prange
from burin import Cam, light, ln, clamp, smin, smax, cap, box, cyl, ell as ell_
from crew5 import people, people_phase, pack, pose, picture, frame, unit, turn, PO, N as NP
WALL, FRAMEM, HOOK, MASK, MLAMP, LINE, DOORM, OUT, STRAPM = range(9)
MINE = {WALL: [0, 1, 2, 3, 3], FRAMEM: [0, 1, 2, 3, 8, 9], HOOK: [0, 0, 1, 8, 9, 10], MASK: [1, 8, 9, 10, 10], MLAMP: [11, 12, 10], LINE: [0, 1, 8, 9], DOORM: [0, 1, 2, 3, 8], OUT: [0, 1, 2, 3, 3, 9], STRAPM: [1, 8, 9]}
HS = .150                                                                                # how big the hook is
OWNS = (WALL, DOORM, OUT, FRAMEM)
WY = .46; DX0, DX1, DZ0, DZ1 = -1.62, -.62, .10, 2.10                                     # the wall; the door in it
# my numbers in P[2..31]: 0-2 the hook's pin, 3-5 its up, 6-8 its side (its flat is spanned by the two), 9 its size; 10-12 the mask's middle, 13-15 its right, 16-18 its front, 19-21 its up, 22 on her face or not (its lamp); 23 how far the door is open
@njit(fastmath=True)
def hook(x, y, z):
    """a big steel hook seen flat (x side, z up, y thick), its pin at 0, 1 high: an eye, a neck, a curl that goes round by the left, a tip that leans out. The keeper's (saga/shift/lamps/lroom.py), three times as heavy"""
    R, T = .27, .060; d = max(abs(ln(x, 0., z) - .085) - .034, abs(y) - .035); d = min(d, box(x, y, z + .155, .075, .060, .055, .012)); d = min(d, cap(x, y, z, 0, 0, -.19, 0, 0, -.44, .040, .052)); w = z + .44 + R; r = math.hypot(x, w)
    if r < R + .2:
        a = math.atan2(-x, w); e = abs(r - R) if a > 0 or w < 0 else 1e9; th = T + .022 * clamp(-w / R, 0., 1.); q = math.hypot(e, y * .85) - th; d = min(d, q); d = min(d, cap(x, y, w, R, 0., .0, R * 1.22, 0., R * .62, T * .92, T * .42))
    return d
@njit(fastmath=True)
def scene(x, y, z, P):
    d, m = people(x, y, z, P); q = 2
    # the wall: broad plates, a rib between them, two pipes along it; the door's hole through it
    u = x / .62 + .5; u = abs(u - math.floor(u) - .5) * .62; w = WY - y; e = w - .012 * clamp((.285 - u) * 240 + 1., 0., 1.); v = z / .74 + .2; v = abs(v - math.floor(v) - .5) * .74; e -= .010 * clamp((.350 - v) * 240 + 1., 0., 1.) - .010
    e *= .85; cx, cz = (DX0 + DX1) / 2, (DZ0 + DZ1) / 2; hx, hz = (DX1 - DX0) / 2, (DZ1 - DZ0) / 2; b = box(x - cx, 0., z - cz, hx, 1., hz, .16); e = max(e, -b) if y > WY - .2 else e; e = max(e, y - WY - .30)
    if e < d: d = e; m = WALL
    f = max(abs(b - .045) - .045, abs(y - WY + .015) - .040)
    if f < d: d = f; m = FRAMEM
    op = P[q + 23]
    if op < .995:
        X = x - cx + op * (DX1 - DX0) * 1.02; f = max(box(X, 0., z - cz, hx, 1., hz, .16), abs(y - WY - .10) - .03); s = abs(z / .32 - math.floor(z / .32) - .5) * .32; f = max(f, -max(.010 - s, WY + .084 - y))
        f = max(f, -(box(X - .20, 0., z - 1.45, .13, 1., .19, .06)))                     # a small pane in it
        f = max(f, DX0 - x - .30)
        if f < d: d = f; m = DOORM
    X, Y, Z = x - P[q], y - P[q + 1], z - P[q + 2]; s = P[q + 9]; r = ln(X, Y, Z) - 1.15 * s
    if r < d:
        if r > .05: d = r
        else:
            a = X * P[q + 6] + Y * P[q + 7] + Z * P[q + 8]; c = X * P[q + 3] + Y * P[q + 4] + Z * P[q + 5]; nx = P[q + 7] * P[q + 5] - P[q + 8] * P[q + 4]; ny = P[q + 8] * P[q + 3] - P[q + 6] * P[q + 5]; nz = P[q + 6] * P[q + 4] - P[q + 7] * P[q + 3]; b = X * nx + Y * ny + Z * nz
            e = hook(a / s, b / s, c / s) * s
            if e < d: d = e; m = HOOK
    X, Y, Z = x - P[q + 10], y - P[q + 11], z - P[q + 12]; r = ln(X, Y, Z) - .17
    if r < d:
        if r > .04: d = r
        else:                                                                           # a cup over nose and mouth, narrow at the bridge; a drum in front of the mouth with a lamp in it; two straps back over the cheek
            a = X * P[q + 13] + Y * P[q + 14] + Z * P[q + 15]; b = X * P[q + 16] + Y * P[q + 17] + Z * P[q + 18]; c = X * P[q + 19] + Y * P[q + 20] + Z * P[q + 21]; ax = abs(a)
            e = smin(ell_(a, b - .004, c + .004, .036, .036, .034), ell_(a, b - .010, c - .026, .0215, .026, .028), .018); e = max(e, -(b + .022)); mm = MASK
            g = math.hypot(a, c + .006); f = max(g - .0195, abs(b - .042) - .009) - .001; f = max(f, -max(g - .0125, .046 - b))
            if f < e: e = f; mm = MASK if b < .0485 or P[q + 22] < 1.5 else MLAMP
            f = max(g - .0128, abs(b - .043) - .002)
            if f < e: e = f; mm = MLAMP if P[q + 22] > 1.5 else HOOK
            f = abs(math.hypot(ax - .030, c + .030) - .0) - .0085; f = max(f, abs(b - .014) - .012)
            if f < e: e = f; mm = MASK
            if P[q + 22] > .5:
                f = min(cap(ax, b, c, .030, .004, .010, .0600, -.030, .024, .0050, .0050), cap(ax, b, c, .0600, -.030, .024, .0760, -.070, .044, .0050, .0050)); f = min(f, min(cap(ax, b, c, .031, .002, -.020, .0545, -.032, -.020, .0050, .0050), cap(ax, b, c, .0545, -.032, -.020, .0660, -.075, -.014, .0050, .0050)))
                if f < e: e = f; mm = STRAPM
            if e < d: d = e; m = mm
    return d * .92, m
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    if m >= 32: return people_phase(x, y, z, m, P)
    if m == WALL: return math.hypot(x - P[2], z - P[4]) * 90                               # rings about the hook, as in the lamp room
    if m == HOOK: return (z + x * .6) * 260
    if m in (MASK, MLAMP): return (z + .3 * x) * 420
    return (z + .2 * x) * 120
def tunnel(cam, w, h, t, a):
    """outside: the wall of the tunnel, close and huge, violet, rings of it going by"""
    R = burin.rays(cam, w, h); q = (WY + 7. - cam.eye[1]) / np.maximum(R[..., 1], .05); X, Z = cam.eye[0] + R[..., 0] * q + 5.2, cam.eye[2] + R[..., 2] * q + .6; r = np.hypot(X, Z * 1.25); f = r * 1.1 - t * .55; s = f - np.floor(f); T = .30 + .34 * np.exp(-((s - .5) / .20) ** 2) + .10 * np.sin(np.arctan2(Z, X) * 7 + r * 2); return T * a, (r * 26).astype(np.float32)
@njit(parallel=True, fastmath=True)
def _thrown(M, T, F, K, Z, C, L, pin, up, side, s, a, c, r):
    """on the wall: a round pool of light from L, the middle at c (x, z), r wide, and in it the shadow of the hook and of nothing else, black and sharp. The ruling there runs in rings about it"""
    H, W = M.shape; nx, ny, nz = side[1] * up[2] - side[2] * up[1], side[2] * up[0] - side[0] * up[2], side[0] * up[1] - side[1] * up[0]
    for j in prange(H):
        for i in range(W):
            m = M[j, i]
            if m != WALL and m != FRAMEM and m != DOORM: continue
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); t = Z[j, i] / n; x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t
            q = math.hypot(x - c[0], z - c[1]) / r; p = clamp((1.08 - q) / .22, 0., 1.); p = p * p * (3 - 2 * p); dim = 1.
            ux, uy, uz = L[0] - x, L[1] - y, L[2] - z; de = ux * nx + uy * ny + uz * nz; k = ((pin[0] - x) * nx + (pin[1] - y) * ny + (pin[2] - z) * nz) / de
            if 0 < k < 1:
                hx, hy, hz = x + ux * k - pin[0], y + uy * k - pin[1], z + uz * k - pin[2]; u, v = hx * side[0] + hy * side[1] + hz * side[2], hx * up[0] + hy * up[1] + hz * up[2]
                if math.hypot(u, v) < 1.6 * s: d = hook(u / s, 0., v / s); dim = clamp(d / .035 + .5, 0., 1.)
            if m == WALL: T[j, i] *= .50 + .62 * math.exp(-q * q * .16)
            T[j, i] = min((T[j, i] * (1 - p * a) + p * a * (.53 + .21 * (1 - q * q))) * (1 - a * (1 - dim) * min(p * 1.6, 1.)), .97)
            if p > .02 and a > .02: K[j, i] = -1
def proj(cam, p, w, h): d = np.asarray(p, float) - cam.eye; z = d @ cam.f; f = w * cam.mm / 36; return np.array([w / 2 + f * (d @ cam.r) / z, h / 2 - f * (d @ cam.u) / z]), z
def stroke(img, Z, p, zs, wd, reg):
    """a line through points of the picture, hidden by what is nearer"""
    h, w = img.shape[:2]; m = np.zeros((h, w), np.uint8); q = np.zeros((h, w), np.float32)
    for i in range(len(p) - 1):
        a, b = np.clip(p[i] * 16, -1e6, 1e6).astype(int), np.clip(p[i + 1] * 16, -1e6, 1e6).astype(int); o = np.zeros_like(m); cv2.line(o, tuple(map(int, a)), tuple(map(int, b)), 1, max(1, int(round(wd))), cv2.LINE_8, 4); k = (o > 0) & (Z > (zs[i] + zs[i + 1]) / 2 - .02); img[k] = burin.LIN[reg]
def thrown(M, T, F, K, Z, C, pin, up, side, a, c, r, home, big=3.9):
    """the hook's shadow, `big` times the hook. When the hook is at home (its pin's place) and hangs straight, the shadow is in the middle of the pool: the light is where it has to be for that, close in front of the hook, on her side of it"""
    h = np.asarray(home, float) - (0, 0, .50 * HS); S = np.array([c[0], WY, c[1]]); _thrown(M, T, F, K, Z, C, h + (h - S) / (big - 1), np.asarray(pin, float), up, side, HS, a, c, r)
def shot(cam, P, L, p, W, H, t, key, rims, sky, over):
    """crew5.picture, step by step, because two locks of her hair hang before her mouth here and have to go: where they were, what is behind them is put back"""
    import crew5 as CR; w, h = W * 2, H * 2; L = np.array(L, float); M, T, F, K, Z = CR.trace(scene, phase, w, h, cam.row(), CR.variants(P), L, 14., .05, .5 / cam.mm * 36 / w); CR.heels(P, M, T); [CR.edge_light(M, T, F, K, Z, cam, *q) for q in rims]; old = [x.copy() for x in (M, T, F, K, Z)]
    CR.dress(M, T, F, K, Z, cam, [(p, None)], L, t, 1., (0, 0, -1), key); hair = ((M >= 184) & (M < 200)) | (M == 182); j, i = np.nonzero(hair); C = cam.row(); sx, sy = (i + .5 - w / 2) / w, (h / 2 - j - .5) / w; d = C[3:6] * C[12] + sx[:, None] * C[6:9] + sy[:, None] * C[9:12]; d /= np.linalg.norm(d, axis=1, keepdims=True)
    q = C[:3] + d * Z[j, i][:, None] - (p['H'] + p['Hx'][1] * .070 * p['s']); a, b, c = q @ p['Hx'][0], q @ p['Hx'][1], q @ p['Hx'][2]; k = (c < .062) & ((a > .012) | (b > .026)); m = np.zeros(M.shape, np.uint8); m[j[k], i[k]] = 1; j, i = np.nonzero((cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0) & hair)
    for x, o in zip((M, T, F, K, Z), old): x[j, i] = o[j, i]
    sky(M, T, F, K, Z, cam); RA, NR, OW = CR.ramps(MINE, OWNS); img = burin.engrave(M, T, F, K, RA, NR, OW, 6.6 * 2 * W / 1920, .10, burin.LIN); over(img, Z, cam); return burin.down(img, 2)
def rope(img, Z, cam, belt, t, on, g, off, W, reel):
    """the line: from somewhere at the right to her belt, slack and slow, because nothing weighs anything; when she goes it runs out after her"""
    if on <= .02: return
    h, w = img.shape[:2]; a, b = np.asarray(reel, float), np.asarray(belt, float); u = np.linspace(0, 1, 48); sl = 1 - min(g * 1.4, .80); P = a + (b - a) * u[:, None]
    if b[1] > WY - .1: v = np.array([DX1 - .015, WY - .06, .5 * (a[2] + b[2])]); P = np.where(u[:, None] < .5, a + (v - a) * np.minimum(u * 2, 1)[:, None], v + (b - v) * np.maximum(u * 2 - 1, 0)[:, None])
    P[:, 2] += (.16 * np.sin(u * math.pi * 2 + .5 * t) + .07 * np.sin(u * math.pi * 5 - .8 * t)) * np.sin(u * math.pi) ** .6 * sl; P[:, 0] += .05 * np.sin(u * math.pi * 3 + t * .4) * sl; k = int(2 + 46 * on); q = [proj(cam, v, w, h) for v in P[:k]]; stroke(img, Z, [v[0] for v in q], [v[1] for v in q], w * .0026, 9)
