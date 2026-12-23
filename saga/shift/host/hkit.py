"""hkit: the press for the host's figures. A distance field in, a layer with a depth out (the same kind of layer as window/cast.py gives).

    S = see(scene, phase, W, H, C, P, lights)      what is there, and how much of each light reaches it (light levels are applied later, so a lamp that comes on costs nothing)
    T = S.tone(levels, amb)                        light -> tone 0..1
    L = S.cut(ramps, T, pitch)                     engraved: L.img linear float32 (H * ss, W * ss, 3), L.M, L.Z, L.ss
    img, Z = over(img, Z, L)                       into a picture, by depth           contour(img, Z, w, jump): a black line on the far side of every edge

C is Cam(...).row(), or shift(cam, x, y): the same camera with its film moved, so that what is upright stays upright.
A light is a row of burin.light. kind 1 may have its shadow left out with near=99."""
import sys, math, pathlib
ROOT = next(q for q in pathlib.Path(__file__).resolve().parents if (q / 'saga/burin.py').exists())
for _p in (str(ROOT / 'saga'), str(ROOT / 'saga/shift/common')):
    if _p not in sys.path: sys.path.insert(0, _p)
import numpy as np, burin
from numba import njit, prange
from burin import Cam, light, ln, clamp, smin, smax, ell, cap, box, cyl, h2, vn, LIN
TILE = 8
@njit(parallel=True, fastmath=True)
def _see(scene, phase, own, paint, W, H, C, P, L, near, far, eps, hard, aos, reach):
    nl = L.shape[0]; M = np.full((H, W), -1, np.int16); Z = np.full((H, W), 1e9, np.float32); F = np.zeros((H, W), np.float32); A = np.zeros((H, W), np.float32); S = np.zeros((nl, H, W), np.float32); O = np.zeros((H, W), np.float32); KP = np.ones((H, W), np.float32); px = 1. / W
    for tj in prange((H + TILE - 1) // TILE):
        sh = np.zeros(nl)
        for ti in range((W + TILE - 1) // TILE):
            sx, sy = (ti * TILE + TILE * .5 - W / 2) / W, (H / 2 - tj * TILE - TILE * .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t0 = near; cone = TILE * .75 * px / n; ok = False
            for _ in range(220):                                                                          # how far this whole tile can go before it could touch anything
                d = scene(C[0] + dx * t0, C[1] + dy * t0, C[2] + dz * t0, P)[0]; r = cone * t0
                if d < r * 1.3 + 1e-4: ok = True; break
                t0 += (d - r) * .9
                if t0 > far: break
            if not ok and t0 > far: continue
            t0 = max(t0 - cone * t0 * 1.5, near)
            for bj in range(tj * TILE, min(tj * TILE + TILE, H), 2):
                for bi in range(ti * TILE, min(ti * TILE + TILE, W), 2):
                    hm = -9; hz = 0.; hao = 0.; hnx = 0.; hny = 0.; hnz = 0.
                    for q in range(4):
                        j, i = bj + (q >> 1), bi + (q & 1)
                        if j >= H or i >= W: continue
                        sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t = t0; m = -1
                        for _ in range(260):
                            d, mm = scene(C[0] + dx * t, C[1] + dy * t, C[2] + dz * t, P)
                            if d < eps * t + 1e-5: m = mm; break
                            t += d * .85
                            if t > far: break
                        if m < 0: continue
                        x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = max(4e-4, t * eps * 1.5)
                        a = scene(x + e, y - e, z - e, P)[0]; b = scene(x - e, y - e, z + e, P)[0]; c = scene(x - e, y + e, z - e, P)[0]; g = scene(x + e, y + e, z + e, P)[0]
                        nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n
                        m2, keep = paint(x, y, z, nx, ny, nz, m, P); M[j, i] = m2; Z[j, i] = t; F[j, i] = phase(x, y, z, nx, ny, nz, m, P); KP[j, i] = keep
                        if not (hm == m and abs(t - hz) < e * 14 and nx * hnx + ny * hny + nz * hnz > .93):
                            hm = m; hz = t; hnx = nx; hny = ny; hnz = nz; oc = 0.; w = 1.
                            for k in range(1, 6):
                                hh = aos * k * k * .28; oc += max(hh - scene(x + nx * hh, y + ny * hh, z + nz * hh, P)[0], 0.) / hh * w; w *= .72
                            hao = clamp(1 - .42 * oc, .06, 1.)
                            for l in range(nl):
                                sh[l] = 0.; lx, ly, lz, D = L[l, 1], L[l, 2], L[l, 3], reach
                                if L[l, 0] > .5: lx -= x; ly -= y; lz -= z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D
                                if nx * lx + ny * ly + nz * lz <= -.05: continue
                                v = 1.; s = max(.004, 3 * e); ox, oy, oz = x + nx * e * 3, y + ny * e * 3, z + nz * e * 3; end = D - L[l, 13] if L[l, 0] > .5 else D
                                for _ in range(70):
                                    if s > end: break
                                    d, mm = scene(ox + lx * s, oy + ly * s, oz + lz * s, P)
                                    if mm == L[l, 12]: d = max(d, .02)
                                    elif d < .0004 + e * .15: v = 0.; break
                                    else: v = min(v, hard * d / s)
                                    s += clamp(d * .9, .004 + e, .4)
                                sh[l] = clamp(v, 0., 1.)
                        A[j, i] = hao * (.62 + .38 * nz); O[j, i] = own(x, y, z, nx, ny, nz, m, P) * (.45 + .55 * hao)
                        for l in range(nl):
                            lx, ly, lz = L[l, 1], L[l, 2], L[l, 3]; at = 1.
                            if L[l, 0] > .5:
                                lx -= x; ly -= y; lz -= z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D; at = 1. / (1. + (D / L[l, 6]) ** 2); co = -(lx * L[l, 7] + ly * L[l, 8] + lz * L[l, 9])
                                if co < L[l, 11]: continue
                                if L[l, 10] > L[l, 11]: at *= clamp((co - L[l, 11]) / (L[l, 10] - L[l, 11]), 0., 1.)
                            v = nx * lx + ny * ly + nz * lz
                            if v > 0: S[l, j, i] = L[l, 4] * at * v * sh[l] * (.45 + .55 * hao)
    return M, Z, F, A, S, O, KP
@njit(fastmath=True)
def plain(x, y, z, nx, ny, nz, m, P): return m, 1.
@njit(fastmath=True)
def nolamp(x, y, z, nx, ny, nz, m, P): return 0.
class Layer: pass
class Seen:
    """M material, Z distance along the ray, F engraved line, A how open to the air, S[l] light l, O the light of the lamp a thing carries, KP how much light what is drawn on it keeps"""
    def tone(s, levels=None, amb=.05, own=1.):
        T = s.A * amb + s.O * own
        for l in range(len(s.S)): T = T + s.S[l] * (1. if levels is None else levels[l])
        return (T * s.KP).astype(np.float32)
    def cut(s, ramps, T=None, pitch=6.5, gap=.08, K=None):
        n = max(max(ramps), int(s.M.max())) + 1; R = np.zeros((n, 10), np.int64); nr = np.full(n, 2, np.int64)
        for m, r in ramps.items(): R[m, :len(r)] = r; nr[m] = len(r)
        T = s.tone() if T is None else T; L = Layer(); L.img = burin.engrave(s.M, np.clip(T, 0, .9999), s.F, np.full(s.M.shape, -1, np.int8), R, nr, np.ones(n, np.int64), pitch * s.ss * s.H / 1080, gap, LIN); L.M, L.Z, L.T, L.ss, L.W, L.H = s.M, s.Z, T, s.ss, s.W, s.H; return L
def see(scene, phase, W, H, C, P, lights=(), ss=2, near=.05, far=60., hard=14., aos=.05, reach=4., eps=None, own=nolamp, paint=plain):
    """hard: how sharp shadows are. aos: metres, how large a hollow has to be to be dark. reach: how far away something can still throw a shadow in a light of kind 0"""
    C = np.asarray(C.row() if hasattr(C, 'row') else C, float); w, h = W * ss, H * ss; s = Seen(); LK = np.array(lights, np.float64).reshape(-1, 14); s.M, s.Z, s.F, s.A, s.S, s.O, s.KP = _see(scene, phase, own, paint, w, h, C, np.asarray(P, float), LK, near, far, eps or .5 / C[12] / w, hard, aos, reach); s.ss, s.W, s.H, s.C = ss, W, H, C; return s
def shift(cam, x=0., y=0.):
    """the camera's numbers with its film moved: what was in the middle of the frame is now x to the right and y up, in widths of the frame"""
    F = cam.mm / 36; f = cam.f * F - cam.r * x - cam.u * y; return np.concatenate([cam.eye, f / F, cam.r, cam.u, [F]])
def put(C, p, W, H):
    """where a point of the world is on the page"""
    v = np.array(p, float) - C[:3]; a = np.linalg.solve(np.stack([C[3:6] * C[12], C[6:9], C[9:12]], 1), v); return W / 2 + W * a[1] / a[0], H / 2 - W * a[2] / a[0]
def over(img, Z, L): k = L.Z < Z; img[k] = L.img[k]; Z[k] = L.Z[k]; return img, Z
@njit(parallel=True, fastmath=True, cache=True)
def _contour(img, Z, w, jump, rel, c0, c1, c2):
    """a line of ink on the far side of every edge where something nearer stands in front"""
    H, W = Z.shape; r = int(math.ceil(w)); A = np.zeros((H, W), np.float32)
    for j in prange(H):
        for i in range(W):
            z = Z[j, i]; best = 1e9; lim = z - max(jump, rel * min(z, 1e4))
            for b in range(-r, r + 1):
                y = j + b
                if y < 0 or y >= H: continue
                for a in range(-r, r + 1):
                    x = i + a; q = a * a + b * b
                    if x < 0 or x >= W or q >= best: continue
                    if Z[y, x] < lim: best = q
            if best < 1e8: A[j, i] = clamp(w - math.sqrt(best) + .5, 0., 1.)
    for j in prange(H):
        for i in range(W):
            a = A[j, i]
            if a > 0: img[j, i, 0] = img[j, i, 0] * (1 - a) + c0 * a; img[j, i, 1] = img[j, i, 1] * (1 - a) + c1 * a; img[j, i, 2] = img[j, i, 2] * (1 - a) + c2 * a
def contour(img, Z, w, jump=.02, rel=0., reg=0): _contour(img, Z, float(w), float(jump), float(rel), *[float(v) for v in LIN[reg]]); return img
def show(L, back=0): i = L.img.copy(); i[L.M < 0] = LIN[back]; return burin.down(i, L.ss)
def save(path, im): import cv2; pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(path), im[..., ::-1]); return path

# ------------------------------------------------------------------ bare hands, any number of them (common/hand.py)
import hand as HD
SKIN5 = {0: [0, 0, 14, 14, 14, 9], 1: [0, 14, 9, 9, 10], 2: [0, 0, 1, 8], 3: [0, 0], 4: [0, 14, 14]}
@njit(fastmath=True)
def _hs(x, y, z, P):
    d = 1e9; m = 0
    for k in range(P.shape[0] // HD.N):
        t, mm = HD.hand(x, y, z, P[k * HD.N:(k + 1) * HD.N])
        if t < d: d = t; m = mm
    return d * .92, m
@njit(fastmath=True)
def _hp(x, y, z, nx, ny, nz, m, P):
    d = 1e9; b = 0
    for k in range(P.shape[0] // HD.N):
        t = HD.hand(x, y, z, P[k * HD.N:(k + 1) * HD.N])[0]
        if t < d: d = t; b = k
    return HD.hand_phase(x, y, z, nx, ny, nz, m, P[b * HD.N:(b + 1) * HD.N])
def hands(cam, W, H, poses, lights, ramps=SKIN5, ss=2, amb=.14, pitch=6.5): S = see(_hs, _hp, W, H, cam, np.concatenate(poses), lights, ss=ss, far=40., aos=.008, hard=10.); return S.cut(ramps, S.tone(None, amb), pitch)
