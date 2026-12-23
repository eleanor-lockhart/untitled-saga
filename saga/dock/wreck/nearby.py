"""What is held close to us inside the wreck: a hand with its sleeve, and the hand lamp. Each is a layer (img linear, M, Z) that cast.over() puts into a picture by depth.

    HP = HN.pose(...)                                                     the hand (saga/shift/common/hand.py)
    A = hand(cam, W, H, HP, lights, sleeve=(cuff, elbow, r0, r1), orange=True)      sleeve: from the cuff to the elbow, world points, and its radius at both; None: no sleeve
    B = lampbody(cam, W, H, at, tilt=(0, 0), lights=...)                  the lamp, its glass at `at`
    K = shade_on(cam, W, H, p, n, lamp, HP, sleeve)                       1 where the lamp gets to the plane through p that faces n, 0 where the hand is in the way"""
import math
import numpy as np
from numba import njit, prange
import burin, cast, hand as HN
from burin import LIN, ln, clamp, cap, smin, vn
from props import handlamp
SLV, SLVIN = 6, 7                                                                      # materials beside the hand's five
@njit(fastmath=True)
def arm(x, y, z, P, S):
    """hand and sleeve -> d, m"""
    d, m = HN.hand(x, y, z, P); d *= .9
    if S[7] <= 0: return d, m
    ux, uy, uz = S[3] - S[0], S[4] - S[1], S[5] - S[2]; L = ln(ux, uy, uz); ux /= L; uy /= L; uz /= L; px, py, pz = x - S[0], y - S[1], z - S[2]; t = px * ux + py * uy + pz * uz
    if t < -.25: return d, m
    qx, qy, qz = px - ux * t, py - uy * t, pz - uz * t; r = ln(qx, qy, qz) + 1e-9; h = clamp(t / L, 0., 1.2); a = math.atan2(qx * S[8] + qy * S[9] + qz * S[10], qx * S[11] + qy * S[12] + qz * S[13])
    f = .0050 * math.sin(t * 58. + 1.3 * math.sin(a * 2.) + 2. * vn(a * 1.3 + 7., t * 9.)) * clamp(t / .03, 0., 1.) * (1 - .35 * h) + .0045 * math.sin(a * 3. + t * 16.) + .004 * (vn(a * 2.1, t * 14.) - .5)
    R = S[6] + (S[7] - S[6]) * h + f; b = r - R; e = max(abs(b) - .0022, -t); e = min(e, math.hypot(max(abs(b) - .005, 0.), max(abs(t - .004) - .006, 0.)) - .0018) * .62      # a tube of cloth, its hem turned over
    if e < d: return e, (SLVIN if b < 0 and t > .004 else SLV)
    return d, m
@njit(fastmath=True)
def arm_phase(x, y, z, nx, ny, nz, m, P, S):
    if m < 5: return HN.hand_phase(x, y, z, nx, ny, nz, m, P)
    ux, uy, uz = S[3] - S[0], S[4] - S[1], S[5] - S[2]; L = ln(ux, uy, uz); t = ((x - S[0]) * ux + (y - S[1]) * uy + (z - S[2]) * uz) / L; return t * 260. + .6 * (nx * S[8] + ny * S[9] + nz * S[10])
def sleeve(cuff, elbow, r0=.047, r1=.066):
    c, e = np.asarray(cuff, float), np.asarray(elbow, float); u = (e - c) / np.linalg.norm(e - c); a = np.cross(u, [0, 0, 1.]); a /= np.linalg.norm(a); return np.array([*c, *e, r0, r1, *a, *np.cross(u, a)])
NOSLEEVE = np.zeros(14)
@njit(parallel=True, fastmath=True)
def _trace(X0, Y0, w, h, W, H, C, P, S, L, amb, eps, far, up):
    M = np.full((h, w), -1, np.int16); T = np.zeros((h, w), np.float32); F = np.zeros((h, w), np.float32); Z = np.full((h, w), 1e9, np.float32)
    for jj in prange(h):
        for ii in range(w):
            i, j = ii + X0, jj + Y0; sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t = .05; m = -1
            for _ in range(150):
                d, mm = arm(C[0] + dx * t, C[1] + dy * t, C[2] + dz * t, P, S)
                if d < eps * t + 1e-5: m = mm; break
                t += d
                if t > far: break
            if m < 0: continue
            x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = max(2.5e-4, t * eps * 1.5); a = arm(x + e, y - e, z - e, P, S)[0]; b = arm(x - e, y - e, z + e, P, S)[0]; c = arm(x - e, y + e, z - e, P, S)[0]; g = arm(x + e, y + e, z + e, P, S)[0]
            nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n; oc = 0.; w_ = 1.
            for q in range(1, 5): hh = .006 * q; oc += max(hh - arm(x + nx * hh, y + ny * hh, z + nz * hh, P, S)[0], 0.) / hh * w_; w_ *= .6
            ao = clamp(1 - .45 * oc, .15, 1.); tone = amb * ao * (.6 + .4 * (nx * up[0] + ny * up[1] + nz * up[2])); ox, oy, oz = x + nx * e * 3, y + ny * e * 3, z + nz * e * 3
            for l in range(L.shape[0]):
                q = L[l]; at = 1.; D = .4
                if q[0] == 0: lx, ly, lz = q[1], q[2], q[3]
                else: lx, ly, lz = q[1] - x, q[2] - y, q[3] - z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D; at = 1. / (1. + (D / q[6]) ** 2)
                nl = (nx * lx + ny * ly + nz * lz + .06) / 1.06
                if nl <= 0: continue
                sh = 1.; s = .003
                for _ in range(44):
                    if s > min(D - .03, .30): break
                    d = arm(ox + lx * s, oy + ly * s, oz + lz * s, P, S)[0]
                    if d < .0003: sh = 0.; break
                    sh = min(sh, 14 * d / s); s += max(d, .002)
                tone += q[4] * at * nl * sh * (.5 + .5 * ao)
            M[jj, ii] = m; Z[jj, ii] = t; T[jj, ii] = tone * (.4 if m == SLVIN else 1.); F[jj, ii] = arm_phase(x, y, z, nx, ny, nz, m, P, S)
    return M, T, F, Z
HR = np.zeros((8, 8), np.int64); HRN = np.full(8, 2, np.int64)
for k_, r_ in {0: [0, 1, 8, 14, 14, 15], 1: [1, 8, 14, 15, 15], 2: [0, 1, 8, 9, 14, 15], 3: [0, 0, 1], 4: [1, 8, 14, 14, 15], 6: [0, 14, 14, 14, 15], 7: [0, 0, 1, 14]}.items(): HR[k_, :len(r_)] = r_; HRN[k_] = len(r_)
def blank(W, H, ss=2):
    L = cast.Layer(); L.ss = ss; w, h = W * ss, H * ss; L.img = np.zeros((h, w, 3), np.float32); L.M = np.full((h, w), -1, np.int16); L.Z = np.full((h, w), 1e9, np.float32); return L
def rect(cam, w, h, pts, r):
    """the samples that a ball of radius r round each of these points can touch"""
    k = cam.mm / 36 * w; b = [w, 0, h, 0]
    for p in pts:
        q = np.asarray(p, float) - cam.eye; f = q @ cam.f
        if f < r * .8: return 0, w, 0, h
        x, y, R = w / 2 + q @ cam.r / f * k, h / 2 - q @ cam.u / f * k, r / max(f - r, .05) * k; b = [min(b[0], x - R), max(b[1], x + R), min(b[2], y - R), max(b[3], y + R)]
    return max(int(b[0]), 0), min(int(b[1]) + 1, w), max(int(b[2]), 0), min(int(b[3]) + 1, h)
def hand(cam, W, H, HP, lights, sleeve=None, amb=.10, ss=2, pitch=6.5, up=(0, 0, 1.), ramps=None):
    w, h = W * ss, H * ss; S = NOSLEEVE if sleeve is None else np.asarray(sleeve, float); L = blank(W, H, ss); pts = [HN._world(HP, HP[26:29])]; r = HP[29] * HP[12] * 1.05
    if sleeve is not None: pts += [S[:3], S[3:6]]; r = max(r, S[7] + .03)
    X0, X1, Y0, Y1 = rect(cam, w, h, pts, r)
    if X1 <= X0 or Y1 <= Y0: return L
    far = max(np.linalg.norm(np.asarray(p) - cam.eye) for p in pts) + r; M, T, F, Z = _trace(X0, Y0, X1 - X0, Y1 - Y0, w, h, cam.row(), HP, S, np.array(lights, float).reshape(-1, 14), amb, .5 / (cam.mm / 36) / w, far, np.asarray(up, float)); ra, rn = ramps or (HR, HRN)
    L.img[Y0:Y1, X0:X1] = burin.engrave(M.astype(np.int64), np.minimum(T, 1.), F, np.full(M.shape, -1, np.int8), ra, rn, np.ones(8, np.int64), pitch * H / 1080 * ss, .08, LIN); L.M[Y0:Y1, X0:X1] = M; L.Z[Y0:Y1, X0:X1] = Z; return L
@njit(parallel=True, fastmath=True)
def _tlamp(X0, Y0, w, h, W, H, C, at, B, L, eps, far, amb, bow):
    M = np.full((h, w), -1, np.int16); T = np.zeros((h, w), np.float32); F = np.zeros((h, w), np.float32); Z = np.full((h, w), 1e9, np.float32); a0, a1, a2 = C[0] - at[0], C[1] - at[1], C[2] - at[2]; ox, oy, oz = B[0, 0] * a0 + B[0, 1] * a1 + B[0, 2] * a2, B[1, 0] * a0 + B[1, 1] * a1 + B[1, 2] * a2, B[2, 0] * a0 + B[2, 1] * a1 + B[2, 2] * a2
    for jj in prange(h):
        for ii in range(w):
            sx, sy = (ii + X0 + .5 - W / 2) / W, (H / 2 - jj - Y0 - .5) / W; a0 = C[3] * C[12] + C[6] * sx + C[9] * sy; a1 = C[4] * C[12] + C[7] * sx + C[10] * sy; a2 = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(a0, a1, a2); a0 /= n; a1 /= n; a2 /= n; dx, dy, dz = B[0, 0] * a0 + B[0, 1] * a1 + B[0, 2] * a2, B[1, 0] * a0 + B[1, 1] * a1 + B[1, 2] * a2, B[2, 0] * a0 + B[2, 1] * a1 + B[2, 2] * a2; t = .03; m = -1
            for _ in range(170):
                d, mm = handlamp(ox + dx * t, oy + dy * t, oz + dz * t, 0.); d *= .9
                if d < eps * t + 1e-5: m = mm; break
                t += d
                if t > far: break
            if m < 0: continue
            x, y, z = ox + dx * t, oy + dy * t, oz + dz * t; e = max(3e-4, t * eps * 1.5); a = handlamp(x + e, y - e, z - e, 0.)[0]; b = handlamp(x - e, y - e, z + e, 0.)[0]; c = handlamp(x - e, y + e, z - e, 0.)[0]; g = handlamp(x + e, y + e, z + e, 0.)[0]
            nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n; M[jj, ii] = 1 if m == 1 else 0; Z[jj, ii] = t; F[jj, ii] = math.atan2(y, x) * 14 + z * 60; tone = amb * (.6 + .4 * nz)
            wx, wy, wz = B[0, 0] * nx + B[1, 0] * ny + B[2, 0] * nz, B[0, 1] * nx + B[1, 1] * ny + B[2, 1] * nz, B[0, 2] * nx + B[1, 2] * ny + B[2, 2] * nz
            for l in range(L.shape[0]): tone += L[l, 4] * max((wx * L[l, 1] + wy * L[l, 2] + wz * L[l, 3] + .05) / 1.05, 0.)
            r = math.hypot(x, y)
            if m == 0 and r > 1e-4: tone += .8 * max(-(nx * x + ny * y) / r, 0.) * (1. if abs(z) < .10 else 0.) + (.8 * max(-nz, 0.) if .07 < z < .11 else 0.) + (.9 * max(nz, 0.) if z < -.05 else 0.)      # what faces the glass is lit by it
            if bow > 0. and m == 0 and z > .19 and r < .05: tone = max(tone, bow * (.82 + .16 * wx))                                            # the bow, where it stands out of the cap
            T[jj, ii] = tone
    return M, T, F, Z
LAMPR = np.array([[0, 0, 1, 8, 14, 15], [15, 15, 15, 15, 15, 15]], np.int64)
def lampbody(cam, W, H, at, tilt=(0., 0.), lights=(), amb=.10, ss=2, pitch=6.5, spin=0., bow=0.):
    """tilt: degrees its top leans toward +x and +y. lights: directional rows (burin.light(0, ...)): its own glass lights what faces it anyway. bow: how bright the bow is at least, for a hand that is seen to hold it"""
    w, h = W * ss, H * ss; L = blank(W, H, ss); at = np.asarray(at, float); a, b, c = (math.radians(v) for v in (*tilt, spin)); u = np.array([math.sin(a), math.sin(b), math.cos(a) * math.cos(b)]); u /= np.linalg.norm(u); x = np.array([math.cos(c), math.sin(c), 0.]); x -= u * (x @ u); x /= np.linalg.norm(x); B = np.array([x, np.cross(u, x), u]); X0, X1, Y0, Y1 = rect(cam, w, h, [at + u * .07], .20)
    if X1 <= X0 or Y1 <= Y0: return L
    LT = np.array(lights, float).reshape(-1, 14) if len(lights) else np.zeros((0, 14)); M, T, F, Z = _tlamp(X0, Y0, X1 - X0, Y1 - Y0, w, h, cam.row(), at, B, LT, .5 / (cam.mm / 36) / w, np.linalg.norm(at - cam.eye) + .3, amb, bow)
    L.img[Y0:Y1, X0:X1] = burin.engrave(M.astype(np.int64), np.minimum(T, 1.), F, np.full(M.shape, -1, np.int8), LAMPR, np.full(2, 6, np.int64), np.ones(2, np.int64), pitch * H / 1080 * ss, .08, LIN); L.M[Y0:Y1, X0:X1] = M; L.Z[Y0:Y1, X0:X1] = Z; return L
def ring_top(at, tilt=(0., 0.)):
    """the top of the lamp's ring: where a hand holds it (HN.on_ring)"""
    a, b = (math.radians(v) for v in tilt); u = np.array([math.sin(a), math.sin(b), math.cos(a) * math.cos(b)]); return np.asarray(at, float) + .239 * u / np.linalg.norm(u)
@njit(fastmath=True)
def _barred(x, y, z, l, P, S, near):
    lx, ly, lz = l[0] - x, l[1] - y, l[2] - z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D; s = .0008
    for _ in range(200):
        d = arm(x + lx * s, y + ly * s, z + lz * s, P, S)[0]
        if d < .0004: return True
        s += max(d, .0012)
        if s > D - near: break
    return False
@njit(fastmath=True)
def _onplane(i, j, W, H, C, p, n):
    sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; t = ((p[0] - C[0]) * n[0] + (p[1] - C[1]) * n[1] + (p[2] - C[2]) * n[2]) / (dx * n[0] + dy * n[1] + dz * n[2]); return C[0] + dx * t, C[1] + dy * t, C[2] + dz * t
@njit(parallel=True, fastmath=True)
def _shade(X, need, l, P, S, step, near):
    """X: the place in the world of every sample (H, W, 3)"""
    H, W = need.shape; hb, wb = (H + step - 1) // step, (W + step - 1) // step; K = np.full((hb, wb), -1, np.int8); O = np.ones((H, W), np.uint8)
    for b in prange(hb):
        for a in range(wb):
            y, x = min(b * step + step // 2, H - 1), min(a * step + step // 2, W - 1)
            if need[y, x]: K[b, a] = 0 if _barred(X[y, x, 0], X[y, x, 1], X[y, x, 2], l, P, S, near) else 1
    for b in prange(hb):
        for a in range(wb):
            k = K[b, a]; same = True
            for d in range(-1, 2):
                for c in range(-1, 2):
                    if 0 <= b + d < hb and 0 <= a + c < wb and K[b + d, a + c] != k: same = False
            for y in range(b * step, min(b * step + step, H)):
                for x in range(a * step, min(a * step + step, W)):
                    if same: O[y, x] = 1 if k < 0 else k
                    elif need[y, x]: O[y, x] = 0 if _barred(X[y, x, 0], X[y, x, 1], X[y, x, 2], l, P, S, near) else 1
    return O
def shade_on(cam, Z, need, lamp, HP, sleeve=None, near=.05):
    """Z: distance of what the hand's shadow falls on, need: where (bool) -> 1 lit, 0 in the shadow of the hand"""
    h, w = Z.shape; X = (cam.eye + burin.rays(cam, w, h) * np.where(Z < 1e8, Z, 1.)[..., None]).astype(np.float64); return _shade(X, need, np.asarray(lamp, float), HP, NOSLEEVE if sleeve is None else np.asarray(sleeve, float), 6 if w > 3000 else 4 if w > 1500 else 2, near)
