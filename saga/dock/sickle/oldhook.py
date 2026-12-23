"""D13, the last picture of the film. Inside the old ship, over the old seat, there is a hook of the ship's own make: the ship again, as long as a hand. A lamp is hung on it.
It is K1 with the lamp in it: the hook at the same place in the frame, its shadow on the same side and as big; where the keeper stood there is the empty seat.
    Own axes, metres: X right, Y away from us, Z up. 0 is the middle of the ring by which the small hook hangs on its peg.
What throws the shadow: first the lamp itself, where it is held (as her mouth in K1). When it has gone to the hook the light that makes the shadow stays behind, near where it was, and only sways with it: a lamp on a hook cannot throw its own shadow, but the picture needs it."""
import math, functools
import numpy as np, burin, clock, stage, inside, sickle, lantern
import hand as HN
from numba import njit, prange
from scipy.spatial.transform import Rotation
from burin import Cam, LIN, ln, clamp, cap, smin, vn, light
from ease import sm, mix, two, keys
from stage import engrave, point, unit, FAM
from inside import oval, seat, hsh, HEAD, ROW_, belts_
from props import cyl
def C(n): return clock.CUES[n][1]
def V3(*a): return np.array(a, float)
WALL, RIB, SEAT, BELT, BUCK, HORNM, PEG = 0, 1, 3, 8, 9, 10, 11
RI, NI = inside.RI.copy(), inside.NI.copy()
for m_, c_, w_ in ((WALL, [0, 1, 1, 8], [0, 1, 8, 14, 15]), (RIB, [0, 1, 1, 8], [0, 1, 8, 14, 15]), (HORNM, [0, 1, 8], [0, 0, 1, 8, 9, 14, 15]), (PEG, [0, 1, 8], [0, 0, 1, 8, 14])):
    for f_, r_ in ((0, c_), (FAM, w_)): RI[m_ + f_] = 0; RI[m_ + f_, :len(r_)] = r_; NI[m_ + f_] = len(r_)
# ------------------------------------------------------------------ the small hook: the line of the ship, hung by its heel
SIZE = .246 / 96.                                                                          # metres of it for a metre of the ship
STOUT = 1.36                                                                               # it is worn by hands, and a little stouter than the ship
RM, RT = 5.6 * SIZE, 2.0 * SIZE                                                            # its ring
@functools.lru_cache(None)
def hook_():
    """rows: right, away, up, half as thick in the picture, half as thick through it, how far along"""
    I = sickle.facts(); s = np.linspace(0, I['L'] - 1.5, 60); x0 = I['X'][0] - math.cos(I['th'][0]) * 6.0; z0 = I['Z'][0] - math.sin(I['th'][0]) * 6.0; q = np.array([I['q'](v, 0.) for v in s]); a, b = np.interp(s, I['u'], I['a']), np.interp(s, I['u'], I['b'])
    return np.column_stack([q[:, 2] - z0, -q[:, 1], x0 - q[:, 0], a * STOUT, b * STOUT * 1.05, s]) * SIZE
def seat_of_ring():
    """where the wire of the lamp's ring lies in the bow: the lowest place of its inner side"""
    K = hook_(); k = 30 + int(np.argmin(K[30:, 2])); return V3(K[k, 0], K[k, 1], K[k, 2] + K[k, 3])
@njit(fastmath=True, cache=True)
def horn_at(x, y, z, K):
    """nearest place on its line -> squared distance in its plane, which piece, how far along that"""
    b = 1e9; bi = 0; bt = 0.
    for i in range(K.shape[0] - 1):
        dx, dz = K[i + 1, 0] - K[i, 0], K[i + 1, 2] - K[i, 2]; t = clamp(((x - K[i, 0]) * dx + (z - K[i, 2]) * dz) / (dx * dx + dz * dz), 0., 1.); px, pz = x - K[i, 0] - dx * t, z - K[i, 2] - dz * t; q = px * px + pz * pz
        if q < b: b = q; bi = i; bt = t
    return b, bi, bt
@njit(fastmath=True, cache=True)
def ridge(s): return s / .0118 + .62 * math.sin(s * 47.) + .3 * math.sin(s * 121.)
@njit(fastmath=True, cache=True)
def horn(x, y, z, K, RM, RT):
    b, i, t = horn_at(x, y, z, K); a = K[i, 3] + (K[i + 1, 3] - K[i, 3]) * t; c = K[i, 4] + (K[i + 1, 4] - K[i, 4]) * t; s = K[i, 5] + (K[i + 1, 5] - K[i, 5]) * t; yy = y - K[i, 1] - (K[i + 1, 1] - K[i, 1]) * t
    n = math.sqrt(b); k0 = math.sqrt((n / a) ** 2 + (yy / c) ** 2); k1 = math.sqrt((n / (a * a)) ** 2 + (yy / (c * c)) ** 2) + 1e-9; d = k0 * (k0 - 1) / k1; S1 = K[K.shape[0] - 1, 5]; u = s / S1; w = ridge(s); f = w - math.floor(w)
    if d < .02: d -= .0034 * (1. - .80 * u) * math.exp(-((f - .62) / (.34 if f < .62 else .13)) ** 2) * (.45 + .55 * hsh(math.floor(w) + 3., 7.))         # no two alike, steep on one side
    if u > .9: e = K.shape[0] - 1; dx, dz = K[e, 0] - K[e - 2, 0], K[e, 2] - K[e - 2, 2]; g = math.sqrt(dx * dx + dz * dz); dx /= g; dz /= g; a, b = x - K[e, 0], z - K[e, 2]; d = max(d, a * dx + b * dz + .0040 + .55 * (a * dz - b * dx) - .0024 * abs(math.sin((a * dz - b * dx) * 900. + y * 500.)))      # broken off, long ago
    g = math.hypot(x + .80 * RM, z - .62 * RM); q = max(math.hypot(math.hypot(x, z) - RM, y) - RT, .0062 - g)                    # the ring at its heel; a piece of that is gone too
    return min(d * .72, q)
# ------------------------------------------------------------------ where it hangs
YC, ZC, VA, VB = -.42, .12, .92, .74                                                       # the wall stands upright below ZC and comes over us above it
@njit(fastmath=True, cache=True)
def vault(y, z):
    v = z - ZC
    if v <= 0: return YC + VA - y
    return -oval(max(y - YC, 0.), v, VA, VB)
#            where, half as thick, how far it stands in, how it leans, how it wanders
RIBS = np.array([[-1.98, .060, .10, .03, .5], [-1.47, .052, .085, -.04, 2.2], [-1.03, .066, .095, .02, 4.0], [-.535, .054, .080, -.05, 1.1], [.015, .070, .150, .00, 3.0], [.54, .055, .090, .04, 5.2], [1.03, .064, .10, -.02, .9], [1.60, .055, .09, .0, 2.7]])
@njit(fastmath=True, cache=True)
def place(x, y, z, RB, HL, K, A):
    """A: 0 1 cosine and sine of the small hook's swing, 2 is it there (0: for the lamp's light, which would throw it at the roof), 3 4 its ring"""
    w = vault(y, z); d = w * .9; m = WALL
    for k in range(RB.shape[0]):
        r = RB[k]; dx = abs(x - r[0] - .022 * math.sin(z * 2.6 + r[4]) - r[3] * z) - r[1]
        if dx * .9 > d: continue
        in_ = r[2] * (1. + .13 * math.sin(z * 3.3 + r[4]) + .05 * math.sin(z * 13. + r[4])); a, b = dx + .032, w - in_ + .032; q = (min(max(a, b), 0.) + math.sqrt(max(a, 0.) ** 2 + max(b, 0.) ** 2) - .032) * .9
        if q < d: d = q; m = RIB
    if A[2] > 0:
        q = ln(x, y - .2, z) - .26
        if q < .02: q = min(cap(x, y, z, 0., .30, .010, 0., .004, .0015, .0130, .0054), cap(x, y, z, 0., .004, .0015, .0, -.018, .0075, .0054, .0036)); q = smin(q, cap(x, y, z, 0., .44, .02, 0., .31, .010, .052, .013), .03)
        if q < d: d = q; m = PEG
        X, Z = x * A[0] + z * A[1], z * A[0] - x * A[1]; q = ln(X, y, Z + .105) - .15
        if q < .02: q = horn(X, y, Z, K, A[3], A[4])
        if q < d: d = q; m = HORNM
    a, b = x - HL[6], y - HL[16]; q = ln(a, b, z - HL[12] - .82) - .98; k = SEAT
    if q < .15: c, s = math.cos(HL[17]), math.sin(HL[17]); q, k = seat(a * c + b * s, b * c - a * s, z - HL[12], HL)
    if q < d: d = q; m = k
    return d, m
@njit(fastmath=True, cache=True)
def rule(x, y, z, nx, ny, nz, m, HL, K, A):
    if m == WALL: return (x + .018 * math.sin(z * 4. + x * 3.)) * 40.
    if m == RIB: return (z + .35 * abs(x) * .0 + .10 * y) * 40. if abs(nx) < .72 else (z * .3 + y) * 40.
    if m == HORNM:
        X, Z = x * A[0] + z * A[1], z * A[0] - x * A[1]; b, i, t = horn_at(X, y, Z, K)
        if math.hypot(X, Z) < A[3] + A[4] * 1.3: return math.atan2(Z, X) * 9.
        s = K[i, 5] + (K[i + 1, 5] - K[i, 5]) * t; return ridge(s) * 12.6 + .9 * math.sin(y * 420.)
    if m == PEG: return y * 700.
    if m == BELT:
        a, b = x - HL[6], y - HL[16]; c, s = math.cos(HL[17]), math.sin(HL[17]); a, b = a * c + b * s, b * c - a * s; q = 1e9; u = 0.
        for k in range(4):
            r, e, l = inside.belt(a, b, z - HL[12], HL, HEAD + k * ROW_)
            if r < q: q = r; u = e
        return u * 420.
    return (z + .22 * (x - HL[6]) + .15 * (y - HL[16])) * 90.
@njit(fastmath=True, cache=True)
def ray(i, j, W, H, C):
    sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; mm = C[12]; dx = C[3] * mm + C[6] * sx + C[9] * sy; dy = C[4] * mm + C[7] * sx + C[10] * sy; dz = C[5] * mm + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); return dx / n, dy / n, dz / n
@njit(fastmath=True, cache=True)
def lit_(x, y, z, t, m, pix, RB, HL, K, A, N, L):
    """one place -> what reaches it of the light everywhere, and of the lamp. L: rows of x y z, power, reach, hard, for the walls, for the seat, for the hook"""
    e = max(1.5e-4, t * pix * 1.3); f0 = place(x + e, y - e, z - e, RB, HL, K, A)[0]; f1 = place(x - e, y - e, z + e, RB, HL, K, A)[0]; f2 = place(x - e, y + e, z - e, RB, HL, K, A)[0]; f3 = place(x + e, y + e, z + e, RB, HL, K, A)[0]
    nx, ny, nz = f0 - f1 - f2 + f3, -f0 - f1 + f2 + f3, -f0 + f1 - f2 + f3; g = ln(nx, ny, nz) + 1e-12; nx /= g; ny /= g; nz /= g; g = 1.; o = 0.; u = .0035 if m == HORNM else .035
    for h in range(1, 4): hh = u * h * h; o += max(hh - place(x + nx * hh, y + ny * hh, z + nz * hh, RB, HL, K, N)[0], 0.) / hh * g; g *= .7
    oc = clamp(1 - .5 * o, .12, 1.); t0 = (.55 + .45 * max(-ny * .8 + nz * .3, 0.)) * oc; t1 = 0.; rx, ry, rz = x + nx * e * 3, y + ny * e * 3, z + nz * e * 3; c = 6 if m == WALL or m == RIB else 8 if m == HORNM or m == PEG else 7
    for l in range(L.shape[0]):
        q = L[l]; pw = q[3] * q[c]
        if pw <= 0: continue
        lx, ly, lz = q[0] - x, q[1] - y, q[2] - z; D = ln(lx, ly, lz) + 1e-9; lx /= D; ly /= D; lz /= D; nl = nx * lx + ny * ly + nz * lz
        if nl <= 0: continue
        v = pw * nl / (1. + (D / q[4]) ** 2); s = max(.012, 4 * e); sh = 1.
        for _ in range(70):
            if s > D - .06: break
            d = place(rx + lx * s, ry + ly * s, rz + lz * s, RB, HL, K, N)[0]
            if d < .0012: sh = 0.; break
            sh = min(sh, q[5] * d / s); s += max(d * .9, .006)
        t1 += v * clamp(sh, 0., 1.) * (.4 + .6 * oc)
    return nx, ny, nz, t0, t1
@njit(parallel=True, fastmath=True, cache=True)
def see(W, H, C, RB, HL, K, A, L):
    M = np.full((H, W), -1, np.int16); T0 = np.zeros((H, W), np.float32); T1 = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float64); Z = np.full((H, W), 1e9, np.float32); N = A.copy(); N[2] = 0.; ex, ey, ez = C[0], C[1], C[2]; pix = 1. / (C[12] * W); B = 8; HB, WB = (H + B - 1) // B, (W + B - 1) // B; S = np.zeros((HB, WB)); wide = .7072 * B * pix * 1.02
    for bj in prange(HB):
        for bi in range(WB):
            dx, dy, dz = ray(bi * B + B / 2 - .5, bj * B + B / 2 - .5, W, H, C); t = .03
            for _ in range(140):
                q = (t + place(ex + dx * t, ey + dy * t, ez + dz * t, RB, HL, K, A)[0] * .86) / (1. + wide) - t
                if q < .0008 or t > 9.: break
                t += q
            S[bj, bi] = t
    for j in prange(H):
        for i in range(W):
            dx, dy, dz = ray(i, j, W, H, C); t = S[j // B, i // B]
            for _ in range(220):
                if t > 9.: break
                d, mk = place(ex + dx * t, ey + dy * t, ez + dz * t, RB, HL, K, A)
                if d < .4 * pix * t + 1e-5: M[j, i] = mk; Z[j, i] = t; break
                t += d * .86
    for bj in prange((H + 1) // 2):
        for bi in range((W + 1) // 2):
            j0, i0 = bj * 2, bi * 2; j1, i1 = min(j0 + 2, H), min(i0 + 2, W); m = M[j0, i0]; lo = hi = Z[j0, i0]; one = m >= 0
            for j in range(j0, j1):
                for i in range(i0, i1): one = one and M[j, i] == m; lo = min(lo, Z[j, i]); hi = max(hi, Z[j, i])
            one = one and hi - lo < 6. * pix * lo; have = False; nx = ny = nz = t0 = t1 = 0.
            for j in range(j0, j1):
                for i in range(i0, i1):
                    m = M[j, i]
                    if m < 0: continue
                    dx, dy, dz = ray(i, j, W, H, C); t = Z[j, i]; x, y, z = ex + dx * t, ey + dy * t, ez + dz * t
                    if not one: nx, ny, nz, t0, t1 = lit_(x, y, z, t, m, pix, RB, HL, K, A, N, L)
                    elif not have: a, b, c = ray(i0 + .5, j0 + .5, W, H, C); q = (lo + hi) / 2; nx, ny, nz, t0, t1 = lit_(ex + a * q, ey + b * q, ez + c * q, q, m, pix, RB, HL, K, A, N, L); have = True
                    F[j, i] = rule(x, y, z, nx, ny, nz, m, HL, K, A); T0[j, i] = t0; T1[j, i] = t1
    return M, T0, T1, F, Z
# ------------------------------------------------------------------ the hand and its sleeve: from the wreck's folder (D2: nearby.py), as they are there
SLV, SLVIN = 6, 7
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
@njit(parallel=True, fastmath=True)
def _arm(X0, Y0, w, h, W, H, C, P, S, L, amb, eps, far, up):
    M = np.full((h, w), -1, np.int16); T = np.zeros((h, w), np.float32); F = np.zeros((h, w), np.float32); Z = np.full((h, w), 1e9, np.float32)
    for jj in prange(h):
        for ii in range(w):
            i, j = ii + X0, jj + Y0; dx, dy, dz = ray(i, j, W, H, C); t = .05; m = -1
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
for k_, r_ in {0: [0, 1, 8, 14, 14, 15], 1: [1, 8, 14, 15, 15], 2: [0, 0, 1, 8, 9, 9], 3: [0, 0, 1], 4: [1, 8, 14, 14, 15], 6: [0, 1, 14, 14, 14, 14, 15], 7: [0, 0, 1, 14]}.items(): HR[k_, :len(r_)] = r_; HRN[k_] = len(r_)
def rect(cam, w, h, pts, r):
    k = cam.mm / 36 * w; b = [w, 0, h, 0]
    for p in pts:
        q = np.asarray(p, float) - cam.eye; f = q @ cam.f
        if f < r * .8: return 0, w, 0, h
        x, y, R = w / 2 + q @ cam.r / f * k, h / 2 - q @ cam.u / f * k, r / max(f - r, .05) * k; b = [min(b[0], x - R), max(b[1], x + R), min(b[2], y - R), max(b[3], y + R)]
    return max(int(b[0]), 0), min(int(b[1]) + 1, w), max(int(b[2]), 0), min(int(b[3]) + 1, h)
def draw_arm(img, Z, cam, w, h, HP, S, lights, amb, pitch):
    r = HP[29] * HP[12] * 1.05; b0, b1 = rect(cam, w, h, [HN._world(HP, HP[26:29])], r), rect(cam, w, h, [S[:3], S[3:6]], S[7] + .03); X0, X1, Y0, Y1 = min(b0[0], b1[0]), max(b0[1], b1[1]), min(b0[2], b1[2]), max(b0[3], b1[3])
    if X1 <= X0 or Y1 <= Y0: return
    far = max(np.linalg.norm(np.asarray(p) - cam.eye) for p in (HP[:3], S[:3], S[3:6])) + .3; M, T, F, Z_ = _arm(X0, Y0, X1 - X0, Y1 - Y0, w, h, cam.row(), HP, S, np.array(lights, float).reshape(-1, 14), amb, .5 / (cam.mm / 36) / w, far, V3(0, 0, 1))
    im = burin.engrave(M.astype(np.int64), np.minimum(T, 1.), F, np.full(M.shape, -1, np.int8), HR, HRN, np.ones(8, np.int64), pitch, .08, LIN); a, b = img[Y0:Y1, X0:X1], Z[Y0:Y1, X0:X1]; k = (Z_ < b) & (M >= 0); a[k] = im[k]; b[k] = Z_[k]
# ------------------------------------------------------------------ the big shadow
@njit(fastmath=True, inline='always')
def cage(x, y, z):
    """the lamp without its glass, its sleeve up"""
    q = ln(x, y, z - .06) - .21
    if q > .09: return q
    r = math.hypot(x, y); d = min(cyl(x, y, z + .082, .078, .014, .005), cyl(x, y, z + .064, .064, .010, .004)); d = min(d, max(math.hypot((abs(x) - abs(y)) * .7071, (abs(x) + abs(y)) * .7071 - .073) - .0055, abs(z) - .075)); d = min(d, math.hypot(r - .073, z) - .0035)
    d = min(d, cyl(x, y, z - .088, .078, .010, .004)); d = min(d, max(cap(x, y, z, 0., 0., .095, 0., 0., .138, .070, .026), .076 - z)); d = min(d, cyl(x, y, z - .155, .020, .014, .004)); d = min(d, max(abs(r - .086) - .004, abs(z - .132) - .074)); return min(d, math.hypot(math.hypot(x, z - .205) - .034, y) - .0065)
@njit(parallel=True, fastmath=True)
def shadow(W, H, C, M, Z, S, S2, K, A, G, AL, P, SL, lamp_, arm_, hard):
    """for every 2 x 2 samples on wall and ribs: how much of the light at S comes past the hook, and of the light at S2 past the lamp and the hand. S2: seen from our own eye a shadow lies exactly behind what throws it; so a lamp that is only just being taken to the hook has none yet, and as S2 goes from the eye to S it comes out from behind and grows"""
    hh, ww = (H + 1) // 2, (W + 1) // 2; O = np.ones((hh, ww), np.float32)
    for bj in prange(hh):
        for bi in range(ww):
            j, i = min(bj * 2, H - 1), min(bi * 2, W - 1); m = M[j, i]
            if m != WALL and m != RIB: continue
            dx, dy, dz = ray(i + .5, j + .5, W, H, C); t = Z[j, i]; x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; lx, ly, lz = S[0] - x, S[1] - y, S[2] - z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D; s = .02; a = 1.; b = 1.; c = 1.
            for _ in range(80):
                if s > D - .02: break
                px, py, pz = x + lx * s, y + ly * s, z + lz * s; X, Z_ = px * A[0] + pz * A[1], pz * A[0] - px * A[1]; q = ln(X, py, Z_ + .105) - .15
                if q < .09: q = horn(X, py, Z_, K, A[3], A[4])
                e = ln(px, py - .2, pz) - .26
                if e < .09: e = min(cap(px, py, pz, 0., .30, .010, 0., .004, .0015, .0130, .0054), cap(px, py, pz, 0., .004, .0015, .0, -.018, .0075, .0054, .0036))
                q = min(q, e); a = min(a, max(hard * q / s, 0.))
                if a <= .01: break
                s += clamp(q, .004, .2)
            if a > .01 and (lamp_ > 0 or arm_ > 0): lx, ly, lz = S2[0] - x, S2[1] - y, S2[2] - z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D
            if lamp_ > 0 and a > .01:                                                       # the lamp as it looks from the side, thrown to where its shadow falls: from the light itself one would see down on its foot
                s = (G[1] - y) / ly; px, py, pz = x + lx * s, G[1], z + lz * s; n = math.sqrt(lx * lx + ly * ly); vx, vy = lx / n, ly / n; s = -.13; q = 1.
                while s < .13:
                    gx, gy, gz = px + vx * s - G[0], vy * s, pz - G[2]; d = cage(AL[0, 0] * gx + AL[0, 1] * gy + AL[0, 2] * gz, AL[1, 0] * gx + AL[1, 1] * gy + AL[1, 2] * gz, AL[2, 0] * gx + AL[2, 1] * gy + AL[2, 2] * gz); q = min(q, d)
                    if d < .0003: break
                    s += max(d, .002)
                b = q / .0045
            if arm_ > 0 and a > .01 and b > .01:
                s = .02
                for _ in range(80):
                    if s > D - .10: break
                    q = arm(x + lx * s, y + ly * s, z + lz * s, P, SL)[0]; c = min(c, max(hard * q / s, 0.))
                    if c <= .01: break
                    s += clamp(q, .004, .2)
            a = clamp(a, 0., 1.); b = clamp(b, 0., 1.); c = clamp(c, 0., 1.); a = a * a * (3 - 2 * a); b = b * b * (3 - 2 * b); c = c * c * (3 - 2 * c); O[bj, bi] = min(a, min(b, c))
    return O
# ------------------------------------------------------------------ the picture
MM, FAR = 32., 2.25
CAM = Cam(V3(-.405, -FAR, -.225), V3(-.405, 0., -.225), MM)
def page(u, v, y):
    """the place Y = y that is seen at (u, v) of the frame"""
    W, H = 1.92, 1.08; d = CAM.f + (CAM.r * (u - .5) + CAM.u * (.5 - v) * H / W) * 36. / MM; return CAM.eye + d * (y - CAM.eye[1]) / d[1]
GRAIN = (.5195, .4185)                                                                      # where the last light of D12 is
HELD = page(.785, .520, -.36)                                                               # where the lamp is held, and where the light stays that throws the shadow: her mouth in K1
def body(tilt, spin):
    """rows: the lamp's own axes. tilt: degrees its top leans to the left (its foot to the right); spin: how far its ring is turned out of the picture's plane"""
    a, b = math.radians(tilt), math.radians(spin); U = V3(-math.sin(a), 0, math.cos(a)); x = V3(math.cos(a), 0, math.sin(a)) * math.cos(b) + V3(0, 1, 0) * math.sin(b); return np.array([x, np.cross(U, x), U])
SPIN, REST = 58., .2325
FIRST = 13.                                                                                # how far it is held to the right when it is let go, degrees
def swing(t):
    """how far the lamp, and the hook with it, hangs to the right, in degrees"""
    a, b = C('hung'), C('lets_go')
    def f(q): return FIRST * math.cos(2 * math.pi * max(q - b, 0.) / 1.36) * math.exp(-max(q - b, 0.) / 1.15)
    return f(t), .5 * f(t - .05) * sm(a - .02, a + .12, t)
def carried(t):
    """the lamp: where its glass is, how it leans, how far the hook has turned"""
    a = C('hung'); be, al = swing(t); c, s = math.cos(math.radians(al)), math.sin(math.radians(al)); at = seat_of_ring(); at = V3(at[0] * c - at[2] * s, at[1], at[0] * s + at[2] * c); G = at - body(be, SPIN)[2] * REST
    if t >= a: return G, be, al
    K = hook_(); tip = V3(K[-1, 0], K[-1, 1], K[-1, 2]); hole = tip + V3(.020, 0., .030); G1, l1 = hole - body(30., SPIN)[2] * .205, 30.; hole = tip + V3(-.004, 0, -.030); G2, l2 = hole - body(25., SPIN)[2] * .205, 25.; e0 = V3(*G)
    p = [(a - .50, *HELD, 7.), (a - .20, *G1, l1), (a - .10, *G2, l2), (a, *e0, be)]; q = [keys(t, *[(k[0], k[i]) for k in p]) for i in range(1, 5)]; return V3(*q[:3]), q[3], al
UNDER, STAYS, GOES = .34, 1.00, 1.60                                                       # after it has let go: the hand is under the lamp; it stays there, open, until; it is gone
def hand_of(q, G, AL, U0):
    """their right hand: it holds the ring from the right, between thumb and fingertips; opens; waits open under the lamp, as one does who is not sure that a hook will hold; goes. U0: where the glass is when nothing swings"""
    b = C('lets_go'); U = AL[2]; side = unit(AL[0] * (1 if AL[0][0] > 0 else -1)); face = unit(np.cross(side, U)); face = face * (1 if face[1] < 0 else -1); o = sm(b - .10, b + .10, q); u = sm(b + .03, b + UNDER, q); g = sm(b + STAYS, b + GOES, q)
    H = HN.on_sheet(G + U * .212 + side * .030, face, unit(-side * .9 - U * .1), right=True, shape=HN.PINCH); f0, n0 = unit(H['f']), unit(H['n']); f1, n1 = unit((-.96, .16, .14)), unit((.16, -.50, .86)); c = U0 + V3(.30 * (G[0] - U0[0]) + .012, -.030, -.096 - .068); at1 = c - f1 * .088 - n1 * .018
    R0, R1 = np.array([f0, n0, np.cross(f0, n0)]).T, np.array([f1, unit(n1 - f1 * (n1 @ f1)), np.cross(f1, unit(n1 - f1 * (n1 @ f1)))]).T; v = Rotation.from_matrix(R1 @ R0.T).as_rotvec(); R = Rotation.from_rotvec(v * u).as_matrix() @ R0
    at = mix(H['at'] + V3(.020, -.028, .010) * o, at1, u) + V3(.05, -.09, -.01) * math.sin(math.pi * u) + V3(.72, -.36, -.46) * g ** 1.4; sh = HN.blend(HN.blend(H['shape'], HN.blend(HN.RELAXED, HN.FLAT, .55), o), HN.blend(HN.RELAXED, HN.FLAT, .42), u); fore = unit(mix(V3(.74, -.46, -.50), V3(.84, -.42, -.40), u))
    P = HN.pose(at=at, f=R[:, 0], n=R[:, 1], right=True, shape=sh, wrap=1., scale=1.04, fore=fore, forelen=.12); return P, sleeve(P[:3] + fore * .05, P[:3] + fore * .95, .047, .090), g < 1
def D13(t, W, H, ss=2):
    """one grain of light in the dark; it comes near, and there is a hook with nothing on it, and its shadow. A lamp is hung on it, and let go; a hand waits under it, until it is sure; it swings, and what it throws at the ribs swings, until both are nearly still"""
    q = two(t); a, b = C('hung'), C('lets_go'); w, h = W * ss, H * ss; pitch = 5.6 * ss * W / 1280; near = sm(-.06, .66, t); k = sm(.26, 1.0, t) ** 1.5; G, be, al = carried(q); AL = body(be, SPIN); far = t < a - .5; img = np.zeros((h, w, 3), np.float32) + LIN[0]; Z = np.full((h, w), 1e9, np.float32)
    if far: u, v = (mix(m, n, sm(0., .70, t)) for m, n in zip(GRAIN, (.785, .520))); G = page(u, v, math.exp(mix(math.log(15.), math.log(FAR - .36), near)) - FAR)
    if k > 0:
        go = sm(a - .46, a - .02, q); S = HELD + V3(.045, 0, 0) * go; S2 = mix(CAM.eye, S, go ** .6); A = V3(math.cos(math.radians(al)), math.sin(math.radians(al)), 1., RM, RT); HL = np.zeros(HEAD + 4 * ROW_); HL[5:7] = 1., .40; HL[12] = -2.0; HL[16:18] = .02, math.radians(202.); HL[HEAD:] = belts_(); still = seat_of_ring() - V3(0, 0, REST)
        pool = V3(-.10, -.27, -.10) + (G - still) * .6 * (q >= a); L = np.array([[*pool, 2.25 * k, .66, 9., 1., 0., 0.], [*G, 1.7 * k, .55, 14., 0., 1., 0.], [*(S * .75 + G * .25), 1.05 * k, .60, 9., 0., 0., 1.]]); M, T0, T1, F, Z = see(w, h, CAM.row(), RIBS, HL, hook_(), A, L)
        P, SL, there = hand_of(q, G, AL, still); O = shadow(w, h, CAM.row(), M, Z, S, S2, hook_(), A, G, AL, P, SL, 1. if go > 0 else 0., 1. if go > 0 and there else 0., 64.); O = np.repeat(np.repeat(O, 2, 0), 2, 1)[:h, :w]; T1 = T1 * O; T0 = T0 * (.10 + .10 * k); warm = T1 > T0
        img = engrave(np.where(M >= 0, M + FAM * warm, -1).astype(np.int16), np.where(warm, T1 + .3 * T0, T0 + .3 * T1).astype(np.float32), F, np.full(M.shape, -1., np.float32), np.full(M.shape, -1, np.int8), RI, NI, np.ones(2 * FAM, np.int64), pitch, .08, LIN)
    m_, t_, f_, g_, z_ = lantern._see(w, h, CAM.row(), G, AL, 0., mix(.70, 1., k), .22 * k); i_ = engrave(m_, t_, f_, g_, np.full(m_.shape, -1, np.int8), lantern.R_, lantern.N_, np.ones(3, np.int64), pitch, .08, LIN); c = (z_ < 1e8) if far else z_ < Z; img[c] = i_[c]; Z[c] = z_[c]
    if k > 0 and there: draw_arm(img, Z, CAM, w, h, P, SL, [light(1, tuple(G), 1.6 * k, 15, .70), light(1, tuple(G + V3(-.05, -.60, .10)), .80 * k, 14, .70)], .05 * k, pitch * 1.08)
    if near < 1: point(img, np.full_like(Z, 1e9), CAM, G, 2.2 * (1 - sm(.3, .5, near)), n=1.5, step=3.6 + 16. * near ** 2, fat=1.2, hide=1., k=1 - sm(.45, .95, near))
    return burin.down(img, ss)
