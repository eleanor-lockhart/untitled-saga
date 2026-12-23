"""Alison's body in an insert of bits.py (W1): crew5's jacket, arms and hips under the big collar of act5's bust. crew5's jacket climbs up her neck, where that collar has to stand, so a cone is cut out of it there.
Traced by itself and laid into the passes by depth: it takes no shadow from the insert and throws none on it.   p = body(at, yaw, hand=wrist of the right hand);  wear(M, T, F, K, Z, cam, p, lights)"""
import math, numpy as np, burin, crew5 as CR, bits as B
from numba import njit, prange
from burin import ln, clamp
BASE = 100                                                                               # her jacket, trim, skin ... are CR's numbers + this, in the tables of bits.py
RAMPS = {CR.JACKET: [0, 0, 1, 2, 3], CR.TRIM: [0, 1, 8, 9, 10], CR.SKIN: [0, 1, 2, 3, 9], CR.TROUSER: [0, 0, 1, 2], CR.BOOT: [0, 0, 1, 8]}
@njit(fastmath=True)
def scene(x, y, z, P):
    d, m = CR.people(x, y, z, P)
    if d < .10:
        X, Y, Z = x - P[2], y - P[3], z - P[4]; a = X * P[5] + Y * P[6] + Z * P[7]; b = X * P[8] + Y * P[9] + Z * P[10] + .022; c = X * P[11] + Y * P[12] + Z * P[13]
        if c > -.26:
            k = .5 - .5 * b / (ln(a, b, 0.) + 1e-9); top = -.126 + .048 * k ** .8; v = clamp((c + .176 - .014 * k) / (top + .176 - .014 * k), 0., 1.4) ** 1.3; rx = .058 + .054 * v + .005; ry = .060 + .044 * v + .005; e = (math.sqrt((a / rx) ** 2 + (b / ry) ** 2) - 1) * min(rx, ry) * .8; d = max(d, -max(e, -.186 - c))
        if P[20] > 0:                                                                    # her right sleeve ends short of the wrist: the cuff is film.py's
            X, Y, Z = x - P[14], y - P[15], z - P[16]; s = X * P[17] + Y * P[18] + Z * P[19]; r = math.sqrt(max(X * X + Y * Y + Z * Z - s * s, 0.)); d = max(d, -max(s - P[20], r - .052, -.08 - s))
    return d, m
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P): return CR.people_phase(x, y, z, m, P)
def body(at, yaw=0., hand=None, elbow=(1., -.5, -.6), left=(-.25, .02, .80), lean=0., cut=.10, **kw):
    """at: the middle of her head, as act5.put wants it. yaw: degrees she is turned toward the right side of her. hand: where the wrist of her right hand is; the hand itself is somebody else's (hand.py)"""
    a = math.radians(yaw); A = CR.frame((math.sin(a), math.cos(a), 0)); q = dict(A=A, handl=left, elbr=elbow, chest=(0, lean, 0), **kw); p = CR.pose('alison', **q); o = np.asarray(at, float) - p['H']
    p = CR.pose('alison', at=tuple(o), handr_w=None if hand is None else tuple(hand), **q); p['P'][CR.oHR:CR.oHR + 3] += 60.; p['P'][CR.oD + 6] = 0.; w, e = p['j']['wr'], p['j']['er']; p['room'] = [*at, *A[0], *A[1], *A[2], *w, *CR.unit(e - w), cut]; return p
def pack(p): return CR.pack([p], p['room'])
def elbow(p): return p['j']['er']
@njit(parallel=True, fastmath=True)
def _trace(Zs, C, V, L, amb, eps):
    """CR.trace, but a ray ends where the picture already has something: only what will be seen of her is worked out"""
    H, W = Zs.shape; M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); K = np.full((H, W), -1, np.int8); Z = np.full((H, W), 1e9, np.float32)
    for b in prange((H + 1) // 2):
        j = 2 * b
        for i in range(0, W, 2): M[j, i], T[j, i], F[j, i], K[j, i], Z[j, i] = CR._ray(scene, phase, i, j, W, H, C, V, L, min(float(Zs[j, i]) + .01, 3.), amb, eps)
    for j in prange(H):
        for i in range(W):
            if (i | j) & 1 == 0: continue
            a, c = j & ~1, i & ~1; b, d = min(a + 2, (H - 1) & ~1), min(c + 2, (W - 1) & ~1); m = M[a, c]; ok = M[a, d] == m and M[b, c] == m and M[b, d] == m
            if ok and m < 0: continue
            if ok:
                t0, t1, t2, t3 = T[a, c], T[a, d], T[b, c], T[b, d]; f0, f1, f2, f3 = F[a, c], F[a, d], F[b, c], F[b, d]; z = Z[a, c]; k = K[a, c]
                ok = K[a, d] == k and K[b, c] == k and K[b, d] == k and max(t0, t1, t2, t3) - min(t0, t1, t2, t3) < .07 and abs(f0 + f3 - f1 - f2) < .08 and abs(f1 - f0) < 1.5 and abs(f2 - f0) < 1.5 and max(abs(Z[a, d] - z), abs(Z[b, c] - z), abs(Z[b, d] - z)) < .012
                if ok: u, v = (i - c) * .5, (j - a) * .5; M[j, i] = m; K[j, i] = k; T[j, i] = (t0 * (1 - u) + t1 * u) * (1 - v) + (t2 * (1 - u) + t3 * u) * v; F[j, i] = (f0 * (1 - u) + f1 * u) * (1 - v) + (f2 * (1 - u) + f3 * u) * v; Z[j, i] = (z * (1 - u) + Z[a, d] * u) * (1 - v) + (Z[b, c] * (1 - u) + Z[b, d] * u) * v
            if not ok: M[j, i], T[j, i], F[j, i], K[j, i], Z[j, i] = CR._ray(scene, phase, i, j, W, H, C, V, L, min(float(Zs[j, i]) + .01, 3.), amb, eps)
    return M, T, F, K, Z
def wear(M, T, F, K, Z, cam, p, L, amb=.03, rims=()):
    """her, behind and between what is in the picture already"""
    h, w = M.shape; m, t, f, k, z = _trace(Z, cam.row(), CR.variants(pack(p)), np.array(L, float), amb, .5 / cam.mm * 36 / w); [CR.edge_light(m, t, f, k, z, cam, *q) for q in rims]
    RA, NR, OW = CR.ramps(); a = CR.MAT('alison'); B.RA[BASE:BASE + 28], B.NR[BASE:BASE + 28], B.OWN[BASE:BASE + 28] = RA[a:a + 28], NR[a:a + 28], OW[a:a + 28]
    for i, r in RAMPS.items(): B.ramp(BASE + i, r)
    q = (m >= a) & (z < Z); M[q] = m[q] - a + BASE; T[q] = t[q]; F[q] = f[q]; K[q] = k[q]; Z[q] = z[q]
