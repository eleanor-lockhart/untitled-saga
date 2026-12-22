"""One picture out of two kinds of thing: solids (a distance function) and cloth (triangles). Every light is a patch, not a point, so its edge is a gradation the engraver can cut.
    see(scene, shade, ...): what is seen, and what casts shadows -> layers; kept apart (key, rim, lamp, air), so that a picture can be relit without tracing it again
    cut(...) -> the engraving"""
from cloth import *
import cv2, burin
@njit(cache=True)
def tree(lo, hi):
    """a bounding-box tree over triangles: nodes (lo, hi), left child or first, count"""
    n = lo.shape[0]; o = np.arange(n); mid = (lo + hi) * .5; B = np.zeros((2 * n, 6)); A = np.zeros((2 * n, 2), np.int64); st = [(0, 0, n)]; used = 1
    while len(st):
        k, a, b = st.pop(); l = np.full(3, 1e18); h = np.full(3, -1e18); cl = l.copy(); ch = h.copy()
        for i in range(a, b):
            for q in range(3): l[q] = min(l[q], lo[o[i], q]); h[q] = max(h[q], hi[o[i], q]); cl[q] = min(cl[q], mid[o[i], q]); ch[q] = max(ch[q], mid[o[i], q])
        B[k, :3] = l; B[k, 3:] = h
        if b - a <= 4: A[k, 0] = a; A[k, 1] = b - a; continue
        ax = np.argmax(ch - cl); s = np.argsort(mid[o[a:b], ax]); o[a:b] = o[a:b][s]; m = (a + b) // 2; A[k, 0] = used; A[k, 1] = 0; st.append((used, a, m)); st.append((used + 1, m, b)); used += 2
    return B[:used], A[:used], o
def pack(ms):
    """several finished garments into one"""
    n = 0; v, f = [], []
    for m in ms: v.append(m['v']); f.append(m['f'] + n); n += len(m['v'])
    v = np.concatenate(v); f = np.concatenate(f); t = v[f]; B, A, o = tree(t.min(1), t.max(1)); cat = lambda k: np.concatenate([m[k] for m in ms])[o]
    return B.astype(np.float64), A, t[o].astype(np.float64), cat('n').astype(np.float64), cat('uv').astype(np.float64), np.concatenate([m['part'] for m in ms])[o].astype(np.int64), cat('rim').astype(np.int64)
@njit(fastmath=True, cache=True)
def hit(B, A, T, ox, oy, oz, dx, dy, dz, tmin, tmax, any_):
    ix, iy, iz = 1 / (dx if abs(dx) > 1e-12 else 1e-12), 1 / (dy if abs(dy) > 1e-12 else 1e-12), 1 / (dz if abs(dz) > 1e-12 else 1e-12); st = np.empty(64, np.int64); st[0] = 0; n = 1; best = -1; bu = 0.; bv = 0.
    while n > 0:
        n -= 1; k = st[n]; b = B[k]; a0, a1 = (b[0] - ox) * ix, (b[3] - ox) * ix; b0, b1 = (b[1] - oy) * iy, (b[4] - oy) * iy; c0, c1 = (b[2] - oz) * iz, (b[5] - oz) * iz
        lo = max(max(min(a0, a1), min(b0, b1)), max(min(c0, c1), tmin)); hi = min(min(max(a0, a1), max(b0, b1)), min(max(c0, c1), tmax))
        if lo > hi: continue
        if A[k, 1] == 0: st[n] = A[k, 0]; st[n + 1] = A[k, 0] + 1; n += 2; continue
        for q in range(A[k, 0], A[k, 0] + A[k, 1]):
            t = T[q]; e1x, e1y, e1z = t[1, 0] - t[0, 0], t[1, 1] - t[0, 1], t[1, 2] - t[0, 2]; e2x, e2y, e2z = t[2, 0] - t[0, 0], t[2, 1] - t[0, 1], t[2, 2] - t[0, 2]
            px, py, pz = dy * e2z - dz * e2y, dz * e2x - dx * e2z, dx * e2y - dy * e2x; det = e1x * px + e1y * py + e1z * pz
            if abs(det) < 1e-16: continue
            det = 1 / det; sx, sy, sz = ox - t[0, 0], oy - t[0, 1], oz - t[0, 2]; u = (sx * px + sy * py + sz * pz) * det
            if u < 0 or u > 1: continue
            qx, qy, qz = sy * e1z - sz * e1y, sz * e1x - sx * e1z, sx * e1y - sy * e1x; w = (dx * qx + dy * qy + dz * qz) * det
            if w < 0 or u + w > 1: continue
            s = (e2x * qx + e2y * qy + e2z * qz) * det
            if tmin < s < tmax:
                tmax = s; best = q; bu = u; bv = w
                if any_: return best, tmax, bu, bv
    return best, tmax, bu, bv
@njit(fastmath=True)
def blocked(scene, P, B, A, T, ox, oy, oz, dx, dy, dz, far, solid_far):
    """how much of a ray gets out: 0 or 1 by the cloth, and a short walk past the solids"""
    if hit(B, A, T, ox, oy, oz, dx, dy, dz, .004, far, True)[0] >= 0: return 0.
    s = .006
    for _ in range(60):
        if s > solid_far: break
        d = scene(ox + dx * s, oy + dy * s, oz + dz * s, P)[0]
        if d < .0006: return 0.
        s += max(d, .003)
    return 1.
def patch(d, half, n):
    """n directions spread evenly over a round patch of sky, half its half-angle in degrees"""
    d = np.asarray(d, float) / np.linalg.norm(d); a = np.cross(d, [0, 0, 1.]); a = a / np.linalg.norm(a) if np.linalg.norm(a) > 1e-6 else np.array([1., 0, 0]); b = np.cross(a, d); i = np.arange(n) + .5; r = np.sqrt(i / n) * math.tan(math.radians(half)); t = i * 2.399963
    v = d + (r * np.cos(t))[:, None] * a + (r * np.sin(t))[:, None] * b; return v / np.linalg.norm(v, axis=1, keepdims=True)
def dome(n): i = np.arange(n) + .5; z = 1 - 2 * i / n; t = i * 2.399963; r = np.sqrt(1 - z * z); return np.column_stack([r * np.cos(t), r * np.sin(t), z])
def ball(c, r, n):
    """points on a small round lamp"""
    return np.asarray(c, float) + dome(n) * r
@njit(parallel=True, fastmath=True)
def see(scene, shade, phase, paint, W, H, C, P, B, A, T, N, UV, part, rimf, KEY, RIM, LAMP, DOME, reach, air, far, eps):
    M = np.full((H, W), -1, np.int16); L = np.zeros((H, W, 5), np.float32); F = np.zeros((H, W), np.float32); Z = np.full((H, W), 1e9, np.float32); Nn = np.zeros((H, W, 3), np.float32)
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W
            dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; q, tm, bu, bv = hit(B, A, T, C[0], C[1], C[2], dx, dy, dz, .05, far, False); t = .1; m = -1; lim = tm if q >= 0 else far
            for _ in range(300):
                if t > lim: break
                d, mm = scene(C[0] + dx * t, C[1] + dy * t, C[2] + dz * t, P)
                if d < eps * t + 1e-5: m = mm; break
                t += d * .85
            sh = 1.
            if m >= 0:
                x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = max(2.5e-4, t * eps * 1.5)
                a = scene(x + e, y - e, z - e, P)[0]; b = scene(x - e, y - e, z + e, P)[0]; c = scene(x - e, y + e, z - e, P)[0]; g = scene(x + e, y + e, z + e, P)[0]
                nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n; F[j, i] = phase(x, y, z, nx, ny, nz, m, P)
            elif q >= 0:
                t = tm; x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = 1e-3; w0 = 1 - bu - bv; n0, n1, n2 = N[q, 0], N[q, 1], N[q, 2]
                nx, ny, nz = n0[0] * w0 + n1[0] * bu + n2[0] * bv, n0[1] * w0 + n1[1] * bu + n2[1] * bv, n0[2] * w0 + n1[2] * bu + n2[2] * bv; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n
                g0 = T[q]; ax, ay, az = g0[1, 0] - g0[0, 0], g0[1, 1] - g0[0, 1], g0[1, 2] - g0[0, 2]; b0, b1, b2 = g0[2, 0] - g0[0, 0], g0[2, 1] - g0[0, 1], g0[2, 2] - g0[0, 2]; fx, fy, fz = ay * b2 - az * b1, az * b0 - ax * b2, ax * b1 - ay * b0
                inside = fx * dx + fy * dy + fz * dz > 0
                if inside: nx = -nx; ny = -ny; nz = -nz
                u = UV[q, 0, 0] * w0 + UV[q, 1, 0] * bu + UV[q, 2, 0] * bv; v = UV[q, 0, 1] * w0 + UV[q, 1, 1] * bu + UV[q, 2, 1] * bv
                g1 = UV[q, 0, 2] * w0 + UV[q, 1, 2] * bu + UV[q, 2, 2] * bv; m, sh, F[j, i] = paint(part[q], u, v, g1, x, y, z, inside and rimf[q] == 0, rimf[q], P)
            else: continue
            ox, oy, oz = x + nx * e * 2, y + ny * e * 2, z + nz * e * 2; M[j, i] = m; Z[j, i] = t; Nn[j, i, 0] = nx; Nn[j, i, 1] = ny; Nn[j, i, 2] = nz; L[j, i, 4] = sh
            s = 0.; w = 0.
            for k in range(DOME.shape[0]):
                c = DOME[k, 0] * nx + DOME[k, 1] * ny + DOME[k, 2] * nz
                if c <= .05: continue
                c *= 1 + air * DOME[k, 2]; w += c
                if hit(B, A, T, ox, oy, oz, DOME[k, 0], DOME[k, 1], DOME[k, 2], .003, reach, True)[0] >= 0: continue
                hh = .05; d = scene(ox + DOME[k, 0] * hh, oy + DOME[k, 1] * hh, oz + DOME[k, 2] * hh, P)[0]; s += c * clamp(d / hh * 1.3, 0., 1.)
            L[j, i, 0] = s / max(w, 1e-6)
            for k in range(KEY.shape[0]):
                c = KEY[k, 0] * nx + KEY[k, 1] * ny + KEY[k, 2] * nz
                if c > 0: L[j, i, 1] += c * blocked(shade, P, B, A, T, ox, oy, oz, KEY[k, 0], KEY[k, 1], KEY[k, 2], 5., 1.2) / KEY.shape[0]
            for k in range(RIM.shape[0]):
                c = RIM[k, 0] * nx + RIM[k, 1] * ny + RIM[k, 2] * nz
                if c > 0: L[j, i, 2] += c * blocked(shade, P, B, A, T, ox, oy, oz, RIM[k, 0], RIM[k, 1], RIM[k, 2], 5., .5) / RIM.shape[0]
            for k in range(LAMP.shape[0]):
                lx, ly, lz = LAMP[k, 0] - x, LAMP[k, 1] - y, LAMP[k, 2] - z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D; c = (lx * nx + ly * ny + lz * nz) / (1 + (D / LAMP[k, 3]) ** 2)
                if c > 0: L[j, i, 3] += c * blocked(shade, P, B, A, T, ox, oy, oz, lx, ly, lz, D, min(D, .8)) / LAMP.shape[0]
    return M, L, F, Z, Nn
SUNC, RIMC, LAMPC = 10, 14, 15
def mix(M, L, key=1., rim=.8, lamp=0., amb=.16, gamma=1.):
    """each light has its own side; where key and rim meet there is a dark seam between them, never a jump from one colour to the other"""
    a = L[..., 0]; k = np.minimum(L[..., 1] * key * (.55 + .45 * a), 1.2) ** gamma; r = np.minimum(L[..., 2] * rim * (.4 + .6 * a), 1.); l = L[..., 3] * lamp * (.5 + .5 * a); r = r * (r > 0)
    kr = np.abs(k - r); hi, lo = np.maximum(kr, l), np.minimum(kr, l); T = amb * a + hi + .5 * lo; K = np.where(l > kr, LAMPC, np.where(k >= r, SUNC, RIMC)); K = np.where(k + r + l < .015, -1, K)
    return (T * L[..., 4]).astype(np.float32), K.astype(np.int8)
def cut(M, T, F, K, ramps, pitch, gap=.08):
    """ramps: {material: (by the key, by the rim, by the lamp)}; a ramp whose last entry is None ends in the colour of the light"""
    M2 = M.astype(np.int64).copy(); R = np.zeros((288, 8), np.int64); N = np.full(288, 2, np.int64); own = np.ones(288, np.int64)
    for m, rs in ramps.items():
        rs = list(rs) + [rs[-1]] * (3 - len(rs))
        for q, r in enumerate(rs):
            r = list(r); q = m + 96 * q
            if r[-1] is None: own[q] = 0; r[-1] = r[-2]
            R[q, :len(r)] = r; N[q] = len(r)
    M2[(M >= 0) & (K == RIMC)] += 96; M2[(M >= 0) & (K == LAMPC)] += 192; return burin.engrave(M2, T, F, K, R, N, own, pitch, gap, burin.LIN)
def soften(M, T, k):
    """the same light with its smallest steps taken out: a blur that does not cross from one material to another"""
    out = T.copy()
    for m in np.unique(M[M >= 0]):
        w = (M == m).astype(np.float32); a = cv2.GaussianBlur(T * w, (0, 0), k); b = cv2.GaussianBlur(w, (0, 0), k); s = w > 0; out[s] = (a / np.maximum(b, 1e-6))[s]
    return out
