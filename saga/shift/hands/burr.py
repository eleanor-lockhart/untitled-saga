"""The press for close things: burin's line, a quicker walk, two lights kept apart.

One sample a pixel is traced; tone and line number are smooth over a form, so between four samples that agree they are filled in, and only edges are walked again at
the full `ss` x `ss`. A block of rays starts together where the nearest surface could first be. The hand fills a third of a 1280 frame in about a second on 8 threads.

    G = trace(scene, surf, cam, W, H, P, lights, ...)     scene(x, y, z, P) -> d, m      surf(x, y, z, nx, ny, nz, m, P) -> material, line number, patch
                                                          patch: a different whole number wherever the lines start afresh (each finger, the palm), so that nothing is filled in across the seam
    img = cut(G, ramps, pitch, ...)                       ramps[m] = (by the cold light, by the warm one), registers dark to light
lights: burin.light(...) rows; class 14 or 15 is warm, anything else cold. light(..., near=r) for a directional or point light r units wide, for soft edges.
    beam(pos, power, cls, along, front, back, soft)       a directional light that is only on between two edges, so that it can come across a thing"""
import sys, math, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [p for p in (str(ROOT / 'saga'), str(ROOT / 'saga/shift/common')) if p not in sys.path]
import numpy as np
from numba import njit, prange
import burin
from burin import ln, clamp, Cam, light
def beam(pos, power, cls, along, front, back, soft, near=.03): p, a = np.array(pos, float), np.array(along, float); p /= np.linalg.norm(p); a /= np.linalg.norm(a); return [2, *p, power, cls, soft, *a, front, back, -1, near]
B = 8                                                                                                    # rays that start together
@njit(parallel=True, fastmath=True)
def _start(scene, W, H, C, P, far, near):
    """how far every ray of a block may go before anything can be hit"""
    bw, bh = (W + B - 1) // B, (H + B - 1) // B; T = np.full((bh, bw), far + 1., np.float32); ta = (B * .7072 + 1.) / (C[12] * W)
    for j in prange(bh):
        for i in range(bw):
            sx, sy = (i * B + B * .5 - W / 2) / W, (H / 2 - j * B - B * .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t = near
            for _ in range(120):
                d = scene(C[0] + dx * t, C[1] + dy * t, C[2] + dz * t, P)[0]; r = t * ta * 1.03
                if d < r + .0018: break                                                                  # (small things that a scene only measures from near: nails, seams)
                t += (d - r - .0015) * .9
                if t > far: break
            T[j, i] = t
    return T
@njit(fastmath=True)
def _one(scene, surf, sx, sy, C, P, L, far, amb, eps, t, aor, step):
    """one ray -> material, warm tone, cold tone, line number, depth, patch"""
    dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; m = -1; mm = -1; ox, oy, oz = C[0], C[1], C[2]
    if t > far: return -1, 0., 0., 0., 1e9, -1
    for _ in range(220):
        d, mm = scene(ox + dx * t, oy + dy * t, oz + dz * t, P)
        if d < eps * t + 1e-6: m = mm; break
        t += d * step
        if t > far: return -1, 0., 0., 0., 1e9, -1
    if m < 0: m = mm
    x, y, z = ox + dx * t, oy + dy * t, oz + dz * t; e = max(1.2e-4, t * eps * 1.2)
    a = scene(x + e, y - e, z - e, P)[0]; b = scene(x - e, y - e, z + e, P)[0]; c = scene(x - e, y + e, z - e, P)[0]; g = scene(x + e, y + e, z + e, P)[0]
    nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n
    oc = 0.; w = 1.
    for q in range(1, 5): h = aor * q; oc += max(h - scene(x + nx * h, y + ny * h, z + nz * h, P)[0], 0.) / h * w; w *= .6
    ao = clamp(1 - .46 * oc, .10, 1.); W_ = 0.; K_ = amb * ao; px, py, pz = x + nx * e * 2.5, y + ny * e * 2.5, z + nz * e * 2.5
    for l in range(L.shape[0]):
        q = L[l]
        if q[4] <= 0: continue
        if q[0] == 0: lx, ly, lz, D = q[1], q[2], q[3], far; at = 1.
        elif q[0] == 2:                                                                                  # a wide beam going by: lit between two moving edges, q[11] behind and q[10] in front, along q[7:10]; q[6] how soft
            lx, ly, lz, D = q[1], q[2], q[3], far; u = x * q[7] + y * q[8] + z * q[9]; w = clamp((q[10] - u) / q[6], 0., 1.); at = w * w * (3 - 2 * w); w = clamp((u - q[11]) / q[6], 0., 1.); at *= w * w * (3 - 2 * w)
            if at <= 0: continue
        else:
            lx, ly, lz = q[1] - x, q[2] - y, q[3] - z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D; at = 1. / (1. + (D / q[6]) ** 2); co = -(lx * q[7] + ly * q[8] + lz * q[9])
            if co < q[11]: continue
            if q[10] > q[11]: u = clamp((co - q[11]) / (q[10] - q[11]), 0., 1.); at *= u * u * (3 - 2 * u)
        nl = nx * lx + ny * ly + nz * lz
        if nl <= 0: continue
        v = q[4] * at * nl
        if v < .012: continue
        sh = 1.; s = max(.0022, 3 * e); soft = 1 / max(q[13], .03)
        for _ in range(48):
            if s > D or s > .42: break
            d, mm = scene(px + lx * s, py + ly * s, pz + lz * s, P)
            if mm == q[12]: d = max(d, .02)
            if d < .00025: sh = 0.; break
            sh = min(sh, soft * d / s)
            if sh < .02: sh = 0.; break
            s += max(d * .95, .0011)
        v *= clamp(sh, 0., 1.) * (.55 + .45 * ao)
        if q[5] >= 14: W_ += v
        else: K_ += v
    m, f, k = surf(x, y, z, nx, ny, nz, m, P); return m, W_, K_, f, t, k
@njit(parallel=True, fastmath=True)
def _pass(scene, surf, W, H, ss, C, P, L, far, amb, eps, aor, step, T0):
    # ---- one ray a pixel, with a border of one
    w, h = W + 2, H + 2; M = np.empty((h, w), np.int16); A = np.empty((h, w), np.float32); K = np.empty((h, w), np.float32); F = np.empty((h, w), np.float32); Z = np.empty((h, w), np.float32); Q = np.empty((h, w), np.int16)
    for j in prange(h):
        for i in range(w):
            ii, jj = min(max(i - 1, 0), W - 1) // B, min(max(j - 1, 0), H - 1) // B; t0 = T0[jj, ii]
            M[j, i], A[j, i], K[j, i], F[j, i], Z[j, i], Q[j, i] = _one(scene, surf, (i - .5 - W / 2) / W, (H / 2 - j + .5) / W, C, P, L, far, amb, eps, t0, aor, step)
    SW, SH = W * ss, H * ss; m = np.empty((SH, SW), np.int16); a = np.empty((SH, SW), np.float32); k = np.empty((SH, SW), np.float32); f = np.empty((SH, SW), np.float32); zz = np.empty((SH, SW), np.float32); done = np.zeros(SH, np.int64)
    for j in prange(SH):
        y = (j + .5) / ss + .5; y0 = int(y); v = y - y0
        for i in range(SW):
            x = (i + .5) / ss + .5; x0 = int(x); u = x - x0; m0 = M[y0, x0]; q0 = Q[y0, x0]
            same = m0 == M[y0, x0 + 1] and m0 == M[y0 + 1, x0] and m0 == M[y0 + 1, x0 + 1] and q0 == Q[y0, x0 + 1] and q0 == Q[y0 + 1, x0] and q0 == Q[y0 + 1, x0 + 1]
            if same and m0 >= 0:
                za, zb, zc, zd = Z[y0, x0], Z[y0, x0 + 1], Z[y0 + 1, x0], Z[y0 + 1, x0 + 1]; tol = .006 * za
                if abs(za + zd - zb - zc) > tol or abs(za - zd) > tol * 3 or abs(zb - zc) > tol * 3: same = False
                elif abs(F[y0, x0] + F[y0 + 1, x0 + 1] - F[y0, x0 + 1] - F[y0 + 1, x0]) > .35: same = False
            if same:
                m[j, i] = m0
                if m0 < 0: a[j, i] = 0; k[j, i] = 0; f[j, i] = 0; zz[j, i] = 1e9; continue
                c0, c1, c2, c3 = (1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v; a[j, i] = A[y0, x0] * c0 + A[y0, x0 + 1] * c1 + A[y0 + 1, x0] * c2 + A[y0 + 1, x0 + 1] * c3; k[j, i] = K[y0, x0] * c0 + K[y0, x0 + 1] * c1 + K[y0 + 1, x0] * c2 + K[y0 + 1, x0 + 1] * c3
                f[j, i] = F[y0, x0] * c0 + F[y0, x0 + 1] * c1 + F[y0 + 1, x0] * c2 + F[y0 + 1, x0 + 1] * c3; zz[j, i] = za * c0 + zb * c1 + zc * c2 + zd * c3
            else:
                ii, jj = min(i // ss, W - 1) // B, min(j // ss, H - 1) // B; done[j] += 1
                m[j, i], a[j, i], k[j, i], f[j, i], zz[j, i], _q = _one(scene, surf, (i + .5 - SW / 2) / SW, (SH / 2 - j - .5) / SW, C, P, L, far, amb, eps, T0[jj, ii], aor, step)
    return m, a, k, f, zz, done.sum()
def trace(scene, surf, cam, W, H, P, lights, ss=3, far=3., near=.05, amb=.10, aor=.0045, step=.9, eps=None):
    C = cam.row(); L = np.array(lights, float).reshape(-1, 14); eps = eps or .28 / (C[12] * W); T0 = _start(scene, W, H, C, P, far, near)
    m, a, k, f, z, n = _pass(scene, surf, W, H, ss, C, P, L, far, amb, eps, aor, step, T0); return dict(M=m, warm=a, cold=k, F=f, Z=z, ss=ss, W=W, H=H, share=n / m.size)
def table(ramps):
    """{material: cold ramp, or (cold, warm)} -> what cut() wants. Materials 0..127"""
    R = np.zeros((256, 8), np.int64); N = np.full(256, 2, np.int64)
    for m, r in ramps.items():
        a, b = r if isinstance(r, tuple) else (r, r); R[m, :len(a)] = a; N[m] = len(a); R[m + 128, :len(b)] = b; N[m + 128] = len(b)
    return R, N, np.ones(256, np.int64)
def cut(G, tab, pitch=None, warmer=1.0, spill=.30, gap=.10, tone=None):
    """the picture, linear, at the full sampling. pitch: pixels between engraved lines (4.3 at 720 lines). warmer: how much the warm light is preferred where both fall"""
    ss = G['ss']; pitch = pitch or max(6.5 * G['H'] / 1080, 2.6); a, k = G['warm'], G['cold']; w = a * warmer > k; T = np.where(w, a + spill * k, k + spill * a); T = tone(G, T, w) if tone else T
    M = G['M']; M2 = np.where((M >= 0) & w, M + 128, M).astype(np.int16); return burin.engrave(M2, T.astype(np.float32), G['F'], np.full(M.shape, -1, np.int8), tab[0], tab[1], tab[2], pitch * ss, gap, burin.LIN)
down = burin.down
