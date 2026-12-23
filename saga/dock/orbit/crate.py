"""The lost box: one tank, whole, in its cage. Its cage is a square crossed corner to corner, which is how the warship and the Aurora draw it. Metres; after `salvage` in saga/alison/ship/vessel.py.
    draw(img, Z, cam, t, look, at, sc, c)      over a picture at twice its size. look: how far the cyan has gone over it, 0..1; sc: your units in a metre; c: the second at which it is all lit"""
import math
import numpy as np, cv2, burin
from numba import njit, prange
from burin import ln, clamp, box, cyl, cap, LIN, light
TANK, BAND, CAGE, DISC, RAYL = range(5)
R = np.zeros((5, 8), np.int64); NR = np.zeros(5, np.int64); OWN = np.zeros(5, np.int64)
for _k, _v in {TANK: [0, 1, 2, 14, 14, 15], BAND: [0, 1, 2, 3, 8, 9], CAGE: [0, 1, 2, 3, 8, 9], DISC: [0, 1, 2, 3, 8, 9], RAYL: [2, 3, 11, 12, 12]}.items(): R[_k, :len(_v)] = _v; NR[_k] = len(_v)
OWN[RAYL] = 1; A_, B_ = 2.55, 2.30
@njit(fastmath=True)
def hyp(a, b): return math.sqrt(a * a + b * b)
@njit(fastmath=True)
def crate(x, y, z):
    ax, ay, az = abs(x), abs(y), abs(z); bd = max(ax - 3.4, max(ay, az) - 2.6)
    if bd > 1.: return bd, CAGE
    r = ln(x, y, z); d = r - 1.95; m = TANK; g = hyp(y, z)
    d = max(d, -max(abs(ax - .62) - .035, 1.90 - r)); t = max(abs(r - 1.98) - .10, ax - .22)
    if t < d: d = t; m = BAND
    t = max(abs(r - 2.02) - .08, min(ay, az) - .09); t = min(t, min(cyl(y, z, ax - 2.02, .62, .22, .06), cyl(y, z, ax - 2.35, .26, .36, .04)))
    if t < d: d = t; m = BAND
    ex, ey, ez = ax - A_, ay - B_, az - B_; q = .17                                                     # twelve edges
    t = min(max(hyp(ey, ez) - q, ax - A_ - q), min(max(hyp(ex, ez) - q, ay - B_ - q), max(hyp(ex, ey) - q, az - B_ - q)))
    t = min(t, max(hyp((ay - az) * .7071, ex) - .17, ay - B_)); l = 1 / math.sqrt(A_ * A_ + B_ * B_)     # crossed ends, and one bar corner to corner on each side
    t = min(t, max(hyp((x * B_ - z * A_) * l, ey) - .10, ax - A_)); t = min(t, max(hyp((x * B_ + y * A_) * l, ez) - .10, ax - A_))
    if t < d: d = t; m = CAGE
    t = max(max(ay, az) - .34, abs(ax - A_ - .06) - .16)                                               # a small plate where the bars cross
    if t < d: d = t; m = DISC
    return d, m
@njit(parallel=True, fastmath=True, cache=True)
def trace(W, H, win, C, L, amb, eps, S0, n0, n1):
    """S0: where the cyan comes from, its own axis across the lines (3), how many lines a metre; n0..n1: which lines are there"""
    x0, y0, x1, y1 = win; M = np.full((y1 - y0, x1 - x0), -1, np.int16); T = np.zeros(M.shape, np.float32); Fz = np.zeros(M.shape, np.float32); K = np.full(M.shape, -1, np.int8); Z = np.full(M.shape, 1e9, np.float32)
    for jj in prange(y1 - y0):
        for ii in range(x1 - x0):
            j = jj + y0; i = ii + x0; sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t = .1; m = -1; mm = -1
            for _ in range(200):
                d, mm = crate(C[0] + dx * t, C[1] + dy * t, C[2] + dz * t)
                if d < eps * t + 1e-5: m = mm; break
                t += d * .9
                if t > 400.: break
            if m < 0: continue
            x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = max(4e-4, t * eps * 1.5)
            a = crate(x + e, y - e, z - e)[0]; b = crate(x - e, y - e, z + e)[0]; c = crate(x - e, y + e, z - e)[0]; g = crate(x + e, y + e, z + e)[0]; nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n
            oc = 0.; w = 1.
            for q in range(1, 4): hh = .12 * q; oc += max(hh - crate(x + nx * hh, y + ny * hh, z + nz * hh)[0], 0.) / hh * w; w *= .6
            ao = clamp(1 - .5 * oc, .15, 1.); tone = amb * ao; best = 0.; cls = -1; glow = 0.
            for l in range(L.shape[0] + 1):
                if l < L.shape[0]: q = L[l]; lx, ly, lz, D, pw, kl = q[1], q[2], q[3], 40., q[4], int(q[5])
                else:
                    if n1 <= n0: continue
                    lx, ly, lz = S0[0] - x, S0[1] - y, S0[2] - z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D; pw = 1.; kl = -9; D = 40.
                nl = nx * lx + ny * ly + nz * lz
                if nl <= .02: continue
                s = max(.01, 4 * e); ox, oy, oz = x + nx * e * 3, y + ny * e * 3, z + nz * e * 3; sh = 1.
                for _ in range(60):
                    d = crate(ox + lx * s, oy + ly * s, oz + lz * s)[0]
                    if d < .001 + e * .2: sh = 0.; break
                    s += max(d * .95, .01 + e)
                    if s > 14.: break
                if sh <= 0: continue
                if kl == -9:
                    u = (x * S0[3] + y * S0[4] + z * S0[5]) * S0[6]; k = math.floor(u + .5)
                    if k >= n0 and k <= n1 and (abs(u - k) < .13 or m == CAGE or m == DISC): glow = .30 + .75 * nl if m == CAGE or m == DISC else .97; m = RAYL
                    continue
                v = pw * nl * (.5 + .5 * ao); tone += v
                if v > best: best = v; cls = kl
            M[jj, ii] = m; T[jj, ii] = glow if m == RAYL else tone; K[jj, ii] = cls if best > .3 * tone else -1; Z[jj, ii] = t; Fz[jj, ii] = (x * .8 + z * .6) * 9. if m == TANK else (x + .7 * z + .4 * y) * 8.
    return M, T, Fz, K, Z
def axes(yaw, pitch, roll):
    a, b, c = yaw, pitch, roll; X = np.array([math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b)]); Y = np.array([-math.sin(a), math.cos(a), 0.]); Z = np.cross(X, Y); return np.array([X, Y * math.cos(c) + Z * math.sin(c), Z * math.cos(c) - Y * math.sin(c)])
def draw(img, Z, cam, t, look, at, sc, c, amb=.10, halo=5.):
    # as the cyan settles on it, its end is square to us: the sign
    H, W = Z.shape; k = 1 - min(max((t - .0) / (c + .35), 0.), 1.); k = k * k * (3 - 2 * k) * .35 + k * .65; late = max(0., t - c - 1.1); A = axes(math.radians(-90. + 40. * k + 1.5 * late), math.radians(-13. * k), math.radians(14. * k)); C = np.concatenate([A @ (cam.eye - np.asarray(at, float)) / sc, A @ cam.f, A @ cam.r, A @ cam.u, [cam.mm / 36]])
    P = np.array([[a, b, d] for a in (-3.3, 3.3) for b in (-2.6, 2.6) for d in (-2.6, 2.6)]) - C[:3]; dep = P @ C[3:6]; x = W / 2 + W * C[12] * (P @ C[6:9]) / dep; y = H / 2 - W * C[12] * (P @ C[9:12]) / dep; r = (max(int(x.min()) - 9, 0), max(int(y.min()) - 9, 0), min(int(x.max()) + 9, W), min(int(y.max()) + 9, H))
    L = np.array([light(0, tuple(A @ v / np.linalg.norm(v)), p, k) for v, p, k in ((np.array([-.5, -.45, .75]), .62, -1), (np.array([.8, .35, -.25]), .34, 3))], float); src = np.array([34., -22., 26.]); up = cam.u * .97 + cam.r * .24; per = 2.6; n = 7
    top = n + 1; lines = (top - look * (2 * top + 1), top) if look > 0 else (0, -1)
    M, T, F, K, z = trace(W, H, r, C, L, amb, .45 / C[12] / W, np.array([*(A @ src), *(A @ up), per]), *[math.ceil(v) for v in lines]); im = burin.engrave(M, T, F, K, R, NR, OWN, 6.5 * W / 1920, .10, LIN)
    I, D = img[r[1]:r[3], r[0]:r[2]], Z[r[1]:r[3], r[0]:r[2]]; on = M >= 0; k = cv2.dilate(on.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(halo * W / 3840)) + 1,) * 2)) > 0; I[k & ~on] = LIN[0]; I[on] = im[on]; D[on] = z[on] * sc
    if look > 0:                                                                                        # the same lines on their way here: from far off, each to its place on the box
        s = W / 1920; f = W * cam.mm / 36; pr = lambda p: (W / 2 + f * ((p - cam.eye) @ cam.r) / ((p - cam.eye) @ cam.f), H / 2 - f * ((p - cam.eye) @ cam.u) / ((p - cam.eye) @ cam.f)); a = (W * 1.10, -H * .22); q = np.zeros((H, W), np.uint8)
        for i in range(-top, top + 1):
            here = i >= lines[0]; go = min(max((lines[0] - i) / 9., 0.), 1.2)
            if go > 1.: continue
            b = np.asarray(at) + (up * i / per + cam.r * 1.1 * math.sqrt(max(1 - (i / top) ** 2, 0.))) * sc if here else np.asarray(at) + (up * (i / per + 13. * go ** 1.2 + 1.) - cam.r * 14.) * sc
            b = np.array(pr(b))
            if here:                                                                                            # it ends on the first bar it meets, not somewhere in the air before it
                g = np.linspace(.5, 1.45, 700)[:, None]; g = np.array(a) + (b - np.array(a)) * g; gi = np.round(g).astype(int); ok = (gi[:, 0] >= r[0]) & (gi[:, 0] < r[2]) & (gi[:, 1] >= r[1]) & (gi[:, 1] < r[3]); hit = np.zeros(len(g), bool); hit[ok] = on[gi[ok, 1] - r[1], gi[ok, 0] - r[0]]
                if hit.any(): b = g[int(hit.argmax())]
            cv2.line(q, tuple(int(v * 16) for v in a), tuple(int(np.clip(v, -30000, 30000) * 16) for v in b), 255 if here else int(200 * (1 - go)), max(1, round(1.3 * s)), cv2.LINE_AA, 4)
        q = (q.astype(np.float32) / 255 * (Z > 1e-9))[..., None] * .8; q[on_(Z, r, on)] = 0; img[:] = img * (1 - q) + LIN[12] * q
def on_(Z, r, on): m = np.zeros(Z.shape, bool); m[r[1]:r[3], r[0]:r[2]] = on; return m
