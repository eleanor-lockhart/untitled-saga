"""What the eight flashes of the memory share. Copied from saga/alison/dig/digkit.py and cut down to the memory's own registers: 0 1 8 9 10 14 13, and no others.
    B = trace(scene, phase, cam, W, H, P, lights, ss)     buffers M T F K Z in a small object. A light's class is 14 (the orange work lamp) or -1 (bone)
    tris(B, cam, V, m, lights)                             n triangles (n, 3, 3) in metres, lit flat, by depth
    img = ink(B)                                           linear picture; burin.down(img, ss) last"""
import sys, math, pathlib
import crimson, old, clock
import numpy as np, cv2, burin
from numba import njit, prange
from burin import Cam, light, LIN, ln, clamp, smin, smax, ell, cap, box, cyl, h2, vn
from ease import sm, mix, two, keys
ROOT = pathlib.Path(__file__).resolve().parents[3]
ROCK, DIRT, WOOD, IRON, CLOTH, GLOVE, BONE, ORANGE, LAMP, HOLE, RED, MASS, NAIL, AIR = range(14)
RAMP = np.zeros((32, 8), np.int64); NR = np.full(32, 2, np.int64); OWN = np.zeros(32, np.int64)
for m, r in {ROCK: [0, 0, 1, 8, 9], DIRT: [0, 0, 1, 8], WOOD: [0, 0, 1, 8, 9], IRON: [0, 0, 1, 8, 9, 10], CLOTH: [0, 0, 1, 8, 9], GLOVE: [0, 0, 1, 8, 9], BONE: [0, 1, 8, 9, 10], ORANGE: [0, 1, 14, 14], LAMP: [10, 10], HOLE: [0, 0], RED: [0, 13, 13, 10], MASS: [0, 0, 0, 1], NAIL: [0, 8, 9, 10], AIR: [0, 14]}.items(): RAMP[m, :len(r)] = r; NR[m] = len(r)
OWN[[ORANGE, LAMP, HOLE, RED, MASS, AIR]] = 1
class Buf: pass
def blank(W, H, ss=2):
    B = Buf(); h, w = H * ss, W * ss; B.M = np.full((h, w), -1, np.int16); B.T = np.zeros((h, w), np.float32); B.F = np.zeros((h, w), np.float32); B.K = np.full((h, w), -1, np.int8); B.Z = np.full((h, w), 1e9, np.float32); B.W, B.H, B.ss = W, H, ss; return B
@njit(parallel=True, fastmath=True)
def _trace(scene, phase, W, H, C, P, L, far, amb, eps, q_):
    """burin.trace, quicker: a coarse walk first (one ray for 8 x 8 samples), and a q_ x q_ square of samples that lies on one thing is lit once. A light whose skip is -2 throws no shadow"""
    M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); K = np.full((H, W), -1, np.int8); Z = np.full((H, W), 1e9, np.float32); S = 8; hb = (H + S - 1) // S; wb = (W + S - 1) // S; rad = S * .75 / W / C[12]
    for jb in prange(hb):
        st = np.zeros(4); 
        for ib in range(wb):
            sx, sy = ((ib + .5) * S - W / 2) / W, (H / 2 - (jb + .5) * S) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t0 = .02
            for _ in range(160):
                d = scene(C[0] + dx * t0, C[1] + dy * t0, C[2] + dz * t0, P)[0]; r = t0 * rad
                if d < 2.2 * r + 1e-4: break
                t0 += (d - r) * .82
                if t0 > far: break
            t0 = max(t0 * (1 - 1.2 * rad), .02)
            if t0 > far: continue
            t8 = t0
            for jj in range(jb * S, min(jb * S + S, H), 2):
              for ii in range(ib * S, min(ib * S + S, W), 2):
                sx, sy = (ii + 1. - W / 2) / W, (H / 2 - jj - 1.) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t0 = t8; r2 = rad / 4
                for _ in range(260):
                    d = scene(C[0] + dx * t0, C[1] + dy * t0, C[2] + dz * t0, P)[0]; r = t0 * r2
                    if d < 2. * r + 1e-5: break
                    t0 += (d - r) * .82
                    if t0 > far: break
                if t0 > far: continue
                for j in range(jj, min(jj + 2, H)):
                  for i in range(ii, min(ii + 2, W)):
                    sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t = t0; m = -1; mm = -1
                    for _ in range(300):
                        d, mm = scene(C[0] + dx * t, C[1] + dy * t, C[2] + dz * t, P)
                        if d < eps * t + 1e-5: m = mm; break
                        t += d * .82
                        if t > far: mm = -1; break
                    if m < 0: m = mm
                    if m >= 0: M[j, i] = m; Z[j, i] = t
            for jq in range(jb * S, min(jb * S + S, H), q_):
                for iq in range(ib * S, min(ib * S + S, W), q_):
                    one = True; m0 = M[jq, iq]; z0 = Z[jq, iq]
                    for j in range(jq, min(jq + q_, H)):
                        for i in range(iq, min(iq + q_, W)):
                            if M[j, i] != m0 or abs(Z[j, i] - z0) > .012 * z0: one = False
                    if one and m0 < 0: continue
                    done = False; tone = 0.; cls = -1; nx = 0.; ny = 0.; nz = 1.
                    for j in range(jq, min(jq + q_, H)):
                        for i in range(iq, min(iq + q_, W)):
                            m = M[j, i]
                            if m < 0: continue
                            t = Z[j, i]; sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t
                            if not (one and done):
                                e = max(4e-4, t * eps * 1.5); a = scene(x + e, y - e, z - e, P)[0]; b = scene(x - e, y - e, z + e, P)[0]; c = scene(x - e, y + e, z - e, P)[0]; g = scene(x + e, y + e, z + e, P)[0]; nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n; oc = 0.; w = 1.; s = .02 * (1 + min(t, 30.) * .3)
                                for q in range(1, 5): hh = s * q * 1.6; oc += max(hh - scene(x + nx * hh, y + ny * hh, z + nz * hh, P)[0], 0.) / hh * w; w *= .6
                                ao = clamp(1 - .45 * oc, .15, 1.); tone = amb * ao * (.65 + .35 * nz); best = 0.; cls = -1
                                for l in range(L.shape[0]):
                                    q = L[l]
                                    if q[4] <= 0: continue
                                    if q[0] == 0: lx, ly, lz, D = q[1], q[2], q[3], far * .5; at = 1.
                                    else:
                                        lx, ly, lz = q[1] - x, q[2] - y, q[3] - z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D; at = 1. / (1. + (D / q[6]) ** 2); co = -(lx * q[7] + ly * q[8] + lz * q[9])
                                        if co < q[11]: continue
                                        if q[10] > q[11]: at *= clamp((co - q[11]) / (q[10] - q[11]), 0., 1.)
                                    nl = nx * lx + ny * ly + nz * lz
                                    if nl <= 0: continue
                                    v = q[4] * at * nl
                                    if v < .015: continue
                                    sh = 1.
                                    if q[12] != -2:
                                        s = max(.004, 4 * e); ox, oy, oz = x + nx * e * 3, y + ny * e * 3, z + nz * e * 3
                                        for _ in range(70):
                                            if s > D - q[13]: break
                                            d, mm = scene(ox + lx * s, oy + ly * s, oz + lz * s, P)
                                            if d < .0006 + e * .2:
                                                if mm != q[12]: sh = 0.; break
                                                d = .02
                                            if mm != q[12]: sh = min(sh, 26 * d / s)
                                            s += max(d * .9, .003 + e)
                                    v *= clamp(sh, 0., 1.) * (.5 + .5 * ao); tone += v
                                    if v > best: best = v; cls = int(q[5])
                                if best <= .3 * tone: cls = -1
                                done = True
                            T[j, i] = tone; K[j, i] = cls; F[j, i] = phase(x, y, z, nx, ny, nz, m, P)
    return M, T, F, K, Z
def trace(scene, phase, cam, W, H, P, lights, ss=2, far=60., amb=.08):
    B = Buf(); w, h = W * ss, H * ss; B.M, B.T, B.F, B.K, B.Z = _trace(scene, phase, w, h, cam.row(), np.asarray(P, float), np.array(lights, float).reshape(-1, 14), far, amb, .5 / cam.mm * 36 / w, ss); B.W, B.H, B.ss = W, H, ss; return B
def ink(B, pitch=6.5, gap=.08, back=0, ramp=None):
    img = burin.engrave(B.M, B.T, B.F, B.K, RAMP if ramp is None else ramp, NR, OWN, pitch * B.ss * B.H / 1080, gap, LIN); img[B.M < 0] = LIN[back]; return img
def aim(eye, look, mm, up=(0, 0, 1.), roll=0.):
    """burin.Cam, but it may look straight down"""
    c = Cam((0, 0, 0), (0, 1, 0), mm); e, l, u = (np.array(q, float) for q in (eye, look, up)); f = l - e; f /= np.linalg.norm(f); r = np.cross(f, u); r /= np.linalg.norm(r); u = np.cross(r, f); a, b = math.cos(math.radians(roll)), math.sin(math.radians(roll)); c.eye, c.f, c.r, c.u = e, f, r * a + u * b, u * a - r * b; return c
@njit(parallel=True, fastmath=True, cache=True)
def _tri(M, T, F, K, Z, C, V, mat, L, amb, freq, own):
    """bands of the picture at once; every triangle in each"""
    H, W = M.shape; n = V.shape[0]; S = np.empty((n, 3, 3)); ok = np.zeros(n, np.bool_); tone = np.zeros(n); cl = np.full(n, -1); ax = np.zeros((n, 3))
    for q in range(n):
        ok[q] = True
        for v in range(3):
            x, y, z = V[q, v, 0] - C[0], V[q, v, 1] - C[1], V[q, v, 2] - C[2]; d = x * C[3] + y * C[4] + z * C[5]
            if d < .02: ok[q] = False; break
            k = C[12] * W / d; S[q, v, 0] = W / 2 + k * (x * C[6] + y * C[7] + z * C[8]); S[q, v, 1] = H / 2 - k * (x * C[9] + y * C[10] + z * C[11]); S[q, v, 2] = 1 / d
        if not ok[q]: continue
        ux, uy, uz = V[q, 1, 0] - V[q, 0, 0], V[q, 1, 1] - V[q, 0, 1], V[q, 1, 2] - V[q, 0, 2]; wx, wy, wz = V[q, 2, 0] - V[q, 0, 0], V[q, 2, 1] - V[q, 0, 1], V[q, 2, 2] - V[q, 0, 2]
        nx, ny, nz = uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx; l = ln(nx, ny, nz) + 1e-15; nx /= l; ny /= l; nz /= l; cx, cy, cz = V[q, 0, 0] + (ux + wx) / 3, V[q, 0, 1] + (uy + wy) / 3, V[q, 0, 2] + (uz + wz) / 3
        if nx * (C[0] - cx) + ny * (C[1] - cy) + nz * (C[2] - cz) < 0: ok[q] = False; continue
        s = amb * (.7 + .3 * nz); best = 0.
        for i in range(L.shape[0]):
            g = L[i]; at = 1.
            if g[0] == 0: lx, ly, lz = g[1], g[2], g[3]
            else: lx, ly, lz = g[1] - cx, g[2] - cy, g[3] - cz; D = ln(lx, ly, lz) + 1e-9; lx /= D; ly /= D; lz /= D; at = 1 / (1 + (D / g[6]) ** 2)
            v_ = g[4] * at * max((nx * lx + ny * ly + nz * lz + .1) / 1.1, 0.); s += v_
            if v_ > best: best = v_; cl[q] = int(g[5]) if v_ > .3 * s else -1
        tone[q] = s; l = ln(ux, uy, uz) + 1e-15; ax[q, 0] = ux / l; ax[q, 1] = uy / l; ax[q, 2] = uz / l
    nb = 32
    for b in prange(nb):
        y0, y1 = b * H // nb, (b + 1) * H // nb
        for q in range(n):
            if not ok[q]: continue
            a0, b0, a1, b1, a2, b2 = S[q, 0, 0], S[q, 0, 1], S[q, 1, 0], S[q, 1, 1], S[q, 2, 0], S[q, 2, 1]; lo, hi = min(b0, min(b1, b2)), max(b0, max(b1, b2))
            if hi < y0 or lo > y1: continue
            D = (b1 - b2) * (a0 - a2) + (a2 - a1) * (b0 - b2)
            if abs(D) < 1e-9: continue
            for j in range(max(int(lo - .5), y0), min(int(hi + 1.5), y1)):
                for i in range(max(int(min(a0, min(a1, a2)) - .5), 0), min(int(max(a0, max(a1, a2)) + 1.5), W)):
                    x, y = i + .5, j + .5; u = ((b1 - b2) * (x - a2) + (a2 - a1) * (y - b2)) / D; v = ((b2 - b0) * (x - a2) + (a0 - a2) * (y - b2)) / D; w = 1 - u - v
                    if u < 0 or v < 0 or w < 0: continue
                    sx, sy = (x - W / 2) / W / C[12], (H / 2 - y) / W / C[12]; d = 1 / (u * S[q, 0, 2] + v * S[q, 1, 2] + w * S[q, 2, 2]); r = d * math.sqrt(1 + sx * sx + sy * sy)
                    if r >= Z[j, i]: continue
                    Z[j, i] = r; M[j, i] = mat[q]; T[j, i] = tone[q]; K[j, i] = cl[q]; px, py, pz = d * (C[3] + C[6] * sx + C[9] * sy), d * (C[4] + C[7] * sx + C[10] * sy), d * (C[5] + C[8] * sx + C[11] * sy); F[j, i] = freq * (px * ax[q, 0] + py * ax[q, 1] + pz * ax[q, 2])
def tris(B, cam, V, m, lights, amb=.10, freq=400.):
    V = np.asarray(V, float)
    if len(V): _tri(B.M, B.T, B.F, B.K, B.Z, cam.row(), V, np.broadcast_to(np.asarray(m, np.int64), (len(V),)).copy(), np.array(lights, float).reshape(-1, 14), amb, freq, 0)
# ------------------------------------------------------------------ solids of few faces
def _ico():
    g = (1 + 5 ** .5) / 2; v = np.array([(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g), (0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)], float) / math.hypot(1, g)
    f = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]); return v, f
ICO, ICOF = _ico()
def spin(ax, an):
    ax = np.asarray(ax, float); c, s = np.cos(an), np.sin(an); x, y, z = ax.T; o = 1 - c; return np.stack([np.stack([c + x * x * o, x * y * o - z * s, x * z * o + y * s], -1), np.stack([y * x * o + z * s, c + y * y * o, y * z * o - x * s], -1), np.stack([z * x * o - y * s, z * y * o + x * s, c + z * z * o], -1)], -2)
class Clods:
    """earth in flight: n lumps, each of twenty faces, thrown from a cloud `at` (n, 3) with speeds v (n, 3) at second t0; they fall, and lie where the ground is (level z)"""
    def __init__(s, seed, at, v, size, t0, g=9.8, floor=None):
        r = np.random.default_rng(seed); n = len(at); s.at, s.v, s.size, s.t0, s.g, s.floor = np.asarray(at, float), np.asarray(v, float), np.asarray(size, float), np.broadcast_to(t0, (n,)).astype(float), g, floor
        s.shape = ICO[None] * (r.uniform(.62, 1.15, (n, 12, 1))) * r.uniform(.6, 1.1, (n, 1, 3)); a = r.normal(size=(n, 3)); s.ax = a / np.linalg.norm(a, axis=1, keepdims=True); s.w = r.uniform(-9, 9, n); s.p = r.uniform(0, 6, n)
    def pos(s, t):
        a = np.maximum(t - s.t0, 0)[:, None]; p = s.at + s.v * a - np.array([0, 0, .5 * s.g]) * a * a
        if s.floor is not None: p[:, 2] = np.maximum(p[:, 2], s.floor)
        return p
    def tris(s, t, scale=1.):
        k = t >= s.t0
        if not k.any(): return np.zeros((0, 3, 3))
        p = s.pos(t)[k]; a = t - s.t0[k]; R = spin(s.ax[k], s.p[k] + s.w[k] * a); v = np.einsum('nij,nvj->nvi', R, s.shape[k]) * (s.size[k] * scale)[:, None, None] + p[:, None]; return v[:, ICOF].reshape(-1, 3, 3)
BOXF = np.array([(0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4), (2, 6, 7), (2, 7, 3), (0, 4, 6), (0, 6, 2), (1, 3, 7), (1, 7, 5)])
def beam(a, b, wa, wb, da=None, db=None, side=(1, 0, 0)):
    """a box from a to b: half-widths wa, wb across `side`, da, db the other way"""
    a, b = np.array(a, float), np.array(b, float); d = b - a; d /= np.linalg.norm(d) + 1e-9; s = np.array(side, float); s = s - d * (s @ d); s /= np.linalg.norm(s) + 1e-9; u = np.cross(d, s); da = wa if da is None else da; db = wb if db is None else db
    v = np.array([p + s * i * w + u * j * q for p, w, q in ((a, wa, da), (b, wb, db)) for j in (-1, 1) for i in (-1, 1)]); T = v[BOXF]; c = v.mean(0); n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); f = ((T.mean(1) - c) * n).sum(1) < 0; T[f] = T[f][:, ::-1]; return T
def glow(img, mask, reg, ss, H, k=1., at=((8, .5), (34, .4), (110, .35))):
    """light in the air round something: mask (h, w) 0..1"""
    h, w = mask.shape; q = 8; g = cv2.resize(mask.astype(np.float32), (w // q, h // q), interpolation=cv2.INTER_AREA); b = sum(cv2.GaussianBlur(g, (0, 0), s * H / 1080 * ss / q + .3) * a for s, a in at); img += cv2.resize(b, (w, h))[..., None] * LIN[reg] * k; return img
def world(B, cam, sel):
    """the points seen at the samples sel (a mask)"""
    j, i = np.nonzero(sel); h, w = B.M.shape; mm = cam.mm / 36.; x, y = (i + .5 - w / 2) / w / mm, (h / 2 - j - .5) / w / mm; d = cam.f + x[:, None] * cam.r + y[:, None] * cam.u; d /= np.linalg.norm(d, axis=1, keepdims=True); return j, i, cam.eye + d * B.Z[j, i][:, None]
def on_screen(cam, p, w, h):
    """where a point of the world is in the samples of a picture, and how far away"""
    e = np.asarray(p, float) - cam.eye; d = e @ cam.f; k = cam.mm / 36. * w / d; return w / 2 + k * (e @ cam.r), h / 2 - k * (e @ cam.u), float(np.linalg.norm(e))
def haze(B, cam, lamp, power, R, squash=1., pitch=6.5):
    """the lit air round a lamp, ruled: only where the picture lies behind the lamp and is darker than the air. R: how far it goes, a share of H. Whoever stands before the lamp is cut out of it"""
    h, w = B.M.shape; x, y, D = on_screen(cam, lamp, w, h); j, i = np.mgrid[:h, :w].astype(np.float32); r = np.hypot(i + .5 - x, (j + .5 - y) * squash) / h; t = power * np.exp(-r / R); n = np.take(NR, np.clip(B.M, 0, 31)); far = (B.Z > D + .12) & (t > .03) & ((B.M < 0) | ((B.M < 14) & (B.T * (n - 1) < 1.02 + .0 * t)) ) & (B.M != LAMP)
    B.M[far] = AIR; B.T[far] = np.clip(t[far], 0, .97); B.F[far] = (j[far] + .5) / (pitch * h / 1080); B.K[far] = -1
