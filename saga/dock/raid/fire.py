"""Fire that comes out of a seam all round: the cloud of common/boom.py (the same puffs, skin, heat and inks), born in twelve places of a circle, twelve tongues that join. Its axis is y; it comes toward -y.
    F = Ring(seed, t0, r, y, long=3., wide=.9); F.draw(img, Z, cam, t); F.power(t) 0..1"""
from rk import *
import boom as X, cv2
jitdir(SAGA / 'burin.py', LAMPS / 'glim.py', pathlib.Path(X.__file__), __file__)
@njit(fastmath=True)
def _puffs(x, y, z, P, skin, amp, roll):
    """P: (12, m, 5): x y z radius heat"""
    g = math.atan2(x, z) / (math.pi / 6) - .5; s = int(math.floor(g + .5)); d = 1e9; h = 0.; w = 1e-9
    for e in range(-1, 2):
        k = (s + e) % 12
        for i in range(P.shape[1]):
            r = P[k, i, 3]
            if r <= 0: continue
            q = ln(x - P[k, i, 0], y - P[k, i, 1], z - P[k, i, 2]) - r; d = smin(d, q, .45 * r); a = math.exp(-max(q, -r) / (.35 * r)); h += a * P[k, i, 4]; w += a
    h /= w
    if d > amp * 1.6: return d - amp * .8, h, 0.
    c = X._roll(x / skin + 31., (y + roll) / skin, z / skin + 7.); return d - amp * (c - .35), h, 1. - c
@njit(parallel=True, fastmath=True)
def _march(Z, Cm, P, B, skin, amp, roll, seam, W0):
    """B: the least and the greatest radius it has, its nearest and its farthest y"""
    H, W = Z.shape; M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); D = np.full((H, W), 1e9, np.float32); eps = .6 / (W0 * Cm[12])
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = Cm[3] * Cm[12] + Cm[6] * sx + Cm[9] * sy; dy = Cm[4] * Cm[12] + Cm[7] * sx + Cm[10] * sy; dz = Cm[5] * Cm[12] + Cm[8] * sx + Cm[11] * sy; l = ln(dx, dy, dz); dx /= l; dy /= l; dz /= l
            if dy < .05: continue
            t = max((B[2] - Cm[1]) / dy, .05); end = min((B[3] - Cm[1]) / dy, float(Z[j, i])); r1 = math.hypot(Cm[0] + dx * end, Cm[2] + dz * end); r0 = math.hypot(Cm[0] + dx * t, Cm[2] + dz * t)
            if t >= end or max(r0, r1) < B[0] or min(r0, r1) > B[1]: continue
            hit = False; h = 0.; cr = 0.
            for _ in range(90):
                x, y, z = Cm[0] + dx * t, Cm[1] + dy * t, Cm[2] + dz * t; d, h, cr = _puffs(x, y, z, P, skin, amp, roll)
                if d < eps * t + 1e-3: hit = True; break
                t += max(d * .74, eps * t)
                if t > end: break
            if not hit: continue
            e = max(eps * t * 1.6, skin * .02); a = _puffs(x + e, y - e, z - e, P, skin, amp, roll)[0]; b = _puffs(x - e, y - e, z + e, P, skin, amp, roll)[0]; c = _puffs(x - e, y + e, z - e, P, skin, amp, roll)[0]; g = _puffs(x + e, y + e, z + e, P, skin, amp, roll)[0]
            nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; l = ln(nx, ny, nz) + 1e-12; nx /= l; ny /= l; nz /= l; face = -(nx * dx + ny * dy + nz * dz); r = math.hypot(x, z)
            k = clamp((1.12 - h) * 1.5, 0., 1.); near = math.exp(-((r - seam) / .30) ** 2) * clamp((y + 1.9) / 1.3, 0., 1.); glow = h * (.80 * (1 - k) + k * (.10 + 2.1 * max(cr - .40, 0.)) + .16 * max(face, 0.)) * (.60 + .78 * cr) + .26 * near * h * h
            if glow > .34: T[j, i] = clamp(glow, 0., .9999); M[j, i] = 0
            else:                                                                                         # the crust: soot, lit from behind and from inside by what still burns
                f = seam / (r + 1e-9); lx, ly, lz = x * f - x, -1.3 - y, z * f - z; l = ln(lx, ly, lz) + 1e-9; T[j, i] = clamp(.08 + .95 * max((nx * lx + ny * ly + nz * lz) / l + .15, 0.) / (1 + (l / 1.5) ** 2) + .9 * max(glow - .12, 0.), 0., .9999); M[j, i] = 1
            F[j, i] = (x * .42 + y * .25 + z * .87) / skin * 9. + cr * 7.; D[j, i] = t
    return M, T, F, D
INK = np.zeros((2, 8), np.int64); INK[0, :6] = (0, 1, 14, 15, 15, 10); INK[1, :6] = (0, 0, 1, 2, 14, 14); NINK = np.array([6, 6])
class Ring:
    """Four kinds of puffs in each of the twelve sectors, in this order: J of the first tongue (one behind the other, smaller and smaller); N that join it to its neighbours; S which keep coming, and roll away from the seam to both sides; R that stay in the seam and glow, so that the root is always seen between them"""
    J, N, S, R = 7, 7, 15, 4
    def __init__(s, seed, t0, r=3.52, y=-.5, long=3.2, wide=.95):
        g = np.random.default_rng(seed); J, N, S, R = s.J, s.N, s.S, s.R; m = J + N + S + R; n = (12, m); A, B, C, D = slice(0, J), slice(J, J + N), slice(J + N, J + N + S), slice(J + N + S, m); s.t0, s.r, s.y, s.m = t0, r, y, m; q = lambda lo, hi, k: g.uniform(lo, hi, (12, k)); j = np.arange(J)[None, :]; one = lambda lo, hi: g.uniform(lo, hi, (12, 1))
        s.b, s.dr, s.far, s.rad, s.cool, s.fast = (np.zeros(n) for _ in range(6)); k = np.radians(15 + np.arange(12) * 30.)[:, None]; s.a0 = k + np.radians(q(-14, 14, m)); s.a = k + np.radians(q(-17, 17, m)); side = np.where(g.random(n) < .58, 1., -1.)
        s.b[:, A] = j * .011 + one(0, .02); s.a0[:, A] = k; s.a[:, A] = k + np.radians(one(-7, 7)) * j / J; s.dr[:, A] = wide * (.10 + .27 * j) * one(.75, 1.15); s.far[:, A] = long * (.10 + .10 * j) * one(.8, 1.2); s.rad[:, A] = wide * (.62 - .062 * j); s.cool[:, A] = .50 - .048 * j; s.fast[:, A] = 9.
        s.b[:, B] = .05 + .24 * np.sort(g.random((12, N)), 1); s.dr[:, B] = wide * q(-.60, .80, N); s.far[:, B] = long * (.10 + .45 * g.random((12, N)) ** 1.5); s.rad[:, B] = wide * q(.34, .54, N); s.cool[:, B] = q(.42, .80, N); s.fast[:, B] = 6.
        s.b[:, C] = .30 + (np.arange(S) + q(-.45, .45, S)) * 1.85 / S; s.dr[:, C] = wide * side[:, C] * np.where(side[:, C] > 0, q(.40, 1.20, S), q(.35, .80, S)); s.far[:, C] = long * q(.10, .48, S); s.rad[:, C] = wide * (.30 + .30 * g.random((12, S)) ** 1.2); s.cool[:, C] = q(.50, .92, S); s.fast[:, C] = 2.6
        s.b[:, D] = .06 + .05 * np.arange(R); s.a0[:, D] = s.a[:, D] = k + np.radians((np.arange(R) - 1.5) * 7.5 + q(-1.5, 1.5, R)); s.far[:, D] = q(.10, .34, R); s.rad[:, D] = wide * q(.25, .33, R); s.cool[:, D] = 1.; s.fast[:, D] = 8.; s.root = D; s.beat = q(0, 6.28, R); s.skin, s.amp = wide * .46, wide * .235
    def state(s, t):
        u = t - s.t0
        if u < 0: return None
        v = np.maximum(u - s.b, 0.); go = 1 - np.exp(-v * s.fast) + .20 * v; e = 1 - np.exp(-v * 5.2); a = s.a0 + (s.a - s.a0) * e; r = s.r + s.dr * go; P = np.zeros((12, s.m, 5)); P[..., 0], P[..., 1], P[..., 2] = r * np.sin(a), s.y - s.far * go, r * np.cos(a)
        old = 1 - .80 * np.clip((v - .85 * s.cool) / .60, 0, 1); old[:, s.root] = 1 + .16 * np.sin(u * 13. + s.beat); P[..., 3] = np.where(v > 0, s.rad * np.clip(v / .07, 0, 1) ** .5 * (.50 + .50 * np.minimum(go, 1.)) * old, 0.)
        P[..., 4] = np.clip(1.20 - v / s.cool * .9, 0., 1.2); P[:, s.root, 4] = .98 - .22 * min(u / .5, 1.) + .06 * np.sin(u * 9. + 2 * s.beat); return P
    def power(s, t): u = t - s.t0; return 0. if u < 0 else min(1., .35 + u * 5.) * (.90 + .10 * math.exp(-max(u - .25, 0.) * 2.))
    def draw(s, img, Z, cam, t, half=2, pitch=6.5):
        P = s.state(t)
        if P is None: return
        h, w = Z.shape; q = Z[::half, ::half].astype(np.float32); R = P[P[..., 3] > 0]; pad = s.amp
        if not len(R): return
        r = np.hypot(R[:, 0], R[:, 2]); B = np.array([(r - R[:, 3]).min() - pad, (r + R[:, 3]).max() + pad, (R[:, 1] - R[:, 3]).min() - pad, (R[:, 1] + R[:, 3]).max() + pad]); M, T, F, D = _march(np.ascontiguousarray(q), cam.row(), P, B, s.skin, s.amp, (t - s.t0) * .9, s.r, w)
        up = lambda A: cv2.resize(A, (w, h), interpolation=cv2.INTER_NEAREST) if half > 1 else A
        M, D = up(M), up(D); T, F = up(T), up(F); M[D > Z] = -1; im = burin.engrave(M, T, F, np.full((h, w), -1, np.int8), INK, NINK, X.FOWN, pitch * w / 1920, .06, burin.LIN); k = M >= 0; img[k] = im[k]; Z[k] = D[k]
