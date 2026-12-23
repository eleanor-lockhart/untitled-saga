"""Hair as ribbons: each strand is a curve in space, drawn straight into the picture's own passes (material, tone, line, depth), so that it is engraved like everything else."""
from ahead import *
from numba import prange
@njit(parallel=True, fastmath=True)
def draw(M, T, F, K, Z, C, pts, rad, occ, L, mat, amb, nl):
    """pts [n, k, 3] world, rad [n, k] metres, occ [n, k] light left at that point"""
    H, W = M.shape; n, k = rad.shape; X = np.zeros((n, k)); Y = np.zeros((n, k)); D = np.zeros((n, k)); f = C[12] * W; B = 120
    for i in prange(n):
        for j in range(k):
            v0, v1, v2 = pts[i, j, 0] - C[0], pts[i, j, 1] - C[1], pts[i, j, 2] - C[2]; d = max(v0 * C[3] + v1 * C[4] + v2 * C[5], .01); D[i, j] = d; X[i, j] = W / 2 + f * (v0 * C[6] + v1 * C[7] + v2 * C[8]) / d; Y[i, j] = H / 2 - f * (v0 * C[9] + v1 * C[10] + v2 * C[11]) / d
    for b in prange(B):
        y0, y1 = b * H // B, (b + 1) * H // B
        for i in range(n):
            for j in range(k - 1):
                r0, r1 = rad[i, j] * f / D[i, j], rad[i, j + 1] * f / D[i, j + 1]; r = max(r0, r1) + 1
                ja, jb = max(int(min(Y[i, j], Y[i, j + 1]) - r), y0), min(int(max(Y[i, j], Y[i, j + 1]) + r) + 1, y1)
                if ja >= jb: continue
                ux, uy = X[i, j + 1] - X[i, j], Y[i, j + 1] - Y[i, j]; q = ux * ux + uy * uy + 1e-9; l = math.sqrt(q); ia, ib = max(int(min(X[i, j], X[i, j + 1]) - r), 0), min(int(max(X[i, j], X[i, j + 1]) + r) + 1, W)
                sx, sy = -uy / l, ux / l; ax, ay, az = C[6] * sx - C[9] * sy, C[7] * sx - C[10] * sy, C[8] * sx - C[11] * sy
                for y in range(ja, jb):
                    for x in range(ia, ib):
                        px, py = x + .5 - X[i, j], y + .5 - Y[i, j]; t = (px * ux + py * uy) / q
                        if t < -.05 or t > 1.05: 
                            if (t < 0 and (px * px + py * py) > r0 * r0) or t > 1.05: continue
                        t = clamp(t, 0., 1.); rr = r0 + (r1 - r0) * t; u = (px * sx + py * sy) / max(rr, .3)
                        if abs(u) >= 1: continue
                        c = math.sqrt(1 - u * u); d = D[i, j] + (D[i, j + 1] - D[i, j]) * t - (rad[i, j] * c); sxx, syy = (x + .5 - W / 2) / f, (H / 2 - y - .5) / f; dd = d * math.sqrt(1 + sxx * sxx + syy * syy)
                        if dd >= Z[y, x]: continue
                        nx, ny, nz = ax * u - C[3] * c, ay * u - C[4] * c, az * u - C[5] * c; wx, wy, wz = [pts[i, j, h] + (pts[i, j + 1, h] - pts[i, j, h]) * t for h in range(3)]; o = occ[i, j] + (occ[i, j + 1] - occ[i, j]) * t
                        tone = amb; best = 0.; cls = -1
                        for h in range(L.shape[0]):
                            w = L[h]
                            if w[4] <= 0: continue
                            if w[0] == 0: lx, ly, lz = w[1], w[2], w[3]; g = ln(lx, ly, lz); at = 1.
                            else: lx, ly, lz = w[1] - wx, w[2] - wy, w[3] - wz; g = ln(lx, ly, lz); at = 1 / (1 + (g / w[6]) ** 2)
                            nn = (nx * lx + ny * ly + nz * lz) / g
                            if w[0] == 1:
                                co = -(lx * w[7] + ly * w[8] + lz * w[9]) / g
                                if co < w[11]: at = 0.
                            v = w[4] * at * max(nn, 0.); tone += v
                            if v > best: best = v; cls = int(w[5])
                        M[y, x] = mat; T[y, x] = tone * o * (1 - .75 * abs(u) ** 5); Z[y, x] = dd; F[y, x] = i * 2. + u * nl; K[y, x] = cls if best > .3 * tone else -1
def plume(H, seed=4, clumps=46, per=40, length=2.9, side=1., thin=1., drift=(.25, -.1, .55), fringe=True, key=(-.45, -.75, .45)):
    """long on her right and over the top, cut close on her left; nothing pulls it down. -> pts, rad, occ in the world"""
    g = np.random.default_rng(seed); n = 34; P, R_, O = [], [], []; s = np.linspace(0, 1, n); A = H[3:12].reshape(3, 3)
    dr = np.array(drift, float)
    for c in range(clumps):
        u = (c + .5) / clumps
        for _ in range(200):                                                                          # a root on the scalp, not on the cut side
            v = g.normal(size=3); v /= np.linalg.norm(v); p = v * (.675, .865, .755) + (0, -.13, .27)
            if c < 9: p = np.array([-.27 + .05 * g.normal(), .50 - .115 * c, 0.]); e = 1 - (p[0] / .675) ** 2 - ((p[1] + .13) / .865) ** 2; p[2] = .27 + .755 * math.sqrt(max(e, .02)); v = (p - (0, -.13, .27)) / (.675, .865, .755); break
            if hairline(*p) > .03 and p[0] > -.33 + .5 * max(.35 - p[2], 0) and not any(np.linalg.norm(p - q) < .145 for q in O_roots(O)): break
        N = v / (np.array([.675, .865, .755])); N /= np.linalg.norm(N); fr = p[1] > .15 and p[2] > .45
        com = np.array([.75, -.35 if not fr else .10, .30]); com = com - N * (com @ N); com /= np.linalg.norm(com) + 1e-9
        ln_ = length * g.uniform(.72, 1.15) * (1. if p[2] > 0 else .85); fl = N * np.array([.8, .55, .8]) + dr + g.normal(size=3) * .22 + np.array([.35, 0, 0]); fl /= np.linalg.norm(fl)
        ph = g.uniform(0, 6.28, 3); fq = g.uniform(.7, 1.25, 3); am = g.uniform(.5, .95); d0 = com * .9 + N * .55
        def curve(p0, jit, wob):
            q = p0.copy(); out = [q.copy()]
            for i in range(1, n):
                t = s[i]; w = min(t / .45, 1.); w = w * w * (3 - 2 * w); d = d0 * (1 - w) + fl * w + am * t ** .6 * np.sin(6.28 * fq * t * 1.05 + ph + wob) * np.array([.75, .55, .85]); d /= np.linalg.norm(d); q = q + d * ln_ * jit / n
                e = np.array(q - (0, -.13, .27)) / (.72, .91, .80); k = np.linalg.norm(e)
                if k < 1: q = q + e / k * (1 - k) * .75
                out.append(q.copy())
            return np.array(out)
        e1 = np.cross(N, com); e2 = com; wide = g.uniform(.10, .19)
        for j in range(per):
            a, b = g.uniform(0, 6.283), math.sqrt(g.uniform()); o1, o2 = math.cos(a) * b, math.sin(a) * b
            q = curve(p + (e1 * o1 + e2 * o2) * wide + N * .02, g.uniform(.80, 1.06), g.normal(size=3) * .13)
            sq = np.interp(s, [0, .25, .7, 1], [1, .95, .66, .26]); gc = p + 0 * q
            P.append(('c', c, q, (e1 * o1 + e2 * o2) * wide, sq)); R_.append(np.interp(s, [0, .15, .6, 1], [.010, .030, .024, .002]) * g.uniform(.55, 1.2) * thin)
        O.append(p)
    if fringe:                                                                                         # one lock that has come the wrong way, across the brow
        q0 = np.array([.06, .55, .80]); 
        for j in range(26):
            o = g.normal(size=3) * .035; q = np.array([q0 + o + np.array([.58 * t + .09 * math.sin(6 * t), .34 * math.sin(2.3 * t) - .10 * t, .10 * math.sin(3 * t) - .92 * t + .30 * t ** 3]) * (1 + .1 * g.normal() * 0) for t in s])
            P.append(('c', 999, q, o, np.interp(s, [0, .3, .8, 1], [1.6, 1.2, .9, .2]))); R_.append(np.interp(s, [0, .2, .7, 1], [.010, .022, .018, .002]) * g.uniform(.6, 1.1))
    pts = []; occ = []; byc = {}
    for q in P: byc.setdefault(q[1], []).append(q[2])
    kd = A @ (np.array(key, float) / np.linalg.norm(key)); mean = {c: np.mean(v, 0) for c, v in byc.items()}
    for (_, c, q, off, sq) in P:
        q2 = mean[c] + (q - mean[c]) * sq[:, None]; pts.append(q2); e = (q2 - mean[c]) / (np.linalg.norm(q2 - mean[c], axis=1).max() + 1e-6); sh = .72 + .55 * np.clip(e @ kd, -1, 1); occ.append(sh * np.interp(s, [0, .12, .45, 1], [.62, .74, .95, 1.05]) * g.uniform(.66, 1.16))
    pts = np.array(pts); return H[:3] + (pts @ A) * S, np.array(R_) * S, np.array(occ)
def O_roots(O): return O
