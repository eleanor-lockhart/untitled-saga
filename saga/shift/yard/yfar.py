"""What is a long way off, by direction: stars, the dark planet with the last of the sun along its edge, and the hole. Used as `behind` in ykit.draw."""
from ykit import *
STAR1, STAR2, STAR3, RIVER, SUNSET, NIGHT, STARD, STARA, RINGB, RINGC, NONE = 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 79                                # free places in the table
for _m, _v in ((SUNSET, [0, 1, 2, 3, 13, 14]), (NIGHT, [0, 1, 2]), (STARD, [8, 8]), (STARA, [10, 10]), (RINGB, [11, 11]), (RINGC, [12, 12]), (NONE, [0, 0]), (STAR1, [1, 1]), (STAR2, [2, 2]), (STAR3, [3, 3]), (RIVER, [0, 1, 2, 3])): R[_m] = 0; R[_m, :len(_v)] = _v; NR[_m] = len(_v); OWN[_m] = 1
@njit(parallel=True, fastmath=True)
def _sky(M, T_, F, K, C, Q, S, X, dens, big, px):
    """Q: the planet: unit direction to its middle (3), angular radius, unit vector in the sky from its middle to the place on the edge where the sun is (3), how high the band stands there (radians), how far it runs along the edge
    (radians), lines a radian, night side brightness.  S: stars put by hand, rows (direction 3, size).  X: the hole: direction 3, angular radius (0 none), width of its ring (radians), materials of its inner and outer line (0 none).  px: radians a sample"""
    H, W = M.shape
    e2x, e2y, e2z = Q[1] * Q[6] - Q[2] * Q[5], Q[2] * Q[4] - Q[0] * Q[6], Q[0] * Q[5] - Q[1] * Q[4]
    for j in prange(H):
        for i in range(W):
            if M[j, i] >= 0: continue
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; l = ln(dx, dy, dz); dx /= l; dy /= l; dz /= l
            if X[3] > 0:
                a = math.acos(clamp(dx * X[0] + dy * X[1] + dz * X[2], -1., 1.)) - X[3]
                if a < 0: M[j, i] = NONE; continue
                if a < X[4]:
                    if X[5] > 0: M[j, i] = int(X[5]); T_[j, i] = 1.
                    else: M[j, i] = NONE
                    continue
                if a > X[4] * 2.6 and a < X[4] * 3.4 and X[6] > 0: M[j, i] = int(X[6]); T_[j, i] = 1.; continue
            if Q[3] > 0:
                a = math.acos(clamp(dx * Q[0] + dy * Q[1] + dz * Q[2], -1., 1.)) - Q[3]; ph = math.atan2(dx * e2x + dy * e2y + dz * e2z, dx * Q[4] + dy * Q[5] + dz * Q[6]) * math.sin(Q[3])
                if a < 0: M[j, i] = NIGHT; T_[j, i] = Q[10] * math.exp(a / (Q[7] * 5)) * math.exp(-(ph / (Q[8] * 1.6)) ** 2); F[j, i] = a * Q[9]; continue
                hh = Q[7] * math.exp(-(ph / Q[8]) ** 2)
                if hh > px * 1.0 and a < hh: v = 1 - a / hh; M[j, i] = SUNSET; T_[j, i] = v ** 1.25; F[j, i] = a * Q[9]; continue
            best = 0
            for k in range(S.shape[0]):
                co = dx * S[k, 0] + dy * S[k, 1] + dz * S[k, 2]
                if co > .9 and math.acos(min(co, 1.)) < S[k, 3] * big: M[j, i] = STARA; T_[j, i] = 1.; best = 1; break
            if best or dens <= 0: continue
            az = math.atan2(dx, dy); el = math.asin(clamp(dz, -1., 1.)); g = 26.; gi, gj = math.floor(az * g), math.floor(el * g)
            if h2(gi, gj) < dens and abs(el) < 1.3:
                ex = (gi + .2 + .6 * h2(gi + 7, gj)) / g; ey = (gj + .2 + .6 * h2(gi, gj + 9)) / g; b = h2(gi + 3, gj + 5)
                if math.hypot((az - ex) * math.cos(el), el - ey) < (.55 + 1.25 * b ** 6) * big: M[j, i] = STARA if b > .93 else (STAR if b > .55 else STARD); T_[j, i] = 1.
def edge(at, radius, sun_at, height=2.2, run=30., lines=None, night=.35):
    """a planet's dark edge. at: direction of its middle; radius: degrees; sun_at: a direction, the band is highest at the place on the edge nearest to it; height, run: degrees"""
    n = np.array(at, float); n /= np.linalg.norm(n); s = np.array(sun_at, float); s = s - n * (s @ n); s /= np.linalg.norm(s); rd = math.radians; return np.array([*n, rd(radius), *s, rd(height), rd(run), lines or 520., night])
NOPLANET = np.zeros(11); NOHOLE = np.zeros(7)
def sky(pl=NOPLANET, stars=.3, put=(), hole=NOHOLE, size=1.):
    """-> behind(M, T, F, K, C). stars: how many of the sky's cells hold one. put: rows (direction, size) of stars placed by hand; size 1 is about 1.6 px across of 1920"""
    S = np.array([[*(np.array(d, float) / np.linalg.norm(d)), s] for d, s in put]) if len(put) else np.zeros((0, 4))
    def behind(M, T_, F, K, C): _sky(M, T_, F, K, C, pl, S, hole, stars, size * .82 / 1920 / C[12], 1 / (C[12] * M.shape[1]))
    return behind

@njit(fastmath=True)
def _stamp(M, T_, S):
    H, W = M.shape; k = W / 1920
    for n in range(S.shape[0]):
        x, y, r = S[n, 0] * k, S[n, 1] * k, max(S[n, 2] * k, .71)
        for j in range(max(int(y - r), 0), min(int(y + r) + 2, H)):
            for i in range(max(int(x - r), 0), min(int(x + r) + 2, W)):
                if M[j, i] == -1 and (i + .5 - x) ** 2 + (j + .5 - y) ** 2 < r * r: M[j, i] = int(S[n, 3]); T_[j, i] = 1.
@njit(fastmath=True)
def fbm(x, y): return .5 * vn(x, y) + .27 * vn(x * 2.03 + 7.1, y * 2.03 + 3.7) + .15 * vn(x * 4.1 + 1.3, y * 4.1 + 9.2) + .08 * vn(x * 8.3 + 5., y * 8.3 + 2.)
@njit(fastmath=True)
def river(x, y, V):
    """how thick the river of stars is at a place of the page (1920 by 1080), 0..1, and the distance across it. V: ax ay ux uy wide"""
    s = (x - V[0]) * V[2] + (y - V[1]) * V[3]; d = -(x - V[0]) * V[3] + (y - V[1]) * V[2]; w = V[4] * (.36 + .30 * vn(s / 420. + 3., 1.7)); e = d + V[4] * .5 * (vn(s / 330. + 11., 4.4) - .5); c = fbm(s / 260. + 20., d / 120. + 20.)
    p = math.exp(-(e / w) ** 2) * (.25 + 1.45 * c); r = e + V[4] * .30 * (vn(s / 240. + 40., 8.8) - .5) + V[4] * .05; k = V[4] * (.05 + .10 * vn(s / 190. + 60., 2.2)); return clamp(p * (1 - .85 * math.exp(-(r / k) ** 2) * sm(.25, .55, vn(s / 300. + 80., 6.))), 0., 1.), d
@njit(parallel=True, fastmath=True)
def _river(M, T_, F, V, power, X):
    H, W = M.shape; k = 1920 / W
    for j in prange(H):
        for i in range(W):
            if M[j, i] != -1: continue
            x, y = (i + .5) * k, (j + .5) * k; p, d = river(x, y, V)
            if p * power > .012: M[j, i] = RIVER; T_[j, i] = min(p * power, .99); F[j, i] = d / 6.5
def milky(a, b, wide, seed=5, keep=None, many=1.):
    """a river of stars across the page from a to b (places on a page 1920 by 1080), `wide` across -> (rows x, y, radius, material; the river). keep(x, y) -> which may stay"""
    g = np.random.RandomState(seed); a, b = np.array(a, float), np.array(b, float); u = (b - a) / np.linalg.norm(b - a); V_ = np.array([*a, *u, wide]); den = np.vectorize(lambda x, y: river(x, y, V_)[0]); out = []
    for n, mat, r, power, floor in ((2600, STAR1, .95, 1., .30), (3600, STAR2, .95, 1.3, .04), (2300, STAR3, .95, 1.5, .03), (1500, STARD, .95, 1.5, .07), (520, STAR, 1.0, 1.4, .14), (70, STARA, 1.3, 1., .35), (14, STARA, 1.9, .6, .8)):
        x, y = g.rand(2, int(n * many) * 7) * np.array([[1960.], [1120.]]) - 20; p = floor + (1 - floor) * den(x, y) ** power; q = np.flatnonzero(g.rand(len(x)) < p)[:int(n * many)]; out.append(np.stack([x[q], y[q], np.full(len(q), r), np.full(len(q), float(mat))], 1))
    S = np.concatenate(out); return (S if keep is None else S[keep(S[:, 0], S[:, 1])]), V_
def page_stars(behind, S, V_=None, power=.62):
    def f(M, T_, F, K, C):
        behind(M, T_, F, K, C)
        _stamp(M, T_, S)
        if V_ is not None: _river(M, T_, F, V_, power, 0.)
    return f
