"""The writing: strokes cut by hand across a crease or an edge, in groups of one to five, long and short, worn. The same hand in the dig (P1, P4) and on the wreck (D2 to D5).
One group comes back oftener than any other: two short and a long (S S L). Never point at it.

    from marks import cut, cut3, find, ROWS          (all usable in numba)
    cut(u, v, row)         depth 0..1.  u metres ALONG the crease, v metres ACROSS it (0 on the crease), row = which line of writing (0 to 7; each reads differently)
    cut3(u, v, row)        (depth, slope along u, slope along v), slopes per metre
    find('ssl', 0, row)    the n-th place where that group stands: (u of its first stroke, u of its last). To frame a picture on it
    strokes(u0, u1, row)   the strokes themselves, for drawing them flat: rows of (u, v from, v to, lean, half width, depth, group, place in the group, how many)

How to cut it into a wall (x along the crease, s across it):       d = wall(x, y, z) + .011 * cut(x + 3.2, s, 0)          and march with d * .7
A stroke is 22 mm wide, a short one about 9 cm long, a long one 24; the strokes of a group stand 4.4 cm apart, the groups 9 to 16. For bigger writing:  D * k * cut(u / k, v / k, row).
It can only be seen when the light comes flat ALONG the crease (within about 20 degrees of the wall): each stroke then has one bright lip and one black one. From the front nothing shows; that is meant.
Cheap: two or three strokes are looked at for a point, none for |v| > .16. Everything repeats after 24 m."""
import numpy as np, math
from numba import njit
LEN, ROWS, BIN = 24., 8, .05
REST = ['l', 'll', 'lll', 's', 'ss', 'sssss', 'lsl', 'sl', 'llll', 'ssss', 'uu', 'uuu', 'dd', 'ddd', 'll', 's', 'sss', 'lls', 'd', 'u', 'lllll', 'udu']
def _write():
    """S (n, 9): u, v0, v1, lean, half width, depth, group, place, how many.   I (rows, bins, 2): the strokes that may touch a bin"""
    S, I, G = [], np.zeros((ROWS, int(LEN / BIN), 2), np.int64), []
    for row in range(ROWS):
        r = np.random.default_rng(1207 + row); u = .06; first = len(S); bag = []; last = ''; since = 0
        while u < LEN - .55:
            if last != 'ssl' and (since >= 2 or r.random() < .42): g = 'ssl'; since = 0
            else:
                if not bag: bag = list(r.permutation(REST))
                g = str(bag.pop()); since += 1
            last = g; lean = r.normal(0, .07); lift = r.normal(0, .006); G.append((row, g, u, 0.)); tired = r.uniform(.72, 1.)
            for k, c in enumerate(g):
                if c == 's': a, b = -.044, .046
                elif c == 'l': a, b = -.118, .124
                elif c == 'u': a, b = -.006, .098
                else: a, b = -.096, .006
                e = r.normal(0, 1, 6); S.append((u, a + lift + .006 * e[0], b + lift + .006 * e[1], lean + .045 * e[2], .0108 * (1 + .10 * e[3]) * (1.1 if c == 'l' else 1.), min(max(tired * (1 + .13 * e[4]), .42), 1.), len(G) - 1, k, len(g)))
                if k < len(g) - 1: u += .044 + .0035 * e[5]
            G[-1] = (row, g, G[-1][2], u); u += r.uniform(.092, .160)
        Q = np.array(S[first:])
        for b in range(I.shape[1]):
            lo, hi = b * BIN - .034, (b + 1) * BIN + .034; k = np.nonzero((Q[:, 0] > lo) & (Q[:, 0] < hi))[0]; I[row, b] = (first + k[0], first + k[-1] + 1) if len(k) else (0, 0)
    return np.array(S), I, G
S_, I_, G_ = _write()
@njit(fastmath=True)
def _n(x, k):                                                                           # a soft wander -1..1, for ragged edges
    i = math.floor(x); f = x - i; f = f * f * (3 - 2 * f); a = math.sin(i * 127.1 + k * 311.7) * 43758.5453; b = math.sin((i + 1) * 127.1 + k * 311.7) * 43758.5453; return ((a - math.floor(a)) * (1 - f) + (b - math.floor(b)) * f) * 2 - 1
@njit(fastmath=True)
def cut(u, v, row=0):
    if v > .16 or v < -.16: return 0.
    u -= LEN * math.floor(u / LEN); b = min(int(u / BIN), I_.shape[1] - 1); best = 0.
    for k in range(I_[row, b, 0], I_[row, b, 1]):
        x = u - S_[k, 0] - S_[k, 3] * v - .0016 * _n(v * 34, k); w = S_[k, 4] * (1 + .16 * _n(v * 55 + 9, k)); a, c = S_[k, 1], S_[k, 2]
        e = min(v - a, c - v) / .020                                                    # the ends: the tool goes in quickly and comes out quickly
        if e <= 0: continue
        w *= min(1., .45 + .55 * math.sqrt(min(e, 1.))); q = x / w
        if q > 1 or q < -1: continue
        q = 1 - q * q; d = S_[k, 5] * q * math.sqrt(q) * min(1., e) ** .6 * (1 - .30 * max(_n(v * 21 + 3, k + 50), 0.))
        if d > best: best = d
    return best
@njit(fastmath=True)
def cut3(u, v, row=0):
    e = .0012; return cut(u, v, row), (cut(u + e, v, row) - cut(u - e, v, row)) / (2 * e), (cut(u, v + e, row) - cut(u, v - e, row)) / (2 * e)
def find(group='ssl', n=0, row=0):
    q = [(a, b) for r, g, a, b in G_ if r == row and g == group]; return q[n]
def strokes(u0, u1, row=0):
    k = np.array([G_[int(g)][0] for g in S_[:, 6]]) == row; return S_[k & (S_[:, 0] >= u0) & (S_[:, 0] < u1)]
if __name__ == '__main__':                                                              # a test: one wall with a crease in it, in flat light and in light from the front
    import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R / 'saga'), str(R / 'saga/kit')]
    import cv2, burin; from numba import prange
    @njit(parallel=True, fastmath=True)
    def wall(W, H, wide, lx, ly, lz, u0, row):
        o = np.zeros((H, W))
        for j in prange(H):
            for i in range(W):
                u = u0 + (i - W / 2) / W * wide; v = (H / 2 - j) / W * wide; d, a, b = cut3(u, v, row); f = .35 if v > 0 else -.35; nx, ny, nz = .011 * a, .011 * b + f, 1.; n = math.sqrt(nx * nx + ny * ny + nz * nz); sh = 1.
                for s in range(1, 14):
                    q = s * .0022
                    if -.011 * cut(u + lx * q, v + ly * q, row) - (-.011 * d) > q * lz: sh = 0.
                o[j, i] = max((nx * lx + ny * ly + nz * lz) / n, 0) * sh
        return o
    W, H = 1600, 260; out = []
    for row in range(3):
        for l in ((-.97, .06, .24), (0., -.2, .98)):
            if row and l[0] == 0: continue
            T = wall(W * 2, H * 2, 2.6, *l, 2.2, row); m = 2.1 if l[0] else .8; M = np.zeros(T.shape, np.int16); rr = np.array([[0, 0, 1, 8, 9, 10]]); jj = np.arange(H * 2)[:, None] / 13. * np.ones((1, W * 2)); img = burin.engrave(M, (np.clip(T * m, 0, 1)).astype(np.float32), jj.astype(np.float32), np.full(T.shape, -1, np.int8), rr, np.array([6]), np.array([0]), 13., .08, burin.LIN); out.append(burin.down(img, 2))
    cv2.imwrite(str(R / 'out/dock/wip/dig/marks.png'), np.concatenate(out)[..., ::-1]); print(len(S_), 'strokes;', [round(sum(1 for r, g, a, b in G_ if r == k and g == 'ssl') / sum(1 for r, g, a, b in G_ if r == k), 2) for k in range(ROWS)], 'of the groups are S S L;', find('ssl', 0, 0), find('ssl', 1, 0))
