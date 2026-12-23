"""T2: the wall of the tunnel from close by. It was dug: every ring is a row of cuts of one blade, each the same curve (D1's), each with a lip where the blade came out. The ship's glow goes over it."""
import math, sys, pathlib
sys.path.insert(1, str(pathlib.Path(__file__).resolve().parents[1] / 'common'))
import crimson, numpy as np, burin
from numba import njit, prange
from burin import h2, vn, clamp, ln, LIN
RING, CUT = .25, .062                                                             # radii: from ring to ring along the way; from cut to cut round it
@njit(fastmath=True, cache=True)
def relief(y, s):
    """how far the wall stands in (radii) at y along the way and s round it"""
    k = math.floor(y / RING); u = y / RING - k; w = .10 * math.sin(s * 3. + k * 2.) * RING
    bow = .40 * (2 * u - 1.) ** 2 * CUT * 2.0; q = (s + w + h2(k, 3.) * CUT + bow) / CUT; i = math.floor(q); f = q - i; e = h2(i, k + .5)          # one curve, again and again
    a, b = .04 + .10 * h2(i, k + 5.), .93 - .22 * h2(i, k + 6.) ** 2                                                              # where the blade went in, and where it came out
    v = clamp((u - a) / (b - a), 0., 1.); long_ = (1 - (1 - v) ** 3) * (1 - v ** 9); r = (2 * f - 1) / (.80 + .2 * e); deep = .6 + .7 * e; h = -.017 * deep * long_ * max(1 - r * r, 0.) - .0030 * long_ * math.exp(-((f - .30 - .3 * e) / .035) ** 2)
    h += .006 * math.exp(-((v - 1.) / .05) ** 2) * math.exp(-(r * r) * 3) * (u < .99)                                        # what it pushed up in front of it
    g = min(u, 1 - u) * RING; h += .012 * math.exp(-(g / .012) ** 2) - .010 * math.exp(-((g - .020) / .008) ** 2)          # between two rings a rib was left
    h += .0010 * vn(s * 160., y * 30.)
    return h
@njit(parallel=True, fastmath=True, cache=True)
def wall(H, W, C, y0, Lp, Lk, Lc, reach):
    M = np.zeros((H, W), np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); K = np.full((H, W), -1, np.int8)
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n
            a = dx * dx + dz * dz; b = C[0] * dx + C[2] * dz; rr = C[0] ** 2 + C[2] ** 2
            t0 = (-b + math.sqrt(max(b * b - a * (rr - .955 ** 2), 0.))) / a; t1 = (-b + math.sqrt(max(b * b - a * (rr - 1.03 ** 2), 0.))) / a; t = t0; dt = (t1 - t0) / 26; hit = t1
            for q in range(27):
                x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; r = math.sqrt(x * x + z * z); g = r - (1. - relief(y + y0, math.atan2(z, x)))
                if g > 0:
                    lo = t - dt; hi = t
                    for _ in range(6):
                        m = .5 * (lo + hi); x, y, z = C[0] + dx * m, C[1] + dy * m, C[2] + dz * m
                        if math.sqrt(x * x + z * z) - (1. - relief(y + y0, math.atan2(z, x))) > 0: hi = m
                        else: lo = m
                    hit = hi; break
                t += dt
            t = hit; x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; th = math.atan2(z, x); e = max(.0009, t / W / C[12] * 1.5); h0 = relief(y + y0, th); hy = (relief(y + y0 + e, th) - relief(y + y0 - e, th)) / (2 * e); hs = (relief(y + y0, th + e) - relief(y + y0, th - e)) / (2 * e)
            c, s = math.cos(th), math.sin(th); nx, ny, nz = -c + hs * s, -hy, -s - hs * c; n = ln(nx, ny, nz); nx /= n; ny /= n; nz /= n; tone = .05 + .05 * (1 + h0 * 40); best = 0.
            for l in range(Lp.shape[0]):
                lx, ly, lz = Lp[l, 0] - x, Lp[l, 1] - y, Lp[l, 2] - z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D; nl = nx * lx + ny * ly + nz * lz
                if nl <= 0: continue
                v = Lk[l] * nl / (1 + (D / reach[l]) ** 2)
                if v < .02: continue
                sh = 1.
                for q in range(1, 9):
                    m = q * .0065; px, py, pz = x + lx * m, y + ly * m, z + lz * m; g = (1. - relief(py + y0, math.atan2(pz, px))) - math.sqrt(px * px + pz * pz)
                    if g < -.0006: sh = max(0., sh + g * 260)
                v *= sh; tone += v
                if v > best: best = v; K[j, i] = Lc[l]
            T[j, i] = tone * math.exp(-max(t - .5, 0.) * .42); F[j, i] = (th / CUT + .8 * ((((y + y0) / RING) % 1.) * 2 - 1) ** 2) * 9.
            if best < .3 * tone: K[j, i] = -1
    return M, T, F, K
R = np.zeros((1, 8), np.int64); R[0, :6] = [0, 1, 2, 3, 3, 3]
def draw(t, W, H, ss=2):
    w, h = W * ss, H * ss; cam = burin.Cam((.52, 0, -.60), (.93, .62, -.52), 24, roll=-14); y0 = .55 * t + 3.
    g = np.array([.25, mix(-.55, 1.5, t / 3.), -.35]); Lp = np.array([[-.3, 1.9, .75], g, g + [0, .3, .1]]); M, T, F, K = wall(h, w, cam.row(), y0, Lp, np.array([.62, 1.5, 0.]), np.array([-1, 14, 13]), np.array([4., .42, .5]))
    return burin.down(burin.engrave(M, T, F, K, R, np.array([5]), np.array([0]), 6.5 * ss * W / 1920, .10, LIN), ss)
def mix(a, b, u): return a + (b - a) * u
