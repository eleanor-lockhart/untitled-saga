"""What looks for her: the sun from behind his head in the photograph (common/print_.py: disc, thin ring, spikes long and short), small, with his cross in it, and
the light that falls out of it in ruled lines, narrow at the disc and wide where it lands. Drawn flat, on the picture, behind whatever is nearer than `far` metres.

    draw(img, Z, far, x, y, r, sun, a0, a1, n, duty, y1, lin)      before burin.down
    pool(M, T, K, ground, x, y1, hw, hh, k)                        before burin.engrave: where it lies on the sand
Everything in samples; a0 and a1 are the lower and the upper edge of the fan, radians below level, to the right."""
import math
from numba import njit, prange
RING, SPIKE, LONG, SHORT, N = 1.17, 1.32, 1.55, .72, 24                                      # in radii of the disc. The photograph has 44 spikes; so small, every second pair goes
@njit(inline='always', fastmath=True)
def _c(x): return 0. if x < 0 else 1. if x > 1 else x
@njit(parallel=True, fastmath=True, cache=True)
def draw(img, Z, far, x, y, r, sun, a0, a1, n, duty, y1, lin):
    h, w = Z.shape; mid, half = (a0 + a1) / 2, max((a0 - a1) / 2, 1e-4)
    for j in prange(h):
        for i in range(w):
            if Z[j, i] < far: continue
            X, Y = i + .5 - x, j + .5 - y; R = math.hypot(X, Y); a = 0.
            if duty > 0 and R > 1.3 * r and j < y1 + 1:
                q = (math.atan2(Y, X) - mid) / half
                if abs(q) < 1:
                    s = math.sqrt(1 - q * q); f = (.5 * math.asin(q) * .6366198 + .5 * q + 1) * .5 * n; px = n * .5 * (.3183099 / (s + 1e-3) + .5) / (half * R); c = duty * (.40 + .60 * s); e = abs(f - math.floor(f) - .5)
                    a = (_c((c * .5 - e) / px + .5) if px < .5 else c) * _c(R - 1.36 * r + .5) * _c(y1 - (j + .5) + .5)
            if sun > 0 and R < 3.1 * r:
                b = max(_c((1 - R / r) * r + .5), _c((.062 - abs(R / r - RING)) * r + .5)); th = math.atan2(Y, X)
                if R > SPIKE * r - 1:
                    v = th / 6.2831853 * N + .5; k = math.floor(v); L = LONG if int(k) % 2 == 0 else SHORT
                    if duty > 0: g = abs(k * 6.2831853 / N - mid); L *= _c((min(g, 6.2831853 - g) - half - .05) / .16) + 1e-3                     # where the fan is there are no spikes; they grow again as it leaves them
                    wd = .30 * _c(1 - (R / r - SPIKE) / L); b = max(b, _c((wd - abs(v - k - .5)) * 6.2831853 * R / N + .5) * _c(R - SPIKE * r + .5) * (1. if wd > 0 else 0.))
                a = max(a, b * sun)
            if a > 0:
                for q in range(3): img[j, i, q] = img[j, i, q] * (1 - a) + lin[10, q] * a
            if sun > 0 and R < r:
                X /= r; Y /= -r; d = min(max(abs(X) - .095, abs(Y) - .74), max(abs(Y - .27) - .095, abs(X) - .45)); a = _c(.5 - d * r) * sun
                for q in range(3): img[j, i, q] = img[j, i, q] * (1 - a) + lin[13, q] * a
@njit(parallel=True, fastmath=True, cache=True)
def pool(M, T, K, ground, x, y1, hw, hh, k):
    h, w = M.shape
    for j in prange(h):
        for i in range(w):
            if M[j, i] != ground: continue
            v = 1 - ((i + .5 - x) / hw) ** 2 - ((j + .5 - y1) / hh) ** 2
            if v > 0:
                t = (.62 + .60 * v ** .6) * k
                if t > T[j, i]: T[j, i] = min(t, .9999); K[j, i] = 10
@njit(parallel=True, fastmath=True, cache=True)
def leaving(img, Z, far, x, y, a0, a1, n, duty, tail, lag, taper, lin):
    """the same fan as it goes by, away to the right: every line ends at its narrow side, `tail` samples from the source, the lower ones sooner (`lag` a line), and comes to a point over `taper`"""
    h, w = Z.shape; mid, half = (a0 + a1) / 2, max((a0 - a1) / 2, 1e-4)
    for j in prange(h):
        for i in range(w):
            if Z[j, i] < far: continue
            X, Y = i + .5 - x, j + .5 - y; q = (math.atan2(Y, X) - mid) / half
            if abs(q) >= 1: continue
            R = math.hypot(X, Y); s = math.sqrt(1 - q * q); f = (.5 * math.asin(q) * .6366198 + .5 * q + 1) * .5 * n; k = math.floor(f); px = n * .5 * (.3183099 / (s + 1e-3) + .5) / (half * R)
            c = duty * (.40 + .60 * s) * _c((R - tail - lag * k) / taper); e = abs(f - k - .5)
            if c <= 0: continue
            a = _c((c * .5 - e) / px + .5) if px < .5 else c
            for q3 in range(3): img[j, i, q3] = img[j, i, q3] * (1 - a) + lin[10, q3] * a
