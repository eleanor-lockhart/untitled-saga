"""F8, its second half: a blank helmet comes up from below, and her thumb draws the cross on it: down, then across. The helmet and the cross are those of lamproom/leader.py (R8), number for number; only that here the cross is being made."""
import crimson, old; old.use('shift/common', 'alison/common')
import math, functools, numpy as np, burin, hand
from numba import njit
from ease import sm
from clock import cue
V = lambda *a: np.array(a if len(a) > 1 else a[0], float)
def unit(v): v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-12)
HELM, RED, WET, GLOVE, SEAM, SLEEVE, FINGER = range(7)
RAMPS = {HELM: [0, 1, 8, 9, 10, 10], RED: [0, 13, 13, 13], WET: [13, 10], GLOVE: [0, 1, 1, 8], SEAM: [10, 10], SLEEVE: [0, 0, 1, 1, 9, 10], FINGER: [0, 0, 1, 8]}
HN = hand.N; HALF = .0078                                               # half the width of a stroke, m, as in R8
@njit(fastmath=True, cache=True)
def _ell(x, y, z, a, b, c): k0 = math.sqrt((x / a) ** 2 + (y / b) ** 2 + (z / c) ** 2); k1 = math.sqrt((x / (a * a)) ** 2 + (y / (b * b)) ** 2 + (z / (c * c)) ** 2) + 1e-12; return k0 * (k0 - 1) / k1
@njit(fastmath=True, cache=True)
def _smin(a, b, k): h = max(k - abs(a - b), 0.) / k; return min(a, b) - h * h * k * .25
@njit(fastmath=True, cache=True)
def helmet(x, y, z):
    """leader.lead_sd's: x to its left (the picture's right), y backward, z up"""
    t = _ell(x, y - .022, z - .016, .112, .136, .134); t = _smin(t, _ell(x, y + .046, z + .030, .087, .086, .138), .085); return max(t, -(z + .165))
@njit(fastmath=True, cache=True)
def ragged(s, k): return .55 * math.sin(s * 173. + k) + .30 * math.sin(s * 391. + 2.1 * k) + .15 * math.sin(s * 947. + k)
@njit(fastmath=True, cache=True)
def _rite(x, y, z, P):
    """P: her hand (hand.pose); at HN: the middle of the helmet 3, how far down the first stroke has come (z), how far across the second (x), the way to her elbow 3, where the first fold of the long glove is, 1 if the hand is there, 1 if the helmet is, then the last bone of her thumb, 3 + 3"""
    o = HN; hx, hy, hz = x - P[o], y - P[o + 1], z - P[o + 2]; q = math.sqrt(hx * hx + hy * hy + hz * hz) - .21; d = 1e9; m = HELM
    if P[o + 10] < .5: d = 1e9
    elif q > .04: d = q
    else:
        d = helmet(hx, hy, hz) * .9
        if hy < .04 and hz > P[o + 3] - .004 * ragged(hx * 3 + .2, 1.) and abs(hx) < HALF * (1 + .10 * ragged(hz, .4 if hx > 0 else 2.7)): m = RED
        if m == RED and abs(hx + .0044) < .0008 and hz > .030 and ragged(hz * .40, 4.) > .45: m = WET
        b = hz - .012 - .10 * hx * hx
        if hy < .055 and hx > P[o + 4] - .004 * ragged(b * 3 + .4, 3.) and abs(b) < HALF * (1 + .10 * ragged(hx, 1.3 if b > 0 else 5.)):
            m = RED
            if abs(b - .0044) < .0008 and hx > -.02 and ragged(hx * .40, 6.) > .45: m = WET
    if P[o + 9] > .5:
        q, k = hand.hand(x, y, z, P); q = q * .92 - .0010; i = o + 11; ax, ay, az = P[i + 3] - P[i], P[i + 4] - P[i + 1], P[i + 5] - P[i + 2]; bx, by, bz = x - P[i], y - P[i + 1], z - P[i + 2]; L = ax * ax + ay * ay + az * az
        if L > 1e-8: u = min(max((bx * ax + by * ay + bz * az) / L, 0.), 1.); q = _smin(q, math.sqrt((bx - ax * u) ** 2 + (by - ay * u) ** 2 + (bz - az * u) ** 2) - .0122 + .0018 * u, .008)      # a thumb in a thick glove
        if q < d: d = q; m = GLOVE
        ax, ay, az = x - P[0], y - P[1], z - P[2]; u = ax * P[o + 5] + ay * P[o + 6] + az * P[o + 7]; r = math.sqrt(max(ax * ax + ay * ay + az * az - u * u, 0.))
        g = math.exp(-((u - P[o + 8]) / .010) ** 2) + .7 * math.exp(-((u - P[o + 8] - .022) / .008) ** 2); q = max(r - .0290 - .095 * max(u - .01, 0.) + .0016 * g, -u) * .85      # the long glove, two folds at the wrist
        if q < d: q = _smin(q, d, .006) if m == GLOVE else q; d = q; m = GLOVE
    return d, m
@njit(fastmath=True, cache=True)
def _riteph(x, y, z, nx, ny, nz, m, P):
    o = HN
    if m <= WET: return (z - P[o + 2] + .22 * (y - P[o + 1])) * 330.
    u = (x - P[0]) * P[o + 5] + (y - P[1]) * P[o + 6] + (z - P[2]) * P[o + 7]
    if u > .02: return u * 330.
    return hand.hand_phase(x, y, z, nx, ny, nz, 0, P)
def surface(x, z):
    """the front of the helmet: how far forward (-y) it is at x, z of its own"""
    y = -.16
    for _ in range(60): y += helmet(x, y, z)
    return y
HOLD = dict(f=unit(V(.90, .10, -.42)), n=unit(V(.08, 1., .12)), right=True, scale=1.06)      # her right hand comes round from the picture's left, its back to us: a fist, and out of it, upward, the thumb
@functools.lru_cache(1)
def thumbed():
    """the hand once: a loose fist, the thumb out, and where the pad of that thumb is, seen from the wrist"""
    f, n = HOLD['f'], unit(HOLD['n'] - HOLD['f'] * (HOLD['n'] @ HOLD['f'])); th = np.cross(f, n); pad = f * .050 + th * .104 + n * .034; s = hand.blend(hand.FIST, hand.RELAXED, .22); s = hand.reach(s, 4, pad, hold=.0015, at=(0, 0, 0), **HOLD); return s, pad
REST_ = V(0, -.16, -.2986)                                              # where the helmet comes to rest
def path(t):
    """-> where the thumb's pad is on the helmet (its own x, z), how far off it, how far the two strokes have come"""
    a, b = cue('stroke1'), cue('stroke2'); u = sm(a, a + .52, t); v = sm(b, b + .50, t); z = .130 - .222 * u; x = .108 - .214 * v; near, back = sm(a - .50, a, t), sm(b + .54, b + 1.05, t); g = sm(a + .56, b - .04, t)
    if t < b - .02: X = (x * g, z * (1 - g) + (.012 + .10 * x * x) * g); off = .11 * (1 - near) + .045 * math.sin(math.pi * g)
    else: X = (x, .012 + .10 * x * x); off = .12 * back
    return X, off, (.40 if t < a else z), (.40 if t < b else x), near, back
def outward(x, z):
    """which way the helmet looks at x, z of its front"""
    y = surface(x, z); e = 1e-4; g = V(helmet(x + e, y, z) - helmet(x - e, y, z), helmet(x, y + e, z) - helmet(x, y - e, z), helmet(x, y, z + e) - helmet(x, y, z - e)); return unit(g)
def tilt(N, k=.80):
    """the hand leans with what it presses on: the turn that takes "away from us" to "into the helmet", k of it"""
    a = V(0, 1., 0); b = unit(a * (1 - k) - N * k); v = np.cross(a, b); c = a @ b; K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / (1 + c)
ELBOW = V(-.36, -.10, -.66)                                             # hers, at her side under the cape
def rite(t):
    """-> f(M, T, F, K, Z, cam) for the picture, with my materials from row `base` of its table"""
    a = cue('helmet_in'); rise = sm(a - .05, a + .68, t); H = REST_ + V(0, 0, -.33) * (1 - rise); X, off, z1, x2, near, back = path(t); s, pad = thumbed(); qx, qz = min(max(X[0], -.104), .104), min(X[1], .132); y = surface(qx, qz); N = outward(qx, qz); R = tilt(N, .50 + .32 * min(abs(qx) / .09, 1.))
    p = H + V(X[0], y, X[1]) + N * off + V(-.20, -.02, -.10) * (1 - near) + V(-.26, .02, -.12) * back; at = p - R @ pad; fo = unit(ELBOW + .45 * V(at[0] + .09, at[1] + .34, at[2] + .37) - at)
    h = hand.pose(at, R @ HOLD['f'], R @ HOLD['n'], s, right=True, fore=fo, forelen=.2, scale=HOLD['scale']); P = np.concatenate([h, H, [z1, x2], fo, [.040, float(near > .001 and back < .999), 1.], hand.where(h, 4, 1), hand.where(h, 4, 3) * .9 + hand.where(h, 4, 2) * .1]); return P, H
CHEEK = ((.052, -.030), (.046, -.053), (.052, -.075), (.064, -.095))     # where her other hand's fingertips are on the helmet, first .. little finger: its own x, z
@functools.lru_cache(1)
def held_by():
    k = dict(at=V(.146, .020, -.090), f=unit(V(-.42, -.90, .10)), n=unit(V(-.90, .42, -.02)), right=False, scale=1.06, thick=1.12); s = hand.blend(hand.FLAT, hand.RELAXED, .6)
    for i, (x, z) in enumerate(CHEEK): s = hand.reach(s, i, V(x, surface(x, z) - .001, z), hold=.003, **k)
    return s, k
def holding(H):
    """her other hand: it has the helmet by its cheek, from behind, on the picture's right: four black fingers on the white"""
    s, k = held_by(); fo = unit(V(.48, .62, -.62)); k = dict(k); at = k.pop('at'); f, n = k.pop('f'), k.pop('n'); h = hand.pose(H + at, f, n, s, fore=fo, forelen=.2, **k); return np.concatenate([h, H, [.4, .4], fo, [.040, 1., 0.], np.zeros(6)])
def put(P, base, L):
    """rite(t) into the picture"""
    a, b = _put(P[0], base, L), _put(holding(P[1]), base, L)
    def go(*q): a(*q); b(*q)
    return go
def _put(P, base, L):
    def go(M, T, F, K, Z, cam):
        h, w = M.shape; m, t, f, k, z = burin.trace(_rite, _riteph, w, h, cam.row(), P, np.array(L, float), 3., .05, .5 / cam.mm * 36 / w); q = (m >= 0) & (z < Z); t = np.where(m == RED, np.maximum(t, .55), np.where(m == WET, .95, t)); g = m == GLOVE; t = np.where(g, np.clip(t * 1.02 - .08, .01, .90), t); e = max(round(w / 1500), 1); u = np.zeros_like(g); u[e:, e:] = ~g[:-e, :-e] | (z[:-e, :-e] - z[e:, e:] > .012); m = np.where(g & u, SEAM, m); t = np.where(m == SEAM, .95, t); M[q] = m[q] + base; T[q] = np.clip(t[q], .01, .985); F[q] = f[q]; K[q] = -1; Z[q] = z[q]
    return go
