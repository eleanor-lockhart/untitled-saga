"""How an engraver cancels a plate: a hand that goes back and forth over a finished picture with a burin, hard.
    lay(im2, strokes, t)        draws onto a finished picture (uint8 sRGB at twice the size) all that the hand has done by second t
    go(...)                     one bout of it, in one direction -> strokes; bouts add up as lists
A stroke is straight and long. It goes in thick and comes out as a hair, and it goes farther than what it wants to hide.
A stroke: (t0, t1, points (n, 2) in shares of H from the middle of the picture, half-widths (n,) in shares of H, kind). kind 0: white, with a black lip on its lower side (what the tool threw up), 1: black, with a thin white lip"""
from memkit import *
W9, W10, K0 = (tuple(int(v * 255 + .5) for v in burin.SRGB[k]) for k in (9, 10, 0))
def go(seed, t0, t1, n, at, to, ang, L, w=.0030, turn=0., rate=1.0, dark=.3, aim=.02, wild=4.):
    """n strokes from t0 to t1 while the hand travels from `at` to `to`, every second one the other way. ang: degrees, 0 level, 90 upright; turn: how far that has changed at the end. L: how long they are. w: half of how thick where they go in.
    rate over 1: faster and faster. dark: the share of black ones. aim: how badly it aims (shares of H). wild: how much the angle shakes, degrees"""
    r = np.random.default_rng(seed); at, to = np.array(at, float), np.array(to, float); T = t0 + (t1 - t0) * np.linspace(0, 1, n + 1) ** (1 / rate); out = []; m = 9; u = np.linspace(0, 1, m); u = np.sort(np.r_[u, .004, .012, .05])
    for i in range(n):
        q = i / max(n - 1, 1); a = math.radians(ang + turn * q + r.normal(0, wild)); d = np.array([math.cos(a), -math.sin(a)]); nn = np.array([-d[1], d[0]]); s = 1 if i % 2 == 0 else -1; l = L * math.exp(r.normal(0, .17)); c = at + (to - at) * q + nn * r.normal(0, aim) + d * r.normal(0, .07 * L)
        p0, p1 = c - d * l * .5 * s, c + d * l * .5 * s; p = p0 + (p1 - p0) * u[:, None] + nn * (l * r.normal(0, .003) * 4 * u * (1 - u))[:, None]; press = min(max(math.exp(r.normal(-.15, .48)), .35), 1.9)
        k = np.minimum(1., .55 + u / .012 * .45) * (1 - u) ** .8; out.append((T[i], T[i] + max(T[i + 1] - T[i], .030), p, np.maximum(w * press * k, .00030), 1 if r.random() < dark else 0))
    return out
def ribbon(p, w, off=(0., 0.)):
    d = np.gradient(p, axis=0); n = np.stack([-d[:, 1], d[:, 0]], -1); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12; o = np.array(off); return np.concatenate([p + n * w[:, None] + o, (p - n * w[:, None] + o)[::-1]])
def lay(im, S, t):
    h, w = im.shape[:2]; c = np.array([w / 2, h / 2]); f = lambda q: [np.round((q * h + c) * 16).astype(np.int32)]
    for t0, t1, p, hw, kind in S:
        if t <= t0: break
        a = min((t - t0) / max(t1 - t0, 1e-6), 1.)
        if a < 1:                                                                       # under way: the last of it is not there yet
            L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; g = L[-1] * a; k = L < g; hw = np.append(hw[k], np.interp(g, L, hw)); p = np.vstack([p[k], [np.interp(g, L, p[:, 0]), np.interp(g, L, p[:, 1])]])
            if len(p) < 2: continue
        lip = .0006 + .30 * hw
        if kind == 0: cv2.fillPoly(im, f(ribbon(p, hw * 1.15 + .0003) + np.r_[lip, lip[::-1]][:, None] * (.6, 1.)), K0, cv2.LINE_AA, 4); cv2.fillPoly(im, f(ribbon(p, hw)), W10, cv2.LINE_AA, 4)
        else: cv2.fillPoly(im, f(ribbon(p, hw * .9 + .0002) - np.r_[lip, lip[::-1]][:, None] * (.7, 1.2)), W9, cv2.LINE_AA, 4); cv2.fillPoly(im, f(ribbon(p, hw * 1.15 + .0003)), K0, cv2.LINE_AA, 4)
    return im
_c = np.arange(256) / 255.; TOLIN = np.where(_c <= .04045, _c / 12.92, ((_c + .055) / 1.055) ** 2.4).astype(np.float32)
def finish(im2): return burin.down(TOLIN[im2], 2)
