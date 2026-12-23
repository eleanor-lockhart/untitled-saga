"""D8: along the old ship, on the ledge where its stones are set, to where somebody mended it."""
import math, functools
import numpy as np, burin, clock, sickle, stage, who, cast, lantern
from ease import sm, mix, two, keys
from burin import Cam, light
from stage import *
def C(n): return clock.CUES[n][1]
def V3(*a): return np.array(a, float)
def lung(t): return .5 - .5 * math.cos(t * 1.9 + .6)
SIX = next(q for q in sickle.TEETH if q['k'] == sickle.LACED); SEAM = SIX['root'] + SIX['side'] * sickle.LACED_AT                 # the stone that was laced, and where across it
FOOT = np.array([[q['root'][0], q['root'][1]] for q in sickle.TEETH[2:9]])
@functools.lru_cache(None)
def ledge(n=160):
    """what they walk on: x, y, z"""
    Q = sickle.ship(); R, O = sickle.HALL; xs = np.linspace(4., 19., n); out = []
    for x in xs:
        y = float(np.interp(x, FOOT[:, 0], FOOT[:, 1])) - 1.12; z = 21.
        for _ in range(200):
            d = sickle.field(*(R @ (V3(x, y, z) - O)), Q)[0]
            if d < .003: break
            z -= d * .8
        out.append((y, z))
    o = np.array(out); k = np.ones(9) / 9; o = np.stack([np.convolve(np.pad(o[:, i], 4, 'edge'), k, 'valid') for i in (0, 1)], 1); return xs, o
def ground(x): xs, o = ledge(); return float(np.interp(x, xs, o[:, 0])), float(np.interp(x, xs, o[:, 1]))
GO, SLOW, STOP = 1.40, 1.25, 2.05
def gone(t): return GO * t if t < SLOW else GO * (SLOW + (min(t, STOP) - SLOW) - (min(t, STOP) - SLOW) ** 2 / (2 * (STOP - SLOW)))
XEND, YAW = SEAM[0] - .52, -102.
# ------------------------------------------------------------------ the lacing on their own brow, for this shot: the ship's rope, small
STEP, HALF = .098, .078                                                                     # from cross to cross as the figure has them (shift/window/cast.py, surface: the mend), and from the mend to a hole; in skull units
@functools.lru_cache(None)
def _curve():
    t = np.linspace(0, 1, 97); x, z = -.02 - .74 * t ** 1.25 + .030 * np.sin(t * 5.2), .72 - .60 * t ** 1.10 - .022 * np.sin(t * 7.); return x, z, np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(z)))]
def _brow(P, s, b, lift=.014):
    """a place on their brow: s along the mend (0 the middle, 9.6 STEPs the temple), b across it -> in skull units, and which way it faces"""
    x, z, l = _curve(); f = lambda q: (np.interp(q, l, x), np.interp(q, l, z)); (x0, z0), (x1, z1), (ux, uz) = f(s - .03), f(s + .03), f(s); n = math.hypot(x1 - x0, z1 - z0); ux += b * (z1 - z0) / n; uz -= b * (x1 - x0) / n; a = ux / .80; d = V3(math.sin(a), math.cos(a), 0); g = lambda q: cast.gear(q[0], q[1], q[2], P)[0]; o = V3(0, -.15, uz); r_ = 1.6
    for _ in range(40): k = g(o + d * r_); r_ -= k * .8
    q = o + d * r_; e = 4e-3; m = V3(*(g(q + e * i) - g(q - e * i) for i in np.eye(3))); m /= np.linalg.norm(m); return q + m * lift, m
def rope(img, Z, L, at):
    """draw it over the figure L (cast.person), where the hand is not before it: every thread bone, F on the side toward the lamp at `at`"""
    h, w = Z.shape; cam = L.cam; H3 = L.P[cast.HM:cast.HM + 9].reshape(3, 3); hd = L.P[cast.HED:cast.HED + 3]; k = cam.mm / 36 * w; out = lambda q: L.R.T @ (hd + cast.SK * (q @ H3)) + L.at; n_ = 5
    for sg in (-1, 1):                                                                      # as on the ship: all that go one way lie below
        for j in range(10):
            R = [_brow(L.P, (j + i / n_) * STEP, sg * HALF * (2 * i / n_ - 1), .014 + (.022 * math.exp(-((i / n_ - .5) / .22) ** 2) if sg > 0 else 0)) for i in range(n_ + 1)]; X = np.array([out(q) for q, m in R]); N = np.array([L.R.T @ (m @ H3) for q, m in R]); q = X - cam.eye; f = q @ cam.f; u = np.stack([w / 2 + q @ cam.r / f * k, h / 2 - q @ cam.u / f * k], 1); D = np.linalg.norm(q, axis=1)
            fat = max(.23 * STEP * cast.SK * k / f.mean(), .5) * .5                                         # half as thick as it is, in samples
            for dark in (1, 0):
                for i in range(n_):
                    a, b = u[i], u[i + 1]; ro = fat + (1.1 * L.ss if fat > L.ss * .7 else .5) * dark; x0, x1 = int(max(min(a[0], b[0]) - ro - 1, 0)), int(min(max(a[0], b[0]) + ro + 2, w)); y0, y1 = int(max(min(a[1], b[1]) - ro - 1, 0)), int(min(max(a[1], b[1]) + ro + 2, h))
                    if x1 <= x0 or y1 <= y0 or N[i] @ q[i] > 0: continue
                    yy, xx = np.mgrid[y0:y1, x0:x1]; v = b - a; l2 = v @ v + 1e-9; t = np.clip(((xx + .5 - a[0]) * v[0] + (yy + .5 - a[1]) * v[1]) / l2, 0, 1); dx, dy = xx + .5 - a[0] - v[0] * t, yy + .5 - a[1] - v[1] * t; d = np.hypot(dx, dy); c = (d < ro) & (D[i] + (D[i + 1] - D[i]) * t < Z[y0:y1, x0:x1] + .010)
                    if dark: img[y0:y1, x0:x1][c] = LIN[0]; continue
                    p = (X[i] + X[i + 1]) / 2; g = at - p; dl = np.linalg.norm(g); g /= dl; sx, sy = g @ cam.r, -(g @ cam.u); side = (dx * sx + dy * sy) / (fat * math.hypot(sx, sy) + 1e-9); tone = 1.5 / (1 + (dl / .95) ** 2) * np.clip(.45 * (N[i] @ g) + .15 + .62 * side, 0, 1); img[y0:y1, x0:x1][c] = LIN[np.where(tone > .27, 15, np.where(tone > .12, 10, 9))][c]
def feel(pose, s, look, breath):
    """who.feel, but along this lacing: armr for the fingertips to be on it, s STEPs from the temple"""
    m, l = cast.dressed(pose)['P'], cast._pose(pose)['look']; c, h, R = m[cast.C7:cast.C7 + 3] + (0, 0, .05), m[cast.HED:cast.HED + 3], cast._axes(l[0] + look[0], l[1] + look[1], l[2] + look[2]); w = cast.dressed(who.TO[-1])['P'][who._b.HAR + 4:who._b.HAR + 84].reshape(-1, 8); q = _brow(m, _curve()[2][-1] - s * STEP, TIPS, .085)[0]
    return tuple(c + (h - c) * .45 + R.T @ m[cast.HM:cast.HM + 9].reshape(3, 3) @ (h - c) * .55 + (0, 0, breath * .0085) + cast.SK * (q @ R) - (w[6, 3:6] + w[9, 3:6]) / 2)
TIPS = 0.
def D8(t, W, H, ss=2):
    q = two(t); a, b = C('ship_seam'), C('own_seam'); d = gone(q); x = XEND - gone(9.) + gone(t); y, z = ground(x); go = 1 - sm(SLOW, STOP, q); up = sm(a - .75, a + .1, q); ph = d / .68 * math.pi; bob = -.020 * (1 - math.cos(2 * ph)) * go
    # where they are goes on ones, as the camera does that walks beside them; only what they do goes on twos. (On twos altogether they shook by 25 pixels, there and back, in every frame)
    at = V3(x, y - .02 * math.sin(ph) * go, z + bob); n = 4 * sm(b - .63, b + .03, q)
    arm = dict(arml=(.02 + .05 * up, -.03 * math.sin(ph) * go - .02 * up, .02 + .20 * up + .10 * sm(a + .1, a + 1.1, q) * (1 - .6 * sm(b - .5, b + .1, q))), armr=(0, .13 * math.sin(ph) * go, 0)); look = (4 * go + 20 * up - 5 * sm(b, b + 1., q), 2 + 7 * sm(a, a + .9, q) * (1 - sm(b - .3, b + .5, q)) - 4 * sm(b - .2, b + .5, q), 0)
    # first under the stones, far enough off to see that they are the stones of D7, and that one of them is mended from top to bottom; then to the mend itself
    e = sm(.30, 2.95, t); e2 = sm(b - .2, 5.9, t); yc, zc = ground(XEND); d_ = math.exp(mix(math.log(13.), math.log(3.15), e)); eye = V3(XEND + mix(-1.75, 1.62, e) - .10 * e2, yc - d_ + .68 * e2, zc + mix(.10, 1.50, e)); look_ = V3(XEND + mix(-1.05, .36, e) - .06 * e2, yc + .12, zc + mix(2.55, 1.70, e) + .02 * e2); cam = Cam(eye, look_, 50)
    pose = who.between(who.TO, n); J = who.joint(pose, 'handl', at, YAW, arm['arml']); L = J - V3(0, 0, .235) + V3(.012 * math.sin(ph * 2) * go, 0, 0)
    if n > 3: arm['armr'] = tuple(float(k) * sm(3, 4, n) for k in feel(pose, .3 + 2. * sm(b + .15, b + 1.8, q), look, lung(t)))                              # the fingers stay on the mend, whatever the head does, and go along it
    P = cast.person(cam, W, H, pose=pose, at=at, yaw=YAW, look=look, open=.75, gaze=(.45 * up, .1), lights=[light(1, tuple(L), 1.5, 15, .95), light(0, (.25, -.80, .45), .27, 10)], amb=.06, breath=lung(t), ss=ss, **arm)
    fig = stance(at=at, yaw=-90., footr=(.11, .1), footl=(-.11, -.1), hl=(-.30, .40, 1.26), hr=(.30, .05, .9), lamp=-1); lamps = [lamp(L, 1.62, .86, planes=0., ship=1., mini=0., near=.12, hard=13.)]
    img, Z, M, T = press((NOP, NOV, NOS), cam, W, H, bright=mix(.62, .20, sm(1.0, a + .25, t)), level=np.zeros((1, 4)), lamps=lamps, figure=fig, shadow_only=True, key=(-.74, -.42, .52), body=.26, stones=[0, 1, 8, 14, 15], ss=ss, raw=True, quick=True, crossed=1., lace=([0, 1, 8, 9, 10], [0, 1, 8, 9, 15]), fade=(zc + 2.2, zc + 5.7, .16))
    cast.over(img, Z, lantern.hung(cam, W, H, L, swing=(3 * math.sin(ph * 2) * go, 0), ss=ss)); cast.over(img, Z, P); rope(img, Z, P, L); return burin.down(img, ss)
_m = Model(); _m.poly([(0, 900, 0), (1, 900, 0), (1, 900, 1)], PLANE, (1, 0, 0), 0., tone=(0., 0.), g=((0, 0, 0), (1, 0, 0))); NOP, NOV, NOS = _m.arrays()      # there is nothing here but the ship
