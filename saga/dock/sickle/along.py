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
GO, SLOW, STOP = 1.40, 2.45, 3.25
def gone(t): return GO * t if t < SLOW else GO * (SLOW + (min(t, STOP) - SLOW) - (min(t, STOP) - SLOW) ** 2 / (2 * (STOP - SLOW)))
XEND, YAW = SEAM[0] - .52, -102.
def D8(t, W, H, ss=2):
    q = two(t); a, b = C('ship_seam'), C('own_seam'); d = gone(q); x = XEND - gone(9.) + gone(t); y, z = ground(x); go = 1 - sm(SLOW, STOP, q); up = sm(a - .75, a + .1, q); ph = d / .68 * math.pi; bob = -.020 * (1 - math.cos(2 * ph)) * go
    # where they are goes on ones, as the camera does that walks beside them; only what they do goes on twos. (On twos altogether they shook by 25 pixels, there and back, in every frame)
    at = V3(x, y - .02 * math.sin(ph) * go, z + bob); n = 4 * sm(b - .63, b + .03, q)
    arm = dict(arml=(.02 + .05 * up, -.03 * math.sin(ph) * go - .02 * up, .02 + .20 * up + .10 * sm(a + .1, a + 1.1, q) * (1 - .6 * sm(b - .5, b + .1, q))), armr=(0, .13 * math.sin(ph) * go, 0)); look = (4 * go + 20 * up - 5 * sm(b, b + 1., q), 2 + 7 * sm(a, a + .9, q) * (1 - sm(b - .3, b + .5, q)) - 4 * sm(b - .2, b + .5, q), 0)
    e = sm(2.5, b - .1, t); e2 = sm(b - .2, 7.4, t); xc = XEND - gone(9.) + gone(t) + (1 - sm(0, 3., t)) * .10; yc, zc = ground(xc); eye = V3(xc + mix(.95, 1.62, e) + .10 * e2, yc - mix(6.5, 3.15, e) + .30 * e2, zc + mix(1.45, 1.50, e)); look_ = V3(xc + mix(.62, .36, e), yc + .12, zc + mix(2.02, 1.70, e) + .02 * e2); cam = Cam(eye, look_, 50)
    pose = who.between(who.TO, n); J = who.joint(pose, 'handl', at, YAW, arm['arml']); L = J - V3(0, 0, .235) + V3(.012 * math.sin(ph * 2) * go, 0, 0)
    if n > 3: arm['armr'] = tuple(float(k) * sm(3, 4, n) for k in who.feel(pose, sm(b + .25, b + 1.9, q), look, lung(t)))                              # the fingers stay on the mend, whatever the head does, and go along it
    P = cast.person(cam, W, H, pose=pose, at=at, yaw=YAW, look=look, open=.75, gaze=(.45 * up, .1), lights=[light(1, tuple(L), 1.5, 15, .95), light(0, (.25, -.80, .45), .27, 10)], amb=.06, breath=lung(t), ss=ss, **arm)
    fig = stance(at=at, yaw=-90., footr=(.11, .1), footl=(-.11, -.1), hl=(-.30, .40, 1.26), hr=(.30, .05, .9), lamp=-1); lamps = [lamp(L, 1.62, .86, planes=0., ship=1., mini=0., near=.12, hard=30.)]
    img, Z, M, T = press((NOP, NOV, NOS), cam, W, H, bright=mix(.56, .20, sm(1.7, a, t)), level=np.zeros((1, 4)), lamps=lamps, figure=fig, shadow_only=True, key=(-.74, -.42, .52), body=.26, stones=[0, 1, 8, 14, 15], ss=ss, raw=True, quick=True)
    cast.over(img, Z, lantern.hung(cam, W, H, L, swing=(3 * math.sin(ph * 2) * go, 0), ss=ss)); cast.over(img, Z, P); return burin.down(img, ss)
_m = Model(); _m.poly([(0, 900, 0), (1, 900, 0), (1, 900, 1)], PLANE, (1, 0, 0), 0., tone=(0., 0.), g=((0, 0, 0), (1, 0, 0))); NOP, NOV, NOS = _m.arrays()      # there is nothing here but the ship
