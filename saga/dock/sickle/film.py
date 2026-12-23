"""D7 to D13: the old ship. uv run python saga/kit/make.py saga/dock strip D7      (through out/dock/slot)"""
import crimson
import sys, math, functools, pathlib
import numpy as np, cv2, burin, clock, sickle, stage
from ease import sm, mix, two, keys
from burin import Cam, LIN
from stage import *
from along import D8
from within import D9, D10, D11
from oldhook import D13
cue = clock.CUES
def C(name): return clock.CUES[name][1]
def V3(*a): return np.array(a, float)
# ------------------------------------------------------------------ the hall: a sheet folded like a hand held round something. Its folds run to one point far behind the hollow of the ship's curve, as seen from where D7 ends; they are of all widths, some are black, and long ones cross the others. Only the stones light it
D7END = dict(eye=(0., -106., 2.2), look=(-1., 0., 25.), mm=28.)
HOLLOW = V3(21.0, -3.2, 29.0)                                                               # the middle of the curve, in the hall
DEEP = 380.
END = Cam(D7END['eye'], D7END['look'], D7END['mm'])
def page(u, v, dep): return END.eye + (END.f + (END.r * u + END.u * v) / (D7END['mm'] / 36.)) * dep   # a place by where it is in D7's last picture (in widths of it, from its middle) and how far away
#        angle on the page (from the right, anticlockwise), metres toward us for each metre outward; then the leaf from here to the next: how pale, how it is ruled (degrees from its first crease), what it has of its own
FOLD = [(322, 8.9, .62, 74, .05), (356, 6.1, .05, 20, .0), (5, 8.8, .80, 98, .06), (31, 7.3, .16, 40, .02), (43, 9.6, .50, 16, .05), (84, 8.3, .04, 60, .0), (99, 11.9, .70, 84, .06), (121, 8.1, .12, 30, .0), (129, 9.1, .05, 100, .0), (166, 2.6, .30, 18, .03), (185, 3.4, .78, 80, .07), (213, 4.65, .10, 50, .0), (224, 6.7, .56, 24, .05), (269, 7.25, .14, 94, .02), (286, 9.0, .62, 66, .07)]
#        the long ones that cross: four corners (u, v, metres away; the last one's distance follows), how pale, ruled along (0) or across (90), of its own
LONG = [(((-.50, -.130, 134), (.64, .000, 126), (.64, -.065, 112), (-.50, -.165)), .52, 4, .05), (((-.50, -.165, 124), (.64, -.065, 112), (.64, -.150, 122), (-.50, -.186)), .10, 82, .0),
        (((-.36, .200, 132), (.64, .075, 124), (.64, .130, 110), (-.36, .262)), .13, 84, .0), (((-.36, .262, 122), (.64, .130, 110), (.64, .235, 120), (-.36, .300)), .58, 3, .05),
        (((-.105, .32, 124), (-.315, -.21, 128), (-.66, -.21, 112), (-.66, .32)), .42, 70, .06)]
@functools.lru_cache(None)
def hall_():
    e = unit(HOLLOW - END.eye); A = END.eye + e * DEEP; r_ = unit(END.r - e * (END.r @ e)); u_ = np.cross(r_, e); m = Model(); n = len(FOLD); q = [unit(r_ * math.cos(math.radians(a)) + u_ * math.sin(math.radians(a)) - k * e) for a, k, *_ in FOLD]; pale = []; own = []; at = []
    for i in range(n):
        a, b = q[i], q[(i + 1) % n]; pl, rl, ow = FOLD[i][2:]; N = unit(np.cross(a, b)); side = np.cross(N, a); r = a * math.cos(math.radians(rl)) + side * math.sin(math.radians(rl)); w = np.cross(N, r) * 22.; la, lb = (DEEP - 14) / -(a @ e), (DEEP - 14) / -(b @ e)
        m.poly([A + a * 1.5, A + a * la, A + b * lb, A + b * 1.5], PLANE, w, -w @ A, tone=(0., 1.), g=(END.eye + e * 235, END.eye + e * 150), tone2=(1., .15), g2=(END.eye + e * 96, END.eye + e * 62), tag=i); pale.append(pl); own.append(ow); at.append((FOLD[i][0], FOLD[(i + 1) % n][0]))
    for c, pl, rl, ow in LONG:
        p = [page(*k) for k in c[:3]]; N = unit(np.cross(p[1] - p[0], p[2] - p[0])); d = page(*c[3], 1.) - END.eye; p.append(END.eye + d * ((p[0] - END.eye) @ N) / (d @ N)); a = unit(p[1] - p[0]); r = a * math.cos(math.radians(rl)) + np.cross(N, a) * math.sin(math.radians(rl)); w = np.cross(N, r) * 22.; m.poly(p, PLANE, w, -w @ p[0], tone=(1., 1.), g=(p[0], p[2]), tag=50 + len(pale)); pale.append(pl); own.append(ow); g = [math.degrees(math.atan2(v - .03, u - .145)) % 360 for u, v, *_ in c]; at.append(None)
    X, Y = V3(-30, -112, 0), V3(42, 32, 0); k = unit(Y - X); s = V3(k[1], -k[0], 0.)                                                        # the floor: two sheets, one of them rising to the right
    m.poly([X, Y, Y + V3(-190, 0, 0), X + V3(-190, 0, 0)], FLOOR, (.9, 9., 0), 0., tone=(1., 1.), g=((0, -60, 0), (0, 6, 0)), tag=100); pale.append(.50); own.append(.085); at.append(None)
    w = np.cross(unit(np.cross(k, s + V3(0, 0, .07))), unit(k * .8 + s)) * 12.; m.poly([X, X + s * 200 + V3(0, 0, 14.), Y + s * 200 + V3(0, 0, 14.), Y], FLOOR, w, 0., tone=(1., 1.), g=((0, -60, 0), (0, 6, 0)), tag=101); pale.append(.34); own.append(.045); at.append(None)
    return m.arrays(), np.array(pale), np.array(own), at
def sm_(a, b, x): q = np.clip((x - a) / (b - a), 0, 1); return q * q * (3 - 2 * q)
@functools.lru_cache(None)
def ship_angles():
    """where on the page, seen from the hollow, the ship is, every 3 metres along it"""
    I = sickle.facts(); s = np.arange(0., 131., 3.); p = np.array([sickle.world(I['q'](q, 0.)) - HOLLOW for q in s]); return s, np.degrees(np.arctan2(p @ END.u, p @ END.r)) % 360
def behind(u):
    """how much of the light on the ship each fold behind it has seen (u: how far the light has gone past each place along it)"""
    k = sm_(-14., 8., u); s, a = ship_angles(); v = np.interp(s, S_AT, k); out = []
    for q in hall_()[3]:
        i = np.ones(len(s), bool) if q is None else (a - q[0]) % 360 <= (q[1] - q[0]) % 360; out.append(float(v[i].mean() if q is None else v[i].max()) if i.any() else float(v.max()) * .5)
    return np.array(out)
def lit(cold=0., warm=0., seen=0., ground=1.):
    """the level of every plane: how much of the stones' light, cold and warm, and how much of its own"""
    A, pale, own, at = hall_(); LV = np.zeros((len(pale), 4)); LV[:, 0] = own * seen; LV[:, 2] = pale * cold; LV[:, 3] = pale * warm; LV[-2:] *= ground; return LV
def lantern_at(P):
    c, s = math.cos(P[3]), math.sin(P[3]); x, y, z = P[47], P[48], P[49]; return P[:3] + V3(x * c - y * s, x * s + y * c, z)
def pace(d, go=1., step=.64):
    """feet of somebody who has gone d metres: right and left, each how far ahead of them and how high. go: how fast they still go, 0..1"""
    q = d / step; k = math.floor(q); f = q - k; st = (.5 - f) * step; sw = (-.5 + 2 * sm(0, 1, f) - f) * step; up = .10 * math.sin(math.pi * f) * go; return ((st, 0.), (sw, up)) if k % 2 == 0 else ((sw, up), (st, 0.))
S0, S1 = 34., 129.                                                                          # from the first stone to the broken tip
def D7(t, W, H, ss=2):
    q = sm(-.6, 7.6, t); eye = V3(*(mix(a, b, q) for a, b in zip((-12.5, -63., 2.6), D7END['eye']))); look = V3(*(mix(a, b, q) for a, b in zip((3., 0., 15.), D7END['look']))); cam = Cam(eye, look, D7END['mm']); a0 = C('ship_seen'); a1 = C('gaps_seen')
    f = keys(t, (a0 - .10, 34.), (a1 - .2, S1 + 6.)); u = f - S_AT; b = sm_(-3., 5., u) * (.76 + .50 * np.exp(-(np.maximum(u, 0) / 9.) ** 2)) * sm_(34.2, 37.6, S_AT); back = S_AT - keys(t, (a0 + .9, 40.), (a1 - .3, -14.)); b = np.maximum(b, .62 * sm_(-4., 8., back) * (S_AT <= 38.))      # it goes along the stones; and slowly back down the handle
    LV = lit(cold=.62, seen=.12 + .88 * behind(np.where(b > .02, 40., -40.)) * sm(a0, a1, t), ground=1.)
    go = 1 - sm(1.0, 1.7, t); d = 1.30 * (t - .5 * max(t - 1.0, 0.) ** 2 / .7 if t < 1.7 else 1.35); (fr, ur), (fl, ul) = pace(d + .22, go); up = sm(1.35, 2.3, t); hd = -58.; h = math.radians(hd); at = V3(-15.9, -31.2, 0.) + V3(-math.sin(h), math.cos(h), 0.) * d
    P = stance(at=at, yaw=hd + 26 * up, footr=(.12, fr * go + .06 * (1 - go)), footl=(-.11, fl * go - .08 * (1 - go)), rise_r=ur, rise_l=ul, hips=.03 * go, hr=(.30, .34 + .05 * up, 1.16 + .74 * up), hl=(-.27, .08 - .16 * go * math.sin(d * 4.9), .82), look=(4., -8. + 26 * up), lamp=1, lean=5. * go - 2. * up); L = lantern_at(P); d = float((L - eye) @ cam.f)
    lamps = [lamp(L, 1.6, 2.7, planes=1., ship=0., mini=0., near=.12), lamp(L + V3(.25, -.5, .1), .75, 1.6, planes=0., ship=0., mini=1., near=.12), lamp((-8., -10., 1.5), 1.75 * sm(a0 + .3, a0 + 1.6, t), 11.5, planes=0., ship=1., mini=0.)]
    def draw(img, Z, w, h): point(img, Z, cam, L, max(46. / d, 1.7), n=2 if d < 38 else 1.6, step=max(60. / d, 3.4), fat=max(18. / d, 1.1), hide=1.)
    return press(HM, cam, W, H, bright=b, level=LV, lamps=lamps, figure=P, body=.50, nowhere=.16, top=.56, reach=20., back=(.60, -.12, .79), rim=1.65 * sm(a1 - 1.3, a1 + .5, t), ss=ss, after=draw)
HM = hall_()[0]
def D12(t, W, H, ss=2):
    """two short lights along the first third of the stones; the long one runs from the ring down to the broken tip, and with it the world turns, until the ship hangs as the empty hook hung. It stays; it goes out from the tip back to the heel, stone by stone; one lamp is left"""
    a = C('answers'); g = t - a; roll = 90. * keys(g, (1.15, 0.), (4.25, 1.)); z = roll / 90.; mm = 28. * (17.4 / 28.) ** z; mid = V3(-1.2, 0., 26.3); look = V3(*D7END['look']) * (1 - z) + mid * z; cam = Cam(D7END['eye'], look, mm, roll=roll); short = 0.
    for k in (0., .5): short = max(short, sm(k - .02, k + .10, g) * (1 - sm(k + .20, k + .34, g)))
    f = keys(g, (.98, -14.), (1.35, 30.), (3.55, S1 + 5.)) - S_AT; out = keys(g, (5.75, S1 + 10.), (7.08, -26.)) - S_AT; long_ = sm_(-2., 4., f) * (.80 + .45 * np.exp(-(np.maximum(f, 0) / 8.) ** 2)) * sm_(-7., 11., out) * (g > .95)
    shrt = short * sm_(-2., 3., 66. - S_AT) * sm_(-4., 3., S_AT - 32.); w = np.maximum(long_, shrt * .95); gl = np.array([float(np.interp(q['s'], S_AT, w)) for q in sickle.TEETH]); LV = lit(warm=1.0, seen=.2 * (1 - sm(5.8, 7., g)), ground=.7 * (1 - .8 * z)); L = sickle.SLIT + V3(.6, -1.6, .1)
    def draw(img, Z, w_, h_): point(img, np.full_like(Z, 1e9), cam, L, 2.2, n=1.5, step=3.6, fat=1.2, hide=1.)
    left = 1 - sm(5.9, 7.0, g)
    return press(HM, cam, W, H, bright=.06 * left, warm=w, glow=gl, level=LV, body=.6, amb=.02 * left, throw=1., stones=[0, 8, 14, 15], haft=.9, topw=.80, reach=20., flank=2.6, low=(1., 17.), back=(.42, .42, .80), rim=1.05 * (1 - sm(a + .75, a + 1.7, t)), ss=ss, after=draw)
