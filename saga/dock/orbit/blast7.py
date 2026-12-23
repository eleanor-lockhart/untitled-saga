"""Y7, Y10: the heart of the dock is blown open. Half a second whole; the pinch; the break; fire out of the seam, all round, and along the axis; then, outside again, steel on steel, an arm that breaks at its root, the windows going out, a piece of the ring that passes us, and nothing.
The camera stands still in both, 200 m from the hub (../common/blown.py is the torn station, ../common/boom.py the fire). Time is counted in `b`: seconds since the fire is there. For K8: STILL is how the station is left."""
import math, numpy as np, cv2, burin, boom as X, station as S, blown as B
from burin import Cam, light, LIN, h2
from ease import sm, mix, two, keys
from clock import cue, LEN, TURN
import film as F
V, unit = F.V, F.unit
FR = 1 / 24.; NEAR = 1                                                                          # the arm that hangs toward us, and breaks
T0 = 60.; AGO = 1.62                                                                            # degrees at the beginning of Y7; Y10 begins so many seconds after the fire came
def hung(eye, p, mm, px, py, along, ang):
    """a camera at `eye` that has p at (px, py) of the page, and the direction `along` leaves that place at `ang` degrees (0 to the right, 90 up)"""
    f = 1920 * mm / 36; q = unit(V((px - 960) / f, (540 - py) / f, 1.)); a = math.radians(ang); e = V(math.cos(a), math.sin(a), 0.); e = unit(e - q * (e @ q)); r0 = unit(np.asarray(p, float) - eye); u = unit(along - r0 * (along @ r0))
    M = np.stack([r0, u, -np.cross(r0, u)], 1) @ np.stack([q, e, np.cross(q, e)], 1).T; c = Cam(eye, eye + M[:, 2], mm); c.r, c.u = M[:, 0], M[:, 1]; return c
def seat():
    A = S.axes_of(S.state(turn=T0), NEAR); th, ph = math.radians(32.), math.radians(45.); d = (A[2] * math.cos(ph) + A[0] * math.sin(ph)) * math.sin(th) - V(0, 1, 0) * math.cos(th); return hung(d * 200., V(0, -6, 0), 18, 1390, 395, A[2], -155)
CAM = seat(); HUB = V(0, -13., 0)
SKY = F.sky(F.limb(CAM, (1500, 5200), (1500, 868), (1760, 850), 1.6, 26., .30), .26)
def way(px, py): return unit(F.ray(CAM, px, py))
KEY = unit(-.55 * CAM.r + .72 * CAM.u - .42 * CAM.f)
def base(k=1.): return [light(0, KEY, .46 * k, -1), light(0, unit(.8 * CAM.r - .1 * CAM.u - .5 * CAM.f), .12 * k, -1), light(0, way(1760, 1000), .50 * k, 13)]
# ------------------------------------------------------------------ the fire
class Tongue(X._Cloud):
    """fire that hangs together from where it comes out to its tip. ring: the radius of what it runs round (the spindle), 0 for none"""
    def __init__(s, seed, root, aim, long, wide, n=11, ring=0., crook=.5):
        r = np.random.default_rng(seed); s.at, s.a, s.long, s.size, s.n = np.array(root, float), unit(aim), long, wide, n; f = (np.arange(n) + .6 * r.random(n)) / (n - .4); s.f = f; b = unit(np.cross(s.a, (0, 0, 1.) if abs(s.a[2]) < .9 else (1., 0, 0))); c = np.cross(s.a, b); q = r.random(n) * 2 * math.pi + np.arange(n) * 2.4
        s.side = (b * np.cos(q)[:, None] + c * np.sin(q)[:, None]) * (ring * (1 - .5 * f) + crook * wide * (.2 + .8 * f) * r.random(n) ** .5)[:, None]; s.r = wide * (.46 + .50 * f ** .7) * (.78 + .44 * r.random(n)) * np.where(f > .9, .72, 1.); s.cool = (1.55 - .95 * f) * (.8 + .45 * r.random(n)); s.skin, s.amp = wide * .60, wide * .27; s.t0, s.last = 0., 2.3
    def state(s, u):
        if u < 0 or u > s.last: return None, None, 0, 0, 0, 0
        go = 1 - math.exp(-u * 4.4); P = np.zeros((s.n, 5)); P[:, :3] = s.at + s.a * (s.long * s.f * go)[:, None] + s.side * (.45 + .55 * go); P[:, 3] = s.r * (.45 + .55 * go) * (1 - .5 * min(max((u - .9) / 1.2, 0.), 1.)); P[:, 4] = np.clip(1.22 + .55 * (1 - s.f) ** 3 - u / s.cool * .95, 0., 1.6); c = P[:, :3].mean(0)
        return P, c, float((np.linalg.norm(P[:, :3] - c, axis=1) + P[:, 3]).max() + s.amp), max(.55 - u * 1.8, 0.), min(max((u - .66) / 1.25, 0.), 1.) * .98, u * .7
    def light(s, u): return s.at, 0., s.size
def cloud(c, img, Z, cam, u, pitch=6.5):
    """boom._Cloud.draw, walked at half the size (a cloud has no fine edges) and cut at full size: a quarter of the time"""
    P, C, R, core, eat, roll = c.state(u)
    if P is None: return
    v = C - cam.eye; d = float(v @ cam.f)
    if d + R < 1: return
    h, w = Z.shape; z = Z[::2, ::2].astype(np.float32).copy(); M, T, G, D = X._march(z, cam.row(), P, C, R, c.skin, c.amp, roll, eat, core, np.array([*unit((-.5, -.5, .7)), 1.]), 1e9); on = M >= 0
    if not on.any(): return
    j, i = np.nonzero(on); j0, j1, i0, i1 = max(j.min() - 2, 0), min(j.max() + 3, on.shape[0]), max(i.min() - 2, 0), min(i.max() + 3, on.shape[1]); q = on[j0:j1, i0:i1].astype(np.float32); n = (2 * (i1 - i0), 2 * (j1 - j0)); up = lambda a: cv2.resize(a, n, interpolation=cv2.INTER_LINEAR); k = up(q); e = np.maximum(k, 1e-3)
    t, g, dd = (up(a[j0:j1, i0:i1] * q) / e for a in (T, G, np.where(on, D, 0.).astype(np.float32))); m = up((M[j0:j1, i0:i1] == 1).astype(np.float32) * q) / e; J, I = slice(2 * j0, 2 * j1), slice(2 * i0, 2 * i1); hit = (k > .5) & (dd < Z[J, I]); mm = np.where(hit, np.where(m > .5, 1, 0), -1).astype(np.int16)
    im = burin.engrave(mm, t.astype(np.float32), g.astype(np.float32), np.full(mm.shape, -1, np.int8), c.ramp, X.FNR, X.FOWN, pitch * w / 1920, .06, LIN); img[J, I][hit] = im[hit]; Z[J, I][hit] = dd[hit]
class Fire:
    """a cloud with its own clock: most of its size by the third frame, and then it creeps"""
    def __init__(s, c, jump=.30, slow=2.6, late=0., end=1.62, rate=.80): s.c, s.jump, s.slow, s.late, s.end, s.rate = c, jump, slow, late, end, rate
    def time(s, b): b -= s.late; return -1. if b < 0 else s.jump * (1 - math.exp(-(b + .045) / .06)) + min(b, s.end) / s.slow + max(b - s.end, 0.) * s.rate
    def draw(s, img, Z, cam, b):
        if b >= s.late: cloud(s.c, img, Z, cam, s.time(b))
    def light(s, b): return s.c.light(s.time(b)) if b >= s.late else (s.c.at, 0., 60.)
def round_(a, y=0.): return V(math.sin(a), y, math.cos(a))
BODY = Fire(X.Boom(11, 0., (0, -11, 0), 31., n=36))
AXIS = [Fire(Tongue(21, (0, -17, 0), (.05, -1., .10), 116., 12.5, 17, ring=8.), slow=2.4), Fire(Tongue(22, (0, 15, 0), (-.05, 1., 0), 95., 15., 12), slow=2.4)]
SHEET = []
for _i in range(15): _a = 2 * math.pi * (_i + .5 * h2(_i, 3.)) / 15; SHEET.append(Fire(Tongue(40 + _i, round_(_a) * 15. + V(0, -13.5, 0), round_(_a, .22 * (h2(_i, 8.) - .55)), mix(44., 112., h2(_i, 5.) ** 1.3), mix(9., 13., h2(_i, 6.))), slow=mix(1.9, 2.5, h2(_i, 4.)), rate=1.1))
SPARK = X.sparks(6, 1000, 0., (0, -12, 0), (22., 190.), (.4, 2.3), .27); FLAT = X.sparks(7, 500, 0., (0, -13.5, 0), (60., 260.), (.3, 1.5), .29)
FLAT.V[:, :, 1] *= .10                                                                          # these fly in the plane of the ring
DUST = X.Chunks(5, 90, 0., (0, -12, 0), (8., 64.), (.8, 6.5), spread=15.)
PASS = AGO + 1.98                                                                               # the piece of the ring that goes past us does so in Y10, second 1.98
_p0 = round_(math.radians(T0 + 178.)) * 16. + V(0, -15., 0); _to = CAM.eye + CAM.f * 14. + CAM.r * 9.5 - CAM.u * 7.
def _face(tilt, lean):
    """the axes of a piece of the ring that shows us its face with the bolt holes"""
    c, s = math.cos(math.radians(lean)), math.sin(math.radians(lean)); y = unit(-CAM.f + tilt * CAM.u + .35 * tilt * CAM.r); z = CAM.r * c + CAM.u * s; z = unit(z - y * (z @ y)); return np.array([np.cross(y, z), y, z])
BIG = [(B.SEGMENT, _p0, (_to - _p0) / PASS, (.35, .5, .8), 34., 20.),
       (B.LATTICE, round_(math.radians(T0 + 245.)) * 34. + V(0, -8, 0), round_(math.radians(T0 + 262.)) * 23. + V(0, -13., 0), (.2, .9, .4), 31., 70.),
       (B.RAIL, round_(math.radians(T0 + 150.)) * 26. + V(0, -16, 0), round_(math.radians(T0 + 164.)) * 35. + V(0, -20., 0), (.7, .3, .5), 62., 10.),
       (B.SEGMENT, round_(math.radians(T0 + 30.)) * 18. + V(0, -14, 0), round_(math.radians(T0 + 38.)) * 41. + V(0, 9., 0), (.6, .2, .7), 47., 130.)]
def pieces(img, Z, b, L, w=0.):
    L = L + [light(0, unit(HUB - CAM.eye), 1.5 * min(w, 1.), 15)] if w > .02 else L                                                 # they are between us and the fire: it gives them an edge
    for i, (kind, p, v, ax, w, a0) in enumerate(BIG): B.piece(img, Z, CAM, kind, p + v * b, _face(.55, -24.) @ B.spin(.8 * CAM.r + .5 * CAM.u + .3 * CAM.f, 30. * (b - PASS + .36)) if i == 0 else B.spin(ax, a0 + w * b), L, amb=.03)
def fires(img, Z, b):
    for q in SHEET + AXIS + [BODY]: q.draw(img, Z, CAM, b)
def glow(b, k=1.):
    """what the fire does to the light of the place: two lamps, one before the hub and one behind it, so that the arms are lit along their length and their shadows run outward"""
    _, w, _ = BODY.light(b); w *= k; return [light(1, HUB + V(0, -26., 0), 6.5 * w, 15, 58.), light(1, HUB + V(0, 46., 0), 4. * w, 15, 58.)], w
class _Lamp:
    def __init__(s, w): s.w = w
    def light(s, t): return HUB, s.w, 70.
NEXT = {10: 9, 9: 8, 8: 3, 3: 2, 2: 1, 1: 0, 15: 14, 14: 3, 13: 1, 12: 11, 11: 3}
def darker(img):
    """everything one register down"""
    p = np.array([LIN[k] for k in range(16)], np.float32); s = img.shape; q = img.reshape(-1, 3); o = np.zeros(len(q), np.int8); best = np.full(len(q), 1e9, np.float32)
    for k in (0, 1, 2, 3, 8, 9, 10, 12, 13, 14, 15): d = ((q - p[k]) ** 2).sum(1); m = d < best; o[m] = k; best[m] = d[m]
    to = np.array([NEXT.get(k, 0) for k in range(16)]); img[:] = p[to[o]].reshape(s)
def poly(img, pts, reg): k = img.shape[1] / 1920; cv2.fillPoly(img, [np.int32(np.array(pts) * k * 8)], tuple(float(v) for v in LIN[reg]), cv2.LINE_8, 3)
def pg(p): return F.page(CAM, p)[:2]
def inside(c, d, m=26.):
    """the tip d of a ray from c, drawn back until it is in the picture"""
    u = 1.
    for a, b, hi in ((c[0], d[0], 1920.), (c[1], d[1], 1080.)):
        if b < m: u = min(u, (a - m) / max(a - b, 1e-6))
        if b > hi - m: u = min(u, (hi - m - a) / max(b - a, 1e-6))
    return c[0] + (d[0] - c[0]) * u, c[1] + (d[1] - c[1]) * u
def star(img, k, reg=10, at=HUB, n=17, seed=2., inner=47., lo=66., hi=165., turn=0.):
    """a ragged star in the plane of the ring, and its two points along the axis"""
    q = []; c0 = pg(at)
    for i in range(n): a = 2 * math.pi * (i + .5 * (h2(i, seed) - .5)) / n + turn; q += [inside(c0, pg(at + round_(a) * mix(lo, hi, h2(i, seed + 4.) ** 1.6) * k), 18. + 60. * h2(i, seed + 9.)), pg(at + round_(a + math.pi / n * (.8 + .4 * h2(i, seed + 7.))) * inner * (.85 + .3 * h2(i, seed + 5.)) * (.6 + .4 * k))]
    poly(img, q, reg)
    for s, l in ((-1., 95.), (1., 80.)): c, d = np.array(pg(at)), np.array(inside(c0, pg(at + V(0, s * l * k, 0)))); u = unit(d - c); w = V(-u[1], u[0]); poly(img, [c + w * 110 * k, d, c - w * 110 * k], reg)
def cuts(img, k, turn):
    """the ring, cut in twelve places: the light comes through"""
    for i in range(12): a = math.radians(turn) + 2 * math.pi * (i + .5) / 12; w = .035 + .03 * h2(i, 3.); r = 21. + 8. * h2(i, 6.) * k; poly(img, [pg(round_(a - w * .4) * 13.2 + V(0, -16.6, 0)), pg(round_(a - w) * r + V(0, -13., 0)), pg(round_(a + w) * r + V(0, -13., 0)), pg(round_(a + w * .4) * 13.2 + V(0, -16.6, 0))], 10)
def Y7(t, W, H):
    n = int(round((t - cue('blast')) * 24)); b = (n - 4) * FR; turn = T0 + TURN * t
    if n < 2:                                                                                  # it is whole
        img, Z = F.ground(CAM, W, H, SKY); B.draw(img, Z, CAM, B.state(turn=turn, t=t, rows=1., hub=1.04, every=True), base(1.35), amb=.13)
        if n >= 0:                                                                             # the pinch
            darker(img); c = np.array(pg(HUB)); k = (1., .5)[n]
            for i in range(22): a = 2 * math.pi * (i + .4 * h2(i, 2.)) / 22; u = V(math.cos(a), math.sin(a)); r0 = mix(150., 250., h2(i, 5.)) * k + 26; F.rule(img, c + u * r0, c + u * (r0 + mix(70., 190., h2(i, 7.)) * mix(1., .7, n)), 9 if i % 3 else 10, 1.8, 1.)
            F.dot(img, *c, (9., 15.)[n], 10)
        return burin.down(img, 2)
    P = B.state(turn=turn + (.40 * math.exp(-b * 2.6) * math.sin(b * 34.) if b > 0 else 0.), t=cue('blast'), torn=1., glow=1., askew=(4. * sm(-.1, .3, b), 8. * sm(-.1, .5, b)), hub=0.)
    if n < 4:                                                                                  # the break: what it is that breaks, in black
        img, Z = F.ground(CAM, W, H, F.sky(F.NOPLANET, 0.)); star(img, (.62, 1.)[n - 2]); B.draw(img, Z, CAM, P, [], amb=0., halo=0., black=range(12)); cuts(img, (.5, 1.)[n - 2], turn); return burin.down(img, 2)
    img, Z = F.ground(CAM, W, H, SKY); L, w = glow(b); B.draw(img, Z, CAM, P, base(mix(1., .5, w)) + L, amb=.09); fires(img, Z, b); lamp = _Lamp(w); DUST.draw(img, Z, CAM, b, fire=lamp, sun=(KEY, .3), k=6.); pieces(img, Z, b, base(.7) + L, w); FLAT.draw(img, Z, CAM, b); SPARK.draw(img, Z, CAM, b); return burin.down(img, 2)
# ------------------------------------------------------------------ Y10
BR = 25 * FR                                                                                    # the fire at the root of the arm; two frames before it one sees the arm with a corner in it, black
REST = 2.42                                                                                     # nothing moves any more but what flies
def y10_turn(t): s = cue('stopped'); u = min(t, s); return T0 + TURN * (LEN['Y7'] + u - u * u / (2 * s))
def y10_snap(t):
    n = int(round(t * 24)); c = max(t - BR, 0.)
    if n < 23: k = sm(.35, .95, t); return (NEAR, -.75 * k * math.sin(t * 58.), .5 * k * math.sin(t * 47. + 1.), 0., 0.)
    u = 1 - (1 - min(c / (REST - BR), 1.)) ** 2.6; return (NEAR, -mix(5., 27., u) - .5 * c, mix(1.5, 13., u) + .3 * c, mix(0., 9., u) + .5 * c, 1., 2.6 + 13. * (1 - math.exp(-c / .36)) + 1.1 * c)          # torn off; and then it only drifts
def y10_state(t):
    s = cue('stopped'); free = 1 - (1 - min(max((t - BR) / (REST - BR), 0.), 1.)) ** 2.2; return B.state(turn=y10_turn(t), t=0., torn=1., glow=mix(1., .70, sm(2.2, 4., t)), askew=(mix(4., 13., free), mix(8., 17., free)), hub=0., snap=y10_snap(t), dark=-1. if t < .35 else 20. + 244. * ((t - .35) / (s - .35)) ** 1.15)
_P = B.state(turn=y10_turn(BR)); _ax = S.axes_of(_P, NEAR); GAP = B.ROOT + 3.
def arm_at(r, front=0., late=0.): return B.where(y10_state(BR + late), NEAR, r, 0., front) if late else S.where(_P, NEAR, r, 0., front)
SECOND = [Fire(X.Boom(31, 0., arm_at(GAP, 1.), 24., n=34), jump=.28, slow=1.2, end=.5, rate=1.7), Fire(Tongue(32, arm_at(GAP, 4.), -_ax[1] + .5 * _ax[0], 46., 9., 9), jump=.30, slow=1.0, end=.5, rate=1.6), Fire(Tongue(33, arm_at(GAP), -_ax[0] - .3 * _ax[1], 50., 9., 9), jump=.30, slow=1.0, end=.5, rate=1.6), Fire(Tongue(34, arm_at(GAP), .8 * _ax[0] + .5 * _ax[1], 40., 8., 8), jump=.30, slow=1.0, end=.5, rate=1.6),
          Fire(X.Boom(35, 0., arm_at(77., 3., .30), 15., n=26), jump=.28, slow=.95, late=.30, end=.5, rate=1.7), Fire(X.Boom(36, 0., arm_at(121., 3., .54), 11., n=22), jump=.28, slow=.85, late=.54, end=.5, rate=1.7)]
SPARK2 = X.sparks(16, 420, 0., arm_at(GAP, 2.), (18., 120.), (.25, 1.3), .25); SPARK3 = X.sparks(17, 200, .30, arm_at(77., 3., .30), (14., 80.), (.2, .9), .22); SPARK4 = X.sparks(18, 140, .54, arm_at(121., 3., .54), (12., 60.), (.2, .8), .2)
DUST2 = X.Chunks(15, 46, 0., arm_at(GAP, 2.), (6., 46.), (.7, 5.), spread=8.)
LOOSE = []                                                                                      # (the arm, metres out, sideways, toward the front, its size, when it goes, extra speed)
for _i in range(15): LOOSE.append((NEAR if _i % 5 < 3 else (0 if _i % 5 == 3 else 2), 197. + 44. * h2(_i, 3.), 13. * (h2(_i, 1.) - .3), 9. + 5. * h2(_i, 2.), 2.2 + 3.2 * h2(_i, 4.) ** 2, .15 + .95 * h2(_i, 9.), .7 + .9 * h2(_i, 5.)))
class _Loose(X.Chunks):
    def __init__(s): s.n = len(LOOSE); r = np.random.default_rng(3); s.ax = r.normal(size=(s.n, 3)); s.ax /= np.linalg.norm(s.ax, axis=1, keepdims=True); s.wv = 50. * (r.random(s.n) - .5)
    def rows(s, t):
        o = []
        for i, (k, r, side, front, L, at, sp) in enumerate(LOOSE):
            if t < at: continue
            P = B.state(turn=y10_turn(at)); p = S.where(P, k, r, side, front) + (S.away(P, k, r) * sp + V(0, -5. * (h2(i, 12.) - .2), 0) + S.axes_of(P, k)[2] * 6. * (h2(i, 13.) - .25)) * (t - at); A = B.spin(s.ax[i], 40. * i + s.wv[i] * (t - at)); o.append(np.concatenate([p, (L * .5, L * (.30 + .15 * h2(i, 6.)), L * (.22 + .2 * h2(i, 7.))), A.ravel(), [L]]))
        return np.array(o) if o else None
LOST = _Loose()
_l0 = S.where(B.state(turn=y10_turn(.55)), NEAR, 206., 10., 14.); _l1 = CAM.eye + F.ray(CAM, 470, 455) * 150.
def lamp_at(t): return _l0 + (_l1 - _l0) * (t - .55) / (4. - .55)
def kept(img, t):
    """the one lamp that is still lit"""
    if t < .55: return
    x, y = pg(lamp_at(t)); F.dot(img, x, y, 12.5, 14); F.dot(img, x, y, 10.7, 0); F.dot(img, x, y, 6.4, 15); F.rule(img, (x - 5, y - 9.5), (x + 5, y - 9.5), 3, 2.)
def Y10(t, W, H):
    n = int(round(t * 24)); b = AGO + t; c = t - BR; P = y10_state(t); img, Z = F.ground(CAM, W, H, SKY); L, w = glow(b); w2 = max(SECOND[0].light(max(c, 0.))[1], 0.) if c >= 0 else 0.; w3 = max(SECOND[4].light(c)[1], SECOND[5].light(c)[1]) if c > .30 else 0.
    lights = base(mix(.95, .5, max(w, w2))) + L
    if w2 > .01: lights += [light(1, arm_at(GAP, 26.), 6. * w2, 15, 42.), light(1, HUB + V(0, -30., 0), 2.6 * w2, 15, 60.)]
    if w3 > .01: lights += [light(1, arm_at(77., 17., .30) if c < .54 else arm_at(121., 17., .54), 3.4 * w3, 15, 30.)]
    if n in (23, 24):                                                                          # the arm, in black, with a corner in it
        k = (.78, 1.)[n - 23]; at = arm_at(GAP); star(img, k * .62, 10, at, 13, 9., 44., 62., 150.); B.draw(img, Z, CAM, P, lights, amb=.08, arms=(0, 2)); B.draw(img, Z, CAM, P, lights, amb=.08, halo=0., arms=(NEAR,), black=(NEAR,), hub=False)
    else: B.draw(img, Z, CAM, P, lights, amb=.08)
    bare = Z.copy()
    for q in SHEET + AXIS + [BODY]: q.draw(img, Z, CAM, b)
    B.grind(img, bare, CAM, y10_turn(t), max(1 - t / cue('stopped'), 0.) ** .8, t, long=100., m=13, spread=15., fat=1.5)      # no cloud hides them
    if c >= 0:
        for q in SECOND: q.draw(img, Z, CAM, c)
        DUST2.draw(img, Z, CAM, c, fire=_Lamp(w2), sun=(KEY, .3), k=6.); SPARK2.draw(img, Z, CAM, c); SPARK3.draw(img, Z, CAM, c); SPARK4.draw(img, Z, CAM, c)
    DUST.draw(img, Z, CAM, b, fire=_Lamp(max(w, w2 * .6)), sun=(KEY, .3), k=6.); LOST.draw(img, Z, CAM, t, fire=_Lamp(max(w, w2)), sun=(KEY, .55), k=6.); SPARK.draw(img, Z, CAM, b); B.glitter(img, Z, CAM, b - .5, 1100, 4, (1., 17.), .55, t=t); pieces(img, Z, b, base(.55) + lights[3:], max(w, w2)); kept(img, t); return burin.down(img, 2)
# ------------------------------------------------------------------ K8: how it is left
def STILL(turn=50.): P = y10_state(26.); P.update(turn=float(turn), dark=999., glow=0.); return P
def haze(img, Z, cam, at, age, n=520, seed=9, wide=1., t=0.):
    """the frozen air round the dead station, a long way off: light points on the dark, black ones on the bright edge of the planet. age: metres its fastest ones have gone"""
    r = np.random.default_rng(seed); d = r.normal(size=(n, 3)); d[:, 1] *= .6; d /= np.linalg.norm(d, axis=1, keepdims=True); p = np.asarray(at, float) + (d * (60. + age * r.random(n) ** 1.25)[:, None]) @ S.tip(24., -20., 10.); b = r.random(n); wink = (np.floor(t * 12 + 1e-6) + np.floor(r.random(n) * 19)) % 19 == 0; h, w = Z.shape; v = p - cam.eye; dd = v @ cam.f; f = w * cam.mm / 36; x = np.clip((w / 2 + f * (v @ cam.r) / dd).astype(int), 0, w - 1); y = np.clip((h / 2 - f * (v @ cam.u) / dd).astype(int), 0, h - 1); lit = img[y, x].max(1) > .12
    B.spots(img, Z, cam, p, wide * (.62 + .5 * b ** 2) * np.where(wink & ~lit, 1.5, 1.), np.where(lit, 0, np.where(wink | (b > .82), 10, np.where(b > .5, 9, np.where(b > .22, 8, 3)))), slack=1e9)
