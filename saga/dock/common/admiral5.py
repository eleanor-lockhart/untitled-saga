"""admiral5: two people on the face kit (act5.py), and what they wear.      import admiral5    makes 'admiral' and 'captain' known; call act5.tables(...) (or draw with crew5) after it

THE ADMIRAL   act5.put(M, T, F, K, Z, cam, 'admiral', at=(x, y, z), p=act5.pose(...), **admiral5.STERN)
    About sixty, broad. White peaked cap with a black band and the small white sun, cropped grey hair, black lips, pearl studs, a white greatcoat; a thin red cross painted over HER LEFT EYE (the picture's right): the eye is where its two strokes meet.
    Registers 0 1 8 9 10 and D for the cross. The cross is D in any light, so in the dark it is what is left of her eyes.
    THE SHADOW OF THE PEAK is real: it moves when the head does. By STERN's light (30 degrees up) the eyes are covered at pitch=-12 and seen at pitch=9.5. The cape comes with coat=True.
THE CAPTAIN of the Aurora: very long face, old, fair-minded, no gender to be told; hair like a close dark cap; metal rings from the collar to the chin.
    close:        act5.put(M, T, F, K, Z, cam, 'captain', at=(x, y, z), p=act5.pose(lid=.95, ...), **admiral5.FAIR)       with rings and coat. Under a lamp (F6) give the skin the rows of admiral5.LAMPLIT
    on a body:    crew5.pose('captain', ..., act=dict(lid=.95, gaze=(x, y, z), kp=.85, amb=.09))  or  crew5.left('captain', t, act=...)       nothing else: the head sets itself on crew5's neck (farther back, a little smaller) and leaves the neck and its rings to crew5
                  the chin is then .090 * p['s'] below p['H']: a neck of rings of your own ends there. Its skin is row crew5.ACT['captain'] + 0
ON THEIR OWN   HAT(low) the cap, rings(n, top, ...) a neck of rings, studs(), cross(), cuts(lines) lines cut into a face, skullcap(u, v), crop(u, v): parts for a hair function of your own"""
import math, cv2, numpy as np
import crimson, act5
from act5 import *
from facenet5 import TU, TAB, CU, U
# ------------------------------------------------------------------ small parts: sheets for a hair function (x, n, tone, u, v, skip, kind)
def sheet(X, mat, tone=1., u=None, v=None, n=None, flip=None):
    """a surface given as rows and columns of points. u: along what it is ruled (mm); v > 0: drawn there. flip: a point it must look away from"""
    N_ = normals(X) if n is None else n
    if flip is not None: N_ = N_ * np.sign((N_ * (X - A_(flip))).sum(-1, keepdims=True) + 1e-9)
    o = np.ones(X.shape[:2]); return (X, N_, o * tone, (np.zeros_like(o) if u is None else u * o), (o if v is None else v * o), np.zeros((X.shape[0] - 1, X.shape[1] - 1), np.bool_), 100 + mat)
def loft(rows, mat, a=(-180, 180), n=181, tone=1., yc=-8., rule=0, flip=(0, -8, 40)):
    """rows of functions of the angle: each row (half width, front, back, z(a)) with z a number or a function of radians"""
    q = np.radians(np.linspace(*a, n)); c, s_ = np.cos(q), np.sin(q); X = []
    for xs, yf, yb, z in rows: X.append(np.stack([xs * s_, np.where(c > 0, yc + (yf - yc) * c, yc + (yc - yb) * c), (z(q) if callable(z) else z) + 0 * q], -1))
    X = A_(X); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[:, n // 2], axis=0), axis=1))][:, None]; return sheet(X, mat, tone, np.degrees(q)[None] * 1.35 if rule else l, flip=flip)
def finer(R_, n=60):
    """rows of numbers -> n rows, smooth through them"""
    R_ = np.asarray(R_, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R_, axis=0), axis=1))]; return PchipInterpolator(l, R_)(np.linspace(0, l[-1], n))
def tube5(C, r, mat, n=9, tone=1.):
    """an open wire of radius r along C"""
    t = np.gradient(C, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9; a = np.cross(t, [.1, .2, .97]); a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-9; b = np.cross(t, a); q = np.linspace(0, 2 * np.pi, n); N_ = a[:, None] * np.cos(q)[None, :, None] + b[:, None] * np.sin(q)[None, :, None]
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))][:, None]; return sheet(C[:, None] + r * N_, mat, tone, l, n=N_)
def HAT(low=36., sun=True):
    """an officer's cap: band, crown that flares and stands higher in front, a glossy peak with a white edge, a cord, and the ship's sun. low: how high over the pupils its band begins"""
    zb = lambda h: (lambda q: low + h - 5 * (1 - np.cos(q)) * .5 - 5 * np.sin(q) ** 2 * (np.cos(q) < 0)); mix = lambda a, b, k: a + (b - a) * k; o = []
    o.append(loft([(80 + .1 * h, 96 + .1 * h, -104, zb(h)) for h in np.linspace(-1, 25, 6)], BAND))
    edge = lambda q: low + 70 + 7.5 * np.cos(q) - 5 * np.sin(q) ** 2; W_ = []
    for k in np.linspace(0, 1, 12): e = k ** 1.35; W_.append((mix(82, 119, e), mix(98, 126, e), mix(-104, -124, e), lambda q, k=k: mix(zb(25)(q), edge(q), k)))
    o.append(loft(W_, CAP, rule=1))
    o.append(loft([(119 + d, 126 + d, -124 - d, lambda q, h=h: edge(q) + h) for d, h in ((0, 0), (1.6, 1.4), (1.8, 3.2), (.6, 4.8), (-2, 5.6))], CAP, tone=1.15))
    o.append(loft([(119 * k - 2, 126 * k + 6 * (1 - k), -124 * k - 10 * (1 - k), lambda q, k=k: mix(low + 84, edge(q) + 5.6, k ** 2) + 3 * math.sin(math.pi * k)) for k in np.linspace(1, .02, 12)], CAP, tone=.9, rule=1))
    # the peak: it grows out of the band and is widest in the middle
    q = np.radians(np.linspace(-68, 68, 121)); w = 44 * np.cos(q * 90 / 68) ** .62; ed = lambda k, up=0.: np.stack([(80.6 + .16 * w * k) * np.sin(q), -8 + 105 * np.cos(q) + w * k * np.cos(q * .55), low + 3.5 - .40 * w * k - .0022 * (w * k) ** 2 + up + 0 * q], -1)
    o.append(sheet(A_([ed(k) for k in np.linspace(0, 1, 12)]), PEAK, u=np.linspace(0, 44, 12)[:, None], flip=(0, 60, -400))); o.append(tube5(ed(1.0), 1.25, METAL)); o.append(tube5(ed(.86, .4), .55, METAL))
    o.append(tube5(np.stack([82.4 * np.sin(q), -8 + 107.4 * np.cos(q), low + 6.2 - .6 * np.cos(q) + 0 * q], -1), 1.9, METAL, tone=.9))
    if sun:                                                          # a disc, a ring's gap, rays long and short, on the band and up the crown
        g = np.linspace(-19, 19, 77); X_, Z_ = np.meshgrid(g, g[::-1]); r = np.hypot(X_, Z_); a = (np.arctan2(X_, Z_) / 6.283185 * 24 + .5) % 24; i = np.floor(a); L = np.where(i % 2 == 0, 16.5, 12.8); d = np.maximum(6.2 - r, np.minimum(np.minimum(r - 8.4, L - r), (.34 * np.clip(1 - (r - 8.4) / (L - 8.4) * .55, .2, 1) - np.abs(a - i - .5)) * 6.283185 * r / 24)); cy = 99.8 + .10 * (Z_ + 14) + .012 * np.maximum(Z_, 0) ** 2 * 1.4 - .0055 * X_ ** 2
        o.append(sheet(np.stack([X_, cy, low + 21.5 + Z_], -1), METAL, 1.3, u=Z_ * .5, v=d, n=np.broadcast_to(A_([0, .97, .25]), X_.shape + (3,)).copy()))
    return o
def studs(r=3.3, at=(72.5, 6., -33.)):
    """a small white pearl in each ear"""
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 17), np.linspace(-1.5, 1.5, 9)); n_ = np.stack([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)], -1); return [sheet(A_(at) * (e, 1, 1) + r * n_, METAL, 1.3, n=n_) for e in (-1, 1)]
def lid_gap(u, v):
    """> 0 inside the open eye, in mm of the net: paint does not go there"""
    s = u > 0; up = np.where(s, np.interp(u, TU, TAB[2]), np.interp(u, TU, TAB[0])); lo = np.where(s, np.interp(u, TU, TAB[3]), np.interp(u, TU, TAB[1])); k = (up < 900) & (lo < 900); return np.where(k, np.minimum(up - v, v - lo), -9.)
def cross(cu=-34., up=42., down=-82., a=-9.5, b=-63., w=2.2, at=-11.5):
    """paint: two flat strokes of one width with clean ends, up and down through the eye at u = cu, and from beside the nose out to the temple, just under it"""
    def f(u, v): return np.minimum(np.maximum(np.minimum(w - np.abs(u - cu - .02 * (v - at)), np.minimum(up - v, v - down)), np.minimum(w - np.abs(v - at + .03 * (u - cu)), np.minimum(a - u, u - b))), -lid_gap(u, v) - .25)
    return f
def cuts(lines, both=True):
    """lines cut into a face with one stroke each: [(points in front view, x > 0 on their right; half its width; share of the way at which it is widest), ...] -> inside(u, v). Thin at both ends"""
    u, v = GPHI * U, GVV; D = np.full(u.shape, -9.)
    for pts, w, top in lines:
        for e in ((-1, 1) if both else (1,)):
            p = A_(pts, float); ph, q = inv(p[:, 0] * e, p[:, 1]); q = np.stack([ph * U, q], -1); k = np.linspace(0, len(q) - 1, 60); q = np.stack([CubicSpline(np.arange(len(q)), q[:, i])(k) if len(q) > 2 else np.interp(k, np.arange(len(q)), q[:, i]) for i in (0, 1)], -1); m = (np.abs(u - q[:, 0].mean()) < 40) & (np.abs(v - q[:, 1].mean()) < 40); d = np.hypot(u[m][:, None] - q[None, :, 0], v[m][:, None] - q[None, :, 1]); i = d.argmin(1) / 59.
            hw = w * np.where(i < top, i / top, (1 - i) / (1 - top)) ** .6; D[m] = np.maximum(D[m], hw - d.min(1))
    return lambda u_, v_: D
def crop(u, v):
    """where cropped hair grows: forward at the temples, short before the ears, down to the nape"""
    a = np.abs(u); front = 58. + 9. * ss(12, -6, v) + 2.2 * np.sin(v * .9) * ss(-10, 5, v); lowr = -14 - .95 * np.clip(a - 92, 0, 60) + 22 * np.clip((86 - a) / 20, 0, 1) ** 2; return np.minimum(a - front, v - lowr)
LIP_, GROOVE = [(0, -42.5), (12, -42), (20, -40), (25, -45.5), (29.5, -54), (32, -62), (30.5, -70), (0, -73)], [(0, -72), (15, -72), (19, -80), (15, -90), (0, -91.5)]      # half an outline each, front view, mm: between nose and mouth; between mouth and chin
def upper_lip(who, at, p, mid=.75, corner=.50, facing=(0, -1, 0), side=LIP_, lips=None, low=0.):
    """the skin between the nose, the mouth and the two folds is never the brightest of a face: white there is a moustache on a small screen. A function (M, T, F, K, Z, cam) for after act5.put with the same who, at, p: T is held down to mid (3 of 4 steps), and to corner toward the corners of the mouth. side=GROOVE: the same for the hollow under the lower lip, where light looks like a beard. lips: the least light on the lips themselves; their line stays. low: the least light on that skin, so that it is one even shadow"""
    L = A_(side + [(-x, z) for x, z in side[-2:0:-1]], float)
    def go(M, T, F, K, Z, cam):
        s = act5.face(who); h, w = M.shape; ph, v = inv(L[:, 0], L[:, 1]); i = np.interp(ph, GP, np.arange(len(GP))).astype(np.float32); j = np.interp(-v, -GV, np.arange(len(GV))).astype(np.float32); X = cv2.remap(np.asarray(s.S, np.float32), i[None], j[None], cv2.INTER_LINEAR)[0]
        R = rot(p['yaw'], p['pitch'], p['roll']); f_ = A_(facing, float); f_ /= np.linalg.norm(f_); B = np.stack([np.cross(f_, (0, 0, 1)), f_, (0, 0, 1)]); e = A_(at, float) + ((X - PIV) @ R.T + PIV) @ B / 1000 - cam.eye; d = e @ cam.f; fp = cam.mm / 36 * w
        q = np.stack([w / 2 + fp * (e @ cam.r) / d, h / 2 - fp * (e @ cam.u) / d], -1); m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [np.round(q * 16).astype(np.int32)], 255, cv2.LINE_AA, 4); half = np.abs(q[:, 0] - q[0, 0]).max(); m = cv2.GaussianBlur(m, (0, 0), max(half * .03, .6)).astype(np.float32) / 255
        c = mid + (corner - mid) * ss(.22, .95, np.abs(np.arange(w, dtype=np.float32) + .5 - q[0, 0]) / half)[None]; k = (M == act5.SLOT[who] + SKIN) & (m > .004); T[k] = np.maximum(np.minimum(T, 1 - (1 - c) * m), low * m)[k]
        if lips: k = (M == act5.SLOT[who] + LIP) & (T > .18); T[k] = np.maximum(T[k], lips)
    return go
# ------------------------------------------------------------------ somebody whose neck and shoulders are their own
class Person(Face):
    def warp(s, p):
        w = s.w; z0 = p[..., 2].copy(); p = super().warp(p); p[..., 2] += -w.get('nose', 0.) * np.clip(-14 - z0, 0, 30) + w.get('tall', 0.) * np.clip(z0 - 26, 0, 60); p[..., 0] *= 1 + w.get('wide', 0.); z = p[..., 2]; z -= w.get('long', 0.) * ss(-150, -205, z); k = ss(-92, -124, z); p[..., 0] *= 1 + k * (s.w.get('neck', 0.) * ss(-250, -205, z) + s.w.get('shoulders', 0.) * ss(-215, -262, z)); p[..., 1] += k * s.w.get('neckf', 0.) * ss(-250, -205, z) * (p[..., 1] > 0); return p
    def build(s, p):
        S, nr, cv_, line, gz = super().build(p)
        if 'onbody' in s.w: S = np.where((GVV < s.w['onbody'][3])[..., None], A_([0., -30., s.w['onbody'][4]]), S)      # no neck or shoulders of its own: a stub that ends inside the rings
        return S, nr, cv_, line, gz
    def draw(s, w, h, p, cm, coat=True, **k):
        """coat=False: the head on a body of crew5, whose neck stands farther back and has its own rings: onbody = (back, up, scale, the net's row where the skin ends, how far down the stub goes), mm"""
        if coat or 'onbody' not in s.w: return super().draw(w, h, p, cm, coat=coat, **k)
        class C: pass
        b, u, z_ = s.w['onbody'][:3]; d = A_([0., -b, u]); c = C(); c.f, c.r, c.u, c.mm = cm.f, cm.r, cm.u, cm.mm; c.eye = (cm.eye - d) / z_; p = dict(p)
        if p['gaze'] is not None: p['gaze'] = tuple((A_(p['gaze'], float) - d) / z_)
        M, T, F, K, Z = super().draw(w, h, p, c, coat=False, **k); return M, T, F, K, Z * z_
def known(d, like, coat=None):
    D = person(d, like); s = Person(D); act5.FACES[D['name']] = s
    if coat: s.cache['coat0'] = s.cache['coat1'] = coat(s)
    return D
# ------------------------------------------------------------------ the admiral
YEARS = [([(20.5, -37), (26, -45), (31, -55), (33.5, -65)], 1.25, .35), ([(28.5, -75), (31, -82), (31.5, -90)], .80, .4), ([(19.5, -13.5), (28, -18.5), (38, -18), (45.5, -12)], .85, .4), ([(25, -21.5), (34, -25), (43, -22)], .55, .5),
         ([(50.5, 2), (56, 5), (62, 9)], .65, .3), ([(51.5, -2), (57, -2.8), (63, -3)], .65, .3), ([(50, -6), (55, -10), (59, -15)], .65, .3), ([(5.2, 13), (5.8, 18), (6.6, 23)], .5, .5), ([(4.4, -51.5), (5.0, -56)], .36, .5),
         ([(2, -119.5), (18, -118), (33, -112)], .95, .4), ([(1, -130), (20, -128), (36, -121)], .95, .5), ([(4, -139), (22, -137), (38, -131)], .8, .5)]
def _hair(s, p):
    if 'years' not in s.cache: s.cache['years'] = cuts(YEARS)
    return [patch(s, crop, HAIR, 1.6, .95, lambda u, v: u * .9 - .5 * v), patch(s, s.cache['years'], CHAR, .35), patch(s, cross(), MARK, .6)] + ears(.8) + studs() + HAT()
def _coat(s):
    """a dark tunic shut to the chin, and over it, open, the white greatcoat with its boards"""
    o = []; C0 = (0, -25, -230)
    lo = lambda zf, zb: (lambda q: zb + (zf - zb) * (.5 + .5 * np.cos(q)))
    o.append(loft([(x, yf, yb, lo(zf, zb)) for x, yf, yb, zf, zb in ((72, 46, -88, -200, -178), (66, 42, -84, -170, -148), (65, 44, -82, -146, -122), (62, 41, -79, -146, -122), (59, 36, -76, -160, -134))], CLOTH, yc=-20, flip=C0))      # the collar of the tunic
    q = np.radians(np.linspace(-168, 168, 90)); o.append(tube5(np.stack([65.6 * np.sin(q), np.where(np.cos(q) > 0, -20 + 64 * np.cos(q), -20 + 62 * np.cos(q)), lo(-145, -121)(q)], -1), 1.5, METAL))
    # the greatcoat: from one lapel round the back to the other
    R_ = ((84, 62, -98, -172, -128), (104, 78, -114, -162, -136), (142, 90, -122, -160, -148), (192, 88, -118, -172, -166), (226, 82, -110, -198, -194), (242, 80, -106, -244, -240), (250, 82, -108, -312, -308), (254, 86, -110, -395, -395))
    o.append(loft([(x, yf, yb, lo(zf, zb)) for x, yf, yb, zf, zb in finer(R_)], EXTRA, a=(33, 327), yc=-25, rule=1, flip=C0))
    o.append(loft([(x, yf, yb, lo(zf, zb)) for x, yf, yb, zf, zb in ((82, 66, -94, -180, -122), (86, 70, -98, -146, -98), (104, 84, -110, -142, -101), (134, 100, -124, -190, -150), (137, 102, -126, -196, -156))], EXTRA, a=(27, 333), yc=-25, rule=1, tone=1.08, flip=C0))      # its collar, turned over
    Q = [r for r in finer(R_, 160) if 128 < r[0] < 236]                # boards on the shoulders: a piece of the coat itself, two millimetres up, with three white bars and a white edge
    for a0, a1 in ((60, 122), (238, 300)):
        S_ = loft([(x, yf, yb, lo(zf + 2.4, zb + 2.4)) for x, yf, yb, zf, zb in Q], BAND, a=(a0, a1), n=40, yc=-25, flip=C0); o.append(S_); X, n_ = S_[0], S_[1]; g = np.linspace(0, 1, len(Q))[:, None]; h = np.linspace(-1, 1, 40)[None]
        o.append(sheet(X + n_ * .8, METAL, 1., u=h * 20, v=np.minimum(np.minimum(.22 - np.abs(((g - .06) * 8) % 1 - .5), .42 - g), .80 - np.abs(h)), n=n_)); o += [tube5(X[:, k] + n_[:, k] * .5, 1.7, METAL) for k in (0, -1)] + [tube5(X[-1] + n_[-1] * .5, 1.7, METAL)]
    return o
ADMIRAL = dict(name='admiral', epaulettes=0, coat=dict(gap=(4, -4), z0=-180, zf=-120, zb=-112, x0=60, x1=66, y0=62, y1=66, buckle=0), key=(-.34, .80, .50), mm=110, look=0, lower=.03, jaw=.085, cheekw=.055, forehead=0., neck=.30, shoulders=.10, neckf=4.,
 smooth=.70, cav=.38, open=.86, tilt=-.35, hood=1.25, brow=2.0, pupil=2.6, iris=7.4, lash=2.2, lashlow=.35, wing=0., collar=-150, strand=.5, hair=_hair,
 move=[((0, -100, 18, 12), (1.5, 3.5, 0)), ((42, -84, 13, 12), (1.2, 0, 0)), ((46, -19, 13, 10), (3.2, 4.0, 1.0)), ((0, -36, 13, 10), (.7, 1.6, -1.8)), ((0, -13, 8, 9), (0, 2.6, 0)), ((41, -47, 12, 13), (-.6, -4.2, 0)), ((37, -86, 11, 9), (1.5, 1.6, -2.)), ((24, -67, 12, 10), (2.4, .4, 1.6)), ((40, 24, 18, 9), (0, 2.2, -.8))],
 points=dict(b0=(0, 0, -.8), b1=(0, 0, .4), b2=(0, 0, 1.4), b3=(0, 0, 1.6), b4=(0, 0, .4), cup=(0, 0, -1.9), cup0=(0, 0, -1.7), ub1=(0, 0, -1.5), ub2=(0, 0, -.8), li0=(0, -.6, 2.4), li1=(0, -.6, 2.3), li2=(0, -.3, 1.2), ll0=(0, -.8, .8), ll1=(0, -.8, .8)),
 folds=[([(18, 7), (26, 8.6), (36, 8.0), (47, 2.4)], 1.1, .5, 'none', 0), ([(21, -40), (27, -48), (32, -57), (34, -66)], 3.4, .62, 'smile', .3), ([(20, -12.5), (29, -17), (39, -16), (45, -11)], 2.4, .62, 'smile', .2), ([(27, -72), (30.5, -80), (31, -89)], 2.4, .52, 'none', 0), ([(50, 1), (56, 4), (61, 8)], .9, .30, 'none', 0), ([(50, -2), (57, -3), (62, -4)], .9, .28, 'none', 0), ([(49, -5), (55, -9), (59, -14)], .9, .22, 'none', 0),
        ([(5, 11), (5.6, 18), (6.4, 25)], 1.1, .30, 'knit', .5), ([(14, -86), (0, -88.5)], 2.0, .30, 'none', 0)],
 G=grade(SKIN=(1.04, .95, .27), LIP=(.75, 1., .3), BROW=(.9, 1., .1), HAIR=(1.15, .85, .12), CAP=(1.02, 1.0, .16), PEAK=(.8, 1., .2), BAND=(.7, 1., .2), CLOTH=(.75, 1., .12), METAL=(1.4, .8, .1), EXTRA=(.92, 1.0, .16), TOOTH=(1.5, .7, .2)),
 **ramps({SKIN: [0, 1, 8, 9, 10], LIP: [0, 0, 1, 8], BROW: [0, 1, 8, 9], LASH: [0, 0], WHITE: [0, 0, 0, 1, 9, 10], IRIS: [0, 0, 8, 9, 10], HOLE: [0, 0], TOOTH: [8, 9], HAIR: [1, 8, 9, 10], CLOTH: [0, 0, 1, 8], MARK: [13, 13], CAP: [1, 8, 9, 10], PEAK: [0, 0, 1, 8], BAND: [0, 0, 1, 8], METAL: [1, 8, 9, 10], TRIM: [1, 8, 9], CORD: [0, 13], SASH: [0, 1], CHAR: [0, 0], EXTRA: [0, 1, 8, 9, 10], WALL: [0, 1]}, range(24)))
known(ADMIRAL, OLDER, _coat)
STERN = dict(key=(.20, -.84, .50), kp=.86, fill=(-.12, -.60, -.80), fp=.26, amb=.055)

# ------------------------------------------------------------------ the captain
def rings(n=10, top=-137., step=12.6, r=6.6, rx=(50, 57), ry=(47, 54), yc=(-17, -33), lean=12., mat=METAL):
    """a stack of n closed metal rings, from `top` (mm under the pupils) downward. rx, ry, yc: half width, half depth and middle, at the top and at the bottom; lean: how much higher each stands behind"""
    q = np.linspace(-np.pi, np.pi, 145); o = []                       # each is closed at the back, where nobody sees the joint
    for k in range(n):
        a = k / max(n - 1, 1); m = lambda p: p[0] + (p[1] - p[0]) * a; o.append(tube5(np.stack([m(rx) * np.sin(q), m(yc) + m(ry) * np.cos(q), top - step * k + lean * (1 - .5 * a) * (.5 - .5 * np.cos(q))], -1), r, mat, n=17)); z = o[-1]; h = np.abs(z[1][..., 2]); z[2][...] = 1.02 - .80 * h ** 2.2          # dark where one lies on the next
    return o
def skullcap(u, v):
    """hair cut close and straight, like a cap: a level edge high on the forehead, down before the ear, round the nape"""
    a = np.abs(u); x = A_((0, 36, 56, 68, 74, 80, 86, 96, 108, 122, 150, 200), float); E = PchipInterpolator(x, A_((63, 61.5, 55, 36, 12, -8, -12, -14, -30, -44, -52, -54), float)); e = np.clip(a, 0, 200); return (v - E(e)) / np.sqrt(1 + E(e, 1) ** 2)
AGES = [([(20.5, -36), (26, -46), (30.5, -58), (32, -70), (30.5, -79)], 1.15, .4), ([(19.5, -13.5), (28, -19), (38, -18.5), (46, -11)], .9, .4), ([(23, -22), (33, -26.5), (43, -24)], .6, .5), ([(44, -36), (42, -50), (41.5, -64), (43, -76)], .95, .45),
        ([(50.5, 2), (56, 5), (62, 9)], .6, .3), ([(51, -2.5), (57, -3.6), (63, -4)], .6, .3), ([(49.5, -7), (54, -11.5), (57, -17)], .6, .3), ([(4.6, 11), (5.0, 17), (6.2, 24)], .55, .5),
        ([(0, 35.5), (13, 38.5), (29, 38), (41, 34)], .65, .5), ([(0, 44), (15, 46.5), (31, 45.5), (40, 42.5)], .6, .5), ([(0, 52.5), (12, 54), (26, 53)], .5, .5), ([(25, -77), (28, -85), (28, -92)], .7, .4)]
def _hair2(s, p):
    if 'years' not in s.cache: s.cache['years'] = cuts(AGES)
    return [patch(s, skullcap, HAIR, 3.0, .80, lambda u, v: u * .95 - .35 * v), patch(s, s.cache['years'], CHAR, .35)] + ears(.7)
def _coat2(s):
    """rings from the collar to the chin; a long dark coat, narrow in the shoulders, its low collar edged with metal"""
    C0 = (0, -30, -300); lo = lambda zf, zb: (lambda q: zb + (zf - zb) * (.5 + .5 * np.cos(q))); o = rings()
    R_ = ((67, 28, -92, -276, -248), (65.5, 27, -91, -258, -230), (69, 30, -94, -261, -233), (88, 42, -104, -272, -246), (130, 58, -112, -281, -268), (174, 66, -112, -300, -294), (198, 66, -106, -336, -332), (206, 68, -106, -430, -430))
    o.append(loft([(x, yf, yb, lo(zf, zb)) for x, yf, yb, zf, zb in finer(R_)], CLOTH, yc=-32, rule=1, flip=C0)); q = np.radians(np.linspace(-180, 180, 100)); o.append(tube5(np.stack([66 * np.sin(q), -32 + 60 * np.cos(q), lo(-257, -229)(q)], -1), 1.7, METAL)); return o
CAPTAIN = dict(name='captain', onbody=(64., 44., .93, -146., -205.), epaulettes=0, coat=ADMIRAL['coat'], key=(-.45, .70, .55), mm=110, look=-20, lower=.27, jaw=-.055, cheekw=-.035, forehead=1.5, nose=.17, tall=.12, wide=-.055, tone=OLDER['tone'] + [(0, -53, 20, 9, .36), (0, -80.5, 14, 7, .36)], neck=-.20, shoulders=-.2, neckf=-6., long=95.,
 smooth=.68, cav=.36, open=.95, tilt=-.10, hood=1.15, brow=1.8, pupil=2.7, iris=7.5, lash=1.1, lashlow=.2, wing=0., collar=-300, strand=.5, hair=_hair2,
 move=[((0, -100, 16, 12), (-1.2, 3.2, -1.)), ((44, -20, 13, 10), (2.6, 3.4, .6)), ((42, -52, 12, 16), (-2.4, -6.6, 0)), ((0, -36, 13, 10), (.6, 3.2, -3.2)), ((0, -13, 8, 10), (0, 3.2, 0)), ((15, -38, 9, 8), (1.4, .5, -.8)), ((62, 20, 14, 18), (-1.6, -2.8, 0)), ((40, 24, 18, 9), (0, 1.4, .4)), ((0, -67, 26, 10), (.6, .4, 0))],
 points=dict(b0=(0, 0, 2.2), b1=(0, 0, 1.4), b2=(0, 0, .5), b3=(0, 0, -.4), b4=(0, 0, -1.6), cup=(0, -.4, -2.3), cup0=(0, -.4, -1.7), ub1=(0, -.3, -.9), li0=(0, -.5, 2.6), li1=(0, -.5, 2.4), li2=(0, -.2, 1.3), ll0=(0, 0, .5), ll1=(0, 0, .5)),
 folds=[([(18, 7), (26, 8.8), (36, 8.2), (47, 2.4)], 1.1, .5, 'none', 0), ([(21, -39), (27, -48), (31, -60), (32, -72)], 3.4, .58, 'smile', .3), ([(20, -12.5), (29, -17.5), (39, -16.5), (46, -10)], 2.5, .60, 'smile', .2), ([(45, -34), (42.5, -50), (42, -64), (43, -76)], 3.6, .52, 'none', 0), ([(26, -76), (29, -84), (29, -92)], 2.2, .4, 'none', 0),
        ([(0, 35), (14, 38), (30, 37.5)], 1.2, .24, 'brow', .4), ([(0, 44), (15, 46), (31, 45)], 1.2, .24, 'brow', .4), ([(5, 11), (5.4, 18), (6.2, 25)], 1.1, .26, 'knit', .5), ([(50, 1), (56, 4), (61, 8)], .9, .26, 'none', 0), ([(49, -5), (55, -9), (59, -14)], .9, .22, 'none', 0)],
 G=grade(SKIN=(1.02, .95, .28), LIP=(.80, 1., .3), BROW=(.9, 1., .1), HAIR=(1.0, .9, .10), CLOTH=(.8, 1., .12), METAL=(1.06, 1.45, .08), TOOTH=(1.5, .7, .2)),
 **ramps({SKIN: [0, 2, 3, 9, 10], LIP: [0, 1, 2, 3, 3], BROW: [0, 1, 8], LASH: [0, 0], WHITE: [1, 2, 3, 9, 10, 10], IRIS: [0, 0, 1, 2, 8], HOLE: [0, 0], TOOTH: [8, 9], HAIR: [0, 0, 1, 8], CLOTH: [0, 0, 1, 2, 3], METAL: [0, 1, 8, 9, 10], TRIM: [1, 8, 9], CORD: [0, 13], SASH: [0, 1], CHAR: [0, 0], EXTRA: [0, 1, 2], WALL: [0, 1]}, range(24)))
known(CAPTAIN, OLDER, _coat2)
LAMPLIT = {SKIN: [0, 1, 2, 14, 15], LIP: [0, 1, 2, 2, 14]}           # the captain's skin under a lamp (F6): put these rows at act5.SLOT['captain'] + SKIN ... in your table
FAIR = dict(key=(-.45, -.70, .55), kp=.90, fill=(.80, -.55, -.10), fp=.24, amb=.09)
