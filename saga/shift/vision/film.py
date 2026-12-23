"""V1, V2, V3: somebody asleep at the wheel sees another world, and a stranger who puts out her own lamp. P1, P3, V4: her again, at the end, on the derelict: the same hand on a different wall; seven lamps that go by; and the long one of a hello, which gets as far as her.   Look: uv run python saga/shift/render.py strip V1"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / 'host'))
from seer import *
import cv2, sky as SK
from clock import cue, greet, LENS, FACE, PALM
from tools import *
import searcher as SR
A16 = 9 / 16
R_, NR_ = CV.table(); OWN = np.zeros(32, np.int64); OWN[[IRIS, PUPIL, GLASS, FARLAMP]] = 1
def ramp(m, *r): R_[m, :len(r)] = r; NR_[m] = len(r)
ramp(RIB, 0, 1, 2, 3, 8, 9); ramp(HSKIN, 0, 4, 5, 6, 7); ramp(HNAIL, 0, 4, 6, 7); ramp(HLINE, 0, 4); ramp(SLEEVE, 0, 1, 2, 3)
MOON = light(0, (-.62, .55, .42), .85, -1)
def kept(s, p, r=1.3, gate=(-2., 2.), soft=.02, but=-9): return light(1, (0, -.70, .535 - .02 * (1 - s)), p * s, 15, r, skip=17, near=.24, gate=gate, soft=soft, but=but)
def row(cam, k=1., p=(0., 0.), q=(0., 0.), kx=None):
    """the camera's numbers, with the picture made k times smaller (kx times across) about a point: what stood at q now stands at p (widths of the frame from its middle, up +)"""
    F = cam.mm / 36; kx = kx or k; f = cam.f * F + cam.r * (q[0] - kx * p[0]) + cam.u * (q[1] - k * p[1]); return np.concatenate([cam.eye, f / F, cam.r * kx / k, cam.u, [F / k]])
def put(C, p, W, H):
    v = np.array(p, float) - C[:3]; M = np.stack([C[3:6] * C[12], C[6:9], C[9:12]], 1); a = np.linalg.solve(M, v); return W / 2 + W * a[1] / a[0], H / 2 - W * a[2] / a[0]
def shot(C, P, lights, W, H, ss=2, amb=.05, sky=None, eyes=0., white=.35, pitch=7., gap=.10, glow=0., shaft=None, B=None, HP=None, disc=None, far=6000., after=None, late=None, box=((-.8, -1.05, -.05), (.8, .75, 1.6), .016), quick=True):
    """box: a corner, the other corner, a cell: everything but the ground stands inside it"""
    w, h = W * ss, H * ss; eps = .5 / C[12] / w; B = np.zeros((2, NB)) if B is None else B; HP = np.zeros(HN + 9) if HP is None else HP; D = (0., 0., 1e9, 1e9) if disc is None else (disc[0] * w - .5, disc[1] * h - .5, disc[2] * w, (disc[3] if len(disc) > 3 else disc[2]) * w)
    g = np.array([*box[0], box[2]], float); n = [int(math.ceil((b - a) / box[2])) for a, b in zip(box[0], box[1])]; Q = tables(); G = fill(g, *n, P, B, Q, HP)
    M, T, F, K, Z = trace(w, h, C, P, B, Q, HP, np.array(lights, np.float64), far, amb, eps, *D, G, g, quick)
    s = dict(az=12, alt=8, r=16, tilt=-14, sun=(-.62, .52, .30), haze=.80, baz=37, lean=.42, stars=1., rails=1., rim=0.); s.update(sky or {})
    SK.sky(M, T, F, K, Z, C if s.get('cam') is None else s['cam'], np.array([s['az'], s['alt'], s['r'], s['tilt'], *s['sun'], s['haze'], s['baz'], s['lean'], 0., w * C[12], s['stars'], s['rails'], s['rim'] * w / 1920], np.float64))
    if eyes:
        for m, v in ((IRIS, 1.), (EYE, white)): T[M == m] = np.maximum(T[M == m], eyes * v)
    if after: after(M, T, F, K, Z, w, h)
    img = burin.engrave(M, T, F, K, R_, NR_, OWN, pitch * ss * W / 1920, gap, LIN)
    if shaft:
        a = np.array(shaft['to'], float) - np.array(shaft['src'], float); a /= np.linalg.norm(a); burin.shaft(img, Z, C, np.array(shaft['src'], float), a, math.tan(math.radians(shaft.get('half', 2.2))), shaft.get('k', .35), shaft.get('n', 22), LIN, 10)
    if glow:
        g = np.where((M == GLASS)[..., None], LIN[15], 0).astype(np.float32); q = 4 * ss; g = cv2.resize(g, (w // q, h // q), interpolation=cv2.INTER_AREA); b = sum(cv2.GaussianBlur(g, (0, 0), max(r * W / 1920 * ss / q, .3)) * k for r, k in ((10, .5), (40, .5), (130, .5))); img += cv2.resize(b, (w, h)) * glow
    if late: late(img, Z, w, h)
    if disc is not None and disc[2] < 1.:
        jj, ii = np.mgrid[:h, :w].astype(np.float32); r = np.hypot((ii - D[0]) / D[2], (jj - D[1]) / D[3]); a = np.clip((1 - r) * min(D[2], D[3]) + .5, 0, 1)[..., None]; img = img * a + LIN[0] * (1 - a)
    return burin.down(img, ss)
def SS(W): return 2 if W >= 640 else 1
def lung(t, k=1.): return k * math.sin(2 * math.pi * t / 3.4)
def cen(p): return p[0] - .5, (.5 - p[1]) * A16                                                # a point of the frame (fractions) -> widths from the middle, up +

# ------------------------------------------------------------------ V1
# T3 ends on a lens with the rings of the tunnel in it (cab/film.py, well()): the half axes of what is lit there, how small our picture is made to lie on it, and where in the row we are, so that ring falls on ring
LAST = dict(at=(.580, .420), r=(.0767, .0855), k=(5.35, 4.80), y=-20.096, near=6.096, n=6)
NR = 17; _tt = np.linspace(0, 8, 1921); _v = np.interp(_tt, (0, .6, 1.3, 3.3, 5., 6.5, 8.), (.6, 1.8, 2.5, 2.5, 2.1, 1.4, .9)); _v = np.convolve(np.pad(_v, 60, 'edge'), np.ones(121) / 121, 'valid'); _y = np.concatenate([[0], np.cumsum((_v[1:] + _v[:-1]) / 2) / 240]); V1END = -4.7; _y *= (V1END - LAST['y']) / _y[-1]
def V1(t, W, H):
    y = LAST['y'] + float(np.interp(t, _tt, _y)); z = mix(ZC, .74, sm(1.3, 6.4, t)); vp = (.515, .555); x = mix(0, .22, sm(2.4, 7.5, t))                    # we come down, and in
    e = sm(.08, 1.6, t); rx, ry = (r * (.80 / r) ** e for r in LAST['r']); g = sm(.3, 1.9, t); at = (mix(LAST['at'][0], vp[0], g), mix(LAST['at'][1], vp[1], g)); kx, ky = (k ** (1 - sm(.08, 1.55, t)) for k in LAST['k']); C = row(Cam((x, y, z), (x, y + 1, z), 21), ky, cen(at), kx=kx); B = rib_rows(NR)
    for k in range(NR):
        i = round((B[k, RY] - LAST['y'] - LAST['near']) / 3.1) + LAST['n']; j0 = math.sin(i * 127.1 + 3 * 311.7) * 43758.5453; B[k, RJ] = (j0 - math.floor(j0)) * 2 * math.pi; B[k, RFLAT] = (1 - sm(.15, 1.25, t)) * (1 if i in (4, 6, 8) else -1)
        B[k, RM] = min(max((t - 1.42 - .13 * max(B[k, RY] - y - 3, 0) / 3.1) / 1.40, 0), 1)                                                                    # ring after ring stands up, away from us
    d = sm(2.8, 4.4, t); lamp = sm(1.1, 1.5, t); P = pose(yaw=184, open=.3, nrib=NR, camy=y, dusk=d, land=2, shut=lamp, sand=t - 1.05, gnd=.80)
    return shot(C, P, [light(0, (-.62, .55, .42), 1.25, -1), light(0, (-.35, -.8, .5), .75, -1), kept(lamp, 1.7, 1.6)], W, H, SS(W), sky=dict(haze=1.05 * d, stars=sm(2.7, 4.6, t), rails=d, baz=37 if d > 0 else 200, sun=(-.62 * d, .52 * d, .30 * d)), glow=.5 * lamp, B=B, disc=(*at, rx, ry), box=((-4.4, y - .5, -1.75), (4.4, 18.8, 7.8), .11))

# ------------------------------------------------------------------ V2
LAMP = np.array([0., -.70, .42]); UP = .245                                                    # where her lamp stands; how high the middle of its hood is when it is up
GRIP = CL.shape((22.8, 11.3, .5, -9.1), ((11.8, 54.7, 21.9), (10.1, 51.4, 20.5), (12.7, 40.5, 18.5), (31.2, 9.4, 4.)), (47, 41, 47, 5, -6)); GAT, GF, GN = np.array([.0044, .0306, .2122]), np.array([-.0846, -.8046, -.5878]), np.array([.0002, .5899, -.8075])
OPEN = CL.shape((24, 9, -5, -20), ((-8, 26, 12), (-10, 24, 12), (-8, 24, 12), (-4, 24, 14)), (58, 20, 40, 2, 4))
def arm(at, f, n, sh, shoulder=(-.235, -.03, .80)):
    """her right arm: the hand where it is put, the sleeve from the shoulder to it"""
    S = np.array(shoulder); W = np.array(at); d = W - S; D = np.linalg.norm(d); u = d / D; l = .315; h = math.sqrt(max(l * l - D * D / 4, .0004)); p = np.array([-.55, .1, -1.]); p -= u * (p @ u); p /= np.linalg.norm(p); E = S + d / 2 + p * h
    q = (E - W) / np.linalg.norm(E - W); H = np.zeros(HN + 9); H[:HN] = CL.pose(at=W, f=f, n=n, shape=sh, scale=1.12, thick=.92, fore=q, forelen=.16); H[HN:] = [*S, *E, *(W + q * .085)]; return H
def on_hood(s, let=0., away=0.):
    """her hand on the hood. s: 1 up .. 0 shut; let: 0 gripping .. 1 open; away: how far it still has to come"""
    top = LAMP + [0, 0, UP - .150 * (1 - s)]; return arm(top + GAT + np.array([-.02, .10, .085]) * away, GF + np.array([0, 0, .5]) * away, GN, CL.blend(GRIP, OPEN, let))
KNEE = (np.array([-.20, -.30, .600]), np.array([.12, -1, -.18]), np.array([0, -.1, -1.]), CL.blend(CL.RELAXED, CL.FLAT, .35))
BSRC = np.array([-75., -43., 14.])                                                               # what her eyes are turned to: from here it is screen left and a little up, where the thing hangs in the picture
def medium(): a = math.radians(20); return Cam((2.9 * math.sin(a), -2.9 * math.cos(a), 1.0), (-.10, -.30, .87), 47)
def way(C, p): d = C[3:6] * C[12] + C[6:9] * (p[0] - .5) + C[9:12] * (.5 - p[1]) * A16; return d / np.linalg.norm(d)     # a point of the frame (fractions) -> the way it lies in the world
_ts = np.linspace(0, 6, 1441)
def glide(*ks):
    """a value that never stops: straight from key to key, the corners taken off"""
    v = np.interp(_ts, [k[0] for k in ks], [k[1] for k in ks]); n = 144; v = np.convolve(np.pad(v, n, 'reflect', reflect_type='odd'), np.hanning(2 * n + 1) / np.hanning(2 * n + 1).sum(), 'valid'); return lambda t: float(np.interp(t, _ts, v))
AWAY = glide((0, .124), (6, .196)); UPPER = glide((0, 44), (1.0, 37), (1.5, 31), (2.4, 20), (4.5, 7.5), (6, 2.5)); LOWER = glide((0, 104), (1.0, 98), (1.5, 88), (2.4, 68), (4.5, 46), (6, 34)); LAND = .47
def searcher(t, C, W, H, near):
    """the searcher, where it hangs in the medium shot, and its fan; for the near shot the same thing in the world, seen by the other camera. -> after, late: what it does to the sand, and what is drawn"""
    x = AWAY(t) - .20 * max(1 - t / .85, 0) ** 2.2; y = .195; r = .0205; on = sm(.62, .84, t); CM = row(medium()); a1, a0 = math.radians(UPPER(t)), math.radians(LOWER(t)); S = way(CM, (x, y)) * 400; e = [way(CM, (x + .3 * math.cos(a), y + .3 * math.sin(a) / A16)) * 400 for a in (a0, a1)]
    g = way(CM, (.5, LAND)); G = CM[:3] - g * CM[2] / g[2]; land = put(C, G, 1, A16)[1] / A16
    if near:                                                                                       # it is just out of the frame, over the left corner: the same lines, from a little further up
        X, Y = put(C, C[:3] + S, 1, A16); q = [put(C, C[:3] + v, 1, A16) for v in e]; X2, Y2 = X - .07, Y - .085; to = lambda u, v: (X + (u - X) * 4, Y + (v - Y) * 4) if v - Y < .05 * (u - X) else (X + (u - X) * (land * A16 - Y) / (v - Y), land * A16)
        a0, a1 = (math.atan2(v - Y2, u - X2) for u, v in (to(*k) for k in q)); X, Y = X2, Y2 / A16
    else: X, Y = x, y
    far_ = lambda a: X + (land - Y) * A16 / math.tan(a) if a > .12 else 3.; l, m = (min(far_(a), 3.) for a in (a0, a1)); y1 = mix(Y, land, on)
    def after(M, T, F, K, Z, w, h):
        if on > .9: SR.pool(M, T, K, GROUND, (l + m) / 2 * w, land * h, max((m - l) / 2, .01) * w * 1.04, .0125 * w, sm(.9, 1., on))
    def late(img, Z, w, h): SR.draw(img, Z.astype(np.float64), 9., X * w, Y * h, r * w, 0. if near else 1., a0, a1, 8, .62 if on > 0 else 0., y1 * h, LIN)
    return dict(after=after, late=late)
def V2(t, W, H):
    t2 = two(t); near = 2.4 <= t < 4.5; s = keys(t2, (2.85, 1.), (4.0, 0.)); a = math.radians(24)
    if near: cam = Cam(LAMP + [1.28 * math.sin(a), -1.28 * math.cos(a), .46], LAMP + [-.02, 0, .245], 40)
    else: cam = medium()
    C = row(cam); yaw = keys(t2, (1.35, 182), (1.9, 208)); lit = 1. if s > .004 else 0.
    if near: HP = on_hood(s, keys(t2, (2.45, 1.), (2.7, 0.)), keys(t2, (2.3, 1.), (2.62, 0.)))
    elif t < 2.4: k = sm(1.95, 2.6, t2); A = on_hood(1, 1., 1.); at = mix(KNEE[0], A[:3], k) + [0, 0, .10 * math.sin(math.pi * k)]; HP = arm(at, mix(KNEE[1], GF + [0, 0, .5], k), mix(KNEE[2], GN, k), CL.blend(KNEE[3], OPEN, k))
    else: HP = on_hood(0.)
    P = pose(yaw=yaw, byaw=keys(t2, (1.5, 180), (2.15, 186)), breath=lung(t2, .8), open=-.2 if t > 2.4 else keys(t2, (.8, .42), (1.0, .60)) * blink(t2, 1.34, .05, .05, .10), near=1, shut=s, land=1, gnd=.74); aim(P, BSRC if t2 >= 1.12 else np.array(keys(t2, (1.0, (0., -.7, .75)), (1.17, (-.75, -.80, 1.0)))))                         # from her lamp to where the beam comes from
    hi = math.sin(math.radians(np.interp(s, (0, .1, .2, .3, .45, .6, .75, .88, 1), (-53, -48, -40, -26, -8, 10, 28, 45, 66))))   # the edge of the hood cuts the light off from above: brim, face, breast, lap, stone, and at last a line at its foot
    L = [MOON, light(0, (-.55, .1, .75), .30, -1), kept(lit, 1.25 + 3.5 * sm(.30, .08, s), 2.6, gate=(-1.1, hi if s < .99 else 2.), soft=.04, but=GROUND)] + ([light(1, (-.16, -1.10, .52), 2.1 * min(s / .5, 1) ** .7, 15, .5, but=-HSKIN)] if near else [])
    return shot(C, P, L, W, H, SS(W), sky=dict(haze=.72), glow=.45 * s, HP=HP, **searcher(t, C, W, H, near))

# ------------------------------------------------------------------ V3
def brim(at, wide, th, left, gone=-9.):
    """the beam's light on the upper edge of the hat's brim: a line that swells round `at` (fraction of W) and leaves a little of itself. th, left: thickness there and afterwards, in 1/1280 of W. gone: left of this it is out"""
    def f(M, T, F, K, Z, w, h):
        hat_ = (M == HAT) | (M == BAND); top = hat_[0]; j0 = hat_.argmax(0); x = (np.arange(w) + .5) / w; n = (th * np.exp(-((x - at) / wide) ** 2) + left * np.clip((at - x) / .1, 0, 1)) * w / 1280 * np.clip((x - gone) / .16, 0, 1)
        jj = np.arange(h)[:, None]; on = hat_ & (jj >= j0) & (jj < j0 + n) & ~top; T[on] = 1.; K[on] = 10
    return f
def V3(t, W, H):
    t2 = two(t); a = math.radians(14); eye = np.array([1.02 * math.sin(a), -1.02 * math.cos(a), .93]); cam = Cam(eye, (0, 0, 1.10), 62)
    P = pose(yaw=keys(t2, (3.2, 178), (3.7, 171)), open=keys(t2, (1.4, -.15), (1.65, .55), (3.1, .55), (3.3, .72)), shut=0, land=0, pitch=6, breath=lung(t2, .5)); us = tuple(eye); beam = (30., 20., 6.); down = (.15, -.7, .8)
    aim(P, np.array(keys(t2, (2.4, beam), (2.55, down), (3.0, down), (3.17, us))))
    F = pose(yaw=171, pitch=6); C0 = row(cam); x, y = put(C0, eye_at(F, 1), W, H); C = row(cam, 1., cen(LENS), (x / W - .5, (.5 * H - y) / W)); up = 2.6 * t; a1, a0 = math.radians(-1.3 - up), math.radians(9.3 - up); tail = mix(-.60, 1.30, sm(1.1, 2.85, t))
    # it swings at 2.6 degrees a second and no more: with lines 1.4 degrees apart that is two of them a second past any point, and three would flash
    # the same fan as in V2, going by: from the left, out of the frame, widening to the right. Then it goes off to the right and up, the lowest line first, and there is no light at all
    def over(img, Z, w, h):
        if t < 2.55: SR.leaving(img, Z.astype(np.float64), 9., -.20 * w, .37 * h, a0, a1, 8, .62 * (1 - .35 * sm(1.3, 2.4, t)), tail * w, .045 * w, .30 * w, LIN)
    return shot(C, P, [light(0, (-.62, .55, .42), .25, -1)], W, H, SS(W), sky=dict(haze=.5), eyes=.95, late=over, box=((-.62, -.45, .35), (.62, .75, 1.60), .012), after=brim(mix(-.05, 1.12, sm(-.2, 1.7, t)), .17, 9., 2.4, tail - .10))

# ------------------------------------------------------------------ P1: the frame of D6, on her world
def at_depth(C, p, y): d = way(C, p); return C[:3] + d * (y - C[1]) / d[1]                          # the point of the plane y that is seen at a point of the frame
def left_arm(kw, E, S):
    """her left arm: the hand as it is laid, the sleeve from the shoulder S by the elbow E"""
    W = np.asarray(kw['at'], float); q = np.asarray(E, float) - W; q /= np.linalg.norm(q); H = np.zeros(HN + 9); H[:HN] = CL.pose(**kw, right=False, fore=q, forelen=.16); H[HN:] = [*S, *E, *(W + q * .085)]; return H
FAR1, WIDE1, FZ = 5.0, .648, 1.095                                                              # how far off the camera is, how wide the frame is at her face, how high the middle of her face is
def one_rib(x, y, thick, seed, z=1.1, high=1., side=-1, on=None, n=None):
    """a single rib of the nave: x, y where its middle is at height z. side: -1 its left leg (it leans right as it goes up), 1 its right. high: how long its joints are. on, n: a point its skin has to go through, and the way into it there"""
    B = rib_rows(2); B[1, RY] = -300; b = B[0]; b[[RY, RSEED, RTH, RSX, RSZ, RBS, RBU]] = y, seed, thick, 1., high, 0, 1; a = math.asin((z / high + .1) / 8.3267); b[RDX] = x - side * (3 - 8.3267 * (1 - math.cos(a)))
    if on is not None:
        for _ in range(30): d = rib(*on, b, tables())[0]; b[RDX] -= n[0] * d * .9; b[RY] -= n[1] * d * .9
    return B
def into(c, b):
    """which way is into the rib at a point of its skin"""
    e = .004; g = np.array([rib(*(c + e * v), b, tables())[0] - rib(*(c - e * v), b, tables())[0] for v in np.eye(3)]); return -g / np.linalg.norm(g)
def comb(C, P, M, F, Z, w, h):
    """the lines of her cloak, near: ruled the other way over the round of the shoulder (height less reach, not height and reach), so that they run over it and never close in rings"""
    j, i = np.nonzero(M == CLOAK); sx, sy = (i + .5 - w / 2) / w, (h / 2 - j - .5) / w; d = C[3:6] * C[12] + sx[:, None] * C[6:9] + sy[:, None] * C[9:12]; p = C[:3] + d * (Z[j, i] / np.linalg.norm(d, axis=1))[:, None]
    x, y = p[:, 0] - P[17], p[:, 1] - P[18]; F[j, i] = p[:, 2] * 46 + .7 * np.sin(np.arctan2(x, y) * 9) - np.hypot(x, y) * 30
def P1(t, W, H):
    t2 = two(t); C = row(Cam((0, -FAR1, FZ), (0, 0, FZ), 36 * FAR1 / WIDE1), 1., cen(FACE)); c = at_depth(C, (PALM[0] - .012, PALM[1] + .028), -.35); sc = .87
    B = one_rib(c[0] + .08, c[1] + .22, .72, -.448, c[2], .754, -1, c, np.array([.42, .907, 0.])); n = into(c, B[0])
    _, f, n = CL.frame((.145, 0, 1), n, False); kw = dict(at=c - f * .056 * sc - n * CL.PRESS * sc, f=f, n=n, shape=CL.FLAT, scale=sc, thick=1.16); HP = left_arm(kw, kw['at'] + .30 * np.array([.46, -.30, -.83]), (.30, -.40, .55))
    P = pose(yaw=keys(t2, (.28, 150.6), (.46, 149.6)), pitch=keys(t2, (.28, 4.6), (.46, 3.8)), byaw=170, open=keys(t2, (.28, .54), (.42, .70)), brow=.35, lips=.3, near=1, nrib=1, land=0, shut=0, lx=9., camy=-FAR1); aim(P, C[:3])
    def touch(M, T, F, K, Z, w, h):
        """where the hand lies on the rib its shadow is black, close to it, and on the side away from the lamp"""
        comb(C, P, M, F, Z, w, h); k = ((M == HSKIN) | (M == HNAIL) | (M == HLINE)).astype(np.float32); q = max(w // 960, 1); k = cv2.resize(k, (w // q, h // q), interpolation=cv2.INTER_AREA); n = 7; a = k * 0
        for i in range(n): a = np.maximum(a, cv2.warpAffine(k, np.float32([[1, 0, (.004 * i / (n - 1) - .001) * w / q], [0, 1, -.0085 * w / q * i / (n - 1)]]), (w // q, h // q)))
        a = cv2.resize(cv2.GaussianBlur(a, (0, 0), .0022 * w / q), (w, h)); k = M == RIB; T[k] *= 1 - np.clip(a[k] * 1.5 - .15, 0, 1); T[M == SLEEVE] *= .62
    at = (.10, -.86, .66); L = [MOON, light(1, at, 2.75, 15, .62, skip=SLEEVE, but=100 + HSKIN), light(1, at, 3.5, -1, .62, skip=SLEEVE, but=-HSKIN)]                # the hand has the most of it, and in her own green: it is what is the same
    return shot(C, P, L, W, H, SS(W), sky=dict(haze=.62, az=200, rails=0., cam=row(Cam((0, 0, 0), (0, 1, .16), 40))), eyes=.9, after=touch, HP=HP, B=B, box=((-.70, -.95, .60), (.80, .50, 1.55), .012))
P1.on = 2

# ------------------------------------------------------------------ V4: the end of the word
def V4(t, W, H, yaw=None, src=(3.2, -2.2, .3), pw=1., cone=(.6, 2.4), to=(.04, -.08, 1.06), near=(1.5, -3.7, .4), fill=.53, brow=None, lips=None, op=None, pitch=None, rim=(2.7, 1.6, 1.0), rw=2.0, gaze=(2.7, -3., .45)):
    t2 = two(t); D = 1.6; look = np.array([0, 0, 1.095]); eye = look + D * np.array([0, -1, -.03]); C = row(Cam(eye, look, 36 * D / .66), 1., cen((.345, .47)))
    n, f = cue('long_lands'), cue('eyes_find'); lit = greet(t - n + 1.045); s, s2, s3 = (np.array(v, float) for v in (src, near, rim)); q = lambda v, *k: keys(t2, *k) if v is None else v
    P = pose(yaw=q(yaw, (f + .07, 161), (f + .32, 153)), byaw=165, pitch=q(pitch, (f + .07, 6), (f + .32, 2)), open=q(op, (n + .02, .80), (n + .10, .66), (f - .02, .70), (f + .11, 1.12)), brow=q(brow, (f, .5), (f + .17, 1.)), lips=q(lips, (f + .03, .25), (f + .22, 1.)), shut=0, land=0, lx=9., nrib=0)
    G = np.array(keys(t2, (f - .06, (.35, -1.2, .80)), (f + .05, tuple(s if gaze is None else gaze)))); aim(P, G)
    def small(M, T, F, K, Z, w, h):
        """the light is small: it does not get as far as the band of her hat, and on her hair it is a few lines"""
        comb(C, P, M, F, Z, w, h); k = (M == CLOAK) & (K == 15) & (T < .92); T[k] = np.minimum(T[k], .74); K[k] = -1; k = M == BAND; T[k] = np.minimum(T[k], .38); K[k] = -1; k = (M == HAIR) & (K == 15); T[k] = np.minimum(T[k] * .8, .84)
        jj, ii = np.mgrid[:h, :w].astype(np.float32); k = (M == HAT) & (ii < .56 * w); T[k] = np.minimum(T[k], .38); K[k] = -1
        if lit > .5:                                                                                 # and it is in both her eyes
            for k in (0, 1): c = eye_at(P, k); d = G - c; x, y = put(C, c + .0214 * d / np.linalg.norm(d) + np.array([-.0026, 0, .0022]), w, h); k = ((ii - x) ** 2 + (jj - y) ** 2 < (.0031 * w) ** 2) & ((M == IRIS) | (M == PUPIL)); M[k] = GLASS; T[k] = 1.
    L = [light(0, (-.62, .55, .42), .35, -1), light(1, s2, fill * lit, -1, 40., aim=tuple(look + [0, 0, .02] - s2), cone=(2.2, 3.5), but=HAT), light(1, s, pw * lit, 15, 40., aim=tuple(np.array(to) - s), cone=cone, but=HAIR), light(1, s, 1.15 * lit, 15, 40., aim=tuple(np.array([.25, -.12, 1.195]) - s), cone=(.7, 1.1), but=SKIN), light(1, s3, rw * lit, 15, 40., aim=tuple(np.array([.1, 0, .85]) - s3), cone=(5.2, 6.2), but=-HAT)]
    return shot(C, P, L, W, H, SS(W), sky=dict(haze=.42, az=200, rails=0., cam=row(Cam((0, 0, 0), (0, 1, .14), 38))), eyes=.85, white=.55, after=small, box=((-.62, -.55, .35), (.62, .75, 1.60), .012))

# ------------------------------------------------------------------ P3: the frame of H7, on her world
#   H7 when its row has stopped: seven lights .1127 W apart, the first at .286; the two tanks at (.4724, .9185) and (.5224, .9185), .042 W across
ROW0, GAP7, ROWY, TANKS = .286, .1127, .315, (.4974, .9185)
FAR7, MM7, EYE7, PXM = 14.6, 70., .60, 70. / 36 / 14.6                                          # their camera: how far off they are, its lens, how high it is; PXM: one metre there, in widths of the frame
BEAT, TURN7 = 12 / 24, 24.                                                                                   # a step (sound/mind.py counts the same); how far they are turned to our side as they go by, so that a front can be seen
def seven(t):
    """where they are and what they do -> poses for the seven, and how far the one has turned (0..1)"""
    import seven as S7, army
    st, tn = cue('row_stops'), cue('one_turns'); t2 = two(t); v = S7.STRIDE / 2 / BEAT; a = min(t - st, 0.); b = min(t2 - st, 0.) / BEAT; go = sm(0, .8, -b); u = sm(tn - .04, tn + .10, t2); bob = .026 * abs(math.sin(math.pi * b)) if b < -1 else 0.; Q = []
    step = (b + 1) / 2 - .25 if b < -1 else b / 4                                                # a heel comes down on every beat before the last; on the last the feet are together
    for k in range(7):
        me = u if k == 2 else 0.; y = TURN7 + (64. - TURN7) * me; x = (ROW0 + GAP7 * k - .5) / PXM + v * a - S7.LY * math.cos(math.radians(TURN7)); Q.append(army.one(at=(x, 0, bob), yaw=-90 - y, step=step, walk=go, turn=-24. * me, nod=-11 * me))
    return Q, u
def behind(t, w, h, W, ss):
    """the sky, the sand and the seven, and the rib that hides her from them, as a picture w x h -> img, Z"""
    import seven as S7
    cam = Cam((0, -FAR7, EYE7), (0, 0, EYE7), MM7); yh = ROWY + (S7.LZ - EYE7) * PXM / A16; C = row(cam, 1., cen((.5, yh))); Q, u = seven(t); L = S7.lamps(Q); O = np.array([[*put(C, l, w, h), 1. + (.5 * u if k == 2 else 0.)] for k, l in enumerate(L)])
    M = np.full((h, w), -1, np.int16); T = np.zeros((h, w), np.float32); F = T.copy(); K = np.full((h, w), -1, np.int8); Z = np.full((h, w), 1e9, np.float32); S7.sand(M, T, F, K, Z, C, np.array([q[:2] for q in Q]), L, .80, 1.0, .24, np.array([0., -FAR7 + 1.4]), GROUND)
    C2 = row(Cam((0, -FAR7, EYE7), (0, 0, EYE7), 26), 1., cen((.5, yh))); sk = lambda v, A: SK.sky(*A, C2, np.array([180., 8, 16, -14, -.62, .52, .30, .60, 180., .42, 0., w * C2[12], v, 0., 0.], np.float64)); A = [a.copy() for a in (M, T, F, K, Z)]; sk(.22, A); sk(0., (M, T, F, K, Z)); n = int(.15 * h)
    for a, b in zip((M, T, F, K, Z), A): a[:n] = b[:n]                                               # stars only above their heads: beside a helmet one is a nose
    S7.air(M, T, K, O, .025 * w, 1.0, 0, (S7.LR * PXM + .0036) * w)
    p = 7. * ss * W / 1920; img = burin.engrave(M, T, F, K, R_, NR_, OWN, p, .10, LIN); img, Z = S7.over(img, Z, S7.layer(C, w // ss, h // ss, Q, ss=ss))
    M[:] = -1; S7.fallen(M, T, F, K, Z, -.15, .530 * A16 + .15, 6.25, .15, .47, .135, O, 1.2, .034, 3.); b = burin.engrave(M, T, F, K, R_, NR_, OWN, p, .10, LIN); k = M >= 0; img[k] = b[k]; return img, Z
def P3(t, W, H):
    t2 = two(t); st, tn = cue('row_stops'), cue('one_turns'); P = pose(yaw=180, pitch=6, open=keys(t2, (0, .86), (tn + .06, .86), (tn + .20, .30)), shut=0, land=0, lx=9., nrib=0)
    cam = Cam((0, -1.20, 1.126), (0, 0, 1.126), 35); C0 = row(cam); e = np.mean([put(C0, eye_at(P, k), 1., A16) for k in (0, 1)], 0); C = row(cam, 1., cen(TANKS), (e[0] - .5, .5 * A16 - e[1])); xs = keys(t2, (.2, -1.6), (st, .9), (tn + .02, .9), (tn + .12, 0.)); aim(P, (xs, -2.6, 1.10))
    def edge(M, T, F, K, Z, w, h):
        """the lamps behind her, on the edge of her hat and her shoulders: one thin line, so that black stands off from black"""
        on = (M >= 0).astype(np.uint8); on = np.pad(on, ((0, 4), (4, 4)), 'edge'); d = cv2.distanceTransform(on, cv2.DIST_L2, 5)[:h, 4:-4]; k = (d > 0) & (d < 2.2 * w / 1280); T[k] = 1.; K[k] = 3
    def late(img, Z, w, h): b, Zb = behind(t, w, h, W, w // W); k = Z > 1e8; img[k] = b[k]
    return shot(C, P, [light(0, (-.8, .2, .35), .3, -1)], W, H, SS(W), eyes=.95, white=.82, after=edge, late=late, box=((-.7, -.6, .55), (.75, .75, 1.75), .014), sky=dict(stars=0.))

if __name__ == '__main__':
    if sys.argv[1:] == ['bake']: [f(t, 64, 36) for f in (V1, V2, V3) for t in (0., 3., 5.)]; [f(t, 128, 72) for f in (P1, P3, V4) for t in (.5, 1.)]; print('vision: nothing is kept on disk but the compiled code; that is ready')
