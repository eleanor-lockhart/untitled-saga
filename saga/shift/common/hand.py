"""One human hand, jointed, as a distance field. Metres. Bare or wrapped, left or right.

    P = pose(at, f, n, shape=FLAT, right=True, wrap=0, ...)   a vector of N numbers: everything that moves
    d, m = hand(x, y, z, P)                                    inside numba. m: SKIN NAIL CLOTH CREASE TOUCH = 0 1 2 3 4 (add your own offset)
    hand_phase(x, y, z, nx, ny, nz, m, P)                      which engraved line: across a finger, round it, across the palm. m is 0..4 here too

at: the wrist. f: where the fingers point. n: which way the PALM looks. Three vectors of the world; n is squared up against f for you.
shape: how the fingers are. FLAT RELAXED GRIP RING PINCH KEY THUMB POINT FIST, or blend(a, b, u), or bar(radius) for a grip on anything round.
fore: the way from the wrist to the elbow (default -f). wrap: 1 dark cloth on palm, wrist and first joints, fingertips bare. thick: 1.15 for an older, heavier hand.
bare: how far down each finger the cloth goes, as a share of the usual: (1, .5, 1, 1, 1) leaves more of the second one bare.
press: a flat thing the hand is pressed on, this many metres in front of the wrist along n (FLAT wants PRESS): flesh stops there and is m = TOUCH.
where(P, finger, k) -> a point of the world: joint k of finger 0..4 (4 is the thumb), k = 3 the tip, k = 'pad' the pad.   reach(...) bends one finger to a point.
WARM, COLD: registers dark to light for each m, by an orange or yellow light and by a white one. F is never in them.

Inside, the hand is a right one in its own axes: x toward the thumb, y toward the fingertips, z out of the palm. A left one is its mirror image.
Do not put cache=True on a function of yours that calls hand(): numba would not notice when this file improves."""
import sys, math, pathlib
ROOT = next(q for q in [*pathlib.Path(__file__).resolve().parents, pathlib.Path('/home/eleanor/untitled-saga')] if (q / 'saga/burin.py').exists())
if str(ROOT / 'saga') not in sys.path: sys.path.insert(0, str(ROOT / 'saga'))
import numpy as np
from numba import njit
from burin import ln, clamp, smin, smax, ell, cap
SKIN, NAIL, CLOTH, CREASE, TOUCH = range(5)
WARM = {SKIN: [1, 2, 14, 14], NAIL: [2, 14, 9, 9], CLOTH: [0, 1, 2, 8], CREASE: [0, 1, 2], TOUCH: [2, 14, 14, 14]}
COLD = {SKIN: [1, 2, 3, 9], NAIL: [2, 3, 9, 9], CLOTH: [0, 1, 2, 8], CREASE: [0, 1, 2], TOUCH: [2, 3, 9, 9]}

# ------------------------------------------------------------------ the bones, right hand. A hand 0.19 m long, 0.085 across the knuckles
#        where the finger leaves the palm      three lengths (the last with the flesh of the tip)   half-widths at the four stations
FING = (((.0278, .0880, .0010), (.0455, .0268, .0236), (.0095, .0091, .0082, .0070)),
        ((.0064, .0910, -.0012), (.0495, .0312, .0250), (.0097, .0093, .0084, .0072)),
        ((-.0148, .0850, -.0006), (.0455, .0300, .0246), (.0093, .0088, .0079, .0068)),
        ((-.0338, .0745, .0022), (.0365, .0212, .0214), (.0083, .0078, .0070, .0061)))
THUMBAT, THUMBL, THUMBR = (.0190, .0150, .0060), (.0455, .0340, .0312), (.0130, .0100, .0094, .0076)
R = math.pi / 180
# ------------------------------------------------------------------ shapes. degrees
# spread: sideways, + toward the thumb. curl: three joints, + is a bend toward the palm. thumb: out from the fingers, across in front of the palm, how it is rolled (0 its pad looks at the side of the first finger, 90 where the palm looks, -90 at the fingertips), two joints
def shape(spread, curl, thumb, sheet=None):                                                             # sheet: for a hold on paper, the way its front looks in the hand's axes
    d = dict(spread=np.array(spread, float), curl=np.array(curl, float), thumb=np.array(thumb, float))
    if sheet is not None: d['sheet'] = np.array(sheet, float)
    return d
FLAT = shape((10, 1.5, -6.5, -17), ((5.2, -1, 2), (5.8, -1, 1), (5.4, -1, 2), (5.4, -1, 3)), (47, .5, 50, 5, -6))
RELAXED = shape((5, 0, -4, -10), ((20, 28, 12), (27, 34, 15), (32, 37, 17), (35, 36, 18)), (30, 28, 6, 14, 18))
POINT = shape((2, 0, -3, -6), ((8, 6, 3), (72, 92, 50), (76, 94, 52), (78, 90, 50)), (26, 46, 4, 36, 46))
FIST = shape((1, 0, -2, -4), ((78, 98, 62), (82, 100, 62), (84, 100, 60), (84, 96, 58)), (24, 48, 2, 36, 50))
def blend(a, b, u): return {k: a[k] * (1 - u) + b[k] * u if k in b else a[k] for k in a}
def bar(r, y=.083, gap=.0, open_=0., thumb=None, slope=0., spread=(1.5, 0, -2, -5)):
    """fingers closed round a round bar of radius r lying across the palm, its middle at y. slope: degrees the bar climbs toward the thumb. open_: 0 closed .. 1 let go"""
    c = []
    for i, (at, L, w) in enumerate(FING):
        cx, cy = y + math.tan(slope * R) * at[0] - at[1], .0125 + r + gap - at[2]; A = 0.; js = []; jx = jy = 0.
        for k in range(3):
            q, e = cx - jx, cy - jy; ro = math.hypot(q, e); want = r + gap + w[k] * .5 + w[k + 1] * .5; an = math.atan2(e, q); an += 2 * math.pi * math.ceil((A - .6 - an) / (2 * math.pi)); an -= math.asin(want / ro) if want < ro else math.pi / 2
            an = max(an, A - .05); an = min(an, A + (1.55, 1.85, 1.25)[k]); js.append((an - A) / R * (1 - open_ * .55)); A = an; jx += L[k] * math.cos(A); jy += L[k] * math.sin(A)
        c.append(js)
    return shape(spread, c, thumb if thumb is not None else (30, 50, 6, 28, 34))
GRIP = bar(.016)
RING = shape((2, 0, -2, -8), ((30, 92, 50), (32, 94, 52), (34, 92, 50), (30, 62, 34)), (18, 30, -20, 12, 14))
PINCH = shape((5, 1, -5, -12), ((75.5, 19.9, 10.9), (80.2, 17.4, 9.6), (76, 19.2, 10.6), (63.8, 25, 13.8)), (1.8, 44.3, -68.5, -2.5, -25), (.0794, -.9960, -.0398))      # four fingertips flat behind a sheet
KEY = shape((4, 1, -2, -6), ((68.6, 76.3, 34), (74, 82, 38), (78, 82, 40), (80, 79, 40)), (29.5, 30.5, -7.1, 8.9, 10.3), (.9984, -.0466, .0329))                              # the hold we see on our own photographs and cards: its edge on the side of the first finger, the thumb on top
THUMB = bar(.085, y=.060, thumb=(62, 10, 40, -4, -16), spread=(6, 1, -4, -10))
PRESS = .0150
SHAPES = dict(FLAT=FLAT, RELAXED=RELAXED, GRIP=GRIP, RING=RING, PINCH=PINCH, KEY=KEY, THUMB=THUMB, POINT=POINT, FIST=FIST)

# ------------------------------------------------------------------ packing
O, ST = 32, 44; WEB = O + 5 * ST; N = WEB + 36
def _u(v): v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-12)
def frame(f, n, right=True): f = _u(f); n = np.asarray(n, float); n = _u(n - f * (n @ f)); return np.cross(f, n) * (1 if right else -1), f, n
def _chains(sh, thick=1.):
    """five fingers: base, straight-ahead, palmward, sideways, joints in the finger's own plane, angles, lengths, half-widths"""
    out = []
    for i, (at, L, w) in enumerate(FING):
        a = sh['spread'][i] * R; d = np.array([math.sin(a), math.cos(a), 0.]); n = np.array([0., 0., 1.]); out.append((np.array(at), d, n, sh['curl'][i] * R, np.array(L), np.array(w) * thick))
    o, p, ro, b0, b1 = sh['thumb'] * R; d = np.array([math.sin(o) * math.cos(p), math.cos(o) * math.cos(p), math.sin(p)]); e = _u(np.array([-1., 0, 0]) + d * d[0]); q = e * math.cos(ro) + np.cross(d, e) * math.sin(ro)
    out.append((np.array(THUMBAT), d, q, np.array([0., b0, b1]), np.array(THUMBL), np.array(THUMBR) * thick)); return out
def _joints(c):
    at, d, n, ang, L, w = c; A = np.cumsum(ang); L = L.copy(); L[2] -= w[3] * .92; J = [np.zeros(2)]
    for k in range(3): J.append(J[-1] + L[k] * np.array([math.cos(A[k]), math.sin(A[k])]))
    return A, L, np.array(J)
def pose(at=(0, 0, 0), f=(0, 0, 1), n=(0, 1, 0), shape=FLAT, right=True, wrap=0., scale=1., fore=None, forelen=.14, press=None, thick=1., crease=.00050, bare=(1, 1, 1, 1, 1)):
    s, f, n = frame(f, n, right); B = np.array([s, f, n]); P = np.zeros(N); P[0:3] = at; P[3:12] = B.ravel(); P[12] = scale; P[13] = wrap; P[14] = 9. if press is None else press / scale; P[15] = crease
    A = _u(B @ _u(fore)) if fore is not None else np.array([0., -1., 0.]); e2 = _u(np.array([0., 0., 1.]) - A * A[2]); e1 = np.cross(A, e2); e1 = -e1 if e1[0] < 0 else e1; P[16:19] = A; P[19:22] = e1; P[22:25] = e2; P[25] = forelen; P[31] = thick
    pts = []; C = _chains(shape, thick); web = []
    for i, c in enumerate(C):
        o = O + ST * i; b, d, q, ang, L0, w = c; An, L, J = _joints(c); l = np.cross(d, q); P[o:o + 3] = b; P[o + 3:o + 6] = d; P[o + 6:o + 9] = q; P[o + 9:o + 12] = l; W = b + J[:, :1] * d + J[:, 1:] * q
        for k in range(3): P[o + 12 + 7 * k:o + 19 + 7 * k] = J[k, 0], J[k, 1], math.cos(An[k]), math.sin(An[k]), L[k], w[k], w[k + 1]
        a, e = W.min(0), W.max(0); P[o + 33:o + 36] = (a + e) / 2; P[o + 36] = np.linalg.norm(W - (a + e) / 2, axis=1).max() + w[0] + .003; P[o + 37], P[o + 38] = L[0], L[0] + L[1]; P[o + 39:o + 42] = ang; P[o + 42] = bare[i]; pts += list(W); web.append((b, W, d, q, An))
    for i in range(3):                                                                                  # skin between the fingers
        for h, j in ((0, i), (3, i + 1)): b, W, d, q, An = web[j]; pal = q * math.cos(An[0]) - d * math.sin(An[0]); P[WEB + 6 * i + h:WEB + 6 * i + h + 3] = W[0] + (W[1] - W[0]) * (.36 if j < 3 else .40) + pal * .0022
    b, W, d, q, An = web[4]; P[WEB + 18:WEB + 21] = W[0] * .55 + W[1] * .45 + np.array([0, 0, -.001]); P[WEB + 21:WEB + 24] = W[1] * .96 + W[2] * .04 - q * .0; P[WEB + 24:WEB + 27] = (.0262, .0800, .0010); P[WEB + 27:WEB + 30] = W[1] * .82 + W[0] * .18 + q * .0035 + np.array([-.0015, 0, .003])
    pts += [A * forelen, np.array([.03, 0, 0]), np.array([-.03, 0, 0])]; pts = np.array(pts); a, e = pts.min(0), pts.max(0); P[26:29] = (a + e) / 2; P[29] = np.linalg.norm(pts - (a + e) / 2, axis=1).max() + .026
    return P
def _world(P, p): return P[0:3] + P[12] * (p[0] * P[3:6] + p[1] * P[6:9] + p[2] * P[9:12])
def where(P, finger, k):
    """joint k (0 the knuckle .. 2, 3 the end) of a finger, or its 'pad', in the world"""
    o = O + ST * finger; q = o + 12 + 7 * (2 if k in ('pad', 3) else k); a, b, c, s, L, r0, r1 = P[q:q + 7]; u, w = (L * .58, ((r0 + r1) * .5 + .0029) / 1.2) if k == 'pad' else (L + r1, 0.) if k == 3 else (0., 0.)
    a, b = a + u * c - w * s, b + u * s + w * c; return _world(P, P[o:o + 3] + a * P[o + 3:o + 6] + b * P[o + 6:o + 9])
def looks(P, finger, k):
    """which way the palm side of bone k of a finger faces, in the world"""
    o = O + ST * finger; q = o + 12 + 7 * k; c, s = P[q + 2], P[q + 3]; e = c * P[o + 6:o + 9] - s * P[o + 3:o + 6]; return e[0] * P[3:6] + e[1] * P[6:9] + e[2] * P[9:12]
def reach(sh, finger, target, hold=.004, **kw):
    """the same shape with one finger bent so that its pad comes to a point of the world. kw: what you give pose(). hold: how much it minds leaving the shape it had"""
    from scipy.optimize import least_squares
    target = np.asarray(target, float); th = finger == 4; x0 = sh['thumb'].copy() if th else np.array([sh['spread'][finger], *sh['curl'][finger]])
    lo, hi = (np.array([-8, -20, -95, -25, -30.]), np.array([80, 80, 100, 70, 85.])) if th else (np.array([-25, -30, -8, -15.]), np.array([25, 95, 112, 80.])); x0 = np.clip(x0, lo + 1, hi - 1); S = np.array([1, 1, 2.5, 1, 1.]) if th else np.array([2.5, 1, 1, 1.6])
    def put(x):
        q = {k: v.copy() for k, v in sh.items()}
        if th: q['thumb'] = x
        else: q['spread'][finger] = x[0]; q['curl'][finger] = x[1:]
        return q
    r = least_squares(lambda x: np.concatenate([(where(pose(shape=put(x), **kw), finger, 'pad') - target) * 1000, (x - x0) * S * hold]), x0, bounds=(lo, hi)); return put(r.x)

# ------------------------------------------------------------------ putting it on things: each gives the keywords for pose(). u is always the way the thumb's side of the hand is
def _turn(right): return 1 if right else -1
def on_wall(c, out, up, right=True):
    """FLAT on something flat: c the point under the middle of the palm, out the way the wall faces (toward the hand), up where the fingers point"""
    n = -_u(out); _, f, n = frame(up, n, right); return dict(at=np.asarray(c, float) - f * .056 - n * PRESS, f=f, n=n, right=right, shape=FLAT, press=PRESS)
def on_bar(c, u, n, r=.016, y=None, right=True, **kw):
    """closed round a bar or a lamp: c a point on its axis, u along it toward the thumb, n the way the palm looks (from the palm to the bar), r its radius"""
    y = y if y is not None else (.083 if r < .04 else .060); u = _u(u); n = np.asarray(n, float); n = _u(n - u * (n @ u)); f = np.cross(n, u) * _turn(right)
    if r > .04: kw = {'thumb': (62, 10, 40, -4, -16), 'spread': (6, 1, -4, -10), **kw}
    return dict(at=np.asarray(c, float) - f * y - n * (.0125 + r), f=f, n=n, right=right, shape=bar(r, y=y, **kw))
def _crook(sh, i=1, r=.0065):
    at, L, w = FING[i]; a0 = sh['curl'][i][0] * R; a1 = a0 + sh['curl'][i][1] * R; j = np.array([math.cos(a0), math.sin(a0)]) * L[0]; e = _u(-np.array([math.cos(a0), math.sin(a0)]) + np.array([math.cos(a1), math.sin(a1)])); h = (math.pi - a1 + a0) / 2
    q = j + e * (r + w[1]) / math.sin(h); return np.array([0., at[1] + q[0], at[2] + q[1]])
def on_ring(c, u, f, right=True, shape=None, r=.0065):
    """a ring hung on the fingers: c the middle of its wire at the top, u the way the wire runs there, toward the thumb, f where the fingers would point if they were straight (for a lamp held out: forward and down)"""
    sh = shape or RING; u = _u(u); f = np.asarray(f, float); f = _u(f - u * (f @ u)); n = np.cross(u, f) * _turn(right); p = _crook(sh, r=r); return dict(at=np.asarray(c, float) - f * p[1] - n * p[2], f=f, n=n, right=right, shape=sh)
def on_sheet(c, face, along, right=True, shape=None):
    """a sheet of paper held by its edge (shape PINCH or KEY): c the point of the sheet under the thumb, face the way the thumb's side of the sheet looks, along the way the thumb points on it"""
    sh = shape or PINCH; Q = pose(shape=sh, f=(0, 1, 0), n=(0, 0, 1)); t = where(Q, 4, 'pad'); a = _u(sh.get('sheet', PINCH['sheet'])); d = where(Q, 4, 3) - where(Q, 4, 2); d = _u(d - a * (d @ a)); L = np.array([d, np.cross(a, d), a])
    b = _u(face); e = np.asarray(along, float); e = _u(e - b * (e @ b)); m = 1. if right else -1.; G = np.array([e, np.cross(b, e) * m, b]); T = G.T @ L; p = t; return dict(at=np.asarray(c, float) - T @ p, f=T @ [0, 1., 0], n=T @ [0, 0, 1.], right=right, shape=sh)

# ------------------------------------------------------------------ the flesh
@njit(fastmath=True, cache=True)
def _finger(x, y, z, P, o, th):
    """-> distance, how far along (from the knuckle), sideways, palmward, which bone"""
    X, Y, Z = x - P[o], y - P[o + 1], z - P[o + 2]; a = X * P[o + 3] + Y * P[o + 4] + Z * P[o + 5]; b = X * P[o + 6] + Y * P[o + 7] + Z * P[o + 8]; v = X * P[o + 9] + Y * P[o + 10] + Z * P[o + 11]
    D = 1e9; S = 0.; W = 0.; K = 0; arc = 0.
    for k in range(3):
        q = o + 12 + 7 * k; ra, rb = a - P[q], b - P[q + 1]; c, s = P[q + 2], P[q + 3]; L = P[q + 4]; u = ra * c + rb * s; w = rb * c - ra * s; t = clamp(u, 0., L); h = t / L
        fl = 1.02 if k == 0 else (1.06 if k == 1 else 1.20); ro = math.sqrt(v * v + w * w * fl * fl) + 1e-9; hump = 4 * h * (1 - h); pal = max(w, 0.) / ro; pad = .0018 if k == 0 else (.0015 if k == 1 else .0030)
        if th and k == 0: pad = .0; hump = 0.
        r = P[q + 5] + (P[q + 6] - P[q + 5]) * h + hump * (pal * pal * pad - .0003 * (1 - pal)); d = math.sqrt(ro * ro + (u - t) * (u - t)) - r
        if d > .001: d *= ro / math.sqrt(v * v + w * w * fl * fl * fl * fl)                               # (the finger is a little deeper than round: keep the distance honest from far off)
        if d < D: S = arc + u; W = w; K = k
        D = smin(D, d, .0025); arc += L
    return D, S, v, W, K
@njit(fastmath=True, cache=True)
def _nail(x, y, z, P, o, th):
    X, Y, Z = x - P[o], y - P[o + 1], z - P[o + 2]; q = o + 26; a = X * P[o + 3] + Y * P[o + 4] + Z * P[o + 5] - P[q]; b = X * P[o + 6] + Y * P[o + 7] + Z * P[o + 8] - P[q + 1]; v = X * P[o + 9] + Y * P[o + 10] + Z * P[o + 11]
    u = a * P[q + 2] + b * P[q + 3]; w = b * P[q + 2] - a * P[q + 3]; L = P[q + 4]; r = P[q + 5] * .42 + P[q + 6] * .58
    if th: r *= 1.04
    # a plate less round than the finger, cut to a rounded oblong; it stops a little short of the end
    q = math.hypot(v / (r * 1.02), (w + r * .24) / (r * .635)); e = q * (q - 1) / (math.hypot(v / (r * r * 1.0404), (w + r * .24) / (r * r * .403)) + 1e-9) if q > .3 else -.3 * r
    hw = r * .67; hl = r * (.92 if not th else 1.02); uc = L + r * .06 - hl * .55; px, py = abs(v) - hw + r * .54, abs(u - uc) - hl + r * .54; pl = math.hypot(max(px, 0.), max(py, 0.)) + min(max(px, py), 0.) - r * .54
    return smax(e, pl, .0006), pl
@njit(fastmath=True, cache=True)
def _tri(x, y, z, P, o, r):
    """a thin sheet of skin between three points"""
    ax, ay, az, bx, by, bz, cx, cy, cz = P[o], P[o + 1], P[o + 2], P[o + 3], P[o + 4], P[o + 5], P[o + 6], P[o + 7], P[o + 8]
    e0, e1, e2 = bx - ax, by - ay, bz - az; g0, g1, g2 = cx - bx, cy - by, cz - bz; h0, h1, h2 = ax - cx, ay - cy, az - cz; nx, ny, nz = e1 * h2 - e2 * h1, e2 * h0 - e0 * h2, e0 * h1 - e1 * h0
    p0, p1, p2 = x - ax, y - ay, z - az; q0, q1, q2 = x - bx, y - by, z - bz; r0, r1, r2 = x - cx, y - cy, z - cz
    s = (1. if (e1 * nz - e2 * ny) * p0 + (e2 * nx - e0 * nz) * p1 + (e0 * ny - e1 * nx) * p2 > 0 else -1.) + (1. if (g1 * nz - g2 * ny) * q0 + (g2 * nx - g0 * nz) * q1 + (g0 * ny - g1 * nx) * q2 > 0 else -1.) + (1. if (h1 * nz - h2 * ny) * r0 + (h2 * nx - h0 * nz) * r1 + (h0 * ny - h1 * nx) * r2 > 0 else -1.)
    if abs(s) > 2: return abs(nx * p0 + ny * p1 + nz * p2) / ln(nx, ny, nz) - r
    t = clamp((e0 * p0 + e1 * p1 + e2 * p2) / (e0 * e0 + e1 * e1 + e2 * e2), 0., 1.); d = ln(p0 - e0 * t, p1 - e1 * t, p2 - e2 * t); t = clamp((g0 * q0 + g1 * q1 + g2 * q2) / (g0 * g0 + g1 * g1 + g2 * g2), 0., 1.); d = min(d, ln(q0 - g0 * t, q1 - g1 * t, q2 - g2 * t))
    t = clamp((h0 * r0 + h1 * r1 + h2 * r2) / (h0 * h0 + h1 * h1 + h2 * h2), 0., 1.); return min(d, ln(r0 - h0 * t, r1 - h1 * t, r2 - h2 * t)) - r
@njit(fastmath=True, cache=True)
def _arm(x, y, z, P):
    """wrist and forearm: -> distance, how far from the wrist"""
    t = x * P[16] + y * P[17] + z * P[18]; a = x * P[19] + y * P[20] + z * P[21]; b = x * P[22] + y * P[23] + z * P[24]; k = clamp(t / .13, 0., 1.2); k = k * k * (1.6 - .6 * k); g = P[31]
    hw = (.0262 + .0085 * k) * g; hd = (.0188 + .0095 * k) * g; u = min(t + .001, 0.) / .020; q = math.sqrt((a / hw) ** 2 + (b / hd) ** 2 + u * u); e = math.sqrt((a / (hw * hw)) ** 2 + (b / (hd * hd)) ** 2 + (u / .020) ** 2) + 1e-9; d = q * (q - 1) / e if q > .3 else -.7 * hd
    e = t - P[25]; return (max(d, e) if e < 0 else math.hypot(max(d, 0.), e)), t
@njit(fastmath=True, cache=True)
def _palm(x, y, z, P):
    g = P[31] - 1.; w = WEB
    d = cap(x, y, z, .0150, .010, .000, .0272, .0862, -.0002, .0122 + g * .012, .0104 + g * .010); d = smin(d, cap(x, y, z, .0052, .008, -.0015, .0062, .0890, -.0022, .0128 + g * .012, .0108 + g * .010), .012)
    d = smin(d, cap(x, y, z, -.0050, .008, -.0010, -.0146, .0832, -.0016, .0126 + g * .012, .0104 + g * .010), .012); d = smin(d, cap(x, y, z, -.0145, .010, .0010, -.0330, .0728, .0010, .0120 + g * .012, .0098 + g * .010), .012)
    if z < -.004:                                                                                        # the back: tendons, the knuckles come later with the fingers
        for i in range(4): o = O + ST * i; k = .0026 * clamp(1 - P[o + 39] * .9, .25, 1.); d = smin(d, cap(x, y, z, P[o] * .36, .020, -.0118, P[o] * .98, P[o + 1] - .006, -.0108, .0012, .0012 + k * .35), .006)
    if z > -.012:                                                                                        # the palm side, coming in gently round the edge of the hand
        e = smin(d, cap(x, y, z, .0285, .0900, .0050, -.0335, .0775, .0062, .0088 + g * .008, .0082 + g * .008), .010)                                                                                       # the pads under the fingers
        e = smin(e, cap(x, y, z, -.0165, .0150, .0072, -.0300, .0590, .0060, .0136 + g * .01, .0108 + g * .01), .010)                                                                                       # the little finger's side
        e = smin(e, cap(x, y, z, .0125, .0190, .0090, P[w + 27], P[w + 28], P[w + 29], .0146 + g * .01, .0116 + g * .01), .010)                                                                            # the thumb's
        e = smax(e, -ell(x + .0010, y - .0540, z - .0240, .0170, .0270, .0145), .010)                                                                                                                   # and the hollow between them
        h = clamp((z + .012) / .012, 0., 1.); d += (e - d) * h * h * (3 - 2 * h)
    return d
@njit(fastmath=True, cache=True)
def _seg(x, y, ax, ay, bx, by):
    ux, uy = bx - ax, by - ay; t = clamp(((x - ax) * ux + (y - ay) * uy) / (ux * ux + uy * uy), 0., 1.); return math.hypot(x - ax - ux * t, y - ay - uy * t)
@njit(fastmath=True, cache=True)
def _lines(x, y):
    """the three lines of a palm: pieces of circles, running out thin at both ends"""
    d = 9.; t = min(.0400 - x, y - .0130)
    if t > 0 and x < .0533: d = abs(math.hypot(x - .0533, y - .0246) - .0492) / min(.25 + t * 90, 1.)
    t = min(.0400 - x, x + .0260)
    if t > 0 and y > 0: d = min(d, abs(math.hypot(x - .0542, y + .0405) - .1151) / min(.20 + t * 90, 1.))
    t = min(.0140 - x, x + .0460)
    if t > 0 and y < .12: d = min(d, abs(math.hypot(x + .0535, y - .1445) - .0852) / min(.20 + t * 90, 1.))
    return d
@njit(fastmath=True, cache=True)
def _all(x, y, z, P):
    """in the hand's own axes -> distance, m, part (0..4 a finger, 5 palm, 6 arm), along, sideways, palmward, bone"""
    d, S = _arm(x, y, z, P); part = 6; V = 0.; W = 0.; K = 0; wrap = P[13]; pd = 1e9
    if ln(x, y - .045, z) < .085 + max(d, 0.):
        pd = _palm(x, y, z, P); part = 5 if pd < d + .002 else 6; d = smin(d, pd, .016); d = smin(d, ln(x + .0195, y + .006, z + .0090) - .0085, .012)
    cloth = 0.
    if wrap > 0:
        if part == 5 or S < .062:
            c = (y * .94 + x * .34) / .0170 if z < 0 else (y * .97 - x * .24) / .0170; q = c - math.floor(c); cloth = wrap * (.0016 + .0010 * (q if q < .86 else (1 - q) / .14 * .86)); d -= cloth
    m = CLOTH if cloth > 0 else SKIN; fd = 1e9; fk = 0.; fm = SKIN
    for i in range(5):
        o = O + ST * i; b = ln(x - P[o + 33], y - P[o + 34], z - P[o + 35]) - P[o + 36]
        if b > min(d, fd) + .010: continue
        th = i == 4; e, s, v, w, k = _finger(x, y, z, P, o, th); mm = SKIN
        if not th:                                                                                      # the knuckle, prouder when it is bent
            b1 = clamp(P[o + 39], 0., 1.4); e = smin(e, ln(x - P[o], y - P[o + 1] - .002 * b1, z - P[o + 2] + .0026 + .0012 * b1) - .0094 * P[31], .005)
        q = o + 19; ca, sa = P[q + 2], P[q + 3]; cb, sb = P[o + 14], P[o + 15]; gx, gy = -(sa + sb) * .5, (ca + cb) * .5; ja, jb = P[q] - gx * .0013, P[q + 1] - gy * .0013
        X, Y, Z = x - P[o], y - P[o + 1], z - P[o + 2]; a = X * P[o + 3] + Y * P[o + 4] + Z * P[o + 5] - ja; c = X * P[o + 6] + Y * P[o + 7] + Z * P[o + 8] - jb; e = smin(e, math.sqrt(a * a + c * c + v * v) - P[q + 5] * (1.0 if not th else .98), .003)
        if wrap > 0:
            end = (P[o + 37] * .86 if not th else P[o + 37] + (P[o + 38] - P[o + 37]) * .55) * (P[o + 42] if P[o + 42] > 0 else 1.)
            if s < end:
                an = math.atan2(v, w) / 6.2832; c2 = s / .0105 + an * (1 if i % 2 else -1); q2 = c2 - math.floor(c2); t = wrap * (.0012 + .0009 * (q2 if q2 < .84 else (1 - q2) / .16 * .84)) * clamp((end - s) / .0012, 0., 1.); e -= t; mm = CLOTH
        if k == 2 and e < .004:
            nn, pl = _nail(x, y, z, P, o, th)
            if nn < e: mm = NAIL if pl < -P[15] * .6 else CREASE
            e = min(e, nn)
        kk = (.010 if not th else .016) * clamp(1.35 - s / (.030 if not th else .055), 0., 1.) + .0004
        if e < fd: fd = e; fk = kk; fm = mm; fp = i; fs = s; fv = v; fw = w; fb = k
    if fd < 1e8:
        if P[O + 39] + P[O + 40] < 3.4:
            for i in range(3): q = WEB + 6 * i; fd = smin(fd, cap(x, y, z, P[q], P[q + 1], P[q + 2], P[q + 3], P[q + 4], P[q + 5], .0040, .0040) - (.0012 * wrap), .0055)
        t = _tri(x, y, z, P, WEB + 18, .0050 * P[31]) - .0012 * wrap; d = smin(d, t, .016)
        if fd < d: part = fp; S = fs; V = fv; W = fw; K = fb; m = fm
        d = smin(d, fd, fk)
    # flesh that is pressed on something flat
    if z > P[14] - .0006 and P[14] < 8.:
        if d < z - P[14] + .0004: m = TOUCH if m == SKIN else m
        d = smax(d, z - P[14], .0030)
    if d < .0009 and m == SKIN or m == TOUCH:                                                           # the creases of the palm side
        w = P[15]
        if part == 5 and z > .004:
            q = _lines(x, y)
            if q < w * 1.25: m = CREASE
            elif q < .0025: d += .0007 * (1 - q / .0025) ** 2
        elif part < 5 and W > .0:
            o = O + ST * part; e = min(abs(S - P[o + 37] + .0010), abs(S - P[o + 38])) if part == 4 else min(min(abs(S - P[o + 37] * .52), abs(S - P[o + 37] - .0011)), min(abs(S - P[o + 37] + .0011), abs(S - P[o + 38])))
            if e < w and W > abs(V) * (.25 if part < 4 else -.25): m = CREASE
        elif part == 6 and z > .004 and min(abs(S - .003), abs(S - .0085)) < w * .9: m = CREASE
    return d, m, part, S, V, W, K
@njit(fastmath=True, cache=True)
def hand(x, y, z, P):
    X, Y, Z = x - P[0], y - P[1], z - P[2]; k = 1 / P[12]; a = (X * P[3] + Y * P[4] + Z * P[5]) * k; b = (X * P[6] + Y * P[7] + Z * P[8]) * k; c = (X * P[9] + Y * P[10] + Z * P[11]) * k
    q = ln(a - P[26], b - P[27], c - P[28]) - P[29]
    if q > .02:                                                                                          # far off: no more than a good lower bound, close enough to the truth that a soft shadow does not notice
        d = min(_arm(a, b, c, P)[0], math.hypot(math.hypot(max(abs(a) - .046, 0.), max(abs(b - .048) - .052, 0.)), max(abs(c) - .023, 0.)))
        for i in range(5): o = O + ST * i; d = min(d, ln(a - P[o + 33], b - P[o + 34], c - P[o + 35]) - P[o + 36])
        return max(q, d - .005) * P[12], SKIN
    r = _all(a, b, c, P); return r[0] * P[12], r[1]
@njit(fastmath=True, cache=True)
def hand_phase(x, y, z, nx, ny, nz, m, P):
    X, Y, Z = x - P[0], y - P[1], z - P[2]; k = 1 / P[12]; a = (X * P[3] + Y * P[4] + Z * P[5]) * k; b = (X * P[6] + Y * P[7] + Z * P[8]) * k; c = (X * P[9] + Y * P[10] + Z * P[11]) * k
    d, mm, part, S, V, W, K = _all(a, b, c, P); D = 330.
    if part == 6: return (-S + .35 * c) * D
    if part == 5: return (b + .45 * c + .12 * abs(a)) * D
    o = O + ST * part; f = (P[o + 1] + S if part < 4 else .030 + S) + .45 * W * (1 if part < 4 else .8)
    if m == NAIL: return f * D * .5 + V * 900
    return f * D

# ------------------------------------------------------------------ to look at it
def look(P, eye, at, mm, W, H, lights, ss=2, amb=.14, pitch=5.2, bg=None, extra=None):
    """one hand on a plain ground -> RGB. Lights are burin's; class 14 or 15 prints WARM, anything else COLD"""
    import burin
    from burin import Cam
    cam = Cam(eye, at, mm); w, h = W * ss, H * ss; M, T, F, K, Z = burin.trace(_scene, _phase, w, h, cam.row(), P, np.array(lights, float), 3., amb, .5 / mm * 36 / w); return burin.down(ink(M, T, F, K, pitch * ss), ss)
def ink(M, T, F, K, pitch, gap=.10):
    import burin
    RA = np.zeros((32, 8), np.int64); NR = np.full(32, 2, np.int64); OWN = np.ones(32, np.int64)
    for k, r in COLD.items(): RA[k, :len(r)] = r; NR[k] = len(r)
    for k, r in WARM.items(): RA[k + 8, :len(r)] = r; NR[k + 8] = len(r)
    M2 = np.where((M >= 0) & (K >= 14), M + 8, M).astype(np.int16); im = burin.engrave(M2, T, F, K, RA, NR, OWN, pitch, gap, burin.LIN); im[M < 0] = burin.LIN[0] * .5 + burin.LIN[1] * .5; return im
@njit(fastmath=True)
def _scene(x, y, z, P): d, m = hand(x, y, z, P); return d * .92, m
@njit(fastmath=True)
def _phase(x, y, z, nx, ny, nz, m, P): return hand_phase(x, y, z, nx, ny, nz, m, P)
def sheet(out, names=None, W=300, H=400, ss=2, wrap=(0, 1)):
    import cv2
    from burin import light
    rows = []
    for wr in wrap:
        for side in (-1, 1):                                                                             # the back, then the palm
            L = [light(0, (-.55, side * .62, .56), 1.0, 14 if wr == 0 else 10), light(0, (.85, side * -.10, .10), .5, 10 if wr == 0 else 14)]; r = []
            for nm in names or SHAPES:
                P = pose((0, 0, 0), (0, 0, 1), (0, 1, 0), shape=SHAPES[nm], wrap=wr, press=PRESS if nm == 'FLAT' else None); im = look(P, (.12, side * 1.3, .16), (.012, .01, .068), 36 / .215 * 1.3 * (W / H), W, H, L, ss)
                b = np.full((H + 18, W, 3), 236, np.uint8); b[18:] = im; cv2.putText(b, nm + (' back' if side < 0 else ' palm'), (4, 13), cv2.FONT_HERSHEY_SIMPLEX, .42, (20, 20, 20), 1, cv2.LINE_AA); r.append(b)
            big = np.hstack(r); small = np.hstack([cv2.resize(b[18:], (60 * W // H, 60), interpolation=cv2.INTER_AREA) for b in r]); s = np.full((64, big.shape[1], 3), 236, np.uint8); s[2:62, :small.shape[1]] = small; rows += [big, s]
    cv2.imwrite(str(out), np.vstack(rows)[..., ::-1])
if __name__ == '__main__':
    a = [q for q in sys.argv[1:] if not q.startswith('--')]; names = a[1].split(',') if len(a) > 1 else None; import time; t = time.time(); sheet(a[0] if a else 'out/shift/wip/hand.png', names, wrap=(0,) if '--bare' in sys.argv else (1,) if '--wrapped' in sys.argv else (0, 1)); print('%.1f s' % (time.time() - t))
