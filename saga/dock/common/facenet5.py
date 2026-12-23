"""facenet5: facenet.py of the last film, with room for more people: 24 materials instead of 16, and patches with a clean edge (kind 100 + material: drawn where v > 0, ruled along u in mm).
A human face as a net of named landmarks over a few named rings, one smooth surface through them all.

Units: millimetres. x across (+x is her right, the picture's left when she faces us), y forward, z up; z = 0 is the line of the pupils.
    f = Face(YOUNG) ; pix = f.shot(W, H, pose(...))          see NOTES.md
The surface: RINGS (crown to shoulder, each a front, a side and a back point) give the head; LM (nose, lids, lips, cheek, brow) are points it must
pass through; between them a thin-plate spline. Its weights are solved once, so a frame is one matrix product. A person is a change of those points,
and so is an expression."""
import sys, math, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / 'saga'))
import numpy as np, cv2, burin
from numba import njit, prange
from scipy.interpolate import PchipInterpolator, CubicSpline
A_ = np.array
# ------------------------------------------------------------------ the head without its features
#   v     front z,y    side x,y,z      back y,z
RINGS = A_([
 [113,  113, -8,    1, -9, 113,   -10, 113], [107, 107, 27,   36, -10, 107,  -50, 104], [93, 93, 57,   57, -10, 94,  -78, 88],
 [75,   75, 75,    68, -10, 76,   -91, 68],  [55,  55, 84,    72, -9, 54,    -97, 45],  [35, 35, 88,   73, -6, 33,  -98, 25],
 [18,   18, 88,    71, 0, 15,     -97, 5],   [0,   0, 85,     69, 5, -2,     -92, -15], [-20, -20, 84, 67, 11, -18,  -84, -32],
 [-40, -40, 85,    64, 14, -34,   -76, -46], [-60, -60, 86.5, 60, 13, -49,   -70, -58], [-80, -80, 84.5, 55, 9, -63, -66, -70],
 [-95, -95, 82,    50, 5, -73,    -64, -80], [-106, -105, 74, 46, 1, -80,    -63, -90], [-117, -108.5, 61, 43, -4, -88, -62, -97],
 [-138, -110, 40,  40, -10, -98,  -60, -103], [-160, -117, 24, 41, -15, -108, -60, -108], [-185, -134, 17, 42, -20, -126, -60, -118],
 [-215, -154, 15,  47, -25, -146, -64, -134], [-245, -170, 18, 78, -30, -160, -74, -150], [-275, -188, 32, 138, -32, -175, -88, -170],
 [-310, -222, 52,  178, -34, -204, -98, -205], [-370, -300, 66, 192, -34, -290, -105, -290]], float)
RS = PchipInterpolator(RINGS[::-1, 0], RINGS[::-1, 1:])
def base(phi, v):
    r = RS(v); c, s = np.cos(phi), np.sin(phi); zf, yf, xs, ys, zs, yb, zb = np.moveaxis(r, -1, 0); fr = c >= 0
    return np.stack([xs * s, np.where(fr, ys + (yf - ys) * c, ys + (ys - yb) * c), np.where(fr, zs + (zf - zs) * c * c, zs + (zb - zs) * c * c)], -1)
def inv(x, z):
    """which (phi, v) of the head lies behind (x, z), seen from the front"""
    x, z = np.asarray(x, float), np.asarray(z, float); v = z.copy(); phi = x * 0
    for _ in range(60):
        r = RS(v); phi = np.arcsin(np.clip(x / r[..., 2], -.99, .99)); v = v + .7 * (z - base(phi, v)[..., 2])
    return phi, v
U = 70.                                                              # phi -> millimetres, for distances in the net
# ------------------------------------------------------------------ the landmarks (right half; the left is its mirror)
ES = 1.20; EYE = A_([32.2, 58.9, 0.]); RB = 12.1 * ES; RL = 13.0 * ES                      # eyeball centre, its radius, the lid's
LX = np.linspace(-14.6, 15.2, 11) * ES                                    # along the lid, from the inner corner
def lidz(q): a, b = _lidz(np.asarray(q) / ES); return a * ES, b * ES
def _lidz(q):                                                         # rest: upper edge and lower edge over the eye's centre
    t = np.clip((q + 14.6) / 29.8, 0, .99999); line = -1.6 + 3.4 * t
    return line + 5.0 * np.sin(np.pi * t ** .90) ** .74, line - 4.9 * np.sin(np.pi * t ** 1.12) ** .92
LM = dict(gl=(0, 20, 88.8), n=(0, 4, 84), n2=(0, -6, 87.2), rh=(0, -14, 91.8), st=(0, -26, 98.8), prn=(0, -34.5, 102.4), tl=(0, -40, 100), col=(0, -43.5, 94.5), sn=(0, -46.5, 88),
 ph=(0, -53, 87.3), phr=(4.6, -53, 88.2), fl=(26, -46, 77),
 br1=(6, 4, 80.5), br2=(6.5, -6, 81.5), br3=(7, -16, 85), br4=(8, -27, 91), rt=(12.5, 4, 73.5), rf=(12.5, -13, 78.8), rg=(15.5, -26, 80.2), ts=(7.2, -35, 97.4), at=(13, -31, 86), al=(15.6, -38, 85.5),
 ac=(19.2, -37.5, 79.6), ab=(14, -44.6, 82.8), nos=(7, -43.6, 91), nl=(23, -40, 76.6),
 io=(17.5, 11, 75), sk1=(24, 14.5, 77), sk=(32, 15.5, 76), so=(44, 13, 67),
 b0=(10, 19, 85.5), b1=(20, 21.5, 83.6), b2=(32, 24, 79.6), b3=(44, 24, 71.8), b4=(54, 18.5, 60.5), fh1=(15, 37, 87), fh2=(35, 40, 79.5), fh0=(0, 38, 89), fh3=(52, 40, 63.5),
 u1=(19, -11.5, 72.4), u2=(30, -13.5, 73), u3=(43, -11.5, 65.6), c1=(24, -22, 74.8), c2=(36, -23, 72), c3=(48, -17, 61.5), c4=(35, -34, 74), c5=(47, -31, 64), c6=(57, -21, 48.5),
 d1=(29, -50, 76.2), d2=(39, -48, 70.5), d3=(49, -46, 59), e1=(33, -64, 72.5), e2=(44, -64, 60.5),
 cup0=(0, -60, 90.2), cup=(5.2, -58.4, 90.4), ub1=(12, -60.6, 87.6), ub2=(19, -64.2, 81), ul0=(0, -63.4, 91.2), ul1=(8, -63.4, 90.3), ul2=(16, -65.4, 84.4),
 uw0=(0, -67, 87.3), uw1=(8, -66.7, 86.9), uw2=(16, -67.2, 82.3), ch=(24.4, -67.6, 75.4),
 lw0=(0, -67.2, 87.3), lw1=(8, -66.9, 86.9), lw2=(16, -67.4, 82.3), ll0=(0, -71.8, 90.4), ll1=(9, -71.8, 88.6), ll2=(17, -70.4, 82.2), li0=(0, -77, 87), li1=(10, -76.6, 84.8), li2=(18, -73.2, 79.6),
 sl0=(0, -83, 83.8), sl1=(12, -83, 81.4), sl2=(24, -78, 75), pg=(0, -95, 83.4), pg1=(13, -95, 80.8), me1=(12, -104, 73.4), me=(0, -105, 75))
def _more():                                                         # the lips' inner edges need close points, or the line of the mouth wavers
    for p in ('uw', 'lw'):
        X = A_([-24.4, -16, -8, 0, 8, 16, 24.4]); q = A_([LM[n] for n in ('ch', p + '2', p + '1', p + '0', p + '1', p + '2', 'ch')]); c = CubicSpline(X, q[:, 1:])
        for k, x in ((3, 4.), (4, 12.), (5, 20.5)): z, y = c(x); LM[f'{p}{k}'] = (x, float(z), float(y))
_more()
LOWER = {'lw3', 'lw4', 'lw5', 'lw0', 'lw1', 'lw2', 'll0', 'll1', 'll2', 'li0', 'li1', 'li2', 'sl0', 'sl1', 'sl2', 'pg', 'pg1', 'me1', 'me'}
def lids(o=1., lo=0., up=0.):
    """the lid edges as (x, y, z) about the eye's centre: o openness (0 shut, 1 rest), lo lower lid raised, mm"""
    zu, zl = lidz(LX); k = np.sin(np.pi * (LX / ES + 14.6) / 29.8); zl = zl + lo * k; m = zl * .72 + zu * .28 - .8 * k
    zz = m + (zu - m) * o + up * k; ll = zl + (m - zl) * max(0, 1 - max(o, 0) / .45) ** 1.5; ll = np.minimum(ll, zz - .12 * k); out = []
    for z in (zz, ll):
        y = np.sqrt(np.maximum(RL ** 2 - LX ** 2 - z ** 2, 0)); t = (LX / ES + 14.6) / 29.8; can = 6.3 - 8.2 * t; out.append(np.stack([LX, np.where(y > can, y, can) + .25, z], -1))
    return out
def landmarks():
    N, P, R = [], [], []                                             # names, places, places in the net (mouth held open there, so that lips can part)
    for n, (x, z, y) in LM.items():
        zr = z - (6.5 * math.exp(-((z + 67) / 17) ** 2) * max(0, 1 - (x / 25) ** 2) if n in LOWER else 0) + (1.5 * math.exp(-((z + 67) / 5) ** 2) * max(0, 1 - (x / 25) ** 2) if n[:2] in ('uw', 'ul') else 0)
        for s in ((1, -1) if x else (1,)): N.append(n + ('L' if s > 0 and x else 'R' if x else '')); P.append((s * x, y, z)); R.append((s * x, zr))
    u, l = lids()
    for k in range(11):
        for nm, e in (('U', u), ('D', l)):
            if nm == 'D' and k in (0, 10): continue
            for s in (1, -1): p = e[k] + EYE; N.append(f'{nm}{k}' + 'RL'[s > 0]); P.append((s * p[0], p[1], p[2])); R.append((s * p[0], p[2]))
    for q, zc in ((-9, 8.9), (-2, 11.0), (6, 11.0), (13, 8.9)):        # the crease of the upper lid
        for s in (1, -1): N.append(f'K{q}' + 'RL'[s > 0]); y = math.sqrt(max(15.9 ** 2 - q * q - zc * zc * .55, 1)) + 58.9; P.append((s * (32.2 + q), y, zc)); R.append((s * (32.2 + q), zc))
    P, R = A_(P, float), A_(R, float); phi, v = inv(R[:, 0], R[:, 1])
    ap, av = [], []
    for a in (0, 18, 36, 54, 72, 92, 115):                           # where the surface is just the head: points that hold it, and carry motion
        for w in (90, 72, 56, 42, 24, 8, -8, -24, -42, -60, -78, -90, -101, -112, -125, -145, -170):
            if a < 54 and -92 < w < 50 or a == 54 and -52 < w < 30: continue
            if a < 18 and -108 < w < -90: continue
            for s in ((1, -1) if a else (1,)): ap.append(s * math.radians(a)); av.append(w); N.append(f'h{a}_{w}' + ('' if not a else 'RL'[s > 0]))
    ap, av = A_(ap), A_(av, float); return N, np.vstack([P, base(ap, av)]), np.r_[phi, ap], np.r_[v, av]
NAMES, P0, PHI, VV = landmarks(); IX = {n: i for i, n in enumerate(NAMES)}
def tps(d2): return .5 * d2 * np.log(d2 + 1e-9)
def solve():
    X = np.stack([PHI * U, VV], -1) / 50; n = len(X); K = tps(((X[:, None] - X[None]) ** 2).sum(-1)) + np.eye(n) * 2e-6
    Q = np.c_[np.ones(n), X]; M = np.zeros((n + 3, n + 3)); M[:n, :n] = K; M[:n, n:] = Q; M[n:, :n] = Q.T; return X, np.linalg.inv(M)[:, :n]
XN, MI = solve()
def weights(phi, v):
    """matrix: surface points by landmarks"""
    X = np.stack([phi.ravel() * U, v.ravel()], -1) / 50; B = np.empty((len(X), len(XN)), np.float32)
    for a in range(0, len(X), 20000):
        x = X[a:a + 20000]; B[a:a + 20000] = np.c_[tps(((x[:, None] - XN[None]) ** 2).sum(-1)), np.ones(len(x)), x] @ MI
    fade = np.clip((math.radians(112) - np.abs(phi.ravel())) / math.radians(18), 0, 1) * np.clip((v.ravel() + 168) / 40, 0, 1); return B * (fade * fade * (3 - 2 * fade))[:, None].astype(np.float32)
# the grid: fine where the face is
def _axis():
    a = np.r_[np.arange(0, 52, .55), np.arange(52, 80, 1.5), np.arange(80, 180.1, 4)]; return np.radians(np.r_[-a[:0:-1], a])
GP = _axis(); GV = np.r_[np.arange(113, 45, -2.5), np.arange(45, -112, -.6), np.arange(-112, -371, -4)]
GPHI, GVV = np.meshgrid(GP, GV); GB = base(GPHI, GVV); GW = weights(GPHI, GVV); LB = base(PHI, VV)
# where, in the net, lids and lips have their edges: v as a function of u, tables that the painter reads
TU = np.linspace(-90, 90, 1801)
def _edge(names, ends=None):
    i = [IX[n] for n in names]; u = PHI[i] * U; v = VV[i]; o = np.argsort(u); t = CubicSpline(u[o], v[o])(TU); return np.where((TU >= u[o][0]) & (TU <= u[o][-1]), t, np.nan)
def tables():
    T = np.zeros((9, len(TU)))
    for k, s in enumerate('RL'):
        T[0 + 2 * k] = _edge([f'U{j}{s}' for j in range(11)]); T[1 + 2 * k] = _edge([f'U0{s}'] + [f'D{j}{s}' for j in range(1, 10)] + [f'U10{s}'])
    f = lambda *n: [m + s for m in n[1:] for s in 'RL'] + [n[0]]
    T[4] = _edge(f('uw0', 'uw1', 'uw2', 'uw3', 'uw4', 'uw5', 'ch')); T[5] = _edge(f('lw0', 'lw1', 'lw2', 'lw3', 'lw4', 'lw5', 'ch')); T[6] = _edge(f('cup0', 'cup', 'ub1', 'ub2', 'ch')); T[7] = _edge(f('li0', 'li1', 'li2', 'ch'))
    b = [IX[n + 'L'] for n in ('b0', 'b1', 'b2', 'b3', 'b4')]; u = PHI[b] * U; v = VV[b]; q = np.abs(TU); T[8] = np.where((q >= u[0] - 3) & (q <= u[-1] + 3), CubicSpline(u, v)(q), np.nan); return np.nan_to_num(T, nan=999.)
TAB = tables(); BU = (PHI[IX['b0L']] * U, PHI[IX['b4L']] * U)
CU = [(PHI[IX[f'U0{s}']] * U, PHI[IX[f'U10{s}']] * U) for s in 'RL']; MU = PHI[IX['chL']] * U
# ------------------------------------------------------------------ the raster: sheets of quads into one depth buffer
SKIN, LIP, BROW, LASH, WHITE, IRIS, HOLE, TOOTH, HAIR, CLOTH, WALL, METAL, TRIM, CHAR, CORD, SASH, PORC, SEAM, MARK, CAP, PEAK, BAND, FRECK, EXTRA = range(24); NM = 24
@njit(inline='always', fastmath=True)
def tab(T, k, u):
    q = (u + 90.) * 10.
    if q < 0 or q >= 1800: return 999.
    i = int(q); q -= i; return T[k, i] * (1 - q) + T[k, i + 1] * q
@njit(inline='always', fastmath=True)
def n1(x):
    i = math.floor(x); f = x - i; f = f * f * (3 - 2 * f); a = math.sin(i * 127.1) * 43758.5453; b = math.sin((i + 1) * 127.1) * 43758.5453; return (a - math.floor(a)) * (1 - f) + (b - math.floor(b)) * f
@njit(inline='always', fastmath=True)
def hairline(u):
    """the height above which hair grows, u degrees round from the front, + her right"""
    a = abs(u)
    if a < 34: return 66 - .012 * a * a
    if a < 58: return 52 - (a - 34) * 1.25
    if a < 92: return 22.
    return max(22 - (a - 92) * 3.4, -62.)
@njit(fastmath=True)
def paint(kind, u, v, T, Q):
    """what is printed at this place of the net, and a flat level (-1: it is lit like anything else). material -1: nothing there"""
    if kind >= 100: return (kind - 100 if v > 0 else -1), -1             # a patch of one material: v is how far inside its edge we are
    if kind == 20:                                                   # painted porcelain: a shut eye that smiles, a thin brow, half a mouth. u, v of the net
        s = 1 if u > 0 else 0; a = abs(u)
        if -24 < v < 24 and Q[0] < a < Q[1] + 6.5:
            w = (a - Q[0]) / (Q[1] - Q[0]); up = tab(T, 2 * s, u if w < 1 else (Q[1] - .15) * (1 if s else -1)); lo = tab(T, 2 * s + 1, u if w < 1 else (Q[1] - .15) * (1 if s else -1)); th = .75 * min(1., w * 5 + .15) * (.55 + .75 * w)
            if up < 900:
                if w < 1:
                    if lo - .5 * w < v < up + th: return MARK, -1
                elif abs(v - up + .55 * (a - Q[1])) < .95 * (1 - (a - Q[1]) / 6.5): return MARK, -1
        if a < Q[5] + 2 and -90 < v < -50:
            up = tab(T, 4, u); lo = tab(T, 5, u)
            if up < 900:
                if lo - .55 < v < up + .55: return MARK, -1
                if tab(T, 7, u) < v < tab(T, 6, u): return BAND, -1
            elif abs(v + 67.) < 1.2 and a < Q[5] + 1.6: return MARK, -1
        if 5 < v < 45:
            b = tab(T, 8, u)
            if b < 900:
                w = (a - Q[7]) / (Q[8] - Q[7])
                if 0 < w < 1.02 and abs(v - b - 1.5) < 1.35 * min(1., .25 + w * 2.2) * (1 - max(w - .5, 0.) * 1.7): return MARK, -1
        return PORC, -1
    if kind == 0:                                                    # the skin
        s = 1 if u > 0 else 0; a = abs(u)
        if -24 < v < 24 and Q[0] < a < Q[1]:
            up = tab(T, 2 * s, u); lo = tab(T, 2 * s + 1, u)
            if up < 900:
                if lo < v < up: return -1, -1
                if Q[11] > 0 and v < lo + .3:                        # make-up that ran
                    for k in range(5):
                        c0 = Q[0] + (Q[1] - Q[0]) * (.30 + .155 * k) + (1.1 if s else -.6) * math.sin(k * 2.3 + s); ln_ = Q[11] * (.35 + .65 * n1(k * 5.1 + s * 3.7 + 2)); q = (lo - v) / ln_
                        if q < 1 and abs(a - c0 - .5 * math.sin(v * .5 + k)) < .62 * (1 - .72 * q) * (.7 + .5 * n1(v * 1.7 + k * 9)): return LASH, -1
                w = (a - Q[0]) / (Q[1] - Q[0]); th = Q[2] * (.25 + .95 * w ** .8) * min(1., (1 - w) * 14 + .35) * min(1., w * 7)
                if up <= v < up + th: return LASH, -1
                if lo - Q[3] * w * min(1., (1 - w) * 6) < v <= lo: return LASH, -1
        if Q[1] - .5 < a < Q[1] + Q[4] and Q[4] > 0:                 # the lashes run on a little past the corner
            w = (a - Q[1]) / Q[4]; q = tab(T, 2 * s, (Q[1] - .15) * (1 if s else -1)) if w >= 0 else 999.
            if q < 900 and abs(v - q - .7 - 2.0 * w) < Q[2] * .62 * (1 - w): return LASH, -1
        if a < Q[5] and -90 < v < -50:
            up = tab(T, 4, u); lo = tab(T, 5, u)
            if up < 900 and lo < v < up: return -1, -1
            cu = tab(T, 6, u); cl = tab(T, 7, u)
            if up < 900 and (up <= v < cu or cl < v <= lo):
                e = min(abs(v - up), abs(v - lo))
                if e < Q[6]: return HOLE, -1
                return LIP, -1
        if 5 < v < 45:
            b = tab(T, 8, u)
            if b < 900:
                w = (a - Q[7]) / (Q[8] - Q[7]); d = (v - b) / Q[9]; th = min(1., .45 + w * 2.6) * (1 - max(w - .45, 0.) * 1.45)
                th *= .80 + .45 * n1(u * 2.1 + v * (-1.1 if s else 1.1) + 50 * s); d2 = d + .18 * (1 - w)
                e = -.08
                if Q[26] > 0: e = -.05 + .13 * n1(v * 2.3 - u * (-1.3 if s else 1.3) + 31 * s); th *= min(1., max(0., (w + .085) / .24)) ** .65      # from very near: it begins in hairs, not in a cut (b ends at -.08)
                if e < w < 1.03 and abs(d2) < th: return BROW, -1
        if -46 < v < -37 and ((a - 7.9) / 3.6) ** 2 + ((v + 43.3 - .22 * (a - 7)) / 1.25) ** 2 < 1: return HOLE, -1
        if v < Q[10] + .0016 * u * u:
            if Q[31] > 0:
                if abs(a - 108) < 40 and -300 < v < -254: return (TRIM if (v + 300) % 11.5 > 2.6 else CLOTH), -1      # an epaulette
                if v < -236 and abs(u + 34 + (v + 236) * .9) < 26: return SASH, -1
            return CLOTH, -1
        return SKIN, -1
    if kind == 1:                                                    # an eyeball: u, v in mm from its centre
        s = 0 if u < 500 else 1; u -= 1000. * s; y = math.sqrt(max(Q[29] ** 2 - u * u - v * v, 0.)); o = 12 + 3 * s; d = (u * Q[o] + y * Q[o + 1] + v * Q[o + 2]) / Q[29]
        r = Q[29] * math.acos(min(1., max(-1., d))); gx, gz = u - Q[29] * Q[o], v - Q[29] * Q[o + 2]
        if Q[20] > 0 and (gx - Q[18]) ** 2 + (gz - Q[19]) ** 2 < Q[20] ** 2: return WHITE, 5
        if r < Q[21]: return IRIS, 0
        if r < Q[22]:
            if r > Q[22] - .62: return IRIS, 1
            if gz < .6 and r < Q[21] + .30 + .8 * n1(math.atan2(gz, gx) * 5 + 20): return IRIS, 4
            return IRIS, 3 if gz < -2.2 else 1 if gz > 2.6 else 2
        return WHITE, -3 if v > Q[27 + s] - .012 * u * u else -1
    if kind == 2: return TOOTH, -1
    if kind == 3: return HOLE, -1
    if kind == 4: return HAIR, -1                                    # a cloud: its edge is cut by cells
    if kind == 5: return METAL, -1
    if kind == 6: return SKIN, -1                                    # an ear
    if kind == 7:                                                    # the scalp under the locks: u degrees round, v height
        return (HAIR if v > hairline(u) + 5 * n1(u * .5) else -1), -1
    if kind == 70:
        a = abs(u); q = u / 7.3 + 1.3 * n1(u * .21 + 3); c = math.floor(q); tooth = abs(q - c - .35 - .3 * n1(c * 7.7)) * 2; dep = n1(c * 3.3 + 9)
        if u < -28 and u > -66 and v < 62:                           # the long lock in front, at her left
            e = (v + 116 + 5 * math.sin(u * 1.7)) / 142.; mid = -56. - 2.5 * math.sin(v * .03) + 6 * max(-.5 - v / 80., 0.); hw = 12. * min(1., max(e, 0.) ** .7 * 1.5) * (1 - .25 * max(e - .5, 0.))
            if abs(u - mid) < hw: return HAIR, -1
        side = Q[24] if u > 0 else Q[25]
        if a < side - max(v - 5, 0.) * .06 and v < 38 + .0022 * a * a + 15 * tooth - 11 * dep: return -1, -1
        if u > 0 and v < 37 - .013 * max(a - 52, 0.) ** 2 + 5 * tooth - 3 and a < 99 - .25 * abs(v): return -1, -1          # tucked behind her right ear
        if v < -74 + 13 * tooth - 9 * dep: return -1, -1
        return HAIR, -1
    if kind == 8: return (TRIM if v > .90 or u > 999.93 or (0 < u < .07) else CLOTH), -1     # a collar: u along it (+1000 at its far end), v up it
    if kind == 9:                                                    # locks: u = 8 * number + 3 * across, v along
        q = abs(u - 8 * math.floor((u + 4) / 8)) / 3; return (HOLE if q > .84 and v > .06 else HAIR), -1
    if kind == 10: return (HOLE if v > .86 or v < .16 else METAL), -1       # a tag: v from its middle to its edge
    if kind == 11: return (TRIM if v > .82 else CHAR), -1            # the burnt one
    if kind == 12: return CORD, -1
    if kind == 13: return CLOTH, -1
    if kind == 15:                                                   # the navigator's waves: a cut between them, black only where they come loose
        q = abs(u - 8 * math.floor((u + 4) / 8)) / 3; return (HOLE if q > .90 and v > .70 else HAIR), -1
    if kind == 14: return (HAIR if v > hairline(u) + 8 + 5 * n1(u * .5) else -1), -1      # the dark under loose hair
    return WALL, -1
@njit(parallel=True, fastmath=True)
def raster(S, A, kind, T, Q, Z, M, V, O, skip):
    """S: rows, columns, (x, y on the page in pixels, depth). A: what is carried along; the last two are the place in the net. skip: 1 where a cell is not drawn"""
    H, W = Z.shape; R, C = S.shape[:2]; nb = 40; k = A.shape[2]
    for b in prange(nb):
        y0, y1 = H * b // nb, H * (b + 1) // nb
        for r in range(R - 1):
            for c in range(C - 1):
                if skip[r, c]: continue
                a0 = S[r, c, 1]; a1 = S[r, c + 1, 1]; a2 = S[r + 1, c, 1]; a3 = S[r + 1, c + 1, 1]
                if max(a0, a1, a2, a3) < y0 or min(a0, a1, a2, a3) > y1: continue
                for h in range(2):
                    r0, c0, r1, c1, r2, c2 = (r, c, r + 1, c, r, c + 1) if h == 0 else (r + 1, c + 1, r, c + 1, r + 1, c)
                    x_0, y_0, x_1, y_1, x_2, y_2 = S[r0, c0, 0], S[r0, c0, 1], S[r1, c1, 0], S[r1, c1, 1], S[r2, c2, 0], S[r2, c2, 1]
                    D = (x_1 - x_0) * (y_2 - y_0) - (x_2 - x_0) * (y_1 - y_0)
                    if abs(D) < 1e-9: continue
                    for j in range(max(y0, int(math.ceil(min(y_0, y_1, y_2) - .5))), min(y1, int(math.floor(max(y_0, y_1, y_2) - .5)) + 1)):
                        for i in range(max(0, int(math.ceil(min(x_0, x_1, x_2) - .5))), min(W, int(math.floor(max(x_0, x_1, x_2) - .5)) + 1)):
                            X, Y = i + .5, j + .5; w1 = ((X - x_0) * (y_2 - y_0) - (x_2 - x_0) * (Y - y_0)) / D; w2 = ((x_1 - x_0) * (Y - y_0) - (X - x_0) * (y_1 - y_0)) / D; w0 = 1 - w1 - w2
                            if w0 < -1e-6 or w1 < -1e-6 or w2 < -1e-6: continue
                            z = w0 * S[r0, c0, 2] + w1 * S[r1, c1, 2] + w2 * S[r2, c2, 2]
                            if z >= Z[j, i]: continue
                            u = w0 * A[r0, c0, k - 2] + w1 * A[r1, c1, k - 2] + w2 * A[r2, c2, k - 2]; v = w0 * A[r0, c0, k - 1] + w1 * A[r1, c1, k - 1] + w2 * A[r2, c2, k - 1]
                            m, fl = paint(kind, u, v, T, Q)
                            if m < 0: continue
                            Z[j, i] = z
                            if V.shape[0] == H:
                                M[j, i] = m; O[j, i] = fl
                                for q in range(k): V[j, i, q] = w0 * A[r0, c0, q] + w1 * A[r1, c1, q] + w2 * A[r2, c2, q]
@njit(parallel=True, fastmath=True)
def shade(M, V, O, SM, LV, L, E, G, NR, look, T, K, F, RM):
    """V: position 0-2, normal 3-5, cavity 6, u 7, v 8. L: key direction, power; fill direction, power; ambient. SM: depth seen from the key, LV its axes"""
    H, W = M.shape; n = SM.shape[0]
    for j in prange(H):
        for i in range(W):
            m = M[j, i]
            if m < 0: continue
            x, y, z = V[j, i, 0], V[j, i, 1], V[j, i, 2]; nx, ny, nz = V[j, i, 3], V[j, i, 4], V[j, i, 5]; q = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9; nx /= q; ny /= q; nz /= q
            if nx * (E[0] - x) + ny * (E[1] - y) + nz * (E[2] - z) < 0: nx, ny, nz = -nx, -ny, -nz; away = 1
            else: away = 0
            cav, u, v = V[j, i, 6], V[j, i, 7], V[j, i, 8]
            a = LV[0, 0] * x + LV[0, 1] * y + LV[0, 2] * z; b = LV[1, 0] * x + LV[1, 1] * y + LV[1, 2] * z; d = LV[2, 0] * x + LV[2, 1] * y + LV[2, 2] * z
            fx, fy = (a - LV[3, 0]) * LV[3, 2], (b - LV[3, 1]) * LV[3, 2]; ns = max(nx * L[0] + ny * L[1] + nz * L[2], 0.); sh = 0.; cn = 0.
            for p in range(-3, 4):
                for r in range(-3, 4):
                    ii, jj = int(fx + p * LV[4, 0]), int(fy + r * LV[4, 0]); cn += 1
                    if 0 <= ii < n and 0 <= jj < n and -SM[jj, ii] > d + 1.2 + 2.2 * (1 - ns): continue
                    sh += 1
            sh /= cn; sh = .62 + .38 * sh if m == HAIR else sh; key = L[3] * (ns * .92 + .08) * sh if ns > 0 else 0.; fil = L[7] * max(nx * L[4] + ny * L[5] + nz * L[6], 0.)
            t = L[8] * (.7 + .3 * nz) + key + fil; K[j, i] = int(L[9]) if key > .5 * t else -1; g = G[m]; f = 0.
            if RM[3] > 0:
                rm = max(nx * RM[0] + ny * RM[1] + nz * RM[2] - .15, 0.) * 1.18 * RM[3]
                if rm > t: t = rm; K[j, i] = int(RM[4])
            if m == WHITE or m == IRIS:
                if O[j, i] >= 0: lv = O[j, i]
                else: lv = 5 if t > look[4] else 4 if t > look[4] * .52 else 3 if t > look[4] * .22 else 2
                if O[j, i] == -3: lv = max(lv - 1 - (lv == 4), 2)
                T[j, i] = (lv + .03) / (NR[m] - 1); K[j, i] = -1; F[j, i] = v * .1; continue
            if m == HOLE or m == LASH: T[j, i] = .02; F[j, i] = v * .1; continue
            if m == SKIN and LV[4, 1] > 0:                             # one clean plane of light: what faces the lamp is lit, all of it, whatever is painted on it
                e = .82 * math.cos(u / U - LV[4, 2]) + .18 * ns; e = min(max((e - LV[4, 1]) / .10 + .5, 0.), 1.) * (1 - away); t = (L[8] + fil) * cav * (1 - e) + 1.35 * e if LV[5, 0] <= 0 else (L[8] + fil) * cav; K[j, i] = int(L[9]) if e > .45 else -1; f = v * look[0] + .0005 * u * u * look[0]
                if LV[5, 0] > 0 and e > .5:
                    d_ = .82 * math.cos(u / U - LV[4, 2]) + .18 * ns - LV[4, 1]; b_ = min(max((d_ - .05) / .10, 0.), 1.) + min(max((ns * min(cav, 1.1) - .60) / .22, 0.), 1.) * (d_ > .15); K[j, i] = -1; F[j, i] = f
                    M[j, i] = CHAR if .5 * b_ + .08 * abs((f % 1.) - .5) < LV[5, 1] * 1.2 - .02 and LV[5, 1] > 0 else SASH; T[j, i] = min(max(b_ / 2, .002), .9995); continue
            elif m == SKIN: t *= cav; f = v * look[0] + .0005 * u * u * look[0]
            elif m == LIP: t *= cav; f = u * look[0] * .9
            elif m == BROW: t *= min(cav, 1.); f = (u * .5 + v * (1 if u < 0 else -1)) * look[0] * 1.2
            elif m == HAIR: t *= cav; f = u * look[1] + look[2] * math.sin(v * .02 + u * .035)
            elif m >= PORC:
                t = max(t, .30) * cav if m == SEAM else t * cav; f = v * look[0] + .0005 * u * u * look[0] if m == PORC else u * look[0]
                if m == PORC or m == PEAK:                            # glazed: one small hard glint of the key
                    hx, hy, hz = E[0] - x, E[1] - y, E[2] - z; q = math.sqrt(hx * hx + hy * hy + hz * hz) + 1e-9; hx, hy, hz = hx / q + L[0], hy / q + L[1], hz / q + L[2]; q = math.sqrt(hx * hx + hy * hy + hz * hz) + 1e-9
                    if (nx * hx + ny * hy + nz * hz) / q > .985 and sh > .5 and L[3] > .2: t = 9.
            elif m == TRIM or m == CORD: t = max(t, .25) * cav; f = v * 2
            else: t *= cav; f = (v if abs(v) > 3 else u * 60) * look[0]
            t = (max(t, 0.) * g[0]) ** g[1]; N = NR[m] - 1; t = min(max(t, .002), .9995) * N; k = math.floor(t); t -= k
            w = g[2]; t = min(max((t - w) / (1 - 2 * w), 0.), 1.); T[j, i] = (k + .1 + .8 * t * (1 - 1e-4)) / N if 0 < t < 1 else (k + t * .9999) / N; F[j, i] = f
def normals(P):
    a = np.gradient(P, axis=0); b = np.gradient(P, axis=1); n = np.cross(b, a); return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)
def cavity(P, N, lim=1.):
    """dark where the surface is hollow, a little lighter where it stands out, at two sizes; it follows every fold by itself"""
    o = 0
    for s, k in ((2.2, 1.0), (7., .33)): B = np.stack([cv2.GaussianBlur(P[..., i], (0, 0), s) for i in range(3)], -1); o = o + k * ((B - P) * N).sum(-1)
    return o
def rot(y, p, r):
    """yaw to picture right, pitch up, roll, in degrees"""; y = -y
    y, p, r = map(math.radians, (y, p, r)); c, s = math.cos, math.sin
    return A_([[c(y), s(y), 0], [-s(y), c(y), 0], [0, 0, 1]]) @ A_([[1, 0, 0], [0, c(p), -s(p)], [0, s(p), c(p)]]) @ A_([[c(r), 0, s(r)], [0, 1, 0], [-s(r), 0, c(r)]])
