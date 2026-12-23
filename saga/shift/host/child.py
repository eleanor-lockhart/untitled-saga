"""The child: the Anarchist at about seven, 1.22 m. The mask is a grown person's and so is the cap; the shoulders are not. For M4 and M5 (and for anybody who needs them small).

    P = child.pose(at=(0, 0, 0), yaw=180, look=(0, -14, 0), open=.5, gaze=(0, -.8))     yaw 0 faces +y (180: a camera that looks along +y); look=(turn, nod, tilt): their left +, up +
    L = child.layer(cam, W, H, P, lights)        a layer like the others; registers 0 1 8 9 A, and E for the ring of the mouth and the skin behind the glass
    child.EYE(P) -> the point between their eyes"""
import sys, math, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from hkit import *
PLATE, BARREL, RIMG, RUBBER, ORING, SLOT, CAN, CANC, HOSE, CAPM, BANDM, SKIN, LID, LASH, WHITE, IRIS, PUPIL, NECK, SMOCK, BOOT, CATCH, HANDS = range(22)
RAMPS = {PLATE: [1, 8, 9, 10, 10, 10], BARREL: [0, 0, 1, 8], RIMG: [0, 1, 8, 9, 10, 10], RUBBER: [0, 0, 1, 1, 8], ORING: [14, 14], SLOT: [0, 0], CAN: [0, 0, 1, 8, 9], CANC: [0, 0, 1, 1, 8], HOSE: [0, 1, 8, 9, 9], CAPM: [0, 1, 1, 8, 8, 9], BANDM: [0, 1, 1, 8, 9, 9], SKIN: [0, 0, 14, 14], LID: [0, 0, 14, 14],
         LASH: [0, 0], WHITE: [0, 8, 9, 10, 10], IRIS: [0, 0, 1], PUPIL: [0, 0], NECK: [0, 0, 1], SMOCK: [0, 1, 8, 8, 9, 9], BOOT: [0, 0, 1, 8], CATCH: [10, 10], HANDS: [0, 0, 14, 14]}
SK = .1165; NC = 80
LX, LZ, LR_, TILT, LY = .345, .0, .262, .13, .735
def pose(at=(0, 0, 0), yaw=180., look=(0, 0, 0), open=.6, gaze=(0, 0), brow=.5, breath=0., px=0., scale=1.):
    P = np.zeros(NC); a = math.radians(yaw - 180); P[0:3] = at; P[3:6] = math.cos(a), math.sin(a), scale; ya, ni, ti = (math.radians(q) for q in look); F = np.array([math.sin(ya) * math.cos(ni), -math.cos(ya) * math.cos(ni), math.sin(ni)]); X = np.array([math.cos(ya), math.sin(ya), 0.]); U = np.cross(F, X); U = U if U[2] > 0 else -U
    X, U = X * math.cos(ti) + U * math.sin(ti), U * math.cos(ti) - X * math.sin(ti); piv = np.array([0., .012, 1.015 + .004 * breath]); P[6:9] = piv + U * .118 + F * .018; P[9:12] = X; P[12:15] = F; P[15:18] = U; P[18] = open; P[19] = px; P[20] = gaze[0] * .078; P[21] = gaze[1] * .062; P[22] = brow; P[23] = breath; return P
def EYE(P): p = P[6:9] + P[12:15] * SK * .75; c, s = P[3], P[4]; return P[:3] + P[5] * np.array([p[0] * c - p[1] * s, p[0] * s + p[1] * c, p[2]])
@njit(fastmath=True)
def _lens(ax, y, z): c, s = math.cos(TILT), math.sin(TILT); u, w = ax - LX, y - LY; return u * c - w * s, z - LZ, u * s + w * c
@njit(fastmath=True)
def _shell(X, Y, Z): d = ell(X, Y - .02, Z - .16, .70, .84, .80); return smin(d, ell(X, Y - .16, Z + .42, .52, .66, .62), .35)
@njit(fastmath=True)
def _tilt(P): return .10 - .42 * P[22]
@njit(fastmath=True)
def _face(X, Y, Z, P):
    ax = abs(X); d = ell(X, Y - .10, Z + .02, .60, .60, .80); d = smin(d, ell(ax - .40, Y - .47, Z + .20, .19, .20, .15), .14); d = smax(d, -ell(ax - .285, Y - .84, Z - .025, .20, .19, .135), .10)
    d = smin(d, cap(ax, Y, Z, .08, .69, .185 + .075 * P[22], .49, .50, .205 - .035 * P[22], .064, .05), .09); d = smin(d, cap(X, Y, Z, 0., .70, .12, 0., .86, -.22, .055, .075), .07); m = SKIN
    ex, ey, ez = ax - .285, Y - .585, Z - .028; r = ln(ex, ey, ez); q = clamp(1 - (ex / .168) ** 2, 0., 1.) ** .7; gz = P[21]; top = -.060 + .150 * P[18] + .40 * gz * P[18]; lid = r - .171; up = ez - top * q - _tilt(P) * ex * q; dn = -ez - .060 * q - .10 * ex * q + .10 * gz; lid = max(lid, min(min(-up, -dn), ey))
    if lid < d: d = lid; m = LID
    if r - .155 < d:
        d = r - .155; m = WHITE; qx = ex - P[20] * (1. if X > 0 else -1.); qz = ez - gz; rr = math.hypot(qx, qz)
        if rr < .092: m = IRIS                                                                             # a child's eyes: more of the dark, less of the white
        if rr < .044: m = PUPIL
    return d, m
CS = 1.26                                                                                              # how much too large the cap is
@njit(fastmath=True)
def _edge(X, Y, Z): return (Z - .085 - .40 * (Y - .1) - .05 * X) * .92
@njit(fastmath=True)
def _gear(X, Y, Z, P):
    ax = abs(X); base = _shell(X, Y, Z); m = RUBBER; u, v, w = _lens(ax, Y, Z); r = math.hypot(u, v)
    d = smax(base - .010, -(Y - .04 - .10 * Z), .06); d = smax(d, -(Z + .93), .05); c, s = math.cos(.27), math.sin(.27); al = (Y - .55) * c - (Z + .44) * s; pv = (Y - .55) * s + (Z + .44) * c; rr = math.hypot(X, pv)
    q = smax((rr - (.355 - .37 * al)) * .93, max(al - .44, -al - .10), .05); d = smin(d, q, .15); d = smax(d, -max(r - LR_ + .03, -(w + .30)), .02)
    p = base - .062 - .035 * math.exp(-((Z - .34) / .26) ** 2 - (X / .50) ** 2); low = .035 - .15 * clamp((.13 - ax) / .10, 0., 1.) - .05 * clamp((ax - .50) / .28, 0., 1.); p = smax(p, low - Z, .030); p = smax(p, Z - .95, .04); p = max(p, -(base + .01)); p = smax(p, .02 - Y, .03); p = smax(p, -(r - LR_ - .036), .018)
    if p < d: d = p; m = PLATE
    b = max(abs(r - LR_) - .024, abs(w + .040) - .175) - .008
    if b < d: d = b; m = BARREL
    b = max(r - LR_, abs(w + .30) - .06)
    if b < d: d = b; m = NECK
    b = math.hypot(max(abs(r - LR_ - .002) - .024, 0.), max(abs(w - .145) - .016, 0.)) - .016
    if b < d: d = b; m = RIMG
    b = math.hypot(max(abs(rr - .172) - .020, 0.), max(abs(al - .470) - .050, 0.)) - .014
    if b < d: d = b; m = ORING
    b = max(rr - .165, abs(al - .468) - .016)
    if b < d: d = b; m = SLOT
    fx, fy, fz = ax - .485, Y - .50, Z + .50; n0, n1, n2 = .72, .64, -.27; wf = fx * n0 + fy * n1 + fz * n2; rf = math.sqrt(max(fx * fx + fy * fy + fz * fz - wf * wf, 0.)); b = math.hypot(max(rf - .185, 0.), max(abs(wf - .07) - .085, 0.)) - .03; b = max(b, -max(abs(rf - .135) - .010, .165 - wf))
    if b < d: d = b; m = CAN if rf > .135 else CANC
    # the cap: somebody else's. It comes down to the lenses, its band is folded twice, and there is too much of it on top
    e = _edge(X, Y, Z); k = ell(X, Y + .06, Z - .34, .80 * CS, .95 * CS, .86 * CS); k = smin(k, ell(X + .10, Y + .42, Z - 1.02, .62, .62, .46), .34); k = smin(k, ell(X, Y + .62, Z - .10, .70, .60, .70), .24); b = smax(k, -(e - .05), .05); m2 = CAPM; g = smax(k - .070, abs(e - .170) - .165, .07)
    if g < b: b = g; m2 = BANDM
    if b < d: d = b; m = m2
    b = smax(ell(X, Y + .10, Z - .16, .715, .87, .80), Y - .30, .05); b = smin(b, ell(X, Y + .16, Z + .40, .50, .58, .50), .25)
    if b < d: d = b; m = NECK
    if r < LR_ + .03 and w < .20:
        f, mm = _face(X, Y, Z, P); f = max(f, r - LR_ + .018)
        if f < d: d = f; m = mm
    return d, m
@njit(fastmath=True)
def _hose(X, Y, Z):
    """one hose, from the filter on their left cheek, out and down in front of the chest, where it goes into the smock. Skull units"""
    d = 1e9; at = 0.; x0, y0, z0 = .585, .56, -.565; L = 0.; n = 14
    for k in range(1, n + 1):
        t = k / n; x1 = .585 + .30 * math.sin(math.pi * min(t * 1.25, 1.)) - .30 * t * t; y1 = .56 + .34 * math.sin(math.pi * min(t * .8, 1.)) - .08 * t; z1 = -.565 - 1.85 * t + .10 * math.sin(math.pi * t)
        ux, uy, uz = x1 - x0, y1 - y0, z1 - z0; l = ln(ux, uy, uz); h = clamp(((X - x0) * ux + (Y - y0) * uy + (Z - z0) * uz) / (l * l), 0., 1.); q = ln(X - x0 - ux * h, Y - y0 - uy * h, Z - z0 - uz * h)
        if q < d: d = q; at = L + h * l
        L += l; x0 = x1; y0 = y1; z0 = z1
    return d - .120 - .014 * math.sin(at * 2 * math.pi / .115), at
@njit(fastmath=True)
def kid(x, y, z, P):
    x -= P[0]; y -= P[1]; z = (z - P[2]) / P[5]; x, y = (x * P[3] + y * P[4]) / P[5], (-x * P[4] + y * P[3]) / P[5]; sc = P[5]; far = cap(x, y, z, 0., 0., .2, 0., -.02, 1.16, .24, .24)
    if far > .2: return far * sc, SMOCK
    d = 1e9; m = SMOCK; ax = abs(x); br = P[23] * .003
    a = math.atan2(x, -y); k = clamp((.86 - z) / .5, 0., 1.); f = .010 * math.sin(a * 6 + 1.1 + .8 * math.sin(z * 5)) * k
    t = cap(x, y, z, 0., .0, .86, 0., .01, .42, .084 + br, .160) + f; t = smin(t, ell(x, y, z - .930 - br, .128, .080, .070), .06); t = max(t, .335 - z)
    e = cap(ax, y, z, .108, .0, .925 + br, .152, -.012, .735, .050, .046); e = smin(e, cap(ax, y, z, .152, -.012, .735, .160, -.075, .560, .047, .040), .03); e = max(e, .545 - z); t = smin(t, e, .022)
    t = smin(t, max(cap(x, y, z, 0., .005, .95, 0., .005, 1.01, .072, .064), z - 1.005), .02) * .9            # a collar that stands
    if t < d: d = t; m = SMOCK
    t = cap(x, y, z, 0., .010, .97, P[6] - P[12] * .03, P[7] - P[13] * .03, P[8] - .05, .058, .056)
    if t < d: d = t; m = NECK
    if z < .62:
        b = ell(ax - .163, y + .092, z - .515, .026, .030, .044)
        if b < d: d = b; m = HANDS
        b = cap(ax, y, z, .068, .01, .40, .072, .01, .10, .052, .050); b = min(b, max(cap(ax, y, z, .074, .005, .045, .082, -.105, .038, .050, .042), .0 - z))
        if b < d: d = b; m = BOOT
    hx, hy, hz = x - P[6], y - P[7], z - P[8]; X, Y, Z = (hx * P[9] + hy * P[10] + hz * P[11]) / SK, (hx * P[12] + hy * P[13] + hz * P[14]) / SK, (hx * P[15] + hy * P[16] + hz * P[17]) / SK; q = min(ln(X, Y - .02, Z - .18) - 1.62, cap(X, Y, Z, .7, .7, -.6, .4, .6, -2.4, .30, .30))
    if q > .3: d = min(d, q * SK)
    else:
        t, mm = _gear(X, Y, Z, P); t *= SK * .88
        if t < d: d = t; m = mm
        q, at = _hose(X, Y, Z); q *= SK * .85
        if q < d: d = q; m = HOSE
    return d * sc, m
@njit(fastmath=True)
def _skull(x, y, z, P):
    x -= P[0]; y -= P[1]; z = (z - P[2]) / P[5]; x, y = (x * P[3] + y * P[4]) / P[5], (-x * P[4] + y * P[3]) / P[5]; hx, hy, hz = x - P[6], y - P[7], z - P[8]; return x, y, z, (hx * P[9] + hy * P[10] + hz * P[11]) / SK, (hx * P[12] + hy * P[13] + hz * P[14]) / SK, (hx * P[15] + hy * P[16] + hz * P[17]) / SK
@njit(fastmath=True)
def paint(wx, wy, wz, nx, ny, nz, m, P):
    x, y, z, X, Y, Z = _skull(wx, wy, wz, P); ax = abs(X); px = P[19] / SK
    if m == PLATE: return m, (.60 if ax < max(.0055, .5 * px) and Z < .9 else 1.)
    if m == SLOT:
        c, s = math.cos(.27), math.sin(.27); pv = (Y - .55) * s + (Z + .44) * c; q = X * math.cos(.33) + pv * math.sin(.33); t = -X * math.sin(.33) + pv * math.cos(.33); k = clamp(math.floor(q / .104 + .5), -1., 1.); return (SLOT if math.hypot(q - k * .104, max(abs(t) - .066, 0.)) < .022 else ORING), 1.
    if m in (CAPM, BANDM):
        a = math.atan2(X, Y + .12); s = .84 + .16 * math.sin(a * 46); e = _edge(X, Y, Z)
        if m == CAPM and e < .40: s *= .45 + .55 * clamp((e - .33) / .07, 0., 1.)
        return m, s
    if m == LID:
        ex, ez = ax - .285, Z - .028; q = clamp(1 - (ex / .168) ** 2, 0., 1.) ** .7; up = ez - (-.060 + .150 * P[18] + .40 * P[21] * P[18]) * q - _tilt(P) * ex * q
        if -.004 < up < max(.022, 1.2 * px) and abs(ex) < .172: return LASH, 1.
        return m, 1. if up > 0 else .80
    if m in (WHITE, IRIS, PUPIL):
        qx, qz = X - (.285 if X > 0 else -.285) - P[20] + .030, Z - .028 - P[21] - .034
        if m != WHITE and math.hypot(qx, qz) < max(.020, 1.1 * px): return CATCH, 1.
        return m, 1.
    if m == SMOCK:
        s = 1.; q = z
        if abs(x) < max(.0022, .5 * P[19]) and y < 0 and z < .95: s = .35                                   # where it buttons
        k = math.floor((z - .5) / .10 + .5)
        if y < 0 and 0 <= k < 5 and math.hypot(x - .017, z - .5 - k * .10) < .0085: s = .10
        if abs(z - .385) < .0025: s = .5
        return m, s
    return m, 1.
@njit(fastmath=True)
def phase(wx, wy, wz, nx, ny, nz, m, P):
    x, y, z, X, Y, Z = _skull(wx, wy, wz, P); ax = abs(X)
    if m == PLATE: return (Z - .30 * Y + .30 * X * X) * 30
    if m in (CAPM, BANDM): return math.atan2(X, Y + .12) * 46 / (2 * math.pi) * 2
    if m in (BARREL, RIMG): u, v, w = _lens(ax, Y, Z); return math.atan2(v, u) * 9
    if m == ORING: return math.atan2(Z + .56, X) * 9
    if m == HOSE: return _hose(X, Y, Z)[1] / .115 * 2 + .25
    if m in (SKIN, LID): return (Z - .42 * Y + .1 * ax) * 40
    if m == SMOCK: return z * 95 + .6 * math.sin(math.atan2(x, -y) * 6)
    if m in (BOOT, HANDS): return z * 130
    return (Z + .45 * Y) * 34
@njit(fastmath=True)
def _in_there(wx, wy, wz, nx, ny, nz, m, P):
    """the light behind the glass: soft, from in front"""
    if m in (SKIN, LID, WHITE, IRIS, PUPIL, LASH, CATCH):
        f = nx * (P[12] * P[3] - P[13] * P[4]) + ny * (P[12] * P[4] + P[13] * P[3]) + nz * P[14]; return (.50 + .40 * max(f, 0.)) * (1.25 if m == WHITE else .92)
    return 0.
def layer(cam, W, H, P, lights=(), ramps=RAMPS, ss=2, amb=.14, pitch=6.5, levels=None, eyes=1., far=80., **kw):
    C = np.asarray(cam.row() if hasattr(cam, 'row') else cam, float); P = P.copy(); P[19] = np.linalg.norm(EYE(P) - C[:3]) / C[12] / W if P[19] == 0 else P[19]
    S = see(kid, phase, W, H, C, P, lights, ss=ss, far=far, own=_in_there, paint=paint, aos=.03, **kw); T = S.tone(levels, amb, eyes); L = S.cut(ramps, T, pitch); L.S = S; L.P = P; return L
if __name__ == '__main__':
    import time; W = int(sys.argv[1]) if len(sys.argv) > 1 else 640; H = W * 9 // 16; out = ROOT / 'out/shift/wip/host'; t = time.time(); ims = []; lt = [light(0, (-.6, -.9, .7), .85, -1), light(0, (.9, .2, .3), .5, -1)]
    for cam, P in ((Cam((.0, -4, .75), (0, 0, .66), 60), pose(look=(0, -14, 0), open=.42, gaze=(0, -.9))), (Cam((0, -3.2, 1.10), (0, 0, 1.0), 110), pose(look=(0, -14, 0), open=.42, gaze=(0, -.9))), (Cam((0, -3.2, 1.10), (0, 0, 1.0), 110), pose(look=(0, 3, 0), open=.95, gaze=(0, .12)))):
        L = layer(cam, W, H, P, lt); im = L.img.copy(); im[L.M < 0] = LIN[14] * .8; ims.append(burin.down(im, L.ss)); print('%.1f s' % (time.time() - t))
    save(out / 'child.png', np.vstack(ims))
