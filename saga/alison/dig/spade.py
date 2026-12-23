"""D1: the electric spade. A pole, a tread, a fork of two steel arms, and between them a sheet of electricity."""
from digkit import *
BL, BW = .30, .115                                                                        # the blade: length, half-width
BITE, BITE2, COVER = 1.2, 2.6, 3.6
# P: 0-2 tread (top of the blade), 3-5 down the blade, 6-8 its face, 9-11 across; 12 load 0..1, 13 depth of hole 1, 14 hole 2, 15-17 stamping foot, 18-20 its heel-to-toe, 21 how hot the cut is, 22 heave of the ground before the spade, 23 how deep the blade is
@njit(fastmath=True, inline='always')
def outline(u, v):
    """inside the blade < 0. u across, v down from the tread"""
    w = BW * (1. if v < .55 * BL else math.sqrt(max(1 - ((v - .55 * BL) / (.45 * BL)) ** 2, 0.)))
    return max(max(abs(u) - w, -v), v - BL) if v < .55 * BL else (math.sqrt((u / BW) ** 2 + ((v - .55 * BL) / (.45 * BL)) ** 2) - 1) * BW
@njit(fastmath=True, inline='always')
def bow(u): return .035 * (1 - (u / BW) ** 2) - .02                                           # the blade is bent: from above its cut is an arc
GN, GX, GY, GS = 1024, -1.15, -.95, 2.3 / 1024                                                # the ground near us is worked out once a frame, on a grid that lies in P from 24 on
@njit(fastmath=True)
def soil(x, y, P):
    u, v = (x - GX) / GS, (y - GY) / GS
    if u < 1 or v < 1 or u > GN - 2 or v > GN - 2: return .030 * vn(x * 5 + 3, y * 5) + .009 * vn(x * 13, y * 13 + 7) - .025
    i, j = int(u + .5), int(v + .5); a, b = u - i, v - j; a0, a1, a2 = .5 * (.5 - a) ** 2, .75 - a * a, .5 * (.5 + a) ** 2; o = 24 + (j - 1) * GN + i; s = 0.
    for w in (.5 * (.5 - b) ** 2, .75 - b * b, .5 * (.5 + b) ** 2): s += w * (a0 * P[o - 1] + a1 * P[o] + a2 * P[o + 1]); o += GN
    return s
@njit(parallel=True, fastmath=True)
def lay(P):
    for j in prange(GN):
        for i in range(GN): P[24 + j * GN + i] = soil_(GX + i * GS, GY + j * GS, P)
@njit(fastmath=True)
def soil_(x, y, P):
    z = .030 * vn(x * 5 + 3, y * 5) + .018 * vn(x * 13, y * 13 + 7) + .007 * vn(x * 37, y * 37) - .03
    a = math.sqrt((x / .17) ** 2 + ((y + .08) / .13) ** 2) + .25 * (vn(x * 21, y * 21 + 3) - .5); z -= (P[13] * .13 + P[14] * .10) * clamp((1.12 - a) * 3.2, 0., 1.)       # what has been taken out
    r = math.sqrt((x / .24) ** 2 + ((y + .06) / .24) ** 2); z += .045 * math.exp(-((r - 1.05) / .22) ** 2) * (.35 + .65 * P[13]) * (.4 + 1.2 * vn(x * 17 + 9, y * 17))                 # and what fell beside it
    z += P[22] * .10 * math.exp(-(x / .13) ** 2 - ((y + .10) / .10) ** 2) * (.4 + 1.1 * vn(x * 25, y * 25))
    s = (x + .62) ** 2 + (y - .05) ** 2; z += .16 * math.exp(-s / .035) * (.8 + .4 * vn(x * 19, y * 19)); return z
@njit(fastmath=True, inline='always')
def loc(x, y, z, P): x -= P[0]; y -= P[1]; z -= P[2]; return x * P[9] + y * P[10] + z * P[11], x * P[3] + y * P[4] + z * P[5], x * P[6] + y * P[7] + z * P[8]
@njit(fastmath=True)
def boot(x, y, z, ax, ay, az, dy, dz, hx, hy, hz):
    """a work boot whose ball stands at a, toe pointing (0, dy, dz), leg up to h"""
    X, Y, Z = x - ax, y - ay, z - az; u = Y * dy + Z * dz; v = Z * dy - Y * dz; v = -v if dy < 0 else v          # u toward the toe, v up
    sole = max(box(X, u + .075, v - .016, .052 + .008 * math.sin(clamp((u + .19) * 14, 0., 3.1)), .150, .017, .012), 0.) if False else box(X, u + .075, v - .016, .054, .150, .017, .012)
    sole = max(sole, -(box(X, u + .115, v - .0, .08, .022, .012, .004)))
    up = smin(ell(X, u - .010, v - .055, .050, .075, .047), cap(X, u, v, 0., -.17, .075, 0., -.03, .065, .046, .046), .05); an = cap(X, u, v, 0., -.17, .07, 0., -.185, .24, .050, .058); up = smin(up, an, .05); up = max(up, .024 - v)
    lace = 1e9
    for k in range(4): q = cap(abs(X), u, v, 0., -.055 - .022 * k, .118 + .035 * k * (1 if k else 1), .036, -.075 - .022 * k, .100 + .035 * k, .0055, .005); lace = min(lace, q)
    d = min(sole, min(up, lace)); m = BOOT
    kx, ky, kz = (ax + hx) / 2, ay + .17 * -dy + (-.10), az + .52; q = cap(x, y, z, ax, ay - .18 * dy, az + .24 - .18 * dz * 0, kx, ky, kz, .072, .085); q = min(q, cap(x, y, z, kx, ky, kz, hx, hy, hz, .088, .125)) + .005 * math.sin(z * 34 + 3 * math.sin(x * 23 + z * 9))
    if q * .9 < d: d = q * .9; m = CLOTH
    return d, m
@njit(fastmath=True)
def scene(x, y, z, P):
    g = z - soil(x, y, P); d = g * (.45 if x * x + (y + .08) ** 2 < .09 else .86); m = EARTH
    if z > .14: d = max(d, (z - .13) * .9) if d < .1 else d
    u, v, w = loc(x, y, z, P)
    if P[23] > 0 and g < .05:                                                              # the cut, round the blade
        s = max(abs(w - bow(u)) - .009, abs(u) - BW - .006)
        if s < .02 and -s > -.02 and s < .004: m = CUTM; d = max(d, 0.) if d > 0 else d
    q = ln(u, v - .1, w) - .36
    if q > d or q > .25: d = min(d, max(q, .02)) if q > .25 else d
    if q <= .25:
        o = outline(u, v); b = max(o, abs(w - bow(u)) - .0035) * .8
        if b < d: d = b; m = BLADE
        f = max(abs(o + .002) - .0085, abs(w - bow(u)) - .008); f = max(f, v - .60 * BL) * .8                            # the steel arms
        if f < d: d = f; m = IRON
        f = box(u, v + .004, w - .004, BW + .016, .011, .021, .006); f = smin(f, cap(u, v, w, 0., .045, .012, 0., -.13, .0, .012, .024), .03); f = min(f, cyl(u, w, v + .115, .031, .012, .003)); f = min(f, cap(abs(u), v, w, .06, .0, .0, .016, -.075, .0, .009, .009))
        if f < d: d = f; m = IRON
        if P[12] > .01:                                                                    # its load
            k = P[12]; e = (vn(u * 24 + 5, v * 24) + vn(v * 24 + 9, w * 24) + vn(w * 24, u * 24 + 4) - 1.5) * .040 + (vn(u * 62, v * 62) + vn(v * 62, w * 62 + 7) + vn(w * 62 + 3, u * 62) - 1.5) * .016; f = (ell(u, v - .150, w - .045 * k, .112, .128, .080 * k + .004) - e * k) * .62
            if f < d: d = f; m = EARTH
    q = math.sqrt(u * u + w * w) - .0175
    if v < -.05 and v > -1.4 and q < d: d = q; m = IRON
    if v < -.05:
        h = ln(u, v + .52, w) - .12                                                        # the lower hand
        if h < d:
            if h > .06: d = h
            else:
                h = 1e9
                for k in range(4): h = min(h, cap(u, v, w, -.030, -.485 - .024 * k, .024, .030, -.482 - .024 * k, .022, .0135, .0125))
                h = smin(h, ell(u + .030, v + .522, w - .0, .020, .055, .034), .02); h = smin(h, cap(u, v, w, -.02, -.52, -.03, -.05, -.60, -.26, .036, .05), .03)
                if h < d: d = h; m = GLOVE
    q = min(ln(x - P[15], y - P[16], z - P[17] - .1), 9.)
    if cap(x, y, z, P[15], P[16] - .05, P[17] + .05, P[15] + .03, .50, .92, .27, .20) > d: pass
    else:
        a, i = boot(x, y, z, P[15], P[16], P[17], P[19], P[20], P[15] + .03, .50, .92)
        if a < d: d = a; m = i
    if cap(x, y, z, -.235, .17, .05, -.13, .52, .92, .27, .20) < d:
        a, i = boot(x, y, z, -.235, .16, -.012, -1., 0., -.13, .52, .92)
        if a < d: d = a; m = i
    return d, m
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    if m == EARTH: return (z * .9 + .35 * y + .05 * math.sin(x * 14)) * 300 if nz < .75 else math.hypot(x, (y + .05)) * 190 + 1.4 * vn(x * 12, y * 12)
    if m == CLOTH: return z * 260 + 1.6 * math.sin(x * 30)
    if m == BOOT: return (z * .8 + y * .6) * 300
    u, v, w = loc(x, y, z, P)
    if m == GLOVE: return u * 500
    return v * 300 if abs(v) > .02 else u * 300
def spade_at(t):
    """tread, tilt of the pole toward the digger (degrees), swing about the upright, roll"""
    K = (0, (.02, .10, .50, 6, 0, 0)), (.16, (.02, .10, .52, 6, 0, 0)), (.66, (.03, .12, .665, 3, 4, 2)), (.98, (.03, .12, .690, 2, 5, 2)), (1.20, (0, -.01, .13, 11, 0, 0)), (1.46, (0, -.01, .125, 12, 0, 0)), (1.66, (0, -.01, .012, 12, 0, 0)), (1.80, (0, -.01, .010, 13, 0, 0)), (2.02, (0, -.03, .055, 46, 0, 0)), (2.16, (.01, -.03, .20, 72, 4, 4)), (2.32, (-.10, -.14, .31, 90, 24, 22)), (2.42, (-.08, -.02, .46, 50, 14, 12)), (2.52, (.0, .05, .46, 12, 2, 2)), (2.60, (0, .00, .055, 12, 0, 0)), (2.70, (0, .00, -.045, 13, 0, 0)), (2.76, (0, .00, -.05, 14, 0, 0)), (2.90, (0, -.03, .03, 54, 0, 0)), (2.99, (0, .02, .14, 74, 0, 0)), (3.10, (.0, -.15, .27, 94, 0, 0)), (3.26, (0, -.12, .33, 84, 0, 0))
    if .98 < t < 1.20: a, b = K[3][1], K[4][1]; q = ((t - .98) / .22) ** 2.4; return tuple(mix(i, j, q) for i, j in zip(a, b))                   # it falls, and stops dead
    if 2.52 < t < 2.60: a, b = K[12][1], K[13][1]; q = ((t - 2.52) / .08) ** 1.6; return tuple(mix(i, j, q) for i, j in zip(a, b))
    return keys(t, *K)
def frame_of(t):
    x, y, z, a, yaw, roll = spade_at(t); a, yaw, roll = np.radians((a, yaw, roll)); b = np.array([0, -math.sin(a), -math.cos(a)]); n = np.array([0, -math.cos(a), math.sin(a)]); s = np.array([1., 0, 0]); R = spin(np.array([[0, 0, 1.]]), np.array([yaw]))[0] @ spin(np.array([[0, 1., 0]]), np.array([roll]))[0]; return np.array([x, y, z]), R @ b, R @ n, R @ s
def pars(t):
    P = np.zeros(24 + GN * GN); o, b, n, s = frame_of(t); P[0:3], P[3:6], P[6:9], P[9:12] = o, b, n, s
    P[12] = max(sm(1.84, 2.02, t) * (t < 2.29), sm(2.77, 2.90, t) * (t < 3.08)); P[13] = sm(1.86, 2.1, t); P[14] = sm(2.78, 2.96, t); P[22] = max(sm(1.2, 1.24, t) * .25, 0) * (t < 1.84) + sm(1.60, 1.90, t) * .5 * (1 - sm(1.92, 2.06, t)) + sm(2.62, 2.8, t) * .8 * (1 - sm(2.82, 2.94, t))
    tr = o + s * .062 - n * .045 + np.array([0, .02, .012]); air = np.array([.21, .17, -.005])                                                 # their other foot: on the ground, on the tread, stamps
    on = keys(t, (0, 0.), (1.26, 0.), (1.42, 1.), (1.84, 1.), (2.0, 0.), (2.60, 0.), (2.68, 1.), (2.76, 1.), (2.90, 0.)); lift = .10 * math.sin(math.pi * on) if on < 1 else 0; f = air + (tr - air) * on; P[15:18] = f + np.array([0, 0, lift + .035 * sm(1.42, 1.5, t) * (1 - sm(1.52, 1.6, t))]); e = math.radians(-8 * on); P[19], P[20] = -math.cos(e), math.sin(e)
    P[23] = 1. if (1.19 < t < 2.04 or 2.59 < t < 2.92) else 0.; lay(P); return P
def load_cloud(seed, n, t):
    r = np.random.default_rng(seed); o, b, nn, s = frame_of(t); q = r.normal(size=(n, 3)); q /= np.linalg.norm(q, axis=1, keepdims=True); q *= r.random((n, 1)) ** .4; return o + b * .15 + nn * .05 + (q[:, :1] * .115) * s + (q[:, 1:2] * .13) * b + (q[:, 2:] * .07) * nn, r
EYE, LOOK, MM = np.array([.07, -1.00, .40]), np.array([.0, 0, .150]), 26
def _throws():
    out = []
    p, r = load_cloud(1, 210, 2.29); v = np.array([-1.5, -2.3, 1.45]) + r.normal(size=(210, 3)) * (.42, .42, .5); v[:60] *= r.uniform(.3, .8, (60, 1)); out.append(Clods(1, p, v, .006 + .024 * r.random(210) ** 2.6, 2.29, floor=-.01))
    for i, (t0, n, up) in enumerate(((1.2, 90, 1.5), (1.60, 60, 1.0), (2.6, 110, 1.7), (1.98, 70, .7), (2.86, 80, .8))):               # what the blows spit out
        r = np.random.default_rng(40 + i); a = r.uniform(0, 2 * math.pi, n); p = np.c_[r.uniform(-.12, .12, n), -.02 + r.uniform(-.03, .02, n) - (.08 if up < .9 else 0), np.zeros(n)]; v = np.c_[np.cos(a) * r.uniform(.2, 1.1, n), -abs(np.sin(a)) * r.uniform(.2, 1.3, n), r.uniform(.4, 1.9, n) * up]; out.append(Clods(40 + i, p, v, .003 + .011 * r.random(n) ** 3, t0, floor=-.005))
    p, r = load_cloud(9, 150, 3.08); v = np.array([0, -2.6, 1.15]) + r.normal(size=(150, 3)) * (.8, .5, .6); out.append(Clods(9, p, v, .006 + .02 * r.random(150) ** 2, 3.08))
    return out
THROWS = _throws()
def _lens():
    """the last load: every lump goes to its own place on the glass and stays"""
    r = np.random.default_rng(77); n = 92; g = np.array([(i, j) for j in np.linspace(-.5, .5, 6) for i in np.linspace(-.54, .54, 10)]); u = np.r_[g + r.uniform(-.05, .05, g.shape), r.uniform(-.5, .5, (n - 60, 2))]; ta = np.r_[r.permutation(np.linspace(3.37, 3.585, 60) ), r.uniform(3.36, 3.56, n - 60)]; p, _ = load_cloud(10, n, 3.08); return u, ta, p, Clods(78, p, np.zeros((n, 3)), np.r_[np.full(60, .0215), r.uniform(.008, .02, n - 60)], 3.08)
LENS = _lens()
def lens_tris(cam, t):
    u, ta, p, C = LENS
    if t < 3.08: return np.zeros((0, 3, 3))
    d = .16; to = cam.eye + d * (cam.f + (cam.r * u[:, :1] + cam.u * u[:, 1:] * .5625) * 36 / cam.mm); q = np.clip((t - 3.08) / (ta - 3.08), 0, 1)[:, None]; c = p + (to - p) * q ** .85 + np.array([0, 0, .03]) * 4 * q * (1 - q); a = np.minimum(t, ta) - 3.08; R = spin(C.ax, C.p + C.w * a); s = C.size * (1 + 1.0 * np.clip((t - ta) / .05, 0, 1)) * (.75 + .25 * q[:, 0]) * 1.15; return ((np.einsum('nij,nvj->nvi', R, C.shape) * s[:, None, None]) + c[:, None])[:, ICOF].reshape(-1, 3, 3)
def arcs(u, v, k, px):
    """0..1 on the sheet: its edge, and lightning that runs from the socket to the edge. k: which picture of it"""
    r = np.random.default_rng(1000 + k); o = np.where(v < .55 * BL, np.maximum(np.maximum(abs(u) - BW, -v), v - BL), (np.sqrt((u / BW) ** 2 + ((v - .55 * BL) / (.45 * BL)) ** 2) - 1) * BW)
    T = .40 + .12 * np.sin(v * 160 + 40 * np.interp(u, np.linspace(-BW, BW, 9), r.uniform(-.1, .1, 9)) * 10); T = np.maximum(T, np.clip(1.35 - np.abs(o + .006) / .010, 0, 1))
    for q in range(4):
        n = 13; vv = np.linspace(.01, BL, n); x0, x1 = r.uniform(-.02, .02), r.uniform(-1, 1) * BW * (.95 if q else .3); uu = x0 + (x1 - x0) * np.linspace(0, 1, n) ** .7 + r.normal(size=n) * .014; uu[0] = x0; d = np.abs(u - np.interp(v, vv, uu)) * .75; T = np.maximum(T, np.clip(1.5 - d / (.0032 if q else .006), 0, 1))
    return T
SPARKS = []
def sparks():
    if not SPARKS:
        from sparks import Sparks
        for i, (t0, t1, n) in enumerate(((1.2, None, 260), (1.58, 1.72, 80), (2.6, None, 300))): SPARKS.append(Sparks(60 + i, n, t0, t1, at=(0, -.03, .02), aim=(0, -.35, 1), cone=(78, 40), side=(1, 0, 0), speed=(.6, 4.2), life=(.10, .55), planes=[((0, 0, 0), (0, 0, 1))], size=.004))
    return SPARKS
PAL2 = burin.LIN.copy(); PAL2[14] = burin.LIN[12]; PAL2[13] = burin.LIN[4]
def D1(t, W, H, ss=2):
    if t >= COVER + .02: return np.zeros((H, W, 3), np.uint8) + (burin.SRGB[0] * 255 + .5).astype(np.uint8)
    k2 = int(t * 12 + 1e-6); hit = sum(a * math.exp(-(t - c) / .07) * (t >= c) for c, a in ((1.2, 1.), (1.66, .7), (2.6, 1.2))); j = math.cos(t * 24 * 2.6) * hit; cam = Cam(EYE + (0, 0, .012 * j), LOOK + (0, 0, .020 * j), MM, roll=.5 * j)
    P = pars(t); o, b, n, s = P[0:3], P[3:6], P[6:9], P[9:12]; mid = o + b * .16 + n * .10; bz = mid[2]; under = P[23] > 0; pw = .74 + .03 * math.sin(k2 * 2.4) + .22 * hit
    ld = P[12]; lp = (np.array([o[0], o[1] - .19, .13]) * (1 - ld) + (o + b * .40 + n * .22) * ld) if under or ld > 0 else mid; lp[2] = max(lp[2], .13); pw *= 1 + .22 * ld                          # where its light comes out: over the cut, or past the end of what it carries
    lights = [light(0, (-.45, .80, .40), .85, -1), light(0, (-.75, -.45, .5), .30, -1, skip=-2), light(1, lp, pw * (.72 if under else .80), 12, .30 if under else .34, skip=BLADE)]
    B = trace(scene, phase, cam, W, H, P, lights, ss, far=14., amb=.05); L = np.array(lights)
    V = [C.tris(t) for C in THROWS] + [lens_tris(cam, t)]; dark = 1 - sm(3.52, 3.60, t); lens = V.pop(); tris(B, cam, np.concatenate(V), EARTH, lights, amb=.10, freq=700.); tris(B, cam, lens, EARTH, [light(0, (-.5, .5, .7), 1.05 * dark, -1), light(1, o + b * .1 + np.array([0, -.25, -.1]), 1.5 * dark, 12, .30)], amb=.05, freq=700.)
    h, w = B.M.shape; y = (np.mgrid[:h, :w][0] + .5) / h; sky = B.M < 0; hz = .5 - (cam.f[2] / math.hypot(cam.f[0], cam.f[1])) * -1 * 0 - 0; hy = .5 + (cam.f[2] / math.hypot(cam.f[0], cam.f[1])) * cam.mm / 36 * W / H; B.M[sky] = SKYM; B.T[sky] = np.clip(1.02 - (hy - y[sky]) * 5.0, 0, 1); B.F[sky] = y[sky] * 1080 / 6.5
    far = (B.M == EARTH) & (B.Z > 1.9); B.T[far] *= np.clip(1.9 / B.Z[far], 0, 1) ** 1.2
    bl = B.M == BLADE; jj, ii, p = world(B, cam, bl); q = p - o; B.T[jj, ii] = arcs(q @ s, q @ b, k2, 0); B.M[B.M == CUTM] = CUTM; B.T[B.M == CUTM] = .85; img = ink(B)
    for S in sparks(): S._ink(img, PAL2, cam, t, B.Z, 1.4 / 24, (.35, .8), 5., 1.)
    g = np.where(bl, .55, 0.) + np.where(B.M == CUTM, 1.3, 0.); glow(img, g, 12, ss, H, (.55 + .5 * hit) * (dark if t > 3.3 else 1)); return burin.down(img, ss)
