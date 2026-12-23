"""D7: bones. A lamp on a cable goes down between them, and its light turns once. Ribs, or fingers, or rings: nobody sees the whole. D6: the mouth of the hole from below, and the lamp that comes."""
from digkit import *
NB = 9
# P: 0-2 the lamp, 3 which way its light looks
@njit(fastmath=True)
def rib(x, y, z, k):
    """one of them. It rises from the dark on the left, goes over, and comes down to a tip; two joints"""
    yy = y - (6. + 7.5 * k) - .8 * math.sin(k * 2.3); s = 1. + .10 * math.sin(k * 1.9); X, Zz = x + 1.5 - 1.1 * math.sin(k * 1.3), z + 1.; R = 11.5 * s
    r = math.sqrt(X * X + Zz * Zz); a = math.atan2(Zz, -X)                               # 0 at the left, pi/2 at the top, pi at the right
    far = math.sqrt((r - R) ** 2 + (yy * .82) ** 2) - 2.2
    if far > .8: return far * .9
    a0 = 2.32 + .16 * math.sin(k * 2.9)                                                   # where it ends
    aa = clamp(a, -1.1, a0); px, pz = -R * math.cos(aa), R * math.sin(aa); d = math.sqrt((X - px) ** 2 + (Zz - pz) ** 2 + (yy * .82) ** 2)
    u = (aa + 1.1) / (a0 + 1.1); th = 1.62 - 1.12 * u ** 1.6
    for q in (.42, .70, .885): e = (u - q) / .035; th += .42 * (1 - .55 * u) * math.exp(-e * e) - .15 * math.exp(-(e * 3.4) ** 2)                    # the joints: a swelling, and a seam in it
    th += .05 * math.sin(math.atan2(yy, r - R) * 3 + k) ; return (d - th) * .78
@njit(fastmath=True)
def bones(x, y, z, P):
    d = 1e9; m = BONE; k0 = int(clamp(math.floor((y - 6.) / 7.5 + .5), 0., 8.))
    for k in range(max(k0 - 1, 0), min(k0 + 2, NB)): d = min(d, rib(x, y, z, k))
    q = z + 9.5; q = q * .8 if q > 1. else (z + 11. - 1.2 * vn(x * .15, y * .15) - .3 * vn(x * .7, y * .7)) * .8
    if q < d: d = q; m = EARTH
    q = 15.5 - abs(x + 1.5); q = q if q > 1. else q + 1.2 * vn(y * .2, z * .2)
    e = 9.0 + 7.5 * NB - y; e = e if e > 1. else e + 2. * vn(x * .13, z * .13); q = min(q, e) * .75
    if q < d: d = q; m = EARTH
    if math.hypot(x - P[0], y - P[1]) < d and z > P[2]: d = max(math.hypot(x - P[0], y - P[1]) - .03, .0); m = IRON if d < .02 else m
    q = ln(x - P[0], y - P[1], z - P[2]) - .30
    if q < d: d = q; m = LAMP
    return d, m
@njit(fastmath=True)
def bphase(x, y, z, nx, ny, nz, m, P):
    if m == BONE:
        k = clamp(math.floor((y - 6.) / 7.5 + .5), 0., 8.); X, Zz = x + 1.5 - 1.1 * math.sin(k * 1.3), z + 1.; return math.atan2(Zz, -X) * 95 + 1.2 * math.sin(y * 1.3)
    return z * 5 if nz < .6 else math.hypot(x, y) * 5
def D7(t, W, H, ss=2):
    z = mix(9., -1.5, min(t / 3., 1) ** .8); sw = .5 * math.sin(t * 1.6); p = np.array([1.6 + sw, 17., z]); cam = Cam((4.8, -9., -5.5), (-.6, 16., 1.8), 24)
    a = math.radians(keys(t, (0, 15.), (.70, 15.), (1.35, 95.), (1.9, 168.), (2.45, 222.), (3.2, 232.))); on = keys(t, (.62, 0.), (.80, 1.), (4, 1.)); d = np.array([math.cos(a), math.sin(a), .30]); L = [light(1, p, 2.7 * on, -1, 17., d, (30 + 8 * sm(1.6, 2.4, t), 62 + 14 * sm(1.6, 2.4, t)), skip=LAMP), light(1, p, .42, -1, 3.2, skip=LAMP)]
    B = trace(bones, bphase, cam, W, H, [*p, a], L, ss, far=110., amb=.012); B.K[:] = -1; far = B.Z > 40; B.T[far] *= .8; img = ink(B); glow(img, (B.M == LAMP) * 1., 10, ss, H, .8, ((6, .9), (20, .5), (90, .5))); return burin.down(img, ss)
# ------------------------------------------------------------------ D6
@njit(fastmath=True)
def lampd(x, y, z, P):
    """a work lamp on a cable, in the axes of a camera that looks up the shaft: y is up the shaft. Glass, a cage, a hood, a hook"""
    X, Y, Z = x - P[0], y - P[1], z - P[2]; c, s = math.cos(P[3]), math.sin(P[3]); X, Y = X * c - Y * s, X * s + Y * c; c, s = math.cos(P[4]), math.sin(P[4]); Z, Y = Z * c - Y * s, Z * s + Y * c; r = math.hypot(X, Z)
    if ln(X, Y - .05, Z) > .5: return ln(X, Y - .05, Z) - .4, IRON
    d = cap(X, Y, Z, 0., -.045, 0., 0., .05, 0., .062, .062); m = LAMP
    a = math.atan2(Z, X) + P[5]; k = 2 * math.pi / 6; a -= k * math.floor(a / k + .5); u, v = r * math.cos(a), r * math.sin(a); q = max(math.hypot(u - .098, v) - .0075, abs(Y) - .085); e = max(math.hypot(math.hypot(u, Y + .078) - .064, v) - .0075, -Y - .3); q = min(q, max(e, .064 - u)); q = min(q, math.hypot(r - .098, Y - .0) - .007); q = min(q, math.hypot(r - .062, Y + .128) - .010); q = min(q, max(math.hypot(Y + .10, v) - .0075, max(.06 - u, u - .10)))
    if q < d: d = q; m = IRON
    q = max(abs(r - .115 + .55 * (Y - .09)) - .006, abs(Y - .115) - .045) * .8; q = min(q, cyl(X, Z, Y - .185, .045, .035, .006)); q = min(q, math.hypot(math.hypot(X, Y - .25) - .03, Z) - .007)
    if q < d: d = q; m = IRON
    q = math.hypot(X, Z) - .008
    if Y > .27 and q < d: d = q; m = IRON
    return d * .9, m
@njit(fastmath=True)
def lampp(x, y, z, nx, ny, nz, m, P): return (y - P[1]) * 260
def D6(t, W, H, ss=2):
    """straight up the shaft: a hole in the dark that opens, heads round it, a lamp that comes down past us"""
    t2 = two(t); h, w = H * ss, W * ss; j, i = np.mgrid[:h, :w].astype(np.float32); x, y = (i + .5) / w - .5, (h / 2 - j - .5) / w; cx, cy = -.045, .045; B = blank(W, H, ss); x, y = x - cx, y - cy; r = np.hypot(x, y) + 1e-6; a = np.arctan2(y, x); op = keys(t, (0, 0.), (.55, .0), (.66, .16), (.80, .22), (.92, .60), (1.12, .92), (1.5, 1.), (4, 1.03))
    rag = lambda s: .016 * np.sin(a * 3 + s) + .011 * np.sin(a * 5 + 2.6 * s) + .005 * np.sin(a * 11 + s * 3) + .0025 * np.sin(a * 29 + s); edge = .150 * op + rag(1.) * min(op * 2, 1) if op > 0 else np.full_like(r, -1.); inside = r < edge; lp = keys(t, (1.38, 0.), (1.5, .02), (3.0, 1.)); D = 8. * (.62 / 8.) ** (lp ** 1.25)      # how far up the lamp still is, metres
    zl = 1 - D / 8; wall = 1 - np.clip(.150 / r, 0, 1); u, v, q = x / r, y / r, np.log(r); st = vnf(u * 4 + 9, v * 4 + q * 5) * .5 + vnf(u * 15 + 3, v * 15 + q * 11) * .5; B.M[:] = EARTH; B.T[:] = op * .8 * np.exp(-wall / .13) * (.25 + 1.3 * st)
    if lp > 0: B.T += np.exp(-((wall - zl * .92) / (.10 + .34 * zl)) ** 2) * np.clip(1.7 * st - .1, 0, 1.4) * (.55 + .25 * zl)
    B.F[:] = q * 26 + 1.2 * vnf(u * 3 + 5, v * 3 + r * 3); B.M[inside] = SKYM; B.T[inside] = np.clip((.50 + 1.7 * r[inside]) * mix(1.15, .62, sm(1.5, 2.6, t)), 0, 1); B.F[inside] = y[inside] * 1920 / 6.5; img = ink(B); u8 = np.zeros((h, w), np.uint8)
    for q, (an, lean, ph) in enumerate(((2.75, 1., .0), (1.95, .8, .25), (.55, 1.05, .12), (-.35, .9, .4), (3.75, .85, .3))):                                  # those who look in
        up = sm(1.0 + ph, 1.22 + ph, t2) * lean
        if up <= 0: continue
        d = np.array([math.cos(an), math.sin(an)]); s = np.array([-d[1], d[0]]); P = lambda o, v: tuple(int(q_ * 16) for q_ in (((o * d + v * s)[0] + cx + .5) * w, h / 2 - ((o * d + v * s)[1] + cy) * w)); o = .165 - .062 * up; cv2.ellipse(u8, P(o, 0), (int(.0165 * w * 16), int(.021 * w * 16)), -math.degrees(an), 0, 360, 255, -1, cv2.LINE_AA, 4); pts = np.array([P(o + .016, .010), P(o + .020, .036), P(o + .075, .052), P(o + .075, -.052), P(o + .020, -.036), P(o + .016, -.010)]); cv2.fillPoly(u8, [pts], 255, cv2.LINE_AA, 4)
        if q == 2: arm = np.array([P(o + .022, .030), P(o - .030, .062), P(o - .022, .076), P(o + .050, .050)]); cv2.fillPoly(u8, [arm], 255, cv2.LINE_AA, 4)
    k = (u8 / 255. * inside)[..., None]; img = img * (1 - k) + LIN[0] * k
    if lp > 0:
        px, pz = mix(cx * 8 + .28, .135, zl) + .05 * math.sin(t * 3.1), mix(cy * 8 + .75, -.045, zl); P = np.array([px, D, pz, .22 * math.sin(t * 3.1) + .30, .28, 1.1 * t]); cam = Cam((0, 0, 0), (0, 1, 0), 36); top = np.array([cx * 8 + .28, 8., cy * 8 + .95]); L = [light(0, (-.4, -.75, .5), .55, -1), light(1, P[:3], 1.2, -1, .1, skip=LAMP)]
        G = trace(lampd, lampp, cam, W, H, P, L, ss, far=9., amb=.10); g = ink(G); on = G.M >= 0; c = np.zeros((h, w), np.uint8); s_ = lambda p: (int((p[0] / p[1] + .5) * w * 16), int((h / 2 - p[2] / p[1] * w) * 16)); cv2.line(c, s_(top), s_(P[:3] + (0, .3, 0)), 255, max(int(.0012 * w), 1), cv2.LINE_AA, 4); q = (c / 255.)[..., None]; img = img * (1 - q) + LIN[0] * q; img[on] = g[on]; glow(img, (G.M == LAMP) * 1., 10, ss, H, .5, ((10, .6), (50, .5), (150, .4)))
    return burin.down(img, ss)
@njit(parallel=True, fastmath=True, cache=True)
def _vn(x, y):
    o = np.empty(x.shape, np.float32)
    for j in prange(x.shape[0]):
        for i in range(x.shape[1]): o[j, i] = vn(x[j, i], y[j, i])
    return o
def vnf(x, y): return _vn(np.asarray(x, np.float64), np.asarray(y, np.float64))
