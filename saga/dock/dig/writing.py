"""P4: the writing, very near. Red comes down the rock into one stroke, fills it, spills over into the next, and the next. (P1 and P4_1 are the first draft's: P1 is in wipe.py now, and in P4_1 the red ran along the crease and was one red arrow.)"""
from memkit import *
import hand as HN
from marks import cut, find
U0 = find('ssl', 1, 0)[0]                                                                  # the group that both pictures are about: its first stroke is x = 0
GN, G0 = 1024, 24 + HN.N                                                                   # the rock is worked out once a frame, on a grid that lies in P from G0 on. P[14..16]: its corner, its step
@njit(fastmath=True)
def rock(x, y, P):
    gs = P[16]; u, v = min(max((x - P[14]) / gs, 1.), GN - 2.), min(max((y - P[15]) / gs, 1.), GN - 2.); i, j = int(u + .5), int(v + .5); a, b = u - i, v - j; a0, a1, a2 = .5 * (.5 - a) ** 2, .75 - a * a, .5 * (.5 + a) ** 2; o = G0 + (j - 1) * GN + i; s = 0.
    for w in (.5 * (.5 - b) ** 2, .75 - b * b, .5 * (.5 + b) ** 2): s += w * (a0 * P[o - 1] + a1 * P[o] + a2 * P[o + 1]); o += GN
    return s
@njit(fastmath=True)
def bare(x, y):
    """the rock itself: two flanks that meet in a crease along x, and what is cut across it"""
    c = y - .012 * math.sin(x * 5.) - .004 * math.sin(x * 17.); return .24 * math.sqrt(c * c + .00003) + .010 * vn(x * 9 + 3, y * 9) + .003 * vn(x * 34, y * 34) + .0009 * vn(x * 120, y * 120), c
@njit(fastmath=True)
def wet(x, c, P):
    """how long the red has been here, seconds: down the crease from the left, and out of it along each stroke. < 0: not yet"""
    run = keysq(x, P); return run - abs(c) / P[4]
@njit(fastmath=True)
def keysq(x, P): return P[0] - (P[1] + (x - P[2]) / P[3])
@njit(parallel=True, fastmath=True)
def lay(P, red, dirt):
    for j in prange(GN):
        for i in range(GN):
            x, y = P[14] + i * P[16], P[15] + j * P[16]; z, c = bare(x, y); q = cut(x + U0_, y, 0); z -= .013 * q
            if red:
                g = max(q, .8 * math.exp(-(c / .0050) ** 2)); w = wet(x, c, P)
                if w > 0 and g > .10: f = min(w / .035, 1.); z += .0085 * min(g, 1.) ** 1.3 * f * (1. + .35 * math.exp(-(w / .02) ** 2))
            if dirt:
                e = abs(y - .012 - .02 * math.sin(x * 9)) - .150 - .02 * vn(x * 24, y * 24); s = clamp(-e / .03, 0., 1.) * clamp((P[0] - x - .02 * math.sin(y * 60) - .03 * vn(y * 40, 3.)) / .03, 0., 1.); s = s * s * (3 - 2 * s); th = .012 + .020 * vn(x * 16 + 5, y * 16) + .007 * vn(x * 60, y * 60) + .0025 * vn(x * 190, y * 190)
                th += .030 * math.exp(-((x - P[0] - .02) / .035) ** 2) * (1 if e < .02 else 0) * (.5 + vn(x * 50, y * 50)); z += th * (1 - s) + .0016 * s * max(vn(x * 90, y * 90) - .55, 0.) * 2
            P[G0 + j * GN + i] = z
U0_ = float(U0)
@njit(fastmath=True)
def scene4(x, y, z, P): return (z - rock(x, y, P)) * .55, ROCK
@njit(fastmath=True)
def scene1(x, y, z, P):
    g = z - rock(x, y, P); d = g * .55; m = ROCK
    if z > .15: d = min(d, z - .12)
    X, Y, Z = x - P[5], y - P[6], z - P[7]; q = ln(X, Y, Z) - .13                             # the work lamp: a bulb in a cage, lying on its side
    if q > .03: d = min(d, q)
    else:
        c, s = math.cos(.5), math.sin(.5); X, Y = X * c + Y * s, -X * s + Y * c; r = math.hypot(Y, Z); q = cap(X, Y, Z, -.030, 0., 0., .030, 0., 0., .026, .026)
        if q < d: d = q; m = LAMP
        a = math.atan2(Z, Y); k = 1.0472; a -= k * math.floor(a / k + .5); q = max(math.hypot(r * math.cos(a) - .043, r * math.sin(a)) - .0034, abs(X) - .062); q = min(q, math.hypot(r - .043, abs(X) - .060) - .0040); q = min(q, math.hypot(r - .043, X) - .0034); q = min(q, cyl(Y, Z, X + .092, .036, .030, .008)) if X < 0 else q
        if q < d: d = q; m = IRON
    q, i = HN.hand(x, y, z, P[20:20 + HN.N])
    if q * .9 < d: d = q * .9; m = ORANGE if i == 2 and P[8] * (x - P[20]) + P[9] * (y - P[21]) + P[10] * (z - P[22]) > .035 else (GLOVE if i != 3 else HOLE)
    return d, m
@njit(fastmath=True)
def phase1(x, y, z, nx, ny, nz, m, P):
    if m == GLOVE: return HN.hand_phase(x, y, z, nx, ny, nz, 0, P[20:20 + HN.N])
    if m == ORANGE: return (P[8] * (x - P[20]) + P[9] * (y - P[21]) + P[10] * (z - P[22])) * 330.
    return (y + .3 * z + .012 * math.sin(x * 7)) * 330
@njit(fastmath=True)
def phase4(x, y, z, nx, ny, nz, m, P): return (y + .4 * z + .006 * math.sin(x * 9)) * 620
def P1(t, W, H, ss=2):
    P = np.zeros(G0 + GN * GN); u = keys(t, (0, 0.), (.08, .04), (.42, .92), (.5, 1.)); gx = mix(-.13, .50, u); P[0] = gx - .035; P[14:17] = -.62, -.46, 1.30 / GN; P[5:8] = -.375, .165, .155
    f = np.array([-.30, .93, -.10]); fore = np.array([.42, -.86, .34]); fore /= np.linalg.norm(fore); P[8:11] = fore
    P[20:20 + HN.N] = HN.pose(at=(gx + .045, -.135 + .02 * math.sin(u * 5), .072), f=f, n=(-.30, -.05, -1.), shape=HN.blend(HN.FLAT, HN.RELAXED, .35), right=True, wrap=1., thick=1.22, fore=fore, forelen=.42, bare=(0, 0, 0, 0, 0), scale=1.05); lay(P, False, True)
    cam = aim((.06, -.40, .66), (.055, .018, .0), 33, roll=-4.); L = [light(1, P[5:8], 1.9, 14, .34, skip=LAMP), light(0, (-.75, .35, .42), .34, -1), light(0, (.5, -.6, .7), .10, -1, skip=-2)]; B = trace(scene1, phase1, cam, W, H, P, L, ss, far=3., amb=.05)
    r = np.random.default_rng(5); V = []
    for q, (tq, xq) in enumerate(((.05, -.05), (.14, .12), (.22, .27), (.32, .42))):
        n = 70; p = np.c_[xq + r.uniform(-.03, .03, n), r.uniform(-.13, .16, n), np.full(n, .05)]; v = np.c_[r.uniform(.5, 1.7, n), r.uniform(-.5, .6, n), r.uniform(.1, 1.0, n)]; V.append(Clods(q, p, v, .0012 + .0055 * r.random(n) ** 3, tq).tris(t))
    tris(B, cam, np.concatenate(V), DIRT, L, amb=.10, freq=1500.); img = ink(B); glow(img, (B.M == LAMP) * 1., 14, ss, H, 1.1, ((8, .8), (30, .5), (120, .5))); return burin.down(img, ss)
def P4_1(t, W, H, ss=2):
    P = np.zeros(G0 + GN * GN); P[0] = t; P[1] = clock.cue('runs_red'); P[2] = -.075; P[3] = .52; P[4] = .62; P[14:17] = -.20, -.17, .40 / GN; lay(P, True, False)
    cam = aim((.052, -.155, .285), (.050, .004, .0), 34, roll=-4.); L = [light(0, (-.93, .10, .30), .98, -1), light(0, (.6, -.5, .6), .10, -1, skip=-2)]; B = trace(scene4, phase4, cam, W, H, P, L, ss, far=2., amb=.05)
    j, i, X = world(B, cam, B.M == ROCK); M = paint(X, P); q = M > 0; B.M[j[q], i[q]] = RED; B.T[j[q], i[q]] = np.clip(B.T[j[q], i[q]] * .95 + .22, 0, 1); return burin.down(ink(B), ss)
@njit(parallel=True)
def paint(X, P):
    o = np.zeros(len(X), np.int8)
    for n in prange(len(X)):
        x, y = X[n, 0], X[n, 1]; z, c = bare(x, y); g = max(cut(x + U0_, y, 0), .8 * math.exp(-(c / .0050) ** 2)); w = wet(x, c, P)
        if w > 0 and g > .22 - .10 * min(w / .1, 1.): o[n] = 1
    return o
# ------------------------------------------------------------------ the second draft's red. Every stroke by itself: where its middle line is (x at y = 0, lean), where the red comes in (y), when, how fast it runs from there
ROLL = 36.; DOWN = np.array([math.sin(math.radians(ROLL)), -math.cos(math.radians(ROLL))])          # the camera leans, so that the line of writing goes down to the right: what fills one stroke runs over its lower lip into the next
STR = np.array([[.0000, -.1015, .034, .150, .72], [.0405, -.0748, -.026, .312, .66], [.0837, -.0052, -.014, .452, 1.10]])
def _path(p, t0, v, r, n=9):
    """a thin run of it over the rock: a curve through these places, when it starts, how fast, how thick -> rows x0 y0 x1 y1 s0 s1 t0 v r"""
    p = np.array(p, float); k = np.linspace(0, len(p) - 1, n + 1); i = np.clip(k.astype(int), 0, len(p) - 2); f = (k - i)[:, None]; e = lambda j: p[np.clip(j, 0, len(p) - 1)]; a, b, c, d = e(i - 1), e(i), e(i + 1), e(i + 2)
    q = .5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - a - 3 * c + d) * f ** 3); l = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; return np.c_[q[:-1], q[1:], l[:-1], l[1:], np.full(n, t0), np.full(n, v), np.full(n, r)]
def _down(x, y, l, w=.0022, seed=0.):
    """places along which it runs down from here, l metres"""
    n = max(int(l / .022), 2); r = np.random.default_rng(int(seed)); return [(x + DOWN[0] * l * k / n + (r.normal(0, w) if 0 < k < n else 0.), y + DOWN[1] * l * k / n + (r.normal(0, w) if 0 < k < n else 0.)) for k in range(n + 1)]
_f = lambda x, y, l: (x - DOWN[0] * l, y - DOWN[1] * l)
RUNS = np.concatenate([_path(_down(*_f(-.0050, .034, .16), .162, seed=3), -.02, .97, .0031, 14),                                                              # down the rock, into the upper end of the first
                       _path(_down(.0090, -.004, .035, .0008, 5), .268, .70, .0052, 6), _path(_down(.0505, .012, .036, .0008, 7), .410, .75, .0056, 6),                # over its lip into the second; over that into the third. One place each: with more of them it had legs
                       _path(_down(.0035, -.037, .16, .0024, 9), .420, .22, .0024, 12), _path(_down(.0965, .010, .20, .0024, 10), .560, .55, .0044, 12)])               # and on, down
@njit(fastmath=True)
def _run(x, y, t):
    """how high a run of it stands on the rock here, metres"""
    h = 0.
    for k in range(RUNS.shape[0]):
        q = RUNS[k]; f = (t - q[6]) * q[7]
        if f <= q[4]: continue
        ux, uy = q[2] - q[0], q[3] - q[1]; l = q[5] - q[4]; u = clamp(((x - q[0]) * ux + (y - q[1]) * uy) / (ux * ux + uy * uy), 0., min((f - q[4]) / l, 1.)); s = q[4] + u * l; r = q[8] * (1. + .22 * math.sin(s * 260. + k * .01) + .10 * math.sin(s * 610.)); e = f - s
        if f < q[5] + .03: r *= 1. + .42 * math.exp(-(e / .0045) ** 2)                      # its head is a drop
        d = r * r - (x - q[0] - ux * u) ** 2 - (y - q[1] - uy * u) ** 2
        if d > 0: h = max(h, math.sqrt(d))
    return h
@njit(fastmath=True)
def _full(x, y, t):
    """how deep the stroke is here, and how long the red has been in it (seconds; < 0: not yet)"""
    g = cut(x + U0_, y, 0); w = -1.
    if g > .02:
        for k in range(STR.shape[0]):
            if abs(x - STR[k, 0] - STR[k, 1] * y) < .018: w = t - STR[k, 3] - abs(y - STR[k, 2]) / STR[k, 4] - .035 * (1 - min(g * 1.2, 1.)) - .012 * vn(x * 260, y * 90)
    return g, w
@njit(parallel=True, fastmath=True)
def lay4(P):
    for j in prange(GN):
        for i in range(GN):
            x, y = P[14] + i * P[16], P[15] + j * P[16]; z, c = bare(x, y); g, w = _full(x, y, P[0]); z -= .013 * g
            if w > 0 and g > .10: f = min(w / .045, 1.); z += .0092 * min(g, 1.) ** 1.3 * f * (1. + .35 * math.exp(-(w / .02) ** 2))
            P[G0 + j * GN + i] = z + .8 * _run(x, y, P[0])
@njit(parallel=True)
def paint4(X, t):
    o = np.zeros(len(X), np.int8)
    for n in prange(len(X)):
        x, y = X[n, 0], X[n, 1]; g, w = _full(x, y, t)
        if (w > 0 and g > .22 - .10 * min(w / .1, 1.)) or _run(x, y, t) > 0: o[n] = 1
    return o
def P4(t, W, H, ss=2):
    P = np.zeros(G0 + GN * GN); P[0] = t - clock.cue('runs_red') + .15; P[14:17] = -.20, -.20, .46 / GN; lay4(P)
    cam = aim((.052, -.155, .285), (.050, .004, .0), 34, roll=ROLL); L = [light(0, (-.93, .10, .30), .98, -1), light(0, (.6, -.5, .6), .10, -1, skip=-2)]; B = trace(scene4, phase4, cam, W, H, P, L, ss, far=2., amb=.05)
    j, i, X = world(B, cam, B.M == ROCK); M = paint4(X, P[0]); q = M > 0; B.M[j[q], i[q]] = RED; B.T[j[q], i[q]] = np.clip(B.T[j[q], i[q]] * .95 + .22, 0, 1); return burin.down(ink(B), ss)
