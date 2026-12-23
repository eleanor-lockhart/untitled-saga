"""The soldier of army.py, unchanged, who can also kneel, reach down with one arm, have his coat blown and turn on his heel with the coat coming after. As rk.trooper; what is new:
    s = soldier2(at, yaw, R=, k=, kneel=0..1, hand=(x, y, z) or None, blow=0..1.2, flap=phase, twist=radians, ...)
    hand: where the right glove is, in the body's own axes (x to his right, y forward, z up). blow: how far the tails of the coat stand away behind him
    glow2(G, cam, soldiers, L, k)      their own lamps on themselves (rk.finish does that for the others, but not for these: give it no bodies, their caps as caps=, and call this in over=)"""
from rk import *
from rk import _loc
jitdir(SAGA / 'burin.py', LAMPS / 'glim.py', HOST / 'army.py', HOST / 'hkit.py', __file__)
HIP, BOW = 1.00, .98                                                                                      # where he folds, and how far when he kneels
@njit(**J)
def _bend(b, c, k):
    """a place of the bent body -> the same place of the upright one (above the hip)"""
    th = BOW * k; y, z = b - .06 * k, c - (HIP - .56 * k); s, q = math.sin(th), math.cos(th); return y * q - z * s, y * s + z * q + HIP
@njit(**J)
def _bent(b, c, k): th = BOW * k; s, q = math.sin(th), math.cos(th); z = c - HIP; return b * q + z * s + .06 * k, z * q - b * s + HIP - .56 * k
@njit(fastmath=True)
def _all2(a, b, c, P):
    k = P[28]
    if abs(P[35]) > .01 and c < 1.25: e = P[35] * clamp((1.25 - c) / 1.0, 0., 1.); s, q = math.sin(e), math.cos(e); a, b = a * q - b * s, a * s + b * q
    if k < .02: d, m = AR._body(-a, -b, c, P)
    else:
        y, z = _bend(b, c, k); d, m = AR._body(-a, -y, z, P); u = min(k * 4, 1.); d = smax(d, .80 * u - z, .03)
        if c < 1.1:
            hy, hz = .06 * k, HIP - .56 * k; t = 1e9
            t = cap(a, b, c, .08, hy, hz, .105, .02 + .34 * k, .50 - .02 * k, .150, .105); t = smin(t, cap(a, b, c, .105, .02 + .34 * k, .50 - .02 * k, .10, .25 * k, .12, .100, .075), .05)            # the knee in front
            t = smin(t, cap(a, b, c, -.08, hy, hz, -.105, .02 - .06 * k, .50 - .40 * k, .150, .105), .06); t = smin(t, cap(a, b, c, -.105, .02 - .06 * k, .50 - .40 * k, -.10, -.46 * k, .12, .100, .070), .05)       # and the one on the ground
            g = .012 * math.sin(math.atan2(a, b) * 6 + .6) * clamp((1.05 - c) / .8, 0., 1.); t = smin(t, cap(a, b, c, 0., hy - .02, hz + .04, 0., -.10 * k, .30 - .06 * k, .180, .205 + .055 * k) + g, .09); t = smax(t, .10 - c, .015)
            if t < d: d = t; m = AR.COAT
            for i in range(2):
                gx = .10 if i == 0 else -.10; fy = .25 * k if i == 0 else -.46 * k; q = cap(a, b, c, gx, fy - .03, .075, gx, fy + .13, .05, .058, .046); q = max(q, .008 - c)
                if q < d: d = q; m = AR.BOOT
    if P[32] > 0:                                                                                         # the arm that reaches
        sy, sz = _bent(.0, 1.40, k); hx, hy, hz = P[29], P[30], P[31]; ex, ey, ez = (.20 + hx) * .5 + .11, (sy + hy) * .5 - .10, (sz + hz) * .5 - .02
        t = cap(a, b, c, .20, sy, sz, ex, ey, ez, .078, .064); t = smin(t, cap(a, b, c, ex, ey, ez, hx + (ex - hx) * .16, hy + (ey - hy) * .16, hz + (ez - hz) * .16, .064, .050), .03)
        if t < d: d = smin(t, d, .03); m = AR.COAT
        t = cap(a, b, c, hx + (ex - hx) * .16, hy + (ey - hy) * .16, hz + (ez - hz) * .16, hx, hy, hz, .044, .052)
        if t < d: d = t; m = AR.GLOVE
    if P[33] > .04 and c < 1.5:                                                                            # the tails of the coat, away behind him
        f = P[33] * 1.15; s, q = math.sin(f), math.cos(f); y, z = b + .055, c - 1.06; u = -y * s - z * q; w = -y * q + z * s; v = a; L = .86; e = clamp(u / L, 0., 1.)
        w += (.050 * math.sin(v * 17. + P[34] + 2.2 * e) + .028 * math.sin(v * 31. - 1.7 * P[34] + 1.)) * e * min(P[33] * 1.6, 1.) - .10 * e * e * math.sin(P[34] * .8)
        wd = .175 + (.10 + .16 * P[33]) * e + .02 * math.sin(e * 9 + P[34]) * e; t = max(max(abs(v) - wd, abs(w) - .030 + .012 * e), max(-u, u - L - .035 * math.sin(v * 14. + P[34] * .7))) - .012
        if t < d + .08:
            q = smin(d, t * .62, .055)
            if t * .62 < d: m = AR.COAT
            d = q
    return d, m
@njit(fastmath=True)
def so2_sd(x, y, z, P): a, b, c = _loc(x, y, z, P, 16); return _all2(a, b, c, P)
@njit(fastmath=True)
def so2_ph(x, y, z, m, P):
    a, b, c = _loc(x, y, z, P, 16); k = P[28]
    if P[33] > .04 and c < 1.02 and m == AR.COAT and b < -.10: f = P[33] * 1.15; return ((-(b + .055) * math.sin(f) - (c - 1.06) * math.cos(f)) + .10 * math.sin(a * 17. + P[34])) * 74
    if k > .02:
        y1, z1 = _bend(b, c, k)
        if z1 > .84: b, c = y1, z1
    return AR._lines(-a, -b, c, 0., 0., 0., m, P)
tracer('so2', 'so2_sd', 'so2_ph', globals())
def soldier2(at=(0, 0, 0), yaw=0., R=None, piv=(0, 0, 0), k=0, kneel=0., hand=None, blow=0., flap=0., twist=0., **kw):
    b = trooper(at, yaw, R, piv, k=k, **kw); b.P = np.concatenate([b.P, [kneel, *(hand if hand is not None else (0, 0, 0)), 0. if hand is None else 1., blow, flap, twist]]); b.fn = trace_so2; b.lo, b.hi = (-.50, -.50 - .55 * min(blow, 1.), -.02), (.50, .55 + .35 * kneel, 1.90); s = b.s; o = b.own
    if kneel > .02:
        f = lambda x, y, z: (x, *_bent(y, z, kneel)); b.caps = [[*b.w((0, .02, .30)), *b.w(f(0, 0, 1.38)), .27 * s, .165 * s, o], [*b.w(f(0, 0, 1.64)), *b.w(f(0, 0, 1.70)), .12 * s, .12 * s, o]]; b.lamp = b.w(f(0, .30, 1.245)); b.head = b.w(f(0, 0, 1.66)); b.top = b.w(f(0, 0, 1.4)) - b.w(f(0, 0, .4))
    return b
@njit(parallel=True, fastmath=True, cache=True)
def _glows2(M, Z, N, A, O, C, W, H, Q, L):
    for j in prange(H):
        for i in range(W):
            o = O[j, i]; m = M[j * 2, i * 2]
            if m < SOLD or m >= SOLD + 6 or o < 100: continue
            q = o - 100
            if q >= Q.shape[0]: continue
            u, v = (i * 2 + .5 - W) / (2 * W), (H - j * 2 - .5) / (2 * W); dx = C[3] * C[12] + C[6] * u + C[9] * v; dy = C[4] * C[12] + C[7] * u + C[10] * v; dz = C[5] * C[12] + C[8] * u + C[11] * v; n = ln(dx, dy, dz); t = Z[j * 2, i * 2] / n; P = Q[q]; s = 1 / P[31]
            x, y, z = (C[0] + dx * t - P[28]) * s, (C[1] + dy * t - P[29]) * s, (C[2] + dz * t - P[30]) * s; a, b, c = _loc(x, y, z, P, 16); nx, ny, nz = N[j, i, 0], N[j, i, 1], N[j, i, 2]; p = P[16] * nx + P[17] * ny + P[18] * nz; f = P[19] * nx + P[20] * ny + P[21] * nz; r = P[22] * nx + P[23] * ny + P[24] * nz; k = P[33]
            if k > .02: b, c = _bend(b, c, k); th = BOW * k; sn, cs = math.sin(th), math.cos(th); f, r = f * cs - r * sn, f * sn + r * cs
            L[j, i, 0] += AR._glow(-a, -b, c, -p, -f, r, m - SOLD, P[7]) * (.45 + .55 * A[j, i]) * P[32]
def glow2(G, cam, soldiers, L, k=1.):
    """k: a number, or one for each"""
    if not soldiers: return
    n = max(b.own - 100 for b in soldiers) + 1; Q = np.zeros((n, 34)); Q[:, 31] = 1.; kk = np.broadcast_to(np.asarray(k, float), (len(soldiers),))
    for b, g in zip(soldiers, kk): Q[b.own - 100] = np.concatenate([b.P[:28], b.at, [b.s, g, b.P[28]]])
    _glows2(G.M, G.Z, G.N, G.A, G.O, cam.row(), G.W, G.H, Q, L)
