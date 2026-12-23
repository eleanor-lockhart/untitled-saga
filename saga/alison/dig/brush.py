"""D3: a glove, a brush, a pale curve under the dirt."""
from digkit import *
import hand as HN
RB, TUBE = .50, .040                                                                      # the curve: its radius, half its thickness. Its middle is at the origin of x y
GN, GO, GX, GY, GS = 1024, 20 + HN.N, -.42, .10, .84 / 1024                                # worked out once a frame, on a grid that lies in P from GO on
@njit(fastmath=True)
def earth(x, y, P):
    u, v = min(max((x - GX) / GS, 1.), GN - 2.), min(max((y - GY) / GS, 1.), GN - 2.); i, j = int(u + .5), int(v + .5); a, b = u - i, v - j; a0, a1, a2 = .5 * (.5 - a) ** 2, .75 - a * a, .5 * (.5 + a) ** 2; o = GO + (j - 1) * GN + i; s = 0.
    for w in (.5 * (.5 - b) ** 2, .75 - b * b, .5 * (.5 + b) ** 2): s += w * (a0 * P[o - 1] + a1 * P[o] + a2 * P[o + 1]); o += GN
    return s
@njit(parallel=True, fastmath=True)
def lay(P):
    for j in prange(GN):
        for i in range(GN): P[GO + j * GN + i] = earth_(GX + i * GS, GY + j * GS, P)
@njit(fastmath=True)
def earth_(x, y, P):
    """height of the dirt: what the brush has passed is swept bare"""
    r = math.sqrt(x * x + y * y); a = math.atan2(x, y); lump = .018 * vn(x * 22, y * 22) + .006 * vn(x * 70, y * 70) + .0022 * vn(x * 210, y * 210); z = .043 + lump
    left = clamp((a + .68 + .018 * math.sin(r * 110) + .012 * math.sin(r * 260)) / .05, 0., 1.); left = left * left * (3 - 2 * left); e = (r - RB) / (.060 + .010 * math.sin(a * 31)); s = clamp((P[0] - a) / .07 + .5 + .25 * math.sin(r * 160), 0., 1.) * left; z -= .054 * s * math.exp(-e ** 4)
    e = (r - RB - .108) / .026; z -= .042 * math.exp(-e ** 4) * clamp(2.6 * vn(a * 7 + 2.3, r * 9) - .25, 0., 1.)                                          # the next one, not yet cleared
    z += .012 * math.exp(-((a - P[0] - .035) / .03) ** 2 - ((r - RB) / .05) ** 2) * (.5 + vn(x * 60, y * 60)) + .012 * math.exp(-((r - RB + .074) / .016) ** 2) * s * vn(x * 50, y * 50) * 1.6; return z
@njit(fastmath=True)
def scene(x, y, z, P):
    g = z - earth(x, y, P); d = g * .6; m = EARTH; r = math.sqrt(x * x + y * y)
    if z >= .06: d = min(d, z - .052)
    if z < .06:
        a = math.atan2(x, y); R = RB if r < RB + .062 else RB + .125; o = 0. if R == RB else 3.7; b = math.atan2(z - .004, r - R); w = a * 11.5 + .30 * math.sin(a * 7 + o) + .16 * math.sin(a * 17 + 2 * o); c = w - math.floor(w) - .5; k = math.floor(w); u = h2(k, 3. + o)          # ribs, no two alike
        th = TUBE * .90 + (.0022 + .0046 * u) * math.exp(-((c - .3 * (u - .5)) / (.07 + .05 * u)) ** 2) - .0016 * (1 - u) * math.exp(-((c + .28) / .05) ** 2) + .0010 * vn(a * 30, b * 3) + .0006 * vn(a * 90, b * 5) - (.0030 if o == 0. else 0.) * math.exp(-((a - .05 - .03 * math.sin(b * 5) - .012 * math.sin(b * 13)) / .004) ** 2)
        q = (((r - R) ** 4 + (z - .004) ** 4) ** .25 - th) * .62
        if q * .9 < d: d = q * .9; m = BONE
    X, Y, Z = x - P[2], y - P[3], z - P[4]; q = cap(X, Y, Z, 0., 0., 0., .32, -.32, .16, .15, .15)
    if q > d: return d, m
    if q > .03: return min(d, q), m
    u, v, w = X * P[5] + Y * P[6] + Z * P[7], X * P[8] + Y * P[9] + Z * P[10], X * P[11] + Y * P[12] + Z * P[13]                          # v down the brush, w across it, wide; u thin
    q = max(box(u, v + .06, w, .006, .085, .011 + .006 * clamp((v + .02) * 14, 0., 1.), .005), -1.)
    if q < d: d = q; m = IRON
    q = box(u, v - .030, w, .0085, .014, .026, .002)
    if q < d: d = q; m = BOOT
    q = box(u + .10 * (v - .04) * P[14] * clamp((v - .04) * 20, 0., 1.), v - .064, w * (1 - .8 * (v - .04)), .0075, .024, .026 + .0016 * math.sin(v * 500 + w * 300), .002) + .0012 * math.sin(w * 1900)
    if q * .7 < d: d = q * .7; m = CLOTH
    q, i = HN.hand(x, y, z, P[20:GO])
    if q * .9 < d: d = q * .9; m = GLOVE if i != 3 else HOLE
    return d, m
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    if m == BONE: r = math.sqrt(x * x + y * y); return math.atan2(z - .004, r - (RB if r < RB + .062 else RB + .125)) * 10 + 1.1 * math.sin(math.atan2(x, y) * 7)
    if m == GLOVE: return HN.hand_phase(x, y, z, nx, ny, nz, 0, P[20:GO]) * 1.
    if m == CLOTH: return ((x - P[2]) * P[11] + (y - P[3]) * P[12] + (z - P[4]) * P[13]) * 900
    return (x * .5 + y + z) * 420
def D3(t, W, H, ss=2):
    t2 = two(t); a = keys(t2, (0, -.50), (.22, -.48), (.50, -.14), (.60, -.17), (.84, .20), (.94, .16), (1.24, .56), (1.6, .62)); wig = keys(t2, (0, 0.), (.3, -.4), (.42, 1.), (.62, -.3), (.74, 1.), (.96, -.3), (1.1, 1.), (1.4, .2)); up = keys(t2, (0, .035), (.28, .0), (.54, .0), (.60, .016), (.68, 0.), (.88, 0.), (.95, .016), (1.03, 0.), (1.25, .0), (1.5, .035))
    at = np.array([RB * math.sin(a + .045), RB * math.cos(a + .045), .040 + up]); dn = np.array([-.50, .30, -.81]); dn /= np.linalg.norm(dn); u = np.array([1., 0, 0]); u = u - dn * (u @ dn); u /= np.linalg.norm(u); w = np.cross(u, dn); o = at - dn * .080; P = np.zeros(GO + GN * GN); P[0] = a if t2 > .2 else -.62; P[1] = -.95; P[2:5], P[5:8], P[8:11], P[11:14] = o, u, dn, w; P[14] = 5 * wig
    f = np.array([-.62, .55, -.20]); hp = HN.on_bar(o - dn * .045, -dn, np.array([.2, -.55, .75]), r=.0125); P[20:GO] = HN.pose(**hp, wrap=1., thick=1.12, fore=(.62, -.62, .30), forelen=.36, bare=(0, 0, 0, 0, 0)); lay(P)
    cam = aim((.0, .29, .62), (.0, .475, .0), 36, up=(0, 0, 1.)); L = [light(0, (-.62, .36, .66), 1.0, -1), light(0, (.5, -.6, .7), .20, -1, skip=-2)]; B = trace(scene, phase, cam, W, H, P, L, ss, far=3., amb=.10); k = B.M == EARTH; B.T[k] *= .72; r = np.random.default_rng(5); V = []
    for q, tq in enumerate((.42, .74, 1.10)):
        aq = (-.30, .0, .34)[q]; n = 60; p = np.c_[RB * math.sin(aq) + r.uniform(-.02, .02, n), RB * math.cos(aq) + r.uniform(-.04, .04, n), np.full(n, .035)]; v = np.c_[r.uniform(.15, .75, n), r.uniform(-.25, .35, n), r.uniform(.1, .75, n)]; V.append(Clods(q, p, v, .0008 + .0035 * r.random(n) ** 3, tq, floor=.036).tris(t2))
    tris(B, cam, np.concatenate(V), EARTH, L, amb=.12, freq=2500.); return burin.down(ink(B), ss)
D3.on = 2
