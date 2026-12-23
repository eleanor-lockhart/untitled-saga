"""P3: the seven of his that go by, and the ground they go over. A soldier here is ../host/army.py, line for line, but for his lamp: it is as big on the page as a light of the thing in the tunnel (H7), he holds it further out, and it does all the lighting: hard, from in front and below.

    Q = [army.one(at, yaw, step=, walk=, turn=, nod=), ...];  img, Z = over(img, Z, layer(C, W, H, Q));  lamps(Q) -> their lamps in the world
    sand(...)     the level ground behind her, cut in rings about the place where she is, lit by the lamps alone; each soldier throws his own shadow"""
import sys, math, pathlib
HERE = pathlib.Path(__file__).resolve().parent
for _p in (str(HERE.parents[1]), str(HERE.parent / 'common')):
    if _p not in sys.path: sys.path.insert(0, _p)
if str(HERE.parent / 'host') not in sys.path: sys.path.append(str(HERE.parent / 'host'))
import numpy as np, burin, army
from numba import njit, prange
from hkit import see, over
from burin import ln, clamp, smin, smax, ell, cap, cyl, vn, LIN
from army import HELM, COAT, GLOVE, IRON, GLASS, BOOT, NQ, STRIDE
LY, LZ, LR = .42, 1.265, .118                                                             # the lamp, a white globe: how far out, how high its middle is, its radius
RAMPS = {HELM: [0, 1, 8, 9, 10, 10], COAT: [0, 0, 1, 2, 8], GLOVE: [0, 0, 1, 8], IRON: [0, 0, 1, 8], GLASS: [10, 10], BOOT: [0, 0, 1]}
def lamps(Q): return np.array([[q[0] + q[12] * LY * q[4], q[1] - q[12] * LY * q[3], q[2] + q[12] * LZ] for q in Q])
@njit(fastmath=True)
def _body(x, y, z, Q):
    """army._body: one of them at the origin: faces -y, x its left, z up"""
    r = math.hypot(x, y * .9); far = max(r - .62, z - 1.86)
    if far > .25: return far, COAT
    w = Q[6]; s, c = math.sin(Q[5]), math.cos(Q[5]); m = COAT
    a = math.atan2(x, -y); k = clamp((1.05 - z) / .8, 0., 1.); f = .013 * math.sin(a * 6 + .6) * k; d = 1e9
    t = cap(x, y, z, 0., .015, 1.38, 0., .03, .30, .150, .235) + f; t = smin(t, ell(x, y - .01, z - 1.430, .222, .124, .112), .09)
    if z < 1.1:
        for q in range(2):
            g = -1. if q == 0 else 1.; ph = g * s; lift = max(g * c, 0.) * w; fy = -.255 * ph * w; fz = .075 + .085 * lift * w; hx = g * .085
            t = smin(t, cap(x, y, z, hx, .01, .86, hx, fy * .80, max(fz + .20, .30), .10, .115), .07)
            b = cap(x, y, z, hx, fy + .03, fz + .02, hx, fy - .145, fz - .010 + .030 * lift, .058, .047); b = max(b, -(z - .010)); b = min(b, cap(x, y, z, hx, fy + .02, fz, hx, fy * .8, fz + .25, .055, .06))
            if b < d: d = b; m = BOOT
    hem = .185 + .020 * math.sin(a * 3 + s * w); t = smax(t, hem - z, .015)
    ax = abs(x); e = cap(ax, y, z, .185, .005, 1.425, .235, -.030, 1.140, .076, .078); e = smin(e, cap(ax, y, z, .235, -.030, 1.130, .075, -LY + .09, LZ - LR - .055, .078, .062), .04); e = smin(e, cap(ax, y, z, .200, -.10, 1.06, .100, -LY + .13, LZ - LR - .13, .070, .058), .05); t = smin(t, e, .04) * .85
    if t < d: d = t; m = COAT
    if z > 1.35:
        t = cap(x, y, z, 0., .01, 1.46, 0., .005, 1.57, .092, .078)
        if t < d: d = t; m = COAT
    hx, hy, hz = x, y - .005, z - 1.665; q = ln(hx, hy, hz) - .20
    if q < d:
        if q > .05: d = q
        else:
            a1, b1 = hx * Q[8] + hy * Q[9], -hx * Q[9] + hy * Q[8]; b2, c2 = b1 * Q[10] + hz * Q[11], -b1 * Q[11] + hz * Q[10]
            t = ell(a1, b2 - .010, c2 - .040, .120, .138, .142); t = smin(t, cap(a1, b2, c2, 0., -.012, .02, 0., -.030, -.100, .110, .070), .09)
            if t < d: d = t; m = HELM
    lx, ly, lz = x, y + LY, z - LZ; q = ln(lx, ly, lz) - LR - .07
    if q < d:
        if q > .05: d = q
        else:
            t = ln(lx, ly, lz) - LR
            if t < d: d = t; m = GLASS
            t = min(cyl(lx, ly, lz - LR + .006, .056, .014, .005), cyl(lx, ly, lz + LR - .004, .064, .018, .005)); t = min(t, cap(lx, ly, lz, 0., 0., LR, 0., 0., LR + .036, .034, .012))
            if t < d: d = t; m = IRON
            t = cap(ax, ly, lz, .075, .075, -LR - .045, .035, .0, -LR - .030, .040, .034)
            if t < d: d = t; m = GLOVE
    return d, m
@njit(fastmath=True)
def _in(x, y, z, Q): x -= Q[0]; y -= Q[1]; z -= Q[2]; k = 1 / Q[12]; return (x * Q[3] + y * Q[4]) * k, (-x * Q[4] + y * Q[3]) * k, z * k
@njit(fastmath=True)
def _row(x, y, z, QQ):
    d = 1e9; m = COAT; k = 0
    for q in range(QQ.shape[0]):
        b = ln(x - QQ[q, 0], y - QQ[q, 1], clamp(z - QQ[q, 2], .35, 1.5) - (z - QQ[q, 2])) - .72
        if b > d: continue
        X, Y, Z = _in(x, y, z, QQ[q]); t, mm = _body(X, Y, Z, QQ[q])
        if t < d: d = t; m = mm; k = q
    return d, m, k
@njit(fastmath=True)
def _s(x, y, z, P): d, m, k = _row(x, y, z, P.reshape(-1, NQ)); return d, m
@njit(fastmath=True)
def _p(x, y, z, nx, ny, nz, m, P):
    Q = P.reshape(-1, NQ); q = Q[_row(x, y, z, Q)[2]]; X, Y, Z = _in(x, y, z, q)
    if m == HELM: a, b = X, Y + LY; return ln(a, b, Z - LZ) * 170                                                                       # cut in rings about his own lamp
    if m == COAT: return Z * 60 + .5 * math.sin(math.atan2(X, -Y) * 6)
    return Z * 130 + X * 20
@njit(fastmath=True)
def _o(x, y, z, nx, ny, nz, m, P):
    """what his own lamp does to him"""
    if m == GLASS: return 1.
    Q = P.reshape(-1, NQ); q = Q[_row(x, y, z, Q)[2]]; X, Y, Z = _in(x, y, z, q); u, v = nx * q[3] + ny * q[4], -nx * q[4] + ny * q[3]; lx, ly, lz = -X, -LY - Y, LZ + .02 - Z; D = ln(lx, ly, lz) + 1e-9; c = (u * lx + v * ly + nz * lz) / D
    if m == HELM: return .34 + .72 * clamp((c + .52) / .62, 0., 1.)                                                                    # bone, and hard white: it wraps, because the lamp is as big as the face
    return max(c, 0.) * (.50 if Z > 1.12 else .22) / (1 + (D / .30) ** 2)
def layer(cam, W, H, Q, ramps=RAMPS, ss=2, pitch=6.5, **kw):
    S = see(_s, _p, W, H, cam, np.array(Q, float).ravel(), (), ss=ss, far=80., own=_o, **kw); return S.cut(ramps, S.tone(None, .02), pitch)
@njit(parallel=True, fastmath=True, cache=True)
def sand(M, T, F, K, Z, C, S, L, power, reach, amb, her, mat):
    """S: where each of them stands (x, y); L: his lamp (x, y, z). her: where the rings are about. Level ground at z = 0 wherever M has nothing yet"""
    H, W = M.shape; n = S.shape[0]
    for j in prange(H):
        for i in range(W):
            if M[j, i] >= 0: continue
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            if dz > -1e-5: continue
            t = -C[2] / dz; x, y = C[0] + dx * t, C[1] + dy * t
            if t > 3000: continue
            M[j, i] = mat; Z[j, i] = t * ln(dx, dy, dz); F[j, i] = math.hypot(x - her[0], y - her[1]) * 16 + .8 * vn(x * .9, y * .9); far = clamp((y - S[0, 1]) / 60., 0., 1.); v = amb * (.8 + .4 * vn(x * .5 + 7, y * .7)) * (1 - far) + .5 * amb * far; best = 0.
            for k in range(n):
                ax, ay, az = L[k, 0] - x, L[k, 1] - y, L[k, 2]; q = ax * ax + ay * ay + az * az; u = power * (az + .12) / math.sqrt(q) / (1 + q / (reach * reach))
                if u < .012: continue
                for h in range(max(k - 1, 0), min(k + 2, n)):
                    bx, by = S[h, 0] - x, S[h, 1] - y; g = ax * ax + ay * ay + 1e-9; e = clamp((bx * ax + by * ay) / g, 0., 1.); s = math.hypot(bx - ax * e, by - ay * e); z = az * e; r = .235 if z < .8 else .17 if z < 1.2 else .22
                    if .10 < z < 1.5: u *= clamp((s - r) / .035 + .5, 0., 1.)
                v += u; best = max(best, u)
            T[j, i] = v; K[j, i] = 10 if best > .3 * v else -1
@njit(parallel=True, fastmath=True, cache=True)
def air(M, T, K, L, r, power, sky, moat):
    """the haze lit round each lamp: L, where they are on the page (samples), and how big (moat); r, how far it reaches. Nothing is painted: the lines of the haze that is there already swell. Close round the lamp it stays dark, as round the lights of H7"""
    H, W = M.shape
    for j in prange(H):
        for i in range(W):
            if M[j, i] != sky: continue
            g = 0.; near = 1e9
            for k in range(L.shape[0]): q = (i + .5 - L[k, 0]) ** 2 + (j + .5 - L[k, 1]) ** 2; near = min(near, q); g += L[k, 2] * power / (1 + q / (r * r * L[k, 2])) ** 1.6
            if near < moat * moat: T[j, i] = 0.; continue
            if g > .02:
                T[j, i] = min(T[j, i] * (1 - min(g, 1.) * .3) + g, .93)
                if g > .25: K[j, i] = 10
@njit(parallel=True, fastmath=True, cache=True)
def fallen(M, T, F, K, Z, X0, Y0, R, h, seg, off, L, power, reach, far):
    """a rib that has come down, and lies between her and them: a piece of a great circle seen from the side. All in widths of the picture: the middle line of it is highest at X0, Y0, its radius is R, it is 2 h thick, a joint every seg, the first at off. L: the lamps on the page: from behind it they reach only its upper edge"""
    H, W = M.shape
    for j in prange(H):
        for i in range(W):
            x, y = (i + .5) / W - X0, (j + .5) / W - Y0 - R; rho = math.hypot(x, y); s = (math.atan2(x, -y) * R + X0 - off) / seg; k = s - math.floor(s); hh = h * (.935 + .065 * math.sqrt(math.sin(math.pi * k) + 1e-6)); v = (rho - R + h - hh) / hh
            if abs(v) >= 1: continue
            c = math.sqrt(1 - v * v); a = math.asin(v); jk = min(k, 1 - k) * seg * W; e = 0.; X = (i + .5) / W
            t = .26 + .42 * max(v, 0.) ** 1.3 - .16 * max(-v, 0.); t *= clamp((jk - .0012 * W) / (.007 * W), 0., 1.)                              # the night on its back; its joints are dark
            for q in range(L.shape[0]): e += L[q, 2] * power / (1 + ((X - L[q, 0] / W) / reach) ** 2) ** 1.5
            e = min(e, .56) * clamp((v - .930 + .02 * c) / .03, 0., 1.)                                                                      # never as white as a lamp
            M[j, i] = 19; Z[j, i] = far; F[j, i] = a * 15 + .10 * math.sin(s * 5.1); T[j, i] = max(t * .52, e); K[j, i] = -1
