"""Explosions, as an engraver would cut them: a heap of rolling clouds, white where it is youngest, then yellow and orange in the cracks, and a black crust on the outside; then pieces, and sparks.

    import crimson, boom as X
    B = X.Boom(seed=3, t0=1.0, at=(x, y, z), size=40.)                          a burst in the open. size: about how far its cloud gets, in your metres. Make it ONCE (module level); a frame depends on t alone
    B = X.Boom(..., n=46, aim=(0, -1, 0), cone=70.)                             thrown one way: only within `cone` degrees of aim
    B = X.Boom(..., slow=2.)                                                    everything takes twice as long. A big thing must be slow: 60 m: slow 1.6; 200 m: slow 3
    J = X.Jet(seed=4, t0=.4, start=(0, 14, 0), aim=(0, -1, 0), long=18., wide=3.)     fire that comes along a passage or out of a hole: `long` how far it gets, `wide` the radius it has there
    B.draw(img, Z, cam, t)                                                      into a picture BEFORE burin.down: img linear float (h, w, 3), Z (h, w) distance along the ray or 1e9; any supersampling. What is nearer hides it; it writes its own depth into Z
    p, power, reach = B.light(t)                                                put burin.light(1, p, k * power, 14, reach) there (k about 3 for a scene in the open; power 1 at the height of it, 0 before and after), so that what stands round it is lit by it
    B.last                                                                      the second at which nothing is left of it
    C = X.Chunks(seed=5, n=60, t0=1.0, at=..., speed=(4., 40.), size=(.3, 3.), aim=None, cone=180., vel=(0, 0, 0))      pieces: plates and beams that turn as they fly, dark, lit warm on the side of the fire
    C.draw(img, Z, cam, t, fire=B, sun=(direction, power), ramp=(0, 1, 2, 3, 8, 9))
    S = X.sparks(seed, n, t0, at, speed, life, size)                            saga/sparks.py without its last red step (red is not fire in this film) and without gravity: S.draw(img, Z, cam, t)
    X.shake(t, t0, amount=1., slow=1.) -> (dx, dy)                              how far the camera is knocked, in pixels of a 1920 page: big at once, dead after a second. On ones

HOW TO STAGE ONE (her note on the first draft was: "actual explosions, not just a point of light")
  1. Somebody does something with their hands, near. Then a wait. Then it goes off. 2. For at least eight frames before it we have been looking at the very thing that is hit, whole. 3. The first two frames are a small hard white shape, not a white screen (limit: 25% of the
  picture may change per frame); the cloud then grows for half a second and rolls. 4. Something big and known comes off it, slower than the sparks, and goes on. 5. A second one, smaller, elsewhere, when nobody expects it (.4 to .9 s later), and a third. 6. Afterwards it is
  dark, and what is broken stays broken in every later shot."""
import sys, math, pathlib
ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / 'saga/burin.py').exists())
if str(ROOT / 'saga') not in sys.path: sys.path.append(str(ROOT / 'saga'))
import numpy as np, burin
from numba import njit, prange
from burin import LIN, clamp, ln, smin
def _unit(v): v = np.array(v, float); return v / np.linalg.norm(v)
# ------------------------------------------------------------------ noise in space
@njit(fastmath=True, cache=True)
def _h3(i, j, k): v = math.sin(i * 127.1 + j * 311.7 + k * 74.7) * 43758.5453; return v - math.floor(v)
@njit(fastmath=True, cache=True)
def _n3(x, y, z):
    i, j, k = math.floor(x), math.floor(y), math.floor(z); u, v, w = x - i, y - j, z - k; u = u * u * (3 - 2 * u); v = v * v * (3 - 2 * v); w = w * w * (3 - 2 * w)
    a = (_h3(i, j, k) * (1 - u) + _h3(i + 1, j, k) * u) * (1 - v) + (_h3(i, j + 1, k) * (1 - u) + _h3(i + 1, j + 1, k) * u) * v
    b = (_h3(i, j, k + 1) * (1 - u) + _h3(i + 1, j, k + 1) * u) * (1 - v) + (_h3(i, j + 1, k + 1) * (1 - u) + _h3(i + 1, j + 1, k + 1) * u) * v; return a * (1 - w) + b * w
@njit(fastmath=True, cache=True)
def _roll(x, y, z):
    """0..1: round bulges and sharp creases, like a cauliflower"""
    a = abs(_n3(x, y, z) * 2 - 1); b = abs(_n3(x * 2.1 + 7., y * 2.1, z * 2.1) * 2 - 1); c = abs(_n3(x * 4.3, y * 4.3 + 5., z * 4.3) * 2 - 1); return a * .60 + b * .28 + c * .12
# ------------------------------------------------------------------ the cloud: puffs, melted together, with a rolled skin. P rows: x y z radius heat
@njit(fastmath=True, cache=True)
def _cloud(x, y, z, P, C, skin, amp, roll, n):
    """-> distance, how hot it is there, how deep in a crease (0..1)"""
    d = 1e9; h = 0.; w = 1e-9
    for i in range(n):
        r = P[i, 3]
        if r <= 0: continue
        q = ln(x - P[i, 0], y - P[i, 1], z - P[i, 2]) - r; d = smin(d, q, .45 * r); a = math.exp(-max(q, -r) / (.35 * r)); h += a * P[i, 4]; w += a
    h /= w
    if d > amp * 1.6: return d - amp * .8, h, 0.
    c = _roll((x - C[0]) / skin + roll, (y - C[1]) / skin, (z - C[2]) / skin - roll * .6); return d - amp * (c - .35), h, 1. - c                                                                        # a crease is where the skin is lowest
@njit(parallel=True, fastmath=True, cache=True)
def _march(Z, Cm, P, C, R, skin, amp, roll, eat, core, sun, far):
    H, W = Z.shape; n = P.shape[0]; M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); D = np.full((H, W), 1e9, np.float32); wx, wy, wz = Cm[0] - C[0], Cm[1] - C[1], Cm[2] - C[2]; cc = wx * wx + wy * wy + wz * wz - R * R
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = Cm[3] * Cm[12] + Cm[6] * sx + Cm[9] * sy; dy = Cm[4] * Cm[12] + Cm[7] * sx + Cm[10] * sy; dz = Cm[5] * Cm[12] + Cm[8] * sx + Cm[11] * sy; l = ln(dx, dy, dz); dx /= l; dy /= l; dz /= l
            b = dx * wx + dy * wy + dz * wz; q = b * b - cc
            if q <= 0: continue
            q = math.sqrt(q); t = max(-b - q, .02); end = min(-b + q, float(Z[j, i]))
            if t >= end: continue
            hit = False; h = 0.; cr = 0.; eps = .6 / (W * Cm[12])
            for _ in range(110):
                x, y, z = Cm[0] + dx * t, Cm[1] + dy * t, Cm[2] + dz * t; d, h, cr = _cloud(x, y, z, P, C, skin, amp, roll, n)
                if d < eps * t + 1e-4:
                    if eat > 0 and _n3((x - C[0]) / skin * 1.7 + 3., (y - C[1]) / skin * 1.7, (z - C[2]) / skin * 1.7 + roll) * .75 + .25 * (1 - cr) < eat: t += skin * .10; continue                                       # it is eaten away from the outside, in holes
                    hit = True; break
                t += max(d * .72, eps * t)
                if t > end: break
            if not hit: continue
            e = max(eps * t * 1.6, skin * .02); a = _cloud(x + e, y - e, z - e, P, C, skin, amp, roll, n)[0]; b_ = _cloud(x - e, y - e, z + e, P, C, skin, amp, roll, n)[0]; c = _cloud(x - e, y + e, z - e, P, C, skin, amp, roll, n)[0]; g = _cloud(x + e, y + e, z + e, P, C, skin, amp, roll, n)[0]
            nx, ny, nz = a - b_ - c + g, -a - b_ + c + g, -a + b_ - c + g; l = ln(nx, ny, nz) + 1e-12; nx /= l; ny /= l; nz /= l
            face = -(nx * dx + ny * dy + nz * dz); rx, ry, rz = x - C[0], y - C[1], z - C[2]; r = ln(rx, ry, rz); s = max(nx * sun[0] + ny * sun[1] + nz * sun[2], 0.)
            k = clamp((1.12 - h) * 1.5, 0., 1.); glow = h * (.80 * (1 - k) + k * (.10 + 2.1 * max(cr - .40, 0.)) + .16 * max(face, 0.)) + core * max(1. - r / (.62 * R), 0.)                                                                  # hottest where it is young, in its creases, and where one looks straight into it
            T[j, i] = clamp(max(glow, .10 + .30 * s * sun[3]), 0., .9999); M[j, i] = 0 if glow > .34 else 1
            F[j, i] = (x * .42 + y * .25 + z * .87) / skin * 9. + cr * 7.; D[j, i] = t
    return M, T, F, D
FIRE = np.zeros((2, 8), np.int64); FIRE[0, :6] = (0, 1, 14, 15, 15, 10); FIRE[1, :5] = (0, 0, 1, 2, 3)
FNR = np.array([6, 5]); FOWN = np.ones(2, np.int64)
class _Cloud:
    ramp = FIRE
    def draw(s, img, Z, cam, t, sun=(-.5, -.5, .7), sunk=1., pitch=6.5):
        P, C, R, core, eat, roll = s.state(t)
        if P is None: return
        h, w = Z.shape; M, T, F, D = _march(Z.astype(np.float32), cam.row(), P, C, R, s.skin, s.amp, roll, eat, core, np.array([*_unit(sun), sunk]), 1e9)
        im = burin.engrave(M, T, F, np.full((h, w), -1, np.int8), s.ramp, FNR, FOWN, pitch * w / 1920, .06, LIN); q = M >= 0; img[q] = im[q]; Z[q] = D[q]
class Boom(_Cloud):
    def __init__(s, seed, t0, at, size, n=62, aim=None, cone=180., slow=1., vel=(0, 0, 0)):
        r = np.random.default_rng(seed); s.t0, s.at, s.size, s.slow, s.vel = t0, np.array(at, float), size, slow, np.array(vel, float); d = r.normal(size=(n * 6, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
        if aim is not None: d = d[d @ _unit(aim) > math.cos(math.radians(cone))]
        while len(d) < n: d = np.concatenate([d, d])
        s.d = d[:n]; s.far = size * (.16 + .66 * r.random(n) ** .9); s.r = size * (.13 + .19 * r.random(n) ** 1.5); s.late = .16 * r.random(n) ** 2; s.cool = .50 + .95 * r.random(n) ** 1.4; s.skin, s.amp = size * .21, size * .135; s.last = t0 + 2.6 * slow; s.n = n
    def state(s, t):
        u = (t - s.t0) / s.slow
        if u < 0 or t > s.last: return None, None, 0, 0, 0, 0
        v = np.maximum(u - s.late, 0.); go = 1 - np.exp(-v * 3.6); grow = np.clip(v / .16, 0, 1) ** .5 * (.62 + .38 * go) * (1 - .45 * np.clip((u - 1.1) / 1.4, 0, 1)); c = s.at + s.vel * (t - s.t0); P = np.zeros((s.n, 5)); P[:, :3] = c + s.d * (s.far * go)[:, None]; P[:, 3] = np.where(v > 0, s.r * grow, 0.)
        P[:, 4] = np.clip(1.20 - v / s.cool * .92, 0., 1.2); R = float((s.far * go + P[:, 3]).max() + s.amp); return P, c, R, max(1.05 - u * 2.6, 0.), min(max((u - .95) / 1.55, 0.), 1.) * .98, u * .55
    def light(s, t):
        u = (t - s.t0) / s.slow
        if u < 0: return s.at, 0., s.size * 2.
        return s.at + s.vel * (t - s.t0), min(1., .55 + u * 6.) * math.exp(-max(u - .12, 0.) * 2.3), s.size * 2.
class Jet(_Cloud):
    """fire along a passage: puffs that follow one another out of `start`"""
    def __init__(s, seed, t0, start, aim, long, wide, n=60, dur=.9, slow=1., narrow=.45):
        r = np.random.default_rng(seed); s.t0, s.at, s.a, s.long, s.wide, s.slow, s.dur, s.n = t0, np.array(start, float), _unit(aim), long, wide, slow, dur, n; b = np.cross(s.a, (0, 0, 1.) if abs(s.a[2]) < .9 else (1., 0, 0)); b = _unit(b); c = np.cross(s.a, b)
        q, f = np.sqrt(r.random(n)), r.random(n) * 2 * math.pi; s.side = (b * np.cos(f)[:, None] + c * np.sin(f)[:, None]) * (q * wide * .62)[:, None]; s.b = np.sort(r.random(n)) ** 1.3 * dur; s.b[:6] = np.arange(6) * .012; s.far = long * (.35 + .65 * r.random(n)); s.far[:10] = long * (.8 + .2 * r.random(10))
        s.r = wide * (.34 + .26 * r.random(n)); s.cool = .5 + .6 * r.random(n); s.narrow = narrow; s.skin, s.amp = wide * .55, wide * .24; s.last = t0 + (dur + 1.7) * slow; s.size = wide
    def state(s, t):
        u = (t - s.t0) / s.slow
        if u < 0 or t > s.last: return None, None, 0, 0, 0, 0
        v = np.maximum(u - s.b, 0.); go = 1 - np.exp(-v * 3.0); P = np.zeros((s.n, 5)); P[:, :3] = s.at + s.a * (s.far * go)[:, None] + s.side * (s.narrow + (1 - s.narrow) * go)[:, None]; P[:, 3] = np.where(v > 0, s.r * np.clip(v / .10, 0, 1) ** .5 * (.55 + .45 * go) * (1 - .5 * np.clip((v - .9) / 1., 0, 1)), 0.)
        P[:, 4] = np.clip(1.20 - v / s.cool * .9, 0., 1.2); k = P[:, 3] > 0; c = P[k, :3].mean(0) if k.any() else s.at; R = float((np.linalg.norm(P[:, :3] - c, axis=1) + P[:, 3])[k].max() + s.amp) if k.any() else 1.; return P, c, R, 0., min(max((u - s.dur * .8) / 1.3, 0.), 1.) * .98, u * .8
    def light(s, t):
        u = (t - s.t0) / s.slow
        if u < 0: return s.at, 0., s.wide * 3.
        return s.at + s.a * s.long * .75 * (1 - math.exp(-u * 3.)), min(1., .5 + u * 5.) * math.exp(-max(u - s.dur * .6, 0.) * 2.6), s.wide * 3.
# ------------------------------------------------------------------ pieces: boxes that turn as they fly. The ray is met with the box exactly, so they cost nothing
@njit(parallel=True, fastmath=True, cache=True)
def _boxes(Z, Cm, O, Lp, Lk, reach, sun, sunk, amb):
    H, W = Z.shape; M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); K = np.full((H, W), -1, np.int8); f = Cm[12] * W; nb = O.shape[0]; B = np.zeros((nb, 4))
    for n in range(nb):
        vx, vy, vz = O[n, 0] - Cm[0], O[n, 1] - Cm[1], O[n, 2] - Cm[2]; d = vx * Cm[3] + vy * Cm[4] + vz * Cm[5]; r = ln(O[n, 3], O[n, 4], O[n, 5])
        if d < .3: B[n, 0] = 1e9; continue
        r = r / max(d - r, .3) * f + 2; x, y = W / 2 + f * (vx * Cm[6] + vy * Cm[7] + vz * Cm[8]) / d, H / 2 - f * (vx * Cm[9] + vy * Cm[10] + vz * Cm[11]) / d; B[n, 0], B[n, 1], B[n, 2], B[n, 3] = x - r, y - r, x + r, y + r
    for j in prange(H):
        for n in range(nb):
            if j < B[n, 1] or j > B[n, 3]: continue
            o = O[n]; px, py, pz = Cm[0] - o[0], Cm[1] - o[1], Cm[2] - o[2]
            for i in range(max(int(B[n, 0]), 0), min(int(B[n, 2]) + 1, W)):
                sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = Cm[3] * Cm[12] + Cm[6] * sx + Cm[9] * sy; dy = Cm[4] * Cm[12] + Cm[7] * sx + Cm[10] * sy; dz = Cm[5] * Cm[12] + Cm[8] * sx + Cm[11] * sy; l = ln(dx, dy, dz); dx /= l; dy /= l; dz /= l
                t0, t1, ax, sg = -1e9, 1e9, 0, 1.; ok = True
                for k in range(3):
                    a, b, c = o[6 + 3 * k], o[7 + 3 * k], o[8 + 3 * k]; e = a * px + b * py + c * pz; v = a * dx + b * dy + c * dz; h = o[3 + k]
                    if abs(v) < 1e-9:
                        if abs(e) > h: ok = False
                        continue
                    ta, tb = (-h - e) / v, (h - e) / v; g = -1.
                    if ta > tb: ta, tb = tb, ta; g = 1.
                    if ta > t0: t0 = ta; ax = k; sg = g
                    t1 = min(t1, tb)
                if not ok or t0 > t1 or t0 < .05 or t0 > Z[j, i]: continue
                nx, ny, nz = o[6 + 3 * ax] * sg, o[7 + 3 * ax] * sg, o[8 + 3 * ax] * sg; x, y, z = Cm[0] + dx * t0, Cm[1] + dy * t0, Cm[2] + dz * t0; lx, ly, lz = Lp[0] - x, Lp[1] - y, Lp[2] - z; D = ln(lx, ly, lz) + 1e-9
                w = Lk * max(nx * lx + ny * ly + nz * lz, 0.) / D / (1 + (D / reach) ** 2); s = sunk * max(nx * sun[0] + ny * sun[1] + nz * sun[2], 0.)
                Z[j, i] = t0; M[j, i] = 0; T[j, i] = amb + w + s; K[j, i] = 14 if w > s and w > .12 else -1; q = (ax + 1) % 3; F[j, i] = (o[6 + 3 * q] * (x - o[0]) + o[7 + 3 * q] * (y - o[1]) + o[8 + 3 * q] * (z - o[2])) / o[15] * 14.
    return M, T, F, K
class Chunks:
    def __init__(s, seed, n, t0, at, speed=(4., 40.), size=(.3, 3.), aim=None, cone=180., vel=(0, 0, 0), spread=1., beams=.5, spin=2.2):
        r = np.random.default_rng(seed); s.t0, s.n = t0, n; d = r.normal(size=(n * 8, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
        if aim is not None: d = d[d @ _unit(aim) > math.cos(math.radians(cone))]
        while len(d) < n: d = np.concatenate([d, d])
        s.d = d[:n]; s.p = np.array(at, float) + s.d * spread * r.random((n, 1)); L = size[0] + (size[1] - size[0]) * r.random(n) ** 2.2; s.v = s.d * (speed[0] + (speed[1] - speed[0]) * r.random(n) ** 1.6 * (1 - .55 * L / size[1]))[:, None] + np.array(vel, float); s.L = L
        beam = r.random(n) < beams; s.h = np.where(beam[:, None], np.stack([L * .5, L * .05, L * .05], 1), np.stack([L * .32, L * (.14 + .16 * r.random(n)), L * .025], 1)); s.ax = r.normal(size=(n, 3)); s.ax /= np.linalg.norm(s.ax, axis=1, keepdims=True); s.w = (r.random(n) - .5) * 2 * spin * (1.2 - .7 * L / size[1]) * 2; Q = np.linalg.qr(r.normal(size=(n, 3, 3)))[0]; s.Q = Q
    def rows(s, t):
        u = t - s.t0
        if u < 0: return None
        a = s.w * u; c, q = np.cos(a), np.sin(a); x, y, z = s.ax.T; R = np.empty((s.n, 3, 3)); k = 1 - c
        R[:, 0, 0], R[:, 0, 1], R[:, 0, 2] = c + x * x * k, x * y * k - z * q, x * z * k + y * q; R[:, 1, 0], R[:, 1, 1], R[:, 1, 2] = y * x * k + z * q, c + y * y * k, y * z * k - x * q; R[:, 2, 0], R[:, 2, 1], R[:, 2, 2] = z * x * k - y * q, z * y * k + x * q, c + z * z * k
        A = np.einsum('nij,njk->nik', s.Q, np.transpose(R, (0, 2, 1))); return np.concatenate([s.p + s.v * u, s.h, A.reshape(s.n, 9), s.L[:, None]], 1)
    def draw(s, img, Z, cam, t, fire=None, sun=((-.6, -.4, .7), .35), ramp=(0, 1, 2, 3, 8, 9), amb=.04, k=5., pitch=5.5):
        O = s.rows(t)
        if O is None: return
        p, power, reach = fire.light(t) if fire is not None else (np.zeros(3), 0., 1.); h, w = Z.shape; Zf = Z.astype(np.float32); M, T, F, K = _boxes(Zf, cam.row(), O, np.asarray(p, float), k * power, reach, _unit(sun[0]), sun[1], amb); R = np.zeros((1, 8), np.int64); R[0, :len(ramp)] = ramp
        im = burin.engrave(M, T, F, K, R, np.array([len(ramp)]), np.zeros(1, np.int64), pitch * w / 1920, .08, LIN); q = M >= 0; img[q] = im[q]; Z[q] = Zf[q]
def sparks(seed, n, t0, at, speed=(6., 60.), life=(.3, 1.4), size=.1, aim=(0, 0, 1), cone=180., vel=(0, 0, 0), carry=1.):
    from sparks import Sparks
    if cone >= 180:                                                                                  # every way alike
        def aim(t, r=seed): g = np.random.default_rng(int(abs(t) * 1e7) + r * 7919).normal(size=3); return g / np.linalg.norm(g)
        cone = 8.
    S = Sparks(seed, n, t0, at=at, aim=aim, side=None, cone=cone, speed=speed, life=life, size=size, g=(0, 0, 0), vel=vel, carry=carry); f = S.draw; S.draw = lambda img, Z, cam, t, tail=2.2 / 24, cuts=(.22, 9.), fat=6., k=1.: f(img, Z, cam, t, tail, cuts, fat, k); return S
def shake(t, t0, amount=1., slow=1.):
    u = (t - t0) / slow
    if u < 0 or u > 1.6: return 0., 0.
    k = 26. * amount * math.exp(-u * 3.4); return k * math.sin(u * 47. + .6), k * .8 * math.sin(u * 39. + 2.1)
