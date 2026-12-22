"""Sparks, for everybody's shots. Hard-edged tapered streaks in three registers (A, then E, then D, then nothing), that fly, fall, bounce, and say where their light is.
Only a BURST is particles. A steady stream is drawn better as a ruled fan with a white root (STYLE.md, rule 19): thousands of streaks that change places every frame flash (measured: 54% of a patch, where 25% is the limit).

    from sparks import Sparks

    S = Sparks(seed=3, n=900, t0=.55, at=(x, y, z), aim=(-.3, 0, 1), cone=40, speed=(6, 30), life=(.5, 1.9), planes=[(p, n), ...])      a burst at second .55
    S = Sparks(seed=4, n=1500, t0=1.3, t1=3.6, at=lambda t: ..., vel=lambda t: ..., aim=(-1, 0, .35), cone=(28, 8), side=(0, 0, 1))      a stream from something that moves
    S.draw(img, Z, cam, t)            into your picture BEFORE burin.down: linear float (h, w, 3); Z: distance along the ray for each pixel, or None; any supersampling
    S.draw8(im, cam, t, Z=None)       the same into a finished uint8 RGB picture
    p, power = S.light(t)             the middle of what is burning, and how much of it (1 when a tenth of n has just been lit; a burst starts near 10, so cap it): put a burin.light(1, p, 3 * power, 14, reach) there
    S.last                            the second at which the last one goes out

Make the object ONCE (module level, or functools.lru_cache), not in every frame: everything random is decided when it is made, and a frame depends on t alone.

at, vel     where they are born and how fast that place is moving (metres, or whatever unit your camera is in; metres a second). Numbers, or functions of t. A share `carry` of vel is given to each spark: 0 leaves them behind, 1 throws them along.
aim, cone   the way they fly, and how far off it, in degrees: one number, or (a, b) for a flat fan, a toward `side` and b across it.
speed, life (slowest, fastest), (shortest, longest). Most are slow and short; a few are not.
g           what pulls them, (0, 0, -9.8) by default. There is no air here: they fly in clean arcs.
planes      [(a point, the normal), ...]: they bounce off the side the normal points to. bounce: how much of the speed comes back; rub: how much of the speed along the plane is lost each time.
size        how thick, in your unit; it is never drawn thinner than .9 px at 1920 nor fatter than `fat` px.
when        for a stream: a function 0..1 -> 0..1 that says how births are shared out over t0..t1 (default evenly). For several spits in a row make several Sparks.
tail        seconds of flight that a streak shows. A frame and a half reads as speed; longer reads as a firework.
cuts        the shares of its life at which a spark turns from A to E and from E to D."""
import math, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / 'saga') not in sys.path: sys.path.insert(0, str(ROOT / 'saga'))
import numpy as np, cv2, burin
def _f(v): return v if callable(v) else (lambda t, a=np.array(v, float): a)
def _unit(v): v = np.array(v, float); return v / np.linalg.norm(v)
class Sparks:
    def __init__(s, seed, n, t0, t1=None, at=(0, 0, 0), vel=(0, 0, 0), aim=(0, 0, 1), cone=35., side=None, speed=(4., 14.), life=(.25, .9), g=(0, 0, -9.8), planes=(), bounce=.45, rub=.25, carry=.35, size=.035, when=None, bounces=4):
        r = np.random.default_rng(seed); s.n = n; u = np.sort(r.random(n)); at, vel, aim = _f(at), _f(vel), _f(aim)
        s.b = t0 + (.07 * u ** 2 if t1 is None else (t1 - t0) * (u if when is None else np.array([when(q) for q in u])))
        p = np.array([at(t) for t in s.b], float); w = np.array([vel(t) for t in s.b], float); A = np.array([_unit(aim(t)) for t in s.b])
        S = _unit(side) if side is not None else _unit(np.cross(A[0], (.31, .17, .94) if abs(A[0][2]) < .9 else (1, .2, 0))); S = S - A * (A @ S)[:, None]; S /= np.linalg.norm(S, axis=1, keepdims=True); B = np.cross(A, S)
        a, b = np.radians(cone if np.ndim(cone) else (cone, cone)); q, f = np.sqrt(r.random(n)), r.random(n) * 2 * math.pi; x, y = a * q * np.cos(f), b * q * np.sin(f); m = np.hypot(x, y); d = A * np.cos(m)[:, None] + (S * x[:, None] + B * y[:, None]) * np.sinc(m / math.pi)[:, None]
        v = d * (speed[0] + (speed[1] - speed[0]) * r.random(n) ** 1.7)[:, None] + w * carry; s.life = life[0] + (life[1] - life[0]) * r.random(n) ** 1.9; s.size = size * (.55 + 1.6 * r.random(n) ** 4); s.g = np.array(g, float); s.home = at; s.last = float((s.b + s.life).max())
        # the pieces of each flight: from a second (since birth), a place and a speed; a new piece at every bounce
        T, P, V = [np.zeros(n)], [p], [v]
        for _ in range(bounces if len(planes) else 0):
            hit = np.full(n, 1e9); N = np.zeros((n, 3))
            for c, m in planes:
                m = _unit(m); h = np.maximum((P[-1] - np.array(c, float)) @ m, 0.) + 1e-6; vn = V[-1] @ m; gn = s.g @ m; D = vn * vn - 2 * gn * h
                with np.errstate(all='ignore'): t = np.where(abs(gn) > 1e-6, (-vn - np.sqrt(np.maximum(D, 0))) / gn, np.where(vn < 0, -h / vn, 1e9)); t = np.where((D < 0) | (t < 1e-4) | ~np.isfinite(t), 1e9, t)
                k = t < hit; hit[k] = t[k]; N[k] = m
            hit = np.minimum(hit, 1e6); at_ = P[-1] + V[-1] * hit[:, None] + .5 * s.g * (hit ** 2)[:, None]; v_ = V[-1] + s.g * hit[:, None]; vn = (v_ * N).sum(1, keepdims=True); along = v_ - vn * N; v_ = along * (1 - rub) + N * abs(vn) * bounce
            gone = hit > 1e5; at_[gone], v_[gone] = P[-1][gone], V[-1][gone]; T.append(T[-1] + hit); P.append(at_ + N * 1e-4); V.append(v_)
        s.T, s.P, s.V = np.array(T), np.array(P), np.array(V)
    def pos(s, t, i):
        """where sparks i are at second t; before one is born it is where it will be born"""
        a = np.maximum(t - s.b[i], 0.); k = (s.T[:, i] <= a).sum(0) - 1; u = (a - s.T[k, i])[:, None]; return s.P[k, i] + s.V[k, i] * u + .5 * s.g * u * u
    def alive(s, t): a = t - s.b; return np.flatnonzero((a >= 0) & (a < s.life))
    def light(s, t):
        i = s.alive(t)
        if not len(i): return np.array(s.home(min(t, s.last)), float), 0.
        w = (1 - (t - s.b[i]) / s.life[i]) ** 2; p = s.pos(t, i); return (p * w[:, None]).sum(0) / w.sum(), float(w.sum() / (.1 * s.n))
    def _streaks(s, cam, t, w, h, Z, tail, cuts, fat, k):
        """polygons by register, far to near"""
        i = s.alive(t); out = {10: [], 14: [], 13: []}
        if not len(i): return out
        f = w * cam.mm / 36; a = (t - s.b[i]) / s.life[i]; Q = []; D = None
        for q in (0., .5, 1.):
            d = s.pos(t - q * tail, i) - cam.eye; z = d @ cam.f; D = z if D is None else D; zz = np.where(z > 1e-3, z, np.nan); Q.append(np.stack([w / 2 + f * (d @ cam.r) / zz, h / 2 - f * (d @ cam.u) / zz], 1)); L = np.linalg.norm(d, axis=1) if q == 0 else L
        Q = np.array(Q); one = w / 1920; wide = np.clip(s.size[i] * k * f / np.where(D > 1e-3, D, 1e9), .9 * one, fat * one) * np.where(a > .85, .6, 1.)
        ok = np.isfinite(Q).all((0, 2)) & (Q[0, :, 0] > -w * .3) & (Q[0, :, 0] < w * 1.3) & (Q[0, :, 1] > -h * .5) & (Q[0, :, 1] < h * 1.5)
        if Z is not None:
            x, y = np.clip(np.nan_to_num(Q[0, :, 0]), 0, w - 1).astype(int), np.clip(np.nan_to_num(Q[0, :, 1]), 0, h - 1).astype(int); q = Z.shape[0] / h; ok &= L < Z[np.minimum((y * q).astype(int), Z.shape[0] - 1), np.minimum((x * q).astype(int), Z.shape[1] - 1)] * 1.002 + 1e-3
        for j in np.flatnonzero(ok)[np.argsort(-L[ok])]:
            A, B, C = Q[:, j]; e = A - C; m = math.hypot(*e); g = wide[j] / 2
            if m < wide[j]: e, m = np.array([g * 1.6, 0.]), g * 1.6; C = A - e; B = A - e / 2
            n1 = np.array([-e[1], e[0]]) / m; ab = A - B; mb = math.hypot(*ab) + 1e-9; na = np.array([-ab[1], ab[0]]) / mb; tip = A + ab / mb * g
            out[10 if a[j] < cuts[0] else 14 if a[j] < cuts[1] else 13].append(np.array([tip, A + na * g, B + n1 * g * .75, C + n1 * g * .15, C - n1 * g * .15, B - n1 * g * .75, A - na * g]))
        return out
    def _ink(s, img, pal, cam, t, Z, tail, cuts, fat, k):
        h, w = img.shape[:2]; polys = s._streaks(cam, t, w, h, Z, tail, cuts, fat, k)
        for reg in (13, 14, 10):
            if not polys[reg]: continue
            m = np.zeros((h, w), np.uint8)
            for q in polys[reg]: cv2.fillConvexPoly(m, np.clip(q * 16 - 8, -2 ** 20, 2 ** 20).round().astype(np.int32), 255, cv2.LINE_AA, 4)
            j, i = np.nonzero(m); a = (m[j, i] / 255.)[:, None].astype(np.float32); img[j, i] = img[j, i] * (1 - a) + pal[reg] * a + (.5 if img.dtype == np.uint8 else 0)
        return img
    def draw(s, img, Z, cam, t, tail=1.5 / 24, cuts=(.28, .78), fat=7., k=1.): return s._ink(img, burin.LIN, cam, t, Z, tail, cuts, fat, k)
    def draw8(s, im, cam, t, Z=None, tail=1.5 / 24, cuts=(.28, .78), fat=7., k=1.): return s._ink(im, burin.SRGB * 255, cam, t, Z, tail, cuts, fat, k)
if __name__ == '__main__':                                                                      # a look at it: a slide, and a burst in a fold
    cam = burin.Cam(np.array([0., -34., 5.]), np.array([2., 0., 5.5]), 32); W, H = 960, 540; fold = [((0, 0, 0), (0, 0, 1)), ((9, 0, 0), (-math.sin(1.1), 0, math.cos(1.1)))]
    A = Sparks(5, 1400, 0., 1.1, at=lambda t: (-22 + 26 * t, 0, .3), vel=(26, 0, 0), aim=(-.8, 0, .55), cone=(24, 9), side=(0, 0, 1), speed=(4, 22), life=(.3, 1.3), planes=fold); B = Sparks(6, 1600, 1.1, at=(7.4, 0, 1.2), vel=(20, 0, 0), aim=(-.15, -.1, 1), cone=(62, 40), side=(1, 0, 0), speed=(4, 27), life=(.5, 2.4), planes=fold)
    out = []
    for t in (.3, .8, 1.1, 1.17, 1.3, 1.6, 2.1, 2.9):
        im = np.zeros((H, W, 3), np.float32) + burin.LIN[0]; Z = np.full((H, W), 1e9, np.float32); A.draw(im, Z, cam, t); B.draw(im, Z, cam, t); im = burin.down(im, 1); cv2.putText(im, '%.2f  light %.2f %.2f' % (t, A.light(t)[1], B.light(t)[1]), (8, 18), 0, .45, (200, 200, 200), 1); out.append(im)
    p = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / 'out/sparks.png'); cv2.imwrite(p, np.vstack([np.hstack(out[k:k + 2]) for k in range(0, 8, 2)])[..., ::-1]); print(p)
