"""Beads: blood that weighs nothing (register D), and globes of tea (E, F). Hundreds of small round things in the air, each with a dark side, a coloured body and one hard light in it.

    import beads
    B = beads.burst(seed=1, at=(x, y, z), dir=(1, 0, .2), n=300)             # flung from a point of the world in one direction; metres. Made once (it is quick, but keep it)
    B = beads.hang(seed=2, at=(x, y, z), size=(1.5, 1, .8), n=300)            # hanging about already, in a cloud that big (half its width, depth, height)
    B = beads.string(seed=3, pts=[(..), (..), (..)], n=24)                    # beads on a curve through these points, like a broken necklace; the thick ones still tied by threads
    B = beads.burst(..) + beads.string(..)                                    # they add up
    b = B(t)                                                                  # t seconds after the hit -> rows: x y z r squash angle group kind thread. flung, slowing, hanging, drifting
                                                                              #   bullet time: B(.10 + (t - hit) / 20.)      ordinary time: B(t - hit)
  Then into your picture, hidden by what is in front of them. One of the two:
    beads.lay(img, Z, cam, b, key=(-.6, .5, .6))                              # on the linear picture, after engraving: in picture(..., over=lambda img, Z, cam: beads.lay(img, Z, cam, b))
    beads.into(M, T, F, K, Z, cam, b, key=(..))                               # into the passes, before engraving; add beads.RAMPS to your ramps (materials 28 blood, 29 tea; or mats=(a, b))
  key: where their light comes from, as the CAMERA sees it (right, up, towards us); world=(x, y, z) instead: a lamp at that point, so that every bead has its own bright side; reach=metres: how far that lamp reaches (beyond it only their edges and a spark are left); front=.5: it is never quite behind them, so that each shows a red side.
  spark: the register of the hard light in each (10 A white; 15 F under a lamp; 14 E for a dawn). fill 0..1: how much red there is on the dark side (its edge always shows).
  ramp=((0, 13), (0, 14, 15)): dark to light, blood and tea. own size: a pinhead is r = .0015, a pea .004, a cherry .010, a plum .024.
  B.r, B.p0 .. are plain arrays: change them. b is a plain array: move it, cut it (b[b[:, 0] > 1]), add to it (np.vstack).
A thousand of them cost a few hundredths of a second."""
import sys, math, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[3]; [sys.path.append(q) for q in (str(ROOT / 'saga'), str(ROOT / 'saga/dock/common')) if q not in sys.path]
import numpy as np, burin
from numba import njit, prange
from burin import clamp
BLOOD, TEA = 28, 29
RAMPS = {BLOOD: [0, 13, 13, 10], TEA: [0, 14, 15, 10]}
def _u(v): v = np.asarray(v, float); return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
class Beads:
    """p0 places at the hit, v speed they leave with, tau how long they fly before they hang (s), w slow drift, r radius, e how much they wobble, ph phase, g group (threads and pairs share one), k kind 0 blood 1 tea, on: when it leaves, l thread: neighbours in the list with the same number (not 0) hang together"""
    F = ('p0', 'v', 'tau', 'w', 'r', 'e', 'ph', 'g', 'k', 'on', 'l')
    def __init__(s, **a): [setattr(s, f, np.asarray(a[f], float)) for f in s.F]
    def __add__(s, o):
        a = {f: np.concatenate([getattr(s, f), getattr(o, f)]) for f in s.F}; a['g'] = np.concatenate([s.g, o.g + (s.g.max() + 1 if len(s.g) else 0)]); a['l'] = np.concatenate([s.l, np.where(o.l > 0, o.l + (s.l.max() if len(s.l) else 0), 0)]); return Beads(**a)
    def __len__(s): return len(s.r)
    def __call__(s, t):
        q = np.maximum(t - s.on, 0.); gone = 1 - np.exp(-q / s.tau); p = s.p0 + s.v * (s.tau * gone)[:, None] + s.w * q[:, None]
        r = s.r * np.minimum(1., q / .02 + (s.on <= 0) * 1.); e = s.e * (.35 + .65 * np.exp(-q / 2.5)) * np.sin(s.ph + t * .035 / np.maximum(s.r, .002) ** .9 * .6); b = np.column_stack([p, r, e, s.ph + .4 * t, s.g, s.k, s.l]); return b[r > 1e-5]
def _sizes(g, n, small, big, steep=3.2): return small * (big / small) ** (g.uniform(0, 1, n) ** steep)
def _fill(n, **a):
    d = dict(p0=np.zeros((n, 3)), v=np.zeros((n, 3)), tau=np.ones(n), w=np.zeros((n, 3)), r=np.full(n, .004), e=np.zeros(n), ph=np.zeros(n), g=np.arange(n), k=np.zeros(n), on=np.zeros(n), l=np.zeros(n)); d.update(a); return Beads(**d)
def _neck(a, b, ra, rb, m, thin):
    """m places between two beads: a thread, thin in the middle -> places, radii"""
    u = np.arange(m) / (m - 1.); L = np.linalg.norm(b - a) + 1e-9; s = u * L; lo = thin * min(ra, rb); r = lo + (ra * .80 - lo) * np.exp(-(s / (ra * .55)) ** 1.2) * (s < L) + (rb * .80 - lo) * np.exp(-((L - s) / (rb * .55)) ** 1.2); return a + (b - a) * u[:, None], np.minimum(r, max(ra, rb) * .9)
def _apart(g, P, r, tries=60, gap=1.5):
    """the big ones move away from each other, so that they hang one by one and not in a bunch"""
    P = P.copy(); n = len(r)
    if n < 2: return P
    for _ in range(tries):
        d = P[:, None] - P[None]; l = np.linalg.norm(d, axis=2) + np.eye(n); need = np.maximum((r[:, None] + r[None]) * gap - l, 0) * (1 - np.eye(n))
        if need.max() <= 0: break
        P += (d / l[..., None] * need[..., None]).sum(1) * .35
    return P
def burst(seed=0, at=(0, 0, 0), dir=(1, 0, 0), n=300, speed=2.2, cone=30., small=.0011, big=.020, strings=3, pairs=2, tea=False, tau=.55, drift=.02, steep=4.2, reach=1.25, look=.25):
    """flung from `at` along dir, inside cone degrees; the fast ones far out and small. strings: long threads of beads among them, reach times as far as the rest; pairs: two that are just parting. steep: how rare the big ones are
    look: the second (after the hit) at which the big ones are to hang clear of each other"""
    g = np.random.default_rng(seed); at = np.asarray(at, float); f = _u(dir); a = _u(np.cross(f, (.3, .2, .93))); b = np.cross(f, a); c = math.radians(cone)
    def way(m, k=1.): th = g.uniform(0, 2 * math.pi, m); q = c * k * np.sqrt(g.uniform(0, 1, m)); return f * np.cos(q)[:, None] + (a * np.cos(th)[:, None] + b * np.sin(th)[:, None]) * np.sin(q)[:, None]
    r = _sizes(g, n, small, big, steep); d = way(n); s = speed * g.uniform(.12, 1., n) ** .75 * (1 - .50 * np.log(r / small) / math.log(big / small)); T = tau * (.55 + .9 * (r / big) ** .5); p0 = at + d * g.uniform(0, .03, n)[:, None]; v = d * s[:, None]; k = np.argsort(-r)[:min(n, 90)]; w = (T[k] * (1 - np.exp(-look / T[k])))[:, None]; v[k] = (_apart(g, p0[k] + v[k] * w, r[k], gap=2.1) - p0[k]) / w
    o = _fill(n, p0=p0, v=v, tau=T, w=g.normal(size=(n, 3)) * drift + d * drift, r=r, e=np.where(r > .3 * big, g.uniform(.03, .11, n), 0.), ph=g.uniform(0, 6.283, n), k=np.full(n, float(tea)))
    for i in range(strings):                                                   # a jet that is coming apart: whole near the root, then large, small, large, each as far from the next as it is thick; a heavy one at the tip
        d = way(1, 1.25)[0]; m = int(g.integers(24, 34)); e = np.where(np.arange(m) % 2 == 0, 1., g.uniform(.22, .48, m)); x = np.linspace(0, 1, m); rr = big * (.10 + .27 * x ** 1.3) * e * g.uniform(.7, 1.25, m); rr[-1] = big * g.uniform(.50, .75); q = np.concatenate([[0], np.cumsum((rr[1:] + rr[:-1]) * (1.6 + 1.5 * x[1:]) + big * .10)]); u = .05 + .95 * q / q[-1]; x1 = _u(np.cross(d, g.normal(size=3))); x2 = np.cross(d, x1); q1, q2, q3 = g.uniform(.30, .65) * g.choice((-1, 1)), g.uniform(.03, .07), g.uniform(0, 6.283)
        V = (d + x1 * (q1 * u ** 1.6)[:, None]) * u[:, None] + (x1 * np.sin(u * 7 + q3)[:, None] + x2 * np.cos(u * 6 + q3)[:, None]) * (q2 * u)[:, None]; V = V * speed * reach * g.uniform(.75, 1.05); P, R, N = [V], [rr], [np.zeros(m)]; end = g.uniform(.42, .60)
        for q in range(m - 1):
            if u[q] < end: x, y = _neck(V[q], V[q + 1], rr[q] / .3, rr[q + 1] / .3, 14, .20 * (1 - .6 * u[q] / end)); P.append(x); R.append(y * .3); N.append(np.full(14, q + 1.))
        P, R, N = np.concatenate(P), np.concatenate(R), np.concatenate(N); k = len(R); o = o + _fill(k, l=N, p0=np.repeat(at[None], k, 0), v=P, tau=np.full(k, tau), w=np.repeat((g.normal(size=(1, 3)) * drift * .5), k, 0), r=R, g=np.zeros(k), ph=np.zeros(k), k=np.full(k, float(tea)))
    for i in range(pairs): o = o + pair(int(g.integers(1 << 30)), at, way(1, .8)[0] * speed * g.uniform(.3, .65), big * g.uniform(.6, .95), tau=tau, tea=tea)
    return o
def pair(seed, at, v=(0, 0, 0), r=.012, tau=.6, tea=False, axis=None, gap=None):
    """two that are just parting (or joining): a waist between them"""
    g = np.random.default_rng(seed); x = _u(g.normal(size=3) if axis is None else axis); r2 = r * g.uniform(.55, .9); L = (r + r2) * (g.uniform(1.12, 1.35) if gap is None else gap); A, B = -x * L / 2, x * L / 2; P, R = _neck(A, B, r, r2, 16, .22); P = np.vstack([[A], [B], P]) + np.asarray(at, float); R = np.concatenate([[r, r2], R]); k = len(R)
    return _fill(k, l=np.r_[0, 0, np.ones(k - 2)], p0=P, v=np.repeat(np.asarray(v, float)[None], k, 0), tau=np.full(k, tau), r=R, g=np.zeros(k), k=np.full(k, float(tea)))
def hang(seed=0, at=(0, 0, 0), size=(1., 1., 1.), n=300, small=.0014, big=.024, pairs=2, tea=False, drift=.012, core=1.):
    """a cloud that hangs in the air. core > 1: closer together in the middle"""
    g = np.random.default_rng(seed); d = _u(g.normal(size=(n, 3))) * (g.uniform(0, 1, n) ** (core / 3.))[:, None]; r = _sizes(g, n, small, big); at = np.asarray(at, float); size = np.asarray(size, float)
    p0 = at + d * size; k = np.argsort(-r)[:min(n, 90)]; p0[k] = _apart(g, p0[k], r[k])
    o = _fill(n, p0=p0, w=g.normal(size=(n, 3)) * drift, r=r, e=np.where(r > .3 * big, g.uniform(.03, .10, n), 0.), ph=g.uniform(0, 6.283, n), k=np.full(n, float(tea)))
    for i in range(pairs): o = o + pair(int(g.integers(1 << 30)), at + _u(g.normal(size=3)) * size * g.uniform(.2, .8), (0, 0, 0), big * g.uniform(.55, .9), tea=tea)
    return o
def string(seed, pts, n=24, r=.007, tied=.35, sway=.02, tea=False):
    """a broken necklace along a smooth curve through pts; tied: how many of them still hold on to the next by a thread"""
    g = np.random.default_rng(seed); q = np.asarray(pts, float); m = len(q); x = np.linspace(0, m - 1, 400); i = np.clip(x.astype(int), 0, m - 2); f = (x - i)[:, None]; pad = np.vstack([2 * q[0] - q[1], q, 2 * q[-1] - q[-2]]); a, b, c, d = pad[i], pad[i + 1], pad[i + 2], pad[i + 3]; C = .5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - a - 3 * c + d) * f ** 3)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]); u = np.sort(np.linspace(0, 1, n) + g.normal(size=n) * .28 / n); u = np.clip(u, 0, 1) * s[-1]; at = lambda v: np.stack([np.interp(v, s, C[:, k]) for k in range(3)], -1); V = at(u); rr = r * np.exp(g.normal(size=n) * .55).clip(.25, 2.4); P, R, G, N = [V], [rr], [np.arange(n)], [np.zeros(n)]
    for k in range(n - 1):
        if g.uniform() < tied * 1.6 and np.linalg.norm(V[k + 1] - V[k]) < 5. * (rr[k] + rr[k + 1]): p, y = _neck(V[k], V[k + 1], rr[k], rr[k + 1], 18, .12); P.append(p); R.append(y); G.append(np.full(18, k)); N.append(np.full(18, k + 1.))
    P, R, G, N = np.concatenate(P), np.concatenate(R), np.concatenate(G), np.concatenate(N); k = len(R); lag = P @ np.array([3.1, 2.3, 4.7]); return _fill(k, l=N, p0=P, w=np.stack([np.sin(lag), np.cos(lag * 1.3), np.sin(lag * .7 + 1)], 1) * sway * .3, r=R, g=G, k=np.full(k, float(tea)))
# ------------------------------------------------------------------ drawing
@njit(parallel=True, fastmath=True, cache=True)
def _draw(mode, img, M, T, F, K, Z, C, b, key, world, spark, fill, pitch, lin, ramp, nr, mats, soft, reach, front):
    """mode 0: on the picture; 1: into the passes"""
    H, W = Z.shape; n = b.shape[0]; f = C[12] * W; X = np.zeros(n); Y = np.zeros(n); D = np.zeros(n); R = np.zeros(n); G = np.zeros((n, 2)); LX = np.zeros((n, 3)); LP = np.ones(n)
    for i in prange(n):
        x, y, z = b[i, 0] - C[0], b[i, 1] - C[1], b[i, 2] - C[2]; d = x * C[3] + y * C[4] + z * C[5]; D[i] = d; d = max(d, .02); r_, u_ = x * C[6] + y * C[7] + z * C[8], x * C[9] + y * C[10] + z * C[11]; X[i] = W / 2 + f * r_ / d; Y[i] = H / 2 - f * u_ / d; R[i] = f * b[i, 3] / d
        lx, ly, lz = key[0], key[1], key[2]
        if world[3] > 0:
            x, y, z = world[0] - b[i, 0], world[1] - b[i, 1], world[2] - b[i, 2]; lx, ly, lz = x * C[6] + y * C[7] + z * C[8], x * C[9] + y * C[10] + z * C[11], -(x * C[3] + y * C[4] + z * C[5]); lz = max(lz, front * math.sqrt(lx * lx + ly * ly))
            if reach > 0: LP[i] = min(1.35 / (1 + (x * x + y * y + z * z) / (reach * reach)), 1.)
        q = math.sqrt(lx * lx + ly * ly + lz * lz) + 1e-9; LX[i, 0] = lx / q; LX[i, 1] = ly / q; LX[i, 2] = lz / q
    first = np.full(n + 1, -1)                                                 # the first of a group: the lines of a thread are counted from there
    for i in range(n):
        g = int(b[i, 6]); g = g if 0 <= g <= n else n
        if first[g] < 0: first[g] = i
        G[i, 0] = X[first[g]]; G[i, 1] = Y[first[g]]
    B = 60
    for q_ in prange(B):
        y0, y1 = q_ * H // B, (q_ + 1) * H // B
        for i in range(n):
            if D[i] < .05: continue
            R0 = R[i]; ra = max(R0, soft); e = b[i, 4]; ext = ra * (1 + abs(e)) + 1.5; ja, jb = max(int(Y[i] - ext), y0), min(int(Y[i] + ext) + 2, y1)
            if ja >= jb or X[i] + ext < 0 or X[i] - ext > W: continue
            ia, ib = max(int(X[i] - ext), 0), min(int(X[i] + ext) + 2, W); ca, sa = math.cos(b[i, 5]), math.sin(b[i, 5]); lx, ly, lz = LX[i, 0], LX[i, 1], LX[i, 2]; k = int(b[i, 7]); tie = k >= 10; k = k % 10; hx, hy, hz = lx, ly, lz + 1.; q = math.sqrt(hx * hx + hy * hy + hz * hz) + 1e-9; hx /= q; hy /= q; hz /= q
            ax, ay, az = -ly * .5 + .28, .86, .42; q = math.sqrt(ax * ax + ay * ay + az * az); ax /= q; ay /= q; az /= q; hs = max(.20, min(.22 * pitch / max(ra, .5), .60)) if ra < 14 * pitch else .17; hs = 0. if (ra < .42 * pitch and (i % 3 or tie)) or (tie and ra < .8 * pitch) else hs; dim = min(1., R0 / soft) if soft > 0 else 1.; nl_ = ra / pitch
            for y in range(ja, jb):
                for x in range(ia, ib):
                    u, v = (x + .5 - X[i]) / ra, (Y[i] - y - .5) / ra
                    if e != 0.: a, c = (u * ca + v * sa) / (1 + e), (-u * sa + v * ca) / (1 - e); u, v = a * ca - c * sa, a * sa + c * ca
                    q = math.sqrt(u * u + v * v); cov = clamp((1 - q) * ra + .5, 0., 1.) * dim
                    if cov <= 0.: continue
                    w = math.sqrt(max(1 - q * q, 0.)); sx, sy = (x + .5 - W / 2) / f, (H / 2 - y - .5) / f; d = (D[i] - b[i, 3] * w) * math.sqrt(1 + sx * sx + sy * sy)
                    if d >= Z[y, x]: continue
                    if q > 1: u /= q; v /= q
                    nl = u * lx + v * ly + w * lz; t = clamp((nl + .22 - .9 * (1 - LP[i])) / .62, 0., 1.); rim = clamp((q - .80) / .16, 0., 1.) * fill if nl < .1 else 0.; t = max(t, rim); t2 = clamp((nl - .50) / .42, 0., 1.); sp = math.sqrt((u - hx) ** 2 + (v - hy) ** 2)
                    if mode == 1:
                        if cov < .5: continue
                        m = int(mats[k]); M[y, x] = m; Z[y, x] = d; K[y, x] = -1; F[y, x] = ((x + .5 - G[i, 0]) * ax + (G[i, 1] - y - .5) * ay + w * ra * az) / pitch
                        T[y, x] = .9999 if sp < hs else (.333 * t if t < 1 else .36 + .30 * t2 if k == 1 else .5)
                        if sp < hs: K[y, x] = int(spark)
                        continue
                    # one tone in lines, as burin.engrave does it
                    n_ = int(nr[k]); tt = t if n_ == 2 else (t * .5 if t < 1 else .5 + .5 * t2); s_ = clamp(tt, 0., .9999) * (n_ - 1); lo = int(s_); s_ -= lo; hi = int(ramp[k, lo + 1]); lo = int(ramp[k, lo]); s_ = clamp((s_ - .08) / .84, 0., 1.)
                    if s_ <= 0: a = 0.
                    elif s_ >= 1: a = 1.
                    else:
                        ww = max(w, .06); g = math.sqrt((ax - az * u / ww) ** 2 + (ay - az * v / ww) ** 2) + 1e-6; fph = ((x + .5 - G[i, 0]) * ax + (G[i, 1] - y - .5) * ay + w * ra * az) / pitch
                        lv = math.log2(g); o = math.floor(lv); fr = lv - o; s = fph / 2.0 ** o * .5; r = s - math.floor(s); px = g / pitch / 2.0 ** o * .5; wide = min(s_ * .25 * (1 + fr), .5); thin = s_ * .25 * (1 - fr); a = max(clamp((wide - min(r, 1 - r)) / px + .5, 0., 1.), clamp((thin - abs(r - .5)) / px + .5, 0., 1.) if thin > .15 * px else 0.)
                        if px > .45: a = s_
                        h = clamp((nl_ - 1.3) / 1.2, 0., 1.)
                        if h < 1: a = a * h + (1 - h) * clamp((s_ - .42) * min(ra, 8.) + .5, 0., 1.)                    # too small for lines: a dark side and a red one
                    z = clamp((hs - sp) * ra + .5, 0., 1.)
                    for c_ in range(3): p = lin[lo, c_] * (1 - a) + lin[hi, c_] * a; p = p * (1 - z) + lin[int(spark), c_] * z; img[y, x, c_] = img[y, x, c_] * (1 - cov) + p * cov
                    if cov > .5: Z[y, x] = d
def _tie(b, C, W):
    """threads: as many balls between two neighbours as it takes for one smooth line. Their kind + 10"""
    if b.shape[1] < 9: return b[:, :8]
    i = np.flatnonzero((b[:-1, 8] > 0) & (b[:-1, 8] == b[1:, 8])); o = b[b[:, 8] == 0][:, :8]
    if not len(i): return o
    f = C[12] * W; d = np.maximum((b[i, :3] - C[:3]) @ C[3:6], .03); r = np.minimum(b[i, 3], b[i + 1, 3]) * f / d; m = np.clip(np.ceil(np.linalg.norm(b[i + 1, :3] - b[i, :3], axis=1) * f / d / np.maximum(r * .5, .6)), 1, 260).astype(int); j = np.repeat(i, m); u = (np.concatenate([np.arange(q) for q in m]) / np.repeat(m, m))[:, None]; q = b[j, :8] * (1 - u) + b[j + 1, :8] * u; q[:, 4] = 0; q[:, 6] = b[j, 6]; q[:, 7] = b[j, 7] + 10; return np.vstack([o, q])
def _args(b, cam, W, key, world, ramp):
    C = cam.row(); b = _tie(np.asarray(b, float), C, W); d = (b[:, :3] - C[:3]) @ C[3:6]; b = b[np.argsort(-d)] if len(b) else b; rp = np.zeros((2, 4)); nr = np.zeros(2)
    for i, r in enumerate(ramp): rp[i, :len(r)] = r; nr[i] = len(r)
    return b, C, _u(key), np.array([*(world if world is not None else (0, 0, 0)), float(world is not None)]), rp, nr
_N2 = np.zeros((1, 1), np.int16), np.zeros((1, 1), np.float32), np.zeros((1, 1), np.float32), np.zeros((1, 1), np.int8)
def lay(img, Z, cam, b, key=(-.55, .55, .62), world=None, spark=10, fill=.8, pitch=5.2, ramp=((0, 13), (0, 14, 15)), soft=.9, hide=True, reach=0., front=-.25):
    """on the linear picture (H, W, 3), tested against Z (distance from the eye, as trace gives it; 1e9 where there is nothing) and written into it. -> img
    pitch: the engraved lines on them, in pixels at 1920. soft: nothing is drawn smaller than this many samples (it gets fainter instead). hide=False: Z is left as it was"""
    if len(b) == 0: return img
    H, W = Z.shape; b, C, k, w, rp, nr = _args(b, cam, W, key, world, ramp); Z = Z if hide else Z.copy(); s = W / 1920.
    if img.dtype != np.float32: raise TypeError('beads.lay wants the linear float32 picture (what engrave returns, before burin.down)')
    _draw(0, img, *_N2, Z, C, b, k, w, spark, fill, pitch * s, burin.LIN, rp, nr, np.zeros(2), soft, reach, front); return img
def into(M, T, F, K, Z, cam, b, key=(-.55, .55, .62), world=None, spark=10, fill=.8, mats=(BLOOD, TEA), pitch=5.2, reach=0., front=-.25):
    """into the five passes, before burin.engrave. Your ramps need beads.RAMPS"""
    if len(b) == 0: return
    H, W = Z.shape; b, C, k, w, rp, nr = _args(b, cam, W, key, world, ((0, 13), (0, 14, 15))); _draw(1, np.zeros((1, 1, 3), np.float32), M, T, F, K, Z, C, b, k, w, spark, fill, pitch * W / 1920., burin.LIN, rp, nr, np.array(mats, float), 0., reach, front)
if __name__ == '__main__':
    import time, crimson, cv2
    W, H = 1280, 720; cam = burin.Cam((0, -2.2, 0), (0, 0, 0), 35); w, h = W * 2, H * 2; out = []
    B = burst(1, (-.75, 0, 0), (1, 0, .12), 400) + burst(3, (-.75, 0, -.35), (1, .1, .1), 60, tea=True, big=.035, strings=2) + string(4, [(-.9, 0, .45), (-.3, .1, .35), (.3, -.1, .5), (.9, 0, .3)], 26); print(len(B), 'beads')
    for t in (.08, .35, 1.5, 6.):
        img = np.zeros((h, w, 3), np.float32); img[:] = burin.LIN[0]; Z = np.full((h, w), 1e9, np.float32); b = B(t); lay(img, Z, cam, b); img[:] = burin.LIN[0]; Z[:] = 1e9; t0 = time.time(); lay(img, Z, cam, b); print('%.3f s' % (time.time() - t0)); out.append(burin.down(img, 2))
    p = ROOT / 'out/dock/wip/bullet'; p.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(p / 'beads.png'), np.vstack([np.hstack(out[:2]), np.hstack(out[2:])])[..., ::-1])
