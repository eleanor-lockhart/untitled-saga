"""M2: a black glove on an orange shoulder. The shoulder is a body, the coat is a sheet of real cloth over it (round 2's solver), the glove is common/hand.py and a body too: it presses, and what it holds goes with it.
    state(k)                          the cloth at drawing k (two frames each), and the hand's vector; worked out once, all drawings together, in cache/
    draw(cam, W, H, k, lights, ...)   -> a layer for the coat, a layer for the glove with its sleeve
Axes: x to screen right (her neck), y away from us, z up; the middle of the shoulder is the origin. She faces us (-y)."""
import sys, math, hashlib, os, time, pathlib
HERE = pathlib.Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent / 'common'), str(HERE.parent / 'host')):
    if _p not in sys.path: sys.path.append(_p)
import numpy as np
from numba import njit, prange
import scientist as SC, hand as HN, burin, hkit
from burin import cap, ell, smin, smax, clamp, ln, LIN
from tools import keys, sm, mix
Cloth, cons_pass, self_pass, loop, edges, normals, calm = SC.Cloth, SC._cloth.cons_pass, SC._cloth.self_pass, SC._cloth.loop, SC._cloth.edges, SC._cloth.normals, SC._cloth.calm
HIT, HOLD, N, END = .32, .84, HN.N, 1.25                                              # when it lands, when it grips: clock.py's cues
SINK, BACK, NP_ = HN.N, HN.N + 11, HN.N + 12; KEEP = .0095                            # P: the hand's vector; how far the shoulder has given way (down); the hand's ball (4); its sleeve (6, see arm); how far the shoulder is drawn back
@njit(fastmath=True, cache=True)
def flesh(x, y, z):
    """a shoulder in a coat: from the neck out, over, and down the arm"""
    d = cap(x, y, z, .34, .025, .069, -.055, .005, -.066, .096, .086); d = smin(d, cap(x, y, z, -.084, .005, -.085, -.165, -.010, -.42, .083, .066), .035); return smin(d, ell(x - .16, y - .02, z + .27, .22, .130, .22), .07)
@njit(fastmath=True, cache=True)
def body(x, y, z, P):
    """the shoulder, which makes room for the hand; and the hand"""
    d = flesh(x, y - P[BACK], z + P[SINK]); q = ln(x - P[N + 1], y - P[N + 2], z - P[N + 3]) - P[N + 4]
    if q > .02: return d
    h = HN.hand(x, y, z, P[:N])[0]; return min(h, smax(d, KEEP - h, .006))
@njit(parallel=True, fastmath=True, cache=True)
def push(X, Q, w, fr, P, thick):
    for i in prange(X.shape[0]):
        if w[i] == 0: continue
        x, y, z = X[i]; d = body(x, y, z, P)
        if d < thick:
            e = 8e-4; gx = body(x + e, y, z, P) - body(x - e, y, z, P); gy = body(x, y + e, z, P) - body(x, y - e, z, P); gz = body(x, y, z + e, P) - body(x, y, z - e, P); n = math.sqrt(gx * gx + gy * gy + gz * gz) + 1e-12; gx /= n; gy /= n; gz /= n; p = min(thick - d, .006); x += gx * p; y += gy * p; z += gz * p
            tx, ty, tz = x - Q[i, 0], y - Q[i, 1], z - Q[i, 2]; k = tx * gx + ty * gy + tz * gz; tx -= k * gx; ty -= k * gy; tz -= k * gz; t = math.sqrt(tx * tx + ty * ty + tz * tz) + 1e-12; f = min(1., fr * p / t); X[i, 0] = x - tx * f; X[i, 1] = y - ty * f; X[i, 2] = z - tz * f
AIR = HN.shape((8, 2, -5, -13), ((4, 12, 8), (8, 14, 8), (8, 15, 9), (6, 15, 10)), (46, 14, 30, 8, 8)); LAID = HN.shape((8, 2, -5, -13), ((25, 24, 16), (30, 25, 16), (30, 26, 16), (28, 27, 17)), (44, 24, 34, 12, 14)); DUG = HN.shape((9, 2, -6, -15), ((26, 40, 26), (30, 42, 26), (30, 42, 26), (28, 42, 26)), (42, 30, 32, 20, 26))
def _onto(kw, sh, s, y, gap):
    """the same shape, every finger bent until its pad lies on the coat (gap < 0: until it is so far in it)"""
    q = {k: v.copy() for k, v in sh.items()}
    for i in range(4):
        lo, hi = .15, 2.4
        for _ in range(14):
            m = (lo + hi) / 2; q['curl'][i] = sh['curl'][i] * m; p = HN.where(HN.pose(shape=q, **kw), i, 'pad')
            if flesh(p[0], p[1] - y, p[2] + s) > gap: lo = m
            else: hi = m
        q['curl'][i] = sh['curl'][i] * lo
    return q
def sink(t): return keys(t, (HIT - .02, 0.), (HIT + .08, .017), (HIT + .19, .011), (HOLD - .12, .011), (HOLD - .02, .015), (HOLD + .08, -.001), (END, -.003))
def back(t): return keys(t, (HOLD - .05, 0.), (HOLD + .08, .013), (END, .016))
def grip(t): return keys(t, (HOLD - .15, 0.), (HOLD - .02, .85), (HOLD + .08, 1.))
_h = {}
def the_hand(t):
    """his right hand, from behind her and above. It lands on the palm, the fingers come down after, long, along the shoulder; then the fingertips go in, the knuckles rise, and it draws what it has up and back"""
    if t in _h: return _h[t]
    up = keys(t, (0, .150), (.083, .118), (.167, .086), (.25, .042), (HIT, 0.), (END, 0.)); f = keys(t, (HIT - .06, 0.), (HIT + .07, 1.)); g = grip(t); s, y = sink(t), back(t)
    at = np.array([-.012, .066, .060]) + np.array([-.10, .42, 1.]) * up + np.array([0, .004, .016]) * g + np.array([0, y, -s])
    kw = dict(at=at, f=(.03, -1, -.10 + 1.6 * up - .10 * g), n=(-.02, -.10, -1), right=True, scale=1.14, thick=1.22, fore=(.16, .78, .62), forelen=.10, bare=(0, 0, 0, 0, 0))
    sh = AIR if f <= 0 else HN.blend(AIR, HN.blend(_onto(kw, LAID, s, y, .0045), _onto(kw, DUG, s, y, -.004), g) if g > 0 else _onto(kw, LAID, s, y, .0045), f); _h[t] = HN.pose(shape=sh, **kw); return _h[t]
def vec(t):
    P = np.zeros(NP_); h = the_hand(t); P[:N] = h; P[SINK] = sink(t); P[BACK] = back(t); P[N + 1:N + 4] = HN._world(h, h[26:29]); P[N + 4] = h[29] * h[12]; a = h[16:19]; P[N + 5:N + 8] = h[0:3]; P[N + 8:N + 11] = a[0] * h[3:6] + a[1] * h[6:9] + a[2] * h[9:12]; return P
H_ = .0056; KEY = 'b3'; ARMHOLE = -.082
def cut():
    """the pattern: u from the hem of the sleeve (-) over the shoulder to the neck (+), v from the back (-) over the top (0) down the front (+); the sleeve is cut away from the front below the armhole"""
    a, b = np.arange(-.40, .345, H_), np.arange(-.165, .345, H_); u, v = np.meshgrid(a, b); p = np.array([(.345, .070), (.20, .021), (.05, -.030), (-.045, -.064), (-.078, -.086), (-.098, -.135), (-.125, -.23), (-.175, -.42)]); s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    from scipy.interpolate import CubicSpline
    C = CubicSpline(s, p); q = .345 - u; c = C(q); T = C(q, 1); T /= np.linalg.norm(T, axis=-1, keepdims=True); O = np.stack([T[..., 1], -T[..., 0]], -1); R = np.interp(q, [0, .40, .46, .75], [.112, .104, .100, .084]); m = 1.35; th = v / R; k = np.abs(th) > m
    out = np.where(k, R * math.cos(m) - (np.abs(v) - m * R), R * np.cos(th)); y = np.where(k, -np.sign(v) * R * math.sin(m), -R * np.sin(th)) + .008; X = np.stack([c[..., 0] + O[..., 0] * out, y, c[..., 1] + O[..., 1] * out], -1); g = Cloth()
    idx = g.sheet(u, v, X, 0, bend=1., fric=.5, keep=~((u < ARMHOLE - .004) & (v > .150 + .9 * np.clip(.10 + u - ARMHOLE, 0, 1)))); g.pin(idx[:, -1], 'neck'); g.pin(idx[-1][u[-1] > ARMHOLE], 'hem'); g.done(); return g, idx, u
def work_out(say=True):
    f = HERE / 'cache' / ('stamp_' + hashlib.md5((KEY + str(H_) + ''.join(repr(np.round(vec(t), 6).tolist()) for t in np.arange(0, END, .04))).encode()).hexdigest()[:12] + '.npz')
    if f.exists(): return f
    t0 = time.time(); g, idx, U = cut(); X = g.x.copy(); V = np.zeros_like(X); w = np.ones(len(X)); sub = 720; dt = 1. / sub; m = g.map; neck, hem = m[idx[:, -1]], m[idx[-1][U[-1] > ARMHOLE]]; neck = neck[neck >= 0]; hem = hem[hem >= 0]; w[neck] = 0; w[hem] = .02; rest = {}; settle = 1.1; out = []; hold = None; n1 = int((settle + END) * sub)
    for s in range(n1):
        t = s * dt - settle; P = vec(round(max(t, 0.), 3))
        if t < 0: P[N + 1:N + 4] = 9.
        Q = X.copy(); V[:, 2] -= 9.8 * dt * (w > 0); V *= 1 - (3. if t < -.3 else 7.) * dt; q = np.linalg.norm(V, axis=1, keepdims=True); V *= np.minimum(1, 2.5 / (q + 1e-9)); X = X + V * dt; X[neck] = Q[neck]
        if t < -.35: rest['neck'] = X[neck].copy(); rest['hem'] = X[hem].copy()
        else: X[neck] = rest['neck'] + np.array([0, P[BACK] * .5, -P[SINK] * .5]); X[hem] = X[hem] * .6 + (rest['hem'] + np.array([0, P[BACK] * .3, -P[SINK] * .6])) * .4                    # the rest of the coat hangs on it
        cons_pass(X, w, g.ci, g.cj, g.cl, g.cc, g.c1, None, dt * dt); cons_pass(X, w, g.ci[::-1], g.cj[::-1], g.cl[::-1], g.cc[::-1], g.c1[::-1], None, dt * dt)
        if s % 3 == 0: self_pass(X, w, g.np_, g.ni, .0052, g.k, 0.)
        if t > HOLD - .15:                                                              # what the fingers have hold of goes where they go
            pads = np.array([HN.where(P[:N], q, 'pad') for q in range(5)])
            if hold is None:
                hold = []
                for q in range(5): d = np.linalg.norm(X - pads[q], axis=1); i = np.flatnonzero(d < .017); hold.append((i, X[i] - pads[q], np.clip(1.4 - d[i] / .012, 0, 1)))
                if say: print('  held by each finger (points):', [len(h[0]) for h in hold], file=sys.stderr)
            for q, (i, o, k) in enumerate(hold): X[i] += (pads[q] + o - X[i]) * (k * .35)[:, None]
        push(X, Q, w, .8, P, .0035); V = (X - Q) / dt
        if t >= 0 and len(out) < round(END * 12) and t >= len(out) / 12 - 1e-9: out.append(X.astype(np.float32).copy())
    q = f.with_suffix(f'.{os.getpid()}.tmp.npz'); f.parent.mkdir(exist_ok=True); np.savez(q, X=np.array(out), f=g.f, fuv=g.fuv.astype(np.float32), part=g.fpart); os.replace(q, f)
    if say: print(f'  the stamp: {len(X)} points, {len(out)} drawings, {time.time() - t0:.0f} s -> {f.name}', file=sys.stderr, flush=True)
    return f
# Folds, cut into the cloth. (from: a finger, or two to start between them; how far aside, how far down), which way (degrees from straight down, + to her neck), length, width, height; metres
PRESS_ = [((0, 0), .026, -.052, 72, .085, .0085, .0034), ((0, 0), .030, -.020, 48, .080, .0080, .0030), ((3, 3), -.020, -.034, -74, .068, .0080, .0032), ((3, 3), -.018, -.006, -46, .064, .0075, .0030)]
GRIP_ = [(3, -.002, .004, -50, .105, .0056, .0072), (2, -.001, .005, -27, .135, .0058, .0084), (1, .000, .005, -4, .160, .0060, .0088), (0, .001, .004, 20, .170, .0062, .0088), (0, .012, -.010, 44, .195, .0068, .0088), (0, .013, -.034, 68, .180, .0066, .0076), (3, -.012, -.012, -78, .095, .0058, .0068)]          # one finger each (0 the index, to her neck; 3 the little one), and these angles are as they are seen: 0 straight down the page, + to her neck
LIES_ = [(.215, .030, -38, .26, .0150, .0100), (ARMHOLE + .004, .060, 40, .20, .0140, .0095), (ARMHOLE - .012, .055, -62, .22, .0130, .0095)]          # how the coat lies before anybody touches it: from the neck to the armpit, from the armhole across the chest, down the sleeve
def _fold(uv, o, phi, ln_, w, amp, pull=False):
    """pull: a crease that something pulls into the cloth, a sharp valley between two lips that widens away from what holds it; otherwise a fold that lies there, a ridge with the valley beside it"""
    p = math.radians(phi); d = np.array([math.sin(p), math.cos(p)]); q = uv - o; s = q @ d; k = np.clip(s / ln_, 0, 1); side = q @ np.array([d[1], -d[0]]) * (1 if phi >= 0 else -1) + (.26 if pull else .10) * s * k - (.05 * s if pull else 0); e = np.clip(s / .006 + .3, 0, 1) * np.clip((1 - s / ln_), 0, 1) ** (.8 if pull else 1.1) * (s < ln_)
    if pull: ww = w * (.70 + .9 * k); return amp * e * (.55 * np.exp(-((side - 1.35 * ww) / ww) ** 2) + .55 * np.exp(-((side + 1.35 * ww) / ww) ** 2) - np.exp(-(side / (.62 * ww)) ** 2))
    ww = w * (.55 + .9 * k); return amp * e * (np.exp(-(side / ww) ** 2) - .95 * np.exp(-((side - 1.45 * ww) / (.8 * ww)) ** 2))
def seam(v): return ARMHOLE + .16 * (v - .02) ** 2 * 3
_mem = {}
def _smooth(k):
    """the cloth of drawing k as a fine surface, before any fold is cut: places, faces, where each point is in the pattern"""
    if 'f' not in _mem: z = np.load(work_out()); _mem.update({n: z[n] for n in z.files})
    x = calm(_mem['X'][min(k, len(_mem['X']) - 1)].astype(float), _mem['f'].astype(np.int64), 3); f, fuv, fp = _mem['f'].astype(np.int64), _mem['fuv'].astype(float), _mem['part']
    for _ in range(2): x, f, fuv, fp = loop(x, f, fuv, fp)
    x = calm(x, f, 4); uv = np.zeros((len(x), 2)); uv[f.ravel()] = fuv.reshape(-1, 2); return x, f, calm(x, f, 30, .6, uv)
def mesh(k):
    if k in _mem: return _mem[k]
    t = k / 12; x, f, uv = _smooth(k); n = normals(x, f); g = grip(t); l = keys(t, (HIT - .03, 0.), (HIT + .08, 1.), (HIT + .20, .75), (HOLD, .4)); h = .0014 * np.exp(-((uv[:, 0] - seam(uv[:, 1]) - .0065) / .0040) ** 2); P = vec(round(t, 3)); pad = np.array([HN.where(P[:N], q, 'pad') for q in range(5)]); page = np.column_stack([x[:, 0], -x[:, 2]]); front = np.clip((-.02 - x[:, 1]) / .02, 0, 1)
    if g > 0:
        for q, du, dv, phi, ln_, *r in GRIP_: h += _fold(page, np.array([pad[q, 0] + du, -pad[q, 2] + dv]), phi, ln_ * (.45 + .55 * g), *r, pull=True) * g * front
    if l > 0:
        o = np.array([uv[np.argmin(((x - p) ** 2).sum(1))] for p in pad])
        for (a, b), du, dv, *r in PRESS_: h += _fold(uv, (o[a] + o[b]) / 2 + (du, dv), *r) * l * (1 - g)
    for u0, v0, *r in LIES_: h += _fold(uv, np.array([u0, v0]), *r) * (1 - .35 * g)
    x = x + n * h[:, None]; n = normals(x, f); n = calm(x, f, 2, .6, n); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12; c = calm(x, f, 40, .6, x); hol = ((c - x) * n).sum(1) / .0016          # how deep it lies among its neighbours: + a valley
    _mem[k] = (x, f, n, uv[f], hol); return _mem[k]
@njit(fastmath=True, cache=True)
def raster(S, F, W, H):
    """S: x, y (samples), 1/depth. -> the face at each sample, and its weights with the depth taken out"""
    I = np.full((H, W), -1, np.int64); D = np.zeros((H, W)); A = np.zeros((H, W, 3))
    for f in range(F.shape[0]):
        a, b, c = F[f]; x0, y0, z0 = S[a]; x1, y1, z1 = S[b]; x2, y2, z2 = S[c]
        if z0 <= 0 or z1 <= 0 or z2 <= 0: continue
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12: continue
        i0, i1, j0, j1 = max(int(min(x0, x1, x2)), 0), min(int(max(x0, x1, x2)) + 1, W - 1), max(int(min(y0, y1, y2)), 0), min(int(max(y0, y1, y2)) + 1, H - 1)
        for j in range(j0, j1 + 1):
            for i in range(i0, i1 + 1):
                px, py = i + .5, j + .5; u = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / den; v = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / den; w = 1 - u - v
                if u < -1e-6 or v < -1e-6 or w < -1e-6: continue
                d = u * z0 + v * z1 + w * z2
                if d > D[j, i]: D[j, i] = d; I[j, i] = f; A[j, i, 0] = u * z0 / d; A[j, i, 1] = v * z1 / d; A[j, i, 2] = w * z2 / d
    return I, D, A
@njit(parallel=True, fastmath=True, cache=True)
def shade(I, A, X, F, N_, UV, HOL, eye, P, L, SM, o, ex, ey, res, amb):
    H, W = I.shape; M = np.full((H, W), -1, np.int16); Z = np.full((H, W), 1e9, np.float32); T = np.zeros((H, W), np.float32); Fz = np.zeros((H, W), np.float32)
    for j in prange(H):
        for i in range(W):
            f = I[j, i]
            if f < 0: continue
            p = np.zeros(3); n = np.zeros(3); uv = np.zeros(2); hol = 0.
            for k in range(3):
                q = F[f, k]; a = A[j, i, k]; hol += a * HOL[q]
                for c in range(3): p[c] += a * X[q, c]; n[c] += a * N_[q, c]
                uv[0] += a * UV[f, k, 0]; uv[1] += a * UV[f, k, 1]
            r = ln(n[0], n[1], n[2]) + 1e-12; n /= r; vx, vy, vz = eye[0] - p[0], eye[1] - p[1], eye[2] - p[2]
            if n[0] * vx + n[1] * vy + n[2] * vz < 0: n = -n; hol = -hol
            hd = 1.; near = ln(p[0] - P[N + 1], p[1] - P[N + 2], p[2] - P[N + 3]) - P[N + 4]
            if near < .06: hd = HN.hand(p[0], p[1], p[2], P[:N])[0]
            ao = clamp(1.02 - .55 * max(hol, 0.), .15, 1.25) * (.35 + .65 * clamp((hd - .003) / .022, 0., 1.)); t = amb * ao * (.6 + .4 * n[2]) + .10 * clamp(-hol, 0., 1.)
            for l in range(L.shape[0]):
                lx, ly, lz = L[l, 1], L[l, 2], L[l, 3]; d = n[0] * lx + n[1] * ly + n[2] * lz
                if d <= 0: continue
                s = 1.
                if l == 0:
                    a = (p[0] - o[0]) * ex[0] + (p[1] - o[1]) * ex[1] + (p[2] - o[2]) * ex[2]; b = (p[0] - o[0]) * ey[0] + (p[1] - o[1]) * ey[1] + (p[2] - o[2]) * ey[2]; h = (p[0] - o[0]) * lx + (p[1] - o[1]) * ly + (p[2] - o[2]) * lz; u, v = int(a * res), int(b * res); hit = 0.; cnt = 0.
                    for q in range(-1, 2):
                        for g in range(-1, 2):
                            if 0 <= v + q < SM.shape[0] and 0 <= u + g < SM.shape[1]: cnt += 1; hit += 1. if SM[v + q, u + g] > h + .0035 else 0.
                    s = 1 - hit / max(cnt, 1.)
                if s > 0 and near < .30:
                    g = .004
                    for _ in range(40):
                        k = HN.hand(p[0] + n[0] * .002 + lx * g, p[1] + n[1] * .002 + ly * g, p[2] + n[2] * .002 + lz * g, P[:N])[0]
                        if k < .0004: s = 0.; break
                        s = min(s, 9 * k / g); g += max(k, .003)
                        if g > .34: break
                    s = max(s, .40 * clamp((hd - .012) / .02, 0., 1.))                    # its shadow is hatched as long as it is in the air; where it touches it is black
                t += L[l, 4] * d * s * (.45 + .55 * ao)
            M[j, i] = 0; T[j, i] = t; Z[j, i] = ln(vx, vy, vz); Fz[j, i] = uv[1] * 190 + .35 * math.sin(uv[0] * 9)
            e = .232 - .10 * uv[1]
            if uv[0] > e: M[j, i] = 1
            if abs(uv[0] - e) < .0016 or abs(uv[0] - (-.082 + .48 * (uv[1] - .02) ** 2)) < .0014: M[j, i] = 2
    return M, Z, T, Fz
CLOTH = {0: [0, 0, 14, 14], 1: [0, 1, 8, 8, 9, 9], 2: [0, 0]}
@njit(fastmath=True)
def arm(x, y, z, P):
    """glove 0..4 (hand.py's own), sleeve 5, its lining 6"""
    d, m = HN.hand(x, y, z, P[:N]); d *= .9; wx, wy, wz, ax, ay, az = P[N + 5:N + 11]; s = (x - wx) * ax + (y - wy) * ay + (z - wz) * az; r = ln(x - wx - ax * s, y - wy - ay * s, z - wz - az * s); R = .054 + .030 * clamp(s / .34, 0., 1.) + .004 * math.sin(s * 60 + 2.) * clamp((s - .05) * 12, 0., 1.)
    q = max(abs(r - R) - .0035, max(.030 - s, s - .75)) * .8
    if q < d: d = q; m = 5 if r > R else 6
    return d, m
@njit(fastmath=True)
def arm_phase(x, y, z, nx, ny, nz, m, P):
    if m >= 5: return ((x - P[N + 5]) * P[N + 8] + (y - P[N + 6]) * P[N + 9] + (z - P[N + 7]) * P[N + 10]) * 170
    return HN.hand_phase(x, y, z, nx, ny, nz, m, P[:N])
GLOVE = {0: [0, 0, 9], 1: [0, 0, 9], 2: [0, 0, 9], 3: [0, 0], 4: [0, 0, 9], 5: [0, 0, 1, 1], 6: [0, 0]}
def draw(cam, W, H, k, lights, glove=(), amb=.12, ss=2, pitch=None):
    x, f, n, uv, hol = mesh(k); P = vec(k / 12); w, h = W * ss, H * ss; v = x - cam.eye; F = cam.mm / 36; dep = v @ cam.f; S = np.column_stack([w / 2 + v @ cam.r / dep * F * w, h / 2 - v @ cam.u / dep * F * w, 1 / dep]); I, _, A = raster(S, f, w, h)
    LK = np.array(lights, float).reshape(-1, 14); l = LK[0, 1:4]; ex = np.cross(l, [0, 1., 0]); ex /= np.linalg.norm(ex); ey = np.cross(l, ex); res = 1500.; o = -.42 * ex - .42 * ey; q = np.column_stack([((x - o) @ ex) * res, ((x - o) @ ey) * res, x @ l - o @ l + 5.]); _, D, _ = raster(q, f, 1260, 1260)
    M, Z, T, Fz = shade(I, A, x, f, n, uv, hol, cam.eye, P, LK, np.where(D > 0, D - 5., -9.), o, ex, ey, res, amb); L = hkit.Layer(); L.ss = ss; L.M, L.Z = M, Z; ramps, nr = np.zeros((3, 8), np.int64), np.full(3, 2, np.int64)
    for m, r in CLOTH.items(): ramps[m, :len(r)] = r; nr[m] = len(r)
    p = pitch or 6.5 * H / 1080; L.img = burin.engrave(M, np.clip(T, 0, .9999), Fz, np.full(M.shape, -1, np.int8), ramps, nr, np.ones(3, np.int64), p * ss, .08, LIN); return L, his_arm(cam, W, H, P, ss, p)
def armvec(h, along):
    """any glove, with its sleeve going off in that direction -> what his_arm takes"""
    P = np.zeros(NP_); P[:N] = h; P[N + 1:N + 4] = HN._world(h, h[26:29]); P[N + 4] = h[29] * h[12]; P[N + 5:N + 8] = h[0:3]; P[N + 8:N + 11] = np.asarray(along, float) / np.linalg.norm(along); return P
def his_arm(cam, W, H, P, ss=2, pitch=None, edge=.0040, knuckles=(0, 1)):
    """a glove (P[:N], a vector of hand.pose) and the sleeve it comes out of (P[N + 5:N + 11]: the wrist, and which way the arm goes). Black leather, the blackest thing there is: one thin pale line inside the upper edge of the hand, and one over each of two knuckles"""
    g = hkit.see(arm, arm_phase, W, H, cam, P, [], ss=ss, far=3., aos=.02, reach=.5); L = g.cut(GLOVE, g.tone(None, 0.), pitch or 6.5 * H / 1080); h, w = L.M.shape
    G = (L.M >= 0) & (L.M < 5); e = edge * w; dy, dx = int(round(e)), int(round(e * .35)); S = np.zeros_like(G); S[dy:, dx:] = G[:-dy or None, :-dx or None]; S2 = np.zeros_like(G); q = max(1, round(e * .35)); S2[q:] = G[:-q]; L.img[G & ~S & S2] = LIN[9]
    for k in knuckles:
        p = HN.where(P[:N], k, 0); x, y = hkit.put(cam.row(), p, w, h); r = .0155 * P[12] / np.linalg.norm(p - cam.eye) * cam.mm / 36 * w; j, i = np.mgrid[:h, :w][0], np.mgrid[:h, :w][1]; X, Y = i + .5 - x, y - j - .5; a = np.degrees(np.arctan2(X, Y)) + 14
        a = np.clip(e * .42 * (1 - (a / 52) ** 2) - np.abs(np.hypot(X, Y) - r) + .5, 0, 1) * (np.abs(a) < 52) * G; L.img = L.img * (1 - a[..., None]).astype(np.float32) + LIN[9] * a[..., None].astype(np.float32)
    return L
if __name__ == '__main__': work_out()
