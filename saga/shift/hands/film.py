"""Two inserts on hands.  W3: the picture, folded, is opened by a thumb, and there is a man in it.  W4: the palm leaves the glass, and its mark goes after it."""
import sys, math, pathlib, functools
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [p for p in (str(HERE), str(HERE.parent / 'common'), str(ROOT / 'saga')) if p not in sys.path]
import numpy as np, cv2
from numba import njit, prange
import burin, burr, clock
from burin import ln, clamp, smin, smax, cap, box, Cam, light, h2, vn
from tools import sm, mix, two, keys
from hand import *
from hand import _all, _u
import hand as HD
from print_ import ink_px, back as paper_back, SHADE
V = lambda *a: np.array(a, float)
HR, HL, PAGEL, PAGER, CLOTHES, SLR, SLL, EDGE, INK = 0, 8, 16, 17, 18, 19, 20, 21, 32          # materials: each hand has five of its own
# ------------------------------------------------------------------ W3
A = 2 * N                                                                                      # in P: the right hand, the left hand, then: the leaf's angle at the crease, its bend, depth of the hinge, where its free edge is, how far the clothes are off
HL_, LEAF, FOOT = .05, .07, .00022                                                             # half the height of the paper, its half width, half its thickness
@njit(fastmath=True)
def _leaf(x, y, z, P):
    """the half that turns: in plan a piece of a circle, so that it lags behind the thumb. -> distance, how far from the crease, + on the picture's side"""
    th, kp, yo = P[A], P[A + 1], P[A + 2]; ro = 1 / kp; vx, vy = x + math.sin(th) * ro, y - yo - math.cos(th) * ro; q = math.hypot(vx, vy); mid = th + kp * LEAF * .5; a = math.atan2(vx, -vy) - mid; a -= 6.283185307 * math.floor(a / 6.283185307 + .5); r = (a + mid - th) * ro
    e = math.hypot(x, y - yo) if r < 0 else (math.hypot(x - P[A + 3], y - P[A + 4]) if r > LEAF else abs(q - ro)); e -= FOOT; dz = abs(z) - HL_
    return math.hypot(max(e, 0.), max(dz, 0.)) + min(max(e, dz), 0.), r, q - ro
@njit(fastmath=True)
def scene3(x, y, z, P):
    d, m = hand(x, y, z, P[0:N]); e, q = hand(x, y, z, P[N:2 * N])
    if e < d: d = e; m = q + HL
    e = box(x + LEAF * .5, y, z, LEAF * .5, FOOT, HL_, .0001)
    if e < d: d = e; m = PAGEL
    e, r, sd = _leaf(x, y, z, P)
    if e < d: d = e; m = PAGER
    X, Z = x - P[A + 5], z; w = X * .92 + Z * .38; f = .150 + .034 * math.sin(w * 26. + .7 * math.sin(Z * 14.) + .4) + .010 * math.sin(w * 61. - Z * 9. + 1.4) - .9 * X * X + .20 * Z; e = (f - y) * .66
    if e < d: d = e; m = CLOTHES
    return d, m
@njit(fastmath=True)
def surf3(x, y, z, nx, ny, nz, m, P):
    if m < HL: q = _where(x, y, z, P[0:N]); return m, hand_phase(x, y, z, nx, ny, nz, m, P[0:N]), q
    if m < PAGEL: q = _where(x, y, z, P[N:2 * N]); return m, hand_phase(x, y, z, nx, ny, nz, m - HL, P[N:2 * N]), q + 10
    if m == PAGEL or m == PAGER: return m, z * 1000., m
    X = x - P[A + 5]; w = X * .92 + z * .38; return m, (z * .92 - X * .38 + 1.1 * y) * 170., m
@njit(fastmath=True)
def _where(x, y, z, P):
    X, Y, Z = x - P[0], y - P[1], z - P[2]; k = 1 / P[12]; r = _all((X * P[3] + Y * P[4] + Z * P[5]) * k, (X * P[6] + Y * P[7] + Z * P[8]) * k, (X * P[9] + Y * P[10] + Z * P[11]) * k, P); return r[2]
@njit(parallel=True, fastmath=True)
def _pages(M, Z, C, P):
    """what is printed where a ray meets the paper"""
    H, W = M.shape; th, kp, yo = P[A], P[A + 1], P[A + 2]; ro = 1 / kp; cx, cy = -math.sin(th) * ro, yo + math.cos(th) * ro
    for j in prange(H):
        for i in range(W):
            m = M[j, i]
            if m != PAGEL and m != PAGER: continue
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t = Z[j, i]; px = 100. * t / (W * C[12])
            if m == PAGEL: t = -C[1] / dy; u = C[0] + dx * t; front = dy > 0
            else:
                ox, oy = C[0] - cx, C[1] - cy; a = dx * dx + dy * dy; b = ox * dx + oy * dy; q = b * b - a * (ox * ox + oy * oy - ro * ro); q = math.sqrt(max(q, 0.)); t1, t2 = (-b - q) / a, (-b + q) / a; t = t1 if abs(t1 - t) < abs(t2 - t) else t2
                vx, vy = ox + dx * t, oy + dy * t; mid = th + kp * LEAF * .5; g = math.atan2(vx, -vy) - mid; g -= 6.283185307 * math.floor(g / 6.283185307 + .5); u = (g + mid - th) * ro; front = vx * dx + vy * dy < 0
            z = C[2] + dz * t
            if abs(u) > .0703 or abs(z) > .0503: M[j, i] = EDGE; continue
            r = ink_px(u / .07, z / .05, px) if front else paper_back(u / .07, z / .05); M[j, i] = INK + r if r >= 0 else INK + 8
RAMPS = {**{o + k: (COLD[k], WARM[k]) for o in (HR, HL) for k in range(5)}, CLOTHES: ([0, 0, 1, 1, 2], [0, 0, 1, 2]), SLR: ([1, 2, 14, 14], [1, 2, 14, 14]), SLL: ([0, 1, 2, 8], [0, 1, 2, 14]), EDGE: ([1, 8, 9, 10], [1, 2, 14, 14]), **{INK + r: v for r, v in SHADE.items()}}
RAMPS.update({o + k: (COLD[k], [1, 2, 2, 14]) for o in (HR, HL) for k in (0, 4)})                     # a long way from violet to orange, so that the lamp is mostly lines
TAB3 = burr.table({**RAMPS, HR + 1: (COLD[1], [0, 1, 2, 2])})
def flow(t, *ks):
    """through the values without stopping at them"""
    from scipy.interpolate import PchipInterpolator
    k = np.array(ks, float); return PchipInterpolator(k[:, 0], k[:, 1:])(min(max(t, k[0, 0]), k[-1, 0]))
def turning(t):
    """degrees: how far the leaf is folded back at the crease (180 behind, 0 flat), and how much more it is bent at its free edge"""
    a, b, c = clock.cue('thumb'), clock.cue('unfolded'), clock.cue('refold')
    # (it comes round quickly while there is nothing to see, waits, curled, while there is only his arm, and then lies down)
    return flow(t, (0, 177, 2), (a, 177, 2), (a + .34, 112, 30), (a + .60, 54, 82), (a + .98, 37, 98), (a + 1.32, 15, 62), (b - .12, 2.5, 8), (b + .10, 2, 3), (c, 2, 3), (c + .75, 14, 44), (c + 1.60, 70, 60))
def pose3(t):
    a, b, c = clock.cue('thumb'), clock.cue('unfolded'), clock.cue('refold'); th, be = np.radians(turning(t)); kp = max(be, .03) / LEAF; ro = 1 / kp; yo = .0003 + .00045 * (1 - math.cos(th))
    def at(r): h = th + kp * r; return V((math.sin(h) - math.sin(th)) * ro, yo + (math.cos(th) - math.cos(h)) * ro, 0), h
    L = pose(**on_sheet((-.0592, -.0004, -.0432), (0, -1, 0), (.86, 0, .51), right=False, shape=KEY), **HELD)
    # the right thumb: rests on the white foot, goes to the crease, pushes; the leaf comes round under it; it holds the far corner down
    r, z, al = flow(t, (0, -.0130, -.0432, 33), (a - 1.0, -.0130, -.0432, 33), (a - .35, -.0040, -.0385, 24), (a, -.0036, -.0385, 24), (a + .40, .0030, -.0390, 22), (a + .62, .0085, -.0400, 26), (a + .98, .0150, -.0410, 32), (a + 1.32, .0385, -.0425, 46), (b, .0588, -.0432, 58), (c, .0588, -.0432, 58), (c + .75, .0520, -.0430, 52), (c + 1.6, .0230, -.0420, 36))
    p, h = at(max(r, 0.)); p = p + V(min(r, 0.), 0, z); fc = min(h, 1.2) * .42 * sm(-.002, .012, r); lift = .0022 * sm(a - 1.0, a - .7, t) * sm(a - .35, a - .55, t); al = math.radians(al)
    R = pose(**on_sheet(p + V(math.sin(fc), -math.cos(fc), 0) * (.0004 + lift), (math.sin(fc), -math.cos(fc), 0), (-math.sin(al), 0, math.cos(al)), right=True, shape=KEY), **HELD)
    x0 = float(flow(t, (0, .0200), (a + .2, .0200), (b, .0), (c, .0), (c + 1.6, .0080))[0]); e, _ = at(LEAF); lu = clock.lung('W3', t); return np.concatenate([R, L, [th, kp, yo, e[0], e[1], -x0]]), x0, lu
HELD = dict(wrap=1, scale=.94, bare=(.60, .60, .62, .8, 1))                                        # the cloth stops short of the middle joints, which are bent double here
def W3(t, W, H):
    # cold: the last of the window, from the right. warm: the work light behind them, far to the left, so that the right hand has less than half of it
    t = two(t); P, x0, lu = pose3(t); up = -.0030 - .0020 * lu; cam = Cam((.002 - x0, -.56, up + .030), (.002 - x0, 0, up), 94, roll=-3.)
    Ls = [light(0, _u((.34, -.78, .52)), 1.42, 10, near=.07, skip=CLOTHES), light(0, _u((-.90, .14, .42)), 1.9, 14, near=.05, skip=CLOTHES)]
    G = burr.trace(scene3, surf3, cam, W, H, P, Ls, ss=SS, far=1.6, near=.25, amb=.10); M = G['M']; G['cold'][M < PAGEL] *= .74; G['cold'][M == CLOTHES] *= .55; G['warm'][(M >= HR) & (M < HL)] *= .40; _pages(M, G['Z'], cam.row(), P); return burin.down(burr.cut(G, TAB3), SS)
SS = 3
W3.on = 2

# ------------------------------------------------------------------ W4
@njit(fastmath=True)
def _sleeve(x, y, z, P, o):
    """a cuff and the cloth behind it: from P[o:o+3] to P[o+3:o+6]"""
    ux, uy, uz = P[o + 3] - P[o], P[o + 4] - P[o + 1], P[o + 5] - P[o + 2]; L = ln(ux, uy, uz); ux /= L; uy /= L; uz /= L; px, py, pz = x - P[o], y - P[o + 1], z - P[o + 2]; t = px * ux + py * uy + pz * uz
    qx, qy, qz = px - ux * t, py - uy * t, pz - uz * t; r = ln(qx, qy, qz); k = clamp(t, 0., L); R = .0435 + .11 * k * (1 - k * 1.2) + .0022 * math.sin(k * 150. + 14 * qx * 9) * clamp(k * 40 - .9, 0., 1.); w = abs(r - R) - .0016; d = max(w, max(-t, t - L)); cu = max(abs(r - R - .0022) - .0022, max(-t - .001, t - .024)); d = min(d, cu)
    return d * .8, t
def _cuff(P, far=.30, at=.074): w = P[0:3]; f = P[16] * P[3:6] + P[17] * P[6:9] + P[18] * P[9:12]; return np.concatenate([w + f * at, w + f * far])
@njit(fastmath=True)
def scene4(x, y, z, P):
    d, m = hand(x, y, z, P[0:N]); e, t = _sleeve(x, y, z, P, N)
    if e < d: d = e; m = SLL
    return d, m
@njit(fastmath=True)
def surf4(x, y, z, nx, ny, nz, m, P):
    if m < HL: return m, hand_phase(x, y, z, nx, ny, nz, m, P[0:N]), _where(x, y, z, P[0:N])
    e, t = _sleeve(x, y, z, P, N); return m, t * 330. + 1.2 * ny, m + (100 if t < .024 else 0)
TAB4 = burr.table({**RAMPS, SLL: ([0, 1, 2, 8], [0, 1, 2, 2, 14])})
CEN = V(.022, 0, -.030); WALLK = on_wall(CEN, (0, -1, 0), (-.06, 0, 1), right=False); FORE = V(-.60, -.40, -.70)
@functools.lru_cache(1)
def footprint(n=1000):
    """the mark, in the hand's own x, y, .25 mm a step: how far in from the edge of its pad each point is (0 the edge, 1 the middle; divided by how long that pad lasts), and the ridges of the skin"""
    Q = pose(shape=FLAT, f=(0, 1, 0), n=(0, 0, 1)); pads = []                                    # cx, cy, along x, along y, half width, half length, lasts, kind
    for i in range(4):
        J = [where(Q, i, k) for k in range(4)]
        for k, (h, w, l, last) in enumerate(((.70, .0070, .0105, .62), (.50, .0068, .0098, .74), (.50, .0078, .0118, 1.))): d = J[k + 1] - J[k]; c = J[k] + d * h; q = (.95, 1., .96, .84)[i]; pads.append((c[0], c[1], *_u(d[:2]), w * q, l * q, last, k))
    J = [where(Q, 4, k) for k in range(4)]; d = J[3] - J[2]; c = J[2] + d * .52; pads.append((c[0] - .001, c[1], *_u(d[:2]), .0086, .0135, .98, 2)); d = J[2] - J[1]; c = J[1] + d * .55; pads.append((c[0], c[1], *_u(d[:2]), .0058, .0110, .60, 0))
    for x, y, a, w, l, last in ((.0268, .0790, 74, .0098, .0150, .78), (.0050, .0800, 88, .0100, .0145, .80), (-.0150, .0745, 100, .0096, .0140, .78), (-.0325, .0640, 118, .0092, .0130, .74), (.0250, .0360, 36, .0165, .0290, .90), (-.0265, .0360, -14, .0130, .0300, .86), (-.0020, .0110, 90, .0068, .0180, .66)): pads.append((x, y, math.sin(math.radians(a)), math.cos(math.radians(a)), w, l, last, 3 if x > .02 and y < .05 else 4))
    return _foot(np.array(pads, float), n)
@njit(parallel=True, fastmath=True)
def _foot(Q, n):
    F = np.zeros((n, n, 2), np.float32)
    for j in prange(n):
        for i in range(n):
            x, y = (i - n * .42) * .00025, (j - n * .06) * .00025; best = 0.; ph = 0.; soft = 0.; top = -9.; X = x + .0010 * (vn(x * 260, y * 260) - .5) + .0040 * (vn(x * 90 + 5, y * 90) - .5); Y = y + .0010 * (vn(x * 260 + 9, y * 260 + 4) - .5) + .0040 * (vn(x * 90, y * 90 + 7) - .5)
            for k in range(Q.shape[0]):
                q = Q[k]; px, py = X - q[0], Y - q[1]; l = px * q[2] + py * q[3]; w = px * q[3] - py * q[2]; e = math.sqrt((w / q[4]) ** 2 + (l / q[5]) ** 2)
                if q[7] == 2: e = max(e, 0.) if l < 0 else math.sqrt((w / q[4]) ** 2 * (1 + .25 * l / q[5]) + (l / q[5]) ** 2)
                v = (1 - e) * q[6]; t = q[7]
                if t >= 3 and v > -.6: soft += math.exp(v * 7.); top = max(top, v)
                if v > best:
                    best = v
                    ph = math.hypot(w, max(l + .0022, 0.) * .72 + min(l + .0022, 0.) * .30) / .00175 if t == 2 else ((l + .10 * w * w / .006) / .0019 if t < 2 else (math.hypot(x - .072, y + .006) / .0021 if t == 3 else (y + .22 * x + 9. * x * x) / .0021))
            if soft > 0:                                                                          # the pads of the palm run into one another
                v = math.log(soft) / 7.
                if v > best:
                    if best <= 0: ph = math.hypot(x - .072, y + .006) / .0021 if x > .006 and y < .060 else (y + .22 * x + 9. * x * x) / .0021
                    best = min(v, top + .16)
            F[j, i, 0] = best; F[j, i, 1] = ph
    return F
@njit(parallel=True, fastmath=True)
def _glass(img, M, C, P, F, S, lin, gone, wet, fr, bk, lx, lz, on):
    """what is behind the hand: the dark, stars, and on the glass the mark. gone: 0..1 how far it has dried in from its edges; wet: how broad its lines are; fr, bk: the edges of the beam; lx, lz: where the lamp would be seen in the glass, on: how much of it: old fine scratches catch it, always the ones that run round it"""
    H, W = M.shape; n = F.shape[0]
    for j in prange(H):
        for i in range(W):
            if M[j, i] >= 0: continue
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; c = 0
            X, Y = i / W, j / W; star = False
            for k in range(S.shape[0]):
                q = math.hypot(X - S[k, 0], Y - S[k, 1])
                if q < S[k, 2]: c = int(S[k, 3]); star = True
            t = -C[1] / dy; x, z = C[0] + dx * t - P[0], C[2] + dz * t - P[2]; a = x * P[3] + z * P[5]; b = x * P[6] + z * P[8]; ii, jj = int(a / .00025 + n * .42), int(b / .00025 + n * .06)
            if not star and 0 < ii < n - 1 and 0 < jj < n - 1 and F[jj, ii, 0] > 0:
                g = F[jj, ii, 0] - gone - .10 * (vn(a * 420, b * 420) - .5) * min(gone * 5, 1.)
                if g > 0:
                    lit = bk < x + P[0] < fr; p = F[jj, ii, 1]; r = abs(p - math.floor(p) - .5); w = wet * (.55 + 1.1 * min(g * 3, 1.))
                    if r < w: c = 9 if g > .16 or lit else 8
                    elif r < w + .10: c = 3
            if c == 0 and on > 0:
                gx, gz = C[0] + dx * t, C[2] + dz * t; q = math.hypot(gx - lx, gz - lz); lit = on * clamp((fr - gx) / .10, 0., 1.) * clamp((gx - bk) / .10, 0., 1.) * clamp(1.25 - q / .30, 0., 1.)
                if lit > .02 and q > .016:
                    a = math.atan2(gz - lz, gx - lx); k = math.floor(q / .0046); f = q / .0046 - k; n0 = 3 + math.floor(q * 60); v = a / 6.283185 + h2(k, 3.); v = (v - math.floor(v)) * n0; kk = math.floor(v); g = h2(k * 7. + 1., kk + 11.); v -= kk; long = .20 + .55 * h2(k + 5., kk)
                    if g < lit * .55 and v < long:
                        w = .060 * math.sin(math.pi * v / long)                                       # thin at both ends
                        if abs(f - .5) < w: c = 2 if lit > .45 and g < .18 else 1
            for h in range(3): img[j, i, h] = lin[c, h]
def _stars(seed=11, n=13):
    """x, y and radius as shares of the width, register. The first few are placed: the big one the hand was reaching for, and those that show through its mark"""
    r = np.random.default_rng(seed); o = [(.690, .118, .0031, 10), (.545, .262, .0022, 10), (.487, .352, .0015, 9), (.596, .400, .0017, 9), (.300, .205, .0024, 10), (.868, .392, .0021, 9)]
    for k in range(n): s = r.random() ** 2.4; o.append((r.random(), r.random() * .5625, (.0007 + .0021 * s), 8 if s < .10 else 9 if s < .55 else 10))
    return np.array(o)
STARS = _stars()
def pose4(t):
    q = clock.cue('hand_leaves'); T = t - q
    if T <= 0: P = pose(**WALLK, fore=FORE, forelen=.17); return np.concatenate([P, _cuff(P, .5, .105)])
    # the heel comes away at once, the fingers stay till they must; then the wrist leads and the fingers trail after it
    k0 = WALLK; tilt, phi = [math.radians(float(v)) for v in flow(T, (-.1, 0, 0), (0, 0, 0), (.17, 21, 0), (.36, 45, 2), (.50, 46, 12), (.72, 22, 34), (1.0, 12, 58), (1.4, 10, 66))]
    away = max(T - .37, 0.) ** 2 / .46 if T < .83 else .46 + (T - .83) * 2.; r0, f0, n0 = np.cross(k0['f'], k0['n']) * 1., k0['f'], k0['n']; r0 = r0 * np.sign(r0[0]); g = f0 * math.cos(phi) + r0 * math.sin(phi); f = g * math.cos(tilt) + n0 * math.sin(tilt); n = n0 * math.cos(tilt) - g * math.sin(tilt)
    kn = k0['at'] + f0 * .088; hold = sm(.56, .40, T); at = kn - f * .088 + V(0, -.012 * sm(.12, .42, T), 0) + away * V(-.46, -.10, -.05)
    kw = dict(at=at, f=f, n=n, right=False); sh = blend(FLAT, LOOSE, sm(.36, .80, T))
    if hold > 0:
        Q = pose(**k0); s2 = {k: v.copy() for k, v in FLAT.items()}; s2['curl'][:, 0] -= math.degrees(tilt) * .8
        for i in range(5): s2 = reach(s2, i, where(Q, i, 'pad'), **kw)
        sh = blend(sh, s2, hold)
    P = pose(**kw, shape=sh, press=None, fore=FORE + V(-.35, 0, .30) * min(away, 1.), forelen=.17); return np.concatenate([P, _cuff(P, .5, .105)])
LOOSE = shape((6, 1, -4, -10), ((12, 14, 8), (17, 18, 10), (21, 20, 12), (25, 22, 12)), (34, 14, 44, 14, 8))      # hardly bent: a hand that lets itself be drawn away
def swing(t):
    """the work light going by: where its front edge and its back edge are, in metres to the right of the middle, and where the lamp is: far round to the left at first, so that it only catches the edges; for a few frames before us; then past"""
    a, b = clock.cue('shift_light'), clock.cue('shift_light2'); c = a if t < (a + .85 + b) / 2 else b; u = t - c; az, up = flow(u, (0, -76, .34), (.28, -70, .34), (.38, -50, .34), (.47, -20, .36), (.62, 4, .38), (.85, 24, .38)); az = math.radians(az)
    return mix(-.20, .20, u / .46), mix(-.20, .20, (u - .40) / .46), (math.sin(az), -math.cos(az), up)
def dry(t, a=2.55, b=3.93): return 1.03 * (1 - math.sqrt(1 - min(max((t - a) / (b - a), 0.), 1.) ** 1.15))
def W4(t, W, H):
    P = pose4(two(t) if t < clock.cue('hand_leaves') + .36 else t); cam = Cam((0, -.78, -.01), (0, 0, 0), 56); fr, bk, lamp = swing(t)
    Ls = [light(0, _u((.55, .62, .45)), .95, 10, near=.08), light(0, _u((.58, -.46, .66)), .60, 10, near=.10), burr.beam(lamp, 1.12, 14, (1, 0, -.22), fr, bk, .07, near=.24)]
    G = burr.trace(scene4, surf4, cam, W, H, P, Ls, ss=SS, far=2.2, near=.25, amb=.10); img = burr.cut(G, TAB4)
    _glass(img, G['M'], cam.row(), pose(**WALLK), footprint(), STARS, burin.LIN, dry(t), mix(.25, .17, sm(2.6, 3.9, t)), fr, bk, (fr + bk) * .5 + .02, .055, 1. if bk < .26 and fr > -.26 else 0.); return burin.down(img, SS)
if __name__ == '__main__' and 'bake' in sys.argv: footprint()
