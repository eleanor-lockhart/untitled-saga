"""Inside the wreck: halls and passages folded out of one ruled sheet, lit by one lamp. Metres; x right, y away, z up.

    import crimson, old; old.use('dock/wreck', '!shift/common'); import inside as I

    S = I.Sheet(rule=.025)                                   the sheet. Its lines are `rule` metres apart (near by they stand apart; far off every second one dies away)
    S.leaf('floor', [(x, y, z), ...], angle=20.)             a flat leaf with straight edges, ruled at an angle you give (from its first edge), or
    S.leaf('wall', [...], of='floor')                        ... ruled on from a leaf it shares an edge with, as a ruled sheet is when it is folded
    S.marks('wall', 'other', row=0, k=1.)                    the writing (common/marks.py), cut across the crease two leaves share
    img, Z = I.press(S.arrays(), cam, W, H, lights=[I.lamp(...)], men=[P])      one engraved picture, linear, 2 samples a pixel; P = props.stance(...), the small figure, in the wreck's own registers (no violet)
    I.edges(img, Z, cam, S, lights, ...)                     the creases, thin and pale where the lamp reaches them: the edges of paper
    I.kept(img, Z, cam, at, r)                               the lamp far off: a disc and a ring, so that it is found at once
    burin.down(img, 2)                                       last

Every ray meets the leaves exactly; every shadow of a leaf is as sharp as a knife. RAMPS: 0 1 8 9 and then the lamp's own E and F."""
import sys, math, pathlib
import numpy as np, cv2
from numba import njit, prange
import burin
from burin import LIN, Cam, ln, clamp, vn, h2
from props import mini, stance
import marks as MARKS
WALL, FLOOR, BLACK, BONE = 14, 15, 16, 17                                                     # materials; 0..13 are the small figure's (props.mini)
NM = 24
R = np.zeros((NM, 8), np.int64); NR = np.full(NM, 2, np.int64); OWN = np.zeros(NM, np.int64)
for k_, v_ in {0: [0, 1, 8, 14], 1: [1, 8, 9, 10, 15], 2: [0, 1, 8, 9], 3: [0, 1, 8], 4: [1, 14, 14], 5: [0, 1, 8, 14, 15], 6: [0, 1, 8, 14, 15], 7: [1, 14, 14, 14], 8: [0, 1, 8, 14], 9: [1, 14, 14], 10: [0, 0, 1, 8], 11: [1, 8, 14, 15], 12: [0, 0, 1], 13: [15, 15],
               WALL: [0, 1, 8, 9, 14, 15], FLOOR: [0, 1, 8, 9, 14, 15], BLACK: [0, 0], BONE: [0, 1, 8, 9, 10]}.items(): R[k_, :len(v_)] = v_; NR[k_] = len(v_)
OWN[[7, 9, 13, 4]] = 1
def unit(v): v = np.asarray(v, float); return v / np.linalg.norm(v)
# ------------------------------------------------------------------ the sheet
class Sheet:
    def __init__(s, rule=.025): s.rule = rule; s.L = {}; s.order = []; s.E = []
    def leaf(s, name, pts, angle=None, of=None, mat=WALL, amb=0., gain=1., edge=1., ruled=None):
        """amb: how light it is where no lamp reaches (0 .. .2: a few lines of 1 on 0). gain: how well it takes the light. edge: how bright its edges are (0: none), or one number for each edge"""
        P = np.array(pts, float); n = np.zeros(3)
        for k in range(1, len(P) - 1): n += np.cross(P[k] - P[0], P[k + 1] - P[0])
        n = unit(n)
        if of is not None and angle is None and ruled is None:
            q = s.L[of]; p0, p1 = s._shared(P, q['p']); e = unit(p1 - p0); c0 = np.cross(q['n'], e); c0 *= np.sign(c0 @ (q['p'].mean(0) - p0)); c1 = np.cross(n, e); c1 *= np.sign(c1 @ (P.mean(0) - p0)); w = q['w']; w2 = e * (w @ e) - c1 * (w @ c0); c = q['c'] + w @ p0 - w2 @ p0
        else:
            e = unit(P[1] - P[0]) if ruled is None else unit(np.asarray(ruled, float) - n * (np.asarray(ruled, float) @ n)); a = math.radians(angle or 0.); d = e * math.cos(a) + np.cross(n, e) * math.sin(a); w2 = np.cross(n, d) / s.rule; c = -w2 @ P[0]
        s.L[name] = dict(p=P, n=n, w=w2, c=c, mat=mat, amb=amb, gain=gain, mo=[]); s.order.append(name); ed = np.broadcast_to(edge, len(P))
        for k in range(len(P)):
            if ed[k] > 0: s._edge(P[k], P[(k + 1) % len(P)], ed[k])
        return s
    def _edge(s, a, b, k):
        for q in s.E:
            if (np.allclose(q[0], a, atol=1e-5) and np.allclose(q[1], b, atol=1e-5)) or (np.allclose(q[0], b, atol=1e-5) and np.allclose(q[1], a, atol=1e-5)): q[2] = max(q[2], k); return
        s.E.append([a.copy(), b.copy(), float(k)])
    @staticmethod
    def _shared(P, Q):
        """the longest edge of P that lies along an edge of Q"""
        best = None; L = 0.
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            for j in range(len(Q)):
                c, d = Q[j], Q[(j + 1) % len(Q)]; e = unit(d - c); f = lambda p: np.linalg.norm(p - c - e * ((p - c) @ e))
                if f(a) < 1e-4 and f(b) < 1e-4:
                    l = np.linalg.norm(b - a)
                    if l > L: L = l; best = (a, b)
        assert best is not None, 'these two leaves share no edge'; return best
    def marks(s, a, b=None, row=0, k=1., u0=0., deep=.011, at=None, along=None):
        """the writing (common/marks.py), cut across the crease that leaves a and b share. row: which line of it; k: how many times larger than the hand cut it; u0: where in it the crease begins (metres of the writing). b None: only on a, across the line that begins at `at` and goes `along`"""
        A = s.L[a]; p0, p1 = s._shared(A['p'], s.L[b]['p']) if at is None else (np.array(at, float), np.array(at, float) + np.array(along, float)); e = unit(p1 - p0)
        for sg, nm in ((1., a), (-1., b)):
            if nm is None: continue
            q = s.L[nm]; c = np.cross(q['n'], e); c *= np.sign(c @ (q['p'].mean(0) - p0)); q['mo'].append(np.array([*p0, *e, *c, sg, row, k, u0, deep * k]))
        return s
    def arrays(s):
        po, ve, mo = [], [], []
        for nm in s.order:
            q = s.L[nm]; P, n, w = q['p'], q['n'], q['w']; k = np.linalg.norm(w); V = w / k; U = np.cross(V, n); o = P.mean(0); uv = np.stack([(P - o) @ U, (P - o) @ V], 1); m = (uv.min(0) + uv.max(0)) / 2; r = np.zeros(30); r[0:3] = o; r[3:6] = n; r[6:9] = U; r[9:12] = V; r[12] = len(P); r[13] = q['mat']; r[14:16] = m; r[16] = (np.linalg.norm(uv - m, axis=1).max() * 1.0001) ** 2; r[17] = k; r[18] = w @ o + q['c']; r[19] = q['amb']; r[20] = q['gain']; r[21] = len(mo); r[22] = len(q['mo']); mo += q['mo']; v = np.zeros((12, 2)); v[:len(uv)] = uv; po.append(r); ve.append(v)
        return np.array(po), np.array(ve), np.array(mo) if mo else np.zeros((1, 14))
# ------------------------------------------------------------------ lights, small figures
def lamp(at, power, reach, cls=15, aim=None, half=180., soft=1., near=.06, only=0, fall=2.):
    """only: 1 on people only, 2 on leaves only. fall: how it falls off, 1 / (1 + (D / reach) ** fall)"""
    a = np.array([0, 0, -1.]) if aim is None else unit(aim); return [1, *at, power, cls, reach, *a, math.cos(math.radians(half)) if aim is not None else 1., math.cos(math.radians(half + soft)) if aim is not None else -2., near, only, fall]
def man(P):
    """props.stance(...) -> a row for men="""
    v = np.zeros(70); P = np.asarray(P, float); v[:len(P)] = P; return v
def lamp_of(P):
    """where the glass of the lamp in their hand is"""
    c, s = math.cos(P[3]), math.sin(P[3]); x, y, z = P[47], P[48], P[49]; return np.array([P[0] + x * c - y * s, P[1] + x * s + y * c, P[2] + z])
MANR = 1.45
def boxes(MN, cam, W, H):
    B = np.zeros((len(MN), 4), np.int64); f = W * cam.mm / 36
    for n, o in enumerate(MN):
        v = o[:3] + np.array([0, 0, .95]) - cam.eye; d = v @ cam.f; r = MANR
        if d < r: B[n] = (0, 0, W, H) if d > -r else (0, 0, 0, 0); continue
        k = f * r / math.sqrt(d * d - r * r) * 1.15 + 2; X, Y = W / 2 + f * (v @ cam.r) / d, H / 2 - f * (v @ cam.u) / d; B[n] = max(int(X - k), 0), max(int(Y - k), 0), max(min(int(X + k) + 1, W), 0), max(min(int(Y + k) + 1, H), 0)
    return B
# ------------------------------------------------------------------ meeting it
@njit(fastmath=True, cache=True)
def inpoly(V, n, u, v):
    c = False; j = n - 1
    for i in range(n):
        if (V[i, 1] > v) != (V[j, 1] > v) and u < (V[j, 0] - V[i, 0]) * (v - V[i, 1]) / (V[j, 1] - V[i, 1]) + V[i, 0]: c = not c
        j = i
    return c
@njit(fastmath=True, cache=True)
def meet(PO, VE, ox, oy, oz, dx, dy, dz, t0, t1, skip):
    best = t1; w = -1
    for k in range(PO.shape[0]):
        if k == skip: continue
        p = PO[k]; den = dx * p[3] + dy * p[4] + dz * p[5]
        if abs(den) < 1e-14: continue
        t = ((p[0] - ox) * p[3] + (p[1] - oy) * p[4] + (p[2] - oz) * p[5]) / den
        if t <= t0 or t >= best: continue
        x, y, z = ox + dx * t - p[0], oy + dy * t - p[1], oz + dz * t - p[2]; u = x * p[6] + y * p[7] + z * p[8]; v = x * p[9] + y * p[10] + z * p[11]
        if (u - p[14]) ** 2 + (v - p[15]) ** 2 > p[16] or not inpoly(VE[k], int(p[12]), u, v): continue
        best = t; w = k
    return best, w
@njit(fastmath=True, cache=True)
def shut(PO, VE, MN, x, y, z, lx, ly, lz, D, e, own, near, far):
    """how much of a light D metres off gets here, 0 .. 1"""
    t, w = meet(PO, VE, x, y, z, lx, ly, lz, e, D - near, own)
    if w >= 0: return 0.
    sh = 1.
    for n in range(MN.shape[0]):
        o = MN[n]; a, b, c = x - o[0], y - o[1], z - o[2] - .95; q = a * lx + b * ly + c * lz; g = q * q - (a * a + b * b + c * c - 2.1)
        if g <= 0 or a * a + b * b + c * c > far * far: continue
        g = math.sqrt(g); s = max(-q - g, 3 * e); end = min(-q + g, D - near)
        for _ in range(110):
            if s > end: break
            d, m = mini(x + lx * s, y + ly * s, z + lz * s, o)
            if m == 12 or m == 13: d = max(d, .02)
            elif d < .0008 + e * .1: return 0.
            else: sh = min(sh, 34 * d / s)
            s += max(d * .9, .004 + e * .5)
    return clamp(sh, 0., 1.)
@njit(fastmath=True, cache=True)
def _wn(x, k): i = math.floor(x); f = x - i; f = f * f * (3 - 2 * f); a = math.sin(i * 127.1 + k * 311.7) * 43758.5453; b = math.sin((i + 1) * 127.1 + k * 311.7) * 43758.5453; return ((a - math.floor(a)) * (1 - f) + (b - math.floor(b)) * f) * 2 - 1
@njit(fastmath=True, cache=True)
def cut(MS, MI, u, v, row):
    """marks.cut, told where its strokes are, so that this file can be cached"""
    if v > .16 or v < -.16: return 0.
    u -= 24. * math.floor(u / 24.); b = min(int(u / .05), MI.shape[1] - 1); best = 0.
    for k in range(MI[row, b, 0], MI[row, b, 1]):
        x = u - MS[k, 0] - MS[k, 3] * v - .0016 * _wn(v * 34, k); w = MS[k, 4] * (1 + .16 * _wn(v * 55 + 9, k)); a, c = MS[k, 1], MS[k, 2]; e = min(v - a, c - v) / .020
        if e <= 0: continue
        w *= min(1., .45 + .55 * math.sqrt(min(e, 1.))); q = x / w
        if q > 1 or q < -1: continue
        q = 1 - q * q; d = MS[k, 5] * q * math.sqrt(q) * min(1., e) ** .6 * (1 - .30 * max(_wn(v * 21 + 3, k + 50), 0.))
        if d > best: best = d
    return best
@njit(fastmath=True, cache=True)
def groove(MO, MS, MI, a, n, x, y, z):
    """the writing at this place of a leaf -> which row of MO, u, v (metres of the writing), depth 0..1, its slopes along and across"""
    for k in range(a, a + n):
        o = MO[k]; X, Y, Z = x - o[0], y - o[1], z - o[2]; d = (X * o[6] + Y * o[7] + Z * o[8]) / o[11]
        if d < -1e-6 or d > .16: continue
        u = (X * o[3] + Y * o[4] + Z * o[5]) / o[11] + o[12]; v = d * o[9]; r = int(o[10]); c = cut(MS, MI, u, v, r); e = .0012
        if c <= 0: continue
        return k, u, v, c, (cut(MS, MI, u + e, v, r) - cut(MS, MI, u - e, v, r)) / (2 * e), (cut(MS, MI, u, v + e, r) - cut(MS, MI, u, v - e, r)) / (2 * e)
    return -1, 0., 0., 0., 0., 0.
@njit(parallel=True, fastmath=True, cache=True)
def trace(W, H, C, PO, VE, MO, MS, MI, MN, BB, L, amb, haze, far):
    """-> material, tone, line, how close the lines are (planes only), whose light, distance, which leaf"""
    M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float64); G = np.full((H, W), -1., np.float32); K = np.full((H, W), -1, np.int8); Z = np.full((H, W), 1e9, np.float32); Q = np.full((H, W), -1, np.int16)
    ex, ey, ez = C[0], C[1], C[2]; mm = C[12]
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; Dx = C[3] * mm + C[6] * sx + C[9] * sy; Dy = C[4] * mm + C[7] * sx + C[10] * sy; Dz = C[5] * mm + C[8] * sx + C[11] * sy; dl = ln(Dx, Dy, Dz); dx, dy, dz = Dx / dl, Dy / dl, Dz / dl; pix = 1. / (mm * W)
            t, w = meet(PO, VE, ex, ey, ez, dx, dy, dz, 1e-3, 1e9, -1); ob = -1; m = -1
            for n in range(MN.shape[0]):
                if j < BB[n, 1] or j >= BB[n, 3] or i < BB[n, 0] or i >= BB[n, 2]: continue
                o = MN[n]; a, b, c = ex - o[0], ey - o[1], ez - o[2] - .95; q = a * dx + b * dy + c * dz; g = q * q - (a * a + b * b + c * c - 2.1)
                if g <= 0: continue
                g = math.sqrt(g); s = max(-q - g, .02); end = min(-q + g, t)
                for _ in range(240):
                    if s > end: break
                    d, mk = mini(ex + dx * s, ey + dy * s, ez + dz * s, o)
                    if d < .4 * pix * s + 1e-5: t = s; ob = n; m = mk; break
                    s += d * .86
            if ob < 0 and w < 0: continue
            x, y, z = ex + dx * t, ey + dy * t, ez + dz * t; e = max(2e-4, t * pix * 1.2); occ = 1.; own = -1; best = 0.; cls = -1; gk = -1; gu = gv = gd = 0.; bx = by = bz = 0.; tone = 0.; gain = 1.
            if ob >= 0:
                o = MN[ob]; f0 = mini(x + e, y - e, z - e, o)[0]; f1 = mini(x - e, y - e, z + e, o)[0]; f2 = mini(x - e, y + e, z - e, o)[0]; f3 = mini(x + e, y + e, z + e, o)[0]; nx, ny, nz = f0 - f1 - f2 + f3, -f0 - f1 + f2 + f3, -f0 + f1 - f2 + f3; g = ln(nx, ny, nz) + 1e-12; nx /= g; ny /= g; nz /= g; oc = 0.; g = 1.
                for h in range(1, 4): hh = .03 * h; oc += max(hh - mini(x + nx * hh, y + ny * hh, z + nz * hh, o)[0], 0.) / hh * g; g *= .6
                occ = clamp(1 - .5 * oc, .15, 1.); F[j, i] = (z if m not in (7, 9) else z + x) * 150.; tone = amb * occ * (.5 + .5 * nz); rx, ry, rz = x + nx * e * 3, y + ny * e * 3, z + nz * e * 3
            else:
                p = PO[w]; m = int(p[13]); f = 1. if dx * p[3] + dy * p[4] + dz * p[5] < 0 else -1.; nx, ny, nz = p[3] * f, p[4] * f, p[5] * f; own = w; Q[j, i] = w; gain = p[20]
                hx, hy, hz = x - p[0], y - p[1], z - p[2]; v = hx * p[9] + hy * p[10] + hz * p[11]; den = Dx * p[3] + Dy * p[4] + Dz * p[5]; tau = t / dl; a = (C[6] * p[3] + C[7] * p[4] + C[8] * p[5]) / den; b = (C[9] * p[3] + C[10] * p[4] + C[11] * p[5]) / den
                g1 = tau * ((C[6] - Dx * a) * p[9] + (C[7] - Dy * a) * p[10] + (C[8] - Dz * a) * p[11]); g2 = tau * ((C[9] - Dx * b) * p[9] + (C[10] - Dy * b) * p[10] + (C[11] - Dz * b) * p[11]); F[j, i] = v * p[17] + p[18]; G[j, i] = math.sqrt(g1 * g1 + g2 * g2) * p[17] / W; tone = p[19]; rx, ry, rz = x + nx * e, y + ny * e, z + nz * e
                if p[22] > 0:
                    gk, gu, gv, gd, su, sv = groove(MO, MS, MI, int(p[21]), int(p[22]), x, y, z)
                    if gk >= 0:                                                      # the surface tips: height is -deep * cut
                        o = MO[gk]; su *= o[13] / o[11]; sv *= o[13] / o[11] * o[9]; bx, by, bz = nx + su * o[3] + sv * o[6], ny + su * o[4] + sv * o[7], nz + su * o[5] + sv * o[8]; g = ln(bx, by, bz); bx /= g; by /= g; bz /= g
            for l in range(L.shape[0]):
                q = L[l]
                if q[4] <= 0 or (q[13] == 1 and ob < 0) or (q[13] == 2 and ob >= 0): continue
                lx, ly, lz = q[1] - x, q[2] - y, q[3] - z; D = ln(lx, ly, lz) + 1e-9; lx /= D; ly /= D; lz /= D; at = 1. / (1. + (D / q[6]) ** q[14])
                if q[11] > -1:
                    co = -(lx * q[7] + ly * q[8] + lz * q[9])
                    if co < q[11]: continue
                    s = clamp((co - q[11]) / (q[10] - q[11]), 0., 1.); at *= s * s * (3 - 2 * s)
                nl = nx * lx + ny * ly + nz * lz
                if nl <= 0: continue
                if gk >= 0:                                                          # in a stroke: one lip looks at the lamp and the other does not, and the near one throws its shadow in
                    o = MO[gk]; lu = lx * o[3] + ly * o[4] + lz * o[5]; lv = (lx * o[6] + ly * o[7] + lz * o[8]) * o[9]; tn = nl; nl = bx * lx + by * ly + bz * lz
                    if nl <= 0: continue
                    dk = o[13] / o[11]; sh = 1.
                    for h in range(1, 12):
                        s = h * .0022
                        if dk * (gd - cut(MS, MI, gu + lu * s, gv + lv * s, int(o[10]))) > s * tn: sh = 0.; break
                    nl *= sh
                    if nl <= 0: continue
                v = q[4] * at * nl * gain
                if v < .004: continue
                v *= shut(PO, VE, MN, rx, ry, rz, lx, ly, lz, D, e, own, q[12], far) * (.5 + .5 * occ); tone += v
                if v > best: best = v; cls = int(q[5])
            if haze > 0 and ob < 0: tone *= math.exp(-t / haze)
            M[j, i] = m; T[j, i] = tone; Z[j, i] = t; K[j, i] = cls if best > .3 * tone else -1
    return M, T, F, G, K, Z, Q
@njit(parallel=True, fastmath=True, cache=True)
def engrave(M, T, F, G, K, ramps, nr, own, pitch, gap, lin):
    """burin.engrave, told how close the lines stand (G) where that is known, and never finer than the sheet's own ruling"""
    H, W = M.shape; out = np.zeros((H, W, 3), np.float32)
    for j in prange(H):
        for i in range(W):
            m = M[j, i]
            if m < 0:
                for c in range(3): out[j, i, c] = lin[0, c]
                continue
            n = nr[m]; f = F[j, i]; g = float(G[j, i]); fix = g >= 0
            if g < 0:
                gx = 1e9; gy = 1e9
                if i > 0 and M[j, i - 1] == m: gx = abs(f - F[j, i - 1])
                if i < W - 1 and M[j, i + 1] == m: gx = min(gx, abs(f - F[j, i + 1]))
                if j > 0 and M[j - 1, i] == m: gy = abs(f - F[j - 1, i])
                if j < H - 1 and M[j + 1, i] == m: gy = min(gy, abs(f - F[j + 1, i]))
                if gx > 1e8: gx = 0.
                if gy > 1e8: gy = 0.
                g = math.sqrt(gx * gx + gy * gy)
            g += 1e-9; u = clamp(T[j, i], 0., .9999) * (n - 1); k = int(u); u -= k; u = clamp((u - gap) / (1 - 2 * gap), 0., 1.); lo = ramps[m, k]; hi = ramps[m, k + 1]
            if k == n - 2 and K[j, i] >= 0 and own[m] == 0: hi = K[j, i]
            if u <= 0: a = 0.
            elif u >= 1: a = 1.
            else:
                lv = math.log2(g * pitch)
                if fix and lv < 0.: lv = 0.
                o = math.floor(lv); fr = lv - o; s = f / 2.0 ** o * .5; r = s - math.floor(s); px = g / 2.0 ** o * .5; wide = min(u * .25 * (1 + fr), .5); thin = u * .25 * (1 - fr)
                a1 = clamp((wide - min(r, 1 - r)) / px + .5, 0., 1.); a2 = clamp((thin - abs(r - .5)) / px + .5, 0., 1.) if thin > .15 * px else 0.; a = max(a1, a2)
                if px > .45: a = u
            for c in range(3): out[j, i, c] = lin[lo, c] * (1 - a) + lin[hi, c] * a
    return out
def press(arr, cam, W, H, lights=(), men=(), amb=.05, haze=0., ss=2, pitch=6.5, gap=.08, ramps=None, raw=False, far=1e3, shade=None, floor_=.0, ghost=False):
    """-> linear picture (H * ss, W * ss, 3), distance. far: how many metres from somebody their shadow is still drawn. ghost: the men only throw shadows (somebody better drawn stands there). raw: also material, tone, line, density, light, leaf"""
    w, h = W * ss, H * ss; MN = np.array([man(p) for p in men]) if len(men) else np.zeros((0, 70)); L = np.array(lights, float).reshape(-1, 15); A = trace(w, h, cam.row(), *arr, MARKS.S_, MARKS.I_, MN, boxes(MN, cam, w, h) * (not ghost), L, amb, haze, far); M, T, F, G, K, Z, Q = A; T[M == 13] = 1.
    if shade is not None: q = shade(Z, M); T *= np.where(M >= 14, floor_ + (1 - floor_) * q, 1.)
    ra, na, oa = ramps or (R, NR, OWN)
    img = engrave(M, T, F, G, K, ra, na, oa, pitch * H / 1080 * ss, gap, LIN); return (img, Z, A) if raw else (img, Z)
# ------------------------------------------------------------------ on top: the edges of the paper, the lamp far off
@njit(parallel=True, fastmath=True, cache=True)
def _along(P, PO, VE, MN, L):
    """how much of the lamps' light arrives at these points, whichever way a surface there may look"""
    o = np.zeros(P.shape[0])
    for i in prange(P.shape[0]):
        x, y, z = P[i, 0], P[i, 1], P[i, 2]
        for l in range(L.shape[0]):
            q = L[l]
            if q[4] <= 0 or q[13] == 1: continue
            lx, ly, lz = q[1] - x, q[2] - y, q[3] - z; D = ln(lx, ly, lz) + 1e-9; lx /= D; ly /= D; lz /= D; at = 1. / (1. + (D / q[6]) ** q[14])
            if q[11] > -1:
                co = -(lx * q[7] + ly * q[8] + lz * q[9])
                if co < q[11]: continue
                s = clamp((co - q[11]) / (q[10] - q[11]), 0., 1.); at *= s
            v = q[4] * at
            if v > .004: o[i] += v * shut(PO, VE, MN, x + lx * .03, y + ly * .03, z + lz * .03, lx, ly, lz, D - .03, 1e-3, -1, q[12], 0.)
    return o
@njit(fastmath=True, cache=True)
def _stroke(img, Z, x0, y0, z0, x1, y1, z1, V, wide, reg, lin, tol, own):
    """one crease on the page. V: its light at even steps; reg: thresholds and registers"""
    H, W = Z.shape; l = math.hypot(x1 - x0, y1 - y0)
    if l < .5: return
    ux, uy = (x1 - x0) / l, (y1 - y0) / l; steep = abs(uy) > abs(ux); m = wide + 2; n = V.shape[0]
    A, B = (y0, y1) if steep else (x0, x1); lo, hi = int(max(min(A, B) - m, 0)), int(min(max(A, B) + m, (H if steep else W) - 1))
    for a in range(lo, hi + 1):
        t = (a + .5 - A) / (B - A); c = (x0 + (x1 - x0) * t) if steep else (y0 + (y1 - y0) * t); r = m / max(abs(uy) if steep else abs(ux), .3)
        for b in range(max(int(c - r), 0), min(int(c + r) + 1, W if steep else H)):
            i, j = (b, a) if steep else (a, b); px, py = i + .5 - x0, j + .5 - y0; s = px * ux + py * uy; d = abs(px * uy - py * ux)
            if s < 0 or s > l: continue
            q = s / l; iz = 1 / z0 + (1 / z1 - 1 / z0) * q; q3 = q / z1 / iz; f = q3 * (n - 1); k = min(int(f), n - 2); f -= k; v = V[k] * (1 - f) + V[k + 1] * f; w = wide * (.45 + .55 * clamp(v * 1.6, 0., 1.)); al = clamp(w * .5 - d + .5, 0., 1.)
            if al <= 0: continue
            if 1 / iz > Z[j, i] * (1 + tol) + .01: continue
            g = -1
            for h in range(reg.shape[0]):
                if v >= reg[h, 0]: g = int(reg[h, 1])
            if g < 0: continue
            for h in range(3): img[j, i, h] = img[j, i, h] * (1 - al) + lin[g, h] * al
STEPS = np.array([[.03, 1.], [.10, 8.], [.26, 9.], [.55, 10.]])
def edges(img, Z, cam, sheet, arr, lights, men=(), wide=1.7, steps=STEPS, n=60, tol=.004, floor=.0, k=1.):
    """every crease of the sheet as one thin line whose register is the light that gets to it. wide: pixels at 1080 lines; floor: the light no crease falls below"""
    h, w = Z.shape; f = w * cam.mm / 36; MN = np.array([man(p) for p in men]) if len(men) else np.zeros((0, 70)); L = np.array(lights, float).reshape(-1, 15); E = [q for q in sheet.E if q[2] > 0]; u = np.linspace(0, 1, n); near = .05; S = []
    for a, b, g in E:
        za, zb = (a - cam.eye) @ cam.f, (b - cam.eye) @ cam.f
        if max(za, zb) < near: continue
        if za < near: a = a + (b - a) * (near - za) / (zb - za)
        if zb < near: b = b + (a - b) * (near - zb) / (za - zb)
        S.append((a, b, g))
    if not S: return
    P = np.concatenate([a + (b - a) * u[:, None] for a, b, g in S]); v = _along(P, arr[0], arr[1], MN, L).reshape(len(S), n)
    for (a, b, g), q in zip(S, v):
        (x0, y0, z0), (x1, y1, z1) = (((w / 2 + f * ((p - cam.eye) @ cam.r) / ((p - cam.eye) @ cam.f), h / 2 - f * ((p - cam.eye) @ cam.u) / ((p - cam.eye) @ cam.f), np.linalg.norm(p - cam.eye))) for p in (a, b))
        if min(x0, x1) > w + 9 or max(x0, x1) < -9 or min(y0, y1) > h + 9 or max(y0, y1) < -9: continue
        _stroke(img, Z, x0, y0, z0, x1, y1, z1, np.maximum(q * g * k, floor), wide * h / 1080, steps, LIN, tol, 0)
def project(cam, p, W, H): v = np.asarray(p, float) - cam.eye; d = v @ cam.f; f = W * cam.mm / 36; return W / 2 + f * (v @ cam.r) / d, H / 2 - f * (v @ cam.u) / d, d
def kept(img, Z, cam, at, r, rings=1.4, step=6., fat=1.6, hide=.4, reg=15, moat=2.5, k=1.):
    """the lamp far off: a disc of r pixels (of 1080 lines) and rings ruled round it"""
    H, W = img.shape[:2]; q = H / 1080; x, y, d = project(cam, at, W, H)
    if d < 0 or k <= 0: return
    m = int((r + step * (math.ceil(rings) + 1)) * q) + 3; x0, x1, y0, y1 = max(int(x) - m, 0), min(int(x) + m, W), max(int(y) - m, 0), min(int(y) + m, H)
    if x1 <= x0 or y1 <= y0: return
    jj, ii = np.mgrid[y0:y1, x0:x1]; e = np.hypot(ii + .5 - x, jj + .5 - y) / q; ok = Z[y0:y1, x0:x1] > np.linalg.norm(np.asarray(at) - cam.eye) - hide
    if moat > 0: b = np.clip((r + moat - e) * q + .5, 0, 1) * ok * k; img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - b[..., None]) + LIN[0] * b[..., None]
    a = np.clip((r - e) * q + .5, 0, 1)
    for i in range(1, math.ceil(rings) + 1): f = fat * (1 - .35 * (i - 1)) * min(1., rings - i + 1); a = np.maximum(a, np.clip(f * q, 0, 1) * np.clip((f / 2 - abs(e - r - i * step)) * q + .5, 0, 1))
    a = a * ok * k; img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a[..., None]) + LIN[reg] * a[..., None]
