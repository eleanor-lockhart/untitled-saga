"""The great window from inside: the dark room with one hole in it, the sky that turns, the rows of cargo, and what the glass mirrors.
World: the glass is y = 0, the room is y < 0, x to the right as one looks out, z up from the floor. Everything here is drawn at twice the size and ends in burin.down(img, 2)."""
from kbase import *
import kbody as KP, krib
import pastor
from pastor import sun
jitdir(ME / 'kbody.py', ME / 'krib.py', ME / 'kwin.py', SHIFT / 'host/pastor.py')
LIN = burin.LIN
@njit(fastmath=True, cache=True)
def rrect(x, z, hw, hh, r): a, b = abs(x) - hw + r, abs(z) - hh + r; return math.hypot(max(a, 0.), max(b, 0.)) + min(max(a, b), 0.) - r
# ------------------------------------------------------------------ the sky of K3: everything on the page is a turn about one point
@njit(parallel=True, fastmath=True, cache=True)
def _sky(W, H, ax, ay, px, py, pr, dx, dy, ring, glow, dawn, dawnw, white, reach=.16):
    """by place on the page, in heights from the middle, y up. (ax, ay): what does not turn; (px, py, pr): the planet; (dx, dy): the place on its edge where the day will be -> tone, line, material (0 sky, 1 planet, 2 the hair of dawn)"""
    I = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); M = np.zeros((H, W), np.int16)
    for j in prange(H):
        for i in range(W):
            x, y = (i + .5 - W / 2) / H, (H / 2 - j - .5) / H; d = math.hypot(x - px, y - py) - pr; R = math.hypot(x - ax, y - ay); s = math.hypot(x - dx, y - dy); near = math.exp(-(s / dawnw) ** 2)
            if d > 0:
                q = glow * (2.35 * math.exp(-d / .030) + 1.15 * math.exp(-d / .13)) * (.55 + .45 * near); I[j, i] = q; F[j, i] = d * 170
                if d < dawn * near: M[j, i] = 2; I[j, i] = 1. + 1.5 * (1 - d / (dawn * near + 1e-9))
                elif q < .42: M[j, i] = 3; F[j, i] = R * 108; I[j, i] = ring * math.exp(-R / .75) + white * math.exp(-R / reach)
            else: M[j, i] = 1; I[j, i] = .10 + .55 * math.exp(d / .20) * (.4 + .6 * near); F[j, i] = d * 170
    return I, F, M
SKYR = np.zeros((8, 8), np.int64); SKYN = np.full(8, 2, np.int64)
for k_, r_ in {0: [0, 1, 2, 3, 3], 1: [0, 1, 2], 2: [2, 13, 14, 14], 3: [0, 1, 2, 8]}.items(): SKYR[k_, :len(r_)] = r_; SKYN[k_] = len(r_)
@njit(parallel=True, fastmath=True, cache=True)
def _trails(img, ok, S, ax, ay, lin):
    """stars that have drawn an arc about (ax, ay). S, rows: how far from it, angle now, how long the arc is behind it (radians, against the clock), radius of the star, half the width of the arc, register of the star, of the arc, how bright 0..1. Samples and radians"""
    H, W = ok.shape
    for j in prange(H):
        for i in range(W):
            if not ok[j, i]: continue
            x, y = i + .5 - ax, ay - j - .5; R = math.hypot(x, y); th = 0.; got = False
            for k in range(S.shape[0]):
                q = S[k]
                if q[7] <= 0 or abs(R - q[0]) > q[3] + 2: continue
                if not got: th = math.atan2(y, x); got = True
                a = th - q[1]; a -= 6.283185307 * math.floor(a / 6.283185307 + .5); u = a / max(q[2], 1e-6)
                if a > 0 and u < 1:
                    e = clamp(q[4] * (1 - u) ** .6 - abs(R - q[0]) + .5, 0., 1.) * q[7]
                    if e > 0:
                        c = int(q[6])
                        for m in range(3): img[j, i, m] = img[j, i, m] * (1 - e) + lin[c, m] * e
                if abs(a) * R < q[3] + 2:
                    e = clamp(q[3] - math.hypot(R - q[0], a * R) + .5, 0., 1.) * q[7]
                    if e > 0:
                        c = int(q[5])
                        for m in range(3): img[j, i, m] = img[j, i, m] * (1 - e) + lin[c, m] * e
# ------------------------------------------------------------------ the room: wall, the thickness of it, floor, and (K6) a wall at the left
WALL_, REVEAL, FLOOR, LIP, SIDE, WWALL, WREV, WFLOOR = 1, 2, 3, 4, 5, 6, 7, 8
WIN = (-.45, 1.66, 4.65, 1.58, .75); DEEP = .30
@njit(parallel=True, fastmath=True, cache=True)
def room(W, H, C, win, S, B, white, cold, soft_):
    """the dark platform and the thick wall with one hole in it -> material (-1: outside), tone, line, distance. S: where the white light stands (x y z); B: her, as capsules, for her shadow; white: how strong; cold: starlight"""
    M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); Z = np.full((H, W), 1e9, np.float32); wx, wz, hw, hh, r = win[0], win[1], win[2], win[3], win[4]
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n
            t = -C[1] / dy if dy > 1e-6 else 1e9; tf = -C[2] / dz if dz < -1e-6 else 1e9
            if tf < t:
                x, y = C[0] + dx * tf, C[1] + dy * tf; M[j, i] = FLOOR; Z[j, i] = tf; F[j, i] = y * 30
                t2 = -y / dy if dy > 1e-6 else 1e9; g = 0.
                if t2 < 1e8: q = rrect(x + dx * t2 - wx, -dz * t2 - wz, hw, hh, r); g = clamp(-q / 2.2, 0., 1.) * math.exp(-t2 / 5.)
                T[j, i] = .06 + cold * .16 * g
                if white > 0:
                    e = (0. - S[1]) / (y - S[1]); X, Q = S[0] + (x - S[0]) * e, S[2] + (0. - S[2]) * e; lit = clamp(.5 - rrect(X - wx, Q - wz, hw, hh, r) / .05, 0., 1.)
                    if lit > 0:
                        for k in range(B.shape[0]):
                            d, s_, r_ = pass_by(x, y, 0., S[0], S[1], S[2], B[k, 0], B[k, 1], B[k, 2], B[k, 3], B[k, 4], B[k, 5]); lit = min(lit, clamp(.5 + (d - B[k, 6] - (B[k, 7] - B[k, 6]) * r_) / (soft_ * s_ + .004), 0., 1.))
                        v = white * lit * math.exp(y / 5.)
                        if v > .02: M[j, i] = WFLOOR; T[j, i] = v; F[j, i] = y * 30
                continue
            if t > 1e8: M[j, i] = WALL_; T[j, i] = .03; Z[j, i] = 60.; continue
            x, z = C[0] + dx * t, C[2] + dz * t; q = rrect(x - wx, z - wz, hw, hh, r)
            if q >= 0:
                M[j, i] = WALL_; Z[j, i] = t; F[j, i] = q * 30; T[j, i] = .14 * math.exp(-q / .8) + .03
                if q < .06: M[j, i] = LIP; T[j, i] = .22; F[j, i] = q * 90
                continue
            for _ in range(60):
                if t * dy + C[1] > DEEP: break
                q = rrect(C[0] + dx * t - wx, C[2] + dz * t - wz, hw, hh, r)
                if q > -.0015:
                    x, z = C[0] + dx * t, C[2] + dz * t; e = .002; gx = -(rrect(x + e - wx, z - wz, hw, hh, r) - rrect(x - e - wx, z - wz, hw, hh, r)) / .004; gz = -(rrect(x - wx, z + e - wz, hw, hh, r) - rrect(x - wx, z - e - wz, hw, hh, r)) / .004; y = (C[1] + dy * t) / DEEP
                    M[j, i] = REVEAL; Z[j, i] = t; F[j, i] = (C[1] + dy * t) * 60; T[j, i] = .10 + cold * .16 * (.3 + .7 * y)
                    if white > 0:
                        lx, ly, lz = S[0] - x, S[1] - y * DEEP, S[2] - z; k = ln(lx, ly, lz); v = white * max((gx * lx + gz * lz) / k, 0.) * 1.6 * (.4 + .6 * y)
                        if v > .05: M[j, i] = WREV; T[j, i] = v
                    break
                t += max(-q, .002) * .98
    return M, T, F, Z
ROOMR = np.zeros((12, 8), np.int64); ROOMN = np.full(12, 2, np.int64)
for k_, r_ in {WALL_: [0, 0, 1, 1], REVEAL: [0, 1, 2, 3, 3], FLOOR: [0, 0, 1, 2, 2], LIP: [0, 1, 2, 3], WREV: [0, 1, 8, 9, 10], WFLOOR: [0, 1, 8, 9, 10], WWALL: [0, 1, 8, 9, 10]}.items(): ROOMR[k_, :len(r_)] = r_; ROOMN[k_] = len(r_)
def cut(M, T, F, R, N, H, pitch=6.5, gap=.08): h, w = M.shape; return burin.engrave(M.astype(np.int64), T.astype(np.float32), F.astype(np.float32), np.full((h, w), -1, np.int8), R, N, np.ones(len(N), np.int64), max(pitch * H / 1080, 1.6) * 2, gap, LIN)
# ------------------------------------------------------------------ her, in this light: cold (what there is), E (her own lamp), white (the warship's)
WHITE = {KP.SMOCK: [0, 1, 8, 9, 10], KP.SCARF: [0, 1, 8, 9, 10], KP.STRIPE: [0, 1, 2, 8, 9], KP.HOOD: [0, 1, 8, 9, 10], KP.PLATE: [1, 8, 9, 10, 10], KP.EDGE: [0, 1, 8, 9], KP.FRAME: [0, 1, 8, 9], KP.SLAT: [0, 1, 8, 9], KP.BELT: [0, 1, 8], KP.FORE: [0, 1, 8, 9, 10]}
def wramps(base=20, rib=70):
    """her registers for these shots: {material: (cold, by her own lamp, by the white light)}"""
    r = {}
    for k, v in KP.RAMPS.items(): r[base + k] = (v[0], v[1] if len(v) > 1 else v[0], WHITE.get(k if k < KP.HR0 else KP.FORE, v[-1]))
    r[rib], r[rib + 1] = (KP.WOOL[0], KP.WOOL[1], WHITE[KP.SCARF]), (KP.RAMPS[KP.STRIPE][0], KP.RAMPS[KP.STRIPE][1], WHITE[KP.STRIPE]); return r
def far_white(at, power, only=ALL, wrap=.05, size=.045, reach=1e4): return lantern(at, power, F_, 0., reach, only=only, wrap=wrap, size=size) if False else [*np.asarray(at, float), power, reach, 2, -2., -9, 0, 0., 0., 0., 0., 0., 1., .05, only, size, 1., wrap]
def ink(G, cam, lamps, caps, amb, rimk, ramps, lit={}, pitch=6.5, blur=.9, shoulder=True, over=None, more=None):
    """a page of bodies, lit and cut, not yet made small -> linear picture at twice the size; G.M and G.Z go with it"""
    W, H = G.W, G.H; L = np.zeros((H, W, 3), np.float32); shine(G.M, G.Z, G.N, G.A, G.O, cam.row(), W, H, np.array(lamps, float).reshape(-1, 20), np.array(caps, float).reshape(-1, 9), amb, rimk, L); k = blur * H / 540
    if more is not None: L2 = np.zeros_like(L); shine(G.M, G.Z, G.N, G.A, G.O, cam.row(), W, H, np.array(more[0], float).reshape(-1, 20), np.array(more[1], float).reshape(-1, 9), 0., rimk, L2); L += L2        # other lamps, with other things in their way
    if over is not None: over(L)
    if k > .3: L = soft(G.M, L, k)
    inks = Inks(ramps, lit); T, K = tones(G, L, inks, shoulder, True); M = G.M.astype(np.int64) + np.where(G.M >= 0, K.astype(np.int64) * NM, 0)
    return burin.engrave(M, T, G.F, np.full(M.shape, -1, np.int8), inks.R, inks.n, inks.own, max(pitch * H / 1080, 1.6) * 2, .09, LIN)
def lay(img, Z, I, G): k = (G.M >= 0) & (G.Z < Z); img[k] = I[k]; Z[k] = G.Z[k]; return img, Z
# ------------------------------------------------------------------ her legs, which the lamp room never showed: two short ones, in felt boots
@njit(fastmath=True)
def legs_sd(x, y, z, P):
    d = 1e9
    for k in range(2):
        a = k * 6; hx, hy, ax_, ay_, az, s = P[a], P[a + 1], P[a + 2], P[a + 3], P[a + 4], (-1. if k else 1.)
        d = min(d, cap(x, y, z, hx, hy, .50, ax_, ay_, az + .12, .105, .080)); b = smin(cap(x, y, z, ax_, ay_, az + .10, ax_ + .01 * s, ay_, az + .22, .078, .088), ell(x - ax_ - .008 * s, y - ay_ - .075, z - az - .045, .078, .150, .062), .05); b = max(b, -(z - az)); d = smin(d, b, .012)
    return d * .85, 0
@njit(fastmath=True)
def legs_ph(x, y, z, m, P): return z * 185
tracer('legs', 'legs_sd', 'legs_ph', globals())
def put_legs(G, cam, at, yaw, feet=((.115, .0, 0.), (-.115, .0, 0.)), base=80, owner=20, s=KP.SIZE):
    P = np.zeros(12)
    for k, f in enumerate(feet): P[k * 6:k * 6 + 5] = (.095 if k == 0 else -.095), 0., f[0], f[1], f[2]
    return G.add(trace_legs, cam, P, (-.32, -.30, -.01), (.32, .45, .62), at, yaw, s, base, owner)
def leg_caps(at, yaw, feet=((.115, .0, 0.), (-.115, .0, 0.)), owner=20, s=KP.SIZE):
    """the same two legs, and the skirt down to its hem, as capsules: without them her shadow on a floor hangs loose from her feet"""
    g = lambda *p: out(p, at, yaw, s); r = [[*g(0, 0, .74), *g(0, .0, .56), .27 * s, .29 * s, owner]]
    for k, f in enumerate(feet): r += [[*g(.095 if k == 0 else -.095, 0., .50), *g(f[0], f[1], f[2] + .12), .105 * s, .080 * s, owner], [*g(f[0], f[1] - .03, f[2] + .05), *g(f[0], f[1] + .15, f[2] + .04), .065 * s, .055 * s, owner]]
    return r
LEGR = ([0, 0, 1, 2], [0, 1, 2, 14], [0, 1, 8, 9])
# ------------------------------------------------------------------ rows of the same box, far off: solved, not walked to. Each hangs a little differently
FRONT, TOPS, ENDS = 1, 2, 3
@njit(parallel=True, fastmath=True, cache=True)
def _boxes(w, h, C, B, hs, lx, ly, lz, M, T, F, Z):
    """B, rows: middle x y z, its own three axes (along the row, away, up), how much of the white light it gets. hs: half sizes. l: the way to the light, in the world"""
    n = B.shape[0]; win = np.zeros((n, 4), np.int64)
    for k in range(n):
        A = B[k, 3:12].copy().reshape(3, 3); x0 = y0 = 1e9; x1 = y1 = -1e9; ok = True
        for c in range(8):
            a, b, g = hs[0] * (1 if c & 1 else -1), hs[1] * (1 if c & 2 else -1), hs[2] * (1 if c & 4 else -1)
            px, py, pz = B[k, 0] + a * A[0, 0] + b * A[1, 0] + g * A[2, 0] - C[0], B[k, 1] + a * A[0, 1] + b * A[1, 1] + g * A[2, 1] - C[1], B[k, 2] + a * A[0, 2] + b * A[1, 2] + g * A[2, 2] - C[2]
            d = px * C[3] + py * C[4] + pz * C[5]
            if d < .1: ok = False; break
            s = w * C[12] / d; X = w / 2 + s * (px * C[6] + py * C[7] + pz * C[8]); Y = h / 2 - s * (px * C[9] + py * C[10] + pz * C[11]); x0 = min(x0, X); x1 = max(x1, X); y0 = min(y0, Y); y1 = max(y1, Y)
        if ok: win[k, 0] = max(int(x0) - 1, 0); win[k, 1] = min(int(x1) + 2, w); win[k, 2] = max(int(y0) - 1, 0); win[k, 3] = min(int(y1) + 2, h)
    for j in prange(h):
        for k in range(n):
            if j < win[k, 2] or j >= win[k, 3]: continue
            A = B[k, 3:12].copy().reshape(3, 3); l0, l1, l2 = lx * A[0, 0] + ly * A[0, 1] + lz * A[0, 2], lx * A[1, 0] + ly * A[1, 1] + lz * A[1, 2], lx * A[2, 0] + ly * A[2, 1] + lz * A[2, 2]
            ox, oy, oz = C[0] - B[k, 0], C[1] - B[k, 1], C[2] - B[k, 2]; o0 = ox * A[0, 0] + oy * A[0, 1] + oz * A[0, 2]; o1 = ox * A[1, 0] + oy * A[1, 1] + oz * A[1, 2]; o2 = ox * A[2, 0] + oy * A[2, 1] + oz * A[2, 2]
            for i in range(win[k, 0], win[k, 1]):
                sx, sy = (i + .5 - w / 2) / w, (h / 2 - j - .5) / w; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; q = ln(dx, dy, dz); dx /= q; dy /= q; dz /= q
                d0 = dx * A[0, 0] + dy * A[0, 1] + dz * A[0, 2]; d1 = dx * A[1, 0] + dy * A[1, 1] + dz * A[1, 2]; d2 = dx * A[2, 0] + dy * A[2, 1] + dz * A[2, 2]
                t0 = (-hs[0] * (1 if d0 > 0 else -1) - o0) / (d0 if abs(d0) > 1e-9 else 1e-9); t1 = (-hs[1] * (1 if d1 > 0 else -1) - o1) / (d1 if abs(d1) > 1e-9 else 1e-9); t2 = (-hs[2] * (1 if d2 > 0 else -1) - o2) / (d2 if abs(d2) > 1e-9 else 1e-9); t = max(t0, max(t1, t2))
                if t <= 0 or t >= Z[j, i]: continue
                a, b, g = (o0 + d0 * t) / hs[0], (o1 + d1 * t) / hs[1], (o2 + d2 * t) / hs[2]
                if abs(a) > 1.0001 or abs(b) > 1.0001 or abs(g) > 1.0001: continue
                Z[j, i] = t; v = B[k, 12]
                if t == t1:                                                                              # the long side: a frame, three broad panels, one latch
                    M[j, i] = FRONT; e = max(l1 * (-1 if d1 > 0 else 1), 0.); F[j, i] = g * 9 + k * .37; q = v * e / .90 * (.735 + .13 * a + .10 * g); m1 = max(abs(a) - .86, (abs(g) - .82) * .9)
                    if m1 < 0:
                        r = (a + .86) / 1.72 * 3; r = abs(r - math.floor(r + .5)) / 3 * 1.72
                        if r < .030 and abs(a) < .8: q *= .12
                        elif r < .085 and abs(a) < .8: q *= .72
                        if abs(g + .02) < .17 and abs(a - .287) < .16: q = v * e * .42
                        if abs(g + .02) < .085 and abs(a - .287) < .10: q = .02
                    elif m1 < .030: q *= .12
                    T[j, i] = q
                elif t == t2: M[j, i] = TOPS; F[j, i] = b * 5; T[j, i] = v * max(l2 * (-1 if d2 > 0 else 1), 0.) * .8 + .03
                else:
                    M[j, i] = ENDS; F[j, i] = g * 9; m1 = max(abs(b) - .84, (abs(g) - .84)); T[j, i] = v * (.42 if m1 > .10 else .20 if m1 < 0 else .02)
@njit(parallel=True, fastmath=True, cache=True)
def _bars(w, h, C, B, lx, ly, lz, M, T, F, Z):
    """plain bars in the light of the boxes: the clamps that hold them. B, rows: middle x y z, its own three axes (along the row, away, up), its share of the light, half sizes (3); then where it lies on the front it belongs to: its middle across and up (-1..1 at the front's edges), half of what it spans of it across and up, lines up the front, their phase; how much its light changes across that front"""
    n = B.shape[0]; win = np.zeros((n, 4), np.int64)
    for k in range(n):
        A = B[k, 3:12].copy().reshape(3, 3); x0 = y0 = 1e9; x1 = y1 = -1e9; ok = True
        for c in range(8):
            a, b, g = B[k, 13] * (1 if c & 1 else -1), B[k, 14] * (1 if c & 2 else -1), B[k, 15] * (1 if c & 4 else -1)
            px, py, pz = B[k, 0] + a * A[0, 0] + b * A[1, 0] + g * A[2, 0] - C[0], B[k, 1] + a * A[0, 1] + b * A[1, 1] + g * A[2, 1] - C[1], B[k, 2] + a * A[0, 2] + b * A[1, 2] + g * A[2, 2] - C[2]
            d = px * C[3] + py * C[4] + pz * C[5]
            if d < .1: ok = False; break
            s = w * C[12] / d; X = w / 2 + s * (px * C[6] + py * C[7] + pz * C[8]); Y = h / 2 - s * (px * C[9] + py * C[10] + pz * C[11]); x0 = min(x0, X); x1 = max(x1, X); y0 = min(y0, Y); y1 = max(y1, Y)
        if ok: win[k, 0] = max(int(x0) - 1, 0); win[k, 1] = min(int(x1) + 2, w); win[k, 2] = max(int(y0) - 1, 0); win[k, 3] = min(int(y1) + 2, h)
    for j in prange(h):
        for k in range(n):
            if j < win[k, 2] or j >= win[k, 3]: continue
            A = B[k, 3:12].copy().reshape(3, 3); l1, l2 = lx * A[1, 0] + ly * A[1, 1] + lz * A[1, 2], lx * A[2, 0] + ly * A[2, 1] + lz * A[2, 2]; h0, h1, h2_ = B[k, 13], B[k, 14], B[k, 15]; v = B[k, 12]
            ox, oy, oz = C[0] - B[k, 0], C[1] - B[k, 1], C[2] - B[k, 2]; o0 = ox * A[0, 0] + oy * A[0, 1] + oz * A[0, 2]; o1 = ox * A[1, 0] + oy * A[1, 1] + oz * A[1, 2]; o2 = ox * A[2, 0] + oy * A[2, 1] + oz * A[2, 2]
            for i in range(win[k, 0], win[k, 1]):
                sx, sy = (i + .5 - w / 2) / w, (h / 2 - j - .5) / w; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; q = ln(dx, dy, dz); dx /= q; dy /= q; dz /= q
                d0 = dx * A[0, 0] + dy * A[0, 1] + dz * A[0, 2]; d1 = dx * A[1, 0] + dy * A[1, 1] + dz * A[1, 2]; d2 = dx * A[2, 0] + dy * A[2, 1] + dz * A[2, 2]
                t0 = (-h0 * (1 if d0 > 0 else -1) - o0) / (d0 if abs(d0) > 1e-9 else 1e-9); t1 = (-h1 * (1 if d1 > 0 else -1) - o1) / (d1 if abs(d1) > 1e-9 else 1e-9); t2 = (-h2_ * (1 if d2 > 0 else -1) - o2) / (d2 if abs(d2) > 1e-9 else 1e-9); t = max(t0, max(t1, t2))
                if t <= 0 or t >= Z[j, i]: continue
                a, b, g = (o0 + d0 * t) / h0, (o1 + d1 * t) / h1, (o2 + d2 * t) / h2_
                if abs(a) > 1.0001 or abs(b) > 1.0001 or abs(g) > 1.0001: continue
                Z[j, i] = t; a = B[k, 16] + a * B[k, 18]; g = B[k, 17] + g * B[k, 19]; F[j, i] = g * B[k, 20] + B[k, 21]
                if t == t1: M[j, i] = FRONT; T[j, i] = v * max(l1 * (-1 if d1 > 0 else 1), 0.) / .90 * (.735 + (.13 * a + .10 * g) * B[k, 22])
                elif t == t2: M[j, i] = TOPS; F[j, i] = b * 2; T[j, i] = v * max(l2 * (-1 if d2 > 0 else 1), 0.) * .8 + .03
                else: M[j, i] = ENDS; T[j, i] = v * .22
BOXR = np.zeros((8, 8), np.int64); BOXN = np.full(8, 2, np.int64)
for k_, r_ in {FRONT: [0, 8, 9, 10, 10], TOPS: [0, 1, 8, 9, 10], ENDS: [0, 1, 2, 3]}.items(): BOXR[k_, :len(r_)] = r_; BOXN[k_] = len(r_)
@njit(parallel=True, fastmath=True, cache=True)
def _glass(img, A, K, D, pitch, dim, lin):
    """lays on what the inside of the glass mirrors. A: how strong 0..1, K: its register; D: dark things in it, which take away from what is bright behind them. Cut in level lines that stand still on the page"""
    H, W = A.shape
    for j in prange(H):
        f = (j + .5) / pitch; f0 = abs(f - math.floor(f) - .5) * 2; f1 = 1 - f0
        for i in range(W):
            if D[j, i] > .02:
                e = 1. if D[j, i] > .97 else clamp((D[j, i] - f1) * pitch * .5 + .5, 0., 1.)
                for m in range(3): img[j, i, m] = img[j, i, m] * (1 - e) + min(img[j, i, m], lin[1, m]) * e
            if A[j, i] <= .01: continue
            l = .2126 * img[j, i, 0] + .7152 * img[j, i, 1] + .0722 * img[j, i, 2]; a = A[j, i] * (1 - dim * min(l * 1.2, 1.)); hw = a * pitch * .5; e = 1. if a > .93 else clamp(hw - f0 * pitch * .5 + .5, 0., 1.) * min(1., .9 * hw)
            if e > 0:
                c = int(K[j, i])
                for m in range(3): img[j, i, m] = img[j, i, m] * (1 - e) + lin[c, m] * e
# ------------------------------------------------------------------ her hook alone, without the arm that holds it out: a ring, a neck, a curl. Origin: the pin it hangs on
from lroom import HR, HT, SHANK
@njit(fastmath=True)
def bare_sd(x, y, z, P):
    c, q = math.cos(P[0]), math.sin(P[0]); u, w = (x * c + z * q) * P[1], -x * q + z * c; k = P[2]
    d = math.hypot(math.hypot(u, w) - .026, y) - .0105 * k; w += HR + SHANK + .022; d = smin(d, cap(u, y, w, 0., 0., HR + SHANK - .006, 0., 0., HR, .0110 * k, HT * k), .012); r = math.hypot(u, w)
    if r < .13:
        a = math.atan2(-u, w); e = abs(r - HR) if a > 0 or w < 0 else 1e9
        d = min(d, math.hypot(e, y) - HT * k - .0045 * ss(-.2, -1., w / HR)); d = min(d, cap(u, y, w, HR, 0., .0, HR * 1.22, 0., HR * .55, HT * .95 * k, HT * .50))
    return d * .9, 0
@njit(fastmath=True)
def bare_ph(x, y, z, m, P): return (z + x * .5) * 300
tracer('bare', 'bare_sd', 'bare_ph', globals())
