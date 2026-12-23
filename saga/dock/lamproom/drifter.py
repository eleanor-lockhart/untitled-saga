"""The keeper of the lamps when nothing weighs anything: shift/lamps/keeper.py with a turned frame round her, legs and boots, a smock that opens like a bell, and her scarf as a long ribbon of its own.

    import crimson, old; old.use('dock/lamproom') if you are in another folder; import drifter as D
    B = D.turned(face, up)                         her axes in the world, as columns: her right, the way she faces, her up.   D.spin(B, axis, degrees)
    K = D.keeper(knees=.., ...)                    everything keeper.keeper takes (look, handr, handl, open, lean ..), in HER axes, and: legs=((knee, ankle), (knee, ankle)) right and left, or fold=0 (legs straight) .. 1 (knees drawn up); skirt=(right, front, down): where the hem of the smock blows; flare
    at = D.placed(K, B, c, D.CHE)                  where her origin is, if that joint of hers (CHE chest, PEL, HED, WRR ..) is to be at c
    D.put(G, cam, K, B, at, base, owner)           onto a page of glim.Layers -> her capsules, for shadows
    D.mouth(K, B, at) -> where her light comes out, which way, which way is up.   D.joint(K, B, at, i) a joint of hers in the world
    S = D.scarf(root, t, ...)                      the scarf: points and widths.   D.put_scarf(G, cam, S, base, owner) -> its capsules
    D.put_lamp(G, cam, at, B, base, owner, hood)   a lamp as a free body: at is the middle of its glass, B its axes (third column: which way its ring is)
Materials: keeper's own, + TROU, BOOTM, LINING. D.RAMPS has them all."""
import sys, math, pathlib
import old; old.use('!shift/common', 'shift/lamps', 'shift/host', 'shift/window')
import glim, numpy as np
MINE = pathlib.Path(__file__).resolve().parent; glim.CACHE = MINE / 'cache'
from glim import *
import keeper as KP, lroom as RM, hand as HN
from keeper import PEL, CHE, SHR, SHL, ELR, ELL, WRR, WRL, HED, HX, HF, HU, OPT, OPN, HNR, HNL, NP, SIZE, PZ, SMOCK, SCARF, HOOD, PLATE, EDGE, FRAME, SLAT, MLIT, MCORE, BELT, STRIPE, FORE, HR0, HL0, head_sd, sleeve_, keeper_ph
from hand import hand, hand_phase
jitdir(SAGA / 'burin.py', SHIFT / 'common/props.py', SHIFT / 'common/hand.py', SHIFT / 'lamps/glim.py', SHIFT / 'lamps/keeper.py', __file__)
TROU, BOOTM, LINING = 22, 23, 24
RR, LEG, SKT = NP, NP + 9, NP + 33                                                                       # world to her; hip knee ankle toe, right then left; the smock below the belt: which way, flare, phase
NF = SKT + 5
def unit(v): v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-12)
def turned(face, up): f = unit(face); u = np.asarray(up, float); u = unit(u - f * (u @ f)); return np.stack([np.cross(f, u), f, u], 1)
def rot(axis, deg):
    a = unit(axis); c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg)); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); return np.eye(3) + s * K + (1 - c) * K @ K
def spin(B, axis, deg): return rot(axis, deg) @ B
def keeper(fold=.35, legs=None, skirt=None, flare=.09, phase=0., **k):
    P = np.zeros(NF); q = KP.keeper(**k); P[:NP] = q; pel = q[PEL:PEL + 3]; hip = np.array([.095, .0, -.06])
    if legs is None:
        a = math.radians(12 + 95 * fold); b = math.radians(14 + 100 * fold); th = lambda s: np.array([s * .05, math.sin(a), -math.cos(a)]); sh = lambda s: np.array([-s * .03, math.sin(a - b), -math.cos(a - b)])
        legs = [(pel + hip * (s, 1, 1) + unit(th(s)) * .42, pel + hip * (s, 1, 1) + unit(th(s)) * .42 + unit(sh(s)) * .40) for s in (1, -1)]
    for n, (s, (kn, an)) in enumerate(zip((1, -1), legs)):
        kn, an = np.asarray(kn, float), np.asarray(an, float); h = pel + hip * (s, 1, 1); d = unit(an - kn); f = unit(np.cross(d, [1., 0, 0])); f = f if f @ (kn - (h + an) / 2) > -.05 else -f; P[LEG + 12 * n:LEG + 12 * n + 12] = np.concatenate([h, kn, an, an + unit(f * .9 + d * .5) * .15])
    if skirt is None: m = (P[LEG + 3:LEG + 6] + P[LEG + 15:LEG + 18]) / 2 - pel; skirt = unit(m) + np.array([0, 0, -.5])
    P[SKT:SKT + 3] = unit(skirt); P[SKT + 3] = flare; P[SKT + 4] = phase; P[RR:RR + 9] = np.eye(3).ravel(); return P
def placed(K, B, c, j=CHE, s=SIZE): return np.asarray(c, float) - s * B @ K[j:j + 3]
def joint(K, B, at, j, d=(0, 0, 0), s=SIZE): return np.asarray(at, float) + s * B @ (K[j:j + 3] + np.asarray(d, float))
def to_her(B, at, p, s=SIZE): return B.T @ (np.asarray(p, float) - at) / s
def mouth(K, B, at, s=SIZE): p = K[HED:HED + 3] + K[HF:HF + 3] * .128 + K[HU:HU + 3] * (PZ - .046); return at + s * B @ p, B @ K[HF:HF + 3], B @ K[HU:HU + 3]
BALLS = ((PEL, .34), (CHE, .30), (HED, .24), (ELR, .12), (ELL, .12), (WRR, .24), (WRL, .24), (LEG + 3, .16), (LEG + 6, .13), (LEG + 9, .09), (LEG + 15, .16), (LEG + 18, .13), (LEG + 21, .09))
def put(G, cam, K, B, at, base=0, owner=20, s=SIZE):
    P = K.copy(); P[RR:RR + 9] = B.T.ravel(); q = np.array([B @ K[j:j + 3] for j, _ in BALLS] + [B @ (K[PEL:PEL + 3] + K[SKT:SKT + 3] * .5)]); r = np.array([r for _, r in BALLS] + [.38])[:, None]; G.add(trace_float, cam, P, tuple((q - r).min(0)), tuple((q + r).max(0)), at, 0., s, base, owner); return caps(K, B, at, owner, s)
def caps(K, B, at, owner, s=SIZE):
    g = lambda i, d=(0, 0, 0): joint(K, B, at, i, d, s); S = K[SKT:SKT + 3]; r = [[*g(PEL), *g(CHE), .235 * s, .20 * s, owner], [*g(PEL), *g(PEL, S * .46), .23 * s, .29 * s, owner], [*g(SHR), *g(SHL), .09 * s, .09 * s, owner], [*g(HED, (0, -.02, 0)), *g(HED, (0, -.04, -.10)), .185 * s, .17 * s, owner]]
    for a, b, c in ((SHR, ELR, WRR), (SHL, ELL, WRL)): r += [[*g(a), *g(b), .088 * s, .08 * s, owner], [*g(b), *g(c), .05 * s, .042 * s, owner]]
    for o in (LEG, LEG + 12): r += [[*g(o + 3), *g(o + 6), .085 * s, .075 * s, owner], [*g(o + 6), *g(o + 9), .06 * s, .05 * s, owner]]
    return r
@njit(fastmath=True)
def float_sd(X_, Y_, Z_, P):
    x = P[RR] * X_ + P[RR + 1] * Y_ + P[RR + 2] * Z_; y = P[RR + 3] * X_ + P[RR + 4] * Y_ + P[RR + 5] * Z_; z = P[RR + 6] * X_ + P[RR + 7] * Y_ + P[RR + 8] * Z_
    px, py, pz = P[PEL], P[PEL + 1], P[PEL + 2]; b = ln(x - px, y - py, z - pz - .1) - 1.02
    if b > .30: return b, SMOCK
    # the smock above the belt: gathered on a yoke, a rounded back
    cx, cy, cz = P[CHE], P[CHE + 1], P[CHE + 2]; ux, uy, uz = cx - px, cy - py, cz - pz; L = ln(ux, uy, uz); ux /= L; uy /= L; uz /= L; q = (x - px) * ux + (y - py) * uy + (z - pz) * uz; q1 = clamp(q, -.06, L - .05)
    X, Y, Z = x - px - ux * q1, y - py - uy * q1, z - pz - uz * q1; an = math.atan2(X, Y); low = ss(.40, .05, q); hw = .200 + .050 * ss(.42, .12, q1); belly = .030 * ss(.30, .10, q1) * ss(-.30, .05, q1)
    fold = low * (.0095 * math.sin(an * 11 + 1.1 * math.sin(q * 5)) + .0055 * math.sin(an * 5 + 1.) + .004 * math.sin(an * 23 + q * 3)) + .0035 * math.sin(q * 60 + 1.5 * math.sin(an * 3)) * ss(.02, -.02, abs(q + .02) - .05)
    r = math.sqrt((X / 1.0) ** 2 + ((Y - belly * .4) * 1.18) ** 2 + Z * Z); d = (r - hw - belly * ss(-.4, .8, math.cos(an)) - fold) * .78; d = smin(d, cap(x, y, z, P[SHR], P[SHR + 1], P[SHR + 2], P[SHL], P[SHL + 1], P[SHL + 2], .090, .090), .09)
    d = smin(d, ell(x - cx, y - cy + .055, z - cz + .02, .175, .120, .165), .08); m = SMOCK
    # below it: a bell, open, blown where it is blown
    sx, sy, sz = P[SKT], P[SKT + 1], P[SKT + 2]; q = (x - px) * sx + (y - py) * sy + (z - pz) * sz; q1 = clamp(q, -.02, .56); X, Y, Z = x - px - sx * q1, y - py - sy * q1, z - pz - sz * q1; e1 = 1 - sx * sx; ax, ay, az = e1, -sx * sy, -sx * sz; n = ln(ax, ay, az) + 1e-9; ax /= n; ay /= n; az /= n; bx, by, bz = sy * az - sz * ay, sz * ax - sx * az, sx * ay - sy * ax
    u, v = X * ax + Y * ay + Z * az, X * bx + Y * by + Z * bz; w = X * sx + Y * sy + Z * sz; an = math.atan2(u, v); k = clamp(q1 / .5, 0., 1.2); fo = ss(.0, .30, q1) * (.012 * math.sin(an * 9 + 1.1 * math.sin(q1 * 6) + P[SKT + 4]) + .010 * math.sin(an * 4 + 1. + P[SKT + 4] * .7) + .004 * math.sin(an * 21 + q1 * 5)) * (1 + k)
    r = math.sqrt(u * u + (v * 1.16) ** 2 + w * w) - (.246 + P[SKT + 3] * k ** 1.5) - fo; hem = q - .50 - .028 * math.sin(an * 2 + 1.3 + P[SKT + 4]) - .012 * math.sin(an * 5 + P[SKT + 4]); t = smax(r * .76, hem, .012); inn = max((r + .016) * .76, .12 - q); lin = -inn > t; t = max(t, -inn)
    if t < d + .05: mm = LINING if lin and t < d else m; d = smin(d, t, .05); m = mm
    q = min(sleeve_(x, y, z, P, SHR, ELR, WRR), sleeve_(x, y, z, P, SHL, ELL, WRL))
    if q < d: m = SMOCK
    d = smin(d, q, .035)
    # legs, and soft thick boots
    for k_ in range(2):
        o = LEG + 12 * k_; t = cap(x, y, z, P[o], P[o + 1], P[o + 2], P[o + 3], P[o + 4], P[o + 5], .098, .080); t = smin(t, cap(x, y, z, P[o + 3], P[o + 4], P[o + 5], P[o + 6], P[o + 7], P[o + 8], .080, .072), .05)
        if t < d: d = t; m = TROU
        gx, gy, gz = P[o + 6] - P[o + 3], P[o + 7] - P[o + 4], P[o + 8] - P[o + 5]; n = ln(gx, gy, gz); gx /= n; gy /= n; gz /= n; t = cap(x, y, z, P[o + 6] - gx * .13, P[o + 7] - gy * .13, P[o + 8] - gz * .13, P[o + 6] + gx * .01, P[o + 7] + gy * .01, P[o + 8] + gz * .01, .079, .070); t = smin(t, cap(x, y, z, P[o + 6] + gx * .035, P[o + 7] + gy * .035, P[o + 8] + gz * .035, P[o + 9], P[o + 10], P[o + 11], .058, .054), .035)
        if t < d: d = t; m = BOOTM
    # the scarf: two soft turns round the neck; its long end is a body of its own
    hx, hy, hz = x - P[HED], y - P[HED + 1], z - P[HED + 2]; sx, sy, sz = P[HED] * .62 + cx * .38, P[HED + 1] * .62 + (cy + .035) * .38, P[HED + 2] - .200; nx, ny, nz = x - sx, y - sy, z - sz
    if math.hypot(nx, ny) < .30 and abs(nz) < .20:
        t = 1e9; an = math.atan2(nx, ny)
        for k_ in range(2):
            R = .104 + .024 * k_; c = .030 - .054 * k_ + (.014 - .020 * k_) * math.sin(an + 2.1 * k_ + .6) - (.020 + .008 * k_) * math.cos(an); a, e = math.hypot(nx, ny * 1.03) - R, nz - c; th = math.atan2(e, a); wr = abs(math.sin(th * 1.5 + an * (1.5 - k_) + k_ * 1.3)); s = .041 + .0085 * wr + .0050 * math.sin(an * 5 + k_ * 2.4) * math.sin(th + .7 * k_); t = smin(t, math.hypot(a * .94, e) - s, .005)
        t *= .80
        if t < d: d = t; m = STRIPE if abs(nz + .046 + .028 * math.cos(an) - .006 * math.sin(an + 2.7)) < .008 else SCARF
    # a belt of cord
    q = (x - px) * ux + (y - py) * uy + (z - pz) * uz; X, Y, Z = x - px - ux * q, y - py - uy * q, z - pz - uz * q; e = max(abs(ln(X * .98, (Y - .012) * 1.16, Z) - .262) - .010, abs(q - .055) - .011)
    if e < d: d = e; m = BELT
    a = hx * P[HX] + hy * P[HX + 1] + hz * P[HX + 2]; f = hx * P[HF] + hy * P[HF + 1] + hz * P[HF + 2]; u = hx * P[HU] + hy * P[HU + 1] + hz * P[HU + 2]; q = ln(a, f, u) - .235
    if q > .05: d = min(d, q)
    else:
        q, mm = head_sd(a, f, u, P); q *= .85
        if q < d: d = q; m = mm
    for k_ in range(2):
        e, w_, o = (ELR, WRR, HNR) if k_ == 0 else (ELL, WRL, HNL); q = cap(x, y, z, P[e], P[e + 1], P[e + 2], P[w_], P[w_ + 1], P[w_ + 2], .045, .031)
        if q < d: d = q; m = FORE
        q = ln(x - P[w_], y - P[w_ + 1], z - P[w_ + 2]) - .235
        if q > .03: d = min(d, q) if q < d else d; continue
        q, mm = hand(x, y, z, P[o:o + HN.N])
        if q < d: d = q; m = (HR0 if k_ == 0 else HL0) + mm
    return d * .92, m
@njit(fastmath=True)
def float_ph(X_, Y_, Z_, m, P):
    x = P[RR] * X_ + P[RR + 1] * Y_ + P[RR + 2] * Z_; y = P[RR + 3] * X_ + P[RR + 4] * Y_ + P[RR + 5] * Z_; z = P[RR + 6] * X_ + P[RR + 7] * Y_ + P[RR + 8] * Z_
    if m == SMOCK or m == LINING:
        q = (x - P[PEL]) * P[SKT] + (y - P[PEL + 1]) * P[SKT + 1] + (z - P[PEL + 2]) * P[SKT + 2]
        if q > .0: return (P[PEL + 2] - q) * 185
        return keeper_ph(x, y, z, SMOCK, P)
    if m == TROU or m == BOOTM:
        o = LEG if (x - P[LEG + 3]) ** 2 + (y - P[LEG + 4]) ** 2 + (z - P[LEG + 5]) ** 2 < (x - P[LEG + 15]) ** 2 + (y - P[LEG + 16]) ** 2 + (z - P[LEG + 17]) ** 2 else LEG + 12; gx, gy, gz = P[o + 6] - P[o + 3], P[o + 7] - P[o + 4], P[o + 8] - P[o + 5]; n = ln(gx, gy, gz); return ((x - P[o + 3]) * gx + (y - P[o + 4]) * gy + (z - P[o + 5]) * gz) / n * 170
    return keeper_ph(x, y, z, m, P)
tracer('float', 'float_sd', 'float_ph', globals())
# ------------------------------------------------------------------ the scarf: a ribbon of wool that keeps its length
FR = .950                                                                                                # from here to its end the scarf is a fringe
RW, RT = .066, .0085                                                                                      # half as wide, half as thick, metres of the world
@njit(fastmath=True)
def ribbon(x, y, z, P):
    """P[0]: how many points; then six numbers each, place and the way across -> distance, how far along 0..1, how far across -1..1"""
    n = int(P[0]); best = 1e9; bs = 0.; bu = 0.
    for i in range(n - 1):
        o = 1 + 6 * i; ux, uy, uz = P[o + 6] - P[o], P[o + 7] - P[o + 1], P[o + 8] - P[o + 2]; L2 = ux * ux + uy * uy + uz * uz + 1e-12; px, py, pz = x - P[o], y - P[o + 1], z - P[o + 2]; t = clamp((px * ux + py * uy + pz * uz) / L2, 0., 1.); ex, ey, ez = px - ux * t, py - uy * t, pz - uz * t; q = ln(ex, ey, ez) - RW * 1.25
        if q > best: continue
        if q > .10:
            if q < best: best = q
            continue
        wx, wy, wz = P[o + 3] * (1 - t) + P[o + 9] * t, P[o + 4] * (1 - t) + P[o + 10] * t, P[o + 5] * (1 - t) + P[o + 11] * t; w = ln(wx, wy, wz) + 1e-9; wx /= w; wy /= w; wz /= w; l = 1 / math.sqrt(L2); tx, ty, tz = ux * l, uy * l, uz * l; nx, ny, nz = ty * wz - tz * wy, tz * wx - tx * wz, tx * wy - ty * wx
        a, b, c = ex * wx + ey * wy + ez * wz, ex * nx + ey * ny + ez * nz, ex * tx + ey * ty + ez * tz; s = (i + t) / (n - 1); hw = RW * (.62 + .38 * ss(0., .12, s) + .22 * ss(.72, 1., s)); b += .0085 * math.sin(a / hw * 3.4 + s * 9.) * ss(0., .1, s); da, db = abs(a) - hw, abs(b) - RT; c = max(abs(c) - .0085, 0.); d = math.sqrt(max(da, 0.) ** 2 + max(db, 0.) ** 2 + c * c) + min(max(da, db), 0.) - .003     # the pieces overlap a little, or a gap opens on the outside of every bend
        if s > FR:                                                                                        # its end is a fringe: seven strands
            f = a / hw * 3.5 + .5; f = (f - math.floor(f) - .5) * hw / 3.5; d = max(d, math.hypot(f, max(abs(b) - .004, 0.)) - .0058 - .012 * ss(FR + .012, FR, s))
        if d < best: best = d; bs = s; bu = a / hw
    return best * .8, bs, bu
@njit(fastmath=True)
def ribbon_sd(x, y, z, P):
    d, s, u = ribbon(x, y, z, P); return d, STRIPE if abs(s - .895) < .008 or abs(s - .925) < .008 else SCARF
@njit(fastmath=True)
def ribbon_ph(x, y, z, m, P): d, s, u = ribbon(x, y, z, P); return u * 7.5 + .5 * math.sin(s * 21.)
tracer('ribbon', 'ribbon_sd', 'ribbon_ph', globals())
def scarf(root, t, ex=(1., 0, 0), ez=(0, 0, 1.), length=1.5, n=26, start=90., curl=(40., -70.), wave=(24., 1.25, .11), depth=(16., .9, .07), twist=(20., 90., .06), phase=0.):
    """the long end, from root on, in the plane of ex (right on the page) and ez (up). start: which way it leaves, degrees from ex toward ez; curl: how much it bends, first half and second half;
    wave: a slow wave that runs along it (degrees, waves in its length, waves a second), depth: the same toward us and away; twist: how it turns about itself (degrees to begin with, over its length, turns a second)"""
    ex, ez = unit(ex), unit(ez); ey = np.cross(ez, ex); s = np.linspace(0, 1, n); g = np.minimum(s / .18, 1.) ** 1.; a = np.radians(start + curl[0] * np.minimum(s, .5) * 2 + curl[1] * np.maximum(s - .5, 0) * 2 + wave[0] * g * np.sin(2 * np.pi * (wave[1] * s - wave[2] * t + phase))); b = np.radians(depth[0] * g * np.sin(2 * np.pi * (depth[1] * s - depth[2] * t + phase * 1.7 + .3)))
    T = (np.cos(a)[:, None] * ex + np.sin(a)[:, None] * ez) * np.cos(b)[:, None] + np.sin(b)[:, None] * ey; p = np.asarray(root, float) + np.vstack([np.zeros(3), np.cumsum((T[1:] + T[:-1]) / 2, 0)]) * length / (n - 1); N = -np.sin(a)[:, None] * ex + np.cos(a)[:, None] * ez; q = np.radians(twist[0] + twist[1] * s ** 1.3) + .5 * np.sin(2 * np.pi * (twist[2] * t - .8 * s + phase)); W = N * np.cos(q)[:, None] + ey * np.sin(q)[:, None]; W -= T * (W * T).sum(1, keepdims=True); W /= np.linalg.norm(W, axis=1, keepdims=True); return p, W
def put_scarf(G, cam, S, base=0, owner=20):
    p, w = S; o = p[0]; P = np.concatenate([[len(p)], np.hstack([p - o, w]).ravel()]); G.add(trace_ribbon, cam, P, tuple((p - o).min(0) - RW * 1.3), tuple((p - o).max(0) + RW * 1.3), o, 0., 1., base, owner); k = max(1, (len(p) - 1) // 7); return [[*p[i], *p[min(i + k, len(p) - 1)], .034, .034, owner] for i in range(0, len(p) - 1, k)]
# ------------------------------------------------------------------ a lamp as a free body
def put_lamp(G, cam, at, B, base, owner=60, hood=0.):
    R = B.T; p = np.array([(a, b, d) for a in (-.10, .10) for b in (-.115, .10) for d in (-.10, .25)]) @ R; return G.add(RM.trace_lamp, cam, np.r_[hood, R.ravel()], tuple(p.min(0) - .004), tuple(p.max(0) + .004), at, 0., 1., base, owner)
RAMPS = {**KP.RAMPS, TROU: ([0, 0, 1, 2], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14, 15]), BOOTM: ([0, 0, 1, 8], [0, 0, 1, 2, 14], [0, 0, 1, 14, 15]), LINING: ([0, 0, 1], [0, 0, 1, 2], [0, 0, 1, 14])}
