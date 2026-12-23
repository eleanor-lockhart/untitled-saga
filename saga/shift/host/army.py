"""The army: one soldier, rows of them, and ranks to the horizon. All the same, dead level. A blank bone-white helmet with nothing on it, a long black coat, one white lamp at the chest.

    import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / 'host')); import army

A FEW OF THEM (P3: seven, walking in step), as a layer: .img linear, .M, .Z, .ss, like cast.person's; compose with cast.over or army.over, burin.down last
    Q = [army.one(at=(x, y, 0), yaw=90, step=s, lamp=1., turn=0.) for ...]
    L = army.layer(cam, W, H, Q, lights=[burin.light(...)], ramps=army.NIGHT)      lights: whatever else shines on them (may be empty: then they are lit by their own lamps alone, from below)
    army.lamps(Q) -> their lamps as points of the world, for your own lights and glows
one(...)
    yaw 0 faces +y, turning to its left with + (90 walks to -x, -90 to +x)         turn=, nod=: the head, degrees, to its left +, up +. The blank front is flatter and longer than the back, so a turn can be seen
    step= in whole strides: 0 .. 1 is a left step and a right one, and one stride carries it STRIDE = 1.30 m, so for a walk at v m/s: step = v * t / army.STRIDE and at += v * t. All with the same step are in step. The lamp does not bob.
    walk=1. how much it is walking, 0 stands (ease it down to stop them)            lamp=1. how brightly its lamp burns, 0 out
IN YOUR OWN SCENE (inside numba, no cache=True on what calls it)
    d, m = army.soldier(x, y, z, Q[k])       m: HELM COAT GLOVE IRON GLASS BOOT = 0..5       f = army.soldier_phase(x, y, z, nx, ny, nz, m, Q[k])
    v = army.by_lamp(x, y, z, nx, ny, nz, m, Q[k])      how much of its own lamp falls on it there (add it to your tone; no shadow to work out)
    d, m, k = army.row(x, y, z, QQ)          the nearest of several, QQ = np.array(Q)
RANKS WITHOUT END (repeating space: a thousand cost what one costs)
    G = army.grid(sx=1.05, sy=1.9, y0=1.6, gap=0, n=40, rows=200, yaw=180)         columns sx apart, ranks sy apart from y0 on; gap: how many columns are left out on each side of x = 0 (0: a column stands on x = 0; .5: columns at +-sx/2)
    L = army.ranks_layer(cam, W, H, G, lights, lamp=1., ...)                       lamp: all of them
A soldier is 1.80 m to the top of the helmet, .58 wide at the elbows, the lamp's middle at LAMP = (0, .30, 1.245) in front of it."""
import sys, math, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from hkit import *
HELM, COAT, GLOVE, IRON, GLASS, BOOT = range(6)
STRIDE, LAMP, NQ = 1.30, (0., .30, 1.245), 16
MEMORY = {HELM: [0, 1, 8, 9, 10, 10], COAT: [0, 0, 0, 1, 8], GLOVE: [0, 0, 1, 8], IRON: [0, 0, 1, 8], GLASS: [0, 1, 10, 10], BOOT: [0, 0, 1]}
NIGHT = {HELM: [0, 1, 8, 9, 10, 10], COAT: [0, 0, 1, 2, 8], GLOVE: [0, 0, 1, 8], IRON: [0, 0, 1, 8], GLASS: [0, 1, 10, 10], BOOT: [0, 0, 1]}
def one(at=(0, 0, 0), yaw=180., step=0., walk=1., lamp=1., turn=0., nod=0., scale=1.):
    a = math.radians(yaw - 180); t, q = math.radians(turn), math.radians(nod); return np.array([*np.asarray(at, float), math.cos(a), math.sin(a), 2 * math.pi * step, walk, lamp, math.cos(t), math.sin(t), math.cos(q), math.sin(q), scale, 0, 0, 0], float)
def lamps(Q): return np.array([[q[0] + q[12] * LAMP[1] * q[4], q[1] - q[12] * LAMP[1] * q[3], q[2] + q[12] * LAMP[2]] for q in Q])
@njit(fastmath=True)
def _body(x, y, z, Q):
    """one of them at the origin: faces -y, x its left, z up"""
    r = math.hypot(x, y * .9); far = max(r - .42, z - 1.86)
    if far > .25: return far, COAT
    w = Q[6]; s, c = math.sin(Q[5]), math.cos(Q[5]); d = 1e9; m = COAT
    # ---- the coat: narrower and straighter than his. The legs push it out where they go
    a = math.atan2(x, -y); k = clamp((1.05 - z) / .8, 0., 1.); f = .013 * math.sin(a * 6 + .6) * k
    t = cap(x, y, z, 0., .015, 1.38, 0., .03, .30, .150, .235) + f; t = smin(t, ell(x, y - .01, z - 1.430, .222, .124, .112), .09)
    if z < 1.1:
        for q in range(2):
            g = -1. if q == 0 else 1.; ph = g * s; lift = max(g * c, 0.) * w; fy = -.255 * ph * w; fz = .075 + .085 * lift * w; hx = g * .085
            t = smin(t, cap(x, y, z, hx, .01, .86, hx, fy * .80, max(fz + .20, .30), .10, .115), .07)
            b = cap(x, y, z, hx, fy + .03, fz + .02, hx, fy - .145, fz - .010 + .030 * lift, .058, .047); b = max(b, -(z - .010)); b = min(b, cap(x, y, z, hx, fy + .02, fz, hx, fy * .8, fz + .25, .055, .06))
            if b < d: d = b; m = BOOT
    hem = .185 + .020 * math.sin(a * 3 + s * w); t = smax(t, hem - z, .015)
    # ---- arms: both hands under the lamp
    ax = abs(x); e = cap(ax, y, z, .185, .005, 1.425, .240, -.020, 1.170, .074, .064); e = smin(e, cap(ax, y, z, .240, -.020, 1.170, .070, -.262, 1.145, .064, .050), .03); t = smin(t, e, .035) * .88
    if t < d: d = t; m = COAT
    if z > 1.35:                                                                                          # a collar up to the helmet
        t = cap(x, y, z, 0., .01, 1.46, 0., .005, 1.57, .092, .078)
        if t < d: d = t; m = COAT
    # ---- the helmet: an egg, flatter and longer in front
    hx, hy, hz = x, y - .005, z - 1.655; q = ln(hx, hy, hz) - .19
    if q < d:
        if q > .05: d = q
        else:
            a1, b1 = hx * Q[8] + hy * Q[9], -hx * Q[9] + hy * Q[8]; b2, c2 = b1 * Q[10] + hz * Q[11], -b1 * Q[11] + hz * Q[10]
            t = ell(a1, b2 - .022, c2 - .016, .112, .136, .134); t = smin(t, ell(a1, b2 + .046, c2 + .030, .087, .086, .138), .085); t = max(t, -(c2 + .165))
            if t < d: d = t; m = HELM
    # ---- the lamp, and what holds it
    lx, ly, lz = x, y + .30, z - 1.245; q = ln(lx, ly, lz) - .16
    if q < d:
        if q > .05: d = q
        else:
            t = cyl(lx, ly, lz, .041, .046, .012)
            if t < d: d = t; m = GLASS
            t = min(cyl(lx, ly, lz - .056, .052, .009, .004), cyl(lx, ly, lz + .058, .055, .012, .004)); t = min(t, cap(lx, ly, lz, 0., 0., .06, 0., 0., .082, .030, .012)); t = min(t, max(math.hypot(abs(lx) - .034, abs(ly) - .034) - .0045, abs(lz) - .055))
            if t < d: d = t; m = IRON
            g = abs(lx); t = cap(g, ly, lz, .066, .035, -.095, .020, -.010, -.088, .034, .026); t = smin(t, cap(g, ly, lz, .062, .0, -.080, .050, -.026, -.028, .017, .013), .018)
            if t < d: d = t; m = GLOVE
    return d, m
@njit(fastmath=True)
def _in(x, y, z, Q): x -= Q[0]; y -= Q[1]; z -= Q[2]; k = 1 / Q[12]; return (x * Q[3] + y * Q[4]) * k, (-x * Q[4] + y * Q[3]) * k, z * k
@njit(fastmath=True)
def soldier(x, y, z, Q): a, b, c = _in(x, y, z, Q); d, m = _body(a, b, c, Q); return d * Q[12], m
@njit(fastmath=True)
def _lines(x, y, z, nx, ny, nz, m, Q):
    if m == HELM: hx, hy = x * Q[8] + (y - .005) * Q[9], -x * Q[9] + (y - .005) * Q[8]; return (z + .22 * hy) * 120
    if m == COAT:
        ax = abs(x); q = cap(ax, y, z, .240, -.020, 1.170, .070, -.262, 1.145, .064, .050)
        if q < .03 and y < -.06: return (ax * .69 + y * .72) * 60
        return z * 60 + .5 * math.sin(math.atan2(x, -y) * 6)
    return z * 130 + x * 20
@njit(fastmath=True)
def soldier_phase(x, y, z, nx, ny, nz, m, Q): a, b, c = _in(x, y, z, Q); return _lines(a, b, c, nx, ny, nz, m, Q)
@njit(fastmath=True)
def _glow(x, y, z, nx, ny, nz, m, lev):
    """its own lamp on it. The hands shade what is below them"""
    if m == GLASS: return lev
    lx, ly, lz = -x, -.30 - y, 1.262 - z; D = ln(lx, ly, lz) + 1e-9; v = max((nx * lx + ny * ly + nz * lz) / D * .92 + .08, 0.) / (1 + (D / .34) ** 2)
    if m == HELM: return lev * (.36 + .12 * clamp((1.80 - z) / .3, 0., 1.) + v * 2.6)                      # bone, all of it: brightest under the chin
    if z < 1.17: v *= .10 + .30 * clamp((z - .6) / .5, 0., 1.)
    return lev * v * 1.1
@njit(fastmath=True)
def by_lamp(x, y, z, nx, ny, nz, m, Q): a, b, c = _in(x, y, z, Q); return _glow(a, b, c, nx * Q[3] + ny * Q[4], -nx * Q[4] + ny * Q[3], nz, m, Q[7])
@njit(fastmath=True)
def row(x, y, z, QQ):
    d = 1e9; m = COAT; k = 0
    for q in range(QQ.shape[0]):
        b = ln(x - QQ[q, 0], y - QQ[q, 1], clamp(z - QQ[q, 2], .35, 1.5) - (z - QQ[q, 2])) - .55
        if b > d: continue
        t, mm = soldier(x, y, z, QQ[q])
        if t < d: d = t; m = mm; k = q
    return d, m, k
@njit(fastmath=True)
def _rs(x, y, z, P): d, m, k = row(x, y, z, P.reshape(-1, NQ)); return d, m
@njit(fastmath=True)
def _rp(x, y, z, nx, ny, nz, m, P): Q = P.reshape(-1, NQ); return soldier_phase(x, y, z, nx, ny, nz, m, Q[row(x, y, z, Q)[2]])
@njit(fastmath=True)
def _ro(x, y, z, nx, ny, nz, m, P): Q = P.reshape(-1, NQ); return by_lamp(x, y, z, nx, ny, nz, m, Q[row(x, y, z, Q)[2]])
def layer(cam, W, H, Q, lights=(), ramps=NIGHT, ss=2, amb=.06, pitch=6.5, levels=None, far=80., **kw):
    S = see(_rs, _rp, W, H, cam, np.array(Q, float).ravel(), lights, ss=ss, far=far, own=_ro, **kw); T = S.tone(levels, amb); L = S.cut(ramps, T, pitch); L.S = S; return L

# ------------------------------------------------------------------ ranks
def grid(sx=1.05, sy=1.9, y0=1.6, gap=0., n=40, rows=200, yaw=180., scale=1., stagger=0.): q = one(yaw=yaw, walk=0., scale=scale); return np.concatenate([q, [sx, sy, y0, gap, n, rows, stagger, 0]])
@njit(fastmath=True)
def _cell(x, y, G):
    """-> the place in the nearest cell, and how far it is to the next one"""
    sx, sy, y0, gap, n, rows = G[NQ], G[NQ + 1], G[NQ + 2], G[NQ + 3], G[NQ + 4], G[NQ + 5]; j = clamp(math.floor((y - y0) / sy + .5), 0., rows - 1); off = gap - math.floor(gap) + G[NQ + 6] * (j - 2 * math.floor(j * .5)); s = 1. if x >= 0 else -1.; i = clamp(math.floor(abs(x) / sx - off + .5), math.floor(gap), n)
    X = x - s * (i + off) * sx; Y = y - y0 - j * sy; return X, Y, i, j, s
@njit(fastmath=True)
def _gs(x, y, z, G):
    X, Y, i, j, s = _cell(x, y, G); d, m = soldier(X, Y, z, G[:NQ]); sx, sy = G[NQ], G[NQ + 1]; b = min(sx * .5 - abs(X), sy * .5 - abs(Y)); e = min(sx * .5 - .36 * G[12], sy * .5 - .42 * G[12])
    top = z - 1.86 * G[12]
    if top > .05: return max(top, min(d, max(b, 0.) + e)), m
    return min(d, max(b, 0.) + max(e, .03)), m
@njit(fastmath=True)
def _gp(x, y, z, nx, ny, nz, m, G): X, Y, i, j, s = _cell(x, y, G); return soldier_phase(X, Y, z, nx, ny, nz, m, G[:NQ])
@njit(fastmath=True)
def _go(x, y, z, nx, ny, nz, m, G): X, Y, i, j, s = _cell(x, y, G); return by_lamp(X, Y, z, nx, ny, nz, m, G[:NQ])
def ranks(cam, W, H, G, lights=(), ss=2, far=80., **kw): return see(_gs, _gp, W, H, cam, G, lights, ss=ss, far=far, own=_go, **kw)
def ranks_layer(cam, W, H, G, lights=(), lamp=1., ramps=NIGHT, amb=.05, pitch=6.5, levels=None, **kw): S = ranks(cam, W, H, G, lights, **kw); L = S.cut(ramps, S.tone(levels, amb, lamp), pitch); L.S = S; return L
if __name__ == '__main__':
    import time; W = int(sys.argv[1]) if len(sys.argv) > 1 else 640; H = W * 9 // 16; out = ROOT / 'out/shift/wip/host'; t = time.time(); ims = []; sunl = [light(0, (-.5, -.6, .55), .55, 10)]
    for cam, Q, lt in ((Cam((0, -6, 1.3), (0, 0, .95), 40), [one(at=(x, 0, 0), step=s, turn=tr, lamp=l, walk=w) for x, s, tr, l, w in ((-1.6, 0, 0, 1, 0), (-.6, .25, 0, 1, 1), (.5, .5, 45, 1, 1), (1.6, 0, 90, 0, 0))], sunl), (Cam((0, -8, 1.2), (0, 0, 1.0), 40), [one(at=((k - 3) * 1.15, 0, 0), yaw=-90, step=.12, turn=90 if k == 5 else 0) for k in range(7)], []), (Cam((.0, -2.2, 1.45), (0, 0, 1.45), 45), [one(walk=0)], [])):
        L = layer(cam, W, H, Q, lt); im = L.img.copy(); im[L.M < 0] = LIN[2]; ims.append(burin.down(im, L.ss)); print('%.1f s' % (time.time() - t))
    L = ranks_layer(Cam((0, -7, 2.4), (0, 4, 1.4), 28), W, H, grid(gap=1), far=120.); im = L.img.copy(); im[L.M < 0] = LIN[2]; ims.append(burin.down(im, L.ss)); print('%.1f s' % (time.time() - t))
    save(out / 'army.png', np.vstack(ims))
