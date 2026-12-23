"""The engine room of the Aurora Sunset, for anybody's shot. Metres. x aft (towards the opening, RIGHT of frame), y away from the usual camera, z up only by habit.

    A gangway (the ribs and hoops are left out on the camera's side, y < -1.6; its top is z = 0, 1.3 wide, along x) leads from the panel to the round opening: centre MOUTH = (3.0, 0, 1.45), radius 1.5, in the wall x = 3.0. Beyond it is the tunnel.
    The panel, a slab with a square of 5 x 5 warm lamps, stands at PANEL = (-1.75, .75, 1.35) and faces PFACE. Behind: the reactor's ribs, going round.

    cam()                                       the usual view: panel left, opening right.   cam(eye, look, mm)
    P = pack(ps, room(t, ...))                  people.pack; room() is what moves here
    im = shot(cam, ps, t, W, H, hist=[...], hits=[...])          one frame with people in it (people.pose dicts)
    hits: [(y, z, t0, strength), ...]           something went through the skin of light at (3, y, z) at t0: rings run outward from there
    on      0..25  how many lamps have gone from orange to cyan (O5).   spin   degrees the ribs have turned (None: slowly with t).   burn   0..1 the engine: A from the right
    LAMPS   the lights it uses: lights(t, burn). Its materials are 1..12, RAMP and OWN are here too.   scene, phase: import them if you trace yourself; skin(img, Z, cam, t, hits) draws the skin of light afterwards"""
from people import *
from burin import Cam, light
WALLM, RIB, DECK, SLAB, LAMPM, HOOP, RIM, TUN, COOL, PIPE, OBJ = range(1, 12)
MOUTH = np.array([3., 0, 1.45]); RM = 1.5; PANEL = np.array([-1.75, .75, 1.35]); PFACE = unit((.62, -.78, 0))
RAMP = {WALLM: [0, 0, 1, 2], RIB: [0, 0, 1, 2, 3], DECK: [0, 0, 1, 2, 3], SLAB: [0, 0, 1, 2], LAMPM: [1, 14, 15, 15], HOOP: [0, 1, 2, 3], RIM: [0, 1, 2, 3, 9], TUN: [0, 1, 2, 3], COOL: [1, 11, 12, 12], PIPE: [0, 0, 1, 2, 3], OBJ: [8, 9, 10]}
OWN = (DECK, SLAB, WALLM, LAMPM, TUN, COOL, RIB, HOOP)
DEAD = (.05, -.06, .36)
def room(t=0., spin=None, on=0, burn=0., obj=None, dead=None):
    """obj: (x, y, z, the way it points, three numbers) a spanner in the air. dead: (x, z, r) lamps of the panel that are broken: those within r metres of (x, z) from its middle. After G5 it is DEAD"""
    r = np.zeros(30); r[0] = math.radians(t * 7. if spin is None else spin); r[1] = on; r[2] = burn; r[3] = 1. if obj is not None else 0.
    if dead is not None: r[11:14] = dead
    if obj is not None: r[4:7] = obj[:3]; r[7:10] = unit(obj[3:6])
    return r
@njit(fastmath=True, cache=True)
def shell(x, y, z, P):
    d = 1e9; m = WALLM; zz = z - 1.45; r = math.hypot(y, zz); a = math.atan2(zz, y)
    # ribs that go round behind everything
    q = 4.3 - r
    d = q; b = (a + P[2]) * 18 / (2 * math.pi); b = (b - math.floor(b) - .5) * 2 * math.pi / 18 * r; e = max(abs(b) - .16, abs(r - 3.95) - .34, -1.6 - y) * .8
    if e < d: d = e; m = RIB
    for k in range(3):
        e = math.hypot(max(abs(x + 2.6 - 2.3 * k) - .10, 0.), max(abs(r - 3.42) - .13, 0.)) - .02; e = max(e, -1.6 - y)
        if e < d: d = e; m = HOOP
    # the end walls: the right one has the opening
    e = 3.0 - x; hole = r - 1.5
    if e < .8: e = max(e, -hole)
    if e < d: d = e; m = WALLM
    e = math.hypot(max(abs(x - 3.0) - .10, 0.), max(abs(r - 1.60) - .10, 0.)) - .015
    if e < d: d = e; m = RIM; 
    if hole > -.02 and x < 2.98:                                                 # bolts of the ring
        c = a * 16 / (2 * math.pi); c = (c - math.floor(c) - .5) * 2 * math.pi / 16 * r; e = ln(max(abs(x - 2.86) - .02, 0.), c, r - 1.60) - .035
        if e < d: d = e; m = RIM
    e = x + 4.3
    if e < d: d = e; m = WALLM
    # the gangway
    g = x * 7; g = abs(g - math.floor(g) - .5); e = box(x - .35, y, z + .05, 2.75, .65, .05, .01) + .012 * clamp((.36 - g) * 9, 0., 1.) * (1. if z > -.02 else 0.)
    if e < d: d = e; m = DECK
    e = min(math.hypot(abs(y) - .66, z + .06) - .045, max(math.hypot((abs(x - .35) % 1.1) - .55, z + 1.6 ) - 9., 9.)); e = max(e, abs(x - .35) - 2.75)
    if e < d: d = e; m = PIPE
    # the panel
    X, Y, Z = (x + 1.75) * .78 + (y - .75) * .62, -(x + 1.75) * .62 + (y - .75) * .78, z - 1.35
    e = ln(X, Y, Z) - 1.7
    if e < d:
        if e > .3: d = e
        else:
            e = min(box(X, Y, Z, .62, .10, .60, .03), box(X, Y + .10, Z + .80, .62, .24, .05, .02), box(X, Y + .05, Z + 1.0, .30, .16, .40, .02))
            if e < d: d = e; m = SLAB
            i, j = clamp(math.floor(X / .19 + 2.5), 0., 4.), clamp(math.floor(Z / .19 + 2.5), 0., 4.); e = box(X - (i - 2) * .19, Y + .10, Z - (j - 2) * .19, .064, .022, .064, .012)
            if e < d: d = e; m = SLAB if math.hypot((i - 2) * .19 - P[13], (j - 2) * .19 - P[14]) < P[15] else COOL if (4 - j) * 5 + i < P[3] else LAMPM
    if P[5] > .5:
        k = 1.75; X, Y, Z = (x - P[6]) / k, (y - P[7]) / k, (z - P[8]) / k; e = (ln(X, Y, Z) - .30) * k
        if e < d:
            if e > .1: d = e
            else:
                ux, uy, uz = P[9], P[10], P[11]; n = math.hypot(ux, uz) + 1e-6; vx, vz = uz / n, -ux / n; wx, wy, wz = uy * vz, uz * vx - ux * vz, -uy * vx; A = X * ux + Y * uy + Z * uz; B = X * vx + Z * vz; w = X * wx + Y * wy + Z * wz                  # a spanner, flat, its open jaw at +A
                e = box(A, B, w, .150, .0125, .0075, .004); e = min(e, max(math.hypot(A - .165, B) - .052, abs(w) - .012, -box(A - .205, B, w, .050, .021, .1, .004)), max(math.hypot(A + .165, B) - .036, abs(w) - .012, .019 - math.hypot(A + .165, B))) * k
                if e < d: d = e; m = OBJ
    return d * .92, m
@njit(fastmath=True)
def scene(x, y, z, P):
    if x > 3.12: d = 1.45 if False else (4. if x > 7 else max(1.5 - math.hypot(y, z - 1.45), .05) if x < 3.2 else 3.); m = 0; r = math.hypot(math.hypot(y, z - 1.45) - 1.75, x - 3.) - .25; d = max(r, .05)
    else: d, m = shell(x, y, z, P)
    q, mm = people(x, y, z, P)
    if q < d: d = q; m = mm
    return d, m
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    if m >= 32: return people_phase(x, y, z, m, P)
    r = math.hypot(y, z - 1.45); a = math.atan2(z - 1.45, y)
    if m == WALLM and abs(nx) > .7: return r * 34
    if m == RIB or m == WALLM: return x * 26
    if m == HOOP: return a * 120
    if m == RIM: return a * 60
    if m == DECK: return y * 60
    return z * 90 + x * 20
def lights(t=0., burn=0., panel=1., tunnel=1., off=.95, back=2.2, bx=.5):
    """off: how far in front of the panel its light stands (less when somebody is close to it: then it is an edge on them and not a flood)"""
    c = PANEL + PFACE * off; L = [light(1, tuple(c), 1.7 * panel, 15, 1.35), light(1, (4.6, -.6, 2.1), (1.5 + 4 * burn) * tunnel, 10 if burn > .05 else 3, 3.0), light(1, (-.4, -2.4, 4.2), .55, -1, 3., skip=-2), light(1, (bx, 2.3, 2.6), back, -1, 2.2, skip=-2)]
    return L
def cam(eye=(-.95, -3.75, 1.45), look=(.42, .4, 1.22), mm=25, roll=0): return Cam(eye, look, mm, roll)
@njit(parallel=True, fastmath=True)
def _tun(M, T, F, K, C, t, burn):
    """what is seen through the opening, by direction: rings about the axis of the ship, going by"""
    H, W = M.shape
    for j in prange(H):
        for i in range(W):
            if M[j, i] >= 0: continue
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            M[j, i] = TUN; r = math.hypot(dy, dz) / max(dx, .02 * abs(dy) + 1e-4); a = math.atan2(dz, dy); u = 9. / max(r, .02) + t * 2.2; w = u * .22; f = w - math.floor(w); b = .20 + .42 * f ** 2.5 + .10 * math.sin(a * 5 + math.floor(w) * 2.4); b *= clamp(r * 1.8, .1, 1.)
            T[j, i] = clamp(b * (1 + .8 * burn), 0., .98); F[j, i] = a * 90 ; K[j, i] = -1
@njit(parallel=True, fastmath=True)
def _skin(img, Z, C, t, hits, lin, W0):
    H, W = Z.shape
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n
            if abs(dx) < 1e-5: continue
            s = (3.0 - C[0]) / dx
            if s <= 0 or s > Z[j, i]: continue
            y, z = C[1] + dy * s, C[2] + dz * s; r = math.hypot(y, z - 1.45)
            if r > 1.5: continue
            px = s / (C[12] * W) / max(abs(dx), .15); a = 0.; hot = 0.
            q = r * 5.5 - t * .25; q = abs(q - math.floor(q) - .5) / 5.5; at = math.sin(3 * math.atan2(z - 1.45, y) + t * .7 + 4 * r); a = clamp((.0030 - q) / px + .5, 0., 1.) * clamp(at * 1.4 - .35, 0., 1.) * .8          # at rest: broken thin rings
            e = 1.5 - r; a = max(a, clamp((.018 - e) / px + .5, 0., 1.) * .9)
            for h in range(hits.shape[0]):
                u = t - hits[h, 2]; st = hits[h, 3]
                if u < 0 or u > 3: continue
                Y, Zz = y - hits[h, 0], z - hits[h, 1]; g = math.hypot(Y, Zz); an = math.atan2(Zz, Y); sd = hits[h, 2] * 37.; g *= 1 + .06 * math.sin(2 * an + sd) + .025 * math.sin(3 * an + 2 * sd); br = clamp(.62 + .75 * math.sin(an + sd) + .35 * math.sin(4 * an + 3 * sd), 0., 1.)        # never a target: it is bent, and part of every ring is missing
                for k in range(int(1 + 3.5 * st)):
                    R = 1.25 * (u - .16 * k * (1 + .25 * k))
                    if R <= .10: continue
                    w = .040 * min(st, 1.3) * math.exp(-u * .9) * (1 - .22 * k) * br - .001; b = clamp((w - abs(g - R)) / px + .5, 0., 1.)
                    if b > a: a = b
                    if b > .4 and w > .014 and abs(g - R) < w * .45: hot = max(hot, b)
            if a <= 0: continue
            for c in range(3): img[j, i, c] = img[j, i, c] * (1 - a) + a * (lin[12, c] if r + .25 * math.sin(t + 5 * z) > .75 or hot > 0 else lin[11, c]); img[j, i, c] = img[j, i, c] * (1 - hot) + hot * lin[10, c]
def skin(img, Z, cam, t, hits=()): _skin(img, Z, cam.row(), t, np.array(list(hits) or [(0, 0, 1e9, 0)], float), burin.LIN, 0)
def shot(cam, ps, t, W, H, hist=None, hits=(), ss=2, L=None, burn=0., over=None, extra=None, sc=None, ph=None, tail=None, mine=None, own=(), key=(-.75, -.5, .2), dim=1., rims=(((-.85, .25, -.25), .97, 15, .55), ((.80, .5, -.35), .97, 9, .5)), **rm):
    """sc, ph: a scene and phase of yours that call these ones and add something; tail: numbers put behind the people in P for them; mine, own: ramps for what they add. dim: 0..1 the lamps of the panel.
    extra(M, T, F, K, Z, cam): something of yours into the passes"""
    P = pack(ps, room(t, burn=burn, **rm)); P = P if tail is None else np.concatenate([P, tail]); L = lights(t, burn) if L is None else L
    def sky(M, T, F, K, Z, c):
        T[M == LAMPM] = dim * (.80 + .1 * math.sin(t * 2)); T[M == COOL] = .85
        if extra: extra(M, T, F, K, Z, c)
        _tun(M, T, F, K, c.row(), t, burn)
    def ov(img, Z, c):
        skin(img, Z, c, t, hits)
        if over: over(img, Z, c)
    return picture(sc or scene, ph or phase, cam, P, L, list(zip(ps, hist or [None] * len(ps))), {**RAMP, **(mine or {})}, W, H, ss=ss, t=t, far=30., amb=.07, own=OWN + tuple(own), sky=sky, over=ov, key=key, rims=rims)
if __name__ == '__main__':
    import cv2, time
    a = pose('alison', (-1.0, 0, 0), frame((1, -.55, 0)), look=(.8, 0, 1.6), gripr=.6, gripl=.6); b = pose('navigator', (.75, .05, 0), frame((-1, -.6, 0)), look=(-1, 0, 1.6), gripr=.6, gripl=.6, act={})
    for i in range(2): t0 = time.time(); im = shot(cam(), [a, b], 1.2, 1280, 720, hits=[(0, 1.3, .7, 1.)]); print(time.time() - t0)
    cv2.imwrite(str(ROOT / 'out/alison/wip/engine.png'), im[..., ::-1])
