"""The lamp room. Metres: the wall is y = 0 and we stand on its -y side, x to the right, z up from the floor.

A rack of three iron rails with four hooks to a rail, and at the right end, by itself, one big hook on an arm that stands out from the wall, with nothing near it. Every line engraved on the wall runs round the place
where THEIR lamp hangs: when it is there the wall is a glow, and when it is not the wall is a target. The arm is long so that a light held near the hook throws a big shadow of it."""
from glim import *
jitdir(SAGA / 'burin.py', SHIFT / 'common/props.py', HERE / 'glim.py', __file__)
from props import handlamp
ROWS, COLS, DX, DZ, X0, Z0 = 3, 4, .400, .480, -1.300, .900                                              # lamp (0, 0) is the lowest on the left; its glass is at X0, Z0
YL = -.105                                                                                               # how far from the wall a lamp hangs
UP = .3235                                                                                               # from the middle of a lamp's glass up to its rail
ARM = .260                                                                                               # theirs hangs further out
LONE = np.array([.820, -ARM, 1.315])                                                                     # the glass of theirs
HR, HT, SHANK = .062, .0125, .085                                                                        # their hook: how wide it curls, how thick it is, how long its neck
BOW = LONE + (0, 0, .220 + HR); PIV = BOW + (0, 0, HR + SHANK + .022)                                    # the middle of the curl; the pin it swings on
TOP = .880                                                                                               # of the counter
def at_hook(k): return np.array([X0 + DX * (k % COLS), YL, Z0 + DZ * (k // COLS)])
NLAMP = ROWS * COLS
WALL, IRON_, COUNTER, PLATE_, LHOOK = 0, 1, 2, 3, 4                                                       # materials 0..
LI, LG, TI, TG = 5, 6, 7, 8                                                                              # a lamp's iron and glass; the same of theirs
LINES = 92.6                                                                                             # engraved lines to a metre of wall
@njit(**J)
def jhook(x, z, r, stem, t):
    """a hook seen flat: a stem, half a circle, a tip that turns up. Its lowest inside point is the origin of x; the stem is at -r"""
    a = math.hypot(x + r, max(abs(z - r - stem * .5) - stem * .5, 0.)); b = abs(math.hypot(x, z - r) - r) if z < r else 1e9; c = math.hypot(x - r, max(abs(z - r - .010) - .010, 0.)); return min(a, min(b, c)) - t
@njit(fastmath=True)
def set_sd(x, y, z, P):
    d = -y; m = WALL
    if d < .22:
        # three rails, and a hook under each place
        r = clamp(math.floor((z - Z0 - UP) / DZ + .5), 0., ROWS - 1.); zr = Z0 + UP + DZ * r; xm = X0 + DX * (COLS - 1) * .5; q = box(x - xm + .02, y + .040, z - zr, DX * (COLS - 1) * .5 + .16, .012, .020, .004)
        for s in (-1., 1.): q = min(q, cyl(x - xm + .02 - s * (DX * (COLS - 1) * .5 + .10), z - zr, y + .02, .014, .03, .004))
        c = clamp(math.floor((x - X0) / DX + .5), 0., COLS - 1.); u = x - X0 - DX * c; v = z - (zr - .098); k = jhook(u, v, .028, .060, 0.); q = min(q, math.hypot(k, y - YL) - .0072); q = min(q, cap(x, y, z, X0 + DX * c - .028, -.04, zr, X0 + DX * c - .028, YL, zr - .010, .0085, .0072))
        if q < d: d = q; m = IRON_
        # the plate of theirs; the arm and the hook are hook_sd
        u, w = x - LONE[0], z - PIV[2]; q = box(u, y + .006, w + .030, .042, .010, .085, .004)
        for s in (-1., 1.): q = min(q, cyl(u, w + .030 - s * .064, y + .016, .009, .008, .003))
        if q < d and P[2] > .5: d = q; m = LHOOK
    # the counter the keeper stands behind
    h = P[3] * .5 - .015; q = box(x - 2.02, y + 1.02, z - h, 1.02, .20, h, .012); q = min(q, box(x - 2.02, y + 1.02, z - P[3] + .020, 1.06, .235, .020, .008))
    if q < d: d = q; m = COUNTER
    return d, m
@njit(fastmath=True)
def set_ph(x, y, z, m, P):
    if m == WALL: return math.hypot(x - P[0], z - P[1]) * LINES                                        # rings, about a point we choose
    if m == COUNTER: return x * 92.6 if abs(z - P[3] + .020) < .0195 and z < P[3] - .001 else (z + .0 * x) * 92.6
    return (z + x * .6) * 260
tracer('set', 'set_sd', 'set_ph', globals())
@njit(fastmath=True)
def hook_sd(x, y, z, P):
    """origin on the pin. P[0]: how far it has swung, radians, its foot to the right. A neck, a curl that goes round by the left, a tip that leans out"""
    d = cap(x, y, z, 0., .0, 0., 0., ARM, 0., .0135, .0165); d = min(d, cap(x, y, z, 0., .02, -.012, 0., ARM, -.095, .0075, .009)); d = min(d, cyl(x, z, y + .004, .019, .012, .004)); c, q = math.cos(P[0]), math.sin(P[0]); u, w = x * c + z * q, -x * q + z * c
    d = min(d, math.hypot(math.hypot(u, w) - .023, y + .006) - .0085); w += HR + SHANK + .022; d = min(d, cap(u, y + .004, w, 0., 0., HR + SHANK, 0., 0., HR, .0095, HT)); r = math.hypot(u, w)
    if r < .13:
        a = math.atan2(-u, w); e = abs(r - HR) if a > 0 or w < 0 else 1e9
        d = min(d, math.hypot(e, y + .004) - HT - .0035 * ss(-.2, -1., w / HR)); d = min(d, cap(u, y + .004, w, HR, 0., .0, HR * 1.20, 0., HR * .50, HT * .95, HT * .55))
    return d * .9, LHOOK
@njit(fastmath=True)
def hook_ph(x, y, z, m, P): return (z + x * .5) * 300
tracer('hook', 'hook_sd', 'hook_ph', globals())
def put_hook(G, cam, swing=0.): return G.add(trace_hook, cam, np.array([swing]), (-.13, -.03, -.33), (.13, ARM, .05), PIV, owner=-5)
def hook_caps(swing=0., o=-5):
    """their hook and its arm, as the shadow they throw"""
    c, q = math.cos(swing), math.sin(swing); D = HR + SHANK + .022; h = lambda u, w: PIV + np.array([u * c - (w - D) * q, 0., u * q + (w - D) * c]); p = [h(0, HR + SHANK), h(0, HR)] + [h(-HR * math.sin(a), HR * math.cos(a)) for a in np.linspace(0, math.pi * 1.5, 13)[1:]] + [h(HR * 1.20, HR * .50)]
    r = [.0095] + [HT + .001] * 12 + [HT * .95, HT * .55]; e = [PIV + .023 * np.array([math.cos(a), 0, math.sin(a)]) for a in np.linspace(0, 2 * math.pi, 9)]
    return [[*u, *v, r0, r1, o] for u, v, r0, r1 in zip(p, p[1:], r, r[1:])] + [[*u, *v, .0085, .0085, o] for u, v in zip(e, e[1:])] + [[*PIV, PIV[0], 0., PIV[2], .0045, .0055, o]]                                                              # (the arm's shadow is thinner than the arm: it must not be what one sees)
@njit(fastmath=True)
def lamp_sd(x, y, z, P):
    b = ln(x - P[7] * .07, y - P[8] * .07, z - P[9] * .07) - .20
    if b > .1: return b, 0
    d, m = handlamp(x * P[1] + y * P[2] + z * P[3], x * P[4] + y * P[5] + z * P[6], x * P[7] + y * P[8] + z * P[9], P[0]); return d * .9, m
@njit(fastmath=True)
def lamp_ph(x, y, z, m, P): a, b, c = x * P[1] + y * P[2] + z * P[3], x * P[4] + y * P[5] + z * P[6], x * P[7] + y * P[8] + z * P[9]; return math.atan2(a, -b) * 14 if abs(c) < .09 else c * 210
tracer('lamp', 'lamp_sd', 'lamp_ph', globals())
def put_lamp(G, cam, at, yaw=1.1, hood=0., theirs=False, owner=60, axis=None):
    """axis: which way its top points, in the world, if it is not hanging straight"""
    lo, hi, R = (-.10, -.11, -.10), (.10, .10, .25), np.eye(3)
    if axis is not None:
        c, q = math.cos(yaw), math.sin(yaw); Z = np.array([axis[0] * c + axis[1] * q, -axis[0] * q + axis[1] * c, axis[2]], float); Z /= np.linalg.norm(Z); X = np.array([1., 0, 0]) - Z * Z[0]; X /= np.linalg.norm(X); R = np.array([X, np.cross(Z, X), Z])
        p = np.array([(a, b, d) for a in (-.10, .10) for b in (-.11, .10) for d in (-.10, .25)]) @ R; lo, hi = tuple(p.min(0) - .005), tuple(p.max(0) + .005)
    return G.add(trace_lamp, cam, np.r_[hood, R.ravel()], lo, hi, at, yaw, 1., TI if theirs else LI, owner)
WALLR = ([0, 1, 2, 3, 3, 3], [0, 1, 2, 3, 14, 14], [0, 1, 2, 3, 14, 15]); IRONR = ([0, 0, 1], [0, 0, 1, 8, 14], [0, 0, 1, 8, 15])
RAMPS = {WALL: WALLR, IRON_: IRONR, COUNTER: ([0, 0, 1], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14, 15]), PLATE_: IRONR, LHOOK: ([0, 0, 1], [0, 0, 1, 14, 14], [0, 1, 8, 15]), LI: ([0, 0], [0, 0, 1, 14], [0, 0, 1, 14]), LG: ([14, 14],), TI: ([0, 0], [0, 0, 1, 14], [0, 0, 1, 15]), TG: ([15, 15],)}
LIT = {LG: 1., TG: 1.}
PEOPLE = 1.1                                                                                             # how far in front of the wall they stand
SEEN = 3.50; MID = np.array([.285, 1.470])                                                               # how much of the wall is seen, and the middle of it
def wide():
    """the camera of L1 and of D8: the rack on the left half, then a bare stretch of wall with one hook on it, then the keeper's place"""
    e = np.array([MID[0], -6.0, MID[1]]); return Cam(e, e + (0, 1, 0), 36 * 6.0 / SEEN)
