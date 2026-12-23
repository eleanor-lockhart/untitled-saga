"""Soldiers whose hands can move: _body of saga/shift/host/army.py, copied; both hands go where the lamp goes.   q = man(at, yaw, reach=(0, 0, 0), turn=0, lamp=1.)   reach: how far the lamp is from its place at the chest, in the soldier's own axes: to its left, forward, up. turn: the lamp turned about the way he faces, degrees.
lamp=-1: he has let go of it (it stands somewhere else: lamp()). Then his two arms go their own ways, and his numbers are followed, from [20] on, by: the left hand's reach forward (negative) and up; for the right hand and for the left, how far it has opened and how far it has come to rest"""
import math
import army
from army import *
from army import _lines
from numba import njit
BIG = .102                                                                                                    # the globe of the lamp, metres
SOCK = 9                                                                                                      # the inside of the hole it leaves in him: black
def man(at, yaw=-90., reach=(0., 0., 0.), turn=0., lamp=1., scale=1., look=0., nod=0.):
    q = army.one(at, yaw, 0., 0., lamp, look, nod, scale); q[13], q[14], q[15] = reach[0], -reach[1], reach[2]; q[6] = math.radians(turn); return q                 # q[6] was the walk: these stand
@njit(fastmath=True)
def _ik(sx, sy, sz, wx, wy, wz, l1, l2):
    """shoulder and wrist -> the elbow, hanging down and out"""
    dx, dy, dz = wx - sx, wy - sy, wz - sz; L = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9; k = max(L / (l1 + l2) * 1.002, 1.); l1 *= k; l2 *= k; ux, uy, uz = dx / L, dy / L, dz / L; a = (l1 * l1 - l2 * l2 + L * L) / (2 * L); h = math.sqrt(max(l1 * l1 - a * a, 0.)); px, py, pz = .55, .12, -1.; q = px * ux + py * uy + pz * uz; px -= q * ux; py -= q * uy; pz -= q * uz; n = math.sqrt(px * px + py * py + pz * pz) + 1e-9
    return sx + ux * a + px / n * h, sy + uy * a + py / n * h, sz + uz * a + pz / n * h
@njit(fastmath=True)
def lamp(x, y, z, turn):
    """the lamp of `body` alone, where nobody holds it any more; its own middle at the origin"""
    c, s = math.cos(turn), math.sin(turn); u, v = x * c + z * s, -x * s + z * c; d = max(ln(u, y, v) - BIG, abs(v) - BIG * .80)
    t = min(cyl(u, y, v - BIG * .86, BIG * .66, .012, .004), cyl(u, y, v + BIG * .88, BIG * .70, .016, .004)); t = min(t, cap(u, y, v, 0., 0., BIG * .9, 0., 0., BIG * 1.3, .030, .012)); t = min(t, math.hypot(math.hypot(y, v) - BIG * 1.04, u) - .007)
    return (t, IRON) if t < d else (d, GLASS)
FINGERS = ((.036, .090, .088, 15.), (.012, .097, .098, 4.), (-.012, .091, .091, -9.), (-.034, .080, .074, -25.))              # index to little finger: its knuckle (aside, along), how long, which way it points when the hand is spread
@njit(fastmath=True)
def hand(x, y, z, hx, hy, hz, nx, ny, nz, spread, curl):
    """a right hand in its glove, the wrist at the origin. h: where the fingers point; n: where the palm looks. A left one: mirror x"""
    q = nx * hx + ny * hy + nz * hz; nx -= q * hx; ny -= q * hy; nz -= q * hz; q = 1 / (ln(nx, ny, nz) + 1e-9); nx *= q; ny *= q; nz *= q; sx, sy, sz = hy * nz - hz * ny, hz * nx - hx * nz, hx * ny - hy * nx
    a, b, c = x * hx + y * hy + z * hz, x * sx + y * sy + z * sz, x * nx + y * ny + z * nz; d = cap(a, b, c, -.040, 0., 0., .015, 0., 0., .034, .032); e = 1e9; c1, s1, c2, s2 = math.cos(curl), math.sin(curl), math.cos(curl * 2.2), math.sin(curl * 2.2)
    for k in range(4):
        u, v, l, w = FINGERS[k]; w = math.radians(w) * spread; cw, sw = math.cos(w), math.sin(w); l *= .5; d = smin(d, cap(a, b, c, .012, u * .35, 0., v, u, 0., .027, .0155), .008)
        p, q, r = v + l * c1 * cw, u + l * c1 * sw, l * s1; e = min(e, cap(a, b, c, v, u, 0., p, q, r, .0138, .0122)); e = min(e, cap(a, b, c, p, q, r, p + l * c2 * cw, q + l * c2 * sw, r + l * s2, .0122, .0100))
    p, q = .064, .050 + .012 * spread; e = min(e, cap(a, b, c, .020, .018, .004, p, q, .012, .021, .0155)); e = min(e, cap(a, b, c, p, q, .012, p + .036, q + .010 + .026 * spread, .018, .0155, .0125))
    return smin(d, e, .008)
@njit(fastmath=True)
def _to(ax, ay, az, bx, by, bz, cx, cy, cz, o, r):
    """a direction on its way from a over b to c"""
    ax += (bx - ax) * o; ay += (by - ay) * o; az += (bz - az) * o; ax += (cx - ax) * r; ay += (cy - ay) * r; az += (cz - az) * r; q = 1 / (ln(ax, ay, az) + 1e-9); return ax * q, ay * q, az * q
@njit(fastmath=True)
def body(x, y, z, Q):
    """at the origin: faces -y, x its left, z up"""
    r = math.hypot(x, y * .9); far = max(r - .42, z - 1.86); LX, LY, LZ = Q[13], -.30 + Q[14], 1.245 + Q[15]; near = cap(x, y, z, 0., -.2, 1.3, LX, LY, LZ, .30, .22)
    if min(far, near) > .25: return min(far, near), COAT
    d = 1e9; m = COAT; lean = clamp(-Q[14] * .30, 0., .14); k = clamp((z - .8) / .6, 0., 1.); y0 = y; y = y + lean * k                                   # he leans a little into it
    a = math.atan2(x, -y); k = clamp((1.05 - z) / .8, 0., 1.); f = .013 * math.sin(a * 6 + .6) * k
    t = cap(x, y, z, 0., .015, 1.38, 0., .03, .30, .150, .235) + f; t = smin(t, ell(x, y - .01, z - 1.430, .222, .124, .112), .09)
    if z < 1.1:
        for q in range(2):
            g = -1. if q == 0 else 1.; hx = g * .085; t = smin(t, cap(x, y, z, hx, .01, .86, hx, 0., .30, .10, .115), .07); b = cap(x, y, z, hx, .03, .095, hx, -.145, .065, .058, .047); b = max(b, -(z - .010))
            if b < d: d = b; m = BOOT
    hem = .185 + .020 * math.sin(a * 3); t = smax(t, hem - z, .015)
    y = y0; ax = abs(x); wx, wy, wz = .082, LY + .048, LZ - .118; ex, ey, ez = _ik(.185, .005 - lean, 1.425, wx, wy, wz, .262, .300)
    if Q[7] >= 0:
        e = cap(ax, y, z, .185, .005 - lean, 1.425, ex, ey, ez, .074, .064); e = smin(e, cap(ax, y, z, ex, ey, ez, wx, wy, wz, .064, .050), .03)
    else:                                                                                                                             # each arm for itself: the right, then the left, which goes first
        e = cap(-x, y, z, .185, .005 - lean, 1.425, ex, ey, ez, .074, .064); e = smin(e, cap(-x, y, z, ex, ey, ez, wx, wy, wz, .064, .050), .03); vy, vz = -.252 + Q[20], 1.127 + Q[21]; ex, ey, ez = _ik(.185, .005 - lean, 1.425, wx, vy, vz, .262, .300)
        q = cap(x, y, z, .185, .005 - lean, 1.425, ex, ey, ez, .074, .064); e = min(e, smin(q, cap(x, y, z, ex, ey, ez, wx, vy, vz, .064, .050), .03))
    t = smin(t, e, .035) * .88
    if t < d: d = t; m = COAT
    y = y0 + lean
    if y < -.04 and d < .12:                                                                                                          # where the lamp sits in him: a round hole in the coat, with a rim
        q = math.hypot(x, z - 1.245); t = min(BIG + .004 - q, -y - .05)                                                              # nine centimetres deep, with a floor
        if t > d and m == COAT: d = t; m = SOCK
        t = max(math.hypot(q - BIG - .010, max(d - .012, 0.)) - .010, y + .06)
        if t < d: d = t; m = IRON
    if z > 1.35:
        t = cap(x, y, z, 0., .01, 1.46, 0., .005, 1.57, .092, .078)
        if t < d: d = t; m = COAT
    hx, hy, hz = x, y - .005, z - 1.655; q = ln(hx, hy, hz) - .19
    if q < d:
        if q > .05: d = q
        else:
            a1, b1 = hx * Q[8] + hy * Q[9], -hx * Q[9] + hy * Q[8]; b2, c2 = b1 * Q[10] + hz * Q[11], -b1 * Q[11] + hz * Q[10]
            t = ell(a1, b2 - .022, c2 - .016, .112, .136, .134); t = smin(t, ell(a1, b2 + .046, c2 + .030, .087, .086, .138), .085); t = max(t, -(c2 + .165))
            if t < d: d = t; m = HELM
    if Q[7] < 0:                                                                                                                      # his empty hands
        hx, hy, hz = _to(.83, -.55, .03, .12, -.62, .78, .80, -.45, -.28, Q[22], Q[23]); nx, ny, nz = _to(.05, .10, 1., 1., .10, .15, .10, .80, .45, Q[22], Q[23]); lx, ly, lz = x + wx, y0 - wy, z - wz; q = ln(lx - hx * .09, ly - hy * .09, lz - hz * .09) - .145
        if q < d:
            if q > .04: d = q
            else:
                t = hand(lx, ly, lz, hx, hy, hz, nx, ny, nz, Q[22] * (1 - .75 * Q[23]), .50 - .42 * Q[22] + .30 * Q[23])
                if t < d: d = t; m = GLOVE
        hx, hy, hz = _to(.25, -.27, .93, .15, -.80, .55, .80, -.28, -.42, Q[24], Q[25]); nx, ny, nz = _to(.90, -.30, -.30, .90, .20, .35, .10, .80, .45, Q[24], Q[25]); lx, ly, lz = wx - x, y0 + .252 - Q[20], z - 1.127 - Q[21]; q = ln(lx - hx * .09, ly - hy * .09, lz - hz * .09) - .145
        if q < d:
            if q > .04: d = q
            else:
                t = hand(lx, ly, lz, hx, hy, hz, nx, ny, nz, .25 * Q[24], .50 - .15 * Q[24])
                if t < d: d = t; m = GLOVE
        if Q[24] <= 0:                                                                                                                # the moment itself: both still lie round the lamp as they did
            g, ly, v = abs(z - LZ), y0 - LY, -x; t = cap(g, ly, v, .080, .045, -.115, .030, .0, -.110, .034, .028); t = smin(t, cap(g, ly, v, .084, .0, -.095, BIG + .012, -.020, -.020, .018, .014), .018)
            if t < d: d = t; m = GLOVE
        return d, m
    lx, ly, lz = x - LX, y0 - LY, z - LZ; q = ln(lx, ly, lz) - .20
    if q < d:
        if q > .05: d = q
        else:
            c, s = math.cos(Q[6]), math.sin(Q[6]); u, v = lx * c + lz * s, -lx * s + lz * c                                                            # the lamp turns in his hands
            t = max(ln(u, ly, v) - BIG, abs(v) - BIG * .80)                                                                                # a globe between two caps, as big as it looks in the first film
            if t < d: d = t; m = GLASS
            t = min(cyl(u, ly, v - BIG * .86, BIG * .66, .012, .004), cyl(u, ly, v + BIG * .88, BIG * .70, .016, .004)); t = min(t, cap(u, ly, v, 0., 0., BIG * .9, 0., 0., BIG * 1.3, .030, .012)); t = min(t, math.hypot(math.hypot(ly, v) - BIG * 1.04, u) - .007)
            if t < d: d = t; m = IRON
            g = abs(u); t = cap(g, ly, v, .080, .045, -.115, .030, .0, -.110, .034, .028); t = smin(t, cap(g, ly, v, .084, .0, -.095, BIG + .012, -.020, -.020, .018, .014), .018)
            if t < d: d = t; m = GLOVE
    return d, m
@njit(fastmath=True)
def into(x, y, z, Q): x -= Q[0]; y -= Q[1]; z -= Q[2]; k = 1 / Q[12]; return (x * Q[3] + y * Q[4]) * k, (-x * Q[4] + y * Q[3]) * k, z * k
@njit(fastmath=True)
def glow(x, y, z, nx, ny, nz, m, Q):
    """his own lamp on him, wherever it is"""
    if m == GLASS: return Q[7]
    if Q[7] <= 0: return 0.
    a, b, c = into(x, y, z, Q); u, v, w = nx * Q[3] + ny * Q[4], -nx * Q[4] + ny * Q[3], nz; lx, ly, lz = Q[13] - a, -.30 + Q[14] - b, 1.262 + Q[15] - c; D = ln(lx, ly, lz) + 1e-9; g = max((u * lx + v * ly + w * lz) / D * .92 + .08, 0.) / (1 + (D / .34) ** 2)
    if m == HELM: return Q[7] * (.40 * clamp(1. + Q[14] * 2.6, .15, 1.) + g * 2.8)                          # bone: it takes all the light there is, while the lamp is under it
    if c < 1.17 + Q[15]: g *= .10 + .30 * clamp((c - .6) / .5, 0., 1.)
    if m == COAT: g *= clamp(1. + (Q[14] - .10) * 5., .12, 1.)                                                      # and once it is out of him his chest is dark
    return Q[7] * g * 1.6
@njit(fastmath=True)
def lines(x, y, z, nx, ny, nz, m, Q): a, b, c = into(x, y, z, Q); return _lines(a, b, c, nx, ny, nz, m, Q)
