"""The empire's machines: the warship (the sun behind the Pastor's head, in steel), its fighters (each one a ray of it), the escort (a black cross), the troop ship (a soldier's blank helmet as big as a house). And the cargo of the yard, by white light.
One model each, with states. Metres. Everything is a `thing` with its own axes, as in saga/shift/yard/ykit.py, and `layer`, `over`, `draw`, `sun`, `lampl`, `fan`, `rim`, `turn`, `toward`, `project`, `framed` work the same way here.

    import crimson, empire as E
    R = E.turn(yaw, pitch, roll)                 degrees. Rows: where it points (its nose; the front of the disc, the cross, the helmet), its left, its up. yaw -90 looks at a camera that looks along +y; yaw 0 points along +x
    E.warship(at, R, rays=None, white=1.)        at: the middle of the white disc. white: how bright the rays that are in their places shine (0: only by your lights). The disc is 84 m across, the ring 97, the long rays reach 118 m out, the spine runs 880 m back.   rays: None, all 96; or E.left(gone=[...]) / E.left(have=[...]), numbers 0..95:
                                                 0 stands straight up, on round the clock as we see it from the front. Even ones are long (64 m), odd ones short (33 m)
    E.fighter(at, R, lamp=1., L=64., look=(0, 0))        at: the middle of its nose. lamp 0 out .. 1; -1: none in it. L: 64 or 33. look: where its drum points, degrees to its left +, up +, from straight ahead. white: how much it still shines as a ray does (1 the moment it lets go).    E.socket(ship_at, ship_R, k) -> at, R, L of ray k while it is still in its place
    E.escort(at, R, slits=1.)                    at: the crossing. 38 m high, 26 across, 3.6 thick, edges like a blade. slits 0 shut .. 1
    E.trooper(at, R, size=36., men=1.)           at: its middle; the straight cut at the neck is .395 of its height below that. size: its height in metres. It is hollow, and in the cut, in ranks, stand soldiers: one sees their lamps from below (men 0: nobody; 2: the same, but none of their lamps comes through the flat front)
    E.box_(kind, at, R, seed)                    a container of the yard (E.DRUM TANKS POD SLAB NET PIPES), axis along R[0], 13.8 m from disc to disc; in the empire's registers. For the violet ones use ykit and lay one over the other by depth
INTO YOUR PICTURE
    img = E.over(img, cam, things, L, Z=depth)           img (H, W, 3) uint8 or linear float; cam: burin.Cam. What is nearer (Z, metres along the ray) hides it.    rgb, a, z = E.layer(things, cam, L, W, H) for doing it yourself
    img = E.draw(things, cam, L, W, H, behind=, after=)  a whole picture.  behind(M, T, F, K, C) fills what is far (yfar.sky works if you import yfar AFTER this and give its materials to E.R: easier is E.night(...)); after(img, Z, w, h, I) lays beams on
    L: rows of E.sun(direction_towards_it, power), E.lampl(at, aim, power, reach, half, soft), E.bar_light(at, aim, up, power, tan_across, tan_up): a square beam with straight edges
    E.lampat(at, R, look) -> where a fighter's lamp is and where it points.   E.bar(img, Z, cam, at, aim, up, ...): its beam ruled in parallel lines; E.fan(...): the same as a fan
Things that shine by themselves (the disc, a lamp that is lit, the slits) need no light. White is register 10, never anything else. Nothing on these ships blinks."""
import sys, math, pathlib
ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / 'saga/burin.py').exists())
if str(ROOT / 'saga') not in sys.path: sys.path.append(str(ROOT / 'saga'))
import numpy as np, cv2, burin
from numba import njit, prange
from burin import Cam, ln, clamp, smin, smax, box, cyl, cap, ell, h2, vn, LIN
DRUM, TANKS, POD, SLAB, NET, PIPES = range(6); SHIP, RAY, CROSS, DOME = 10, 11, 12, 13
HULL, GLOWM, DISCM, BLACKM, SOCKM, BONE, CROSSM, SLITM, BOWL, IRON, C0, C1, C2, C3, C4, STEEL, RETRO, KNOB, ROCK, CORD, STAR, EARTH, DAWN = range(23); NM = 30
RAMPS = {HULL: [0, 1, 8, 9, 10, 10], GLOWM: [10, 10], DISCM: [8, 9, 10, 10], BLACKM: [0, 0, 0, 1, 8], SOCKM: [0, 0, 1], BONE: [0, 1, 8, 9, 10, 10, 10], CROSSM: [0, 0, 0, 0, 1, 8], SLITM: [13, 13], BOWL: [0, 0, 1, 8, 9, 10], IRON: [0, 0, 1, 8],
         C0: [0, 1, 8, 9, 10, 10], C1: [0, 1, 1, 8, 9, 10], C2: [0, 1, 8, 9, 10, 10], C3: [0, 1, 8, 8, 9, 10], C4: [0, 0, 1, 8, 9, 10], STEEL: [0, 1, 8, 9, 10], RETRO: [0, 1, 9, 10], KNOB: [0, 1, 8, 9, 10], ROCK: [0, 1, 8, 9, 10], CORD: [0, 1, 8, 9], STAR: [9, 10], EARTH: [0, 1, 8], DAWN: [0, 1, 13, 14]}
R = np.zeros((NM, 8), np.int64); NR = np.full(NM, 2, np.int64)
for _k, _v in RAMPS.items(): R[_k, :len(_v)] = _v; NR[_k] = len(_v)
RDISC, RRING, RROOT, NRAY, LONG, SHORT, WRAY = 42., 48.5, 54.2, 96, 64., 33., 1.064                              # the proportions of pastor.sun: ring 1.155, rays from 1.29 to 2.81 (or 2.08), 96 of them, each .30 of its share of the circle wide where it begins
Q0, NQ = 22, 12
@njit(fastmath=True, cache=True)
def hyp(a, b): return math.sqrt(a * a + b * b)
# ------------------------------------------------------------------ a ray, and so a fighter: x where it points, its nose at the origin
@njit(fastmath=True, cache=True)
def _half(s, L): return max(WRAY * clamp(1 - s / L, 0., 1.) * (1 + s / RROOT), .04)
@njit(fastmath=True, cache=True)
def ray_sd(x, y, z, lit, L, yaw, pit):
    s = -x; h = _half(clamp(s, 0., L), L); d = max(max(abs(y), abs(z)) - h, max(2.3 - s, s - L)) * .97; m = HULL
    g = abs(s - math.floor(s / 8. + .5) * 8.)
    if g < .07 and s > 4.: d += .05                                                                              # a joint every eight metres
    X, Y, Z = x + 1.2, y, z                                                                                      # the drum: it can turn on its own middle
    if yaw != 0. or pit != 0.: c, k = math.cos(yaw), math.sin(yaw); X, Y = X * c + Y * k, -X * k + Y * c; c, k = math.cos(pit), math.sin(pit); X, Z = X * c + Z * k, -X * k + Z * c
    r = hyp(Y, Z); t = cyl(Y, Z, X, 1.34, 1.2, .06)
    if t < d: d = t; m = HULL
    if t < .3 and X > .1:
        b = (r - 1.20 * math.sqrt(clamp((X - .20) / 1.0, 0., 1.))) * .5                                            # its hollow, a bowl of steel
        if -b > d: d = -b; m = BOWL
        t = min(cyl(Y, Z, X - .95, .15, .13, .04), cap(X, Y, Z, .1, 0., 0., .82, 0., 0., .09, .06))
        if lit < 0: t = cap(X, Y, Z, .1, 0., 0., .80, 0., 0., .09, .05)                                             # lit -1: there is no lamp in it yet, only the post it goes on
        if t < d: d = t; m = GLOWM if X > .82 and lit > .5 else IRON
    return d, m
# ------------------------------------------------------------------ the warship
@njit(fastmath=True, cache=True)
def ship_sd(x, y, z, lo, hi):
    r = hyp(y, z); d = cyl(y, z, x, RDISC, 1.2, .1); m = DISCM
    t = hyp(max(abs(r - RRING) - .30, 0.), max(abs(x) - .5, 0.)) - .13
    if t < d: d = t; m = GLOWM
    t = max(abs(r - 50.) - 7.2, abs(x + 5.6) - 2.6)                                                             # the black wheel the rays are held by
    if t < d: d = t; m = BLACKM
    if abs(x) < 9. or d > 4.:                                                                                      # the rays. y is ITS left, so on our right
        v = math.atan2(y, z) / 6.283185307 * NRAY; k0 = math.floor(v + .5); sd = 1. if v > k0 else -1.; w = 6.283185307 / NRAY
        for q in range(3):
            k = k0 + (0. if q == 0 else (sd if q == 1 else -sd)); a = k * w; ck, sk = math.cos(a), math.sin(a); u, s = y * ck - z * sk, z * ck + y * sk - RROOT; i = int(k) % NRAY
            if i < 0: i += NRAY
            f = lo if i < 48 else hi
            if int(math.floor(f / 2. ** (i % 48))) % 2 == 0: t = max(max(abs(x) - 1.5, abs(u) - .9 * r * w), .6)                                                    # an empty place
            else: t = ray_sd(-s, u, x, 0., LONG if i % 2 == 0 else SHORT, 0., 0.)[0]
            if t < d: d = t; m = HULL if t < .5 else BLACKM
    if x < 0:                                                                                                       # the spine: a nave seen from outside, 880 m of it. Black on black
        ay = abs(y); u = -x - 8.; e = max(-u, u - 872.); wall = max(ay - 15., -27. - z); roof = (ay * .86 + (z - 34.) * .51); t = max(max(wall, roof), z - 40.)
        t = smax(t, e, 1.); t2 = t
        if e < 40.:
            c = 21.8; p = u - math.floor(u / c + .5) * c; p = abs(p)
            f = max(ay - 34., max((ay * .80 + z * .60 - 32.), -31. - z)); f = max(f, -max(max(13. - ay, ay - 28.), max(-24. - z + 0. * ay, (z - 2. - (28. - ay) * .55) * .87))); b = max(f, p - 1.3)          # a rib, and the arch it stands on
            g = max(max(ay - 1.0 * (1 - clamp((z - 40.) / 14., 0., 1.)), p - 1.3), z - 54.); g = max(g, 28. - z); b = min(b, g)                                                                          # a pinnacle on each
            t2 = min(t2, max(b, e))
        if t2 < d: d = t2 * .85; m = BLACKM
    return d, m
# ------------------------------------------------------------------ the escort: x the way it faces, z up, the crossing at the origin
@njit(fastmath=True, cache=True)
def _b2(a, b, ha, hb): p, q = abs(a) - ha, abs(b) - hb; return hyp(max(p, 0.), max(q, 0.)) + min(max(p, q), 0.)
@njit(fastmath=True, cache=True)
def cross_sd(x, y, z, slit):
    s = min(_b2(y, z + 6., 2.7, 19.), _b2(y, z, 13., 2.7)); d = (abs(x) + .68 * s) * .827; m = CROSSM
    if x > 0 and slit > .02 and abs(z - .15) < .30 * slit and abs(abs(y) - 1.28) < .86 - .35 * abs(z - .15): m = SLITM
    return d, m
# ------------------------------------------------------------------ the troop ship: the helmet of host/army.py, one unit = one metre there
@njit(fastmath=True, cache=True)
def _egg(a, b, c): return smin(ell(a, b - .022, c - .016, .112, .136, .134), ell(a, b + .046, c + .030, .087, .086, .138), .085)
CUTAT, STAND, STANDAT = -.098, .0125, -.084                                                                     # in units of the helmet: where it is cut off, how far apart they stand in it, how high their lamps are
@njit(fastmath=True, cache=True)
def dome_sd(x, y, z, S, lit):
    a, b, c = y / S, -x / S, z / S; e = _egg(a, b, c); o = smax(e, -b * .985 - c * .173 - .1085, .003); t = max(o, CUTAT - c); m = BONE                 # the long flat front, a hard brow round it, the straight cut
    h = max(e + .013, max(c - .035, -b * .985 - c * .173 - .097))                                                # hollow
    if -h > t: t = -h; m = SOCKM
    w, edge = (o, -.006) if lit > 1.5 else (e, 0.)                                                               # men=2: they stand clear of the wall. men=1 is Y6 as the director froze it: the front rank's lamps come through the flat front
    if lit > 0 and w < edge:
        u, v = a - math.floor(a / STAND + .5) * STAND, b - math.floor(b / STAND + .5) * STAND; q = ln(u, v, c - STANDAT) - .0014
        if w > -.020: q = max(q, .003)
        if q < t: t = q; m = GLOWM
    return t * S * .9, m
# ------------------------------------------------------------------ the cargo: saga/designs/round2/field/kit.py, copied so that this file stands alone
@njit(fastmath=True, cache=True)
def paint(s): q = h2(s * 3.1, s * 1.7 + 2.); return C0 if q < .34 else (C1 if q < .54 else (C2 if q < .74 else (C3 if q < .92 else C4)))
@njit(fastmath=True, cache=True)
def ngon(y, z, n, r): w = 2 * math.pi / n; a = math.atan2(z, y); a -= math.floor(a / w + .5) * w; return hyp(y, z) * math.cos(a) - r
@njit(fastmath=True, cache=True)
def cargo(kind, x, y, z, s):
    ax = abs(x); r = hyp(y, z); m = paint(s); d = 1e9
    bd = max(ax - 7.1, r - 4.7)
    if bd > 2.: return bd, m
    if kind == DRUM:
        d = cyl(y, z, x, 2.35, 5.3, .55); t = max(abs(r - 2.42) - .13, abs(ax - math.floor(ax / 2.2 + .5) * 2.2) - .16)
        if ax < 4.9:
            if t < d: d = t; m = STEEL
        if ax > 2.45 and ax < 4.15 and x > 0: m = C2 if m == C0 else C0
    elif kind == TANKS:
        u = x - clamp(math.floor(x / 3.7 + .5), -1., 1.) * 3.7; d = ln(u, y, z) - 1.82; m = C2 if m == C4 else m
        t = hyp(y, z) - .5; t = max(t, ax - 5.6); d = min(d, t)
        q = hyp(abs(y) - 1.72, abs(z) - 1.72) - .19; t = max(q, ax - 5.7)
        v = ax - clamp(math.floor(ax / 3.7), 0., 1.) * 3.7 - 1.85
        t = min(t, max(max(abs(max(abs(y), abs(z)) - 1.72) - .16, abs(v) - .17), 0. * v)); e = max(max(abs(max(abs(y), abs(z)) - 1.72) - .19, abs(ax - 5.55) - .2), -9.); t = min(t, e)
        t = min(t, max(hyp((abs(y) - abs(z)) * .7071, ax - 5.55) - .17, max(abs(y), abs(z)) - 1.8))
        if t < d: d = t; m = STEEL
    elif kind == POD:
        d = -9.; f = 0
        for k in range(6):
            c, w = math.cos(k * math.pi / 3 + .26), math.sin(k * math.pi / 3 + .26); py = y * c + z * w; e = 1. if k & 1 else -1.
            t = max(py - (2.55 if k % 3 else 2.3), max(py * .74 + x * e * .673 - 4.55, py * .60 - x * e * .80 - 5.35))
            if t > d: d = t; f = k
        d = max(d, ax - 5.62)
        if f % 3 == 0 and ax < 1.7: m = C2 if m == C0 else C0
        if abs(ax - 1.7) < .10: m = C4
    elif kind == SLAB:
        d = box(x, y, z, 5.5, 3.9, .95, .22); d = max(d, (ax + abs(y) - 8.6) * .7071)
        u = x - clamp(math.floor(x / 2.1 + .5), -2., 2.) * 2.1; d = max(d, -box(u, y, abs(z) - 1.0, .78, 3.2, .22, .05))
        t = min(cyl(x, y, abs(z) - 1.6, .32, .8, .05), cyl(x, y, abs(z) - 2.3, .72, .12, .04))
        if t < d: d = t; m = KNOB
    elif kind == NET:
        l = 1e9
        for k in range(5):
            cx = (k - 2) * 1.9 + .5 * (h2(k + s, 3.) - .5); cy, cz = 1.1 * (h2(k + s, 5.) - .5), 1.1 * (h2(k + s, 7.) - .5); rr = 1.45 + .75 * h2(k, s + 1.) * (1 - abs(k - 2) * .25)
            px, py, pz = x - cx, y - cy, z - cz; q = ln(px, py, pz); f = max(abs(px * .8 + py * .6), max(abs(py * .8 - px * .5 + pz * .33), max(abs(pz * .9 + px * .3), (abs(px) + abs(py) + abs(pz)) * .62)))
            l = smin(l, max(q - rr, f - rr * .86), .25)
        m = ROCK; d = l; a = math.atan2(z, y) / (2 * math.pi) * 10
        g1, g2 = a + x * .62, a - x * .62; g = min(abs(g1 - math.floor(g1) - .5), abs(g2 - math.floor(g2) - .5)); t = max(abs(l - .10) - .07, (g - .055) * 1.0)
        if t < d: d = t; m = CORD
        d *= .85
        t = cap(ax, y, z, 3.6, 0., 0., 5.8, 0., 0., .9, .35)
        if t < d: d = t; m = CORD
    elif kind == PIPES:
        d = 1e9; a = math.atan2(z, y); w = math.pi / 3; b = a - math.floor(a / w + .5) * w; py, pz = r * math.cos(b), r * math.sin(b)
        d = min(r, hyp(py - 1.62, pz)) - .80; d = max(d, ax - 5.2); d = max(d, -(min(r, hyp(py - 1.62, pz)) - .56 + max(5.0 - ax, 0.)))
        t = max(max(abs(ngon(y, z, 6, 2.36)) - .12, abs(ax - 3.1) - .42), -1.)
        if t < d: d = t; m = STEEL
        t = max(max(ngon(y, z, 6, 1.0), abs(ax - 5.25) - .18), -1.); d = min(d, t)
    t = cyl(y, z, ax - 6.1, .34, .9, .05)
    if t < d: d = t; m = STEEL
    t = cyl(y, z, ax - 6.9, .80, .13, .05)
    if t < d: d = t; m = RETRO
    t = max(abs(r - .95) - .28, abs(ax - 5.62) - .14)
    if t < d: d = t; m = RETRO
    return d, m
@njit(fastmath=True, cache=True)
def field(kind, x, y, z, q):
    if kind < 10: return cargo(kind, x, y, z, q[0])
    if kind == RAY: return ray_sd(x, y, z, q[0], q[1], q[2], q[3])
    if kind == DOME: return dome_sd(x, y, z, q[0], q[1])
    if kind == CROSS: return cross_sd(x, y, z, q[0])
    if kind == SHIP: return ship_sd(x, y, z, q[0], q[1])
    return 1e9, 0
@njit(fastmath=True, cache=True)
def phase(kind, x, y, z, nx, ny, nz, m, q):
    """which engraved line: along the form, fixed to it"""
    if kind == RAY: return x * 1.6 if m == HULL else (hyp(y, z) * 6. if m == BOWL else z * 12.)
    if kind == DOME: return (z / q[0] + .22 * -x / q[0]) * 150.
    if kind == CROSS: return x * 3.2 + (z * .9 if abs(ny) > abs(nz) else y * .9)
    if kind == SHIP: return hyp(y, z) * 1.2 if m == DISCM else (x * .8 if m == BLACKM and abs(nx) < .8 else z * .9)
    if m == STEEL or m == RETRO or m == CORD: return x * 3.
    if kind == DRUM: return x * 2.2 if abs(nx) < .8 else hyp(y, z) * 3
    if kind == TANKS: return math.atan2(z, y) * 4 if m != STEEL else x * 3
    if kind == POD: return x * 1.6 + .5 * hyp(y, z)
    if kind == SLAB: return y * 2.4 if abs(nz) > .5 else x * 2.4
    if kind == NET: return (x * .5 + y * .8 + z * .4) * 3.2
    return x * 1.2 if kind == PIPES else x * 3
@njit(fastmath=True, cache=True)
def shine(kind, m, x, y, z, nx, nz, q, e):
    """what shines by itself -> its tone, -1 if it does not. e: half a sample, in metres"""
    if m == GLOWM or m == SLITM: return 1.
    if m == DISCM:                                                                                                   # white steel, lit from inside: a wheel of plates, its joints a shade less than white
        if nx < .5: return .2
        r = hyp(y, z); a = math.atan2(y, z); g = 1e9
        for rr, n in ((14., 0), (28., 12), (42., 24)):
            g = min(g, abs(r - rr))
            if n and r < rr and r > rr - 14.: w = 6.283185307 / n; g = min(g, abs(a - math.floor(a / w + .5) * w) * r)
        return 1. - .52 * clamp((.13 - g) / (2 * e) + .5, 0., 1.) * clamp(.30 / e, 0., 1.)
    if kind == SHIP and m == HULL: return q[2] * (1. if nx > .5 else .52)                                             # a ray in its place is as white as in the first film, whatever shines on it
    if kind == RAY and m == HULL and q[4] > 0: return q[4] * (1. if nz > .5 else .52)
    if m == BOWL and q[0] > 0: return clamp(q[0] * (1.02 - .30 * hyp(y, z) / 1.2), 0., 1.)
    return -1.
# ------------------------------------------------------------------ a thing: kind, where, its axes (rows), the box that holds it (middle and half sides, in its own axes), fade, group, its own numbers
def turn(yaw=0., pitch=0., roll=0.):
    a, b, c = (math.radians(v) for v in (yaw, pitch, roll)); X = np.array([math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b)]); Y = np.array([-math.sin(a), math.cos(a), 0.]); Z = np.cross(X, Y)
    return np.array([X, Y * math.cos(c) + Z * math.sin(c), Z * math.cos(c) - Y * math.sin(c)])
def along(d, up=(0, 0, 1)):
    """axes of something that points along d and keeps its up as near to `up` as it can"""
    X = np.array(d, float); X /= np.linalg.norm(X); Y = np.cross(up, X); Y /= np.linalg.norm(Y); return np.array([X, Y, np.cross(X, Y)])
def thing(kind, at, rot=None, q=(), mid=(0, 0, 0), half=(7.2, 4.1, 4.1), fade=1., group=0.):
    M = np.eye(3) if rot is None else np.array(rot, float); M[0] /= np.linalg.norm(M[0]); M[1] -= M[0] * (M[1] @ M[0]); M[1] /= np.linalg.norm(M[1]); M[2] = np.cross(M[0], M[1])
    v = np.zeros(Q0 + NQ); v[0] = kind; v[1:4] = at; v[4:13] = M.ravel(); v[13:16] = mid; v[16:19] = half; v[19] = fade; v[20] = group; v[Q0:Q0 + len(q)] = q; return v
def left(gone=None, have=None):
    k = (set(range(NRAY)) - {int(g) % NRAY for g in gone}) if have is None else {int(g) % NRAY for g in have}; return float(sum(2 ** i for i in k if i < 48)), float(sum(2 ** (i - 48) for i in k if i >= 48))
def warship(at, rot, rays=None, fade=1., spine=True, white=1.): b = 445. if spine else 6.; return thing(SHIP, at, rot, (*(left(()) if rays is None else rays), white), (2.5 - b, 0, 0), (b, 120., 120.), fade)
def fighter(at, rot, lamp=1., L=LONG, look=(0., 0.), fade=1., white=0.): g = 1.5 if look[0] == 0 == look[1] else 1.9; return thing(RAY, at, rot, (lamp, L, math.radians(look[0]), math.radians(look[1]), white), (.6 - L / 2, 0, 0), (L / 2 + .8, g, g), fade)
def escort(at, rot, slits=1., fade=1.): return thing(CROSS, at, rot, (slits,), (0, 0, -6.), (2.1, 13.2, 19.2), fade)
def trooper(at, rot, size=36., men=1., fade=1.): S = size / .248; return thing(DOME, at, rot, (S, men), (-.02 * S, 0, .026 * S), (.142 * S, .118 * S, .126 * S), fade)
def box_(kind, at, rot, seed=0., fade=1.): return thing(kind, at, rot, (seed,), (0, 0, 0), {DRUM: (7.2, 2.7, 2.7), TANKS: (7.2, 2.1, 2.1), POD: (7.2, 2.9, 2.9), SLAB: (7.2, 4.0, 2.6), NET: (7.2, 2.9, 2.9), PIPES: (7.2, 2.8, 2.8)}[kind], fade)
def socket(at, rot, k):
    """ray k in its place in a warship: the middle of its nose, its axes, its length. (Its nose is inside, at the ring; it points at the middle of the disc)"""
    rot = np.asarray(rot, float); a = 2 * math.pi * k / NRAY; out = rot[1] * math.sin(a) + rot[2] * math.cos(a); return np.asarray(at, float) + out * RROOT, np.array([-out, np.cross(rot[0], -out), rot[0]]), LONG if k % 2 == 0 else SHORT
def lampat(at, rot, look=(0., 0.)):
    rot = np.asarray(rot, float); a, b = math.radians(look[0]), math.radians(look[1]); d = np.array([math.cos(b) * math.cos(a), math.cos(b) * math.sin(a), math.sin(b)]) @ rot; return np.asarray(at, float) - rot[0] * 1.2 + d * .95, d
# ------------------------------------------------------------------ first pass: who is nearest
@njit(fastmath=True, cache=True)
def _slab(e, v, c, h, t0, t1):
    p = e - c
    if abs(v) < 1e-9: return (t0, t1) if abs(p) <= h else (1., 0.)
    a, b = (-h - p) / v, (h - p) / v
    if a > b: a, b = b, a
    return max(t0, a), min(t1, b)
@njit(parallel=True, fastmath=True, cache=True)
def _find(O, B, C, W, H, eps):
    I = np.full((H, W), -1, np.int32); Z = np.full((H, W), 1e9, np.float32); N = O.shape[0]
    for j in prange(H):
        for n in range(N):
            if j < B[n, 1] or j >= B[n, 3]: continue
            o = O[n]; kind = int(o[0]); wx, wy, wz = C[0] - o[1], C[1] - o[2], C[2] - o[3]; q = o[Q0:]
            ex, ey, ez = o[4] * wx + o[5] * wy + o[6] * wz, o[7] * wx + o[8] * wy + o[9] * wz, o[10] * wx + o[11] * wy + o[12] * wz
            for i in range(int(B[n, 0]), int(B[n, 2])):
                sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W
                dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
                l = ln(dx, dy, dz); dx /= l; dy /= l; dz /= l
                vx, vy, vz = o[4] * dx + o[5] * dy + o[6] * dz, o[7] * dx + o[8] * dy + o[9] * dz, o[10] * dx + o[11] * dy + o[12] * dz
                g = 0.; t, end = _slab(ex, vx, o[13], o[16], .05, float(Z[j, i])); t, end = _slab(ey, vy, o[14], o[17], t, end); t, end = _slab(ez, vz, o[15], o[18], t, end)
                if t > end: continue
                for _ in range(300):
                    d, m = field(kind, ex + vx * t, ey + vy * t, ez + vz * t, q)
                    if d < eps * t + 1e-4:
                        Z[j, i] = t; I[j, i] = n; break
                    t += d * .92
                    if t > end: break
    return I, Z
@njit(fastmath=True, cache=True)
def blocked(O, n0, N, wx, wy, wz, lx, ly, lz, D, e, near, self_only):
    for k in range(N):
        n = n0 if k == 0 else (k - 1 if k - 1 < n0 else k)
        if n >= N or (self_only and n != n0) or O[n, 20] != O[n0, 20]: continue
        o = O[n]; ax, ay, az = wx - o[1], wy - o[2], wz - o[3]
        ex, ey, ez = o[4] * ax + o[5] * ay + o[6] * az, o[7] * ax + o[8] * ay + o[9] * az, o[10] * ax + o[11] * ay + o[12] * az
        vx, vy, vz = o[4] * lx + o[5] * ly + o[6] * lz, o[7] * lx + o[8] * ly + o[9] * lz, o[10] * lx + o[11] * ly + o[12] * lz
        s, end = _slab(ex, vx, o[13], o[16], 4 * e, D - near); s, end = _slab(ey, vy, o[14], o[17], s, end); s, end = _slab(ez, vz, o[15], o[18], s, end)
        if s >= end: continue
        for _ in range(120):
            if s > end: break
            d, m = field(int(o[0]), ex + vx * s, ey + vy * s, ez + vz * s, o[Q0:])
            if d < .004 + e * .3: return True
            s += max(d * .92, .01 + e)
    return False
@njit(parallel=True, fastmath=True, cache=True)
def _light(O, I, Z, C, W, H, eps, L, amb, haze, casters, ao):
    """L rows as in ykit: 0 sun or 1 lamp or 2 a square beam; x y z; power; class; reach; aim xyz; cos inner, cos outer (2: the tangents of its half width and half height); near (a sun with near < 0: a thing shades only itself); up xyz; lid; a kind it is for alone (-1: cargo only; -2: all but cargo)"""
    M = np.full((H, W), -1, np.int16); T_ = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); K = np.full((H, W), -1, np.int8); N = O.shape[0]
    for j in prange(H):
        for i in range(W):
            n = I[j, i]
            if n < 0: continue
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; t = float(Z[j, i])
            dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; l = ln(dx, dy, dz); dx /= l; dy /= l; dz /= l
            wx, wy, wz = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; o = O[n]; kind = int(o[0]); q = o[Q0:]; ax, ay, az = wx - o[1], wy - o[2], wz - o[3]
            x, y, z = o[4] * ax + o[5] * ay + o[6] * az, o[7] * ax + o[8] * ay + o[9] * az, o[10] * ax + o[11] * ay + o[12] * az; e = max(4e-3, t * eps * 1.2)
            m = field(kind, x, y, z, q)[1]
            a = field(kind, x + e, y - e, z - e, q)[0]; b = field(kind, x - e, y - e, z + e, q)[0]; c = field(kind, x - e, y + e, z - e, q)[0]; g = field(kind, x + e, y + e, z + e, q)[0]
            u, v, w = a - b - c + g, -a - b + c + g, -a + b - c + g; l = ln(u, v, w) + 1e-12; u /= l; v /= l; w /= l
            M[j, i] = m; F[j, i] = phase(kind, x, y, z, u, v, w, m, q); s = shine(kind, m, x, y, z, u, w, q, e); white = -1.
            if s >= 0:
                if kind == RAY and m == HULL: white = s                                                               # a ray that has only just let go: as white as it was, or as lit as it is, whichever is more
                else: T_[j, i] = s * min(1., o[19]); continue
            nx, ny, nz = o[4] * u + o[7] * v + o[10] * w, o[5] * u + o[8] * v + o[11] * w, o[6] * u + o[9] * v + o[12] * w
            oc = 0.; k = 1.; ah = ao * (1. if kind != DOME else 6.)
            for h in range(1, 5):
                hh = ah * h; oc += max(hh - field(kind, x + u * hh, y + v * hh, z + w * hh, q)[0], 0.) / hh * k; k *= .6
            occ = clamp(1 - .45 * oc, .15, 1.); fade = (math.exp(-t / haze) if haze > 0 else (math.exp(t / haze) if kind < 10 else 1.)) * o[19]; tone = amb * occ * fade
            for l_ in range(L.shape[0]):
                p = L[l_]
                if p[4] <= 0 or (p[17] > 0 and p[17] != kind) or (p[17] == -1 and kind >= 10) or (p[17] == -2 and kind < 10): continue
                if p[0] == 0: lx, ly, lz, D = p[1], p[2], p[3], 3000.; at = fade
                else:
                    lx, ly, lz = p[1] - wx, p[2] - wy, p[3] - wz; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D
                    at = 1. / (1. + (D / p[6]) ** 2); co = -(lx * p[7] + ly * p[8] + lz * p[9])
                    if p[0] == 2:
                        if co <= .02: continue
                        ux, uy, uz = p[13], p[14], p[15]; rx, ry, rz = p[8] * uz - p[9] * uy, p[9] * ux - p[7] * uz, p[7] * uy - p[8] * ux; fa, fb = abs(lx * rx + ly * ry + lz * rz) / co / p[10], abs(lx * ux + ly * uy + lz * uz) / co / p[11]
                        s = clamp((1. - max(fa, fb)) / .06 + .5, 0., 1.)
                        if s <= 0: continue
                        at *= s
                    else:
                        if co < p[11]: continue
                        s = clamp((co - p[11]) / (p[10] - p[11] + 1e-9), 0., 1.); at *= s * s * (3 - 2 * s)
                nl = nx * lx + ny * ly + nz * lz
                if m == RETRO and p[0] > 0: nl = max(nl, .75)
                if nl <= 0: continue
                s = p[4] * at * nl
                if s < .01: continue
                if blocked(O, n, N, wx + nx * e * 3, wy + ny * e * 3, wz + nz * e * 3, lx, ly, lz, D, e, max(p[12], 0.), casters == 0 or p[12] < 0): continue
                tone += s * (.5 + .5 * occ)
            T_[j, i] = max(tone, white)
    return M, T_, F, K
# ------------------------------------------------------------------ lights
def sun(d, power, only=0, self_only=False): d = np.array(d, float); d /= np.linalg.norm(d); return [0, *d, power, 10, 1., 0, 0, 0, 0, 0, -1. if self_only else 0., 0, 0, 0, 2., only]
def lampl(at, aim, power, reach, half=14., soft=7., near=.7, only=0): a = np.array(aim, float); a /= np.linalg.norm(a); return [1, *at, power, 10, reach, *a, math.cos(math.radians(min(half, 180.))), math.cos(math.radians(min(half + soft, 180.))) - 1e-6, near, 0, 0, 1, 2., only]
def bar_light(at, aim, up, power, across, high, reach=1e5, near=3., only=0): a = np.array(aim, float); a /= np.linalg.norm(a); u = np.array(up, float); u -= a * (u @ a); u /= np.linalg.norm(u); return [2, *at, power, 10, reach, *a, across, high, near, *u, 2., only]
# ------------------------------------------------------------------ the page
def toward(cam, px, py, W=1920, H=1080): v = cam.f * cam.mm / 36 + cam.r * ((px - W / 2) / W - getattr(cam, 'sx', 0.)) + cam.u * ((H / 2 - py) / W - getattr(cam, 'sy', 0.)); return v / np.linalg.norm(v)
class Level:
    """a camera that looks dead level (or up by `up` degrees at the most), with its film moved: what is upright stays upright. yaw: 90 looks along +y. x, y: the middle of what it looks at comes to lie so far right and up, in widths of the frame"""
    def __init__(s, eye, yaw=90., mm=35, x=0., y=0.): a = math.radians(yaw); f = np.array([math.cos(a), math.sin(a), 0.]); c = Cam(eye, np.array(eye, float) + f, mm); s.eye, s.f, s.r, s.u, s.mm, s.sx, s.sy = c.eye, c.f, c.r, c.u, mm, x, y
    def row(s): F = s.mm / 36; return np.concatenate([s.eye, s.f - (s.r * s.sx + s.u * s.sy) / F, s.r, s.u, [F]])
def project(cam, p, W=1920, H=1080): v = np.array(p, float) - cam.eye; d = v @ cam.f; f = W * cam.mm / 36; return W * (.5 + getattr(cam, 'sx', 0.)) + f * (v @ cam.r) / d, H / 2 - W * getattr(cam, 'sy', 0.) - f * (v @ cam.u) / d, d
def framed(p, d, dist, mm, fx, fy, roll=0.):
    """a camera `dist` from p, looking along d, that has p at (fx, fy) of the page (from the left, from the top)"""
    d = np.array(d, float); d /= np.linalg.norm(d); eye = np.array(p, float) - d * dist; look = np.array(p, float)
    for _ in range(12): c = Cam(eye, look, mm, roll); x, y, z = project(c, p); f = 1920 * mm / 36; look = look + (c.r * (x - fx * 1920) - c.u * (y - fy * 1080)) * z / f; look = eye + (look - eye) / np.linalg.norm(look - eye) * dist
    return Cam(eye, look, mm, roll)
def windows(O, cam, W, H):
    """each thing's window of the page (the box that holds it, seen from here), and how many samples across a metre is there"""
    B = np.zeros((len(O), 4), np.int64); S = np.zeros(len(O)); f = W * cam.mm / 36; G = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)
    for n, o in enumerate(O):
        A = o[4:13].reshape(3, 3); P = o[1:4] + (o[13:16] + G * o[16:19]) @ A - cam.eye; d = P @ cam.f; S[n] = f / max(np.linalg.norm(o[1:4] + o[13:16] @ A - cam.eye), 1.)
        if d.max() <= .05: continue
        if d.min() < .05:                                                                                             # it reaches behind us: cut its edges at the eye
            Q = [P[d > .05]]; ed = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.abs(G[a] - G[b]).sum() == 2 and (d[a] - .05) * (d[b] - .05) < 0]; Q.append(np.array([P[a] + (P[b] - P[a]) * (.05 - d[a]) / (d[b] - d[a]) for a, b in ed]).reshape(-1, 3)); P = np.concatenate(Q); d = np.maximum(P @ cam.f, .05)
        X, Y = W * (.5 + getattr(cam, 'sx', 0.)) + f * (P @ cam.r) / d, H / 2 - W * getattr(cam, 'sy', 0.) - f * (P @ cam.u) / d; b = np.clip([X.min() - 2, Y.min() - 2, X.max() + 3, Y.max() + 3], -1e6, 1e6); B[n] = max(int(b[0]), 0), max(int(b[1]), 0), min(int(b[2]), W), min(int(b[3]), H)
        if B[n, 0] >= B[n, 2] or B[n, 1] >= B[n, 3]: B[n] = 0
    return B, S
@njit(parallel=True, fastmath=True, cache=True)
def cut(M, T, F, K, P, ramps, nr, gap, lin):
    H, W = M.shape; out = np.zeros((H, W, 3), np.float32)
    for j in prange(H):
        for i in range(W):
            m = M[j, i]
            if m < 0:
                for c in range(3): out[j, i, c] = lin[0, c]
                continue
            n = nr[m]; f = F[j, i]; gx = 1e9; gy = 1e9
            if i > 0 and M[j, i - 1] == m: gx = abs(f - F[j, i - 1])
            if i < W - 1 and M[j, i + 1] == m: gx = min(gx, abs(f - F[j, i + 1]))
            if j > 0 and M[j - 1, i] == m: gy = abs(f - F[j - 1, i])
            if j < H - 1 and M[j + 1, i] == m: gy = min(gy, abs(f - F[j + 1, i]))
            if gx > 1e8: gx = 0.
            if gy > 1e8: gy = 0.
            g = math.sqrt(gx * gx + gy * gy) + 1e-7; u = clamp(T[j, i], 0., .9999) * (n - 1); k = int(u); u -= k; u = clamp((u - gap) / (1 - 2 * gap), 0., 1.)
            lo = ramps[m, k]; hi = ramps[m, k + 1]
            if u <= 0: a = 0.
            elif u >= 1: a = 1.
            elif P[j, i] <= 0: a = 1. if u > .5 else 0.
            else:
                lv = math.log2(g * P[j, i]); o = math.floor(lv); fr = lv - o; s = f / 2.0 ** o * .5; r = s - math.floor(s); px = g / 2.0 ** o * .5
                wide = min(u * .25 * (1 + fr), .5); thin = u * .25 * (1 - fr); a1 = clamp((wide - min(r, 1 - r)) / px + .5, 0., 1.); a2 = clamp((thin - abs(r - .5)) / px + .5, 0., 1.) if thin > .15 * px else 0.; a = max(a1, a2)
                if px > .45: a = u
            for c in range(3): out[j, i, c] = lin[lo, c] * (1 - a) + lin[hi, c] * a
    return out
def _raw(things, cam, L, w, h, amb, haze, casters, pitch, lines_from, ao, px):
    O = np.array(things) if len(things) else np.zeros((0, Q0 + NQ)); C = cam.row(); B, S = windows(O, cam, w, h); keep = (B[:, 2] > B[:, 0]) & (B[:, 3] > B[:, 1])
    if not casters: O, B, S = O[keep], B[keep], S[keep]
    eps = .45 / cam.mm * 36 / w; I, Z = _find(O, B, C, w, h, eps); M, T_, F, K = _light(O, I, Z, C, w, h, eps, np.array(L, float).reshape(-1, 18), amb, haze, int(casters), ao)
    size = S * np.array([(np.sort(o[16:19])[1] if o[0] != RAY else 3.) for o in O]) / px if len(O) else np.zeros(1); pit = np.where(size < lines_from, 0., np.clip(size / 6., 3.4, pitch)) * px; P = np.where(I >= 0, pit[np.maximum(I, 0)] if len(O) else 0., pitch * 1.5 * px).astype(np.float32)
    return I, Z, M, T_, F, K, P
def layer(things, cam, L, W, H, ss=2, amb=.05, haze=1e6, casters=True, pitch=6.5, lines_from=8., ao=.22):
    """(colour times cover, cover, depth) at the size of the page, linear. haze: metres in which tone falls by e; negative: only that of the cargo"""
    w, h = W * ss, H * ss; I, Z, M, T_, F, K, P = _raw(things, cam, L, w, h, amb, haze, casters, pitch, lines_from, ao, w / 1920); im = cut(M, T_, F, K, P, R, NR, .08, LIN); a = (I >= 0).astype(np.float32); im *= a[..., None]
    f = lambda q: q.reshape(H, ss, W, ss, -1).mean((1, 3)); return f(im), f(a)[..., 0], Z.reshape(H, ss, W, ss).min((1, 3))
def to_lin(img): x = np.asarray(img, np.float32) / 255; return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4).astype(np.float32)
def over(img, cam, things, L, Z=None, halo=0., **kw):
    """lay the things over a picture. halo: pixels (of 1920) of dark round them"""
    u8 = img.dtype == np.uint8; H, W = img.shape[:2]; base = to_lin(img) if u8 else img; rgb, a, z = layer(things, cam, L, W, H, **kw)
    if Z is not None: k = (Z > z).astype(np.float32); rgb, a = rgb * k[..., None], a * k
    if halo > 0: r = max(1, round(halo * W / 1920)); b = cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)); base = base * (1 - b[..., None]) + LIN[0] * b[..., None]
    out = base * (1 - a[..., None]) + rgb; return burin.down(out, 1) if u8 else out
def draw(things, cam, L, W, H, ss=2, amb=.05, haze=1e6, casters=True, behind=None, pitch=6.5, lines_from=8., after=None, ao=.22, raw=False):
    w, h = W * ss, H * ss; I, Z, M, T_, F, K, P = _raw(things, cam, L, w, h, amb, haze, casters, pitch, lines_from, ao, w / 1920)
    if behind: behind(M, T_, F, K, cam.row())
    img = cut(M, T_, F, K, P, R, NR, .08, LIN)
    if after: after(*(img, Z, w, h, I)[:after.__code__.co_argcount])
    return img if raw else burin.down(img, ss)
# ------------------------------------------------------------------ beams
@njit(parallel=True, fastmath=True, cache=True)
def _ruled(img, Z, C, S, A, B, wide, tanh, n, k, col, near, stop, tail, fat):
    """n straight lines in the plane that holds the beam and faces us most: at u metres from the lamp the beam is wide + tanh * u to either side"""
    H, W = Z.shape; nx, ny, nz = A[1] * B[2] - A[2] * B[1], A[2] * B[0] - A[0] * B[2], A[0] * B[1] - A[1] * B[0]; wx, wy, wz = S[0] - C[0], S[1] - C[1], S[2] - C[2]; h = wx * nx + wy * ny + wz * nz
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx, dy, dz = C[3] * C[12] + C[6] * sx + C[9] * sy, C[4] * C[12] + C[7] * sx + C[10] * sy, C[5] * C[12] + C[8] * sx + C[11] * sy; l = ln(dx, dy, dz); dx /= l; dy /= l; dz /= l
            den = dx * nx + dy * ny + dz * nz
            if abs(den) < 1e-6: continue
            t = h / den
            if t <= 0 or t > Z[j, i]: continue
            px, py, pz = dx * t - wx, dy * t - wy, dz * t - wz; u = px * A[0] + py * A[1] + pz * A[2]
            if u <= near or u > stop: continue
            hw = wide + tanh * u; q = (px * B[0] + py * B[1] + pz * B[2]) / hw
            if abs(q) >= 1: continue
            f = (q * .5 + .5) * n; r = abs(f - math.floor(f) - .5); one = 2 * hw / n * (C[12] * W) / t                                    # one: samples from line to line
            c = k * clamp((stop - u) / (tail * stop + 1e-6), 0., 1.); half = max(c * .5 * one, min(fat, .42 * one)) if c > 0 else 0.
            a = clamp(half - r * one + .5, 0., 1.) if one > 2.2 else c
            for g in range(3): img[j, i, g] = img[j, i, g] * (1 - a) + col[g] * a
def _across(cam, at, a, along=None): b = np.cross(a, np.asarray(at, float) - cam.eye) if along is None else np.asarray(along, float) - a * (a @ np.asarray(along, float)); return b / np.linalg.norm(b)
def fan(img, Z, cam, at, aim, half=6., n=7, k=.34, near=1.4, stop=60., reg=10, tail=.6, fat=.8, along=None):
    """a beam as n ruled lines that part: half degrees to either side. It lies as it faces us most; with along=(x, y, z) it lies along that instead (a box's axis: then every line of it lands on the box)"""
    a = np.array(aim, float); a /= np.linalg.norm(a); _ruled(img, Z, cam.row(), np.array(at, float), a, _across(cam, at, a, along), .02, math.tan(math.radians(half)), n, k, LIN[reg], near, stop, tail, fat * img.shape[1] / 3840 * 2)
def bar(img, Z, cam, at, aim, wide=1.0, spread=0., n=5, k=.34, near=1.4, stop=60., reg=10, tail=.5, fat=.8):
    """the same as parallel lines: wide metres to either side, spread degrees more"""
    a = np.array(aim, float); a /= np.linalg.norm(a); _ruled(img, Z, cam.row(), np.array(at, float), a, _across(cam, at, a), wide, math.tan(math.radians(spread)), n, k, LIN[reg], near, stop, tail, fat * img.shape[1] / 3840 * 2)
@njit(parallel=True, fastmath=True, cache=True)
def _rim(img, Z, sx, sy, a, b, gap, far, ca, cb):
    H, W = Z.shape
    for j in prange(H):
        for i in range(W):
            z = Z[j, i]
            if z > far: continue
            dx, dy = sx - i, sy - j; l = math.sqrt(dx * dx + dy * dy) + 1e-6; dx /= l; dy /= l; k = 1.
            while k <= b + 1:
                u, v = int(i + dx * k + .5), int(j + dy * k + .5)
                if u < 0 or v < 0 or u >= W or v >= H: break
                if Z[v, u] > z + gap:
                    f = 1. if k <= a else clamp(b + 1 - k, 0., 1.); q = ca if k <= a else cb
                    for c in range(3): img[j, i, c] = img[j, i, c] * (1 - f) + q[c] * f
                    break
                k += 1.
def rim(img, Z, at, wide=2.6, inner=1.6, gap=1., far=1e8, regs=(10, 8)): k = Z.shape[1] / 1920; _rim(img, Z, at[0] * k, at[1] * k, wide * k, (wide + inner) * k, gap, far, LIN[regs[0]], LIN[regs[1]])
# ------------------------------------------------------------------ the black behind them
@njit(parallel=True, fastmath=True, cache=True)
def _night(M, T_, F, C, dens, big, Q):
    """stars, by direction; Q: a planet's edge: unit direction of its middle 3, angular radius (0 none), how bright its rim, the place on its edge where it is brightest (unit vector) 3, how far that runs, how high the warm line of dawn stands there (radians, 0 none)"""
    H, W = M.shape
    for j in prange(H):
        for i in range(W):
            if M[j, i] >= 0: continue
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; l = ln(dx, dy, dz); dx /= l; dy /= l; dz /= l
            if Q[3] > 0:
                a = math.acos(clamp(dx * Q[0] + dy * Q[1] + dz * Q[2], -1., 1.)) - Q[3]
                if a >= 0 and Q[9] > 0:
                    co = clamp(dx * Q[5] + dy * Q[6] + dz * Q[7], -1., 1.); g = Q[9] * math.exp(-(math.acos(co) / Q[8]) ** 2)
                    if a < g: M[j, i] = DAWN; T_[j, i] = .34 + .64 * (1 - a / g); F[j, i] = a * 900.; continue
                if a < 0:
                    co = clamp(dx * Q[5] + dy * Q[6] + dz * Q[7], -1., 1.); g = math.exp(-(math.acos(co) / Q[8]) ** 2); M[j, i] = EARTH; T_[j, i] = Q[4] * math.exp(a / .10) * (.25 + .75 * g); F[j, i] = a * 420.; continue
            if dens <= 0: continue
            az = math.atan2(dx, dy); el = math.asin(clamp(dz, -1., 1.)); g = 26.; gi, gj = math.floor(az * g), math.floor(el * g)
            if h2(gi, gj) < dens and abs(el) < 1.3:
                ex = (gi + .2 + .6 * h2(gi + 7, gj)) / g; ey = (gj + .2 + .6 * h2(gi, gj + 9)) / g; b = h2(gi + 3, gj + 5)
                if math.hypot((az - ex) * math.cos(el), el - ey) < (.55 + 1.25 * b ** 6) * big: M[j, i] = STAR; T_[j, i] = 1. if b > .8 else 0.
def limb(cam, px, py, radius, lean=0.):
    """the direction of the middle of a planet of so many degrees' radius whose edge passes through this place of a 1920 page, level there (or leaning, degrees), with the planet below it"""
    d = toward(cam, px, py); u = cam.u * math.cos(math.radians(lean)) + cam.r * math.sin(math.radians(lean)); u = u - d * (u @ d); u /= np.linalg.norm(u); a = math.radians(radius); return d * math.cos(a) - u * math.sin(a)
def night(stars=.25, size=1., planet=None):
    """-> behind(M, T, F, K, C) for draw. planet: None or dict(at=direction of its middle, radius=degrees, rim=0..1, lit=direction of the brightest place on its edge, run=degrees, dawn=degrees: how high its thin warm line stands there, D and E)"""
    Q = np.zeros(10); n = lambda v: np.array(v, float) / np.linalg.norm(v)
    if planet: Q[:3] = n(planet['at']); Q[3] = math.radians(planet['radius']); Q[4] = planet.get('rim', .6); Q[5:8] = n(planet['lit']); Q[8] = math.radians(planet.get('run', 25.)); Q[9] = math.radians(planet.get('dawn', 0.))
    def behind(M, T_, F, K, C): _night(M, T_, F, C, stars, size * .82 / 1920 / C[12], Q)
    return behind
def save(p, img): p = pathlib.Path(p); p.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(p), img[..., ::-1])
