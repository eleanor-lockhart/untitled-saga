"""The tug of the film: ../../designs/round2/field/tug.py with the parts the story needs. Metres, its own axes: x forward (the nose), y across (left is +), z up.

    A = state(arm=1., yaw=0., pitch=-.35, hood=0., lit=1., left=1., right=1., crew=1., load=1., tanks=(1., 1., 1.), spin=0.)      a float64 array, NA long; every number that moves
        arm         0 folded, 1 closed on a load, 2 wide open; a pair (left arm, right arm) moves them apart
        yaw, pitch  the lamp, radians, in the tug's axes (aim(tug_at, tug_rot, target) works them out)
        hood        0 open .. 1 shut. An iron lid that comes DOWN over the mouth of the drum, as an eyelid does; the last light to go is a slit along the bottom.
                    1.09 m of travel: an inch of light is .96; a slit that can be seen in a wide is about .88
        lit         how much of the drum's glass is full of F: 0 the hand lamp is not in there, 1 it is. (Between: it fills from the middle outward)
        left, right the two windows of the cab: 1 lit (E), 0 dark.       crew  1 somebody sits at the left one, 0 nobody
        load        1 the cage of tanks is in its hands, 0 it is not.    spin  the cage turned about its own long axis, radians
        tanks       each 0 dark .. 1 shining E from inside: (the tug's right, the middle, the tug's left). It fills from the middle outward
    tugx(x, y, z, A) -> (d, m)               the whole thing, load and all. Multiply d by .88 when you walk it
    both(x, y, z, A, P) -> (d, m)            and a small figure: P = props.stance(...) IN THE TUG'S AXES; its materials are MINI0 + props' own
    loose(x, y, z, A) -> (d, m)              the load alone, in ITS axes (x long), with the same materials and tanks: for when it has been let go. At the grip its middle is LOAD and its
                                             axes, in the tug's, are x = (0, 1, 0), y = (-1, 0, 0), z = (0, 0, 1) (LOAD_AXES)
    shine(m, x, y, z, vx, vy, vz, A) -> tone what shines by itself: 0..1 up its own ramp, or -1 if outside light decides. (v: the ray, in the same axes.) For the tanks take max(shine, outside light held to CAP[m]).
    loose_shine(...)                         the same for `loose`
    phase(x, y, z, nx, ny, nz, m)            engraved lines fixed to the form.      tables(size=64, off=0) -> (ramps, nr, own) for burin.engrave
    RAMP[m] registers dark to light; OWN the materials that shine; CAP[m] the most that outside light may do to a material (tone 0..1)

THE LAMP. LAMP is the middle of the drum. Its light starts there and must ignore everything within NEAR (1.0 m) of it, or the drum shadows it. The hood does not cast its own shadow for you: cut the beam yourself,
    slot(hood, half) -> (lo, hi)  degrees above the lamp's axis between which light still leaves (a lid coming down cuts the beam from the top);   left_over(hood) -> 0..1 how much light that is
    lamp_axes(yaw, pitch) -> aim, up, side  unit vectors in the tug's axes;   inside(yaw, pitch) -> where the middle of the hand lamp's glass sits (its ring, where the hand is, .235 above)
THE ROOF. The head is flat on top: z = ROOF from x 1.2 to 4.3, y -2.2 to 2.2. STAND is the place by the bracket, within arm's reach of the drum; FACE the yaw (degrees, for props.stance) that looks at the lamp.
    In the right side of the drum, at the back, is a port: that is where the hand lamp goes in and comes out, and some of its light gets out there too (Y.glow_at(inside in the world, 1.1, 1.5, 15, .12) casts it with the right shadow).
SIZES. 15.6 m long without its load, 18.5 with; 17 across the elbows; 10 high. A sphere of 13.2 m round (0, 0, 0) holds it all.

For a whole tug in your picture without writing a renderer: `ykit.over` in this folder draws it (lit, shadowed, engraved, with depth) on top of a picture you already have."""
import sys, math, pathlib
_H = pathlib.Path(__file__).resolve().parent; ROOT = _H.parents[2]
for _p in (str(ROOT / 'saga'), str(_H.parent / 'common')):
    if _p not in sys.path: sys.path.insert(0, _p)
import numpy as np
from numba import njit
from burin import ln, clamp, smin, smax, box, cyl, cap, h2, ell
import props
from props import handlamp, mini, stance, MINI_RAMPS
_load = props.load
HULL, PATCH, DARK, ARM, JAW, GLASS, CASE, BULB, POD, FENDER, BLIND, BLANK, HOOD, LIRON, LGLASS, STEEL, TANK0, TANK1, TANK2 = range(19); MINI0 = 20
RAMP = {HULL: [0, 1, 2, 8, 9, 10], PATCH: [0, 1, 2, 14, 14], DARK: [0, 1, 2], ARM: [0, 1, 2, 14, 14], JAW: [0, 1, 8, 9, 10], GLASS: [14, 14], CASE: [0, 1, 8, 9], BULB: [15, 15], POD: [0, 1, 2, 8, 9], FENDER: [0, 1, 2, 2],
        BLIND: [0, 0, 1, 2], BLANK: [0, 1, 2, 8], HOOD: [0, 1, 8, 9], LIRON: [0, 1, 8], LGLASS: [15, 15], STEEL: [0, 1, 2, 8, 9], TANK0: [0, 1, 2, 2, 14], TANK1: [0, 1, 2, 2, 14], TANK2: [0, 1, 2, 2, 14], **{MINI0 + k: v for k, v in MINI_RAMPS.items()}}
OWN = [GLASS, BULB, LGLASS, MINI0 + props.LGLASS]; CAP = {PATCH: .77, ARM: .77, HULL: .93, TANK0: .74, TANK1: .74, TANK2: .74, STEEL: .74}
AL, AR, YAW, PITCH, LID, LIT, WL, WR, CREW, HELD, T0, T1, T2, SPIN = range(14); NA = 14
LAMP = (4.55, 1.35, 5.45); LOAD = (5.9, 0., -2.0); LOAD_AXES = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]]); POST = 6.9; LEN = 15.6; NEAR = 1.0
ROOF = 4.70; STAND = (3.62, .60, ROOF); FACE = -51.; LIDR = .80; MOUTH = .52
def state(arm=1., yaw=0., pitch=-.35, hood=0., lit=1., left=1., right=1., crew=1., load=1., tanks=(1., 1., 1.), spin=0.):
    a = arm if isinstance(arm, (tuple, list)) else (arm, arm); return np.array([a[0], a[1], yaw, pitch, hood, lit, left, right, crew, load, *tanks, spin], np.float64)
def edge(hood): return .56 - 1.09 * hood                                                       # height of the lid's lower edge over the axis of the drum
def slot(hood, half): return -half, half * min(max(edge(hood) / MOUTH, -1.), 1.)
def left_over(hood): c = min(max(edge(hood) / MOUTH, -1.), 1.); return 1 - (math.acos(c) - c * math.sqrt(1 - c * c)) / math.pi
def lamp_axes(yaw, pitch):
    c, s, p, q = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch); return np.array([c * p, s * p, q]), np.array([-c * q, -s * q, p]), np.array([-s, c, 0.])
def inside(yaw=0., pitch=-.35): a, u, l = lamp_axes(yaw, pitch); return np.array(LAMP) - .30 * a - .10 * l
def lamp_at(tug_at, tug_rot): return np.array(tug_at, float) + np.array(LAMP) @ np.asarray(tug_rot)
def aim(tug_at, tug_rot, target):
    """lamp yaw and pitch, and the unit direction in the world, that point the lamp at something. tug_rot: rows are the tug's x, y, z axes"""
    v = np.array(target, float) - lamp_at(tug_at, tug_rot); v /= np.linalg.norm(v); a, b, c = np.asarray(tug_rot) @ v; return math.atan2(b, a), math.asin(c), v
def tables(size=64, off=0):
    r = np.zeros((size, 8), np.int64); n = np.full(size, 2, np.int64); o = np.zeros(size, np.int64)
    for k, v in RAMP.items(): r[off + k, :len(v)] = v; n[off + k] = len(v)
    o[[off + k for k in OWN]] = 1; return r, n, o
@njit(fastmath=True)
def beam(x, y, z, ax, ay, az, bx, by, bz, w, h, r):
    """a box-section arm from a to b: w its half-width across, h its half-depth (nearest to z)"""
    ux, uy, uz = bx - ax, by - ay, bz - az; L = ln(ux, uy, uz); ux /= L; uy /= L; uz /= L
    sx, sy = -uy, ux; n = math.sqrt(sx * sx + sy * sy) + 1e-9; sx /= n; sy /= n; tx, ty, tz = -sy * uz, sx * uz, sy * ux - sx * uy
    px, py, pz = x - (ax + bx) * .5, y - (ay + by) * .5, z - (az + bz) * .5
    return box(px * ux + py * uy + pz * uz, px * sx + py * sy, px * tx + py * ty + pz * tz, L * .5, w, h, r)
@njit(fastmath=True)
def hyp2(a, b): return math.sqrt(a * a + b * b)
@njit(fastmath=True)
def loose(x, y, z, A): d, m = _load(x, y, z); return d, STEEL if m == 0 else TANK0 + m - 1
@njit(fastmath=True)
def drum(x, y, z, A):
    """the lamp: a drum with a glass in its mouth and a port in its right side, at the back (the hand lamp goes in there), on one stout arm that has been bent and left, and a lid on two pivots"""
    c, s = math.cos(A[YAW]), math.sin(A[YAW]); u0, w = x * c + y * s, -x * s + y * c; aw = abs(w); m = CASE
    d = min(cap(u0, w, z, -.10, .30, -.72, -.20, 1.12, -.42, .10, .085), cap(u0, w, z, -.20, 1.12, -.42, 0., .93, 0., .085, .075)); d = min(d, cyl(u0 + .10, w - .28, z + .75, .34, .05, .02))
    c, s = math.cos(A[PITCH]), math.sin(A[PITCH]); u, h = u0 * c + z * s, -u0 * s + z * c; rr = hyp2(w, h); g = max(abs(u + .30) - .17, abs(h - .05) - .25)
    t = max(max(rr - .50 - .15 * clamp(u + .3, 0., .65), abs(u + .045) - .475) * .95, min(.45 + .07 * clamp((u + .05) / .15, 0., 1.) - rr, u + .47)) if u > -.47 else max(rr - .50, abs(u + .045) - .475); t = max(t, -max(g, w + .1))
    t = min(t, max(max(abs(g - .025) - .025, abs(rr - .50) - .045), w + .1))
    if t < d: d = t
    t = ell(u - .09, w, h, .20, .505, .505)
    if t < d: d = t; m = BULB if rr < .53 * A[LIT] else BLANK
    e = .56 - 1.09 * A[LID]; q = e / LIDR; p = math.sqrt(1 - q * q); r = math.sqrt(u * u + rr * rr); s1 = p * h - q * u; cc, ss = p * -.1736 - q * .9848, q * -.1736 + p * .9848; s2 = ss * u - cc * h      # from its lower edge back over the top, 100 degrees
    t = max(max(abs(r - LIDR) - .03, -s1), -s2); t = min(t, max(max(abs(r - LIDR - .01) - .055, -s1), s1 - .09)); t = min(t, cyl(u, h, aw - .81, .14, .07, .02))
    if t < d: d = t; m = HOOD
    if A[LIT] > 0:
        t, k_ = handlamp(w + .10, u + .30, h, 0.)
        if t < d: d = t; m = LIRON + k_
    return d, m
@njit(fastmath=True)
def tugx(x, y, z, A):
    bd = box(x + .85, y, z - .8, 10.25, 10.2, 6.6, .1)
    if bd > 3.: return bd, HULL
    ay = abs(y); left = y > 0
    # ---- the slab: two blocks with a dark waist between them, corners knocked off
    d = 1e9; m = HULL
    t = box(x + 1.6, y, z, 3.5, 3.3, 2.6, .25); t = max(t, (ay + abs(z) - 5.0) * .7071)
    q = box(x + 6.6, y, z + .15, 1.35, 3.5, 2.75, .25); q = max(q, (ay + abs(z + .15) - 5.3) * .7071)
    d = min(t, q)
    if d == t:
        if left and x > -4.1 and x < -1.3 and z > -1.75 and z < 1.75 and ay > 3.: m = PATCH                       # a door that came off something else
        elif not left and x > -2.2 and x < 1.2 and z > -.2 and ay > 3.: m = PATCH
        elif not left and z > 2.2 and x < -2.6: m = PATCH
    t = box(x + 5.2, y, z, .5, 2.8, 2.1, .1)
    if t < d: d = t; m = DARK
    # ---- the head: a tall forehead, eyes set low and wide, the face leaning over the work
    q = ((x - 4.35) - (z - 2.2) * .30) * .958; v = ((z - 2.2) + (x - 4.35) * .30) * .958                          # q ahead of the face, v up it
    if x > -2.5 and z > -2.5:
        t = max(box(x - 2.3, y, z - 2.35, 3.6, 2.75, 2.35, .75), q); t = smax(t, (-(x - .2) * .5 + (z - 4.3)) * .894, .4)   # the nape slopes away
        t = max(t, -box(q, ay - 1.32, v + .42, .42, 1.02, .92, .30))
        if t < d: d = t; m = HULL
        t = box(q + .42, ay - 1.32, v + .42, .10, .98, .88, .28)
        if t < d:
            d = t; m = GLASS if (A[WL] if left else A[WR]) > .5 else BLIND
            if left and A[CREW] > .5 and m == GLASS and min(hyp2(y - 1.55, v + .52) - .21, max(hyp2(y - 1.55, v + 1.22) - .44, v + .86)) <= 0: m = DARK      # somebody is in there
        t = box(q + .02, y, v - .78, .34, 2.55, .13, .1)                                                          # a gutter over the eyes: a brow
        if t < d: d = t; m = PATCH
        t = box(x - 1.4, y + .9, z - 4.75, .75, .75, .22, .1)                                                     # hatch
        if t < d: d = t; m = DARK
    # ---- fenders on the chest
    t = cyl(z + 1.75, ay - 1.45, x - 2.5, .98, .95, .35)
    if t < d: d = t; m = FENDER
    # ---- shoulders, arms, hands. The left arm is newer than the right
    a = A[AL] if left else A[AR]
    if a >= 1: k = a - 1; ex, ey, ez, wx, wy, wz = 2.7 - .6 * k, 7.9 + .9 * k, -.5 + .5 * k, 5.9 + 1.4 * k, 7.75 + 1.1 * k, -2. + .3 * k
    else: k = 1 - a; ex, ey, ez, wx, wy, wz = 2.7 - 5.6 * k, 7.9 - 2.4 * k, -.5 - 1.1 * k, 5.9 - 3.4 * k, 7.75 - 2.9 * k, -2. - 1.3 * k
    if ay > 2.2:
        t = cyl(x - .5, z + .9, ay - 3.6, 1.25, .75, .15)
        if t < d: d = t; m = DARK
        t = beam(x, ay, z, .5, 3.9, -.9, ex, ey, ez, .48, .62, .12); t = min(t, beam(x, ay, z, ex, ey, ez, wx - .1, wy, wz + .1, .36, .46, .1)); mm = ARM if left else POD
        if t < d: d = t; m = mm
        t = min(cyl(x - ex, ay - ey, z - ez, .72, .8, .12), cap(x, ay, z, -1.4, 3.5, -1.9, ex - 1.1, ey - 1.4, ez - .35, .17, .17))
        if t < d: d = t; m = DARK
        hx, hy, hz = x - wx, ay - wy, z - wz                                                                       # the hand: a palm, and two fingers shut on the post
        g = .92 + .55 * min(abs(a - 1), 1.)
        t = box(hx, hy, hz, 1.35, .38, .70, .12); t = min(t, box(abs(hx) - g - .22, hy + .95, hz, .24, .95, .56, .08)); t = min(t, box(abs(hx) - g + .22, hy + 1.68, hz, .48, .22, .56, .08))
        if t < d: d = t; m = JAW
    # ---- braking engines, high, wide and toed out. One has been replaced with a bigger one
    if x < 1 and ay > 2:
        r = 1.42 if left else 1.12; px, py, pz = x + 5.4, ay - 4.9, z - 2.5; c, s = .966, .259; u, w = px * c + py * s, -px * s + py * c
        t = max(cyl(w, pz, u, r, 2.3, .28), -cyl(w, pz, abs(u) - 2.3, r - .3, .5, .05)); mm = PATCH if left and abs(u) < 1.2 else POD
        if t < d: d = t; m = mm
        t = beam(x, ay, z, -5.9, 2.6, 1.5, -5.4, 4.9, 2.5, .8, .4, .1)
        if t < d: d = t; m = DARK
    # ---- what pushes
    if x < -6:
        rr = math.sqrt((ay - 1.65) ** 2 + (z + .4) ** 2); t = max(abs(rr - 1.0 - .22 * (-7.9 - x)) * .97 - .1, abs(x + 8.55) - .85)
        if t < d: d = t; m = POD
    # ---- an aerial, and the lamp
    t = cap(x, y, z, 1.9, -1.9, 4.5, 1.6, -2.1, 7.1, .05, .03)
    if t < d: d = t; m = CASE
    t = ln(x - LAMP[0], y - LAMP[1], z - LAMP[2]) - 1.16
    if t < d:
        if t > .4: d = t + .06; m = HOOD
        else:
            t, k = drum(x - LAMP[0], y - LAMP[1], z - LAMP[2], A)
            if t < d: d = t; m = k
    # ---- what it carries
    if A[HELD] > .5:
        px, pz = -(x - LOAD[0]), z - LOAD[2]; c, s = math.cos(A[SPIN]), math.sin(A[SPIN]); t, k = _load(y, px * c + pz * s, -px * s + pz * c)
        if t < d: d = t; m = STEEL if k == 0 else TANK0 + k - 1
    return d, m
@njit(fastmath=True)
def both(x, y, z, A, P):
    d, m = tugx(x, y, z, A); t, k = mini(x, y, z, P); return (t, MINI0 + k) if t < d else (d, m)
@njit(fastmath=True)
def _tank(f, l): return .75 + .249 * clamp(1.5 * (f - 1.05 * (1 - l)) + .06, 0., 1.)                                     # f: 1 where the ball faces us, 0 at its rim. Below .75 it is a dark ball (0 1 2); above, E is cut into it from the middle outward, and its rim stays in lines
@njit(fastmath=True)
def shine(m, x, y, z, vx, vy, vz, A):
    if m == GLASS or m == BULB or m == LGLASS or m == MINI0 + 13: return 1.
    if m >= TANK0 and m <= TANK2:
        l = A[T0 + m - TANK0]
        if l <= 0: return -1.
        return _tank(clamp(-((x - LOAD[0]) * vx + (y - 3.7 * (m - TANK1)) * vy + (z - LOAD[2]) * vz) / 1.82, 0., 1.), l)
    return -1.
@njit(fastmath=True)
def loose_shine(m, x, y, z, vx, vy, vz, A):
    if m < TANK0 or m > TANK2 or A[T0 + m - TANK0] <= 0: return -1.
    return _tank(clamp(-((x - 3.7 * (m - TANK1)) * vx + y * vy + z * vz) / 1.82, 0., 1.), A[T0 + m - TANK0])
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m):
    if m == HULL or m == PATCH: return z * 3.4 + .25 * x if abs(nz) < .75 else y * 3.4
    if m == POD: return x * 3.4
    if m >= STEEL and m <= TANK2: return y * 3.4
    if m >= MINI0: return z * 22. + x * 4.
    return z * 5 + x * .7
@njit(fastmath=True)
def loose_phase(x, y, z, nx, ny, nz, m): return x * 3.4
