"""The cargo tug, one distance field in metres, in its own axes: x forward (the nose), y across (left is +), z up.

    tug(x, y, z)              -> (distance, material)      arms closed on a load; this is the one to import
    tug_pose(x, y, z, A)      -> the same with A = (arm: 1 closed on a load, 0 folded, 2 wide open; lamp yaw, lamp pitch in radians)

15.6 m long without a load (x from -9.4 to 6.2), 17 m across the elbows, 9.5 m high with its lamp. The slab body is about x -8 to 2.
LAMP is the one kept light, on a crooked bracket over the left eye: (4.55, 1.35, 5.45). It looks forward and a little down.
LOAD is where the middle of a held container sits: (5.9, 0, -2.0), the container's long axis across the tug (along y), its end posts at y = +-6.9 (each ends in a disc, and the fingers
close behind the disc).
RAMP gives registers dark to light for each material; OWN are the ones that shine by themselves.

Why it is this shape. It pushes its load through the load's middle, so the load rides in front, against two fenders on the chest. The pilot has to
see the grip, so the head stands above the load and its face leans down over it. The load is taken by the posts at its two ends, as a rolling pin is.
The two braking engines ride high and wide, toed out, so that their breath goes past the head and over the load."""
import sys, math, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import numpy as np
from numba import njit
from burin import ln, clamp, smin, smax, box, cyl, cap, h2
HULL, PATCH, DARK, ARM, JAW, GLASS, CASE, BULB, POD, FENDER = range(10)
RAMP = {HULL: [0, 1, 2, 8, 9, 10], PATCH: [0, 1, 2, 14, 14], DARK: [0, 1, 2], ARM: [0, 1, 2, 14, 14], JAW: [0, 1, 8, 9, 10], GLASS: [14, 14], CASE: [0, 1, 8, 9], BULB: [15, 15], POD: [0, 1, 2, 8, 9], FENDER: [0, 1, 2, 2]}
OWN = [GLASS, BULB]
LAMP = (4.55, 1.35, 5.45); LOAD = (5.9, 0., -2.0); POST = 6.9; LEN = 15.6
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
def tug_pose(x, y, z, A):
    bd = box(x + 1.5, y, z - .8, 9.6, 10.2, 6.6, .1)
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
        if t < d: d = t; m = GLASS if not left or min(hyp2(y - 1.55, v + .52) - .21, max(hyp2(y - 1.55, v + 1.22) - .44, v + .86)) > 0 else DARK      # somebody is in there
        t = box(q + .02, y, v - .78, .34, 2.55, .13, .1)                                                          # a gutter over the eyes: a brow
        if t < d: d = t; m = PATCH
        t = box(x - 1.4, y + .9, z - 4.75, .75, .75, .22, .1)                                                     # hatch
        if t < d: d = t; m = DARK
    # ---- fenders on the chest
    t = cyl(z + 1.75, ay - 1.45, x - 2.5, .98, .95, .35)
    if t < d: d = t; m = FENDER
    # ---- shoulders, arms, hands. The left arm is newer than the right
    a = A[0]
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
    # ---- the lamp, on a bracket that has been bent and left
    lx, ly, lz = x - LAMP[0], y - LAMP[1], z - LAMP[2]
    t = min(cap(x, y, z, 2.6, 1.75, 4.5, 3.0, 1.5, 5.75, .13, .12), cap(x, y, z, 3.0, 1.5, 5.75, 4.2, 1.35, 5.45, .12, .12)); t = min(t, cap(x, y, z, 1.9, -1.9, 4.5, 1.6, -2.1, 7.1, .05, .03))
    if t < d: d = t; m = CASE
    c, s = math.cos(A[1]), math.sin(A[1]); u, w = lx * c + ly * s, -lx * s + ly * c; c, s = math.cos(A[2]), math.sin(A[2]); u, h = u * c + lz * s, -u * s + lz * c
    rr = math.sqrt(w * w + h * h); t = max(max(rr - .52 - .16 * clamp(u + .3, 0., .6), abs(u + .1) - .55) * .95, -max(rr - .52, .1 - u))
    if t < d: d = t; m = CASE
    t = ln(lx, ly, lz) - .42
    if t < d: d = t; m = BULB
    return d, m
@njit(fastmath=True)
def tug(x, y, z): return tug_pose(x, y, z, (1., 0., -.35))
