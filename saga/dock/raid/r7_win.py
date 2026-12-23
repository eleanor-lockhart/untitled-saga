"""R7: the great window from behind the keeper; beside it, in the side wall, the door of the lamp room; and outside, near, the block of rooms at the end of the next arm."""
from rk import *
jitdir(SAGA / 'burin.py', LAMPS / 'glim.py', __file__)
WALL, LIP, JAMB, HULL, LEDGE, ROOM, TRUSS = 0, 1, 2, 3, 4, 9, 9 - 1
WX, WZ, HW, HH, RR = -1.98, 1.55, 2.95, 1.06, .44                                                        # the hole in the wall y = 0. Its upper and lower edge are out of the picture, its corners just come in
SX, DY, DZ, DW, DH, DR = 1.10, -1.18, 1.02, .66, 1.10, .26                                                # the side wall x = SX; the hole of the door in it: middle y, z, half width, half height, corners
@njit(fastmath=True)
def hole(a, b, w, h, r): a, b = abs(a) - w + r, abs(b) - h + r; return math.hypot(max(a, 0.), max(b, 0.)) + min(max(a, b), 0.) - r
@njit(fastmath=True)
def r7r_sd(x, y, z, P):
    q = hole(x - WX, z - WZ, HW, HH, RR); d = max(max(abs(y - .15) - .15, -q), x - SX - .02); m = WALL; t = max(abs(q - .035) - .045, abs(y + .02) - .06)
    if t < d: d = t; m = LIP
    t = max(max(abs(x - SX - .13) - .13, .05 - hole(y - DY, z - DZ, DW, DH, DR)), y - .2)
    if t < d: d = t; m = WALL
    return d, m
@njit(fastmath=True)
def r7d_sd(x, y, z, P): p = hole(y - DY, z - DZ, DW, DH, DR); return min(max(abs(p - .045) - .045, abs(x - SX - .10) - .15), max(abs(p - .125) - .030, abs(x - SX + .01) - .035)), JAMB             # the frame of the door: a deep one, and a thinner one round it
@njit(fastmath=True)
def r7r_ph(x, y, z, m, P):
    if m == JAMB: return hole(y - DY, z - DZ, DW, DH, DR) * 150 + x * 90
    if m == WALL and x > SX - .03: return hole(y - DY, z - DZ, DW, DH, DR) * 60
    return hole(x - WX, z - WZ, HW, HH, RR) * 95
tracer('r7r', 'r7r_sd', 'r7r_ph', globals()); tracer('r7d', 'r7d_sd', 'r7r_ph', globals())
FLOORH, NF, PW, PH, PR = 2.56, 5, 2.25, 1.02, .30                                                        # storeys; half the width and height of a pane, its corners
def storey(k): return (k - (NF - 1) / 2) * FLOORH
@njit(**J)
def pane(x, z): return hole(x, z, PW, PH, PR)
@njit(fastmath=True)
def r7b_sd(x, y, z, P):
    """the block, its middle at the origin, its panes on the -y side"""
    k = clamp(math.floor(z / FLOORH + NF * .5), 0., NF - 1.); zz = z - (k - (NF - 1) * .5) * FLOORH; HB = NF * FLOORH * .5 + .25; q = pane(x, zz)
    d = box(x, y, z, 2.95, 3.4, HB, .35); d = max(d, -max(q, -(y + 6.))); m = HULL
    t = max(abs(q - .10) - .10, abs(y + 3.45) - .12)
    if t < d: d = t; m = LEDGE
    u = z - FLOORH * .5 - FLOORH * math.floor((z - FLOORH * .5) / FLOORH + .5); t = box(x, y + .05, u, 3.16, 3.60, .07, .03); t = max(t, abs(z) - HB)
    if t < d: d = t; m = LEDGE
    t = box(abs(x) - 2.84, y + 3.30, z, .13, .28, HB + .2, .04)
    if t < d: d = t; m = LEDGE
    t = min(box(x, y, z - HB - .28, 1.9, 2.4, .32, .06), cap(x, y, z, .9, 0., HB, .9, 0., HB + 2.3, .07, .03)); t = min(t, cap(x, y, z, -1.2, .4, HB, -1.2, .4, HB + 1.4, .05, .03))
    if t < d: d = t; m = LEDGE
    v = z + HB; W = 1.15; t = math.hypot(max(abs(abs(x) - W) - .13, 0.), max(abs(abs(y) - W) - .13, 0.)); s = v - 2.3 * math.floor(v / 2.3 + .5); t = min(t, math.hypot((abs(x) - W * 2 * abs(s) / 2.3) * .7, max(abs(abs(y) - W) - .1, 0.)) - .10); t = max(t, v)      # the arm it sits on, going down
    if t < d: d = t; m = TRUSS
    return d * .92, m
@njit(fastmath=True)
def r7b_ph(x, y, z, m, P): return z * 21 if m == HULL else (z + x * .5) * 34
tracer('r7b', 'r7b_sd', 'r7b_ph', globals())
@njit(fastmath=True)
def cell_sd(x, y, z, P):
    """one room behind a pane: a box without a front, a rail along its back, a door at one side"""
    d = max(box(x, y - .05, z, PW + .25, 1.35, PH + .25, .05), -box(x, y + 1., z, PW + .05, 2.2, PH + .05, .05)); t = math.hypot(y - 1.05, z + .22) - .03; d = min(d, max(t, abs(x) - PW)); t = box(x - 1.55, y - 1.12, z + .08, .40, .10, .92, .03); d = min(d, max(t, -box(x - 1.55, y - 1.0, z + .08, .33, .3, .85, .02))); return d, ROOM
@njit(fastmath=True)
def cell_ph(x, y, z, m, P): return (z + .3 * y) * 24
tracer('cell', 'cell_sd', 'cell_ph', globals())
