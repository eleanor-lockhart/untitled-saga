"""R6: the great stair, from the top. y runs down it, away from us. Two flights side by side with a well between them; at the bottom of each a doorway, a passage behind it in white light; rails along the well."""
from rk import *
jitdir(SAGA / 'burin.py', LAMPS / 'glim.py', __file__)
TREAD, WALL, SIDE, RAIL, DEEP, GATE, RIB, SILL = 0, 1, 2, 3, 4, 9, 7, 8
RUN, RISE = .30, .21; SLOPE = math.atan2(RISE, RUN); CS, SN = math.cos(SLOPE), math.sin(SLOPE)
XW, XO, FILE = 2.70, 4.30, 3.48                                                                          # the well's edge, the outer wall, where the files walk
END, UNDER = 23.4, 5.0                                                                                   # where the stair ends; how far under it the back of the well is
DOORW, DOORH, FAR = .74, 2.55, 7.5                                                                       # a doorway: half its width, its height; how deep the passage behind it is
@njit(fastmath=True)
def stair(y): return -RISE / RUN * y + RISE                                                              # the line over the edges of the steps
FLOOR = -RISE / RUN * (END + .3) + RISE - RISE                                                            # the level place at the bottom
@njit(fastmath=True)
def well_sd(x, y, z, P):
    ax = abs(x); p = (z + RISE / RUN * y - RISE) * CS; d = 1e9; m = TREAD
    # the flights
    lo = max(XW - ax, ax - XO - .5); s = max(p, -(p + .52))
    if max(s, lo) > .2: t = max(s, lo) if min(s, lo) < 0 else math.hypot(max(s, 0.), max(lo, 0.)); mm = TREAD
    else:
        k = math.floor(y / RUN); t = 1e9
        for j in range(-1, 2): qx, qz = abs(y - (k + j + .5) * RUN) - RUN * .5, z + (k + j) * RISE; t = min(t, math.hypot(max(qx, 0.), max(qz, 0.)) + min(max(qx, qz), 0.))
        t = max(max(t, -(p + .52)), lo); mm = SIDE if (lo > -.012 or p < -.30) else TREAD
    if y < END + .4 and t < d: d = t; m = mm
    # what they could hold on to
    if ax < XW + 1. and p < 1.6:
        t = math.hypot(ax - XW - .07, p - .95 * CS) - .034; u = y - .90 * math.floor(y / .90 + .5); q = max(math.hypot(ax - XW - .07, u * CS) - .022, max(p - .95 * CS, -p - .1)); t = min(t, q); t = min(t, math.hypot(ax - XW - .07, p - .50 * CS) - .014)
        if y < END and t < d: d = t; m = RAIL
    # the walls outside, with ribs
    t = XO - ax
    if y < END + 3.6 and t < d: d = t; m = WALL
    u = y - 1.2 - 2.4 * math.floor((y - 1.2) / 2.4 + .5); t = max(max(abs(u) - .13, XO - .24 - ax), y - END - 3.6)
    if t < d: d = t; m = RIB
    # the back of the well, and beams across it
    t = max(p + UNDER, y - END - 3.6)
    if t < d: d = t; m = DEEP
    v = y - 3.6 * math.floor(y / 3.6 + .5); t = max(math.hypot(v * CS, p + UNDER - .1) - .34, max(ax - XO, y - END - 3.6))
    if t < d: d = t; m = RIB
    # the bottom: a level place, the wall behind it, and in it a doorway for each file
    g = z - FLOOR; t = max(g, ax - XO)
    if y > END - 1.: t = max(t, END - y) if y < END else t; d, m = (t, TREAD) if t < d else (d, m)
    u = abs(ax - FILE); hole = max(u - DOORW, g - DOORH); t = max(abs(y - END - 3.75) - .15, -hole)
    if t < d: d = t; m = WALL
    t = max(abs(hole - .09) - .09, abs(y - END - 3.6) - .12)
    if t < d: d = t; m = RIB
    if y > END + 3.75:                                                                                   # the passage, and the light at the end of it
        t = min(DOORW + .25 - u, DOORH + .15 - g)
        if t < d: d = t; m = SILL
        t = END + 3.6 + FAR - y
        if t < d: d = t; m = GATE
    return d, m
@njit(fastmath=True)
def well_ph(x, y, z, m, P):
    if m == TREAD: return (y + z * .9) * 40
    if m == DEEP: return x * 15 + .5
    if m == WALL: return (z + RISE / RUN * min(y, END + 3.5)) * 26                                        # (level on the far wall)
    if m == SIDE: return (z + RISE / RUN * y) * 60
    if m == GATE: return x * 14
    if m == SILL: return y * 7
    return (z * .6 + x + y) * 40
tracer('well', 'well_sd', 'well_ph', globals())
