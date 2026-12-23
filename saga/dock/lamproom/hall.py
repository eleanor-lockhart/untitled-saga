"""R8's place: the lamp room looked at from her end of it. A wall with one door, a floor, a ceiling with ribs, two side walls. Metres; we look along +y. P = (y of the wall, half the door's width, its height, half the room's width, the room's height)"""
import pathlib
import old; old.use('!shift/common', 'shift/lamps')
import glim
MINE = pathlib.Path(__file__).resolve().parent; glim.CACHE = MINE / 'cache'
from glim import *
jitdir(SAGA / 'burin.py', SHIFT / 'lamps/glim.py', __file__)
HWALL, HFLOOR, HSIDE, HCEIL, HFRAME, HLIGHT, HPASS = range(7)
DEEP8 = 4.6                                                                                              # how long the passage behind the door is; at its end there is only light
@njit(fastmath=True)
def rr(x, z, a, b, r): u, v = abs(x) - a + r, abs(z) - b + r; return math.hypot(max(u, 0.), max(v, 0.)) + min(max(u, v), 0.) - r
@njit(fastmath=True)
def hall_sd(x, y, z, P):
    hole = rr(x, z - P[2] * .5 + .02, P[1], P[2] * .5 + .02, .16); w = P[0] - y; d = max(max(w, -w - .30), -hole); m = HWALL                    # a wall .3 thick
    if hole < .10 and w < .3:
        q = max(abs(hole - .035) - .035, abs(w) - .05)                                                    # the frame of the door
        if q < d: d = q; m = HFRAME
    q = z
    if q < d: d = q; m = HFLOOR
    q = P[4] - z; r = abs(y - math.floor(y / 1.1 + .5) * 1.1); q = min(q, max(r - .07, P[4] - .16 - z))
    if q < d: d = q; m = HCEIL
    q = P[3] - abs(x); q = min(q, max(r - .07, P[3] - .14 - abs(x)))
    if q < d: d = q; m = HSIDE
    if y > P[0] - .4:                                                                                     # behind the door a passage with ribs, and at its end the light
        e = min(1.02 - abs(x), 2.62 - z); g = y - P[0] - .55; r = abs(g - clamp(math.floor(g / .95 + .5), 0., 4.) * .95) - .10
        if y > P[0] + .02:
            if e < d: d = e; m = HPASS
        q = max(r, min(.86 - abs(x), 2.42 - z))
        if q < d: d = q; m = HPASS
        q = P[0] + DEEP8 - y
        if q < d: d = q; m = HLIGHT
    return d, m
@njit(fastmath=True)
def hall_ph(x, y, z, m, P):
    if m == HFLOOR: return x * 26
    if m == HWALL: return rr(x, z - P[2] * .5 + .02, P[1], P[2] * .5 + .02, .16) * 34
    if m == HSIDE: return z * 26
    if m == HCEIL: return x * 26
    if m == HLIGHT: return z * 14
    if m == HPASS: return z * 26 if abs(x) > .97 else (x * 26 if z > 2.58 else (abs(x) + z) * 40)
    return (x + z) * 60
tracer('hall', 'hall_sd', 'hall_ph', globals())
