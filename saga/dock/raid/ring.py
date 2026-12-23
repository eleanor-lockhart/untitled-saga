"""R4, R13: the great bearing seen along its axis (y, away from us; the middle at 0, 0, 0). Metres. The same seam as in seam.py: inside it the ring that stands still, outside it the one that turns, bolt heads, warm light in between; behind it the arms go round, and in the middle are the warm windows of the hub.
P: cos, sin of the turn; the length of the passage toward us (0: none); how much of the inner floor there is"""
from rk import *
jitdir(SAGA / 'burin.py', LAMPS / 'glim.py', __file__)
RF, RS, RT = 3.26, 3.52, 4.50                                                                            # the floor they stand on; the seam; the outer edge
FACE = -.50                                                                                              # y of the two faces turned to us
NB = 72                                                                                                  # bolt heads
STILL_, LIP, TURNS, BOLT, GLOW, ARM, BOSS, PANE, RIB, BACK = range(10)                                    # ten and no more: the soldiers' materials begin at SET + 10
@njit(**J)
def bx2(a, b, a0, a1, b0, b1): p, q = abs(a - (a0 + a1) * .5) - (a1 - a0) * .5, abs(b - (b0 + b1) * .5) - (b1 - b0) * .5; return math.hypot(max(p, 0.), max(q, 0.)) + min(max(p, q), 0.)
@njit(fastmath=True)
def ring_sd(x, y, z, P):
    r = math.hypot(x, z) + 1e-9; m = STILL_; d = 1e9
    a, b = x * P[0] - z * P[1], x * P[1] + z * P[0]                                                       # the turning frame: clockwise as we see it
    # what stands still
    if r > 2.4:
        g = math.atan2(x, z); s = 2 * math.pi / 24; v = (g - s * math.floor(g / s + .5)) * r; d = bx2(r, y, RF, RS - .03, FACE, 1.2); d = max(d, -max(max(abs(v) - .012, y - FACE - .025), RF + .04 - r))
        t = bx2(r, y, RF - .035, RF + .035, FACE - .03, FACE + .10) - .006; d = min(d, t)
        t = bx2(r, y, RS - .085, RS - .016, FACE - .045, 0.) - .003
        if t < d: d = t; m = LIP
        # what turns
        t = bx2(r, y, RS + .016, RS + .085, FACE - .045, 0.) - .003
        if t < d: d = t; m = LIP
        t = bx2(r, y, RS + .06, RT - .16, FACE, .8)
        if t < d: d = t; m = TURNS
        t = bx2(r, y, RT - .27, RT - .19, FACE - .05, 0.) - .004
        if t < d: d = t; m = TURNS
        h = math.atan2(a, b); s = 2 * math.pi / 36; v = (h - s * math.floor(h / s + .5)) * r; t = max(abs(v) - .205, bx2(r, y, RT - .22, RT + .06, FACE - .02, .5))
        if t < d: d = t; m = TURNS
        s = 2 * math.pi / NB; n = math.floor(h / s + .5); v = (h - s * n) * r; w = r - (RS + .245); q = math.hypot(v, w); t = max(q - .118, abs(y - FACE + .008) - .016)
        if t < d: d = t; m = BOLT
        if q < .2:
            e = h2(n % NB, 3.) * 1.047; c, f = math.cos(e), math.sin(e); p, o = abs(v * c + w * f), abs(w * c - v * f); t = max(max(p, p * .5 + o * .866) - .085, abs(y - FACE + .055) - .045)
            if t < d: d = t; m = BOLT
        t = bx2(r, y, RS - .012, RS + .012, FACE - .01, .1)
        if t < d: d = t; m = GLOW
    else: d = 2.6 - r
    # behind it: the arms go round, the hub with its windows does too
    if y > .8 or r < 3.2:
        s = 2 * math.pi / 3; h = math.atan2(a, b); e = h - s * math.floor(h / s + .5); u, v = abs(r * math.sin(e)), r * math.cos(e); w = abs(y - 5.4); W = .62; seg = 1.30; q = abs(v - seg * math.floor(v / seg + .5))       # three of them, open lattice, as in common/station.py: four chords, a zigzag, a frame at each bay
        t = math.hypot(max(abs(u - W) - .085, 0.), max(abs(w - W) - .085, 0.)) - .012; t = min(t, math.hypot((u - W * 2 * q / seg) * .72, max(abs(w - W) - .03, 0.)) - .062); t = min(t, max(max(abs(u - W * .5) - W * .5, abs(w - W) - .05), q - .050)); t = max(t, .9 - v)
        if t < d: d = t; m = ARM
        q = r - .40 * math.floor(r / .40 + .5); t = min(6.5 - y, max(abs(q) - .035, 6.40 - y)); t = max(t, r - 5.2)       # the wall behind it all, so that whoever stands before it has an outline
        if t < d: d = t; m = BACK
        t = max(r - 1.28, abs(y - 5.2) - .55); t = min(t, max(abs(r - 1.12) - .055, abs(y - 4.62) - .09)); t = min(t, max(r - .42, abs(y - 4.62) - .20))
        if t < d: d = t; m = BOSS
        s = 2 * math.pi / 12; e = h - s * (math.floor(h / s) + .5); u, v = r * math.sin(e), r * math.cos(e) - .79; t = max(max(abs(u) - .105, abs(v) - .15), abs(y - 4.63) - .04)
        if t < d: d = t; m = PANE
    # the passage toward us: ribs like the hoops of a barrel
    if P[2] > 0:
        t = bx2(r, y, 4.62, 5.6, -P[2], FACE - .35)
        if t < d: d = t; m = RIB
        q = y + 1.35 + 1.15 * math.floor(-(y + 1.35) / 1.15 + .5); t = bx2(r, q, 4.22, 4.7, -.14, .14); t = max(t, max(y - FACE + .30, -y - P[2]))
        if t < d: d = t; m = RIB
    return d * .92, m
@njit(fastmath=True)
def ring_ph(x, y, z, m, P):
    r = math.hypot(x, z)
    if m == BOLT: h = math.atan2(x * P[0] - z * P[1], x * P[1] + z * P[0]); s = 2 * math.pi / NB; n = math.floor(h / s + .5); e = h2(n % NB, 3.) * 1.047; v = (h - s * n) * r; w = r - (RS + .245); return (v * math.cos(e) + w * math.sin(e) + y * .7) * 110
    if m == ARM: return (r + y) * 62
    if m == TURNS and r > RT - .155: return (math.atan2(x * P[0] - z * P[1], x * P[1] + z * P[0]) * RT + y) * 62
    if m == BACK: return r * 40 + 1.2 * math.sin(math.atan2(x, z) * 9)
    if m == RIB and r > 4.6: return y * 52 + math.atan2(x, z) * 2
    return (r + y * .8) * 96
tracer('ring', 'ring_sd', 'ring_ph', globals())
# ------------------------------------------------------------------ a deck across the passage. P: its middle y, half its depth, its top z
@njit(fastmath=True)
def deck_sd(x, y, z, P):
    a, c = abs(y - P[0]), z - P[2]; d = max(a - P[1], abs(c + .035) - .035); t = max(abs(a - P[1] + .05) - .05, abs(c + .13) - .13); d = min(d, t); q = x - .45 * math.floor(x / .45 + .5); t = max(max(abs(q) - .022, a - P[1] + .02), abs(c + .12) - .10); d = min(d, t)
    q = x - .225 * math.floor(x / .225 + .5); t = max(math.hypot(q, c + .13) - .026, abs(a - P[1] - .004) - .010); return min(d, t) * .95, 0
@njit(fastmath=True)
def deck_ph(x, y, z, m, P): return (y - P[0]) * 95 if z > P[2] - .004 else (z + y) * 105
tracer('deck', 'deck_sd', 'deck_ph', globals())
def onring(a, r=RS, y=FACE): q = math.radians(a); return np.array([r * math.sin(q), y, r * math.cos(q)])            # a: degrees, a clock's hand from the top
def turning(deg, passage=0.): q = math.radians(deg); return [math.cos(q), math.sin(q), passage]
