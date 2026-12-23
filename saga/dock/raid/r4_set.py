"""R4: the great bearing at the hub, seen along the axis (y, away from us). A ring that stands still, rollers, a ring that turns, and behind them the three arms that hang on it."""
from rk import *
jitdir(SAGA / 'burin.py', LAMPS / 'glim.py', __file__)
STILL_, ROLL, TURNS, ARM, BOSS, PANE = range(6)
RI, RO = 4.80, 5.62                                                                                      # the ring that stands still: they walk on its inner side
TI_, TO = 6.02, 7.35                                                                                     # the ring that turns
@njit(fastmath=True)
def r4s_sd(x, y, z, P):
    """the still ring: a broad flat face, a step, a groove; bolts between the places for the charges"""
    r = math.hypot(x, z); d = max(abs(r - (RI + RO) * .5) - (RO - RI) * .5, abs(y) - .62); d = max(d, -max(abs(r - RO + .16) - .035, -y - .62 + .06 - 9 * (y > 0)))
    a = math.atan2(z, x); n = 36.; u = a / (2 * math.pi) * n; u = (u - math.floor(u + .5)) * 2 * math.pi / n * r; q = max(math.hypot(u, r - RO + .34) - .055, abs(y + .62) - .05); d = min(d, q); t = max(abs(r - RI) - .10, abs(abs(y) - .62) - .09); d = min(d, t)
    return d * .95, STILL_
@njit(fastmath=True)
def r4s_ph(x, y, z, m, P): return math.hypot(x, z) * 30 if y < -.55 else y * 40
@njit(fastmath=True)
def r4t_sd(x, y, z, P):
    """what turns. P: cos, sin of how far; cos, sin of the rollers"""
    r0 = math.hypot(x, z); b = r0 - TO - .2; X, Zz = x * P[0] + z * P[1], -x * P[1] + z * P[0]; d = 1e9; m = TURNS
    if abs(y) < 1.6 or y < 3.:
        a = math.atan2(Zz, X); n = 48.; u = a / (2 * math.pi) * n; u = (u - math.floor(u + .5)) * 2 * math.pi / n
        d = max(abs(r0 - (TI_ + TO) * .5) - (TO - TI_) * .5, abs(y - .1) - .55); q = max(max(abs(u * r0) - .11, abs(r0 - (TI_ + TO) * .5 - .1) - .42), -y - .75); q = max(q, y); d = max(d, -max(max(abs(u * r0) - .20, abs(r0 - (TI_ + TO) * .5) - .34), y + .30)); t = max(abs(r0 - TI_ - .06) - .06, abs(y) - .62); d = min(d, t); t = max(abs(r0 - TO + .07) - .07, abs(y) - .66); d = min(d, t)
        k = 3.; v = (a - math.pi / 2) / (2 * math.pi) * k; v = (v - math.floor(v + .5)) * 2 * math.pi / k; t = max(max(abs(v * r0) - .34, abs(r0 - (TI_ + TO) * .5) - .62), abs(y + .2) - .62); d = min(d, t)      # three marks, so that one sees it turn
        X2, Z2 = x * P[2] + z * P[3], -x * P[3] + z * P[2]; a = math.atan2(Z2, X2); n = 60.; u = a / (2 * math.pi) * n; u = (u - math.floor(u + .5)) * 2 * math.pi / n * r0; t = max(math.hypot(u, r0 - 5.82) - .175, abs(y) - .45)
        if t < d: d = t; m = ROLL
    # the arms, far behind: two chords and a zigzag, and a boss with windows where they meet
    a = math.atan2(X, Zz); k = math.floor(a / (2 * math.pi / 3) + .5) * 2 * math.pi / 3; c, s = math.cos(k), math.sin(k); w, l = X * c - Zz * s, X * s + Zz * c; yy = y - 9.; W = 1.05
    t = math.hypot(max(abs(abs(w) - W) - .13, 0.), max(abs(abs(yy) - W) - .13, 0.)) - .03; seg = 2.1; v = l - seg * math.floor(l / seg + .5); t = min(t, math.hypot((abs(w) - W * 2 * abs(v) / seg) * .7, max(abs(abs(yy) - W) - .1, 0.)) - .10); t = min(t, max(max(abs(w), abs(yy)) - W - .1, abs(v) - .06) if True else 9.); t = max(t, 1.6 - l)
    if t < d: d = t; m = ARM
    t = max(r0 - 2.55, abs(yy) - 1.9); t = min(t, max(abs(r0 - 2.6) - .14, abs(yy + 1.7) - .3))
    if t < d: d = t; m = BOSS
    a = math.atan2(Zz, X); n = 12.; u = a / (2 * math.pi) * n; u = (u - math.floor(u + .5)) * 2 * math.pi / n * r0; t = max(math.hypot(u, r0 - 1.62) - .24, abs(yy + 1.92) - .06)
    if t < d: d = t; m = PANE
    return d * .9, m
@njit(fastmath=True)
def r4t_ph(x, y, z, m, P):
    r = math.hypot(x, z)
    if m == TURNS: return r * 26
    if m == ROLL: return y * 40 + r * 40
    if m == BOSS: return r * 20
    X, Zz = x * P[0] + z * P[1], -x * P[1] + z * P[0]; a = math.atan2(X, Zz); k = math.floor(a / (2 * math.pi / 3) + .5) * 2 * math.pi / 3; return (X * math.sin(k) + Zz * math.cos(k)) * 16
tracer('r4s', 'r4s_sd', 'r4s_ph', globals()); tracer('r4t', 'r4t_sd', 'r4t_ph', globals())
@njit(fastmath=True)
def chg_sd(x, y, z, P):
    """a charge: a flat drum with four feet and a lamp in its face, which looks at us (-y)"""
    r = math.hypot(x, z); d = max(r - .235, abs(y) - .10); d = min(d, max(max(abs(abs(x) - abs(z)) - .05, r - .33), abs(y - .06) - .04)); m = 0
    t = max(r - .165, abs(y + .09) - .04)
    if t < d: d = t; m = 1
    return d, m
@njit(fastmath=True)
def chg_ph(x, y, z, m, P): return math.hypot(x, z) * 120
tracer('chg', 'chg_sd', 'chg_ph', globals())
CHG, CHL = 6, 7                                                                                          # their materials, counted from the set's first
