"""Small things every shot needs. Time in, a number out."""
import math
def sm(a, b, x): q = min(max((x - a) / (b - a), 0.), 1.); return q * q * (3 - 2 * q)          # 0 before a, 1 after b
def mix(a, b, u): return a + (b - a) * u
def two(t, fps=24): return math.floor(t * fps / 2 + 1e-6) * 2 / fps                             # figures change on twos: hold every second frame
def keys(t, *ks):
    """((time, value), ...) with an ease between each pair, and a hold where two values are the same. Values may be numbers or tuples"""
    if t <= ks[0][0]: return ks[0][1]
    for (a, u), (b, v) in zip(ks, ks[1:]):
        if t < b: q = sm(a, b, t); return tuple(mix(p, r, q) for p, r in zip(u, v)) if isinstance(u, (tuple, list)) else mix(u, v, q)
    return ks[-1][1]
def blink(t, at, shut=.05, hold=.09, opens=.17):
    """1 open .. 0 shut, for a blink that begins at `at`: it closes in one or two frames and opens slower"""
    u = t - at; return 1. if u < 0 or u > shut + hold + opens else (1 - u / shut if u < shut else 0. if u < shut + hold else (u - shut - hold) / opens)
