"""The rack of the lamp room, with one mistake of the first film's lroom.py mended. There, whatever is further than .22 m from the wall is told only how far the WALL is, though the little hooks stand .11 m out from it:
a ray then steps over them, or does not, by chance, and other hooks are missing in every size of picture (at 640 most are there, at 1920 most are not).
    from rack import trace_rack        use it exactly as lroom.trace_set"""
import pathlib
import old; old.use('!shift/common', 'shift/lamps')
import glim
MINE = pathlib.Path(__file__).resolve().parent; glim.CACHE = MINE / 'cache'
from glim import *
from lroom import set_sd, set_ph, WALL
jitdir(SAGA / 'burin.py', SHIFT / 'lamps/glim.py', SHIFT / 'lamps/lroom.py', __file__)
@njit(fastmath=True)
def rack_sd(x, y, z, P):
    d, m = set_sd(x, y, z, P)
    if m == WALL and d >= .22: d -= .13
    return d, m
tracer('rack', 'rack_sd', 'set_ph', globals())
