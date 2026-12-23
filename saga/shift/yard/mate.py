"""For Y3: somebody else who works out there. The tall box-headed one of L1, from L1's own drawing (../lamps/crew.py, called, not copied), with what L1 never shows: legs, boots, and the clamps that hold the boots down.

    import mate as M                this is ykit once more, its own text with one body added (kind MATE), so that Y1, Y4 and Y5 stay exactly what they were. M.draw, M.thing, M.tug, M.lampl ... as there
    P = M.stand(lamp=-1, ...)       how they stand: whatever props.stance takes. lamp: 1 it hangs from their right hand, -1 from the left; hood: 0 its sleeve is up .. 1 down, and it is dark
    M.body(at, axes, P)             for the list of things. at: on the container, between their boots. axes, rows: their right, the way they face, up
    M.apart(thing)                  it shades only what is also `apart` (somebody is, always), and only that shades it
    M.point(at, axes, P, 47)        where in the world a place of P is: 47 the middle of their lamp, 40 the head, 7 the chest
    M.says(u)                       the hello as a shutter does it, u seconds since it began, for a shot on twos: 0 shut, .5 half open, 1 open (as the keeper's in ../lamps/film.py)
    M.words(img, Z, cam, at, to, say, up, ...)   what is said, drawn as the keeper's words are in L2: thin E rays from `at` towards `to` (../lamps/glim.fan). For `after`"""
import sys, math, numba
import numpy as np
import ykit as _Y
from burin import box, cap, smin, clamp, LIN
_path, _cache = list(sys.path), numba.config.CACHE_DIR; sys.path.append(str(_Y.HERE.parent / 'lamps'))
import glim as _G, crew as _C
from clock import greet, FPS
sys.path[:] = _path; numba.config.CACHE_DIR = _cache                                                       # glim moves both; what is compiled here stays ours
from crew import crew_sd, crew_ph, WLG, COATW
from numba import njit
TROUM, BOOTM, CLAMPM = 8, 9, 10
@njit(fastmath=True)
def mate_sd(x, y, z, P):
    """x their right, y the way they face, z up from the container"""
    d, m = crew_sd(x, y, z, P)
    if box(x, y, z - .64, .36, .46, .74, .05) > d: return d, m
    if m == COATW and z < 1.3:                                                                               # the coat goes on down over the thighs, to below the knee
        t = 1e9
        for q in range(2): g = 1. if q == 0 else -1.; k = 28 + 3 * q; f = 34 + 3 * q; t = smin(t, cap(x, y, z, P[4] + g * .055, P[5], P[6] + .10, .7 * P[k] + .3 * P[f], .7 * P[k + 1] + .3 * P[f + 1] - .02, .7 * P[k + 2] + .3 * P[f + 2] - .06, .112, .178), .16)
        d = max(smin(d, t, .09), .40 + .03 * math.sin(math.atan2(x, y) * 3) - z) + .004 * math.sin(math.atan2(x, y) * 9) * clamp((.95 - z) / .4, 0., 1.)
    else:
        t = 1e9
        for q in range(2): g = 1. if q == 0 else -1.; k = 28 + 3 * q; f = 34 + 3 * q; t = smin(t, cap(x, y, z, P[4] + g * .055, P[5], P[6] + .10, .7 * P[k] + .3 * P[f], .7 * P[k + 1] + .3 * P[f + 1] - .02, .7 * P[k + 2] + .3 * P[f + 2] - .06, .112, .178), .16)
        t = max(t, .40 + .03 * math.sin(math.atan2(x, y) * 3) - z)
        if t < d: d = t; m = COATW
    for q in range(2):
        g = 1. if q == 0 else -1.; k = 28 + 3 * q; f = 34 + 3 * q; ax, ay, az = P[f], P[f + 1], P[f + 2]
        t = cap(x, y, z, P[4] + g * .085, P[5], P[6] - .02, P[k], P[k + 1], P[k + 2], .110, .092); t = smin(t, cap(x, y, z, P[k], P[k + 1], P[k + 2], ax, ay - .01, az + .06, .092, .088), .05)
        if t < d: d = t; m = TROUM
        t = smin(cap(x, y, z, ax, ay - .02, az + .07, ax, ay - .035, az - .01, .078, .076), cap(x, y, z, ax, ay - .03, az - .012, ax + g * .010, ay + .140, az - .022, .074, .062), .03)
        if t < d: d = t; m = BOOTM
        t = box(x - ax, y - ay - .05, z - .012, .098, .185, .026, .010); t = min(t, box(x - ax, y - ay - .075, z - .075, .100, .026, .075, .012))              # a plate, and a bar over the instep
        if t < d: d = t; m = CLAMPM
    return d * .92, m
@njit(fastmath=True)
def mate_ph(x, y, z, m, P): return crew_ph(x, y, z, m, P) if m < TROUM else (z + .02 * math.sin(math.atan2(x, y) * 5)) * 120
_s = (_Y.HERE / 'ykit.py').read_text()
for _a, _b in (("TUGX, LOADX, MINI = 20, 21, 22; XM = 40; NM = 80; Q0 = 16; NQ = 60", "TUGX, LOADX, MINI, MATE = 20, 21, 22, 23; XM = 40; MM = 80; NM = 100; Q0 = 16; NQ = 80"),
               ("R[XM:], NR[XM:], OWN[XM:] = _r, _n, _o", "R[XM:MM], NR[XM:MM], OWN[XM:MM] = _r, _n, _o"),
               ("    if kind == GANTRY: return gantry(x, y, z, q)\n", "    if kind == GANTRY: return gantry(x, y, z, q)\n    if kind == MATE: d, m = mate_sd(x, y, z + 1., q); return d, MM + m\n"),
               ("    if kind == MINI: return z * 22. + x * 4.\n", "    if kind == MINI: return z * 22. + x * 4.\n    if kind == MATE: return mate_ph(x, y, z + 1., m - MM, q)\n"),
               ("MINI: 1.35}", "MINI: 1.35, MATE: 1.36}"), ("if n >= N or (self_only and n != n0): continue", "if n >= N or (self_only and n != n0) or O[n, 15] != O[n0, 15]: continue"),
               (".18 if kind == MINI else 1.", ".18 if kind == MINI or kind == MATE else 1.")):
    assert _s.count(_a) == 1, _a; _s = _s.replace(_a, _b)
exec(compile(_s, str(_Y.HERE / 'ykit.py'), 'exec'), globals())
for _m, _v in {**{k: v[len(v) > 1] for k, v in _C.RAMPS.items()}, TROUM: [0, 0, 1, 2, 14, 14], BOOTM: [0, 0, 1, 2, 14], CLAMPM: [0, 0, 1, 8, 9]}.items(): R[MM + _m, :len(_v)] = _v; NR[MM + _m] = len(_v)       # by the yard's light; the last step of any ramp goes to whoever's light it is, as in L1
OWN[MM + WLG] = GLOW[MM + WLG] = 1
def stand(**pose): return _C.worker(_C.TALL, **pose)
def apart(o): o[15] = 1.; return o                                                                          # what stands much nearer to us than the rest: it shades itself and its like, and nothing far off
def body(at, axes, P): return apart(thing(MATE, np.array(at, float) + np.asarray(axes, float)[2], axes, P))
def point(at, axes, P, i): return np.array(at, float) + P[i:i + 3] @ np.asarray(axes, float)
def says(u): q = lambda v: greet(v + 1 / FPS) > .55; return 0. if not q(u) else 1. if q(u - 2 / FPS) else .5
_rule = njit(parallel=True, fastmath=True)(_G._rule.py_func)                                             # the lamp room's own line, compiled for us
def words(img, Z, cam, at, to, say, up, long=6., half=11., n=7, wide=3.6, first=.10):
    """long: metres the longest ray runs"""
    a = np.asarray(to, float) - at; a /= np.linalg.norm(a); h, w = Z.shape; L = _G.fan(cam, np.asarray(at, float) + a * first, a, half, n, lambda d, k: (long * (.66 if k % 2 else 1.) * (.45 + .55 * say), .5), np.asarray(up, float), wide); k = w / 1920 / 2; g = lambda p: (*_G.project(cam, p, w, h), (np.asarray(p, float) - cam.eye) @ cam.f)
    _rule(img, Z, np.array([[*g(p), *g(q), u * k, v * k] for p, q, u, v in L], float), LIN[14], w * cam.mm / 36.)
