"""For Y8: the first film's tug, whole and in the pieces one can name, and a fire that lights what stands round it.
    import wreck as K                                     (old.use('shift/yard', 'shift/common') first)
    K.part(K.WHOLE | K.HEAD | K.TAIL | K.DOOR | K.DRUM, at, R, A)      a thing. A = T.state(...) of saga/shift/yard/tugx.py. HEAD and TAIL are the two halves of the hull, in the tug's own axes (at = where the whole tug would be); DOOR and DRUM (the lamp) have their own middles: K.DOOR_AT, T.LAMP
        q[14] 1: the torn edge glows E; 0: it is cold
    K.tug(img, Z, cam, things, L, amb)                    into a linear picture at twice its size, by depth. L: rows of ykit's sun, lampl, glow_at (class 14: fire; 10: white)
    K.fleet(img, Z, cam, things, L, fire, amb)            the same for navy's things, with a second set of lights that prints in the colours of fire (0, E, F) on whatever it reaches first. fire: rows of navy's lampl
How it is done: ykit's own two passes, with another `field` in them."""
import types, math, numpy as np, burin, navy as E, ykit as Y, tugx as T
from numba import njit
from burin import LIN, box, clamp
WHOLE, HEAD, TAIL, DOOR, DRUM = 30, 31, 32, 33, 34
XM = Y.XM; DOOR_AT = (-2.7, 3.35, 0.)
@njit(fastmath=True)
def _tear(x, y, z): return x + .9 + .75 * abs(((y * .55 + z * .21) % 2.) - 1.) + .45 * abs(((z * .9 - y * .3) % 2.) - 1.) - .5                      # where it broke: teeth, not a wave
@njit(fastmath=True)
def field(kind, x, y, z, q):
    if kind == DRUM: d, m = T.drum(x, y, z, q); return d, XM + m
    if kind == DOOR:
        d = max(box(x, y, z, 1.45, .16, 1.75, .12), -(math.hypot(x, z - .7) - .48)); return d, XM + (T.PATCH if abs(z + 1.1) > .16 else T.DARK)
    d, m = T.tugx(x, y, z, q)
    if kind == WHOLE: return d, XM + m
    if kind == HEAD: c = -_tear(x, y, z)
    else: c = _tear(x, y, z) + .5
    i = -(max(abs(y) - 2.7, abs(z) - 2.05)); c2 = max(c, min(i, (2.6 if kind == HEAD else 3.4) + c))                                                  # it is hollow: a skin, a deck
    e = max((x - T.LAMP[0]) ** 2 + (y - T.LAMP[1]) ** 2 + (z - T.LAMP[2]) ** 2, 1e-6) ** .5 - 1.25; c2 = max(c2, -e) if kind == HEAD else c2                      # its lamp is gone
    if abs(y) < 3.3 and abs(z) < 2.7:
        if c2 > d: return c2 * .7, XM + (T.GLASS if q[14] > .5 and c < .35 and c > -.45 else T.DARK)
    elif c > d: return c * .7, XM + (T.GLASS if q[14] > .5 else T.DARK)
    return d, XM + m
@njit(fastmath=True)
def phase(kind, x, y, z, nx, ny, nz, m, q): return T.phase(x, y, z, nx, ny, nz, m - XM)
@njit(fastmath=True)
def shine(kind, m, x, y, z, vx, vy, vz, q): return T.shine(m - XM, x, y, z, vx, vy, vz, q)
def _mine(f, **kw): g = f.py_func; return types.FunctionType(g.__code__, {**g.__globals__, 'field': field, 'phase': phase, 'shine': shine, **kw}, g.__name__ + '_wreck', g.__defaults__)
_blocked = njit(fastmath=True)(_mine(Y.blocked)); _find = njit(parallel=True, fastmath=True)(_mine(Y._find)); _light = njit(parallel=True, fastmath=True)(_mine(Y._light, blocked=_blocked))
def part(kind, at, rot, A, hot=0.): q = np.zeros(15); q[:14] = A; q[14] = hot; return Y.thing(kind, at, rot, q, {DOOR: 2.5, DRUM: 1.7}.get(kind, 13.4))
def tug(img, Z, cam, things, L, amb=.05, pitch=6.5, ramps=None, casters=True):
    h, w = Z.shape; O = np.array(things); C = cam.row(); B, s = Y.windows(O, cam, w, h); eps = .45 / cam.mm * 36 / w; I, D = _find(O, B, C, w, h, eps); M, T_, F, K = _light(O, I, D, C, w, h, eps, np.array(L, float), amb, 1e6, int(casters), Y.CAPT, Y.GLOW, .22)
    size = s * O[:, 13] / (w / 1920); pit = np.clip(size / 14., 3.4, pitch) * w / 1920; im = Y.cut(M, T_, F, K, np.where(I >= 0, pit[np.maximum(I, 0)], 0.).astype(np.float32), Y.R if ramps is None else ramps, Y.NR, Y.OWN, .08, LIN); q = (I >= 0) & (D < Z); img[q] = im[q]; Z[q] = D[q]; return q
FIRE = np.zeros((E.NM, 8), np.int64); FIRE[:, :5] = (0, 14, 14, 14, 15); FNR = np.full(E.NM, 5, np.int64)
def fleet(img, Z, cam, things, L, fire=(), amb=.06, casters=True, pitch=6.5, haze=1e6, gain=1., dark=0.):
    """dark: how far everything is held back (0..1), for the two frames before the break"""
    h, w = Z.shape; px = w / 1920; O = np.array(things); C = cam.row(); B, S = E.windows(O, cam, w, h); eps = .45 / cam.mm * 36 / w; I, D = E._find(O, B, C, w, h, eps); r = lambda L: np.array(L, float).reshape(-1, 18)
    M, T_, F, K = E._light(O, I, D, C, w, h, eps, r(L), amb, haze, int(casters), .22); size = S * np.sort(O[:, 16:19], 1)[:, 1] / px; pit = np.where(size < 8., 0., np.clip(size / 6., 3.4, pitch)) * px; P = np.where(I >= 0, pit[np.maximum(I, 0)], 0.).astype(np.float32); q = (I >= 0) & (D < Z)
    if dark: T_ = np.where(T_ > .98, T_, T_ * (1 - dark)).astype(np.float32)
    im = E.cut(M, T_, F, K, P, E.R, E.NR, .08, LIN)
    if len(fire):
        M2, T2, _, _ = E._light(O, I, D, C, w, h, eps, r(fire), 0., 1e6, 1, .22); T2 = np.clip(T2 * gain, 0, .999).astype(np.float32); k = (T2 > .10) & (M2 != E.SLITM); im[k] = E.cut(M2, T2, F, K, P, FIRE, FNR, .08, LIN)[k]
    img[q] = im[q]; Z[q] = D[q]
def edged(img, Z, cam, things, L, at, fire=(), wide=2.6, gap=1.5, regs=(10, 8), **kw):
    """the same for things that are to be black with one hard edge: `at`, the place on the page (1920) the edge looks towards. Only these get it"""
    a, b = np.zeros_like(img) + LIN[0], np.full_like(Z, 1e9); fleet(a, b, cam, things, L, fire, **kw); E.rim(a, b, at, wide, 1.2, gap, 1e8, regs); q = b < Z; img[q] = a[q]; Z[q] = b[q]
