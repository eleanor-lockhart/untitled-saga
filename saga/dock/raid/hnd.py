"""Hands near enough to have fingers (saga/shift/common/hand.py), on a page of rk: the big glove and the small bare one."""
from rk import *
jitdir(SAGA / 'burin.py', LAMPS / 'glim.py', SHIFT / 'common/hand.py', __file__)
import hand as HN
assert HN.__file__.endswith('shift/common/hand.py'), HN.__file__
@njit(fastmath=True)
def hnd_sd(x, y, z, P):
    d, m = HN.hand(x, y, z, P); k = HN.N
    if P[k] > 0:                                                                                          # the cuff of a glove: a wide soft roll round the wrist
        a, b, c = x - P[k + 1], y - P[k + 2], z - P[k + 3]; t = a * P[k + 4] + b * P[k + 5] + c * P[k + 6]; r = math.sqrt(max(a * a + b * b + c * c - t * t, 0.)); q = max(abs(r - P[k]) - .006 * P[k + 7], abs(t - .035 * P[k + 7]) - .042 * P[k + 7]) - .003; q = min(q, math.hypot(r - P[k], t + .008 * P[k + 7]) - .010 * P[k + 7])
        if q < d: d = q; m = HN.CLOTH
    return d * .92, m
@njit(fastmath=True)
def hnd_ph(x, y, z, m, P): return HN.hand_phase(x, y, z, 0., 0., 0., m, P)
tracer('hnd', 'hnd_sd', 'hnd_ph', globals())
def put_hand(G, cam, base, own, cuff=0., **k):
    """k: what hand.pose takes. cuff: how wide the glove's cuff is (metres), 0 none"""
    P = HN.pose(**k); at = np.asarray(k['at'], float); s = k.get('scale', 1.); f = np.asarray(k['fore'], float); f = f / np.linalg.norm(f); P = np.concatenate([P, [cuff, *at, *f, s]]); G.add(trace_hnd, cam, P, tuple(at - .27 * s), tuple(at + .27 * s), base=base, owner=own); return P
SKINR = ([0, 1, 2, 8, 9, 10, 10], [0, 1, 2, 14, 14, 14], [0, 1, 2, 14, 14, 15]); GLOVER = ([0, 0, 1, 2, 8, 9, 10], [0, 0, 1, 2, 14, 14], [0, 0, 1, 2, 14, 15]); DARKR = ([0, 0, 1], [0, 0, 1, 2], [0, 0, 1, 2])
def ramps(base): return {base + HN.SKIN: SKINR, base + HN.NAIL: ([0, 2, 9, 10, 10], [0, 2, 14, 14, 15]), base + HN.CLOTH: GLOVER, base + HN.CREASE: DARKR, base + HN.TOUCH: SKINR}
def fingers(open_, closed, u):
    """a hand between two shapes, finger by finger: u has five numbers, first finger to little one, then the thumb"""
    o = {k: np.array(open_[k], float) for k in ('spread', 'curl', 'thumb')}
    for i in range(4): o['curl'][i] = np.array(open_['curl'][i]) * (1 - u[i]) + np.array(closed['curl'][i]) * u[i]; o['spread'][i] = open_['spread'][i] * (1 - u[i]) + closed['spread'][i] * u[i]
    o['thumb'] = np.array(open_['thumb']) * (1 - u[4]) + np.array(closed['thumb']) * u[4]; return o
WIDE = HN.shape((13, 3, -7, -19), ((14, 20, 9), (15, 22, 10), (17, 24, 11), (20, 26, 12)), (56, 6, 44, 6, 4))                             # a big hand held out, open
CLASP = HN.bar(.0175, y=.076, spread=(3, 1, -2, -5), thumb=(34, 56, 14, 26, 30))                                                        # and shut on a small one
SMALL = HN.shape((4, 1, -2, -6), ((24, 22, 10), (26, 24, 11), (28, 26, 12), (30, 28, 14)), (34, 30, 10, 14, 16)); HELD = HN.shape((3, 1, -1, -4), ((34, 44, 22), (36, 48, 24), (38, 48, 25), (40, 46, 26)), (30, 36, 8, 22, 24))
def clasp(c, along, faces, scale, y=.076, r=.0175):
    """where a big LEFT hand is that has shut on something lying along `along` (toward its thumb), its palm looking `faces`"""
    u = np.asarray(along, float); u = u / np.linalg.norm(u); n = np.asarray(faces, float); n = n - u * (n @ u); n /= np.linalg.norm(n); f = -np.cross(n, u); return dict(at=np.asarray(c, float) - f * y * scale - n * (.0125 + r) * scale, f=f, n=n, right=False, scale=scale)
