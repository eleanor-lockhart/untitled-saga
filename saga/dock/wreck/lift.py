"""D6: the arm that goes up with the lamp, and the hand on the lamp's bow.

A sleeve that was hung for a low arm cannot simply be pulled up 40 cm with it: it folds over hand and lamp. So the arm is hung three times more, a quarter of the way up, half way and up, and the right sleeve
(with the jacket where it is sewn on) goes over from one to the next. All other clothes stay the ones the shot begins with, no fold jumps, and the arm can rise on ones.

    k = hold(ring, up)             ring: the top of the bow (N.ring_top)  -> keywords for HN.pose: low, the hand is in line with the arm and hidden by it; as the arm goes up it droops,
                                   until it hangs from the wrist and the fingers go down through the bow and round it
    p = pose(up, wrist)            up: 0 low .. 1 high; wrist: k['at'] in the body's own axes  -> cast.person(pose=p, armr=(0, 0, 0), hands=(None, ...))
    body(p, at, yaw)               a point of the world in the body's own axes"""
import math, functools, pathlib
import numpy as np
from scipy.spatial import cKDTree
import cast, hand as HN
def sm(a, b, x): q = np.clip((x - a) / (b - a), 0., 1.); return q * q * (3 - 2 * q)          # tools.sm, for arrays
LOW = (-.12, -.10, .02)                                                                 # how far the wrist is from where 'HOLD' has it when the shot begins (armr)
WIRE = np.array([math.cos(math.radians(24.)), math.sin(math.radians(24.)), 0.])         # the way the bow runs: the lamp is drawn with spin=24
def _key(**k): return {**cast.POSES['HOLD'], 'cuffs': 1, **k}
KEYS = ((.25, _key(wr=(-.3369, -.5021, 1.3229), poler=(.1, .1, -1.), shr=(-.005, -.014, .011))), (.5, _key(wr=(-.341, -.6151, 1.5029), poler=(.55, 0., -.8), shr=(-.01, -.027, .022))), (1., _key(wr=(-.4247, -.6755, 1.7129), poler=(.35, .1, -.9), shr=(-.02, -.055, .045))))
_dressed = cast.dressed
cast.dressed = lambda pose, say=True: pose['mesh'] if isinstance(pose, dict) and 'mesh' in pose else _dressed(pose, say)      # a pose may bring its clothes along
def hold(ring, up=1.): a = math.radians(96.3) * float(sm(0., .62, up)); return HN.on_ring(ring, WIRE, np.array([-WIRE[1], WIRE[0], 0.]) * math.cos(a) - np.array([0, 0, math.sin(a)]), right=True)
def body(p, at, yaw): a = math.radians(yaw) + math.pi; c, s = math.cos(a), math.sin(a); return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.]]) @ (np.asarray(p, float) - np.asarray(at, float))
@functools.lru_cache(1)
def _arms(back=.100, sewn=(.21, .10), under=(-.12, .02)):
    """the four arms: [(up, points, normals, shoulder, elbow, wrist)] in the order of the points and faces of 'HOLD'. back: how far the cuff has slid back, to a little behind the wrist. sewn: from this far from the seam to this near, the jacket goes along; under: and this far below the armhole not any more, so that the folds of the back stay"""
    here = cast.HERE; cast.HERE = pathlib.Path(__file__).resolve().parent; a = _dressed('HOLD'); K = [(u, _dressed(d)) for u, d in KEYS]; cast.HERE = here; joint = lambda P: [P[i:i + 3].copy() for i in (cast.SHR, cast.ELR, cast.WRR)]
    f = a['f']; vv = a['vv']; sl = a['vpart'] == cast.SLEEVER; ja = a['vpart'] == cast.JACKET; off = np.array(LOW); v0 = a['v'].copy(); v0[sl] += sm(.06, .46, vv[sl])[:, None] * off; s, e, w = joint(a['P']); out = [(0., v0, a['n'], s, e + off * .5, w + off)]
    ring = v0[sl & (vv < .006)]; low = ring[:, 2].min(); far, _ = cKDTree(ring).query(v0[ja]); k = np.zeros(len(v0)); k[sl] = 1.; k[ja] = sm(sewn[0], sewn[1], far) * sm(low + under[0], low + under[1], v0[ja, 2]); own = np.lexsort(f.T[::-1])
    for u, b in K:
        s, e, w = joint(b['P']); v = b['v'].copy(); d = (w - e) / np.linalg.norm(w - e); v[sl] -= sm(.22, .55, vv[sl])[:, None] * d * back; q = np.empty(len(f), np.int64); q[own] = np.lexsort(b['f'].T[::-1]); assert (b['f'][q] == f).all()
        n = a['n'] + (b['n'][q] - a['n']) * k[f][..., None]; out.append((u, v0 + (v - v0) * k[:, None], n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12), s, e, w))
    return a, sl, sm(.06, .46, vv[sl])[:, None], out
def pose(up, wrist):
    m, sl, ramp, A = _arms(); i = max(k for k in range(len(A) - 1) if up >= A[k][0]); a, b = A[i], A[i + 1]; q = (up - a[0]) / (b[0] - a[0]); v, n, s, e, w = (x + (y - x) * q for x, y in zip(a[1:], b[1:])); n = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)
    d = (np.asarray(wrist, float) - w) * sm(0., .16, up); v[sl] += ramp * d; P = m['P'].copy()
    for j, x in ((cast.SHR, s), (cast.ELR, e + d * .5), (cast.WRR, w + d)): P[j:j + 3] = x
    return {**cast.POSES['HOLD'], 'mesh': {**m, 'v': v, 'n': n, 'P': P}}
