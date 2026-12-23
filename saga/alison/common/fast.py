"""burin.trace, about three times quicker, for frames that are supersampled twice.   import fast; fast.on()      (then burin.trace is this one in your process, for people.picture as well)
The picture is asked first at half the size; where a neighbourhood is one material with an even light and an even ruling, what lies between is interpolated; every edge, crease and shadow line is traced in full. Below 1200 samples across it does nothing."""
import inspect, re, numpy as np, cv2, burin
from burin import *
from burin import ln, clamp
from numba import njit, prange
import math
_whole = burin.trace
_s = inspect.getsource(_whole.py_func)
_s = _s.replace('def trace(scene, phase, W, H, C, P, L, far, amb, eps, floor=-1):', 'def _some(scene, phase, W, H, C, P, L, far, amb, eps, floor, M, T, F, K, Z, ask):').replace('@njit(parallel=True, fastmath=True)', '')
_s = re.sub(r"    M = np\.full.*\n    K = np\.full.*\n", '', _s).replace('        for i in range(W):\n', '        for i in range(W):\n            if not ask[j, i]: continue\n            M[j, i] = -1; T[j, i] = 0; F[j, i] = 0; K[j, i] = -1; Z[j, i] = 1e9\n').replace('    return M, T, F, K, Z', '    return 0')
assert 'ask[j, i]' in _s and 'np.full' not in _s
_g = dict(globals()); exec(_s, _g); _some = njit(parallel=True, fastmath=True)(_g['_some'])
def trace(scene, phase, W, H, C, P, L, far, amb, eps, floor=-1):
    if W < 1200 or W % 2 or H % 2: return _whole(scene, phase, W, H, C, P, L, far, amb, eps, floor)
    m, t, f, k, z = _whole(scene, phase, W // 2, H // 2, C, P, L, far, amb, eps, floor); q = np.ones((3, 3), np.uint8); mf, kf = m.astype(np.float32), k.astype(np.float32); hi, lo = lambda a: cv2.dilate(a, q), lambda a: cv2.erode(a, q)
    ask = (hi(mf) != lo(mf)) | (hi(kf) != lo(kf)) | (hi(t) - lo(t) > .09); S = lambda a, ax: np.abs(np.roll(a, 1, ax) + np.roll(a, -1, ax) - 2 * a); lim = .06; ask |= (S(f, 0) > lim) | (S(f, 1) > lim); zz = np.minimum(z, 1e5); ask |= ((S(zz, 0) > .02 * zz) | (S(zz, 1) > .02 * zz)) & (m >= 0); ask = cv2.dilate(ask.astype(np.uint8), q); ask[[0, -1]] = 1; ask[:, [0, -1]] = 1
    up = lambda a: cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR); nn = lambda a: np.repeat(np.repeat(a, 2, 0), 2, 1); M, T, F, K, Z = nn(m).copy(), up(t), up(f), nn(k).copy(), up(z); a = nn(ask).astype(np.bool_); trace.asked = a.mean()
    _some(scene, phase, W, H, C, P, L, far, amb, eps, floor, M, T, F, K, Z, a); return M, T, F, K, Z
def on(): burin.trace = trace
