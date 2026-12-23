"""A person of window/cast.py who moves. Cloth is hung once for each of a few poses (cast does that and remembers it); between two of them it is mixed, triangle by triangle.

    import moves
    L = moves.person(cam, W, H, [POSE0, POSE1, POSE2], s, ...)      s runs 0 .. 2 along the list; everything else as in cast.person
    wr = moves.local((x, y, z), at, yaw)                             a point of the world as a pose dictionary wants it ('wr', 'wl')
    a hand that has to hold something exactly is left out of the person (hands=(None, 'wrap')) and drawn at A.joint('handr'): see own_hand in film.py
Keep neighbours less than about forty degrees of an arm apart, or the sleeve gets thin half way."""
import sys, math, pathlib
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / 'window'))
import numpy as np, cast
_same = {}
_seen = {}; _plain = cast.burin.rays
def _rays(cam, w, h):
    """a camera that stands still looks the same way every time"""
    k = (w, h, tuple(np.round(cam.row(), 9)))
    if k not in _seen: _seen.clear(); _seen[k] = _plain(cam, w, h)
    return _seen[k]
def glass(L):
    """cast.glass, worked out once and only round the head: [(rows, cols, u, v, dx, dy, dz) for their right, their left]"""
    if hasattr(L, 'panes'): return L.panes
    h, w = L.M.shape; v = L.joint('head') - L.cam.eye; f = w * L.cam.mm / 36. / (v @ L.cam.f); x, y, r = w / 2 + f * (v @ L.cam.r), h / 2 - f * (v @ L.cam.u), .24 * f; i0, i1, j0, j1 = [int(min(max(q, 0), e)) for q, e in ((x - r, w), (x + r, w), (y - r, h), (y + r, h))]; L.panes = []
    if i1 - i0 < 2 or j1 - j0 < 2: return L.panes
    H3 = L.P[cast.HM:cast.HM + 9].reshape(3, 3); d = _rays(L.cam, w, h)[j0:j1, i0:i1]; D = d @ L.R.T @ H3.T; E = H3 @ (L.C[:3] - L.P[cast.HED:cast.HED + 3]) / cast.SK; Z = L.Z[j0:j1, i0:i1] / cast.SK
    for sg in (-1, 1):
        c, s = math.cos(cast.TILT), math.sin(cast.TILT); n = np.array([s * sg, c, 0.]); a = np.array([c, -s * sg, 0.]); o = np.array([cast.LX * sg, cast.LY, cast.LZ]) + n * .11; den = D @ n; t = np.where(den < -.02, ((o - E) @ n) / np.minimum(den, -.02), -1); p = E + D * t[..., None] - o; u, v = p @ a / (cast.LR_ - .02), p[..., 2] / (cast.LR_ - .02)
        j, i = np.nonzero((t > 0) & (u * u + v * v < 1) & (Z > t - .02)); uu, vv = u[j, i], v[j, i]; k = .55; m = n + a * (k * uu)[:, None] + np.array([0, 0, 1.]) * (k * vv)[:, None]; m /= np.linalg.norm(m, axis=1, keepdims=True); q = D[j, i]; e = (q - 2 * (q * m).sum(1, keepdims=True) * m) @ H3 @ L.R; L.panes.append((j + j0, i + i0, uu, vv, e[:, 0], e[:, 1], e[:, 2]))
    return L.panes
def local(p, at, yaw): a = math.radians(yaw) + math.pi; c, s = math.cos(a), math.sin(a); d = np.asarray(p, float) - np.asarray(at, float); return (float(c * d[0] + s * d[1]), float(-s * d[0] + c * d[1]), float(d[2]))
def _match(A, B):
    """which triangle of B is which of A: the same clothes, sorted differently"""
    k = (id(A), id(B))
    if k not in _same: a, b = np.lexsort(A['f'].T[::-1]), np.lexsort(B['f'].T[::-1]); i = np.empty(len(a), np.int64); i[a] = b; _same[k] = i
    return _same[k]
def mixed(poses, s):
    """pose dictionary and clothes at place s along a list of poses"""
    s = min(max(s, 0.), len(poses) - 1.); i = min(int(s), len(poses) - 2) if len(poses) > 1 else 0; u = s - i; a = cast._pose(poses[i])
    if u < 1e-4: return a, cast.dressed(poses[i])
    if u > 1 - 1e-4: return cast._pose(poses[i + 1]), cast.dressed(poses[i + 1])
    b = cast._pose(poses[i + 1]); A, B = cast.dressed(poses[i]), cast.dressed(poses[i + 1]); d = cast.blend(a, b, u); m = dict(A); m['v'] = A['v'] * (1 - u) + B['v'] * u; n = A['n'] * (1 - u) + B['n'][_match(A, B)] * u; m['n'] = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9); m['P'] = cast.bones(**d); return d, m
def person(cam, W, H, poses, s, close=False, **k):
    d, m = mixed(poses, s); was, rays = cast.dressed, cast.burin.rays; cast.dressed = lambda *a, **q: m; cast.burin.rays = _rays
    try: return (cast.close if close else cast.person)(cam, W, H, pose=d, **k)
    finally: cast.dressed = was; cast.burin.rays = rays
