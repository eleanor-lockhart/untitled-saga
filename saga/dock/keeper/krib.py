"""A strip of cloth along a line of points: the end of her scarf, in her hand or hanging.   R = ribbon(points, across, half): points n x 3 in the world, across: which way it is wide (one direction, or one for each point), half its width
    put_ribbon(G, cam, R, base, owner)      caps(R, owner): its shadow"""
from kbase import *
NP_ = 14
@njit(fastmath=True)
def rib_sd(x, y, z, P):
    """rows of 8: point 3, across 3, half its width, how far along. After them: how thick, where the two stripes are"""
    best = 1e9; at = 0.
    for k in range(NP_ - 1):
        a = k * 8; b = a + 8; ux, uy, uz = P[b] - P[a], P[b + 1] - P[a + 1], P[b + 2] - P[a + 2]; px, py, pz = x - P[a], y - P[a + 1], z - P[a + 2]; t = clamp((px * ux + py * uy + pz * uz) / (ux * ux + uy * uy + uz * uz + 1e-12), 0., 1.)
        px -= ux * t; py -= uy * t; pz -= uz * t; wx, wy, wz = P[a + 3] + (P[b + 3] - P[a + 3]) * t, P[a + 4] + (P[b + 4] - P[a + 4]) * t, P[a + 5] + (P[b + 5] - P[a + 5]) * t; h = P[a + 6] + (P[b + 6] - P[a + 6]) * t; q = px * wx + py * wy + pz * wz; c = clamp(q, -h, h)
        d = ln(px - wx * c, py - wy * c, pz - wz * c)
        d -= .0035 * math.cos(c / h * 5.2)                                                               # two long folds
        if d < best: best = d; at = P[a + 7] + (P[b + 7] - P[a + 7]) * t
    n = NP_ * 8; return (best - P[n]) * .72, (1 if abs(at - P[n + 1]) < P[n + 3] or abs(at - P[n + 2]) < P[n + 3] else 0)
@njit(fastmath=True)
def rib_ph(x, y, z, m, P):
    best = 1e9; at = 0.
    for k in range(NP_ - 1):
        a = k * 8; b = a + 8; ux, uy, uz = P[b] - P[a], P[b + 1] - P[a + 1], P[b + 2] - P[a + 2]; px, py, pz = x - P[a], y - P[a + 1], z - P[a + 2]; t = clamp((px * ux + py * uy + pz * uz) / (ux * ux + uy * uy + uz * uz + 1e-12), 0., 1.); d = ln(px - ux * t, py - uy * t, pz - uz * t)
        if d < best: best = d; at = P[a + 7] + (P[b + 7] - P[a + 7]) * t
    return at * 300
tracer('rib', 'rib_sd', 'rib_ph', globals())
def smooth(pts, n=NP_):
    """a curve through a few points, n of them, evenly along it"""
    p = np.asarray(pts, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; from scipy.interpolate import PchipInterpolator; f = PchipInterpolator(s, p, axis=0); q = f(np.linspace(0, s[-1], 80)); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; u = np.linspace(0, s[-1], n); return np.stack([np.interp(u, s, q[:, k]) for k in range(3)], 1), s[-1]
def ribbon(pts, across, half=.05, thick=.010, stripes=(.055, .095), wide=.013):
    q, L = smooth(pts); w = np.asarray(across, float); w = np.repeat(w[None], NP_, 0) if w.ndim == 1 else np.stack([np.interp(np.linspace(0, 1, NP_), np.linspace(0, 1, len(w)), w[:, k]) for k in range(3)], 1); t = np.gradient(q, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9; w = w - t * (w * t).sum(1, keepdims=True); w /= np.linalg.norm(w, axis=1, keepdims=True) + 1e-9
    h = np.broadcast_to(np.interp(np.linspace(0, 1, NP_), np.linspace(0, 1, np.size(half)), np.ravel(half)) if np.size(half) > 1 else half, NP_); P = np.zeros(NP_ * 8 + 6); s = np.linspace(0, L, NP_)
    for k in range(NP_): P[k * 8:k * 8 + 3] = q[k]; P[k * 8 + 3:k * 8 + 6] = w[k]; P[k * 8 + 6] = h[k]; P[k * 8 + 7] = s[k]
    P[NP_ * 8:NP_ * 8 + 4] = thick, L - stripes[0], L - stripes[1], wide; return P
def pts_of(P): return P[:NP_ * 8].reshape(NP_, 8)[:, :3]
def put_ribbon(G, cam, P, base, owner): q = pts_of(P); return G.add(trace_rib, cam, P, tuple(q.min(0) - .08), tuple(q.max(0) + .08), base=base, owner=owner)
def caps(P, owner, r=.022): q = pts_of(P); return [[*a, *b, r, r, owner] for a, b in zip(q, q[1:])]
