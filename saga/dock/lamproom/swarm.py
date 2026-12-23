"""Lamps that hang, swing, and then drift: free bodies in air that weighs nothing. Worked out once from the beginning (it takes a tenth of a second), kept, and then asked for any second.

    S = swarm.Swarm(p, v, B, w, on=0., until=8., walls=((n, d), ..), balls=f, still=())
        p, v     where each is (the middle of its glass) and how fast it goes, metres and metres a second        B, w  its axes (columns; the third is where its ring is) and its spin, radians a second about the world's axes
        on       from when on it moves, one number for all or one for each; before that it is where it was           walls n . x > d is where they may be          balls(t) -> rows x y z r vx vy vz: somebody who walks through them
        drag     how much of their speed is gone after a second
    p, B = S(k, t)              where lamp k is at second t, and how it is turned           S.hits: (second, lamp, with whom: another lamp, -1 a wall, -2 somebody), for the sound and for a lamp that goes out"""
import math, numpy as np
A1, R1, A2, R2, MID, GYR = -.012, .098, .125, .080, .035, .0085                                           # two balls along its axis: the foot and the cap; its middle; how it takes to spinning
RATE = 240
def _R(w):
    a = np.linalg.norm(w)
    if a < 1e-9: return np.eye(3)
    k = w / a; c, s = math.cos(a), math.sin(a); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3) + s * K + (1 - c) * K @ K
class Swarm:
    def __init__(s, p, v, B, w, on=0., until=8., walls=(), balls=None, drag=.03, bounce=.55, kick=None, begin=0.):
        n = len(p); s.n = n; s.begin = begin; p = np.array(p, float); v = np.array(v, float); B = np.array(B, float); w = np.array(w, float); on = np.broadcast_to(np.asarray(on, float), (n,)); m = p + B[:, :, 2] * MID; N = int(round((until - begin) * RATE)) + 2; s.P = np.zeros((N, n, 3), np.float32); s.B = np.zeros((N, n, 3, 3), np.float32); s.hits = []; last = {}; h = 1. / RATE; walls = [(np.asarray(a, float), float(d)) for a, d in walls]
        for i in range(N):
            t = begin + i * h; s.P[i] = m - B[:, :, 2] * MID; s.B[i] = B; go = t >= on
            soft = np.clip((t - on) / .7, 0, 1)[:, None]; soft = soft * soft * (3 - 2 * soft); m = m + v * h * soft                                  # they lift off gently
            for k in np.nonzero(go)[0]:
                if w[k] @ w[k] > 1e-8: B[k] = _R(w[k] * h * soft[k, 0]) @ B[k]
            v *= math.exp(-drag * h); w *= math.exp(-drag * h); C = np.concatenate([m + B[:, :, 2] * (A1 - MID), m + B[:, :, 2] * (A2 - MID)]); R = np.r_[np.full(n, R1), np.full(n, R2)]; who = np.r_[np.arange(n), np.arange(n)]
            def push(a, c, nrm, rel, gap, share):
                """one blow at c along nrm on lamp a: rel is how fast they close"""
                r = c - m[a]; q = np.cross(r, nrm); j = (1 + bounce) * max(-rel, 0.) / (1 + (q @ q) / GYR) * share; v[a] += nrm * j; w[a] += np.cross(r, nrm * j) / GYR; w[a] *= min(1., 2.6 / (np.linalg.norm(w[a]) + 1e-9)); m[a] += nrm * gap * share
            d = np.linalg.norm(C[:, None] - C[None], axis=2) - R[:, None] - R[None]; J, K = np.nonzero(d < 0)
            for j, k in zip(J, K):
                a, b = who[j], who[k]
                if a >= b or not (go[a] or go[b]): continue
                x = C[j] - C[k]; x /= np.linalg.norm(x) + 1e-9; c = C[k] + x * R[k]; va, vb = v[a] * soft[a] + np.cross(w[a], c - m[a]), v[b] * soft[b] + np.cross(w[b], c - m[b]); rel = (va - vb) @ x; g = -d[j, k]
                if go[a]: push(a, c, x, rel, g, .5 if go[b] else 1.)
                if go[b]: push(b, c, -x, rel, g, .5 if go[a] else 1.)
                if rel < -.02 and t - last.get((a, b), -9) > .3: s.hits.append((t, int(a), int(b)))
                last[a, b] = t
            for q, (nr, dd) in enumerate(walls):
                for j in np.nonzero(C @ nr - R < dd)[0]:
                    a = who[j]
                    if not go[a]: continue
                    c = C[j] - nr * R[j]; rel = (v[a] + np.cross(w[a], c - m[a])) @ nr; push(a, c, nr, rel, dd - (C[j] @ nr - R[j]), 1.)
                    if rel < -.02 and t - last.get((a, -1), -9) > .3: s.hits.append((t, int(a), -1))
                    last[a, -1] = t
            if balls is not None:
                for b in balls(t):
                    x = C - b[:3]; g = np.linalg.norm(x, axis=1) - R - b[3]
                    for j in np.nonzero(g < 0)[0]:
                        a = who[j]; e = x[j] / (np.linalg.norm(x[j]) + 1e-9); c = b[:3] + e * b[3]; rel = (v[a] + np.cross(w[a], c - m[a]) - b[4:7]) @ e; push(a, c, e, rel, -g[j], 1.)
                        if t - last.get((a, -2), -9) > .3: s.hits.append((t, int(a), -2))
                        last[a, -2] = t
            if kick is not None: kick(t, h, v, w, m)
    def __call__(s, k, t):
        i = min(max((t - s.begin) * RATE, 0.), len(s.P) - 1.001); j = int(i); u = i - j; B = s.B[j, k] * (1 - u) + s.B[j + 1, k] * u; q, r = np.linalg.qr(B.astype(float)); return (s.P[j, k] * (1 - u) + s.P[j + 1, k] * u).astype(float), q * np.sign(np.diag(r))
