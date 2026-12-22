"""Clothes cut from flat patterns, sewn, put on a body and left to hang.

A garment is a few flat sheets (u across, v down, in metres). Every rest length is measured on the flat pattern, so a sleeve that is
cut too long has somewhere to go: it folds, where the arm bends and where the cuff stops it. Nothing here draws a fold.
    g = Cloth(); idx = g.sheet(u, v, X0, part); g.weld(a, b); g.pin(ids, frame); g.done()
    drape(g, frames, ...)   the body walks from an easy pose into the final one (frames: one pose vector each) and the cloth follows
    finish(g, ...)          subdivide, give every free edge a thickness, normals"""
import math, sys
from pathlib import Path
import numpy as np
from numba import njit, prange
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from burin import *

class Cloth:
    def __init__(s): s.X, s.UV, s.part, s.kind, s.F, s.cons, s.welds, s.n, s.pins, s.fric = [], [], [], [], [], [], [], 0, [], []
    def sheet(s, u, v, X, part, kind=1, cyc=False, keep=None, bend=1., shear=1., fric=.5, long=True, flip=False):
        """u, v, X: (rows, cols). cyc: the last column is sewn back to the first. keep: False where the pattern is cut away. bend: stiffness of the cloth"""
        R, C = u.shape; idx = np.arange(R * C).reshape(R, C) + s.n; s.n += R * C; keep = np.ones((R, C), bool) if keep is None else keep
        s.X.append(X.reshape(-1, 3)); s.UV.append(np.stack([u, v], -1).reshape(-1, 2)); s.part.append(np.full(R * C, part)); s.kind.append(np.full(R * C, kind)); s.fric.append(np.full(R * C, fric))
        w = (u[:, -1] - u[:, 0]) * C / (C - 1) if cyc else None
        def add(dr, dc, comp, one):
            r, c = np.mgrid[:R, :C]; r2, c2 = r + dr, c + dc; ok = (r2 < R) & (r2 >= 0); wrap = np.zeros_like(c2)
            if cyc: wrap = c2 // C; c2 = c2 % C
            else: ok &= (c2 < C) & (c2 >= 0)
            r, c, r2, c2, wrap = [q[ok] for q in (r, c, r2, c2, wrap)]; du = u[r2, c2] - u[r, c] + (wrap * w[r2] if cyc else 0)
            L = np.hypot(du, v[r2, c2] - v[r, c]); k = keep[r, c] & keep[r2, c2]
            m = max(abs(dr), abs(dc))
            for q in range(1, m): k &= keep[r + dr * q // m, (c + dc * q // m) % C]
            s.cons.append(np.column_stack([idx[r, c], idx[r2, c2], L * (one or 1), np.full(len(r), comp), np.full(len(r), 1. if one else 0.)])[k])
        for dr, dc in ((0, 1), (1, 0)): add(dr, dc, 1e-8, 0)
        for dr, dc in ((1, 1), (1, -1)): add(dr, dc, 2e-6 / shear, 0)
        for dr, dc in ((0, 2), (2, 0)): add(dr, dc, 2e-5 / bend, 0)
        if long:
            for dr, dc in ((0, 4), (4, 0), (3, 3), (3, -3)): add(dr, dc, 1.2e-4 / bend, .93)
        r, c = np.mgrid[:R - 1, :C if cyc else C - 1]; r, c = r.ravel(), c.ravel(); c2 = (c + 1) % C; k = keep[r, c] & keep[r + 1, c] & keep[r, c2] & keep[r + 1, c2]
        a, b, d, e = idx[r, c][k], idx[r, c2][k], idx[r + 1, c][k], idx[r + 1, c2][k]; alt = ((r + c) % 2 == 0)[k][:, None]
        o = [0, 2, 1] if flip else [0, 1, 2]; s.F.append(np.where(alt, np.column_stack([a, d, e]), np.column_stack([a, d, b]))[:, o]); s.F.append(np.where(alt, np.column_stack([a, e, b]), np.column_stack([b, d, e]))[:, o])
        return idx
    def weld(s, a, b): s.welds.append(np.column_stack([np.ravel(a), np.ravel(b)]))
    def pin(s, ids, frame): s.pins.append((np.ravel(ids), frame))
    def link(s, a, b, L, comp=1e-7): s.cons.append(np.column_stack([np.ravel(a), np.ravel(b), np.full(np.size(a), L), np.full(np.size(a), comp), np.zeros(np.size(a))]))
    def done(s):
        X, UV = np.concatenate(s.X), np.concatenate(s.UV); root = np.arange(s.n)
        def find(i):
            while root[i] != i: root[i] = root[root[i]]; i = root[i]
            return i
        for w in s.welds:
            for a, b in w:
                a, b = find(int(a)), find(int(b)); root[max(a, b)] = min(a, b)
        root = np.array([find(i) for i in range(s.n)]); F = np.concatenate(s.F); used = np.zeros(s.n, bool); used[root[F].ravel()] = True
        new = np.full(s.n, -1); ids = np.flatnonzero(used & (root == np.arange(s.n))); new[ids] = np.arange(len(ids)); m = new[root]
        cnt = np.zeros(len(ids)); x = np.zeros((len(ids), 3)); ok = m >= 0; np.add.at(x, m[ok], X[ok]); np.add.at(cnt, m[ok], 1); s.x = x / cnt[:, None]
        s.fuv = UV[F]; s.f = m[F]; s.fpart = np.concatenate(s.part)[F[:, 0]]; s.k = np.concatenate(s.kind)[ids]; s.fr = np.concatenate(s.fric)[ids]                 # uv lives on the corners of faces: a seam has two
        c = np.concatenate(s.cons); i, j = m[c[:, 0].astype(int)], m[c[:, 1].astype(int)]; g = (i >= 0) & (j >= 0) & (i != j); rng = np.random.default_rng(1)
        c = c[g]; i, j = i[g], j[g]; o = rng.permutation(len(i)); s.ci, s.cj, s.cl, s.cc, s.c1 = i[o].astype(np.int64), j[o].astype(np.int64), c[o, 2], c[o, 3], c[o, 4]
        s.map = m; s.pinned = [(np.unique(m[a]), f) for a, f in s.pins]
        good = (s.f[:, 0] != s.f[:, 1]) & (s.f[:, 1] != s.f[:, 2]) & (s.f[:, 0] != s.f[:, 2]); s.f, s.fuv, s.fpart = s.f[good], s.fuv[good], s.fpart[good]
        # two rings of neighbours, who never collide with one another
        e = s.cl < .075; from scipy.sparse import coo_matrix; n = len(ids); A = coo_matrix((np.ones(2 * e.sum()), (np.r_[s.ci[e], s.cj[e]], np.r_[s.cj[e], s.ci[e]])), (n, n)).tocsr(); A = (A + A @ A).tocsr(); A.sort_indices()
        s.np_, s.ni = A.indptr.astype(np.int64), A.indices.astype(np.int64); return s

@njit(fastmath=True)
def cons_pass(X, w, I, J, L, A, O, lam, dt2):
    for q in range(I.shape[0]):
        i, j = I[q], J[q]; wi, wj = w[i], w[j]
        if wi + wj == 0: continue
        dx, dy, dz = X[i, 0] - X[j, 0], X[i, 1] - X[j, 1], X[i, 2] - X[j, 2]; d = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12; c = d - L[q]
        if O[q] > 0 and c > 0: continue
        s = -c / (wi + wj + A[q] / dt2) / d; X[i, 0] += wi * s * dx; X[i, 1] += wi * s * dy; X[i, 2] += wi * s * dz; X[j, 0] -= wj * s * dx; X[j, 1] -= wj * s * dy; X[j, 2] -= wj * s * dz
@njit(parallel=True, fastmath=True)
def body_pass(body, X, Q, w, kind, fr, P, P0, thick):
    """push out of the body, and let the body's own movement and friction carry the cloth along"""
    for i in prange(X.shape[0]):
        if w[i] == 0: continue
        x, y, z = X[i]; d = body(x, y, z, P, kind[i])
        if d < thick:
            e = 1e-3; gx = body(x + e, y, z, P, kind[i]) - body(x - e, y, z, P, kind[i]); gy = body(x, y + e, z, P, kind[i]) - body(x, y - e, z, P, kind[i]); gz = body(x, y, z + e, P, kind[i]) - body(x, y, z - e, P, kind[i])
            n = math.sqrt(gx * gx + gy * gy + gz * gz) + 1e-12; gx /= n; gy /= n; gz /= n; p = min(thick - d, .02); x += gx * p; y += gy * p; z += gz * p
            tx, ty, tz = x - Q[i, 0], y - Q[i, 1], z - Q[i, 2]; k = tx * gx + ty * gy + tz * gz; tx -= k * gx; ty -= k * gy; tz -= k * gz; t = math.sqrt(tx * tx + ty * ty + tz * tz) + 1e-12
            f = min(1., fr[i] * p / t); X[i, 0] = x - tx * f; X[i, 1] = y - ty * f; X[i, 2] = z - tz * f
@njit(fastmath=True)
def self_pass(X, w, np_, ni, h, layer, extra):
    n = X.shape[0]; lo = np.array([X[:, 0].min(), X[:, 1].min(), X[:, 2].min()]); g = h + extra; D = np.empty(3, np.int64)
    for k in range(3): D[k] = int((X[:, k].max() - lo[k]) / g) + 3
    cell = np.empty(n, np.int64)
    for i in range(n): cell[i] = ((int((X[i, 0] - lo[0]) / g) + 1) * D[1] + int((X[i, 1] - lo[1]) / g) + 1) * D[2] + int((X[i, 2] - lo[2]) / g) + 1
    N = D[0] * D[1] * D[2]; st = np.zeros(N + 1, np.int64)
    for i in range(n): st[cell[i] + 1] += 1
    for k in range(N): st[k + 1] += st[k]
    at = st[:-1].copy(); it = np.empty(n, np.int64)
    for i in range(n): it[at[cell[i]]] = i; at[cell[i]] += 1
    for i in range(n):
        for a in range(-1, 2):
            for b in range(-1, 2):
                c0 = cell[i] + (a * D[1] + b) * D[2] - 1
                if c0 < 0 or c0 + 3 > N: continue
                for q in range(st[c0], st[c0 + 3]):
                    j = it[q]
                    if j <= i: continue
                    hh = h + (extra if layer[i] != layer[j] else 0.); dx, dy, dz = X[i, 0] - X[j, 0], X[i, 1] - X[j, 1], X[i, 2] - X[j, 2]; d2 = dx * dx + dy * dy + dz * dz
                    if d2 >= hh * hh or d2 < 1e-14 or w[i] + w[j] == 0: continue
                    u, v = np_[i], np_[i + 1]; near = False
                    while u < v:
                        m = (u + v) // 2
                        if ni[m] == j: near = True; break
                        if ni[m] < j: u = m + 1
                        else: v = m
                    if near: continue
                    d = math.sqrt(d2); s = (hh - d) / d / (w[i] + w[j]) * .8
                    X[i, 0] += w[i] * s * dx; X[i, 1] += w[i] * s * dy; X[i, 2] += w[i] * s * dz; X[j, 0] -= w[j] * s * dx; X[j, 1] -= w[j] * s * dy; X[j, 2] -= w[j] * s * dz
def drape(g, body, frames, pinframe, settle=1.0, move=.9, sub=700, thick=.006, h=.011, extra=.004, damp=1.6, grav=9.8, blow=None, say=True):
    """frames: pose vectors from the easy pose to the final. pinframe(P, name) -> origin and 3x3 axes that a pinned row follows"""
    X = g.x.copy(); V = np.zeros_like(X); w = np.ones(len(X)); dt = 1. / sub; loc = []; Pl = frames[0]
    for ids, f in g.pinned: o, R = pinframe(frames[0], f); loc.append((X[ids] - o) @ R.T); w[ids] = 0
    n0, n1 = int(move * sub), int((move + settle) * sub); k = 0
    for s in range(n1):
        t = min(s / n0, 1.) * (len(frames) - 1); i = min(int(t), len(frames) - 2); a = t - i; P = frames[i] * (1 - a) + frames[i + 1] * a
        Q = X.copy(); V[:, 2] -= grav * dt * (w > 0)
        if blow is not None: V += blow(X, s * dt) * dt
        V *= 1 - damp * dt * (1 if s < n1 * .8 else 4); q = np.linalg.norm(V, axis=1, keepdims=True); V *= np.minimum(1, 3. / (q + 1e-9)); X = X + V * dt
        for (ids, f), l in zip(g.pinned, loc): o, R = pinframe(P, f); X[ids] = o + l @ R
        cons_pass(X, w, g.ci, g.cj, g.cl, g.cc, g.c1, None, dt * dt); cons_pass(X, w, g.ci[::-1], g.cj[::-1], g.cl[::-1], g.cc[::-1], g.c1[::-1], None, dt * dt)
        if s % 3 == 0: self_pass(X, w, g.np_, g.ni, h, g.k, extra)
        body_pass(body, X, Q, w, g.k, g.fr, P, Pl, thick); Pl = P; V = (X - Q) / dt
    if say: print('  cloth', len(X), 'points, at rest to %.1f mm/s' % (np.median(np.linalg.norm(V, axis=1)) * 1000), flush=True)
    g.x = X; return g

# ------------------------------------------------------------------ from a net of points to a surface
def edges(f):
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); u, inv, cnt = np.unique(e, axis=0, return_inverse=True, return_counts=True); return u, inv.reshape(3, -1).T, cnt
def loop(x, f, fuv, fpart):
    """one step of Loop's subdivision; free edges stay edges"""
    e, fe, cnt = edges(f); n = len(x); opp = np.zeros((len(e), 3)); 
    for k, o in ((0, 2), (1, 0), (2, 1)): np.add.at(opp, fe[:, k], x[f[:, o]])
    mid = x[e].sum(1); inn = cnt == 2; E = np.where(inn[:, None], mid * .375 + opp * .125, mid * .5)
    nb = np.zeros((n, 3)); val = np.zeros(n); np.add.at(nb, e[:, 0], x[e[:, 1]]); np.add.at(nb, e[:, 1], x[e[:, 0]]); np.add.at(val, e.ravel(), 1)
    be = e[cnt == 1]; bb = np.zeros((n, 3)); bc = np.zeros(n); np.add.at(bb, be[:, 0], x[be[:, 1]]); np.add.at(bb, be[:, 1], x[be[:, 0]]); np.add.at(bc, be.ravel(), 1)
    b = 3 / (8 * np.maximum(val, 3)); y = x * (1 - val * b)[:, None] + nb * b[:, None]; B = bc == 2; y[B] = .75 * x[B] + .125 * bb[B]; y[bc > 2] = x[bc > 2]
    m = fe + n; f2 = np.concatenate([np.column_stack([f[:, 0], m[:, 0], m[:, 2]]), np.column_stack([m[:, 0], f[:, 1], m[:, 1]]), np.column_stack([m[:, 2], m[:, 1], f[:, 2]]), m])
    a, c, d = fuv[:, 0], fuv[:, 1], fuv[:, 2]; ac, cd, da = (a + c) / 2, (c + d) / 2, (d + a) / 2
    return np.concatenate([y, E]), f2, np.concatenate([np.stack(q, 1) for q in ((a, ac, da), (ac, c, cd), (da, cd, d), (ac, cd, da))]), np.tile(fpart, 4)
def normals(x, f):
    c = np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]]); n = np.zeros_like(x)
    for k in range(3): np.add.at(n, f[:, k], c)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-15)
def calm(x, f, k, lam=.5, v=None):
    """k steps of smoothing. v: what to smooth, if it is not the place"""
    e, _, cnt = edges(f); q = (x if v is None else v).copy(); val = np.zeros(len(x)); np.add.at(val, e.ravel(), 1); fr = np.zeros(len(x), bool); fr[e[cnt == 1].ravel()] = True
    for i in range(k):
        s = np.zeros_like(q); np.add.at(s, e[:, 0], q[e[:, 1]]); np.add.at(s, e[:, 1], q[e[:, 0]]); d = (s / np.maximum(val, 1)[:, None] - q) * (lam if v is not None or i % 2 == 0 else -lam * 1.04); q += d if v is not None else np.where(fr[:, None], 0, d)
    return q
def finish(g, sub=1, smooth=4, plane=3, thick=.0045):
    """thick: how thick a free edge looks. plane: smoothing of the normals, which is what turns ripples into planes"""
    x, f, fuv, fp = calm(g.x, g.f, smooth), g.f, g.fuv, g.fpart
    for _ in range(sub): x, f, fuv, fp = loop(x, f, fuv, fp)
    x = calm(x, f, smooth); key = f * 64 + fp[:, None]; ids, inv = np.unique(key, return_inverse=True); inv = inv.reshape(f.shape); q = np.zeros(len(ids)); q[inv.ravel()] = fuv[..., 1].ravel()
    e, _, _ = edges(inv); val = np.bincount(e.ravel(), minlength=len(q))                                                                          # the engraver's lines are the weave, with the net's own zigzag taken out
    for _ in range(40): q += .6 * ((np.bincount(e[:, 0], q[e[:, 1]], len(q)) + np.bincount(e[:, 1], q[e[:, 0]], len(q))) / np.maximum(val, 1) - q) * (val >= 5)
    fuv = np.concatenate([fuv, q[inv][..., None]], -1)
    N = normals(x, f)
    if plane: N = calm(x, f, plane, .6, N); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    e, fe, cnt = edges(f); own = np.full(len(e), -1); own[fe.ravel()] = np.repeat(np.arange(len(f)), 3); b = np.flatnonzero(cnt == 1); fi = own[b]; k = np.argmax(fe[fi] == b[:, None], 1); a, c = f[fi, k], f[fi, (k + 1) % 3]     # a rim, turned in
    ids = np.unique(np.r_[a, c]); new = np.full(len(x), -1); new[ids] = np.arange(len(ids)) + len(x); x2 = x[ids] - N[ids] * thick * 2
    ca, cc = fuv[fi, k], fuv[fi, (k + 1) % 3]; rim = np.concatenate([np.column_stack([a, new[a], c]), np.column_stack([c, new[a], new[c]])]); ruv = np.concatenate([np.stack([ca, ca, cc], 1), np.stack([cc, ca, cc], 1)])
    # the rim has its own corners' normals: it faces the way the edge faces
    V = np.concatenate([x, x2]); F = np.concatenate([f, rim]); fn = N[f]; rn = np.cross(V[rim[:, 1]] - V[rim[:, 0]], V[rim[:, 2]] - V[rim[:, 0]]); rn /= np.linalg.norm(rn, axis=1, keepdims=True) + 1e-12
    FN = np.concatenate([fn, np.repeat(rn[:, None], 3, 1)]); return dict(v=V, f=F, n=FN, uv=np.concatenate([fuv, ruv]), part=np.r_[fp, np.tile(fp[fi], 2)], rim=np.r_[np.zeros(len(f), int), np.ones(len(rim), int)])
