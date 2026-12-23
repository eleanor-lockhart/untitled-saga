"""shards.py: rings of the tunnel that are not whole any more, and what they break into. bore.hoop is a whole ring; this is any piece of one, from any side, turning any way, with torn ends.
Same units as bore (radii of the way), same width, same joints, same engraver (bore.cut); it only adds, bore.py is not touched.

    r = arc(c, n, up, R, a0, a1, ...)          one piece: c the middle of the ring it was part of, n the way through that ring, up: where 90 degrees is; from a0 to a1 (degrees)
    rows = torn(r, seed)                       the same piece with its ends broken off block by block: a list of rows
    rows = moved(rows, about, spin, shift)     a list of rows turned as one body: spin a 3x3 matrix about the point `about`, then shifted
    draw(pic, cam, rows, ramps, lights=[...])  into a bore.Pic, nearest wins. lights are bore.lamp(...) rows. ramps, stage: registers for [side, inner edge, outer edge, broken end] x stage of colour x 6
    middle(r)                                  the middle of the piece itself

A piece carries: seed (its joints), bright, d (which stage of colour it is at), fast (how far it goes over the page in one frame, in widths: past .005 its lines close into flat tone, or they would flicker), lamp (how much of a carried light it takes), core (1: where it is nearer than `near` (radii) its flat side goes dark and only the edges of it keep their colour: a bright thing that size, passing, is a flash), line (0..1: the tone of a thin line along the edges of its outer face and round its broken ends, so that a dark one can be read before we are at it)."""
import math, pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
import numpy as np, cv2
from numba import njit, prange
import bore as B
from bore import TH, TAU, LIN, ln, clamp, h2, J
NA = 30
@njit(**J)
def step(x, a, b): q = clamp((x - a) / (b - a), 0., 1.); return q * q * (3 - 2 * q)
@njit(**J)
def hit(A, k, ox, oy, oz, dx, dy, dz, best):
    """nearest crossing of piece k before `best`: (t, face 0 flat side / 1 inner edge / 2 outer edge / 3 broken end, angle, along -1..1, radius)"""
    px, py, pz = ox - A[k, 20], oy - A[k, 21], oz - A[k, 22]; b = px * dx + py * dy + pz * dz; c = px * px + py * py + pz * pz - A[k, 23] ** 2
    if b * b - c <= 0 or (c > 0 and b > 0): return 1e9, -1, 0., 0., 0.
    px, py, pz = ox - A[k, 0], oy - A[k, 1], oz - A[k, 2]
    pa, qa = px * A[k, 3] + py * A[k, 4] + pz * A[k, 5], dx * A[k, 3] + dy * A[k, 4] + dz * A[k, 5]
    pu, qu = px * A[k, 6] + py * A[k, 7] + pz * A[k, 8], dx * A[k, 6] + dy * A[k, 7] + dz * A[k, 8]
    pv, qv = px * A[k, 9] + py * A[k, 10] + pz * A[k, 11], dx * A[k, 9] + dy * A[k, 10] + dz * A[k, 11]
    r1, r2, h, a0, w = A[k, 12], A[k, 13], A[k, 14], A[k, 15], A[k, 16] - A[k, 15]; whole = w >= TAU - 1e-6; t0 = best; fc = -1; an = 0.; al = 0.; ra = 0.
    if abs(qa) > 1e-9:
        for s in (-1., 1.):
            t = (s * h - pa) / qa
            if t <= 1e-4 or t >= t0: continue
            u, v = pu + qu * t, pv + qv * t; r = math.sqrt(u * u + v * v)
            if r < r1 or r > r2: continue
            a = math.atan2(v, u); q = (a - a0) / TAU
            if whole or (q - math.floor(q)) * TAU <= w: t0 = t; fc = 0; an = a; al = s; ra = r
    X = qu * qu + qv * qv; Y = pu * qu + pv * qv
    if X > 1e-12:
        q = Y * Y - X * (pu * pu + pv * pv - r2 * r2)
        if q > 0:
            t = (-Y - math.sqrt(q)) / X; a = pa + qa * t
            if 1e-4 < t < t0 and abs(a) <= h:
                e = math.atan2(pv + qv * t, pu + qu * t); q = (e - a0) / TAU
                if whole or (q - math.floor(q)) * TAU <= w: t0 = t; fc = 2; an = e; al = a / h; ra = r2
        q = Y * Y - X * (pu * pu + pv * pv - r1 * r1)
        if q > 0:
            t = (-Y + math.sqrt(q)) / X; a = pa + qa * t
            if 1e-4 < t < t0 and abs(a) <= h:
                e = math.atan2(pv + qv * t, pu + qu * t); q = (e - a0) / TAU
                if whole or (q - math.floor(q)) * TAU <= w: t0 = t; fc = 1; an = e; al = a / h; ra = r1
    if not whole:
        for s in range(2):
            e = a0 + w * s; c, n = math.cos(e), math.sin(e); q = -n * qu + c * qv
            if abs(q) < 1e-12: continue
            t = -(-n * pu + c * pv) / q
            if t <= 1e-4 or t >= t0: continue
            r = c * (pu + qu * t) + n * (pv + qv * t); a = pa + qa * t
            if r1 <= r <= r2 and abs(a) <= h: t0 = t; fc = 3; an = e + (1e-6 if s == 0 else -1e-6); al = a / h; ra = r
    return (t0, fc, an, al, ra) if fc >= 0 else (1e9, -1, 0., 0., 0.)
@njit(parallel=True, fastmath=True, cache=True)
def _look(W, H, C, A, X, Lt, KD, amb, fog, base, ref, near):
    """X: the window of the page each piece is in. KD: towards the light they are seen by; amb: what gets everywhere, for each kind of face; fog: how soon distance takes it; ref: distance at which nothing has been taken yet"""
    M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); K = np.zeros((H, W), np.float32); G = np.full((H, W), 15, np.int16); Z = np.full((H, W), 1e9, np.float32)
    P = np.ones((H, W), np.float32); D = np.zeros((H, W), np.float32); Bn = np.zeros((H, W), np.float32); n = A.shape[0]
    for j in prange(H):
        for k in range(n):
            if j < X[k, 1] or j >= X[k, 3]: continue
            for i in range(X[k, 0], X[k, 2]):
                sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W
                dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; g = ln(dx, dy, dz); dx /= g; dy /= g; dz /= g
                t, fc, a, al, r = hit(A, k, C[0], C[1], C[2], dx, dy, dz, float(Z[j, i]))
                if fc < 0: continue
                x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; px = t / (g * W); cu, cv = math.cos(a), math.sin(a)
                ex, ey, ez = cu * A[k, 6] + cv * A[k, 9], cu * A[k, 7] + cv * A[k, 10], cu * A[k, 8] + cv * A[k, 11]
                if fc == 0: nx, ny, nz = al * A[k, 3], al * A[k, 4], al * A[k, 5]; ph = r * 90.
                elif fc == 3:
                    s = 1. if abs(a - A[k, 15]) > 1e-3 else -1.; nx, ny, nz = s * (-cv * A[k, 6] + cu * A[k, 9]), s * (-cv * A[k, 7] + cu * A[k, 10]), s * (-cv * A[k, 8] + cu * A[k, 11]); ph = r * 90. + al * 3.
                else: s = 1. if fc == 2 else -1.; nx, ny, nz = s * ex, s * ey, s * ez; ph = al * A[k, 14] * 90.
                sd = A[k, 17]; lit = max(nx * KD[0] + ny * KD[1] + nz * KD[2], 0.); tone = (amb[fc] + (1 - amb[fc]) * lit) * A[k, 18] * math.exp(-max(t - ref, 0.) * fog)
                if fc == 0 and A[k, 28] > 0 and min(r - A[k, 12], A[k, 13] - r) > .15 * (A[k, 13] - A[k, 12]): tone *= 1 - A[k, 28] * step(-t, -near[1], -near[0])        # close to the camera only its edges keep the light (flash.py)
                if A[k, 29] > 0 and ((fc == 2 and abs(al) > .90) or (fc == 3 and max(abs(al), abs(2 * (r - A[k, 12]) / (A[k, 13] - A[k, 12]) - 1)) > .84)): tone = max(tone, A[k, 29])        # a line of light along the edges of its thickness, and round a broken end
                nb = A[k, 24]; q = a / TAU * nb; b = math.floor(q); f = q - b - .5; hb = h2(b % nb, sd + 31); tone *= 1. + .10 * (h2(math.floor(b / 7.), sd + 23) - .5)
                e = (.5 - abs(f)) * TAU / nb * r; wide = .0008 + .010 * max(hb - .80, 0.) if hb > .55 else -1.; seam = fc != 3 and f > 0 and e < max(wide, .6 * px if wide > 0 else -1.) and TAU / nb * r / px > 9
                if seam: tone *= .15
                kk = 0.; gg = 15
                for l in range(Lt.shape[0]):
                    if Lt[l, 8] <= 0: continue
                    lx, ly, lz = Lt[l, 0] - x, Lt[l, 1] - y, Lt[l, 2] - z; q = ln(lx, ly, lz) + 1e-9; lx /= q; ly /= q; lz /= q; co = -(lx * Lt[l, 3] + ly * Lt[l, 4] + lz * Lt[l, 5]); at = step(co, Lt[l, 6], Lt[l, 7]) if Lt[l, 6] > -1 else 1.
                    if at <= 0: continue
                    nl = nx * lx + ny * ly + nz * lz; lam = Lt[l, 8] * at / (1 + (q / Lt[l, 9]) ** 2) * (1 - Lt[l, 11] + Lt[l, 11] * max(nl, 0.)) * A[k, 26]
                    if lam < .03: continue
                    dark = False
                    for m in range(n):
                        if m != k and hit(A, m, x + nx * 1e-3, y + ny * 1e-3, z + nz * 1e-3, lx, ly, lz, q - .004)[1] >= 0: dark = True; break
                    if dark: continue
                    if seam: lam *= .2
                    if lam > kk: kk = lam; gg = int(Lt[l, 10])
                fl = step(A[k, 25], .0030, .0060)
                if A[k, 27] > 0: ph = (i * .42 + j * .91) / base                                                   # its lines stand still on the page while it moves
                M[j, i] = (k % 4000) * 4 + fc; T[j, i] = clamp(tone, 0., 1.); F[j, i] = ph; K[j, i] = min(kk, 1.); G[j, i] = gg; Z[j, i] = t; D[j, i] = A[k, 19]; Bn[j, i] = fl
    return M, T, F, K, G, Z, P, D, Bn
# ------------------------------------------------------------------ pieces
def _bound(r):
    w = r[16] - r[15]; c = np.array(r[:3]); e1, e2 = np.array(r[6:9]), np.array(r[9:12]); rm = (r[12] + r[13]) / 2
    if w >= math.pi: return [*c, math.hypot(r[13], r[14])]
    a = (r[15] + r[16]) / 2; g = c + rm * (math.cos(a) * e1 + math.sin(a) * e2); far = max(math.dist((rr * math.cos(b), rr * math.sin(b)), (rm * math.cos(a), rm * math.sin(a))) for b in (r[15], r[16], a) for rr in (r[12], r[13])); return [*g, math.hypot(far, r[14]) * 1.001]
def arc(c, n, up, R, a0=0., a1=360., thick=.055, wide=TH, seed=7, bright=1., d=0., fast=0., lamp=1., e1=None, page=0., core=0., line=0.):
    n = np.array(n, float); n /= np.linalg.norm(n); u = np.array(up, float); u -= n * (u @ n); u /= np.linalg.norm(u); m = np.cross(u, n) if e1 is None else np.array(e1, float)
    r = [*c, *n, *m, *u, R - thick, R, wide / 2, math.radians(a0), math.radians(a1), seed, bright, d, 0, 0, 0, 0, max(round(180 * R), 8), fast, lamp, page, core, line]; r[20:24] = _bound(r); return r
def middle(r): a = (r[15] + r[16]) / 2; return np.array(r[:3]) + (r[12] + r[13]) / 2 * (math.cos(a) * np.array(r[6:9]) + math.sin(a) * np.array(r[9:12]))
def torn(r, seed=1, reach=.055, ends=(1, 1), cells=(2, 4)):
    """the piece, and at each end what is left standing of the blocks it broke across: some reach further than others. reach: how far, at most, in radii of the way"""
    out = [r]; g = np.random.default_rng(seed); nr, nh = cells
    for e in (0, 1):
        if not ends[e]: continue
        for i in range(nr):
            for k in range(nh):
                q = g.random() ** 1.5 * reach * (1.25 if (k in (0, nh - 1)) == (g.random() < .5) else .7) / r[13]
                if q * r[13] < .006: continue
                s = list(r); s[12] = r[12] + (r[13] - r[12]) * i / nr; s[13] = r[12] + (r[13] - r[12]) * (i + 1) / nr; h0, h1 = -r[14] + 2 * r[14] * k / nh, -r[14] + 2 * r[14] * (k + 1) / nh; s[14] = (h1 - h0) / 2; o = (h0 + h1) / 2
                for v in range(3): s[v] = r[v] + r[3 + v] * o
                s[15], s[16] = (r[15] - q, r[15] + 1e-4) if e == 0 else (r[16] - 1e-4, r[16] + q); s[20:24] = _bound(s); out.append(s)
    return out
def turn(axis, a):
    """rotation by a radians about an axis (rows are images of the axes: use it as moved() does)"""
    k = np.array(axis, float); k /= np.linalg.norm(k); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
def moved(rows, about, spin, shift=(0, 0, 0), **kw):
    g = np.array(about, float); o = []; at = dict(bright=18, d=19, fast=25, lamp=26, page=27)
    for r in rows:
        s = list(r); s[:3] = g + spin @ (np.array(r[:3]) - g) + np.array(shift, float)
        for k in (3, 6, 9): s[k:k + 3] = spin @ np.array(r[k:k + 3])
        for k, v in kw.items(): s[at[k]] = v
        s[20:24] = _bound(s); o.append(s)
    return o
def _windows(A, cam, w, h):
    f = w * cam.mm / 36; X = np.zeros((len(A), 4), np.int64)
    for k, r in enumerate(A):
        v = r[20:23] - cam.eye; d = v @ cam.f; R = r[23]
        if d < -R: continue
        if d < R * 1.05: X[k] = (0, 0, w, h); continue
        x, y = w / 2 + f * (v @ cam.r) / d, h / 2 - f * (v @ cam.u) / d; q = f * R / math.sqrt(max(d * d - R * R, 1e-12)) * math.hypot(1., max(abs(x - w / 2), abs(y - h / 2)) / f) + 2; X[k] = (max(int(x - q), 0), max(int(y - q), 0), min(int(x + q) + 1, w), min(int(y + q) + 1, h))
    return X
def draw(pic, cam, rows, ramps, stage=(0., 1., 2., 3.), lights=(), key=(0, 0, 1), amb=(.30, .12, .14, .30), fog=.6, ref=.3, halo=5., pitch=8., full=.72, near=(.36, .50)):
    """into pic (bore.Pic), nearest wins. -> which samples are theirs, or None if nothing of them is on the page"""
    if not len(rows): return None
    h, w = pic.Z.shape; A = np.array(rows, float); X = _windows(A, cam, w, h); on = (X[:, 2] > X[:, 0]) & (X[:, 3] > X[:, 1])
    if not on.any(): return None
    k = np.array(key, float); k /= np.linalg.norm(k); base = pitch * w / 1920; M, T, F, K, G, Z, P, D, Bn = _look(w, h, cam.row(), A[on], X[on], np.array(lights, float).reshape(-1, 14), k, np.array(amb, float), fog, base, ref, near)
    m = M >= 0
    if not m.any(): return None
    if halo > 0:
        q = max(1, round(halo * w / 1920)); K_ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * q + 1,) * 2); wide = (cv2.dilate(m.astype(np.uint8), K_) > 0) & ~m; near = cv2.erode(Z, K_); pic.img[wide & (near < pic.Z)] = LIN[0]
    y, x = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0)); s = (slice(max(y[0] - 1, 0), y[-1] + 2), slice(max(x[0] - 1, 0), x[-1] + 2)); c = lambda q: np.ascontiguousarray(q[s])
    im = B.cut(c(M), c(T), c(F), c(K), c(G), c(D), c(P), np.zeros_like(c(T)), c(Bn), base, .08, LIN, np.asarray(ramps, np.int64), np.asarray(stage, float), full); see = m[s] & (Z[s] < pic.Z[s]); pic.img[s][see] = im[see]; pic.Z[s][see] = Z[s][see]
    out = np.zeros_like(m); out[s] = see; return out
