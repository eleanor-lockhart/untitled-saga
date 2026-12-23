"""The thing in the tunnel. One long body made of rings, seven blue pores in a row behind the head, and an end that is all mouth. No eyes. Nobody ever sees where it stops.

USE IT (any units, as long as the camera, the curve, r, the depth and the lights share them. In the tunnel that is bore's: radii of the way. In metres r = 13 to 16)

    from beast import *                                  # saga/shift/lamprey on sys.path
    b  = Beast(P, r=R0, side=(0, -1, 0), gape=1., turn=.3, tilt=(.2, 0), pores=1.)
         P      points along its middle, HEAD FIRST, (n, 3). It is made smooth for you. Give it more length than the picture needs
         r      half its thickness. R0 = .104 of the way = 17 m: twice as thick as the tug is long; its mouth is two fifths wider. Asleep in the wall it is thinner: r = .0698 is exactly one ring
         side   which way the row of pores looks: one direction, or one for each point of P. Towards the camera, usually
         gape   0 shut (a knot of rings), 1 at rest, 2 as wide as it goes. Or seven numbers, outer ring first: let the outer ones lead, each .04 s before the next, and it shuts like an iris
         turn   radians: its rings of teeth turn against each other, every other one the other way. Slowly
         tilt   (a, b) the flat of the mouth leans towards `side` by a, towards cross(backwards, side) by b, radians. This is how it listens
         pores  0 shut .. 1 open, one number or seven, the first nearest the mouth. .85 + .15 * sin, each a little after the last, is breathing
        lit    how much of its light is left in each, one number or seven. 0: the hole is open and there is nothing in it (K5: it was taken; it did not shut its eyes)
         pore0  where the first pore is, in r behind the rim, if the row has to be somewhere else than behind the head (H3)
         thick  its thickness along it, in r: a number, or a function of the distance. 1 + .25 * exp(-((q - s) / 1.25) ** 2) with s growing is something going down it
         awake  0 asleep in the wall, its joints shut (it is then a ring of the wall) .. 1 its rings stand apart. A number or a function of distance behind the rim, in r
         flat   1 as square as a ring of the wall, 0 round.     slide  its rings run along it by this many r.     mouth=False: only a length of body
    on = draw(img, Z, cam, b, st=st, lights=[...])       # img: linear picture (H, W, 3); Z: distance along the ray (H, W), 1e9 for nothing. Both are changed; nearest wins. Returns the samples it covers
         st     bore's state: it is lit exactly as the wall beside it is. None: only by its own pores and by `lights`
         lights light(pos, power, reach, reg, aim, half, soft, shadow): reg 14 the tanks, 15 the lamp, 12 blue. shadow=True: the teeth throw shadows in it (.5 s more)
         mouth, teeth   how bright the place lights the rings of the mouth and the teeth.   deeper  .4 gives the mouth the colours of the far end of the way: that is how it passes for the way out
         catch  seven numbers, outer ring first, 0 to 1: the lamp then prints only on the points of the teeth, ring by ring.   flank  how much of the lamp its side takes
         cut    the lamp's light ends in a hard edge.   rings  seven numbers: how much of the carried lights each ring of the mouth takes.   dim  two rings in three darker, for speed
         key    (towards the light, towards the light on its far edge) for its body off the wall. Left alone: lit from the left of the picture, a third of it black, D along the edge
         pore   how far the pores light its side.   halo  dark round it, to lift it off the wall (6 is good).   own  a flat tone of its own, for looking at it
    with bore:  pic = bore.view(cam, st, W, H, ...); draw(pic.img, pic.Z, cam, b, st=st, halo=6); im = bore.done(pic)
    without:    img, Z = blank(W, H); draw(img, Z, cam, b); im = burin.down(img, 2)
    b.pore(k) -> where pore k is, which way it looks, the way back along the body.       b.at(q) -> middle, backward, side, third axis, q radii behind the rim

HOW IT BEHAVES. Slowly, smoothly, all of a piece. It stops. It tilts. It comes nearer than it needs to. It never thrashes and never shows its teeth on purpose: the teeth are only there.
Facing you, it is the way out: rings inside rings round a black middle. Give it the place's own light and let the teeth be found late.
On the wall it is a ring of the wall: P along bore.wall(st, y, th, r) with th running round at one y, awake=0, flat=1, skip that ring in the state.

A picture costs .1 to .2 s at 1280 with 8 threads, with shadow=True .5 s more.   uv run python saga/shift/lamprey/beast.py  -> out/shift/wip/beast.png"""
import sys, os, math, pathlib
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[2]
for _p in (str(ROOT / 'saga'), str(HERE.parent / 'common')):
    if _p not in sys.path: sys.path.insert(0, _p)
import numpy as np, cv2
from numba import njit, prange
import burin
from burin import Cam, ln, clamp, h2, vn, LIN, J
TAU = 2 * math.pi; R0 = .104
BODY, LIP, FACE, EDGE, TOOTH, THROAT = range(6)
# ------------------------------------------------------------------ the raster: triangles to samples, nearest wins
@njit(parallel=True, fastmath=True)
def _project(V, C, W, H):
    n = V.shape[0]; S = np.empty((n, 3)); foc = C[12] * W
    for i in prange(n):
        x, y, z = V[i, 0] - C[0], V[i, 1] - C[1], V[i, 2] - C[2]; d = x * C[3] + y * C[4] + z * C[5]; S[i, 2] = d
        if d > 1e-9: S[i, 0] = W / 2 + foc * (x * C[6] + y * C[7] + z * C[8]) / d; S[i, 1] = H / 2 - foc * (x * C[9] + y * C[10] + z * C[11]) / d
        else: S[i, 0] = 0; S[i, 1] = 0
    return S
@njit(parallel=True, fastmath=True)
def _raster(S, Tr, W, H, Q, near, cull):
    """Q: 1 / depth already there (0: nothing). -> which triangle each sample sees (-1 none); Q is updated"""
    nt = Tr.shape[0]; I = np.full((H, W), -1, np.int32); y0 = np.empty(nt, np.int32); y1 = np.empty(nt, np.int32); A = np.empty(nt)
    for t in prange(nt):
        a, b, c = Tr[t, 0], Tr[t, 1], Tr[t, 2]; y0[t] = 1; y1[t] = 0
        if S[a, 2] < near or S[b, 2] < near or S[c, 2] < near: continue
        ar = (S[b, 0] - S[a, 0]) * (S[c, 1] - S[a, 1]) - (S[b, 1] - S[a, 1]) * (S[c, 0] - S[a, 0]); A[t] = ar
        if abs(ar) < 1e-12 or (cull and ar > 0): continue
        lo = min(S[a, 1], S[b, 1], S[c, 1]); hi = max(S[a, 1], S[b, 1], S[c, 1])
        if hi < 0 or lo > H or max(S[a, 0], S[b, 0], S[c, 0]) < 0 or min(S[a, 0], S[b, 0], S[c, 0]) > W: continue
        y0[t] = max(int(math.ceil(lo - .5)), 0); y1[t] = min(int(math.floor(hi - .5)), H - 1)
    nb = 96
    for q in prange(nb):
        r0, r1 = q * H // nb, (q + 1) * H // nb - 1
        for t in range(nt):
            if y1[t] < r0 or y0[t] > r1 or y1[t] < y0[t]: continue
            a, b, c = Tr[t, 0], Tr[t, 1], Tr[t, 2]; ax, ay, bx, by, cx, cy = S[a, 0], S[a, 1], S[b, 0], S[b, 1], S[c, 0], S[c, 1]; ia = 1 / A[t]; za, zb, zc = 1 / S[a, 2], 1 / S[b, 2], 1 / S[c, 2]
            x0 = max(int(math.ceil(min(ax, bx, cx) - .5)), 0); x1 = min(int(math.floor(max(ax, bx, cx) - .5)), W - 1)
            for j in range(max(y0[t], r0), min(y1[t], r1) + 1):
                y = j + .5
                for i in range(x0, x1 + 1):
                    x = i + .5; w0 = ((bx - x) * (cy - y) - (by - y) * (cx - x)) * ia; w1 = ((cx - x) * (ay - y) - (cy - y) * (ax - x)) * ia; w2 = 1 - w0 - w1
                    if w0 < -1e-7 or w1 < -1e-7 or w2 < -1e-7: continue
                    z = w0 * za + w1 * zb + w2 * zc
                    if z > Q[j, i]: Q[j, i] = z; I[j, i] = t
    return I
# ------------------------------------------------------------------ its shape. Everything in body radii (r = 1) until the last moment
PITCH, JIT = .44, .80           # from one joint to the next, on the whole; and how far each joint is out of its place, so that no two segments are as long
PORE0, PSTEP, PSIZE, PANG = 2.2, .80, .118, 0.    # the first pore behind the rim, from one to the next, their radius, and where round the body (radians from `side`)
CLEAR = .27                     # no joint nearer to the middle of a pore than this
FLARE, NR, NT = 1.42, 7, 22     # the disc is this much wider than the body; rings in the mouth; teeth in each
# the mouth's rings, outer to inner, as shares of the disc: (hole radius, how deep). shut, at rest, wide
SHUT = np.array([[.70, .52, .37, .245, .14, .06, .012], [.09, .10, .10, .08, .05, .01, -.05]])
REST = np.array([[.905, .785, .67, .565, .47, .385, .31], [-.02, -.05, -.095, -.155, -.235, -.335, -.46]])
WIDE = np.array([[.955, .895, .83, .765, .70, .635, .57], [-.02, -.06, -.12, -.20, -.30, -.42, -.56]])
TLEN = np.array([.055, .068, .084, .103, .125, .150, .175])
class Mesh:
    def __init__(s): s.V, s.A, s.T, s.M, s.n = [], [], [], [], 0
    def grid(s, P, a, b, e, mat, N=None, flip=False):
        """P (n, m, 3) a sheet of points; a, b, e its three numbers at each; the normal comes from the sheet"""
        n, m = P.shape[:2]
        if N is None:
            di, dj = np.gradient(P, axis=0), np.gradient(P, axis=1); N = np.cross(di, dj); N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-20
            if flip: N = -N
        f = lambda q: np.broadcast_to(np.asarray(q, float), (n, m)).reshape(-1, 1)
        s.V.append(P.reshape(-1, 3)); s.A.append(np.hstack([N.reshape(-1, 3), f(a), f(b), f(e)])); i = np.arange(n * m).reshape(n, m) + s.n
        q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4); t = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); s.T.append(t); s.M.append(np.full(len(t), mat)); s.n += n * m
    def done(s): return np.vstack(s.V), np.vstack(s.A), np.vstack(s.T).astype(np.int32), np.concatenate(s.M).astype(np.int16)
def _spline(P):
    from scipy.interpolate import CubicSpline
    P = np.array(P, float); d = np.linalg.norm(np.diff(P, axis=0), axis=1); k = np.r_[True, d > 1e-9]; P = P[k]; d = d[d > 1e-9]; s = np.r_[0, np.cumsum(d)]
    if len(P) < 3: return s[-1], lambda q: np.stack([np.interp(q, s, P[:, c]) for c in range(3)], -1)
    f = CubicSpline(s, P); u = np.linspace(0, s[-1], max(len(P) * 4, 400)); X = f(u); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; return L[-1], lambda q: f(np.interp(q, L, u))
def mouth_shape(gape):
    """hole radius and depth of each ring. gape 0 shut, 1 at rest, 2 as wide as it goes; a number, or one for each of the seven (outer first)"""
    g = np.broadcast_to(np.asarray(gape, float), (NR,)); a = np.clip(g, 0, 1); b = np.clip(g - 1, 0, 1); a = a * a * (3 - 2 * a); return SHUT * (1 - a) + REST * (a - b) + WIDE * b
class Beast:
    """P: points along its middle, HEAD FIRST. r: half its thickness in the same units.
    side: which way the row of pores faces: a direction, or one for each point of P.     pores: 0 shut .. 1 open, a number or seven of them.
    gape: see mouth_shape.     turn: radians, every other ring of the mouth the other way.     slide: how far its rings have moved along it, in body radii (only the rings, not the pores: leave it at 0 when P itself moves)
    awake: 0 it lies in the wall and its joints are shut .. 1 its rings stand apart. A number or a function of the distance behind the rim (body radii)
    flat: 0 round .. 1 as square as a ring of the wall. A number or a function of the distance"""
    def __init__(s, P, r, side=(0, 0, 1), pores=1., gape=1., turn=0., awake=1., flat=0., slide=0., tilt=(0., 0.), thick=1., seed=11, mouth=True, pitch=PITCH, bright=1., pore0=PORE0, lit=1.):
        s.tilt = tilt; s.pore0 = float(pore0); s.thick = thick if callable(thick) else (lambda q: np.full(np.shape(q), float(thick)))
        s.r, s.seed, s.turn, s.slide, s.pitch, s.bright, s.mouth = float(r), seed, turn, slide, pitch, bright, mouth; L, f = _spline(P); s.len = L / r; s.f = lambda q: f(np.clip(np.asarray(q, float), 0, None) * r) if True else None
        S_ = np.array(side, float); n = len(P)
        if S_.ndim == 1: s.side = lambda q: np.broadcast_to(S_, (len(q), 3))
        else:
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.array(P, float), axis=0), axis=1))] / r; d *= s.len / d[-1]; s.side = lambda q: np.stack([np.interp(q, d, S_[:, c]) for c in range(3)], -1)
        s.lit = np.broadcast_to(np.asarray(lit, float), (7,)).copy(); s.pores = np.broadcast_to(np.asarray(pores, float), (7,)).copy(); s.gape = gape; s.awake = awake if callable(awake) else (lambda q: np.full(len(q), float(awake))); s.flat = flat if callable(flat) else (lambda q: np.full(len(q), float(flat)))
        g = np.mean(np.broadcast_to(np.asarray(gape, float), (NR,))[:3]); s.D = 1.12 + (FLARE - 1.12) * min(max(g, 0), 1) + .06 * min(max(g - 1, 0), 1)
    def at(s, q):
        """middle, backward axis, side, and the third axis, at distances q (body radii) behind the rim"""
        q = np.atleast_1d(np.asarray(q, float)); e = .05; C = s.f(q); T = s.f(q + e) - s.f(np.maximum(q - e, 0)); T /= np.linalg.norm(T, axis=1, keepdims=True); N = np.array(s.side(q), float); N = N - T * (N * T).sum(1, keepdims=True); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12; return C, T, N, np.cross(T, N)
    def wide(s, q): q = np.asarray(q, float); return s.thick(q) + (s.D - 1) * (.72 * np.exp(-(np.maximum(q, 0) / .55) ** 2) + .28 * np.exp(-(np.maximum(q, 0) / 1.5) ** 2)) * s.thick(np.zeros_like(q)) if s.mouth else s.thick(q)
    def pore(s, k):
        """where pore k (0 nearest the mouth) is, and which way it looks"""
        q = s.pore0 + PSTEP * k; C, T, N, U = s.at(q); n = N[0] * math.cos(PANG) + U[0] * math.sin(PANG); return C[0] + n * s.r * s.wide(q), n, T[0]
    def mesh(s, eye, nth=72, fine=1.):
        m = Mesh(); r = s.r; p = s.pitch
        # ---- the body, segment by segment, each as long as it likes; at a joint the dark lies a little deeper
        n = int(s.len / p) + 2; k = np.arange(-1, n); no = k - math.floor(s.slide / p); off = (s.slide / p) % 1.; clr = CLEAR if s.slide == 0 else 0.; b0, b1 = joint_at(no, s.seed, p, clr, s.pore0), joint_at(no + 1, s.seed, p, clr, s.pore0); move = (k - no + off) * p; e = np.clip(s.awake(np.maximum((b0 + b1) / 2 + move, 0)), 0, 1); g0, g1 = joint_half(no, s.seed) * e + .004, joint_half(no + 1, s.seed) * e + .004
        L = np.maximum(b1 - b0 - g0 - g1 - .03, .01); f = np.stack([b0, b0 + g0, b0 + g0 + .014, b0 + g0 + .014 + .25 * L, b0 + g0 + .014 + .5 * L, b0 + g0 + .014 + .75 * L, b1 - g1 - .014, b1 - g1], 1); up = e * (.050 * (h2v(no, s.seed + 5) - .5) + .02 * np.clip(L / p - .5, 0, 1)); low = -.080 * e - .004
        lift = np.stack([low, low, up - .012 * e, up + .010 * e, up + .018 * e, up + .010 * e, up - .012 * e, low], 1); sl = np.repeat(e * .035 * h2v(no, s.seed + 6), 8); sa = np.repeat(TAU * h2v(no, s.seed + 7), 8)
        q = (f + move[:, None]).ravel(); lift = lift.ravel(); keep = (q > (.0 if s.mouth else -1)) & (q < s.len - .06); q, lift, sl, sa = q[keep], lift[keep], sl[keep], sa[keep]
        if s.mouth: q, lift, sl, sa = np.r_[0., q], np.r_[0., lift], np.r_[0., sl], np.r_[0., sa]
        C, T, N, U = s.at(q); calm = 1 - np.exp(-(q / 1.4) ** 2) * s.mouth; C = C + (s.r * sl * calm)[:, None] * (np.cos(sa)[:, None] * N + np.sin(sa)[:, None] * U); lift = lift * (.35 + .65 * calm)
        v = np.array(eye, float) - C; l_ = np.linalg.norm(v, axis=1) + 1e-12; th0 = np.unwrap(np.arctan2((v * U).sum(1) / l_, (v * N).sum(1) / l_ + 4e-3)) + math.pi; th = th0[:, None] + np.linspace(0, TAU, nth + 1)[None]; c, z = np.cos(th), np.sin(th)
        fl = np.clip(s.flat(q), 0, 1)[:, None]; mm = 2 + 5 * fl; w = (np.abs(c) ** mm + np.abs(z) ** mm) ** (-1 / mm); wd = (s.wide(q) + lift)[:, None]; P = C[:, None] + r * (wd * w * c)[..., None] * N[:, None] + r * (wd * w * z * (1 - .18 * fl))[..., None] * U[:, None]
        if s.mouth: lean = np.exp(-(q / .62) ** 2)[:, None] * wd * w; P = P - r * (lean * (s.tilt[0] * c + s.tilt[1] * z))[..., None] * T[:, None]
        s.core = np.repeat(C, nth + 1, axis=0); m.grid(P, q[:, None] - s.slide, th, s.awake(q)[:, None], BODY, flip=True)
        if not s.mouth: return m.done()
        # ---- the disc: a lip, then seven rings, each a face and an edge, each with its teeth
        C, T, N, U = (a[0] for a in s.at(0.)); F = -T; N = N + F * s.tilt[0]; U = U + F * s.tilt[1]; F = np.cross(U, N); F /= np.linalg.norm(F); N = N / np.linalg.norm(N); U = np.cross(N, F); s.C0, s.F, s.N, s.U = C, F, N, U; D = s.D * float(s.thick(np.zeros(1))[0]); sh = mouth_shape(s.gape); ph = np.linspace(0, TAU, 145)
        place = lambda rho, phi, z, ox=0., oy=0.: C + r * ((rho * np.cos(phi) + ox)[..., None] * N + (rho * np.sin(phi) + oy)[..., None] * U + np.asarray(z)[..., None] * F)
        a = np.linspace(0, math.pi, 7)[:, None]; m.grid(place(D - .045 + .045 * np.cos(a) + 0 * ph, ph + 0 * a, .05 * np.sin(a) + 0 * ph), a / math.pi, ph, 0., LIP)
        out = D - .09; zo = 0.; nt = NT; t = np.linspace(0, 1, 8); al = np.linspace(0, TAU, 11)
        for k in range(NR):
            q, z = sh[0, k] * D, sh[1, k] * D; ox, oy = .012 * math.cos(k * 2.4 + s.seed) * D, .012 * math.sin(k * 2.4 + s.seed) * D; tw = s.turn * (1 if k % 2 else -1) * (1 - .06 * k); zn = sh[1, k + 1] * D if k < NR - 1 else z - .16 * D
            u = np.linspace(0, 1, 5)[:, None]; rr = q + (out * 1.06 - q) * u; zz = z + .35 * (zo - z) * u ** 2; m.grid(place(rr + 0 * ph, ph + 0 * u, zz + 0 * ph, ox, oy), rr, ph - tw, k + u * .98, FACE)
            u = np.linspace(0, 1, 3)[:, None]; m.grid(place(q + 0 * u + 0 * ph, ph + 0 * u, z + (zn - z) * .62 * u + 0 * ph, ox, oy), u, ph - tw, k, EDGE, flip=True)
            # teeth: hooked, blunt, lying in toward the middle, in rows that curve from ring to ring
            fi = tw + TAU * (np.arange(nt) + .42 * k) / nt; l = TLEN[k] * D * (.9 + .2 * h2v(np.arange(nt), k + s.seed)); b = np.minimum(l * .30, TAU * max(q, .1) / nt * .44); be = np.radians(38 + 62 * t); cx = np.r_[0, np.cumsum(np.sin(be[:-1]) + np.sin(be[1:])) / 2 / 7]; cz = np.r_[0, np.cumsum(np.cos(be[:-1]) + np.cos(be[1:])) / 2 / 7]
            wd = (1 - t ** 1.7) ** .8; ca, sa = np.cos(al), np.sin(al); x = cx[None, :, None] * l[:, None, None] + b[:, None, None] * wd[None, :, None] * .8 * ca * np.cos(be)[None, :, None]; zt = cz[None, :, None] * l[:, None, None] - b[:, None, None] * wd[None, :, None] * .8 * ca * np.sin(be)[None, :, None]
            y = b[:, None, None] * wd[None, :, None] * sa; ro = q + b[:, None, None] * .55 - x; X = ro * np.cos(fi)[:, None, None] - y * np.sin(fi)[:, None, None] + ox; Y = ro * np.sin(fi)[:, None, None] + y * np.cos(fi)[:, None, None] + oy; Pt = C + r * (X[..., None] * N + Y[..., None] * U + (z + zt)[..., None] * F)
            for i in range(nt): m.grid(Pt[i], t[:, None], al, k * 64 + i, TOOTH)
            out, zo = q, z
        # ---- the throat: a way going in, ringed too. It follows the body
        u = np.linspace(0, 1, 33); C1, _, N1, U1 = s.at(np.maximum(-zo + .10 * D + 2.6 * u, 0)); ease = np.clip(u * 3, 0, 1)[:, None]; N1 = N * (1 - ease) + N1 * ease; U1 = U * (1 - ease) + U1 * ease; C1[0] = C + r * (zo - .10 * D) * F
        rr = (out * 1.02 * (1 - .20 * u))[:, None]; m.grid(C1[:, None] + r * ((rr * np.cos(ph))[..., None] * N1[:, None] + (rr * np.sin(ph))[..., None] * U1[:, None]), u[:, None] * 2.6, ph, 0., THROAT, flip=True)
        e = C1[-1]; q = np.array([0., 1.])[:, None] * rr[-1]; m.grid(e + r * ((q * np.cos(ph))[..., None] * N1[-1] + (q * np.sin(ph))[..., None] * U1[-1]), 2.6, ph, 0., THROAT)                # and black at the end of it
        return m.done()
def joint_at(i, seed, p, clear, first): return np.array([jpos(float(j), float(seed), p, clear, first) for j in np.ravel(i)])      # where joint i is, in body radii
def joint_half(i, seed): return .020 + .075 * h2v(i, seed + 41) ** 1.8                              # half of the dark at joint i, in body radii: most are tight, a few have opened
def h2v(i, j): v = np.sin(np.asarray(i) * 127.1 + np.asarray(j) * 311.7) * 43758.5453; return v - np.floor(v)
# ------------------------------------------------------------------ its light
@njit(**J)
def step(x, a, b): q = clamp((x - a) / (b - a), 0., 1.); return q * q * (3 - 2 * q)
@njit(**J)
def rn(th, a, s): return vn(a * math.cos(th) + s * 7.3 + 90, a * math.sin(th) + s * 3.1 + 90)
@njit(fastmath=True)
def jpos(i, sd, p, clear, first):
    """where joint i is, in body radii behind the rim. The nearer one would come to a pore, the more it is pushed aside: a pore has a segment to itself"""
    b = (i + JIT * (h2(i, sd + 40) - .5)) * p
    if clear > 0:
        k = math.floor((b - first) / PSTEP + .5)
        if 0 <= k <= 6: c = first + PSTEP * k; w = .5 * PSTEP; d = b - c; b = c + (1. if d >= 0 else -1.) * (clear + abs(d) * (w - clear) / w)
    return b
@njit(fastmath=True)
def _hole(du, dv, a, vt, vu, vd):
    """looking into a pore: a short way going in, ringed, brighter the deeper. -> (tone, phase)"""
    h1 = .55 * a; vd = max(vd, .05)
    for k in range(9):
        h = h1 * k / 8; u, v = du + vt / vd * h, dv + vu / vd * h; q = math.sqrt(u * u + v * v)
        if q > a * (1 - .10 * h / h1): return .56 + .34 * h / h1, h / h1 * 2.2
    return 1., q / a * 2
@njit(parallel=True, fastmath=True)
def _shade(I, Q, S, A, Tr, Mt, C, W, H, G, PO, Lt, tun, V, RW, SH, SF, KD, CT, RT, VF):
    """G: 0 r, 1 pitch, 2 seed, 3 bright, 4 own tone, 5 the pores' power, 6 lines round it, 7 pore size, 8 pore angle, 9 how much deeper its mouth's colours are than its place, 10 its teeth, 11 mouth bright, 12 only the points of the teeth take the lamp (1), 13 how far the joints keep from the pores, 14 where the first pore is, 15 how much of the lamp its side takes, 16 the lamp's light is cut off below this (0: not), 17 how much darker two rings in three are (0: not), 18 whether RT counts, 19 whether its own body stands in the way of the carried lights (VF: how squarely the round of the body faces each light, at each corner), 20 how far (in pore radii) the bright blue goes round a pore; 0: as it comes, 21 how far its lids are drawn together along the body (0..1), 22 two rings in so many are not dimmed (0: one in three)
    RT: how much of the carried lights each ring of the mouth takes, outer first
    KD: 0-2 towards the light it is seen by, 3-5 towards the light along its far edge.     CT: how much of the lamp each ring of teeth has caught
    Lt rows: 0-2 where, 3 power, 4 reach, 5 which layer (15 lamp, 14 tanks, 12 blue), 6-8 aim, 9-10 cosines, 11 shadow map (-1 none), 12 soft wrap"""
    M = np.full((H, W), -1, np.int32); F = np.zeros((H, W), np.float32); T = np.zeros((H, W), np.float32); X = np.zeros((H, W), np.float32); D = np.zeros((H, W), np.float32); E = np.zeros((H, W), np.float32)
    KL = np.zeros((H, W), np.float32); KE = np.zeros((H, W), np.float32); KB = np.zeros((H, W), np.float32); r = G[0]; sd = G[2]; n = RW.shape[0]
    for j in prange(H):
        for i in range(W):
            t = I[j, i]
            if t < 0: continue
            a, b, c = Tr[t, 0], Tr[t, 1], Tr[t, 2]; ax, ay, bx, by, cx, cy = S[a, 0], S[a, 1], S[b, 0], S[b, 1], S[c, 0], S[c, 1]; ia = 1 / ((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)); px_, py_ = i + .5, j + .5
            w0 = ((bx - px_) * (cy - py_) - (by - py_) * (cx - px_)) * ia; w1 = ((cx - px_) * (ay - py_) - (cy - py_) * (ax - px_)) * ia; w2 = 1 - w0 - w1; w0 /= S[a, 2]; w1 /= S[b, 2]; w2 /= S[c, 2]; q = 1 / (w0 + w1 + w2); w0 *= q; w1 *= q; w2 *= q
            nx, ny, nz = w0 * A[a, 0] + w1 * A[b, 0] + w2 * A[c, 0], w0 * A[a, 1] + w1 * A[b, 1] + w2 * A[c, 1], w0 * A[a, 2] + w1 * A[b, 2] + w2 * A[c, 2]; l = ln(nx, ny, nz) + 1e-12; nx /= l; ny /= l; nz /= l
            sa, th, e = w0 * A[a, 3] + w1 * A[b, 3] + w2 * A[c, 3], w0 * A[a, 4] + w1 * A[b, 4] + w2 * A[c, 4], w0 * A[a, 5] + w1 * A[b, 5] + w2 * A[c, 5]
            sx, sy = (i + .5 - W / 2) / W / C[12], (H / 2 - j - .5) / W / C[12]; d = 1 / Q[j, i]; vx, vy, vz = C[3] + C[6] * sx + C[9] * sy, C[4] + C[7] * sx + C[10] * sy, C[5] + C[8] * sx + C[11] * sy
            x, y, z = C[0] + vx * d, C[1] + vy * d, C[2] + vz * d; l = ln(vx, vy, vz); dist = d * l; vx /= l; vy /= l; vz /= l; m = Mt[t]
            if nx * vx + ny * vy + nz * vz > 0: nx, ny, nz = -nx, -ny, -nz
            # ---- the light of the place: the same sum as the wall's
            dep = 0.; lf = 0.; li = 0.; fac = 0.; fr = 0.
            if tun:
                k = min(max(int((y - RW[0, 0]) / .25), 0), n - 1); ax_, az_ = RW[k, 1] - x, RW[k, 2] - z; q = math.sqrt(ax_ * ax_ + az_ * az_) + 1e-9; tw = math.atan2(-az_, -ax_); dep = V[0] + V[1] * dist + (G[9] if m != BODY else 0.); far = step(dep, .62, .98)
                arm = .5 + .5 * math.cos(tw - V[17] + V[7] + (.55 + .35 * far) * dist); arm = V[8] + (1 - V[8]) * arm; glow = math.exp(-max(V[2] - y, 0.) * V[10]) * V[11] if V[2] > 0 else math.exp(-max(6. - dist, 0.) * V[10]) * V[11]; fog = math.exp(-max(dist - 1.4, 0.) * V[12])
                lf = (1.35 - .06 * step(dep, .15, .4) - 1.0 * step(dep, .55, 1.)) * (.40 - .34 * far + (.66 + .20 * far) * arm) * fog + .20 * glow * arm
                li = (.20 + .22 * step(dep, .1, .5) + .30 * step(dep, .5, 1.)) * ((.45 + .6 * (1 - arm)) * (1 - far) + (.04 + .92 * arm) * far) * (fog * .8 + .2) + glow * ((.36 + .46 * arm) * (1 - far) + (.03 + .85 * arm) * far)
                lf *= V[16]; li *= V[16]; fac = max((nx * ax_ + nz * az_) / q, 0.); fr = max(-ny * (1. if vy >= 0 else -1.), 0.)
            # ---- what it is made of, here
            dark = 1.; ph = 0.; tone = 0.; mix = 0.; mm = m
            if m == BODY:
                q = sa / G[1]; ir = math.floor(q); ph = th * G[6] / TAU; e_ = clamp(e, 0., 1.)
                b0, b1 = jpos(ir, sd, G[1], G[13], G[14]), jpos(ir + 1, sd, G[1], G[13], G[14])
                while sa < b0: ir -= 1; b1 = b0; b0 = jpos(ir, sd, G[1], G[13], G[14])
                while sa >= b1: ir += 1; b0 = b1; b1 = jpos(ir + 1, sd, G[1], G[13], G[14])
                d0, d1 = sa - b0, b1 - sa; jn = ir if d0 < d1 else ir + 1; dj = min(d0, d1); hj = h2(jn, sd + 31)
                q = th / TAU * 26 + h2(jn, sd + 8) * 7; b_ = math.floor(q); hb = h2(b_, sd + 60 + jn); wj = .020 + .075 * h2(jn, sd + 41) ** 1.8                    # the joint, block by block: here shut, there open, here and there a bite out of the edge
                wj = .006 if hb < .16 else wj * (.55 + .9 * hb) + ((.03 + .05 * h2(b_, sd + 91)) * step(.5 - abs(q - b_ - .5), .0, .16) if hb > .93 else 0.)
                wa = .008 + .03 * max(hj - .85, 0.) if hj > .72 else 0.; wj = wa * (1 - e_) + wj * e_                                                           # asleep: as the wall's, most joints too tight to see
                if dj < wj: dark = .30 if e_ < .3 else .30 - .27 * step(e_, .3, .6)
                br = .90 + .20 * h2(ir, sd + 9) if e_ > .5 else 1. + .07 * (h2(ir // 12, sd + 23) - .5)
                br *= 1. + .34 * (rn(sa * .07, 5., sd) * .6 + rn(sa * .07, 17., sd) * .4 - .5); tone = li * (.10 + .95 * fac) + lf * .85 * fr * fr; mix = step(fac * li + .02, 0., (fac * li + fr * fr * lf + .04))
                if tun and e_ > .5:                                                                                                                               # first its joints open; only then does it stand in a light of its own
                    el = step(e_, .5, 1.)
                    q = step(nx * KD[0] + ny * KD[1] + nz * KD[2], .10, .95); rim = step(nx * KD[3] + ny * KD[4] + nz * KD[5], .52, .78) * (1. if q < .15 else 0.); u = (.30 + .75 * lf) * q + (.34 + .45 * li) * rim; tone += (u - tone) * el; mix += ((1. if rim > .02 else .06) - mix) * el
                tone *= br * G[3]; q = th / TAU * 26 + h2(ir, sd + 8) * 7; b_ = math.floor(q); q = abs(q - b_ - .5); hj = h2(b_, sd + 160 + ir)
                if e_ > .3 and hj > .70 and q > .5 - (.012 + .4 * max(hj - .92, 0.)): dark *= .25                                                              # and joints along it, as between two blocks of the wall
            elif m == LIP:
                q = th / TAU * 90; b_ = math.floor(q); hj = h2(b_, sd + 77); ph = sa * 6
                if hj > .62 and abs(q - b_ - .5) > .5 - (.05 + 1.6 * max(hj - .88, 0.)): dark = .1
                tone = (li * fac + lf * (.25 + .6 * fr)) * G[11]; mix = .3
            elif m == FACE:
                w = (e - math.floor(e)); ph = sa * 34; q = h2(int(math.floor(th / TAU * 60)), sd + math.floor(e)); tone = (lf * fr * (.05 + 1.05 * math.exp(-w / .34)) + li * .25 * fac) * G[11] * (.9 + .2 * q); mix = .25
            elif m == EDGE: ph = sa * 5; tone = (li * (.35 + .6 * fac) + lf * .15) * G[11] * (1 - .55 * sa); mix = 1.
            elif m == TOOTH: ph = sa * 7; tone = (lf * (.22 + .85 * fr) + li * .4 * fac) * G[11] * G[10] * (.55 + .6 * sa); mix = .1; mm = TOOTH + 16 + int(e + .5) % 1024 * 8
            elif m == THROAT: ph = sa * 14; q = sa / .22; f = q - math.floor(q); dark = 1. if f < .46 else .25; tone = 0.; mix = 1.
            tone = tone + G[4] * (.35 + .65 * max(-(nx * vx + ny * vy + nz * vz), 0.))
            # ---- lights that are carried
            kl = 0.; ke = 0.; kb = 0.
            for k in range(Lt.shape[0]):
                if Lt[k, 3] <= 0: continue
                lx, ly, lz = Lt[k, 0] - x, Lt[k, 1] - y, Lt[k, 2] - z; q = ln(lx, ly, lz) + 1e-12; lx /= q; ly /= q; lz /= q; at = 1.
                if Lt[k, 10] > -1.5:
                    at = step(-(lx * Lt[k, 6] + ly * Lt[k, 7] + lz * Lt[k, 8]), Lt[k, 10], Lt[k, 9])
                    if at <= 0: continue
                nl = nx * lx + ny * ly + nz * lz; nl = (nl + Lt[k, 12]) / (1 + Lt[k, 12])
                if nl <= 0: continue
                v = Lt[k, 3] * at * nl / (1 + (q / Lt[k, 4]) ** 2)
                if G[19] > 0 and m == BODY: v *= step(w0 * VF[a, k] + w1 * VF[b, k] + w2 * VF[c, k], -.02, .16)
                if v < .012: continue
                if Lt[k, 11] >= 0:
                    # the shadow map: how far out, in each direction round the axis of the mouth, the light gets
                    h = int(Lt[k, 11]); gx, gy, gz = -lx, -ly, -lz
                    if m == BODY and (Lt[k, 0] - SF[h, 9]) * SF[h, 0] + (Lt[k, 1] - SF[h, 10]) * SF[h, 1] + (Lt[k, 2] - SF[h, 11]) * SF[h, 2] > 0: continue                    # it is in the mouth: nothing outside is lit by it
                    ca = gx * SF[h, 0] + gy * SF[h, 1] + gz * SF[h, 2]; cu = gx * SF[h, 3] + gy * SF[h, 4] + gz * SF[h, 5]; cv = gx * SF[h, 6] + gy * SF[h, 7] + gz * SF[h, 8]
                    an = math.acos(clamp(ca, -1., 1.)) / math.pi; ns = SH.shape[1]; w = an / (math.sqrt(cu * cu + cv * cv) + 1e-9) * .5 * (ns - 1); u_, v_ = (cu * w + ns / 2), (cv * w + ns / 2); iu, iv = int(u_), int(v_)
                    if 0 <= iu < ns and 0 <= iv < ns and SH[h, iv, iu] > 0 and q > 1 / SH[h, iv, iu] * 1.0 + .035 * r: continue
                if Lt[k, 5] == 15: kl += v * ((CT[min(int(e + .5) // 64, 6)] * step(sa - .022 * (int(e + .5) // 64), .42, .60) if m == TOOTH else (0. if m != BODY else G[15])) if G[12] > 0 else (1. if m != BODY else G[15]))
                elif Lt[k, 5] == 14: ke += v
                else: kb += v
            # ---- the pores, and what they light
            hot = 0.
            for k in range(PO.shape[0]):
                if PO[k, 10] <= .002 or m != BODY: continue
                gx, gy, gz = x - PO[k, 0], y - PO[k, 1], z - PO[k, 2]; q = ln(gx, gy, gz)
                if q > 5 * r: continue
                a_ = G[7] * PO[k, 10]
                if G[20] > 0: hot = max(hot, step(q / (G[7] * r), G[20] + .4, G[20] - .4) * min(1., PO[k, 10] * 1.5) * (1 - PO[k, 9]))
                if m == BODY and q < 1.6 * G[7] * r:
                    tx, ty, tz = PO[k, 6], PO[k, 7], PO[k, 8]; ux, uy, uz = PO[k, 4] * tz - PO[k, 5] * ty, PO[k, 5] * tx - PO[k, 3] * tz, PO[k, 3] * ty - PO[k, 4] * tx; du, dv = (gx * tx + gy * ty + gz * tz) / r, (gx * ux + gy * uy + gz * uz) / r; a = G[7]; op = clamp(PO[k, 10], .01, 1.); sq = 1 - G[21]; q2 = math.sqrt((du / op) ** 2 + (dv / sq) ** 2); q3 = math.sqrt(du * du + dv * dv)
                    if q2 < a:                                                                                               # between the lids
                        kb, ph = _hole(du / op, dv / sq, a, vx * tx + vy * ty + vz * tz, vx * ux + vy * uy + vz * uz, -(vx * PO[k, 3] + vy * PO[k, 4] + vz * PO[k, 5])); kb = kb if q2 < a * (1 - PO[k, 9]) else 0.; mm = 8 + k; tone = 0.; dark = 1.; kl = 0.; ke = 0.; break
                    if q3 < a * 1.52:                                                                                        # the lids, a thin blue ring, and one wet line of light on the lip
                        q = (gx * (C[9] * .8 - C[6] * .6) + gy * (C[10] * .8 - C[7] * .6) + gz * (C[11] * .8 - C[8] * .6)) / (q3 * r + 1e-9); mm = 8 + k; ph = q3 / a * 2; dark = 1.; kl = 0.; ke = 0.; tone *= .10
                        kb = 1.25 if q > .80 and abs(q3 - a * 1.13) < a * .055 else (.72 if abs(q3 - a * 1.36) < a * .050 or q2 < a * 1.10 else 0.); kb *= (1 - .55 * PO[k, 9]) * clamp(op * 3, 0., 1.) * (1. if G[21] <= 0 or q2 < a * 1.10 else max(0., 1 - 1.9 * G[21])); break
                h = .30 * r; lx, ly, lz = PO[k, 0] + PO[k, 3] * h - x, PO[k, 1] + PO[k, 4] * h - y, PO[k, 2] + PO[k, 5] * h - z; q = ln(lx, ly, lz) + 1e-12; nl = (nx * lx + ny * ly + nz * lz) / q
                if nl > 0: kb += G[5] * PO[k, 10] * (1 - PO[k, 9]) * nl / (1 + (q / (.42 * r)) ** 2.4)
            if m == FACE: q = .16 + .95 * math.exp(-(e - math.floor(e)) / .42); ke *= q; kl *= .4 + .6 * q; kb *= .5
            if m == TOOTH or m == EDGE or m == LIP: kb *= .5
            if m == THROAT: q = clamp(1 - sa / 1.7, 0., 1.); ke *= q * q; kl *= q * q; kb *= q
            if G[17] > 0 and m == BODY and mm == BODY and (ir % 3 != 1 if G[22] <= 0 else ir % int(G[22]) > 1): q = 1 - G[17]; tone *= q; kb *= q; kl *= q; ke *= q
            if G[18] > 0 and (m == FACE or m == EDGE or m == TOOTH or m == LIP): q = RT[0 if m == LIP else min(int(e + .5) // 64 if m == TOOTH else int(e + .001), 6)]; kl *= q; ke *= q; kb *= q
            M[j, i] = mm; F[j, i] = ph; T[j, i] = clamp(tone * dark, 0., 1.); X[j, i] = mix; D[j, i] = min(dep, V[13]) if tun else 0.; KL[j, i] = clamp(kl * (.2 + .8 * dark), 0., 1.); KE[j, i] = clamp(ke * (.1 + .9 * dark), 0., 1.); KB[j, i] = .8 * clamp(kb * (.12 + .88 * dark), 0., .72) if mm < 8 or mm >= 16 else clamp(.8 * kb, 0., 1.); E[j, i] = e if m == BODY else 1.
            if G[16] > 0 and KL[j, i] < G[16]: KL[j, i] = 0.
            if G[20] > 0:                                                                                                    # on its own scale: black 1 2 3 B C A, sixths; the same registers as before, but for the 3
                if mm < 8 or mm >= 16: KB[j, i] = max(min(.6667 * kb * (.12 + .88 * dark), .485), .655 * hot * (.12 + .88 * dark)) if m == BODY else min(.8333 * KB[j, i] * (1.5 if m == LIP else 1.), .655 if m == LIP else .485)
                else: KB[j, i] = .8333 * KB[j, i] if KB[j, i] < .4 else (.3333 + 1.6667 * (KB[j, i] - .4) if KB[j, i] < .6 else .6667 + .8333 * (KB[j, i] - .6))
    return M, F, T, X, D, KL, KE, KB, E
@njit(**J)
def ruled(x, r, fr, px):
    if x <= 0: return 0.
    if x >= 1: return 1.
    if px > .45: return x
    a = clamp((min(x * .25 * (1 + fr), .5) - min(r, 1 - r)) / px + .5, 0., 1.); thin = x * .25 * (1 - fr)
    return max(a, clamp((thin - abs(r - .5)) / px + .5, 0., 1.)) if thin > .15 * px else a
OWNR = np.array([[0, 1, 2, 3, 9, 10], [0, 1, 2, 3, 9, 10]]); TANKR = np.array([0, 1, 13, 14, 14]); BLUER = np.array([0, 1, 2, 11, 12, 10]); BLUER3 = np.array([0, 1, 2, 3, 11, 12, 10])
@njit(parallel=True, fastmath=True)
def _engrave(img, M, F, T, X, D, KL, KE, KB, base, gap, lin, ramps, stage, tankr, bluer):
    """bore.cut's engraving, with a layer for each carried light: E (the tanks) over the place's own colours, blue over that, F over all"""
    H, W = M.shape; ns = len(stage); nl = ramps.shape[2]
    for j in prange(H):
        col = np.zeros(3)
        for i in range(W):
            m = M[j, i]
            if m < 0: continue
            f = F[j, i]; gx = 1e9; gy = 1e9
            if i > 0 and M[j, i - 1] == m: gx = abs(f - F[j, i - 1])
            if i < W - 1 and M[j, i + 1] == m: gx = min(gx, abs(f - F[j, i + 1]))
            if j > 0 and M[j - 1, i] == m: gy = abs(f - F[j - 1, i])
            if j < H - 1 and M[j + 1, i] == m: gy = min(gy, abs(f - F[j + 1, i]))
            if gx > 1e8: gx = 0.
            if gy > 1e8: gy = 0.
            g = math.sqrt(gx * gx + gy * gy) + 1e-7; lv = math.log2(g * base); o = math.floor(lv); fr = lv - o; s = f / 2.0 ** o * .5; r = s - math.floor(s); px = g / 2.0 ** o * .5
            u = clamp(T[j, i], 0., .9999) * (nl - 1); k = int(u); u = clamp((u - k - gap) / (1 - 2 * gap), 0., 1.); d = D[j, i]; q = 0
            while q < ns - 2 and d > stage[q + 1]: q += 1
            mx = clamp((d - stage[q]) / (stage[q + 1] - stage[q]), 0., 1.) if ns > 1 else 0.; q1 = min(q + 1, ns - 1); a0, a1, a2 = ruled(u, r, fr, px), ruled(mx, r, fr, px), ruled(X[j, i], r, fr, px)
            for c in range(3):
                v = 0.
                for w in range(2):
                    x0 = lin[ramps[w, q, k], c] * (1 - a0) + lin[ramps[w, q, k + 1], c] * a0; x1 = lin[ramps[w, q1, k], c] * (1 - a0) + lin[ramps[w, q1, k + 1], c] * a0; x0 = x0 * (1 - a1) + x1 * a1; v = x0 if w == 0 else v * (1 - a2) + x0 * a2
                col[c] = v
            for w in range(2):
                t = KE[j, i] if w == 0 else KB[j, i]; rr = tankr if w == 0 else bluer
                if t <= 0: continue
                u = clamp(t, 0., .9999) * (len(rr) - 1); k = int(u); u = clamp((u - k - gap) / (1 - 2 * gap), 0., 1.); a0 = ruled(u, r, fr, px)
                lo = lin[rr[k], 0] * .2126 + lin[rr[k], 1] * .7152 + lin[rr[k], 2] * .0722; hi = lin[rr[k + 1], 0] * .2126 + lin[rr[k + 1], 1] * .7152 + lin[rr[k + 1], 2] * .0722; was = col[0] * .2126 + col[1] * .7152 + col[2] * .0722
                if lo * (1 - a0) + hi * a0 > was * (1. if w == 0 else .45):
                    for c in range(3): col[c] = lin[rr[k], c] * (1 - a0) + lin[rr[k + 1], c] * a0
            a0 = ruled(KL[j, i], r, fr, px)
            for c in range(3): img[j, i, c] = col[c] * (1 - a0) + lin[15, c] * a0
# ------------------------------------------------------------------ putting it in a picture
def light(pos, power=1., reach=1., reg=14, aim=None, half=180., soft=0., shadow=False, wrap=0.):
    """a carried light. reg 14: the tanks (E) .. 15: the lamp (F) .. 12: blue. aim, half, soft: a cone, degrees. shadow: the mouth's teeth stand in its way"""
    a = np.array((0, 0, 1.) if aim is None else aim, float); a /= np.linalg.norm(a); return [*pos, power, reach, reg, *a, math.cos(math.radians(half)), -2. if aim is None or half >= 180 else math.cos(math.radians(half + soft)), 0. if shadow else -1., wrap]
def _shadows(b, mesh, Ls, n=1024):
    """a round map of what each light sees: angle from its axis (the way into the mouth) by angle round it"""
    V, A, Tr, Mt = mesh; use = np.isin(Mt, (LIP, FACE, EDGE, TOOTH)); Tr = Tr[use].copy(); out = []; fr = []
    for L in Ls:
        if L[11] < 0: continue
        ax = -b.F; G = V - np.array(L[:3]); d = np.linalg.norm(G, axis=1) + 1e-12; g = G / d[:, None]; an = np.arccos(np.clip(g @ ax, -1, 1)) / math.pi; u, v = g @ b.N, g @ b.U; w = an / (np.hypot(u, v) + 1e-9) * .5 * (n - 1); S = np.stack([u * w + n / 2, v * w + n / 2, d], 1)
        Q = np.zeros((n, n), np.float32); _raster(S, Tr, n, n, Q, 1e-6, False); L[11] = float(len(out)); out.append(Q); fr.append([*ax, *b.N, *b.U, *b.C0])
    return (np.array(out), np.array(fr)) if out else (np.zeros((1, 2, 2), np.float32), np.zeros((1, 12)))
def draw(img, Z, cam, b, st=None, lights=(), own=0., pore=1.5, halo=0., pitch=8., near=None, nth=72, lines=60, ramps=None, mouth=1., teeth=1., deeper=0., catch=None, key=None, flank=1., cut=0., dim=0., rings=None, solid=False, tight=0., squint=0., every=0):
    """lay the creature into a picture that is already there, nearest wins. img (H, W, 3) linear light, Z (H, W) distance along the ray; both are changed. cam, img, Z, the creature and the lights share one unit.
    st: bore's state, if it is in the tunnel: it is then lit as the wall is. own: a tone of its own (0..1) where there is no such light. halo: dark round its edge (pixels of a page 1920 wide) where it stands clear of the wall
    mouth, teeth: how bright the place lights its rings and its teeth. deeper: its mouth's colours are those of a place so much deeper (then it passes for the end of the way).
    catch: seven numbers, outer ring first: the lamp prints only on the points of the teeth, and so far.  key: (towards the light, towards the light on its far edge); left to itself, the light comes from the left of the picture and a third of it is black
    flank: how much of a lamp (F) its side takes: 1 all, .2 only a line or two
    cut: the lamp's light (F) ends with a hard edge where it falls below this (.15 is good), instead of thinning out into hairlines.  dim: two rings in three are so much darker (0..1): for when it goes by fast
    rings: seven numbers, outer ring first: how much of the carried lights each ring of the mouth takes.  solid: the round of its own body stands in the way of the carried lights: nothing on the far side of it is touched (the steps between its rings would catch some otherwise).  tight: the bright blue (B) goes only so far round a pore, in pore radii (2.2 is good); beyond it the body is violet (3) and darker (2, 1), however much light adds up: for when the pores sweep over the picture.  squint: the lids narrow to a slit that lies along the body (.4: a dash rather than a disc), as they do when it goes fast.  every: dim leaves two neighbours in so many as they are (6, when it goes so fast that one in three would seem to run backwards)
    -> which samples are the creature's (bool)"""
    H, W = Z.shape; C = cam.row(); b.eye = cam.eye; mesh = b.mesh(cam.eye, nth); V_, A, Tr, Mt = mesh; S = _project(V_, C, W, H); sx, sy = (np.arange(W) + .5 - W / 2) / W / C[12], (H / 2 - np.arange(H) - .5) / W / C[12]; ray = np.sqrt(1 + sx[None] ** 2 + sy[:, None] ** 2)
    Q = (ray / np.maximum(Z, 1e-9)).astype(np.float32); I = _raster(S, Tr, W, H, Q, near or .05 * b.r, False)
    P = np.zeros((7, 11))
    for k in range(7): c, n, t = b.pore(k); P[k] = [*c, *n, *t, 1 - b.lit[k], b.pores[k]]
    G = np.array([b.r, b.pitch, b.seed, b.bright, own, pore, lines, PSIZE, PANG, deeper, teeth, mouth, 0. if catch is None else 1., CLEAR if b.slide == 0 else 0., b.pore0, flank, cut, dim, 0. if rings is None else 1., 1. if solid else 0., tight, squint, every], float); f, r_, u_ = C[3:6], C[6:9], C[9:12]; K1, K2 = key or (-.80 * r_ - .48 * f + .36 * u_, .90 * r_ + .42 * f - .12 * u_); KD = np.r_[K1 / np.linalg.norm(K1), K2 / np.linalg.norm(K2)].astype(float); CT = np.array(np.broadcast_to(1. if catch is None else catch, (7,)), float); Ls = [list(q) for q in lights]; SH, SF = _shadows(b, mesh, Ls) if b.mouth else (np.zeros((1, 2, 2), np.float32), np.zeros((1, 12))); Lt = np.array(Ls, float).reshape(-1, 13)
    VF = np.zeros((1, 1))
    if solid and len(Lt): VF = np.zeros((len(V_), len(Lt))); n = len(b.core); o = V_[:n] - b.core; o /= np.linalg.norm(o, axis=1, keepdims=True) + 1e-12; d = Lt[None, :, :3] - V_[:n, None]; VF[:n] = (o[:, None] * d).sum(-1) / (np.linalg.norm(d, axis=-1) + 1e-12)
    if st is not None:
        sys.path.insert(0, str(HERE.parent / 'tunnel')); import bore
        bk = st['black'] or (0., 0.); cx, cz = bore.axis(st, bk[0]); V = np.array([st['d'], st['gain'], bk[0], bk[1], cx, cz, st['rate'], st['turn'], st['fill'], 90., st['fall'], st['glow'], st['haze'], st['cap'], st['odd'], st['calm'], st['bright'], st['side']], float); RW = bore.rows(st); rp, sg = bore.PALETTE[st['look']]; rp = rp[:2]
    else: V = np.zeros(18); RW = np.zeros((1, 12)); rp, sg = OWNR[:, None], np.array([0.])
    if ramps is not None: rp, sg = np.array(ramps)[:, None], np.array([0.])
    M, F, T, X, D, KL, KE, KB, E = _shade(I, Q, S, A, Tr, Mt, C, W, H, G, P, Lt, st is not None, V, RW, SH, SF, KD, CT, np.array(np.broadcast_to(1. if rings is None else rings, (7,)), float), VF); on = I >= 0
    if halo > 0:
        q = max(1, round(halo * W / 1920)); k = cv2.dilate((on & (E > .25)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * q + 1,) * 2)) > 0; img[k & ~on] = LIN[0]
    _engrave(img, M, F, T, X, D, KL, KE, KB, pitch * W / 1920, .08, LIN, rp, sg, TANKR, BLUER3 if tight > 0 else BLUER); Z[on] = (ray / np.maximum(Q, 1e-9))[on]; return on
def blank(W, H, ss=2): return np.zeros((H * ss, W * ss, 3), np.float32) + LIN[0], np.full((H * ss, W * ss), 1e9, np.float32)

if __name__ == '__main__':
    sys.path.insert(0, str(HERE.parent / 'tunnel')); import bore
    W, H = 800, 450; out = []; st = bore.state('wrong', d=.45, at=7.4); cam = Cam((0, 0, .02), (0, 2, -.02), 24); s = np.linspace(0, 2.4, 60)
    def show(P, st=st, cam=cam, dk={}, **k): pic = bore.view(cam, st, W, H); draw(pic.img, pic.Z, cam, Beast(P, R0, **k), st=st, halo=6, **dk); return bore.done(pic)
    out.append(show(np.stack([.25 * s ** 1.5 * .3, 1.3 + s, bore.axis(st, 1.3)[1] - .02 * s], -1), side=(-1, -.3, .3)))
    out.append(show(np.stack([.10 - s * .5, .30 + s * .8, -.02 - .10 * np.sin(s * 2)], -1), side=(1, -.2, .1), tilt=(-.2, .1)))
    out.append(show(np.stack([.30 - s, .55 + .15 * np.sin(s * 2.2), .10 * np.sin(s * 3) - .05], -1), side=(0, -1, .05), tilt=(.25, 0)))
    img, Z = blank(W, H); q = np.linspace(0, 30, 60); draw(img, Z, Cam((-1, -9, .6), (-1, 0, 0), 35), Beast(np.stack([4 - q, 0 * q, .8 * np.cos(q * .2) - .8], -1), 1., side=(0, -1, .15))); out.append(burin.down(img, 2))
    p = ROOT / 'out/shift/wip/beast.png'; p.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(p), np.vstack([np.hstack(out[i:i + 2]) for i in (0, 2)])[..., ::-1]); print(p)
