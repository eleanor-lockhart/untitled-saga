"""The bridge of the Aurora, for everybody: the room of saga/alison/deck/film.py (M2, M4), with a back wall, a door in it (clock.DOOR), a grille high in the right wall (clock.VENT), and what floats. Metres: x across, y to the window, z up; 8.4 wide, the window at y = 4, the back wall at y = -4.4.

    import crimson, old; old.use('alison/common'); from crew5 import *; import bridge5 as B
    im = B.shot(cam, [p, q, r], t, W, H, L=B.lights(t), things=[B.grille(), *B.floaters(3.)], hoops=hoops(3.), door=1., hist=[None, ...])
      things   rows of B.thing(kind, at, fwd, up, k, scale): CUP, PENCIL, SASHT, BOOKT (a clipboard), INH (inhaler), FLARE (the captain's pistol), ION (hers, k 0..3 awake), GRILLE, CAPT (the engineer's cap), FLASKT, TEAT (k: how round)
      B.grille(off, turn)   the grille: B.grille() in its hole; off: metres out of it along its own axis, or at=(x, y, z) with fwd, up: anywhere. Its hole is always there, black
      B.VAT, B.VN, B.VUP    the middle of the grille, the way it looks (down to the left), its upper edge
      door     0 shut .. 1 open (wide=.3: its opening is that much wider on each side).   cut=1: no back wall (for a camera behind it; the door's own frame stays with cut=.5)
      sky=B.outside(shift, lit)      what is outside the window: shift metres it has gone by; lit 1 the engine shines on it, 0 it does not (after engine_stops: 0)
      lights(t, engine=0, door=0, lamps=1, grille=1)      a list: add yours
    or by hand: P = B.pack5(people, room=B.room(door=1), things=[...], hoops=[...]); picture(B.scene, B.phase, cam, P, L, who, B.RAMPS, W, H, own=B.OWN, sky=B.outside(..))
  Materials 0..31 are all taken (B.FLOOR ... B.TEAM); your own ramps for them: ramps={B.WALL: [...]}. blank=True: no room at all, only people and things on black (A5, close shots)."""
import sys, math, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[3]; [sys.path.append(str(ROOT / q)) for q in ('saga', 'saga/kit', 'saga/dock/common', 'saga/alison/common') if str(ROOT / q) not in sys.path]
import crimson, numpy as np, burin, arms, puffer
from numba import njit, prange
from burin import Cam, light, ln, clamp, smin, smax, ell, cap, box, cyl
from ease import sm, mix, two, keys
from crew5 import people, people_phase, pack, picture, unit, ribbons, PO, N
import clock
A_ = np.array
FLOOR, WALL, FRAME, DESK, GLOWM, LAMPM, STEELM, CHAIRM, CLOTHM, DOORM, GRIL, HOLEM, TUN, TEAM, REDM, ORANGE, VOIDM = range(17); AR = 18              # AR + arms' own numbers: 18..29
RAMPS = {FLOOR: [0, 1, 2, 3, 8], WALL: [0, 1, 2, 3], FRAME: [0, 0, 1, 8], DESK: [0, 1, 2, 8], GLOWM: [1, 11, 12, 10], LAMPM: [14, 15], STEELM: [0, 1, 8, 9, 10], CHAIRM: [0, 1, 2, 8], CLOTHM: [1, 8, 9, 10], DOORM: [14, 15], GRIL: [0, 1, 8, 9, 10], HOLEM: [0, 0], TUN: [1, 2, 3, 9, 10], TEAM: [0, 14, 15, 10], REDM: [0, 13, 13], ORANGE: [0, 14, 14, 15], VOIDM: [0, 0]}
RAMPS.update({AR + k: v for k, v in arms.RAMPS.items()}); OWN = tuple(k for k in range(32) if k not in (STEELM, CHAIRM, GRIL, DESK))
CUP, PENCIL, SASHT, BOOKT, INH, FLARE, ION, GRILLE, CAPT, FLASKT, TEAT = range(1, 12)
DX, DY = clock.DOOR; VAT = A_(clock.VENT, float); VN = unit((-1, 0, -1)); VUP = unit((-1, 0, 1)); VW, VH = .37, .26
def thing(kind, at, fwd=(1, 0, 0), up=(0, 0, 1), k=0., scale=1.): return np.concatenate([[kind], arms.put(at, fwd, up, scale), [k]])
def grille(off=0., at=None, fwd=None, up=None): return thing(GRILLE, VAT + VN * off if at is None else at, VN if fwd is None else fwd, VUP if up is None else up)
@njit(fastmath=True, cache=True)
def _flare(x, y, z):
    """the captain's flare pistol, .24: a short fat barrel along +x with an orange mouth, a plain grip"""
    d = cyl(y, z - .045, x - .075, .027, .075, .004); d = max(d, -cyl(y, z - .045, x - .13, .019, .04, .001)); m = STEELM; q = max(d, .128 - x)
    if x > .126: m = ORANGE
    q = cyl(y, z - .045, x - .012, .031, .020, .004)
    if q < d: d = q
    X = x + .012 - .28 * z; q = box(X, y, z + .012, .017, .014, .055, .008)
    if q < d: d = q; m = CHAIRM
    q = max(abs(math.hypot(x - .040, z + .004) - .022) - .003, abs(y) - .005)
    if q < d: d = q; m = STEELM
    return d, m
@njit(fastmath=True, cache=True)
def _grille(x, y, z):
    """seven slats in a frame; x is the way it looks"""
    a, b = abs(y) - VW, abs(z) - VH; e = max(a, b); d = max(e, abs(x + .008) - .016, -max(abs(y) - VW + .035, abs(z) - VH + .035)); s = (z + VH) / .067; f = (s - math.floor(s) - .5) * .067; c = x * .82 + f * .57; g = -x * .57 + f * .82; q = max(abs(g) - .0060, abs(c) - .024, abs(y) - VW + .02, abs(z) - VH + .02); q = min(q * .8, max(abs(y) - .010, abs(x + .02) - .008, abs(z) - VH + .02)); return min(d, q)
@njit(fastmath=True)
def one(k, X, Y, Z, w):
    if k == 1: q = max(cyl(X, Y, Z, .040, .050, .005), -cyl(X, Y, Z - .012, .034, .050, .004)); return min(q, math.hypot(math.hypot(X - .046, Z) - .024, Y) - .006), STEELM
    if k == 2: return min(cap(X, Y, Z, -.07, 0., 0., .06, 0., 0., .0045, .0045), cap(X, Y, Z, .06, 0., 0., .078, 0., 0., .0045, .0008)), CLOTHM
    if k == 3: u = X * 5.; b = .05 * math.sin(u + w) ; q = max(abs(Z - b - .02 * math.sin(X * 11 - w * 1.3 + Y * 9)) - .004, abs(Y - .03 * math.sin(X * 4 + w * .7)) - .060, abs(X) - .38) * .7; return q, CLOTHM
    if k == 4: return min(box(X, Y, Z, .11, .15, .005, .002), box(X, Y - .14, Z - .010, .04, .015, .010, .003)), STEELM
    if k == 5: q, m = puffer.inhaler(X, Y, Z); return q, AR + m                    # the new one: nobody takes it for a pistol
    if k == 6: return _flare(X, Y, Z)
    if k == 7: q, m = arms.ion(X, Y, Z, w); return q, AR + m
    if k == 8: return _grille(X, Y, Z), GRIL
    if k == 9: q = max(ell(X, Y, Z, .125, .145, .070), -.012 - Z); return min(q, max(ell(X - .0, Y - .115, Z + .004, .095, .105, .014), -Z - .02)), CHAIRM
    if k == 10: return min(ell(X, Y, Z, .062, .045, .105), cyl(X, Y, Z - .12, .02, .03, .004)), STEELM
    return (ln(X, Y, Z) - .045 * (1 + .10 * math.sin(X * 60 + w) * math.sin(Y * 55 + 1.3 * w) * math.sin(Z * 50 + .7 * w))) * .8, TEAM
@njit(fastmath=True)
def tail(x, y, z, P, o):
    """things (how many, 15 numbers each), then hoops (how many, 8 numbers each)"""
    d = 1e9; m = 0; n = int(P[o]); o += 1
    for i in range(n):
        s = P[o + 13]; q = ln(x - P[o + 1], y - P[o + 2], z - P[o + 3]) - .46 * s
        if q > .08:
            if q < d: d = q
        else:
            X, Y, Z = arms.loc(x, y, z, P, o + 1); q, mm = one(int(P[o]), X, Y, Z, P[o + 14]); q *= s
            if q < d: d = q; m = mm
        o += 15
    n = int(P[o]); o += 1
    for i in range(n):
        a, b, c = x - P[o], y - P[o + 1], z - P[o + 2]; R, r = P[o + 6], P[o + 7]; q = ln(a, b, c) - R - r
        if q < d:
            if q > .03: d = q
            else:
                h = a * P[o + 3] + b * P[o + 4] + c * P[o + 5]; q = math.hypot(math.sqrt(max(a * a + b * b + c * c - h * h, 0.)) - R, h) - r
                if q < d: d = q; m = STEELM
        o += 8
    return d, m
@njit(fastmath=True, cache=True)
def _chair(x, y, z):
    d = box(x, y, z - .46, .24, .23, .045, .03); d = min(d, box(x, y + .24 + (z - .8) * .10, z - .84, .22, .035, .34, .03)); d = min(d, cyl(x, y, z - .22, .045, .22, .01)); d = min(d, cyl(x, y, z - .02, .19, .02, .008)); return min(d, box(abs(x) - .27, y - .02, z - .66, .03, .17, .022, .012))
@njit(fastmath=True)
def shell(x, y, z, P):
    """the room itself. P[2] 1; P[3] the door 0..1; P[4] how much of the back wall is cut away (1 all, .5 all but the door's frame); P[5] a chair at P[6], P[7] turned P[8]"""
    d = z; m = FLOOR; u = x / 1.2; e = abs(u - math.floor(u) - .5) * 1.2; v = y / 1.2; e = max(e, abs(v - math.floor(v) - .5) * 1.2); d += .012 * clamp((e - .585) * 200, 0., 1.)
    q = min(4.2 - abs(x), 3.15 - z); s = (4.2 - abs(x) + 3.15 - z) * .7071 - .55; q = min(q, s)
    if x > 2.6 and abs(y - VAT[1]) < 1.2:                                       # the raised frame round the grille, and the hole behind it
        a, b, c = x - VAT[0], y - VAT[1], z - VAT[2]; h = -(a + c) * .7071; g = (c - a) * .7071; fr = max(abs(b) - VW - .055, abs(g) - VH - .055, h + .004); ho = max(abs(b) - VW + .005, abs(g) - VH + .005, -h - .75)
        if fr < q: q = max(min(q, fr), -ho); mw = GRIL if fr < s + 1e-4 else WALL
        else: q = max(q, -ho); mw = WALL
        if h < -.02 and ho < .02: mw = HOLEM
    else: mw = WALL
    w = z * 2.2; w = abs(w - math.floor(w) - .5); q += .010 * clamp((w - .47) * 60, 0., 1.) if mw == WALL and z < 2.3 else 0.
    q = max(q, y - 4.15) if y > 4.1 else q
    if q < d: d = q; m = mw
    q = max(abs(y - 4.0) - .16, -box(x, y - 4., z - 1.78, 3.55, 1., .86, .22)); q = min(q, max(max(abs(abs(x) - 1.25) - .045, abs(y - 4.0) - .10), abs(z - 1.78) - .95))
    if q < d: d = q; m = FRAME
    q = box(x, y - 3.45, z - .42, 3.4, .38, .42, .06); q = max(q, -(3.10 + (z - .1) * .22 - y) * .97)
    if q < d: d = q; m = DESK
    s = (x + 3.4) / .34; f = abs(s - math.floor(s) - .5) * .34; k = burin.h2(math.floor(s), 3.); q = box(f, y - 3.36, z - .845, .035, .10, .018, .008)
    if q < d and abs(x) < 3.3: d = q; m = GLOWM if k > .62 else LAMPM if k > .45 else STEELM
    # the back wall, its door
    a = abs(x - DX) - .55 - P[9]; b = z - 2.10; hole = max(a, b); q = max(abs(y - DY + .10) - .10, -hole)
    if P[4] > .75: q = 1e9
    elif P[4] > .25: q = max(q, hole - .16)
    if q < d: d = q; m = WALL if P[4] < .25 else FRAME
    q = max(max(abs(y - DY + .04) - .10, hole - .09), -hole)
    if P[4] > .75: q = 1e9
    if q < d: d = q; m = FRAME
    if P[4] < .25:
        q = max(abs(y - DY + .10) - .03, abs(x - DX - (1.12 + 2 * P[9]) * P[3]) - .57 - P[9], abs(z - 1.05) - 1.07)
        if q < d: d = q; m = FRAME
        q = y - DY + 2.2                                                        # a warm passage behind it
        if q < d: d = q; m = DOORM
    if P[5] > .5:
        X, Y = x - P[6], y - P[7]; a = P[8]; X, Y = X * math.cos(a) + Y * math.sin(a), -X * math.sin(a) + Y * math.cos(a); q = ln(X, Y, z - .6) - .85
        if q < d:
            if q > .1: d = q
            else:
                q = _chair(X, Y, z)
                if q < d: d = q; m = CHAIRM
    return d, m
@njit(fastmath=True)
def scene(x, y, z, P):
    d = 1e9; m = -1
    if P[2] > .5: d, m = shell(x, y, z, P)
    q, mm = tail(x, y, z, P, PO + N * int(P[0] + P[1]))
    if q < d: d = q; m = mm
    q, mm = people(x, y, z, P)
    if q < d: d = q; m = mm
    return min(d, 40.) * .92, m
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    if m >= 32: return people_phase(x, y, z, m, P)
    if m == FLOOR: return math.hypot(x, y - 1) * 26
    if m == WALL: return z * 30 if abs(nz) < .5 or abs(nx) > .3 else y * 30
    if m in (STEELM, CHAIRM, CLOTHM, GRIL, ORANGE) or m >= AR: return z * 170 + x * 40 + y * 20
    if m == TEAM: return z * 160
    return z * 40 + y * 20
def room(door=0., cut=0., chair=None, on=1, wide=0.): r = np.zeros(30); r[0] = on; r[7] = wide; r[1] = door; r[2] = cut; r[3:7] = (1, *chair) if chair is not None else (0, 0, 0, 0); return r
def pack5(ps, room_, things=(), hoops=()): return np.concatenate([pack(ps, room_), [len(things)], *things, [len(hoops)], *hoops])
def outside(shift=0., lit=0., dist=7.5):
    """the wall of the tunnel, close outside the long window: big soft rings of it with the marks of the blade"""
    def sky(M, T, F, K, Z, cam):
        h, w = M.shape; r = burin.rays(cam, w, h); b = (M < 0) & (r[..., 1] > .02)
        if not b.any(): return
        s = (4. + dist - cam.eye[1]) / np.maximum(r[..., 1], 1e-3); X = cam.eye[0] + r[..., 0] * s; Zz = cam.eye[2] + r[..., 2] * s; pool = np.exp(-((X - 1.5) / 6.5) ** 2); X = X + shift
        c = X + .085 * (Zz + 1.5) ** 2; u = c / 5.2; f = u - np.floor(u); n = np.floor(u); rg = np.clip(f * 1.05, 0, 1)
        a = c * .75 + Zz * .55; q = (Zz * .8 - c * .16) / 1.15 + .13 * n; row = np.floor(q); g = q - row; l1 = a / 3.1 + .37 * row; k = np.floor(l1); e = l1 - k; gouge = np.clip(1 - np.abs(g - .5 - .30 * (e - .5)) * 9, 0, 1) * np.clip(np.sin(np.pi * np.clip(e * 1.35, 0, 1)) * 2.2, 0, 1)
        tt = (.22 + .62 * np.sin(np.pi * rg ** .7) ** .9) * (.42 + .75 * pool) - .42 * gouge - .5 * (f > .955); tt = tt * (.52 + .48 * lit); M[b] = TUN; T[b] = np.clip(tt, .03, .93)[b]; F[b] = (Zz * 8 + 2.2 * np.sin(rg * 3))[b]; K[b] = -1
    return sky
def lights(t=0., engine=0., door=0., lamps=1., grille=1.):
    """engine: the white light through the window (before engine_stops), 0: only the violet of the tunnel. door: the warm light from behind the open door. grille: a lamp that shows it plainly"""
    L = [light(1, (0, 5.2, 2.1), 1.9 * engine + .55 * (1 - engine), 10 if engine > .5 else 3, 3.2)]
    if lamps: L += [light(1, (-1.6, -2.4, 2.9), 1.55 * lamps, 15, 2.4), light(1, (.70, .2, 2.85), 2.0 * lamps, 15, 1.35), light(1, (1.6, -2.6, 2.2), .8 * lamps, -1, 2.2, skip=-2)]
    if grille: L += [light(1, tuple(VAT + A_((-1.05, -.25, -.35))), 1.3 * grille, -1, .55, skip=-2)]
    if door: L += [light(1, (DX + .15, DY - 1.9, 2.55), 3.4 * door, 15, 5.5)]
    return L
def floaters(u, seed=4, n=1.):
    """cups, pencils, clipboards, a sash: where they hang u seconds after the weight went (they lay on desk and floor)"""
    g = np.random.default_rng(seed); o = []; rise = 1 - math.exp(-max(u, 0) * .55)
    for k, (x, y, z0, z1) in ((CUP, (-2.3, 3.0, .92, 1.55)), (CUP, (1.45, 1.1, .05, 1.35)), (CUP, (2.55, -.6, .05, 1.02)), (PENCIL, (-.9, 3.0, .86, 1.75)), (PENCIL, (2.1, 1.7, .86, 1.92)), (PENCIL, (-2.6, .4, .05, 1.5)), (PENCIL, (1.1, -1.5, .05, 2.05)), (BOOKT, (-2.75, 1.6, .05, 1.2)), (BOOKT, (2.9, 1.6, .05, 1.75)), (SASHT, (2.2, .9, .75, 1.25)), (CUP, (-1.9, -1.2, .05, 1.8))):
        a, b, c = g.uniform(-1, 1, 3); w = g.uniform(.25, .7, 3) * u; dr = g.uniform(-.05, .05, 3) * u; f = unit((math.cos(a * 3 + w[0] * .5), math.sin(a * 3 + w[0] * .5), .8 * rise * math.sin(b * 3 + w[1] * .6))); o.append(thing(k, (x + dr[0], y + dr[1], z0 + (z1 - z0) * rise + dr[2] * .4), f, unit((rise * .8 * math.sin(c * 3 + w[2] * .5), rise * .5 * math.cos(b * 4), 1)), u * .9 + a * 3, 1.15))
    return o
@njit(parallel=True, fastmath=True)
def _floorlines(M, F, C):
    """the floor's lines from the exact place of each pixel: traced at a flat angle they came out like the grain of wood"""
    H, W = M.shape
    for j in prange(H):
        for i in range(W):
            if M[j, i] != FLOOR: continue
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            if dz < -1e-5: t = -C[2] / dz; F[j, i] = math.hypot(C[0] + dx * t, C[1] + dy * t - 1) * 26
def draw_hoops(M, T, F, K, Z, cam, hoops, L, amb=.10, n=40):
    """the rings, into the passes (cheap; they throw no shadows). shot() does it. (Put into P by pack5 they are solid things with shadows, and cost more)"""
    h = np.asarray(hoops, float)
    if not len(h): return
    ax = h[:, 3:6] / np.linalg.norm(h[:, 3:6], axis=1, keepdims=True); a = np.cross(ax, (.31, .52, .79)); a /= np.linalg.norm(a, axis=1, keepdims=True); b = np.cross(ax, a); w = np.linspace(0, 2 * math.pi, n); pts = h[:, None, :3] + (a[:, None] * np.cos(w)[None, :, None] + b[:, None] * np.sin(w)[None, :, None]) * h[:, 6, None, None]
    ribbons(M, T, F, K, Z, cam.row(), pts, np.repeat(h[:, 7:8], n, 1), np.ones((len(h), n)), np.full(len(h), STEELM, np.int64), np.asarray(L, float), amb, 1.)
def shot(cam, ps, t, W, H, L=None, things=(), hoops=(), door=0., cut=0., chair=None, blank=False, hist=None, sky=None, over=None, float_=1., ramps=None, own=(), extra=None, ss=2, amb=.06, far=30., key=(-.4, -.5, .7), rims=(), raw=False, solid=False, wide=0.):
    """one frame of the bridge. solid: the hoops throw shadows. extra(M, T, F, K, Z, cam) may change the passes; over(img, Z, cam) draws on the linear picture"""
    P = pack5(ps, room(door, cut, chair, 0 if blank else 1, wide), things, hoops if solid else ()); sky = sky or outside(); L = L if L is not None else lights(t)
    def s_(M, T, F, K, Z, c):
        _floorlines(M, F, c.row())
        if len(hoops) and not solid: draw_hoops(M, T, F, K, Z, c, hoops, L)
        if not blank: sky(M, T, F, K, Z, c)
        for g in arms.GLOWS: T[M == AR + g] = np.maximum(T[M == AR + g], .5)
        T[M == LAMPM] = .8; T[M == DOORM] = .85; q = M == GLOWM; T[q] = np.maximum(T[q], .5); T[M == TEAM] = np.maximum(T[M == TEAM], .40)
        if extra: extra(M, T, F, K, Z, c)
    return picture(scene, phase, cam, P, L, list(zip(ps, hist or [None] * len(ps))), {**RAMPS, **(ramps or {})}, W, H, ss, t=t, far=far, amb=amb, own=OWN + tuple(own), sky=s_, over=over, float_=float_, key=key, rims=rims, raw=raw)
