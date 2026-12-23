"""On deck: M1 the mess (weightless), M2, M3, M4 the bridge (there is a down). People from common/people.py, bubbles from common/bubble.py."""
import sys, math, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path[:0] = [str(ROOT / 'saga'), str(ROOT / 'saga/alison/common'), str(ROOT / 'saga/kit')]
import crimson, numpy as np, cv2, burin, bubble, arms, fast; fast.on()
from numba import njit
from burin import Cam, light, ln, clamp, smin, ell, cap, box, cyl
from ease import sm, mix, two, keys
from people import people, people_phase, pose, frame, pack, picture, walk, heads, unit, spin, blend
A_ = np.array
FLOOR, WALL, FRAME, TABLE, CUP, TEA, CHAIR, LAMP, SASHM, TUN, DESK, GLOWM, TRIMM, SPOT, CLOUD = range(15)
MINE = {FLOOR: [0, 1, 2, 3, 8], WALL: [0, 1, 2, 3], FRAME: [0, 0, 1, 8], TABLE: [0, 1, 2, 8, 9], CUP: [0, 1, 8, 9, 10], TEA: [0, 13, 14, 15], CHAIR: [0, 1, 2, 8], LAMP: [14, 15], SASHM: [1, 8, 9, 10], TUN: [1, 2, 3, 9, 10], DESK: [0, 1, 2, 8], GLOWM: [1, 11, 12, 10], TRIMM: [0, 1, 8, 9], SPOT: [1, 2, 3, 9], CLOUD: [1, 3, 8, 9, 10]}
MINE.update({16 + r: [r, r] for r in range(16)}); OWNS = [k for k in range(32) if k not in (CUP, TABLE, CHAIR, TRIMM)]
@njit(fastmath=True, cache=True)
def _chair(x, y, z):
    """looks along +y; bolted down"""
    d = box(x, y, z - .46, .24, .23, .045, .03); d = min(d, box(x, y + .24 + (z - .8) * .10, z - .84, .22, .035, .34, .03)); d = min(d, cyl(x, y, z - .22, .045, .22, .01)); d = min(d, cyl(x, y, z - .02, .19, .02, .008)); return min(d, box(abs(x) - .27, y - .02, z - .66, .03, .17, .022, .012))
@njit(fastmath=True)
def scene(x, y, z, P):
    d = 1e9; m = FLOOR
    if P[2] < .5:                                                                       # the mess: a drum on its side, 5.6 m wide; a round table
        r = math.hypot(x, z - 1.55); d = 2.70 - r; m = WALL
        if d < .12:
            q = math.atan2(z - 1.55, x) * 14 / 6.2832; e = abs(q - math.floor(q) - .5) / 14 * 6.2832 * r; yy = y / 1.4; g = abs(yy - math.floor(yy) - .5) * 1.4; d = (2.75 - r) - .05 * clamp((g - .60) * 14, 0., 1.) - .012 * clamp((.03 - abs(e - .56)) * 60, 0., 1.); m = WALL
        fl = z + .02
        if fl < d: d = fl; m = FLOOR
        q = 4.6 - y; o = math.hypot(x + 1.45, z - 1.5) - .78; q = max(q, -o)
        if q < d: d = q; m = WALL
        q = math.hypot(math.hypot(x + 1.45, z - 1.5) - .80, y - 4.6) - .07
        if q < d: d = q; m = TRIMM
        q = 6.4 - y
        if q < d: d = q; m = DESK
        q = min(cyl(x, y, z - .92, .72, .030, .012), cyl(x, y, z - .45, .075, .45, .01), cyl(x, y, z - .02, .42, .03, .01))
        if q < d: d = q; m = TABLE
        q = math.hypot(math.hypot(x, y) - .72, z - .92) - .035
        if q < d: d = q; m = TRIMM
        q = cyl(x - .95, y - 1.4, z - 2.45, .26, .05, .02); q = min(q, cyl(x - .95, y - 1.4, z - 3.0, .02, .6, .01))
        if q < d: d = q; m = LAMP if z < 2.44 else TRIMM
        X, Y, Z = x - P[4], y - P[5], z - P[30]; q = ln(X, Y, Z) - .24                       # the body of the navigator's hair, from so far off: the strands are drawn over it
        if q < d:
            if q > .05: d = q
            else:
                q = (ln(X, Y, Z) - .178 - .015 * math.sin(X * 41 + Z * 17 + P[3]) * math.sin(Y * 44 - Z * 21) * math.sin(Z * 38 + X * 23 + 1) - .009 * math.sin(X * 83 - Z * 40 + Y * 31) * math.sin(Z * 71 + Y * 37)) * .7
                if q < d: d = q; m = CLOUD
        for i in range(4):
            o = 6 + 6 * i; X, Y, Z = x - P[o], y - P[o + 1], z - P[o + 2]; q = ln(X, Y, Z) - .30
            if q < d:
                if q > .1: d = q
                else:
                    a, b = P[o + 3], P[o + 4]; X, Z = X * math.cos(a) + Z * math.sin(a), -X * math.sin(a) + Z * math.cos(a); q = max(cyl(X, Y, Z, .062, .075, .01), -cyl(X, Y, Z - .02, .052, .075, .01)); q = min(q, math.hypot(math.hypot(X - .068, Z) - .036, Y) - .010)
                    if q < d: d = q; m = CUP
                    w = .008 * math.sin(X * 60 + P[3] * 5) * math.sin(Z * 55 + P[3] * 4); q = ln(X - .015 * math.sin(P[3] + i), Y, Z - .165 - .015 * math.sin(P[3] * 1.4 + i)) - .055 * b - w; q *= .8
                    if q < d: d = q; m = TEA
    else:                                                                               # the bridge: 8.4 m wide, a long window in the far wall
        d = z; m = FLOOR; u = x / 1.2; e = abs(u - math.floor(u) - .5) * 1.2; v = y / 1.2; e = max(e, abs(v - math.floor(v) - .5) * 1.2); d += .012 * clamp((e - .585) * 200, 0., 1.)
        q = min(4.2 - abs(x), 3.15 - z); q = min(q, (4.2 - abs(x) + 3.15 - z) * .7071 - .55)
        d = max(d, y - 4.25); q = max(q, y - 4.15)
        if q < d: d = q; m = WALL
        q = max(abs(y - 4.0) - .16, -box(x, y - 4., z - 1.78, 3.55, 1., .86, .22)); q = min(q, max(max(abs(abs(x) - 1.25) - .045, abs(y - 4.0) - .10), abs(z - 1.78) - .95))
        if q < d: d = q; m = FRAME
        q = box(x, y - 3.45, z - .42, 3.4, .38, .42, .06); q = max(q, -(3.10 + (z - .1) * .22 - y) * .97)
        if q < d: d = q; m = DESK
        s = (x + 3.4) / .34; f = abs(s - math.floor(s) - .5) * .34; k = burin.h2(math.floor(s), 3.)
        q = max(box(f, y - 3.36, z - .845, .035, .10, .018, .008), -1.)
        if q < d and abs(x) < 3.3: d = q; m = GLOWM if k > .62 else LAMP if k > .45 else TRIMM
        if P[4] > .5:
            X, Y = x - P[5], y - P[6]; a = P[7]; X, Y = X * math.cos(a) + Y * math.sin(a), -X * math.sin(a) + Y * math.cos(a); q = ln(X, Y, z - .6) - .85
            if q < d:
                if q > .1: d = q
                else:
                    q = _chair(X, Y, z)
                    if q < d: d = q; m = CHAIR
                    t = X * .55; w = .018 * math.sin((X - .5 * z) * 60); q = box(X + .02 + (z - .9) * .35, Y + .245 + (z - .8) * .1, z - .90, .125, .060, .33, .02) - w * .5; q = max(q, -box(X, Y + .24 + (z - .8) * .10, z - .8, .5, .030, .37, .01)) * .8
                    if q < d: d = q; m = SASHM
                    q = box(X - .02, Y + .175, z - .90, .028, .008, .042, .004)
                    if q < d: d = q; m = CUP
            q = max(cyl(x - .55, z - .062, y - .25, .062, .075, .01), -cyl(x - .55, z - .062, y - .17, .052, .075, .01)); q = min(q, ell(x - .75, y - .15, z, .20, .09, .006))          # what floated before lies now
            if q < d: d = q; m = CUP
            q = cap(x, y, z, -.30, .10, .012, -.12, .02, .012, .012, .012); q = min(q, box(x * .9 + y * .43 + .05, -x * .43 + y * .9 - 1.0, z - .012, .15, .10, .012, .008)); q = min(q, cyl(x + 1.0, y - .55, z - .008, .05, .012, .003))
            if q < d: d = q; m = TRIMM
        if P[22] > .5:                                                                  # her ion pistol (common/arms.py): place in P[8:21], how awake in P[21]
            q = ln(x - P[8], y - P[9], z - P[10]) - .32 * P[20]
            if q < d:
                if q > .05: d = q
                else:
                    X, Y, Z = arms.loc(x, y, z, P, 8); q, mm = arms.ion(X, Y, Z, P[21]); q *= P[20]
                    if q < d: d = q; m = CUP if mm == arms.STEEL else 28 if mm == arms.RING else CHAIR if mm == arms.DARK else DESK
    q, mm = people(x, y, z, P)
    if q < d: d = q; m = mm
    return d * .92, m
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    if m >= 32: return people_phase(x, y, z, m, P)
    if m == FLOOR: return math.hypot(x, y - 1) * 26
    if m == WALL: return y * 30 + math.atan2(z - 1.55, x) * 6 if P[2] < .5 and y < 4.5 else z * 30
    if m in (CUP, TRIMM, SASHM, CHAIR): return z * 110 + x * 25
    if m == TEA: return z * 160
    if m == CLOUD: return math.hypot(x - P[4], z - P[30]) * 150 + 3 * math.sin(x * 40)
    return z * 40 + y * 20
def tunnel(t, v=1.5, dist=7.5):
    """what is outside the long window: the wall of the tunnel, close, going by from right to left; big soft rings of it, with the marks of the blade"""
    def sky(M, T, F, K, Z, cam):
        h, w = M.shape; r = burin.rays(cam, w, h); b = M < 0; s = (4. + dist - cam.eye[1]) / np.maximum(r[..., 1], 1e-3); X = cam.eye[0] + r[..., 0] * s; Zz = cam.eye[2] + r[..., 2] * s; pool = np.exp(-((X - 1.5) / 6.5) ** 2); X = X + v * t
        c = X + .085 * (Zz + 1.5) ** 2; u = c / 5.2; f = u - np.floor(u); n = np.floor(u); rg = np.clip(f * 1.05, 0, 1)                             # one ring of the wall: it swells, and a black step to the next
        a = c * .75 + Zz * .55; q = (Zz * .8 - c * .16) / 1.15 + .13 * n; row = np.floor(q); g = q - row; ln1 = a / 3.1 + .37 * row; k = np.floor(ln1); e = ln1 - k; gouge = np.clip(1 - np.abs(g - .5 - .30 * (e - .5)) * 9, 0, 1) * np.clip(np.sin(np.pi * np.clip(e * 1.35, 0, 1)) * 2.2, 0, 1)          # the marks of a blade: long, slanting, broken
        tt = (.22 + .62 * np.sin(np.pi * rg ** .7) ** .9) * (.42 + .75 * pool) - .42 * gouge - .5 * (f > .955); M[b] = TUN; T[b] = np.clip(tt, .03, .93)[b]; F[b] = (Zz * 8 + 2.2 * np.sin(rg * 3))[b]; K[b] = -1
    return sky
def hist(f, t, late=1.): return lambda s: heads(f(t - s))
# ------------------------------------------------------------------ M1
def M1(t, W, H):
    tt = two(t); a = sm(1.35, 1.75, tt); b = a * (1 - .7 * sm(4.2, 5.2, tt)); ha = b * math.sin(tt * 15) * 1.0
    see = lambda t: sm(3.0, 3.2, t) * (1 - sm(4.5, 4.9, t))
    def nav(t):
        v = see(t); a = sm(1.35, 1.75, t); b = a * (1 - .75 * sm(2.9, 3.3, t)); h = math.sin(t * 15) * b; e = sm(.2, .9, t) * (1 - a)
        return pose('navigator', at=(1.25, -.12, .22), A=frame((-1, -.62, .0), (-.10, 0, 1)), hips=(0, -.16, -.12), chest=(0, 6 - 20 * b + 2.5 * h, 0), head=(18, -4 - 20 * b + 3 * h, -8 * b), footr=(.12, .22, .05, 10, 20), footl=(-.14, .30, .12, 10, 12), handr=(.16 + .12 * b, .46 - .10 * b, 1.10 + .20 * e + .03 * h), handl=(-.30, .42, 1.02 + .34 * b), curlr=.35, curll=.25, look=None if v < .02 else tuple(A_((-.3, -1.0, 1.7)) * (1 - v) + A_((-.9, -.2, 2.35)) * v), act=dict(corner=.45 + .5 * b, jaw=4 + 17 * b + 3 * h, part=2 + 5 * b, cheek=.3 + .6 * b, lid=1 - .55 * b, stretch=2 * b))
    def eng(t): h = math.sin(t * 13 + 1) * sm(1.7, 2., t) * (1 - sm(3.6, 4.4, t)); return pose('engineer', at=(-1.50, .25, .22), A=frame((.85, -.62, 0), (.34, 0, 1)), hips=(0, -.14, -.10), chest=(0, 8 + 3 * h, 0), head=(0, -6 + 4 * h, 0), handr=(.22, .48, 1.02), handl=(-.24, .44, 1.0), footr=(.13, .25, .1, 10, 10), footl=(-.13, .2, .05, 10, 10), curlr=.5, curll=.5, look=tuple(A_((1.4, 0, 1.8)) * (1 - see(t)) + A_((-.8, .0, 2.5)) * see(t)), turnmax=75)
    def cap_(t): h = math.sin(t * 12) * sm(1.8, 2.1, t) * (1 - sm(3.4, 4.2, t)); return pose('captain', at=(.02, .95, 4.02), A=frame((.0, -1, 0), (-.05, 0, -1)), hips=(0, 0, 0), chest=(0, 5 + 2 * h, 0), head=(0, 4 + 3 * h, 0), handr=(.36, .32, 1.42 + .05 * math.sin(t)), handl=(-.34, .36, 1.52), curlr=.3, curll=.3, look=tuple(A_((1.3, -.3, 1.7)) * (1 - see(t)) + A_((-1.0, -.2, 2.3)) * see(t)), turnmax=70, gripr=.4, gripl=.4)
    def ali(t):
        d, y = walk(max(t - .3, 0) if t < 4.3 else 4.0 + .15 * (1 - math.exp(-(t - 4.3) * 4)), T=.80); y -= .3; return pose('alison', at=(-2.48, 1.75 - y * .82, 2.42), A=frame((.06, -1, .0), (1, .0, -.10)), **{**d, **dict(look=(.9, -1.2, 1.7), turnmax=65, act=dict(corner=.75 * sm(3.6, 3.75, t), cheek=.1))})
    ps = [nav(tt), eng(tt), cap_(tt), ali(tt)]; room = np.zeros(30); room[1] = tt
    for i, (x, y, z, ro, tea) in enumerate(((.62, -.42, 1.28, -.5, 1.), (-.50, -.30, 1.42, .7, 1.05), (.05, .25, 1.18, .25, .9), (-.05, -.75, 1.10, -.2, 1.0))): j = .16 * a * (1 if i == 0 else .3); room[4 + 6 * i:9 + 6 * i] = x - j * .6 * sm(1.6, 4, tt), y, z + .03 * math.sin(tt * 1.1 + i) + j * sm(1.6, 4, tt), ro + .25 * math.sin(tt * .7 + i) + 1.2 * j, tea
    Hc = ps[0]['H'] - ps[0]['Hx'][1] * .070 + ps[0]['Hx'][2] * .080; room[2], room[3], room[28] = Hc; P = pack(ps, room); cam = Cam((.0, -3.55, 1.62), (-.10, 0, 1.52), 28); L = [light(1, (0, -.55, 2.0), 1.5, 15, 1.3), light(1, (-.9, -3.4, 2.3), 2.3, -1, 2.6, skip=-2), light(1, (.1, -1.9, 1.9), 1.5, 15, 1.2, skip=-2), light(1, (-.5, -1.7, 2.75), 2.0, -1, 1.1)]
    fs = [nav, eng, cap_, ali]; return picture(scene, phase, cam, P, L, [(p, hist(f, tt)) for p, f in zip(ps, fs)], MINE, W, H, 2, t=tt, far=30, amb=.07, own=OWNS, key=(-.3, -.4, .8))
# ------------------------------------------------------------------ the bridge
def bridge(chair=1, at=(.55, 1.35), a=2.7): r = np.zeros(30); r[0] = 1; r[2] = chair; r[3:5] = at; r[5] = a; return r
def BL(t, k=1.):
    f = 1 + .05 * math.sin(t * 37) + .04 * math.sin(t * 53); return [light(1, (0, 5.2, 2.1), 1.9 * f * k, 10, 3.2), light(1, (-1.6, -2.4, 2.9), 1.75 * k, 15, 2.6), light(1, (1.6, -2.6, 2.2), 1.6 * k, -1, 2.2, skip=-2), light(1, (.70, -.5, 2.75), 2.5 * k, 15, 1.35)]
def M2(t, W, H):
    tt = two(t); see = sm(3.2, 3.5, tt)
    def eng(t): s = sm(3.2, 3.55, t); q = sm(.9, 1.25, t); sh = q * (1 - s); return pose('engineer', at=(-.55, 1.75, 0), A=frame(unit(A_((.55, -.8, 0)) * (1 - s) + A_((-.92, -.55, 0)) * s)), handr=(.30 + .10 * sh + .24 * s, .20 + .26 * sh + .14 * s, 1.02 + .18 * sh + .30 * s), handl=(-.32 - .06 * sh - .22 * s, .16 + .22 * sh + .16 * s, 1.0 + .16 * sh + .32 * s), curlr=.2, curll=.2, chest=(0, 4 - 3 * s, 0), look=(2.2, .8, 1.9) if s < .5 else (-2.6, .2, 1.6), turnmax=65)
    def cap_(t): s = sm(3.35, 3.75, t); return pose('captain', at=(1.85, 2.05, 0), A=frame(unit(A_((-.75, -.7, 0)))), handr=(.34, .18 + .1 * s, 1.15), handl=(-.30, .20, 1.25 + .1 * math.sin(t)), chest=(8 * s, 5, 0), look=(.4, 1.35, .8) if s < .5 else (-2.6, .2, 1.6), turnmax=60)
    def ali(t): d, y = walk(min(max(t - 2.25, 0), 2.4), T=.80); go = -1.0 + y * .85; return pose('alison', at=(-2.50 + y * .78, .55, 0), A=frame((1, .10, 0)), **{**d, **dict(gripr=0, gripl=0, look=(-.5, 1.7, 1.6), turnmax=50, act=dict(corner=.4 * sm(4.4, 4.6, t)))})
    fs = [eng, cap_] + ([ali] if tt > 1.8 else []); ps = [f(tt) for f in fs]; P = pack(ps, bridge()); cam = Cam((-.35, -2.5, 1.45), (-.35, 1.0, 1.25), 29); im = picture(scene, phase, cam, P, BL(tt), [(p, hist(f, tt)) for p, f in zip(ps, fs)], MINE, W, H, 2, t=tt, far=30, amb=.09, own=OWNS, sky=tunnel(tt), float_=0., key=(-.4, -.5, .7))
    return bubble.lay(im, t, (.66, .245, .27, .40), (.515, .43), 'hair', born=1.2, gone=3.35, write=0, seed=3, draw=.45)
def _scr(t, w, h):
    """what the sensors draw: registers"""
    S = np.zeros((h, w), np.uint8); k = w / 1920; c = (int(.50 * w), int(.60 * h)); R = .56 * h; q = lambda v: max(1, int(round(v * k))); pt = lambda x, y: (int(c[0] + x * R), int(c[1] - y * R)); S[:] = 0; S[np.mgrid[:h, :w][0] % q(13) < q(4)] = 1
    for r in (.35, .70, 1.05, 1.40): cv2.circle(S, c, int(r * R), 4 if r != 1.05 else 11, q(4))
    for a in range(0, 360, 30): x, y = math.cos(math.radians(a)), math.sin(math.radians(a)); cv2.line(S, pt(x * 1.0, y * 1.0), pt(x * 1.08, y * 1.08), 11, q(6))
    sw = 1.9 - 2.35 * t if t < 5 else 1.9 - 2.35 * t; Y, X = np.mgrid[:h, :w].astype(np.float32); an = np.arctan2(c[1] - Y, X - c[0]); r = np.hypot(X - c[0], Y - c[1]) / R; d = (an - sw) % (2 * math.pi); tail = np.clip(1 - d / 1.1, 0, 1); g = an * 60 / math.pi * 1.5; ln_ = np.abs(g - np.floor(g) - .5) * 2 < tail * .75; S[(r < 1.4) & (d < 1.1) & ln_] = 4; S[(r < 1.4) & (d < .035)] = 12
    # the wreck: something huge and flat, all folds
    e = sm(1.4, 2.6, t)
    if e > 0:
        top = [(-1.18, -.10), (-.80, .20), (-.42, .10), (-.05, .30), (.36, .16), (.72, .30), (1.06, .06)]; bot = [(-1.05, -.34), (-.62, -.12), (-.30, -.30), (.02, -.06), (.40, -.26), (.70, -.08), (.98, -.24)]; f = lambda p: pt(p[0] * .60 + .06, p[1] * .72 - .02); n = len(top); sh = int(e * n + .5)
        for i in range(min(sh, n - 1)):
            cv2.fillPoly(S, [np.int32([f(top[i]), f(top[i + 1]), f(bot[i + 1]), f(bot[i])])], 3 if i % 2 else 9); cv2.line(S, f(top[i]), f(bot[i]), 10, q(5)); cv2.polylines(S, [np.int32([f(top[i]), f(top[i + 1]), f(bot[i + 1]), f(bot[i])])], True, 10, q(5))
            for j in range(1, 7): u = j / 7; cv2.line(S, f((top[i][0] * (1 - u) + top[i + 1][0] * u, top[i][1] * (1 - u) + top[i + 1][1] * u)), f((bot[i][0] * (1 - u) + bot[i + 1][0] * u, bot[i][1] * (1 - u) + bot[i + 1][1] * u)), 1, q(4))
    if t > 4.:
        b = (t - 4) % .6 < .4; p = pt(.60, .52); z = q(36); v = 1 + 2.2 * (1 - sm(4., 4.35, t)); cv2.rectangle(S, (p[0] - z, p[1] - z), (p[0] + z, p[1] + z), 14 if b else 13, -1); cv2.rectangle(S, (p[0] - z, p[1] - z), (p[0] + z, p[1] + z), 0, q(5)); cv2.line(S, (p[0] - z, p[1] - z), (p[0] + z, p[1] + z), 0, q(5)); cv2.line(S, (p[0] - z, p[1] + z), (p[0] + z, p[1] - z), 0, q(5))
        for a, b_ in ((-1, -1), (1, -1), (1, 1), (-1, 1)): u = q(66 * v); x, y = p[0] + a * u, p[1] + b_ * u; cv2.line(S, (x, y), (x - a * q(30), y), 15, q(8)); cv2.line(S, (x, y), (x, y - b_ * q(30)), 15, q(8))
    return S
def M3(t, W, H):
    tt = two(t); n = sm(4.1, 4.4, tt)
    eng = lambda t: pose('engineer', at=(-.80, .0, .06), A=frame((.35, 1, 0)), chest=(0, 6, 3 * math.sin(t * .7)), head=(-6 - 12 * sm(4.1, 4.4, t), 0, 2 * math.sin(t * .9)), look=None)
    def cap_(t): n = sm(4.35, 4.7, t); return pose('captain', at=(.98, .15, -.25), A=frame((-.3, 1, 0)), chest=(0, 6, 2 * math.sin(t * .6 + 1)), head=(6, 2 + 6 * n, 0), handr=(.36, .3, 1.2), handl=(-.30 + .12 * n, .30 + .34 * n, 1.2 + .52 * n), idxl=0., curll=.8, fl=(.25, 1, .15))
    ps = [eng(tt), cap_(tt)]; P = pack(ps, bridge(0)); P[2] = 9; P[4] = 0
    cam = Cam((0, -1.75, 1.55), (.02, 0, 1.52), 34); w, h = W * 2, H * 2; S = _scr(tt, w, h)
    def sky(M, T, F, K, Z, cam): b = M < 0; M[b] = 16 + S[b]; T[b] = .5; F[b] = 0; K[b] = -1
    g = 1 + .5 * sm(1.4, 2.4, tt); L = [light(1, (0, 1.3, 1.7), 2.6 * g, 12, .8), light(0, (-.9, .25, .5), .7, -1), light(0, (.9, .35, .4), .6, -1), light(1, (.5, 1.2, 2.1), .5 * n, 14, .5)]; return picture(scene2, phase2, cam, P, L, [(p, None) for p in ps], MINE, W, H, 2, t=tt, far=12, amb=.03, own=OWNS, sky=sky, float_=0., key=(0, .8, .5))
@njit(fastmath=True)
def scene2(x, y, z, P): q, m = people(x, y, z, P); return min(q, 50.) * .92, m
@njit(fastmath=True)
def phase2(x, y, z, nx, ny, nz, m, P): return people_phase(x, y, z, m, P)
def M4(t, W, H):
    tt = two(t); g = sm(1.8, 2.9, tt) * (.92 + .08 * math.sin(tt * 23))
    eng = lambda t: pose('engineer', at=(-1.55, 2.35, 0), A=frame((.12, 1, 0)), handr=(.30, .34, 1.0), handl=(-.3, .34, 1.0), chest=(0, 8, 2 * math.sin(t * .8)))
    cap_ = lambda t: pose('captain', at=(-.35, 2.40, 0), A=frame((-.12, 1, 0)), handr=(.30, .35, 1.12), handl=(-.3, .36, 1.12), chest=(0, 6, 1.5 * math.sin(t * .7 + 2)), head=(0, 6, 0))
    ali = lambda t: pose('alison', at=(.62, -.55, 0), A=frame((-.38, 1, 0)), handr=(.10, -.27, .98), elbr=(1, -.5, 0), fr=(-.35, -.35, -.35), nr=(0, -1, .1), curlr=.95, handl=(-.33, .05, .98), chest=(0, 2, 0), head=(6, 0, 0))
    fs = [eng, cap_, ali]; ps = [f(tt) for f in fs]; P = pack(ps, bridge(0)); cam = Cam((.15, -2.75, 1.42), (-.12, 1.0, 1.24), 36); o, X = ps[2]['handR']; gf = unit(A_((-.90, .10, .42))); gu = unit(A_((.42, -.12, .90))); gat = o + (X[1] * .080 + X[2] * .026) * ps[2]['s'] + (0, -.02, 0); P[8:21] = arms.put(gat, gf, gu, 1.2); P[21] = 3 * sm(1.8, 2.9, tt); P[22] = 1; L = [light(1, (0, 5.2, 2.1), 1.9, 10, 3.2), light(0, (-.6, -.5, .6), .5, -1), light(1, (2.9, 2.0, 2.2), 2.2, -1, 2.4), light(1, (-3.2, 1.6, 2.4), 1.6, -1, 2.4)] + [light(1, tuple(gat + gf * .13 + gu * .10 + A_((0, -.13, 0))), .30 * g, 12, .22)] * (g > .02)
    def sky(M, T, F, K, Z, cam): k = M == CUP; T[k] = np.minimum(T[k] * 1.6 + .26 + .12 * g, .88); tunnel(tt + 7)(M, T, F, K, Z, cam)      # (the only steel here is the gun: a little more light on it, it lies black on black)
    def over(img, Z, cam):
        h, w = img.shape[:2]
        f = w * cam.mm / 36
        for k, (x, z) in enumerate(((-1.98, 2.02), (-.98, 2.20))):                         # two blank tags of light in the glass: her light, once for each of them
            u = sm(2.1 + .35 * k, 2.4 + .35 * k, tt)
            if u <= 0: continue
            q = A_([(-.5, -1), (.5, -1), (.5, .62), (.2, 1), (-.2, 1), (-.5, .62)]) * (.125, .19 * u); c, s_ = math.cos(.12 - .3 * k), math.sin(.12 - .3 * k); p = [A_((x + a * c - b * s_, 3.84, z + a * s_ + b * c)) - cam.eye for a, b in q]; p = np.int32([(w / 2 + f * (d @ cam.r) / (d @ cam.f), h / 2 - f * (d @ cam.u) / (d @ cam.f)) for d in p]); o = A_((x - .155 * s_, 3.84, z + .13 * u)) - cam.eye; o = (int(w / 2 + f * (o @ cam.r) / (o @ cam.f)), int(h / 2 - f * (o @ cam.u) / (o @ cam.f)))
            m = np.zeros((h, w), np.uint8); cv2.polylines(m, [p], True, 2, int(w * .007)); cv2.fillPoly(m, [p], 1); cv2.circle(m, o, int(w * .0045), 3, -1); d = Z > 3.6; img[(m == 2) & d] = burin.LIN[12]; img[(m == 1) & d] = burin.LIN[10]; img[(m == 3) & d] = burin.LIN[1]
        return img
    return picture(scene, phase, cam, P, L, [(p, None) for p in ps], MINE, W, H, 2, t=tt, far=30, amb=.05, own=OWNS, sky=sky, float_=0., over=over)
for f_ in (M1, M2, M3, M4): f_.on = 2                                                   # everything in them changes on twos
