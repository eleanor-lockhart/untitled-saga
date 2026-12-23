"""A1 to A8: the bridge of the Aurora, and how she leaves it. PAGE.md, III and VI. Bodies: common/crew5.py; the room: common/bridge5.py."""
import crimson, old; old.use('alison/common')
import math, sys, pathlib, functools
import numpy as np, cv2, burin
from numba import njit
import crew5; crew5.EDGE, crew5.STEPS, crew5.SIDE, crew5.REFINE = .06, 240, 1., 2
from crew5 import *
import bridge5 as B, clock, arms as AR, admiral5
from sparks import Sparks
from burin import Cam, light
from ease import sm, mix, keys, two
C = clock.cue; A_ = np.array
def glow(img, Z, cam, pts, rad, reg=12, core=10, a=1.):
    """a streak of light through points of the world: a hard line with a bright middle"""
    H, W = Z.shape; C_ = cam.row(); f = C_[12] * W; v = np.asarray(pts, float) - C_[:3]; d = v @ C_[3:6]
    if d.min() < .05: return
    q = np.stack([W / 2 + f * (v @ C_[6:9]) / d, H / 2 - f * (v @ C_[9:12]) / d], 1); r = np.asarray(rad) * f / d
    for k, c in ((1., reg), (.45, core)):
        m = np.zeros((H, W), np.uint8)
        for i in range(len(q) - 1):
            n = np.array([-(q[i + 1] - q[i])[1], (q[i + 1] - q[i])[0]]); n = n / (np.linalg.norm(n) + 1e-6); poly = np.array([q[i] + n * r[i] * k, q[i + 1] + n * r[i + 1] * k, q[i + 1] - n * r[i + 1] * k, q[i] - n * r[i] * k]); cv2.fillConvexPoly(m, np.round(poly * 16).astype(np.int32), 1, cv2.LINE_8, 4)
        cv2.circle(m, tuple(int(x) for x in np.round(q[-1])), int(max(r[-1] * k, 1)), 1, -1); h = (m > 0) & (Z > d.mean() - .3); img[h] = img[h] * (1 - a) + burin.LIN[c] * a
def px(cam, p, W, H):
    """a point of the world on the picture, and how far"""
    v = np.asarray(p, float) - cam.eye; d = float(v @ cam.f); f = W * cam.mm / 36; return np.array([W / 2 + f * (v @ cam.r) / d, H / 2 - f * (v @ cam.u) / d]), d
def held(p, kind, k=0., scale=1.):
    """in the right hand, pointing where the fingers do"""
    o, X = p['handR']; at = o + (X[1] * .080 + X[2] * .026) * p['s']; return B.thing(kind, at, X[1] * .97 - X[2] * .1, X[0], k, scale)
def pz(who, at, A, *ds, **kw):
    """pose() of several dicts laid over one another"""
    d = {}
    for q in ds: d.update(q)
    d.update(kw); return pose(who, at, A, **d)
def arc(t, *ks):
    """((time, pose dict), ...): held, then quick. A third item is how many seconds the move INTO that pose takes, before its time"""
    for a, b in zip(ks, ks[1:]):
        w = b[2] if len(b) > 2 else .17
        if t >= b[0]: continue
        if t > b[0] - w: u = (t - b[0] + w) / w; return blend(a[1], b[1], u * u * (3 - 2 * u))
        return a[1]
    return ks[-1][1]
# ------------------------------------------------------------------ A1: M4 of the last film goes on
def a1_people(t):
    q = 4. + t; up_ = sm(C('lifts'), C('lifts') + 2.2, t); st = sm(C('engine_stops') + .1, C('engine_stops') + .45, t); d = C('door_opens'); tn = sm(d + .55, d + .95, t)
    eng = pose('engineer', at=(-1.55, 2.35, 0), A=frame((.12, 1, 0)), handr=(.30, .34, 1.0 + .10 * up_), handl=(-.3, .34, 1.0), chest=(0, 8 - 5 * st, 2 * math.sin(q * .8)), head=(-14 * st, -8 * st, 0))
    cap_ = pose('captain', at=(-.35, 2.40, 0), A=frame((-.12, 1, 0)), handr=(.30, .35, 1.12), handl=(-.3, .36, 1.12), chest=(0, 6, 1.5 * math.sin(q * .7 + 2)), head=(10 * st, 6 - 10 * st, 0), tails=up_)
    ali = pose('alison', at=(.62, -.55, 0), A=frame((-.38, 1, 0)), handr=(.10, -.27, .98), elbr=(1, -.5, 0), fr=(-.35, -.35, -.35), nr=(0, -1, .1), curlr=.95, handl=(-.33 - .05 * up_, .05, .98 + .10 * up_), chest=(0, 2, 0), head=(6 - 34 * tn, 3 * tn, 0), gripr=.55 * sm(C('lifts') - .1, C('lifts') + .1, t), gripl=.55 * sm(C('lifts') - .1, C('lifts') + .1, t))
    l0 = C('lifts'); g = np.random.default_rng(3); dl = np.repeat(g.uniform(0, .9, 90), 4); top = np.repeat(g.uniform(.42, .92, 180), 2)
    def fl(n): u = np.clip((t - l0 - dl[:n]) / 2.1, 0, 1); return (u * u * (3 - 2 * u) * top[:n])[:, None]            # lock after lock, and no two come to the same height
    ali['float'] = fl; ali['fray'] = 1.0 * sm(l0 + .3, l0 + 2.6, t); return eng, cap_, ali
def tags(img, Z, cam, tt, k_=1.):
    """two blank tags of light in the glass (M4): her light, once for each of them"""
    h, w = img.shape[:2]
    for k, (x, z) in enumerate(((-1.98, 2.02), (-.98, 2.20))):
        u = k_
        if u <= .02: continue
        q = A_([(-.5, -1), (.5, -1), (.5, .62), (.2, 1), (-.2, 1), (-.5, .62)]) * (.125, .19 * u); c, s_ = math.cos(.12 - .3 * k), math.sin(.12 - .3 * k); p = np.int32([px(cam, (x + a * c - b * s_, 3.84, z + a * s_ + b * c), w, h)[0] for a, b in q]); o = tuple(int(v) for v in px(cam, (x - .155 * s_, 3.84, z + .13 * u), w, h)[0])
        m = np.zeros((h, w), np.uint8); cv2.polylines(m, [p], True, 2, int(w * .007)); cv2.fillPoly(m, [p], 1); cv2.circle(m, o, int(w * .0045), 3, -1); d = Z > 3.6; img[(m == 2) & d] = burin.LIN[12]; img[(m == 1) & d] = burin.LIN[10]; img[(m == 3) & d] = burin.LIN[1]
DOORL = (B.DX + 2.1, B.DY - 4.0, 3.15)
@functools.lru_cache(1)
def _two():
    """the two who stand in the door behind us, as two outlines: a slim one with a cropped round head; a shorter one in a big jacket, its collar two points at the neck, its hair spikes. A picture of the door's light: across 0..1, up from the feet at 0 to the far end at 1; 1 where they are"""
    w, h = 1000, 1500; m = np.zeros((h, w), np.uint8)
    def P_(pts, cx, H, both=True):
        for s in ((1, -1) if both else (1,)): cv2.fillPoly(m, [np.round(np.array([((cx + s * x * .74 * H) * w, (1 - y * H) * h) for x, y in pts]) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
    def oval(cx, H, y, rx, ry): a = np.linspace(0, 2 * math.pi, 60); P_([(rx * math.cos(q), y + ry * math.sin(q)) for q in a], cx, H, False)
    c, H = .285, .90                                                               # the slim one
    oval(c, H, .934, .053, .064); P_([(0, .90), (.025, .90), (.025, .845), (.062, .832), (.104, .812), (.116, .785), (.100, .71), (.077, .64), (.073, .58), (.085, .50), (.088, .455), (0, .45)], c, H)
    P_([(.098, .815), (.124, .795), (.140, .69), (.152, .58), (.158, .46), (.148, .425), (.132, .43), (.128, .47), (.120, .58), (.104, .69)], c, H); P_([(.010, .47), (.087, .47), (.078, .26), (.068, .03), (.082, .0), (.034, .0), (.036, .26)], c, H)
    c, H = .715, .835                                                              # the shorter one
    oval(c, H, .930, .057, .062); P_([(0, .80), (.085, .82), (.060, .905), (0, .92)], c, H); g = np.random.default_rng(6)
    for a in np.radians(np.linspace(-32, 212, 15)): r_ = .098 + .040 * g.random(); b = a + .20 * g.uniform(-1, 1); P_([(.050 * math.cos(a - .20), .930 + .054 * math.sin(a - .20)), (r_ * math.cos(b), .930 + r_ * math.sin(b)), (.050 * math.cos(a + .20), .930 + .054 * math.sin(a + .20))], c, H, False)
    P_([(.020, .815), (.060, .865), (.142, .915), (.124, .80), (.06, .79)], c, H)    # the collar
    P_([(0, .85), (.03, .84), (.088, .822), (.150, .79), (.166, .75), (.150, .62), (.150, .47), (.146, .415), (0, .41)], c, H); P_([(.140, .795), (.176, .76), (.200, .63), (.206, .50), (.196, .415), (.166, .42), (.166, .50), (.158, .62)], c, H); P_([(.014, .43), (.090, .43), (.080, .25), (.070, .035), (.090, .0), (.034, .0), (.036, .25)], c, H)
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 5)
def a1_cam(k, sh=0.): return Cam((.15 + .32 * k + sh, -2.75 - .72 * k, 1.42 + 1.08 * k), (-.12 - .30 * k + sh, 1.0 - .1 * k, 1.24 - .56 * k + sh), 36 - 3 * k)
SHAPE = (.120, .575, .195, .465, 1.0, .515)                                       # the door's light in the last picture of A1: left and right at its lower edge, left and right at the far end; how low, how high (shares of width and height)
def doorway(M, T, F, K, Z, cam, op):
    """the light of the open door on the floor: a long shape from the lower edge of the frame to the foot of the desk, E in lines, a little F at the near end, its far end thinning into violet; two long shadows in it. It lies in the floor's plane and is laid out in the last picture, so that nobody stands on it. op 0..1: how far the door has slid"""
    if op < .004: return
    m = _two(); e = a1_cam(1.); j, i = np.nonzero(M == B.FLOOR); H, W = M.shape; f = W * cam.mm / 36; r = cam.f[None] + ((i + .5 - W / 2) / f)[:, None] * cam.r + ((H / 2 - j - .5) / f)[:, None] * cam.u; s = -cam.eye[2] / np.minimum(r[:, 2], -1e-4); p = cam.eye + r * s[:, None]
    v = p - e.eye; z = np.maximum(v @ e.f, 1e-3); g = e.mm / 36; sx = .5 + g * (v @ e.r) / z; sy = .5 - g * (v @ e.u) / z * W / H; u = (SHAPE[4] - sy) / (SHAPE[4] - SHAPE[5]); a, b = SHAPE[0] + (SHAPE[2] - SHAPE[0]) * u, SHAPE[1] + (SHAPE[3] - SHAPE[1]) * u; x = (sx - a) / (b - a)
    k = (x > 1 - op) & (x < 1) & (u < 1) & (s < 20) & (z > .01); j, i, x, u = j[k], i[k], x[k], u[k]
    if not len(x): return
    X_, Y_ = np.clip(x * m.shape[1], 0, m.shape[1] - 2), np.clip((1 - np.maximum(u, .004)) * m.shape[0], 0, m.shape[0] - 2); xi, yi = X_.astype(int), Y_.astype(int); fx, fy = X_ - xi, Y_ - yi; sh = (m[yi, xi] * (1 - fx) + m[yi, xi + 1] * fx) * (1 - fy) + (m[yi + 1, xi] * (1 - fx) + m[yi + 1, xi + 1] * fx) * fy; seam = np.where(T[j, i] < .02, .5, 1.); t = np.interp(u, [-.4, 0, .14, .30, .74, 1.], [.86, .72, .56, .47, .40, .07]) * seam; q = sh < .5; M[j[q], i[q]] = B.VOIDM; T[j[q], i[q]] = t[q]; K[j[q], i[q]] = -1; pk = p[k]; F[j[q], i[q]] = pk[q, 1] * 34 + pk[q, 0] * 5; T[j[~q], i[~q]] = 0.
PIST = {B.AR + AR.RING: [12, 12], B.AR + AR.DARK: [0, 1, 2, 8], B.AR + AR.GRIP: [0, 1, 2, 8]}
def A1(t, W, H):
    tt = two(t); e, lf, d, gs = C('engine_stops'), C('lifts'), C('door_opens'), C('gun_sleeps'); on = 1 - sm(e, e + .16, tt); dk = sm(d, d + .62, t); aw = 3 * (1 - sm(gs, gs + .2, tt)); g = aw / 3 * (.92 + .08 * math.sin((4 + tt) * 23)); off_ = sm(e + .1, e + .6, tt)
    ps = list(a1_people(tt)); ali = ps[2]; o, X = ali['handR']; gf, gu = unit(A_((-.90, .10, .42))), unit(A_((.42, -.12, .90))); gat = o + (X[1] * .080 + X[2] * .026) * ali['s'] + (0, -.02, 0)
    k = sm(lf + .1, 4.3, t); sh = .012 * math.exp(-max(t - e, 0) * 7) * math.sin(t * 70) * (t > e); cam = a1_cam(k, sh)
    v = 1.5 * (11 + min(t, e) + .18 * (1 - math.exp(-max(t - e, 0) / .18))); L = [light(1, (0, 5.2, 2.1), 1.9 * on + .8 * (1 - on), 10 if on > .4 else 3, 3.2), light(0, (-.6, -.5, .6), .5 * (.30 + .70 * on), -1), light(1, (2.9, 2.0, 2.2), 2.2 * (.35 + .65 * on), -1, 2.4), light(1, (-3.2, 1.6, 2.4), 1.6 * (.35 + .65 * on), -1, 2.4)]
    if g > .02: L.append(light(1, tuple(gat + gf * .13 + gu * .10 + A_((0, -.13, 0))), .30 * g, 12, .22))
    def extra(M, T, F, K, Z, c):
        q = M == B.AR + AR.STEEL; T[q] = np.minimum(T[q] * 1.6 + .26 + .12 * g, .88) * (1 - .45 * (1 - aw / 3)); T[M == B.AR + AR.RING] = .5 if aw > .3 else 0.
        doorway(M, T, F, K, Z, c, dk)
        if dk > .02: h_ = MAT('alison') + HAIR; p_ = (M >= 32) & (M != h_); s_ = only(M, 'alison') > 0; thin(M, T, K, Z, p_ & s_, M.shape[1] * .0024, 14, .97 * dk, 0.); thin(M, T, K, Z, p_ & ~s_, M.shape[1] * .0016, 14, .97 * dk, 0.)      # people stay dark: one narrow edge, on the side of the light
    def over(img, Z, c): tags(img, Z, c, tt, 1 - sm(e, e + .35, tt))
    fl = B.floaters(max(tt - lf, 0)) if tt >= lf else B.floaters(0.); rims = ()
    if off_ > .02: rims += (rim(cam, (-.5, 1, .35), .93 * off_, 3, .42),)
    return B.shot(cam, ps, tt, W, H, L=L, things=[B.grille(), B.thing(B.ION, gat, gf, gu, aw, 1.2), *fl], door=0., chair=(2.35, 1.15, 2.6), float_=0., sky=B.outside(v, on), over=over, extra=extra, ramps={**PIST, B.AR + AR.RING: [12, 12] if aw > .3 else [1, 1], B.VOIDM: [2, 14, 15]}, own=(B.VOIDM,), amb=.05, rims=rims)
# ------------------------------------------------------------------ A2: the same outline twice
CROSS = dict(handr=(-.13, .235, 1.20), handl=(.12, .20, 1.13), elbr=(1., -.1, -.55), elbl=(-1., -.1, -.55), fr=(-1, .15, .15), nr=(0, -1, -.2), fl=(1, .1, .2), nl=(.1, -1, .1), curlr=.35, curll=.35)
LEAN = dict(hips=(.045, -.06, -.02), pelvis=(0, -4, 4), chest=(0, -7, -2), footr=(.09, .06, 0, 8, 0), footl=(-.17, -.27, .24, 26, 70), kneel=(-.95, .85, 0), gripr=.5, gripl=.3)
CROSS2 = {**CROSS, 'handr': (-.12, .245, 1.235), 'handl': (.125, .21, 1.16), 'curlr': .5, 'curll': .5}
LEAN2 = {**LEAN, 'chest': (0, -9, -2), 'footl': (-.19, -.25, .22, 32, 66), 'kneel': (-1.1, .75, 0)}
def legs(M, T, F, K, Z, cam):
    """A2: two pairs of legs before a dark desk: black, one clean edge from the desk's screens and one from the door's side"""
    firecut(M, T, F, K, Z, cam)
    for w in ('alison', 'apprentice'): q = (M == MAT(w) + TROUSER) | (M == MAT(w) + BOOT); K[q & (K != 3)] = -1; T[q & (K != 3)] *= .5; n = M.shape[1] * .0021; thin(M, T, K, Z, q, -n, 15, .97); thin(M, T, K, Z, q, n * 1.3, 11, .97, -.6)
    for w in ('captain', 'steward'):                                           # the two far behind: whole outlines too, violet and F, or they are lost in the dark at full size
        b = MAT(w); q = (M >= b) & (M < b + 28); lo = ((M == b + TROUSER) | (M == b + BOOT)) & (K == 15); K[lo] = -1; T[lo] *= .5; n = M.shape[1] * .0015; thin(M, T, K, Z, q, n, 3, .97); thin(M, T, K, Z, q, -n, 15, .97)
def A2(t, W, H):
    tt = two(t); g, k, n = C('gives_cup'), C('copies'), C('notices'); AA, AB = A_((-.66, 2.62, 0)), A_((.20, 2.62, 0)); fa = fb = unit((-.52, -1, 0)); cam = Cam((-2.75, -.62, 1.30), (.27, 1.92, 1.08), 38)
    nt = sm(n, n + .30, tt); nt2 = sm(n + .55, n + .8, tt); rel = g + .22; off0 = AA + A_((-.02, -.60, 1.35)); drift = min(max((tt - rel) / 2.6, 0), 1); drift = drift * (2 - drift); cp = off0 + A_((.03, .02, .30)) * drift; away = AA + A_((-2.2, -3.2, 1.9)); bb = AB + (0, 0, 1.58)
    see = sm(g - .45, g - .15, tt) * (1 - sm(g + 1.3, g + 1.7, tt)); lk = away * (1 - see) + cp * see; lk = lk * (1 - nt * .45) + bb * nt * .45; fc = dict(kp=.80, amb=.10)
    ali = pose('alison', AA, frame(fa), look=lk, turnmax=44, head=(0, 7, 0), act=dict(gaze=tuple(bb if tt > n - .12 else cp if see > .3 else away), lid=.80 + .22 * nt, browin=.6 + 2.6 * nt2, browout=2.2 * nt2, corner=-.08 * nt, fall=.30, down=(0, -.5, .8), loose=1.2, kp=.9, amb=.12), **CROSS, **LEAN)
    w0 = 1.05; w, y = walk(min(tt, w0), step=.62, T=.56, lead=.2, who='apprentice'); u = sm(w0 - .15, w0 + .15, tt); p0 = AB + A_((1.05, -1.10, 0)); p1 = AA + A_((.40, -.92, 0)); s = min(tt / w0, 1.); at = p0 * (1 - s) + p1 * s; f0 = unit(p1 - p0)
    offer = dict(handr=(.12, .50, 1.22), fr=(-.1, 1, .1), nr=(-1, 0, 0), curlr=.55 - .5 * sm(rel - .1, rel + .1, tt), handl=(-.22, .22, 1.12), chest=(0, 8, 0), gripr=.5, gripl=.5); faceA = unit(AA - p1); A = slerp(frame(f0), frame(faceA), u); d = blend({**STAND, **w, 'handr': (.16, .42, 1.20), 'curlr': .55}, {**STAND, **offer}, u)
    v = sm(g + .55, g + 1.25, tt)                                              # goes to stand beside her
    if v > 0: at = p1 * (1 - v) + AB * v + A_((0, -.12, 0)) * math.sin(v * math.pi); A = slerp(frame(faceA), frame(fb), v); st = dict(handr=(.33, .08, .98), handl=(-.33, .06, .98), chest=(0, 2, 0), footr=(.10, .04 + .2 * math.sin(v * 9) * (1 - v), 0, 10, 0), footl=(-.10, .04 - .2 * math.sin(v * 9) * (1 - v), 0, 10, 0), gripr=.5, gripl=.5); d = blend({**STAND, **offer}, {**STAND, **st}, v)
    c1 = sm(k, k + .30, tt); c2 = sm(k + .25, k + .55, tt); c3 = sm(k + .55, k + .85, tt)            # the arms, the chin, the knee: one after another
    if c1 > 0: d = blend(d, {**d, **CROSS2}, c1); d = blend(d, {**d, **LEAN2}, c3)
    al = ali['H']; far = AB + A_((-2.2, -3.4, 2.2)); peek = c2 > .5 and tt > n - .5; app = pz('apprentice', at, A, d, look=al * (1 - c2) + far * c2 if v > .1 else al, turnmax=70 if c2 < .5 else 44, head=(0, 9 * c2, 0), act=dict(gaze=tuple(al if c2 < .4 or peek else far), corner=.30 + .45 * peek, cheek=.3 * peek, lid=1.05 - .22 * c2, **fc))
    cup = held_cup(app)[1:4] if tt < rel else cp; bob = .008 * math.sin(tt * 1.7)
    if rel <= tt < rel + .25: cup = held_cup(app)[1:4] * (1 - (tt - rel) / .25) + cp * (tt - rel) / .25
    cupth = [B.thing(B.CUP, cup + A_((0, 0, bob)), (.8, -.6, .1 + .3 * drift), (.25 * drift, .06 * math.sin(tt), 1), 0, 1.25), B.thing(B.TEAT, cup + A_((0, 0, .100 + bob + .05 * drift)), k=tt * 3, scale=1.0)]
    cap_ = pose('captain', (2.02, 1.86, 0), frame((.42, -.90, 0)), handr=(.28, .22, 1.2), handl=(-.28, .2, 1.2), tails=.4, look=(2.50, 1.02, 1.6), act=dict(**fc)); q = .5 + .5 * math.sin(tt * 2.2); stw = pose('steward', (2.50, 1.02, 0), frame((-.62, .78, 0)), handr=(.20, .42, 1.25 + .10 * q), handl=(-.2, .34, 1.1), look=(2.02, 1.86, 1.9), curlr=.1, act=dict(**fc), gripr=.5, gripl=.5)
    L = [light(1, (.2, 5.6, 2.9), 1.0, 3, 3.2), light(1, (-2.2, -.9, 2.9), 1.1, -1, 2.2), light(1, (3.5, -.6, 2.8), 1.2, 15, 1.6), light(1, tuple(cp + A_((0, -.05, .14))), .55, 15, .35)]
    keep = [f for f in B.floaters(7 + tt) if np.linalg.norm(f[1:3] - A_((-.3, 1.6))) > 1.3 and f[0] != B.BOOKT and not (f[0] == B.CUP and .62 < px(cam, f[1:4], 1., .5625)[0][0] < .95)]
    return B.shot(cam, [ali, app, cap_, stw], tt, W, H, L=L, things=[B.grille(), *cupth, *keep], sky=B.outside(3.), extra=lambda M, T, F, K, Z, c: (legs(M, T, F, K, Z, c), dark_head(M, T, K, Z, .7)), amb=.05, ramps={**WR, B.WALL: [0, 0, 1, 1, 2]}, rims=(rim(cam, (-.2, 1, .45), .95, 3, .35), rim(cam, (.80, -.62, .25), .96, 15, .46), rim(cam, (-.2, 1, .5), .93, 9, .70)))
def held_cup(p): o, X = p['handR']; at = o + (X[1] * .085 + X[2] * .045) * p['s']; return B.thing(B.CUP, at)
def held_at(t, p): return held_cup(p)[1:4]
# ------------------------------------------------------------------ A3 and A8: all of it, from the corner by the door
CP, AP = A_((-.45, .9, 0)), A_((.47, .84, 0)); E_ = unit(AP - CP); R_ = A_((E_[1], -E_[0], 0))        # where the captain and she stand, the way from one to the other, the captain's right
def wide(mm=29.5, k=0.): return Cam((-3.95, -4.05, 2.15), (1.02, .42, 1.42), mm)
FLASKED = dict(handr=(.42, .14, .98), fr=(0, .25, -1), nr=(-1, 0, 0), curlr=.8, handl=(-.33, .20, .90), gripr=.8, gripl=.5)
def flask(p, tt):
    """the engineer's flask, on its strap in his right hand: it does not hang any more, it stands off (the one at his side is taken away). The thing, and where the strap goes"""
    p['P'][crew5.oD + crew5._DK.index('flask')] = 0.; o, X = p['handR']; h = o + X[1] * .07; u = unit(A_((-.10 + .06 * math.sin(tt * 1.3), .10, .95))); return B.thing(B.FLASKT, h - u * .36, p['Cx'][1], u, 0, 1.5), h, h - u * .15
def A3(t, W, H):
    tt = two(t); sh, si = C('shadow_reaches'), C('shows_it'); T0 = 2.75; w, y = walk(min(tt, T0), step=.60, T=T0 / 4, lead=0., who='captain'); y1 = 4 * .60; p0 = CP + A_((-1.62, 1.02, 0)); s = (y + .30) / y1; s = min(max(s, 0), 1); at = p0 * (1 - s) + CP * s; f = unit(CP - p0); fc = dict(kp=.80, amb=.10); u = sm(T0 - .2, T0 + .25, tt)
    op = sm(si - .55, si - .1, tt); of = sm(si - .05, si + .2, tt); st = dict(handr=(.30, .10, 1.1), handl=(-.30, .1, 1.1), chest=(0, 2, 0), gripr=.5, gripl=.5); show = {**st, 'handr': (.12, .60, 1.40), 'fr': (0, 1, .1), 'nr': (0, -.1, 1), 'curlr': .9 - .85 * of, 'elbr': (.8, -.4, -.8), 'chest': (10, 8, 0)}
    d = blend(blend({**STAND, **w}, {**STAND, **st}, u), {**STAND, **show}, op); cap_ = pz('captain', at, slerp(frame(f), frame(E_), u), d, look=AP + (0, 0, 1.6), turnmax=50, tails=.55, act=dict(lid=.95, browin=-1.2, knit=1.6, **fc))
    arr = sm(sh - .1, sh + .25, tt); AQ = CP + E_ * 1.32; ali = pose('alison', AQ, frame(unit(A_((-.9, -.35, 0)) * (1 - arr) - E_ * arr)), look=(at + (0, 0, 1.85)) * arr + A_((.9, -.2, 1.5)) * (1 - arr), turnmax=70, handr=(.32, .10, 1.0), handl=(-.30, .12, 1.02), gripr=.5, gripl=.5, act=dict(fall=.35, down=(0, -.6, .7), loose=1.2, kp=1., amb=.2))
    hand = cap_['handR'][0]; app = pose('apprentice', (1.62, -.10, 0), frame((-.9, .30, 0)), look=(hand if tt > si + .25 and tt < si + .8 else ali['H'] if tt < si + .25 else at + (0, 0, 1.85)), turnmax=70, handr=(.26, .20, 1.14), handl=(-.26, .22, 1.16), gripr=.5, gripl=.5, act=dict(**fc))
    stw = pose('steward', (1.62, -2.25, 0), frame((-.85, .75, 0)), look=at + (0, 0, 1.8), turnmax=60, handr=(.10, .25, 1.15), handl=(-.16, .22, 1.2), chest=(0, 4, 0), gripr=.5, gripl=.5, act=dict(**fc)); eng = pose('engineer', clock.PLACE['engineer'], frame(unit(A_((.35, 1, 0)) * (1 - arr) + A_((.75, -.5, 0)) * arr)), look=at + (0, 0, 1.7) if arr > .2 else None, **FLASKED); fl_, s0, s1 = flask(eng, tt)
    X = cap_['handR'][1]; big = mix(1.15, 2.05, sm(si - .36, si - .12, tt)); ih = hand + X[1] * .09 + A_((0, 0, .040 * big)); th = [B.grille(), fl_] + ([B.thing(B.INH, ih, -R_ * .55 + E_ * .8, (0, 0, 1), 0, big)] if tt > si - .36 else [])      # it comes up out of the fist while that opens
    for f_ in B.floaters(9 + tt):                                              # they make way for the captain
        if f_[0] == B.BOOKT: continue
        if f_[0] == B.CUP and .26 < px(wide(), f_[1:4], 1., .5625)[0][0] < .47: continue
        q = f_[1:3] - (p0 * .5 + CP * .5)[:2]; a = np.linalg.norm(q); f_[1:3] += unit(A_((*q, 0)))[:2] * .45 * math.exp(-(a / .8) ** 2) * sm(.3, 2.2, tt); th.append(f_)
    cam = wide()
    def extra(M, T, F, K, Z, c):
        warmfloor(M, T, F, K, Z, c); q = np.isin(M, [B.AR + v for v in (AR.SHELL, AR.STEEL, AR.BAND)]); T[q] = np.maximum(T[q], .97); K[q] = 10; b = MAT('captain'); q = (M >= b) & (M < b + MP); h_ = px(c, ih, M.shape[1], M.shape[0])[0]
        fx = px(c, fl_[1:4], M.shape[1], M.shape[0])[0]; jj, ii = np.nonzero(M == B.STEELM); n_ = np.hypot(ii - fx[0], jj - fx[1]) < .03 * M.shape[1]; jj, ii = jj[n_], ii[n_]; T[jj, ii] = np.clip(.60 + .40 * (ii - fx[0]) / (.012 * M.shape[1]), .12, .97); K[jj, ii] = np.where(T[jj, ii] > .42, 10, 3)      # steel: to be seen
        if of > .02: jj, ii = np.nonzero(q); n_ = np.hypot(ii - h_[0], jj - h_[1]) < .014 * M.shape[1]; T[jj[n_], ii[n_]] = np.maximum(T[jj[n_], ii[n_]] * .9, .34 * of); K[jj[n_], ii[n_]] = 9      # the hand under it is lit by it, and stays a hand
    def over(img, Z, c):
        w, h = img.shape[1], img.shape[0]; m_ = np.zeros((h, w), np.uint8)
        for e_ in (-1, 1): q = A_([px(c, s0 * (1 - v) + s1 * v + eng['Cx'][1] * .035 * e_ * math.sin(v * 2.6), w, h)[0] for v in np.linspace(0, 1, 9)]); cv2.polylines(m_, [np.round(q * 16).astype(np.int32)], False, 255, max(1, round(w * .0011)), cv2.LINE_8, 4)
        img[(m_ > 0) & (Z > np.linalg.norm(s0 - c.eye) - .35)] = burin.LIN[9]                    # not over whoever walks past in front of him
    return B.shot(cam, [eng, cap_, ali, app, stw], tt, W, H, L=LW(), things=th, door=1., sky=B.outside(3.), over=over, extra=extra, ramps=WR, rims=RW(cam))
def LW(lamp=4.2): return [light(1, (-3.75, 2.45, 2.75), 2.5, 3, 4.0), light(1, tuple(B.VAT + A_((-1.05, -.25, -.35))), lamp, 10, .55, skip=-2), light(1, (2.6, -5.9, 2.5), .9, 15, 5., skip=-2)]
WR = {B.WALL: [0, 1, 1, 2], B.FLOOR: [0, 0, 1, 2, 3], B.FRAME: [0, 0, 0, 1], B.DESK: [0, 0, 1, 2], B.VOIDM: [2, 14, 15]}
def RW(cam): return (rim(cam, (-.9, .35, .30), .95, 3, .25), rim(cam, (.55, -1, .40), .96, 15, .42))
def warmfloor(M, T, F, K, Z, cam):
    """where the warm light of the door lies on the floor, the floor is warm"""
    K[(M == B.FLOOR) & (K == 15)] = -1; j, i = np.nonzero(M == B.FLOOR); H, W = M.shape; f = W * cam.mm / 36; r_ = cam.f[None] + ((i + .5 - W / 2) / f)[:, None] * cam.r + ((H / 2 - j - .5) / f)[:, None] * cam.u; p = cam.eye + r_ * (-cam.eye[2] / np.minimum(r_[:, 2], -1e-4))[:, None]; x, y = p[:, 0], p[:, 1]
    lam = (x - 2.9) / np.maximum(y + 7.1, .1); k = (np.abs(lam + .37) < .125) & (y < .95); j, i, y, x = j[k], i[k], y[k], x[k]; sd = T[j, i] < .10; t = np.interp(y, [-4, -1.6, -.4, .95], [.62, .50, .40, .06]); M[j, i] = B.VOIDM; T[j, i] = t * np.where(sd, .62, 1.); F[j, i] = y * 34 + x * 5; K[j, i] = -1; firecut(M, T, F, K, Z, cam)
# ------------------------------------------------------------------ the fight
@functools.lru_cache(8)
def _urchin(seed, n):
    """the strokes of a ball of light: a way out of the middle, how long, how wide, where its colours end, its own time"""
    g = np.random.default_rng(seed); v = g.normal(size=(n, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True); return v, .74 + .36 * g.random(n) + 1.5 * g.random(n) ** 5, g.uniform(.6, 1.35, n), g.uniform(.80, 1.15, (n, 2)), g.uniform(0, 6.283, n), g.uniform(.10, .5, n)
def fire(img, Z, cam, p, r, t=0., d=None, n=210, seed=2, trail=1.3, heart=.36):
    """a ball of light cut with a burin (A4, A5, F7): a white heart; round it short straight strokes in every direction of space, uneven, a few of them long; each is white at its root, then F, then E, and ends in a point. No outline.
    p, r: where and how big (metres, to where most strokes end). d: the way it flies: the strokes behind it are longer and lean back. t: they breathe. The light it throws is yours to add: firelight()"""
    H, W = img.shape[:2]; p = np.asarray(p, float); (cx, cy), z = px(cam, p, W, H)
    if z < .06: return
    f = W * cam.mm / 36; R = r * f / z; q = R * 4.2; x0, x1, y0, y1 = int(max(cx - q, 0)), int(min(cx + q, W)), int(max(cy - q, 0)), int(min(cy + q, H))
    if x1 - x0 < 2 or y1 - y0 < 2: return
    v, ln_, w, cs, ph, r0 = _urchin(seed, n); v = v.copy(); L = ln_ * (1 + .16 * np.sin(ph + t * 2.))
    if d is not None: d = unit(d); b = np.clip(-(v @ d), 0, 1); L = L * (1 + trail * b ** 2 * (.5 + .5 * np.sin(ph * 3) ** 2)); v = v - d * (.30 * (1 - b))[:, None]; v /= np.linalg.norm(v, axis=1, keepdims=True)
    sub, zz = img[y0:y1, x0:x1], Z[y0:y1, x0:x1]; C_ = np.stack([cam.r, cam.u, cam.f]); far_ = np.linalg.norm(p - cam.eye); wmin = W / 1920 * .55
    for reg, k, wd in ((14, 1., 1.), (15, .66, .92), (10, .40, .85)):
        m = np.zeros(zz.shape, np.uint8)
        for i in range(n):
            u = k if k == 1 else k * cs[i, 0]; a, b = p + v[i] * r * r0[i] * .8, p + v[i] * r * L[i] * u; pa, za = px(cam, a, W, H); pb, zb = px(cam, b, W, H)
            if min(za, zb) < .04: continue
            e = pb - pa; le = np.linalg.norm(e)
            if le < 1e-3: continue
            nn = np.array([-e[1], e[0]]) / le; h = max(r * .052 * w[i] * f / za * wd, wmin); hb = h * (1 - u / 1.02) if k < 1 else 0.; q = np.array([pa + nn * h, pb + nn * hb, pb - nn * hb, pa - nn * h]) - (x0, y0); cv2.fillConvexPoly(m, np.round(q * 16).astype(np.int32), 1, cv2.LINE_8, 4)
        if reg == 10: cv2.circle(m, (int(cx - x0), int(cy - y0)), max(int(R * heart), 1), 1, -1)
        h_ = (m > 0) & (zz > far_ - r * .8); sub[h_] = burin.LIN[reg]
def firelight(p, power=1.6, reach=.8): return light(1, tuple(p), power, 15, reach)
def firecut(M, T, F, K, Z, cam):
    """where the light of a fire is weaker, it is E and not F"""
    K[(K == 15) & (T < .86)] = 14
def camline(t, *ks):
    """a camera's path through ((time, value), ...): smooth, never stopping at a key (keys() does), never overshooting"""
    x = np.array([k[0] for k in ks], float); y = np.array([np.atleast_1d(k[1]) for k in ks], float); t = min(max(t, x[0]), x[-1]); h = np.diff(x)[:, None]; dl = np.diff(y, axis=0) / h; m = np.zeros_like(y); m[0], m[-1] = dl[0], dl[-1]
    for i in range(1, len(x) - 1): a, b = dl[i - 1], dl[i]; w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]; m[i] = np.where(a * b > 0, (w1 + w2) / (w1 / np.where(a == 0, 1, a) + w2 / np.where(b == 0, 1, b)), 0)
    i = min(int(np.searchsorted(x, t, 'right')) - 1, len(x) - 2); s = (t - x[i]) / h[i, 0]; o = (2 * s ** 3 - 3 * s ** 2 + 1) * y[i] + (s ** 3 - 2 * s ** 2 + s) * h[i] * m[i] + (-2 * s ** 3 + 3 * s ** 2) * y[i + 1] + (s ** 3 - s ** 2) * h[i] * m[i + 1]; return float(o[0]) if len(o) == 1 else o
def rim(cam, w, *a):
    """edge light from a way in the WORLD: as the camera walks round, the edge walks round the bodies"""
    w = unit(w); return ((w @ cam.r, w @ cam.u, -(w @ cam.f)), *a)
def fight_captain(k, t=0., **kw):
    """k 0: stands before her; 1: leans over her, the right arm out like a bar"""
    a = dict(footr=(.12, .06, 0, 10, 0), footl=(-.12, -.10, 0, 14, 0), handr=(.30, .20, 1.1), handl=(-.30, .20, 1.15), chest=(0, 3, 0)); b = dict(footr=(.13, .34, 0, 6, 0), footl=(-.15, -.40, 0, 24, 16), kneer=(.1, 1, 0), hips=(0, .06, -.10), pelvis=(14, 8, 0), chest=(26, 17, 0), handr=(.10, .92, 1.47), elbr=(.6, -.2, -1), handl=(-.30, .52, 1.22), fr=(0, 1, -.16), nr=(-1, 0, 0), fl=(-.1, 1, .25), nl=(.7, .2, -.6), curlr=.8, idxr=.45, curll=.12, tails=.75)
    return pose('captain', CP, frame(E_), **{**blend({**STAND, **a}, {**STAND, **b}, k), 'tails': .3 + .5 * k, 'gripr': .5, 'gripl': .5, **kw})
def fight_her(k, t=0., **kw):
    """k 0: stands; 1: bent back from the knees under the shot"""
    a = dict(footr=(.11, .02, 0, 10, 0), footl=(-.12, .0, 0, 12, 0), handr=(.32, .12, 1.0), handl=(-.32, .12, 1.0), chest=(0, -2, 0)); b = dict(footr=(.15, .10, 0, 14, 0), footl=(-.16, -.02, 0, 18, 0), kneer=(.28, 1, .1), kneel=(-.28, 1, .1), hips=(0, .12, -.27), pelvis=(0, -46, 0), chest=(-5, -68, 0), handr=(.74, -.62, 1.26), handl=(-.62, -.98, .86), elbr=(0, -.4, -1), elbl=(0, -.4, -1), fr=(.8, -.4, .35), nr=(.2, .5, .8), fl=(-.6, -.7, -.1), nl=(-.3, .3, .9), curlr=.12, curll=.12, head=(0, -72, 0))
    return pose('alison', AP, frame(-E_), **{**blend({**STAND, **a}, {**STAND, **b}, k), 'gripr': .9, 'gripl': .9, **kw})
def muzzle(p): o, X = p['handR']; at = o + (X[1] * .080 + X[2] * .026) * p['s']; f = unit(X[1] * .97 - X[2] * .1); return at + f * .17 * 1.25 + X[0] * .045 * 1.25, f
import hand as HD
SPREAD = HD.shape((15, 3.5, -8, -21), ((3, -4, -1), (2, -4, -1), (3, -3, -1), (4, -2, 0)), (56, 8, 34, -4, -10))
def open_palm(img, Z, cam, w, s=.225, lean=14., cols=(0, 14, 15), side=1):
    """A4: an open right hand held up against somebody, its palm to us, the fingers spread: don't! Drawn in the plane of the picture at the wrist w (world), so that it reads at any size: black outline, E, F along one side, a few cuts in the shade. s: metres from wrist to fingertip"""
    H, W = img.shape[:2]; (cx, cy), z = px(cam, w, W, H); f = W * cam.mm / 36 / z * s / .185; a = math.radians(lean); q = lambda x, y: (cx + f * (side * x * math.cos(a) - y * math.sin(a)), cy - f * (side * x * math.sin(a) + y * math.cos(a)))
    caps = ((.030, .080, .058, .156, .0118, .0085), (.010, .086, .018, .182, .0122, .0088), (-.011, .084, -.024, .172, .0118, .0085), (-.030, .076, -.066, .138, .0102, .0075), (.028, .028, .082, .080, .0145, .0100)); hand = ((-.027, -.012), (.024, -.012), (.043, .030), (.042, .086), (.010, .098), (-.038, .084), (-.041, .038))
    def put(m, g, dx=0., pal=True):
        for x0, y0, x1, y1, r0, r1 in caps:
            u = A_((x1 - x0, y1 - y0)); u = u / np.linalg.norm(u); n = A_((u[1], -u[0])); p0, p1 = A_((x0, y0)) + n * dx * r0, A_((x1, y1)) + n * dx * r1; c = [q(*(p0 + n * (r0 + g))), q(*(p1 + n * (r1 + g))), q(*(p1 - n * (r1 + g))), q(*(p0 - n * (r0 + g)))]; cv2.fillPoly(m, [np.round(A_(c) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
            for p_, r_ in ((p0, r0), (p1, r1)): cv2.circle(m, tuple(int(v * 16) for v in q(*p_)), max(int((r_ + g) * f * 16), 1), 1, -1, cv2.LINE_8, 4)
        if pal: c = A_(hand); c = c + np.sign(c - (0, .04)) * g; cv2.fillPoly(m, [np.round(A_([q(*v) for v in c]) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
        return m
    n = lambda: np.zeros((H, W), np.uint8); see = Z > z - .085; o = put(n(), .0050) > 0; e = put(n(), 0.) > 0; b = put(n(), -.0062, .55, False) > 0; l = n()
    for i in range(6): y = .012 + .0125 * i; p0, p1 = q(-.038, y), q(.004 - .006 * (i % 2), y + .004); cv2.line(l, tuple(int(v * 16) for v in p0), tuple(int(v * 16) for v in p1), 1, max(1, round(.0032 * f)), cv2.LINE_8, 4)
    edge = n(); cv2.polylines(edge, [np.round(A_([q(*v) for v in ((.024, -.012), (.041, .028))]) * 16).astype(np.int32)], False, 1, max(1, round(.006 * f)), cv2.LINE_8, 4)
    for m, c in ((o, cols[0]), (e, cols[1]), (e & (l > 0) & (cols[1] == 14), 0), (e & (b | (edge > 0)) & (cols[2] != cols[1]), cols[2])): img[m & see] = burin.LIN[c]
def spread_hand(img, Z, cam, w, f, n, s=1.2, right=True, lights=(), dark=False, own=None, fore=None, pitch=6.6):
    """A4, A5: an open hand held up against somebody: don't! The jointed hand of hand.py, the fingers spread, at the wrist w. f: where its fingers point, n: where its palm looks (world). dark: it has no light, only one violet outline. own: where the body's own small hand is in the picture (a mask); it never stands before this one"""
    H, W = Z.shape; hp = HD.pose(w, f, n, shape=SPREAD, right=right, scale=s, thick=1.10, fore=fore, forelen=.05)
    M, T, F, K, Zh = burin.trace(HD._scene, HD._phase, W, H, cam.row(), hp, np.array(list(lights) or [light(0, (0, 0, 1), .0, 14)], float), 12., .16, .5 / cam.mm * 36 / W); on = M >= 0
    if not on.any(): return
    see = on & ((Zh < Z + .02) if own is None else ((Zh < Z + .02) | own)); b = max(1, round(W * .0011)); k = np.ones((2 * b + 1,) * 2, np.uint8); far = np.where(on, Zh, 0.).max(); rim = (cv2.dilate(on.astype(np.uint8), k) > 0) & ~on & ((Z > far - .02) if own is None else ((Z > far - .02) | own)); img[rim] = burin.LIN[0]
    if dark: img[see] = burin.LIN[0]; e = on & ~(cv2.erode(on.astype(np.uint8), k) > 0); d = np.where(on, Zh, 0.); g = np.abs(cv2.morphologyEx(np.where(on, Zh, far), cv2.MORPH_GRADIENT, k)) > .012; img[(e | (g & on)) & see] = burin.LIN[3]; return
    RA = np.zeros((8, 8), np.int64); NR = np.full(8, 2, np.int64)
    for q, reg in {HD.SKIN: [1, 14, 14, 15, 15], HD.NAIL: [1, 14, 15, 15], HD.CREASE: [0, 0, 1], HD.TOUCH: [14, 14, 15]}.items(): RA[q, :len(reg)] = reg; NR[q] = len(reg)
    im = burin.engrave(M, np.minimum(T, 1.), F, np.full(M.shape, -1, np.int8), RA, NR, np.ones(8, np.int64), pitch * W / 1920, .10, burin.LIN); img[see] = im[see]
def own_hand(M, Z, cam, p, side='handR'):
    """where the body's own hand is in the picture"""
    o, X = p[side]; (cx, cy), z = px(cam, o + X[1] * .08, M.shape[1], M.shape[0]); f = M.shape[1] * cam.mm / 36 / z; m = np.zeros(M.shape, bool); j, i = np.nonzero(M == MAT('apprentice') + SKIN); q = (np.hypot(i - cx, j - cy) < .17 * f) & (np.abs(Z[j, i] - np.linalg.norm(o + X[1] * .08 - cam.eye)) < .25); m[j[q], i[q]] = True; return m
def warm_hand(M, T, F, K, Z, cam, p, k, side='handR'):
    """A4: the open hand against the window: warm, three steps, one clean edge"""
    if k < .02: return
    o, X = p[side]; h = o + X[1] * .08; (cx, cy), z = px(cam, h, M.shape[1], M.shape[0]); f = M.shape[1] * cam.mm / 36 / z; j, i = np.nonzero(M == MAT('apprentice') + SKIN); q = (np.hypot(i - cx, j - cy) < .15 * f) & (np.abs(Z[j, i] - z) < .20); j, i = j[q], i[q]
    if not len(j): return
    c = K[j, i] != 15; T[j[c], i[c]] = np.clip(.62 + .5 * T[j[c], i[c]] + 1.4 * (i[c] - cx) / (.2 * f), .34, .97) * k; K[j[c], i[c]] = 14; m = np.zeros(M.shape, bool); m[j, i] = True; thin(M, T, K, Z, m, -max(.0075 * f, 1.5), 15, .97)
def white_inh(M, T, F, K, Z, cam):
    """the inhaler is white with its red band in any light"""
    q = np.isin(M, [B.AR + v for v in (AR.SHELL, AR.STEEL)]); T[q] = np.clip(T[q] * 1.5 + .52, .55, .97); K[q] = 10; q = M == B.AR + AR.BAND; T[q] = .97; firecut(M, T, F, K, Z, cam)
def A4(t, W, H):
    """by the collar; the pistol, a hand's breadth before her forehead; it goes off between the two of them"""
    tt = two(t); g, pu, fi = C('grabs'), C('pistol_up'), C('captain_fires'); a = sm(g - .20, g, tt); b = sm(pu - .24, pu, tt); jerk = .05 * math.exp(-max(tt - g, 0) * 6) * (tt >= g); on = tt >= fi; u = max(tt - fi, 0)
    ali = pose('alison', AP - E_ * (.06 * a) + (0, 0, .02 * a), frame(-E_), hips=(0, .02 * a, 0), chest=(3 * a, -4 + 5 * a - 100 * jerk, 4 * a), handr=(.34, .16, 1.02 + .08 * a), handl=(-.34, .16, 1.0 + .06 * a), curlr=.2, curll=.2, look=CP + (0, 0, 1.85), turnmax=50, head=(0, 0, -4 * a), act=dict(**HB, corner=.35 * (1 - a) + .12 * b, lid=1.02 - .14 * b, browin=1.5 * a * (1 - b), gaze=tuple(CP + (0, 0, 1.86))), gripr=.7, gripl=.7)
    col = ali['chest'] + ali['Cx'][2] * .165 + ali['Cx'][1] * .085; eyes = ali['H'] + ali['Hx'][1] * .10
    hd = sm(.12, .62, tt)                                                      # the right hand has just let the inhaler go; it sinks to the belt
    q = dict(footr=(.13, .10 + .1 * a, 0, 8, 0), footl=(-.14, -.22, 0, 20, 8 * a), hips=(0, .05 * a, -.02 * a), chest=(-12 * a + 14 * b, 6 + 5 * a, 0), handr=tuple((A_((.30, -.04, 1.02)) * hd + A_((.16, .40, 1.36)) * (1 - hd)) * (1 - b) + A_((.115, .285, 1.600)) * b + A_((.16, .06, 0)) * 4 * b * (1 - b) + A_((.02, -.06, .06)) * on * math.exp(-u * 8)), elbr=(1 - .8 * b, -.35 + .2 * b, -.35 - .65 * b), fr=tuple((A_((0, .3, -1)) * hd + A_((0, 1, .1)) * (1 - hd)) * (1 - b) + A_((-.10, 1, -.16)) * b), nr=(-1, 0, 0), curlr=.8, idxr=.45, fl=(.1, 1, .1), nl=(.3, -.2, -1), curll=.85 * a, tails=.4 + .3 * a, gripr=.5, gripl=.5)
    cap_ = pose('captain', CP, frame(E_), handl_w=(col - E_ * .125 + ali['Cx'][2] * .045) * a + (CP + R_ * -.30 + E_ * .30 + (0, 0, 1.25)) * (1 - a), look=eyes, turnmax=50, act=dict(lid=.92, browin=-2.2 * max(a, .4), knit=2.6 * max(a, .4), part=1.8 * a, jaw=2.5 * a, stretch=1.5 * a, kp=.80, amb=.10, gaze=tuple(eyes)), **q)
    go_ = 1 - math.exp(-tt * 2.6); an_ = .5 - .45 * tt; ip = CP + E_ * (.40 + .24 * go_) + R_ * (.34 + .02 * tt) + A_((0, 0, 1.36 + .60 * go_ + .014 * tt)); inh = B.thing(B.INH, ip, unit(E_ * math.cos(an_) - R_ * .55 + A_((0, 0, .35 * math.sin(an_)))), unit(A_((0, 0, 1.)) + E_ * .5 * math.sin(an_ * .9) + R_ * .2), 0, 1.7)
    rc = sm(pu + .04, pu + .40, tt); rc = rc * (1 + .10 * math.sin(math.pi * min(rc, 1.)) * (tt > pu + .2)); f_ = unit(-E_ + R_ * .30)      # the young one comes between: off the floor, half a step in, one open hand past her head at the pistol, the other on her shoulder to pull her away
    own = lambda v, A=frame(f_): tuple(A @ np.asarray(v, float)); dont = A_((.045, 1.03, 1.825)) + A_((0, 0, .012 * math.sin(tt * 9) * rc)); shl = ali['chest'] - ali['Cx'][0] * .175 + ali['Cx'][2] * .225 - ali['Cx'][1] * .095; w_ = crew5.WHO['apprentice']; long_ = w_['ua'], w_['fa']; w_['ua'], w_['fa'] = (v * (1 + .40 * rc) for v in long_)
    at_ = AP + E_ * (.74 - .30 * rc) - R_ * (.30 - .04 * rc) + A_((0, 0, .13 * rc)); r0 = at_ + A_((.24, .30, 1.15)) @ frame(f_); l0 = at_ + A_((-.24, .30, 1.15)) @ frame(f_)
    app = pose('apprentice', at_, frame(f_), handr_w=r0 * (1 - rc) + dont * rc, handl_w=l0 * (1 - rc) + shl * rc, fr=own(A_((-.9, 0, .3)) * (1 - rc) + A_((-.30, 0, 1)) * rc), nr=own(A_((0, .2, -1)) * (1 - rc) + A_((-.62, -.78, 0)) * rc), fl=own(A_((-.9, 0, .3)) * (1 - rc) + A_((-1, -.25, -.30)) * rc), nl=own(A_((0, -.2, -1)) * (1 - rc) + A_((-.2, .1, -1)) * rc), elbr=(.5, -.2, -.9), elbl=(-.7, -.3, -.6), curlr=.1 * (1 - rc) + 1.0 * rc, curll=.1 + .35 * rc, pelvis=(0, 10 * rc, 0), chest=(6 * rc, 4 + 22 * rc, 0), footr=(.12, -.30 * rc, .10 * rc, 8, 40 * rc), footl=(-.10, .10 * rc, .04 * rc, 10, 22 * rc), look=cap_['H'], act=dict(jaw=9 * rc, part=4 * rc, browin=5 * rc, wide=1.5 * rc, gaze=tuple(cap_['H'])), gripr=.5 * (1 - rc), gripl=.5 * (1 - rc)); w_['ua'], w_['fa'] = long_
    m, f = muzzle(cap_); c = CP * .52 + AP * .48 + E_ * .12; cam = Cam(c + R_ * 2.62 - E_ * .15 + A_((0, 0, 1.36)), c + A_((0, 0, 1.56)), 34); fp = m + f * (.045 + .10 * u) + A_((0, 0, .03 + .25 * u))
    L = [light(1, (.2, 5.6, 2.9), 1.0, 3, 3.2), light(1, tuple(CP + R_ * 1.5 - E_ * .9 + A_((0, 0, 2.7))), .9, -1, 1.5), light(1, tuple(AP + E_ * 1.5 + R_ * .5 + A_((0, 0, 2.6))), .75, 15, 1.2)] + ([firelight(fp, 1.7, 1.0)] if on else [])
    mine = []
    def over(img, Z, c):
        if rc > .55: q = math.radians(12 + 30 * (1 - min(rc, 1.))); y = math.radians(30.); spread_hand(img, Z, c, app['handR'][0] - c.f * .02, c.u * math.cos(q) - c.r * math.sin(q), -c.f * math.cos(y) - c.r * math.sin(y), 1.22, lights=[light(0, tuple(unit(-c.f * .62 - c.r * .42 + c.u * .66)), .98, 14)] + ([firelight(fp, 1.5, .8)] if on else []), own=mine[0] if mine else None, fore=c.r * .55 - c.u * .8)
        if on: fire(img, Z, c, fp, .075 + .20 * u, tt, seed=2, n=230, d=f, trail=.4)
    return B.shot(cam, [cap_, ali, app], tt, W, H, L=L, things=[B.grille(), inh, *([held(cap_, B.FLARE, 0, 1.25)] if b > .12 else []), *B.floaters(14 + tt)[3:5]], sky=B.outside(3.), over=over, extra=lambda M, T, F, K, Z, c: (mine.append(own_hand(M, Z, c, app)), white_inh(M, T, F, K, Z, c), warm_hand(M, T, F, K, Z, c, app, rc), warm_hand(M, T, F, K, Z, c, app, rc, 'handL'), dark_head(M, T, K, Z)), amb=.04, ramps={B.WALL: [0, 0, 1, 1, 2], B.DESK: [0, 0, 1, 2]}, rims=(rim(cam, (-.2, 1, .45), .95, 3, .35), rim(cam, (.1, 1, .5), .93, 9, .66)) + ((('at', fp, 1.4, .97, 15, .05),) if on else ()))
HB = dict(fall=.55, down=(0, -.75, .65), loose=.7)
def a5_cam(t):
    """150 degrees round them, on ones: from behind the captain's shoulder, past her heels, slow where she is a bridge and the ball stands over her face, to beyond her head"""
    a = math.radians(camline(t, (0, 10), (1.1, 34), (2.2, 68), (2.9, 85), (3.5, 94), (4.2, 103), (4.8, 121), (5.4, 150), (6.0, 160))); rad, h, z, mm, fw = camline(t, (0, (2.75, .40, 1.26, 30, .55)), (1.4, (3.0, .16, 1.12, 31, .62)), (3.4, (3.12, .08, 1.08, 31.5, .74)), (4.6, (2.95, -.12, 1.09, 31, .84)), (6.0, (2.6, -.30, 1.14, 30, .86)))
    c = CP + E_ * fw + A_((0, 0, z)); return Cam(c + (-E_ * math.cos(a) + R_ * math.sin(a)) * rad + A_((0, 0, h)), c, mm)
A5CAP = dict(footr=(.13, .46, 0, 6, 0), footl=(-.16, -.50, 0, 26, 26), kneer=(.12, 1, 0), hips=(0, .04, -.21), pelvis=(16, 12, 0), chest=(28, 18, 0), handr=(.10, .98, 1.27), elbr=(.6, -.2, -1), handl=(-.34, .42, 1.02), fr=(0, 1, -.10), nr=(-1, 0, 0), fl=(-.2, 1, .2), nl=(.7, .2, -.6), curlr=.8, idxr=.45, curll=.12)
def a5_ball(s, m):
    """where the ball of fire is: out of the muzzle, over her face at passes_over, on"""
    h = AP + E_ * .74 + A_((0, 0, 1.34)); d = unit(h - m); D = np.linalg.norm(h - m); return m + d * (.10 + (D - .10) * s / C('passes_over'))
def lock5(img, Z, cam, p, b0, t, n=17):
    """the one long lock: from her left temple straight up through the place where the ball goes. It gives way round it, and what is near it lights up"""
    h, w = img.shape[:2]; g = np.random.default_rng(11); X = p['Hx']; o = p['H'] + X[0] * -.074 + X[1] * -.018 + X[2] * .030; s = np.linspace(0, 1, 26)[:, None]
    for i in range(n):
        a, b, ph = g.normal(size=3), g.uniform(-1, 1), g.uniform(-.5, .5); L = g.uniform(.24, .43); d = unit(A_((0, 0, 1.)) + E_ * (.30 + .16 * b) + R_ * .10 * a[0]); q = o + X[2] * .020 * b + X[1] * .012 * a[1] + d * L * s + E_ * .030 * np.sin(4.2 * s + ph + t * .35) * s + R_ * .022 * np.sin(5.1 * s + 1.3 + ph * 2 + t * .3) * s
        D = 9 + 0 * s
        if b0 is not None: v = q - b0; D = np.linalg.norm(v, axis=1, keepdims=True); q = q + v / D * .050 * np.exp(-(D / .075) ** 2)
        P_ = [px(cam, k, w, h) for k in q]
        for k in range(len(q) - 1):
            (x0, y0), z0 = P_[k]; (x1, y1), z1 = P_[k + 1]
            if min(z0, z1) < .05 or not (0 <= x0 < w and 0 <= y0 < h) or Z[int(y0), int(x0)] < np.linalg.norm(q[k] - cam.eye) - .02: continue
            dd = D[k, 0]; reg = 10 if dd < .075 else 15 if dd < .12 else 14 if dd < .19 else 13; cv2.line(img, (int(x0 * 16), int(y0 * 16)), (int(x1 * 16), int(y1 * 16)), tuple(float(c) for c in burin.LIN[reg]), max(1, int(round((1 - .8 * s[k, 0]) * .0042 * w * cam.mm / 36 / z0 * 1.4))), cv2.LINE_8, 4)
@functools.lru_cache(2)
def _burst():
    """what the ball does to the wall behind us at runs_again: where, and its sparks"""
    r = C('runs_again') + 1 / 24; c = a5_cam(r); p = c.eye + c.f * 1.05 + c.r * .60 + c.u * .16; return r, p, Sparks(seed=3, n=190, t0=r, at=p, aim=-c.r * .9 + c.u * .1 + c.f * .25, cone=66, speed=(.6, 5.5), life=(.22, .80), g=(0, 0, 0), size=.0065)
def bend_light(M, T, F, K, Z, cam, b, soft=0., far=(.95, 1.45)):
    """A5: her whole upper contour, knee, thigh, belly, ribs, throat, as one unbroken line: F where the ball is near, then E, violet where only the window reaches (b None: all of it). soft 0..1: chest and thighs ruled in F and E by the ball that has gone behind her head. Nobody else is touched"""
    H, W = M.shape; mb = MAT('alison'); body = (M >= mb) & (M < mb + 28) & (M != mb + HAIR) & (M != mb + SCALP); jj, ii = np.nonzero(body)
    if len(jj) < 50: return
    n = max(int(round(W * .0033)), 2); j0, j1, i0, i1 = max(jj.min() - 3 * n, 0), min(jj.max() + 3 * n, H), max(ii.min() - 3 * n, 0), min(ii.max() + 3 * n, W); S = (slice(j0, j1), slice(i0, i1)); q = body[S]; z = Z[S].astype(np.float64); f = W * cam.mm / 36
    r = cam.f + ((np.arange(i0, i1) + .5 - W / 2) / f)[None, :, None] * cam.r + ((H / 2 - np.arange(j0, j1) - .5) / f)[:, None, None] * cam.u; r = r / np.linalg.norm(r, axis=2, keepdims=True); p = cam.eye + r * np.where(q, z, 9.)[..., None]; t, k = T[S], K[S]
    if b is not None: d = np.linalg.norm(p - b, axis=2)
    if b is not None and soft > .02:                                               # the soft light: from the ball, drawn a little towards us, so that it comes round her
        zs = cv2.GaussianBlur(np.where(q, z, 0.), (0, 0), n * .7) / np.maximum(cv2.GaussianBlur(q.astype(np.float64), (0, 0), n * .7), 1e-3); ps = cam.eye + r * zs[..., None]; N = np.cross(np.gradient(ps, axis=1), np.gradient(ps, axis=0)); N = N / (np.linalg.norm(N, axis=2, keepdims=True) + 1e-12); N = N * np.sign((N * -r).sum(2, keepdims=True)); l = np.asarray(b) + unit(cam.eye - b) * .62 + A_((0, 0, .25)) - ps; D = np.linalg.norm(l, axis=2); g = np.clip((N * l).sum(2) / D * 1.35 - .42, 0, 1) * 1.9 / (1 + (D / 1.15) ** 2) * soft; g = np.interp(g, [0, .10, .22, .75], [0, .45, .77, .905]); e = q & (g > .05) & (g > t); t[e] = g[e]; k[e] = np.where(g[e] > .84, 15, 14)
    zf = np.where(M[S] < 0, 1e9, z); line = np.zeros(q.shape, bool)
    for dx, dy in ((0, n), (-.72 * n, .72 * n), (.72 * n, .72 * n), (-.95 * n, .35 * n)):
        dx, dy = int(round(dx)), int(round(dy)); a = np.zeros_like(zf); o = np.zeros_like(q); x0, x1 = max(-dx, 0), q.shape[1] - max(dx, 0); a[dy:, x0:x1] = zf[:zf.shape[0] - dy, x0 + dx:x1 + dx]; o[dy:, x0:x1] = q[:q.shape[0] - dy, x0 + dx:x1 + dx]; line |= q & ~o & (a > z + .05)
    c_, lab, st, _ = cv2.connectedComponentsWithStats((q & (k >= 14) & (t > .3)).astype(np.uint8)); small = np.flatnonzero(st[:, 4] < (W * .0045) ** 2)      # no crumbs of light under the arms
    if len(small): w_ = np.isin(lab, small[small > 0]); t[w_] = 0.; k[w_] = -1
    t[line] = .97; k[line] = 3 if b is None else np.where(d[line] < far[0], 15, np.where(d[line] < far[1], 14, 3))
A5APP = dict(at=(2.42, .74, .53), f=(-1., -.50, 0.), up=(.34, .10, 1.), hand=(1.89, .73, 1.85), left=(1.98, .40, 1.56), until=4.7)
def thrown():
    """A5: the young one, off the floor behind her, thrown back: hips first, arms and legs still towards her, the open hand still up. They do not move"""
    q = A5APP; A = frame(unit(A_(q['f'])), q['up']); w_ = crew5.WHO['apprentice']; long_ = w_['ua'], w_['fa']; w_['ua'], w_['fa'] = (v * 1.12 for v in long_); own = lambda v: tuple(A @ np.asarray(v, float))
    p = pose('apprentice', q['at'], A, handr_w=A_(q['hand']), handl_w=A_(q['left']), fr=own((-.30, 0, 1)), nr=own((-.75, -.65, 0)), fl=own((-.8, -.2, .55)), nl=own((-.5, -.6, -.3)), elbr=(.6, -.2, -.8), elbl=(-.7, -.2, -.7), curlr=1., curll=1., hips=(0, 0, -.02), pelvis=(0, 4, 0), chest=(6, 10, 0), head=(0, 2, 0), footr=(.10, -.50, .64, 4, 74), footl=(-.13, -.47, .67, 8, 74), kneer=(.06, 1, -.25), kneel=(-.16, 1, -.10), look=AP + (0, 0, 1.3), turnmax=60, act=dict(jaw=9., part=4., browin=5., wide=1.5, kp=.7, amb=.1, gaze=tuple(AP + A_((0, 0, 1.3)))), gripr=0., gripl=0.); w_['ua'], w_['fa'] = long_; return p
def in_the_dark(M, T, F, K, Z, cam, b):
    """A5: the young one behind her: black, one thin violet outline; E on the cuffs and along the edge of the face that looks at the ball"""
    mb = MAT('apprentice'); body = (M >= mb) & (M < mb + 28); face = (M >= 216) & (M < 240); cuff = M == mb + CUFF; al = body | face
    if not al.any(): return
    lit, lf = T[cuff].copy(), T[face].copy(); top = max(np.percentile(lf, 94), .03) if face.any() else 1.; hair = M == mb + HAIR; M[M == mb + MAG] = mb + BOOT; T[al & ~hair] = 0.; T[hair] = np.minimum(T[hair], .8); K[al] = -1; n = M.shape[1] * .0015; o = al & ~hair & ~face
    thin(M, T, K, Z, o, n, 3, .97); thin(M, T, K, Z, o, -n, 3, .97); T[face] = np.clip(lf / top * 1.15 - .22, 0, .96); K[face] = 14; T[cuff] = np.clip(.60 + .4 * lit, 0, .92); K[cuff] = 14
def dark_head(M, T, K, Z, cold=1., warm=0., part=False):
    """the captain's black hair before a black wall (A2, A4, A5): a thin violet edge along the back of the skull, or the ear hangs in the air; from behind, in the first second of A5, a warm one on the side of the ball too. cold, warm 0..1: how wide. part: without the parting, which is a row of dots from behind"""
    n = M.shape[1] * .0016; q = (M >= 240) & (M < 264); c = MAT('captain') + JACKET
    if not q.any(): return
    if part: k = int(M.shape[1] * .0018) * 2 + 1; h = q & (cv2.morphologyEx((M == 248).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)) > 0); M[h] = 248; T[h] *= 1 - warm
    if n * warm >= .5: thin(M, T, K, Z, q, -n * warm, 14, .97, .3, c)
    if n * cold >= .5: thin(M, T, K, Z, q, n * cold, 3, .97, .9, c)
def collar(M, T, K, Z, cam, p, b):
    """A5: her stand-up collar seen from its open end: black inside, only the upper rim takes the light of the ball, F on its side, then E, violet on the far side (lit inside it was a big dish round her neck). The numbers are person()'s collar in crew5"""
    H, W = M.shape; mb = MAT('alison'); j, i = np.nonzero((M == mb + JACKET) | (M == mb + SKIN) | (M == mb + TRIM)); neck = M[j, i] == mb + SKIN; cloth = M[j, i] == mb + JACKET
    if len(j) < 50: return
    f = W * cam.mm / 36; r = cam.f + ((i + .5 - W / 2) / f)[:, None] * cam.r + ((H / 2 - j - .5) / f)[:, None] * cam.u; w = cam.eye + r / np.linalg.norm(r, axis=1, keepdims=True) * Z[j, i][:, None]; q = (w - p['chest']) @ p['Cx'].T / p['s']; X, Y, h = q[:, 0], q[:, 1], q[:, 2] - .150
    c = np.hypot(X, Y + .012) - .066 - .45 * np.maximum(h, 0); top = .13 - .02 * np.cos(np.arctan2(X, Y)); e = (h > top - .0035) & (h < top + .008) & (np.abs(c) < .014) & (c > -.0025) & cloth; u = (h > -.09) & (h < .23) & (c < -.0025) & ~e; v = u & neck & (h > top); T[j[v], i[v]] = np.minimum(T[j[v], i[v]], .45); d = u & ~v; T[j[d], i[d]] = 0.; K[j[d], i[d]] = -1; T[j[e], i[e]] = .97; K[j[e], i[e]] = 3
    if b is not None and e.any(): l = np.linalg.norm(w[e] - b, axis=1); l = (l - l.min()) / max(np.ptp(l), .12); K[j[e], i[e]] = np.where(l < .5, 15, np.where(l < .82, 14, 3))
def barrel(M, T, K, Z, cam, m, a):
    """A5: the captain's pistol once it stands before the black wall: an edge along the barrel, or its orange mouth floats free. m: the muzzle in the world; a 0..1: how wide"""
    H, W = M.shape; (x, y), z = px(cam, m, W, H); n = W * .0013 * a; r = int(W * .055); q = np.zeros(M.shape, bool); S = (slice(max(int(y) - r, 0), max(int(y) + r, 0)), slice(max(int(x) - r, 0), max(int(x) + r, 0))); q[S] = (M[S] == B.STEELM) & (np.abs(Z[S] - z) < .4)
    if n >= .5 and q.any(): thin(M, T, K, Z, q, -n, 3, .97, -.9); thin(M, T, K, Z, q, n, 9, .97, .9)
def A5(t, W, H):
    r = C('runs_again'); s = min(t, r); run = max(t - r, 0); cam = a5_cam(t); br = .012 * math.sin(s * .9); rb, bp, SP = _burst(); v = sm(.02, .46, run); kick = math.exp(-run * 6) * (run > 0); on = run <= 0
    cap_ = pz('captain', CP, frame(E_), STAND, A5CAP, look=AP + E_ * .5 + (0, 0, 1.05 + .3 * v), turnmax=60, tails=.8 + br + .2 * kick, gripr=.5, gripl=.5, handr=(.10, .98 - .10 * (v + kick), 1.27 + .10 * v + .10 * kick), act=dict(lid=.95, browin=-1.6, knit=2.2, part=1.5, jaw=2., kp=.62, amb=.10, gaze=tuple(AP + E_ * .5 + (0, 0, 1.1)))); m, f = muzzle(cap_); b0 = a5_ball(s, m)
    face = dict(fall=.72, down=(.10, .42, .72), loose=1.15 + .3 * v, lid=.80, gaze=tuple(b0 if on else cap_['H'])); k = .94 + .06 * min(s / 3.4, 1); ali = fight_her(k, act=face)
    if not on: h0 = ali['handL'][0]; o, X = cap_['handR']; ali = fight_her(k - .50 * v, act=face, pelvis=(0, -46 + 26 * v, 26 * v), chest=(-5 + 10 * v, -68 + 40 * v, 30 * v), handl_w=h0 * (1 - v) + (o - X[1] * .10 - X[2] * .02) * v)
    fl = math.exp(-max(run - 1 / 24, 0) * 9) * (t >= rb - 1e-6); mine = []
    L = [light(1, (.2, 5.6, 2.9), 1.0, 3, 3.2)] + ([firelight(b0, 1.5, 1.25)] if on else []) + ([light(1, tuple(bp + A_((.25, 0, .1))), 2.6 * fl, 15, 2.2)] if fl > .03 else []) + ([firelight(b0 + f * .34, 1.5, 1.4)] if not on and t < rb - 1e-6 else [])
    def over(img, Z, c):
        if t < A5APP['until']:
            a_ = thrown(); hl, hr = a_['handL'][0], a_['handR'][0]; w_ = lambda h, d, z: unit(CP * .35 + AP * .65 + A_((0, 0, z)) - h + A_(d)); nr, nl = w_(hr, (0, -.15, 0), 1.45), w_(hl, (0, -.55, 0), 1.35)
            spread_hand(img, Z, c, hl, unit(A_((.10, -.30, 1.))), nl, 1.10, right=False, dark=True, own=mine[1] if mine else None, fore=A_((.6, .3, -.8)))
            spread_hand(img, Z, c, hr, unit(A_((.05, .16, 1.))), nr, 1.26, lights=[light(0, tuple(unit(A_((-.62, -.30, .84)))), .60, 14)] + ([firelight(b0, .30, 1.6)] if on else []), own=mine[0] if mine else None, fore=A_((.7, .1, -.8)))
        if on: lock5(img, Z, c, ali, b0, s); fire(img, Z, c, b0, .068, s * .8, d=f)
        elif t < rb - 1e-6: q = b0 + f * .34; glow(img, Z, c, [b0 - f * .3, q], [.012, .055], 14, 15); fire(img, Z, c, q, .075, 5, d=f, trail=3.)
        else:
            if run < .20: fire(img, Z * 0 + 99, c, bp, .30 * (1 - 2.6 * run), 1., seed=7, n=260)
            SP.draw(img, Z, c, t, cuts=(.22, 9.))
    keep = [f_ for i, f_ in enumerate(B.floaters(16. + run * 7)) if i in (0, 1, 2, 5, 6) and not (i == 2 and t > 1.7)]; hot = (('at', b0, 1.55, .97, 15, .10),) if on else (('at', bp, 1.7, .97 * fl, 15, -.1),) if fl > .5 else ()
    app = [thrown()] if t < A5APP['until'] else []
    return B.shot(cam, [cap_, ali, *app], t, W, H, L=L, things=[held(cap_, B.FLARE, 0, 1.25), B.grille(), *keep], sky=B.outside(3. + run * .8), over=over, extra=lambda M, T, F, K, Z, c: (mine.extend([own_hand(M, Z, c, app[0]), own_hand(M, Z, c, app[0], 'handL')] if app else []), firecut(M, T, F, K, Z, c), in_the_dark(M, T, F, K, Z, c, b0), bend_light(M, T, F, K, Z, c, b0 if on else b0 + f * .34 if t < rb - 1e-6 else bp if fl > .3 else None, .95 * sm(3.2, 4.3, t) * (1. if t < rb - 1e-6 else fl)), collar(M, T, K, Z, c, ali, b0 if on else b0 + f * .34 if t < rb - 1e-6 else bp if fl > .3 else None), dark_head(M, T, K, Z, 1 - .25 * sm(.95, 1.5, t), 1 - sm(.95, 1.5, t), t < 2.4), barrel(M, T, K, Z, c, m, sm(4.7, 5.1, t))), amb=.03, ramps={B.WALL: [0, 0, 1, 1, 2], B.FLOOR: [0, 0, 1, 2, 14, 15], B.FRAME: [0, 0, 0, 1], B.DESK: [0, 0, 1, 2]}, rims=(rim(cam, (-.2, 1, .45), .95, 3, .35 - .25 * v), rim(cam, (.1, 1, .5), .93, 9, .66 - .22 * v)) + hot)
# ------------------------------------------------------------------ A6, A7: the arm
import hand as HD
SLEEVE, RINGM, HANDM, CAPH = 1, 2, 3, 8                                          # hers 3..7, the captain's 8..12; things 13..
AR6 = {17: [0, 1, 2, 3], SLEEVE: [0, 0, 1, 2], RINGM: [0, 1, 8, 9, 10], **{HANDM + k: v for k, v in HD.COLD.items()}, **{CAPH + k: v for k, v in HD.COLD.items()}, 13: B.RAMPS[B.STEELM], 14: B.RAMPS[B.CHAIRM], 15: [0, 14, 14, 15], 16: [0, 0, 1, 2], HANDM + HD.SKIN: [1, 2, 3, 9, 10], HANDM + HD.NAIL: [0, 0, 1], CAPH + HD.SKIN: [0, 1, 2, 3, 9]}
XS = [.112 - .0262 * i for i in range(11)]                                      # the rings, from the wrist to the elbow; the hand passes the 2nd, 4th, 6th, 8th, 10th at ring1 .. ring5
@njit(fastmath=True)
def armscene(x, y, z, P):
    """P: 0 how many rings; 1..: each ring's x, y, z, axis (3), turned, bright (8 numbers); then the arm: elbow, corner, wrist (9), then hers (HD.N), the captain's (HD.N), then the pistol (13)"""
    d = 1e9; m = SLEEVE; n = int(P[0]); o = 1 + 8 * n
    for k in range(2):
        a = o + 3 * k; r0, r1 = (.046, .040) if k == 0 else (.040, .033); q = cap(x, y, z, P[a], P[a + 1], P[a + 2], P[a + 3], P[a + 4], P[a + 5], r0, r1) + .0012 * math.sin(x * 300)
        if q < d: d = q
    for i in range(n):
        a = 1 + 8 * i; X, Y, Z = x - P[a], y - P[a + 1], z - P[a + 2]; h = X * P[a + 3] + Y * P[a + 4] + Z * P[a + 5]; q = math.sqrt(X * X + Y * Y + Z * Z) - .066
        if q < d:
            if q > .02: d = q
            else:
                X -= h * P[a + 3]; Y -= h * P[a + 4]; Z -= h * P[a + 5]; r = math.sqrt(X * X + Y * Y + Z * Z); an = math.atan2(Z, Y) + P[a + 6]; w = 6.2832 / 16; e = (an - w * math.floor(an / w + .5)) * r; A_1, B_1 = max(abs(r - .0495) - .0022, 0.), max(abs(h) - .0062, 0.); q = math.sqrt(A_1 * A_1 + B_1 * B_1) - .0030; q = max(q, -max(max(abs(e) - .0016, .0525 - r), abs(h) - .0062))
                if q < d: d = q * .9; m = RINGM
    o += 9; q, mm = HD.hand(x, y, z, P[o:o + HD.N])
    if q < d: d = q; m = HANDM + mm
    q, mm = HD.hand(x, y, z, P[o + HD.N:o + 2 * HD.N])
    if q < d: d = q; m = CAPH + mm
    a = o; hx, hy, hz = P[a] - x, P[a + 1] - y, P[a + 2] - z; q = ln(hx, hy, hz) - .40                              # the cuff of her jacket: round the arm that leads out of the picture
    if q < d:
        if q > .02: d = q
        else:
            fx, fy, fz = P[a + 16] * P[a + 3] + P[a + 17] * P[a + 6] + P[a + 18] * P[a + 9], P[a + 16] * P[a + 4] + P[a + 17] * P[a + 7] + P[a + 18] * P[a + 10], P[a + 16] * P[a + 5] + P[a + 17] * P[a + 8] + P[a + 18] * P[a + 11]; s = -(hx * fx + hy * fy + hz * fz); k_ = math.sqrt(max(hx * hx + hy * hy + hz * hz - s * s, 0.)); q = max(abs(k_ - .040 - .06 * (s - .07) - .0018 * math.sin(s * 190)) - .004, .070 - s) * .8; q = min(q, math.hypot(k_ - .0425, s - .072) - .0052)
            if q < d: d = q; m = 16
    o += 2 * HD.N; X, Y, Z = AR.loc(x, y, z, P, o); q, mm = B._flare(X, Y, Z); q *= P[o + 12]
    if q < d: d = q; m = 13 if mm == B.STEELM else 14 if mm == B.CHAIRM else 15
    return min(d, 2.) * .9, m
@njit(fastmath=True)
def armphase(x, y, z, nx, ny, nz, m, P):
    n = int(P[0])
    if m == RINGM: return math.atan2(z, y) * 26 + x * 40
    o = 1 + 8 * n + 9
    if HANDM <= m < CAPH: return HD.hand_phase(x, y, z, nx, ny, nz, m - HANDM, P[o:o + HD.N])
    if CAPH <= m < 13: return HD.hand_phase(x, y, z, nx, ny, nz, m - CAPH, P[o + HD.N:o + 2 * HD.N])
    return x * 420 + z * 60 if m == SLEEVE else z * 420 + x * 90
def windowlight(M, T, F, K, Z, cam, lit=1.):
    """behind the arm: the long window, far off, violet; a bar of its frame; black under it"""
    H, W = M.shape; b = M < 0; j, i = np.nonzero(b); x, y = i / W, j / W; u = x + .16 * (y - .2); t = np.clip(.98 - 1.1 * np.abs(u - .60) ** 1.4 - .55 * np.clip(np.sin(u * 9 + y * 5 + .6), 0, 1) ** 6, .30, 1) * lit; edge = (y > .405 + .02 * x) | (np.abs(u - .22) < .021) | (y < .030 + .01 * x); t[edge] = 0; M[j, i] = 17; T[j, i] = t; F[j, i] = y * 260 + x * 14; K[j, i] = -1
def armshot(cam, P, L, W, H, over=None, extra=None, amb=.05, bg=None):
    ss = 2; w, h = W * ss, H * ss; M, T, F, K, Z = burin.trace(armscene, armphase, w, h, cam.row(), P, np.array(L, float), 4., amb, .5 / cam.mm * 36 / w)
    n = int(P[0]); RA = np.zeros((32, 8), np.int64); NR = np.full(32, 2, np.int64); OW = np.zeros(32, np.int64)
    for m, r in AR6.items(): RA[m, :len(r)] = r; NR[m] = len(r)
    OW[[SLEEVE] + list(range(HANDM, 13)) + [14, 15, 16, 17]] = 1
    if bg is None: windowlight(M, T, F, K, Z, cam)
    if extra: extra(M, T, F, K, Z, cam)
    img = burin.engrave(M, T, F, K, RA, NR, OW, 6.6 * ss * W / 1920, .10, burin.LIN)
    if bg is not None: img[M < 0] = burin.LIN[bg]
    if over: over(img, Z, cam)
    return burin.down(img, ss)
def armP(rings, el, co, wr, hers, caps, gun): return np.concatenate([[len(rings)], np.ravel(rings), el, co, wr, hers, caps, gun])
L6 = [light(1, (-.30, -.42, .55), 3.0, -1, .60), light(1, (.50, -.16, .30), 1.5, 15, .32), light(1, (.1, -.4, -.5), .6, 3, .5)]
ONRINGS = (68.3, 1., 41.3, -6., 3.5)                                              # her thumb laid on the rings (outer radius .0547): every bone .5 to 2 mm above them; it went through them, 20 mm deep
def her_grip(x, roll=0., r=.0545, open_=0., y=.0): n = A_((0, math.cos(roll), math.sin(roll))); return HD.pose(**HD.on_bar(A_((x, y, 0.)), A_((1., 0, 0)), n, r=r, right=False, open_=open_, thumb=ONRINGS), fore=(-.15, -.55, -.85), forelen=.24)
def inked(M, T, Z):
    """A6, A7: her white hand on white rings: a black line round it wherever a ring is behind it"""
    n = int(M.shape[1] * .0014) * 2 + 1; z = cv2.erode(np.where((M >= HANDM) & (M < CAPH), Z, 9.).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))); T[(M == RINGM) & (z < 8) & (Z > z - .002)] = 0.
def cap_hand(at, f=(1, -.05, 0), up=(0, 0, 1)): kw = HD.on_bar(A_(at, float), unit(up), unit((0, 1, .05)), r=.017, right=True); return HD.pose(**kw, thick=1.08, fore=tuple(unit(up) * .1 - unit(f)), forelen=.10)
def A6(t, W, H):
    tt = two(t); cs = [C('ring%d' % i) for i in range(1, 6)]; h = C('holds_arm'); x = keys(tt, (-.1, .175), (.32, .150), *[(c + .10, XS[2 * i + 1] - .040) for i, c in enumerate(cs)], (h, -.215)); tch = sm(.0, .35, tt); R0 = []
    for i, q in enumerate(XS): ti = cs[i // 2] + (.06 if i % 2 == 0 else .0) if i < 10 else h - .15; s = tt - ti; an = 5.2 * (1 - math.exp(-s * 1.7)) if s > 0 else 0.; R0.append((q, 0, 0, 1, 0, 0, an + i * .37, 0))
    P = armP(R0, (-.30, 0, .0), (-.03, 0, 0), (.16, 0, 0), her_grip(x, roll=-.25, open_=.6 * (1 - tch) + .05), cap_hand((.262, .0, -.012)), AR.put((.262, 0, -.012), (1, 0, 0), (0, 0, 1), 1.12))
    cam = Cam((-.02, -.92, .13), (-.02, 0, .012), 60 - 2 * tt); L = L6
    def extra(M, T, F, K, Z, c):
        r = burin.rays(c, M.shape[1], M.shape[0]); X = c.eye[0] + r[..., 0] * Z
        for i, q in enumerate(XS):
            ti = cs[i // 2] if i < 10 else h - .15; s = tt - ti; a = math.exp(-s * 3.2) if s >= 0 else 0.
            if a > .03: k = (M == RINGM) & (np.abs(X - q) < .0125); T[k] = np.minimum(T[k] * (1 + 1.4 * a) + .42 * a, .999)
        inked(M, T, Z)
    return armshot(cam, P, L, W, H, extra=extra)
def a7_rings(s):
    """s seconds after the break: like a spring let go"""
    g = np.random.default_rng(8); o = []; n = 24
    for i in range(n):
        x0 = XS[i % 11] if i < 11 else XS[i % 11] * .8 + .01; v = A_((g.uniform(-.5, 1.1), g.uniform(-1.5, .5), g.uniform(-.55, .95))) * g.uniform(.5, 1.25); k = g.uniform(.8, 1.7); ax = unit(g.normal(size=3)); w = g.uniform(6, 15); q = 1 - math.exp(-s * k * 2.2); p = A_((x0, 0, 0)) + v * q / k * .62; a = turn(ax, math.degrees(w * (1 - math.exp(-s * 1.1)))) @ A_((1., 0, 0)); o.append((*p, *a, s * w, 0))
    return o
def oval_(im, c, a, b, an, th, col=0):
    """a ring as an ellipse, seen aslant: shares of the picture's width"""
    w = im.shape[1]; cv2.ellipse(im, (int(c[0] * w), int(c[1] * w)), (int(a * w), int(b * w)), an, 0, 360, tuple(float(q) for q in burin.LIN[col]), max(1, int(th * w)), cv2.LINE_8)
def impact(W, H):
    """the break itself: her hand and the forearm with a corner in it, one black shape on bone; six rings just leaving"""
    bend = math.radians(-70); co = A_((.012, 0, .030)); e1 = unit((1, 0, .16)); el = co - e1 * .25; d = A_((math.cos(bend) * e1[0] - math.sin(bend) * e1[2], 0, math.sin(bend) * e1[0] + math.cos(bend) * e1[2])); wr = co + d * .175
    ho = co - e1 * .155; n = A_((0, math.cos(-.25), math.sin(-.25))); hers = HD.pose(**HD.on_bar(ho, e1, n, r=.041, right=False, open_=0.), fore=(-.35, -.35, -.85), forelen=.24); kw = HD.on_bar(wr + d * .085, unit((-d[2], 0, d[0])), unit((0, 1, .05)), r=.030, right=True, open_=.75); caps = HD.pose(**kw, thick=1.12, fore=tuple(-d), forelen=.10)
    P = armP([], el - e1 * .30, co, wr, hers, caps, AR.put((9, 9, 9), (1, 0, 0), (0, 0, 1), .01)); cam = Cam((.012, -.92, -.030), (.012, 0, -.054), 47)
    def extra(M, T, F, K, Z, c): M[M >= 0] = SLEEVE; T[:] = 0.
    def over(img, Z, c):
        w, h = img.shape[1], img.shape[0]; q = [px(c, co + A_(v), w, h)[0] for v in ((-.036, 0, .010), (.050, 0, .036), (.036, 0, -.042))]; cv2.fillPoly(img, [np.round(A_(q) * 16).astype(np.int32)], tuple(float(v) for v in burin.LIN[0]), cv2.LINE_8, 4)      # the corner is a corner
        for c_, a, b, an in (((.560, .062), .040, .015, -28), ((.665, .125), .042, .024, 24), ((.735, .235), .041, .013, 66), ((.705, .365), .042, .028, -14), ((.450, .050), .039, .011, 8), ((.840, .160), .043, .030, -48)): oval_(img, c_, a, b, an, .0115)
    return armshot(cam, P, L6, W, H, extra=extra, bg=9, over=over)
def A7(t, W, H):
    """it holds, it bends, it breaks: two frames of a black arm with a corner in it, on bone; then black again, and the rings go everywhere"""
    tt = two(t); b = C('break'); s = tt - b; k = sm(b - .22, b - .04, tt)
    if 0 <= s < .12: return impact(W, H)
    go = sm(.0, .30, s - .10); an = math.radians(-9 * k if s < 0 else 78 - 12 * go); co = A_((-.03, 0, .014 * k if s < 0 else .055)); wr = co + A_((math.cos(an), 0, -math.sin(an))) * .19; el = A_((-.30, 0, -.02 * k)); out = A_((.02, .55, -.35)) * go * go; el, co, wr = el + out, co + out, wr + out; d = unit(wr - co)
    if s >= 0: el = co + (el - co) * 3.2                                       # the upper arm goes on out of the picture, to a body: cut off at the elbow it was a loose tube
    if s < 0: e1 = unit(co - el); R0 = [(*(co + (d if q > -.03 else e1) * (q + .03)), *(d if q > -.03 else e1), 5.2 + i * .37, 0) for i, q in enumerate(XS)]
    else: R0 = a7_rings(s + .03)
    P = armP(R0, el, co, wr, her_grip(-.215 + .02 * go, roll=-.25, open_=.7 * go, y=-.25 * go), cap_hand(wr + d * .10 + A_((d[2], 0, -d[0])) * .012, f=unit(d + A_((0, -.07, 0))), up=unit(A_((d[2], 0, -d[0])) * -1)), AR.put(wr + d * .10 + A_((.25, -.1, -.2)) * go * 2, d, unit(A_((-d[2], .3 * go, d[0]))), 1.12)); cam = Cam((-.02, -.92, .13), (-.02, 0, .012 - .045 * (s >= 0)), 55 - 15 * (s >= 0) - 4 * sm(.1, .6, s))
    def extra(M, T, F, K, Z, c):                                              # the broken arm sinks away in the dark: it keeps its outline
        if s >= 0: k_ = np.full(M.shape, -5, K.dtype); thin(M, T, k_, Z, (M == SLEEVE) | ((M >= CAPH) & (M < 13)), W * .0044, 9, .75, .9); e_ = k_ == 9; M[e_] = RINGM; K[e_] = -1; T[e_] = np.broadcast_to(np.select([(x_ := np.arange(M.shape[1]) / M.shape[1]) > .21, x_ > .13, x_ > .05], [.75, .5, .25], 0.), M.shape)[e_]      # towards the body its light dies away
        inked(M, T, Z)
    return armshot(cam, P, L6, W, H, extra=extra)
# ------------------------------------------------------------------ A8: into the wall
@functools.lru_cache(1)
def _way():
    """her way from the captain's chest over the young one's head into the wall, by length"""
    a, d = CP + E_ * .30 + A_((0, 0, 1.18)), B.VAT + B.VN * .10; b, c = a + A_((.45, .05, 1.30)), d + B.VN * 1.15; u = np.linspace(0, 1, 160)[:, None]; p = (1 - u) ** 3 * a + 3 * u * (1 - u) ** 2 * b + 3 * u * u * (1 - u) * c + u ** 3 * d; p = np.concatenate([p, d - B.VN * np.linspace(.03, 3., 60)[:, None]]); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; return p, l, l[159]
def way(q): p, l, _ = _way(); return A_([np.interp(q, l, p[:, i]) for i in range(3)])
def comet(img, Z, cam, q, tip, u, t, k, n=110):
    """her hair on the way into the wall: a red tail along the way she has come, longer than she is. q: how far her head's place is along the way, tip: that place, k 0..1: how much of it is out yet"""
    h, w = img.shape[:2]; g = np.random.default_rng(21); p0, l, _ = _way(); s = np.linspace(0, 1, 22); up = unit(A_((0, 0, 1.)) - u * u[2]); sd = np.cross(u, up); a0 = unit(p0[1] - p0[0]); f = w * cam.mm / 36; back = lambda d: way(d) if d >= 0 else p0[0] + a0 * d; base = back(q)
    for i in range(n):
        L = (g.uniform(.75, 1.45) if i % 4 else g.uniform(1.4, 1.95)) * k; a, b, c, ph, r0 = g.normal() * .5, g.normal() * .5, g.uniform(0, 6.28), g.uniform(-.6, .6), g.normal(size=3) * .045; blk = i % 7 == 3; P_ = []
        for v in s: d = L * v; w_ = math.sin(math.pi * min(v * .62 + .06, 1)) ; P_.append(tip + r0 * (1 - .5 * v) + back(q - d) - base + up * (.16 * w_ + .16 * a * w_ + .030 * v * math.sin(7 * v + c - 7 * t)) + sd * (.13 * b * w_ + .025 * v * math.sin(6 * v + c * 2 - 6 * t)))
        P_ = A_(P_); v_ = P_ - cam.eye; z = v_ @ cam.f; x, y = w / 2 + f * (v_ @ cam.r) / z, h / 2 - f * (v_ @ cam.u) / z; D = np.linalg.norm(v_, axis=1); th = np.interp(s, [0, .25, .7, 1], [.016, .021, .013, .002]) * (.55 if blk else 1.) * f / z
        for j in range(len(s) - 1):
            xi, yi = int(x[j]), int(y[j])
            if not (0 <= xi < w and 0 <= yi < h) or Z[yi, xi] < D[j] - .10: continue
            e = A_((x[j + 1] - x[j], y[j + 1] - y[j])); m_ = np.linalg.norm(e) + 1e-6; nn = A_((-e[1], e[0])) / m_; q_ = np.array([(x[j], y[j]) + nn * th[j], (x[j + 1], y[j + 1]) + nn * th[j + 1], (x[j + 1], y[j + 1]) - nn * th[j + 1], (x[j], y[j]) - nn * th[j]]); cv2.fillConvexPoly(img, np.round(q_ * 16).astype(np.int32), tuple(float(c_) for c_ in burin.LIN[0 if blk else 13]), cv2.LINE_8, 4)
def thin(M, T, K, Z, q, n, reg=14, power=.97, up=.4, mat=None):
    """a clean thin edge on dark bodies: every pixel of q that has something farther back n pixels to its left (n < 0: to its right) and a little above (up < 0: below). One unbroken line, however the cloth is folded (edge_light on trousers comes out as beads). mat: give those pixels another material (hair and the faces keep their own colours otherwise)"""
    n = int(round(n)) or 1; m = int(round(abs(n) * up)); h, w = Z.shape; a = Z.copy(); r_ = (slice(m, None), slice(0, h - m)) if m >= 0 else (slice(0, h + m), slice(-m, None)); c_ = (slice(n, None), slice(0, w - n)) if n > 0 else (slice(0, w + n), slice(-n, None)); a[r_[0], c_[0]] = Z[r_[1], c_[1]]
    e = q & (a > Z + .05); T[e] = power; K[e] = reg
    if mat is not None: M[e] = mat
def only(M, who):
    """the picture of one person, for a light that is only hers"""
    b, h = MAT(who), ACT.get(who, -99); return np.where(((M >= b) & (M < b + MP)) | ((M >= h) & (M < h + 16)), M, 0).astype(M.dtype)
def A8(t, W, H):
    tt = two(t); go, inn, home = C('grille_off'), C('into_vent'), C('grille_home'); fc = dict(kp=.80, amb=.10); k = sm(-.1, .55, tt); fin = left('captain', tt); cam = wide()
    ps = [left('engineer', tt), pz('captain', CP, slerp(frame(E_), fin['A'], k), blend({**STAND, 'hips': (0, .02, -.10), 'chest': (0, 4, 0), 'handr': (.36, .36, 1.2), 'handl': (-.2, .4, 1.2), 'tails': .7}, {**STAND, **KNEEL, 'handr': (.36, .38, 1.06), 'elbr': (1, -.3, -.2), 'handl': (.14, .34, 1.12), 'chest': (0, 30, 6), 'tails': .15}, k), dict(broken=1., rings=0, look=B.VAT * sm(1.0, 1.5, tt) + (CP + (.35, .10, .6)) * (1 - sm(1.0, 1.5, tt)), turnmax=60, gripr=.4, gripl=.4, act=dict(browin=3., browout=1., part=3., jaw=4., **fc))), left('steward', tt, look=CP + (0, 0, 1.1), act=dict(**fc)), left('apprentice', tt, act=dict(jaw=7., part=3., browin=3., wide=1., **fc))]
    D = _way()[2]; x = min(max((tt - .02) / (inn + .14 - .02), 0), 1.5); q = D * (x - .035 * (1 - math.exp(-x * 14))); p, h = way(q), way(q + 1.25); u = unit(h - p); fw = unit(A_((-.15, 0, -1.)) - u * (u @ A_((-.15, 0, -1.)))); kn = sm(.02, .26, tt); fo = sm(inn - .95, inn - .45, tt); roll = 14 * math.sin(tt * 2.2)
    her = pose('alison', p, frame(fw, u) @ np.eye(3), hips=(0, -.12 * (1 - kn), -.42 * (1 - kn)), chest=(roll, 14 * (1 - kn) - 8 * kn, 0), footr=(.09, .10 * (1 - kn), 0, 4, 34 * kn), footl=(-.09, .12 * (1 - kn) + .16 * kn, .12 * kn, 4, 36 * kn), handr=tuple(A_((.52, .16, 1.10)) * (1 - fo) + A_((.17, .08, 1.96)) * fo), handl=tuple(A_((-.50, .22, 1.30)) * (1 - fo) + A_((-.15, .10, 1.98)) * fo), curlr=.1, curll=.1, head=(0, 16, 0)); her['float'] = 1.
    a = sm(go, go + .30, tt); z = sm(home - .42, home, tt); qg = a * (1 - z); sh = .012 * math.exp(-max(tt - home, 0) * 16) * math.sin((tt - home) * 60) * (tt >= home); gp = B.VAT + B.VN * (.52 * qg + sh) + A_((0, -.80, .04)) * sm(.30, 1., qg); gf = unit(B.VN + A_((0, -.9, .1)) * sm(.3, 1., qg)); gr = B.grille(at=gp, fwd=gf, up=unit(B.VUP + A_((0, .35, 0)) * qg))
    lit = sm(go - .06, go + .10, tt) * (1 - sm(inn + .30, inn + .62, tt)); hl = B.VAT + B.VN * .10; L = LW() + ([light(1, tuple(hl), 1.5 * lit, 12, .60)] if lit > .02 else [])
    def extra(M, T, F, K, Z, c):
        warmfloor(M, T, F, K, Z, c)
        T[M == B.HOLEM] = .97 * lit
        if lit > .02:
            r_ = burin.rays(c, M.shape[1], M.shape[0]); w = np.isin(M, (B.WALL, B.GRIL)); d = np.full(M.shape, 9., np.float32); d[w] = np.linalg.norm(c.eye + r_[w] * Z[w][:, None] - B.VAT, axis=1); e = w & (d < .95) & (M == B.WALL); T[e] = np.clip(1.08 - d[e] * 1.16, 0, 1) * lit; M[e] = B.REDM; K[e] = -1
        m = only(M, 'alison'); b_ = m > 0; h_ = m == MAT('alison') + HAIR; T[b_ & ~h_] = 0.; T[h_] = np.maximum(T[h_], .9); K[b_] = -1; edge_light(np.where(h_, 0, m).astype(M.dtype), T, F, K, Z, c, (.50, .72, .1), .97, 12, .64)      # black, one thin edge of her own light, and her hair
    def over(img, Z, c):
        if tt < home - .1: comet(img, Z, c, q + 1.62, her['H'] + u * .02, u, tt, .35 + .65 * sm(0, .40, tt))
        o = sm(go - .25, go, tt) * (1 - sm(go + .30, go + .50, tt))                 # what she does to it: lines of the air between her hand and the slats
        if o > .05:
            ha = her['handL'][0]; g_ = np.random.default_rng(int(tt * 12) % 3 + 5)
            for i in range(7): e = gp + B.VUP * .20 * (i / 3 - 1) + A_((0, .26 * math.cos(i * 2.1), 0)); n = 18; s = np.linspace(.06, .06 + .9 * o, n)[:, None]; pts = ha * (1 - s) + e * s + (B.VN * -.0 + A_((0, 0, -.30)) + A_((0, .16, 0)) * (i - 3) / 3) * np.sin(s * math.pi) * .5; glow(img, Z * 0 + 99, c, pts, np.full(n, .0065) * np.sin(np.linspace(.25, 2.9, n)), 12, 10)
    return B.shot(cam, ps + ([her] if tt < inn + .5 else []), tt, W, H, L=L, things=[gr, *[f_ for f_ in B.floaters(20 + tt) if f_[0] not in (B.BOOKT, B.SASHT)]], hoops=hoops(.55 + tt), door=1., sky=B.outside(3.), extra=extra, over=over, ramps={**WR, B.HOLEM: [0, 11, 12, 12], B.REDM: [1, 1, 11, 12]}, rims=RW(cam))
for f_ in (A2, A3, A4, A6, A7, A8): f_.on = 2
