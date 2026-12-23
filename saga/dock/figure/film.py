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
_K2 = lambda d, *k: {q: d[q] for q in k}; ARMS_, LEGS_ = ('handr', 'handl', 'elbr', 'elbl', 'fr', 'nr', 'fl', 'nl', 'curlr', 'curll'), ('hips', 'pelvis', 'chest', 'footr', 'footl', 'kneel', 'gripr', 'gripl')
CROSS, LEAN, CROSS2, LEAN2 = _K2(crew5.STANCE, *ARMS_), _K2(crew5.STANCE, *LEGS_), _K2(crew5.STANCE2, *ARMS_), _K2(crew5.STANCE2, *LEGS_)      # the stance itself lives in crew5 (F11 uses it too)
def formlight(Z, cam, q, at):
    """how much the pixels of q look at a light at this point, from the depths alone: the form, and nobody's shadow on it"""
    H, W = Z.shape; jj, ii = np.nonzero(q)
    if not len(jj): return np.zeros(0, np.float32)
    j0, j1, i0, i1 = max(jj.min() - 3, 0), jj.max() + 4, max(ii.min() - 3, 0), ii.max() + 4; r = burin.rays(cam, W, H)[j0:j1, i0:i1]; m = q[j0:j1, i0:i1]; z = np.where(m, Z[j0:j1, i0:i1], np.nan); P = cam.eye + r * z[..., None]; dx, dy = np.empty_like(P), np.empty_like(P); dx[:, 1:-1] = P[:, 2:] - P[:, :-2]; dx[:, [0, -1]] = np.nan; dy[1:-1] = P[2:] - P[:-2]; dy[[0, -1]] = np.nan
    n = np.cross(dy, dx); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12; n *= np.sign(-(n * r).sum(-1, keepdims=True)); l = A_(at, float) - P; l /= np.linalg.norm(l, axis=-1, keepdims=True); v = (n * l).sum(-1); ok = np.isfinite(v); v = np.where(ok, np.clip(v, 0, 1), 0).astype(np.float32); s = max(W / 1920 * 1.6, .8); v = cv2.GaussianBlur(v, (0, 0), s) / np.maximum(cv2.GaussianBlur(ok.astype(np.float32), (0, 0), s), .05); return np.clip(.04 + .96 * v[jj - j0, ii - i0], 0, .97)
def legs(M, T, F, K, Z, cam):
    """A2: two pairs of legs before a dark desk: modelled in violet lines by the light of the window that comes round them, one clean F edge on the door's side"""
    firecut(M, T, F, K, Z, cam)
    for w in ('alison', 'apprentice'): q = (M == MAT(w) + TROUSER) | (M == MAT(w) + BOOT); K[q] = -1; T[q] = np.clip(T[q] * 1.25 - .06, 0, .93) if w == 'alison' else formlight(Z, cam, q, (-2.60, .75, .90)) * .90; n = M.shape[1] * .0021; thin(M, T, K, Z, q, -n, 15, .97)
    b, a = MAT('apprentice'), MAT('alison'); M[M == b + TROUSER] = a + TROUSER; M[M == b + BOOT] = a + BOOT      # the copy's legs in the same violet as hers: the stance is the shot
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
    al = ali['H']; far = AB + A_((-2.2, -3.4, 2.2)); peek = c2 > .5 and tt > n - .5; app = pz('apprentice', at, A, d, look=al * (1 - c2) + far * c2 if v > .1 else al, turnmax=70 if c2 < .5 else 44, head=(0, 9 * c2, 0), act=dict(gaze=tuple(al if c2 < .4 or peek else far), corner=.30 + .45 * peek, cheek=.3 * peek, lid=1.05 - .22 * c2, **{**YHAIR, 'fall': .40}, **fc))
    cup = held_cup(app)[1:4] if tt < rel else cp; bob = .008 * math.sin(tt * 1.7)
    if rel <= tt < rel + .25: cup = held_cup(app)[1:4] * (1 - (tt - rel) / .25) + cp * (tt - rel) / .25
    cupth = [B.thing(B.CUP, cup + A_((0, 0, bob)), (.8, -.6, .1 + .3 * drift), (.25 * drift, .06 * math.sin(tt), 1), 0, 1.25), B.thing(B.TEAT, cup + A_((0, 0, .100 + bob + .05 * drift)), k=tt * 3, scale=1.0)]
    q = .5 + .5 * math.sin(tt * 2.2); cap_ = pose('captain', (2.02, 1.86, 0), frame((.30, -.95, 0)), handr=(.09, -.21, 1.03), handl=(-.07, -.23, .99), elbr=(1., -.6, -.2), elbl=(-1., -.6, -.2), fr=(-1, 0, -.3), nr=(0, 1, 0), fl=(1, 0, -.3), nl=(0, 1, 0), chest=(0, 7 + 1.5 * q, 0), head=(0, 10, 0), tails=.4, look=(2.38, 1.24, 1.62), act=dict(**fc)); stw = pose('steward', (2.38, 1.24, 0), frame((-.50, .86, 0)), handr=(.10, .235, 1.60 + .008 * q), elbr=(1., -.1, -.7), fr=(-.35, .25, 1), nr=(-.9, -.2, -.1), curlr=.25, handl=(-.27, .05, .98), chest=(0, 5 + 2 * q, 0), look=(2.02, 1.86, 1.95), act=dict(**fc), gripr=.5, gripl=.5)      # the steward tells the captain something behind his hand (F3): nobody shakes hands
    L = [light(1, (.2, 5.6, 2.9), 1.0, 3, 3.2), light(1, (-2.2, -.9, 2.9), 1.1, -1, 2.2), light(1, (3.5, -.6, 2.8), 1.2, 15, 1.6), light(1, (-2.60, .75, .90), 2.0, -1, 1.9), light(1, tuple(cp + A_((0, -.05, .14))), .55, 15, .35)]
    stay = [k for k, f in enumerate(B.floaters(7.)) if np.linalg.norm(f[1:3] - A_((-.3, 1.6))) > 1.3 and f[0] != B.BOOKT and not (f[0] == B.CUP and .62 < px(cam, f[1:4], 1., .5625)[0][0] < .95)]; keep = [f for k, f in enumerate(B.floaters(7 + tt)) if k in stay]      # who may float here is asked once: asked in every picture, a pencil beside her head was gone from one to the next
    return B.shot(cam, [ali, app, cap_, stw], tt, W, H, L=L, things=[B.grille(), *cupth, *keep], sky=B.outside(3.), extra=lambda M, T, F, K, Z, c: (legs(M, T, F, K, Z, c), dark_head(M, T, K, Z, .7), young(M, T, F, K, Z, c, app, 15, 1, .5)), amb=.05, ramps={**WR, B.WALL: [0, 0, 1, 1, 2]}, rims=(rim(cam, (-.2, 1, .45), .95, 3, .35), rim(cam, (.80, -.62, .25), .96, 15, .46), rim(cam, (-.2, 1, .5), .93, 9, .70)))
def held_cup(p): o, X = p['handR']; at = o + (X[1] * .085 + X[2] * .045) * p['s']; return B.thing(B.CUP, at)
def held_at(t, p): return held_cup(p)[1:4]
# ------------------------------------------------------------------ A3 and A8: all of it, from the corner by the door
LAMPED = {ACT['captain'] + k: v for k, v in admiral5.LAMPLIT.items()}               # the captain's skin under a lamp: violet, orange, yellow (his colours are his own: act's light= does nothing to him)
CP, AP = A_((-.45, .9, 0)), A_((.47, .84, 0)); E_ = unit(AP - CP); R_ = A_((E_[1], -E_[0], 0))        # where the captain and she stand, the way from one to the other, the captain's right
def wide(mm=29.5, k=0.): return Cam((-3.95, -4.05, 2.15), (1.02, .42, 1.42), mm)
def near8(t=0.): return Cam((-3.40 + .05 * t, -3.80 + .05 * t, 1.66), (1.03, .60, 1.62), 28.6)      # A8: nearer and lower, as near as the grille and the four allow; she herself comes nearer still, by her way through the room
FLASKED = dict(handr=(.42, .14, .98), fr=(0, .25, -1), nr=(-1, 0, 0), curlr=.8, handl=(-.33, .20, .90), gripr=.8, gripl=.5)
def flask(p, tt):
    """the engineer's flask, on its strap in his right hand: it does not hang any more, it stands off (the one at his side is taken away). The thing, and where the strap goes"""
    p['P'][crew5.oD + crew5._DK.index('flask')] = 0.; o, X = p['handR']; h = o + X[1] * .07; u = unit(A_((-.10 + .06 * math.sin(tt * 1.3), .10, .95))); return B.thing(B.FLASKT, h - u * .36, p['Cx'][1], u, 0, 1.5), h, h - u * .15
# ------------------------------------------------------------------ what the ship saw: a slip of glass with five small yellow pictures and a hole (common/plate5.py)
import plate5 as P5
@functools.lru_cache(4)
def _strip(n=150): im, a = P5.strip(n=n, lit=(1.,) * 5); return np.dstack([im * a[..., None], a]).astype(np.float32)
def slip(img, Z, cam, at, x, z, k=1., near=.05, grip=True):
    """the slip, laid into the linear picture: at: the middle of the row, x: along the row, away from the grip; z: up; k: how much larger than life (it is a small thing in a wide room). It shines by itself; edge on it is a line. What is nearer hides it"""
    H, W = Z.shape; at, x = A_(at, float), unit(A_(x, float)); z = unit(A_(z, float) - x * (x @ A_(z, float))); a, b = P5.WIDE / 2 * k, P5.HIGH / 2 * k; P = lambda u, v: px(cam, at + x * u + z * v, W, H)[0]; q = A_([P(-a, b), P(a, b), P(a, -b), P(-a, -b)]); dz = np.linalg.norm(at - cam.eye); S = _strip(); sh, sw = S.shape[:2]
    e = .0085 * k; o = A_([P(-a - e, b + e), P(a + e, b + e), P(a + e, -b - e), P(-a - e, -b - e)]); g = A_([P(-a - .062 * k, b + e), P(-a - e, b + e), P(-a - e, -b - e), P(-a - .062 * k, -b - e)]); al = np.concatenate([o, g]); x0, y0 = np.maximum(np.floor(al.min(0)).astype(int) - 3, 0); x1, y1 = np.minimum(np.ceil(al.max(0)).astype(int) + 4, (W, H))
    if x1 - x0 < 2 or y1 - y0 < 2: return
    see = Z[y0:y1, x0:x1] > dz - near; sub = img[y0:y1, x0:x1]; off = A_((x0, y0)); fill = lambda pts, c, th=0: (lambda m: sub.__setitem__((m > 0) & see, burin.LIN[c]))((cv2.polylines if th else cv2.fillPoly)(np.zeros(see.shape, np.uint8), [np.round((pts - off) * 16).astype(np.int32)], *((True, 1, th) if th else (1,)), cv2.LINE_8, 4))
    lw = max(1, round(W * .00055)); area = abs(cv2.contourArea(q.astype(np.float32)))
    if grip: fill(g, 0); fill(g, 14, lw)
    if area > (W * .002) ** 2:
        f = max(1, int(round(sw / max(np.linalg.norm(q[1] - q[0]), 1.)))); T_ = cv2.resize(S, (max(sw // f, 8), max(sh // f, 4)), interpolation=cv2.INTER_AREA) if f > 1 else S; h2, w2 = T_.shape[:2]; M = cv2.getPerspectiveTransform(np.float32([(0, 0), (w2, 0), (w2, h2), (0, h2)]), np.float32(q - off)); r_ = cv2.warpPerspective(T_, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR); al_ = r_[..., 3:] * see[..., None]; sub[:] = sub * (1 - al_) + r_[..., :3] * see[..., None]
        fill(o, 15, lw)
    else: fill(o, 15, max(2, 2 * lw))
def sliplight(at, power=1.5, reach=.55): return light(1, tuple(at), power, 15, reach)
def A3(t, W, H):
    """a small yellow light goes across a dark room; it lights the one who carries it from below, and then her. He opens his hand; it stands there, the hole toward her"""
    tt = two(t); sh, si = C('shadow_reaches'), C('shows_it'); T0 = 2.75; w, y = walk(min(tt, T0), step=.60, T=T0 / 4, lead=0., who='captain'); y1 = 4 * .60; p0 = CP + A_((-1.62, 1.02, 0)); s = (y + .30) / y1; s = min(max(s, 0), 1); at = p0 * (1 - s) + CP * s; f = unit(CP - p0); fc = dict(kp=.80, amb=.10); u = sm(T0 - .2, T0 + .25, tt)
    op = sm(si - .60, si - .08, tt); of = sm(si - .02, si + .26, tt); st = dict(handr=(.17, .40, 1.27), fr=(-.1, 1, .25), nr=(-1, 0, 0), elbr=(.9, -.4, -.7), curlr=.85, idxr=.5, handl=(-.30, .1, 1.1), chest=(0, 3, 0), gripr=.5, gripl=.5); show = {**st, 'handr': (.12, .60, 1.36), 'fr': (0, 1, .1), 'nr': (-.95 * (1 - of), -.1, .3 + .7 * of), 'curlr': .85 - .78 * of, 'elbr': (.8, -.4, -.8), 'chest': (10, 9, 0)}
    d = blend(blend({**STAND, **w, **{k: st[k] for k in ('handr', 'fr', 'nr', 'elbr', 'curlr', 'idxr')}}, {**STAND, **st}, u), {**STAND, **show}, op); cap_ = pz('captain', at, slerp(frame(f), frame(E_), u), d, look=AP + (0, 0, 1.6), turnmax=50, tails=.55, act=dict(lid=.95, browin=-1.2, knit=1.6, kp=.95, amb=.06, key=tuple(unit(unit(slerp(frame(f), frame(E_), u)[1]) * .75 - A_((0, 0, .42)))), light=15))      # lit from below by what he carries
    big = mix(1.45, 1.95, op); hd, X_ = cap_['handR']; ax = unit(slerp(frame(f), frame(E_), u)[1] + A_((0, 0, .10 * (1 - op)))); at_ = hd + X_[1] * .075 * (1 - of) + (X_[1] * .10 + A_((0, 0, .052 * big))) * of + ax * (P5.WIDE / 2 + .035) * big * (1 - .42 * of) + A_((0, 0, .010 * math.sin(tt * 2.2) * of)); ax = unit(ax + R_ * -.16 * of * math.sin((tt - si) * 1.1))
    cam = wide(); arr = sm(sh - .1, sh + .25, tt); AQ = CP + E_ * 1.60; ali = pose('alison', AQ, frame(unit(A_((-.9, -.35, 0)) * (1 - arr) - E_ * arr)), look=(at_ * op + (at + (0, 0, 1.85)) * (1 - op)) * arr + A_((.9, -.2, 1.5)) * (1 - arr), turnmax=70, handr=(.32, .10, 1.0), handl=(-.30, .12, 1.02), gripr=.5, gripl=.5, act=dict(fall=.35, down=(0, -.6, .7), loose=1.2, kp=1., amb=.2, **(dict(key=tuple(unit(at_ - AQ - (0, 0, 1.58) - cam.f * .10)), light=15) if op > .5 else {})))      # and then she is
    app = pose('apprentice', (2.02, -.10, 0), frame((-.9, .30, 0)), look=(at_ if si - .3 < tt < si + .8 else ali['H'] if tt < si - .3 else at + (0, 0, 1.85)), turnmax=70, handr=(.26, .20, 1.14), handl=(-.26, .22, 1.16), gripr=.5, gripl=.5, act=dict(**YHAIR, **fc))
    stw = pose('steward', (1.62, -2.25, 0), frame((-.85, .75, 0)), look=at_, turnmax=60, handr=(.10, .25, 1.15), handl=(-.16, .22, 1.2), chest=(0, 4, 0), gripr=.5, gripl=.5, act=dict(**fc)); eng = pose('engineer', clock.PLACE['engineer'], frame(unit(A_((.35, 1, 0)) * (1 - arr) + A_((.75, -.5, 0)) * arr)), look=at_ if arr > .2 else None, **FLASKED); fl_, s0, s1 = flask(eng, tt)
    th = [B.grille(), fl_]
    for f_ in B.floaters(9 + tt):                                              # they make way for the captain
        if f_[0] == B.BOOKT: continue
        if f_[0] == B.CUP and .26 < px(wide(), f_[1:4], 1., .5625)[0][0] < .47: continue
        q = f_[1:3] - (p0 * .5 + CP * .5)[:2]; a = np.linalg.norm(q); f_[1:3] += unit(A_((*q, 0)))[:2] * .45 * math.exp(-(a / .8) ** 2) * sm(.3, 2.2, tt); th.append(f_)
    lit_ = at_ + A_((0, 0, .06 + .10 * op)) - cam.f * .10; L = [light(1, (-3.75, 2.45, 2.75), .95, 3, 4.0), light(1, tuple(B.VAT + A_((-1.05, -.25, -.35))), 1.3, 9, .50, skip=-2), sliplight(lit_, 2.3 - .5 * op, .62 + .06 * op), light(1, tuple(at_ - A_((0, 0, .75))), .8 * (1 - op), 15, .7)]
    def extra(M, T, F, K, Z, c):
        for who in ('engineer', 'steward', 'apprentice'): b = MAT(who); q = (M >= b) & (M < b + MP) & (K < 14); T[q] *= .50       # they stand in the dark: the only light in the room is the one that he carries
        warmfloor(M, T, F, K, Z, c, .62, .040); firecut(M, T, F, K, Z, c); fx = px(c, fl_[1:4], M.shape[1], M.shape[0])[0]; jj, ii = np.nonzero(M == B.STEELM); n_ = np.hypot(ii - fx[0], jj - fx[1]) < .03 * M.shape[1]; jj, ii = jj[n_], ii[n_]; T[jj, ii] = np.clip(.40 + .40 * (ii - fx[0]) / (.012 * M.shape[1]), .12, .80); K[jj, ii] = np.where(T[jj, ii] > .42, 9, 3); young(M, T, F, K, Z, c, app, None, dark=.9)
        q = (M == MAT('alison') + JACKET) & (K == 15) & (T > .60); M[q] = B.VOIDM; T[q] = np.clip((T[q] - .70) * 3.3, .02, .95); K[q] = -1      # the light that lies on her is light, in lines, not a yellow shirt
    def over(img, Z, c):
        w, h = img.shape[1], img.shape[0]; m_ = np.zeros((h, w), np.uint8)
        for e_ in (-1, 1): q = A_([px(c, s0 * (1 - v) + s1 * v + eng['Cx'][1] * .035 * e_ * math.sin(v * 2.6), w, h)[0] for v in np.linspace(0, 1, 9)]); cv2.polylines(m_, [np.round(q * 16).astype(np.int32)], False, 255, max(1, round(w * .0011)), cv2.LINE_8, 4)
        img[(m_ > 0) & (Z > np.linalg.norm(s0 - c.eye) - .35)] = burin.LIN[9]                    # not over whoever walks past in front of him
        slip(img, Z, c, at_, ax, (0, 0, 1.), big)
    return B.shot(cam, [eng, cap_, ali, app, stw], tt, W, H, L=L, things=th, door=1., sky=B.outside(3.), over=over, extra=extra, ramps={**WR, B.WALL: [0, 0, 1, 1], **LAMPED}, rims=(rim(cam, (-.9, .35, .30), .95, 3, .25), rim(cam, (.55, -1, .40), .93, 14, .55)))
def LW(lamp=4.2): return [light(1, (-3.75, 2.45, 2.75), 2.5, 3, 4.0), light(1, tuple(B.VAT + A_((-1.05, -.25, -.35))), lamp, 10, .55, skip=-2), light(1, (2.6, -5.9, 2.5), .9, 15, 5., skip=-2)]
WR = {B.WALL: [0, 1, 1, 2], B.FLOOR: [0, 0, 1, 2, 3], B.FRAME: [0, 0, 0, 1], B.DESK: [0, 0, 1, 2], B.VOIDM: [2, 14, 15]}
def RW(cam): return (rim(cam, (-.9, .35, .30), .95, 3, .25), rim(cam, (.55, -1, .40), .96, 15, .42))
def warmfloor(M, T, F, K, Z, cam, dim=1., half=.125):
    """where the warm light of the door lies on the floor, the floor is warm"""
    K[(M == B.FLOOR) & (K == 15)] = -1; j, i = np.nonzero(M == B.FLOOR); H, W = M.shape; f = W * cam.mm / 36; r_ = cam.f[None] + ((i + .5 - W / 2) / f)[:, None] * cam.r + ((H / 2 - j - .5) / f)[:, None] * cam.u; p = cam.eye + r_ * (-cam.eye[2] / np.minimum(r_[:, 2], -1e-4))[:, None]; x, y = p[:, 0], p[:, 1]
    lam = (x - 2.9) / np.maximum(y + 7.1, .1); k = (np.abs(lam + .37) < half) & (y < .95); j, i, y, x = j[k], i[k], y[k], x[k]; sd = T[j, i] < .10; t = np.interp(y, [-4, -1.6, -.4, .95], [.62, .50, .40, .06]); M[j, i] = B.VOIDM; T[j, i] = t * np.where(sd, .62, 1.) * dim; F[j, i] = y * 34 + x * 5; K[j, i] = -1; firecut(M, T, F, K, Z, cam)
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
def fight_her(k, t=0., at=AP, **kw):
    """k 0: stands; 1: bent back from the knees under the shot"""
    a = dict(footr=(.11, .02, 0, 10, 0), footl=(-.12, .0, 0, 12, 0), handr=(.32, .12, 1.0), handl=(-.32, .12, 1.0), chest=(0, -2, 0)); b = dict(footr=(.15, .10, 0, 14, 0), footl=(-.16, -.02, 0, 18, 0), kneer=(.28, 1, .1), kneel=(-.28, 1, .1), hips=(0, .12, -.27), pelvis=(0, -46, 0), chest=(-5, -68, 0), handr=(.74, -.62, 1.26), handl=(-.62, -.98, .86), elbr=(0, -.4, -1), elbl=(0, -.4, -1), fr=(.8, -.4, .35), nr=(.2, .5, .8), fl=(-.6, -.7, -.1), nl=(-.3, .3, .9), curlr=.12, curll=.12, head=(0, -72, 0))
    return pose('alison', at, frame(-E_), **{**blend({**STAND, **a}, {**STAND, **b}, k), 'gripr': .9, 'gripl': .9, **kw})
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
def A4(t, W, H):
    """by the collar; the pistol, a hand's breadth before her forehead; it goes off between the two of them"""
    tt = two(t); g, pu, fi = C('grabs'), C('pistol_up'), C('captain_fires'); a = sm(g - .20, g, tt); b = sm(pu - .24, pu, tt); jerk = .05 * math.exp(-max(tt - g, 0) * 6) * (tt >= g); on = tt >= fi; u = max(tt - fi, 0)
    ali = pose('alison', AP - E_ * (.06 * a) + (0, 0, .02 * a), frame(-E_), hips=(0, .02 * a, 0), chest=(3 * a, -4 + 5 * a - 100 * jerk, 4 * a), handr=(.34, .16, 1.02 + .08 * a), handl=(-.34, .16, 1.0 + .06 * a), curlr=.2, curll=.2, look=CP + (0, 0, 1.85), turnmax=50, head=(0, 0, -4 * a), act=dict(**HB, corner=.35 * (1 - a) + .12 * b, lid=1.02 - .14 * b, browin=1.5 * a * (1 - b), gaze=tuple(CP + (0, 0, 1.86)), **(dict(key=tuple(unit(-E_ * .92 + R_ * .34 + A_((0, 0, .06)))), light=15, kp=1.05, amb=.16) if on else {})), gripr=.7, gripl=.7)
    col = ali['chest'] + ali['Cx'][2] * .165 + ali['Cx'][1] * .085; eyes = ali['H'] + ali['Hx'][1] * .10
    hd = sm(.12, .62, tt)                                                      # the right hand has just let the inhaler go; it sinks to the belt
    q = dict(footr=(.13, .10 + .1 * a, 0, 8, 0), footl=(-.14, -.22, 0, 20, 8 * a), hips=(0, .05 * a, -.02 * a), chest=(-12 * a + 14 * b, 6 + 5 * a, 0), handr=tuple((A_((.30, -.04, 1.02)) * hd + A_((.16, .40, 1.36)) * (1 - hd)) * (1 - b) + A_((.115, .285, 1.600)) * b + A_((.16, .06, 0)) * 4 * b * (1 - b) + A_((.02, -.06, .06)) * on * math.exp(-u * 8)), elbr=(1 - .8 * b, -.35 + .2 * b, -.35 - .65 * b), fr=tuple((A_((0, .3, -1)) * hd + A_((0, 1, .1)) * (1 - hd)) * (1 - b) + A_((-.10, 1, -.16)) * b), nr=(-1, 0, 0), curlr=.8, idxr=.45, fl=(.1, 1, .1), nl=(.3, -.2, -1), curll=.85 * a, tails=.4 + .3 * a, gripr=.5, gripl=.5)
    cap_ = pose('captain', CP, frame(E_), handl_w=(col - E_ * .125 + ali['Cx'][2] * .045) * a + (CP + R_ * -.30 + E_ * .30 + (0, 0, 1.25)) * (1 - a), look=eyes, turnmax=50, act=dict(lid=.92, browin=-2.2 * max(a, .4), knit=2.6 * max(a, .4), part=1.8 * a, jaw=2.5 * a, stretch=1.5 * a, **(dict(key=tuple(unit(E_ * .80 + R_ * .25 - A_((0, 0, .50)))), light=15, kp=1.0, amb=.10) if on else dict(kp=.80, amb=.10)), gaze=tuple(eyes)), **q)
    go_ = 1 - math.exp(-tt * 2.6); ip = CP + E_ * (.40 + .24 * go_) + R_ * (.34 + .02 * tt) + A_((0, 0, 1.36 + .60 * go_ + .014 * tt)); w4 = math.radians(200 * tt - 34); sx = unit(E_ * math.cos(w4) + R_ * math.sin(w4) + A_((0, 0, .16))); sy = unit(A_((0, 0, 1.)) - E_ * .22); face4 = abs(math.cos(w4))      # let go, it turns between them: yellow at each half turn, a line in between
    rc = sm(pu + .04, pu + .40, tt); rc = rc * (1 + .10 * math.sin(math.pi * min(rc, 1.)) * (tt > pu + .2)); f_ = unit(-E_ + R_ * .30)      # the young one comes between: off the floor, half a step in, one open hand past her head at the pistol, the other on her shoulder to pull her away
    own = lambda v, A=frame(f_): tuple(A @ np.asarray(v, float)); dont = A_((.045, 1.03, 1.825)) + A_((0, 0, .012 * math.sin(tt * 9) * rc)); shl = ali['chest'] - ali['Cx'][0] * .175 + ali['Cx'][2] * .225 - ali['Cx'][1] * .095; w_ = crew5.WHO['apprentice']; long_ = w_['ua'], w_['fa']; w_['ua'], w_['fa'] = (v * (1 + .40 * rc) for v in long_)
    at_ = AP + E_ * (.74 - .30 * rc) - R_ * (.30 - .04 * rc) + A_((0, 0, .13 * rc)); r0 = at_ + A_((.24, .30, 1.15)) @ frame(f_); l0 = at_ + A_((-.24, .30, 1.15)) @ frame(f_)
    app = pose('apprentice', at_, frame(f_), handr_w=r0 * (1 - rc) + dont * rc, handl_w=l0 * (1 - rc) + shl * rc, fr=own(A_((-.9, 0, .3)) * (1 - rc) + A_((-.30, 0, 1)) * rc), nr=own(A_((0, .2, -1)) * (1 - rc) + A_((-.62, -.78, 0)) * rc), fl=own(A_((-.9, 0, .3)) * (1 - rc) + A_((-1, -.25, -.30)) * rc), nl=own(A_((0, -.2, -1)) * (1 - rc) + A_((-.2, .1, -1)) * rc), elbr=(.5, -.2, -.9), elbl=(-.7, -.3, -.6), curlr=.1 * (1 - rc) + 1.0 * rc, curll=.1 + .35 * rc, pelvis=(0, 10 * rc, 0), chest=(6 * rc, 4 + 22 * rc, 0), footr=(.12, -.30 * rc, .10 * rc, 8, 40 * rc), footl=(-.10, .10 * rc, .04 * rc, 10, 22 * rc), look=cap_['H'], act=dict(jaw=9 * rc, part=4 * rc, browin=5 * rc, wide=1.5 * rc, gaze=tuple(cap_['H']), **{**YHAIR, 'fall': .40}), gripr=.5 * (1 - rc), gripl=.5 * (1 - rc)); w_['ua'], w_['fa'] = long_
    m, f = muzzle(cap_); c = CP * .52 + AP * .48 + E_ * .12; cam = Cam(c + R_ * 2.62 - E_ * .15 + A_((0, 0, 1.36)), c + A_((0, 0, 1.56)), 34); fp = m + f * (.045 + .10 * u) + A_((0, 0, .03 + .25 * u))
    L = [light(1, (.2, 5.6, 2.9), 1.0, 3, 3.2), light(1, tuple(CP + R_ * 1.5 - E_ * .9 + A_((0, 0, 2.7))), .9, -1, 1.5), light(1, tuple(AP + E_ * 1.5 + R_ * .5 + A_((0, 0, 2.6))), .75, 15, 1.2), sliplight(ip + R_ * .10 - A_((0, 0, .04)), .35 + 1.25 * face4, .50)] + ([firelight(fp, 1.7, 1.0)] if on else [])
    mine = []
    def over(img, Z, c):
        if rc > .55: q = math.radians(12 + 30 * (1 - min(rc, 1.))); y = math.radians(30.); spread_hand(img, Z, c, app['handR'][0] - c.f * .02, c.u * math.cos(q) - c.r * math.sin(q), -c.f * math.cos(y) - c.r * math.sin(y), 1.22, lights=[light(0, tuple(unit(-c.f * .62 - c.r * .42 + c.u * .66)), .98, 14)] + ([firelight(fp, 1.5, .8)] if on else []), own=mine[0] if mine else None, fore=c.r * .55 - c.u * .8)
        slip(img, Z, c, ip, sx, sy, 1.30)
        if on:                                                                   # it goes off: one drawing of a hard ragged star, then the thing itself comes out, which A5 follows
            v = tt - fi
            if v < .05:
                for r_, g_, k_ in ((.29, 14, 8), (.21, 15, 8), (.13, 10, 9)): star(img, Z, c, m + f * .035, r_, seed=k_, n=12, reg=g_, near=.35)
            else: star(img, Z, c, m + f * .01, .19 - .9 * (v - .08), seed=11, n=10, reg=14, near=.35); comet5(img, Z, c, m + f * (.022 + .16 * (v - .06)) + A_((0, 0, .010)), f, m, tt, r=.044 + .06 * (v - .08), beads=False)      # it has not reached her: there is air between it and her face
    return B.shot(cam, [cap_, ali, app], tt, W, H, L=L, things=[B.grille(), *([held(cap_, B.FLARE, 0, 1.25)] if b > .12 else []), *B.floaters(14 + tt)[3:5]], sky=B.outside(3.), over=over, extra=lambda M, T, F, K, Z, c: (mine.append(own_hand(M, Z, c, app)), firecut(M, T, F, K, Z, c), warm_hand(M, T, F, K, Z, c, app, rc), warm_hand(M, T, F, K, Z, c, app, rc, 'handL'), dark_head(M, T, K, Z), young(M, T, F, K, Z, c, app, None, dark=.45)), amb=.04, ramps={B.WALL: [0, 0, 1, 1, 2], B.DESK: [0, 0, 1, 2], **(LAMPED if on else {})}, rims=(rim(cam, (-.2, 1, .45), .95, 3, .35), rim(cam, (.1, 1, .5), .93, 9, .66)) + ((('at', fp, 1.4, .97, 15, .05),) if on else ()))
HB = dict(fall=.55, down=(0, -.75, .65), loose=.7)
A5CAP = dict(footr=(.13, .46, 0, 6, 0), footl=(-.16, -.50, 0, 26, 26), kneer=(.12, 1, 0), hips=(0, .04, -.21), pelvis=(16, 12, 0), chest=(28, 18, 0), handr=(.10, .98, 1.27), elbr=(.6, -.2, -1), handl=(-.34, .42, 1.02), fr=(0, 1, -.10), nr=(-1, 0, 0), fl=(-.2, 1, .2), nl=(.7, .2, -.6), curlr=.8, idxr=.45, curll=.12)
def a5_ball(s, m):
    """where the ball of fire is: out of the muzzle, over her face at passes_over; then a little quicker, so that the thread of sparks behind it grows long before it is let go"""
    h = AP + E_ * .74 + A_((0, 0, 1.34)); d = unit(h - m); D = np.linalg.norm(h - m); po = C('passes_over'); return m + d * (.10 + (D - .10) * min(s, po) / po + .98 * (max(s - po, 0) / (C('runs_again') - po)) ** 1.25)
def a5_way(m): return unit(AP + E_ * .74 + A_((0, 0, 1.34)) - m)
def lock5(img, Z, cam, p, b0, t, n=17, push=(.050, .075)):
    """the one long lock: from her left temple straight up through the place where the ball goes. It gives way round it, and what is near it lights up"""
    h, w = img.shape[:2]; g = np.random.default_rng(11); X = p['Hx']; o = p['H'] + X[0] * -.074 + X[1] * -.018 + X[2] * .030; s = np.linspace(0, 1, 26)[:, None]
    for i in range(n):
        a, b, ph = g.normal(size=3), g.uniform(-1, 1), g.uniform(-.5, .5); L = g.uniform(.24, .43); d = unit(A_((0, 0, 1.)) + E_ * (.30 + .16 * b) + R_ * .10 * a[0]); q = o + X[2] * .020 * b + X[1] * .012 * a[1] + d * L * s + E_ * .030 * np.sin(4.2 * s + ph + t * .35) * s + R_ * .022 * np.sin(5.1 * s + 1.3 + ph * 2 + t * .3) * s
        D = 9 + 0 * s
        if b0 is not None: v = q - b0; D = np.linalg.norm(v, axis=1, keepdims=True); q = q + v / D * push[0] * np.exp(-(D / push[1]) ** 2)
        P_ = [px(cam, k, w, h) for k in q]
        for k in range(len(q) - 1):
            (x0, y0), z0 = P_[k]; (x1, y1), z1 = P_[k + 1]
            if min(z0, z1) < .05 or not (0 <= x0 < w and 0 <= y0 < h) or Z[int(y0), int(x0)] < np.linalg.norm(q[k] - cam.eye) - .02: continue
            dd = D[k, 0]; reg = 10 if dd < .075 else 15 if dd < .12 else 14 if dd < .19 else 13; cv2.line(img, (int(x0 * 16), int(y0 * 16)), (int(x1 * 16), int(y1 * 16)), tuple(float(c) for c in burin.LIN[reg]), max(1, int(round((1 - .8 * s[k, 0]) * .0042 * w * cam.mm / 36 / z0 * 1.4))), cv2.LINE_8, 4)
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
YHAIR = dict(fall=.62, down=(0, -.35, -.90), loose=.8)                            # the young one from far away: the hair lies back from the face
def young(M, T, F, K, Z, cam, p, reg=14, side=1, dark=.35, lock=True):
    """from far away the young one's head is a burr of thin locks and the wall behind shows through it: a body without a head. Here it is made one mass: what lies between the locks near the skull is filled with black, only the rim stays broken; one clean edge of light down the forehead, the nose and the chin (side 1: the picture's right, -1: its left; reg None: none); the dyed lock as thick as a line has to be. Call it last"""
    a = ACT['apprentice']; H, W = M.shape; (x, y), z = px(cam, p['H'], W, H); f = W * cam.mm / 36 / z; r = .38 * f; S = (slice(max(int(y - r), 0), max(int(y + r) + 1, 0)), slice(max(int(x - r), 0), max(int(x + r) + 1, 0))); m, t, k_, zz = M[S], T[S], K[S], Z[S]; hd = (m >= a) & (m < a + 24)
    if not hd.any(): return
    el = lambda d: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(int(round(d * f)), 1) * 2 + 1,) * 2); morph = lambda q, o, d: cv2.morphologyEx(q.astype(np.uint8), o, el(d)) > 0; D = np.linalg.norm(p['H'] - cam.eye); free = zz > D - .17; solid = hd | ((cv2.GaussianBlur(hd.astype(np.float32), (0, 0), max(.0105 * f, .8)) > .44) & free); mass = morph(solid, cv2.MORPH_OPEN, .009) & solid
    gap = solid & ~hd; m[gap] = a + 8; t[gap] = 0.; k_[gap] = -1; zz[gap] = D; h = m == a + 8; t[h] *= dark; k_[h] = -1
    if lock:                                                                    # his one lock: her red, from the parting back over the skull, on the side that we see
        l_ = morph(m == a + 23, cv2.MORPH_DILATE, .005) & solid; m[l_] = a + 23; t[l_] = .95; k_[l_] = -1
        if l_.sum() < (.022 * f) ** 2:
            sg = 1. if (cam.eye - p['H']) @ p['Hx'][0] > 0 else -1.; q = np.linspace(0, 1, 15); V = np.stack([np.interp(q, [0, .25, .5, .75, 1], v) for v in ((.050, .076, .092, .096, .090), (.082, .036, -.026, -.078, -.112), (.066, .092, .078, .036, -.024))], 1) * p['s']; V[:, 0] *= sg; P_ = [px(cam, p['H'] + v @ p['Hx'], W, H)[0] - A_((S[1].start, S[0].start)) for v in V]; c = A_(P_); e = np.gradient(c, axis=0); e /= np.linalg.norm(e, axis=1, keepdims=True); n_ = np.stack([-e[:, 1], e[:, 0]], 1) * (.0115 * f * np.interp(q, [0, .2, .6, 1], [.45, 1., .85, .05]))[:, None]; b = np.zeros(m.shape, np.uint8); cv2.fillPoly(b, [np.round(np.concatenate([c + n_, (c - n_)[::-1]]) * 16).astype(np.int32)], 1, cv2.LINE_8, 4); b = (b > 0) & (free | hd); m[b] = a + 23; t[b] = .95; k_[b] = -1; zz[b] = D - .1; mass |= b; solid |= b
    if reg is not None: n = max(int(round(W * .0019)), 1); o = np.zeros_like(solid); (o.__setitem__((slice(None), slice(0, -n)), solid[:, n:]) if side > 0 else o.__setitem__((slice(None), slice(n, None)), solid[:, :-n])); e = mass & ~o & free & (m != a + 23); m[e] = MAT('captain') + JACKET; t[e] = .97; k_[e] = reg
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
# ------------------------------------------------------------------ A5: the shot, and what it does to the wall. HIT is one place for five shots: the fire burns there from A5 to A8
import boom as X
HIT = A_((4.17, .62, 1.42))
def fire_on_wall(q, k=1.): return light(1, tuple(HIT + A_((-.55, -.05, .10))), 3.2 * q * k, 14, 2.6)
@njit(fastmath=True, cache=True)
def _wallkit(x, y, z, P):
    """what is screwed to the right wall: P[1] how many, then rows of 14: kind (0 a plate, 1 a pipe), place, 9 numbers of its frame, half its length. A plate: x out of it, y .43, z .33 with eight bolts. A pipe along its y"""
    d = 1e9; m = -1; n = int(P[1])
    for i in range(n):
        o = 2 + 14 * i; a, b, c = x - P[o + 1], y - P[o + 2], z - P[o + 3]; u = P[o + 4] * a + P[o + 5] * b + P[o + 6] * c; v = P[o + 7] * a + P[o + 8] * b + P[o + 9] * c; w = P[o + 10] * a + P[o + 11] * b + P[o + 12] * c; h = P[o + 13]
        far_ = burin.ln(u, v, w) - 1.1 * h
        if far_ > .3: d = min(d, far_); continue
        if P[o] < .5:
            q = burin.box(u, v, w, .022, h, h * .76, .012); q = min(q, burin.cyl(abs(v) - h + .06, abs(w) - h * .76 + .06, u - .024, .020, .010, .003), burin.cyl(v, abs(w) - h * .76 + .06, u - .024, .020, .010, .003)); q = max(q, -burin.box(u - .026, v, w, .008, h - .115, h * .76 - .115, .004)); k = 0
        else:
            q = max(math.hypot(u, w) - .045, abs(v) - h); q = min(q, max(math.hypot(u, w) - .064, abs(abs(v) - h * .62) - .035)); q = max(q, -max(math.hypot(u, w) - .034, abs(v) - h - .01)); k = 1
        if q < d: d = q; m = k
    return d * .9, m
@njit(fastmath=True)
def _wkphase(x, y, z, nx, ny, nz, m, P): return (z * 1.0 + y * .25) * 46
def kit(M, T, F, K, Z, cam, parts, L, amb=.03):
    """parts: [(kind, place, 3x3 frame in rows, half length)]: traced by themselves and put into the picture where they are nearer. Plates are FRAME, pipes STEELM"""
    if not parts: return
    H, W = M.shape; P = np.concatenate([[0., len(parts)], *[np.r_[k, np.asarray(p, float), np.asarray(A, float).ravel(), h] for k, p, A, h in parts]]); m, t, f, k, z = burin.trace(_wallkit, _wkphase, W, H, cam.row(), P, np.asarray(L, float), 14., amb, .5 / cam.mm * 36 / W); q = (m >= 0) & (z < Z)
    M[q] = np.where(m[q] == 0, PLATEM, B.STEELM); T[q] = t[q]; F[q] = f[q]; K[q] = k[q]; Z[q] = z[q]
PLATEM = B.TEAM                                                                   # no tea here: its number is free for the plates
PLATES = ((A_((4.14, 1.02, 1.42)), .40), (A_((4.14, .20, 1.42)), .40)); PIPE = (A_((4.06, .60, 1.93)), 1.45)
WALLF = np.array([(-1., 0, 0), (0, 1., 0), (0, 0, 1.)])                          # a plate on the wall: it looks into the room (-x)
def spun(ax, deg, A=WALLF): return A @ turn(unit(A_(ax, )), deg).T
def pieces(u):
    """the two plates and the pipe u seconds after it went off (u < 0: whole, on the wall). They go in straight lines and turn at one rate, for ever"""
    if u < 0: return [(0, p, WALLF, h) for p, h in PLATES] + [(1, PIPE[0], WALLF, PIPE[1])]
    a, b = PLATES; return [(0, a[0] + A_((-4.3, 1.05, .62)) * u, spun((.25, .35, 1.), 205 * u), a[1]), (0, b[0] + A_((-5.6, -1.75, .22)) * u, spun((.1, 1., .35), -290 * u), b[1]), (1, A_((4.05, .55, 1.93)) + A_((-3.1, -.30, .85)) * u, spun((.9, .1, .5), 160 * u), .52), (1, A_((4.06, 1.72, 1.93)) + A_((-.05, 0, -.03)), spun((1., 0, .2), -9), .33), (1, A_((4.05, -.52, 1.91)), spun((1., 0, -.3), 13), .33)]
@functools.lru_cache(1)
def _tear(): g = np.random.default_rng(12); a = np.linspace(0, 2 * math.pi, 48, endpoint=False); return np.r_[a, 2 * math.pi], (lambda r: np.r_[r, r[0]])(.50 + .16 * np.sin(2 * a + .6) + .13 * g.uniform(-1, 1, 48) + .10 * (np.arange(48) % 2) * g.random(48))
def wound(M, T, F, K, Z, cam, heat, grow=1.):
    """the hole in the right wall: black, torn edges, a line of F and E along them that goes dark (heat 1..0), soot round it. Before engraving"""
    H, W = M.shape; r = burin.rays(cam, W, H); q = (M == B.WALL) | (M == PLATEM); j, i = np.nonzero(q & (r[..., 0] > .05))
    if not len(j): return
    p = cam.eye + r[j, i] * Z[j, i][:, None]; k = p[:, 0] > 4.05; j, i, p = j[k], i[k], p[k]
    y, z = p[:, 1] - HIT[1], p[:, 2] - HIT[2]; a = np.arctan2(z, y) % (2 * math.pi); g, e = _tear(); R = np.interp(a, g, e) * grow; d = np.hypot(y, z * 1.25); hole = d < R; w = d - R; n = .5 + .5 * np.sin(a * 23 + 5 * np.sin(a * 5))
    s = np.clip(1.15 - w / (.55 * grow), 0, 1); T[j, i] *= 1 - .8 * s
    M[j[hole], i[hole]] = MAT('captain') + BOOT; T[j[hole], i[hole]] = 0.; K[j[hole], i[hole]] = -1
    for lim, reg in ((.060, 14), (.026, 15)):
        c = (np.abs(w) < lim * (.35 + .65 * n) * (.25 + .75 * heat)) & (n > 1 - 1.25 * heat); jj, ii = j[c], i[c]; M[jj, ii] = MAT('captain') + JACKET; T[jj, ii] = .97; K[jj, ii] = reg
def warmwall(M, T, F, K, Z, cam, k):
    """the right wall round the fire, lit by it: F, then E, then its own violet (the wall is a material that keeps its colours: here it is given another)"""
    H, W = M.shape; r = burin.rays(cam, W, H); q = (M == B.WALL) & (r[..., 0] > .05); j, i = np.nonzero(q)
    if not len(j) or k < .03: return
    p = cam.eye + r[j, i] * Z[j, i][:, None]; d = np.linalg.norm(p - HIT, axis=1); on = (d < 3.2) & (p[:, 0] > 3.2); j, i, d = j[on], i[on], d[on]; tw = 1.55 * k / (1 + (d / .80) ** 2.2); g = tw > .24; M[j[g], i[g]] = B.REDM; T[j[g], i[g]] = np.clip((tw[g] - .24) * 1.25, .02, .93); K[j[g], i[g]] = -1
def firefloor(M, T, K):
    """where the floor is lit by the fire it is warm: E in lines, F next to it"""
    q = (M == B.FLOOR) & (K == 14) & (T > .30); M[q] = B.VOIDM; T[q] = np.clip((T[q] - .30) * 1.15, .02, .90); K[q] = -1
def warmwall8(M, T, F, K, Z, cam, k):
    """warmwall() where REDM is taken: with TEAM"""
    q = M == B.REDM; warmwall(M, T, F, K, Z, cam, k); e = (M == B.REDM) & ~q; M[e] = B.TEAM
FIRE0 = dict(A5=0., A6=1.145, A7=3.545, A11=5.745, A8=6.745)                       # the fire's own seconds at the first frame of each shot: one fire through five of them
def firelevel(tf): return max(1.0 - .070 * tf, .25) * (.92 + .05 * math.sin(tf * 9.1) + .03 * math.sin(tf * 14.3 + 1.))      # it sputters slowly: quick flicker over the whole floor adds up to flashing
@functools.lru_cache(1)
def _sputter():
    """what goes on burning there: small bursts along the torn edge, one after another, each half a second of cloud. Nothing here weighs anything: the fire is lobes, not tongues"""
    g = np.random.default_rng(14); a_, e = _tear(); o = []; t = .10
    while t < 10.8:
        a = g.uniform(0, 2 * math.pi) if len(o) % 3 else g.uniform(3.5, 5.9); R = np.interp(a, a_, e) * g.uniform(.55, 1.02); z = g.uniform(.40, .66) * (1 - .055 * min(t, 6.7)) * math.exp(-.24 * max(t - 7.2, 0.)); p = HIT + A_((-.06, R * math.cos(a), R * math.sin(a) / 1.25)); o.append(X.Boom(100 + len(o), t, p, z, n=16, aim=(-1., .55 * math.cos(a), .55 * math.sin(a) + .15), cone=74., slow=g.uniform(.34, .50))); t += g.uniform(.06, .15) * (1 + .05 * t)
    return o
def burning(img, Z, cam, tf, k=1., linger=None):
    """the burning place on the wall tf seconds after it was hit. On the linear picture; it hides itself behind what is nearer. A burst is taken away while it still has fire in it: nobody sees that when others hide it; linger (seconds after the hit): those that would be taken away after that burn out by themselves"""
    for b in _sputter():
        end = b.t0 + 1.05 * b.slow
        if b.t0 <= tf and (tf <= end or linger is not None and end >= linger) and k > .05: b.draw(img, Z, cam, tf, sun=(-.4, -.3, .6), sunk=.3)
def comet5(img, Z, cam, b, d, m, t, r=.118, stretch=1., beads=True, seed=6, ball=True):
    """the burning thing in flight, as large as her head: a white heart; a sheath of lines, F inside and E outside, that begin before it and stream back; behind it, standing in the stopped air from the muzzle to it, sparks like beads on a thread. b: where, d: which way, m: where the thread begins, r: the sheath's radius in metres. On the linear picture"""
    H, W = Z.shape; f = W * cam.mm / 36; b, d, m = A_(b, float), unit(A_(d, float)), A_(m, float); e1 = unit(np.cross(d, (0, 0, 1.))); e2 = np.cross(e1, d); g = np.random.default_rng(seed); wm = W / 1920 * .55
    def line(P, w, reg, up=.06):
        v = P - cam.eye; z = v @ cam.f
        if z.min() < .05: return
        x, y = W / 2 + f * (v @ cam.r) / z, H / 2 - f * (v @ cam.u) / z; D = np.linalg.norm(v, axis=1); e = np.stack([np.gradient(x), np.gradient(y)], 1); l = np.linalg.norm(e, axis=1, keepdims=True) + 1e-9; nn = np.stack([-e[:, 1], e[:, 0]], 1) / l; h = np.maximum(w * f / z, 0)[:, None]; c = np.stack([x, y], 1); A, C_ = c + nn * h, c - nn * h; col = tuple(float(q) for q in burin.LIN[reg])
        for k in range(len(P) - 1):
            xi, yi = int(c[k, 0]), int(c[k, 1])
            if not (0 <= xi < W and 0 <= yi < H) or Z[yi, xi] < D[k] - up: continue
            if h[k, 0] < wm and h[k + 1, 0] < wm: cv2.line(img, (int(c[k, 0] * 16), int(c[k, 1] * 16)), (int(c[k + 1, 0] * 16), int(c[k + 1, 1] * 16)), col, 1, cv2.LINE_8, 4); continue
            cv2.fillConvexPoly(img, np.round(np.array([A[k], A[k + 1], C_[k + 1], C_[k]]) * 16).astype(np.int32), col, cv2.LINE_8, 4)
    if beads:                                                                     # each is left behind where the fire passed, and stays there
        far_ = float((b - m) @ d); gb = np.random.default_rng(31); ks = np.arange(0, 40); at_ = .075 + ks * .0605 + gb.uniform(-.012, .012, 40); of = gb.normal(size=(40, 2)); sz = np.where(ks % 4 == 2, 1.7, np.where(ks % 2 == 0, 1.05, .72)); P_ = [m + d * a + (e1 * o[0] + e2 * o[1]) * (.004 + .016 * min(max(far_ - a, 0) * 1.1, 1.)) for a, o in zip(at_, of)]; on = [k for k in ks if at_[k] < far_ - r * .55]
        if len(on) > 1:
            Q = A_([m + d * .02] + [P_[k] for k in on] + [b - d * r * .4]); s = np.linspace(0, len(Q) - 1, len(Q) * 5); line(np.stack([np.interp(s, np.arange(len(Q)), Q[:, i]) for i in range(3)], 1), np.full(len(s), .0021), 14)
        for k in on:
            p = P_[k]; (x, y), z = px(cam, p, W, H)
            if z < .05 or not (0 <= x < W and 0 <= y < H) or Z[int(y), int(x)] < np.linalg.norm(p - cam.eye) - .03: continue
            old_ = min((far_ - at_[k]) / .9, 1.); q = f / z * .0098 * sz[k] * (1 - .30 * old_) * (1 + .12 * math.sin(k * 2.1 + t * 5)); an = k * 1.3 + t * .4
            for ln_, wd, reg in ((3.3, .30, 14), (2.0, .52, 15)):
                for c_ in range(4): a_ = an + c_ * math.pi / 2; u = A_((math.cos(a_), math.sin(a_))); v = A_((-u[1], u[0])); L_ = q * ln_ * (1. if c_ % 2 == 0 else .62); cv2.fillConvexPoly(img, np.round(A_([A_((x, y)) + v * q * wd, A_((x, y)) + u * L_, A_((x, y)) - v * q * wd]) * 16).astype(np.int32), tuple(float(w) for w in burin.LIN[reg]), cv2.LINE_8, 4)
            cv2.circle(img, (int(x * 16), int(y * 16)), max(int(q * 16), 8), tuple(float(w) for w in burin.LIN[15]), -1, cv2.LINE_8, 4); cv2.circle(img, (int(x * 16), int(y * 16)), max(int(q * .62 * 16), 6), tuple(float(w) for w in burin.LIN[10 if old_ < .8 else 15]), -1, cv2.LINE_8, 4)
    if not ball: return
    s = np.linspace(0, 1, 20); hz = np.linalg.norm(b - cam.eye)
    for reg, n, r0, L0, wd in ((14, 150, 1.0, 1.0, .0052), (15, 120, .80, .74, .0056), (10, 46, .56, .46, .0050)):
        for i in range(n):
            a = g.uniform(0, 2 * math.pi); q = math.sqrt(g.random()); L = (g.uniform(.09, .19) if i % 5 else g.uniform(.20, .33)) * L0 * stretch; ph = g.uniform(0, 6.28); nn = e1 * math.cos(a) + e2 * math.sin(a); rr = r * r0 * (.55 + .45 * q); front = r * r0 * (1.02 - .55 * q * q)      # they begin on a cap before the heart, swell round it, and close behind it
            prof = np.interp(s, [0, .10, .24, .45, 1.], [q, .55 + .5 * q, .62 + .42 * q, .52 + .30 * q, .10 + .12 * q]); back = front - (front + L) * s ** 1.25; fl = .010 * np.sin(9 * s + ph - t * 3.4) * s
            line(b + d * back[:, None] + nn * (rr * prof)[:, None] + (e2 * fl[:, None] + e1 * (fl * .6)[:, None]), wd * np.interp(s, [0, .12, .35, 1], [.35, 1., .8, .05]) * g.uniform(.7, 1.25), reg, .16)
    (x, y), z = px(cam, b, W, H)
    if z > .05:
        R = r * .56 * f / z; j0, j1, i0, i1 = max(int(y - R) - 2, 0), min(int(y + R) + 3, H), max(int(x - R) - 2, 0), min(int(x + R) + 3, W)
        if j1 > j0 and i1 > i0:
            jj, ii = np.mgrid[j0:j1, i0:i1]; u = np.hypot(ii - x, jj - y) / R; th = np.arctan2(jj - y, ii - x); edge = 1 + .07 * np.sin(th * 7 + t * 2.) + .05 * np.sin(th * 13 - t * 3.1); h_ = (u < edge) & (Z[j0:j1, i0:i1] > hz - .10); img[j0:j1, i0:i1][h_] = burin.LIN[10]
def a5_cam(t):
    """150 degrees round them, on ones, the other way than in the first draft: from beyond her head (the barrel points at us, and what comes out of it), past her side, slow where she is a bridge and the fire stands over her face, to behind the captain's shoulder: from there it flies away from us, and the wall that it will hit is in the picture for a second before it does"""
    a = camline(t, (0, 152), (.6, 134), (1.2, 118), (1.8, 106), (2.4, 98), (2.9, 91), (3.3, 80), (3.65, 63), (4.0, 42), (4.3, 27), (4.75, 20), (5.6, 15.)); rad, h, z, mm, fw = keys_by(a, (15, (2.95, .10, 1.30, 27.5, 1.30)), (27, (2.9, .14, 1.28, 28.5, 1.15)), (43, (3.0, .16, 1.14, 30.5, .78)), (92, (3.12, .08, 1.08, 31.5, .74)), (115, (2.95, -.12, 1.09, 31, .84)), (160, (2.6, -.30, 1.14, 30, .86)))
    c = CP + E_ * fw + A_((0, 0, z)); r_ = math.radians(a); e = c + (-E_ * math.cos(r_) + R_ * math.sin(r_)) * rad + A_((0, 0, h)); return Cam(e, c, mm), a
def keys_by(x, *ks): X_ = [k[0] for k in ks]; return tuple(float(np.interp(x, X_, [k[1][i] for k in ks])) for i in range(len(ks[0][1])))
def shaken(cam, dx, dy, W=1920):
    """the camera knocked by so many pixels of a 1920 page"""
    f = 1920 * cam.mm / 36; return Cam(cam.eye, cam.eye + cam.f + cam.r * dx / f + cam.u * dy / f, cam.mm)
def jolt(u):
    """the room is struck once: the camera goes with it and swings back, heavily. No trembling: a camera that shakes at every frame makes every edge in the picture flash"""
    k = 24 * math.exp(-u * 4.2); return k * math.cos(u * 15.), -.7 * k * math.cos(u * 11. + .5)
A5T = dict(fly=1 / 24, pinch=2 / 24, brk=4 / 24, boom=.155)                      # after runs_again, seconds: one frame of flight, two of the pinch, two of the break, then the body
@functools.lru_cache(1)
def _boom5():
    r = C('runs_again'); t0 = r + A5T['boom']; bm = X.Boom(5, t0, HIT + A_((-.12, 0, 0)), 1.62, n=58, aim=(-1., 0, .18), cone=112., slow=.66); ch = X.Chunks(9, 54, t0, HIT + A_((-.1, 0, 0)), speed=(1.6, 8.5), size=(.05, .34), aim=(-1., 0, .12), cone=78., spread=.35, beams=.45, spin=3.2); sp = X.sparks(5, 190, t0, tuple(HIT + A_((-.15, 0, 0))), (3.5, 15.), (.14, .75), .0105, aim=(-1., 0, .1), cone=82.); return bm, ch, sp
@functools.lru_cache(1)
def _dust():
    """what lay on the ledges: along the desk, the sill of the window, the top of the pipe. Rows: place, the second it leaves, its way"""
    g = np.random.default_rng(51); n = 260; k = g.integers(0, 3, n); x = g.uniform(-3.2, 3.2, n); P = np.where((k == 0)[:, None], np.stack([x, 0 * x + 3.12, 0 * x + .87], 1), np.where((k == 1)[:, None], np.stack([x, 0 * x + 3.86, 0 * x + .97], 1), np.stack([0 * x + 4.0, g.uniform(-.9, 2.0, n), 0 * x + 1.99], 1))); D = np.linalg.norm(P - HIT, axis=1); V = (P - HIT) / D[:, None] * g.uniform(.5, 1.5, (n, 1)) + g.normal(size=(n, 3)) * .22 + (0, -.25, .45); return P, D / 16., V, g.uniform(.5, 1.6, n)
def dust(img, Z, cam, u):
    """the push of the air takes the dust off every ledge, the nearest first. On the linear picture"""
    if u <= 0: return
    P, t0, V, z = _dust(); H, W = Z.shape; s = np.maximum(u - t0, 0.); Q = P + V * ((1 - np.exp(-s * 2.2)) / 2.2)[:, None]
    for q, a, k in zip(Q, s, z):
        if not 0 < a < .95: continue
        (x, y), d = px(cam, q, W, H)
        if d < .2 or not (0 <= x < W and 0 <= y < H) or Z[int(y), int(x)] < np.linalg.norm(q - cam.eye) - .02: continue
        cv2.circle(img, (int(x * 16), int(y * 16)), int(max(W * .00055 * k * (1.15 - a), W * .0003) * 16), tuple(float(v) for v in burin.LIN[9 if a < .35 else 8 if a < .65 else 3]), -1, cv2.LINE_8, 4)
def star(img, Z, cam, p, r, seed=3, n=17, reg=10, near=.45):
    """a ragged star of bone behind the thing that breaks. Only where nothing stands before the wall"""
    H, W = Z.shape; (x, y), z = px(cam, p, W, H); f = W * cam.mm / 36 * r / z; g = np.random.default_rng(seed); q = []
    for i in range(2 * n): a = math.pi * i / n + g.uniform(-.05, .05); l = f * (g.uniform(.62, 1.25) if i % 2 == 0 else g.uniform(.26, .40)); q.append((x + l * math.cos(a), y - l * math.sin(a)))
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(A_(q) * 16).astype(np.int32)], 1, cv2.LINE_8, 4); m = (m > 0) & (Z > np.linalg.norm(A_(p) - cam.eye) - near); img[m] = burin.LIN[reg]; return m
def inward(img, Z, cam, p, r, n=11, seed=5, reg=15, k=1.):
    """the pinch: short ruled lines running into one point"""
    H, W = Z.shape; (x, y), z = px(cam, p, W, H); f = W * cam.mm / 36 / z; g = np.random.default_rng(seed)
    for i in range(n):
        a = 2 * math.pi * (i + g.uniform(-.3, .3)) / n; l0, l1 = f * r * g.uniform(.16, .30), f * r * g.uniform(.6, 1.25); u = A_((math.cos(a), -math.sin(a))); v = A_((-u[1], u[0])); w = f * .010 * k; c = A_((x, y)); cv2.fillConvexPoly(img, np.round(A_([c + u * l0, c + u * l1 + v * w, c + u * l1 - v * w]) * 16).astype(np.int32), tuple(float(q) for q in burin.LIN[reg]), cv2.LINE_8, 4)
    cv2.circle(img, (int(x * 16), int(y * 16)), int(f * .045 * 16 * k), tuple(float(q) for q in burin.LIN[10]), -1, cv2.LINE_8, 4)
def bitten(img, Z, cam):
    """the two plates and the pipe in black before the star, already broken: a bite out of where they met, the pipe with a corner in it"""
    H, W = Z.shape; q = lambda *p: np.round(A_([px(cam, A_(v), W, H)[0] for v in p]) * 16).astype(np.int32); m = np.zeros((H, W), np.uint8); x = 4.0
    cv2.fillPoly(m, [q((x, 1.46, 1.76), (x - .1, .98, 1.80), (x - .16, .80, 1.62), (x - .1, .92, 1.50), (x - .2, .74, 1.38), (x - .12, .90, 1.30), (x - .1, .82, 1.12), (x, 1.44, 1.06)), q((x, -.20, 1.72), (x - .12, .36, 1.80), (x - .2, .46, 1.66), (x - .12, .33, 1.55), (x - .22, .50, 1.40), (x - .14, .30, 1.28), (x - .16, .42, 1.14), (x, -.22, 1.02))], 1, cv2.LINE_8, 4)
    f = W * cam.mm / 36 / np.linalg.norm(HIT - cam.eye)
    for p in (((x, 2.05, 1.93), (x - .1, 1.20, 1.97), (x - .28, .84, 2.16)), ((x, -.85, 1.93), (x - .1, .02, 1.92), (x - .24, .36, 2.10))): cv2.polylines(m, [q(*p)], False, 1, max(int(.10 * f), 2), cv2.LINE_8, 4)
    h_ = (m > 0) & (Z > np.linalg.norm(HIT - cam.eye) - .8); img[h_] = burin.LIN[0]
def A5(t, W, H):
    r = C('runs_again'); s = min(t, r); run = max(t - r, 0); on = run <= 0; cam, an = a5_cam(t); br = .012 * math.sin(s * .9); BM, CH, SP = _boom5(); bu = t - BM.t0; v = sm(.36, 1.12, run); wave = sm(.18, .42, run) * math.exp(-max(run - .42, 0) * 1.1)      # v: she comes up; wave: the push of the air has reached them
    fr = int(round(run * 24 - .5)) if not on else -1; pinch, brk = 1 <= fr <= 2, 3 <= fr <= 4                                   # frames after runs_again: 0 it flies, 1 2 the pinch, 3 4 the break
    if bu > 0: cam = shaken(cam, *jolt(bu))
    cap_ = pz('captain', CP - E_ * .10 * wave, frame(E_), STAND, A5CAP, look=AP + E_ * .5 + (0, 0, 1.05 + .3 * v), turnmax=60, tails=.8 + br + .9 * wave, gripr=.5, gripl=.5, handr=(.10, .98 - .10 * v, 1.27 + .13 * v), act=dict(lid=.95, browin=-1.6, knit=2.2, part=1.5, jaw=2., kp=.62, amb=.10, gaze=tuple(AP + E_ * .5 + (0, 0, 1.1)))); m, f = muzzle(cap_); b0 = a5_ball(s, m) + A_((0, 0, .035))
    face = dict(fall=.72, down=(.10, .42 - 1.0 * wave, .72), loose=1.15 + .5 * wave, lid=.80, gaze=tuple(b0 if on else cap_['H'])); k = .94 + .06 * min(s / 2.9, 1); ali = fight_her(k, act=face)
    if not on: h0 = ali['handL'][0]; o, X_ = cap_['handR']; ali = fight_her(k - .62 * v, at=AP + R_ * .36 * v, act=face, pelvis=(0, -46 + 30 * v, 26 * v), chest=(-5 + 10 * v, -68 + 50 * v, 30 * v), handl_w=h0 * (1 - v) + (o - X_[1] * .10 - X_[2] * .02) * v)
    way_ = HIT - b0; bf = b0 + way_ * min(max(fr, 0) * .5 + .42, 1.) if not on else b0; fly = fr == 0; bp, bq, bk = BM.light(t); ab = max(bu - .55, 0); keepon = .55 * min(max(bu, 0) * 4, 1.) * firelevel(bu) if bu > 0 else 0.
    L = [light(1, (.2, 5.6, 2.9), 1.0 if on else .55, 3, 3.2)] + ([firelight(b0, 1.65, 1.3)] if on else [firelight(bf, 2.2, 1.6)] if fly else []) + ([light(1, tuple(HIT + A_((-.35 - .5 * min(max(bu, 0) * 3, 1.), 0, .12))), 7.5 * max(bq, .42 * keepon) if bu > 0 else 5.5, 15 if (brk or 0 < bu < .17) else 14, 2.9)] if brk or bu > 0 else [])
    u_ = max(bu, 0.) if bu > 0 else -1.; parts = pieces(u_ if not brk else -1.) if not brk else []
    def over(img, Z, c):
        if on: lock5(img, Z, c, ali, b0, s, push=(.105, .125)); comet5(img, Z, c, b0, a5_way(m), m + A_((0, 0, .035)), s)
        elif fly: comet5(img, Z, c, b0, a5_way(m), m + A_((0, 0, .035)), s, ball=False); comet5(img, Z, c, bf, way_, b0, t, stretch=5.5, beads=False)
        elif pinch: inward(img, Z, c, HIT + A_((-.08, 0, 0)), .95 * (1.25 - .4 * (fr - 1)), k=1.5 - .5 * (fr - 1))
        elif brk: star(img, Z, c, HIT, 1.55 + .25 * (fr - 3), seed=3 + fr); bitten(img, Z, c)
        if bu > 0:
            Z0 = Z.copy(); dust(img, Z, c, bu); BM.draw(img, Z, c, t, sun=(-.3, .8, .5), sunk=.5); burning(img, Z0, c, bu, linger=.80); CH.draw(img, Z, c, t, fire=BM, sun=((0, 1, .4), .30)); SP.draw(img, Z, c, t)
    keep = [f_ for i, f_ in enumerate(B.floaters(16. + run * 1.2)) if i in (0, 1, 2, 5, 6) and not (i == 2 and an > 75)]
    if not on: keep = [np.r_[q[:1], q[1:4] + A_((-1.5, -.1, .15)) * max(run - .25, 0), q[4:]] for q in keep]                # what hung in the air goes with it
    hot = (('at', b0, 1.55, .97, 15, .10),) if on else (('at', bf, 1.9, .97, 15, .10),) if fly else (rim(cam, (1., .1, .35), .97, 14 if bu > .16 else 15, .30),) if bu > 0 else ()
    def extra(M, T, F, K, Z, c):
        firecut(M, T, F, K, Z, c); kit(M, T, F, K, Z, c, parts, L)
        if bu > 0: wound(M, T, F, K, Z, c, math.exp(-max(bu - .2, 0) * .7), sm(-.02, .06, bu))
        if on or fly:
            bend_light(M, T, F, K, Z, c, b0 if on else bf, .95 * sm(96, 110, an) if on else 0.); collar(M, T, K, Z, c, ali, b0 if on else bf); dark_head(M, T, K, Z, 1 - .25 * sm(28, 46, an), 1 - sm(28, 46, an), an < 74); barrel(M, T, K, Z, c, m, sm(118, 135, an))
        else:
            q = M >= 32; hr = (M == MAT('alison') + HAIR) | (M == ACT['alison'] + 8)
            if pinch: T *= .40; T[q] = 0.
            elif brk: T[q] = 0.; T[~q] *= .55
            else:
                T[q & ~hr] *= .35; K[q & ~hr] = -1; T[hr] = np.maximum(T[hr], .80); g_ = math.exp(-max(bu - .15, 0) * 1.6); n = M.shape[1] * (.0014 + .0026 * g_); thin(M, T, K, Z, q & ~hr, -n, 15 if bu < .42 else 14, .97, .25, MAT('captain') + JACKET); e_ = (M == PLATEM) | (M == B.STEELM); thin(M, T, K, Z, e_, n * .8, 14, .97, .3)
            if not pinch: warmwall(M, T, F, K, Z, c, max(bq, .45 * keepon) if bu > 0 else .8)
    return B.shot(cam, [cap_, ali], t, W, H, L=L, things=[held(cap_, B.FLARE, 0, 1.25), B.grille(), *keep], sky=B.outside(3. + run * .8), over=over, extra=extra, amb=.03, ramps={B.WALL: [0, 0, 1, 1, 2], B.FLOOR: [0, 0, 1, 2, 14, 15], B.FRAME: [0, 0, 0, 1], B.DESK: [0, 0, 1, 2], PLATEM: [0, 1, 2, 3, 8], B.REDM: [2, 14, 14, 15]}, rims=(rim(cam, (-.2, 1, .45), .95, 3, .35 - .15 * (run > 0)), *((rim(cam, (.1, 1, .5), .93, 9, .66),) if on else ())) + hot)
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
    t = o + 22 + 2 * HD.N
    if P.shape[0] > t:                                                           # A7: a bone where no bone should be, and the cloth drawn tight over its end: a blunt point, the folds run to it
        a = o + 3; q = cap(x, y, z, P[a], P[a + 1], P[a + 2], P[t], P[t + 1], P[t + 2], .033, .0062)
        if q < .06:
            X, Y, Z = x - P[t], y - P[t + 1], z - P[t + 2]; bx, bz = P[t] - P[a], P[t + 2] - P[a + 2]; h = math.sqrt(bx * bx + bz * bz) + 1e-9; bx /= h; bz /= h; r = math.sqrt(X * X + Y * Y + Z * Z); q += .0017 * math.sin(8 * math.atan2(Y, -X * bz + Z * bx)) * min(r / .030, 1.) * math.exp(-(r / .062) ** 2)
            h = max(.028 - abs(d - q), 0.) / .028; d = min(d, q) - h * h * .0070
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
def armlight(lv, key=1.): return [light(1, (-.30, -.42, .55), 2.6 * key, -1, .60), light(1, (.86, -.34, .10), 7.0 * lv, 14, .62), light(1, (.1, -.4, -.5), .6, 3, .5)]      # from the right the fire on the wall (A5 to A8)
ONRINGS = (68.3, 1., 41.3, -6., 3.5)                                              # her thumb laid on the rings (outer radius .0547): every bone .5 to 2 mm above them; it went through them, 20 mm deep
def her_grip(x, roll=0., r=.0545, open_=0., y=.0): n = A_((0, math.cos(roll), math.sin(roll))); return HD.pose(**HD.on_bar(A_((x, y, 0.)), A_((1., 0, 0)), n, r=r, right=False, open_=open_, thumb=ONRINGS), fore=(-.15, -.55, -.85), forelen=.24)
def inked(M, T, Z):
    """A6, A7: her white hand on white rings: a black line round it wherever a ring is behind it"""
    n = int(M.shape[1] * .0014) * 2 + 1; z = cv2.erode(np.where((M >= HANDM) & (M < CAPH), Z, 9.).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))); T[(M == RINGM) & (z < 8) & (Z > z - .002)] = 0.
def cap_hand(at, f=(1, -.05, 0), up=(0, 0, 1)): kw = HD.on_bar(A_(at, float), unit(up), unit((0, 1, .05)), r=.017, right=True); return HD.pose(**kw, thick=1.08, fore=tuple(unit(up) * .1 - unit(f)), forelen=.10)
A6X = lambda: ((-.1, .175), (.18, .150), (C('ring1') + .12, .050), (C('ring1') + .22, .042), (C('ring2') + .12, -.034), (C('ring2') + .22, -.042), (C('ring3') + .14, -.140), (C('ring3') + .26, -.150), (C('holds_arm'), -.215))      # where her fingers are along the arm: three pulls
@functools.lru_cache(1)
def _passed():
    """when her fingers pass each ring"""
    t = np.linspace(-.1, clock.dur('A6') if hasattr(clock, 'dur') else 2.4, 900); x = np.array([keys(q, *A6X()) for q in t]); return [float(t[np.argmax(x < q + .034)]) if (x < q + .034).any() else 99. for q in XS]
def A6(t, W, H):
    tt = two(t); h = C('holds_arm'); x = keys(tt, *A6X()); tch = sm(.0, .30, tt); R0 = []; ts = _passed(); lv = firelevel(FIRE0['A6'] + tt)
    for i, q in enumerate(XS): s = tt - ts[i]; an = 5.2 * (1 - math.exp(-s * 1.7)) if s > 0 else 0.; R0.append((q, 0, 0, 1, 0, 0, an + i * .37, 0))
    P = armP(R0, (-.30, 0, .0), (-.03, 0, 0), (.16, 0, 0), her_grip(x, roll=-.25, open_=.6 * (1 - tch) + .05), cap_hand((.262, .0, -.012)), AR.put((.262, 0, -.012), (1, 0, 0), (0, 0, 1), 1.12))
    cam = Cam((-.02, -.92, .13), (-.02, 0, .012), 60 - 2 * tt); L = armlight(lv)
    def extra(M, T, F, K, Z, c):
        r = burin.rays(c, M.shape[1], M.shape[0]); X_ = c.eye[0] + r[..., 0] * Z
        for i, q in enumerate(XS):
            s = tt - ts[i]; a = math.exp(-s * 3.2) if s >= 0 else 0.
            if a > .03: k = (M == RINGM) & (np.abs(X_ - q) < .0125); T[k] = np.minimum(T[k] * (1 + 1.4 * a) + .42 * a, .999)
        inked(M, T, Z)
    return armshot(cam, P, L, W, H, extra=extra)
def broken7(bend=-70., low=0., opened=.75, hers_open=0., out=0.):
    """the arm with a corner in it, as it stands before us in the break and after it: elbow, corner, wrist, her hand on it, his hand hanging. low: how far it has sunk (m); out 0..1: she has let go"""
    b = math.radians(bend); co = A_((.012, .10 * low, .030 - low)); e1 = unit((1, 0, .16)); d = A_((math.cos(b) * e1[0] - math.sin(b) * e1[2], 0, math.sin(b) * e1[0] + math.cos(b) * e1[2])); d = A_((d[0], 0, d[2])); wr = co + d * .175; el = co - e1 * .55
    ho = co - e1 * (.155 + .06 * out) + A_((-.02, -.10, -.08)) * out; n = A_((0, math.cos(-.25), math.sin(-.25))); hers = HD.pose(**HD.on_bar(ho, e1, n, r=.041, right=False, open_=hers_open), fore=(-.35, -.35, -.85), forelen=.24); kw = HD.on_bar(wr + d * .085, unit((-d[2], 0, d[0])), unit((0, 1, .05)), r=.030, right=True, open_=opened); caps = HD.pose(**kw, thick=1.12, fore=tuple(-d), forelen=.022); return el, co, wr, hers, caps, e1, d
BONE7 = (.047, .038)                                                              # where the end of the bone is, from the middle of the corner: along the arm, and out of it (m)
def a7_rings(s, co, e1, d, u):
    """s: seconds after the break, u: after rings_go. First they sit on the broken arm, on both sides of the corner, loose and askew; then like a spring let go"""
    g = np.random.default_rng(8); o = []; on = [(co - e1 * (.022 + .0225 * i), e1) for i in range(4)] + [(co + d * (.040 + .0205 * i), d) for i in range(7)]; n = 11 if u < 0 else 24
    for i in range(24):
        p0, a0 = on[i % 11]; v = A_((g.uniform(-.5, 1.1), g.uniform(-1.5, .5), g.uniform(-.55, .95))) * g.uniform(.5, 1.25); k = g.uniform(.8, 1.7); ax = unit(g.normal(size=3)); w = g.uniform(6, 15); tl = g.uniform(4, 13); of = g.normal(size=3) * .0032
        if i >= n: continue
        sh = 1 + .8 * math.exp(-s * 5) * math.sin(s * 47 + i * 1.9); a0 = turn(unit(np.cross(a0, ax)), tl * sh) @ a0; p0 = p0 + of * sh
        if u < 0: o.append((*p0, *a0, i * .37 + .8 * math.exp(-s * 4) * math.sin(s * 31 + i), 0)); continue
        q = 1 - math.exp(-u * k * 2.2); p = p0 + v * q / k * .62; a = turn(ax, math.degrees(w * (1 - math.exp(-u * 1.1)))) @ a0; o.append((*p, *a, i * .37 + u * w, 0))
    return o
def oval_(im, c, a, b, an, th, col=0):
    """a ring as an ellipse, seen aslant: shares of the picture's width"""
    w = im.shape[1]; cv2.ellipse(im, (int(c[0] * w), int(c[1] * w)), (int(a * w), int(b * w)), an, 0, 360, tuple(float(q) for q in burin.LIN[col]), max(1, int(th * w)), cv2.LINE_8)
def CAM7(k): return Cam((.012 + .02 * k, -.92 - .05 * k, -.030), (.012 + .02 * k, 0, -.054 + .012 * k), 47 - 4 * k)
def impact(W, H):
    """the break itself: her hand and the forearm with a corner in it, one black shape on bone; six rings just leaving"""
    el, co, wr, hers, caps, e1, d = broken7()
    P = armP([], el, co, wr, hers, caps, AR.put((9, 9, 9), (1, 0, 0), (0, 0, 1), .01)); cam = CAM7(0.)
    def extra(M, T, F, K, Z, c): M[M >= 0] = SLEEVE; T[:] = 0.
    def over(img, Z, c):
        w, h = img.shape[1], img.shape[0]; q = [px(c, co + A_(v), w, h)[0] for v in ((-.036, 0, .010), (.050, 0, .036), (.036, 0, -.042))]; cv2.fillPoly(img, [np.round(A_(q) * 16).astype(np.int32)], tuple(float(v) for v in burin.LIN[0]), cv2.LINE_8, 4)      # the corner is a corner
        for c_, a, b, an in (((.560, .062), .040, .015, -28), ((.665, .125), .042, .024, 24), ((.735, .235), .041, .013, 66), ((.705, .365), .042, .028, -14), ((.450, .050), .039, .011, 8), ((.840, .160), .043, .030, -48)): oval_(img, c_, a, b, an, .0115)
    return armshot(cam, P, L6, W, H, extra=extra, bg=9, over=over)
def A7(t, W, H):
    """it holds, it bends, it breaks: two frames of a black arm with a corner in it, on bone; eight frames of the same arm in its own colours, the rings still on both sides of the corner; then they go everywhere"""
    tt = two(t); b = C('break'); s = tt - b; k = sm(b - .22, b - .04, tt); lv = firelevel(FIRE0['A7'] + tt); L = armlight(lv, .92)
    if 0 <= s < .07: return impact(W, H)
    if s < 0:
        an = math.radians(-9 * k); co = A_((-.03, 0, .014 * k)); wr = co + A_((math.cos(an), 0, -math.sin(an))) * .19; el = A_((-.30, 0, -.02 * k)); d = unit(wr - co); e1 = unit(co - el); R0 = [(*(co + (d if q > -.03 else e1) * (q + .03)), *(d if q > -.03 else e1), 5.2 + i * .37, 0) for i, q in enumerate(XS)]
        P = armP(R0, el, co, wr, her_grip(-.215, roll=-.25), cap_hand(wr + d * .10 + A_((d[2], 0, -d[0])) * .012, f=unit(d + A_((0, -.07, 0))), up=unit(A_((d[2], 0, -d[0])) * -1)), AR.put(wr + d * .10, d, unit(A_((-d[2], 0, d[0]))), 1.12)); cam = Cam((-.02, -.92, .13), (-.02, 0, .012), 55)
        return armshot(cam, P, L, W, H, extra=lambda M, T, F, K, Z, c: inked(M, T, Z))
    u = tt - C('rings_go'); q = max(u, 0.); go = sm(.0, .5, u); el, co, wr, hers, caps, e1, d = broken7(-70 - 5 * math.exp(-s * 6) * math.cos(s * 30) - 9 * go, .015 * s + .030 * go, .75 + .1 * go, .85 * go, go)
    P = armP(a7_rings(s, co, e1, d, u), el, co, wr, hers, caps, AR.put(wr + d * .15 + A_((.075, -.03, .015)) + A_((.10, -.06, -.02)) * s, unit(A_((.75, -.2, -.65))), unit(A_((.5, .3 * s, .75))), 1.12)); cam = CAM7(min(max(tt - b - .1, 0) / 1.8, 1.)); P = np.r_[P, co + e1 * BONE7[0] + A_((-e1[2], 0, e1[0])) * BONE7[1]]
    def extra(M, T, F, K, Z, c):
        tip = P[-3:]; (x_, y_), z_ = px(c, tip, M.shape[1], M.shape[0]); r_ = int(.10 * M.shape[1] * c.mm / 36 / z_); S = slice(max(int(y_) - r_, 0), int(y_) + r_), slice(max(int(x_) - r_, 0), int(x_) + r_)      # the folds run to the end of the bone: black wedges, wide in the middle, nothing at the point
        v = c.eye + burin.rays(c, M.shape[1], M.shape[0])[S] * Z[S][..., None] - tip; r_ = np.linalg.norm(v, axis=-1); ax = unit(tip - co); s_ = np.sin(8 * np.arctan2(v[..., 1], -v[..., 0] * ax[2] + v[..., 2] * ax[0])); k_ = np.clip((-s_ - .30) / .30, 0, 1) * np.clip((r_ - .006) / .016, 0, 1) * np.clip((.078 - r_) / .036, 0, 1); T[S] = np.where(M[S] == SLEEVE, T[S] * (1 - .92 * k_), T[S])
        w = np.full(M.shape, -5, K.dtype); n = M.shape[1] * .0017; q_ = (M == SLEEVE) | ((M >= CAPH) & (M < 13)); thin(M, T, w, Z, q_, -n, 14, .97, .5); e_ = w == 14; M[e_] = RINGM; K[e_] = 14; T[e_] = .97
        w[:] = -5; thin(M, T, w, Z, M == SLEEVE, n * .9, 9, .75, .9); e_ = (w == 9) & (K != 14); M[e_] = RINGM; K[e_] = -1; T[e_] = .62; inked(M, T, Z)
    return armshot(cam, P, L, W, H, extra=extra)
# ------------------------------------------------------------------ A11: from the grille, looking down
A11C = A_((.30, .80, 1.02)); A11E = B.VAT + B.VN * .05                             # the captain's chest, and the lens behind the slats
def mane(img, Z, cam, h, u, t, size=1., n=150, seed=9, close=0.):
    """her hair seen from in front while she flies at the lens: a red star round her head, every seventh strand black. h: her head, u: the way she flies. close 0..1: the strands bend in over the middle, until there is only red. On the linear picture"""
    H, W = Z.shape; f = W * cam.mm / 36; g = np.random.default_rng(seed); e1 = unit(np.cross(u, (0, 0, 1.))); e2 = np.cross(e1, u); s = np.linspace(0, 1, 16); hz = np.linalg.norm(h - cam.eye)
    for i in range(n):
        a = 2 * math.pi * (i * .381966 % 1.) + g.uniform(-.1, .1); L = (g.uniform(.24, .46) if i % 4 else g.uniform(.46, .80)) * size; ph, b = g.uniform(0, 6.28), g.uniform(-1, 1); w0 = g.uniform(.013, .026); nn = e1 * math.cos(a) + e2 * math.sin(a); tt = np.cross(u, nn); blk = i % 6 == 3
        r0 = .088 + .03 * g.random(); out = r0 + L * s; back = -(.02 + .42 * L * s ** 1.4) + close * .55 * s ** .8; out = out * (1 - close * s * .35); P = h + nn * out[:, None] + u * back[:, None] + tt * ((.10 * b * s + .030 * np.sin(5 * s + ph - 9 * t) * s) * size)[:, None]
        v = P - cam.eye; z = v @ cam.f; ok = z > .06
        if ok.sum() < 3: continue
        k1 = len(ok) if ok.all() else int(np.argmin(ok)); 
        if k1 < 3: continue
        P, v, z, q = P[:k1], v[:k1], z[:k1], s[:k1]; x, y = W / 2 + f * (v @ cam.r) / z, H / 2 - f * (v @ cam.u) / z; wd = w0 * np.interp(q, [0, .25, .7, 1], [.8, 1.1, .7, .06]) * f / z * (.5 if blk else 1.); e = np.stack([np.gradient(x), np.gradient(y)], 1); l = np.linalg.norm(e, axis=1, keepdims=True) + 1e-9; m = np.stack([-e[:, 1], e[:, 0]], 1) / l; c = np.stack([x, y], 1); A, C_ = c + m * wd[:, None], c - m * wd[:, None]; D = np.linalg.norm(v, axis=1)
        for k in range(len(P) - 1):
            q_ = np.array([A[k], A[k + 1], C_[k + 1], C_[k]])
            if q_[:, 0].max() < 0 or q_[:, 0].min() > W or q_[:, 1].max() < 0 or q_[:, 1].min() > H: continue
            xi, yi = int(min(max(c[k, 0], 0), W - 1)), int(min(max(c[k, 1], 0), H - 1))
            if Z[yi, xi] < D[k] - .03 - .5 * close: continue
            q_ = np.clip(q_, -3e4, 3e4); mid = q_.mean(0); cv2.fillConvexPoly(img, np.round(q_ * 16).astype(np.int32), tuple(float(w) for w in burin.LIN[0 if blk else 13]), cv2.LINE_8, 4)
            if not blk:                                                           # a black cut along one side of every strand: lines, not a red patch
                lw = max(W * .0011, .10 * wd[k]); a_, b_ = A[k], A[k + 1]; cv2.line(img, tuple(int(v) for v in np.clip(a_, -3e4, 3e4) * 16), tuple(int(v) for v in np.clip(b_, -3e4, 3e4) * 16), tuple(float(w) for w in burin.LIN[0]), max(1, int(round(lw))), cv2.LINE_8, 4)
def brush(img, cam, h, t, n=74, seed=19):
    """the last two frames of A11: her hair goes over the lens. Red, with long black cuts that run together where her face was"""
    H, W = img.shape[:2]; (x, y), z = px(cam, h, W, H); x, y = (x, y) if z > .03 and abs(x - W / 2) < W / 3 and abs(y - H / 2) < H / 2 else (W * .5, H * .45); g = np.random.default_rng(seed); img[:] = burin.LIN[13]; q = (t - .90) * 9.; s = np.linspace(0, 1, 12)
    for i in range(n):
        a = 2 * math.pi * (i * .381966 % 1.) + g.uniform(-.08, .08); r0, r1 = W * g.uniform(.03, .30) * (1.1 - .5 * min(q, 1.)), W * g.uniform(.50, .85); tw = g.uniform(.10, .55) + .22 * q; rr = r0 + (r1 - r0) * s; an = a + tw * (1 - s) ** 1.6; X_, Y_ = x + rr * np.cos(an), y + rr * np.sin(an); w = W * g.uniform(.0014, .0075) * np.sin(np.pi * np.clip(s * .72 + .02, 0, 1)); e = np.stack([np.gradient(X_), np.gradient(Y_)], 1); e /= np.linalg.norm(e, axis=1, keepdims=True); m = np.stack([-e[:, 1], e[:, 0]], 1); c = np.stack([X_, Y_], 1); cv2.fillPoly(img, [np.round(np.concatenate([c + m * w[:, None], (c - m * w[:, None])[::-1]]) * 16).astype(np.int32)], tuple(float(v) for v in burin.LIN[0]), cv2.LINE_8, 4)
def rings11(t):
    """the captain's rings between the lens and him: near ones large, all of them only drifting"""
    g = np.random.default_rng(23); u = unit(A11C - A11E); e1 = unit(np.cross(u, (0, 0, 1.))); e2 = np.cross(e1, u); o = []
    for i in range(26):
        d = .55 + 3.4 * (i / 25) ** 1.25; a = i * 2.4 + g.uniform(-.4, .4); q = (.20 + .55 * g.random() ** .7) * (.55 + .36 * d); v = g.normal(size=3) * .10; w = g.normal(size=3); p = A11E + u * d + (e1 * math.cos(a) + e2 * math.sin(a) * .62) * q + v * t; ax = turn(unit(w), 70 * t * (1 if i % 2 else -1) + i * 40) @ unit(g.normal(size=3)); o.append((*p, *ax, .043 + .003 * (i % 3), .0085))
    return np.array(o)
def A11(t, W, H):
    """she comes straight up at us, off his chest: the hair first. On ones"""
    go = C('leaps'); u = unit(A11E - A11C); D = np.linalg.norm(A11E - A11C); kn = sm(go - .01, go + .15, t); dip = .5 * sm(0, go, t) * (1 - kn); fl = max(t - go - .04, 0.); far_ = .16 + 2.02 * fl + .30 * fl * fl; cam = Cam(A11E - A_((0, 0, .0)), A11C + A_((.10, -.05, -.30)), 20.5); tf = FIRE0['A11'] + t; lv = firelevel(tf)
    p = A11C + u * far_ + A_((0, 0, .03 * math.sin(t * 6))); fw = unit(-cam.u - u * (u @ -cam.u)); fw = unit(fw + .25 * np.cross(u, fw)); up_ = sm(go + .10, go + .42, t)
    q = dict(hips=(0, -.12 * (1 - kn), (-.40 - .06 * dip) * (1 - kn)), chest=(10 * (1 - up_) - 4, 16 * (1 - kn) - 4 * kn - 22 * up_, 0), footr=(.10, .10 * (1 - kn), 0, 4, 34 * kn), footl=(-.10, .12 * (1 - kn) + .20 * kn, .16 * kn, 4, 36 * kn), handr=tuple(A_((.44, .30, .95)) * (1 - kn) + A_((.58, -.10, 1.18)) * kn), handl=tuple(A_((-.42, .34, .98)) * (1 - kn) + A_((-.54, -.16, 1.24)) * kn), curlr=.12, curll=.12, head=(0, 14 - 76 * up_, 0))
    te = sm(.36, .60, t)                                                       # she works, and she likes it: teeth
    act = dict(lid=1.05 + .06 * te, browin=-1.2 - 1.2 * te, knit=1.4 * te, gaze=tuple(A11E), fall=.55, loose=1.1, down=(0, -.6, -.7), kp=.75, amb=.10, part=1.0 + 6.4 * te, jaw=1.2 * te, stretch=4.6 * te, corner=.10 * te, cheek=.35 * te, teeth=2. * te); her = pose('alison', p, frame(fw, u), act=act, **q); dh = min((A11E - her['H']) @ u, .372 + max(.7917 - t, 0.) * 2.85 - max(t - .7917, 0.) * .42); p = p + (A11E - u * max(dh, .10) - her['H'] - cam.u * .045 * dh) * sm(go, go + .22, t); her = pose('alison', p, frame(fw, u), act={**act, 'down': tuple(her['Hx'] @ unit(-u + fw * -.35))}, **q); her['float'] = 1.      # her head stays on the line to the lens, and comes at a speed of its own
    s = max(t - go, 0.); hit = sm(0., .22, s); cu = unit(A_((-.18 - .30 * hit, .04, 1.))); cf = unit(A_((1., -.10, .30))); cc = A11C - u * 1.7 * s * (1 - .25 * s) - A_((0, 0, .02)); b2 = lambda a, b: tuple(np.asarray(a, float) * (1 - hit) + np.asarray(b, float) * hit)      # struck in the chest: he folds, hands and feet stay behind, toward us
    cap_ = pose('captain', cc - cu * 1.44, frame(cf - cu * (cf @ cu), cu), handr=b2((.50, .30, 1.25), (.52, .62, 1.50)), handl=b2((-.52, .34, 1.30), (-.60, .56, 1.62)), elbr=(1, -.3, -.4), elbl=(-1, -.3, -.4), curlr=.15, curll=.1, hips=b2((0, 0, -.04), (0, -.10, .02)), pelvis=b2((0, 0, 0), (4, -26, 0)), chest=b2((0, -8, 0), (0, 20, 0)), head=(0, 6, 0), footr=b2((.14, .10, .02, 10, 4), (.30, .62, .52, 14, -30)), footl=b2((-.15, .02, .06, 12, 10), (-.26, .46, .70, 14, -24)), broken=1., rings=0, tails=1.1, look=A11E, turnmax=70, gripr=.2, gripl=.2, act=dict(jaw=9., part=4., browin=3., wide=1.3, kp=.8, amb=.10))
    base = cam.eye + (cam.f * math.cos(.50) - cam.u * math.sin(.50)) * 1.55; L = [light(1, tuple(base + cam.f * .9 - cam.u * .1), 3.4 * lv, 14, 1.9), light(1, (.2, 5.6, 2.9), 1.0, 3, 3.2), light(1, tuple(A11C + A_((-.4, -1.5, 1.6))), .8, 3, 1.6)]
    face_, clear = [], []                                                      # clear: the depths without the rings: her hair goes over them, or they bite steps out of it
    def extra(M, T, F, K, Z, c):
        firecut(M, T, F, K, Z, c); a_ = ACT['alison']; face_.append((M >= a_) & (M < a_ + 16) & (M != a_ + 8)); clear.append(np.where(M == B.STEELM, 99., Z).astype(Z.dtype)); q_ = M >= 32; hr = (M == MAT('alison') + HAIR) | (M == ACT['alison'] + 8); T[hr] = np.maximum(T[hr], .86)
        body = q_ & ~hr & (M < 176); T[body & (K != 14)] *= .55; n = M.shape[1] * .0017; thin(M, T, K, Z, body, n, 14, .97, -.8)
    def over(img, Z, c):
        for i, (dx, dz) in enumerate(((-.62, .16), (-.18, .0), (.30, .10), (.72, .22), (.05, -.25))): 
            for b in _under(i): b.draw(img, Z, c, tf, sun=(-.4, -.3, .6), sunk=.3) if b.t0 <= tf <= b.t0 + .80 * b.slow else None
        SP11.draw(img, Z, c, t)
        if t > .90: brush(img, c, her['H'], t)                                    # the red has covered the lens
        else: f_ = face_[-1]; keep = img[f_].copy(); mane(img, clear[-1], c, her['H'] - u * .02, u, t, .34 + .80 * sm(go + .02, .70, t)); img[f_] = keep      # no strand before her face
        h, w = img.shape[:2]; g = np.random.default_rng(3); x = np.linspace(-.02, 1.02, 40); y = .955 - .030 * np.abs(np.sin(np.arange(40) * 1.9)) - .055 * g.random(40) ** 2 * (np.arange(40) % 3 == 0); cv2.fillPoly(img, [np.round(A_([*zip(x * w, y * h), (1.02 * w, 1.05 * h), (-.02 * w, 1.05 * h)]) * 16).astype(np.int32)], tuple(float(q) for q in burin.LIN[0]), cv2.LINE_8, 4)      # the torn wall under us
        for a, b, c_, d in ((-.02, -.02, .075, .050),): cv2.fillPoly(img, [np.round(A_([(0, 0), (w, 0), (w, d * h), (0, c_ * h)]) * 16).astype(np.int32)], tuple(float(q) for q in burin.LIN[0]), cv2.LINE_8, 4); cv2.line(img, (0, int(c_ * h * 16)), (int(w * 16), int(d * h * 16)), tuple(float(q) for q in burin.LIN[3]), max(1, int(.0022 * w)), cv2.LINE_8, 4)      # a slat over our eyes
    return B.shot(cam, [cap_, her], t, W, H, L=L, things=[], hoops=rings11(t), sky=B.outside(3. + t), over=over, extra=extra, amb=.03, ramps={B.WALL: [0, 0, 1, 1, 2], B.FLOOR: [0, 0, 1, 2, 14, 15], B.FRAME: [0, 0, 0, 1], B.DESK: [0, 0, 1, 2]}, rims=(rim(cam, (-.2, 1, .45), .95, 3, .35),))
@functools.lru_cache(8)
def _under(i):
    """the fire just under the lens (A11): small bursts, one after another, along the lower edge of the picture"""
    cam = Cam(A11E, A11C + A_((.10, -.05, -.30)), 20.5); g = np.random.default_rng(40 + i); o = []; t = FIRE0['A11'] - 1.2 + .1 * i
    while t < FIRE0['A11'] + 1.1: o.append(X.Boom(300 + 20 * i + len(o), t, cam.eye + (cam.f - cam.u * g.uniform(.50, .60) + cam.r * ((-.75, -.36, .02, .40, .80)[i] + g.uniform(-.1, .1))) * 1.45, g.uniform(.22, .36), n=14, aim=tuple(cam.u * .9 + cam.f * .3), cone=75., slow=.42)); t += g.uniform(.22, .36)
    return o
SP11 = X.sparks(77, 70, -.55, tuple(A11E + unit(A11C - A11E) * 1.0 - A_((0, 0, .75))), (.4, 1.6), (.7, 1.9), .0040, aim=(-.5, 0, 1.), cone=70.)
# ------------------------------------------------------------------ A8: into the wall
@functools.lru_cache(1)
def _way():
    """her way over the young one's head into the wall, by length: it bows toward us, so that she is large, and goes up steeply first, so that his head is never behind her. (Where she comes from is A11)"""
    a, d = A_((-1.25, -.35, 1.30)), B.VAT + B.VN * .10; b, c = A_((-.75, -.70, 3.00)), d + B.VN * 1.15 + A_((-.25, -.40, .20)); u = np.linspace(0, 1, 160)[:, None]; p = (1 - u) ** 3 * a + 3 * u * (1 - u) ** 2 * b + 3 * u * u * (1 - u) * c + u ** 3 * d; p = np.concatenate([p, d - B.VN * np.linspace(.03, 3., 60)[:, None]]); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; return p, l, l[159]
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
@functools.lru_cache(1)
def _clear():
    """which of the lost rings of A8 never drift before the young one's head"""
    h = A_(clock.PLACE['apprentice']) + (0, 0, 1.62); c = near8(1.5); o = None
    for u in (0, .8, 1.6, 2.4, 3.2):
        g = A_([np.hypot(*(A_(px(c, q[:3], 1920, 1080)[0]) - A_(px(c, h, 1920, 1080)[0]))) > 92 for q in hoops(.55 + u)]); o = g if o is None else o & g
    return o
def A8(t, W, H):
    tt = two(t); go, inn, home = C('grille_off'), C('into_vent'), C('grille_home'); fc = dict(kp=.80, amb=.10); k = sm(-.1, .55, tt); fin = left('captain', tt); cam = near8(tt); tf = FIRE0['A8'] + tt; lv = firelevel(tf) * (1.15 - .75 * sm(.5, 3.3, tt))      # it goes down when she has gone
    ps = [left('engineer', tt), pz('captain', CP, slerp(frame(E_), fin['A'], k), blend({**STAND, 'hips': (0, .02, -.10), 'chest': (0, 4, 0), 'handr': (.36, .36, 1.2), 'handl': (-.2, .4, 1.2), 'tails': .7}, {**STAND, **KNEEL, 'handr': (.36, .38, 1.06), 'elbr': (1, -.3, -.2), 'handl': (.14, .34, 1.12), 'chest': (0, 30, 6), 'tails': .15}, k), dict(broken=1., rings=0, look=B.VAT * sm(1.0, 1.5, tt) + (CP + (.35, .10, .6)) * (1 - sm(1.0, 1.5, tt)), turnmax=60, gripr=.4, gripl=.4, act=dict(browin=3., browout=1., part=3., jaw=4., **fc))), left('steward', tt, look=CP + (0, 0, 1.1), act=dict(**fc)), left('apprentice', tt, look=A_(clock.PLACE['apprentice']) + (0, 0, 1.60) + cam.r + cam.f * .16 + A_((0, 0, .34)), act=dict(jaw=9., part=4., browin=3., wide=1., key=tuple(unit(cam.r * .84 - cam.f * .50 + A_((0, 0, -.1)))), **YHAIR, **fc))]      # his face from the side, the burning wall on it: he looks where she goes, as we see it
    D = _way()[2]; x = min(max((tt + .12) / (inn + .14 + .12), 0), 1.5); q = D * (.03 + .97 * x); p, h = way(q), way(q + 1.25); u = unit(h - p); fw = unit(A_((-.15, 0, -1.)) - u * (u @ A_((-.15, 0, -1.)))); kn = sm(.02, .26, tt); fo = sm(inn - .95, inn - .45, tt); roll = 14 * math.sin(tt * 2.2)
    her = pose('alison', p, frame(fw, u) @ np.eye(3), hips=(0, -.12 * (1 - kn), -.42 * (1 - kn)), chest=(roll, 14 * (1 - kn) - 8 * kn, 0), footr=(.09, .10 * (1 - kn), 0, 4, 34 * kn), footl=(-.09, .12 * (1 - kn) + .16 * kn, .12 * kn, 4, 36 * kn), handr=tuple(A_((.52, .16, 1.10)) * (1 - fo) + A_((.17, .08, 1.96)) * fo), handl=tuple(A_((-.50, .22, 1.30)) * (1 - fo) + A_((-.15, .10, 1.98)) * fo), curlr=.1, curll=.1, head=(0, 16, 0)); her['float'] = 1.
    a = sm(go, go + .30, tt); z = sm(home - .42, home, tt); qg = a * (1 - z); sh = .012 * math.exp(-max(tt - home, 0) * 16) * math.sin((tt - home) * 60) * (tt >= home); gp = B.VAT + B.VN * (.52 * qg + sh) + A_((0, -.80, .04)) * sm(.30, 1., qg); gf = unit(B.VN + A_((0, -.9, .1)) * sm(.3, 1., qg)); gr = B.grille(at=gp, fwd=gf, up=unit(B.VUP + A_((0, .35, 0)) * qg))
    lit = sm(go - .06, go + .10, tt) * (1 - sm(inn + .30, inn + .62, tt)); hl = B.VAT + B.VN * .10; L = [light(1, (-3.75, 2.45, 2.75), 1.7, 3, 4.0), light(1, tuple(B.VAT + A_((-1.05, -.25, -.35))), 2.2, 10, .55, skip=-2), light(1, tuple(HIT + A_((-.75, -.10, .05))), 7.0 * lv, 14, 2.0)] + ([light(1, tuple(hl), 1.5 * lit, 12, .60)] if lit > .02 else [])
    bare = []
    def extra(M, T, F, K, Z, c):
        warmfloor(M, T, F, K, Z, c, .42, .05); wound(M, T, F, K, Z, c, .55 * lv + .15, 1.); wall_ = [a_.copy() for a_ in (M, T, F, K)]; warmwall8(M, T, F, K, Z, c, max(.95 * lv, .24)); bare.append((wall_, (M == B.TEAM) & (wall_[0] == B.WALL))); firefloor(M, T, K); q = (M == B.DESK) & (K == 14); T[q] = np.minimum(T[q], .84)
        T[M == B.HOLEM] = .97 * lit
        if lit > .02:
            r_ = burin.rays(c, M.shape[1], M.shape[0]); w = np.isin(M, (B.WALL, B.GRIL)); d = np.full(M.shape, 9., np.float32); d[w] = np.linalg.norm(c.eye + r_[w] * Z[w][:, None] - B.VAT, axis=1); e = w & (d < .95) & (M == B.WALL); v_ = np.clip(1.08 - d * 1.16, 0, 1) * lit; e &= v_ > np.maximum(T * .8, .12); T[e] = v_[e]; M[e] = B.REDM; K[e] = -1
        for who in ('engineer', 'captain', 'steward', 'apprentice'): q = (only(M, who) > 0) & ~np.isin(M, (MAT(who) + HAIR, MAT(who) + LOCK, ACT.get(who, -99) + 8)) & ~((who == 'apprentice') & (M >= 216)); T[q & (K != 14)] *= .72; thin(M, T, K, Z, q, -M.shape[1] * .0019, 14, .97, .2, MAT('captain') + JACKET)      # the side of the fire
        young(M, T, F, K, Z, c, ps[3])
        m = only(M, 'alison'); b_ = m > 0; h_ = m == MAT('alison') + HAIR; T[b_ & ~h_] = 0.; T[h_] = np.maximum(T[h_], .9); K[b_] = -1; edge_light(np.where(h_, 0, m).astype(M.dtype), T, F, K, Z, c, (.50, .72, .1), .97, 12, .64)      # black, one thin edge of her own light, and her hair
    def over(img, Z, c):
        (m_, t_, f_, k_), d_ = bare[-1]; j, i = np.nonzero(d_)                    # the light on the wall is lines on the wall, not a disc: between them the wall as it is without it
        if len(j):
            S = slice(max(j.min() - 2, 0), j.max() + 3), slice(max(i.min() - 2, 0), i.max() + 3); r_ = {**B.RAMPS, **WR}[B.WALL]; RA = np.zeros((B.WALL + 1, 8), np.int64); RA[B.WALL, :len(r_)] = r_; NR = np.full(B.WALL + 1, 2, np.int64); NR[B.WALL] = len(r_)
            own_ = burin.engrave(np.where(m_[S] == B.WALL, m_[S], -1).astype(m_.dtype), t_[S], f_[S], k_[S], RA, NR, np.ones(B.WALL + 1, np.int64), 6.6 * img.shape[1] / 1920, .10, burin.LIN); q_ = d_[S] & (np.abs(img[S] - A_(burin.LIN[2], np.float32)).max(-1) < 1e-4); img[S][q_] = own_[q_]
        burning(img, Z, c, tf)
        if tt < home - .1: comet(img, Z, c, q + 1.62, her['H'] + u * .02, u, tt, .35 + .65 * sm(0, .40, tt))
        o = sm(go - .25, go, tt) * (1 - sm(go + .30, go + .50, tt))                 # what she does to it: lines of the air between her hand and the slats
        if o > .05:
            ha = her['handL'][0]; g_ = np.random.default_rng(int(tt * 12) % 3 + 5)
            for i in range(7): e = gp + B.VUP * .20 * (i / 3 - 1) + A_((0, .26 * math.cos(i * 2.1), 0)); n = 18; s = np.linspace(.06, .06 + .9 * o, n)[:, None]; pts = ha * (1 - s) + e * s + (B.VN * -.0 + A_((0, 0, -.30)) + A_((0, .16, 0)) * (i - 3) / 3) * np.sin(s * math.pi) * .5; glow(img, Z * 0 + 99, c, pts, np.full(n, .0065) * np.sin(np.linspace(.25, 2.9, n)), 12, 10)
    return B.shot(cam, ps + ([her] if tt < inn + .5 else []), tt, W, H, L=L, things=[gr, *[f_ for f_ in B.floaters(20 + tt) if f_[0] not in (B.BOOKT, B.SASHT)]], hoops=hoops(.55 + tt)[_clear()], door=1., sky=B.outside(3.), extra=extra, over=over, ramps={**WR, B.HOLEM: [0, 11, 12, 12], B.REDM: [1, 1, 11, 12], B.TEAM: [2, 14, 14, 15]}, rims=(rim(cam, (-.9, .35, .30), .95, 3, .25), rim(cam, (1., .12, .20), .97, 14, .34)))
for f_ in (A2, A3, A4, A6, A7, A8): f_.on = 2
