"""Alison's shots from the wall: X2 the sight, X3 the muzzle, X4 the engineer, X5 the captain, X6 the porcelain man, X8 she walks through them, A9 the screen.
Time stands; the camera goes round. One thread of C in each, tied at both ends. Shared parts: bt.py (here), beads.py, crew5.py, bridge5.py, faces5.py."""
import contextlib
import crimson, old; old.use('alison/common')
from bt import *
from crew5 import *
from crew5 import _DK, oD, oX, oHD, oCH
import bridge5 as B, crew5 as C5, arms, act5, faces5, admiral5
from sign import draw as sign_draw
# ------------------------------------------------------------------ the dark they are in. The coloured sky is the window
HAIRS = [C5.MAT(k) + i for k in ('alison', 'engineer', 'captain', 'steward', 'apprentice') for i in (C5.HAIR, C5.LOCK)] + [C5.ACT[k] + act5.HAIR for k in C5.ACT]
DARK = {B.FLOOR: [0, 1, 1, 2, 3], B.WALL: [0, 0, 1, 2], B.FRAME: [0, 0, 1, 2], B.DESK: [0, 0, 1, 2], B.TUN: [0, 1, 2, 3, 3], B.GLOWM: [0, 1, 1], B.LAMPM: [0, 1, 1], B.DOORM: [0, 1, 14, 14]}
def off(p, *what):
    """somebody without something he usually has on: cap, flask, rings"""
    for w in what: p['P'][oD + _DK.index(w)] = 0.
    return p
def DIM(who, r=(0, 0, 1, 1), ring=(0, 1, 14)):
    """somebody as a dark shape: ramps for all that is his, a thin light on his collar ring alone"""
    d = {C5.MAT(who) + i: list(r) for i in range(28)}; d.update({C5.ACT[who] + i: list(r) for i in range(24)}); d[C5.MAT(who) + C5.RING] = list(ring); return d
def window(k=.6, x=0.): return light(1, (x, 4.6, 1.9), k, 3, 2.6, skip=-2)
def pop(t, a, d=.16): u = min(max((t - a) / d, 0), 1); return u * (1 + .55 * math.sin(u * math.pi) * (1 - u))          # comes a little too far, and back: a click
def bare(who, row=-172.):
    """the real head of the kit ends inside the collar: without the piece of shoulders it brings along, which hid what the body wears"""
    f = act5.face(who); old_ = f.build
    def build(p): S, *o = old_(p); return (np.where((act5.GVV < row)[..., None], A_([0., -30., row]), S), *o)
    f.build = build
bare('alison')
def once(f):
    def g():
        if not hasattr(g, 'v'): g.v = f()
        return g.v
    return g
# ------------------------------------------------------------------ X2
ORDER = ('engineer', 'captain', 'steward', 'apprentice')
def tag(img, Z, cam, at, u, tilt=.1, yaw=0., w_=.15, reg=12):
    """a blank tag of light (as M4 of the last film ends): a plate with its top cut off, a hole, a line of cyan round it. at: its lower edge; u 0..1 how far it has come up; yaw: it turns"""
    h, w = img.shape[:2]
    if u <= .02: return
    q = A_([(-.5, -1), (.5, -1), (.5, .62), (.2, 1), (-.2, 1), (-.5, .62)]) * (w_ * max(abs(math.cos(yaw)), .12), w_ * 1.45 * u) + (0, w_ * 1.45 * u); c, s = math.cos(tilt), math.sin(tilt); P = [A_(at, float) + cam.r * (a * c - b * s) + cam.u * (a * s + b * c) for a, b in q]; p = [project(cam, v, w, h) for v in P]; e = w * cam.mm / 36 / p[0][2]; p = np.int32([v[:2] for v in p]); y = w_ * 2.38 * u; o = project(cam, A_(at, float) - cam.r * (y * s) + cam.u * (y * c), w, h); m = np.zeros((h, w), np.uint8)
    cv2.polylines(m, [p], True, 2, max(3, int(e * w_ * .17))); cv2.fillPoly(m, [p], 1); cv2.ellipse(m, (int(o[0]), int(o[1])), (max(1, int(e * w_ * .12 * max(abs(math.cos(yaw)), .2))), max(1, int(e * w_ * .12))), 0, 0, 360, 3, -1); img[m == 2] = burin.LIN[reg]; img[m == 1] = burin.LIN[10]; img[m == 3] = burin.LIN[1]
def X2(t, W, H):
    T4 = [cue(f'tag_{i}') for i in (1, 2, 3, 4)]; tt = two(t); knows = sm(T4[2] - .30, T4[2] - .02, tt); v = A_(VENT) + (0, 0, -.1); near = sm(T4[2] + .45, T4[2] + 1.15, t)
    lk = tuple(A_((.6, -.4, 1.5)) * (1 - knows) + v * knows); fs = dict(engineer=lambda: C5.left('engineer', tt, look=(1.9, -4.4, 1.5), turnmax=50), captain=lambda: C5.left('captain', tt, look=(.8, -2.5, .9)), steward=lambda: C5.left('steward', tt, look=lk, turnmax=80), apprentice=lambda: C5.left('apprentice', tt, act=dict(gaze=tuple(v), kp=1.1, amb=.22, wide=1.5, browin=2., browout=2., part=1.5))); ps = [fs[k]() for k in ORDER]; HD = [p['H'] + (0, 0, .015) for p in ps]
    eye = A_(VENT) + A_([-.12, 0, -.06]); ang = [(math.atan2(q[1], -q[0]), math.atan2(q[2], math.hypot(q[0], q[1]))) for q in (h - eye for h in HD)]; st = [(-9., 0), (T4[0] - .30, 0), (T4[0] + .15, 0), (T4[1] - .28, 1), (T4[1] + .12, 1), (T4[2] - .28, 2), (T4[2] + .18, 2), (T4[2] + .62, 3), (99., 3)]
    aim = lambda t: keys(t, *[(a, ang[k]) for a, k in st]); vw = lambda t: keys(t, *[(a + .10, (ang[k][0] * (.55 if k == 0 else .9 if k < 3 else 1.), -.25 if k < 3 else ang[k][1] + .047)) for a, k in st])
    way = lambda y, p: A_([-math.cos(y) * math.cos(p), math.sin(y) * math.cos(p), math.sin(p)]); br = .0035 * math.sin(t * 1.9) * (1 - near); y, p_ = vw(t); mm = mix(24, 42, near); cam = Cam(eye, eye + way(y, p_ + br), mm); g = eye + way(*aim(t)) * 3.4
    SG, SB, SW = 31, 30, 29; ram = {k: [0, 1, 4, 11] for k in range(272)}; ram.update({C5.ACT['apprentice'] + k: [0, 1, 4, 11, 12, 10] for k in (act5.SKIN, act5.LIP, act5.BROW, act5.WHITE, act5.IRIS, act5.TOOTH, act5.HAIR)}); WARM = [C5.MAT(k) + C5.SKIN for k in ORDER]; ram.update({k: [1, 4, 11, 12, 12] for k in WARM})      # this sight sees warmth: whatever skin is bare is bright, and so everybody has a face
    ram.update({B.FLOOR: [0, 1, 1, 4], B.TUN: [0, 0, 1, 1], B.WALL: [0, 0, 1, 1], SG: [12, 12], SB: [11, 11], SW: [10, 10], C5.MAT('steward') + C5.PORC: [12, 10, 10]}); w, h = W * 2, H * 2; gx, gy, gd = project(cam, g, w, h); R_ = .185 / np.linalg.norm(HD[3] - eye) * w * mm / 36 * (1 + .25 * (1 - sm(.1, .6, t)))
    if near > .9: R_ *= 1 + .02 * math.sin(t * 6)
    def extra(M, T, F, K, Z, cam):
        K[:] = -1; pm = M >= 32; real = M >= 176; T[~pm] *= .62; z = np.minimum(Z, 40.).astype(np.float32); k = np.ones((3, 3), np.uint8); far_ = cv2.dilate(z, k, iterations=max(2, round(w / 800))); e = (far_ - z) > .05 * z; mf = np.where(real, 0, M).astype(np.float32); n_ = max(1, round(w / 1600)); cr = (cv2.dilate(mf, k, iterations=n_) != cv2.erode(mf, k, iterations=n_)) & pm & ~real; Y, X = np.mgrid[:h, :w]; inn = np.hypot(X - gx, Y - gy) < R_
        q = pm & ~real; T[q] = np.minimum(T[q] * .9, .70); q = np.isin(M, WARM); T[q] = np.clip(.40 + .75 * T[q], 0, .95); q = M == C5.MAT('steward') + C5.PORC; T[q] = .9; M[cr] = SB; T[cr] = .5; q = e & pm; M[q] = SG; T[q] = .5; q &= inn; M[q] = SW; o = e & ~pm; M[o] = SB; T[o] = .5
    def over(img, Z, cam):
        a = max(2, w // 700); r = int(R_); P = lambda x, y: (int(round(x)), int(round(y))); cc = burin.LIN[12].tolist(); cv2.circle(img, P(gx, gy), r, cc, a, cv2.LINE_AA)
        for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1)): cv2.line(img, P(gx + c * r * .80, gy + s * r * .80), P(gx + c * r * 1.30, gy + s * r * 1.30), cc, a, cv2.LINE_AA)
        for i in range(4):
            if i < 3: u = pop(t, T4[i])
            else: u = .30 * sm(T4[3] - .42, T4[3] - .30, t) * (1 - sm(T4[3] - .22, T4[3] - .08, t)) + pop(t, T4[3] + .02, .3) * (t > T4[3])          # it starts, and goes back; and then it comes
            s = max(t - T4[i], 0); tag(img, Z, cam, HD[i] + (0, 0, .19), u, (.12, -.14, .10, -.07)[i] + .03 * math.sin(s * 1.3 + i), .5 * math.sin(s * .9 + i * 2) * min(s, 1.), .15)
        m = np.zeros((h, w), np.uint8); cv2.circle(m, (w // 2, h // 2), int(w * .515), 1, -1); img[m == 0] = burin.LIN[0]; cv2.circle(img, (w // 2, h // 2), int(w * .515), burin.LIN[11].tolist(), a, cv2.LINE_AA)
        for k in range(-60, 61, 4):
            for sd in (0, 180): an = math.radians(k + sd); r0 = w * .515; r1 = r0 - w * (.016 if k % 20 else .030); cv2.line(img, P(w / 2 + r0 * math.cos(an), h / 2 + r0 * math.sin(an)), P(w / 2 + r1 * math.cos(an), h / 2 + r1 * math.sin(an)), burin.LIN[11].tolist(), a, cv2.LINE_AA)
    hp = C5.hoops(9. + .3 * t); return B.shot(cam, ps, tt, W, H, L=[light(1, (.6, -1.2, 3.0), 1.4, -1, 2.6, skip=-2), window(.7), light(1, (3., 1., 2.9), 1.0, -1, 2.5, skip=-2)], ramps=ram, over=over, extra=extra, amb=.03, hoops=np.vstack([hp[:2], hp[10:]]))
# ------------------------------------------------------------------ X3
@njit(fastmath=True)
def scene3(x, y, z, P):
    """the slanting panel with its grille, three slats of which are gone, and the rifle through the gap. The last numbers of P: the rifle (13) and how far it is awake"""
    a, b, c = x - 3.72, y - .4, z - 2.68; h = -(a + c) * .70710678; g = (c - a) * .70710678; e = max(abs(b) - .37, abs(g) - .26)
    e2 = max(max(abs(b) - .56, g - .26), -g - .62)                                            # behind its frame the shaft is wider and deeper than the opening: her chin and her hair are in it, not in its walls
    d = max(max(h, -max(e + .005, -h - .9)), -max(max(e2, h + .07), -h - 1.3)); m = SLAT; fr = max(abs(b) - .425, abs(g) - .315, h - .012, -max(e, -9.)); d = min(d, max(fr, -h - .05))
    if h < -.10 and e < .02 or h < -.075 and e2 < .02: m = HOLLOW
    q = ln(b, g, h) - .55
    if q < d:
        s = (g + .26) / .0743; i = math.floor(s); f = (s - i - .5) * .0743; gap = 3 <= i <= 5
        if not gap and 0 <= i < 7: u = -h * .80 + f * .60; v = h * .60 + f * .80; q = max(abs(v) - .0055, abs(u) - .030, abs(b) - .37)
        else: q = max(.0371 - abs(f), .004) if gap else .03
        if q < d: d = q; m = SLAT
    o = P.shape[0] - 14; q = ln(x - P[o], y - P[o + 1], z - P[o + 2]) - .95
    if q < d:
        if q > .05: d = q
        else:
            X, Y, Z = arms.loc(x, y, z, P, o); q, mm = arms.rifle(X, Y, Z, P[o + 13])
            if q < d: d = q; m = STEELM if mm == arms.STEEL else BANDM if mm == arms.RING else DARKM
    q, mm = people(x, y, z, P)
    if q < d: d = q; m = mm
    return min(d, 20.) * .92, m
@njit(fastmath=True)
def phase3(x, y, z, nx, ny, nz, m, P):
    if m >= 32: return people_phase(x, y, z, m, P)
    if m == SLAT: return (z - x) * 60 + y * 8
    if m in (STEELM, DARKM): o = P.shape[0] - 14; X, Y, Z = arms.loc(x, y, z, P, o); return Z * 330 + X * 40 + Y * 200
    return z * 40 + y * 20
def flower(M, T, F, K, Z, cam, at, d, u, up, size=1., n=7):
    """the flash, standing: petals of glass, open at the top. u 0..1 how far it is open"""
    d = unit(d); b = unit(up - d * (up @ d)); a = np.cross(b, d); g = np.random.default_rng(6)
    for ring, (m, L, R, w0) in enumerate(((n, .150, .118, .40), (n, .240, .062, .29))):
        for i in range(m):
            th = math.pi / 2 + (.62 + i * (2 * math.pi - 1.24) / (m - 1) if ring == 0 else i * 2 * math.pi / m) + g.uniform(-.07, .07) * (0 < i < m - 1); k = g.uniform(.88, 1.15)
            if ring == 1 and i == 0: continue                                       # one is missing: there her eye is seen
            U = np.linspace(0, 1, 40)[:, None]; V = np.linspace(-1, 1, 23)[None]; x = L * k * (U ** .8) * (.35 + .65 * u) - .035 * u * U ** 4 * (ring == 0); r = .008 + R * k * u * (U ** 1.35) + .012 * V ** 2 * U; w = w0 * np.sin(math.pi * np.clip(U * .93 + .07, 0, 1) ** .62) ** .75; an = th + w * V
            X = A_(at) + (d[None, None] * x[..., None] + (a[None, None] * np.cos(an)[..., None] + b[None, None] * np.sin(an)[..., None]) * r[..., None]) * size; q = np.cross(np.gradient(X, axis=0), np.gradient(X, axis=1)); q /= np.linalg.norm(q, axis=2, keepdims=True) + 1e-12; v = cam.eye - X; v /= np.linalg.norm(v, axis=2, keepdims=True); fr = 1 - np.abs((q * v).sum(2)); t = .10 + .62 * fr ** 1.6 + .55 * (np.abs(V) ** 6) + .75 * np.exp(-U / .16) + .30 * U ** 8
            sheet(M, T, F, K, Z, cam, X, np.clip(t, .02, .985), np.broadcast_to(V * 5.5, x.shape[:1] + (23,)) + 0. * U, GLASS, glass=.20)
def X3(t, W, H):
    hit = cue('shot1'); d = _x4()[1]; fired = t >= hit; s = crawl(t, hit, 1., 6., .02); up = unit(A_([0, 0, 1.]) - d * d[2]); side = unit(np.cross(up, d)); out = -.075 * (1 - sm(.0, .42, t)); M0 = A_(VENT) + d * .205; kick = .020 * math.exp(-max(t - hit, 0) * .5) * fired; R0 = arms.put(M0 + d * (out - .765 - kick) - up * .082, d, up)
    q = sm(hit + .05, 4.2, t); p0 = sm(hit - .04, hit + .40, t); c = M0 + d * mix(-.085, mix(.07, .05, q), p0); an = math.radians(mix(80, .3, q)); al = math.radians(mix(4, 12.5, q)); v = (d * math.cos(an) + side * math.sin(an)) * math.cos(al) + up * math.sin(al); cam = Cam(c + v * mix(.40 - .02 * t, mix(.60, .80, q), p0), c + up * mix(.0, .046, q), 34)
    head = lambda at: C5.pose('alison', at, frame(unit(d * (1, 1, 0))), look=tuple(A_(at) + d * 50), turnmax=80, act=dict(lid=.84, lidlow=.5, gaze=tuple(M0 + d * 3), kp=.95, amb=.10, light=12, key=tuple(unit(d + up * .25 - side * .5)))); eye_ = M0 - d * .885 + up * .072; p = head((0, 0, 0)); hx = p['Hx']; p = head(eye_ - (C5.head_at(p) + hx[0] * .031 + hx[1] * .02))
    P = np.concatenate([pack([p]), R0, [4.]]); L = [light(1, tuple(M0 + d * .05 + up * .05), .95 * fired, 12, .30, skip=-2), light(1, tuple(M0 - side * -.7 + up * .9 + d * .5), 3.4 * (1 - .60 * fired), -1, 1.2), light(1, tuple(eye_ + d * .08 + up * .015), .75, 12, .11, skip=-2), light(1, tuple(eye_ + d * .13 - up * .115 + side * .02), .42, -1, .12, skip=-2)]
    blt = M0 + d * (.215 + .10 * (1 - math.exp(-max(t - hit, 0) * 1.2)) + .012 * max(t - hit, 0))
    def sky(M, T, F, K, Z, cam):
        h, w = M.shape; rf = (M == STEELM) | (M == DARKM); r = burin.rays(cam, w, h); X = (cam.eye + r * np.minimum(Z, 9.)[..., None] - (M0 + d * out)) @ d; f = ((X + .012) / .052) % 1.; T[rf] *= np.where(np.abs(f - .5) < .19, 1.25, .20 + .3 * fired)[rf]                 # light falls through the slats, along the barrel
        T[M == SLAT] *= .30 + .50 * fired; b_ = (M >= C5.MAT('alison')) & (M < C5.MAT('alison') + 28); T[b_] *= .35      # her face is lit, her jacket is not: a strip of it stood there like a board
        e = M < 0; M[e] = HOLLOW; T[e] = 0; F[e] = 0; K[e] = -1; k_ = sm(2.15, 2.6, t)
        if k_ > .02: q_ = cam.eye + r * np.minimum(Z, 9.)[..., None] - (eye_ + d * .05 - up * .02); g_ = np.sqrt((q_ @ side) ** 2 + ((q_ @ d) * .8) ** 2 + (q_ @ up) ** 2); fl_ = (M == HOLLOW) & ~e & (g_ < .34); M[fl_] = SLAT; T[fl_] = np.clip(1.15 * (1 - g_[fl_] / .34), 0, .86) * k_; F[fl_] = (q_[fl_] @ d) * 620      # the shaft's floor under her chin takes the glow of her sight: unlit it was only the place where her face stopped
        if not fired: return
        u = 1 - math.exp(-(t - hit) * 9); flower(M, T, F, K, Z, cam, M0 + d * (-.034 - kick), d, .55 + .45 * u + .02 * (t - hit), up)
        r_ = .052 + .018 * (1 - math.exp(-(t - hit) * 1.5)) + .003 * (t - hit); rings(M, T, F, K, Z, cam, [(*(M0 + d * (.165 + .02 * u)), *unit(d + up * .05), r_, .0040), (*(M0 + d * (.150 + .02 * u)), *unit(d + up * .05), r_ * 1.35, .0020)], [light(0, tuple(-d + up), 1.4, -1), light(0, tuple(side + up), .6, -1)], mat=GLASS, n=180)
        w_ = np.linspace(0, 1, 9)[:, None]; pts = (blt - d * .034 + d * .046 * w_)[None]; from_ = np.interp(w_[:, 0], [0, .15, .6, 1], [.0035, .0056, .0056, .0004])[None]; C5.ribbons(M, T, F, K, Z, cam.row(), pts, from_, np.ones((1, 9)), A_([STEELM]), A_([light(0, tuple(up + side * .6), 1.5, 10), light(0, tuple(-d), .5, 12)], float), .3, 1.)
    def over(img, Z, cam):
        if fired: thread(img, Z, cam, M0, blt - d * .03, r=.0016, root=.16, dart=0., hi=5.)
    return C5.picture(scene3, phase3, cam, P, L, [(p, None)], {**MINE, SLAT: [0, 0, 1, 2, 8]}, W, H, 2, t=s, far=20, amb=.045, own=OWNS, sky=sky, over=over)
# ------------------------------------------------------------------ X4
def engineer(s): return off(C5.pose('engineer', PLACE['engineer'], frame((.86, -.50, 0)), handr=(.12, .37, 1.13), fr=(-.9, .3, .1), nr=(0, -1, .1), elbr=(1, -.2, -.3), curlr=.55, handl=(-.60, .06, 1.34), fl=(-.8, .4, .5), nl=(0, .5, -1), curll=.12, footr=(.20, .02, 0, 18, 0), footl=(-.20, -.12, 0, 26, 0), hips=(0, -.03, -.03), chest=(-4, -9, 3), pelvis=(6, -2, 0), head=(0, 0, -4), look=(3.7, -.4, 3.0), turnmax=50, face=dict(op=1.15, brow=.9, mouth=.35), gripr=.6, gripl=.6), 'cap', 'flask')
@once
def _x4():
    p = engineer(0.); F = p['chest'] + (A_([-.02, .285, -.02])) @ p['Cx']; d = unit(F - VENT); ex = F + d * .50; w = .19
    T_ = beads.burst(11, F - d * .02, -d + A_([0, 0, .30]), 90, speed=3.6, cone=84, small=.002, big=.047, strings=2, pairs=1, tea=True, tau=.5, steep=4.4, look=w) + beads.burst(12, F, d + A_([0, 0, .2]), 40, speed=2.6, cone=72, small=.002, big=.026, strings=1, pairs=1, tea=True, tau=.5, steep=3.4, look=w)
    v = -d * .35 + A_([.10, -.35, .55]); T_ = T_ + beads._fill(1, p0=F[None] * 1., v=v[None] * 1.55, tau=[.5], r=[.054], e=[.09], k=[1.])                      # and one great globe, nearly all of it
    R_ = beads.burst(13, ex, d, 430, speed=4.9, cone=56, small=.0010, big=.036, strings=0, pairs=3, tau=.55, steep=6.2, look=w)
    for i, (v, q) in enumerate((((0, -.10, .95), 1.25), ((-.2, -.45, .22), 1.45), ((.05, -.25, -.75), 1.15))): R_ = R_ + beads.burst(40 + i, ex, d + A_(v), 8, speed=4.4, cone=5, small=.0012, big=.030, strings=1, pairs=0, tau=.55, look=w, reach=q)                      # three long strings, spread like the fingers of a hand
    return F, d, ex, T_, R_
def X4(t, W, H):
    hit = cue('through_flask'); F, d, ex, T_, R_ = _x4(); s = crawl(t, hit, .19, 1.7, .012); u = max(t - hit, 0.); p = engineer(s)
    q = sm(0, 5.0, t); cam = arc(F + d * .22 + A_([0, 0, .03]), mix(2.0, 2.2, q), mix(58, -22, q), mix(.30, .0, q), mm=33)
    head = F - d * max(hit - t, 0.) * 2.4 + d * u * 7.; far = F + d * 2.2; head = far if (head - F) @ d > 2.2 else head
    g = sm(hit, hit + .5, t); L = [window(.75), light(1, tuple(F - d * .20 + A_([0, 0, .05])), 1.35 * g, 15, .46, skip=-2), light(1, tuple(F - d * .5 + A_([0, 0, .1])), .35, 12, .5, skip=-2), light(1, (1.2, -2.6, 2.6), .40, -1, 3.0)]
    k = p['Hx']; aside = arc(F + d * .22 + A_([0, 0, .03]), 2.2, -22, .0, mm=33).r * .29 * (1 - math.exp(-max(u - .25, 0.) * 1.15)); cap_ = B.thing(B.CAPT, p['H'] + k[2] * (.105 + .17 * (1 - math.exp(-u * 2.2)) + .01 * u) - d * -.04 + aside, unit(k[0] + .25 * k[2] * g), unit(k[2] + .35 * g * k[1]), 0, 1.02); fl = B.thing(B.FLASKT, F, p['Cx'][0], unit(p['Cx'][2] + .2 * g * p['Cx'][0]), 0, 1.15)
    def over(img, Z, cam):
        thread(img, Z, cam, VENT, head)
        if u > 0: beads.lay(img, Z, cam, np.vstack([T_(s), R_(max(s - .010, 0))]), key=(.55, .5, .6))
    return B.shot(cam, [p], s, W, H, L=L, things=[cap_, fl], ramps={**DARK, B.TUN: [0, 1, 2, 3, 3], B.CHAIRM: [0, 1, 1, 2, 8]}, over=over, sky=B.outside(3.2 + .1 * s, .8), amb=.03, extra=lambda M, T, F_, K, Z, cam: edge(M, T, F_, K, Z, cam, at=F - d * .55 + A_([0, 0, .25]), reach=.62, hard=.45, but=HAIRS))
# ------------------------------------------------------------------ X5
RAT = A_([.42, .60, .80, 1.02, 1.27, 1.55, 1.86, 2.2, 2.55, 2.95]) / 2.95 * .80                    # where the ten rings hang on the line, in shares of its length (crew5._hoops)
def captain(s, tilt=0.): return C5.left('captain', s, hips=(0, -.27, -.68), footr=(.12, -.45, .02, 0, 60), footl=(-.12, -.45, .02, 0, 60), handr=(.40, .30, .80), handl=(-.12, .40, .72), chest=(0, 8 - 9 * tilt, 0), act=dict(lid=.95 - .35 * tilt, gaze=tuple(VENT), kp=.85, amb=.09))
def cam5(t, th, u0):
    b = cue('through_throat'); q = sm(.1, b + 1.4, t); az = math.atan2(u0[1], u0[0]) - math.radians(mix(46, 88, .5 * t / 5. + .5 * sm(.2, 5.2, t))); el = math.radians(mix(7, 1, sm(0, 4.6, t))); R = mix(2.25, 1.12, q); tg = th + u0 * mix(.52, .10, q) + A_([0, 0, mix(-.36, .03, q)]); return Cam(tg + R * A_([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)]), tg, 30)
@once
def _x5():
    line = lambda p: (lambda th: (th, unit(VENT - th), np.linalg.norm(VENT - th)))(p['chest'] + p['Cx'][2] * .30 * p['s']); p = captain(0.); th, u0, D = line(p); a, b, c = line(C5.left('captain')); shift = (th + u0 * D * RAT[:, None]) - (a + b * c * RAT[:, None])          # they have sunk onto their heels since: the ten rings lie on the line as it is now
    rows = C5.hoops(9.); keep = np.ones(len(rows), bool)                               # none of the others comes near the camera, or before the face
    for t in np.linspace(0, 5, 11): e = cam5(t, th, u0).eye; v = rows[:, :3] - e; w = th + (0, 0, .1) - e; L_ = np.linalg.norm(w); k = v @ (w / L_); keep &= ~((np.linalg.norm(v, axis=1) < .95) | ((k > 0) & (k < L_) & (np.linalg.norm(v - np.outer(k, w / L_), axis=1) < .26)))
    keep[:10] = True
    return p, th, u0, D, shift, keep, beads.burst(21, th - u0 * .05, -u0 + A_([0, 0, .2]), 380, speed=3.0, cone=54, big=.024, strings=3, pairs=2, tau=.5, look=.17, steep=4.6) + beads.burst(22, th, A_([0, 0, 1.]), 60, speed=.8, cone=180, big=.013, strings=0, pairs=0, tau=.5, look=.17)
def coil(p, o, wob):
    """the stacked rings of the throat: o 0 shut .. 1 let go, like a spring"""
    s = p['s']; a = p['j']['n']; b = p['H'] - (.03 * p['Hx'][1] + .085 * p['Hx'][2]) * s; g = np.random.default_rng(9); R = []; n = 13; ax = unit(b - a)
    for k in range(n):
        w = k / (n - 1); c = a + (b - a) * (.235 + .765 * (k - 2) / (n - 3)); v = g.normal(size=3)
        if k < 2: continue                                                              # these lay inside the chest, and chips of them came out; the lowest one sits on it
        q = o * (.35 + .65 * math.exp(-((k - 7) / 3.2) ** 2)) * (.2, .6, 1., 1., 1., 1., 1., 1., .80, .45, .15)[k - 2]; m = unit(v - ax * (v @ ax)); up_ = (0., -.004, -.012, -.014, -.006, .006, .014, .010, .002, -.006, -.012)[k - 2]      # the upper ones have the jaw over them, the lowest lies on the chest: these open less
        R.append((*(c + ax * up_ * o + m * .035 * q), *unit(ax + m * .85 * q * (1 + .12 * wob)), (.056 + .012 * max(.35 - w, 0)) * s * (1 + .95 * q), .0092 * s))
    return A_(R)
def X5(t, W, H):
    a, b = cue('through_rings'), cue('through_throat'); p0, th, u0, D, shift, keep, R_ = _x5(); s = crawl(t, b, .17, 1.7, .012); far = 1.26; V_ = far / (b - a)
    h = far * (1 - (t - a) / (b - a)) if t > a else far + (a - t) * 1.6; h = h if h > 0 else h * 1.2; o = 1 - math.exp(-max(t - b, 0) * 2.0); o *= 1 + .10 * math.exp(-max(t - b, 0) * 2) * math.sin((t - b) * 14); p = off(captain(s, .5 * sm(b, b + 1.4, t)), 'rings')
    cam = cam5(t, th, u0)
    rows = C5.hoops(9. + s).copy(); rows[:10, :3] += shift; LR = [light(1, tuple(VENT + A_([-.6, -.2, 0])), 1.7, 10, 3.0, skip=-2), window(.8), light(1, tuple(th + u0 * max(h, .15) + A_([0, -.04, .05])), .8, 12, .35, skip=-2)]
    wob = math.sin(t * 9) * math.exp(-max(t - b, 0) * 1.2); arm = [(*(p['j']['el'] + (p['j']['wl'] - p['j']['el']) * w), *unit(p['j']['wl'] - p['j']['el']), .040 * p['s'], .0085 * p['s']) for w in np.linspace(.16, .92, 10)]
    for i in range(10):                                                                 # each of the ten turns a little as the thread goes through
        v = max(RAT[i] * D - h, 0.) / V_
        if v > 0: rows[i, 3:6] = C5.turn((.3, 1, .5), 16 * math.exp(-v * 1.1) * math.sin(v * 11)) @ rows[i, 3:6]
    def extra(M, T, F, K, Z, cam): edge(M, T, F, K, Z, cam, d=(.7, .65, .1), reg=3, power=.9, hard=.45, only=range(C5.MAT('captain'), C5.MAT('captain') + 28)); edge(M, T, F, K, Z, cam, at=th + u0 * max(h, .35) + A_([0, .30, .12]), reach=.66, hard=.50, but=HAIRS); rings(M, T, F, K, Z, cam, np.vstack([rows[keep], coil(p, o, wob), A_(arm)]), LR)
    def over(img, Z, cam):
        thread(img, Z, cam, VENT, th + u0 * h if h > -1.6 else th - u0 * 1.6)
        if t > b: beads.lay(img, Z, cam, R_(s), key=(.4, .5, .7))
    L = [light(1, tuple(VENT + A_([-.6, -.2, 0])), 1.55, -1, 3.0, skip=-2), window(.7), light(1, tuple(th + u0 * max(h, .15) + A_([0, -.04, .05])), .8, 12, .30, skip=-2)]
    return B.shot(cam, [p], s, W, H, L=L, ramps={**DARK, B.FLOOR: [0, 0, 1, 1, 2]}, over=over, extra=extra, sky=B.outside(3.2, .8), amb=.03)
# ------------------------------------------------------------------ X6
AWAY = [((14, 70, 92), (34, -14, 12)), ((-62, 100, 46), (-24, 34, -26)), ((-150, 34, 66), (18, 62, 40)), ((-26, 165, -4), (40, 18, -46)), ((-158, 50, -14), (-26, 58, -48)), ((0, -60, 0), (0, 0, 0)), ((-104, 62, -104), (34, 40, 52))]            # mm, degrees (faces5.FLY); the sixth is the smile: it goes by itself
LATE = (.30, .12, .22, 0., .16, 0., .26)
def steward(s, act, dk=0.): return dict(bust=1, **C5.left('steward', s, act=dict(lid=.92, gaze=tuple(A_(VENT)), corner=.05, kp=.8 * (1 - .74 * dk), amb=.10 * (1 - .5 * dk), **act)))
@once
def _x6():
    p = steward(0., {}); X, s = p['Hx'], p['s']; ch = C5.head_at(p) + (X[0] * -.040 + X[1] * .040 + X[2] * -.024) * s; d = unit(ch - VENT); m = faces5.pieces(0.)[5]['c']
    return p, ch, d, beads.burst(31, ch + d * .05, -d * .4 + A_([0, 0, .35]) - X[0] * .9, 330, speed=2.0, cone=66, big=.016, strings=3, pairs=2, tau=.5, look=.15, steep=4.4), m
def X6(t, W, H):
    a, b = cue('at_porcelain'), cue('smile_leaves'); p0, ch, d, R_, mid = _x6(); gone = t > b; u = 1 - math.exp(-max(t - b, 0) * .95); s = crawl(t, b, .15, 1.4, .012); act = dict(broken=.25 * sm(a, b - .1, t)) if not gone else dict(shards=[(A_(f, float) * max(u * .80 - q * .35, 0.) / (1 - q * .35) ** 1., A_(r, float) * max(u * .80 - q * .35, 0.)) if k != 5 else (A_(f, float), A_(r, float)) for k, ((f, r), q) in enumerate(zip(AWAY, LATE))]); dk = sm(3.1, 4.6, t); p = steward(s, act, dk); X = p['Hx']          # dk: at the end the light leaves everything but the one piece
    q = sm(0, 5., t); ph = math.radians(mix(-34, 40, q)); f = unit(X[1] * (1, 1, 0)); l = -unit(X[0] * (1, 1, 0)); v = f * math.cos(ph) + l * math.sin(ph); C_ = p['H'] + X[1] * .03 + l * mix(.05, .02, q); cam = Cam(C_ + v * mix(.88, .98, q) + A_([0, 0, mix(.10, -.02, q)]), C_ + A_([0, 0, -.015]), 34); h = ch - d * max(a - t, 0.) * 1.6
    yo = C5.pose('apprentice', p['at'] * (1, 1, 0) - f * .58 + l * .80, frame(f + l * .1), handr=(.3, .2, 1.0), handl=(-.3, .2, 1.0), look=tuple(ch), turnmax=40)
    home = C5.head_at(p) + (mid @ X) * p['s'] / 1000; w = sm(b, 4.75, t); goal = cam.eye + cam.f * .285 + cam.r * .004 + cam.u * -.014; at = home * (1 - w) + goal * w + (l * .10 + A_([0, 0, -.03])) * math.sin(w * math.pi); r0, u0 = -X[0], X[2]; A0 = A_([r0, np.cross(u0, r0), u0]); A1 = A_([cam.r, cam.f, cam.u]); S = C5.slerp(A0, A1, sm(b + .3, 4.6, t)); S = C5.turn(A_([.15, .1, 1.]), 165 * sm(b, b + 1.0, t) * (1 - sm(b + 1.0, 4.65, t)) + 7 * sm(4., 5., t)) @ S
    def extra(M, T, F, K, Z, cam):
        edge(M, T, F, K, Z, cam, at=ch - d * .55, reach=.6, hard=.5, but=HAIRS, only=range(C5.MAT('steward'), C5.MAT('steward') + 28))
        if gone: old_ = dict(act5.SLOT); act5.SLOT.update(C5.ACT); faces5.shard(M, T, F, K, Z, cam, 'smile', at, right=S[0], up=S[2], key=tuple(unit(-cam.f + cam.r * -.45 + cam.u * .55)), kp=mix(.62, .97, sm(3.4, 4.6, t)), scale=p['s'], amb=.12); act5.SLOT.clear(); act5.SLOT.update(old_)
        nk = M == C5.MAT('steward') + C5.SKIN; nk &= np.linalg.norm(cam.eye + burin.rays(cam, M.shape[1], M.shape[0]) * np.minimum(Z, 9.)[..., None] - p['H'], axis=2) < .22; M[nk] = C5.MAT('steward') + C5.JACKET; T[nk] = 0.; K[nk] = -1      # the body's own neck stands behind the head's: not a wedge of light under his ear
        speck(M, T, F, K); T[(M == B.WALL) | (M == B.DOORM)] *= .5                      # wall and door are ruled, with black between the lines, not flat
    def over(img, Z, cam):
        thread(img, Z, cam, VENT, h, hi=3.4)
        if gone: beads.lay(img, Z, cam, R_(s), key=(.4 + .5 * dk, .5 - .2 * dk, .7 - 1.15 * dk), fill=.8 - .45 * dk)
    k = 1 - .62 * dk
    return B.shot(cam, [p, yo], s, W, H, L=[light(1, tuple(VENT + A_([-.6, -.2, 0])), 1.2 * k, -1, 2.4, skip=-2), light(1, (1.6, -5.4, 1.9), 1.0 * k, 14, 2.4, skip=-2), light(1, (1.1, -3.9, 2.9), .9 * k, -1, 1.2, skip=-2)], ramps={**DARK, **DIM('apprentice'), B.WALL: [0, 1, 1, 2], B.FRAME: [0, 1, 2, 3], B.DOORM: [0, 0, 1, 1]}, over=over, extra=extra, sky=B.outside(3.2, 0), amb=.03, door=.0)
# ------------------------------------------------------------------ X8
@once
def _x8():
    """the beads hang thick where she is going to walk, and nearly nowhere else: strings one behind the other down the middle of the room"""
    g = np.random.default_rng(6); o = beads.hang(81, (0, -1.30, 1.25), (.82, 1.10, 1.15), 430, small=.0020, big=.023, pairs=3, drift=.012, core=1.3) + beads.hang(84, (0, .2, 1.45), (2.5, 2.2, 1.2), 90, small=.0020, big=.020, pairs=1, drift=.02); k = 90
    for y, n, wide_ in ((-.78, 7, .62), (-1.05, 6, .66), (-1.38, 5, .62), (-1.80, 4, .60), (-2.20, 3, .52)):
        for i in range(n): x = wide_ * (2 * (i + .5) / n - 1) + g.normal() * .05; k += 1; o = o + beads.string(k, [(x + g.normal() * .05, y + g.normal() * .05, z) for z in (g.uniform(2.5, 3.05), 1.95, 1.25, g.uniform(.12, .65))], int(g.integers(46, 72)), r=g.uniform(.0060, .0098), tied=.4)
    return o
def bow(b, ax, ay, k, t):
    """she goes along -y, now at ax, ay: a step ahead of her everything bends aside, closes behind her, and goes on swinging a little. k 0..1: how much it does that at all; what is close to her keeps off her at any time"""
    s = ay - b[:, 1]; soft = lambda a, c, x: (lambda u: u * u * (3 - 2 * u))(np.clip((x - a) / (c - a), 0, 1)); low = soft(2.75, 1.95, b[:, 2]); x = b[:, 0] - ax; r0 = np.abs(x) + 1e-6
    push = lambda r, R0, R1, e, g: r + (np.where(r < R1, R0 + (r / R1) ** e * (R1 - R0), r) - r) * g
    r = push(r0, .42, .90, 1.5, soft(.62, .28, np.abs(s)) * low); g = soft(1.12, .42, s) * soft(-1.15, -.22, s) * k * low; r = push(r, .60, 1.34, 1.35, g)
    swing = .055 * np.exp(-np.clip(-s - .5, 0, 9) / .8) * soft(-.4, -.9, s) * np.sin((s + .5) * 5.5 + b[:, 2] * 1.3) * k; b[:, 0] = ax + x / r0 * r + swing; b[:, 1] -= .10 * k * soft(1.25, .7, s) * soft(-.1, .5, s) * np.exp(-(r / .7) ** 2); return b
def X8(t, W, H):
    tt = two(t); mw = cue('makes_way'); T_ = .92; Y0, V_ = .91, .84; q = max(tt - cue('runs_on'), 0.); run = q * q / .5 if q < .25 else q - .125                  # everything stands; then time runs again
    lag = cue('runs_on') + .125
    def ali(t):
        d, y = walk(max(t, 0), T=T_); f = sm(mw - .62, mw - .10, t + lag) * (1 - sm(mw + 1.7, mw + 2.5, t + lag)); hand = tuple(A_(d['handr']) * (1 - f) + A_((.40, .22, 1.41)) * f); return C5.pose('alison', (.0, Y0 - y * V_, 0), frame((0, -1, 0)), **{**d, 'handr': hand, 'elbr': (1, -.3, -.8), 'curlr': .3 + .65 * f, 'idxr': .3 * (1 - f), 'fr': tuple(unit(A_((.06, .10, 1)))) if f > .3 else None, 'nr': (0, 1, -.1) if f > .3 else None, 'look': (0, -5, 1.5), 'act': dict(lid=.86, corner=0., kp=.6, amb=.08)})
    a = off(ali(run), 'buckle'); ax = a['at'][1]
    fl = lambda who, at, fwd, up, **k: C5.pose(who, at, frame(fwd, up), handr=(.46, .12, 1.0), handl=(-.44, .22, 1.12), curlr=.25, curll=.25, footr=(.14, .10, .06, 10, 24), footl=(-.12, -.10, .12, 10, 24), hips=(0, -.06, -.10), chest=(0, 8, 0), head=(0, 10, 6), gripr=0, gripl=0, **k)
    w = math.sin(run * .35); ps = [a, fl('engineer', (-1.95, 1.9, .35), (-.5, .9, .1), (.35 + .05 * w, .1, 1)), off(fl('captain', (-1.35, .1, .25), (-.9, .3, 0), (-.36, .15, 1), broken=1.), 'rings'), fl('steward', (1.70, -.5, .30), (.8, .7, 0), (.30, -.05, 1)), adrift('apprentice', A_((1.55, 1.2, .42)) + unit((-.26, .1, 1)) * .95 * C5.WHO['apprentice']['size'], (.5, .9, 0), (-.26, .1, 1), **YOUNG)]                    # she too turned away; and in the stance that F11 will look at
    ph = (run + lag - 3.75) * 1.25; th_ = -.62 * math.sin(ph); hook = A_([-.05, -.55, 3.15]); lamp = hook + 1.09 * A_([math.sin(th_), .05 * math.sin(ph * .7), -math.cos(th_)])          # to the right while she comes, across behind her, to the left
    b = _x8()(run + 2.); gap0 = np.linalg.norm(np.diff(b[:, :3], axis=0), axis=1); b[:, 0] += .022 * np.sin(b[:, 2] * 2.1 + run * 1.25 + b[:, 0] * .8 + b[:, 1]) * min(run, 1.); b = bow(b, a['at'][0], ax, sm(mw - .12, mw + .40, tt), tt); eye_ = A_((0, -3.95, 1.30))                    # it makes way for her, at her pace; she touches none of it
    for at, R_, k in ((a['handR'][0] + a['handR'][1][1] * .10, .17, sm(mw - .30, mw + .05, tt) * (1 - sm(mw + 1.8, mw + 2.4, tt))), (a['H'] - (0, 0, .02), .19, sm(mw + .5, mw + 1.1, tt))):          # nothing hangs before her finger while it is up, and nothing before her face once she is near
        d = at - eye_; D = np.linalg.norm(d); d /= D; v = b[:, :3] - eye_; z = v @ d; o = v - z[:, None] * d; r = np.linalg.norm(o[:, [0, 2]], axis=1) + 1e-6; R1 = R_ * np.clip(z / D, .05, 1.); g = k * np.clip((D - z) / .25, 0, 1); to = np.where(r < 2 * R1, R1 + r / 2, r); b[:, 0] += o[:, 0] / r * (to - r) * g; b[:, 2] += o[:, 2] / r * (to - r) * g * .35
    tear = np.r_[0, np.cumsum(np.linalg.norm(np.diff(b[:, :3], axis=0), axis=1) > 2.2 * gap0 + .003)]; b[:, 8] = np.where(b[:, 8] > 0, b[:, 8] * 100000 + tear, 0)          # a thread that is pulled too far lets go
    L = [light(1, (0, 4.9, 2.0), 1.0, 3, 3.2), light(1, tuple(lamp + .10 * unit(lamp - hook)), 1.9, 15, 1.15), light(1, (1.5, -3.6, 2.6), .35, -1, 2.4, skip=-2)]
    def extra(M, T, F, K, Z, cam):
        her = [*range(32, 60), *range(176, 192)]; edge(M, T, F, K, Z, cam, d=(.9, .3, -.2), reg=3, power=.9, hard=.45, but=HAIRS, only=her); edge(M, T, F, K, Z, cam, d=(-.9, .3, -.2), reg=3, power=.9, hard=.45, but=HAIRS, only=her)
        edge(M, T, F, K, Z, cam, at=lamp, reach=1.9, reg=15, hard=.20, but=HAIRS, only=her)
        up = sm(mw - .55, mw - .15, tt) * (1 - sm(mw + 1.8, mw + 2.4, tt))
        if up > 0: h, w = M.shape; (hx, hy), hz = px(cam, a['handR'][0] + a['handR'][1][1] * .05, w, h); y, x = np.ogrid[:h, :w]; q = np.isin(M, [32 + C5.SKIN, 32 + C5.GLOVE, 32 + C5.JACKET, 32 + C5.CUFF, 32 + C5.TRIM]) & (np.hypot(x - hx, y - hy) < .21 * w * cam.mm / 36 / hz); T[q] *= 1 - up; K[q] = -1          # her hand is an outline before the lit window
        buckle(M, T, F, K, Z, cam, a); o = (M >= 60) & ((M < 176) | (M >= 192)); K[o] = -1; T[o] = np.minimum(T[o], .60); lamp5(M, T, F, K, Z, cam, hook, lamp, bow=(.10 * math.cos(ph), 0, 0))
    def over(img, Z, cam): beads.lay(img, Z, cam, b, world=tuple(lamp), spark=15, reach=2.4, fill=.8, front=.55)
    cam = Cam((0, -3.95, 1.30), (0, 0, 1.27), 31); hs = [lambda s: C5.heads(ali(run - s))] + [None] * 4
    return B.shot(cam, ps, tt, W, H, L=L, ramps={**DARK, B.TUN: [0, 1, 2, 3, 3], B.GLOWM: [0, 1, 11], **LAMPS, **BUCKLE}, own=(LIT, BUCK), extra=extra, over=over, hist=hs, amb=.03, sky=B.outside(3.4 + .3 * t, .7), cut=1.)
# ------------------------------------------------------------------ A9
BOX = (.625, .40); DIAL9 = (.50, .66, .62)                                             # where the bead comes down; the round of the screen: its middle, its radius as a share of H
HAND = 2 * math.pi / 2.4                                                             # the sweep: one turn in 2.4 s through S1, A12, A9, F10; at its pass (sweep1 + k * 2.4 s of the film) it stands at PASS on the clock, and goes as a clock's hand goes
PASS = math.radians(112)
def hand_at(i, t): return PASS + HAND * (clock.T(i, 0) + t - clock.cue_T('sweep1'))
def on9(deg, r): a = math.radians(deg); return DIAL9[0] + r * math.sin(a) * DIAL9[2] * 9 / 16, DIAL9[1] - r * math.cos(a) * DIAL9[2]
WANT = [on9(112, .35), on9(67, .44), BOX]; ECHO = [(112, .35), (67, .44), (40.5, .551), (104, .62), (16, .82), (57, .97), (94, .90), (131, .78), (152, .60), (203, .5), (236, .75), (263, 1.02), (291, .62), (324, .9), (347, .44), (28, 1.22), (83, 1.27)]          # three that she looks at; and what else the sweep brings up
def _scr(t, w, h, th, gone, sight):
    """the sensors, as in the last film's M3: registers. th: the hand, on the clock; gone: which returns she has thrown out; sight: where her cross-hair is, as shares of W and H"""
    S = np.zeros((h, w), np.uint8); k = w / 1920; c = (int(DIAL9[0] * w), int(DIAL9[1] * h)); R = DIAL9[2] * h; q = lambda v: max(1, int(round(v * k))); pt = lambda x, y: (int(c[0] + x * R), int(c[1] - y * R)); S[np.mgrid[:h, :w][0] % q(13) < q(4)] = 1
    for r in (.35, .70, 1.05, 1.40): cv2.circle(S, c, int(r * R), 4 if r != 1.05 else 11, q(4))
    for a in range(0, 360, 30): x, y = math.cos(math.radians(a)), math.sin(math.radians(a)); cv2.line(S, pt(x * 1.0, y * 1.0), pt(x * 1.08, y * 1.08), 11, q(6))
    Y, X = np.mgrid[:h, :w].astype(np.float32); an = np.arctan2(X - c[0], c[1] - Y); r = np.hypot(X - c[0], Y - c[1]) / R; d = (th - an) % (2 * math.pi); tail = np.clip(1 - d / 1.1, 0, 1); g = an * 60 / math.pi * 1.5; ln_ = np.abs(g - np.floor(g) - .5) * 2 < tail * .75; S[(r < 1.4) & (d < 1.1) & ln_] = 4; S[(r < 1.4) & (d < .030)] = 12
    for i, (deg, u) in enumerate(ECHO):                                                # a return flares when the hand has gone over it, and fades
        a = math.radians(deg); lag = ((th - a) % (2 * math.pi)) / HAND; mine = i < 3 and not gone[i] and math.hypot((sight[0] - WANT[i][0]) * w, (sight[1] - WANT[i][1]) * h) < 30 * k; reg = 12 if lag < .45 or mine else 11 if lag < .95 else 4 if lag < 1.7 else 0
        if (i < 3 and gone[i]) or not reg: continue
        cv2.ellipse(S, c, (int(u * R), int(u * R)), 0, deg - 90 - 1.5 / u, deg - 90 + 1.5 / u, reg, q(13 if lag < .12 else 9))
    x, y = int(sight[0] * w), int(sight[1] * h); cv2.circle(S, (x, y), q(33), 10, q(3))
    for a in range(4): u, v = math.cos(a * math.pi / 2), math.sin(a * math.pi / 2); cv2.line(S, (int(x + u * 33 * k), int(y + v * 33 * k)), (int(x + u * 54 * k), int(y + v * 54 * k)), 10, q(3))
    return S, an, d
@njit(fastmath=True)
def scene9(x, y, z, P): q, m = people(x, y, z, P); return min(q, 50.) * .92, m
@njit(fastmath=True)
def phase9(x, y, z, nx, ny, nz, m, P): return people_phase(x, y, z, m, P)
old.use('dock/things'); import wiper                                                        # A9: her real hand (things/wiper.py)
def flick9(q):
    """one movement of one finger, q seconds from it: 0 beside the tag, 1 past it"""
    return sm(-.06, .09, q) * (1 - sm(.22, .58, q))
def hand9(at, point, u, a, lean=16.):
    """her hand at the glass. point 1: one finger out, 0: flat, for wiping. at: a place on the glass; u 0..1: how far the one finger has gone past it (the wrist stays where it is); a: where the hand points, degrees from the right"""
    HD = wiper.HD; X = lambda e: wiper.frame((math.cos(math.radians(e)) * math.cos(math.radians(lean)), math.sin(math.radians(lean)), math.sin(math.radians(e)) * math.cos(math.radians(lean))), (0, 1, 0)); sh = lambda v: HD.blend(wiper.PRESSED, {**HD.POINT, 'spread': A_([15 - 33 * v, 0., -3., -6.]), 'curl': A_([(9, 12, 6), (64, 84, 46), (70, 88, 48), (72, 84, 46)], float)}, point)
    X0 = X(a - 5); P = HD.pose(f=X0[1], n=X0[2], shape=sh(.5), scale=wiper.SIZE); o = HD.where(P, 0, 'pad') * point + (1 - point) * sum(HD.where(P, i, 'pad') for i in range(3)) / 3; return dict(wr=A_(at, float) - o, X=X(a - 10 * u), sh=sh(u))
def A9(t, W, H):
    tt = t if min(abs(t - cue(q)) for q in ('flick1', 'flick2', 'flick3')) < .30 else two(t); w, h = W * 2, H * 2; cam = Cam((0, -1.55, 1.52), (0, 0, 1.50), 34); D = 2.0; f = w * 34 / 36; at = lambda x, y, dy=0.: cam.eye + (cam.f + cam.r * ((x - .5) * w / f) + cam.u * ((.5 - y) * h / f)) * (D + dy); f1, f2, wb, f3 = cue('flick1'), cue('flick2'), cue('wipes_bead'), cue('flick3'); land = 2.70; th = hand_at('A9', t)
    ups = (cue('return1') + .14, f1 + .48, wb + .80); fl_ = (f1, f2, f3); gone = [t > q for q in fl_]
    # where her cross-hair is; where her hand is
    s1, s2 = sm(f1 + .10, f1 + .40, tt), sm(f2 + .12, f2 + .42, tt); sight = tuple(A_(WANT[0]) * (1 - s1) + A_(WANT[1]) * (s1 - s2) + A_(WANT[2]) * s2); v = sm(wb, wb + .50, tt)
    m1, m2 = sm(f1 + .22, f1 + .60, tt), sm(f2 + .25, wb - .06, tt); fd = lambda i: A_(at(*WANT[i], -.045)) + A_((0, 0, .105)); wipe = A_(at(BOX[0] + .004 + .085 * v, BOX[1] + .006 + .012 * v, -.004 - .05 * (1 - sm(wb - .08, wb + .06, tt)))); m3 = sm(wb + .52, wb + .95, tt)
    pl = fd(0) * (1 - m1) + fd(1) * (m1 - m2) + (wipe * (1 - m3) + fd(2) * m3) * m2; pt_ = 1 - sm(f2 + .35, wb - .25, tt) * (1 - sm(wb + .55, wb + .90, tt)); lift = .045 * (math.sin(math.pi * m1) + math.sin(math.pi * m3)) + .03 * math.sin(math.pi * m2); u = flick9(tt - f1) + flick9(tt - f2) + flick9(tt - f3); a_ = 96 - 8 * m1 + (52 - 20 * v - 88) * (1 - pt_) + 4 * m3
    hd = hand9(pl - A_((0, lift, 0)), pt_, u, a_); in_ = m2; tip = pl
    p = C5.pose('alison', (-.41 + .03 * m1 + .04 * in_ + .05 * v * (1 - m3), .03 * in_, 0), frame((.16, 1, 0)), handr_w=tuple(hd['wr']), elbr=(.9 - .4 * in_, -.4 + .1 * in_, -.7 - .3 * in_), handl=(-.30, .2, 1.0), pelvis=(0, 5 * in_, 0), chest=(9 * in_, 3 + 9 * in_, 4 * v * (1 - m3)), head=(0, 0, 2), look=tuple(at(*sight)), turnmax=60); wiper.on(p, hd)
    st = sm(land - .85, land, t); pr = sm(wb - .14, wb + .04, tt); br = .034 * (1 - .8 * v) * (1 - .30 * pr); drop = at(BOX[0] + .045 * (1 - st) * math.sin(st * 5 + 1) + .085 * v, BOX[1] - .46 * (1 - st) + .012 * v, -.022 - .16 * (1 - st) + .014 * pr)      # her fingers press it flat and take it along
    S, an, lag = _scr(t, w, h, th, gone, sight)
    def sky(M, T, F, K, Z, cam):
        wiper.lay(M, T, F, K, Z, cam, p)
        if v > 0:                                                                       # the smear: it was a bead, so it begins round, with a thicker rim where it lay, and out of that come the strokes of a finger
            Y, X = np.mgrid[:h, :w].astype(np.float32); a = (X / w - (BOX[0] - .018)) / .115; b = (Y / h - (BOX[1] + .004) - .012 * a) / .036; e = np.abs(b + .12 * np.sin(a * 9)) < 1 - .5 * np.clip(a, 0, 1) ** 2; g = np.abs((b * 4.2) % 1. - .5) * 2 > .10 + .75 * np.clip(a, 0, 1) ** 1.6
            x, y = (X - BOX[0] * w) * 1920 / w, (Y - (BOX[1] + .0016) * h) * 1080 / h; r, q = np.hypot(x, y), np.arctan2(y, -x); c = np.clip(np.cos(q), 0, 1); R = (38.4 + 3.4 * c + .9 * np.sin(3 * q + .8) * c) * (.82 + .18 * min(v / .10, 1)); disc = r < R; rim = 5.6 * c ** .6          # in points of a picture 1920 wide, round the place where the bead lay; q: 0 is the left
            e = np.where(x < 0, disc, e & (disc | (a < v * 1.02 - .17 * (1 - v) * (1 - np.sqrt(np.clip(1 - b * b, 0, 1)))) & (a < 1.02))); S[e & (g | disc & (r > R - rim)) & ~((c > .12) & (r < R - rim) & (r > R - rim - 2.2)) & (S != 12) & (S != 10)] = 13
        edge(M, T, F, K, Z, cam, d=(.80, .40, -.30), reg=11, hard=.38, but=HAIRS); T2, K2 = T.copy(), K.copy(); edge(M, T2, F, K2, Z, cam, d=(.80, .40, -.30), reg=12, hard=.16, but=HAIRS); edge(M, T2, F, K2, Z, cam, d=(-.80, .40, -.30), reg=12, hard=.40, but=HAIRS); q = (lag < .75) & (M >= 32); T[q] = T2[q]; K[q] = K2[q]          # where the hand goes by behind her, her edge is bright
        edge(M, T, F, K, Z, cam, d=(-.9, .10, -.35), reg=11, power=.8, hard=.66, but=HAIRS)
        b_ = M < 0; M[b_] = 16 + S[b_]; T[b_] = .5; F[b_] = 0; K[b_] = -1; Z[b_] = D * 1.02
    def over(img, Z, cam):
        near = Z < D * .985; keep = img[near]
        for i, (a, q) in enumerate(zip(ups, fl_)):                                      # blank tags of light, as in X2: one comes up, one finger throws it off
            if t < a or t > q + .62: continue
            z = max(t - q, 0.); o = A_(at(*WANT[i], -.03)) + cam.u * .030; tag(img, Z, cam, o + cam.r * (1.55 * z + 1.6 * z * z) + cam.u * (.30 * z - .5 * z * z), pop(t, a), tilt=.05 - 4.6 * z, yaw=7. * z, w_=.062)
        img[near] = keep
        if t > land - .85 and v < .9:
            body = Z < D * 1.0199; mine_ = img[body]                                     # whatever is not the glass is on this side of it: the bead goes under her fingers, never over them (sky() puts the glass at D * 1.02)
            x, y, d_ = project(cam, drop, w, h); r_ = br / d_ * f; e = 1 - st; k_ = np.zeros(img.shape[:2], np.uint8); cv2.circle(k_, (int(x + r_ * (.14 + e)), int(y + r_ * (.20 + 1.6 * e))), int(r_ * 1.10), 1, -1) if st > .55 else 0; img[(k_ > 0) & (Z > D)] = burin.LIN[0]          # its shadow on the glass comes to meet it
            beads.lay(img, Z, cam, np.array([[*drop, br, .08 * math.exp(-max(t - land, 0) * 3) * math.sin(t * 11) * (t > land) + .05 * math.sin(t * 5) * (t < land), 0, 0, 0, 0]]), key=(-.45, .6, .7), spark=10, fill=1.)
            if t > wb - .30: img[body] = mine_
        fl = np.delete(beads.hang(91, (.1, -.2, 1.5), (1.1, .5, .75), 46, small=.003, big=.018)(t + 3), (6, 11, 41), 0); q = [project(cam, b[:3], 1., .5625) for b in fl]; fl = fl[[not (.47 < x < .72 and .16 < y < .46) for x, y, _ in q]]; beads.lay(img, Z, cam, fl, key=(.2, .1, -.95), spark=12, fill=.35)
    L = [light(1, (.25, .85, 1.75), 1.5, 12, .8), light(0, (-.9, .25, .5), .5, -1), light(0, (.9, .35, .3), .35, -1)]
    return C5.picture(scene9, phase9, cam, pack([p]), L, [(p, None)], {**MINE, **{16 + r: [r, r] for r in range(16)}, **wiper.RAMPS}, W, H, 2, t=tt, far=12, amb=.03, own=OWNS + list(range(16, 32)), sky=sky, over=over, key=(0, .8, .5))
# ------------------------------------------------------------------ A12: a room full of the people she has killed, and a lighthouse
SCR, SCN = A_((2.95, 3.12, 1.70)), unit((-.44, -.90, .04)); SCX = unit(np.cross((0, 0, 1.), SCN)); SCY = np.cross(SCN, SCX); SCR_R = .88         # the round screen at the desk: its middle, where it looks, its right and up as one sees them from the room
GL0, GL1, GL2, GL3, SW, SWF, SWL, SWW = range(264, 272); SWEEP = {SWL: [0, 13, 13], SWW: [0, 4, 12, 10], GL0: [0, 1], GL1: [0, 4], GL2: [11, 11], GL3: [12, 12], SW: [0, 4, 11, 12], SWF: [0, 4, 11, 12]}; CHINA = np.zeros(400, np.bool_); CHINA[[C5.ACT['steward'] + 16, C5.MAT('steward') + C5.PORC]] = True
TUCKED = {**C5.STANCE2, 'head': (0, -16, 0), 'gripr': 0., 'gripl': 0.}                  # the stance the young one copied from Alison in A2
SLACK = dict(handr=(.40, .36, 1.20), handl=(-.42, .30, 1.12), elbr=(1, -.5, -.5), elbl=(-1, -.5, -.5), curlr=.35, curll=.35, footr=(.13, -.10, .10, 10, 40), footl=(-.12, -.22, .20, 8, 48), kneer=(.15, 1, 0), kneel=(-.2, 1, 0), hips=(0, -.05, -.06), chest=(0, 11, 0), head=(4, 15, 5), gripr=0., gripl=0.)
def adrift(who, c, fwd, up, spin=(0, 0, 1), deg=0., **k):
    """somebody who hangs in the air, his middle at c, turned by deg round spin"""
    A = frame(unit(fwd), unit(up)); a = unit(spin); A = A @ C5.turn(a, deg).T; return C5.pose(who, A_(c, float) - A[2] * .95 * C5.WHO[who]['size'], A, **{**SLACK, **k})
@once
def _b12():
    o = beads.hang(121, (2.2, -.2, 1.9), (1.1, 1.2, .75), 170, small=.0022, big=.028, pairs=3, drift=.012)
    for i, (c, r, n) in enumerate((((-.6, 1.4, 1.5), (.9, .7, .5), 80), ((.4, -1.5, 1.2), (.9, .7, .6), 90), ((3.2, 1.6, 1.3), (.6, .8, .6), 70), ((-2.0, -.4, 1.9), (.8, .7, .5), 50))): o = o + beads.hang(130 + i, c, r, n, small=.0022, big=.024, pairs=1, drift=.012)
    return o + beads.string(140, [(1.2, .6, 2.3), (1.7, .2, 1.9), (2.6, .1, 2.0), (3.1, -.4, 1.5)], 40, r=.007, tied=.4)
def slip(img, Z, cam, c, right, up, k=1., **kw):
    """the yellow plate with its hole, adrift: common/plate5.py laid into the linear picture, hidden by what is before it"""
    import plate5 as P5
    im, a = P5.strip(wiped=1., **kw); hh, ww = a.shape; h, w = Z.shape; c = A_(c, float); r = unit(right); u = A_(up, float); u = unit(u - r * (u @ r)); q = [c + r * x * P5.WIDE / 2 * k + u * y * P5.HIGH / 2 * k for x, y in ((-1, 1), (1, 1), (1, -1), (-1, -1))]; v = np.float32([project(cam, p, w, h)[:2] for p in q]); lo = np.maximum(np.floor(v.min(0)).astype(int) - 2, 0); hi = np.minimum(np.ceil(v.max(0)).astype(int) + 3, (w, h))
    if (hi <= lo).any(): return
    m = cv2.getPerspectiveTransform(np.float32([(0, 0), (ww, 0), (ww, hh), (0, hh)]), v - lo.astype(np.float32)); f = max(1, int(ww / max(np.linalg.norm(v[1] - v[0]), 1.))); g = np.dstack([im * a[..., None], a]).astype(np.float32); g = cv2.blur(g, (f, f)) if f > 1 else g; g = cv2.warpPerspective(g, m, tuple(int(e) for e in hi - lo), flags=cv2.INTER_LINEAR); s = slice(lo[1], hi[1]), slice(lo[0], hi[0]); al = g[..., 3:] * (Z[s] > np.linalg.norm(c - cam.eye))[..., None]; img[s] = img[s] * (1 - al) + g[..., :3] * (al > 0)
HIT = A_((4.17, .62, 1.42))                                                            # where A5's shot went into the right wall (figure/film.py: HIT, wound). It is cold now
def _torn(M, Z, cam):
    """the hole in the wall, about half a metre: what is hole, and what is its torn edge"""
    g = np.random.default_rng(12); a = np.linspace(0, 2 * math.pi, 48, endpoint=False); an = np.r_[a, 2 * math.pi]; q = .50 + .16 * np.sin(2 * a + .6) + .13 * g.uniform(-1, 1, 48) + .10 * (np.arange(48) % 2) * g.random(48); q = np.r_[q, q[0]]; h, w = M.shape;                    # figure/film.py's own _tear()
    m = M == B.WALL; j, i = np.nonzero(m); f = w * cam.mm / 36; d = cam.f + ((i + .5 - w / 2) / f)[:, None] * cam.r + ((h / 2 - j - .5) / f)[:, None] * cam.u; p = cam.eye + d / np.linalg.norm(d, axis=1)[:, None] * Z[j, i][:, None]
    y, z = p[:, 1] - HIT[1], p[:, 2] - HIT[2]; e = np.hypot(y, z * 1.25) - np.interp(np.arctan2(z, y) % (2 * math.pi), an, q); on = p[:, 0] > 4.05; H_, R_ = np.zeros_like(m), np.zeros_like(m); k = on & (e < 0); H_[j[k], i[k]] = True; k = on & (e >= 0) & (e < .024 + .02 * np.sin(np.arctan2(z, y) * 9)); R_[j[k], i[k]] = True; return H_, R_
def hand12(t):
    """the same hand, which in this room needs longer where the young one is (the right wall, at the cue) and catches up behind Alison's back; at the cut it is where A9 has it"""
    q = hand_at('A12', t) - PASS; return PASS + q - .38 * math.sin(q) * (1 - sm(4.3, 5.2, t))
GONE = [(A_(f, float) * 1.15, A_(r, float) * 1.1) if k != 5 else (A_((0, 900, -900), float), A_((0, 0, 0), float)) for k, (f, r) in enumerate(AWAY)]                    # the porcelain half has broken off his face (X6)
YOUNG = {**C5.STANCE2, 'handr': (-.075, .085, 1.235), 'handl': (.080, .125, 1.200), 'elbr': (.6, .5, -1), 'elbl': (-.6, .5, -1), 'curlr': .8, 'curll': .8, 'gripr': 0., 'gripl': 0., 'chest': (0, -9, 0)}         # the stance of A2 for an outline: the elbows before her, the hands put away
LOCK11 = [(-.074, .056, .050), (-.112, .022, .036), (-.138, -.036, .010), (-.144, -.100, .006), (-.134, -.160, .036), (-.118, -.205, .092)]                    # her red lock seen from the side: from the temple back over the dark hair, and out of it with a turn upwards
LOCK12 = [(-.074, .056, .050), (-.112, .010, .062), (-.108, -.060, .078), (-.070, -.135, .092), (-.010, -.205, .118), (.050, -.255, .172)]                    # and from her other side: round behind her head, where one sees it
RED_ = C5.ACT['apprentice'] + act5.EXTRA
@once
def _plain(): w = act5.PEOPLE['apprentice']; return w.get('cls', act5.Face)({**w, 'hair': lambda s, p: (lambda o: o[:1] + o[3:-2])(faces5.cut_like_hers(s, p))})
@contextlib.contextmanager
def plain_head():
    """her real head without its floating locks: young() gives her the cloud, which leaves her face free from the side"""
    old_ = act5.face('apprentice'); act5.FACES['apprentice'] = _plain()
    try: yield
    finally: act5.FACES['apprentice'] = old_
def young(M, T, F, K, Z, cam, p, t, ls, lock=None):
    """what the young one has on her that crew5's figure has not: the collar turned up behind, the cloud of hair, her red lock whole"""
    YO = C5.MAT('apprentice'); collar_up(M, T, F, K, Z, cam, p, ls, YO + C5.JACKET, YO + C5.JACKET, gap=84, steep=2.0, low=.045); cloud_hair(M, T, F, K, Z, cam, p, YO + C5.HAIR, t=t, free=84.); wisp(M, T, F, K, Z, cam, p, RED_, [((-.6, -.3, .6), .9)], lock or LOCK11, r=.0110, taper=.62); M[M == YO + C5.CUFF] = YO + C5.JACKET
_a12 = {}
CAM12 = Cam((-2.45, -2.55, 1.98), (.55, .15, 1.62), 29.5)                                       # A3's way of looking, a third nearer
def spot12(u, v, d): c = CAM12; return c.eye + (c.f + c.r * (u - .5) * 36 / c.mm + c.u * (.5 - v) * 9 / 16 * 36 / c.mm) * d          # the place that is at u, v of the frame (shares of W and H), d metres deep
def A12(t, W, H):
    tt = two(t); w, h = W * 2, H * 2; cam = CAM12; th = hand12(t); YO, AL = C5.MAT('apprentice'), C5.MAT('alison')
    if _a12.get('k') != (tt, W):
        sh = A_((2.34, 2.61, 1.42)); glass = sh + cam.r * .27 + A_((0, 0, .41)) + cam.f * (1, 1, 0) * .15
        ali = C5.pose('alison', (2.18, 2.66, 0), frame((.34, 1, 0)), footr=(.07, .02, 0, 8, 0), footl=(-.17, -.16, .22, 14, 44), kneel=(-.5, 1, 0), hips=(.03, 0, .0), chest=(0, 6, 0), handr_w=tuple(glass), elbr=(1, -.2, -.9), fr=(.12, .25, 1), nr=(0, 1, -.2), curlr=.12, handl=(-.36, .10, 1.0), look=tuple(SCR), gripr=0., gripl=.2)
        yo = spot12(.625 - .008 * (tt - 3.2), .395 + .80 * math.exp(-(tt - .8) / .62) - .020 * (tt - 3.2), 1.95); f_ = math.radians(48 + 58 + 6 * (tt - 3.2))                # up from below, in the dark: at the first sweep she is not in the picture yet
        YG = {**YOUNG, 'head': (-24, -22, 0), 'act': dict(lid=.6, corner=0., kp=.5, amb=.03)}; yp = adrift('apprentice', yo, (math.sin(f_), math.cos(f_), 0), (.05, -.06, 1), **YG); yp = off(adrift('apprentice', yo * 2 - yp['H'], (math.sin(f_), math.cos(f_), 0), (.05, -.06, 1), **YG), 'collar'); yp['H'] = yp['H'] + (yp['Cx'][2] * .034 + yp['Cx'][1] * .020) * yp['s']          # her head is where I said
        ps = [ali, adrift('engineer', spot12(.155, .455, 4.9), (.06, -.34, 1), (-.88, .44, .16), (1, 0, .1), 3 * tt - 6), off(adrift('captain', spot12(.885, .50, 4.7), (-.55, .75, .1), (.20, -.10, 1), (.1, .3, 1), -4 * tt, broken=1., bend_to=(.2, .1, 1.), handr=(.72, .16, 1.36), elbr=(.3, -.4, -1), tails=.5), 'rings'),
              adrift('steward', spot12(.612 - .004 * tt, .525 + .006 * tt, 5.2), (-.80, .45, .15), (-.38, -.20, 1), (.2, .2, 1), 5 * tt - 4, act=dict(lid=.5, kp=.6, amb=.05, shards=GONE)), yp]
        L = np.array([light(1, (0, 5.2, 2.1), .55, 3, 3.2, skip=-2), light(1, tuple(SCR + SCN * .12 - SCY * .1), 1.0, 4, .9)], float); th_ = [B.grille(), *[f for f in B.floaters(60 + tt) if np.linalg.norm(f[1:4] - cam.eye) > 2.4]]
        P = B.pack5(ps, B.room(0, 0, None, 1, 0), th_); V = C5.variants(P); M, T, F, K, Z = C5.trace(B.scene, B.phase, w, h, cam.row(), V, L, 30., .03, .5 / cam.mm * 36 / w); B._floorlines(M, F, cam.row()); 
        with plain_head(): C5.dress(M, T, F, K, Z, cam, [(p, None) for p in ps], L, tt, 1., (0, 0, -1), (-.4, -.5, .7))
        B.outside(3.6 + .05 * tt, .35)(M, T, F, K, Z, cam)
        torn = _torn(M, Z, cam); ls = [((-.6, .6, .3), .3)]; young(M, T, F, K, Z, cam, yp, tt, ls, LOCK12); q = M == RED_; M[q] = YO + C5.HAIR; T[q] = 0; collar_up(M, T, F, K, Z, cam, ali, ls, AL + C5.JACKET, AL + C5.JACKET, size=1.05)
        rings(M, T, F, K, Z, cam, coil(ps[2], .9 + .06 * math.sin(tt), 0.), [light(1, (0, 5.2, 2.1), .5, 3, 3.2)]); st = ps[3]; at = st['H'] + (st['Hx'][1] * (.30 + .012 * tt) + st['Hx'][0] * -.10 + st['Hx'][2] * -.05) * st['s']; q = C5.turn(A_((.2, .1, 1.)), 14 * tt - 20); D = q @ A_([cam.r * -.9 + cam.f * .3, -cam.f, cam.u]).T
        old_ = dict(act5.SLOT); act5.SLOT.update(C5.ACT); faces5.shard(M, T, F, K, Z, cam, 'smile', at, right=unit(D[:, 0]), up=unit(D[:, 2]), key=tuple(unit(SCR - at)), kp=.30, scale=st['s'] * 1.15, amb=.05); act5.SLOT.clear(); act5.SLOT.update(old_)                        # the piece with the half smile, still beside him
        her = (M >= YO) & (M < YO + 28) | (M >= C5.ACT['apprentice']) & (M < C5.ACT['apprentice'] + 24); q = K == 4; q &= M < 32; M[q] = SW; K[q] = -1; T[q] = np.clip(T[q] * .95 - .055, 0, .25)                                         # what the glass itself lights: ruled in 4
        leg = np.isin(M, [YO + C5.TROUSER, YO + C5.BOOT]); _a12.clear(); _a12.update(k=(tt, W), v=(M, T, F, K, Z, V, ps), hole=torn, her=her, up=~leg)
    hole, rag = _a12['hole']; her = _a12['her']; M, T, F, K, Z, V, ps = _a12['v']; M, T, F, K, Z = M.copy(), T.copy(), F.copy(), K.copy(), Z.copy()
    B.draw_hoops(M, T, F, K, Z, cam, C5.hoops(9 + tt), [light(1, (0, 5.2, 2.1), .5, 3, 3.2)])
    dial(M, T, F, K, Z, cam, SCR, SCN, SCX, SCY, SCR_R, th, (GL0, GL1, GL2, GL3)); v = head_at(ps[4]) - SCR; lag = (th - math.atan2(v @ SCX, v @ SCY)) % (2 * math.pi)
    if lag < 1.5: wisp(M, T, F, K, Z, cam, ps[4], SWL, [((-.6, .6, .3), .5)], LOCK12, r=.0125, taper=.62)                    # her red lock is seen only when the sheet has been on it
    l_ = M == SWL; edge(M, T, F, K, Z, cam, d=(-.75, .35, -.35), reg=2, power=.95, hard=.45, but=[*HAIRS, SWL]); lp = SCR + (SCX * math.sin(th) + SCY * math.cos(th)) * SCR_R * .95 + SCN * .06
    sweep(B.scene, C5._who, M, T, K, Z, cam.row(), V, SCR, SCN, SCX, SCY, th, math.radians(82), .014, lp, 1.9, 6., SW, SWF, CHINA, SWW); T[l_] = .97; M[l_] = SWL; K[l_] = -1
    k = (hole | rag) & ((M == SW) | (M == B.WALL)); q = k & rag; T[q] = np.where(M[q] == SW, np.minimum(T[q] * 2.2 + .15, .97), .20); M[q] = SW; q = k & hole; M[q] = GL0; T[q] = 0; K[k] = -1                    # the hole in the wall, cold: black, its torn edge catches the light
    k = sm(3.40, 3.75, t)
    if k > .1: q = rimline(M, T, K, her & (Z < 4) & ~l_, max(1., 2.6 * w / 3840 * 2 * k), -1, side=(1, .45), only=_a12['up']); M[q] = SWF; T[q] = .99                              # the glass draws one line round her: hair, collar, shoulder
    dark = {**{C5.MAT(q) + i: [0, 0, 1, 2] for q in ORDER for i in range(28)}, **{C5.ACT[q] + i: [0, 0, 0, 1] for q in ('apprentice', 'steward') for i in range(24)}}
    RA, NR, OW = C5.ramps({**B.RAMPS, B.WALL: [0, 0, 0, 1], B.FLOOR: [0, 0, 1, 2], B.FRAME: [0, 0, 0, 1], B.DESK: [0, 0, 1, 2], B.TUN: [0, 1, 2, 3, 3], B.GLOWM: [0, 1, 4], B.LAMPM: [0, 0], B.STEELM: [0, 0, 1, 2], B.DOORM: [0, 0], **dark, **SWEEP}, B.OWN + tuple(SWEEP)); img = burin.engrave(M, T, F, K, RA, NR, OW, 6.6 * w / 1920, .10, burin.LIN)
    a = math.radians(-14 + 9 * tt); slip(img, Z, cam, spot12(.155 + .006 * tt, .80 - .006 * tt, 2.6), cam.r * math.cos(a) + cam.u * math.sin(a) + cam.f * .35, cam.u * math.cos(a) - cam.r * math.sin(a) + cam.f * .2, n=90, lit=(.5,) * 5)
    # beads: what the sheet touches lights up, and those by the glass; the others are only in the way
    b = _b12()(20 + tt); v = b[:, :3] - SCR; lag = (th - np.arctan2(v @ SCX, v @ SCY)) % (2 * math.pi); hot = lag < math.radians(50); beads.lay(img, Z, cam, b[~hot], world=tuple(SCR + SCN * .2), reach=1.1, spark=0, fill=.06, front=.3); beads.lay(img, Z, cam, b[hot], world=tuple(lp), spark=12, fill=.9, front=.5)
    return burin.down(img, 2)
LOCK_ = [(-.070, .060, .060), (-.118, .085, .076), (-.180, .075, .056), (-.242, .050, .072), (-.292, .040, .118)]                    # her red lock, floating: in the axes of her head
# ------------------------------------------------------------------ F11: what the smile finds
def px(cam, p, W, H):
    """a point of the world on the picture, and how far"""
    v = np.asarray(p, float) - cam.eye; d = float(v @ cam.f); f = W * cam.mm / 36; return np.array([W / 2 + f * (v @ cam.r) / d, H / 2 - f * (v @ cam.u) / d]), d
def burr(M, T, F, K, Z, cam, p, reg=14, side=1, dark=.35, lock=True):
    """(copied from figure/film.py, where it is young(), so that she has the outline of A2) from far away the young one's head is a burr of thin locks and the wall behind shows through it: a body without a head. Here it is made one mass: what lies between the locks near the skull is filled with black, only the rim stays broken; one clean edge of light down the forehead, the nose and the chin (side 1: the picture's right, -1: its left; reg None: none); the dyed lock as thick as a line has to be. Call it last"""
    a = C5.ACT['apprentice']; H, W = M.shape; (x, y), z = px(cam, p['H'], W, H); f = W * cam.mm / 36 / z; r = .38 * f; S = (slice(max(int(y - r), 0), max(int(y + r) + 1, 0)), slice(max(int(x - r), 0), max(int(x + r) + 1, 0))); m, t, k_, zz = M[S], T[S], K[S], Z[S]; hd = (m >= a) & (m < a + 24)
    if not hd.any(): return
    el = lambda d: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(int(round(d * f)), 1) * 2 + 1,) * 2); morph = lambda q, o, d: cv2.morphologyEx(q.astype(np.uint8), o, el(d)) > 0; D = np.linalg.norm(p['H'] - cam.eye); free = zz > D - .17; solid = hd | ((cv2.GaussianBlur(hd.astype(np.float32), (0, 0), max(.0105 * f, .8)) > .44) & free); mass = morph(solid, cv2.MORPH_OPEN, .009) & solid
    gap = solid & ~hd; m[gap] = a + 8; t[gap] = 0.; k_[gap] = -1; zz[gap] = D; h = m == a + 8; t[h] *= dark; k_[h] = -1
    if lock:                                                                    # his one lock: her red, from the parting back over the skull, on the side that we see
        l_ = morph(m == a + 23, cv2.MORPH_DILATE, .005) & solid; m[l_] = a + 23; t[l_] = .95; k_[l_] = -1
        if l_.sum() < (.022 * f) ** 2:
            sg = 1. if (cam.eye - p['H']) @ p['Hx'][0] > 0 else -1.; q = np.linspace(0, 1, 15); V = np.stack([np.interp(q, [0, .25, .5, .75, 1], v) for v in ((.050, .076, .092, .096, .090), (.082, .036, -.026, -.078, -.112), (.066, .092, .078, .036, -.024))], 1) * p['s']; V[:, 0] *= sg; P_ = [px(cam, p['H'] + v @ p['Hx'], W, H)[0] - A_((S[1].start, S[0].start)) for v in V]; c = A_(P_); e = np.gradient(c, axis=0); e /= np.linalg.norm(e, axis=1, keepdims=True); n_ = np.stack([-e[:, 1], e[:, 0]], 1) * (.0115 * f * np.interp(q, [0, .2, .6, 1], [.45, 1., .85, .05]))[:, None]; b = np.zeros(m.shape, np.uint8); cv2.fillPoly(b, [np.round(np.concatenate([c + n_, (c - n_)[::-1]]) * 16).astype(np.int32)], 1, cv2.LINE_8, 4); b = (b > 0) & (free | hd); m[b] = a + 23; t[b] = .95; k_[b] = -1; zz[b] = D - .1; mass |= b; solid |= b
    if reg is not None: n = max(int(round(W * .0019)), 1); o = np.zeros_like(solid); (o.__setitem__((slice(None), slice(0, -n)), solid[:, n:]) if side > 0 else o.__setitem__((slice(None), slice(n, None)), solid[:, :-n])); e = mass & ~o & free & (m != a + 23); m[e] = C5.MAT('captain') + C5.JACKET; t[e] = .97; k_[e] = reg
CUF, TILT11, TURN11 = 30, -17., 17.                                                 # her orange cuffs in the dark. How far her axis is tilted in the middle of the shot; how far she turns round the end of the thread while we look
YAW11 = (4., -4.); LEG11, HAND11, HAIR11 = (5., -3., 1.05), (2., 12., 1.3), (3., 14., 1.6)          # and a little round her own axis, so that the lock comes to our side. How far they stay behind the turn, in degrees: when we come, at last, and in how many seconds
def F11(t, W, H):
    """A2's last picture of the young one once more, only adrift: the same stance from the same side, tilted; black before the violet window, with her red lock, her two orange cuffs, and one line of cyan on the side the thread comes from. She turns round the end of the thread, and what is loose on her comes after: the bent leg, the hands, the hair last. The thread does not move"""
    tt = two(t); AB, fb = A_((.20, 2.62, 0)), unit((-.52, -1, 0)); c = AB + (0, 0, .90); cam = Cam((-2.75, -.62, 1.30), tuple(c + (.02, -.02, .02)), 38); YO = C5.MAT('apprentice')
    u = (lambda q: 1.05 * q - .05 * max(q, 0.) ** 3)(tt / 2.2); late = lambda a, b, tau: b + (a - b) * math.exp(-tt / tau)          # steady, she was turning before we came; a very little slower at the end. late: from a to b, how far something stays behind
    A = frame(fb) @ C5.turn((0, 0, 1.), mix(*YAW11, u)).T @ C5.turn(cam.f, TILT11 - TURN11 * (u - .5)).T; A0 = frame(fb) @ C5.turn(cam.f, TILT11).T; into = lambda v, deg: A_(v, float) @ C5.turn(A @ cam.f, deg).T          # into: a direction of hers, turned in the plane of the picture; + stays behind
    how = dict(turnmax=44, head=(0, 9, 0), handl=(.205, .205, 1.175), curll=.06, curlr=.22, act=dict(lid=.83, corner=.30, fall=.40, down=(0, -.35, -.90), loose=.8, kp=.8, amb=.1, time=3 + tt)); look = A_((.39, 4.03, 2.2)); eyes_ = lambda p: C5.head_at(p) + (p['Hx'][1] * .098 + p['Hx'][2] * .020) * p['s']          # her left hand comes a little farther out than in A2: there one saw it by its light, here only what sticks out is seen
    q0 = C5.stance('apprentice', (0, 0, 0), np.eye(3), look=tuple(look), **{**how, 'fl': (1, .05, .1)}); e0 = eyes_(q0); eyes = c + (e0 - (0, 0, .90)) @ A0; at = eyes - e0 @ A; w_ = lambda v: at + A_(v) @ A          # v: right, forward, up of where she would stand. Her eyes are the one point of her that stays
    sz = q0['s']; hip, foot, knee = q0['j']['hl'] / sz, A_(C5.STANCE2['footl'][:3]), A_(C5.STANCE2['kneel']); dl, dh, dr = late(*LEG11), late(*HAND11), late(*HAIR11)
    p = C5.stance('apprentice', at, A, look=tuple(w_(look)), **{**how, 'fl': tuple(into((1, .05, .1), dh)), 'fr': tuple(into(C5.STANCE2['fr'], dh)), 'footl': (*(hip + into(foot - hip, -dl)), *C5.STANCE2['footl'][3:]), 'kneel': tuple(into(knee, -dl))})
    def extra(M, T, F, K, Z, cam):
        h, w = M.shape; cloud_hair(M, T, F, K, Z, cam, p, YO + C5.HAIR, t=tt, long=.165, r=.0095, free=40., drag=(cam.f, dr)); burr(M, T, F, K, Z, cam, {**p, 'Hx': p['Hx'] @ C5.turn(cam.f, .5 * dr).T}, None); who = M >= 32; red = M == RED_; n_, lab, st, _ = cv2.connectedComponentsWithStats(red.astype(np.uint8), connectivity=8); red = lab == 1 + st[1:, 4].argmax() if n_ > 1 else red; y, x = np.mgrid[:h, :w]; f = w * cam.mm / 36; cuff = np.zeros(M.shape, bool)
        for q in 'rl':                                                              # a band across the forearm, not the whole roll of cloth: 43 % of its length, straight sides, one dark line round it
            (a, b), z = px(cam, p['j']['w' + q], w, h); e_ = unit(px(cam, p['j']['w' + q], w, h)[0] - px(cam, p['j']['e' + q], w, h)[0]); H_ = p['hand' + q.upper()]; e_ = unit(.25 * e_ + .75 * unit(px(cam, H_[0] + H_[1][1] * .14, w, h)[0] - (a, b))) if q == 'l' else e_; c_ = (M == YO + C5.CUFF) & (np.hypot(x - a, y - b) < .13 * f / z)
            if not c_.any(): continue
            d = (x - a) * e_[0] + (y - b) * e_[1]; lo, hi = d[c_].min(), d[c_].max(); d = (d - (lo + hi) / 2) / (hi - lo) - (.13 if q == 'l' else 0.); m = c_ & (np.abs(d) < .215)
            if q == 'l' and m.any(): e = (y - b) * e_[0] - (x - a) * e_[1]; lo, hi = e[m].min(), e[m].max(); m = who & (np.abs(d) < .215) & (np.abs(e - (lo + hi) / 2) < .44 * (hi - lo))          # this one lies before her: its ends are cut straight too
            cuff |= m & (np.abs(d - .075) > .020)
        line_ = ~red & ~cuff & ~np.isin(M, HAIRS) & ((M < C5.ACT['apprentice']) | (M >= C5.ACT['apprentice'] + 24)); M[who & ~red & ~cuff] = YO + C5.JACKET; T[who] = 0.; K[who] = -1; rimline(M, T, K, who, max(1., 3.6 * w / 3840), 12, side=(1, .45), only=line_)          # one black: not even the white of an eye
        T[red] = .97; M[cuff] = CUF; T[cuff] = .97; K[cuff] = -1; B.outside(3. + .02 * tt, .0)(M, T, F, K, Z, cam); e = (M == B.TUN) & ~who; r = np.hypot((x / w - .5) / .60, (y / h - .5) / .66); T[e] = np.clip((T[e] * .58 + .54) * (1.04 - np.clip((r[e] - .40) / .60, 0, 1) ** 1.3 * 1.04), 0, .97)
    def over(img, Z, cam):
        thread(img, Z, cam, eyes - cam.r * 2.6 + cam.u * .62 - cam.f * .9, eyes, root=.0, dart=0., r=.0022, lo=1.5)
        b = beads.hang(131, tuple(c + cam.r * .92 + cam.u * .12), (.34, .4, .48), 10, small=.006, big=.026, pairs=1)(4 + tt); b[:, :3] = eyes + (b[:, :3] - eyes) * (1 + (tt - 1.1) / 7.5); beads.lay(img, Z, cam, b, key=(-.6, .5, .5), spark=10, fill=.6)          # the drops left her when it hit her, all at once: the farther out, the faster
    return B.shot(cam, [p], tt, W, H, L=[light(0, (0, 0, 1), .01, -1, 1.)], blank=True, extra=extra, over=over, amb=.0, own=(CUF,), ramps={CUF: [14, 14], B.TUN: [0, 1, 2, 3, 3]})
