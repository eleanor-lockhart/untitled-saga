"""Alison's shots from the wall: X2 the sight, X3 the muzzle, X4 the engineer, X5 the captain, X6 the porcelain man, X8 she walks through them, A9 the screen.
Time stands; the camera goes round. One thread of C in each, tied at both ends. Shared parts: bt.py (here), beads.py, crew5.py, bridge5.py, faces5.py."""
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
VEIL = -.86                                                                         # a curtain of beads hangs across her way, at this y
@once
def _x8():
    g = np.random.default_rng(6); o = beads.hang(81, (0, -.2, 1.35), (2.4, 2.6, 1.35), 330, small=.0020, big=.030, pairs=3, drift=.02) + beads.hang(84, (0, VEIL, 1.32), (2.3, .13, 1.40), 700, small=.0020, big=.026, pairs=4, drift=.008, core=2.)
    for i in range(9): x = -1.65 + .41 * i + g.normal() * .06; o = o + beads.string(90 + i, [(x + g.normal() * .10, VEIL + g.normal() * .05, z) for z in (g.uniform(2.5, 3.0), 2.0, 1.35, g.uniform(.3, .8))], int(g.integers(46, 70)), r=g.uniform(.007, .011), tied=.4)
    return o
def X8(t, W, H):
    tt = two(t); mw = cue('makes_way'); T_ = .92; Y0, V_ = .91, .84; q = max(tt - cue('runs_on'), 0.); run = q * q / .5 if q < .25 else q - .125                  # everything stands; then time runs again
    lag = cue('runs_on') + .125
    def ali(t):
        d, y = walk(max(t, 0), T=T_); f = sm(mw - .65, mw - .20, t + lag) * (1 - sm(mw + 2.0, mw + 2.7, t + lag)); hand = tuple(A_(d['handr']) * (1 - f) + A_((.17, .40, 1.24)) * f); return C5.pose('alison', (.0, Y0 - y * V_, 0), frame((0, -1, 0)), **{**d, 'handr': hand, 'elbr': (1, -.4, -.5), 'curlr': .3 + .65 * f, 'idxr': .3 * (1 - f), 'fr': tuple(unit(A_((0, .35, 1)))) if f > .3 else None, 'nr': (0, 1, -.2) if f > .3 else None, 'look': (0, -5, 1.5), 'act': dict(lid=.86, corner=0., kp=.6, amb=.08)})
    a = off(ali(run), 'buckle'); ax = a['at'][1]; shut_ = mw + 1.65
    fl = lambda who, at, fwd, up, **k: C5.pose(who, at, frame(fwd, up), handr=(.46, .12, 1.0), handl=(-.44, .22, 1.12), curlr=.25, curll=.25, footr=(.14, .10, .06, 10, 24), footl=(-.12, -.10, .12, 10, 24), hips=(0, -.06, -.10), chest=(0, 8, 0), head=(0, 10, 6), gripr=0, gripl=0, **k)
    w = math.sin(run * .35); ps = [a, fl('engineer', (-1.95, 1.9, .35), (-.5, .9, .1), (.35 + .05 * w, .1, 1)), off(fl('captain', (-1.35, .1, .25), (-.9, .3, 0), (-.36, .15, 1), broken=1.), 'rings'), fl('steward', (1.70, -.5, .30), (.8, .7, 0), (.30, -.05, 1)), fl('apprentice', (1.55, 1.2, .42), (.5, .9, 0), (-.26, .1, 1))]
    ph = (run + lag - 3.75) * 1.25; th_ = -.62 * math.sin(ph); hook = A_([-.05, -.55, 3.15]); lamp = hook + 1.09 * A_([math.sin(th_), .05 * math.sin(ph * .7), -math.cos(th_)])          # to the right while she comes, across behind her, to the left
    # they make way: from her finger a round door opens in the curtain, its rim thick with what was in it; when she is through, it shuts behind her
    b = _x8()(run + 2.); gap0 = np.linalg.norm(np.diff(b[:, :3], axis=0), axis=1); b[:, 0] += .030 * np.sin(b[:, 2] * 2.1 + run * 1.25 + b[:, 0] * .8) * min(run, 1.); soft = lambda u: np.clip(u, 0, 1) ** 2 * (3 - 2 * np.clip(u, 0, 1)); cx, zc, R_ = -.04, 1.30, .66; dx, dz = b[:, 0] - cx, b[:, 2] - zc; r = np.hypot(dx, dz) + 1e-6; veil = np.abs(b[:, 1] - VEIL) < .40; w = (tt - mw - r / 2.4) / .85; g_ = soft(w) * (1 + .10 * np.sin(np.clip(w - .9, 0, 1) * 6.283)) * (1 - soft((tt - shut_) / 1.15)) * veil
    q = 1.65 * R_; to = np.where(r < q, R_ + (r / q) ** 1.8 * (q - R_), r); r2 = r + (to - r) * g_; b[:, 0] = cx + dx * r2 / r; b[:, 2] = np.clip(zc + dz * r2 / r, .03, 3.05); b[:, 1] -= .10 * np.exp(-((r - 2.4 * np.maximum(tt - mw, 0)) / .22) ** 2) * (tt > mw) * veil                      # a soft wave
    dx = b[:, 0] - a['at'][0]; k = np.abs(dx) + 1e-6; near_ = np.clip(1.4 - np.abs(b[:, 1] - ax) / .45, 0, 1); b[:, 0] += np.where(k < .40, np.sign(dx) * (.40 - k) * .8, 0) * near_ * (b[:, 2] < 1.85)           # she touches none of them
    tear = np.r_[0, np.cumsum(np.linalg.norm(np.diff(b[:, :3], axis=0), axis=1) > 2.2 * gap0 + .003)]; b[:, 8] = np.where(b[:, 8] > 0, b[:, 8] * 100000 + tear, 0)          # a thread that is pulled too far lets go
    L = [light(1, (0, 4.9, 2.0), 1.0, 3, 3.2), light(1, tuple(lamp + .10 * unit(lamp - hook)), 1.9, 15, 1.15), light(1, (1.5, -3.6, 2.6), .35, -1, 2.4, skip=-2)]
    def extra(M, T, F, K, Z, cam):
        her = [*range(32, 60), *range(176, 192)]; edge(M, T, F, K, Z, cam, d=(.9, .3, -.2), reg=3, power=.9, hard=.45, but=HAIRS, only=her); edge(M, T, F, K, Z, cam, d=(-.9, .3, -.2), reg=3, power=.9, hard=.45, but=HAIRS, only=her)
        edge(M, T, F, K, Z, cam, at=lamp, reach=1.9, reg=15, hard=.20, but=HAIRS, only=her)
        buckle(M, T, F, K, Z, cam, a); o = (M >= 60) & ((M < 176) | (M >= 192)); K[o] = -1; T[o] = np.minimum(T[o], .60); lamp5(M, T, F, K, Z, cam, hook, lamp, bow=(.10 * math.cos(ph), 0, 0))
    def over(img, Z, cam): beads.lay(img, Z, cam, b, world=tuple(lamp), spark=15, reach=2.4, fill=.8, front=.55)
    cam = Cam((0, -3.95, 1.30), (0, 0, 1.27), 31); hs = [lambda s: C5.heads(ali(run - s))] + [None] * 4
    return B.shot(cam, ps, tt, W, H, L=L, ramps={**DARK, B.TUN: [0, 1, 2, 3, 3], B.GLOWM: [0, 1, 11], **LAMPS, **BUCKLE}, own=(LIT, BUCK), extra=extra, over=over, hist=hs, amb=.03, sky=B.outside(3.4 + .3 * t, .7), cut=1.)
# ------------------------------------------------------------------ A9
BOX = (.625, .40)
def _scr(t, w, h):
    """the sensors, as in the last film's M3: registers"""
    S = np.zeros((h, w), np.uint8); k = w / 1920; c = (int(.50 * w), int(.66 * h)); R = .62 * h; q = lambda v: max(1, int(round(v * k))); pt = lambda x, y: (int(c[0] + x * R), int(c[1] - y * R)); S[np.mgrid[:h, :w][0] % q(13) < q(4)] = 1
    for r in (.35, .70, 1.05, 1.40): cv2.circle(S, c, int(r * R), 4 if r != 1.05 else 11, q(4))
    for a in range(0, 360, 30): x, y = math.cos(math.radians(a)), math.sin(math.radians(a)); cv2.line(S, pt(x * 1.0, y * 1.0), pt(x * 1.08, y * 1.08), 11, q(6))
    f = cue('found'); bx, by = BOX[0] * w - c[0], c[1] - BOX[1] * h; ab = math.atan2(by, bx); sw = ab + 2.05 * (f - t); Y, X = np.mgrid[:h, :w].astype(np.float32); an = np.arctan2(c[1] - Y, X - c[0]); r = np.hypot(X - c[0], Y - c[1]) / R; d = (an - sw) % (2 * math.pi); tail = np.clip(1 - d / 1.1, 0, 1); g = an * 60 / math.pi * 1.5; ln_ = np.abs(g - np.floor(g) - .5) * 2 < tail * .75; S[(r < 1.4) & (d < 1.1) & ln_] = 4; S[(r < 1.4) & (d < .030)] = 12
    return S
@njit(fastmath=True)
def scene9(x, y, z, P): q, m = people(x, y, z, P); return min(q, 50.) * .92, m
@njit(fastmath=True)
def phase9(x, y, z, nx, ny, nz, m, P): return people_phase(x, y, z, m, P)
old.use('dock/things'); import wiper                                                        # A9: her real hand (things/wiper.py)
def A9(t, W, H):
    tt = two(t); w, h = W * 2, H * 2; S = _scr(tt, w, h); cam = Cam((0, -1.55, 1.52), (0, 0, 1.50), 34); D = 2.0; f = w * 34 / 36; at = lambda x, y, dy=0.: cam.eye + (cam.f + cam.r * ((x - .5) * w / f) + cam.u * ((.5 - y) * h / f)) * (D + dy); wb, fd = cue('wipes_bead'), cue('found'); land = fd + 1.05; blink = tt - fd > .5 or (tt - fd) % .25 < .125
    u = sm(land + .45, wb - .05, tt); v = sm(wb, wb + .55, tt); bk = sm(wb + .95, wb + 1.6, tt); tip = at(BOX[0] + .004 + .085 * v, BOX[1] + .006 + .012 * v, -.004 - .05 * (1 - sm(wb - .06, wb + .16, tt))); hd = wiper.hand(tip, u, v, bk, (.30, .10, .95)); in_ = u * (1 - .7 * bk)
    p = C5.pose('alison', (-.42 + .06 * in_ + .05 * v * (1 - bk), .03 * in_, 0), frame((.16, 1, 0)), handr_w=tuple(hd['wr']), elbr=(1 - .5 * u, -.5 + .2 * u, -.6 - .4 * u), handl=(-.30, .2, 1.0), pelvis=(0, 5 * in_, 0), chest=(9 * in_, 3 + 13 * in_, 4 * v * (1 - bk)), head=(0, 0, 2), look=tuple(at(*BOX)), turnmax=60); wiper.on(p, hd)
    st = sm(fd + .10, land, t); pr = sm(wb - .14, wb + .04, tt); br = .034 * (1 - .8 * v) * (1 - .30 * pr); drop = at(BOX[0] + .045 * (1 - st) * math.sin(st * 5 + 1) + .085 * v, BOX[1] - .46 * (1 - st) + .012 * v, -.022 - .16 * (1 - st) + .014 * pr)      # her fingers press it flat and take it along
    def sky(M, T, F, K, Z, cam):
        wiper.lay(M, T, F, K, Z, cam, p, (*at(*BOX, -.10), .9 * (tt > fd) * blink, .22))
        if v > 0:                                                                       # the smear: strokes of a finger
            Y, X = np.mgrid[:h, :w].astype(np.float32); a = (X / w - (BOX[0] - .018)) / .115; b = (Y / h - (BOX[1] + .004) - .012 * a) / .036; e = (np.abs(b + .12 * np.sin(a * 9)) < 1 - .5 * np.clip(a, 0, 1) ** 2) & (a > 0) & (a < v * 1.02); g = np.abs((b * 4.2) % 1. - .5) * 2 > .10 + .75 * np.clip(a, 0, 1) ** 1.6; S[e & g] = 13
        if tt >= fd: z = 32 * w / 1920 * (1 + 1.2 * (1 - sm(fd, fd + .25, tt))); x, y = BOX[0] * w, BOX[1] * h; S[int(y - z * 1.12):int(y + z * 1.12), int(x - z * 1.12):int(x + z * 1.12)] = 0; sign_draw(S, BOX[0] * w, BOX[1] * h, z, reg=13 if blink else 2, frame=15)
        edge(M, T, F, K, Z, cam, d=(.80, .40, -.30), reg=12, hard=.28, but=HAIRS); edge(M, T, F, K, Z, cam, d=(-.9, .10, -.35), reg=11, power=.8, hard=.66, but=HAIRS)
        b_ = M < 0; M[b_] = 16 + S[b_]; T[b_] = .5; F[b_] = 0; K[b_] = -1; Z[b_] = D * 1.02
    def over(img, Z, cam):
        if t > fd and v < .9:
            x, y, d_ = project(cam, drop, w, h); r_ = br / d_ * f; e = 1 - st; k_ = np.zeros(img.shape[:2], np.uint8); cv2.circle(k_, (int(x + r_ * (.14 + e)), int(y + r_ * (.20 + 1.6 * e))), int(r_ * 1.10), 1, -1) if st > .55 else 0; img[(k_ > 0) & (Z > D)] = burin.LIN[0]          # its shadow on the glass comes to meet it
            beads.lay(img, Z, cam, np.array([[*drop, br, .08 * math.exp(-max(t - land, 0) * 3) * math.sin(t * 11) * (t > land) + .05 * math.sin(t * 5) * (t < land), 0, 0, 0, 0]]), key=(-.45, .6, .7), spark=10, fill=1.)
        fl = np.delete(beads.hang(91, (.1, -.2, 1.5), (1.1, .5, .75), 46, small=.003, big=.018)(t + 3), (6, 11, 41), 0); beads.lay(img, Z, cam, fl, key=(.2, .1, -.95), spark=12, fill=.35)
    g = 1 + .3 * sm(fd, fd + .3, tt); L = [light(1, (.25, .85, 1.75), 1.5 * g, 12, .8), light(0, (-.9, .25, .5), .5, -1), light(0, (.9, .35, .3), .35, -1), light(1, tuple(at(*BOX, -.15)), .8 * (tt > fd) * blink, 13, .30, skip=-2)]
    return C5.picture(scene9, phase9, cam, pack([p]), L, [(p, None)], {**MINE, **{16 + r: [r, r] for r in range(16)}, **wiper.RAMPS}, W, H, 2, t=tt, far=12, amb=.03, own=OWNS + list(range(16, 32)), sky=sky, over=over, key=(0, .8, .5))
