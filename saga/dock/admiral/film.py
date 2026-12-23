"""B1, B2, F6, F8, F10: the warship from inside; the admiral; the captain of the freighter, who reads the plate; and Alison, alone at the screen."""
import crimson, old; old.use('shift/host', 'shift/common', 'alison/common')
import math, functools, numpy as np, burin, hand
from ease import sm, two, keys, blink
from clock import cue, LEN
import nave5 as NV

# ================================================================== B1: the nave
def B1(t, W, H):
    """a church of steel. They sit with their heads bent; then every one of them is turned to her, by the same angle, in the same instant, and his lamp with him: a needle of light from each, and what was a black outline before the window is somebody. Obedience, seen as light"""
    a = cue('heads_turn'); q = two(t); u = sm(a, a + .34, q); y = -1.6 + 1.9 * (t / LEN['B1']); lit = sm(a + .16, a + .50, q)
    S = NV.picture(W, H, eye=(0, y, .70), turn=-78 * u, nod=-34 * (1 - u), glow=1.35 - .95 * u, body=-66 * u, found=lit); return NV.finish(S, W, body=-66 * u, found=u)
B1.on = 1

# ================================================================== close shots: a head, what is behind it, who lights it
import act5, admiral5
from act5 import pose, put
DARK, RAY, GLASS, HSK, HNA, HRI, INK, HCL = range(8)
RAMP = np.zeros((32, 8), np.int64); NR = np.full(32, 2, np.int64); OWN = np.ones(32, np.int64)
for m, r in {DARK: [0, 1, 8, 9], RAY: [0, 1, 8, 9, 10], GLASS: [8, 9, 10], HSK: [0, 1, 2, 14, 15], HNA: [2, 14, 15], HRI: [0, 1, 8, 9, 10], INK: [0, 0], HCL: [0, 1, 2, 3]}.items(): RAMP[m, :len(r)] = r; NR[m] = len(r)
TAB = act5.tables(RAMP, NR, OWN)
DUR = dict(gaze=.10, drift=.3, spark=.1, pupil=.35, lid=.14, wide=.12, lidlow=.2, browin=.2, browout=.2, knit=.25, cheek=.28, corner=.28, stretch=.28, part=.25, jaw=.25, press=.25, pout=.25, yaw=.62, pitch=.55, roll=.7, body=.8, push=.3)
WAIT = dict(yaw=.11, pitch=.11, roll=.16, body=.25)                  # the eyes go first
def act_(t, *K, slow=1., base=None):
    """K: (second, {numbers}, [how much slower than usual]). A number stays until another is asked for"""
    v = dict(base or {}); v.setdefault('gaze', (0., -1.25, 0.))
    for k in K:
        s = slow * (k[2] if len(k) > 2 else 1.); a = k[0]
        for n, x in k[1].items():
            u = sm(a + WAIT.get(n, 0) * s, a + (WAIT.get(n, 0) + DUR.get(n, .25)) * s, t); y = v.get(n, act5.REST[n]); two_ = isinstance(x, (tuple, list)) or isinstance(y, (tuple, list))
            if two_ and n != 'gaze': x = x if isinstance(x, (tuple, list)) else (x, x); y = y if isinstance(y, (tuple, list)) else (y, y)
            v[n] = tuple(p + (q - p) * u for p, q in zip(y, x)) if two_ else y + (x - y) * u
    return v
def lidded(v, t, *at):
    for a in at: v['lid'] = v.get('lid', 1.) * blink(t, a)
    return v
def grid(w, h):
    """the page: x to the right, y up, in widths, from its middle"""
    y, x = np.mgrid[:h, :w].astype(np.float32); return (x + .5 - w / 2) / w, (h / 2 - y - .5) / w
def frame(W, H, room, things, cam, tab=TAB, fine=1., gap=.10, over=None):
    """room(x, y, line) -> M, T, F: a flat picture behind. things: dicts for act5.put, or functions of (M, T, F, K, Z, cam)"""
    ss = 3 if W < 700 else 2; w, h = W * ss, H * ss; pitch = max(6.2 * W / 1920, 2.7) * ss * fine; X, Y = grid(w, h); m, T, f = room(X, Y, pitch / w); M = m.astype(np.int16); T = np.clip(T, .003, .985).astype(np.float32); F = f.astype(np.float32); K = np.full((h, w), -1, np.int8); Z = np.full((h, w), 1e9, np.float32)
    for p in things:
        if callable(p): p(M, T, F, K, Z, cam)
        else: put(M, T, F, K, Z, cam, **p)
    im = burin.engrave(M, T, F, K, *tab, pitch, gap, burin.LIN)
    if over: im = over(im, M, Z, cam)                                   # over: a last word, on the engraved picture
    return burin.down(im, ss)

# ================================================================== B2, F8: the admiral. The shadow of her cap is what acts
ACAM = dict(eye=(.0, -1.08, -.165), look=(0, 0, -.046), mm=66)
def sunwall(x, y, pw):
    """behind her, unlit: the wall round the window. A ring, and the rays of the sun, going out from behind her head"""
    cx, cy = 0., .045; X, Y = x - cx, y - cy; r = np.hypot(X, Y); a = (np.arctan2(X, Y) / 6.283185 * 64 + .5) % 64; i = np.floor(a); L = np.where(i % 2 == 0, .62, .42); wd = .30 * np.clip(1 - (r - .235) / L, 0, 1); m = np.zeros(x.shape, np.int16); T = .06 + .12 * np.exp(-r * 3.); f = r / pw
    q = (r > .235) & (np.abs(a - i - .5) < wd); T = np.where(q, .50 - .32 * np.clip((r - .235) / .5, 0, 1), T); q = np.abs(r - .210) < .0022; T = np.where(q, .62, T); return m, T, f
def admiral(v, **k): return dict(who='admiral', at=(0, 0, 0), p=pose(**v), **{**admiral5.STERN, **k})
def she(v, **k): p = admiral(v, **k); return [p, admiral5.upper_lip('admiral', p['at'], p['p'])]
def B2(t, W, H):
    """the shadow of the peak lies over her eyes; the chin comes up, and it goes up over them. She looks at us as one looks at a map; then down"""
    t = two(t); a, b = cue('eyes_out'), cue('looks_down')
    v = act_(t, (a - .15, dict(pitch=9.5), 1.9), (b, dict(gaze=(.02, -.34, -.40), lid=.80), 1.6), (b + .15, dict(pitch=6.), 1.6), base=dict(pitch=-12., gaze=(0., -1.25, -.10), lid=.92)); v['spark'] = sm(-3., 3., v['pitch'])
    return frame(W, H, sunwall, she(v), burin.Cam(**ACAM))
B2.on = 2
import rite
RITE8 = 8                                                             # where the materials of rite.py begin in the table of F8
def table8():
    R, N, O = RAMP.copy(), NR.copy(), OWN.copy()
    for m, r in rite.RAMPS.items(): R[RITE8 + m] = r[-1]; R[RITE8 + m, :len(r)] = r; N[RITE8 + m] = len(r)
    return act5.tables(R, N, O)
TAB8 = table8(); BACK8 = dict(eye=(.0, -1.60, -.218), look=(0, 0, -.166))
@functools.lru_cache(1)
def longer(fall=200., n=101):
    """from the camera's second place one sees below the last ring of her greatcoat and the last row of act5's net (the tunic). From there both go on, straight down, out of the picture: the same normals and the same ruling (the coat down its folds, the tunic round the body). -> sheets, to be put behind those of admiral5.
    act5's map of shadows ends 260 mm from the middle of the head, seen from the lamp, and what is lower is lit in full: the tunic crosses that edge and would be a step lighter from there on. So the same map is made once more, half its height lower, and the tunic's own tone carries what act5 leaves out"""
    s = act5.face('admiral'); mine = s.cache['coat0']; coat = max((q for q in mine if q[6] == 100 + act5.EXTRA), key=lambda q: -q[0][..., 2].min()); down = lambda A: (A[-1] - A[-2]) / (A[-2] - A[-1])[:, 2:]; none = lambda A: np.zeros((A.shape[0] - 1, A.shape[1] - 1), np.bool_); rep = lambda a, n: np.repeat(a[-1:], n, 0); y = np.linspace(0, fall, n)[:, None]
    X = coat[0][-1] + down(coat[0]) * y[::10, :, None]; low = (X, *(rep(a, len(X)) for a in coat[1:5]), none(X), coat[6])
    S, N_, cav, line = s.build(act5.pose())[:4]; Y = S[-1] + down(S) * y[..., None]; one = np.ones(Y.shape[:2]); cv = (np.clip(1 - s.w['cav'] * np.clip(cav, -.12, 1.4), .12, 1.12) * np.clip(1 - .16 * line, .2, 1))[-1]; vv = act5.GVV[-1] + (act5.GVV[-1] - act5.GVV[-2]) / (S[-2] - S[-1])[:, 2] * y
    q = admiral5.STERN; to = lambda v: V8(-v[0], -v[1], v[2]) / np.linalg.norm(v); k, f = to(q['key']), to(q['fill']); r = np.cross(k, (0, 0, 1.)); r /= np.linalg.norm(r); u = np.cross(r, k); N1 = 1100; tex = N1 / 520.; c0 = V8(0, 0, -40); a0, b0 = c0 @ r - 260, c0 @ u - 520      # half a map lower, on the same grid
    SM = np.full((N1, N1), 1e9, np.float32); no = np.zeros((1, 1), np.int16), np.zeros((1, 1, 1), np.float32), np.zeros((1, 1), np.int8); B = S[act5.GVV[:, 0] < -236]; b1 = np.ones(B.shape[:2])
    for A, u_, v_, sk, kd in [(q_[0], q_[3], q_[4], q_[5], q_[6]) for q_ in (*mine, low)] + [(B, b1, b1, none(B), 100 + act5.CLOTH), (Y, one, one, none(Y), 100 + act5.CLOTH)]: act5.raster(np.stack([(A @ r - a0) * tex, (A @ u - b0) * tex, -(A @ k)], -1).astype(np.float32), np.stack([u_, v_], -1).astype(np.float32), kd, act5.TAB, np.zeros(32), SM, *no, sk)
    n_ = N_[-1] / np.linalg.norm(N_[-1], axis=1, keepdims=True); n_ = n_ * np.sign(n_[:, 1:2] + 1e-9); ns = np.maximum(n_ @ k, 0.); g = np.arange(-3, 4) * 2.2; d = Y @ k + 1.2 + 2.2 * (1 - ns); fx, fy = (Y @ r - a0) * tex, (Y @ u - b0) * tex; true = one * 0; his = one * 0
    for p_ in g:
        for r_ in g: ii, jj = (fx + p_).astype(int), (fy + r_).astype(int); ok = (ii >= 0) & (ii < N1) & (jj >= 0) & (jj < N1); dark = ok & (-SM[np.clip(jj, 0, N1 - 1), np.clip(ii, 0, N1 - 1)] > d); true += ~dark / 49; his += ~(dark & (jj >= N1 // 2)) / 49
    lamp = q['kp'] * (ns * .92 + .08) * (ns > 0); rest = q['amb'] * (.7 + .3 * n_[:, 2]) + .10 * np.maximum(n_ @ f, 0)
    return [low, (Y, rep(N_, n), cv * (rest + lamp * true) / (rest + lamp * his), vv / 60, one, none(Y), 100 + act5.CLOTH)]
def F8(t, W, H):
    """she has the answer. The chin goes down and the shadow comes down, over brow, eyes, cheekbones. The mouth does not move. She stays like that. The camera goes back a step: a blank helmet is held up to her, and her thumb makes the cross on it, down, across. Rank is the cross on a face, and this is who gives it"""
    q = t; t = two(t); a = cue('eyes_covered'); u = sm(a - 1.7, a + 1.1, t); v = act_(t, base=dict(gaze=(0., -1.25, -.10), lid=.90)); v['pitch'] = 9.5 - 23.5 * u; v['spark'] = sm(-4., 2., v['pitch']); b = cue('helmet_in'); away = sm(b - .55, b + .75, t); e = LEN['F8'] - 8 / 24; down = sm(b + .15, b + .45, t) * (1 - sm(e - .09, e, t)); us = np.array(v['gaze']) * (1 - away) + np.array(BACK8['eye']) * away
    v['gaze'] = tuple(us * (1 - down) + np.array((0, -.46, -.36)) * down); v['lid'] = .90 - .14 * down      # her eyes are on the helmet; for the last eight frames they are on us
    if away <= 0: return frame(W, H, sunwall, she(v, fp=.10), burin.Cam(**ACAM))
    m_ = lambda k: tuple(np.array(ACAM[k]) * (1 - away) + np.array(BACK8[k]) * away); cam = burin.Cam(m_('eye'), m_('look'), ACAM['mm']); e = V8(0, 3., .384) - cam.eye; k = (1.08 + 3) / (e @ cam.f); c = (e @ cam.u) / (e @ cam.f) * cam.mm / 36
    def room(x, y, pw): return sunwall(x / k, (y - c) / k + .045, pw / k)
    L = [burin.light(0, (-.30, -.80, .62), .92, -1), burin.light(0, (.75, -.55, -.10), .16, -1)]; dark = sm(b - .1, b + .8, t); s0 = act5.SLOT['admiral']
    def dim(M, T, F, K, Z, cam):                                      # what is held up takes the light: she is behind it now
        q = (M >= s0) & (M < s0 + 24); face = q & np.isin(M - s0, (act5.SKIN, act5.LIP, act5.BROW)); T[q & (M != s0 + act5.WHITE)] *= 1 - .34 * dark; T[face] *= 1 - .22 * dark; e_ = M == s0 + act5.WHITE; T[e_] = np.maximum(T[e_], .86 * dark * (1 - down))      # (the white of the helmet is in her eyes when they come up)
    s = act5.face('admiral'); own = s.cache['coat0'], s.cache['coat1']; s.cache['coat0'] = s.cache['coat1'] = own[0] + longer()
    try: return frame(W, H, room, she(v, fp=.10) + [dim] + ([rite.put(rite.rite(t), RITE8, L)] if t > b - .1 else []), cam, tab=TAB8)
    finally: s.cache['coat0'], s.cache['coat1'] = own                    # B2 and the first part of this shot wear what they wore
def V8(*a): return np.array(a, float)
F8.on = 2

# ================================================================== F10: she, alone at the screen (alone.py)
from alone import F10

# ================================================================== F6: the captain, and the hole in the row
import cv2, turned
WALL6 = 8
def table6():
    R, N, O = RAMP.copy(), NR.copy(), OWN.copy()
    for m, r in {WALL6: [0, 1, 2, 3], **turned.RAMPS}.items(): R[m] = 0; R[m, :len(r)] = r; N[m] = len(r)
    R, N, O = act5.tables(R, N, O)
    for m, r in admiral5.LAMPLIT.items(): k = act5.SLOT['captain'] + m; R[k, :len(r)] = r; N[k] = len(r)
    return R, N, O
TAB6 = table6()
C6 = dict(eye=(0, -1.15, -.085), look=(0, 0, -.092), mm=61.5); AT6 = np.array((.103, 0, 0))
def cabin(x, y, pw):
    """the dark end of the bridge, behind the captain: ribs, a door with a lamp over it, a few screens"""
    m = np.full(x.shape, WALL6, np.int16); T = .13 - .16 * np.abs(x - .16) + .06 * y; f = y / pw
    q = np.abs((x + .03) % .26 - .13) < .020; T = np.where(q, T + .13, T); f = np.where(q, x / pw, f); q = np.abs((x + .03) % .26 - .13 - .024) < .005; T = np.where(q, .02, T)
    T = np.where(np.abs(y - .205) < .012, .24, T); T = np.where(np.abs(y - .186) < .006, .02, T)
    return m, T, f
WIPED = (1.36, .80)                                                    # when the black hand comes up in the empty place, and how long it takes: he sees it
YOU = dict(browin=-5.8, browout=-2.4, knit=3.8, lid=.57, pitch=-3.6)      # somebody fair, who has been lied to
RIDGE = [(4.5, 10.5), (10, 13.5), (20, 16.8), (32, 18.2), (43, 17)]      # the ridge of a brow, front view, mm from the middle and over the pupils
def spots(who, at, p, L, cam, w, h):
    """where points of a face (front view, mm) lie in the picture, as act5.put has just drawn it with the same who, at, p"""
    s = act5.face(who); L = np.asarray(L, float); ph, v = act5.inv(L[:, 0], L[:, 1]); i = np.interp(ph, act5.GP, np.arange(len(act5.GP))).astype(np.float32); j = np.interp(-v, -act5.GV, np.arange(len(act5.GV))).astype(np.float32); X = cv2.remap(np.asarray(s.S, np.float32), i[None], j[None], cv2.INTER_LINEAR)[0]
    e = np.asarray(at, float) + ((X - act5.PIV) @ act5.rot(p['yaw'], p['pitch'], p['roll']).T + act5.PIV) @ np.array([[-1., 0, 0], [0, -1, 0], [0, 0, 1]]) / 1000 - cam.eye; d = e @ cam.f; fp = cam.mm / 36 * w; return np.stack([w / 2 + fp * (e @ cam.r) / d, h / 2 - fp * (e @ cam.u) / d], -1)
def dusk(u, at, p):
    """the lit row was the light on this face. It is turned away, and it leaves: the rings, the chin, the mouth, the cheeks, the forehead. u 0 .. 1. Left over: a thin edge along the ridge of the brow, and the whites of two eyes"""
    def go(M, T, F, K, Z, cam):
        if u <= 0: return
        h, w = M.shape; b = act5.SLOT['captain']; y = spots('captain', at, p, [(0, 18), (0, -100)], cam, w, h)[:, 1]; v = 18 - 118 * (np.arange(h) + .5 - y[0]) / (y[1] - y[0]); out = (1 - act5.ss(-30, 30, v - np.interp(u, (0, .12, 1), (-310, -150, 165))))[:, None].astype(np.float32)
        q = (M >= b) & (M < b + act5.NM) & (M != b + act5.WHITE) & (M != b + act5.IRIS); T[:] = np.where(q, T * (1 - out) + (.10 + .24 * T) * out, T)
        for e, k in ((1, 1.15), (-1, .6)):
            c = spots('captain', at, p, [(e * x, z) for x, z in RIDGE], cam, w, h); n = np.linspace(0, len(c) - 1, 40); c = np.stack([np.polyval(np.polyfit(np.arange(len(c)), c[:, i], 3), n) for i in (0, 1)], -1); th = w / 420 * k * np.sin(np.pi * np.linspace(.10, .97, 40)) ** .8
            m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [np.round(np.vstack([c - np.stack([0 * th, th], -1), (c + np.stack([0 * th, th * .4], -1))[::-1]]) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4); m = m > 127; m &= (M == b + act5.SKIN) | (M == b + act5.BROW); T[m] = np.maximum(T, .76 * out)[m]
    return go
def F6(t, W, H):
    """long face, old and fair. The plate is held low, and we see it from behind: in its empty place she still stands with her gun, and a black hand wipes her out. The eyes go down to it and up again. Then the brow comes down: you. The plate is turned face down against the coat, and with it the light goes out of the face"""
    a, b = cue('reads'), cue('knows'); q = two(t); g = b + .52; shut = sm(g, g + .42, q); HER = (.10, -1.6, -.02); Q, P = turned.place(shut, q)
    v = act_(q, (a, dict(gaze=(-.16, -.62, -.40), lid=.74)), (b - .19, dict(gaze=HER, lid=.92), 1.), base=dict(gaze=HER, lid=.97, browin=.4, pitch=1.5)); you = sm(b, b + .17, q); dark = sm(g, g + .42, q)
    for n_, x in YOU.items(): y = v.get(n_, act5.REST[n_]); v[n_] = y + (x - y) * you
    p6 = pose(**v); return frame(W, H, cabin, [dict(who='captain', at=AT6, p=p6, **admiral5.FAIR), admiral5.upper_lip('captain', AT6, p6, mid=.51, corner=.44, low=.44), admiral5.upper_lip('captain', AT6, p6, mid=.50, corner=.47, side=admiral5.GROOVE, lips=.5, low=.47), dusk(dark, AT6, p6), turned.put(P, 1 - dark)], burin.Cam(**C6), tab=TAB6, over=turned.row(Q, P, int(.16 * W * (3 if W < 700 else 2)), 2.75 + .45 * q, float(np.clip((q - WIPED[0]) / WIPED[1], 0, 1)), shut))
F6.on = 2
