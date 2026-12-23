"""The close shots of the Aurora: F1 F2 F3 F4 F5 F7 F9, X1, X7. The heads are common/act5.py and common/faces5.py, the frame and the hands faceset.py; here is only what they do, where they are, and who lights them.
Close shots stand still. The porcelain half never moves, and that is what is touching about it."""
import crimson
from faceset import *
import bubble, lie5, faces5, plate5 as P5
from faces5 import NAMES, shard
from bubble import arc, ring, turn, BOX
# ------------------------------------------------------------------ rooms
def doorway(x, y, t, pw, cx=.01, half=.36, top=.245):
    """the door in the back wall of the bridge, from inside: the warm passage behind it is only the light they stand in"""
    m = np.zeros(x.shape, np.int16); X = np.abs(x - cx); d = np.maximum(X - half, y - top); q = d < 0; T = .20 * np.exp(-np.maximum(d, 0) * 7) + .04; f = y / pw; m[q] = WARM; r = np.maximum(X / half, np.abs(y - .02) / .34); w = .90 - .34 * r ** 1.6 - .13 * bump((np.log(np.maximum(r, .05)) * 1.7 + .30) % 1, .5, .10) * (r > .25)
    T = np.where(q, w, T); e = (d > 0) & (d < .010); T = np.where(e, .88, T); m[e] = WARM; T = np.where((d >= .010) & (d < .022), .04, T); return m, T, f
def window(x, y, t, pw, y0=-.06, y1=.23, k_=(-.40, .02, .45), dark=1.):
    """the long window behind her: the wall of the tunnel, slow, violet now that the engine does not shine on it"""
    m = np.zeros(x.shape, np.int16); T = .20 + .2 * np.clip(-y, 0, 1); f = y / pw; q = (y > y0) & (y < y1); m[q] = TUN; X = x * (1 + .4 * y) + t * .012; b = .22 + .13 * np.sin(X * 9 + 5 * y) + .17 * bump((X * 2.6 + y * .9) % 1, .5, .12); T = np.where(q, b * dark, T); f = np.where(q, (y + .06 * np.sin(X * 7)) / pw, f)
    for k in k_: T = np.where(q & (np.abs(x - k - y * .2) < .008), .02, T)
    e = (np.abs(y - y0 + .006) < .006) | (np.abs(y - y1 - .006) < .006); return m, np.where(e, .72 * dark, T), f
def wall(x, y, t, pw, at=(.2, .1), lit=.8, seams=(-.42, -.02, .40)):
    m = np.zeros(x.shape, np.int16); T = .08 + lit * .55 * np.exp(-np.hypot((x - at[0]) * 1.1, (y - at[1]) * 1.3) * 2.6)
    for k in seams: T = T * (1 - .8 * bump(x - k, 0, .0035))
    return m, np.minimum(T * (1 - .8 * bump(y, -.16, .0035)), .58) / WALLS, y / pw
def hull(x, y, t, pw): m, T, f = window(x, y, t, pw, .02, .27, dark=.55); return m, T * .8, f
# ------------------------------------------------------------------ the shots
def line_of_light(M, T, K, cam, at, h, wide, mats, who, slope=.35, bow=3., span=(-9, 9)):
    """the thin cyan line that her gun throws on a face, h metres above the point `at`: on the porcelain in F1, on the young one in X7"""
    H, w = M.shape; x, y, k = spot(cam, at, w, H); j, i = np.mgrid[:H, :w]; X, Y = (i - x) / k, (y - j) / k; e = Y - h + slope * X + bow * X * X; c = is_(M, who, *mats) & (np.abs(e) < wide * np.clip(np.minimum(X - span[0], span[1] - X) / .006, 0, 1)); M[c] = GLINT; T[c] = .06 + .46 * (np.abs(e[c]) < wide * .5); K[c] = -1
def F1(t, W, H):
    """in the door. The young one sees a friend; he sees her hand"""
    g, s = cue('glint'), cue('sees_it'); q = two(t); A = (.10, -1.30, .02); GUN = (.02, -1.05, -.62); PS, PY = A3(-.150, 0, .018), A3(.152, .10, -.030)
    v = act_(q, (.35, dict(gaze=(-.35, -1.0, .02), corner=.34), .8), (.95, dict(gaze=GUN, pitch=-5, yaw=6, lid=.86), 1.), (s, dict(corner=-.02, cheek=0., wide=1.3, lid=1.02, browin=1.0, browout=.8, part=.0, stretch=0.), .7), (s + .25, dict(press=.35, knit=1.1)), (s + 1.15, dict(gaze=A, wide=.5, lid=.92), .8), (s + 1.2, dict(pitch=1, yaw=8), 1.3), base=dict(gaze=A, corner=.24, cheek=.25, browin=1.2, browout=1.4, lid=.90, yaw=4, pitch=2)); lidded(v, q, .90, s + 1.10)
    b = act_(q, (.25, dict(corner=.66, cheek=.55, part=4.4, jaw=3.6, browin=5., browout=3.2, lidlow=.2, pitch=-1, roll=-6), .9), (1.3, dict(corner=.50, cheek=.45, part=0., jaw=0., pitch=-6, roll=5), 1.3), (1.45, dict(gaze=(-.10, -.9, -.30))), (2.2, dict(gaze=A)), (2.5, dict(corner=.66, cheek=.55, part=4.0, jaw=3.2, roll=2, pitch=-3), 1.2), base=dict(gaze=A, corner=.30, cheek=.25, browin=3., browout=2., yaw=-10, pitch=-4, lid=1.06)); b['roll'] += 1.2 * math.sin(q * 3.1); lidded(b, q, 1.35, 3.9)
    KEY = (-.32, -.84, .42); S = person('steward', q, v, at=PS, key=KEY, kp=.98, fill=(.7, -.75, .1), fp=.40, amb=.17, rim=((.85, .5, .2), .9, 14)); Y = person('apprentice', q, b, at=PY, key=(-.36, -.90, .24), kp=.84, fill=(.7, -.75, .1), fp=.40, amb=.21, rim=((.8, .55, .25), .95, 15))
    def young(*a_):
        old_ = act5.face('apprentice'); act5.FACES['apprentice'] = younger()
        try: put(*a_, **Y)
        finally: act5.FACES['apprentice'] = old_
    def gl(M, T, F, K, Z, cam):                                      # what the gun throws: a thin line that slides over the white cheek and goes out
        u = (t - g) / .50
        if not 0 <= u <= 1.15: return
        line_of_light(M, T, K, cam, PS + A3(.035, -.085, -.010), -.080 + .150 * u, .0046 * min(1., (1.15 - u) * 4) * min(1., u * 8 + .2), (act5.PORC, act5.BAND, act5.SEAM, act5.MARK), 'steward')
    def last(*a): fill_folds(*a[:2], a[4], a[5], 'apprentice', On(pose(**b), PY), SOFT1); gl(*a)
    return frame(t, W, H, doorway, [S, young], mm=74, look=(0, 0, -.036), passes=last)
SOFT1 = .7
def dyed(s, p):
    """her hair for F1. The red lock is hair: as thin as the others, ruled along like them, two strands of it come loose, it ends in a point inside the picture; and it is dyed: at the root it is her own violet. (faces5.cut_like_hers makes it 29 mm wide and lets it run out of the picture)"""
    o = faces5.cut_like_hers(s, p); X, N_, tn, u, v, sk, kd = o[2]; i = np.arange(len(X)); C = (X[:, 0] + X[:, 4]) / 2; D = X - C[:, None]; across = unit_rows(X[:, 4] - X[:, 0]); at = lambda A, q: act5.CubicSpline(i, A, axis=0)(q); w0 = np.linalg.norm(X[:, 0] - X[:, 4], axis=1); own = o[1][6]; new = []
    for k, (wide, long_, off, away, up) in enumerate(((17.0, 8.5, 0., 0., 9.), (6.5, 7.3, 8.5, 9., 2.), (4.6, 6.4, -7.5, -8., -3.))):
        for red in (0, 1):
            q = np.linspace(.22 if red else 0., 1. if red else .27, 34 if red else 10); z = q * long_; f = wide * np.minimum(.75 + q * 1.4, 1.) * np.clip(1 - q ** 3.2, 0, 1) ** .8 / at(w0, z)
            c = at(C, z) + at(across, z) * (off * np.minimum(q * 4, 1) + away * q ** 2)[:, None] + A3(0, 0, 1) * (up * q ** 3)[:, None]; x = c[:, None] + at(D, z) * f[:, None, None]
            shine = (.60 + .30 * np.exp(-((q - .44) / .17) ** 2) + .26 * np.exp(-((q - .78) / .11) ** 2)) * np.clip((q - .20) / .07, .3, 1) if red else .8 * np.clip((.27 - q) / .07, 0, 1); tone = at(tn, z) * shine[:, None] * A3((.80, 1., 1.05, .85, .62)); n_ = at(N_, z)
            new.append((x, n_, tone, at(u, z) * (.30 if k else .55) if red else at(u, z) * .25 + 40 * k, np.ones(tone.shape), np.zeros((len(q) - 1, 4), np.bool_), kd if red else own))
    return o[:2] + new + o[3:]
unit_rows = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)
@functools.lru_cache(1)
def younger():
    """the young one for F1, where we look her full in the face (she was fifty there, then thirty-five): the same person, shorter from the nose down, a round chin, a smaller mouth with more lip, and hardly a fold; and her red lock is hair (dyed). Nowhere else"""
    w = act5.PEOPLE['apprentice']; soft = [(p_, d, r, a, k * (.2 if a == 'smile' else 1.)) for p_, d, r, a, k in w['folds']]
    return w.get('cls', act5.Face)({**w, 'hair': dyed, 'lower': -.125, 'jaw': .085, 'cheekw': .080, 'smooth': .88, 'cav': .20, 'folds': soft, 'move': w['move'] + [((0, -106, 20, 11), (0, -1.0, 1.6)), ((24, -67, 11, 9), (-1.8, .3, 0)), ((0, -72, 13, 5), (0, 1.0, -.5)), ((30, -84, 14, 12), (1.2, 1.8, 0))]})
def fill_folds(M, T, Z, cam, who, O, k, tone=.67):
    """a little light where a broad smile folds a face, from the wings of the nose past the corners of the mouth to the chin: with them the young one looked fifty. k 0..1; tone: as bright as that at most"""
    q = is_(M, who, act5.SKIN) & (Z < 1e8); X = ground(cam, Z)[q]; p = (((X - O.at) * 1000) @ O.B.T - act5.PIV) @ O.R + act5.PIV; x, z = np.abs(p[:, 0]), p[:, 2]
    w = k * np.clip(1.9 * np.maximum(np.maximum(np.exp(-((x - 24) / 14) ** 2 - ((z + 54) / 17) ** 2), np.exp(-((x - 24) / 17) ** 2 - ((z + 80) / 17) ** 2)), .55 * np.exp(-(x / 16) ** 2 - ((z + 50) / 6) ** 2)), 0, 1) * (p[:, 1] > 15); t = T[q]; T[q] = np.where(t < tone, t + (tone - t) * w, t)
def F2(t, W, H):
    """over her shoulder. Nobody; then somebody, too fast; and her eyes find the one who saw"""
    a, b = cue('smile_on'), cue('to_him'); q = two(t); Y, S = (-.45, -1.1, -.06), (.55, -1.1, .06)
    v = act_(q, (a, dict(PUT_ON, corner=(.72, .64), cheek=.35, browin=2.0, browout=2.6), .55), (a + .10, dict(roll=6, part=1.1), .8), (b, dict(gaze=S), .8), (b + .30, dict(yaw=43, roll=3), 1.6), (b + .55, dict(lid=.80, browin=.6, browout=.8)), base=dict(LEVEL, gaze=Y, yaw=34, pitch=3)); lidded(v, q, a + .75); v['loose'] = 1.5; v['fall'] = .30 * (1 - sm(-.4, 2.6, q)); v['lag'] = 5 * math.sin(q * .9)
    def plain(M, T, F, K, Z, cam): strap(M, T, F, K, Z, cam); b_ = is_(M, 'alison', act5.METAL); b_[:int(.8 * M.shape[0])] = False; T[b_] = .01; F[b_] = 0           # the buckle of her collar, cut by the edge, would read as letters
    act5.LOCKSOFT = 5.
    try: return frame(t, W, H, window, [person('alison', q, v, at=(-.02, 0, 0), facing=(-.60, -.62, 0), key=(-.30, -.90, .28), kp=.86, fp=.26, amb=.12, rim=((-.9, .1, .1), .9, 14))], mm=80, look=(-.01, 0, -.012), dim=.9, passes=plain)
    finally: act5.LOCKSOFT = 0.
GUN3 = A3([(-.40, .060), (.12, .060), (.15, .010), (.23, -.23), (.10, -.27), (.045, -.050), (-.02, -.050), (-.40, -.040)])
def _gun(): return turn(GUN3, .10, to=(-.02, -.40))
def tells(s):
    """what he saw: a girl with a big collar and a lot of hair, from behind, and a gun behind her back"""
    shut = lambda p: np.vstack([p, p[:1]]); L = []; body = A3([(-.15, -.02), (-.37, -.13), (-.44, -.70), (.44, -.70), (.37, -.13), (.15, -.02)]); hair = A3([(-.18, .55), (-.05, .62), (.09, .61), (.20, .52), (.26, .36), (.38, .14), (.25, .19), (.19, .07), (.09, .18), (0, .07), (-.09, .18), (-.18, .07), (-.25, .20), (-.38, .15), (-.26, .37)]); col = A3([(-.31, .17), (-.16, -.06), (.16, -.06), (.31, .17), (.17, .06), (0, .02), (-.17, .06)])
    L += [(body, 1.3, 2, 1), (shut(body), 1.7, 0, 0), (hair, 1.3, 13, 1), (shut(hair), 1.7, 0, 0), (col, 1.3, 3, 1), (shut(col), 1.7, 0, 0)]; arm = A3([(.35, -.17), (.47, -.42), (.12, -.47)]); L += [(arm, 7., 0, 0), (arm, 4.4, 2, 0)]; g = _gun(); L += [(g, 1.5, 9, 1), (shut(g), 1.8, 0, 0), (turn(arc(-.075, -.050, .060, .060, 180, 360), .10, to=(-.02, -.40)), 1.6, 0, 0), (turn(A3([(-.33, .012), (.06, .012)]), .10, to=(-.02, -.40)), 2., 12, 0)]; hd = arc(.135, -.50, .060, .050, 0, 360); L += [(hd, 1., 14, 1), (hd, 1.5, 0, 0)]
    return L
def told(s):
    """its shadow: the same"""
    g = _gun(); return [(p, 1, 0, f) if f else (p, w, 0, 0) for p, w, r, f in tells(s)] + [(np.vstack([g, g[:1]]), 1.7, 10, 0), (turn(arc(-.075, -.050, .060, .060, 180, 360), .10, to=(-.02, -.40)), 1.2, 10, 0)]
def kept(s):
    """what the shadow keeps of it: the red of her hair, and the thin line of cyan on her gun"""
    T_ = tells(s); h = [p for p, w, r, f in T_ if r == 13][0]; c = h.mean(0); return [(c + (h - c) * .90, 1, 13, 1)] + [(p, w * .62, 12, 0) for p, w, r, f in T_ if r == 12]
def captain(q, at, facing, gaze, **k):
    """the captain at the edge of a picture, near and dark, seen from behind the shoulder: long face, rings from the collar to the chin"""
    return person('captain', q, {**dict(gaze=gaze, lid=.86, pitch=-7), **k.pop('v', {})}, at=at, facing=facing, **k)
def ring_hand(wrist, f, n, fore, shape, right=True, scale=1.08, rings=16, thing=None, L=None, **k):
    return held(grip(hand.pose(wrist, f, n, shape, right=right, fore=fore, forelen=.20, scale=scale, thick=1.02), fore, rings=rings, sleeve=.235, thing=thing), L or [burin.light(0, (-.5, -.7, .5), .80, -1), burin.light(0, (.7, -.7, 0), .22, -1)], **k)
def layers(im, t, W, H, ppl, passes=None, **kw):
    """people over a finished picture (a bubble and its shadow lie behind them)"""
    fr, al = frame(t, W, H, black, ppl, passes=passes, alpha=True, **kw); return (im * (1 - al) + fr * al + .5).astype(np.uint8)
def cast(im, t, W, H, place, tail, born, gone, lit=3, keeps=None, **sh):
    """bubble.lay's shadow on a wall, worked out at twice the size: at 1920 its edge has no stairs. keeps(s): strokes that keep their colour in it, ruled like the wall: whose picture it is"""
    r = bubble.shade(t, W * 2, H * 2, place, tail, born, gone, 1, **sh)
    if r is None: return im
    k, pool = (cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA) for a in r); v = im.astype(np.float32) / 255; X = np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4).astype(np.float32); pt = max(2.6, 6.6 * W / 1920); ph = np.mgrid[:H, :W][0].astype(np.float32) / pt * .5; ph = np.abs(ph - np.floor(ph) - .5) * 2
    X = np.maximum(X, (np.clip((pool * 1.25 - ph) * pt + .5, 0, 1) * (pool > .02))[..., None] * burin.LIN[lit]); X = X * (1 - k[..., None]) + burin.LIN[0] * k[..., None]
    if keeps:
        m = sm(sh['at'] + .25, sh['at'] + .7, t); g = bubble._state(t, born, gone); z_ = sh.get('size', 1.1); cx, cy, a, b = (place[0] + sh['off'][0]) * W, (place[1] + sh['off'][1]) * H, place[2] * W / 2 * z_ * g, place[3] * H / 2 * z_ * g
        for p, w, r, fill in keeps(two(max(t - sh['at'] - .2, 0.))) if m * g > .02 else []:
            Mk = np.zeros((H, W), np.uint8); P = np.round(np.stack([cx + p[:, 0] * a * 1.05, cy - p[:, 1] * b * 1.45], 1) * 16).astype(np.int32)
            if fill: cv2.fillPoly(Mk, [P], 255, cv2.LINE_AA, 4)
            else: cv2.polylines(Mk, [P], False, 255, max(1, int(round(w * W * .0042 * z_))), cv2.LINE_AA, 4)
            q = Mk.astype(np.float32) / 255 * m * (np.clip((.80 - ph) * pt + .5, 0, 1) if fill else 1.) * (g if g < 1 else 1.); X = X * (1 - q[..., None]) + burin.LIN[r] * q[..., None]
    return burin.down(X.astype(np.float32), 1)
def way(t, *K):
    """((time, (place, fingers, palm, forearm)), ...) -> the four, eased"""
    q = keys(t, *[(a, tuple(np.concatenate([A3(x) for x in v]))) for a, v in K]); q = A3(q); return q[:3], unit(q[3:6]), unit(q[6:9]), unit(q[9:12])
def F3(t, W, H):
    """he tells it, and it is true, and it is waved away like a branch"""
    a, b = cue('tells'), cue('waved_off'); q = two(t); C = (.62, -.55, .20); up = sm(b - .02, b + .62, q); B = (.475 - .035 * up, .285 - .40 * up)
    talk = max(math.sin(q * 9.1), 0) * max(math.sin(q * 2.7 + .8), 0) ** .5 * sm(a - .2, a, q) * (1 - sm(b - .25, b - .1, q))
    v = act_(q, (a - .3, dict(browin=3.4, browout=1.2, knit=1.2, lid=.98)), (a + 1.2, dict(roll=-4, pitch=5)), (b - .1, dict(gaze=(.10, -.7, .10), wide=.8)), (b + .15, dict(gaze=(.02, -.7, .55), browin=4.6, browout=.2), 1.), (b + .2, dict(pitch=10, yaw=14), 1.2), (b + 1.0, dict(gaze=(-.02, -1.25, -.01), corner=-.18, knit=.3, lid=.86, wide=.2, press=.2), 1.2), (b + 1.02, dict(yaw=6, roll=-5, pitch=1), 1.5), base=dict(gaze=C, yaw=27, pitch=7, roll=2, browin=2.0, browout=1.2, lid=.94)); v['part'] = 3.0 * talk; v['jaw'] = 3.0 * talk; lidded(v, q, a + 1.6, b + .98); pat = max(0., math.sin((q - b - 1.02) * 10)) * (b + 1.02 < q < b + 1.65)
    kw = dict(mm=58, look=(0, 0, -.035)); S = person('steward', q, v, at=(-.250, 0, .008 - .004 * pat), key=(.62, -.62, .42), kp=.92, fp=.30, amb=.14); cap = captain(q, (.255, -.36, .165), (-.95, .22, 0), (-.25, 0, .02))
    fa = (.80, -.30, -.52); w, f, n, fo = way(q, (b - .55, ((.46, -.42, -.22), (-.55, .10, .80), (-.72, .15, -.55), fa)), (b - .02, ((.165, -.40, .000), (-.62, .10, .75), (-.70, .20, .50), fa)), (b + .60, ((.095, -.40, .135), (-.55, .10, .80), (-.55, .20, .75), (.78, -.25, -.58))), (b + .72, ((.095, -.40, .130), (-.60, .12, .70), (-.50, .20, .60), (.78, -.25, -.58))), (b + 1.05, ((-.010, -.170, -.142), (-.93, .22, -.18), (-.15, .12, -.95), (.86, -.30, -.42)))); hd = ring_hand(w + (0, 0, .011 * pat), f, n, fo, hand.blend(hand.FLAT, hand.RELAXED, .45))
    im = frame(t, W, H, wall, [], at=(.20, .06), lit=.9, **kw); bk = dict(place=(*B, .30, .43), tail=(.325, .60), born=a, gone=b + 1.0); im = cast(im, t, W, H, *bk.values(), sketch=told, keeps=kept, at=a + .35, off=(.238, .080), size=1.12)
    im = layers(im, t, W, H, [S, cap], **kw); im = bubble.lay(im, t, sketch=tells, write=0, draw=.6, **bk); return layers(im, t, W, H, [hd], **kw) if t > b - .55 else im
def behind5(x, y, t, pw):
    """only the window behind her. (In draft 1 a lamp with rays stood here: they are the empire's sign, and the plate is the yellow thing)"""
    return window(x, y, t, pw, -.03, .27, dark=.75)
def went_by(s):
    """what she says of the hole in the recording: nothing. The same round door, shut; that cloud of hair comes along, goes past it, turns to us and waves, and walks out of the picture. (Drawn in equal units: the bubble makes everything a third taller than wide)"""
    shut = lambda p: np.vstack([p, p[:1]]); L = []; Q = lambda p: A3(p) * (1.32, 1.)
    def add(p, r, wd=1.7): p = Q(p); L.extend([(p, 1.3, r, 1), (shut(p), wd, 0, 0)])
    def limb(p, r, w): p = Q(p); L.extend([(p, w + 2.8, 0, 0), (p, w, r, 0)])
    cx, cy, rx, ry = -.10, .04, .27, .42; L.append((Q(A3([(-1.2, -.555), (1.2, -.555)])), 2.2, 0, 0)); add(ring(cx, cy, rx * 1.30, ry * 1.20, 50), 2); add(ring(cx, cy, rx, ry, 50), 9)
    L += [(Q(ring(cx + rx * 1.15 * math.cos(b), cy + ry * 1.10 * math.sin(b), .020, n=10)), 1, 10, 1) for b in (math.radians(36 * k + 8) for k in range(10))]
    L += [(Q(A3([(cx - rx * w_, cy + d), (cx + rx * w_, cy + d)])), 3.2, 0, 0) for d, w_ in ((-.21, .86), (0., 1.), (.21, .86))] + [(Q(A3([(cx, cy - ry), (cx, cy + ry)])), 3.2, 0, 0)]
    x = float(np.interp(s, (0., .60, 1.18, 1.80), (.86, .10, -.24, -1.20))); g = (.86 - x) / .58 * 2 * math.pi; b = .016 * abs(math.sin(g)); up = sm(.50, .70, s) * (1 - sm(1.22, 1.42, s)); w = math.sin((s - .5) * 15.) * up
    if x < -1.1: return L
    o = A3(x, b); foot = lambda h: A3(x - .17 * math.cos(h), -.530 + .085 * max(math.sin(h), 0.))
    for h, r in ((g + math.pi, 1), (g, 2)):                          # legs: the far one darker
        f = foot(h); hip = A3(x + .01, -.17 + b); knee = (f + hip) / 2 + (-.055 - .03 * max(math.sin(h), 0.), .01); limb([hip, knee, f], r, 7.5); add(lie5._soft([f + (.045, -.022), f + (.04, .03), f + (-.03, .028), f + (-.10, -.002), f + (-.10, -.026)], 20), 0, .5)
    limb([o + (.08, .11), o + (.15 - .03 * math.cos(g), -.02), o + (.12 - .13 * math.cos(g), -.15)], 1, 5.)                                                       # the far arm swings
    add(o + lie5._soft([(-.095, .16), (.0, .185), (.095, .16), (.125, -.02), (.135, -.23), (.0, -.25), (-.135, -.23), (-.125, -.02)], 40), 2)
    c = o + (.015, .385); n = 11; B = [(c[0] + .165 * math.cos(2 * math.pi * i / n + .2), c[1] + .150 * math.sin(2 * math.pi * i / n + .2), .082 * (1 + .13 * math.sin(i * 2.4 + .3 * s))) for i in range(n)] + [(c[0], c[1], .18)]
    L += [(Q(ring(X, Y, r + .020, n=24)), 1, 0, 1) for X, Y, r in B] + [(Q(ring(X, Y, r, n=24)), 1, 9, 1) for X, Y, r in B] + [(Q(arc(X, Y, r * .55, r * .5, 200 + 25 * i, 300 + 25 * i)), 1.1, 8, 0) for i, (X, Y, r) in enumerate(B[:-1])]
    e = -.085 * (1 - up) - .005; z = o + (e, .325); add(ring(z[0], z[1], .112, .128, 30), 14, 1.5); q = -.040 * (1 - up)                                              # her face: the way she goes, then to us
    L += [(Q(ring(z[0] + q + d, z[1] + .022, .0165, .026, n=12)), 1, 0, 1) for d in (-.040, .040)] + [(Q(arc(z[0] + q, z[1] - .020, .050, .044, 200, 340)), 1.5, 0, 0)]
    for i, q in enumerate((52, 92, 132, 172)): q = math.radians(q); add(turn(BOX * (.030, .042), .5 * math.sin(i * 2.1) + .12 * math.sin(s * 2 + i), to=(c[0] + .19 * math.cos(q), c[1] + .175 * math.sin(q))), 15 if i != 2 else 0, 1.2)
    down_ = A3([(-.085, .115), (-.155 + .02 * math.cos(g), -.02), (-.13 + .13 * math.cos(g), -.15)]); hi = A3([(-.085, .125), (-.275, .150), (-.395 + .070 * w, .345)]); a = o + down_ * (1 - up) + hi * up; limb(a, 2, 5.)
    hd = a[-1]; u = unit(a[-1] - a[-2])                              # her hand: open when it is up
    for d in (-.5, -.15, .2, .55):
        if up > .5: v = A3(u[0] * math.cos(d) - u[1] * math.sin(d), u[0] * math.sin(d) + u[1] * math.cos(d)); f_ = Q(A3([hd, hd + v * .115])); L += [(f_, 4.6, 0, 0)]
    add(ring(hd[0], hd[1], .046, n=18), 14, 1.4)
    for d in (-.5, -.15, .2, .55):
        if up > .5: v = A3(u[0] * math.cos(d) - u[1] * math.sin(d), u[0] * math.sin(d) + u[1] * math.cos(d)); L += [(Q(A3([hd, hd + v * .108])), 2.6, 14, 0)]
    return L
@njit(fastmath=True)
def _slip(x, y, z, P):
    """plate5's metal, the thin frame and the grip, without the glass: one looks through that"""
    X, Y, Z = arms.loc(x, y, z, P, 0); k = P[12]; a, b = .15 + .0075, .0217 + .0070; far_ = max(abs(X) - .20, abs(Y) - .006, abs(Z) - .030)
    if far_ > .02: return far_ * k, MET
    d = max(burin.box(X, Y, Z, a, .0032, b, .002), -max(abs(X) - .153, abs(Z) - .0242)); d = min(d, burin.box(X + .176, Y, Z, .021, .0050, b, .004)); return d * k * .9, MET
@njit(fastmath=True)
def _slipph(x, y, z, nx, ny, nz, m, P): X, Y, Z = arms.loc(x, y, z, P, 0); return X * 500. + Z * 300.
def slip(Q, L, k_=.62):
    """the plate itself in the place Q (arms.put: its x along the row, its z up, its face to -y)"""
    def go(M, T, F, K, Z, cam):
        H, W = M.shape; m, t, f, k, z = crew5.trace(_slip, _slipph, W, H, cam.row(), Q[None], np.array(L, float), 3., .10, .5 / cam.mm * 36 / W); g = (m >= 0) & (z < Z); M[g] = m[g]; T[g] = np.clip(t[g] * k_, .02, .98); F[g] = f[g]; K[g] = -1; Z[g] = z[g]
    return go
def pictures(Q, img, al, cast_=None):
    """an over= for frame(): plate5's row in the place Q; what is nearer hides it. cast_(u, v, rgb, a): a last word, at places of the plate (its own metres)"""
    def go(lin_, M, Z, cam):
        H, W = Z.shape; o, ax, ay, az, k = Q[:3], Q[3:6], Q[6:9], Q[9:12], Q[12]; c = np.array([spot(cam, o + k * (a * P5.WIDE / 2 * ax + b * P5.HIGH / 2 * az), W, H)[:2] for a in (-1, 1) for b in (-1, 1)])
        x0, y0 = np.maximum(np.floor(c.min(0)).astype(int) - 2, 0); x1, y1 = np.minimum(np.ceil(c.max(0)).astype(int) + 2, (W, H))
        if x1 <= x0 or y1 <= y0: return lin_
        j, i = np.mgrid[y0:y1, x0:x1].astype(np.float32); C = cam.row(); sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; d = C[3:6] * C[12] + sx[..., None] * C[6:9] + sy[..., None] * C[9:12]; d /= np.linalg.norm(d, axis=-1, keepdims=True); z = ((o - cam.eye) @ ay) / (d @ ay); X = cam.eye + d * z[..., None] - o
        u, v = (X @ ax / k).astype(np.float32), (X @ az / k).astype(np.float32); rgb, a = P5.sample(img, al, u, v)
        if cast_: rgb, a = cast_(u, v, rgb, a)
        s_ = (slice(y0, y1), slice(x0, x1)); a = a * (z < Z[s_])[..., None]; lin_[s_] = lin_[s_] * (1 - a) + rgb * a; Z[s_] = np.where(a[..., 0] > .5, z, Z[s_]); return lin_
    return go
def lit_from(who, d, warm, less=1.15, lo=.16, hi=.80, low=None):
    """somebody (person(...)) who is also lit by a second, warm lamp: the head is drawn twice, and where the warm light is the stronger her skin is the warm skin of a hand near a lamp (PALM: violet, orange, yellow). low(X) -> how many times sooner it wins at places X of the world: a mouth that lies on one tone is read, one that is cut by the edge of a light is not"""
    def go(M, T, F, K, Z, cam):
        put(M, T, F, K, Z, cam, **d); A = [a.copy() for a in (M, T, F, K, Z)]; A[4][of(M, who)] += 1e-3; put(*A, cam, **{**d, **warm}); ls = less if low is None else less * low(ground(cam, np.minimum(A[4], 1e3))); q = is_(A[0], who, act5.SKIN) & (A[1] > np.maximum(lo, T / ls)); M[q] = PALM; T[q] = .46 + .52 * np.clip((A[1][q] - lo) / (hi - lo), 0, 1); K[q] = -1
    return go
PINCH5 = {k: v.copy() if hasattr(v, 'copy') else v for k, v in hand.PINCH.items()}; PINCH5['curl'][:, 0] -= 7.      # behind a plate that is thicker than paper
def F5(t, W, H):
    """he holds out the hole. What she says of it; and what its shadow says"""
    a, s, wp = cue('argues'), cue('shadow_tells'), cue('shadow_wipes'); q = two(t); C = (.42, -.75, .24); talk = max(math.sin(q * 8.3), 0) * max(math.sin(q * 2.9 + .5), 0) ** .5 * sm(a, a + .1, q) * (1 - sm(s + .1, s + .2, q))
    kw = dict(mm=52, eye=(0, -1.25, .09), look=(0, 0, -.045)); cam = burin.Cam(kw['eye'], kw['look'], 52); d_ = .50; HOLE5 = cam.eye + d_ * (cam.f + (.505 - .5) * 36 / 52 * cam.r + (.5 - .838) * 9 / 16 * 36 / 52 * cam.u) + (0, 0, .0022 * math.sin(q * 1.3))
    k = .207 * d_ * 36 / 52 / P5.ONE; px = unit((math.cos(.24), -math.sin(.24), .02 + .006 * math.sin(q * .9))); Q = arms.put(HOLE5, px, (0, .20, 1), k); Q[:3] -= k * P5.middle(3) * Q[3:6]
    v = act_(q, (.30, dict(gaze=C), 1.), (a - .3, dict(PUT_ON, corner=(.62, .56), browin=2.4, browout=2.), .7), (a + .8, dict(roll=6)), (s - .62, dict(gaze=(.15, -.9, .30))), (s - .05, dict(gaze=C, roll=-3)), (s + 1.2, dict(corner=(.66, .62), lidlow=.4)), base=dict(LEVEL, gaze=tuple(HOLE5), yaw=22, pitch=0)); v['part'] = 2.6 * talk; v['jaw'] = 2.2 * talk; lidded(v, q, s - .72, wp + .78)
    A = person('alison', q, v, at=(-.225, .05, .018), key=(-.40, -.80, .45), kp=.66, fp=.20, amb=.10, rim=((.55, .70, .42), .80, 15)); dn = sm(3.4, 3.85, q); cap = lit_from('captain', captain(q, (.252, -.50, .175), (-.80, .60, 0), tuple(A3(-.23, 0, .02) * (1 - dn) + HOLE5 * dn), v=dict(pitch=-7 - 13 * dn)), dict(key=(-.42, -.02, -.91), kp=1., fill=(.1, -.9, .2), fp=0., amb=0.), lo=.42, hi=1.25)
    gl = [burin.light(0, (-.75, -.20, .35), .95, -1), burin.light(0, (.8, -.5, .1), .20, -1)]; h = hand.on_sheet(Q[:3] + k * (.1385 * Q[3:6] - .0065 * Q[9:12]) - .0016 * k * Q[6:9], -Q[6:9], -Q[3:6] + .18 * Q[9:12], right=True, shape=PINCH5); fo = unit((.66, -.60, -.42)); hd = held(grip(hand.pose(**h, fore=fo, forelen=.30, scale=1.0, thick=1.02), fo, rings=16, sleeve=.25), gl, skin=PALM, amb=.10)
    again = float(np.clip((t - wp) / .85, 0, 1)); g = bubble._state(t, a, None); m = sm(s - .10, s + .25, t); L = sm(s + .02, s + .36, t) * (again < 1); lum = lambda c: c @ A3(.2126, .7152, .0722); mk = dict(lit=(.45, .55, .62, .8, .62), n=int(.207 * W * (3 if W < 700 else 2) * 1.15))
    img, al = P5.strip(**mk); hx = np.abs(np.arange(al.shape[1]) / al.shape[1] - (P5.middle(3) / P5.WIDE + .5)) < P5.ONE / P5.WIDE / 2 + .002; a0 = al[:, hx].copy(); corners = np.zeros_like(al); corners[:, hx] = a0 > .9; img[:, hx] *= a0[..., None]; al[:, hx] = np.maximum(a0, .94); img[:, hx] /= al[:, hx][..., None]      # dark glass: her shoulder behind it was a thing in the hole
    play = P5.strip(fill=1., s=max(q - s, 0.) * 1.3, again=again, **mk) if L > 0 else None
    def fall(u, v_, rgb, al_):
        """what the bubble throws on the plate. A dark with the bubble's own outline, lumps, tail and all, born with it. At shadow_tells it draws itself together into the empty place, and there it is light: her bubble again, in little, and the missing picture plays in it. The four corners are the plate's own, and stay in front"""
        if g <= .02 or again >= 1: return rgb, al_
        k_ = 400 / P5.ONE; X, Y = (u - P5.middle(3)) * k_, -v_ * k_; px_ = 400 / (.207 * W); sb = two(t - a); tip = A3(-.98, .335) * 400; c = tip + (A3(.10, .02) * 400 - tip) * min(g, 1.); in_ = np.clip(.5 - np.maximum(np.abs(X) - 200, np.abs(Y) - 150) / px_, 0, 1)
        own = lambda z_: bubble._outline(0, 0, 208 * z_, 157 * z_, None, X, Y, sb, 1); out_ = lambda d: np.clip(.5 - d / px_, 0, 1)[..., None]; k = out_(bubble._outline(c[0], c[1], .78 * 400 * g, .56 * 400 * g, tuple(tip), X, Y, sb, 1) * (1 - m) + own(1.) * m) * .90 * (L < 1)
        al2 = np.maximum(al_, k); rgb = np.where(al2 > 0, (rgb * al_ * (1 - k) + burin.LIN[0] * k) / np.maximum(al_ * (1 - k) + k, 1e-6), rgb)
        if L > 0: r1, _ = P5.sample(*play, u, v_); w_ = out_(own(L)) * in_[..., None]; rgb = rgb * (1 - w_) + r1 * w_; al2 = np.maximum(al2, w_); _, cb = P5.sample(img, corners, u, v_); bright = (w_[..., 0] > .5) & (lum(r1) > .35) & (X / 400 + .5 > P5.edge(again)); rgb = np.where((cb > .5) & (L > .3), np.where(bright[..., None], burin.LIN[0], burin.LIN[15]), rgb)
        return rgb.astype(np.float32), al2
    def dusk(M, T, F, K, Z, cam): p = Z < 1e8; z = ground(cam, Z)[p][:, 2]; T[p] = np.maximum(T[p] * np.clip((z + .260) / .085, 0, 1) ** .8, .01); b_ = is_(M, 'alison', act5.METAL); b_[:int(.55 * M.shape[0])] = False; T[b_] = .01; F[b_] = 0      # her breast goes down into the dark; the buckle is behind the plate
    def under(X): h = X[..., 2] - .018 + .047 - .62 * np.maximum(-.207 - X[..., 0], 0) ** 1.0 - .25 * np.maximum(X[..., 0] + .180, 0); return 1 + 1.5 * np.clip(.35 - h / .016, 0, 1)      # below her cheekbones, a line from the wing of the nose up to the ear
    pl, tail = (.535, .265, .36, .50), (.375, .560); im = frame(t, W, H, behind5, [], dim=.8, **kw); im = layers(im, t, W, H, [lit_from('alison', A, dict(key=(.10, -.58, -.80), kp=1., fp=0., amb=.0, rim=None, soft=3.5), low=under)], passes=dusk, **kw); im = bubble.lay(im, t, pl, tail, sketch=went_by, born=a, write=0, draw=.30); return layers(im, t, W, H, [cap, slip(Q, gl), hd], over=pictures(Q, img, al, fall), **kw)
def F7(t, W, H):
    """only her eyes. She is done pretending; it is slow, and dull"""
    s = cue('slow'); q = t if t > s else two(t); T_ = min(t, s) + max(t - s, 0) * .10; G = (.10, -1.25, .02); v = act_(t, (s - .22, dict(browin=-.2, browout=.0, knit=0., wide=0., lid=.90, cheek=0., corner=0.), .8), (s + .05, dict(lid=.60, pitch=3), 5.), (s, dict(pupil=.62), 2.5), base=dict(gaze=G, lid=1.04, wide=1.3, browin=5.0, browout=2.4, knit=.8, pitch=0, yaw=-2, spark=0., corner=.3)); v['time'] = T_; v['loose'] = .4
    A = person('alison', t, v, key=(-.42, -.80, .16), kp=.95, light=15, fp=.24, amb=.10, plane=.36, steps=1)
    def flame(im, M, Z, cam):                                        # figure's fire(), in little: a white heart, strokes that are white, then F, then E, and end in a point
        h, w = M.shape; e = is_(M, 'alison', act5.IRIS, act5.WHITE); hd = On(pose(**v), A3(0, 0, 0)); fc = act5.face('alison'); g = np.random.default_rng(6); n = 15; an = np.linspace(0, 2 * math.pi, n, endpoint=False) + g.uniform(-.13, .13, n); ln_ = np.where(np.arange(n) % 4 == 1, 2.0, 1.) * g.uniform(.8, 1.15, n) * (1 + .10 * np.sin(g.uniform(0, 6.3, n) + (t - s) * 1.6)); wd = g.uniform(.10, .17, n)
        for k in (0, 1):
            x, y, z = spot(cam, hd.X(fc.eye[k] + A3(0, act5.RB, 0)), w, h); R = 2.05 * z / 1000; c = A3(x - .0024 * z, y - .0030 * z)
            for reg, u, f in ((14, 1., 1.), (15, .68, .9), (10, .36, .8)):
                m = np.zeros((h, w), np.uint8)
                for i in range(n): d = A3(math.cos(an[i]), math.sin(an[i])); o = A3(-d[1], d[0]) * wd[i] * R * f; cv2.fillPoly(m, [np.round(A3([c + o, c + d * R * ln_[i] * u * 1.25, c - o]) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
                cv2.circle(m, tuple(int(q_ * 16) for q_ in c), int(R * .40 * 16 * (1.25 if reg == 14 else 1.1 if reg == 15 else .85)), 255, -1, cv2.LINE_AA, 4); al = (m / 255. * e)[..., None]; im = im * (1 - al) + burin.LIN[reg] * al
        return im.astype(np.float32)
    act5.BROWEND = 1.
    try: return frame(t, W, H, black, [A], mm=330, look=(0, 0, .004), fine=1.12, over=flame)
    finally: act5.BROWEND = 0.
def slats(M, T, F, K, Z, cam, n, w, off=0., keep=.10, who='alison'):
    """light that has come through a grille: bright bars, dark between"""
    p = Z < 1e8; X = ground(cam, Z)[p]; q = (X @ unit(n) + off) / w; f = q - np.floor(q); b = np.clip((np.abs(f - .5) - .22) / .045 + .5, 0, 1); T[p] = np.maximum(T[p] * (1 - b * (1 - keep)), .01)
def X1(t, W, H):
    """in the wall, in the dark: an eye at a sight, and a mouth. At rest"""
    h = cue('breath_held'); q = two(t); br = math.sin(min(q, h) / h * math.pi) ** 2 if q < h else 0.; at = A3(.030, 0, .034 + .0030 * br); D = unit(A3(-.80, -.60, -.02))
    v = act_(q, (h - .9, dict(part=.9), 2.), (h, dict(part=0., press=.1), 2.), (h + .1, dict(lid=.79, pupil=.75), 3.), base=dict(gaze=tuple(at + D * 3), yaw=-31, pitch=0, roll=2, lid=.86, corner=.03, browin=.8, browout=.4, part=.3, press=0.)); v['loose'] = .3; lidded(v, q, .75)
    hd = On(pose(**v), at); eye = hd.X((-31, 84, 0)); A = person('alison', q, v, at=at, key=(-.50, -.80, .20), kp=1.02, fill=(.8, -.6, 0), fp=.30, amb=.10)
    still = On(pose(**{**v, 'time': 0.}), A3(.030, 0, .034)); S = eye + D * .030 - A3(0, 0, .0012 * br); u_ = unit(A3(0, 0, 1) - D * D[2]); r_ = np.cross(D, u_)
    def light(M, T, F, K, Z, cam):                                   # two bars of light: one on the eye, one on the mouth
        j, i = np.nonzero(is_(M, 'alison', act5.SKIN)); g_ = (i > .735 * M.shape[1]) & (j < .30 * M.shape[0]); M[j[g_], i[g_]] = crew5.ACT['alison'] + act5.HAIR; T[j[g_], i[g_]] = .01      # a gap in her black hair behind the cheek: a blue splinter in the dark
        ho = is_(M, 'alison', act5.HOLE); n = int(.0075 * M.shape[1]) | 1; far = (cv2.morphologyEx(ho.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((n, 1), np.uint8)) > 0) & is_(M, 'alison', act5.SKIN)
        if ho.any(): M[far] = M[ho][0]; T[far] = .02                   # her far cheek, seen through the corner of the lips
        ex, ey, k = spot(cam, still.X((-31, 84, 0)), M.shape[1], M.shape[0]); mx, my, _ = spot(cam, still.X((0, 86, -67)), M.shape[1], M.shape[0]); j, i = np.mgrid[:M.shape[0], :M.shape[1]]; tilt = (i - ex) * .13; e1 = np.abs(j - ey + tilt + .003 * k) / k; e2 = np.abs(j - my + tilt - (ex - mx) * .13 * 0) / k; b_ = np.clip((.0215 - e1) / .0022 + .5, 0, 1); c_ = np.clip((.0105 - e2) / .0020 + .5, 0, 1) * .80; p = Z < 1e8; f1 = np.clip(1.12 - ((i - ex) / k - .012) / .030, 0, 1); f2 = np.clip(1.1 - ((i - mx) / k - .012) / .040, 0, 1); T[p] = np.maximum(T[p] * np.maximum(np.maximum(b_ * f1, c_ * f2)[p], .05), .01)
        ir = is_(M, 'alison', act5.IRIS); r = np.linalg.norm(ground(cam, Z) - (S - D * .012), axis=-1); g = 1.2 * np.exp(-(r / .024) ** 2); c = is_(M, 'alison', act5.SKIN) & (g > .32) & (b_ > .3); M[c] = CYAN; T[c] = np.clip(g[c] - .10, .22, .62); K[c] = -1
        if ir.any(): jj, ii = np.nonzero(ir); x0, y0 = ii.min() + .30 * np.ptp(ii), jj.mean(); q_ = is_(M, 'alison', act5.IRIS, act5.WHITE, act5.HOLE) & (np.hypot((i - x0) * 1.5, j - y0) < .0026 * k); M[q_] = GLINT; T[q_] = .52; K[q_] = -1
    return X1_(t, W, H, A, S, D, u_, r_, light)
@njit(fastmath=True)
def _scope(x, y, z, P):
    """a tube from the point P[0:3] along P[3:6], its cup open toward the eye"""
    ax, ay, az = x - P[0], y - P[1], z - P[2]; u = ax * P[3] + ay * P[4] + az * P[5]; r = math.sqrt(max(ax * ax + ay * ay + az * az - u * u, 0.)); w = .0165 - .0030 * min(max((u - .018) / .012, 0.), 1.) + .0045 * min(max((u - .075) / .02, 0.), 1.); d = max(max(r - w, -u), u - .3); d = max(d, -max(r - .0128, u - .011)); m = MET
    if u > .0085 and u < .0125 and r < .0130: m = CYAN
    q = max(abs(r - .0150) - .0013, abs(u) - .0010)
    if q < d: d = q; m = GLINT
    return d * .8, m
@njit(fastmath=True)
def _scopeph(x, y, z, nx, ny, nz, m, P): u = (x - P[0]) * P[3] + (y - P[1]) * P[4] + (z - P[2]) * P[5]; return u * 900. if m != CYAN else z * 900.
def X1_(t, W, H, A, S, D, u_, r_, light):
    P = np.array([*S, *D], float); L = np.array([burin.light(0, (-.2, -.75, .62), .55, -1)], float)
    def gun(M, T, F, K, Z, cam):
        h, w = M.shape; m, t_, f, k, z = crew5.trace(_scope, _scopeph, w, h, cam.row(), P[None], L, 3., .04, .5 / cam.mm * 36 / w); g = (m >= 0) & (z < Z); t_ = np.where(m == CYAN, .62, np.where(m == GLINT, .35, t_)); M[g] = m[g]; T[g] = np.clip(t_[g], .02, .98); F[g] = f[g]; K[g] = -1; Z[g] = z[g]
    def last(M, T, F, K, Z, cam):
        g = (M == MET) | (M == CYAN) | (M == GLINT); k = T[g].copy(); light(M, T, F, K, Z, cam); T[g] = np.maximum(k * .7, .02)
    return frame(t, W, H, black, [A, gun], mm=168, look=(0, 0, -.004), passes=last)
@njit(fastmath=True)
def _gun7(x, y, z, P):
    """her rifle, awake; under the end of its barrel the small tube its light comes from"""
    X, Y, Z = arms.loc(x, y, z, P, 0); u = min(max(X, -.30), .74); q = math.sqrt((X - u) ** 2 + Y * Y + (Z - .06) ** 2) - .16
    if q > .04: return q, MET
    d, mm = arms.rifle(X, Y, Z, 4.); m = MET if mm == arms.STEEL else CYAN if mm == arms.RING else DUST; q = max(math.hypot(Y, Z - .0530) - .0085, abs(X - .700) - .075)
    if q < d: d = q; m = CYAN if X > .772 else MET
    return d * .9, m
@njit(fastmath=True)
def _gun7ph(x, y, z, nx, ny, nz, m, P): X, Y, Z = arms.loc(x, y, z, P, 0); return X * 420. + Z * 160.
def barrel(tip, to, L):
    """that rifle with the end of its barrel at tip, looking at to"""
    d = unit(A3(to) - A3(tip)); up = unit(A3(0, 0, 1) - d * d[2]); P = arms.put(A3(tip) - d * .781 - up * .082, d, up)
    def go(M, T, F, K, Z, cam):
        H, W = M.shape; m, t, f, k, z = crew5.trace(_gun7, _gun7ph, W, H, cam.row(), P[None], np.array(L, float), 4., .05, .5 / cam.mm * 36 / W); g = (m >= 0) & (z < Z); t = np.where(m == CYAN, .62, t); M[g] = m[g]; T[g] = np.clip(t[g], .02, .98); F[g] = f[g]; K[g] = -1; Z[g] = z[g]
    return go
DUR_X7 = clock.LEN['X7'] if hasattr(clock, 'LEN') else 4.2
def climbs(M, T, K, Z, cam, who, G, O, u, low=1., wide=.0024):
    """a sheet of light from the end of her barrel, G, thin as a thread: where it meets a face it draws a line which goes over everything the face has. It comes over the collar, up the chin and the cheek, to between the eyes (u 0..1), and stands. low 0..1: its lowest third, from the collar to the chin, which goes first and leads the eye. wide: half its width, in widths of the picture: the same everywhere, and its tip is a point"""
    B, C, D = O.X((1, 92, 9)), O.X((-20, 70, -66)), O.X((-36, 40, -172)); n = unit(np.cross(B - G, C - G)); e1 = unit(B - G); e2 = unit(np.cross(n, e1)); e2 = e2 * np.sign((C - G) @ e2); ang = lambda X: np.arctan2(X @ e2, X @ e1); a0 = float(ang(D - G)); a1 = a0 * min(.80 - .30 * low, .80 * (1 - sm(0, 1, min(u, 1.)) ** .9))      # .80: the upper edge of the collar, so that it is seen from its first frame; .50: her chin
    w_ = M.shape[1]; q = of(M, who) & ~is_(M, who, act5.HAIR, act5.IRIS) & (Z < 1e8); X = ground(cam, np.minimum(mouth_shut(M, Z, who), 1e3)) - G; E = (X @ n).astype(np.float32); gy, gx = np.gradient(E); e = (np.abs(E) / np.maximum(np.hypot(gx, gy), 1e-9))[q] / (wide * w_); a = ang(X[q]); near = np.abs(E[q]) < .006      # e: how far from its middle, in halves of its width
    j, i = np.nonzero(q); tip = np.clip((a - a1) / .05, 0, 1) ** .6; c = near & (e < tip) & (a < a0) & (i > spot(cam, B, w_, M.shape[0])[0] - .02 * w_); j, i = j[c], i[c]; M[j, i] = GLINT; T[j, i] = .10 + .42 * (e[c] < .6 * tip[c]); K[j, i] = -1
def under_hair(hd, who, by=.030):
    """a hand (held(...)) that has gone into somebody's hair from behind: against that hair, and nothing else, it counts as `by` metres farther away than it is. Its fingers lean towards us, and the tip of one stood out in front of the lock it had just gone under, like a loose bead"""
    def go(M, T, F, K, Z, cam):
        h = is_(M, who, act5.HAIR) & (Z < 1e8); Z[h] -= by; hd(M, T, F, K, Z, cam); Z[h & is_(M, who, act5.HAIR)] += by
    return go
def mouth_shut(M, Z, who):
    """the depth of a face whose open mouth is filled from lip to lip: teeth, the dark, and what one sees of the inside of the cheek lie deeper, and a line of light that goes over them broke into bits there"""
    j, i = np.nonzero(is_(M, who, act5.TOOTH))
    if len(j) < 9: return Z
    s_ = .004 * M.shape[1]; m = int(5 * s_); b = (slice(max(j.min() - m, 0), j.max() + m), slice(max(i.min() - m, 0), i.max() + m)); Zb = np.minimum(Z[b], 1e3).astype(np.float32); k_ = np.ones((2 * int(1.6 * s_) + 1,) * 2, np.uint8); teeth = is_(M[b], who, act5.TOOTH)
    op = teeth | is_(M[b], who, act5.HOLE) | (Zb > cv2.morphologyEx(Zb, cv2.MORPH_OPEN, k_) + .0015); lab = cv2.connectedComponents(op.astype(np.uint8))[1]; op = np.isin(lab, np.unique(lab[teeth]))      # not the nostrils
    d = cv2.distanceTransform((~op).astype(np.uint8), cv2.DIST_L2, 5) / s_; ok = (is_(M[b], who, act5.SKIN, act5.LIP) & (d > .9)).astype(np.float32); blur = lambda a: cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.5 * s_); w = blur(ok); z = blur(np.where(ok > 0, Zb, 0)) / np.maximum(w, 1e-6)
    u = np.clip((d - .35) / 2.2, 0, 1); u = (1 - u * u * (3 - 2 * u)) * (w > .02); Z = Z.copy(); Z[b] = Z[b] * (1 - u) + z * u; return Z
def X7(t, W, H):
    """so glad: she is alive. Over her shoulder"""
    a, b, cy = cue('glad'), cue('hand_out'), cue('cyan_climbs'); q = two(t); YO = A3(-.185, 0, -.01); come = 1 - (1 - sm(-.35, a + .15, q)) ** 1.4; AL = A3(.205, -.30, .075) + (1 - come) * A3(.03, .03, .205) + A3(0, 0, .004 * math.sin(q * 1.2)); HER = tuple(AL)
    v = act_(q, (a - .45, dict(gaze=HER, lid=1.12, wide=1.5), .8), (a - .3, dict(pitch=5, yaw=22, roll=0), 1.), (a, dict(corner=.9, cheek=.85, browin=5., browout=3.2, part=5., jaw=4., lid=1.06, lidlow=.4, wide=.3, knit=0.), 1.5), (b, dict(roll=-7, pitch=7, yaw=25), 1.4), (b + .8, dict(part=3.2, jaw=2., lid=1.)), base=dict(gaze=(-.42, -.9, -.42), yaw=4, pitch=-7, browin=4.6, browout=.6, knit=2., part=1.8, corner=-.15)); lidded(v, q, a + .85); v['loose'] = 1.15
    A = person('apprentice', q, v, at=YO, key=(-.35, -.82, .40), kp=1.0, fp=.30, amb=.19, rim=((.9, .3, .2), .6, 14))
    back = person('alison', q, dict(gaze=tuple(YO), pitch=-3, yaw=0., loose=1.2, fall=.55 * (1 - come), down=(0, 0, 1)), at=AL, facing=(-.66, .75, 0), key=(-.8, .35, .5), kp=.42, fill=(.6, -.7, .2), fp=.10, amb=.05, rim=((-.85, .30, .35), .95, 14))
    u = sm(b - .1, b + .75, q); L = [burin.light(0, (-.5, -.72, .5), .80, -1), burin.light(0, (.7, -.6, 0), .22, -1)]; fo = (-.35, .35, -.87); P = hand.pose(A3(-.045, -.24, -.250 + .175 * u), (.42, -.28, .86), (.62, -.76, -.10), hand.blend(hand.FLAT, hand.RELAXED, .40), right=False, fore=fo, forelen=.2); hd = under_hair(held(grip(P, fo, sleeve=.050, cuff=.035), L, skin=PALM, amb=.07), 'alison')
    ck = On(pose(**v), YO).X((-46, 70, -34)); g = sm(b + .35, b + .85, t); gun = barrel(A3(-.010, -.17, -.098) + (1 - g) * A3(.16, -.14, -.08), ck, [burin.light(0, (-.5, -.7, .55), .60, -1), burin.light(0, (.8, .2, .4), .5, -1)])
    def aim(M, T, F, K, Z, cam):                                     # something looks at the young one
        b_ = is_(M, 'alison', act5.METAL); T[b_] = .01; F[b_] = 0      # nothing at her collar shines from behind
        if t > cy - 4 / 24: climbs(M, T, K, Z, cam, 'apprentice', A3(-.004, -.165, -.108), On(pose(**v), YO), max((t - cy) / (DUR_X7 - 2.5 / 24 - cy), 0.), sm(cy - 4.5 / 24, cy + 3 / 24, t))
        if come < 1: b_ = of(M, 'alison') & (Z < 1e8); z = ground(cam, Z)[b_][:, 2] - AL[2]; e = np.clip((z + .278) / .085, 0, 1) ** .8; T[b_] = np.maximum(T[b_] * (1 - (1 - e) * min((1 - come) * 8, 1)), .01)      # while she comes down, her breast ends in the dark
    def bare(b): f_ = act5.face('alison'); f_.w['coat']['buckle'] = b; f_.cache.pop('coat0', None); f_.cache.pop('coat1', None)      # what is stored was made with the other
    bu = act5.face('alison').w['coat']['buckle']; bare(0)                  # seen from the side the strap behind it is a board that stands out beside her collar
    try: return frame(t, W, H, hull, [A, back, drops(_wet()(12 + t * .5))] + ([hd] if u > 0 else []) + ([gun] if g > 0 else []), mm=68, look=(0, 0, -.018), dim=.6, passes=aim)
    finally: bare(bu)
@functools.lru_cache(1)
def _wet(): return beads_.hang(seed=11, at=(-.045, .055, .050), size=(.46, .16, .34), n=70, small=.0014, big=.0085, pairs=3, core=.55)      # what came from him, X6: it hangs in the young one's hair
HOME9 = (0, 4.0, 3.0)                                                    # how far his piece stands from where it was made when it lies on her face so that the two halves are one mouth, mm
def metal(M, T, F, K, m):
    """the buckle itself: five flat pieces with one tone each were a white sign (one read a B). A frame of metal is light on the edges which look up and to the left, and grey on the others. The end of one bar that stood up behind the corner goes"""
    j, i = np.nonzero(m); b = max(i.max() - i.min(), 1); wide_ = m.sum(1); top = int(np.argmax(wide_ > .6 * b)); j, i = np.nonzero(m[:top])
    if len(j):
        first = np.full(m.shape[1], 10 ** 6); np.minimum.at(first, i, j); s_ = np.maximum(first[i] - 2, 1); F[j, i] = F[s_, i] + (j - s_) * (F[s_, i] - F[s_ - 1, i]); M[j, i] = M[s_, i]; T[j, i] = T[s_, i]; K[j, i] = K[s_, i]; m = m.copy(); m[:top] = False
    w = max(.030 * b, 1.); g = cv2.GaussianBlur(m.astype(np.float32), (0, 0), w); gx = cv2.Sobel(g, cv2.CV_32F, 1, 0) * w; gy = cv2.Sobel(g, cv2.CV_32F, 0, 1) * w; s_ = np.clip((.45 * gx + .90 * gy) / 2.6, -1, 1)[m]; j, i = np.nonzero(m)
    T[m] = np.clip(.90 + np.where(s_ < 0, .62, .10) * s_, .22, .98); F[m] = (j * .80 + i * .60) / (M.shape[1] * .0021); K[m] = -1; return m
def strap(M, T, F, K, Z, cam, low=.8, dark=False):
    """the strap behind the buckle of her collar is one flat piece without lines, and its two cut ends were to be seen: here it gets lines, and goes round her neck into the dark"""
    m = is_(M, 'alison', act5.METAL); m[:int(low * M.shape[0])] = False      # low: not her earring
    if not m.any(): return
    if not dark: m = metal(M, T, F, K, m)
    j, i = np.nonzero(m); cx, b = (i.min() + i.max()) / 2, max(i.max() - i.min(), 1); s_ = is_(M, 'alison', act5.CLOTH); f = np.asarray(F, np.float64)
    e = np.zeros_like(s_); e[1:, 1:] = (np.abs(f[1:, 1:] - f[:-1, 1:]) < 1e-5) & (np.abs(f[1:, 1:] - f[1:, :-1]) < 1e-5); s_ &= e | np.roll(e, -1, 0) | np.roll(e, -1, 1); s_[:max(int(j.min() - .3 * b), 0)] = False; j, i = np.nonzero(s_)
    if not len(j): return
    if dark: T[j, i] = .01; F[j, i] = 0; return
    u = np.clip((np.abs(i - cx) / b - .42) / .92, 0, 1); T[j, i] *= 1.08 - np.where(i > cx, .86, .78) * u ** 1.3; F[j, i] = (j + .16 * b * u ** 2) / (M.shape[1] * .0029)
def F9(t, W, H):
    """for nobody. Then she tries on his. (The piece and the hand go on ones: the lens closes in on ones, and on twos they jumped back in every other frame)"""
    a, b, c, d = map(cue, ('smile_nobody', 'smile_ends', 'takes_half', 'wears_half')); q = two(t); at = A3(-.030, 0, 0)
    v = act_(q, (a, dict(PUT_ON, corner=(.72, .66), cheek=.3, browin=2., browout=2.4, roll=5), .7), (a + .75, dict(gaze=(-.95, -.8, .02), yaw=-12)), (a + 1.25, dict(gaze=(.95, -.8, -.02), yaw=10)), (b, dict(LEVEL, gaze=(.2, -1.2, 0.), roll=0, yaw=2), 1.2), (b + .65, dict(gaze=(.42, -.8, .03), yaw=9)), (c + .45, dict(gaze=(.12, -.50, -.10), yaw=8, pitch=0)), (c + 1.0, dict(roll=-5)), (d - .55, dict(yaw=0, pitch=2.5, roll=0, lid=.72, gaze=(.06, -.7, -.10)), 1.2), (d + .25, dict(gaze=(0, -1.25, .0)), 1.4), (d + 1.35, dict(lidlow=.8, lid=.66), 1.5), base=dict(LEVEL, gaze=(0, -1.25, 0))); lidded(v, q, b - .05, d - .30)
    pc = faces5.pieces()[5]['c']; hd_ = On(pose(**v), at); home = Loc(hd_.X(pc + HOME9), hd_.D((-1, 0, 0)), hd_.D((0, 0, 1)))
    e = sm(-1., c, t); drift = A3(.47, -.36, .085) * (1 - e) + A3(.150, -.30, -.030) * e; look_ = A3(.092, -.27, -.070); h1, h2 = sm(c + .10, c + .75, t), sm(d - .75, d, t); p = (drift * (1 - h1) + look_ * h1) * (1 - h2) + home.p * h2
    an = .9 * (1 - sm(0, c, t)) * math.cos(t * .5) + .40 * (1 - .4 * h1); r0 = unit(A3(math.cos(an), -math.sin(an) * .8, .15 * math.sin(t * .7) * (1 - h1))); u0 = unit(A3(.20, .10 * math.sin(t * .6) * (1 - h1), 1)); pl = Loc(p, r0 * (1 - h2) + home.r * h2, u0 * (1 - h2) + home.u * h2)
    KEY = (-.52, -.74, .42); piece = lambda M, T, F, K, Z, cam: shard(M, T, F, K, Z, cam, 'smile', pl.p, pl.r, pl.u, key=KEY, kp=.9)
    u = sm(c - .80, c - .05, q); open_ = 1 - sm(c - .22, c + .02, q); hw = dict(at=pl.X(A3(HAND9['at']) + A3(60, 0, -150) * (1 - u)), f=pl.D(HAND9['f']), n=pl.D(HAND9['n']), right=False); shp = _pinch9(); shp = hand.blend(shp, hand.RELAXED, .55 * open_); fo = pl.D((.36, .16, -.92)); hnd = held(grip(hand.pose(**hw, shape=shp, fore=fo, forelen=.2), fo, sleeve=.075), [burin.light(0, KEY, .74, -1), burin.light(0, (.7, -.7, 0), .20, -1)], wins=(188,))      # 188: her collar, whose tip went through the hand
    k = sm(c - .3, d, t); B = _air(); return frame(t, W, H, hull, [person('alison', q, v, at=at, key=KEY, kp=.82, fp=.24, amb=.11), strap, piece, drops(B(9 + t * .6))] + ([hnd] if u > 0 else []), mm=70 * (124 / 70) ** k, look=(-.004 * k, 0, -.018 - .040 * k), dim=.45)
HAND9 = dict(at=(84, 20, -96), f=(-.10, .02, 1), n=(-.90, -.42, .05))    # her left hand beside the piece, in the piece's own space (mm)
@functools.lru_cache(1)
def _pinch9():
    """the thumb under it, two fingertips at its outer edge, the other two out of the way; worked out once, in the piece's own space"""
    L = Loc((0, 0, 0), (1, 0, 0), (0, 0, 1)); hw = dict(at=L.X(HAND9['at']), f=L.D(HAND9['f']), n=L.D(HAND9['n']), right=False); s = hand.blend(hand.RELAXED, hand.FLAT, .25); s['curl'][2] = (52, 62, 30); s['curl'][3] = (62, 66, 34)
    for k, x in ((0, (23, 9, 41)), (1, (23.5, 9, 24)), (4, (8, 17, -26))): s = hand.reach(s, k, L.X(x), hold=.002, **hw)
    return s
@functools.lru_cache(1)
def _air():
    b = beads_.hang(seed=5, at=(0, .9, .0), size=(.9, .55, .45), n=90, big=.016); return b
for f in (F1, F2, F3, F5, X1, X7): f.on = 2
