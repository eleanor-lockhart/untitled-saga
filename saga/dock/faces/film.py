"""The close shots of the Aurora: F1 F2 F3 F4 F5 F7 F9, X1, X7. The heads are common/act5.py and common/faces5.py, the frame and the hands faceset.py; here is only what they do, where they are, and who lights them.
Close shots stand still. The porcelain half never moves, and that is what is touching about it."""
import crimson
from faceset import *
import bubble, lie5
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
    b = act_(q, (.25, dict(corner=.9, cheek=.85, part=3.2, jaw=2., browin=5., browout=3.2, lidlow=.4, pitch=-1, roll=-6), .9), (1.3, dict(corner=.72, cheek=.7, part=0., jaw=0., pitch=-6, roll=5), 1.3), (1.45, dict(gaze=(-.10, -.9, -.30))), (2.2, dict(gaze=A)), (2.5, dict(corner=.9, cheek=.85, part=2.8, jaw=1.8, roll=2, pitch=-3), 1.2), base=dict(gaze=A, corner=.35, cheek=.3, browin=3., browout=2., yaw=-10, pitch=-4, lid=1.04)); b['roll'] += 1.2 * math.sin(q * 3.1); lidded(b, q, 1.35, 3.9)
    KEY = (-.32, -.84, .42); S = person('steward', q, v, at=PS, key=KEY, kp=.98, fill=(.7, -.75, .1), fp=.40, amb=.17, rim=((.85, .5, .2), .9, 14)); Y = person('apprentice', q, b, at=PY, key=KEY, kp=.92, fill=(.7, -.75, .1), fp=.40, amb=.19, rim=((.8, .55, .25), .95, 15))
    def gl(M, T, F, K, Z, cam):                                      # what the gun throws: a thin line that slides over the white cheek and goes out
        u = (t - g) / .50
        if not 0 <= u <= 1.15: return
        line_of_light(M, T, K, cam, PS + A3(.035, -.085, -.010), -.080 + .150 * u, .0046 * min(1., (1.15 - u) * 4) * min(1., u * 8 + .2), (act5.PORC, act5.BAND, act5.SEAM, act5.MARK), 'steward')
    return frame(t, W, H, doorway, [S, Y], mm=74, look=(0, 0, -.036), passes=gl, swap={('apprentice', act5.SKIN): COOL} if COOL else None)
import os; COOL = eval(os.environ.get('COOL', 'None'))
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
def placed(who, head, A, **k):
    """somebody of crew5 with the middle of the head at a point (metres): where the feet are follows from it"""
    o = A3(head) - (0, 0, 1.7)
    for _ in range(4): p = crew5.pose(who, o, A, **k); o = o + A3(head) - p['H']
    return p
def captain(q, at, facing, gaze, **k):
    """the captain at the edge of a picture, near and dark, seen from behind the shoulder: long face, rings from the collar to the chin"""
    return person('captain', q, {**dict(gaze=gaze, lid=.86, pitch=-7), **k.pop('v', {})}, at=at, facing=facing, **k)
def ring_hand(wrist, f, n, fore, shape, right=True, scale=1.08, rings=16, thing=None, L=None, **k):
    return held(grip(hand.pose(wrist, f, n, shape, right=right, fore=fore, forelen=.20, scale=scale, thick=1.02), fore, rings=rings, sleeve=.235, thing=thing), L or [burin.light(0, (-.5, -.7, .5), .80, -1), burin.light(0, (.7, -.7, 0), .22, -1)], **k)
def layers(im, t, W, H, ppl, passes=None, **kw):
    """people over a finished picture (a bubble and its shadow lie behind them)"""
    fr, al = frame(t, W, H, black, ppl, passes=passes, alpha=True, **kw); return (im * (1 - al) + fr * al + .5).astype(np.uint8)
def cast(im, t, W, H, place, tail, born, gone, lit=3, **sh):
    """bubble.lay's shadow on a wall, worked out at twice the size: at 1920 its edge has no stairs"""
    r = bubble.shade(t, W * 2, H * 2, place, tail, born, gone, 1, **sh)
    if r is None: return im
    k, pool = (cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA) for a in r); v = im.astype(np.float32) / 255; X = np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4).astype(np.float32); pt = max(2.6, 6.6 * W / 1920); ph = np.mgrid[:H, :W][0].astype(np.float32) / pt * .5; ph = np.abs(ph - np.floor(ph) - .5) * 2
    X = np.maximum(X, (np.clip((pool * 1.25 - ph) * pt + .5, 0, 1) * (pool > .02))[..., None] * burin.LIN[lit]); return burin.down((X * (1 - k[..., None]) + burin.LIN[0] * k[..., None]).astype(np.float32), 1)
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
    im = frame(t, W, H, wall, [], at=(.20, .06), lit=.9, **kw); bk = dict(place=(*B, .30, .43), tail=(.325, .60), born=a, gone=b + 1.0); im = cast(im, t, W, H, *bk.values(), sketch=told, at=a + .35, off=(.238, .080), size=1.12)
    im = layers(im, t, W, H, [S, cap], **kw); im = bubble.lay(im, t, sketch=tells, write=0, draw=.6, **bk); return layers(im, t, W, H, [hd], **kw) if t > b - .55 else im
P4 = .068                                                               # the middle of the pier
def room4(x, y, t, pw):
    """two windows and a dark pier between them, where the small thing he holds up is seen"""
    m, T, f = window(x, y, t, pw, .005, .27, dark=.62, k_=(-.40, .40)); q = np.abs(x - P4) < .125; e = np.abs(np.abs(x - P4) - .125) < .004; T = np.where(q, .10 - .06 * np.abs(x - P4) / .125, T * .85); m[q] = WALLM; T = np.where(e & (y > 0) & (y < .275), .50, T); return m, T, np.where(q, y / pw, f)
def standing(who, head, fwd, look, q, act, **k):
    """somebody of crew5: far away, whole, afloat"""
    p = placed(who, head, crew5.frame(fwd), look=look, act=act, **k); p['float'] = 1.; return p
S4 = 1.22; HW4 = dict(f=unit((-.16, .06, .985)), n=unit((-.86, -.50, -.06)), right=True); HW4['at'] = -HW4['f'] * .076 - HW4['n'] * .054 - unit(np.cross(HW4['f'], HW4['n'])) * .024
@functools.lru_cache(2)
def _press4(down):
    """the inhaler as everybody holds one: forefinger over the can, thumb under it, the others behind. It stands at the origin, upright. down: pressed"""
    s = hand.blend(hand.RELAXED, hand.FLAT, .30); s['curl'][0] = (26, 62, 34)
    for k, x in ((0, (-.003, 0, (.0445 - .0045 * down) * S4 + .001)), (4, (.004, 0, -.0372 * S4 - .001)), (1, (.012, .034, .014)), (2, (.014, .052, -.006)), (3, (.018, .068, -.026))): s = hand.reach(s, k, A3(x), hold=.0015, **HW4)
    return s
def breath(u, Q):
    """puffer.puff in the world: rows for dots(), and how light each is: two thirds of them white, the far ones grey"""
    c = puffer.puff(u); X = Q[:3] + Q[12] * (c[:, :1] * Q[3:6] + c[:, 1:2] * Q[6:9] + c[:, 2:3] * Q[9:12]); far = np.argsort(np.argsort(c[:, 0])) > len(c) * .67; return np.column_stack([X, c[:, 3] * Q[12]]), np.where(far, .5, .9)
def F4(t, W, H):
    """what he found. Look at it: this is what it is for"""
    a, b = cue('holds_up'), cue('takes_it'); q = two(t); C = (.45, -.62, .20); pr = a + .50; u = sm(a - .50, a + .12, q); g = sm(b + .28, b + .95, q); I0 = A3(.058, -.24, .030) + (1 - u) * A3(.03, .0, -.26); I = I0 + g * A3(.17, -.10, -.06)
    v = act_(q, (a - .1, dict(gaze=tuple(I0), browin=1.6)), (pr + .42, dict(gaze=C, browin=5.0, browout=1.6, knit=1.0, wide=.9, roll=-5), 1.), (pr + .9, dict(part=1.8, jaw=1.2)), (b - .1, dict(gaze=tuple(I0), wide=.5, part=0., jaw=0.)), (b + .45, dict(gaze=C, lid=.98, wide=1.1, browin=5.4)), base=dict(gaze=C, yaw=22, pitch=3, browin=1.4, lid=.92)); lidded(v, q, pr + .04)
    kw = dict(mm=56, look=(0, 0, -.03)); S = person('steward', q, v, at=(-.215, 0, .008), key=(.55, -.70, .42), kp=.92, fp=.30, amb=.14); Q = arms.put(I, (-.66, -.75, -.02), (.0, .05, 1), S4); down = sm(pr - .06, pr + .04, t) * (1 - sm(pr + .22, pr + .40, t))
    open_ = sm(b + .14, b + .40, q); shp = hand.blend(hand.blend(_press4(0), _press4(1), down), hand.RELAXED, .6 * open_); at = I0 + HW4['at'] - A3(-.02, 0, .10) * sm(b + .45, b + 1.2, q); L = [burin.light(0, (.45, -.75, .45), .72, -1), burin.light(0, (-.7, -.6, .1), .22, -1)]; fo = (-.30, .22, -.93)
    mine = held(grip(hand.pose(**{**HW4, 'at': at}, shape=shp, fore=fo, forelen=.24), fo, sleeve=.17), [burin.light(0, (.45, -.75, .45), .56, -1), L[1]]); it = held(grip(hand.pose((0, 0, -9), (0, 0, 1), (0, 1, 0), hand.FLAT), (0, 0, -1), thing=Q), L)
    r = sm(b - .60, b + .06, q); w = A3(.42, -.56, -.10) * (1 - r) + (I + A3(.112, -.034, .040)) * r; theirs = ring_hand(w, (-.93, .18, .06), (-.30, .26, -.92), (.80, -.42, -.40), hand.blend(hand.RELAXED, hand.FLAT, .8 * (1 - sm(b - .05, b + .20, q))), L=L)
    cap = captain(q, (.298, -.42, .170), (-.86, .50, 0), (-.20, 0, .02)); puffs = [dots(*breath(t - pr, arms.put(I0, (-.66, -.75, -.02), (.0, .05, 1), S4)))] if pr < t < pr + 2.6 else []
    z = .012 * math.sin(q * 1.1); pa, py = A3(.84, 4.6, .02 + z), A3(1.40, 4.5, -.03 - z); La = [burin.light(0, (.45, -.70, .55), .72, -2), burin.light(0, (-.6, .6, .3), .30, -2)]; back = bodies([standing('alison', pa, (.62, -.78, 0), tuple(py), q, dict(corner=.35, lid=.85, gaze=tuple(py), key=(.75, -.60, .30), kp=.80, amb=.14), handr=(.12, .30, 1.08), handl=(-.10, .32, 1.02)), standing('apprentice', py, (-.62, -.78, 0), tuple(pa), q, dict(corner=.8, cheek=.7, part=2. * max(math.sin(q * 7), 0), jaw=1., gaze=tuple(pa), key=(-.60, -.75, .30), kp=.80, amb=.14), handr=(.34, .34, 1.20 + .03 * math.sin(q * 4)), handl=(-.16, .30, 1.0))], La, amb=.08, s=2)
    return frame(t, W, H, room4, [S, it, mine, cap, back, *puffs] + ([theirs] if t > b - .60 else []), **kw)
def lamp5(x, y, t, pw, at=(.0, .0)):
    """the window behind her; and right behind her bubble the lamp of the bridge"""
    m, T, f = window(x, y, t, pw, -.03, .27, dark=.75); r = np.hypot((x - at[0]) * .86, (y - at[1]) * 1.10); a = np.arctan2(y - at[1], x - at[0]); g = 1.12 * np.exp(-np.maximum(r - .10, 0) / .085) + .05 * np.sin(a * 37) * (r > .1); q = g > .30; m[q] = WARM; T = np.where(q, np.clip(g, 0, .98), T); f = np.where(q, r / pw, f); return m, T, f
UV5 = (-.035, .085, .93)                                              # where the shadow play lies on the palm, and how large (60 mm)
def F5(t, W, H):
    """what she says of it; and what its shadow says"""
    a, s = cue('argues'), cue('shadow_tells'); q = two(t); C = (.42, -.75, .24); talk = max(math.sin(q * 8.3), 0) * max(math.sin(q * 2.9 + .5), 0) ** .5 * sm(a, a + .1, q) * (1 - sm(4.3, 4.4, q))
    v = act_(q, (a - .3, dict(PUT_ON, corner=(.62, .56), browin=2.4, browout=2.), .7), (a + .8, dict(roll=6)), (2.6, dict(gaze=(.15, -.9, .30))), (3.1, dict(gaze=C, roll=-3)), (4.5, dict(corner=(.66, .62), lidlow=.4)), base=dict(LEVEL, gaze=C, yaw=22, pitch=2)); v['part'] = 2.6 * talk; v['jaw'] = 2.2 * talk; lidded(v, q, 2.2, 5.3)
    kw = dict(mm=52, eye=(0, -1.25, .09), look=(0, 0, -.045)); A = person('alison', q, v, at=(-.225, .05, .0), key=(-.35, -.85, .35), kp=.72, fp=.24, amb=.12, rim=((.55, .70, .42), .97, 15)); cap = captain(q, (.252, -.50, .175), (-.80, .60, 0), (-.23, 0, .0))
    f = unit((-.85, .50, .0)); n = unit((-.05, -.62, .78)); n = unit(n - f * (n @ f)); th = np.cross(f, n); S = 1.10; w = A3(.112, -.700, -.065) + (0, 0, .003 * math.sin(q * 1.3)); fo = unit((.66, -.70, -.26)); an = .06 * math.sin(q * .9)
    I = arms.put(w + S * (f * .128 + n * .014) + A3(0, 0, .029), (-.60 + an, -.80, -.02), (.05, .05, 1), .92)      # it stands on her fingers, white, its mouth to us
    P = hand.pose(w, f, n, hand.blend(hand.FLAT, hand.RELAXED, .42), right=True, fore=fo, forelen=.30, scale=S); hd = held(grip(P, fo, rings=16, sleeve=.25, thing=I), [burin.light(0, (-.10, -.30, .95), .94, -1), burin.light(0, (.8, -.5, .1), .20, -1)], skin=PALM, amb=.08)
    c0 = w + S * (f * .050 + n * .014 - th * .002); ax = unit(A3(1, 0, 0) - n * n[0]); ay = unit(np.cross(n, ax)); ay = ay * np.sign(ay[2]); k = sm(a + .25, a + .7, t); o = sm(s - .1, s + .35, t)
    def fall(M, T, F, K, Z, cam):                                    # what the bubble throws forward, on the open hand: first a round dark, then what is true
        p = (M == PALM) | (M == HNA) | (M == MET)
        if k <= 0 or not p.any(): return
        X = ground(cam, Z)[p] - c0; e_ = A3(cam.eye) - c0; d_ = X - e_; Xp = e_ + d_ * (-(e_ @ n) / (d_ @ n))[:, None]; Xp = Xp * .7 + X * .3; u, v_ = Xp @ ax / .060, Xp @ ay / .060;      # mostly flat: bent over the ball of the thumb her gun looked like a tail
        B = lie5.at(lie5.play(max(q - s, 0.) * 1.3), (u - UV5[0]) / UV5[2], (v_ - UV5[1]) / UV5[2]); r = np.hypot(u, v_); w_ = np.arctan2(v_, u); tail_ = np.clip(1 - np.abs((w_ - math.radians(-152.) + math.pi) % (2 * math.pi) - math.pi) / .30, 0, 1); disc = np.clip((.74 * k * (1 + .045 * np.cos(3 * w_ + .6) + .035 * np.sin(5 * w_) + .62 * tail_ ** 1.2) - r) * 14 + .5, 0, 1);      # it has the bubble's shape, tail and all: a plain black oval was a hole in the hand
        on = np.abs(X @ n) < .030; m = M[p]; page = np.clip((1.02 - np.hypot((u - .02) / 1.05, v_ - .02)) / .22, 0, 1) * o * on * (m != MET); t_ = np.maximum(T[p], .735 * page) * (1 - np.maximum(.80 * disc * (1 - o), .97 * B[0] * o) * on)
        for j, mat, tone in ((13, INH + arms.BAND, .97), (9, WHITEM, .68), (12, CYAN, .68)): j = (B[j] * o * on > .5); m[j] = mat; t_[j] = tone                                       # the only colours in it: whose hair it is; and the shot
        M[p] = m; T[p] = t_
    def dusk(M, T, F, K, Z, cam): p = Z < 1e8; z = ground(cam, Z)[p][:, 2]; T[p] = np.maximum(T[p] * np.clip((z + .278) / .085, 0, 1) ** .8, .01)      # her breast goes down into the dark
    pl, tail = (.535, .275, .36, .50), (.375, .575); im = frame(t, W, H, lamp5, [], at=(pl[0] - .5, (.5 - pl[1]) * H / W), dim=.8, **kw); im = layers(im, t, W, H, [A, lambda *a_: strap(*a_, low=.6)], passes=dusk, **kw); im = bubble.lay(im, t, pl, tail, sketch=lie5.lie, born=a, write=0, draw=.55); return layers(im, t, W, H, [cap, hd], passes=fall, **kw)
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
def X7(t, W, H):
    """so glad: she is alive. Over her shoulder"""
    a, b = cue('glad'), cue('hand_out'); q = two(t); YO = A3(-.185, 0, -.01); come = 1 - (1 - sm(-.35, a + .15, q)) ** 1.4; AL = A3(.205, -.30, .075) + (1 - come) * A3(.03, .03, .205) + A3(0, 0, .004 * math.sin(q * 1.2)); HER = tuple(AL)
    v = act_(q, (a - .45, dict(gaze=HER, lid=1.12, wide=1.5), .8), (a - .3, dict(pitch=5, yaw=22, roll=0), 1.), (a, dict(corner=.9, cheek=.85, browin=5., browout=3.2, part=5., jaw=4., lid=1.06, lidlow=.4, wide=.3, knit=0.), 1.5), (b, dict(roll=-7, pitch=7, yaw=25), 1.4), (b + .8, dict(part=3.2, jaw=2., lid=1.)), base=dict(gaze=(-.42, -.9, -.42), yaw=4, pitch=-7, browin=4.6, browout=.6, knit=2., part=1.8, corner=-.15)); lidded(v, q, a + .85); v['loose'] = 1.15
    A = person('apprentice', q, v, at=YO, key=(-.35, -.82, .40), kp=1.0, fp=.30, amb=.19, rim=((.9, .3, .2), .6, 14))
    back = person('alison', q, dict(gaze=tuple(YO), pitch=-3, yaw=0., loose=1.2, fall=.55 * (1 - come), down=(0, 0, 1)), at=AL, facing=(-.66, .75, 0), key=(-.8, .35, .5), kp=.42, fill=(.6, -.7, .2), fp=.10, amb=.05, rim=((-.85, .30, .35), .95, 14))
    u = sm(b - .1, b + .75, q); L = [burin.light(0, (-.5, -.72, .5), .80, -1), burin.light(0, (.7, -.6, 0), .22, -1)]; fo = (-.35, .35, -.87); P = hand.pose(A3(-.045, -.24, -.250 + .175 * u), (.42, -.28, .86), (.62, -.76, -.10), hand.blend(hand.FLAT, hand.RELAXED, .40), right=False, fore=fo, forelen=.2); hd = held(grip(P, fo, sleeve=.050, cuff=.035), L, skin=PALM, amb=.07)
    ck = On(pose(**v), YO).X((-46, 70, -34)); g = sm(b + .35, b + .85, t); gun = barrel(A3(-.010, -.17, -.098) + (1 - g) * A3(.16, -.14, -.08), ck, [burin.light(0, (-.5, -.7, .55), .60, -1), burin.light(0, (.8, .2, .4), .5, -1)])
    def aim(M, T, F, K, Z, cam):                                     # something looks at the young one
        b_ = is_(M, 'alison', act5.METAL); T[b_] = .01; F[b_] = 0      # nothing at her collar shines from behind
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
for f in (F1, F2, F3, F4, F5, X1, X7): f.on = 2
