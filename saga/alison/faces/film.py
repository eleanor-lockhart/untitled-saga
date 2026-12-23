"""The fifteen face shots. The heads are common/act.py; here is only what they do, where they are, and who lights them.
Every close shot stands still. She changes fast, holds, and lets go with the eyes last; the navigator's face comes slowly and never quite stops."""
import sys, pathlib; R_ = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [p for p in (str(R_ / 'common'), str(R_), str(R_.parent), str(R_.parent / 'kit')) if p not in sys.path]
import crimson, math, numpy as np, cv2, burin, clock, act, bubble, hand
from act import pose, put
from ease import sm, two, keys, blink
from clock import cue
WALLM, WARM, COOL, TUN, BLACK, GLASS, HSK, HNA, HRI = range(9)
RAMP = np.zeros((32, 8), np.int64); NR = np.full(32, 2, np.int64); OWN = np.ones(32, np.int64)
for m, r in {WALLM: [0, 1, 2, 3], WARM: [0, 1, 2, 14, 15], COOL: [0, 1, 11, 12, 10], TUN: [1, 2, 3, 9, 10], BLACK: [0, 1], GLASS: [2, 3, 9], HSK: [0, 1, 2, 14, 15], HNA: [2, 14, 15], HRI: [1, 8, 9, 10]}.items(): RAMP[m, :len(r)] = r; NR[m] = len(r)
TAB = act.tables(RAMP, NR, OWN)

# ------------------------------------------------------------------ acting: poses in time
DUR = dict(gaze=.10, drift=.3, spark=.1, pupil=.35, lid=.14, wide=.12, lidlow=.2, browin=.2, browout=.2, knit=.25, cheek=.28, corner=.28, stretch=.28, part=.25, jaw=.25, press=.25, pout=.25, yaw=.62, pitch=.55, roll=.7, body=.8, push=.3)
WAIT = dict(yaw=.11, pitch=.11, roll=.16, body=.25)                  # the eyes go first
def act_(t, *K, slow=1., base=None):
    """K: (second, {numbers}, [how much slower than usual]). A number stays until another is asked for"""
    v = dict(base or {}); v.setdefault('gaze', (0., -1.25, 0.))
    for k in K:
        s = slow * (k[2] if len(k) > 2 else 1.); a = k[0]
        for n, x in k[1].items():
            u = sm(a + WAIT.get(n, 0) * s, a + (WAIT.get(n, 0) + DUR.get(n, .25)) * s, t); y = v.get(n, act.REST[n]); two_ = isinstance(x, (tuple, list)) or isinstance(y, (tuple, list))
            if two_ and n != 'gaze': x = x if isinstance(x, (tuple, list)) else (x, x); y = y if isinstance(y, (tuple, list)) else (y, y)
            v[n] = tuple(p + (q - p) * u for p, q in zip(y, x)) if two_ else y + (x - y) * u
    return v
def lidded(v, t, *at):
    for a in at: v['lid'] = v.get('lid', 1.) * blink(t, a)
    return v
LEVEL = dict(lid=.78, browin=-.1, browout=.1, pitch=6, corner=0., cheek=0., knit=0., stretch=0., part=0., jaw=0., press=0., lidlow=0., wide=0.)       # her own face: bored, level, chin up
PUT_ON = dict(corner=(.58, .52), stretch=1.5, browin=.8, browout=1.8, lid=.96, pitch=1, cheek=0., press=0.)                                             # the polite one. It stops at the mouth
PANEL = dict(light=15, key=(-.95, -.40, .12), kp=1.02, fill=(.8, -.6, 0), plane=.34)                                                                       # the wall of lamps at her right: one plane of light
WARMTH = dict(corner=(.42, .36), cheek=.4, browin=1.6, browout=1.6, lid=.96)                                                                             # the navigator at rest
# ------------------------------------------------------------------ rooms, as flat pictures: close shots stand still
def grid(w, h, roll=0.):
    y, x = np.mgrid[:h, :w].astype(np.float32); x = (x + .5 - w / 2) / w; y = (h / 2 - y - .5) / w; c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll)); return x * c + y * s, -x * s + y * c
def bump(x, a, w): return np.exp(-((x - a) / w) ** 2)
def cabin(x, y, t, pw):
    m = np.zeros(x.shape, np.int16); T = .48 * np.exp(-np.hypot(x + .30, y - .20) * 2.3) + .10; f = y / pw
    r = np.hypot((x - .30) / 1.0, (y - .06)); T = np.where(np.abs(r - .155) < .012, .62, T); T = np.where(r < .143, .06 + .30 * bump(r, .105, .012) + .4 * bump(r, .0, .03), T); f = np.where(r < .167, r / pw, f)      # a shut round hatch
    for k in (-.44, -.13, .12, .47): T = T * (1 - .75 * bump(x + .05 * y, k, .004))
    return m, np.where(np.abs(y + .17 + .02 * np.sin(x * 9)) < .012, .75, T), f
def mess(x, y, t, pw):
    m = np.zeros(x.shape, np.int16); c = np.hypot(x * .8, y + .9); T = .22 + .36 * np.exp(-np.hypot(x - .02, y - .22) * 2.6); f = c / pw; T = T * (1 - .8 * bump((c * 9) % 1, .5, .035))
    for a in (-.46, -.20, .20, .46): T = np.where(np.abs(x - a * (1 + y * .25)) < .013, .12 + .5 * (x < a), T)
    r = np.maximum(np.abs(x + .02) - .15, np.abs(y - .262) * 6); q = r < .06; m[q] = WARM; T = np.where(q, .98 - np.abs(x + .02) * .9, T); f = np.where(q, y / pw, f); return m, T, f
def engine(x, y, t, pw, lamps=1., skin=1., cool=False, burn=0.):
    """left: her panel with its warm lamps. right: the round opening and its skin of light. behind: the ribs of the reactor, going round"""
    m = np.zeros(x.shape, np.int16); a = np.arctan2(y + .02, x - .02); r = np.hypot(x - .02, y + .02); T = .16 + .22 * np.exp(-r * 2.5); q = (a / (2 * math.pi) * 14 + t * .10) % 1; T = T + .30 * bump(q, .5, .16) * np.clip(r * 3, 0, 1); f = r / pw
    o = np.hypot((x - .46) / .62, y - .01); q = o < .33; T = np.where(np.abs(o - .345) < .016, .70, T); k = np.where(q, 1, 0) > 0; m[k] = COOL; w = np.abs(((o * 24 - t * .8) % 1) - .5) * 2; T = np.where(k, .12 + skin * .38 * np.clip(1 - w * 3.2, 0, 1) * (.35 + .65 * np.clip(o / .33, 0, 1) ** 2), T); f = np.where(k, o / pw * .7, f)
    if burn: e = np.clip(1 - o / .33, 0, 1); T = np.where(k, np.maximum(T, burn * (.80 + .19 * (e > .10))), T); T = np.where(k | (T > .59), T, np.minimum(.59, T + burn * .40 * np.exp(-np.maximum(o - .33, 0) * 3.2) * (.55 + .45 * np.sin(np.arctan2(y - .01, x - .46) * 34))))
    for i in range(4):
        for j in range(4):
            e = np.maximum(np.abs(x + .455 - .042 * i), np.abs(y - .085 + .042 * j)); q = e < .0145; m[q] = COOL if cool else WARM; on = .62 + .33 * (math.sin(i * 5.1 + j * 2.7 + math.floor(t * 1.5 + i * .7)) > -.2); T = np.where(q, on * lamps, T); T = np.where((e >= .0145) & (e < .019), .05, T)
    return m, T, f
def bridge(x, y, t, pw):
    """the long window: the wall of the tunnel, close, and slow now"""
    m = np.zeros(x.shape, np.int16); T = .20 + .2 * np.clip(-y, 0, 1); f = y / pw; q = (y > -.055) & (y < .20); m[q] = TUN; X = x * (1 + .4 * y) + t * .035; b = .34 + .16 * np.sin(X * 9 + 5 * y) + .26 * bump((X * 2.6 + y * .9) % 1, .5, .10); T = np.where(q, b, T); f = np.where(q, (y * 1.0 + .06 * np.sin(X * 7)) / pw, f)
    for k in (-.36, .06, .43): T = np.where(q & (np.abs(x - k - y * .2) < .008), .02, T)
    return m, np.where((np.abs(y + .062) < .008) | (np.abs(y - .207) < .008), .99, T), f
def pipes(x, y, t, pw):
    m = np.zeros(x.shape, np.int16); q = (x * 7.5 + .2) % 1; return m, (.06 + .44 * bump(q, .33, .16)) * np.exp(-np.abs(x + .1) * 1.4), y / pw
# ------------------------------------------------------------------ a frame
FRONT = (0, -1, 0); WALLS = .46                          # how much of a wall's light is kept: a close-up is mostly black
def frame(t, W, H, room, people, roll=0., eye=(0, -1.25, 0), look=(0, 0, -.02), mm=66, fine=1., over=None, dim=1., gap=.10, **kw):
    """people: dicts for act.put. fine < 1: thinner, closer lines. over(lin, w, h): on the engraved picture, before it is made small. Returns the picture and the mask of who is in it"""
    ss = 3 if W < 700 else 2; w, h = W * ss, H * ss; pitch = max(6.2 * W / 1920, 2.7) * ss * fine; X, Y = grid(w, h, roll); m, T, f = room(X, Y, two(t), pitch / w, **kw); M = m.astype(np.int16); T = np.clip(np.where((m == WALLM) & (T < .6), T * dim * WALLS, T * (dim if dim < .5 else 1)), .01, .985).astype(np.float32); F = f.astype(np.float32); K = np.full((h, w), -1, np.int8); Z = np.full((h, w), 1e9, np.float32); cam = burin.Cam(eye, look, mm, roll)
    for p in people:
        if callable(p): p(M, T, F, K, Z, cam)
        else: put(M, T, F, K, Z, cam, **p)
    im = burin.engrave(M, T, F, K, *TAB, pitch, gap, burin.LIN); 
    if over: im = over(im, M)
    return burin.down(im, ss)
def alison(t, v, at=(0, 0, 0), facing=FRONT, **k):
    v = dict(v); v.setdefault('time', two(t)); return dict(who='alison', at=at, p=pose(**v), facing=facing, **{**dict(key=(-.55, -.72, .45), fill=(.75, -.75, 0), fp=.32, amb=.13), **k})
def navigator(t, v, at=(0, 0, 0), facing=FRONT, **k):
    v = dict(v); v.setdefault('time', two(t)); v['yaw'] = v.get('yaw', 0) + .8 * math.sin(t * 1.3); v['roll'] = v.get('roll', 0) + .7 * math.sin(t * .9 + 1); return dict(who='navigator', at=at, p=pose(**v), facing=facing, **{**dict(key=(-.42, -.80, .36), fill=(.75, -.75, 0), fp=.36, amb=.14), **k})
def lin(c): return burin.LIN[c]

# ================================================================== the shots
def F1(t, W, H):
    """asleep, upside down; wakes; the picture turns until she is not"""
    t = two(t); w, f = cue('wakes'), cue('finds_self'); roll = 180 * (1 - sm(w + .55, f - .25, t)) - 5 * sm(w + .3, f, t)
    v = act_(t, (w, dict(lid=1.02, wide=1.6, browin=5, browout=2.5, part=2.2, knit=1)), (w + .30, dict(gaze=(-.75, -1., .15), yaw=-10)), (w + .85, dict(gaze=(.8, -1., .0), yaw=9, wide=.6)), (w + 1.5, dict(gaze=(0, -1.25, .0), yaw=0, browin=3)), (f, dict(LEVEL, gaze=(.35, -1.25, -.12), yaw=5), .9), base=dict(lid=0., part=1.6, jaw=1.5, roll=9, pitch=-6, yaw=-6, browin=1.))
    v['roll'] = v['roll'] * (1 - sm(w, f, t)); v['loose'] = 1.5; v['lag'] = 7 * math.sin(max(t - w, 0) * 2.2) * math.exp(-max(t - w, 0) * .5) * (t > w); lidded(v, t, w + 1.35, f + .75)
    return frame(t, W, H, cabin, [alison(t, v, at=(0, 0, .01 * math.sin(t)), kp=.62 + .38 * sm(w - .2, w + .5, t))], roll=roll, mm=62, look=(0, 0, -.012))
def F2(t, W, H):
    """lit from below by the tablet; it goes out; she looks into the black glass and practises"""
    t = two(t); g, a, b, c, d = map(cue, ('glass_black', 'smile1', 'off1', 'smile2', 'off2')); on = 1 - sm(g - .04, g + .04, t); C = (0, -1.25, -.02)
    v = act_(t, (g + .12, dict(gaze=C, lid=.84)), (a, dict(PUT_ON, corner=(.62, .50)), .8), (b, dict(LEVEL, pitch=4), .7), (b + .45, dict(roll=-5, lid=.7)), (c, dict(PUT_ON, corner=(.72, .70), cheek=.55, lidlow=.5, browin=2.4, browout=2.6, roll=4, part=1.2), 1.), (c + .8, dict(roll=6)), (d, dict(corner=0, stretch=0, cheek=0., part=0, browin=-.1, browout=.1, lidlow=0), .6), (d + .65, dict(LEVEL, gaze=(.9, -1., .05), yaw=12, roll=0), 1.), base=dict(LEVEL, gaze=(0, -.8, -.38), pitch=-7))
    lidded(v, t, g + .02, b + .5, d + .68)
    def glass(im, M):                                                # what makes it a black mirror: two long glints, and its edge
        if t < g: return im
        h, w = M.shape; X, Y = grid(w, h); u = sm(g, g + .15, t)
        for k, wd in ((-.335, .010), (-.300, .004)): q = (np.abs(X - k - Y * .45) < wd * u) & (np.abs(Y) < .235); im[q] = lin(3)
        e = np.maximum(np.abs(X) / .478, np.abs(Y) / .2555); q = (e > 1); im[q] = lin(0); im[(e > .990) & (e <= 1)] = lin(8); return im
    A = alison(t, v, key=(0, -.62, -.62) if t < g else (-.55, -.72, .45), kp=.95 if t < g else .86, light=12 if t < g else -1, fp=.16 if t < g else .30, amb=.10)
    return frame(t, W, H, cabin, [A], mm=74, dim=.35 if t < g else .55, over=glass, look=(0, 0, -.025))
def F3(t, W, H):
    """the navigator tells about one of her ships, and laughs"""
    l, b, p = map(cue, ('laugh', 'bubble1', 'pop1')); G = (-1.0, -.8, 0.); ha = sm(l, l + .3, t) * (1 - sm(l + 1.0, l + 1.6, t)) + .8 * sm(3.2, 3.45, t) * (1 - sm(4.3, 4.9, t)); bob = math.sin(t * 2 * math.pi * 2.6) * ha
    v = act_(t, (l, dict(corner=1., cheek=1., part=6., jaw=6, pitch=9, yaw=-15, roll=-6, browin=3.4, browout=3.6, lid=.86), 1.3), (l + 1.0, dict(corner=.7, cheek=.75, part=2.5, jaw=2, pitch=2, yaw=-26, roll=2, lid=.96), 1.4), (3.15, dict(corner=1.05, cheek=1.05, part=7, jaw=6, pitch=8, yaw=-17, roll=-6, lid=.80), 1.2), (4.3, dict(corner=.72, cheek=.7, part=.6, jaw=0, pitch=1, yaw=-28, roll=3, lid=.94), 1.6), base=dict(WARMTH, gaze=G, yaw=-24, corner=.55, cheek=.5))
    v['jaw'] = v['jaw'] + 1.6 * max(bob, -.6); v['pitch'] += .4 * bob; v['push'] = .3 * math.sin(t * 4.) * ha + .25 * math.sin(t * 2.1) * math.exp(-abs(t - 3.) * .3); lidded(v, t, 2.3, 5.1)
    talk = .9 * max(math.sin(t * 9), 0) * (sm(b, b + .2, t) - sm(3.0, 3.2, t)); v['part'] += 2.4 * talk; v['jaw'] += 2 * talk
    im = frame(t, W, H, mess, [navigator(t, v, at=(.130, 0, -.03))], mm=55, look=(0, 0, -.03)); return bubble.lay(im, t, (.245, .335, .38, .50), (.565, .655), sketch='wreck', born=b, gone=p)
def F4(t, W, H):
    """her nice story, and the shadow of it"""
    b, s = cue('bubble2'), cue('shadow2'); N = (1.1, -.8, .02)
    v = act_(t, (.45, dict(PUT_ON, yaw=20), .8), (b, dict(roll=4)), (3.3, dict(gaze=(.9, -1., -.25))), (3.7, dict(gaze=N, roll=-2)), (4.9, dict(corner=(.62, .60))), base=dict(LEVEL, gaze=N, yaw=24)); talk = max(math.sin(t * 8.3), 0) * max(math.sin(t * 2.9 + .5), 0) ** .5 * sm(b, b + .1, t) * (1 - sm(4.6, 4.7, t)); v['part'] = 2.6 * talk; v['jaw'] = 2.2 * talk; lidded(v, t, 2.05)
    im = frame(t, W, H, mess, [], dim=.8, look=(0, 0, -.03)); place, tail, kw = (.565, .30, .33, .46), (.375, .64), dict(sketch='house', born=b, shadow=dict(sketch='claw', at=s, off=(.255, .235), size=1.02, lit=3))
    im = bubble.lay(im, t, place, tail, before=True, **kw); fr = frame(t, W, H, lambda x, y, t, pw: (np.full(x.shape, BLACK, np.int16), x * 0 + .01, y / pw), [alison(t, v, at=(-.155, 0, 0))], mm=60, look=(0, 0, -.03)); al = matte(t, W, H, [alison(t, v, at=(-.155, 0, 0))], mm=60, look=(0, 0, -.03))
    im = (im * (1 - al) + fr * al + .5).astype(np.uint8); return bubble.lay(im, t, place, tail, **{**kw, 'shadow': None})
def matte(t, W, H, people, **k):
    """how much of each pixel the people cover, so that a shadow can fall behind them"""
    w, h = W * 2, H * 2; M = np.zeros((h, w), np.int16); T = np.zeros((h, w), np.float32); F = T.copy(); K = np.zeros((h, w), np.int8); Z = np.full((h, w), 1e9, np.float32); cam = burin.Cam(k.get('eye', (0, -1.25, 0)), k['look'], k['mm'])
    for p in people: put(M, T, F, K, Z, cam, **p)
    return (M >= 32).reshape(H, 2, W, 2).mean((1, 3))[..., None].astype(np.float32)
def hand_in(P, key=(-.42, -.80, .36), box=.16):
    """a hand of saga/hand.py in the picture, the navigator's skin, two rings"""
    def go(M, T, F, K, Z, cam):
        H, W = M.shape; s = 2; w, h = W // s, H // s; m, t, f, k, z = burin.trace(hand._scene, hand._phase, w, h, cam.row(), P, np.array([burin.light(0, key, .85, -1), burin.light(0, (.7, -.7, 0), .25, -1)], float), 3., .10, .5 / cam.mm * 36 / w); up = lambda a: cv2.resize(a, (W, H), interpolation=cv2.INTER_NEAREST); li = lambda a: cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR)
        m, z = up(m), up(z); q = (m >= 0) & (z < Z); M[q] = np.where(m == hand.NAIL, HNA, HSK)[q]; T[q] = np.clip(li(np.where(up(m)[::s, ::s] < 0, .3, t)) * .80, .02, .98)[q]; F[q] = up(f)[q]; Z[q] = z[q]
        for fi, a in ((1, .42), (2, .40), (3, .45)):                 # rings
            p0, p1 = np.array(hand.where(P, fi, 0)), np.array(hand.where(P, fi, 1)); c = p0 + (p1 - p0) * (a + .2); d = (p1 - p0) / np.linalg.norm(p1 - p0); e = c - cam.eye; dep = e @ cam.f; fp = cam.mm / 36 * W; px = lambda v: np.array([W / 2 + fp * ((v - cam.eye) @ cam.r) / ((v - cam.eye) @ cam.f), H / 2 - fp * ((v - cam.eye) @ cam.u) / ((v - cam.eye) @ cam.f)]); o = px(c); ax = px(c + d * .01) - o; L = np.linalg.norm(ax) + 1e-6; ax /= L; r = .0125 * fp / dep
            y0, y1, x0, x1 = int(max(o[1] - r * 1.5, 0)), int(min(o[1] + r * 1.5, H)), int(max(o[0] - r * 1.5, 0)), int(min(o[0] + r * 1.5, W))
            if y1 <= y0 or x1 <= x0: continue
            Y, X = np.mgrid[y0:y1, x0:x1]; al = (X - o[0]) * ax[0] + (Y - o[1]) * ax[1]; ac = -(X - o[0]) * ax[1] + (Y - o[1]) * ax[0]; g = (np.abs(al + .12 * ac * ac / r) < r * .26) & (M[y0:y1, x0:x1] == HSK) & (np.abs(ac) < r * 1.3); M[y0:y1, x0:x1][g] = HRI; T[y0:y1, x0:x1][g] = np.clip(.75 - .5 * ac / r, .1, .97)[g]
    return go
def F5(t, W, H):
    """a finger to the burnt tag, and for a moment she does not laugh"""
    a, b = cue('touches_burnt'), cue('laughs_again'); G = (-1.0, -.9, 0.); at = (-.045, 0, -.03)
    v = act_(t, (a - .55, dict(gaze=(.62, -.9, .02), yaw=-4), 1.6), (a + .05, dict(corner=-.12, cheek=0., browin=4.6, browout=.2, lid=.80, pitch=-5, roll=5, part=0), 2.2), (a + 1.0, dict(gaze=(.5, -.9, -.45), lid=.72), 1.5), (b, dict(gaze=G, corner=.72, cheek=.75, browin=2.6, browout=2.6, lid=.94, yaw=-20, roll=-4, pitch=3, part=1.6), 2.), base=dict(WARMTH, gaze=G, yaw=-16, corner=.62, cheek=.6)); lidded(v, t, a + .95, b - .05)
    n = navigator(t, v, at=at); n['p']['push'] = .35 * math.sin((t - a) * 7) * math.exp(-max(t - a, 0) * 1.6) * (t > a); tag, root = act.burnt_at(n['p'], at); u = sm(a - .75, a, t) * (1 - sm(b + .1, b + .85, t)); tip = tag + np.array([.012, -.022, -.012]) + (1 - u) * np.array([.10, -.02, -.30]); f = np.array([-.42, .10, .90]); f /= np.linalg.norm(f)
    P = hand.pose((0, 0, 0), f, (-.55, .80, -.2), hand.blend(hand.RELAXED, hand.POINT, .75), right=False, fore=(.25, -.15, -.95), thick=1.08); d = np.array(hand.where(P, 0, 3)); P = hand.pose(tip - d, f, (-.55, .80, -.2), hand.blend(hand.RELAXED, hand.POINT, .75), right=False, fore=(.25, -.15, -.95), thick=1.08)
    return frame(t, W, H, mess, [n] + ([hand_in(P)] if u > .02 else []), mm=59, look=(0, 0, -.03))
def F6(t, W, H):
    """a gift. She has no face for it"""
    a, b = cue('no_face'), cue('puts_one_on'); tag, N = (.12, -.62, -.42), (.75, -1.0, .06)
    v = act_(t, (a - .25, dict(gaze=N, pitch=0, lid=1.0), 1.2), (a, dict(browin=4.2, browout=.4, corner=.0, part=1.5, lid=1.06, yaw=8), 2.4), (a + .75, dict(gaze=tag, lid=.92)), (a + 1.2, dict(gaze=N, corner=(.14, .06), browin=5.4, lidlow=.6), 2.), (b, dict(PUT_ON, part=0, lidlow=0, yaw=12), .55), base=dict(lid=.84, gaze=tag, pitch=-8, yaw=4, browin=.5)); lidded(v, t, a + 1.12, b - .06)
    return frame(t, W, H, mess, [alison(t, v)], mm=80, look=(0, 0, -.02), dim=.8)
def F7(t, W, H):
    """the baton's light goes; something is wrong; a shake; the lines grow thin and close"""
    a, b = cue('tremor'), cue('steadies'); lit = 1 - sm(.38, .46, t); k = sm(a, a + .15, t) * (1 - sm(b - .5, b, t)); T_ = two(t)
    v = act_(T_, (.55, dict(gaze=(.1, -1.2, -.1), lid=.86)), (a, dict(pupil=1.75, wide=1.2, lid=1.03, browin=3.5, knit=2., part=1.6, pitch=-2), .7), (a + .7, dict(gaze=(-.3, -1.2, -.25))), (a + 1.1, dict(gaze=(.2, -1.2, .05), lid=.7, stretch=2)), (b - .35, dict(lid=.0, part=0, press=.8, stretch=0)), (b + .15, dict(LEVEL, press=.12, pupil=1.35, gaze=(0, -1.25, -.15), pitch=4), 1.2), base=dict(LEVEL, gaze=(.15, -1., -.35), pitch=-3))
    j = k * np.array([math.sin(T_ * 31), math.sin(T_ * 37 + 1), math.sin(T_ * 29 + 2)]); v['yaw'] = v.get('yaw', 0) + 1.0 * j[0]; v['roll'] = v.get('roll', 0) + 1.1 * j[1]; v['loose'] = 1 + 1.2 * k
    s = sm(a, a + .9, t); return frame(T_, W, H, pipes, [alison(T_, v, at=(.001 * j[2], 0, .0006 * j[0]), key=(.45, -.75, -.35) if lit > .5 else (-.55, -.72, .45), kp=1.15 if lit > .5 else .80, light=12 if lit > .5 else -1, fp=.2 if lit > .5 else .22, amb=.10)], mm=84, fine=1 - .34 * s, gap=.10 + .10 * s, dim=.5 + lit * .8)
def F8(t, W, H):
    a = cue('remembers'); v = act_(t, (a - .45, dict(gaze=(.9, -1., .22), lid=.92), 1.), (a, dict(yaw=7, browin=2.2, wide=.5, part=1.1), 1.4), base=dict(LEVEL, gaze=(-.55, -.9, -.2), yaw=-10, pitch=3)); lidded(v, t, a - .42)
    return frame(t, W, H, engine, [alison(t, v, **PANEL)], mm=96, look=(0, 0, -.005), lamps=.9)
def F9(t, W, H):
    """she comes in smiling; then she sees what is on the panel"""
    a = cue('sees_panel'); G, Q = (-.75, -1.05, .03), (-1.15, -.5, -.32); x = .04 * (1 - sm(-.6, 1.8, t)); q = sm(a + .35, a + 1.35, t)
    v = act_(t, (.5, dict(corner=.85, cheek=.85, part=2.), 1.6), (1.2, dict(roll=-5)), (a, dict(gaze=Q)), (a + .25, dict(corner=.0, cheek=0., part=0, browin=2.2, lid=.92, pitch=-3, yaw=-22, roll=2), 3.6), (a + .75, dict(knit=2.2, browin=.2), 2.), base=dict(WARMTH, gaze=G, yaw=-15, corner=.6, cheek=.6)); lidded(v, t, 1.0, a - .08); v['push'] = .5 * (1 - sm(.2, 1.6, t)) * math.cos(t * 2.6)
    return frame(t, W, H, engine, [navigator(t, v, at=(.05 + x, 0, -.03), light=15, rim=((1, .2, .1), .85, 12))], mm=62, look=(0, 0, -.03), skin=.6)
def F10(t, W, H):
    """the lie, going to pieces while she tells it; and what it hid"""
    b, c, o = map(cue, ('bluff', 'bluff_breaks', 'smile_off')); N = (1.05, -.85, .04)
    v = act_(t, (b - .35, dict(PUT_ON, yaw=19), .6), (2.0, dict(gaze=(-1., -.7, -.2))), (2.35, dict(gaze=N, roll=-4)), (c, dict(browin=3., corner=(.66, .5), stretch=3., wide=.7)), (c + .6, dict(gaze=(.85, -.9, .3))), (c + .95, dict(gaze=N)), (o, dict(corner=0, stretch=0, browin=-.1, browout=.1, wide=0, cheek=0, roll=0), .7), base=dict(LEVEL, gaze=N, yaw=23)); talk = max(math.sin(t * 9.5), 0) * sm(b, b + .1, t) * (1 - sm(o - .5, o - .4, t)) * (.5 + .5 * math.sin(t * 3.1) ** 2); v['part'] = 2.8 * talk; v['jaw'] = 2.2 * talk; lidded(v, t, 1.75, c + .1)
    ppl = [alison(t, v, at=(-.150, 0, 0), **PANEL)]; k = dict(mm=60, look=(0, 0, -.03)); place, tail, kw = (.555, .31, .33, .48), (.385, .64), dict(sketch='valve', born=b, crack=c - .9, breaks=c, shadow=dict(sketch='engine', at=c - .7, off=(.225, .20), size=1.08, stay=True, lit=3))
    im = bubble.lay(frame(t, W, H, engine, [], skin=.35, **k), t, place, tail, before=True, **kw); fr = frame(t, W, H, engine, ppl, **k); al = matte(t, W, H, ppl, **k); im = (im * (1 - al) + fr * al + .5).astype(np.uint8); return bubble.lay(im, t, place, tail, **{**kw, 'shadow': None})
def F11(t, W, H):
    """she knows the drug, and is afraid of the girl"""
    a, b = cue('knows_drug'), cue('steps_back'); I, G = (-.45, -.75, -.16), (-.85, -1., .03); s = sm(b - .2, b + 1.3, t)
    v = act_(t, (a, dict(wide=1.6, browin=5, knit=1.4, part=1.6, lid=1.02), 1.), (a + .55, dict(gaze=G, browin=9.5, browout=3, knit=3.2, wide=2.5, lidlow=.6, stretch=3.4, corner=-.2, part=2.6, jaw=4, pitch=-3), .8), (b, dict(yaw=-9, roll=-4, pitch=4, part=1.6, jaw=2), 1.), base=dict(gaze=I, yaw=-16, knit=1.4, browin=.6, corner=0., lid=.96, pitch=-3)); lidded(v, t, a + .48)
    v['push'] = -1.1 * math.sin(max(t - b, 0) * 3.4) * math.exp(-max(t - b, 0) * .9)
    im = frame(t, W, H, engine, [navigator(t, v, at=(.115 + .03 * s, .20 * s, -.03), light=15, kp=1. - .12 * s, rim=((1, .2, .1), .9, 12))], mm=58, look=(0, 0, -.03)); return bubble.lay(im, t, (.225, .335, .38, .52), (.545, .665), sketch='drug', born=1.35, gone=5.0, write=1, draw=.5)
def F12(t, W, H):
    """everything off. The hair stops in the air"""
    a = cue('slow'); u = max(t - a, 0.); th = min(t, a) + .22 * (1 - math.exp(-u / .22)); G = (.5, -1.2, .03); s = sm(a - .1, a + .8, t); fd = sm(a + .1, clock.LEN['F12'] - .35, t); q = two(t)
    v = act_(q, (.35, dict(LEVEL, pitch=1, lid=.80, press=0, yaw=6, roll=0), .8), (a - .1, dict(pupil=.62)), base=dict(gaze=G, knit=2.4, browin=2.5, part=2.2, wide=1.4, yaw=-8, roll=9, pitch=-6)); v['lag'] = -12 * math.exp(-th * 2.0) * math.cos(th * 4); v['time'] = th * 3.0; v['loose'] = 1.6
    return frame(q, W, H, lambda x, y, t, pw: engine(x, y, th, pw, lamps=1 - .5 * s, skin=1 - .5 * s), [alison(q, v, at=(-.01, 0, 0), **{**PANEL, 'light': 15 if fd < .5 else -1}, fp=.30 - .16 * s, steps=1, fade=fd)], mm=86, fine=1 - .38 * s, gap=.10 + .14 * s, dim=1 - .55 * s)
def F13(t, W, H):
    """there is a down again"""
    a, e = cue('hair_falls'), cue('eyes_down'); q = two(t); D = (.10, -.55, -.85); u = max(t - a, 0.); drop = .020 * (1 - math.exp(-(u * 3.2) ** 1.8) * math.cos(4.6 * u))
    v = act_(q, (a + .10, dict(lid=.0, pitch=-9, browin=2.6, knit=1.2, part=1.2), 1.7), (a + 1.15, dict(pitch=-4, part=.0, knit=.3), 2.6), (e - .75, dict(lid=.86, browin=1.6), 2.2), (e, dict(gaze=D), 1.4), (e + .25, dict(pitch=-13, lid=.86, yaw=5, browin=2.4), 2.6), base=dict(LEVEL, gaze=(.55, -1.2, .02), pitch=3, yaw=5, wide=.4)); v['fallt'] = t - a; v['open'] = 1; v['time'] = min(q, a + .4); v['loose'] = 1.3; b = .5 + .5 * sm(0, .5, t)
    return frame(q, W, H, lambda x, y, t, pw: engine(x, y, t, pw, lamps=.62, burn=b), [alison(q, v, at=(-.01, 0, .012 - drop), key=(.66, -.70, .20), kp=1.12 * b, light=10, fill=(-.7, -.7, 0), fp=.22, amb=.13, soft=2.6)], mm=68, look=(0, 0, -.03))
def shoulder(x0):
    """the engineer at the edge of the picture, turned to her: a dark flat cap, a nose, a broad shoulder, one line of light"""
    el = lambda X, Y, x, y, a, b: (np.sqrt(((X - x) / a) ** 2 + ((Y - y) / b) ** 2) - 1) * min(a, b)
    def mn(*d):
        o = d[0]
        for e in d[1:]: h = np.maximum(.022 - np.abs(o - e), 0) / .022; o = np.minimum(o, e) - h * h * .0055
        return o
    def go(im, M):
        h, w = M.shape; X, Y = grid(w, h); X = X - x0; hd = mn(el(X, Y, .075, .075, .085, .100), el(X, Y, -.006, .062, .020, .013), el(X, Y, .02, -.005, .040, .035), el(X, Y, .10, -.05, .065, .10), el(X, Y, .16, -.30, .27, .20)); cp = mn(el(X, Y, .080, .150, .118, .036), el(X, Y, -.035, .132, .060, .010)); d = np.minimum(hd, cp)
        im[d < 0] = lin(0); im[(d < 0) & (d > -.0036)] = lin(9); q = (np.abs(Y - .124) < .008) & (X > -.012) & (hd < -.004) & (X < .16); im[q] = lin(11); return im
    return go
HUNG = dict(fall=1., open=1.)
def F14(t, W, H):
    """she looks at how worry is done, and does it"""
    a, b = cue('studies'), cue('worry_on'); E = (.95, -.85, .10); M_ = (.95, -.85, -.02)
    v = act_(t, (a - .1, dict(gaze=E, lid=.86), 1.), (a + .1, dict(yaw=15, roll=0)), (a + .75, dict(gaze=M_)), (a + 1.15, dict(gaze=(.85, -.9, .12), roll=7)), (b, dict(browin=4.2, lid=.96), .7), (b + .62, dict(browin=9.2, browout=1.6, knit=2.8), .6), (b + 1.15, dict(part=1.5, corner=-.28, lidlow=.6, roll=4, pitch=-2, wide=.8), .8), (b + 2.1, dict(gaze=(.2, -1.2, .0))), (b + 2.5, dict(gaze=E)), base=dict(LEVEL, **HUNG, gaze=(-.3, -1.2, .0), yaw=-4)); lidded(v, t, a + 1.1, b + .56)
    return frame(t, W, H, bridge, [alison(t, v, at=(-.075, 0, -.005), light=-1, rim=((.6, .75, .2), .75, 10))], mm=66, look=(0, 0, -.03), over=shoulder(.355))
def F15(t, W, H):
    """from one back to the other; a blink; decided"""
    a, d = cue('looks_at_backs'), cue('decides'); L, R = (-.85, -.9, .02), (.85, -.9, .05)
    v = act_(t, (.35, dict(gaze=L, yaw=-11, lid=.86)), (a, dict(gaze=R)), (a + .1, dict(yaw=11), 1.2), (a + 1.0, dict(gaze=(.0, -1.25, -.02), browin=0, knit=0, corner=0, part=0), 1.), (a + 1.1, dict(yaw=0, roll=0), 1.2), (d, dict(LEVEL, pitch=5, lid=.74, lidlow=.9, press=.25), .7), base=dict(HUNG, gaze=(.2, -1.2, 0.), browin=6., knit=1.6, corner=-.1, part=.6, pitch=2)); lidded(v, t, a + .02, d - .13)
    return frame(t, W, H, bridge, [alison(t, v, light=-1, rim=((.6, .75, .2), .75, 10))], mm=78, look=(0, 0, -.02))
# ------------------------------------------------------------------ draft 2: F16, F17. They have their own tables, and share nothing they change
import functools
from numba import njit
def turned(v): return (-v[0], -v[1], v[2])                              # the niche is looked out of: its y is my -y
EYE16, LOOK16, MM16 = (0, .462, .100), (0, -.24, .060), 41
def in16(u, v, y):
    """where in the hole, at the depth y, a point of the picture is (u, v: 0..1 from its upper left)"""
    e, l = np.array(EYE16, float), np.array(LOOK16, float); f = (l - e) / np.linalg.norm(l - e); r = np.cross(f, (0, 0, 1)); r /= np.linalg.norm(r); d = f + r * (u - .5) * 36 / MM16 - np.cross(r, f) * (v - .5) * 20.25 / MM16; return e + d * (y - e[1]) / d[1]
# the four, seated again for this lens, in profile, muzzles to the left: name, the middle of its grip in the picture, depth, forward, up, scale, two straps (along x), the point she looks at
SEAT16 = (('ion', (.268, .925), .100, (1, 0, 0), (0, 0, 1), .28, (.185, .185), (.10, 0, .08)), ('plasma', (.557, .940), .100, (1, 0, 0), (0, 0, 1), .28, (.020, .020), (.07, 0, .08)),
          ('rifle', (.803, .925), .060, (1, 0, 0), (0, 0, 1), .28, (-.085, .130), (.03, 0, .08)), ('baton', (.957, .905), .100, (0, 0, 1), (1, 0, 0), .28, (-.035, .030), (0, 0, 0)))
Q16 = lambda i: __import__('arms').put(in16(*SEAT16[i][1], SEAT16[i][2]), *SEAT16[i][3:6])
@functools.lru_cache(1)
def gun16():
    import niche, arms
    ion, pla, rif, bat, loc, A0, ST = arms.ion, arms.plasma, arms.rifle, arms.baton, arms.loc, niche.ARMS, niche.STRAP
    @njit(fastmath=True)
    def sc(x, y, z, P):
        X, Y, Z = loc(x, y, z, P, 0); i = int(P[13]); k = P[12]
        if i == 0: d, m = ion(X, Y, Z, 0.)
        elif i == 1: d, m = pla(X, Y, Z)
        elif i == 2: d, m = rif(X, Y, Z, 0.)
        else: d, m = bat(X, Y, Z, 0.)
        m += A0; hy, z0, hz = (.026, 0., .026) if i == 3 else (.036, .081, .044)
        for j in (14, 15):
            q = max(abs(burin.box(0., Y, Z - z0, 1., hy, hz, .010)) - .0014, abs(X - P[j]) - .008)
            if q < d: d = q; m = ST
        return d * k * .85, m
    @njit(fastmath=True)
    def ph(x, y, z, nx, ny, nz, m, P): return (z + .3 * y) * 900.
    return sc, ph
@functools.lru_cache(2)
def hole16(W, H, ss):
    import niche
    cam = burin.Cam(EYE16, LOOK16, MM16); w, h = W * ss, H * ss; L = niche.lights(mouth=2., brought=0.) + [burin.light(1, (-.95, -.70, .30), 2.6, 15, .7)]
    M, T, F, K, Z = niche.passes(cam, w, h, niche.state(plate=0, screws=0, other=1, ion=0, plasma=0, rifle=0, baton=0), L, lines=420., amb=.05); R = np.zeros((32, 8), np.int64); N = np.full(32, 2, np.int64); O = np.ones(32, np.int64); R[:24], N[:24], O[:24] = niche.tables(); R[niche.WALL, :4] = 0, 1, 2, 14; R[niche.PIPE, :5] = 0, 1, 2, 14, 15; R[niche.RIB, :5] = 0, 1, 2, 14, 15
    import arms; R[niche.ARMS + arms.GRIP, :5] = 0, 1, 8, 9, 9; R[niche.ARMS + arms.DARK, :5] = 0, 1, 8, 8, 9      # a grip says gun: here it may not be black
    G = []; n = max(round(.0011 * w), 1); lamp = np.array([burin.light(0, (.35, .75, .55), .42, -1)], float)
    for i, S in enumerate(SEAT16):
        m, t_, f, k, z = burin.trace(*gun16(), w, h, cam.row(), np.concatenate([Q16(i), [i, *S[6]]]), lamp, 3., .07, .5 / cam.mm * 36 / w); g = m >= 0; up = np.zeros_like(g); up[n:] = g[:-n]; bk = np.zeros_like(g); bk[:, :-n] = g[:, n:]; e = g & (~up | ~bk & (m == niche.ARMS + arms.GRIP))      # its upper edges, and the back of its grip: the one thin line of the warm light
        m = np.where(e, niche.LAMP, m); G.append((g, m, np.where(e, .8, np.where(m == niche.ARMS + arms.GRIP, np.clip(t_ * 1.1, .30, .44), np.clip(t_ * 1.25, .03, .62))), f, z))
    return cam, M, T, F, K, Z, G, act.tables(R, N, O)
def F16(t, W, H):
    """from inside the hiding place. She counts what is in it; then the face that has been acting all day lets go"""
    r = cue('rests'); q = two(t); at = A3((-.006, -.235, .118 - .006 * sm(r + .1, r + 1.2, q))); G = lambda v: tuple(at + A3(turned(v))); g = [tuple(P[:3] + P[12] * (S[7][0] * P[3:6] + S[7][2] * P[9:12])) for S, P in ((S, Q16(i)) for i, S in enumerate(SEAT16))]
    v = act_(q, (.34, dict(gaze=g[0], yaw=-4.5), .8), (.80, dict(gaze=g[1], yaw=-1), .7), (1.16, dict(gaze=g[2], yaw=3), .7), (1.62, dict(gaze=g[3], yaw=5.5), .8),
             (r, dict(corner=.02, stretch=0., press=0., browin=1.3, browout=.5, cheek=0.), 3.2), (r + .12, dict(lid=.80, lidlow=0.), 3.6), (r + .30, dict(part=.7, jaw=.8, roll=5., pitch=-2.5), 2.4), (r + .62, dict(gaze=g[1], yaw=-1.), 1.4),
             base=dict(gaze=G((0, -.70, .03)), lid=.97, corner=(.24, .17), stretch=1.1, press=.35, browin=1.1, browout=1.7, pitch=-3, roll=-1.5))
    lidded(v, q, r - .12); v['lid'] *= 1 - .9 * sm(r + .88, r + 1.04, q) * (1 - sm(r + 1.12, r + 1.42, q))      # the second blink is a slow one
    ss = 3 if W < 700 else 2; cam, M, T, F, K, Z, guns, tab = hole16(W, H, ss); M, T, F, K, Z = (x.copy() for x in (M, T, F, K, Z))
    put(M, T, F, K, Z, cam, 'alison', at, pose(**{**v, 'time': q}), facing=(0, 1, 0), key=turned((-.62, -.72, .30)), kp=.70, fill=turned((.7, -.7, 0)), fp=.24, amb=.12, rim=(turned((.80, .55, .20)), .95, 15))
    for m_, a_, b_, c_, z_ in guns: e = m_ & (z_ < Z); M[e], T[e], F[e], K[e], Z[e] = a_[e], b_[e], c_[e], -1, z_[e]
    return burin.down(burin.engrave(M, T, F, K, *tab, max(6.2 * W / 1920, 2.7) * ss, .10, burin.LIN), ss)
A3 = lambda v: np.array(v, float)
# ---------- the inhaler and her own hand, together, beside a face
INH, HA = 9, 21                                                          # where their materials begin in the table of F17
def table17():
    import arms
    R, N, O = RAMP.copy(), NR.copy(), OWN.copy()
    for m, r in arms.RAMPS.items(): R[INH + m, :len(r)] = r; N[INH + m] = len(r)
    for m, r in {hand.SKIN: [1, 2, 3, 9, 10], hand.NAIL: [0, 0, 1, 2], hand.CLOTH: [0, 1, 2, 3], hand.CREASE: [0, 1, 2], hand.TOUCH: [1, 2, 3, 9, 10]}.items(): R[HA + m] = 0; R[HA + m, :len(r)] = r; N[HA + m] = len(r)
    R[26, :2] = 14, 15; R[27, :2] = 1, 2                               # one dose left, four gone (O4)
    return act.tables(R, N, O)
@functools.lru_cache(1)
def held17():
    import arms
    inh, loc, own, dot, win = arms.inhaler, arms.loc, arms.STEEL, arms.dot, arms.WINDOW; n = hand.N
    @njit(fastmath=True)
    def sc(x, y, z, P):
        d, m = hand.hand(x, y, z, P); d *= .92; m += HA
        e = n + 13; ax, ay, az = x - P[0] - .075 * P[e], y - P[1] - .075 * P[e + 1], z - P[2] - .075 * P[e + 2]; u = ax * P[e] + ay * P[e + 1] + az * P[e + 2]; r = math.sqrt(max(ax * ax + ay * ay + az * az - u * u, 0.)); q = max(r - .041 - .03 * max(u, 0.) - .0012 * math.sin(u * 160.), -u) * .85      # her sleeve
        if q < d: d = q; m = HA + (4 if u < .010 else 2)
        X, Y, Z = loc(x, y, z, P, n); k = P[n + 12]; q = math.sqrt(X * X + Y * Y + (Z - .01) ** 2) - .085
        if q * k > .02: q = q * k; mm = own
        else: q, mm = inh(X, Y, Z); q *= k * .9
        if q < d:
            d = q; m = mm + INH
            if mm == win:
                i = dot(X, Z)
                if i >= 0: m = 26 if i == 0 else 27
        return d, m
    @njit(fastmath=True)
    def ph(x, y, z, nx, ny, nz, m, P):
        if m == HA + 2 or m == HA + 4: return ((x - P[0]) * P[n + 13] + (y - P[1]) * P[n + 14] + (z - P[2]) * P[n + 15]) * 300.
        if m < HA or m > HA + 4: X, Y, Z = loc(x, y, z, P, n); return (Z + .25 * X) * 420.
        if m >= HA: return hand.hand_phase(x, y, z, nx, ny, nz, m - HA, P)
        X, Y, Z = loc(x, y, z, P, n); return (Z + .25 * X) * 420.
    return sc, ph
def in_world(q, p, at, facing):
    """a point of her head, in millimetres, where it is in the picture's space"""
    f = A3(facing); f /= np.linalg.norm(f); B = np.stack([np.cross(f, (0, 0, 1)), f, (0, 0, 1)]); R = act.rot(p['yaw'], p['pitch'], p['roll']); return A3(at) + (R @ (A3(q) - act.PIV) + act.PIV) @ B / 1000, (R @ A3((0, 1, 0))) @ B, (R @ A3((0, 0, 1))) @ B
FORE17 = (.42, -.10, -.90)
def mouth17(p, at, facing):
    s = act.face('alison'); s.build(p); return in_world((s.P[act.IX['uw0']] + s.P[act.IX['lw0']]) / 2, p, at, facing)
def F17(t, W, H):
    """the medicine at her lips; she waits, and does not take it"""
    a, r = cue('at_lips'), cue('refuses'); q = two(t); FA = (.42, -.90, 0); at = (-.050, 0, .002 * sm(a, a + .7, q) - .003 * sm(r, r + .8, q)); up = sm(-.30, a, q); dn = .10 * sm(r + .10, r + .50, q) + .17 * sm(r + .42, r + .86, q) + .73 * sm(r + 1.04, clock.LEN['F17'] + .06, q)      # it starts, it stops near her chin, it goes
    off = 1 - up + dn
    see = lambda z: (.30, -.35, z)
    v = act_(q, (a - .28, dict(part=5.2, jaw=7., browin=3.4, knit=1.2), .9), (a + .02, dict(lid=0., part=4.4, jaw=6.2, pout=.7), 1.3), (a + .45, dict(browin=5., knit=2.2, pitch=5), 2.),
             (r - .16, dict(lid=.93, gaze=see(-.10), browin=5.6), 1.1), (r + .10, dict(part=2.4, jaw=2.6, pout=0.), 1.3), (r + .28, dict(gaze=(.62, -1.0, .05)), 1.), (r + .36, dict(part=0., jaw=0., press=.75, browin=2.2, knit=1.4, lid=.80, pitch=3), 1.8), base=dict(gaze=see(-.20), yaw=17., pitch=1., lid=.80, part=.8, browin=1.6, knit=.6, pupil=1.45))
    p = pose(**{**v, 'time': q}); m, fw, uw = mouth17(p, at, FA)
    import arms
    sc = 1.10; ax = -fw + A3((0, 0, .34)); ax /= np.linalg.norm(ax); u_ = A3((0, 0, 1)); u_ = u_ - ax * (u_ @ ax); u_ /= np.linalg.norm(u_); tip = m - fw * .004 + A3((.055, -.050, -.215)) * off ** 1.15 - ax * .020 * sm(0, .12, off)
    c = tip - sc * (ax * .0455 - u_ * .0227); I = arms.put(c, ax, u_, sc)
    kw = dict(at=c - ax * .136 - u_ * .008 + A3((.0, .014, 0)), f=ax * .90 + u_ * .36, n=ax * .36 - u_ * .90, right=True); rel = hand.blend(hand.RELAXED, hand.FIST, .85); rel = {k: v.copy() for k, v in rel.items()}; rel['curl'][0] = 18, 62, 38; shp = hand.reach(rel, 0, c + sc * u_ * .0665 - ax * .003, **kw); shp = hand.reach(shp, 4, c - sc * u_ * .0415 - ax * .006, **kw)
    P = np.concatenate([hand.pose(**kw, shape=shp, fore=FORE17, forelen=.30), I, A3(FORE17) / np.linalg.norm(FORE17)])
    ss = 3 if W < 700 else 2; w, h = W * ss, H * ss; pitch = max(6.2 * W / 1920, 2.7) * ss * .86; X, Y = grid(w, h); M, T, F = pipes(X, Y, q, pitch / w); M = M.astype(np.int16); T = np.clip(T * .5 * WALLS, .01, .985).astype(np.float32); F = F.astype(np.float32); K = np.full((h, w), -1, np.int8); Z = np.full((h, w), 1e9, np.float32); cam = burin.Cam((0, -1.25, 0), (0, 0, -.035), 84)
    KEY = (-.55, -.72, .45); put(M, T, F, K, Z, cam, 'alison', at, p, facing=FA, key=KEY, kp=.80, fp=.22, amb=.10)
    m_, t_, f_, k_, z_ = burin.trace(*held17(), w, h, cam.row(), P, np.array([burin.light(0, KEY, .66, -1), burin.light(0, (.8, -.6, .1), .22, -1)], float), 3., .10, .5 / cam.mm * 36 / w); g = (m_ >= 0) & (z_ < Z); M[g], T[g], F[g], K[g] = m_[g], np.where(m_ == 26, .97, np.clip(t_, .02, .98))[g], f_[g], -1
    return burin.down(burin.engrave(M, T, F, K, *table17(), pitch, .13, burin.LIN), ss)
