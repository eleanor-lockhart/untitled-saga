"""F10: she is alone at the screen, among the people she has killed. Its light goes over her once every 2.4 seconds; in between there are only her eyes, with the rings of the screen very small in them.
The screen stands before her, its middle lower than her chin (SCREEN); its line turns once in 2.4 seconds, and its light comes over her like a sheet that stands on the middle of the screen: from the picture's left to its right, at clock.cue_T('sweep1') + k * 2.4, as in A12 and A9."""
import crimson, old; old.use('shift/common', 'alison/common')
import math, functools, numpy as np, cv2, burin, act5, faces5, hand, beads as beads_
from numba import njit
from act5 import pose, put, rot
from ease import sm, two, keys
from clock import cue, cue_T, at as at_
V = lambda *a: np.array(a if len(a) > 1 else a[0], float)
def unit(v): v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-12)
ROUND = 2.4                                                             # seconds the line of the screen takes to go round (A12, A9 and this)
PASS = (cue_T('sweep1') - at_('F10')) % ROUND                             # when its light is on her face, in this shot's own seconds: 2.01, and 4.41
# ------------------------------------------------------------------ materials
WALLM, HSK, HNA, SLV, CUFF, DSK, DNA, CORDM = range(8)
C_ = [0, 1, 11, 12, 10]                                                 # what the light of a screen does to anything pale
MINE = {WALLM: [0, 1, 11], HSK: C_, HNA: [0, 0, 1, 12], SLV: [0, 0, 1, 11], CUFF: [0, 14, 14, 15], DSK: C_, DNA: [0, 1, 11, 12], CORDM: [0, 1, 9, 10], **beads_.RAMPS}
@functools.lru_cache(1)
def table():
    R = np.zeros((32, 8), np.int64); N = np.full(32, 2, np.int64); O = np.ones(32, np.int64)
    for m, r in MINE.items(): R[m, :] = r[-1]; R[m, :len(r)] = r; N[m] = len(r)
    R, N, O = act5.tables(R, N, O); a = act5.SLOT['alison']; b = act5.SLOT['steward']
    for k, r in {a + act5.SKIN: C_, a + act5.LIP: [0, 0, 1, 11], a + act5.BROW: [0, 0, 1], a + act5.CLOTH: [0, 1, 2, 11], a + act5.METAL: [0, 1, 11, 12], a + act5.TRIM: [0, 1, 11], a + act5.HAIR: [0, 0, 13], b + act5.PORC: [0, 1, 9, 10, 10], b + act5.LIP: [0, 1, 11, 8, 9], b + act5.BAND: [0, 0, 1, 8, 8], b + act5.SEAM: [0, 14, 15], b + act5.SKIN: [0, 1, 11, 9, 10], b + act5.HOLE: [0, 0], b + act5.MARK: [0, 0], b + act5.LASH: [0, 0]}.items(): R[k, :] = r[-1]; R[k, :len(r)] = r; N[k] = len(r)
    return R, N, O
# ------------------------------------------------------------------ the light
SCREEN = V(-.03, -.80, -.42)                                            # its middle: before her, at the height of her breast
def crossing(X, t0):
    """when the line of the screen comes past a place, seconds: t0 for what stands straight above the middle of the screen; the picture's left is first"""
    return t0 + np.degrees(np.arctan2(X[..., 0] - SCREEN[0], X[..., 2] - SCREEN[2])) / (360. / ROUND)
def side(t):
    """from where it comes, -1 the picture's left .. 1 its right: with the line while that goes over her, and then from the whole screen as it fades"""
    s = (t - PASS) % ROUND; pre = ROUND - s; return -pre / .30 if pre < .30 else min(s / .30, 1.) if s < .6 else 1. - .6 * min((s - .6) / .6, 1.)
def shine(X, t, t0, stay=1.95):
    """0 .. 1.2, how much of the screen's light is on a place at second t: a hard edge that goes over it, and then its glow, which sinks. Every round again"""
    o = np.zeros(X.shape[:-1], np.float32)
    for k in (-1, 0, 1):
        s = t - crossing(X, t0 + k * ROUND); o = np.maximum(o, np.where(s < 0, 0., .34 * np.exp(-np.maximum(s, 0) / .14) + .84 * np.clip(1 - s / stay, 0, 1) ** 1.05))
    return o
# ------------------------------------------------------------------ hands: hers, and that of somebody dead
HN = hand.N
@njit(fastmath=True, cache=True)
def _hand(x, y, z, P):
    """a hand (hand.pose), at HN: the way to the elbow 3, where the sleeve begins (m), how wide its orange cuff is (m; 0 none), then flesh(): how many bones, and for each two ends 3 + 3 and two half-widths"""
    d, m = hand.hand(x, y, z, P); d *= .92; m = 0 if m != 1 else 1; o = HN
    if d < .03 and m == 0:
        for k in range(int(P[o + 5])):
            i = o + 6 + 8 * k; ex, ey, ez = P[i + 3] - P[i], P[i + 4] - P[i + 1], P[i + 5] - P[i + 2]; wx, wy, wz = x - P[i], y - P[i + 1], z - P[i + 2]; h = min(max((wx * ex + wy * ey + wz * ez) / (ex * ex + ey * ey + ez * ez), 0.), 1.); q = math.sqrt((wx - ex * h) ** 2 + (wy - ey * h) ** 2 + (wz - ez * h) ** 2) - P[i + 6] - (P[i + 7] - P[i + 6]) * h; c = max(.004 - abs(d - q), 0.) / .004; d = min(d, q) - c * c * .001
    ax, ay, az = x - P[0], y - P[1], z - P[2]; u = ax * P[o] + ay * P[o + 1] + az * P[o + 2]; r = math.sqrt(max(ax * ax + ay * ay + az * az - u * u, 0.)); S = P[12]
    q = max(r - (.043 + .10 * max(u - P[o + 3], 0.)) * S - .0016 * math.sin(u * 130.), P[o + 3] - u) * .85
    if q < d: d = q; m = 3 if u < P[o + 3] + P[o + 4] else 2
    return d, m
@njit(fastmath=True, cache=True)
def _handph(x, y, z, nx, ny, nz, m, P):
    if m < 2: return hand.hand_phase(x, y, z, nx, ny, nz, m, P)
    o = HN; return ((x - P[0]) * P[o] + (y - P[1]) * P[o + 1] + (z - P[2]) * P[o + 2]) * 420.
def flesh(P, k=1.14):
    """a straight tube along each bone of the four fingers, as thick as its two joints are: in little light one sees only what is brightest, and with a waist between the knuckles that was a skeleton's hand"""
    o = []
    for f in range(4):
        for j in range(3): w = P[hand.O + hand.ST * f + 12 + 7 * j:][5:7] * P[12] * k; o += [*hand.where(P, f, j), *(hand.where(P, f, j + 1) if j < 2 else hand.where(P, f, 2) * .25 + hand.where(P, f, 3) * .75), w[0], w[1] * (1. if j < 2 else .94)]
    return np.array([12., *o])
def show(P, fore, L, mats, sleeve=.05, cuff=0., amb=.05, gain=1., low=.01, full=False):
    """that hand into the picture. mats: skin, nail, sleeve, cuff"""
    Q = np.concatenate([P, unit(fore), [sleeve, cuff], flesh(P) if full else [0.]]); mats = np.array(mats)
    def go(M, T, F, K, Z, cam):
        h, w = M.shape; m, t, f, k, z = burin.trace(_hand, _handph, w, h, cam.row(), Q, np.array(L, float), 3., amb, .5 / cam.mm * 36 / w); q = (m >= 0) & (z < Z); M[q] = mats[m[q]]; t = np.clip(t * gain, low, .985); t = np.where(m < 2, .46 + .36 * t, t) if full else t; T[q] = t[q]; F[q] = f[q]; K[q] = -1; Z[q] = z[q]
    return go
# ------------------------------------------------------------------ her
AT = V(-.03, 0, 0); CAM = dict(eye=(.0, -1.25, .0), look=(.046, 0, -.082), mm=75)
FACE = dict(lid=.80, browin=0., browout=.1, pitch=4, corner=0., knit=0., yaw=0., roll=0., spark=0.)       # nobody looks at her: nothing in it. Level, awake, patient
def in_world(p, q, at=AT): return V(at) + (rot(p['yaw'], p['pitch'], p['roll']) @ (V(q) - act5.PIV) + act5.PIV) @ np.array([[-1., 0, 0], [0, -1, 0], [0, 0, 1]]) / 1000
def wall(X, on, t, t0):
    """the back wall of the bridge, far behind her: upright ribs and a rail. The line goes over it before it comes to her: a thin blue edge, and next to nothing after it"""
    s = np.mod(t - crossing(X, t0), ROUND); r = np.abs((X[..., 0] + .30) % .62 - .31); T = .30 * on; T = np.where(r < .055, T * 1.55, T); T = np.where((r > .055) & (r < .068), T * .1, T); T = np.where(np.abs(X[..., 2] - .02) < .018, T * .1, T); return np.where((s > 0) & (s < .008) & (X[..., 2] - SCREEN[2] > .42 * np.abs(X[..., 0] - SCREEN[0])), .80, T)
LEVEL_ = V(-.03, -1.05, -.17); EDGE = V(.27, -1.0, -.40)                 # what she looks at while she waits; where her eyes go
def eyes(t):
    """her gaze. It rests; when the line has gone over her eyes for the second time they go after it, two frames late, in two steps as eyes do: across, and down to the edge of the screen. There they stop, and nothing moves any more"""
    s = t - cue('eyes_follow') - 2 / 24; u, v = sm(0., .09, s), sm(.10, .20, s); g = LEVEL_ + (V(.24, -1.0, -.20) - LEVEL_) * u; return tuple(g + (EDGE - V(.24, -1.0, -.20)) * v)
def rings(img, M, cam, p, t, t0, ss):
    """the screen, very small, in each of her eyes: three rings and the line that turns. On the engraved picture, before it is made small"""
    h, w = M.shape; a0 = act5.SLOT['alison']; ball = (M == a0 + act5.IRIS) | (M == a0 + act5.WHITE); fp = cam.mm / 36 * w; G = V(p['gaze']); col = burin.LIN[12]; an = math.radians((t - t0) * 360. / ROUND)
    for e in (1, -1):
        c = in_world(p, (e * act5.EYE[0], act5.EYE[1], act5.EYE[2])); r = act5.RB / 1000; g = unit(G - c); n = unit(unit(SCREEN - c) + unit(cam.eye - c)); n = unit(g * .62 + n * .38); q = c + n * r - cam.eye; d = q @ cam.f; x, y = w / 2 + fp * (q @ cam.r) / d, h / 2 - fp * (q @ cam.u) / d; k = fp / d / 1000
        b = int(9 * k); X, Y = int(x), int(y); s = (slice(max(Y - b, 0), min(Y + b + 1, h)), slice(max(X - b, 0), min(X + b + 1, w))); j, i = np.mgrid[s]; dx, dy = (i + .5 - x) / k, (j + .5 - y) / k; R = np.hypot(dx, dy); lw = max(.16, .75 * ss / k); v = np.zeros(R.shape)
        for q_, o in ((5.0, .9), (2.5, .8)): v = np.maximum(v, o * np.clip((lw - np.abs(R - q_)) * k / ss + .5, 0, 1))
        ax, ay = math.sin(an), -math.cos(an); al = dx * ax + dy * ay; v = np.maximum(v, np.clip((lw * 1.3 - np.abs(dx * ay - dy * ax)) * k / ss + .5, 0, 1) * (al > 0) * (R < 5.0) * .9 * float(1 - sm(0., .2, t - cue('eyes_follow')))); v = (v * ball[s])[..., None]; img[s] = img[s] * (1 - v) + col * v
    return img
def cord(M, T, F, K, Z, cam, to, t):
    """what it hangs on: a thread from both sides of her neck. Nothing weighs anything: it stands in the air in a loose curve"""
    h, w = M.shape; fp = cam.mm / 36 * w; px = lambda q: ((w / 2 + fp * ((q - cam.eye) @ cam.r) / ((q - cam.eye) @ cam.f)), h / 2 - fp * ((q - cam.eye) @ cam.u) / ((q - cam.eye) @ cam.f)); m = np.zeros((h, w), np.uint8); d = np.linalg.norm(to - cam.eye)
    for a, k in ((V(-.076, -.075, -.128), -1), (V(.026, -.075, -.128), 1)):
        c = (a + to) / 2 + V(.012 * k + .003 * math.sin(t + k), -.01, -.010); p = np.array([px(a * (1 - u) ** 2 + 2 * c * u * (1 - u) + to * u * u) for u in np.linspace(0, 1, 24)]); cv2.polylines(m, [np.round(p * 16).astype(np.int32)], False, 255, max(int(w / 1500), 1), cv2.LINE_AA, 4)
    q = (m > 90) & (Z > d - .03); M[q] = CORDM; T[q] = .8; F[q] = 0; K[q] = -1; Z[q] = d
# ------------------------------------------------------------------ the shot
# where the open hand lies: on her left shoulder, the wrist above its end, the fingers over the front of it. The cloth there was measured (its top from (.086, .032, -.167) to (.154, .027, -.223))
LIES = dict(at=V(.196, .046, -.128), f=unit(V(-.80, -.42, -.42)), n=unit(V(-.28, .42, -.88)), fore=unit(V(.80, .50, .30)))
TIPS = (V(.066, -.036, -.186), V(.074, -.042, -.206), V(.094, -.036, -.222), V(.118, -.024, -.232))       # first finger .. little finger, on the cloth
@functools.lru_cache(1)
def lying():
    """its shape: open, a little bent, every fingertip on the cloth"""
    s = hand.blend(hand.FLAT, hand.RELAXED, .55)
    for i, p in enumerate(TIPS): s = hand.reach(s, i, p, hold=.004, right=False, thick=1.10, at=LIES['at'], f=LIES['f'], n=LIES['n'])
    return s
FROM = unit(V(.86, .42, .14)); PUSH = V(.165, .035, .055)               # the way it comes from; how fast it goes when it has been moved, m/s
def give(t):
    """how deep it is in the cloth, m: it floats, and her shoulder stops it. Two frames in, and half of that back"""
    s = t - cue('hand_on_her'); d = 0. if s <= 0 else .008 * sm(0, .083, s) - .004 * sm(.10, .34, s); return d * (1 - sm(0., .12, t - cue('moves_it')))
def going(t): v = max(t - cue('moves_it'), 0.); return v - .10 * (1 - math.exp(-v / .10))                  # seconds it has been going at its full speed: nothing stops it
def dead(t):
    """the open hand: it comes from behind, floats against her shoulder and lies there; it is moved away, and goes on, and turns, its palm to us"""
    s = max(cue('hand_on_her') - t, 0.); g = going(t); v = sm(.03, .95, g); L = LIES; at = L['at'] + FROM * (.30 * s + .085 * s * s - give(t)) + PUSH * g
    f = L['f'] * (1 - v) + V(.18, -.05, 1) * v; n = L['n'] * (1 - v) + V(-.10, -1., .02) * v; fo = L['fore'] * (1 - v) + V(.42, .62, -.66) * v; sh = hand.blend(lying(), hand.blend(hand.FLAT, hand.RELAXED, .35), max(v, sm(0., .5, s))); return at, unit(f), unit(n), unit(fo), sh
def dents(M, T, X, t):
    """what the cloth does under it: dark where a fingertip is, and a fold standing up round it"""
    g = give(t) / .008
    if g <= 0: return
    a0 = act5.SLOT['alison']; j, i = np.nonzero(((M == a0 + act5.CLOTH) | (M == a0 + act5.WALL)) & (X[..., 0] > .02)); p = X[j, i]; o = np.zeros(len(j), np.float32)
    for k, c in enumerate(TIPS): d = np.linalg.norm(p - (c + V(.004, .008, .002)), axis=1); o += .55 * np.exp(-((d - .0195) / .0035) ** 2) - .5 * np.exp(-(d / .013) ** 4)
    d = p @ unit(V(.72, 0, .69)); o += .26 * np.maximum(np.sin(d * 420.), 0) ** 3 * np.exp(-((np.linalg.norm(p - V(.10, -.02, -.205), axis=1) - .045) / .022) ** 2); T[j, i] = np.clip(T[j, i] + o * min(g * 1.4, 1.), .01, .985)
def finger(t):
    """hers: it comes up from below, the back of the forefinger to that hand, takes it off her shoulder a hand's breadth to the side, and is gone. She does not look"""
    b = cue('moves_it'); u = sm(b - .42, b - .01, t); g = min(going(t), .42); w = sm(b + .34, b + .95, t); at = V(.052, -.13, -.515) * (1 - u) + V(.040, -.098, -.332) * u + PUSH * V(1, 1, .5) * g + V(.01, -.02, -.24) * w; k = g / .42
    return at, unit(V(-.06 + .42 * k, .10, 1)), unit(V(-.80, .60, .10 - .3 * k)), unit(V(.34, .24, -1))
def F10(t, W, H):
    """the light goes over her, and there is a hand on her shoulder. She moves it away as one moves a branch. The light goes over her once more, and this time her eyes go after it"""
    q = two(t); g = t; t0 = PASS; ss = 3 if W < 700 else 2; w, h = W * ss, H * ss; pitch = max(6.2 * W / 1920, 2.7) * ss; cam = burin.Cam(**CAM); p = pose(**{**FACE, 'gaze': eyes(g), 'time': 40 + q, 'loose': 1.})
    M = np.zeros((h, w), np.int16); T = np.full((h, w), .5, np.float32); K = np.full((h, w), -1, np.int8); Z = np.full((h, w), 1e9, np.float32); y, x = np.mgrid[:h, :w].astype(np.float32); F = y / pitch; F = F.astype(np.float32)
    sd = side(t); KEY = (.58 * sd, -.60, -.66)
    f_ = act5.face('alison'); bu = f_.w['coat']['buckle']; bare = lambda k: (f_.w['coat'].__setitem__('buckle', k), f_.cache.pop('coat0', None), f_.cache.pop('coat1', None)); bare(0)      # without the buckle of her collar: his piece hangs there now
    try: put(M, T, F, K, Z, cam, 'alison', AT, p, key=KEY, kp=1.0, fill=(-.2 * sd, -1., -.15), fp=.20, amb=.05)
    finally: bare(bu)
    pc = V(-.022, -.122, -.182 + .003 * math.sin(q * 1.3)); an = .10 + .10 * math.sin(q * .9 + 1); faces5.shard(M, T, F, K, Z, cam, 'smile', pc, (math.cos(an), .18 * math.sin(q * .7), math.sin(an)), (-math.sin(an), .05, math.cos(an)), key=(.3 * sd, -.8, -.4), kp=.95, amb=.10)
    cord(M, T, F, K, Z, cam, pc + V(.008, 0, .036), q)
    L = [burin.light(0, (-.30, -1., -.42), .78, -1), burin.light(0, KEY, .30, -1)]; at, f, n, fo, sh = dead(g); X = cam.eye + burin.rays(cam, w, h) * np.where(Z < 1e8, Z, 2.6)[..., None]; dents(M, T, X, g)
    show(hand.pose(at, f, n, sh, right=False, fore=fo, forelen=.2, thick=1.10), fo, L, (DSK, DNA, SLV, CUFF), sleeve=.046, cuff=.055, amb=.16, gain=1.2, low=.27, full=g < PASS - .15)(M, T, F, K, Z, cam)
    b = cue('moves_it')
    if b - .45 < g < b + 1.: at, f, n, fo = finger(g); show(hand.pose(at, f, n, hand.blend(hand.POINT, hand.RELAXED, .30), right=False, fore=fo, forelen=.2), fo, [burin.light(0, (-.42, -1., .10), .95, -1), burin.light(0, (.8, -.5, -.3), .18, -1)], (HSK, HNA, SLV, SLV), sleeve=.055, gain=1.7)(M, T, F, K, Z, cam)
    beads_.into(M, T, F, K, Z, cam, _air()(20 + q * .6), key=KEY)
    Ti = T.copy(); e = burin.rays(cam, w, h); X = cam.eye + e * np.where(Z < 1e8, Z, 2.6)[..., None]; on = shine(X, g, t0); back = Z > 1e8; T = np.where(back, wall(X, on, g, t0), T * np.minimum(on, 1.15)); a0 = act5.SLOT['alison']; ball = (M == a0 + act5.WHITE) | (M == a0 + act5.IRIS)
    if ball.any():                                                      # the eyes are never quite without light: they are turned to the screen
        Tw = np.where(M == a0 + act5.WHITE, (3.6 + 1.0 * np.minimum(on, 1.)) / 5., .0); T = np.where(M == a0 + act5.WHITE, Tw, np.where((M == a0 + act5.IRIS) & (Ti > .1), np.maximum(T, .30), T))
    im = burin.engrave(M, np.clip(T, .003, .985).astype(np.float32), F, K, *table(), pitch, .10, burin.LIN); return burin.down(rings(im, M, cam, p, g, t0, ss), ss)
F10.on = 1                                                              # light goes on ones; she and her hair on twos
@functools.lru_cache(1)
def _air(): return beads_.hang(seed=9, at=(.05, .35, -.02), size=(.6, .35, .34), n=26, small=.0016, big=.010, pairs=2)
