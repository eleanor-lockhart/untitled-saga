"""B1, B2, F6, F8: the warship from inside; the admiral; the captain of the freighter with a lie in the palm of a hand."""
import crimson, old; old.use('shift/host', 'shift/common', 'alison/common')
import math, numpy as np, burin, hand
from ease import sm, two, keys, blink
from clock import cue, LEN
import nave5 as NV

# ================================================================== B1: the nave
def B1(t, W, H):
    """a church of steel. They sit with their heads bent; then every one of them is turned to her, by the same angle, in the same instant"""
    a = cue('heads_turn'); q = two(t); u = sm(a, a + .34, q); y = -1.6 + 1.9 * (t / LEN['B1'])
    S = NV.picture(W, H, eye=(0, y, .70), turn=-78 * u, nod=-34 * (1 - u), glow=1.35 - .95 * u); return NV.finish(S, W)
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
    if over: im = over(im, M)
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
def F8(t, W, H):
    """she has the answer. The chin goes down and the shadow comes down, over brow, eyes, cheekbones. The mouth does not move"""
    t = two(t); a = cue('eyes_covered'); u = sm(a - 1.7, a + 1.1, t); v = act_(t, base=dict(gaze=(0., -1.25, -.10), lid=.90)); v['pitch'] = 9.5 - 23.5 * u; v['spark'] = sm(-4., 2., v['pitch'])
    return frame(W, H, sunwall, she(v, fp=.10), burin.Cam(**ACAM))
F8.on = 2

# ================================================================== F6: the captain, and what lies in the palm of a hand
import arms, lie5, cv2, puffer
from numba import njit
WALL6, SCR, LAMP6, MET, HNG = 8, 9, 10, 11, 12; INH = 14; SLV = 27
def table6():
    R, N, O = RAMP.copy(), NR.copy(), OWN.copy()
    for m, r in {HSK: [0, 1, 2, 14, 15], HNA: [0, 1, 2, 14, 15], WALL6: [0, 1, 2, 3], SCR: [1, 11, 12], LAMP6: [2, 14, 15], MET: [0, 1, 8, 9, 10], HNG: [0, 1, 2], SLV: [0, 0, 1, 2, 3], **{INH + m: r for m, r in arms.RAMPS.items()}, INH + arms.SHELL: [2, 9, 10, 10], INH + arms.HOLE: [0, 0, 1, 2, 8]}.items(): R[m] = 0; R[m, :len(r)] = r; N[m] = len(r)
    R, N, O = act5.tables(R, N, O)
    for m, r in admiral5.LAMPLIT.items(): k = act5.SLOT['captain'] + m; R[k, :len(r)] = r; N[k] = len(r)
    return R, N, O
TAB6 = table6(); HN = hand.N
@njit(fastmath=True)
def _held(x, y, z, P):
    """a hand (P: hand.pose); at HN: the way to the elbow 3, how many rings, sleeve from (m), then arms.put 13 for the inhaler"""
    d, m = hand.hand(x, y, z, P); d *= .92; m = HSK if m != 1 else HNA; o = HN; ax, ay, az = x - P[0], y - P[1], z - P[2]; u = ax * P[o] + ay * P[o + 1] + az * P[o + 2]; r = math.sqrt(max(ax * ax + ay * ay + az * az - u * u, 0.)); S = P[12]
    g = .0128 * S; k = min(max(math.floor((u - .004 * S) / g + .5), 0.), P[o + 3] - 1); q = math.hypot(r - (.0335 + .0009 * k) * S, u - .004 * S - k * g) - .0062 * S
    if q < d: d = q; m = MET
    q = max(r - (.048 + .10 * max(u - P[o + 4], 0.)) * S - .0016 * math.sin(u * 130.), P[o + 4] - u) * .85
    if q < d: d = q; m = SLV
    X, Y, Z = arms.loc(x, y, z, P, o + 5); k = P[o + 17]; q = math.sqrt(X * X + Y * Y + (Z - .01) ** 2) - .085
    if q * k > .02: q = q * k; mm = 0
    else: q, mm = puffer.inhaler(X, Y, Z); q *= k * .8
    if q < d: d = q; m = INH + mm
    return d, m
@njit(fastmath=True)
def _heldph(x, y, z, nx, ny, nz, m, P):
    o = HN; u = (x - P[0]) * P[o] + (y - P[1]) * P[o + 1] + (z - P[2]) * P[o + 2]
    if m == MET:                                                        # strokes across each ring, as on the throat
        ax, ay, az = x - P[0], y - P[1], z - P[2]; g = math.hypot(P[o], P[o + 1]) + 1e-9; a = (ax * P[o + 1] - ay * P[o]) / g; b = az * g - (ax * P[o] + ay * P[o + 1]) / g * P[o + 2]; return math.atan2(a, b) * 15.
    if m == SLV: return u * 320.
    if m == HSK or m == HNA: return hand.hand_phase(x, y, z, nx, ny, nz, 0 if m == HSK else 1, P)
    X, Y, Z = arms.loc(x, y, z, P, o + 5); return (Z + .25 * X) * 420.
def unit(v): v = np.asarray(v, float); return v / np.linalg.norm(v)
C6 = dict(eye=(0, -1.15, -.085), look=(0, 0, -.092), mm=61.5); AT6 = np.array((.103, 0, 0)); KEY6 = (-.45, -.70, .55)
def cabin(x, y, pw):
    """the dark end of the bridge, behind the captain: ribs, a door with a lamp over it, a few screens"""
    m = np.full(x.shape, WALL6, np.int16); T = .13 - .16 * np.abs(x - .16) + .06 * y; f = y / pw
    q = np.abs((x + .03) % .26 - .13) < .020; T = np.where(q, T + .13, T); f = np.where(q, x / pw, f); q = np.abs((x + .03) % .26 - .13 - .024) < .005; T = np.where(q, .02, T)
    T = np.where(np.abs(y - .205) < .012, .24, T); T = np.where(np.abs(y - .186) < .006, .02, T)
    return m, T, f
PLAY6 = (.62, 1.25); UV6 = (-.0045, .0035, .0425)                      # lie5.play again: from which second of its own and how fast; where it lies on the palm, and how large (m). She fires at .38 s; when the eyes go down, only she is left standing there
FALLS = (.10, 1.16); RY6 = .84                                       # (before: the ring alone, and somebody who fell through it twice)
def somebody(f, a, at, w, k=1.):
    """the figure of lie5.truth, the same outline: f 0 she stands .. 1 folded at the hips, hands and feet left behind; a: turned (radians); w: how her limbs swing"""
    from lie5 import ring, turn, BOX
    P = lambda p: turn(np.asarray(p, float) * k, a, to=at); m = lambda p, q: np.asarray(p, float) * (1 - f) + np.asarray(q, float) * f; L = []; add = lambda p: L.append((p * .5, 1, 0, 1))
    for p, q, wd in (([(.02, -.10), (.05, -.36), (.03, -.62)], [(-.04, -.12), (.26, -.20), (.50, -.10 + w)], .058), ([(-.04, -.10), (-.08, -.36), (-.08, -.62)], [(-.05, -.14), (.20, -.33), (.45, -.36 - w)], .058), ([(.06, .18), (.17, .02), (.20, -.14)], [(.05, .15), (.28, .17), (.50, .27 + w)], .040), ([(-.06, .18), (-.17, .02), (-.19, -.14)], [(.03, .13), (.27, .04), (.52, .06 - w)], .040)):
        z = P(m(p, q)); d = np.gradient(z, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); n = np.stack([-d[:, 1], d[:, 0]], 1) * wd * k * np.array([1.1, .9, .6])[:, None]; add(np.vstack([z + n, (z - n)[::-1]])); add(ring(*z[-1], wd * k * .9, n=12)); add(ring(*z[1], wd * k * .95, n=12))
    add(P(m([(-.10, .22), (.10, .22), (.08, -.14), (-.08, -.14)], [(.02, .25), (.13, .10), (-.03, -.20), (-.15, -.10)]))); h = m((0, .32), (.12, .29)); add(P(ring(h[0], h[1], .095, .11, 20))); hc = m((-.01, .40), (.24, .42))
    for i in range(11): q = 2 * math.pi * i / 11 + w; add(P(ring(hc[0] + .17 * math.cos(q) * (1 + .15 * f), hc[1] + .15 * math.sin(q), .085 * (1 + .22 * math.sin(i * 2.4)), n=16)))
    add(P(ring(hc[0], hc[1], .20, .16)))
    for i, q in enumerate((20, 75, 130, 175)): q = math.radians(q); add(P(turn(BOX * (.024, .036), i, to=(hc[0] + .31 * math.cos(q), hc[1] + .27 * math.sin(q)))))
    return L
def gone(t):
    """a round door, seen in the palm: it stands still. Somebody stands in it, and goes out of it backwards, hips first, the limbs and the hair left behind. Then again"""
    from lie5 import ring
    L = [(ring(0, 0, RY6 * 1.21 * .5, RY6 * 1.21 * .5, 72), 1, 0, 1), (ring(0, 0, RY6 * .5, RY6 * .5, 72), 1, 10, 1)]
    for k in range(12): q = math.radians(30 * k + 11); L.append((ring(RY6 * 1.105 * .5 * math.cos(q), RY6 * 1.105 * .5 * math.sin(q), .014, n=10), 1, 10, 1))
    for a in FALLS:
        s = t - a
        if 0 <= s < 1.06: g = sm(.16, .52, s); d = max(s - .20, 0.); L += somebody(g, 1.42 * sm(.16, .62, s) + .25 * d, (.10 * g, .06 - 2.35 * d ** 1.75), .07 * math.sin(s * 15) * g)
    return L
YOU = dict(browin=-5.8, browout=-2.4, knit=3.8, lid=.57, pitch=-3.6)      # somebody fair, who has been lied to
RIDGE = [(4.5, 10.5), (10, 13.5), (20, 16.8), (32, 18.2), (43, 17)]      # the ridge of a brow, front view, mm from the middle and over the pupils
def spots(who, at, p, L, cam, w, h):
    """where points of a face (front view, mm) lie in the picture, as act5.put has just drawn it with the same who, at, p"""
    s = act5.face(who); L = np.asarray(L, float); ph, v = act5.inv(L[:, 0], L[:, 1]); i = np.interp(ph, act5.GP, np.arange(len(act5.GP))).astype(np.float32); j = np.interp(-v, -act5.GV, np.arange(len(act5.GV))).astype(np.float32); X = cv2.remap(np.asarray(s.S, np.float32), i[None], j[None], cv2.INTER_LINEAR)[0]
    e = np.asarray(at, float) + ((X - act5.PIV) @ act5.rot(p['yaw'], p['pitch'], p['roll']).T + act5.PIV) @ np.array([[-1., 0, 0], [0, -1, 0], [0, 0, 1]]) / 1000 - cam.eye; d = e @ cam.f; fp = cam.mm / 36 * w; return np.stack([w / 2 + fp * (e @ cam.r) / d, h / 2 - fp * (e @ cam.u) / d], -1)
def dusk(u, at, p):
    """the lit palm was the light on this face. The fist closes on it, and it leaves: the rings, the chin, the mouth, the cheeks, the forehead. u 0 .. 1. Left over: a thin edge along the ridge of the brow, and the whites of two eyes"""
    def go(M, T, F, K, Z, cam):
        if u <= 0: return
        h, w = M.shape; b = act5.SLOT['captain']; y = spots('captain', at, p, [(0, 18), (0, -100)], cam, w, h)[:, 1]; v = 18 - 118 * (np.arange(h) + .5 - y[0]) / (y[1] - y[0]); out = (1 - act5.ss(-30, 30, v - np.interp(u, (0, .12, 1), (-310, -150, 165))))[:, None].astype(np.float32)
        q = (M >= b) & (M < b + act5.NM) & (M != b + act5.WHITE) & (M != b + act5.IRIS); T[:] = np.where(q, T * (1 - out) + (.10 + .24 * T) * out, T)
        for e, k in ((1, 1.15), (-1, .6)):
            c = spots('captain', at, p, [(e * x, z) for x, z in RIDGE], cam, w, h); n = np.linspace(0, len(c) - 1, 40); c = np.stack([np.polyval(np.polyfit(np.arange(len(c)), c[:, i], 3), n) for i in (0, 1)], -1); th = w / 420 * k * np.sin(np.pi * np.linspace(.10, .97, 40)) ** .8
            m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [np.round(np.vstack([c - np.stack([0 * th, th], -1), (c + np.stack([0 * th, th * .4], -1))[::-1]]) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4); m = m > 127; m &= (M == b + act5.SKIN) | (M == b + act5.BROW); T[m] = np.maximum(T, .76 * out)[m]
    return go
def F6(t, W, H):
    """long face, old and fair. In the palm lies the shadow of F5, seen from the other side: she fires, somebody goes out through a round door, and she stands there. The eyes go down to it and up again. Then the brow comes down: you. The hand shuts, and with the palm the light goes out of the face"""
    a, b = cue('reads'), cue('knows'); q = two(t); g = b + .52; shut = sm(g, g + .42, q); HER = (.10, -1.6, -.02)
    f = unit((.74, -.58, -.31)); n = unit((-.02, -.72, .69)); n = unit(n - f * (n @ f)); S = 1.12; c0 = np.array((-.106, -.530, -.124)); w = c0 - S * (f * .048 + n * .014); th = np.cross(f, n); fore = unit((-.62, .60, -.50))
    shp = hand.blend(hand.blend(hand.FLAT, hand.RELAXED, .42), hand.bar(.0165), shut); P = hand.pose(w, f, n, shp, right=True, fore=fore, forelen=.30, scale=S)
    to = lambda a, b: (np.asarray(a, float) * (1 - shut) + np.asarray(b, float) * shut) @ np.stack([f, n, th]); I = arms.put(w + S * to((.146, .034, 0), (.086, .028, .036)), to((0, 1, 0), (.4, .9, 0)), to((1, 0, 0), (0, 0, -1)), 1.)      # it lies on its back, the can toward the fingertips, the open mouth up and toward us; the hand shuts and rolls it across the palm, and the mouth is left looking out beside the thumb
    P = np.concatenate([P, fore, [14, .20], I]); L = np.array([burin.light(0, (-.36, -.80, .48), .96, -1), burin.light(0, (.5, -.8, -.2), .26, -1)], float); lp = unit((-.10, -.98, .12)); up6 = c0 - th * S * .006
    v = act_(q, (a, dict(gaze=(-.16, -.62, -.40), lid=.74)), (b - .19, dict(gaze=HER, lid=.92), 1.), base=dict(gaze=HER, lid=.97, browin=.4, pitch=1.5)); you = sm(b, b + .17, q); dark = sm(g, g + .42, q)
    for n_, x in YOU.items(): y = v.get(n_, act5.REST[n_]); v[n_] = y + (x - y) * you
    def held(M, T, F, K, Z, cam):
        h, w_ = M.shape; m, t_, f_, k, z = burin.trace(_held, _heldph, w_, h, cam.row(), P, L, 3., .08, .5 / cam.mm * 36 / w_); s = (m == HSK) | (m == HNA) | (m == MET); j, i = np.where(s); bx = (slice(j.min(), j.max() + 1), slice(i.min(), i.max() + 1)); X = cam.eye + burin.rays(cam, w_, h)[bx] * np.where(s, z, 0.)[bx][..., None] - c0
        Y = X + c0 - up6; Y = Y - lp * (Y[..., 1:2] / lp[1]); Y = np.where(s[bx][..., None], Y, 9.); near = 1 - np.clip((X @ n - .012) / .010, 0, 1); near = np.where(s[bx], near, 0.); on6 = np.where(s[bx], 1 - np.clip((X @ n - .021) / .007, 0, 1), 0.); B = lie5.at(lie5.play(PLAY6[0] + PLAY6[1] * t, mirror=True), (Y[..., 0] - UV6[0]) / UV6[2], (Y[..., 2] - UV6[1]) / UV6[2]); d = B[0]; lit = near * np.clip((1. - np.hypot((Y[..., 0] - UV6[0]) / .060, (Y[..., 2] - UV6[1]) / .046)) / .24, 0, 1) * (m[bx] != MET)      # the palm is one clear page round the picture
        t_[bx] = np.where(s[bx], np.maximum(t_[bx], .752 * lit) * (1 - .97 * d * on6), t_[bx]); mb, tb = m[bx], t_[bx]; page = np.isin(mb, (HSK, HNA))
        for j, mat, tone in ((13, INH + arms.BAND, .97), (9, MET, .75), (12, SCR, .97)): j = page & (B[j] * on6 > .5); mb[j] = mat; tb[j] = tone
        if dark > 0:                                                        # the palm goes first, inside the fist
            in_ = np.zeros(m.shape, np.float32); in_[bx] = near * (m[bx] != MET); t_ = t_ * (1 - dark * np.where((m == HSK) | (m == HNA), .36 + .58 * in_, np.where(m == INH + arms.BAND, .1, .72)))
        g_ = (m >= 0) & (z < Z); M[g_] = m[g_]; T[g_] = np.clip(t_, .01, .985)[g_]; F[g_] = f_[g_]; K[g_] = -1; Z[g_] = z[g_]
    p6 = pose(**v); return frame(W, H, cabin, [dict(who='captain', at=AT6, p=p6, **admiral5.FAIR), admiral5.upper_lip('captain', AT6, p6, mid=.51, corner=.44, low=.44), admiral5.upper_lip('captain', AT6, p6, mid=.50, corner=.47, side=admiral5.GROOVE, lips=.5, low=.47), dusk(dark, AT6, p6), held], burin.Cam(**C6), tab=TAB6)
F6.on = 2
