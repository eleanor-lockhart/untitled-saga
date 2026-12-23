"""Two more of the crew: the porcelain man ('steward') and the young one ('apprentice'), on the net of act5.py.

    import crimson, act5, faces5                                   # importing faces5 makes both known to act5
    RAMP, NR, OWN = act5.tables(MY_RAMP, MY_NR, MY_OWN)            # 160 rows; theirs begin at act5.SLOT['steward'] = 64 and act5.SLOT['apprentice'] = 88 (24 each). Move them if your table needs those rows, before you call tables()
    act5.put(M, T, F, K, Z, cam, 'steward', at=(x, y, z), p=faces5.rest('steward', gaze=(...)), facing=(0, -1, 0), key=(-.5, -.7, .4), kp=.85, coat=False)
at is between the eyes, in metres; coat=False: head and neck only (put them on a body); everything else as in act.put.

STEWARD. x < 0 is HIS LEFT, the picture's right when he faces us: that half is porcelain and never moves, whatever the pose says. The pose acts on the living half only.
    pose(broken=b)       b 0 whole; 0 .. .25 cracks of light run along the seams; .25 .. 1 the seven pieces come away, turning. Behind them it is black
    pose(shards=[...])   or say it yourself: seven times (offset (x, y, z) mm in the head's axes, turned (x, y, z) degrees); None: as broken says
    pieces(b)            where they are at b: a list of seven dict(name, c = its middle at home, mm, head's axes; off, turn, R). NAMES[5] is 'smile', the one with half the mouth on it
    shard(M, T, F, K, Z, cam, k, at, right, up, ...)   piece k alone in your scene: its middle at `at` (metres), its own right and up in the world, seen from its glazed side when right x up looks at us
APPRENTICE. A round open face, freckles, dark hair cut like Alison's by somebody who had no mirror, one lock dyed red. Hair floats (fall=0) or hangs (fall=1) like hers."""
import numpy as np, math, cv2, crimson, burin, act5
from act5 import *
from act5 import _edge
# ================================================================== the porcelain man
NAMES = ('forehead', 'eye', 'temple', 'cheek', 'side', 'smile', 'jaw')
FIXED = dict(corner=.62, cheek=.55, lid=0., lidlow=7.5, browin=1.2, browout=2.6, stretch=1.)                         # what the white half says, always
MID = [(0, 72), (-.6, 50), (.8, 37), (-1.6, 24), (-3.6, 12), (-8.5, 0), (-13, -13), (-18, -26), (-20.5, -38), (-14.5, -47), (-6, -55), (-2.2, -62), (-1.4, -70), (-3, -80), (-.6, -93), (-1.4, -106), (0, -119)]
S1 = [(.8, 37), (-16, 42), (-33, 37), (-60, 43), (-86, 40)]; S2 = [(-13, -13), (-26, -20.5), (-44, -17), (-62, -6), (-95, -4)]; S3 = [(-20.5, -38), (-34, -39.5), (-51, -33), (-72, -44), (-91, -39)]
D1 = [(-60, 43), (-65, 20), (-62, -6)]; D2 = [(-44, -17), (-48.5, -26), (-51, -33)]; D3 = [(-51, -33), (-47, -58), (-50, -84), (-43, -114)]
TOP = [(0, 72), (-40, 74), (-74, 60)]; OUT1 = [(-74, 60), (-86, 40)]; OUT2 = [(-86, 40), (-94, 18), (-95, -4)]; OUT3 = [(-95, -4), (-94, -22), (-91, -39)]; OUT4 = [(-91, -39), (-88, -66), (-72, -96), (-43, -114)]; OUT5 = [(-43, -114), (-20, -119), (0, -119)]
def _cut(L, a, b):
    """the stretch of a line between two of its own points"""
    i, j = L.index(a), L.index(b); return L[i:j + 1] if i <= j else L[j:i + 1][::-1]
def _join(*P):
    o = [];
    for p in P: o += p[1:] if o else p
    return o[:-1]
OUTLINE = [_join(_cut(MID, (.8, 37), (0, 72)), TOP, OUT1, S1[::-1]), _join(S1[:4], D1, _cut(S2, (-62, -6), (-13, -13)), _cut(MID, (-13, -13), (.8, 37))), _join(_cut(S1, (-60, 43), (-86, 40)), OUT2, _cut(S2, (-95, -4), (-62, -6)), D1[::-1]),
           _join(_cut(S2, (-13, -13), (-44, -17)), D2, _cut(S3, (-51, -33), (-20.5, -38)), _cut(MID, (-20.5, -38), (-13, -13))), _join(_cut(S2, (-44, -17), (-95, -4)), OUT3, _cut(S3, (-91, -39), (-51, -33)), D2[::-1]),
           _join(_cut(S3, (-20.5, -38), (-51, -33)), D3, OUT5, _cut(MID, (0, -119), (-20.5, -38))), _join(_cut(S3, (-51, -33), (-91, -39)), OUT4, D3[::-1])]
def _dense(L, n, close=False, seed=0, jag=.42):
    """a line through those points, a little uneven, as a break is"""
    P = A_(L + ([L[0]] if close else []), float); d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; q = np.linspace(0, d[-1], n); u, v = np.interp(q, d, P[:, 0]), np.interp(q, d, P[:, 1]); return np.stack([u + jag * (1.5 * np.sin(v * .27 + u * .11 + 1) + .7 * np.sin(v * .71 - u * .3)), v + jag * (1.5 * np.sin(u * .23 - v * .13) + .7 * np.sin(u * .77 + v * .2))], -1)
def _at(A, u, v):
    """a field of the net (rows GV, columns GP) at places u, v"""
    x = np.interp(np.asarray(u) / U, GP, np.arange(len(GP))).astype(np.float32); y = np.interp(-np.asarray(v), -GV, np.arange(len(GV))).astype(np.float32); s = x.shape; A = np.asarray(A, np.float32); return cv2.remap(A, x.reshape(s[0], -1), y.reshape(s[0], -1), cv2.INTER_LINEAR).reshape(s + A.shape[2:])
def seam_u(v): return np.interp(-v, -A_([p[1] for p in MID], float), [p[0] for p in MID])
class Mended(Face):
    def build(s, p):
        if 'home' not in s.cache:
            s.cache['home'] = 1; a = super().build(pose(**FIXED)); s.cache['home'] = a; r = -a[1] * 2.6; s.inner = a[0] + r; k = np.clip((GPHI * U - seam_u(GVV)) / 2.2 + .2, 0, 1) * 1.; k = np.where(GVV < -118, 1, k); s.live = (k * k * (3 - 2 * k))[..., None]; s.veil = np.where(GVV < -118, 1., np.clip((GPHI * U - seam_u(GVV)) / 1.2 + .9, 0.0, 1)); s.mesh = shards(a)
        if p.get('raw'): return super().build(p)
        S, nr, cv_, line, gz = super().build(p); S = S * s.live + s.inner * (1 - s.live); return S, nr, cv_, line, gz
    def draw(s, *a, **k):
        """one dark cell of the net was left beside the end of his white mouth, in every close-up: what is dark (18) and has nothing but glaze (16) round it is glazed over"""
        o = super().draw(*a, **k); m, t, f, q = o[:4]; n, lab, st, _ = cv2.connectedComponentsWithStats((m == 18).astype(np.uint8), connectivity=8)
        for i in (*range(1, n), *range(1, n)):                           # twice: of two such cells side by side the first is only alone when the second is gone (F9, frame 124)
            x, y, w, h, _a = st[i]; z = slice(max(y - 2, 0), y + h + 2), slice(max(x - 2, 0), x + w + 2); d = lab[z] == i; r = ~d
            if not r.any() or not (m[z][r] == 16).all(): continue
            for A in (t, f):                                             # row by row from the glaze on its left to the glaze on its right, so that the ruled lines run on
                V = A[z]; V[d] = np.nan
                for j_ in np.where(np.isnan(V).any(1))[0]: b = np.isnan(V[j_]); j = np.arange(V.shape[1]); V[j_, b] = np.interp(j[b], j[~b], V[j_, ~b])
            q[z][d] = q[z][r][0]; m[z][d] = 16
        return o
LIFT, THICK = 1.3, 2.6
def shards(a):
    """the seven, at home: for each its middle, and sheets (glazed side, back, broken edge)"""
    S, N_, cav = a[0], cv2.GaussianBlur(a[1].astype(np.float32), (0, 0), 2.5), a[2]; N_ = N_ / np.linalg.norm(N_, axis=-1, keepdims=True); o = []
    for L in OUTLINE:
        b = _dense(L, 200, True); c = b[:-1].mean(0); r = np.linspace(0, 1, 46)[:, None]; r = 1 - (1 - r) ** 1.25; q = c + r[..., None] * (b[None] - c); u, v = q[..., 0], q[..., 1]; X = _at(S, u, v); n = _at(N_, u, v); n /= np.linalg.norm(n, axis=-1, keepdims=True); X = X + n * LIFT; t = np.clip(1 - .25 * np.clip(_at(cav, u, v), -.1, 1.4), .35, 1.05); f = np.zeros((X.shape[0] - 1, X.shape[1] - 1), np.bool_); e = X[-1]; en = n[-1]; i = np.linspace(0, 1, 3)[:, None, None]; out = np.cross(np.gradient(e, axis=0), en); out /= np.linalg.norm(out, axis=-1, keepdims=True) + 1e-9
        rim = e[None] - en[None] * THICK * i; o.append(dict(c=X[:-1, :].reshape(-1, 3).mean(0), n=n[0, 0], S=[(X, n, t, u, v, f, 20), (X - n * THICK, -n, t * .55, u, np.ones_like(u), f, 100 + EXTRA), (rim, np.broadcast_to(out, rim.shape).copy(), np.ones(rim.shape[:2]), np.zeros(rim.shape[:2]), np.ones(rim.shape[:2]), np.zeros((2, 199), np.bool_), 100 + SEAM)]))
    return o
FLY = [((14, 70, 92), (34, -14, 12)), ((-62, 100, 46), (-24, 34, -26)), ((-150, 34, 66), (18, 62, 40)), ((-26, 165, -4), (40, 18, -46)), ((-158, 50, -14), (-26, 58, -48)), ((-30, 128, -62), (-10, 16, 15)), ((-104, 62, -104), (34, 40, 52))]   # how far each has gone at broken = 1 (mm, head's axes) and how far it has turned (degrees)
LATE = (.30, .12, .22, 0., .16, .34, .26)                            # the cheek goes first, the smile last
def rot3(t):
    a, b, c = np.radians(t); x = A_([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]); z = A_([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1]]); y = A_([[math.cos(c), 0, math.sin(c)], [0, 1, 0], [-math.sin(c), 0, math.cos(c)]]); return z @ x @ y
def pieces(b=0., given=None):
    f = face('steward'); f.build(pose()) if 'home' not in f.cache else 0; o = []
    for k, m in enumerate(f.mesh):
        if given is not None: d, t = given[k]
        else: u = max((b - .25) / .75 - LATE[k] * .5, 0.) / (1 - LATE[k] * .5); d, t = A_(FLY[k][0], float) * u ** .85, A_(FLY[k][1], float) * u
        o.append(dict(name=NAMES[k], c=m['c'], off=A_(d, float), turn=A_(t, float), R=rot3(t)))
    return o
def ribbon(L, w, S, N_, n=160, lift=LIFT + .35, upto=1., mat=SEAM):
    """a seam: a line of the net as a strip w mm wide, thick and thin"""
    b = _dense(L, n)[:max(int(n * upto), 2)]; k = np.linspace(0, 1, n)[:len(b)]; d = np.gradient(b, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9; h = w * (.62 + .30 * np.sin(k * 23 + b[:, 0]) + .22 * np.sin(k * 61 + 2)) * np.clip(np.minimum(k, 1 - k) * 14 + .45, 0, 1); e = np.linspace(-1, 1, 3)
    q = b[:, None] + (np.stack([-d[:, 1], d[:, 0]], -1) * h[:, None])[:, None] * e[None, :, None]; u, v = q[..., 0], q[..., 1]; n_ = _at(N_, u, v); return (_at(S, u, v) + n_ * (lift + .25 * (1 - np.abs(e)))[None, :, None], n_, np.ones(u.shape), np.zeros(u.shape), np.ones(u.shape), np.zeros((len(b) - 1, 2), np.bool_), 100 + mat)
def mended(s, p):
    b = float(p['broken']); h = s.cache['home']; whole = p['shards'] is None and b <= .25; o = []
    for q, m in zip(pieces(b, p['shards']), s.mesh):
        mv = lambda X: (X - q['c']) @ q['R'].T + q['c'] + q['off']; o += [((mv(t[0]), t[1] @ q['R'].T) + tuple(t[2:])) if not whole else t for t in m['S'][:1 if whole else 3]]
    if whole:
        g_ = b * 4; o += [ribbon(MID, .95 + .5 * g_, h[0], h[1], 260), ribbon(S1, .62, h[0], h[1]), ribbon(S2[:4] + D1[::-1][1:2], .62, h[0], h[1]), ribbon(S3[:3] + D3[1:], .66, h[0], h[1])]
        if g_ > 0: o += [ribbon(L, .5 + .6 * g_, h[0], h[1], upto=g_) for L in (S1, S2, S3, D1, D2, D3)]
    a = lambda u, v: (v - (57 - np.clip(np.abs(u) - 30, 0, 26) * .62 + 9 * np.exp(-((np.abs(u) - 40) / 9) ** 2) - np.clip(np.abs(u) - 60, 0, 22) * 1.35 + .5 * np.sin(u * .9) + .4 * np.sin(u * 2.3))) - np.where((np.abs(u) > 84) & (v < 34), 99 * (np.abs(u) < 118) * (v < 26), 0)
    crop = lambda u, v: np.where(np.abs(u) > 118, v + 62 - .12 * (np.abs(u) - 118), a(u, v))
    o += [patch(s, crop, HAIR, 3.2, .85, lambda u, v: u * 1.6 + 6 * np.sin(v * .05))] + ears(.85)
    l = lambda z, r, k: (z, z + 9, 47 + r, 33 + r, -66 - r); o.append(lathe([l(-126 - 15 * t, 3.2 * math.sin(math.pi * min(t * 1.05 + .06, 1)), 0) for t in np.linspace(0, 1, 9)], CAP, yc=-14, rule=1)); return o
STEWARD = person(dict(name='steward', cls=Mended, blind=(0,), epaulettes=0, coat=None, key=(.5, .75, .4), mm=140, look=0, smooth=.60, lower=.045, jaw=.0, cheekw=-.03, forehead=1.5, run=0., smear=.22,
 move=[((40, -46, 13, 16), (0, -4.2, 0)), ((45, -20, 13, 10), (.6, 1.8, 0)), ((0, -30, 10, 18), (.8, 2.6, -1.)), ((0, -100, 15, 13), (.6, 2.2, -1.)), ((47, -74, 14, 16), (-.8, 0, -1)), ((0, -67, 26, 10), (1.2, -1.2, 0)), ((32, 22, 26, 10), (0, 2.0, -1.2))],
 points=dict(b0=(1, 0, -1.6), b1=(0, 0, -1.8), b2=(0, 0, -1.6), b3=(0, 0, -1.4), b4=(0, 0, -.6)),
 folds=[([(18, 7), (26, 9), (36, 8.6), (46, 3)], 1.2, .55, 'none', 0), ([(22, -40), (27, -48), (31, -57), (32, -66)], 4.0, .62, 'smile', .5), ([(18, -9), (27, -15.5), (39, -13.5)], 2.6, .75, 'smile', .3), ([(20, -15), (28, -21), (38, -20)], 2.4, .34, 'smile', .2), ([(50, 1), (57, 4), (62, 8)], .9, .22, 'smile', .8), ([(50, -2), (58, -4), (63, -6)], .9, .20, 'smile', .8), ([(5, 13), (5.5, 20), (6.5, 27)], 1.1, .30, 'knit', .7), ([(2, 38), (14, 40), (30, 38)], 1.2, .22, 'brow', .6), ([(2, 47), (14, 49), (28, 47)], 1.2, .18, 'brow', .5)],
 open=.90, tilt=-.4, hood=1.1, cav=.40, lash=1.5, lashlow=.4, wing=0., brow=2.7, pupil=2.9, iris=7.6, collar=-131, strand=.5, tone=[(17, -1, 6, 12, .10), (32, 13, 13, 5, .16), (30, -13, 12, 5, .16)], hair=mended,
 G=grade(SKIN=(.80, .95, .32), LIP=(.7, .95, .4), BROW=(.7, 1., .1), HAIR=(.55, 1., .2), CLOTH=(.55, 1., .1), PORC=(.98, .80, .34), BAND=(.9, .8, .3), EXTRA=(.6, 1., .3), CAP=(.75, 1., .2), SEAM=(1.3, .8, .2)),
 **ramps({SKIN: [0, 1, 2, 3, 9], LIP: [0, 1, 2, 3], BROW: [0, 0, 1], LASH: [0, 0], WHITE: [1, 2, 3, 8, 9, 10], IRIS: [0, 0, 1, 14, 2], HOLE: [0, 0], TOOTH: [2, 8, 9], HAIR: [0, 0, 1, 2], CLOTH: [0, 0, 1, 2], PORC: [2, 8, 9, 10, 10], SEAM: [2, 14, 14, 15], MARK: [0, 1], BAND: [2, 3, 8, 9], EXTRA: [0, 1, 8, 9], CAP: [0, 0, 1, 2], METAL: [1, 8, 9, 10], TRIM: [1, 2, 3], CHAR: [0, 1], CORD: [0, 14], SASH: [0, 1], WALL: [0, 1, 2, 3]}, (WHITE, IRIS, HAIR, LIP, BROW, SEAM, MARK, CLOTH, CAP, BAND, EXTRA))), like=OLDER)
# ================================================================== the young one
G5 = np.random.default_rng(4)
FR = [(s_ * x, z, r) for s_ in (1, -1) for x, z, r in zip(G5.uniform(8, 52, 26), -G5.gamma(3., 6., 26) - 3, G5.uniform(.5, 1.05, 26)) if z > -44] + [(x, z, .8) for x, z in ((-4, -9), (3, -14), (-2, -20), (6, -22), (0, -4), (12, 30), (-20, 34))]
def freckled(u, v):
    d = np.full(u.shape, -9.)
    for a, b, r in FR: d = np.maximum(d, r - np.hypot(u - a, (v - b) * 1.1))
    return d
def by_herself(s):
    """Alison's cut by somebody who had no mirror: every lock of act5.roots as two thin ones that do not agree how long they are. Only the dyed one stays thick"""
    P, N_, D, L, W, S, tone, f, wd = act5.roots(s); n = len(L); red = int(np.argmin(np.abs(f + 50) + np.abs(P[:, 2] - 66) * .4)); g = np.random.default_rng(31); i = np.r_[np.arange(n), np.delete(np.arange(n), red)]; a = np.r_[np.ones(n), -np.ones(n - 1)]; a[red] = 0; k = a != 0; m = len(i); r = lambda x: g.normal(0, x, m) * k; w = lambda lo, hi: np.where(k, g.uniform(lo, hi, m), 1.)
    P = P[i] + np.cross(N_, D)[i] * (a * 5.5 + r(1.5))[:, None] + N_[i] * (g.uniform(-3, 3, m) * k)[:, None]; front = np.abs(f[i]) < 46; short = np.where(k & (g.uniform(0, 1, m) < .22), .62, 1.); L = np.maximum(L[i] * w(.80, 1.06) * short, 24.)
    q = {x: y[i] for x, y in wd.items()}; q['th'] = q['th'] + r(11); q['e0'] = q['e0'] + r(8); q['e1'] = q['e1'] + r(15); q['bend'] = q['bend'] + r(20); q['ph'] = q['ph'] + r(.6); q['cling'] = q['cling'] * w(.75, 1.3); q['LF'] = np.where(front, q['LF'] * w(.62, 1.08), q['LF'] * w(.52, 1.30)) * short; q['WF'] = np.where(k, np.where(front, 10.5, 12.) * g.uniform(.55, 1.15, m), q['WF'])
    s.cache['red'] = red; return P, N_[i], D[i], L, np.where(k, W[i] * .56 * g.uniform(.7, 1.1, m), W[i]), np.clip(S[i] + r(.12), 0, 1), np.where(k, tone[i] * g.uniform(.80, 1.12, m), tone[i]), f[i], q
def cut_like_hers(s, p):
    if 'bob' not in s.cache: s.cache['bob'] = by_herself(s)
    o = bob(s, p); X, N_, tn, u, v, sk, kd = o[1]; k = s.cache['red']; ns = 16; a = slice(k * ns, k * ns + ns); sk = sk.copy(); sk[k * ns:k * ns + ns - 1] = True; o[1] = (X, N_, tn, u, v, sk, kd)
    o.append((X[a], N_[a], tn[a] * 1.1, (u[a] - 8 * k) * 4., np.ones((ns, 5)), np.zeros((ns - 1, 4), np.bool_), 100 + EXTRA)); o = o[:2] + o[-1:] + ears(1.)
    o.append(patch(s, freckled, FRECK, .35)); r = lambda z, q, d: (z, z + 12, 55 + q, 48 + q, -76 - q)
    for z0, h, q, sd in ((-141, 15, 4, 0), (-153, 17, 9, 1)): o.append(lathe([(z0 - h * t + (2 if sd else -2), z0 - h * t + 14, 53 + q + 6 * math.sin(math.pi * t), 46 + q + 6 * math.sin(math.pi * t), -72 - q - 6 * math.sin(math.pi * t)) for t in np.linspace(0, 1, 9)], BAND, rule=1, yc=-16))
    return o
APPRENTICE = person(dict(name='apprentice', epaulettes=0, coat=dict(gap=(-6, -34), z0=-186, zf=-136, zb=-84, x0=66, x1=116, y0=66, y1=104, buckle=0), key=(.5, .75, .4), mm=140, look=-5, smooth=.80, lower=-.075, jaw=.035, cheekw=.065, forehead=2.0, run=0., smear=0.,
 move=[((38, -40, 18, 18), (.6, 3.4, 0)), ((0, -36, 13, 11), (.4, -4.2, 3.0)), ((14, -38, 8, 9), (-1.2, -.6, 1.4)), ((24, -67, 12, 10), (-1.0, .4, 0)), ((0, -100, 16, 12), (0, -1.5, 1.5)), ((33, 24, 26, 9), (0, -1.6, 1.)), ((0, -67, 22, 9), (0, 1.0, 0))],
 points=dict(b0=(1.5, 0, .4), b1=(0, 0, .9), b2=(0, 0, 1.4), b3=(0, 0, 1.4), b4=(0, 0, .6)), folds=[([(18, 8), (26, 10.8), (36, 10.8), (45, 6)], 1.0, .25, 'none', 0), ([(21, -40), (27, -48), (31, -57)], 3.4, 0, 'smile', .45), ([(22, -12.5), (30, -15.5), (40, -12)], 2.4, .06, 'smile', .55), ([(36, -52), (38, -57), (37, -62)], 2.2, .0, 'smile', .5)],
 open=1.08, tilt=.1, hood=0., cav=.34, lash=1.9, lashlow=.3, wing=.6, brow=2.7, pupil=3.6, iris=8.8, collar=-190, strand=.8, tone=[(17, -1, 6, 12, .06), (32, 13, 13, 5, .06), (40, -30, 14, 10, .10)], hair=cut_like_hers, taper=.52,
 G=grade(SKIN=(.80, .92, .33), LIP=(.85, .9, .42), BROW=(.8, .9, .1), HAIR=(1.0, .9, .16), TOOTH=(1.5, .7, .2), CLOTH=(.75, .95, .15), EXTRA=(1.2, 1., .1), BAND=(.9, .9, .2), FRECK=(.6, 1., .2)),
 **ramps({SKIN: [0, 1, 2, 14, 15], LIP: [0, 1, 2, 3, 14], BROW: [0, 0, 1], LASH: [0, 0], WHITE: [1, 2, 3, 8, 9, 10], IRIS: [0, 0, 1, 2, 14], HOLE: [0, 0], TOOTH: [3, 9, 10], HAIR: [0, 0, 1, 2, 3], CLOTH: [0, 1, 2, 3], METAL: [1, 8, 9, 10], TRIM: [1, 2, 3, 9], CHAR: [0, 2, 8], CORD: [0, 13, 13], SASH: [1, 2, 3], WALL: [0, 1, 2, 3], EXTRA: [0, 0, 13], BAND: [0, 1, 2, 14, 15], FRECK: [0, 1, 2]}, (WALL, CLOTH, WHITE, IRIS, HAIR, LIP, BROW, EXTRA, FRECK, CHAR))), like=YOUNG)
# ================================================================== for everybody
REST5 = dict(steward=dict(lid=.86, corner=.02, browin=.4, knit=.4, pitch=1), apprentice=dict(lid=1., corner=(.30, .26), cheek=.25, browin=1.6, browout=1.8, part=.5))
def rest(who, **k): return pose(**{**REST5[who], **k})
def shard(M, T, F, K, Z, cam, k, at, right=(1, 0, 0), up=(0, 0, 1), key=(-.5, -.7, .5), kp=.85, fill=None, fp=.3, amb=.14, rim=None, scale=1., light=-1):
    """piece k of him alone (0..6 or its name), its middle at `at` in metres. right, up: the directions of the picture's right and up for somebody who sees its glazed side; it looks along up x right... towards whoever sees it so"""
    k = NAMES.index(k) if isinstance(k, str) else k; f = face('steward'); f.build(pose()) if 'home' not in f.cache else 0; m = f.mesh[k]; r = A_(right, float); u = A_(up, float); u = u - r * (u @ r) / (r @ r); r /= np.linalg.norm(r); u /= np.linalg.norm(u); fw = np.cross(u, r) * -1.
    B = np.stack([-r, fw, u])                                        # rows: the head's x (his right, our left), y (forward), z, in the world
    kk = 1000. / scale; at = A_(at, float) - m['c'] @ B / kk; lo = lambda v: tuple(B @ A_(v, float)); H, W = M.shape; fp_ = cam.mm / 36 * W
    class C: pass
    c = C(); c.eye = B @ (cam.eye - at) * kk; c.f, c.r, c.u, c.mm = B @ cam.f, B @ cam.r, B @ cam.u, cam.mm; e = m['c'] - c.eye; d = e @ c.f
    if d < 20: return
    x, y, R_ = W / 2 + fp_ * (e @ c.r) / d, H / 2 - fp_ * (e @ c.u) / d, fp_ * 90 / d; b = [int(max(0, x - R_)), int(max(0, y - R_)), int(min(W, x + R_ + 1)), int(min(H, y + R_ + 1))]
    if b[2] <= b[0] or b[3] <= b[1]: return
    m_, t, ff, kq, z = f.draw(W, H, pose(), c, key=lo(key), kp=kp, fill=lo(fill) if fill is not None else (-.75, .75, -.05), fp=fp, amb=amb, light=light, rim=(lo(rim[0]), *rim[1:]) if rim else None, box=b, only=m['S'])
    j, i = np.mgrid[b[1]:b[3], b[0]:b[2]]; z = z / kk * np.sqrt(1 + ((i + .5 - W / 2) ** 2 + (H / 2 - j - .5) ** 2) / fp_ ** 2); s = (slice(b[1], b[3]), slice(b[0], b[2])); q = (m_ >= 0) & (z < Z[s]); M[s][q] = m_[q] + SLOT['steward']; T[s][q] = t[q]; F[s][q] = ff[q]; K[s][q] = kq[q]; Z[s][q] = z[q]
