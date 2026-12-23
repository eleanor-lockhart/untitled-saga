"""What the close shots of this film share: the frame, how somebody acts in time, rooms as flat pictures, the captain's back and hand, a hand that holds."""
import crimson, old; old.use('alison/common')
import math, functools, numpy as np, cv2, burin, clock, act5, faces5, admiral5, crew5, arms, puffer, hand, beads as beads_
from numba import njit, prange
from act5 import pose, put, rot
from ease import sm, two, keys, blink
from clock import cue
A3 = lambda *v: np.array(v if len(v) > 1 else v[0], float)
def unit(v): v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-12)
# ------------------------------------------------------------------ materials: mine are 0..31; the bodies of crew5 32..175, the real faces from 176 (crew5.ACT)
WALLM, WARM, TUN, BLACK, HSK, HNA, MET, CYAN, WHITEM, FIRE, GLINT, DUST = range(12); INH = 12; SLEEVE, CUFFM, PALM, SKY = 24, 25, 26, 27
MINE = {WALLM: [0, 1, 2, 3], WARM: [0, 1, 2, 14, 15], TUN: [1, 2, 3, 9, 10], BLACK: [0, 1], HSK: [0, 1, 2, 3, 9, 10], HNA: [0, 0, 1, 2], MET: [0, 1, 8, 9, 10], CYAN: [1, 11, 12, 10], WHITEM: [2, 8, 9, 10], FIRE: [0, 13, 14, 15], GLINT: [11, 12, 10], DUST: [0, 1, 2, 3], SLEEVE: [0, 0, 1, 2, 3], CUFFM: [0, 1, 2, 14, 15], PALM: [0, 1, 2, 14, 15], SKY: [0, 1, 2], **{INH + m: r for m, r in arms.RAMPS.items()}, INH + arms.SHELL: [8, 9, 10, 10], INH + arms.STEEL: [1, 8, 9, 9], INH + arms.BAND: [0, 13, 13, 13], **beads_.RAMPS}      # the inhaler is white, whatever the light
TAB = None
def tables():
    global TAB
    if TAB is None: TAB = crew5.ramps(MINE, [m for m in MINE if m not in (MET,)])
    return TAB
def swapped(d):
    """the tables with other ramps for some materials: {(who, material) or row: ramp}. The light of a shot, not another person"""
    R, N, O = (a.copy() for a in tables())
    for k, r in d.items(): k = crew5.ACT[k[0]] + k[1] if isinstance(k, tuple) else k; R[k, :] = r[-1]; R[k, :len(r)] = r; N[k] = len(r)
    return R, N, O
class slots:
    """while it lasts act5 puts faces where crew5 wants them"""
    def __enter__(s): s.o = dict(act5.SLOT); act5.SLOT.update(crew5.ACT)
    def __exit__(s, *a): act5.SLOT.clear(); act5.SLOT.update(s.o)
def is_(M, who, *m):
    """where a real face's materials are"""
    q = np.zeros(M.shape, bool)
    for k in m: q |= M == crew5.ACT[who] + k
    return q
def of(M, who): a = crew5.ACT[who]; return (M >= a) & (M < a + (16 if who == 'alison' else 24))
# ------------------------------------------------------------------ acting: poses in time
DUR = dict(gaze=.10, drift=.3, spark=.1, pupil=.35, lid=.14, wide=.12, lidlow=.2, browin=.2, browout=.2, knit=.25, cheek=.28, corner=.28, stretch=.28, part=.25, jaw=.25, press=.25, pout=.25, yaw=.62, pitch=.55, roll=.7, body=.8, push=.3, broken=1.)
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
    for a in at:
        l = v.get('lid', 1.); b = blink(t, a); v['lid'] = tuple(x * b for x in l) if isinstance(l, tuple) else l * b
    return v
LEVEL = dict(lid=.78, browin=-.1, browout=.1, pitch=6, corner=0., cheek=0., knit=0., stretch=0., part=0., jaw=0., press=0., lidlow=0., wide=0.)       # Alison's own face: bored, level, chin up
PUT_ON = dict(corner=(.58, .52), stretch=1.5, browin=.8, browout=1.8, lid=.96, pitch=1, cheek=0., press=0.)                                             # the polite one. It stops at the mouth
# ------------------------------------------------------------------ the frame
FRONT = (0, -1, 0); WALLS = .46
def grid(w, h, roll=0.):
    y, x = np.mgrid[:h, :w].astype(np.float32); x = (x + .5 - w / 2) / w; y = (h / 2 - y - .5) / w; c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll)); return x * c + y * s, -x * s + y * c
def bump(x, a, w): return np.exp(-((x - a) / w) ** 2)
@njit(parallel=True, fastmath=True, cache=True)
def _down(im, s):
    h, w = im.shape[0] // s, im.shape[1] // s; o = np.zeros((h, w, 3), np.uint8); k = 1. / (s * s)
    for j in prange(h):
        for i in range(w):
            for c in range(3):
                x = 0.
                for a in range(s):
                    for b in range(s): x += im[j * s + a, i * s + b, c]
                x = min(max(x * k, 0.), 1.); x = x * 12.92 if x <= .0031308 else 1.055 * x ** (1 / 2.4) - .055; o[j, i, c] = int(x * 255 + .5)
    return o
def down(im, s): return _down(np.ascontiguousarray(im, np.float32), s)                    # burin.down on all threads
def black(x, y, t, pw): return np.full(x.shape, BLACK, np.int16), x * 0 + .01, y / pw
def frame(t, W, H, room, people, roll=0., eye=(0, -1.25, 0), look=(0, 0, -.02), mm=66, fine=1., over=None, dim=1., gap=.10, passes=None, swap=None, alpha=False, **kw):
    """room(x, y, t, pw) -> M, T, F of what is behind, a flat picture (x -.5 .. .5, y up, shares of W). people: dicts for act5.put, or functions f(M, T, F, K, Z, cam), in any order: the nearer hides the farther. passes(M, T, F, K, Z, cam): a last word before it is engraved. over(lin, M, Z, cam): on the engraved picture, before it is made small"""
    ss = 3 if W < 700 else 2; w, h = W * ss, H * ss; pitch = max(6.2 * W / 1920, 2.7) * ss * fine
    if room is black: M = np.full((h, w), BLACK, np.int16); T = np.full((h, w), .01, np.float32); F = np.zeros((h, w), np.float32)
    else: X, Y = grid(w, h, roll); m, T, f = room(X, Y, two(t), pitch / w, **kw); M = m.astype(np.int16); T = np.clip(np.where((m == WALLM) & (T < .6), T * dim * WALLS, T * (dim if dim < .5 else 1)), .01, .985).astype(np.float32); F = f.astype(np.float32)
    K = np.full((h, w), -1, np.int8); Z = np.full((h, w), 1e9, np.float32); cam = burin.Cam(eye, look, mm, roll)
    with slots():
        for p in people:
            if callable(p): p(M, T, F, K, Z, cam)
            else: put(M, T, F, K, Z, cam, **p)
    if passes: passes(M, T, F, K, Z, cam)
    im = burin.engrave(M, T, F, K, *(tables() if swap is None else swapped(swap)), pitch, gap, burin.LIN)
    if over: im = over(im, M, Z, cam)
    if alpha: return down(im, ss), (Z < 1e8).reshape(H, ss, W, ss).mean((1, 3))[..., None].astype(np.float32)          # and how much of each pixel the people cover
    return down(im, ss)
def matte(t, W, H, people, eye=(0, -1.25, 0), look=(0, 0, -.02), mm=66, **k):
    """how much of each pixel the people cover, so that a shadow can fall behind them"""
    w, h = W * 2, H * 2; M = np.zeros((h, w), np.int16); T = np.zeros((h, w), np.float32); F = T.copy(); K = np.zeros((h, w), np.int8); Z = np.full((h, w), 1e9, np.float32); cam = burin.Cam(eye, look, mm)
    with slots():
        for p in people: p(M, T, F, K, Z, cam) if callable(p) else put(M, T, F, K, Z, cam, **p)
    return (Z < 1e8).reshape(H, 2, W, 2).mean((1, 3))[..., None].astype(np.float32)
def person(who, t, v, at=(0, 0, 0), facing=FRONT, **k):
    v = dict(v); v.setdefault('time', two(t)); d = dict(alison=dict(key=(-.55, -.72, .45), fp=.30, amb=.12), steward=dict(key=(-.5, -.75, .42), fp=.30, amb=.12), apprentice=dict(key=(-.45, -.80, .36), fp=.34, amb=.14), captain=dict(key=(-.75, .30, .50), kp=.80, fill=(.1, -.9, .2), fp=.12, amb=.05))[who]; return dict(who=who, at=at, p=pose(**v), facing=facing, **{**dict(fill=(.75, -.75, 0)), **d, **k})
def lin(c): return burin.LIN[c]
class On:
    """a head in the world: X(point of the head, mm) -> metres; D(direction of the head) -> world. Head axes: x their right (picture left), y the way they look, z up"""
    def __init__(s, p, at, facing=FRONT): f = unit(facing); s.B = np.stack([np.cross(f, (0, 0, 1)), f, (0, 0, 1)]); s.R = rot(p['yaw'], p['pitch'], p['roll']); s.at = A3(at)
    def X(s, q): return s.at + (s.R @ (A3(q) - act5.PIV) + act5.PIV) @ s.B / 1000
    def D(s, d): return (s.R @ A3(d)) @ s.B
class Loc:
    """something carried: its middle p, its right r and its up u as the viewer sees them. (x right, y away, z up), mm -> the world"""
    def __init__(s, p, r, u): u = A3(u) - A3(r) * (A3(u) @ A3(r)) / (A3(r) @ A3(r)); s.p, s.r, s.u = A3(p), unit(r), unit(u); s.b = -np.cross(s.r, s.u)
    def X(s, q): return s.p + (q[0] * s.r + q[1] * s.b + q[2] * s.u) / 1000
    def D(s, q): return q[0] * s.r + q[1] * s.b + q[2] * s.u
def spot(cam, X, W, H):
    """where a point of the world is in a picture of W x H, and how many pixels a metre is there"""
    e = np.asarray(X, float) - cam.eye; d = e @ cam.f; fp = cam.mm / 36 * W; return W / 2 + fp * (e @ cam.r) / d, H / 2 - fp * (e @ cam.u) / d, fp / d
def ground(cam, Z):
    """the world point behind every pixel"""
    H, W = Z.shape; return cam.eye + burin.rays(cam, W, H) * Z[..., None]
# ------------------------------------------------------------------ distance fields: bodies of crew5, a hand that wears rings and holds a thing
@njit(fastmath=True)
def _folk(x, y, z, P): return crew5.people(x, y, z, P)
@njit(fastmath=True)
def _folkph(x, y, z, nx, ny, nz, m, P): return crew5.people_phase(x, y, z, m, P)
def bodies(ps, L, amb=.06, far=9., dark=None, s=1):
    """people of crew5 (poses), without their heads if they have act={}: into the picture. dark: a factor on their light"""
    def go(M, T, F, K, Z, cam):
        H, W = M.shape; w, h = W // s, H // s; P = crew5.pack(ps); m, t, f, k, z = crew5.trace(_folk, _folkph, w, h, cam.row(), crew5.variants(P), np.array(L, float), far, amb, .5 / cam.mm * 36 / w)
        if s > 1: m, z, k = (cv2.resize(a, (W, H), interpolation=cv2.INTER_NEAREST) for a in (m, z, k)); f, t = (cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR) for a in (f, t))      # the phase must go on sloping: repeated samples have no slope, and the engraver then throws dots
        q = (m >= 0) & (z < Z); M[q] = m[q]; T[q] = np.clip(t[q] * (dark or 1.), 0, .985); F[q] = f[q]; K[q] = k[q]; Z[q] = z[q]
        for p in ps:
            if p['act'] is not None: crew5.real(M, T, F, K, Z, cam, p, 0., 1., (0, 0, -1), None)
    return go
HN = hand.N
@njit(fastmath=True)
def _held(x, y, z, P):
    """a hand (P: hand.pose), then at HN: forearm direction 3, how many rings, sleeve from (m), thing 0 none 1 inhaler, then arms.put 13"""
    d, m = hand.hand(x, y, z, P); d *= .92; m = HSK if m != 1 else HNA; o = HN; fx, fy, fz = P[o], P[o + 1], P[o + 2]; ax, ay, az = x - P[0], y - P[1], z - P[2]; u = ax * fx + ay * fy + az * fz; r = math.sqrt(max(ax * ax + ay * ay + az * az - u * u, 0.)); S = P[12]
    if P[o + 3] > 0:                                                 # rings, from the wrist up
        g = .0135 * S; k = math.floor((u - .012 * S) / g + .5); k = min(max(k, 0.), P[o + 3] - 1); q = math.hypot(r - (.0325 + .0011 * k) * S, u - .012 * S - k * g) - .0056 * S
        if q < d: d = q; m = MET
    if P[o + 4] < 5:
        q = max(r - (.043 + .10 * max(u - P[o + 4], 0.)) * S - .0016 * math.sin(u * 130.), P[o + 4] - u) * .85
        if q < d: d = q; m = CUFFM if u < P[o + 4] + P[o + 19] else SLEEVE
    if P[o + 5] > .5:
        X, Y, Z = arms.loc(x, y, z, P, o + 6); k = P[o + 18]; q = math.sqrt(X * X + Y * Y + (Z - .01) ** 2) - .085
        if q * k > .02: q = q * k; mm = 0
        else: q, mm = puffer.inhaler(X, Y, Z); q *= k * .9
        if q < d: d = q; m = INH + mm
    return d, m
@njit(fastmath=True)
def _heldph(x, y, z, nx, ny, nz, m, P):
    o = HN; u = (x - P[0]) * P[o] + (y - P[1]) * P[o + 1] + (z - P[2]) * P[o + 2]
    if m == MET: return math.atan2(nx, nz) * .02
    if m == SLEEVE or m == CUFFM: return u
    if m == HSK or m == HNA: return hand.hand_phase(x, y, z, nx, ny, nz, 0 if m == HSK else 1, P) / 1000.
    X, Y, Z = arms.loc(x, y, z, P, o + 6); return Z + .25 * X
def grip(P, fore, rings=0, sleeve=9., thing=None, cuff=0.):
    """P from hand.pose -> the vector for held()"""
    return np.concatenate([P, unit(fore), [rings, sleeve, 0 if thing is None else 1], thing if thing is not None else arms.put((0, 0, 0)), [cuff]])
def held(P, L, skin=None, amb=.10, lines=520., s=1, gain=1., far=3., wins=()):
    """that hand into the picture. wins: materials it pushes aside where they would go through it (a collar's tip): it counts as 12 cm nearer than they are. L: lights (burin.light). skin: a ramp's material for the hand instead of HSK (PALM: warm)"""
    def go(M, T, F, K, Z, cam):
        H, W = M.shape; w, h = W // s, H // s; m, t, f, k, z = crew5.trace(_held, _heldph, w, h, cam.row(), P[None], np.array(L, float), far, amb, .5 / cam.mm * 36 / w); hs = (m == HSK) | (m == HNA); f = np.where(hs, f * 1000., f * lines)
        if s > 1: m, z, k = (cv2.resize(a, (W, H), interpolation=cv2.INTER_NEAREST) for a in (m, z, k)); f, t = (cv2.resize(a.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) for a in (f, t))
        q = (m >= 0) & ((z < Z) | (np.isin(M, wins) & (z < Z + .12)) if len(wins) else (z < Z)); m = np.where((m == HSK) & (skin is not None), skin or 0, m); M[q] = m[q]; T[q] = np.clip(t[q] * gain, .01, .985); F[q] = f[q]; K[q] = -1; Z[q] = z[q]
    return go
def dots(c, tone=None):
    """small flat discs in the air, a cloud: rows x y z r of the world; tone: one number each, .9 white, .5 grey. Nearer things hide them"""
    def go(M, T, F, K, Z, cam):
        H, W = M.shape; D = np.linalg.norm(c[:, :3] - cam.eye, axis=1)
        for i in np.argsort(-D):
            if c[i, 3] <= 1e-5: continue
            x, y, k = spot(cam, c[i, :3], W, H); r = max(c[i, 3] * k, W / 3000); a, b, e, d = int(max(x - r - 1, 0)), int(min(x + r + 2, W)), int(max(y - r - 1, 0)), int(min(y + r + 2, H))
            if b <= a or d <= e: continue
            j, l = np.mgrid[e:d, a:b]; s = (slice(e, d), slice(a, b)); q = (np.hypot(l + .5 - x, j + .5 - y) < r) & (Z[s] > D[i]); M[s][q] = WHITEM; T[s][q] = .9 if tone is None else tone[i]; F[s][q] = 0; K[s][q] = -1; Z[s][q] = D[i]
    return go
def drops(b, key=(-.5, .5, .6), **k):
    def go(M, T, F, K, Z, cam): beads_.into(M, T, F, K, Z, cam, b, key=key, **k)
    return go
