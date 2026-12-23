"""Four people with a skeleton, for any scene. Metres. Alison, the navigator, the engineer, the captain.

HOW TO PUT ONE INTO A SCENE
    import crimson; from people import *
    p = pose('alison', at=(1, 0, 0), A=frame(fwd=(0, -1, 0), up=(0, 0, 1)), handr=(.3, .4, 1.2), look=(0, -5, 1.6))     # a dict: its P, its joints, its frames
    P = pack([p, q], room=[...30 numbers of your own])                         # one vector; in numba your own are P[2] .. P[31]. (P[0], P[1] are counts: picture() asks your scene with fewer people in P where a ray cannot touch them. Something of yours behind the people starts at PO + N * int(P[0] + P[1]))
    @njit(fastmath=True)
    def scene(x, y, z, P):
        d = z; m = MYFLOOR                                                      # your materials are 0..31; the people's are 32..127
        q, mm = people(x, y, z, P)
        if q < d: d = q; m = mm
        return d, m
    @njit(fastmath=True)
    def phase(x, y, z, nx, ny, nz, m, P): return people_phase(x, y, z, m, P) if m >= 32 else z * 40
    im = picture(scene, phase, cam, P, lights, [(p, hist_p), (q, hist_q)], MYRAMPS, W, H, ss=2)      # MYRAMPS {material: registers}; hair and tags are drawn in here. hist: see below, or None
Or do picture()'s steps yourself: trace, dress(M, T, F, K, Z, cam, [...], lights), engrave with ramps(MYRAMPS).

POSES. A pose is a dict of numbers in the person's OWN axes: x their right, y forward, z up from what they stand on (A's rows are those axes in the world; `at` is the point between the feet). Nobody needs a floor: turn A any way.
    hips (x, y, z)            where the pelvis is. Standing: (0, 0, None) = as high as the legs like it
    pelvis, chest, head       (yaw to their left, pitch forward/down, roll to their right) in degrees, each against the root. head is overruled by look (a point of the WORLD), softened by turnmax
    footr, footl              (x, y, z, yaw out, pitch: + lifts the heel, - lifts the toes). The knees bend by themselves (inverse kinematics); kneer, kneel: which way they point
    handr, handl              where the WRIST goes (own axes); elbr, elbl: which way the elbows point. handr_w=(..): the same in WORLD coordinates
    fr, nr, fl, nl            where the fingers point, where the palm looks (own axes). None: along the forearm, palm inward
    curlr, curll              0 flat .. 1 fist; idxr, idxl: the first finger alone (None: like the rest)
    gripr, gripl              0..1: how strongly the heel's plate shines
    face                      dict(smile, op (eyes open), brow, mouth (open)): for the simple head only
    head_on                   0: no head is made (draw a better one into the passes yourself at p['H'], p['Hx']), 1: the simple one
    act                       a dict for act.pose(...) (common/act.py): then the REAL face is drawn (Alison and the navigator), in the shared hair of common/act.py; key=, kp=, fill= for act.put may be in it too. {} is the face at rest. For anything nearer than a fifth of the frame
  blend(a, b, u) mixes two such dicts; pose(who, **dict) makes it. walk(t, ...) gives the dict of a walk in magnet heels.
  burnt=0: the navigator without her burnt tag. armed='pistol'|'baton'|None and lit 0..1: something in the right hand.

HAIR IS LATE. Hair, sash and tags look at where the head WAS. hist is a function: hist(s) -> (H, Hx, chest, Cx) as the person had them s seconds ago; easiest: hist=lambda s: heads(my_pose_at(t - s)). None: it stands still.
  float_=1 (weightless) .. 0 (hangs along `down`, a world vector)."""
import sys, math, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[3]
for q in (ROOT / 'saga', ROOT / 'saga/alison/common', ROOT / 'saga/kit'):
    if str(q) not in sys.path: sys.path.insert(0, str(q))
import numpy as np, crimson, burin
from numba import njit, prange
from burin import ln, clamp, smin, smax, ell, cap, box, cyl, J
SKIN, JACKET, TRIM, TROUSER, BOOT, MAG, HAIR, SCALP, EYE, WHITE, IRIS, LIP, SASH, EPAU, RING, CAPM, BAND, GLOVE, FLASK, TAG, CORD, BURNT, SHIRT, TOOL = range(24)
CAST = ['alison', 'navigator', 'engineer', 'captain']
_R = dict(
 alison={SKIN: [0, 2, 3, 9, 10], JACKET: [0, 0, 1, 2, 3], TRIM: [0, 1, 8, 9, 10], TROUSER: [0, 0, 1, 2, 3], BOOT: [0, 0, 1, 8, 9], MAG: [1, 11, 12], HAIR: [0, 13, 13, 13], SCALP: [0, 0, 13, 13], EYE: [0, 0, 1], WHITE: [3, 9, 10], IRIS: [4, 5, 6], LIP: [0, 1, 2], SHIRT: [0, 0, 1]},
 navigator={SKIN: [0, 1, 14, 14], JACKET: [0, 0, 1, 2, 3], TRIM: [1, 14, 14, 15], TROUSER: [0, 0, 1, 2], BOOT: [0, 0, 1, 8, 9], MAG: [1, 11, 12], HAIR: [2, 8, 9, 10], SCALP: [1, 2, 8, 9], EYE: [0, 0, 1], WHITE: [3, 9, 10], IRIS: [0, 1], LIP: [0, 1, 13], SASH: [0, 2, 3, 9], EPAU: [1, 14, 15]},
 engineer={SKIN: [0, 2, 3, 9, 10], JACKET: [0, 1, 1, 8, 9], TRIM: [1, 8, 9], TROUSER: [0, 0, 1, 8], BOOT: [0, 0, 1, 8], MAG: [1, 11, 12], SCALP: [0, 0, 1], EYE: [0, 0, 1], WHITE: [3, 9, 10], IRIS: [0, 1], LIP: [0, 1, 2], CAPM: [0, 0, 1, 2], BAND: [1, 11, 11]},
 captain={SKIN: [0, 2, 3, 9, 10], JACKET: [0, 0, 1, 2, 3], TRIM: [1, 8, 9, 10], TROUSER: [0, 0, 1], BOOT: [0, 0, 1, 8], MAG: [1, 11, 12], SCALP: [0, 0, 1, 8], EYE: [0, 0, 1], WHITE: [3, 9, 10], IRIS: [0, 1], LIP: [0, 1, 2]})
_ALL = {RING: [0, 1, 8, 9, 10], GLOVE: [0, 0, 1, 8], FLASK: [0, 1, 8, 9, 10], TAG: [1, 8, 9, 10], CORD: [13, 13], BURNT: [0, 1, 8], TOOL: [0, 1, 8, 9, 10], SASH: [0, 1, 2], EPAU: [0, 1, 2], CAPM: [0, 1], BAND: [0, 1], SHIRT: [0, 0, 1], HAIR: [0, 1, 8]}
def ramps(mine=None, own=()):
    """registers for burin.engrave: yours (0..31) and the people's (32..127) -> RAMP, NR, OWN. own: those of yours that keep their own last step"""
    RA = np.zeros((160, 8), np.int64); NR = np.full(160, 2, np.int64); OW = np.zeros(160, np.int64)
    def put(m, r): RA[m, :len(r)] = r; NR[m] = len(r)
    for i, w in enumerate(CAST):
        for m, r in {**_ALL, **_R[w]}.items(): put(32 + 24 * i + m, r)
        OW[[32 + 24 * i + m for m in (MAG, HAIR, SCALP, EYE, WHITE, IRIS, LIP, BAND, CORD, BURNT, SASH)]] = 1
    OW[32 + 24 + SKIN] = 1                                                      # her skin is E by itself, whoever lights her
    if 'act' in sys.modules:
        a = sys.modules['act']
        for w in (a.YOUNG, a.OLDER): b = ACT[w['name']]; RA[b:b + a.NM] = w['RAMP']; NR[b:b + a.NM] = w['NR']; OW[b:b + a.NM] = w['OWN']
    for m, r in (mine or {}).items(): put(m, r)
    for m in own: OW[m] = 1
    return RA, NR, OW
# ------------------------------------------------------------------ who they are, in numbers
W0 = dict(size=1., thigh=.445, shin=.435, ankle=.150, hipw=.085, spine=.355, shw=.168, shz=.140, ua=.285, fa=.255, neck=.377, gx=1., gy=1., arm=1., leg=1., coat=0., crop=1., collar=.13, buckle=1., epau=0., sash=0., rings=0., cap=0., flask=0., glove=0., loose=1., cloud=0., sleeve=1., heel=1., jaw=1., bust=1.)
WHO = dict(alison=W0, navigator={**W0, 'size': 1.02, 'gx': 1.08, 'gy': 1.06, 'arm': 1.08, 'collar': .10, 'buckle': 0., 'epau': 1., 'sash': 1., 'cloud': 1., 'loose': .6, 'jaw': 1.04, 'shw': .180},
 engineer={**W0, 'size': .97, 'thigh': .40, 'shin': .39, 'ankle': .11, 'gx': 1.62, 'gy': 1.65, 'arm': 1.55, 'leg': 1.5, 'shw': .25, 'hipw': .115, 'crop': 0., 'collar': .05, 'buckle': 0., 'cap': 1., 'flask': 1., 'glove': 1., 'heel': 0., 'jaw': 1.16, 'bust': 0., 'neck': .345, 'shz': .15},
 captain={**W0, 'size': 1.10, 'thigh': .49, 'shin': .48, 'gx': .88, 'gy': .86, 'arm': .82, 'leg': .9, 'neck': .50, 'coat': 1., 'crop': 0., 'collar': 0., 'buckle': 0., 'rings': 1., 'jaw': .94, 'ua': .31, 'fa': .30, 'bust': 0.})
_DK = ['gx', 'gy', 'arm', 'leg', 'coat', 'crop', 'collar', 'buckle', 'epau', 'sash', 'rings', 'cap', 'flask', 'glove', 'loose', 'cloud', 'heel', 'jaw', 'neck', 'ankle', 'shw', 'bust', 'shz']
N = 200; PO = 32                                                                # numbers a person; numbers before the first
oPEL, oCH, oHD, oFR, oFL, oHR, oHL = [8 + 12 * i for i in range(7)]; oJ = 92; oD = 131; oX = 160
# ------------------------------------------------------------------ frames
def unit(v): v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-12)
def frame(fwd, up=(0, 0, 1)):
    """rows: right, forward, up. up is kept exactly, fwd is squared up against it"""
    u = unit(up); f = np.asarray(fwd, float); f = unit(f - u * (f @ u)); return np.array([np.cross(f, u), f, u])
def turn(axis, deg):
    k = unit(axis); a = math.radians(deg); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
def spin(A, axis, deg): return A @ turn(axis, deg).T
def ypr(y, p, r): return (turn((0, 0, 1), y) @ turn((1, 0, 0), -p) @ turn((0, 1, 0), r)).T        # rows in the parent's axes
def slerp(A, B, u):
    R = B.T @ A; R = R.T; c = clamp((np.trace(R) - 1) / 2, -1., 1.); a = math.acos(c)              # R rotates A's rows towards B's
    if a < 1e-5: return B if u > .5 else A
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.linalg.norm(w) < 1e-6: w = np.array([0, 0, 1.])
    X = A @ turn(w, math.degrees(a) * u).T; Y = A @ turn(-w, math.degrees(a) * u).T; return X if np.trace(X @ B.T) > np.trace(Y @ B.T) else Y
def bend(a, b, la, lb, pole):
    """two bones from a to b, the joint towards pole -> joint, end (short of b when it is too far)"""
    a, b = np.asarray(a, float), np.asarray(b, float); v = b - a; D = np.linalg.norm(v) + 1e-9; u = v / D; d = min(max(D, abs(la - lb) + .02), (la + lb) * .998); k = (la * la - lb * lb + d * d) / (2 * d); p = np.asarray(pole, float); p = p - u * (p @ u)
    if np.linalg.norm(p) < 1e-4: p = np.cross(u, (.3, .5, .8))
    return a + u * k + unit(p) * math.sqrt(max(la * la - k * k, 0)), a + u * d
STAND = dict(hips=(0, 0, 0.), pelvis=(0, 0, 0), chest=(0, 0, 0), head=(0, 0, 0), footr=(.10, 0, 0, 12, 0), footl=(-.10, 0, 0, 12, 0), handr=(.33, .05, .98), handl=(-.33, .05, .98), elbr=(.8, -.8, 0), elbl=(-.8, -.8, 0), kneer=(.15, 1, 0), kneel=(-.15, 1, 0), curlr=.35, curll=.35, gripr=0., gripl=0.)
def blend(a, b, u):
    o = {}
    for k in {**a, **b}:
        p, q = a.get(k, STAND.get(k)), b.get(k, STAND.get(k))
        if p is None or q is None or isinstance(p, (str, dict)): o[k] = p if (u < .5 and k in a) or k not in b else q
        elif isinstance(p, (tuple, list, np.ndarray)): o[k] = tuple(x + (y - x) * u for x, y in zip(p, q))
        else: o[k] = p + (q - p) * u
    return o
def pose(who, at=(0, 0, 0), A=np.eye(3), look=None, turnmax=70, fr=None, nr=None, fl=None, nl=None, idxr=None, idxl=None, face=None, head_on=1., burnt=1., armed=None, lit=0., act=None, handr_w=None, handl_w=None, open_=0., **kw):
    q = {**STAND, **kw}; w = WHO[who]; s = w['size']; at = np.asarray(at, float); A = np.asarray(A, float); P = np.zeros(N); head_on = 0. if act is not None else head_on; P[0] = 32 + 24 * CAST.index(who); P[5] = s
    toW = lambda p: at + (np.asarray(p, float) * s) @ A; hz = (w['thigh'] + w['shin'] + w['ankle']) * .985
    feet = {}
    for k in 'rl':
        x, y, z, yaw, pit = q['foot' + k]; g = 1 if k == 'r' else -1; X = ypr(-g * yaw, pit, 0); piv = np.array([0, .115 if pit > 0 else -.045, 0.]); o = np.array([x, y, z]) + piv @ ypr(-g * yaw, 0, 0) - piv @ X; feet[k] = (o, X)
    hx, hy, h = q['hips']; h = hz + h; pel = np.array([hx, hy, h]); XP = ypr(*q['pelvis']); XC = ypr(*q['chest']); mid = pel + XP[2] * w['spine'] * .42; ch = mid + XC[2] * w['spine'] * .58
    j = {}
    for k, g in (('r', 1), ('l', -1)):
        j['h' + k] = pel + np.array([g * w['hipw'], 0, -.02]) @ XP; o, X = feet[k]; j['k' + k], a = bend(j['h' + k], o + X[2] * w['ankle'] + X[1] * -.005, w['thigh'], w['shin'], np.asarray(q['knee' + k]) @ XP); d = a - (o + X[2] * w['ankle'] + X[1] * -.005); feet[k] = (o + d, X); j['a' + k] = a
        tgt = q['hand' + k]; hw = handr_w if k == 'r' else handl_w
        if hw is not None: tgt = A @ (np.asarray(hw, float) - at) / s
        sh = ch + np.array([g * w['shw'], -.015, w['shz']]) @ XC; r = np.asarray(tgt, float) - sh; sh = sh + unit(r) * .03 * clamp(np.linalg.norm(r) / .5 - .3, 0., 1.) + XC[2] * .05 * clamp(unit(r) @ XC[2] + .2, 0., 1.); j['s' + k] = sh; j['e' + k], j['w' + k] = bend(sh, tgt, w['ua'], w['fa'], np.asarray(q['elb' + k]) @ XC)
    HO = ch + XC[2] * (w['neck'] - .10) + XC[1] * .012; XH = ypr(*q['head'])
    if look is not None:
        e = unit(A @ (np.asarray(look, float) - at) / s - HO - XC[2] * .1); base = XC[1]; an = math.degrees(math.acos(clamp(float(base @ e), -1., 1.))); f = unit(base + (e - base) * min(1., turnmax / max(an, 1))) if an > turnmax else e; up = XC[2] * .8 + np.array([0, 0, .2]); XH = frame(f, up); XH = np.array([np.cross(f, unit(up - f * (up @ f))), f, unit(up - f * (up @ f))])
        XH = ypr(0, 0, q['head'][2]) @ XH
    Hh = HO + XH[2] * .10 + XH[1] * .022; j['n'] = ch + XC[2] * .19 + XC[1] * -.012
    def put(o, p, X): P[o:o + 3] = toW(p); P[o + 3:o + 12] = (X @ A).ravel()
    put(oPEL, pel, XP); put(oCH, ch, XC); put(oHD, Hh, XH); put(oFR, *feet['r']); put(oFL, *feet['l']); H = {}
    for k, o, f, n, g in (('r', oHR, fr, nr, 1), ('l', oHL, fl, nl, -1)):
        f = unit(f if f is not None else unit(j['w' + k] - j['e' + k]) + np.array([0, .12, 0])); n = np.asarray(n if n is not None else (-g, .15, -.1), float); n = n - f * (n @ f)
        if np.linalg.norm(n) < .05: n = np.cross(f, (0, 0, 1.)) + .01
        n = unit(n); X = np.array([np.cross(f, n), f, n]); put(o, j['w' + k], X)
    for i, k in enumerate(('hr', 'kr', 'ar', 'hl', 'kl', 'al', 'sr', 'er', 'wr', 'sl', 'el', 'wl', 'n')): P[oJ + 3 * i:oJ + 3 * i + 3] = toW(j[k])
    P[oD:oD + len(_DK)] = [w[k] for k in _DK]; fc = dict(smile=0., op=1., brow=0., mouth=0.); fc.update(face or {}); P[oX:oX + 4] = fc['smile'], fc['op'], fc['brow'], fc['mouth']
    P[oX + 4] = q['curlr']; P[oX + 5] = q['curll']; P[oX + 6] = q['curlr'] if idxr is None else idxr; P[oX + 7] = q['curll'] if idxl is None else idxl; P[oX + 8] = q['gripr']; P[oX + 9] = q['gripl']; P[oX + 10] = head_on; P[oX + 11] = {None: 0, 'pistol': 1, 'baton': 2}[armed]; P[oX + 12] = lit; P[oX + 13] = open_; P[oX + 14] = 0. if SHARED_HAIR else 1.
    pts = np.vstack([P[oJ:oJ + 39].reshape(13, 3), [P[oHD:oHD + 3], P[oFR:oFR + 3], P[oFL:oFL + 3], P[oHR:oHR + 3], P[oHL:oHL + 3]]]); c = (pts.min(0) + pts.max(0)) / 2; P[1:4] = c; P[4] = np.linalg.norm(pts - c, axis=1).max() + (.22 if not armed else .22 if armed == 'pistol' else .42) * s
    return dict(P=P, act=act, who=who, at=at, A=A, s=s, H=P[oHD:oHD + 3].copy(), Hx=P[oHD + 3:oHD + 12].reshape(3, 3).copy(), chest=P[oCH:oCH + 3].copy(), Cx=P[oCH + 3:oCH + 12].reshape(3, 3).copy(), pelvis=P[oPEL:oPEL + 3].copy(), Px=P[oPEL + 3:oPEL + 12].reshape(3, 3).copy(), j={k: toW(v) for k, v in j.items()}, burnt=burnt, heel={k: toW(feet[k][0] + feet[k][1][1] * -.045) for k in 'rl'}, handR=(P[oHR:oHR + 3].copy(), P[oHR + 3:oHR + 12].reshape(3, 3).copy()), handL=(P[oHL:oHL + 3].copy(), P[oHL + 3:oHL + 12].reshape(3, 3).copy()))
def heads(p): return p['H'], p['Hx'], p['chest'], p['Cx']
def pack(ps, room=()):
    P = np.zeros(PO + N * len(ps)); P[0] = len(ps); P[2:2 + len(room)] = room
    for i, p in enumerate(ps): P[PO + N * i:PO + N * (i + 1)] = p['P']
    return P
# ------------------------------------------------------------------ the bodies
@njit(**J)
def loc(x, y, z, P, o):
    x -= P[o]; y -= P[o + 1]; z -= P[o + 2]; return x * P[o + 3] + y * P[o + 4] + z * P[o + 5], x * P[o + 6] + y * P[o + 7] + z * P[o + 8], x * P[o + 9] + y * P[o + 10] + z * P[o + 11]
@njit(**J)
def limb(x, y, z, P, a, b, ra, rb, bu, at_):
    """a tapered limb with a swelling bu at at_ -> distance, how far along"""
    ax, ay, az = P[a], P[a + 1], P[a + 2]; ux, uy, uz = P[b] - ax, P[b + 1] - ay, P[b + 2] - az; px, py, pz = x - ax, y - ay, z - az; t = clamp((px * ux + py * uy + pz * uz) / (ux * ux + uy * uy + uz * uz + 1e-12), 0., 1.)
    q = (t - at_) * 3.; return ln(px - ux * t, py - uy * t, pz - uz * t) - (ra + (rb - ra) * t + bu / (1 + q * q * 2)), t
@njit(fastmath=True, cache=True)
def _hand(x, y, z, P, o, g, c, ci, gl):
    X, Y, Z = loc(x, y, z, P, o); s = P[oX * 0 + 5 + (o - o)] * 0 + 1.; X *= g; r = ln(X, Y - .07, Z)
    if r > .19: return r - .13
    k = 1 + .35 * gl; d = box(X, Y - .045, Z + .004 * math.sin(X * 60), .037 * k, .047, .013 * k, .012); i = clamp(math.floor(X / .0185 + 2), 0., 3.); xx = X - (i - 1.5) * .0185 * k * (1 + (Y - .09) * 1.2); a = (ci if i > 2.5 else c) * 1.45 + .06 * (3 - i) * (c > .1) + .05; l = .046 - .006 * abs(i - 2) ; y1, z1 = .088 + l * math.cos(a), l * math.sin(a); b = a * 2.15; y2, z2 = y1 + l * math.cos(b), z1 + l * math.sin(b)
    f = min(cap(xx, Y, Z, 0., .086, 0., 0., y1, z1, .0098 * k, .0088 * k), cap(xx, Y, Z, 0., y1, z1, 0., y2, z2, .0088 * k, .0070 * k)); d = smin(d, f, .008)
    th = min(cap(X, Y, Z, .024, .012, .006, .052 - .012 * c, .048, .014 + .012 * c, .0145 * k, .0108 * k), cap(X, Y, Z, .052 - .012 * c, .048, .014 + .012 * c, .060 - .035 * c, .084, .020 + .022 * c, .0105 * k, .0080 * k)); return smin(d, th, .012)
@njit(fastmath=True, cache=True)
def _foot(x, y, z, P, o, heel, w):
    X, Y, Z = loc(x, y, z, P, o); r = ln(X, Y - .05, Z - .07)
    if r > .30: return r - .20, BOOT
    ah = .15 if heel > .5 else .11; m = BOOT
    d = cap(X, Y, Z, 0., -.012, ah + .02, 0., .075, .062, .043 * w, .036 * w); d = smin(d, ell(X, Y - .125, Z - .050, .043 * w, .078, .034), .03); d = smin(d, ell(X, Y + .024, Z - .115, .037 * w, .042, .055), .03); d = max(d, .018 - Z)
    d = min(d, box(X, Y - .115, Z - .013, (.045 - .12 * max(Y - .13, 0.)) * w, .092, .013, .006))                     # the platform
    if heel > .5: q = box(X, Y + .040, Z - .052, .028 + .06 * abs(Z - .05) * .3, .026 + .010 * clamp((Z - .05) * 14, 0., 1.), .052, .004)
    else: q = box(X, Y + .035, Z - .025, .038 * w, .040, .025, .005)
    d = min(d, q); q = box(X, Y + .040, Z - .006, .034 * w, .032, .006, .002)
    if q < d: d = q; m = MAG
    q = max(abs(d + .001) - .006, abs(Z - .13 + .15 * Y) - .010)
    if q < d and heel > .5: d = q; m = TRIM
    return d, m
@njit(fastmath=True, cache=True)
def _head(x, y, z, P, o, D):
    """a head of few planes, in half heads; its marks are painted. Good to a fifth of the frame"""
    X, Y, Z = loc(x, y, z, P, o + oHD); S = .105 * P[o + 5]; X /= S; Y /= S; Z /= S; r = ln(X, Y, Z - .1)
    if r > 2.4: return (r - 2.0) * S, SKIN
    if P[o + oX + 10] < .5:                                                     # only the heart of the cloud, behind a real face
        q = ell(X, Y + .80, Z - .62, 1.38, 1.0, 1.28); return smax(q, -ell(X, Y - .75, Z + .15, .80, 1.25, 1.0), .15) * .75 * S, HAIR
    jw = P[D + 17]; cl = P[D + 15]; capn = P[D + 11]; ax = abs(X); d = ell(ax, Y + .13, Z - .27, .665, .86, .755); d = smin(d, ell(ax, Y - .17, Z + .22, .525 * jw, .56, .78), .20); d = smin(d, cap(ax, Y, Z, .345 * jw, .02, -.55, .08 * jw, .56, -.92, .095, .10), .18)
    d = smin(d, ell(ax - .40, Y - .40, Z + .20, .16, .23, .13), .20); d = smax(d, -ell(ax - .285, Y - .90, Z - .0, .20, .17, .12), .12); d = smin(d, cap(ax, Y, Z, .08, .70, .175, .44, .53, .20, .05, .045), .10)
    n = cap(X, Y, Z, 0., .70, .12, 0., .86, -.27, .045, .072); n = smin(n, ell(ax - .06, Y - .82, Z + .33, .06, .08, .05), .05); d = smin(d, n, .07); d = smin(d, ell(ax, Y - .60, Z + .66, .17, .15, .10), .10); m = SKIN
    d = smin(d, ell(ax - .66, Y + .13, Z + .12, .05, .15, .25), .04)
    sm, op, br, mo = P[o + oX], P[o + oX + 1], P[o + oX + 2], P[o + oX + 3]
    if Y > .35 and d < .05:
        w = .19 + .05 * sm; zm = -.655 + .10 * sm * min(ax / w, 1.2) ** 2; v = Z - zm
        if ax < w * 1.15 and -.075 - .22 * mo < v < .055 * (1 - ax / w * .6): m = LIP if abs(v + .11 * mo) > .10 * mo or mo < .05 else (WHITE if v > -.09 * mo - .02 and sm > .2 else EYE)
        if abs(v) < .012 and ax < w * 1.2: m = EYE
        e = ax - .285; k = clamp(1 - (e / .150) ** 2, 0., 1.); up = .080 * op * k ** .6; dn = -.055 * k ** .7 * (.4 + .6 * op)
        if k > 0 and dn < Z < up:
            m = WHITE
            if math.hypot(e, Z - .010) < .064: m = IRIS
            if math.hypot(e, Z - .010) < .030: m = EYE
        elif abs(e) < .19 and dn - .012 < Z < up + .034 + .05 * max(e, 0.): m = EYE
        zb = .235 + br * .09 + .05 * math.sin(clamp((ax - .1) * 3, 0., 1.6))
        if .10 < ax < .50 and abs(Z - zb) < .036 * (1.25 - ax * 1.6): m = SCALP
    line = max(min(Z - (.62 - .3 * ax * ax), .30 - Y + .25 * Z), .28 - Y - 1.5 * max(-Z - .2, 0.) if False else -9.)
    hr = min(max(Z - .60 + .5 * ax * ax, .22 - Y - .1 * Z), Z + .62 + .5 * Y)
    if capn < .5 and hr > 0:
        q = d - (.085 if cl < .5 else .12) * clamp(hr * 5, 0., 1.)
        if m == SKIN: d = q; m = SCALP
    if capn > .5:
        q = max(ell(X, Y + .10, Z - .50, .80, .98, .42), .42 - Z); q = min(q, max(ell(X, Y - .55, Z - .50 + .12 * (Y - .5), .60, .68, .10), .30 - Y))
        if q < d: d = q; m = CAPM
        q = max(ell(X, Y + .10, Z - .45, .765, .93, .60), abs(Z - .42) - .085)
        if q < d: d = q; m = BAND
    if cl > .5:                                                                 # the heart of the cloud; the curls are drawn over it
        q = ell(X, Y + .68, Z - .62, 1.42, 1.14, 1.32) + .10 * math.sin(X * 6 + 2 * Y) * math.sin(Z * 6 + X) * math.sin(Y * 5 + 1.); q = smax(q, -ell(X, Y - .75, Z + .15, .66, .95, .86), .15); q *= .75
        if q < d: d = q; m = HAIR
    return d * S * .85, m
@njit(fastmath=True, cache=True)
def _tool(x, y, z, P, o):
    """in the right hand"""
    X, Y, Z = loc(x, y, z, P, o + oHR); k = P[o + oX + 11]
    if k < 1.5:                                                                 # the pistol: its barrel along the fingers' first bone, its grip in the palm
        Y -= .055; d = box(X - .045, Y - .055, Z - .030, .016, .105, .015, .004); d = min(d, box(X - .010, Y + .010, Z - .032, .045, .018, .014, .005)); return min(d, cap(X, Y, Z, .045, .13, .030, .045, .205, .030, .011, .009)), TOOL
    Y -= .083; Z -= .026; d = cap(X, Y, Z, -.07, 0., 0., .09, 0., 0., .015, .015); q = cap(X, Y, Z, .09, 0., 0., .46, 0., 0., .012, .010)
    return (d, TOOL) if d < q else (q, MAG)
@njit(fastmath=True, cache=True)
def person(x, y, z, P, o):
    r = ln(x - P[o + 1], y - P[o + 2], z - P[o + 3]) - P[o + 4]
    if r > .12: return r, 32
    s = P[o + 5]; D = o + oD; jo = o + oJ; gx, gy, ga, gl = P[D], P[D + 1], P[D + 2], P[D + 3]; coat, crop, col, buc, epa, sash, rings, capn, fla, glo, loose = P[D + 4], P[D + 5], P[D + 6], P[D + 7], P[D + 8], P[D + 9], P[D + 10], P[D + 11], P[D + 12], P[D + 13], P[D + 14]
    best = 1e9; m = SKIN; far = .10 * s; X, Y, Z = loc(x, y, z, P, o + oCH); X /= s; Y /= s; Z /= s; U, V, Q = loc(x, y, z, P, o + oPEL); U /= s; V /= s; Q /= s
    # --- trunk
    r = min(ln(X, Y, Z), ln(U, V, Q)) - .46
    if r > .10: best = r * s
    else:
        g = min(gx, gy, 1.); x1, y1, u1, v1 = X / gx, Y / gy, U / gx, V / gy
        t = ell(x1, y1 - .004, Z, .126, .088, .165); t = smin(t, ell(x1, y1 - .006, Z + .165, .098, .072, .12), .07); t = smin(t, ell(u1, v1 - .006, Q - .06, .118, .086, .13), .07)
        if crop > .5 and Y > 0: t += .0045 * math.exp(-(X / .008) ** 2) * clamp((-Z - .06) * 12, 0., 1.) - .004 * math.exp(-((abs(X) - .042) / .026) ** 2)
        d = t * g; m = SKIN if crop > .5 else JACKET
        h = smin(ell(u1, v1 + .006, Q, .152, .104, .125), ell(abs(u1) - .066, v1 + .048, Q + .03, .078, .072, .085), .05); h = max(h, Q - .095) * g
        if h < d: d = h; m = TROUSER if coat < .5 else JACKET
        q = max(abs(h) - .010, abs(Q - .070 + .12 * U) - .017)
        if q < d: d = q; m = SASH if sash > .5 else TRIM if abs(abs(U) - .0) < .030 and V > 0 else BOOT
        # jacket
        fl = clamp((.145 - Z) / .25, 0., 1.2); jk = ell(x1, y1 + .004, Z - .055, .148 + .012 * fl, .108 + .014 * fl, .27); jk = smin(jk, cap(abs(x1), y1, Z, .02, -.03, .20, .165, -.018, .150, .050, .050), .06); jk = smin(jk, ell(abs(x1) - .060, y1 - .050, Z - .010, .062, .046, .072), .08) if P[D + 21] > .5 else jk
        if crop > .5:
            lo = -.105 + .030 * clamp(-Y * 8, -1., 1.); jk = max(jk, lo - Z); jk = max(jk, -(ell(x1, y1 - .004, Z + .14, .136, .096, .10)))
        else: jk = smin(jk, ell(u1, v1, Q - .06, .150, .115, .24), .10)
        jk += .004 * math.sin(Z * 70 + X * 30) * clamp(-Z * 8, 0., 1.)
        jk *= g; ed = X + .035 + .10 * (Z + .08); mj = TRIM if abs(ed) < .006 and Y > .04 else JACKET
        if jk < d: d = jk; m = mj
        if P[o + oX + 13] > .5 and mj == JACKET: pass
        if coat > .5:
            w = clamp(-(Q - .05) / .85, 0., 1.); q = math.hypot(U, V * 1.15) - (.125 + .15 * w + .012 * w * math.sin(math.atan2(U, V) * 9)); q = max(abs(q) - .008, Q - .12, -.86 - Q, .012 + .05 * w - abs(U) if V > 0 else -1.) * .75
            if q < d: d = q; m = JACKET
        if epa > .5:
            q = box(abs(X) - .185, Y + .015, Z - .185 + .25 * (abs(X) - .185), .058, .050, .010, .006)
            if q < d: d = q; m = EPAU if abs((abs(X) * 60) % 1. - .5) > .16 else JACKET
        if sash > .5:                                                            # from her right shoulder to her left hip
            q = max(abs(jk) - .012, abs(X * .74 - Z * .67 + .045) - .040)
            if q < d: d = q; m = SASH
            q = cyl(X + .085, Z - .03, Y - .125 * gy - .01, .030, .006, .003)
            if q < d and Y > 0: d = q; m = RING
        # collar
        if col > .01 and Z > .08:
            hh = Z - .150; r = math.hypot(X, Y + .012) - (.066 + (.45 if col > .11 else .28) * max(hh, 0.)); top = col + .02 * math.cos(math.atan2(X, Y)) * -1.; op = .012 + .30 * max(hh, 0.) - abs(X); q = max(abs(r) - .005, hh - top, -.03 - hh, op if Y > 0 else -1.) * .8
            if q < d: d = q; m = (TRIM if epa > .5 and hh > top - .016 else JACKET)
            if buc > .5 and Y > 0:
                a = max(abs(X), abs(hh - .035)); q = max(abs(a - .024) - .005, abs(r) - .013)
                if q < d: d = q; m = TRIM
                q = max(abs(X) - .06, abs(hh - .035) - .012, abs(r) - .008)
                if q < d: d = q; m = JACKET
        # neck
        nk = 1e9
        if capn < 2:
            a = o + oHD; hx, hy, hz = P[a] - (.03 * P[a + 6] + .02 * P[a + 9]) * s, P[a + 1] - (.03 * P[a + 7] + .02 * P[a + 10]) * s, P[a + 2] - (.03 * P[a + 8] + .02 * P[a + 11]) * s
            nk = cap(x, y, z, P[jo + 36], P[jo + 37], P[jo + 38], hx, hy, hz, .047 * ga ** .5 * s, .045 * ga ** .5 * s) / s
            if nk < d: d = nk; m = SKIN
            if rings > .5 and Z > .14:
                w = Z * 48; w = abs(w - math.floor(w) - .5); q = max(nk - .010 - .014 * math.sqrt(max(.25 - w * w, 0.)) - .10 * max(.20 - Z, 0.), Z - .425)
                if q < d: d = q * .8; m = RING
        if fla > .5:
            q = ell(U + .22, V - .10, Q + .10, .062, .045, .105); q = min(q, cyl(U + .22, V - .10, Q - .02, .02, .03, .004))
            if q < d: d = q; m = FLASK
            q = max(abs(jk) - .010, abs(X * .74 - Z * .67 - .02) - .014)
            if q < d: d = q; m = BOOT
        best = d * s
    # --- legs
    for k in (0, 1):
        h, kn, a = jo + 9 * k, jo + 9 * k + 3, jo + 9 * k + 6
        q, t = limb(x, y, z, P, h, kn, .082 * gl * s, .056 * gl * s, .004 * s, .3); w = 0. if q > far else .007 * loose * (math.sin(t * 34 + 12 * (x + y)) * clamp(1 - abs(t - .9) * 5, 0., 1.) + math.sin(t * 40) * clamp(1 - t * 5, 0., 1.)); q -= w * s
        if q < best + .04 * s: 
            if q < best: m = TROUSER
            best = smin(best, q, .035 * s)
        q, t = limb(x, y, z, P, kn, a, .056 * gl * s, .042 * gl * s, .014 * gl * s, .28); mm = BOOT
        if q > far: q -= .015 * s
        elif t < .20: q -= (.012 * loose + .006 * math.sin(t * 90) * loose) * s; mm = TROUSER
        else:
            w = t * 8; w = abs(w - math.floor(w) - .5); q -= (.003 + .005 * clamp((w - .18) * 9, 0., 1.)) * s
            if .20 < t < .245: q -= .009 * s; mm = TRIM if capn < .5 else BOOT
        if q < best: best = q; m = mm
        a = o + oFR + 12 * k
        if ln(x - P[a], y - P[a + 1], z - P[a + 2]) - .27 < best:
            q, mm = _foot(x, y, z, P, a, P[D + 16], 1. if capn < .5 else 1.25)
            if q < best: best = q; m = mm
    # --- arms
    for k in (0, 1):
        a, e, w_ = jo + 18 + 9 * k, jo + 21 + 9 * k, jo + 24 + 9 * k; q, t = limb(x, y, z, P, a, e, .054 * ga * s, .043 * ga * s, .004 * s, .3)
        if q < far: q -= .004 * s * math.sin(t * 44 + 20 * z) * clamp(t * 3 - 1.6, 0., 1.)
        q2, t2 = limb(x, y, z, P, e, w_, .044 * ga * s, .031 * ga * s, .006 * s, .25); mm = JACKET
        if q2 < far: q2 -= .004 * s * math.sin(t2 * 40) * clamp(1.4 - t2 * 3, 0., 1.)
        if rings > .5 and t2 > .12: w = t2 * 13; w = w - math.floor(w) - .5; q2 -= (.006 + .012 * math.sqrt(max(.25 - w * w, 0.)) * 1.6) * s; mm = RING if q2 < q else JACKET
        elif t2 > .90: q2 -= .007 * s; mm = JACKET if epa < .5 else (TRIM if t2 < .94 and q2 < q else JACKET)
        q = smin(q, q2, .02 * s)
        if q < best + .03 * s:
            if q < best: m = mm
            best = smin(best, q, .025 * s)
        a = o + oHR + 12 * k
        if ln(x - P[a], y - P[a + 1], z - P[a + 2]) - .21 < best:
            q = _hand(x, y, z, P, a, 1. if k == 0 else -1., P[o + oX + 4 + k], P[o + oX + 6 + k], glo)
            if q < best: best = q; m = GLOVE if glo > .5 else SKIN
    a = o + oHD
    if (P[o + oX + 10] > .5 or P[D + 15] * P[o + oX + 14] > .5) and ln(x - P[a], y - P[a + 1], z - P[a + 2]) - .25 * s < best:
        q, mm = _head(x, y, z, P, o, D)
        if q < best: best = q; m = mm
    if P[o + oX + 11] > .5:
        q, mm = _tool(x, y, z, P, o)
        if q < best: best = q; m = mm
    return best, int(P[o]) + m
@njit(fastmath=True)
def people(x, y, z, P):
    d = 1e9; m = 32
    for i in range(int(P[0])):
        q, mm = person(x, y, z, P, PO + N * i)
        if q < d: d = q; m = mm
    return d, m
def variants(P):
    """the same P with none, the first, the second, all of the people in it (P[1]: how many are left out, so that what stands behind them is found)"""
    n = int(P[0]); V = np.repeat(P[None], 4, 0); V[0, 0] = 0; V[0, 1] = n
    if n == 1: V[2] = V[0]
    if n == 2: V[1:3, 0] = 1; V[1:3, 1] = 1; V[2, PO:PO + N] = P[PO + N:PO + 2 * N]; V[2, PO + N:PO + 2 * N] = P[PO:PO + N]
    return V
@njit(inline='always', fastmath=True)
def _who(x, y, z, dx, dy, dz, D, P, pad):
    """which people a ray from here may touch within D: a row of variants()"""
    n = int(P[0]); k = 0
    for i in range(n):
        o = PO + N * i; a, b, c, r = P[o + 1] - x, P[o + 2] - y, P[o + 3] - z, P[o + 4] + pad; t = clamp(a * dx + b * dy + c * dz, 0., D)
        if (a - dx * t) ** 2 + (b - dy * t) ** 2 + (c - dz * t) ** 2 < r * r: k |= (1 << i) if n == 2 else 3
    return k
@njit(fastmath=True)
def _ray(scene, phase, i, j, W, H, C, V, L, far, amb, eps):
    P = V[3]
    sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n
    t = .02; m = -1; mm = -1; Q = V[_who(C[0], C[1], C[2], dx, dy, dz, far, P, .03)]
    for _ in range(320):
        d, mm = scene(C[0] + dx * t, C[1] + dy * t, C[2] + dz * t, Q)
        if d < eps * t + 1e-5: m = mm; break
        t += d * .82
        if t > far: mm = -1; break
    if m < 0: m = mm
    if m < 0: return -1, 0., 0., -1, 1e9
    x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = max(4e-4, t * eps * 1.5); s = .02 * (1 + min(t, 30) * .3); Q = V[_who(x, y, z, 0., 0., 1., 0., P, s * 6.5)]
    a = scene(x + e, y - e, z - e, Q)[0]; b = scene(x - e, y - e, z + e, Q)[0]; c = scene(x - e, y + e, z - e, Q)[0]; g = scene(x + e, y + e, z + e, Q)[0]; nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n; oc = 0.; w = 1.
    for q in range(1, 5): hh = s * q * 1.6; oc += max(hh - scene(x + nx * hh, y + ny * hh, z + nz * hh, Q)[0], 0.) / hh * w; w *= .6
    ao = clamp(1 - .45 * oc, 0.15, 1.); tone = amb * ao * (.65 + .35 * nz); best = .0; cls = -1
    for l in range(L.shape[0]):
        q = L[l]
        if q[4] <= 0: continue
        if q[0] == 0: lx, ly, lz, D = q[1], q[2], q[3], far * .5; at = 1.
        else:
            lx, ly, lz = q[1] - x, q[2] - y, q[3] - z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D; at = 1. / (1. + (D / q[6]) ** 2); co = -(lx * q[7] + ly * q[8] + lz * q[9])
            if co < q[11]: continue
            if q[10] > q[11]: at *= clamp((co - q[11]) / (q[10] - q[11]), 0., 1.)
        nl = nx * lx + ny * ly + nz * lz
        if nl <= 0: continue
        v = q[4] * at * nl
        if v < .01: continue
        sh = 1.
        if q[12] != -2:
            s = max(.004, 4 * e); ox, oy, oz = x + nx * e * 3, y + ny * e * 3, z + nz * e * 3; Q = V[_who(ox, oy, oz, lx, ly, lz, D, P, .04)]
            for _ in range(90):
                if s > D - q[13]: break
                d, mm = scene(ox + lx * s, oy + ly * s, oz + lz * s, Q)
                if d < .0006 + e * .2:
                    if mm != q[12]: sh = 0.; break
                    d = .02
                if mm != q[12]: sh = min(sh, 26 * d / s)
                s += max(d * .9, .003 + e)
        v *= clamp(sh, 0., 1.) * (.5 + .5 * ao); tone += v
        if v > best: best = v; cls = int(q[5])
    return m, tone, phase(x, y, z, nx, ny, nz, m, P), (cls if best > .3 * tone else -1), t
@njit(parallel=True, fastmath=True)
def trace(scene, phase, W, H, C, V, L, far, amb, eps):
    """burin.trace, faster: a ray that cannot touch somebody does not ask about them, and every second sample each way is worked out from its neighbours where they lie on one smooth surface.
    V: variants(P). A light whose skip is -2 throws no shadows"""
    M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); K = np.full((H, W), -1, np.int8); Z = np.full((H, W), 1e9, np.float32)
    for b in prange((H + 1) // 2):
        j = 2 * b
        for i in range(0, W, 2): M[j, i], T[j, i], F[j, i], K[j, i], Z[j, i] = _ray(scene, phase, i, j, W, H, C, V, L, far, amb, eps)
    for j in prange(H):
        for i in range(W):
            if (i | j) & 1 == 0: continue
            a, c = j & ~1, i & ~1; b, d = min(a + 2, (H - 1) & ~1), min(c + 2, (W - 1) & ~1); m = M[a, c]; ok = M[a, d] == m and M[b, c] == m and M[b, d] == m
            if ok and m >= 0:
                k = K[a, c]; z = Z[a, c]; t0, t1, t2, t3 = T[a, c], T[a, d], T[b, c], T[b, d]; f0, f1, f2, f3 = F[a, c], F[a, d], F[b, c], F[b, d]
                ok = K[a, d] == k and K[b, c] == k and K[b, d] == k and max(t0, t1, t2, t3) - min(t0, t1, t2, t3) < .07 and abs(f1 - f0) < 1.5 and abs(f2 - f0) < 1.5 and abs(f0 + f3 - f1 - f2) < .06 and abs(Z[a, d] + Z[b, c] - z - Z[b, d]) < .004 * z and max(abs(Z[a, d] - z), abs(Z[b, c] - z)) < .02 * z
                if ok: u, v = (i - c) * .5, (j - a) * .5; M[j, i] = m; K[j, i] = k; T[j, i] = (t0 * (1 - u) + t1 * u) * (1 - v) + (t2 * (1 - u) + t3 * u) * v; F[j, i] = (f0 * (1 - u) + f1 * u) * (1 - v) + (f2 * (1 - u) + f3 * u) * v; Z[j, i] = (z * (1 - u) + Z[a, d] * u) * (1 - v) + (Z[b, c] * (1 - u) + Z[b, d] * u) * v
            if not ok: M[j, i], T[j, i], F[j, i], K[j, i], Z[j, i] = _ray(scene, phase, i, j, W, H, C, V, L, far, amb, eps)
    return M, T, F, K, Z
@njit(fastmath=True)
def people_phase(x, y, z, m, P):
    i = (m - 32) // 24; k = (m - 32) % 24; o = PO
    for a in range(int(P[0])):
        if int(P[PO + N * a]) == 32 + 24 * i: o = PO + N * a; break
    if k in (SKIN, SCALP, EYE, WHITE, IRIS, LIP, CAPM, BAND, HAIR):
        X, Y, Z = loc(x, y, z, P, o + oHD)
        if ln(X, Y, Z) < .30: return Z * 560 - Y * 200
    if k in (JACKET, SKIN, TRIM, SASH, EPAU, RING): X, Y, Z = loc(x, y, z, P, o + oCH); return Z * 330 + 60 * abs(X) if k != SASH else (X * .74 - Z * .67) * 700
    if k == GLOVE: return (x + z) * 300
    X, Y, Z = loc(x, y, z, P, o + oPEL); return Z * 300 + Y * 120
# ------------------------------------------------------------------ hair, sash, tags: ribbons and small plates drawn into the passes
@njit(parallel=True, fastmath=True)
def ribbons(M, T, F, K, Z, C, pts, rad, occ, mat, L, amb, nl):
    """pts [n, k, 3] world, rad [n, k] metres, occ [n, k] light left, mat [n]. Tested against depth, and drawn into M T F K Z"""
    H, W = M.shape; n, k = rad.shape; X = np.zeros((n, k)); Y = np.zeros((n, k)); D = np.zeros((n, k)); f = C[12] * W; B = 90
    for i in prange(n):
        for j in range(k):
            a, b, c = pts[i, j, 0] - C[0], pts[i, j, 1] - C[1], pts[i, j, 2] - C[2]; d = a * C[3] + b * C[4] + c * C[5]; D[i, j] = d; d = max(d, .02); X[i, j] = W / 2 + f * (a * C[6] + b * C[7] + c * C[8]) / d; Y[i, j] = H / 2 - f * (a * C[9] + b * C[10] + c * C[11]) / d
    for b in prange(B):
        y0, y1 = b * H // B, (b + 1) * H // B
        for i in range(n):
            for j in range(k - 1):
                if D[i, j] < .05 or D[i, j + 1] < .05: continue
                r0, r1 = rad[i, j] * f / D[i, j], rad[i, j + 1] * f / D[i, j + 1]; r = max(r0, r1) + 1; ja, jb = max(int(min(Y[i, j], Y[i, j + 1]) - r), y0), min(int(max(Y[i, j], Y[i, j + 1]) + r) + 1, y1)
                if ja >= jb: continue
                ux, uy = X[i, j + 1] - X[i, j], Y[i, j + 1] - Y[i, j]; q = ux * ux + uy * uy + 1e-9; l = math.sqrt(q); ia, ib = max(int(min(X[i, j], X[i, j + 1]) - r), 0), min(int(max(X[i, j], X[i, j + 1]) + r) + 1, W); sx, sy = -uy / l, ux / l; ax, ay, az = C[6] * sx - C[9] * sy, C[7] * sx - C[10] * sy, C[8] * sx - C[11] * sy
                for y in range(ja, jb):
                    for x in range(ia, ib):
                        px, py = x + .5 - X[i, j], y + .5 - Y[i, j]; t = (px * ux + py * uy) / q
                        if t > 1 or (t < 0 and px * px + py * py > r0 * r0): continue
                        t = clamp(t, 0., 1.); rr = r0 + (r1 - r0) * t; u = (px * sx + py * sy) / max(rr, .4)
                        if abs(u) >= 1: continue
                        c = math.sqrt(1 - u * u); d = D[i, j] + (D[i, j + 1] - D[i, j]) * t - rad[i, j] * c; sxx, syy = (x + .5 - W / 2) / f, (H / 2 - y - .5) / f; dd = d * math.sqrt(1 + sxx * sxx + syy * syy)
                        if dd >= Z[y, x]: continue
                        nx, ny, nz = ax * u - C[3] * c, ay * u - C[4] * c, az * u - C[5] * c; wx, wy, wz = pts[i, j, 0], pts[i, j, 1], pts[i, j, 2]; o = occ[i, j] + (occ[i, j + 1] - occ[i, j]) * t; tone = amb; best = 0.; cls = -1
                        for h in range(L.shape[0]):
                            w = L[h]
                            if w[4] <= 0: continue
                            if w[0] == 0: lx, ly, lz = w[1], w[2], w[3]; g = ln(lx, ly, lz); at = 1.
                            else:
                                lx, ly, lz = w[1] - wx, w[2] - wy, w[3] - wz; g = ln(lx, ly, lz); at = 1 / (1 + (g / w[6]) ** 2)
                                if -(lx * w[7] + ly * w[8] + lz * w[9]) / g < w[11]: at = 0.
                            v = w[4] * at * max((nx * lx + ny * ly + nz * lz) / g * .8 + .2, 0.); tone += v
                            if v > best: best = v; cls = int(w[5])
                        M[y, x] = mat[i]; T[y, x] = tone * o * (1 - .7 * abs(u) ** 4); Z[y, x] = dd; F[y, x] = i * 2. + u * nl; K[y, x] = cls if best > .3 * tone else -1
def plates(M, T, F, K, Z, cam, polys):
    """polys: [(points [k, 3] world, material, tone)], flat, near or far, tested against depth at their middle"""
    import cv2
    H, W = M.shape; C = cam.row(); f = C[12] * W
    for p, m, tn in polys:
        v = np.asarray(p, float) - C[:3]; d = v @ C[3:6]
        if d.min() < .05: continue
        q = np.stack([W / 2 + f * (v @ C[6:9]) / d, H / 2 - f * (v @ C[9:12]) / d], 1); a = np.floor(q.min(0)).astype(int) - 1; b = np.ceil(q.max(0)).astype(int) + 2; a = np.maximum(a, 0); b = np.minimum(b, (W, H))
        if (b <= a).any(): continue
        k = np.zeros((b[1] - a[1], b[0] - a[0]), np.uint8); cv2.fillPoly(k, [np.round((q - a) * 16).astype(np.int32)], 1, shift=4); s = (slice(a[1], b[1]), slice(a[0], b[0])); g = np.linalg.norm(v, axis=1).mean(); h = (k > 0) & (Z[s] > g - .01); M[s][h] = m; T[s][h] = tn; Z[s][h] = g; K[s][h] = -1; F[s][h] = (np.mgrid[a[1]:b[1], a[0]:b[0]][0] / 7.)[h]
_G = {}
def _alison_hair():
    """roots and rest shapes, in half heads: a bob cut ragged at the jaw, a fringe, one long lock at her left"""
    if 'a' in _G: return _G['a']
    g = np.random.default_rng(5); R, D, Ln, Wd, kind, own = [], [], [], [], [], []; n = 0
    while n < 230:
        v = g.normal(size=3); v /= np.linalg.norm(v); p = v * (.70, .90, .80) + (0, -.13, .27); front = p[1] > .30
        if p[2] < -.15 or (p[1] > .15 and p[2] < .62): continue
        out = v * (1, 1, .6); k = 0
        if front and p[2] > .6: ln_ = g.uniform(.50, .80); d = np.array([p[0] * .3, .55, -.75]); k = 1
        else: ln_ = g.uniform(1.15, 1.6) * (1.05 if p[2] > .5 else .85); d = np.array([math.copysign(.75, p[0]) * min(abs(p[0]) * 2.5, 1), -.40 if p[1] < .2 else .15, -.55])
        R.append(p); D.append(d + g.normal(size=3) * .14); Ln.append(ln_); Wd.append(g.uniform(.055, .105)); kind.append(k); n += 1
    R, D, Ln, Wd = [list(q) for q in (R, D, Ln, Wd)]; lk = 34                                       # strands belong to locks
    for i in range(lk, n): c = int(np.argmin([np.linalg.norm(R[i] - R[j]) for j in range(lk)])); o = R[i] - R[c]; D[i] = D[c] - o * .55 + g.normal(size=3) * .05; own.append(c)
    own[:0] = range(lk)
    for i in range(12): R.append(np.array([-.58, .30, .42]) + g.normal(size=3) * .07); D.append(np.array([-.25, .22, -1.]) + g.normal(size=3) * .05); Ln.append(g.uniform(2.3, 2.8)); Wd.append(.07); kind.append(2); own.append(n)
    _G['a'] = [np.array(q) for q in (R, D, Ln, Wd, kind)] + [(g.uniform(0, 6.283, (len(R), 3)))[own] + g.normal(size=(len(R), 3)) * .22, g.uniform(.7, 1.3, (len(R), 3))[own]]; return _G['a']
def _cloud():
    if 'n' in _G: return _G['n']
    g = np.random.default_rng(8); R, D = [], []
    while len(R) < 260:
        v = g.normal(size=3); v /= np.linalg.norm(v); p = v * (1.30, 1.05, 1.22) + (0, -.62, .60)
        if p[1] > .20 and p[2] < .85: continue
        if p[2] < -.75: continue
        R.append(p); D.append(v)
    _G['n'] = np.array(R), np.array(D), g.uniform(0, 6.283, (260, 3)), g.uniform(.6, 1.15, 260); return _G['n']
def hair(p, hist=None, t=0., float_=1., down=(0, 0, -1), late=.17, key=(-.4, -.6, .6)):
    """-> pts, rad, occ, mat for ribbons(), and plates for the tags. hist(s): the head s seconds ago"""
    who = p['who']; base = 32 + 24 * CAST.index(who); S = .105 * p['s']; k = 12; s = np.linspace(0, 1, k); past = [(hist(late * q ** 1.3) if hist else heads(p)) for q in s]; O = np.array([a[0] for a in past]); X = np.array([a[1] for a in past]); now = p['Hx']; dn = unit(down); dl = now @ dn; key = unit(key); P, R, C, M, pl = [], [], [], [], []
    if who == 'alison' and (p.get('act') is None or not SHARED_HAIR):
        Rt, D, Ln, Wd, kind, ph, fq = _alison_hair(); n = len(Rt); q = Rt.copy(); pts = np.zeros((n, k, 3)); pts[:, 0] = q; sg = np.where(D[:, 2:] < 0, 1, 1)
        for i in range(1, k):
            w = s[i]; nrm = (Rt - (0, -.13, .27)) / (.7, .9, .8) ** np.array(2.); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True); fl = nrm * np.array([1., .75, .55]) * (.35 + .75 * w) + D * (.75 - .25 * w) + np.where(kind[:, None] == 1, np.array([0, .30, .75]) * w, np.array([0, -.15, .55]) * w)
            hg = dl[None] * (.4 + 1.6 * w) + D * (.7 * (1 - w)) + nrm * .25 * (1 - w); d = fl * float_ + hg * (1 - float_) + float_ * .50 * w * np.sin(fq * (t * 1.1 + 3.4 * w) + ph) + (1 - float_) * .06 * np.sin(fq * 3 * w + ph); d /= np.linalg.norm(d, axis=1, keepdims=True); q = q + d * (Ln / (k - 1))[:, None]
            e = (q - (0, -.10, .10)) / (.74, .94, .98); r = np.linalg.norm(e, axis=1, keepdims=True); q = np.where(r < 1, q + e / np.maximum(r, .1) * (1 - r) * .7, q); pts[:, i] = q
        rad = Wd[:, None] * np.interp(s, [0, .3, .75, 1], [.7, 1., .75, .10])[None]; nn = pts - (0, -.13, .1); nn = nn / np.linalg.norm(nn, axis=2, keepdims=True); kl = now @ key; oc = .62 + .42 * np.clip(nn @ kl, -.6, 1) + .16 * np.sin(ph[:, :1] * 5); w = np.einsum('kij,nki->nkj', X, pts) * S + O[None]; P.append(w); R.append(rad * S); C.append(oc); M += [base + HAIR] * n
    if who == 'navigator' and (p.get('act') is None or not SHARED_HAIR):
        Rt, D, ph, Ln = _cloud(); n = len(Rt); pts = np.zeros((n, k, 3)); a = np.cross(D, (.3, .2, .9)); a /= np.linalg.norm(a, axis=1, keepdims=True); b = np.cross(D, a); th = ph[:, 0]
        for i in range(k):
            w = s[i]; r = .26 * Ln * (1 - .45 * w); an = th + (3.5 + 1.8 * np.sin(ph[:, 1])) * w * np.where(ph[:, 2] > 3.14, 1, -1); fl = D * (Ln * w * .85)[:, None] + (a * np.cos(an)[:, None] + b * np.sin(an)[:, None]) * (r)[:, None] + .05 * w * np.sin(t * .9 + ph); pts[:, i] = Rt * .92 + fl * (.6 + .4 * float_) + dl * (.55 * w * (1 - float_))
        rad = .095 * np.interp(s, [0, .4, .8, 1], [.8, 1., .8, .15])[None] * (.7 + .5 * Ln[:, None]); kl = now @ key; oc = np.clip(.60 + .5 * (D @ kl), .25, 1.1)[:, None] * np.interp(s, [0, .5, 1], [.6, .95, 1.1])[None]; w = np.einsum('kij,nki->nkj', X, pts) * S + O[None]; P.append(w); R.append(rad * S); C.append(oc); M += [base + HAIR] * n
        for i, (u, v, sh) in enumerate(TAGS):
            if i == 0 and not p['burnt']: continue
            root = (np.array(u, float) - (0, -.6, .6)) * 1.28 + (0, -.45, .6); o1, x1 = O[-1], X[-1]; r0 = root @ x1 * S + o1; sw = np.array([math.sin(t * 1.3 + i * 2.1), math.cos(t * .9 + i), math.sin(t * 1.1 + i * .7)]) * .45; dr = unit(unit(root - (0, -.5, .3)) @ x1 * float_ + dn * (1 - float_) + sw * .5 * float_ + (O[-1] - O[0]) * 4); l = S * (.42 if i == 0 else .20); r1 = r0 + dr * l
            pl.append(_tag(r1, dr, unit(np.cross(dr, key) + sw * .8), S * v, sh, base + (BURNT if i == 0 else TAG), .18 if i == 0 else .55 + .45 * abs(math.sin(t * 1.7 + i * 1.9)))); c = np.linspace(0, 1, k)[:, None]; P.append((r0 + (r1 - r0) * c)[None]); R.append(np.full((1, k), S * (.030 if i == 0 else .014))); C.append(np.ones((1, k))); M.append(base + (CORD if i == 0 else TAG))
    if who == 'navigator':                                                       # the free end of the sash
        c0 = p['pelvis'] + (np.array([-.15, .03, .04]) * p['s']) @ p['Px']; dr = unit(np.array([-.35, -.45, -.55]) @ p['Px'] * float_ + dn * (1 - float_)); lag = np.array([(hist(.5 * q)[2] if hist else p['chest']) for q in s]) - p['chest']; ac = unit(np.cross(dr, p['Px'][1]))
        for i in range(9):
            o = (i - 4) * .013; w = c0 + dr * (s * .62)[:, None] * p['s'] + lag + ac * (o * (.8 + 1.1 * s))[:, None] + p['Px'][1] * (.030 * np.sin(5 * s - t * 1.6 + i * .5) * s)[:, None]; P.append(w[None]); R.append(np.full((1, k), .0095)); C.append(np.full((1, k), .55 + .3 * math.sin(i * 1.7))); M.append(base + SASH)
    if not P: return None
    return np.concatenate(P), np.concatenate(R), np.concatenate(C), np.array(M, np.int64), pl
TAGS = [((-1.30, .15, .95), .26, 5), ((-1.00, .20, 1.45), .17, 4), ((-.45, .15, 1.85), .18, 6), ((.35, .15, 1.88), .17, 3), ((.95, .22, 1.45), .18, 4), ((1.35, .15, .90), .19, 6), ((1.42, .05, .20), .17, 4), ((-1.42, 0., .20), .17, 3), ((1.25, -.2, -.40), .18, 4), ((-1.25, -.1, -.38), .17, 6), ((0., -.6, 2.0), .18, 4), ((.8, -1.2, 1.4), .18, 6), ((-.8, -1.2, 1.3), .18, 4), ((.0, -1.85, .6), .19, 4), ((.9, -1.5, .1), .17, 3), ((-.9, -1.5, .1), .17, 6)]
def _tag(at, d, x, r, sides, m, tone):
    x = unit(x - d * (x @ d)); y = d
    if sides == 5: q = np.array([(-.25, 0), (.3, .05), (.62, .7), (.40, 1.0), (.55, 1.5), (.05, 1.95), (-.2, 1.6), (-.55, 1.35), (-.5, .7)])
    elif sides == 4: q = np.array([(-.35, 0), (.35, 0), (.35, 1.5), (-.35, 1.5)])
    elif sides == 3: q = np.array([(0, 0), (.65, 1.3), (-.65, 1.3)])
    else: a = np.arange(6) * math.pi / 3; q = np.stack([np.sin(a) * .65, .65 - np.cos(a) * .65], 1)
    return at + (q[:, :1] * x + q[:, 1:] * y) * r, m, tone
def dress(M, T, F, K, Z, cam, who, L, t=0., float_=1., down=(0, 0, -1), key=(-.4, -.6, .6), amb=.12):
    """hair, sash and tags of [(p, hist), ...] into the passes. L: the same lights"""
    for p, h in who:
        if p.get('act') is not None: real(M, T, F, K, Z, cam, p, t, float_, down, key)
        q = hair(p, h, t, float_, down, key=key)
        if q is None: continue
        pts, rad, occ, mat, pl = q; ribbons(M, T, F, K, Z, cam.row(), pts, rad, occ, mat, np.asarray(L, float), amb, 1.0); plates(M, T, F, K, Z, cam, pl)
    for i in range(4):                                                          # eyes and what shines by itself
        b = 32 + 24 * i; T[M == b + WHITE] = np.maximum(T[M == b + WHITE], .62); T[M == b + IRIS] = np.maximum(T[M == b + IRIS], .6)
@njit(parallel=True, fastmath=True)
def _edge_light(M, T, K, Z, C, dx, dy, dz, pw, reg, hard, near, reach):
    H, W = M.shape; f = C[12] * W; o = np.zeros((H, W), np.float32); a = max(1, W // 1300)
    for j in prange(a, H - a):
        for i in range(a, W - a):
            m = M[j, i]
            if m < 32: continue
            z = Z[j, i]; l, r_, u, d = z - Z[j, i - a], Z[j, i + a] - z, z - Z[j - a, i], Z[j + a, i] - z; lim = z * .05; gx = l if abs(l) < abs(r_) else r_; gy = u if abs(u) < abs(d) else d
            if abs(gx) > lim or abs(gy) > lim: continue
            q = a * z / f; nx, ny, nz = -gx / q, gy / q, 1.; n = ln(nx, ny, nz); nx /= n; ny /= n; nz /= n                    # right, up, towards us
            ex, ey, ez, g = dx, dy, dz, 1.
            if near:                                                             # d is a point (right, up, away): the edge faces it, and it fades with distance
                px, py = (i + .5 - W / 2) / f * z, (H / 2 - j - .5) / f * z; ex, ey, ez = dx - px, dy - py, z - dz; q = ln(ex, ey, ez) + 1e-6; ex /= q; ey /= q; ez = ez / q * .4; g = clamp(2 - q / reach, 0., 1.)
            v = nx * ex + ny * ey + nz * ez; o[j, i] = g * pw * clamp((v - hard) / (1 - hard) * 1.6, 0., 1.)
    for j in prange(H):
        for i in range(W):
            if o[j, i] > 0:
                if o[j, i] > T[j, i] and reg >= 0: K[j, i] = reg
                T[j, i] = max(T[j, i], o[j, i])
def edge_light(M, T, F, K, Z, cam, d, power=.95, reg=9, hard=.45):
    """a hard edge of light on people only, from direction d (picture's right, up, towards us; mostly from the side and a little behind: (.9, .3, -.3)). No shadows. For a dark figure on a dark ground"""
    d = unit(d); _edge_light(M, T, K, Z, cam.row(), d[0], d[1], d[2], power, reg, hard, False, 1.)
def edge_at(M, T, F, K, Z, cam, p, reach=1., power=.97, reg=12, hard=.35):
    """the same from a small light at a point of the world: the edge is on whichever side of each body faces it, whole up to reach metres, gone at twice that"""
    v = np.asarray(p, float) - cam.eye; _edge_light(M, T, K, Z, cam.row(), v @ cam.r, v @ cam.u, v @ cam.f, power, reg, hard, True, reach)
SHARED_HAIR = True                                                              # a real face brings the hair of common/act.py with it. False: this module's own, as on the simple heads
ACT = dict(alison=128, navigator=144)                                          # where the real heads' materials are
def real(M, T, F, K, Z, cam, p, t, float_, down, key):
    import act as A; old = dict(A.SLOT); a = dict(p['act']); kw = {k: a.pop(k) for k in ('kp', 'fill', 'fp', 'amb', 'light', 'rim', 'soft', 'key') if k in a}; X = p['Hx']; tc = unit(cam.eye - p['H']); kw.setdefault('key', tuple(unit(X[1] * .8 + tc * .55 + X[2] * .5))); a.setdefault('time', t); a.setdefault('burnt', p['burnt'])
    if float_ < 1: a.setdefault('fall', 1 - float_); a.setdefault('down', tuple(X @ unit(down)))
    try: A.SLOT.update(ACT); A.put(M, T, F, K, Z, cam, p['who'], p['H'] + X[1] * .058 * p['s'], A.pose(**a), facing=X[1], up=X[2], key=kw.pop('key'), coat=False, scale=p['s'], **kw)
    finally: A.SLOT.update(old)
def heels(P, M, T):
    """the plates under the heels, and the baton's rod, shine as much as they are told to"""
    for i in range(int(P[0])):
        o = PO + N * i; q = M == int(P[o]) + MAG
        if q.any(): T[q] = np.clip(.05 + .9 * max(P[o + oX + 8], P[o + oX + 9], P[o + oX + 12]), 0, .999)
def picture(scene, phase, cam, P, L, who, mine, W, H, ss=2, t=0., far=60., amb=.08, own=(), pitch=6.6, sky=None, over=None, float_=1., down=(0, 0, -1), key=(-.4, -.6, .6), raw=False, rims=()):
    """one frame. rims: [(direction, power, register, hardness), ('at', point, reach, power, register), ...] for edge_light and edge_at. sky(M, T, F, K, Z, cam) fills what was not hit (M < 0); over(img, Z, cam) draws on the linear picture before it is made small. Both may be None"""
    w, h = W * ss, H * ss; L = np.array(L, float); M, T, F, K, Z = trace(scene, phase, w, h, cam.row(), variants(P), L, far, amb, .5 / cam.mm * 36 / w); heels(P, M, T); [(edge_at(M, T, F, K, Z, cam, *q[1:]) if isinstance(q[0], str) else edge_light(M, T, F, K, Z, cam, *q)) for q in rims]; dress(M, T, F, K, Z, cam, who, L, t, float_, down, key)
    if sky: sky(M, T, F, K, Z, cam)
    RA, NR, OW = ramps(mine, own); img = burin.engrave(M, T, F, K, RA, NR, OW, pitch * ss * W / 1920, .10, burin.LIN)
    if over: over(img, Z, cam)
    return img if raw else burin.down(img, ss)
# ------------------------------------------------------------------ a walk in magnet heels
def walk(t, step=.62, T=.92, lead=0., sway=1., float_arms=1., who='alison'):
    """t seconds, T seconds a step -> dict for pose(), and how far along y she has got. One heel always holds. The foot peels off (heel last to let go), passes, lands heel first and is caught; the body hangs back from the holding foot, then swings over it"""
    from ease import sm
    w_ = WHO[who]; hh = (w_['thigh'] + w_['shin'] + w_['ankle']) * .985; ax_ = w_['shw'] + .13; u = t / T + lead; n = math.floor(u); f = u - n; R = n % 2 == 0                # in step n the right foot swings when n is even; the left holds
    lift = sm(.16, .74, f); y0, y1 = (n - 1) * step, (n + 1) * step; hold = n * step        # the holding foot is at n*step
    e = sm(.10, .80, f); ys = y0 + (y1 - y0) * lift; zs = .165 * math.sin(math.pi * clamp((f - .14) / .62, 0., 1.)) ** .9; pit = 38 * sm(.02, .24, f) * (1 - sm(.26, .52, f)) - 22 * sm(.50, .70, f) * (1 - sm(.80, .92, f)); land = sm(.76, .80, f)
    prog = hold - step * .5 + step * (.10 * f + .90 * sm(.0, 1., f) if False else (f + .13 * math.sin(2 * math.pi * f + math.pi)))      # slow while the heel sticks, quick as she falls onto the next
    back = -.055 * math.sin(2 * math.pi * f); side = (-1 if R else 1) * math.sin(math.pi * f) * .052 * sway; hz = -.030 + .030 * math.sin(math.pi * f) ** 1.2 - .022 * math.exp(-((f - .90) / .08) ** 2)
    ph = (1 if R else -1) * math.cos(math.pi * f); sw = {'y': ys, 'z': zs, 'p': pit}; hy = prog + back; late = (1 if R else -1) * math.cos(math.pi * (f - .22)); sd = (-1 if R else 1) * math.sin(math.pi * f)
    fs = lambda g: (g * (w_['hipw'] - .023), ys - prog, zs, 6, pit) if (g > 0) == R else (g * (w_['hipw'] - .023), hold - prog, 0., 8, 30 * sm(.86, 1., f) * 0)
    gr = lambda g: ((1 - sm(.10, .15, f)) + land) if (g > 0) == R else 1.
    flash = math.exp(-((f - .82) / .05) ** 2) if f > .77 else math.exp(-((f + .18) / .05) ** 2)
    d = dict(hips=(side, back, hz), pelvis=(-11 * -ph, 4, 6.5 * sd * sway), chest=(-9 * late, 7 + 6 * math.sin(2 * math.pi * f), -4 * sd * sway), head=(3 * late, 1 - 3 * math.sin(2 * math.pi * (f - .1)), 2 * sd), footr=fs(1), footl=fs(-1), kneer=(.05, 1, 0), kneel=(-.05, 1, 0),
             handr=(ax_ + .05 * float_arms, .06 + .20 * late, hh - .06 + .05 * float_arms + .03 * abs(late)), handl=(-ax_ - .05 * float_arms, .06 - .20 * late, hh - .06 + .05 * float_arms + .03 * abs(late)), elbr=(.7, -1, .1), elbl=(-.7, -1, .1), curlr=.30, curll=.30, gripr=.55 * gr(1) + .45 * flash * R, gripl=.55 * gr(-1) + .45 * flash * (not R))
    return d, prog
