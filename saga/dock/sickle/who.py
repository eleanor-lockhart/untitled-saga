"""The Anarchist in my shots: poses of their own, and their coat hung for them (once, into cache/).   LIFT: the lamp lifted before the face, right hand. ALONG: walking, the lamp held out in the left hand. TEMPLE: the same, the right hand at the mended brow.   out/dock/slot .venv/bin/python saga/dock/sickle/who.py  bakes them"""
import sys, pathlib; HERE = pathlib.Path(__file__).resolve().parent
if __name__ == '__main__': sys.path[:0] = [str(HERE), str(HERE.parent / 'common'), str(HERE.parent), str(HERE.parents[1] / 'kit'), str(HERE.parents[1])]
import old; old.use('shift/window')
import cast
cast.HERE = HERE
import pilot_body as _b, figure as _f
_posed = cast.posed
def posed(pose, look=(0, 0, 0), breath=0., sway=0., shake=(0, 0), hands=('wrap', 'wrap'), arml=(0, 0, 0), armr=(0, 0, 0)):
    """cast's, and the hand goes along with its wrist (there it stays behind)"""
    P, mesh = _posed(pose, look, breath, sway, shake, hands, arml, armr); d = cast._pose(pose)
    for off, e, w, o, h, right in ((armr, _b.ELR, _b.WRR, _b.HAR, 'handr', True), (arml, _b.ELL, _b.WRL, _b.HAL, 'handl', False)):
        if any(off): a = dict(f=P[w:w + 3] - P[e:e + 3], n=(1 if right else -1, .2, 0)); a.update(d[h]); q = _b.hand(P[w:w + 3], right=right, **a); P[o:o + len(q)] = q
    return P, mesh
cast.posed = posed
G = dict(curl=(.95, 1.1, .7), step=.03, thumb=(.4, .7, .7)); S, H = cast.POSES['STAND'], cast.POSES['HOLD']
LIFT = {**H, 'che': (6, 9, 6), 'look': (0, -2, -3), 'wr': (-.170, -.450, 1.560), 'poler': (-.7, .4, -.8), 'handr': dict(f=(.25, -.92, .30), n=(.95, .25, -.1), **G), 'cuffs': 1}
ALONG = {**S, 'pel': (4, -4, -4), 'che': (0, 12, 4), 'look': (6, -6, -2), 'wl': (.300, -.400, 1.260), 'polel': (.7, .3, -.6), 'handl': dict(f=(-.10, -.98, .12), n=(-.95, .10, -.1), **G), 'wr': (-.335, -.090, .930)}
def _raise(e, wr, elbow, f, n, c): return {**ALONG, 'che': (-16 * e, 12, 4), 'shr': (0, -.02 * e, .02 * e), 'wr': wr, 'poler': elbow, 'handr': dict(f=f, n=n, curl=(c, c * 1.4, c), step=.06, thumb=(.30, .86, .38)), 'cuffs': 1}      # the hand goes on where the forearm points, 8 degrees off at most: the cuff reaches 5 cm over the wrist, and a hand that is bent in it comes out of its side
_R = [_raise(.25, (-.353, -.300, 1.042), (-.414, .850, -.326), (.027, -.834, -.551), (.939, .211, -.272), .30), _raise(.5, (-.310, -.415, 1.251), (-.505, .537, -.675), (.224, -.966, .132), (.970, .207, -.131), .24), _raise(.75, (-.247, -.362, 1.470), (-.578, .020, -.816), (.471, -.508, .722), (.764, .644, -.045), .17)]      # the forearm goes first, then the upper arm
TEMPLE = _raise(1., (-.223, -.282, 1.582), (-.567, -.392, -.725), (.536, -.016, .844), (.463, .841, -.279), .1)      # the elbow before them and open by 50 degrees: with the wrist close by the shoulder the sleeve was one flat flap
def _by(p, *w): return {**p, 'via': [{k: v for k, v in q.items() if k != 'cuffs'} for q in w]}                                # hung on the way the arm really goes: straight from the hip to the brow it would shut the elbow on its own cloth
PEER = {**H, 'pc': (0, .10, .930), 'pel': (4, 24, -4), 'che': (4, 50, 3), 'neck': (0, 26, -3), 'look': (0, -4, -4), 'wr': (-.400, -.760, 1.500), 'poler': (-.8, .1, -.7), 'wl': (.300, -.640, 1.075), 'polel': (.8, .2, -.5), 'handr': dict(f=(.10, -.96, .22), n=(.95, .15, -.1), **G), 'handl': dict(f=(-.12, -.95, -.10), n=(-.1, -.1, -.98), curl=(.25, .30, .20), step=.04, thumb=(.6, .4, .3)), 'cuffs': 1}      # bent over a high sill, the lamp put in first, the left hand on the edge
TO = [ALONG, _R[0], _by(_R[1], _R[0]), _by(_R[2], *_R[:2]), _by(TEMPLE, *_R)]
ON = dict(f=(.72, -.64, -.14), n=(-.06, .04, -.98), curl=(.30, .42, .30), step=.04, thumb=(.7, .5, .2))
BY = {**H, 'pel': (6, 0, -6), 'che': (14, 13, 3), 'neck': (10, 27, -2), 'look': (34, -20, -3), 'wr': (-.040, -.500, 1.330), 'poler': (-.80, .20, -.65), 'handr': dict(f=(.30, -.93, .05), n=(.90, .30, -.10), **G), 'wl': (.310, -.100, .935), 'polel': (.80, .50, -.30), 'cuffs': 1}             # beside the seat, which is on their left; the lamp between them; the left arm down
LAID = {**BY, 'wl': (.580, -.220, 1.632), 'polel': (.35, .45, -.85), 'handl': ON, 'shl': (0, 0, .02)}                                   # the left hand out sideways, on the top of its back
CALL = {**LAID, 'pc': (.024, -.105, .962), 'pel': (42, 4, -4), 'che': (84, 14, 2), 'neck': (44, -18, -2), 'look': (32, 14, -3), 'shr': (.081, -.059, .045), 'wr': (.424, -.538, 2.000), 'poler': (-.50, .50, -.90), 'handr': dict(f=(.62, -.50, .32), n=(.30, -.10, -.95), **G)}           # what every worker did who said it: the lamp high and at arm's length. Side-on, so that the arm does not cross the mask; the left hand stays where it lies
RAISE = [LAID, *({**cast.blend(LAID, CALL, q), 'cuffs': 1} for q in (.27, .52, .77)), CALL]
def _up(q, wl, f, n, c): return {**cast.blend(BY, LAID, q), 'wl': wl, 'handl': dict(f=f, n=n, curl=(c, c * 1.3, c), step=.04, thumb=(.65, .5, .3)), 'cuffs': 1}
UP = [BY, _up(.30, (.345, -.250, 1.170), (.26, -.86, -.42), (-.60, .15, -.78), .50), _up(.62, (.362, -.290, 1.470), (.24, -.92, -.30), (-.35, .15, -.92), .46), _up(.92, (.525, -.232, 1.728), (.64, -.70, -.32), (-.12, .20, -.96), .36), LAID]                # up beside the back, the wrist first; a hand's breadth above it; down
def _step(p):
    """walking, the lamp held out in the right hand. p: 0..1, two steps; at 0 the right foot comes down, at .5 the left"""
    from math import sin, cos, pi
    c, s = cos(2 * pi * p), sin(2 * pi * p); d = dict(H); feet = []
    for q in (p % 1., (p + .5) % 1.):                                                        # each foot: half of the time it stands and the body goes over it, half of the time it swings
        if q < .5: a = q / .5; k = max(a - .72, 0.) / .28; feet.append((-.31 + .62 * a, .105 + .055 * k, 26 * k - 12 * max(1 - a / .18, 0.)))
        else: a = (q - .5) / .5; e = a * a * (3 - 2 * a); feet.append((.31 - .62 * e, .105 + .055 * (1 - a) + .085 * sin(pi * a) ** 1.3, 26 * (1 - a) + 10 * sin(pi * a) - 12 * a ** 3))
    (yr, zr, tr), (yl, zl, tl) = feet
    d.update(pc=(-.018 * s, .0, .946 + .026 * s * s), pel=(6 * c, 3, 2.5 * s), che=(-4 * c, 9, -1.5 * s), neck=(0, 22, 0), look=(0, -8, 0), footr=(-.085, yr, zr), footl=(.085, yl, zl), toer=-7, toel=7, kneer=(-.12, -1, 0), kneel=(.12, -1, 0), tipr=TIP * tr, tipl=TIP * tl, wr=(-.185, -.445 + .012 * c, 1.300 + .008 * s * s), poler=(-.8, .2, -.65), handr=dict(f=(.10, -.96, .10), n=(.95, .15, -.1), **G), wl=(.310, -.040 - .165 * c, .950 + .025 * c * c), polel=(.75, .7, 0), handl=dict(f=(-.02, -.30 - .25 * c, -.92), n=(-1, .1, 0)), cuffs=1); return d
TIP = -1.
GAIT = [_step(k / 8) for k in range(8)]
MID = {**cast.blend(GAIT[2], BY, .5), 'footr': (-.10, -.06, .125), 'footl': (.12, -.02, .115), 'cuffs': 1}                       # from the walk to standing
def joint(pose, name, at=(0, 0, 0), yaw=0., off=(0, 0, 0)):
    """where a joint of a drawing is in the world, without drawing it. off: arml or armr, if the arm is moved"""
    import numpy as np, math
    i = dict(handr=_b.WRR, handl=_b.WRL, head=cast.HED, footr=_b.ANR, footl=_b.ANL)[name]; a = math.radians(yaw) + math.pi; c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]]) @ (cast.dressed(pose)['P'][i:i + 3] + np.asarray(off, float)) + np.asarray(at, float)
MENDED = ((-.806, .387, .106), (-.715, .545, .232))      # the outer end of the mend on their brow and a sixth of the way in, in skull units, a finger's thickness off it
def feel(pose, s, look=(0, 0, 0), breath=0.):
    """armr for the fingertips to be on the mend, s 0..1 along it, while the head turns and nods under them"""
    import numpy as np
    m, l = cast.dressed(pose)['P'], cast._pose(pose)['look']; c, h, R = m[cast.C7:cast.C7 + 3] + (0, 0, .05), m[cast.HED:cast.HED + 3], cast._axes(l[0] + look[0], l[1] + look[1], l[2] + look[2]); a, b = np.array(MENDED); w = cast.dressed(TO[-1])['P'][_b.HAR + 4:_b.HAR + 84].reshape(-1, 8)
    return tuple(c + (h - c) * .45 + R.T @ m[cast.HM:cast.HM + 9].reshape(3, 3) @ (h - c) * .55 + (0, 0, breath * .0085) + cast.SK * ((a + (b - a) * s) @ R) - (w[6, 3:6] + w[9, 3:6]) / 2)
def between(row, t):
    """a drawing between those of a row that have been hung, t 0..len-1. Cloth, bones and hands go straight from one to the next (so the next must not be far)"""
    import numpy as np
    t = min(max(t, 0.), len(row) - 1.); i = min(int(t), len(row) - 2); t = round(t - i, 3)
    if t <= 0: return row[i]
    if t >= 1: return row[i + 1]
    a, b = row[i], row[i + 1]; d = {**cast.blend(*({k: v for k, v in q.items() if k != 'via'} for q in (a, b)), t), 'between': (i, t, str(a.get('wr')) + str(b.get('wr')) + str(b.get('wl')) + str(b.get('footr')))}; key = cast.hashlib.md5((repr(sorted(cast._pose(d).items())) + repr(cast.WEAR) + repr(cast.LATE) + 'v3').encode()).hexdigest()[:12]
    if key in cast._mem: return d
    A, B = cast.dressed(a), cast.dressed(b); o = np.empty(len(A['f']), np.int64); o[np.lexsort(A['f'].T)] = np.lexsort(B['f'].T); assert (B['f'][o] == A['f']).all(); m = dict(A); m['v'] = A['v'] * (1 - t) + B['v'] * t; n = A['n'] * (1 - t) + B['n'][o] * t; m['n'] = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9); P = A['P'] * (1 - t) + B['P'] * t
    for k in (cast.HM, _f.PELF, _f.CHEF): u, _, v = np.linalg.svd(P[k:k + 9].reshape(3, 3)); P[k:k + 9] = (u @ v).ravel()
    for k in (_b.FR, _b.FL) if hasattr(_b, 'FR') else (_f.FR, _f.FL): P[k:k + 2] /= np.linalg.norm(P[k:k + 2])
    m['P'] = P
    for k in [k for k in cast._mem if str(k).startswith('~')][:-1]: del cast._mem[cast._mem.pop(k)]
    cast._mem[key] = m; cast._mem['~' + key] = key; return d
if __name__ == '__main__':
    import numpy as np, cv2, burin; from burin import Cam, light
    R = []
    for p in ((PEER,) if 'peer' in sys.argv else (LIFT, *TO[1:])):
        for cam in (Cam((-2.6, 0, 1.45), (0, -.15, 1.35), 50), Cam((-2.1, -1.7, 1.45), (0, -.15, 1.35), 50)): R.append(cast.show(cast.person(cam, 480, 480, pose=p, yaw=180., lights=[light(1, (-.2, -.75, 1.35), 1.6, 15, 1.2), light(0, (-.8, -.5, .5), .6, 10)])))
    p = HERE.parents[2] / ('out/dock/wip/sickle/who%s.png' % ('_peer' if 'peer' in sys.argv else '')); cv2.imwrite(str(p), np.vstack([np.hstack(R[k:k + 2]) for k in range(0, len(R), 2)])[..., ::-1]); print(p)
