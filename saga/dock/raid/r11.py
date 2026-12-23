"""R11, R12: near, level: on this seam everything turns. The shadow of a hand comes over it, then the hand: a black glove, and in it, by its bar, the charge. It is set over the seam, its claws bite, the key goes round a quarter, twelve ticks burn, and each bolt head that goes by is white for a moment. Later, the same frame, their lamp gone: two ticks, one, none."""
from rk import *
from clock import cue, FPS
import seam as SE, hnd as HD
import boom as X
CHG, GLV, SLV = 30, 160, 60                                                                              # where the materials of the charge, the glove and its sleeve begin
CAMN = Cam((-.84, -3.05, -.03), (.0, 0, -.030), 36 * 3.16 / 1.04)
YC, ZC = -.0265, SE.ZC                                                                                    # its foot lies on the two lips
SETN = {SE.STILL_: ([0, 0, 1, 2, 2, 3], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14]), SE.LIP: ([0, 1, 2, 3, 8, 9], [0, 1, 2, 14, 14], [0, 1, 2, 14, 15]), SE.TURNS: ([0, 0, 1, 2, 3, 8], [0, 1, 2, 14, 14], [0, 1, 2, 14, 15]), SE.BOLT: ([0, 0, 1, 2, 3, 8, 9, 10], [0, 0, 1, 2, 14, 14], [0, 0, 1, 2, 14, 15]), SE.GLOW: ([0, 14, 15], [0, 14, 15], [0, 14, 15]), SE.PAD: ([0, 0, 1, 2, 3, 8], [0, 1, 2, 14, 14], [0, 1, 2, 14, 15]), SE.JOINT: ([0, 0, 0],) * 3}
CHR = {CHG + SE.CASE: ([0, 1, 8, 9, 10, 10], [0, 1, 8, 9, 14], [0, 1, 8, 9, 15]), CHG + SE.FOOT: ([0, 0, 0, 1, 8], [0, 0, 1, 14], [0, 0, 1, 14]), CHG + SE.KEY: ([0, 0, 0, 1, 8], [0, 0, 1, 14], [0, 0, 1, 14]), CHG + SE.CLAW: ([0, 1, 8, 9, 10, 10], [0, 1, 8, 14], [0, 1, 8, 15]), CHG + SE.TON: ([0, 10, 10],), CHG + SE.TOFF: ([0, 0, 1, 1, 8],)}
GLR = ([0, 0, 1, 2, 8, 9], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14]); GLOVE = {GLV + k: GLR for k in range(5)}; GLOVE[SLV] = ([0, 0, 0, 1, 1, 8], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14])
SHADOW, THERE, SET_, BITE, KEY, LIT = .03, .50, .84, 1.04, 1.44, 1.74                                     # seconds: earlier than the first clock had them, so that the whole ring of light has a second to itself before the first tick goes (cue first_tick)
TIP, HOLD = 60., 26.                                                                                      # how it is carried: how far its crown hangs down, how the bar lies in the hand (degrees)
V = SE.SP * 3                                                                                             # one bolt head every eight frames
def gone(t): return .05 + V * t
def key_of(t):
    """how far the key is turned, degrees clockwise. It is carried with the bar level, wound back while it is set, then turned a quarter; the hand leans in first and goes a little too far"""
    return HOLD + (-45 - HOLD) * sm(THERE + .08, SET_ + .06, t) - 7 * sm(KEY - .22, KEY - .10, t) * (1 - sm(KEY - .08, KEY, t)) + 90 * sm(KEY - .12, KEY + .13, t) + 6 * math.sin(math.pi * min(max((t - KEY - .09) / .20, 0.), 1.))
@njit(parallel=True, fastmath=True, cache=True)
def seamlight(M, Z, A, C, W, H, L):
    """the warm light in the seam, on the two lips beside it"""
    for j in prange(H):
        for i in range(W):
            m = M[j * 2, i * 2]
            if m < SET or m >= SET + 6: continue
            u, v = (i * 2 + .5 - W) / (2 * W), (H - j * 2 - .5) / (2 * W); dx = C[3] * C[12] + C[6] * u + C[9] * v; dy = C[4] * C[12] + C[7] * u + C[10] * v; dz = C[5] * C[12] + C[8] * u + C[11] * v; n = ln(dx, dy, dz); t = Z[j * 2, i * 2] / n; x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; p = math.hypot(x, z + SE.RAD) - SE.RAD
            e = .80 * math.exp(-(p / .0115) ** 2) * (1. if y < -.020 else .5)
            if e > .06: L[j, i, 1] += e
def lamps_near(burn, white=1.):
    """white: how near their lamp is (1; when they have gone, little)"""
    q = [flame((-.52, -1.30, -1.02), 3.5 * white, .98, 0, size=.03), wash((1.3, -.50, .95), .85, .9, E_, wrap=.0), wash((-.62, -1.25, .55), .66 * (.25 + .75 * white), 1.6, only=7, wrap=.05), wash((-.60, -1.1, .50), 1.15, .8, only=8, wrap=.0), wash((-.5, -1.1, .3), .6, .8, only=9, wrap=.0)]      # their lamp, from below; the dock's, from above on the right; and what the two show of the bone and of the glove
    if burn: q += [wash((0, -.115, ZC + .10), 3.4 * (.45 + .55 * burn / 12), .085, wrap=.25)]              # the ticks
    return q
def seams(P, cam):
    """the sewn lines of the glove, drawn on the page: along the side of each finger, and three down the back of the hand. P: the hand's own numbers"""
    s, L = P[12], []; g = lambda x, y, z: P[0:3] + s * (x * P[3:6] + y * P[6:9] + z * P[9:12])
    for i in range(5):
        q = [HD.HN.where(P, i, k) for k in range(4)]; r = np.array([.0118, .0114, .0104, .0060] if i < 4 else [.0150, .0126, .0114, .0070]) * s * 1.24
        for k in range(3 if i < 4 else 2):
            o, e = q[k + (i == 4)], q[k + 1 + (i == 4)]; d = (e - o) / (np.linalg.norm(e - o) + 1e-9); c = cam.eye - (o + e) / 2; c = c - d * (c @ d); c /= np.linalg.norm(c); c = c * math.cos(.75) + np.cross(d, c) * math.sin(.75) * (1 if i < 4 else -1); L.append((o + c * r[k + (i == 4)], e + c * r[k + 1 + (i == 4)] * (1 if k < 2 else .8), 2.6, 2.6))
    for x, y in ((.0170, .080), (-.0040, .083), (-.0245, .077)): L.append((g(x, y, -.0180), g(x * .82, .038, -.0190), 2.8, 1.6))
    return L
def near(t, W, H, first, last, hand=None, charge=True, at=None, R=None, claws=0., key=45., bite=1., white=1., cam=CAMN, after=None, wall=SE.trace_seam, shade=None):
    G = stage(W, H, cam, wall, [gone(t), bite], (-1.3, -.12, -.9), (1.3, .12, .9)); caps = []; at = np.array([0, YC, ZC]) if at is None else np.asarray(at, float); R = np.eye(3) if R is None else R; Ph = None
    if charge: SE.put_charge(G, cam, at, R, key, claws, (first, last), CHG, 7); u = -R[1]; caps.append([*(at + u * .03), *(at + u * .10), .125, .070, 7])
    if hand is not None:
        k, sh, wr, el = hand; Ph = HD.put_hand(G, cam, GLV, 8, cuff=.052, **{**k, 'shape': sh}, wrap=0., thick=1.24, scale=1.12, fore=el - wr, forelen=.05); G.M[(G.M >= GLV) & (G.M < GLV + 5)] = GLV + HD.HN.CLOTH
        f = (el - wr) / np.linalg.norm(el - wr); a = wr + f * .070; G.add(SE.trace_slv, cam, np.array([*a, *el, .058, .088]), tuple(np.minimum(a, el) - .13), tuple(np.maximum(a, el) + .13), base=SLV, owner=9)
        if shade: k, _, wr, el = shade; a = wr + (el - wr) / np.linalg.norm(el - wr) * .070                # (its shadow may lag behind it)
        caps += [[*wr, *(wr + np.asarray(k['f']) * .10), .045, .045, 8], [*a, *el, .058, .088, 9]]
    def over(L): seamlight(G.M, G.Z, G.A, cam.row(), W, H, L)
    return finish(G, cam, [], lamps_near(last - first, white), {**{SET + m: r for m, r in SETN.items()}, **CHR, **GLOVE}, amb=.06, rimk=.9, caps=caps, lit={SET + SE.GLOW: .80, CHG + SE.TON: .999}, over=over, after=(lambda img, Z: after(img, Z, Ph)) if after else None, blur=.5)
SPARK = [X.sparks(31 + i, 3, BITE, (x, -.04, z), (.6, 1.7), (.10, .22), .007, (math.cos(a) * .9, -.8, math.sin(a) * .9 + .15), 55) for i, (a, (x, z)) in enumerate(zip(SE.GAM, SE.BITES))]
def carried(t):
    """-> where the middle of its foot is, its axes, 0..1 how far it has been turned to the steel"""
    come = min(max((t - SHADOW) / (THERE - SHADOW), 0.), 1.); come = 1 - (1 - come) ** 1.7; turn = sm(THERE + .05, SET_ + .02, t); off = np.array([.16, -.50, -.70]) * (1 - come) + np.array([.030 - .02 * turn, -.42, .020]) * come; off = off * (1 - turn) + (0, 0, .03 * math.sin(math.pi * turn))
    a = math.radians(TIP * (1 - turn)); return np.array([0, YC, ZC]) + off, np.array([[1, 0, 0], [0, math.cos(a), math.sin(a)], [0, -math.sin(a), math.cos(a)]]), turn
def R11(t, W, H):
    t2 = two(t); at, R, turn = carried(t2); key = key_of(t2); shut = 0. if t < BITE else .55 if t < BITE + 1 / FPS else 1.; claws = 1 - shut; bite = 0. if shut < 1 else 1.
    ft = cue('first_tick'); on = int(round(12 * min(max((t - LIT) / .17 + .1, 0.), 1.))) if t >= LIT else 0; first = 0 if on < 12 or t < ft else 1 + int((t - ft) * 3 + 1e-6)
    if BITE <= t < BITE + 3.5 / FPS: at = at + np.array([0, (.004, -.003, .001, 0)[int((t - BITE) * FPS + 1e-6)], 0])
    # the hand is on the bar of the key; it turns with it, lets go, and leaves the way it came
    hand = shade = None; leave, open_ = sm(KEY + .28, KEY + .80, t2), sm(KEY + .18, KEY + .36, t2)
    if t2 > SHADOW - .10 and leave < .995:
        k = math.radians(key); u = np.array([-math.cos(k), 0, math.sin(k)]) @ R; n = np.array([0, 1., 0]) @ R; bar = at + np.array([0, -SE.HB, 0]) @ R
        def pose(leave):
            go = np.array([.16, -.34, -.86]) * leave ** 1.25 + np.array([0, -.05, 0]) * open_; h = HD.HN.on_bar(bar + go, u, n, r=.0150, right=True); s = HD.HN.blend(h.pop('shape'), HD.WIDE, .55 * open_); wr = h['at']; return h, s, wr, wr + np.array([.13, -.20, -.42]) + np.array([.05, -.05, 0]) * (1 - turn)
        hand = pose(leave); q = t * FPS - 46
        if q > .5: shade = pose(.3215 + .080 * q - .0020 * q * q)                                         # the arm is out of the picture at frame 48; its shadow slides out after it, down and to the right, a little in every frame until 52
    sx, sy = (0, 0) if not BITE <= t < BITE + 3.5 / FPS else ((3, 5), (-2, -3), (1, 1), (0, 0))[int((t - BITE) * FPS + 1e-6)]; s = 1.04 / 1920; o = np.array([sx * s, 0, sy * s]); cam = Cam(CAMN.eye + o, np.array([0, 0, -.030]) + o, CAMN.mm)
    def after(img, Z, Ph):
        for q in SPARK: q.draw(img, Z, cam, t)
        if Ph is not None: rule(img, Z, cam, seams(Ph, cam), 0)
        return img
    return near(t, W, H, first, on, hand, t2 > SHADOW - .10, at, R, claws, key, bite, cam=cam, after=after, wall=SE.trace_wall, shade=shade)
R11.on = 1
R12DARK = 6                                                                                               # frames of dark at its end
def R12(t, W, H):
    n = 2 if t < cue('last_tick') else 1 if t < clock.LEN['R12'] - (R12DARK + .5) / FPS else 0
    return near(t + 9.37, W, H, 12 - n, 12, None, True, white=.26)
R12.on = 1
