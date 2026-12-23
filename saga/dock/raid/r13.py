"""R13: those who did it. Seven black backs in a row before the great ring; twelve points of it become stars, fire comes through the seam and joins, a halo behind seven blank helmets. Nobody takes a step. Then all seven turn to us at once."""
from rk import *
from clock import cue, FPS
import ring as RG, sol2 as S2, fire as FR, seam as SE
from r4 import CHR, CHG, CS
import boom as X
from r3 import suns
YS, ZF = -9.9, -1.55                                                                                      # where they stand, and the deck under them
EYE = np.array([0, -16.4, .02])
XS = [(k - 3) * .905 for k in range(7)]
SETR = {RG.STILL_: ([0, 0, 1, 2, 3, 8], [0, 0, 1, 2, 14], [0, 1, 2, 14, 15]), RG.LIP: ([0, 1, 2, 3, 8, 9], [0, 1, 2, 14, 15], [0, 1, 2, 14, 15]), RG.TURNS: ([0, 0, 1, 2, 3], [0, 0, 1, 2, 14], [0, 1, 2, 14, 15]), RG.BOLT: ([0, 0, 1, 2, 3, 8, 9], [0, 0, 1, 2, 14, 15], [0, 1, 2, 14, 15]), RG.GLOW: ([0, 14, 15], [0, 14, 15], [0, 14, 15]), RG.ARM: ([0, 0, 1, 1, 2], [0, 0, 1, 2, 14, 14], [0, 0, 1, 2, 14, 14]), RG.BOSS: ([0, 0, 1, 1, 2], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14]), RG.PANE: ([0, 14, 15], [0, 14, 15], [0, 14, 15]), RG.RIB: ([0, 0, 1, 2, 3], [0, 0, 1, 2, 14, 14], [0, 0, 2, 14, 15]), RG.BACK: ([0, 0, 1, 1, 2], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14])}
DECK = 80; SETR = {SET + m: r for m, r in SETR.items()}; SETR[DECK] = ([0, 0, 0, 1, 2, 8], [0, 0, 1, 2, 14, 14], [0, 0, 1, 2, 14, 15])
SOLR = {SOLD + AR.HELM: ([0, 1, 8, 9, 10, 10], [0, 0, 1, 2, 14, 15], [0, 0, 1, 14, 15, 15]), SOLD + AR.COAT: ([0, 0, 0, 1, 8, 9], [0, 0, 0, 1, 2, 14, 14], [0, 0, 0, 1, 2, 14, 15]), SOLD + AR.BOOT: ([0, 0, 1, 8], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14])}
T0 = cue('fire_comes'); FIRE = FR.Ring(8, T0 + 2 / FPS)
POINTS = [RG.onring(15 + 30 * k, RG.RS, RG.FACE - .10) for k in range(12)]
@njit(parallel=True, fastmath=True, cache=True)
def firelight(M, Z, N, A, O, C, W, H, k, L):
    """what the ring of fire does to what stands round it: from the nearest place of the circle"""
    for j in prange(H):
        for i in range(W):
            m = M[j * 2, i * 2]
            if m < SET or O[j, i] >= 30: continue
            u, v = (i * 2 + .5 - W) / (2 * W), (H - j * 2 - .5) / (2 * W); dx = C[3] * C[12] + C[6] * u + C[9] * v; dy = C[4] * C[12] + C[7] * u + C[10] * v; dz = C[5] * C[12] + C[8] * u + C[11] * v; n = ln(dx, dy, dz); t = Z[j * 2, i * 2] / n; x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; r = math.hypot(x, z) + 1e-9
            lx, ly, lz = RG.RS * x / r - x, -1.6 - y, RG.RS * z / r - z; D = ln(lx, ly, lz) + 1e-9; e = k * max((N[j, i, 0] * lx + N[j, i, 1] * ly + N[j, i, 2] * lz) / D * .88 + .12, 0.) / (1 + (D / (2.3 if y < .6 else 6.4)) ** 2)
            L[j, i, 1 if e < .95 else 2] += min(e, 1.2) * (.35 + .65 * A[j, i]) * (1. if y < .6 else 1.12)
def heel(t):
    """how far they have turned, degrees: a turn on the heel, all seven at once"""
    a = cue('seven_turn'); return 180 * sm(a, a + .36, t)
def R13(t, W, H):
    t2 = two(t); u = t - T0; sx, sy = X.shake(t, T0 + 2 / FPS, .42); s = 6.76 / 1920; o = np.array([sx * s, 0, sy * s]); cam = Cam(EYE + o, (o[0], 0, .02 + o[2]), 36 * 6.5 / 6.76); burn = FIRE.power(t); star = 0 <= u < 2.5 / FPS
    turn = heel(t2); lag = math.radians(turn - heel(t2 - .10)); slow = 4. * min(t, .4) + 4. * .75 * (1 - math.exp(-max(t - .4, 0.) / .75)); G = stage(W, H, cam, RG.trace_ring, RG.turning(11 + slow, 13.), (-5.6, -13., -5.6), (5.6, 6.2, 5.6))
    G.add(RG.trace_deck, cam, np.array([YS + .02, .62, ZF]), (-6, YS - .7, ZF - .3), (6, YS + .7, ZF + .02), base=DECK, owner=50)
    if u < 2.5 / FPS:                                                                                     # the twelve charges, as they left them
        for k in range(12): a = 15 + 30 * k; e = math.radians(a); SE.put_charge(G, cam, RG.onring(a, RG.RS - .05, RG.FACE - .048), np.array([[math.cos(e), 0, -math.sin(e)], [0, 1, 0], [math.sin(e), 0, math.cos(e)]]), 45, 0., (12, 12), CHG, 30 + k, CS)
    B = []
    for k, x in enumerate(XS):
        v = t2 - T0 - 2 / FPS - .045 - .02 * abs(k - 3); w = 0. if v <= 0 else min(v / .11, 1.) ** .7 * (.10 + .90 * math.exp(-max(v - .30, 0.) * 2.9)) * (1 + .13 * math.sin(v * 21. + k)) * (1 - sm(1.25, 1.65, t2)); B.append(S2.soldier2((x, YS, ZF), turn, k=k, walk=0., lamp=1., blow=max(w, 0.) * .66, flap=v * 17. + k * 1.7 if v > 0 else k * 1.7, twist=lag * .8))
    page(G, cam, B); face = sm(70, 150, turn)
    lamps = [wash((0, -5.4, -.2), 2.0 * (1 - .65 * burn) * (1 - face), 5.2), wash((0, 1.4, .3), .55 * (1 - burn), 5.)]                         # their seven lamps on the ring
    if u < 0: lamps += [wash(p + (0, -.55, 0), 1.25, .72, wrap=.1) for p in POINTS]                      # each lights its own piece of the ring
    if burn: lamps += [wash(RG.onring(30 + 60 * k, 3.5, -3.4), 1.15 * burn, 9., E_ if k % 2 else F_, only=100 + j, wrap=.0) for k in range(6) for j in range(7) if abs(XS[j] - 3.5 * math.sin(math.radians(30 + 60 * k))) < 4.4] + [flame((q, -4.6, h), 1.05 * burn, 4.2, E_, only=50, size=.16) for q, h in ((-2.9, .6), (2.9, .6), (0, 1.9))]
    def over(L):
        S2.glow2(G, cam, B, L, (.30 if u < 0 else .12) * (1 - face) + 1.4 * face)
        if u < 0: L[(G.M[::2, ::2] == CHG + SE.CASE)] += (.55, 0, 0)
        if star: L *= .30
        if burn: firelight(G.M, G.Z, G.N, G.A, G.O, cam.row(), W, H, 1.25 * burn, L)
    lit = {SET + RG.GLOW: .72 if u < 0 else .3, SET + RG.PANE: .80 if u < 0 else .02, SOLD + AR.GLASS: .999}
    def after(img, Z):
        FIRE.draw(img, Z, cam, t if t < 1.85 else 1.85 + (t - 1.85) * .4)                                 # (at the end everything is still, and the fire only creeps)
        if star: suns(img, Z, cam, [p + (0, -.30, 0) for p in POINTS], r=.20, ray=.70, k=1. if u < 1.5 / FPS else .7)
        PIECES.draw(img, Z, cam, t, fire=None, sun=((0, 1., .1), 1.0), ramp=(0, 0, 1, 2, 14, 15), amb=.03, k=0.)
        dust(img, Z, cam, t)
        if face > .02: suns(img, Z, cam, [b.lamp + np.array([0, -.03, 0]) for b in B], r=.085 * (.4 + .6 * face), ray=.25, k=face)
        return img
    return finish(G, cam, [], lamps, {**SETR, **SOLR, **CHR}, amb=.045, rimk=2.1, caps=[c for b in B for c in b.caps], lit=lit, over=over, after=after, blur=.5)
PIECES = X.Chunks(12, 64, T0 + 3 / FPS, (0, -.6, 0), (11., 24.), (.12, 1.15), aim=(0, -1, 0), cone=26., beams=.45, spin=2.4)
_g = np.random.default_rng(5); _a = _g.uniform(0, 2 * math.pi, 64); _r = RG.RS + _g.uniform(-.35, .35, 64); PIECES.p = np.stack([_r * np.sin(_a), np.full(64, -.8), _r * np.cos(_a)], 1); PIECES.v[:, 0] += .5 * np.sin(_a); PIECES.v[:, 2] += .5 * np.cos(_a)
def clear(P, big=.010):
    """seven heads, always: a piece larger than a hand's breadth on the screen that would hide a helmet flies a little higher, lower or wider, by the least that will do. Units: the picture's width"""
    f = 259. * 6.5 / .905 / 1920; T = np.arange(math.ceil(P.t0 * FPS), 54) / FPS - P.t0; heads = np.array([(x * f / 6.5, .105 * f / 6.5) for x in XS]); D = sorted(((a, b) for a in np.linspace(-3, 3, 25) for b in np.linspace(-3, 3, 25)), key=lambda q: math.hypot(*q)); moved = []
    for k in range(P.n):
        for a, b in D:
            q = P.p[k] + (P.v[k] + (a, 0, b)) * T[:, None]; d = q[:, 1] - EYE[1]; e = (q[:, 1] < YS + .2) & (d > .15)
            if not e.any(): break
            c = q[e][:, [0, 2]] / d[e, None] * f; r = .5 * P.L[k] / d[e] * f; hit = (r > big) & (np.linalg.norm(c[:, None] - heads[None], axis=2) < r[:, None] + .021).any(1)
            if not hit.any(): break
        if a or b: P.v[k] += (a, 0, b); moved.append((k, round(float(P.L[k]), 2), round(float(a), 2), round(float(b), 2)))
    return moved
MOVED = clear(PIECES)
_n = 420; _q = np.random.default_rng(9); _da = _q.uniform(0, 2 * math.pi, _n); _dy = -1.35 - 1.15 * _q.integers(0, 9, _n) + _q.uniform(-.14, .14, _n); DP = np.stack([4.2 * np.sin(_da), _dy, 4.2 * np.cos(_da)], 1); DV = np.stack([-np.sin(_da) * _q.uniform(.4, 2.2, _n), -_q.uniform(.6, 3.4, _n), -np.cos(_da) * _q.uniform(.4, 2.2, _n)], 1); DL = _q.uniform(.02, .085, _n)
_m = 160; DP2 = np.stack([_q.uniform(-3.4, 3.4, _m), np.full(_m, YS - .62), ZF - _q.uniform(0, .25, _m)], 1); DV2 = np.stack([_q.uniform(-.5, .5, _m), -_q.uniform(.5, 2.2, _m), _q.uniform(-.2, .9, _m)], 1); DP, DV, DL = np.vstack([DP, DP2]), np.vstack([DV, DV2]), np.concatenate([DL, _q.uniform(.015, .05, _m)])
def dust(img, Z, cam, t):
    """dust leaves every ledge, the farthest from us first: short strokes"""
    v = t - T0 - .11 - np.clip((-DP[:, 1]) / 60., 0, .2); k = v > 0
    if not k.any(): return
    v = v[k]; g = (1 - np.exp(-v * 2.2)) / 2.2; p = DP[k] + DV[k] * g[:, None]; d = DV[k] / np.linalg.norm(DV[k], axis=1, keepdims=True) * (DL[k] * (.35 + 1.3 * np.exp(-v * 2.4)))[:, None]; f = np.clip(1.5 - v / 1.4, .25, 1.); L = [(a - b * 1.5, a + b * 1.5, 3.4 * q, .9 * q) for a, b, q in zip(p, d, f)]; rule(img, Z, cam, L[::2], 3); rule(img, Z, cam, L[1::2], 9)
R13.on = 1
