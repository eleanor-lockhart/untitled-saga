"""R4: along the axis. Six of them on the ring that stands still, like the hours of a clock, all in step: down on one knee, six lights; one place round; down, six more. A halo. They stand up, turn on the heel and go. The count goes on in all twelve at once."""
from rk import *
from clock import cue, FPS
import ring as RG, sol2 as S2, seam as SE
CAM4 = Cam((0, -20, 0), (0, 0, 0), 36 * 19.5 / (8.25 * 16 / 9))
CHG, SC, CS = 30, 1.15, 1.8                                                                               # the charges' materials; the size of a man, and of a charge, for the eye's sake
SETR = {RG.STILL_: ([0, 1, 2, 3, 8, 9], [0, 1, 2, 14, 14], [0, 1, 2, 14, 15]), RG.LIP: ([0, 1, 2, 3, 8, 9, 10], [0, 1, 2, 14, 14], [0, 1, 2, 14, 15]), RG.TURNS: ([0, 0, 1, 2, 3, 8, 9], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14]), RG.BOLT: ([0, 0, 1, 2, 3, 8, 9, 10], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14]), RG.GLOW: ([0, 14, 15], [0, 14, 15], [0, 14, 15]), RG.ARM: ([0, 1, 2, 3, 3], [0, 1, 2, 14, 14], [0, 1, 2, 14, 14]), RG.BOSS: ([0, 0, 1, 2, 3], [0, 1, 2, 14, 14], [0, 1, 2, 14, 14]), RG.PANE: ([0, 14, 15], [0, 14, 15], [0, 14, 15]), RG.RIB: ([0, 0, 1, 2, 3],) * 3, RG.BACK: ([1, 1, 2, 2, 3], [1, 1, 2, 2, 14], [1, 1, 2, 2, 14])}
SETR = {SET + m: r for m, r in SETR.items()}                                                              # (rk takes 10 and more for a number of the page)
CHR = {CHG + SE.CASE: ([0, 1, 8, 9, 10, 10],) * 3, CHG + SE.FOOT: ([0, 0, 0, 1, 8],) * 3, CHG + SE.KEY: ([0, 0, 0, 1, 8],) * 3, CHG + SE.CLAW: ([0, 1, 8, 9, 10],) * 3, CHG + SE.TON: ([0, 0, 0, 1, 8],) * 3, CHG + SE.TOFF: ([0, 0, 0, 1],) * 3}
STEP30 = math.radians(30.) * RG.RF
# ------------------------------------------------------------------ where the charges come from: from under the coat, in the two drawings before they are out
CHD, FLP = 90, 97                                                                                         # a charge that is still in the dark of the coat; the front of the coat, held open
CHR.update({CHD + SE.CASE: ([0, 1, 2, 2, 8],) * 3, CHD + SE.FOOT: ([0, 0, 0, 1],) * 3, CHD + SE.KEY: ([0, 0, 0, 1],) * 3, CHD + SE.CLAW: ([0, 0, 1, 1],) * 3, CHD + SE.TON: ([0, 0, 0, 1],) * 3, CHD + SE.TOFF: ([0, 0, 0, 1],) * 3, FLP: ([0, 0, 0, 1],) * 3})
HID = (-.10, .26, .86)                                                                                    # the charge at his belly, in his own axes (x to his right, which is toward us, y forward, z up)
def under(t2, a):
    """0: not now. 1: the coat opens a little. 2: the charge is there, half under it. The next drawing is the first in which it is out (act)"""
    out = lambda u: u > a - .24 + 1e-6; return 0 if out(t2) else 2 if out(t2 + 2 / FPS) else 1 if out(t2 + 4 / FPS) else 0
def front(z): return .150 + .085 * (1.38 - z) / 1.08                                                      # how far the coat stands out in front (army.py)
@njit(fastmath=True)
def flp_sd(x, y, z, P):
    """the near half of the coat's front, a stiff sheet, in his own axes. P: his axes as rows; how far it stands off"""
    a, b, c = P[0] * x + P[1] * y + P[2] * z, P[3] * x + P[4] * y + P[5] * z, P[6] * x + P[7] * y + P[8] * z; v = (c - .83) / .35; e = .150 + .085 * (1.38 - c) / 1.08 + P[9] * max(1 - v * v, 0.) ** .7
    return max(max(b - e, .02 - b), max(abs(a - .215 - .30 * (b - .02)) - .012, abs(v) * .35 - .35)) * .62, 0
@njit(fastmath=True)
def flp_ph(x, y, z, m, P): return (P[6] * x + P[7] * y + P[8] * z) * 74
tracer('flp', 'flp_sd', 'flp_ph', globals())
FBOX = np.array([(x, y, z) for x in (0, .40) for y in (0, .36) for z in (.44, 1.22)])
def hexagon(at, R, key):
    """a charge's casing in lines: its foot, its crown"""
    c, q = math.cos(math.radians(key)), math.sin(math.radians(key)); L = []
    for r, h, w in ((.1241, .052, 3.6), (.0530, .160, 2.2)):
        V = [at + CS * ((r * math.cos(f) * c + r * math.sin(f) * q) * R[0] - h * R[1] + (-r * math.cos(f) * q + r * math.sin(f) * c) * R[2]) for f in np.radians(60. * np.arange(7))]; L += [(V[i], V[i + 1], w, w) for i in range(6)]
    return L
def count(t):
    """how many ticks still burn: R11 left it at ten, a third of a second each; R12 finds two"""
    return int(max(min(10 - math.floor((t - cue('ring_a')) * 3 + 1e-6), 10), 2))
def act(t):
    """-> how far they have gone round (degrees, against the clock), strides, how much they walk, how deep they kneel, how far they have turned on the heel, the first and second charge on its way (0..1)"""
    a, b, s = cue('ring_a'), cue('ring_b'), cue('step_back'); kn = max(sm(a - .30, a - .06, t) * (1 - sm(a + .06, a + .24, t)), sm(b - .28, b - .04, t) * (1 - sm(b + .16, b + .40, t)))
    g = min(max((t - a - .14) / (b - a - .36), 0.), 1.); g = g * g * (3 - 2 * g); go = min(max((t - s - .22) / .78, 0.), 1.); d = 30. * g; heel = 180. * sm(s - .02, s + .24, t); w = max(math.sin(math.pi * g) ** .5 if 0 < g < 1 else 0., 1. if go > 0 else 0.); return d - 44. * go, g + 44. / 30 * go, w, kn, heel, sm(a - .24, a - .02, t), sm(b - .24, b - .02, t)
def R4(t, W, H):
    t2 = two(t); cam = CAM4; G = stage(W, H, cam, RG.trace_ring, RG.turning(3 + clock.TURN * t), (-10.5, -.7, -6.), (10.5, 6.7, 6.)); round_, st, wk, kn, heel, c1, c2 = act(t2); n = count(t); A, B_ = cue('ring_a'), cue('ring_b')
    men, lamps, burning, edges = [], [], [], []; coat = max(under(t2, A), under(t2, B_))
    for k in range(6):
        a = 45 + 60 * k + 9.5 - round_; p = RG.onring(a, RG.RF - .038, -.20); q = math.radians(a); up = np.array([-math.sin(q), 0, -math.cos(q)]); fwd = np.array([-math.cos(q), 0, math.sin(q)]); R = upto(up, fwd)
        if heel: R = spin(R, up, math.radians(heel))
        hold = kn * (1 - .0) if t2 < cue('step_back') else 0.; hand = np.array([.30, .43, .98]) * (1 - hold) + np.array([.42, .47, .02]) * hold; hand = (.26, HID[1] - .02, HID[2] + .05) if coat == 2 else (.24, .15, .95) if coat else tuple(hand) if kn > .04 else None; men.append(S2.soldier2(p, R=R, k=k, step=st * .5 * 1.31, walk=wk, kneel=kn, hand=hand, scale=SC))
        if coat: G.add(trace_flp, cam, np.array([*R.ravel(), .090 if coat == 1 else .070]), tuple((FBOX @ R).min(0)), tuple((FBOX @ R).max(0)), p, 0., SC, base=FLP, owner=60 + k)
    for j, (c, q) in enumerate(((c1, A), (c2, B_))):
        for k in range(6):
            if c <= 0 and under(t2, q) < 2: continue
            a = 45 + 60 * k - 30 * j; e = math.radians(a); at = RG.onring(a, RG.RS - .05, RG.FACE - .048); R = np.array([[math.cos(e), 0, -math.sin(e)], [0, 1, 0], [math.sin(e), 0, math.cos(e)]])
            if c <= 0: at = men[k].w(HID); SE.put_charge(G, cam, at, R, -45, 1., (12, 12), CHD, 30 + j * 6 + k, CS); edges += hexagon(at, R, -45); continue      # (half under the coat still)
            if c < .999: s = men[k]; w = s.w((.16, .26, .86)); at = w * (1 - c) + at * c
            on = n if t >= q - .001 else 0; SE.put_charge(G, cam, at, R, 45 if on else -45, 0. if on else 1., (12 - on, 12), CHG, 30 + j * 6 + k, CS)
            if on: f = max(1 - (t - q) * 5, 0.); lamps.append(wash(at + (0, -.50, 0), (1.05 + .75 * on / 12) * (1 + .6 * f), .60 + .20 * f, wrap=.05)); burning.append((at, e))
    page(G, cam, men); lamps += [wash((-13, -17, 12), .36, 40.), wash((0, 4.86, 0), 1.5, 1.9, E_, wrap=.12), wash((0, 1.2, 0), .34, 6., only=0, wrap=.2)] + [wash(b.lamp, .85, .55) for b in men]
    def over(L):
        S2.glow2(G, cam, men, L, 1.15); L[(G.M[::2, ::2] == CHG + SE.CASE)] += (.34, 0, 0)
    def after(img, Z):                                                                                    # the ticks, a little longer than they are, so that one can count them from here
        L = []
        for at, e in burning:
            for q in range(12 - n, 12): g = e + (q + .5) * math.pi / 6; d, f = np.array([math.sin(g), 0, math.cos(g)]), np.array([math.cos(g), 0, -math.sin(g)]); o = at + d * .315 + (0, -.13, 0); L.append((o - f * .052, o + f * .052, 9., 9.))
        if edges: rule(img, Z, cam, edges, 8)
        return rule(img, Z, cam, L, 10)
    return finish(G, cam, [], lamps, {**SETR, **CHR}, amb=.17, rimk=1.5, caps=[], lit={SET + RG.GLOW: .75, SET + RG.PANE: .92, SOLD + AR.GLASS: .999}, over=over, after=after, blur=.5)
R4.on = 1
