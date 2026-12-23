"""R1, R2, R3, R4, R6, R7: ordinary people at work on a space dock, and what soldiers do to them. The camera never moves."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from rk import *
from clock import cue, FPS
import whiteline as WL
import r1_set as S1
_ = None
def rnd(k, n=1): return np.random.default_rng(1000 + k).uniform(-1, 1, n)
def gait(d, s, amount=1.):
    """walking: d metres gone -> keywords for stance: feet, hips. One stride is 1.30 m at life size"""
    ph = d / (1.30 * s) * 2 * math.pi; f = lambda q: (.30 * math.sin(q) * amount, .13 * max(math.cos(q), 0.) * amount); a, b = f(ph), f(ph + math.pi); return dict(footr=(.10, a[0]), footl=(-.10, b[0]), rise_r=a[1], rise_l=b[1], hips=.018 + .018 * math.cos(2 * ph) * amount, twist=5 * math.sin(ph) * amount), ph
# ------------------------------------------------------------------ R1: the morning shift, and the light in the windows
R1RAMPS = {S1.WALL: ([0, 1, 2, 8, 9, 10], [0, 1, 2, 3, 14, 14], [0, 1, 2, 3, 14, 15]), S1.RIB: ([0, 0, 1, 2, 8, 9], [0, 0, 1, 2, 14], [0, 0, 1, 2, 15]), S1.RAIL: ([0, 0, 1, 8, 10], [0, 0, 1, 14], [0, 0, 1, 15]), S1.FLOOR: ([0, 0, 1, 2, 8, 9], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14]), S1.DOOR: ([0, 1, 2, 3, 3], [0, 1, 2, 3, 14, 14], [0, 1, 2, 14, 15]), S1.PIPE: ([0, 0, 1, 2, 8], [0, 0, 1, 2, 14], [0, 0, 1, 2, 15])}
CAM1 = Cam((0, -8, 1.42), (0, 0, 1.42), 50)
# kind, where they stop, which hand has the lamp, how high they carry it, how fast they are to notice
SHIFT1 = [(CR.BRIM, -1.72, -1.05, 1, 1.18, .10), (CR.ROUND, -.90, -1.30, -1, 1.02, .22), (CR.BROAD, .02, -1.05, 1, 1.10, .16), (CR.SHORT, .56, -1.38, -1, 1.12, .04), (CR.SLIM, 1.36, -1.02, 1, 1.22, .28), (CR.ROUND, 2.12, -1.30, -1, 1.06, .34)]
V1 = .84
def beam1(t):
    """where the white light is: middle of the beam on the windows, half its width, which way it comes from, how strong"""
    for q, run, stay in ((cue('stripe1'), 1.35, 0), (cue('stripe2'), 1.35, 0), (cue('stripe_stays'), .75, 1)):
        u = (t - q + .15) / run
        if u < 0 or (u > 1 and not stay): continue
        u = min(u, 1.); u = u if not stay else 1 - (1 - u) ** 2; x = -4.6 + 9.2 * u if not stay else -4.6 + 4.7 * u; return x, 1.35 if not stay else 1.35 + 1.0 * u, np.array([-.42 + .84 * u if not stay else -.42 + .40 * u, -1., .07]), 1.
    return None
def R1(t, W, H):
    t2 = two(t); s1, s2, s3 = cue('stripe1'), cue('stripe2'), cue('stripe_stays'); cam = CAM1; G = once(('r1', W, H), lambda: stage(W, H, cam, S1.trace_r1, [0.], (-4.2, -1.0, -.01), (4.2, 1.6, 3.6))).copy(); B = []; lamps = []
    for n, (kind, xs, y, hand, high, slow) in enumerate(SHIFT1):
        s = CR.SCALE[kind]; stop = s2 + .30 + slow; T = .55; d = V1 * (stop - t2) if t2 < stop - T else V1 * T * .5 * max(1 - (t2 - stop + T) / (2 * T), 0.) ** 2 * 2 if t2 < stop + T else 0.; w = sm(stop + T, stop - .1, t2) if t2 > stop - T else 1.
        w = 1 - sm(stop - .25, stop + .45, t2); g, ph = gait(d + n * .37, s, w); x = xs + d; see = max(sm(s1 + slow, s1 + slow + .25, t2) * (1 - sm(s1 + 1.0 + slow, s1 + 1.4 + slow, t2)), sm(s2 + slow, s2 + slow + .22, t2)); face = sm(s2 + .3 + slow, s2 + .9 + slow, t2); yaw = 90 + (62 + 10 * rnd(n)[0]) * face
        afraid = sm(s3 - .05, s3 + .2, t); q = .012 * afraid; j = lambda k: q * math.sin(2 * math.pi * (6.3 + .9 * k) * t + n * 2.1 + k); lh = np.array([(.17 if hand > 0 else -.17) + j(0), .36 + j(1) * .5, high / s + j(2)]); free = np.array([(-.24 if hand > 0 else .24), .06 + .16 * math.sin(ph + (0 if hand < 0 else math.pi)) * w, .80])
        hr, hl = (lh, free) if hand > 0 else (free, lh); b = man(kind, (x, y, 0.), yaw, n=n + 1, lamp=hand, hr=hr, hl=hl, el=(-.55, -.7, -.7), er=(.55, -.7, -.7), lean=6 - 5 * face, look=((78 - 58 * face) * see + 3 * rnd(n + 9)[0], -7 + 9 * see), tail=(.05 + .03 * math.sin(ph) * w, 3 * t2), **g); B.append(b); lamps += [flame(b.lamp, 1.1, .62, holder=b.own)]
    page(G, cam, B)
    for k, (dx, dz) in enumerate(((-3.10, 1.42), (-2.72, 1.42))): p = np.array([dx, .75, dz]); put_lamp(G, cam, p, 1.1); lamps.append(flame(p, .95, .55))
    bm = beam1(t); caps = np.array([q for b in B for q in b.caps] , float)
    def over(L):
        if bm is not None: S1.bars(G.M, G.Z, G.N, G.A, G.O, cam.row(), W, H, bm[2] / np.linalg.norm(bm[2]), bm[0], bm[1], 1.0 * bm[3], caps, L, 0)
    return finish(G, cam, B, lamps, R1RAMPS, amb=.17, rimk=1.4, over=over)
R1.on = 1
# ------------------------------------------------------------------ R3: a door opens, and somebody is polite
from r3 import R3
# ------------------------------------------------------------------ R6: the stair
from r6 import R6
# ------------------------------------------------------------------ R4: a halo round the bearing
import r4_set as S4
R4RAMPS = {S4.STILL_: ([0, 1, 2, 8, 9, 10], [0, 1, 2, 3, 14], [0, 1, 2, 3, 14]), S4.ROLL: ([0, 0, 1, 2, 8, 9], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14]), S4.TURNS: ([0, 1, 2, 3, 8, 9], [0, 1, 2, 3, 14], [0, 1, 2, 3, 14]), S4.ARM: ([0, 0, 1, 2, 3, 8], [0, 1, 2, 3, 14], [0, 1, 2, 3, 14]), S4.BOSS: ([0, 0, 1, 2, 3], [0, 1, 2, 3, 14], [0, 1, 2, 3, 14]), S4.PANE: [0, 14, 14], S4.CHG: ([0, 0, 1, 8, 9], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14]), S4.CHL: [0, 10, 10]}
CAM4 = Cam((0, -20, 0), (0, 0, 0), 36 * 20 / (13.6 * 16 / 9))
BEAT4 = (cue('charge1'), (cue('charge1') + cue('halo')) / 2, cue('halo'))
def around4(t):
    """how far round they have gone (degrees), how much they are walking"""
    a = -20.; w = 0.
    for q in BEAT4: u = min(max((t - q + 1.12) / .98, 0.), 1.); a += 20. * u; w = max(w, 1. if 0 < u < 1 else 0.)
    b = min(max((t - BEAT4[2] - .55) / .55, 0.), 1.); return a - 9. * b, max(w, 1. if 0 < b < 1 else 0.)
def rim(a, r=S4.RI, y=0.): q = math.radians(90 - a); return np.array([r * math.cos(q), y, r * math.sin(q)])                     # a, degrees: a clock's hand, from the top, clockwise
def R4(t, W, H):
    t2 = two(t); cam = CAM4; th = math.radians(clock.TURN * t); G = once(('r4', W, H), lambda: stage(W, H, cam, S4.trace_r4s, [0.], (-6.2, -.8, -6.2), (6.2, .8, 6.2))).copy(); far = stage(W, H, cam, S4.trace_r4t, [math.cos(-th), math.sin(-th), math.cos(-th / 2), math.sin(-th / 2)], (-19., -.8, -14.), (19., 11.2, 14.)); G.lay(far)
    B = []; lamps = []; a0, wk = around4(t2); s = np.radians(a0) * S4.RI / 1.30
    for k in range(6):
        a = a0 + 60 * k + 10.; p = rim(a, S4.RI - .02, -.10); up = -p / np.linalg.norm(p) * (1, 0, 1); q = math.radians(90 - a); fwd = np.array([math.sin(q), 0, -math.cos(q)]); b = trooper(p, R=upto(up, fwd + (0, -.35, 0)), k=k, step=s, walk=wk); B.append(b)
    n = 0
    for j, q in enumerate(BEAT4):
        if t2 < q - .01: continue
        for k in range(6): p = rim(20. * j + 60 * k + 17., S4.RI + .40, -.72); G.add(S4.trace_chg, cam, np.zeros(1), (-.36, -.2, -.36), (.36, .2, .36), p, base=SET + S4.CHG, owner=0); lamps.append(wash(p + (0, -.42, 0), .95, .85, wrap=0.)); n += 1
    page(G, cam, B); lamps.append(wash((-14, -16, 12), .30, 40.)); lamps += [wash(b.lamp, .8, .5) for b in B]
    return finish(G, cam, B, lamps, R4RAMPS, amb=.20, rimk=1.2, lit={SET + S4.PANE: .95, SET + S4.CHL: .95})
R4.on = 1
# ------------------------------------------------------------------ R7: window by window
from r7 import R7
# ------------------------------------------------------------------ R2: a big hand takes a small one
from r2 import R2
