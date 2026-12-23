"""R3, the lock of the hub: a door opens, and somebody is polite. The one with the tall helmet, who said hello to the beam as well (Y4)."""
from rk import *
from clock import cue, FPS
import whiteline as WL
import r3_set as S3
RAMPS = {S3.WALL: ([0, 0, 1, 2, 8, 9], [0, 1, 2, 3, 14], [0, 1, 2, 3, 14]), S3.RIB: ([0, 0, 1, 2, 8], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14]), S3.LEAF: ([0, 1, 2, 2, 8, 9], [0, 1, 2, 3, 14], [0, 1, 2, 3, 14]), S3.FLOOR: ([0, 1, 2, 8, 9, 10], [0, 1, 2, 3, 14, 14], [0, 1, 2, 3, 14, 14]), S3.DEEP: ([0, 0, 0, 1, 8], [0, 0, 1], [0, 0, 1]), S3.LIP: ([0, 0, 1, 8, 9, 10], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14])}
CAM = Cam((-.80, -7.6, 1.30), (-.80, 0, 1.22), 34)
SEVEN = [(k - 3) * .92 + .14 for k in range(7)]
AT, YAW = np.array([-2.52, -2.9, 0.]), -12.
UPHELD = dict(hr=(.40, .40, 1.93), er=(.7, -.6, -.5))                                                    # the lamp lifted
G_ = 6.2                                                                                                 # it still falls here (m/s2)
def suns(im, Z, cam, pts, r=.070, ray=.19, n=8, k=1.):
    """what one sees of a lamp that shines at us: a small white disc with short straight rays, long and short. pts: places of the lamps"""
    h, w = Z.shape; L = []
    for p in pts:
        x, y = project(cam, p, w, h); d = np.asarray(p, float) - cam.eye; far = d @ cam.f; f = w * cam.mm / 36 / far; R = r * f; i0, i1, j0, j1 = max(int(x - R - 2), 0), min(int(x + R + 3), w), max(int(y - R - 2), 0), min(int(y + R + 3), h)
        if i0 < i1 and j0 < j1: jj, ii = np.mgrid[j0:j1, i0:i1]; a = (np.clip(R - np.hypot(ii + .5 - x, jj + .5 - y) + .5, 0, 1) * (Z[j0:j1, i0:i1] > np.linalg.norm(d) - .12))[..., None]; im[j0:j1, i0:i1] = im[j0:j1, i0:i1] * (1 - a) + burin.LIN[10] * a
        for q in range(n): a = math.pi * 2 * q / n + math.pi / 2; v = cam.r * math.cos(a) + cam.u * math.sin(a); e = ray * k * (1. if q % 2 == 0 else .62); o = np.asarray(p) - d / np.linalg.norm(d) * .10; L.append((o + v * r * 1.35, o + v * (r + e), 3.4, .6))
    return rule(im, Z, cam, L, 10)
def falling(f):
    """the worker, f 0..1 of the way down: the knees go, then all of them goes over to their right, the arm with the lamp first"""
    q = np.array(UPHELD['hr']) * (1 - f) + np.array([.34, .16, 1.98]) * f; b = math.sin(math.pi * min(f * 1.1, 1.))
    return man(CR.TALL, AT + (.10 * f, .10 * f, .17 * f), R=axes(YAW + 8 * f, 14 * f * (1 - f) * 4 * .5 + 3 * f, 86 * f), n=1, lamp=0, legs=2, hr=tuple(q), hl=(-.26 + .06 * f, .02 + .34 * f, .80 + .26 * f), el=(-.6, -1., 0), er=(.7, -.6, -.5), lean=9 + 10 * f, bend=-6 * f, hips=.02 + .26 * b + .05 * f, footr=(.10, .04 + .10 * f), footl=(-.10, -.04 + .30 * f), rise_l=.05 * f, look=(-4 - 14 * f, 4 - 16 * f))
def R3(t, W, H):
    t2 = two(t); lk, up, cut = cue('lock_opens'), cue('lifts_lamp'), cue('cut_down'); cam = CAM; slide = 3.62 * min(max((t - lk) / .62, 0.), 1.) ** 1.6; G = stage(W, H, cam, S3.trace_r3, [slide], (-7., -8., -.01), (7., 9.6, 5.))
    go = cut + .42; w = max(t2 - go, 0.); st = w * 1.75 / 1.30; wk = 1. if w > 0 else 0.; sold = [trooper((x, 1.75 - 1.75 * w, 0), 180, k=k, step=st * .5, walk=wk) for k, x in enumerate(SEVEN)] if slide > .02 else []
    a = WL.after(t, cut); dead = t >= cut + .5 / FPS; lift = sm(up, up + .42, t2) if not dead else 1.; hand_ = np.array([.24, .30, .84]) * (1 - lift) + np.array(UPHELD['hr']) * lift
    b = falling(min((two(a) / .74) ** 2, 1.)) if dead else man(CR.TALL, AT, YAW, n=1, lamp=1, legs=2, footr=(.10, .04), footl=(-.10, -.04), hr=hand_, hl=(-.26, .02, .80), el=(-.6, -1., 0), er=(.7, -.6, -.5), lean=3 + 6 * lift, hips=.02, look=(-4 * lift, 4 * lift))
    B = [b] + sold; lamps = []; bits = []; broke = False; stood = once('stood3', lambda: man(CR.TALL, AT, YAW, n=1, lamp=1, legs=2, footr=(.10, .04), footl=(-.10, -.04), lean=9, **UPHELD))
    if not dead: lamps += [flame(b.lamp, 1.6, 1.10, holder=1), wash(b.lamp + (0, .2, .1), .85, 2.3, E_, only=0), wash(b.lamp + (-.15, -.55, .25), .55, .60, E_, only=1)]
    else:
        p0 = stood.lamp; T = math.sqrt(2 * (p0[2] - .10) / G_); u = min(a, T); s = max(a - T, 0.); roll = .34 * (1 - math.exp(-s / .22)); p = p0 + np.array([2.10, -.06, 0]) * u + (roll, -.12 * roll, -.5 * G_ * u * u); broke = a >= T; th = 3.4 * u
        put_lamp(G, cam, p, .5 + 3 * u, axis=(math.sin(th), .4 * math.sin(3 * u), math.cos(th)) if not broke else (1, .2, .12), owner=60)
        if not broke: lamps += [flame(p, 1.5, .95), wash(p + (0, .2, .1), .85 - .55 * u / T, 2.3, E_, only=0)]      # it burns until it breaks: its pool on the floor goes with it
        else:                                                                                            # its glass: dark now, and a few splinters which slide and stop
            g = np.random.default_rng(3); c = p0 + np.array([2.10, -.06, 0]) * T; c[2] = .015
            for k in range(11): v = np.array([g.uniform(-.7, 2.4), g.uniform(-1.3, .6), 0]); h = g.uniform(.5, 1.5); q = c + v * .30 * (1 - math.exp(-s / .30)) + (0, 0, max(h * s - .5 * G_ * s * s, 0.)); e = g.uniform(0, math.pi) + 9 * min(s, .4); l = g.uniform(.022, .060); d = np.array([math.cos(e), math.sin(e) * .8, .15]) * l; bits.append((q - d, q + d, 2.6, .8))
    page(G, cam, B)
    q = np.array([s.lamp for s in sold]).reshape(-1, 3); caps = np.array([c for x in B for c in x.caps], float)
    def over(L):
        if len(q): S3.downlight(G.M, G.Z, G.N, G.A, G.O, cam.row(), W, H, q[np.abs(q[:, 0]) < slide], 1.75, .85, .62, caps, L)
    def after(im, Z):
        if bits: im = rule(im, Z, cam, bits, 9)
        return WL.line(suns(im, Z, cam, [x.lamp for x in sold]), Z, cam, sold[5].lamp, stood.chest + (0, 0, .02), t, cut, on=14., wide=6.) if sold else im
    if broke: G.M[G.M == LG] = LI                                                                        # the light has gone out: glass like iron
    return finish(G, cam, B, lamps, RAMPS, amb=.17, rimk=1.5, over=over, after=after, gk=.72)
R3.on = 1
