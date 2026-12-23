"""R6, the stair well: the camera is bolted to the ceiling. Two files come up; between them float five people with nothing to push against. Four lines. The soldiers do not look up."""
from rk import *
from clock import cue, FPS
import whiteline as WL, beads
import r6_well as S6, hnd as HD
PITCH = math.radians(51.5); EYE = np.array([0., 0., 5.4]); CAM = Cam(EYE, EYE + (0, math.cos(PITCH), -math.sin(PITCH)), 26); RT, UP, TO = CAM.r, CAM.u, -CAM.f          # right and up in the picture, and towards us
RAMPS = {S6.TREAD: ([0, 0, 1, 2, 8, 9, 10], [0, 1, 2, 3, 14], [0, 1, 2, 3, 14]), S6.WALL: ([0, 0, 1, 2, 8, 9], [0, 1, 2, 3, 14], [0, 1, 2, 3, 14]), S6.SIDE: ([0, 0, 1, 2, 8, 9], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14]), S6.RAIL: ([0, 0, 1, 8, 9, 10], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14]), S6.DEEP: ([0, 1, 2, 2, 8], [0, 1, 2, 3, 14], [0, 1, 2, 3, 14]), S6.GATE: [0, 2, 8, 9], S6.SILL: [0, 1, 2, 8, 8, 9], S6.RIB: ([0, 0, 1, 2, 8, 9], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14])}
GLOVE, BARE = 160, 165
L1, L2_, L3, L4, PART = (cue(q) for q in ('line1', 'line2', 'line3', 'line4', 'hands_part'))
def at_page(x, y, far): d = CAM.f * CAM.mm / 36 + RT * (x - .5) + UP * (.5 - y) * 9 / 16; return EYE + d / np.linalg.norm(d) * far
def lying(roll, toward=0., turn=0.):
    """axes for somebody who floats, as the picture sees them. roll: which way their head points, degrees clockwise from the top of the picture; toward: how far the head comes towards us; turn: 0 they face us"""
    a, b = math.radians(roll), math.radians(toward); z = (UP * math.cos(a) + RT * math.sin(a)) * math.cos(b) + TO * math.sin(b); return spin(upto(z, TO), z, math.radians(turn))
def rot(v, axis, a): return spin(np.asarray(v, float)[None], axis, a)[0]
# ------------------------------------------------------------------ the two files
RATE, GAP = 1.9, 1.2                                                                                     # stairs a second; how far apart they are (four stairs)
def files(t):
    """the two files at second t: all of them, all on the same foot"""
    u = t * RATE + .3; n = math.floor(u); up = n + sm(0., .55, u - n); o = []
    for side in (-1, 1):
        for k in range(0, 26):
            y = 7.4 + GAP * k - S6.RUN * up
            if 1.2 < y < S6.END + 6.6: o.append(trooper((side * S6.FILE, y, S6.stair(y) - S6.RISE * .5 if y < S6.END + .2 else S6.FLOOR), 180, k=len(o), step=up * .5, walk=.62))
    return o
# ------------------------------------------------------------------ who floats
def alive(t, n, k=1.): return lambda a, b=0.: k * math.sin(2 * math.pi * (.42 + .07 * n) * t + a) + b
SLACK = dict(hr=(.42, .22, 1.10), hl=(-.40, .26, 1.18), footr=(.12, .16), footl=(-.13, .02), rise_r=.10, rise_l=.05, lean=16., bend=0., twist=0., look=(8., -34.))
def swim(t, n, **k):
    s = alive(t, n); d = dict(hr=(.40 + .06 * s(0), .36 + .10 * s(1), 1.40 + .14 * s(2)), hl=(-.42 + .06 * s(3), .30 + .12 * s(4), 1.32 + .16 * s(5)), footr=(.12, .10 + .16 * s(1.5)), footl=(-.12, .02 - .16 * s(1.5)), rise_r=.12, rise_l=.10, lean=8. + 5 * s(2), bend=5. * s(1), twist=8. * s(.5), look=(22. * s(.8), 4 + 8. * s(2.2))); d.update(k); return d
def slacken(p, u, **keep): q = {**SLACK, **keep}; return {k: tuple(mix(x, y, u) for x, y in zip(p[k], q[k])) if isinstance(p[k], tuple) else mix(p[k], q[k], u) for k in p if k in q}
def floating(t, kind, n, page_, far, R0, axis, rate, drift, hit, lamp, kick, axis2, rate2):
    """turns about their middle at an even rate; from the hit on about another axis, faster, and slack"""
    a = WL.after(t, hit); b = t - a; R = spin(R0, axis, math.radians(rate) * b); p = at_page(*page_, far) + np.array(drift) * b
    if a > 0: R = spin(R, axis2, math.radians(rate2) * a); p = p + (np.array(drift) + np.array(kick)) * a
    return man(kind, p, R=R, piv=(0, 0, 1.0), n=n, lamp=lamp, lit=0. if a > 0 else 1., **slacken(swim(t, n), sm(0, .22, a))), a
HOLD_Y = 3.9
def on_rail(t):
    """the one with the drooping brim has the right rail in one hand and looks round for the next hold"""
    rail = np.array([S6.XW + .07, HOLD_Y, S6.stair(HOLD_Y) + .98]); a = WL.after(t, L3); b = t - a; sw = alive(b, 3); R = spin(lying(27, 6, -8), TO, math.radians(5 * sw(0))); P = swim(b, 3, hl=(-.16, -.02, 1.90), look=(-30. + 40 * sm(1.6, 2.1, b) - 50 * sm(2.9, 3.4, b), 12.)); at = rail - man(CR.BRIM, (0, 0, 0), R=R, piv=(0, 0, 1.0), n=3, lamp=1, **P).hl
    if a > 0: R = spin(R, (.2, .3, 1), math.radians(88) * a); at = at + (RT * .40 - UP * .16 + TO * .50) * a; P = slacken(P, sm(0, .22, a))
    return man(CR.BRIM, at, R=R, piv=(0, 0, 1.0), n=3, lamp=1, lit=0. if a > 0 else 1., **P), a
# ------------------------------------------------------------------ the broad one and the short one
HB, HS = np.array([-.60, .24, 1.26]), np.array([.55, .28, 1.44]); BIG = 1.45
def grip(t):
    """the two of them while they hold on to each other -> bodies' axes, places, poses, the hands"""
    T = math.radians(6.) * t; c = at_page(.497, .655, 5.0) + np.array([.02, .0, .01]) * t; a = WL.after(t, L4); s4 = alive(t, 4); tw = .010 * np.array([s4(0), 0, s4(1)]); c = c + tw
    Rb = spin(lying(4, -4, -16), TO, T); Rs = spin(lying(-24, -4, 22), TO, T); along = rot(RT * .70 + UP * .71, TO, T); K = HD.clasp(c, along, TO, BIG)
    if a > 0: Rb = spin(Rb, (.1, 1, .3), math.radians(-46) * a)
    pb = dict(hl=tuple(HB), hr=(.46, .30 + .05 * s4(1), 1.06 + .05 * s4(2)), el=(-.6, -.5, -.6), footr=(.14, .10 + .08 * s4(0)), footl=(-.14, .0), rise_r=.10, rise_l=.06, lean=6., bend=0., twist=0., look=(44. + 5 * s4(.4), -4.)); ps = dict(hr=tuple(HS), hl=(-.36, .34, 1.12 + .04 * s4(3)), er=(.6, -.5, -.6), footr=(.10, .12 - .10 * s4(1.2)), footl=(-.10, .02 + .10 * s4(1.2)), rise_r=.14, rise_l=.12, lean=7., bend=0., twist=0., look=(-58., 6.))
    fs = -along; ws = c - fs * .060; atb = K['at'] - K['f'] * .035 - man(CR.BROAD, (0, 0, 0), R=Rb, piv=(0, 0, 1.0), lamp=0, **pb).hl; ats = ws + along * .03 - man(CR.SHORT, (0, 0, 0), R=Rs, piv=(0, 0, 1.0), lamp=0, **ps).hr; return Rb, Rs, atb, ats, pb, ps, K, ws, fs
def pair(t):
    b = min(t, PART); Rb, Rs, atb, ats, pb, ps, K, ws, fs = grip(b); g = t - b; a = WL.after(t, L4); lb, ls = lambda v: Rb @ np.asarray(v, float), lambda v: Rs @ np.asarray(v, float); fb, nb, fsl, nsl = lb(K['f']), lb(K['n']), ls(fs), ls(-TO)
    if g > 0:
        Rb = spin(Rb, (.1, 1, .3), math.radians(-46) * g); atb = atb + (-RT * .46 - UP * .20 + TO * .22) * g; Rs = spin(Rs, (.25, .2, 1), math.radians(-13) * g); ats = ats + (at_page(.515, .43, 7.0) - at_page(.605, .68, 5.0)) / (8. - PART) * g
        r = sm(.1, 1.3, g); ps = {**ps, 'hr': tuple(HS + np.array([-.02, .12, .10]) * r), 'look': (-58. - 10 * r, 6. - 4 * r)}
    pb = slacken(pb, sm(0, .5, a), hl=tuple(HB)); u = sm(.15, 1.0, g); pb['hl'] = tuple(HB * (1 - .5 * u) + np.array([-.46, .22, 1.10]) * .5 * u); pb['el'] = (-.6, -.5, -.6)
    B = man(CR.BROAD, atb, R=Rb, piv=(0, 0, 1.0), n=4, lamp=1, lit=0. if a > 0 else 1., tail=(.3, 2 * t), **pb); S = man(CR.SHORT, ats, R=Rs, piv=(0, 0, 1.0), n=5, lamp=-1, **ps)
    shut = [1 - sm(.00 + .07 * i, .16 + .07 * i, g) for i in range(4)] + [1 - sm(.05, .30, g)]; fw, nw = fb @ Rb, nb @ Rb; gl = dict(at=B.hl + fw * .035, f=fw, n=nw, right=False, scale=BIG, shape=HD.fingers(HD.WIDE, HD.CLASP, shut), wrap=1., thick=1.28, fore=B.w(B.P[19:22]) - B.hl, forelen=.10); fq, nq = fsl @ Rs, nsl @ Rs; sh = dict(at=S.hr + fq * .03, f=fq, n=nq, right=True, scale=.95, shape=HD.HN.blend(HD.HELD, HD.SMALL, sm(.1, .5, g)), fore=S.w(S.P[16:19]) - S.hr, forelen=.10)
    return B, S, a, g, gl, sh
def workers(t):
    B, S, a, g, gl, sh = pair(t); return [floating(t, CR.ROUND, 1, (.285, .275), 7.2, lying(-34, 6, 24), (.2, .3, 1), 13, (.03, .0, .02), L1, 1, -RT * .30 + UP * .24 + TO * .10, (.3, 1, .2), 95), floating(t, CR.SLIM, 2, (.705, .245), 7.2, lying(68, 8, -16), (.3, .5, .6), -15, (-.03, .02, .02), L2_, -1, RT * .34 + UP * .16, (.2, .4, 1), -110), on_rail(t), (B, a), (S, 0.)], g, gl, sh
def trail(w, t0, hit, dir_, n=58):
    """what comes out of somebody who goes on turning: bead after bead from the same place on the coat, each keeps the way it had, so the string is a spiral"""
    g = np.random.default_rng(40 + w); who = lambda t: workers(t)[0][w][0]; b0 = who(t0 + .001); spot = b0.inv(hit) + (0, .16, 0); d = dir_ / np.linalg.norm(dir_); e = .03 + 2.6 * np.linspace(0, 1, n) ** 1.35; P, V = [], []
    for q in e: b, c = who(t0 + q), who(t0 + q + .02); p = b.w(spot); P.append(p); V.append((c.at - b.at) / .02 * .55 + (p - b.w(spot - (0, .3, 0))) / (.3 * b.s) * .34 + g.normal(size=3) * .012)
    r = np.where(np.arange(n) % 3 == 0, 1., g.uniform(.35, .6, n)) * .030 * (1 - .55 * np.linspace(0, 1, n)); return beads._fill(n, p0=np.array(P), v=np.array(V), tau=np.full(n, 2.6), w=g.normal(size=(n, 3)) * .006, r=r, e=np.full(n, .05), ph=g.uniform(0, 6.283, n), on=e, l=np.where(g.random(n) < .45, 1. + np.arange(n) // 3, 0.)) + beads.burst(seed=5 + w, at=hit, dir=dir_, n=34, speed=2.3, cone=11, small=.006, big=.034, strings=0, tau=1.6, drift=.05)
SHOTS = [(0, L1, -1, 6.6), (1, L2_, 1, 7.6), (2, L3, -1, 5.6), (3, L4, -1, 9.6)]                                # who, when, from which file, how far down the soldier stands
def shots():
    """when, from which lamp, through which place"""
    o = []
    for w, t0, side, y in SHOTS: f = min((q for q in files(t0) if q.at[0] * side > 0), key=lambda q: abs(q.at[1] - y)); who = workers(t0)[0][w][0]; o.append((t0, f.lamp, who.chest * .6 + who.w((0, 0, 1.15)) * .4))
    return o
def R6(t, W, H):
    t2 = two(t); cam = CAM; G = once(('r6', W, H), lambda: stage(W, H, cam, S6.trace_well, [0.], (-4.4, -3., -24.), (4.4, 36., 6.))).copy(); F = files(t); M, g, gl, sh = workers(t); Bs = [m for m, _ in M]
    lamps = [wash(f.lamp + (0, -.25, -.12), 1.05, .74, only=0) for f in F if f.at[1] < S6.END + 2]; blood = []; lines = []
    for m, a in M:
        n = m.own; near = 1. if m.at[0] > 0 else -1.; pair_ = n >= 4; c = m.chest
        if a <= 0: lamps += [flame(m.lamp, 1.7 if pair_ else 1.5, .95 if pair_ else .85, holder=n, axis=m.top), wash(c + TO * .60 - UP * .22, 1.04 if pair_ else .50, .78, F_ if pair_ else E_, only=n, wrap=.0), wash(m.head + TO * .42 - UP * .30 + (m.lamp - c) * .3, .66 if pair_ else .36, .46, F_ if pair_ else E_, only=n, wrap=.0)]
        lamps += [wash(c - UP * .75 + RT * near * 1.0 + TO * .10, 1.35 if a > 0 else .42, 1.30, only=n, wrap=.0), wash(c - UP * .3 - RT * near * 1.3 - TO * .5, .95 if a > 0 else .25, 1.3, only=n, wrap=.0)]
    S = Bs[4]; e = S.hr + TO * .24 + RT * .10 - UP * .10; lamps += [wash(e, 1.15, .27, E_, only=4, wrap=.15), wash(e, .55, .22, F_, only=5, wrap=.1), wash(gl['at'] + TO * .32 - UP * .16 - RT * .12, .75 * sm(0, .2, g), .34, only=4, wrap=.1)]                    # the small one's light on the big glove, as long as it is near
    for side in (-1, 1): lamps += [lantern((side * S6.FILE, S6.END + 6.3, S6.FLOOR + 2.1), 1.5, 0, 0., 2.6, only=0), wash((side * S6.FILE, S6.END + 3.0, S6.FLOOR + 1.2), .55, 1.5, only=0)]
    for w, (t0, muzzle, hit) in enumerate(once('shots6', shots)):
        lines.append((muzzle, hit, t0))
        if t > t0: blood.append(once(('b6', w), lambda: trail(w, t0, hit, hit - muzzle))(t - t0))
    page(G, cam, Bs + F); HD.put_hand(G, cam, GLOVE, 4, cuff=.062, **gl); HD.put_hand(G, cam, BARE, 5, **sh)
    def after(im, Z):
        for b in blood: r = beads.lay(im, Z, cam, b, key=(-.6, .5, .6)); im = im if r is None else r[0] if isinstance(r, tuple) else r
        for p, q, t0 in lines: im = WL.line(im, Z, cam, p, q, t, t0, on=20., wide=6.)
        return im
    return finish(G, cam, Bs + F, lamps, {**RAMPS, **HD.ramps(GLOVE), **HD.ramps(BARE)}, amb=.13, rimk=1.6, after=after)
R6.on = 1
