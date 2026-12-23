"""R7, window by window: the keeper at her great window; across from it the next arm of the station, near; five lit rooms, and somebody goes through them from the bottom to the top. Then a white light on the frame of her own door."""
from rk import *
from clock import cue, FPS
import whiteline as WL
import r7_win as S7, keeper as KP
from r6 import alive, SLACK, swim
import glim as GL_; _c = GL_.CACHE; old.use('dock/lamproom'); import drifter as DR; GL_.CACHE = _c              # her scarf is a ribbon of its own there
HN = KP.HN; KEEP = 175; HER, DOOR = 60, 62
RAMPS = {S7.WALL: ([0, 0, 1, 2, 8, 9], [0, 1, 2, 3, 14], [0, 1, 2, 3, 14]), S7.LIP: ([0, 1, 2, 8, 9, 10], [0, 1, 2, 3, 14, 14], [0, 1, 2, 3, 14]), S7.JAMB: ([0, 1, 2, 8, 9, 10, 10], [0, 1, 2, 3, 14], [0, 1, 2, 3, 14]), S7.HULL: ([0, 1, 2, 3, 8], [0, 1, 2, 3, 14], [0, 1, 2, 3, 14]), S7.LEDGE: ([0, 1, 2, 3, 8, 9], [0, 1, 2, 3, 14, 14], [0, 1, 2, 3, 14]), S7.ROOM: ([0, 1, 8, 9, 10, 10], [0, 1, 2, 14, 14, 15], [0, 2, 14, 15]), S7.TRUSS: ([0, 0, 1, 2, 3], [0, 1, 2, 3, 14], [0, 1, 2, 3, 14])}
RAMPS.update({KEEP + k: v for k, v in KP.RAMPS.items()})
for k_, r_ in {KP.SMOCK: [0, 0, 1, 2, 2, 8, 9], KP.HOOD: [0, 0, 1, 1, 2, 8, 9], KP.FORE: [0, 1, 2, 2, 8, 9]}.items(): RAMPS[KEEP + k_] = (r_, *KP.RAMPS[k_][1:])      # in white light her coat has an edge
CAM = Cam((0, -2.6, 1.55), (0, 0, 1.55), 30)
AT, YAW = np.array([2.06, 20.1, 1.55]), math.radians(9.)
WIN = [-1.4] + [cue('window%d' % k) for k in (1, 2, 3, 4)]                                               # the lowest has happened already
IN = [((CR.ROUND, .75, 70, 1), (CR.SLIM, -.65, -55, -1)), ((CR.SLIM, .85, 24, 1), (CR.BRIM, -.45, -28, -1)), ((CR.BRIM, .95, 48, -1), (CR.SHORT, -.15, 12, 1)), ((CR.ROUND, .80, -25, 1), (CR.SLIM, -.40, 38, -1)), ((CR.BROAD, .30, 12, 1), (CR.SHORT, 1.20, -30, -1))]     # who is in which room: outline, place, tilt, hand with the lamp
def stars(im, G, seed=4, n=90):
    h, w = G.M.shape; g = np.random.default_rng(seed); x, y, b = g.uniform(0, w, n), g.uniform(0, h, n), g.random(n) ** 3; u = w / 1920
    for a, c, q in zip(x, y, b):
        r = (.9 + 1.5 * q) * u; i0, j0 = int(a), int(c); R = int(r + 2)
        if not (R < i0 < w - R and R < j0 < h - R) or (G.M[j0 - R:j0 + R + 1, i0 - R:i0 + R + 1] >= 0).any(): continue
        jj, ii = np.mgrid[j0 - R:j0 + R + 1, i0 - R:i0 + R + 1]; e = np.clip(r - np.hypot(ii + .5 - a, jj + .5 - c) + .5, 0, 1)[..., None]; im[jj, ii] = im[jj, ii] * (1 - e) + burin.LIN[9 if q > .3 else 8] * e
    return im
NAPE = (.050, .055, 1.565)                                                                                # where the long end comes out under the hood, in her own space
def R7(t, W, H):
    t2 = two(t); cam = CAM; own = lambda k: 80 + k; N = len(WIN)
    def still():
        G = stage(W, H, cam, S7.trace_r7r, [0.], (-5., -2.6, -.5), (1.40, .5, 3.6)); G.add(S7.trace_r7d, cam, np.zeros(1), (.9, -2.2, -.4), (1.45, -.2, 2.5), base=SET, owner=DOOR); G.add(S7.trace_r7b, cam, np.zeros(1), (-3.3, -3.8, -14.), (3.3, 3.8, 9.6), AT, YAW, base=SET, owner=70)
        for k in range(N): G.add(S7.trace_cell, cam, np.zeros(1), (-2.55, -1.4, -1.35), (2.55, 1.5, 1.35), out((0, -2.05, S7.storey(k)), AT, YAW), YAW, base=SET, owner=own(k))
        return G
    G = once(('r7', W, H), still).copy(); B = []; lamps = [wash((-16, 6, 20), .30, 40., only=70)]; lines = []; g = lambda p: out(p, AT, YAW); warmth = cold = 0.
    for k in range(N):
        w0 = WIN[k]; hit = w0 + .22; a = WL.after(t, hit); z = S7.storey(k); warm = 1. if t < w0 else 0.; white = 1. if w0 <= t < w0 + .74 else .0; s = alive(t2, k); warmth += warm / (N - 1); cold += white
        if warm: lamps += [lantern(g((.1, -2.0, z + .75)), 1.5, E_, -1., 1.75, only=own(k)), lantern(g((.0, -2.3, z + .5)), .5, E_, -1., 1.4, only=70)]
        if white: lamps += [lantern(g((-1.45, -2.7, z + .05)), 1.9, 0, -1., 2.4, only=own(k)), lantern(g((-1.2, -4.3, z)), .7, 0, -1., 1.5, only=70)]
        for j, (kind, x, tilt, hand) in enumerate(IN[k]):
            n = 2 * k + j + 1; aa = a if j == 0 else max(a - .20, 0.); u = sm(0, .2, aa); q = swim(t2, n * .6); q = {i: tuple(mix(p, r, u) for p, r in zip(q[i], SLACK[i])) if isinstance(q[i], tuple) else mix(q[i], SLACK[i], u) for i in q}; far = min(aa, 2.) * .30 + max(aa - 2, 0.) * .02
            R = axes(math.degrees(YAW) + 180 + 34 * math.sin(n * 2.1), 10 * math.sin(n * 1.3), tilt + 6 * s(j) + (60 if j else -52) * min(aa, 1.5) + 9 * max(aa - 1.5, 0.)); p = g((x + far, -2.35, z - .02 + .05 * s(j + 1.) + (.10 if j else -.12) * min(aa, 1.))); b = man(kind, p, R=R, piv=(0, 0, 1.0), n=n, lamp=hand, lit=0. if aa > 0 or not (warm or white) else 1., **q); B.append(b)
            if warm: lamps.append(lantern(g((x, -2.0, z + .7)), .7, E_, -1., .9, only=n))
            if white: lines.append((g((-1.44, -2.45, z + .10)), b.chest, hit + .20 * j))
        if white: x = -1.80 + .34 * sm(w0 - .1, w0 + .5, t2); B.append(trooper(g((x, -2.40, z - 1.02)), 0., R=axes(math.degrees(YAW) - 90), k=k, step=2 * (t2 - w0), walk=1.))
    page(G, cam, B)
    # the keeper, who does not turn away: a little further up each time
    near = sm(WIN[-1] + .56, WIN[-1] + 1.15, t); w1, w2, w3, w4 = WIN[1:]; nod = keys(t2, (w1 - .1, -9), (w1 + .4, -4), (w2 - .1, -4), (w2 + .4, 3), (w3 - .1, 3), (w3 + .4, 11), (w4 - .1, 11), (w4 + .5, 20)); at = np.array([-.72, -.66, .06 + .012 * math.sin(1.1 * t2)]); yaw = math.radians(-16); inv = lambda p: into(np.r_[p, np.zeros(9)], at, yaw, KP.SIZE)[:3]
    palm = HN.on_wall(inv((-.36, .0, 1.60)), into(np.r_[np.zeros(3), 0, -1, 0, np.zeros(6)], (0, 0, 0), yaw)[3:6], (.10, 0, 1), right=True)
    P = KP.keeper(lean=6, look=(-10, nod, 4.), handr=palm, handl=dict(at=(-.40, .26, 1.02), f=(-.3, .6, .7), n=(.2, .8, -.4), shape=HN.RELAXED), poler=(.9, -.3, -.6)); G.add(KP.trace_keeper, cam, P, *KP.BOX, at, yaw, KP.SIZE, KEEP, HER)
    # her scarf: from behind it is what she is known by, and nothing holds it down now
    DR.put_scarf(G, cam, DR.scarf(out(np.array(NAPE) * KP.SIZE, at, yaw), t2, length=.70, n=30, start=176, curl=(-92, 26), wave=(12, 1.1, .13), depth=(10, .9, .08), twist=(14, 70, .05)), KEEP, 63)
    # one of her lamps, adrift behind her
    lp = np.array([-1.21 + .012 * t2, -.42, 2.10 - .014 * t2]); th = .5 + .10 * t2; put_lamp(G, cam, lp, .6 + .12 * t2, axis=(-math.sin(th) * .8, -.30, math.cos(th)), owner=61)
    lamps += [flame(lp, 1.35, .62), wash(lp + (.25, -.45, .25), .62, .55, only=61), wash((.45, -2.3, 2.1), .48, 1.7, only=HER, wrap=.1), wash(lp + (.10, -.55, -.15), .60, .70, E_, only=HER, wrap=.0),
              lantern((.25, .9, 1.75), 2.3 * warmth, E_, -1., 1.5, only=HER, wrap=.0), lantern((.25, .9, 1.70), 1.5 * cold, 0, -1., 1.5, only=HER, wrap=.0), lantern((.2, .5, 1.6), .35 * warmth, E_, -1., 1.2, only=0),
              wash((-.75, -1.75, 1.95), .62, 1.2, only=63, wrap=.2), wash(lp + (.10, -.45, -.10), .70, .60, E_, only=63, wrap=.0), wash((.35, -1.7, 1.7), .20, 1.0, only=DOOR), wash((1.62, -1.40, 1.05), 2.3 * near, .80, only=DOOR, wrap=0.), lantern((1.70, -.52, 1.50), 5.5 * near, 0, -1., 1.6, only=HER, wrap=0.)]
    def after(im, Z):
        stars(im, G)
        for p, q, t0 in lines: im = WL.line(im, Z, cam, p, q, t, t0, on=1.3, wide=4., root=1.8, key=1.)
        return im
    return finish(G, cam, B, lamps, RAMPS, amb=.12, rimk=1.8, after=after, blur=.4)
R7.on = 1
