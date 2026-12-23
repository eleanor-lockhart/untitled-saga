"""T1, T2, H2, H5: the tunnel. The place is bore.py; the tug is ../yard/tugx.py, drawn by tkit.py (which also has the load with its cage bent open); the thing behind them is ../lamprey/beast.py.
Lengths are radii of the way (1 m = METRE); outward (+y) is screen right. The light on the wall gets there before the lamp does, in all four."""
import sys, math, copy, pathlib
HERE = pathlib.Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parent / 'lamprey', HERE.parent / 'yard', HERE.parent / 'common', HERE):
    if str(_p) in sys.path: sys.path.remove(str(_p))
    sys.path.insert(0, str(_p))
import numpy as np, cv2
from tools import sm, mix, keys
import clock, burin, bore as B, tugx as T, tkit as Y
from bore import Cam, METRE, S, TH, TAU, state, wall, hoop, lamp, axis
LINB = burin.LIN
def unit(v): v = np.array(v, float); return v / np.linalg.norm(v)
def wob(t, *k):
    """a slow hand: sum of sines (amplitude, seconds, phase)"""
    return sum(a * math.sin(TAU * (t / p + f)) for a, p, f in k)
def rot(fwd, roll=0.):
    """axes in the world: x nose, y left, z up; roll in degrees, + leans to its right"""
    f = unit(fwd); l = unit(np.cross((0, 0, 1), f)); u = np.cross(f, l); c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll)); return np.array([f, l * c + u * s, u * c - l * s])
def put(cam, x, y, d):
    """the point that is at (x, y) on the page (widths from the middle, up +), d along the way we look"""
    q = 36 / cam.mm; return cam.eye + d * (cam.f + cam.r * x * q + cam.u * y * q)
class Rig:
    """the tug, and the load it pulls on two lines from its hands: three tanks in a row, the last one first in `tanks`. land: the point its lamp turns to. trail: where the load hangs, metres, in the tug's axes. swing: radians, (sideways, up)"""
    def __init__(s, cam, at, fwd, roll=0., tanks=(1., 1., 1.), land=None, bend=0., trail=(-19., 0., -4.2), swing=(0., 0.), window=1., side=.9):
        s.at, s.R = np.array(at, float), rot(fwd, roll); s.lamp = s.at + np.array(T.LAMP) @ s.R * METRE; s.aim = unit(np.array(land) - s.lamp) if land is not None else s.R[0]
        yaw, pitch, _ = T.aim(s.at / METRE, s.R, (s.lamp + s.aim) / METRE); s.A = T.state(yaw=yaw, pitch=pitch, tanks=(0., 0., 0.), load=0., crew=0., left=0., right=window)
        F = rot(fwd, 0.); s.load = s.at + (np.array(trail) @ F + 19. * (F[1] * -math.sin(swing[0]) + F[2] * -math.sin(swing[1]))) * METRE; X = unit(F[0] + F[1] * swing[0] + F[2] * swing[1]); v = cam.eye - s.load; v = unit(v - X * (v @ X)); s.LR = np.array([X, v, np.cross(X, v)])
        s.LA = T.state(tanks=tanks); s.bend, s.side = bend, side
    def tank(s, k): return s.load + s.LR[0] * 3.7 * (k - 1) * METRE
    def things(s):
        a, l = s.at / METRE, s.load / METRE; f = l + s.LR[0] * 6.9; return [Y.tug(a, s.R, s.A), Y.load_(l, s.LR, s.LA, s.bend, s.side)] + [Y.cord(a + np.array((5.6, q * 6.9, -2.7)) @ s.R, f, .1) for q in (-1, 1)]
def shot(cam, st, W, H, rig, hoops=(), lights=(), scars=(), beam=None, suns=(((.4, -.6, .5), .3, -1),), amb=.06, halo=5., flame=1., Rows=None, glow=.55, beast=None, pitch=6.5):
    """the wall; what is in it; the tug, its load and its light. beam: dict for bore.beam. beast: a function that draws into (picture, depth)"""
    pic = B.view(cam, st, W, H, hoops=hoops, lights=lights, scars=scars, Rows=Rows)
    if beast: beast(pic)
    if beam: B.beam(pic, cam, rig.lamp, rig.aim, **beam)
    cm = copy.copy(cam); cm.eye = cam.eye / METRE; h, w = pic.Z.shape
    L = [Y.sun(*q) for q in suns] + Y.tank_lights(rig.load / METRE, rig.LR, rig.LA, power=glow, reach=6., loose_=True)
    rgb, a, z = Y.layer(rig.things(), cm, L, w, h, ss=1, amb=amb, lines_from=60., pitch=pitch); z = z * METRE; K = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    if halo > 0: r = max(1, round(halo * w / 1920)); b = cv2.dilate(a, K(r)) * (cv2.erode(np.where(a > 0, z, 1e9).astype(np.float32), K(r)) < pic.Z); pic.img = pic.img * (1 - b[..., None]) + LINB[0] * b[..., None]
    k = a * (z < pic.Z); pic.img = pic.img * (1 - k[..., None]) + rgb * (k > 0)[..., None]; pic.Z = np.where(k > .5, z, pic.Z)
    if flame > 0:
        x, y = B.project(cam, rig.lamp, w, h); d = np.linalg.norm(rig.lamp - cam.eye); xi, yi = int(np.clip(x, 0, w - 1)), int(np.clip(y, 0, h - 1))
        if pic.Z[yi, xi] > d - 1.6 * METRE: B.flame(pic, cam, rig.lamp, flame)
    return pic
# ------------------------------------------------------------------ T1: black, a lamp, a piece of wall; a ring; the one behind it, and the one behind that
Q1 = .835
def _on(k):
    """second at which ring k (0 the first there is) has its light"""
    c1, c2 = clock.cue('ring1'), clock.cue('rings_all'); return c1 + (c2 - c1) * (1 - Q1 ** k) / (1 - Q1 ** 26)
def _gone(t): return .85 * t + .010 * max(t - 6, 0) ** 2                                                                              # rings gone past
def _spot(t):
    """where on the wall the light is (y, angle): it goes from ring to ring, a moment before each one is seen; when it has shown them all it keeps its distance"""
    k = sum(sm(_on(i) - .50, _on(i) - .04, t) for i in range(1, 9)); y = 2.35 - _gone(t) * S + k * S; th = .16 - .10 * k + wob(t, (.05, 5.3, .2), (.03, 3.1, .6)) + .30 * sm(9.5, 13.5, t); return mix(y, 2.3, sm(8.0, 9.5, t)), th
def T1(t, W, H):
    y0 = 2.35 - _gone(t) * S                                                         # where the first ring stands now; there is nothing on this side of it
    st = state('violet', d=.30, at=-y0 / S, gain=mix(.080, .115, sm(8.5, 13., t)), cap=mix(.56, .77, sm(8., 12., t)), black=None, glow=0., haze=.17, fill=.12, side=.2, turn=0., rate=.85 / 24, spin=.02 * t, bend=1.1, lean=-1., ahead=19., bright=.86)
    out = []
    for r in B.rows(st):
        if r[0] < y0 - .01: continue
        k = round((r[0] - y0) / S); u = t - _on(k); r[10] *= sm(0, .25, u); r[12] = 4.2 * sm(0, max(1.15 * .93 ** k, .35), u) + .02; r[13] = _spot(_on(k))[1]; out.append(r)
    P = lambda s: wall(st, s[0] + .03, s[1]); come = 1 - (1 - min(t / 2.6, 1.)) ** 3; cam = Cam((0, 0, .05), (.02, 2., -.05), 24)
    at = put(cam, mix(-.64, -.215, come) + .006 * max(t - 2.6, 0), -.085 + .006 * math.sin(t * .8), .95 + .03 * max(t - 4, 0))
    rig = Rig(cam, at, (.955, .25, -.08), 14 + 4 * math.sin(t * .5), land=mix(np.array((.9, 3.2, -.75)), P(_spot(t - .55)), sm(1.1, 2.3, t)), swing=(.05 * math.sin(t * .7), .05 * math.sin(t * .9 + 1)))
    L = [lamp(rig.lamp, P(_spot(t)) - rig.lamp, 6.5, 1.8 * sm(1.2, 1.75, t), 2.6, wrap=.6)]
    pic = shot(cam, st, W, H, rig, lights=L, beam=dict(half=6.5, reach=.55, k=.55, end=1.25, taper=2.5), Rows=np.array(out), suns=(((.5, -.45, .7), .5, -1),), amb=.07); return B.done(pic)
# ------------------------------------------------------------------ T2: across it
def T2(t, W, H):
    st = state('violet', d=.36, at=20., gain=.075, cap=.72, black=None, glow=0., haze=.13, fill=.25, side=3.6, turn=0., bend=.6, lean=.6, ahead=14., back=2.5, bright=.95, skip=(23, 24, 26, 27)); Rows = B.rows(st)
    for r in Rows:                                                                   # in two places three rings have grown into one, with a joint left in it; there the marks are whole
        for y0, j in ((.5, .352), (1.25, .222)):
            if abs(r[0] - y0) < .01: r[14] = 2 * S + TH; r[15] = j; r[1], r[2] = axis(st, r[0]); r[3] = r[4] = r[9] = 0.; r[10] *= 1.5
    yc = .022 * t; cam = Cam((.72, yc, .06), (-.08, yc + .62, .02), 27); y = -.20 + .24 * t
    path = lambda s: keys(s, (0., (.05, 3.34, .22, .40)), (1.35, (.80, 3.105, .28, .56)), (3.05, (.815, 3.095, .28, .56)), (4.45, (1.545, 2.985, .40, .74)), (6.0, (1.565, 2.975, .40, .74)), (8.4, (3.0, 2.86, .36, .65)), (10., (4.0, 2.80, .40, .72))); spot = lambda s: wall(st, *path(s)[:2])
    rig = Rig(cam, (-.45, y, -.13 + .015 * math.sin(t * .6)), (-.03, 1, .03), 10 + 4 * math.sin(t * .4), land=spot(t - .6), swing=(.05 * math.sin(t * .7), .04 * math.sin(t * .8 + 1)))
    a = -.12 - .062 * t; ring_ = hoop((-.32, 1.93, .05), (math.sin(a), math.cos(a), .10 + .018 * t), .50, .05, seed=41, turn=.05 * t, bright=1.1, sides=1.)
    sc = [B.scar(.8075, 3.10, .150, 22, 3, 1., gone=(4, 5, 13, 18), over=(9, 20)), B.scar(1.5575, 2.98, .236, 26, 8, 1., gone=(2, 11, 12, 21), over=(6, 17, 24))]       # as wide as the tug with its load; and a bigger one
    y1, th, r, al = path(t); q = spot(t - .6); d = np.linalg.norm(q - rig.lamp)
    pic = shot(cam, st, W, H, rig, hoops=[ring_], lights=[B.spot(rig.lamp, st, y1 + .10, th + .03, al, 1.14 * r, power=1.09 + .09 * sm(6.3, 7.6, t))], scars=sc, beam=dict(half=math.degrees(math.atan2(.45 * path(t - .6)[2], d)), reach=.35, end=mix(.62, .42, sm(1.6, 2.4, t)) * d), Rows=Rows, suns=(((.6, -.4, .6), .75, -1),), amb=.11); return B.done(pic)
# ------------------------------------------------------------------ H2: too far down; three lights, then two
def H2(t, W, H):
    td = clock.cue('tank_dies'); st = state('wrong', d=.38, at=40.3 + .4 * t, gain=.115, slip=1.7, black=(5.5, .75), glow=.7, haze=.13, fill=.12, side=2.4, rate=.4 / 24, bend=1.8, lean=6., spin=.03 * t, sway=.004 * t)
    gone = t >= td; cam = Cam((0, 0, .02), (.10, 2., -.02), 26, roll=-3); fw = (.94, .34, -.03 + .02 * math.sin(t * .9))
    rig = Rig(cam, put(cam, .16 + wob(t, (.006, 5, 0)), .02 + wob(t, (.008, 3.7, .3)), .305), fw, 8 + 3 * math.sin(t), tanks=(0. if gone else 1., 1., 1.), bend=1. if gone else 0., land=(1., 1.3 + .1 * math.sin(t), .12), swing=(.03 * math.sin(t * .8), .05 * math.sin(t * 1.1 + 1) - (.04 * sm(td, td + 2, t))))
    r = .19; sx = -.17 + (t - td) * .45                                              # where on the page its middle is, in widths
    thing = hoop((sx * 36 / 26 * r, 0., .02), (1., .05, -.05), r + .012, .012, seed=77, turn=.10 * t, d=.30, bright=.42, notch=.003, sides=2.2)
    pic = shot(cam, st, W, H, rig, hoops=[thing], lights=[lamp(rig.lamp, np.array((1., 1.4 + .1 * math.sin(t + .7), .12)) - rig.lamp, 8, 1.4, 1.6, wrap=.5)], beam=dict(half=8, reach=.35, end=1.), suns=(((-.55, -.25, .8), .62, 13),), amb=.10); return B.done(pic)
# ------------------------------------------------------------------ H5: running, looking back. Two round things with a black middle: the way they came, and a mouth
def H5(t, W, H):
    from beast import Beast, draw, light, R0
    v = 2.4; sw = wob(t, (.5, 4.1, 0), (.3, 2.3, .4)); st = state('wrong', d=.51, at=90. + v * t, gain=.085, slip=1.6, black=None, glow=0., haze=.18, fill=.2, side=1. + sw, rate=v / 24, bend=0., lean=0., ahead=1.5, back=12., spin=.3 * t)
    cam = Cam((-.10 + .06 * sw, .62, .10 + .04 * math.sin(2.2 * t)), (-.42 + .05 * sw, -1.2, -.02 + .08 * sw), 24, roll=8 * math.sin(1.5 * t)); still = Cam((-.10, .62, .10), (-.42, -1.2, -.02), 24)
    at = put(still, .20 + .015 * math.sin(1.9 * t), -.04 + .03 * math.sin(2.6 * t), .50); a = wob(t, (.5, .9, 0), (.35, .53, .3)); b = wob(t, (.4, .7, .2), (.25, .41, .6))
    back = sm(4.25, 4.7, t) * (1 - sm(5.5, 5.9, t)); lead = sm(4.0, 4.4, t) * (1 - sm(5.4, 5.8, t)); fwd = lambda a, b: np.array((-1., 1.0 + .35 * a, .45 * b))
    # it gains: small and round at 2 s, as wide as the tug is long at 4, and at the end its nearest teeth are at the bent cage
    r = R0 * 1.3; d = 4.7 * math.exp(-.383 * (t - 2)); hd = put(still, keys(t, (2., -.235), (4., -.25), (8., -.285)) + .012 * math.sin(1.7 * t), keys(t, (2., .02), (4.5, .03), (8., .10)) + .012 * math.sin(1.3 * t + 1), d)
    # from 4 s on it stands steadier on the page than the place does, and turns slowly: near as it is, its rings would flash if it shook with everything else (saga/flash.py: 31% of a window then, 22% now; 25 is the limit)
    hd = mix(hd, put(cam, keys(t, (3.8, -.243), (4.6, -.230), (5.2, -.236), (6., -.264), (7., -.312), (8., -.352)), keys(t, (3.8, .012), (4.6, .040), (5.2, .062), (6., .068), (7., .072), (8., .108)), d), sm(4.0, 5.2, t))
    rig = Rig(cam, at, (-.88, .46, .05 * math.cos(2 * t)), 14 * math.sin(1.7 * t), tanks=(0., 1., 1.), bend=1., land=mix(fwd(a, b), hd, back), swing=(.14 * math.sin(2.1 * t), .14 * math.sin(2.7 * t + 1)))
    bump = lambda c, w: math.exp(-((t - c) / w) ** 2); w = .20 + .60 * bump(3.2, .7) + .45 * bump(6.2, .6); face = unit(mix(unit(cam.eye - hd), unit(rig.tank(0) - hd), w))      # which way it looks: at us, nearly; twice it leans over to them and its side shows
    f0 = .45; rr = 1 - r; y0 = hd[1] - 1.1 - .35 * min(d, 1.5); ring_at = lambda f: np.stack([rr * np.cos(f), y0 + 0 * f, rr * np.sin(f)], -1); c0 = ring_at(np.array(f0)); tan = np.array([-math.sin(f0), 0, math.cos(f0)]); L = np.linalg.norm(hd - c0); q = np.linspace(0, 1, 50)[:, None]
    free = (1 - q) ** 3 * hd + 3 * (1 - q) ** 2 * q * (hd - face * L * .42) + 3 * (1 - q) * q * q * (c0 + tan * L * .35 + np.array((0, .15 * L, 0))) + q ** 3 * c0
    P = np.vstack([free, ring_at(f0 - np.linspace(.05, 6.24, 82))]); lf = np.linalg.norm(np.diff(free, axis=0), axis=1).sum(); aw = lambda q: np.clip((lf + .3 - np.asarray(q) * r) / .6, 0, 1)
    be = Beast(P, r, side=np.array(cam.eye) - P, awake=aw, flat=lambda q: 1 - aw(q), gape=1. + .25 * sm(5.5, 8., t), turn=.3 + .10 * t, tilt=(.08 * math.sin(1.7 * t), .08 * math.cos(1.3 * t)))
    tgt = mix(fwd(wob(t + .25, (.5, .9, 0), (.35, .53, .3)), wob(t + .25, (.4, .7, .2), (.25, .41, .6))), hd, lead); ct = [sm(0, .16, t - 4.4 - .09 * k) for k in range(7)]                    # its light finds only the points of the teeth, ring by ring: the wreaths of T2
    def beast(pic): draw(pic.img, pic.Z, cam, be, st=st, halo=6, mouth=.62, teeth=.25 + .75 * sm(4.6, 5.6, t), catch=ct, lights=[light(rig.lamp, 1.7, 2.2, 15, aim=tgt - rig.lamp, half=11, soft=5)] if lead > .02 else [])
    pic = shot(cam, st, W, H, rig, lights=[lamp(rig.lamp, tgt - rig.lamp, 9, 1.5, 1.6, wrap=.5)], beam=dict(half=9, reach=.4, end=1.1 + 2 * back), suns=(((-.3, .6, .7), .4, -1), ((.6, -.7, .1), .8, 13)), amb=.07, beast=beast); return B.done(pic)
if __name__ == '__main__':
    if sys.argv[1:] == ['bake']: print('tunnel: nothing to bake')
from chase import C3
