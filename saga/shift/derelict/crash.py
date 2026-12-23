"""THE PLACE OF THE CRASH, one model for K1, K2, K4, K5 and D4: the great plane, the fold in it, and the tug as it lies there for good.

    import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / 'derelict')); import crash

    img, Z = crash.draw(cam, W, H, lights=[...], tug=dict(left=1., right=1.))        the place and the tug. img: linear light, float32, (H * SS, W * SS, 3); Z: metres along each pixel's ray, same size, 1e9 where there is nothing
    ... draw your own thing into img wherever it is nearer than Z (and write its distance into Z if more comes after) ...
    S.draw(img, Z, cam, t)                                                           sparks (common/sparks.py) go in the same way
    return burin.down(img, crash.SS)                                                 the finished uint8 picture

    cam       anything with .eye .f .r .u .mm: burin.Cam, wreck.View, or crash.Aim(eye, look, up, mm)
    lights    rows made with crash.lamp(at, power, reach, cls=15, aim=None, half=180, soft=1, near=.05, only=0). cls is the register its brightest step has on a pale plane: 15 their lamp, 14 sparks and windows, 11 or 12 the blue of the thing.
              only: 0 everything, 1 the tug and other separate things, 2 the planes, 6 the tug. power 1 at a metre or two is full; the light falls off as 1 / (1 + (d / reach)^2). Shadows are cast by the tug and the planes.
              A light of your own that stands inside something of yours needs near= (metres it ignores round itself).
    tug       numbers for tugx.state (left, right: the windows; lit, hood: its lamp; arm), or None: no tug. It lies where REST says, or at at=(place, axes)
              It has lost its right arm, and (since C4) its right upper engine: a stump with bent pipes is left. hot: 1..0, how the stump glows (.15 where it lies; 1 in K1, .4 in K4, 0 in D4). pod=0 puts the engine back. The stump is at place_of((-5.7, -3.5, 1.9))
    far, edge how much of the light that has no lamp there is on the planes, and on their thin edges (0..1). K5 will want something like far=.12, edge=.8
    things    more of wreck.thing(...): the small figure

THE PLACE, metres. x: the way they came, towards the right of the page. y: away from the open side, into the picture for a camera on the open side. z: up. The open side is -y: that is where K2, K4, K5 and D4 look from.
    GROUND    z = 0, x < 0: the great pale plane they slide on. Its lines run along x, the way they slide.
    WALL      from the crease (x = 0, straight along y) it goes up at 75 degrees for 6.64 m. Its lines go straight up it.
    SHELF     there the sheet is folded once more and lies level again: z = 6.64, x > 1.78. That is what they step on to in D4 (the tug's face can only be seen from the side on which the wall is at the right, so the plane that goes away to the right is this one).
    THE OPEN EDGE   y = -26, torn, straight-sided. Below it and outside it is nothing: black. TOOTH = (-21, -34, 0) is the point of its longest tooth.
    PLANES    [(a point, the normal), ...] for Sparks(planes=), in the order GROUND, WALL (SHELF is `SHELF`)
THE TUG at the end lies nose down in the fold, its left side hard against the wall, tail up, its right arm gone. The two windows look at the open side and a little to the right (FACE is that direction, EYES the two places).
    REST = (place, axes)       STUMP where the arm was       LAMP the middle of the dead lamp       STEP the edge of its roof, behind the lamp, one step from the shelf       MIDDLE of it all, for aiming a camera"""
import sys, math, pathlib, functools
HERE = pathlib.Path(__file__).resolve().parent
for q_ in (str(HERE), str(HERE.parent / 'common'), str(HERE.parents[1]), str(HERE.parent / 'yard')):       # at the end of the path, so that nobody's own modules are hidden
    if q_ not in sys.path: sys.path.append(q_)
from wreck import *
import tugx as T
SS = 2; FOLD, RISE = 75., 6.64; RUN = RISE / math.tan(math.radians(FOLD)); OPEN = -26.; TOOTH = np.array([-21., -34., 0.]); THIN = .6
NW = np.array([-math.sin(math.radians(FOLD)), 0., math.cos(math.radians(FOLD))]); MITRE = (np.array([0, 0, -1.]) - NW) / (1 + NW[2]); UPW = np.array([math.cos(math.radians(FOLD)), 0., math.sin(math.radians(FOLD))])                 # the wall: which way it faces, and straight up it
GROUND, WALL, SHELF = ((0., 0., 0.), (0., 0., 1.)), ((0., 0., 0.), tuple(NW)), ((RUN, 0., RISE), (0., 0., 1.)); PLANES = [GROUND, WALL]
class Aim:
    """a camera at `eye` looking at `look`, with `up` up on the page"""
    def __init__(s, eye, look, up=(0, 0, 1.), mm=35, roll=0.): s.eye = np.array(eye, float); s.f = unit(np.array(look, float) - s.eye); r = unit(np.cross(s.f, up)); u = np.cross(r, s.f); a = math.radians(roll); s.r = r * math.cos(a) + u * math.sin(a); s.u = u * math.cos(a) - r * math.sin(a); s.mm = mm
    row = View.row
def turn(yaw=0., pitch=0., roll=0.):
    """rows: a thing's own x, y, z axes in the world, degrees"""
    a, b, c = (math.radians(v) for v in (yaw, pitch, roll)); X = np.array([math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b)]); Y = np.array([-math.sin(a), math.cos(a), 0.]); Z = np.cross(X, Y)
    return np.array([X, Y * math.cos(c) + Z * math.sin(c), Z * math.cos(c) - Y * math.sin(c)])
# ------------------------------------------------------------------ the tug, where it stays (worked out from its own surface): on the ground with its left fender, its left engine half a metre into the wall under the edge of the shelf: that is what holds it; the left edge of its roof is a metre from the shelf and .2 m above it
ATT = (-70., -8., -21.); REST = (np.array([-3.7, 1.594, 3.601]), turn(*ATT)); 
def place_of(p, at=None): a = at or REST; return np.array(p, float) @ a[1] + a[0]      # a point of the tug, in the world
FACE = REST[1][0] * .958 - REST[1][2] * .287; EYES = [place_of((3.85, y, 1.85)) for y in (1.32, -1.32)]; STUMP = place_of((.5, -4.4, -.8)); LAMP = place_of(T.LAMP); STEP = place_of((2.2, 2.12, T.ROOF)); MIDDLE = place_of((-1.5, 0., 1.))
def state(**k):
    """tugx.state with its right arm torn off and nothing in its hands (gone=0: the arm is still there; bent=(elbow, wrist): it is where you say), and without its right upper engine, which C4 has had (pod=0: it is still there; hot 1..0: how hot the stump is, .15 where it lies)"""
    gone, bent, pod, hot = k.pop('gone', 1.), k.pop('bent', None), k.pop('pod', 1.), k.pop('hot', .15); q = np.zeros(40); q[:14] = T.state(**{**dict(arm=(1., 1.), hood=.35, lit=0., load=0., crew=0., yaw=.2, pitch=-.3), **k}); q[14] = 2. if bent is not None else gone; q[28], q[29] = pod, hot
    if bent is not None: q[16:22] = np.ravel(bent)
    return q
def tug_thing(at=None, **k): a = at or REST; return thing(TUGK, a[0], a[1], state(**k))
# ------------------------------------------------------------------ the planes
def place(ground=(.34, .0, 70.), wall=(.30, .10), shelf=(.34, .0, 46.), rim=.8, rows=(), size=500., rule=RULE):
    """-> Model. ground, shelf: how pale it is at the fold, and at the other end, so many metres off; wall: at its foot, at its top (all of this times `far` in draw). rows: rows of slots in the ground, (first corner, along the row, along a slot, (step, how many, width, height, depth))"""
    m = Model(); e0 = [(-size, OPEN), (-36., OPEN), (TOOTH[0], TOOTH[1]), (-17.6, OPEN + 1.), (-6., OPEN - 1.8), (0., OPEN)]; e1 = [(0., OPEN), (13., OPEN + 1.6), (21., OPEN - 5.5), (24.5, OPEN + .8), (size, OPEN + .8)]; S = np.array([RUN, 0., RISE]); lift = lambda p, z=0.: np.array([p[0], p[1], z])
    G = [lift(p) for p in e0] + [np.array([0., size, 0.]), np.array([-size, size, 0.])]; H = [lift(p) + S for p in e1] + [np.array([size, size, 0.]) + S * [0, 0, 1], np.array([0., size, 0.]) + S]; a = math.radians(24.); C = [np.array([0., OPEN, 0.]), np.array([0., OPEN, 0.]) + S, np.array([0., size, 0.]) + S, np.array([0., size, 0.])]; o = np.zeros(3)
    m.poly(H, PLANE, np.array([-math.cos(a), -math.sin(a), 0.]) / rule, 0., tone=shelf[:2], g=(S, S + [shelf[2], 0, 0]), tag=0)
    m.poly(G, PLANE, np.array([0., 1., 0.]) / rule, 0., tone=ground[:2], g=(o, o - [ground[2], 0, 0]), tag=1, slots=rows); m.poly(C, PLANE, np.array([0., 1., 0.]) / rule, .5, tone=wall, g=(o, S), tag=2)
    for E_, off, dn, tg in ((e0, o, np.array([0, 0, -1.]), 11), ([(0., OPEN), (0., OPEN)], None, -NW, 12), (e1, S, np.array([0, 0, -1.]), 10)):
        for p, q in zip(E_, E_[1:]):                                                        # its thin edge on the open side: a skin, dark, a skin
            A, B = (lift(p) + off, lift(q) + off) if off is not None else (C[0], C[1]); a_, b_ = dn, dn; u_ = (B - A) / max(abs(B[0] - A[0]), 1e-9)          # at a crease the edges of two sheets meet in a mitre: there the thickness runs along MITRE, kept in the plane of this edge
            if off is None: a_ = b_ = MITRE
            elif q == (0., OPEN): b_ = dn + u_ * MITRE[0]
            elif p == (0., OPEN): a_ = dn + u_ * MITRE[0]
            for d0, d1, mt, tn in ((0., .13, RIM, rim), (.13, THIN - .13, INSIDE, .10), (THIN - .13, THIN, RIM, rim * .8)): m.poly([A + a_ * d0, B + b_ * d0, B + b_ * d1, A + a_ * d1], mt, dn / rule, 0., tone=(tn, tn), tag=tg)
    for P, dn, tg in ((G, np.array([0, 0, -1.]), 21), (C, -NW, 22), (H, np.array([0, 0, -1.]), 20)): m.poly([p + (MITRE if tg == 22 or abs(p[0] - (RUN if tg == 20 else 0.)) < 1e-6 else dn) * THIN for p in P], PLANE, np.array([1., .3, 0.]) / rule, 0., tone=(.03, .03), tag=tg)       # its under side
    return m
@functools.lru_cache(16)
def _place(k): return place(**dict(k)).arrays()
def draw(cam, W, H, lights=(), tug=dict(left=1., right=1.), at=None, things=(), far=.12, edge=.8, amb=.05, amb_from=(.3, -.75, .6), paint=1.35, model=None, ss=SS, dark=0., **k):
    """-> img (linear, supersampled), Z (metres along the ray). See the top of this file. dark: metres after which the planes go into the dark; model: a Model of your own instead of the place (its .arrays()); k: numbers for `place`"""
    if not hasattr(cam, 'row'): cam.row = lambda: View.row(cam)
    keep = {}; ob = list(things) + ([tug_thing(at, **tug)] if tug is not None else [])
    def grab(img, Z, w, h): keep['i'], keep['z'] = img, Z
    press(model or _place(tuple(sorted(k.items()))), cam, W, H, things=ob, lights=list(lights), far=far, edge=edge, amb=amb, amb_from=amb_from, paint=paint, ss=ss, dark=dark, after=grab); return keep['i'], keep['z']
if __name__ == '__main__':                                                                      # the place from the four sides it is seen from: uv run python saga/shift/derelict/crash.py  -> out/shift/wip/derelict/crash.png
    W, H = 960, 540; glow = [lamp(e + FACE * .5, .9, 2.2, cls=14, near=.6) for e in EYES]
    look = [('K4', Aim((-9., -19., 2.2), (-.5, 2., 5.4), mm=30), dict(lights=glow + [lamp((-4., -5., 5.), 1.3, 9., cls=14)], far=.25)),
            ('D4', View(-10., -25., -4., 35, STEP + [.8, 0., 0.], .60, .40, 15.5), dict(lights=[lamp(STEP + [.35, -.1, 1.05], 2.4, 2.0, only=2), lamp(STEP + [.2, -.5, 1.1], .9, 3.0, only=6), lamp(STEP + [2., -12., 3.], .75, 14., only=6)], far=1., wall=(.05, .05), ground=(.05, .0, 60.))),
            ('K5', Aim((-46., -92., 6.), (2., 0., 8.), mm=40), dict(lights=glow, far=.5, edge=1.)),
            ('K2', Aim((-26., -20., 1.6), (-10., 6., 3.2), mm=30), dict(lights=[lamp((-12., 2., 1.0), 1.5, 5., cls=14)], far=.2))]
    out = []
    for n, cam, k in look: im = burin.down(draw(cam, W, H, **k)[0], SS); cv2.putText(im, n, (10, 26), 0, .7, (240, 120, 120), 2); out.append(im)
    print(save(WIP / 'derelict/crash.png', np.vstack([np.hstack(out[:2]), np.hstack(out[2:])])))
