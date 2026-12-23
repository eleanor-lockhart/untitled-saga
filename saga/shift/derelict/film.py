"""K1, K2, K4, D4, D7: the derelict, and the crash on it. uv run python saga/shift/render.py block K4 480 2"""
import sys, math, pathlib, functools
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent / 'common')]
from wreck import *
from tools import sm, mix, two, keys, blink
from sparks import Sparks
from plume import Plume
import clock, crash, tugx as T
turn = crash.turn
cue = clock.cue
@functools.lru_cache(8)
def site(tone=.34, reach=46., rim=.75):
    """the corner of the sheet where everything happens, without the leaves a long way off; the plane goes into the dark in straight steps"""
    s = folded(more=(), size=(-400., 460., 900.)); return lit_by(s, table={(0, 'A'): (tone, 0., (0, 0, 0), (0, reach, 0)), (0, 'B'): (.0, .0, (0, 0, 0), (0, 1, 0)), (1, 'A'): (.05, .0, (0, 0, 0), (0, 20, 0)), (1, 'B'): (.20, .0, (0, 0, 0), (0, 14, 0))}, rim=rim, low=0., high=0.).arrays()
def black(W, H): im = np.zeros((H, W, 3), np.uint8); im[:] = (burin.SRGB[0] * 255 + .5).astype(np.uint8); return im
def lamp_of(P, pos, axes=np.eye(3)):
    """where the glass of the hand lamp is in the world"""
    c, s = math.cos(P[3]), math.sin(P[3]); x, y, z = P[47], P[48], P[49]; return np.array(pos, float) + (P[:3] + np.array([x * c - y * s, x * s + y * c, z])) @ np.asarray(axes)
def ease(u): u = min(max(u, 0.), 1.); return u * u * (3 - 2 * u)
def glow(S, t, k=1., cap=3., reach=7., only=0, near=.3, up=.4, cls=14):
    """the light of some sparks, as a lamp"""
    p, w = S.light(t); return lamp(p + np.array([0, 0, up]), min(k * w, cap), reach, cls=cls, near=near, only=only)
def lit_windows(at, l=1., r=1., k=.55, reach=2.4):
    """what the two windows throw on the plane in front of them"""
    n = at[1][0] * .958 - at[1][2] * .287; return [lamp(crash.place_of((3.85, y, 1.85), at) + n * .5, k * v, reach, cls=14, near=.6, only=2) for y, v in ((1.32, l), (-1.32, r)) if v > 0]
def finish(img): return burin.down(img, crash.SS)
# ------------------------------------------------------------------ K4: the slam
SKIN = np.array([[-9.44, -3.08, -.76], [-9.44, -3.08, -.04], [-9.44, -2.92, -1.16], [-9.44, -2.92, .36], [-9.44, -2.44, -1.64], [-9.44, -2.44, .84], [-9.44, -1.8, -1.88], [-9.44, -1.8, 1.08], [-9.44, 1.8, -1.88], [-9.44, 1.8, 1.08], [-9.44, 2.44, -1.64], [-9.44, 2.44, .84], [-9.44, 2.92, -1.16], [-9.44, 3., .2], [-7.92, -3.4, -2.04], [-7.92, -2.6, -2.84], [-7.92, 2.6, -2.84], [-7.92, 3.4, -2.04], [-7.92, 5.48, 3.], [-7.92, 5.64, 2.36], [-7.84, -5.32, 2.76], [-7.84, 5.16, 3.48], [-7.76, -5.4, 2.2],
                 [-7.76, -5.08, 3.24], [-7.68, -4.68, 3.48], [-7.68, 4.6, 3.8], [-7.6, 5.64, 1.8], [-7.6, 5.8, 2.76], [-7.28, -5.48, 3.], [-7.28, 5.08, 3.8], [-7.28, 5.88, 2.2], [-5.44, -2.52, -2.92], [-4.4, 6.52, 3.16], [-4.16, -5.88, 3.48], [-4., -6.44, 2.2], [-3.92, 6.76, 2.12], [-3.84, 6.36, 3.56], [-3.84, 6.6, 1.72], [-3.76, -6.52, 2.68], [-3.76, 6.76, 3.], [-3.68, 6.84, 2.52], [.16, -4.36, -2.04], [.16, 4.28, -2.12], [.88, -4.36, -2.04], [.88, 4.28, -2.12], [1.44, -4.36, -1.64], [1.44, 4.36, -1.64], [1.68, 4.36, -1.16],
                 [1.76, -2.44, -2.6], [3.12, -1.56, -2.76], [3.12, 1.56, -2.76], [3.28, -2.04, -2.52], [3.28, 2.04, -2.52], [4.32, 1.24, 6.28], [4.56, 1.8, 6.2], [4.64, .92, 6.2], [4.8, 1.4, 6.28], [4.88, -2.52, 2.84], [4.88, 2.12, 5.72], [4.88, 2.44, 2.76], [4.96, -2.76, 4.12], [4.96, 2.76, 4.12], [5.04, -2.44, 4.6], [5.04, 1.08, 6.12], [5.12, 1.64, 6.04], [5.36, 1.16, 5.8]])      # what of the tug can touch anything, but for its arms: from its own surface, right to 5 cm
CHIN = np.array([3.12, 0., -2.76]); CHIN_Y = crash.place_of(CHIN)[1]; DROP = .45           # seconds after the slam at which the tail comes down again
def K4_tug(t, v=54., stop=4 / 24):
    """it comes nose first and a little sideways; the nose stops in four frames and the tail goes on, up: it stands on its chin, leaning on the wall, for a moment, comes round, and drops to where it stays"""
    s = t - cue('slam'); yaw = keys(s, (-.02, -30.), (.17, -38.), (.28, -48.), (DROP, -70.)); pitch = keys(s, (-.02, -7.), (.03, -13.), (.10, -36.), (.17, -52.), (.23, -57.), (.29, -53.), (.36, -36.), (DROP, -8.), (DROP + .06, -13.), (DROP + .14, -7.), (DROP + .22, -8.)); roll = keys(s, (-.02, -3.), (.20, -4.), (.30, -9.), (DROP, -21.))
    R_ = crash.turn(yaw, pitch, roll); S = SKIN @ R_; z = -S[:, 2].min(); x = (NW_[2] * z + .35 + (S @ NW_).min()) / -NW_[0]; D = v * stop / 3; x += -D + v * s if s < 0 else -D * (1 - s / stop) ** 3 if s < stop else 0.
    w = sm(.34, DROP, s); return np.array([x, CHIN_Y - (CHIN @ R_)[1], z]) * (1 - w) + crash.REST[0] * w, R_
NW_ = crash.NW
def K4_lamp(t):
    """1 burning; at light_out one flicker, and out"""
    q = t - cue('light_out'); return 1. if q < -.05 else .15 if q < 0 else .8 if q < .06 else 0.
def rush(t, t0, a=.36, k=8.): s = t - t0; return t if s <= 0 else t0 + s + a * (1 - math.exp(-k * s))      # the burst's own clock: four times as fast in the first frames, then as slow as everything else. It climbs in four frames, hangs, and rains
def rate(t, t0, a=.36, k=8.): s = t - t0; return 1. if s <= 0 else 1 + a * k * math.exp(-k * s)
@functools.lru_cache(1)
def K4_sparks():
    """-> what it drags behind it; the one burst, in three weights, with a trunk; what is thrown about at its foot; the second kick"""
    c = cue('slam'); keel = lambda t: K4_tug(t)[0] + np.array((-2.2, -.6, -2.7)) @ K4_tug(t)[1]; P = crash.PLANES; at = (-1.2, -3.6, .6)
    tail = Sparks(41, 130, c - .62, c, at=lambda t: keel(t) * [1, 1, 0] + [0, 0, .12], vel=(54., 0, 0), aim=(-.55, -.1, .80), cone=(26, 12), side=(0, 0, 1), speed=(5, 27), life=(.35, 1.0), planes=P, carry=.18, size=.05)                     # a few that can be followed, over the body of it (K4_tail)
    push = lambda t: (0., 0., 21. * math.exp(-(t - c) / .55))                              # it comes up out of the fold like water, and is turned off: a trunk under the crown
    k = dict(at=at, vel=push, aim=(-.08, -.05, 1.), side=(1, 0, 0), planes=[crash.GROUND], g=(0, 0, -30.), carry=1.)
    hair = Sparks(42, 2300, c, c + .72, cone=(42, 13), speed=(3, 21), life=(.42, 1.45), size=.016, when=lambda u: u ** 2.6, **k); mid = Sparks(45, 480, c, c + .60, cone=(38, 12), speed=(4, 21), life=(.65, 1.9), size=.055, when=lambda u: u ** 2.8, **k); big = Sparks(46, 74, c, c + .16, cone=(36, 11), speed=(9, 22), life=(1.15, 2.5), size=.16, **k)
    foot = Sparks(43, 900, c, at=at, aim=(-.3, -.2, 1.), cone=(80, 40), side=(1, 0, 0), speed=(3, 19), life=(.35, 1.2), planes=P, g=(0, 0, -30.), size=.04)
    kick = Sparks(44, 420, c + DROP, at=(-2.2, -4.4, .3), aim=(-.55, -.3, .8), cone=(52, 30), side=(1, 0, 0), speed=(3, 15), life=(.25, .8), planes=P, g=(0, 0, -30.), size=.045)
    return tail, hair, mid, big, foot, kick
@functools.lru_cache(1)
def K4_tail(): return Plume(47, spans=((-1., cue('slam')),), back=45., rise=(1., 25.), g=44.)
def K4_root(t): c = cue('slam'); P, R_ = K4_tug(min(t, c)); q = P + np.array((-1.2, -1.6, -2.7)) @ R_; return q[0] + 54. * max(t - c, 0.), q[1] - .6, .06       # when the tug stops, what it has left behind flies on without it
K4_CAM = crash.Aim((-12., -24.6, 1.4), (-2.9, 2., 9.8), mm=16.8)
def K4(t, W, H):
    c = cue('slam'); at = K4_tug(t); tail, hair, mid, big, foot, kick = K4_sparks(); on = K4_lamp(t); lp = crash.place_of(T.LAMP, at); r = rush(t, c); s = t - c; L = lit_windows(at)
    L.append(lamp(np.array([min(at[0][0] + (7. if s < 0 else 0.), -3.), at[0][1] - 4., 3.2]), 1.9 * sm(-.55, -.2, s) * (1 - sm(.0, .5, s)), 8., cls=14, near=6., only=2))      # the light of what it leaves behind goes along the ground with it
    if s > 0: p, w = mid.light(r); L.append(lamp((-2.4, -7., 2.2 + min(p[2] * .3, 3.)), min(.5 * w + .25 * foot.light(r)[1] + .16 * kick.light(t)[1], 3.6) * ease(s / .14), 9., cls=14, near=6.))
    pit = mix(-.17, -.5, sm(-.05, .3, s)); ax = unit(at[1][0] * math.cos(pit) + at[1][2] * math.sin(pit)); beam = np.array([ax[0], ax[1] * .4, ax[2]])      # from the first frame its light is on the ground and on its way up the wall
    if on > 0: L.append(lamp(lp, 2.3 * on, 26., aim=beam, half=11., soft=8., near=1.2))
    img, Z = crash.draw(K4_CAM, W, H, lights=L, tug=dict(left=1., right=1., hot=.4, lit=1. if on > 0 else 0., hood=.0, pitch=pit, arm=(mix(1.1, .3, ease(s / .2)), 1.)), at=at, far=.2, edge=.5, amb=.07)
    if s < .06: fanned(img, Z, K4_CAM, lp, beam, 8.5, .52, 19, 30., end=60.)                # nineteen: seven thick ones that sweep over the wall blink (22% of a patch; these 10%)
    q = min(rate(t, c), 3.) * mix(1.8, 3.4, sm(.35, .85, s)) / 24; k = dict(cuts=(.26, .86)); tail.draw(img, Z, K4_CAM, t, tail=2.5 / 24, **k); K4_tail().draw(img, Z, K4_CAM, t, K4_root(t)); foot.draw(img, Z, K4_CAM, r, tail=q, **k); hair.draw(img, Z, K4_CAM, r, tail=q * 1.15, **k); mid.draw(img, Z, K4_CAM, r, tail=q, **k); kick.draw(img, Z, K4_CAM, t, tail=2 / 24, **k); big.draw(img, Z, K4_CAM, r, tail=q * .9, fat=13., cuts=(.52, .92)); return finish(img)      # they climb short and sharp and fall long
# ------------------------------------------------------------------ K1: a wall where no wall can be
# The tug flies along DIR at the plane z = 0 (the same plane they slide on in K2) and spins; we are BACK metres behind it. The plane's lines are ruled finer or coarser as we are farther or nearer, so that they stand still on the page.
DIVE = math.radians(52.); DIR = np.array([math.cos(DIVE), 0., -math.sin(DIVE)]); UPD = np.array([math.sin(DIVE), 0., math.cos(DIVE)]); SIDE = np.array([0., -1., 0.]); BACK = 40.
def _spin():
    """degrees the lamp has turned, by time. It goes round because the tug does; slower while it looks at the plane, faster while it looks at us; the third time it stays"""
    dt = 1 / 960; n = int(2.6 / dt); a = np.zeros(n); a[0] = -118.; u0 = None
    for k in range(1, n):
        q = a[k - 1]; w = 505. * (1 - .42 * math.cos(math.radians(q)))
        if q > 720 - 66:
            u0 = k if u0 is None else u0; u = min((k - u0) * dt / .74, 1.); w = 292. * (1 - u) ** 2 + 14.
        a[k] = q + w * dt
    return lambda t: float(np.interp(t, np.arange(n) * dt, a))
K1_turned = _spin()
def K1_far(t): return 30. + 150. * (2.4 - t)
def K1_wall(eye, rule, plain=False, tip=math.radians(11.)):
    """the plane, with one crease and one row of slots; they are things and come nearer, its ruling is not and does not. Beyond the crease it tips up towards us, takes the light better, and its lines bend"""
    m = Model(); S = 9000.; a = math.radians(68.); u, v = np.array([math.cos(a), math.sin(a), 0.]), np.array([math.sin(a), -math.cos(a), 0.]); p = np.array([66., 0., 0.]); v2 = v * math.cos(tip) + np.array([0, 0, math.sin(tip)]); w = np.array([0, 1., 0]) / rule; c = -eye[1] / rule; w2 = u * (w @ u) + v2 * (w @ v)
    if plain: m.poly([(-S, -S, 0), (S, -S, 0), (S, S, 0), (-S, S, 0)], PLANE, w, c, tone=(0., 0.), tag=1); return m
    m.poly([p - u * S, p + u * S, p + u * S - v * 2 * S, p - u * S - v * 2 * S], PLANE, w, c, tone=(0., 0.), tag=1, slots=[((-58., -120., 0.), (0., 1., 0.), (1., 0., 0.), (6.4, 30, .7, 28., 6.))]); m.poly([p - u * S, p + u * S, p + u * S + v2 * 2 * S, p - u * S + v2 * 2 * S], PLANE, w2, c + w @ p - w2 @ p, tone=(0., 0.), tag=2); return m
def K1_axes(t, turned):
    """how the tug lies when its lamp has turned so far"""
    th = math.radians(turned); w = t * 3.1 + .8; z = unit(UPD + .20 * (math.cos(w) * SIDE + math.sin(w) * DIR)); x = DIR * math.cos(th) + SIDE * math.sin(th); x = unit(x - z * (x @ z)); return np.array([x, np.cross(z, x), z])
def K1_trail(img, Z, cam, t, P):
    """what flies off the stump: it leaves along the tangent, and because the tug spins it draws a spiral. A few hairlines, A, then E, then D"""
    was = lambda s: np.array([-5.8, -3.7, 1.9]) @ K1_axes(s, K1_turned(s) if s > 0 else K1_turned(0.) + 604. * s); h_, w_ = Z.shape; f = w_ * cam.mm / 36; n = 25
    for k, life in ((.34, .30), (.42, .22), (.50, .34), (.58, .18), (.66, .27)):
        a = np.linspace(0, 1, n) * life; X = np.array([P + was(t - q) + (was(t - q + .004) - was(t - q - .004)) / .008 * q * k - DIR * 8. * q for q in a]) - cam.eye; D = X @ cam.f
        if D.min() < 2: continue
        x, y, far = w_ / 2 + f * (X @ cam.r) / D, h_ / 2 - f * (X @ cam.u) / D, np.linalg.norm(X, axis=1); wide = 3.4 * w_ / 3840 * 2 * (1 - np.linspace(0, 1, n)) ** .6 + .5 * w_ / 1920
        for i in range(n - 1):
            u, v = int(np.clip(x[i], 0, w_ - 1)), int(np.clip(y[i], 0, h_ - 1))
            if Z[v, u] < far[i] - .5: continue                                         # behind the tug
            dx, dy = x[i + 1] - x[i], y[i + 1] - y[i]; l = math.hypot(dx, dy) + 1e-9; nx, ny = -dy / l / 2, dx / l / 2; q = np.array([[x[i] + nx * wide[i], y[i] + ny * wide[i]], [x[i + 1] + nx * wide[i + 1], y[i + 1] + ny * wide[i + 1]], [x[i + 1] - nx * wide[i + 1], y[i + 1] - ny * wide[i + 1]], [x[i] - nx * wide[i], y[i] - ny * wide[i]]])
            cv2.fillConvexPoly(img, np.clip(q * 16, -2 ** 21, 2 ** 21).round().astype(np.int32), [float(c) for c in LIN[10 if i < n * .14 else 14 if i < n * .62 else 13]], cv2.LINE_AA, 4)
def K1(t, W, H):
    D = K1_far(t); turned = K1_turned(t); n = 0 if turned < 180 else 1 if turned < 540 else 2; th = math.radians(turned); P = -DIR * D; R_ = K1_axes(t, turned); x = R_[0]; at = (P, R_)
    c = math.cos(th); eye = P - DIR * BACK + SIDE * mix(14.5, 8.5, sm(1.75, 2.35, t)) + UPD * 6.; cam = crash.Aim(eye, eye + DIR, UPD, mm=24, roll=-8.); rule = RULE * eye[2] / 60.
    far = -unit(DIR + .20 * SIDE + .135 * UPD) * 900.; L = []                             # its light is thrown from a long way behind it, so that its shadow is on the wall, the size it is
    if c > .12:
        half, soft, k = ((11., 9., .46 * sm(.10, .36, math.sin(th))), (21., 11., .82), (13., 26., .80))[n]      # first a dim piece of it, away to the side; then half the picture; then all of it
        q = (SIDE * (math.tan(th) + (.11, 0., 0.)[n]) + np.array([1., 0, 0]) * (.05, .10, .0)[n]) * D; l = np.linalg.norm(q - far); g = lambda a: math.degrees(math.atan(D / c ** .5 * math.tan(math.radians(a)) / l)); L.append(lamp(far, k, 1e6, aim=unit(q - far), half=g(half), soft=g(half + soft) - g(half), near=2., only=2, hard=300.))
        if n == 2: l = np.linalg.norm(far); g = lambda a: math.degrees(math.atan(D * math.tan(math.radians(a)) / l)); L.append(lamp(far, 1.25 * c ** .6 / (1 + (D / 52.) ** 2), 1e6, aim=-far, half=g(6.), soft=g(78.) - g(6.), near=2., only=2, hard=300.))      # near enough now for all of its light to count: the wall is the whole picture
    lp = crash.place_of(T.LAMP, at); A = np.zeros(40); A[:14] = T.state(arm=(1.25, 1.1), hood=0., lit=1., load=0., crew=0., left=1., right=1., yaw=0., pitch=0.); A[28] = A[29] = 1.                    # one engine short, and hot
    return press(K1_wall(eye, rule, n == 0), cam, W, H, things=[thing(TUGK, P, R_, A)], lights=L, far=0., edge=0., amb=.05, amb_from=-DIR, pitch=(5.6, 6.6, 9.4)[n], after=lambda img, Z, w_, h_: (K1_trail(img, Z, cam, t, P), fanned(img, Z, cam, lp, unit(x), 8.5, .62, 7, 46., ground=0.)))
# ------------------------------------------------------------------ K2: the slide
# Everything here is counted from a point that runs along the ground with the camera at V metres a second; `far` places (slots, scratch) come past it.
BELLY = np.array([[-7.96, -2.72, -2.74], [-7.96, 2.74, -2.74], [-7.78, -2.54, -2.92], [-7.78, 2.56, -2.92], [.26, -4.28, -2.14], [.32, 4.3, -2.14], [.68, 4.3, -2.14], [.74, -4.28, -2.14], [.92, 4.3, -2.08], [3.14, -1.64, -2.74], [3.14, 1.66, -2.74], [3.2, -1.94, -2.62], [3.26, 1.9, -2.62]])      # what can touch the ground, from the tug's own surface: right to a centimetre
V = 80.; K2_X0 = -380.; LONG = UPPER + FORE
def shudder(t, a): f = round(t * 24); return a * (1 if f % 2 else -1) * (.55 + .45 * burin.h2(f, 3))                                                    # on ones, never the same twice
RUNS = (.10, .60, 1.52, 1.98, 2.72, 3.12)                                             # when a crease of the plane goes by under the tug
def bump(t, w=.11): return max((math.exp(-((t - r - .03) / w) ** 2 * 4) for r in RUNS if t > r - .02 and r > 1.3), default=0.)
def K2_tug(t):
    """-> where it is and how it lies. h is how high its lowest point is over the plane"""
    a, b, c, e = cue('touch'), cue('bounce'), cue('down_again'), cue('arm_off'); u = (t - b) / (c - b); hop = bump(t)
    h = 9.5 * (1 - t / a) ** 1.25 if t < a else 4 * 2.3 * u * (1 - u) if b < t < c else .30 * hop
    yaw = keys(t, (0., -6.), (a, -10.), (b, -13.), (c, -36.), (c + .22, -30.), (1.86, -12.), (e - .12, -20.), (e + .10, -46.), (e + .42, -37.), (3.05, -20.), (3.6, -30.)); pitch = keys(t, (0., 9.), (a, 5.), (a + .16, -3.), (b - .1, 1.), (b + .1, 5.), (c, -6.), (c + .10, -15.), (c + .34, -8.), (e, -8.), (e + .10, -11.), (e + .4, -8.), (3.6, -9.)) + 2.6 * hop
    roll = keys(t, (0., -14.), (a, -4.), (a + .2, 3.), (b, 1.), (c, 12.), (c + .14, -5.), (c + .5, 2.), (1.9, 5.), (e - .05, 1.), (e + .10, -10.), (e + .5, 3.), (3.1, 5.), (3.6, 0.)); x = keys(t, (0., -9.), (a, 0.), (b, -2.4), (c, 1.2), (c + .3, -3.4), (1.95, -4.6), (e - .1, .6), (e + .16, -3.2), (2.95, -4.2), (3.6, 1.6)); y = keys(t, (c, 1.6), (1.9, 2.6), (e, 1.2), (e + .3, .4), (3.6, 1.8))
    k = 1. if a < t < b else 1.5 * math.exp(-(t - c) / .5) + .5 if t > c else 0.; R_ = crash.turn(yaw, pitch + shudder(t, .22 * k), roll + shudder(t + .5, .3 * k)); return np.array([x, y, h + abs(shudder(t, .05 * k)) - (BELLY @ R_)[:, 2].min()]), R_
SH = np.array([.5, 3.9, -.9])
def K2_wrist(t):
    """the right hand, in the tug's own axes with y counted outward: held in, let down on to the ground, caught there while the tug goes on"""
    e = cue('arm_off'); hold = np.array([3.9, 6.1, -2.1]); tc = e - 4 / 24; P, R_ = K2_tug(min(t, tc)); d = R_ @ (np.array([P[0] + 6.6, P[1] - 5.6, .35]) - P); down = d * [1, -1, 1]
    if t < tc: return mix(hold, down, ease((t - (tc - .42)) / .36))
    w = P + (down * [1, -1, 1]) @ R_; P, R_ = K2_tug(t); w = w - [V * (t - tc), 0, 0]; return (R_ @ (w - P)) * [1, -1, 1]
def elbow(w, pole=(-.35, .75, .6)):
    d = w - SH; l = np.linalg.norm(d); u = d / l
    if l >= LONG - .01: return SH + u * UPPER, SH + u * LONG
    a = (UPPER ** 2 - FORE ** 2 + l * l) / (2 * l); a = min(max(a, -UPPER), UPPER); n = np.array(pole, float); n = unit(n - u * (n @ u)); return SH + u * a + n * math.sqrt(max(UPPER ** 2 - a * a, 0)), w
STRAIGHT = np.array([.5, 3.9 + UPPER, -.9, .5, 3.9 + LONG, -.9]); ARM_MID = np.array([.5, 3.9 + LONG * .55, -.9]) - LIMB      # a loose arm lies along its own y
@functools.lru_cache(1)
def K2_torn():
    """how the arm lay in the moment it came off: the middle of it, and its axes"""
    e = cue('arm_off'); P, R_ = K2_tug(e); s = P + (SH * [1, -1, 1]) @ R_; w = P + (K2_wrist(e) * [1, -1, 1]) @ R_; y = unit(w - s); z = unit(np.array([0, 0, 1.]) - y * y[2]); return s + y * LONG * .55, np.array([np.cross(y, z), y, z])
def K2_arm(t):
    """end over end, up and towards us, twice over in half a second: -> place, axes, its two ends"""
    C, A = K2_torn(); s = t - cue('arm_off'); C = C + np.array([-17., -19.5, 15.5]) * s + np.array([0, 0, -7.]) * s * s; a = math.radians(1500.) * s * (1 - .28 * s); n = unit([.10, -1., .16]); K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]]); Q = np.eye(3) - math.sin(a) * K + (1 - math.cos(a)) * K @ K      # rows are turned, so the sign is the other way round
    A = A @ Q; return C - ARM_MID @ A, A, C - A[1] * LONG * .50, C + A[1] * LONG * .45
@functools.lru_cache(1)
def K2_sparks():
    a, b, c, e = cue('touch'), cue('bounce'), cue('down_again'), cue('arm_off'); G = [crash.GROUND]; back = (-V, 0, 0); g = (0, 0, -42.)
    def under(t):                                                                       # somewhere along the belly, on our side of it: another place for every spark
        P, R_ = K2_tug(t); f = (t * 7919.13) % 1.; g_ = (t * 3571.7) % 1.; q = P + np.array([mix(2.6, -7.6, f ** 1.6), mix(-2.6, .8, g_), -2.7]) @ R_; q[2] = .10; return q
    def kick(u, q=[r + .03 for r in RUNS if r > 1.4]): i = min(int(u * len(q)), len(q) - 1); v = u * len(q) - i; return (q[i] + .13 * v ** 1.6 - (c + .1)) / (3.6 - c - .1)      # at every crease the tail kicks
    k = dict(vel=back, planes=G, g=g, side=(0, 0, 1)); hand = lambda t: K2_tug(t)[0] + (K2_wrist(t) * [1, -1, 1]) @ K2_tug(t)[1] * 1.
    return [Sparks(21, 70, a, b, at=under, aim=(-.5, -.12, .8), cone=(30, 14), speed=(5, 24), life=(.17, .45), carry=.7, size=.05, **k),                    # a few that can be followed, over the body of the tail (K2_tail)
            Sparks(22, 160, c, at=under(c + .01), aim=(-.4, -.3, .9), cone=(50, 34), speed=(5, 26), life=(.3, .9), carry=.55, size=.05, **k),
            Sparks(23, 130, c, 3.75, at=under, aim=(-.5, -.10, .86), cone=(27, 11), speed=(8, 33), life=(.18, .42), carry=.62, size=.055, **k),
            Sparks(24, 160, e - 9 / 24, e, at=hand, aim=(-.5, -.5, .7), cone=(40, 30), speed=(3, 15), life=(.2, .7), carry=.7, **k),
            Sparks(25, 420, e, at=lambda t: K2_tug(t)[0] + np.array([.5, -4.5, -.9]) @ K2_tug(t)[1], aim=(-.6, -.6, .5), cone=(70, 60), speed=(4, 22), life=(.25, .8), carry=.3, **k),
            Sparks(26, 900, e, e + .60, at=lambda t: K2_arm(t)[2], vel=lambda t: (K2_arm(t + .01)[2] - K2_arm(t - .01)[2]) / .02, aim=(0, 0, 1.), cone=(170, 170), speed=(.5, 4.5), life=(.16, .5), carry=.30, size=.03, planes=G, g=(0, 0, -20.)),      # its torn end draws a spiral
            Sparks(27, 130, c + .1, 3.6, at=under, aim=(-.35, -.10, .95), cone=(22, 10), speed=(14, 38), life=(.45, 1.2), carry=.58, when=kick, size=.04, **k),
            Sparks(28, 1500, c, 3.75, at=under, aim=(-.5, -.10, .86), cone=(30, 12), speed=(6, 36), life=(.2, .6), carry=.62, size=.010, **k),      # hairlines
            Sparks(29, 26, c + .2, 3.7, at=under, aim=(-.5, -.10, .86), cone=(20, 9), speed=(10, 30), life=(.3, .6), carry=.6, size=.06, **k)]      # and one white one in a tenth of a second
@functools.lru_cache(1)
def K2_tail(): return Plume(31, spans=((cue('touch'), cue('bounce')), (cue('down_again'), 9.)))
def K2_hot(t): return mix(1., .4, sm(0., 3.6, t))                                          # the stump of the engine they have lost
def K2_root(t):
    """where the tail leaves the ground: under the nose, but it follows with a third of a second's sloth. Tied to the nose it swings at 74 px a frame, and blinks"""
    r = [(P + np.array([1.6, -2.7, 0.]) @ crash.turn(math.degrees(math.atan2(A[0][1], A[0][0]))))[:2] for P, A in (K2_tug(t + a) for a in np.linspace(-.17, .17, 9))]; q = np.mean(r, 0); return q[0], q[1] - .6, .06
def K2_glow(t): return keys(t, (.29, 0.), (.47, 2.4), (.80, 1.85), (1.08, .15), (1.29, 0.), (1.47, 2.6), (1.75, 1.75), (2., 1.25), (2.35, 1.25), (2.6, 1.15), (3., 1.3), (3.6, 1.2))      # what the tail gives, on the plane and on the hull: never faster than four frames
def K2_big(t): return keys(t, (.30, .62), (.8, .66), (1.30, .85), (1.50, 1.12), (1.8, 1.)) * (1 + .20 * max((math.exp(-((t - r - .12) / .10) ** 2) for r in RUNS if r > 1.3), default=0.))
def K2_ground(t):
    """the plane, the rows of slots that go by, and the scratch: black, with one bright edge"""
    m = crash.place(ground=(.42, .42, 70.), rows=[((K2_X0 + V * q, -21., 0.), (0., 1., 0.), (1., 0., 0.), (3.2, 40, .35, 14., 3.)) for q in (.62, 1.86, 2.9)]); a, b, c = cue('touch'), cue('bounce'), cue('down_again')
    for k, r in enumerate(RUNS):                                                          # its own creases: a pale line and a dark one beside it, right across, a little aslant
        x = K2_X0 + V * r + 1.; e = np.array([[-.26, .06, -.18, .12, -.10, .22][k], 1., 0.]); e /= np.linalg.norm(e); f = np.array([e[1], -e[0], 0.]); p = np.array([x, 0., .012])
        for u0, u1, mt, tn in ((-.11, .11, RIM, 1.), (.11, .30, HOLE, 0.)): m.poly([p - e * 26 + f * u0, p + e * 420 + f * u0, p + e * 420 + f * u1, p - e * 26 + f * u1], mt, f * 40., 0., tone=(tn, tn), tag=31)
    at = lambda q, y: np.array([K2_X0 + V * q + K2_tug(q)[0][0] + 1.5, y, .015])
    for t0, t1 in ((a, min(t, b)), (c, t)):
        if t1 <= t0: continue
        for y0, y1, mt, tn in ((-1.45, -.75, HOLE, 0.), (-1.60, -1.45, RIM, .95)): m.poly([at(t0, y0), at(t1, y0), at(t1, y1), at(t0, y1)], mt, (0, 40., 0), 0., tone=(tn, tn), tag=30)
    return m.arrays()
def arm_only(img, Z, cam, C, r=7.6):
    """the pixels of the loose arm, and what is in them: it is nearer than the tail, whose streaks would lie over it"""
    h, w = Z.shape; f = w * cam.mm / 36; j, i = np.nonzero(Z < np.linalg.norm(C - cam.eye) + r); d = cam.f + ((i + .5 - w / 2) / f)[:, None] * cam.r + ((h / 2 - j - .5) / f)[:, None] * cam.u; p = cam.eye + d * (Z[j, i] / np.linalg.norm(d, axis=1))[:, None]; q = (np.linalg.norm(p - C, axis=1) < r) & (p[:, 2] > .06); return (j[q], i[q]), img[j[q], i[q]].copy()
COUGHS = ((1.70, 1.), (1.83, .7), (2.96, .9))                                         # fuel still comes to where the engine was
def cough(img, Z, cam, at, s, k):
    """three frames of flame out of the stump on our side, where the engine was: ruled like everything that burns here, lines that leave the whole break and draw together, E, with A in the middle"""
    n = int(s * 24 + 1e-6)
    if s < 0 or n > 2: return
    L, w = ((3.6, .85), (5.6, .95), (3.0, .60))[n]; h_, w_ = Z.shape; f = w_ * cam.mm / 36; M = np.zeros((h_, w_), np.uint8), np.zeros((h_, w_), np.uint8); p0 = np.array([-5.5, -3.2, 1.7]); way_ = unit([-.86, -.46, .20]); e = np.linspace(0, 1, 12)
    for j in range(15):
        v = (j - 7) / 7.; l = L * k * (1.05 - .62 * abs(v)) * (.70 + .55 * burin.h2(j * 7 + 3, n + 11)); bow = v * w * (.45 + .55 * np.minimum(e * 5, 1)) * (1 - .75 * e ** 1.3) + .10 * np.sin(e * 5 + j * 1.7 + n * 2.) * e
        for m, q in zip(M, (1., .50 - .42 * abs(v) if abs(v) < .7 else 0.)):
            if q <= 0: continue
            c = p0 + np.outer(e * l * q + (1 - e) * 1.1 * burin.h2(j * 3 + 1, n + 5), way_) + np.outer(np.interp(e * q, e, bow), (0, 0, 1.)); u = np.outer(.085 * np.minimum(1., (1 - e) * 2.2) ** .8 * np.minimum(1., .15 + e * 7), (0, 0, 1.)); X = np.array([crash.place_of(y, at) for y in np.concatenate([c + u, (c - u)[::-1]])]) - cam.eye; D = X @ cam.f
            if D.min() < 1: return
            cv2.fillPoly(m, [(np.stack([w_ / 2 + f * (X @ cam.r) / D, h_ / 2 - f * (X @ cam.u) / D], 1) * 16).round().astype(np.int32)], 255, cv2.LINE_AA, 4)
    j, i = np.nonzero(M[0] | M[1]); g = Z[j, i] > np.linalg.norm(crash.place_of(p0, at) - cam.eye) - 1.9; j, i = j[g], i[g]      # in front of the bent pipes: the end of one, dark in the white, was an eye in a head
    for m, r in zip(M, (14, 10)): c = (m[j, i] / 255.)[:, None].astype(np.float32); img[j, i] = img[j, i] * (1 - c) + LIN[r] * c
def K2_cam(x=0.): return crash.Aim((x + 5., -20.5, 1.35), (x - 7.4, 2., 9.0), mm=20)
def K2(t, W, H):
    o = np.array([K2_X0 + V * t, 0., 0.]); P, R_ = K2_tug(t); at = (P + o, R_); e = cue('arm_off'); S = K2_sparks(); L = lit_windows(at, k=.7, reach=3.); things = []
    L.append(lamp(o + [P[0] - 3., -4.2, 1.7], K2_glow(t), 7., cls=14, near=1.6))
    ax = unit(R_[0] * math.cos(.16) - R_[2] * math.sin(.16)); L.append(lamp(crash.place_of(T.LAMP, at), 2.6, 15., aim=ax, half=15., soft=8., near=1.2)); q = dict(gone=1.) if t >= e else dict(gone=0., bent=elbow(K2_wrist(t)))
    if t >= e:
        p, A, s, h = K2_arm(t)
        if p[1] > -19.: things.append(thing(ARMK, p + o, A, STRAIGHT, rad=8.3)); L.append(lamp(s + o, 1.1 * min(S[5].light(t)[1], 2.), 3., cls=14, near=.9))
    img, Z = crash.draw(K2_cam(o[0]), W, H, lights=L, tug=dict(left=1., right=1., lit=1., hood=0., pitch=-.16, arm=(.45, .45), hot=K2_hot(t), **q), at=at, things=things, far=.42, edge=.5, amb=.12, model=K2_ground(t), dark=75.)
    keep = None
    if t >= e and things: keep = arm_only(img, Z, K2_cam(o[0]), things[0][1:4] + ARM_MID @ things[0][4:13].reshape(3, 3))
    for k, q in COUGHS: cough(img, Z, K2_cam(o[0]), at, t - k, q)
    run = lambda js: [S[j].draw(img, Z, K2_cam(), t, tail=q / 24, cuts=(c, .86)) for j, q, c in js]
    run(((7, 3, 0.), (2, 3, 0.), (6, 3, 0.)))                                             # those that run go behind the body of the tail: over it they would make it blink
    K2_tail().draw(img, Z, K2_cam(), t, K2_root(t), K2_big(t))
    run(((3, 1.5, .2), (0, 3, .15), (1, 2.5, .15), (8, 3, .7)))
    if keep is not None: img[keep[0]] = keep[1]
    for j in (4, 5): S[j].draw(img, Z, K2_cam(), t)
    return finish(img)
# ------------------------------------------------------------------ D4: the step, and two windows
def on_roof(p, R=crash.REST):
    """the point of the tug's roof that lies under (x, y) of the world"""
    n = R[1][2]; o = R[0] + n * T.ROOF; return np.array([p[0], p[1], o[2] - (n[0] * (p[0] - o[0]) + n[1] * (p[1] - o[1])) / n[2]])
def body(at, yaw, fr, fl, **k):
    """a stance whose boots are at two places in the world. at: x, y of the hips' middle and the height the hips count from"""
    a = math.radians(yaw); c, s = math.cos(a), math.sin(a); f = lambda p: ((p[0] - at[0]) * c + (p[1] - at[1]) * s, -(p[0] - at[0]) * s + (p[1] - at[1]) * c); return stance(at=at, yaw=yaw, footr=f(fr), footl=f(fl), rise_r=fr[2] - at[2], rise_l=fl[2] - at[2], **k)
E4 = crash.place_of((2.72, 2.12, T.ROOF)); Y4 = float(E4[1]); X4 = crash.RUN; Z4 = crash.RISE       # where on the edge of the roof they cross; the shelf begins at X4
OFF = cue('windows_out') + .8                                                          # they have looked long enough
def D4_figure(t):
    """down the roof in three steps, behind the dead lamp to the edge, the lamp out over the gap. The far foot goes first and lands; they stand astride it for half a second; the near one passes it; one more step; then they turn round on the spot, two small steps, and look at the tug; and at the end they turn from it, to the right, and lift the lamp at what is there"""
    t0 = cue('steps_off'); way = lambda a, side: (E4[0] - .20 + .902 * a + .431 * side, Y4 - .01 + .431 * a - .902 * side)                          # down the roof to the edge: a metres still to go (counted below nothing), side metres to their right
    r = [on_roof(way(-1.95, .11)), on_roof(way(-1.0, .12)), on_roof((E4[0] - .16, Y4 - .15)), np.array([X4 + .86, Y4 - .06, Z4]), np.array([X4 + 1.42, Y4 + .10, Z4]), np.array([X4 + 1.74, Y4 - .42, Z4])]; l = [on_roof(way(-1.5, -.11)), on_roof(way(-.48, -.12)), np.array([X4 + .24, Y4 + .14, Z4]), np.array([X4 + 1.44, Y4 + .30, Z4]), np.array([X4 + 1.62, Y4 - .16, Z4])]
    def foot(P, moves):
        """every move of a foot: from, to, how high"""
        p = P[0]
        for k, (u, v, h) in enumerate(moves): q = sm(u, v, t); p = p + (P[k + 1] - p) * q + np.array([0, 0, h * math.sin(math.pi * q) ** .8])
        return p
    fl = foot(l, ((.34, .70, .09), (t0 - .14, t0 + .48, .20), (t0 + 1.48, t0 + 1.86, .11), (t0 + 2.30, t0 + 2.56, .07))); fr = foot(r, ((-.02, .34, .09), (.70, 1.02, .08), (t0 + .78, t0 + 1.40, .17), (t0 + 1.88, t0 + 2.28, .08), (OFF + .22, OFF + .60, .08)))
    w = keys(t, (0., .5), (t0 - .35, .56), (t0 - .02, .86), (t0 + .30, .62), (t0 + .48, .47), (t0 + .72, .42), (t0 + 1.06, .08), (t0 + 1.26, .20), (t0 + 1.52, .84), (t0 + 1.80, .60), (t0 + 2.00, .14), (t0 + 2.24, .46), (t0 + 2.40, .82), (t0 + 2.7, .5), (OFF + .05, .5), (OFF + .22, .12), (OFF + .56, .30), (OFF + .85, .5)); h = fr * w + fl * (1 - w)      # how much of them is over the near foot
    q = 1 - sm(t0 - .28, t0 - .04, t); a = -1.72 * max(1 - t / 1.2, 0.) ** 1.12; h = h + (on_roof(way(a, 0.)) - h) * q                                  # and on the roof they simply walk
    e = min(r[2][2], on_roof((E4[0] - .24, Y4))[2]); base = keys(t, (t0 + .05, e), (t0 + .50, Z4 + .04), (t0 + 1.0, Z4)); base = base + (h[2] - base) * q; crouch = keys(t, (0., .14), (t0 - .45, .15), (t0 - .05, .15), (t0 + .42, .33), (t0 + .72, .31), (t0 + 1.08, .13), (t0 + 1.4, .07), (t0 + 1.9, .05), (t0 + 2.7, .02), (OFF, .02), (OFF + .3, .05), (OFF + .85, .01))
    yaw = keys(t, (0., -66.), (t0 - .5, -72.), (t0 - .08, -90.), (t0 + 1.50, -90.), (t0 + 2.62, 118.), (OFF, 118.), (OFF + .85, 263.))                                                                                              # round by the far side: we see their back for a moment, then the lamp again
    look = (keys(t, (0., 0.), (t0 + 1.3, 0.), (t0 + 1.7, 42.), (t0 + 2.6, 4.), (4.2, 0.), (4.5, -6.), (5.2, -6.), (5.5, 4.), (OFF - .08, 4.), (OFF + .22, 44.), (OFF + .85, 6.)), keys(t, (0., -22.), (t0, -26.), (t0 + 1.2, -14.), (t0 + 2.6, -20.), (5.2, -20.), (OFF, -26.), (OFF + .3, -10.), (OFF + .85, 9.))); go = sm(t0 - .3, t0, t) * (1 - sm(t0 + 1.0, t0 + 1.6, t))
    hr = keys(t, (0., (.24, .42, 1.10)), (t0 - .35, (.20, .52, 1.12)), (t0 + .4, (.16, .58, 1.08)), (t0 + 1.0, (.20, .54, 1.08)), (t0 + 1.7, (.30, .38, 1.02)), (t0 + 2.7, (.26, .34, .98)), (OFF - .5, (.26, .32, .96)), (OFF, (.26, .32, .95)), (OFF + .45, (.24, .46, 1.16)), (OFF + .88, (.13, .62, 1.56))); hl = keys(t, (0., (-.30, .04, .86)), (t0 - .1, (-.50, -.16, 1.06)), (t0 + .9, (-.52, -.18, 1.04)), (t0 + 1.6, (-.30, .06, .86)))
    return body((h[0], h[1], base), yaw, fr, fl, hips=crouch, lean=keys(t, (t0 - .5, 5.), (t0, 13.), (t0 + .9, 11.), (t0 + 1.7, 4.), (5.2, 2.), (OFF, 3.), (OFF + .85, -3.)), look=look, hr=hr, er=(.8, -.6, -.5), hl=hl, lamp=1, breath=clock.lung('D4', t), cloth=(-.02, -.03 - .06 * go))
@functools.lru_cache(1)
def D4_late():
    """the last of it: two spits, before the first window goes"""
    p = crash.place_of((-5.7, -3.7, 1.9)); return [Sparks(k, n, u, at=p, aim=(-.3, -.3, 1), cone=36, speed=(2., v), life=(.35, 1.2), planes=crash.PLANES, size=.035) for k, n, u, v in ((61, 16, .42, 7.), (62, 9, 3.15, 6.))]
D4_CAM = dict(yaw=-19., pitch=-21., roll=-4., mm=35, p=(E4[0] + .75, Y4, E4[2] + .2), px=.60, py=.40, dist=12.6)       # from here one sees past the dome of the dead lamp to the step, and into both windows
def eye_out(t, at_): return 1. if t < at_ else 0.
def D4(t, W, H, **kc):
    P = D4_figure(two(t)); lp = lamp_of(P, (0, 0, 0)); q = {**D4_CAM, **kc}; cam = View(q['yaw'], q['pitch'], q['roll'], q['mm'], q['p'], q['px'], q['py'], q['dist']); t0 = cue('steps_off'); near = 1 - sm(t0 + .3, t0 + 1.6, t); go = sm(OFF + .12, OFF + .80, t); by = sm(.25, t0, t); wl, wr = eye_out(t, cue('windows_out')), eye_out(t, cue('window1'))
    L = lantern(lp, 1., s=1 + .45 * go, plane=2.4, body=.66, up=(1.5, .5, .6), front=(.10, -.60, -.10), fill=.56); them = [[*v[:13], 4, *v[14:]] for v in L if v[13] == 1]; tug = [[*v[:4], v[4] * (1 - go) * (1. if v[12] < .1 else mix(.1, 1., by)), *v[5:13], 6, *v[14:]] for v in L if v[13] == 1]      # when they turn away the light goes with them, and the tug is left to the dark
    L = [v for v in L if v[13] != 1] + them + tug + [lamp(lp + np.array([mix(-.25, -.6, by), mix(.25, -.8, by), mix(1.15, .9, by)]), 1.25 * mix(.35, 1., near) * (1 - go), 2.6, near=1.6, only=6), lamp(crash.STEP + np.array([5.5, -11., 3.5]), mix(.22, .80, near) * (1 - go), 14., near=.3, only=6)]
    img, Z = crash.draw(cam, W, H, lights=L, tug=dict(left=wl, right=wr, hot=0.), things=[thing(MINIK, (0, 0, 0), None, P)], far=1., edge=.76, amb=mix(.08, .012, go), wall=(.06, .03), ground=(.05, .0, 40.), paint=1.35)
    for s in D4_late(): s.draw(img, Z, cam, t)
    point(img, Z, cam, lp, 0., 2, 6., 1.3); return finish(img)
# ------------------------------------------------------------------ D7: back, and back
RINGS = way((-1500., 3000., 2500.), (.20, .95, -.10), R=5200., first=-1, n=30, gone=((95., 200., -9, 8), (200., 262., -2, 3)))
def derelict(D, W, tone=.24, rim=.85, smear=0.):
    """the whole thing, seen from D metres: the level leaf and the one under it, and the great leaves that all run down to the place where they stand"""
    px = D * 36 / 35 / W; th = max(THICK, 1.35 * px); k = sm(math.log(300.), math.log(1500.), math.log(D)); m = corner(tone=tone, reach=max(40., .55 * D), rim=rim, thick=th, under=((.05, 0.), (.16, .02)), line=1.1 * px, dark=(mix(1., .12, k), (CORNER, 0, 0), (CORNER - .11 * D, 0, 0))); fan(m, th, D, corner=mix(1., .10, k), smear=smear); return m.arrays()
NEAR, GO, EVEN, SLOW, STOP = 9.6, .9, 3.3, 7.95, 8.9                                    # metres; when the going back begins, is even, slows, and is as good as over
def back(t):
    """how far off we are, and how much of the way that is (0..1). The distance doubles every .7 s from EVEN to SLOW; after STOP it still creeps, half a per cent a second"""
    f = lambda t, a, b: 0. if t <= a else (t - (a + b) / 2 if t >= b else (b - a) * (lambda u: u ** 3 - u ** 4 / 2)((t - a) / (b - a)))      # the integral of a smoothstep
    s = lambda t: f(t, GO, EVEN) - f(t, SLOW, STOP); end = s(STOP); k = math.log(FAR * .97 / NEAR) / end; p = s(t) / end; return NEAR * math.exp(k * s(t) + .005 * max(t - SLOW, 0.)), min(p, 1.)
def shutter(t, open_=2.2 / 24):
    """how much further off we get, as a share, while a slow shutter is open: 0 from STOP on. Without it the black slots go by twelve a second, and that flickers"""
    r = (math.log(back(t + .02)[0]) - math.log(back(t - .02)[0])) / .04 - .006; return r * open_ if r > .004 else 0.
def hello(t):
    """the kept lamp: burning, dark for .8 s, short, short, long, dark for half a second, burning again"""
    q = t - cue('far_hello'); return 1. - sm(-.84, -.78, q) if q < -.4 else (clock.greet(q) if q < 2.1 else sm(2.5, 2.58, q))
def D7_figure(t): return body((-.02, .55, 0.), 160., (-.15, .50, 0.), (.12, .62, 0.), hr=(.36, .34, 1.40), er=(.9, -.5, -.6), hl=(-.27, .05, .84), lamp=1, lean=2., look=(-14., -8.), sway=.03, breath=clock.lung('D7', t))
def D7(t, W, H):
    P = D7_figure(two(t)); lp = lamp_of(P, (0, 0, 0)); D, p = back(t); cam = View(0, mix(-9., -12., p), mix(0., -3., p), 35, lp, mix(.60, .667, sm(.1, .8, p)), mix(.56, .72, sm(.1, .8, p)), D); on = hello(t); s = max(1., D / 34.)
    L = lantern(lp, on, s ** .93, mix(2.4, 1.6, sm(20., 160., D)), leaves=3.2 * sm(300., 2000., D), body=.86, front=(.10, -.50, -.16), fill=.36, up=(-.50, .22, .45)); far = sm(math.log(12.), math.log(90.), math.log(D)); rg = sm(math.log(900.), math.log(3600.), math.log(D))
    return press(derelict(D, W, mix(.19, .24, far), mix(.52, .85, far), shutter(t)), cam, W, H, things=[thing(MINIK, (0, 0, 0), None, P)] if D < 700 else [], lights=L, far=1., rg=RINGS if rg > .01 else None, rgs=rg, amb=.05,
                 after=lambda im, Z, w, h: point(im, Z, cam, lp, 5. * sm(11., 26., D), 2. - sm(14., 30., D), 6.5, 1.4, k=on, moat=1.6 * sm(26., 60., D) + 4. * sm(1200., 3000., D), hide=max(3., .03 * D)))
if __name__ == '__main__' and sys.argv[1:] == ['bake']: print('nothing to bake')
