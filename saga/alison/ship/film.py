"""T1 S1 T2 S2 S3 S4 S5 A1: the ship, the tunnel, and what lies in it. The tunnel is saga/shift/tunnel/bore.py (radii), the ship and the solid things are vessel.py (metres), the wreck is saga/shift/derelict/wreck.py.
We fly toward +y. One metre is U radii."""
import sys, math, pathlib, functools
HERE = pathlib.Path(__file__).resolve().parent; SAGA = HERE.parents[1]
sys.path.insert(1, str(HERE.parent)); import clock                                            # ours, before the shift's folders are on the path
for _p in (SAGA / 'shift/derelict', SAGA / 'shift/yard', SAGA / 'shift/tunnel', SAGA / 'shift/common', HERE.parent / 'common', SAGA, HERE):      # wreck.py, and what it needs
    if str(_p) not in sys.path: sys.path.insert(1, str(_p))
import crimson
import numpy as np, cv2, burin
from burin import Cam, light, LIN, h2
from ease import sm, mix, two, keys
import bore as B, vessel as V, wreck as WR, marks
from props import stance
cue = clock.cue; U = .0045; TAU = 2 * math.pi
B.PALETTE['noon'] = B._pal([[0, 1, 2, 14, 15, 10]] * 3, [[0, 1, 2, 14, 15, 15]] * 3, [.3, .8, 1.4])
B.PALETTE['bone'] = B._pal([[0, 0, 1, 2, 8, 9]] * 3, [[0, 0, 1, 1, 2, 8]] * 3, [.3, .8, 1.4])      # what D2 is drawn in
def unit(v): v = np.array(v, float); return v / np.linalg.norm(v)
def axes(nose, up=(0, 0, 1), roll=0.):
    """rows: the ship's x (nose), y, z (the half sun) in the world"""
    X = unit(nose); Z = np.array(up, float); Z = unit(Z - X * (Z @ X)); Y = np.cross(Z, X); c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll)); return np.array([X, Y * c + Z * s, Z * c - Y * s])
def spin(A, k, a):
    """rows of A turned by a radians about k"""
    k = unit(k); c, s = math.cos(a), math.sin(a); return np.array([v * c + np.cross(k, v) * s + k * (k @ v) * (1 - c) for v in A])
SKY = lambda p, k=.6: light(0, p, k, -1)
# ------------------------------------------------------------------ T1: D2's rings are a tunnel. The outermost stands .62 H from (.5 W, .52 H) in the first frame
T1_MM = 24; T1_Y = T1_MM / 36 / (.62 * 9 / 16)
def T1(t, W, H):
    v = .42 * sm(-.2, 1.6, t) * t + .05 * t; come = sm(.05, .9, t); y0 = T1_Y - v
    f = unit((0, 1., .02 * 9 / 16 * 36 / T1_MM)); cam = Cam((0, 0, 0), f, T1_MM)
    k = sm(.7, 3., t)
    def pic(look):
        st = B.state(look, d=.24, at=-y0 / B.S + 40, gain=.10, cap=.56, lean=.0, bend=.25 * k, slip=.35, black=None, glow=0., haze=.16, fill=.12, side=1.1, turn=.9, rate=.3 / 24, ahead=16., back=.2, bright=.95); R = B.rows(st); R[:, 1:5] *= mix(.15, 1., k) if k < 1 else 1.
        for r in R:
            q = round((r[0] - y0) / B.S)                                                      # 0: D2's outermost ring; what is outside it and what is deeper than its eight come up now
            r[10] *= 1. if 0 <= q < 8 else (sm(.15, .8, t) if q < 0 else mix(.62, 1., sm(.1 + .03 * (q - 8), .5 + .03 * (q - 8), t)))
        return B.view(cam, st, W, H, Rows=R)
    p = pic('violet') if t > .04 else pic('bone')
    if .04 < t < .9: q = pic('bone'); far = 1.2 + 9. * sm(.0, .9, t) ** 1.5; m = q.Z > far; p.img[m] = q.img[m]          # the colour of the place runs down it
    s = t - cue('ship_in'); u = 1 - math.exp(-max(s, 0) / 1.25)
    if s > -.2:
        at = np.array([mix(-1.10, -.40, u), mix(.35, 1.62, u), mix(-.12, -.06, u)]); V.ship(p.img, p.Z, cam, at, axes((.50, .86, .03), roll=-8), U, lights=[SKY((-.2, -.85, .5), .55)], amb=.12, dim=.98)
    return B.done(p)
# ------------------------------------------------------------------ S1: under the half sun. The camera slides back along the ship from the one lit window to the dark bell
def side_wall(cam, W, H, at, rate, bright=.6, look='violet', d=.40, **k):
    q = dict(gain=.09, cap=.56, lean=0., bend=0., slip=.8, black=None, glow=0., haze=.16, fill=.35, side=1., turn=0., rate=rate / 24, ahead=9., back=9., bright=bright); q.update(k); return B.view(cam, B.state(look, d=d, at=at, **q), W, H)
def S1(t, W, H):
    u = through(((-1.6, 0.), (0., .23), (4.2, .79), (5.4, .90), (8.6, 1.)), t); e = np.array([mix(74., -44., u), -mix(34., 92., sm(.1, .85, u)), mix(-11., -38., sm(.1, .85, u))]); l = np.array([mix(61., -46., u) + 17. * (1 - sm(-1.2, 1.9, t)) / (1 - sm(-1.2, 1.9, 0.)), 0., mix(0., 11., sm(.25, .9, u))])
    A = axes((0, 1, 0)); cam = Cam(e @ A * U, l @ A * U, 26, roll=mix(-4., 3., u)); p = side_wall(cam, W, H, 30 + .8 * t, .8, .50)
    V.ship(p.img, p.Z, cam, (0, 0, 0), A, U, lights=[SKY((.45, -.60, .55), .60)], amb=.10); return B.done(p)
# ------------------------------------------------------------------ T2: the wall, close. Marks of a blade, one like the other, for ever
def T2(t, W, H): return marks.draw(t, W, H)
# ------------------------------------------------------------------ S2: end for end. The camera stands still; what is behind goes by
def S2_turn(t):
    """0..1. Two short puffs, and between them it simply goes on turning"""
    a, b = cue('turn_begins'), 4.75; w = .7; f = lambda s: 0. if s <= 0 else (s * s / (2 * w) if s < w else s - w / 2); return (f(t - a) - f(t - b + w)) / (b - a - w)
def S2(t, W, H):
    cam = Cam((.82, .02, 0.), (0, .02, .0), 20.5); p = side_wall(cam, W, H, 60 + .9 * t, .9, .52); A0 = axes((0, 1, 0)); k = unit((1., 0., .13)); A = spin(A0, k, -math.pi * S2_turn(t)); at = np.array([0, .02, 0]) - A[0] * 8 * U + np.array([0, 0, -.02])
    V.ship(p.img, p.Z, cam, at, A, U, lights=[SKY(A @ unit((.75, .2, .55)), .62)], amb=.12); C = cam.row()
    a, b = cue('turn_begins'), 4.75
    for s0, sg in ((a - .12, 1), (b - .55, -1)):                                               # the puffs: at the nose one way, at the engine the other
        g = sm(s0, s0 + .10, t) * (1 - sm(s0 + .45, s0 + .75, t))
        if g <= 0: continue
        for x, z in ((74., 1.), (-52., -1.)):
            d = -A[2] * z * sg * -1; o = at + (A[0] * x + d * (5. if x > 0 else 9.)) * U - A[1] * 6 * U
            for reg, wd, n in ((9, .30, 12), (10, .17, 7)): V.jet(p.img, p.Z, C, o - d * .01, d, wd, 1.1 * g, n, LIN, reg, .012, .06, .13 * g)
    return B.done(p)
# ------------------------------------------------------------------ S3: noon
S3_AT, S3_NOSE = np.array([-.42, 1.02, -.10]), unit((-.16, -1., .06))
def S3_body(s, t):
    """metres from the camera: she has kept her speed and we lose ours (1 g)"""
    return np.array([1.0 + .30 * t, 5.6 + .55 * t + (.5 * 9.8 * s * s if s > 0 else 0.), .5 + .10 * t])
def S3(t, W, H):
    b = cue('burn'); s = t - b; up = sm(-.02, .42, s); noon = sm(.0, .46, s); fly = 1.35 * t - (.5 * .16 * s * s if s > 0 else 0.)
    cam = Cam((0, 0, 0), (.10, 1., .015), 25, roll=-2); A = axes(S3_NOSE, (.3, 0, -1.)); bell = S3_AT - A[0] * 93 * U; go = -A[0]
    def pic(look, bright, L, **k):
        st = B.state(look, d=.42, at=80 + fly, gain=.07, cap=.72, lean=4.8, bend=-.08, slip=.9, black=(6.5, .93) if look == 'noon' else None, glow=0., haze=.13, fill=.3, side=1.4, turn=2.6, rate=1.35 / 24, ahead=17., back=.6, bright=bright); R = B.rows(st)
        if look == 'noon': y = R[:, 0]; st['haze'] = .0; st['fill'] = .62; R[:, 10] *= mix(1., .22 + .62 * np.clip((y + .1) / 1.8, 0, 1) ** .8 + .62 * np.clip((y - 2.4) / 3., 0, 1.6), noon)
        p = B.view(cam, st, W, H, lights=L, Rows=R)
        if look == 'noon':                                                                   # so far ahead that there is only light: she has something to be dark on
            m = p.M == -2; j, i = np.nonzero(m)
            if len(j): c = np.array(B.project(cam, np.array([*B.axis(st, 6.5), 6.5])[[0, 2, 1]], W * 2, H * 2)); e = np.hypot(i - c[0], j - c[1]) / (W * 2); f = e * 1920 / 7.; k = np.clip(noon * (1.0 - e / .085), 0., .92); a = np.clip((k / 2 - np.abs(f - np.floor(f) - .5)) * 7. * W * 2 / 1920 + .5, 0, 1)[:, None]; g = np.clip(noon * 1.4 - e / .105 + .10 * np.sin(3 * np.arctan2(j - c[1], i - c[0]) + 1.), .0, 1.); b = np.clip((g / 2 - np.abs(f + .5 - np.floor(f + .5) - .5)) * 7. * W * 2 / 1920 + .5, 0, 1)[:, None]; b[g >= 1] = 1.; p.img[j, i] = (LIN[2] * (1 - b) + LIN[14] * b) * (1 - a) + LIN[15] * a
        return p
    if noon <= 0: p = pic('violet', .42, [])
    else:
        L = [B.lamp(bell + go * .22, half=180, power=.46 * noon, reach=.9, reg=10, wrap=1.)]
        p = pic('noon', mix(.42, .80, noon), L)
        if noon < 1: q = pic('violet', .42, []); far = noon * 9. + 60. * noon ** 4; m = np.abs(np.minimum(q.Z, 18.) - 1.0) > far; p.img[m] = q.img[m]
    V.ship(p.img, p.Z, cam, S3_AT, A, U, burn=up, lights=[SKY(A @ unit((.4, -.5, .7)), mix(.34, .18, up)), light(1, (-118, -34, -10), 2.8 * up, 15, 34.), light(1, (-112, 30, 30), 1.6 * up, 15, 30.)], amb=.08, glow=mix(1., .5, up)); C = cam.row()
    if up > 0:
        f = 1 + .05 * math.sin(t * 9.) + .03 * math.sin(t * 23.)
        for reg, wd, kk, n in ((14, .26, 1.7, 22), (15, .19, 2.2, 16), (10, .11, 2.6, 9)): V.jet(p.img, p.Z, C, bell - go * .13, go, wd, kk * up, n, LIN, reg, .13, (1.5 if reg != 10 else .8) * up * f, (1.9 if reg == 14 else 1.5 if reg == 15 else 1.1) * (.3 + .7 * up) * f)
    m = S3_body(s, t); o = cam.eye + (cam.r * m[0] + cam.f * m[1] + cam.u * m[2]) * U; a = .5 + .42 * t; Bx = spin(np.array([cam.r, cam.f, cam.u]), cam.f * .8 + cam.r * .6 + cam.u * .3, a)
    nb = Bx @ (bell + go * .3 - o); nb = unit(nb); L = [light(0, Bx @ unit(-cam.r * .7 - cam.f * .2 + cam.u * .5), mix(.75, .10, up), 3), light(0, nb, 1.0 * up, 15)]
    V.solid(3, p.img, p.Z, cam, [t], L, (-1.1, -1.1, -1.1), (1.1, 1.1, 1.2), at=o, A=Bx, sc=U, amb=.05, far=2000., halo=mix(2., 3., up)); tags(p, cam, o, Bx, t, m[1], up); return B.done(p)
def tags(p, cam, o, Bx, t, d, up):
    """the metal in her hair, and what is left of her when she is only a point"""
    h, w = p.Z.shape; k = w / 1920
    for i in range(6):
        a = TAU * i / 6 + .5; q = o + np.array([.27 * math.cos(a), -.12 + .1 * math.sin(3 * a), .80 + .24 * math.sin(a)]) @ Bx * U; x, y = B.project(cam, q, w, h); g = max(0., math.sin(t * (2.1 + .4 * i) + i * 2.)) ** 5; r = min(6.5, max(1.0, 30. / d)) * k
        if g > .15 and 0 < x < w and 0 < y < h: cv2.circle(p.img, (int(x * 16), int(y * 16)), int(r * (.5 + g) * 16), [float(v) for v in LIN[10 if up < .5 else 15]], -1, cv2.LINE_AA, 4)
def derelict(D, W, tone=.24, rim=.85, gain=1.):
    """the whole wreck from D metres off (shift/derelict/film.py, copied)"""
    px = D * 36 / 35 / W; th = max(WR.THICK, 1.35 * px); k = sm(math.log(300.), math.log(1500.), math.log(D)); m = WR.corner(tone=tone, reach=max(40., .55 * D), rim=rim, thick=th, under=((.05, 0.), (.16, .02)), line=1.1 * px, dark=(mix(1., .12, k), (WR.CORNER, 0, 0), (WR.CORNER - .11 * D, 0, 0))); WR.fan(m, th, D, corner=mix(1., .10, k), gain=gain); return m.arrays()
# ------------------------------------------------------------------ S4: still there. A lamp from above goes over it
def mark(img, Z, cam, q):
    """the crossed box of the tablet (O1) painted on the tank: this is the crate she was sent for. Black paint, so it is seen when the light is on it"""
    import cv2
    h, w = Z.shape; f = w * cam.mm / 36; r = 1.02; e = np.array(q[:3]) - cam.eye; u = unit(-e); a = unit(cam.r - u * (cam.r @ u)); b = np.cross(a, u); b = b * (1 if b @ cam.u > 0 else -1); c, s = math.cos(q[3] - .35), math.sin(q[3] - .35); a, b = a * c + b * s, b * c - a * s
    def P(x, y): v = e + a * x + b * y + u * math.sqrt(max(1.97 ** 2 - x * x - y * y, 0)); return (int(w / 2 + f * (v @ cam.r) / (v @ cam.f)), int(h / 2 - f * (v @ cam.u) / (v @ cam.f)))
    m = np.zeros((h, w), np.uint8); k = r * .86; th = max(1, int(round(f / np.linalg.norm(e) * .20))); L = np.linspace(-k, k, 12)
    cv2.fillPoly(m, [np.int32([P(x, -k) for x in L] + [P(k, y) for y in L] + [P(x, k) for x in L[::-1]] + [P(-k, y) for y in L[::-1]])], 1); lit = img[m == 1]; m2 = m * 0
    for A, B in (((-k, -k), (k, -k)), ((k, -k), (k, k)), ((k, k), (-k, k)), ((-k, k), (-k, -k)), ((-k, -k), (k, k)), ((-k, k), (k, -k))): cv2.polylines(m2, [np.int32([P(A[0] + (B[0] - A[0]) * i, A[1] + (B[1] - A[1]) * i) for i in np.linspace(0, 1, 12)])], False, 1, th)
    img[m2 == 1] = LIN[0]
def S4(t, W, H):
    c = cue('crate_lit'); cam = WR.View(6., -24., -3., 35, (0, 0, 0), .44, .47, 26. - .22 * t); D = 260.
    k = keys(t, (.6, -1.), (c, 0.), (2 * c - .3, .06)); land = np.array([k * 46. + .4, 9. - 14. * k * k * .2, -26.]); src = np.array([-46., -58., 62.]); pt = np.array([3.6 + k * 24., -.6 - k * 4., .6]); aim = unit(pt - src)
    base = np.array([-16., 1.8, 26.]); cm = WR.View(6., -24., -3., 35, (0, 0, 0), .44, .47, 26. - .22 * t); cm.eye = cm.eye + base; bl = WR.lamp(src + base, 1.35, 240., aim=aim, half=3.1, soft=2.2, hard=60.)
    keep = {}
    def after(img, Z, w, h):
        L = [light(0, (-.35, -.35, .8), .30, -1), light(0, (.9, .3, -.25), .30, 3), light(1, tuple(src), .74, 15, 400., tuple(aim), (3.1, 5.4))]; q = [8.6 + .05 * t, -1.6, .9 + .03 * math.sin(t * .8), .35 + .05 * t, .3, .9]
        V.solid(1, img, Z, cam, q, L, (-9.5, -6.5, -4.6), (12.5, 4.6, 4.6), amb=.10, far=200., halo=6.)
        mark(img, Z, cam, q)
    return WR.press(derelict(D, W, .22, .9), cm, W, H, lights=[bl], far=.75, edge=.9, amb=.03, after=after)
# ------------------------------------------------------------------ S5: one move. The window, down the whole ship (it stands on its tail over the wreck), off the end of it, dark, the plain, a lamp
S5_LAMP = np.zeros(3); S5_TOP = 640.                                                         # metres: how high over the lamp the lit window is
S5_SHIP = np.array([-34., 66., S5_TOP - 70.1]); S5_AX = axes((0, 0, 1.), (1., 0, 0))
def through(K, t):
    """a smooth curve through (time, value) pairs, which never stops on the way (monotone cubic)"""
    x, y = np.array(K).T; h = np.diff(x); d = np.diff(y) / h; m = np.concatenate([[0.], [2 * a * b / (a + b) if a * b > 0 else 0. for a, b in zip(d, d[1:])], [0.]]); i = min(max(int(np.searchsorted(x, t)) - 1, 0), len(h) - 1); u = min(max((t - x[i]) / h[i], 0.), 1.)
    return (2 * u ** 3 - 3 * u * u + 1) * y[i] + (u ** 3 - 2 * u * u + u) * h[i] * m[i] + (3 * u * u - 2 * u ** 3) * y[i + 1] + (u ** 3 - u * u) * h[i] * m[i + 1]
S5_DOWN = ((2.0, 0.), (3.0, 24.), (4.0, 66.), (5.3, 113.), (6.6, 161.), (7.4, 222.), (8.4, 435.), (9.5, 582.), (11., 594.), (13.2, 597.))      # metres come down
S5_OFF = ((1.7, 9.6), (3.0, 48.), (4.0, 92.), (5.6, 134.), (9.6, 153.), (13.2, 149.))                                          # metres from the ship's skin
S5_LOOSE = ((2, 238., 4., -52., (.6, .3, -.7), .22), (0, 300., 17., -64., (.8, .2, .5), -.17), (2, 408., 33., -58., (.4, .5, -.7), .14))      # what came loose when it braked: kind, how far down, x, y, which way it lies, how fast it turns
def S5(t, W, H):
    down = sm(6.5, 9.8, t); x = mix(S5_SHIP[0] + .9, -30., sm(2.6, 8., t)); cam = WR.View(0., mix(0., -19., down), mix(0., -2.5, down), mix(30., 35., down), (0, 0, 0), .5, .5, 1.)
    cam.eye = np.array([x, S5_SHIP[1] - 7.8 - through(S5_OFF, t), S5_TOP - through(S5_DOWN, t) + .1]); g = sm(7.0, 9.4, t); lp = np.array([0, .6, 1.4]); s = 3.0
    L = WR.lantern(lp, 1., s ** .93, 1.15, front=(.10, -.50, -.16), fill=.36, up=(-.50, .22, .45), leaves=.9); P = stance(at=(-.02, .55, 0.), yaw=150., lamp=1, hr=(.36, .34, 1.40), er=(.9, -.5, -.6), hl=(-.27, .05, .84), look=(-14., -8.))
    lp2 = WR_lamp(P)
    def after(img, Z, w, h):
        if t < 9.4: V.ship(img, Z, cam, S5_SHIP, S5_AX, 1., burn=.05, glow=.45, lights=[SKY(S5_AX @ unit((-.55, -.75, .40)), .52)], amb=.10, dim=1., folk=1, bat=sm(.2, 1.6, t), far=1500.)
        for kind, dz, x_, y_, lie, w_ in S5_LOOSE:
            A = spin(axes(lie), (.3, 1., .2), w_ * t); V.solid(4, img, Z, cam, [kind, kind + 3.], [SKY(A @ unit((-.55, -.75, .40)), 1.5), light(0, A @ unit((.9, .2, .5)), .5, 3)], (-9, -5, -5), (9, 5, 5), at=(S5_SHIP[0] + x_, S5_SHIP[1] + y_, S5_TOP - dz - 1.5 * t), A=A, amb=.10, far=900.)
        WR.point(img, Z, cam, lp2, 3.6, 2., 6.8, 1.6, k=sm(8.9, 9.5, t), hide=12.)
    return WR.press(_place(W), cam, W, H, things=[WR.thing(WR.MINIK, (0, 0, 0), None, P)] if t > 7. else [], lights=L if t > 7. else [], far=g, edge=g, amb=.0, after=after)
@functools.lru_cache(2)
def _place(W): return derelict(150., W, .24, .85)
def WR_lamp(P): c, s = math.cos(P[3]), math.sin(P[3]); x, y, z = P[47], P[48], P[49]; return P[:3] + np.array([x * c - y * s, x * s + y * c, z])
# ------------------------------------------------------------------ A1: the last picture
def A1_walk(t):
    """they lift the lamp, look, lower it, and go into the fold; -> stance, how far gone along the fold"""
    tl, tg = cue('lamp_lifts'), cue('goes_in'); T = ((3.9, (.05, .55)), (4.35, (.45, .98)), (4.8, (.86, 1.42)), (5.25, (1.24, 1.92)), (5.7, (1.66, 2.42)), (6.15, (2.04, 3.0)), (6.6, (2.42, 3.6)), (7.05, (2.80, 4.2)), (7.5, (3.2, 4.8)), (7.95, (3.6, 5.4)), (8.4, (4.0, 6.0)), (9.9, (5.2, 7.9)))
    p0 = np.array([-.35, .10]); last = [p0 + (-.12, .02), p0 + (.12, .06)]; feet = [np.array([*last[0], 0.]), np.array([*last[1], 0.])]; f = two(t); hips = np.array(p0)
    for i, ((a, _), (b, q)) in enumerate(zip(((3.45, 0),) + T, T)):
        k = i % 2; u = sm(a, b, f); d = unit(np.array(q) - hips) if np.linalg.norm(np.array(q) - hips) > 1e-6 else np.array([0, 1.]); side = np.array([-d[1], d[0]]) * (.10 if k == 0 else -.10)
        if f <= a: break
        o = feet[k].copy(); n = np.array([*(np.array(q) + side), 0.]); feet[k] = o + (n - o) * u + np.array([0, 0, .11 * math.sin(math.pi * u)])
    h = (feet[0][:2] + feet[1][:2]) / 2; go = sm(3.5, 4.3, f) * 1.; yaw = -33. * sm(3.6, 4.6, f) - 8 * sm(2., 2.8, f) * (1 - sm(3.4, 4., f)); a = math.radians(yaw); c, s = math.cos(a), math.sin(a); L = lambda p: ((p[0] - h[0]) * c + (p[1] - h[1]) * s, -(p[0] - h[0]) * s + (p[1] - h[1]) * c)
    hr = keys(f, (tl - .2, (.34, .20, .92)), (tl + .55, (.34, .50, 1.66)), (3.5, (.36, .48, 1.70)), (4.3, (.36, .46, 1.24)))
    return stance(at=(h[0], h[1], 0.), yaw=yaw, footl=L(feet[0]), footr=L(feet[1]), rise_l=feet[0][2], rise_r=feet[1][2], hips=.03 + .03 * go, lean=mix(-1., 6., go), look=(keys(f, (1., 10.), (tl, 6.), (tl + .9, -14.), (3.3, 8.), (4., 0.)), keys(f, (tl, 2.), (tl + .7, 22.), (3.3, 18.), (4., 0.))), hr=hr, er=(.9, -.5, -.6), hl=(-.27, .05 + .06 * math.sin(f * 7) * go, .84), lamp=1)
def A1(t, W, H):
    if t >= cue('black'): return np.full((H, W, 3), (burin.SRGB[0] * 255 + .5).astype(np.uint8), np.uint8)
    cam = Cam((-.9, -7.6, 1.25), (-.55, 0., 2.05), 29); h, w = H * 2, W * 2; img = np.zeros((h, w, 3), np.float32); img[:] = LIN[0]; Z = np.full((h, w), 1e9, np.float32); P = A1_walk(t); lp = WR_lamp(P); inn = sm(5.4, 6.4, t); out = 1 - sm(7.2, 8.6, t)
    q = np.array([*P, 1.]); L = [light(1, tuple(lp), 2.1 * out, 15, mix(1.9, 2.6, inn), near=.34), light(1, tuple(lp + (-.35, -.75, .15)), .55 * out * (1 - inn), -1, 1.6, near=.1), light(0, (-.55, -.45, .70), .30 * (1 - sm(7.8, 8.9, t)), -1)]
    V.solid(2, img, Z, cam, q, L, (-60, -9, -.1), (60, 20, 60), amb=.05 * (1 - .8 * sm(7.8, 8.9, t)), far=60., halo=4.)
    if t < cue('goes_in') + .6: WR.point(img, Z, cam, lp, 0., 2, 6., 1.3, hide=.4)
    d = unit(cam.f + cam.r * -.325 * 36 / cam.mm + cam.u * .196 * 36 / cam.mm); V.ship(img, Z, cam, cam.eye + d * 700., axes(-cam.r - cam.u * .20 - cam.f * .12, cam.u - cam.r * .20), 1., burn=.0, lights=[SKY((-.3, -.7, .5), .4)], amb=.10, far=4000., halo=0.)
    return burin.down(img, 2)
