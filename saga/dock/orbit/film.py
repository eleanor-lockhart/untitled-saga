"""K2 S0 Y1 Y4 D0 Y7 K8 S1: what is seen from outside. The station is ../common/station.py; the cargo, the planet's edge and the worker are the first film's (saga/shift/yard); the tunnel is its bore.py; the tank in its cage is crate.py here; the freighter over the wreck (S0, D0) is over.py here."""
import crimson, old; old.use('shift/yard', 'shift/lamps', 'shift/tunnel', 'shift/host', 'shift/common')
import math, functools
import numpy as np, cv2, burin
from numba import njit, prange
from burin import Cam, light, LIN, h2, clamp, vn
from ease import sm, mix, two, keys
from clock import cue, LEN, greet, TURN, GREET
import station as S, ykit as Y, navy as E, pastor
from yfar import sky, edge, milky, page_stars, NOPLANET, STAR, STARA, STARD, STAR2, STAR3
from field_kit import planet
def S0(t, W, H): import over; return over.S0(t, W, H)                                       # only when they are drawn: they bring the ship and the wreck with them
def D0(t, W, H): import over; return over.D0(t, W, H)
def Y7(t, W, H): import blast7; return blast7.Y7(t, W, H)                                   # the blast: blast7.py
def Y10(t, W, H): import blast7; return blast7.Y10(t, W, H)
V = lambda *a: np.array(a, float)
def unit(v): v = np.array(v, float); return v / np.linalg.norm(v)
def facing(yaw, pitch, roll, mm, eye=(0, 0, 0)):
    """a camera by where it looks: degrees to the right, up, and leaned over"""
    a, b = math.radians(yaw), math.radians(pitch); e = V(*eye); return Cam(e, e + V(math.sin(a) * math.cos(b), math.cos(a) * math.cos(b), math.sin(b)), mm, roll)
def bearing_of(az, el): a, b = math.radians(az), math.radians(el); return V(math.sin(a) * math.cos(b), math.cos(a) * math.cos(b), math.sin(b))
def ray(cam, px, py):
    """the way to a place of the page (1920 by 1080), one metre deep"""
    k = 1920 * cam.mm / 36; return cam.f + cam.r * (px - 960) / k + cam.u * (540 - py) / k
def limb(cam, c, p, dawn, height=2., run=30., night=.3, lines=None):
    """the planet's edge as yfar.edge wants it: c the place on the page of its middle, p a place its edge goes through, dawn the place its light is nearest to"""
    a, b = unit(ray(cam, *c)), unit(ray(cam, *p)); return edge(a, math.degrees(math.acos(a @ b)), unit(ray(cam, *dawn)), height, run, lines, night)
def ground(cam, W, H, behind, ramps=None, pitch=6.5):
    """what is a long way off, engraved -> the picture at twice its size, linear, and its depth"""
    w, h = 2 * W, 2 * H; M = np.full((h, w), -1, np.int16); T = np.zeros((h, w), np.float32); F = np.zeros((h, w), np.float32); K = np.full((h, w), -1, np.int8); behind(M, T, F, K, cam.row())
    R = Y.R if ramps is None else ramps; img = burin.engrave(M, T, F, K, R, Y.NR, Y.OWN, pitch * w / 1920, .08, LIN); img[M < 0] = LIN[0]; return img, np.full((h, w), 1e9, np.float32)
BONE = Y.R.copy(); BONE[10:20] = 0; BONE[10:20, :5] = (0, 1, 8, 9, 10); BOTH = np.concatenate([Y.R, BONE]); BNR = np.concatenate([Y.NR, Y.NR]); BNR[Y.NM + 10:Y.NM + 20] = 5; BOWN = np.concatenate([Y.OWN, Y.OWN])      # the same cargo in white light: no paint, only bone
CAP = Y.CAPT.copy(); CAP[10:20] = 9.
def yard(img, Z, cam, things, L, amb=.05, haze=1e6, casters=False, pitch=6.5, lines_from=26., white=None, on=None):
    """the first film's cargo into a picture of that size. white: a second set of lights; on: for each thing, how far (0..1) it stands in them and not in the first"""
    h, w = Z.shape; O = np.array(things); C = cam.row(); B, s = Y.windows(O, cam, w, h); eps = .45 / cam.mm * 36 / w; I, D = Y._find(O, B, C, w, h, eps)
    M, T, F, K = Y._light(O, I, D, C, w, h, eps, np.array(L, float), amb, haze, int(casters), Y.CAPT, Y.GLOW, .22)
    if white is not None:
        _, T2, _, K2 = Y._light(O, I, D, C, w, h, eps, np.array(white, float), amb * .2, 1e6, 1, CAP, Y.GLOW, .22); k = np.asarray(on, np.float32)[np.maximum(I, 0)]; T = T * (1 - k) + T2 * k; K = np.where(k > .5, K2, K); M = np.where((M >= 0) & (k > .5), M + Y.NM, M)
    size = s * O[:, 13] / (w / 1920); pit = np.where(size < lines_from, 0., np.clip(size / 14., 3.4, pitch)) * w / 1920; im = Y.cut(M, T, F, K, np.where(I >= 0, pit[np.maximum(I, 0)], 0.).astype(np.float32), BOTH, BNR, BOWN, .08, LIN); q = (I >= 0) & (D < Z); img[q] = im[q]; Z[q] = D[q]; return I
def steel(img, Z, cam, things, L, amb=.05, casters=False, pitch=6.5): E.into(img, Z, cam, things, L, amb, casters, pitch)                      # the same for the empire's machines (../common/navy.py)
def dot(img, x, y, r, reg, Z=None, a=1.):
    """a round spot, sizes in pixels of a 1920 page"""
    h, w = img.shape[:2]; k = w / 1920; x, y, r = x * k, y * k, max(r * k, .75); j0, j1, i0, i1 = max(int(y - r - 1), 0), min(int(y + r + 2), h), max(int(x - r - 1), 0), min(int(x + r + 2), w)
    if j1 <= j0 or i1 <= i0: return
    j, i = np.mgrid[j0:j1, i0:i1]; q = np.clip(r + .5 - np.hypot(i + .5 - x, j + .5 - y), 0, 1)[..., None] * a; img[j0:j1, i0:i1] = img[j0:j1, i0:i1] * (1 - q) + LIN[reg] * q
def page(cam, p, W=1920, H=1080): return Y.project(cam, p, W, H)
def rule(img, a, b, reg, wide=1.2, k=1.):
    """a straight hair line between two places of the page"""
    h, w = img.shape[:2]; s = w / 1920; q = np.zeros((h, w), np.uint8); cv2.line(q, tuple(int(round(v * s * 16)) for v in a), tuple(int(round(v * s * 16)) for v in b), 255, max(1, round(wide * s)), cv2.LINE_AA, 4); q = (q.astype(np.float32) / 255 * k)[..., None]; img[:] = img * (1 - q) + LIN[reg] * q
FAM = [Y.POD, Y.DRUM, Y.TANKS, Y.SLAB, Y.PIPES]
def row(p0, go, step, n, seed, yaw=0., side=10., first=0, gap=.06, fam=None, kit=Y):
    """one row of cargo floating free: from p0 along go"""
    o = []; go = unit(go); base = math.degrees(math.atan2(go[1], go[0]))
    for k in range(first, n):
        if h2(k, seed + 21.) < gap: continue
        b = math.floor((k + 3 * seed + 60) / 7); o.append(kit.thing(FAM[int(h2(b, seed * 2.7 + 1) * 4.999)] if fam is None else fam, p0 + go * step * k, Y.turn(base + yaw + side * (h2(k, seed) - .5), 7 * (h2(k, seed + 3) - .5), 37 * seed + 25 * b), (math.floor(b * 7 + seed * 13),)))
    return o
# ------------------------------------------------------------------ K2: the place they live in turns
K2_F = facing(6., -24., -5., 26); K2_UP = cue('arm_passes') * TURN                              # arm 0 stands straight up as it passes
K2_A = 120. - K2_UP - 6.                                                                        # the arm with the great window begins at three o'clock
def k2_state(t, **k): return S.state(turn=TURN * t + K2_A, t=t, **k)
K2_WIDE = -ray(K2_F, 900, 700) * 470.; K2_PAGE = (930, 520); K2_NEAR = 25.
def k2_cam(t):
    """from where the whole of it can be seen to the one wide window. On the way the camera takes over their up and down, so that whoever stood sideways stands upright; and from then on it turns with them, and the sky does not stand still"""
    v = sm(.5, 5.1, t); q = K2_NEAR / 470.; w = (1 - q ** v) / (1 - q); u = sm(1.3, 5.1, t); turn = mix(-5., 180. - K2_A - TURN * t, u); c = facing(6., mix(-24., -7., u), turn, 26)
    win = S.where(k2_state(t), 0, 234., 0., 12.5); e = K2_WIDE * (1 - w) + (win - ray(c, *K2_PAGE) * K2_NEAR) * w; return Cam(e, e + c.f, 26, turn)
K2_PL = limb(K2_F, (500, 3300), (900, 760), (420, 760), .55, 16., .32)
K2_SKY = sky(K2_PL, .22)
K2_L = [light(0, unit((-.60, -.35, .72)), .50, -1), light(0, unit((.7, -.5, .1)), .12, -1), light(0, unit(ray(K2_F, 380, 900)), .55, 13)]
def k2_rows():
    o = []; vp = unit(ray(K2_F, 1560, 770))
    for n, (x, y, d, k) in enumerate(((1950, 1010, 420, 60), (1990, 860, 520, 60), (1900, 640, 640, 50), (1500, 1100, 560, 60))): o += row(ray(K2_F, x, y) * d, vp, 42., k, n + 1, 14.)
    return o
def K2(t, W, H):
    cam = k2_cam(t); img, Z = ground(cam, W, H, K2_SKY); yard(img, Z, cam, [np.concatenate([q[:1], q[1:4] + cam.eye * .9, q[4:]]) for q in k2_rows()], [Y.sun((-.6, -.35, .72), .5, -1), Y.sun(ray(K2_F, 380, 900), .8, 14)], .05, 3e3)
    S.draw(img, Z, cam, k2_state(t, keeper=1. + sm(5.2, 5.62, two(t))), K2_L, amb=.12, halo=5.); return burin.down(img, 2)             # at the end she turns her head from her lamps to the window
# ------------------------------------------------------------------ Y1: a second sun
Y1_C = facing(0., 3., -3., 20); Y1_VP, Y1_SUN, Y1_DAWN = (1090, 600), (1610, 330), (700, 790)
Y1_PL = limb(Y1_C, (900, 3000), (900, 760), Y1_DAWN, 2.6, 24., .3); Y1_SKY = sky(Y1_PL, .22); Y1_GREY = Y.R.copy(); Y1_GREY[34, :6] = (0, 1, 2, 8, 9, 9)
Y1_WHITE = bearing_of(62., 27.)                                                                  # what comes from the ship. It is drawn at 30 degrees to the right; from there it would only ever show us the edges of things
def y1_rows():
    o = []; go = unit(ray(Y1_C, *Y1_VP))
    for n, (x, y, d, g, k) in enumerate(((330, 270, 17., 17.5, Y.DRUM), (120, 1010, 19., 17.5, Y.TANKS), (-560, 560, 40., 18., Y.POD), (1000, 1480, 30., 18., Y.DRUM), (1980, 1090, 27., 18., Y.SLAB), (-300, -420, 50., 18., Y.TANKS), (2700, 760, 70., 20., Y.DRUM))): o += row(ray(Y1_C, x, y) * d, go, g, 74, n + 1, 6., first=0, gap=.0, fam=k)
    return o
Y1_ROWS = y1_rows(); Y1_DEEP = np.array([(q[1:4] @ Y1_C.f) for q in Y1_ROWS])
def Y1(t, W, H):
    e = Y1_C.f * .45 * t; cam = Cam(e, e + Y1_C.f, 20, -3.); a, b = cue('white_comes'), cue('dawn_drowned'); u = min(max((t - a) / (b - a - .5), 0.), 1.); front = 1200. * (13. / 1200.) ** u; img, Z = ground(cam, W, H, Y1_SKY)
    g = sm(b - .7, b + .7, t)
    if g > 0:                                                                                       # the white runs along the edge of the planet and takes the colour out of it, line by line
        g_, _ = ground(cam, W, H, Y1_SKY, Y1_GREY); j, i = np.mgrid[:2 * H, :2 * W].astype(np.float32) * (960 / W); f = np.hypot(i - 900, j - 3000) / 6.5; q = i + 110 * np.abs(2 * (f - np.floor(f)) - 1) > mix(1620, -120, g); img[q] = g_[q]
    on = np.clip((Y1_DEEP - front) / (.12 * front + 1.5), 0, 1) if t > a else np.zeros(len(Y1_DEEP)); dawn = unit(ray(Y1_C, *Y1_DAWN) + V(0, 0, -.10)); grow = sm(.1, 1.5, t)
    pastor.sun(img, None, (Y1_SUN[0] / 1920, Y1_SUN[1] / 1080), .050, long=mix(.7, 1.52, grow), short=mix(.3, .79, grow))
    yard(img, Z, cam, Y1_ROWS, [Y.sun(dawn, 1.3, 14), Y.sun((.25, -.7, .7), .36, -1)], .06, 900., white=[Y.sun(Y1_WHITE, 1.25, 10)], on=on); return burin.down(img, 2)
# ------------------------------------------------------------------ Y4: hello
def framed_at(p, d, dist, mm, px, py, roll=0.): return E.framed(p, d, dist, mm, px / 1920, py / 1080, roll)
Y4_U = bearing_of(24., 0.); Y4_AT = Y4_U * 2.4 + V(0, 0, 2.55); Y4_SRC = Y4_AT + V(0, 0, .9) + 60. * bearing_of(42., 15.); Y4_ROW = V(-15., 15., -3.); Y4_NEXT = Y4_ROW + Y4_U * 19.        # the box it goes on to: at the left, behind the worker, well in the picture
Y4_C = framed_at(Y4_AT + V(0, 0, 1.), bearing_of(3., -15.), 12., 40, 780, 520, 2.)
def y4_say(q): import mate; return mate.says(q - two(cue('hello_worker')))
def y4_pose(q):
    held, h = cue('held'), two(cue('hello_worker')); up = sm(h - .75, h - .08, q); o = 1 - sm(h - .3, h - .1, q) if q < h - .04 else y4_say(q); o = max(o, .85 * sm(h + 2.3, h + 2.5, q)) if q > h + 2.1 else o; see = sm(held - .05, held + .40, q)
    return dict(footr=(.17, .12), footl=(-.15, -.10), hips=.02, sway=.03 * up, lean=mix(8, 1, see), twist=-8 * up, look=(mix(40, 0, see), mix(-24, 10, see)), hl=(-.30, .02, .82), hr=(mix(.31, .62, up), mix(.12, .16, up), mix(.80, 1.90, up)), er=(.6, mix(-1., -.4, up), mix(0., -.8, up)), lamp=1, hood=1 - o, breath=.4 + .3 * math.sin(q * 1.9)), o
def y4_boxes(M):
    o = []
    for n, (p, k0, k1) in enumerate(((V(0, 0, 0), 0, 9), (Y4_ROW, -1, 9), (V(17., -4., 3.), 0, 9), (V(-34., 20., 15.), 0, 9), (V(2., 30., -26.), 0, 8))):
        for k in range(k0, k1): o.append(M.thing(M.POD if n == 0 and k == 0 else FAM[int(h2(n, 3.) * 4.99) if n else 0], p + Y4_U * 19. * k, Y.turn(66., 0., 15.1 + 60 * (n + k)), (3. * n + 2.,)))
    return o
def y4_face(T1, I, D, O, cam):
    """the big white container is a crystal with six long sides: each of them takes the light a little differently, and it thins out toward us"""
    h, w = D.shape; T1 = np.where(I > 1, T1 * .36, T1); j, i = np.nonzero(I == 1)                      # and the boxes farther off are round: they get their steps back
    if len(j) == 0: return T1
    d = cam.f * cam.mm / 36 + ((i + .5 - w / 2) / w)[:, None] * cam.r + ((h / 2 - j - .5) / w)[:, None] * cam.u; d /= np.linalg.norm(d, axis=1, keepdims=True); q = (cam.eye + d * D[j, i][:, None] - O[1, 1:4]) @ O[1, 4:13].reshape(3, 3).T
    k = np.round((np.arctan2(q[:, 2], q[:, 1]) - .26) / (math.pi / 3)).astype(int) % 6; gain = np.array([.60, 1., .80, .7, .7, .7])[k]; T1 = T1.copy(); v = np.minimum(T1[j, i], 1.) * gain; T1[j, i] = np.where(v > .3, v - .030 * np.clip(2.4 - q[:, 0], 0, 8) * (k == 1) - .022 * np.clip(q[:, 0] + 3., 0, 8) * (k != 1), v); return T1
def y4_two(M, img, Z, cam, things, white, warm, amb):
    """by two lights that do not mix: in the white one everything is bone and what it does not reach is black; the rest is the yard's violet, with the last step to the worker's own lamp"""
    h, w = Z.shape; O = np.array(things); C = cam.row(); B, s = M.windows(O, cam, w, h); eps = .45 / cam.mm * 36 / w; I, D = M._find(O, B, C, w, h, eps); n = M.NM
    if not hasattr(M, 'both'): M.R[10:18] = 0; M.R[10:18, :5] = (0, 1, 2, 3, 14); M.NR[10:18] = 5; q = M.R.copy(); q[10:18] = 0; q[10:18, :5] = (0, 1, 8, 9, 10); q[M.MM:M.MM + 11] = 0; q[M.MM:M.MM + 11, :6] = (0, 0, 1, 8, 9, 10); k = M.NR.copy(); k[10:18] = 5; k[M.MM:M.MM + 11] = 6; M.both = np.concatenate([M.R, q]), np.concatenate([M.NR, k]), np.concatenate([M.OWN, M.OWN]), np.full(n, 9.)
    m, T, F, K = M._light(O, I, D, C, w, h, eps, np.array(warm, float), amb, 170., 1, M.CAPT, M.GLOW, .22); T = np.where(m == 16, T * .3, T)
    if len(white): _, T1, _, K1 = M._light(O, I, D, C, w, h, eps, np.array(white, float), .0, 1e6, 1, M.both[3], M.GLOW, .22); T1 = y4_face(T1, I, D, O, cam); k = (T1 > .10) & ~((K == 14) & (T > .60) & (T1 < .45)) & (I >= 0) & (M.GLOW[np.maximum(m, 0)] == 0); T = np.where(k, T1, T); K = np.where(k, K1, K); m = np.where(k, m + n, m)
    size = s * O[:, 13] / (w / 1920); pit = np.where(size < 24., 0., np.clip(size / 14., 3.4, 6.5)) * w / 1920; im = M.cut(m, T, F, K, np.where(I >= 0, pit[np.maximum(I, 0)], 0.).astype(np.float32), *M.both[:3], .08, LIN); q = (I >= 0) & (D < Z); img[q] = im[q]; Z[q] = D[q]
def Y4(t, W, H):
    import mate as M
    q = two(t); held, off = cue('held'), cue('moves_on'); pose, say = y4_pose(q); P = M.stand(**pose); F = bearing_of(mix(-60., 62., sm(held - .05, held + .45, q)), 0.); A = np.array([np.cross(F, V(0, 0, 1.)), F, V(0, 0, 1.)]); hand = M.point(Y4_AT, A, P, 47); cam = Y4_C
    chest = Y4_AT + V(0, 0, .9); aim = keys(t, (.10, tuple(Y4_U * 36.)), (.26, tuple(Y4_U * 19. + V(0, 0, 1))), (.72, tuple(Y4_U * 19. + V(0, 0, 1))), (held, tuple(chest)), (off, tuple(chest)), (off + .35, tuple(Y4_NEXT))); d = unit(V(*aim) - Y4_SRC); lit = sm(held - .2, held, t) * (1 - sm(off, off + .25, t))
    o = [M.body(Y4_AT, A, P)] + y4_boxes(M); o[1] = M.apart(o[1]); white = [Y.lampl(Y4_SRC, d, 3.7, 900., 4.2, .25, 10, 2.)]; warm = [Y.sun((-.6, -.5, .62), .20 * mix(1., .35, lit), -1), Y.sun((-.75, -.6, .35), mix(.47, .42, lit), -1, M.MATE)]
    if say > 0: warm += [Y.glow_at(hand, 2.6 * say, mix(1.05, 1.42, 1 - lit), 14, .16)]
    img, Z = ground(cam, W, H, sky(NOPLANET, .3)); y4_two(M, img, Z, cam, o, white, warm, .05 * mix(1., .35, lit))
    far = np.linalg.norm(V(*aim) - Y4_SRC); steel(img, Z, cam, [E.fighter(Y4_SRC, E.along(d))], [E.sun((-.6, -.5, .62), .3)]); E.bar(img, Z, cam, Y4_SRC, d, wide=2.4, n=9, k=mix(.30, .17, sm(off, off + .35, t)), near=1.5, stop=far - .4, tail=.06)
    if say > 0 and two(cue('hello_worker')) <= q < cue('hello_worker') + 2.2: M.words(img, Z, cam, hand, hand + unit(Y4_SRC - hand) * 4., say, V(0, 0, .045), 1.7, wide=4.6)
    if say > 0:                                                                                    # its two rings lie at the lamp: what stands before the lamp covers them
        was = img.copy(); M.lamp(img, Z, cam, hand, 9., 2, 6., 1.8, reg=14, disc=False); near = Z < np.linalg.norm(hand - cam.eye) - .16; img[near] = was[near]
    return burin.down(img, 2)
# ------------------------------------------------------------------ Y7: it stops
Y7_F = facing(2., -14., -5., 28); Y7_E = -ray(Y7_F, 985, 468) * 560.; Y7_A = 56.             # all three ends are in the picture: what leaves them must be seen. One arm hangs down before the planet, and that is the one which bends
def y7_turn(t):
    b, s = cue('blast'), cue('stopped')
    if t <= b: return TURN * t
    u = t - b; d = s - b; v = TURN * b + TURN * (min(u, d) - min(u, d) ** 2 / (2 * d)); return v + 1.5 * math.exp(-u * 3.2) * math.sin(u * 21.)
Y7_N = 26
def Y7_first(t, W, H):                                                                            # of the first draft: not in the film any more
    b, s = cue('blast'), cue('stopped'); st = sm(b, s + .35, t); cam = Cam(Y7_E, Y7_E + Y7_F.f, 28, -5.); P = S.state(turn=y7_turn(t) + Y7_A, stopped=st, t=min(t, b), dark=-1. if t < b else 262 * min((t - b) / (s - b), 1.) + 6); img, Z = ground(cam, W, H, sky(limb(cam, (560, 3700), (900, 800), (240, 850), .5, 14., .25), .3))
    L = [light(0, unit((.85, -.42, .30)), .95, 10), light(0, unit((-.6, -.2, .7)), .22, -1)]; S.draw(img, Z, cam, P, L, amb=.07, halo=4.)
    if t >= b:                                                                                      # what was not made fast goes on the way it was going
        P0 = S.state(turn=TURN * b + Y7_A); u = t - b
        for n in range(Y7_N):
            k = n % 3; r = 196 + 52 * h2(n, 3.); go = S.away(P0, k, r) * (1.5 + 1.1 * h2(n, 5.)) + V(0, -9. * (h2(n, 8.) - .3), 0) + S.axes_of(P0, k)[2] * 5. * (h2(n, 6.) - .3); p0 = S.where(P0, k, r, 16 * (h2(n, 1.) - .5), 10 * (h2(n, 2.) - .5)); late = .1 + .5 * h2(n, 9.) * (n > 8)
            if u < late: continue
            p = p0 + go * (u - late); x0, y0, _ = page(cam, p0 + go * max(u - late - .50, 0.)); x, y, _ = page(cam, p); rule(img, (x0, y0), (x, y), 3, 1.0, .9); dot(img, x, y, 2.2 + 1.6 * h2(n, 4.), 10 if n % 4 else 14)
    if t < b:
        for i in range(12): x, y, _ = page(cam, S.charge(i, 12, 21.) + V(0, -14., 0)); dot(img, x, y, 2.6, 10)
    f = t - b
    if 0 <= f < .30: x, y, _ = page(cam, (0, -14, 0)); r = (96, 104, 84, 60, 38, 22, 12, 6)[min(int(f * 24 + 1e-6), 7)]; dot(img, x, y, r, 10)
    if 0 <= f < 1.9:
        r = 24 + 330 * (1 - math.exp(-f * 1.7)); q = [page(cam, (r * math.sin(a), 0, r * math.cos(a)))[:2] for a in np.linspace(0, 2 * math.pi, 180)]; k = img.shape[1] / 1920; m = np.zeros(img.shape[:2], np.uint8); cv2.polylines(m, [np.int32(np.array(q) * k * 16)], True, 255, max(1, round(k * mix(4.5, 1.2, sm(0, 1.4, f)))), cv2.LINE_AA, 4); m = (m.astype(np.float32) / 255 * (1 - sm(1.1, 1.9, f)))[..., None]; img[:] = img * (1 - m) + LIN[10] * m
    return burin.down(img, 2)
# ------------------------------------------------------------------ K8: almost peaceful
@njit(parallel=True, fastmath=True, cache=True)
def _sickle(img, cx, cy, r, sx, sy, thin, lin, regs, pitch):
    """a ball lit from behind: a thin crescent. sx, sy: which way the light is; thin: how far round it the light is, 0..1 of its radius"""
    h, w = img.shape[:2]; n = regs.shape[0]; k = w / 1920
    for j in prange(h):
        for i in range(w):
            x, y = ((i + .5) / k - cx) / r, ((j + .5) / k - cy) / r; q = math.sqrt(x * x + y * y)
            if q >= 1: continue
            z = math.sqrt(1 - q * q); l = x * sx + y * sy; v = l * math.sqrt(1 - thin * thin) - z * thin                       # the light stands a little behind its edge
            t = clamp((v - .0) / .52, 0., 1.) ** .62; u = t * (n - 1); a = int(u); f = u - a; a2 = min(a + 1, n - 1); s = (1 - q) * r / pitch; s = s - math.floor(s); px = 1. / (pitch * k); m = clamp((f * .5 - min(s, 1 - s)) / px + .5, 0., 1.) if f < 1 else 1.
            for c in range(3): img[j, i, c] = lin[regs[a], c] * (1 - m) + lin[regs[a2], c] * m
K8_AT, K8_WAY = (742, 476), (714, 738, 812, 702)
def K8(t, W, H):
    cam = facing(0, 0, 0, 40); img, Z = ground(cam, W, H, sky(NOPLANET, .16)); cx, cy, r = 1130., 566., 440.; h, w = Z.shape; a = math.radians(196.)
    j, i = np.mgrid[:h, :w]; k = w / 1920; img[np.hypot((i + .5) / k - cx, (j + .5) / k - cy) < r] = LIN[0]; _sickle(img, cx, cy, r, math.cos(a), math.sin(a), .80, LIN, np.array([0, 1, 2, 3, 13, 14, 15, 15, 10]), 5.2)
    import blast7 as Q, blown as B
    D = 17000.; at = ray(cam, *K8_AT) * D; Q.haze(img, Z, cam, at, 520. + 46. * t, t=t); B.draw(img, Z, cam, Q.STILL(50.), [], at=at, A=S.tip(24., -20., 10.), amb=.0, halo=0., wires=False)          # as Y10 left it: a star of three arms, one of them broken at its root; and what came out of it, still opening
    u = (t - cue('cross_passes')) / .9                                                         # the warship, black, small: it goes across the lit edge and is gone
    if -1. < u < 2.5:
        x, y = mix(K8_WAY[0], K8_WAY[2], u), mix(K8_WAY[1], K8_WAY[3], u); d = mix(24500., 27500., u); I = E._raw([E.warship(ray(cam, x, y) * d, E.turn(84., 6., 6.), 0., 0.)], cam, [], w, h, 0., 1e6, False, 6.5, 8., .22, w / 1920)[0]; img[(I >= 0) & (Z > D)] = LIN[0]
    return burin.down(img, 2)
# ------------------------------------------------------------------ S1: the lost box
def S1(t, W, H):
    import bore as B, crate as C
    U = .0045; cam = Cam(V(.0, -.078 + .0006 * t, .0), V(.0045, 0., .002), 34, roll=0.); q = dict(gain=.09, cap=.56, lean=0., bend=0., slip=.8, black=None, glow=0., haze=.16, fill=.35, side=1., turn=0., rate=.1 / 24, ahead=9., back=9., bright=.42); p = B.view(cam, B.state('violet', d=.40, at=60 + .1 * t, **q), W, H)
    c = cue('scanned'); C.draw(p.img, p.Z, cam, t, sm(c - .9, c + .3, t), (0, 0, 0), U, c); return B.done(p)
