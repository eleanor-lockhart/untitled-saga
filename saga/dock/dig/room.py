"""P5: the end of the passage, a round room. P8: the same picture, and what the hand does to it. One still picture for both; the hand is scored.py's."""
from memkit import *
import functools
from ruled import ruled
import scored
CY_, RW = 2.75, 2.75                                                                       # the room: its middle, its wall
#              x     away  ankle  looks (degrees from straight away, + to the right)
ROW = np.array([(-.655, .90, 1.665, 58.), (-.565, 1.20, 1.730, 26.), (-.235, 1.50, 1.765, 9.), (.195, 1.54, 1.745, -15.), (.525, 1.22, 1.720, -32.), (.690, .94, 1.655, -62.)])
@njit(fastmath=True)
def foot(x, y, z, a, s):
    """a bare foot that hangs. The ankle is the origin, the leg goes up z, y is forward, the toes hang down by the angle a. s: +1 a right one, -1 a left one -> distance, how far along"""
    x = x * s; ca, sa = math.cos(a), math.sin(a); u = y * ca - z * sa; w = y * sa + z * ca; v = x                     # u toward the toes, w up from the instep; the big toe is at v < 0
    d = cap(x, y, z, 0., .002, .01, 0., -.012, .24, .031, .046); d = smin(d, cap(x, y, z, .002, -.030, .20, 0., -.042, .36, .040, .054), .05)
    d = smin(d, ln(x + .029, y - .002, z - .006) - .0145, .012); d = smin(d, ln(x - .030, y + .008, z + .006) - .0135, .012)
    d = smin(d, ell(u + .026, v, w + .036, .038, .031, .035), .022); d = smin(d, cap(x, y, z, 0., -.050 * ca - .018 * sa, .050 * sa - .018 * ca, 0., -.036, .13, .011, .010), .024)      # the tendon runs from the heel up the BACK of the leg, however far the foot hangs down
    q = cap(u, v, w, .010, -.010, -.014, .128, -.024, -.043, .031, .0185); q = smin(q, cap(u, v, w, -.012, .012, -.034, .108, .028, -.049, .025, .0150), .026); q = smin(q, cap(u, v, w, .118, -.026, -.052, .098, .026, -.056, .0190, .0150), .018); d = smin(d, q, .030)
    d = smax(d, -ell(u - .045, v + .030, w + .085, .052, .024, .030), .020)                                                  # the hollow of the sole
    t = .20 * clamp((u - .13) * 20, 0., 1.)
    e = cap(u, v, w, .132, -.029, -.047, .172, -.030, -.052, .0140, .0128); e = smin(e, ln(u - .170, v + .030, w + .056) - .0128, .004); e = min(e, cap(u, v, w, .134, -.0080, -.046, .172, -.0080, -.056, .0092, .0088)); e = min(e, cap(u, v, w, .128, .0085, -.048, .161, .0090, -.058, .0086, .0083)); e = min(e, cap(u, v, w, .118, .0235, -.050, .147, .0245, -.059, .0080, .0078)); e = min(e, cap(u, v, w, .104, .0370, -.052, .130, .0385, -.060, .0076, .0076))
    d = smin(d, e, .006); return d, u
@njit(fastmath=True)
def pair(x, y, z, k):
    """two feet of one height: x to their right, y the way they look, z up. The ankles are at z = 0"""
    a = .92 + .20 * (h2(k, 1.) - .5); g = .062 + .02 * h2(k, 2.); d = 1e9; f = 0.
    for i in (-1, 1):
        t = -.16 * i + .20 * (h2(k, 5. + i) - .5); c, s = math.cos(t), math.sin(t); p, q = X_(x, i, g), y - .03 * i * (h2(k, 9.) - .5); p, q = p * c - q * s, p * s + q * c; e, u = foot(p, q, z - .035 * i * (h2(k, 11.) - .5), a + .16 * i * (h2(k, 7.) - .5), float(i))
        if e < d: d = e; f = u
    return d, f
@njit(fastmath=True)
def X_(x, i, g): return x - i * g
@njit(fastmath=True)
def place(x, y, z):
    d = 1e9; u = 0.
    for k in range(ROW.shape[0]):
        X, Y, Z = x - ROW[k, 0], y - ROW[k, 1], z - ROW[k, 2]; q = ln(X, Y, max(abs(Z - .10) - .14, 0.)) - .235
        if q > d: continue
        if q > .08: d = q; continue
        a = ROW[k, 3] * math.pi / 180; c, s = math.cos(a), math.sin(a); e, f = pair(X * c - Y * s, X * s + Y * c, Z, float(k))
        if e < d: d = e; u = f
    return d, u
@njit(fastmath=True)
def scene(x, y, z, P):
    Y = y - CY_; r = math.hypot(x, Y); a = math.atan2(x, Y); d = 9.; m = ROCK
    q = RW - r                                                                              # the wall
    if q < .5: q = q + .20 * vn(a * 5, z * 2.2) + .06 * vn(a * 17, z * 7) + .018 * vn(a * 50, z * 22) - .14
    if y < .6: q = max(q, .3) if y > -1.5 else 1.
    d = min(d, q * .7)
    q = z + .015 - .05 * vn(x * 3, y * 3) - .014 * vn(x * 14, y * 14)
    if q * .8 < d: d = q * .8
    q = ln(x, Y, (z - .42) * .9) - 1.05
    if q < .3:
        e = smin(ell(x + .10, Y, z - .34, .74, .50, .62), ell(x - .20, Y, z - .70, .36, .34, .56), .22) - .20 * vn(x * 3.1 + 3, z * 3.1 + y * 3) - .08 * vn(x * 9, z * 9 + y * 7) + .11
        if e * .6 < d: d = e * .6; m = MASS
    elif q < d: d = q
    q, u = place(x, y, z)
    if q * .9 < d: d = q * .9; m = BONE
    return d, m
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    if m == BONE: return z * 300. + y * 90.
    if nz > .7: return math.hypot(x, y - CY_) * 34.
    return z * 34. + .5 * math.sin(math.atan2(x, y - CY_) * 9)
P5CAM = lambda back=0.: Cam((0., -back, 1.50), (0., -back + math.cos(math.radians(clock.PASSAGE['pitch'])), 1.5 + math.sin(math.radians(clock.PASSAGE['pitch']))), clock.PASSAGE['mm'])
@functools.lru_cache(3)
def plate(W, H, back, ss=2):
    """the finished picture, twice the size, uint8"""
    cam = P5CAM(back); L = [light(1, (.06, CY_ + .72, 1.0), 5.2, 14, 1.0, skip=MASS), light(1, (.12, .30, .70), 3.2, -1, .80)]; B = trace(scene, phase, cam, W, H, np.zeros(4), L, ss, far=16., amb=.03)
    j, i, X = world(B, cam, B.M >= 0); up = np.where(B.M[j, i] == BONE, np.clip((2.16 - X[:, 2]) / .32, 0, 1) ** 1.2, np.clip((2.5 - X[:, 2]) / .8, 0, 1)); B.T[j, i] *= up; img = ink(B); x = np.clip(img, 0, 1); return (np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055) * 255 + .5).astype(np.uint8)
def bouts5():
    a = clock.cue('scored'); g = scored.go
    return g(3, a, .38, 10, (-.20, .20), (.20, .16), 40, .95, .0036, rate=.8, dark=.2) + g(4, .38, .52, 18, (.22, .14), (-.20, .24), -34, 1.05, .0034) + g(5, .52, .66, 24, (-.24, .24), (.26, .12), 64, .90, .0032) + g(6, .66, .78, 26, (.10, .02), (-.05, .40), 4, 1.15, .0034, wild=7.) + g(16, .78, .92, 34, (.26, .12), (-.24, .28), 33, 1.05, .0036, turn=16, wild=8., dark=.4)
def bouts8():
    a = clock.cue('score_all'); g = scored.go
    return g(7, a, .24, 34, (-.50, .15), (.50, .10), 52, 1.35, .0040) + g(8, .24, .36, 44, (.65, -.05), (-.65, .10), -38, 1.7, .0042) + g(9, .36, .50, 56, (-.80, .05), (.80, -.05), 30, 2.1, .0042, wild=8.) + g(10, .50, .64, 64, (0., .50), (0., -.50), -14, 2.6, .0042, turn=14, wild=7.) + g(11, .60, .76, 70, (0., -.52), (0., .52), 6, 2.8, .0038, turn=-3, wild=3., dark=.4)
def rule8(im, t):
    """the end of it: the hand goes on and on until its strokes are ruled lines. Every fourth line from top to bottom, then every fourth between them, and so on; each takes away what was there"""
    h, w = im.shape[:2]; g = clock.SCORE['gap'] * h; sl = clock.SCORE['slope']; n = int(math.ceil((.5 + .5 * abs(sl) * w / h) / clock.SCORE['gap'])) + 1; order = []
    for i, o in enumerate((0, 2, 1, 3)): k = [q for q in range(-n, n + 1) if (q - o) % 4 == 0]; order += k if i % 2 == 0 else k[::-1]
    t0, t1 = .70, 1.07; T = t0 + (t1 - t0) * np.linspace(0, 1, len(order) + 1); r = np.random.default_rng(12); f = lambda q: [np.round(np.array(q) * 16).astype(np.int32)]
    for i, k in enumerate(order):
        off = r.normal(0, 1, 4); z = r.normal(0, 1, 14)
        if t <= T[i]: break
        a = min((t - T[i]) / (T[i + 1] - T[i]) / 3., 1.); x0, x1 = (0., w * a) if i % 2 == 0 else (w * (1 - a), float(w)); loose = 1 - sm(.0, 1., (t - T[i]) / .16); xs = np.linspace(x0, x1, 48); e = xs / w - .5
        Y = h / 2 + k * g + sl * (xs - w / 2) + g * loose * (.8 * off[0] + 2.2 * off[1] * e); q = .5 * g + 1; hw = .21 * g * (1 + .30 * np.interp(xs, np.linspace(0, w, 14), z) * (1 - sm(1.0, 1.12, t)))
        cv2.fillPoly(im, f(np.r_[np.c_[xs, Y - q], np.c_[xs, Y + q][::-1]]), scored.K0, cv2.LINE_AA, 4); cv2.fillPoly(im, f(np.r_[np.c_[xs, Y - hw], np.c_[xs, Y + hw][::-1]]), scored.W9, cv2.LINE_AA, 4)
    return im
def P5(t, W, H):
    a = clock.cue('scored'); back = round(.22 * (1 - min(t / a, 1.)) ** 1.6, 4); im = plate(W, H, back).copy(); scored.lay(im, bouts5(), t); return scored.finish(im)
def P8(t, W, H):
    if t > 1.12: return burin.down(ruled(W, H), 2)
    im = plate(W, H, 0.).copy(); scored.lay(im, bouts5(), 9.); scored.lay(im, bouts8(), t); return scored.finish(rule8(im, t))
