"""Things that are in more than one builder's shots. Metres, z up. Import them; do not redraw them.

    handlamp(x, y, z, hood) -> (d, m)   THE lamp: theirs, all through the film. Origin at the middle of the glass; it hangs from its ring, .235 above.
                                        hood 0 open .. 1 shut (an iron sleeve that slides down). m: IRON, GLASS (register F, shines by itself)
    load(x, y, z) -> (d, m)             the cage of three tanks. Long axis x, posts at both ends, disc to disc 13.8 m (it fits tug.LOAD, turned so that its x is the tug's y)
                                        m: STEEL, TANK0, TANK1, TANK2. A tank that is on shines orange (E) from inside; off it is a dark ball (0 1 2)
    mini(x, y, z, P) -> (d, m)          the Anarchist whole and small: for wides, up to about a third of the frame high. P = stance(...)
    stance(at, yaw, ...) -> P           local axes: x their RIGHT, y the way they face, z up. yaw 0 faces +y of the world, turning left with +
MINI_RAMPS gives registers dark to light for each material."""
import sys, math, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT / 'saga') not in sys.path: sys.path.insert(0, str(ROOT / 'saga'))
import numpy as np
from numba import njit
from burin import ln, clamp, smin, smax, ell, cap, box, cyl
IRON, GLASS = 0, 1
@njit(fastmath=True)
def handlamp(x, y, z, hood):
    r = math.hypot(x, y); d = cyl(x, y, z + .082, .078, .014, .005); d = min(d, cyl(x, y, z + .064, .064, .010, .004))                     # the foot
    q = max(math.hypot((abs(x) - abs(y)) * .7071, (abs(x) + abs(y)) * .7071 - .073) - .0055, abs(z) - .075); d = min(d, q)                  # four posts
    d = min(d, max(abs(math.hypot(r - .073, z - .0) - .0) - .0035, 0.))                                                                      # one wire round the middle
    top = .080; d = min(d, cyl(x, y, z - top - .008, .078, .010, .004)); d = min(d, cap(x, y, z, 0., 0., top + .015, 0., 0., top + .058, .070, .026)); d = min(d, cyl(x, y, z - top - .075, .020, .014, .004))
    q = math.hypot(math.hypot(x, z - .205) - .034, y) - .0065; d = min(d, q)                                                                 # the ring it hangs from
    zc = .132 - .132 * hood; sl = max(abs(r - .086) - .004, abs(z - zc) - .074); d = min(d, sl); m = IRON                                    # the sleeve: up round the cap, or down over the glass
    d = min(d, box(x, y + .094, z - zc + .02, .016, .012, .012, .004))                                                                       # its thumb catch, on the -y side
    g = cyl(x, y, z, .052, .064, .014)
    if hood < .985 and g < d: d = g; m = GLASS
    return d, m
STEEL, TANK0, TANK1, TANK2 = 0, 1, 2, 3
@njit(fastmath=True)
def load(x, y, z):
    ax = abs(x); k = clamp(math.floor(x / 3.7 + .5), -1., 1.); d = ln(x - k * 3.7, y, z) - 1.82; m = TANK1 + int(k); r = math.hypot(y, z)
    if max(ax - 7.1, r - 3.2) > 2.: return max(ax - 7.1, r - 3.2), STEEL
    t = max(r - .5, ax - 5.6); q = math.hypot(abs(y) - 1.72, abs(z) - 1.72) - .19; t = min(t, max(q, ax - 5.7)); s = max(abs(y), abs(z))
    v = ax - clamp(math.floor(ax / 3.7), 0., 1.) * 3.7 - 1.85; t = min(t, max(abs(s - 1.72) - .16, abs(v) - .17)); t = min(t, max(abs(s - 1.72) - .19, abs(ax - 5.55) - .2))
    t = min(t, max(math.hypot((abs(y) - abs(z)) * .7071, ax - 5.55) - .17, s - 1.8))
    t = min(t, max(r - .34, ax - 6.9)); t = min(t, max(r - .95, abs(ax - 6.75) - .15))                                                       # the post at each end, and its disc
    return (t, STEEL) if t < d else (d, m)
CAPM, BROW, LENS, MASK, SNOUT, COWL, SMOCK, SLEEVE, TROU, CLOTH, BOOT, HAND, LIRON, LGLASS = range(14)
MINI_RAMPS = {CAPM: [0, 1, 2, 3], BROW: [1, 8, 9, 10], LENS: [0, 1, 8, 9], MASK: [0, 1, 2], SNOUT: [1, 2, 14], COWL: [0, 1, 2, 3, 8], SMOCK: [0, 1, 2, 8, 9], SLEEVE: [2, 2, 14, 14], TROU: [0, 1, 2, 2, 8], CLOTH: [2, 14, 14], BOOT: [0, 0, 1, 2], HAND: [1, 8, 9], LIRON: [0, 1, 8], LGLASS: [15, 15]}
def _ik(a, b, l1, l2, pole):
    d = b - a; L = min(np.linalg.norm(d), (l1 + l2) * .999); u = d / (np.linalg.norm(d) + 1e-9); b = a + u * L; x = (l1 * l1 - l2 * l2 + L * L) / (2 * L); h = math.sqrt(max(l1 * l1 - x * x, 0)); p = np.array(pole, float); p -= u * (p @ u); n = np.linalg.norm(p)
    return a + u * x + (p / n * h if n > 1e-6 else 0), b
def stance(at=(0, 0, 0), yaw=0., footr=(.11, .02), footl=(-.11, -.02), rise_r=0., rise_l=0., hips=.0, sway=0., lean=4., bend=0., twist=0., look=(0., 0.), hr=(.26, .06, .80), hl=(-.26, .06, .80), er=(.6, -1., 0), el=(-.6, -1., 0), lamp=0, hood=0., cloth=(0., 0.), breath=0.):
    """at: the ground between their feet. hips: how much lower than standing. sway: hips to their right. lean: trunk forward, degrees. bend: to their right. twist and look=(turn, nod): to their LEFT and up are +
    hr, hl: where the hands go. er, el: which way the elbows point. lamp: 0 none, 1 in the right hand, -1 in the left. cloth: how far the hanging end is blown (x, y). breath: lung() 0..1"""
    R = math.radians; pel = np.array([sway, 0., .955 - hips]); ax = np.array([math.sin(R(bend)), math.sin(R(lean)), math.cos(R(lean))]); ax /= np.linalg.norm(ax); ch = pel + ax * (.50 + .008 * breath); c, s = math.cos(R(twist)), math.sin(R(twist))
    X = np.array([c, s, 0.]); X -= ax * (X @ ax); X /= np.linalg.norm(X); shr, shl = ch + X * .185 + ax * (.02 + .012 * breath), ch - X * .185 + ax * (.02 + .012 * breath); hd = ch + ax * .235 + np.array([0, .035, 0]); hr, hl = np.array(hr, float), np.array(hl, float)
    fr, fl = np.array([footr[0], footr[1], .085 + rise_r]), np.array([footl[0], footl[1], .085 + rise_l]); hipr, hipl = pel + X * .09, pel - X * .09; kr, fr = _ik(hipr, fr, .445, .445, (.15, 1, 0)); kl, fl = _ik(hipl, fl, .445, .445, (-.15, 1, 0)); elr, hr = _ik(shr, hr, .30, .285, er); ell_, hl = _ik(shl, hl, .30, .285, el)
    ly, lp = R(look[0] + twist * .5), R(look[1]); F = np.array([-math.sin(ly) * math.cos(lp), math.cos(ly) * math.cos(lp), math.sin(lp)])
    lampat = hr if lamp > 0 else hl; return np.concatenate([np.array(at, float), [R(yaw)], pel, ch, shr, shl, elr, ell_, hr, hl, kr, kl, fr, fl, hd, F, [abs(lamp), *(lampat - np.array([0, 0, .235])), hood, *cloth]]).astype(np.float64)
@njit(fastmath=True)
def mini(x, y, z, P):
    x -= P[0]; y -= P[1]; z -= P[2]; c, s = math.cos(P[3]), math.sin(P[3]); x, y = x * c + y * s, -x * s + y * c
    b = ln(x, y, z - .95) - 1.25
    if b > .6: return b, SMOCK
    px, py, pz = P[4], P[5], P[6]; cx, cy, cz = P[7], P[8], P[9]
    # legs: wide trousers over boots
    d = 1e9; m = TROU
    for q in range(2):
        g = 1. if q == 0 else -1.; k = 28 + 3 * q; f = 34 + 3 * q
        t = cap(x, y, z, px + g * .085, py, pz - .02, P[k], P[k + 1], P[k + 2], .112, .098); t = smin(t, cap(x, y, z, P[k], P[k + 1], P[k + 2], P[f], P[f + 1] - .01, P[f + 2] + .03, .098, .112), .05)
        if t < d: d = t; m = TROU
        t = cap(x, y, z, P[f], P[f + 1] - .045, P[f + 2] - .035, P[f] + g * .012, P[f + 1] + .150, P[f + 2] - .045, .052, .043)
        if t < d: d = t; m = BOOT
    # the smock: a loose bell from the shoulders to the top of the thighs
    ux, uy, uz = cx - px, cy - py, cz - pz; L = ln(ux, uy, uz); ux /= L; uy /= L; uz /= L; w = (x - px) * ux + (y - py) * uy + (z - pz) * uz; w1 = clamp(w, -.20, L - .06); a, e = x - px - ux * w1, (y - py - uy * w1) * 1.32; o = z - pz - uz * w1
    t = (ln(a, e, o) - (.192 - .055 * clamp(w1 + .20, 0., .30) / .30 + .035 * clamp((w1 - .18) / .25, 0., 1.))) * .8; t = max(t, -(w + .27)); t = smin(t, cap(x, y, z, P[10], P[11], P[12] - .01, P[13], P[14], P[15] - .01, .066, .066), .07)
    if t < d: d = t; m = SMOCK
    # arms: the right sleeve is orange from the shoulder; the left is the smock's
    t = smin(cap(x, y, z, P[10], P[11], P[12], P[16], P[17], P[18], .072, .070), cap(x, y, z, P[16], P[17], P[18], P[22], P[23], P[24], .070, .050), .03)
    if t < d: d = t; m = SLEEVE
    t = smin(cap(x, y, z, P[13], P[14], P[15], P[19], P[20], P[21], .070, .066), cap(x, y, z, P[19], P[20], P[21], P[25], P[26], P[27], .066, .046), .03)
    if t < d: d = t; m = SMOCK
    t = min(ell(x - P[22], y - P[23], z - P[24] + .03, .040, .046, .068), ell(x - P[25], y - P[26], z - P[27] + .03, .040, .046, .068))
    if t < d: d = t; m = HAND
    # the end of orange cloth that hangs from the waist, on their left
    v = clamp((pz + .02 - z) / .56, 0., 1.); a, e = x - px + .125 - P[51] * v * v + .02 * v, y - py - .115 - P[52] * v * v; t = box(a, e, z - pz + .26, .052 + .040 * v, .014, .28, .012) * .85
    if t < d: d = t; m = CLOTH
    # cowl, and the head in it
    hx, hy, hz = x - P[40], y - P[41], z - P[42]; t = ell(hx, hy + .025, hz + .185, .170, .160, .105); t = smin(t, ell(hx, hy + .07, hz + .14, .13, .12, .10), .05)
    if t < d: d = t; m = COWL
    f0, f1, f2 = P[43], P[44], P[45]; rx, ry = f1, -f0; n = math.hypot(rx, ry) + 1e-9; rx /= n; ry /= n; vx, vy, vz = ry * f2, -rx * f2, rx * f1 - ry * f0                 # their right, and up
    a = hx * rx + hy * ry; f = hx * f0 + hy * f1 + hz * f2; u = hx * vx + hy * vy + hz * vz
    t = ell(a, f + .005, u, .092, .118, .132); q = ell(a, f + .012, u - .030, .101, .126, .118); q = max(q, -(u - .045 + .30 * f)); mm = MASK if u < -.005 else BROW
    if q < t: t = q; mm = CAPM
    if t < d: d = t; m = mm
    t = cyl(abs(a) - .042, u - .002, f - .108, .034, .016, .004)
    if t < d: d = t; m = LENS
    t = min(cap(a, f, u, 0., .08, -.05, 0., .150, -.068, .050, .034), cyl(f - .035, u + .062, abs(a) - .098, .034, .022, .006))
    if t < d: d = t; m = MASK
    t = cap(a, f, u, 0., .148, -.074, 0., .163, -.079, .029, .027)
    if t < d: d = t; m = SNOUT
    if P[46] > 0:
        t, k = handlamp(x - P[47], y - P[48], z - P[49], P[50])
        if t < d: d = t; m = LIRON + k
    return d, m
