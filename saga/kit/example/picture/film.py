"""Two lamps, both shots. One model of the tower, looked at twice: A from the water, B from just outside the lamp room."""
import math, functools
import numpy as np, cv2
from numba import njit
import burin, clock
from burin import Cam, light, ln, box, cyl, ell, smin, vn
from ease import sm, mix, keys, two
ROCK, WALL, IRON, GLASS = range(4)
# registers from dark to light. The last step is the light's own: F by their lamp (burin rule); GLASS keeps its own
RAMP = np.zeros((32, 8), np.int64); NR = np.full(32, 2, np.int64); OWN = np.zeros(32, np.int64); OWN[GLASS] = 1
for m, r in {ROCK: [0, 1, 2, 3], WALL: [0, 1, 2, 3, 9], IRON: [0, 1, 2, 8], GLASS: [0, 1, 14, 15]}.items(): RAMP[m, :len(r)] = r; NR[m] = len(r)
TOP, Q = 15.0, dict(inline='always', fastmath=True)                 # the gallery's height in metres
@njit(**Q)
def tower(x, y, z, P):
    """P[0]: the shutter, 0 round the glass .. 1 sunk into the wall below it. The tower stands on the origin"""
    r = math.sqrt(x * x + y * y); d = r - (2.6 - .055 * min(max(z, 0.), TOP)); d = max(d * .97, abs(z - TOP / 2) - TOP / 2); m = WALL
    g = cyl(x, y, z - TOP, 3.1, .16, .04)
    for h in (.55, 1.1): g = min(g, ln(r - 2.95, 0., z - TOP - h) - .045)                                              # two rails
    a = math.atan2(y, x) * 12 / (2 * math.pi); a = (a - math.floor(a + .5)) * 2 * math.pi / 12; g = min(g, max(math.hypot(r * math.cos(a) - 2.95, r * math.sin(a)) - .05, abs(z - TOP - .6) - .6))
    g = min(g, cyl(x, y, z - TOP - 3.15, 1.75, .14, .05)); w = max(r * .82 + (z - TOP - 3.2) * .57 - 1.45, TOP + 3.2 - z); g = min(g, w); g = min(g, ln(x, y, z - TOP - 5.85) - .22)
    s = max(abs(r - 1.52) - .05, abs(z - TOP - 1.5 + 2.75 * P[0]) - 1.36) * .9; g = min(g, s)                             # the shutter: an iron sleeve round the glass
    b = max(r - 1.6, abs(z - TOP - .22) - .12); g = min(g, b)
    if g < d: d = g; m = IRON
    q = max(r - 1.12, abs(z - TOP - 1.65) - 1.3)
    if q < d: d = q; m = GLASS
    return d, m
@njit(fastmath=True)
def scene(x, y, z, P):
    d, m = tower(x, y, z, P)
    k = smin(ell(x + 9, y - 3, z + 5.5, 26, 15, 6.6), ell(x - 6, y + 2, z + 4.2, 13, 9, 4.6), 3.) + .5 * (vn(x * .35 + z * .2, y * .35 + z * .5) - .5)
    return (k, ROCK) if k < d else (d, m)
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    if m == ROCK: return (z * 2.2 + .5 * x * .12 + .8 * vn(x * .3, z * .7)) * 1.6
    if m == WALL: return z * 3.4
    if m == GLASS: return math.atan2(y, x) * 9
    return z * 11 + math.atan2(y, x) * 5
LAMP = np.array([0., 0., TOP + 1.65]); FAR = np.array([395., 900., 14.])
def down(t): return sm(clock.cue('sinks'), clock.cue('open'), t)
def shot(cam, W, H, P, lights, dusk, ss=2, beam=0., far=0.):
    w, h = W * ss, H * ss; C = cam.row(); M, T, F, K, Z = burin.trace(scene, phase, w, h, C, P, np.array(lights, float), 400., .10, .5 / cam.mm * 36 / w)
    lit = lights[-1][4] > 0; g = M == GLASS
    if g.any(): i = np.nonzero(g)[1]; q = (i - i.mean()) / max((i.max() - i.min()) / 2, 1); T[g] = np.clip(1.06 - .62 * q * q, 0, 1) if lit else .2          # a drum of ribbed glass: hottest in the middle. One flat colour would be a hole in the picture
    # the sky by direction and the water by where it is: both ruled level, and the rulings stand still on the page while the light goes
    D = burin.rays(cam, w, h); el = np.arcsin(np.clip(D[..., 2], -1, 1)); az = np.arctan2(D[..., 0], D[..., 1]); j = np.mgrid[:h, :w][0].astype(np.float32); sky = (M < 0) & (el >= 0); sea = (M < 0) & (el < 0)
    glow = lambda e: (1 - .72 * dusk) * np.exp(-(((az - .30) / .75) ** 2) * .6) * np.exp(-np.maximum(e, 0) / (.20 - .10 * dusk)); reg = np.array([0, 1, 2, 3, 13, 14]); pitch = 7. * ss * W / 1920
    dist = np.where(sea, C[2] / np.maximum(-D[..., 2], 1e-4), 0); x, y = C[0] + D[..., 0] * dist, C[1] + D[..., 1] * dist; wave = burin_noise(x * .05, y * .012) * .6 + burin_noise(x * .21 + 7, y * .05) * .4
    M2 = np.where(sky, 10, np.where(sea, 11, M)).astype(np.int16); T2 = np.where(sky, .05 + .95 * glow(el), np.where(sea, np.clip(.62 * glow(-el * 1.6) * (.35 + 1.3 * wave), 0, 1), T)).astype(np.float32); F2 = np.where(M < 0, j / pitch, F).astype(np.float32)
    R, N, O = RAMP.copy(), NR.copy(), OWN.copy()
    for m in (10, 11): R[m, :6] = reg; N[m] = 6; O[m] = 1
    img = burin.engrave(M2, T2, F2, K, R, N, O, pitch, .10, burin.LIN)
    if dusk > .3: stars(img, sky & (T2 < .22), az, el, sm(.3, 1., dusk))
    if beam: burin.shaft(img, np.where(M < 0, 1e9, Z).astype(np.float32), C, LAMP, np.array([.93, .36, -.03]) / ln(.93, .36, -.03), math.tan(math.radians(3.1)), .5 * beam, 15, burin.LIN, 15)
    out = burin.down(img, ss)
    if far:
        x, y = project(cam, FAR, W, H)
        dot(out, x, y, 10 * W / 1920 * (.6 + .4 * far), 14)
        for q in range(8): yy, hw = y + (24 + 11 * q) * W / 1920, (17 - 1.7 * q) * far * W / 1920; cv2.line(out, (int((x - hw) * 16), int(yy * 16)), (int((x + hw) * 16), int(yy * 16)), tuple(int(v * 255) for v in burin.SRGB[14]), max(1, round(2.2 * W / 1920)), cv2.LINE_AA, 4)      # and on the water. A far lamp has to be more than a few dozen pixels at 1920
    return out
def burin_noise(x, y): x, y = np.asarray(x, np.float32), np.asarray(y, np.float32); return _noise(x.ravel(), y.ravel()).reshape(x.shape)
@njit(fastmath=True)
def _noise(x, y):
    o = np.empty(x.size, np.float32)
    for k in range(x.size): o[k] = vn(x[k], y[k])
    return o
def stars(img, where, az, el, k):
    g = 34.; i, j = np.floor(az * g), np.floor(el * g); h = lambda a, b: np.modf(np.abs(np.sin(a * 127.1 + b * 311.7) * 43758.5453))[0]; ex, ey = (i + .2 + .6 * h(i + 7, j)) / g, (j + .2 + .6 * h(i, j + 9)) / g
    on = where & (h(i, j) > .45) & (h(i + 11, j + 2) < k) & (np.hypot((az - ex) * np.cos(el), el - ey) < .0011); img[on] = burin.LIN[9]
def project(cam, p, W, H): v = np.array(p, float) - cam.eye; d = v @ cam.f; f = W * cam.mm / 36; return W / 2 + f * (v @ cam.r) / d, H / 2 - f * (v @ cam.u) / d
def dot(img, x, y, r, reg): cv2.circle(img, (int(x * 16), int(y * 16)), max(8, int(r * 16)), tuple(int(v * 255 + .5) for v in burin.SRGB[reg]), -1, cv2.LINE_AA, 4)

def A(t, W, H):
    d = sm(clock.cue('dusk'), clock.cue('night'), t); on = t > 5.2; P = np.array([1. if on else 0.]); q = mix(0, 1, t / clock.LEN['A'])
    cam = Cam((13.5 + 1.2 * q, -58, 5.2), (13.5 + 1.2 * q, 0, 12.6), 33); sun = light(0, (.55, .8, .16), .95 * (1 - .8 * d), 14)
    ans = max(sm(0, .12, t - clock.cue('answer1')) * (1 - sm(.34, .44, t - clock.cue('answer1'))), sm(0, .12, t - clock.cue('answer2')))
    return shot(cam, W, H, P, [sun, light(1, tuple(LAMP), 1.5 if on else 0., 15, 7., skip=GLASS)], d, beam=1. if on else 0., far=ans)
def B(t, W, H):
    P = np.array([down(two(t))]); cam = Cam((5.4, -9.6, TOP + .55), (.55, 0, TOP + 1.9), 38)
    return shot(cam, W, H, P, [light(0, (.55, .8, .16), .22, 14), light(1, tuple(LAMP), 1.7, 15, 3.4, skip=GLASS)], .92)
