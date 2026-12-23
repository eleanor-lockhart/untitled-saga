"""S2: somewhere else. No dock, no planet, no warship: a round hole in the stars with a hair of blue round it (the mouth of the tunnel, as in Y5 of the second film), and very deep in it a ship, lying across it, with her engine burning and one warm window. We fall in and roll as we fall, until her bridge stands upright before us; S0 begins there.
(A stranger saw S0 without this and took the ship for a tower, and the tunnel for a shaft in the middle of the dock: "a picture from outside would have told me otherwise".)
Metres. The tunnel runs along y; its mouth is at y = 0, she is in the middle of it at y = DEEP, bow along x. She is three times as large as in life, or her window would be a pixel."""
import crimson, old; old.use('shift/tunnel', 'alison/ship', 'alison/common')
import math, functools, clock
import numpy as np, cv2, burin
from numba import njit, prange
from burin import light, LIN, vn
from tools import sm, mix
import bore as B, vessel as V, outside as O
R, DEEP, SC, MM = 420., 760., 3., 30; F = 1920 * MM / 36; LEN = clock.LEN['S2'] if hasattr(clock, 'LEN') else 3.
def unit(v): v = np.array(v, float); return v / np.linalg.norm(v)
def even(u): u = min(max(u, 0.), 1.); return u ** 3 * (10 - 15 * u + 6 * u * u)
BOW = unit((1., -.16, .05)); _n = unit(np.array([.0, -1., .10]) - BOW * (np.array([.0, -1., .10]) @ BOW)); SHIP = np.array([BOW, -_n, np.cross(BOW, -_n)])      # _n: the side with the window, it looks at us
AT = np.array([0., DEEP, 0.]); GLASS = AT + SC * (np.array([O.PANE[0], -O.PANE[1], 0.]) @ SHIP); BELL = AT + SC * (np.array([-93., 0, 0]) @ SHIP); GO = -SHIP[0]
FROM, TO, END_AT = 3150., 190., (956., 400.)                                               # how far off her window is, first and last; and where on the page it is at the end
def fall(t): return .05 * min(max(t, 0.) / 1.1, 1.) + .95 * even((t - .70) / (LEN - .62))  # a second to see what it is; then in
def way(t): return FROM * (TO / FROM) ** fall(t)
def camera(t):
    """it looks straight down the tunnel; it only moves aside to where the window is, and rolls until her bow is up"""
    d = way(t); e = even((t - .55) / (LEN - .75)); a = math.radians(90.) * even((t - .50) / (LEN - .62)); r, u = np.array([math.cos(a), 0., -math.sin(a)]), np.array([math.sin(a), 0., math.cos(a)]); f = np.array([0., 1., 0.])
    goal = GLASS - (r * (END_AT[0] - 960) + u * (540 - END_AT[1])) / F * d; q = np.array([GLASS[0], 0., GLASS[2]]) * 0.; eye = q * (1 - e) + goal * e; eye[1] = GLASS[1] - d; return O.Eye(eye, (r, f, u), MM)
@njit(fastmath=True)
def fbm(x, y): return .5 * vn(x, y) + .27 * vn(x * 2.03 + 7.1, y * 2.03 + 3.7) + .15 * vn(x * 4.1 + 1.3, y * 4.1 + 9.2) + .08 * vn(x * 8.3 + 5., y * 8.3 + 2.)
RIVER = -.46
@njit(parallel=True, fastmath=True, cache=True)
def _sky(img, C, R, D, f, lin, way_):
    """everything that is not the hole: a river of stars, violet, engraved along its own way; and the ring. The hole is where a ray meets the plane of the mouth nearer than R to the axis"""
    H, W = img.shape[:2]; k = W / 1920; ux, uy = math.cos(way_), math.sin(way_)
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            q = -C[1] / dy; e = (math.hypot(C[0] + dx * q, C[2] + dz * q) - R) * f / D                                       # pixels of the page outside the edge
            if e < 0: continue
            x, y = f * dx / dy, -f * dz / dy; s = x * ux + y * uy; d = -x * uy + y * ux; w = 215. * (.62 + .5 * vn(s / 420. + 13., 1.7)); c = fbm(s / 260. + 30., d / 120. + 20.)
            p = math.exp(-((d + 90. * (vn(s / 330. + 21., 4.4) - .5)) / w) ** 2) * (.20 + 1.5 * c); g = (d + 70. * (vn(s / 240. + 50., 8.8) - .5) + 16.); p *= 1 - .9 * math.exp(-(g / (26. + 30. * vn(s / 190. + 70., 2.2))) ** 2)      # and a dark lane in it
            v = p * 1.95; n = int(v); fr = v - n; a = (d + 5. * vn(s / 90. + 40., 3.3)) / 6.6; a -= math.floor(a); reg = min(n + (1 if a < fr else 0), 3)
            for h in range(3): img[j, i, h] = lin[reg, h]
            if e < 3.4:                                                                                                      # the hair of blue: C at the edge, B outside it
                a = min(max((1.9 - e) * k + .5, 0.), 1.)
                for h in range(3): img[j, i, h] = lin[11, h] * (1 - a) + lin[12, h] * a if e < 2.9 else img[j, i, h] * .5 + lin[11, h] * .5
@functools.lru_cache(1)
def stars():
    """places in the sky, pixels from the middle of the first page"""
    g = np.random.RandomState(11); o = []; ux, uy = math.cos(RIVER), math.sin(RIVER)
    for n, reg, r, thick in ((1000, 1, 1.0, .3), (1700, 3, .95, 1.), (980, 8, .95, .8), (420, 9, 1.05, .6), (120, 10, 1.4, .3), (18, 10, 2.1, .2)):
        x, y = (g.rand(2, n * 5) - .5) * 2260.; d = -x * uy + y * ux; p = (1 - thick) + thick * np.exp(-(d / 300.) ** 2); q = np.flatnonzero(g.rand(len(x)) < p)[:n]; o += [(x[a], y[a], r, reg) for a in q]
    return o
def put_stars(img, cam, D):
    k = img.shape[1] / 1920; c = lambda reg: tuple(float(v) for v in LIN[reg])
    for x, y, r, reg in stars():
        ex, ez = cam.eye[0] + x / F * D, cam.eye[2] - y / F * D                                 # where the ray to it goes through the plane of the mouth
        if (math.hypot(ex, ez) - R) * F / D < 7: continue
        px, py = 960 + x * cam.r[0] - y * cam.r[2], 540 - x * cam.u[0] + y * cam.u[2]
        if -5 < px < 1925 and -5 < py < 1085: cv2.circle(img, (int(px * k * 8), int(py * k * 8)), int(r * k * 8), c(reg), -1, cv2.LINE_AA, 3)
def lamp_far(img, x, y, a, r=5.2):
    """her window from very far: a point, and rings round it that thin out, as all the lamps of these films have them. a: 1 .. 0 it goes over into the window itself"""
    if a <= .05: return
    k = img.shape[1] / 1920; c = lambda reg: tuple(float(v) for v in LIN[reg]); at = (int(x * k * 8), int(y * k * 8)); cv2.circle(img, at, int(r * min(a * 1.4, 1.) * k * 8), c(15), -1, cv2.LINE_AA, 3)
    for q, (rad, wd, reg) in enumerate(((r + 9, 2.2, 15), (r + 18, 1.7, 14), (r + 28, 1.1, 14))):
        w = wd * min(max(a * 3 - q * .7, 0.), 1.)
        if w > .15: cv2.circle(img, at, int(rad * k * 8), c(reg), max(int(round(w * k)), 1), cv2.LINE_AA, 3)
def S2(t, W, H):
    cam = camera(t); d = way(t); D = -cam.eye[1]; v = abs(way(t + 1 / 48) - way(t - 1 / 48)); T = O.Eye((cam.eye - AT) / R, (cam.r, cam.f, cam.u), MM); fl = 1. + .04 * math.sin(t * 19.) + .03 * math.sin(t * 31.)
    near = lambda q: math.exp(-(max(abs(q * B.S) - .35, 0.) / (.62 if q < 0 else 2.4)) ** 2)      # the rings about her are lit; toward the mouth it is dark
    st = B.state('dusk', d=.30, at=40., gain=.03, cap=.56, lean=.25, bend=.1, slip=.8, black=None, glow=0., haze=.03, fill=.62, side=1.4, turn=1.1, rate=v / R / B.S, ahead=15., back=DEEP / R + .3, bright=.72, up=near)
    p = B.view(T, st, W, H, lights=[B.lamp((BELL + GO * 120. - AT) / R, half=180, power=.46, reach=.30, reg=8, wrap=1.)]); img, Z = p.img, np.full(p.img.shape[:2], 1e9, np.float32); h, w = Z.shape; C = cam.row()
    O.glare(img, Z, cam, BELL + GO * 60., 400., min(.20 * 330. / np.linalg.norm(BELL - cam.eye), .24) * fl, 1.)
    V.ship(img, Z, cam, AT, SHIP, SC, burn=.30, glow=.6, lights=[light(0, (.25, -.75, .55), .46, -1), light(0, (-.2, -.5, -.7), .20, -1)], amb=.09, folk=1, bat=0., far=1e5)
    q = V.seen(cam, AT, SHIP, SC); r = V.window(q, w, h, (68.3, -6.3, -3.8), (72.5, 6.3, 3.8))
    if r: O._pane(img, Z, q, SC, *r, 1.12, 1.16, 0., LIN, 1.02, np.array((.23, .18, 1.24)))
    for reg, wd, kk, n, far in ((8, .30, 1.1, 22, 62.), (9, .22, 1.5, 15, 54.), (10, .13, 2.4, 8, 60.)): V.jet(img, Z, C, BELL - GO * 26. * SC, GO, wd, kk, n, LIN, reg, 26. * SC, far * SC * fl)
    if D > 1: _sky(img, C, R, D, F, LIN, RIVER); put_stars(img, cam, D)
    x, y = O.on_page(cam, GLASS); lamp_far(img, x, y, 1 - sm(22., 50., F * 7. * SC / d)); return burin.down(img, 2)
