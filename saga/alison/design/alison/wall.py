"""2: she stands on the wall. uv run python saga/alison/design/alison/wall.py [width] [ss]"""
from body import *
import cv2, burin, time
from burin import Cam, light
W = int(sys.argv[1]) if len(sys.argv) > 1 else 1920; ss = int(sys.argv[2]) if len(sys.argv) > 2 else 2; HH = W * 9 // 16; OUT = ROOT / 'out/alison/design'
WALL, FLOOR, FURN, DOOR, MAN, LAMP = 21, 22, 23, 24, 25, 26
RAMPS = {SKIN: [0, 2, 3, 9, 10], NAIL: [0, 0, 1], LIP: [0, 0, 1, 2], BROW: [0, 1, 13, 14], LINER: [0, 0, 1], WHITE: [3, 9, 10], IRIS: [4, 6, 6], FLECK: [6, 6], PUPIL: [0, 0], SCALP: [0, 1, 13, 14], STUD: [0, 1, 8, 9, 10], SEAM: [0, 1, 2, 3], HAIR: [0, 0, 13, 14],
         JACKET: [0, 0, 1, 2, 8, 15], TRIM: [0, 1, 8, 9, 10], TROUSER: [0, 1, 2, 8, 9], BOOT: [0, 1, 8, 9, 10], MAGNET: [12, 12], BELT: [0, 1, 8, 9], TOOL: [0, 1, 8, 9, 10], WALL: [0, 1, 2, 3], FLOOR: [0, 1, 2, 3, 8], FURN: [0, 1, 2, 8, 9], DOOR: [15, 15], MAN: [0, 0, 1], LAMP: [15, 15], 31: [1, 2, 3, 12]}
RA = np.zeros((32, 8), np.int64); NR = np.full(32, 2, np.int64); OWN = np.ones(32, np.int64)
for k, v in RAMPS.items(): RA[k, :len(v)] = v; NR[k] = len(v)
OWN[[SKIN, STUD, TRIM, BOOT, TOOL, TROUSER, JACKET]] = 0
XR, XL, ZF, ZC, YD = 1.35, -2.15, -1.15, 1.42, 8.
@njit(fastmath=True, cache=True)
def man(x, y, z):
    """somebody on the floor, where a floor ought to be"""
    d = ell(x, y, z - 1.66, .085, .10, .12); d = smin(d, cap(x, y, z, 0., 0., 1.40, 0., 0., 1.05, .17, .14), .08); d = smin(d, cap(abs(x), y, z, .185, 0., 1.40, .235, -.03, .88, .055, .045), .03); d = min(d, cap(x, y, z, 0., 0., 1.0, 0., 0., .72, .175, .20))
    return min(d, smin(d, cap(abs(x), y, z, .09, 0., .95, .14, 0., .05, .085, .060), .05))
@njit(fastmath=True, cache=True)
def chair(x, y, z):
    d = box(x, y, z - .45, .21, .21, .025, .01); d = min(d, box(x, y - .20, z - .74, .20, .018, .17, .01)); return min(d, box(abs(x) - .18, abs(y) - .18, z - .22, .016, .016, .23, .004), box(abs(x) - .18, y - .20, z - .6, .014, .014, .2, .004))
@njit(fastmath=True)
def scene(x, y, z, P):
    # the ship's corridor: ribs every 1.3 m, corners cut
    k = (y + .5) / 1.3; f = abs(k - math.floor(k) - .5) * 1.3; rib = clamp((.60 - f) * 0 + (f - .53) * 12, 0., 1.) * .07
    wx = min(XR - x, x - XL); pan = .012 * clamp((abs(abs(z + .05) - .55) - .012) * 200, -1., 0.) * clamp((.50 - f) * 25, 0., 1.); d = wx - rib - (.012 + pan if f < .5 else .012); m = WALL
    c = (min(XR - x, x - XL) + (ZC - z)) * .7071 - .36 - rib; d = min(d, c); q = ZC - z - rib; d = min(d, q)
    q = z - ZF; g = y * 9; g = abs(g - math.floor(g) - .5); h = x * 9; h = abs(h - math.floor(h) - .5); q += .012 * clamp((min(g, h) * -1 + .30) * 9, 0., 1.) * (1 if XL + .5 < x < XR - .5 else 0)
    if q < d: d = q; m = FLOOR
    q = box(x - (XL + XR) / 2 + .1, 0., z - ZC + .035, .05, 1., .03, .01); k2 = y / 2.6; q = max(q, abs(k2 - math.floor(k2) - .5) * 2.6 - .85)
    if q < d: d = q; m = LAMP
    # the far end: a door that stands on the floor, and light behind it
    q = YD - y; q = max(q, -box(x + 1.38, y - YD, z - ZF - 1.0, .52, .5, 1.0, .10))
    if q < d: d = q; m = WALL
    q = YD + .45 - y
    if q < d: d = q; m = DOOR
    q = ln(x + 1.36, y - YD + .5, z - ZF - .9) - 1.1
    if q < d:
        if q > .1: d = q
        else:
            q = man(x + 1.36, y - YD + .5, z - ZF)
            if q < d: d = q; m = MAN
    # a table and two chairs, and what is on the table is on it because it is strapped
    tx, ty, tz = x - .05, y - 2.1, z - ZF; q = ln(tx, ty, tz - .5) - 1.25
    if q < d:
        if q > .1: d = q
        else:
            q = min(cyl(tx, ty, tz - .74, .46, .022, .008), cyl(tx, ty, tz - .37, .045, .37, .01), cyl(tx, ty, tz - .02, .26, .02, .008)); q = min(q, chair(tx * .8 + ty * .6 - .70, -tx * .6 + ty * .8 + .10, tz), chair(-tx * .9 + ty * .44 - .0, -tx * .44 - ty * .9 - .78, tz))
            q = min(q, max(cyl(tx - .12, ty + .15, tz - .815, .042, .055, .006), -cyl(tx - .12, ty + .15, tz - .84, .035, .055, .003)), cyl(tx + .15, ty + .02, tz - .86, .038, .10, .02))
            if q < d: d = q; m = FURN
    X, Y, Z = local(x, y, z, P); q = ell(X, Y, Z - .95, .60, .50, 1.12)
    if q < d:
        if q > .06: d = q
        else:
            q, mm = body(X, Y, Z, P)
            if q < d: d = q; m = mm
            q = min(cap(X, Y, Z, P[690], P[691], P[692], P[693], P[694], P[695], .010, .012), max(ln(X - P[693], Y - P[694], Z - P[695]) - .030, -ln(X - P[693] * 1.0 - P[696], Y - P[694] - P[697], Z - P[695] - P[698]) + .020)) if P.shape[0] > 698 else 1e9
            if q < d: d = q; m = TOOL
    return d * .9, m
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    if m == WALL:
        if abs(nz) > .8: return x * 60
        return z * 60 + (x * 40 if abs(nx) < .9 else 0.) 
    if m == FLOOR: return y * 40
    if m == FURN: return z * 200 + x * 30
    if m > 20 and m < 27: return z * 60
    X, Y, Z = local(x, y, z, P); return bphase(X, Y, Z, P, m)
def picture():
    w, h = W * ss, HH * ss; t0 = time.time(); eye = np.array((-.62, -3.15, .0)); cam = Cam(eye, (-.16, 0, .10), mm=35)
    if '--feet' in sys.argv: cam = Cam(eye, (1.12, 0, .40), mm=120)
    if '--head' in sys.argv: cam = Cam(eye, (-.35, 0, .40), mm=110)
    f = np.array([.05, -.74, -.67]); u = np.array([-1., 0, 0]); A = axes(f, u); at = np.array([XR - .012, .0, .37])
    P, j = person(at, A, (.20, .06, .150), (-.215, -.06, .150), 42, 26, (.36, .10, 1.06), (-.27, .07, 1.08), eye, face=A @ np.array([-.20, -1, .02]), roll=0, er=(1, -.8, .1), el=(-1, -.5, .0), smile=.10, lean=.5, op=.86,
                  hr=dict(n=(-.6, .5, -.4), shape=HD.bar(.012)), hl=dict(f=(.75, .10, -.62), n=(.62, -.35, .70), shape=HD.RELAXED))
    wr = P[12 + BN + HN:12 + BN + HN + HD.N]; g = HD._world(wr, (0, .083, .0245)); ax = wr[3:6]; Q = np.zeros(700); Q[:len(P)] = P
    assert len(P) <= 690, len(P); Q[690:693] = g - ax * .10; Q[693:696] = g + ax * .22; Q[696:699] = ax * .022; P = Q
    L = np.array([light(1, (-1.15, -1.5, 1.15), 1.9, 15, 1.7), light(1, (-1.35, 6.8, .1), 1.5, 15, 3.2), light(1, (.75, -1.9, -.55), .85, -1, 1.5), light(1, (-.3, 2.2, 1.2), .9, -1, 1.3)], float)
    L = np.vstack([L] + [light(1, tuple(at + (np.array([*(j[a][:2] - .042 * j[t][:2]), .035]) + np.array([s * .055, 0, 0])) @ A + (0, -.062, 0)), 1.5, 12, .045) for a, t, s in (('ar', 'tr', 0), ('al', 'tl', 0))])
    M, T, F, K, Z = burin.trace(scene, phase, w, h, cam.row(), P, L, 30., .07, .5 / cam.mm * 36 / w); print('trace %.1f' % (time.time() - t0))
    H = P[12 + BN:12 + BN + HN]; pts, rad, occ = plume(H, seed=7, length=3.9, drift=(.0, -.35, .75), fringe=False, key=A @ np.array([-.6, -.7, .6])); pts = at + pts @ A; L2 = L.copy(); L2[:, 4] *= .8
    draw(M, T, F, K, Z, cam.row(), pts, rad, occ, L2, HAIR, .16, 1.0)
    wl = (M == WALL) & (K == 12); M[wl] = 31; T[M == WHITE] = .9; T[M == IRIS] = .8; T[M == SCALP] *= .75
    img = burin.engrave(M, T, F, K, RA, NR, OWN, 6.6 * ss * W / 1920, .10, burin.LIN); print('all %.1f' % (time.time() - t0)); return burin.down(img, ss)
if __name__ == '__main__':
    im = picture(); p = OUT / ('alison_2.png' if W == 1920 else 'wip_2.png'); cv2.imwrite(str(p), im[..., ::-1]); print(p, 'black %.0f%%' % (100 * np.mean(im.max(2) < 75)))
    cv2.imwrite(str(OUT / 'wip_2s.png'), cv2.resize(cv2.resize(im, (160, 90), interpolation=cv2.INTER_AREA), (640, 360), interpolation=cv2.INTER_NEAREST)[..., ::-1])
