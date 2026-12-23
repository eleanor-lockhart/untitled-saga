"""3: it comes to her. uv run python saga/alison/design/alison/comes.py [width] [ss]"""
from body import *
import cv2, burin, time
from burin import Cam, light
from press import project
W = int(sys.argv[1]) if len(sys.argv) > 1 else 1920; ss = int(sys.argv[2]) if len(sys.argv) > 2 else 2; HH = W * 9 // 16; OUT = ROOT / 'out/alison/design'
CAN, BAND, SHELL, FIELD = 21, 22, 23, 24
RAMPS = {SKIN: [0, 2, 3, 9, 10], NAIL: [0, 0, 1, 2], LIP: [0, 1, 2, 3], BROW: [0, 1, 13, 14], LINER: [0, 0, 1], WHITE: [3, 9, 10], IRIS: [4, 5, 6], FLECK: [14, 15], PUPIL: [0, 0], SCALP: [0, 1, 13, 14], STUD: [0, 1, 8, 9, 10], SEAM: [0, 1, 2, 3], HAIR: [0, 0, 13, 14],
         JACKET: [0, 0, 1, 2, 8, 15], TRIM: [0, 1, 8, 9, 10], TROUSER: [0, 0, 1, 2], BOOT: [0, 1, 8], MAGNET: [12, 12], BELT: [0, 1, 8, 9], CAN: [0, 1, 8, 9, 10], BAND: [0, 13, 13], SHELL: [0, 1, 2, 9, 10], FIELD: [0, 1, 2, 3, 3, 9]}
RA = np.zeros((32, 8), np.int64); NR = np.full(32, 2, np.int64); OWN = np.ones(32, np.int64)
for k, v in RAMPS.items(): RA[k, :len(v)] = v; NR[k] = len(v)
OWN[[SKIN, STUD, TRIM, CAN, SHELL, JACKET]] = 0
@njit(fastmath=True)
def thing(x, y, z):
    """an inhaler, its own axes, metres: a can standing in a bent sleeve; the way out points along -x"""
    d = box(x, y, z + .004, .0125, .0125, .026, .009); q = box(x + .020, y, z + .026 + .18 * x, .018, .0115, .0090, .006); d = smin(d, q, .010); d = max(d, -box(x + .040, y, z + .026 + .18 * x, .012, .0088, .0062, .004)); m = SHELL
    q = cyl(x, y, z - .034, .0098, .022, .003); q = min(q, cyl(x, y, z - .058, .0060, .004, .001))
    if q < d: d = q; m = CAN
    if abs(z - .008) < .0045 and m == SHELL: m = BAND
    return d, m
@njit(fastmath=True)
def scene(x, y, z, P):
    X, Y, Z = local(x, y, z, P); d, m = body(X, Y, Z, P); x -= P[690]; y -= P[691]; z -= P[692]; q = ln(x, y, z) - .085
    if q < d:
        if q > .01: d = q
        else:
            q, mm = thing((x * P[693] + y * P[694] + z * P[695]) / 1.15, (x * P[696] + y * P[697] + z * P[698]) / 1.15, (x * P[699] + y * P[700] + z * P[701]) / 1.15); q *= 1.1
            if q < d: d = q; m = mm
    return d * .92, m
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    if m in (21, 22, 23): return ((x - P[690]) * P[699] + (y - P[691]) * P[700] + (z - P[692]) * P[701]) * 700
    X, Y, Z = local(x, y, z, P); o = 12 + BN + HN + HD.N; H2 = P[o:o + HD.N]
    if (m == SKIN or m == NAIL) and ln(X - H2[0], Y - H2[1], Z - H2[2]) < .24 and Z < 1.55: return HD.hand_phase(X, Y, Z, 0., 0., 1., 0 if m == SKIN else 1, H2)
    return bphase(X, Y, Z, P, m)
def picture():
    w, h = W * ss, HH * ss; t0 = time.time(); eye = np.array((.30, -1.62, 1.61)); cam = Cam(eye, (.285, 0, 1.60), mm=45)
    A = axes((-1, -.10, 0)); at = np.zeros(3); wd = lambda *v: A @ np.array(v, float)
    P, j = person(at, A, (.1, 0, .15), (-.1, 0, .15), 0, 0, (.25, .2, 1.1), wd(.335, -.37, 1.375), (-3., -.85, 1.80), face=wd(-1, -.33, .06), roll=-3, el=(-.3, -.2, -1), smile=.75, lean=.2, op=.82,
                  hr=dict(n=(-1, 0, 0), shape=HD.RELAXED), hl=dict(f=wd(1, -.12, .02), n=wd(-.10, -.42, 1), shape=HD.blend(HD.RELAXED, HD.FLAT, .35)))
    Q = np.zeros(710); Q[:len(P)] = P; P = Q; C = np.array([.665, -.40, 1.515]); P[690:693] = C
    z_ = np.array([.42, -.18, .88]); z_ /= np.linalg.norm(z_); x_ = np.array([.85, .30, -.3]); x_ -= z_ * (x_ @ z_); x_ /= np.linalg.norm(x_); P[693:702] = np.concatenate([x_, np.cross(z_, x_), z_])
    L = np.array([light(1, (.35, -1.0, 2.15), 1.30, 15, 1.1), light(1, (-.55, -.62, 1.98), 1.25, 15, .62), light(0, (-.75, -.35, .1), .2, -1), light(0, (.3, .8, .4), .5, -1)], float)
    M, T, F, K, Z = burin.trace(scene, phase, w, h, cam.row(), P, L, 6., .06, .5 / cam.mm * 36 / w); print('trace %.1f' % (time.time() - t0))
    H = P[12 + BN:12 + BN + HN]; pts, rad, occ = plume(H, seed=11, length=2.7, drift=(.1, -.45, .75), fringe=False, key=A @ np.array([.1, -.8, .7])); pts = at + pts @ A; L2 = L.copy(); L2[:, 4] *= .85
    draw(M, T, F, K, Z, cam.row(), pts, rad, occ, L2, HAIR, .14, 1.0)
    T[M == WHITE] = .9; T[M == IRIS] = np.clip(T[M == IRIS], .5, .9); T[M == SCALP] *= .66
    # the space between: the ruling of the air itself runs from the thing to the palm
    wr = P[12 + BN + HN + HD.N:]; pa = HD._world(wr[:HD.N], (0, .055, .02)) @ A; ax, ay = project(cam, pa, w, h); bx, by = project(cam, C, w, h); jj, ii = np.mgrid[:h, :w].astype(np.float32); b = M < 0
    th = np.arctan2(jj - ay, ii - ax) - np.arctan2(jj - by, ii - bx); th = (th + np.pi) % (2 * np.pi) - np.pi; l = math.hypot(bx - ax, by - ay); ra, rb = np.hypot(ii - ax, jj - ay), np.hypot(ii - bx, jj - by)
    e = (ra + rb) / l - 1; t = .13 + .80 * np.exp(-e / .42) + .10 * np.exp(-e / 3.)
    M[b] = FIELD; T[b] = np.clip(t, 0, .885)[b]; F[b] = (np.abs(th) * 46)[b]; K[b] = -1
    img = burin.engrave(M, T, F, K, RA, NR, OWN, 7. * ss * W / 1920, .10, burin.LIN); print('all %.1f' % (time.time() - t0)); return burin.down(img, ss)
if __name__ == '__main__':
    im = picture(); p = OUT / ('alison_3.png' if W == 1920 else 'wip_3.png'); cv2.imwrite(str(p), im[..., ::-1]); print(p, 'black %.0f%%' % (100 * np.mean(im.max(2) < 75)))
