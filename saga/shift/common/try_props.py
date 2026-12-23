import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from props import *; import burin, cv2
from burin import Cam, light
R = np.zeros((32, 8), np.int64); NR = np.full(32, 2, np.int64); OWN = np.zeros(32, np.int64)
for k, v in MINI_RAMPS.items(): R[k, :len(v)] = v; NR[k] = len(v)
OWN[LGLASS] = 1
@njit(fastmath=True)
def sc(x, y, z, P):
    d, m = mini(x, y, z, P); return d * .9, m
@njit(fastmath=True)
def ph(x, y, z, nx, ny, nz, m, P): return z * 160 if m not in (SLEEVE, CLOTH) else (z + x) * 160
def pic(P, cam, W, H, L, ss=2, amb=.25):
    w, h = W * ss, H * ss; M, T, F, K, Z = burin.trace(sc, ph, w, h, cam.row(), P, np.array(L, float), 60., amb, .5 / cam.mm * 36 / w); im = burin.engrave(M, T, F, K, R, NR, OWN, 5. * ss, .1, burin.LIN); im[M < 0] = burin.LIN[2] * .6 + burin.LIN[1] * .4; return burin.down(im, ss)
A = stance(hr=(.26, .22, .95), lamp=1, look=(15, -4)); B = stance(yaw=0, hl=(-.02, .50, 1.34), hr=(.27, .02, .84), look=(8, -12), lean=6, footr=(.10, .10), footl=(-.10, -.12)); C = stance(footr=(.10, .32), footl=(-.10, -.30), lean=9, hips=.06, hr=(.30, .30, 1.02), hl=(-.25, -.16, .85), lamp=1, cloth=(-.05, -.12))
L = [light(0, (-.6, .5, .7), 1.1, -1), light(0, (.8, -.3, .1), .45, 14)]
ims = [pic(A, Cam((-1.6, 4.6, 1.3), (0, 0, .95), 70), 400, 600, L), pic(B, Cam((5., -.4, 1.2), (0, .1, .95), 70), 400, 600, L), pic(C, Cam((-3.4, -3.6, 1.4), (0, 0, .95), 70), 400, 600, L)]
s = [cv2.copyMakeBorder(cv2.resize(i, (100, 150), interpolation=cv2.INTER_AREA), 0, 450, 0, 0, cv2.BORDER_CONSTANT) for i in ims]
@njit(fastmath=True)
def lp(x, y, z, P): d, m = handlamp(x, y, z, P[0]); return d * .9, m + LIRON
sc_ = sc; sc = lp; ims += [pic(np.array([h]), Cam((.5, -1.2, .35), (0, 0, .05), 90), 300, 600, L) for h in (0., .5, 1.)]
@njit(fastmath=True)
def ld(x, y, z, P): d, m = load(x, y, z); return d * .9, (LIRON if m == 0 else SNOUT)
sc = ld; ims.append(pic(np.array([0.]), Cam((-14, -26, 9), (0, 0, 0), 60), 600, 600, L))
cv2.imwrite(sys.argv[1], np.hstack(ims[:3] + s + ims[3:])[..., ::-1])
