"""1: her face. uv run python saga/alison/design/alison/face.py [width] [ss]"""
from hair import *
import cv2, burin, time
from burin import Cam, light
W = int(sys.argv[1]) if len(sys.argv) > 1 else 1920; ss = int(sys.argv[2]) if len(sys.argv) > 2 else 2; HH = W * 9 // 16
OUT = ROOT / 'out/alison/design'; OUT.mkdir(parents=True, exist_ok=True); GREY = '--grey' in sys.argv
COLLAR, TRIM, BACK, FRAME = 14, 15, 16, 17
RAMPS = {SKIN: [0, 2, 3, 9, 10], LIP: [0, 1, 2, 3, 9], BROW: [0, 1, 13, 14], LINER: [0, 0, 1], WHITE: [1, 3, 9, 10], IRIS: [4, 5, 6], FLECK: [14, 15, 15], PUPIL: [0, 0], SCALP: [0, 1, 13, 14], STUD: [0, 1, 8, 9, 10], SEAM: [0, 1, 2, 3], HAIR: [0, 0, 13, 14], COLLAR: [0, 0, 1, 2, 3], TRIM: [0, 1, 8, 9, 10], BACK: [0, 1, 2, 3], FRAME: [0, 0, 1, 2, 3]}
RA = np.zeros((32, 8), np.int64); NR = np.full(32, 2, np.int64); OWN = np.ones(32, np.int64)
for k, v in RAMPS.items(): RA[k, :len(v)] = v; NR[k] = len(v)
OWN[[SKIN, STUD, TRIM]] = 0
@njit(fastmath=True)
def scene(x, y, z, P):
    X, Y, Z = tohead(x, y, z, P); q = ln(X, Y, Z + .4) - 2.6
    if q > .4: return q * S, -1
    d, m = head(X, Y, Z, P)
    # a stiff collar, open at the throat, one side higher than the other
    r = math.hypot(X, (Y + .28) * .95); a = math.atan2(X, Y + .28); top = -1.12 + .20 * math.cos(a) * -1 + .10 * math.sin(a); R = .46 + .11 * clamp((Z + 2.2) / 1.0, 0., 1.3)
    c = max(abs(r - R) - .028, Z - top, .50 - abs(a) + .22 * (Z + 1.2)); c = min(c, max(ell(X, Y + .30, Z + 3.0, 1.9, .95, 1.02), .46 - abs(a) + .22 * (Z + 1.2)))
    if c < d: d = c; m = COLLAR if Z < top - .05 or r > R + .6 else TRIM
    return d * S * .86, m
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    if m == COLLAR or m == TRIM: X, Y, Z = tohead(x, y, z, P); return Z * 50 + X * 10
    return hphase(x, y, z, P, m)
def picture():
    w, h = W * ss, HH * ss; t0 = time.time(); eye = np.array((0., -1.05, .0)); cam = Cam(eye, (0.022, 0, -.008), mm=76, roll=-3)
    A = axes((-.42, -1, .02), roll=5); H = mk((0, 0, 0), A, eye + (-.02, .05, .0), smile=.82, lean=.25, op=.84, low=0., brow=.0)
    L = np.array([light(1, (-.44, -.72, .30), 1.30, 15 if '--white' not in sys.argv else 10, 1.2), light(0, (.80, .50, .30), 1.1, -1), light(0, (.3, -1, -.35), .10, -1)], float)
    M, T, F, K, Z = burin.trace(scene, phase, w, h, cam.row(), H, L, 6., .07, .5 / cam.mm * 36 / w); print('trace %.1f' % (time.time() - t0))
    if GREY: return burin.down(np.repeat(np.clip(T, 0, 1)[..., None] * np.where(np.isin(M, [LIP, BROW, LINER, PUPIL, SCALP]), .35, 1)[..., None], 3, 2).astype(np.float32) ** 1.6, ss)
    if '--bald' not in sys.argv:
        pts, rad, occ = plume(H); L2 = L.copy(); L2[:, 4] *= (.92, .8, 1.); draw(M, T, F, K, Z, cam.row(), pts, rad, occ, L2, HAIR, .18, 2.6)
    T[M == SCALP] *= .72; T[M == WHITE] = np.clip(T[M == WHITE] * 1.15 + .12, 0, .97); T[M == IRIS] = np.clip(T[M == IRIS], .55, .86)
    back(M, T, F, K, w, h)
    img = burin.engrave(M, T.astype(np.float32), F.astype(np.float32), K, RA, NR, OWN, 7. * ss * W / 1920, .10, burin.LIN); print('all %.1f' % (time.time() - t0)); return burin.down(img, ss)
def back(M, T, F, K, w, h):
    """a round window and what goes by it: rings about a middle, and vague"""
    j, i = np.mgrid[:h, :w].astype(np.float32); u, v = (i - w * .86) / w, (j - h * .36) / w; b = M < 0; r = np.hypot(u, v * 1.04) + 1e-6; a = np.arctan2(v, u); rr = r * (1 + .045 * np.sin(a * 2 + 7 * r) + .022 * np.sin(a * 5 - 14 * r + 1))
    t = .30 + .30 * np.sin(np.log(rr + .02) * 9) * np.clip(r * 6, 0, 1) - .25 * np.exp(-(r / .035) ** 2) + .1 * np.sin(a * 2 + 1); inside = r < .30; ring = (r >= .30) & (r < .335)
    M[b & inside] = BACK; T[b & inside] = np.clip(t, .02, .95)[b & inside]; F[b & inside] = (np.log(rr + .03) * 40)[b & inside]
    o = b & ~inside; M[o] = FRAME; T[o] = np.where(ring, .55 + .4 * np.cos(a + 2.4), .16 + .22 * np.exp(-((r - .335) / .10) ** 2) * (np.cos(a - .7) * .5 + .5))[o]; F[o] = np.where(ring, a * 90, r * w / (7 * ss * W / 1920))[o]; K[b] = -1
    # whoever she is being pleasant to: near us, black, no more than an edge
    x, y = 1.015 - i / w, j / w; e = lambda cx, cy, a_, b_, c=0.: (np.hypot(((x - cx) * math.cos(c) + (y - cy) * math.sin(c)) / a_, ((y - cy) * math.cos(c) - (x - cx) * math.sin(c)) / b_) - 1) * min(a_, b_)
    sm = lambda p, q, k: np.minimum(p, q) - np.maximum(k - np.abs(p - q), 0) ** 2 / (4 * k)
    d = sm(sm(e(.955, .275, .083, .112, .06), np.maximum(np.abs(x - .965 - .02 * (y - .4)) - .052, np.abs(y - .42) - .1), .05), e(1.00, .600, .215, .150, -.06), .05); d = np.minimum(d, e(.868, .292, .013, .027, .2))
    q = d < 0; M[q] = FRAME; T[q] = (1.1 * np.exp(np.minimum(d, 0) / .011) * np.clip(np.gradient(d, axis=1) * w, 0, 1) ** 1.5)[q]; F[q] = (y * w / (7 * ss * W / 1920))[q]; K[q] = -1
if __name__ == '__main__':
    im = picture(); p = OUT / ('alison_1.png' if W == 1920 and not GREY and '--bald' not in sys.argv else 'wip_1.png'); 
    if '--zoom' in sys.argv: im = im[HH//12:HH*11//12, W//8:W*5//8]
    cv2.imwrite(str(p), im[..., ::-1]); print(p, 'black %.0f%%' % (100 * np.mean(im.max(2) < 75)))
