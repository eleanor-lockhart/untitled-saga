"""press: one frame. scene + sky -> engraved picture. shot(...) is all a film needs."""
import math
import numpy as np, cv2
import burin, sky as SK, coven as CV
from burin import Cam, light
R, NR = CV.table()
OWN = np.zeros(32, np.int64); OWN[[CV.IRIS, CV.PUPIL, CV.GLASS, CV.FARLAMP]] = 1        # these keep their own register whatever lights them
SUN = (-.62, .52, .30)
def shot(cam, P, lights, W=1920, H=1080, ss=2, amb=.05, sky=None, eyes=.0, pitch=7.0, far=6000., gap=.10, glow=0.0, t=0., shaft=None, eps=None):
    w, h = W * ss, H * ss; C = cam.row(); eps = eps or .5 * cam.mm ** -1 * 36 / w
    M, T, F, K, Z = burin.trace(CV.scene, CV.phase, w, h, C, P, np.array(lights, np.float64), far, amb, eps, CV.GROUND if P[CV.IX['land']] > 0 else -1)
    land = M >= 0
    if cam is not None:
        s = dict(az=-6, alt=13, r=15, tilt=-14, sun=SUN, haze=.80, baz=27, lean=.42, stars=1., rails=1., rim=0.); s.update(sky or {})
        S = np.array([s['az'], s['alt'], s['r'], s['tilt'], *s['sun'], s['haze'], s['baz'], s['lean'], t, w * cam.mm / 36., s['stars'], s['rails'], s['rim'] * w / 1920], np.float64)
        SK.sky(M, T, F, K, Z, C, S)
    if eyes: 
        for m, v in ((CV.IRIS, 1.), (CV.EYE, .35)): T[M == m] = np.maximum(T[M == m], eyes * v)
    far_ = (M == CV.MESA); T[far_] = T[far_] * .8 + .06
    img = burin.engrave(M, T, F, K, R, NR, OWN, pitch * ss * W / 1920, gap, burin.LIN)
    if shaft:
        a = np.array(shaft['to'], float) - np.array(shaft['src'], float); a /= np.linalg.norm(a)
        burin.shaft(img, Z, C, np.array(shaft['src'], float), a, math.tan(math.radians(shaft.get('half', 2.2))), shaft.get('k', .35), shaft.get('n', 22), burin.LIN, 10)
        if shaft.get('lamp'):                                                            # the thing the beam comes out of: white, with a red eye
            x, y = project(cam, shaft['src'], w, h); far_off = float(np.linalg.norm(np.array(shaft['src'], float) - cam.eye)); r = shaft['lamp'] * w / 1920
            jj, ii = np.mgrid[:h, :w]; d = np.hypot(ii - x, (jj - y) * 1.5); v = Z > far_off
            img[(d < r) & v] = burin.LIN[10]; img[(d < r * .42) & v] = burin.LIN[13]
    if glow:
        g = np.where(((M == CV.GLASS) | (M == CV.FARLAMP))[..., None], burin.LIN[15], 0).astype(np.float32); s2 = 8
        g = cv2.resize(g, (w // s2, h // s2), interpolation=cv2.INTER_AREA); b = sum(cv2.GaussianBlur(g, (0, 0), q * W / 1920 * ss / s2) * k for q, k in ((10, .5), (40, .5), (130, .5)))
        img += cv2.resize(b, (w, h)) * glow
    return burin.down(img, ss)
def save(path, img): cv2.imwrite(str(path), img[..., ::-1])
def project(cam, p, W=1920, H=1080):
    v = np.array(p, float) - cam.eye; d = v @ cam.f; f = W * cam.mm / 36; return W / 2 + f * (v @ cam.r) / d, H / 2 - f * (v @ cam.u) / d
def dot(img, x, y, r, reg):
    c = tuple(int(v * 255 + .5) for v in burin.SRGB[reg]); cv2.circle(img, (int(x * 16), int(y * 16)), int(r * 16), c, -1, cv2.LINE_AA, 4)
