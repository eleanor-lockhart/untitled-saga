"""What comes, as the keeper sees it: the warship and its fighters from in front (common/navy.py), as outlines. They are drawn by what they hide.
    outline('warship')      places in metres, the middle of the lamp is the origin, x right, y up (as we see it)
    hull(img, x, y, s, up, wide)     the warship in black on a linear picture: its lamp at (x, y) of a page 1920 wide, s pixels to the metre; up, wide 0..1: how much of its tower and fang, and of its wings, has come out of the light"""
from kbase import *
import numpy as np, cv2, navy as E
_seen = {}
def outline(kind, k=2.4, bay=0.):
    if kind not in _seen:
        ship = kind == 'warship'; d, w = (60000., 2300) if ship else (900., 1500); k = k if ship else 52.; mid = np.array([0, 0, 37. if ship else 0.]); cam = E.Cam(mid - (0, d, 0), mid, k * 36 * d / w)
        q = (E.warship if ship else E.fighter)((0., 0., 0.), E.turn(-90.), 1., bay); I = E._raw([q], cam, [E.sun((0, -1, 0), 1.)], w, w, .1, 1e9, False, 6.5, 8., 0., 1.)[0] >= 0
        c = max(cv2.findContours(I.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea); c = cv2.approxPolyDP(c, 1.1, True)[:, 0].astype(float); _seen[kind] = np.stack([(c[:, 0] + .5 - w / 2) / k, (w / 2 - c[:, 1] - .5) / k + mid[2]], 1)
    return _seen[kind]
def hull(img, x, y, s, up=1., wide=1., reg=0):
    p = outline('warship').copy(); core = 24.; X, Y = p[:, 0], p[:, 1]; X = np.sign(X) * (np.minimum(np.abs(X), core) + np.maximum(np.abs(X) - core, 0) * wide); Y = Y * up; E.poly(img, np.stack([x + X * s, y - Y * s], 1), reg)
@njit(parallel=True, fastmath=True, cache=True)
def _ripples(I, F, M, Q, reach):
    """rings of ruled light round each lamp of Q (rows: x, y, r in samples, how bright), up to where the next one's begin: what the black shapes stand against. Into the tone and the lines of a sky (kwin._sky) before it is cut; only where M is 0 or 3"""
    H, W = I.shape
    for j in prange(H):
        for i in range(W):
            if M[j, i] != 0 and M[j, i] != 3: continue
            best = 1e9; d = 0.; v = 0.
            for n in range(Q.shape[0]):
                if Q[n, 3] <= 0: continue
                e = math.hypot(i + .5 - Q[n, 0], j + .5 - Q[n, 1]); s = e / Q[n, 2]
                if s < best: best = s; d = e; v = Q[n, 3]
            g = v * math.exp(-best / reach)
            if g > I[j, i] and g > .03: I[j, i] = g; F[j, i] = d / H * 108; M[j, i] = 3
def darts(img, L, size=4.8, fat=.17):
    """fighters that look at us: L, rows x, y, r (page 1920), v: how far each has come on. The black cross, and in it the hard lamp. size: half a wing span, in radii of the lamp; fat: so much is added all round, or the thin wings are lost"""
    p = outline('fighter')
    for x, y, r, v in sorted(L, key=lambda q: q[2]):
        if v <= 0: continue
        s = r * size / 11.3; E.poly(img, np.stack([x + p[:, 0] * s, y - p[:, 1] * s], 1), 0, min(1., 2 * v)); q = r * (.4 + .6 * v); c = np.int32(np.round(np.stack([x + p[:, 0] * s, y - p[:, 1] * s], 1) * img.shape[1] / 1920 * 16)); m = np.zeros(img.shape[:2], np.uint8); cv2.polylines(m, [c], True, 255, max(1, round(2 * fat * r * img.shape[1] / 1920)), cv2.LINE_AA, 4); j, i = np.nonzero(m); img[j, i] *= 1 - (m[j, i] / 255. * min(1., 2 * v))[:, None].astype(np.float32); img[j, i] += E.LIN[0] * (m[j, i] / 255. * min(1., 2 * v))[:, None].astype(np.float32); E.disc(img, x, y, q, 10); E.ring(img, x, y, q * 1.38, 1.3, 9, v)
def searching(img, x, y, r, a, long, half=8., n=5, v=1.):
    """a fighter's lamp that looks somewhere else: a small hard disc and its beam, ruled. a: which way on the page (degrees, 0 right, 90 up); v 1 .. 0: it goes out, the beam first"""
    if v <= 0: return
    b = min(1., v * 1.6); w = min(1., v * 2.5)
    if b > .4:
        for k in range(n):
            u = 2 * k / (n - 1) - 1; q = math.radians(a + half * u); d = np.array([math.cos(q), -math.sin(q)]); m = np.array([d[1], -d[0]]); o = np.array([x, y]) + d * r * .6 + m * u * r * .55; e = o + d * long * (b - .4) / .6 * (1 - .12 * abs(u)); wd = 1.25 - .35 * abs(u); E.poly(img, [o - m * wd, e - m * .35, e + m * .35, o + m * wd], 10 if k % 2 == 0 else 9)
    E.disc(img, x, y, r * w, 10)
@njit(parallel=True, fastmath=True, cache=True)
def _flank(img, ok, cx, cy, R, far, y0, bow, grow, tall, k, lin):
    """the side of the warship as her domed plate gives it back: a black edge with one white line, that slides to the left, point first. ok: where the plate is; (cx, cy, R): its middle and half its width, samples; far: how much of the ship has come past the middle (in the same measure); y0: how low the line of its point lies; bow: how much the dome bends it; grow: how fast it gets high behind its point; tall: how high it gets. k: samples to a pixel of 1080"""
    H, W = ok.shape
    for j in prange(H):
        for i in range(W):
            if not ok[j, i]: continue
            u = clamp((i + .5 - cx) / R * .90, -.999, .999); a = math.asin(u); s = a * R * .95 + far                                  # what is near the rim of the dome is small and slow
            if s < 0: continue
            sq = math.cos(a); base = y0 - bow * u * u; h = min(s * grow, tall) + 10 * k * max(0., min(1., (s - 560 * k) / (12 * k))) + 16 * k * max(0., min(1., (s - 1240 * k) / (12 * k)))      # decks: it goes up in steps
            q = s - 330 * k; n = math.floor(q / (228 * k)); v = q - n * 228 * k; h0 = h
            if q > 0: h += max(0., min(13 * k, min((v - 60 * k) * .8, (122 * k - v) * 2.6)))                                          # its guns, one like the other: by them one sees that it moves
            y = j + .5 - (base - h * (.55 + .45 * sq)); low = base + s * .30 - (j + .5)
            if y < -1 or low < -1: continue
            e = clamp(y + 1., 0., 1.) * clamp(low + 1., 0., 1.)
            for m in range(3): img[j, i, m] = img[j, i, m] * (1 - e) + lin[0, m] * e
            g = clamp(3.4 * k - y + .5, 0., 1.) * e
            if g > 0:
                for m in range(3): img[j, i, m] = img[j, i, m] * (1 - g) + lin[10, m] * g
            elif s > 150 * k:                                                                              # one row of hatches; under it ribs, which one hardly sees
                w = s / (38. * k); w -= math.floor(w); w = (w - .5) * 38 * k * sq; y0_ = j + .5 - (base - h0 * (.55 + .45 * sq)); r = y0_ - 24 * k      # (they do not go up and down with the guns)
                if abs(r) < 3.0 * k and abs(w) < 6.5 * k * sq and h > 40 * k:
                    for m in range(3): img[j, i, m] = lin[9, m]
                elif y0_ > 44 * k and abs(w - (y0_ - 44 * k) * .12 * sq) < 1.6 * k * sq and h > 60 * k:
                    for m in range(3): img[j, i, m] = lin[1, m]
