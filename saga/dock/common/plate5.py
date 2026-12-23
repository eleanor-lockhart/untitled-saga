"""What the ship saw. A slip of glass with five small pictures on it, one after another, from the camera over the round door of the engine room, black on yellow like a lit window: nobody; the navigator comes, that cloud of hair with its tags; she stands before the door; (one picture); the door stands open, and nobody is there.
The fourth has been wiped out: there is nothing in that place but four corner brackets, and one can look through it. A row with one missing (Ellie, 23 December: "he found security footage was deleted and is asking about that").
Bubbles are white, screens are cyan, Alison's own light is cyan: only this is yellow, so nobody takes it for one of the others. Whoever holds it is lit by it, warm.

    import crimson, old; old.use('alison/common'); import plate5 as P5
    im, a = P5.strip(wiped=1., s=0., n=480)        the row as a picture: im linear (h, w, 3), a (h, w): 1 where there is a picture, 0 where one looks through. n: how wide one picture is, in pixels
        wiped   0 the fourth is there .. 1 it is gone; between, a finger is wiping it out, from the left to the right (P5.edge(wiped) = where the finger is, 0..1 across the fourth picture)
        s       seconds of the fourth picture's own little scene (lie5.deed: she fires at lie5.SHOT = 1.10 s; at 2.6 it is over)
        fill    0..1: a shadow plays in the empty place, the same scene again (F5, F6): black, but for her red hair, and the shot
        again   0..1: and then a black hand comes up in that shadow and wipes it out, left to right, as she did it (W3): what is behind the hand is empty glass
        lit     five numbers 0..1, how bright each picture is (default all .8): bring up the one a finger is on
        mirror  seen from behind, through the glass
    P5.scene(k, n, s=0.)                           one of the five by itself, large (k 0..4; 3 is the wiped one, whole)
    P5.WIDE, P5.HIGH                               metres: the row. The middle of the row is the plate's origin. P5.middle(k) -> x of the middle of picture k (0..4); each is P5.ONE wide
    inside numba:  d, m = P5.plate(x, y, z)        the slip itself: x along the row, z up, its face looks to -y. m: P5.GLASS, P5.EDGE (a thin metal frame), P5.GRIP (the end one holds it by, at -x)
    P5.sample(im, a, x, z) -> rgb, alpha           the row's colours at places x, z of the face (arrays, metres; outside the row alpha 0). Lay them over your picture AFTER engraving, before burin.down:  img[q] = img[q] * (1 - al) + rgb * al
    P5.over(im8, corners, ...)                     the row laid flat into a finished uint8 picture, in perspective: corners = the places (x, y in pixels) of upper left, upper right, lower right, lower left of the row
It shines by itself (F, falling to E): put a burin.light of class 15 before its face."""
import math, numpy as np, cv2, burin
from numba import njit
from burin import LIN, box
import lie5
from lie5 import ring, _other, _she, RING_, A_
WIDE, GAPS = .300, .045; ONE = WIDE / (5 + 4 * GAPS); HIGH = ONE * .75; GLASS, EDGE, GRIP = range(3); FOLK = (0, 0); PAPER, FAINT = 15, 14
def middle(k): return -WIDE / 2 + ONE * (.5 + k * (1 + GAPS))
def edge(w): return w * 1.12 - .06
def _fill(L, n, im, mirror=False):
    h = im.shape[0]
    for p, r in L:
        p = np.asarray(p, float); a = np.zeros((h, n), np.uint8); cv2.fillPoly(a, [np.round(np.stack([(p[:, 0] + 1) * n / 2, (.75 - p[:, 1]) * n / 2], 1) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4); a = (a.astype(np.float32) / 255)[..., None]; im = im * (1 - a) + LIN[r] * a
    return im
def _room(n, open_, k=.8):
    """the engine room from its corner: a wall ruled in yellow, the round door, the floor. k: how bright"""
    h = int(n * .75); j, i = np.mgrid[:h, :n].astype(np.float32); u, v = (i + .5) / n * 2 - 1, .75 - (j + .5) / n * 2; pitch = 1 / max(20., n / 9.); s = np.abs((j / n) / pitch - np.floor((j / n) / pitch) - .5); tone = np.clip(1.30 * k - .30 * np.hypot(u * .8, v * 1.1) - .28 * (v < -.655), .05, 1.); c = np.clip((tone * .5 - s) / (1 / (pitch * n)) + .5, 0, 1)[..., None]; im = LIN[0] * (1 - c) + LIN[PAPER] * c
    cx, cy, rx, ry = RING_; L = [(ring(cx, cy, rx * 1.36, ry * 1.23, 60), 0), (ring(cx, cy, rx * 1.10, ry * 1.06, 60), PAPER)]
    for q in range(10): b = math.radians(36 * q + 8); L.append((ring(cx + rx * 1.23 * math.cos(b), cy + ry * 1.145 * math.sin(b), .019, n=10), PAPER))
    if open_: L += [(ring(cx, cy, rx * 1.02, ry * 1.01, 60), 0)] + [(ring(cx + x, cy + y, .011, n=8), PAPER) for x, y in ((-.08, .20), (.06, -.10), (.02, .11), (-.05, -.24))]
    else: L += [(A_([(cx - rx, cy + d - .020), (cx + rx, cy + d - .020), (cx + rx, cy + d + .020), (cx - rx, cy + d + .020)]), 0) for d in (-.19, 0., .19)] + [(A_([(cx - .020, cy - ry), (cx + .020, cy - ry), (cx + .020, cy + ry), (cx - .020, cy + ry)]), 0)]
    return _fill(L, n, im)
def _halo(L, w=.030):
    """a light rim round black figures, so that they stand clear of a black ring"""
    out = []
    for p, r in L:
        p = np.asarray(p, float); c = p.mean(0); d = p - c; m = np.linalg.norm(d, axis=1, keepdims=True); out.append((c + d * (1 + w / np.maximum(m, .02)), PAPER))
    return out + L
def _woman(dx, n, im, k=1.02, s=0.):
    L = [(np.asarray(p, float) + (dx, 0), {9: 0}.get(r, r)) for p, r in _other(0., k)]; tag = [(p, PAPER) for p, r in L[-4:]]; return _fill(_halo([(p, r) for p, r in L[:-4] if r in (0, 9)]) + tag, n, im)
def _deed(s, n, im, bg=PAPER):
    """the fourth picture: all black, but her hair is red and the shot is white"""
    L = [(p, {9: 0, 12: 10, 8: 0}.get(r, r)) for p, r in lie5.deed(s)[12:] if r != 'halo']; return _fill(_halo([(p, r) for p, r in L if r == 0], .026) + [(p, r) for p, r in L if r != 0], n, im)
def brackets(im, a, n, reg=PAPER, live=True):
    """four corners, as a camera draws them, and a round spot: it is running. An empty place has the corners only"""
    h = im.shape[0]; w = max(1, round(n * .014)); g = round(n * .045); l = round(n * .13)
    for y0, sy in ((g, 1), (h - g, -1)):
        for x0, sx in ((g, 1), (n - g, -1)):
            p, q = sorted((x0, x0 + sx * l)); y = y0 if sy > 0 else y0 - w; im[y:y + w, p:q] = LIN[reg]; a[y:y + w, p:q] = 1.; p, q = sorted((y0, y0 + sy * l)); x = x0 if sx > 0 else x0 - w; im[p:q, x:x + w] = LIN[reg]; a[p:q, x:x + w] = 1.
    return im, a
def scene(k, n, s=0., lit=.8):
    im = _room(n, k >= 3, lit); im = _woman(.52, n, im) if k == 1 else _woman(-.02, n, im) if k == 2 else _deed(s, n, im) if k == 3 else im; return brackets(im, np.ones(im.shape[:2], np.float32), n, 0)[0]
_KEEP = {}
def _fixed(k, n, lit):
    q = (k, n, round(lit, 2))
    if q not in _KEEP:
        if len(_KEEP) > 60: _KEEP.clear()
        _KEEP[q] = scene(k, n, 0., q[2])
    return _KEEP[q]
def _hand(n, e):
    """a black hand, fingers up, that comes from below and wipes to the right: its middle is at e (0..1 across). -> 0..1"""
    h = int(n * .75); a = np.zeros((h, n), np.uint8); c = np.array([e * 2 - 1, -.10]); P = lambda p: np.round(np.stack([(np.asarray(p, float)[:, 0] + c[0] + 1) * n / 2, (.75 - np.asarray(p, float)[:, 1] - c[1]) * n / 2], 1) * 16).astype(np.int32)
    for p, r0, r1 in (([(-.10, .02), (-.17, .24), (-.19, .43)], .056, .040), ([(-.03, .06), (-.05, .32), (-.05, .55)], .058, .040), ([(.05, .06), (.07, .30), (.08, .52)], .056, .040), ([(.12, .02), (.17, .20), (.20, .38)], .050, .036), ([(-.12, -.16), (-.27, -.04), (-.36, .10)], .060, .044)):
        cv2.fillPoly(a, [P(lie5._tube(p, r0, r1))], 255, cv2.LINE_AA, 4)
    cv2.fillPoly(a, [P(lie5._soft([(-.17, .06), (.0, .12), (.17, .05), (.17, -.18), (.11, -.34), (.12, -1.2), (-.10, -1.2), (-.11, -.34), (-.19, -.16)], 40))], 255, cv2.LINE_AA, 4); return a.astype(np.float32) / 255
def strip(wiped=1., s=0., n=480, fill=0., again=0., lit=(.8,) * 5, mirror=False):
    h, g = int(n * .75), int(round(n * GAPS)); W = 5 * n + 4 * g; im = np.zeros((h, W, 3), np.float32) + LIN[0]; a = np.ones((h, W), np.float32); j = np.arange(h); tear = (np.sin(j * 1.7) + np.sin(j * .43 + 1.)) * n * .018; there = lambda w: np.clip(np.arange(n)[None] - (edge(w) * n + tear[:, None] * (0 < w < 1)), 0, 1).astype(np.float32) if w > 0 else np.ones((h, n), np.float32)
    for k in range(5):
        x = k * (n + g)
        if k != 3: im[:, x:x + n] = _fixed(k, n, lit[k]); continue
        q = there(wiped); p = scene(3, n, s, lit[3]) if wiped < 1 else np.zeros((h, n, 3), np.float32); e_ = np.zeros((h, n), np.float32); im_, _ = np.zeros((h, n, 3), np.float32), None; im_, e_ = brackets(im_, e_, n, PAPER)          # the empty place
        if fill > 0:                                                                                                                       # a shadow falls into it: the same scene, on clear warm light
            M = lie5.play(s, n); B = np.zeros((h, n, 3), np.float32) + LIN[PAPER]
            for r_, reg in ((0, 0), (9, 0), (13, 13), (12, 10)): m = M[r_][:h, :, None]; B = B * (1 - m) + LIN[reg] * m
            f = np.full((h, n), fill, np.float32)
            if again > 0: hd = _hand(n, edge(again) + .02); B = B * (1 - hd[..., None]); f = np.maximum(f * there(again), hd * fill)
            im_ = B * f[..., None] + im_ * (1 - f[..., None]); e_ = np.maximum(e_ * (1 - f), f); im_ = im_ / np.maximum(1, 1)
        im[:, x:x + n] = p * q[..., None] + im_ * (1 - q[..., None]); a[:, x:x + n] = q + e_ * (1 - q)
        if k and g: pass
    for k in range(4): a[:, (k + 1) * n + k * g:(k + 1) * (n + g)] = .85                                                                      # between two pictures: dark glass
    return (im[:, ::-1], a[:, ::-1]) if mirror else (im, a)
@njit(fastmath=True, cache=True)
def plate(x, y, z):
    d = box(x, y, z, WIDE / 2 + .004, .0016, HIGH / 2 + .0035, .001); m = GLASS
    e = max(box(x, y, z, WIDE / 2 + .0075, .0032, HIGH / 2 + .0070, .002), -max(abs(x) - WIDE / 2 - .003, abs(z) - HIGH / 2 - .0025))
    if e < d: d = e; m = EDGE
    e = box(x + WIDE / 2 + .026, y, z, .021, .0050, HIGH / 2 + .0070, .004)
    if e < d: d = e; m = GRIP
    return d, m
def sample(im, a, x, z):
    H, W = a.shape; x, z = np.asarray(x, np.float32), np.asarray(z, np.float32); n = x.size; w = min(max(n, 1), 4096); h = -(-n // w); u = np.full(h * w, -9., np.float32); v = u.copy(); u[:n] = (x.ravel() / WIDE + .5) * W - .5; v[:n] = (.5 - z.ravel() / HIGH) * H - .5
    q = np.dstack([im * a[..., None], a]).astype(np.float32); r = cv2.remap(q, u.reshape(h, w), v.reshape(h, w), cv2.INTER_LINEAR, borderValue=0.).reshape(-1, 4)[:n].reshape(*x.shape, 4); al = r[..., 3:]; return r[..., :3] / np.maximum(al, 1e-6), al
def over(im8, corners, k=1., **kw):
    im, a = strip(**kw); H, W = a.shape; h, w = im8.shape[:2]; M = cv2.getPerspectiveTransform(np.float32([(0, 0), (W, 0), (W, H), (0, H)]), np.float32(corners)); q = cv2.warpPerspective(np.dstack([im * a[..., None], a]).astype(np.float32), M, (w, h), flags=cv2.INTER_AREA)
    x = im8.astype(np.float32) / 255; b = np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4); return burin.down((b * (1 - q[..., 3:] * k) + q[..., :3] * k).astype(np.float32), 1)
if __name__ == '__main__':                                                                                      # a look at it, large and as small as it will be
    import sys
    rows = []
    for kw in (dict(wiped=0., s=0.), dict(wiped=0., s=1.2), dict(wiped=.55, s=1.9), dict(wiped=1., lit=(.3, .3, 1., .8, .3)), dict(fill=1., s=1.25), dict(fill=1., s=2.4), dict(fill=1., s=3.2, again=.5)):
        im, a = strip(n=330, **kw); im = im * a[..., None] + (1 - a[..., None]) * burin.LIN[2]; rows.append(burin.down(im, 1)); rows.append(np.zeros((8, rows[0].shape[1], 3), np.uint8))
    big = np.vstack(rows); small = cv2.resize(rows[6], None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA); big = np.vstack([big, np.zeros((small.shape[0] + 8, big.shape[1], 3), np.uint8)]); big[-small.shape[0]:, -small.shape[1]:] = small; cv2.imwrite(sys.argv[1], big[..., ::-1])
