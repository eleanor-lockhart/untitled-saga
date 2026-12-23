"""The sign of the lost box: a square crossed corner to corner. One shape for the admiral's table (B3, B5), the wall of the lamp room (R9) and the Aurora's screen (A9).

    (u, v)                  the square is -1..1 both ways; u right, v up. (Turn or tilt it by turning u and v before you ask.)
    sign.cut(u, v)          0..1, for arrays or numbers: 1 where the plate is CUT OUT, the four triangles between the bars. This is the sign everywhere: filled, with a dark cross, as it was on the last film's screen (M3); and it is what light through a stencil draws
    sign.bars(u, v)         0..1: the other way round, only the lines: the square's four sides and its two diagonals. For a thin drawing (wire, engraving), or as the metal of the plate itself
    sign.brackets(u, v)     0..1: four corners standing round it at 1.75, for a sign that says "this one is wanted". Never on the lamp room's wall
        w: how thick the bars are (.13), soft: how wide the edge is, both in the units of u. A lamp far from its stencil: soft .10; a screen: soft 0.02
    sign.cut1(u, v, w, soft), bars1, brackets1(u, v, at, arm, w, soft)      the same for one point, inside numba (all arguments must be given)
    sign.draw(img, x, y, r, reg=13, frame=None, turn=0., yaw=0., line=False, soft=None, a=1.)
        on a picture. img: (H, W, 3) float, linear, as burin.engrave makes it; or (H, W, 3) uint8; or (H, W) a map of registers. x, y: its middle in pixels, r: half its side in pixels
        reg: its register (13 the crimson, 10 white); frame: the brackets' register, or None. turn: radians in the plane. yaw: radians about its upright (it narrows and comes back). line: only the lines. a: 0..1 how much it is there

Thrown on a wall by a lamp behind a cut plate (R9):  s = sign.cut1((x - x0) / r, (z - z0) / r, .13, .06)   and   light *= s   on that wall.
Pictures of it: python saga/dock/common/sign.py  ->  out/dock/wip/things/sign.png"""
import math, numpy as np
from numba import njit
W_, SOFT = .13, .03
def _st(d, soft): t = np.clip(.5 - np.asarray(d, float) / max(soft, 1e-6), 0, 1); return t * t * (3 - 2 * t)          # d: distance, negative inside
def _d(u, v, w):
    a, b = np.abs(u), np.abs(v); m = np.maximum(a, b); return m, np.abs(a - b) * .70710678 - w / 2                    # (outside is m > 1), distance to the diagonals
def cut(u, v, w=W_, soft=SOFT):
    m, x = _d(u, v, w); return _st(np.maximum(m - (1 - w), -x), soft)
def bars(u, v, w=W_, soft=SOFT):
    m, x = _d(u, v, w); return _st(np.maximum(np.minimum(np.abs(m - (1 - w / 2)) - w / 2, x), m - 1), soft)
def brackets(u, v, at=1.75, arm=.62, w=.20, soft=SOFT):
    a, b = np.abs(u), np.abs(v); m = np.maximum(a, b); return _st(np.maximum(np.abs(m - at) - w / 2, (at - arm) - np.minimum(a, b)), soft)
@njit(fastmath=True, cache=True)
def _s1(d, soft): t = min(max(.5 - d / max(soft, 1e-6), 0.), 1.); return t * t * (3 - 2 * t)
@njit(fastmath=True, cache=True)
def cut1(u, v, w, soft): a, b = abs(u), abs(v); return _s1(max(max(a, b) - (1 - w), w / 2 - abs(a - b) * .70710678), soft)
@njit(fastmath=True, cache=True)
def bars1(u, v, w, soft): a, b = abs(u), abs(v); m = max(a, b); return _s1(max(min(abs(m - (1 - w / 2)) - w / 2, abs(a - b) * .70710678 - w / 2), m - 1), soft)
@njit(fastmath=True, cache=True)
def brackets1(u, v, at, arm, w, soft): a, b = abs(u), abs(v); return _s1(max(abs(max(a, b) - at) - w / 2, (at - arm) - min(a, b)), soft)
def draw(img, x, y, r, reg=13, frame=None, turn=0., yaw=0., line=False, soft=None, a=1.):
    import burin
    if a <= 0 or r <= 0: return img
    h, w = img.shape[:2]; k = 2.75 if frame is not None else 1.5; x0, x1, y0, y1 = max(int(x - r * k), 0), min(int(x + r * k) + 2, w), max(int(y - r * k), 0), min(int(y + r * k) + 2, h)
    if x1 <= x0 or y1 <= y0: return img
    Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float32); X = (X + .5 - x) / r; Y = (y - Y - .5) / r; c, s = math.cos(turn), math.sin(turn); U, V = X * c + Y * s, -X * s + Y * c; q = math.cos(yaw); q = math.copysign(max(abs(q), .035), q); soft = 1.4 / r if soft is None else soft
    for f, g in ((bars if line else cut, reg), (brackets, frame)):
        if g is None: continue
        m = f(U / q if f is not brackets else U, V, soft=soft) * a; p = img[y0:y1, x0:x1]
        if img.ndim == 2: p[m > .5] = g
        elif img.dtype == np.uint8: p[:] = (p * (1 - m[..., None]) + burin.SRGB[g] * 255 * m[..., None] + .5).astype(np.uint8)
        else: p[:] = p * (1 - m[..., None]) + burin.LIN[g] * m[..., None]
    return img
if __name__ == '__main__':
    import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R / 'saga')]
    import crimson, burin, cv2
    im = np.zeros((300, 1500, 3), np.float32); im[:] = burin.LIN[0]
    for i, kw in enumerate((dict(frame=10), dict(frame=10, yaw=.9), dict(reg=10), dict(reg=10, soft=.12, turn=.06), dict(line=True, frame=15))): draw(im, 150 + 300 * i, 150, 78, **kw)
    a = burin.down(np.repeat(np.repeat(im, 2, 0), 2, 1), 2); b = np.zeros((48, 1500, 3), np.uint8)
    for i in range(5): b[8:40, 134 + 300 * i:166 + 300 * i] = cv2.resize(a[:, 300 * i:300 * i + 300], (32, 32), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(R / 'out/dock/wip/things/sign.png'), np.vstack([a, b])[..., ::-1])
