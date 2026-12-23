"""The picture they carry: an old stiff print, 14 x 10 cm, creased down the middle. Left of the crease somebody tall in a big orange coat, a pale shell for a face,
their hand on the shoulder of a small child whose cap is far too big. Right of it, folded behind, the man in the black hat: his hand is on the orange shoulder.

    ink(u, v) -> register 0..15, or -1 where there is no paper (worn corners, a nick)            inside numba or out
    ink_px(u, v, px)   the same for a small or distant picture: px is the size of one sample in centimetres; lines finer than that are left out
u from -1 to 1 across the open print, 0 the crease, the hidden half is u > 0; v from -1 to 1 up it. HALF = (.07, .05): half its size in metres.
back(u, v) -> register   the back of the paper
SHADE[r]: registers dark to light for a point whose ink is r, so that a light can play on it (use the light's strength as the tone)
table(w) -> (h, w) int8 picture of registers.     python saga/shift/common/print_.py out.png  draws it large, folded, and at 200 pixels"""
import sys, math, pathlib
ROOT = next(q for q in [*pathlib.Path(__file__).resolve().parents, pathlib.Path('/home/eleanor/untitled-saga')] if (q / 'saga/burin.py').exists())
if str(ROOT / 'saga') not in sys.path: sys.path.insert(0, str(ROOT / 'saga'))
import numpy as np
from numba import njit, prange
HALF = (.07, .05)
SHADE = {0: [0, 0, 0], 1: [0, 0, 1], 2: [0, 1, 2], 3: [0, 1, 2, 3], 8: [0, 1, 2, 8], 9: [0, 1, 8, 9], 10: [0, 1, 8, 9, 10], 13: [0, 2, 13, 13], 14: [0, 2, 14, 14]}
J = dict(inline='always', fastmath=True)
@njit(**J)
def _c(x, a, b): return a if x < a else (b if x > b else x)
@njit(**J)
def _ss(a, b, x): t = _c((x - a) / (b - a), 0., 1.); return t * t * (3 - 2 * t)
@njit(**J)
def _seg(x, y, ax, ay, bx, by, ra, rb):
    ux, uy = bx - ax, by - ay; t = _c(((x - ax) * ux + (y - ay) * uy) / (ux * ux + uy * uy + 1e-12), 0., 1.); return math.hypot(x - ax - ux * t, y - ay - uy * t) - (ra + (rb - ra) * t)
@njit(**J)
def _el(x, y, a, b): k = math.hypot(x / a, y / b); return k * (k - 1) / (math.hypot(x / (a * a), y / (b * b)) + 1e-9)
@njit(**J)
def _bx(x, y, a, b, r): p, q = abs(x) - a + r, abs(y) - b + r; return math.hypot(max(p, 0.), max(q, 0.)) + min(max(p, q), 0.) - r
@njit(**J)
def _sm(a, b, k): h = max(k - abs(a - b), 0.) / k; return min(a, b) - h * h * k * .25
@njit(**J)
def _h(i, j): v = math.sin(i * 127.1 + j * 311.7) * 43758.5453; return v - math.floor(v)
@njit(**J)
def _n(x, s): i = math.floor(x); f = x - i; f = f * f * (3 - 2 * f); return _h(i, s) * (1 - f) + _h(i + 1, s) * f
@njit(**J)
def _cut(p, tone, px, lo, hi):
    """engraved lines of `hi` on `lo`: p counts lines at one a tenth of a centimetre; where they would be finer than the picture can hold every second one goes"""
    tone = _c(tone, 0., 1.)
    if tone <= .04: return lo
    if tone >= .96: return hi
    while px > .042: p *= .5; px *= .5
    f = p - math.floor(p); return hi if abs(f - .5) < tone * .5 else lo
@njit(**J)
def _hand(x, y, s):
    """a long hand laid over a shoulder from the right: the wrist at (.62, .30), the fingers over the near side. -> distance, and distance to the dark between the fingers. s: size"""
    x /= s; y /= s; d = _sm(_seg(x, y, 1.2, .34, .12, .20, .19, .24), _seg(x, y, .12, .20, -.10, .12, .24, .22), .1); g = 9.
    for k in range(4):
        ax, ay = -.24 + .148 * k, .27 - .058 * k; bx, by = ax - .30 + .045 * k, ay - .30 - .010 * k; cx, cy = bx - .10 + .035 * k, by - (.44 - .05 * abs(k - 1.2)); f = min(_seg(x, y, ax + .1, ay, bx, by, .096, .086), _seg(x, y, bx, by, cx, cy, .086, .060))
        g = min(g, abs(f)) if d < 0 or f < .06 else g; d = min(d, f)
    return d * s, g * s
@njit(fastmath=True, cache=True)
def _draw(x, y, px):
    """centimetres from the middle of the print -> register"""
    # ---- the paper: worn at the corners, bare round the edge, white along the crease
    ex, ey = 7. - abs(x), 5. - abs(y); w = .05 * _n(y * 3.1 + 7, 1. if x > 0 else 2.) + .02 * _n(y * 11., 3.); w2 = .05 * _n(x * 2.7 + 3, 4. if y > 0 else 5.) + .02 * _n(x * 12., 6.)
    if ex < w or ey < w2: return -1
    k = (.42, .30, .55, .24)[(0 if x < 0 else 1) + (0 if y > 0 else 2)]; c = ex + ey
    if c < k + .10 * _n((x - y) * 6., 8.): return -1
    if c < k + .22 + .12 * _n((x - y) * 5., 9.): return 8
    q = abs(x + .012 * math.sin(y * 9.)); br = _n(y * 2.6, 11.) * .055 + .012
    if q < br * (1. if _n(y * 5.3 + 2., 12.) > .30 else .0) + .004 and px < .2: return 10
    if q < .05 + .05 * _n(y * 7., 13.) and _h(math.floor(y * 26.), math.floor(x * 40.)) > .55: return 9
    if ex < .42 or (ey < .40 + .02 * math.sin(x) if y > 0 else ey < 1.02 + .015 * math.sin(x * 1.3)): return 9 if _n(x * 2 + y * 3, 14.) * _n(y * 1.3 - x, 15.) < .62 else _cut((x + y) * 10., .35, px, 9, 8)
    y -= .42
    # ---- behind them: a pale sky that goes dark toward him
    t = _ss(-.2, -5.2, x) * _ss(4.4, -2.2, y) + .20 * _ss(.4, -5., x); p = y * 10. + .5 * math.sin(x * .8 + y)
    if x > 0: r = _cut(p, .34 + .5 * _ss(1.6, .0, x) * _ss(-3., .6, y), px, 1, 2)
    elif t > .5: r = _cut(p, (t - .5) * 2., px, 8, 9)
    else: r = _cut(p, t * 2., px, 2, 8)
    # ---- HIM
    hx, hy = 3.52, 2.36; X, Y = x - hx, y - hy; R = math.hypot(X, Y); mx = X
    if x > .06:
        if R > 1.98:
            a = math.atan2(Y, X) / 6.283185 * 44; f = abs(a - math.floor(a) - .5); L = 1.9 if int(math.floor(a)) % 2 == 0 else .95; wd = .27 * _c(1 - (R - 1.98) / L, 0., 1.)
            if f < wd: r = 10
        if abs(R - 1.80) < .045: r = 10
        if R < 1.60: r = 10
    # the coat, shoulder to hem
    s = _c((1.42 - y) / .55, 0., 1.); hw = .30 + 1.02 * math.sqrt(s) * (1. if s < 1 else 1.) + .075 * max(.87 - y, 0.) if y < 1.42 else 0.
    if y < 1.42 and abs(mx) < hw + .02 * math.sin(y * 5 + mx * 3):
        f = mx / hw; fo = .5 + .5 * math.sin(f * 8.2 + .5 * math.sin(y * .9)); r = _cut(y * 8. + 1.4 * math.sin(f * 8.2), .46 * fo * fo * _ss(1.2, -.6, y) + .30 * _ss(.86, 1., abs(f)), px, 0, 2)
        if _bx(mx, y - 1.36, .035 + .0 * y, .9, .01) < 0 and y < .9: r = 1
    d = _seg(x, y, hx + 1.02, .92, hx + 1.52, -.72, .36, .33); d = min(d, _seg(x, y, hx + 1.52, -.72, 5.72, .18, .33, .22))                                       # the arm that holds the staff
    if d < 0: r = _cut(y * 6. - x * 3., .42 * _ss(-.30, -.02, d), px, 0, 2)
    if abs(x - 5.86) < .062 and y < 4.0: r = 13
    if abs(y - 3.22) < .062 and abs(x - 5.86) < .56: r = 13
    d = _bx(x - 5.86, y - .36, .22, .28, .12)
    if d < 0: f = (y - .10) / .14; r = 9 if abs(f - math.floor(f) - .5) < .40 or f < 0 or f > 3.8 else 1
    d = _seg(x, y, hx - .98, .96, 1.86, .10, .40, .37); d2 = _seg(x, y, 1.86, .10, .52, .33, .37, .27); up = d2 < 0 and y > .33 + (.52 - x) * .17 or d < 0 and d2 > 0 and y > .96 + (x - 2.54) * 1.26; d = min(d, d2); ro = max(d, .44 - x)                 # the arm that reaches across
    if ro < 0: r = 0
    if ro < 0 and up: r = _cut((x * .97 + y * .24) * 9., _ss(-.24, -.03, d), px, 0, 8)
    if ro > 0 and d < 0.02 and x > .30 and x <= .44: r = 10                                                                                                        # a white cuff
    if _bx(X, y - 1.58, .30, .20, .05) < 0: r = 0
    if _bx(X, y - 1.52, .34, .10, .04) < 0: r = 9
    if _el(X, Y - .02, .47, .68) < 0: r = _cut(Y * 9. - X * X * 3, .55 * _ss(.10, .44, X), px, 0, 2)
    if _seg(abs(X), Y, .110, .085, .320, .105, .034, .030) < 0: r = 13                                                                                          # what he sees with (../../plate_pastor.py)
    b = _el(X, y - 2.86 + .10 * (X / 1.75) ** 2, 1.86, .23); c = _bx(X, y - 3.24, .66 - .05 * (y - 3.2), .42, .16)
    if min(b, c) < 0: r = 0
    if min(b, c) < 0 and b > -.06 and y < 2.80: r = _cut(X * 9., .5, px, 0, 2)
    if c < -.03 and abs(y - 3.06) < .05: r = 2
    # ---- THE ADULT
    ax = -2.42; X = x - ax; s = _c((.42 - y) / .70, 0., 1.); hw = .55 + 1.12 * math.sqrt(s) + .20 * max(-.28 - y, 0.); hw = min(hw, 2.62)
    if y < .42 and abs(X) < hw:
        f = X / hw; fold = math.sin(X * 3.1 + .35 * y) * .5 + .5; sh = _ss(.25, 1., f) * .62 + _ss(-.55, -1., f) * .25 + .30 * fold * _ss(.5, -4.5, y); r = _cut(y * 9. - 1.6 * f * f, 1 - sh, px, 2, 14)
        if abs(X - .10 - .02 * y) < .045 and y < -.15: r = 1                                                                                                       # where it buttons
        if y < -.4 and math.hypot(X + .14, (y + .95) - 1.15 * math.floor((y + .95) / 1.15 + .5)) < .11: r = 1
    d = _seg(x, y, ax - 1.28, -.32, ax - 1.62, -1.62, .47, .43); d = min(d, _seg(x, y, ax - 1.62, -1.62, ax - 1.44, -2.42, .43, .34)); ch = -5.02                                  # her sleeve, down to the child
    if d < 0: r = _cut((y * .92 + x * .30) * 9., 1 - .75 * _ss(-.30, -.02, d) * _ss(-.6, .5, x - ax + 1.55 + (y + 1) * .1), px, 2, 14)
    if 0 <= d < .055 and x > ax - 1.75 and y < -.35: r = 1
    d = _sm(_seg(x, y, ax - .72, .34, ax + .72, .34, .34, .34), _seg(x, y, ax - .50, .10, ax + .50, .10, .36, .36), .2)                                            # the scarf
    if d < 0: f = math.sin((y * 1.0 + .22 * math.sin(X * 1.7)) * 13.); r = _cut((y + .25 * math.sin(X * 1.7)) * 10., .52 + .45 * f - .30 * _ss(.3, 1.0, X), px, 2, 14)
    d = _el(X, y - 1.56, 1.02, 1.16)                                                                                                                             # the shell
    if d < .05: r = 1
    if d < 0:
        r = _cut(y * 9. - X * X * 1.2, 1 - 1.15 * _ss(.15, 1.0, X * .86 - (y - 1.56) * .32), px, 9, 10); r = 9 if X > .62 and r == 10 else r
        if X * .9 - (y - 1.56) * .3 > .62: r = _cut(y * 9. - X * X * 1.2, .62, px, 8, 9)
        q = _bx(X + .06, y - 1.52 + .05 * X * X, .74, .31, .24)
        if q < .07: r = 8
        if q < 0: r = 1
        if q < -.05: r = _cut(X * 9. + y * 5, .55 * _ss(.55, -.6, X), px, 1, 2)
        if q < -.06 and abs(y - 1.60 + .10 * (X + .06) ** 2) < .030 and -.62 < X < .10: r = 10
        if q < -.05 and _bx(X - .36, y - 1.44, .05, .10, .04) < 0: r = 3
        q = math.hypot(X + .05, y - .86)
        if q < .24: r = 8
        if q < .185: r = 1 if abs(abs(X + .05) - .10) < .032 or abs(X + .05) < .03 else 9
    # ---- THE CHILD
    X = x - ch; s = _c((-2.72 - y) / .50, 0., 1.); hw = .34 + .80 * math.sqrt(s) + .10 * max(-3.2 - y, 0.)
    if y < -2.62 and abs(X) < hw + .05: r = 1
    if y < -2.66 and abs(X) < hw: f = X / hw; r = _cut(y * 9. - 1.2 * f * f, .88 - .8 * _ss(.0, 1., f), px, 2, 8)
    if y < -3.0 and abs(X) < .035: r = 1
    d = _el(X, y + 2.06, .86, .86)                                                                                                                               # the respirator
    if d < 0:
        r = _cut(y * 9. + X * X, .45 * _ss(.4, -.8, X), px, 1, 2)
        q = math.hypot(abs(X) - .385, y + 1.99)
        if q < .345: r = 9
        if q < .275: r = 0 if y > -2.10 - .1 * X else 2
        if q < .215 and q > .150 and _c((y + 1.99) * .8 - (X - math.copysign(.385, X)) * .6, -1., 1.) > .135: r = 10
        if math.hypot(X, (y + 2.56) * 1.0) < .275: r = 14
        if math.hypot(X, y + 2.56) < .20 and (abs(X + .02 * (y + 2.56)) < .035 or abs(abs(X) - .115) < .03): r = 1
    q = math.hypot(abs(X) - .80, y + 2.42)                                                                                                                       # a tin on each cheek
    if q < .25: r = 1
    if q < .20: r = 8 if q > .12 else 2
    d = _el(X + .10, y + .86, 1.24, .96); d = max(d, -1.42 - y)                                                                                                 # the cap, far too big: it sags to one side
    d = min(d, _el(X + .52, y + .62, .92, .62)); d = max(d, -1.42 - y); q = _bx(X + .02, y + 1.42 + .05 * X * X, 1.20, .235, .16)
    if min(d, q) < .05: r = 1
    if d < 0: r = _cut((X + .12 * math.sin(y * 2)) * 9., .95 - .95 * _ss(-.2, 1.15, X * .8 - (y + .8) * .5), px, 2, 3); r = 9 if r == 3 and _el(X + .55, y + .55, .26, .16) < 0 and _cut(X * 10., .5, px, 0, 1) else r
    if q < 0: r = _cut(X * 9., .92 - .8 * _ss(.0, 1.1, X), px, 2, 8)
    if 0 <= q < .045 and y > -1.42: r = 1
    # ---- THE HANDS, last: his on her, hers on the child. One drawing, twice
    d, g = _hand(x + .74, y - .02, 1.16)
    if x > .34: d = 9.
    if d < .055: r = 1
    if d < 0: r = 9 if g > .022 else 1
    d, g = _hand(x + 4.06, y + 2.90, 1.0)
    if x > -3.55: d = 9.
    if d < .055: r = 1
    if d < 0: r = 9 if g > .020 else 1
    return r
@njit(fastmath=True, cache=True)
def ink(u, v): return _draw(u * 7., v * 5., 0.)
@njit(fastmath=True, cache=True)
def ink_px(u, v, px): return _draw(u * 7., v * 5., px)
@njit(fastmath=True, cache=True)
def back(u, v):
    r = _draw(u * 7., v * 5., 1.); x, y = u * 7., v * 5.
    if r < 0: return -1
    return 8 if abs(x) < .03 or _n(x * 1.7 + y, 21.) * _n(y * 1.9 - x * .4, 22.) > .42 else 9
@njit(parallel=True, fastmath=True)
def table(w):
    h = w * 5 // 7; T = np.zeros((h, w), np.int8); px = 14. / w
    for j in prange(h):
        for i in range(w): T[j, i] = _draw((i + .5) * px - 7., 5. - (j + .5) * 10. / h, px)
    return T
def picture(w, ss=3, bg=1):
    import burin
    T = table(w * ss)[:w * 5 // 7 * ss]; im = burin.LIN[np.where(T < 0, bg, T)]; return burin.down(im.astype(np.float32), ss)
if __name__ == '__main__':
    import cv2
    big = picture(1260); h, w = big.shape[:2]; col = np.zeros((h, 440, 3), np.uint8); f = big[:, :w // 2]; f = cv2.resize(f, (220, 314), interpolation=cv2.INTER_AREA); s = picture(200); col[10:10 + s.shape[0], 10:10 + s.shape[1]] = s; col[190:190 + 314, 10:230] = f; s = picture(100); col[540:540 + s.shape[0], 10:110] = s
    cv2.imwrite(sys.argv[1] if len(sys.argv) > 1 else 'out/shift/wip/print.png', np.hstack([big, col])[..., ::-1])
