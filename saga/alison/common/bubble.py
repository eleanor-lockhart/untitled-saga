"""Speech, drawn. A bubble of bone paper with a moving sketch and lines of writing that never come into focus; its shadow on the wall may be another drawing.

    im = bubble.lay(im, t, place, tail, sketch='wreck', born=1.6, gone=5.4)
im      a finished frame: RGB uint8 (H, W, 3); or linear float (H, W, 3), as burin.engrave gives it (at any supersampling); or registers, an integer array (H, W). The same kind comes back
t       seconds, the shot's own. The frame depends on t alone. The drawing moves on twos
place   (x, y, w, h): the middle and the size of the bubble, in fractions of W and of H (x, w of W; y, h of H, y down)
tail    (x, y): where the mouth is, in the same fractions. None: no tail
sketch  'wreck' (a ship with a laughing face, white hair and all, hits a rock), 'house', 'valve', 'hair' (M2: the navigator's hair and nobody in it), None: writing only. Or a function of yours: f(s) -> strokes (see below)
born, gone      it grows out of the mouth from `born` (0.4 s) and is drawn in the 0.9 s after (draw=.3: quicker); from `gone` it goes back into the mouth (0.25 s)
crack, breaks   cracks run through it from `crack`; at `breaks` (default crack + 1.2) it is in pieces, which drift apart. fall=0: nothing weighs anything (all of the film before `burn`); fall=1: they drop
write   how many lines of writing under the sketch (0..6).   haze 0..1: the sketch itself out of focus as well (D5: write=5, haze=1)
shadow  None, or dict(sketch='claw' | 'engine' | 'same', at=2.4, off=(.22, .12), size=1.1, mask=None, lit=3): the bubble's shadow, thrown `off` (the bubble hides what is right behind it: give the true drawing room to one side) (of W, of H) from it. From `at` it turns, in 0.7 s, from the shape of the
        bubble into the drawing named, all black, as with hands before a lamp. mask: a bool array (H, W), True where there is wall to take it (so that it stays BEHIND your people). lit: the register of the pool of
        light round it (the shadow needs a lit wall; None: your wall is lit already). stay=True: it stays when the bubble breaks (F10). before=True: only the shadow, no bubble (lay it first, then the person, then the bubble)
An own sketch: f(s), s seconds since it began, -> list of (points (N, 2), width, register, filled). x -1..1, y -.6 .. .6, up. Width 1 is a normal line. A shadow drawing: the filled ones are black, register 10 ones are cut out of it."""
import sys, math, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path[:0] = [str(ROOT / 'saga'), str(ROOT / 'saga/kit')]
import numpy as np, cv2, burin
from ease import sm, two
A_ = np.array
def arc(cx, cy, rx, ry, a, b, n=18): q = np.radians(np.linspace(a, b, n)); return np.stack([cx + rx * np.cos(q), cy + ry * np.sin(q)], 1)
def ring(cx, cy, rx, ry=None, n=36): return arc(cx, cy, rx, ry or rx, 0, 360, n)
def turn(p, a, at=(0, 0), to=None, k=1.): p = (np.asarray(p, float) - at) * k; c, s = math.cos(a), math.sin(a); return p @ A_([[c, s], [-s, c]]) + (at if to is None else to)
def cloud(cx, cy, rx, ry, n, puff, a=0, b=360, t=0., reg=10):
    """puffs with one line round the whole of them -> strokes"""
    q = [(math.radians(a + (b - a) * (i + .5) / n), puff * (1 + .25 * math.sin(i * 2.4 + t * 3))) for i in range(n)]; c = [ring(cx + rx * math.cos(o), cy + ry * math.sin(o), r, n=20) for o, r in q]
    m = ring(cx, cy, rx, ry); return [(k, 2.8, 0, 0) for k in c] + [(k, 1, reg, 1) for k in c] + [(m, 1, reg, 1)]
BOX = A_([(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)], float)

# ------------------------------------------------------------------ what is said
def wreck(s):
    hit = 1.55; u = s - hit; x = -.62 + .72 * min(s / hit, 1.) ** 1.6 if u < 0 else .10 - .30 * (1 - math.exp(-u * 3)) ; sq = math.exp(-max(u, 0) * 9) * .34 if u >= 0 else 0.
    a = .05 * math.sin(s * 5) + (0 if u < 0 else .55 * (1 - math.exp(-u * 2.4)) * 1.); y = .02 + (0 if u < 0 else .06 * math.sin(u * 5)); L = []
    P = lambda p: turn(np.asarray(p, float) * (1 - sq, 1 + sq), a, to=(x, y))
    rk = A_([(.40, -.60), (.33, -.30), (.42, -.12), (.36, .10), (.55, .22), (.62, .46), (.80, .34), (.90, .08), (1.0, -.05), (1.02, -.60)]); L += [(rk, 1.3, 8, 1), (rk, 1.3, 0, 0), (A_([(.55, .22), (.62, -.05), (.52, -.35)]), 1, 0, 0), (A_([(.80, .34), (.76, .0), (.86, -.3)]), 1, 0, 0)]
    hair = cloud(-.05, .06, .30, .25, 9, .115, 20, 205, s); fin = A_([(-.28, .10), (-.50, .22), (-.46, .0), (-.52, -.24), (-.28, -.14)])
    L += [(P(fin), 1.2, 14, 1), (P(fin), 1.2, 0, 0), *[(P(p), w, r, f) for p, w, r, f in hair]]
    hull = np.vstack([arc(-.05, 0, .30, .235, 90, 270), A_([(.12, -.23), (.36, -.03), (.12, .20)])]); L += [(P(hull), 1.4, 10, 1), (P(np.vstack([hull, hull[:1]])), 1.5, 0, 0)]
    op = .55 + .45 * abs(math.sin(s * 9)) if u > -.2 else .35; m = np.vstack([arc(-.03, -.03, .13, .14 * op + .02, 180, 360), [(-.16, -.03)]])
    if u < -.25: L += [(P(ring(-.10, .08, .028)), 1, 0, 1), (P(ring(.05, .08, .028)), 1, 0, 1)]
    else: L += [(P(arc(-.11, .06, .055, .06, 10, 170)), 1.3, 0, 0), (P(arc(.05, .06, .055, .06, 10, 170)), 1.3, 0, 0)]
    L += [(P(m), 1.2, 13, 1), (P(m), 1.2, 0, 0)]
    if u < 0: L += [(A_([(x - .60 - .1 * k, y + .13 * (k - 1)), (x - .85 - .1 * k, y + .13 * (k - 1))]), 1, 0, 0) for k in range(3)]
    else:
        g = min(u * 5, 1.)
        for k in range(7):
            q = math.radians(75 + 32 * k); L.append((A_([(.36 + math.cos(q) * .10 * g, .02 + math.sin(q) * .10 * g), (.36 + math.cos(q) * (.2 + .12 * (k % 2)) * g, .02 + math.sin(q) * (.2 + .12 * (k % 2)) * g)]), 1.4, 0, 0)) if u < .8 else None
        for k in range(4): q = 1.2 + .9 * k; r = .15 + .28 * (1 - math.exp(-u * 1.5)); L.append((turn(BOX * (.030, .022), u * (2 + k), to=(.33 + r * math.cos(q) * .7, .05 + r * math.sin(q))), 1, 0, 1))
    return [q for q in L if q]
def house(s):
    L = []; w = A_([(-.55, -.45), (-.55, .02), (.05, .02), (.05, -.45), (-.55, -.45)]); r = A_([(-.68, -.02), (-.25, .36), (.18, -.02), (-.68, -.02)]); ch = A_([(-.04, .19), (-.04, .40), (.08, .40), (.08, .07)])
    L += [(A_([(-1, -.45), (-.3, -.47), (.4, -.44), (1, -.46)]), 1.3, 0, 0), (ch, 1.3, 10, 1), (ch, 1.3, 0, 0), (w, 1.3, 10, 1), (w, 1.4, 0, 0), (r, 1.4, 14, 1), (r, 1.5, 0, 0), (A_([(-.20, -.45), (-.20, -.16), (-.04, -.16), (-.04, -.45)]), 1.3, 0, 1), (turn(BOX * (.08, .075), 0, to=(-.38, -.18)), 1.2, 15, 1), (turn(BOX * (.08, .075), 0, to=(-.38, -.18)), 1.2, 0, 0)]
    for k in range(3):
        q = (s * .45 + k / 3) % 1; L.append((arc(.05 + .32 * q + .05 * math.sin(s * 2 + k), .44 + .24 * q, .05 + .07 * q, .04 + .05 * q, 200 - 60 * q, 500 - 60 * q), 1.2, 0, 0))
    b = (.52, -.45); q = 1.05 + .55 * math.sin(s * 8.5); h = (b[0], b[1] + .50)
    L += [(ring(h[0], h[1], .075), 1.4, 10, 1), (ring(h[0], h[1], .075), 1.4, 0, 0), (A_([(b[0], b[1] + .42), (b[0], b[1] + .18)]), 2.2, 0, 0), (A_([(b[0] - .07, b[1]), (b[0], b[1] + .18), (b[0] + .07, b[1])]), 1.7, 0, 0), (A_([(b[0], b[1] + .37), (b[0] - .13, b[1] + .24)]), 1.6, 0, 0),
          (A_([(b[0], b[1] + .37), (b[0] + .12, b[1] + .42), (b[0] + .12 + .20 * math.cos(q), b[1] + .42 + .20 * math.sin(q))]), 1.7, 0, 0), (arc(h[0], h[1] - .005, .036, .032, 200, 340), 1, 0, 0)]
    return L
def valve(s):
    beat = 1 + .07 * max(math.sin(s * 6.5), 0) ** 3; q = np.linspace(0, 2 * math.pi, 40); H = np.stack([16 * np.sin(q) ** 3, 13 * np.cos(q) - 5 * np.cos(2 * q) - 2 * np.cos(3 * q) - np.cos(4 * q)], 1) / 17 * .36 * beat + (-.22, -.04)
    p1 = A_([(-1, -.12), (-.42, -.12), (-.42, .02), (-1, .02)]); p2 = A_([(-.02, -.12), (.24, -.12), (.24, .02), (-.02, .02)]) + 0.; L = [(p1, 1.2, 9, 1), (p1, 1.2, 0, 0), (p2, 1.2, 9, 1), (p2, 1.2, 0, 0), (H, 1.4, 13, 1), (H, 1.6, 0, 0)]
    L += [(arc(-.22, -.04, .13, .13, a, a + 80), 1.3, 0, 0) for a in (20 + 200 * s, 140 + 200 * s, 260 + 200 * s)]
    a = .5 * math.sin(s * 3.2) - .25; c = (.17, -.05); sp = A_([(-.10, .05), (-.10, .13), (.02, .15), (.10, .07), (.62, .05), (.68, .11), (.78, .10), (.80, .0), (.78, -.10), (.68, -.11), (.62, -.05), (.10, -.07), (.02, -.15), (-.10, -.13), (-.10, -.05), (.0, -.05), (.0, .05), (-.10, .05)]); sp = turn(sp * .82, a, to=c); L += [(sp, 1.3, 10, 1), (sp, 1.5, 0, 0)]
    return L
def hair(s):
    c = cloud(-.05, .06, .42, .33, 13, .15, 0, 360, s); L = c + [(ring(-.05, -.05, .17, .22), 1.3, 0, 1)]
    for k, (x, y) in enumerate(((-.48, .0), (-.36, .30), (.30, .28), (.42, -.02), (.02, .42))): L.append((turn(BOX * (.035, .055), .3 * math.sin(s * 2 + k), to=(x, y)), 1.2, 15 if k != 3 else 0, 1)); L.append((turn(BOX * (.035, .055), .3 * math.sin(s * 2 + k), to=(x, y)), 1, 0, 0))
    q = s * 1.7; x, y = .30 * math.cos(q) * 1.9 - .05, .16 * math.sin(q * 2) - .05; L += [(ring(x, y, .06), 1.4, 15, 1), (ring(x, y, .06), 1.4, 0, 0)] + [(A_([(x + .09 * math.cos(a), y + .09 * math.sin(a)), (x + .15 * math.cos(a), y + .15 * math.sin(a))]), 1.3, 0, 0) for a in np.arange(8) * math.pi / 4]
    return L
# ------------------------------------------------------------------ what is true. All black; register 10 is cut out of it again
def claw(s):
    c = sm(.5, 1.5, s); y = .05 * (1 - sm(.0, 1.2, s)); L = []; bx = turn(BOX * (.24, .19), 0, to=(0, -.40)); L += [(bx, 1, 0, 1)]
    for d in ((-.24, -.21), (.24, -.21)): L.append((A_([(d[0] * .85, -.24), (-d[0] * .85, -.56)]), 1.3, 10, 0))
    L.append((turn(BOX * (.205, .155), 0, to=(0, -.40)), 1.3, 10, 0)); L += [(A_([(-.06, .75), (.06, .75), (.07, .30 + y), (-.07, .30 + y)]), 1, 0, 1), (ring(0, .27 + y, .17, .13), 1, 0, 1)]
    for g in (-1, 1):
        o = (1 - c) * .55; a = A_([(.08, .33), (.30, .30), (.56, .10), (.60, -.18), (.44, -.44), (.21, -.55), (.40, -.36), (.45, -.17), (.40, .04), (.24, .15), (.06, .18)]); p = turn(a, o, at=(.10, .27)); L.append((p * (g, 1) + (0, y), 1, 0, 1))
    return L
def engine(s):
    L = []; b = A_([(-1.0, .34), (-.62, .34), (-.55, .20), (-.38, .20), (-.05, .52), (-.05, -.52), (-.38, -.20), (-.55, -.20), (-.62, -.34), (-1.0, -.34)]); L.append((b, 1, 0, 1)); L += [(A_([(-1 + .1 * k, .27), (-1 + .1 * k, -.27)]), 1.2, 10, 0) for k in range(1, 4)] + [(A_([(-.36, y), (-.09, y * 2.4)]), 1.1, 10, 0) for y in (-.14, -.05, .05, .14)]
    x = .34 + .42 * (1 - math.exp(-s * .5)); a = .5 + .55 * s; P = lambda p: turn(A_(p, float), a, to=(x, .06 + .04 * s)); L.append((P(ring(0, .17, .062)), 1, 0, 1)); L.append((P([(-.05, .11), (.05, .11), (.04, -.06), (-.04, -.06)]), 1, 0, 1))
    for q in ([(.03, .09), (.13, .15), (.20, .07)], [(-.03, .09), (-.15, .06), (-.19, .16)], [(.02, -.05), (.09, -.15), (.05, -.26)], [(-.02, -.05), (-.06, -.17), (-.15, -.23)]): L.append((P(q), 3.6, 0, 0))
    return L
def drug(s):
    """F11, what the navigator knows: somebody breathes from the thing with the red band, and somebody else, black, comes out of them; and a tag burns"""
    L = []; I = lambda p: np.asarray(p, float) + (-.70, .02); g = sm(.7, 1.9, s)
    body = I([(-.10, .46), (.10, .46), (.10, -.10), (.30, -.10), (.30, -.28), (-.10, -.28)]); L += [(body, 1.3, 9, 1), (np.vstack([body, body[:1]]), 1.5, 0, 0), (I([(-.13, .10), (.13, .10), (.13, -.02), (-.13, -.02)]), 1.2, 13, 1)]
    for k in range(3): x = (s * .9 + k / 3) % 1; L.append((arc(-.34 + .30 * x, -.19 + .20 * x, .03 + .04 * x, .03 + .03 * x, 0, 360), 1.1, 0, 0))
    def man(x, y, k, reg, line, jag):
        h = ring(x, y + .30 * k, .115 * k); b = np.array([(-.13, -.42), (-.17, .10), (-.06, .17), (.06, .17), (.17, .10), (.13, -.42)]) * k + (x, y); L.extend([(b, 1.3, reg, 1), (np.vstack([b, b[:1]]), 1.5, line, 0), (h, 1.3, reg, 1), (h, 1.5, line, 0)])
        for d in (-1, 1):
            a = np.array([(d * .15, .08), (d * .30, .12 + .14 * jag), (d * .40, .02 + .42 * jag)]) * k + (x, y); L.append((a, 2.6 if jag else 1.8, 0, 0))
            if jag > .4: L.extend([(np.array([a[2], a[2] + np.array([d * .07 * c, .12]) * k]), 1.6, 0, 0) for c in (-1, 0, 1)])
    man(.02, -.06, .92, 10, 0, 0.)
    L += [(arc(-.02, .235, .018, .018, 0, 360), 1, 0, 1), (arc(.06, .235, .018, .018, 0, 360), 1, 0, 1)]
    if g > .02:
        x = .02 + .58 * g; k = .92 + .28 * g; y = -.06 + .02 * g; man(x, y, k, 0, 0, g); L += [(ring(x + d * .045, y + .31 * k, .020), 1, 13, 1) for d in (-1, 1)]
    return L
SKETCH = dict(drug=drug, wreck=wreck, house=house, valve=valve, hair=hair, claw=claw, engine=engine)

# ------------------------------------------------------------------ paper
def _pen(shape, strokes, M, wd, seed=0, upto=1e9, black=None):
    """strokes onto a register map M (int8, -1 clear). upto: only so much of the drawing (0..1), as if somebody drew it. The pen's hand shakes a little"""
    rng = np.random.default_rng(seed); n = len(strokes)
    for k, (p, w, r, fill) in enumerate(strokes):
        q = np.clip(upto * (n + 3) - k, 0, 3) / 3
        if q <= 0: continue
        p = np.asarray(p, float)
        if not fill and len(p) > 1 and q < 1: p = p[:max(2, int(len(p) * q + .5))] if len(p) > 3 else np.vstack([p[0], p[0] + (p[-1] - p[0]) * q])
        if fill and q < 1: continue
        p = p + rng.normal(0, .0045, p.shape); I = np.round(shape(p) * 16).astype(np.int32)
        v = int(r) if black is None else (black if r != 10 else -1)
        if fill: cv2.fillPoly(M, [I], v, cv2.LINE_8, 4)
        else: cv2.polylines(M, [I], False, v, max(1, int(round(wd * w))), cv2.LINE_8, 4)
    return M
def _outline(cx, cy, a, b, tail, X, Y, s, seed):
    """signed distance, more or less, of the paper: a cushion with uneven edges, and a horn that runs to the mouth"""
    x, y = (X - cx) / a, (Y - cy) / b; r = (np.abs(x) ** 2.6 + np.abs(y) ** 2.6) ** (1 / 2.6); q = np.arctan2(y, x); wob = .020 * np.sin(q * 5 + seed + s * .8) + .014 * np.sin(q * 9 - s * 1.3 + seed * 2) + .008 * np.sin(q * 17 + seed); d = (r - 1 - wob) * min(a, b)
    if tail is not None:
        tx, ty = tail; ox, oy = tx - cx, ty - cy; L = math.hypot(ox / a, oy / b)
        if L > 1.02:
            sx, sy = cx + ox / L * .72, cy + oy / L * .72; ux, uy = tx - sx, ty - sy; l2 = ux * ux + uy * uy; t = np.clip(((X - sx) * ux + (Y - sy) * uy) / l2, 0, 1); bend = .10 * math.sqrt(l2) * np.sin(t * math.pi); n = math.sqrt(l2); px, py = X - sx - ux * t + uy / n * bend, Y - sy - uy * t - ux / n * bend
            e = np.hypot(px, py) - .20 * min(a, b) * (1 - t) ** 1.1; k = .10 * min(a, b); h = np.maximum(k - np.abs(d - e), 0) / k; d = np.minimum(d, e) - h * h * k * .25
    return d
RAMP = np.zeros((32, 8), np.int64); RAMP[0, :5] = [1, 8, 9, 10, 10]; NRR = np.full(32, 5, np.int64); OWNR = np.ones(32, np.int64)
def _script(n, x0, x1, y0, y1, s, seed, h, w):
    """the writing, a soft grey map 0..1: strokes that are like letters, and never are"""
    S = np.zeros((h, w), np.float32); rng = np.random.default_rng(seed + 77); dy = (y1 - y0) / max(n, 1); sz = min(dy * .42, (x1 - x0) * .05)
    for i in range(n):
        x = x0 + (x1 - x0) * .04 * rng.random(); y = y0 + dy * (i + .5); end = x1 - (x1 - x0) * (.05 + .30 * rng.random())
        while x < end:
            for k in range(rng.integers(2, 6)):
                if x > end: break
                p = np.cumsum(rng.normal(0, .55, (4, 2)), 0); p = p / (np.abs(p).max() + .01) * (sz * .55, sz * .8) + (x, y); cv2.polylines(S, [np.round(p * 16).astype(np.int32)], False, 1., max(1, int(sz * .26)), cv2.LINE_AA, 4); x += sz * 1.15
            x += sz * .95
    f = 1.0 + .45 * math.sin(s * 2.1 + seed); return cv2.GaussianBlur(S, (0, 0), max(sz * .34 * f, .6)) * (1.15 + .2 * f)
def _shards(h, w, at, n, seed):
    rng = np.random.default_rng(seed + 5); q = rng.random(n) * 2 * math.pi; r = rng.random(n) ** .6; C = np.stack([at[0] + np.cos(q) * r * w * .50, at[1] + np.sin(q) * r * h * .50], 1); Y, X = np.mgrid[:h, :w].astype(np.float32); wx = 6e-3 * w * np.sin(Y * 40 / h); D = np.stack([np.hypot(X + wx - c[0], (Y - c[1]) * 1.2) for c in C])
    I = D.argmin(0); D.partition(1, 0); return I, D[1] - D[0], C
def _state(t, born, gone):
    u = (t - born) / .40; g = 0. if u <= 0 else (1. if u >= 1 else 1 - (1 - u) ** 3 * math.cos(u * 4.2) * 1.0); return g * (1 - sm(gone, gone + .25, t)) if gone is not None else g
def paper(t, W, H, place, tail=None, sketch='wreck', born=0., gone=None, crack=None, breaks=None, fall=0., write=3, haze=0., seed=1, draw=.9):
    """the bubble alone -> (y0, x0, linear RGB, alpha 0..1, registers), a window of the frame; None when there is nothing"""
    s = two(t - born); g = _state(t, born, gone)
    if g <= .02: return None
    cx, cy, a, b = place[0] * W, place[1] * H, place[2] * W / 2, place[3] * H / 2; tp = None if tail is None else (tail[0] * W, tail[1] * H); breaks = crack + 1.2 if crack is not None and breaks is None else breaks
    if tp: cx, cy = tp[0] + (cx - tp[0]) * min(g, 1.), tp[1] + (cy - tp[1]) * min(g, 1.)
    a *= g; b *= g; xs, ys = [cx - a * 1.08, cx + a * 1.08], [cy - b * 1.1, cy + b * 1.1]
    if tp: xs.append(tp[0]); ys.append(tp[1])
    e = 3 + .004 * W; x0, x1, y0, y1 = int(min(xs) - e), int(max(xs) + e), int(min(ys) - e), int(max(ys) + e); w, h = x1 - x0, y1 - y0; Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float32) + .5; d = _outline(cx, cy, a, b, tp, X, Y, s, seed)
    lw = max(1.2, W * .0024); pitch = max(2.6, 6.6 * W / 1920); inn = -d / min(a, b); lit = ((X - cx) / a * .45 + (Y - cy) / b * .8)                              # the lamp is up and left of it
    T = .93 - .42 * np.clip(1 - inn / .22, 0, 1) ** 2 * np.clip(.55 + .7 * lit, 0, 1.3) - .10 * np.clip(lit, 0, 1); ph = (Y + .10 * (X - cx) * (Y - cy) / b * .35) / pitch
    has = sketch is not None; by = .30 if has and write else 1.; inner = lambda p: np.stack([cx - x0 + p[:, 0] * a * .86, cy - y0 - (b * .16 if has and write else 0.) - p[:, 1] * b * (1.32 if write else 1.45)], 1)
    if write:
        S = _script(write, cx - x0 - a * .66, cx - x0 + a * .66, cy - y0 + b * (.54 if has else -.62), cy - y0 + b * (.90 if has else .66), s, seed, h, w); T = T - 1.0 * np.clip(S, 0, 1) * sm(.35, 1.0, t - born)
    D = np.full((h, w), -1, np.int16)
    if has:
        f = SKETCH[sketch] if isinstance(sketch, str) else sketch; _pen(inner, f(max(s - .3, 0.)), D, lw * 1.15 * (a / W / .16) ** .5, int(s * 8) // 1, (t - born - .3 * min(draw / .9, 1)) / draw)
        if haze > 0: G = (D >= 0) * np.where(D == 0, 1., .35) * (D != 10); T = T - .8 * cv2.GaussianBlur(G.astype(np.float32), (0, 0), max(.02 * a * (1 + haze * 2), .6)); D[:] = -1
    I = np.zeros((h, w), np.int16); R = burin.engrave(I, np.clip(T, .02, .985).astype(np.float32), ph.astype(np.float32), np.full((h, w), -1, np.int8), RAMP, NRR, OWNR, pitch, .10, burin.LIN)
    k = D >= 0; R[k] = burin.LIN[D[k]]; al = np.clip(.5 - d, 0, 1); ed = np.clip(.5 + d + lw * 1.25, 0, 1)[..., None]; R = R * (1 - ed) + burin.LIN[0] * ed
    if crack is not None and t > crack:
        n = 15; q0 = (cx - x0 + a * .12, cy - y0 - b * .1); SI, ed, C = _shards(h, w, q0, n, seed); u = t - crack; rr = np.hypot((X - x0 - q0[0]) / a, (Y - y0 - q0[1]) / b); front = 1.9 * sm(0, breaks - crack, u) ** .7 if t < breaks else 9.; cw = lw * (1.0 + .9 * sm(0, breaks - crack, u)); k = (ed < cw * 2.2 * np.clip((front - rr) * 3, 0, 1)); R[k] = burin.LIN[0]
        if t > breaks:
            v = two(t - breaks); m = int(.30 * W); R2 = np.zeros((h + 2 * m, w + 2 * m, 3), np.float32); A2 = np.zeros((h + 2 * m, w + 2 * m), np.float32); rng = np.random.default_rng(seed + 9)
            for i in range(n):
                sp, wr = .55 + .9 * rng.random(), rng.normal(0, 1.1); dirx, diry = (C[i, 0] - q0[0]) / a, (C[i, 1] - q0[1]) / b; z = max(1 - v * (.25 + .2 * rng.random()), 0.) if fall < .5 else 1.; go = v * .16 * W * sp / (1 + .5 * v); mx, my = dirx * go, diry * go + fall * .9 * H * v * v
                if z <= .05: continue
                c, q = math.cos(wr * v) * z, math.sin(wr * v) * z; sq = abs(math.cos(v * (1 + rng.random() * 2))) * .6 + .4; Mx = A_([[c * sq, -q, 0], [q * sq, c, 0]], np.float32); Mx[:, 2] = (C[i, 0] + mx + m, C[i, 1] + my + m) - Mx[:, :2] @ C[i]
                pm = ((SI == i) & (al > .5)).astype(np.float32); pa = cv2.warpAffine(pm * al, Mx, (w + 2 * m, h + 2 * m)); pr = cv2.warpAffine(R * (pm * al)[..., None], Mx, (w + 2 * m, h + 2 * m)); R2 = R2 * (1 - pa[..., None]) + pr; A2 = A2 * (1 - pa) + pa
            return y0 - m, x0 - m, R2 / np.maximum(A2, 1e-4)[..., None], A2
    return y0, x0, R, al
def _sd(M): return cv2.distanceTransform((M == 0).astype(np.uint8), cv2.DIST_L2, 3) - cv2.distanceTransform((M != 0).astype(np.uint8), cv2.DIST_L2, 3)
def shade(t, W, H, place, tail=None, born=0., gone=None, seed=1, sketch='same', at=None, off=(.22, .12), size=1.1, mask=None, lit=3, stay=False, said=None, breaks=None, **_):
    """the shadow -> (black 0..1, pool 0..1), whole frames"""
    g = _state(t, born, None if stay else gone)
    if not stay and breaks is not None: g *= 1 - sm(breaks, breaks + .3, t)
    if g <= .02: return None
    s = two(t - born); q = 3 if W > 1400 else 2 if W > 700 else 1; w, h = W // q, H // q; cx, cy, a, b = (place[0] + off[0]) * w, (place[1] + off[1]) * h, place[2] * w / 2 * size * g, place[3] * h / 2 * size * g; Y, X = np.mgrid[:h, :w].astype(np.float32) + .5
    d = _outline(cx, cy, a, b, None, X, Y, s, seed); m = 0.
    if sketch != 'same' and at is not None: m = sm(at, at + .7, t)
    if m > 0:
        B = np.zeros((h, w), np.int16); f = SKETCH[sketch] if isinstance(sketch, str) else sketch; _pen(lambda p: np.stack([cx + p[:, 0] * a * 1.05, cy - p[:, 1] * b * 1.45], 1), f(two(max(t - at - .2, 0.))), B, max(1., w * .0042 * size), int(s * 8), black=1); B[B < 0] = 0; d = d * (1 - m) + _sd(B) * m
    k = np.clip(.5 - d * q, 0, 1); pool = np.clip(1.55 - np.hypot((X - cx) / (a * 1.25 + 1), (Y - cy) / (b * 1.55 + 1)), 0, 1)
    k = cv2.resize(k.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR); k = np.clip((k - .5) * q + .5, 0, 1); pool = cv2.resize(pool.astype(np.float32), (W, H))
    if mask is not None: k = k * mask; pool = pool * mask
    return k, pool
def lay(im, t, place, tail=None, sketch='wreck', born=0., gone=None, crack=None, breaks=None, fall=0., write=3, haze=0., shadow=None, seed=1, before=False, draw=.9):
    H, W = im.shape[:2]; kind = 'reg' if im.ndim == 2 else 'u8' if im.dtype == np.uint8 else 'lin'
    if t < born: return im
    if kind == 'reg': X = burin.LIN[im]
    elif kind == 'u8': v = im.astype(np.float32) / 255; X = np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4).astype(np.float32)
    else: X = im.astype(np.float32).copy()
    breaks = crack + 1.2 if crack is not None and breaks is None else breaks
    if shadow is not None:
        r = shade(t, W, H, place, tail, born, gone, seed, breaks=breaks, **shadow)
        if r is not None:
            k, pool = r; lit = shadow.get('lit', 3)
            if lit is not None:
                pt = max(2.6, 6.6 * W / 1920); yy = np.mgrid[:H, :W][0].astype(np.float32); ph = yy / pt * .5; ph = np.abs(ph - np.floor(ph) - .5) * 2; ln = np.clip((pool * 1.25 - ph) * pt + .5, 0, 1) * (pool > .02); X = np.maximum(X, ln[..., None] * burin.LIN[lit])
            X = X * (1 - k[..., None]) + burin.LIN[0] * k[..., None]
    r = None if before else paper(t, W, H, place, tail, sketch, born, gone, crack, breaks, fall, write, haze, seed, draw)
    if r is not None:
        y0, x0, R, al = r; h, w = al.shape; a, b, c, d = max(y0, 0), min(y0 + h, H), max(x0, 0), min(x0 + w, W)
        if b > a and d > c: q = al[a - y0:b - y0, c - x0:d - x0, None]; X[a:b, c:d] = X[a:b, c:d] * (1 - q) + R[a - y0:b - y0, c - x0:d - x0] * q
    if kind == 'lin': return X
    if kind == 'reg':
        ch = np.abs(X - burin.LIN[im]).max(2) > 1e-4; out = im.copy(); out[ch] = np.argmin(((X[ch][:, None] ** .45 - burin.LIN[None] ** .45) ** 2).sum(-1), 1); return out
    return burin.down(X, 1)
if __name__ == '__main__':                                                       # a sheet of the three: uv run python saga/alison/common/bubble.py out.png [W]
    import crimson, time; W = int(sys.argv[2]) if len(sys.argv) > 2 else 480; H = W * 9 // 16; rows = []
    base = np.zeros((H, W, 3), np.uint8); base[:] = (26, 28, 58); t0 = time.time(); n = 0
    for kw in (dict(sketch='wreck', born=.2, gone=4.2), dict(sketch='house', born=.2, shadow=dict(sketch='claw', at=1.6, off=(.36, .14))), dict(sketch='valve', born=.2, crack=2.4, breaks=3.4, shadow=dict(sketch='engine', at=2.6, off=(.32, .16), stay=True)), dict(sketch='hair', born=.2), ):
        r = []
        for t in (.35, 1.0, 1.8, 2.9, 3.7, 4.3): r.append(lay(base, t, (.33, .34, .42, .50), (.10, .92), **kw)); n += 1
        rows.append(np.hstack(r)); rows.append(np.pad(np.hstack([cv2.resize(x, (160, 90), interpolation=cv2.INTER_AREA) for x in r]), ((0, 6), (0, W * 6 - 960), (0, 0))) if W >= 160 else None)
    print('%.2f s a frame' % ((time.time() - t0) / n)); cv2.imwrite(sys.argv[1], np.vstack(rows)[..., ::-1])
