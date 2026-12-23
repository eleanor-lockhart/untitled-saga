"""What Alison says of the inhaler, and what its shadow says (F5, F6). Drawings for saga/alison/common/bubble.py, and the shadow alone for a surface of your own.

    import crimson, old; old.use('alison/common'); import bubble, lie5
    im = bubble.lay(im, t, place, tail, sketch=lie5.lie, born=..., write=2)          # in the bubble: the dead navigator, that cloud of hair with its tags, breathes from the inhaler. She was ill; it was hers
    k = lie5.shadow(u, v, s)          # the shadow on anything: u, v arrays, -1..1 across and -.75 .. .75 up on the picture's plane; s: seconds since it began to tell. -> how black, 0..1
truth(s): the same as strokes, for bubble.py's shadow=dict(sketch=lie5.truth, ...). It lasts: 0 .. .5 somebody with that hair stands before a round hole, .5 .. 2 goes out through it backwards, arms and legs last; after that a small figure far out in the ring, turning. The ring never moves.
In F5 it begins at clock.cue('shadow_tells'); F6 begins it again at its own second 0 ("somebody falls out through a ring, again").
A palm, in F6: for every point X of the hand the lamp sees, u, v = where the line from the lamp to X goes through the plane of the picture. Or simply two axes on the palm: u = (X - middle) . across / half width."""
import numpy as np, math, cv2
from bubble import arc, ring, turn, cloud, BOX
from ease import sm
A_ = np.array
def _tags(c, rx, ry, t, reg=15, k=1.):
    L = []
    for i, a in enumerate((20, 58, 96, 132, 168, 205)):
        q = math.radians(a); p = turn(BOX * (.030 * k, .046 * k), .5 * math.sin(i * 2.1) + .15 * math.sin(t * 2 + i), to=(c[0] + rx * math.cos(q), c[1] + ry * math.sin(q))); L += [(p, 1, reg if i != 4 else 0, 1), (p, 1., 0, 0)]
    return L
def _soft(p, n=44):
    """a closed line through these points, without corners"""
    from scipy.interpolate import CubicSpline
    p = A_(p, float); p = np.vstack([p, p[:1]]); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) ** .6)]; return CubicSpline(t, p, bc_type='periodic')(np.linspace(0, t[-1], n))
def _tube(p, r0, r1):
    """a finger: round at its end, thinner toward it"""
    from scipy.interpolate import CubicSpline
    p = A_(p, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; z = CubicSpline(t, p)(np.linspace(0, t[-1], 14)); d = np.gradient(z, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); n = np.stack([-d[:, 1], d[:, 0]], 1) * np.linspace(r0, r1, 14)[:, None]; a = np.linspace(0, math.pi, 7)[1:-1, None]; e = z[-1] + n[-1] * np.cos(a) + d[-1] * r1 * np.sin(a); return np.vstack([z + n, e, (z - n)[::-1]])
THING = (.60, .125); LIPS = A_([.06, -.003])                         # where the inhaler stands in the bubble, and where her lips are
def _lung(e, side, x, y):
    """one half of the pair everybody knows; e: how full of air"""
    k = .86 + .20 * e; return A_([x, y]) + _soft([(.030, -.045), (.075, .035), (.120, -.015), (.165, -.130), (.172, -.245), (.110, -.225), (.050, -.215), (.032, -.130)], 30) * (side * k, k)
def lie(s):
    """in the bubble: she needed it to breathe. The dead navigator from the side, that cloud of hair with its tags, her eye shut, her lips apart, the white thing with the red band before them. A finger presses it (.8 s); small blue clouds go in at her mouth and down; her lungs, empty, fill with blue, once, her breast rises, and her sorry brow lets go"""
    shut = lambda p: np.vstack([p, p[:1]]); dn = sm(.72, .82, s) * (1 - sm(1.05, 1.25, s)); e = sm(1.15, 1.95, s) * (1 - .05 * (.5 - .5 * math.cos(max(s - 1.95, 0) * 1.7))); L = []; w = .085 * e; up = A_([.0, .035])
    def add(p, r, wd=1.8): L.extend([(p, 1.4, r, 1), (shut(p), wd, 0, 0)])
    # her breast
    add(up + _soft([(-.42, -.14), (-.55, -.27), (-.68, -.44), (-.70, -.70), (-.64, -1.1), (.02, -1.1), (.05 + .5 * w, -.72), (.12 + 1.7 * w, -.50), (.02 + .8 * w, -.33), (-.12, -.25), (-.15, -.14)]), 2)
    # hair, neck, face
    c = (-.38, .235); n = 11; B = [(c[0] + .32 * math.cos(2 * math.pi * i / n + .2), c[1] + .255 * math.sin(2 * math.pi * i / n + .2), .138 * (1 + .13 * math.sin(i * 2.4 + .3 * s))) for i in range(n)] + [(c[0], c[1], .31)]
    L += [(ring(x, y, r + .026, n=26), 1, 0, 1) for x, y, r in B] + [(ring(x, y, r, n=26), 1, 9, 1) for x, y, r in B] + [(arc(x, y, r * .55, r * .5, 200 + 25 * i, 300 + 25 * i), 1.2, 8, 0) for i, (x, y, r) in enumerate(B[:-1])]
    add(up + A_([(-.36, -.02), (-.13, -.02), (-.12, -.25), (-.38, -.27)]), 14); face = np.vstack([arc(-.20, .06, .23, .27, 78, 268), A_([(-.10, -.228), (.01, -.195), (.045, -.13), (.03, -.095), (.065, -.075), (-.005, -.038), (.07, -.005), (.035, .015), (.045, .03), (.105, .058), (.03, .15), (.02, .24), (-.05, .315)])]); add(up + face, 14)
    L.append((up + A_([(.062, -.073), (-.04, -.040), (.066, -.008)]), 1, 0, 1)); L += [(up + arc(-.055, .100, .062, .042, 185, 355), 2.1, 0, 0), (up + A_([(-.15, .195 + .02 * e), (-.06, .235 + .015 * e), (.012, .262 - .04 * e)]), 2.0, 0, 0)] + [(up + A_([(-.055 + .062 * math.cos(q), .100 + .042 * math.sin(q)), (-.055 + .10 * math.cos(q), .100 + .082 * math.sin(q))]), 1.4, 0, 0) for q in (-2.3, -1.55, -.8)]
    for i, q in enumerate((60, 98, 136, 176)): q = math.radians(q); add(turn(BOX * (.038, .058), .5 * math.sin(i * 2.1) + .12 * math.sin(s * 2 + i), to=(c[0] + .35 * math.cos(q), c[1] + .285 * math.sin(q))), 15 if i != 2 else 0, 1.4)
    # her lungs: empty, white-edged; then blue
    lx, ly = -.275 + .4 * w, -.355; add_ = [_lung(e, d, lx, ly) for d in (-1, 1)]; pipe = A_([(lx, -.20), (lx, ly - .02)]); L += [(pipe, 6., 10, 0)] + [(shut(p), 4., 10, 0) for p in add_] + [(p, 1, 1, 1) for p in add_] + [(pipe, 2.6, 1, 0)]
    if e > .02: L += [(p.mean(0) + (p - p.mean(0)) * e ** .5, 1, 11, 1) for p in add_] + [(pipe, 2.6, 11, 0)]
    small = lambda p: LIPS + (A_(p, float) - LIPS) * .88; L = [(small(p), wd, r, f) for p, wd, r, f in L]
    # her hand and the thing: white, one can, one band, one wide mouth
    x, y = THING; o = A_([x, y]); d = .035 * dn; add(A_([(.86, -.24), (1.06, -.12), (1.16, -1.), (.80, -1.)]), 2)
    H = [o + _soft([(.27, .10), (.36, .17), (.45, .10), (.47, -.10), (.45, -.32), (.33, -.34), (.27, -.22), (.23, -.06)]), o + _tube([(.38, .09), (.34, .27 - .4 * d), (.19, .385 - d), (.0, .352 - d)], .066, .046), o + _tube([(.40, -.22), (.27, -.325), (.13, -.345), (.0, -.322)], .070, .048)]; L += [(shut(p), 3.6, 0, 0) for p in H]
    add(o + _soft([(.12, .13), (.135, -.05), (.12, -.235), (-.06, -.265), (-.39, -.265), (-.415, -.155), (-.39, -.045), (-.17, -.05), (-.13, .02), (-.12, .13)]), 10, 2.); L.append((o + A_([(-.408, -.235), (-.412, -.155), (-.408, -.075)]), 4.2, 0, 0)); add(o + A_([(-.105, .11), (.105, .11), (.105, .30 - d), (-.105, .30 - d)]), 9); add(o + A_([(-.150, .045), (.150, .045), (.150, .125), (-.150, .125)]), 13)
    L += [(shut(p), 3.6, 0, 0) for p in H[1:]] + [(p, 1, 14, 1) for p in H]
    # what goes in
    P = np.vstack([[(.175, -.002)], small([(.02, -.002), (-.12, -.006), (-.225, -.07), (lx, -.20), (lx, ly - .03)])]); q = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; at = lambda u: A_([np.interp(u * q[-1], q, P[:, k]) for k in (0, 1)])
    U = [(s - .82) * 1.45 - .17 * k for k in range(3)] + ([v * (1 - math.exp(-(s - 1.75) * 3)) for v in (.06, .40, .70)] if s > 1.75 else [])
    for u in U:
        if 0 < u < .97: h = np.vstack([ring(*at(u - .045), .036, n=12), ring(*at(u + .045), .036, n=12)]).astype(np.float32); add(cv2.convexHull(h)[:, 0].astype(float), 11, 1.3)
    return L
HOLE = (-.40, .05, .33, .46)                                         # the ring: middle, half axes
def truth(s):
    """the shadow. Filled = black; register 10 is cut out again"""
    cx, cy, rx, ry = HOLE; L = [(ring(cx, cy, rx * 1.36, ry * 1.26, 60), 1, 0, 1), (ring(cx, cy, rx * 1.08, ry * 1.05, 60), 1, 10, 1)]
    for k in range(10): q = math.radians(36 * k + 8); L.append((ring(cx + rx * 1.22 * math.cos(q), cy + ry * 1.155 * math.sin(q), .020, n=10), 1, 10, 1))        # its bolts
    g = sm(.45, 1.9, s); far = max(s - 1.7, 0.); out = 1 - math.exp(-far * .55); k = (1 - .10 * g) * (1 - .62 * out); e = sm(1.55, 2.5, s); x = .46 + (cx + .02 - .46) * g ** 1.15 - .03 * out; y = -.02 + .10 * g - .02 * out; a = .10 - .55 * g + .45 * e + .22 * max(s - 2., 0); w = .06 * math.sin(s * 5) * g
    P = lambda p: turn(A_(p, float) * k, a, to=(x, y)); f = g                                                          # f 0: she stands; 1: folded at the hips, hands and feet still toward us
    m = lambda p, q, r=None: (A_(p, float) * (1 - f) + A_(q, float) * f) * (1 - (e if r is not None else 0)) + (A_(r, float) * e if r is not None else 0)      # r: far out, all four limbs spread, loose
    for p, q, r_, wd in (([(.02, -.10), (.05, -.36), (.03, -.62)], [(-.04, -.12), (.26, -.20), (.50, -.10 + w)], [(.05, -.12), (.17, -.38), (.35, -.60)], .058), ([(-.04, -.10), (-.08, -.36), (-.08, -.62)], [(-.05, -.14), (.20, -.33), (.45, -.36 - w)], [(-.05, -.12), (-.22, -.34), (-.30, -.62)], .058), ([(.06, .18), (.17, .02), (.20, -.14)], [(.05, .15), (.28, .17), (.50, .27 + w)], [(.08, .16), (.32, .20), (.52, .38)], .040), ([(-.06, .18), (-.17, .02), (-.19, -.14)], [(.03, .13), (.27, .04), (.52, .06 - w)], [(-.08, .16), (-.30, .27), (-.54, .24)], .040)):
        z = P(m(p, q, r_)); d = np.gradient(z, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); n = np.stack([-d[:, 1], d[:, 0]], 1) * wd * k * A_([1.1, .9, .6])[:, None]; L.append((np.vstack([z + n, (z - n)[::-1]]), 1, 0, 1)); L.append((ring(*z[-1], wd * k * .9, n=12), 1, 0, 1)); L.append((ring(*z[1], wd * k * .95, n=12), 1, 0, 1))
    L.append((P(m([(-.10, .22), (.10, .22), (.08, -.14), (-.08, -.14)], [(.02, .25), (.13, .10), (-.03, -.20), (-.15, -.10)], [(-.10, .22), (.10, .22), (.09, -.16), (-.09, -.16)])), 1, 0, 1)); h = m((0, .32), (.12, .29), (0, .32)); L.append((P(ring(h[0], h[1], .095, .11, 20)), 1, 0, 1))
    hc = m((-.01, .40), (.24, .42), (.02, .43)); n = 11
    for i in range(n): q = 2 * math.pi * i / n + .2 * math.sin(s + i); L.append((P(ring(hc[0] + .17 * math.cos(q) * (1 + .15 * f), hc[1] + .15 * math.sin(q), .085 * (1 + .22 * math.sin(i * 2.4)), n=16)), 1, 0, 1))
    L.append((P(ring(hc[0], hc[1], .20, .16)), 1, 0, 1))
    for i, q in enumerate((20, 75, 130, 175)): q = math.radians(q); L.append((P(turn(BOX * (.024, .036), i, to=(hc[0] + .31 * math.cos(q), hc[1] + .27 * math.sin(q)))), 1, 0, 1))
    return L
def image(f=truth, s=0., n=900):
    """the strokes as a map of black 0..1: n wide for x -1..1, y .75 at the top to -.75. In truth a thin light line is left round her where she crosses the ring, so that she is one shape"""
    I = lambda p: np.round(np.stack([(p[:, 0] + 1) * n / 2, (.75 - p[:, 1]) * n / 2], 1) * 16).astype(np.int32)
    def ink(L):
        M = np.zeros((int(n * .75), n), np.uint8)
        for p, w, r, fill in L:
            v = 0 if r == 10 else 255
            if fill: cv2.fillPoly(M, [I(np.asarray(p, float))], v, cv2.LINE_AA, 4)
            else: cv2.polylines(M, [I(np.asarray(p, float))], False, v, max(1, int(w * n * .008)), cv2.LINE_AA, 4)
        return M
    L = f(s)
    if f is not truth: return ink(L).astype(np.float32) / 255
    R, G = ink(L[:12]), ink(L[12:]); k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(n * .032) | 1,) * 2); return np.maximum(np.minimum(R, 255 - cv2.dilate(G, k)), G).astype(np.float32) / 255
def shadow(u, v, s, blur=0., f=truth):
    """how black (0..1) at places u, v of the picture's plane. blur: in picture widths (.004 is soft)"""
    B = image(f, s); n = B.shape[1]
    if blur > 0: B = cv2.GaussianBlur(B, (0, 0), blur * n)
    u, v = np.asarray(u, np.float32), np.asarray(v, np.float32); sh = u.shape; n_ = u.size; w = min(max(n_, 1), 4096); h = -(-n_ // w); a = np.full(h * w, 9., np.float32); b = a.copy(); a[:n_] = u.ravel(); b[:n_] = v.ravel()      # cv2.remap takes no list longer than 32767
    return cv2.remap(B, ((a + 1) * n / 2 - .5).reshape(h, w), ((.75 - b) * n / 2 - .5).reshape(h, w), cv2.INTER_LINEAR, borderValue=0.).ravel()[:n_].reshape(sh)
# ------------------------------------------------------------------ the third pass: who did it. Three strangers in a row took the falling figure for a threat of the captain's; nobody saw that it was the woman in the bubble, or that Alison had done it
SHOT = 1.10                                                          # when she fires, in the play's own seconds
RING_ = (-.62, .02, .225, .39)                                       # the round door of that engine room: middle, half axes
def _limb(L, z, wd):
    z = A_(z, float); d = np.gradient(z, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); n = np.stack([-d[:, 1], d[:, 0]], 1) * (np.asarray(wd, float) * A_([1.1, .9, .62]))[:, None]; L += [(np.vstack([z + n, (z - n)[::-1]]), 0), (ring(*z[-1], wd * .85, n=12), 0), (ring(*z[1], wd * .95, n=12), 0)]
def _she(at, k, s):
    """the one who does it: black, and her hair is red. She stands with her heels on the floor and has the gun at her hip; her hair is wherever it likes. She looks to the left"""
    P = lambda p: turn(A_(p, float) * k, 0., to=at); L = []; kick = math.exp(-max(s - SHOT, 0) * 7) * (s >= SHOT); w = lambda i, a=.022: a * math.sin(s * 1.9 + i * 1.7)
    _limb(L, P([(-.03, -.08), (-.17, -.35), (-.16, -.64)]), .070 * k); _limb(L, P([(.05, -.08), (.15, -.36), (.25, -.64)]), .070 * k); L += [(P([(-.10, -.61), (-.12, -.69), (-.31, -.69), (-.20, -.62)]), 0), (P([(.31, -.61), (.31, -.69), (.12, -.69), (.20, -.62)]), 0)]
    L.append((P(_soft([(-.11, .24), (.02, .27), (.15, .22), (.09, .02), (.13, -.12), (.02, -.17), (-.11, -.12), (-.06, .03)], 40)), 0))                                            # her
    g = A_([.05 * kick, .015 * kick]); G = A_([(-.47, -.125), (-.47, -.03), (-.19, -.025), (-.16, .025), (.12, .025), (.15, -.10), (.08, -.135), (.10, -.26), (-.01, -.26), (-.03, -.145), (-.19, -.145)]); gc = A_([-.10, -.07]); L += [(P(g + gc + (G - gc) * (1.10, 1.42)), 0), (P(g + G), 9), (P(g + A_([(-.40, -.095), (-.40, -.060), (.05, -.050), (.05, -.090)])), 12)]          # her gun as the porcelain man drew it: grey, with a blue slit
    _limb(L, P([(.11, .18), (.25 + .03 * kick, -.02), (.05 + .05 * kick, -.10)]), .050 * k)              # the arm that has it
    # the head, from the side; the collar; and all that hair, which streams away from it
    L.append((P(_soft([(-.10, .40), (-.135, .365), (-.105, .345), (-.11, .30), (-.03, .27), (.07, .30), (.10, .42), (.03, .51), (-.07, .49)], 40)), 0))
    H = A_([(-.115, .435), (-.13, .53), (-.05, .60), (-.02, .74 + w(0)), (.075, .625), (.17, .80 + w(1)), (.20, .625), (.37 + w(2), .71), (.30, .545), (.47 + w(3), .53), (.32, .43), (.455 + w(4), .32), (.28, .325), (.36 + w(5), .17), (.19, .245), (.13, .33), (.10, .40), (.045, .375), (.02, .455), (-.045, .405), (-.065, .47)])
    c = H.mean(0); L += [(P(c + (H - c) * 1.13), 0), (P(H), 13)]; L += [(P(A_([(.05, .53), a, (.09, .49)])), 0) for a in ((.13, .70 + w(1)), (.31 + w(2), .64), (.38 + w(3), .515), (.35 + w(4), .37))]
    L.append((P([(-.20, .33), (-.06, .20), (.08, .19), (.24, .32), (.13, .25), (.03, .235), (-.09, .27)]), 0)); return L
def _other(s, k=.80):
    """the woman of the bubble: black, and that cloud of hair is grey here too. She is hit, folds at the hips, and goes out backwards, hands and feet last; then she is small, and turns"""
    cx, cy, rx, ry = RING_; t = s - SHOT; g = sm(.06, .95, t); far = max(t - .85, 0.); out = 1 - math.exp(-far * .8); k = k * (1 - .10 * g) * (1 - .60 * out); e = sm(.9, 1.7, t); x = -.12 + (cx + .01 + .12) * g ** 1.15 - .02 * out; y = -.07 + .11 * g; a = .06 - .55 * g + .5 * e + .30 * max(t - 1.4, 0); w = .06 * math.sin(s * 5) * g; f = g; L = []
    P = lambda p: turn(A_(p, float) * k, a, to=(x, y)); m = lambda p, q, r=None: (A_(p, float) * (1 - f) + A_(q, float) * f) * (1 - (e if r is not None else 0)) + (A_(r, float) * e if r is not None else 0)
    for p, q, r_, wd in (([(.02, -.10), (.05, -.36), (.03, -.62)], [(-.04, -.12), (.26, -.20), (.50, -.10 + w)], [(.05, -.12), (.17, -.38), (.35, -.60)], .062), ([(-.04, -.10), (-.08, -.36), (-.08, -.62)], [(-.05, -.14), (.20, -.33), (.45, -.36 - w)], [(-.05, -.12), (-.22, -.34), (-.30, -.62)], .062), ([(.06, .18), (.17, .02), (.20, -.14)], [(.05, .15), (.28, .17), (.50, .27 + w)], [(.08, .16), (.32, .20), (.52, .38)], .044), ([(-.06, .18), (-.17, .02), (-.19, -.14)], [(.03, .13), (.27, .04), (.52, .06 - w)], [(-.08, .16), (-.30, .27), (-.54, .24)], .044)): _limb(L, P(m(p, q, r_)), wd * k)
    L.append((P(m([(-.10, .22), (.10, .22), (.08, -.14), (-.08, -.14)], [(.02, .25), (.13, .10), (-.03, -.20), (-.15, -.10)], [(-.10, .22), (.10, .22), (.09, -.16), (-.09, -.16)])), 0)); h = m((.02, .33), (.13, .30), (0, .33)); hc = m((-.03, .44), (.23, .44), (.0, .45)); n = 11; B = [(hc[0] + .20 * math.cos(q) * (1 + .12 * f), hc[1] + .165 * math.sin(q), .092 * (1 + .20 * math.sin(i * 2.4))) for i, q in ((i, 2 * math.pi * i / n + .2 * math.sin(s + i)) for i in range(n))] + [(hc[0], hc[1], .21)]
    L += [(P(ring(X, Y, r + .036, n=22)), 0) for X, Y, r in B] + [(P(ring(X, Y, r, n=22)), 9) for X, Y, r in B] + [(P(ring(h[0] + .055, h[1] - .01, .088, .112, 22)), 0)]
    for i, q in enumerate((25, 75, 125, 165)): q = math.radians(q); L.append((P(turn(BOX * (.034, .050), i, to=(hc[0] + .25 * math.cos(q), hc[1] + .21 * math.sin(q)))), 0))
    return L
def deed(s):
    """what the shadow of her bubble says: she stands there with the gun, and fires, and the woman goes out through the round door, and she stands there. -> [(outline, register)], back to front; register 10 is cut out again (the surface shows), 0 is shadow, 13 her hair, 9 the other's, 12 the shot"""
    cx, cy, rx, ry = RING_; L = [(ring(cx, cy, rx * 1.36, ry * 1.24, 60), 0), (ring(cx, cy, rx * 1.06, ry * 1.04, 60), 10)]
    for k in range(10): q = math.radians(36 * k + 8); L.append((ring(cx + rx * 1.21 * math.cos(q), cy + ry * 1.14 * math.sin(q), .017, n=10), 10))
    O = _other(s); at, k = A_([.585, -.05]), .82; halo = [(p, 'halo') for p, r in O if r == 0]; L += halo + O; t = s - SHOT
    if 0 <= t < .42:                                                # the shot: a line with a star at the muzzle, thinner and thinner
        a = at + A_([-.45, -.08]) * k; b = A_([-.13, -.03]); u = 1 - t / .42; h = .016 + .020 * u; st = [(a + A_([math.cos(q), math.sin(q)]) * (.17 if i % 2 == 0 else .055) * (.4 + .6 * u)) for i, q in enumerate(np.linspace(0, 2 * math.pi, 16, endpoint=False))]
        L += [(A_([a + (0, h * 1.9), b + (0, h * 1.9), b - (0, h * 1.9), a - (0, h * 1.9)]), 0), (a + (A_(st) - a) * 1.22, 0), (A_([a + (0, h), b + (0, h), b - (0, h), a - (0, h)]), 12), (A_(st), 12)]
    return L + _she(at, k, s)
def play(s, n=1300, mirror=False):
    """deed(s) as four maps 0..1, n wide for -1..1, .75 .. -.75 down: how much shadow (0), her red (13), the other's grey (9), the shot (12). mirror: seen from the other side"""
    h = int(n * .75); M = {r: np.zeros((h, n), np.float32) for r in (0, 13, 9, 12)}; I = lambda p: np.round(np.stack([((-p[:, 0] if mirror else p[:, 0]) + 1) * n / 2, (.75 - p[:, 1]) * n / 2], 1) * 16).astype(np.int32)
    for p, r in deed(s):
        a = np.zeros((h, n), np.uint8); cv2.fillPoly(a, [I(np.asarray(p, float))], 255, cv2.LINE_AA, 4)
        if r == 'halo': a = cv2.dilate(a, np.ones((int(n * .016) | 1,) * 2, np.uint8)); r = 10          # a thin light line round her where she crosses the ring
        a = a.astype(np.float32) / 255
        for q, m in M.items(): m *= 1 - a
        if r in M: M[r] += a
    return M
def at(M, u, v):
    """such maps at places u, v of the picture's plane"""
    u, v = np.asarray(u, np.float32), np.asarray(v, np.float32); n_ = u.size; w = min(max(n_, 1), 4096); h = -(-n_ // w); a = np.full(h * w, 9., np.float32); b = a.copy(); a[:n_] = u.ravel(); b[:n_] = v.ravel(); n = M[0].shape[1]
    return {r: cv2.remap(m, ((a + 1) * n / 2 - .5).reshape(h, w), ((.75 - b) * n / 2 - .5).reshape(h, w), cv2.INTER_LINEAR, borderValue=0.).ravel()[:n_].reshape(u.shape) for r, m in M.items()}
if __name__ == '__main__':
    pass
