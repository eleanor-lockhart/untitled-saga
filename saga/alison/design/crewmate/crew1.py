"""Crewmate 1: she draws.   ... uv run python saga/alison/design/crewmate/crew1.py [--small]"""
from head import *
import time
CHEST, DRESS, INNER, SLEEVE, SLIN, SASH, STOCK, BACKP, RIMP, HAND_, CHOK, PEN, WALL, FRAME, SKYM, PIN, TIP = range(10, 27); NAILM = 27
C1 = math.cos(math.radians(-8)); S1 = math.sin(math.radians(-8))                                                  # she floats a little askew
def W(p): x, y, z = p; z -= 1.1; return np.array([x * C1 - z * S1, y, x * S1 + z * C1 + 1.1])                       # her frame -> the world
Q = face_pose(wide=.62, nose=.135, cheek=.25, lidl=.78, lidr=.70, gx=0, gz=1, lift=.55, tilt=-.06, smile=.95, full=1.25, age=1)
HY, HP, HR = math.radians(-14), math.radians(6), math.radians(9); HC = (-.01, -.07, 1.60); HS = .158
PLC, PLN = np.array([.10, -.40, 1.16]), (.16, .20, .010)                                                            # the plate she keeps to herself
PR = .20
HL = hold((.27, -.43, 1.055), (-1, 0, .48), (0, 1, 0), HN.blend(HN.FLAT, HN.RELAXED, .25), False, thick=1.15, forelen=.20, fore=(.20, .30, .035))
PINT = np.array([-.80, -.40, 1.475]); HRR = hold((-.60, -.36, 1.33), (-.70, -.15, .70), (-.35, .85, .2), HN.KEY, True, thick=1.15, forelen=.20, fore=(.16, .24, -.20))
PA = HN.where(HRR, 4, 'pad')
@njit(fastmath=True)
def scene(X, Y, Zz, P):
    # the room, which is not askew
    r = math.hypot(X - .30, Zz - 1.18); w = max(abs(Y - 1.7) - .1, 1.22 - r); d = w; m = WALL
    q = math.hypot(r - 1.24, Y - 1.58) - .075; 
    if q < d: d = q; m = FRAME
    q = math.hypot(r - 1.40, Y - 1.60) - .022
    if q < d: d = q; m = FRAME
    b = ln(X, (Y + .05) * .9, Zz - 1.1) - 1.12
    if b > .3: return min(d, b), m
    zz = Zz - 1.1; x = X * C1 + zz * S1; y = Y; z = -X * S1 + zz * C1 + 1.1
    # head
    hx, hy, hz = turn(x - HC[0], y - HC[1], z - HC[2], HY, HP, HR); hx /= HS; hy /= -HS; hz /= HS
    hb = ln(hx, hy + .2, hz - .3) - 1.9
    if hb > .5: 
        if hb * HS < d: d = hb * HS; m = HAIR
    else:
        e, k = face(hx, hy, hz, Q); e *= HS
        if e < d: d = e; m = k
        hh = ell(hx, hy + .48, hz - .62, 1.42, 1.22, 1.28); n = 0.
        if hh < .3: 
            u = math.atan2(hx, hy + .5) * 4.2; v = math.atan2(hz - .6, math.hypot(hx, hy + .5)) * 5.2; n = .16 * vn(u + 9, v + 4) + .09 * vn(u * 2.3, v * 2.3 + 7)
        hh = smax(hh - n + .08, hy - (.42 - .30 * abs(hx) ** 2 + .35 * (hz - .5)), .10); hh = max(hh, -.35 - hz + .2 * abs(hx) * 0)
        hh *= HS * .75
        if hh < d: d = hh; m = HAIR
        for i in range(2):                                                                                       # two pens kept in the hair
            s = 1. if i else -1.
            q = cap(hx, hy, hz, .55 * s, -.1, 1.2, 1.25 * s + .1, -.02, 2.02 + .22 * i, .035, .035) * HS
            if q < d: d = q; m = PEN
            q = (ln(hx - 1.25 * s - .1, hy + .02, hz - 2.02 - .22 * i) - .060) * HS
            if q < d: d = q; m = TIP
        for i in range(2):
            s = 1. if i else -1.; q = (math.hypot(math.hypot(hx - .80 * s, hz + .42) - .13, hy + .02) - .026) * HS
            if q < d: d = q; m = PIN
    # neck, shoulders, chest
    c = cap(x, y, z, 0., .0, 1.30, -.005, -.04, 1.46, .085, .072)
    c = smin(c, cap(abs(x), y, z, .06, .01, 1.345, .225, .01, 1.315, .075, .080), .06); c = smin(c, ell(x, y + .01, z - 1.20, .245, .165, .17), .09)
    c = smin(c, ell(abs(x) - .10, y + .13, z - 1.185, .118, .105, .105), .05)
    for s in (-1., 1.):
        ex, ey, ez = (-.44, -.12, 1.13) if s < 0 else (.47, -.13, 1.09)
        c = smin(c, cap(x, y, z, .235 * s, .01, 1.315, ex, ey, ez, .078, .06), .04)
    k = CHEST
    bod = c - .006; low = 1.235 + .035 * math.cos(x * 14)
    if bod < .1 and z < low and abs(x) < .27 - .0 * z: 
        if bod < c: c = bod; k = DRESS
    q = ell(x, y + .03, z - 1.02, .262, .215, .20); q = smin(q, max(bod, z - low), .05)
    if q < c: c = q; k = DRESS
    q = math.hypot(math.hypot(x + .003, y + .025) - .083, (z - 1.425) * .45) - .011
    if q < c: c = q; k = CHOK
    if c < d: d = c; m = k
    # sash and what hangs in it
    rr = math.hypot(x / 1.18, y + .025); q = max(abs(rr - .218) - .022, abs(z - .965 - .02 * math.sin(3 * x)) - .055)
    if q * .8 < d: d = q * .8; m = SASH
    # the skirt: a bell with nothing to pull it down
    h = (.98 - z) / .56; a = math.atan2(x, -(y + .02)); hh = clamp(h, 0., 1.)
    R = .19 + .47 * math.sin(hh * 2.05) ** .8 - .05 * hh ** 4 + (.052 * math.sin(a * 11 + .8 * math.sin(a * 2)) + .03 * math.sin(a * 4 + 1)) * hh ** 1.2
    zlow = .42 + .035 * math.sin(a * 11 + .8 * math.sin(a * 2) + 1.2) + .05 * math.sin(a * 2 + .5)
    rr = math.hypot(x, y + .02); q = smax(abs(rr - R) * .55 - .006, max(zlow - z, z - 1.0), .012); k = DRESS if rr > R else INNER
    if q * .8 < d: d = q * .8; m = k
    # stockinged feet
    for i in range(2):
        if i == 0: q = cap(x, y, z, .14, -.02, .62, -.07, -.10, .36, .072, .040); q = smin(q, cap(x, y, z, -.07, -.10, .355, -.145, -.25, .285, .040, .032), .03); q = smin(q, ell(x + .16, y + .28, z - .272, .042, .045, .026), .03)
        else: q = cap(x, y, z, -.10, .08, .62, .13, .02, .33, .072, .040); q = smin(q, cap(x, y, z, .13, .02, .325, .19, -.13, .245, .040, .032), .03); q = smin(q, ell(x - .20, y + .16, z - .232, .042, .045, .026), .03)
        if q < d: d = q; m = STOCK
    # sleeves: off the shoulder, wide at the wrist
    for i in range(2):
        if i == 0: ax, ay, az, bx, by, bz = -.33, -.05, 1.235, -.535, -.27, 1.235; mx, my, mz = -.44, -.12, 1.13; wx, wy, wz = -.60, -.36, 1.33
        else: ax, ay, az, bx, by, bz = .345, -.055, 1.215, .36, -.36, 1.07; mx, my, mz = .47, -.13, 1.09; wx, wy, wz = .27, -.43, 1.055
        q = cap(x, y, z, ax, ay, az, mx, my, mz, .088, .102); f = cap(x, y, z, mx, my, mz, bx, by, bz, .102, .150)
        ux, uy, uz = bx - mx, by - my, bz - mz; L = ln(ux, uy, uz); t = ((x - mx) * ux + (y - my) * uy + (z - mz) * uz) / L
        wv = .010 * math.sin(t * 60 + 5 * math.sin(x * 9 + z * 7)) ; q = smin(q + wv, f + wv, .05); inn = f + .012; cut = t - L * .96
        g = max(q, cut); q = max(g, -max(inn, -(t - L * .30))); k = SLIN if inn < .004 and t > L * .3 and -max(inn, -(t - L * .3)) > g - .001 else SLEEVE
        fo = cap(x, y, z, mx, my, mz, wx, wy, wz, .052, .030)
        if q * .8 < d: d = q * .8; m = k
        if fo < d: d = fo; m = CHEST
    e, k = hnd(x, y, z, HL)
    if e < d: d = e; m = HAND_ if k != 1 else NAILM
    e, k = hnd(x, y, z, HRR)
    if e < d: d = e; m = HAND_ if k != 1 else NAILM
    q = cap(x, y, z, PA[0] - .8 * (PINT[0] - PA[0]), PA[1] - .8 * (PINT[1] - PA[1]), PA[2] - .8 * (PINT[2] - PA[2]), PINT[0], PINT[1], PINT[2], .0075, .0055)
    if q < d: d = q; m = PEN
    q = ln(x - PINT[0], y - PINT[1], z - PINT[2]) - .013
    if q < d: d = q; m = TIP
    # the plate that is turned away: its back is painted out
    px, pz = x - PLC[0], z - PLC[2]; px, pz = px * math.cos(PR) + pz * math.sin(PR), -px * math.sin(PR) + pz * math.cos(PR)
    q = box(px, y - PLC[1], pz, PLN[0], PLN[2], PLN[1], .008)
    if q < d: d = q; m = BACKP if max(abs(px) - PLN[0], abs(pz) - PLN[1]) < -.013 else RIMP
    if m == BACKP:                                                                                               # brushed on in a hurry, and scratched since
        if abs(pz - .120 + .35 * px + .006 * math.sin(px * 60)) < .0016 and .02 < px < .13 or abs(pz - .105 + .30 * px) < .0010 and .05 < px < .12 or abs(pz - .133 + .42 * px) < .0008 and .06 < px < .10: m = RIMP
    return d, m
@njit(fastmath=True)
def phase(X, Y, Zz, nx, ny, nz, m, P):
    zz = Zz - 1.1; x = X * C1 + zz * S1; z = -X * S1 + zz * C1 + 1.1
    if m == WALL: return math.hypot(X - .30, Zz - 1.18) * 90
    if m == FRAME: return math.atan2(X - .3, Zz - 1.18) * 90
    if m in (SKIN, LID, LIP): return (z + .25 * (x + .01) ** 2 * 8 - .3 * x) * 150
    if m == HAIR: return math.hypot(x, z - 1.62) * 150 + 3 * math.sin(math.atan2(x, z - 1.6) * 13)
    if m in (DRESS, INNER): return (z + .12 * math.cos(math.atan2(x, -Y) * 2)) * 110
    if m == BACKP: return (x + z) * 90
    if m == SLEEVE: return (x * .8 + z * .5 - Y * .5) * 120
    return (z + .3 * x) * 130
R = {SKIN: [0, 1, 2, 2, 14, 15], LID: [0, 2, 14, 14], WHITE: [1, 9, 10, 10], IRIS: [0, 2, 14], PUPIL: [0, 0], BROW: [1, 8, 9], LIP: [0, 2, 3, 13], LINE: [0, 0], HAIR: [1, 2, 8, 9, 10, 10], GLINT: [10, 10], CHEST: [0, 1, 2, 2, 14, 15],
     DRESS: [0, 0, 1, 2, 3, 9], INNER: [0, 1, 1, 2], SLEEVE: [0, 0, 1, 2, 3, 9], SLIN: [0, 1, 2], SASH: [0, 1, 8, 9, 10], STOCK: [1, 8, 9, 10, 10], BACKP: [0, 0, 1, 2], RIMP: [2, 15, 15], HAND_: [0, 1, 2, 14, 14, 15], NAILM: [1, 9, 10], CHOK: [0, 0, 1, 8],
     PEN: [1, 8, 9, 10], TIP: [15, 15], WALL: [0, 0, 0, 1, 2], FRAME: [0, 1, 2, 3, 8, 9], SKYM: [0, 1, 2, 3, 9], PIN: [2, 9, 15]}
# ---------------------------------------------------------------- the sketches: lines in a square, -1..1
def arc(cx, cy, rx, ry, a, b, n=30): t = np.radians(np.linspace(a, b, n)); return np.c_[cx + rx * np.cos(t), cy + ry * np.sin(t)]
S = lambda *p: spline(p, 40)
L_ = lambda *p: np.array(p, float)
CUP = [arc(0, .15, .42, .12, 0, 360), S((-.42, .15), (-.36, -.35), (-.12, -.62), (.12, -.62), (.36, -.35), (.42, .15)), arc(.48, -.12, .20, .24, 110, -120), S((-.15, .4), (-.25, .58), (-.08, .72), (-.18, .92)), S((.12, .4), (.02, .58), (.2, .72), (.08, .92)), arc(0, -.68, .62, .10, 160, 380)]
TREE = [S((-.08, -.85), (-.05, -.3), (-.1, .0)), S((.12, -.85), (.06, -.3), (.12, .05)), S((-.07, -.2), (-.3, .1), (-.55, .25)), S((.08, -.15), (.3, .15), (.5, .2)), S((-.7, .1), (-.85, .4), (-.5, .62), (-.3, .88), (.05, .82), (.4, .9), (.55, .6), (.85, .4), (.68, .1), (.35, -.02), (0, .1), (-.35, -.02), (-.7, .1)), S((-.7, -.88), (-.1, -.84), (.75, -.9)), S((-.62, .42), (-.5, .52), (-.4, .46)), S((-.1, .72), (.05, .66), (.2, .74)), S((.42, .62), (.55, .5), (.62, .36)), S((-.2, .28), (-.05, .2), (.1, .27))]
PROF = [S((.1, .85), (-.25, .75), (-.36, .45), (-.36, .25), (-.52, -.02), (-.38, -.08), (-.42, -.2), (-.36, -.28), (-.4, -.36), (-.3, -.55), (-.05, -.55), (.05, -.9)), S((-.3, .22), (-.2, .26), (-.12, .2)), S((-.34, .36), (-.2, .4), (-.08, .34)), S((-.3, .74), (.1, .95), (.55, .7), (.62, .2), (.45, -.2), (.7, -.6), (.5, -.9)), S((-.1, .7), (.2, .6), (.25, .1), (.2, -.3), (.35, -.7)), S((.05, .8), (.42, .55), (.42, .1)), S((-.38, -.28), (-.28, -.26), (-.22, -.22))]
CHAIR = [L_((-.35, .85), (-.35, -.8)), L_((.25, .9), (.25, -.05)), L_((-.35, .8), (.25, .85)), L_((-.35, .45), (.25, .5)), L_((-.35, -.1), (.25, -.05), (.6, -.25), (0, -.33), (-.35, -.1)), L_((0, -.33), (0, -.95)), L_((.6, -.25), (.6, -.85)), L_((.25, -.2), (.25, -.62))]
HOUSE = [L_((-.6, -.6), (-.6, .1), (0, .6), (.6, .1), (.6, -.6), (-.6, -.6)), L_((-.12, -.6), (-.12, -.15), (.14, -.15), (.14, -.6)), L_((.3, -.1), (.3, .1), (.48, .1), (.48, -.1), (.3, -.1)), L_((.28, .38), (.28, .68), (.42, .68), (.42, .26)), S((.35, .74), (.45, .84), (.3, .92), (.45, .98)), S((-.95, -.62), (-.3, -.66), (.9, -.62)), arc(-.6, .7, .16, .16, 60, 300)]
RINGS = [arc(.03 * k, -.02 * k, .88 * .74 ** k, .84 * .74 ** k, 20 + 40 * k, 350 + 40 * k, 50) for k in range(6)]
HANDS = [S((-.35, -.85), (-.38, -.4), (-.45, .0), (-.42, .5), (-.32, .52), (-.26, .1)), S((-.26, .1), (-.22, .72), (-.1, .74), (-.06, .12)), S((-.06, .12), (.02, .78), (.14, .76), (.13, .12)), S((.13, .12), (.24, .6), (.35, .56), (.28, .02)), S((.28, .02), (.32, -.12), (.62, .12), (.68, .02), (.4, -.4), (.25, -.85)), S((-.2, -.2), (.0, -.3), (.18, -.2))]
UNFIN = [PROF[0], PROF[1], PROF[2], PROF[6], PROF[3][:14]]                                                        # and the line she is drawing now, which ends at the pen
MAN = [S((-.42, .3), (-.46, -.1), (-.3, -.5), (0, -.72), (.3, -.5), (.46, -.1), (.42, .3)), S((-.46, .25), (-.5, .7), (-.1, .92), (.35, .85), (.5, .55), (.44, .25)), S((-.42, .4), (-.1, .55), (.2, .42), (.42, .5)), arc(-.19, .12, .09, .05, 200, 340, 9), arc(.19, .12, .09, .05, 200, 340, 9), S((-.3, .27), (-.18, .32), (-.08, .27)), S((.3, .27), (.18, .32), (.08, .27)), S((.02, .12), (.07, -.1), (-.03, -.12)), S((-.16, -.3), (0, -.36), (.18, -.27)), S((-.4, -.15), (-.2, -.2), (0, -.17), (.2, -.2), (.4, -.15)), S((-.3, -.62), (-.75, -.85), (-.9, -.98)), S((.3, -.62), (.75, -.85), (.9, -.98))]
SILL = [arc(0, .05, .85, .85, 0, 360, 60), arc(0, .05, .74, .74, 10, 350, 60), arc(-.12, .16, .12, .13, 0, 360, 20), S((-.2, .04), (-.36, -.2), (-.4, -.58)), S((-.05, .04), (.02, -.2), (-.05, -.42), (.3, -.12), (.42, -.6)), S((-.1, -.08), (.12, -.2), (.28, -.14)), L_((.3, .5), (.36, .5)), L_((.33, .47), (.33, .53)), L_((-.45, .45), (-.4, .45)), L_((.52, .2), (.56, .2))]
#         centre                size   yaw  pitch roll  sketch  line
PLATES = [((-.93, -.42, 1.50), .33, 24, 0, 6, UNFIN, .020), ((-1.50, -.10, 1.90), .17, 30, 8, -12, CUP, .02), ((-1.36, -.75, .92), .25, 34, -8, 14, TREE, .02), ((-1.02, .75, .42), .17, 20, -14, -20, CHAIR, .02),
          ((.88, .15, 1.80), .25, -24, 8, 13, HOUSE, .02), ((1.36, -.55, 1.36), .27, -38, -4, -8, MAN, .02), ((1.02, -.10, .55), .20, -28, -16, 17, RINGS, .02), ((1.62, .5, 1.98), .15, -30, 14, -16, SILL, .02)]
def basis(yaw, pitch, roll):
    a, b, c = np.radians([yaw, pitch, roll]); u = np.array([math.cos(a), math.sin(a), 0]); n = np.array([-math.sin(a), math.cos(a), 0]); v = np.array([0, 0, 1.]) * math.cos(b) + n * math.sin(b); return u * math.cos(c) + v * math.sin(c), -u * math.sin(c) + v * math.cos(c)
def plates(img, Z, cam, only=None):
    h, w = Z.shape
    for c, s, ya, pi, ro, sk, lw in sorted(PLATES, key=lambda p: -np.linalg.norm(np.array(p[0]) - cam.eye)):
        c = np.array(c); u, v = basis(ya, pi, ro); at = lambda q: c + s * .86 * q[:, :1] * u + s * q[:, 1:] * v
        k = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float); q, d = project(cam, at(k), w, h); D = np.linalg.norm(c - cam.eye); vis = Z > D - .02
        F = lambda a, reg: over(img, np.where(vis, a.astype(np.float32) / 255, 0), reg)
        def poly(pts, wd, reg, closed=False):
            a = np.zeros((h, w), np.uint8); cv2.polylines(a, [np.round(pts * 16).astype(np.int32)], closed, 255, max(1, round(wd)), cv2.LINE_AA, 4); F(a, reg)
        a = np.zeros((h, w), np.uint8); cv2.fillConvexPoly(a, np.round(q * 16).astype(np.int32), 255, cv2.LINE_AA, 4)
        j, i = np.mgrid[:h, :w]; F(np.where(a > 0, 255 * ((i + j) % (h // 90) < h // 360), 0) if True else a, 1 if c[1] > .3 else 2)   # the glass is a few ruled lines
        px = w * cam.mm / 36 / D
        poly(q, .005 * px, 9, True)
        for e in ((-.8, .55), (-.55, .8)): pass
        g, _ = project(cam, at(np.array([(-.86, .52), (-.52, .88)])), w, h); poly(g, .006 * px, 10); g, _ = project(cam, at(np.array([(-.86, .36), (-.36, .88)])), w, h); poly(g, .004 * px, 10)
        G = [at(l * .74) for l in sk]; rng = np.random.default_rng(int(abs(c[0]) * 100))
        if sk is UNFIN: G.append(spline(np.array([G[-1][-1], G[-1][-1] * .55 + W(PINT) * .45 + [0, 0, .05], W(PINT)]), 30))
        for wide, reg in ((2.1, 14), (1., 15)):                                                                  # a hand drew these: a second try beside the first, thick where it was slow
            rng = np.random.default_rng(int(abs(c[0]) * 100))
            for l in G:
                for rep in range(2):
                    n = len(l); o = rng.normal(0, 1, (4, 3)) * s * (.012 if rep == 0 else .030); tt = np.linspace(0, 3, n); jit = np.stack([np.interp(tt, range(4), o[:, k]) for k in range(3)], 1)
                    if sk is UNFIN and l is G[-1]: jit *= np.linspace(1, 0, n)[:, None]
                    g, _ = project(cam, l + jit, w, h); cut = rng.integers(0, max(1, n // 5)) if rep else 0; g = g[cut: n - cut]; prs = .55 + .45 * np.sin(np.linspace(.35, 2.9, len(g))); base = (.0047 if rep == 0 else .0026) * px * wide
                    if rep and wide > 1.5: continue
                    a = np.zeros((h, w), np.uint8)
                    for q0, q1, pw in zip(g[:-1], g[1:], prs): cv2.line(a, tuple(int(v * 16) for v in q0), tuple(int(v * 16) for v in q1), 255, max(1, round(base * pw)), cv2.LINE_AA, 4)
                    F(a, reg)
def sky(cam, w, h):
    d = burin.rays(cam, w, h); x, z = d[..., 0] / d[..., 1] - .22, d[..., 2] / d[..., 1] - .03; r = np.hypot(x, z) + 1e-4; a = np.arctan2(z, x)
    lr = np.log(r) + .05 * np.sin(3 * a + 1) + .03 * np.sin(5 * a + 4 * np.log(r)); band = .5 + .5 * np.sin(lr * 9.) ; band2 = .5 + .5 * np.sin(lr * 23 + 2)
    t = np.clip((.10 + .62 * band ** 1.5 + .22 * band2) * np.clip((r - .025) / .22, 0, 1) * (.72 + .28 * np.sin(a - .6)), 0, .97); return t, lr * 60
def main(small):
    t0 = time.time(); wd = 960 if small else 1920; ss = 2; w, h = wd * ss, wd * 9 // 16 * ss; cam = Cam((.0, -6.4, 1.02), (0.03, 0, 1.09), mm=62); pitch = 5.5 * ss * wd / 1920
    lights = [light(0, (-.55, -.70, .62), .60, -1), light(0, (.85, .50, .30), .55, -1), light(1, tuple(W((-.80, -.52, 1.50))), .62, 15, .55), light(1, tuple(W((.10, -.36, 1.375))), 1.9, 15, .22), light(1, (1.15, -.5, 1.3), .35, 15, .5)]
    M, T, F, K, Z = burin.trace(scene, phase, w, h, cam.row(), np.zeros(1), np.array(lights, float), 12., .13, .5 / cam.mm * 36 / w)
    st, sf = sky(cam, w, h); s = M < 0; M = np.where(s, SKYM, M).astype(np.int16); T = np.where(s, st, T).astype(np.float32); F = np.where(s, sf, F).astype(np.float32); K = np.where(s, -1, K).astype(np.int8)
    img = burin.engrave(M, T, F, K, *tables(R, own=(WALL, FRAME, SKYM, WHITE, PUPIL, LINE, GLINT, LIP)), pitch, .10, burin.LIN)
    plates(img, Z, cam); save(img, ss, 'crew_1.png', small); print('%.0f s' % (time.time() - t0))
if __name__ == '__main__': main('--small' in sys.argv)
