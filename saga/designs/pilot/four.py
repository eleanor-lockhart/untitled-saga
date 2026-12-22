"""4. THE WELDER. A flip-down mask a size too big, worn like a visor; cargo lashings crossed over the chest; a bar to lean on. A knight nobody knighted."""
from body import *
MASK, FRAME, GLASS, KNOB, CAPE, TUNIC, STR1, STR2, STEEL_, APRON, APIN, GAUNT, BOOT, SOLE_, TROU, CHALK, GLINT = range(20, 37)
TT = loft([(.90, -.060, .0, .158, .130), (1.02, -.060, -.002, .166, .132), (1.17, -.056, -.010, .144, .114), (1.33, -.047, .002, .148, .112), (1.45, -.047, .012, .142, .100), (1.55, -.050, .024, .085, .078)])
AT = loft([(.20, .050, -.045, .275, .215), (.50, .036, -.055, .252, .218), (.80, -.020, -.022, .200, .166), (1.02, -.058, -.004, .176, .142), (1.17, -.056, -.010, .162, .138), (1.24, -.052, -.006, .166, .140)])
wr = (-.350, -.120, 1.150)
hf, hn = unit((.42, -.90, .06)), unit((.90, .42, 0)); POLE = V(*wr) + hf * .078 + hn * .032
P = bones(wr=wr, wl=(.225, -.055, .950), poler=(-.75, .7, -.5), polel=(.9, .5, 0), handr=dict(f=hf, n=hn, curl=(1.05, 1.25, .8), step=.03, thumb=(.35, .75, .75), tcurl=.6, g=.0150),
          handl=dict(f=(.0, -.15, -1), n=(-1, .1, 0), curl=(.35, .5, .35), thumb=(.35, .9, .25), g=.0150), look=(24, 4, 0))
lean = V(-.028, -.012, 1.); foot_, tip = POLE - lean * POLE[2], POLE + lean * (1.80 - POLE[2])
P[FREE:FREE + 6] = [*foot_, *tip]
@njit(fastmath=True)
def mask(X, Y, Z):
    ax = abs(X); u = (Z + .10) / 1.25; w = .80 - .30 * ss(-.2, -1.1, u) - .10 * ss(.55, 1.05, u); ky = 1.06 - .16 * u * u + .06 * ss(.2, -1., u)
    d = smax(ax * .60 + (Y - ky) * .80 - .10, ax - w, .16); d = smax(d, Y - ky + .015, .05); return smax(d, abs(Z + .10) - 1.28 + .16 * ax, .10)
@njit(fastmath=True)
def top(X, Y, Z):
    d = mask(X, Y, Z); d = max(max(d, -(d + .05)), -.02 - .22 * abs(Z) - Y + .06); m = MASK
    q = box(X, Y - 1.02, Z - .16, .40, .09, .195, .03); q = max(q, -box(X, Y - 1.12, Z - .16, .335, .09, .130, .015))
    if q < d: d = q; m = FRAME
    q = box(X, Y - 1.005, Z - .16, .35, .06, .14, .0)
    if q < d: d = q; m = GLASS
    ax = abs(X)
    q = cyl(Y - .16, Z - .28, ax - .80, .185, .07, .025); q = min(q, cyl(Y - .16, Z - .28, ax - .88, .075, .05, .01))
    if q < d: d = q; m = KNOB
    o = ell(X, Y + .14, Z - .22, .80, .92, .86); o = smin(o, cap(X, Y, Z, 0., -.2, -.5, 0., -.2, -1.7, .58, 1.02), .4) + .02 * math.sin(Z * 6 + X * 2); o = smax(o, Y - .42 - 1.2 * ss(-.9, -1.6, Z), .05)
    if o < d: d = o; m = CAPE
    return d, m
@njit(**J)
def strap(x, z, k):
    """how far across a lashing this is, and how far along: two of them, crossed"""
    s = 1. if k == 0 else -1.; c, q = .52, .854; u = (x + .050) * s; v = z - 1.300; return u * q - v * c, u * c + v * q
@njit(fastmath=True)
def scene(x, y, z, P):
    a = math.atan2(x + .05, -y); t = slices(x, y, z, TT, .003 * math.sin(z * 50 + 2 * math.sin(a * 2.))); d = t; m = TUNIC
    q = min(sleeve(x, y, z, P, SHR, ELR, WRR, .014), sleeve(x, y, z, P, SHL, ELL, WRL, .014)); d = smin(d, q, .03); t = d
    if z < 1.0:
        q = min(trouser(x, y, z, P, HIPR, KNR, ANR, .012), trouser(x, y, z, P, HIPL, KNL, ANL, .012))
        if q < d: d = q; m = TROU
    if z < 1.30:                                                                                                       # the apron: a skirt of hide, split where the leg comes through
        low = ss(1.05, .25, z); f = low * (.018 * math.sin(a * 4 + .6) + .008 * math.sin(a * 7 + 2.)); q = slices(x, y, z, AT, f); q = abs(q) - .005; q = max(q, .240 + .018 * math.sin(a * 2.) - z)
        gap = .10 * ss(.86, .20, z) + .004 if z < .86 else -1.; ed = x + .010 - .07 * ss(.9, .2, z)
        if y < 0: q = max(q, (gap - abs(ed)) * .9)
        q = max(q, y - .10 + .06 * low)
        if q < d: d = q; m = APRON
    if 1.19 < z < 1.62 and t < .06 and abs(x + .05) < .165 and y < .055:
        for k in range(2):
            u, v = strap(x, z, k); q = max(abs(t - .010 - .004 * k) - .004, abs(u) - .027)
            if q < d: d = q; m = STR1 if k == 0 else STR2
        u, v = strap(x, z, 0)
        if y < 0:
            q = box(u, t - .024, v + .055, .034, .012, .042, .004); q = max(q, -box(u, t - .040, v + .050, .020, .012, .026, .002)); q = min(q, cap(u, t, v, -.03, .030, -.05, .03, .030, -.05, .010, .010)); q = min(q, cap(u, t, v, -.034, .040, .02, .034, .040, .02, .009, .009))
            if q < d: d = q; m = STEEL_
    if .75 < z < 1.1:                                                                                                 # hooks, at the hip where the lashings end
        for k in range(2):
            hx, hy = (.118, -.115) if k == 0 else (-.215, -.095); X, Z = x - hx, z - .960; q = cap(X, y - hy, Z, 0., 0., .07, 0., 0., 0., .008, .008); r = math.hypot(X - .026, Z + .01)
            q = min(q, math.hypot(max(abs(r - .026), 0.), y - hy) - .009 if Z < -.01 or X < .02 else 1.)
            if q < d: d = q; m = STEEL_
    if z < .36:
        q, e = boots(x, y, z, P)
        if q < d: d = q; m = SOLE_ if e else BOOT
    q = min(fingers(x, y, z, P, HAL), fingers(x, y, z, P, HAR))
    for e, w in ((ELR, WRR), (ELL, WRL)):
        ex, ey, ez = P[e] * .72 + P[w] * .28, P[e + 1] * .72 + P[w + 1] * .28, P[e + 2] * .72 + P[w + 2] * .28; q = min(q, max(cap(x, y, z, P[w], P[w + 1], P[w + 2], ex, ey, ez, .043, .064), -cap(x, y, z, P[w], P[w + 1], P[w + 2], ex + (ex - P[w]) * .3, ey + (ey - P[w + 1]) * .3, ez + (ez - P[w + 2]) * .3, .030, .062)))
    if q < d: d = q; m = GAUNT
    q = cap(x, y, z, P[FREE], P[FREE + 1], P[FREE + 2] + .02, P[FREE + 3], P[FREE + 4], P[FREE + 5] - .09, .0125, .0125)                 # a lashing bar: a socket at the foot, a hook at the head
    q = min(q, cap(x, y, z, P[FREE], P[FREE + 1], .02, P[FREE] - .003, P[FREE + 1], .13, .021, .021)); tx = P[FREE + 3]; tz = P[FREE + 5]
    q = min(q, cap(x, y, z, tx, P[FREE + 4], tz - .10, tx, P[FREE + 4], tz + .02, .0125, .003)); q = min(q, cap(x, y, z, tx, P[FREE + 4], tz - .13, tx, P[FREE + 4], tz - .085, .020, .020))
    q = min(q, min(cap(x, y, z, tx, P[FREE + 4], tz - .10, tx - .074, P[FREE + 4], tz - .085, .0115, .0095), cap(x, y, z, tx - .074, P[FREE + 4], tz - .085, tx - .098, P[FREE + 4], tz - .155, .0095, .0025)))
    if q < d: d = q; m = STEEL_
    if z > 1.3:
        X, Y, Z = to_head(x, y, z, P); q = (ln(X, Y - .1, Z * .8 + .3) - 2.1) * SK
        if q > .05: d = min(d, q)
        else:
            q, mm = top(X, Y, Z); q *= SK
            if mm == CAPE:
                if q < d: m = CAPE
                d = smin(d, q, .04)
            elif q < d: d = q; m = mm
    return d * .75, m
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    if m in (MASK, FRAME, GLASS, KNOB, CAPE, GLINT):
        X, Y, Z = to_head(x, y, z, P)
        if m == KNOB: return math.hypot(Y - .16, Z - .28) * 60
        return (Z + .45 * abs(X)) * 34
    if m == STR1: return strap(x, z, 0)[1] * 150
    if m == STR2: return strap(x, z, 1)[1] * 150
    return z * 90 + .8 * math.sin(math.atan2(x + .05, -y) * 4)
TALLY = np.array([(-.185, 0, 4), (-.180, 1, 4), (-.185, 2, 3), (.066, 0, 4), (.078, 1, 2)], float)
@njit(fastmath=True)
def paint(x, y, z, nx, ny, nz, m, P):
    if m == APRON and y < -.05:
        for q in range(TALLY.shape[0]):
            x0, r, n = TALLY[q]; u = x - x0; v = z - (.690 - .105 * r)
            for k in range(int(n)):
                if abs(u - .019 * k - .004 * math.sin(k * 5. + q * 3) - v * .10 * math.sin(k * 3. + q)) < .0034 and abs(v - .004 * math.sin(k * 7. + q)) < .036: return CHALK
            if n > 3.5 and abs(v + (u - .028) * -.75) < .0044 and -.018 < u < .076: return CHALK
    if m == GLASS:
        X, Y, Z = to_head(x, y, z, P); f = X + Z * .55
        if -.26 < f < -.17 or -.13 < f < -.105: return GLINT
    return m
D = dict(scene=scene, phase=phase, paint=paint, P=P, back=SKY, tall=.62, hat=(-.03, 0, 1.64),
         ramps={MASK: STEEL, FRAME: ([0, 0, 1, 8, 10], [0, 1, 2, 14]), GLASS: ([0, 0], [0, 0]), GLINT: ([1, 9, 9], [1, 9, 9]), KNOB: STEEL, CAPE: CLOTH, TUNIC: DARK, STR1: WORK, STR2: ([0, 1, 8, 9, 10], [0, 1, 2, 14]), STEEL_: STEEL, APRON: ([0, 1, 2, 3, 3], [0, 0, 1, 2, 3, 14]), GAUNT: ([0, 1, 8, 9, None], [0, 1, 2, 14]), BOOT: DARK, SOLE_: STEEL, TROU: DARK, CHALK: ([9, 10, 10], [9, 10, 10])})
if __name__ == '__main__': cli(D, 4)
