"""2. THE GRAIN HAND. This planet ships grain; the dust burns lungs and holds. A cowl wound round and round, one fat canister, and two bare eyes."""
from body import *
COWL, INNER, RUBBER, CAN, GRILLE, VALVE, OR, BL, SHIRT, GLV, BOOT, SOLE_, BRASS, BROW, BAND = range(20, 35)
TT = loft([(.90, -.060, .0, .150, .125), (1.02, -.060, -.002, .160, .128), (1.17, -.056, -.010, .146, .114), (1.33, -.047, .002, .148, .112), (1.45, -.046, .012, .140, .100), (1.55, -.050, .024, .07, .070)])
CW = loft([(1.285, -.046, -.008, .262, .190), (1.36, -.046, -.004, .268, .196), (1.44, -.047, .004, .252, .186), (1.53, -.050, .012, .205, .165), (1.62, -.050, .010, .158, .150), (1.70, -.050, .010, .126, .126), (1.78, -.050, .010, .070, .080)])
wl = (.232, -.050, 1.000)
P = bones(wr=(-.222, -.045, 1.075), wl=wl, poler=(-1, .10, 0), polel=(.9, .6, 0), handr=dict(f=(.50, -.80, -.30), n=(.85, .5, .0), curl=(.25, .35, .2), step=.06, thumb=(.8, .5, .2), g=.0135),
          handl=dict(f=(.06, -.12, -1), n=(-1, .05, 0), curl=(1.05, 1.3, .8), step=.02, thumb=(.45, .8, .75), tcurl=.6, g=.0135), look=(24, 5, 0), free=(.206, -.062, .918))
@njit(**J)
def lap(w):
    """one turn of the wrapping over the next: a slope and a step"""
    f = w - math.floor(w); return f * ss(1., .66, f)
@njit(fastmath=True)
def top(X, Y, Z):
    d, m = head(X, Y, Z, .062, .0, .010)
    if m == SKIN:                                                                                                       # level brows
        ax = abs(X); q = cap(ax, Y, Z, .10, .775, .185, .30, .745, .235, .030, .040); q = smin(q, cap(ax, Y, Z, .30, .745, .235, .50, .57, .185, .040, .018), .02)
        if q < d: d = q; m = BROW
    ax = abs(X); r = ell(X, Y - .46, Z + .46, .50, .66, .56); r = smax(r, ax * .55 + (Y - 1.03) * .835, .03); r = smax(r, (Y - .98) * .80 + (Z + .28) * .60 - .04, .03); r = smax(r, (Y - .98) * .80 - (Z + .62) * .60, .05); r = max(r, -(Y - .18))
    if r < d: d = r; m = RUBBER
    u, v, w = X + .56, Y - .84, Z + .62                                                                                  # the canister, on their right cheek and nowhere else
    ax, ay, az = -.66, .70, -.27; h = u * ax + v * ay + w * az; rr = math.sqrt(max(u * u + v * v + w * w - h * h, 0.))
    body = math.hypot(max(rr - .40, 0.), max(abs(h) - .19, 0.)) + min(max(rr - .40, abs(h) - .19), 0.) - .035
    body += .012 * (1 if abs(abs(h) - .06) < .022 else 0)
    if h > .10: body = max(body, -max(rr - .335, .155 - h))
    if body < d: d = body; m = CAN
    g = max(rr - .34, abs(h - .13) - .02) + .012 * math.sin(rr * 80)
    if g < d: d = g; m = GRILLE
    k = cap(u, v, w, .05, -.05, .02, .24, -.22, .08, .24, .20)
    if k < d: d = k; m = RUBBER
    return d, m
@njit(fastmath=True)
def cowl(x, y, z, X, Y, Z):
    a = math.atan2(x + .05, -y); w = z * 4.6 + .75 * math.sin(a + .7) + a * .16 + .28
    s = slices(x, y, z, CW, .040 * lap(w)); wh = Z * .55 + .42 * X - .15 * Y; o = ell(X, Y + .24, Z - .25, .98, 1.08, 1.00) - .17 * lap(wh + .62)
    o = smin(o * SK, s, .045); inn = ell(X, Y - .95, Z - .08, .66, .92, .42); inn = smin(inn, ell(X, Y - 1.05, Z + .55, .56, .85, .58), .12); d = smax(o, -inn * SK, .014); d = smax(d, -(ln(X + .70, Y - .98, Z + .67) - .60) * SK, .012)
    return d, (INNER if inn < .03 else COWL)
@njit(fastmath=True)
def scene(x, y, z, P):
    d = slices(x, y, z, TT, 0.); d = smax(d, .0, .01) if d > 1 else d; m = OR
    if z < 1.10: d = smin(d, min(trouser(x, y, z, P, HIPR, KNR, ANR, .026), trouser(x, y, z, P, HIPL, KNL, ANL, .026)), .035)
    if y < 0 and 1.0 < z < 1.42: d = smin(d, slices(x, y, z, TT, .013) + .0, .004) if abs(x + .05) < .115 else d
    q = min(sleeve(x, y, z, P, SHR, ELR, WRR, .014), sleeve(x, y, z, P, SHL, ELL, WRL, .014))
    q = max(q, z - 1.37)
    if q < d: d = q; m = SHIRT
    if z < .36:
        q, s = boots(x, y, z, P)
        if q < d: d = q; m = SOLE_ if s else BOOT
    q = min(fingers(x, y, z, P, HAL), fingers(x, y, z, P, HAR))
    q = min(q, min(cap(x, y, z, P[WRL], P[WRL + 1], P[WRL + 2], P[WRL] * .9 + P[ELL] * .1, P[WRL + 1] * .9 + P[ELL + 1] * .1, P[WRL + 2] * .9 + P[ELL + 2] * .1, .033, .036), cap(x, y, z, P[WRR], P[WRR + 1], P[WRR + 2], P[WRR] * .9 + P[ELR] * .1, P[WRR + 1] * .9 + P[ELR + 1] * .1, P[WRR + 2] * .9 + P[ELR + 2] * .1, .033, .036)))
    if q < d: d = q; m = GLV
    if z < 1.05 and x > .0:                                                                                             # a grain scoop: a handle along the fist, a trough of bent tin ahead of it
        sx, sy, sz = x - P[FREE], y - P[FREE + 1], z - P[FREE + 2]; c, n = .93, -.37; sy, sz = sy * c - sz * n, sy * n + sz * c
        q = cap(sx, sy, sz, 0., .055, 0., 0., -.075, 0., .013, .013); r = math.hypot(sx, sz + .0)
        t = clamp((-sy - .07) / .22, 0., 1.); q2 = max(max(abs(r - .068 - .012 * t) - .0035, max(-.075 - sy, sy + .0) if False else max(sy + .075, -.300 - sy)), sz - .02 + .05 * t); q2 = min(q2, max(r - .070, abs(sy + .077) - .004) if sz < .02 else 1.)
        q = min(q, q2)
        if q < d: d = q; m = BRASS
    X, Y, Z = to_head(x, y, z, P)
    if z > 1.18:
        q = ln(x + .05, y, (z - 1.58) * .8) - .36
        if q > .05: d = min(d, q)
        else:
            q, mm = cowl(x, y, z, X, Y, Z); q = max(q, 1.300 + .018 * math.sin(math.atan2(x + .05, -y) * 3. + 1.) - z)
            if q < d: d = q; m = mm
            if ln(X, Y - .3, Z) < 1.7:
                q, mm = top(X, Y, Z); q *= SK
                if q < d: d = q; m = mm
    return d * .78, m
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    if m in (SKIN, LID, WHITE, BROW, RUBBER, VALVE, CAN, GRILLE):
        X, Y, Z = to_head(x, y, z, P)
        if m == GRILLE or m == CAN:
            u, v, w = X + .56, Y - .84, Z + .62; h = -.66 * u + .70 * v - .27 * w; return math.sqrt(max(u * u + v * v + w * w - h * h, 0.)) * 60 + h * 40
        return (Z - .42 * Y + .1 * abs(X)) * 34
    if m == COWL or m == INNER: a = math.atan2(x + .05, -y); return (z * 4.6 + .75 * math.sin(a + .7) + a * .16) * 20
    return z * 90 + .8 * math.sin(math.atan2(x + .05, -y) * 4)
@njit(fastmath=True)
def paint(x, y, z, nx, ny, nz, m, P):
    if m == COWL:                                                                                                     # the strap that holds the respirator goes round outside all of it
        X, Y, Z = to_head(x, y, z, P)
        if z > 1.62 and abs(Z + .30 - .62 * (.55 - Y))  < .065 and abs(X) > .3: return BAND
    if m == OR and x > -.055 + .42 * max(z - .93, 0.): return BL
    return m
EYES = ([14, 9, 10], [14, 9, 10])
D = dict(scene=scene, phase=phase, paint=paint, P=P, back=SKY, least={WHITE: .8}, 
         ramps={SKIN: ([0, 2, 3, 14, None], [0, 2, 3, 14, 14]), LID: ([0, 2, 3, 14, None], [0, 2, 3, 14, 14]), WHITE: EYES, IRIS: ([0, 0], [0, 0]), PUPIL: ([0, 0], [0, 0]), BROW: ([0, 0, 1], [0, 0, 1]),
                COWL: PALE, INNER: ([0, 1, 8, 9], [0, 1, 2, 14]), RUBBER: ([0, 1, 2, 8, 9], [0, 1, 2, 14]), VALVE: ([0, 1, 8, 9, 10], [0, 1, 2, 14]), CAN: ([0, 1, 8, 9, 10], [0, 1, 2, 14]), GRILLE: ([0, 1, 8, 9, 10], [0, 1, 2, 14]),
                OR: ([0, 2, 14, 14, None], [0, 2, 14, 14]), BAND: WORK, BRASS: STEEL, BL: ([0, 0, 1, 2, 8], [0, 0, 1, 2, 14]), SHIRT: ([0, 1, 2, 8, None], [0, 1, 2, 14]), GLV: ([0, 1, 8, 9], [0, 1, 2, 14]), BOOT: ([0, 0, 1, 8, 9], [0, 1, 2, 14]), SOLE_: ([0, 1, 8, 9, 10], [0, 1, 2, 14])})
if __name__ == '__main__': cli(D, 2)
