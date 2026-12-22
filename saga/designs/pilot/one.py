"""1. THE LAMP-TALKER. No air to carry a voice, so the yard talks in light: a blank plate, and a shuttered lamp where the mouth would be."""
from body import *
COAT, FACE, MASK, BODY_, SLAT, LIT, HOOD, INNER, GLV, BOOT, SOLE_, CABLE, TROU, KEY, SEAM = range(20, 35)
CT = loft([(.27, .060, -.030, .258, .212), (.50, .035, -.030, .225, .190), (.75, -.010, -.018, .196, .160), (.98, -.052, -.004, .164, .128), (1.16, -.054, -.006, .142, .112), (1.32, -.047, .004, .148, .112), (1.43, -.047, .012, .148, .102), (1.52, -.048, .022, .118, .086), (1.60, -.050, .028, .080, .076), (1.68, -.050, .02, .045, .05)])
BOX = V(.098, -.168, 1.030)
P = bones(wr=(-.285, -.090, .955), wl=(.215, -.150, 1.135), poler=(-.9, .7, 0), polel=(1., .55, -.1), handr=dict(f=(.10, -.32, -.95), n=(.95, .25, 0), curl=(.30, .45, .30), step=.10, g=.0145),
          handl=dict(f=(-.80, -.30, -.42), n=(-.35, -.05, -.9), curl=(.10, .45, .35), step=-.05, thumb=(.75, .6, .3), g=.0145), look=(24, 7, 0), free=BOX)
@njit(**J)
def edge(z):
    """the front edge of the coat: from their right collarbone across to the left hip, and down"""
    return -.170 + .215 * ss(1.56, 1.00, z) + .02 * ss(.98, .28, z)
@njit(fastmath=True)
def coat(x, y, z, P):
    T = CT; a = math.atan2(x - .0, -(y - .0)); low = ss(1.02, .30, z)
    f = low * (.016 * math.sin(a * 5 + 1.0 + 1.2 * low) + .008 * math.sin(a * 9 + 2.)) + .004 * math.sin(z * 38 + a * 2.) * ss(1.30, 1.16, z) * ss(1.02, 1.14, z)
    ed = edge(z); front = y < .02; lap = .007 * ss(.004, -.004, x - ed) if front else 0.
    d = slices(x, y, z, T, f + lap); m = COAT
    if front and ed - .058 < x < ed + .003: m = FACE
    if z < 1.0:
        sh = abs(d + .006) - .006; k = ss(1.0, .9, z)
        if front: gap = max(ed - x, x - (ed + .235 * ss(.99, .30, z))); sh = max(sh, -gap * .8)                 # it opens over the leg that is not working
        d = max(d, min(sh, .0) if k < .01 else sh)
    d = max(d, .290 + .012 * math.sin(a * 2 + 1.) - z)
    return d, m
@njit(fastmath=True)
def top(X, Y, Z):
    """hood, plate and lamp, in skull units"""
    o = ell(X, Y + .14, Z - .12, .90, 1.0, 1.10); o = smin(o, cap(X, Y, Z, 0., -.12, .60, 0., -.72, 1.86, .66, .03), .45); o = smin(o, cap(X, Y, Z, 0., -.25, -.80, 0., -.20, -1.5, .70, .95), .40)
    o += .018 * math.sin(Z * 5 + 3 * abs(X)) * ss(.3, -.6, Y)
    inn = ell(X, Y - .30, Z + .02, .73, 1.15, 1.10); cutp = Y - (.66 + .16 * Z - .25 * X * X)
    h = smax(smax(o, -inn, .05), cutp, .07); d = h; m = INNER if inn < .02 else HOOD
    w = 1 + .13 * clamp(Z, -1., 1.); q = ell(X / w, Y - .10, Z + .02, .60, .76, 1.0)                                  # the plate
    q = smin(q, cap(X, Y, Z, 0., .80, .25, 0., .84, -.30, .05, .06), .20)                                              # one soft keel, so that light can turn on it
    q = max(q, -(Y - .12))
    lx, ly, lz = X, Y - .82, Z + .47; fr = box(lx, ly, lz, .335, .15, .235, .05); well = box(lx, ly - .12, lz, .275, .16, .180, .02)
    if q < d: d = q; m = MASK
    s = max(abs(q + .03) - .055, abs(Y - .14) - .035)
    if s < d: d = s; m = SEAM
    if fr < d + .1:
        d = max(d, -well); fr = max(fr, -well)
        if fr < d: d = fr; m = BODY_
        q = box(lx, ly - .0, lz, .27, .02, .18, .0)
        if q < d: d = q; m = LIT
        for k in range(5):
            if k == 2: continue
            c = .144 - .072 * k; a = 1.10 if k != 2 else -.35; u, v = ly - .095, lz - c; cs, sn = math.cos(a), math.sin(a)
            q = box(lx, u * cs - v * sn, u * sn + v * cs, .27, .043 , .009, .004)
            if q < d: d = q; m = SLAT
    for sg in (-1, 1):
        q = cyl(Y - .22, Z - .30, X - sg * .60, .075, .06, .02)
        if q < d: d = q; m = SEAM
    return d * .9, m
@njit(fastmath=True)
def scene(x, y, z, P):
    d, m = coat(x, y, z, P)
    q = min(sleeve(x, y, z, P, SHR, ELR, WRR, .013), sleeve(x, y, z, P, SHL, ELL, WRL, .013))
    if q < d: m = COAT
    d = smin(d, q, .03)
    X, Y, Z = to_head(x, y, z, P); b = (ln(X, Y, Z + .4) - 2.6) * SK
    if b > .06: d = min(d, max(b, 0.)) if b < d else d
    else:
        h, mm = top(X, Y, Z); h *= SK
        if mm == HOOD:
            if h < d: m = HOOD
            d = smin(h, d, .07)
        elif h < d: d = h; m = mm
    if z < 1.0:
        q = min(leg(x, y, z, P, HIPR, KNR, ANR, .012), leg(x, y, z, P, HIPL, KNL, ANL, .012)) + .003 * math.sin(z * 60)
        if q < d: d = q; m = TROU
    if z < .36:
        for k in range(2):
            q, s = boot(x, y, z, P, ANR if k == 0 else ANL, FR if k == 0 else FL)
            if q < d: d = q; m = SOLE_ if s else BOOT
    q = min(fingers(x, y, z, P, HAL), fingers(x, y, z, P, HAR))
    for e, w in ((ELR, WRR), (ELL, WRL)): q = min(q, cap(x, y, z, P[w], P[w + 1], P[w + 2], P[w] * .9 + P[e] * .1, P[w + 1] * .9 + P[e + 1] * .1, P[w + 2] * .9 + P[e + 2] * .1, .031, .033))
    if q < d: d = q; m = GLV
    gx, gy, gz = x - P[FREE], y - P[FREE + 1], z - P[FREE + 2]; c, n = .905, .425; gx, gy = gx * c + gy * n, -gx * n + gy * c; q = min(box(gx, gy, gz, .062, .024, .040, .007), box(abs(gx) - .022, gy + .002, gz - .046, .014, .016, .010, .003))
    if q < d: d = q; m = KEY
    return d * .8, m
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    if m in (MASK, SEAM, BODY_, HOOD, INNER, SLAT, LIT):
        X, Y, Z = to_head(x, y, z, P)
        if m == MASK: return (Z - .25 * Y + .35 * X * X) * 30
        if m == HOOD or m == INNER: return math.atan2(math.hypot(X, Z), Y + .3) * 26 + Z * 2
        return Z * 60
    if m == CABLE: return (z + x * .5 + y * .5) * 200
    if m == GLV: return (z - y) * 160
    if m == FACE: return (z * .7 - x) * 120
    return z * 90 + .8 * math.sin(math.atan2(x, -y) * 5)
@njit(**J)
def paint(x, y, z, nx, ny, nz, m, P): return m
D = dict(glowk=1.4, scene=scene, phase=phase, paint=paint, P=P, back=SKY, tall=.54, hat=(-.045, 0, 1.690), lit={LIT: 1.}, skip=BODY_, bloom=(LIT, 15, .45, 1.),
         ramps={COAT: CLOTH, HOOD: CLOTH, INNER: DARK, FACE: ([0, 2, 14, 14, 14], [0, 2, 14, 14]), MASK: ([1, 8, 9, 10, 10], [1, 2, 3, 3, 14]), SEAM: DARK, BODY_: STEEL, SLAT: STEEL, LIT: ([15, 15], [15, 15]), GLV: PALE, BOOT: DARK, SOLE_: STEEL, TROU: DARK, KEY: STEEL})
if __name__ == '__main__': cli(D, 1)
