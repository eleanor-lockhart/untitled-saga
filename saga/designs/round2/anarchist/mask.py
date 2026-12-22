"""The respirator, and the head it is worn on. Skull units (one is half a head), x across, y forward, z up; the eyes are at x .285, z .03.
P[OPT + 0] which mask (0 the respirator, 1 the round helmet); + 1 glass in the lenses; + 2 a cap; + 3 how far the eyes are open; + 4, 5 where they look; + 6 the filters"""
from figure import *
OPT = 434
PLATE, BARREL, RIMG, GLASSM, RUBBER, SNOUT, SLOTM, FILTER, FCAP, HOSE, CAP, DISC, STRAP, GLINT, HAIRM = range(20, 35)
LX, LZ, LR_, TILT = .335, .015, .235, .16                                                                                      # the lenses: set wide, turned a little out
@njit(**J)
def lens(ax, y, z):
    """a lens's own axes: across, up, and out along its barrel"""
    c, s = math.cos(TILT), math.sin(TILT); u, w = ax - LX, y - .735; return u * c - w * s, z - LZ, u * s + w * c
@njit(fastmath=True, cache=True)
def face_shell(X, Y, Z):
    """the smooth thing a mask is a piece of: rounder than a skull, no cheekbones and no sockets"""
    d = ell(X, Y - .02, Z - .16, .70, .84, .80); return smin(d, ell(X, Y - .16, Z + .42, .52, .66, .62), .35)
@njit(fastmath=True, cache=True)
def respirator(X, Y, Z, P):
    ax = abs(X); base = face_shell(X, Y, Z); d = 1e9; m = RUBBER
    # the rubber: it meets the face in a soft edge that runs under the cap and under the jaw
    q = smax(base - .015, -(Y - .10 - .10 * Z), .06); q = smax(q, -(Z + .93), .05); q = smin(q, ell(X, Y - .70, Z + .50, .30, .36, .30), .22)          # and comes forward round the mouth
    u, v, w = lens(ax, Y, Z); r = math.hypot(u, v); hole = max(r - LR_ + .035, -(w + .30)); q = smax(q, -hole, .02); d = q
    # the plate: brow, temples, and a blunt wedge down between the eyes
    p = base - .062 - .035 * math.exp(-(ax / .16) ** 2) * ss(.55, .1, Z); low = -.02 - .20 * ss(.50, .74, ax); wedge = -.235 + .9 * max(ax - .085, 0.); edge = min(max(low, -9.), wedge) if ax < .32 else low
    p = smax(p, edge - Z, .035); p = smax(p, Z - .60 + .22 * ax * ax, .04); p = max(p, -(base + .02)); p = smax(p, .06 - Y, .03); p = smax(p, -(r - LR_ - .030), .02)
    if p < d: d = p; m = PLATE
    # barrels: short, a thin metal lip, the glass sunk a finger's width
    b = max(abs(r - LR_ + .004) - .030, abs(w - .055) - .115) - .006
    if b < d: d = b; m = BARREL
    b = math.hypot(r - LR_ + .002, w - .168) - .026
    if b < d: d = b; m = RIMG
    if P[OPT + 1] > 0:
        g = max(r - LR_ + .03, abs(w - .055 + .35 * r * r) - .012)
        if g < d: d = g; m = GLASSM
    a = math.atan2(v, u * math.copysign(1., X)); a0 = a - 2.35; a0 -= 2 * math.pi * round(a0 / 2 / math.pi); g = max(math.hypot(r - LR_ + .075, w - .085) - .014, abs(a0) - .38)          # a curl of light on the glass
    if g < d: d = g; m = GLINT
    # the muzzle comes forward, and at its tip the snout: short, orange, wider below than above, four slots
    c, s = math.cos(.24), math.sin(.24); y, z = Y - .92, Z + .565; y, z = y * c - z * s, y * s + z * c; wide = ax * (1 + .55 * clamp(z, -.2, .2)); sq = (wide ** 3 + abs(z * 1.12) ** 3) ** (1 / 3.) if ax + abs(z) > 1e-6 else 0.; sl = 1e9
    q = smax(sq - .235, abs(y + .10) - .11, .08); d2 = smin(d, q, .10)
    if q < d + .04 and m != PLATE and m != RIMG: m = RUBBER
    if m == RUBBER: d = d2
    q = smax(sq - .185, abs(y - .06) - .10, .045)
    for k in range(4): zz = z - .093 + .062 * k; hw = .118 - .018 * k * (k < 0) + .008 * k; sl = min(sl, max(math.hypot(max(ax - hw, 0.), zz) - .0155, .10 - y))
    q = smax(q, -sl, .008); q = max(q, -max(abs(sq - .185) - .010, abs(y - .02) - .010))
    if q < d: d = q; m = SNOUT
    q = max(sq - .15, abs(y - .09) - .02)
    if q < d: d = q; m = SLOTM
    if P[OPT + 6] > 0:                                                                                                                                                                 # a filter on each cheek
        fx, fy, fz = ax - .475, Y - .52, Z + .50; n = (.70, .66, -.27); w = fx * n[0] + fy * n[1] + fz * n[2]; r = math.sqrt(max(fx * fx + fy * fy + fz * fz - w * w, 0.)); q = math.hypot(max(r - .185, 0.), max(abs(w - .06) - .075, 0.)) - .03
        q = max(q, -max(abs(r - .135) - .010, .14 - w))
        if q < d: d = q; m = FILTER if r > .10 else FCAP
    return d, m
@njit(fastmath=True, cache=True)
def helmet(X, Y, Z, P):
    """the same makers, softer: one round shell, one wide window with the whole upper face in it"""
    ax = abs(X); base = face_shell(X, Y, Z); m = PLATE; d = smax(base - .085, -(Y - .02 - .05 * Z), .06); d = smax(d, -(Z + .95), .06); d = max(d, -(base + .0))
    vx, vz = ax, Z - .035; k = .15; q = math.hypot(max(vx - .42 + .10 * max(-vz, 0.), 0.), max(abs(vz) - .10, 0.)) - k; q = max(q, .15 - Y); d = smax(d, -q, .03)                                      # the window
    b = max(abs(q - .012) - .034, abs(base - .085) - .045)
    if b < d: d = b; m = BARREL
    if P[OPT + 1] > 0:
        g = max(q, abs(base - .055) - .012)
        if g < d: d = g; m = GLASSM
    g = max(max(abs(q + .055) - .012, abs(base - .075) - .012), max(abs(X * 1. + .40) - .12, -vz + .03))
    if g < d: d = g; m = GLINT
    q = smax(ell(X, Y - .74, Z + .52, .27, .30, .24), -(Y - .5), .05)
    if q < d: d = q; m = RUBBER
    c, s = math.cos(.20), math.sin(.20); y, z = Y - .93, Z + .53; y, z = y * c - z * s, y * s + z * c; q = cyl(X, z, y - .02, .205, .11, .05); sl = 1e9
    for k in range(3): zz = z - .075 + .075 * k; sl = min(sl, max(math.hypot(max(ax - .115, 0.), zz) - .018, .07 - y))
    q = smax(q, -sl, .008)
    if q < d: d = q; m = SNOUT
    q = max(math.hypot(X, z) - .17, abs(y - .06) - .02)
    if q < d: d = q; m = SLOTM
    return d, m
@njit(fastmath=True, cache=True)
def cap_(X, Y, Z):
    """a soft close cap: four panels, a band, and slack at the back of the head"""
    ax = abs(X); d = ell(X, Y + .13, Z - .27, .735, .92, .80); d = smin(d, ell(X, Y + .60, Z + .10, .52, .46, .56), .25)
    d += .010 * math.exp(-(X / .018) ** 2) - .012 * math.exp(-((X) / .05) ** 2) + .010 * math.sin(Z * 9 + ax * 3) * ss(-.25, -.75, Y)
    edge = Y - .52 + .95 * max(.30 - Z, 0.) - .10 * Z; d = smax(d, edge, .05); d = max(d, -(Z + .62 + .2 * Y)); band = abs(edge + .10) - .085; return d - (.016 if band < 0 else 0.)
@njit(fastmath=True, cache=True)
def on_head_(X, Y, Z, P):
    d, m = helmet(X, Y, Z, P) if P[OPT] > .5 else respirator(X, Y, Z, P)
    f, mm = head(X, Y, Z, P[OPT + 3], P[OPT + 4], P[OPT + 5])
    if P[OPT] > .5: f = max(f, face_shell(X, Y, Z) + .02)
    else: u, v, w = lens(abs(X), Y, Z); f = max(f, math.hypot(u, v) - LR_ + .02)                                                # nobody sees more of them than the lenses show
    if f < d: d = f; m = mm
    ax = abs(X)
    if P[OPT + 2] > 0:
        q = cap_(X, Y, Z)
        if q < d: d = q; m = CAP
        # the straps that hold the mask on, and the disc over the ear they start from
        r = math.sqrt((X / .775) ** 2 + ((Y + .10) / .97) ** 2); q = max(abs((r - 1) * .8) - .018, max(abs(Z - .16 - .10 * Y) - .055, Y - .32)); q = min(q, max(cap(ax, Y, Z * 1., .60, .30, -.36, .742, -.02, -.06, .055, .05), -(ell(X, Y + .10, Z - .2, .70, .90, .90) + 9.)))
        if q < d: d = q; m = STRAP
        q = cyl(Y + .10, Z - .02, ax - .765, .215, .065, .035); q = max(q, -max(abs(math.hypot(Y + .10, Z - .02) - .135) - .012, .815 - ax))
        if q < d: d = q; m = DISC
    return d, m
@njit(fastmath=True, cache=True)
def headgear(x, y, z, P):
    X, Y, Z = to_head(x, y, z, P); q = ln(X, Y - .1, (Z + .05)) - 1.45
    if q > .3: return q * SK, CAP
    d, m = on_head_(X, Y, Z, P); return d * SK * .9, m
@njit(fastmath=True, cache=True)
def head_phase(x, y, z, m, P):
    X, Y, Z = to_head(x, y, z, P); ax = abs(X)
    if m in (PLATE,): return (Z - .30 * Y + .30 * X * X) * 30
    if m == RUBBER: return (Z + .45 * Y) * 34
    if m in (BARREL, RIMG, GLASSM, GLINT):
        u, v, w = lens(ax, Y, Z); return math.atan2(v, u) * 9 if m != GLASSM else (Z + .4 * X) * 36
    if m in (SNOUT, SLOTM): return math.atan2(Z + .53, X) * 9 if m == SNOUT and Y < 1.03 else Z * 45
    if m in (FILTER, FCAP): return (Y - Z) * 34
    if m == CAP: return math.atan2(math.hypot(X, Z - .1), Y + .4) * 22
    if m in (DISC, STRAP): return (Z + Y * .5) * 45
    if m in (SKIN, LID): return (Z - .42 * Y + .1 * ax) * 40
    if m in (WHITE, IRIS, PUPIL): return Z * 60
    return Z * 45
def tube(pts, r, n=40):
    """a hose through some points: resampled evenly"""
    p = np.array(pts, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; q = PchipInterpolator(s, p)(np.linspace(0, s[-1], 400)); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t = np.linspace(0, L[-1], n)
    return np.column_stack([np.interp(t, L, q[:, k]) for k in range(3)]), L[-1]
@njit(fastmath=True, cache=True)
def hose(x, y, z, H, r):
    """ribbed: H holds n, length, then points"""
    n = int(H[0]); d = 1e9; at = 0.; step = H[1] / (n - 1)
    lx = x - H[2]; q = ln(x - H[3 * (n // 2) + 2], y - H[3 * (n // 2) + 3], z - H[3 * (n // 2) + 4]) - H[1] * .5 - r * 2
    if q > .05: return q, 0.
    for k in range(n - 1):
        o = 2 + 3 * k; ux, uy, uz = H[o + 3] - H[o], H[o + 4] - H[o + 1], H[o + 5] - H[o + 2]; px, py, pz = x - H[o], y - H[o + 1], z - H[o + 2]; t = clamp((px * ux + py * uy + pz * uz) / (ux * ux + uy * uy + uz * uz), 0., 1.); q = ln(px - ux * t, py - uy * t, pz - uz * t)
        if q < d: d = q; at = (k + t) * step
    return d - r - .0016 * math.sin(at * 2 * math.pi / .0135), at
