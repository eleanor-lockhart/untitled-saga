"""3. THE SLIT. Raw sun and no air to soften it: a beaten eye shield with one long slot in it, and the hazard stripes nearly worn off."""
from body import *
from scipy.spatial.transform import Rotation as Ro
SHIELD, SLOT, STRAP, HAIR, CROP, JACK, LAPEL, TROU, BELT, STEEL_, GLV, BOOT, SOLE_, COLL, STRIPE, STRIPE2, STUD = range(20, 37)
JT = loft([(1.080, -.060, -.004, .152, .116), (1.12, -.058, -.004, .154, .118), (1.20, -.055, -.004, .152, .117), (1.33, -.047, .002, .152, .113), (1.43, -.047, .012, .146, .102), (1.50, -.048, .020, .118, .088), (1.56, -.050, .024, .096, .092)])
CO = loft([(1.48, -.050, .024, .130, .112), (1.55, -.051, .012, .114, .110), (1.62, -.051, -.006, .101, .117), (1.700, -.050, -.016, .088, .112)])
P = bones(wr=(-.205, -.135, 1.010), wl=(.235, -.070, .985), poler=(-1, .25, 0), polel=(.9, .5, 0), handr=dict(f=(.45, -.25, -.85), n=(.35, .9, 0), curl=(.35, .55, .4), step=.05, thumb=(.8, .5, .6), g=.0125),
          handl=dict(f=(.05, -.25, -.95), n=(-.9, .1, 0), curl=(.45, .7, .45), step=.08, thumb=(.6, .75, .4)), look=(22, 9, -5))
@njit(fastmath=True)
def shield(X, Y, Z):
    """flat facets beaten out of one strip: two at the nose, two at the temples, a turned lip above and below"""
    ax = abs(X); y = Y + .02; d = -1e9
    for q in range(3):
        a = (.0, .86, 1.50)[q]; r = (1.03, .885, .785)[q]; c, s = math.cos(a), math.sin(a); f = ax * s + y * c
        d = max(d, f - r); d = max(d, f * .80 + (Z - .08) * .60 - r * .80 - .155 - .02 * q); d = max(d, f * .80 - (Z - .08) * .60 - r * .80 - .165)
    d += .008 * (vn(X * 5 + 3, Z * 6 + Y * 4) - .5); sh = max(d, -(d + .045)); low = -.29 - .20 * math.exp(-(X / .17) ** 4)
    sh = smax(sh, low - Z, .02); sh = smax(sh, Z - .47 + .06 * ax * ax, .02); sh = max(sh, -.05 - Y); d = max(d, .1 - Y)
    c = clamp(ax, 0., .64); slot = math.sqrt((ax - c) ** 2 + (Z - .085) ** 2) - .048 if Y > 0 else 1.
    s2 = max(d + .035, max(-.24 - Z, Z - .36))                                                          # what is behind the slot: nothing you can see
    return max(sh, -slot), s2
@njit(fastmath=True)
def hair(X, Y, Z):
    """long on their right, where the sun is; cropped on their left; the parting is off centre"""
    X = -X; a = math.atan2(X, Y + .1); st = .022 * math.sin(a * 13 + 1.2 * math.sin(Z * 1.1)) + .012 * math.sin(a * 29 + Z)
    cr = ell(X, Y + .15, Z - .30, .705, .87, .765); cr = max(cr, Y - .40 - .25 * Z); cr = max(cr, -.55 - Z - .55 * (Y + .35))
    cr = max(cr, -(ell(X + .70, Y + .02, Z - .02, .2, .22, .33)))
    big = ell(X - .08, Y + .12, Z - .36, .84, .99, .93); big = max(big, -(X + .30 + .10 * Y - .1 * Z))
    fall = cap(X, Y, Z, .62, .10, .45, .86, .20, -.60, .24, .25); fall = smin(fall, cap(X, Y, Z, .86, .20, -.60, 1.02, .42, -2.0, .25, .30), .3); fall = smin(fall, cap(X, Y, Z, 1.02, .42, -2.0, .86, .62, -3.3, .28, .03), .2)
    fall = smin(fall, cap(X, Y, Z, .50, -.50, .1, .85, -.30, -2.0, .42, .22), .3)
    big = smin(big, fall, .22) + st; big = smax(big, -ell(X + .10, Y - 1.05, Z + .10, .80, .86, .78), .05)
    return (big, 1) if big < cr else (cr, 0)
@njit(fastmath=True)
def scene(x, y, z, P):
    a = math.atan2(x + .05, -y); d = 1e9; m = JACK
    if z > .95:
        d = slices(x, y, z, JT, .003 * math.sin(z * 60 + 1.4 * math.sin(a * 2.)) * ss(1.30, 1.16, z)) + .0
        q = slices(x, y, z, CO, 0.); q = max(max(q, -(q + .014)) if z > 1.60 else q, z - 1.684 - .10 * (y + .13))
        if y < 0: q -= .005 * ss(.004, -.004, x + .16 - .42 * (z - 1.08))
        q += .0035 * math.exp(-((z - 1.555) / .0035) ** 2) + .0035 * math.exp(-((z - 1.615) / .0035) ** 2)              # stitched in three rolls
        if y < -.03:                                                                                                    # and closed with studs
            for k in range(6):
                sz = 1.135 + .068 * k; q2 = max(math.hypot(x + .16 - .42 * (sz - 1.08) + .024, z - sz) - .0055, abs(min(d, q) - .006) - .006)
                if q2 < d: d = q2; m = STUD
        if q < d: m = COLL
        d = smin(d, q, .012) if m != STUD else min(d, q)
        d = d - (.006 if z < 1.115 else 0.) - (.006 * ss(.004, -.004, x + .16 - .42 * (z - 1.08)) if y < 0 else 0.)          # a rib at the hem, and it closes across
    s = min(sleeve(x, y, z, P, SHR, ELR, WRR, .016), sleeve(x, y, z, P, SHL, ELL, WRL, .016))
    if s < d: m = JACK
    d = smin(d, s, .02) if m != STUD else d
    q = min(trouser(x, y, z, P, HIPR, KNR, ANR, .004), trouser(x, y, z, P, HIPL, KNL, ANL, .004)); q = smin(q, ell(x - P[PEL], y - P[PEL + 1], z - P[PEL + 2], .150, .112, .12), .06); q = smin(q, ell(x - P[WAI], y - P[WAI + 1], z - P[WAI + 2] + .04, .126, .10, .12), .06)
    if q < d: d = q; m = TROU
    if .85 < z < 1.2:                                                                                                  # the belt: low on their left hip... and high on the other
        t = z - 1.005 + .26 * (x + .06); b = math.sqrt(((x + .062) / .178) ** 2 + ((y + .002) / .142) ** 2); q = max(abs((b - 1) * .142) - .006, abs(t) - .028)
        if q < d: d = q; m = BELT
        bx = x + .045; q = box(bx, y + .150, t, .034, .010, .034, .004); q = max(q, -box(bx, y + .150, t, .020, .03, .020, .002))
        if q < d: d = q; m = STEEL_
    if z < 1.05 and x > .0:                                                                                           # what hangs from it on the free side: a hook, a spanner, a pouch
        q = box(x - .075, y + .118, z - .905, .040, .026, .060, .006)
        if q < d: d = q; m = JACK
        q = min(cap(x, y, z, .150, -.075, .955, .165, -.085, .770, .0085, .0085), max(ln(x - .166, (y + .086) * 1.6, z - .752) - .024, -(ln(x - .168, 0., z - .738) - .012)))
        if q < d: d = q; m = STEEL_
    if z < .36:
        q, e = boots(x, y, z, P)
        q = min(q, 9.)
        if q < d: d = q; m = SOLE_ if e else BOOT
    q = min(fingers(x, y, z, P, HAL), fingers(x, y, z, P, HAR))
    if q < d: d = q; m = GLV
    if z > 1.2:
        X, Y, Z = to_head(x, y, z, P); q = (ln(X + .2, Y, (Z + 1.) * .62) - 1.9) * SK
        if q > .05: d = min(d, q)
        else:
            q, mm = head(X, Y, Z, .06, 0., 0.); q = max(q, Y - .74 if Z > -.52 else -9.)
            if q * SK < d: d = q * SK; m = mm
            q, k = hair(X, Y, Z)
            if q * SK < d: d = q * SK; m = HAIR if k else CROP
            q, sl = shield(X, Y, Z)
            if q * SK < d: d = q * SK; m = SHIELD
            if sl * SK < d: d = sl * SK; m = SLOT
            r = math.sqrt((X / .80) ** 2 + ((Y + .10) / .97) ** 2); q = max(abs((r - 1) * .8) - .025, max(abs(Z - .12) - .075, Y - .1))
            if q * SK < d: d = q * SK; m = STRAP
    return d * .75, m
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    if m in (SKIN, LID, SHIELD, STRIPE, STRIPE2, SLOT, STRAP, HAIR, CROP):
        X, Y, Z = to_head(x, y, z, P)
        if m == HAIR: return math.atan2(X, Y + .1) * 26 + 1.5 * math.sin(Z * 1.1) if Z > -.3 else (X * .9 - Y * .5) * 26 + 1.5 * math.sin(Z * 1.1)
        if m == CROP: return (Z + Y * .4) * 60
        if m in (SHIELD, STRIPE, STRIPE2): return (Z + .25 * abs(X)) * 40
        return (Z - .42 * Y + .1 * abs(X)) * 34
    return z * 90 + .8 * math.sin(math.atan2(x + .05, -y) * 4)
@njit(fastmath=True)
def paint(x, y, z, nx, ny, nz, m, P):
    if m == SHIELD:
        X, Y, Z = to_head(x, y, z, P); a = math.atan2(X, Y + .3); u = a * 1.9 + (Z - .08) * .95; k = u * .92 + .12; f = k - math.floor(k)
        wear = vn(X * 7 + 9, Z * 9 + Y * 5) * .6 + vn(X * 19, Z * 23 + Y * 11) * .4; worn = wear > .92 - .45 * ss(.36, .47, Z) - .30 * ss(.07, .0, abs(X - .42) + .5 * abs(Z - .3))
        if not worn: return STRIPE if f < .5 else STRIPE2
    return m
D = dict(scene=scene, phase=phase, paint=paint, P=P, back=SKY,
         ramps={SKIN: FLESH, LID: FLESH, WHITE: DARK, IRIS: DARK, PUPIL: DARK, SHIELD: STEEL, STRIPE: ([0, 2, 14, 14, None], [0, 2, 14, 14]), STRIPE2: ([0, 0, 1, 1, 8], [0, 0, 1, 2]), SLOT: ([0, 0], [0, 0]), STRAP: STEEL, HAIR: ([0, 1, 2, 3, None], [0, 1, 2, 14]), CROP: ([0, 1, 2, 3, 3], [0, 1, 2, 14]),
                JACK: CLOTH, STUD: STEEL, COLL: ([0, 1, 2, 2, 8, None], [0, 1, 1, 2, 2, 3]), TROU: DARK, BELT: ([0, 2, 14, 14, None], [0, 2, 14, 14]), STEEL_: STEEL, GLV: ([0, 1, 8, 9], [0, 1, 2, 14]), BOOT: DARK, SOLE_: STEEL})
if __name__ == '__main__': cli(D, 3)
