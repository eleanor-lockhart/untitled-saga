"""Alison's head, in units of half a head (0.105 m). x her right, y forward, z up; the pupils are at z = 0.
Measured from ordinary anthropometry: pupils 62 mm apart, eye to mouth 68, mouth 50 wide, nose 33 wide, jaw 100, cheekbones 130, head 224 high."""
import sys, math, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[4]; sys.path[:0] = [str(ROOT / 'saga')]
import numpy as np
from numba import njit
from burin import ln, clamp, smin, smax, ell, cap, box, cyl, vn, J
SKIN, LIP, BROW, LINER, WHITE, IRIS, PUPIL, SCALP, STUD, SEAM, FLECK, GLINT, HAIR = range(1, 14)
S = .105
# head parameters, H[..]: 0-2 origin, 3-11 axes (rows: right, forward, up), 12-14 gaze point in head units, 15 smile, 16 smile's lean to one side, 17 eye open, 18 lower lid up, 19 brow up, 20 jaw, 21-29 studs, 30 cheek
HN = 32
@njit(**J)
def g1(q, w): return math.exp(-(q / w) ** 2)
@njit(**J)
def seg2(x, z, ax, az, bx, bz):
    ux, uz = bx - ax, bz - az; t = clamp(((x - ax) * ux + (z - az) * uz) / (ux * ux + uz * uz), 0., 1.); return math.hypot(x - ax - ux * t, z - az - uz * t), t
@njit(fastmath=True, cache=True)
def hairline(x, y, z):
    """> 0 where hair grows"""
    ax = abs(x); front = z - (.66 - .25 * ax * ax - .9 * max(ax - .42, 0.)); side = -(y - .30 + .30 * clamp((.05 - z), 0., .6)) ; low = z + .42 + .5 * (y + .3)
    return min(max(front, side), low)
@njit(fastmath=True, cache=True)
def eyeball(ex, ey, ez): return ln(ex, ey, ez) - .155
@njit(fastmath=True, cache=True)
def aperture(ex, ez, op, lo):
    """< 0 between the lids. ex outward"""
    a = .138; q = ex - .004; zc = ez - .10 * q
    t = clamp(1 - (abs(q + .018 * (1 - abs(q) / a)) / a) ** 2.3, 0., 1.); b = clamp(1 - (abs(q - .02) / a) ** 2.2, 0., 1.)
    up = zc - (.066 * op) * t ** .85; dn = -zc - (.050 - .030 * lo) * b
    return max(up, dn, (abs(q) - a) * .8), up, dn
@njit(fastmath=True, cache=True)
def head(x, y, z, H):
    ax = abs(x); sm = clamp(H[15] * (1 + H[16] * clamp(x * 5, -1., 1.)), -1., 2.)
    d = ell(x, y + .13, z - .27, .675, .865, .755)
    d = smin(d, ell(x, y - .17, z + .20, .535, .575, .80), .22)
    d = smin(d, cap(ax, y, z, .345, .02, -.55, .07, .57, -.93, .095, .095), .20)
    d = smin(d, ell(x, y - .640, z + .925, .105, .125, .110), .16)
    d = smin(d, ell(ax - .405, y - .39, z + .200, .165, .235, .150), .24)
    d = smin(d, ell(x, y - .49, z + .63, .25, .335, .25), .24); d = smin(d, ell(ax - .335, y - .30, z + .46, .195, .28, .29), .18)                                       # the mouth stands a little forward
    d = smin(d, ell(ax - .40, y - .20, z + .36, .165, .24, .22), .16)
    ap = ell(ax - .335, y - .60, z + .36 - .05 * sm, .15, .125, .13); d = smin(d, ap + .045 - .03 * sm, .16)
    d = smax(d, -ell(ax - .285, y - .88, z + .005, .205, .165, .135), .13)                         # sockets
    d = smin(d, cap(ax, y, z, .09, .705, .165, .45, .515, .19, .055, .05), .12)
    n = cap(x, y, z, .0, .69, .13, .0, .850, -.23, .048, .056); n = smin(n, ell(x, y - .905, z + .282, .066, .082, .062), .07)
    n = smin(n, ell(ax - .076, y - .835, z + .335, .050, .080, .050), .045); n = smin(n, cap(x, y, z, 0., .70, -.02, 0., .71, -.29, .06, .095), .10)
    n = smin(n, cap(x, y, z, 0., .91, -.318, 0., .82, -.400, .028, .030), .05)
    d = smin(d, n, .085)
    d = smax(d, -ell(ax - .050, y - .875, z + .392, .026, .046, .020), .020)
    # the mouth: a relief on the flesh, so that it can smile
    m = SKIN
    if y > .4 and z < -.44 and ax < .50:
        w = .225 + .035 * sm; u = clamp(ax / w, 0., 1.6); zm = -.655 + .070 * sm * min(u, 1.15) ** 2.2 - .010 * g1(ax, .07)
        k = clamp(1 - u * u, 0., 1.); hu = .070 * k ** .62 * (1 - .24 * g1(ax, .030)) + 1e-4; hl = .092 * k ** .70 + 1e-4; v = z - zm; fr = clamp((y - .5) * 5, 0., 1.)
        up = v / hu; dn = -v / hl; e = 0.
        if 0 <= up < 1: e = .036 * (1 - (2 * up ** .8 - 1) ** 2) * k ** .4
        elif 0 <= dn < 1: e = .046 * (1 - (2 * dn ** .75 - 1) ** 2) * k ** .5
        e -= .032 * g1(v, .0125) * clamp((1.14 - u) * 7, 0., 1.)
        e -= .030 * g1(math.hypot(ax - w * 1.06, v), .040) * (.5 + sm * .6)                            # the corners sink
        e -= .024 * math.exp(-(ax / .032) ** 2 - ((z + .50) / .055) ** 2)                               # the groove under the nose
        e -= .022 * math.exp(-(ax / .16) ** 2 - ((z + .815) / .035) ** 2)
        d -= e * fr
        if y > .55 and u < 1 and (0 <= up < 1 or 0 <= dn < 1): m = LIP
    if sm > 0 and y > .3:                                                                             # what a smile folds
        q, t = seg2(ax, z, .165, -.36, .345, -.60); d += .020 * sm * g1(q, .042) * math.sin(math.pi * clamp(t * .8 + .1, 0., 1.))
    # neck
    nk = cap(x, y, z, 0., -.22, -.50, 0., -.36, -2.2, .40, .41); nk = smin(nk, cap(ax, y, z, .47, -.24, -.36, .10, .06, -2.02, .085, .075), .10); nk = smin(nk, ell(x, y - .06, z + 1.42, .09, .09, .12), .10)
    nk = smin(nk, cap(ax, y, z, .15, -.45, -1.7, 1.45, -.42, -2.35, .34, .30), .30); nk = smin(nk, cap(ax, y, z, .12, .02, -2.12, 1.40, -.14, -2.02, .075, .075), .12)
    d = smin(d, nk, .11); ear = False
    # ear
    a, b, c = ax - .665, y + .13, z + .10; c2 = c + .25 * b; b2 = b - .22 * c; qq = ell(a - .02 + .28 * b2, b2, c2, .055, .175, .290)
    if qq < d + .25:
        rr = math.hypot(b2 / .62, c2) ; rim = abs(rr - .235) - .0; e = smax(qq, -ell(a - .085 + .28 * b2, b2 - .025, c2 - .015, .07, .105, .20), .03); e = smin(e, cap(a, b2, c2, .02, .09, -.02, .03, .075, -.10, .03, .03), .03); ear = e < d + .004; d = smin(d, e, .035)
    # the eyes
    ex, ey, ez = ax - .290, y - .565, z; r = ln(ex, ey, ez)
    if r < .45:
        A, up, dn = aperture(ex, ez, H[17], H[18]); lid = max(r - .169, -.02 - ey); d = smin(d, lid, .075)
        if ey > 0: d += .013 * g1(up - .040 - .10 * abs(ex), .010) * clamp((.15 - abs(ex)) * 14, 0., 1.) + .006 * g1(dn - .055, .016) * clamp((.15 - abs(ex)) * 12, 0., 1.)
        if ey > 0:
            hol = max(A, .02 - ey); d = smax(d, -hol, .008)
            e = r - .155
            if e < d and A < .03:
                d = e; m = WHITE; g = -1. if x < 0 else 1.; tx, ty, tz = H[12] - g * .29, H[13] - .565, H[14]; q = ln(tx, ty, tz); tx /= q; ty /= q; tz /= q; px, py, pz = (x - g * .29) / r, ey / r, ez / r
                an = math.acos(clamp(px * tx + py * ty + pz * tz, -1., 1.)) * .155; ro = math.atan2(pz - tz, px - tx)
                if an < .064: m = LINER if an > .057 else IRIS
                if an < .031 + .006 * math.sin(ro * 17) + .004 * math.sin(ro * 7 + 1) and m == IRIS: m = FLECK
                if an < .021: m = PUPIL
            elif m == SKIN and -.004 < up < .015 + .07 * max(ex, 0.) and dn < .02 and -.128 < ex < .128: m = LINER
            elif m == SKIN and .110 < ex < .235 and abs(ez - .022 - .42 * (ex - .118)) < .017 * (1 - (ex - .110) / .125): m = LINER
            elif m == SKIN and 0 <= dn < .0065 and ex > -.02 and up < 0 and ex < .140: m = LINER
    if m == SKIN:
        if z > .08 and y > .3 and z < .5:                                                             # brows: drawn by a hand, one of them cut through
            t = (ax - .115) / .37
            if 0 < t < 1:
                zb = .205 + H[19] + .075 * math.sin(min(t * 1.25, 1.) * 1.75) - .055 * max(t - .72, 0.) / .28; w = .038 * (1 - .74 * t) * clamp(t * 9, .35, 1.)
                if abs(z - zb) < w + .003 * math.sin(x * 160 + z * 60) and not (x < 0 and abs(t - .70 - (z - zb) * 1.5) < .035): m = BROW
        if m == SKIN and hairline(x, y, z) > .012 * math.sin(math.atan2(x, z) * 190) + .02 * math.sin(math.atan2(x, z) * 23) and not ear: m = SCALP
    if m == SCALP or m == SKIN:                                                                       # three contacts that were put in, and one of them taken out again
        if x < -.4 and z > -.1:
            for k in range(3):
                q = ln(x - H[21 + 3 * k], y - H[22 + 3 * k], z - H[23 + 3 * k])
                if q < .12:
                    if k < 2:
                        e = max(q - .042, d - .018)
                        if e < d: d = e; m = STUD if q < .034 else LINER
                    else:
                        d += .030 * g1(q, .026); m = SEAM if q < .050 else m
                        if abs((q - .062)) < .008: m = SEAM
    return d, m
@njit(fastmath=True, cache=True)
def tohead(x, y, z, H):
    x -= H[0]; y -= H[1]; z -= H[2]; return (x * H[3] + y * H[4] + z * H[5]) / S, (x * H[6] + y * H[7] + z * H[8]) / S, (x * H[9] + y * H[10] + z * H[11]) / S
@njit(fastmath=True, cache=True)
def hphase(x, y, z, H, m):
    X, Y, Z = tohead(x, y, z, H)
    if m == SCALP: return math.atan2(X + .3, Z + .3) * 60
    if m in (WHITE, IRIS, FLECK): return Z * 90
    if m == BROW: return (X * .8 + Z * 1.6) * 90
    if m == LIP: return (X * 1. + .12 * Z) * 80
    return (Z * 1.0 - Y * .42 + .10 * abs(X)) * 62
def axes(fwd, up=(0, 0, 1), roll=0.):
    f = np.array(fwd, float); f /= np.linalg.norm(f); u = np.array(up, float); u -= f * (u @ f); u /= np.linalg.norm(u); r = np.cross(f, u); c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll)); return np.array([r * c + u * s, f, u * c - r * s])
def mk(at, A, look, smile=.6, lean=.0, op=1., low=0., brow=0.):
    H = np.zeros(HN); H[:3] = at; H[3:12] = A.ravel(); H[12:15] = A @ (np.array(look, float) - np.array(at)) / S; H[15:21] = smile, lean, op, low, brow, 0; H[21:30] = 9.
    for k, (z, y) in enumerate(((.30, .30), (.44, .14), (.17, .43))):                                 # find the skin at the temple
        x = -1.2
        for _ in range(60): x += head(x, y, z, H)[0] * .7
        STU.setdefault(k, (x, y, z))
    for k in range(3): H[21 + 3 * k:24 + 3 * k] = STU[k]
    return H
STU = {}
