"""A human head as a signed distance field, in millimetres. Head space: x the picture's right when it faces us, y forward, z up; pupils at z = 0.
The base form is lofted from two measured curves (the midline profile and the half width); features are volumes blended in; an expression moves space before the form is asked for."""
import math, numpy as np
from numba import njit
from scipy.ndimage import spline_filter1d
from scipy.interpolate import PchipInterpolator
J = dict(inline='always', fastmath=True)
SKIN, LIP, BROW, LASH, WHITE, IRIS, RING, PUPIL, GLINT, TEETH, MOUTH, HAIR, CLOTH, WET, NOSTRIL, FLECK, METAL = range(17)
# ---- the numbers. Pose first, then person, then curves
PN = ['hx', 'hy', 'hz'] + ['a%d' % i for i in range(9)] + ['gx', 'gy', 'gz'] + [n + s for n in ('up', 'low', 'bin', 'bout', 'cheek', 'cx', 'cz') for s in 'LR'] + ['apart', 'jaw', 'knit', 'press', 'nx', 'ny', 'nz', 'lgx', 'lgz', 'rgx', 'rgz', 'dull', 'lift', 'seal']
IN = ['age', 'eyeh', 'eyelo', 'eyez', 'crease', 'hood', 'ipd', 'iris', 'nw', 'ntipy', 'ntipz', 'ntipr', 'nbr', 'nbw', 'ala', 'lipw', 'lipu', 'lipl', 'lipout', 'mz', 'chz', 'cheekf', 'chx', 'chkz', 'fold', 'bag', 'jowl', 'browz', 'brarch', 'brw', 'hair', 'jawk', 'neckr', 'chinz', 'cheekl', 'subn', 'sock', 'ck', 'es', 'smooth']
for n_ in ('up', 'low', 'bin', 'bout', 'cheek', 'cx', 'cz'): globals()['q_' + n_] = PN.index(n_ + 'L')
P0 = len(PN); I0 = P0 + len(IN)
for i, n in enumerate(PN + IN): globals()['q_' + n] = i
ZT0, ZTS, NT = -120., 5., 40
TF, TW, TC, TB, TP = [I0 + NT * k for k in range(5)]; N = I0 + NT * 5
@njit(**J)
def clamp(x, a, b): return a if x < a else (b if x > b else x)
@njit(**J)
def sst(a, b, x): t = clamp((x - a) / (b - a), 0., 1.); return t * t * t * (t * (t * 6 - 15) + 10)
@njit(**J)
def smin(a, b, k): h = max(k - abs(a - b), 0.) / k; return min(a, b) - h * h * h * k / 6.
@njit(**J)
def smax(a, b, k): return -smin(-a, -b, k)
@njit(**J)
def ln(x, y, z): return math.sqrt(x * x + y * y + z * z)
@njit(**J)
def ell(x, y, z, a, b, c): k0 = ln(x / a, y / b, z / c); k1 = ln(x / (a * a), y / (b * b), z / (c * c)) + 1e-9; return k0 * (k0 - 1) / k1
@njit(**J)
def cap(x, y, z, ax, ay, az, bx, by, bz, ra, rb):
    ux, uy, uz = bx - ax, by - ay, bz - az; px, py, pz = x - ax, y - ay, z - az; t = clamp((px * ux + py * uy + pz * uz) / (ux * ux + uy * uy + uz * uz), 0., 1.)
    return ln(px - ux * t, py - uy * t, pz - uz * t) - (ra + (rb - ra) * t)
@njit(**J)
def g(q, w): q /= w; return math.exp(-q * q)
@njit(**J)
def seg(x, z, ax, az, bx, bz): ux, uz = bx - ax, bz - az; t = clamp(((x - ax) * ux + (z - az) * uz) / (ux * ux + uz * uz), 0., 1.); return math.hypot(x - ax - ux * t, z - az - uz * t), t
@njit(**J)
def tab(P, o, z):
    u = clamp((z - ZT0) / ZTS, 1.001, NT - 2.001); i = int(u); f = u - i; h = 1 - f
    return (h * h * h * P[o + i - 1] + (3 * f * f * f - 6 * f * f + 4) * P[o + i] + (3 * h * h * h - 6 * h * h + 4) * P[o + i + 1] + f * f * f * P[o + i + 2]) / 6
@njit(**J)
def tohead(x, y, z, P):
    x -= P[0]; y -= P[1]; z -= P[2]; return x * P[3] + y * P[4] + z * P[5], x * P[6] + y * P[7] + z * P[8], x * P[9] + y * P[10] + z * P[11]
@njit(**J)
def lids(ex, P, r):
    """z of the upper edge, the lower edge, the crease, for ex outward from the pupil. r: 0 left side of the picture, 1 right"""
    q = clamp((ex - .6) / 14.6, -1., 1.); line = .2 + .10 * ex
    a = abs(q + .10 * (1 - q * q)); t = (1 - a ** 2.3) ** .82; a = abs(q - .14 * (1 - q * q)); b = (1 - a ** 2.4) ** .85
    up = P[q_up + r]; hu = P[q_eyeh]; hl = P[q_eyelo]
    zl = line - (hl - 2.6 * P[q_low + r]) * b; zu = line + (-hl + (hu + hl) * up) * t
    q2 = clamp((ex - 1.5) / 20., -1., 1.); zc = line + 1.2 + (P[q_crease]) * (1 - q2 * q2) ** .7
    return zu, zl, zc
@njit(fastmath=True)
def warp(x, y, z, P):
    """where was this bit of skin when the face was at rest? returns the rest place and the gap between the lips (> 0 inside it)"""
    s = 1 if x > 0 else 0; sg = 1. if s else -1.; ax = abs(x); fr = sst(-5., 45., y); lw = P[q_lipw]; mz = P[q_mz]
    m2 = sst(-6., 6., x)                                                                     # left and right numbers meet without a seam
    cx = P[q_cx] + (P[q_cx + 1] - P[q_cx]) * m2; cz = P[q_cz] + (P[q_cz + 1] - P[q_cz]) * m2; ck = P[q_cheek] + (P[q_cheek + 1] - P[q_cheek]) * m2
    bi = P[q_bin] + (P[q_bin + 1] - P[q_bin]) * m2; bo = P[q_bout] + (P[q_bout + 1] - P[q_bout]) * m2
    # brows
    if z > 0:
        f = sst(7., 17., z) * (1 - sst(30., 62., z)) * fr
        w = bi * g(ax - 9., 13.) + bo * g(ax - 42., 18.); z -= 5.5 * w * f; x += sg * P[q_knit] * 3.2 * g(ax - 11., 9.) * f * min(ax / 6, 1.); z += 1.6 * P[q_knit] * g(ax - 10., 9.) * f
        return x, y, z, -9.
    # cheek and corner
    w = g(ax - 36., 17.) * g(z + 25., 15.) * fr * (1 - sst(-10., -2., z)); z -= 4.6 * ck * w
    u = (ax / (lw * 1.55)) ** 2; w = 1.85 * (u * math.exp(1 - u)) ** 2.1 * math.exp(-((z - mz) / 18.) ** 2) * fr; x -= sg * 6. * cx * w; z -= 7.5 * cz * w; y += 3.4 * max(cx, 0.) * w
    # jaw: a hinge under the ear
    j = P[q_jaw]
    if j > 0:
        k = j * .30 * (1 - sst(-86., -34., z)) * sst(-30., 20., y); c, s_ = math.cos(k), math.sin(k); yy, zz = y - 2., z + 16.; y = 2. + yy * c - zz * s_; z = -16. + yy * s_ + zz * c
    gap = -9.; ax = abs(x)
    ap = P[q_apart]; 
    if (ap > 0 or j > 0) and z > mz - 50 and z < mz + 25 and y > 40:
        k = clamp(1 - (ax / (lw * .95)) ** 2, 0., 1.) ** .5; v = z - mline(ax, P); ou = (2.2 * ap + 5. * j) * k + 1e-4; ol = (3.0 * ap + 14. * j) * k + 1e-4
        if v > ou: v -= ou * math.exp(-(v - ou) / 14.) * (1 - sst(12., 24., v))
        elif v < -ol: v += ol * math.exp((v + ol) / 26.) * (1 - sst(24., 49., -v))
        else: gap = min(ou - v, v + ol) if P[q_seal] < .5 else -9.; v = v / 400.
        z = v + mline(ax, P)
    return x, y, z, gap
@njit(**J)
def mline(ax, P):
    q = ax / P[q_lipw]; return P[q_mz] - 1.0 * g(ax, 4.5) + .5 * g(q - .45, .25) - 1.2 * q * q * min(q, 1.4) * P[q_ck]
@njit(fastmath=True)
def head(X, Y, Z, P):
    x, y, z, gap = warp(X, Y, Z, P); ax = abs(x); age = P[q_age]; s = 1 if X > 0 else 0; ck = P[q_cheek + s]; sm = max(P[q_cz + s], 0.) * .6 + max(P[q_cx + s], 0.) * .4
    # the skull: a brain case, and a face lofted from its profile and its width
    d = ell(x, y + 8., z - 22., 74.5 - 3.5 * sst(20., 80., y), 97., P[q_chz])
    F, W, C, B, p = tab(P, TF, z), tab(P, TW, z), tab(P, TC, z), tab(P, TB, z), tab(P, TP, z); L = F - C if y > C else C - B; px, py = ax / W, abs(y - C) / L
    if y <= C: p = 2.
    q = (px ** p + py ** p) ** (1 / p) + 1e-6; a, b = (px / q) ** (p - 1) / W, (py / q) ** (p - 1) / L; f = (q - 1) / math.sqrt(a * a + b * b)
    f = smax(f, z - 52. , 40.); low = P[q_chinz]; f = smax(f, (low + .50 * (82. - y) - z) * .894, P[q_jawk]); d = smin(d, f, 16.)
    m = SKIN; ex = ax - P[q_ipd]
    if y > 20:
        # brow bone, socket, cheek
        d = smin(d, cap(math.sqrt(x * x + 30.), y, z, 9., 82., 15., 42., 66., 17., 5.5, 5.), 14.)
        d = smax(d, -ell(ex + .5, y - 91., z - 1., 20.5, P[q_sock], 14.5), 13.)
        d = smin(d, ell(ax - P[q_chx], y - 54., z - P[q_chkz], 17., 21.5 + P[q_cheekf], 15.), 24.)
        d = smin(d, ell(ax - 33., y - 55., z + 50., 17., 24. + P[q_cheekl], 20.), 22.)
        if ck > 0: d -= 4.6 * ck * g(ax - 36., 13.) * g(z + 24., 10.) * fr1(y)
        # the nose
        ty, tz, tr, w = P[q_ntipy], P[q_ntipz], P[q_ntipr], P[q_nw]
        n = cap(ax * .92, y, z, 0., P[q_nbr] - 7.5, 9., 0., ty - 4., tz + 6., P[q_nbw], P[q_nbw] + .6)
        n = smin(n, cap(x, y, z, 0., 66., 2., 0., 78., tz - 1., 9., 17.), 14.)                       # its flanks run out into the cheeks
        n = smin(n, ell(x, y - ty + tr, z - tz, tr * 1.08, tr, tr * .92), 7.)
        aw = P[q_ala]; al = ell(ax - w + aw * .85, y - ty + 17., z - tz + 3.5, aw, 9., aw * .98); n = smin(n, al, 5.5)
        n = smin(n, cap(x, y, z, 0., ty - tr, tz - 5., 0., P[q_subn], tz - 9.5, 3.4, 4.5), 5.)
        d = smin(d, n, 9.)
        no = ell(ax - w * .44, y - ty + 14.5, z - tz + 10.4 + .25 * (ax - w * .44), w * .24, 6., 2.0)
        if d < 8: d = smax(d, -no, 2.2)
        if no < .6: m = NOSTRIL
        # the lips: two rolls that meet
        if z < -36 and ax < 44:
            lw = P[q_lipw]; q = ax / lw; v = z - mline(ax, P); k = clamp(1 - q * q, 0., 1.); r = clamp((y - 62.) / 12., 0., 1.); pr = (1 - .35 * P[q_press]) * (1 - .24 * sm * min(P[q_apart], 1.))
            hu = P[q_lipu] * pr * (k ** .74) * (1 - .20 * g(ax, 3.) + .05 * g(ax - 6.5, 4.)) + .05; hl = P[q_lipl] * pr * clamp(1 - abs(q) ** 2.7, 0., 1.) ** .62 + .05; e = 0.; out = P[q_lipout] * pr
            # a roll: steep where the lips meet, long and soft where it goes into the skin
            if v >= 0: u = v / hu; e = out * (1.0 + .10 * g(ax, 5.)) * k ** .5 * (1 - math.exp(-u * 5.5)) * (1 - sst(.35, 2.1, u))
            else: u = -v / hl; e = out * 1.12 * k ** .5 * (1 - math.exp(-u * 5.)) * (1 - sst(.40, 1.75, u))
            if v >= 0: e += .22 * g(u - 1.05, .22) * k ** .5
            e -= 1.5 * g(v, .9) * clamp((1.12 - q) * 6, 0., 1.)                                   # the line itself
            cd = math.hypot(ax - lw * 1.05, v); e -= (1.2 + .9 * sm + .5 * age) * g(cd, 4.6)                  # corners are held in
            e -= .9 * g(ax, 3.4) * g(z - P[q_mz] - hu - 6.5, 5.); e += .45 * g(ax - 5.2, 2.6) * g(z - P[q_mz] - hu - 6., 6.)
            d -= e * r
            if m == SKIN and y > 62 and q < 1 and ((v >= 0 and v < hu) or (v < 0 and -v < hl)): m = LIP
        # what years do, and what a smile does
        fd = P[q_fold] + .75 * sm * (.35 + .65 * ck) * (.35 + .65 * age)
        if fd > 0 and z < -20:
            t = clamp((-32. - z) / 34., 0., 1.); xf = w + 1.5 + (P[q_lipw] + 7.5 - w) * t ** 1.15 + 3.0 * sm; k = xf - ax; env = sst(0., .16, t) * (1 - sst(.62, 1., t)) * fr1(y)
            d += env * fd * (1.5 * g(k, 3.4) - 1.0 * g(k + 7., 6.5))
        if P[q_jowl] > 0: d -= P[q_jowl] * (1.6 * math.exp(-((ax - 37.) / 10.) ** 2 - ((z + 80.) / 11.) ** 2) - .9 * g(seg(ax, z, 27., -69., 30., -86.)[0], 3.2)) * fr1(y)
    # ear
    a, b, c = ax - 70., y + 6., z + 8.
    if ln(a, b, c) < 55:
        c2 = c + .20 * b; b2 = b - .20 * c; q = ell(a - 3. + .32 * b2, b2, c2, 5.5, 17., 30.); q = smax(q, -ell(a - 10. + .3 * b2, b2 - 1., c2 - 4., 8., 10., 19.), 3.5); q = smin(q, cap(a, b2, c2, 2., 9., 2., 2., 8., -9., 3.5, 3.5), 4.); d = smin(d, q, 5.)
        if P[q_hair] < .5 and x < 0:                                                            # two cuffs on the rim, two rings in the lobe
            u = max(q - 1.5, min(abs(c2 - 13.), abs(c2 + 1.)) - 2.1, b2 + 5.)
            for i in range(2):
                e1, e2, e3 = a - 3. - 2.5 * i, b2 - 5. + 8. * i, c2 + 33. + 3.2 * i; ax1 = e1 * .45 + e2 * .89; rr = math.sqrt(max(e1 * e1 + e2 * e2 + e3 * e3 - ax1 * ax1, 0.)); u = min(u, math.hypot(rr - 7.5 - 2. * i, ax1) - 1.25)
            if u < d: d = u; m = METAL
    # eyes: a ball, and lids that are its own skin
    es = P[q_es]; ey = (y - 77.) / es + 15.5; ez = (Z - P[q_eyez]) / es; ex = (abs(X) - P[q_ipd]) / es; r = ln(ex, ey, ez)
    if r < 34 and ey > -4:
        zu, zl, zc = lids(ex, P, s); R = 14.5; op = P[q_up + s]
        lid = r - R - 1.5; bg = P[q_bag] + .5 * ck
        lid = smin(lid, ell(ex - 1., ey - 6., ez + 10., 13., 7.5, 5.5) + .3, 5.); d = smin(d, lid, 7.)
        k = clamp((20. - abs(ex - 1.5)) / 7., 0., 1.); v = ez - zc
        d += (1.25 * g(v, 1.15) - .5 * g(v - 3.2, 2.6)) * k * clamp(.25 + .75 * op, .2, 1.1)            # the fold over the eye
        if P[q_hood] > 0: d -= P[q_hood] * g(v - 3.2, 3.6) * g(ex - 7., 12.) * 1.6
        k = clamp((17. - abs(ex - 1.)) / 7., 0., 1.); v = ez - zl
        d -= k * bg * (1.1 * g(v + 4.2, 2.4) - .9 * g(v + 8.8 , 2.0))                                      # under it, a soft roll
        if age > 0 and ex > 14: 
            for i in range(3): d += age * (.22 + .5 * ck) * g(ez - 1. - (i - 1.1) * (2. + .32 * (ex - 14)), .8) * sst(15., 21., ex) * (1 - sst(21., 34., ex))
        A = max(ez - zu, zl - ez, abs(ex - .6) - 14.5); hol = max(A, 2. - ey)
        if hol < 4 and r < R + 6: d = smax(d, -hol, .9)
        cr = ell(ex + 13.6, ey - 5.4, ez + 1.1, 3.2, 4., 2.6)
        if cr < d and cr < r - R: d = cr; m = WET
        elif r - R < d:
            d = r - R; m = WHITE; sg = 1. if s else -1.; o = q_lgx + 2 * s; tx, tz = P[o] , P[o + 1]; ty = math.sqrt(max(1 - tx * tx - tz * tz, .01)); px, py, pz = sg * ex, ey, ez
            an = math.acos(clamp((px * tx + py * ty + pz * tz) / r, -1., 1.)) * R; ir = P[q_iris]
            if an < ir: m = RING if an > ir - .9 else (FLECK if an < ir * .66 else IRIS)
            if an < ir * (.43 + .14 * P[q_dull]): m = PUPIL
            
            gx = px - tx * R + 2.1; gz = pz - tz * R - 2.5
            if gx * gx + gz * gz < 1.9 * (1 - 2 * P[q_dull]) and an < ir + .5: m = GLINT
        elif m == SKIN and r < R + 5 and -13.2 < ex < 15.0:
            v = ez - zu; th = (.45 + 1.1 * sst(-12., 11., ex)) * sst(-14., -10., ex)
            if v > -1.6 and v < th and zu - zl > -30: m = LASH
        elif m == SKIN and 0 < ex - 14 < 4. and abs(ez - zu - .35 * (ex - 14)) < .8 * (1 - (ex - 14) / 4.): m = LASH
    if m == SKIN and z > 6 and y > 30:
        t = (ax - 11.5) / 37.
        if 0 < t < 1:
            zb = P[q_browz] + P[q_brarch] * math.sin(min(t * 1.35, 1.6)) - 6.2 * max(t - .62, 0.) ** 1.4; w = P[q_brw] * min(1., .62 + t * 1.8) * (1 - .60 * t * t)
            v = (z - zb) / w; w = 1 + .07 * math.sin(ax * 1.7 - z * 1.1) + .05 * math.sin(ax * 4.3 - z * 1.9 + 1.)
            if abs(v) < w * min(1., t * 9 + .3): m = BROW
            d -= .5 * g(v, .9) * min(1., t * 8) * min(1., (1 - t) * 6)
    if gap > -9:
        gy = Y - 66.; f = max(d, min(gap, gy)); 
        if f > d: d = f; m = MOUTH
        if gap > -1:
            q = math.hypot(X / 25.5, (Y - 58.) / 30.); te = max((q - 1) * 25., P[q_mz] - 1.2 - 2.8 * min(P[q_apart], 1.25) - .6 * g(abs(X) - 4., 4.) + .0045 * X * X - Z, Z - P[q_mz] - 14.)
            if te < d: d = te; m = TEETH
    return d, m
@njit(**J)
def fr1(y): return sst(30., 50., y)
@njit(**J)
def neck(x, y, z, P):
    """body space: it does not turn with the head"""
    r = P[q_neckr]; ax = abs(x); d = cap(x, y, z, P[q_nx] * .7, -20. + P[q_ny] * .5, -50., 0., -34., -190., r, r + 3.)
    d = smin(d, cap(ax, y, z, 40., -8., -55., 11., 14., -158., 9., 7.), 14.); d = smin(d, cap(ax, y, z, 10., -45., -150., 190., -50., -205., 34., 40.), 45.); d = smin(d, cap(ax, y, z, 12., 14., -172., 150., -6., -172., 8., 8.), 16.); return smin(d, ell(x, y + 40., z + 260., 160., 75., 100.), 30.)
# ---- people
def curves(prof, width, mid, back, pw):
    zz = ZT0 + ZTS * np.arange(NT); o = []
    for c in (prof, width, mid, back, pw):
        c = np.array(sorted(c), float); o.append(spline_filter1d(PchipInterpolator(c[:, 0], c[:, 1], extrapolate=False)(np.clip(zz, c[0, 0], c[-1, 0])), order=3, mode='nearest'))
    return np.concatenate(o)
MID = [(-120, 44), (-105, 44), (-85, 34), (-65, 22), (-40, 10), (0, 0), (70, 0)]
BACK = [(-120, 0), (-90, -4), (-60, -8), (-40, -20), (-20, -50), (0, -75), (70, -80)]
PW = [(-120, 2.), (-95, 2.05), (-75, 2.05), (-50, 2.15), (-20, 2.3), (20, 2.4), (70, 2.2)]
YOUNG = dict(age=0, eyeh=4.4, eyelo=5.2, eyez=0, crease=7.0, hood=.1, ipd=31.5, iris=6.7, nw=14., ntipy=103.5, ntipz=-28.5, ntipr=6.9, nbr=87, nbw=4.3, ala=5.0, lipw=21, lipu=7.2, lipl=9.2, lipout=4.8, mz=-55.5, chz=94, cheekf=1.6, chx=38, chkz=-26, fold=0, bag=.0, jowl=0, browz=17.4, brarch=1.6, brw=3.8, hair=0, jawk=24, neckr=41, chinz=-101.5, cheekl=5.5, subn=89, sock=14.5, ck=.8, es=1.29, smooth=.9)
YOUNG['_c'] = curves([(-120, 74), (-101.5, 76), (-94, 85), (-84, 88.5), (-72, 87), (-63, 89.5), (-52, 90.5), (-40, 88.5), (-25, 81), (-5, 79), (10, 85), (24, 90), (45, 84), (70, 69)],
                     [(-120, 13), (-104, 18), (-95, 28), (-83, 40), (-69, 50), (-54, 57.5), (-39, 62.5), (-20, 65.5), (0, 66), (25, 65), (70, 58)], MID, BACK, PW)
OLDER = dict(age=1, eyeh=4.6, eyelo=5.1, eyez=0, crease=7.8, hood=.45, ipd=32, iris=6.6, nw=18.5, ntipy=104.5, ntipz=-34, ntipr=9.4, nbr=85.5, nbw=5.0, ala=6.8, lipw=25.5, lipu=8.2, lipl=10.4, lipout=5.2, mz=-65, chz=91, cheekf=3., chx=42, chkz=-24, fold=.45, bag=.4, jowl=.5, browz=19.2, brarch=4.6, brw=2.3, hair=1, jawk=24, neckr=48, chinz=-113, cheekl=3., subn=91, sock=15.5, ck=.8, es=1.16, smooth=.8)
OLDER['_c'] = curves([(-120, 74), (-113, 77), (-104, 86), (-94, 91), (-82, 88), (-72, 91), (-61, 92), (-47, 89.5), (-28, 80), (-5, 78), (10, 85), (24, 90), (45, 84), (70, 69)],
                     [(-120, 16), (-113, 20), (-103, 31), (-90, 43), (-75, 53), (-60, 60), (-42, 66), (-20, 69), (0, 69), (25, 67), (70, 59)], MID, BACK, PW)
PEOPLE = dict(young=YOUNG, older=OLDER)
def rot(yaw, pitch, roll):
    a, b, c = np.radians([yaw, pitch, roll]); 
    Rz = np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]]); Rx = np.array([[1, 0, 0], [0, math.cos(b), math.sin(b)], [0, -math.sin(b), math.cos(b)]]); Ry = np.array([[math.cos(c), 0, math.sin(c)], [0, 1, 0], [-math.sin(c), 0, math.cos(c)]])
    return Rz @ Rx @ Ry                                                                     # columns: the head's axes in body space (yaw > 0: to the picture's right; pitch > 0: up)
PIV = np.array([0., -12., -62.])
def pose(who='young', yaw=0, pitch=0, roll=0, look=(0, 900, 0), follow=.55, **k):
    """every number that moves. A pair (left, right of the picture) or one number for both:
    up upper lid (0 shut, 1 open), low lower lid up, bin/bout inner/outer brow up, cheek, cx corner outward, cz corner up; single: apart lips, jaw, knit brows together, press lips.
    look: a point in body space, mm (y toward us). It is where the eyes are, whatever the head does."""
    P = np.zeros(N); I = PEOPLE[who]; A = rot(yaw, pitch, roll); at = PIV - A @ PIV; P[:3] = at; P[3:12] = A.T.ravel(); P[12:15] = look
    up = k.pop('up', 1.); up = np.array(up if np.ndim(up) else (up, up), float); l = A.T @ (np.array(look, float) - at)
    for s in (0, 1):
        e = np.array([(2 * s - 1) * I['ipd'], 61.5, I['eyez']]); v = l - e; v /= np.linalg.norm(v); v[0] = np.clip(v[0], -.62, .62); v[2] = np.clip(v[2], -.5, .4); P[q_lgx + 2 * s:q_lgx + 2 * s + 2] = v[0], v[2]
        up[s] += follow * v[2] * (1.3 if v[2] < 0 else 1.) * min(up[s], 1)                       # the upper lid rides on the ball
        P[q_low + s] += min(v[2], 0) * .9                                                          # and the lower one makes room
    P[q_up:q_up + 2] = np.clip(up, 0, 1.5)
    for n in ('low', 'bin', 'bout', 'cheek', 'cx', 'cz'):
        if n in k: P[globals()['q_' + n]:globals()['q_' + n] + 2] += np.array(k.pop(n)) * np.ones(2)
    for n in list(k): P[globals()['q_' + n]] = k.pop(n)
    P[q_nx:q_nx + 3] = A @ np.array([0, 0, 0.]) + at * .5
    for n in IN: P[globals()['q_' + n]] = I[n]
    P[I0:] = I['_c']; return P

@njit(**J)
def h1(i): v = math.sin(i * 91.7 + 13.1) * 43758.5453; return v - math.floor(v)
@njit(**J)
def slab(u):
    """ragged ends: each lock has its own length and a slanted cut. 0..1"""
    i = math.floor(u); f = u - i; a, b = h1(i), h1(i + 57.); return .75 * a + .55 * abs(f - .2 - .6 * b)
@njit(fastmath=True)
def hair(x, y, z, P):
    """head space. A blunt bob with a ragged fringe and one long lock, or a cloud"""
    if P[q_hair] < .5:
        L = P[q_lift]
        if L != 0: w = sst(30., -80., z); x *= 1 - .22 * L * w; y = y - .15 * L * w * (y + 14); z -= 34. * L * w
        yy = y + 12.; c = z - 18.; w = 1. + .10 * sst(10., -75., z); o = ell(x, yy, c, 88., 109., 107.) if c > 0 else ell(x, yy, 0., 88. * w, 109. * w, 107.)
        az = math.atan2(x + 5., yy); rr = math.hypot(x + 5., yy); st = math.sin(az * 17. + z * .012) * .6 + math.sin(az * 31. + 1.3 + z * .02) * .5 + math.sin(az * 7. + 2.); o -= st * 1.3 * sst(8., 60., rr)
        bot = -90. + 34. * slab(az * 6.) + .10 * y; o = smax(o, bot - z, 3.)
        fz = 20. + 26. * slab(x / 14. + .02 * z + .3 + .25 * math.sin(x * .09)) + 17. * g(x + 3., 7.) + .004 * x * x
        xl = 57. - 4. * (1 - sst(-60., 0., z)) if x > 0 else 62. + 30. * (1 - sst(2., 22., z + 22. * slab(az * 8.) - 14.)) - 12. * (1 - sst(-70., -40., z))     # her right ear is out
        yb = 8. if x > 0 else 8. - 34. * (1 - sst(2., 22., z + 22. * slab(az * 8.) - 14.))
        o = smax(o, -max((abs(x) - xl) * .9, yb - y, (z - fz) * .55), 2.5)
        # the long lock
        if x > 15:
            t = clamp((55. - z) / 205., 0., 1.); lx = 38. + 40. * math.sin(min(t * 2.1, 1.57)) - 26. * max(t - .5, 0.) * 2 + 2. * math.sin(z * .05); ly = 72. - 22. * t + 14 * math.sin(t * 3.1); wd = 11. * (1 - t ** 2.2) ** .7 * (.55 + .45 * min(t * 4, 1.)) + .2
            u = x - lx; v = y - ly + .5 * u; q = (math.hypot(u / wd, v / (wd * .55)) - 1) * wd * .5 - .7 * math.sin(u * 1.1 + 1.) ; o = min(o, max(q, z - 60., -150. - z) * .8)
        return o
    u, v, w = x + 9 * math.sin(z * .045), y + 9 * math.sin(x * .05 + 1), z + 9 * math.sin(y * .04 + x * .03)
    a, b, c = u * .115, v * .115, w * .115 + 1; q = math.sin(a) * math.cos(b) + math.sin(b) * math.cos(c) + math.sin(c) * math.cos(a); b = 1.7 * q + 1.5 * math.sin(x * .50 + 3.2 * math.sin(y * .17 + z * .05)) * math.sin(y * .47 + 1. + 3.2 * math.sin(z * .15 + x * .06)) * math.sin(z * .52 + 3.2 * math.sin(x * .16 + y * .05)); o = ell(x, y + 26., z - 40., 119., 116., 106.) - b
    op = ell(x, y - 92., z + 8., 65., 76., 74.); return smax(o, -op - 1.3 * b, 15.)
@njit(fastmath=True)
def cloth(x, y, z, P, dn):
    if P[q_hair] > .5: return max(dn - 3.2, z + 158. + .22 * y - .0006 * x * x)
    a = max(dn - 7., z + 105., 58. - math.hypot(x, y + 26.)); yy = y + 26.; r = math.hypot(x, yy); R = 66. + .42 * (z + 160.); top = -108. - .16 * (y + 20.) + (6. if x > 4 else 0.)       # a jacket with a high stiff collar, open in front
    q = max(abs(r - R) * .9 - 2.4, z - top, -190. - z); return min(a, max(q, 15. + .30 * (z + 165.) - abs(x + 4.) if y > 0 else -99.))
