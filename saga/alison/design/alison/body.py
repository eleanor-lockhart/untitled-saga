"""Alison standing. Her own axes, metres: x her right, y forward, z up from whatever she stands on. B holds the joints, H the head, two hands from saga/hand.py."""
from hair import *
import hand as HD
JACKET, TRIM, TROUSER, BOOT, MAGNET, NAIL, BELT, TOOL = 14, 15, 18, 19, 20, 28, 29, 30
BN = 64; TOTAL = 12 + BN + HN + 2 * HD.N                                                             # frame, joints, head, hands
def bend(a, b, la, lb, pole):
    a, b, p = [np.array(q, float) for q in (a, b, pole)]; v = b - a; d = min(np.linalg.norm(v), (la + lb) * .999); u = v / np.linalg.norm(v); b = a + u * d
    k = (la * la - lb * lb + d * d) / (2 * d); p = p - u * (p @ u); p /= np.linalg.norm(p); return a + u * k + p * math.sqrt(max(la * la - k * k, 0)), b
JN = ['ar', 'kr', 'hr', 'al', 'kl', 'hl', 'sr', 'er', 'wr', 'sl', 'el', 'wl', 'tr', 'tl']
def person(at, A, ankr, ankl, toer, toel, wrr, wrl, eyes, face=(0, 1, 0), roll=0., hr=None, hl=None, kr=(.3, 1, 0), kl=(-.3, 1, 0), er=(1, -.6, 0), el=(-1, -.6, 0), **kw):
    """at, A: where she stands and her axes in the world (rows). everything else in her own"""
    P = np.zeros(TOTAL); P[:3] = at; P[3:12] = A.ravel(); j = {}
    j['hr'], j['hl'] = np.array([.085, 0, 1.02]), np.array([-.085, 0, 1.02]); j['sr'], j['sl'] = np.array([.168, -.015, 1.515]), np.array([-.168, -.015, 1.515])
    j['kr'], j['ar'] = bend(j['hr'], ankr, .435, .435, kr); j['kl'], j['al'] = bend(j['hl'], ankl, .435, .435, kl)
    j['er'], j['wr'] = bend(j['sr'], wrr, .285, .255, er); j['el'], j['wl'] = bend(j['sl'], wrl, .285, .255, el); j['tr'], j['tl'] = [np.array([math.sin(math.radians(a)), math.cos(math.radians(a)), 0]) for a in (toer, toel)]
    for i, n in enumerate(JN): P[12 + 3 * i:15 + 3 * i] = j[n]
    e = A @ (np.array(eyes, float) - at); P[12 + BN:12 + BN + HN] = mk((0, .030, 1.752), axes(face, roll=roll), e, **kw)
    for k, (h, w, el_) in enumerate(((hr, 'wr', 'er'), (hl, 'wl', 'el'))):
        h = dict(h); f = h.pop('f', j[w] - j[el_]); P[12 + BN + HN + k * HD.N:12 + BN + HN + (k + 1) * HD.N] = HD.pose(at=j[w], f=f, right=k == 0, fore=j[el_] - j[w], forelen=.05, scale=.93, **h)
    return P, j
@njit(**J)
def lim(x, y, z, B, a, b, ra, rb): a = a * 3; b = b * 3; return cap(x, y, z, B[a], B[a + 1], B[a + 2], B[b], B[b + 1], B[b + 2], ra, rb)
@njit(**J)
def local(x, y, z, P):
    x -= P[0]; y -= P[1]; z -= P[2]; return x * P[3] + y * P[4] + z * P[5], x * P[6] + y * P[7] + z * P[8], x * P[9] + y * P[10] + z * P[11]
@njit(fastmath=True, cache=True)
def shoe(x, y, z, B, a, t):
    ax, ay, az = B[3 * a], B[3 * a + 1], B[3 * a + 2]; tx, ty = B[3 * t], B[3 * t + 1]; X = (x - ax) * ty - (y - ay) * tx; Y = (x - ax) * tx + (y - ay) * ty; Z = z
    d = cap(X, Y, Z, 0., -.012, .165, 0., .085, .070, .040, .034); d = smin(d, ell(X, Y - .135, Z - .052, .041, .078, .030), .03); d = smin(d, ell(X, Y + .022, Z - .135, .034, .040, .040), .02); d = max(d, .024 - Z)
    d = min(d, box(X, Y - .135, Z - .016, .042 - .10 * max(Y - .13, 0.), .078, .014, .006)); m = BOOT
    r = math.hypot(X, Y + .042); hh = clamp(Z / .125, 0., 1.); e = max(r - (.0125 + .030 * (1 - hh) ** 2.6 + .016 * hh ** 3), Z - .13, .004 - Z) * .8
    if e < d: d = e
    e = max(abs(r - .036) - .011, abs(Z - .010) - .010)                                                # the ring that holds
    if e < d: d = e; m = MAGNET
    e = max(abs(ln(X, Y, (Z - .020)) - .0) - 0.0, 9.)
    return d, m
@njit(fastmath=True, cache=True)
def body(x, y, z, P):
    """in her own axes"""
    B = P[12:12 + BN]; H = P[12 + BN:12 + BN + HN]; d = 1e9; m = SKIN
    # skin: the middle, the hands
    t = ell(x, y - .004, z - 1.375, .128, .088, .165); t = smin(t, ell(x, y - .006, z - 1.20, .101, .072, .13), .07); t = smin(t, ell(x, y + .006, z - 1.045, .150, .098, .115), .08); bare = t
    if abs(z - 1.2) < .12 and y > 0: t += .0045 * g1(x, .008) * clamp((z - 1.13) * 12, 0., 1.) + .010 * g1(math.hypot(x, (z - 1.155) * .7), .009) - .004 * g1(abs(x) - .042, .026)
    d = t
    # trousers, high in the waist, tight, and a boot to the knee
    q = min(lim(x, y, z, B, 2, 1, .083, .052), lim(x, y, z, B, 5, 4, .083, .052)); hip = smin(smin(ell(x, y + .008, z - 1.02, .158, .106, .115), ell(abs(x) - .068, y + .055, z - .985, .080, .070, .085), .05), q, .045); hip = min(hip, max(bare - .006, z - 1.115, .95 - z))
    q = min(lim(x, y, z, B, 1, 0, .050, .036), lim(x, y, z, B, 4, 3, .050, .036)); hip = smin(hip, q, .02)
    for a in (0, 3):
        k = a + 1; u = .32; q = ell(x - B[3 * k] * (1 - u) - B[3 * a] * u, y + .022 - B[3 * k + 1] * (1 - u) - B[3 * a + 1] * u, z - B[3 * k + 2] * (1 - u) - B[3 * a + 2] * u, .050, .054, .13); hip = smin(hip, q, .04)
    if hip < d: d = hip; m = TROUSER
    for a, t_ in ((0, 12), (3, 13)):
        k = a + 1; ax, ay, az = B[3 * a], B[3 * a + 1], B[3 * a + 2]; kx, ky, kz = B[3 * k], B[3 * k + 1], B[3 * k + 2]; ux, uy, uz = kx - ax, ky - ay, kz - az; L2 = ux * ux + uy * uy + uz * uz; t = ((x - ax) * ux + (y - ay) * uy + (z - az) * uz) / L2
        r = .043 + .020 * math.sin(clamp(t, 0., 1.) * 2.6) ** 2 + .010 * clamp((t - .80) * 5, 0., 1.); tt = clamp(t, 0., .93); q = ln(x - ax - ux * tt, y - ay - uy * tt + .012 * math.sin(tt * 3), z - az - uz * tt) - r; q = max(q, (t - .93) * math.sqrt(L2))
        w = .5 + t * 9; w = abs(w - math.floor(w) - .5)
        if .10 < t < .88: q -= .005 * clamp((w - .22) * 12, 0., 1.)
        if q < d: d = q; m = BOOT
        q, mm = shoe(x, y, z, B, a, t_)
        if q < d + .02:
            if q < d: m = mm
            d = smin(d, q, .02) if mm == BOOT else min(d, q)
    # belt, slung, with a case on it
    q = max(abs(hip) - .010, abs(z - 1.055 + .22 * x) - .020)
    if q < d: d = q; m = BELT
    q = box(x + .165, y - .02, z - .985, .030, .050, .062, .012)
    if q < d: d = q; m = BELT
    # jacket: stops under the ribs, sharp at the shoulder, sleeves to the wrist
    fl = clamp((1.52 - z) / .25, 0., 1.2); j = ell(x, y + .004, z - 1.43, .148 + .010 * fl, .108 + .010 * fl, .27); j = smin(j, cap(abs(x), y, z, .02, -.03, 1.575, .165, -.018, 1.530, .050, .052), .06); j = smin(j, ell(abs(x) - .060, y - .050, z - 1.385, .060, .046, .075), .08)
    j = max(j, 1.285 + .05 * clamp(-y * 8, -1., 1.) - z); j = max(j, -(ell(x, y - .004, z - 1.25, .140, .100, .075)))
    s = smin(cap(abs(x), y, z, .13, -.018, 1.555, .218, -.030, 1.578, .036, .016), cap(abs(x), y, z, .13, -.018, 1.545, .19, -.018, 1.53, .05, .05), .05); j = smin(j, s, .05)
    q = smin(min(lim(x, y, z, B, 6, 7, .053, .043), lim(x, y, z, B, 9, 10, .053, .043)), min(lim(x, y, z, B, 7, 8, .042, .032), lim(x, y, z, B, 10, 11, .042, .032)), .02); j = smin(j, q, .025)
    zz = abs(x + .035 + .10 * (z - 1.3)); mj = TRIM if (zz < .006 and y > .05) else JACKET                 # the closing runs crooked
    if j < d: d = j; m = mj
    # head and collar
    q = ln(x, y, z - 1.73) - .27
    if q < d:
        if q > .08: d = q
        else:
            X, Y, Z = tohead(x, y, z, H); q, mm = head(X, Y, Z, H); q *= S * .86; q = max(q, min(1.575 - z, math.hypot(x, y + .005) - .064))
            if q < d: d = q; m = mm
            r = math.hypot(x, y - .000); a = math.atan2(x, y); top = 1.628 - -.004 * math.cos(a) - .012 * math.sin(a); c = max(abs(r - .060 - .15 * max(z - 1.53, 0.)) - .004, z - top, 1.50 - z, .010 + .9 * max(z - 1.50, 0.) * .35 - abs(a) * r) * .8
            if c < d: d = c; m = TRIM if z > top - .008 else JACKET
    for k in (0, 1):
        o = 12 + BN + HN + k * HD.N; q, mm = HD.hand(x, y, z, P[o:o + HD.N])
        if q < d: d = q; m = NAIL if mm == 1 else (LINER if mm == 3 else SKIN)
    return d, m
@njit(fastmath=True)
def bphase(x, y, z, P, m):
    """x y z in her axes"""
    H = P[12 + BN:12 + BN + HN]
    if m in (LIP, BROW, LINER, WHITE, IRIS, PUPIL, FLECK, SCALP, STUD, SEAM) or (m == SKIN and z > 1.56): return hphase(x, y, z, H, m)
    if m == JACKET or m == TRIM: return z * 330 + 40 * abs(x)
    if m == TROUSER: return z * 330 + y * 120
    if m == BOOT: return z * 330 - y * 160
    return z * 330 + x * 40
