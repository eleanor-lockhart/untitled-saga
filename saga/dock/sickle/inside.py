"""Inside the old ship: a long low room like the inside of a horn, under the hood, with one slit; and somebody else's seat. Metres.

    X toward the slit (the slit is at X = 0, the room goes back to X = -14 and bends), Y to the left of whoever looks out, Z up from the floor.
    paint(cam, W, H, lamps=, hand=, figure=, seat=, outside=, layers=, ...) -> uint8         one engraved frame; layers: people from cast.py, put in by depth"""
import sys, os, math, pathlib, functools
import stage
from stage import *
import old; from props import handlamp
WALL, RIB, FLO, SEAT, FRONT, LAMPI, LAMPG, OUTS, BELT, BUCK = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9
RI = np.zeros((2 * FAM, 8), np.int64); NI = np.full(2 * FAM, 2, np.int64)
for m_, c_, w_ in ((WALL, [0, 1, 8, 9], [0, 1, 8, 14, 14]), (RIB, [0, 1, 8, 9], [0, 1, 8, 14, 15]), (FLO, [0, 1, 8, 9], [0, 1, 8, 14, 15]), (SEAT, [0, 1, 8, 9, 10], [0, 1, 8, 14, 15]), (FRONT, [0, 1, 8, 9], [0, 1, 8, 14, 15]), (LAMPI, [0, 1, 8], [0, 1, 8, 14]), (LAMPG, [15, 15], [15, 15]), (OUTS, [0, 1, 8, 9, 10], [0, 1, 8, 14, 15]), (BELT, [0, 0, 1, 8, 9], [0, 0, 1, 8, 14]), (BUCK, [0, 1, 8, 9, 10], [0, 1, 14, 15, 15])):
    for f_, r_ in ((0, c_), (FAM, w_)): RI[m_ + f_, :len(r_)] = r_; NI[m_ + f_] = len(r_)
for k_ in range(14): RI[MINI + k_] = stage.R[MINI + k_]; NI[MINI + k_] = stage.NR[MINI + k_]; RI[MINI + k_ + FAM] = stage.R[MINI + k_ + FAM]; NI[MINI + k_ + FAM] = stage.NR[MINI + k_ + FAM]
def ribs(x0, seed):
    """x, half as thick, how far it stands in, how it leans, how it wanders; and where a piece of it is gone (angle, half width)"""
    g = np.random.default_rng(seed); x = x0; o = []
    while x > -15.: o.append((x, g.uniform(.055, .12), g.uniform(.13, .34), g.uniform(-.10, .10), g.uniform(0, 6.3), g.uniform(0, 6.3), g.uniform(.12, .34) if g.random() < .3 else 0.)); x -= g.uniform(.62, 1.35)
    return np.array(o)
RB, RB2 = ribs(-1.45, 11), ribs(1.05, 5)
def bend(X, k=.030): return k * X * X
@njit(fastmath=True, cache=True)
def oval(y, z, a, b):
    k0 = math.sqrt((y / a) ** 2 + (z / b) ** 2); k1 = math.sqrt((y / (a * a)) ** 2 + (z / (b * b)) ** 2) + 1e-9; return k0 * (k0 - 1) / k1
@njit(fastmath=True, cache=True)
def slit(y, z, H): return max(abs(z - H[9] + .06 * y * y) - H[8] * math.sqrt(max(1. - (y / (H[7] * 1.05)) ** 4, 0.)), abs(y) - H[7])
@njit(fastmath=True, cache=True)
def hsh(i, j): q = math.sin(i * 127.1 + j * 311.7) * 43758.5453; return q - math.floor(q)
HEAD, NP_ = 24, 14; ROW_ = 10 + 7 * NP_                                                       # where the belts begin in H, points of each
# four old belts, in the seat's own axes (x the way it faces, y to its left, z up from the floor): where they go, which way their breadth lies; half as broad; where they hang from
BELTS = (([(-.268, -.052, 1.392), (-.246, -.062, 1.31), (-.244, -.068, 1.15), (-.236, -.066, 1.00), (-.176, -.046, .890), (-.01, .020, .834), (.13, .090, .866), (.272, .138, .872), (.338, .155, .79), (.348, .160, .64), (.336, .165, .47)], [(0, 1, 0), (0, 1, .1), (0, 1, 0), (0, 1, 0), (-.3, 1, 0), (-.5, 1, 0), (-.4, 1, 0), (-.2, 1, 0), (0, 1, 0), (.25, 1, 0), (.5, .9, 0)], .040, .80),
         ([(-.268, .052, 1.392), (-.246, .062, 1.31), (-.242, .072, 1.13), (-.228, .092, .985), (-.170, .124, .902), (-.05, .166, .884), (.07, .186, .882)], [(0, 1, 0), (0, 1, -.1), (0, 1, 0), (.1, 1, 0), (.4, 1, 0), (-.5, 1, .1), (-.6, 1, .2)], .040, .80),
         ([(-.235, -.110, .955), (-.180, -.190, 1.050), (-.115, -.262, 1.117), (-.088, -.316, 1.096), (-.082, -.334, 1.02), (-.078, -.338, .90), (-.084, -.334, .77), (-.074, -.338, .655)], [(1, .6, 0), (1, .5, 0), (1, .2, 0), (1, 0, 0), (1, 0, 0), (1, .05, 0), (1, .10, 0), (1, 0, 0)], .040, 1.02),
         ([(.125, -.235, .815), (.132, -.286, .797), (.134, -.306, .70), (.146, -.310, .52), (.134, -.304, .35), (.146, -.306, .24)], [(1, 0, 0), (1, 0, 0), (1, .1, 0), (.95, .3, 0), (.9, .45, 0), (.8, .6, 0)], .038, .76))
def belts():
    from scipy.interpolate import PchipInterpolator
    out = []
    for P, B, hw, top in BELTS:
        P, B = np.array(P, float), np.array(B, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; f = PchipInterpolator(l, P); q = f(np.linspace(0, l[-1], 400)); m = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t = np.interp(np.linspace(0, m[-1], NP_), m, np.linspace(0, l[-1], 400)); q = f(t); g = np.gradient(q, axis=0); g /= np.linalg.norm(g, axis=1, keepdims=True); w = PchipInterpolator(l, B)(t); w -= g * (w * g).sum(1, keepdims=True); w /= np.linalg.norm(w, axis=1, keepdims=True)
        c = (q.min(0) + q.max(0)) / 2; s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; out.append(np.r_[c, np.linalg.norm(q - c, axis=1).max() + hw + .05, hw, .0042, NP_, s_[-1], top, float(len(out) == 2), np.column_stack([q, w, s_]).ravel()])
    return np.concatenate(out)
@njit(fastmath=True, cache=True)
def belt(x, y, z, H, o):
    """a strip of old webbing -> distance, how far across it, how far along"""
    hw, th = H[o + 4], H[o + 5]; best = 1e9; bu = 0.; bs = 0.; h = max(H[o + 8] - z, 0.); x -= H[19] * h * h; y -= H[20] * h * h                       # what hangs can swing
    for i in range(NP_ - 1):
        a = o + 10 + 7 * i; dx, dy, dz = H[a + 7] - H[a], H[a + 8] - H[a + 1], H[a + 9] - H[a + 2]; px, py, pz = x - H[a], y - H[a + 1], z - H[a + 2]; l2 = dx * dx + dy * dy + dz * dz; r = (px * dx + py * dy + pz * dz) / l2; t = clamp(r, 0., 1.); px -= dx * t; py -= dy * t; pz -= dz * t; q2 = px * px + py * py + pz * pz
        if q2 > (best + hw + .02) ** 2: continue
        u = px * (H[a + 3] + (H[a + 10] - H[a + 3]) * t) + py * (H[a + 4] + (H[a + 11] - H[a + 4]) * t) + pz * (H[a + 5] + (H[a + 12] - H[a + 5]) * t); v = math.sqrt(max(q2 - u * u, 0.)); e = abs(u) - hw; f = v - th; d = math.sqrt(max(e, 0.) ** 2 + max(f, 0.) ** 2) + min(max(e, f), 0.)
        if d < best: best = d; bu = u; bs = H[a + 6] + r * math.sqrt(l2)
    e = bs - H[o + 7] + .085
    if e > 0 and best < .05 and H[o + 9] == 0:                                                               # its end has come apart into threads, no two of a length
        f = (bu + hw) / (2 * hw) * 7.; k = math.floor(f); g = f - k; best = max(best, e - .085 * (.25 + .75 * hsh(k + 3, o)), (.24 - min(g, 1 - g)) * hw * .28 if e > .012 else -1.)
    return best, bu, bs
TA, TB, TC, RA_, RB_ = math.radians(-13.), math.radians(3.), math.radians(114.), 2.077, .21                 # its back in side view: two arcs, a long one that leans back and a short one that comes forward over whoever sits there: the ship, small
PX, PZ = -.245, .80; QX, QZ = PX + RA_ * (math.cos(TA) - math.cos(TB)), PZ + RA_ * (math.sin(TB) - math.sin(TA)); AX, AZ, BX, BZ = PX + RA_ * math.cos(TA), PZ - RA_ * math.sin(TA), QX + RB_ * math.cos(TB), QZ - RB_ * math.sin(TB); EX, EZ = BX - RB_ * math.cos(TC), BZ + RB_ * math.sin(TC); SA_, SB_ = RA_ * (TB - TA), RA_ * (TB - TA) + RB_ * (TC - TB)
@njit(fastmath=True, cache=True)
def crook(x, y, z):
    """the back, one piece: narrow, thick where it bends, thin at its tip, which is broken. A channel is worn into the side one leans on"""
    u, v = x - BX, z - BZ; f = math.atan2(v, -u); beyond = 0.
    if f < TB and not (u > 0 and v < 0 and x > EX - .02 and z > EZ - .14): u, v = x - AX, z - AZ; f = math.atan2(v, -u); s = (f - TA) * RA_; n = RA_ - math.sqrt(u * u + v * v)
    elif f > TC or f < TB: a, b = x - EX, z - EZ; beyond = a * math.sin(TC) + b * math.cos(TC); n = a * math.cos(TC) - b * math.sin(TC); s = SB_
    else: s = SA_ + (f - TB) * RB_; n = RB_ - math.sqrt(u * u + v * v)
    c = clamp(s / SA_, 0., 1.); c = c * c * (3 - 2 * c); e = clamp((s - SA_ * .98) / (SB_ - SA_ * .98), 0., 1.); h = .030 + .015 * c - .029 * e * e * (3 - 2 * e) ** .5 + .0016 * math.sin(s * 74. + 2.2 * math.sin(s * 11.)) * (1 - e); w = .148 - .050 * c - .050 * e
    if n > 0: h -= .011 * max(1. - (y / w) ** 2, 0.) * (1 - .6 * e)
    a, b, c = abs(n) - h + .013, abs(y) - w + .013, max(s - SB_ + beyond, -s - .03) + .013 + .010 * math.sin(y * 70. + 1.) + .25 * y; return (math.sqrt(max(a, 0.) ** 2 + max(b, 0.) ** 2 + max(c, 0.) ** 2) + min(max(a, max(b, c)), 0.) - .013) * .86
@njit(fastmath=True, cache=True)
def seat(x, y, z, H):
    """somebody sat here for years, and it was not quite somebody like us. x: the way it faces. A foot like a horn, a pan worn hollow, a narrow back that rises and comes over like the ship they are in, two short rests; and four belts. -> distance, material"""
    m = SEAT; d = burin.smin(burin.cap(x, y, z, .03, 0., .05, .0, 0., .75, .140, .066), burin.cyl(x - .03, y, z - .030, .32, .030, .03), .14)
    up = .034 * (y / .25) ** 2 + .060 * clamp((-x - .08) / .16, 0., 1.) ** 2 - .040 * clamp((x - .17) / .13, 0., 1.) ** 2; q = burin.box(x - .035, y, z - .802 - up, .275, .252, .054, .045)
    a, b, c = (x + .005) / .215, (y - .014) / .185, (z - .912) / .092; k0 = math.sqrt(a * a + b * b + c * c); k1 = math.sqrt((a / .215) ** 2 + (b / .185) ** 2 + (c / .092) ** 2) + 1e-9; q = burin.smax(q, -(k0 * (k0 - 1) / k1), .018); d = burin.smin(d, q, .05)                                              # worn hollow, a little to one side
    if z > .70:
        d = burin.smin(d, crook(x, y, z), .040)
        ay = abs(y); q = burin.cap(x, ay, z, -.272, .120, 1.040, -.150, .272, 1.078, .021, .025); q = burin.smin(q, burin.cap(x, ay, z, -.150, .272, 1.078, .130, .292, 1.066, .026, .037), .03); q = min(q, burin.cap(x, ay, z, .070, .286, 1.050, .015, .232, .800, .017, .021)); d = burin.smin(d, q, .012)
    for k in range(4):
        o = HEAD + k * ROW_; q = ln(x - H[o], y - H[o + 1], z - H[o + 2]) - H[o + 3]
        if q > d or q > .25: d = min(d, max(q, .05)) if q > .25 else d; continue
        q, u, l = belt(x, y, z, H, o)
        if k == 2:                                                                         # and its buckle
            h = max(H[o + 8] - z, 0.); e = o + 10 + 7 * (NP_ - 1); a, b, c = x - H[19] * h * h - H[e], y - H[20] * h * h - H[e + 1], z - H[e + 2] + .030; e = max(abs(a) - .046, abs(c) - .034); r = min(ln(e, b, 0.), burin.cap(a, b, c, .0, .004, .034, .006, .010, -.040, .0045, .004) + .0075) - .0075
            if r < d: d = r; m = BUCK
        if q < d: d = q; m = BELT
    return d, m
@njit(fastmath=True, cache=True)
def crumbs(x, y, z):
    """what has fallen from the ceiling in all that time"""
    if z > .06: return z - .035
    i, j = math.floor(x / .19), math.floor(y / .19); h = hsh(i, j)
    if h < .52: return max(z, .03)
    r = .006 + .026 * (h - .52) ** 2 / .23; return max(ln(x - (i + .28 + .44 * hsh(i + 7, j)) * .19, (y - (j + .28 + .44 * hsh(i, j + 9)) * .19) * .8, (z - r * .4) * 1.3) - r, -1.) * .75
@njit(fastmath=True, cache=True)
def room(x, y, z, RB, H):
    """H: 0-2 the lamp in somebody's hand, 3 how far its sleeve is down, 4 is there one; 5 seat there?, 6 its x, 16 its y, 17 the way it faces; 7 8 9 the slit: half as wide, half as high, how high; 10 the inner side of the wall it is in, 13 is there that wall; 11 how the room bends; 12 how high the floor is; 14 where another slit is, in the side wall; 15 is there dust; 18 where the worn mark goes"""
    yy = y - H[11] * x * x; w = -oval(yy, z - .98, 2.02, 1.46); d = w * .9; m = WALL; f = 9.; sl = 9.
    if H[14] != 0.: sl = max(max(abs(x - H[14]) - 1.02, abs(z - 1.42 + .16 * (x - H[14]) ** 2) - .31), 1.15 - yy); d = max(d, -sl)
    if w < 0. and H[14] != 0.: d = max(d, oval(yy, z - .98, 2.36, 1.80))                                  # out there is the hall
    if H[14] != 0. and sl < .6 and w < .6:
        q = math.hypot(max(abs(sl - .055) - .035, 0.), max(abs(w - .02) - .055, 0.)) - .018                             # its edge stands up a little, and is worn
        if yy > 1. and q < d: d = q * .9; m = RIB
    for k in range(RB.shape[0]):
        r = RB[k]
        if abs(x - r[0]) > .86: continue
        if f > 8.: f = math.atan2(z - 1., yy)
        dx = x - r[0] - .10 * math.sin(f * 2. + r[4]) - r[3] * (z - 1.)
        if abs(dx) > .6: continue
        g = abs(f - r[5]); g = min(g, abs(g - 6.2832)); in_ = r[2] * (1. + .16 * math.sin(f * 3. + r[4]) + .05 * math.sin(f * 11. + r[5])); 
        if r[6] > 0: in_ *= clamp((g - r[6]) / .05 + .06, .06, 1.)                       # a piece of it is gone
        if H[14] != 0. and yy > .4: in_ *= clamp((abs(r[0] - H[14]) - 1.05) / .5, .12, 1.)                     # no rib stands in front of the slit
        a, b = abs(dx) - r[1] + .035, w - in_ + .035; q = min(max(a, b), 0.) + math.sqrt(max(a, 0.) ** 2 + max(b, 0.) ** 2) - .035; q = max(q, -sl)
        if q < d: d = q * .9; m = RIB
    zf = z - H[12]
    if zf > .45: h = zf - .08; g0 = 0.
    else: g0 = .20 * math.sin(x * .55) + H[18] * clamp((x + 7.) / 2.4, 0., 1.); h = zf + .045 * math.exp(-((yy - g0) / .20) ** 2) * (1. + .5 * math.sin(x * 9.))
    if H[15] > 0 and zf <= .45: h = min(h + H[15] * .0036 * (math.sin(x * 23. + 2. * math.sin(y * 17.)) + math.sin(y * 31. + x * 9.)), crumbs(x, y, zf + .045 * math.exp(-((yy - g0) / .20) ** 2)))
    if h < d: d = h; m = FLO
    if H[13] > 0 and x > H[10] - 1.2:
        c = .10 * yy * yy + .10 * (z - 1.3) ** 2; xm, hw = (.31 + H[10]) / 2, (.31 - H[10]) / 2; q = max(abs(x - xm + c) - hw, -slit(y, z, H))
        if x > .33 - c: d = max(d, .3)
        if q < d: d = q * .9; m = FRONT
    if H[5] > 0:
        a, b = x - H[6], y - H[16]; q = ln(a, b, z - H[12] - .82) - .98; k = SEAT
        if q < .15: c, s = math.cos(H[17]), math.sin(H[17]); q, k = seat(a * c + b * s, b * c - a * s, z - H[12], H)
        if q < d: d = q; m = k
    if H[4] > 0:
        q = ln(x - H[0], y - H[1], z - H[2]) - .26
        if q < .06: q, k = handlamp(x - H[0], y - H[1], z - H[2], H[3])
        else: k = 0
        if q < d: d = q; m = LAMPI + k
    return d, m
@njit(fastmath=True, cache=True)
def line(x, y, z, nx, ny, nz, m, H):
    yy = y - H[11] * x * x; f = math.atan2(z - .98, yy)
    if m == WALL: return (x + .04 * math.sin(f * 3. + x)) * 40.
    if m == RIB: return (f * 1.8 if abs(nx) < .72 else math.hypot(yy, (z - .98) * 1.3)) * 40.
    if m == FLO: return (x + .05 * math.sin(yy * 4.)) * 40.
    if m == BELT:
        a, b = x - H[6], y - H[16]; c, s = math.cos(H[17]), math.sin(H[17]); a, b = a * c + b * s, b * c - a * s; q = 1e9; u = 0.
        for k in range(4):
            r, e, l = belt(a, b, z - H[12], H, HEAD + k * ROW_)
            if r < q: q = r; u = e
        return u * 420.
    if m == SEAT: return (z + .22 * (x - H[6]) + .15 * (y - H[16])) * 90.
    if m == FRONT: return (math.hypot(y * .55, z - H[9]) if abs(nx) > .6 else x) * 44.
    return z * 160.
@njit(fastmath=True, cache=True)
def ray(i, j, W, H, C, HL):
    """the way one sample looks, and how far it can go"""
    sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; mm = C[12]; dx = C[3] * mm + C[6] * sx + C[9] * sy; dy = C[4] * mm + C[7] * sx + C[10] * sy; dz = C[5] * mm + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; end = 40.
    if dx > .02 and HL[13] > 0: end = (.75 - C[0]) / dx                                    # out through the slit
    if HL[14] != 0. and dy > .02: end = min(end, 9.)
    return dx, dy, dz, end
@njit(fastmath=True, cache=True)
def shade_in(x, y, z, t, m, kind, pix, RB, HL, MP, L, A):
    """one place: the way it faces, its own light, the lamps' light"""
    e = max(2e-4, t * pix * 1.3); oc = 1.
    if kind == 0:
        f0 = room(x + e, y - e, z - e, RB, HL)[0]; f1 = room(x - e, y - e, z + e, RB, HL)[0]; f2 = room(x - e, y + e, z - e, RB, HL)[0]; f3 = room(x + e, y + e, z + e, RB, HL)[0]
    else: f0 = mini(x + e, y - e, z - e, MP)[0]; f1 = mini(x - e, y - e, z + e, MP)[0]; f2 = mini(x - e, y + e, z - e, MP)[0]; f3 = mini(x + e, y + e, z + e, MP)[0]
    nx, ny, nz = f0 - f1 - f2 + f3, -f0 - f1 + f2 + f3, -f0 + f1 - f2 + f3; g = ln(nx, ny, nz) + 1e-12; nx /= g; ny /= g; nz /= g
    if kind == 0:
        g = 1.; o = 0.
        for h in range(1, 4): hh = .07 * h * h; o += max(hh - room(x + nx * hh, y + ny * hh, z + nz * hh, RB, HL)[0], 0.) / hh * g; g *= .7
        oc = clamp(1 - .5 * o, .12, 1.)
    t0 = A[4] * oc + A[3] * max(nx * A[0] + ny * A[1] + nz * A[2], 0.) * oc; t1 = 0.; rx, ry, rz = x + nx * e * 3, y + ny * e * 3, z + nz * e * 3
    for l in range(L.shape[0]):
        q_ = L[l]; pw = q_[3] * (max(q_[5], q_[7]) if kind == 0 and (m == SEAT or m == BELT or m == BUCK) else q_[5 + kind])          # planes=0, mini=1: a light for the seat alone
        if pw <= 0: continue
        lx, ly, lz = q_[0] - x, q_[1] - y, q_[2] - z; D = ln(lx, ly, lz) + 1e-9; lx /= D; ly /= D; lz /= D; nl = nx * lx + ny * ly + nz * lz
        if nl <= 0: continue
        v = pw * nl / (1. + (D / q_[4]) ** 2)
        if v < .008: continue
        s = max(.012, 4 * e); sh = 1.
        for _ in range(80):
            if s > D - q_[8]: break
            d, mk = room(rx + lx * s, ry + ly * s, rz + lz * s, RB, HL)
            if mk == LAMPI or mk == LAMPG: s += max(d, .03); continue
            if d < .0015: sh = 0.; break
            sh = min(sh, q_[9] * d / s); s += max(d * .9, .008)
            if sh < .01: sh = 0.; break
        v *= clamp(sh, 0., 1.)
        if v > 0 and MP[60] > 0: v *= shade_mini(MP, rx, ry, rz, lx, ly, lz, D)
        t1 += v * (.4 + .6 * oc)
    if kind == 0: t1 *= (.50 + .75 * clamp((z - HL[12] - .66) / .12, 0., 1.)) if m == SEAT or m == BELT or m == BUCK else A[6]                        # the pan and the back first; the rest is darker
    return nx, ny, nz, t0, t1
@njit(parallel=True, fastmath=True, cache=True)
def trace_in(W, H, C, RB, HL, MP, L, A):
    """A: 0-2 the way the cold light comes from, 3 its strength, 4 what there is everywhere, 5 how pale it is outside. A thick ray goes first for every 8 x 8 samples and says how far all of them are free; then every sample finds its own place; and 2 x 2 samples that lie on one thing are lit once"""
    M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float64); G = np.full((H, W), -1., np.float32); Z = np.full((H, W), 1e9, np.float32); K = np.zeros((H, W), np.int8); ex, ey, ez = C[0], C[1], C[2]; pix = 1. / (C[12] * W); B = 8; HB, WB = (H + B - 1) // B, (W + B - 1) // B; S = np.zeros((HB, WB)); wide = .7072 * B * pix * 1.02
    for bj in prange(HB):
        for bi in range(WB):
            dx, dy, dz, end = ray(bi * B + B / 2 - .5, bj * B + B / 2 - .5, W, H, C, HL); t = .03; end = max(end, 9.) if HL[13] == 0 else end + .5
            for _ in range(160):
                d, mk = room(ex + dx * t, ey + dy * t, ez + dz * t, RB, HL); q = (t + d * .84) / (1. + wide) - t
                if q < .0015 or t > end: break
                t += q
            S[bj, bi] = t
    for j in prange(H):
        for i in range(W):
            dx, dy, dz, end = ray(i, j, W, H, C, HL); t = S[j // B, i // B]; m = -1; kind = 0
            for _ in range(280):
                if t > end: break
                d, mk = room(ex + dx * t, ey + dy * t, ez + dz * t, RB, HL)
                if d < .45 * pix * t + 1e-5: m = mk; break
                t += d * .84
            if MP[60] == 1:
                cx, cy, cz = MP[0] - ex, MP[1] - ey, MP[2] + .95 - ez; b = cx * dx + cy * dy + cz * dz; g = b * b - (cx * cx + cy * cy + cz * cz - 1.82)
                if g > 0:
                    g = math.sqrt(g); s = max(b - g, .02); e = min(b + g, t if m >= 0 else 1e9)
                    for _ in range(200):
                        if s > e: break
                        d, mk = mini(ex + dx * s, ey + dy * s, ez + dz * s, MP)
                        if d < .4 * pix * s + 1e-5: t = s; kind = 2; m = mk; break
                        s += d * .86
            M[j, i] = m; K[j, i] = kind
            if m >= 0: Z[j, i] = t
            elif A[5] > 0 and (dx > 0 and HL[13] > 0 or HL[14] != 0. and dy > 0 and oval(ey + dy * t - HL[11] * (ex + dx * t) ** 2, ez + dz * t - .98, 2.36, 1.80) > 0):                                                      # the hall outside, folded, a long way off
                if HL[13] > 0: a, b = dy / dx, dz / dx; q = a * 1.3 + b * .7 + .13; r = a * .5 - b * 1.6 + .30; s = -a * 1.1 + b * .4 - .22; g = max(0., 1. - abs(q) * 2.2) * .9 if q > 0 else max(0., .30 + q * .5); g = max(g * (1. if r > 0 else .35), (.55 - s * 1.2) * (s > 0) * (s < .45))
                else: g = (1.55 - ey) / dy; a, b = ex + dx * g - HL[14], ez + dz * g - 1.42; q = a * .55 + b * 1.25 + .05; r = .8 * a - .5 * b; g = .95 - .55 * q if q > 0 else .42 + .25 * a; q *= .16; r *= .16        # through the slit in the side wall: two leaves of it and the crease between them
                K[j, i] = 9; M[j, i] = OUTS; T[j, i] = A[5] * clamp(g, 0., 1.); F[j, i] = (q if q > 0 else r) * 260.; Z[j, i] = 60.
    for bj in prange((H + 1) // 2):
        for bi in range((W + 1) // 2):
            j0, i0 = bj * 2, bi * 2; j1, i1 = min(j0 + 2, H), min(i0 + 2, W); m = M[j0, i0]; k = K[j0, i0]; lo = hi = Z[j0, i0]; one = m >= 0
            for j in range(j0, j1):
                for i in range(i0, i1): one = one and M[j, i] == m and K[j, i] == k; lo = min(lo, Z[j, i]); hi = max(hi, Z[j, i])
            one = one and hi - lo < 6. * pix * lo; have = False; nx = ny = nz = t0 = t1 = 0.
            for j in range(j0, j1):
                for i in range(i0, i1):
                    m = M[j, i]; k = K[j, i]
                    if m < 0 or k == 9: continue
                    if k == 0 and m == LAMPG: M[j, i] = LAMPG + FAM; T[j, i] = 1.; continue
                    if k == 2 and m == 13: M[j, i] = MINI + 13 + FAM; T[j, i] = 1.; continue
                    dx, dy, dz, end = ray(i, j, W, H, C, HL); t = Z[j, i]; x, y, z = ex + dx * t, ey + dy * t, ez + dz * t
                    if not one: nx, ny, nz, t0, t1 = shade_in(x, y, z, t, m, k, pix, RB, HL, MP, L, A)
                    elif not have:
                        dx, dy, dz, end = ray(i0 + .5, j0 + .5, W, H, C, HL); q = (lo + hi) / 2; nx, ny, nz, t0, t1 = shade_in(ex + dx * q, ey + dy * q, ez + dz * q, q, m, k, pix, RB, HL, MP, L, A); have = True
                    if k == 0: F[j, i] = line(x, y, z, nx, ny, nz, m, HL)
                    else: F[j, i] = (z if m != 9 and m != 7 else z + x) * 150.; m += MINI
                    fam = t1 > t0; M[j, i] = m + (FAM if fam else 0); T[j, i] = (t1 + .3 * t0) if fam else (t0 + .3 * t1)
    return M, T, F, G, Z
belts_ = functools.lru_cache(None)(belts)
def paint(cam, W, H, lamps=(), hand=None, sleeve=0., figure=None, shadow_only=False, seat=None, slit=(1.95, .43, 1.46), wall=-.0, front=True, side=0., curve=.030, floor=0., dust=0., mark=0., sway=(0., 0.), dim=1., cold=(.9, .1, .2), strength=0., amb=.0, outside=0., layers=(), ss=2, pitch=5.6, gap=.08, after=None):
    """lamps: rows of stage.lamp(...); hand: where the glass of the lamp in somebody's hand is (it is drawn), sleeve 0 open .. 1 shut; figure: props.stance (shadow_only: only its shadow); seat: (x, y, the way it faces in degrees) or None; slit: half as wide, half as high, how high; wall: how far in the wall with the slit goes; front: is there that wall; side: where along the room there is another slit, in the wall on the +Y side; curve: how the room bends; outside: how pale the hall is beyond the slit; sway: how far what hangs from the seat has swung (metres at a metre below, in its own axes); dim: how much of the lamps' light the room takes, against the seat; layers: from cast.person / cast.close"""
    w, h = W * ss, H * ss; HL = np.zeros(HEAD + 4 * ROW_); MP = np.zeros(64); HL[7:10] = slit; HL[10] = wall; HL[11] = curve; HL[12] = floor; HL[13] = front; HL[14] = side; HL[15] = dust; HL[18] = mark
    if hand is not None: HL[:5] = (*hand, sleeve, 1.)
    if seat is not None: HL[5:7] = 1., seat[0]; HL[16:18] = seat[1], math.radians(seat[2]); HL[19:21] = sway; HL[HEAD:] = belts_()
    if figure is not None: MP[:len(figure)] = figure; MP[60] = 2 if shadow_only else 1
    L = np.array(lamps, float) if len(lamps) else np.zeros((0, 15)); M, T, F, G, Z = trace_in(w, h, cam.row(), RB if front else RB2, HL, MP, L, np.array([*unit(cold), strength, amb, outside, dim], float))
    img = engrave(M, T, F, G, np.full(M.shape, -1, np.int8), RI, NI, np.ones(2 * FAM, np.int64), pitch * ss * W / 1280, gap, LIN)
    for q in layers: k = q.Z < Z; img[k] = q.img[k]; Z[k] = q.Z[k]
    if after: after(img, Z, w, h)
    return burin.down(img, ss)
