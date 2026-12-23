"""Inserts out of parts (a copy of the last film's things/kitbag.py): one scene for all of them, so it is compiled once. A shot is a list of things: part(KIND, at, fwd, up, scale, a, b, c, e), hands, and lights.   shoot(...) -> a finished frame, or the registers' float picture to draw into."""
import math, numpy as np, cv2, burin, hand as HD, arms, niche, fast; fast.on()
from numba import njit
from burin import Cam, light, ln, clamp, smin, smax, ell, cap, box, cyl
from arms import tor, cyx
ION, PLASMA, RIFLE, BATON, INHALER, TAG, SCREW, PLATE, BOOT, TABLET, KNOB, KEY, BULB, TUBE, LIMB, HOLSTER, BALL, TORUS, WALL, GRATE, SLIT, CORD, CRATE, SPANNER, NICHE = range(25)
# materials: 0..4 her hand, 5..9 the navigator's, 10..21 arms, then these
WALLM, FLOORM, LEATHER, TRIM, SCREEN, LAMPE, LAMPC, LAMPOFF, REDCORD, BOOTM = range(22, 32)
NI = 40                                                                                 # the hiding place's materials begin here (common/niche.py)
RA = np.zeros((272, 8), np.int64); NR = np.full(272, 2, np.int64); OWN = np.ones(272, np.int64)      # (from 176 on: a real head, act5.py)
def ramp(m, r, own=1): RA[m] = 0; RA[m, :len(r)] = r; NR[m] = len(r); OWN[m] = own
for m, r in {0: [0, 2, 3, 9, 10], 1: [0, 0, 1, 2], 2: [0, 1, 2, 8], 3: [0, 1, 2], 4: [2, 3, 9, 10], 5: [0, 2, 14, 14, 15], 6: [2, 14, 9, 10], 7: [0, 1, 2, 8], 8: [0, 1, 2], 9: [0, 2, 14, 14, 15], WALLM: [0, 1, 2, 3], FLOORM: [0, 1, 2, 8, 9], LEATHER: [0, 0, 1, 2, 3], TRIM: [0, 1, 8, 9, 10], SCREEN: [0, 1], LAMPE: [13, 14, 15], LAMPC: [11, 12, 10], LAMPOFF: [0, 1, 2], REDCORD: [0, 13, 13], BOOTM: [0, 1, 2, 3, 9], 32: [0, 1, 2, 3, 9], 37: [1, 9]}.items(): ramp(m, r)
for m, r in arms.RAMPS.items(): ramp(10 + m, r)
OWN[[5, 10, 11, 17, TRIM, BOOTM]] = 0; RA[NI:64], NR[NI:64], OWN[NI:64] = niche.tables()
S = 20                                                                                 # numbers a part: 13 of its place, kind, four of its own, a radius, material
def part(kind, at, fwd=(1, 0, 0), up=(0, 0, 1), scale=1., a=0., b=0., c=0., e=0., r=1., m=-1): return np.concatenate([arms.put(at, fwd, up, scale), [kind, a, b, c, e, r * scale, m]])
@njit(fastmath=True)
def one(k, x, y, z, a, b, c, e, mm, P):
    if k == 24:                                                                         # (all of the hiding place: its state is the end of P). a > 0: it has no back, so that one can stand far inside it
        if a > 0 and y > .40: return min(min(.188 - abs(x), .188 - abs(z)), y - .36 + .0 * x), 40 + niche.HOLE
        d, m = niche.sdf(x, y, z, P, P.shape[0] - 40); return d, m + 40
    if k == 0: d, m = arms.ion(x, y, z, a, b, c); return d, m + 10
    if k == 1: d, m = arms.plasma(x, y, z, a); return d, m + 10
    if k == 2: d, m = arms.rifle(x, y, z, a); return d, m + 10
    if k == 3: d, m = arms.baton(x, y, z, a); return d, (m + 10 if m != 4 or b > 0 else 10)
    if k == 4:
        d, m = arms.inhaler(x, y, z)
        if m == 6 and d < .002:
            i = arms.dot(x, z)
            if i >= 0: return d, (LAMPE if i < a else LAMPOFF)
        return d, m + 10
    if k == 5: d, m = arms.tag(x, y, z, a); return d, m + 10
    if k == 6:                                                                          # a screw, its head looks along +x, turned by its own axes
        d = cyx(x, y, z, .011, .0045, .0015); d = max(d, -box(x - .006, y, z, .0045, .0125, .0022, .0002)); q = cyx(x + .024, y, z, .0050 + .0008 * math.sin(x * 2600.), .022, .001); return min(d, q), 10
    if k == 7: return box(x, y, z, a, b, c, e), int(mm)                                 # any plate
    if k == 8:                                                                          # a tall boot: the sole at z = 0, toe +x
        d = cap(x, y, z, -.040, 0, .20, -.050, 0, .50, .046, .064); d = smin(d, cap(x, y, z, -.036, 0, .150, .075, 0, .074, .043, .034), .045); d = smin(d, ell(x - .105, y, z - .066, .060, .043, .034), .03); m = BOOTM
        q = max(box(x - .105, y, z - .019, .076, .049, .019, .007), -box(x - .105, abs(y) - .05, z - .006, .090, .004, .016, .001)); u = (x - .03) / .022; u = abs(u - math.floor(u) - .5) * .022; q = max(q, -max(u - .003, z - .012)); q *= .8
        if q < d: d = q; m = 11
        t = clamp((z - .012) / .10, 0., 1.); q = box(x + .052 + .006 * t, y, z - .063, .029 + .006 * t, .034 + .003 * t, .055, .004) * .95
        if q < d: d = q; m = TRIM
        q = box(x + .052, y, z - .005, .031, .036, .005, .002)
        if q < d: d = q; m = (LAMPC if a > .5 else 10)
        for i in range(3):
            h = .19 + .085 * i; q = max(abs(cap(x, y, z, -.040, 0, .20, -.050, 0, .50, .050, .068)) - .003, abs(z - h - x * .10) - .010); q = min(q, max(box(x - .018, y + .0, z - h - .002, .012, .020, .015, .003), -1.)) if i > 5 else q
            if q < d: d = q; m = 11
            q = box(x + .012 - .012 * i * .3, abs(y) - .050 - .003 * i, z - h, .014, .006, .016, .003)
            if q < d: d = q; m = TRIM
        return d, m
    if k == 9:                                                                          # a tablet: looks along +y, long along x
        d = box(x, y, z, .150, .0075, .098, .007); m = 11; q = box(x, y - .004, z, .136, .0040, .084, .002)
        if q < d + .0004: d = min(d, q); m = SCREEN
        for s in (-1, 1):
            q = box(x - s * .150, y, z - s * .098 * 0, .010, .010, .030, .004)
            if q < d: d = q; m = 10
        return d, m
    if k == 10:                                                                         # a dial: looks along +x; its pointer at +z
        d = cyx(x - .010, y, z, .036, .010, .004) ; t = math.atan2(z, y) * 12; d += .0010 * math.sin(t) if d < .01 else 0.; q = box(x - .024, y, z - .010, .012, .0065, .026, .004); m = 11
        if q < d: d = q; m = 10
        q = box(x - .036, y, z - .022, .0022, .0030, .010, .001)
        if q < d: d = q; m = LAMPE
        return d, m
    if k == 11:                                                                         # a key: goes in along -x, bow at +x, in the x z plane
        d = cyx(x - .010, y, z, .0044, .034, .001); q = math.hypot(math.hypot(x - .066, z) - .021, y) - .0048; q = min(q, box(x - .040, y, z, .004, .009, .009, .002)); return min(d, q), 10
    if k == 12: d = cyx(x, y, z, .0115, .006, .002); q = ell(x - .005, y, z, .010, .0090, .0090); return (q, int(mm)) if q < d else (d, 11)
    if k == 13: return cyx(x, y, z, a, b, c), int(mm)
    if k == 14:                                                                         # a limb; e: how deep the folds of its sleeve are
        d = cap(x, y, z, -c, 0, 0, c, 0, 0, a, b)
        if e > 0 and d < .02: an = math.atan2(z, y); d = (d - e * (.62 * math.sin(x * 118. + 1.9 * math.sin(an + x * 17.) + an * 2) + .38 * math.sin(x * 47. - an * 3 + 1.))) * .72
        return d, int(mm)
    if k == 15:                                                                         # an open holster on a hip: the mouth up (+z), its front (-y) open down to a cup at the foot
        d = max(box(x, y, z, .034, .026, .080, .012), -box(x, y, z - .02, .026, .018, .080, .008)); d = max(d, -box(x, y + .030, z - .02, .021, .026, .070, .006)); m = LEATHER; q = max(box(x, y, z - .070, .037, .029, .006, .008), -box(x, y + .012, z - .070, .0255, .030, .05, .004))
        if q < d: d = q; m = TRIM
        return d, m
    if k == 16: return ln(x, y, z) - a, int(mm)
    if k == 17: return tor(x, y, z, a, b), int(mm)
    if k == 18:                                                                         # a wall of the ship: looks along +y, seams every c, relief
        u = x / .62; v = z / .44; fu, fv = abs(u - math.floor(u) - .5) * .62, abs(v - math.floor(v) - .5) * .44; e1 = max(fu - .300, fv - .210); d = y + .010 * clamp(e1 * 220 + 1, 0., 1.); q = abs(x - .62 * math.floor(u) - .31); q = z / .055
        if a > .5 and int(math.floor(u) + 2 * math.floor(v)) % 3 == 0 and fu < .22 and fv < .14: d += .006 * clamp(math.sin(z * 190.) * 3, 0., 1.)
        if b > 0: d = max(d, -box(x, y, z, b, c, e, .012))                              # a hole in it
        return d * .8, int(mm)
    if k == 19:                                                                         # a floor of plates with treads: looks along +z
        u = (x + y) / .058; v = (x - y) / .058; iu, iv = math.floor(u), math.floor(v); fu, fv = (u - iu - .5) * .058, (v - iv - .5) * .058
        s = 1 if int(iu + iv) % 2 == 0 else 0; q = math.hypot(max(abs(fu) - .018, 0.), fv) if s else math.hypot(fu, max(abs(fv) - .018, 0.)); d = z - .0045 * clamp((.0065 - q) * 400, 0., 1.)
        w = abs(x / .9 - math.floor(x / .9) - .5) * .9; d += .012 * clamp((w - .444) * 400, 0., 1.); return d * .7, FLOORM
    if k == 20: d = box(x, y, z, a, b, c, e); return max(d, -box(x, y - b, z, a * .82, b * 1.4, .004, .002)), int(mm)
    if k == 22:
        d = box(x, y, z, a, a, a, .006); m = 11; X, Y, Z = abs(x), abs(y), abs(z); q = -min(min(max(X, Y), max(Y, Z)), max(X, Z)) + a * .80; q = max(q, box(x, y, z, a * 1.05, a * 1.05, a * 1.05, .004))
        if q < d: d = q; m = 10
        return d, m
    if k == 23: d = box(x, y, z, .10, .005, .010, .004); q = max(math.hypot(x - .115, z) - .024, abs(y) - .006); q = max(q, -box(x - .130, y, z, .020, .02, .0105, .001)); return min(d, q), 10
    return 1e9, 0
@njit(fastmath=True)
def scene(x, y, z, P):
    n = int(P[0]); nh = int(P[1]); d = 1e9; m = 0; o = 4
    for i in range(nh):
        q, mm = HD.hand(x, y, z, P[o + 1:o + 1 + HD.N])
        if q < d: d = q; m = mm + int(P[o])
        o += 1 + HD.N
    for i in range(n):
        k = int(P[o + 13]); q = ln(x - P[o], y - P[o + 1], z - P[o + 2]) - P[o + 18]
        if q < d:
            if q > .03 * P[o + 12]: d = q
            else:
                X, Y, Z = arms.loc(x, y, z, P, o); q, mm = one(k, X, Y, Z, P[o + 14], P[o + 15], P[o + 16], P[o + 17], P[o + 19], P); q *= P[o + 12]
                if q < d: d = q; m = mm
        o += S
    return d * .94, m
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    n = int(P[0]); nh = int(P[1]); o = 4; f = P[2]
    for i in range(nh):
        if P[o] <= m < P[o] + 5: 
            if HD.hand(x, y, z, P[o + 1:o + 1 + HD.N])[0] < .004: return HD.hand_phase(x, y, z, nx, ny, nz, m - int(P[o]), P[o + 1:o + 1 + HD.N]) * P[3]
        o += 1 + HD.N
    best = 1e9; r = 0.
    for i in range(n):
        q = ln(x - P[o], y - P[o + 1], z - P[o + 2]) - P[o + 18]
        if q < .03:
            X, Y, Z = arms.loc(x, y, z, P, o); k = int(P[o + 13]); q = abs(one(k, X, Y, Z, P[o + 14], P[o + 15], P[o + 16], P[o + 17], P[o + 19], P)[0]) * P[o + 12]
            if q < best:
                best = q; g = P[o + 12]; X *= g; Y *= g; Z *= g
                if k == 24: r = niche.ruling(X, Y, Z, nx, ny, nz, m - 40)
                elif k == 18: r = Z + .25 * X
                elif k == 19: r = Y * .8 + X * .1
                elif k == 14: r = X
                elif k in (2, 3, 0, 23): r = Z + .30 * Y + .15 * X
                elif k == 8: r = Z - .5 * X if Z > .14 else Z + .9 * X
                elif k in (17, 6, 10, 12): r = math.hypot(Y, Z)
                else: r = Z + .35 * X
        o += S
    return r * f
def pack(parts, hands, f=700., fh=1., place=None): return np.concatenate([[len(parts), len(hands), f, fh]] + [np.concatenate([[off], h]) for off, h in hands] + list(parts) + [np.zeros(40) if place is None else place])
def bound(parts):                                                                        # the radius of each part, where nobody gave one
    R = {ION: .29, PLASMA: .21, RIFLE: .80, BATON: .44, INHALER: .10, TAG: .035, SCREW: .055, BOOT: .56, TABLET: .20, KNOB: .06, KEY: .10, BULB: .02, HOLSTER: .12, WALL: 1e3, GRATE: 1e3, NICHE: 1e3, SPANNER: .15}
    for p in parts:
        k = int(p[13]); a, b, c, e = p[14:18]; R[ION] = .29 + .10 * b; r = R.get(k) or {PLATE: math.sqrt(a * a + b * b + c * c), SLIT: math.sqrt(a * a + b * b + c * c), TUBE: math.hypot(a, b), LIMB: c + max(a, b), BALL: a, TORUS: a + b, CRATE: a * 1.8}[k]; p[18] = r * p[12] * 1.02
    return parts
def shoot(cam, parts, hands, lights, W, H, ss=2, amb=.06, f=700., fh=1., far=6., bg=None, over=None, tone=None, bend=None, lin=False, pitch=6.6, place=None, heads=None):
    """place: niche.state(...), with a part(NICHE, (0, 0, 0)) among the parts. bg: (M, T, F) for where nothing is, or None for black. over(img, Z, M, w, h): draw into the linear picture. tone(M, T, K, Z): change the light before it is cut. heads(M, T, F, K, Z): act5.put(...) of whoever is there"""
    w, h = W * ss, H * ss; P = pack(bound([p.copy() for p in parts]), hands, f, fh, place); M, T, F, K, Z = burin.trace(scene, phase, w, h, cam.row(), P, np.array(lights, float), far, amb, .5 / cam.mm * 36 / w)
    for m, v in ((12, .85), (13, .80), (14, .97), (LAMPE, .75), (LAMPC, .8)): k = M == m; T[k] = np.maximum(T[k] * .5 + v * .6, v)
    k = (M >= 0) & (M < 5); T[k] = np.minimum(.86 * (1 - np.exp(-T[k] * 1.25)) / .8, .86); k = M == LEATHER; T[k] = np.minimum(T[k] * 1.7 + .05, .9)
    if tone is not None: tone(M, T, K, Z)
    if heads is not None: heads(M, T, F, K, Z)
    if bg is not None: b = M < 0; M[b] = bg[0][b]; T[b] = bg[1][b]; F[b] = bg[2][b]; K[b] = -1
    img = burin.engrave(M, np.clip(T, 0, .999), F, K, RA, NR, OWN, pitch * ss * W / 1920, .10, burin.LIN)
    if bend is not None:
        for q_ in bend(w, h): img = filings(img, M, *q_[:4], w, *q_[4:])
    if over is not None: img = over(img, Z, M, w, h) if over is not None else img
    return img if lin else burin.down(img, ss)
def proj(cam, p, w, h): d = np.asarray(p, float) - cam.eye; z = d @ cam.f; f = w * cam.mm / 36; return np.array([w / 2 + f * (d @ cam.r) / z, h / 2 - f * (d @ cam.u) / z])
def line(img, pts, wd, reg):
    """a line in one register, hard, into the linear picture; wd in samples, a number or one for each point"""
    m = np.zeros(img.shape[:2], np.uint8); p = np.clip(np.round(np.asarray(pts) * 16), -1e6, 1e6).astype(np.int32)
    if np.ndim(wd) == 0: cv2.polylines(m, [p], False, 255, max(1, int(round(wd))), cv2.LINE_8, 4)
    else:
        for i in range(len(p) - 1):
            if wd[i] > .4: cv2.line(m, tuple(map(int, p[i])), tuple(map(int, p[i + 1])), 255, max(1, int(round(wd[i]))), cv2.LINE_8, 4)
    img[m > 0] = burin.LIN[reg]; return img
def thread(img, a, b, t, w, amp=.012, turns=5, spin=0., u=1., reg=10, grow=1.):
    """her mind, seen going across: two strands that twist about each other from a to b (samples), and carry the turn along"""
    n = 90; q = np.linspace(0, 1, n) * grow; d = b - a; L = math.hypot(*d) + 1e-6; nx = np.array([-d[1], d[0]]) / L
    for s in (0, 1):
        env = np.sin(np.pi * np.linspace(0, 1, n) ** .8) * amp * w; ph = q * turns * 2 * math.pi - spin + s * math.pi; pts = a + d * q[:, None] + nx * (env * np.sin(ph) + .05 * L * np.sin(q * math.pi))[:, None]; line(img, pts, np.maximum(w * .0015 * (1.2 + .8 * np.cos(ph)), 1) * u, reg)
    return img
def filings(img, M, mats, a, b, g, w, flow=0., n=30):
    """on what is behind (materials mats) the ruling bends into the lines that run from a to b (samples), as iron filings lie between two poles: short strokes, thick in the middle of the field and nothing at its edge. g 0..1 how strongly; flow: they creep along"""
    if g <= .02: return img
    h = M.shape[0]; Y, X = np.mgrid[:h, :w].astype(np.float32); ra, rb = np.hypot(X - a[0], Y - a[1]) + 1, np.hypot(X - b[0], Y - b[1]) + 1; L = math.hypot(b[0] - a[0], b[1] - a[1]) + 1; th = np.arctan2(Y - a[1], X - a[0]) - np.arctan2(Y - b[1], X - b[0]); th = (th + np.pi) % (2 * np.pi); gr = L / (ra * rb)
    e = (ra + rb) / L - 1; s = g * np.exp(-(e / .50) ** 2) * np.clip(np.minimum(ra, rb) / (.035 * w) - .35, 0, 1); f = th / (2 * np.pi) * 2 * n; i = np.floor(f); d = np.abs(f - i - .5) / (n / np.pi * gr); q = np.log(ra / rb) * 1.5 + i * .618 + flow; q = q - np.floor(q); t = np.clip(np.sin(np.pi * np.clip(q / .80, 0, 1)) * 1.8, 0, 1)
    k = np.isin(M, mats); hw = .00165 * w * np.clip(s * 1.5 - .12, 0, 1) * t; al = np.clip(hw - d + .5, 0, 1) * (hw > .35) * k; al = al[..., None]; return img * (1 - al) + burin.LIN[9] * al
def ticks(img, c, r, an, w, reg=10, n=2, arc=1.15, u=1.):
    """short curved marks round a thing that turns, by the angle it has turned"""
    if u <= .05: return img
    for i in range(n):
        q = np.linspace(0, arc * u, 10) + an + i * 2 * math.pi / n; line(img, np.asarray(c) + r * np.stack([np.cos(q), np.sin(q)], 1), np.linspace(.0012, .0050, 9) * w, reg)
    return img
