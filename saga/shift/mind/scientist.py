"""Their mother, the Scientist: one person, for everybody's shots. The same calls as window/cast.py, whose engine this is (a copy); only the person is different.

    import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / 'mind')); import scientist as SC

    L = SC.person(cam, W, H, pose='CHILD', at=(0, 0, 0), yaw=0., lights=[...])          the whole figure, or as much as the camera sees
    L = SC.close(cam, W, H, head=(0, 0, 0), yaw=0., look=(0, 0, 0), lights=[...])       placed by the middle of the HEAD: for close-ups
    img, Z = SC.over(img, Z, L)                                                          into your picture, by depth (yours is at ss = 2 too; burin.down(img, 2) last)
    SC.show(L)                                                                           by itself on black, uint8

EVERYTHING ELSE is as cast.py's docstring says: PLACE, LOOK, EYES, BREATH, LIGHTS, GATE, GLASS, joint(...), person(..., hands=(None, None)) to draw your own hands. Different here:
WHO      1.84 m, a little stooped. Long orange coat worn open, broad pale facings, pale turned-up collar, pale turned-back cuffs; smooth dark cap with one seam; whole white brow, no stitches; orange mouth disc with three LEVEL slots;
         grey scarf; the loupe: a third little lens over HER LEFT temple (screen right when she faces us). No hoses.
COLOUR   a memory: registers 0 1 8 9 A, and E for the coat and the skin. No light changes that but two: cls 14 (its last step is E) and 13 (red). Give her white lights: light(..., cls=-1).
EYES     open=.6 as in cast. smile=0..1 lifts the lower lids and the cheeks and cuts the lines at the corners (.35 is her face at rest, 1. is M1). brow=.35: the inner ends a little up: kind, tired.
GLASS    SC.glass(L) gives three: her right lens, her left, and the loupe.
POSES    STAND. CHILD: straight on, no weight on either leg; her two hands lie on the shoulders of somebody 1.2 m tall who stands with their back to her: her wrists at (+-.14, .275 in front of her, 1.015 high), palms down, fingers forward.
         LEAN: bent low over somebody small, both arms out in front (M1). WORK: one hand up on a handle in front of her (P4).
         Your own: a dictionary, {**SC.POSES['CHILD'], 'wr': ..., 'look': ...}. Local axes: she faces -y, +x is her LEFT, z up. legs=0 leaves the trousers out (waist-up shots; hangs in half the time). scarf=dict(lean=..) for a body bent far over.
         A new pose hangs its cloth once (about half a minute) and remembers it in mind/cache/.   python scientist.py bake   fills it.
HANDS    hands='bare' are simple ones, good to about 40 pixels. Nearer than that: hands=(None, None), and  SC.hand_layer(cam, W, H, HN.pose(...), lights, kind='bare' | 'glove')  gives a layer like the others, made of common/hand.py."""
import sys, math, hashlib, time, os
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; _p = str(ROOT / 'saga/designs/round2/anarchist'); sys.path.insert(0, _p)
from garments import *
import cloth as _cloth, figure as _figure, garments as _garments
sys.path.remove(_p)
import cv2, burin
from numba import njit, prange
OPT, SHOW, LEN = 434, 640, 650                                      # where things are in the pose vector (figure.py has the rest)
EO, EG, PXU, ELX, EB, EK, ES = 700, 702, 706, 707, 709, 710, 718                              # eyes: open x 2, gaze x 2 x 2; one pixel in skull units; where the catch-light is (2); brows; how hard the light on the eyes is
EW, EQ, EL, ET = 711, 712, 713, 714                                                   # lower lids (+ up, - down); squeezed tight 0..1; brows, both ends (+ up); a second, low point of light 0 or 1. All 0: as it was
PLATE, SEAM, BARREL, RIMG, RUBBER, ORING, SLOT, CAN, CANC, LGLASS, CAPM, LRIM, LARM, SKINM, LIDM, LASH, WHITEM, IRISM, PUPILM, NECKM, BOOTM, SOLEM, HANDRM, HANDLM, SHIRTM, CATCH = range(26)
FRONT, COLLAR = HOOD, KNOT                                                            # two names for parts of garments.py that she does not wear: the coat's two fronts, its collar
CL, ROW = 30, 64                                                                     # cloth: CL + part, its inside CL + 10 + part, a second colour CL + 20 + part; ROW: materials to a family of light

COAT = dict(length=1.06, half=.330, sh=.262, hemh=.40, arm=.285, neck=.080, sleeve=.505, bicep=.50, cuff=.35, h=.0145, gap=.17, turn=.080, scoop=.080, drop=-.005, bend=1.6, fric=.8)      # her coat's pattern, metres: round 2's coat 4, longer, with facings
HALF_SH, HALF_AR, HALF_HM = COAT['sh'], COAT['half'], COAT['hemh']; C_ARM, C_LEN, C_GAP = COAT['arm'], COAT['length'], COAT['gap']
# ------------------------------------------------------------------ the head
LX, LZ, LR_, TILT, LY = .345, .0, .262, .13, .735
@njit(**J)
def tilt_(P): return .10 - .42 * P[EB]
@njit(**J)
def low_(s): return -.060 + .070 * s                                               # the edge of the lower lid at its middle
@njit(**J)
def lid_(P, k):
    """how high the edge of the upper lid is, over the middle of the eye"""
    o = P[EO + k]; return -.060 + .150 * o + .40 * P[EG + 2 * k + 1] * o + P[EW] * max(1. - o * 2.5, 0.)
@njit(**J)
def lens(ax, y, z):
    c, s = math.cos(TILT), math.sin(TILT); u, w = ax - LX, y - LY; return u * c - w * s, z - LZ, u * s + w * c
@njit(fastmath=True, cache=True)
def shell(X, Y, Z):
    d = ell(X, Y - .02, Z - .16, .70, .84, .80); return smin(d, ell(X, Y - .16, Z + .42, .52, .66, .62), .35)
@njit(fastmath=True, cache=True)
def face(X, Y, Z, P):
    """what can be seen through a lens: a brow, a cheek, an eye. P[ES]: how much the eyes smile (the lower lids come up, the cheeks push)"""
    s = P[ES]; ax = abs(X); k = 0 if X < 0 else 1; d = ell(X, Y - .10, Z + .02, .60, .60, .80); d = smin(d, ell(ax - .40, Y - .47 - .015 * s, Z + .20 - .050 * s, .19, .20, .15), .14); d = smax(d, -ell(ax - .285, Y - .84, Z - .025 - .010 * s, .20, .19, .135 - .010 * s), .10)
    d = smin(d, cap(ax, Y, Z, .08, .69, .185 + .075 * P[EB], .49, .50, .205 - .035 * P[EB], .064, .05), .09); d = smin(d, cap(X, Y, Z, 0., .70, .12, 0., .86, -.22, .055, .075), .07); m = SKINM
    ex, ey, ez = ax - .285, Y - .585, Z - .028; r = ln(ex, ey, ez); q = clamp(1 - (ex / .168) ** 2, 0., 1.) ** .7; gz = P[EG + 2 * k + 1]
    top = -.060 + .150 * P[EO + k] + .40 * gz * P[EO + k]; lid = r - .171; up = ez - top * q - tilt_(P) * ex * q; dn = -ez + low_(s) * q - .10 * (1 - s) * ex * q + .10 * gz; lid = max(lid, min(min(-up, -dn), ey))
    if lid < d: d = lid; m = LIDM
    if r - .155 < d:
        d = r - .155; m = WHITEM; qx = ex - P[EG + 2 * k] * (1. if X > 0 else -1.); qz = ez - gz; rr = math.hypot(qx, qz)
        if rr < .084: m = IRISM
        if rr < .038: m = PUPILM
    return d, m
@njit(fastmath=True, cache=True)
def cap_edge(X, Y, Z): return (Z - .125 - .66 * Y) * .83
LUX, LUY, LUZ, LUR, LUA, LUE = .815, .43, .640, .165, math.radians(33.), math.radians(12.)      # the loupe, flipped up over her left temple: where, how big, how far it is turned out and up
@njit(**J)
def loupe(X, Y, Z):
    """its own axes: across, up, and out through the glass"""
    x, y, z = X - LUX, Y - LUY, Z - LUZ; ca, sa, ce, se = math.cos(LUA), math.sin(LUA), math.cos(LUE), math.sin(LUE); f = x * sa + y * ca; return x * ca - y * sa, z * ce - f * se, f * ce + z * se
@njit(fastmath=True, cache=True)
def gear(X, Y, Z, P):
    """the head and everything on it, in skull units: X their left, Y forward, Z up"""
    ax = abs(X); base = shell(X, Y, Z); m = RUBBER; u, v, w = lens(ax, Y, Z); r = math.hypot(u, v)
    d = smax(base - .010, -(Y - .04 - .10 * Z), .06); d = smax(d, -(Z + .93), .05); c, s = math.cos(.27), math.sin(.27); al = (Y - .55) * c - (Z + .44) * s; pv = (Y - .55) * s + (Z + .44) * c; rr = math.hypot(X, pv)
    q = smax((rr - (.355 - .37 * al)) * .93, max(al - .44, -al - .10), .05); d = smin(d, q, .15); d = smax(d, -max(r - LR_ + .03, -(w + .30)), .02)
    # the brow: one white dome from the cap to the eyes, whole
    p = base - .062 - .035 * math.exp(-((Z - .34) / .26) ** 2 - (X / .50) ** 2); low = .035 - .15 * ss(.13, .03, ax) - .05 * ss(.50, .78, ax); p = smax(p, low - Z, .030); p = smax(p, Z - .95, .04); p = max(p, -(base + .01)); p = smax(p, .02 - Y, .03); p = smax(p, -(r - LR_ - .036), .018)
    if p < d: d = p; m = PLATE
    # the lenses: a black gasket, a plain pale rim
    b = max(abs(r - LR_) - .024, abs(w + .040) - .175) - .008
    if b < d: d = b; m = BARREL
    b = max(r - LR_, abs(w + .30) - .06)
    if b < d: d = b; m = NECKM
    b = math.hypot(max(abs(r - LR_ - .002) - .020, 0.), max(abs(w - .145) - .016, 0.)) - .014
    if b < d: d = b; m = RIMG
    # the mouth: one orange disc, a little proud of the muzzle; its three slots lie level
    b = math.hypot(max(rr - .172, 0.), max(abs(al - .455) - .040, 0.)) - .024
    if b < d: d = b; m = ORING
    # a filter on each cheek
    fx, fy, fz = ax - .485, Y - .50, Z + .50; n0, n1, n2 = .72, .64, -.27; wf = fx * n0 + fy * n1 + fz * n2; rf = math.sqrt(max(fx * fx + fy * fy + fz * fz - wf * wf, 0.)); b = math.hypot(max(rf - .165, 0.), max(abs(wf - .06) - .070, 0.)) - .03; b = max(b, -max(abs(rf - .120) - .010, .142 - wf))
    if b < d: d = b; m = CAN if rf > .120 else CANC
    # the cap: smooth and close, one welted seam from front to back
    e = cap_edge(X, Y, Z); k = ell(X, Y + .12, Z - .26, .790, .985, .862); k = smin(k, ell(X, Y + .48, Z - .08, .60, .58, .64), .24); k -= .010 * math.exp(-(X / .016) ** 2); b = smax(k, -(e - .015), .035)
    if b < d: d = b; m = CAPM
    # the loupe, its arm and its hinge
    if X > .3:
        a, b2, c2 = loupe(X, Y, Z); rl = math.hypot(a, b2); b = math.hypot(max(abs(rl - LUR) - .012, 0.), max(abs(c2) - .045, 0.)) - .016
        if b < d: d = b; m = LRIM
        b = max(rl - LUR, abs(c2 - .010) - .010)
        if b < d: d = b; m = LGLASS
        b = min(cap(X, Y, Z, .745, .47, .150, .805, .44, .475, .026, .022), cyl(Y - .47, Z - .145, X - .755, .060, .050, .016))
        if b < d: d = b; m = LARM
    b = smax(ell(X, Y + .10, Z - .16, .715, .87, .80), Y - .30, .05); b = smin(b, ell(X, Y + .16, Z + .40, .50, .58, .50), .25)
    if b < d: d = b; m = NECKM
    if r < LR_ + .03 and w < .20:
        f, mm = face(X, Y, Z, P); f = max(f, r - LR_ + .018)
        if f < d: d = f; m = mm
    return d, m

@njit(fastmath=True, cache=True)
def solids(x, y, z, P):
    X, Y, Z = to_head(x, y, z, P); q = ln(X, Y - .1, Z + .02) - 1.42
    if q > .3: d = q * SK; m = CAPM
    else: d, m = gear(X, Y, Z, P); d *= SK * .9
    if z > P[W0 + 2] + .2:
        q = cap(x, y, z, P[C7], P[C7 + 1], P[C7 + 2] - .1, P[HED], P[HED + 1] + .012, P[HED + 2] - .07, .052, .049)
        if q < d: d = q; m = NECKM
        q = cap(x, y, z, P[C7], P[C7 + 1] - .020, P[C7 + 2] - .02, P[C7] * .55 + P[HED] * .45, P[C7 + 1] * .55 + P[HED + 1] * .45 - .012, P[C7 + 2] * .55 + P[HED + 2] * .45 - .02, .086, .066)
        if q < d: d = q; m = NECKM
    for k in range(2):
        if P[SHOW + k] > 0:
            q = fingers(x, y, z, P, HAR if k == 0 else HAL); e, w = (ELR, WRR) if k == 0 else (ELL, WRL)
            c = cap(x, y, z, P[w], P[w + 1], P[w + 2], P[w] * .66 + P[e] * .34, P[w + 1] * .66 + P[e + 1] * .34, P[w + 2] * .66 + P[e + 2] * .34, .0265, .033); q = smin(q, c, .015)
            if q < d: d = q; m = HANDRM + k
    q = trunk(x, y, z, P, -.006)
    if q < d: d = q; m = SHIRTM
    if z < .5:
        q, s = boots(x, y, z, P)
        if q < d: d = q; m = SOLEM if s else BOOTM
    return d * .92, m
@njit(fastmath=True, cache=True)
def surface(x, y, z, m, P):
    """what is drawn on a hard thing where it is hit -> material, how much light it keeps, which engraved line"""
    if m == HANDRM or m == HANDLM or m == BOOTM or m == SOLEM: return m, 1., (z - y * .6) * 120
    if m == NECKM or m == SHIRTM: return m, 1., z * 120
    X, Y, Z = to_head(x, y, z, P); ax = abs(X); px = P[PXU]
    if m == PLATE: return m, 1., (Z - .30 * Y + .30 * X * X) * 30
    if m == ORING:
        c, s = math.cos(.27), math.sin(.27); al = (Y - .55) * c - (Z + .44) * s; pv = (Y - .55) * s + (Z + .44) * c; k = clamp(math.floor(pv / .088 + .5), -1., 1.); hl = .118 - .030 * abs(k)
        if al > .46 and math.hypot(max(abs(X) - hl + .024, 0.), pv - k * .088) < max(.0235, .9 * px): return SLOT, 1., 0.
        rr = math.hypot(X, pv); return m, (.55 if .150 < rr < .164 and al > .46 else 1.), (math.atan2(pv, X) * 9 if rr > .157 else (Z + X * .15) * 34)
    if m in (BARREL, RIMG): u, v, w = lens(ax, Y, Z); return m, 1., math.atan2(v, u) * 9
    if m == LRIM: u, v, w = loupe(X, Y, Z); return m, 1., math.atan2(v, u) * 7
    if m == LGLASS:                                                                                                       # a thick little glass: pale, with a black edge where it goes into its rim
        u, v, w = loupe(X, Y, Z); r = math.hypot(u, v); return (SLOT, 1., 0.) if r > LUR - max(.030, 1.0 * px) else (m, 1., (v + u * .6) * 40)
    if m == LARM: return m, 1., Z * 40
    if m in (CAN, CANC): return m, 1., (Y - Z) * 34
    if m == CAPM:
        w = max(.010, .55 * px); return m, (.30 if abs(ax - .022) < w and px < .06 else 1.), math.atan2(math.hypot(X, Z - .1), Y + .4) * 22
    s = P[ES]
    if m == LIDM:
        k = 0 if X < 0 else 1; ex, ez = ax - .285, Z - .028; q = clamp(1 - (ex / .168) ** 2, 0., 1.) ** .7; gz = P[EG + 2 * k + 1]; up = ez - (-.060 + .150 * P[EO + k] + .40 * gz * P[EO + k]) * q - tilt_(P) * ex * q; dn = -ez + low_(s) * q - .10 * (1 - s) * ex * q + .10 * gz
        if -.004 < up < max(.020, 1.2 * px) and abs(ex) < .172: return LASH, 1., 0.
        if s > .3 and -.003 < dn < max(.007, .7 * px) and abs(ex) < .160: return LASH, 1., 0.
        if abs(up - .070) < .008 and q > .2: return m, .45, (Z - .42 * Y) * 40                                           # the fold of the lid
        if s > 0 and abs(dn - .052) < .007 and q > .3: return m, 1 - .6 * s, (Z - .42 * Y) * 40                           # and under a smile the lower one folds too
        return m, 1. if up > 0 else .86, (Z - .42 * Y + .1 * ax) * 40
    if m in (WHITEM, IRISM, PUPILM):
        k = 0 if X < 0 else 1; qx, qz = X - (.285 if X > 0 else -.285) - P[EG + 2 * k] - P[ELX], Z - .028 - P[EG + 2 * k + 1] - P[ELX + 1]
        if m != WHITEM and math.hypot(qx, qz) < max(.019, 1.1 * px): return CATCH, 1., 0.
        qx, qz = X - (.285 if X > 0 else -.285) - P[EG + 2 * k], Z - .028 - P[EG + 2 * k + 1]
        if m == IRISM:
            if math.hypot(qx, qz) > .071: return PUPILM, 1., 0.
            return m, 1., math.atan2(qz, qx) * 7
        return m, 1., Z * 60
    if m == SKINM:
        b = Z + .115 - .012 * s + .9 * (ax - .285) ** 2; k = 1 - .40 * math.exp(-(b / .016) ** 2) * ss(.17, .10, abs(ax - .285))                                                # tired: a line under the eye
        ex, ez = ax - .285 - .165, Z - .028 - .004; r = math.hypot(ex, ez)                                                                                                     # and at the corner the lines of somebody who has smiled a great deal
        if ex > -.01 and .016 < r < .118:
            a = math.atan2(ez, ex); w = max(.0055, .55 * px)
            for i in range(3):
                q = a - (.52, .02, -.50)[i] - (.9, .2, -.9)[i] * r
                if abs(q) * r < w * (1.25 - r / .118) and r < (.098, .118, .096)[i]: k = min(k, 1 - .45 - .40 * s)
        return m, k, (Z - .42 * Y + .1 * ax) * 40
    return m, 1., (Z + .45 * Y) * 34
@njit(fastmath=True, cache=True)
def sewn(part, u, v, vs, x, y, z, inside, rim, P):
    """what is on the cloth: the coat's broad pale facings and turned back cuffs, its hems and its one shoulder seam"""
    m = CL + part; s = 1.; f = vs * 95; L = P[LEN + part]
    if part == FRONT:
        w = HALF_SH + (HALF_AR - HALF_SH) * ss(0., C_ARM, v) if v < C_ARM else HALF_AR + (HALF_HM - HALF_AR) * (v - C_ARM) / (C_LEN - C_ARM); e = abs(u) - w * C_GAP * ss(0., .12, v); b = .105 - .040 * ss(.10, .75, v)
        if e < b: return CL + 20 + FRONT, (.35 if e > b - .004 else (.55 if inside else 1.)), f
    if part == COLLAR: return m, (.62 if inside else 1.), (u + .5 * v) * 90
    if inside: return m + 10, .8, f
    if L > 0 and L - .040 < v < L - .034: s = .35
    if part == SLEEVEL or part == SLEEVER:
        if v < .006: s = .30
        if L > 0 and v > L + .001: return CL + 20 + part, 1., f                                                            # past the end of the sleeve is its cuff, turned back, lining out
    return m, s, f
# ------------------------------------------------------------------ rays
@njit(cache=True)
def tree(lo, hi):
    n = lo.shape[0]; o = np.arange(n); mid = (lo + hi) * .5; B = np.zeros((2 * n, 6)); A = np.zeros((2 * n, 2), np.int64); st = [(0, 0, n)]; used = 1
    while len(st):
        k, a, b = st.pop(); l = np.full(3, 1e18); h = np.full(3, -1e18); cl = l.copy(); ch = h.copy()
        for i in range(a, b):
            for q in range(3): l[q] = min(l[q], lo[o[i], q]); h[q] = max(h[q], hi[o[i], q]); cl[q] = min(cl[q], mid[o[i], q]); ch[q] = max(ch[q], mid[o[i], q])
        B[k, :3] = l; B[k, 3:] = h
        if b - a <= 4: A[k, 0] = a; A[k, 1] = b - a; continue
        ax = np.argmax(ch - cl); s = np.argsort(mid[o[a:b], ax]); o[a:b] = o[a:b][s]; m = (a + b) // 2; A[k, 0] = used; A[k, 1] = 0; st.append((used, a, m)); st.append((used + 1, m, b)); used += 2
    return B[:used], A[:used], o
@njit(fastmath=True, cache=True)
def refit(B, A, T):
    """the same tree round triangles that have moved a little"""
    for k in range(B.shape[0] - 1, -1, -1):
        if A[k, 1] == 0:
            a = A[k, 0]
            for q in range(3): B[k, q] = min(B[a, q], B[a + 1, q]); B[k, q + 3] = max(B[a, q + 3], B[a + 1, q + 3])
        else:
            for q in range(3): B[k, q] = 1e18; B[k, q + 3] = -1e18
            for i in range(A[k, 0], A[k, 0] + A[k, 1]):
                for c in range(3):
                    for q in range(3): B[k, q] = min(B[k, q], T[i, c, q]); B[k, q + 3] = max(B[k, q + 3], T[i, c, q])
@njit(fastmath=True, cache=True)
def hit(B, A, T, ox, oy, oz, dx, dy, dz, tmin, tmax, any_):
    ix, iy, iz = 1 / (dx if abs(dx) > 1e-12 else 1e-12), 1 / (dy if abs(dy) > 1e-12 else 1e-12), 1 / (dz if abs(dz) > 1e-12 else 1e-12); st = np.empty(64, np.int64); st[0] = 0; n = 1; best = -1; bu = 0.; bv = 0.
    while n > 0:
        n -= 1; k = st[n]; b = B[k]; a0, a1 = (b[0] - ox) * ix, (b[3] - ox) * ix; b0, b1 = (b[1] - oy) * iy, (b[4] - oy) * iy; c0, c1 = (b[2] - oz) * iz, (b[5] - oz) * iz
        lo = max(max(min(a0, a1), min(b0, b1)), max(min(c0, c1), tmin)); hi = min(min(max(a0, a1), max(b0, b1)), min(max(c0, c1), tmax))
        if lo > hi: continue
        if A[k, 1] == 0: st[n] = A[k, 0]; st[n + 1] = A[k, 0] + 1; n += 2; continue
        for q in range(A[k, 0], A[k, 0] + A[k, 1]):
            t = T[q]; e1x, e1y, e1z = t[1, 0] - t[0, 0], t[1, 1] - t[0, 1], t[1, 2] - t[0, 2]; e2x, e2y, e2z = t[2, 0] - t[0, 0], t[2, 1] - t[0, 1], t[2, 2] - t[0, 2]
            px, py, pz = dy * e2z - dz * e2y, dz * e2x - dx * e2z, dx * e2y - dy * e2x; det = e1x * px + e1y * py + e1z * pz
            if abs(det) < 1e-16: continue
            det = 1 / det; sx, sy, sz = ox - t[0, 0], oy - t[0, 1], oz - t[0, 2]; u = (sx * px + sy * py + sz * pz) * det
            if u < 0 or u > 1: continue
            qx, qy, qz = sy * e1z - sz * e1y, sz * e1x - sx * e1z, sx * e1y - sy * e1x; w = (dx * qx + dy * qy + dz * qz) * det
            if w < 0 or u + w > 1: continue
            s = (e2x * qx + e2y * qy + e2z * qz) * det
            if tmin < s < tmax:
                tmax = s; best = q; bu = u; bv = w
                if any_: return best, tmax, bu, bv
    return best, tmax, bu, bv
@njit(fastmath=True, cache=True)
def blocked(P, B, A, T, ox, oy, oz, dx, dy, dz, far, near):
    if hit(B, A, T, ox, oy, oz, dx, dy, dz, .004, far, True)[0] >= 0: return 0.
    s = .006
    for _ in range(48):
        if s > near: break
        d = solids(ox + dx * s, oy + dy * s, oz + dz * s, P)[0]
        if d < .0006: return 0.
        s += max(d, .004)
    return 1.
TILE = 8
@njit(parallel=True, fastmath=True, cache=True)
def first(W, H, C, P, B, A, T, N, UV, part, rimf, far, eps):
    """what is seen: material, line, distance, normal, and how much light the drawing on it keeps"""
    M = np.full((H, W), -1, np.int16); F = np.zeros((H, W), np.float32); Z = np.full((H, W), 1e9, np.float32); Nn = np.zeros((H, W, 3), np.float32); S = np.ones((H, W), np.float32); th, tw = (H + TILE - 1) // TILE, (W + TILE - 1) // TILE; px = 1 / W
    for tj in prange(th):
        for ti in range(tw):
            sx, sy = (ti * TILE + TILE * .5 - W / 2) / W, (H / 2 - tj * TILE - TILE * .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t0 = .03; cone = TILE * .75 * px / n; ok = False
            for _ in range(160):                                                                                            # how far this whole tile can go before it could touch anything hard
                d = solids(C[0] + dx * t0, C[1] + dy * t0, C[2] + dz * t0, P)[0]; r = cone * t0
                if d < r * 1.3 + 1e-4: ok = True; break
                t0 += (d - r) * .95
                if t0 > far: break
            t0 = max(t0 - cone * t0, .02)
            for j in range(tj * TILE, min(tj * TILE + TILE, H)):
                for i in range(ti * TILE, min(ti * TILE + TILE, W)):
                    sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
                    n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; q, tm, bu, bv = hit(B, A, T, C[0], C[1], C[2], dx, dy, dz, .02, far, False); m = -1; lim = tm if q >= 0 else far; t = t0
                    if ok:
                        for _ in range(200):
                            if t > lim: break
                            d, mm = solids(C[0] + dx * t, C[1] + dy * t, C[2] + dz * t, P)
                            if d < eps * t + 1e-5: m = mm; break
                            t += d * .92
                    if m >= 0:
                        x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = max(2.5e-4, t * eps * 1.5)
                        a = solids(x + e, y - e, z - e, P)[0]; b = solids(x - e, y - e, z + e, P)[0]; c = solids(x - e, y + e, z - e, P)[0]; g = solids(x + e, y + e, z + e, P)[0]
                        nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n; m, s, f = surface(x, y, z, m, P)
                    elif q >= 0:
                        t = tm; x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; w0 = 1 - bu - bv; n0, n1, n2 = N[q, 0], N[q, 1], N[q, 2]
                        nx, ny, nz = n0[0] * w0 + n1[0] * bu + n2[0] * bv, n0[1] * w0 + n1[1] * bu + n2[1] * bv, n0[2] * w0 + n1[2] * bu + n2[2] * bv; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n
                        g0 = T[q]; ax, ay, az = g0[1, 0] - g0[0, 0], g0[1, 1] - g0[0, 1], g0[1, 2] - g0[0, 2]; b0, b1, b2 = g0[2, 0] - g0[0, 0], g0[2, 1] - g0[0, 1], g0[2, 2] - g0[0, 2]; fx, fy, fz = ay * b2 - az * b1, az * b0 - ax * b2, ax * b1 - ay * b0
                        inside = fx * dx + fy * dy + fz * dz > 0
                        if inside: nx = -nx; ny = -ny; nz = -nz
                        u = UV[q, 0, 0] * w0 + UV[q, 1, 0] * bu + UV[q, 2, 0] * bv; v = UV[q, 0, 1] * w0 + UV[q, 1, 1] * bu + UV[q, 2, 1] * bv; g1 = UV[q, 0, 2] * w0 + UV[q, 1, 2] * bu + UV[q, 2, 2] * bv; m, s, f = sewn(part[q], u, v, g1, x, y, z, inside and rimf[q] == 0, rimf[q], P)
                    else: continue
                    M[j, i] = m; F[j, i] = f; Z[j, i] = t; Nn[j, i, 0] = nx; Nn[j, i, 1] = ny; Nn[j, i, 2] = nz; S[j, i] = s
    return M, F, Z, Nn, S
@njit(fastmath=True, cache=True)
def reaches(out, x, y, z, nx, ny, nz, m, P, B, A, T, LK, LS, DOME, reach):
    """at one place: out[0] how open to the air, out[1 + k] how much of light k arrives, 0..1"""
    e = .0016; ox, oy, oz = x + nx * e, y + ny * e, z + nz * e; eye = SKINM <= m <= PUPILM or m == CATCH
    if eye:                                                                                                                # behind glass: what counts is whether a light shines into the lens
        X, Y, Z = to_head(x, y, z, P); sg = 1. if X > 0 else -1.; c, s = math.cos(TILT), math.sin(TILT); hx, hy = s * sg, c; a0, a1, a2 = hx * P[HM] + hy * P[HM + 3], hx * P[HM + 1] + hy * P[HM + 4], hx * P[HM + 2] + hy * P[HM + 5]; out[0] = .55
    else:
        s = 0.; w = 0.
        for k in range(DOME.shape[0]):
            c = DOME[k, 0] * nx + DOME[k, 1] * ny + DOME[k, 2] * nz
            if c <= .05: continue
            c *= 1 + .35 * DOME[k, 2]; w += c
            if hit(B, A, T, ox, oy, oz, DOME[k, 0], DOME[k, 1], DOME[k, 2], .003, reach, True)[0] >= 0: continue
            s += c * clamp(solids(ox + DOME[k, 0] * .05, oy + DOME[k, 1] * .05, oz + DOME[k, 2] * .05, P)[0] * 26., 0., 1.)
        out[0] = s / max(w, 1e-6)
    for l in range(LK.shape[0]):
        n = int(LK[l, 5]); a = 0.; w = 0.; top = -1.
        for k in range(n):
            lx, ly, lz = LS[l, k, 0], LS[l, k, 1], LS[l, k, 2]; D = 5.
            if LK[l, 0] > .5: lx -= x; ly -= y; lz -= z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D
            if eye: a += ss(.10, .55, lx * a0 + ly * a1 + lz * a2); w += 1.; continue
            c = lx * nx + ly * ny + lz * nz; top = max(top, c)
            if c < -.12: continue
            c = max(c, 0.) + .03; w += c; a += c * blocked(P, B, A, T, ox, oy, oz, lx, ly, lz, D, min(D, .9))
        out[1 + l] = a / w if w > 0 else 0.
@njit(parallel=True, fastmath=True, cache=True)
def shade(M, Z, N, C, P, B, A, T, LK, LS, DOME, step, reach):
    H, W = M.shape; hc, wc = (H + step - 1) // step, (W + step - 1) // step; O = np.full((hc, wc, 1 + LK.shape[0]), -1., np.float32)
    for j in prange(hc):
        out = np.zeros(1 + LK.shape[0])
        for i in range(wc):
            y0, x0 = min(j * step + step // 2, H - 1), min(i * step + step // 2, W - 1)
            if M[y0, x0] < 0: continue
            sx, sy = (x0 + .5 - W / 2) / W, (H / 2 - y0 - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); t = Z[y0, x0] / n
            reaches(out, C[0] + dx * t, C[1] + dy * t, C[2] + dz * t, N[y0, x0, 0], N[y0, x0, 1], N[y0, x0, 2], M[y0, x0], P, B, A, T, LK, LS, DOME, reach)
            for k in range(out.shape[0]): O[j, i, k] = out[k]
    return O
@njit(**J)
def isface(m): return SKINM <= m <= PUPILM or m == CATCH
@njit(parallel=True, fastmath=True, cache=True)
def calmer(O, M, Z, N, step, tol):
    """the coarse light, blurred along each surface but not across an edge"""
    hc, wc, K = O.shape; R = O.copy(); H, W = M.shape
    for j in prange(hc):
        for i in range(wc):
            if O[j, i, 0] < 0: continue
            y0, x0 = min(j * step + step // 2, H - 1), min(i * step + step // 2, W - 1); w = 0.; a = np.zeros(K)
            for b in range(-2, 3):
                for c in range(-2, 3):
                    p, q = j + b, i + c
                    if p < 0 or q < 0 or p >= hc or q >= wc or O[p, q, 0] < 0: continue
                    y1, x1 = min(p * step + step // 2, H - 1), min(q * step + step // 2, W - 1)
                    if abs(Z[y1, x1] - Z[y0, x0]) > tol * (1 + abs(b) + abs(c)) or isface(M[y0, x0]) != isface(M[y1, x1]): continue
                    d = N[y0, x0, 0] * N[y1, x1, 0] + N[y0, x0, 1] * N[y1, x1, 1] + N[y0, x0, 2] * N[y1, x1, 2]
                    if d < .75: continue
                    g = math.exp(-(b * b + c * c) * .30) * (d - .7); w += g
                    for k in range(K): a[k] += g * O[p, q, k]
            for k in range(K): R[j, i, k] = a[k] / w
    return R
@njit(parallel=True, fastmath=True, cache=True)
def join(M, Z, N, S, O, C, P, B, A, T, LK, LS, DOME, step, reach, tol, amb, G, eyes, nf):
    """the light at every sample -> tone, and whose light it is (family)"""
    H, W = M.shape; hc, wc, K = O.shape; To = np.zeros((H, W), np.float32); Fa = np.zeros((H, W), np.int16); g2 = G.shape[1] > 1
    for j in prange(H):
        out = np.zeros(K); fam = np.zeros(nf)
        for i in range(W):
            if M[j, i] < 0: continue
            m = M[j, i]; fj, fi = (j - step // 2) / step, (i - step // 2) / step; j0, i0 = int(math.floor(fj)), int(math.floor(fi)); fj -= j0; fi -= i0; w = 0.; out[:] = 0.; nx, ny, nz = N[j, i, 0], N[j, i, 1], N[j, i, 2]
            for b in range(2):
                for c in range(2):
                    p, q = j0 + b, i0 + c
                    if p < 0 or q < 0 or p >= hc or q >= wc or O[p, q, 0] < 0: continue
                    y1, x1 = min(p * step + step // 2, H - 1), min(q * step + step // 2, W - 1)
                    if abs(Z[y1, x1] - Z[j, i]) > tol or isface(m) != isface(M[y1, x1]): continue
                    d = nx * N[y1, x1, 0] + ny * N[y1, x1, 1] + nz * N[y1, x1, 2]
                    if d < .35: continue
                    g = ((fj if b else 1 - fj) * (fi if c else 1 - fi) + .02) * (d - .3); w += g
                    for k in range(K): out[k] += g * O[p, q, k]
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); t = Z[j, i] / n; x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t
            if w > .004:
                for k in range(K): out[k] /= w
            else: reaches(out, x, y, z, nx, ny, nz, m, P, B, A, T, LK, LS, DOME, reach)
            ao = out[0]; fam[:] = 0.; eye = isface(m)
            for l in range(K - 1):
                lx, ly, lz = LK[l, 6], LK[l, 7], LK[l, 8]; at = 1.
                if LK[l, 0] > .5:
                    lx -= x; ly -= y; lz -= z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D; at = 1 / (1 + (D / LK[l, 2]) ** 2); co = -(lx * LK[l, 9] + ly * LK[l, 10] + lz * LK[l, 11])
                    if co < LK[l, 13]: continue
                    if LK[l, 12] > LK[l, 13]: at *= clamp((co - LK[l, 13]) / (LK[l, 12] - LK[l, 13]), 0., 1.)
                c = nx * lx + ny * ly + nz * lz; c = max((c + .06) / 1.06, 0.)
                if eye: q = .45 * (1 - P[EK]); c = (q + (1 - q) * c) * eyes
                fam[int(LK[l, 3])] += LK[l, 1] * at * c * out[1 + l] * (.5 + .5 * ao) * (G[l, j, i] if g2 else 1.)
            a = 0; v1 = 0.; v2 = 0.
            for k in range(nf):
                if fam[k] > v1: v2 = v1; v1 = fam[k]; a = k
                elif fam[k] > v2: v2 = fam[k]
            To[j, i] = max(amb * ao * (.65 + .35 * nz) * (.5 if eye else 1.) + v1 - .85 * v2, 0.) * S[j, i]; Fa[j, i] = a if v1 > .02 else 0
    return To, Fa

# ------------------------------------------------------------------ what it is made of, in whose light: cold, sunset and lamps (E), their lamp (F), red (D), violet (3), blue (C)
FAM = {-1: 0, 10: 0, 9: 0, 14: 1, 15: 2, 13: 3, 3: 4, 2: 4, 11: 5, 12: 5}
def _ramps():
    """a memory has no violet, blue or green in it: 0 1 8 9 A, E for the coat and the skin. Only two lights change anything: E (its last step is E) and D (red)"""
    o = [{} for _ in range(6)]
    def put(m, cold, warm=None, red=None):
        for k in range(6): o[k][m] = {1: warm, 2: warm, 3: red}.get(k) or cold
    put(PLATE, [1, 8, 9, 10, 10, 10], [1, 8, 14, 14, 9], [0, 1, 13, 13]); put(RIMG, [0, 1, 8, 9, 10, 10], [0, 1, 8, 14, 14], [0, 1, 13, 13]); put(LRIM, [0, 1, 8, 9, 10, 10], [0, 1, 8, 14, 14], [0, 1, 13]); put(LARM, [0, 1, 8, 9, 10], [0, 1, 14, 14]); put(LGLASS, [1, 8, 9, 10, 10], [1, 8, 14, 9])
    for m in (RUBBER, BARREL, BOOTM): put(m, [0, 0, 1, 8, 8], [0, 0, 1, 14], [0, 0, 1, 13])
    for m in (CAN, CANC, SOLEM): put(m, [0, 0, 1, 8, 9], [0, 0, 1, 8, 14], [0, 0, 1, 13])
    put(CAPM, [0, 0, 1, 1, 8], [0, 0, 1, 1, 14], [0, 0, 1, 13])
    for m in (ORING, CL + FRONT, CL + JACKET, CL + SLEEVER, CL + SLEEVEL): put(m, [0, 1, 14, 14, 14, 14], [0, 1, 14, 14, 14], [0, 1, 13, 14])
    for m in (FRONT, SLEEVER, SLEEVEL): put(CL + 20 + m, [0, 1, 8, 9, 9, 10], [0, 1, 8, 9, 14], [0, 1, 13, 13])                                                                    # the facings and the cuffs: pale
    put(CL + COLLAR, [0, 1, 8, 9, 9, 10], [0, 1, 8, 9, 14], [0, 1, 13, 13])
    put(CL + SCARF, [0, 1, 8, 8, 8, 9], [0, 1, 8, 8, 14], [0, 1, 13])
    for m in (SKINM, LIDM): put(m, [0, 1, 14, 14, 14], [0, 1, 14, 14, 14], [0, 1, 13, 13])
    put(WHITEM, [0, 8, 9, 10, 10], [0, 8, 9, 10, 10], [0, 13, 9, 10]); put(IRISM, [0, 0, 14, 14], [0, 0, 14, 14], [0, 0, 13])
    for m in (SEAM, SLOT, LASH, PUPILM): put(m, [0, 0])
    put(CATCH, [10, 10])
    for m in (NECKM, SHIRTM): put(m, [0, 0, 1, 1])
    put(CL + TROUSER, [0, 0, 1, 1, 8], [0, 0, 1, 1, 14])
    for k in range(9): put(CL + 10 + k, [0, 0, 1, 14, 14])                                                                                                                             # the lining: the same orange, in the dark
    return o
RAMPS = _ramps()
HAND = {'bare': [[0, 1, 14, 14, 14]] * 6, 'wrap': [[0, 0, 1, 8]] * 6}
# ------------------------------------------------------------------ poses. Local axes: they face -y, +x is their LEFT, z up, soles at 0
def coat(g, P, length, half, sh, hemh, arm, neck, sleeve, bicep, cuff, h, gap, turn, scoop, drop, bend, fric):
    """round 2's long coat worn open (garments.jacket): two fronts that do not meet, a back, two sleeves with the cuffs turned back. It hangs from the back of the neck. The fronts are a part of their own, so that their facings can be pale"""
    A = int(round(arm / h)); R = int(round(length / h)) + 1; C = 2 * int(round(half / h)) + 1; v = np.arange(R) * h; c = np.linspace(-1, 1, C); w = np.interp(v, [0, arm, length], [sh, half, hemh]); w[:A + 1] = sh + (half - sh) * sm(0, 1, v[:A + 1] / arm); u = c[None] * w[:, None]; o = P[W0:W0 + 3]; top = P[C7 + 2] + .075 - drop
    slope = np.repeat(v[:, None], C, 1) + np.abs(u) * .34 * (1 - sm(0, .30, v))[:, None]
    def place(u, vv, s):
        X = np.zeros((*u.shape, 3)); cc = u / w[:, None]
        for r in range(R): a = 2 * w[r] / math.pi * 1.12; k = sm(-.02, .16, v[r]); ph = cc[r] * math.pi / 2; x = (a * np.sin(ph)) * k + u[r] * (1 - k); y = s * a * .74 * np.cos(ph) * k + s * .004; X[r] = np.column_stack([o[0] + x, o[1] + .01 + y, top - vv[r]])
        return X
    m = C // 2 + 1; k = 1 - gap * sm(0, .12, v)[:, None]; F = []
    for uu, vq in ((-w[:, None] + (u[:, :m] + w[:, None]) * k, slope[:, :m]), (w[:, None] - (w[:, None] - u[:, m - 1:]) * k, slope[:, m - 1:])):
        X = place(uu, vq, -1); X[:, :, 1] -= .02; F.append(g.sheet(uu, vq, X, FRONT, 1, keep=(uu / neck) ** 2 + (vq / scoop) ** 2 > 1, bend=bend, fric=fric))
    F = np.concatenate([F[0], F[1][:, 1:]], 1); B = g.sheet(u, slope, place(u, slope, 1), JACKET, 1, keep=(u / neck) ** 2 + (slope / .022) ** 2 > 1, bend=bend, fric=fric, flip=True)
    g.pin(B[:2][(np.abs(u[:2]) > neck * .8) & (np.abs(u[:2]) < neck + .05)], 'chest'); ok = np.abs(u[0]) > neck; g.weld(F[0][ok], B[0][ok]); g.weld(F[A:, 0], B[A:, 0]); g.weld(F[A:, -1], B[A:, -1]); S = []
    for s, col, shj, wr, part in ((-1, 0, SHR, WRR, SLEEVER), (1, -1, SHL, WRL, SLEEVEL)):
        N = 2 * A; Rs = int(round(sleeve / h)) + 1; vs = np.arange(Rs) * h; ws = np.interp(vs / vs[-1], [0, .12, .55, 1.], [arm * 2, bicep, (bicep + cuff) / 2 * .97, cuff]); us = (np.arange(N)[None] / N - .5) * ws[:, None]
        a, q = P[shj:shj + 3], P[wr:wr + 3]; d = unit(q - a); up = unit(np.cross(np.cross(d, V(0, 0, 1)), d)); fr = V(0, -1, 0); X = np.zeros((Rs, N, 3)); th = 2 * math.pi * np.arange(N) / N
        for r in range(Rs): cen = a + d * (.07 + vs[r]); rad = ws[r] / 2 / math.pi; X[r] = cen + np.cos(th)[:, None] * rad * up + np.sin(th)[:, None] * rad * fr
        J_ = g.sheet(us, np.repeat(vs[:, None], N, 1), X, part, 1, cyc=True, bend=bend, fric=.5, flip=s > 0); g.weld(J_[0], np.r_[F[:A + 1, col], B[A - 1:0:-1, col]]); S.append(J_)
        Rt = int(round(turn / h)) + 1; vt = vs[-1] + np.arange(Rt) * h; Xt = np.array([X[-1 - r] + (X[-1 - r] - X[-1 - r].mean(0)) * (.10 + .10 * min(r, 2)) for r in range(Rt)]); wt = ws[-1] * (1 + .06 * np.minimum(np.arange(Rt), 2)); ut = (np.arange(N)[None] / N - .5) * wt[:, None]                       # the cuff: the same cloth, going up again outside
        T_ = g.sheet(ut, np.repeat(vt[:, None], N, 1), Xt, part, 1, cyc=True, bend=bend, fric=.5, flip=s < 0); g.weld(T_[0], J_[-1]); g.link(T_[-1], J_[-Rt], .014, 1e-6)
    return F, B, S
def collar(g, P, tall=.112, h=.0125, r=.106, flare=.014, lift=.022, wide=.72):
    """turned up: a stiff pale band round the back of the neck, open in front, its two ends standing away from the jaw. It does not hang, it is carried"""
    C, R = 47, int(round(tall / h)) + 1; a = np.linspace(-1, 1, C) * math.pi * wide; v = np.arange(R) * h; o = P[C7:C7 + 3]; X = np.zeros((R, C, 3)); k = np.abs(a) / (math.pi * wide)
    for i in range(R): q = 1 - v[i] / v[-1]; rad = r + flare * q ** 1.4 + .016 * q * k ** 4; X[i] = np.column_stack([o[0] + rad * 1.06 * np.sin(a), o[1] - .012 + rad * np.cos(a), o[2] + lift + tall * q * (1 - .20 * k ** 2) - .060 * k ** 2.2])
    I = g.sheet(np.repeat((a * r)[None], R, 0), np.repeat(v[:, None], C, 1), X, COLLAR, 1, bend=3., fric=.6); g.pin(np.ravel(I), 'chest'); return I
_ST = dict(pc=(-.045, -.020, .966), pel=(6, -5, -6), che=(-2, 17, 5), neck=(0, 31, -3), look=(0, -6, -4), footr=(-.075, .03, .105), footl=(.150, -.08, .105), toer=-8, toel=24, kneer=(-.15, -1, 0), kneel=(.4, -1, 0), pocket=0., side=1)
_UP = {**_ST, 'pc': (0, .0, .970), 'pel': (0, -2, 0), 'che': (0, 16, 0), 'neck': (0, 30, 0), 'look': (0, -8, 0), 'footr': (-.11, .02, .105), 'footl': (.11, .02, .105), 'toel': 8}
POSES = {
 'STAND': {**_ST, 'wr': (-.335, -.070, .915), 'wl': (.320, -.080, .920), 'poler': (-.6, .8, 0), 'polel': (.7, .8, 0), 'handr': dict(f=(.05, -.2, -.95), n=(1, .2, 0)), 'handl': dict(f=(-.02, -.22, -.95), n=(-1, .2, 0))},
 'CHILD': {**_UP, 'wr': (-.140, -.275, 1.015), 'wl': (.140, -.275, 1.015), 'poler': (-1., .15, -.35), 'polel': (1., .15, -.35), 'handr': dict(f=(.12, -.90, -.42), n=(0, -.42, -.90), curl=(.18, .30, .22)), 'handl': dict(f=(-.12, -.90, -.42), n=(0, -.42, -.90), curl=(.18, .30, .22))},
 'LEAN': {**_UP, 'pc': (0, .06, .940), 'pel': (0, 16, 0), 'che': (0, 40, 0), 'neck': (0, 52, 0), 'look': (0, -50, 5), 'wr': (-.150, -.640, 1.120), 'wl': (.150, -.640, 1.120), 'poler': (-1., .0, 1.2), 'polel': (1., .0, 1.2), 'handr': dict(f=(.2, -.7, .6), n=(1, .0, .2)), 'handl': dict(f=(-.2, -.7, .6), n=(-1, .0, .2)), 'legs': 0, 'scarf': dict(lean=46, tall=.40, up=.022, drop=.100)},
 'WORK': {**_UP, 'wr': (-.200, -.200, .930), 'wl': (-.010, -.330, 1.440), 'poler': (-1., .4, -.5), 'polel': (.7, .1, -1.), 'legs': 0, 'cuffs': 1, 'scarf': dict(lean=12)},
}
WEAR = [('trousers', dict(inseam=.87, h=.017)), ('coat', dict(COAT)), ('collar', dict(tall=.104, r=.104, flare=.012, lift=.020, wide=.70))]
LATE = [('cowl', dict(circ=.63, tall=.46, up=.068, tilt=0., folds=4, drop=.125, bend=.14, lean=22))]
_n = lambda l, h: int(round(l / h)) * h
SIZES = {TROUSER: 86 * .017, FRONT: _n(COAT['length'], COAT['h']), JACKET: _n(COAT['length'], COAT['h']), SLEEVER: _n(COAT['sleeve'], COAT['h']), SLEEVEL: _n(COAT['sleeve'], COAT['h'])}
def hang(g, body, frames, settle=1.0, move=.9, sub=600, thick=.006, h=.0105, extra=.004, damp=1.6, on=None):
    """cloth.drape, and `on`: clothes already worn, which hold this up and do not move"""
    n = len(g.x); kd, fr, np_ = g.k, g.fr, g.np_; X = g.x.copy()
    if on is not None: X = np.concatenate([X, on]); kd = np.r_[kd, np.full(len(on), 99)]; fr = np.r_[fr, np.zeros(len(on))]; np_ = np.r_[np_, np.full(len(on), np_[-1])]
    V_ = np.zeros_like(X); w = np.ones(len(X)); w[n:] = 0; dt = 1. / sub; loc = []; Pl = frames[0]
    for ids, f in g.pinned: o, R = pinframe(frames[0], f); loc.append((X[ids] - o) @ R.T); w[ids] = 0
    n0, n1 = int(move * sub), int((move + settle) * sub)
    for s in range(n1):
        t = min(s / n0, 1.) * (len(frames) - 1); i = min(int(t), len(frames) - 2); a = t - i; P = frames[i] * (1 - a) + frames[i + 1] * a; Q = X.copy(); V_[:, 2] -= 9.8 * dt * (w > 0)
        V_ *= 1 - damp * dt * (1 if s < n1 * .75 else 6); q = np.linalg.norm(V_, axis=1, keepdims=True); V_ *= np.minimum(1, 3. / (q + 1e-9)); X = X + V_ * dt
        for (ids, f), l in zip(g.pinned, loc): o, R = pinframe(P, f); X[ids] = o + l @ R
        cons_pass(X, w, g.ci, g.cj, g.cl, g.cc, g.c1, None, dt * dt); cons_pass(X, w, g.ci[::-1], g.cj[::-1], g.cl[::-1], g.cc[::-1], g.c1[::-1], None, dt * dt)
        if s % 3 == 0: self_pass(X, w, np_, g.ni, h, kd, extra)
        body_pass(body, X, Q, w, kd, fr, P, Pl, thick); Pl = P; V_ = (X - Q) / dt
    g.x = X[:n]; return g
_mem = {}
def _pose(p): return {**EASY, **(POSES[p] if isinstance(p, str) else p)}
def dressed(pose, say=True):
    """the pose vector and the cloth hung on it; remembered on disk"""
    d = _pose(pose); key = hashlib.md5((repr(sorted(d.items())) + repr(WEAR) + repr(LATE) + 'v3').encode()).hexdigest()[:12]
    if key in _mem: return _mem[key]
    f = HERE / f'cache/{key}.npz'
    if not f.exists():
        t = time.time(); via = blend(EASY, {k: v for k, v in d.items() if k not in ('via', 'cuffs', 'legs', 'scarf')}, .5); fx = walk([EASY, *d.get('via', [via]), {k: v for k, v in d.items() if k not in ('via', 'cuffs', 'legs', 'scarf')}], 14); ms = []
        for wear, fr, sim in ((WEAR, fx, dict(move=1.1, settle=1.0)), ([(n, {**k, **d.get('scarf', {})}) for n, k in LATE], np.array([fx[-1], fx[-1]]), dict(move=.1, settle=1.5))):
            g = Cloth(); made = {n: globals()[n](g, fr[0], **k) for n, k in wear if not (n == 'trousers' and d.get('legs') == 0)}
            if d.get('cuffs') and 'coat' in made: [g.pin(S[-1], f_) for S, f_ in zip(made['coat'][2], ('handr', 'handl'))]                          # held at the wrist: a sleeve cannot ride up
            g.done(); on = None
            if ms: on = ms[0]['v']; on = on[on[:, 2] > fr[-1][W0 + 2] - .05][::3]
            hang(g, flesh, fr, on=on, **sim); ms.append(finish(g, smooth=12, plane=2))
        n = len(ms[0]['v']); m = {k: np.concatenate([ms[0][k], ms[1][k] + (n if k == 'f' else 0)]) for k in ms[0]}; T = m['v'][m['f']]; B, A, o = tree(T.min(1), T.max(1)); f.parent.mkdir(exist_ok=True); q = f.with_suffix(f'.{os.getpid()}.tmp.npz')
        np.savez(q, P=fx[-1], v=m['v'], f=m['f'][o], n=m['n'][o], uv=m['uv'][o], part=m['part'][o], rim=m['rim'][o], B=B, A=A); os.replace(q, f)
        if say: print(f'  cloth hung in {time.time() - t:.0f} s -> {f.name}', file=sys.stderr, flush=True)
    z = np.load(f); m = {k: z[k] for k in z.files}; m['f'] = m['f'].astype(np.int64); m['part'] = m['part'].astype(np.int64); m['rim'] = m['rim'].astype(np.int64); m['uv'] = m['uv'].astype(np.float64); m['n'] = m['n'].astype(np.float64)
    part = np.zeros(len(m['v']), np.int64); part[m['f'].ravel()] = np.repeat(m['part'], 3); m['vpart'] = part; vv = np.zeros(len(m['v'])); vv[m['f'].ravel()] = m['uv'][..., 1].ravel(); m['vv'] = vv; _mem[key] = m; return m
def _axes(yaw, pitch, roll):
    ya, pi_, ro = [math.radians(q) for q in (yaw, pitch, roll)]; F = V(math.sin(ya) * math.cos(pi_), -math.cos(ya) * math.cos(pi_), math.sin(pi_)); X = V(math.cos(ya), math.sin(ya), 0); U = np.cross(X, -F); U = U if U[2] > 0 else -U; return np.array([X * math.cos(ro) + U * math.sin(ro), F, U * math.cos(ro) - X * math.sin(ro)])
def posed(pose, look=(0, 0, 0), breath=0., sway=0., shake=(0, 0), hands=('bare', 'bare'), arml=(0, 0, 0), armr=(0, 0, 0)):
    """the same cloth, moved a little: -> pose vector, triangles and their tree"""
    m = dressed(pose); d = _pose(pose); P = np.zeros(900); P[:len(m['P'])] = m['P']; v = m['v'].copy(); N = m['n']; c7 = P[C7:C7 + 3].copy(); zw = P[W0 + 2]; zs = c7[2]; R0 = P[HM:HM + 9].reshape(3, 3).copy(); l0 = d['look']; R1 = _axes(l0[0] + look[0], l0[1] + look[1], l0[2] + look[2]); D = R1.T @ R0; piv = c7 + V(0, 0, .05)
    # breath: the chest fills and the shoulders go up; a hand that is resting on something stays there
    b = breath * .0085; arm = (m['vpart'] == SLEEVEL) | (m['vpart'] == SLEEVER); w = sm(zw - .02, zs - .06, v[:, 2]); w = np.where(arm, w * (1 - sm(.12, .42, m['vv'])) + 0, w); ch = np.exp(-((v[:, 2] - (zw + .24)) / .14) ** 2) * (~arm)
    v[:, 2] += w * b; v[:, 1] += np.where(v[:, 1] < P[W0 + 1], -1., .35) * ch * breath * .0075; lean = lambda z: np.clip(z / max(zs, .1), 0, 1.1) ** 1.6
    v[:, 1] -= sway * lean(v[:, 2]) * np.where(arm, 1 - sm(.12, .42, m['vv']), 1.)
    mv = V(0, -sway * lean(P[HED + 2]), b); new = piv + D @ (P[HED:HED + 3] - piv) * .55 + (P[HED:HED + 3] - piv) * .45 + mv + V(shake[0], 0, shake[1]); hd0 = P[HED:HED + 3].copy(); P[HED:HED + 3] = new; P[HM:HM + 9] = R1.ravel()
    for i in (C7, SHR, SHL, W0): P[i:i + 3] += V(0, -sway * lean(P[i + 2]), b * float(sm(zw - .02, zs - .06, P[i + 2])))
    for part, off, e_, w_ in ((SLEEVEL, arml, ELL, WRL), (SLEEVER, armr, ELR, WRR)):
        if any(off): off = np.asarray(off, float); k = m['vpart'] == part; v[k] += sm(.06, .46, m['vv'][k])[:, None] * off; P[e_:e_ + 3] += off * .5; P[w_:w_ + 3] += off
    # the cowl goes some of the way round with the head
    s = m['vpart'] == SCARF; k = (.62 * sm(c7[2] - .035, hd0[2] - .05, v[s, 2]))[:, None]; q = v[s] - piv; v[s] = piv + q * (1 - k) + (q @ D.T) * k + mv * k
    if abs(D - np.eye(3)).max() > 1e-6: N = N.copy(); t = m['part'] == SCARF; n = N[t] * .6 + (N[t] @ D.T) * .4; N[t] = n / np.linalg.norm(n, axis=-1, keepdims=True)
    T = v[m['f']]; B = m['B'].copy(); refit(B, m['A'], T)
    P[SHOW] = hands[0] is not None; P[SHOW + 1] = hands[1] is not None
    for part, l in SIZES.items(): P[LEN + part] = l
    return P, (B, m['A'], T, N, m['uv'], m['part'], m['rim'])

# ------------------------------------------------------------------ a layer
class Layer:
    """img (linear, H*ss x W*ss x 3), M, Z, and what it was made from"""
    def joint(s, n): i = dict(handr=WRR, handl=WRL, elbowr=ELR, elbowl=ELL, head=HED, chest=W0, shoulderr=SHR, shoulderl=SHL, footr=ANR, footl=ANL)[n]; return s.R.T @ s.P[i:i + 3] + s.at
def _dome(n): i = np.arange(n) + .5; z = 1 - 2 * i / n; t = i * 2.399963; r = np.sqrt(1 - z * z); return np.column_stack([r * np.cos(t), r * np.sin(t), z])
def _patch(d, half, n): d = np.asarray(d, float) / np.linalg.norm(d); a = np.cross(d, [0, 0, 1.]); a = a / np.linalg.norm(a) if np.linalg.norm(a) > 1e-6 else np.array([1., 0, 0]); b = np.cross(a, d); i = np.arange(n) + .5; r = np.sqrt(i / n) * math.tan(math.radians(half)); t = i * 2.399963; v = d + (r * np.cos(t))[:, None] * a + (r * np.sin(t))[:, None] * b; return v / np.linalg.norm(v, axis=1, keepdims=True)
def person(cam, W, H, pose='STAND', at=(0, 0, 0), yaw=0., look=(0, 0, 0), open=.6, gaze=(0, 0), eye_at=None, eyes=1., breath=0., sway=0., shake=(0, 0), lights=(), amb=.16, gate=None, soft=.06, hands=('bare', 'bare'), ss=2, pitch=None, step=4, rays=(20, 9), ramps=None, catch=(-.030, .032), brow=.35, smile=.35, eyehard=0., lower=0., tight=0., lift=0., wet=0, arml=(0, 0, 0), armr=(0, 0, 0), _head=None):
    P, mesh = posed(pose, look, breath, sway, shake, hands, arml, armr); P[EB] = brow; P[EK] = eyehard; P[ES] = smile; P[EW] = lower; P[EQ] = tight; P[EL] = lift; P[ET] = wet; w, h = W * ss, H * ss; a = math.radians(yaw) + math.pi; c, s = math.cos(a), math.sin(a); R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.]]); at = np.asarray(at, float)          # R: from the world's axes to theirs
    if _head is not None: at = np.asarray(_head, float) - R.T @ P[HED:HED + 3]
    C = cam.row().copy(); C[0:3] = R @ (C[0:3] - at)
    for k in (3, 6, 9): C[k:k + 3] = R @ C[k:k + 3]
    hd = P[HED:HED + 3]; far = np.linalg.norm(C[:3] - V(0, 0, 1)) + 3.; eps = .5 / C[12] / w; dist = max(np.linalg.norm(C[:3] - hd), .05); P[PXU] = dist / C[12] / W / SK; o = np.ravel(open); P[EO:EO + 2] = (o[0], o[-1]); P[ELX:ELX + 2] = catch
    for k, sg in enumerate((-1, 1)):
        if eye_at is not None: q = R @ (np.asarray(eye_at, float) - at) - on_head(P, sg * .285, .585, .028); q = P[HM:HM + 9].reshape(3, 3) @ q; q /= np.linalg.norm(q); g = np.clip([.155 * q[0], .155 * q[2]], -.080, .080)
        else: g = (gaze[0] * .078, gaze[1] * .062)
        P[EG + 2 * k:EG + 2 * k + 2] = g
    LK = np.zeros((max(len(lights), 1), 14)); nS = rays[1]; LS = np.zeros((len(LK), nS, 3)); LK[:, 5] = nS
    for k, l in enumerate(lights):
        p = R @ (np.array(l[1:4], float) - (at if l[0] == 1 else 0)); p = p if l[0] == 1 else unit(p); LK[k, 0:6] = l[0], l[4], l[6], FAM.get(int(l[5]), 0), l[5], nS; LK[k, 6:9] = p; LK[k, 9:12] = R @ np.array(l[7:10], float); LK[k, 12:14] = l[10], l[11]; LS[k] = p + _dome(nS) * soft if l[0] == 1 else _patch(p, soft * 60, nS)
    M, F, Z, N, S = first(w, h, C, P, *mesh, far, eps); B, A, T = mesh[:3]; dome = _dome(rays[0] * 2); tol = .012 + .006 * dist * step / C[12] / w * 400; O = shade(M, Z, N, C, P, B, A, T, LK, LS, dome, step, .26); O = calmer(O, M, Z, N, step, tol)
    G = np.ones((len(LK), 1, 1), np.float32)
    if gate is not None:
        j, i = np.nonzero(M >= 0); d = burin.rays(cam, w, h)[j, i]; X = cam.eye + d * Z[j, i][:, None]; G = np.ones((len(LK), h, w), np.float32)
        for k in range(len(lights)): G[k, j, i] = gate(k, X[:, 0], X[:, 1], X[:, 2])
    Tn, Fa = join(M, Z, N, S, O, C, P, B, A, T, LK, LS, dome, step, .26, tol, amb, G, float(eyes), len(RAMPS)); rp = np.zeros((ROW * len(RAMPS), 8), np.int64); nr = np.full(len(rp), 2, np.int64)
    for q, tab in enumerate(RAMPS):
        tab = {**tab, HANDRM: HAND[hands[0] or 'bare'][q], HANDLM: HAND[hands[1] or 'bare'][q], **((ramps or {}).get(q, {}) if ramps else {})}
        for m, r in tab.items(): rp[q * ROW + m, :len(r)] = r; nr[q * ROW + m] = len(r)
    M2 = np.where(M >= 0, M + ROW * Fa, -1).astype(np.int64); img = burin.engrave(M2, Tn, F, np.full((h, w), -1, np.int8), rp, nr, np.ones(len(rp), np.int64), (pitch or 6.5 * H / 1080) * ss, .08, burin.LIN)
    L = Layer(); L.img, L.M, L.Z, L.T, L.P, L.C, L.R, L.at, L.ss, L.cam, L.W, L.H = img, M, Z, Tn, P, C, R, at, ss, cam, W, H; return L
def close(cam, W, H, head=(0, 0, 0), **k): return person(cam, W, H, _head=head, **k)
def over(img, Z, L): k = L.Z < Z; img[k] = L.img[k]; Z[k] = L.Z[k]; return img, Z
def show(L, back=0): i = L.img.copy(); i[L.M < 0] = burin.LIN[back]; return burin.down(i, L.ss)
def glass(L):
    """the pixels of each lens: [(rows, cols, u, v, dx, dy, dz) for her right, her left, the loupe]. u to her left, v up, -1..1; d: the direction (world) that the glass, which is a little domed, mirrors there"""
    h, w = L.M.shape; H3 = L.P[HM:HM + 9].reshape(3, 3); out = []; d = burin.rays(L.cam, w, h); D = d @ L.R.T @ H3.T; E = H3 @ (L.C[:3] - L.P[HED:HED + 3]) / SK
    for sg in (-1, 1):
        c, s = math.cos(TILT), math.sin(TILT); n = np.array([s * sg, c, 0.]); a = np.array([c, -s * sg, 0.]); o = np.array([LX * sg, LY, LZ]) + n * .11; den = D @ n; t = np.where(den < -.02, ((o - E) @ n) / np.minimum(den, -.02), -1); p = E + D * t[..., None] - o; u, v = p @ a / (LR_ - .02), p[..., 2] / (LR_ - .02)
        j, i = np.nonzero((t > 0) & (u * u + v * v < 1) & (L.Z / SK > t - .02)); uu, vv = u[j, i], v[j, i]; k = .55; m = n + a * (k * uu)[:, None] + np.array([0, 0, 1.]) * (k * vv)[:, None]; m /= np.linalg.norm(m, axis=1, keepdims=True); q = D[j, i]; r = q - 2 * (q * m).sum(1, keepdims=True) * m; r = r @ H3 @ L.R; out.append((j, i, uu, vv, r[:, 0], r[:, 1], r[:, 2]))
    ca, sa, ce, se = math.cos(LUA), math.sin(LUA), math.cos(LUE), math.sin(LUE); n = np.array([sa * ce, ca * ce, se]); a = np.array([ca, -sa, 0.]); b = np.array([-sa * se, -ca * se, ce]); o = np.array([LUX, LUY, LUZ]) + n * .02                      # the third: the loupe
    den = D @ n; t = np.where(den < -.02, ((o - E) @ n) / np.minimum(den, -.02), -1); p = E + D * t[..., None] - o; u, v = p @ a / (LUR - .03), p @ b / (LUR - .03); j, i = np.nonzero((t > 0) & (u * u + v * v < 1) & (L.M == LGLASS)); uu, vv = u[j, i], v[j, i]; m = n + a * (.4 * uu)[:, None] + b * (.4 * vv)[:, None]; m /= np.linalg.norm(m, axis=1, keepdims=True)
    q = D[j, i]; r = q - 2 * (q * m).sum(1, keepdims=True) * m; r = r @ H3 @ L.R; out.append((j, i, uu, vv, r[:, 0], r[:, 1], r[:, 2])); return out
def reflect(L, f, reg=10, k=1.):
    """draw on the glass: f(u, v, dx, dy, dz) -> 0..1, laid over the eye in register reg"""
    for j, i, *q in glass(L): a = (np.clip(f(*q), 0, 1) * k)[:, None].astype(np.float32); L.img[j, i] = L.img[j, i] * (1 - a) + burin.LIN[reg] * a
    return L

# ------------------------------------------------------------------ a good hand, bare or in a black glove: common/hand.py, as a layer
sys.path.insert(0, str(HERE.parent / 'common'))
import hand as HN
@njit(fastmath=True)
def hand_sc(x, y, z, P): d, m = HN.hand(x, y, z, P); return d * .9, m
@njit(parallel=True, fastmath=True)
def hand_trace(X0, Y0, w, h, W, H, C, P, L, amb, eps, far, rim, bare=0.):
    """burin.trace of the hand alone, for the w x h samples from X0, Y0 on (window/film.py's trace_in)"""
    M = np.full((h, w), -1, np.int16); T = np.zeros((h, w, 1 + L.shape[0]), np.float32); F = np.zeros((h, w), np.float32); Z = np.full((h, w), 1e9, np.float32); R = np.zeros((h, w), np.float32)
    for jj in prange(h):
        for ii in range(w):
            i, j = ii + X0, jj + Y0; sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t = .02; m = -1
            for _ in range(140):
                d, mm = hand_sc(C[0] + dx * t, C[1] + dy * t, C[2] + dz * t, P)
                if d < eps * t + 1e-5: m = mm; break
                t += d
                if t > far: break
            if m < 0: continue
            x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = max(2.5e-4, t * eps * 1.5); a = hand_sc(x + e, y - e, z - e, P)[0]; b = hand_sc(x - e, y - e, z + e, P)[0]; c = hand_sc(x - e, y + e, z - e, P)[0]; g = hand_sc(x + e, y + e, z + e, P)[0]
            nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n; oc = 0.; w_ = 1.
            for q in range(1, 5): hh = .006 * q; oc += max(hh - hand_sc(x + nx * hh, y + ny * hh, z + nz * hh, P)[0], 0.) / hh * w_; w_ *= .6
            ao = clamp(1 - .45 * oc, .15, 1.); T[jj, ii, 0] = ao * (.65 + .35 * nz); ox, oy, oz = x + nx * e * 3, y + ny * e * 3, z + nz * e * 3
            for l in range(L.shape[0]):
                q = L[l]; at = 1.; D = .4
                if q[0] == 0: lx, ly, lz = q[1], q[2], q[3]
                else: lx, ly, lz = q[1] - x, q[2] - y, q[3] - z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D; at = 1. / (1. + (D / q[6]) ** 2)
                nl = (nx * lx + ny * ly + nz * lz + .08) / 1.08
                if nl <= 0: continue
                sh = 1.; s = .003
                for _ in range(40):
                    if s > min(D, .22): break
                    d = hand_sc(ox + lx * s, oy + ly * s, oz + lz * s, P)[0]
                    if d < .0003: sh = 0.; break
                    sh = min(sh, 14 * d / s); s += max(d, .002)
                T[jj, ii, 1 + l] = q[4] * at * nl * sh * (.5 + .5 * ao)
            R[jj, ii] = clamp((.62 - abs(nx * dx + ny * dy + nz * dz)) / .45, 0., 1.) * rim; M[jj, ii] = m; Z[jj, ii] = t; F[jj, ii] = HN.hand_phase(x, y, z, nx, ny, nz, m, P)
            if bare > 0 and (m == HN.SKIN or m == HN.CREASE):                              # what says that a hand is bare: fine creases that do not go from edge to edge (black rings round every joint were read as gloves)
                k = 1 / P[12]; ox, oy, oz = x - P[0], y - P[1], z - P[2]; _, _, part, S, V, Q, _ = HN._all((ox * P[3] + oy * P[4] + oz * P[5]) * k, (ox * P[6] + oy * P[7] + oz * P[8]) * k, (ox * P[9] + oy * P[10] + oz * P[11]) * k, P)
                if part < 5 and Q > 0:
                    o = HN.O + HN.ST * part; j1, j2 = P[o + 37], P[o + 38]; b1 = .0009 * (1 - (V / .006) ** 2); q = min(min(abs(S - j1 - b1), abs(S - j1 + .0016 - b1)), abs(S - j2 - b1)); m = HN.CREASE if q < bare * (1 - (V / .0046) ** 2) and Q > abs(V) else HN.SKIN; M[jj, ii] = m
    return M, T, F, Z, R
SKINS = {'bare': {0: [0, 1, 14, 14, 14, 14], 1: [14, 14, 14, 14, 10], 2: [0, 0, 1, 8], 3: [0, 0], 4: [0, 14, 14, 14]}, 'glove': {0: [0, 0, 0, 8, 9, 10], 1: [0, 0, 0, 8, 9, 10], 2: [0, 0, 0, 8, 9, 10], 3: [0, 0], 4: [0, 0, 0, 8]}}
def hand_layer(cam, W, H, P, lights, kind='bare', amb=.14, ss=2, pitch=None, rim=0., ramps=None):
    """the hand by itself -> the same kind of layer person() gives. rim: light from behind shining through the edges of the fingers. All lights are one colour here: the skin's own (E) or the leather's (black, with 8 9 A along its edges)"""
    w, h = W * ss, H * ss; C = cam.row(); c = HN._world(P, P[26:29]); r = P[29] * P[12] * 1.05; q = c - cam.eye; f = q @ cam.f; k = cam.mm / 36 * w; cx, cy, R = w / 2 + q @ cam.r / f * k, h / 2 - q @ cam.u / f * k, r / max(f - r, .03) * k
    X0, X1, Y0, Y1 = max(int(cx - R), 0), min(int(cx + R) + 1, w), max(int(cy - R), 0), min(int(cy + R) + 1, h)
    if f < r * 1.3: X0, X1, Y0, Y1 = 0, w, 0, h                                            # so near that part of it is beside or behind the eye
    L = Layer(); L.ss = ss; L.img = np.zeros((h, w, 3), np.float32); L.M = np.full((h, w), -1, np.int16); L.Z = np.full((h, w), 1e9, np.float32)
    if X1 <= X0 or Y1 <= Y0: return L
    M, T, F, Z, Rm = hand_trace(X0, Y0, X1 - X0, Y1 - Y0, w, h, C, P, np.array(lights, float).reshape(-1, 14), amb, .5 / C[12] / w, f + r, rim, .00034 if kind == 'bare' else 0.); tone = (T[..., 0] * amb + T[..., 1:].sum(-1) + Rm).astype(np.float32); rp = np.zeros((8, 8), np.int64); nr = np.full(8, 2, np.int64)
    for m, s in {**SKINS[kind], **(ramps or {})}.items(): rp[m, :len(s)] = s; nr[m] = len(s)
    L.img[Y0:Y1, X0:X1] = burin.engrave(M.astype(np.int64), tone, F, np.full(M.shape, -1, np.int8), rp, nr, np.ones(8, np.int64), (pitch or 6.5 * H / 1080) * ss, .08, burin.LIN); L.M[Y0:Y1, X0:X1] = M; L.Z[Y0:Y1, X0:X1] = Z; return L
if __name__ == '__main__':
    if sys.argv[1:2] == ['bake']: [dressed(p) for p in POSES]
