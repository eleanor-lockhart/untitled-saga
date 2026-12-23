"""The person, for everybody's shots: a layer with a depth, lit by YOUR lights, that you put into YOUR set.

    import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / 'window')); import cast

    L = cast.person(cam, W, H, pose='STAND', at=(0, 0, 0), yaw=0., lights=[...])      the whole figure (or as much as the camera sees)
    L = cast.close(cam, W, H, head=(0, 0, 0), yaw=0., look=(0, 0, 0), lights=[...])     the same person, placed by the middle of the HEAD: for close-ups
    img, Z = cast.over(img, Z, L)                                                       into your picture, by depth
    cast.show(L)                                                                        by itself on black, uint8 (H, W, 3)

L.img  linear float32 (H * ss, W * ss, 3), engraved, 0 where there is nobody      L.M  material, -1 where there is nobody      L.Z  distance along the ray, as burin.trace gives it
Your own picture has to be the same size: render at ss = 2, engrave, cast.over(...), and burin.down(img, 2) last.

PLACE    world metres, z up. yaw 0 faces +y, turning to their left with + (the same as props.stance). close(): `head` is where the middle of the head goes. The front of the lenses is .10 ahead of it, the snout .15.
LOOK     look=(turn, nod, tilt) degrees, added to the pose: turn to their left +, nod up +, tilt their left ear up +. Up to about 35 either way without a new cloth.
EYES     open=.6 (0 shut, .6 tired and awake, 1 wide; or (their right, their left)); gaze=(x, y), each -1..1, x to their left, y up; or eye_at=(x, y, z), a point in the world both eyes look at.
         An eye shows only when a light gets into the lens from in front. eyes=1.0 multiplies that light.
         brow=0..1 raises the inner ends of the brows (sad, or afraid); below 0 they come down (anger, pain). lift=metres of nothing, -.06..+.06: both brows down or up. lower=-.03..+.04: the lower lids drop (fear) or rise (a smile, a squint).
         tight=0..1: squeezed shut, with folds (use it with open=0). open may go to 1.3: white all round. wet=1: a second, small point of light low on the eye. eyelight=0..1: how much of the light reaches the eye whatever the ring of the lens shades. seal=1: the lids meet all along when open is 0, however the brows slant. glint: the radius of the catch-light. iris: its size, 1 as built. darn=False: a cap without the darn over their left eye (close to, it reads as a moth hole). eyehard=0..1: 0 the light in there is soft, 1 it models the lids and the cheek and leaves the rest dark: for a lamp from below.
BREATH   breath=clock.lung(id, t): chest, shoulders and cowl rise. sway=metres the top of them has moved forward (keep it under .02). shake=(x, z) metres, the head only.
LIGHTS   the rows you give burin.trace: burin.light(kind, pos, power, cls, reach, aim, cone). cls chooses what they turn into in that light:
           -1 or 10 cold and white | 14 orange (sunset, other people's lamps) | 15 THEIR LAMP ONLY | 13 the hunt's red | 3 the tunnel's violet | 11, 12 blue
         Where two lights of different colours meet there is a dark seam, never a jump. soft= how big the lights are (metres for a lamp, x 60 degrees for a sun), .06
GATE     gate=f(k, X, Y, Z) -> 0..1 for light k at world points (numpy arrays): bands sliding over the mask, a shutter, the shadow of a handle.
GLASS    cast.glass(L) -> list of (rows, cols, u, v, dx, dy, dz): the pixels of each lens, u v -1..1 across it, and the direction it mirrors. cast.reflect(L, f, reg) draws f(u, v, dx, dy, dz) -> 0..1 in register reg.
HANDS    hands=('wrap', 'wrap'), their right then their left: 'wrap', 'bare', or None to leave it out and draw your own. L.joint('handr' | 'handl' | 'elbowr' | 'elbowl' | 'head' | 'chest') -> world point
ARMS     arml=(x, y, z), armr=...: metres (the pose's own axes) that the wrist is away from where the pose has it; the sleeve goes along. For a hand that arrives: draw the hand yourself (hands=None on that side).
POSES    STAND, WINDOW, HOLD (right hand out in front with something in it), CATCH (lamp up at the chest, both hands), SEAT, REACH (seated, right hand up; both have whole sleeves since 21:45). Or your own dictionary: see POSES and round2/anarchist/figure.EASY.
         A new pose hangs its cloth once (about 20 s) and remembers it in cache/.   python cast.py bake   fills it. Local axes of a pose dictionary: they face -y, +x is their LEFT.

    # a close-up, three quarters to screen right, violet light sliding over it
    cam = Cam((0, 1.6, .02), (0, 0, 0), 60); L = cast.close(cam, 1280, 720, yaw=-28, look=(0, -4, 0), open=.5, gaze=(.2, 0), lights=[light(0, (.5, 1, .4), 1., 3)], gate=lambda k, X, Y, Z: (np.sin(X * 30 + t * 4) > 0) * 1.)
    # the whole figure from behind, one warm lamp
    cam = Cam((1.2, -4, 1.4), (0, 0, 1.0), 50); L = cast.person(cam, 1280, 720, pose='STAND', lights=[light(1, (1.5, 1.5, 1.6), 2., 14, 2.)], breath=.5)

Do not call a file of your own cloth.py, figure.py, garments.py or pilot_body.py: those names are taken by what this imports."""
import sys, math, hashlib, time, os
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; _p = str(ROOT / 'saga/designs/round2/anarchist'); sys.path.insert(0, _p)
from garments import *
import cloth as _cloth, figure as _figure, garments as _garments
sys.path.remove(_p)
import cv2, burin
from numba import njit, prange
OPT, HO, NH, SHOW, LEN = 434, 460, 26, 640, 650                                      # where things are in the pose vector (figure.py has the rest)
EO, EG, PXU, ELX, EB, EK = 700, 702, 706, 707, 709, 710                              # eyes: open x 2, gaze x 2 x 2; one pixel in skull units; where the catch-light is (2); brows; how hard the light on the eyes is
EW, EQ, EL, ET, EH, ES, EC, EI, ND = 711, 712, 713, 714, 715, 716, 717, 718, 719                                 # lower lids (+ up, - down); squeezed tight 0..1; brows, both ends (+ up); a second, low point of light 0 or 1; how much of the light passes the ring; the lids meet when they shut. All 0: as it was
PLATE, SEAM, BARREL, RIMG, RUBBER, ORING, SLOT, CAN, CANC, HOSEM, CAPM, BANDM, DARN, SKINM, LIDM, LASH, WHITEM, IRISM, PUPILM, NECKM, BOOTM, SOLEM, HANDRM, HANDLM, SHIRTM, CATCH = range(26)
CL, ROW = 30, 64                                                                     # cloth: CL + part, its inside CL + 10 + part, a second colour CL + 20 + part; ROW: materials to a family of light

# ------------------------------------------------------------------ the head
LX, LZ, LR_, TILT, LY = .345, .0, .262, .13, .735
@njit(**J)
def tilt_(P): return .10 - .42 * P[EB]
@njit(**J)
def lid_(P, k):
    """how high the edge of the upper lid is, over the middle of the eye"""
    o = P[EO + k]; return -.060 + .150 * o + .40 * P[EG + 2 * k + 1] * o + P[EW] * max(1. - o * 2.5, 0.) + P[ES] * clamp(1 - o / .30, 0., 1.) * (.10 * P[EG + 2 * k + 1] - .006)
@njit(**J)
def slant_(P, k):
    """how the edge of the upper lid slants; as it shuts (ES) it comes to lie along the lower one"""
    u = P[ES] * clamp(1 - P[EO + k] / .30, 0., 1.); return tilt_(P) * (1 - u) + (.40 * P[EQ] - .10) * u
@njit(**J)
def lens(ax, y, z):
    c, s = math.cos(TILT), math.sin(TILT); u, w = ax - LX, y - LY; return u * c - w * s, z - LZ, u * s + w * c
@njit(fastmath=True, cache=True)
def shell(X, Y, Z):
    d = ell(X, Y - .02, Z - .16, .70, .84, .80); return smin(d, ell(X, Y - .16, Z + .42, .52, .66, .62), .35)
@njit(fastmath=True, cache=True)
def face(X, Y, Z, P):
    """what can be seen through a lens: a brow, a cheek, an eye"""
    ax = abs(X); k = 0 if X < 0 else 1; d = ell(X, Y - .10, Z + .02, .60, .60, .80); d = smin(d, ell(ax - .40, Y - .47, Z + .20 - .050 * P[EQ] - .35 * max(P[EW], 0.), .19, .20, .15), .14); d = smax(d, -ell(ax - .285, Y - .84, Z - .025, .20, .19, .135), .10)
    d = smin(d, cap(ax, Y, Z, .08, .69, .185 + .075 * P[EB] + P[EL], .49, .50, .205 - .035 * P[EB] + P[EL], .064, .05), .09); d = smin(d, cap(X, Y, Z, 0., .70, .12, 0., .86, -.22, .055, .075), .07); m = SKINM
    ex, ey, ez = ax - .285, Y - .585, Z - .028; r = ln(ex, ey, ez); q = clamp(1 - (ex / .168) ** 2, 0., 1.) ** .7; sx = ex * (1. if X > 0 else 1.); gz = P[EG + 2 * k + 1]
    top = lid_(P, k); lid = r - .171; up = ez - top * q - slant_(P, k) * ex * q; dn = -ez - (.060 - P[EW]) * q - (.10 - .40 * P[EQ] * P[ES] * clamp(1 - P[EO + k] / .30, 0., 1.)) * ex * q + .10 * gz; lid = max(lid, min(min(-up, -dn), ey))
    if lid < d: d = lid; m = LIDM
    if r - .155 < d:
        d = r - .155; m = WHITEM; qx = ex - P[EG + 2 * k] * (1. if X > 0 else -1.); qz = ez - gz; rr = math.hypot(qx, qz)
        if rr < .080 * (1 - P[EI]): m = IRISM
        if rr < .036 * (1 - P[EI]): m = PUPILM
    return d, m
@njit(fastmath=True, cache=True)
def cap_edge(X, Y, Z): return (Z - .100 - .70 * Y) * .82
@njit(fastmath=True, cache=True)
def gear(X, Y, Z, P):
    """the head and everything on it, in skull units: X their left, Y forward, Z up"""
    ax = abs(X); base = shell(X, Y, Z); m = RUBBER; u, v, w = lens(ax, Y, Z); r = math.hypot(u, v)
    d = smax(base - .010, -(Y - .04 - .10 * Z), .06); d = smax(d, -(Z + .93), .05); c, s = math.cos(.27), math.sin(.27); al = (Y - .55) * c - (Z + .44) * s; pv = (Y - .55) * s + (Z + .44) * c; rr = math.hypot(X, pv)
    q = smax((rr - (.355 - .37 * al)) * .93, max(al - .44, -al - .10), .05); d = smin(d, q, .15); d = smax(d, -max(r - LR_ + .03, -(w + .30)), .02)
    # the brow: one white dome from the cap to the eyes, standing a little off the rubber
    p = base - .062 - .035 * math.exp(-((Z - .34) / .26) ** 2 - (X / .50) ** 2); low = .035 - .15 * ss(.13, .03, ax) - .05 * ss(.50, .78, ax); p = smax(p, low - Z, .030); p = smax(p, Z - .95, .04); p = max(p, -(base + .01)); p = smax(p, .02 - Y, .03); p = smax(p, -(r - LR_ - .036), .018)
    if p < d: d = p; m = PLATE
    # the lenses: a black gasket, a plain rim
    b = max(abs(r - LR_) - .024, abs(w + .040) - .175) - .008                                                               # deep enough that no daylight comes in behind the eye
    if b < d: d = b; m = BARREL
    b = max(r - LR_, abs(w + .30) - .06)
    if b < d: d = b; m = NECKM
    b = math.hypot(max(abs(r - LR_ - .002) - .020, 0.), max(abs(w - .145) - .016, 0.)) - .014
    if b < d: d = b; m = RIMG
    # the end of the muzzle: an orange ring round a disc with three tall slanted slots
    b = math.hypot(max(abs(rr - .172) - .020, 0.), max(abs(al - .470) - .050, 0.)) - .014
    if b < d: d = b; m = ORING
    b = max(rr - .165, abs(al - .468) - .016)
    if b < d: d = b; m = SLOT
    # a canister on each cheek
    fx, fy, fz = ax - .485, Y - .50, Z + .50; n0, n1, n2 = .72, .64, -.27; wf = fx * n0 + fy * n1 + fz * n2; rf = math.sqrt(max(fx * fx + fy * fy + fz * fz - wf * wf, 0.)); b = math.hypot(max(rf - .185, 0.), max(abs(wf - .07) - .085, 0.)) - .03; b = max(b, -max(abs(rf - .135) - .010, .165 - wf))
    if b < d: d = b; m = CAN if rf > .135 else CANC
    # the knitted cap: pulled low, its band folded up, slack at the crown
    e = cap_edge(X, Y, Z); k = ell(X, Y + .12, Z - .26, .800, .975, .86); k = smin(k, ell(X, Y + .34, Z - .74, .50, .56, .42), .28); k = smin(k, ell(X, Y + .58, Z + .06, .56, .50, .60), .20); b = smax(k, -(e - .06), .05); m2 = CAPM; g = smax(k - .050, abs(e - .150) - .135, .055)
    if g < b: b = g; m2 = BANDM
    if b < d: d = b; m = m2
    b = smax(ell(X, Y + .10, Z - .16, .715, .87, .80), Y - .30, .05); b = smin(b, ell(X, Y + .16, Z + .40, .50, .58, .50), .25)
    if b < d: d = b; m = NECKM
    if r < LR_ + .03 and w < .20:
        f, mm = face(X, Y, Z, P); f = max(f, r - LR_ + .018)
        if f < d: d = f; m = mm
    return d, m
@njit(fastmath=True, cache=True)
def hose(x, y, z, P, o, r):
    n = int(P[o]); d = 1e9; at = 0.; step = P[o + 1] / (n - 1); c = o + 2 + 3 * (n // 2); q = ln(x - P[c], y - P[c + 1], z - P[c + 2]) - P[o + 1] * .5 - r * 2
    if q > .05: return q, 0.
    for k in range(n - 1):
        a = o + 2 + 3 * k; ux, uy, uz = P[a + 3] - P[a], P[a + 4] - P[a + 1], P[a + 5] - P[a + 2]; px, py, pz = x - P[a], y - P[a + 1], z - P[a + 2]; t = clamp((px * ux + py * uy + pz * uz) / (ux * ux + uy * uy + uz * uz), 0., 1.); q = ln(px - ux * t, py - uy * t, pz - uz * t)
        if q < d: d = q; at = (k + t) * step
    return d - r - .0016 * math.sin(at * 2 * math.pi / .0135), at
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
            q, a = hose(x, y, z, P, HO + k * 90, .0142)
            if q < d: d = q; m = HOSEM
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
@njit(**J)
def knit(X, Y): return math.atan2(X, Y + .12)
@njit(fastmath=True, cache=True)
def folds(ex, ez, up, P):
    """an eye squeezed shut: the skin gathers over it and under it, and runs out in rays from both corners -> how much light is left there"""
    k = P[EQ]
    if k <= 0: return 1.
    w = max(.0085 + .0035 * k, .55 * P[PXU]); s = 1.; b = 1 - clamp(abs(ex) / .19, 0., 1.) ** 2
    for q in (.060, -.050): s = min(s, 1 - .92 * math.exp(-((up - q * (.55 + .45 * b)) / w) ** 2) * ss(.20, .06, abs(ex)))
    for q in (-.50, .10):                                                                                             # crow's feet
        u, v = ex - .125, ez + .035; c, d = math.cos(q), math.sin(q); a = u * c + v * d; s = min(s, 1 - .95 * math.exp(-((v * c - u * d) / w) ** 2) * ss(.0, .03, a) * ss(.17, .09, a))
    for q in (1.05, .45):                                                                                             # and in toward the nose
        u, v = -ex - .130, ez + .02; c, d = math.cos(q), math.sin(q); a = u * c + v * d; s = min(s, 1 - .95 * math.exp(-((v * c - u * d) / w) ** 2) * ss(.0, .03, a) * ss(.17, .08, a))
    return 1 - k * (1 - s)
@njit(fastmath=True, cache=True)
def surface(x, y, z, m, P):
    """what is drawn on a hard thing where it is hit -> material, how much light it keeps, which engraved line"""
    if m == HANDRM or m == HANDLM or m == BOOTM or m == SOLEM: return m, 1., (z - y * .6) * 120
    if m == NECKM or m == SHIRTM: return m, 1., z * 120
    if m == HOSEM: a = hose(x, y, z, P, HO, .0142); b = hose(x, y, z, P, HO + 90, .0142); return m, 1., (a[1] if a[0] < b[0] else b[1]) / .0135 * 2 + .25
    X, Y, Z = to_head(x, y, z, P); ax = abs(X); px = P[PXU]
    if m == PLATE:
        f = (Z - .30 * Y + .30 * X * X) * 30; s = 1.; a = math.atan2(X, Y + .15); w = max(.016, .75 * px)
        if ax < max(.0055, .5 * px) and Z < .9: s = .55                                                               # the faint seam down the middle
        # the mend: from the top of the brow to their right temple, laced with black cord. Measured round the dome: a (azimuth) x .80, Z
        ux, uz = a * .80, Z; best = 9.; bt = 0.; bs = 0.; x0, z0, L = -.02, .72, 0.
        for i in range(1, 17):
            t = i / 16.; x1, z1 = -.02 - .74 * t ** 1.25 + .030 * math.sin(t * 5.2), .72 - .60 * t ** 1.10 - .022 * math.sin(t * 7.); vx, vz = x1 - x0, z1 - z0; l = math.hypot(vx, vz); h = clamp(((ux - x0) * vx + (uz - z0) * vz) / (l * l), 0., 1.); q = math.hypot(ux - x0 - vx * h, uz - z0 - vz * h)
            if q < best: best = q; bt = L + h * l; bs = ((ux - x0) * vz - (uz - z0) * vx) / l
            L += l; x0, z0 = x1, z1
        if best < w * .62: return SEAM, 1., f
        s *= 1 - .45 * math.exp(-(best / .045) ** 2)                                                                  # the two edges turn in
        k = math.floor(bt / .098); h = bt - (k + .5) * .098
        if 0 <= k < 10 and abs(bs) < .098 and best < .10:
            if abs(h - bs * .30 * (1 if k % 2 else -1)) < w * .72: return SEAM, 1., f
            if abs(bs) > .066 and math.hypot(h - bs * .30 * (1 if k % 2 else -1), abs(bs) - .088) < w * 1.05: return SEAM, 1., f
        return m, s, f
    if m == SLOT:
        c, s = math.cos(.27), math.sin(.27); pv = (Y - .55) * s + (Z + .44) * c; q = X * math.cos(.33) + pv * math.sin(.33); t = -X * math.sin(.33) + pv * math.cos(.33); k = clamp(math.floor(q / .092 + .5), -1., 1.); hl = .118 - .030 * abs(k)
        return (SLOT if math.hypot(q - k * .092, max(abs(t) - hl + .024, 0.)) < .024 else ORING), 1., (Z + X * .3) * 34
    if m in (BARREL, RIMG): u, v, w = lens(ax, Y, Z); return m, 1., math.atan2(v, u) * 9
    if m == ORING: return m, 1., math.atan2(Z + .56, X) * 9
    if m in (CAN, CANC): return m, 1., (Y - Z) * 34
    if m in (CAPM, BANDM):
        a = knit(X, Y); rib = math.sin(a * 62); s = .84 + .16 * rib; e = cap_edge(X, Y, Z); f = a * 62 / (2 * math.pi) * 2
        if m == CAPM and e < .33: s *= .45 + .55 * ss(.28, .33, e)                                                      # the shadow the band throws up
        # the darn: a rough square of another wool above their left eye, sewn round with big stitches
        p, q = (a - .50) * .95, Z - .860 - .10 * (a - .5); hx = .150 + .012 * math.sin(q * 40), ; hz = .125 + .010 * math.sin(p * 37)
        if m == CAPM and P[ND] == 0 and Y > 0 and abs(p) < hx[0] + .035 and abs(q) < hz + .035:
            o = max(abs(p) - hx[0], abs(q) - hz); along = p if abs(q) - hz > abs(p) - hx[0] else q
            if abs(o) < .030 and abs(along / .055 - math.floor(along / .055) - .5) < .17: return DARN, .30, Z * 40
            if o < 0: return DARN, .86 + .14 * math.sin(p * 90) * math.sin(Z * 90), Z * 44
        return m, s, f
    if m == LIDM:
        k = 0 if X < 0 else 1; ex, ez = ax - .285, Z - .028; q = clamp(1 - (ex / .168) ** 2, 0., 1.) ** .7; gz = P[EG + 2 * k + 1]; up = ez - lid_(P, k) * q - slant_(P, k) * ex * q
        if -.004 < up < max(.018 + .012 * P[EQ], 1.2 * px) and abs(ex) < .172: return LASH, 1., 0.
        if abs(up - .070) < .008 and q > .2: return m, .45, (Z - .42 * Y) * 40                                           # the fold of the lid
        return m, (1. if up > 0 else .80) * folds(ex, ez, up, P), (Z - .42 * Y + .1 * ax) * 40
    if m in (WHITEM, IRISM, PUPILM):
        k = 0 if X < 0 else 1; qx, qz = X - (.285 if X > 0 else -.285) - P[EG + 2 * k] - P[ELX], Z - .028 - P[EG + 2 * k + 1] - P[ELX + 1]
        if m != WHITEM and math.hypot(qx, qz) < max(.017 + P[EC], 1.1 * px): return CATCH, 1., 0.
        if P[ET] > 0 and math.hypot(qx + 1.9 * P[ELX], qz + 2.35 * P[ELX + 1]) < max(.0125, 1.0 * px): return CATCH, 1., 0.          # across the eye from the first, and low
        if m == IRISM and math.hypot(X - (.285 if X > 0 else -.285) - P[EG + 2 * k], Z - .028 - P[EG + 2 * k + 1]) > .068 * (1 - P[EI]): return PUPILM, 1., 0.
        if P[EH] > 0: ex, ez = X - (.285 if X > 0 else -.285), Z - .028; ex = abs(X) - .285; q = clamp(1 - (ex / .168) ** 2, 0., 1.) ** .7; return m, 1 - .55 * P[EH] * math.exp(-max(lid_(P, k) * q + slant_(P, k) * ex * q - ez, 0.) / .016), Z * 60          # the lid's own shade on the white
        return m, 1., Z * 60
    if m == SKINM:
        b = Z + .115 + .9 * (ax - .285) ** 2; s = 1 - .40 * math.exp(-(b / .016) ** 2) * ss(.17, .10, abs(ax - .285))           # tired: a line under the eye
        if P[EQ] > 0: ex, ez = ax - .285, Z - .028; s *= folds(ex, ez, ez - lid_(P, 0 if X < 0 else 1), P)
        return m, s, (Z - .42 * Y + .1 * ax) * 40
    return m, 1., (Z + .45 * Y) * 34
@njit(fastmath=True, cache=True)
def sewn(part, u, v, vs, x, y, z, inside, rim, P):
    """what is on the cloth: hems, seams, buttons, pockets, patches"""
    m = CL + part; s = 1.; f = vs * 95; L = P[LEN + part]
    if inside: return m + 10, .55, f
    if L > 0 and L - .034 < v < L - .028: s = .35
    if part == TROUSER:
        right = x < P[KNR] * .5 + P[KNL] * .5
        if abs(u) < .0022: s = .4
        if right and .375 < v < .60 and abs(u + .010) < .098:                                                            # a cargo pocket on the outside of their right thigh, with a flap
            a, b = abs(u + .010), v - .375; s = .30 if (a > .092 or b > .219 or abs(b - .060) < .0035) else (.80 if b < .060 else 1.)
        a, b = (abs(u + .100), abs(v - .69)) if not right else (abs(u + .075), abs(v - .83))                                # a patch on the left knee, another lower on the right leg
        if a < .080 and b < (.105 if not right else .070): m = CL + 20 + part; s = .45 if (a > .073 or b > (.098 if not right else .063)) else 1.
    if part == JACKET and rim == 0:
        if y < P[W0 + 1] - .01:
            if abs(u - .030) < .0028: s = .28                                                                             # the edge of the front that is buttoned over
            k = math.floor((v - .16) / .118 + .5); q = math.hypot(u, v - .16 - k * .118)
            if 0 <= k < 5 and q < .0125: return CL + 20 + part, (1. if q < .0095 else .25), f
        elif abs(u) < .0025: s = .35
        if abs(v - .175) < .0025: s = .45                                                                                 # the yoke
    if part == SLEEVEL or part == SLEEVER:
        if v < .006: s = .30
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
                sh = out[1 + l]; op = ao
                if eye:
                    q = .45 * (1 - P[EK]); c = (q + (1 - q) * c) * eyes
                    if P[EH] > 0: q = P[EH] * (1. if WHITEM <= m <= PUPILM else .55); sh = max(sh, q); op = max(ao, q)
                fam[int(LK[l, 3])] += LK[l, 1] * at * c * sh * (.5 + .5 * op) * (G[l, j, i] if g2 else 1.)
            a = 0; v1 = 0.; v2 = 0.
            for k in range(nf):
                if fam[k] > v1: v2 = v1; v1 = fam[k]; a = k
                elif fam[k] > v2: v2 = fam[k]
            To[j, i] = max(amb * ao * (.65 + .35 * nz) * (.5 if eye else 1.) + v1 - .85 * v2, 0.) * S[j, i]; Fa[j, i] = a if v1 > .02 else 0
    return To, Fa

# ------------------------------------------------------------------ what it is made of, in whose light: cold, sunset and lamps (E), their lamp (F), red (D), violet (3), blue (C)
FAM = {-1: 0, 10: 0, 9: 0, 14: 1, 15: 2, 13: 3, 3: 4, 2: 4, 11: 5, 12: 5}
def _ramps():
    o = [{} for _ in range(6)]
    def put(m, *r):
        for k, q in enumerate(r): o[k][m] = q
    #          cold                     E                        F                        D                       violet                blue
    put(PLATE, [1, 2, 8, 9, 10, 10],    [1, 2, 3, 14, 14, 14],   [1, 2, 8, 14, 15, 15],   [0, 1, 2, 13, 13, 9],   [0, 1, 2, 3, 3, 9],   [0, 1, 2, 11, 12, 10])
    put(RIMG,  [0, 1, 8, 9, 10],        [0, 1, 2, 14, 14],       [0, 1, 8, 14, 15],       [0, 1, 2, 13, 13],      [0, 1, 2, 3, 9],      [0, 1, 2, 11, 12])
    for m in (RUBBER, BARREL, BOOTM): put(m, [0, 0, 1, 2, 8], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14], [0, 0, 1, 2, 13], [0, 0, 1, 2, 3], [0, 0, 1, 2, 11])
    for m in (CAN, CANC, HOSEM, SOLEM): put(m, [0, 0, 1, 8, 9], [0, 0, 1, 2, 14], [0, 0, 1, 8, 14], [0, 0, 1, 2, 13], [0, 0, 1, 2, 3], [0, 0, 1, 2, 11])
    for m in (ORING, CL + SLEEVER, CL + BLANKET): put(m, [0, 2, 2, 14, 14], [0, 2, 14, 14, 14], [0, 2, 14, 14, 15], [0, 1, 13, 13, 14], [0, 1, 2, 2, 14], [0, 1, 2, 2, 14])
    put(CL + SCARF, [0, 1, 2, 2, 3, 8], [0, 1, 2, 2, 14, 14], [0, 1, 2, 3, 14, 15], [0, 1, 1, 2, 13, 13], [0, 1, 1, 2, 3, 3], [0, 1, 1, 2, 11, 11])
    for m in (CAPM, BANDM): put(m, [0, 1, 2, 3, 3, 8], [0, 1, 2, 3, 14, 14], [0, 1, 2, 3, 14, 15], [0, 1, 2, 2, 13, 13], [0, 1, 2, 2, 3, 3], [0, 1, 2, 2, 11, 11])
    put(DARN,  [0, 1, 8, 9, 9],         [0, 1, 2, 14, 14],       [0, 1, 8, 14, 15],       [0, 1, 2, 13, 13],      [0, 1, 2, 3, 9],      [0, 1, 2, 11, 12])
    for m in (SKINM, LIDM): put(m, [0, 1, 2, 3, 3], [0, 2, 14, 14, 14], [0, 2, 14, 14, 15], [0, 1, 2, 13, 13], [0, 1, 2, 3, 3], [0, 1, 2, 11, 11])
    put(WHITEM, [0, 1, 8, 9, 10], [0, 2, 9, 10, 10], [0, 2, 9, 10, 10], [0, 2, 13, 9, 10], [0, 2, 3, 9, 10], [0, 2, 11, 12, 10])
    for m in (IRISM,): put(m, [0, 0, 1, 2], [0, 0, 2, 2], [0, 0, 2, 2], [0, 0, 1, 2], [0, 0, 1, 2], [0, 0, 1, 11])
    for m in (SEAM, SLOT, LASH, PUPILM): put(m, *[[0, 0]] * 6)
    put(CATCH, *[[8, 10]] * 6)
    for m in (NECKM, SHIRTM): put(m, *[[0, 0, 1, 1]] * 6)
    put(CL + TROUSER, [0, 1, 2, 2, 8], [0, 1, 2, 2, 14], [0, 1, 2, 8, 14], [0, 1, 2, 2, 13], [0, 1, 1, 2, 3], [0, 1, 1, 2, 11])
    for m in (CL + JACKET, CL + SLEEVEL): put(m, [0, 1, 2, 8, 9, 9], [0, 1, 2, 2, 14, 14], [0, 1, 2, 8, 14, 15], [0, 1, 1, 2, 13, 13], [0, 1, 1, 2, 3, 3], [0, 1, 1, 2, 11, 11])
    put(CL + 20 + TROUSER, [0, 1, 8, 9, 9], [0, 1, 2, 14, 14], [0, 1, 8, 14, 14], [0, 1, 2, 13, 13], [0, 1, 2, 3, 3], [0, 1, 2, 11, 11]); put(CL + 20 + JACKET, *[[0, 0, 1, 1]] * 6)
    for k in range(9): put(CL + 10 + k, *[[0, 0, 1, 1, 2]] * 6)
    return o
RAMPS = _ramps()
HAND = {'wrap': ([0, 1, 2, 2, 8], [0, 1, 2, 2, 14], [0, 1, 2, 8, 14], [0, 1, 1, 2, 13], [0, 1, 1, 2, 3], [0, 1, 1, 2, 11]), 'bare': ([0, 1, 2, 3, 9], [0, 2, 14, 14, 14], [0, 2, 14, 14, 15], [0, 1, 2, 13, 13], [0, 1, 2, 3, 3], [0, 1, 2, 11, 12])}

# ------------------------------------------------------------------ poses. Local axes: they face -y, +x is their LEFT, z up, soles at 0
_ST = dict(pc=(-.065, -.040, .966), pel=(10, -8, -11), che=(-4, 13, 9), neck=(0, 25, -3), look=(0, -4, -4), footr=(-.055, .03, .105), footl=(.190, -.10, .105), toer=-8, toel=32, kneer=(-.15, -1, 0), kneel=(.5, -1, 0), pocket=0., side=1)
POSES = {
 'STAND': {**_ST, 'wr': (-.345, -.055, .905), 'wl': (.300, -.075, .915), 'poler': (-.6, .8, 0), 'polel': (.7, .8, 0), 'handr': dict(f=(.05, -.2, -.95), n=(1, .2, 0)), 'handl': dict(f=(-.02, -.22, -.95), n=(-1, .2, 0))},
 'WINDOW': {**_ST, 'pc': (-.030, .020, .966), 'pel': (4, -4, -9), 'che': (6, 15, 6), 'neck': (0, 31, -3), 'look': (0, -13, -3), 'footr': (-.110, .100, .105), 'footl': (.120, -.115, .105), 'toel': 14, 'wr': (-.300, -.030, .905), 'wl': (.165, -.500, 1.445), 'poler': (-.6, .8, 0), 'polel': (.75, .2, -.8),
            'handr': dict(f=(.05, -.28, -.95), n=(1, .2, 0), curl=(1.15, 1.25, .8), step=.03, thumb=(.5, .5, .9)), 'handl': dict(f=(-.02, -.06, 1.), n=(0, -1, 0), curl=(.02, .03, .02), step=.0, thumb=(.95, .35, .05), tcurl=.08, fan=.10), 'shl': (.0, -.045, .022)},
 'HOLD': {**_ST, 'che': (6, 13, 6), 'look': (0, -10, -3), 'wr': (-.130, -.440, 1.190), 'wl': (.300, -.060, .915), 'poler': (-.7, .3, -.6), 'polel': (.7, .8, 0), 'handr': dict(f=(.25, -.95, .12), n=(.95, .25, -.1), curl=(.95, 1.1, .7), step=.03, thumb=(.4, .7, .7)), 'handl': dict(f=(-.02, -.22, -.95), n=(-1, .2, 0))},
 'CATCH': {**_ST, 'look': (0, -14, -3), 'wr': (-.090, -.330, 1.330), 'wl': (.110, -.330, 1.130), 'poler': (-.8, .3, -.5), 'polel': (.8, .3, -.5), 'handr': dict(f=(.75, -.60, .20), n=(.3, .4, -.85), curl=(.95, 1.1, .7), step=.03, thumb=(.4, .7, .7)), 'handl': dict(f=(-.70, -.55, .35), n=(-.4, .75, .5), curl=(.5, .6, .4), step=.04, thumb=(.6, .6, .5))},
 'SEAT': {**_ST, 'pc': (0, .10, .500), 'pel': (0, -8, 0), 'che': (0, 10, 0), 'neck': (0, 22, 0), 'look': (0, -3, 0), 'footr': (-.150, -.48, .105), 'footl': (.150, -.50, .105), 'toer': -8, 'toel': 8, 'kneer': (-.2, -.4, 1), 'kneel': (.2, -.4, 1), 'wr': (-.170, -.390, .690), 'wl': (.170, -.390, .690), 'poler': (-.8, .3, -.5), 'polel': (.8, .3, -.5),
          'handr': dict(f=(.10, -.92, -.30), n=(.2, -.2, -.95), curl=(.5, .6, .4)), 'handl': dict(f=(-.10, -.92, -.30), n=(-.2, -.2, -.95), curl=(.5, .6, .4)), 'cuffs': 1},
}
POSES['REACH'] = {**POSES['SEAT'], 'che': (-6, 8, -5), 'look': (-8, 4, 0), 'wr': (-.150, -.330, 1.250), 'poler': (-.8, .1, -.7), 'handr': dict(f=(.10, -.40, .92), n=(.2, -.90, -.35), curl=(1.0, 1.1, .7), step=.03, thumb=(.4, .7, .7)), 'shr': (.0, -.02, .035)}
WEAR = [('trousers', dict(inseam=.87, h=.013)), ('strip', dict()), ('jacket', dict(length=.77, half=.300, sh=.245, hemh=.325, arm=.265, sleeve=.565, bicep=.47, cuff=.25, h=.013))]
LATE = [('cowl', dict(circ=.76, tall=.66, up=.075, tilt=0., folds=6, drop=.160, bend=.16, lean=20))]
SIZES = {TROUSER: 89 * .013, JACKET: 59 * .013, SLEEVER: 43 * .013, SLEEVEL: 43 * .013, SCARF: 48 * .0135, BLANKET: 43 * .013}
def strip(g, P, wide=.115, long_=.57, at=(.118, -.135, .085), h=.013):
    """the end of an orange cloth, knotted at the waist on their left and hanging"""
    C = int(round(wide / h)) + 1; R = int(round(long_ / h)) + 1; o = P[PEL:PEL + 3]; u, v = np.meshgrid((np.arange(C) - (C - 1) / 2) * h, np.arange(R) * h); X = np.zeros((R, C, 3)); sq = .55 + .45 * sm(0, .20, v); a = .75
    X[..., 0] = o[0] + at[0] + u * sq * math.cos(a) + .03 * sm(0, .3, v); X[..., 1] = o[1] + at[1] + u * sq * math.sin(a) - .010 * np.cos(u / wide * 9) * (1 - sm(0, .3, v)); X[..., 2] = o[2] + at[2] - v; I = g.sheet(u, v, X, BLANKET, 1, bend=.5, fric=.5); g.pin(I[0], 'pelvis'); return I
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
        t = time.time(); via = blend(EASY, {k: v for k, v in d.items() if k not in ('via', 'cuffs')}, .5); fx = walk([EASY, *d.get('via', [via]), {k: v for k, v in d.items() if k not in ('via', 'cuffs')}], 14); ms = []
        for wear, fr, sim in ((WEAR, fx, dict(move=1.1, settle=1.0)), (LATE, np.array([fx[-1], fx[-1]]), dict(move=.1, settle=1.5))):
            g = Cloth(); made = {n: globals()[n](g, fr[0], **k) for n, k in wear}
            if d.get('cuffs') and 'jacket' in made: [g.pin(S[-1], f_) for S, f_ in zip(made['jacket'][2], ('handr', 'handl'))]                      # buttoned at the wrist: a sleeve cannot ride up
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
def posed(pose, look=(0, 0, 0), breath=0., sway=0., shake=(0, 0), hands=('wrap', 'wrap'), arml=(0, 0, 0), armr=(0, 0, 0)):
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
    for k, sg in enumerate((-1, 1)):                                                                                       # the hoses: out of the canisters, down past the jaw and back, into the cowl
        c = P[C7:C7 + 3]; p = [on_head(P, sg * .585, .545, -.565), on_head(P, sg * .725, .42, -.80), on_head(P, sg * .745, .06, -1.02), on_head(P, sg * .62, -.30, -1.13), c + V(sg * .05, .05, .02), c + V(sg * .04, .06, -.08)]; q = np.array(p); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        w = PchipInterpolator(L, q)(np.linspace(0, L[-1], 300)); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(w, axis=0), axis=1))]; t = np.linspace(0, l[-1], NH); P[HO + 90 * k:HO + 90 * k + 2] = NH, l[-1]; P[HO + 90 * k + 2:HO + 90 * k + 2 + 3 * NH] = np.column_stack([np.interp(t, l, w[:, a]) for a in range(3)]).ravel()
    return P, (B, m['A'], T, N, m['uv'], m['part'], m['rim'])

# ------------------------------------------------------------------ a layer
class Layer:
    """img (linear, H*ss x W*ss x 3), M, Z, and what it was made from"""
    def joint(s, n): i = dict(handr=WRR, handl=WRL, elbowr=ELR, elbowl=ELL, head=HED, chest=W0, shoulderr=SHR, shoulderl=SHL, footr=ANR, footl=ANL)[n]; return s.R.T @ s.P[i:i + 3] + s.at
def _dome(n): i = np.arange(n) + .5; z = 1 - 2 * i / n; t = i * 2.399963; r = np.sqrt(1 - z * z); return np.column_stack([r * np.cos(t), r * np.sin(t), z])
def _patch(d, half, n): d = np.asarray(d, float) / np.linalg.norm(d); a = np.cross(d, [0, 0, 1.]); a = a / np.linalg.norm(a) if np.linalg.norm(a) > 1e-6 else np.array([1., 0, 0]); b = np.cross(a, d); i = np.arange(n) + .5; r = np.sqrt(i / n) * math.tan(math.radians(half)); t = i * 2.399963; v = d + (r * np.cos(t))[:, None] * a + (r * np.sin(t))[:, None] * b; return v / np.linalg.norm(v, axis=1, keepdims=True)
def person(cam, W, H, pose='STAND', at=(0, 0, 0), yaw=0., look=(0, 0, 0), open=.6, gaze=(0, 0), eye_at=None, eyes=1., breath=0., sway=0., shake=(0, 0), lights=(), amb=.16, gate=None, soft=.06, hands=('wrap', 'wrap'), ss=2, pitch=None, step=4, rays=(20, 9), ramps=None, catch=(-.030, .032), brow=0., eyehard=0., lower=0., tight=0., lift=0., wet=0, eyelight=0., seal=0., glint=.017, iris=1., darn=True, arml=(0, 0, 0), armr=(0, 0, 0), _head=None):
    P, mesh = posed(pose, look, breath, sway, shake, hands, arml, armr); P[EB] = brow; P[EK] = eyehard; P[EW] = lower; P[EQ] = tight; P[EL] = lift; P[ET] = wet; P[EH] = eyelight; P[ES] = seal; P[EC] = glint - .017; P[EI] = 1 - iris; P[ND] = not darn; w, h = W * ss, H * ss; a = math.radians(yaw) + math.pi; c, s = math.cos(a), math.sin(a); R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.]]); at = np.asarray(at, float)          # R: from the world's axes to theirs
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
        tab = {**tab, HANDRM: HAND[hands[0] or 'wrap'][q], HANDLM: HAND[hands[1] or 'wrap'][q], **((ramps or {}).get(q, {}) if ramps else {})}
        for m, r in tab.items(): rp[q * ROW + m, :len(r)] = r; nr[q * ROW + m] = len(r)
    M2 = np.where(M >= 0, M + ROW * Fa, -1).astype(np.int64); img = burin.engrave(M2, Tn, F, np.full((h, w), -1, np.int8), rp, nr, np.ones(len(rp), np.int64), (pitch or 6.5 * H / 1080) * ss, .08, burin.LIN)
    L = Layer(); L.img, L.M, L.Z, L.T, L.P, L.C, L.R, L.at, L.ss, L.cam, L.W, L.H = img, M, Z, Tn, P, C, R, at, ss, cam, W, H; return L
def close(cam, W, H, head=(0, 0, 0), **k): return person(cam, W, H, _head=head, **k)
def over(img, Z, L): k = L.Z < Z; img[k] = L.img[k]; Z[k] = L.Z[k]; return img, Z
def show(L, back=0): i = L.img.copy(); i[L.M < 0] = burin.LIN[back]; return burin.down(i, L.ss)
def glass(L):
    """the pixels of each lens: [(rows, cols, u, v, dx, dy, dz) for their right, their left]. u to their left, v up, -1..1; d: the direction (world) that the glass, which is a little domed, mirrors there"""
    h, w = L.M.shape; H3 = L.P[HM:HM + 9].reshape(3, 3); out = []; d = burin.rays(L.cam, w, h); D = d @ L.R.T @ H3.T; E = H3 @ (L.C[:3] - L.P[HED:HED + 3]) / SK
    for sg in (-1, 1):
        c, s = math.cos(TILT), math.sin(TILT); n = np.array([s * sg, c, 0.]); a = np.array([c, -s * sg, 0.]); o = np.array([LX * sg, LY, LZ]) + n * .11; den = D @ n; t = np.where(den < -.02, ((o - E) @ n) / np.minimum(den, -.02), -1); p = E + D * t[..., None] - o; u, v = p @ a / (LR_ - .02), p[..., 2] / (LR_ - .02)
        j, i = np.nonzero((t > 0) & (u * u + v * v < 1) & (L.Z / SK > t - .02)); uu, vv = u[j, i], v[j, i]; k = .55; m = n + a * (k * uu)[:, None] + np.array([0, 0, 1.]) * (k * vv)[:, None]; m /= np.linalg.norm(m, axis=1, keepdims=True); q = D[j, i]; r = q - 2 * (q * m).sum(1, keepdims=True) * m; r = r @ H3 @ L.R; out.append((j, i, uu, vv, r[:, 0], r[:, 1], r[:, 2]))
    return out
def reflect(L, f, reg=10, k=1.):
    """draw on the glass: f(u, v, dx, dy, dz) -> 0..1, laid over the eye in register reg"""
    for j, i, *q in glass(L): a = (np.clip(f(*q), 0, 1) * k)[:, None].astype(np.float32); L.img[j, i] = L.img[j, i] * (1 - a) + burin.LIN[reg] * a
    return L
if __name__ == '__main__':
    if sys.argv[1:2] == ['bake']: [dressed(p) for p in POSES]
