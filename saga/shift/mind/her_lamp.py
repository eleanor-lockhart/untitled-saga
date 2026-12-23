"""P4: their mother works the searchlight. An iron drum on a fork, from beside; out of its whole mouth a hard flat beam; she has hold of the back of it. It looks up into the empty dark; she lifts the handle, the drum tips, the beam comes down and stops.
A file of its own, so that the lamp can be worked on while the shots of film.py are being rendered. (The first lamp, a disc that filled half the frame in a bolted ring, was read as a hatch: film.P4_porthole.)"""
import math, numpy as np, cv2
from numba import njit
import film, scientist as SC, burin, hand as HN, hkit, stamp
from film import unit, ground, one_shape, far_violet, FLAT4, HERE4
from burin import Cam, light, LIN, ln, clamp
from clock import cue
from tools import *
CAM = film.P4CAM; PSI = 17.3; GLASS, LONG = .1736, .079                                  # how far the lamp is turned to us, degrees; the radius of its glass; half the length of its drum (metres)
BACK = .024; PIVOT = np.array([-.066, 0., 1.606]); HV, HS, HL = -.134, .060, .058                          # how far behind the pins of its fork the drum hangs; the handle on its back rim: how far under the axis, how far behind, half its length
A0 = np.array([-math.cos(math.radians(PSI)), -math.sin(math.radians(PSI)), 0.]); SIDE = np.array([A0[1], -A0[0], 0.]); UP = np.array([0, 0, 1.])         # out of the mouth when it is level; across it, away from us; up
@njit(fastmath=True)
def drum(x, y, z, P):
    """glass 0, shell 1, ribs and lip 2, handle 3, fork 4.  P: the pivot, the axis out of the mouth, its up, its side, the axis when it is level"""
    X, Y, Z = x - P[0], y - P[1], z - P[2]; s = X * P[3] + Y * P[4] + Z * P[5] + BACK; v = X * P[6] + Y * P[7] + Z * P[8]; w = X * P[9] + Y * P[10] + Z * P[11]; r = math.hypot(v, w); RS = GLASS + .006
    d = max(r - RS, abs(s) - LONG) - .002; m = 1                                           # the shell
    b = clamp((-s - LONG) / .034, 0., 1.); q = max(r - .150 + .055 * b * b, abs(s + LONG + .010) - .024) * .8
    if q < d: d = q; m = 1                                                                 # its back, drawn in
    for k in range(3):
        q = max(abs(r - RS + .010) - .030, abs(s - .026 + .049 * k) - .0050) - .0012       # three ribs; the last is the back rim
        if q < d: d = q; m = 2
    q = max(abs(r - GLASS - .012) - .012, abs(s - LONG) - .013) - .003
    if q < d: d = q; m = 2
    q = max(r - GLASS, abs(s - LONG) - .003)
    if q < d: d = q; m = 0
    e = abs(v - HV); h = s + LONG + HS; q = min(math.hypot(math.hypot(h, w), max(e - HL, 0.)) - .0125, math.hypot(math.hypot(e - HL, w), max(abs(h - HS * .5) - HS * .5, 0.)) - .0110)
    if q < d: d = q; m = 3
    f = X * P[12] + Y * P[13]; e = abs(w) - RS - .040; q = max(abs(f) - .019, abs(e) - .0085, max(Z, -Z - 1.2)) - .002; q = min(q, math.hypot(f, Z) - .030 + 1e3 * max(abs(e) - .020, 0.)) if abs(e) < .02 else min(q, max(math.hypot(f, Z) - .030, abs(e) - .020))
    if q < d: d = q; m = 4
    return d * .9, m
@njit(fastmath=True)
def drum_phase(x, y, z, nx, ny, nz, m, P):
    X, Y, Z = x - P[0], y - P[1], z - P[2]; s = X * P[3] + Y * P[4] + Z * P[5] + BACK; v = X * P[6] + Y * P[7] + Z * P[8]; w = X * P[9] + Y * P[10] + Z * P[11]
    if m == 4: return Z * 260
    if m == 3: return v * 330
    return (s if abs(nx * P[3] + ny * P[4] + nz * P[5]) < .7 else math.hypot(v, w)) * 330
IRON = {0: [10, 10], 1: [0, 0, 1, 8, 9], 2: [0, 1, 8, 9, 10], 3: [0, 1, 8, 9, 10], 4: [0, 0, 1, 1, 1]}
def beam(img, cam, mouth, a, up, spread, W, H, ss, lines=4, edge=.20):
    """a cone of light as a flat white shape with hard edges, out of a round mouth to beyond the frame; along both edges a few ruled lines"""
    w, h = W * ss, H * ss; q = np.linspace(0, 2 * math.pi, 72, endpoint=False); side = np.cross(a, up); C = cam.row(); ring = lambda s: np.array([hkit.put(C, mouth + a * s + (GLASS + s * math.tan(math.radians(spread))) * (up * math.cos(k) + side * math.sin(k)), w, h) for k in q])
    A, B = ring(0.), ring(.95); fill = lambda p: cv2.fillConvexPoly(np.zeros((h, w), np.uint8), np.round(cv2.convexHull(p.astype(np.float32))[:, 0] * 16).astype(np.int32), 255, cv2.LINE_AA, 4).astype(np.float32) / 255
    d = B.mean(0) - A.mean(0); d /= np.linalg.norm(d); n = np.array([-d[1], d[0]]); (t0, t1), (b0, b1) = [[p[np.argmax(p @ n * g)] for p in (A, B)] for g in (1, -1)]; j, i = np.mgrid[:h, :w].astype(np.float32)
    def off(p, r): e = (r - p) / np.linalg.norm(r - p); return np.abs((i + .5 - p[0]) * -e[1] + (j + .5 - p[1]) * e[0])
    x, y = off(t0, t1), off(b0, b1); c = np.minimum(x, y) / (x + y) * 2; g = np.clip(1 - c / edge, 0, 1) * lines; f = g - np.floor(g); wide = (x + y) * .5 * edge / lines; black = .16 + .50 * np.minimum(g / lines, 1.)      # c: 0 at an edge, 1 in the middle
    ink = np.clip((black / 2 - np.abs(f - black / 2)) * wide + .5, 0, 1) * (g > 0) * (1 - fill(A)); k = (fill(np.vstack([A, B])) * (1 - ink))[..., None]; lit = fill(np.vstack([A, B]))[..., None]
    img = img * (1 - lit) + LIN[0] * lit; return (img * (1 - k) + LIN[10] * k).astype(np.float32)
PARTS = (SC.SLEEVEL, SC.SLEEVER, SC.FRONT, SC.JACKET); COAT = tuple(SC.CL + k for k in PARTS) + tuple(SC.CL + 10 + k for k in PARTS); HERS = {**FLAT4, **{SC.CL + 10 + k: [0, 0] for k in PARTS}}          # the lining is a black fold
def under(L, m, below, reg):
    """where a corner of one cloth has come through another it goes back under it: small bumps that have the other cloth nearly all round them"""
    h, w = L.M.shape; M = (L.M == m).astype(np.uint8); k = int(.022 * w) | 1; bump = M & ~cv2.morphologyEx(M, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))); n, c, st, _ = cv2.connectedComponentsWithStats(bump, connectivity=8)
    for q in range(1, n):
        x, y, a, b = st[q, :4]; box = (slice(max(y - 6, 0), y + b + 6), slice(max(x - 6, 0), x + a + 6)); s = c[box] == q; ring = (cv2.dilate(s.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~s & (L.M[box] != m)
        if ring.any() and (L.M[box][ring] == below).mean() > .6: L.img[box][s] = LIN[reg]; L.M[box][s] = below
    return L
def edge_light(L, wide, jump=.018):
    """film.lit_edge, but on her coat only where it stands against the dark: one white edge. Where one part of the coat lies over another there is a black line instead"""
    h, w = L.Z.shape; coat = np.isin(L.M, COAT); ink = hkit.contour(L.img.copy(), L.Z, .0021 * w, jump=.016); L.img[coat] = ink[coat]; Z = L.Z.astype(np.float64); f = lambda j: film._facing(Z, j, wide * w); T = f(jump); T = np.where(coat, f(1e6), T); T = np.where(np.isin(L.M, film.SOFT4), f(.12) * (np.arange(w)[None] < .80 * w), T); T = cv2.blur(T, (1, 2 * int(.0016 * w) + 1)); m = np.where((L.M >= 0) & (T > 0), 0, -1).astype(np.int64); j = np.mgrid[:h, :w][0].astype(np.float32); r = np.zeros((1, 8), np.int64); r[0, 1] = 10
    a = burin.engrave(m, T.astype(np.float32), j * 1080 / h / 6.5, np.full((h, w), -1, np.int8), r, np.array([2]), np.ones(1, np.int64), 6.5 * h / 1080, .08, LIN)[..., :1]; a = np.clip((a - LIN[0][0]) / (LIN[10][0] - LIN[0][0]), 0, 1) * (m >= 0)[..., None]; L.img = L.img * (1 - a) + LIN[10] * a; return L
def tip(t):
    """how far the beam is up, degrees: it looks into the dark; she turns the handle; down, stop, one small settle"""
    c = cue('her_handle'); return keys(t, (0., 14.5), (c - .03, 12.), (c + .06, 9.), (c + .22, -5.), (c + .36, -13.6), (c + .43, -15.2), (c + .52, -13.6), (c + .60, -14.), (2., -14.))
def P4(t, W, H, ss=2):
    t2 = film.two(t); th = math.radians(tip(t2)); u = (12 - tip(t2)) / 26; cam = CAM; _, Z = ground(W, H, ss); img = far_violet(W, H, ss); a = A0 * math.cos(th) + UP * math.sin(th); up = UP * math.cos(th) - A0 * math.sin(th)
    S = hkit.see(drum, drum_phase, W, H, cam, np.array([*PIVOT, *a, *up, *SIDE, *A0[:2]]), [light(0, unit((.18, -.42, .88)), .72, 10), light(0, unit((.95, -.25, .15)), .26, 10)], ss=ss, far=6., aos=.02, reach=.6); L = S.cut(IRON, S.tone(None, .10)); L.img[L.M == 0] = LIN[10]; img, Z = SC.over(img, Z, L)
    img = beam(img, cam, PIVOT + a * (LONG - BACK + .004), a, up, 2.2, W, H, ss)
    q = PIVOT - a * (LONG + BACK + HS) + up * HV; hp = HN.pose(**HN.on_bar(q, up, unit((-.55, .80, 0)), r=.0125, right=False), fore=(.25, -1., .10), forelen=.03); d = hp[0:3] - HERE4
    mine = np.array([-d[1], d[0], d[2]]); lights = [light(0, (-.62, -.70, .42), .95, -1), light(0, (-.95, -.10, .15), .35, -1)]
    L = SC.person(cam, W, H, pose='WORK', at=HERE4, yaw=90., look=(26, -5 + 11 * u, 0), open=.7, smile=.25, brow=.5, lights=lights, amb=.12, hands=(None, None), arml=tuple(mine - np.array(SC.POSES['WORK']['wl'])), ramps={0: HERS}, ss=ss); under(L, SC.CL + 20 + SC.SLEEVEL, SC.CL + SC.SCARF, 8); one_shape(L, [SC.CL + SC.SCARF, SC.CL + 10 + SC.SCARF], 8)
    for j, i, x, y, *_ in SC.glass(L)[1:2]: k = (np.clip((.74 - np.hypot(x + .06, y)) / .02 + .5, 0, 1))[:, None].astype(np.float32); L.img[j, i] = LIN[0] * (1 - k) + LIN[10] * k                          # the light, in her lens
    img, Z = SC.over(img, Z, edge_light(L, .0085)); img, Z = SC.over(img, Z, edge_light(SC.hand_layer(cam, W, H, hp, [light(0, (-.5, -.75, .45), .95, -1)], amb=.2, ss=ss), .0035, .01)); sh = L.joint('shoulderl')
    g = HN.pose(at=sh + (.052, -.092, .090), f=(-.46, -.02, -.88), n=(0, .97, -.20), shape=HN.shape((14, 3, -8, -19), ((14, 18, 12), (17, 20, 12), (17, 20, 12), (15, 20, 14)), (54, 14, 30, 8, 10)), right=False, scale=1.14, thick=1.22, fore=(0, -1, 0), forelen=.06, bare=(0, 0, 0, 0, 0))
    img, Z = SC.over(img, Z, stamp.his_arm(cam, W, H, stamp.armvec(g, (.60, .20, .77)), ss, edge=.0032)); return burin.down(img, ss)
