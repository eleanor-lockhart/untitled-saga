"""The inside of the tug: the set, the handle, the arm that takes it. One distance function, metres, z up.
Forward (screen right, more or less) is -y, the pilot's left is +x: the axes of cast.close(..., yaw=180).

    stage(cam, W, H, S, lights, gate, amb) -> img, Z      the set as a layer, engraved, by the same lights and the same gate as the person's (cast.close), so that cast.over() puts one into the other
    veil(X, Y, Z, d, S)                                   how much of a light from direction d gets past the handle and the hand to these points: their shadow on the mask
S is a vector of numbers: everything that moves (see the names below)."""
import sys, math, os, pathlib
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[2]
for p in (str(ROOT / 'saga'), str(HERE.parent / 'common')):
    if p not in sys.path: sys.path.insert(0, p)
import numpy as np, burin, hand as HN
from numba import njit, prange
from burin import ln, clamp, smin, smax, ell, cap, box, cyl, h2, vn, Cam, LIN
from hand import hand, hand_phase
# ------------------------------------------------------------------ S
KIND, HX, HAX, HSC, HON, GD, SEAT, ROOF, BACK, SIDE, ARM, EL, HEADP, DRUM, DAX, STRAP, GLOW, PALM = 0, 1, 4, 6, 7, 8, 11, 14, 15, 16, 17, 18, 21, 25, 28, 31, 33, 36
HP = 40; BD = HP + HN.N; NP, BH, BMAX = 25, 10, 3; BS = BH + NP * 6; PN = BD + 1 + BMAX * BS; SN = PN + 8                       # BD: how many bands, then each of them (see bands()); PN: eight numbers for a panel or a window
ARMAT = EL                                                                                          # in the empty cab: where the hand is that takes the lamp
# KIND: 0 the frame of the mask (T3, H1, Y2, H6); -1 the same with straps and a window behind them (C1, K3); 1 the empty cab (D3). STRAP: how far the empty seat is turned
IRON, TAPE, WALL, PAD, RAIL, SLEEVE, INSIDE, FRAME, SEATM, BEAM, WEB, LAMPG, PLANE, CABLE, ORANGES, WRAP, BUCKLE = range(17); HO = 20                     # HO + 0..4: the hand
COLD, ORANGE, YELLOW, RED, VIOLET, BLUE = range(6)                                                       # families of light, as in cast.py
FAM = {-1: 0, 10: 0, 9: 0, 14: 1, 15: 2, 13: 3, 3: 4, 2: 4, 11: 5, 12: 5}
@njit(fastmath=True, cache=True)
def handle(x, y, z, S):
    """the pull: a bar wound with tape between two arms, on a rod that runs up through a worn guide in the roof"""
    x -= S[HX]; y -= S[HX + 1]; z -= S[HX + 2]; c, s = S[HAX], S[HAX + 1]; k = S[HSC]; a, b, z0 = (x * c + y * s) / k, (-x * s + y * c) / k, z / k
    q = math.hypot(a, b) - .09
    if q > .03 and z0 < .5: return max(q, -.06 - z0) * k * .9, IRON
    ax = abs(a); w = (a + .30 * b + .15 * z0) / .0165; w -= math.floor(w); u = clamp(ax, 0., .041); d = math.sqrt((ax - u) ** 2 + b * b + z0 * z0) - .0130 - .0014 * (w if w < .88 else (1 - w) / .12 * .88); m = TAPE
    e = math.sqrt(max(ax - .052, 0.) ** 2 + b * b + z0 * z0) - .0100
    if e < d: d = e; m = IRON
    e = cap(ax, b, z0, .052, 0., 0., .049, 0., .036, .0092, .0082); e = min(e, cap(ax, b, z0, .049, 0., .036, .012, 0., .074, .0082, .0092)); e = smin(e, cyl(a, b, z0 - .086, .0155, .018, .005), .010)
    e = min(e, max(math.hypot(a, b) - .0074, .08 - z0))
    if e < d: d = e; m = IRON
    return d * k, m
@njit(fastmath=True, cache=True)
def guide(x, y, z, S):
    """what the rod slides in"""
    a, b, c = x - S[GD], y - S[GD + 1], z - S[GD + 2]; d = max(cyl(a, b, c, .024, .040, .006), .0095 - math.hypot(a, b)); return min(d, cyl(a, b, c - .040, .044, .008, .004))
@njit(fastmath=True, cache=True)
def sleeve(x, y, z, S):
    """a grey work sleeve round the forearm: loose, creased where it is pushed up, open at the wrist"""
    ux, uy, uz = S[EL] - S[HP], S[EL + 1] - S[HP + 1], S[EL + 2] - S[HP + 2]; L = ln(ux, uy, uz); ux /= L; uy /= L; uz /= L; px, py, pz = x - S[HP], y - S[HP + 1], z - S[HP + 2]; t = px * ux + py * uy + pz * uz
    a, b, c = px - ux * t, py - uy * t, pz - uz * t; r = ln(a, b, c)
    if r > .14: return r - .09, SLEEVE, t
    th = math.atan2(a * uz - c * ux, b); R = .041 + .075 * clamp(t - .070, 0., .3) + .0030 * math.sin(t * 95. + 1.6 * math.sin(th + .6)) * clamp((t - .078) * 30, 0., 1.) + .0025 * math.sin(th * 3 + t * 20); q = max(abs(r - R) - .0024, .070 - t)
    q = min(q, math.hypot(r - R, t - .071) - .0040); return q * .75, (SLEEVE if r > R - .0005 else INSIDE), t
@njit(fastmath=True, cache=True)
def things(x, y, z, S):
    """what can come between a light and the mask"""
    d = 1e9; m = IRON
    if S[HON] > 0:
        d, m = handle(x, y, z, S); q = guide(x, y, z, S)
        if q < d: d = q; m = IRON
    if S[ARM] > 0:
        q = ln(x - S[PALM], y - S[PALM + 1], z - S[PALM + 2]) - .135
        if q < .05: q, k = hand(x, y, z, S[HP:])
        else: k = 0
        if q < d: d = q; m = HO + k
        q, k, t = sleeve(x, y, z, S)
        if q < d: d = q; m = k
    return d, m
@njit(fastmath=True, cache=True)
def bands(x, y, z, S, skip=-1):
    """straps and cables: each a row of NP points with a direction across. Head of each: a ball round it (4 numbers), half its width, half its thickness, how round, material, length of a piece, buckle at the end or not. -> distance, material, across in metres, along in metres"""
    best = 1e9; m = WEB; at = 0.; al = 0.
    for r in range(int(S[BD])):
        o = BD + 1 + r * BS
        if int(S[o + 7]) == skip: continue
        q = ln(x - S[o], y - S[o + 1], z - S[o + 2]) - S[o + 3]
        if q > .05:
            if q < best: best = q
            continue
        hw, th, ro, mm, sl = S[o + 4], S[o + 5], S[o + 6], S[o + 7], S[o + 8]; a = o + BH
        for i in range(NP - 1):
            b = a + 6; ux, uy, uz = S[b] - S[a], S[b + 1] - S[a + 1], S[b + 2] - S[a + 2]; px, py, pz = x - S[a], y - S[a + 1], z - S[a + 2]; f = clamp((px * ux + py * uy + pz * uz) / (ux * ux + uy * uy + uz * uz + 1e-12), 0., 1.); px -= ux * f; py -= uy * f; pz -= uz * f
            wx, wy, wz = S[a + 3] + (S[b + 3] - S[a + 3]) * f, S[a + 4] + (S[b + 4] - S[a + 4]) * f, S[a + 5] + (S[b + 5] - S[a + 5]) * f; k = ln(wx, wy, wz) + 1e-9; e = (px * wx + py * wy + pz * wz) / k; d = math.hypot(max(abs(e) - hw, 0.), max(math.sqrt(max(px * px + py * py + pz * pz - e * e, 0.)) - th, 0.)) - ro
            if d < best: best = d; m = int(mm); at = e; al = (i + f) * sl
            a = b
        if S[o + 9] > 0:                                                                                   # its buckle: a frame with the band's own end in it
            c = a - 6; ux, uy, uz = S[a] - S[c], S[a + 1] - S[c + 1], S[a + 2] - S[c + 2]; k = ln(ux, uy, uz) + 1e-9; ux /= k; uy /= k; uz /= k; wx, wy, wz = S[a + 3], S[a + 4], S[a + 5]; k = S[o + 9]; px, py, pz = x - S[a] - ux * k, y - S[a + 1] - uy * k, z - S[a + 2] - uz * k; u = px * ux + py * uy + pz * uz; w = px * wx + py * wy + pz * wz; v = px * (uy * wz - uz * wy) + py * (uz * wx - ux * wz) + pz * (ux * wy - uy * wx)
            q = max(max(abs(w) - k * 1.15, abs(u) - k), abs(v) - k * .17); q = max(q, -max(abs(w) - k * .72, abs(u - k * .25) - k * .38))
            if q < best: best = q; m = BUCKLE; at = w; al = u
    return best * .85, m, at, al
@njit(fastmath=True, cache=True)
def close(x, y, z, S):
    d, m = things(x, y, z, S)
    a, b, c = x - S[SEAT], y - S[SEAT + 1], z - S[SEAT + 2]                                                # behind them: a padded seat back, a rail under the roof, the padded wall
    q = box(a, b, c + .30, .235, .055, .33, .050) - .010 * math.cos(a * 2 * math.pi / .118)
    if q < d: d = q; m = PAD
    q = math.hypot(y - S[BACK] + .20, z - S[ROOF] + .10) - .019
    if q < d: d = q; m = RAIL
    q = min(S[BACK] - y - .018 * abs(math.cos(x * math.pi / .26)), S[SIDE] - x - .018 * abs(math.cos(y * math.pi / .26))); q = min(q, S[ROOF] - z)
    if q < d: d = q * .95; m = WALL
    return d, m
@njit(fastmath=True, cache=True)
def close_(x, y, z, S):
    """the same, with straps, a head rest, and in the wall behind them a window: PN: where its middle is (x, z), half its sides, its corner"""
    d, m = close(x, y, z, S)
    if m == WALL or y > S[BACK] - .25:
        a, b = abs(x - S[PN]) - S[PN + 2] + S[PN + 4], abs(z - S[PN + 1]) - S[PN + 3] + S[PN + 4]; o = math.sqrt(max(a, 0.) ** 2 + max(b, 0.) ** 2) + min(max(a, b), 0.) - S[PN + 4]
        if y > S[BACK] + .04: d = max(y - S[BACK] - .04, -o); m = WALL
        elif m == WALL: d = max(d, -o)
        q = math.sqrt(max(abs(o - .020) - .022, 0.) ** 2 + max(abs(y - S[BACK] + .010) - .022, 0.) ** 2) - .010
        if q < d: d = q; m = FRAME
    q, k, _, _ = bands(x, y, z, S)
    if q < d: d = q; m = k
    return d, m
# ------------------------------------------------------------------ the empty cab, whole
RX, RF, RB, RZ, WX, WZ, WA, WB, WR = 1.9, -2.0, 2.3, 3.5, 1.06, 1.52, .73, .66, .24                       # half the width, the front wall, the back, the roof; the windows: where, half sizes, corners
@njit(fastmath=True, cache=True)
def opening(x, z):
    """how far outside a window's hole"""
    a, b = abs(abs(x) - WX) - WA + WR, abs(z - WZ) - WB + WR; return math.sqrt(max(a, 0.) ** 2 + max(b, 0.) ** 2) + min(max(a, b), 0.) - WR
@njit(fastmath=True, cache=True)
def drum(x, y, z, S):
    """the tug's big lamp, hanging outside over the left window, knocked askew: an iron drum and its glass"""
    X, Y, Z = x - S[DRUM], y - S[DRUM + 1], z - S[DRUM + 2]; u = X * S[DAX] + Y * S[DAX + 1] + Z * S[DAX + 2]; a, b, c = X - u * S[DAX], Y - u * S[DAX + 1], Z - u * S[DAX + 2]; r = ln(a, b, c)
    if max(r - .46, abs(u) - .5) > .3: return max(r - .46, abs(u) - .5), IRON
    d = max(abs(r - .385) - .035, abs(u + .12) - .22); d = min(d, math.hypot(r - .42, u - .09) - .030); g = max(r - .36, abs(u - .02) - .02)
    return (g, LAMPG) if g < d else (d, IRON)
@njit(fastmath=True, cache=True)
def seat(a, b, c):
    """the pilot's seat: a padded head rest on two posts, a wide back in rolls with a wing at each side, the cushion in front of it (b < 0 is in front)"""
    d = box(a, b, c - .055, .170, .055, .085, .045); d = min(d, max(math.hypot(abs(a) - .080, b) - .0125, abs(c + .10) - .09)); q = box(a, b, c + .73, .290, .085, .55, .080) - .014 * abs(math.cos((c + .18) * math.pi / .135))
    q = smin(q, box(abs(a) - .280, b + .10, c + .68, .050, .15, .44, .045), .03); return min(min(d, q), box(a, b + .36, c + 1.20, .30, .36, .10, .075))
@njit(fastmath=True, cache=True)
def wide(x, y, z, S, skip=-1):
    o = opening(x, z); d = max(max(y - RF, RF - .30 - y), -o); d = min(d, min(min(RX - abs(x), RB - y), min(z, RZ - z))) if y > RF else d; m = WALL
    if y < RF + .2:
        q = math.sqrt(max(abs(o - .045) - .050, 0.) ** 2 + max(abs(y - RF - .02) - .045, 0.) ** 2) - .014
        if q < d: d = q; m = FRAME
    q = box(x, y - RF - .10, z - WZ - WB - .30, RX - .06, .15, .12, .06)                                   # the brow, from inside
    if q < d: d = q; m = BEAM
    q = box(x, y - RF - .22, z - .42, RX - .05, .26, .30, .08)
    if q < d: d = q; m = BEAM
    q = math.hypot(y + .75, z - RZ + .22) - .030
    if q < d: d = q; m = RAIL
    a, b = x - S[SEAT], y - S[SEAT + 1]; c, k = math.cos(S[STRAP]), math.sin(S[STRAP]); q = seat(a * c + b * k, b * c - a * k, z - S[SEAT + 2])
    if q < d: d = q; m = SEATM
    if S[HON] > 0:
        q, k = handle(x, y, z, S)
        if q < d: d = q; m = k
        q = guide(x, y, z, S)
        if q < d: d = q; m = IRON
    if y < RF + .1:
        q, k = drum(x, y, z, S)
        if q < d: d = q; m = k
    if S[HEADP] > 0:                                                                                      # the hand lamp, out of the drum: a flame in a cage
        a, b, c = x - S[GLOW], y - S[GLOW + 1], z - S[GLOW + 2]; q = ln(a, b, c) - .085
        if q < d: d = q; m = LAMPG
        q = min(cyl(a, b, abs(c) - .115, .080, .018, .008), math.hypot(math.hypot(a, c - .20) - .075, b) - .010)
        if q < d: d = q; m = IRON
    if S[HEADP + 1] > 0 and y < RF:                                                                         # and the arm that has it: a wrapped hand, their orange sleeve
        a, b, c = x - S[ARMAT], y - S[ARMAT + 1], z - S[ARMAT + 2]; q = min(ell(a, b, c + .005, .062, .050, .046), cap(a, b, c, .0, .0, .02, .05, .03, .15, .034, .036))
        if q < d: d = q; m = WRAP
        q = min(cap(a, b, c, .045, .028, .135, .15, .07, .40, .056, .072), cap(a, b, c, .15, .07, .40, .42, .16, .95, .072, .105)) + .004 * math.sin(c * 70 + 9 * a)
        if q < d: d = q * .9; m = ORANGES
    q, k, _, _ = bands(x, y, z, S, skip)
    if q < d: d = q; m = k
    return d, m
@njit(fastmath=True, cache=True)
def scene(x, y, z, S):
    if S[KIND] < -.5: return close_(x, y, z, S)
    if S[KIND] < .5: return close(x, y, z, S)
    return wide(x, y, z, S)
@njit(fastmath=True, cache=True)
def shades(x, y, z, S):
    """what throws shadows on the set: the set, and somebody's head and shoulders, roughly"""
    if S[KIND] > .5: return wide(x, y, z, S, CABLE)[0]                                                        # (the sparks come from the end of the cable: its shadow would be a club)
    a, b, c = x - S[SEAT], y - S[SEAT + 1], z - S[SEAT + 2]; d = min(things(x, y, z, S)[0], box(a, b, c + .30, .235, .055, .33, .050))
    if S[HEADP + 3] > 0: a, b, c = x - S[HEADP], y - S[HEADP + 1], z - S[HEADP + 2]; d = min(d, min(ell(a, b, c, .090, .120, .130), cap(a, b, c, -.10, .02, -.24, .10, .02, -.24, .10, .10)))
    return d
@njit(fastmath=True, cache=True)
def phase(x, y, z, nx, ny, nz, m, S):
    if m >= HO: return hand_phase(x, y, z, nx, ny, nz, m - HO, S[HP:])
    if m == TAPE: c, s = S[HAX], S[HAX + 1]; a = (x - S[HX]) * c + (y - S[HX + 1]) * s; b = -(x - S[HX]) * s + (y - S[HX + 1]) * c; return (a + .30 * b + .15 * (z - S[HX + 2])) * 240 / S[HSC]
    if m == IRON: c, s = S[HAX], S[HAX + 1]; return (z - S[HX + 2] + ((x - S[HX]) * c + (y - S[HX + 1]) * s) * .4) * 240 / S[HSC]
    if m == SLEEVE or m == INSIDE: return sleeve(x, y, z, S)[2] * 170
    if m == WEB or m == CABLE or m == BUCKLE: _, _, e, a = bands(x, y, z, S); return e * 62 + .5 if m == WEB else a * 200
    if m == ORANGES or m == WRAP: return z * 80
    if S[KIND] > .5:
        if m == WALL: return x * 26 if abs(nz) > .6 else z * 26
        if m == FRAME: return (opening(x, z) - y) * 90                                                        # one line runs all the way round
        if m == SEATM: a, b = x - S[SEAT], y - S[SEAT + 1]; return (z + .02 * math.cos((a * math.cos(S[STRAP]) + b * math.sin(S[STRAP])) * 44)) * 75
        if m == BEAM: return (z + y) * 40
        if m == LAMPG: return ln(x - S[GLOW], y - S[GLOW + 1], z - S[GLOW + 2]) * 60
        return math.atan2(z - RZ + .22, y + .75) * 4
    if m == WALL: return z * 60 if abs(nz) < .5 else x * 60
    if m == FRAME: return (x + z) * 110
    if m == PAD: return (z + .012 * math.cos((x - S[SEAT]) * 2 * math.pi / .118)) * 130
    return math.atan2(z - S[ROOF] + .10, y - S[BACK] + .20) * 6
# ------------------------------------------------------------------ the pass
@njit(fastmath=True, cache=True)
def ray(C, W, H, i, j):
    sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); return dx / n, dy / n, dz / n
@njit(fastmath=True, cache=True)
def one(C, W, H, i, j, S, L, near, far, eps, stop, out, sh_):
    """everything about one sample. out: line, distance, normal, how open the place is; sh_: how much of each light gets here. Returns the material. stop: somebody is standing in front from there on"""
    dx, dy, dz = ray(C, W, H, i, j); t = near; m = -1; far = min(far, stop)
    for _ in range(260):
        d, mm = scene(C[0] + dx * t, C[1] + dy * t, C[2] + dz * t, S)
        if d < eps * t + 1e-5: m = mm; break
        t += d * .92
        if t > far: break
    if m < 0: return -1
    x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = max(2.5e-4, t * eps * 1.5)
    a = scene(x + e, y - e, z - e, S)[0]; b = scene(x - e, y - e, z + e, S)[0]; c = scene(x - e, y + e, z - e, S)[0]; g = scene(x + e, y + e, z + e, S)[0]
    nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n
    oc = 0.; w = 1.; k = 1. if S[KIND] < .5 else 3.5
    for q in range(1, 5): hh = (.006 * q * q + .004) * k; oc += max(hh - shades(x + nx * hh, y + ny * hh, z + nz * hh, S), 0.) / hh * w; w *= .7
    out[0] = phase(x, y, z, nx, ny, nz, m, S); out[1] = t; out[2] = nx; out[3] = ny; out[4] = nz; out[5] = clamp(1 - .42 * oc, .10, 1.)
    ox, oy, oz = x + nx * e * 3, y + ny * e * 3, z + nz * e * 3
    for l in range(L.shape[0]):
        if L[l, 0] == 0: lx, ly, lz, D = L[l, 1], L[l, 2], L[l, 3], .8 * k
        else: lx, ly, lz = L[l, 1] - x, L[l, 2] - y, L[l, 3] - z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D; D = min(D, 1.2 * k)
        nl = nx * lx + ny * ly + nz * lz
        if nl <= 0: sh_[l] = 0; continue
        sh = 1.; s = max(.003, 4 * e)
        if S[KIND] > .5:                                                                                      # a spark, or a flame, is small: its shadows are hard
            q = ln(L[l, 1] - x, L[l, 2] - y, L[l, 3] - z) - .10 if L[l, 0] > 0 else D; s = max(.012, 6 * e)
            for _ in range(90):
                if s > q: break
                d = shades(ox + lx * s, oy + ly * s, oz + lz * s, S)
                if d < .0012: sh = 0.; break
                sh = min(sh, .5 + .5 * 60. * d / s); s += max(d * .9, .004)
            sh = clamp(sh, 0., 1.); sh_[l] = nl * sh * sh * (3 - 2 * sh); continue
        for _ in range(48):
            if s > D: break
            d = shades(ox + lx * s, oy + ly * s, oz + lz * s, S); sh = min(sh, .5 + .5 * 11. * d / s)
            if d < -.004 or sh < .02: sh = 0.; break
            s += max(d * .9, .0022 + e)
        sh = clamp(sh, 0., 1.); sh_[l] = nl * sh * sh * (3 - 2 * sh)
    return m
@njit(parallel=True, fastmath=True, cache=True)
def look_(W, H, C, S, L, near, far, eps, stop):
    """every second sample each way is traced; between them, what is smooth is filled in and what is not is traced as well"""
    nL = L.shape[0]; nc = 6 + nL; M = np.full((H, W), -1, np.int16); A = np.zeros((nc, H, W), np.float32)
    for jj in prange((H + 1) // 2):
        o = np.zeros(6); q = np.zeros(nL); j = jj * 2
        for i in range(0, W, 2):
            m = one(C, W, H, i, j, S, L, near, far, eps, stop[j % stop.shape[0], i % stop.shape[1]], o, q); M[j, i] = m
            if m >= 0:
                for k in range(6): A[k, j, i] = o[k]
                for k in range(nL): A[6 + k, j, i] = q[k]
    for j in prange(H):
        o = np.zeros(6); q = np.zeros(nL)
        for i in range(W):
            if j % 2 == 0 and i % 2 == 0: continue
            i0, i1, j0, j1 = i - i % 2, min(i + i % 2, W - 1 - (W - 1) % 2), j - j % 2, min(j + j % 2, H - 1 - (H - 1) % 2)
            m = M[j0, i0]; ok = m == M[j0, i1] and m == M[j1, i0] and m == M[j1, i1]
            if ok:
                if m < 0: continue
                a, b, c, d = A[1, j0, i0], A[1, j0, i1], A[1, j1, i0], A[1, j1, i1]; lo = min(min(a, b), min(c, d)); hi = max(max(a, b), max(c, d)); ok = hi - lo < .012 * lo
                if ok: ok = A[2, j0, i0] * A[2, j1, i1] + A[3, j0, i0] * A[3, j1, i1] + A[4, j0, i0] * A[4, j1, i1] > .86 and A[2, j0, i1] * A[2, j1, i0] + A[3, j0, i1] * A[3, j1, i0] + A[4, j0, i1] * A[4, j1, i0] > .86
                if ok: a, b, c, d = A[0, j0, i0], A[0, j0, i1], A[0, j1, i0], A[0, j1, i1]; ok = max(max(a, b), max(c, d)) - min(min(a, b), min(c, d)) < 1.2
            if ok:
                M[j, i] = m
                for k in range(nc): A[k, j, i] = (A[k, j0, i0] + A[k, j0, i1] + A[k, j1, i0] + A[k, j1, i1]) * .25
            else:
                m = one(C, W, H, i, j, S, L, near, far, eps, stop[j % stop.shape[0], i % stop.shape[1]], o, q); M[j, i] = m
                if m >= 0:
                    for k in range(6): A[k, j, i] = o[k]
                    for k in range(nL): A[6 + k, j, i] = q[k]
    return M, A
@njit(parallel=True, fastmath=True, cache=True)
def veil(X, Y, Z, d, S, reach):
    o = np.ones(X.shape[0], np.float32)
    for i in prange(X.shape[0]):
        s = .004; sh = 1.
        for _ in range(40):
            if s > reach: break
            q = things(X[i] + d[0] * s, Y[i] + d[1] * s, Z[i] + d[2] * s, S)[0]; sh = min(sh, .5 + .5 * 14. * q / s)
            if sh < .02: sh = 0.; break
            s += max(q * .9, .004)
        sh = clamp(sh, 0., 1.); o[i] = sh * sh * (3 - 2 * sh)
    return o
@njit(parallel=True, fastmath=True, cache=True)
def tones(M, N, ao, V, B, LK, G, amb, nf):
    """B: which row of V is the shadow of each light. -> tone, and whose light it is. Where two colours meet there is a dark seam (the rule in cast.py)"""
    H, W = M.shape; T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.int64)
    for j in prange(H):
        fam = np.zeros(nf)
        for i in range(W):
            if M[j, i] < 0: continue
            fam[:] = 0.
            for l in range(LK.shape[0]): fam[int(LK[l, 1])] += LK[l, 0] * V[B[l], j, i] * G[l, j, i] * (.5 + .5 * ao[j, i])
            a = 0; v1 = 0.; v2 = 0.
            for k in range(nf):
                if fam[k] > v1: v2 = v1; v1 = fam[k]; a = k
                elif fam[k] > v2: v2 = fam[k]
            T[j, i] = max(amb * ao[j, i] * (.65 + .35 * N[2, j, i]) + v1 - .85 * v2, 0.); F[j, i] = a if v1 > .02 else 0
    return T, F
def ramps_():
    o = {}; dark = ([0, 1, 1], [0, 1, 2, 14], [0, 1, 2, 14], [0, 1, 1, 13], [0, 1, 1, 2], [0, 1, 11]); put = lambda m, *r: o.__setitem__(m, r)
    put(IRON, [0, 1, 8, 9], [0, 1, 2, 14, 14], [0, 1, 8, 14, 15], [0, 1, 2, 13, 13], [0, 1, 2, 3, 3], [0, 1, 2, 11]); put(TAPE, [0, 2, 2, 14, 14], [0, 2, 14, 14, 14], [0, 2, 14, 14, 15], [0, 1, 2, 13, 14], [0, 1, 2, 2, 2, 14], [0, 1, 2, 14])
    put(WALL, *dark); put(PAD, [0, 1, 1, 2], [0, 1, 2, 14], [0, 1, 2, 14], [0, 1, 1, 13], [0, 1, 2, 2], [0, 1, 11]); put(RAIL, [0, 1, 2], [0, 1, 2, 14], [0, 1, 2, 14, 15], [0, 1, 13], [0, 1, 2, 3], [0, 1, 11]); put(INSIDE, *[[0, 0, 1]] * 6)
    put(SLEEVE, [0, 1, 2, 8, 9, 9], [0, 1, 2, 2, 14, 14], [0, 1, 2, 8, 14, 15], [0, 1, 1, 2, 13, 13], [0, 1, 1, 2, 3, 3], [0, 1, 1, 2, 11, 11])
    put(HO, [0, 1, 2, 3, 9], [0, 2, 14, 14, 14], [0, 2, 14, 14, 15], [0, 1, 2, 13, 13], [0, 1, 2, 3, 3], [0, 1, 2, 11, 12]); put(HO + 1, [0, 2, 3, 9, 10], [0, 2, 14, 14, 9], [0, 2, 14, 14, 15], [0, 1, 13, 13, 9], [0, 2, 3, 3, 9], [0, 1, 2, 11, 12]); put(HO + 2, [0, 1, 2, 2, 8], [0, 1, 2, 2, 14], [0, 1, 2, 8, 14], [0, 1, 1, 2, 13], [0, 1, 1, 2, 3], [0, 1, 1, 2, 11]); put(HO + 3, *[[0, 0, 1]] * 6); put(HO + 4, *o[HO])
    put(FRAME, [0, 1, 1, 8], [0, 1, 2, 14], [0, 1, 2, 14, 14, 15], [0, 1, 2, 13], [0, 1, 2], [0, 1, 11]); put(SEATM, [0, 1, 1, 8], [0, 1, 2, 14], [0, 1, 2, 14, 14], [0, 1, 2, 13], [0, 1, 2], [0, 1, 11]); put(BEAM, [0, 0, 1], [0, 1, 2, 14], [0, 1, 2, 14, 14], [0, 1, 2, 13], [0, 1, 2], [0, 1, 11]); put(WEB, [0, 1, 8, 9], [0, 1, 2, 14, 14], [0, 2, 14, 15, 15], [0, 1, 2, 13, 13], [0, 1, 2, 3], [0, 1, 1, 11, 11]); put(BUCKLE, [0, 1, 9, 10], [0, 2, 14, 14, 14], [0, 2, 15, 15, 10], [0, 1, 13, 13], [0, 2, 3, 9], [0, 1, 11, 12]); put(CABLE, [0, 1, 1], [0, 1, 2, 14], [0, 1, 14, 15], [0, 1, 2, 13], [0, 1, 2], [0, 1, 11]); put(ORANGES, [0, 1, 2, 2], *[[0, 2, 14, 14]] * 2, [0, 1, 2, 13], [0, 1, 2], [0, 1, 2]); put(WRAP, [0, 0, 1], [0, 1, 2, 14], [0, 1, 2, 15], [0, 1, 2], [0, 1, 2], [0, 1, 2]); put(LAMPG, *[[1, 14, 15, 15, 15]] * 6); put(PLANE, *[[0, 1, 8, 9, 10]] * 6)
    return o
RAMPS = ramps_(); ROW = 80
def ink(M, T, Fam, F, pitch, ramps=None, gap=.08):
    R = np.zeros((ROW * 6, 8), np.int64); n = np.full(ROW * 6, 2, np.int64)
    for m, rs in {**RAMPS, **(ramps or {})}.items():
        for k in range(6): r = rs[min(k, len(rs) - 1)]; R[m + ROW * k, :len(r)] = r; n[m + ROW * k] = len(r)
    H, W = M.shape; return burin.engrave(np.where(M >= 0, M + ROW * Fam, -1).astype(np.int64), T, F, np.full((H, W), -1, np.int8), R, n, np.ones(ROW * 6, np.int64), pitch, gap, LIN)
class Seen: pass
_MEM = {}
def looked(w, h, cam, S, L, near, far):
    """what does not move is traced once: the last two views are remembered"""
    k = (w, h, cam.row().tobytes(), S.tobytes(), L.tobytes(), near, far)
    if k not in _MEM:
        while len(_MEM) > 1: _MEM.pop(next(iter(_MEM)))
        _MEM[k] = look_(w, h, cam.row(), S, L, near, far, .5 / cam.mm * 36 / w, np.full((1, 1), 1e9, np.float32))
    return _MEM[k]
def stage(cam, w, h, S, lights, gate=None, amb=.16, pitch=8., ramps=None, near=.15, far=6., raw=False, use=None):
    """w, h in samples. use: which of the lights reach the set at all (their numbers stay what gate() knows them by). raw: do not print it yet, give back the numbers. Lights that come from one place share one shadow"""
    use = list(range(len(lights))) if use is None or not len(lights) else list(use); L = np.array([lights[k][:4] for k in use], float).reshape(-1, 4); L[:, 1:4] = [l / np.linalg.norm(l) if k == 0 else l for k, l in zip(L[:, 0], L[:, 1:4])]
    own, back = np.unique(L, axis=0, return_inverse=True) if len(L) else (L, np.zeros(0, int)); back = np.asarray(back).ravel(); M, A = looked(w, h, cam, S, own, near, far); V = A[6:]; Z = np.where(M < 0, np.float32(1e9), A[1]); G = np.ones((len(use), h, w), np.float32); j, i = np.nonzero(M >= 0)
    if gate is not None and len(j):
        R_ = burin.rays(cam, w, h)
        for q in range(0, len(j), 1 << 20):
            a, b = j[q:q + (1 << 20)], i[q:q + (1 << 20)]; X = cam.eye + R_[a, b] * Z[a, b][:, None]; X, Y, Z_ = X[:, 0].copy(), X[:, 1].copy(), X[:, 2].copy()
            for n, k in enumerate(use): G[n][a, b] = gate(k, X, Y, Z_)
    T, Fam = tones(M, A[2:5], A[5], V, back.astype(np.int64), np.array([[lights[k][4], FAM.get(int(lights[k][5]), 0)] for k in use], float).reshape(-1, 2), G, amb, 6)
    if raw: s = Seen(); s.M, s.A, s.T, s.Fam, s.Z, s.V, s.G = M.copy(), A, T, Fam, Z, V, G; return s
    im = ink(M, T, Fam, A[0], pitch, ramps); im[M < 0] = LIN[0]; return im, Z, M
# ------------------------------------------------------------------ the empty cab: what is outside, the light in the dust, the picture in the air
LEAVES = np.array([[2.9, -3.3, 1.5, -.88, .42, .20, .22, 9.], [-2.3, -3.1, 1.2, .90, .40, -.16, -9., -.30], [.0, -4.6, 3.9, .10, .62, -.78, -9., 9.]])        # a point, a normal, and from where to where in x: three leaves of something folded, a black split between two of them
@njit(parallel=True, fastmath=True, cache=True)
def outside(C, M, T, F, Z, Q, L, power):
    """through the windows: flat pale planes, ruled, and the lamp's light on them"""
    H, W = M.shape
    for j in prange(H):
        for i in range(W):
            if M[j, i] >= 0: continue
            dx, dy, dz = ray(C, W, H, i, j); tb = 1e9; kb = -1
            for k in range(Q.shape[0]):
                q = Q[k]; n = ln(q[3], q[4], q[5]); den = (dx * q[3] + dy * q[4] + dz * q[5]) / n
                if den > -1e-4: continue
                t = ((q[0] - C[0]) * q[3] + (q[1] - C[1]) * q[4] + (q[2] - C[2]) * q[5]) / n / den; x = C[0] + dx * t
                if t > 0 and t < tb: tb = t; kb = k if q[6] < x < q[7] else -2
            if kb < 0: continue
            q = Q[kb]; n = ln(q[3], q[4], q[5]); x, y, z = C[0] + dx * tb, C[1] + dy * tb, C[2] + dz * tb; lx, ly, lz = L[0] - x, L[1] - y, L[2] - z; D = ln(lx, ly, lz); nl = max((lx * q[3] + ly * q[4] + lz * q[5]) / n / D, 0.)
            M[j, i] = PLANE; Z[j, i] = tb; T[j, i] = power * (nl * .75 + .25) / (1 + (D / 2.1) ** 2); a = (.42, -.30, .15)[kb]; F[j, i] = (z * math.cos(a) + (y if kb < 2 else x) * math.sin(a)) / .025
@njit(parallel=True, fastmath=True, cache=True)
def shaft(W, H, C, Z, L, A, ch, D0, y0, y1, n, Q):
    """the lit dust: how much of the beam each line of sight goes through, which ruled line it is on (counted round the point the beam spreads from), and how far from the lamp. L: that point; D0: how far in front of it the glass is.
    Q: 12 numbers, a place and three rows: the whole beam, with its window, turned about that place (see turn())"""
    B = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); D_ = np.zeros((H, W), np.float32)
    gx, gy, gz = L[0] - Q[0], L[1] - Q[1], L[2] - Q[2]; wx = Q[0] + gx * Q[3] + gy * Q[6] + gz * Q[9] - C[0]; wy = Q[1] + gx * Q[4] + gy * Q[7] + gz * Q[10] - C[1]; wz = Q[2] + gx * Q[5] + gy * Q[8] + gz * Q[11] - C[2]; still = Q[3] + Q[7] + Q[11] > 2.9999; dp = wx * C[3] + wy * C[4] + wz * C[5]; lx = .5 + (wx * C[6] + wy * C[7] + wz * C[8]) / dp * C[12]; ly = .5 * H / W - (wx * C[9] + wy * C[10] + wz * C[11]) / dp * C[12]
    for j in prange(H):
        for i in range(W):
            dx, dy, dz = ray(C, W, H, i, j); F[j, i] = math.atan2((j + .5) / W - ly, (i + .5) / W - lx); a, b = (y0 - C[1]) / dy, (y1 - C[1]) / dy; t0, t1 = max(min(a, b), .3), min(max(a, b), Z[j, i])
            if t1 <= t0: continue
            s = 0.; q = 0.; st = (t1 - t0) / n
            for k in range(n):
                t = t0 + (k + .5) * st; x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t
                if y > RF and (abs(x) > RX or z < 0 or z > RZ) or (y < RF and not still): continue
                gx, gy, gz = x - Q[0], y - Q[1], z - Q[2]; x = Q[0] + Q[3] * gx + Q[4] * gy + Q[5] * gz; y = Q[1] + Q[6] * gx + Q[7] * gy + Q[8] * gz; z = Q[2] + Q[9] * gx + Q[10] * gy + Q[11] * gz; ex, ey, ez = x - L[0], y - L[1], z - L[2]; D = ln(ex, ey, ez); p = ex * A[0] + ey * A[1] + ez * A[2]
                if p / D < ch or p < D0: continue
                if y > RF - .15:
                    u = (RF - .15 - L[1]) / (y - L[1])
                    if opening(L[0] + ex * u, L[2] + ez * u) > 0: continue
                s += st; q += (p - D0) * st
            B[j, i] = s; D_[j, i] = q / max(s, 1e-6)
    return B, F, D_
@njit(parallel=True, fastmath=True, cache=True)
def rule(im, B, G, k, cap, pitch, reg, lin):
    """light in the dust, cut as lines that run out from the lamp. B: how much of it is on each line of sight; G: the angle about the lamp. They stand `pitch` samples apart near it and far from it: where they would crowd, every second one dies away (as in burin.engrave)"""
    H, W = B.shape
    for j in prange(H):
        for i in range(W):
            c = min(B[j, i] * k, cap)
            if c <= .015: continue
            f = G[j, i] * 400.; gx = min(abs(G[j, min(i + 1, W - 1)] - G[j, i]), abs(G[j, i] - G[j, max(i - 1, 0)])); gy = min(abs(G[min(j + 1, H - 1), i] - G[j, i]), abs(G[j, i] - G[max(j - 1, 0), i])); g = math.hypot(gx, gy) * 400. + 1e-7; lv = math.log2(g * pitch); o = math.floor(lv); fr = lv - o
            s = f / 2.0 ** o * .5; r = s - math.floor(s); px = g / 2.0 ** o * .5; wide = c * .25 * (1 + fr); thin = c * .25 * (1 - fr); a = clamp((wide - min(r, 1 - r)) / px + .5, 0., 1.)
            if thin > .15 * px: a = max(a, clamp((thin - abs(r - .5)) / px + .5, 0., 1.))
            if px > .45: a = c
            for h in range(3): im[j, i, h] = im[j, i, h] * (1 - a) + lin[reg, h] * a
@njit(parallel=True, fastmath=True, cache=True)
def spot(X, Y, Z, L, A, ch, soft, Q):
    """light from the lamp outside on points of the cab: a hard cone, cut by the window it comes through"""
    o = np.zeros(X.shape[0], np.float32)
    for i in prange(X.shape[0]):
        gx, gy, gz = X[i] - Q[0], Y[i] - Q[1], Z[i] - Q[2]; x = Q[0] + Q[3] * gx + Q[4] * gy + Q[5] * gz; y = Q[1] + Q[6] * gx + Q[7] * gy + Q[8] * gz; z = Q[2] + Q[9] * gx + Q[10] * gy + Q[11] * gz; dx, dy, dz = x - L[0], y - L[1], z - L[2]; D = ln(dx, dy, dz); v = clamp(((dx * A[0] + dy * A[1] + dz * A[2]) / D - ch) / soft + .5, 0., 1.)
        if v <= 0: continue
        if y > RF - .1: u = (RF - .15 - L[1]) / (y - L[1]); v *= clamp(.5 - opening(L[0] + dx * u, L[2] + dz * u) / .02, 0., 1.)
        o[i] = v
    return o
def turn(c, axis, a):
    """a turn about a place, by a (radians, right-handed), as shaft() and spot() want it: it takes a point back to where it would be if nothing had turned"""
    k = np.asarray(axis, float) / np.linalg.norm(axis); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.concatenate([np.asarray(c, float), (np.eye(3) - math.sin(a) * K + (1 - math.cos(a)) * K @ K).ravel()])
# ------------------------------------------------------------------ straps and cables that move by themselves
@njit(fastmath=True, cache=True)
def chain_(p, rest, base, acc, keep, damp, stiff, dt, every):
    n = p.shape[0]; T = acc.shape[0]; out = np.empty((T // every, n, 3)); a = p.copy(); b = p.copy(); L = np.empty(n - 1)
    for i in range(n - 1): L[i] = math.sqrt(((p[i + 1] - p[i]) ** 2).sum())
    for s in range(T // every * every):
        if s % every == 0: out[s // every] = a
        for i in range(2, n):
            for c in range(3): v = (a[i, c] - b[i, c]) * (1 - damp * dt); b[i, c] = a[i, c]; a[i, c] += v + (acc[s, c] + keep * (rest[i, c] - a[i, c])) * dt * dt
        for i in range(2): a[i] = p[i] + base[s]
        for _ in range(16):
            for i in range(1, n - 1):
                d = a[i + 1] - a[i]; l = math.sqrt((d ** 2).sum()) + 1e-9; d *= (l - L[i]) / l
                if i < 2: a[i + 1] -= d
                else: a[i] += d * .5; a[i + 1] -= d * .5
            for i in range(2, n - 1):
                for c in range(3): q = ((a[i - 1, c] + a[i + 1, c]) - (rest[i - 1, c] + rest[i + 1, c]) - 2 * (a[i, c] - rest[i, c])) * stiff * .25; a[i, c] += q
    return out
def chain(rest, seconds, acc, base=None, keep=6., damp=2.5, stiff=.2, fps=24, sub=20, start=None):
    """a strap let go, second by second: a row of points, held at its first two. rest: where it floats when nothing pulls; acc(t), base(t): what pulls it, how far its foot has been moved (3 numbers each). -> (frames, points, 3). It depends on nothing but what is given, so make it once"""
    n = int(math.ceil(seconds * fps)) + 2; T = np.arange(n * sub) / (fps * sub); A = np.array([acc(t) for t in T], float); B = np.zeros((len(T), 3)) if base is None else np.array([base(t) for t in T], float); rest = np.asarray(rest, float); return chain_((rest if start is None else np.asarray(start, float)).copy(), rest, B, A, float(keep), float(damp), float(stiff), 1. / (fps * sub), sub)
def curve(*P):
    """NP points, evenly spaced, along a smooth curve through P"""
    P = np.array(P, float); Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); o = []
    for i in range(1, len(Q) - 2):
        a, b, c, d = Q[i - 1:i + 3]; o += [.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - a - 3 * c + d) * u ** 3) for u in np.linspace(0, 1, 24, endpoint=False)]
    o = np.array(o + [P[-1]]); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(o, axis=0), axis=1))]; return np.stack([np.interp(np.linspace(0, l[-1], NP), l, o[:, k]) for k in range(3)], 1)
def band(p, side, hw=.024, th=.0008, ro=.0016, mat=WEB, twist=None, buckle=0., face=None):
    """one of the things bands() draws. p: NP points; side: which way its width lies at the foot; face: or, a direction it lies flat to all along; twist: radians at each point, from there"""
    p = np.asarray(p, float); t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12; w = np.asarray(side, float); W = []
    for k in range(NP):
        if face is not None: w = np.cross(t[k], face)
        w = w - t[k] * (w @ t[k]); w = w / (np.linalg.norm(w) + 1e-12); q = 0. if twist is None else twist[k]; W.append(w * math.cos(q) + np.cross(t[k], w) * math.sin(q))
    c = (p.min(0) + p.max(0)) / 2; return np.concatenate([c, [np.linalg.norm(p - c, axis=1).max() + max(hw, buckle * 2.4) + .02, hw, th, ro, mat, np.linalg.norm(np.diff(p, axis=0), axis=1).mean(), buckle], np.hstack([p, np.array(W)]).ravel()])
def hang(S, *B):
    """puts bands into S"""
    S[BD] = len(B)
    for r, b in enumerate(B): S[BD + 1 + r * BS:BD + 1 + (r + 1) * BS] = b
    return S
