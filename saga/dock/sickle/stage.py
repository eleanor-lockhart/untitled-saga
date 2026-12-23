"""The hall, the old ship in it, one small figure and lamps: one engraved frame. Metres, z up. Planes are met exactly (wreck.py), the ship and the figure are walked to.

    press(model, cam, W, H, bright=, warm=, glow=, lamps=, mini=, ...) -> uint8       see its docstring
Two lights, two families of registers: cold (bone, 0 1 8 9 A: the light nobody sees) and warm (F falling to E: lamps, and the stones when they answer). A place belongs to whichever is stronger there."""
import sys, os, math, pathlib
HERE = pathlib.Path(__file__).resolve(); COMMON = HERE.parents[1] / 'common'
import hashlib as _hl, numba as _nb                                                        # numba compares the contents of this file only, not its time, and it never looks at what we call: so what is compiled here lies in a folder named after the contents of both
_HOME = str(HERE.parent / '__pycache__' / _hl.md5((COMMON / 'sickle.py').read_bytes() + HERE.read_bytes()).hexdigest()[:10])
import old; old.use('shift/derelict', 'shift/common', 'shift/yard')
import numpy as np, cv2, burin, sickle
from numba import njit, prange
from burin import LIN, Cam, ln, clamp
from wreck import Model, meet, shade_grad, engrave, project, unit, point, ray
from props import mini, stance, MINI_RAMPS
from sickle import field, skin, lay, tab, ss, HORN, CORE, CORD, TANG, HOOD, PIT, TOOTH, EXT, DS, FINE
PLANE, RIM, FLOOR, MINI, FAM = 50, 51, 52, 56, 80
R = np.zeros((2 * FAM, 8), np.int64); NR = np.full(2 * FAM, 2, np.int64); OWN = np.ones(2 * FAM, np.int64)
def ramp(m, cold=None, warm=None):
    for f, r in ((0, cold), (FAM, warm)):
        if r is not None: R[m + f, :len(r)] = r; NR[m + f] = len(r)
for m_ in sickle.RAMPS: ramp(m_, sickle.RAMPS[m_], sickle.WARM[m_])
for m_ in (PLANE, RIM, FLOOR): ramp(m_, [0, 1, 8, 9, 10], [0, 1, 8, 14, 15])
_W = {0: [0, 1, 2, 14, 15], 1: [1, 8, 14, 15], 2: [0, 1, 8, 15], 5: [0, 1, 8, 14], 6: [0, 1, 8, 14, 15], 7: [2, 14, 14, 15], 8: [0, 1, 8, 14], 9: [2, 14, 14, 15], 11: [1, 14, 15]}
for m_, r_ in MINI_RAMPS.items(): ramp(MINI + m_, [q if q != 3 else 8 for q in r_], _W.get(m_, r_))
_WAS, _nb.config.CACHE_DIR = _nb.config.CACHE_DIR, _HOME
@njit(fastmath=True, cache=True)
def shipward(ox, oy, oz, dx, dy, dz, S, t0, t1):
    """where a ray (in the ship's axes) enters and leaves the box round it"""
    for k in range(3):
        o, d, h = (ox, dx, S[4] + .6) if k == 0 else (oy, dy, S[5] + .4) if k == 1 else (oz, dz, S[7] + .6)
        if abs(d) < 1e-9:
            if abs(o) > h: return 1., 0.
            continue
        a, b = (-h - o) / d, (h - o) / d
        if a > b: a, b = b, a
        t0 = max(t0, a); t1 = min(t1, b)
    return t0, t1
@njit(fastmath=True, cache=True)
def shade_ship(Q, o0, o1, o2, l0, l1, l2, near, D, hard):
    """0..1: how much of a light gets past the ship. All in its own axes"""
    a, b = shipward(o0, o1, o2, l0, l1, l2, Q[0], near, D)
    if a >= b: return 1.
    s = max(a, near); sh = 1.
    for _ in range(140):
        if s > b: break
        d, m = field(o0 + l0 * s, o1 + l1 * s, o2 + l2 * s, Q)
        if d < .004 + s * .0002: return 0.
        sh = min(sh, hard * d / s); s += max(d * .9, .012)
    return clamp(sh, 0., 1.)
@njit(fastmath=True, cache=True)
def shade_mini(P, x, y, z, lx, ly, lz, D):
    cx, cy, cz = P[0] - x, P[1] - y, P[2] + .95 - z; b = cx * lx + cy * ly + cz * lz; g = b * b - (cx * cx + cy * cy + cz * cz - 1.82)
    if g <= 0: return 1.
    g = math.sqrt(g); s = max(b - g, .02); e = min(b + g, D - .14); sh = 1.
    for _ in range(60):
        if s > e: break
        d, m = mini(x + lx * s, y + ly * s, z + lz * s, P)
        if m == 12 or m == 13: d = max(d, .02)
        elif d < .002: return 0.
        else: sh = min(sh, 34 * d / s)
        s += max(d * .9, .006)
    return clamp(sh, 0., 1.)
@njit(fastmath=True, cache=True)
def shade_at(x, y, z, dx, dy, dz, e, t, kind, m, w, E, U, PO, VE, SL, LV, Q, HR, HO, MP, L, B0, B1, GL, TL, A):
    """one place: which way it faces (kind 1: in the ship's axes too), its cold light, its warm light"""
    S = Q[0]; t0 = 0.; t1 = 0.; oc = 1.; own = -1; a = b = c = 0.
    if kind == 0:
        p = PO[w]; f = 1. if dx * p[3] + dy * p[4] + dz * p[5] < 0 else -1.; nx, ny, nz = p[3] * f, p[4] * f, p[5] * f; own = w; g = shade_grad(p, x, y, z); t0 = g * LV[w, 0]; t1 = g * LV[w, 1]; rx, ry, rz = x + nx * e, y + ny * e, z + nz * e
        if LV[w, 2] + LV[w, 3] > 0:
            c0 = 0.; c1_ = 0.
            for k in range(TL.shape[0]):
                if TL[k, 3] + TL[k, 4] <= 1e-4: continue
                lx, ly, lz = TL[k, 0] - x, TL[k, 1] - y, TL[k, 2] - z; D = lx * lx + ly * ly + lz * lz; v = max(nx * lx + ny * ly + nz * lz, 0.) / (math.sqrt(D) + 1e-6) / (1. + D / (A[12] * A[12])) ** 1.5; c0 += TL[k, 3] * v; c1_ += TL[k, 4] * v
            t0 += c0 * LV[w, 2]; t1 += c1_ * LV[w, 3]
            if A[18] > A[17]: g = clamp((z - A[17]) / (A[18] - A[17]), 0., 1.); g = g * g * (3 - 2 * g); t0 *= g; t1 *= g
            if A[14] > 0: t0 = A[14] * (1. - math.exp(-t0 / A[14]))
            if A[15] > 0: t1 = A[15] * (1. - math.exp(-t1 / A[15]))
    elif kind == 1:
        X, Y, Zz = E[0] + U[0] * t, E[1] + U[1] * t, E[2] + U[2] * t; f0 = field(X + e, Y - e, Zz - e, Q)[0]; f1 = field(X - e, Y - e, Zz + e, Q)[0]; f2 = field(X - e, Y + e, Zz - e, Q)[0]; f3 = field(X + e, Y + e, Zz + e, Q)[0]; a, b, c = f0 - f1 - f2 + f3, -f0 - f1 + f2 + f3, -f0 + f1 - f2 + f3; g = ln(a, b, c) + 1e-12; a /= g; b /= g; c /= g
        oc = 0.; g = 1.
        for h in range(1, 4): hh = .38 * h; oc += max(hh - field(X + a * hh, Y + b * hh, Zz + c * hh, Q)[0], 0.) / hh * g; g *= .62
        oc = clamp(1 - .52 * oc, .12, 1.); nx, ny, nz = HR[0, 0] * a + HR[1, 0] * b + HR[2, 0] * c, HR[0, 1] * a + HR[1, 1] * b + HR[2, 1] * c, HR[0, 2] * a + HR[1, 2] * b + HR[2, 2] * c
        s, v, o_ = lay(X, Zz, S, Q[1]); q = clamp((s + EXT) / DS, 0., B0.shape[0] - 1.001); k = int(q); q -= k; b0 = B0[k] + (B0[k + 1] - B0[k]) * q; b1 = B1[k] + (B1[k + 1] - B1[k]) * q; aa, bb, wp, tw = tab(Q[2], s)
        key = max(nx * A[0] + ny * A[1] + nz * A[2], 0.); bak = max(nx * A[5] + ny * A[6] + nz * A[7], 0.)
        if m >= TOOTH:
            g = GL[m - TOOTH]; t0 = b0 * (.16 + .92 * key) * oc; up = clamp((v - aa) / 6., 0., 1.)
            if g > 0: t1 = g * (.52 + .34 * oc * abs(ny) + .22 * key + .10 * up)
            t1 += b1 * A[11] * .4 * oc
        else:
            lv, lw = aa + 2.6 - v, wp * 0. - (Y - wp) * .55; g = ln(lv, lw, 0.) + 1e-6                                  # the stones light the flank that is turned toward them
            h0 = lay(X + .5, Zz, S, Q[1])[1] - v; h1 = lay(X, Zz + .5, S, Q[1])[1] - v; h2_ = math.sqrt(h0 * h0 + h1 * h1) + 1e-9; h0 /= h2_; h1 /= h2_; c1 = max((a * h0 + c * h1) * lv / g + b * lw / g, 0.)
            t0 = (b0 * A[4] * (.10 + .95 * key) + A[3] + A[8] * bak * bak) * oc; t1 = b1 * A[11] * (c1 * A[16] + .05 + clamp((37. - s) / 7., 0., 1.) * A[13] * (.06 + .9 * key)) * (.4 + .6 * oc)
        if A[21] > A[20]: g = clamp((z - A[20]) / (A[21] - A[20]), 0., 1.); t0 *= 1. - (1. - A[22]) * g * g * (3. - 2. * g)
        rx, ry, rz = x + nx * e * 4, y + ny * e * 4, z + nz * e * 4
    else:
        f0 = mini(x + e, y - e, z - e, MP)[0]; f1 = mini(x - e, y - e, z + e, MP)[0]; f2 = mini(x - e, y + e, z - e, MP)[0]; f3 = mini(x + e, y + e, z + e, MP)[0]; nx, ny, nz = f0 - f1 - f2 + f3, -f0 - f1 + f2 + f3, -f0 + f1 - f2 + f3; g = ln(nx, ny, nz) + 1e-12; nx /= g; ny /= g; nz /= g
        t0 = A[10] * (.5 + .5 * max(nx * A[0] + ny * A[1] + nz * A[2], 0.)); rx, ry, rz = x + nx * e * 3, y + ny * e * 3, z + nz * e * 3
    tl = 0.
    for l in range(L.shape[0]):
        q_ = L[l]; pw = q_[3] * q_[5 + kind]
        if pw <= 0: continue
        lx, ly, lz = q_[0] - x, q_[1] - y, q_[2] - z; D = ln(lx, ly, lz) + 1e-9; lx /= D; ly /= D; lz /= D; nl = nx * lx + ny * ly + nz * lz
        if nl <= 0: continue
        v = pw * nl / (1. + (D / q_[4]) ** 2)
        if q_[13] < 1.5:
            co = -(lx * q_[10] + ly * q_[11] + lz * q_[12])
            if co < q_[14]: continue
            s = clamp((co - q_[14]) / (q_[13] - q_[14]), 0., 1.); v *= s * s * (3 - 2 * s)
        if v < .006: continue
        if A[9] > 0:
            f0, f1, f2 = rx - HO[0], ry - HO[1], rz - HO[2]; v *= shade_ship(Q, HR[0, 0] * f0 + HR[0, 1] * f1 + HR[0, 2] * f2, HR[1, 0] * f0 + HR[1, 1] * f1 + HR[1, 2] * f2, HR[2, 0] * f0 + HR[2, 1] * f1 + HR[2, 2] * f2, HR[0, 0] * lx + HR[0, 1] * ly + HR[0, 2] * lz, HR[1, 0] * lx + HR[1, 1] * ly + HR[1, 2] * lz, HR[2, 0] * lx + HR[2, 1] * ly + HR[2, 2] * lz, max(.02, e * 3), D - q_[8], q_[9])
            if v < .006: continue
        if MP[60] > 0: v *= shade_mini(MP, rx, ry, rz, lx, ly, lz, D)
        if v > 0 and meet(PO, VE, SL, rx, ry, rz, lx, ly, lz, max(1e-3, e), D - q_[8], own)[1] >= 0: v = 0.
        tl += v * (.45 + .55 * oc)
    return a, b, c, t0, t1, tl
@njit(fastmath=True, cache=True)
def way(i, j, W, H, C):
    sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; mm = C[12]; return C[3] * mm + C[6] * sx + C[9] * sy, C[4] * mm + C[7] * sx + C[10] * sy, C[5] * mm + C[8] * sx + C[11] * sy
@njit(parallel=True, fastmath=True, cache=True)
def trace(W, H, C, PO, VE, SL, LV, Q, HR, HO, MP, L, B0, B1, GL, TL, A):
    """LV (n, 4): how bright each plane is now, cold and warm, and how much it takes of the light of the stones, cold and warm. TL (n, 5): the stones as lamps: x y z cold warm; A[12] their reach. HR, HO: how the ship stands. MP: the figure (stance), MP[60]: 0 none, 1 there, 2 only its shadow. L rows: x y z power reach, on the planes 0..1, on the ship, on the figure, near, hard; 10-12 aim, 13 14 cosines (an open lamp: 13 = 2)
    B0, B1: light along the ship, cold and warm, one value for every DS metres; GL: how much each stone shines by itself. A: 0-2 the way the cold light comes from, 3 what there is everywhere, 4 how much of the cold light the body takes, 5-7 a second cold light, from behind, 8 its strength, 9 ship there?, 10 what the figure gets from nowhere, 11 how much light a stone's own shine throws on the body, 19 samples that lie on one thing are lit once, four at a time, 20-22 between these two heights the cold light on the ship falls to this much of itself
    A thick ray goes first for every 8 x 8 samples and says how far all of them are free of the ship"""
    M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float64); G = np.full((H, W), -1., np.float32); Z = np.full((H, W), 1e9, np.float32); K = np.full((H, W), -1, np.int8); O = np.full((H, W), -1, np.int32); N8 = 8; HB, WB = (H + N8 - 1) // N8, (W + N8 - 1) // N8; FR = np.zeros((HB, WB))
    S = Q[0]; ex, ey, ez = C[0], C[1], C[2]; pix = 1. / (C[12] * W); px_, py_, pz_ = ex - HO[0], ey - HO[1], ez - HO[2]; E = (HR[0, 0] * px_ + HR[0, 1] * py_ + HR[0, 2] * pz_, HR[1, 0] * px_ + HR[1, 1] * py_ + HR[1, 2] * pz_, HR[2, 0] * px_ + HR[2, 1] * py_ + HR[2, 2] * pz_); wide = .7072 * N8 * pix * 1.02
    if A[9] > 0:
        for bj in prange(HB):
            for bi in range(WB):
                dx, dy, dz = way(bi * N8 + N8 / 2 - .5, bj * N8 + N8 / 2 - .5, W, H, C); dl = ln(dx, dy, dz); dx /= dl; dy /= dl; dz /= dl; u0, u1, u2 = HR[0, 0] * dx + HR[0, 1] * dy + HR[0, 2] * dz, HR[1, 0] * dx + HR[1, 1] * dy + HR[1, 2] * dz, HR[2, 0] * dx + HR[2, 1] * dy + HR[2, 2] * dz; t = .05
                for _ in range(160):
                    d, mk = field(E[0] + u0 * t, E[1] + u1 * t, E[2] + u2 * t, Q); q = (t + d * .84) / (1. + wide) - t
                    if q < .002 or t > 600.: break
                    t += q
                FR[bj, bi] = t
    for j in prange(H):
        for i in range(W):
            Dx, Dy, Dz = way(i, j, W, H, C); dl = ln(Dx, Dy, Dz); dx, dy, dz = Dx / dl, Dy / dl, Dz / dl; t, w = meet(PO, VE, SL, ex, ey, ez, dx, dy, dz, 1e-3, 1e9); kind = 0 if w >= 0 else -1; m = int(PO[w, 13]) if w >= 0 else -1
            if A[9] > 0:
                u0, u1, u2 = HR[0, 0] * dx + HR[0, 1] * dy + HR[0, 2] * dz, HR[1, 0] * dx + HR[1, 1] * dy + HR[1, 2] * dz, HR[2, 0] * dx + HR[2, 1] * dy + HR[2, 2] * dz; a, b = shipward(E[0], E[1], E[2], u0, u1, u2, S, .05, t); s = max(a, FR[j // N8, i // N8])
                if a < b:
                    for _ in range(260):
                        if s > b: break
                        d, mk = field(E[0] + u0 * s, E[1] + u1 * s, E[2] + u2 * s, Q)
                        if d < .45 * pix * s + 1e-4: t = s; kind = 1; m = mk; break
                        s += d * .86
            if MP[60] == 1:
                cx, cy, cz = MP[0] - ex, MP[1] - ey, MP[2] + .95 - ez; b = cx * dx + cy * dy + cz * dz; g = b * b - (cx * cx + cy * cy + cz * cz - 1.82)
                if g > 0:
                    g = math.sqrt(g); s = max(b - g, .02); e = min(b + g, t)
                    for _ in range(200):
                        if s > e: break
                        d, mk = mini(ex + dx * s, ey + dy * s, ez + dz * s, MP)
                        if d < .4 * pix * s + 1e-5: t = s; kind = 2; m = mk; break
                        s += d * .86
            if kind >= 0: K[j, i] = kind; M[j, i] = m; O[j, i] = w if kind == 0 else -1; Z[j, i] = t
    for bj in prange((H + 1) // 2):
        for bi in range((W + 1) // 2):
            j0, i0 = bj * 2, bi * 2; j1, i1 = min(j0 + 2, H), min(i0 + 2, W); m = M[j0, i0]; kind = K[j0, i0]; w = O[j0, i0]; lo = hi = Z[j0, i0]; one = A[19] > 0 and kind >= 0
            for j in range(j0, j1):
                for i in range(i0, i1): one = one and M[j, i] == m and K[j, i] == kind and O[j, i] == w; lo = min(lo, Z[j, i]); hi = max(hi, Z[j, i])
            one = one and hi - lo < 6. * pix * lo; have = False; a = b = c = t0 = t1 = tl = 0.
            for j in range(j0, j1):
                for i in range(i0, i1):
                    kind = K[j, i]
                    if kind < 0: continue
                    m = int(M[j, i]); w = O[j, i]; t = float(Z[j, i])
                    if kind == 2 and m == 13: M[j, i] = MINI + 13 + FAM; T[j, i] = 1.; F[j, i] = 0.; continue
                    if one and not have: Dx, Dy, Dz = way(i0 + .5, j0 + .5, W, H, C); t = (lo + hi) / 2
                    else: Dx, Dy, Dz = way(i, j, W, H, C)
                    dl = ln(Dx, Dy, Dz); dx, dy, dz = Dx / dl, Dy / dl, Dz / dl; u = (HR[0, 0] * dx + HR[0, 1] * dy + HR[0, 2] * dz, HR[1, 0] * dx + HR[1, 1] * dy + HR[1, 2] * dz, HR[2, 0] * dx + HR[2, 1] * dy + HR[2, 2] * dz)
                    if not (one and have): a, b, c, t0, t1, tl = shade_at(ex + dx * t, ey + dy * t, ez + dz * t, dx, dy, dz, max(2e-4, t * pix * 1.2), t, kind, m, w, E, u, PO, VE, SL, LV, Q, HR, HO, MP, L, B0, B1, GL, TL, A)
                    if one and not have: have = True; t = float(Z[j, i]); Dx, Dy, Dz = way(i, j, W, H, C); dl = ln(Dx, Dy, Dz); dx, dy, dz = Dx / dl, Dy / dl, Dz / dl; u = (HR[0, 0] * dx + HR[0, 1] * dy + HR[0, 2] * dz, HR[1, 0] * dx + HR[1, 1] * dy + HR[1, 2] * dz, HR[2, 0] * dx + HR[2, 1] * dy + HR[2, 2] * dz)
                    x, y, z = ex + dx * t, ey + dy * t, ez + dz * t; keep = 1.
                    if kind == 0:
                        p = PO[w]; v = (x - p[0]) * p[9] + (y - p[1]) * p[10] + (z - p[2]) * p[11]; den = Dx * p[3] + Dy * p[4] + Dz * p[5]; tau = t / dl; ga = (C[6] * p[3] + C[7] * p[4] + C[8] * p[5]) / den; gb = (C[9] * p[3] + C[10] * p[4] + C[11] * p[5]) / den
                        g1 = tau * ((C[6] - Dx * ga) * p[9] + (C[7] - Dy * ga) * p[10] + (C[8] - Dz * ga) * p[11]); g2 = tau * ((C[9] - Dx * gb) * p[9] + (C[10] - Dy * gb) * p[10] + (C[11] - Dz * gb) * p[11]); F[j, i] = v * p[17] + p[18]; G[j, i] = math.sqrt(g1 * g1 + g2 * g2) * p[17] / W
                    elif kind == 1: F[j, i], keep, m = skin(E[0] + u[0] * t, E[1] + u[1] * t, E[2] + u[2] * t, a, b, c, m, Q)
                    else: F[j, i] = (z if m != 9 and m != 7 else z + x) * 150.; m += MINI
                    c0, c1 = t0 * keep, t1 * keep + tl; fam = c1 > c0; M[j, i] = m + (FAM if fam else 0); T[j, i] = (c1 + .3 * c0) if fam else (c0 + .3 * c1)
    return M, T, F, G, Z
_nb.config.CACHE_DIR = _WAS
def lamp(at, power, reach, planes=1., ship=1., mini=1., near=.15, hard=26., aim=None, half=180., soft=10.):
    a = unit(aim) if aim is not None else (0, 0, -1); return [*at, power, reach, planes, ship, mini, near, hard, *a, 2. if aim is None else math.cos(math.radians(half)), math.cos(math.radians(half + soft))]
NB_ = len(sickle.ship()[2])
S_AT = np.arange(NB_) * DS - EXT                                                            # metres along the ship for the entries of bright and warm
def press(model, cam, W, H, bright=0., warm=0., glow=None, level=None, lamps=(), figure=None, shadow_only=False, ship=True, key=(-.42, -.80, -.42), amb=.0, body=.55, back=(.2, .9, .3), rim=0., nowhere=0., throw=1., ss=2, pitch=5.6, gap=.08, after=None, hall=None, raw=False, stones=None, reach=15., haft=0., top=0., topw=0., flank=1.15, low=(0., 0.), quick=False, crossed=0., lace=None, fade=(0., 0., 1.)):
    """bright, warm: light along the ship, cold and warm: numbers, or arrays like S_AT. glow: a number for every stone, how much it shines by itself (F). level: (n, 4), how bright each plane of the model is, cold and warm, and how much of the stones' own light it takes, cold and warm (default: 1 0 0 0); reach: how far that light goes; haft: how much of the warm light the handle shows, which has no stones; top, topw: no fold gets brighter than this, cold and warm (0: no such limit); flank: how much of the warm light of the stones falls on the horn beside them; low: between these two heights the folds lose themselves in the dark, so that the line of the floor is not seen; quick: light four samples at once where they lie on one thing (close views); crossed: how the laced stone is mended (sickle.ship); lace: other registers for its cord, cold and warm; fade: (z0, z1, k), between these heights the cold light on the ship falls to k of itself
    lamps: rows of lamp(...). figure: props.stance(...). key, back: where the two cold lights come from; body: how much of the cold light the horn takes; rim: the light from behind on its edges; throw: how much the shining stones light the horn; stones: other registers for a stone in warm light; after(img, Z, w, h): draw on top"""
    PO, VE, SL = model if isinstance(model, tuple) else model.arrays(); w, h = W * ss, H * ss; Q = sickle.ship(crossed=crossed); HR, HO = hall or sickle.HALL; ful = lambda q: np.full(NB_, float(q)) if np.isscalar(q) else np.asarray(q, float); gl = np.zeros(40); g = np.zeros(0) if glow is None else np.asarray(glow, float); gl[:len(g)] = g
    MP = np.zeros(64)
    if figure is not None: MP[:len(figure)] = figure; MP[60] = 2 if shadow_only else 1
    LV = np.tile([1., 0., 0., 0.], (len(PO), 1)) if level is None else np.asarray(level, float); L = np.array(lamps, float) if len(lamps) else np.zeros((0, 15)); A = np.array([*unit(key), amb, body, *unit(back), rim, 1. if ship else 0., nowhere, throw, reach, haft, top, topw, flank, *low, 1. if quick else 0., *fade], float); b_, w_ = ful(bright), ful(warm); TL = np.array([[*q['at'], float(np.interp(q['s'], S_AT, b_)), gl[k]] for k, q in enumerate(sickle.TEETH)], float)
    M, T, F, G, Z = trace(w, h, cam.row(), PO, VE, SL, LV, Q, HR, HO, MP, L, b_, w_, gl, TL, A)
    R_, N_ = R, NR
    if lace is not None:
        R_, N_ = R.copy(), NR.copy()
        for f_, r_ in ((0, lace[0]), (FAM, lace[1])): R_[f_ + sickle.LACE] = 0; R_[f_ + sickle.LACE, :len(r_)] = r_; N_[f_ + sickle.LACE] = len(r_)
    if stones is not None: R_, N_ = R_.copy(), N_.copy(); R_[FAM + TOOTH:FAM + TOOTH + 40, :len(stones)] = stones; N_[FAM + TOOTH:FAM + TOOTH + 40] = len(stones)
    img = engrave(M, T, F, G, np.full(M.shape, -1, np.int8), R_, N_, OWN, pitch * ss * W / 1280, gap, LIN)
    if raw: return img, Z, M, T
    if after: after(img, Z, w, h)
    return burin.down(img, ss)
