"""The sky over Kaledathela, by direction only: it is the same sky whichever way the camera is pointed.
The Primary, the Worm-border, stars. Tone is engraved like everything else (burin.engrave)."""
import math
import numpy as np
from numba import njit, prange
from burin import clamp, h2, vn

SKY, PRIMARY, STAR, RAIL, STARB = 0, 1, 2, 3, 4        # materials 0..9 belong to the sky

@njit(parallel=True, fastmath=True)
def sky(M, T, F, K, Z, C, S):
    """S: primary azimuth, altitude, radius, tilt (deg); sun direction on it x, y, z; horizon glow; border azimuth, lean; time; px per radian;
    share of the stars kept; light on the border; width in px of a lit edge on the primary, on the side its sun is"""
    H, W = M.shape; R = math.pi / 180
    pa, pb, pr, tl = S[0] * R, S[1] * R, S[2] * R, S[3] * R
    cx, cy, cz = math.sin(pa) * math.cos(pb), math.cos(pa) * math.cos(pb), math.sin(pb)
    rx, ry = math.cos(pa), -math.sin(pa); ux, uy, uz = -math.sin(pa) * math.sin(pb), -math.cos(pa) * math.sin(pb), math.cos(pb)
    for j in prange(H):
        for i in range(W):
            if M[j, i] >= 0: continue
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W
            dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            n = math.sqrt(dx * dx + dy * dy + dz * dz); dx /= n; dy /= n; dz /= n
            az = math.atan2(dx, dy); el = math.asin(clamp(dz, -1., 1.))
            # the ground haze
            M[j, i] = SKY; T[j, i] = S[7] * math.exp(-max(el, 0.) / .17) * (.86 + .28 * vn(az * 5 + 9, el * 26)) + .02
            F[j, i] = (el + .006 * math.sin(az * 9 + el * 30) + .004 * math.sin(az * 23)) * 340
            # the Worm-border: rails and rings, vanishing at the horizon
            ca = az - S[8] * R - el * S[9]; wd = .004 + .085 * max(el, 0.) ** 1.5; q = ca / wd
            if el > .0 and abs(q) < 1.35:
                pxr = 1 / (S[11] * wd); s = math.log(max(el, 1e-3)) * 7.5 + .16 * math.sqrt(max(1 - q * q, 0.)); fr = s - math.floor(s); w = .10
                rail = abs(abs(q) - 1) < max(.05, .8 * pxr); s2 = math.log(max(el, 1e-3)) * 7.5 - .16 * math.sqrt(max(1 - q * q, 0.)); f2 = s2 - math.floor(s2)
                if rail or (abs(q) < 1 and fr < w): M[j, i] = RAIL; T[j, i] = (.25 + .75 * clamp(el * 2.2, 0., 1.)) * S[13]; F[j, i] = el * 900
                elif abs(q) < 1 and f2 < w * .6: M[j, i] = RAIL; T[j, i] = .12 * S[13]; F[j, i] = el * 900
            # stars, thinning into the haze
            g = 46.; gi, gj = math.floor(az * g), math.floor(el * g); r1 = h2(gi, gj)
            if r1 > .52 and M[j, i] == SKY and h2(gi + 11, gj + 2) < S[12]:
                ex = (gi + .2 + .6 * h2(gi + 7, gj)) / g; ey = (gj + .2 + .6 * h2(gi, gj + 9)) / g; big = h2(gi + 3, gj + 5)
                rr = (.7 + 1.5 * big ** 6) / 1000; dd = math.hypot((az - ex) * math.cos(el), el - ey)
                if dd < rr and el > .10 + .2 * h2(gi, gj + 1): M[j, i] = STARB if big > .8 else STAR; T[j, i] = 1.
            # the Primary
            dc = dx * cx + dy * cy + dz * cz
            if dc > math.cos(pr):
                u = (dx * rx + dy * ry) / math.sin(pr); v = (dx * ux + dy * uy + dz * uz) / math.sin(pr); w2 = math.sqrt(max(1 - u * u - v * v, 0.))
                a = u * math.cos(tl) + v * math.sin(tl); b = -u * math.sin(tl) + v * math.cos(tl)
                b2 = b * .96 - w2 * .28; w3 = b * .28 + w2 * .96; lon = math.atan2(a, w3 + 1e-6)            # tipped toward us, so the bands bow
                lat = math.asin(clamp(b2, -1., 1.)) + .018 * math.sin(lon * 5 + b2 * 21 + S[10] * .02) + .010 * math.sin(lon * 11 - b2 * 33)
                band = .5 + .27 * math.sin(lat * 13 + .6) + .17 * math.sin(lat * 29 + 2) + .1 * math.sin(lat * 53)
                lit = max(u * S[4] + v * S[5] + w2 * S[6], 0.); M[j, i] = PRIMARY
                T[j, i] = clamp(.02 + lit ** .75 * (.45 + .75 * band), 0., 1.); F[j, i] = lat * 75
                K[j, i] = -1
                if S[14] > 0:
                    q = math.sqrt(u * u + v * v); e = (1 - q) * pr * S[11]; side = (u * S[4] + v * S[5]) / (q * math.sqrt(S[4] * S[4] + S[5] * S[5]) + 1e-9)
                    if side > 0 and e < S[14] * side ** .5: M[j, i] = STARB; T[j, i] = 1.
