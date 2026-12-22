"""The prairie planet, solved by ray direction: grass to both poles, one braided river, flat-topped storms, a terminator.
Lengths here are planet radii. The visible cap is mapped flat as (u, v): u to the right of the yard, v away from it.

    prairie(M, T, F, K, Z, C, Q)   fills every pixel the tracer left empty
"""
import math
import numpy as np
from numba import njit, prange
from burin import clamp, h2, vn, ln
SPACE, STAR, PLAIN, RIVER, WOOD, CLOUD, SIDE, AIR, TOWN = range(9)
RAMP = {SPACE: [0, 0], STAR: [9, 9], PLAIN: [0, 1, 2, 14], RIVER: [0, 1, 8, 10], WOOD: [0, 1, 2], CLOUD: [0, 1, 8, 9, 10], SIDE: [0, 1, 8, 9], AIR: [0, 1, 2, 14, 10], TOWN: [14, 14]}
OWN = [STAR, TOWN, SPACE]
TILT, ANG = 26., 56.                      # the planet's centre leans this far away from straight down; its angular radius
SUNP = np.array([-.90, .06, .30]); SUNP /= np.linalg.norm(SUNP)      # the sun as the ground sees it: right, away, up
#                  u     v     size  turn  stretch
STORMS = np.array([(-.10, .285, .034, .3, 1.7), (.135, .20, .026, .5, 1.6), (-.27, .13, .030, .2, 1.8), (.30, .33, .040, .4, 1.6), (.02, .40, .030, .3, 2.0), (-.36, .30, .026, .3, 1.7), (.05, .055, .016, .4, 1.5), (-.17, -.06, .030, .3, 1.7), (.24, .02, .022, .4, 1.6)])
BROOKS = np.array([(.02, 1, .5, .26), (.09, -1, .55, .24), (.17, 1, .7, .24), (.23, -1, .6, .30), (.31, 1, .5, .30), (.38, -1, .3, .28), (-.05, -1, .4, .30), (-.12, 1, .5, .26), (.27, -1, -.2, .22), (.12, 1, -.1, .2), (-.01, -1, -.15, .26), (.35, 1, .1, .24), (.13, -1, .1, .3), (-.20, -1, .5, .3)], np.float64)      # where it joins, which bank, slope, length
HIGH = .021
def centre(tilt=TILT):
    a = math.radians(tilt); return np.array([0., math.sin(a), -math.cos(a)])
@njit(fastmath=True)
def fbm(x, y): return .55 * vn(x, y) + .29 * vn(x * 2.1 + 7, y * 2.1 + 3) + .16 * vn(x * 4.3 + 1, y * 4.3 + 9)
@njit(fastmath=True)
def sm(a, b, x): x = clamp((x - a) / (b - a), 0., 1.); return x * x * (3 - 2 * x)
@njit(fastmath=True)
def anvil(u, v, h):
    """inside < 0 at height h (0 ground, 1 top). second: how far out, 0 centre to 1 rim. third, fourth: outward direction"""
    best = 9.; r1 = 0.; ox = 0.; oy = 0.
    for k in range(STORMS.shape[0]):
        su, sv, r, tr, st = STORMS[k]; r *= .84; a, b = u - su, v - sv
        if a * a + b * b > r * r * 6: continue
        c, s = math.cos(tr), math.sin(tr); p, q = (a * c + b * s), (-a * s + b * c); p += r * .35 * h * h                 # the top is blown downwind
        an = math.atan2(q, p); rag = 1 + .10 * math.sin(an * 3 + k) + .06 * math.sin(an * 7 + 2 * k) + .05 * math.sin(an * 13 + k)
        w = r * rag * (1. if h > .8 else .50 + .22 * h + .10 * math.sin(an * 9 + h * 9))
        d = math.hypot(p / st, q) / w
        if d < best: best = d; r1 = d; n = math.hypot(a, b) + 1e-9; ox, oy = a / n, b / n
    return best - 1, r1, ox, oy
@njit(fastmath=True)
def river(v): return .045 + .085 * math.sin(v * 9.5 + .9) + .026 * math.sin(v * 27 + 2) + .008 * math.sin(v * 71)
@njit(parallel=True, fastmath=True)
def prairie(M, T, F, K, Z, C, Q):
    """Q: centre direction x y z, sin of the angular radius, sun on the ground (u, v, up), map offset u v, px per radian"""
    H, W = M.shape; D = 1 / Q[3]; cx, cy, cz = Q[0], Q[1], Q[2]; su, sv, sn = Q[4], Q[5], Q[6]
    # ground axes: n0 toward us, e1 right, e2 away
    nx, ny, nz = -cx, -cy, -cz; e2y, e2z = nz, -ny; q = math.hypot(e2y, e2z); e2y /= q; e2z /= q
    for j in prange(H):
        for i in range(W):
            if M[j, i] >= 0: continue
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W
            dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n
            M[j, i] = SPACE; T[j, i] = 0.; F[j, i] = 0.; K[j, i] = -1
            b = (dx * cx + dy * cy + dz * cz) * D; per2 = D * D - b * b
            # clouds first: shells from the top down
            hit = False
            if b > 0:
                for s in range(17):
                    h = 1 - s / 16.; R = 1 + HIGH * h
                    if per2 > R * R: continue
                    t = b - math.sqrt(R * R - per2); px, py, pz = dx * t - cx * D, dy * t - cy * D, dz * t - cz * D
                    u = px / R + Q[7]; v = (py * e2y + pz * e2z) / R + Q[8]
                    ins, r1, ox, oy = anvil(u, v, h)
                    if ins < 0:
                        lit = max((px * su + (py * e2y + pz * e2z) * sv + (px * nx + py * ny + pz * nz) * sn), 0.)
                        day = sm(-.02, .30, lit)
                        if s == 0:
                            M[j, i] = CLOUD; T[j, i] = day * (.93 + .16 * (ox * su + oy * sv) * r1 - .22 * sm(.55, .8, fbm(u * 30 + v * 12, v * 90 - u * 20))); F[j, i] = (v * .9 - u * .3) * 900 + 5 * fbm(u * 30, v * 30)
                        else:
                            M[j, i] = SIDE; T[j, i] = day * clamp(.40 + .75 * (ox * su + oy * sv), .05, .9) * (.45 + .55 * h); F[j, i] = math.atan2(ox, oy) * 26
                        hit = True; break
            if hit: continue
            if b > 0 and per2 < 1:
                t = b - math.sqrt(1 - per2); px, py, pz = dx * t - cx * D, dy * t - cy * D, dz * t - cz * D
                a = py * e2y + pz * e2z; up = px * nx + py * ny + pz * nz; u, v = px + Q[7], a + Q[8]
                lit = px * su + a * sv + up * sn; day = sm(-.02, .25, lit + .03 * (fbm(u * 8, v * 8) - .5))
                # the shadow of a storm: look from here toward the sun, at three heights
                low = max(lit, .16); sh = 1.
                for q3 in range(5):
                    h = 1 - .22 * q3; k3 = HIGH * h / low
                    if anvil(u + su * k3, v + sv * k3, h)[0] < 0: sh = .0; break
                # wind in the grass
                wa = v * .94 - u * .34 + .060 * (fbm(u * 5 + 3, v * 5) - .5) + .014 * (fbm(u * 17, v * 17) - .5); al = u * .94 + v * .34
                gust = sm(.42, .66, fbm(al * 15 + 5, wa * 22)); land = fbm(u * 5.5 + 20, v * 5.5 + 4); ph = wa * 900 + 3 * fbm(al * 40, wa * 60)
                stroke = vn(al * 95, math.floor(ph) * 7.7)                                                  # each line is grass, so it breaks
                tone = .945 - .085 * gust + .34 * (land - .5) - .08 * sm(.55, .8, stroke)
                # the quilt: square miles, some of them ploughed
                g = 260.; r = .10; gu, gv = (u * math.cos(r) + v * math.sin(r)) * g, (-u * math.sin(r) + v * math.cos(r)) * g; ci, cj = math.floor(gu), math.floor(gv)
                farm = fbm(ci / g * 8 + 40, cj / g * 8 + 11) + .10 * h2(ci, cj)
                if farm > .62:
                    if h2(math.floor(gu / 2), math.floor(gv / 2)) > .55: ci, cj = math.floor(gu / 2) * 2 + 1000, math.floor(gv / 2) * 2                     # some farms are bigger
                    e = h2(ci + 3, cj + 8); tone = .5 * tone + .455 + .17 * (e - .5) - (.17 if e < .13 else 0.)
                    if min(gu - math.floor(gu), gv - math.floor(gv)) < .06: tone -= .08
                m = PLAIN
                rv = river(v); sl = (river(v + .002) - rv) / .002; o = (u - rv) / math.sqrt(1 + sl * sl); belt = .0050 + .0042 * vn(v * 40, 3.)
                for k in range(BROOKS.shape[0]):                                                    # wooded creeks coming down to it
                    v0, side, lean, long = BROOKS[k]; e = (u - river(v0)) * side
                    if 0 < e < long:
                        c = v0 + lean * e + .013 * math.sin(e * 46 + k) + .004 * math.sin(e * 170 + k * 2)
                        if abs(v - c) < (.0024 * (1 - e / long) + .0004) * (.6 + .9 * vn(u * 300, v * 300)): m = WOOD; tone = .40; ph = u * 1200
                if abs(o) < belt * 1.9:
                    w = belt * (.85 + .75 * vn(v * 160, o * 160) + .3 * vn(v * 480, o * 480))
                    if abs(o) < w: m = WOOD; tone = .40; ph = o * 1500
                    for s in range(5):
                        c = belt * .66 * math.sin(v * (61 + s * 27) + s * 2.2) * (.55 + .45 * math.sin(v * 17 + s))
                        if abs(o - c) < (.00125 if s == 0 else .00060): m = RIVER; tone = 1.15; ph = v * 900
                for q3 in range(2):
                    uu, vv = (u, v) if q3 == 0 else (u + su * .0085, v + sv * .0085)
                    if fbm(uu * 165 + 9, vv * 210) + .85 * (fbm(uu * 6 + 60, vv * 11 + 2) - .5) > .855 and sh > 0:
                        if q3 == 0: m = CLOUD; tone = 1.05; sh = 1.; ph = v * 900; break
                        if m != CLOUD: sh = 0.
                T[j, i] = clamp(tone * day * (1. if sh > 0 else .40), 0., 1.); M[j, i] = m; F[j, i] = ph
                if day < .04 and m == PLAIN and -(dx * px + dy * py + dz * pz) > .3:
                    g = 90.; ci, cj = math.floor(u * g), math.floor(v * g)
                    if h2(ci, cj) > .80 and math.hypot(u * g - ci - .2 - .6 * h2(ci + 1, cj), v * g - cj - .2 - .6 * h2(ci, cj + 1)) < .07: M[j, i] = TOWN; T[j, i] = 1.
                continue
            # air
            if b > 0:
                q = math.sqrt(per2) - 1
                if q < .010:
                    t = b; px, py, pz = dx * t - cx * D, dy * t - cy * D, dz * t - cz * D; a = py * e2y + pz * e2z; lit = px * su + a * sv + (px * nx + py * ny + pz * nz) * sn
                    v = sm(-.12, .35, lit) * math.exp(-q / .0030)
                    if v > .06: M[j, i] = AIR; T[j, i] = v; F[j, i] = q * 1400
                    if q < .0019 * sm(-.02, .32, lit) and lit > .06: M[j, i] = CLOUD; T[j, i] = 1.
            if M[j, i] == SPACE:
                az = math.atan2(dx, dy); el = math.asin(clamp(dz, -1., 1.)); g = 26.; gi, gj = math.floor(az * g), math.floor(el * g)
                if h2(gi, gj) > .82:
                    ex = (gi + .2 + .6 * h2(gi + 7, gj)) / g; ey = (gj + .2 + .6 * h2(gi, gj + 9)) / g; big = h2(gi + 3, gj + 5)
                    if math.hypot((az - ex) * math.cos(el), el - ey) * Q[9] < (.9 + 1.7 * big ** 5) * W / 1920: M[j, i] = STAR; T[j, i] = 1.
def swing(C, az):
    """the yard turns as it goes round: az swings the planet about the yard's upright, so a camera that looks aside still has its limb in front"""
    c, s = math.cos(math.radians(az)), math.sin(math.radians(az)); Q = C.copy()
    for k in (3, 6, 9): Q[k], Q[k + 1] = C[k] * c - C[k + 1] * s, C[k] * s + C[k + 1] * c
    return Q
def params(cam, W, du=0., dv=0., tilt=TILT): return np.array([*centre(tilt), math.sin(math.radians(ANG)), *SUNP, du, dv, W * cam.mm / 36.])
