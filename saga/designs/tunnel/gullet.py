"""1. THE GULLET. A ringed tube; a constriction travels through its rings toward us and the walls breathe."""
from kit import *
N = 192                       # 8 s
SEG, PER = .52, 5             # length of a segment in radii; segments between one constriction and the next
MOVE = 1                      # segments the camera passes in one loop
@njit(**J)
def axis(y, B): return B[0] * y * y + B[2] * math.sin(y * 1.1 + B[4]) * min(y * .2, 1.), B[1] * y * y + B[3] * math.sin(y * .9 + B[5]) * min(y * .2, 1.)
@njit(**J)
def squeeze(y, B):
    L = SEG * PER; d = (y + B[6]) / L; d = (d - math.floor(d + .5)) * L; return math.exp(-(d / .74) ** 2)
@njit(**J)
def wall(y, th, B):
    """radius of the inner wall, and which segment"""
    q = y / SEG + B[7]; f = q - math.floor(q); c = 2 * f - 1; g = squeeze(y, B)
    r = 1.14 - .20 * math.sqrt(max(1 - c * c * .985, 0.))                       # a fold, rounded toward us, a groove between
    return (r * (1 + B[8] * math.sin(y * .7 + B[9])) - .54 * g * clamp((y - .1) / 1.6, 0., 1.)) * (1 + .03 * math.sin(th * 2 + y * .5)), q, g

@njit(parallel=True, fastmath=True)
def trace(H, W, C, B, L):
    M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); K = np.full((H, W), -1, np.int8); Z = np.full((H, W), 1e9, np.float32); P = np.ones((H, W), np.float32)
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W
            dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t = .05; hit = False; last = .05
            for _ in range(260):
                x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; ax, az = axis(y, B); u, v = x - ax, z - az; rr = math.sqrt(u * u + v * v)
                d = wall(y, math.atan2(v, u), B)[0] - rr
                if d < 0: hit = True; break
                last = t
                t += min(d * .42 + .0008 * t, .25)
                if t > 26: break
            if not hit: M[j, i] = 0; T[j, i] = 0; continue
            a0, b0 = last, t
            for _ in range(9):
                t = .5 * (a0 + b0); x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; ax, az = axis(y, B); u, v = x - ax, z - az
                if wall(y, math.atan2(v, u), B)[0] < math.sqrt(u * u + v * v): b0 = t
                else: a0 = t
            e = .002 * (1 + t * .3); x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t
            ax, az = axis(y, B); u, v = x - ax, z - az; rr = math.sqrt(u * u + v * v); th = math.atan2(v, u); r0, q, g = wall(y, th, B)
            r1 = wall(y + e, th, B)[0]; a1, b1 = axis(y + e, B); drdy = (r1 - r0) / e; cu, cv = u / rr, v / rr; dax, daz = (a1 - ax) / e, (b1 - az) / e
            nx, ny, nz = -cu, drdy + cu * dax + cv * daz, -cv; n = ln(nx, ny, nz); nx /= n; ny /= n; nz /= n
            f = q - math.floor(q); seam = abs(f - .075) * SEG
            face = -(nx * dx + ny * dy + nz * dz); side = nx * -.45 + nz * .72 - ny * .52     # light comes from below and behind us
            fog = math.exp(-max(y - 1.2, 0.) * .23)
            cav = clamp((f if f < .5 else 1 - f) / .34, 0., 1.)                       # a groove keeps the light out
            tone = (.04 + (.10 + .95 * max(side, 0.)) * max(face, 0.) ** .8 * 1.6) * (.10 + .90 * cav) * fog * (.8 + .45 * g)
            ripple = math.sin(TAU * f * 6); tone *= 1 + .16 * ripple                       # six lesser rings on every fold
            lx, ly, lz = L[0] - x, L[1] - y, L[2] - z; D = ln(lx, ly, lz); nl = max((nx * lx + ny * ly + nz * lz) / D, 0.)
            co = -(lx * L[5] + ly * L[6] + lz * L[7]) / D; lam = L[3] * (.25 + .75 * nl) * clamp((co - .972) / .02, 0., 1.) / (1 + (D / L[4]) ** 2)
            lam += L[3] * .35 * nl / (1 + (D / (L[4] * .35)) ** 2) ** 2
            for ring in range(2):                                                 # two rows of pores: the small one is what tells the size
                num, at, big = (72., .36, .20) if ring == 0 else (288., .62, .23)
                w = th / TAU * num; w -= math.floor(w) + .5; h = (f - at) * SEG / (TAU * rr / num); q2 = math.sqrt(w * w + h * h * .55)
                if TAU * rr / num / t * C[12] * W > 5 and q2 < big + .07:
                    if q2 < big: tone = 0.; lam *= .8
                    elif h > 0: tone = tone * 1.5 + .12
            tone += lam; M[j, i] = 1; Z[j, i] = t; F[j, i] = q * 32 + .5 * math.sin(th * 3); T[j, i] = tone
            if lam > .30 * tone: K[j, i] = 15; T[j, i] = min(tone, .905 - .06 * math.cos(TAU * f * 6))   # lamplight is cut in lines too
            P[j, i] = 1. + .9 * math.exp(-(y / 1.6) ** 2)
            wd = max((.0005 + .0030 * g + .0072 * max(side, 0.)) * (.55 + .45 * math.sin(th * 2 + math.floor(q) * 0 + y)), 0.)                                                 # the seams: the only blue
            if seam < wd * fog ** .5 + .00022 * t: M[j, i] = 2; T[j, i] = 1.; K[j, i] = -1
    return M, T, F, K, Z, P
RAMP = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 12, 12, 12]]); NR = np.array([2, 4, 2])
def frame(p, W, H):
    cam = Cam((-.42, 0, .40), (.03, 2., -.12), 21, roll=2 * sn(p))
    B = np.array([.030 + .004 * sn(p), -.022 + .003 * sn(p, 1, .3), .05, .04, TAU * p, TAU * p + 1, SEG * PER * (p + .0), MOVE * p, .035, TAU * p], float)
    s = Ship((.06 + .03 * sn(p, 1, .1), 2.0 + .14 * sn(p, 1, .62), -.27 + .025 * sn(p, 2)), (.85 + .10 * sn(p, 1, .2), .60, .12 + .06 * sn(p, 2, .2)), (.36) / 112, roll=.10 * sn(p, 1, .4))
    M, T, F, K, Z, P = trace(H, W, cam.row(), B, np.array([*s.lamp, 1., .8, *s.R[0]]))
    img = cut(M, T, F, K, RAMP, NR, P * 8.5 * W / 1920, .08, LIN)
    shine(img, Z, cam, s, s.R[0], half=7, k=.8, n=7, reach=.5, near=.01)
    s.draw(img, cam, edge=(-.5, .8), key=(-.3, -.2, 1)); lamp(img, *project(cam, s.lamp, W, H)); return img
if __name__ == '__main__': main(frame, 'tunnel_1', N, 22)
