"""3. THE DROP-OFF. A ruled sheet overhead, a wall that goes down into nothing, and something very far below."""
from kit import *
N = 192
COL, RIN = 1.25, .17          # spacing of the great columns of the wall, height of one of their rings
TOP = 1.55
@njit(**J)
def wall(x, y, z, B):
    """distance to the wall: ringed columns side by side"""
    k = (y + B[0]) / COL; u = (k - math.floor(k) - .5) * COL; f = z / RIN; f -= math.floor(f); c = 2 * f - 1
    r = .66 + .030 * math.sqrt(max(1 - c * c, 0.)) + .035 * math.sin(z * 1.7 + B[1]) + .05 * math.sin(z * .55 - 1.)
    return math.sqrt((x + 2.25) ** 2 + u * u) - r
@njit(**J)
def beast(x, y, z, B):
    """distance to a ringed length of something, bent on a circle far too large to see; and where along it"""
    px, py, pz = x - B[2], y - B[3], z - B[4]; a = math.atan2(py, px); q = math.sqrt(px * px + py * py) - B[5] - .8 * math.sin(a * 75 + .4 + .3 * math.sin(B[1])); w = pz - .6 * math.sin(a * 60 + 1. - .3 * math.cos(B[1]))
    s = a * B[6] + B[7]; f = s - math.floor(s); c = 2 * f - 1
    return math.sqrt(q * q + w * w) - (B[8] * (.86 + .14 * math.sqrt(max(1 - c * c, 0.)))), s, math.atan2(w, q)

@njit(parallel=True, fastmath=True)
def trace(H, W, C, B, L):
    M = np.zeros((H, W), np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); K = np.full((H, W), -1, np.int8); Z = np.full((H, W), 1e9, np.float32); P = np.ones((H, W), np.float32)
    ph = B[1]
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W
            dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; ts = 1e9
            if dz > 1e-4: ts = (TOP - C[2]) / dz
            t = 0.; hit = False
            if dx < -.02:
                t = max((-1.40 - C[0]) / dx, 0.)
                for _ in range(200):
                    d = wall(C[0] + dx * t, C[1] + dy * t, C[2] + dz * t, B)
                    if d < .0004 * t: hit = True; break
                    t += d * .8
                    if t > 40 or t > ts: break
            tb = 1e9; tw = t if hit else 1e9
            if dz < -.05:
                tb = (B[4] + B[8] * 1.5 - C[2]) / dz; te = min((B[4] - B[8] * 1.6 - C[2]) / dz, min(tw, 48.)); found = False
                while tb < te:
                    d = beast(C[0] + dx * tb, C[1] + dy * tb, C[2] + dz * tb, B)[0]
                    if d < .001 * tb: found = True; break
                    tb += d * .7
                if not found: tb = 1e9
            if hit and t < ts and t < tb:
                x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = .001 * (1 + t)
                nx, ny, nz = wall(x + e, y, z, B) - wall(x - e, y, z, B), wall(x, y + e, z, B) - wall(x, y - e, z, B), wall(x, y, z + e, B) - wall(x, y, z - e, B); n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n
                k = (y + B[0]) / COL; u = abs(k - math.floor(k) - .5) * 2; f = z / RIN; f -= math.floor(f)
                sky = max(.35 * nx + .75 * nz + .25 * ny + .35, 0.); deep = math.exp(-(TOP - z) / 1.25); far = math.exp(-max(y - 2, 0.) * .11)
                tone = (1.35 * sky + .12) * deep * far * (1 - .8 * u ** 6) * (.55 + .45 * clamp(min(f, 1 - f) * 7, 0., 1.))
                lx, ly, lz = L[0] - x, L[1] - y, L[2] - z; D = ln(lx, ly, lz); nl = max((nx * lx + ny * ly + nz * lz) / D, 0.); co = -(lx * L[5] + ly * L[6] + lz * L[7]) / D
                lam = L[3] * (.3 + .7 * nl) * clamp((co - L[8]) / L[9], 0., 1.) * (.45 + .55 * clamp(min(f, 1 - f) * 7, 0., 1.)) / (1 + (D / L[4]) ** 2)
                M[j, i] = 1; T[j, i] = tone + lam; F[j, i] = z / RIN * 8 + .25 * math.sin(k * TAU); Z[j, i] = t
                if lam > .3 * (tone + lam): K[j, i] = 15; T[j, i] = min(T[j, i], .93)
                continue
            if ts < 1e8:
                x, y = C[0] + dx * ts, C[1] + dy * ts; q = y + B[0]
                # slow swells: each a whole number of cycles in the loop, all going away from us but one
                a = math.sin(.22 * x + 1.5 * y + ph) + .7 * math.sin(-.30 * x + 2.3 * y + 2 * ph + 1.) + .45 * math.sin(.9 * x + 1.1 * y + ph + 2.) + .35 * math.sin(1.6 * x - .7 * y - ph)
                near = math.exp(-((x - 2.2) ** 2 * .022 + (y - 4.) ** 2 * .0045)); M[j, i] = 2; Z[j, i] = ts
                T[j, i] = clamp(near * (.68 + .19 * a) + .03, 0., .999); F[j, i] = q / COL * 64 + 11. * a; P[j, i] = 1.15
                continue
            if tb < 1e8:
                t = tb
                x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = .01; d, s, th = beast(x, y, z, B)
                nx, ny, nz = beast(x + e, y, z, B)[0] - d, beast(x, y + e, z, B)[0] - d, beast(x, y, z + e, B)[0] - d; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n
                fade = clamp((x - B[9]) / (B[10] - B[9]), 0., 1.); fade = fade * fade * (3 - 2 * fade) * .92; f = s - math.floor(s)
                M[j, i] = 3; T[j, i] = clamp((.15 + .85 * max(.75 * nz - .45 * nx - .25 * ny, 0.)) * fade * (.1 + .9 * clamp(min(f, 1 - f) * 6, 0., 1.)), 0., .99); F[j, i] = s * 16; Z[j, i] = t; P[j, i] = .85
    return M, T, F, K, Z, P
RAMP = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 1, 2, 11], [0, 1, 2, 2]]); NR = np.array([2, 4, 4, 3])
def frame(p, W, H):
    cam = Cam((.0, 0, 0), (.10, 4, -.85), 20, roll=-3 + .8 * sn(p))
    B = np.array([COL * p, TAU * p, -91.5, 303., -13., 300., 300., p, 2.6, -.6, 8.], float)
    s = Ship((-.92 + .02 * sn(p), 2.3 + .05 * sn(p, 1, .2), -.55 + .03 * sn(p, 1, .4)), (.60 + .08 * sn(p, 1, .1), .80, .02 + .05 * sn(p, 1, .6)), .37 / 112, roll=.12 * sn(p, 1, .3)); aim = np.array([-1. + .10 * sn(p, 1, .15), 1., .12 + .16 * sn(p, 1, .35)]); aim /= np.linalg.norm(aim)
    M, T, F, K, Z, P = trace(H, W, cam.row(), B, np.array([*s.lamp, 2.2, .9, *aim, .955, .03]))
    img = cut(M, T, F, K, RAMP, NR, P * 8.5 * W / 1920, .08, LIN)
    shine(img, Z, cam, s, aim, half=12, k=.55, n=9, reach=.8, near=.012)
    s.draw(img, cam, edge=(.3, .8), key=(.3, -.2, 1), ew=1.8, halo=2.5, fill=(.8, -.6, 0), dim=2); lamp(img, *project(cam, s.lamp, W, H)); return img
if __name__ == '__main__': main(frame, 'tunnel_3', N, 136)
