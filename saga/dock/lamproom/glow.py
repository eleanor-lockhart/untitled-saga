"""glim.shine, copied, with three things more: a light that a lamp itself does not stand in the way of; sun(...), light from one direction, with shadows; and window(...), light that comes through one hole in a wall."""
import math, pathlib
import glim
from glim import *
from glim import J, ss, pass_by, through, louvres
MINE = pathlib.Path(__file__).resolve().parent; glim.CACHE = MINE / 'cache'
jitdir(SAGA / 'burin.py', SHIFT / 'lamps/glim.py', __file__)
def sun(way, power, cls=0, only=ALL, size=.02, wrap=.0, shadows=True, reach=9.): """way: toward it"""; w = np.asarray(way, float) / np.linalg.norm(way); return [*w, power, reach, cls, 0. if shadows else -2., -9, 3, 0., 0., 0., 0., 0., 1., .05, only, size, 1., wrap]
@njit(parallel=True, fastmath=True, cache=True)
def shine(M, Z, N, A, O, C, W, H, LAMPS, CAPS, amb, rimk, L):
    """L: (H, W, 3): what is there anyway, by the yard's light, by theirs. CAPS: ax ay az bx by bz ra rb owner"""
    for j in prange(H):
        for i in range(W):
            L[j, i, 0] = L[j, i, 1] = L[j, i, 2] = 0.; m = M[j * 2, i * 2]
            if m < 0: continue
            u, v = (i * 2 + .5 - W) / (2 * W), (H - j * 2 - .5) / (2 * W); dx = C[3] * C[12] + C[6] * u + C[9] * v; dy = C[4] * C[12] + C[7] * u + C[10] * v; dz = C[5] * C[12] + C[8] * u + C[11] * v
            n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t = Z[j * 2, i * 2]; x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; nx, ny, nz = N[j, i, 0], N[j, i, 1], N[j, i, 2]; ao = A[j, i]; own = O[j, i]
            nv = clamp(-(nx * dx + ny * dy + nz * dz), 0., 1.); L[j, i, 0] = amb * ao * (.72 + .28 * nz)
            for k in range(LAMPS.shape[0]):
                q = LAMPS[k]
                if q[3] <= 0 or (q[16] > -90 and q[16] != own): continue
                far = q[8] > 2.5
                if far: lx, ly, lz = q[0], q[1], q[2]; D = q[4]; at = q[3]
                else: lx, ly, lz = q[0] - x, q[1] - y, q[2] - z; D = ln(lx, ly, lz) + 1e-9; lx /= D; ly /= D; lz /= D; at = q[3] * (1 / (1 + (D / q[4]) ** 2) - .012) if q[8] < 1.5 else q[3]
                if at <= 0: continue
                nl = nx * lx + ny * ly + nz * lz; c = max((nl + q[19]) / (1 + q[19]), 0.); back = max(lx * dx + ly * dy + lz * dz, 0.)
                if own > 0: c += rimk * back * (1 - nv) ** 3 * clamp(1 + nl * 1.6, 0., 1.)
                if c <= .002: continue
                if far: g = 1.
                elif q[8] < .5: up = -(lx * q[12] + ly * q[13] + lz * q[14]); g = through(up / max(math.sqrt(max(1 - up * up, 0.)), .05), q[6]) if q[6] > -1.5 else 1.
                elif q[8] > 1.5:
                    if ly > -.02: continue
                    f = -q[1] / -ly; g = ln(q[0] - lx * f - q[9], q[2] - lz * f - q[11], 0.); g = ss(q[12] + q[13], q[12] - q[13], g) * (1 - .22 * (g / q[12]) ** 2); c = 1. if own <= 0 else c
                else:
                    fw, up = -(lx * q[9] + ly * q[10] + lz * q[11]), -(lx * q[12] + ly * q[13] + lz * q[14]); sd = math.sqrt(max(1 - fw * fw - up * up, 0.)); g = louvres(fw, up, sd, q[15], q[18])
                e = at * c * g - .003
                if e <= 0: continue
                sh = 1.; ex, ey, ez = x + lx * D, y + ly * D, z + lz * D
                for p in range(CAPS.shape[0] if q[6] >= 0 else 0):
                    b = CAPS[p]
                    if b[8] == own or b[8] == q[7] or (b[8] == -5 and q[8] < 1.5): continue
                    d, s, r = pass_by(x, y, z, ex, ey, ez, b[0], b[1], b[2], b[3], b[4], b[5]); w = q[17] * s * (D if far else 1.) + .0035; g2 = d - (b[6] + (b[7] - b[6]) * r)
                    if g2 < w: sh = min(sh, ss(-w, w, g2))
                    if sh <= .001: break
                if 1.5 < q[8] < 2.5 and own <= 0: f = 1 - .85 * min(g, 1.) * min(q[3] * 2, 1.) * (1 - sh); L[j, i, 0] *= f; L[j, i, 1] *= f; L[j, i, 2] *= f; ao = 1.
                L[j, i, int(q[5])] += e * sh * (.45 + .55 * ao)
    return L
@njit(parallel=True, fastmath=True, cache=True)
def pools(X, Y, S, U):
    """round pools of light on a wall, one to a lamp: X, Y places on it; S rows (x, y, how wide, how bright). Where two meet the brighter one wins, nearly"""
    for i in prange(X.shape[0]):
        a = 0.
        for k in range(S.shape[0]):
            r = ((X[i] - S[k, 0]) ** 2 + (Y[i] - S[k, 1]) ** 2) / (S[k, 2] * S[k, 2])
            if r < 9.: v = S[k, 3] * math.exp(-.69 * r ** .80) * (1 - r / 9.); a += v ** 4
        U[i] = a ** .25
    return U
@njit(parallel=True, fastmath=True, cache=True)
def thrown(P, light, CAPS, size, U):
    """how much of a small light at `light` reaches each of the places P past these capsules, 0..1"""
    for i in prange(P.shape[0]):
        sh = 1.
        for p in range(CAPS.shape[0]):
            b = CAPS[p]; d, s, r = pass_by(P[i, 0], P[i, 1], P[i, 2], light[0], light[1], light[2], b[0], b[1], b[2], b[3], b[4], b[5]); w = size * s + .003; g = d - (b[6] + (b[7] - b[6]) * r)
            if g < w: sh = min(sh, ss(-w, w, g))
        U[i] = sh
    return U
