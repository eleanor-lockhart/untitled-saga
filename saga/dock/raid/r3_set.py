"""R3: the lock of the hub, from inside. Two halves of a door slide apart in the wall y = 0; beyond it a dark chamber. We stand a long way back on the -y side."""
from rk import *
jitdir(SAGA / 'burin.py', LAMPS / 'glim.py', __file__)
WALL, RIB, LEAF, FLOOR, DEEP, LIP = range(6)
HALF, TOP3 = 3.55, 2.62                                                                                  # half the width of the opening, its height
@njit(fastmath=True)
def r3_sd(x, y, z, P):
    """P[0]: how far each half has slid"""
    ax = abs(x); d = 1e9; m = WALL; e = .55
    # the wall with its opening: a wide low hole with cut corners
    q = max(ax - HALF, z - TOP3); q = max(q, (ax - HALF + z - TOP3 + e) * .7071)                          # < 0 inside the opening
    d = max(abs(y - .25) - .25, .06 - q); m = WALL                                                       # (its hole is a little wider than the lip: two things must not share a surface)
    t = max(abs(y - .20) - .34, abs(q - .09) - .09)                                                      # a thick lip round it
    if t < d: d = t; m = LIP
    u = ax - 4.35; t = box(u, y + .05, z - 2.5, .16, .22, 3., .03)
    if t < d: d = t; m = RIB
    t = box(x, y - .02, z - 3.18, 9., .20, .10, .03)
    if t < d: d = t; m = RIB
    # the leaves
    v = ax - P[0]; t = max(max(-v, v - HALF - .3), abs(y - .34) - .07); t = max(t, q - .15); w = (v - .16) - .62 * math.floor((v - .16) / .62 + .5); t = min(t, max(box(w, y - .27, z - 1.3, .035, .05, 1.6, .01), max(q, -v + .05))); g = max(abs(v - .06) - .05, abs(y - .30) - .10); t = min(t, max(g, q))
    if t < d: d = t; m = LEAF
    # the chamber behind
    t = min(9.5 - y, 5.4 - ax); t = min(t, 3.4 - z)
    if y > .5 and t < d: d = t; m = DEEP
    if z < d: d = z; m = FLOOR
    return d, m
@njit(fastmath=True)
def r3_ph(x, y, z, m, P):
    if m == FLOOR: return y * 26
    if m == LEAF: return (abs(x) - P[0]) * 60
    if m == LIP: ax = abs(x); return (max(ax - HALF, z - TOP3, (ax - HALF + z - TOP3 + .55) * .7071) + y * .8) * 60      # round the opening, like a moulding
    if m == DEEP: return z * 50 + y * 20
    return z * 60
tracer('r3', 'r3_sd', 'r3_ph', globals())
@njit(parallel=True, fastmath=True, cache=True)
def downlight(M, Z, N, A, O, C, W, H, Q, reach, rim, power, CAPS, L):
    """the white lamps on level ground and on whoever stands there: each a cone that falls forward (toward -y), with the shadows of capsules. Q: places of the lamps. rim: how hard the edge is on whoever stands between them and us"""
    for j in prange(H):
        for i in range(W):
            m = M[j * 2, i * 2]
            if m < 0: continue
            u, v = (i * 2 + .5 - W) / (2 * W), (H - j * 2 - .5) / (2 * W); dx = C[3] * C[12] + C[6] * u + C[9] * v; dy = C[4] * C[12] + C[7] * u + C[10] * v; dz = C[5] * C[12] + C[8] * u + C[11] * v; n = ln(dx, dy, dz); t = Z[j * 2, i * 2] / n; x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; own = O[j, i]; e = 0.; nv = clamp(-(N[j, i, 0] * dx + N[j, i, 1] * dy + N[j, i, 2] * dz) / n, 0., 1.)
            for k in range(Q.shape[0]):
                lx, ly, lz = Q[k, 0] - x, Q[k, 1] - y, Q[k, 2] - z; D = ln(lx, ly, lz) + 1e-9; lx /= D; ly /= D; lz /= D
                if ly < .05: continue                                                                    # it shines forward only
                nl = N[j, i, 0] * lx + N[j, i, 1] * ly + N[j, i, 2] * lz; c = max(nl, 0.); f = c * ss(.05, .5, ly) / (1 + (D / reach) ** 2) * power
                if 0 < own < 100: f += rim * max(lx * dx + ly * dy + lz * dz, 0.) / n * (1 - nv) ** 3 * clamp(1 + nl * 1.6, 0., 1.) / (1 + (D / 6.) ** 2)
                if f < .004: continue
                sh = 1.
                for q in range(CAPS.shape[0]):
                    g = CAPS[q]
                    if g[8] == own: continue
                    d, s1, r1 = pass_by(x, y, z, Q[k, 0], Q[k, 1], Q[k, 2], g[0], g[1], g[2], g[3], g[4], g[5]); w = .03 * s1 + .004; sh = min(sh, ss(-w, w, d - g[6] - (g[7] - g[6]) * r1))
                    if sh <= .001: break
                e += f * sh
            L[j, i, 0] += e * (.45 + .55 * A[j, i])
