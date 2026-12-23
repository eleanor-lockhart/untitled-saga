"""R1: the passage before the lamp room. The wall is y = 0, we stand on its -y side; on OUR side of the passage, which we do not see, is a row of narrow windows, and the white light comes in through them over our shoulders."""
from rk import *
jitdir(SAGA / 'burin.py', LAMPS / 'glim.py', __file__)
WALL, RIB, RAIL, FLOOR, DOOR, PIPE = range(6)
RIBX, BAY = -.62, 1.90                                                                                   # one rib stands here, and one every BAY
DX0, DX1, DTOP = -3.42, -2.42, 2.16                                                                      # the door of the lamp room, at the left edge
@njit(fastmath=True)
def r1_sd(x, y, z, P):
    d = -y; m = WALL
    # the door: a hole in the wall with a room behind it
    q = max(max(DX0 - x, x - DX1), z - DTOP); c = max(max(DX1 - .22 - x, z - DTOP + .22), 0.); e = math.hypot(max(x - (DX1 - .22), 0.), max(z - (DTOP - .22), 0.)) - .22; q = max(q, e)
    if q < 0: d = min(1.5 - y, -q) if y < .0 else min(1.5 - y, -q); m = DOOR
    else:
        if q < .11: d = min(d, max(abs(q - .05) - .05, abs(y + .03) - .05)); m = RIB if d < -y - 1e-4 else m
    u = x - RIBX - BAY * math.floor((x - RIBX) / BAY + .5)
    if x > DX1 + .2:
        t = box(u, y, z - 1.6, .105, .13, 2.2, .02); t = min(t, box(u, y, z - 1.6, .16, .05, 2.2, .01))
        if t < d: d = t; m = RIB
        v = x - .33 - .95 * math.floor((x - .33) / .95 + .5); t = cap(v, y, z, 0., 0., .96, 0., -.115, 1.02, .014, .014)
        if t < d: d = t; m = RAIL
        t = math.hypot(y + .10, z - 2.70) - .062; t = min(t, max(abs(math.hypot(y + .10, z - 2.70) - .07) - .012, abs(v) - .05))
        if t < d: d = t; m = PIPE
        t = box(x, y, z - .09, 9., .035, .09, .01)
        if t < d: d = t; m = RIB
    else:
        t = math.hypot(y + .10, z - 2.70) - .062
        if t < d: d = t; m = PIPE
    t = max(math.hypot(y + .115, z - 1.02) - .024, DX1 + .13 - x); t = min(t, cap(x - DX1 - .15, y, z, 0., 0., .96, 0., -.115, 1.02, .014, .014))      # the rail begins at the frame of the door, and the pipe goes on over it
    if t < d: d = t; m = RAIL
    if z < d: d = z; m = FLOOR
    return d, m
@njit(fastmath=True)
def r1_ph(x, y, z, m, P):
    if m == FLOOR: return y * 60
    if m == DOOR: return z * 92.6
    if m == RIB: return z * 92.6 + .5
    if m == WALL: return z * 92.6
    return x * 120 + z * 200
tracer('r1', 'r1_sd', 'r1_ph', globals())
PITCH, WHALF, WZ0, WZ1, WY = .86, .165, .98, 2.62, -2.70                                                  # the windows: how far apart, half their width, where they begin and end, and where that wall is
@njit(parallel=True, fastmath=True, cache=True)
def bars(M, Z, N, A, O, C, W, H, D, xb, half, power, CAPS, L, big):
    """white light from far off, in direction D (toward it), through the windows that the beam is on (about xb, half to either side): what it does to every surface. A bar across each window at two heights"""
    for j in prange(H):
        for i in range(W):
            m = M[j * 2, i * 2]
            if m < 0: continue
            nl = N[j, i, 0] * D[0] + N[j, i, 1] * D[1] + N[j, i, 2] * D[2]
            if nl <= 0: continue
            u, v = (i * 2 + .5 - W) / (2 * W), (H - j * 2 - .5) / (2 * W); dx = C[3] * C[12] + C[6] * u + C[9] * v; dy = C[4] * C[12] + C[7] * u + C[10] * v; dz = C[5] * C[12] + C[8] * u + C[11] * v; n = ln(dx, dy, dz); t = Z[j * 2, i * 2] / n; x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t
            s = (WY - y) / D[1]; xw, zw = x + D[0] * s, z + D[2] * s; e = .010 + .008 * s; b = clamp((half - abs(xw - xb)) / .10 + .5, 0., 1.)
            if b <= 0: continue
            a = xw / PITCH; a = abs(a - math.floor(a) - .5) * PITCH; r = .10; qx, qz = a - WHALF + r, abs(zw - (WZ0 + WZ1) * .5) - (WZ1 - WZ0) * .5 + r; q = math.hypot(max(qx, 0.), max(qz, 0.)) + min(max(qx, qz), 0.) - r; k = clamp(.5 - q / e, 0., 1.); k *= clamp(.5 + (abs(zw - 1.62) - .022) / e, 0., 1.)
            if k <= 0: continue
            sh = 1.; own = O[j, i]
            for c in range(CAPS.shape[0]):
                g = CAPS[c]
                if g[8] == own: continue
                d, s1, r1 = pass_by(x, y, z, x + D[0] * 4, y + D[1] * 4, z + D[2] * 4, g[0], g[1], g[2], g[3], g[4], g[5]); w = .012 * s1 * 4 + .004; sh = min(sh, ss(-w, w, d - g[6] - (g[7] - g[6]) * r1))
                if sh <= .001: break
            L[j, i, 0] += power * b * k * sh * (.12 + .88 * nl) * (.45 + .55 * A[j, i])
