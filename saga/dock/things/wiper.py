"""The right hand that wipes the glass in A9 (bullet/film.py): a real one (saga/hand.py) at the end of the sleeve of a body of crew5. Traced by itself, in its own corner of the picture, and laid into the passes by depth.
    h = hand(tip, u, v, bk, rest)          tip: the place on the glass under her fingertips; u: 0..1 she comes to it; v: 0..1 the wipe; bk: 0..1 she takes it away; rest: where the wrist is before.   -> h['wr'] for pose(handr_w=)
    on(p, h)                               the body's own simple hand off, this one on its wrist
    lay(M, T, F, K, Z, cam, p, glow)       first in sky=. glow: the red mark's light on it: place, power, reach.   RAMPS go to the other ramps"""
import math, numpy as np, hand as HD, crew5 as CR
from numba import njit, prange
from burin import ln, clamp
ROW = 172                                                                               # skin, nail, crease: rows that crew5 leaves free
RAMPS = {ROW: [0, 1, 2, 3, 9], ROW + 1: [0, 0, 1, 8], ROW + 2: [0, 0, 1, 2]}
SIZE = 1.12
PRESSED = HD.shape((9, 1.5, -6, -15), ((5, 9, 5), (6, 10, 5), (6, 10, 5), (7, 12, 6)), (34, 4, 30, 6, 6))
def frame(f, n): s, f, n = HD.frame(f, n); return np.array([s, f, n])
def hand(tip, u, v, bk, rest, back=(.13, .16, 1.23)):
    tip, rest = np.asarray(tip, float), np.asarray(rest, float); a = math.radians(52 - 20 * v); lean = math.radians(13)
    X = frame((math.cos(a) * math.cos(lean), math.sin(lean), math.sin(a) * math.cos(lean)), (0, 1, 0)); X0 = frame((.64, .26, -.72), (-.30, .93, .10)); X2 = frame((.86, .30, -.16), (.05, .75, -.65))
    near = min(max((u - .08) / .92, 0.), 1.); near = near * near * (3 - 2 * near); X = CR.slerp(CR.slerp(X0, X, near), X2, bk) if bk > 0 else CR.slerp(X0, X, near); sh = HD.blend(HD.blend(HD.RELAXED, PRESSED, near), HD.RELAXED, .8 * bk)
    P = HD.pose(f=X[1], n=X[2], shape=sh, scale=SIZE); o = sum(HD.where(P, i, 'pad') for i in range(3)) / 3; wr = (tip - o) * u + rest * (1 - u); wr = wr * (1 - bk) + np.asarray(back, float) * bk + np.array([.03, -.06, .03]) * math.sin(math.pi * bk); return dict(wr=wr, X=X, sh=sh)
def on(p, h):
    w, e = p['j']['wr'], p['j']['er']; p['P'][CR.oHR:CR.oHR + 3] += 60.; p['wiper'] = HD.pose(at=w, f=h['X'][1], n=h['X'][2], shape=h['sh'], scale=SIZE, fore=e - w, forelen=.09); p['short'] = float(np.linalg.norm(h['wr'] - w)); return p
@njit(parallel=True, fastmath=True)
def _lay(M, T, F, K, Z, C, P, L, G, amb, eps, i0, i1, j0, j1, near, row):
    H, W = M.shape
    for j in prange(j0, j1):
        for i in range(i0, i1):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n
            t = near; far = min(float(Z[j, i]), near + 1.2); hit = False; m = 0
            for _ in range(140):
                d, m = HD.hand(C[0] + dx * t, C[1] + dy * t, C[2] + dz * t, P)
                if d < eps * t: hit = True; break
                t += d * .88
                if t > far: break
            if not hit or t > far: continue
            for _ in range(2): t += HD.hand(C[0] + dx * t, C[1] + dy * t, C[2] + dz * t, P)[0] * .8
            x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = max(3e-4, t * eps * 1.2)
            a = HD.hand(x + e, y - e, z - e, P)[0]; b = HD.hand(x - e, y - e, z + e, P)[0]; c = HD.hand(x - e, y + e, z - e, P)[0]; g = HD.hand(x + e, y + e, z + e, P)[0]; nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n
            oc = 0.; w = 1.
            for q in range(1, 5): hh = .004 * q; oc += max(hh - HD.hand(x + nx * hh, y + ny * hh, z + nz * hh, P)[0], 0.) / hh * w; w *= .7
            tone = 0.
            for l in range(L.shape[0]): tone += L[l, 3] * max(nx * L[l, 0] + ny * L[l, 1] + nz * L[l, 2], 0.)
            gx, gy, gz = G[0] - x, G[1] - y, G[2] - z; n = ln(gx, gy, gz) + 1e-9; red = G[3] * max(nx * gx + ny * gy + nz * gz, 0.) / n / (1 + (n / G[4]) ** 2); hot = red > tone * .8; tone = amb + (red if hot else tone)      # the stronger of the two lights gives the colour, as in crew5
            M[j, i] = row + (0 if m == 0 or m == 4 else 1 if m == 1 else 2); T[j, i] = clamp(tone * clamp(1 - .5 * oc, .1, 1.), 0., .97); F[j, i] = HD.hand_phase(x, y, z, nx, ny, nz, m, P); K[j, i] = 13 if hot else -1; Z[j, i] = t
LIGHTS = np.array([[-.42, -.62, .66, .62], [.70, -.40, .58, .30]])
def lay(M, T, F, K, Z, cam, p, glow=(0, 0, 0, 0, 1), lights=LIGHTS, amb=.10):
    P = p['wiper']; H, W = M.shape; c = P[0:3] + P[12] * (P[26] * P[3:6] + P[27] * P[6:9] + P[28] * P[9:12]); r = P[29] * P[12]; v = c - cam.eye; d = v @ cam.f; f = W * cam.mm / 36; x, y, R = W / 2 + f * (v @ cam.r) / d, H / 2 - f * (v @ cam.u) / d, f * r / d * 1.05
    i0, i1, j0, j1 = max(int(x - R), 0), min(int(x + R) + 1, W), max(int(y - R), 0), min(int(y + R) + 1, H)
    if i1 > i0 and j1 > j0: _lay(M, T, F, K, Z, cam.row(), P, np.asarray(lights, float), np.asarray(glow, float), amb, .5 / cam.mm * 36 / W, i0, i1, j0, j1, float(np.linalg.norm(v) - r * 1.1), ROW)
