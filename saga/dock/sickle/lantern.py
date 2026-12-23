"""THE lamp (props.handlamp), near enough to see its posts: a layer with a depth, as cast.person gives one; put it into a picture with cast.over(img, Z, L).

    L = lantern.hung(cam, W, H, at, hood=0., lit=1., swing=(0, 0), cold=.2, ss=2)      at: the middle of its glass. It hangs from a hand .235 above. hood: its sleeve, 0 open .. 1 shut. swing: degrees, to the side and away"""
import math, numpy as np, burin
import old; old.use('shift/derelict', 'shift/common')
from numba import njit, prange
from burin import ln, clamp, LIN
from props import handlamp
from wreck import engrave
R_ = np.array([[0, 1, 8, 9, 0], [0, 1, 8, 14, 15], [14, 15, 15, 10, 0]], np.int64); N_ = np.array([4, 5, 4], np.int64)
@njit(parallel=True, fastmath=True, cache=True)
def _see(W, H, C, P, A, hood, lit, cold):
    M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float64); G = np.full((H, W), -1., np.float32); Z = np.full((H, W), 1e9, np.float32); mm = C[12]
    ox, oy, oz = P[0] - C[0], P[1] - C[1], P[2] - C[2]; dep = ox * C[3] + oy * C[4] + oz * C[5]
    if dep < .05: return M, T, F, G, Z
    u = (ox * C[6] + oy * C[7] + oz * C[8]) / dep * mm; v = (ox * C[9] + oy * C[10] + oz * C[11]) / dep * mm; r = .30 / dep * mm * W + 3.; ic, jc = (u + .5) * W, H / 2 - v * W; i0, i1, j0, j1 = int(max(ic - r, 0)), int(min(ic + r, W)), int(max(jc - r, 0)), int(min(jc + r, H)); D = ln(ox, oy, oz); pix = 1. / (mm * W)
    e0, e1, e2 = -(A[0, 0] * ox + A[0, 1] * oy + A[0, 2] * oz), -(A[1, 0] * ox + A[1, 1] * oy + A[1, 2] * oz), -(A[2, 0] * ox + A[2, 1] * oy + A[2, 2] * oz)
    for j in prange(j0, j1):
        for i in range(i0, i1):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * mm + C[6] * sx + C[9] * sy; dy = C[4] * mm + C[7] * sx + C[10] * sy; dz = C[5] * mm + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n
            a, b, c = A[0, 0] * dx + A[0, 1] * dy + A[0, 2] * dz, A[1, 0] * dx + A[1, 1] * dy + A[1, 2] * dz, A[2, 0] * dx + A[2, 1] * dy + A[2, 2] * dz; t = max(D - .30, .02); m = -1
            for _ in range(90):
                d, mk = handlamp(e0 + a * t, e1 + b * t, e2 + c * t, hood)
                if d < .4 * pix * t + 2e-5: m = mk; break
                t += d * .85
                if t > D + .30: break
            if m < 0: continue
            x, y, z = e0 + a * t, e1 + b * t, e2 + c * t; e = max(4e-4, pix * t); f0 = handlamp(x + e, y - e, z - e, hood)[0]; f1 = handlamp(x - e, y - e, z + e, hood)[0]; f2 = handlamp(x - e, y + e, z - e, hood)[0]; f3 = handlamp(x + e, y + e, z + e, hood)[0]
            nx, ny, nz = f0 - f1 - f2 + f3, -f0 - f1 + f2 + f3, -f0 + f1 - f2 + f3; g = ln(nx, ny, nz) + 1e-12; nx /= g; ny /= g; nz /= g; Z[j, i] = t
            if m == 1: M[j, i] = 2; g = abs(nx * a + ny * b + nz * c); T[j, i] = lit * (.30 + .52 * g * g + .30 * math.exp(-(z / .034) ** 2) * g ** 6); F[j, i] = z * 700.; continue
            q = ln(x, y, z) + 1e-9; t1 = lit * max(-(nx * x + ny * y + nz * z) / q, 0.) * 1.7 / (1 + (q / .11) ** 2); t0 = cold * (.35 + .65 * max(.35 * nz - .5 * (nx * a + ny * b + nz * c), 0.)); F[j, i] = (z + .3 * x) * 900.; M[j, i] = 1 if t1 > t0 else 0; T[j, i] = max(t1, t0)
    return M, T, F, G, Z
class Layer: pass
def hung(cam, W, H, at, hood=0., lit=1., swing=(0, 0), cold=.2, ss=2, pitch=5.6):
    a, b = (math.radians(q) for q in swing); A = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]]) @ np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    w, h = W * ss, H * ss; M, T, F, G, Z = _see(w, h, cam.row(), np.array(at, float), A, float(hood), float(lit), float(cold)); L = Layer(); L.img = engrave(M, T, F, G, np.full(M.shape, -1, np.int8), R_, N_, np.ones(3, np.int64), pitch * ss * W / 1280, .08, LIN); L.M, L.Z, L.ss = M, Z, ss; return L
