"""the camera's pass for faces: soft, wrapped light. World = body space seen from the front: x right, y toward us, z up, mm"""
import sys, pathlib, math; ROOT = pathlib.Path(__file__).resolve().parents[4]; sys.path[:0] = [str(ROOT / 'saga')]
import numpy as np, cv2
from numba import njit, prange
from facesdf import *
import facesdf as FS
@njit(fastmath=True)
def scene(x, y, z, P, bald):
    b = ln(x, y + 10, z - 20) - 170
    X, Y, Z = tohead(x, y, z, P); bb = ell(X, Y, Z - 5, 100., 130., 130.)
    n = neck(x, y, z, P); m = SKIN
    if bb > 12: d = bb
    else: d, m = head(X, Y, Z, P)
    n0 = n
    if n < d + 14:
        if n < d: m = SKIN
        d = smin(d, n, 14.)
    if not bald:
        h = ln(X, Y + 20., Z - 25.) - 165.
        if h < 10: h = hair(X, Y, Z, P)
        if h < d: d = h; m = HAIR
        if z < -100:
            h = cloth(x, y, z, P, n0)
            if h < d: d = h; m = CLOTH
    return d, m
@njit(parallel=True, fastmath=True)
def trace(W, H, C, P, L, amb, bald, sharp):
    """C: eye, forward, right, up, focal. L rows: direction toward it (3), power, wrap, shadow 0..1"""
    M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); X_ = np.zeros((H, W, 3), np.float32); NN = np.zeros((H, W, 3), np.float32); RR = np.zeros((H, W, 3), np.float32); DZ = np.full((H, W), 1e6, np.float32)
    PS = P.copy(); PS[q_seal] = 1.                                                        # the same face with the mouth's opening skinned over
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; px = 1 / (C[12] * W); far = ln(C[0], C[1], C[2]); t = max(far - 330, 1.); hit = False; m = -1
            for _ in range(260):
                d, m = scene(C[0] + dx * t, C[1] + dy * t, C[2] + dz * t, P, bald)
                if d < .25 * px * t: hit = True; break
                t += d * .72
                if t > far + 420: break
            if not hit and t > far + 420: continue
            x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = max(.12, px * t * .7)
            a = scene(x + e, y - e, z - e, P, bald)[0]; b = scene(x - e, y - e, z + e, P, bald)[0]; c = scene(x - e, y + e, z - e, P, bald)[0]; q = scene(x + e, y + e, z + e, P, bald)[0]
            nx, ny, nz = a - b - c + q, -a - b + c + q, -a + b - c + q; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n
            sm = 0.
            if m == SKIN or m == BROW:                                                          # light the head, not every bump of it: the slope is taken over a wide step
                X, Y, Z = tohead(x, y, z, P); sm = P[q_smooth] * (1 - .55 * g(math.hypot(abs(X) - P[q_ipd], (Z - 2.) * 1.2), 17.)); E = 10.
                a = scene(x + E, y - E, z - E, PS, True)[0]; b = scene(x - E, y - E, z + E, PS, True)[0]; c = scene(x - E, y + E, z - E, PS, True)[0]; q = scene(x + E, y + E, z + E, PS, True)[0]
                ax_, ay_, az_ = a - b - c + q, -a - b + c + q, -a + b - c + q; n = ln(ax_, ay_, az_) + 1e-12
                nx = nx * (1 - sm) + ax_ / n * sm; ny = ny * (1 - sm) + ay_ / n * sm; nz = nz * (1 - sm) + az_ / n * sm; n = ln(nx, ny, nz) + 1e-9; nx /= n; ny /= n; nz /= n
            oc = 0.; w = 1.
            for s in (2., 5., 10., 18.): oc += max(s - scene(x + nx * s, y + ny * s, z + nz * s, P, bald)[0], 0.) / s * w; w *= .62
            ao = clamp(1 - .62 * oc * (1 - .5 * sm), .0, 1.); tone = amb * ao * (.7 + .3 * nz)
            for l in range(L.shape[0]):
                lx, ly, lz, pw, wr, sd = L[l, 0], L[l, 1], L[l, 2], L[l, 3], L[l, 4], L[l, 5]; nl = (nx * lx + ny * ly + nz * lz + wr) / (1 + wr)
                if nl <= 0: continue
                sh = 1.
                if sd > 0:
                    s = 1.5
                    for _ in range(60):
                        d = scene(x + nx * .6 + lx * s, y + ny * .6 + ly * s, z + nz * .6 + lz * s, P, bald)[0]; sh = min(sh, .5 + .5 * sharp * d / s)
                        if sh <= 0 or s > 240: break
                        s += clamp(d * .8, 1., 30.)
                    sh = max(sh, 0.); sh = sh * sh * (3 - 2 * sh); sh = 1 - sd * (1 - sh)
                tone += pw * nl * sh * (.45 + .55 * ao)
            M[j, i] = m; T[j, i] = tone; DZ[j, i] = t; NN[j, i, 0] = nx; NN[j, i, 1] = ny; NN[j, i, 2] = nz; X_[j, i, 0], X_[j, i, 1], X_[j, i, 2] = tohead(x, y, z, P); RR[j, i, 0], RR[j, i, 1], RR[j, i, 2], _ = warp(X_[j, i, 0], X_[j, i, 1], X_[j, i, 2], PS)
    return M, T, X_, NN, RR
def camera(az=0, el=0, dist=1100, at=(0, 0, -5), mm=135, roll=0):
    a, e = math.radians(az), math.radians(el); eye = np.array(at, float) + dist * np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)]); f = np.array(at, float) - eye; f /= np.linalg.norm(f)
    r = np.cross([0, 0, 1.], f) * 1.; r /= np.linalg.norm(r); u = np.cross(f, r); u = u if u[2] > 0 else -u; return np.concatenate([eye, f, r, u, [mm / 36.]])
def lamp(az, el, power, wrap=.25, shadow=1.): a, e = math.radians(az), math.radians(el); return [math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e), power, wrap, shadow]
if __name__ == '__main__':
    OUT = ROOT / 'out/alison/face/sculpt'; OUT.mkdir(parents=True, exist_ok=True); W, H = (420, 480) if 'close' not in sys.argv else (700, 760); rows = []
    import time; t0 = time.time()
    for who in ('young', 'older'):
        P = pose(who); r = []
        for az in ((0, 38, 90) if 'close' not in sys.argv else (0, 30)):
            M, T, X, NN, DZ = trace(W * 2, H * 2, camera(az, 0, 1400, (0, 0, -8 if 'close' not in sys.argv else -25), 200 if 'close' not in sys.argv else 330), P, np.array([lamp(-35 + az * .6, 35, .95), lamp(60 + az * .6, 0, .12, .5, 0.)]), .10, True, 9.)
            v = np.clip(T, 0, 1) * np.where(np.isin(M, [LIP]), .8, 1) * np.where(np.isin(M, [LASH, PUPIL, RING, NOSTRIL, BROW]), .35, 1) * np.where(M == IRIS, .55, 1); v[M < 0] = .3; r.append(cv2.resize((v ** .75 * 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_AREA))
        rows.append(np.hstack(r))
    cv2.imwrite(str(OUT / 'wip_grey.png'), np.vstack(rows)); print(time.time() - t0)
