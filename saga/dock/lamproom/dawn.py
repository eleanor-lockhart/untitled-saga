"""The great window at dawn (K7): the frame of W1 and K3 (shift/window/film.py), nothing in it turns any more, and the edge of the planet gets light.

    sky(w, h, t...)  tone, line, material of everything outside: space, the band of the dawn along the limb, the planet with broken strokes of light on its cloud
    room(...)        the dark platform and the thick wall with one hole in it, copied, with the light coming in level and the shadow of whoever floats there"""
import math, pathlib
import numpy as np, cv2
import old; old.use('!shift/common', 'shift/lamps')
import glim
MINE = pathlib.Path(__file__).resolve().parent; glim.CACHE = MINE / 'cache'
from glim import *
from burin import vn, h2, Cam, LIN
jitdir(SAGA / 'burin.py', __file__)
WIN = (-.45, 1.66, 4.65, 1.58, .75); DEEP = .30
LIMB = (1.02, -2.42, 2.25)                                                                               # the planet's edge: a circle, in heights of the picture from its middle
SUNX = .50
SKYM, PLANET, CLOUD = 0, 1, 2
WALLW, REVEAL, FLOORW, LIP = 3, 4, 5, 6
@njit(parallel=True, fastmath=True, cache=True)
def sky(W, H, bright, thick, haze, sunx):
    """bright 0..1: how much of the dawn is there; thick: of its band, in heights; haze: how far the violet climbs"""
    I = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); M = np.zeros((H, W), np.int16); cx, cy, r = LIMB; sy = cy + math.sqrt(r * r - (sunx - cx) ** 2)
    q0 = np.array([0., .30, .52, .74, 1.10, 1.9, 3.2, 5.2, 9.]); i0 = np.array([5.95, 5.1, 4.5, 3.9, 3.0, 2.1, 1.35, .75, .25])
    for j in prange(H):
        for i in range(W):
            x, y = (i + .5 - W / 2) / H, (H / 2 - j - .5) / H; d = math.hypot(x - cx, y - cy); h = d - r; s = math.hypot(x - sunx, y - sy); al = math.atan2(x - cx, y - cy) * r
            if h > 0:
                near = math.exp(-(s / .85) ** 2); th = thick * (.42 + .58 * near); w = h + (.004 + .10 * h) * (vn(al * 2.2 + 3, h * 16) - .5); q = w / (th * (1 + haze * ss(.6, 2.4, w / th))); k = 7
                for a in range(8):
                    if q < q0[a + 1]: k = a; break
                u = min((q - q0[k]) / (q0[k + 1] - q0[k]), 1.); v = i0[k] * (1 - u) + i0[k + 1] * u; dark = 1.55 * math.exp(-h / .030) + .85 * math.exp(-h / .22); I[j, i] = dark * (1 - bright) + v * bright * (.86 + .14 * near); F[j, i] = h * 230 + .3 * math.sin(al * 9)
            else:
                e = -h; near = math.exp(-((x - sunx) / .62) ** 2); M[j, i] = PLANET; F[j, i] = h * 200 + .8 * vn(al * 3, h * 9)
                v = bright * (3.2 * math.exp(-e / .006) + (.9 + .5 * near) * math.exp(-e / .10)) + (1 - bright) * 1.1 * math.exp(-e / .02) + .10
                # light on the cloud: broken strokes along the limb, thicker toward where the sun will be
                p = e / (.018 + .22 * e); row = math.floor(p * 9.); fr = p * 9. - row; a0 = al * (9. - .5 * row) + 17.3 * h2(row, 3.); g = vn(a0, row * 7.7) * .75 + .25 * vn(a0 * 3.1, row * 3.3); reach = bright * math.exp(-e / .30) * (.25 + .75 * near)
                if abs(fr - .5) < .40 * clamp((g - 1 + .62 * reach) / .16, 0., 1.) and e > .006: M[j, i] = CLOUD; v = (1.1 + 2.2 * near) * (1 - .9 * ss(0., .40, e)) * bright + .9
                I[j, i] = v
    return I, F, M
@njit(fastmath=True, cache=True)
def rrect(x, z, hw, hh, r): a, b = abs(x) - hw + r, abs(z) - hh + r; return math.hypot(max(a, 0.), max(b, 0.)) + min(max(a, b), 0.) - r
@njit(parallel=True, fastmath=True, cache=True)
def room(W, H, C, S, B, sun, glow):
    """-> material (-1: outside), tone, line, distance. S: where the light comes from; B: capsules (ax ay az bx by bz ra rb), for their shadow on the floor"""
    M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); Z = np.full((H, W), 1e9, np.float32); wx, wz, hw, hh, r = WIN; n = ln(S[1], -S[0], 0.); ax, ay = S[1] / n, -S[0] / n; bx, by, bz = -ay * S[2], ax * S[2], ay * S[0] - ax * S[1]
    if bz < 0: bx = -bx; by = -by; bz = -bz
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n
            t = -C[1] / dy if dy > 1e-6 else 1e9; tf = -C[2] / dz if dz < -1e-6 else 1e9
            if tf < t:
                x, y = C[0] + dx * tf, C[1] + dy * tf; M[j, i] = FLOORW; Z[j, i] = tf; F[j, i] = y * 30; g = 0.; t2 = -y / dy if dy > 1e-6 else 1e9; X, Zz = x + dx * t2, -dz * t2; q = rrect(X - wx, Zz - wz, hw, hh, r); g = clamp(-q / 2.2, 0., 1.) * math.exp(-t2 / 5.) if t2 < 1e8 else 0.
                s = -y / S[1]; q = rrect(x + S[0] * s - wx, S[2] * s - wz, hw, hh, r); lit = clamp(.5 - q / (.02 + .05 * s), 0., 1.); sh = 1.; u, v = x * ax + y * ay, x * bx + y * by
                for k in range(B.shape[0]):
                    a0, a1, c0, c1 = B[k, 0] * ax + B[k, 1] * ay, B[k, 0] * bx + B[k, 1] * by + B[k, 2] * bz, B[k, 3] * ax + B[k, 4] * ay, B[k, 3] * bx + B[k, 4] * by + B[k, 5] * bz; ux, uy = c0 - a0, c1 - a1; h = clamp(((u - a0) * ux + (v - a1) * uy) / (ux * ux + uy * uy + 1e-9), 0., 1.); D = (B[k, 0] + (B[k, 3] - B[k, 0]) * h - x) * S[0] + (B[k, 1] + (B[k, 4] - B[k, 1]) * h - y) * S[1]
                    if D < 0: continue
                    d = math.hypot(u - a0 - ux * h, v - a1 - uy * h) - B[k, 6] - (B[k, 7] - B[k, 6]) * h; sh = min(sh, clamp(.5 + d / (.02 + .045 * D), 0., 1.))
                T[j, i] = .05 + glow * .22 * g + sun * .40 * lit * sh * math.exp(y / 3.6); continue
            if t > 1e8: M[j, i] = WALLW; T[j, i] = .05; Z[j, i] = 30.; continue
            x, z = C[0] + dx * t, C[2] + dz * t; q = rrect(x - wx, z - wz, hw, hh, r)
            if q >= 0:
                M[j, i] = WALLW; Z[j, i] = t; F[j, i] = q * 30; T[j, i] = .16 * math.exp(-q / .8) + .05
                if q < .06: M[j, i] = LIP; T[j, i] = .20 + .25 * glow; F[j, i] = q * 90
                continue
            for _ in range(60):
                if t * dy + C[1] > DEEP: break
                q = rrect(C[0] + dx * t - wx, C[2] + dz * t - wz, hw, hh, r)
                if q > -.0015:
                    x, z = C[0] + dx * t, C[2] + dz * t; e = .002; gx = rrect(x + e - wx, z - wz, hw, hh, r) - rrect(x - e - wx, z - wz, hw, hh, r); g = -gx / .004; y = (C[1] + dy * t) / DEEP; M[j, i] = REVEAL; Z[j, i] = t; F[j, i] = (C[1] + dy * t) * 60; T[j, i] = .08 + sun * max(g, .25) * .95 * y * y + glow * .26 * (.3 + .7 * y); break
                t += max(-q, .002) * .98
    return M, T, F, Z
STAND_AT = np.array([0., -.535, 0.]); HEAD1 = 146.
def cam1(u):
    """W1's camera at the end of its slow push (u = 1), or before it"""
    a = math.radians(HEAD1); f, r = np.array([math.cos(a), math.sin(a), 0]), np.array([math.sin(a), -math.cos(a), 0]); D = 5.55 - .90 * u; e = STAND_AT - f * D - r * (-.212 * D) + (0, 0, 1.12); return Cam(e, e + f + (0, 0, .012), 33)
RAMPS = {SKYM: [0, 1, 2, 3, 13, 14, 15], PLANET: [0, 1, 2, 13, 14], CLOUD: [0, 1, 2, 13, 14], WALLW: [0, 0, 1, 1], REVEAL: [0, 1, 2, 3, 13, 14], FLOORW: [0, 0, 1, 2, 13, 14], LIP: [0, 1, 2, 3]}
SR = np.zeros((8, 8), np.int64); SN = np.full(8, 2, np.int64)
for k_, r_ in RAMPS.items(): SR[k_, :len(r_)] = r_; SN[k_] = len(r_)
def stars():
    """where each star is (heights from the middle), how big"""
    g = np.random.default_rng(11); n = 150; x, y = g.uniform(-.55, .92, n), g.uniform(-.40, .52, n); cx, cy, r = LIMB; h = np.hypot(x - cx, y - cy) - r; k = h > .05; x, y, h = x[k], y[k], h[k]; b = g.random(len(x)) ** 4.5; return np.vstack([[-.055, .300, 3.4, .74], [.62, .345, 2.7, .55], [.055, .095, 2.4, .40], [.71, .155, 2.4, .32], [-.26, .425, 2.3, .8], np.column_stack([x, y, .8 + 1.7 * b, h])])
def dot(img, ok, x, y, r, reg, a=1.):
    h, w = ok.shape; R = int(r + 2); i0, j0 = int(x), int(y)
    if not (R < i0 < w - R and R < j0 < h - R): return
    jj, ii = np.mgrid[j0 - R:j0 + R + 1, i0 - R:i0 + R + 1]; q = np.clip(r - np.hypot(ii + .5 - x, jj + .5 - y) + .5, 0, 1) * ok[j0 - R:j0 + R + 1, i0 - R:i0 + R + 1] * a; img[jj, ii] = img[jj, ii] * (1 - q[..., None]) + LIN[reg] * q[..., None]
def cut(M, T, F, H):
    """engrave a page at twice the size"""
    n = SN[np.maximum(M, 0)]; return burin.engrave(M.astype(np.int64), np.clip(T, 0, .9999).astype(np.float32), F, np.full(M.shape, -1, np.int8), SR, SN, np.ones(8, np.int64), 6.5 * H / 1080 * 2, .08, LIN)
