"""One ringed way, seen from inside, at any depth. A ring is a plate with a hole in it, cut from blocks: a face turned to us and an inner
edge turned to the middle. Every ring is met exactly (a ray and a plane), so there is nothing to march and the far ones cost what the near ones do.
Camera: x right, y away, z up; the radius of the way is 1. A ring's place is counted in rings; its colour, wear, fit and the cut of its
blocks all follow from one number, the depth d (0 pale, .5 violet, 1 red)."""
import sys, os, math, pathlib
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[3]
os.environ.setdefault('NUMBA_NUM_THREADS', '10')
sys.path.insert(0, str(ROOT / 'saga'))
import numpy as np, cv2
from numba import njit, prange
import burin
from burin import Cam, ln, clamp, h2, vn, LIN, J
TAU = 2 * math.pi
S, TH, N = .25, .115, 180       # rings stand S apart and are TH thick (radii); blocks in a ring
RIN = .88                       # nothing of a ring comes nearer the middle than this
NL = 6
FRONT = np.array([[0, 1, 2, 8, 9, 10], [0, 1, 2, 3, 9, 9], [0, 1, 2, 3, 3, 3], [0, 1, 2, 3, 13, 13], [0, 1, 1, 2, 3, 13], [0, 1, 1, 2, 3, 13], [0, 1, 1, 2, 3, 13]])
INNER = np.array([[0, 1, 1, 2, 3, 8], [0, 0, 1, 2, 3, 3], [0, 0, 1, 2, 3, 13], [0, 1, 1, 2, 13, 13], [0, 1, 13, 13, 13, 14], [0, 1, 13, 13, 13, 14], [0, 13, 13, 14, 14, 14]])
RAMPS = np.stack([FRONT, INNER]); STAGE = np.array([.06, .28, .57, .77, .84, .89, 1.42])
@njit(**J)
def step(x, a, b): q = clamp((x - a) / (b - a), 0., 1.); return q * q * (3 - 2 * q)
@njit(**J)
def rn(th, a, s): return vn(a * math.cos(th) + s * 7.3 + 90, a * math.sin(th) + s * 3.1 + 90)       # hand noise round a ring, a turns of it a radian
@njit(**J)
def block(a, i, s, d):
    """how far one block reaches toward the middle, 0..1; a across it (-.5..: .5). Near the edge a plain block; further in, something with shoulders"""
    q = h2(i, s); e = abs(a); m = step(d, .25, .62)
    flat = 1. - .10 * q * q - .5 * step(e, .43, .5)
    if m <= 0: return flat
    if h2(i, s + 13) < .10 or h2(i // 4, s + 14) < .22: return flat * (1 - m)                         # places with nobody in them, and gaps in the row
    x = a + .34 * (h2(i, s + 7) - .5); tall = .58 + .52 * h2(i, s + 3); w = .23 + .11 * h2(i, s + 17); e = abs(x) / w
    sh = .70 * (1 - e ** 4) ** .5 if e < 1 else 0.; e = abs(x + .10 * (q - .5)) / .125
    hd = .74 + .24 * math.sqrt(1 - e * e) if e < 1 else 0.
    return flat * (1 - m) + max(sh, hd) * tall * m

# ring rows: 0 y, 1 cx, 2 cz, 3 tx, 4 tz, 5 angle, 6 depth offset, 7 seed, 8 wear, 9 height of what stands on it (0: nothing), 10 bright, 11 wobble phase
@njit(**J)
def edge(th, R, k):
    """radius of the hole at an angle, which block, where in it. The blocks are not all one width and the hole is not quite round"""
    a = (th - R[k, 5]) / TAU * N; a += .30 * math.sin(3 * th + R[k, 11]) + .22 * math.sin(7 * th - 2 * R[k, 11]); i = math.floor(a); f = a - i - .5; i = i % N; s = R[k, 7]
    r = 1. + .006 * math.sin(2 * th + R[k, 11]) + .004 * math.sin(5 * th - R[k, 11] * 3); w = R[k, 8]
    if w > 0:
        q = th - R[k, 5]; r += w * (.030 * max(rn(q, 9., s) - .62, 0.) + .020 * max(rn(q, 45., s) - .80, 0.))   # hollows worn in the lip, wide and small
    return r, i, f

@njit(parallel=True, fastmath=True)
def look(H, W, C, R, V, L):
    """V: 0 depth at the eye, 1 depth gained a radius, 2 the black's distance, 3 its radius, 4-5 its middle, 6 rings a frame, 7 turn of the light, 8 lamp power, 9 lines, 10-11 how the burning falls off, and its strength, 12 haze, 13 the deepest colour yet to be seen from here,
    14 how much the inner edges between violet and red run through the other registers, 15 how soon lines close into flat bands where the wall rushes past (B; 0 never)"""
    M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); K = np.zeros((H, W), np.float32); Z = np.full((H, W), 1e9, np.float32); P = np.ones((H, W), np.float32); D = np.zeros((H, W), np.float32); Q = np.zeros((H, W), np.float32); B = np.zeros((H, W), np.float32)
    n = R.shape[0]; foc = C[12] * W
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W
            dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            dl = ln(dx, dy, dz) / dy; dx /= dy; dz /= dy; seen = False
            for k in range(n):
                if not seen and R[k, 0] > V[2]:
                    seen = True; u, v = C[0] + dx * V[2] - V[4], C[2] + dz * V[2] - V[5]
                    if u * u + v * v < V[3] ** 2: M[j, i] = -2; Z[j, i] = V[2] * dl if V[2] > 3 else 1e9; break
                tx, tz = R[k, 3], R[k, 4]; den = 1 - tx * dx - tz * dz; t = (R[k, 0] + tx * (C[0] - R[k, 1]) + tz * (C[2] - R[k, 2])) / den; t2 = t + TH / den
                u, v = C[0] + dx * t - R[k, 1], C[2] + dz * t - R[k, 2]; r2 = u * u + v * v; u2, v2 = u + dx * (t2 - t), v + dz * (t2 - t); q2 = u2 * u2 + v2 * v2
                if t < .3 or (r2 < RIN * RIN and q2 < RIN * RIN): continue
                d = V[0] + V[1] * t + R[k, 6]; rho = math.sqrt(r2); th = math.atan2(v, u); e, b, f = edge(th, R, k); face = 0; w = rho - e; up = 0.
                if w < 0 and R[k, 9] > 0 and w > -R[k, 9] * 1.1: up = R[k, 9] * block(f, b, R[k, 7], d)
                if w + up < 0:
                    rh2 = math.sqrt(q2); e2, b, f = edge(math.atan2(v2, u2), R, k); w2 = rh2 - e2
                    if w2 < 0: continue
                    face = 1; w = -w / (w2 - w + 1e-9); t = t + w * (t2 - t); u, v = C[0] + dx * t - R[k, 1], C[2] + dz * t - R[k, 2]
                px = t / foc                                                                        # one sample, in radii
                far = step(d, .62, .98); arm = .5 + .5 * math.cos(th - 2.2 + V[7] + (.55 + .35 * far) * t); glow = math.exp(-max(V[2] - t, 0.) * V[10]) * V[11]
                fog = math.exp(-max(t - 1.4, 0.) * V[12])
                sp = V[6] * S * rho * foc / (t * t) * .5                                            # how far the wall moves on the page in one frame (samples)
                if face == 0:
                    lit = (1.35 - .06 * step(d, .15, .4) - 1.0 * step(d, .55, 1.)) * (.40 - .34 * far + (.66 + .20 * far) * arm) * fog + .20 * glow * arm
                    tone = lit * (.06 + 1.0 * math.exp(-max(w, 0.) / (S * (.60 + .25 * step(d, .2, .45))))); ph = (rho - 1 + (up if w < 0 else 0.)) * V[9] + 1.5 * h2(b // 12, R[k, 7] + 5) * step(d, .1, .6)
                else:
                    lit = (.20 + .22 * step(d, .1, .5) + .30 * step(d, .5, 1.)) * ((.45 + .6 * (1 - arm)) * (1 - far) + (.04 + .92 * arm) * far) * (fog * .8 + .2) + glow * ((.36 + .46 * arm) * (1 - far) + (.03 + .85 * arm) * far)
                    tone = lit * (.80 + .3 * w); ph = w * TH * V[9]
                if w < 0 and face == 0: q = step(d, .2, .5); tone *= 1 - q * (.10 + .34 * h2(b, R[k, 7] + 41)); ph = rho * V[9]
                tone *= R[k, 10] * (1. + .07 * (h2(b // 12, R[k, 7] + 23) - .5) + (.10 + .30 * step(d, .15, .5) - .22 * step(d, .75, 1.)) * (rn(th, 5., R[k, 7]) * .6 + rn(th, 17., R[k, 7]) * .4 - .5))
                if V[14] > 0 and face == 1: Q[j, i] = V[14] * step(d, .50, .58) * step(-d, -.84, -.74) * (.25 + .75 * arm)
                q = h2(b, R[k, 7] + 31); gap = (.5 - f) * TAU / N * rho; wide = .0010 + .012 * max(q - .85, 0.) if q > .72 else -1.                # the joint between two blocks
                if gap < wide and TAU / N * rho / px > 9: tone *= .3
                x, y, z = C[0] + dx * t, t, C[2] + dz * t
                if V[8] > 0:
                    lx, ly, lz = L[0] - x, L[1] - y, L[2] - z; q = ln(lx, ly, lz); co = -(lx * L[3] + ly * L[4] + lz * L[5]) / q
                    lam = V[8] * step(co, L[6], L[7]) / (1 + (q / L[8]) ** 2)
                    if gap < wide: lam *= .3
                    K[j, i] = min(lam, 1.) if lam > .04 else 0.
                M[j, i] = (R[k, 7] % 97) * 2 + face; T[j, i] = max(tone, 0.); F[j, i] = ph; Z[j, i] = t * dl; D[j, i] = min(d, V[13]); P[j, i] = 1 + .35 * sp + .8 * math.exp(-((t - .9) / .9) ** 2); B[j, i] = step(sp * V[15] / W, .0026, .0050); break
    return M, T, F, K, Z, P, D, Q, B

ODD = np.array([12, 13, 11, 3, 9, 12, 11])
@njit(**J)
def ruled(x, r, fr, px):
    """how much of a sample the line covers, when lines cover x of the page; every second line is on its way out (fr)"""
    if x <= 0: return 0.
    if x >= 1: return 1.
    if px > .45: return x
    a = clamp((min(x * .25 * (1 + fr), .5) - min(r, 1 - r)) / px + .5, 0., 1.); thin = x * .25 * (1 - fr)
    return max(a, clamp((thin - abs(r - .5)) / px + .5, 0., 1.)) if thin > .15 * px else a
@njit(parallel=True, fastmath=True)
def cut(M, T, F, K, D, P, Q, B, base, gap, lin, ramps, stage):
    """burin.engrave with a pitch per point, and colour that changes from the core of each line outward. B: 0 lines, 1 flat bands (a line sweeping past is a flash)"""
    H, W = M.shape; out = np.zeros((H, W, 3), np.float32); ns = len(stage)
    for j in prange(H):
        for i in range(W):
            m = M[j, i]
            if m < 0:
                for c in range(3): out[j, i, c] = lin[0, c]
                continue
            f = F[j, i]; gx = 1e9; gy = 1e9
            if i > 0 and M[j, i - 1] == m: gx = abs(f - F[j, i - 1])
            if i < W - 1 and M[j, i + 1] == m: gx = min(gx, abs(f - F[j, i + 1]))
            if j > 0 and M[j - 1, i] == m: gy = abs(f - F[j - 1, i])
            if j < H - 1 and M[j + 1, i] == m: gy = min(gy, abs(f - F[j + 1, i]))
            if gx > 1e8: gx = 0.
            if gy > 1e8: gy = 0.
            g = math.sqrt(gx * gx + gy * gy) + 1e-7
            lv = math.log2(g * P[j, i] * base); o = math.floor(lv); fr = lv - o; s = f / 2.0 ** o * .5; r = s - math.floor(s); px = g / 2.0 ** o * .5
            u = clamp(T[j, i], 0., .9999) * (NL - 1); k = int(u); u = clamp((u - k - gap) / (1 - 2 * gap), 0., 1.); d = D[j, i]; q = 0
            while q < ns - 2 and d > stage[q + 1]: q += 1
            mix = clamp((d - stage[q]) / (stage[q + 1] - stage[q]), 0., 1.); face = m & 1; sh = 1 + 40 * B[j, i] ** 2; u = clamp((u - .5) * sh + .5, 0., 1.); mix = clamp((mix - .5) * sh + .5, 0., 1.); odd = clamp((Q[j, i] - .5 * min(B[j, i] * 2, 1.)) * sh, 0., 1.)
            a0, a1, a2, a3 = ruled(u, r, fr, px), ruled(mix, r, fr, px), ruled(K[j, i], r, fr, px), ruled(odd, r, fr, px); o3 = ODD[(m >> 1) % 7]
            for c in range(3):
                h0 = lin[ramps[face, q, k + 1], c]; h1 = lin[ramps[face, q + 1, k + 1], c]
                x0 = lin[ramps[face, q, k], c] * (1 - a0) + h0 * a0; x1 = lin[ramps[face, q + 1, k], c] * (1 - a0) + h1 * a0
                out[j, i, c] = ((x0 * (1 - a1) + x1 * a1) * (1 - a3) + lin[o3, c] * a3) * (1 - a2) + lin[15, c] * a2
    return out
