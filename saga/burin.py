"""burin: Hex without the pixel. Sixteen registers, and a gradation between two of them is an engraved line.

Stage 1 to 5 of Hex made tone with an ordered dither. Here the matrix is replaced by a line screen that follows the
form: every surface carries a phase (which engraved line am I on?) and light only decides how fat that line is.
A point of the picture is still one register or its neighbour, never a mixture; only the edge of a line is smoothed.

    render(scene, cam, P, lights, sky)  -> uint8 RGB
      scene   an @njit function (x, y, z, P) -> (distance, material)
      phase   an @njit function (x, y, z, nx, ny, nz, m, P) -> phase in engraved lines
      cam     Cam(eye, look, mm, roll)
      lights  rows of LIGHT (see light()); a light's class names the register of the LAST step it can print

Light has no colour, with one amendment: a thing is lit in its own registers, and only the last step belongs to
the light. By the kept lamp the last step is F; in a searchlight it is A; by the Primary it is the thing's own.
"""
import math
import numpy as np
from numba import njit, prange

PAL = ['#0a0a12', '#1a1c3a', '#2e2a5e', '#4b3f8f', '#18404a', '#2a7f6f', '#6fd08c', '#c8f08f',
       '#5a5f72', '#9aa3b8', '#e8ecf4', '#3a78d8', '#59d8f0', '#e0407a', '#f08a30', '#ffd870']
SRGB = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in PAL], np.float64) / 255
LIN = np.where(SRGB <= .04045, SRGB / 12.92, ((SRGB + .055) / 1.055) ** 2.4).astype(np.float32)

# ------------------------------------------------------------------ distance vocabulary
J = dict(inline='always', fastmath=True, cache=True)
@njit(**J)
def ln(x, y, z): return math.sqrt(x * x + y * y + z * z)
@njit(**J)
def clamp(x, a, b): return a if x < a else (b if x > b else x)
@njit(**J)
def smin(a, b, k):
    h = max(k - abs(a - b), 0.0) / k; return min(a, b) - h * h * k * .25
@njit(**J)
def smax(a, b, k): return -smin(-a, -b, k)
@njit(**J)
def ell(x, y, z, a, b, c):
    k0 = ln(x / a, y / b, z / c); k1 = ln(x / (a * a), y / (b * b), z / (c * c)) + 1e-9; return k0 * (k0 - 1) / k1
@njit(**J)
def cap(x, y, z, ax, ay, az, bx, by, bz, ra, rb):
    """a limb: a segment from a to b, its radius running from ra to rb"""
    ux, uy, uz = bx - ax, by - ay, bz - az; px, py, pz = x - ax, y - ay, z - az
    t = clamp((px * ux + py * uy + pz * uz) / (ux * ux + uy * uy + uz * uz + 1e-12), 0., 1.)
    return ln(px - ux * t, py - uy * t, pz - uz * t) - (ra + (rb - ra) * t)
@njit(**J)
def box(x, y, z, a, b, c, r):
    qx, qy, qz = abs(x) - a + r, abs(y) - b + r, abs(z) - c + r
    return ln(max(qx, 0.), max(qy, 0.), max(qz, 0.)) + min(max(qx, max(qy, qz)), 0.) - r
@njit(**J)
def cyl(x, y, z, r, h, e):
    a, b = math.sqrt(x * x + y * y) - r + e, abs(z) - h + e
    return min(max(a, b), 0.) + math.sqrt(max(a, 0.) ** 2 + max(b, 0.) ** 2) - e
@njit(**J)
def h2(i, j):
    v = math.sin(i * 127.1 + j * 311.7) * 43758.5453; return v - math.floor(v)
@njit(**J)
def vn(x, y):
    i, j = math.floor(x), math.floor(y); u, v = x - i, y - j; u = u * u * (3 - 2 * u); v = v * v * (3 - 2 * v)
    return (h2(i, j) * (1 - u) + h2(i + 1, j) * u) * (1 - v) + (h2(i, j + 1) * (1 - u) + h2(i + 1, j + 1) * u) * v

# ------------------------------------------------------------------ camera and lights
class Cam:
    """x right, y away, z up, in metres; mm on a 36 mm film."""
    def __init__(s, eye, look, mm=35, roll=0.0):
        e, l = np.array(eye, float), np.array(look, float); f = l - e; f /= np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r); u = np.cross(r, f); c, q = math.cos(math.radians(roll)), math.sin(math.radians(roll))
        s.eye, s.f, s.r, s.u, s.mm = e, f, r * c + u * q, u * c - r * q, mm
    def row(s): return np.concatenate([s.eye, s.f, s.r, s.u, [s.mm / 36.0]])

def light(kind, pos, power, cls, reach=1.0, aim=(0, 0, -1), cone=(180, 181), skip=-1, near=0.0):
    """kind 0: directional (pos is the direction toward it); 1: a lamp or a spot. cls: register of its last step, -1 none.
    skip: a material whose own body does not shadow it (the lantern round a flame). near: ignore blockers this close to it."""
    a = np.array(aim, float); a /= np.linalg.norm(a)
    return [kind, *pos, power, cls, reach, *a, math.cos(math.radians(cone[0])), math.cos(math.radians(cone[1])), skip, near]

# ------------------------------------------------------------------ the camera's pass
@njit(parallel=True, fastmath=True)
def trace(scene, phase, W, H, C, P, L, far, amb, eps, floor=-1):
    # floor: a material for level ground at z = 0 beyond the modelled part; solved, not walked to (a grazing ray takes hundreds of steps)
    M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32)
    K = np.full((H, W), -1, np.int8); Z = np.full((H, W), 1e9, np.float32)
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W
            dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n
            t = 0.02; m = -1; mm = -1
            for _ in range(320):
                d, mm = scene(C[0] + dx * t, C[1] + dy * t, C[2] + dz * t, P)
                if d < eps * t + 1e-5: m = mm; break
                t += d * .82
                if t > far: mm = -1; break
            if m < 0: m = mm                                                  # ran out of steps along a grazing ray: it is there
            if floor >= 0 and dz < 0 and (m < 0 or t > -C[2] / dz + 60): t = -C[2] / dz; m = floor if t < far * 3 else -1
            if m < 0: continue
            x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = max(4e-4, t * eps * 1.5)
            a = scene(x + e, y - e, z - e, P)[0]; b = scene(x - e, y - e, z + e, P)[0]; c = scene(x - e, y + e, z - e, P)[0]; g = scene(x + e, y + e, z + e, P)[0]
            nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n
            # what a cavity keeps to itself
            oc = 0.; w = 1.; s = .02 * (1 + min(t, 30) * .3)
            for q in range(1, 5):
                hh = s * q * 1.6; oc += max(hh - scene(x + nx * hh, y + ny * hh, z + nz * hh, P)[0], 0.) / hh * w; w *= .6
            ao = clamp(1 - .45 * oc, 0.15, 1.)
            tone = amb * ao * (.65 + .35 * nz); best = .0; cls = -1
            for l in range(L.shape[0]):
                q = L[l]
                if q[4] <= 0: continue
                if q[0] == 0: lx, ly, lz, D = q[1], q[2], q[3], far * .5; at = 1.
                else:
                    lx, ly, lz = q[1] - x, q[2] - y, q[3] - z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D
                    at = 1. / (1. + (D / q[6]) ** 2); co = -(lx * q[7] + ly * q[8] + lz * q[9])
                    if co < q[11]: continue
                    if q[10] > q[11]: at *= clamp((co - q[11]) / (q[10] - q[11]), 0., 1.)
                nl = nx * lx + ny * ly + nz * lz
                if nl <= 0: continue
                v = q[4] * at * nl
                if v < .01: continue
                sh = 1.; s = max(.004, 4 * e); ox, oy, oz = x + nx * e * 3, y + ny * e * 3, z + nz * e * 3
                for _ in range(90):
                    if s > D - q[13]: break
                    d, mm = scene(ox + lx * s, oy + ly * s, oz + lz * s, P)
                    if d < .0006 + e * .2:
                        if mm != q[12]: sh = 0.; break
                        d = .02
                    if mm != q[12]: sh = min(sh, 26 * d / s)
                    s += max(d * .9, .003 + e)
                v *= clamp(sh, 0., 1.) * (.5 + .5 * ao); tone += v
                if v > best: best = v; cls = int(q[5])
            M[j, i] = m; T[j, i] = tone; K[j, i] = cls if best > .3 * tone else -1; Z[j, i] = t
            F[j, i] = phase(x, y, z, nx, ny, nz, m, P)
    return M, T, F, K, Z

# ------------------------------------------------------------------ the printer's pass
@njit(parallel=True, fastmath=True)
def engrave(M, T, F, K, ramps, nr, own, pitch, gap, lin):
    """ramps[m]: registers dark to light. Between two registers the lighter one is cut as lines `pitch` samples apart.
    K[j, i] is the register that the last step takes from the light; -1: the material keeps its own there, as OWN does for a whole material (water beside a lamp needs it, or it goes flat yellow).
    Lines keep their spacing on the page however far off the surface is: when they would crowd, every second one dies away."""
    H, W = M.shape; out = np.zeros((H, W, 3), np.float32)
    for j in prange(H):
        for i in range(W):
            m = M[j, i]
            if m < 0: continue
            n = nr[m]; f = F[j, i]
            gx = 1e9; gy = 1e9
            if i > 0 and M[j, i - 1] == m: gx = abs(f - F[j, i - 1])
            if i < W - 1 and M[j, i + 1] == m: gx = min(gx, abs(f - F[j, i + 1]))
            if j > 0 and M[j - 1, i] == m: gy = abs(f - F[j - 1, i])
            if j < H - 1 and M[j + 1, i] == m: gy = min(gy, abs(f - F[j + 1, i]))
            if gx > 1e8: gx = 0.
            if gy > 1e8: gy = 0.
            g = math.sqrt(gx * gx + gy * gy) + 1e-7
            u = clamp(T[j, i], 0., .9999) * (n - 1); k = int(u); u -= k
            u = clamp((u - gap) / (1 - 2 * gap), 0., 1.)
            lo = ramps[m, k]; hi = ramps[m, k + 1]
            if k == n - 2 and K[j, i] >= 0 and own[m] == 0: hi = K[j, i]
            if k == n - 2 and u >= 1: lo = hi
            if u <= 0: a = 0.
            elif u >= 1: a = 1.
            else:
                lv = math.log2(g * pitch); o = math.floor(lv); fr = lv - o; s = f / 2.0 ** o * .5       # s counts pairs of lines
                r = s - math.floor(s); px = g / 2.0 ** o * .5                                             # one sample, in pairs
                wide = u * .25 * (1 + fr); thin = u * .25 * (1 - fr)                                       # half-widths; together they cover u
                wide = min(wide, .5)
                a1 = clamp((wide - min(r, 1 - r)) / px + .5, 0., 1.); a2 = clamp((thin - abs(r - .5)) / px + .5, 0., 1.) if thin > .15 * px else 0.
                a = max(a1, a2)
                if px > .45: a = u
            for c in range(3): out[j, i, c] = lin[lo, c] * (1 - a) + lin[hi, c] * a
    return out

def down(img, s):
    h, w = img.shape[:2]; x = img.reshape(h // s, s, w // s, s, 3).mean((1, 3)) if s > 1 else img
    x = np.clip(x, 0, 1); return (np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055) * 255 + .5).astype(np.uint8)

def rays(cam, W, H):
    j, i = np.mgrid[:H, :W].astype(np.float32); C = cam.row(); sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W
    d = C[3:6] * C[12] + sx[..., None] * C[6:9] + sy[..., None] * C[9:12]; return (d / np.linalg.norm(d, axis=-1, keepdims=True)).astype(np.float32)

@njit(parallel=True, fastmath=True)
def shaft(img, Z, C, S, A, tanh, k, n, lin, reg):
    """a beam seen from the side: lines ruled from the source, laid over the picture in one register. S source, A unit axis"""
    H, W = Z.shape
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; v = (C[3] * C[12] + C[6] * sx + C[9] * sy, C[4] * C[12] + C[7] * sx + C[10] * sy, C[5] * C[12] + C[8] * sx + C[11] * sy)
            q = ln(v[0], v[1], v[2]); dx, dy, dz = v[0] / q, v[1] / q, v[2] / q; wx, wy, wz = C[0] - S[0], C[1] - S[1], C[2] - S[2]
            b = dx * A[0] + dy * A[1] + dz * A[2]; d0 = dx * wx + dy * wy + dz * wz; e = A[0] * wx + A[1] * wy + A[2] * wz; den = 1 - b * b
            if den < 1e-6: continue
            t = (b * e - d0) / den; u = (e - b * d0) / den
            if u <= .5 or t <= 0 or t > Z[j, i]: continue
            cx, cy, cz = dy * A[2] - dz * A[1], dz * A[0] - dx * A[2], dx * A[1] - dy * A[0]; D = (cx * wx + cy * wy + cz * wz) / math.sqrt(den); q = D / (u * tanh)
            if abs(q) >= 1: continue
            c = k * math.sqrt(1 - q * q) * math.exp(-u / 90.); f = (math.asin(q) / math.pi + .5) * n; r = abs(f - math.floor(f) - .5); px = n * (t / (C[12] * W)) / (u * tanh * 3.14) + 1e-6
            a = clamp((c * .5 - r) / px + .5, 0., 1.) if px < .5 else c
            for h in range(3): img[j, i, h] = img[j, i, h] * (1 - a) + lin[reg, h] * a
