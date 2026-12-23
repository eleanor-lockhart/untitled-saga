"""glim: how the lamp room is lit and printed. Surfaces first (who, how far, which way they face, which line), then any number of small lamps, then the cut.

    tracer(name, scene, phase)      writes trace_<name>(...) into the calling module: a camera's pass over one body, inside its own window of the page
    Layers(W, H)                    the page: M Z F at twice the size, N A O at the size of the picture. .add(...) puts a body on it where it is nearest
    shine(...)                      light from lanterns (their hood and foot cut the light off above and below) and from the keeper's mouth (its slats cut it in bands), with soft shadows of capsules
    print_(...)                     light carried up to the big page, register ramps by whose light it is, the engraver
    rule(...), fan(...)             rays: straight ruled lines in the air, laid on after the cut, hidden by what is nearer
What stands still is traced once and kept. Numba's own cache is kept per version of the sources, in cache/numba, so a change in anybody's file is always noticed."""
import os, sys, math, hashlib, pathlib
HERE = pathlib.Path(__file__).resolve().parent; SHIFT = HERE.parent; SAGA = SHIFT.parent; ROOT = SAGA.parent; R2 = SAGA / 'designs/round2/anarchist'; CACHE = HERE / 'cache'
for q in (R2, SAGA, SHIFT / 'common', HERE):
    if str(q) not in sys.path: sys.path.insert(0, str(q))
import numpy as np, numba, cv2
from numba import njit, prange
def jitdir(*files):
    """from here on, compiled code is kept in a folder named after what is in these files"""
    h = hashlib.md5(b''.join(pathlib.Path(f).read_bytes() for f in files)).hexdigest()[:10]; d = CACHE / 'numba' / h; d.mkdir(parents=True, exist_ok=True); numba.config.CACHE_DIR = str(d)
jitdir(SAGA / 'burin.py', __file__)
import burin
from burin import ln, clamp, smin, smax, ell, cap, box, cyl, Cam, h2, vn
J = dict(inline='always', fastmath=True)
@njit(**J)
def ss(a, b, x): t = clamp((x - a) / (b - a), 0., 1.); return t * t * (3 - 2 * t)
# ------------------------------------------------------------------ the camera's pass, one body at a time
TRACE = '''
@njit(parallel=True, fastmath=True, cache=True)
def trace_NAME(w, h, C, P, win, scale, cy, sy, eps, base, owner, M, F, Z, N, A, O):
    """C: the camera in the body's own frame. win: i0 i1 j0 j1 on the page, t0 t1 in the body's metres. scale: the body's metres to the world's. cy, sy: its turn"""
    i0, i1, j0, j1 = int(win[0]), int(win[1]), int(win[2]), int(win[3]); S = 16
    for tj in prange(j0 // S, (j1 + S - 1) // S):
        for ti in range(i0 // S, (i1 + S - 1) // S):
            ja, jb, ia, ib = max(tj * S, j0), min(tj * S + S, j1), max(ti * S, i0), min(ti * S + S, i1); lz = 0.
            for j in range(ja, jb):
                for i in range(ia, ib): lz = max(lz, Z[j, i])
            u, v = (ti * S + S * .5 - w / 2) / w, (h / 2 - tj * S - S * .5) / w                               # first the whole tile: how far it can go before it could touch anything
            dx = C[3] * C[12] + C[6] * u + C[9] * v; dy = C[4] * C[12] + C[7] * u + C[10] * v; dz = C[5] * C[12] + C[8] * u + C[11] * v
            n = math.sqrt(dx * dx + dy * dy + dz * dz); dx /= n; dy /= n; dz /= n; cone = S * .75 / w / n; t0 = win[4]; lim = min(win[5], lz / scale) * (1 + cone); near = False
            for _ in range(120):
                d = SCENE(C[0] + dx * t0, C[1] + dy * t0, C[2] + dz * t0, P)[0]; r = cone * t0
                if d < r * 1.5 + 2e-4: near = True; break
                t0 += (d - r * 1.1) * .88
                if t0 > lim: break
            if not near: continue
            t0 = max(t0 * (1 - cone), win[4])
            for j in range(ja, jb):
                for i in range(ia, ib):
                    u, v = (i + .5 - w / 2) / w, (h / 2 - j - .5) / w
                    dx = C[3] * C[12] + C[6] * u + C[9] * v; dy = C[4] * C[12] + C[7] * u + C[10] * v; dz = C[5] * C[12] + C[8] * u + C[11] * v
                    n = math.sqrt(dx * dx + dy * dy + dz * dz); dx /= n; dy /= n; dz /= n; t = t0; lim = min(win[5], Z[j, i] / scale); m = -1
                    for _ in range(220):
                        d, mm = SCENE(C[0] + dx * t, C[1] + dy * t, C[2] + dz * t, P)
                        if d < eps * t + 1e-5: m = mm; break
                        t += d * .88
                        if t > lim: break
                    if m < 0 or t > lim: continue
                    x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; M[j, i] = base + m; Z[j, i] = t * scale; F[j, i] = PHASE(x, y, z, m, P)
                    if j % 2 == 0 and i % 2 == 0:
                        e = max(4e-4, t * eps * 1.5)
                        a = SCENE(x + e, y - e, z - e, P)[0]; b = SCENE(x - e, y - e, z + e, P)[0]; c = SCENE(x - e, y + e, z - e, P)[0]; g = SCENE(x + e, y + e, z + e, P)[0]
                        nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12; nx /= n; ny /= n; nz /= n; oc = 0.; k = 1.
                        for q in range(1, 5): hh = .028 * q; oc += max(hh - SCENE(x + nx * hh, y + ny * hh, z + nz * hh, P)[0], 0.) / hh * k; k *= .62
                        J, I = j // 2, i // 2; N[J, I, 0] = nx * cy - ny * sy; N[J, I, 1] = nx * sy + ny * cy; N[J, I, 2] = nz; A[J, I] = clamp(1 - .45 * oc, .1, 1.); O[J, I] = owner
'''
def tracer(name, scene, phase, env):
    exec(compile(TRACE.replace('NAME', name).replace('SCENE', scene).replace('PHASE', phase), env['__file__'], 'exec'), env); return env['trace_' + name]
def into(C, at=(0, 0, 0), yaw=0., s=1.):
    """a camera (or a lamp's place) seen from a body that stands at `at`, turned by yaw (radians, to its left), s times life size"""
    c, q = math.cos(yaw), math.sin(yaw); C = np.asarray(C, float).copy(); C[:3] = (C[:3] - np.asarray(at, float)) / s
    for k in range(0, 12, 3): x, y = C[k], C[k + 1]; C[k], C[k + 1] = x * c + y * q, -x * q + y * c
    return C
def out(p, at=(0, 0, 0), yaw=0., s=1.): c, q = math.cos(yaw), math.sin(yaw); return np.array([p[0] * c - p[1] * q, p[0] * q + p[1] * c, p[2]]) * s + np.asarray(at, float)
class Layers:
    def __init__(s, W, H): s.W, s.H, s.w, s.h = W, H, W * 2, H * 2; s.M = np.full((s.h, s.w), -1, np.int16); s.F = np.zeros((s.h, s.w), np.float32); s.Z = np.full((s.h, s.w), 1e9, np.float32); s.N = np.zeros((H, W, 3), np.float32); s.A = np.ones((H, W), np.float32); s.O = np.zeros((H, W), np.int16)
    def copy(s): q = Layers.__new__(Layers); q.__dict__.update({k: v.copy() if isinstance(v, np.ndarray) else v for k, v in s.__dict__.items()}); return q
    def window(s, cam, lo, hi, at=(0, 0, 0), yaw=0., scale=1.):
        """where a box in a body's own frame falls on the page"""
        p = np.array([out(((lo, hi)[a][0], (lo, hi)[b][1], (lo, hi)[c][2]), at, yaw, scale) for a in (0, 1) for b in (0, 1) for c in (0, 1)]) - cam.eye; d = p @ cam.f
        if d.max() < .05: return None
        f = s.w * cam.mm / 36.; q = np.maximum(d, .05); x, y = s.w / 2 + f * (p @ cam.r) / q, s.h / 2 - f * (p @ cam.u) / q; i0, i1, j0, j1 = max(int(x.min()) - 2, 0), min(int(x.max()) + 3, s.w), max(int(y.min()) - 2, 0), min(int(y.max()) + 3, s.h)
        if i0 >= i1 or j0 >= j1: return None
        r = np.linalg.norm(p, axis=1); return np.array([i0, i1, j0, j1, max(d.min() * .97, .04) / scale, r.max() * 1.02 / scale])
    def add(s, fn, cam, P, lo, hi, at=(0, 0, 0), yaw=0., scale=1., base=0, owner=1, eps=None):
        win = s.window(cam, lo, hi, at, yaw, scale)
        if win is not None: fn(s.w, s.h, into(cam.row(), at, yaw, scale), P, win, scale, math.cos(yaw), math.sin(yaw), eps or .6 / cam.mm * 36 / s.w, base, owner, s.M, s.F, s.Z, s.N, s.A, s.O)
        return s
    def lay(s, q, where=None):
        """another page over this one, wherever it is nearer"""
        merge(s.M, s.F, s.Z, s.N, s.A, s.O, q.M, q.F, q.Z, q.N, q.A, q.O); return s
@njit(parallel=True, cache=True)
def merge(M, F, Z, N, A, O, M2, F2, Z2, N2, A2, O2):
    for j in prange(M.shape[0]):
        for i in range(M.shape[1]):
            if M2[j, i] >= 0 and Z2[j, i] < Z[j, i]:
                M[j, i] = M2[j, i]; F[j, i] = F2[j, i]; Z[j, i] = Z2[j, i]
                if j % 2 == 0 and i % 2 == 0: J, I = j // 2, i // 2; N[J, I] = N2[J, I]; A[J, I] = A2[J, I]; O[J, I] = O2[J, I]
# ------------------------------------------------------------------ light
E_, F_ = 1, 2                                                              # whose light: the yard's, theirs
ALL = -99.
def lantern(at, power, cls=E_, hood=0., reach=.45, holder=-9, axis=(0., 0., 1.), only=ALL, size=.045, wrap=.08):
    """cls 0 is a cold light. axis: which way its top points. only: light for this owner and nobody else. size: how soft its shadows are. wrap: how far round a thing it reaches"""
    a = np.asarray(axis, float) / np.linalg.norm(axis); return [*at, power, reach, cls, hood, holder, 0, 0., 0., 0., *a, .05, only, size, 1., wrap]
def mouth(at, power, f, u, reach=.9, holder=-9, slats=1., only=ALL, size=.045, cone=1.): return [*at, power, reach, E_, 0., holder, 1, *f, *u, slats, only, size, cone, .08]
def pool(at, power, c, r, edge=.10, holder=-9, only=ALL, size=.014): return [*at, power, 1., E_, 0., holder, 2, *c, r, edge, 0., 0., only, size, 1., .08]      # the same mouth, shaped: on the wall y = 0 it makes a round pool about c, r wide
@njit(**J)
def through(tn, hood):
    """how much of a lantern's glass is seen from a direction that climbs with slope tn: the hood is above it, the foot below"""
    zs = .058 - .132 * hood; lo = max(-.064, -.068 - .026 * tn); hi = min(.064, zs - .034 * tn); return clamp((hi - lo) / .128, 0., 1.)
@njit(**J)
def louvres(fw, up, sd, k, cone):
    """the keeper's mouth: light comes out between five slats, all forward. fw, up, sd: the direction in the head's own axes"""
    if fw <= .02: return 0.
    v, s = up / fw, abs(sd) / fw; g = ss(1.9, .9, s / cone) * ss(1.15, .55, abs(v + .05) / cone); b = abs(((v / .23 + 100.25) % 1.) - .5) * 2; return g * (1 - k * ss(.42, .66, b))
@njit(**J)
def pass_by(px, py, pz, qx, qy, qz, ax, ay, az, bx, by, bz):
    """the nearest that the line from p to q comes to the line from a to b: distance, how far along each"""
    ux, uy, uz = qx - px, qy - py, qz - pz; vx, vy, vz = bx - ax, by - ay, bz - az; wx, wy, wz = px - ax, py - ay, pz - az; a = ux * ux + uy * uy + uz * uz; e = vx * vx + vy * vy + vz * vz + 1e-12; f = vx * wx + vy * wy + vz * wz; c = ux * wx + uy * wy + uz * wz; b = ux * vx + uy * vy + uz * vz
    den = a * e - b * b; s = clamp((b * f - c * e) / den, 0., 1.) if den > 1e-12 else 0.; t = (b * s + f) / e
    if t < 0: t = 0.; s = clamp(-c / a, 0., 1.)
    elif t > 1: t = 1.; s = clamp((b - c) / a, 0., 1.)
    return ln(wx + ux * s - vx * t, wy + uy * s - vy * t, wz + uz * s - vz * t), s, t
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
                lx, ly, lz = q[0] - x, q[1] - y, q[2] - z; D = ln(lx, ly, lz) + 1e-9; lx /= D; ly /= D; lz /= D; at = q[3] * (1 / (1 + (D / q[4]) ** 2) - .012) if q[8] < 1.5 else q[3]
                if at <= 0: continue
                nl = nx * lx + ny * ly + nz * lz; c = max((nl + q[19]) / (1 + q[19]), 0.); back = max(lx * dx + ly * dy + lz * dz, 0.)
                if own > 0: c += rimk * back * (1 - nv) ** 3 * clamp(1 + nl * 1.6, 0., 1.)
                if c <= .002: continue
                if q[8] < .5: up = -(lx * q[12] + ly * q[13] + lz * q[14]); g = through(up / max(math.sqrt(max(1 - up * up, 0.)), .05), q[6]) if q[6] > -1.5 else 1.                 # hood -2: a light with nothing round it
                elif q[8] > 1.5:
                    if ly > -.02: continue
                    f = -q[1] / -ly; g = ln(q[0] - lx * f - q[9], q[2] - lz * f - q[11], 0.); g = ss(q[12] + q[13], q[12] - q[13], g) * (1 - .22 * (g / q[12]) ** 2); c = 1. if own <= 0 else c
                else:
                    fw, up = -(lx * q[9] + ly * q[10] + lz * q[11]), -(lx * q[12] + ly * q[13] + lz * q[14]); sd = math.sqrt(max(1 - fw * fw - up * up, 0.)); g = louvres(fw, up, sd, q[15], q[18])
                e = at * c * g - .003
                if e <= 0: continue
                sh = 1.
                for p in range(CAPS.shape[0] if q[6] >= 0 else 0):                                                          # a light with hood -1 is a wash: no shadows
                    b = CAPS[p]
                    if b[8] == own or (b[8] == q[7] and q[8] > .5) or (b[8] == -5 and q[8] < 1.5): continue             # their hook (-5) throws a shadow in the keeper's light only
                    d, s, r = pass_by(x, y, z, q[0], q[1], q[2], b[0], b[1], b[2], b[3], b[4], b[5]); w = q[17] * s + .0035; g2 = d - (b[6] + (b[7] - b[6]) * r)
                    if g2 < w: sh = min(sh, ss(-w, w, g2))
                    if sh <= .001: break
                if q[8] > 1.5 and own <= 0: f = 1 - .85 * min(g, 1.) * min(q[3] * 2, 1.) * (1 - sh); L[j, i, 0] *= f; L[j, i, 1] *= f; L[j, i, 2] *= f; ao = 1.
                L[j, i, int(q[5])] += e * sh * (.45 + .55 * ao)
    return L
# ------------------------------------------------------------------ the printer
@njit(parallel=True, fastmath=True, cache=True)
def carry(M, Z, F, L, w, h, T, K, own, lit, shoulder, weave):
    """light from the small page to the big one, never from one thing to another. lit[m] > 0: shines by itself, this much"""
    W, H = w // 2, h // 2
    for j in prange(h):
        for i in range(w):
            m = M[j, i]
            if m < 0: continue
            if lit[m] > 0: T[j, i] = lit[m]; K[j, i] = 0; continue
            a = b = c = s = 0.; j0, i0 = j // 2, i // 2; z = Z[j, i]
            for r in range(2):
                for q in range(2):
                    J, I = min(j0 + r, H - 1), min(i0 + q, W - 1); g = (1. - .5 * (j % 2) if r == 0 else .5 * (j % 2)) * (1. - .5 * (i % 2) if q == 0 else .5 * (i % 2))
                    if g > 0 and M[J * 2, I * 2] == m and abs(Z[J * 2, I * 2] - z) < .02 * z: a += L[J, I, 0] * g; b += L[J, I, 1] * g; c += L[J, I, 2] * g; s += g
            if s <= 0:
                for r in range(-2, 4):
                    for q in range(-2, 4):
                        J, I = min(max(j0 + r, 0), H - 1), min(max(i0 + q, 0), W - 1)
                        if M[J * 2, I * 2] == m: g = 1. / (1 + r * r + q * q); a += L[J, I, 0] * g; b += L[J, I, 1] * g; c += L[J, I, 2] * g; s += g
            if s <= 0: T[j, i] = 0.; K[j, i] = 0; continue
            a /= s; b /= s; c /= s; e = a + b + c; T[j, i] = e if e < .6 or not shoulder else .6 + .4 * (1 - math.exp((.6 - e) / .46)); g = clamp(((b + c) / max(e, 1e-4) - .34) / .30, 0., 1.) if weave else (0. if b + c < a * .8 else 1.); f = F[j, i]; f -= math.floor(f); K[j, i] = 0 if b + c < .02 or abs(f - .5) * 2 >= g + 1e-3 else (2 if c > b else 1)
def soft(M, L, k, only=None):
    """a blur that does not cross from one material to another"""
    m2 = M[::2, ::2]; o = L.copy()
    for m in np.unique(m2[m2 >= 0]):
        s = m2 == m; j = np.flatnonzero(s.any(1)); i = np.flatnonzero(s.any(0)); p = int(3 * k) + 1; a = slice(max(j[0] - p, 0), j[-1] + p + 1); b = slice(max(i[0] - p, 0), i[-1] + p + 1); w = s[a, b].astype(np.float32); g = cv2.GaussianBlur(w, (0, 0), k); q = cv2.GaussianBlur(L[a, b] * w[..., None], (0, 0), k); r = o[a, b]; e = s[a, b]; r[e] = (q / np.maximum(g, 1e-5)[..., None])[e]
    return o
NM = 200
class Inks:
    """registers by material and by whose light: {m: (cold, by E, by F)}. Shorter tuples repeat their last"""
    def __init__(s, ramps, lit={}):
        s.R = np.zeros((NM * 3, 8), np.int64); s.n = np.full(NM * 3, 2, np.int64); s.own = np.ones(NM * 3, np.int64); s.lit = np.zeros(NM, np.float32)
        for m, r in ramps.items():
            r = list(r) if isinstance(r[0], (list, tuple)) else [r]; r += [r[-1]] * (3 - len(r))
            for k, q in enumerate(r): s.R[m + NM * k, :len(q)] = q; s.n[m + NM * k] = len(q)
        for m, v in lit.items(): s.lit[m] = v
def tones(G, L, inks, shoulder=True, weave=True):
    """shoulder: strong light is held back, so that a thing close to a lamp does not go flat. weave: where a cold light and a lamp's meet on one thing, the lamp's comes in as lines that swell"""
    T = np.zeros((G.h, G.w), np.float32); K = np.zeros((G.h, G.w), np.int8); carry(G.M, G.Z, G.F, L, G.w, G.h, T, K, inks.own, inks.lit, shoulder, weave); return T, K
def print_(G, T, K, inks, pitch=6.5, gap=.09, after=None):
    """pitch: pixels between lines in a picture 1080 lines high"""
    M = G.M.astype(np.int64) + np.where(G.M >= 0, K.astype(np.int64) * NM, 0); img = burin.engrave(M, T, G.F, np.full(M.shape, -1, np.int8), inks.R, inks.n, inks.own, max(pitch * G.H / 1080, 1.6) * 2, gap, burin.LIN)
    if after is not None: img = after(img)
    return burin.down(img, 2)
@njit(parallel=True, fastmath=True, cache=True)
def _rule(img, Z, S, col, f):
    """S, a row a line, on the page: x y depth of one end, x y depth of the other, half its width there and there. f: pixels to a slope of one"""
    h, w = Z.shape
    for j in prange(h):
        for k in range(S.shape[0]):
            q = S[k]; pad = max(q[6], q[7]) + 1; y = j + .5
            if y < min(q[1], q[4]) - pad or y > max(q[1], q[4]) + pad: continue
            ux, uy = q[3] - q[0], q[4] - q[1]; L = math.sqrt(ux * ux + uy * uy) + 1e-9; ux /= L; uy /= L; a, b = min(q[0], q[3]) - pad, max(q[0], q[3]) + pad
            if abs(uy) > 1e-3: x = q[0] + (y - q[1]) * ux / uy; a, b = max(a, x - pad / abs(uy) - 1), min(b, x + pad / abs(uy) + 1)
            for i in range(max(int(a), 0), min(int(b) + 1, w)):
                x = i + .5; s = clamp(((x - q[0]) * ux + (y - q[1]) * uy) / L, 0., 1.); r = q[6] + (q[7] - q[6]) * s; e = clamp(r - ln(x - q[0] - ux * L * s, y - q[1] - uy * L * s, 0.) + .5, 0., 1.) * min(1., 2 * r)
                if e <= 0: continue
                d = 1 / (1 / q[2] + (1 / q[5] - 1 / q[2]) * s) * math.sqrt(1 + ((x - w / 2) / f) ** 2 + ((y - h / 2) / f) ** 2)
                if d > Z[j, i]: continue
                for c in range(3): img[j, i, c] = img[j, i, c] * (1 - e) + col[c] * e
def rule(img, Z, cam, lines, reg=14):
    """straight ruled lines in the air, over a page already cut (linear, any size), hidden by whatever is nearer. lines: (from, to, its width there, and there), in metres and in pixels of a page 1920 wide"""
    h, w = Z.shape; k = w / 1920 / 2; g = lambda p: (*project(cam, p, w, h), (np.asarray(p, float) - cam.eye) @ cam.f)
    if len(lines): _rule(img, Z, np.array([[*g(p), *g(q), a * k, b * k] for p, q, a, b in lines], float), burin.LIN[reg], w * cam.mm / 36.)
    return img
def fan(cam, at, aim, half, n, reach, up=(0, 0, 0), wide=3.2):
    """n lines for rule(), from a light at `at`, spread `half` degrees to either side of `aim` in the plane that faces us. up: half the height of the slot they come out of. reach(d, k): how long the k-th is, in the direction d, and how wide at its end"""
    a = np.asarray(aim, float); a = a / np.linalg.norm(a); b = np.cross(a, at - cam.eye); b /= np.linalg.norm(b); up = np.asarray(up, float); up = up if up @ b >= 0 else -up; L = []
    for k in range(n): v = 2 * k / (n - 1) - 1; q = math.radians(half) * v; d = a * math.cos(q) + b * math.sin(q); r, e = reach(d, k); L.append((at + up * v, at + up * v + d * r, wide, e))
    return L
@njit(fastmath=True, cache=True)
def shaded(px, py, pz, x, y, z, B, more):
    """does one of these capsules stand between p and (x, y, z)"""
    for k in range(B.shape[0]):
        b = B[k]; d, s, r = pass_by(px, py, pz, x, y, z, b[0], b[1], b[2], b[3], b[4], b[5])
        if d < b[6] + (b[7] - b[6]) * r + more: return True
    return False
def project(cam, p, W, H): v = np.asarray(p, float) - cam.eye; d = v @ cam.f; f = W * cam.mm / 36.; return W / 2 + f * (v @ cam.r) / d, H / 2 - f * (v @ cam.u) / d
def black(im):
    """how much of a picture is the darkest register, or nearly"""
    return float((im.astype(int).sum(2) < 60).mean())
