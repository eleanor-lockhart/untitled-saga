"""The window. W1: the sun goes, and because it goes the stars come out. W2: who they are. D6: the same hand on a different wall.
   film.py bake   hangs the clothes (about 10 s a pose)"""
import sys, math, pathlib
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / 'common'), str(HERE)]
import numpy as np, cv2
from numba import njit, prange
import cast, burin
from burin import Cam, light, LIN, ln, clamp, vn, h2
from clock import cue, lung, FACE, PALM
import clock
from tools import *
import hand as HN
from props import handlamp
def unit(v): v = np.asarray(v, float); return v / np.linalg.norm(v)
def sms(a, b, x): q = np.clip((x - a) / (b - a), 0, 1); return q * q * (3 - 2 * q)                      # sm, for arrays
# ------------------------------------------------------------------ any distance field, in a corner of the picture: the hand
@njit(fastmath=True)
def hand_sc(x, y, z, P): d, m = HN.hand(x, y, z, P); return d * .9, m
@njit(parallel=True, fastmath=True)
def trace_in(X0, Y0, w, h, W, H, C, P, L, amb, eps, far, rim):
    """burin.trace of the hand, for the w x h samples from X0, Y0 on. Shadows from the hand alone"""
    M = np.full((h, w), -1, np.int16); T = np.zeros((h, w, 1 + L.shape[0]), np.float32); F = np.zeros((h, w), np.float32); Z = np.full((h, w), 1e9, np.float32)
    for jj in prange(h):
        for ii in range(w):
            i, j = ii + X0, jj + Y0; sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t = .05; m = -1
            for _ in range(120):
                d, mm = hand_sc(C[0] + dx * t, C[1] + dy * t, C[2] + dz * t, P)
                if d < eps * t + 1e-5: m = mm; break
                t += d
                if t > far: break
            if m < 0: continue
            x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = max(2.5e-4, t * eps * 1.5); a = hand_sc(x + e, y - e, z - e, P)[0]; b = hand_sc(x - e, y - e, z + e, P)[0]; c = hand_sc(x - e, y + e, z - e, P)[0]; g = hand_sc(x + e, y + e, z + e, P)[0]
            nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n; oc = 0.; w_ = 1.
            for q in range(1, 5): hh = .006 * q; oc += max(hh - hand_sc(x + nx * hh, y + ny * hh, z + nz * hh, P)[0], 0.) / hh * w_; w_ *= .6
            ao = clamp(1 - .45 * oc, .15, 1.); T[jj, ii, 0] = ao * (.65 + .35 * nz); ox, oy, oz = x + nx * e * 3, y + ny * e * 3, z + nz * e * 3
            for l in range(L.shape[0]):
                q = L[l]; at = 1.; D = .4
                if q[0] == 0: lx, ly, lz = q[1], q[2], q[3]
                else: lx, ly, lz = q[1] - x, q[2] - y, q[3] - z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D; at = 1. / (1. + (D / q[6]) ** 2)
                nl = (nx * lx + ny * ly + nz * lz + .08) / 1.08
                if nl <= 0: continue
                sh = 1.; s = .003
                for _ in range(40):
                    if s > min(D, .22): break
                    d = hand_sc(ox + lx * s, oy + ly * s, oz + lz * s, P)[0]
                    if d < .0003: sh = 0.; break
                    sh = min(sh, 14 * d / s); s += max(d, .002)
                T[jj, ii, 1 + l] = q[4] * at * nl * sh * (.5 + .5 * ao)
            if rim > 0: T[jj, ii, 1] += L[0, 4] * rim * clamp((.62 - abs(nx * dx + ny * dy + nz * dz)) / .45, 0., 1.)                       # a light behind it shines through the edges of fingers
            M[jj, ii] = m; Z[jj, ii] = t; F[jj, ii] = HN.hand_phase(x, y, z, nx, ny, nz, m, P)
    return M, T, F, Z
HANDR = np.zeros((192, 8), np.int64); HANDN = np.full(192, 2, np.int64)
def _put(k, r): HANDR[k, :len(r)] = r; HANDN[k] = len(r)
for m_ in range(5):
    _put(m_, HN.COLD[m_]); _put(32 + m_, HN.WARM[m_]); _put(64 + m_, {0: [1, 2, 3, 14, 14, 15], 1: [2, 3, 14, 14, 15], 4: [2, 3, 14, 14]}.get(m_, HN.WARM[m_])); _put(128 + m_, [1, 2, 3, 3] if m_ != 2 else [0, 1, 1, 2]); _put(96 + m_, [0, 1, 2, 13])
HANDR1, HANDN1 = HANDR.copy(), HANDN.copy(); HANDR1[32, :5] = (1, 2, 13, 14, 14); HANDN1[32] = 5; HANDR1[33, :4] = HANDR1[36, :4] = (2, 13, 14, 14); HANDN1[33] = HANDN1[36] = 4; HANDR1[34, :6] = (0, 1, 2, 13, 14, 14); HANDN1[34] = 6                      # W1 only: the sunset goes through magenta
HANDR6, HANDN6 = HANDR.copy(), HANDN.copy(); HANDR6[34, :5] = (0, 1, 2, 14, 14); HANDR6[66, :5] = (0, 1, 2, 14, 15); HANDN6[34] = HANDN6[66] = 5; HANDR6[130, :4] = (0, 1, 2, 3); HANDN6[130] = 4                                      # the wrapped hand that holds the lamp in D6: its cloth takes the lamp's light
def hand_layer(cam, W, H, P, lights, amb=.16, ss=2, pitch=None, rim=0., dusk=False, white=0., table=None):
    """the hand by itself -> the same kind of thing cast.person gives (img, M, Z). white: how much the blood is pressed out of what touches"""
    w, h = W * ss, H * ss; C = cam.row(); c = HN._world(P, P[26:29]); r = P[29] * P[12] * 1.05; q = c - cam.eye; f = q @ cam.f; k = cam.mm / 36 * w; cx, cy, R = w / 2 + q @ cam.r / f * k, h / 2 - q @ cam.u / f * k, r / max(f - r, .05) * k
    X0, X1, Y0, Y1 = max(int(cx - R), 0), min(int(cx + R) + 1, w), max(int(cy - R), 0), min(int(cy + R) + 1, h); L = cast.Layer(); L.ss = ss; L.img = np.zeros((h, w, 3), np.float32); L.M = np.full((h, w), -1, np.int16); L.Z = np.full((h, w), 1e9, np.float32)
    if X1 <= X0 or Y1 <= Y0: return L
    M, T, F, Z = trace_in(X0, Y0, X1 - X0, Y1 - Y0, w, h, C, P, np.array(lights, float).reshape(-1, 14), amb, .5 / C[12] / w, f + r, rim); fam = np.zeros((*M.shape, 6), np.float32)
    for l, q in enumerate(lights): fam[..., cast.FAM.get(int(q[5]), 0)] += T[..., 1 + l]
    s = np.sort(fam, -1); a = fam.argmax(-1); tone = np.maximum(T[..., 0] * amb + s[..., -1] - .85 * s[..., -2], 0).astype(np.float32); a[s[..., -1] < .02] = 0
    if white > 0: tone[M == HN.TOUCH] *= 1 + 1.1 * white
    M2 = np.where(M >= 0, M + 32 * a, -1).astype(np.int64); L.img[Y0:Y1, X0:X1] = burin.engrave(M2, tone, F, np.full(M.shape, -1, np.int8), table[0] if table else HANDR1 if dusk else HANDR, table[1] if table else HANDN1 if dusk else HANDN, np.ones(192, np.int64), (pitch or 6.5 * H / 1080) * ss, .08, LIN); L.M[Y0:Y1, X0:X1] = M; L.Z[Y0:Y1, X0:X1] = Z; return L

# ------------------------------------------------------------------ W1
WIN = (-.45, 1.66, 4.65, 1.58, .75)                                                    # the window in the wall y = 0: middle x, z, half width, half height, the radius of its corners
DEEP = .30                                                                             # how thick the wall is
STAND_AT = (0., -.535, 0.); HEAD1 = 146.                                                # where they stand; which way the camera looks
def cam1(t):
    """a slow push on ones, toward them"""
    u = sm(-3., 13., t); a = math.radians(HEAD1); f, r = np.array([math.cos(a), math.sin(a), 0]), np.array([math.sin(a), -math.cos(a), 0]); D = 5.55 - .90 * u; e = np.array(STAND_AT) - f * D - r * (-.212 * D) + (0, 0, 1.12); return Cam(e, e + f + (0, 0, .012), 33)
SUNWARD = unit((.24, 1., .19))                                                        # what falls on them comes square through the glass: the whole band is the lamp, not only the sun
def dusk(t):
    """the edge of the dark climbing over everything inside, metres above the floor: at their feet a second before the sun goes, at their eyes as it goes"""
    return mix(-.25, 2.02, np.clip((t - cue('sun_gone') + 1.35) / 1.40, 0, 1))
LIMB = (1.02, -2.42, 2.25)                                                             # the planet's edge: a circle, in heights of the picture from its middle
SUNX = .44
@njit(parallel=True, fastmath=True)
def outside(W, H, thick, high, sun, sunk):
    """by place on the page, since the camera only ever travels: tone index of the sky, its line, what is planet"""
    I = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); M = np.zeros((H, W), np.int16); cx, cy, r = 1.02, -2.42, 2.25; sx = SUNX; sy = cy + math.sqrt(r * r - (sx - cx) ** 2); nx, ny = (sx - cx) / r, (sy - cy) / r
    q0 = np.array([0., .30, .46, .56, .95, 1.75, 3.0, 5.0, 9.]); i0 = np.array([5.4, 4.75, 4.1, 3.35, 2.95, 2.0, 1.25, .75, .35])
    for j in prange(H):
        for i in range(W):
            x, y = (i + .5 - W / 2) / H, (H / 2 - j - .5) / H; d = math.hypot(x - cx, y - cy); h = d - r; s = math.hypot(x - sx, y - sy); al = math.atan2(x - cx, y - cy) * r
            if h > 0:
                near = math.exp(-(s / .62) ** 2); th = thick * (.34 + .66 * near); w = h + .010 * vn(al * 4.2 + 3, h * 34) * (1 + 3 * h); q = w / th; k = 7
                for a in range(8):
                    if q < q0[a + 1]: k = a; break
                u = min((q - q0[k]) / (q0[k + 1] - q0[k]), 1.); v = (i0[k] * (1 - u) + i0[k + 1] * u) * high; v += sun * 1.1 * math.exp(-(s / .10) ** 2); I[j, i] = v; F[j, i] = h * 260 + .3 * math.sin(al * 9)
                a = math.hypot(x - sx + nx * sunk, y - sy + ny * sunk)
                if sun > 0 and a < .052: M[j, i] = 2
            else: M[j, i] = 1; I[j, i] = high * (2.6 * math.exp(h / (.0045 + .003 * math.exp(-(s / .5) ** 2))) + .9 * math.exp(h / .16)) * (.45 + .55 * math.exp(-(s / .8) ** 2)) + .12; F[j, i] = h * 200 + .8 * vn(al * 3, h * 9)
    return I, F, M
@njit(fastmath=True)
def rrect(x, z, hw, hh, r): a, b = abs(x) - hw + r, abs(z) - hh + r; return math.hypot(max(a, 0.), max(b, 0.)) + min(max(a, b), 0.) - r
WALL, REVEAL, FLOOR, LIP = 1, 2, 3, 4
@njit(parallel=True, fastmath=True)
def room(W, H, C, S, B, sun, line, away, glow, cold):
    """the dark platform and the thick wall with one hole in it -> material (-1: outside), tone, line, distance. S: where the light comes from; B: the body as capsules, for its shadow; away: how far from the wall the light on the floor now begins (the sill's shadow, running out as the sun sinks)"""
    M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); Z = np.full((H, W), 1e9, np.float32); wx, wz, hw, hh, r = WIN; n = ln(S[1], -S[0], 0.); ax, ay = S[1] / n, -S[0] / n; bx, by, bz = -ay * S[2], ax * S[2], ay * S[0] - ax * S[1]      # two axes across the light
    if bz < 0: bx = -bx; by = -by; bz = -bz
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n
            t = -C[1] / dy if dy > 1e-6 else 1e9; tf = -C[2] / dz if dz < -1e-6 else 1e9
            if tf < t:
                x, y = C[0] + dx * tf, C[1] + dy * tf; M[j, i] = FLOOR; Z[j, i] = tf; F[j, i] = y * 30
                g = 0.; t2 = -y / dy if dy > 1e-6 else 1e9; X, Zz = x + dx * t2, -dz * t2; q = rrect(X - wx, Zz - wz, hw, hh, r); g = clamp(-q / 2.2, 0., 1.) * math.exp(-t2 / 5.) if t2 < 1e8 else 0.                  # what the polished floor sees: the window, upside down
                s = -y / S[1]; q = rrect(x + S[0] * s - wx, S[2] * s - wz, hw, hh, r); lit = clamp(.5 - q / (.02 + .05 * s), 0., 1.); sh = 1.; u, v = x * ax + y * ay, x * bx + y * by
                for k in range(B.shape[0]):
                    a0, a1, c0, c1 = B[k, 0] * ax + B[k, 1] * ay, B[k, 0] * bx + B[k, 1] * by + B[k, 2] * bz, B[k, 3] * ax + B[k, 4] * ay, B[k, 3] * bx + B[k, 4] * by + B[k, 5] * bz; ux, uy = c0 - a0, c1 - a1; h = clamp(((u - a0) * ux + (v - a1) * uy) / (ux * ux + uy * uy + 1e-9), 0., 1.); D = (B[k, 0] + (B[k, 3] - B[k, 0]) * h - x) * S[0] + (B[k, 1] + (B[k, 4] - B[k, 1]) * h - y) * S[1]
                    if D < 0: continue
                    d = math.hypot(u - a0 - ux * h, v - a1 - uy * h) - B[k, 6] - (B[k, 7] - B[k, 6]) * h; sh = min(sh, clamp(.5 + d / (.012 + .030 * D), 0., 1.))
                T[j, i] = .07 + (glow * .30 + cold * .16) * g + sun * .50 * lit * sh * math.exp(y / 3.2) * clamp((-y - away) / (.10 + .12 * away) + .5, 0., 1.); continue
            if t > 1e8: M[j, i] = WALL; T[j, i] = .05; Z[j, i] = 30.; continue
            x, z = C[0] + dx * t, C[2] + dz * t; q = rrect(x - wx, z - wz, hw, hh, r)
            if q >= 0:
                M[j, i] = WALL; Z[j, i] = t; F[j, i] = q * 30; T[j, i] = .16 * math.exp(-q / .8) + .05
                if q < .06: M[j, i] = LIP; T[j, i] = .20 + .25 * glow; F[j, i] = q * 90
                continue
            for _ in range(60):                                                          # down the thickness of the wall
                if t * dy + C[1] > DEEP: break
                q = rrect(C[0] + dx * t - wx, C[2] + dz * t - wz, hw, hh, r)
                if q > -.0015:
                    x, z = C[0] + dx * t, C[2] + dz * t; e = .002; gx = rrect(x + e - wx, z - wz, hw, hh, r) - rrect(x - e - wx, z - wz, hw, hh, r); g = -gx / .004; y = (C[1] + dy * t) / DEEP
                    M[j, i] = REVEAL; Z[j, i] = t; F[j, i] = (C[1] + dy * t) * 60; T[j, i] = .08 + sun * max(g, .25) * .95 * y * y * clamp((z - line) / .2 + .5, 0., 1.) + (glow * .26 + cold * .10) * (.3 + .7 * y); break
                t += max(-q, .002) * .98
    return M, T, F, Z
STARS1 = None
def stars1():
    """where each star is (heights from the middle), how big, when it comes. One, then a few, then all of them"""
    global STARS1
    if STARS1 is None:
        g = np.random.default_rng(11); n = 520; x, y = g.uniform(-.55, .92, n), g.uniform(-.40, .52, n); cx, cy, r = LIMB; h = np.hypot(x - cx, y - cy) - r; k = h > .03; x, y, h = x[k], y[k], h[k]; b = g.random(len(x)) ** 4.5; s = .8 + 1.9 * b; t0, t1 = cue('first_star'), cue('stars_full')
        when = t0 + .9 + (t1 - t0 - 1.1) * np.clip(.62 * (1 - b) ** .8 + .30 * np.exp(-h / .25) + .12 * g.random(len(x)), 0, 1); STARS1 = np.column_stack([x, y, s, when]); STARS1 = np.vstack([[-.055, .300, 3.8, t0], [.62, .345, 2.9, t0 + .70], [.055, .095, 2.8, t0 + 1.0], [.71, .055, 2.6, t0 + 1.25], [-.26, .425, 2.5, t0 + 1.45], STARS1])
    return STARS1
def dot(img, ok, x, y, r, reg):
    h, w = ok.shape; R = int(r + 2); i0, j0 = int(x), int(y)
    if not (R < i0 < w - R and R < j0 < h - R): return
    jj, ii = np.mgrid[j0 - R:j0 + R + 1, i0 - R:i0 + R + 1]; a = np.clip(r - np.hypot(ii + .5 - x, jj + .5 - y) + .5, 0, 1) * ok[j0 - R:j0 + R + 1, i0 - R:i0 + R + 1]; img[jj, ii] = img[jj, ii] * (1 - a[..., None]) + LIN[reg] * a[..., None]
VP1 = (.40, -.150)                                                                      # every row of cargo runs to this point of the page, beside the sun
ROWS1 = [(.02, .47, 270), (.27, .52, 250), (.52, .52, 260), (.84, .36, 280)]                # where each row starts: its place on the page (heights from the middle), metres away
def pods(img, ok, W, H, mm, sun, t):
    """the yard, far off: long straight rows of the same box. The side toward the sun is orange, and goes out from the lowest up"""
    f = mm / 36 * W; k = mm / 36 * W / H; d = np.array([VP1[0] / k, VP1[1] / k, 1.]); d /= np.linalg.norm(d); r = np.array([d[2], 0, -d[0]]); r /= np.linalg.norm(r); u = np.cross(d, r) if np.cross(d, r)[1] > 0 else -np.cross(d, r); o = []; line = mix(-.35, .55, np.clip((t - cue('sun_gone') + 1.0) / 1.0, 0, 1))
    for a, (x, y, z) in enumerate(ROWS1):
        for n in range(44): o.append((np.array([x / k * z, y / k * z, z]) + d * 17. * n, a, n))
    for c, a, n in sorted(o, key=lambda q: -q[0][2]):
        A = [r * 1.9, u * 1.9, d * 5.2]
        for ax, sg, day, night in ((2, -1, 1, 1), (1, -1, 3, 2), (0, 1, 14, 2)):              # the near end, the underside, the side to the sun
            nm = A[ax] * sg; q0, q1 = A[(ax + 1) % 3], A[(ax + 2) % 3]; m = c + nm
            if nm @ m > 0: continue
            q = np.array([m + q0 + q1, m + q0 - q1, m - q0 - q1, m - q0 + q1]); P = np.column_stack([W / 2 + q[:, 0] / q[:, 2] * f, H / 2 - q[:, 1] / q[:, 2] * f]); y = .5 - P[:, 1].mean() / H; reg = day if y > line and sun > 0 else night
            x0, y0 = np.floor(P.min(0)).astype(int) - 1; x1, y1 = np.ceil(P.max(0)).astype(int) + 2; x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            if x1 - x0 < 1 or y1 - y0 < 1: continue
            K = np.zeros((y1 - y0, x1 - x0), np.uint8); cv2.fillConvexPoly(K, np.round((P - (x0, y0)) * 16).astype(np.int32), 1, shift=4); K = (K > 0) & ok[y0:y1, x0:x1]; img[y0:y1, x0:x1][K] = LIN[reg]
SKYR = np.zeros((8, 8), np.int64); SKYN = np.full(8, 2, np.int64)
for k_, r_ in {0: [0, 1, 2, 3, 13, 14, 14], 1: [0, 1, 2, 14], 2: [10, 10]}.items(): SKYR[k_, :len(r_)] = r_; SKYN[k_] = len(r_)
ROOMR = np.zeros((8, 8), np.int64); ROOMN = np.full(8, 2, np.int64)
for k_, r_ in {WALL: [0, 0, 1, 1], REVEAL: [0, 1, 2, 3, 13, 13], FLOOR: [0, 0, 1, 2, 2, 13, 14], LIP: [0, 1, 2, 3]}.items(): ROOMR[k_, :len(r_)] = r_; ROOMN[k_] = len(r_)
def _dusk_ramps():
    """W1 only: orange comes out of violet through magenta; the stars' light is slate, then one line of pale"""
    warm, cold = {}, {}
    for m in cast.RAMPS[0]:
        if m in (cast.SEAM, cast.SLOT, cast.LASH, cast.PUPILM, cast.CATCH) or cast.CL + 10 <= m < cast.CL + 20: continue
        o = m in (cast.ORING, cast.CL + cast.SLEEVER, cast.CL + cast.BLANKET); warm[m] = [0, 2, 13, 14, 14, 14] if o else [0, 1, 2, 13, 14, 14]; cold[m] = [0, 1, 2, 2, 8] if o else [0, 1, 2, 8, 9]
    warm[cast.PLATE] = [1, 2, 3, 13, 14, 14]; cold[cast.PLATE] = [1, 2, 8, 9, 10]; warm[cast.HANDRM] = [0, 1, 2, 13, 14, 14]; cold[cast.HANDRM] = [0, 1, 2, 8, 8]; return {0: cold, 1: warm}
RAMPS1 = _dusk_ramps()
def body(L):
    """them as a few capsules, in the world: for a shadow -> n x 8: from, to, radius there, radius here"""
    j = lambda i: L.R.T @ L.P[i:i + 3] + L.at; c = cast; pel, c7, hed = j(c.PEL), j(c.C7), j(c.HED); o = [(hed, hed + (0, 0, .05), .135, .125), (c7 - (0, 0, .10), c7 + (0, 0, .03), .19, .12), (pel, c7 - (0, 0, .12), .17, .185), (pel - (0, 0, .16), pel, .185, .17)]
    for q in ((c.HIPR, c.KNR, .10, .08), (c.KNR, c.ANR, .085, .075), (c.HIPL, c.KNL, .10, .08), (c.KNL, c.ANL, .085, .075), (c.SHR, c.ELR, .07, .06), (c.ELR, c.WRR, .06, .045), (c.SHL, c.ELL, .07, .06), (c.ELL, c.WRL, .06, .045)): o.append((j(q[0]), j(q[1]), q[2], q[3]))
    return np.array([[*a, *b, r0, r1] for a, b, r0, r1 in o])
def contour(L, px, parts, reg, front=False):
    """one engraved line along the upper edge (or the front edge, toward screen right) of some of what they wear, px samples thick"""
    k = int(px); a = px - k; on = L.M >= 0; m = np.isin(L.M, parts)
    for n, w in ((k, 1.), (k + 1, a)):
        if n < 1 or w <= 0: continue
        far = np.ones_like(on)
        if front: far[:, :-n] = ~on[:, n:]
        else: far[n:] = ~on[:-n]
        e = m & far; L.img[e] = L.img[e] * (1 - w) + LIN[reg] * w
OPEN1 = HN.shape((11, 2.5, -6, -16), ((13, 17, 8), (17, 21, 9), (20, 24, 11), (23, 26, 12)), (42, 10, 40, 8, 6))                   # a hand with nothing in it and nothing to do
def W1(t, W, H, ss=2):
    w, h = W * ss, H * ss; cam = cam1(t); t2 = two(t); gone = cue('sun_gone'); sink = sm(-1.5, gone, t); sun = 1 - sm(gone - .05, gone + .05, t); disc = 1 - sm(gone - .5, gone, t); glow = 1 - sm(gone - .6, gone + 3.2, t); star = sm(gone + .2, cue('stars_full'), t); up = sm(cue('light_up'), cue('light_up') + 1.3, t); pt = 6.5 * H / 1080 * ss; line = dusk(t)
    I, F, M = outside(w, h, .052 + .125 * glow, .50 + .50 * glow, disc, .072 * sink - .020); n = SKYN[M]; img = burin.engrave(M.astype(np.int64), np.clip(I / (n - 1), 0, 1).astype(np.float32), F, np.full((h, w), -1, np.int8), SKYR, SKYN, np.ones(8, np.int64), pt, .08, LIN)
    sky = M == 0
    for x, y, s, a in stars1():
        k = sm(a, a + .35, t)
        if k > 0: dot(img, sky, w / 2 + x * h, h / 2 - y * h, s * k * h / 1080 * 1.15, 10 if s > 1.5 else 9)
    pods(img, np.ones((h, w), bool), w, h, cam.mm, sun, t)
    # them: the sunset's edge down the front of them; what is left of the sky behind it; then the stars, on the same edges
    a = math.radians(HEAD1); f, r = np.array([math.cos(a), math.sin(a), 0]), np.array([math.sin(a), -math.cos(a), 0]); L = [light(0, unit(r * .92 + f * .24 + (0, 0, .10)), 1.55 * sun + .0001, 14), light(0, unit(-f * .8 - r * .45 + (0, 0, .5)), .34 + .06 * star, 3), light(0, unit(r * .84 + f * .46 + (0, 0, .30)), 1.05 * star + .0001, -1), light(0, unit(f * .62 + r * .12 + (0, 0, .95)), 1.00 * star + .0001, -1)]
    gate = lambda k, X, Y, Q: sms(line - .10, line + .10, Q) if k == 0 else 1. if k == 1 else .30 + .70 * sms(.5, 1.35, Q)
    nod = 11 * sm(cue('head_lifts'), cue('head_lifts') + 1.1, t2); P = cast.person(cam, W, H, pose='WINDOW', at=STAND_AT, look=(-16, nod - 3, 0), open=.6, breath=lung('W1', t2), lights=L, gate=gate, ramps=RAMPS1, amb=.17, hands=(None, None), soft=.22, ss=ss)
    q = h / 1440 * sm(.15, .7, star); contour(P, 2.4 * q, (cast.CAPM, cast.BANDM, cast.PLATE, cast.ORING, cast.SLOT, cast.RIMG, cast.CL + cast.SCARF, cast.CL + cast.SLEEVER, cast.CL + cast.JACKET), 8, True); contour(P, 1.6 * q, (cast.PLATE, cast.BANDM), 9, True)
    contour(P, 2.0 * h / 1440 * sm(.15, .7, star) * 1.3, (cast.CL + cast.SLEEVEL, cast.CL + 10 + cast.SLEEVEL, cast.CL + 20 + cast.SLEEVEL), 9)
    MR, TR, FR, Z = room(w, h, cam.row(), SUNWARD, body(P), sun, line, .30 + 9. * sm(gone - 1.55, gone - .70, t) ** 1.6, glow, star); k = MR >= 0; q = burin.engrave(np.where(k, MR, -1).astype(np.int64), TR, FR, np.full((h, w), -1, np.int8), ROOMR, ROOMN, np.ones(8, np.int64), pt, .08, LIN); img[k] = q[k]; img, Z = cast.over(img, Z, P)
    lit = lambda z: [light(0, l[1:4], l[4] * (float(sm(line - .1, line + .1, z)) if l[5] == 14 else 1), l[5]) for l in ([L[2], L[3], L[1]] if sun < .5 else L[:2])]
    c = P.joint('handr'); hp = HN.pose(at=c, f=(-.06, .20, -1), n=(-1, -.10, .04), shape=OPEN1, wrap=1., scale=1.06, fore=P.joint('elbowr') - c, forelen=.10); img, Z = cast.over(img, Z, hand_layer(cam, W, H, hp, lit(c[2] - .08), amb=.17, ss=ss, dusk=True))                  # hanging open, with nothing in it
    c = P.joint('handl'); hp = HN.pose(**HN.on_wall((c[0], 0., c[2] + .056), (0, -1, 0), (.10, 0, 1), right=False), fore=P.joint('elbowl') - c, forelen=.12); img, Z = cast.over(img, Z, hand_layer(cam, W, H, hp, lit(c[2]), amb=.14, ss=ss, rim=.75, dusk=True)); return burin.down(img * up ** 2.2, ss)

# ------------------------------------------------------------------ W2 and D6: one camera, one composition
MASK_AT = np.array([0., 0., 1.70]); FAR2, WIDE2 = 2.0, .560                            # the middle of the mask in the world; how far off the camera is; how wide the frame is there
EYE2 = MASK_AT + np.array([(FACE[0] - .5) * WIDE2, FAR2, (FACE[1] - .5) * WIDE2 * 9 / 16]); CAM2 = Cam(EYE2, EYE2 + np.array([0, -1., 0]), 36 * FAR2 / WIDE2)       # they face +y, toward it; screen right is -x
def at_frame(x, y, depth): k = WIDE2 / FAR2 * (EYE2[1] - depth); return np.array([EYE2[0] - (x - .5) * k, depth, EYE2[2] - (y - .5) * k * 9 / 16])                # the point of the plane y = depth that is seen at (x, y)
GLASS = .205                                                                            # the glass, this far in front of the mask
def person2(palm, out, up, yaw, look, base):
    """this body with its mask at MASK_AT when it looks `look`, and its left palm flat at `palm` on something that faces `out` -> pose for the clothes, where the feet go, how the hand lies"""
    a = math.radians(yaw) + math.pi; c, s = math.cos(a), math.sin(a); R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.]])                                                        # from the world's axes to theirs
    P = cast.bones(**{**cast.EASY, **base}); l = base['look']; piv = P[cast.C7:cast.C7 + 3] + np.array([0, 0, .05]); A0 = P[cast.HM:cast.HM + 9].reshape(3, 3); A1 = cast._axes(l[0] + look[0], l[1] + look[1], l[2] + look[2]); q = P[cast.HED:cast.HED + 3] - piv; hd = piv + (A1.T @ A0 @ q) * .55 + q * .45
    at = MASK_AT - R.T @ (hd + cast.SK * (A1[1] * .72 - A1[2] * .16)); k = HN.on_wall(palm, out, up, right=False); r3 = lambda v: tuple(round(float(x), 3) for x in v)
    return {**base, 'wl': r3(R @ (k['at'] - at)), 'handl': dict(f=r3(R @ k['f']), n=r3(R @ k['n']), curl=(.02, .03, .02), step=0.)}, at, k
BASE2 = {**cast.POSES['STAND'], 'pc': (0, -.03, .966), 'pel': (0, -6, 0), 'che': (4, 11, 3), 'neck': (0, 22, -2), 'look': (0, -2, -2), 'polel': (.55, .25, -1.), 'shl': (0, -.02, .015)}
YAW2, LOOK2 = 13., (11, 4, 0)
PALM2 = at_frame(*PALM, MASK_AT[1] + GLASS); POSE_W2, BODY2, KW2 = person2(PALM2, (0, -1, 0), (-.10, 0, 1), YAW2, LOOK2, BASE2)
# D6: the wall is pale and flat and comes toward us from behind them to the right edge. The palm is at the same place on the page
WALLN = np.array([.60, .80, 0.]); PALM6 = at_frame(*PALM, MASK_AT[1] - .17); POSE_D6, BODY6, KW6 = person2(PALM6, WALLN, (-.06, .08, 1), YAW2, LOOK2, {**BASE2, 'che': (10, 11, 3), 'polel': (.20, -.60, -1.)})
STARS2 = None
def starry(u, v, dx, dy, dz, least=0.):
    """a few stars, by direction, for the glass of the lenses"""
    global STARS2
    if STARS2 is None: g = np.random.default_rng(3); a = g.normal(0, 1, (110, 3)); STARS2 = (a / np.linalg.norm(a, axis=1, keepdims=True)).astype(np.float32), g.random(110) ** 3
    q = np.column_stack([dx, dy, dz]).astype(np.float32); o = np.zeros(len(q), np.float32)
    for (p, b) in zip(*STARS2):
        if b >= least: o = np.maximum(o, (q @ p > 1 - (.00006 + .0007 * b)))
    return o
def level(shape, off, into):
    """the same fingers, each bent at its root until its pad lies `into` metres inside the glass, with the hand `off` metres further from it than it was"""
    sh = {k: np.array(v, float) for k, v in shape.items()}
    for i, q in enumerate(np.broadcast_to(into, 5)):
        def deep(x):
            if i < 4: sh['curl'][i][0] = x
            else: sh['thumb'][1] = x
            return HN.where(HN.pose(f=(0, 1, 0), n=(0, 0, 1), shape=sh), i, 'pad')[2] - HN.PRESS - off - q
        lo, hi = -25., 45.
        for _ in range(24): m = (lo + hi) / 2; lo, hi = (m, hi) if deep(m) < 0 else (lo, m)
        deep((lo + hi) / 2)
    return sh, off
FLAT2 = level(HN.FLAT, 0., (.0016, .0016, .0016, .0014, .0006)); LOOSE2 = level(HN.shape((8, .5, -5.5, -14), ((0, 7, 4), (0, 8, 4), (0, 8, 5), (0, 9, 6)), (42, 2, 46, 10, 2)), .0010, (.0008, .0010, .0008, .0006, .0))
SPLAY2 = level(HN.shape((16, 4.5, -10, -25), ((0, -5, -3), (0, -5, -3), (0, -5, -3), (0, -4, -3)), (58, .5, 50, -3, -14)), -.0006, (.0036, .0036, .0036, .0032, .0022)); CLING2 = level(HN.shape((8, 1, -5, -12), ((0, 24, 15), (0, 26, 15), (0, 26, 16), (0, 26, 18)), (43, 8, 50, 22, 16)), .0075, (.0026, .0028, .0026, .0022, .0014))
def hold(kw, t, *ks):
    """((second, (shape, how far off), white), ...) -> keywords for HN.pose, white"""
    k = max(sum(t >= q[0] for q in ks) - 1, 0); (a, (s0, o0), w0), (b, (s1, o1), w1) = ks[k], ks[min(k + 1, len(ks) - 1)]; u = sm(a, b, t) if b > a else 0.; off = mix(o0, o1, u); return {**kw, 'shape': HN.blend(s0, s1, u), 'at': np.asarray(kw['at'], float) - np.asarray(kw['n'], float) * off, 'press': HN.PRESS + off}, mix(w0, w1, u)
def starts(i):
    """the first drawing of each piece the cut uses, in seconds of the shot: on twos, so a cut on an odd frame has its new face one frame early and never one late"""
    return [round(a * 24) // 2 / 12 for _, a, *_ in clock.uses(i)]
def in_glass(L, k=.8):
    """the stars in the lenses: gone where a lit eye is, few on the lit skin round it, all of them on the dark glass"""
    for j, i, *q in cast.glass(L):
        m = L.M[j, i]; eye = (m == cast.LIDM) | (m == cast.LASH) | (m == cast.CATCH) | ((m >= cast.WHITEM) & (m <= cast.PUPILM)); a = np.where(eye, 0., np.where(m == cast.SKINM, starry(*q, .72), starry(*q)))
        a = (np.clip(a, 0, 1) * k)[:, None].astype(np.float32); L.img[j, i] = L.img[j, i] * (1 - a) + LIN[10] * a
HAND2 = at_frame(.775, .37, MASK_AT[1] + GLASS)                                         # where they look when they look at their own hand
def W2(t, W, H, ss=2):
    """each piece of it is another face. The eyes go first, then lids and brows, then the head, then the fingers"""
    t2 = two(t); li, sq, op_ = cue('lids'), cue('squeeze'), cue('opens_again'); A, B, C_, D = (starts('W2') + [9.] * 4)[1:5]; at_hand = t2 > op_ + .30
    # 1 tired, on the stars, and a heavy lid.  2 they open on nothing: loved.  3 afraid.  4 fighting it, then shut tight.  5 let go; open, bright; their own hand
    gaze = keys(t2, (0, (-.10, .86)), (.8, (-.10, .86)), (.9, (.12, .98)), (li, (.12, .92)), (A - .05, (.0, .1)), (A, (-.72, -.20)), (3.85, (-.74, -.10)), (3.95, (-.86, -.24)), (B - .05, (-.86, -.24)), (B, (-.30, .06)), (4.66, (-.30, .06)), (4.75, (.10, .04)), (4.92, (.10, .04)), (C_ - .08, (-.30, .06)), (C_, (-.55, -.80)), (sq, (-.55, -.85)), (D, (0, -.35)), (op_ + .30, (.10, -.22)))
    lids = keys(t2, (0, (.62, 0, 0)), (li, (.56, 0, 0)), (li + .30, (0, 0, 0)), (A - .05, (0, .0, 0)), (A, (.20, .030, .1)), (A + .30, (1.12, .066, .30)), (B - .06, (1.06, .072, .34)), (B, (1.34, -.034, 0)), (C_ - .06, (1.26, -.030, 0)), (C_, (.52, .024, .30)), (sq - .06, (.42, .032, .45)), (sq + .04, (0, .040, 1.)), (D - .06, (0, .036, 1.)), (D, (0, .0, 0)), (op_, (0, .0, 0)), (op_ + .25, (1.0, -.004, 0)), (8.0, (.96, .0, 0)))
    brow = keys(t2, (0, (.45, .0)), (li, (.40, -.006)), (A - .05, (.40, -.010)), (A, (.60, .012)), (B - .06, (.60, .026)), (B, (.35, .060)), (C_ - .06, (.45, .050)), (C_, (-.55, -.034)), (sq - .06, (-.65, -.040)), (sq + .06, (-1.0, -.060)), (D - .06, (-1.0, -.058)), (D, (.55, .0)), (op_, (.40, .0)), (op_ + .30, (.02, .010)), (8.6, (-.05, .006)))
    head = keys(t2, (0, (0, 5, 0, 0)), (li, (0, 5, 0, 0)), (A - .05, (0, 1, 1, 0)), (A, (-13, -6, 8, -.002)), (A + .6, (-14, -7, 12, -.004)), (B - .05, (-14, -7, 12, -.004)), (B, (-7, 4, 0, .008)), (B + .083, (-12, 7, -3, .012)), (B + .25, (-9, 4, -1, .008)), (C_ - .06, (-9, 4, -1, .008)), (C_, (-10, -5, -4, 0)), (sq - .06, (-10, -8, -4, -.004)), (sq + .11, (-6, -18, -5, -.024)), (D - .06, (-6, -18, -5, -.026)), (D, (0, -9, 3, -.010)), (op_ + .30, (1, -4, 2, -.002)), (op_ + .38, (1, -4, 2, -.002)), (op_ + .80, (12, 0, 0, .002)))
    hunch = 2.0 * keys(t2, (0, 0), (C_ - .06, 0), (C_, .35), (sq - .06, .4), (sq + .12, 1.), (D - .06, 1.), (D, .35), (op_ + .5, 0))                       # the shoulders come up round it
    kw, white = hold(KW2, t2, (0, FLAT2, .10), (A - .05, FLAT2, .10), (A, LOOSE2, .0), (B - .05, LOOSE2, .0), (B, (HN.blend(LOOSE2[0], SPLAY2[0], .6), .0), .8), (B + .083, SPLAY2, 1.), (C_ - .05, SPLAY2, .9), (C_, FLAT2, .4), (sq - .06, FLAT2, .4), (sq + .11, CLING2, 1.), (D - .05, CLING2, .9), (D, (HN.blend(CLING2[0], LOOSE2[0], .4), .0050), .5), (op_ + .6, LOOSE2, .0))
    lt = [light(0, (.55, .75, .60), .95, -1), light(0, (-.75, .62, -.35), .50, 14)]
    L = cast.person(CAM2, W, H, pose=POSE_W2, at=BODY2, yaw=YAW2, eyes=1.5 * (1 + 1.1 * lids[2] * (lids[0] < .3)), eyelight=1.3, seal=1, darn=False, glint=.022, brow=brow[0], lift=brow[1], lower=lids[1], tight=lids[2], wet=1 if t2 > op_ + .1 else 0, ramps={1: {cast.SKINM: [0, 1, 2, 2, 14], cast.LIDM: [0, 1, 2, 2, 14]}}, look=(LOOK2[0] + head[0], LOOK2[1] + head[1], head[2]), open=lids[0], gaze=gaze, eye_at=HAND2 if at_hand else None, breath=lung('W2', t2) + hunch, lights=lt, amb=.13, hands=('wrap', None), ss=ss, shake=(0, head[3]))
    img = np.zeros_like(L.img) + LIN[0]; Z = np.full(L.Z.shape, 1e9, np.float32); in_glass(L)
    img, Z = cast.over(img, Z, L); hp = HN.pose(**kw, fore=L.joint('elbowl') - L.joint('handl'), forelen=.13); img, Z = cast.over(img, Z, hand_layer(CAM2, W, H, hp, lt, amb=.16, ss=ss, white=white)); return burin.down(img, ss)
W2.on = 2

@njit(parallel=True, fastmath=True)
def ruled(T, F, G, Z, lin):
    """the pale flat wall as ../derelict prints it: 0 and 1, a thin straight ruling of 8 and 9, and A and F only in the pool close to the lamp. Every line takes the light at its own place, so the light has no drawn edge"""
    H, W = T.shape; out = np.zeros((H, W, 3), np.float32); at = np.array([0., .085, .21, .34, .56, .93, 1.5]); wide = np.array([.10, .13, .19, .27, .44, .62, .96])
    for j in prange(H):
        for i in range(W):
            if Z[j, i] > 1e8: continue
            f = F[j, i]; n = math.floor(f); px = G[j, i] + 1e-6; h = n * .6180339; h -= math.floor(h); t = T[j, i]; v = t * (.72 + .56 * h); u = np.interp(t, at, wide); a = clamp((u * .5 - abs(f - n - .5)) / px + .5, 0., 1.)
            hi = 1 if v < .045 else 8 if v < .27 else 9 if v < .52 else 10 if v < 1.02 else 15; lo = 0 if v < .42 else 1
            for c in range(3): out[j, i, c] = lin[lo, c] * (1 - a) + lin[hi, c] * a
    return out
@njit(fastmath=True)
def barred(x, y, z, lx, ly, lz, HP, B, A, T, R, at):
    """is the hand that is drawn, or its sleeve, between this point of the wall and this point of the lamp"""
    lx -= x; ly -= y; lz -= z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D; s = .0006
    for _ in range(260):
        d = HN.hand(x + lx * s, y + ly * s, z + lz * s, HP)[0] * .9
        if d < .0002: return True
        s += max(d, .0007)
        if s > D: break
    X, Y, Z = x - at[0], y - at[1], z - at[2]
    return cast.hit(B, A, T, R[0, 0] * X + R[0, 1] * Y, R[1, 0] * X + R[1, 1] * Y, Z, R[0, 0] * lx + R[0, 1] * ly, R[1, 0] * lx + R[1, 1] * ly, lz, .0008, D, True)[0] >= 0
@njit(fastmath=True)
def on_wall6(i, j, W, H, C, p, n):
    sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
    t = ((p[0] - C[0]) * n[0] + (p[1] - C[1]) * n[1] + (p[2] - C[2]) * n[2]) / (dx * n[0] + dy * n[1] + dz * n[2]); return C[0] + dx * t, C[1] + dy * t, C[2] + dz * t
@njit(parallel=True, fastmath=True)
def shadow6(need, C, p, n, lamp, HP, B, A, T, R, at, step):
    """1 where the lamp reaches the wall past the hand and the sleeve, 0 where it does not. One sample to a block of step x step, and every sample where two blocks differ: the edge is as crisp as the picture"""
    H, W = need.shape; hb, wb = (H + step - 1) // step, (W + step - 1) // step; K = np.full((hb, wb), -1, np.int8); S = np.ones((H, W), np.uint8)
    for b in prange(hb):
        for a in range(wb):
            y0, x0 = b * step, a * step
            if not need[y0:y0 + step, x0:x0 + step].any(): continue
            x, y, z = on_wall6(min(x0 + step // 2, W - 1), min(y0 + step // 2, H - 1), W, H, C, p, n); K[b, a] = 0 if barred(x, y, z, lamp[0], lamp[1], lamp[2], HP, B, A, T, R, at) else 1
    for b in prange(hb):
        for a in range(wb):
            k = K[b, a]
            if k < 0: continue
            y0, x0 = b * step, a * step; same = True
            for d in range(-1, 2):
                for c in range(-1, 2):
                    if 0 <= b + d < hb and 0 <= a + c < wb and K[b + d, a + c] >= 0 and K[b + d, a + c] != k: same = False
            for j in range(y0, min(y0 + step, H)):
                for i in range(x0, min(x0 + step, W)):
                    if same: S[j, i] = k
                    elif need[j, i]: x, y, z = on_wall6(i, j, W, H, C, p, n); S[j, i] = 0 if barred(x, y, z, lamp[0], lamp[1], lamp[2], HP, B, A, T, R, at) else 1
    return S
def wall6(W, H, lp, power, reach, near, HP, L, mesh, e=13):
    """near: how far off whatever stands before the wall is, at each sample (nothing behind it is worked out). HP, mesh: the hand and the clothes as they are drawn -> picture, distance.
    Only the hand and its sleeve from the elbow down throw a shadow. The cowl and the chest would too, over the left half: it took the wall's light away and the shoulder with it (Dec 21), so it is left out"""
    e = math.radians(e); C = CAM2.row(); T, F, Z = flat(W, H, C, PALM6, WALLN, np.array([.8 * math.sin(e), -.6 * math.sin(e), math.cos(e)]), .0037, lp, power, reach, 0.)
    q = mesh[2][(mesh[5] == cast.SLEEVEL) & (mesh[4][..., 1].min(1) > .27)]; B, A, k = cast.tree(q.min(1), q.max(1)); S = shadow6((Z < 1e8) & (Z < near), C, PALM6, WALLN, lp, HP, B, A, q[k], L.R, L.at, 4 if W > 1500 else 2)
    return ruled(T * S, F, np.abs(np.gradient(F, axis=0)).astype(np.float32), Z, LIN), Z
RAMPS6 = {2: {cast.SKINM: [0, 1, 1, 2, 2, 14], cast.LIDM: [0, 1, 1, 2, 2, 14], cast.WHITEM: [1, 8, 9, 10, 10], cast.PLATE: [1, 2, 8, 9, 14, 15], cast.CL + cast.SCARF: [0, 1, 2, 2, 3, 14, 14, 15], cast.CL + cast.JACKET: [0, 1, 2, 8, 14, 14, 15], cast.CL + cast.SLEEVEL: [0, 1, 2, 8, 14, 14, 15], cast.ORING: [0, 2, 14, 14, 14, 15]}}        # behind the glass it is dark: the lamp finds only what faces it
@njit(fastmath=True)
def lamp_sc(x, y, z, hood): d, m = handlamp(x, y, z, hood); return d * .9, m
@njit(parallel=True, fastmath=True)
def trace_lamp(X0, Y0, w, h, W, H, C, at, L, eps, far, tip):
    """the top of their lamp (props.handlamp) for the w x h samples from X0, Y0 on. tip: how far its top leans toward +y. L: lights, as in trace_in, without shadows"""
    M = np.full((h, w), -1, np.int16); T = np.zeros((h, w, L.shape[0]), np.float32); F = np.zeros((h, w), np.float32); Z = np.full((h, w), 1e9, np.float32); ct, st = math.cos(tip), math.sin(tip); ox, qy, qz = C[0] - at[0], C[1] - at[1], C[2] - at[2]; oy, oz = qy * ct - qz * st, qy * st + qz * ct
    for jj in prange(h):
        for ii in range(w):
            sx, sy = (ii + X0 + .5 - W / 2) / W, (H / 2 - jj - Y0 - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t = .3; m = -1; dy, dz = dy * ct - dz * st, dy * st + dz * ct                   # in the lamp's own axes
            for _ in range(160):
                d, mm = lamp_sc(ox + dx * t, oy + dy * t, oz + dz * t, 0.)
                if d < eps * t + 1e-5: m = mm; break
                t += d
                if t > far: break
            if m < 0: continue
            x, y, z = ox + dx * t, oy + dy * t, oz + dz * t; e = max(3e-4, t * eps * 1.5); a = lamp_sc(x + e, y - e, z - e, 0.)[0]; b = lamp_sc(x - e, y - e, z + e, 0.)[0]; c = lamp_sc(x - e, y + e, z - e, 0.)[0]; g = lamp_sc(x + e, y + e, z + e, 0.)[0]
            nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n; wy, wz = ny * ct + nz * st, nz * ct - ny * st; M[jj, ii] = 1 if m == 1 or (z > .10 and .0765 < math.hypot(x, y) < .0835) else 0; Z[jj, ii] = t; F[jj, ii] = math.atan2(y, x) * 14 + z * 60                   # light comes up between the cap and the sleeve
            for l in range(L.shape[0]): T[jj, ii, l] = L[l, 4] * max((nx * L[l, 1] + wy * L[l, 2] + wz * L[l, 3] + .05) / 1.05, 0.)
    return M, T, F, Z
LAMPR = np.array([[0, 0, 1, 1, 2, 2], [15, 15, 15, 15, 15, 15], [0, 0, 1, 14, 14, 15], [15, 15, 15, 15, 15, 15]], np.int64)
def lamp_layer(cam, W, H, at, lights, ss=2, tip=0.):
    """their lamp, its glass at `at` -> a layer like cast.person's. lights: two suns, a cold or violet one and a warm one"""
    w, h = W * ss, H * ss; C = cam.row(); at = np.asarray(at, float); L = cast.Layer(); L.img = np.zeros((h, w, 3), np.float32); L.M = np.full((h, w), -1, np.int16); L.Z = np.full((h, w), 1e9, np.float32); q = at + (0, 0, .07) - cam.eye; f = q @ cam.f; k = cam.mm / 36 * w / f; cx, cy = w / 2 + q @ cam.r * k, h / 2 - q @ cam.u * k; R = .20 * k * 1.1
    X0, X1, Y0, Y1 = max(int(cx - R * .6), 0), min(int(cx + R * .6), w), max(int(cy - R), 0), min(int(cy + R), h)
    if X1 <= X0 or Y1 <= Y0: return L
    M, T, F, Z = trace_lamp(X0, Y0, X1 - X0, Y1 - Y0, w, h, C, at, np.array(lights, float).reshape(-1, 14), .5 / C[12] / w, f + .3, tip); a = T.argmax(-1); M2 = np.where(M >= 0, M + 2 * a, -1).astype(np.int64)
    L.img[Y0:Y1, X0:X1] = burin.engrave(M2, np.minimum(T.max(-1), 1).astype(np.float32), F, np.full(M.shape, -1, np.int8), LAMPR, np.full(4, 6, np.int64), np.ones(4, np.int64), 6.5 * H / 1080 * ss, .08, LIN); L.M[Y0:Y1, X0:X1] = M; L.Z[Y0:Y1, X0:X1] = Z; return L
RAMPS6A = {2: {**RAMPS6[2], cast.SKINM: [0, 1, 1, 2, 14, 14], cast.LIDM: [0, 1, 2, 2, 14, 14]}}; RAMPS6B = {2: {**RAMPS6[2], cast.SKINM: [0, 1, 2, 2, 14, 14], cast.LIDM: [0, 2, 14, 14, 15, 15]}}                                    # and when they bend down to it, it is all on their lids
@njit(parallel=True, fastmath=True)
def flat(W, H, C, p, n, v, rule, lamp, power, reach, amb):
    """a flat pale wall ruled with straight lines, lit by one lamp -> tone, line, distance"""
    T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); Z = np.full((H, W), 1e9, np.float32)
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; q = ln(dx, dy, dz); dx /= q; dy /= q; dz /= q
            b = dx * n[0] + dy * n[1] + dz * n[2]
            if b > -1e-4: continue
            t = ((p[0] - C[0]) * n[0] + (p[1] - C[1]) * n[1] + (p[2] - C[2]) * n[2]) / b
            if t <= 0 or t > 50: continue
            x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; lx, ly, lz = lamp[0] - x, lamp[1] - y, lamp[2] - z; D = ln(lx, ly, lz); c = max((lx * n[0] + ly * n[1] + lz * n[2]) / D, 0.); T[j, i] = amb + power * c / (1 + (D / reach) ** 2)
            F[j, i] = ((x - p[0]) * v[0] + (y - p[1]) * v[1] + (z - p[2]) * v[2]) / rule; Z[j, i] = t
    return T, F, Z
def suns(L, k, at=(.04, .16), R=.46):
    """what is in both lenses when they know who it is: a white disc, a thin ring, and a black man in a broad hat standing in it, bent by the glass. k: how much of it is left, 0..1"""
    if k <= 0: return
    for j, i, u, v, *_ in cast.glass(L):
        q = 1 + .16 * (u * u + v * v); x, y = (u * q - at[0]) / R, (v * q - at[1]) / R; r = np.hypot(x, y); X = np.abs(x); reg = np.full(len(u), -1)
        reg[np.abs(r - 1.20) < .035] = 9; reg[r < 1 * min(k * 1.2, 1)] = 10
        man = (np.hypot(x / .66, (y - .13 - .10 * x * x) / .075) < 1) | ((X < .30 - .05 * (y - .13)) & (y > .12) & (y < .50)) | (np.hypot(x / .19, (y + .10) / .30) < 1) | ((y < -.30) & (X < .22 + 1.9 * np.clip(-.30 - y, 0, .20) + .22 * np.clip(-.5 - y, 0, 1)))
        reg[man & (r < 1)] = 0; reg[(np.hypot(X - .075, (y + .02) / .55) < .050)] = 13
        on = (reg >= 0) & (r < 1.3); L.img[j[on], i[on]] = LIN[reg[on]]
TIP6 = math.radians(4); AXIS6 = np.array([0, math.sin(TIP6), math.cos(TIP6)]); LAMP6 = at_frame(.028, .135, MASK_AT[1] + .08) - .239 * AXIS6                             # where the lamp comes up to: its ring at this place on the page, high enough that the lit glass and its cage are in the picture (lower down, strangers took it for a knife, then for a lid)
def D6(t, W, H, ss=2):
    """five pieces: the tug is gone and there is a wall; it has them; they know him; they look back at it; they let it go, look up for anybody at all, and think of the lamp"""
    t2 = two(t); p = cue('palm'); B, C_, D, E = (starts('D6') + [99.] * 4)[1:5]; op_, dn = cue('eyes_open'), cue('looks_down')
    low = sm(E, E + 1.0, t2); near = sm(dn + .10, dn + .62, t2); lp = MASK_AT + np.array([-.03, .30, -.43 - .03 * low]) * (1 - near) + (LAMP6 - MASK_AT) * near; lp[0] = mix(MASK_AT[0] - .03, LAMP6[0], sm(dn - .05, dn + .22, t2)); pw = 1 - .10 * low - .46 * near; lamp = [light(1, lp + np.array([0, .10, -.05]) * near, 1.9 * (pw + .34 * near), 15, .55)]; w, h = W * ss, H * ss
    # they watched the tug fall away; a long blink; up along the wall for its end; the hand. Then: seen, and it will not let go of the hand; known; stared back at; let go; a thought, and it is about the lamp
    b = 1.62; g = B + .42; pull = sm(g, g + .13, t2) * (1 - .55 * sm(g + .17, g + .21, t2)) + .75 * sm(g + .25, g + .33, t2) if t2 < C_ - .01 else 0.; pull = min(pull, 1.15)                                  # two pulls, the second harder; the fingertips stay
    gaze = keys(t2, (0, (.42, -.70)), (1.5, (.50, -1.05)), (b + .16, (.50, -1.05)), (b + .30, (.88, -.55)), (3.30, (.92, .62)), (3.45, (.92, .62)), (3.62, (.62, 0)), (B - .08, (.60, 0)), (B, (.02, .02)), (g - .09, (.02, .02)), (g, (.62, .10)), (C_ - .08, (.62, .10)), (C_, (-.2, .06)), (D - .08, (-.2, .06)), (D, (-.22, .46)), (E - .08, (-.22, .50)), (E, (-.2, -.2)), (op_, (-.2, -.1)), (op_ + .27, (-.24, .78)), (dn, (-.24, .80)), (dn + .05, (-.62, -1.15)), (dn + .30, (-.66, -1.15)), (dn + .60, (-.46, -.46)))
    lids = keys(t2, (0, (1.0, 0)), (1.5, (.95, 0)), (b + .3, (.66, 0)), (3.3, (.84, 0)), (3.7, (.70, 0)), (B - .08, (.68, 0)), (B, (1.46, -.060)), (C_ - .08, (1.42, -.056)), (C_, (1.02, -.012)), (D - .08, (1.0, -.012)), (D, (.80, .026)), (E - .08, (.74, .030)), (E, (0, .004)), (op_, (0, .004)), (op_ + .30, (1.12, .0)), (dn, (1.10, .0)), (dn + .15, (.88, .0)), (dn + .34, (.90, .0)), (dn + .66, (1.10, .036)))
    brow = keys(t2, (0, (1., 0)), (b, (1., 0)), (2.6, (.80, 0)), (B - .08, (.82, 0)), (B, (.70, .070)), (C_ - .08, (.70, .066)), (C_, (.30, .020)), (D - .08, (.20, .015)), (D, (-.92, -.050)), (E - .08, (-1.0, -.055)), (E, (.55, 0)), (op_, (.85, .010)), (op_ + .35, (1.0, .057)), (dn, (1.0, .057)), (dn + .34, (.40, 0)), (dn + .66, (.42, .050)))
    head = keys(t2, (0, (1, -9, 0, 0)), (1.5, (2, -13, 0, 0)), (b + .35, (2, -13, 0, 0)), (3.5, (8, 3, 0, 0)), (p, (9, 1, 0, 0)), (g, (9, 1, 0, 0)), (g + .01, (9, 1, 0, 0)), (C_ - .08, (6, 4, -2, .002)), (C_, (-17, 4, 0, .006)), (D - .08, (-18, 4, 0, .006)), (D, (-19, -14, 0, -.012)), (E - .08, (-20, -15, 0, -.015)), (E, (-10, -9, 6, -.008)), (7.8, (-13, -13, 9, -.014)), (op_ + .45, (-14, 0, 9, .001)), (dn + .07, (-14, 1, 9, .001)), (dn + .30, (-20, -17, -4, -.010)), (dn + .66, (-38, -10, -7, -.005)), (9.7, (-38.5, -10.5, -7, -.005)))
    # it comes up well off the wall, reaches in, its fingertips meet the wall, and on `palm` its heel is down. rest: how much it leans to have the pads of the fingers and the heel on the wall together
    rest = math.radians(1.5); u = 1 - sm(p - .92, p - .26, t2); tip = math.radians(15.5) * (1 - sm(p - .10, p, t2)) + math.radians(5.5) * pull; lean = rest + tip
    off = np.array([-.015, .06, -.27]) * u + np.array([0, 0, -.24]) * (1 - sm(p - 1.30, p - .82, t2)) + WALLN * (math.sin(rest) * .075 + math.sin(tip) * .192 + .0155 * (1 - sm(p - .20, p - .084, t2)))
    ray = CAM2.eye - (np.array(KW6['at']) + off + np.array([0, 0, .07])); off = off + ray * (.046 * (1 - sm(p - .58, p - .04, t2)) / (ray @ WALLN))                               # further off, toward the camera: the hand keeps its place on the page and its shadow stands clear of it
    a = math.radians(YAW2) + math.pi; c, s_ = math.cos(a), math.sin(a); body = BODY6 - np.array([.028, 0, 0]) * sm(dn + .14, dn + .60, t2); oa = off + BODY6 - body; offl = (c * oa[0] + s_ * oa[1], -s_ * oa[0] + c * oa[1], oa[2]); look = (LOOK2[0] + head[0], LOOK2[1] + head[1], head[2]); aside = sm(dn + .14, dn + .60, t2); back = (-.024 * pull + .044 * aside, head[3])                               # the head and the shoulders lean toward the wall, to make room for it
    L = cast.person(CAM2, W, H, pose=POSE_D6, at=body, yaw=YAW2, look=look, open=lids[0] * blink(t2, b, .13, .20, .30), lower=lids[1], gaze=gaze, brow=brow[0], lift=brow[1], shake=back, eyehard=1., eyelight=0. if t2 < B - .01 else 1.2 if t2 < C_ - .01 else 1.1, iris=.80 if B - .01 < t2 < C_ - .01 else 1., glint=.017 if t2 < B - .01 else .021, seal=1, darn=False, breath=lung('D6', t2), lights=lamp, gate=lambda k, X, Y, Q: .62 + .38 * sms(1.50, 1.63, Q), eyes=1.38 + .5 * near, amb=.10, hands=('wrap', None), arml=offl, ramps=RAMPS6B if near > .45 else RAMPS6A if near > .12 else RAMPS6, catch=(-.030, .010) if D - .01 < t2 < E - .01 else (-.030, .032), ss=ss)
    suns(L, float(C_ - .01 < t2 < D + .02)); img, Z = L.img, L.Z
    k = {**KW6, 'f': np.array(KW6['f']) * math.cos(lean) - WALLN * math.sin(lean), 'n': np.array(KW6['n']) * math.cos(lean) - np.array(KW6['f']) * math.sin(lean), 'shape': HN.blend(HN.RELAXED, HN.FLAT, sm(p - .85, p - .02, t2))}; k['at'] = np.array(KW6['at']) + off
    hp = HN.pose(**k, fore=L.joint('elbowl') - L.joint('handl'), forelen=.09); img, Z = cast.over(img, Z, hand_layer(CAM2, W, H, hp, [light(1, lp, 1.75 * pw, 15, .55)], amb=.12, ss=ss))
    if near > .02:                                                                       # what they are looking at: the lamp, that their other hand brings up beside their face; the head makes room for it
        bounce, dim = light(0, unit((.25, -.62, -.40)), 1.0, 14), light(0, unit((.35, .75, .55)), .55, 3); img, Z = cast.over(img, Z, lamp_layer(CAM2, W, H, lp, [dim, bounce], ss, TIP6)); q = lp + .2390 * AXIS6
        hr = HN.pose(**HN.on_ring(q, (-1, 0, 0), (-.08, 1, .22), right=True), wrap=1., fore=np.array([.42, -.62, -.52]), forelen=.16); img, Z = cast.over(img, Z, hand_layer(CAM2, W, H, hr, [dim, light(1, lp + .165 * AXIS6 + (0, .03, 0), 2.2, 15, .06), bounce], amb=.12, ss=ss, table=(HANDR6, HANDN6)))
    # the wall, and on it the shadow of the same hand and the same sleeve: it closes on the palm when the palm is on it
    mesh = cast.posed(POSE_D6, look, lung('D6', t2), 0., back, ('wrap', None), offl)[1]; wall, Zw = wall6(w, h, lp, 1.62 * pw, .45, Z, hp, L, mesh); m = Zw < Z; img[m] = wall[m]; Z[m] = Zw[m]
    return burin.down(img, ss)
D6.on = 2
if __name__ == '__main__':
    if sys.argv[1:2] == ['bake']: [cast.dressed(p) for p in ('WINDOW', POSE_W2, POSE_D6)]
