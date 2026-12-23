"""The space dock after the blast: station.py's model with a hole where its heart was, an arm broken off at its root, and what flew off it. Metres, the station's own axes (front is -y). Nothing in station.py is changed by it.

    import blown as B
    P = B.state(turn=20., torn=1., glow=.8, askew=(5., 8.), snap=(1, 30., 10., 0.), ...)        every word of station.state, and
             torn     0 the old station .. 1: the great bearing is gone and there is a ragged hole in the front of the hub, some twenty metres across
             glow     0..1: a thin line of orange along every torn edge
             askew    (metres pushed out, degrees leaned over): the spindle in front of the hub
             snap     (which arm, degrees sideways (clockwise), degrees back, degrees of twist, 1., gap): it is torn off at its root, 43 m out, `gap` metres away from its stump, with two cables between; with a fifth number 0. it is only bent there and still whole (a shudder)
             rows     more lit windows round the side of the hub, 0..1
             dark     as in station.state: metres from the hub to which every window and lamp is out
    B.draw(img, Z, cam, P, lights, at, A, amb, halo)                                             as station.draw. A light whose register is 15 is fire: what it lights is cut in orange and yellow
    B.piece(img, Z, cam, B.SEGMENT | B.LATTICE | B.RAIL, at, A, lights)                          what one can name: a piece of the great bearing (21 m, with bolt holes), of an arm (22 m), of a track (17 m). A: rows, its own axes; B.spin(axis, degrees) makes one
    B.glitter(img, Z, cam, age, n=900, seed=1, speed=(1., 16.), flat=.6)                         frozen air: points that go on opening, `age` seconds after the blast; a few of them wink
    B.grind(img, Z, cam, turn, w, t)                                                             steel on steel: a pinwheel of ruled sparks round the bearing; w: 1 at full speed .. 0 it stands"""
import math, numpy as np, cv2, burin, station as S
from numba import njit, prange
from burin import ln, clamp, box, cyl, h2, LIN, light
from station import hyp, armsd, hubsd, spinsd, windows_of, phase, truss, STEEL, PIPE, TUBE, LAMP, HULL, RING, WALL, LEDGE, PANE, WHITE, BLIND, FOLK, TANKM, CRANE, FIXED, PLATE, OUT, SILL, NM
WOUND, DECK = 19, 20; SEGMENT, LATTICE, RAIL = 9, 10, 11
R = np.concatenate([S.R, S.R]); NR = np.concatenate([S.NR, S.NR]); OWN = np.concatenate([S.OWN, S.OWN])
for _q in (0, NM): R[_q + WOUND, :6] = (0, 0, 1, 14, 14, 15); NR[_q + WOUND] = 6; OWN[_q + WOUND] = 1; R[_q + DECK, :5] = (0, 0, 1, 2, 3); NR[_q + DECK] = 5
for _m in (STEEL, PIPE, TUBE, HULL, RING, WALL, LEDGE, TANKM, CRANE, FIXED, PLATE, DECK): R[NM + _m] = 0; R[NM + _m, :6] = (0, 1, 14, 14, 15, 15); NR[NM + _m] = 6; OWN[NM + _m] = 1        # by the light of the fire
@njit(fastmath=True)
def saw(q): return abs(q - math.floor(q) - .5) * 2.
@njit(fastmath=True)
def lip(a):
    """how far out the hole goes, by the angle round the hub"""
    q = a / 6.2831853; b = clamp(.62 + 1.5 * math.sin(5 * a + .4) + 1.1 * math.sin(8 * a + 1.9), 0., 1.); e = a + .5236; e -= math.floor(e / 6.2831853 + .5) * 6.2831853; g = clamp(1.5 - abs(e) / .42, 0., 1.); return 15.0 + 4.6 * max(b, g) + 6.5 * g + 2.6 * saw(q * 13.) + 1.3 * saw(q * 31. + .3) - 1.7          # g: one great bite, toward arm 1
@njit(fastmath=True)
def hub2(x, y, z, P, Q):
    d, m = hubsd(x, y, z, P)
    if Q[0] <= 0 or d > 3.: return d, m                                                               # the hole only takes away: far from it the old distance is a safe step
    r = hyp(x, z); a = math.atan2(z, x); q = a / 6.2831853; R0 = lip(a) * Q[0]; yb = 4.0 + 1.4 * math.sin(x * .7 + 1.) + 1.2 * math.sin(z * .9 + 2.); h = max(r - R0, y - yb); t = -h * .5; o = d
    if t > d: d = t; m = WOUND
    if h < .6:
        for n in range(3):                                                                            # its decks, torn one after the other
            yk = -8.4 + 3.5 * n; Ri = R0 - 1.0 - 2.1 * n - 1.8 * saw(q * (17 + 6 * n) + .23 * n) - 1.2 * saw(q * (7 + 2 * n)); e = max(abs(y - yk) - .26, max(Ri - r, r - R0 - .4)) * .6
            if e < d: d = e; m = DECK
    return d, m
@njit(fastmath=True)
def arm2(kind, x, y, z, P, Q):
    d, m = armsd(kind // 3, kind % 3, x, y, z, P)
    if Q[1] > 0 and kind < 3:
        zc = Q[2] + 1.9 * math.sin(x * 1.3 + .7) + 1.5 * math.sin(y * 1.7 + 2.) + .9 * math.sin(x * 3.1 - y * 2.3); t = ((z - zc) if Q[1] < 1.5 else (zc - z)) * .45
        if t > d: d = t; m = WOUND
    return d, m
@njit(fastmath=True)
def piece2(kind, x, y, z):
    if kind == SEGMENT:
        X = x + 15.6; r = hyp(X, z); a = math.atan2(z, X); ha = .60 + .05 * saw(y * .31 + .2) + .035 * saw(y * .9 + .1); e = (abs(a) - ha) * r * .7; w = .1309; q = a - math.floor(a / w + .5) * w; u, v = r * math.cos(q), r * math.sin(q)
        d = max(max(abs(r - 16.2) - .9, abs(y) - 2.6), e); d = max(d, .46 - hyp(u - 16.25, v)); m = RING
        t = max(max(abs(r - 17.6) - .55, abs(abs(y) - 2.15) - .5), e + .3)
        if t < d: d = t; m = FIXED
        t = max(max(abs(v) - .42, abs(r - 14.8) - .8), max(abs(y) - 1.5, e + .5))
        if t < d: d = t; m = FIXED
        return d, m
    if kind == LATTICE:
        d = truss(x, y, z, 11., 4.2, 6.2, 6.5, .46); m = STEEL; t = cyl(y - 1.2, z, x + 2., 1.7, 8., .1)
        if t < d: d = t; m = TUBE
        t = (abs(x + 1.6 * math.sin(y * 1.3 + .4) + 1.4 * math.sin(z * 1.1 + 1.)) - 10.2) * .5
        if t > d: d = t
        return d, m
    z = z - .022 * x * x; d = max(max(abs(abs(y) - 1.5) - .20, abs(z) - .34), abs(x) - 8.6) * .8; t = max(max(abs(x - math.floor(x / 1.5 + .5) * 1.5) - .16, abs(z) - .13), max(abs(y) - 1.9, abs(x) - 8.4)) * .8
    return (d, FIXED) if d < t else (t, STEEL)
@njit(fastmath=True)
def scene2(kind, x, y, z, P, Q):
    if kind < 6: return arm2(kind, x, y, z, P, Q)
    if kind == 6: return hub2(x, y, z, P, Q)
    if kind == 7: return spinsd(x, y, z, P)
    return piece2(kind, x, y, z)
@njit(parallel=True, fastmath=True, cache=True)
def trace2(kind, W, H, win, C, P, Q, L, far, amb, eps, t0):
    """station.trace, for what is torn"""
    x0, y0, x1, y1 = win; M = np.full((y1 - y0, x1 - x0), -1, np.int16); T = np.zeros(M.shape, np.float32); Fz = np.zeros(M.shape, np.float32); K = np.full(M.shape, -1, np.int8); Z = np.full(M.shape, 1e9, np.float32)
    for jj in prange(y1 - y0):
        for ii in range(x1 - x0):
            j = jj + y0; i = ii + x0; sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W
            dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t = t0; m = -1; mm = -1
            for _ in range(260):
                d, mm = scene2(kind, C[0] + dx * t, C[1] + dy * t, C[2] + dz * t, P, Q)
                if d < eps * t + 1e-5: m = mm; break
                t += d * .86
                if t > far: mm = -1; break
            if m < 0: continue
            x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = max(4e-4, t * eps * 1.5)
            a = scene2(kind, x + e, y - e, z - e, P, Q)[0]; b = scene2(kind, x - e, y - e, z + e, P, Q)[0]; c = scene2(kind, x - e, y + e, z - e, P, Q)[0]; g = scene2(kind, x + e, y + e, z + e, P, Q)[0]
            nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n
            if m == LAMP:
                out = (abs(z) if kind < 6 else (3. if kind == 6 else 0.)) < P[2] or P[16] <= 0; M[jj, ii] = OUT if out else LAMP; T[jj, ii] = .5 if out else .97 * P[16]; Z[jj, ii] = t; Fz[jj, ii] = z; continue
            glow = 0.
            if m == WALL and kind < 6:
                q, v = windows_of(kind % 3, x, y, z, nx, ny, nz, dx, dy, dz, P)
                if q == SILL: glow = v
                elif q >= 0: M[jj, ii] = q; T[jj, ii] = v; Z[jj, ii] = t; Fz[jj, ii] = z * 5.; continue
            if kind == 6 and m == HULL and ny < -.8:
                r = hyp(x, z); w = 2 * math.pi / 20; q = math.atan2(z, x); v = math.floor(q / w + .5); u = r * math.sin(q - v * w); g = max(abs(u) - 1.35, abs(r - 18.6) - .95)
                if g < 0 and P[14] > 0 and P[2] < r and h2(v, 5.) > .16: M[jj, ii] = PANE; T[jj, ii] = clamp(P[14] * (.60 + .3 * h2(v, 9.)), 0., .99); Z[jj, ii] = t; Fz[jj, ii] = r * 5; continue
                elif g < 0: M[jj, ii] = BLIND; T[jj, ii] = .4; Z[jj, ii] = t; Fz[jj, ii] = r * 5; continue
            if kind == 6 and m == HULL and P[15] > 0 and P[14] > 0 and abs(ny) < .5:                # and two more rows of them round its side
                r = hyp(x, z); q = math.atan2(z, x)
                if r > 23.: w = 2 * math.pi / 60; v = math.floor(q / w + .5); u = r * math.sin(q - v * w); g = max(abs(u) - .80, abs(abs(y) - 2.2) - .85); s = h2(v, 3. if y > 0 else 7.)
                else: w = math.pi / 15; v = math.floor(q / w); u = r * math.sin(q - (v + .5) * w); g = max(abs(u) - 1.2, abs(abs(y) - 7.9) - .95); s = h2(v, 13. if y > 0 else 17.)
                if g < 0: M[jj, ii] = PANE if s > .22 else BLIND; T[jj, ii] = clamp(P[14] * P[15] * (.55 + .42 * h2(v, 23.)), 0., .99) if s > .22 else .4; Z[jj, ii] = t; Fz[jj, ii] = y * 5; continue
            hot = 0.
            if m == WOUND:                                                                            # it glows only where it meets the old skin
                deep = -(hubsd(x, y, z, P)[0] if kind == 6 else armsd(kind // 3, kind % 3, x, y, z, P)[0]); hot = Q[3] * clamp(1.25 - deep / (2.4 if kind == 6 else 9.), 0., 1.)
            elif kind == 6 and Q[0] > 0 and y < 6.: hot = Q[3] * 1.1 * clamp(1.25 - max(hyp(x, z) - lip(math.atan2(z, x)) * Q[0], y - 7.) / .75, 0., 1.); hot = hot if hot > .3 and m != DECK else 0.          # and a line of it on the skin, all round
            elif kind < 3 and Q[1] > 0: hot = Q[3] * clamp(1.12 - abs(z - Q[2] - 1.9 * math.sin(x * 1.3 + .7) - 1.5 * math.sin(y * 1.7 + 2.) - .9 * math.sin(x * 3.1 - y * 2.3)) / 3.6, 0., 1.); hot = hot if hot > .3 else 0.
            if m == DECK: a = math.atan2(z, x); hot = Q[3] * .8 * clamp(1. - abs(hyp(x, z) - lip(a) + 3.4) / 1.5, 0., 1.) * (h2(math.floor(a * 9.), 3.) > .45)
            oc = 0.; w = 1.; s = .05 * (1 + min(t, 200) * .03)
            for q in range(1, 4): hh = s * q * 1.9; oc += max(hh - scene2(kind, x + nx * hh, y + ny * hh, z + nz * hh, P, Q)[0], 0.) / hh * w; w *= .6
            ao = clamp(1 - .5 * oc, .15, 1.); tone = amb * ao; best = 0.; cls = -1
            for l in range(L.shape[0]):
                q = L[l]
                if q[4] <= 0: continue
                if q[0] == 0: lx, ly, lz, D = q[1], q[2], q[3], 400.; at = 1.
                else:
                    lx, ly, lz = q[1] - x, q[2] - y, q[3] - z; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D; at = 1. / (1. + (D / q[6]) ** 2)
                nl = nx * lx + ny * ly + nz * lz
                if nl <= 0: continue
                v = q[4] * at * nl
                if v < .02: continue
                sh = 1.; s = max(.02, 4 * e); ox, oy, oz = x + nx * e * 3, y + ny * e * 3, z + nz * e * 3
                for _ in range(60):
                    if s > D - q[13]: break
                    d, mm = scene2(kind, ox + lx * s, oy + ly * s, oz + lz * s, P, Q)
                    if d < .002 + e * .2: sh = 0.; break
                    s += max(d * .95, .02 + e * 1.5)
                    if s > 120.: break
                v *= sh * (.5 + .5 * ao); tone += v
                if v > best: best = v; cls = int(q[5])
            if m == WOUND or hot > max(tone, .3): M[jj, ii] = WOUND; T[jj, ii] = clamp(max(hot, min(tone, .38)), 0., .97)
            elif glow > 0: M[jj, ii] = SILL; T[jj, ii] = clamp(max(tone, glow), 0., .95)
            else: M[jj, ii] = m; T[jj, ii] = tone; K[jj, ii] = cls if best > .3 * tone else -1
            Z[jj, ii] = t; Fz[jj, ii] = phase(kind, x, y, z, nx, ny, nz, m, P) if kind < 9 else (y * 2.6 if abs(ny) < .7 else hyp(x + 15.6, z) * 2.4) if kind == SEGMENT else x * 2.6
    return M, T, Fz, K, Z
# ------------------------------------------------------------------ what one asks for
ROOT = 43.; EYE = np.eye(3)
LO = {**S.LO, SEGMENT: (-5., -3.4, -12.), LATTICE: (-13., -6., -8.), RAIL: (-10., -3., -1.5)}; HI = {**S.HI, SEGMENT: (4., 3.4, 12.), LATTICE: (13., 6., 8.), RAIL: (10., 3., 3.)}
def state(torn=0., glow=0., askew=(0., 0.), snap=None, rows=0., **k): P = S.state(**k); P.update(torn=float(torn), glow=float(glow), askew=askew, snap=snap, rows=float(rows)); return P
def _numbers(P, k): N = S._numbers(P, k); N[15] = P.rows; return N
def spin(axis, deg):
    """rows: the axes of a thing that has been turned round `axis`"""
    x, y, z = np.array(axis, float) / np.linalg.norm(axis); a = math.radians(deg); c, s, k = math.cos(a), math.sin(a), 1 - math.cos(a)
    return np.array([[c + x * x * k, x * y * k - z * s, x * z * k + y * s], [y * x * k + z * s, c + y * y * k, y * z * k - x * s], [z * x * k - y * s, z * y * k + x * s, c + z * z * k]]).T
def _part(kind, img, Z, cam, P, Q, lights, at, A, amb, halo, pitch, black=None):
    H, W = Z.shape; A = np.asarray(A, float); C = S.seen(cam, at, A); lo, hi = LO[kind], HI[kind]
    if kind == 7: lo = (lo[0], lo[1], lo[2])
    r = S.window(C, W, H, lo, hi)
    if r is None: return
    q = np.maximum(np.maximum(np.array(lo) - C[:3], C[:3] - np.array(hi)), 0); L = np.zeros((max(len(lights), 1), 14))
    for n, l in enumerate(lights): L[n, :len(l)] = l; L[n, 1:4] = A @ (np.array(l[1:4], float) - (0. if l[0] == 0 else np.asarray(at, float))); L[n, 7:10] = A @ np.array(l[7:10], float)
    M, T, F, K, z = trace2(kind, W, H, r, C, P, Q, L, 1000. + 1.2 * float(np.linalg.norm(C[:3])), amb, .45 / C[12] / W, max(.05, float(np.linalg.norm(q)) * .98)); M = np.where((K == 15) & (M >= 0), M + NM, M).astype(np.int16)
    if black is not None and kind in black: K[:] = -1; w = (M == WOUND) & (kind == 6); T = np.where(w, .9999, 0.).astype(np.float32); M = np.where(w, WHITE, np.where(M >= 0, STEEL, M)).astype(np.int16)        # what is torn is light, the rest is black
    im = burin.engrave(M, T, F, K, R, NR, OWN, pitch * W / 1920, .10, LIN); x0, y0, x1, y1 = r; I, D = img[y0:y1, x0:x1], Z[y0:y1, x0:x1]; on = (M >= 0) & (z < D)
    if halo > 0: k = cv2.dilate(on.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(halo * W / 3840)) + 1,) * 2)) > 0; I[k & ~on] = LIN[0]
    I[on] = im[on]; D[on] = z[on]
def frames(P, k, A=EYE):
    """what arm k is made of now: [(kind, which side of the break, place, axes)]"""
    B = S.axes_of(P, k) @ np.asarray(A, float); q = P.snap
    if q is None or q[0] != k: return [(k, 0, np.zeros(3), B), (k + 3, 0, np.zeros(3), B)]
    by, back, twist = q[1:4]; hinge = np.array([0., 0., ROOT]); X = spin((0, 0, 1), twist) @ spin((1, 0, 0), -back) @ spin((0, 1, 0), by); Bq = X @ B; cut = len(q) < 5 or q[4] > 0; gap = q[5] if len(q) > 5 else 0.; o = hinge @ B - hinge @ Bq + gap * (.62 * B[2] + .38 * Bq[2])
    return [(k, 1, np.zeros(3), B), (k, 2, o, Bq), (k + 3, 0, o, Bq)] if cut else [(k, 0, o, Bq), (k + 3, 0, o, Bq)]
def where(P, k, r, side=0., front=0.):
    """a place on arm k as it is now (station.where, for the broken one too)"""
    f = frames(P, k)[-1]; return f[2] + np.array([side, -front, r]) @ f[3]
def draw(img, Z, cam, P, lights, at=(0, 0, 0), A=EYE, amb=.10, halo=4., pitch=6.5, arms=(0, 1, 2), black=None, hub=True, wires=True):
    A = np.asarray(A, float); at = np.asarray(at, float); Q = np.zeros(8); Q[0], Q[2], Q[3] = P.torn, ROOT, P.glow
    for k in arms:
        for kind, side, o, B in frames(P, k, A): q = Q.copy(); q[1] = side; _part(kind, img, Z, cam, S._numbers(P, k), q, lights, at + o, B, amb, halo, pitch, black)
        if P.snap is not None and P.snap[0] == k and len(P.snap) > 5 and P.snap[5] > 2. and wires: cables(img, Z, cam, P, k, at, A)
    if not hub: return
    N = _numbers(P, 3); _part(6, img, Z, cam, N, Q, lights, at, S.axes_of(P, 0) @ A, amb, halo, pitch, black); push, lean = P.askew; B = spin((.6, 0., .8), lean) if lean else EYE; _part(7, img, Z, cam, N, Q, lights, at + np.array([0., -push, 0.]) @ A + (np.array([0., -14., 0.]) - np.array([0., -14., 0.]) @ B) @ A, B @ A, amb, halo, pitch, black)
def cables(img, Z, cam, P, k, at, A):
    """what still holds the arm: two loose lines from its stump to its torn end"""
    f = frames(P, k, A); B, o, Bq = f[0][3], f[1][2], f[1][3]; gap = P.snap[5]; H, W = Z.shape; q = W / 1920; F = W * cam.mm / 36; s = np.linspace(0, 1, 40)[:, None]
    for x, y, out, side, wide, reg in ((4.0, -5.5, .9, 7.0, 2.3, 8), (-4.2, -5.0, .55, -4.5, 1.7, 3), (-1.0, 5.5, .7, 3.0, 1.5, 3)):
        a = at + np.array([x, y, ROOT - 1.5]) @ B; b = at + o + np.array([x * .9, y, ROOT + 2.]) @ Bq; c = a + B[2] * gap * out + B[0] * side; d = b - Bq[2] * gap * out + Bq[0] * side * 1.3; p = a * (1 - s) ** 3 + 3 * c * s * (1 - s) ** 2 + 3 * d * s * s * (1 - s) + b * s ** 3; v = p - cam.eye; e = v @ cam.f; X = W / 2 + F * (v @ cam.r) / e; Y = H / 2 - F * (v @ cam.u) / e; D = np.linalg.norm(v, axis=1)
        for w, r in ((wide + 2.2, 0), (wide, reg)):
            for i in range(len(s) - 1):
                u, h = int(min(max(X[i], 0), W - 1)), int(min(max(Y[i], 0), H - 1))
                if Z[h, u] < D[i] - 2.5: continue
                cv2.line(img, (int(X[i] * 8), int(Y[i] * 8)), (int(X[i + 1] * 8), int(Y[i + 1] * 8)), tuple(float(n) for n in LIN[14 if r and (i < 3 or i > 35) else r]), max(1, round(w * q)), cv2.LINE_8, 3)
def piece(img, Z, cam, kind, at, A, lights, amb=.05, halo=3., pitch=6.5, black=None): _part(kind, img, Z, cam, np.zeros(20), np.zeros(8), lights, np.asarray(at, float), A, amb, halo, pitch, black)
# ------------------------------------------------------------------ frozen air, and sparks
def spots(img, Z, cam, p, r, reg, slack=.5):
    """hard round points at places p (n, 3): r in pixels of a 1920 page, reg their registers"""
    H, W = Z.shape; v = p - cam.eye; d = v @ cam.f; f = W * cam.mm / 36; ok = d > 1.; d = np.where(ok, d, 1.); x = W / 2 + f * (v @ cam.r) / d; y = H / 2 - f * (v @ cam.u) / d; D = np.linalg.norm(v, axis=1); ok &= (x > 2) & (x < W - 3) & (y > 2) & (y < H - 3); k = W / 1920
    for i in np.flatnonzero(ok):
        a, b, c = x[i], y[i], max(r[i] * k, .8); j0, j1, i0, i1 = max(int(b - c), 0), min(int(b + c) + 2, H), max(int(a - c), 0), min(int(a + c) + 2, W); jj, ii = np.mgrid[j0:j1, i0:i1]; q = ((ii + .5 - a) ** 2 + (jj + .5 - b) ** 2 < c * c) & (Z[j0:j1, i0:i1] > D[i] - slack); img[j0:j1, i0:i1][q] = LIN[reg[i]]
def glitter(img, Z, cam, age, n=900, seed=1, speed=(1., 16.), flat=.6, at=(0, -8., 0), t=0., size=.9, start=8., A=EYE, share=1.):
    if age <= 0: return
    r = np.random.default_rng(seed); d = r.normal(size=(n, 3)); d[:, 1] *= flat; d /= np.linalg.norm(d, axis=1, keepdims=True); v = speed[0] + (speed[1] - speed[0]) * r.random(n) ** 1.5; p = np.asarray(at, float) + (d * (start * r.random(n) ** .5 + v * age)[:, None]) @ np.asarray(A, float); b = r.random(n); w = (np.floor(t * 12 + 1e-6) + np.floor(r.random(n) * 17)) % 17 == 0
    m = max(int(n * share), 1); reg = np.where(w, 10, np.where(b > .86, 10, np.where(b > .6, 9, np.where(b > .3, 8, 3)))); spots(img, Z, cam, p[:m], (size * (.65 + .6 * b ** 3) * np.where(w, 1.7, 1.))[:m], reg[:m])
def grind(img, Z, cam, turn, w, t, r=16.6, y=-13.5, long=46., n=12, m=11, spread=13., seed=5, at=(0, 0, 0), fat=1.):
    """ruled fans that leave the bearing along the way it turns, white at the root"""
    if w <= .01: return
    H, W = Z.shape; k = W / 1920; f = W * cam.mm / 36; g = math.floor(t * 12 + 1e-6)
    def pt(p): v = p - cam.eye; d = v @ cam.f; return (W / 2 + f * (v @ cam.r) / d, H / 2 - f * (v @ cam.u) / d), float(np.linalg.norm(v))
    for e in range(n):
        a = math.radians(turn) + 2 * math.pi * (e + .3 * h2(e, seed)) / n; o = np.array([math.sin(a), 0., math.cos(a)]); c = np.array([math.cos(a), 0., -math.sin(a)]); p = np.asarray(at, float) + o * r + np.array([0., y, 0.]); big = .45 + .55 * h2(e, 3.)
        for q in range(m):
            b = math.radians(spread * (2 * q / (m - 1) - 1) + 7.); L = long * w * big * (.25 + .75 * h2(e * 31. + q, g * 1.7 + seed)) * (1 - .45 * abs(2 * q / (m - 1) - 1)); d = c * math.cos(b) + o * math.sin(b) + np.array([0., -.10 + .22 * (h2(e * 7. + q, 2.) - .5), 0.]); s0 = .06 * h2(q, e + 9.)
            for u0, u1, reg, wide in ((s0, .34, 10, 1.7), (.34, .66, 15, 1.4), (.70, 1., 14, 1.1)):
                (x0, y0), D0 = pt(p + d * L * u0); (x1, y1), D1 = pt(p + d * L * u1); i, j = int(min(max((x0 + x1) / 2, 0), W - 1)), int(min(max((y0 + y1) / 2, 0), H - 1))
                if Z[j, i] < min(D0, D1) - 6.: continue
                cv2.line(img, (int(x0 * 8), int(y0 * 8)), (int(x1 * 8), int(y1 * 8)), tuple(float(v) for v in LIN[reg]), max(1, round(wide * fat * k)), cv2.LINE_8, 3)
