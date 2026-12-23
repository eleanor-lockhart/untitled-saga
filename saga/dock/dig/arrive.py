"""Y1 and Y9: the warship and the dock in one picture. Y1: it slides in over our heads, its lamp finds the dock, and its fang covers the dawn. Y9: it stands over the dock, and the troop ships go down its light.
The world of both: metres; we look along +y, x to the right, z up; the ship flies along +y. The warship is ../common/navy.py, the dock ../common/station.py, the planet's edge and the cargo are the first film's (saga/shift/yard).

    beam(img, Z, cam, at, aim, half, ...)    a searchlight as a body of lit air: every line of it leaves the lamp, and they swell with the light. What stands in it covers what is behind it
    hull(img, Z, cam, at, R, ...)            the warship seen from below and near: black, with rows of hatches, an edge of light, and windows like dust
    dock(img, Z, cam, at, turn, t, white)    the station; white 0..1: how far the white light has drowned it"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / 'common'), str(HERE)]
import crimson, old; old.use('shift/yard', 'shift/lamps', 'shift/tunnel', 'shift/host', 'shift/common')
import math, functools
import numpy as np, cv2, burin
from numba import njit, prange
from burin import Cam, light, LIN, h2, clamp, vn, ln
from ease import sm, mix, two, keys
from clock import cue, LEN
import station as S, ykit as Y, navy as N
from yfar import sky, edge, NOPLANET
V = lambda *a: np.array(a, float)
def unit(v): v = np.array(v, float); return v / np.linalg.norm(v)
def facing(yaw, pitch, roll, mm, eye=(0, 0, 0)):
    a, b = math.radians(yaw), math.radians(pitch); e = V(*eye); return Cam(e, e + V(math.sin(a) * math.cos(b), math.cos(a) * math.cos(b), math.sin(b)), mm, roll)
def ray(cam, px, py):
    """the way to a place of the page (1920 by 1080), one metre deep"""
    k = 1920 * cam.mm / 36; return cam.f + cam.r * (px - 960) / k + cam.u * (540 - py) / k
def page(cam, p): return N.project(cam, p)
def limb(cam, c, p, dawn, height=2., run=30., night=.3, lines=None):
    a, b = unit(ray(cam, *c)), unit(ray(cam, *p)); return edge(a, math.degrees(math.acos(a @ b)), unit(ray(cam, *dawn)), height, run, lines, night)
def ground(cam, W, H, behind, pitch=6.5, ramps=None):
    """what is a long way off, engraved -> the picture at twice its size, linear, and its depth"""
    w, h = 2 * W, 2 * H; M = np.full((h, w), -1, np.int16); T = np.zeros((h, w), np.float32); F = np.zeros((h, w), np.float32); K = np.full((h, w), -1, np.int8); behind(M, T, F, K, cam.row())
    img = burin.engrave(M, T, F, K, Y.R if ramps is None else ramps, Y.NR, Y.OWN, pitch * w / 1920, .08, LIN); img[M < 0] = LIN[0]; return img, np.full((h, w), 1e9, np.float32)
# ------------------------------------------------------------------ lit air
@njit(fastmath=True, cache=True)
def _air(dx, dy, dz, wx, wy, wz, D, r0, k, near, stop, tail, fall, zmax, front):
    """how much lit air lies along this way: from C (w: the eye as seen from the lamp) along d, no farther than zmax. front: how much of it is left before something solid that stands in the light"""
    a0 = wx * D[0] + wy * D[1] + wz * D[2]; a1 = dx * D[0] + dy * D[1] + dz * D[2]; wd = wx * dx + wy * dy + wz * dz; q = r0 + k * a0; qa = 1 - a1 * a1 - k * k * a1 * a1; qb = wd - a0 * a1 - k * a1 * q; qc = wx * wx + wy * wy + wz * wz - a0 * a0 - q * q; di = qb * qb - qa * qc
    t0, t1 = .01, 1e9
    if abs(qa) < 1e-9: return 0.
    if di <= 0:
        if qa > 0: return 0.
    else:
        s = math.sqrt(di); ra, rb = (-qb - s) / qa, (-qb + s) / qa
        if qa > 0: t0 = max(t0, ra); t1 = min(t1, rb)
        elif a1 > 0: t0 = max(t0, max(ra, rb))                                                              # it opens faster than we look across it: only one side of the double cone is the beam
        else: t1 = min(t1, min(ra, rb))
    if a1 > 1e-6: t0 = max(t0, (near - a0) / a1); t1 = min(t1, (stop - a0) / a1)
    elif a1 < -1e-6: t0 = max(t0, (stop - a0) / a1); t1 = min(t1, (near - a0) / a1)
    dim = 1.
    if zmax < t1: t1 = zmax; dim = front
    if t1 <= t0: return 0.
    tone = 0.; m = 12; h = (t1 - t0) / m
    for v in range(m):
        t = t0 + (v + .5) * h; u = a0 + t * a1; r = r0 + k * u; px, py, pz = wx + dx * t - D[0] * u, wy + dy * t - D[1] * u, wz + dz * t - D[2] * u; o = (px * px + py * py + pz * pz) / (r * r)
        tone += (1. - .55 * o) * (r0 / r) ** fall * clamp((stop - u) / (tail * stop), 0., 1.) / r
    return tone * h * dim
@njit(parallel=True, fastmath=True, cache=True)
def _beam(img, Z, C, A, D, ax, ay, r0, k, per, power, near, stop, tail, pitch, steps, lum, fall, front):
    """A the lamp, D its way (unit), ax ay the place on the page (samples) where all its lines meet; at u metres it is r0 + k u to either side; per: lines a radian; steps: colours, dark to light"""
    H, W = Z.shape; n = steps.shape[0]; wx, wy, wz = C[0] - A[0], C[1] - A[1], C[2] - A[2]
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx, dy, dz = C[3] * C[12] + C[6] * sx + C[9] * sy, C[4] * C[12] + C[7] * sx + C[10] * sy, C[5] * C[12] + C[8] * sx + C[11] * sy; l = ln(dx, dy, dz)
            tone = clamp(_air(dx / l, dy / l, dz / l, wx, wy, wz, D, r0, k, near, stop, tail, fall, float(Z[j, i]), front) * power, 0., .9999)
            if tone < .012: continue
            f = math.atan2(j + .5 - ay, i + .5 - ax) * per; g = per / math.hypot(j + .5 - ay, i + .5 - ax); u = tone * (n - 1); b = int(u); u = clamp((u - b - .06) / .88, 0., 1.)
            if u <= 0: a = 0.
            elif u >= 1: a = 1.
            else:
                lv = math.log2(g * pitch); o = math.floor(lv); fr = lv - o; s = f / 2.0 ** o * .5; r = s - math.floor(s); px = g / 2.0 ** o * .5; wide = min(u * .25 * (1 + fr), .5); thin = u * .25 * (1 - fr)
                a1 = clamp((wide - min(r, 1 - r)) / px + .5, 0., 1.); a2 = clamp((thin - abs(r - .5)) / px + .5, 0., 1.) if thin > .15 * px else 0.; a = max(a1, a2)
                if px > .45: a = u
            here = img[j, i, 0] * .21 + img[j, i, 1] * .72 + img[j, i, 2] * .07
            for (c_, w_) in ((b, 1.), (b + 1, a)):                                                          # it only makes things lighter: what is brighter than the air stays
                if c_ > 0 and lum[c_] > here:
                    for c in range(3): img[j, i, c] = img[j, i, c] * (1 - w_) + steps[c_, c] * w_
def beam(img, Z, cam, at, aim, half=10., r0=28., power=1., reach=3000., near=2., tail=.5, lines=150., pitch=7.5, regs=(0, 1, 8, 9, 10), fall=1., front=1., level=None):
    """power, or level=(a place in it, how bright the air before and behind that place shall be, 0..1)"""
    d = unit(aim); at = np.asarray(at, float); k = math.tan(math.radians(half)); apex = at - d * r0 / k; h, w = Z.shape; v = apex - cam.eye; z = v @ cam.f; z = z if abs(z) > 1e-3 else 1e-3; f = w * cam.mm / 36
    if level is not None: q = unit(np.asarray(level[0], float) - cam.eye); power = level[1] / max(_air(*q, *(cam.eye - at), d, r0, k, near, max(reach, 3000.), tail, fall, 1e9, 1.), 1e-6)
    ax, ay = w / 2 + f * (v @ cam.r) / z, h / 2 - f * (v @ cam.u) / z; st = LIN[list(regs)].astype(np.float64); _beam(img, Z, cam.row(), at, d, ax, ay, r0, k, lines, power, near, reach, tail, pitch * w / 1920, st, st @ np.array([.21, .72, .07]), fall, front)
# ------------------------------------------------------------------ the warship from below
HR, HNR = N.R.copy(), N.NR.copy(); HR[N.HULL, :6] = (0, 0, 1, 8, 9, 10); HATCH = 24; HR[HATCH, :5] = (0, 1, 8, 9, 10); HNR[HATCH] = 5
@njit(fastmath=True, cache=True)
def _bar(d, h, e): return clamp((h - abs(d)) / (2 * e) + .5, 0., 1.) * min(1., h / e)
@njit(parallel=True, fastmath=True, cache=True)
def _skin(M, T, F, P, I, Z, C, at, A, eps, G, pitch, cross, shut):
    """what its designer left out, because from the side one does not see it. The belly: planes ruled along the hull in 1 and 8, brighter near us and toward the hard edge, black in the joints; a rib across it every fifty metres, four metres deep;
    between the ribs complete rows of hatches, six metres deep. The fang: planes, joints, the light of its front. Worked out ray by ray on the belly's plane, so that nothing crawls.
    G: 0 tone far off, 1 more near us, 2 how far that reaches (m), 3 more at the rim, 4 how far that reaches, 5 the fang's tone, 6 how much of the first light is left. cross: how much is to be seen of what lies across its way: when it is fast the hatches are streaks"""
    H, W = Z.shape; ex, ey, ez = (C[0] - at[0]) * A[0, 0] + (C[1] - at[1]) * A[0, 1] + (C[2] - at[2]) * A[0, 2], (C[0] - at[0]) * A[1, 0] + (C[1] - at[1]) * A[1, 1] + (C[2] - at[2]) * A[1, 2], (C[0] - at[0]) * A[2, 0] + (C[1] - at[1]) * A[2, 1] + (C[2] - at[2]) * A[2, 2]
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx, dy, dz = C[3] * C[12] + C[6] * sx + C[9] * sy, C[4] * C[12] + C[7] * sx + C[10] * sy, C[5] * C[12] + C[8] * sx + C[11] * sy; l = ln(dx, dy, dz); dx /= l; dy /= l; dz /= l; t = float(Z[j, i])
            ux, uy, uz = dx * A[0, 0] + dy * A[0, 1] + dz * A[0, 2], dx * A[1, 0] + dy * A[1, 1] + dz * A[1, 2], dx * A[2, 0] + dy * A[2, 1] + dz * A[2, 2]; th = math.atan2(uy, uz) * 48.                                       # the ruling along the hull stands still on the page (all of it runs to one place), and the ship goes by under it: tied to the ship it buzzed
            for sg in (-1., 1.):                                                                            # along its edge the hull is cut away, eleven metres deep: from below one looks through there. A plate closes it, up to the hard line
                de = uz - .0608 * ux - .32 * sg * uy
                if de < 1e-3: continue
                s = -(ez + .32 * (.190 * (470. - ex) - sg * ey)) / de
                if s < 1. or s > t - 1.: continue
                x, y = ex + ux * s, ey + uy * s; v = .190 * (470. - x) - y * sg
                if v < 0. or v > 12.5 or x > 214. or x < -726.: continue
                e = max(s * eps, .02); xr = math.floor(x / 50.) * 50.; hb = de * (x - xr) / max(ux, .05); b = (.34 + .34 * math.exp(-s / G[2]) + .30 * (1. - v / 11.)) * (1. - _bar(v - 10.6, .7, e)); f = th
                if hb < 4. and v > 1.5: w = hb / 4.; b = b * (.30 + .5 * w); b = b + (.86 - b) * clamp((w - .84) / (e / 2.) + .5, 0., 1.) * min(1., .64 / e * .5); f = hb * 3.
                I[j, i] = 0; M[j, i] = 0; Z[j, i] = s; T[j, i] = min(b, .80); F[j, i] = f; P[j, i] = pitch; t = -1.
            if t < 0 or I[j, i] != 0: continue
            x, y, z = ex + ux * t, ey + uy * t, ez + uz * t; ay = abs(y); v = .190 * (470. - x) - ay; e = max(t * eps, .02)
            if M[j, i] != 0:
                if abs(ay - 38.) < .8 and x > -20. and z < 3.:                                              # the walls of the cleft between its two points
                    w = z + .32 * v; k = math.floor(w / 5.5); b = (.16 + .44 * math.exp(-max(w, 0.) / 7.)) * (.8 + .4 * h2(k, math.floor(x / 31.))); M[j, i] = 0; T[j, i] = b * (1. - _bar(w - (k + .5) * 5.5, .25, e)); F[j, i] = th; P[j, i] = pitch
                continue
            if z < 1. and abs(z + .32 * v) < 5. and v > -.5:                                                 # the belly
                sg = 1. if y > 0 else -1.; de = uz - .0608 * ux - .32 * sg * uy
                if de > 1e-3: s = -(ez + .32 * (.190 * (470. - ex) - sg * ey)) / de; x, y = ex + ux * s, ey + uy * s; ay = abs(y); v = .190 * (470. - x) - ay; t = s; e = max(t * eps, .02)
                else: de = 1e-3
                base = G[0] + G[1] * math.exp(-t / G[2]) + G[3] * math.exp(-max(v, 0.) / G[4]) + T[j, i] * G[6]; q = ay - 27.; f = th; ee = e / max(de, .06) * .5                                             # ee: the same along the hull, where we look flat along it
                k = math.floor(q / 44.); b = q - (k + .5) * 44.; xr = math.floor(x / 50.) * 50.; hb = de * (x - xr) / max(ux, .05)
                if q < 0: base *= .55                                                                       # the keel, and what hangs beside the bay
                if hb < 4. and v > 1.5:                                                                     # a rib: the side of it that looks back at us, and its lower edge, which has the light
                    w = hb / 4.; er = e / 4.; base = min(base * 1.15 + .06, .74) * (.35 + .65 * w); base = base + (max(base, .86) - base) * clamp((w - .84) / (2 * er) + .5, 0., 1.) * min(1., .16 / er * .5); f = hb * 3.
                else:
                    c = 0.
                    if q < 0 and shut > 0 and -262. < x < -68.:                                             # the bay is shut: its doors lie over us, four fields of them between two ribs
                        a = (x - xr) - (math.floor((x - xr) / 12.5) + .5) * 12.5; ins = min(5.3 - abs(a), 11.2 - abs(ay - 13.6))
                        if ins > .35:
                            a2 = a + ux * 1.6 / de
                            if a2 > 5.0: base = .26 + base * .5                                              # it lies a little deeper: its far side
                            else: base *= .50
                        elif ins > 0: c = base + (max(.84 if a > 0 else .52, base) - base) * min(1., .35 / (ee if 5.3 - abs(a) < 11.2 - abs(ay - 13.6) else e) * .5)
                        else: base = min(base * 1.9 + .05, .5)
                    if q > 0 and v > 9.:
                        a = x - xr - 25.; a = a - math.floor(a / 15.4 + .5) * 15.4; far = abs(x - xr - 25.) < 23.1; w = abs(b) - 10.6                  # three hatches in a bay, two rows in a plane
                        if far and abs(w) < 8.2 and abs(a) >= 5.9: base *= .60 + .40 * cross
                        elif far and abs(w) < 8.2:
                            ins = min(8.2 - abs(w), 5.9 - abs(a))
                            if ins > .45:
                                s2 = 6. / de; a2, b2 = a + ux * s2, w + uy * s2 * (1. if y * b > 0 else -1.)
                                m = base * .60; base = m + ((.16 + base * .34 if a2 > 5.4 else .03) - m) * cross      # the far wall of it, or its dark
                            else: c = .78 if a > 0 and 5.9 - abs(a) <= .45 else .60; base = base * (.60 + .40 * cross)
                            if c > 0: c = base + (max(c, base) - base) * cross * min(1., .45 / (ee if a > 0 and 5.9 - abs(a) <= .45 else e) * .5)
                    jo = _bar(abs(b) - 22., .8, e) if q > -2. else 0.; base *= 1 - jo; base *= 1 - .8 * _bar(b, .35, e)                                # the joints: between two planes, and down the middle of each
                    if c > base: base = c; P[j, i] = 0.
                T[j, i] = base; F[j, i] = f
            elif z < -8. and ay < 29.:                                                                      # the fang
                xe = -285. + (z + 40.) * (65. / 332.); a = max(xe - x, 0.); base = G[5] * (.62 * math.exp(-a / 34.) + .40 * math.exp(-a / 210.) + .28 * math.exp(-t / 160.)); zz = -z / 46.; b = (zz - math.floor(zz + .5)) * 46.; h = math.floor(zz + .5); c = x + 19. * h; c = c - math.floor(c / 75. + .5) * 75.
                base *= (1 - _bar(b, .8, e)) * (1 - .9 * _bar(c, .8, e / max(abs(uy), .08))); T[j, i] = min(base * (.86 + .28 * h2(h, math.floor((x + 19. * h) / 75. + .5))), .62) + .25 * T[j, i] * G[6]; F[j, i] = th
            else: T[j, i] *= max(G[6], .4)
@functools.lru_cache(None)
def dust():
    """its windows, small as dust: in short rows in the black joints of the belly, along the hard edge, on the walls of the cleft, along the fang. Places and the way they look, in its own axes, and where a rib may stand before them"""
    r = np.random.default_rng(5); P, Q, K = [], [], []; q = np.zeros(N.NQ); q[0] = q[1] = 1.; put = lambda p, n, k=0.: (P.append(p), Q.append(n), K.append(k))
    for s in (-1., 1.):
        for x0 in np.arange(-1150., 400., 50.):
            for k in range(6):
                y = 27. + 44. * k
                if r.random() < .72:
                    x = x0 + r.uniform(5., 26.)
                    for _ in range(int(r.integers(3, 9))):
                        v = .190 * (470. - x) - y
                        if v > 12. and x < x0 + 47.: put((x, s * y, -.32 * v - .25), (0, 0, -1.), 1.)
                        x += 3.1
            for v in (4.2, 6.6):
                if r.random() < .6 and -700. < x0 < 160.:
                    x = x0 + r.uniform(4., 20.)
                    for _ in range(int(r.integers(4, 11))):
                        if x < x0 + 47.: put((x, s * (.190 * (470. - x) - v), -.32 * v - .25), (0, 0, -1.), 1.)
                        x += 2.7
        for x in np.arange(-10., 260., 3.2):
            for w in (4., 9.5, 15.):
                if r.random() < .42: put((x, s * 37.4, -.32 * (.190 * (470. - x) - 38.) + w), (0, -s, 0))
        for z in np.arange(-52., -350., -9.):
            on = r.random() < .8
            for x in np.arange(-290., -1080., -5.6):
                if not on or r.random() > .30: continue
                t = N._march(N.SHIP, q, x, s * 80., z, 0., -s, 0., 90.)
                if t > 0: put((x, s * (80. - t + .4), z), (0, s, 0))
    return np.array(P), np.array(Q), np.array(K)
def strand(img, Z, cam, pts, wide, reg, least=1.3, k=1., slack=6., most=9., hide=True):
    """a hard line along something: places in the world; wide: metres. It tapers with distance and never gets thinner than `least` pixels of 1920. What stands before it hides it. reg: one register, or one for every place"""
    h, w = Z.shape; q = w / 1920; pts = np.asarray(pts, float); v = pts - cam.eye; z = v @ cam.f; f = 1920 * cam.mm / 36; ok = z > 1.; z_ = np.where(ok, z, 1.); x, y = 960 + f * (v @ cam.r) / z_, 540 - f * (v @ cam.u) / z_; d = np.linalg.norm(v, axis=1); r = np.clip(np.asarray(wide) * f / z_, least, most) / 2
    i, j = np.clip((x * q).astype(int), 0, w - 1), np.clip((y * q).astype(int), 0, h - 1); see = ok & ((Z[j, i] > d - slack - d * .01) | (not hide)) & (x > -300) & (x < 2220) & (y > -300) & (y < 1380); reg = np.full(len(pts), reg) if np.isscalar(reg) else np.asarray(reg); m = {}
    for n in range(len(pts) - 1):
        if not (see[n] and see[n + 1]) or reg[n] < 0: continue
        a, b = V(x[n], y[n]), V(x[n + 1], y[n + 1]); t = b - a; l = np.hypot(*t)
        if l < 1e-6: continue
        o = V(-t[1], t[0]) / l; e = t / l * .3; m.setdefault(int(reg[n]), []).append(np.int32(np.round(np.array([a - e + o * r[n], b + e + o * r[n + 1], b + e - o * r[n + 1], a - e - o * r[n]]) * q * 16)))
    for g, L in m.items():
        s = np.zeros((h, w), np.uint8)
        for p in L: cv2.fillConvexPoly(s, p, 255, cv2.LINE_AA, 4)
        jj, ii = np.nonzero(s); a = (s[jj, ii] / 255. * k)[:, None].astype(np.float32); img[jj, ii] = img[jj, ii] * (1 - a) + LIN[g] * a
def rim_of(x): return np.where(x > -726., .190 * (470. - x), 227. + (-726. - x) * (183. / 489.))                                # half its width at x: the hull, and from -726 the barb
RIMX = np.concatenate([np.linspace(270., -726., 60), np.linspace(-740., -1215., 30)])
def hull(img, Z, cam, at, R, L, amb=.05, body=(.23, .42, 130., .34, 20., 1., .14), pitch=6.5, bay=1., cross=1.):
    h, w = Z.shape; things = [N.warship(at, R, 1., bay)]; I, D, M, T, F, K, P = N._raw(things, cam, L, w, h, amb, 1e6, True, pitch, 8., .22, w / 1920); C = cam.row(); A = np.asarray(R, float)
    _skin(M, T, F, P, I, D, C, np.asarray(at, float), A, .5 / (C[12] * w), np.array(body, float), pitch * w / 1920, float(cross), 1. if bay < .5 else 0.)
    im = N.cut(M, T, F, K, P, HR, HNR, .08, LIN); q = (I >= 0) & (D < Z); img[q] = im[q]; Z[q] = D[q]
def lights(img, Z, cam, at, R, rad=.11, least=.62):
    P, Q, K = dust(); A = np.asarray(R, float); at = np.asarray(at, float); u = P - A @ (cam.eye - at); de = u[:, 2] - .0608 * u[:, 0] + .32 * np.abs(u[:, 1]) * np.where(u[:, 1] * P[:, 1] > 0, -1., 1.)
    ok = (K == 0) | (de * (P[:, 0] % 50.) > 4. * np.maximum(u[:, 0], 0.)); N._spots(img, Z, cam.row(), (P[ok] @ A + at).astype(np.float64), (Q[ok] @ A).astype(np.float64), rad, least * Z.shape[1] / 1920, LIN[10], 6.)
BLK = N.R.copy(); BLK[N.GLOWM, :2] = 0
def fleet(img, Z, cam, things, L, amb=.03, ramps=None, pitch=6.5, near=1.):
    h, w = Z.shape; I, D, M, T, F, K, P = N._raw(things, cam, L, w, h, amb, 1e6, False, pitch, 8., .22, w / 1920); im = N.cut(M, T, F, K, P, N.R if ramps is None else ramps, N.NR, .08, LIN); q = (I >= 0) & (D < Z); img[q] = im[q]; Z[q] = D[q] * near
# ------------------------------------------------------------------ the dock
WR, WNR, WOWN = S.R.copy(), S.NR.copy(), S.OWN.copy(); W0 = S.NM; WR = np.concatenate([S.R, S.R]); WNR = np.concatenate([S.NR, S.NR]); WOWN = np.concatenate([S.OWN, S.OWN])                       # the same in white light: no paint, only bone
for _m in (S.STEEL, S.PIPE, S.TUBE, S.HULL, S.RING, S.WALL, S.LEDGE, S.TANKM, S.CRANE, S.FIXED, S.PLATE): WR[W0 + _m] = 0; WR[W0 + _m, :5] = (0, 1, 8, 9, 10); WNR[W0 + _m] = 5; WOWN[W0 + _m] = 1
def _dock_part(kind, img, Z, cam, P, lights_, at, A, amb, halo, pitch, white):
    h, w = Z.shape; C = S.seen(cam, at, A); r = S.window(C, w, h, S.LO[kind], S.HI[kind])
    if r is None: return
    q = np.maximum(np.maximum(np.array(S.LO[kind]) - C[:3], C[:3] - np.array(S.HI[kind])), 0); L = np.zeros((max(len(lights_), 1), 14))
    for n, l in enumerate(lights_): L[n, :len(l)] = l; L[n, 1:4] = A @ (np.array(l[1:4], float) - (0. if l[0] == 0 else np.asarray(at, float))); L[n, 7:10] = A @ np.array(l[7:10], float)
    M, T, F, K, z = S.trace(kind, w, h, r, C, P, L, 1000. + 1.2 * float(np.linalg.norm(C[:3])), amb, .45 / C[12] / w, max(.05, float(np.linalg.norm(q)) * .98))
    if white: M = np.where(M >= 0, M + W0, M)
    im = burin.engrave(M, T, F, K, WR, WNR, WOWN, pitch * w / 1920, .10, LIN); x0, y0, x1, y1 = r; I, D = img[y0:y1, x0:x1], Z[y0:y1, x0:x1]; on = (M >= 0) & (z < D)
    if halo > 0: k = cv2.dilate(on.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(halo * w / 3840)) + 1,) * 2)) > 0; I[k & ~on] = LIN[0]
    I[on] = im[on]; D[on] = z[on]
def dock(img, Z, cam, at, state, L, A=np.eye(3), amb=.12, halo=3., pitch=6.5, white=False):
    A = np.asarray(A, float); at = np.asarray(at, float)
    for k in range(3):
        Q = S.axes_of(state, k) @ A; P = S._numbers(state, k)
        for h, (o, B) in enumerate(S._arm_frames(state, k, Q)): _dock_part(h * 3 + k, img, Z, cam, P, L, at + o, B, amb, halo, pitch, white)
    P = S._numbers(state, 3); _dock_part(6, img, Z, cam, P, L, at, S.axes_of(state, 0) @ A, amb, halo, pitch, white); _dock_part(7, img, Z, cam, P, L, at, A, amb, halo, pitch, white)
# ------------------------------------------------------------------ cargo
FAM = [Y.POD, Y.DRUM, Y.TANKS, Y.SLAB, Y.PIPES]
def row(p0, go, step, n, seed, side=8., gap=.05, fam=None):
    """one row of cargo floating free, from p0 along go"""
    o = []; go = unit(go); base = math.degrees(math.atan2(go[1], go[0]))
    for k in range(n):
        if h2(k, seed + 21.) < gap: continue
        b = math.floor((k + 3 * seed + 60) / 7); o.append(Y.thing(FAM[int(h2(b, seed * 2.7 + 1) * 4.999)] if fam is None else fam, p0 + go * step * k, Y.turn(base + side * (h2(k, seed) - .5), 7 * (h2(k, seed + 3) - .5), 37 * seed + 25 * b), (math.floor(b * 7 + seed * 13),)))
    return o
BONE = np.concatenate([Y.R, Y.R]); BNR = np.concatenate([Y.NR, Y.NR]); BOWN = np.concatenate([Y.OWN, Y.OWN]); BONE[Y.NM:Y.NM + 40] = 0; BONE[Y.NM:Y.NM + 40, :5] = (0, 1, 8, 9, 10); BNR[Y.NM:Y.NM + 40] = 5; BOWN[Y.NM:Y.NM + 40] = 1; CAP = Y.CAPT.copy(); CAP[:40] = 9.
def yard(img, Z, cam, things, L, amb=.05, pitch=6.5, white=None, cone=None):
    """the first film's cargo into a picture of that size. white: lights in which it has no paint, only bone; cone: (lamp, way, tangent, radius at the lamp, how far it has got): only what stands in there"""
    h, w = Z.shape; O = np.array(things); C = cam.row(); B, s = Y.windows(O, cam, w, h); eps = .45 / cam.mm * 36 / w; I, D = Y._find(O, B, C, w, h, eps); M, T, F, K = Y._light(O, I, D, C, w, h, eps, np.array(L, float), amb, 1e6, 0, Y.CAPT, Y.GLOW, .22)
    if white is not None:
        at, d, k, r0, far = cone; v = O[:, 1:4] - at; u = v @ d; on = (u > 0) & (u < far) & (np.linalg.norm(v - u[:, None] * d, axis=1) < r0 + k * u)
        if on.any(): _, T2, _, _ = Y._light(O, I, D, C, w, h, eps, np.array(white, float), .02, 1e6, 0, CAP, Y.GLOW, .22); q = (I >= 0) & on[np.maximum(I, 0)]; T = np.where(q, T2, T); K = np.where(q, -1, K); M = np.where(q, M + Y.NM, M)
    size = s * O[:, 13] / (w / 1920); pit = np.where(size < 26., 0., np.clip(size / 14., 3.4, pitch)) * w / 1920; im = Y.cut(M, T, F, K, np.where(I >= 0, pit[np.maximum(I, 0)], 0.).astype(np.float32), BONE, BNR, BOWN, .08, LIN); q = (I >= 0) & (D < Z); img[q] = im[q]; Z[q] = D[q]
# ------------------------------------------------------------------ Y1
Y1_C = facing(0., 8., 0., 20)
Y1_NOD = 3.45                                                                                     # its nose is so many degrees down: then its belly, which gets deeper toward the stern, goes by over us at one height
Y1_V0, Y1_V1, Y1_TAU, Y1_Y = 300., 60., 2.4, -190.                                                # it comes at V0 metres a second and gets heavier: in the end V1. Y: where the lamp is at `prow_in`: 280 m behind the points of the prow
Y1_DOCK = V(150., 1230., -8.)
Y1_DAWN, Y1_EDGE = (610, 841), (1000, 828); Y1_PL = limb(Y1_C, (1000, 4200), Y1_EDGE, Y1_DAWN, 1.8, 7.5, .3)
def y1_sky(t): k = sm(3.9, cue('dawn_drowned'), t); return sky(limb(Y1_C, (1000, 4200), Y1_EDGE, Y1_DAWN, 1.8, mix(7.2, 3.6, k), .3), .3)          # the last of it is drawn in under the blade
Y1_CO = V(*page(Y1_C, Y1_PL[:3] * 100.)[:2]); Y1_CR = float(np.hypot(*(V(*Y1_EDGE) - Y1_CO)))     # the planet as a circle on the page, near enough
Y1_R = N.along(V(0, math.cos(math.radians(Y1_NOD)), -math.sin(math.radians(Y1_NOD))))
def y1_at(t):
    """where its lamp is. Its middle line passes to the left of us, its belly over us; from 4.6 on it comes down and closer, until the last frame"""
    s = t - cue('prow_in'); q = max(t - 4.4, 0.) / (LEN['Y1'] - 4.4); q = q * q * (1.6 - .6 * q); a = mix(-60., -42., q); over = mix(50., 27., q)
    return V(a, Y1_Y + Y1_V1 * s + (Y1_V0 - Y1_V1) * Y1_TAU * (1 - math.exp(-s / Y1_TAU)), over + 28.6 - .32 * abs(a))
def y1_rows():
    o = []
    for n, (x, y, z, k, f) in enumerate(((225, 265, -118, 26, Y.TANKS), (330, 420, -190, 26, Y.DRUM), (520, 760, 40, 26, Y.POD), (470, 640, -40, 26, None))): o += row(V(x, y, z), V(-.02 * (n < 2), 1., .055 * (n < 2)), 27., k, n + 1, fam=f)
    return o
Y1_ROWS = y1_rows()
def y1_left(x): return .5 * math.erfc((x - Y1_DAWN[0]) / 130.)                                       # how much of the dawn is still to be seen when something has covered it as far as x
def y1_fire(img, Z, cam, pts, k=1.):
    """an edge that slides over the dawn: a white line; right before the light it burns, E in the middle, D round that, and both run out along it"""
    q = np.array([page(cam, p)[:2] for p in pts]); r = np.hypot(q[:, 0] - Y1_CO[0], q[:, 1] - Y1_CO[1]) - Y1_CR; g = np.exp(-((q[:, 0] - Y1_DAWN[0]) / 150.) ** 2) * np.exp(-(r / 170.) ** 2) * k
    strand(img, Z, cam, pts, .8, 9, least=1.4, hide=False)
    for reg, wide, lo, up in ((13, 3.6, .05, .5), (14, 2.6, .30, .8)): v = np.clip((g - lo) / (1 - lo), 0, 1) ** up; strand(img, Z, cam, pts, wide * v, np.where(v > .02, reg, -1), least=.9, hide=False, most=12.)
def Y1(t, W, H):
    cam = Y1_C; at = y1_at(t); R = Y1_R; a = cue('white_comes'); img, Z = ground(cam, W, H, y1_sky(t)); d = unit(Y1_DOCK - at); far = float(np.linalg.norm(Y1_DOCK - at)); half = max(mix(12.5, 15., sm(4., 7.96, t)), math.degrees(math.atan(205. / max(far, 1.)))) if t > a - .4 else 12.5; run = sm(a - .30, a + .02, t); hit = sm(a - .06, a + .2, t)
    f = np.stack([np.linspace(-289, -350, 60), np.zeros(60), np.linspace(-60, -372, 60)], 1) @ R + at; q = [page(cam, p) for p in f]; warm = y1_left(q[30][0]) if q[30][2] > 1. else 1.
    P = S.state(turn=20 + 4 * t, t=t, every=True, lit=S.lit(mix(1., -.9, hit)))
    if hit < .5: L = [light(0, unit((-.6, -.35, .72)), .62, -1), light(0, unit((.7, -.5, .1)), .12, -1), light(0, unit((-.80, .30, -.25)), .9, 14)]
    else: L = [light(0, -d, 1.5, 10), light(0, unit((.7, -.5, .1)), .12, -1)]
    dock(img, Z, cam, Y1_DOCK, P, L, amb=.12 if hit < .5 else .05, white=hit >= .5)
    lamp_ = at + d * 20; reach = 60 + 3000 * run ** 2
    yard(img, Z, cam, Y1_ROWS, [Y.sun((-.85, .5, -.05), 1.2 * warm, 14), Y.sun((-.5, -.6, .7), .34, -1)], .05, white=[Y.lampl(lamp_, d, 1.6, 3000., 80., 5., 10)] if run > 0 else None, cone=(lamp_, d, math.tan(math.radians(half)), 28., reach * .8))
    L = [N.lampl(at + V(1500, 300, -250), V(-1500, -300, 250), 1.2, 1500., 180., 1.), N.lampl(at + V(300, 900, -1300), V(-300, -900, 1300), .3, 1500., 180., 1.), N.lampl(at + V(0, 6., 0), V(0, 1., 0), 2.2, 160., 86., 3.)]
    fast = float(np.linalg.norm(y1_at(t + .02) - y1_at(t - .02))) / .04; hull(img, Z, cam, at, R, L, cross=1. - .9 * sm(95., 185., fast)); lights(img, Z, cam, at, R)
    if cue('prow_in') + 1. < t < 5.5: fleet(img, Z, cam, [N.fighter(V(*(V(-100. - 65. * k, -3., -23.) @ R + at)), R, lamp=0., burn=0.) for k in range(3)], [], .0, BLK)          # three, far apart: a full row of them before the white slot flashed (44 % of a patch)
    e = np.stack([RIMX, -rim_of(RIMX), np.zeros(len(RIMX))], 1) @ R + at; strand(img, Z, cam, e, .55, 10, hide=False)
    if f[0, 1] > 20: y1_fire(img, Z, cam, f, 1. - sm(cue('dawn_drowned') - .15, cue('dawn_drowned') + .3, t))
    if run > 0: beam(img, Z, cam, lamp_, d, half, 28., 1., reach, near=0., level=(Y1_DOCK, mix(.44, .54, sm(a, 4.5, t)) + .12 * sm(4.5, 7.96, t)))
    return burin.down(img, 2)
# ------------------------------------------------------------------ Y9
Y9_Y0 = 570.                                                                                      # the ship's own way lies at this height of the page
Y9_C = facing(0., math.degrees(math.atan((Y9_Y0 - 540.) / 960)), 0., 18)
Y9_X, Y9_H = 215., 60.                                                                            # we are so far behind its lamp and so far below: right under the belly, before the fang
Y9_LAMP = V(0, Y9_X, Y9_H); Y9_HUB = ray(Y9_C, 960, 862) * 750.
Y9_AIM = unit(Y9_HUB - Y9_LAMP)
Y9_TIP = S.tip(0., -68., 0.)                                                                      # the dock lies under the light like a floor, an arm toward the lamp and two toward us
Y9_PL = limb(Y9_C, (960, 4300), (960, 800), (960, 800), .5, 26., .34); Y9_SKY = sky(Y9_PL, .3); Y9_R = Y.R.copy(); Y9_R[34, :6] = (0, 1, 1, 2, 2, 3)
# The troop ships go down on both sides of it, to two places beside its upper arm. They are drawn as if all that way were twice as long and they twice as large (nobody can measure it, and they never touch): so there is room for two complete rows, and the last ones are dust
Y9_END = ray(Y9_C, 960 + 172, 742) * 1420.; Y9_TOP = Y9_LAMP + V(54., 0., -16.); Y9_LONG = float(np.linalg.norm(Y9_END - Y9_TOP)); Y9_WAY = unit(Y9_END - Y9_TOP)
def y9_way(q, s):
    """a troop ship's place, s metres down the light, on the left or on the right, and its way"""
    m = V(q, 1, 1); return (Y9_TOP + Y9_WAY * s) * m, Y9_WAY * m
Y9_V, Y9_STEP, Y9_FIRST = 80., 120., 44.                                                           # metres a second; from one to the next; how near their end the first ones are at the end
def y9_gone(t):
    """how far they have come: they hang in the light and wait; at `down_the_light` all of them go, in step"""
    s = max(t - cue('down_the_light'), 0.); return Y9_V * (s * s / 1.4 if s < .7 else s - .35)
def Y9(t, W, H):
    cam = Y9_C; R = N.along(V(0, 1, 0)); img, Z = ground(cam, W, H, Y9_SKY, ramps=Y9_R); lamp_ = Y9_LAMP + Y9_AIM * 16
    P = S.state(turn=4 * (t - 2.), t=t, every=True, lit=S.lit(1.)); dock(img, Z, cam, Y9_HUB, P, [light(0, unit((0, -.10, .99)), .62, 10), light(0, unit((0, -.80, -.45)), .92, 14)], A=Y9_TIP, amb=.12)
    L = [N.lampl(Y9_LAMP + V(700, 100, -160), V(-700, -100, 160), .8, 1500., 180., 1.), N.lampl(Y9_LAMP + V(-700, 100, -160), V(700, -100, 160), .8, 1500., 180., 1.)]
    hull(img, Z, cam, Y9_LAMP, R, L, bay=.024); lights(img, Z, cam, Y9_LAMP, R)
    for q in (-1., 1.): strand(img, Z, cam, np.stack([RIMX, q * rim_of(RIMX), np.zeros(len(RIMX))], 1) @ R + Y9_LAMP, .55, 10, hide=False)
    s0 = Y9_LONG - Y9_FIRST - y9_gone(3.99) + y9_gone(t)
    for q in (-1., 1.):
        far, near = [], []
        for n in range(12):
            s = s0 - Y9_STEP * n
            if s < -75.: continue                                                                  # the next pair comes down out of the belly, which hides it until then
            at, d = y9_way(q, s); k = sm(70., 210., s); o = N.trooper(at, N.along(d, V(0, -.5, -.86))); (far.append(o) if k >= 1 else near.append((k, o)))
            if n % 3 == 1 and n < 9: p, d = y9_way(q, s + .5 * Y9_STEP); far.append(N.escort(p + V(q * mix(66., 40., s / Y9_LONG), 0, 14.), N.along(d, V(0, .4, .9))))
        fleet(img, Z, cam, far, [N.sun((-q, -.14, -.07), .86)], .02, BLK, near=.5)                      # steel: black, and one side of each looks at the light
        for k, o in near: fleet(img, Z, cam, [o], [N.sun((-q, mix(-.62, -.14, k), mix(-.30, -.07, k)), mix(.92, .86, k))], .03, BLK, near=.5)
    beam(img, Z, cam, lamp_, Y9_AIM, 20., 28., 1., 1500., near=0., fall=.72, front=.3, level=(Y9_HUB, .54))
    return burin.down(img, 2)
