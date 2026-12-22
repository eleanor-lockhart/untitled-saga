"""The Anarchist's body: one person, one stance, built once. Four costumes (one.py .. four.py) are hung on it.

In metres. The figure faces -y, z is up, +x is their LEFT (the picture's right). Soles at z = 0, crown at 1.86.
bones(...) works the pose out in Python and packs it in P; the @njit functions below read P. Nothing here is a costume.
    trace()  burin's tracer with two changes: a surface can be painted where it is hit, and the planet is a wide soft light from below
    ink()    burin's engraver, with a second set of ramps for whatever the planet lights
    sheet()  two cameras on one model, side by side"""
import math, sys
from pathlib import Path
import numpy as np, cv2
from numba import njit, prange
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import burin
from burin import *
from scipy.interpolate import PchipInterpolator
ROOT = Path(__file__).resolve().parents[4]
# ------------------------------------------------------------------ the pose
HIPR, KNR, ANR, HIPL, KNL, ANL, SHR, ELR, WRR, SHL, ELL, WRL, PEL, WAI, CHE, NCK, HED = [3 * i for i in range(17)]
HM, FR, FL, HAR, HAL, FREE = 51, 60, 62, 70, 226, 400            # head axes, foot headings, the two hands (ball + 19 capsules), what a costume wants to say
SK = .1165                                                         # one skull unit: half the height of the head
V = lambda *a: np.array(a, float)
unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)
def bend(a, c, l1, l2, pole):
    """where the elbow is"""
    d = c - a; L = min(np.linalg.norm(d), (l1 + l2) * .999); u = unit(d); q = (l1 * l1 - l2 * l2 + L * L) / (2 * L); h = math.sqrt(max(l1 * l1 - q * q, 0)); p = pole - u * (pole @ u)
    return a + u * q + unit(p) * h, a + u * L
def hand(w, f, n, right, curl=(.35, .45, .3), step=.10, thumb=(.55, .75, .35), tcurl=.35, g=.0125, fan=.05):
    """w wrist, f where the fingers point, n where the palm looks. curl: the three joints of a finger, in radians; step: more for each finger toward the little one"""
    f = unit(f); n = unit(n - f * (np.asarray(n, float) @ f)); s = np.cross(f, n) * (1 if right else -1); rows = []
    for off in (.030, .010, -.011, -.031): rows.append((*(w + s * off * .62 + f * .012), *(w + s * off + f * (.094 - abs(off - .005) * .25)), g * 1.28, g * 1.18))
    for i, (off, L) in enumerate(((.030, .078), (.010, .086), (-.011, .080), (-.031, .062))):
        p = w + s * off + f * (.094 - abs(off - .005) * .25); a = 0; d0 = unit(f + s * off * fan / .03)
        for k, q in enumerate((.46, .30, .26)):
            a += curl[k] + step * i; d = d0 * math.cos(a) + n * math.sin(a); p2 = p + d * L * q; rows.append((*p, *p2, g * (1.06 - .08 * k), g * (.98 - .08 * k))); p = p2
    p = w + s * .026 + f * .020 + n * .006; d = unit(s * thumb[0] + f * thumb[1] + n * thumb[2])
    for k, L in enumerate((.046, .034, .028)):
        p2 = p + d * L; rows.append((*p, *p2, g * (1.45 - .22 * k), g * (1.2 - .16 * k))); p = p2; d = unit(d * math.cos(tcurl) + unit(f * .6 - s * .5 + n * .3) * math.sin(tcurl))
    R = np.array(rows); c = R[:, :6].reshape(-1, 3).mean(0); r = max(np.linalg.norm(R[:, i:i + 3] - c, axis=1).max() for i in (0, 3)) + .03
    return np.concatenate([c, [r], R.ravel()])
def bones(wr=None, wl=None, handr=None, handl=None, poler=(-.7, .7, 0), polel=(.6, .8, 0), look=(26, 6, 0), free=()):
    """wr, wl: wrists. handr, handl: keyword sets for hand(). look: head yaw (toward +x), chin up, tilt, in degrees"""
    P = np.zeros(520); put = lambda i, v: P.__setitem__(slice(i, i + 3), v)
    put(HIPR, (-.146, .0, .985)); put(KNR, (-.132, -.034, .520)); put(ANR, (-.092, .030, .098))                    # the leg that carries
    put(HIPL, (.026, .0, .940)); put(KNL, (.140, -.130, .512)); put(ANL, (.225, -.060, .098))                       # the leg that does not
    put(PEL, (-.062, .0, 1.005)); put(WAI, (-.056, -.010, 1.165)); put(CHE, (-.044, .006, 1.345)); put(NCK, (-.050, .030, 1.540))
    sr, sl = V(-.202, .024, 1.465), V(.108, .010, 1.508); put(SHR, sr); put(SHL, sl)
    wr = V(-.300, -.075, .935) if wr is None else V(*wr); wl = V(.215, -.075, .960) if wl is None else V(*wl)
    e, w = bend(sr, wr, .305, .262, V(*poler)); put(ELR, e); put(WRR, w); e2, w2 = bend(sl, wl, .305, .262, V(*polel)); put(ELL, e2); put(WRL, w2)
    ya, pi, ro = [math.radians(q) for q in look]; F = V(math.sin(ya) * math.cos(pi), -math.cos(ya) * math.cos(pi), math.sin(pi)); X = V(math.cos(ya), math.sin(ya), 0); U = np.cross(F, X) * -1
    if U[2] < 0: U = -U
    X, U = X * math.cos(ro) + U * math.sin(ro), U * math.cos(ro) - X * math.sin(ro)
    put(HM, X); put(HM + 3, F); put(HM + 6, U); put(HED, V(-.052, -.006, 1.736))
    for i, a in ((FR, 6), (FL, 38)): a = math.radians(a); P[i:i + 2] = math.sin(a), math.cos(a)                    # toes out, toward +x
    h = dict(f=w - e, n=(1, .2, 0)); h.update(handr or {}); q = hand(w, right=True, **h); P[HAR:HAR + len(q)] = q
    h = dict(f=w2 - e2, n=(-1, .2, 0)); h.update(handl or {}); q = hand(w2, right=False, **h); P[HAL:HAL + len(q)] = q
    P[FREE:FREE + len(free)] = free; return P

# ------------------------------------------------------------------ parts
@njit(**J)
def limb(x, y, z, P, a, b, ra, rb): return cap(x, y, z, P[a], P[a + 1], P[a + 2], P[b], P[b + 1], P[b + 2], ra, rb)
@njit(**J)
def to_head(x, y, z, P):
    x -= P[HED]; y -= P[HED + 1]; z -= P[HED + 2]
    return (x * P[HM] + y * P[HM + 1] + z * P[HM + 2]) / SK, (x * P[HM + 3] + y * P[HM + 4] + z * P[HM + 5]) / SK, (x * P[HM + 6] + y * P[HM + 7] + z * P[HM + 8]) / SK
def loft(rows, n=256):
    """a garment as slices: rows of (z, centre x, centre y, half-width, half-depth), low to high"""
    r = np.array(rows, float); z = np.linspace(r[0, 0], r[-1, 0], n); return np.column_stack([z] + [PchipInterpolator(r[:, 0], r[:, k])(z) for k in range(1, r.shape[1])])
@njit(**J)
def slices(x, y, z, T, swell):
    n = T.shape[0]; u = clamp((z - T[0, 0]) / (T[n - 1, 0] - T[0, 0]), 0., .99999) * (n - 1); i = int(u); u -= i
    cx = T[i, 1] * (1 - u) + T[i + 1, 1] * u; cy = T[i, 2] * (1 - u) + T[i + 1, 2] * u; a = T[i, 3] * (1 - u) + T[i + 1, 3] * u + swell; b = T[i, 4] * (1 - u) + T[i + 1, 4] * u + swell
    px, py = x - cx, y - cy; k0 = math.sqrt((px / a) ** 2 + (py / b) ** 2); k1 = math.sqrt((px / (a * a)) ** 2 + (py / (b * b)) ** 2) + 1e-9
    d = k0 * (k0 - 1) / k1 if k0 > .25 else -.7 * min(a, b)
    return max(d, max(z - T[n - 1, 0], T[0, 0] - z))
@njit(fastmath=True, cache=True)
def fingers(x, y, z, P, o):
    d = ln(x - P[o], y - P[o + 1], z - P[o + 2]) - P[o + 3]
    if d > .03: return d
    d = 1e9; o += 4
    for k in range(19):
        q = cap(x, y, z, P[o], P[o + 1], P[o + 2], P[o + 3], P[o + 4], P[o + 5], P[o + 6], P[o + 7]); d = smin(d, q, .016 if k < 4 or k > 15 else .006); o += 8
    return d
@njit(fastmath=True, cache=True)
def boot(x, y, z, P, an, fo):
    """returns the distance and 0 upper, 1 sole. Heel under the ankle, toe 0.21 m ahead of it"""
    px, py = x - P[an], y - P[an + 1]; s, c = P[fo], P[fo + 1]; z0 = z; z = (z - P[an + 2] + .105) * 1.06; u = (px * s - py * c) * 1.10; v = (px * c + py * s) * 1.12; pt = P[432 + (fo - FR) // 2]; cp, sp = math.cos(pt), math.sin(pt); u, z = u * cp + (z - .105) * sp, (z - .105) * cp - u * sp + .105                 # u toward the toe, v across
    w = .040 + .010 * clamp(u / .16, 0., 1.); t = clamp(u, -.045, .165); q = math.hypot(u - t, v)
    so = smax(q - w - .006, abs(z - .020) - .020, .006); so = max(so, -(math.hypot(u - .035, z + .012) - .026))            # the arch under the instep
    up = cap(u, v, z, -.02, 0., .070, .150, 0., .062, .047, .046); kn = an - 3; kx, ky, kz = P[kn] - P[an], P[kn + 1] - P[an + 1], P[kn + 2] - P[an + 2]; kl = .15 / ln(kx, ky, kz); up = smin(up, cap(x, y, z0, P[an], P[an + 1], P[an + 2] - .02, P[an] + kx * kl, P[an + 1] + ky * kl, P[an + 2] + kz * kl, .050, .055), .05)
    up = smin(up, ell(u - .148, v, z - .056, .072, .056, .040), .02) - .003 * math.exp(-((u - .118 - v * v * 6) / .004) ** 2); up = max(up, .034 - z)
    return (so, 1) if so < up else (up, 0)
@njit(fastmath=True, cache=True)
def torso(x, y, z, P):
    """the person under the clothes, neck to crotch"""
    d = ell(x - P[CHE], y - P[CHE + 1], z - P[CHE + 2], .142, .102, .205); d = smin(d, ell(x - P[PEL], y - P[PEL + 1] - .008, z - P[PEL + 2] + .010, .142, .104, .115), .10)
    d = smin(d, ell(x - P[WAI], y - P[WAI + 1], z - P[WAI + 2], .112, .086, .13), .06)
    d = smin(d, limb(x, y, z, P, SHR, SHL, .052, .052), .09); return d
@njit(fastmath=True, cache=True)
def neck(x, y, z, P):
    d = cap(x, y, z, P[NCK], P[NCK + 1], P[NCK + 2] - .03, P[HED], P[HED + 1] + .025, P[HED + 2] - .06, .058, .054)
    return smin(d, cap(x, y, z, P[NCK] - .10, P[NCK + 1] + .01, P[NCK + 2] - .052, P[NCK] + .10, P[NCK + 1] + .01, P[NCK + 2] - .042, .035, .035), .09)
@njit(fastmath=True, cache=True)
def arm(x, y, z, P, s, e, w, g):
    d = limb(x, y, z, P, s, e, .053 + g, .040 + g); return smin(d, limb(x, y, z, P, e, w, .041 + g, .027 + g), .03)
@njit(fastmath=True, cache=True)
def leg(x, y, z, P, h, k, a, g):
    d = limb(x, y, z, P, h, k, .083 + g, .052 + g); d = smin(d, limb(x, y, z, P, k, a, .053 + g, .038 + g), .04)
    mx, my, mz = P[k] * .68 + P[a] * .32, P[k + 1] * .68 + P[a + 1] * .32 + .016, P[k + 2] * .68 + P[a + 2] * .32
    return smin(d, ell(x - mx, y - my, z - mz, .050 + g, .052 + g, .13), .04)
SKIN, LID, WHITE, IRIS, PUPIL = 10, 11, 12, 13, 14
@njit(fastmath=True, cache=True)
def head(x, y, z, open_, gx, gz):
    """a face nobody can place. Skull units, y forward. Straight nose, high cheekbones, level brow"""
    ax = abs(x); d = ell(x, y + .12, z - .28, .660, .84, .72); d = smin(d, ell(x, y - .22, z + .22, .50, .52, .76), .30)
    d = smin(d, cap(ax, y, z, .46, .00, -.48, .13, .50, -.84, .115, .12), .16); d = smin(d, ln(x, y - .58, z + .87) - .13, .14)
    d = smin(d, ell(ax - .41, y - .45, z + .15, .16, .19, .12), .16); d = smax(d, -ell(ax - .285, y - .84, z - .025, .19, .17, .125), .12)
    d = smin(d, cap(ax, y, z, .10, .70, .165, .47, .50, .20, .062, .05), .09)
    n = cap(x, y, z, 0., .70, .12, 0., .885, -.30, .052, .072); n = smin(n, ln(x, y - .895, z + .315) - .078, .05); n = smin(n, ell(ax - .095, y - .80, z + .355, .060, .085, .055), .06); d = smin(d, n, .08)
    d = smax(d, -(ln(ax - .06, y - .87, z + .405) - .026), .03)
    d = smin(d, ell(x, y - .725, z + .575, .20, .075, .045), .05); d = smin(d, ell(x, y - .72, z + .665, .17, .075, .055), .05); d = smax(d, -cap(ax, y, z, 0., .80, -.612, .21, .70, -.617, .012, .008), .02)
    d = smin(d, max(ell(ax - .70, y + .05, z + .02, .065, .16, .25), -ell(ax - .77, y - .0, z + .0, .05, .09, .15)), .04); m = SKIN
    ex, ey, ez = ax - .285, y - .585, z - .028; r = ln(ex, ey, ez); q = clamp(1 - (ex / .165) ** 2, 0., 1.); lid = r - .170
    up = ez - (open_ - .050) * q ** .7 + .02 * ex * 4 * .1; dn = -ez - .062 * q ** .7; lid = max(lid, min(min(-up, -dn), ey))
    if lid < d: d = lid; m = LID
    if r - .154 < d:
        d = r - .154; m = WHITE; qx = ex - gx * math.copysign(1., x); qz = ez - gz; rr = math.hypot(qx, qz)
        if rr < .078: m = IRIS
        if rr < .038: m = PUPIL
    return d, m

@njit(fastmath=True, cache=True)
def line(x, y, z, P, o, n, r):
    """a cable, a cord, a strap end: n points written into P at o"""
    d = 1e9
    for k in range(n - 1): q = o + 3 * k; d = min(d, cap(x, y, z, P[q], P[q + 1], P[q + 2], P[q + 3], P[q + 4], P[q + 5], r, r))
    return d
def on_head(P, X, Y, Z): return P[HED:HED + 3] + SK * (X * P[HM:HM + 3] + Y * P[HM + 3:HM + 6] + Z * P[HM + 6:HM + 9])
def curve(pts, n):
    p = np.array(pts, float); t = np.linspace(0, 1, len(p)); return PchipInterpolator(t, p)(np.linspace(0, 1, n)).ravel()
@njit(**J)
def ss(a, b, x): t = clamp((x - a) / (b - a), 0., 1.); return t * t * (3 - 2 * t)
@njit(**J)
def creases(x, y, z, P, e, amp, reach):
    """what cloth does at a joint: a few rolls about it, dying away"""
    q = ln(x - P[e], y - P[e + 1], z - P[e + 2]); return amp * math.sin(q * 85. + (z - P[e + 2]) * 40.) * math.exp(-(q / reach) ** 2)
@njit(fastmath=True, cache=True)
def sleeve(x, y, z, P, s, e, w, g):
    """cut from cloth, not blown up: straight tubes, a sunk seam at the shoulder, a cuff with a flat end"""
    d = limb(x, y, z, P, s, e, .043 + g, .036 + g)
    ux, uy, uz = P[e] - P[s], P[e + 1] - P[s + 1], P[e + 2] - P[s + 2]; q = ln(ux, uy, uz); t = ((x - P[s]) * ux + (y - P[s + 1]) * uy + (z - P[s + 2]) * uz) / q
    d = smin(d, cap(x, y, z, P[NCK] * .7 + P[s] * .3, P[NCK + 1], P[NCK + 2] - .022, P[s], P[s + 1], P[s + 2], .044 + g * .5, .040 + g * .8), .05) + .0035 * math.exp(-((t - .035) / .004) ** 2)
    ux, uy, uz = P[w] - P[e], P[w + 1] - P[e + 1], P[w + 2] - P[e + 2]; q = ln(ux, uy, uz); t = ((x - P[e]) * ux + (y - P[e + 1]) * uy + (z - P[e + 2]) * uz) / q - q
    f = limb(x, y, z, P, e, w, .037 + g, .030 + g) - (.005 if t > -.062 else 0.); f = smax(f, t - .004, .004)
    return smin(d, f, .02) + creases(x, y, z, P, e, .004, .09)
@njit(fastmath=True, cache=True)
def trouser(x, y, z, P, h, k, a, g):
    d = limb(x, y, z, P, h, k, .080 + g, .055 + g); d = smin(d, limb(x, y, z, P, k, a, .056 + g, .044 + g), .04)
    return d + creases(x, y, z, P, k, .006, .12) + .006 * math.sin(z * 95. + x * 14.) * ss(.32, .14, z)
@njit(**J)
def boots(x, y, z, P):
    a, s = boot(x, y, z, P, ANR, FR); b, t = boot(x, y, z, P, ANL, FL); return (a, s) if a < b else (b, t)
# ------------------------------------------------------------------ the camera's pass
SUNC, PLAN = 10, 14
@njit(parallel=True, fastmath=True)
def trace(scene, phase, paint, W, H, C, P, S, G, lamp, skip, amb, eps, far):
    """S: toward the sun, power. G: toward the planet, power. lamp: a small kept light (x, y, z, power, reach); skip: a material nothing is shadowed by"""
    M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); K = np.full((H, W), -1, np.int8); Z = np.full((H, W), 1e9, np.float32)
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W
            dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t = .3; m = -1
            for _ in range(260):
                d, mm = scene(C[0] + dx * t, C[1] + dy * t, C[2] + dz * t, P)
                if d < eps * t + 1e-5: m = mm; break
                t += d * .85
                if t > far: break
            if m < 0: continue
            x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = max(2.5e-4, t * eps * 1.5)
            a = scene(x + e, y - e, z - e, P)[0]; b = scene(x - e, y - e, z + e, P)[0]; c = scene(x - e, y + e, z - e, P)[0]; g = scene(x + e, y + e, z + e, P)[0]
            nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n
            oc = 0.; w = 1.
            for q in range(1, 5): hh = .016 * q * 1.6; oc += max(hh - scene(x + nx * hh, y + ny * hh, z + nz * hh, P)[0], 0.) / hh * w; w *= .6
            ao = clamp(1 - .45 * oc, .12, 1.); ox, oy, oz = x + nx * e * 3, y + ny * e * 3, z + nz * e * 3
            v = 0.; nl = nx * S[0] + ny * S[1] + nz * S[2]
            if nl > 0:
                sh = 1.; s = max(.003, 4 * e)
                for _ in range(80):
                    if s > 2.2: break
                    d, mm = scene(ox + S[0] * s, oy + S[1] * s, oz + S[2] * s, P)
                    if d < .0005 + e * .2: sh = 0.; break
                    sh = min(sh, 30 * d / s); s += max(d * .9, .0025 + e)
                v = S[3] * nl * clamp(sh, 0., 1.) * (.6 + .4 * ao)
            u = 0.; nl = (nx * G[0] + ny * G[1] + nz * G[2] + .22) / 1.22
            if nl > 0:
                sh = 1.; s = .012
                for _ in range(40):
                    if s > .55: break
                    d, mm = scene(ox + G[0] * s, oy + G[1] * s, oz + G[2] * s, P)
                    if mm == skip or mm == skip + 1: d = max(d, .05)
                    sh = min(sh, .25 + 5 * d / s)
                    if sh <= .02: sh = 0.; break
                    s += max(d * .9, .008)
                u = G[3] * nl * clamp(sh, 0., 1.) * (.3 + .7 * ao)
            tone = amb * ao * (.7 + .3 * nz) + v + u * (1 if u > v * 1.35 else .30); cls = SUNC if v * 1.35 >= u else PLAN
            if v + u < .02: cls = -1
            if cls == PLAN: tone = min(tone, .97)
            if lamp[3] > 0:
                lx, ly, lz = lamp[0] - x, lamp[1] - y, lamp[2] - z; D = ln(lx, ly, lz); q = lamp[3] / (1 + (D / lamp[4]) ** 2) * max((nx * lx + ny * ly + nz * lz) / D + .1, 0.) * ao
                if q > .02 and q > v * .8 and q > u * .8: tone += q; cls = 15
            m2 = paint(x, y, z, nx, ny, nz, m, P); M[j, i] = m2; T[j, i] = tone; K[j, i] = cls; Z[j, i] = t; F[j, i] = phase(x, y, z, nx, ny, nz, m2, P)
    return M, T, F, K, Z
def ink(M, T, F, K, ramps, pitch, gap=.10):
    """ramps: {material: (by the sun, by the planet)}; a ramp whose last entry is None ends in the colour of the light. burin.engrave does the cutting."""
    R = np.zeros((128, 8), np.int64); N = np.full(128, 2, np.int64); own = np.ones(128, np.int64); M2 = M.copy()
    for m, (a, b) in ramps.items():
        for q, r in ((m, a), (m + 64, b)):
            r = list(r)
            if r[-1] is None: own[q] = 0; r[-1] = r[-2]
            R[q, :len(r)] = r; N[q] = len(r)
    M2[(M >= 0) & (K == PLAN)] += 64; return burin.engrave(M2, T, F, K, R, N, own, pitch, gap, burin.LIN)

# ------------------------------------------------------------------ the sheet
AZ = 30.                                                                      # how far round to their left the camera stands
def turn(v, az):
    """a direction in the picture's terms (right, away, up) to the world's"""
    a = math.radians(az); v = unit(v); return V(v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a), v[2])
def eye(at, az, dist, up): a = math.radians(az); return V(at[0] + dist * math.sin(a), at[1] - dist * math.cos(a), at[2] + up)
BG = 60
SUN, GLOW = (-.74, -.56, .52), (.40, -.50, -.86)
def panel(d, cam, W, H, ss, P, az, fill, pitch, key=None, low=None, amb=.12, sun=1.0, glow=1.25):
    w, h = W * ss, H * ss; S = np.array([*turn(key or d.get('sun', SUN), az), d.get('sunk', sun)]); G = np.array([*turn(low or d.get('glow', GLOW), az), d.get('glowk', glow)])
    M, T, F, K, Z = trace(d['scene'], d['phase'], d['paint'], w, h, cam.row(), P, S, G, np.array(d.get('lamp', (0, 0, 0, 0, 1)), float), d.get('skip', -9), d.get('amb', amb), .5 / cam.mm * 36 / w, 40.)
    fill(M, T, F, K, w, h, ss)
    for m, v in d.get('lit', {}).items(): T[M == m] = v; K[M == m] = -1
    for m, v in d.get('least', {}).items(): T[M == m] = np.maximum(T[M == m], v)
    img = ink(M, T, F, K, d['ramps'], pitch * ss); k = d.get('bloom')
    if k:
        g = np.where((M == k[0])[..., None], burin.LIN[k[1]], 0).astype(np.float32); g = cv2.resize(g, (w // 4, h // 4), interpolation=cv2.INTER_AREA); q = H * ss / 1080 / 4 * k[3] * (cam.mm / 36 * W / H) / 3
        img += cv2.resize(sum(cv2.GaussianBlur(g, (0, 0), max(s * q, .6)) * c for s, c in ((8, .5), (30, .5), (90, .5))), (w, h)) * k[2]
    return M, burin.down(img, ss)
def limb_of(cx, cy, r, thick, reach, wall=.50, n=8.):
    """the backdrop: a plain dark wall, and the planet's lit edge. Everything in fractions of the panel's height, measured from its left bottom corner"""
    def f(M, T, F, K, w, h, ss):
        j, i = np.mgrid[:h, :w].astype(np.float32); x, y = i / h, (h - j) / h; q = np.hypot(x - cx, y - cy) - r; v = M < 0
        M[v] = BG; T[v] = (wall + .5 * np.exp(-np.maximum(q, 0) / max(reach * 4, 1e-6)) if reach > 0 else np.full_like(x, wall))[v]; F[v] = (q * 60)[v]
        if reach > 0:
            up = v & (q > 0) & (q < reach * 2.5); T[up] = (.98 - .65 * q / (reach * 2.5))[up]; F[up] = (q * 120)[up]; M[up] = BG + 1
            p = v & (q <= 0); M[p] = BG + 2; T[p] = np.clip(1 - (-q / thick), .0, 1)[p]; F[p] = (q * 120)[p]
        K[v] = -1
    return f
BACK = {BG: ([0, 1, 2], [0, 1, 2]), BG + 1: ([1, 2, 2, 3], [1, 2, 2, 3]), BG + 2: ([0, 1, 2, 14, 14], [0, 1, 2, 14, 14])}
def sheet(d, out, scale=1., ss=2, only=''):
    W, H = int(1920 * scale), int(1080 * scale); wl = W // 3; W2 = W - wl; P = d['P']; d['ramps'] = {**BACK, **d['ramps']}; ims = []
    if only != 'head':
        at = V(*d.get('at', (-.005, 0, .925))); D = 8.2; mm = d.get('mm', .88 * H / wl * D / 1.86 * 36); az = d.get('az', AZ)
        cam = Cam(eye(V(at[0], at[1], .62), az, D, 0.), at, mm); ims.append(panel(d, cam, wl, H, ss, P, az, d['back'][0], 5.6 * scale + .8)[1])
    if only != 'body':
        at = V(*d.get('hat', (-.03, 0, 1.665))); tall = d.get('tall', .58); D = 2.6; az = d.get('haz', AZ + 14); cam = Cam(eye(V(at[0], at[1], at[2]), az, D, d.get('hup', -.16)), at, H / W2 * D / tall * 36)
        ims.append(panel(d, cam, W2, H, ss, P, az, d['back'][1], 7.4 * scale + .8, key=d.get('headsun', (-.62, -.66, .46)), low=d.get('headglow', (.72, -.30, -.62)))[1])
    img = np.hstack(ims)
    if len(ims) == 2: g = max(2, int(4 * scale)); img[:, wl - g:wl + g] = (burin.SRGB[0] * 255).astype(np.uint8)
    Path(out).parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(out), img[..., ::-1]); return img
def cli(d, n):
    a = sys.argv[1:]; only = 'head' if '--head' in a else 'body' if '--body' in a else ''; small = '--small' in a
    sheet(d, ROOT / (f'out/designs/pilot_{n}.png' if not small and not only else f'out/designs/wip/p{n}{only}.png'), .5 if small else 1., 2, only)

# ------------------------------------------------------------------ nobody in particular: the body, to check the stance
SUIT, SOLE, GLOVE, DECK = 20, 21, 22, 23
@njit(fastmath=True)
def bare(x, y, z, P):
    d = torso(x, y, z, P); d = smin(d, min(leg(x, y, z, P, HIPR, KNR, ANR, 0.), leg(x, y, z, P, HIPL, KNL, ANL, 0.)), .03)
    d = smin(d, min(arm(x, y, z, P, SHR, ELR, WRR, 0.), arm(x, y, z, P, SHL, ELL, WRL, 0.)), .025); m = SUIT
    q = min(fingers(x, y, z, P, HAR), fingers(x, y, z, P, HAL))
    if q < d: d = q; m = GLOVE
    for k in range(2):
        q, s = boot(x, y, z, P, ANR if k == 0 else ANL, FR if k == 0 else FL)
        if q < d: d = q; m = SOLE if s else SUIT
    X, Y, Z = to_head(x, y, z, P); q = ln(X, Y, Z) - 1.35
    if q * SK < d:
        if q > .3: d = q * SK
        else:
            q, mm = head(X, Y, Z, .075, 0., 0.); q = smin(q * SK, neck(x, y, z, P), .02)
            if q < d: d = q; m = mm
    elif neck(x, y, z, P) < d: d = neck(x, y, z, P)
    return d * .95, m
@njit(fastmath=True)
def bare_phase(x, y, z, nx, ny, nz, m, P): return z * 90
@njit(**J)
def plain(x, y, z, nx, ny, nz, m, P): return m
SKY = (limb_of(.30, -2.32, 2.42, .05, .05), limb_of(.95, -3.36, 3.62, .05, .06))
# what things are made of here: (by the sun, by the planet)
CLOTH = ([0, 1, 2, 2, 8, None], [0, 0, 1, 2, 3, 14]); PALE = ([0, 1, 8, 9, None], [0, 1, 2, 3, 3, 14]); DARK = ([0, 0, 1, 2, 8], [0, 0, 1, 2, 2, 14]); STEEL = ([0, 1, 8, 9, 10], [0, 1, 2, 3, 14]); WORK = ([0, 2, 14, 14, None], [0, 2, 14, 14]); FLESH = ([0, 2, 3, 14, None], [0, 2, 3, 14, 14])
GREY = ([0, 1, 8, 9, 10], [0, 1, 2, 14])
if __name__ == '__main__':
    cli(dict(scene=bare, phase=bare_phase, paint=plain, P=bones(), ramps={**{m: GREY for m in range(10, 30)}, IRIS: ([0, 0], [0, 0]), PUPIL: ([0, 0], [0, 0]), WHITE: ([8, 9, 10], [8, 9, 10])},
             back=SKY), 0)
