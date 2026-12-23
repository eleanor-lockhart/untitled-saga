"""S1: the lost box, whole, in the dark tunnel, turning. A thin line of cyan comes round from far off like the hand of a clock, goes over the cage, strut after strut, and for an instant what is seen is the sign from the warship's table, a square crossed corner to corner. It goes on.
The tank and its cage are saga/dock/orbit/crate.py's (metres); the tunnel is saga/shift/tunnel/bore.py. The line is one plane of light that turns about the way we look down the tunnel, so on the page it is a straight hand whose pivot is the place where the tunnel vanishes. Its period is the period of the round screen in A12: 2.4 seconds."""
import crimson, old; old.use('shift/tunnel')
import math
import numpy as np, cv2, burin
from numba import njit, prange
from burin import ln, clamp, cyl, LIN, light
from tools import sm, mix
from clock import cue
import bore as B
TANK, BAND, CAGE, DISC, LIT = range(5)
R = np.zeros((5, 8), np.int64); NR = np.zeros(5, np.int64); OWN = np.zeros(5, np.int64)
for _k, _v in {TANK: [0, 1, 2, 14, 14, 15], BAND: [0, 1, 2, 3, 8, 9], CAGE: [0, 1, 2, 3, 8, 9], DISC: [0, 1, 2, 3, 8, 9], LIT: [3, 11, 12, 12, 12]}.items(): R[_k, :len(_v)] = _v; NR[_k] = len(_v)
OWN[LIT] = 1; A_, B_ = 2.55, 2.30
@njit(fastmath=True)
def hyp(a, b): return math.sqrt(a * a + b * b)
@njit(fastmath=True)
def crate(x, y, z):
    ax, ay, az = abs(x), abs(y), abs(z); bd = max(ax - 3.4, max(ay, az) - 2.6)
    if bd > 1.: return bd, CAGE
    r = ln(x, y, z); d = r - 1.95; m = TANK; g = hyp(y, z)
    d = max(d, -max(abs(ax - .62) - .035, 1.90 - r)); t = max(abs(r - 1.98) - .10, ax - .22)
    if t < d: d = t; m = BAND
    t = max(abs(r - 2.02) - .08, min(ay, az) - .09); t = min(t, min(cyl(y, z, ax - 2.02, .62, .22, .06), cyl(y, z, ax - 2.35, .26, .36, .04)))
    if t < d: d = t; m = BAND
    ex, ey, ez = ax - A_, ay - B_, az - B_; q = .17                                                     # twelve edges
    t = min(max(hyp(ey, ez) - q, ax - A_ - q), min(max(hyp(ex, ez) - q, ay - B_ - q), max(hyp(ex, ey) - q, az - B_ - q)))
    t = min(t, max(hyp((ay - az) * .7071, ex) - .17, max(ay, az) - B_)); l = 1 / math.sqrt(A_ * A_ + B_ * B_)     # crossed ends, and one bar corner to corner on each side
    t = min(t, max(hyp((x * B_ - z * A_) * l, ey) - .10, ax - A_)); t = min(t, max(hyp((x * B_ + y * A_) * l, ez) - .10, ax - A_))
    if t < d: d = t; m = CAGE
    t = max(max(ay, az) - .34, abs(ax - A_ - .06) - .16)                                               # a small plate where the bars cross
    if t < d: d = t; m = DISC
    return d, m
@njit(parallel=True, fastmath=True, cache=True)
def trace(W, H, win, C, L, amb, eps):
    """-> material, tone, line, whose light, distance, and for each point how far along the box it is"""
    x0, y0, x1, y1 = win; M = np.full((y1 - y0, x1 - x0), -1, np.int16); T = np.zeros(M.shape, np.float32); Fz = np.zeros(M.shape, np.float32); K = np.full(M.shape, -1, np.int8); Z = np.full(M.shape, 1e9, np.float32); X = np.zeros(M.shape, np.float32)
    for jj in prange(y1 - y0):
        for ii in range(x1 - x0):
            j = jj + y0; i = ii + x0; sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t = .1; m = -1; mm = -1
            for _ in range(200):
                d, mm = crate(C[0] + dx * t, C[1] + dy * t, C[2] + dz * t)
                if d < eps * t + 1e-5: m = mm; break
                t += d * .9
                if t > 400.: break
            if m < 0: continue
            x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = max(4e-4, t * eps * 1.5)
            a = crate(x + e, y - e, z - e)[0]; b = crate(x - e, y - e, z + e)[0]; c = crate(x - e, y + e, z - e)[0]; g = crate(x + e, y + e, z + e)[0]; nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n
            oc = 0.; w = 1.
            for q in range(1, 4): hh = .12 * q; oc += max(hh - crate(x + nx * hh, y + ny * hh, z + nz * hh)[0], 0.) / hh * w; w *= .6
            ao = clamp(1 - .5 * oc, .15, 1.); tone = amb * ao; best = 0.; cls = -1
            for l in range(L.shape[0]):
                q = L[l]; lx, ly, lz, pw, kl = q[1], q[2], q[3], q[4], int(q[5])
                nl = nx * lx + ny * ly + nz * lz
                if nl <= .02: continue
                s = max(.01, 4 * e); ox, oy, oz = x + nx * e * 3, y + ny * e * 3, z + nz * e * 3; sh = 1.
                for _ in range(60):
                    d = crate(ox + lx * s, oy + ly * s, oz + lz * s)[0]
                    if d < .001 + e * .2: sh = 0.; break
                    s += max(d * .95, .01 + e)
                    if s > 14.: break
                if sh <= 0: continue
                v = pw * nl * (.5 + .5 * ao); tone += v
                if v > best: best = v; cls = kl
            M[jj, ii] = m; X[jj, ii] = x; T[jj, ii] = tone; K[jj, ii] = cls if best > .3 * tone else -1; Z[jj, ii] = t; Fz[jj, ii] = (x * .8 + z * .6) * 9. if m == TANK else (x + .7 * z + .4 * y) * 8.
    return M, T, Fz, K, Z, X
class Eye:
    def __init__(s, eye, A, mm): s.eye = np.array(eye, float); s.r, s.f, s.u = (np.array(v, float) for v in A); s.mm = mm
    def row(s): return np.concatenate([s.eye, s.f, s.r, s.u, [s.mm / 36.]])
def unit(v): v = np.array(v, float); return v / np.linalg.norm(v)
U, MM = .0045, 34; K_ = 1920 * MM / 36; PIVOT, BOX, FAR = (1290., 405.), (716., 590.), 16.2      # on the page (1920 by 1080): where the tunnel vanishes, where the box hangs; how many metres off
PERIOD = 2.4; TURN = 360. / PERIOD
_b = -math.atan((540 - PIVOT[1]) / K_); _a = -math.atan((PIVOT[0] - 960) * math.cos(_b) / K_); _f = np.array([math.sin(_a) * math.cos(_b), math.cos(_a) * math.cos(_b), math.sin(_b)]); _r = np.array([math.cos(_a), -math.sin(_a), 0.]); AXES = (_r, _f, np.cross(_r, _f))
def camera(t): return Eye((0, .0006 * t, 0), AXES, MM)
def box_axes(at, eye, t):
    """it turns a little all the time, and at the instant its end is square to us"""
    s = t - cue('scanned') - .06; X = unit(eye - at); Y = unit(np.cross((0, 0, 1.), X)); Z = np.cross(X, Y); a, b, c = math.radians(-15. * s), math.radians(5.5 * s), math.radians(4. * s)
    X, Y = X * math.cos(a) + Y * math.sin(a), Y * math.cos(a) - X * math.sin(a); X, Z = X * math.cos(b) + Z * math.sin(b), Z * math.cos(b) - X * math.sin(b); Y, Z = Y * math.cos(c) + Z * math.sin(c), Z * math.cos(c) - Y * math.sin(c); return np.array([X, Y, Z])
CORNER = math.degrees(math.atan2(PIVOT[1] - (BOX[1] - 300), BOX[0] - 310 - PIVOT[0]))       # which way from the pivot the last corner of the box is that it meets (degrees, from three o'clock against the clock)
def hand(t): return CORNER - TURN * (t - cue('scanned') - .06)
def reach(t):
    """how long the hand is on the page, in pixels from the pivot. It comes from far off, is as long as the picture while it goes over the box, and goes on, turning, down into the depth where it came from: two more seconds of nothing found"""
    s = cue('scanned'); return min(26. * math.exp(2.1 * t), 1500. * math.exp(-2.5 * max(t - s - .42, 0.)))
HOLD = .45                                                                                 # seconds after `scanned` that the sign stands; then it dies away in three frames
def wall_view(*a, **k):
    """bore.view, and with it the phase of the wall's own lines (p.F)"""
    full = B.look; got = []
    def look(*q): got.append(full(*q)); return got[0]
    B.look = look
    try: p = B.view(*a, **k)
    finally: B.look = full
    p.F = got[0][2]; return p
BEHIND, GLOW = 32., np.array([[0, r] for r in (12, 11, 3) for _ in range(3)], np.int64)       # degrees that the light on the wall reaches back; its registers, from the line backwards
def touch(p, img, near, a0, past, rho, q, free):
    """where the line ends it touches the wall, and there the wall shows it: a short arc of light on the rings at that depth, cut in the rings' own lines, brightest at the end of the line and thinner and thinner behind it. free: where the wall is seen"""
    h, w = rho.shape; b = min(6. + .014 * near, 20.); e = np.radians(a0 + np.linspace(-2., BEHIND, 24)); x = np.concatenate([PIVOT[0] + (near + d) * np.cos(e) for d in (-2 * b, 2 * b)]) * q; y = np.concatenate([PIVOT[1] - (near + d) * np.sin(e) for d in (-2 * b, 2 * b)]) * q
    x0, x1, y0, y1 = max(int(x.min()) - 2, 0), min(int(x.max()) + 3, w), max(int(y.min()) - 2, 0), min(int(y.max()) + 3, h)
    if x1 - x0 < 3 or y1 - y0 < 3: return
    c = (slice(y0, y1), slice(x0, x1)); u, r, m = past[c], rho[c], p.M[c]; back = np.where(u < BEHIND, 1 - u / BEHIND, np.where(u > 358.5, 1 - (360. - u) / 1.5, 0.)); off = ((r - near) / b) ** 2; T = back ** .8 * np.exp(-off); T = np.where(back > 1 - 2.5 / BEHIND, T, np.minimum(T, .78)).astype(np.float32)      # how much of the ring's lines is lit; between them it is as dark as it was
    far = (1 - back) * BEHIND + 7. * off; M = (np.where(m >= 0, (m >> 2) % 2, 2) + 3 * ((far > 10.).astype(int) + (far > 20.))).astype(np.int16); M[(T < .10) | ~free[c]] = -1; F = np.where(m >= 0, p.F[c], r * q / (6.5 * w / 1920)).astype(np.float32)      # beyond the last ring that is seen the wall goes on: circles round the pivot
    img[c] = np.maximum(img[c], burin.engrave(M, T, F, np.full(M.shape, -1, np.int8), GLOW, np.full(9, 2, np.int64), np.ones(9, np.int64), 6.5 * w / 1920, .08, LIN))
def S1(t, W, H):
    s = cue('scanned'); cam = camera(t); p = wall_view(cam, B.state('violet', d=.40, at=60 + .1 * t, gain=.09, cap=.56, lean=0., bend=0., slip=.8, black=None, glow=0., haze=.16, fill=.32, side=1., turn=0., rate=.1 / 24, ahead=9., back=9., bright=.36), W, H); img, Zp = p.img, p.Z; h, w = Zp.shape; q = w / 1920
    # the box
    k = K_; at = cam.eye + (cam.f + cam.r * (BOX[0] - 960) / k + cam.u * (540 - BOX[1]) / k) * FAR * U; A = box_axes(at, cam.eye, t); C = np.concatenate([A @ (cam.eye - at) / U, A @ cam.f, A @ cam.r, A @ cam.u, [cam.mm / 36]])
    P = np.array([[a, b, d] for a in (-3.3, 3.3) for b in (-2.6, 2.6) for d in (-2.6, 2.6)]) - C[:3]; dep = P @ C[3:6]; x = w / 2 + w * C[12] * (P @ C[6:9]) / dep; y = h / 2 - w * C[12] * (P @ C[9:12]) / dep; r = (max(int(x.min()) - 9, 0), max(int(y.min()) - 9, 0), min(int(x.max()) + 9, w), min(int(y.max()) + 9, h))
    L = np.array([light(0, tuple(A @ unit(v)), pw, c) for v, pw, c in (((-.5, -.45, .75), .43, -1), ((.8, .35, -.25), .34, 3))], float); M, T, F, K, Z, X = trace(w, h, r, C, L, .10, .45 / C[12] / w)
    # the hand of the clock, over everything
    a0 = hand(t); near = reach(t); jj, ii = np.mgrid[0:h, 0:w].astype(np.float32); dx, dy = (ii + .5) / q - PIVOT[0], PIVOT[1] - (jj + .5) / q; rho = np.hypot(dx, dy); past = np.degrees(np.arctan2(dy, dx)) - a0; past = past - 360 * np.floor(past / 360)      # degrees since it went by, 0 .. 360
    on = M >= 0; sub = (slice(r[1], r[3]), slice(r[0], r[2])); cage = on & ((M == CAGE) | (M == DISC)); front = cage & (np.abs(X) > A_ - .42) & (X > 0); ago = past[sub] / TURN * 24
    here = s - .46 < t < s + .46; after = max(t - s - HOLD, 0.) * 24; went = (rho[sub] < near) | (t > s); held_ = np.where(front, (ago < (t - s + .50) * 24) & (t > s - .46) & (after < 3.), here & (ago < 2.2)); lit = cage & went & held_; T = np.where(lit, np.clip(.34 + .80 * T + .20 * (front & (t > s + .05)), 0, 1) * (1 - after / 3.4), T); M = np.where(lit, LIT, M).astype(M.dtype)
    im = burin.engrave(M, T, F, K, R, NR, OWN, 6.5 * w / 1920, .10, LIN); I_ = img[sub]; edge = cv2.dilate(on.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(2.5 * q)) + 1,) * 2)) > 0; I_[edge & ~on] = LIN[0]; I_[on] = im[on]
    clear = np.ones((h, w), bool); clear[sub] = ~edge; touch(p, img, near, a0, past, rho, q, clear)
    ray = np.zeros((h, w), np.float32); reg = np.full((h, w), 12); inside = np.clip((near - rho) / 3., 0, 1); wall = .55 + np.clip(p.T, 0, .6); box_ = np.zeros((h, w), bool); box_[sub] = on; inside = inside * (~box_ | here); wall[box_] = 1.; side = np.where(past > 180, past - 360, past)
    for n in range(9):                                                                          # the line, and what is left of it for a moment, ruled thinner and thinner
        d = np.abs(np.radians(side - n * 1.25)) * rho; wide = wall * (1.8 + 4.4 * np.minimum(rho / 900., 1.2)) * (1. if n == 0 else .62 * (1 - n / 9.5)); c = np.clip((wide / 2 - d) * q + .5, 0, 1) * inside; new = c > ray; ray = np.where(new, c, ray); reg = np.where(new, 12 if n < 3 else 11 if n < 6 else 3, reg)
    dark = np.zeros((h, w), bool); dark[sub] = lit; ray = np.where(dark, 0., ray)[..., None]; img[:] = img * (1 - ray) + LIN[reg] * ray; return B.done(p)
