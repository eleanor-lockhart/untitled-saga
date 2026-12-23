"""F6, what is under the captain's face: the plate of plate5.py, held low, seen from behind, with the long ringed hand at its end. In the empty place she still stands with her gun, and a black hand wipes her out. Then it is turned face down against the coat: the row falls together to one line, as an old screen does, and what is left of it is between his fingers."""
import crimson, old; old.use('shift/host', 'shift/common', 'alison/common')
import math, functools, numpy as np, burin, hand, arms, plate5 as P5
from numba import njit
from ease import sm
V = lambda *a: np.array(a if len(a) > 1 else a[0], float)
def unit(v): v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-12)
SKN, NAIL, RINGS, SLEEVE, METAL = 20, 21, 22, 23, 24                    # rows of the table
RAMPS = {SKN: [0, 1, 2, 14, 15], NAIL: [0, 1, 2, 14], RINGS: [0, 1, 8, 9, 10], SLEEVE: [0, 0, 1, 2, 3], METAL: [0, 1, 2, 14]}
HN = hand.N
@njit(fastmath=True, cache=True)
def _box(x, y, z, a, b, c, r): qx, qy, qz = abs(x) - a + r, abs(y) - b + r, abs(z) - c + r; return math.sqrt(max(qx, 0.) ** 2 + max(qy, 0.) ** 2 + max(qz, 0.) ** 2) + min(max(qx, max(qy, qz)), 0.) - r
@njit(fastmath=True)
def _hold(x, y, z, P):
    """a hand (P: hand.pose); at HN: the way to the elbow 3, how many rings, sleeve from (m), then arms.put 13 for the plate's metal (one looks through its glass)"""
    d, m = hand.hand(x, y, z, P); d *= .92; m = SKN if m != 1 else NAIL; o = HN; ax, ay, az = x - P[0], y - P[1], z - P[2]; u = ax * P[o] + ay * P[o + 1] + az * P[o + 2]; r = math.sqrt(max(ax * ax + ay * ay + az * az - u * u, 0.)); S = P[12]
    g = .0128 * S; k = min(max(math.floor((u - .004 * S) / g + .5), 0.), P[o + 3] - 1); q = math.hypot(r - (.0335 + .0009 * k) * S, u - .004 * S - k * g) - .0062 * S
    if q < d: d = q; m = RINGS
    q = max(r - (.048 + .10 * max(u - P[o + 4], 0.)) * S - .0016 * math.sin(u * 130.), P[o + 4] - u) * .85
    if q < d: d = q; m = SLEEVE
    X, Y, Z = arms.loc(x, y, z, P, o + 5); k = P[o + 17]; q = max(abs(X) - .20, abs(Y) - .006, abs(Z) - .030)
    if q > .02: q *= k
    else: q = max(_box(X, Y, Z, .1575, .0032, .0287, .002), -max(abs(X) - .153, abs(Z) - .0242)); q = min(q, _box(X + .176, Y, Z, .021, .0050, .0287, .004)) * k * .9
    if q < d: d = q; m = METAL
    return d, m
@njit(fastmath=True)
def _holdph(x, y, z, nx, ny, nz, m, P):
    o = HN; u = (x - P[0]) * P[o] + (y - P[1]) * P[o + 1] + (z - P[2]) * P[o + 2]
    if m == RINGS:                                                      # strokes across each ring, as on the throat
        ax, ay, az = x - P[0], y - P[1], z - P[2]; g = math.hypot(P[o], P[o + 1]) + 1e-9; a = (ax * P[o + 1] - ay * P[o]) / g; b = az * g - (ax * P[o] + ay * P[o + 1]) / g * P[o + 2]; return math.atan2(a, b) * 15.
    if m == SLEEVE: return u * 320.
    if m == METAL: X, Y, Z = arms.loc(x, y, z, P, o + 5); return X * 500. + Z * 300.
    return hand.hand_phase(x, y, z, nx, ny, nz, 0 if m == SKN else 1, P)
PINCH = {k: v.copy() if hasattr(v, 'copy') else v for k, v in hand.PINCH.items()}; PINCH['curl'][:, 0] -= 7.      # behind a plate that is thicker than paper (F5's hold, the same hand)
SIZE, LONG = 1.10, 1.12                                                  # of the plate; of the hand
READ = dict(at=V(-.020, -.345, -.187), x=unit(V(-.94, -.27, .10)), up=V(.0, -.30, .95), fore=unit(V(-.62, .60, -.50)))
DOWN = dict(at=V(.030, -.150, -.226), x=unit(V(-.98, -.14, .12)), up=V(.0, .74, .66), fore=unit(V(-.80, .16, -.58)))
def place(u, t=0.):
    """the plate held to be read (0) .. turned face down against the coat (1) -> arms.put, and the hand"""
    m = lambda n: READ[n] * (1 - u) + DOWN[n] * u; Q = arms.put(m('at') + V(0, 0, .0012 * math.sin(t * 1.3)), unit(m('x')), unit(m('up')), SIZE); k = SIZE; c = Q[:3] + k * (.1385 * Q[3:6] - .0065 * Q[9:12]) - .0016 * k * Q[6:9]
    sh = dict(PINCH); sh['spread'] = PINCH['spread'] + np.array([7., 0, -2., -4.]) * u; h = hand.on_sheet(c, -Q[6:9], -Q[3:6] + .18 * Q[9:12], right=True, shape=sh); h['at'] = c - (c - h['at']) * LONG; fo = unit(m('fore')); return Q, np.concatenate([hand.pose(**h, fore=fo, forelen=.30, scale=LONG, thick=1.02), fo, [14, .20], Q])
def put(P, glow):
    """hand and metal into the picture. glow: how much light the row still gives; it stands behind the hand, and shows on its edges"""
    L = np.array([burin.light(0, (-.36, -.80, .48), .52, -1), burin.light(0, (.30, .92, .10), .95 * glow + .01, -1), burin.light(0, (.2, .5, .9), .55 * glow + .01, -1)], float)
    def go(M, T, F, K, Z, cam):
        h, w = M.shape; m, t, f, k, z = burin.trace(_hold, _holdph, w, h, cam.row(), P, L, 3., .08, .5 / cam.mm * 36 / w); q = (m >= 0) & (z < Z); M[q] = m[q]; T[q] = np.clip(t, .01, .985)[q]; F[q] = f[q]; K[q] = -1; Z[q] = z[q]
    return go
def gap(P, Q, eye):
    """where on the row one looks through between the first finger and the second: its own x, z"""
    c = (hand.where(P, 0, 2) + hand.where(P, 1, 2) + hand.where(P, 0, 1) + hand.where(P, 1, 1)) / 4; d = c - eye; o = Q[:3] - eye; X = d * ((o @ Q[6:9]) / (d @ Q[6:9])) - o; return X @ Q[3:6] / Q[12], X @ Q[9:12] / Q[12]
def row(Q, P, n, s, again, u):
    """an over= for frame(): the row of pictures in the place Q. u: 0 .. 1 it falls together to a line, and the line to a piece between the fingers"""
    img, al = P5.strip(wiped=1., s=s, n=n, fill=1. if again < 1 else 0., again=again, lit=(.45, .55, .62, .8, .62)); H, W = al.shape; hx = np.abs(np.arange(W) / W - (P5.middle(3) / P5.WIDE + .5)) < P5.ONE / P5.WIDE / 2 + .002; a0 = al[:, hx].copy(); img[:, hx] *= a0[..., None]; al[:, hx] = np.maximum(a0, .94); img[:, hx] /= al[:, hx][..., None]      # dark glass
    cv, cu = 1 - .972 * sm(.18, .62, u), 1 - .86 * sm(.58, .96, u)
    def go(lin_, M, Z, cam):
        LINE = gap(P, Q, cam.eye); h, w = Z.shape; o, ax, ay, az, k = Q[:3], Q[3:6], Q[6:9], Q[9:12], Q[12]; fp = cam.mm / 36 * w; c = []
        for a in (-1, 1):
            for b in (-1, 1): e = o + k * (a * P5.WIDE / 2 * ax + b * P5.HIGH / 2 * az) - cam.eye; d = e @ cam.f; c.append((w / 2 + fp * (e @ cam.r) / d, h / 2 - fp * (e @ cam.u) / d))
        c = np.array(c); x0, y0 = np.maximum(np.floor(c.min(0)).astype(int) - 2, 0); x1, y1 = np.minimum(np.ceil(c.max(0)).astype(int) + 2, (w, h))
        if x1 <= x0 or y1 <= y0: return lin_
        j, i = np.mgrid[y0:y1, x0:x1].astype(np.float32); C = cam.row(); sx, sy = (i + .5 - w / 2) / w, (h / 2 - j - .5) / w; d = C[3:6] * C[12] + sx[..., None] * C[6:9] + sy[..., None] * C[9:12]; d /= np.linalg.norm(d, axis=-1, keepdims=True); z = ((o - cam.eye) @ ay) / (d @ ay); X = cam.eye + d * z[..., None] - o
        a, b = (X @ ax / k).astype(np.float32), (X @ az / k).astype(np.float32); x_, z_ = LINE[0] * (1 - cu), LINE[1] * (1 - cv); rgb, al_ = P5.sample(img, al, (a - x_) / cu, (b - z_) / cv)
        if cv < .3: q = float(np.clip((.3 - cv) / .22, 0, 1)); rgb = rgb * (1 - q) + burin.LIN[15] * q; al_ = np.where(al_ > .5, 1., al_)      # what is left is one line of light
        if cv < 1: g = .94 * ((np.abs(a) < P5.WIDE / 2) & (np.abs(b) < P5.HIGH / 2))[..., None]; al2 = np.maximum(al_, g); rgb = (rgb * al_ + burin.LIN[0] * (al2 - al_)) / np.maximum(al2, 1e-6); al_ = al2      # and the glass is dark
        s_ = (slice(y0, y1), slice(x0, x1)); al_ = al_ * (z < Z[s_])[..., None]; lin_[s_] = lin_[s_] * (1 - al_) + rgb * al_; return lin_
    return go
