"""What the ship saw, in its slot in the desk (W3, F4): one frame for both. The plate is common/plate5.py; a hand comes to it, hers, bare, or the long ringed one.
Axes: the plate's own, metres (x along the row, z up, its face looks to -y); the desk slopes away under it. The row lies where the stone teeth lie in D7, the hole where their gap is.
    im = shot(W, H, P=None, who=HERS | THEIRS, wiped, s, lit, off=(x, z), glass=f)      P: hand.pose, or None. off: how far the plate has been drawn out. glass(bw, bh) -> (linear picture, alpha) of what stands in the dark glass of the hole, in its own pixels"""
import math, numpy as np, cv2, burin, hand as HD, plate5 as P5, fast; fast.on()
from numba import njit, prange
from burin import Cam, light, ln, clamp, smin, smax, cap, box
A_ = np.array
GLASS, EDGE, GRIP, LIP, DESK, SKIN, NAIL, CREASE, METAL, SLEEVE, ROOM, TRIM, OLD, NAILS = range(14); WARM = 20      # + WARM: the same thing where the pictures light it
HERS, THEIRS = 0, 1
SPAN = P5.ONE / .30                                                                      # metres across the picture, at the plate
HOLE = P5.middle(3); MM = 120; FAR = SPAN * MM / 36
EYE = A_((HOLE - (.600 - .5) * SPAN, -FAR, (.530 - .5) * SPAN * 9 / 16)); CAM = Cam(EYE, EYE + (0, 1, 0), MM)
LEAN = math.radians(24); SLOT = -P5.HIGH / 2 - .0046
RA = np.zeros((48, 8), np.int64); NR = np.full(48, 2, np.int64); OWN = np.ones(48, np.int64)
def ramp(m, r): RA[m] = 0; RA[m, :len(r)] = r; NR[m] = len(r)
for m, r in {GLASS: [0, 1], EDGE: [0, 1, 8, 9, 10], GRIP: [0, 1, 8, 9, 10], LIP: [0, 0, 1, 8, 9], DESK: [0, 0, 1, 2], SKIN: [0, 2, 3, 9, 10], NAIL: [1, 1, 2, 9, 10], CREASE: [0, 1, 2], METAL: [0, 1, 8, 9, 10], SLEEVE: [0, 0, 1, 2, 3], ROOM: [0, 1, 2, 3], TRIM: [0, 1, 8, 9, 10], OLD: [0, 1, 3, 9, 10], NAILS: [0, 8, 9, 10], WARM + OLD: [0, 2, 14, 14, 15], WARM + NAILS: [0, 14, 15, 15],
             WARM + EDGE: [0, 1, 14, 15], WARM + GRIP: [0, 1, 14, 15], WARM + LIP: [0, 0, 14, 15], WARM + DESK: [0, 14, 15], WARM + SKIN: [0, 2, 14, 14, 15], WARM + NAIL: [1, 1, 2, 14], WARM + CREASE: [0, 2, 14], WARM + METAL: [0, 1, 14, 15, 15], WARM + SLEEVE: [0, 0, 2, 14], WARM + TRIM: [0, 1, 14, 15]}.items(): ramp(m, r)
O = 16
@njit(fastmath=True)
def scene(x, y, z, P):
    d, m = P5.plate(x - P[0], y, z - P[1])
    s, c = P[2], P[3]; Z = z - SLOT; h = c * Z - s * y; b = c * y + s * Z                # over the desk, and how deep on it
    q = smax(smax(h, b - .016, .004), -b - .040, .003); q = min(q, smax(h + .100, b - .016, .004))      # a ledge for the plate; before it the desk lies lower, and there is room for an arm
    if q < d: d = q; m = DESK
    q = smax(smax(abs(b + .0100) - .0042, h - .0062, .0025), -h - .004, .001); e = smax(smax(abs(b - .0098) - .0040, h - .0040, .0025), -h - .004, .001); q = min(q, e)
    if q < d: d = q; m = LIP
    if P[5] > 0:
        X, Y, V = x - P[O], y - P[O + 1], z - P[O + 2]; S = P[O + 12]; u = X * P[6] + Y * P[7] + V * P[8]; r = math.sqrt(max(X * X + Y * Y + V * V - u * u, 0.))
        q, mm = HD.hand(x, y, z, P[O:O + HD.N]); q *= .92; mm = SKIN if mm == 0 or mm == 4 else NAIL if mm == 1 else CREASE
        if q < d: d = q; m = mm
        if P[9] > .5:                                                                   # metal rings, from the wrist up
            g = .0135 * S; k = math.floor((u - .012 * S) / g + .5); k = min(max(k, 0.), 15.); q = math.hypot(r - (.0325 + .0011 * k) * S, u - .012 * S - k * g) - .0056 * S
            if q < d: d = q; m = METAL
            q = max(r - (.050 + .06 * max(u - .238 * S, 0.) + .0016 * math.sin(u * 120.)) * S, .238 * S - u) * .8
            if q < d: d = q; m = SLEEVE
        else:                                                                           # a stiff cuff with a steel edge
            q = max(abs(r - .043 * S) - .004, .100 - u, u - .150) * .85
            if q < d: d = q; m = SLEEVE
            q = math.hypot(r - .044 * S, u - .098) - .0045
            if q < d: d = q; m = TRIM
            q = max(r - (.041 + .012 * math.sin(u * 46.)) * S, .145 - u) * .6
            if q < d: d = q; m = SLEEVE
    return d, m
@njit(parallel=True, fastmath=True)
def glowing(M, T, K, Z, C, P, G, gain, wrap, soft, eps):
    """the pictures shine on whatever is before them. G: rows of place (x, y, z) and power, small pieces of the lit row. Where their light is the stronger one, a thing is drawn in its warm registers"""
    H, W = M.shape
    for j in prange(H):
        for i in range(W):
            m = M[j, i]
            if m < 0 or m == GLASS: continue
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t = Z[j, i]; x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = max(4e-4, t * eps * 1.5)
            a = scene(x + e, y - e, z - e, P)[0]; b = scene(x - e, y - e, z + e, P)[0]; c = scene(x - e, y + e, z - e, P)[0]; g = scene(x + e, y + e, z + e, P)[0]; nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n
            if m == NAIL or m == NAILS:                                                 # a nail is polished: the window stands in it
                q = -nx * .20 - ny * .76 + nz * .62; T[j, i] = .97 if q > .965 else T[j, i] * (.60 if m == NAIL else 1.)
            v = 0.; w = wrap if m >= SKIN and m != ROOM else 0.
            for l in range(G.shape[0]):
                lx, ly, lz = G[l, 0] - x, G[l, 1] - y, G[l, 2] - z; r2 = lx * lx + ly * ly + lz * lz; r = math.sqrt(r2) + 1e-9; nl = ((nx * lx + ny * ly + nz * lz) / r + w) / (1 + w)
                if nl <= 0: continue
                v += G[l, 3] * nl * clamp(ly / r + .25, 0., 1.) / (r2 + soft)
            v *= gain
            if v > T[j, i] * .75: M[j, i] = m + WARM; T[j, i] = min(v + .35 * T[j, i], .97); K[j, i] = -1
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    if m == SKIN or m == NAIL or m == CREASE: return HD.hand_phase(x, y, z, nx, ny, nz, 0 if m == SKIN else 1 if m == NAIL else 3, P[O:O + HD.N])
    if m == METAL or m == TRIM: return math.atan2(nx, nz) * 10.
    if m == SLEEVE: return ((x - P[O]) * P[6] + (y - P[O + 1]) * P[7] + (z - P[O + 2]) * P[8]) * 520.
    if m == DESK: return (P[3] * y + P[2] * (z - SLOT)) * 420.
    if m == LIP: return (z + y) * 900.
    return (x + z) * 900.
def room(w, h):
    """the dark bridge behind it: the violet of the tunnel in the window, high up, and black below"""
    j, i = np.mgrid[:h, :w].astype(np.float32); v = 1 - (j + .5) / h; u = (i + .5) / w; T = np.clip((v - .70) / .30, 0, 1) ** 1.3 * .62 * (1 - .55 * np.abs(u - .40)); T[(np.abs(u - .245) < .010) | (np.abs(u - .860) < .010)] *= .10; return T.astype(np.float32), (v * h / w * 160.).astype(np.float32)
_room = {}
def shot(W, H, P=None, who=HERS, wiped=1., s=0., lit=(.8,) * 5, off=(0., 0.), glass=None, ss=2, cam=CAM, amb=.045, key=.62, fill=.46, glow=1., over=None):
    w, h = W * ss, H * ss; Q = np.zeros(O + HD.N); Q[0], Q[1], Q[2], Q[3], Q[4] = off[0], off[1], math.sin(LEAN), math.cos(LEAN), 0
    if P is not None: Q[5] = 1; Q[6:9] = P[16] * P[3:6] + P[17] * P[6:9] + P[18] * P[9:12]; Q[9] = who; Q[O:O + HD.N] = P
    e = min(max(P5.edge(wiped), 0.), 1.) if wiped > 0 else 0.; L = [light(0, (-.30, .62, .72), key, -1, near=1e9), light(0, (.35, -.80, .48), fill, -1, near=1e9)]; G = []
    for k in range(5):
        x, wd, p = P5.middle(k), P5.ONE, lit[k]
        if k == 3: x += P5.ONE * e * .5; wd *= 1 - e
        if p * wd > 1e-4: G += [(x + off[0] + (q - 1) * wd / 3, -.001, off[1] + (r - .5) * P5.HIGH / 2, p * wd * P5.HIGH / 6) for q in range(3) for r in range(2)]
    M, T, F, K, Z = burin.trace(scene, phase, w, h, cam.row(), Q, np.array(L, float), 1.6, amb, .5 / cam.mm * 36 / w)
    T[M == DESK] *= .42
    if who == THEIRS: k = (M == SKIN) | (M == METAL); T[k] *= 1.42; M[M == NAIL] = NAILS; M[M == SKIN] = OLD
    if G: glowing(M, T, K, Z, cam.row(), Q, np.array(G, float), glow * 1.05, .42, 2.2e-4, .5 / cam.mm * 36 / w); k = M == WARM + DESK; T[k] = .60 * np.clip(T[k] / .97, 0, 1) ** .8
    g = (M == GLASS); R = burin.rays(cam, w, h); X = (cam.eye[0] + R[..., 0] * Z)[g] - off[0]; V = (cam.eye[2] + R[..., 2] * Z)[g] - off[1]; im, a = P5.strip(wiped=wiped, s=s, n=max(64, int(round(P5.ONE / SPAN * w))), lit=lit); rgb, al = P5.sample(im, a, X, V) if len(X) else (np.zeros((0, 3), np.float32), np.zeros((0, 1), np.float32))
    if (w, h) not in _room: _room.clear(); _room[w, h] = room(w, h)
    rt, rf = _room[w, h]; b = (M < 0) | g; M[b] = ROOM; T[b] = np.where(g[b], .30, 1.) * rt[b]; F[b] = rf[b]; K[b] = -1
    img = burin.engrave(M, np.clip(T, 0, .985), F, K, RA, NR, OWN, 6.6 * ss * W / 1920, .10, burin.LIN)
    if glass is not None:                                                                # what stands in the hole: it is fixed in the room, the hole moves over it
        x0, y0, bw, bh = hole_box(w, h, cam); x0, y0, bw, bh = int(x0), int(y0), int(bw) + 2, int(bh) + 2; c, ca = glass(bw, bh); bh, bw = c.shape[:2]; q = np.zeros((h, w), bool); q[g] = (np.abs(X - HOLE) < P5.ONE / 2) & (np.abs(V) < P5.HIGH / 2); y1, x1 = min(y0 + bh, h), min(x0 + bw, w); s_ = np.s_[y0:y1, x0:x1]; n = (q[s_] * ca[:y1 - y0, :x1 - x0])[..., None]; img[s_] = img[s_] * (1 - n) + c[:y1 - y0, :x1 - x0] * n
    img[g] = img[g] * (1 - al) + rgb * al
    if over is not None: img = over(img, Z, M, w, h)
    return burin.down(img, ss)
def hole_box(w, h, cam=CAM):
    """where the hole is in a picture of w x h: x, y, width, height in pixels"""
    k = w * cam.mm / 36 / FAR; return w / 2 + (HOLE - P5.ONE / 2 - cam.eye[0]) * k, h / 2 - (P5.HIGH / 2 - cam.eye[2]) * k, P5.ONE * k, P5.HIGH * k
def touch(at, f, n, shape, fore=None, finger=0, **k):
    """a hand whose finger's pad is at a place of the glass: at (x, z), how far off it, metres"""
    P = HD.pose(at=(0, 0, 0), f=f, n=n, shape=shape, fore=fore, **k); q = A_((at[0], -.0022 - at[2], at[1])) - HD.where(P, finger, 'pad'); return HD.pose(at=q, f=f, n=n, shape=shape, fore=fore, **k)
