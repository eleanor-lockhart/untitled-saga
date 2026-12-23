"""The admiral's table (B3, B5, B6): black glass, one model. What is out there is drawn on it in white light (the rows of boxes, the station); what is hers stands on it (white pawns, heavy domes, black crosses, a black glove).
Metres. x right, y away from her, z up, the glass at z = 0. Registers 0 1 8 9 10, and 13 for the sign.
    arm: (elbow, shoulder, radius): what comes after a forearm that ends in the picture. The glove goes a hand's breadth past the elbow, and then it is her own arm, bare
    img = shot(cam, W, H, pieces=[(KIND, x, y, z, yaw, scale)], hands=[HD.pose(...)], lights=[...], boxes=S or None, station=(x, y, z, angle, scale) or None, lines=[(x, y0, y1)], over=f)
    S: (NX, NY) how bright each box is, 0..1.   box_at(i, j) -> where it stands.   LANES: the x of the six ways between the rows"""
import sys, math, numpy as np, cv2, burin
from numba import njit, prange
from burin import Cam, light, ln, clamp, smin, smax, ell, cap, box, cyl
import hand as HD, sign, fast; fast.on()
A_ = np.array
NL, NY, LX, CX, DY, Y0 = 5, 15, .140, .0385, .0565, .190                                # five lanes, a row of fifteen boxes on each side of a lane
NX = NL * 2; HX, HY, HZ = .0205, .0215, .0120                                          # half a box
GAP = (7, 9)                                                                           # one row has an empty place. Nobody at this table has noticed
LANES = [(k - (NL - 1) / 2) * LX for k in range(NL)]
TX, TY0, TY1 = .80, -.10, 1.42                                                         # the glass
def col(i): return (i // 2 - (NL - 1) / 2) * LX + (CX if i % 2 else -CX)
def box_at(i, j): return A_((col(i), Y0 + j * DY, HZ))
def cell(x, y): k = np.clip(np.floor(x / LX + NL / 2), 0, NL - 1); return (2 * k + (x - (k - (NL - 1) / 2) * LX > 0)).astype(int), np.clip(np.floor((y - Y0) / DY + .5), 0, NY - 1).astype(int)
GLASS, EDGE, BOX, PIECE, DARKP, STAT, LAMP, BARE = 5, 6, 7, 8, 9, 10, 11, 12                     # 0..4: the glove
PAWN, DOME, CROSS = 0, 1, 2
REF = 16                                                                               # the same again, in the glass
RA = np.zeros((40, 8), np.int64); NR = np.full(40, 2, np.int64); OWN = np.ones(40, np.int64)
def ramp(m, r): RA[m] = 0; RA[m, :len(r)] = r; NR[m] = len(r)
for m, r in {0: [0, 0, 1, 8, 9, 10], 1: [0, 0, 1, 8, 9, 10], 2: [0, 0, 1, 8, 9, 10], 3: [0, 0, 1], 4: [0, 0, 1, 8, 9, 10], GLASS: [0, 1, 8, 9], EDGE: [0, 1, 8, 9, 10], BOX: [0, 1, 8, 9, 10], PIECE: [0, 1, 8, 9, 10], DARKP: [0, 0, 1, 8, 10], STAT: [0, 1, 8, 9, 10], LAMP: [0, 1, 10], BARE: [0, 1, 1, 8, 9, 10]}.items(): ramp(m, r)
for m, r in {0: [0, 0, 1, 8], 1: [0, 0, 1, 8], 2: [0, 0, 1, 8], 3: [0, 0], 4: [0, 0, 1, 8], BOX: [0, 0, 1, 8], PIECE: [0, 1, 1, 8], DARKP: [0, 0, 1], STAT: [0, 1, 8], LAMP: [0, 1, 8], BARE: [0, 0, 1, 8], EDGE: [0, 0], GLASS: [0, 0]}.items(): ramp(REF + m, r)
@njit(fastmath=True)
def helm(x, y, z):
    """the soldiers' helmet (saga/shift/host/army.py), looking along -y, the middle of the head at 0; about .13 in radius, cut level at -.165"""
    t = ell(x, y + .022 * 0 - .0 + .022, z - .016, .112, .136, .134); t = smin(t, ell(x, y - .046, z + .030, .087, .086, .138), .085); return max(t, -(z + .165))
@njit(fastmath=True)
def piece(k, x, y, z):
    if k == 0:                                                                          # a pawn: the helmet on a collar and a foot. .056 high, .017 wide
        s = .150; d = helm(x / s, y / s, (z - .0345) / s) * s; q = cyl(x, y, z - .0032, .0165, .0032, .0012); q = min(q, cap(x, y, z, 0, 0, .004, 0, 0, .016, .0105, .0060)); return min(d, q), PIECE
    if k == 1:                                                                          # a dome: nothing but the helmet, as big as a fist
        s = .46; return helm(x / s, y / s, (z - .0725) / s) * s, PIECE
    d = min(box(x, y, z - .058, .0085, .0060, .056, .0008), box(x, y, z - .078, .031, .0060, .0085, .0008)); d = min(d, box(x, y, z - .003, .018, .013, .003, .001)); return d, DARKP
@njit(fastmath=True)
def wheel(x, y, z, a):
    """a station: looks along -y; a hub, three lattice arms, a block of rooms at each end. 1 in radius"""
    r = math.hypot(x, z); d = max(max(r - .17, abs(y) - .13), -max(r - .10, -y - .09)); q = max(abs(r - .23) - .018, abs(y) - .03); d = min(d, q)
    t = math.atan2(z, x) - a; w = 2 * math.pi / 3; t -= w * math.floor(t / w + .5); u, v = r * math.cos(t), r * math.sin(t)
    q = max(abs(abs(v) - .040) - .012, abs(y) - .02); g = u / .13; g = (g - math.floor(g)); zz = abs(v - .040 * (4 * abs(g - .5) - 1)) - .010; q = min(q, max(zz, abs(y) - .015)); q = max(q, abs(u - .50) - .34); d = min(d, q)
    q = box(u - .90, v, y, .085, .165, .085, .012); d = min(d, q); return d
@njit(fastmath=True)
def boxes(x, y, z, P):
    if z > .06: return z - HZ * 2
    if z < -.03: return -z                                                             # the world in the glass is come to from this side: a metre of nothing, in one step
    k = clamp(math.floor(x / LX + NL / 2), 0., NL - 1.); j = clamp(math.floor((y - Y0) / DY + .5), 0., NY - 1.); u = x - (k - (NL - 1) / 2) * LX; r = 1. if u > 0 else 0.; i = 2 * k + r; u, v = abs(u) - CX, y - Y0 - j * DY
    edge = min(min(CX + u, abs(LX * .5 - CX - u)) + .0175, abs(DY * .5 - abs(v)) + DY * .5 - HY)
    if i == P[6] and j == P[7]: return max(edge * .7, .002)
    q = box(u, v, z - HZ, HX, HY, HZ, .0012); w = v / .0072; w = abs(w - math.floor(w) - .5) * .0072
    if q < .004: q = max(q, -max(.0013 - (.0036 - w) if False else w - .0010, HZ * 1.62 - z)) if abs(v) < HY * .90 else q     # ribs: narrow grooves across the lid
    return min(q, edge)
@njit(fastmath=True)
def glove(x, y, z, P, o):
    d, m = HD.hand(x, y, z, P[o:o + HD.N])
    if d < .012:
        X, Y, Z = x - P[o], y - P[o + 1], z - P[o + 2]; k = 1 / P[o + 12]; a = (X * P[o + 3] + Y * P[o + 4] + Z * P[o + 5]) * k; b = (X * P[o + 6] + Y * P[o + 7] + Z * P[o + 8]) * k; c = (X * P[o + 9] + Y * P[o + 10] + Z * P[o + 11]) * k
        e = .0010 * clamp((d + .004) * 400, 0., 1.)
        if c < 0 and .018 < b < .082:                                                   # the three raised seams on the back of a dress glove
            for i in range(3):
                q = abs(a - (.020 - .0185 * i) * (.45 + b * 8.0)); d -= .0006 * clamp(1 - q / .0016, 0., 1.) * clamp((b - .018) / .010, 0., 1.) * clamp((.082 - b) / .010, 0., 1.)
        if b < .012:                                                                    # leather creases round the wrist, and long soft folds further up the arm
            s = -b; d -= .0014 * math.sin(s * 520. + 1.3 * math.sin(a * 60.) + a * 38.) * clamp(1 - abs(s - .022) / .034, 0., 1.); d -= .0011 * math.sin(s * 74. + a * 44. + 1.7 * math.sin(s * 23. + a * 15.)) * clamp((s - .05) / .06, 0., 1.)
        m = 2 if m == 3 else 0
    return d, m
@njit(fastmath=True)
def scene(x, y, z, P):
    d = 1e9; m = -1
    if P[4] < 0: z = -z                                                                  # the world in the glass
    else:
        o_ = min(TX - .0055 - abs(x), (TY1 - TY0) * .5 - .0055 - abs(y - (TY0 + TY1) * .5)); q = max(box(x, y - (TY0 + TY1) * .5, z + .020, TX, (TY1 - TY0) * .5, .020, .004), o_)
        if q < d: d = q; m = EDGE
        q = max(max(abs(z), P[4]), -o_)                                                 # the glass itself is felt but never hit (P[4]: how near one comes to it). It is black: no light has to be worked out on it, and `shot` knows where it is
        if q < d: d = q; m = GLASS
    if P[5] > 0:
        q = boxes(x, y, z, P)
        if q < d: d = q; m = BOX
    if P[8] > 0:
        X, Y, Z = x - P[9], y - P[10], z - P[11]; q = ln(X, Y, Z) - P[13] * 1.02
        if q < d:
            if q > .03: d = q
            else:
                k = 1 / P[13]; c, s = P[14], P[15]; q = wheel(X * k, (Y * c + Z * s) * k, (Z * c - Y * s) * k, P[12]) * P[13]
                if q < d: d = q; m = STAT
    o = 16
    for i in range(int(P[1])):
        q, mm = glove(x, y, z, P, o)
        if q < d: d = q; m = mm
        o += HD.N
    for i in range(int(P[0])):
        k = int(P[o]); s = P[o + 5]; X, Y, Z = (x - P[o + 1]) / s, (y - P[o + 2]) / s, (z - P[o + 3]) / s; r = .034 if k == 0 else .075; q = (ln(X, Y, Z - (.028 if k == 0 else .055)) - r) * s
        if q < d:
            if q > .012: d = q
            else:
                a, b = X * P[o + 6] + Y * P[o + 7], -X * P[o + 7] + Y * P[o + 6]; q, mm = piece(k, a, b, Z); q *= s
                if q < d: d = q; m = mm
        o += 8
    if P[5] >= 0 and P[P.shape[0] - 1] > 0:                                              # from the elbow on: a hem, and then her bare arm
        q = P.shape[0] - 8; e = cap(x, y, z, P[q], P[q + 1], P[q + 2], P[q + 3], P[q + 4], P[q + 5], P[q + 6], P[q + 6] * 1.15)
        t = ((x - P[q]) * (P[q + 3] - P[q]) + (y - P[q + 1]) * (P[q + 4] - P[q + 1]) + (z - P[q + 2]) * (P[q + 5] - P[q + 2])) / ((P[q + 3] - P[q]) ** 2 + (P[q + 4] - P[q + 1]) ** 2 + (P[q + 5] - P[q + 2]) ** 2); mm = 12; e -= P[q + 6] * .24 * max(1 - abs(t - .78) / .30, 0.) ** .8 * clamp((z - P[q + 2] - t * (P[q + 5] - P[q + 2])) * 30. + .4, 0., 1.)          # (an arm that has carried things)
        if t < .52: e -= .0035; mm = 0
        if abs(t - .52) < .012: e -= .0025
        if e < d: d = smin(d, e, .02) if mm == 0 else e; m = mm
    return d * .92, m
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    if P[4] < 0: z = -z
    if m <= 4 and m >= 0:
        o = 16; best = 0
        for i in range(int(P[1])):
            if HD.hand(x, y, z, P[o:o + HD.N])[0] < .006: return HD.hand_phase(x, y, z, nx, ny, nz, m, P[o:o + HD.N]) * P[3]
            o += HD.N
        return z * P[2]
    if m == 12: return (x * .5 - y) * P[2]
    if m == BOX: return ((y + z * .4) if abs(nz) > .6 or abs(nx) > .6 else (x + z * .3)) * P[2]
    if m == PIECE or m == DARKP: return (z + .12 * x) * P[2] if m == PIECE else (z + x * .6) * P[2]
    if m == STAT: return (z + x * .5) * P[2]
    return (x + y * .5) * P[2]
@njit(parallel=True, fastmath=True)
def edges(M, T, K, Z, C, P, l, soft, lo, hi):
    """a black glove on black glass: each finger drawn by the light that runs along its two edges, the stronger where it looks toward l"""
    H, W = M.shape
    for j in prange(H):
        for i in range(W):
            m = M[j, i]
            if m < 0 or m > 4: continue
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; t = Z[j, i]; x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; e = .0016
            a = scene(x + e, y - e, z - e, P)[0]; b = scene(x - e, y - e, z + e, P)[0]; c = scene(x - e, y + e, z - e, P)[0]; g = scene(x + e, y + e, z + e, P)[0]; nx, ny, nz = a - b - c + g, -a - b + c + g, -a + b - c + g; n = ln(nx, ny, nz) + 1e-12; nx /= n; ny /= n; nz /= n
            v = 1 - abs(nx * dx + ny * dy + nz * dz); r = clamp((v - lo) / (hi - lo), 0., 1.); r = r * r * (3 - 2 * r); q = nx * l[0] + ny * l[1] + nz * l[2]; q = clamp(q * 1.1 + .25, 0., 1.)
            T[j, i] = min(soft * min(T[j, i], 1.) + r * (.52 + .44 * q), .97)
def pack(pieces, hands, on, station, f, fh, arm=None):
    P = np.zeros(16); P[0], P[1], P[2], P[3], P[4], P[5] = len(pieces), len(hands), f, fh, 1, on; P[6], P[7] = GAP
    if station is not None: x, y, z, a, s, lean = station; P[8:16] = 1, x, y, z, a, s, math.cos(lean), math.sin(lean)
    return np.concatenate([P] + list(hands) + [A_([k, x, y, z, 0, s, math.cos(yaw), math.sin(yaw)]) for k, x, y, z, yaw, s in pieces] + [np.zeros(8) if arm is None else A_([*arm[0], *arm[1], arm[2], 1.])])
def ground(cam, w, h):
    """where on the glass each sample looks, and how far off it is there (1e6: past it)"""
    R = burin.rays(cam, w, h); q = np.where(R[..., 2] < -1e-4, -cam.eye[2] / np.minimum(R[..., 2], -1e-4), 1e6).astype(np.float32); X, Y = (cam.eye[0] + R[..., 0] * q).astype(np.float32), (cam.eye[1] + R[..., 1] * q).astype(np.float32); c, b = (TY0 + TY1) * .5, (TY1 - TY0) * .5 - .0055; return R, X, Y, np.where((np.abs(X) < TX - .0055) & (np.abs(Y - c) < b), q, 1e6).astype(np.float32)
_g = {}
def in_glass(W, H, C, P, L, far, amb, eps, need):
    """fast.trace for the world in the glass, asked only where the glass is seen (need: a mask)"""
    new = lambda h, w: (np.full((h, w), -1, np.int16), np.zeros((h, w), np.float32), np.zeros((h, w), np.float32), np.full((h, w), -1, np.int8), np.full((h, w), 1e9, np.float32)); q = np.ones((3, 3), np.uint8); go = lambda w, h, o, ask: fast._some(scene, phase, w, h, C, P, L, far, amb, eps, -1, *o, ask)
    if W < 1200 or W % 2 or H % 2: o = new(H, W); go(W, H, o, need); return o
    w, h = W // 2, H // 2; half = cv2.dilate(need.reshape(h, 2, w, 2).any((1, 3)).astype(np.uint8), q) > 0; o = new(h, w); go(w, h, o, half); m, t, f, k, z = o; mf, kf = m.astype(np.float32), k.astype(np.float32); hi, lo = lambda a: cv2.dilate(a, q), lambda a: cv2.erode(a, q)
    ask = (hi(mf) != lo(mf)) | (hi(kf) != lo(kf)) | (hi(t) - lo(t) > .09); S = lambda a, ax: np.abs(np.roll(a, 1, ax) + np.roll(a, -1, ax) - 2 * a); ask |= (S(f, 0) > .06) | (S(f, 1) > .06); zz = np.minimum(z, 1e5); ask |= ((S(zz, 0) > .02 * zz) | (S(zz, 1) > .02 * zz)) & (m >= 0); ask = cv2.dilate(ask.astype(np.uint8), q); ask[[0, -1]] = 1; ask[:, [0, -1]] = 1
    up = lambda a: cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR); nn = lambda a: np.repeat(np.repeat(a, 2, 0), 2, 1); O = nn(m).copy(), up(t), up(f), nn(k).copy(), up(z); go(W, H, O, nn(ask).astype(np.bool_) & need); return O
def shot(cam, W, H, pieces=(), hands=(), lights=(), boxes=None, station=None, lines=(), ss=2, amb=.05, over=None, tone=None, pitch=6.6, f=900., fh=1.0, far=3.2, mirror=1., glow=0., lin=False, arm=None, side=(-.50, .80, .33), edge=(.42, .80)):
    """lines: (x, y0, y1, register) drawn on the glass. over(img, Z, M, w, h): draw into the linear picture. tone(M, T, K, X, Y): change the light before it is cut. mirror: how strong the glass is as a mirror. side: where the light on the glove's edges comes from"""
    w, h = W * ss, H * ss; P = pack(pieces, hands, boxes is not None, station, f, fh, arm); L = np.array(lights, float); eps = .5 / cam.mm * 36 / w
    P[4] = .0004 + 3.4 * eps * min(far, 2.4); M, T, F, K, Z = burin.trace(scene, phase, w, h, cam.row(), P, L, far, amb, eps); key = (w, h, tuple(cam.row()))
    if key not in _g: _g.clear(); _g[key] = ground(cam, w, h)
    R, X, Y, D = _g[key]; g = (D < 1e5) & (D < Z); M[g] = GLASS; T[g] = 0; F[g] = 0; K[g] = -1; Z[g] = D[g]
    if mirror > 0:
        Q = P.copy(); Q[4] = -1; L2 = L.copy(); L2[:, 3] *= -1; L2[:, 9] *= -1; L2[:, 13] = 1e9; M2, T2, F2, K2, Z2 = in_glass(w, h, cam.row(), Q, L2, far, amb, eps, g); k = g & (M2 >= 0)
    else: k = np.zeros_like(g); M2 = M
    def light_boxes(M, T, Z, k_):
        x, y = cam.eye[0] + R[..., 0][k_] * Z[k_], cam.eye[1] + R[..., 1][k_] * Z[k_]; i, j = cell(x, y); T[k_] *= np.asarray(boxes)[i, j]
    if boxes is not None:
        light_boxes(M, T, Z, M == BOX)
        if mirror > 0: light_boxes(M2, T2, Z2, M2 == BOX)
    b = M == PIECE; T[b] = np.minimum(.16 + T[b] * .86, .97)
    b = M == BARE; T[b] *= .72
    b = M == STAT; T[b] = .55 + .45 * np.clip(T[b], 0, 1)
    edges(M, T, K, Z, cam.row(), P, A_(side, float), .22, *edge)
    T[g] = glow
    if tone is not None: tone(M, T, K, X, Y)
    if mirror > 0: M[k] = M2[k] + REF; T[k] = T2[k] * mirror; F[k] = F2[k]; K[k] = -1
    img = burin.engrave(M, np.clip(T, 0, .999), F, K, RA, NR, OWN, pitch * ss * W / 1920, .10, burin.LIN)
    px = ss * W / 1920
    for x0, y0, y1, reg, wd in lines:
        if y1 <= y0: continue
        a = proj(cam, (x0, y0, 0), w, h); b = proj(cam, (x0, y1, 0), w, h); m = np.zeros((h, w), np.uint8); cv2.line(m, tuple(int(v * 16) for v in a), tuple(int(v * 16) for v in b), 255, max(1, int(round(wd * px))), cv2.LINE_8, 4); m = (m > 0) & g; img[m] = burin.LIN[reg]
    if over is not None: img = over(img, Z, M, w, h)
    return img if lin else burin.down(img, ss)
def proj(cam, p, w, h): d = np.asarray(p, float) - cam.eye; z = d @ cam.f; f = w * cam.mm / 36; return A_([w / 2 + f * (d @ cam.r) / z, h / 2 - f * (d @ cam.u) / z])
