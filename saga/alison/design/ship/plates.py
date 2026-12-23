"""The freighter board.   uv run python saga/alison/design/ship/plates.py N [width]      N = 1 2 3; see NOTES.md"""
from hulls import *
import cv2
from burin import Cam, light, LIN
OUT = ROOT / 'out/alison/design'; WIP = OUT / 'wip_ship'; WIP.mkdir(parents=True, exist_ok=True)
def tr(f, ph, w, h, C, P, L, far, amb, which, burn=0.):
    M, T, Fz, K, Z = burin.trace(f, ph, w, h, C, np.array(P, float), np.array(L, float), far, amb, .45 / C[12] / w); heat(M, T, K, Z, C, which, burn); return M, T, Fz, K, Z
def ground(M, T, Fz, tone, pitch):
    h, w = M.shape; s = M < 0; row = np.mgrid[:h, :w][0]
    return np.where(s, BACK, M).astype(np.int16), np.where(s, tone, T).astype(np.float32), np.where(s, row / pitch, Fz).astype(np.float32)
def grid(w, h): j, i = np.mgrid[:h, :w].astype(np.float32); return (i + .5) / w - .5, (h / 2 - j - .5) / w

def one(W, H, ss=2):
    w, h = W * ss, H * ss; pitch = 7. * ss * W / 1920; cam = Cam((62, 420, 52), (1, 0, 3.5), 73)
    L = [light(0, (.55, .62, .56), .62, -1), light(1, (-46, 9, 26), 1.25, 14, 42.), light(1, (-46, 9, -20), .8, 14, 34.)]
    M, T, Fz, K, Z = tr(sunset, sunset_phase, w, h, cam.row(), [0., 0.], L, 700., .10, 0)
    x, y = grid(w, h); M, T, Fz = ground(M, T, Fz, .72 - 1.0 * np.hypot(x * .8, y * 1.2) ** 1.4, pitch)
    R, NR, OWN = tables(); return burin.down(burin.engrave(M, T, Fz, K, R, NR, OWN, pitch, .10, LIN), ss)

# ------------------------------------------------------------------ two: the tunnel is designs/round2/depths/well.py
def two(W, H, ss=2):
    sys.path.insert(0, str(ROOT / 'saga/designs/round2/depths')); import well as WL
    w, h = W * ss, H * ss; k = W / 1920; S, N = WL.S, WL.N; TAU = 2 * math.pi; hs = lambda i, s: h2(i, s)
    d0, G, LEAN = .36, .07, -.040; ax = lambda y: (LEAN * y * y, .006 * y * y)
    yaw = math.radians(41); eye = np.array([.68, 0., .16]); cam = Cam(eye, eye + np.array([-math.sin(yaw), math.cos(yaw), -.10]), 24, roll=-3)
    rows = []
    for q in range(1, 60):
        y = (q + .35) * S; d = d0 + G * y; cx, cz = ax(y); slip = .7; r = .06 * slip * min(1, 2.4 / y); a = TAU * hs(q, 1); st = q % 3 == 1
        rows.append([y, cx + r * math.cos(a), cz + r * math.sin(a), .05 * slip * (hs(q, 12) - .5), .05 * slip * (hs(q, 4) - .5), TAU * hs(q, 6), .03 * (hs(q, 8) - .5), q + 1, .3, .05 if st else 0., .9 + .16 * hs(q, 9), TAU * hs(q, 10)])
    # where the ship was and is: place along the way, how far turned (0 nose first, 1 engine first), and how much of it is still there
    sc = .80 / 190
    def pose(y, turn):
        cx, cz = ax(y); p = np.array([cx - .20, y, cz - .02]); b = math.pi * turn; t = np.array([2 * LEAN * y, 1., .012 * y]); t /= np.linalg.norm(t); go = -t
        s = np.cross([0, 0, 1.], go); s /= np.linalg.norm(s); u = np.cross(go, s); X = go * math.cos(b) + s * math.sin(b); return p, np.array([X, np.cross(u, X), u])
    def see(p, A): return np.concatenate([A @ (cam.eye - p) / sc, A @ cam.f, A @ cam.r, A @ cam.u, [cam.mm / 36]])
    p, A = pose(.78, 1.); noz = p + sc * np.array([-93., 0, 0]) @ A; go = -A[0]
    cx, cz = ax(9.); V = np.array([d0, G, 9., .9, cx, cz, 0., .4, 1.1, 90., .55, .35, .19, .95, 0., 0.], float)
    Lm = np.array([*(noz + go * .10), *go, math.cos(math.radians(150)), math.cos(math.radians(60)), .46], float)
    M, T, Fz, K, Z, P, D, Q, B = WL.look(h, w, cam.row(), np.array(rows), V, Lm); T *= .72
    img = WL.cut(M, T, Fz, K, D, P, Q, B, 8 * ss * k, .08, LIN, WL.RAMPS, WL.STAGE)
    pitch = 6.5 * ss * k; R, NR, OWN = tables(True); Rd, NRd, OWNd = tables(); Rd[[WIN, TUBE]] = 14
    # the same ship a while ago, and before that: printed thin, in the tunnel's own colours
    for y, turn, off in ((4.8, .04, (-.12, .38)), (2.45, .37, (0., 0.))):
        q, B_ = pose(y, turn); q = q + np.array([off[0], 0., off[1]]); C = see(q, B_); m, t, f, kk, z = tr(sunset, sunset_phase, w, h, C, [0., 0.], [light(0, B_ @ np.array([-.3, -.8, .5]), .8, -1)], 1800., .25, 0)
        on = m >= 0; g = burin.engrave(m, t, f, kk, Rd, NRd, OWNd, pitch, .10, LIN); row = np.mgrid[:h, :w][0] / (pitch * .8); a = np.clip((.36 - np.abs(row - np.floor(row) - .5)) * pitch * .8 + .5, 0, 1)[..., None]
        img = np.where(on[..., None], img * .12 * (1 - a) + g * a, img)
    C = see(p, A); lam = [light(0, A @ np.array([.7, -.5, .5]), .55, -1), light(1, (-46, 9, 26), 1.3, 15, 45.), light(1, (-46, 9, -20), 1., 15, 40.), light(1, (-46, -9, 26), 1.3, 15, 45.), light(1, (-46, -9, -20), 1., 15, 40.), light(1, (-118, -44, 22), 2.6, 15, 26.)]
    m, t, f, kk, z = tr(sunset, sunset_phase, w, h, C, [1., 0.], lam, 900., .10, 0, 1.); s = burin.engrave(m, t, f, kk, R, NR, OWN, pitch, .10, LIN); on = (m >= 0)
    halo = cv2.dilate(on.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(5 * ss * k) | 1,) * 2)) > 0
    img[halo] = LIN[0]; img = np.where(on[..., None], s, img).astype(np.float32); Zs = np.where(on, z * sc, Z).astype(np.float32); Zs[Z > 1e8] = 50.; Zs = np.where(on, z * sc, Zs).astype(np.float32)
    # what it breathes, ahead of it: a ruled fan with a white root
    for reg, wide, kk_, n in ((14, .34, 1.15, 26), (15, .22, 1.5, 18), (10, .10, 1.9, 9)): shaft2(img, Zs, cam.row(), noz - go * .20, go, wide, kk_, n, LIN, reg, .20 if reg != 10 else .19, 1.5 if reg != 10 else .5)
    return burin.down(img, ss)
@njit(parallel=True, fastmath=True)
def shaft2(img, Z, C, S0, A, tanh, k, n, lin, reg, near, reach):
    """burin.shaft, in a world whose unit is the tunnel's radius"""
    H, W = Z.shape
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; vx, vy, vz = C[3] * C[12] + C[6] * sx + C[9] * sy, C[4] * C[12] + C[7] * sx + C[10] * sy, C[5] * C[12] + C[8] * sx + C[11] * sy
            q = ln(vx, vy, vz); dx, dy, dz = vx / q, vy / q, vz / q; wx, wy, wz = C[0] - S0[0], C[1] - S0[1], C[2] - S0[2]
            b = dx * A[0] + dy * A[1] + dz * A[2]; d0 = dx * wx + dy * wy + dz * wz; e = A[0] * wx + A[1] * wy + A[2] * wz; den = 1 - b * b
            if den < 1e-6: continue
            t = (b * e - d0) / den; u = (e - b * d0) / den
            if u <= near or t <= 0 or t > Z[j, i]: continue
            cx, cy, cz = dy * A[2] - dz * A[1], dz * A[0] - dx * A[2], dx * A[1] - dy * A[0]; q = (cx * wx + cy * wy + cz * wz) / math.sqrt(den) / (u * tanh)
            if abs(q) >= 1: continue
            c = k * math.sqrt(1 - q * q) * math.exp(-(u - near) / reach); f = (math.asin(q) / math.pi + .5) * n; r = abs(f - math.floor(f) - .5); px = n * (t / (C[12] * W)) / (u * tanh * 3.14) + 1e-9
            a = clamp((c * .5 - r) / px + .5, 0., 1.) if px < .5 else min(c, 1.)
            for h in range(3): img[j, i, h] = img[j, i, h] * (1 - a) + lin[reg, h] * a

def three(W, H, ss=2):
    w, h = W * ss, H * ss; pitch = 6.5 * ss * W / 1920; cam = Cam((9, 56, 4), (-.1, 0, -1.2), 19.6, roll=0)
    L = [light(0, (-.35, .75, .55), 0.56, -1), light(1, (16, 6, 9), 1.2, 14, 16.), light(1, (-8, 6, 9), 1., 14, 16.), light(1, (-22, 6, 9), 1., 14, 16.)]
    M, T, Fz, K, Z = tr(aurora, aurora_phase, w, h, cam.row(), [0., 5.5, 15.5], L, 260., .10, 1)
    x, y = grid(w, h); M, T, Fz = ground(M, T, Fz, .62 - .9 * np.hypot(x * .9, (y - .05) * 1.3) ** 1.2, pitch)
    R, NR, OWN = tables(); return burin.down(burin.engrave(M, T, Fz, K, R, NR, OWN, pitch, .10, LIN), ss)
if __name__ == '__main__':
    n = int(sys.argv[1]); W = int(sys.argv[2]) if len(sys.argv) > 2 else 1920; im = (one, two, three)[n - 1](W, W * 9 // 16)
    p = (OUT if W == 1920 else WIP) / f'ship_{n}.png'; cv2.imwrite(str(p), im[..., ::-1])
    s = cv2.resize(im, (200, 112), interpolation=cv2.INTER_AREA); cv2.imwrite(str(WIP / f'small_{n}.png'), cv2.resize(s, (800, 448), interpolation=cv2.INTER_NEAREST)[..., ::-1]); print(p)
