"""2. THE ROSE. Dore's wheel of angels turned inside out: tiers of small ringed forms, ring against ring, round a black disc."""
from kit import *
N = 192
# a pattern of tiers, inside to outside, repeats outward for ever: (height in ln r, forms in the ring, turn, kind)
TIERS = np.array([[.150, 96, 1, 0], [.115, 144, -1, 1], [.115, 144, 1, 1], [.055, 288, -1, 2]], float); PAT = TIERS[:, 0].sum(); EDGE = np.concatenate([[0], np.cumsum(TIERS[:, 0])])
@njit(**J)
def form(a, b, asp, kind):
    """one worm-made thing in its cell: a across (-.5..: .5), b outward from the middle 0..1. -> (inside, tone, line phase)"""
    x = a; y = b * asp                                                          # both in cell widths
    hd = .30 + .10 * asp; best = -1.; tone = 0.; ph = 0.
    if kind == 2:                                                               # a stitch
        d = max(abs(x) - .30, abs(b - .5) - .34)
        return (1., .75, y * 8) if d < 0 else (-1., 0., 0.)
    # wings: two swept arcs behind the body
    wx = abs(x); wy = y - hd * .9; cur = wy - 1.5 * wx * wx * asp * .8
    if 0 < cur < .55 * asp * (1 - wx * 1.55) and wx < .5: best = .5; tone = .50 - .45 * (cur / (.55 * asp)) + (.12 if x < 0 else -.06); ph = cur * 9 + 100
    # body: a tapering grub, ringed, its head bowed inward
    r = .215 * (1 - .55 * clamp((y - hd) / asp, 0., 1.)); q = x / r
    if y > hd and y < asp * .97 and abs(q) < 1: best = 1.; s = (y - hd) / asp; seg = math.sin(TAU * (s * 6 + .10 * q * q)); tone = (.92 - .62 * s) * (.55 + .45 * math.sqrt(1 - q * q)) - (.16 if q > .25 else 0.) + .10 * seg; ph = (s + .06 * q * q) * 26
    dx, dy = x, y - hd + .06; rr = math.sqrt(dx * dx + dy * dy) / .235
    if rr < 1:
        best = 1.; tone = 1.05 - .5 * rr - (.2 if x > .08 else 0.); ph = rr * 5
        if rr < .42 and dy < .03: tone = 0.                                    # an opening, toward the centre. Not a face
    return best, max(tone, 0.), ph

@njit(parallel=True, fastmath=True)
def draw(H, W, B, TI, ED, n):
    M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); K = np.full((H, W), -1, np.int8); P = np.ones((H, W), np.float32)
    pat = ED[n]; R0 = B[2]
    for j in prange(H):
        for i in range(W):
            X, Y = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; x, y = X - B[0], Y - B[1]; r = math.sqrt(x * x + y * y)
            fl = R0 * (1 + .006 * math.sin(9 * math.atan2(y, x) + B[5]) + .004 * math.sin(23 * math.atan2(y, x) - 2 * B[5]))
            if r < R0: M[j, i] = 0; T[j, i] = 0; continue
            # the outer tiers are nearer: their middle slides off the disc's
            for _ in range(3): k = math.log(max(r, 1e-4) / R0); x = X - B[0] - B[3] * k; y = Y - B[1] - B[4] * k; r = math.sqrt(x * x + y * y)
            if r <= R0: r = R0 * 1.0001
            th = math.atan2(y, x) / TAU; v = math.log(r / R0) - B[6] * pat; lum = 0.; hit = -1.
            for look in range(2):                                              # the nearer tier's heads hang over the tier inside it
                pass
            g = math.floor(v / pat); w = v - g * pat; t = 0
            while t < n - 1 and w > ED[t + 1]: t += 1
            for step in (1, 0):
                tt = t + step; gg = g
                if tt >= n: tt = 0; gg += 1
                h = TI[tt, 0]; lap = .0 if TI[tt, 3] == 2 else .22
                b = (v - gg * pat - ED[tt] + lap * h) / (h * (1 + lap))
                if b < 0 or b > 1: continue
                num = TI[tt, 1]; c = th * num + TI[tt, 2] * B[7] * num / 24 + .5 * (tt % 2); idx = math.floor(c); a = c - idx - .5; asp = h * (1 + lap) * num / TAU
                ins, tone, ph = form(a, b, asp, int(TI[tt, 3]))
                if ins > 0: hit = ins; lum = tone; F[j, i] = ph; break
            rel = math.log(r / R0)                                              # how far out, in ln
            arm = math.sin(TAU * (2 * th - B[6]) - 2.6 * rel) * .5 + .5                 # two great arms of light, turning
            lit = (1.25 * math.exp(-rel * .30) + .20) * (.22 + 1.05 * arm ** 1.6)
            if hit < 0: M[j, i] = 1; T[j, i] = 0.; continue
            zone = 5 if rel < .16 else 4 if rel < .42 else 3 if rel < 1.0 else 2
            M[j, i] = zone; T[j, i] = clamp(lum * (lit if zone < 4 else .7 + .3 * arm), 0., .999)
    return M, T, F, K, P
RAMP = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 1, 2, 3], [0, 1, 3, 13], [0, 2, 13, 14], [0, 13, 14, 10]]); NR = np.array([2, 2, 4, 4, 4, 4])
def rim(img, x, y, r, k, p):
    """the burning edge: thin above, swelling where the ship will meet it"""
    H, W = img.shape[:2]; m = int(r * 1.15); x0, y0 = int(x) - m, int(y) - m; jj, ii = np.mgrid[y0:y0 + 2 * m, x0:x0 + 2 * m].astype(np.float32); d = np.hypot(ii + .5 - x, jj + .5 - y); t = np.arctan2(-(jj - y), ii - x)
    low = .5 - .5 * np.sin(t - .5 - .35 * sn(p)); fl = 1 + .22 * np.sin(17 * t + TAU * p) * np.sin(7 * t - 2 * TAU * p)
    for w, reg in (((2.2 + 9 * low ** 2) * fl, 14), ((1.2 + 4.2 * low ** 3) * fl, 10)):
        a = np.clip(np.minimum(d - r + 1.5 * k, r + w * k - d) + .5, 0, 1)[..., None]; q = img[y0:y0 + 2 * m, x0:x0 + 2 * m]; q[:] = q * (1 - a) + LIN[reg] * a
def frame(p, W, H):
    cx, cy, R0 = .03, .035, .085
    M, T, F, K, P = draw(H, W, np.array([cx, cy, R0, -.030 + .012 * sn(p), -.045 + .010 * sn(p, 1, .25), TAU * p, p, p * 1.0]), TIERS, EDGE, len(TIERS))
    img = cut(M, T, F, K, RAMP, NR, P * 6 * W / 1920, .08, LIN); x, y = W / 2 + cx * W, H / 2 - cy * W; k = W / 1920
    rim(img, x, y, R0 * W, k, p)
    cam = Cam((0, 0, 0), (0, 1, 0), 28); jj, ii = np.mgrid[:H, :W]; blk = np.hypot(ii + .5 - x, jj + .5 - y) < R0 * W
    f = 28 / 36; c = np.array([-.108 + .010 * sn(p, 1, .2), 1., -.140 + .010 * sn(p, 1, .6)]); goal = np.array([cx / f, 1.25, cy / f]); h = goal - c; h /= np.linalg.norm(h)
    Z = np.where(blk | ((ii - x) * h[0] - (jj - y) * h[2] > 0), 0, 1e9).astype(np.float32)          # nothing comes back out of there
    s = Ship(c, h + np.array([.10 * sn(p), 0, .10 * sn(p, 1, .3)]), .125 / 112, roll=.5 + .12 * sn(p, 1, .1), up=(0, -1, .4))
    shine(img, Z, cam, s, h, half=5.5, k=.75, n=7, reach=.35, near=.006)
    s.draw(img, cam, edge=(.8, .45), key=(.4, -.5, .8), reg=10, ew=2, halo=3, thr=.62, faces=(3, 14, 2, 3, 14, 2, 3)); lamp(img, *project(cam, s.lamp, W, H)); return img
if __name__ == '__main__': main(frame, 'tunnel_2', N, 0)
