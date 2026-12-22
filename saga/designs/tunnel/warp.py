"""4. THE WARP. Three ruled ring-systems, off-centre from one another. Where they cross, the lines beat, and the beats open."""
from kit import *
N = 180                       # 7.5 s
# the cycle: fifteen registers in an order that climbs and falls in brightness, the dark ones held twice. F is not in it: F is the lamp's
CYC = np.array([0, 0, 1, 1, 2, 2, 3, 8, 13, 14, 9, 10, 7, 6, 12, 11, 5, 4])
@njit(parallel=True, fastmath=True)
def draw(H, W, S, step, lin, cyc, B):
    """S rows: centre x, y, throat radius, rings per unit, phase, twist arms, thickness"""
    out = np.zeros((H, W, 3), np.float32); n = S.shape[0]; nc = len(cyc)
    for j in prange(H):
        for i in range(W):
            x, y = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; ph = np.zeros(3); on = np.zeros(3); far = 1e9; who = 0; dep = np.zeros(3)
            for s in range(n):
                q = S[s]; u, v = x - q[0], y - q[1]; r = math.sqrt(u * u + v * v); k = math.log(max(r, 1e-5) / q[2]); dep[s] = k
                f = q[3] * k - q[4] + q[5] * math.atan2(v, u) / TAU; ph[s] = f; px = math.sqrt(q[3] ** 2 + (q[5] / TAU) ** 2) / (r * W) + 1e-9
                a = f - math.floor(f); w = q[6]; on[s] = clamp((w * .5 - abs(a - .5)) / px + .5, 0., 1.) if k > 0 else 0.
            hole = min(dep[0], min(dep[1], dep[2])) if n > 2 else min(dep[0], dep[1])
            if hole < 0:
                for h in range(3): out[j, i, h] = lin[0, h]
                continue
            beat = ph[0] - ph[1] + (0. if n < 3 else 0.)
            a = on[0] + on[1] - 2 * on[0] * on[1]                                   # where both rule, neither does
            if n > 2: a = a + on[2] - 2 * a * on[2]
            idx = int(math.floor(beat * B[0] + step)) % nc; c = cyc[idx]
            e = ((x - B[1]) * B[4] + (y - B[2]) * B[5]) / B[3]; g = (-(x - B[1]) * B[5] + (y - B[2]) * B[4]) / B[3]      # where the lamp lands
            if e * e * 2.2 + g * g < 1: c = 15
            for h in range(3): out[j, i, h] = lin[0, h] * (1 - a) + lin[c, h] * a
    return out
def frame(p, W, H):
    ax, ay, bx, by = -.17 + .009 * sn(p), .035 + .011 * sn(p, 1, .25), .055 + .009 * sn(p, 1, .4), -.035 + .012 * sn(p, 1, .1)          # small: a larger sway makes the beats flicker (flash.py)
    S = np.array([[ax, ay, .088, 30, 4 * p, 18, .5], [bx, by, .020, 22, 4 * p, 0, .5]], float)
    cam = Cam((0, 0, 0), (0, 1, 0), 28); f = 28 / 36; q = np.array([.250 + .012 * sn(p, 1, .2), -.105 + .010 * sn(p, 2, .1)]); t = np.array([bx + .040, by - .012])
    s = Ship((q[0] / f, 1, q[1] / f), (-.92 + 0 * p, .40 + .16 * sn(p, 1, .3), .22 + .07 * sn(p, 1, .55)), .092 / 112, roll=-.35 + .15 * sn(p, 1, .1))
    d = np.array([t[0] - q[0], t[1] - q[1]]); d /= np.linalg.norm(d)
    img = draw(H, W, S, math.floor(p * 18 + 1e-6), LIN, CYC, np.array([1., t[0], t[1], .021, d[0], d[1]]))
    jj, ii = np.mgrid[:H, :W]; Z = np.where(((ii + .5 - W / 2) / W - t[0]) * d[0] + ((H / 2 - jj - .5) / W - t[1]) * d[1] > -.012, 0, 1e9).astype(np.float32)
    l = s.lamp; x, y = project(cam, l, W, H); aim = np.array([t[0] / f, 1.02, t[1] / f]) - l; a = aim / np.linalg.norm(aim); half = math.degrees(math.atan(.020 / f / np.linalg.norm(aim)))
    shine(img, Z, cam, s, aim, half=half, k=.8, n=5, reach=2., near=.008)
    s.draw(img, cam, edge=(-.4, .8), key=(-.2, -.5, 1), ew=2, halo=5); lamp(img, x, y); return img
if __name__ == '__main__': main(frame, 'tunnel_4', N, 40)
