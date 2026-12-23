"""P1: the writing, by orange light. A glove takes the last dirt off it and is gone. The rock and its strokes are writing.py's (P4 is the same place, nearer)."""
from memkit import *
import hand as HN
from marks import cut
from writing import rock, G0, GN, U0_
R1 = RAMP.copy(); N1 = NR.copy(); O1 = OWN.copy(); R1[ROCK, :5] = [0, 0, 14, 14, 10]; N1[ROCK] = 5; O1[ROCK] = 1; R1[GLOVE, :5] = [0, 1, 8, 9, 9]; R1[ORANGE, :5] = [0, 0, 1, 14, 14]; N1[ORANGE] = 5
@njit(parallel=True, fastmath=True)
def lay(P):
    """writing.py's rock, a little smoother (this light is flatter), and dirt on it up to where the glove has been"""
    for j in prange(GN):
        for i in range(GN):
            x, y = P[14] + i * P[16], P[15] + j * P[16]; c = y - .012 * math.sin(x * 5.) - .004 * math.sin(x * 17.); z = .20 * math.sqrt(c * c + .00003) + .010 * vn(x * 9 + 3, y * 9) + .0012 * vn(x * 31 + y * 13, y * 31 - x * 13) + .0005 * vn(x * 112 - y * 41, y * 112 + x * 41)
            e = abs(y - .008 - .02 * math.sin(x * 9)) - .142 - .02 * vn(x * 24, y * 24); s = clamp(-e / .03, 0., 1.) * clamp((P[0] - x - .02 * math.sin(y * 60) - .03 * vn(y * 40, 3.)) / .03, 0., 1.); s = s * s * (3 - 2 * s); th = .012 + .020 * vn(x * 16 + 5, y * 16) + .006 * vn(x * 60, y * 60) + .0018 * vn(x * 190, y * 190)
            th += .030 * math.exp(-((x - P[0] - .02) / .035) ** 2) * (1 if e < .02 else 0) * (.5 + vn(x * 50, y * 50)); P[G0 + j * GN + i] = z + th * (1 - s) - .013 * cut(x + U0_, y, 0) * s
@njit(fastmath=True)
def scene1(x, y, z, P):
    g = z - rock(x, y, P); d = g * .55; m = ROCK
    if z > .15: d = min(d, z - .12)
    q, i = HN.hand(x, y, z, P[20:20 + HN.N])
    if q * .9 < d: d = q * .9; m = ORANGE if i == 2 and P[8] * (x - P[20]) + P[9] * (y - P[21]) + P[10] * (z - P[22]) > .035 else (GLOVE if i != 3 else HOLE)
    return d, m
@njit(fastmath=True)
def phase1(x, y, z, nx, ny, nz, m, P):
    if m == GLOVE: return HN.hand_phase(x, y, z, nx, ny, nz, 0, P[20:20 + HN.N])
    if m == ORANGE: return (P[8] * (x - P[20]) + P[9] * (y - P[21]) + P[10] * (z - P[22])) * 330.
    return (y + .3 * z + .010 * math.sin(x * 7)) * 420
def P1(t, W, H, ss=2):
    P = np.zeros(G0 + GN * GN); gx = keys(t, (0, .03), (.04, .10), (.17, .52), (.5, 1.2)); P[0] = max(gx - .035, .0) + (.4 if t > .16 else 0.); P[14:17] = -.44, -.36, .98 / GN; fore = np.array([.50, -.80, .34]); fore /= np.linalg.norm(fore); P[8:11] = fore
    P[20:20 + HN.N] = HN.pose(at=(gx + .055, -.120, .070), f=np.array([-.34, .92, -.10]), n=(-.34, -.05, -1.), shape=HN.blend(HN.FLAT, HN.RELAXED, .30), right=True, wrap=1., thick=1.22, fore=fore, forelen=.42, bare=(0, 0, 0, 0, 0), scale=1.05); lay(P)
    lamp = np.array([-.47 + .02 * math.sin(t * 9), .035, .155 - .030 * sm(.0, .45, t)]); cam = aim((.056, -.155, .43), (.056, .004, .0), 31, roll=-4.); L = [light(1, lamp, 2.0, 14, .24), light(0, (-.95, .04, .29 - .03 * sm(0, .30, t)), 1.26, 14)]; B = trace(scene1, phase1, cam, W, H, P, L, ss, far=3., amb=.04)
    r = np.random.default_rng(5); V = []
    for q, (tq, xq) in enumerate(((-.03, .10), (.04, .20), (.09, .34))):
        n = 60; p = np.c_[xq + r.uniform(-.04, .04, n), r.uniform(-.11, .13, n), np.full(n, .035)]; v = np.c_[r.uniform(.3, 1.6, n), r.uniform(-.4, .5, n), r.uniform(.1, .9, n)]; V.append(Clods(q, p, v, .0010 + .0045 * r.random(n) ** 3, tq).tris(t))
    tris(B, cam, np.concatenate(V), DIRT, L, amb=.10, freq=1500.); img = burin.engrave(B.M, B.T, B.F, B.K, R1, N1, O1, 6.5 * ss * H / 1080, .08, LIN); img[B.M < 0] = LIN[0]; return burin.down(img, ss)
