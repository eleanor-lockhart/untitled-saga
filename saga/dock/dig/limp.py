"""P7: a hand, hanging; one line of red down it, and a drop."""
from memkit import *
import hand as HN
OL = 40 + HN.N                                                                             # where the red's points lie in P
@njit(fastmath=True)
def scene7(x, y, z, P):
    q, i = HN.hand(x, y, z, P[40:40 + HN.N]); d = q * .92; m = NAIL if i == 1 else HOLE if i == 3 else BONE
    if d < .012:                                                                             # the red lies on the skin, thicker toward its end
        n = int(P[0]); e = 1e9
        for k in range(n - 1): o = OL + 4 * k; e = smin(e, cap(x, y, z, P[o], P[o + 1], P[o + 2], P[o + 4], P[o + 5], P[o + 6], P[o + 3], P[o + 7]), .0008)
        if e < d: m = RED
        d = min(d, e)
    if P[37] > .0002:                                                                        # the drop: round below, drawn out above to where it hangs or hung
        X, Y, Z = x - P[34], y - P[35], z - P[36]; q = ln(X, Y, Z) - P[37]
        if P[38] > 0: q = smin(q, cap(X, Y, Z, 0., 0., P[37] * .3, 0., 0., P[38], P[37] * .62, .0005), .004)
        if q * .8 < d: d = q * .8; m = RED
    return d, m
@njit(fastmath=True)
def phase7(x, y, z, nx, ny, nz, m, P): return HN.hand_phase(x, y, z, nx, ny, nz, 0, P[40:40 + HN.N]) * 1.1 if m != RED else z * 300
SH = HN.shape((7, 1, -5, -13), ((14, 22, 10), (18, 26, 12), (24, 30, 14), (30, 34, 16)), (34, 24, 6, 16, 20))
OL, NL = 40 + HN.N, 64
@njit(fastmath=True)
def skin(p, n, P):
    """from outside along n to the skin"""
    x, y, z = p; t = 0.
    for _ in range(60):
        d = HN.hand(x + n[0] * t, y + n[1] * t, z + n[2] * t, P)[0]
        if d < .0002: break
        t += d * .8
    return x + n[0] * t, y + n[1] * t, z + n[2] * t
def P7(t, W, H, ss=2):
    P = np.zeros(OL + 4 * NL + 8); sw = .010 * math.sin(t * 5.); kw = dict(at=(sw * .3, 0, .105), f=(.10 + sw, -.10, -1.), n=(.55, .80, 0.), shape=SH, right=True, fore=(-.06, .06, 1.), forelen=.40, thick=1.0); Q = HN.pose(**kw); P[40:40 + HN.N] = Q
    # the way of the red: down the back of the hand, over the second knuckle, along the finger to its tip. It wanders, and it lies on the skin
    J_ = np.array([HN.where(Q, 1, k) for k in (0, 1, 2, 3)]); wr = np.array(kw['at'], float); n = np.array(kw['n'], float); n /= np.linalg.norm(n); side = np.cross(n, (0, 0, -1.)); B = np.array([wr + (0, 0, .075) - side * .006, wr + (0, 0, .02) - side * .001, wr * .6 + J_[0] * .4, J_[0], J_[1], J_[2], J_[3]]); L_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(B, axis=0), axis=1))]; u = np.linspace(0, L_[-1], NL)
    C = np.array([np.interp(u, L_, B[:, c]) for c in range(3)]).T; k = u / L_[-1]; C += side * (.0032 * np.sin(k * 17 + 1) + .0016 * np.sin(k * 41))[:, None] * np.clip((1 - k) * 6, 0, 1)[:, None]; bk = -np.array([HN.looks(Q, 1, q) for q in (0, 1, 2)]); D = np.array([np.interp(u, L_, np.r_[[-n[c]] * 3, [bk[0][c], bk[0][c] * .5 + bk[1][c] * .5, bk[1][c] * .5 + bk[2][c] * .5, bk[2][c]]]) for c in range(3)]).T; D /= np.linalg.norm(D, axis=1, keepdims=True)
    S = np.array([skin(tuple(c + d * .035), tuple(-d), Q) for c, d in zip(C, D)]); go = keys(t, (0, .44), (.10, .60), (.17, .66), (.32, 1.), (1, 1.)); m = max(int(go * (NL - 1)), 2); w = .0016 + .0005 * np.sin(k * 23) + .0004 * np.sin(k * 57 + 2); w = w + .0016 * np.exp(-((k - go) / .02) ** 2) * (go < .999); P[0] = m + 1; P[OL:OL + 4 * NL] = np.c_[S + D * .0004, w].ravel()
    tip = S[-1] + np.array([0, 0, -.001]); sw_ = sm(.29, .50, t); f = max(t - .50, 0.); r = .0066 * sw_ ** .6; fallen = .5 * 9.8 * f * f * .9; P[37] = r; P[38] = r * 1.6 + .006 * sw_ if f == 0 else r * 1.9 * math.exp(-f * 6); P[34:37] = tip + np.array([0, 0, -(r * 1.0 + .006 * sw_) - fallen])
    cam = aim((-.30, -.62, .02), (.004, 0, .010), 58); L = [light(0, (-.86, -.22, .34), 1.0, -1), light(0, (.78, .10, -.45), .62, 14)]; B = trace(scene7, phase7, cam, W, H, P, L, ss, far=3., amb=.04); return burin.down(ink(B), ss)
