"""5. The acting test: one person in a round window, with nobody looking.   window.py [--small]"""
from versions import *
RW = .97                                                                                                             # the window's radius; its lowest point is the origin
def sill(y): return RW - math.sqrt(RW * RW - y * y)
def on_sill(y, up): a = math.asin(y / RW); return V(0, y - math.sin(a) * up, sill(y) + math.cos(a) * up)
F1, F2 = on_sill(-.44, .105), on_sill(-.15, .105)
LOOK = (-31, -7, 6)
SIT = {**EASY, 'pc': (-.02, .41, .250), 'pel': (0, -24, 0), 'che': (-6, 24, -3), 'neck': (-8, 33, 0), 'look': LOOK, 'footr': (-.10, F1[1], F1[2]), 'footl': (.12, F2[1], F2[2]), 'toer': -14, 'toel': 10, 'tipr': 27, 'tipl': 9, 'kneer': (-.35, -.4, 1), 'kneel': (.12, -.2, 1),
       'wr': (.015, -.150, .455), 'wl': (.150, -.165, .400), 'poler': (-.8, .1, -.6), 'polel': (.8, .1, -.6), 'handr': dict(f=(.80, -.20, -.30), n=(.10, .90, -.1), curl=(.5, .6, .5), step=.04, thumb=(.6, .5, .5)), 'handl': dict(f=(-.85, -.15, .05), n=(-.05, .95, -.2), curl=(.5, .7, .5)), 'pocket': 0., 'side': 1, 'curv': 1 / RW, 'floor': 0.}
HALF = {**blend(EASY, SIT, .5), 'pc': (0, .30, .62), 'pel': (0, 10, 0), 'che': (0, 38, 0), 'neck': (0, 26, 0), 'look': (0, 6, 0), 'wr': (-.34, -.38, .80), 'wl': (.36, -.38, .80), 'footr': (-.13, -.16, .13), 'footl': (.14, -.10, .12), 'tipr': 8, 'tipl': 5, 'curv': .35, 'handr': EASY['handr'], 'handl': EASY['handl']}
NEAR = {**blend(HALF, SIT, .8), 'wr': (-.20, -.36, .62), 'wl': (.30, -.34, .58)}
WEAR = [(n, dict(k)) for n, k in FOUR['wear']]; WEAR[0][1].update(rise=.31, hipw=1.10, inseam=.82, hem=.50); WEAR.pop(1)
FIVE = {**FOUR, 'wear': WEAR, 'late': [('cowl', dict(circ=.66, tall=.56, up=.080, drop=.13, folds=5, bend=.12, lean=26, yaw=-8, tilt=.0))], 'poses': [EASY, HALF, NEAR, SIT], 'sim': dict(sub=800, move=2.8, settle=1.2, h=.0115), 'show': dict(handl=1, shirt=1), 'pocket': 0, 'len': {**FOUR['len'], TROUSER: 87 * .013}, 'at': (0, .12, .75), 'high': 1.7}
WALLM, LIPM, X0, X1 = 15, 16, -.46, .34
@njit(fastmath=True)
def room(x, y, z, P):
    """the person, and a thick wall with one round hole in it"""
    d, m = solids(x, y, z, P); r = math.hypot(y, z - RW); q = max(max(X0 - x, x - X1), RW - r)
    if q > 0 and r > RW and x < X0: q = X0 - x
    if q < d: d = q; m = WALLM
    a, b = r - RW - .055, x - X0; q = math.hypot(max(abs(a) - .045, 0.), max(abs(b) - .030, 0.)) - .012                    # the frame it is seated in
    if q < d: d = q; m = LIPM
    return d, m
@njit(fastmath=True)
def cuts(x, y, z, nx, ny, nz, m, P):
    if m == WALLM or m == LIPM:
        r = math.hypot(y, z - RW); return r * 70 if abs(nx) > .5 else x * 75
    return lines(x, y, z, nx, ny, nz, m, P)
def stars(img, M, ss, seed=4, n=210):
    """points of light, each a size it can be printed at. The one they look at is the big one"""
    h, w = M.shape; rng = np.random.default_rng(seed)
    for k in range(n):
        x, y = rng.random() * w, rng.random() * h; s = rng.random() ** 5; r = (.75 + 1.9 * s) * h / 1080; c = [8, 9, 10][min(int(s * 4 + rng.random()), 2)]
        if k == 0: x, y, r, c = w * STAR[0], h * STAR[1], 3.4 * h / 1080, 10
        i0, j0 = int(x), int(y); R = int(r * 7 + 3)
        if not (R < i0 < w - R and R < j0 < h - R) or M[j0, i0] >= 0: continue
        jj, ii = np.mgrid[j0 - R:j0 + R + 1, i0 - R:i0 + R + 1]; d = np.hypot(ii - x, jj - y); on = d < r
        if k == 0: on |= (np.minimum(abs(ii - x), abs(jj - y)) < .7 * h / 1080 * (1 - d / (R + 1))) & (d < R)
        on &= M[jj, ii] < 0; img[jj[on], ii[on]] = burin.LIN[c]
STAR = (.655, .245)
FIVE['ramps'] = {**FIVE['ramps'], WALLM: ([0, 0, 1, 2, 8, 9],), LIPM: ([0, 0, 1, 2, 8, 9],), RUBBER: ([0, 1, 2, 2, 8, 9],), SKIN: ([0, 1, 2, 3, 14],), LID: ([0, 1, 2, 3, 14],), WHITE: ([1, 8, 9, 10, 10],), IRIS: ([0, 1, 2],), 90: ([0, 1, 2, 3],)}
FIVE.update(hosepath=hoses, eyekey=1, ground=False, mask=dict(open=.088, gx=.035, gz=.030), expo={})
KEYL = (1.0, -.42, .34)
def frame(scale=1., ss=2, grey=False):
    W, H = int(1920 * scale), int(1080 * scale); P, m, _ = assemble(FIVE); P = fit(FIVE, P, m); P[OPT + 1] = 0; mesh = pack([m]); t = time.time(); az = -70; at = V(-.1, -.02, .770); D = 6.5; cam = Cam(eye(at, az, D, .10), at, H / W * D / 1.60 * 36)
    f = P[HM + 3:HM + 6]; X = P[HM:HM + 3]; U = P[HM + 6:HM + 9]; eyes = np.column_stack([ball(P[HED:HED + 3] + SK * (f * 7 - X * 2.2 + U * 1.6), .05, 16), np.full(16, 1.)])                                    # the same light, let past the rim of the lens
    w, h = W * ss, H * ss; M, L, F, Z, N = see(room, solids, cuts, sew, w, h, cam.row(), P, *mesh, patch(turn(KEYL, az), 11, 28), patch(turn((0, 1, 0), az), 5, 1), eyes, dome(64), .3, .35, 30., .5 / cam.mm * 36 / w)
    skin = (M >= SKIN) & (M <= PUPIL); L[..., 1] = np.where(skin, L[..., 3] * np.where(M == WHITE, 2.6, 2.6), L[..., 1]); L[..., 3] = 0
    for q, x in {WALLM: .55, LIPM: .8, CLO + SLEEVEL: .80, CLO + SCARF: .9}.items(): L[..., 1][M == q] *= x
    T, K = mix(M, L, 1.12, 0., 0., .17); T = soften(M, T, 1.2 * ss * scale); T[M == GLINT] = 1; j, i = np.mgrid[:h, :w].astype(np.float32); x, y = i / h, (h - j) / h; bg = M < 0; q = np.hypot(x - 1.35, y - .30) / .62
    M[bg] = 90; T[bg] = (.20 + .36 * np.exp(-q ** 2))[bg]; F[bg] = (y * 170)[bg]; K[bg] = -1; img = cut(M, T, F, K, FIVE['ramps'], (4.6 * scale + 1.3) * ss); S = np.where(M == 90, -1, M); stars(img, S, ss); print('%.0f s' % (time.time() - t)); return burin.down(img, ss)
if __name__ == '__main__':
    small = '--small' in sys.argv; img = frame(.5 if small else 1.); out = ROOT / ('out/designs2/wip/anarchist/a5.png' if small else 'out/designs2/anarchist_5.png'); cv2.imwrite(str(out), img[..., ::-1]); print(out)
