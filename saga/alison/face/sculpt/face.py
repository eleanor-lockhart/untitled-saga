"""One frame of a face in the engraving.   from face import picture; picture(pose('young', ...), 960, 540)"""
from look import *
import burin
W_, G_ = 32, 8
def tables(d, own=()):
    R = np.zeros((32, 9), np.int64); N_ = np.full(32, 2, np.int64)
    for m, r in d.items(): R[m, :len(r)] = r; N_[m] = len(r)
    return R, N_, np.ones(32, np.int64)
BACK, SOOT = 20, 21
OB = .80                                        # keeps her light a little under the plain register, so that lines of 2 stay in it: that is what makes it brown
LOOK = dict(
    young={SKIN: [1, 2, 3, 9, 10], LIP: [0, 1, 2, 3], BROW: [0, 1], LASH: [0, 0], WHITE: [3, 9, 10], IRIS: [4, 5, 5], FLECK: [4, 6, 6], RING: [0, 0], PUPIL: [0, 0], GLINT: [10, 10], TEETH: [3, 9, 10], MOUTH: [0, 0], HAIR: [0, 0, 13, 14], CLOTH: [0, 0, 1, 2, 3], WET: [1, 2, 3], NOSTRIL: [1, 1], BACK: [0, 1, 2], METAL: [0, 8, 9, 10], SOOT: [0, 3, 9]},
    older={SKIN: [0, 1, 2, 14, 15], LIP: [0, 1, 2, 13], BROW: [0, 1, 8, 8, 9], LASH: [0, 0], WHITE: [3, 9, 10], IRIS: [1, 2, 2], FLECK: [1, 2, 3], RING: [0, 0], PUPIL: [0, 0], GLINT: [10, 10], TEETH: [3, 9, 10], MOUTH: [0, 0], HAIR: [2, 3, 9, 10], CLOTH: [0, 1, 2, 3], WET: [1, 2, 14], NOSTRIL: [0, 0], BACK: [0, 1, 2]})
FLAT = (WHITE, IRIS, FLECK, TEETH, LASH, PUPIL, GLINT, RING, NOSTRIL, MOUTH, WET)
def gbuf(P, W, H, cam, L, amb, ss=2, bald=False, sharp=5.): return trace(W * ss, H * ss, cam, P, np.array(L, float), amb, bald, sharp)
def key(who): return [lamp(-27, 27, 1.0, .45, .6), lamp(75, 8, .13, .6, 0.)] if who == 'young' else [lamp(-28, 32, .84, .5, .75), lamp(75, 8, .15, .6, 0.)]
@njit(parallel=True, fastmath=True)
def curls(x, y, z):
    """how near the edge between two curls: 0 in the middle of one, 1 on the edge"""
    o = np.zeros(len(x), np.float32)
    for n in prange(len(x)):
        a, b, c = x[n] / 13., y[n] / 13., z[n] / 13.; i0, j0, k0 = math.floor(a), math.floor(b), math.floor(c); d1 = d2 = 9.
        for i in range(-1, 2):
            for j in range(-1, 2):
                for k in range(-1, 2):
                    u, v, w = i0 + i, j0 + j, k0 + k; h = math.sin(u * 127.1 + v * 311.7 + w * 74.7) * 43758.5453; h -= math.floor(h); h2 = h * 57.31 % 1.; h3 = h * 913.7 % 1.; d = math.sqrt((u + h - a) ** 2 + (v + h2 - b) ** 2 + (w + h3 - c) ** 2)
                    if d < d1: d2 = d1; d1 = d
                    elif d < d2: d2 = d
        o[n] = max(0., 1 - (d2 - d1) / .34)
    return o
def years(m, T, X, R, P):
    """a woman who laughs easily: the fold from nose to mouth, the fan at the corner of the eye, a crease under it, two on the brow. Few, and they follow the skin"""
    ax, z = np.abs(R[..., 0]), R[..., 2]; Z = X[..., 2]; right = X[..., 0] > 0; pk = lambda n: np.where(right, P[globals()['q_' + n] + 1], P[globals()['q_' + n]])
    ck, cz = np.clip(pk('cheek'), 0, 1.2), np.clip(pk('cz'), 0, 1.2); D = np.zeros_like(T)
    def line(pts, w, k):
        nonlocal D; t = np.linspace(0, 1, len(pts)); q = np.linspace(0, 1, 14); p = np.stack([np.interp(q, t, [a[0] for a in pts]), np.interp(q, t, [a[1] for a in pts])], -1); d = np.full(T.shape, 1e9); tt = np.zeros(T.shape)
        for i in range(13):
            (a, b), (c, e) = p[i], p[i + 1]; u = np.clip(((ax - a) * (c - a) + (z - b) * (e - b)) / ((c - a) ** 2 + (e - b) ** 2), 0, 1); dd = np.hypot(ax - a - u * (c - a), z - b - u * (e - b)); n = dd < d; d[n] = dd[n]; tt[n] = ((i + u) / 13)[n]
        D = np.maximum(D, k * np.clip(1.4 - d / (w * (.25 + .75 * np.sin(np.pi * np.clip(tt * .85 + .1, 0, 1)))), 0, 1))
    line([(20.5, -38), (26, -46), (31, -55), (33.5, -64)], 2.2, .07 + .17 * cz)
    line([(18, -13), (27, -17.5), (38, -16.5), (45, -12)], 1.6, .08 + .17 * ck)
    for i in range(3): line([(51.5, 1.5 - 2.6 * i), (56, 3.2 - 4.2 * i), (61, 5.4 - 6.6 * i)], .85, .06 + .60 * ck)
    br = np.clip(np.maximum(pk('bin'), pk('bout')), 0, 1)
    for i in range(2): line([(0, 36 + 9 * i), (14, 37.5 + 9 * i), (30, 35.5 + 9 * i)], 1.5, .06 + .12 * br)
    q = (m == SKIN) & (R[..., 1] > 25); T[q] = np.clip(T - D, 0, 1)[q]
def apple(m, T, R, P):
    """young skin has no fold at rest; a real smile makes a short one, where the cheek is pushed up"""
    k = min(P[q_cheek], P[q_cz], 1.); 
    if k <= 0: return
    ax, z = np.abs(R[..., 0]), R[..., 2]; d = np.abs(np.hypot(ax - 8, z + 58) - 25.); a = np.arctan2(z + 58, ax - 8); q = (m == SKIN) & (R[..., 1] > 25); T[q] = np.clip(T - .34 * k * np.clip(1.3 - d / 1.9, 0, 1) * np.clip(1 - np.abs(a - .42) / .55, 0, 1), 0, 1)[q]
def soot(m, T, x, y, z, P):
    """black make-up: smeared round the eye, heaviest at the outer corner, and run down in a few short streaks"""
    for s in (-1, 1):
        ex = (x * s - 31.5) / 1.29; ez = z / 1.29; e = np.hypot((ex - 2.5) / np.where(ex > 2.5, 20., 17.5), (ez + .3) / np.where(ez > 0, np.clip(9.5 + .12 * ex, 5, 14), 9.0)); d = np.clip((1.18 - e) / .42, 0, 1)
        for i, (c, l, w) in enumerate(((-6, 9, .7), (1, 20, .9), (4.5, 11, .7), (9, 25, 1.), (13, 13, .8)) if s < 0 else ((-3, 13, .8), (3, 24, .9), (8, 12, .7), (11.5, 19, 1.))):
            t = (-6 - ez) / l; d = np.maximum(d, np.clip(1.6 - np.abs(ex - c - .5 * np.sin(ez * .35 + i)) / (w * (1.1 - .6 * np.clip(t, 0, 1))), 0, 1) * ((t > 0) & (t < 1)))
        sh = np.clip((.5 - P[q_up + (s > 0)]) / .3, 0, 1); d = np.minimum(d, 1 - .62 * sh * np.clip(1.5 - np.hypot((ex - 1) / 12.5, (ez - .5) / 5.) * 1.3, 0, 1))
        q = (m == SKIN) & (d > .02) & (y > 40); m[q] = SOOT; T[q] = (np.clip(T * 1.25, 0, 1) * (1 - d))[q]
    return T, m
def picture(P, W, H, who='young', cam=None, L=None, amb=.10, ss=2, gap=None, grey=False, bald=False, back=.45, light_side=1):
    cam = camera(0, 0, 1300, (0, 0, -6), 178) if cam is None else cam; L = key(who) if L is None else L; w, h = W * ss, H * ss
    M, T, X, NN, RR = gbuf(P, W, H, cam, L, amb, ss, bald); x, y, z = X[..., 0], X[..., 1], X[..., 2]; m = M.copy()
    if grey: v = np.where(M < 0, .2, np.clip(T, 0, 1)); return np.repeat(burin.down(np.repeat(v[..., None], 3, 2).astype(np.float32), ss)[..., :1], 3, 2)
    gap = dict(young=.32, older=.12)[who] if gap is None else gap; pitch = 5.6 * ss * max(W, H * 1.2, 890) / 1920
    R, NR, OWN = tables(LOOK[who]); j, i = np.mgrid[:h, :w].astype(np.float32)
    F = (z - .38 * y + .10 * np.abs(x)) * .8
    F = np.where(m == HAIR, (y + 5 * np.sin(z * .03) + 2 * np.sin(z * .09 + y * .05)) * .9 if who == 'young' else np.hypot(x + 10 * np.sin(z * .05), (z - 30) + 10 * np.sin(x * .05 + 1)) * .8, F)
    F = np.where(m == BROW, (np.abs(x) * .75 + z * 1.0) * 1.2, F); F = np.where(m == LIP, (np.abs(x) + .3 * z) * 1.1, F); F = np.where(m == CLOTH, (x * .5 - z) * .8, F)
    T = T.copy()
    q = m == SKIN; T[q] *= (1 - .18 * np.clip((-95 - z + .35 * (y - 40)) / 60, 0, 1))[q]                # the throat stays under the face
    q = m == TEETH; T[q] = np.where((np.abs((np.abs(x) + .3) / 7.6 % 1 - .5) > .47) | (np.abs(x) > 19), .3, np.where(np.abs(x) > 15, .55, .95))[q]
    if who == 'young':
        a = np.arctan2(x + 5, y + 12); n1 = lambda u, k: np.interp(u.ravel() % 512, np.arange(513), np.random.default_rng(k).random(513)).reshape(u.shape)
        n = .6 * n1((a + 4) * 34 + z * .02, 1) + .4 * n1((a + 4) * 83 + z * .03, 2); q = m == HAIR; T[q] = (np.clip(T * .30 + .38 + .30 * np.clip(NN[..., 0] * -1.6 - .95, 0, 1) + .30 * (n > .70) * np.clip(-1.4 * NN[..., 0] - .35, 0, 1), 0, .92) * np.where(n < .27 + .42 * np.clip(1.0 - T, 0, 1), .25, 1))[q]
        apple(m, T, RR, P); T[q & (NN[..., 2] < -.45)] *= .3; T[q & (y < 12) & (NN[..., 1] > .75) & (np.abs(x) < 84)] = .3                 # the hair behind the neck stays dark
        F = np.where(q, a * 80, F); T, m = soot(m, T, x, y, z, P)
    else: T[m == SKIN] = np.clip(T[m == SKIN] * OB + .02, 0, 1); q = m == HAIR; T[q] = np.clip(T[q] * .95 + .10 - .20 * curls(x[q], y[q], z[q]) * np.clip(1.25 - T[q], .15, 1), 0, 1); years(m, T, X, RR, P)
    T[m == WHITE] = np.clip(T[m == WHITE] * 1.35 + .1, 0, 1); T[m == IRIS] = np.clip(T[m == IRIS] * 1.1, .4, 1); T[m == FLECK] = np.clip(T[m == FLECK] * 1.1, .4, 1); pass
    T[m == BROW] = np.maximum(T[m == BROW] * 1.1, .72) if who == 'older' else .05; T[m == LIP] = np.maximum(T[m == LIP], .30)
    for f in FLAT: q = m == f; n = NR[f]; T[q] = (np.clip((T[q] * n).astype(int), 0, n - 1)) / (n - 1) * .9999 + (0)
    # the ground behind: plain, a little light on the side her shadow falls to
    b = m < 0; m[b] = BACK; T[b] = np.clip(back * (.35 + .9 * i / w) * (1 - .5 * np.abs(j / h - .45)), 0, .9)[b]; F[b] = (j / pitch)[b]
    K = np.full((h, w), -1, np.int8); T[m == METAL] = np.clip(T[m == METAL] * 1.2, 0, 1); img = burin.engrave(m, T.astype(np.float32), F.astype(np.float32), K, R, NR, OWN, pitch, gap, burin.LIN)
    return burin.down(img, ss)
REST = dict(young=dict(pitch=5, yaw=3, up=.90), older=dict(yaw=-3, up=.98, cz=.42, cheek=.3, bout=.1, pitch=1))
SIX = dict(
    rest=dict(),
    smile=dict(cx=(1.2, 1.25), cz=(1.2, 1.25), cheek=(1.2, 1.25), low=(.62, .66), up=.93, apart=1.15, jaw=.05, bout=.45, bin=.45, roll=2.5, pitch=3, yaw=0),
    polite=dict(cx=.8, cz=.58, cheek=0., low=0., up=1.0, press=.3, dull=.51, roll=0, yaw=1, pitch=1, bin=.1),
    afraid=dict(up=1.32, low=-.15, bin=(1.15, 1.05), bout=.3, knit=.9, cx=(.35, .4), cz=(-.4, -.35), cheek=0, apart=.7, jaw=.22, pitch=-3, roll=-2),
    absent=dict(up=.62, low=-.1, bout=.0, bin=.1, jaw=.24, apart=0., cz=-.1, look=(0, 9000, 1500), follow=.1, roll=-8, pitch=-2, cheek=-.1, dull=1, yaw=0),
    decided=dict(up=.88, low=.45, bin=-.85, bout=(-.15, 0), knit=.8, press=.8, cz=(-.05, 0), cheek=0, pitch=-6, jaw=0, yaw=0))
def ease(a, b, f): t = min(max((f - a) / (b - a), 0.), 1.); return t * t * (3 - 2 * t)
def turn(who, f):
    """96 frames: she is looking away; the eyes go to us; a blink inside the turn; the head arrives; she is polite; that goes, and the eyes stay"""
    R = dict(REST[who]); sg = 1 if who == 'young' else -1; e = ease(20, 23, f); a = np.array([sg * 640., 700., 40.]); b = np.array([0, 1300., 0.]); look = a + (b - a) * e
    h = ease(23, 40, f); dip = ease(20, 23, f) * (1 - ease(24, 32, f)); yaw = sg * (31 - 28 * h + 2.5 * dip); pitch = R['pitch'] - 3.5 * dip - 1.2 * math.sin(math.pi * h)
    bl = max(0., 1 - abs(f - 27) / 2.) if f < 27 else max(0., 1 - max(f - 28, 0) / 4.); bl = 1. if f in (27, 28) else bl;
    s = lambda d: ease(45 + d, 57 + d, f) * (1 - ease(71 + d, 85 + d, f)); s0, s1 = s(0), s(1.5); Q = dict(SIX['polite']); cz0 = R.get('cz', 0.); up = R['up'] * (1 - bl) * (1 - bl) ** .2
    return pose(who, yaw=yaw, pitch=pitch, roll=R.get('roll', 0) - 1.5 * sg * h - 1.0 * s0, look=look, up=up, low=.12 * bl, cx=(Q['cx'] * s0, Q['cx'] * s1), cz=(cz0 + (Q['cz'] - cz0) * s0, cz0 + (Q['cz'] - cz0) * s1), press=Q['press'] * s0, bin=-.12 * bl, bout=R.get('bout', 0.) + .10 * dip, cheek=R.get('cheek', 0.) * (1 - ease(43, 52, f)), dull=.51 * ease(46, 58, f))
def film(who, W=640, H=360, step=1):
    import subprocess
    p = OUT / ('turn_%s.mp4' % who if step == 1 else 'wip_turn_%s.mp4' % who); cam = camera(0, 0, 1300, (0, 0, -8), 90)
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H), '-r', str(24 / step), '-i', '-', '-r', '24', '-c:v', 'libx264', '-crf', '12', '-pix_fmt', 'yuv420p', str(p)], stdin=subprocess.PIPE); keep = []
    for f in range(0, 96, step):
        im = picture(turn(who, f), W, H, who, cam=cam); ff.stdin.write(im.tobytes()); keep.append(im)
    ff.stdin.close(); ff.wait(); print(p)
    n = [0, 20, 22, 25, 27, 30, 34, 40, 50, 60, 78, 95]; n = [keep[min(k // step, len(keep) - 1)][:, W // 5:-W // 5] for k in n]; save('wip_turn_%s.png' % who, np.vstack([np.hstack(n[i:i + 4]) for i in (0, 4, 8)]))
def six(who, W=480, H=540, ss=2, grey=False, names=None, **k):
    o = []
    for n in names or SIX:
        q = dict(REST[who]); q.update(SIX[n]); q.update(k); o.append(picture(pose(who, **q), W, H, who, ss=ss, grey=grey))
    return np.vstack([np.hstack(o[i:i + 3]) for i in range(0, len(o), 3)])
OUT = ROOT / 'out/alison/face/sculpt'
def save(n, im): OUT.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(OUT / n), im[..., ::-1]); print(OUT / n)
if __name__ == '__main__' and 'film' in sys.argv: film(sys.argv[1], step=int(sys.argv[3]) if len(sys.argv) > 3 else 1)
elif __name__ == '__main__':
    import time
    t = time.time(); a = sys.argv[1:]; who = a[0]; W = int(a[1]) if len(a) > 1 else 320; g_ = 'grey' in a; im = six(who, W, W * 9 // 8, 2, g_); print(time.time() - t); final = 'final' in a
    save('six_%s.png' % who if final else 'wip_%s%s.png' % (who, '_grey' if g_ else ''), im)
    if not final: save('wip_%s_small.png' % who, cv2.resize(im, (960, 720), interpolation=cv2.INTER_AREA))
