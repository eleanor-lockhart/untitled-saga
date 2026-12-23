"""D4: one of them looks up. D5: three who get on. The Anarchist and their mother are saga/shift's, Alison is common/people.py's; all of them in the registers of her mind."""
from digkit import *
import functools
S_ = ROOT / 'saga/shift'; sys.path += [str(S_ / 'window'), str(S_ / 'mind'), str(S_ / 'common')]
import cast, scientist as SC
DRAIN = {2: 1, 3: 8, 4: 1, 5: 8, 6: 9, 7: 9, 11: 8, 12: 9, 13: 9, 15: 10}
def drained(r): return [DRAIN.get(int(q), int(q)) for q in r]
GREY = {0: {m: drained(r) for m, r in cast.RAMPS[0].items()}}; GREY[0].update({cast.SKINM: [0, 1, 8, 9, 9], cast.LIDM: [0, 1, 8, 9, 9], cast.CL + cast.SLEEVER: [0, 1, 14, 14, 14, 14], cast.CL + cast.BLANKET: [0, 1, 8, 8], cast.ORING: [0, 1, 8, 9], cast.CL + cast.SCARF: [0, 0, 1, 1, 8, 8], cast.CAPM: [0, 0, 1, 8, 8, 9], cast.BANDM: [0, 0, 1, 8, 9]})
cast.HAND['wrap'] = ([0, 1, 1, 8, 9],) * 6
@njit(fastmath=True)
def dirt(x, y, z, P):
    d = z - .10 * vn(x * 2.2, y * 2.2) - .05 * vn(x * 6, y * 6) - .02 * vn(x * 19, y * 19) + .10 - P[0] * .5 * math.exp(-((x - P[1]) ** 2 + (y - P[2]) ** 2) / .5); return d * .75, EARTH
@njit(fastmath=True)
def dphase(x, y, z, nx, ny, nz, m, P): return math.hypot(x - 2, y - 3) * 22 + 2 * vn(x * 2, y * 2) + z * 20
D4CAM = Cam((-.12, 1.30, 2.60), (-.02, .10, 1.455), 42)
@functools.lru_cache(2)
def under(W, H, ss):
    """the ground behind D4: it does not move"""
    B = trace(dirt, dphase, D4CAM, W, H, [0, 0, 0], [light(0, (.62, .45, .40), .55, -1)], ss, far=12., amb=.06); return ink(B), B.Z
def D4(t, W, H, ss=2):
    t2 = two(t); cam = D4CAM; u = keys(t2, (0, 0.), (.42, 0.), (.66, 1.06), (.76, 1.), (2, 1.)); e = keys(t2, (.50, .10), (.70, 1.12), (1.4, 1.0)); L = [light(0, (.62, .55, .62), 1.05, -1), light(0, (-.75, .15, .35), .45, -1)]
    img, Z = under(W, H, ss); img, Z = cast.over(img.copy(), Z.copy(), cast.person(cam, W, H, pose='STAND', yaw=0, look=(mix(16, 0, u), mix(-22, 36, u), mix(5, -5, u)), open=e, eye_at=cam.eye, eyes=1.5, eyelight=.7, brow=.55, breath=.4, lights=L, amb=.14, ramps=GREY, ss=ss)); return burin.down(img, ss)
D4.on = 2
# ------------------------------------------------------------------ D5
import people as PP, act, bubble
@njit(fastmath=True)
def alone(x, y, z, P): return PP.people(x, y, z, P)
@njit(fastmath=True)
def alonep(x, y, z, nx, ny, nz, m, P): return PP.people_phase(x, y, z, m, P)
AAT = np.array([-.52, .10, 0.]); KID = np.array([.03, -.16, 0]); MUM = np.array([.80, .42, 0])
def alison(t, look, a):
    """turned to the Anarchist, one hand on their shoulder"""
    s = .010 * math.sin(t * 1.9); return PP.pose('alison', at=AAT, A=PP.frame(fwd=(.55, -.83, 0), up=(0, 0, 1)), hips=(-.03 + s, 0, 0.), pelvis=(8, 0, -3), chest=(12, 3, -2), look=look, handr_w=(-.225, -.30, 1.475 + .4 * s), handl=(-.25, .06, .98), elbr=(.9, -.2, -.6), elbl=(-1, -.6, 0), fr=(-.10, .99, -.10), nr=(-.2, -.1, -1), curlr=.22, curll=.3, act=a)
def layer_alison(cam, W, H, t, p, hist, L, ss, key):
    w, h = W * ss, H * ss; P = PP.pack([p]); M, T, F, K, Z = burin.trace(alone, alonep, w, h, cam.row(), P, np.array(L, float), 7., .10, .5 / cam.mm * 36 / w); T[M < 0] = 0; PP.dress(M, T, F, K, Z, cam, [(p, hist)], np.array(L, float), t, .0, (.35, 0, -1), key); RA, N_, OW = PP.ramps({})
    red = RA[PP.ACT['alison'] + act.HAIR].copy(); RA = np.vectorize(lambda q: {**DRAIN, 14: 9}.get(int(q), int(q)))(RA); b = PP.ACT['alison']; RA[b + act.HAIR] = red; RA[b + act.IRIS] = [0, 1, 1, 8, 8, 8, 8, 8]; X = cast.Layer(); X.img = burin.engrave(M, T, F, K, RA, N_, OW, 6.5 * ss * H / 1080, .10, LIN); X.M, X.Z = M, np.where(M < 0, 1e9, Z); return X
def far_field(B, cam, W, H, ss):
    """a pale evening low down, and heaps before it"""
    h, w = B.M.shape; j, i = np.mgrid[:h, :w].astype(np.float32); hy = .5 + cam.f[2] / math.hypot(cam.f[0], cam.f[1]) * cam.mm / 36 * W / H; y = hy - (j + .5) / h; x = i / w; sky = B.M < 0; low = y < 0; B.M[low] = EARTH; B.T[low] = np.clip(.30 + .5 * y[low] / .3, .02, 1); B.F[low] = j[low] / ss * 1080 / H / 6.5; sky &= ~low; B.M[sky] = SKYM; B.T[sky] = np.clip(.86 * np.exp(-np.maximum(y[sky], 0) / .13), 0, 1); B.F[sky] = j[sky] / ss * 1080 / H / 6.5; heap = .035 * np.interp(x, np.linspace(0, 1, 14), [.2, 1.3, .8, .3, .2, .9, 1.7, 1.0, .3, .2, .5, 1.5, 1.9, .9]); k = sky & (y < heap); B.M[k] = EARTH; B.T[k] = .12
def pit_edge(img, B, cam, W, H, ss, t):
    """behind them the pit: the far side of its steps, and the lights of those who still dig"""
    h, w = B.M.shape; hy = .5 + cam.f[2] / math.hypot(cam.f[0], cam.f[1]) * cam.mm / 36 * W / H; dot = np.zeros((h, w), np.uint8); cy = np.zeros((h, w), np.uint8); r = np.random.default_rng(8)
    for k in range(5):
        a = np.linspace(math.pi, 2 * math.pi, 160); rx, ry, y0 = .60 - .085 * k, .060 - .008 * k, hy + .085 + .040 * k; f = lambda q: np.stack([(.5 + rx * np.cos(q)) * w, (y0 + ry * np.sin(q) + .003 * np.sin(q * 17 + k)) * h], -1); m = np.zeros((h, w), np.uint8); cv2.polylines(m, [np.round(f(a) * 16).astype(np.int32)], False, 255, max(int(.0022 * h), 1), cv2.LINE_AA, 4); g = np.round((np.r_[f(a), f(a)[::-1] + (0, .026 * h)]) * 16).astype(np.int32); fc = np.zeros((h, w), np.uint8); cv2.fillPoly(fc, [g], 255, cv2.LINE_AA, 4); rule = (np.mgrid[:h, :w][1] * 1080 / h / 6.5 % ss < ss * .45); q = (fc / 255. * rule)[..., None]; img = img * (1 - q) + LIN[1] * q; q = (m / 255.)[..., None]; img = img * (1 - q) + LIN[9 if k < 2 else 8] * q
        for n in range(9 - k): p = f(np.array([math.pi * (1.06 + .88 * (n + r.random()) / (9 - k))]))[0] - (0, .010 * h); c = r.random() < .35; on = not c or math.sin(int(t * 6) * 2.3 + n * 5 + k) > -.3; cv2.circle(cy if c else dot, tuple(int(v * 16) for v in p), int((.0030 - .0002 * k) * h * 16 * (1 if on else .5)), 255, -1, cv2.LINE_AA, 4)
    for m, reg in ((dot, 10), (cy, 12)): q = (m / 255.)[..., None]; img = img * (1 - q) + LIN[reg] * q; glow(img, m / 255., reg, ss, H, .9, ((4, .9), (12, .6)))
    return img
def D5(t, W, H, ss=2):
    from ease import blink
    t2 = two(t); cam = Cam((.13, -3.30, 1.40), (.13, 0, 1.56), 57); B = blank(W, H, ss); far_field(B, cam, W, H, ss); img = pit_edge(ink(B), B, cam, W, H, ss, t2).astype(np.float32); Z = B.Z; L = [light(0, (-.55, -.62, .56), .95, -1), light(0, (.8, .5, .35), .55, -1)]; LA = [light(0, (.45, -.72, .50), .95, -1), light(0, (-.85, .35, .35), .7, -1)]
    nod = keys(t2, (0, 0.), (1.5, 0.), (1.66, -10.), (1.82, 3.), (1.98, -8.), (2.2, 0.), (3.0, 0.), (3.2, 9.), (3.7, 2.), (4.2, 2.), (4.34, -8.), (4.5, 2.), (4.66, -6.), (4.9, 0.)); sway = keys(t2, (0, .0), (1.2, .018), (2.4, .004), (3.4, .018), (4.6, .006), (5.5, .016))
    img, Z = cast.over(img, Z, cast.person(cam, W, H, pose='STAND', at=KID, yaw=36, look=(38, 3 + nod, 4), open=.8, gaze=(.1, .1), eyes=1.6, eyelight=.8, brow=.35, lower=.03, breath=.5 + .5 * math.sin(t2 * 2.2), sway=sway, lights=L, amb=.15, ramps=GREY, ss=ss))
    c = min(t2, 3.75); m = keys(t2, (0, 0.), (3.55, 0.), (3.75, 1.), (6, 1.)); img, Z = SC.over(img, Z, SC.person(cam, W, H, pose='STAND', at=MUM, yaw=134, look=(mix(-20 + 5 * math.sin(c * 1.7), 6, m), mix(-6 + 5 * math.sin(c * 2.9), -2, m), mix(-6, 1, m)), open=mix(.72, 1.0, m), gaze=(mix(-.4, .25, m), -.05 * m), smile=mix(.85, .15, m), brow=mix(.45, .0, m), eyes=1.5, breath=.5 + .5 * math.sin(c * 2), lights=L, amb=.15, ss=ss))          # when she looks she stops: nothing of her moves any more
    sml = keys(t2, (0, .15), (.45, .15), (.58, .95), (3.0, .95), (3.12, .85), (6, .85)); ey = keys(t2, (0, 0.), (4.55, 0.), (4.63, 1.), (5.05, 1.), (5.13, 0.), (6, 0.)); him = KID + np.array([-.12, .02, 1.62]); her = MUM + np.array([-.05, -.05, 1.70]); gz = him + (her - him) * ey
    talk = (.9 < t2 < 2.6 or 3.3 < t2 < 4.5) * (.5 + .5 * math.sin(t2 * 17) * math.sin(t2 * 5.3 + 1)); a = dict(gaze=tuple(gz), corner=sml, cheek=.45 * sml, part=1.2 * sml + 4.0 * max(talk, 0), jaw=3.5 * max(talk, 0), browout=1.2 * sml, lid=blink(t2, 2.9) * blink(t2, .4), time=t2); lk = lambda q: tuple(AAT + np.array([.46, -.82, 1.63 + .025 * math.sin(q * 3.1)]))
    p = alison(t2, lk(t2), a); img, Z = cast.over(img, Z, layer_alison(cam, W, H, t2, p, lambda s: PP.heads(alison(t2 - s, lk(t2 - s), None)), LA, ss, (.45, -.72, .50))); im = burin.down(img, ss)
    im = bubble.lay(im, t, (.31, .115, .24, .18), (.28, .30), sketch=None, write=4, haze=1., born=.8, gone=9.); im = bubble.lay(im, t, (.52, .105, .21, .17), (.49, .32), sketch=None, write=3, haze=1., born=1.7, gone=9.); return bubble.lay(im, t, (.71, .13, .18, .15), (.71, .30), sketch=None, write=3, haze=1., born=2.4, gone=3.6)
D5.on = 2
