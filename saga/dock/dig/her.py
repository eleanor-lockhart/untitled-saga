"""Alison in the memory: P6, her face over something that lies out of the picture; P2, on a ladder, going down first. Her head is saga/alison/common/act.py's, her body people.py's; her hair keeps its red, all the rest of her goes into the memory's registers."""
from memkit import *
import people as PP, act
DRAIN = {2: 1, 3: 8, 4: 1, 5: 8, 6: 9, 7: 9, 11: 8, 12: 9, 15: 10}
def mem(R): return np.vectorize(lambda q: DRAIN.get(int(q), int(q)))(R)
R6, N6, O6 = act.tables(RAMP, NR, OWN); R6 = mem(R6); b6 = act.SLOT['alison']; R6[b6 + act.IRIS] = [0, 1, 1, 8, 8, 8, 8, 8]
def whole(M, T, F, K, skin, cloth):
    """the tip of her chin comes through the collar when she looks down: an island of skin in the cloth. It becomes cloth, in lines which go on from its left to its right"""
    import cv2; n, lab, st, _ = cv2.connectedComponentsWithStats((M == skin).astype(np.uint8), connectivity=8); h, w = M.shape
    for i in range(1, n):
        x, y, a, b, c = st[i]
        if c > .002 * w * h or y < .8 * h: continue
        x0, x1 = max(x - 3, 0), min(x + a + 3, w)
        if (M[y:y + b, x0] != cloth).mean() > .5: continue
        u = (np.arange(x0, x1) - x0)[None] / (x1 - 1 - x0)
        for A in (T, F): A[y:y + b, x0:x1] = A[y:y + b, x0:x0 + 1] * (1 - u) + A[y:y + b, x1 - 1:x1] * u
        K[y:y + b, x0:x1] = K[y:y + b, x0:x0 + 1]; M[y:y + b, x0:x1] = cloth
def P6(t, W, H, ss=2):
    t2 = two(t); w, h = W * ss, H * ss; cam = Cam((.02, -.62, -.10), (-.012, 0., -.018), 50); B = blank(W, H, ss)
    look = np.array([mix(.06, -.05, sm(.20, .32, t2)), -.33, -.40]); p = act.pose(gaze=tuple(look), roll=mix(5., 12., sm(.12, .52, t2)), pitch=mix(-14., -19., sm(.12, .5, t2)), yaw=mix(9., 4., sm(.15, .5, t2)), lid=.92, browin=2.0, browout=(3.2, 2.0), corner=.10, press=.12, part=.2, fall=1., time=t2, lag=0., spark=1.)
    act.put(B.M, B.T, B.F, B.K, B.Z, cam, 'alison', (0, 0, 0), p, key=(.30, -.52, -.80), kp=.95, fill=(-.8, .35, .35), fp=.16, amb=.05, light=-1, rim=((-.7, .35, -.5), .8, 14))
    whole(B.M, B.T, B.F, B.K, b6 + act.SKIN, b6 + act.TRIM)
    img = burin.engrave(B.M, B.T, B.F, B.K, R6, N6, O6, 6.5 * ss * H / 1080, .10, LIN); img[B.M < 0] = LIN[0]; return burin.down(img, ss)
P6.on = 2
# ------------------------------------------------------------------ P2. Seen from the top of the ladder: she goes down it, face to us, between its two rails; far down at her belt the lamp
import hand as HN
RX, RY, RUNG, TOPR, RT = .225, -.215, .35, .045, .0085                                       # the rails, the plane they stand in, from rung to rung, the rung she holds, half its thickness
R2, N2, O2 = PP.ramps({m: [int(v) for v in RAMP[m, :NR[m]]] for m in range(14)}, own=[m for m in range(14) if OWN[m]]); R2 = np.vstack([mem(R2)[:128], R6[b6:b6 + 16]]); N2 = np.r_[N2[:128], N6[b6:b6 + 16]]; O2 = np.r_[O2[:128], O6[b6:b6 + 16]]                            # 128 on: her real head
R2[ROCK, :5] = [0, 0, 0, 1, 8]; R2[WOOD, :5] = [0, 0, 8, 9, 9]
for _m, _r in {PP.JACKET: [0, 0, 1, 1, 8], PP.TROUSER: [0, 0, 1, 1, 8], PP.BOOT: [0, 0, 1, 8, 9], PP.TRIM: [0, 1, 8, 9, 9], PP.SKIN: [0, 1, 8, 9, 9]}.items(): R2[32 + _m, :5] = _r; N2[32 + _m] = 5; O2[32 + _m] = 0
HO_ = PP.PO + PP.N                                                                          # her two hands (saga/hand.py's) lie in P behind her body
@njit(fastmath=True)
def scene2(x, y, z, P):
    a = math.atan2(x, y - .25); r = math.hypot(x, y - .25); q = .92 - r; m = ROCK; d = q * .8
    if q < .35: d = (q + .12 * vn(a * 3 + 4, z * 3) + .05 * vn(a * 9, z * 9) + .015 * vn(a * 27, z * 27) - .10) * .7
    d = max(d, -.28 - y)                                                                     # no wall where we are
    q = math.hypot(abs(x) - RX, y - RY) - .0145; k = math.floor((z - TOPR) / RUNG + .5); k = min(k, 0.); q = min(q, max(math.hypot(y - RY, z - TOPR - RUNG * k) - RT, abs(x) - RX))
    if q < d: d = q; m = WOOD
    for i in range(2):
        o = HO_ + HN.N * i; q, k = HN.hand(x, y, z, P[o:o + HN.N])
        if q * .92 < d: d = q * .92; m = NAIL if k == 1 else HOLE if k == 3 else BONE
    q, mm = PP.people(x, y, z, P)
    if q < d: d = q; m = mm
    q = cap(x - P[2], y - P[3], z - P[4], 0., 0., -.022, 0., 0., .022, .028, .028)
    if q < d: d = q; m = LAMP
    return d, m
@njit(fastmath=True)
def phase2(x, y, z, nx, ny, nz, m, P):
    if m >= 32: return PP.people_phase(x, y, z, m, P)
    if m == BONE or m == NAIL: o = HO_ if x < 0 else HO_ + HN.N; return HN.hand_phase(x, y, z, nx, ny, nz, 0, P[o:o + HN.N])
    if m == WOOD: return (x if abs(x) < RX - .015 else z) * 190.
    return z * 24. + .5 * math.sin(math.atan2(x, y - .25) * 7)
def belt(img, B, cam, lamp, w, h, ss, H):
    """the lamp at her belt. Its light does not go out when her arm comes before it: then it stands round the arm. And it has a cap, a bar, and a bow that goes over her belt (measured: 6 cm beside it)"""
    at = lambda *d: on_screen(cam, lamp + np.array(d, float), w, h); px = lambda q: (int(q[0] * 16), int(q[1] * 16)); a, b = at(0, 0, -.022), at(0, 0, .022); k = cam.mm / 36. * w / a[2]; full = np.zeros((h, w), np.uint8); cv2.line(full, px(a), px(b), 255, max(1, round(.056 * k)), cv2.LINE_AA, 4)
    seen = B.M == LAMP; front = (B.Z < a[2] - .05) & ~seen; was = img.copy(); glow(img, np.maximum(full / 255., seen), 14, ss, H, 1.1, ((6, .8), (24, .6), (90, .5))); img[front] = was[front] + (img[front] - was[front]) * .16
    free = ~front; bar = np.zeros((h, w), np.uint8); bow = np.zeros((h, w), np.uint8); up = np.array([px(at(*(2 * u * (1 - u) * np.array([.022, .012, .110]) + (1 - u) ** 2 * np.array([0., 0., .030]) + u * u * np.array([.093, .038, -.030])))) for u in np.linspace(0, 1, 16)], np.int32); cv2.polylines(bow, [up], False, 255, max(2, round(.0050 * k)), cv2.LINE_AA, 4)
    cv2.line(bar, px(at(-.030, 0, .026)), px(at(.030, 0, .026)), 255, max(2, round(.016 * k)), cv2.LINE_AA, 4); cv2.line(bar, px(at(-.030, 0, -.028)), px(at(.030, 0, -.028)), 255, max(2, round(.010 * k)), cv2.LINE_AA, 4); cv2.line(bar, px(at(0, 0, -.03)), px(at(0, 0, .03)), 255, max(2, round(.0055 * k)), cv2.LINE_AA, 4)
    body = (B.M >= 32) & (B.M < 64)                                                          # the bow: lit against the dark, dark against her lit hip
    for m, reg, on in ((bow, 14, ~body), (bow, 0, body), (bar, 0, True)): c = (m / 255. * (free & on))[..., None].astype(np.float32); img[:] = img * (1 - c) + LIN[reg] * c
def P2(t, W, H, ss=2):
    t2 = two(t); w, h = W * ss, H * ss; dn = keys(t2, (0, .075), (.36, .07), (.56, .045), (.84, -.03), (.95, -.045)); eye = np.array([.055, -.62, .54]); a = math.radians(-54.3); cam = aim(eye, eye + (-.055, math.cos(a), math.sin(a)), 23.5, roll=-5.); go = sm(.38, .60, t2)
    stp = sm(.10, .36, t2); hr = [None, None]; H2 = []
    for i, s in ((0, -1), (1, 1)):                                                             # her right hand is on the picture's left; it goes first
        g = go if i == 0 else 0.; c = np.array([s * .125, RY + .10 * math.sin(math.pi * g), TOPR - RUNG * g]); kw = HN.on_bar(c, (-s, 0, 0), (0, -.85, -.52), r=RT, right=i == 0, y=.078); H2.append(HN.pose(**kw, fore=(s * .45, .55, -.75), forelen=.05)); hr[i] = tuple(np.asarray(kw['at']) + (s * .010, .018, -.028))
    kw = dict(A=PP.frame(fwd=(0, -1, 0), up=(0, 0, 1)), pelvis=(0, 6, 0), chest=(0, -2, 0), handr_w=hr[0], handl_w=hr[1], elbr=(.9, -.5, -.7), elbl=(-.9, -.5, -.7), kneer=(.45, 1, 0), kneel=(-.45, 1, 0), head_on=0.)
    q = PP.pose('alison', at=(0, 0, 0), hips=(0, -.02, -.10), **kw); ze = q['H'][2]; z0 = dn - ze; foot = lambda k: TOPR - RUNG * k + .012 - z0; p = PP.pose('alison', at=(.0, -(q['H'][1] - .058), z0), hips=(0, -.02, -.10), footr=(.085, .30, foot(4 + stp), 4, -4), footl=(-.085, .30, foot(4), 4, -4), **kw)
    P = np.concatenate([PP.pack([p], room=(0., 0., 0.)), *H2]); o = PP.PO; P[o + PP.oHR:o + PP.oHR + 3] = P[o + PP.oHL:o + PP.oHL + 3] = (0, 0, -90.); lamp = p['pelvis'] + np.array([-.205, -.075, .075]); P[2:5] = lamp
    L = [light(1, eye + np.array([-.50, .05, .20]), 1.75, -1, .85), light(1, lamp, 2.6, 14, .55, skip=LAMP)]; B = trace(scene2, phase2, cam, W, H, P, L, ss, far=7., amb=.03)
    sml = keys(t2, (0, .10), (.10, .10), (.26, .85), (.95, .80)); f = act.pose(gaze=tuple(eye), pitch=mix(9., 13., sm(.3, .8, t2)), roll=mix(5., 11., sm(.08, .34, t2)), yaw=mix(6., -2., sm(.1, .4, t2)), lid=1.02, browout=(2.4, 2.8), browin=1.2, corner=sml, cheek=.45 * sml, part=1.0 * sml, fall=1., time=t2, spark=1.); keep = dict(act.SLOT)
    try: act.SLOT['alison'] = 128; act.put(B.M, B.T, B.F, B.K, B.Z, cam, 'alison', tuple(p['H'] + (0, -.058, 0)), f, key=(-.50, -.62, .60), kp=.92, fill=(.25, -.30, -.95), fp=.30, amb=.07, light=-1, rim=((.75, .25, -.45), .75, 14), coat=False)
    finally: act.SLOT.update(keep)
    img = burin.engrave(B.M, B.T, B.F, B.K, R2, N2, O2, 6.5 * ss * H / 1080, .10, LIN); img[B.M < 0] = LIN[0]; belt(img, B, cam, lamp, w, h, ss, H); return burin.down(img, ss)
P2.on = 2
