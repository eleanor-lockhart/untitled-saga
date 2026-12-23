"""The mind: what they remember of their mother. M1 M3 one frame, seen first bare and then through our own two lenses; M2 a glove on a shoulder; M6 her eyes, and what covers them; P4 who is working the light.
   film.py bake   hangs the clothes and works out the cloth of M2"""
import sys, math, pathlib
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / 'common'), str(HERE)]; sys.path.append(str(HERE.parent / 'host'))
import numpy as np, cv2
from numba import njit, prange
import scientist as SC, burin, hand as HN, pastor, hkit, stamp
from burin import Cam, light, LIN, ln, clamp
from clock import cue, SUN
from tools import *
def unit(v): v = np.asarray(v, float); return v / np.linalg.norm(v)
def ground(W, H, ss=2): return np.zeros((H * ss, W * ss, 3), np.float32) + LIN[0], np.full((H * ss, W * ss), 1e9, np.float32)
def at_page(cam, x, y, d): return cam.eye + d * (cam.f + (cam.r * x + cam.u * y) * 36 / cam.mm)                       # the point that is seen at (x, y), in widths of the frame from its middle, y up, d metres in front of the camera
@njit(parallel=True, fastmath=True, cache=True)
def disc(img, x, y, r, c0, c1, c2):
    """a plain round thing: x, y, r in samples"""
    H, W = img.shape[:2]
    for j in prange(H):
        for i in range(W):
            a = clamp(r - math.hypot(i + .5 - x, j + .5 - y) + .5, 0., 1.)
            if a > 0: img[j, i, 0] = img[j, i, 0] * (1 - a) + c0 * a; img[j, i, 1] = img[j, i, 1] * (1 - a) + c1 * a; img[j, i, 2] = img[j, i, 2] * (1 - a) + c2 * a
# ------------------------------------------------------------------ M1 and M3: a child's own eyes, looking up at her
LENS_A, LENS_R = .172, .262                                                             # our own two lenses when they are on: half the way between their middles, and their radius, in widths of the frame
@njit(parallel=True, fastmath=True, cache=True)
def goggles(img, Z, zb, cx, cy, s, on, lin):
    """our own mask from the inside: black, two round windows in it. cx, cy: its middle, widths of the frame; s: its size (1 when it is on); on: 0 a thing held in front of us .. 1 all there is. zb: how far off it is; what is nearer is left alone"""
    H, W = Z.shape; px = 1. / (W * s)
    for j in prange(H):
        for i in range(W):
            if Z[j, i] < zb: continue
            X, Y = ((i + .5) / W - .5 - cx) / s, ((H / 2 - j - .5) / W - cy) / s; ax = abs(X); u, v = ax - LENS_A, Y; r = math.hypot(u, v); d = r - LENS_R - .046                                      # two thick rings
            e = max(ax - LENS_A, abs(Y - .010) - .135); d = min(d, e); e = math.hypot(max(ax - .50, 0.), max(abs(Y) - .035, 0.)) - .020; e = max(e, .30 - ax); d = min(d, e)                         # what joins them, and the strap
            d -= on * .60; a = clamp(.5 - d / px, 0., 1.)
            if a <= 0: continue
            w = clamp(.5 - (r - LENS_R) / px, 0., 1.); a *= 1 - w
            for c in range(3): img[j, i, c] = img[j, i, c] * (1 - a) + lin[0, c] * a
            if w <= 0 and r > LENS_R:                                                    # the wall of each round hole, lit from above and behind: a line that swells
                q = math.atan2(-v, u); k = max(math.sin(q + .35), 0.); t = .0105 * k ** .7; b = clamp(.5 + (t - abs(r - LENS_R - .013)) / px, 0., 1.) * (k > .02); 
                for c in range(3): img[j, i, c] = img[j, i, c] * (1 - b) + lin[9, c] * b
                b = clamp(.5 + (.0022 - abs(r - LENS_R - .036)) / px, 0., 1.)
                for c in range(3): img[j, i, c] = img[j, i, c] * (1 - b) + lin[8, c] * b
            if on < .5:                                                                  # while it is a thing in front of us it has an edge
                b = clamp(.5 + (.0030 - abs(d + .006)) / px, 0., 1.)
                for c in range(3): img[j, i, c] = img[j, i, c] * (1 - b) + lin[8, c] * b
            if a > .5: Z[j, i] = zb
CHILD_EYE = np.array([0, .80, 1.03]); HER = np.array([0, .397, 1.549])
def eyecam(d=0.): c = Cam(CHILD_EYE, HER + (0, .036, .045), 26); return c if d == 0 else Cam(CHILD_EYE, HER + (0, .036, .045) + c.u * d * 36 / 26 * .66, 26)          # her face sits under the middle: over her head there is room in the lamp, and M3 needs it. d: our head pushed back, so that the picture goes down by so much, widths
SUN_R = .195
def her_face(cam, W, H, push=0., kind=1., hands=(), tilt=0., mask=None, behind=None, ss=2):
    """the one frame of M1 and M3. kind: 0 her face when she is busy with something .. 1 when she looks at us. hands: poses. mask: (cx, cy, s, on, how far off). behind(img, Z): what is between her and the lamp"""
    img, Z = ground(W, H, ss); disc(img, .5 * W * ss, SUN[1] * H * ss + push * W * ss, SUN_R * W * ss, *[float(q) for q in LIN[10]])
    if behind is not None: behind(img, Z)
    up = [light(0, (-.5, -.55, .65), .75, -1), light(0, (.5, -.55, .65), .75, -1), light(0, (.35, .70, -.40), .5, -1), light(0, (-.35, .70, -.40), .5, -1)]
    img, Z = SC.over(img, Z, SC.person(cam, W, H, pose='LEAN', look=(0, 6 * kind, tilt), lights=up, open=mix(1.05, 1.48, kind), smile=mix(.35, .9, kind), brow=mix(.5, .75, kind), gaze=(0, .28 * kind), eyes=1.1, hands=(None, None), ss=ss))
    for k, hp in enumerate(hands): img, Z = SC.over(img, Z, SC.hand_layer(cam, W, H, hp, [light(0, unit(cam.u * .8 - cam.f * .55 + cam.r * (.3 if k else -.3)), .9, -1)], amb=.2, ss=ss))
    if mask is not None: cx, cy, s, on, off = mask; goggles(img, Z, off, cx, cy, s, on, LIN)
    return img, Z
def holding(cam, k, cx, cy, s, g, off=0., al=6.):
    """her hand k (0 her right, screen left) on the outer edge of one ring of the mask: thumb on our side of it, fingers fanned behind. off: how far it has let go, widths"""
    sg = -1 if k == 0 else 1; a = math.radians(al); x = sg * (LENS_A + (LENS_R + .050) * math.cos(a)) * s + cx + sg * off; y = -(LENS_R + .050) * math.sin(a) * s + cy - .3 * off
    return HN.pose(**HN.on_sheet(at_page(cam, x, y, g), -cam.f, -sg * cam.r * .90 + cam.u * .42, right=k == 0, shape=HN.PINCH), forelen=.16)
def M1(t, W, H, ss=2):
    t2 = two(t); c = cue('mask_on'); u = keys(t2, (0, 0.), (.12, 0.), (c - .10, .80), (c - .02, 1.05), (c + .07, 1.), (2., 1.)); v = min(u, 1.); s = mix(.40, 1., u); g = mix(.30, .115, v); cy = mix(-.19, 0., v); on = sm(c - .06, c - .02, t2); hit = .012 if abs(t2 - c + 1 / 60) < .03 else 0.; push = hit + .008 * math.exp(-((t2 - c - .02) / .05) ** 2); cam = eyecam(push)          # hit: the two frames in which it seats
    off = keys(t2, (0, 0.), (c - .10, 0.), (c - .02, -.050), (c + .07, -.048), (c + .15, -.030), (c + .24, .030), (c + .32, .110), (c + .5, .30)); hp = [holding(cam, k, 0, cy, s, mix(g, .165, on), off) for k in (0, 1)]
    img, _ = her_face(cam, W, H, push, sm(c - .12, c + .07, t2), hp, mix(1, 9, sm(.1, c + .3, t2)), (0, cy - hit, s, on, g if on < .5 else 0.), ss=ss); return burin.down(img, ss)
M1.on = 2
def behind_her(W, H, xp, yp, d, below=9., open=1., nod=0., turn=0., ss=2):
    """the Pastor, bent over her from behind: his eyes at (xp, yp), widths from the middle of the frame, y up, d metres off, seen from so many degrees below. The camera is carried into his own axes, so that he bends as one piece"""
    P = pastor.pose(yaw=180, look=(turn, nod, 0), open=open, bust=True, right=False, left=False); F = 24 / 36; e = math.radians(below); a = e - math.atan(yp / F); E0 = np.array(pastor.EYES); eye = E0 - d * np.array([0, math.cos(e), math.sin(e)])
    L = pastor.layer(hkit.shift(Cam(eye, eye + np.array([0, math.cos(a), math.sin(a)]), 24), x=xp), W, H, P, lights=[light(0, unit((-.55, .80, .30)), .9, 10), light(0, unit((.55, .80, .30)), .9, 10)], ss=ss)
    i = np.arange(W * ss)[None] / (W * ss); out = (L.M == pastor.COAT) & (np.abs(i - .5 - xp) > .045); L.M[out] = -1; L.Z[out] = 1e9; return L                              # his shoulders would look out from behind her head like an ear
def M3(t, W, H, ss=2):
    t2 = two(t); c = cue('red_eyes'); cam = eyecam(); off = keys(t2, (0, -.045), (.08, -.030), (.17, .010), (.25, .080), (.34, .17), (.5, .3)); up = keys(t2, (0, -.05), (.10, -.01), (c - .12, .104), (c + .1, .112), (2., .122))
    him = lambda img, Z: SC.over(img, Z, behind_her(W, H, .0, up, 2.15, open=keys(t2, (c - .06, 0.), (c, .7), (c + .08, 1.0), (c + .19, 1.05), (c + .36, 2.1)), ss=ss))          # the slits: a line; and then, late, wide
    img, _ = her_face(cam, W, H, 0., 1., [holding(cam, k, 0, 0, 1., .165, off) for k in (0, 1)], 9, (0, 0, 1., 1., 0.), him, ss); return burin.down(img, ss)
M3.on = 2
# ------------------------------------------------------------------ M2: a glove on a shoulder. The cloth and the arm are in stamp.py
STAMP = Cam((.03, -.98, .16), (.03, -.02, .018), 57)
def M2(t, W, H, ss=2):
    img, Z = ground(W, H, ss); disc(img, .47 * W * ss, .15 * H * ss, .32 * W * ss, *[float(q) for q in LIN[10]])
    for L in stamp.draw(STAMP, W, H, int(t * 12 + 1e-6), [light(0, unit((-.34, -.52, .78)), .92, -1)], ss=ss): img, Z = SC.over(img, Z, L)
    return burin.down(img, ss)
M2.on = 2
# ------------------------------------------------------------------ M6: her eyes, and what covers them
def M6(t, W, H, ss=2):
    t2 = two(t); c = cue('suns'); cam = Cam((0, .385, .021), (0, 0, .021), 60); u = keys(t2, (0, -2.6), (c - .24, -2.0), (c - .07, -1.05), (c + .02, -.18), (c + .10, .0), (1., .05))
    L = SC.close(cam, W, H, pose='CHILD', look=(0, 20, 0), open=1.1, smile=.8, brow=.45, lights=[light(0, (.35, .8, .5), .20, -1), light(0, (-.7, .5, .2), .12, -1)], amb=.08, eyes=4.3, hands=(None, None), ss=ss); px = .010
    for n, (j, i, a, b, *_) in enumerate(SC.glass(L)):
        r = .84 if n < 2 else .86; x, y = (a - u) / r, (b - .0) / r; w = np.clip((1 - np.hypot(x, y)) / px + .5, 0, 1)
        for k, reg in ((w, 10), (w * pastor.small(x, y, px), 0), (w * pastor.slits(x, y, px), 13)): k = k[:, None].astype(np.float32); L.img[j, i] = L.img[j, i] * (1 - k) + LIN[reg] * k
    return SC.show(L)
M6.on = 2
# ------------------------------------------------------------------ P4: who is working the light
GRAB = .062; LC, LR, LYAW = np.array([-.395, -.26, 1.50]), .40, 44.                                   # the middle of the great light, the radius of its glass, how far it is turned to her
@njit(fastmath=True)
def lamp(x, y, z, P):
    """glass 0, iron 1, handles 2, bolts 3, the drum behind 4"""
    X, Y, Z = x - P[0], y - P[1], z - P[2]; u = X * P[3] + Y * P[4]; w = X * P[4] - Y * P[3]; v = Z; r = math.hypot(u, v); R = P[5]; a = math.atan2(v, u) - P[6]                 # u across, v up, w out of the glass
    d = max(r - R, abs(w) - .004); m = 0; q = math.hypot(max(abs(r - R - .030) - .026, 0.), max(abs(w - .012) - .030, 0.)) - .006
    if q < d: d = q; m = 1
    q = math.hypot(r - R - .004, w - .046) - .010
    if q < d: d = q; m = 1
    k = a / (2 * math.pi) * 20; k = (k - math.floor(k + .5)) * 2 * math.pi / 20; bu, bv = r * math.cos(k) - R - .034, r * math.sin(k); q = max(math.hypot(bu, bv) - .012, abs(w - .046) - .012) * .9
    if q < d: d = q; m = 3
    k = a / (2 * math.pi) * 5; k = (k - math.floor(k + .5)) * 2 * math.pi / 5; bu, bv = r * math.cos(k) - R - .055, abs(r * math.sin(k)); q = min(math.hypot(math.hypot(bu - GRAB, w - .016), max(bv - .085, 0.)) - .0135, math.hypot(math.hypot(bv - .085, w - .016), max(bu - GRAB, -bu, 0.)) - .0125)
    if q < d: d = q; m = 2
    q = max(r - R - .02 - .10 * clamp(-w / .3, 0., 1.) * 0, max(w, -w - .34)) - .004
    if q < d: d = q; m = 4
    return d, m
@njit(fastmath=True)
def lamp_phase(x, y, z, nx, ny, nz, m, P):
    X, Y, Z = x - P[0], y - P[1], z - P[2]; u = X * P[3] + Y * P[4]; w = X * P[4] - Y * P[3]; r = math.hypot(u, Z); a = math.atan2(Z, u) - P[6]
    if m == 2: return r * 220
    if m == 4: return a * 40
    return a * 60
IRON = {0: [10, 10], 1: [0, 0, 1, 8, 9, 10], 2: [0, 0, 1, 8, 9, 10], 3: [0, 1, 8, 9, 10], 4: [0, 0, 1, 1, 8]}
P4CAM = Cam((.0, -1.80, 1.565), (.0, 0, 1.560), 63); HERE4 = np.array([.455, .06, 0]); SOFT4 = (SC.CL + SC.SCARF, SC.CL + 10 + SC.SCARF, SC.CL + SC.COLLAR, SC.CL + 10 + SC.COLLAR)
def far_violet(W, H, ss, x0=.44, low=.86):
    """the far background of a vision: a violet glow lying along the ground, ruled"""
    h, w = H * ss, W * ss; j, i = np.mgrid[:h, :w].astype(np.float32); x, y = i / w, j / h; T = np.clip(1.05 * np.exp(-((y - low) / .36) ** 2) * np.clip((x - x0) / .16, 0, 1), 0, .97); r = np.zeros((1, 8), np.int64); r[0, :4] = 0, 1, 2, 3
    return burin.engrave(np.zeros((h, w), np.int64), T.astype(np.float32), j * 1080 / h / 6.5, np.full((h, w), -1, np.int8), r, np.array([4]), np.ones(1, np.int64), 6.5 * h / 1080, .08, LIN)
@njit(parallel=True, fastmath=True, cache=True)
def _facing(Z, jump, wide):
    """1 at every edge that looks to the left with nothing before it, falling to 0 so many samples in"""
    H, W = Z.shape; T = np.zeros((H, W), np.float32)
    for j in prange(H):
        d = 1e9
        for i in range(W):
            if Z[j, i] > 1e8: d = 1e9; continue
            q = Z[j, i - 1] - Z[j, i] if i > 0 else 0.
            if q > jump: d = 0.
            elif q < -jump: d = 1e9
            else: d += 1.
            T[j, i] = clamp(1.25 - d / wide, 0., 1.)
    return T
def lit_edge(L, wide, jump=.018, F=None):
    """one clean white edge along everything of hers that faces the lamp"""
    h, w = L.Z.shape; Z = L.Z.astype(np.float64); T = _facing(Z, jump, wide * w); T = np.where(np.isin(L.M, SOFT4), _facing(Z, .12, wide * w) * (np.arange(w)[None] < .80 * w), T);                   # her own head shades the collar behind it
    T = cv2.blur(T, (1, 2 * int(.0016 * w) + 1)); m = np.where((L.M >= 0) & (T > 0), 0, -1).astype(np.int64); j = np.mgrid[:h, :w][0].astype(np.float32); r = np.zeros((1, 8), np.int64); r[0, 1] = 10
    a = burin.engrave(m, T.astype(np.float32), j * 1080 / h / 6.5, np.full((h, w), -1, np.int8), r, np.array([2]), np.ones(1, np.int64), 6.5 * h / 1080, .08, LIN)[..., :1] / LIN[10][0]; a = np.clip((a - LIN[0][0] / LIN[10][0]) / (1 - LIN[0][0] / LIN[10][0]), 0, 1) * (m >= 0)[..., None]; L.img = L.img * (1 - a) + LIN[10] * a; return L
FLAT4 = {SC.CL + SC.SCARF: [8, 8], SC.CL + SC.COLLAR: [1, 9, 9, 9], SC.CL + 10 + SC.SCARF: [8, 8], SC.CL + 10 + SC.COLLAR: [0, 0, 1], SC.PLATE: [8, 9, 10, 10, 10, 10], **{SC.CL + k: [0, 0, 14, 14, 14, 14] for k in (SC.SLEEVEL, SC.SLEEVER, SC.FRONT, SC.JACKET)}}
def one_shape(L, mats, reg, r=.011):
    """cloth that lies in many folds, as one flat shape: its gaps and notches closed, wherever nothing of her head is in front"""
    h, w = L.M.shape; m = np.isin(L.M, mats).astype(np.uint8); k = int(r * w) | 1; c = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))); add = (c > 0) & (m == 0) & ((L.M < 0) | (L.M >= SC.CL)); L.img[add] = LIN[reg]; L.Z[add & (L.M < 0)] = float(np.median(L.Z[m > 0])); L.M[add] = mats[0]; return L
def P4(t, W, H, ss=2):
    import her_lamp; return her_lamp.P4(t, W, H, ss)                                          # the searchlight has a file of its own
def P4_porthole(t, W, H, ss=2):
    t2 = two(t); c = cue('her_handle'); u = keys(t2, (0, 0.), (c - .14, .06), (c + .06, .52), (c + .22, .84), (c + .40, 1.), (1.4, 1.05)); yaw, a = 38 + 20 * u, math.radians(-4 - 9 * u); cam = P4CAM; _, Z = ground(W, H, ss); img = far_violet(W, H, ss)
    th = math.radians(yaw); P = np.array([*LC, math.cos(th), math.sin(th), LR, a]); across = np.array([math.cos(th), math.sin(th), 0]); out = np.array([math.sin(th), -math.cos(th), 0]); up = np.array([0, 0, 1.])                              # she swings it by the handle: its white narrows
    S = hkit.see(lamp, lamp_phase, W, H, cam, P, [light(0, (.3, -.5, .8), .5, 10), light(0, (.9, -.1, .2), .35, 10)], ss=ss, far=6., aos=.03); T = S.tone(None, .12); L = S.cut(IRON, T); L.img[L.M == 0] = LIN[10]; img, Z = SC.over(img, Z, L)
    rad, tan = across * math.cos(a) + up * math.sin(a), up * math.cos(a) - across * math.sin(a); q = LC + rad * (LR + .055 + GRAB) + out * .016; hp = HN.pose(**HN.on_bar(q, tan, unit((-.55, .80, 0)), r=.0135, right=False), fore=(.25, -1., .10), forelen=.03); d = hp[0:3] - HERE4
    rest = np.array(SC.POSES['WORK']['wl']); mine = np.array([-d[1], d[0], d[2]]); lights = [light(0, (-.62, -.70, .42), .95, -1), light(0, (-.95, -.10, .15), .35, -1)]
    L = SC.person(cam, W, H, pose='WORK', at=HERE4, yaw=90., look=(26, 0, 0), open=.7, smile=.25, brow=.5, lights=lights, amb=.12, hands=(None, None), arml=tuple(mine - rest), ramps={0: FLAT4}, ss=ss)
    one_shape(L, [SC.CL + SC.SCARF, SC.CL + 10 + SC.SCARF], 8)
    for j, i, a_, b_, *_ in SC.glass(L)[1:2]: k = (np.clip((.74 - np.hypot(a_ + .06, b_)) / .02 + .5, 0, 1))[:, None].astype(np.float32); L.img[j, i] = LIN[0] * (1 - k) + LIN[10] * k          # the light, in her lens
    img, Z = SC.over(img, Z, lit_edge(L, .0085)); img, Z = SC.over(img, Z, lit_edge(SC.hand_layer(cam, W, H, hp, [light(0, (-.5, -.75, .45), .95, -1)], amb=.2, ss=ss), .0035, .01)); sh = L.joint('shoulderl')
    g = HN.pose(at=sh + (.052, -.092, .090), f=(-.46, -.02, -.88), n=(0, .97, -.20), shape=HN.shape((14, 3, -8, -19), ((14, 18, 12), (17, 20, 12), (17, 20, 12), (15, 20, 14)), (54, 14, 30, 8, 10)), right=False, scale=1.14, thick=1.22, fore=(0, -1, 0), forelen=.06, bare=(0, 0, 0, 0, 0))
    img, Z = SC.over(img, Z, stamp.his_arm(cam, W, H, stamp.armvec(g, (.60, .20, .77)), ss, edge=.0032)); return burin.down(img, ss)
P4.on = 2
if __name__ == '__main__':
    if sys.argv[1:2] == ['bake']: [SC.dressed(p) for p in SC.POSES]; print(stamp.work_out())
