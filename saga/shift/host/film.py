"""M4, M5, P2: the three of them; what stands behind them; and him again, alone.   Look: uv run python saga/shift/render.py strip M4"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / 'mind'))
from hkit import *
import pastor as PA, army as AR, child as CH, scientist as SC
from clock import cue, SUN
from tools import *
import functools
def SS(W): return 2
# ------------------------------------------------------------------ the frame of M4 and P2: straight on, the film shifted, so that what is upright stays upright
D, EYEZ, PXM, TOP = 6.5, 1.22, 590 / 1920, 2.575                                                          # how far off, how high the camera is, how wide one metre is on him (widths of the frame), what height is at the top edge
class View:
    """a camera with its film moved, for whoever wants cam.row(), cam.eye, cam.mm"""
    def __init__(s, C): s.C = C; s.eye = C[:3]; s.f, s.r, s.u = C[3:6], C[6:9], C[9:12]; s.mm = C[12] * 36
    def row(s): return s.C
def icon(d=D, z=EYEZ, pxm=PXM, top=TOP): cam = Cam((0, -d, z), (0, 0, z), pxm * d * 36); return View(shift(cam, 0, -((top - 9 / 32 / pxm) - z) * pxm))
RAISE = .17                                                                                              # he stands a little higher than they do; nobody sees on what
KEY = [light(0, (-.62, -.86, .72), .95, -1), light(0, (.90, .22, .25), .42, -1)]
HERL = [light(0, (-.80, -.50, .62), .98, -1), light(0, (.95, .10, .30), .34, -1)]                         # on her from further round, so that the coat has folds
J_, F_, SR_, SL_ = SC.CL + SC.JACKET, SC.CL + SC.FRONT, SC.CL + SC.SLEEVER, SC.CL + SC.SLEEVEL
HERS = {0: {q: [0, 0, 14, 14, 14, 14] for q in (J_, F_, SR_, SL_)}}
BLACK = {**PA.MEMORY, PA.GLOVE: [0, 0, 0, 0, 1, 8]}
def sky(W, H, ss, a=1, b=0):
    h, w = H * ss, W * ss; img = np.zeros((h, w, 3), np.float32); img[:] = LIN[a]; return img, np.full((h, w), 1e9, np.float32)
KIDY = -.80
def her_hands():
    """on the child's shoulders, from behind: the palms on top, the fingers over the front"""
    sh = HD.shape((8, 1, -5, -13), ((30, 30, 16), (34, 32, 16), (34, 32, 17), (32, 30, 18)), (40, 26, 24, 10, 14)); o = []
    for sg in (-1, 1):
        out = PA._unit((sg * .30, -.42, 1.)); f = PA._v((-sg * .10, -1., -.62)); f = PA._unit(f - out * (f @ out)); o.append(HD.pose(at=np.array([sg * .138, KIDY - .030, .992]) - f * .060 + out * .018, f=f, n=-out, shape=sh, right=sg < 0, fore=(sg * .30, .80, .22), scale=1.02))
    return o
GLOVE = dict(out=(-.22, -.80, .55), along=(-.30, -.5, -1.), shape=HD.shape((20, 6, -8, -23), ((14, 18, 10), (15, 20, 10), (15, 20, 11), (15, 20, 12)), (47, 14, 18, 8, 10)))      # his, on her, from beside her neck: the thumb on the pale facing, four fingers apart on the orange
HIM = dict(at=(0, -.06, RAISE), look=(0, -5, 0), open=1.5)                                                # where he stands in M4 and in P2, to the millimetre
ONHER = dict(right=(-.166, -.584, 1.455), elbowr=(-.9, .6, .2), onto=GLOVE)                              # where his hand is in M4
STAFF4 = dict(at=(.80, -.10), top=2.25, grip=1.28)
@functools.lru_cache(2)
def icon_still(W, H, ss):
    """M4 without the child: nobody else in it moves"""
    cam = icon(); img, Z = sky(W, H, ss); PA.sun(img, Z, SUN[:2], SUN[2])
    over(img, Z, PA.layer(cam, W, H, PA.pose(**HIM, **ONHER, staff=STAFF4), ss=ss, amb=.10, ramps=BLACK))
    kw = dict(pose='CHILD', at=(0, -.42, 0), yaw=180, open=.62, smile=.3, look=(0, -3, 0), ss=ss, hands=(None, None), ramps=HERS, arml=(.012, .0, .025), armr=(-.012, .0, .025))
    S, B = SC.person(cam, W, H, lights=HERL, amb=.12, **kw), SC.person(cam, W, H, lights=KEY, **kw); k = (S.M >= 0) & (S.M < SC.CL); S.img[k] = B.img[k]; over(img, Z, S)          # her coat is lit from the side, for its folds, and her face from the front, for her eyes
    return img, Z, hands(cam, W, H, her_hands(), KEY, ss=ss, ramps={**SKIN5, 0: [0, 0, 14, 14, 14, 14]})
def M4(t, W, H):
    t = two(t); ss = SS(W); cam = icon(); img, Z, G = icon_still(W, H, ss); img, Z = img.copy(), Z.copy(); u = W * ss / 1920; a = cue('child_looks'); up = sm(a + .02, a + .25, t); eyes = sm(a - .04, a + .06, t)
    K = CH.pose(at=(0, KIDY, 0), look=(0, -15 + 16 * up, 0), open=.40 + .55 * eyes, gaze=(0, -.9 + 1.05 * eyes)); over(img, Z, CH.layer(cam, W, H, K, KEY, ss=ss)); over(img, Z, G)
    contour(img, Z, 2.6 * u, .035); return burin.down(img, ss)
M4.on = 2
NEAR = {**AR.NIGHT, AR.COAT: [0, 0, 1, 1, 2, 8]}
@functools.lru_cache(2)
def behind_him(W, H, ss): return AR.ranks(icon(), W, H, AR.grid(sx=.98, sy=1.75, y0=2.0, gap=1, n=14, rows=60), [light(1, (0, 1.1, 2.0), 1.0, -1, 2.0, near=99)], ss=ss, far=90.)
def staff_lift(t):
    """up until the head of the cross is out of the picture, then down, hard, once: at the cue the foot meets the ground and the cross is where it is in M4; the wood jumps a finger's width"""
    return {-10: .15, -8: .235, -6: .262, -4: .255, -2: .135, 0: 0., 2: .014}.get(round((t - cue('staff')) * 24), 0.)
def P2(t, W, H):
    """M4 again without her and without the child. His right arm hangs: held out as in M4, over nobody, it looks like a bow"""
    t = two(t); ss = SS(W); cam = icon(); u = W * ss / 1920; k = round((t - cue('staff')) * 24); on = 1. if k >= 0 else 0.; hit = {0: 1., 2: .45}.get(k, 0.); n = round(.01 * H) if k == 0 else 0
    def back(dy=0): i, z = sky(W, H, ss, 2); PA.sun(i, z, (SUN[0], SUN[1] + dy / H), SUN[2], long=1.52 * (1 + .10 * hit), short=.79 * (1 + .16 * hit)); return i, z
    img, Z = back(); img[int((TOP - EYEZ) * PXM * W * ss):] = LIN[0]; R = behind_him(W, H, ss); over(img, Z, R.cut(NEAR, R.tone([1.], .05, on), 6.5))          # under the horizon it is dark ground
    P = PA.pose(**{**HIM, 'look': (0, -5 - 3 * hit, 0), 'open': 1.5 if k < 0 else 2.2 if k == 0 else 1.9}, staff=dict(STAFF4, lift=staff_lift(t))); over(img, Z, PA.layer(cam, W, H, P, ss=ss, ramps=BLACK, amb=.10))
    contour(img, Z, 2.6 * u, .05); o = burin.down(img, ss)
    return np.concatenate([burin.down(back(n)[0], ss)[:n], o[:-n]]) if n else o                             # the blow: for one drawing the whole picture is a hundredth of its height lower
P2.on = 2
# ------------------------------------------------------------------ M5: the same axis, from much further back and a little above
M5MM, BACK, UPZ, HORIZON = 42.5, 31., 4.4, .445                                                           # lens, how far off they stand, how high the camera is, where the horizon is (share of H)
COLS, ROWS, GAP, LANE, LOW = 1.25, 3.0, 2.25, 2.42, .20                                                  # columns and ranks so far apart; the first column stands GAP columns from the middle; half the width of the empty lane; how steeply the light falls (the sun is low: long shadows)
FIRST = -9.                                                                                              # where the first rank stands: they stand among them, not in front of them
MELT = (60., 180.)                                                                                       # from here on the dark between the lamps fills up, and from there on they are one light: a helmet is under 4 px (of 1080 lines) and would only sparkle
def far_view(W, H): cam = Cam((0, -BACK, UPZ), (0, 0, UPZ), M5MM); return View(shift(cam, 0, (.5 - HORIZON) * H / W))
@njit(parallel=True, fastmath=True)
def _ground(T, F, M, sh, W, H, f, hc, yh, back, cols, gap, lane, low, y0, on, m0, m1, fk):
    """level ground, lit from behind: a white lane, stripes of light between the columns, and the shadows of everybody coming towards us"""
    for j in prange(H):
        q = j + .5 - yh
        if q <= 0: continue
        dep = f * hc / q; y = dep - back; dh = f * max(hc - 1.6, .1) / q; me = clamp((dh - m0) / (m1 - m0), 0., 1.)
        for i in range(W):
            x = (i + .5 - W / 2) * dep / f; a = abs(x); px = dep / f; v = clamp((lane - a) / (px * 2) + .5, 0., 1.) * (.46 + .54 * clamp((dep - 13) / 29., 0., 1.))
            if a > lane and y < y0:                                                                     # in front of the first rank: light between one shadow and the next
                k = max(math.floor(a / cols - gap + .5), 0.); u = abs(a - (k + gap) * cols); z = (y0 - y) * low; hw = .30 - .05 * clamp((z - .3) / 1.1, 0., 1.) if z < 1.45 else .12
                v = (clamp((u - hw) / (px * 2) + .5, 0., 1.) * .40 if z < 1.80 else .40) * on               # and not before we know that somebody is there to throw it
            elif a > lane: v = .5 * me * on
            if y < 0:                                                                                   # and theirs
                z = -y * low; sx, sy = W / 2 + f * x / back, yh + f * (hc - z) / back; ii, jj = int(sx), int(sy)
                if 0 <= ii < W and 0 <= jj < H and sh[jj, ii] > 0: v = 0.
            M[j, i] = 0; T[j, i] = min(v, .9999); F[j, i] = q * fk                                       # level lines, all of one weight
ALLO = {0: {SC.CL + q: [14, 14] for q in (SC.FRONT, SC.JACKET, SC.SLEEVER, SC.SLEEVEL, SC.COLLAR)} | {SC.CL + 20 + q: [14, 14] for q in (SC.FRONT, SC.SLEEVER, SC.SLEEVEL)} | {SC.CL + 10 + q: [14, 14] for q in range(9)} | {q: [14, 14] for q in (SC.SHIRTM, SC.HANDRM, SC.HANDLM)}}      # so small, the coat is one block of orange
TINY = {**CH.RAMPS, CH.CAPM: [0, 1, 1, 8], CH.BANDM: [1, 1, 8, 8], CH.SMOCK: [1, 8, 8, 8], CH.PLATE: [9, 10, 10], CH.HOSE: [1, 8]}      # and the child is a child: a dark cap, a pale face, a grey smock with a line of ink round it all. All in one pale grey it was a beard
@functools.lru_cache(2)
def host(W, H, ss):
    """everything in M5 that does not move, and nothing in it moves: worked out once"""
    cam = far_view(W, H); G = AR.grid(sx=COLS, sy=ROWS, y0=FIRST, gap=GAP, n=70, rows=170); R = AR.ranks(cam, W, H, G, [], ss=ss, far=MELT[1] * 1.12)
    a = np.zeros((H * ss, W * ss, 3), np.float32); Z = np.full((H * ss, W * ss), 1e9, np.float32); u = W * ss / 1920
    P = PA.pose(scale=1.06, right=(-.19, -.46, 1.60), staff=dict(at=(.68, -.10), top=2.55, grip=1.35), open=2.); over(a, Z, PA.layer(cam, W, H, P, ss=ss, amb=.10)); S = SC.person(cam, W, H, pose='CHILD', at=(0, -.42, 0), yaw=180, lights=KEY, ss=ss, ramps=ALLO); over(a, Z, S)
    over(a, Z, CH.layer(cam, W, H, CH.pose(at=(0, -.86, 0), look=(0, 4, 0), open=.95), KEY, ss=ss, ramps=TINY)); contour(a, Z, 1.5 * u, .15); return R, a, Z
def M5(t, W, H):
    ss = SS(W); w, h = W * ss, H * ss; on = 1. if t >= cue('host_lamps') - .01 else 0.; R, a, Za = host(W, H, ss); img, Z = sky(W, H, ss); PA.sun(img, Z, SUN[:2], SUN[2], n=72); yh = HORIZON * h
    M = np.full((h, w), -1, np.int16); T, F = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32); _ground(T, F, M, (Za < 1e8).astype(np.uint8), w, h, M5MM / 36 * w, UPZ, yh, BACK, COLS, GAP, LANE, LOW, FIRST, on, *MELT, 16.0001 / (6.5 * ss * H / 1080))
    g = burin.engrave(M, T, F, np.full(M.shape, -1, np.int8), np.array([[0, 1, 8, 9, 10]]), np.array([5]), np.ones(1, np.int64), 6.5 * ss * H / 1080, .08, LIN); img[M == 0] = g[M == 0]
    T = R.tone(None, .05 * on, on); me = np.clip((R.Z - MELT[0]) / (MELT[1] - MELT[0]), 0, 1); hm = R.M == AR.HELM; T = np.where(hm, T * (1 - me) + .4 * on * me, T * np.where(R.M == AR.GLASS, 1., 1 + 1.6 * (1 - np.clip((R.Z - 24) / 14, 0, 1)))).astype(np.float32)          # far off the helmets sink into the grey they make; close to, the lamp shows shoulders and hands
    L = R.cut(AR.MEMORY, T, 6.5); L.Z = np.where((R.Z > MELT[1]) | (~hm & (R.Z > MELT[0])), 1e9, R.Z); over(img, Z, L); k = Za < Z; img[k] = a[k]; return burin.down(img, ss)
M5.on = 1                                                                                                # nothing moves; on ones only so that the lamps come on in the very frame of their cue
