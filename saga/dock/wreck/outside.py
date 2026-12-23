"""S0 and D0: the wreck from outside, close under the Aurora, and the one who is alone on it. Metres; x right, y away, z up; the leaf they stand on is z = 0 and they stand at (0, 0, 0).
The ship (saga/alison/ship/vessel.py) and the tunnel (saga/shift/tunnel/bore.py) are the last films'; how she hangs there, her window and the light of her engine are copied from the first draft (saga/dock/orbit/over.py).
The wreck is the fan it always was: leaves that all run down to one corner, a pale one and a dark one in turn. Here one sees where they end. They are drawn on the last page of S0 (`tip`: a place on it, and how far off) and then stay where they are."""
import crimson, old; old.use('shift/tunnel', 'alison/ship', 'alison/common')
import math, functools
import numpy as np, cv2, burin
from numba import njit, prange
from burin import Cam, light, LIN
from tools import sm, mix, two, keys
from clock import cue
import bore as B, vessel as V, inside as I, cast, nearby as N, hand as HN, lift
TAU = 2 * math.pi; MM = 17
B.PALETTE['dusk'] = B._pal([[0, 1, 2, 2, 3, 8]] * 3, [[0, 1, 1, 2, 3, 3]] * 3, [.3, .8, 1.4])      # the violet tunnel by a white engine's light: no orange in it
def unit(v): v = np.array(v, float); return v / np.linalg.norm(v)
class Eye:
    """a camera by its axes: rows right, away, up"""
    def __init__(s, eye, A, mm): s.eye = np.array(eye, float); s.r, s.f, s.u = (np.array(v, float) for v in A); s.mm = mm
    def row(s): return np.concatenate([s.eye, s.f, s.r, s.u, [s.mm / 36.]])
def view(yaw, pitch, roll, mm, p, px, py, dist):
    """a camera by where it looks (degrees) and by one point it has at a place of the page (1920 by 1080), so many metres off"""
    a, b, c = (math.radians(v) for v in (yaw, pitch, roll)); f = np.array([math.sin(a) * math.cos(b), math.cos(a) * math.cos(b), math.sin(b)]); r = np.array([math.cos(a), -math.sin(a), 0.]); u = np.cross(r, f); r, u = r * math.cos(c) + u * math.sin(c), u * math.cos(c) - r * math.sin(c)
    k = 1920 * mm / 36; return Eye(np.array(p, float) - dist * (f + r * (px - 960) / k + u * (540 - py) / k), (r, f, u), mm)
def place(cam, px, py, d): k = 1920 * cam.mm / 36; return cam.eye + (cam.f + cam.r * (px - 960) / k + cam.u * (540 - py) / k) * d
def ground(cam, px, py): e = place(cam, px, py, 1.) - cam.eye; return cam.eye - e * cam.eye[2] / e[2]
# ------------------------------------------------------------------ the wreck
END = view(0., 13., -3., MM, (0, 0, .9), 1046, 828, 6.7)                                   # the last camera of S0: from here all of this is drawn
O = ground(END, 868, 925) + (0, 0, -.02); OP = (868, 925)                                  # the corner that every leaf runs down to
RAYS = [(74, 330, 22.), (83, 270, 40.), (101, 700, 30.), (106, 455, 54.), (124, 985, 32.), (129, 650, 58.), (146, 1090, 34.), (151, 760, 52.), (166, 1240, 26.), (170, 880, 32.), (178, 1300, 22.)]      # where each crease ends: which way it goes on the page (degrees), how long it is there, how far off its end is. Long ones stand out, short ones stand in
TIPS = [(OP[0] + r * math.cos(math.radians(a)), OP[1] - r * math.sin(math.radians(a)), d) for a, r, d in RAYS]
FLOOR = [(1716, 872), (1330, 1012), (1180, 976), (610, 1064), (420, 1022), (-420, 1190)]      # the level leaf ends in a point, to the right, over nothing
TORN = {3: ((.27, .0), (.34, .085), (.44, .015), (.55, .10), (.60, .02)), 5: ((.40, .0), (.52, .11), (.58, .01)), 1: ((.42, .0), (.50, .07), (.58, .0))}      # where the free edge of a leaf is torn: how far along it, how deep in (shares of its length)
def torn(a, b, k):
    e = b - a; n = np.cross(np.cross(e, O - a), e); n *= np.linalg.norm(e) / np.linalg.norm(n); return [a + e * u + n * w for u, w in TORN.get(k, ())]
@functools.lru_cache(2)
def fan(floor=.42, notch=976):
    """floor: how much of the light the level leaf takes (D0 has a weaker lamp, because there it stands before leaves that it lights). notch: how far down the page of S0 the notch in its near edge is (in D0 it would just show at the foot of the picture)"""
    S = I.Sheet(rule=.045); T = [place(END, *t) for t in TIPS]
    for k in range(len(T) - 1): S.leaf(f'f{k}', [O, T[k], *torn(T[k], T[k + 1], k), T[k + 1]], mat=I.BONE, amb=.13, **(dict(angle=8.) if k == 0 else dict(of=f'f{k - 1}')))
    G = [ground(END, x, notch if x == 1180 else y) for x, y in FLOOR]; back = ground(END, -300, 905); S.leaf('floor', [O, G[0], *G[1:], back], ruled=(1., .12, 0.), mat=I.FLOOR, gain=floor, amb=.04, edge=[1.] * (len(G)) + [0., 0.])
    a, b, c = DOOR; S.leaf('door', [a, b, c], ruled=(.24, .1, 1.), mat=I.BONE, amb=.11, gain=.26); e, f = BEHIND; S.leaf('behind', [b + (a - b) * .06, c + (a - c) * .03, f, e], ruled=(-.12, .3, 1.), mat=I.BONE, amb=.10, edge=[0., 0., 1., 0.]); S.E.append((c, f, 1.)); return S
DOOR = [np.array(q, float) for q in ((-1.52, 1.76, 0.), (-.30, 2.34, 0.), (-.62, 2.20, 5.0))]      # the fold they go into: a leaf that stands beside the corner and whose left edge is free. Foot left, foot right, its point
BEHIND = [np.array(q, float) for q in ((-1.50, 5.4, 0.), (-1.62, 5.9, 8.6))]                    # and the higher one that goes back from its right edge: what is seen of it over the first takes their light
RA, NRA, OWA = I.R.copy(), I.NR.copy(), I.OWN.copy(); RA[I.BONE, :6] = (0, 1, 8, 9, 10, 10); NRA[I.BONE] = 6
def press(S, cam, W, H, L, amb=.0, men=(), shade=None):
    """my own press, but a leaf takes the lamp's colours only where the lamp is the strongest light on it"""
    arr = S.arrays(); img, Z, A = I.press(arr, cam, W, H, lights=L, men=men, ghost=True, amb=amb, raw=True, shade=shade, floor_=.10); M, T, F, G, K, _, Q = A; M = np.where((M >= 14) & (K == 15), I.WALL, np.where(M >= 14, I.BONE, M)); return I.engrave(M, T, F, G, K, RA, NRA, OWA, 6.5 * H / 1080 * 2, .08, LIN), Z, arr, Q
COLD = lambda p, power: I.lamp(tuple(p), power, 1e6, cls=10, only=2)
# ------------------------------------------------------------------ the ship over it (copied from orbit/over.py)
PANE, TAIL = np.array([70.4, 5.6, 0.]), np.array([-80., 0., 0.])                              # on the ship: the middle of the bridge's window, and of her bell
def berth(cam, pane, deep, tail, lean=0., side=1):
    """-> (her middle, her axes): she has her window at `pane` of the page, `deep` metres off, and her bell at `tail`"""
    p = place(cam, *pane, deep); q = place(cam, *tail, 1.) - cam.eye; e = p - cam.eye; L = PANE[0] - TAIL[0]; a, b, c = q @ q, -2 * q @ e, e @ e - L * L; s = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a); X = unit(p - cam.eye - q * s); n = unit(-e + X * (e @ X)); w = math.radians(lean); n = n * math.cos(w) + np.cross(X, n) * math.sin(w)
    Y = n * side; Z = np.cross(X, Y); A = np.array([X, Y, Z]); return p - np.array([PANE[0], PANE[1] * side, 0.]) @ A, A
@njit(parallel=True, fastmath=True, cache=True)
def _pane(img, Z, C, sc, x0, y0, x1, y1, k, kv, bat, lin, in_, heads):
    """the bridge's window again, without its middle bar. k, kv: how much larger the three are than life, across and up: seen from above they would be squat. in_: how near the outer two stand to the middle; heads: how high each has the middle of the head, metres (the girl, the broad one, the captain)"""
    H, W = Z.shape
    for j in prange(y0, y1):
        for i in range(x0, x1):
            if Z[j, i] > 1e8: continue
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; q = Z[j, i] / sc / math.sqrt(dx * dx + dy * dy + dz * dz); x, y, z = C[0] + dx * q, C[1] + dy * q, C[2] + dz * q
            if abs(x - 70.4) > 1.9 or abs(z) > 3.6 or abs(y) < 3.5: continue
            g = V.ngon(y, z, 8, 0.)
            if g < 5.55 or g > 6.05 or (g > 5.84 and abs(abs(z) - 1.2) < .162): continue
            if g > 5.84:                                                                                                    # on the bar: go on to the glass behind it
                a = math.floor(math.atan2(z, y) / (math.pi / 4) + .5) * (math.pi / 4); d = (g - 5.75) / max(-(dy * math.cos(a) + dz * math.sin(a)), .05); x += dx * d; y += dy * d; z += dz * d
                if abs(x - 70.4) > 1.9 or abs(z) > 3.6: continue
            u = (-z if y > 0 else z) * .92; v = (x - 70.1) * .92; n = 0 if u > 1.1 else (1 if u > -1.1 else 2); o = (2.05, .15, -1.75)[n]; p = V.people((u - o * in_) / k + o, (v - heads[n]) / kv + (.05, 0., .98)[n], bat) if v > -1.2 else 1; e = (v - heads[0]) / kv + .05; p = 1 if n == 0 and p == 0 and abs((u - o * in_) / k) < .105 and -.80 < e < -.10 else p; c = 15 if p == 0 else (0 if p == 1 else (13 if p == 2 else 12))
            for h in range(3): img[j, i, h] = lin[c, h]
def pane(img, Z, cam, at, A, k=1., kv=1., bat=0., in_=1., heads=(.05, 0., .98)):
    H, W = Z.shape; C = V.seen(cam, at, A, 1.); r = V.window(C, W, H, (68.3, -6.3, -3.8), (72.5, 6.3, 3.8))
    if r: _pane(img, Z, C, 1., *r, k, kv, bat, LIN, in_, np.array(heads, float))
SHIP_AT, SHIP = berth(END, (1390, 168), 25., (1160, 590), 0., -1); BELL = SHIP_AT + np.array([-93., 0, 0]) @ SHIP; GO = -SHIP[0]; GLASS = SHIP_AT + np.array([PANE[0], -PANE[1], 0.]) @ SHIP
def on_page(cam, p): v = np.array(p) - cam.eye; k = 1920 * cam.mm / 36; d = v @ cam.f; return 960 + k * (v @ cam.r) / d, 540 - k * (v @ cam.u) / d
_a, _b = on_page(END, GLASS), on_page(END, BELL); LEAN = math.degrees(math.atan2(-(_b[0] - _a[0]), _b[1] - _a[1]))
TUBE_R = 420.; _g = unit(GO + END.r * -.02 + END.u * .06); _x = unit(np.cross(_g, (0, 0, 1.))); TUBE = np.array([_x, _g, np.cross(_x, _g)])                                       # the tunnel runs the way her engine burns
def even(u): u = min(max(u, 0.), 1.); return u ** 3 * (10 - 15 * u + 6 * u * u)          # starts and ends without a jerk
def held(e, a, at, b, lean, mm=MM):
    """the axes of a camera at e that has the point a at that place of the page, and b straight below it but for `lean` degrees (to the left +)"""
    k = 1920 * mm / 36; w = unit(np.array(a) - e); c = unit([(at[0] - 960) / k, 1., (540 - at[1]) / k]); v = np.array(b) - e; q = unit(np.cross(w, (.3, .2, .93))); W3 = np.array([w, q, np.cross(w, q)]); q = unit(np.cross(c, (0, 0, 1.))); C3 = np.array([c, q, np.cross(c, q)])
    def axes_(s): co, si = math.cos(s), math.sin(s); return (np.array([C3[0], C3[1] * co + C3[2] * si, C3[2] * co - C3[1] * si]).T @ W3)              # what the world is in the camera: rows right, away, up
    def off(s): A = axes_(s); p = A @ v; x, y = 960 + k * p[0] / p[1], 540 - k * p[2] / p[1]; return (math.degrees(math.atan2(-(x - at[0]), y - at[1])) - lean + 180.) % 360. - 180. if p[1] > 0 else (math.degrees(math.atan2(x - at[0], -(y - at[1]))) - lean + 180.) % 360. - 180.
    S_ = np.linspace(0, TAU, 73); O_ = [off(s) for s in S_]; i = min((i for i in range(72) if O_[i] * O_[i + 1] <= 0 and abs(O_[i] - O_[i + 1]) < 90.), key=lambda i: abs(O_[i])); lo, hi = S_[i], S_[i + 1]
    for _ in range(40):
        m = (lo + hi) / 2
        if off(lo) * off(m) <= 0: hi = m
        else: lo = m
    return axes_((lo + hi) / 2)
def glare(img, Z, cam, at, far, r, k=1., pitch=7.):
    """the engine's light down the tunnel: circles ruled round it, white in the middle, then bone, then gone. far: only on what is farther off than that; r: how wide it is, a share of the page"""
    h, w = Z.shape; v = np.array(at, float) - cam.eye; d = v @ cam.f
    if d <= 0 or k <= 0: return
    f = w * cam.mm / 36; x, y = w / 2 + f * (v @ cam.r) / d, h / 2 - f * (v @ cam.u) / d; m = int(r * w) + 2; x0, x1, y0, y1 = max(int(x) - m, 0), min(int(x) + m, w), max(int(y) - m, 0), min(int(y) + m, h)
    if x1 <= x0 or y1 <= y0: return
    jj, ii = np.mgrid[y0:y1, x0:x1]; dx, dy = ii + .5 - x, jj + .5 - y; e = np.hypot(dx, dy) / w; th = np.arctan2(dy, dx); q = np.clip(1 - e / r, 0, 1); q = q * (1 + .16 * np.sin(th * 7. + 1.) * np.clip(e / r * 3., 0, 1)); s = e * 1920 / pitch; g = np.abs(s - np.floor(s) - .5); px = 1920 / pitch / w; on = Z[y0:y1, x0:x1] > far; I_ = img[y0:y1, x0:x1]
    for reg, a, b in ((3, .02, .9), (8, .24, 1.), (9, .46, 1.1), (10, .66, 1.3)):
        c = np.clip((q * k - a) / (b - a) * 1.5, 0., 1.); c = np.where(c >= .97, 1., np.clip((c * .5 - g) / px + .5, 0, 1) * (c > .02)) * on; I_[:] = I_ * (1 - c[..., None]) + LIN[reg] * c[..., None]
class Berth:
    """where she hangs: her middle, her axes, the end of her bell, the tunnel round her"""
    def __init__(s, at, A): s.at, s.A = at, A; s.go = -A[0]; s.bell = at + np.array([-93., 0, 0]) @ A
HERE = Berth(SHIP_AT, SHIP); HERE.tube = TUBE
def hidden(Z, cam, b):
    """where nobody will see the tunnel, because the wreck or the ship stands before it: a little less than all of that"""
    h, w = Z.shape; k = 4; s = np.zeros((h // k, w // k, 3), np.float32); z = np.full(s.shape[:2], 1e9, np.float32); V.ship(s, z, cam, b.at, b.A, 1., lights=[light(0, (0, 0, 1.), .1, -1)], amb=.1, glow=0., far=1500., halo=0.); m = cv2.erode((z < 1e8).astype(np.uint8), np.ones((3, 3), np.uint8)); return (cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0) | (cv2.erode((Z < 1e8).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
def seen_only(hid, *a, **k):
    """bore.view, but nothing is computed where hid is true (masked.py)"""
    import masked; full = B.look; B.look = lambda *q: masked.look(*q, hid)
    try: return B.view(*a, **k)
    finally: B.look = full
def tunnel(cam, Z, power, bright=.30, at=40., b=HERE, **k):
    TUBE, SHIP_AT, BELL, GO = b.tube, b.at, b.bell, b.go; h, w = Z.shape; T = Eye(TUBE @ (cam.eye - SHIP_AT) / TUBE_R, [TUBE @ cam.r, TUBE @ cam.f, TUBE @ cam.u], cam.mm); q = dict(d=.30, at=at, gain=.09, cap=.56, lean=.3, bend=.1, slip=.8, black=None, glow=0., haze=.13, fill=.35, side=1.1, turn=.9, rate=0., ahead=17., back=2., bright=bright); q.update(k)
    return seen_only(hidden(Z, cam, b), T, B.state('dusk', **q), w // 2, h // 2, lights=[B.lamp(TUBE @ (BELL + GO * 90. - SHIP_AT) / TUBE_R, half=180, power=power, reach=.34, reg=8, wrap=1.)] if power > 0 else [])
def aurora(img, Z, cam, t, burn=.30, k=1., bright=.30, b=HERE, sun=None, folk=1):
    """the violet tunnel, the light of her engine and she herself, behind and over what is in the picture. k: how far the camera is from her window, 0 close .. 1 the last page of S0 (it only sets how large the three heads are drawn)"""
    h, w = Z.shape; SHIP_AT, SHIP, BELL, GO = b.at, b.A, b.bell, b.go; f = 1. + .04 * math.sin(t * 19.) + .03 * math.sin(t * 31.); p = tunnel(cam, Z, .5 * (burn > 0), at=40. - .22 * t, bright=bright, b=b); q = Z > 1e8; img[q] = p.img[q]; Z2 = np.where(q, 1e9, Z)
    if burn > 0: glare(img, Z2, cam, BELL + GO * 60., 400., .20 * f, 1.)
    V.ship(img, Z, cam, SHIP_AT, SHIP, 1., burn=burn, glow=.6 * (burn > 0), lights=sun or [light(0, SHIP @ unit(-END.f * .5 - END.r * .75 + END.u * .5), .46, -1), light(1, (-125, 0, 0), 2.6, 10, 46.)], amb=.09, folk=folk, bat=0., far=1500.); pane(img, Z, cam, SHIP_AT, SHIP, mix(1.12, 1.22, k), mix(1.16, 1.55, k), 0., mix(1.02, .92, k), (mix(.23, .46, k), mix(.18, .42, k), mix(1.24, 1.30, k)))
    if burn > 0:
        C = cam.row()
        for reg, wd, kk, n in ((8, .50, 1.6, 26), (9, .40, 2.1, 20), (10, .28, 2.8, 12)): V.jet(img, Z, C, BELL - GO * 26., GO, wd, kk, n, LIN, reg, 26., 200. * f)
# ------------------------------------------------------------------ the one on the wreck: the body of D3 to D6, in D1's light
def glow_of(lp, k=1.): return [I.lamp(lp, 2.3 * k, 3.4, only=2), I.lamp(lp, 1.9 * k, 1.1, only=2)]
UPARM = (-.29, -.22, .44)                                                                   # how far the hand with the lamp is from where 'HOLD' has it, when it is held up as in D6
def dressed(up=1., **kw):
    """keywords for `somebody`: how they stand. up: how high the lamp is held, 0 .. 1 (D6)"""
    return {**dict(pose='HOLD', armr=tuple(np.array(lift.LOW) * (1 - up) + np.array(UPARM) * up), hands=('wrap', 'bare'), amb=.09, ramps=far_ramps(), eyes=1.3, eyelight=1., eyehard=.8, seal=1, darn=True), **kw}, up
def lenses(L, k=1., reg=10, at=(.10, .12), r=.80):
    """the ship's white light in both their lenses: a round piece of it, k how large. It is what is seen of a mask from far off"""
    for n, (j, i, u, v, *_) in enumerate(cast.glass(L)): a = np.clip((r * k - np.hypot(u - at[0], v - at[1])) / .12 + .5, 0, 1)[:, None].astype(np.float32) * (k > 0); L.img[j, i] = L.img[j, i] * (1 - a) + LIN[reg] * a
@functools.lru_cache(1)
def far_ramps():
    """D3's registers, but the one orange sleeve is orange whoever lights it: from here it is most of what tells who this is"""
    from film import RAMPSW; R = {k: dict(v) for k, v in RAMPSW.items()}
    for q in R.values(): q[cast.CL + cast.SLEEVER] = [1, 14, 14, 14, 14, 15]
    return R
def lamp_of(cam, man, tilt=(0., 0.)):
    from film import lamp_at; return lamp_at(cam, tilt=tilt, **man[0])
def somebody(img, Z, cam, W, H, man, tilt=(0., 0.), edge=((.72, .60, .30), 1.0), lamp=1.5, bow=.6, eyes=0.):
    """they and their lamp into the picture. edge: from where the engine's light comes to them, and how strong"""
    from film import glint_on, over
    kw, up = dict(man[0]), man[1]; lp = lamp_of(cam, man, tilt); lt = [light(1, lp, lamp, 15, .80), light(0, unit(edge[0]), edge[1], -1)]; k = lift.hold(N.ring_top(lp, tilt), up); kw.update(pose=lift.pose(up, lift.body(k['at'], kw['at'], kw['yaw'])), armr=(0, 0, 0), hands=(None, 'bare'))
    M = cast.person(cam, W, H, lights=lt, **kw); lenses(M, eyes); glint_on(M, k=1 - eyes); over(img, Z, M); over(img, Z, N.hand(cam, W, H, HN.pose(**k, wrap=1., fore=M.joint('elbowr') - k['at'], forelen=.12), lt, amb=.05)); over(img, Z, N.lampbody(cam, W, H, lp, tilt=tilt, spin=24., lights=[light(0, unit(edge[0]), .8 * edge[1], -1)], bow=bow)); return lp
# ------------------------------------------------------------------ S0: these people are in that ship; somebody else is alone on the thing under it
def S0_cam(t):
    """close before the bridge, a little above their eyes, for a second; then back from her and down, until the wreck is in the picture and the one who stands on it. The angle goes first and the distance follows, or the turn would be a jerk"""
    X, Y, Z = SHIP; out = -Y; v = SHIP @ (END.eye - GLASS); r1, a1 = math.hypot(v[0], v[1]), math.atan2(v[0], -v[1]); a = mix(math.radians(15.), a1, even((t + .35) / 3.2)); r = 8.3 * (r1 / 8.3) ** even((t - .05) / 3.35); k = even((t - .05) / 3.05)
    e = GLASS + (out * math.cos(a) + X * math.sin(a)) * r + Z * mix(.5, v[2], k); q = max(t - 2.7, 0.); e = e + unit(np.array((0., 0., 1.1)) - e) * .16 * q * q / (q + .8); return Eye(e, held(e, GLASS, (mix(960., 1390., k), mix(345., 168., k)), BELL, mix(0., LEAN, k)), MM)
def S0_man(t): up = sm(2.9, 3.5, two(t)); return dressed(1., at=(0., 0., 0.), yaw=-112., look=(mix(-14., -38., up), mix(-6., 28., up), 0.), breath=.5 + .5 * math.sin(two(t) * 2.))
def S0(t, W, H, sky=True):
    cam = S0_cam(t); man = S0_man(t); lp = lamp_of(cam, man); S = fan(); face = mix(.10, .30, sm(2.0, 2.5, t)) + .70 * sm(2.75, 3.40, t); L = [*glow_of(lp, mix(.15, 1., sm(2.70, 3.30, t))), COLD(place(END, 1700, -1500, 7.), .74 * face)]      # what comes in from the left is first a line of light, a blade's edge; then grey paper; and it is white only when the camera is nearly at rest. In full light the leaves flashed while they went by: 65 % of a patch (limit 25), now 10
    img, Z, arr, _ = press(S, cam, W, H, L); somebody(img, Z, cam, W, H, man, eyes=sm(3.05, 3.35, two(t)))
    if sky: aurora(img, Z, cam, t, k=even((t + .3) / 3.4))
    I.edges(img, Z, cam, S, arr, L, k=1.2, floor=mix(1., .30, sm(2.7, 3.4, t)), wide=mix(4.6, 2.4, sm(1.9, 2.7, t)), tol=.012)      # last: a line round all of it, also where a dark leaf stands before the dark
    return burin.down(img, 2)
WARM = np.array([[.05, 14.], [.40, 15.]])
def thread(img, Z, cam, a, b, k, wide=3.2):
    """a lamp somewhere inside, seen through the crack between two leaves that runs from a to b: yellow where it is widest, orange towards its ends. k: how much of it there is"""
    if k <= 0: return
    h, w = Z.shape; b = a + (b - a) * (.30 + .40 * k); u = np.linspace(0., 1., 40); v = np.minimum(u / .16, 1.) * (1 - u) ** .8 * k; (x0, y0, _), (x1, y1, _) = (I.project(cam, p, w, h) for p in (a, b)); I._stroke(img, Z, x0, y0, float(np.linalg.norm(a - cam.eye)), x1, y1, float(np.linalg.norm(b - cam.eye)), v, wide * h / 1080, WARM, LIN, .05, 0)
# ------------------------------------------------------------------ D0: from the three heads straight down along her belly to the one on the wreck, who goes behind the first leaf
D0_B = view(-6., 7., 0., 21, (-1.9, 2.3, .95), 850, 700, 6.4)                                # where the move ends
def tilted(cam, a, eye, mm):
    """the same camera looking `a` degrees higher"""
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); return Eye(eye, (cam.r, cam.f * c + cam.u * s, cam.u * c - cam.f * s), mm)
D0_UP = 92.
def D0_cam(t): q = even((t - .10) / 1.75); return tilted(D0_B, D0_UP * (1 - q), D0_B.eye + np.array([0., .8, 1.2]) * (1 - q), mix(17., D0_B.mm, q))
@functools.lru_cache(1)
def D0_ship():
    """she hangs so that the first picture of D0 is the first picture of S0"""
    a, c = S0_cam(0.), D0_cam(0.); R0, R1 = np.array([a.r, a.f, a.u]), np.array([c.r, c.f, c.u]); b = Berth(c.eye + (R0 @ (SHIP_AT - a.eye)) @ R1, SHIP @ R0.T @ R1); b.tube = TUBE @ R0.T @ R1; return b
def D0_man(t):
    """they come along the foot of the fan, with one look back and up, and are behind the first leaf at `goes_into_fold`"""
    import gait
    t2 = two(t); c = cue('goes_into_fold'); s = 1.45 * (t2 - c); p = .10 + (t2 - c) * 1.12; back = 1 - sm(c - .62, c - .30, t2); x, y = -1.45 + s * .92, 2.62 + s * .46 + .3 * max(s, 0.)
    return dict(pose=gait.STEP[int((p % 1.) * 8) % 8], at=(x, y, 0.), yaw=-72. , look=(-62. * back, 26. * back, 0.), hands=('wrap', 'bare'), breath=.5, amb=.09, ramps=far_ramps(), open=1., eyes=1.3, eyelight=1., eyehard=.8, seal=1, darn=True), p
def D0(t, W, H, sky=True):
    from film import lamp_at, glint_on, over
    cam = D0_cam(t); kw, p = D0_man(t); c = cue('goes_into_fold'); inn = max(t - c, 0.); lp = lamp_at(cam, **kw); S = fan(.62, 1040); door_ = S.order.index('door'); out = 1 - sm(.36, .78, inn); u = sm(.0, .75, inn); lamp = lp * (1 - sm(0., .3, inn)) + np.array([-1.38, 3.35, mix(.9, 5.6, u)]) * sm(0., .3, inn)
    L = [I.lamp(lamp, mix(1.30, 2.3, sm(0., .3, inn)) * out, 3.4 + 3. * sm(0., .5, inn), only=2), I.lamp(lamp, .9 * out, 1.1, only=2), COLD(place(END, 1700, -1500, 7.), mix(.36, .14, sm(.10, .50, inn)))]
    img, Z, arr, Q = press(S, cam, W, H, L); door = Q == door_; Zf = np.where(door, Z, 1e9)
    if t < c + .5 and t > .3:
        lt = [light(1, lp, 1.7, 15, .85), light(0, unit((-.5, .5, .7)), .5, -1)]; M = cast.person(cam, W, H, lights=lt, **kw); lenses(M, sm(.3, .8, -kw['look'][0] / 62.)); A = N.lampbody(cam, W, H, lp, spin=24.)
        for X in (M, A): k = X.Z < Zf; img[k] = X.img[k]; Z[k] = .01; Zf[k] = X.Z[k]             # nothing of the fan is before them, only that one leaf; and no crease runs over them
    if sky: aurora(img, Z, cam, t, burn=0., k=0., bright=.24, b=D0_ship(), sun=[light(0, D0_ship().A @ unit(D0_B.u * .2 - D0_B.f * .6 - D0_B.r * .6), .40, -1)])
    I.edges(img, Z, cam, S, arr, L, k=1.2, floor=.16, wide=2.4, tol=.012); thread(img, Z, cam, DOOR[0] + (.004, 0., .03), DOOR[2], sm(.20, .45, inn) * mix(1., .62, sm(.6, 1.05, inn)))        # it does not go out: somebody is in there
    return burin.down(img, 2)
