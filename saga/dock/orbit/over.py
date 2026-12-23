"""S0 and D0: the freighter over the wreck. Every solid thing is the last film's: the ship (saga/alison/ship/vessel.py), the wreck (saga/shift/derelict/wreck.py), the tunnel (saga/shift/tunnel/bore.py). Metres; the wreck's own axes: x right, y away, z up, the lamp stands at (0, 0, 0).
Where the ship is follows from where she must be on the page of S0's last frame (`berth`): so the two places can be moved about on the page and stay one space."""
import crimson, old; old.use('shift/tunnel', 'shift/derelict', 'shift/yard', 'shift/common', 'alison/ship', 'alison/common')
import math, functools
import numpy as np, cv2, burin
from burin import Cam, light, LIN
from ease import sm, mix, two, keys
from clock import cue, LEN
import bore as B, wreck as WR, vessel as V
from props import stance
TAU = 2 * math.pi
B.PALETTE['dusk'] = B._pal([[0, 1, 2, 2, 3, 8]] * 3, [[0, 1, 1, 2, 3, 3]] * 3, [.3, .8, 1.4])      # the violet tunnel by a white engine's light: no orange in it
def unit(v): v = np.array(v, float); return v / np.linalg.norm(v)
class Eye:
    """a camera by its axes: rows right, away, up"""
    def __init__(s, eye, A, mm): s.eye = np.array(eye, float); s.r, s.f, s.u = (np.array(v, float) for v in A); s.mm = mm
    def row(s): return np.concatenate([s.eye, s.f, s.r, s.u, [s.mm / 36.]])
def place(cam, px, py, d): k = 1920 * cam.mm / 36; return cam.eye + (cam.f + cam.r * (px - 960) / k + cam.u * (540 - py) / k) * d
PANE, TAIL = np.array([70.4, 5.6, 0.]), np.array([-80., 0., 0.])                              # on the ship: the middle of the bridge's window, and of her bell
def berth(cam, pane, deep, tail, lean=0., side=1):
    """-> (her middle, her axes): she has her window at `pane` of the page, `deep` metres off, and her bell at `tail`. lean: degrees the window is turned away from us about her own length; side 1: the half sun to the right of her, -1 to the left"""
    p = place(cam, *pane, deep); q = place(cam, *tail, 1.) - cam.eye; e = p - cam.eye; L = PANE[0] - TAIL[0]; a, b, c = q @ q, -2 * q @ e, e @ e - L * L; s = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a); X = unit(p - cam.eye - q * s); n = unit(-e + X * (e @ X)); w = math.radians(lean); n = n * math.cos(w) + np.cross(X, n) * math.sin(w)
    Y = n * side; Z = np.cross(X, Y); A = np.array([X, Y, Z]); return p - np.array([PANE[0], PANE[1] * side, 0.]) @ A, A
# ------------------------------------------------------------------ who stands in the lit window, for a camera that goes away from it and above it
from numba import njit, prange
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
# ------------------------------------------------------------------ S0: these people are in that ship; somebody is alone on the thing under it
MM = 17; END = WR.View(6., -14., -10., MM, (0, .6, 1.4), 1370 / 1920, 885 / 1080, 104.)
SHIP_AT, SHIP = berth(END, (1370, 172), 25., (1130, 655), 0., -1); BELL = SHIP_AT + np.array([-93., 0, 0]) @ SHIP; GO = -SHIP[0]; GLASS = SHIP_AT + np.array([PANE[0], -PANE[1], 0.]) @ SHIP
def on_page(cam, p): v = np.array(p) - cam.eye; k = 1920 * cam.mm / 36; d = v @ cam.f; return 960 + k * (v @ cam.r) / d, 540 - k * (v @ cam.u) / d
_a, _b = on_page(END, GLASS), on_page(END, BELL); LEAN = math.degrees(math.atan2(-(_b[0] - _a[0]), _b[1] - _a[1]))
TUBE_R = 420.; _g = unit(GO + END.r * -.02 + END.u * .06); _x = unit(np.cross(_g, (0, 0, 1.))); TUBE = np.array([_x, _g, np.cross(_x, _g)])                                       # the tunnel runs the way her engine burns
def S0_cam(t):
    """close before the bridge, a little above their eyes, for a second; then up over her and away, looking down along her, until the wreck is in the picture. At rest from 3.0 s. The angle goes first and the distance follows, or the turn would be a jerk"""
    X, Y, Z = SHIP; out = -Y; v = SHIP @ (END.eye - GLASS); r1, a1 = math.hypot(v[0], v[1]), math.atan2(v[0], -v[1]); a = mix(math.radians(15.), a1, even((t + .5) / 2.5)); r = 8.3 * (r1 / 8.3) ** even((t - .1) / 2.9); k = even((t + .1) / 2.4)
    e = GLASS + (out * math.cos(a) + X * math.sin(a)) * r + Z * mix(.5, v[2], k); return Eye(e, held(e, GLASS, (mix(960., 1370., k), mix(345., 172., k)), BELL, mix(0., LEAN, k)), MM)
def even(u): u = min(max(u, 0.), 1.); return u ** 3 * (10 - 15 * u + 6 * u * u)          # starts and ends without a jerk
def held(e, a, at, b, lean):
    """the axes of a camera at e that has the point a at that place of the page, and b straight below it but for `lean` degrees (to the left +)"""
    k = 1920 * MM / 36; w = unit(np.array(a) - e); c = unit([(at[0] - 960) / k, 1., (540 - at[1]) / k]); v = np.array(b) - e; q = unit(np.cross(w, (.3, .2, .93))); W3 = np.array([w, q, np.cross(w, q)]); q = unit(np.cross(c, (0, 0, 1.))); C3 = np.array([c, q, np.cross(c, q)]); best = None
    def axes_(s): co, si = math.cos(s), math.sin(s); return (np.array([C3[0], C3[1] * co + C3[2] * si, C3[2] * co - C3[1] * si]).T @ W3)              # what the world is in the camera: rows right, away, up
    def off(s): A = axes_(s); p = A @ v; x, y = 960 + k * p[0] / p[1], 540 - k * p[2] / p[1]; return (math.degrees(math.atan2(-(x - at[0]), y - at[1])) - lean + 180.) % 360. - 180. if p[1] > 0 else (math.degrees(math.atan2(x - at[0], -(y - at[1]))) - lean + 180.) % 360. - 180.
    S_ = np.linspace(0, TAU, 73); O_ = [off(s) for s in S_]; i = min((i for i in range(72) if O_[i] * O_[i + 1] <= 0 and abs(O_[i] - O_[i + 1]) < 90.), key=lambda i: abs(O_[i])); lo, hi = S_[i], S_[i + 1]
    for _ in range(40):
        m = (lo + hi) / 2
        if off(lo) * off(m) <= 0: hi = m
        else: lo = m
    return axes_((lo + hi) / 2)
def lamp_of(P): c, s = math.cos(P[3]), math.sin(P[3]); return P[:3] + np.array([P[47] * c - P[48] * s, P[47] * s + P[48] * c, P[49]])
def glare(img, Z, cam, at, far, r, k=1., pitch=7.):
    """the engine's light down the tunnel: circles ruled round it, white in the middle, then bone, then gone. far: only on what is farther off than that; r: how wide it is, a share of the page"""
    h, w = Z.shape; v = np.array(at, float) - cam.eye; d = v @ cam.f
    if d <= 0 or k <= 0: return
    f = w * cam.mm / 36; x, y = w / 2 + f * (v @ cam.r) / d, h / 2 - f * (v @ cam.u) / d; m = int(r * w) + 2; x0, x1, y0, y1 = max(int(x) - m, 0), min(int(x) + m, w), max(int(y) - m, 0), min(int(y) + m, h)
    if x1 <= x0 or y1 <= y0: return
    jj, ii = np.mgrid[y0:y1, x0:x1]; dx, dy = ii + .5 - x, jj + .5 - y; e = np.hypot(dx, dy) / w; th = np.arctan2(dy, dx); q = np.clip(1 - e / r, 0, 1); q = q * (1 + .16 * np.sin(th * 7. + 1.) * np.clip(e / r * 3., 0, 1)); s = e * 1920 / pitch; g = np.abs(s - np.floor(s) - .5); px = 1920 / pitch / w; on = Z[y0:y1, x0:x1] > far; I = img[y0:y1, x0:x1]
    for reg, a, b in ((3, .02, .9), (8, .24, 1.), (9, .46, 1.1), (10, .66, 1.3)):
        c = np.clip((q * k - a) / (b - a) * 1.5, 0., 1.); c = np.where(c >= .97, 1., np.clip((c * .5 - g) / px + .5, 0, 1) * (c > .02)) * on; I[:] = I * (1 - c[..., None]) + LIN[reg] * c[..., None]
@functools.lru_cache(4)
def sheet(D, W, gain=.62, tone=(.12, .44)):
    """the wreck, from about D metres off (saga/alison/ship/film.derelict, with the light where S0 has it)"""
    px = D * 36 / 35 / W; th = max(WR.THICK, 1.35 * px); m = WR.corner(tone=.2, reach=80., rim=.85, thick=th, under=((.05, 0.), (.16, .02)), line=1.1 * px, table={(0, 'A'): (*tone, (0, 6., 0), (0, 70., 0))}, dark=(1., (WR.CORNER, 0, 0), (WR.CORNER - .11 * D, 0, 0))); WR.fan(m, th, D, corner=1., gain=gain); return m.arrays()
def tunnel(cam, w, h, power, bright=.30, at=40., **k):
    T = Eye(TUBE @ (cam.eye - SHIP_AT) / TUBE_R, [TUBE @ cam.r, TUBE @ cam.f, TUBE @ cam.u], cam.mm); q = dict(d=.30, at=at, gain=.09, cap=.56, lean=.3, bend=.1, slip=.8, black=None, glow=0., haze=.13, fill=.35, side=1.1, turn=.9, rate=0., ahead=17., back=2., bright=bright); q.update(k)
    return B.view(T, B.state('dusk', **q), w // 2, h // 2, lights=[B.lamp(TUBE @ (BELL + GO * 90. - SHIP_AT) / TUBE_R, half=180, power=power, reach=.34, reg=8, wrap=1.)] if power > 0 else [])
def S0(t, W, H):
    cam = S0_cam(t); lp = np.array([0, .6, 1.4]); s = 5.4; c = cue('lamp_below'); on = sm(c - .06, c + .08, t); up = 1 - sm(c - .12, c + .12, t); L = WR.lantern(lp, on, s ** .93, 1.15, front=(.10, -.50, -.16), fill=.36, up=(-.50, .22, .45), leaves=.9)
    L.append(WR.lamp(BELL + GO * 40., .9, 150., cls=10, only=2)); P = stance(at=(-.02, .55, -2.1 * up), yaw=150., lamp=1, hr=(.36, .34, 1.40), er=(.9, -.5, -.6), hl=(-.27, .05, .84), look=(-14., -8.)); f = 1. + .04 * math.sin(t * 19.) + .03 * math.sin(t * 31.)
    def after(img, Z, w, h):
        p = tunnel(cam, w, h, .5, at=40. - .22 * t); q = Z > 1e8; img[q] = p.img[q]; Z2 = np.where(q, 1e9, Z)
        glare(img, Z2, cam, BELL + GO * 60., 400., .20 * f, 1.)
        V.ship(img, Z, cam, SHIP_AT, SHIP, 1., burn=.30, glow=.6, lights=[light(0, SHIP @ unit(-END.f * .5 - END.r * .75 + END.u * .5), .46, -1), light(1, (-125, 0, 0), 2.6, 10, 46.)], amb=.09, folk=1, bat=0., far=1500.); k = even((t + .3) / 2.4); pane(img, Z, cam, SHIP_AT, SHIP, mix(1.12, 1.22, k), mix(1.16, 1.55, k), 0., mix(1.02, .92, k), (mix(.23, .46, k), mix(.18, .42, k), mix(1.24, 1.30, k)))
        C = cam.row()
        for reg, wd, kk, n in ((8, .50, 1.6, 26), (9, .40, 2.1, 20), (10, .28, 2.8, 12)): V.jet(img, Z, C, BELL - GO * 26., GO, wd, kk, n, LIN, reg, 26., 200. * f)
        WR.point(img, Z, cam, lamp_of(P), 5.6, 2., 9.6, 2.1, k=on, hide=12.)
    return WR.press(sheet(110., W), cam, W, H, things=[WR.thing(WR.MINIK, (0, 0, 0), None, P)], lights=L, far=1., edge=1., after=after)
# ------------------------------------------------------------------ D0: the lamp goes into a fold
D0_WAY = np.array([(-3.6, .1), (-1.4, .45), (.55, .95), (1.56, 2.15), (2.12, 2.95), (3.06, 4.05), (4.6, 6.5), (6.8, 9.85), (8.3, 12.15)])          # in the middle of the passage: it is 1.25 m wide
def along(way, s):
    d = np.diff(way, axis=0); l = np.hypot(*d.T); c = np.concatenate([[0], np.cumsum(l)]); s = min(max(s, 0.), c[-1] - 1e-6); i = int(np.searchsorted(c, s, side='right')) - 1; return way[i] + d[i] * (s - c[i]) / l[i], d[i] / l[i], c
def D0_walk(t, pace=2.15, stride=.74):
    """they walk along the wall and in between its leaves. pace: metres a second"""
    f = two(t); c = along(D0_WAY, 0)[2]; s0 = c[3] - pace * cue('goes_into_fold'); T = stride / pace; feet = [None, None]; n = math.floor(f / T)
    def foot(i): s = s0 + i * stride; p, d, _ = along(D0_WAY, s); side = np.array([-d[1], d[0]]) * (.10 if i % 2 == 0 else -.10); return np.array([*(p + side), 0.])
    for i in range(n - 1, n + 2):                                                              # foot i swings from (i - 2) to i during [i T - T, i T]
        u = sm(0., 1., (f - (i - 1) * T) / T); a, b = foot(i - 2), foot(i)
        if u > 0: feet[i % 2] = a + (b - a) * u + np.array([0, 0, .13 * math.sin(math.pi * u)])
    h = (feet[0][:2] + feet[1][:2]) / 2; _, d, _ = along(D0_WAY, s0 + pace * f + .25); d = unit(d + along(D0_WAY, s0 + pace * f - .3)[1] * .6); yaw = math.degrees(math.atan2(-d[0], d[1])); a = math.radians(yaw); co, si = math.cos(a), math.sin(a); L = lambda p: ((p[0] - h[0]) * co + (p[1] - h[1]) * si, -(p[0] - h[0]) * si + (p[1] - h[1]) * co); up = sm(.9, 1.6, f)
    return stance(at=(h[0], h[1], 0.), yaw=yaw, footl=L(feet[0]), footr=L(feet[1]), rise_l=feet[0][2], rise_r=feet[1][2], hips=.05, lean=9., look=(0., mix(4., 14., up)), hr=(mix(.34, .12, sm(1.5, 1.95, f)), .46, mix(1.20, 1.46, up)), er=(.9, -.5, -.6), hl=(-.27, .05 + .10 * math.sin(f / T * math.pi), .84), lamp=1)
def D0(t, W, H):
    cam = Cam((-1.6 + .12 * t, -17.5, 1.9), (.55 + .12 * t, 2., 4.75), 28); h, w = H * 2, W * 2; img = np.zeros((h, w, 3), np.float32); img[:] = LIN[0]; Z = np.full((h, w), 1e9, np.float32); P = D0_walk(t); lp = lamp_of(P); c = cue('goes_into_fold'); inn = sm(c - .1, c + .5, t); climb = sm(c + .10, c + .72, t); high = sm(c + .05, c + .35, t) * (1 - sm(c + .62, c + 1.0, t)); out = mix(1., .60, sm(c + .45, c + 1.0, t))
    L = [light(1, tuple(lp), 2.3 * out, 15, mix(2.0, 2.7, inn), near=mix(.34, .17, inn)), light(1, tuple(lp + (-.35, -.75, .15)), .55 * (1 - inn), -1, 1.6, near=.1), light(1, tuple(lp + (-.02, .55, .2 + 2.9 * climb)), 2.0 * high, 15, 2.7, near=.04), light(1, (-34., -30., 26.), 1.35, -1, 34.)]
    V.solid(2, img, Z, cam, np.array([*P, 1.]), L, (-90, -30, -.1), (90, 30, 90), amb=.05, far=140., halo=3.)
    WR.point(img, Z, cam, lp, 0., 2, 6., 1.3, k=1 - inn, hide=.4)
    at, A = berth(cam, (560, 74), 150., (2300, -30), -24., 1); g = unit(cam.f + cam.r * .45 + cam.u * .30); x = unit(np.cross(g, (0, 0, 1.))); G = np.array([x, g, np.cross(x, g)])
    p = B.view(Eye(G @ (cam.eye - at) / TUBE_R + (0, 0, -.35), [G @ cam.r, G @ cam.f, G @ cam.u], cam.mm), B.state('dusk', d=.30, at=40. - .1 * t, gain=.09, cap=.56, lean=.3, bend=.1, slip=.8, black=None, glow=0., haze=.13, fill=.30, side=1.1, turn=.9, rate=0., ahead=17., back=2., bright=.20), w // 2, h // 2); q = Z > 1e8; img[q] = p.img[q]
    keep = V.R[V.FIN].copy(); V.R[V.FIN, :7] = (0, 1, 2, 2, 3, 3, 3)                              # her engine has stopped: the half sun is cold, and the lamp is the one warm thing here
    try: V.ship(img, Z, cam, at, A, 1., burn=0., glow=0., lights=[light(0, A @ unit(cam.u * .8 - cam.f * .5 - cam.r * .3), .34, -1)], amb=.07, folk=0, bat=0., far=900., halo=4.)
    finally: V.R[V.FIN] = keep
    return burin.down(img, 2)
