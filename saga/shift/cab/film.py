"""Inside the tug: T3 and H1 (one camera), Y2, H6, C1 and K3 (another), and D3, the empty cab.    uv run python saga/shift/cab/film.py bake   compiles everything once
The person is a layer (cast.close), the set is another (cabin.stage); both are lit by the same lights through the same gate, and the gate is what goes by outside."""
import sys, os, pathlib, hashlib
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[2]
for p in (str(ROOT / 'saga'), str(HERE.parent / 'common')):
    if p not in sys.path: sys.path.insert(0, p)
if str(HERE.parent / 'window') not in sys.path: sys.path.append(str(HERE.parent / 'window'))
def _fresh():
    """numba (0.68) keeps compiled code by the CONTENT of the file it is in. It does not see that a file it calls has changed, and touching the file does not help: so what the compiled code here was made from is remembered, and when that has changed it is thrown away"""
    h = 'thrown away, not touched ' + hashlib.sha1(b''.join(q.read_bytes() for q in (HERE.parent / 'common/hand.py', ROOT / 'saga/burin.py'))).hexdigest(); k = HERE / 'cache/made_from.txt'
    if not k.exists() or k.read_text() != h:
        for f in (HERE / '__pycache__').glob('*.nb[ic]'): f.unlink(missing_ok=True)
        k.parent.mkdir(exist_ok=True); k.write_text(h)
_fresh()
import math, numpy as np, cv2, burin, cast, clock
from burin import Cam, light, LIN
from numba import njit, prange
from clock import cue, lung
from tools import sm, mix as mx, two, keys, blink
import cabin as cb, hand as HN
from sparks import Sparks
V = lambda *a: np.array(a, float)
unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)
SS = 2
# ------------------------------------------------------------------ what does not move is not worked out twice: figures move on twos, the light on ones. These stand before the cast's own functions in this process only; nothing of theirs is changed
def _key(*a):
    h = hashlib.blake2b(digest_size=16); [h.update(np.ascontiguousarray(x) if isinstance(x, np.ndarray) else repr(x).encode()) for x in a]; return h.digest()
def remembered(f, key):
    m = {}
    def g(*a):
        k = key(*a)
        if k not in m: m.clear(); m[k] = f(*a)
        return m[k]
    return g
def _shade(f):
    """the shadows on the person, once for each place a light can stand. (How strong it is, and whose, is no business of its shadow)"""
    one = remembered(lambda M, Z, N, C, P, B, A, T, K, D, DOME, step, reach: f(M, Z, N, C, P, B, A, T, K, D, DOME, step, reach), lambda M, Z, N, C, P, B, A, T, K, D, DOME, step, reach: _key(M.shape, C, P, T, K, D, step, reach))
    def g(M, Z, N, C, P, B, A, T, LK, LS, DOME, step, reach):
        _, first, back = np.unique(np.column_stack([LK[:, 0], LS.reshape(len(LS), -1)]), axis=0, return_index=True, return_inverse=True); K = np.zeros((len(first), LK.shape[1])); K[:, 0], K[:, 5] = LK[first, 0], LK[first, 5]
        return one(M, Z, N, C, P, B, A, T, K, LS[first], DOME, step, reach)[:, :, np.r_[0, 1 + np.ravel(back)]]
    return g
if not hasattr(cast, 'as_it_was'):
    cast.as_it_was = cast.first, cast.shade, burin.rays
    cast.first = remembered(cast.first, lambda w, h, C, P, B, A, T, N, UV, part, rimf, far, eps: _key(w, h, C, P, T, N, far, eps)); cast.shade = _shade(cast.shade); burin.rays = remembered(burin.rays, lambda cam, w, h: _key(w, h, cam.row()))
# ------------------------------------------------------------------ where things are. The middle of the head is the origin; they face -y
SK = cast.SK; _P0 = cast.posed('SEAT')[0]; HEAD = V(0, 0, 0)
def lens_of(P, side=-1):
    """a lens (side -1: their right, the one that acts): its middle on the glass, its radius, its axes across (to their left), up, out"""
    c, s = math.cos(cast.TILT), math.sin(cast.TILT); A = P[cast.HM:cast.HM + 9].reshape(3, 3); n = V(s * side, c, 0); a = V(c, -s * side, 0); return HEAD + SK * ((V(cast.LX * side, cast.LY, cast.LZ) + n * .11) @ A), SK * (cast.LR_ - .02), a @ A, A[2], n @ A
def camera(az, up, u, v, r, D, hw):
    """the camera that sees their right lens at u, v of the frame with a radius of r widths, from D metres. az: how far round from the front, - is toward their right"""
    Q, R, *_ = lens_of(_P0); a, e = math.radians(az), math.radians(up); f = -V(math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)); mm = 36 * r * D / R; c = Cam(Q - f * D, Q, mm); k = D / (mm / 36); c.eye = Q - f * D - c.r * (u - .5) * k - c.u * (.5 - v) * hw * k; return c
def on_screen(c, u, v, depth, hw): k = depth / (c.mm / 36); return c.eye + c.f * depth + c.r * (u - .5) * k + c.u * (.5 - v) * hw * k
def cab(cam, hw, u, v, depth, up, turn=.25, size=1., travel=.042):
    """the set round them, and the handle where the picture wants it: u, v is the middle of its bar when it is up"""
    S = np.zeros(cb.SN); a = math.atan2(cam.r[1], cam.r[0]) + turn; top = on_screen(cam, u, v, depth, hw); S[cb.HON] = 1; S[cb.HX:cb.HX + 3] = top - V(0, 0, travel * (1 - up)); S[cb.HAX:cb.HAX + 2] = math.cos(a), math.sin(a); S[cb.HSC] = size; S[cb.GD:cb.GD + 3] = top + V(0, 0, .150)
    S[cb.SEAT:cb.SEAT + 3] = .01, .235, .035; S[cb.ROOF] = .46; S[cb.BACK] = .95; S[cb.SIDE] = 1.05; S[cb.HEADP:cb.HEADP + 4] = 0, .01, .01, 1; return S
def reach(S, cam, near, shut, off=(.085, -.150), lean=.16, fist=1.):
    """their left hand, wrapped, at the bar. near: 0 out of the picture .. 1 there; shut: how far the fingers have closed; fist: its size"""
    B = S[cb.HX:cb.HX + 3]; u = -V(S[cb.HAX], S[cb.HAX + 1], 0); n = unit(-cam.f); k = HN.on_bar(B, u, n, r=.0135 * S[cb.HSC] / fist, right=False, open_=1 - shut)
    if fist != 1: k['at'] = B + (k['at'] - B) * fist; k['scale'] = fist
    k['at'] = k['at'] + (cam.r * off[0] + cam.u * off[1]) * (1 - near) - n * .012 * (1 - shut); el = k['at'] - k['f'] * .25 + cam.r * lean * .5 - n * .06; P = HN.pose(**k, wrap=1, fore=el - k['at']); S[cb.HP:cb.HP + HN.N] = P; S[cb.EL:cb.EL + 3] = el; S[cb.PALM:cb.PALM + 3] = k['at'] + k['f'] * .075 + n * .02; S[cb.ARM] = 1; return S
# ------------------------------------------------------------------ light that goes by
@njit(parallel=True, fastmath=True, cache=True)
def bars(X, Y, Z, e, f, lam, ph, duty, soft, bow):
    """rings going by outside: soft bars across space. e: the way they are counted; f: across; bow: how much they curve"""
    o = np.empty(X.shape[0], np.float32)
    for i in prange(X.shape[0]):
        s = X[i] * e[0] + Y[i] * e[1] + Z[i] * e[2]; q = X[i] * f[0] + Y[i] * f[1] + Z[i] * f[2]; u = (s + bow * q * q) / lam + ph; u -= math.floor(u); v = min(max((duty - abs(u - .5) * 2) / soft + .5, 0.), 1.); o[i] = v * v * (3 - 2 * v)
    return o
def height(X, Y, Z, cam, hw):
    """how high in the picture a place is: 0 the bottom, 1 the top. Light that comes on or goes off crosses everything at one height, near or far"""
    X, Y, Z = X - cam.eye[0], Y - cam.eye[1], Z - cam.eye[2]; return .5 + (X * cam.u[0] + Y * cam.u[1] + Z * cam.u[2]) / (X * cam.f[0] + Y * cam.f[1] + Z * cam.f[2]) * cam.mm / 36 / hw
def near_eye(X, Y, Z, P=None):
    """1 on what is behind their right lens, 0 elsewhere"""
    Q, R, a, u, n = lens_of(_P0 if P is None else P); q = Q - n * .030; return ((X - q[0]) ** 2 + (Y - q[1]) ** 2 + (Z - q[2]) ** 2 < .030 ** 2).astype(np.float32)
def barrel(X, Y, Z, d, ahead=.006, soft=.010):
    """the round shadow that the barrel of their right lens throws on the face behind it. 1: light from d still gets in through the opening; 0: it does not"""
    Q, R, a, u, n = lens_of(_P0); o = Q + n * ahead; s = ((o[0] - X) * n[0] + (o[1] - Y) * n[1] + (o[2] - Z) * n[2]) / (d @ n); r = np.sqrt((X + d[0] * s - o[0]) ** 2 + (Y + d[1] * s - o[1]) ** 2 + (Z + d[2] * s - o[2]) ** 2); return np.clip((R - r) / soft + .5, 0, 1)
_veils = {}
def shaded(gate, S, dirs, reach=.3):
    """the same gate with the shadow of the handle and the hand in it: for the person. (The set works out its own.) dirs: {number of the light: where it comes from}"""
    def g(k, X, Y, Z):
        if k not in dirs: return gate(k, X, Y, Z)
        q = (_key(X[::499], Y[::499], Z[::499], S, dirs[k]), len(X), reach)
        if q not in _veils:
            while len(_veils) > 1: _veils.pop(next(iter(_veils)))
            _veils[q] = cb.veil(X, Y, Z, dirs[k], S, reach)
        return gate(k, X, Y, Z) * _veils[q]
    return g
# ------------------------------------------------------------------ what the glass shows: the well outside, small and bright
@njit(parallel=True, fastmath=True, cache=True)
def well(u, v, px, c0x, c0y, trav, gain, open_, th0, look_in, fill, regs):
    """nested rings with a black middle, each a thick line and thin ones, broken at its joints. c0: where the bottom of the well is, in radii; trav: rings gone by; open_: 0 only the arcs on the side the window is, 1 all round
    look_in: how far in the rings go on; fill: 1 broad rings, each of its segments, as the ribs of V1; px: one sample, in radii -> how much of a line is here, and its register"""
    n_ = u.shape[0]; A = np.zeros(n_, np.float32); R = np.zeros(n_, np.int64)
    for i in prange(n_):
        a = 1 - c0x * c0x - c0y * c0y; ux, uy = u[i] - c0x, v[i] - c0y; b = ux * c0x + uy * c0y; q = (b + math.sqrt(max(b * b + a * (ux * ux + uy * uy), 0.))) / a
        if q < look_in or q >= 1: continue
        th = math.atan2(v[i] - c0y * (1 - q), u[i] - c0x * (1 - q)); k = 1.55 / max(q, .02) + trav; n = math.floor(k); f = k - n; p1 = 1.55 / (q * q) * px
        w = open_ + (1 - open_) * min(max((math.cos(th - th0) - .25) * 2.2, 0.), 1.) * min(max((q - .52) * 6, 0.), 1.); g = gain * w * min(max((q - look_in) * 9, 0.), 1.)
        if g <= .02: continue
        j0 = math.sin(n * 127.1 + 3 * 311.7) * 43758.5453; j0 -= math.floor(j0); own = j0 < fill * 1.05
        if abs(math.sin((th - j0 * 6.283) * 1.5)) * q < .035 * (1 - .6 * fill): continue
        if fill > 0 and abs(math.sin((th + j0 * 19) * 7)) * q < 7 * .010 * fill: continue
        l1 = min(max(((.17 + .24 * fill) * g - abs(f - .38 - .06 * fill)) / p1 + .5, 0.), 1.); l2 = min(max((.055 * g * (1 - fill) - abs(f - .70)) / p1 + .5, 0.), 1.); l3 = min(max((.030 * g - abs(f - .93)) / p1 + .5, 0.), 1.); A[i] = max(l1, max(l2, l3))
        R[i] = regs[0] if l1 < max(l2, l3) else ((3 if (n % 2 == 0 and q > .34) else 2) if own else regs[int(n) % len(regs)])
    return A, R
def glass(L, side):
    """cast.glass for one lens (-1 their right), worked out only in the part of the picture it is in -> rows, columns, u to their left, v up, -1..1"""
    h, w = L.M.shape; H3 = L.P[cast.HM:cast.HM + 9].reshape(3, 3); c, s = math.cos(cast.TILT), math.sin(cast.TILT); n = V(s * side, c, 0); a = V(c, -s * side, 0); o = V(cast.LX * side, cast.LY, cast.LZ) + n * .11; E = H3 @ (L.C[:3] - L.P[cast.HED:cast.HED + 3]) / SK
    q = L.R.T @ (o @ H3 * SK + L.P[cast.HED:cast.HED + 3]) + L.at - L.cam.eye; k = L.cam.mm / 36 * w; z = q @ L.cam.f; x, y, r = w / 2 + q @ L.cam.r / z * k, h / 2 - q @ L.cam.u / z * k, 1.25 * SK * cast.LR_ / z * k; y0, y1, x0, x1 = max(int(y - r), 0), min(int(y + r) + 2, h), max(int(x - r), 0), min(int(x + r) + 2, w)
    if y1 <= y0 or x1 <= x0: e = np.zeros(0, int); return e, e, np.zeros(0), np.zeros(0)
    D = burin.rays(L.cam, w, h)[y0:y1, x0:x1] @ L.R.T @ H3.T; den = D @ n; t = np.where(den < -.02, ((o - E) @ n) / np.minimum(den, -.02), -1); p = E + D * t[..., None] - o; u, v = p @ a / (cast.LR_ - .02), p[..., 2] / (cast.LR_ - .02); j, i = np.nonzero((t > 0) & (u * u + v * v < 1) & (L.Z[y0:y1, x0:x1] / SK > t - .02)); return j + y0, i + x0, u[j, i], v[j, i]
def lenses(L, c0, trav, gain, open_=0., th0=.5, look_in=.12, fill=0., regs=(3, 3, 3, 13), sides=(0, 1)):
    k = L.cam.mm / 36 * L.W * L.ss
    for s in sides:
        j, i, u, v = glass(L, 2 * s - 1)
        z = L.Z[j, i]; z = z[z < 9]
        if len(z): D = float(z.mean()); a, r = well(u.astype(np.float64), v.astype(np.float64), .95 * D / k / (SK * (cast.LR_ - .02)), c0[0], c0[1], trav, gain * (1 if s == 0 else .8), open_, th0, look_in, fill, np.array(regs)); a = a[:, None]; L.img[j, i] = L.img[j, i] * (1 - a) + LIN[r] * a
def pitch(H): return 6.5 * H / 1080 if H >= 640 else 4.3 * max(H, 400) / 720
def smear(im, Z, M, dy):
    """one frame of a thing that moves faster than a frame: the hand stays sharp, and upright lines stand over it, each in a colour that is in the hand below it, dy samples long at most"""
    own = (M == cb.IRON) | (M == cb.TAPE) | (M == cb.SLEEVE) | (M >= cb.HO); h, w = M.shape; p = max(int(round(pitch(h // SS) * SS)), 2); rnd = lambda k, q: math.sin(k * 127.1 + q * 311.7) * 43758.5453 % 1.
    for c in range(w // p):
        x = c * p + p // 2; r = np.nonzero(own[:, x])[0]
        if len(r) < 8 or rnd(c, 1) < .22: continue
        y = r[0]; a = im[r[int(len(r) * (.04 + .50 * rnd(c, 2)))], x].copy(); L = int(dy * (.35 + .65 * rnd(c, 3))); t = max(int(p * .27), 1)
        for k in range(L):                                                                       # it runs out to a point, as a line does when the tool is lifted
            q = y - 1 - k; e = max(int(round(t * (1 - (k / L) ** 2))), 0)
            if q < 0: break
            m = ~own[q, x - e:x + e + 1]; im[q, x - e:x + e + 1][m] = a; Z[q, x - e:x + e + 1][m] = Z[y, x]
def together(cam, W, H, S, L, lights, gate, amb, ramps=None, use=(0, 1, 2), trail=0):
    im, Z, M = cb.stage(cam, W * SS, H * SS, S, lights, gate, amb, pitch(H) * SS, ramps, use=use)
    if trail: Z = Z.copy(); smear(im, Z, M, trail)
    return cast.over(im, Z, L)
# ------------------------------------------------------------------ the shots
FRONT = -33
VIOLETS = {0: {cast.PLATE: [0, 1, 2, 3, 3]}, 4: {cast.PLATE: [0, 1, 2, 3, 3, 3], cast.RIMG: [0, 1, 2, 3, 3], cast.WHITEM: [0, 2, 3, 9, 9], cast.ORING: [0, 1, 2, 2, 2, 14]}}
def T3(t, W, H):
    hw = H / W; tt = two(t); lid = keys(tt, (0, .46), (1.1, .24), (1.35, .24), (1.5, .74), (2.3, .66), (3.4, .36), (4.0, .30), (4.2, .42), (5.2, 0.)); nod = keys(tt, (0, 2.4), (1.3, 1.6), (1.6, 2.6), (3.9, 1.2), (6.0, 0.)); gz = keys(tt, (0, (.30, -.25)), (1.4, (.30, -.3)), (1.6, (.45, .0)), (3.0, (.35, -.2)), (4.6, (.25, -.6)))
    cam = camera(FRONT, 3, *clock.LENS, 1.0, hw); S = cab(cam, hw, .935, .215, 1.16, 1.); n = 1.05 * t - .062 * t * t; go = 1 - sm(5.3, 6.6, t); up = sm(5.0, 6.6, t)
    key, rim = unit(-cam.f * .75 + cam.r * .55 + cam.u * .35), unit(-cam.f * .1 + cam.r * .9 + cam.u * .3); lights = [light(0, key, 1.05 * go, 3), light(0, rim, .5 * go, 3), light(0, unit(-cam.f + cam.r * .3), .62 * go, 3), light(0, key, 1.2 * go, 13)]; e, f = cam.r * .96 + cam.u * .26, cam.u
    def gate(k, X, Y, Z):
        if k == 2: return near_eye(X, Y, Z)
        if k == 3: return bars(X, Y, Z, e, f, .63, n / 3 + .5, .008, .006, 1.2)                          # every third ring has one red line on it
        b = bars(X, Y, Z, e, f, .21, n + (.0 if k == 0 else .16), .34, .26, 1.2); return .05 + .95 * b if k == 0 else .15 + .85 * b
    L = cast.close(cam, W, H, head=HEAD, yaw=180, pose='SEAT', look=(0, nod, 0), open=lid, gaze=gz, breath=lung('T3', tt), lights=lights, gate=shaded(gate, S, {0: key, 3: key}), amb=.17 * go, ramps=VIOLETS, pitch=pitch(H))
    lenses(L, (.34 * (1 - up), .10 * (1 - up)), n, .55 + .45 * up, up, fill=sm(5.5, 6.7, t), sides=(0, 1) if t < 6.2 else (0,)); im, _ = together(cam, W, H, S, L, lights, gate, .17 * go, use=(0, 1, 3)); return burin.down(im, SS)
REDS = {0: {cast.PLATE: [0, 1, 8, 9, 10, 10]}, 3: {cast.PLATE: [0, 1, 1, 13, 13, 13], cast.WHITEM: [1, 13, 9, 10, 10]}}
REDROOM = {cb.WALL: [[0, 1, 1]] * 3 + [[0, 1, 1, 2]] + [[0, 1, 1]] * 2, cb.PAD: [[0, 1, 1, 2]] * 6, cb.RAIL: [[0, 1, 2, 2]] * 3 + [[0, 1, 2, 13]] + [[0, 1, 2]] * 2}                 # the red belongs to the mask
PACE = {'H1': 1.4, 'H6': 1.36, 'shake': .5}                                                         # red bars a second (as many pale ones pass between them), and how much they shake. At 1.7, 1.8 and 1. saga/flash.py finds 46 and 57 % of a window over the limit; like this 12 and 14
SMALLHOURS = {**REDS, 0: {**REDS[0], cast.SKINM: [0, 0, 1, 1, 2], cast.LIDM: [0, 0, 1, 1, 2], cast.WHITEM: [0, 8, 9, 10, 10], cast.IRISM: [0, 1, 2, 2]}}
def H1(t, W, H):
    hw = H / W; a = cue('awake'); tt = two(t - a) + a; lid = 0. if t < a - .001 else (.55 if t < a + .04 else 1.); lid = lid if t < a + .5 else keys(tt, (a + .5, 1.), (a + .9, .88)); lid *= blink(tt, 1.62, .05, .05, .12); gz = keys(tt, (1.0, (.25, .0)), (1.12, (-.95, .05)), (1.66, (-.95, .05)), (1.78, (.95, .12))); yaw = keys(tt, (1.95, 0.), (2.25, 3.)); br = lung('H1', tt)
    cam = camera(FRONT, 3, *clock.LENS, 1.0, hw); S = cab(cam, hw, .935, .215, 1.16, 1.); on = sm(a + .40, a + .85, t); alone = t < a + .62; n = 1.6 + PACE['H1'] * (t - .94)                         # first there is only an eye; then it is seen what light it is in
    if t < a - .001: return np.full((H, W, 3), (10, 10, 18), np.uint8)
    low, low2, eye = unit(-cam.f * .7 + cam.r * .5 - cam.u * .75), unit(-cam.f * .5 - cam.r * .75 - cam.u * .5), unit(-cam.f + cam.r * .3); lights = [light(0, low, 1.0 * on, 13), light(0, low, 1.15 * on, 10), light(0, low2, .5 * on, 13), light(0, eye, .50, 13), light(0, eye, .62 if alone else .50, 10)]; e, f = cam.r * .8 + cam.u * .6, cam.u
    def gate(k, X, Y, Z):
        if k > 2: return near_eye(X, Y, Z) * (float(k == 4) if alone else abs((k == 3) - bars(X, Y, Z, e, f, .26, n + .5, .25, .4, 1.5)))          # the eye keeps a light of its own, in the colour that is passing: where two are equal there is none
        b = bars(X, Y, Z, e, f, .26, n + (.5 if k == 1 else 0.), (.45, .25, .5)[k], (.5, .4, .8)[k], 1.5); return b * (1 - near_eye(X, Y, Z)) if alone else b
    L = cast.close(cam, W, H, head=HEAD + V(0, 0, .004 * br), yaw=180, pose='SEAT', look=(yaw, 0, 0), open=lid, gaze=gz, breath=br, lights=lights, gate=shaded(gate, S, {0: low, 1: low}), amb=.17 * on, ramps=SMALLHOURS, pitch=pitch(H))
    lenses(L, (.34, -.10), n * 1.3, .8 * on, 0., th0=-.5, regs=(13, 9, 13, 14)); im, _ = together(cam, W, H, S, L, lights, gate, .17 * on, REDROOM); return burin.down(im, SS)
def tight(hw): return camera(FRONT - 3, 2, .345, .56, .098, .95, hw)
HANDLE = (.80, .375, .97)                                                                         # where its bar is in Y2 and H6 when it is up, and how far away
BEHIND = {cast.SKINM: [0, 1, 2, 2, 3, 14, 14], cast.LIDM: [0, 1, 2, 14, 14], cast.WHITEM: [1, 8, 9, 10, 10, 10], cast.IRISM: [0, 1, 2, 3, 3]}                                    # behind the glass it is dark: their lamp finds only what is turned to it, and the white of the eye is the brightest thing there
WARMS = {1: {cast.PLATE: [1, 2, 14, 14, 10, 10], **BEHIND}, 2: {cast.PLATE: [1, 2, 14, 15, 15], cast.RIMG: [0, 1, 2, 14, 15], **BEHIND}}
MODEL = {cb.HO: [0, 1, 2, 14, 14], cb.HO + 1: [0, 2, 2, 14, 9], cb.HO + 2: [0, 1, 2, 2, 14], cb.SLEEVE: [0, 1, 2, 2, 14], cb.IRON: [0, 1, 2, 2, 14], cb.TAPE: [0, 2, 14, 14, 14]}; EDGE = [0, 0, 1, 15, 15]
QUIET = {cb.WALL: [[0, 1, 1]] * 6, cb.RAIL: [[0, 1, 1, 2]] * 6, cb.PAD: [[0, 1, 1]] * 6, cb.TAPE: [[0, 2, 2, 14, 14], [0, 2, 14, 14, 14], [0, 2, 14, 14, 15], [0, 2], [0, 2, 14, 14], [0, 2]]}                 # behind a hand in the light the room stays dark
HANDLIT = {**{m: [cb.RAMPS[m][k] if k not in (1, 2) else (r if k == 1 else EDGE) for k in range(6)] for m, r in MODEL.items()}, **{m: r for m, r in QUIET.items() if m != cb.TAPE}}; HANDLIT[cb.TAPE] = [QUIET[cb.TAPE][k] if k not in (1, 2) else (MODEL[cb.TAPE] if k == 1 else EDGE) for k in range(6)]
def Y2(t, W, H):
    hw = H / W; tt = two(t); a, o = cue('handle_up'), cue('hood_open'); up = keys(tt, (a, 0.), (a + .30, 1.06), (a + .42, 1.)); near = keys(tt, (.1, 0.), (.70, 1.)); shut = keys(tt, (.45, .15), (.88, 1.)); lid = .7 * blink(tt, 1.86); gz = keys(tt, (0, (.75, .5)), (1.98, (.75, .5)), (2.10, (.5, -.1)))
    cam = tight(hw); S = reach(cab(cam, hw, *HANDLE, up, size=.86), cam, near, shut); key = unit(-cam.f * .62 + cam.r * .42 + cam.u * .66); edge = 1.08 - 1.25 * min(max((t - o) / .95, 0.), 1.); hot = 1 - sm(o + .75, o + 1.1, t); amb = .24
    lights = [light(0, key, 1.05, 14), light(0, key, 1.6 * hot, 15), light(0, unit(-cam.f + cam.r * .3), .46, 14), light(0, unit(-cam.f * .3 + cam.r * .4 + cam.u * .8), .30, 3), light(0, unit(-cam.f * .80 + cam.r * .20 + cam.u * .42), .78, 14)]
    def gate(k, X, Y, Z):
        v = height(X, Y, Z, cam, hw); on = np.clip((v - edge) / .06 + .5, 0, 1)
        if k == 3: return np.ones_like(on)
        if k == 2: return near_eye(X, Y, Z) * on
        return on if k == 0 else np.exp(-((v - edge - .045) / .028) ** 2)
    def face(k, X, Y, Z):                                                                               # behind the lens the lamp comes in under the edge of the barrel, and only so far
        g = gate(min(k, 3) if k != 4 else 2, X, Y, Z); return g * (1 - near_eye(X, Y, Z)) if k < 2 else (g * barrel(X, Y, Z, key) if k == 4 else g)
    # the hand and the handle are modelled: the lamp over their shoulder rakes across them, and only an edge turned to it is F
    own = [light(0, unit(-cam.f * .50 + cam.r * .56 + cam.u * .62), .92, 14), light(0, unit(cam.f * .62 + cam.r * .40 + cam.u * .68), 2.3, 15), light(0, unit(-cam.f * .3 + cam.r * .4 + cam.u * .8), .30, 3)]; by = lambda k, X, Y, Z: gate(0 if k < 2 else 3, X, Y, Z)
    L = cast.close(cam, W, H, head=HEAD, yaw=180, pose='SEAT', open=lid, gaze=gz, breath=0., brow=.45, eyehard=1., lights=lights, gate=shaded(face, S, {0: key, 1: key}), amb=amb, ramps={**VIOLETS, **WARMS}, pitch=pitch(H)); im, _ = together(cam, W, H, S, L, own, by, amb, HANDLIT, (0, 1, 2)); return burin.down(im, SS)
def wet(im, L, faint):
    """all that is left in the dark: the point of light in the near eye and the wet edge under it. faint: the register its white has gone down to"""
    j, i = glass(L, -1)[:2]; box = np.zeros(L.M.shape, bool); box[j, i] = True; white = (L.M == cast.WHITEM) & box; ball = np.isin(L.M, (cast.IRISM, cast.PUPILM, cast.CATCH)) & box; E = white | ball; c = np.nonzero(E.any(0))[0]; b = np.nonzero(ball.any(0))[0]
    if len(c) < 4 or len(b) < 4: return im
    im[white] = LIN[faint]; low = E.shape[0] - 1 - E[::-1].argmax(0); h = len(b) * .62; m = b.mean() - h * .35; x = (c - m) / h; th = .11 * h * np.maximum(1 - x * x, 0)
    for q, k, d in zip(c, low[c], th):
        if d > .4: im[int(round(k - d)):k + 1, q] = LIN[9]
    y, x = np.nonzero((L.M == cast.CATCH) & box); r = .15 * h; yy, xx = np.ogrid[:im.shape[0], :im.shape[1]]; im[((xx - x.mean()) / r) ** 2 + ((yy - y.mean()) / (r * 1.35)) ** 2 < 1] = LIN[10]; return im
def H6(t, W, H):
    if t > cue('dark') + .25: t = cue('dark') + .25                                                  # nothing moves any more
    hw = H / W; tt = two(t); gr, dn, dk = cue('grab'), cue('handle_down'), cue('dark'); up = keys(t, (dn, 1.), (dn + .19, -.03), (dn + .26, 0.)); near = keys(tt, (gr - .55, 0.), (gr - .06, 1.)); shut = keys(tt, (gr - .30, .15), (gr + .06, 1.)); br = lung('H6', tt)
    gz = keys(tt, (.55, (.3, -.1)), (.67, (.85, .7)), (dn - .2, (.85, .7)), (dn - .05, (.8, .3))); lid = .88 * blink(tt, .58, .05, .04, .10)
    cam = tight(hw); S = reach(cab(cam, hw, *HANDLE, up, size=.86), cam, near, shut); low, low2 = unit(-cam.f * .75 + cam.r * .5 - cam.u * .45), unit(-cam.f * .3 - cam.r * .8 - cam.u * .2); n = 1.8 * 2.6 + PACE['H6'] * (t - 2.6) + PACE['shake'] * (.05 * math.sin(t * 23.) + .035 * math.sin(t * 37. + 1)); e, f = cam.r * .8 + cam.u * .6, cam.u; q, q2 = sm(dn + .02, dk, t), sm(dn + .10, dk, t); at = height(*lens_of(_P0)[0], cam, hw) + .040
    lights = [light(0, low, 1.05, 13), light(0, low, 1.15, 10), light(0, low2, .5, 13), light(0, unit(-cam.f + cam.r * .3), .55, 13), light(0, unit(-cam.f + cam.r * .3), .55, 10)] if t < dk else []
    def gate(k, X, Y, Z):
        v = height(X, Y, Z, cam, hw); on = np.clip((v - mx(-.10, at - .022, q2)) / .05 + .5, 0, 1) * np.clip((mx(1.10, at + .022, q) - v) / .05 + .5, 0, 1) if q > 0 else 1.          # the lid comes down outside, as fast as the hand: then a slit, and it is across the eye
        if k > 2: return near_eye(X, Y, Z) * on * abs((k == 3) - bars(X, Y, Z, e, f, .26, n + .5, .25, .4, 1.5))
        return bars(X, Y, Z, e, f, .26, n + (.5 if k == 1 else 0.), (.45, .25, .5)[k], (.5, .4, .8)[k], 1.5) * on
    am = .17 * (1 - sm(dn + .05, dk, t)); L = cast.close(cam, W, H, head=HEAD + V(0, 0, .003 * br), yaw=180, pose='SEAT', open=lid, gaze=gz, breath=br, lights=lights, gate=shaded(gate, S, {0: low, 1: low}), amb=am, ramps=REDS, pitch=pitch(H))
    if t >= dk: return burin.down(wet(np.full_like(L.img, LIN[0]), L, 2 if t < dk + .16 else 1), SS)
    im, _ = together(cam, W, H, S, L, lights, gate, am, REDROOM, trail=int(.13 * H * SS) if dn + .08 < t < dn + .125 else 0); return burin.down(im, SS)
# ------------------------------------------------------------------ C1 and K3: the frame of H6 again. In C1 the handle goes the other way; in K3 everything they had shut out comes in
BLUES = {5: {cast.PLATE: [0, 1, 1, 11, 11, 12], cast.RIMG: [0, 1, 11, 12], cast.SKINM: [0, 0, 1, 1, 11], cast.LIDM: [0, 0, 1, 1, 11], cast.WHITEM: [0, 1, 11, 12, 12], cast.IRISM: [0, 0, 1, 1]}}
GOLD = {2: {cast.PLATE: [1, 2, 15, 15, 10, 10], cast.RIMG: [0, 1, 2, 15, 15], cast.CAPM: [0, 1, 2, 3, 3, 15], cast.BANDM: [0, 1, 2, 3, 15, 15], cast.ORING: [0, 1, 2, 14, 14], cast.CAN: [0, 0, 1, 2, 15], cast.CANC: [0, 0, 1, 2, 15], cast.HOSEM: [0, 0, 1, 2, 15], cast.RUBBER: [0, 0, 1, 1, 2], cast.BARREL: [0, 0, 1, 2, 2], cast.CL + cast.SCARF: [0, 1, 2, 2, 15, 15], cast.CL + cast.JACKET: [0, 1, 2, 2, 15, 15], cast.CL + cast.SLEEVEL: [0, 1, 2, 2, 15, 15], **BEHIND}}                                       # their lamp: gold, and white where it is hottest. What is orange here is orange itself: the ring of the mask, and their skin
GILT = {**HANDLIT, **{m: [HANDLIT.get(m, cb.RAMPS[m])[k] if k != 2 else r for k in range(6)] for m, r in ((cb.HO, [0, 1, 2, 15, 15]), (cb.HO + 1, [0, 1, 2, 15, 10]), (cb.HO + 2, [0, 1, 2, 2, 15]), (cb.SLEEVE, [0, 1, 2, 2, 15]), (cb.IRON, [0, 1, 2, 2, 15]), (cb.TAPE, [0, 2, 15, 15, 15]), (cb.WEB, [0, 1, 2, 15, 15]), (cb.BUCKLE, [0, 1, 2, 15, 10]))}, cb.WALL: [HANDLIT[cb.WALL][k] if k != 4 else [0, 1, 2, 2] for k in range(6)], cb.IRON: [HANDLIT[cb.IRON][k] if k not in (2, 5) else ([0, 1, 2, 2, 15] if k == 2 else [0, 1, 2, 11, 11]) for k in range(6)]}
def back(S, at, half=(.155, .175), corner=.05): S[cb.PN:cb.PN + 5] = *at, *half, corner; return S
def moved(f, off): return lambda k, X, Y, Z: f(k, X - off[0], Y - off[1], Z - off[2])
# the strap of the seat over their shoulder: in C1 it stands off in a loose bow, and is torn back when the engines catch
TC = tight(9 / 16); _at = lambda u, v, d=.86: on_screen(TC, u, v, d, 9 / 16)
SLACK = cb.curve(_at(-.06, .56, .90), _at(.015, .635, .87), _at(.095, .73, .845), _at(.125, .87, .84), _at(.105, 1.0, .84), _at(.07, 1.14, .84)); TORN = cb.curve(_at(-.06, .66, .91), _at(-.01, .74, .89), _at(.035, .85, .875), _at(.040, .95, .87), _at(.022, 1.05, .87), _at(-.01, 1.16, .87))
def harness(S, p, off, turn=.55, face=None, buckle=.0115, hw=.0125):
    """the strap in two pieces with its buckle between them"""
    p = p + off; k = np.linspace(0, 1, cb.NP); part = lambda a, b: np.stack([np.interp(np.linspace(a, b, cb.NP), k, p[:, c]) for c in range(3)], 1); tw = lambda a, b: turn * np.sin(np.linspace(a, b, cb.NP) * 5.2 - .6)
    face = TC.f if face is None else face; one = lambda a, b, **q: cb.band(part(a, b), TC.r, hw=hw, th=.0008, ro=.0012, face=face, twist=tw(a, b), **q); cb.hang(S, *([one(0., .54, buckle=buckle), one(.60, 1.)] if buckle else [one(0., 1.)])); return S
def dragged(t):
    """the loose bow, second by second: it lags behind the seat, goes too far, and goes on shaking a little"""
    g = cue('throttle'); k = np.linspace(0, 1, cb.NP); lag = np.array([keys(t - .045 * math.sin(math.pi * q), (g, 0.), (g + .11, 1.22), (g + .22, .90), (g + .34, 1.04), (g + .46, 1.)) for q in k])[:, None]; wave = np.sin(k * math.pi)[:, None]; q = int(t * 12 + .5)
    return SLACK * (1 - lag) + TORN * lag + wave * (TC.u * .0025 * math.sin(t * 1.9) + TC.r * .003 * math.sin(t * 1.3 + 1)) * (1 - lag) + wave * np.sin(k * 9 + q * 2.1)[:, None] * TC.r * .0016 * (t > g)
def jolt(im, dx, dy):
    """the picture as a whole knocked by so many widths, right and down, for a frame"""
    W = im.shape[1]; a, b = int(round(dx * W)), int(round(dy * W)); return im if not (a or b) else cv2.warpAffine(im, np.float32([[1, 0, a], [0, 1, b]]), (W, im.shape[0]), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
def seven(L, come, below=1., side=-1):
    """seven small lights in the glass, in a row that bends round with it. come: 0 none of them is in it yet .. 1 all; below: they are put out from above, down to this height of the glass (1 the top, -1 the bottom)"""
    j, i, u, v = glass(L, side)
    if not len(j): return
    for k in range(7):
        s = 1.24 * come - .155 * k - .11                                                         # how far along its way this one is: it comes in at the left
        if s <= 0: continue
        a = math.radians(214 - 118 * min(s, 1.2)); r = .70; c = (r * math.cos(a), r * math.sin(a)); R = .115 - .009 * k; n = np.array([math.cos(a), math.sin(a)]); du, dv = u - c[0], v - c[1]; out = (du * n[0] + dv * n[1]) / .62; al = -du * n[1] + dv * n[0]; d = np.hypot(out, al) / R
        if c[1] > below: continue
        for reg, m in ((1, d < 1.75), (11, (d < 1.45)), (0, d < 1.18), (12, d < .92)): L.img[j[m], i[m]] = LIN[reg]
def flown(t, a, most, rise):
    """how many rings have gone by at t, when they stand still until a and are up to `most` a second after `rise` seconds"""
    x = min(max((t - a) / rise, 0.), 1.); return most * (rise * (x ** 3 - x ** 4 / 2) + max(t - a - rise, 0.))
def C1(t, W, H):
    hw = H / W; tt = two(t); a, l, u, g = cue('blue_in_lens'), cue('looks_at_it'), cue('handle_up2'), cue('throttle'); br = lung('C1', tt)
    f_ = t * 24 - round(u * 24); up = float(np.interp(f_, (-1.5, 0, 1, 2, 3, 4, 5, 6), (0., -.07, .30, .80, 1.09, .95, 1.02, 1.))); near = keys(tt, (u - .55, 0.), (u - .17, 1.), (g - .16, 1.), (g + .04, -.3)); shut = keys(tt, (u - .30, .15), (u - .06, 1.), (g - .20, 1.), (g - .08, .3)); o = u + .10; edge = 1.08 - 1.25 * min(max((t - o) / .28, 0.), 1.); hot = 1 - sm(o + .22, o + .38, t)
    push = keys(tt, (g, 0.), (g + .09, 1.12), (g + .21, .94), (g + .34, 1.)); tr = min(max((t - g) / .12, 0.), 1.); q = int(t * 24 + .5); shiver = (.0006 * tr * math.sin(q * 2.3 + 1), .0006 * tr * math.sin(q * 3.7))
    gz = keys(tt, (l, (.8, .3)), (l + .09, (-.95, .20)), (l + .46, (-.95, .20)), (l + .55, (.85, .30)), (g + .08, (.85, .30)), (g + .17, (.98, .06))); lid = .88 * blink(tt, l + .42, .05, .03, .10); lid = lid if t < g else keys(tt, (g, .88), (g + .09, .45), (g + .25, .45), (g + .34, .80))
    cam = tight(hw); S = reach(cab(cam, hw, *HANDLE, up, size=1.02, travel=.0455), cam, near, shut, fist=.84); S[cb.KIND] = -1; S[cb.HEADP + 3] = 0; back(S, (9., 9.)); off = V(0, .034 * push, .004 * br + .003 * push); harness(S, dragged(tt), off)
    come = sm(a + .25, l + .1, t); rim = sm(a, a + .5, t) * (1 - sm(g, g + .3, t)); round_ = sm(a + .35, l, t); kb = unit(-cam.r * .95 + cam.f * mx(.20, -.40, round_) + cam.u * .22); key = unit(-cam.f * .62 + cam.r * .42 + cam.u * .66); amb = .24 * sm(o, o + .3, t) + .05 * rim
    lights = [light(0, key, 1.05, 15), light(0, key, .8 * hot, 15), light(0, unit(-cam.f + cam.r * .3), .46, 15), light(0, unit(-cam.f * .3 + cam.r * .4 + cam.u * .8), .30, 3), light(0, unit(-cam.f * .80 + cam.r * .20 + cam.u * .42), .78, 15), light(0, kb, .92 * rim, 12), light(0, unit(-cam.f - cam.r * .3), .70 * come, 12)]
    def gate(k, X, Y, Z):
        v = height(X, Y, Z, cam, hw); on = np.clip((v - edge) / .06 + .5, 0, 1)
        if k == 5: return 1 - .30 * on
        if k == 6: return near_eye(X, Y, Z) * (1 - on)
        if k == 3: return on
        if k == 2: return near_eye(X, Y, Z) * on
        return on if k == 0 else np.exp(-((v - edge - .045) / .028) ** 2)
    def face(k, X, Y, Z):
        if k in (5, 6): return gate(k, X, Y, Z)
        g_ = gate(min(k, 3) if k != 4 else 2, X, Y, Z); return g_ * (1 - near_eye(X, Y, Z)) if k < 2 else (g_ * barrel(X, Y, Z, key) if k == 4 else g_)
    own = [light(0, unit(-cam.f * .50 + cam.r * .56 + cam.u * .62), .92, 15), light(0, unit(cam.f * .62 + cam.r * .40 + cam.u * .68), 1.6, 15), light(0, unit(-cam.f * .3 + cam.r * .4 + cam.u * .8), .30, 3), light(0, kb, .8 * rim, 12), light(0, unit(-cam.f + cam.r * .4), .95 * tr, 3)]; rings = flown(t, g, 5.2, .4); by = lambda k, X, Y, Z: gate(0 if k < 2 else (3 if k == 2 else 5), X, Y, Z) if k < 4 else bars(X, Y, Z, cam.r * .96 + cam.u * .26, cam.u, .46, rings / 2, .42, .30, 1.2) * (Y > .35)
    if t > g + .05: S[cb.ARM] = 0
    L = cast.close(cam, W, H, head=HEAD + off, yaw=180, pose='SEAT', look=(0, 3.5 * push, 0), shake=shiver, open=lid, gaze=gz, breath=br, brow=.45 - .55 * tr, lower=.008 * tr, eyehard=1., lights=lights, gate=shaded(moved(face, off) if push else face, S, {0: key, 1: key}), amb=amb, ramps={**VIOLETS, **GOLD, **BLUES}, pitch=pitch(H))
    seven(L, come, 1. if t < o else -1 + 2 * min(max((edge - .30) / .4, 0.), 1.))
    if tr > 0: lenses(L, (.34, .10), rings, .55 * tr, regs=(15, 15, 15, 10))
    if t < a: return burin.down(wet(np.full_like(L.img, LIN[0]), L, 1), SS)
    if t < o + .1 and come < .5: L.img[:] = wet(L.img, L, 1)
    if t < o + .12: j, i = glass(L, 1)[:2]; q = L.M[j, i] == cast.CATCH; L.img[j[q], i[q]] = LIN[0]
    im, _ = together(cam, W, H, S, L, own, by, amb, GILT, (0, 1, 2, 3, 4)); return jolt(burin.down(im, SS), 0, float(np.interp(f_, (2, 3, 4, 5, 6), (0., -.0075, .0040, -.0018, 0.))))
_w = on_screen(TC, .87, .46, 2.35, 9 / 16); _go = unit(-TC.r * .84 + TC.u * .54); _n = unit(TC.r * .54 + TC.u * .84)                 # the window behind them; which way the sparks tear past it, and across that
PAST = Sparks(seed=9, n=1500, t0=-.7, t1=1.04, at=lambda t: _w + TC.f * .30 + _n * (.62 * (math.sin(t * 9127.3) * 43758.5453 % 1.) - .36) - _go * (.36 + .10 * (math.sin(t * 5231.7) * 24634.6345 % 1.)), aim=_go, cone=(7, 5), side=TC.r, speed=(4.2, 8.5), life=(.07, .24), g=TC.u * .1, size=.0020)
STREAK = dict(cuts=(.08, .70), tail=2.8 / 24)                                                      # long, thin and few: as many again, or twice as thick, and saga/flash.py finds 40 to 57 % of a window over the limit (25); like this 17
FIRES = {1: {cast.PLATE: [0, 1, 2, 14, 14, 10], cast.SKINM: [0, 1, 2, 14, 14], cast.LIDM: [0, 1, 2, 14, 14], cast.WHITEM: [1, 8, 9, 10, 10, 10], cast.IRISM: [0, 1, 2, 3, 3]}}
def K3(t, W, H):
    hw = H / W; tt = two(t); s = cue('sees_fold'); br = lung('K3', tt); fwd = keys(t, (-.06, 0.), (.13, 1.05), (.20, 1.), (.46, .08), (.60, 0.)); live = 1 + .06 * math.sin(tt * 10.5 + 1.)                              # (faster than this and saga/flash.py minds)
    gz = keys(tt, (s - .03, (-.2, -.7)), (s + .04, (.98, .10))); lid = keys(tt, (0., .35), (.25, .5), (s - .03, .5), (s + .04, 1.22))
    cam = tight(hw); S = cab(cam, hw, *HANDLE, 1., size=.86); S[cb.KIND] = -1; back(S, (_w[0], _w[2])); S[cb.SIDE] = 3.; off = V(0, -.072 * fwd, -.010 * fwd); S[cb.HEADP + 3] = 0
    key, rim, eye = unit(-cam.f * .50 + cam.r * .62 - cam.u * .62), unit(cam.f * .55 + cam.r * .75 - cam.u * .40), unit(-cam.f + cam.r * .25 - cam.u * .2); lights = [light(0, key, .92 * live, 14), light(0, rim, .95 * live, 14), light(0, eye, .55, 14)]
    gate = moved(lambda k, X, Y, Z: near_eye(X, Y, Z) if k == 2 else np.ones_like(X), off); room = lambda k, X, Y, Z: np.where(Y > .5, .34, 1.).astype(np.float32)
    L = cast.close(cam, W, H, head=HEAD + off, yaw=180, pose='SEAT', look=(0, -11 * fwd, -3 * fwd), open=lid, gaze=gz, breath=br, brow=.5, eyehard=1., lights=lights, gate=shaded(gate, S, {0: key}), amb=.12, ramps=FIRES, pitch=pitch(H))
    im, Z, M = cb.stage(cam, W * SS, H * SS, S, lights, room, .12, pitch(H) * SS, None, use=(0, 1)); sky = PAST.draw(im.copy(), None, cam, t, **STREAK); im[M < 0] = sky[M < 0]; im, _ = cast.over(im, Z.copy(), L); return burin.down(im, SS)
# ------------------------------------------------------------------ D3: nobody
STEPS = [cue('steps_on_roof') + k * .62 for k in range(4)]
SPITS = [cue('spit1'), cue('spit2'), cue('spit3')]
def shake(t): return sum(math.exp(-(t - s) * 7) * math.sin((t - s) * 55) for s in STEPS if t >= s)
def cab3(hw): return Cam((-.30, 1.18, 1.76), (.36, -2.0, 1.46), 22, 25.)
CAM3 = cab3(9 / 16); UP, RIGHT, DOWN = CAM3.u, CAM3.r, -CAM3.u; at3 = lambda u, v, d: on_screen(CAM3, u, v, d, 9 / 16)
SEAT3, TURN3 = V(.24, -.42, 1.60), math.radians(-24); _seat = lambda a, b, c: SEAT3 + V(a * math.cos(TURN3) - b * math.sin(TURN3), a * math.sin(TURN3) + b * math.cos(TURN3), c)
DRUM0, AIM0, BEAM, GLASSR = V(1.80, -2.95, 2.06), V(-1.9, -.95, 1.12), 9., .33
WINDOW = V(cb.WX, cb.RF, cb.WZ); STILL = cb.turn(WINDOW, V(0, 0, 1), 0.)
TEAR = at3(.765, .30, 1.22)                                                                         # where the sparks come out: the end of a cable that hangs out of the roof
def _spit(k, at, n, long=.24):
    """one spit: most of it at once, then twice more, less each time"""
    return Sparks(seed=41 + k, n=n, t0=at, t1=at + long, at=TEAR, aim=DOWN * .8 - RIGHT * .55 - CAM3.f * .1, cone=(74, 50), side=RIGHT, speed=(.4, 3.0), life=(.10, .62), g=DOWN * 2.6, size=.0040, when=lambda q: q / .62 * .10 if q < .62 else (.42 + (q - .62) / .24 * .10 if q < .86 else .86 + (q - .86)))
SPIT = [_spit(k, a, n) for k, (a, n) in enumerate(zip(SPITS, (190, 240, 120)))]
# the straps: they stand in the air where they were let go, and every step on the roof goes through them
_kick = np.random.default_rng(5).normal(0, 1, (4, 3)); _kick /= np.linalg.norm(_kick, axis=1, keepdims=True)
def _pull(t, side): return sum(((RIGHT * side * 9 + UP * 14) * (1 if k % 2 else -1) + _kick[k] * 9) * math.exp(-((t - s - .03) / .03) ** 2) for k, s in enumerate(STEPS)) + UP * .35 * math.sin(t * 1.3 + side) + RIGHT * .45 * math.sin(t * .9 + 2 * side)
def _foot(t): return UP * .012 * shake(t)
_a, _b = _seat(-.215, -.02, -.17), _seat(.195, -.02, -.17)
STRAPS = [(cb.chain(cb.curve(_a, _a + UP * .12 + RIGHT * .05, _a + UP * .28 + RIGHT * .15, _a + UP * .44 + RIGHT * .19, _a + UP * .53 + RIGHT * .30, _a + UP * .48 + RIGHT * .43), 4.7, lambda t: _pull(t, 1), _foot), RIGHT, np.linspace(.2, 2.6, cb.NP)),
          (cb.chain(cb.curve(_b, _b + UP * .12 - RIGHT * .02, _b + UP * .27 - RIGHT * .13, _b + UP * .30 - RIGHT * .30, _b + UP * .20 - RIGHT * .44), 4.7, lambda t: _pull(t, -1), _foot), RIGHT, np.linspace(-.1, -2.2, cb.NP))]
_c = at3(.80, -.14, 1.26); CABLE = cb.chain(cb.curve(_c, _c + DOWN * .05, at3(.815, .10, 1.26), at3(.79, .22, 1.23), TEAR), 4.7, lambda t: _pull(t, .3) * .5, _foot, keep=30.)
GOLD3 = {m: [cb.RAMPS[m][k] if k != 2 else r for k in range(6)] for m, r in ((cb.WALL, [0, 1, 2, 15]), (cb.FRAME, [0, 1, 2, 15, 15]), (cb.SEATM, [0, 1, 2, 15, 15]), (cb.BEAM, [0, 1, 2, 15]), (cb.RAIL, [0, 1, 2, 15]), (cb.TAPE, [0, 1, 2, 15, 15]), (cb.IRON, [0, 1, 2, 15]), (cb.WEB, [0, 1, 2, 15, 15]), (cb.CABLE, [0, 1, 2, 15]), (cb.LAMPG, [1, 2, 15, 15, 15]))}; GOLD3[cb.LAMPG] = [GOLD3[cb.LAMPG][2]] * 6                                                   # their lamp is gold, on everything
def their_lamp(t):
    """their lamp: where it is, how much of it there is, and how far it is out of the drum. It comes on in there, it is lifted out, and it is carried off to the right"""
    l = cue('lamp_lifted'); q = min(max((t - l - .14) / 1.0, 0.), 1.) ** 1.3; w = math.sin((t - l) * 8.5) * sm(l + .1, l + .3, t)
    return V(mx(DRUM0[0], -2.75, q) + .09 * w, mx(DRUM0[1], -2.80, sm(l, l + .3, t)) + .60 * sm(l + .80, l + 1.12, t), DRUM0[2] + .36 * sm(l, l + .22, t) - .84 * sm(l + .26, l + .68, t) + .03 * w * w), sm(l - .42, l - .30, t) * (1 - sm(l + .98, l + 1.16, t)), sm(l + .02, l + .22, t)
def their_hand(t, L, A):
    """the hand that takes it: down into the drum, and away with it"""
    l = cue('lamp_lifted')
    if t < l - .62 or t > l + 1.16: return None
    a = mx(DRUM0 + V(.18, .35, 1.0), DRUM0 + A * .15 + V(-.03, 0, -.03), sm(l - .62, l - .34, t)); return a * (1 - sm(l, l + .16, t)) + (L + V(0, 0, .285)) * sm(l, l + .16, t)
def fan(cam, w, h, P):
    """for each pixel the angle about the place P, with the seam behind it where nobody looks"""
    C = cam.row(); p = P - C[:3]; z = p @ C[3:6]; x, y = .5 + p @ C[6:9] / z * C[12], .5 * h / w - p @ C[9:12] / z * C[12]; X, Y = np.meshgrid((np.arange(w) + .5) / w - x, (np.arange(h) + .5) / w - y); a = math.atan2(.5 * h / w - y, .5 - x); c, s = math.cos(a), math.sin(a); return np.arctan2(Y * c - X * s, X * c + Y * s).astype(np.float32)
def flat(M, T, Fam, q, ramps):
    """where the rays are, what is behind them has one register and no lines of its own: two rulings over each other make a third that nobody drew"""
    n = np.ones((cb.ROW, 6), int)
    for m, r in {**cb.RAMPS, **ramps}.items(): n[m] = [len(r[min(k, len(r) - 1)]) - 1 for k in range(6)]
    s = n[M[q], Fam[q]]; T[q] = np.minimum((np.floor(T[q] * s + .5) + .01) / s, .9999)
LAMP_ON = 2                                                                                          # the lamp is in somebody's hand, and people move on twos; its rays start from it, always
def D3(t, W, H):
    w, h = W * SS, H * SS; tt = two(t); tl = tt if LAMP_ON == 2 else t; hw = H / W; cam = cab3(hw); hp = on_screen(cam, .93, .16 + .004 * shake(tt), 1.05, hw); a = math.atan2(cam.r[1], cam.r[0]) + .2; L, on, out = their_lamp(tl); j = min(int(tt * 24 + .5), len(CABLE) - 1)
    S = np.zeros(cb.SN); S[cb.KIND] = 1; S[cb.SEAT:cb.SEAT + 3] = SEAT3; S[cb.STRAP] = TURN3; S[cb.HON] = 1; S[cb.HX:cb.HX + 3] = hp; S[cb.HAX:cb.HAX + 2] = math.cos(a), math.sin(a); S[cb.HSC] = 1.7; S[cb.GD:cb.GD + 3] = hp[0], hp[1], 3.42; S[cb.DRUM:cb.DRUM + 3] = DRUM0; A = unit(AIM0 - DRUM0); S[cb.DAX:cb.DAX + 3] = A
    cb.hang(S, *[cb.band(q[j], side, hw=.030, twist=tw, buckle=.034) for q, side, tw in STRAPS], cb.band(CABLE[j], cam.r, hw=0., th=0., ro=.011, mat=cb.CABLE))
    p, power = V(0, 0, 0) + TEAR, 0.
    for q, much in zip(SPIT, (1., 1.1, .42)):
        x, y = q.light(t); y *= much
        if y > power: p, power = x, y
    lights = [light(0, (.25, -.8, .5), .45, -1), light(1, TEAR * .7 + p * .3 - cam.f * .10, 4.6 * min(power / 3., 1.) ** .8, 14 if power > .45 else 13, .9), light(1, L, 1.3 * on, 15)]
    ch = mx(math.cos(math.radians(BEAM)), -1.01, out)
    def gate(k, X, Y, Z):
        if k == 2: return cb.spot(X, Y, Z, L, A, ch, .003, STILL) / (1 + ((X - L[0]) ** 2 + (Y - L[1]) ** 2 + (Z - L[2]) ** 2).astype(np.float32) / 2.6 ** 2)
        if k == 1: q = lights[1][1:4]; return (1 / (1 + ((X - q[0]) ** 2 + (Y - q[1]) ** 2 + (Z - q[2]) ** 2) / 1.0 ** 2)).astype(np.float32)
        return np.ones_like(X)
    if tl > cue('lamp_lifted') + .26: S[cb.GLOW:cb.GLOW + 3] = L; S[cb.HEADP] = 1                      # (as long as it is behind the drum's glass, the glass is what shines)
    arm = their_hand(tl, L, A)
    if arm is not None: S[cb.ARMAT:cb.ARMAT + 3] = arm; S[cb.HEADP + 1] = 1
    s = cb.stage(cam, w, h, S, lights, gate, amb=.15, near=.3, far=12., raw=True); M, T, Fam, Z, F = s.M, s.T, s.Fam, s.Z.copy(), s.A[0].copy()
    g = M == cb.LAMPG; q = np.linalg.norm(cam.eye + burin.rays(cam, w, h)[g] * Z[g][:, None] - L, axis=1); T[g] = np.clip(1.35 - q / .55, 0, 1) * on; F[g] = q * 60; cb.outside(cam.row(), M, T, F, Z, cb.LEAVES, L - A * .1 + V(0, -.2, 0), 1.7 * on + 1e-3)
    q = M == cb.ORANGES; T[q] = np.maximum(T[q], .60 * on); Fam[q] = 2                                 # their sleeve is orange whatever the light does: that is who it is
    if on > 0:
        B, G, D_ = cb.shaft(w // 2, h // 2, cam.row(), Z[::2, ::2].copy(), L, V(0, 1, 0) if out > .5 else A, ch, -9., mx(cb.RF - .9, cb.RF, out), SEAT3[1] - .10, 96, STILL); G = fan(cam, w // 2, h // 2, L); B = B / (1 + ((D_ - 9.) / 1.9) ** 2); B, G = [cv2.resize(q, (w, h), interpolation=cv2.INTER_LINEAR) for q in (B, G)]
        if out > .3: B[cam.eye[1] + burin.rays(cam, w, h)[..., 1] * np.minimum(Z, 99.) < cb.RF - .02] = 0                                                              # the lamp is out there now: no rays between us and what is outside
        B[cam.eye[1] + burin.rays(cam, w, h)[..., 1] * np.minimum(Z, 99.) > SEAT3[1] - .13] = 0; q = B * on > .03; T[q & (M == cb.PLANE)] = (round(2 * on) + .01) / 4; flat(M, T, Fam, q & (M >= 0) & (Fam == 2) & (M != cb.LAMPG) & (M != cb.PLANE), GOLD3)
    im = cb.ink(M, T, Fam, F, pitch(H) * SS, GOLD3); im[M < 0] = LIN[0]
    if on > 0: cb.rule(im, B, G, .62 * on, .60, pitch(H) * SS, 15, LIN)
    for q in SPIT: q.draw(im, Z, cam, t)
    k = max((s for s in STEPS if t >= s - 1e-6), default=-9.); f_ = int((t - k) * 24 + .5); return jolt(burin.down(im, SS), 0., (.0050, -.0032, .0018, -.0008)[f_] if f_ < 4 else 0.)
if __name__ == '__main__' and sys.argv[1:2] == ['bake']:
    import time; a = time.time()
    for f, t in ((T3, 1.), (H1, 1.), (Y2, 1.5), (H6, 1.5), (C1, 2.4), (K3, .2), (D3, 1.8)): f(t, 320, 180); print(f.__name__, 'ready', f'{time.time() - a:.0f} s')
