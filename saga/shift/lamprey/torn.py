"""THE TUG WITH AN ENGINE TORN OFF, and that engine. A copy of ../tunnel/tkit.py (22 December), itself a copy of ../yard/ykit.py, so everything they do is here too, under the same names. New: three things.

    import torn as Y, tugx as T                                              (saga/shift/lamprey, .../yard on sys.path)
    Y.torn(at, R, A, hot=1.)       the tug as C4 leaves it: the pod on ITS RIGHT is gone (y < 0: the side a camera sees when it travels towards screen right). A ragged stump and three bent pipes are left; hot: 1 the break glows E, 0 it is cold
    Y.limb(at, R, A)               the pod by itself. at: its middle. While it is still on the tug that is Y.limb_at(tug_at, tug_R)
    Y.stump(tug_at, tug_R)         where the sparks come from, and the way they fly (out and back)
    Y.fire(img, Z, cam, at, R, amt, L, t, skip)     the engines alight: tongues of E with a hard edge, laid into a LINEAR picture before the tug, which then stands in front of them. L: metres; t: seconds (they lick on twos); skip=(3,) once the pod is gone
    Y.tongue(img, Z, cam, p, d, w, L, reg, wag)     one such flame by itself

What follows is the kit's own page. (The tug's orange paint is kept dark: down here only what shines is orange.)

How the yard is drawn, and how anybody can put the tug into a picture. A picture is a list of separate things, each with its own axes; each is looked for only in its own window of the page.
From ../../designs/round2/field/kit.py (imported, not changed): the six families of cargo, the gantry, the train, the engraver, the beam. New here: the tug of the film, the load by itself, the small figure,
a lid that cuts the lamp's beam, tanks that shine, a sunset on the edge of a planet, and `layer`/`over`.

TO PUT THE TUG IN YOUR PICTURE
    import ykit as Y, tugx as T                                    (put saga/shift/yard on sys.path first)
    A = T.state(hood=.3, tanks=(1, 1, 0)); R = Y.turn(yaw, pitch, roll)      # degrees; rows are the tug's x (nose), y (left), z axes in the world. Or any three perpendicular unit rows of your own
    things = [Y.tug(at, R, A), Y.figure(at, R, P)]                           # P = props.stance(at=T.STAND, yaw=T.FACE, ...) in the tug's axes; leave it out if nobody is on the roof
    L = [Y.sun(dir_towards_light, power, cls), Y.lamp_of(at, R, A, power=1.9, reach=30, half=9, soft=10), *Y.tank_lights(at, R, A)]
    img = Y.over(img, cam, things, L)                                        # img: (H, W, 3), uint8 or linear float; cam: burin.Cam in metres. Same type comes back
    img = Y.over(..., Z=depth)                                               # depth (H, W): metres along the ray; what is nearer than the tug hides it
    rgb, a, z = Y.layer(things, cam, L, W, H)                                # or do it yourself: linear colour times cover, cover 0..1, depth (1e9 where there is nothing)
    amb: tone where no light falls. casters=False: things shade only themselves. haze: metres in which tone falls by e. scale: metres in one of your units, if you do not work in metres
    cls: the register a light's last step prints (15 their lamp, 14 the tanks, 13 magenta, 12 blue, -1 the thing's own)
    Y.loose(at, R, A)  the load let go;   Y.beamlines(...), Y.lamp(...)  the beam's ruled lines and the engraved rings round the lamp, laid on afterwards at any size"""
import sys, os, math, pathlib, importlib.util
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[2]
for _p in (str(ROOT / 'saga'), str(HERE.parent / 'common'), str(HERE.parent / 'yard'), str(HERE)):
    if _p not in sys.path: sys.path.insert(0, _p)
import numpy as np, cv2, numba
from numba import njit, prange
os.environ.setdefault('NUMBA_NUM_THREADS', str(numba.config.NUMBA_NUM_THREADS))
import burin, tugx as T, props
from burin import Cam, ln, clamp, smin, smax, box, cyl, cap, h2, vn, LIN
def _by_path(name, p):
    if name in sys.modules: return sys.modules[name]
    keep, had = list(sys.path), sys.modules.get('tug'); s = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); sys.path[:] = keep
    if had is None: sys.modules.pop('tug', None)
    else: sys.modules['tug'] = had
    return m
K0 = _by_path('field_kit', ROOT / 'saga/designs/round2/field/kit.py')
from field_kit import DRUM, TANKS, POD, SLAB, NET, PIPES, GANTRY, SPINE, LINE, ENGINE, STEEL, RETRO, DISC, CORD, C0, C1, C2, C3, C4, PLANET, STAR, HP, HE, HQ, HD, LIT, cargo, cargo_phase, gantry, spine, engine, turn, toward, windows, cut, planet, project, beamlines, lamp, hyp, sm
WIP = ROOT / 'out/shift/wip/tunnel'; WIP.mkdir(parents=True, exist_ok=True)
TUGX, LOADX, MINI, BENT, TORN, LIMB = 20, 21, 22, 23, 24, 25; XM = 40; NM = 80; Q0 = 16; NQ = 60                                      # what is new: kinds, and where tugx's materials start
R = np.zeros((NM, 8), np.int64); NR = np.full(NM, 2, np.int64); OWN = np.zeros(NM, np.int64); GLOW = np.zeros(NM, np.int64); CAPT = np.full(NM, 9.)
R[:40], NR[:40], OWN[:40], GLOW[:40], CAPT[:40] = K0.R, K0.NR, K0.OWN, K0.GLOW, K0.CAPT
_r, _n, _o = T.tables(40); R[XM:], NR[XM:], OWN[XM:] = _r, _n, _o
for _k, _v in T.CAP.items(): CAPT[XM + _k] = _v
for _k in (T.MINI0 + props.SLEEVE, T.MINI0 + props.CLOTH, T.MINI0 + props.SNOUT): CAPT[XM + _k] = .8
for _k in (T.PATCH, T.ARM): R[XM + _k] = [0, 1, 2, 8, 9, 0, 0, 0]; NR[XM + _k] = 5
@njit(fastmath=True)
def bent(x, y, z, q):
    """props.load, metres, long axis x; q as for tugx, and q[14] 0..1 how far the bay at its -x end has been bent open, q[15] to which side (radians round x). The ball in it has a bite out of it"""
    ax = abs(x); k = clamp(math.floor(x / 3.7 + .5), -1., 1.); r = math.hypot(y, z); b = q[14]
    if max(ax - 7.1, r - 3.2) > 3.6: return max(ax - 7.1, r - 3.2) - 2.6 * b, T.STEEL
    d = ln(x - k * 3.7, y, z) - 1.82; m = T.TANK1 + int(k); g = 1.; tw = 0.
    if b > 0 and k < -.5: d = max(d, 1.25 * b - ln(x + 4.6, y - 1.5 * math.cos(q[15]), z - 1.5 * math.sin(q[15])))
    if b > 0 and x < -2.05:
        u = min((-2.05 - x) / 3.5, 1.5); w = b * u ** 1.6 * (.62 + .60 * math.cos(math.atan2(z, y) - q[15]) + .22 * math.sin(3 * math.atan2(z, y) + 1.)); g = 1 + max(w, -.3); y /= g; z /= g; x += .9 * b * u * u * (1 if y > 0 else -.4); ax = abs(x); r = math.hypot(y, z)
    t = max(r - .5, ax - (5.6 if x > 0 or b <= 0 else 1.9)); e = math.hypot(abs(y) - 1.72, abs(z) - 1.72) - .19; t = min(t, max(e, ax - 5.7)); s = max(abs(y), abs(z))
    v = ax - clamp(math.floor(ax / 3.7), 0., 1.) * 3.7 - 1.85; t = min(t, max(abs(s - 1.72) - .16, abs(v) - .17))
    if x > 0 or b <= 0 or y > -.3: t = min(t, max(abs(s - 1.72) - .19, abs(ax - 5.55) - .2))
    if x > 0 or b <= 0:
        t = min(t, max(math.hypot((abs(y) - abs(z)) * .7071, ax - 5.55) - .17, s - 1.8)); t = min(t, max(r - .34, ax - 6.9)); t = min(t, max(r - .95, abs(ax - 6.75) - .15))
    if b > 0 and x < -2.05: t *= .55
    return (t, T.STEEL) if t < d else (d, m)
LIMB_AT = (-5.4, -5.15, 2.55)                                                                                     # the middle of the pod that goes, in the tug's axes
@njit(fastmath=True)
def bite(x, y, z):
    """what is torn away: < 0 inside. Its inner side is ragged"""
    return box(x + 5.4, y + 5.15, z - 2.55, 3.1, 1.95 + .16 * math.sin(x * 5.1 + z * 3.) + .12 * math.sin(z * 7.7 - x * 2.), 1.75, .05)
@njit(fastmath=True)
def torn_(x, y, z, q):
    d, m = T.tugx(x, y, z, q)
    if y > -2. or x > -1.5: return d, m
    c = -bite(x, y, z)
    if c > d: d = c * .8; m = T.GLASS if q[14] > .5 else T.DARK
    t = min(cap(x, y, z, -5.9, -2.7, 1.5, -6.5, -3.9, 1.9, .10, .08), cap(x, y, z, -6.5, -3.9, 1.9, -6.3, -4.4, 1.2, .08, .06)); t = min(t, min(cap(x, y, z, -5.3, -2.8, 1.9, -4.9, -3.7, 2.7, .09, .07), cap(x, y, z, -4.9, -3.7, 2.7, -5.2, -4.3, 3.1, .07, .05))); t = min(t, cap(x, y, z, -5.7, -2.9, 1.7, -5.6, -4.1, 1.9, .13, .05))
    return (t, T.CASE) if t < d else (d, m)
@njit(fastmath=True)
def field(kind, x, y, z, q):
    if kind < 10: return cargo(kind, x, y, z, q[0])
    if kind == TUGX: d, m = T.tugx(x, y, z, q); return d, XM + m
    if kind == LOADX: d, m = T.loose(x, y, z, q); return d, XM + m
    if kind == BENT: d, m = bent(x, y, z, q); return d, XM + m
    if kind == TORN: d, m = torn_(x, y, z, q); return d, XM + m
    if kind == LIMB:
        x += LIMB_AT[0]; y += LIMB_AT[1]; z += LIMB_AT[2]; c = bite(x, y, z)
        if c > 1.: return c, XM + T.POD
        d, m = T.tugx(x, y, z, q); return (c, XM + T.DARK) if c > d else (d, XM + m)
    if kind == MINI: d, m = props.mini(x, y, z, q); return d, XM + T.MINI0 + m
    if kind == GANTRY: return gantry(x, y, z, q)
    if kind == SPINE: return spine(x, y, z, q)
    if kind == ENGINE: return engine(x, y, z, q)
    if kind == LINE:
        u = clamp(x / q[0], -1., 1.); e = 1 - u * u; d = ln(max(abs(x) - q[0], 0.), y - q[1] * e * math.cos(u * q[3] + q[4]), z - q[2] * e * math.sin(u * q[3] * 1.3 + q[4] * 2)); return (d - .10) * .62, CORD
    return 1e9, 0
@njit(fastmath=True)
def phase(kind, x, y, z, nx, ny, nz, m, q):
    if kind < 10: return cargo_phase(kind, x, y, z, nx, ny, nz, m, q[0])
    if kind == TUGX or kind == TORN or kind == LIMB: return T.phase(x, y, z, nx, ny, nz, m - XM)
    if kind == LOADX or kind == BENT: return x * 3.4
    if kind == MINI: return z * 22. + x * 4.
    if kind == GANTRY: return x * 2.2 + z * .9 if m != HP else z * 3.
    if kind == ENGINE:
        if m == HP or m == HE or m == HQ: return z * 1.7 + .1 * x if abs(nz) < .75 else y * 1.7
        return z * 2 + x * .8
    return x * 3
@njit(fastmath=True)
def shine(kind, m, x, y, z, vx, vy, vz, q):
    if kind == TUGX or kind == TORN: return T.shine(m - XM, x, y, z, vx, vy, vz, q)
    if kind == LOADX or kind == BENT: return T.loose_shine(m - XM, x, y, z, vx, vy, vz, q)
    if kind == MINI: return 1. if m == XM + T.MINI0 + 13 else -1.
    return -1.
# ------------------------------------------------------------------ a thing: kind, where, its axes (rows), a radius that holds it, fade, up to sixty numbers of its own
RAD = {TUGX: 13.4, LOADX: 7.9, MINI: 1.35, BENT: 9., TORN: 13.4, LIMB: 3.9}
def thing(kind, at, rot=None, q=(), rad=None, fade=1.):
    M = np.eye(3) if rot is None else np.array(rot, float); M[0] /= np.linalg.norm(M[0]); M[1] -= M[0] * (M[1] @ M[0]); M[1] /= np.linalg.norm(M[1]); M[2] = np.cross(M[0], M[1])      # a far thing whose axes are a degree out of true is missed altogether
    v = np.zeros(Q0 + NQ); v[0] = kind; v[1:4] = at; v[4:13] = M.ravel(); v[13] = rad or RAD.get(kind, 7.8); v[14] = fade; v[Q0:Q0 + len(q)] = q; return v
def tug(at, rot, A, fade=1., scale=1.): return thing(TUGX, at, rot, A, fade=fade)
def loose(at, rot, A, fade=1.): return thing(LOADX, at, rot, A, fade=fade)
def load_(at, rot, A, bend=0., side=.9, fade=1.): return thing(BENT, at, rot, [*A, bend, side], fade=fade)
def torn(at, rot, A, hot=0., fade=1.): return thing(TORN, at, rot, [*A, hot], fade=fade)
def limb(at, rot, A, fade=1.): return thing(LIMB, at, rot, A, fade=fade)
def limb_at(tug_at, tug_rot): return np.array(tug_at, float) + np.array(LIMB_AT) @ np.asarray(tug_rot, float)
def stump(tug_at, tug_rot): r = np.asarray(tug_rot, float); return np.array(tug_at, float) + np.array((-5.7, -3.5, 1.9)) @ r, np.array((-.75, -.62, .22)) @ r
NOZZLES = [((-9.4, 1.65, -.4), 2.3, 1.), ((-9.4, -1.65, -.4), 2.3, .94), ((-7.7, 5.5, 2.5), 1.9, .62), ((-7.7, -5.5, 2.5), 1.5, .55)]                    # where its engines blow: the two that push, and the two pods. (place, width, share of the length)
def tongue(img, Z, cam, p, d, w, L, reg=14, wag=0., n=16):
    """a flame with a hard edge: it leaves p along d, w metres wide, and is L long. wag: where it is in its flicker. Draw it before the tug, which then stands in front of it"""
    h_, w_ = img.shape[:2]; f = w_ * cam.mm / 36; s = np.linspace(0, 1, n); d = np.array(d, float); d /= np.linalg.norm(d); p = np.array(p, float); side = np.cross(d, cam.f); l = np.linalg.norm(side); side = side / l if l > .05 else cam.r; q = p + np.outer(s * L, d) + np.outer(np.sin(s * 5.2 + wag) * .16 * w * s, side); D = (q - cam.eye) @ cam.f
    if D.min() < .5 or L <= 0: return
    r = .5 * w * (1 + .22 * np.sin(np.pi * np.minimum(s * 2.2, 1))) * (1 - s) ** .62 * f / D; X = np.stack([w_ / 2 + f * ((q - cam.eye) @ cam.r) / D, h_ / 2 - f * ((q - cam.eye) @ cam.u) / D], 1); m = np.zeros((h_, w_), np.uint8); a = np.linspace(0, 2 * math.pi, 17)[:-1]; ring = np.stack([np.cos(a), np.sin(a)], 1)
    if not (np.isfinite(X).all() and (np.abs(X) < 1e5).all()): return
    for i in range(n - 1): cv2.fillConvexPoly(m, np.round(cv2.convexHull(np.vstack([X[i] + ring * r[i], X[i + 1] + ring * r[i + 1]]).astype(np.float32)) * 16).astype(np.int32), 255, cv2.LINE_AA, 4)
    j, i = np.nonzero(m)
    if Z is not None: k = Z[j, i] > np.linalg.norm(p - cam.eye); j, i = j[k], i[k]
    a = (m[j, i] / 255.)[:, None].astype(np.float32); img[j, i] = img[j, i] * (1 - a) + LIN[reg] * a
def fire(img, Z, cam, at, rot, amt=1., L=15., t=0., skip=()):
    """the engines alight, amt 0..1; L: how long the longest is, metres"""
    r = np.asarray(rot, float)
    for k, (p, w, l) in enumerate(NOZZLES):
        if k in skip or amt <= 0: continue
        b = math.floor(t * 12); u = math.sin(b * 12.9898 + k * 78.233) * 43758.5453; tongue(img, Z, cam, np.array(at, float) + np.array(p) @ r, -r[0], w * (.7 + .3 * amt), L * l * amt * (.86 + .28 * (u - math.floor(u))), wag=b * 2.1 + k)
def cord(a, b, sag=.25, fade=1.):
    """a line from a to b, metres"""
    a, b = np.array(a, float), np.array(b, float); n = np.linalg.norm(b - a); x = (b - a) / n; y = np.cross((0, 0, 1), x); y /= np.linalg.norm(y); return thing(LINE, (a + b) / 2, np.array([x, y, np.cross(x, y)]), (n / 2, 0., -sag, 0., math.pi / 4), n / 2 + .6, fade)
def figure(tug_at, tug_rot, P, fade=1.):
    """somebody standing on the tug: P from props.stance, in the tug's axes. (For somebody in the world: tug_at = (0, 0, 0), tug_rot = np.eye(3))"""
    c = P[:3] + np.array([0, 0, .95]); q = P.copy(); q[:3] = (0, 0, -.95); return thing(MINI, np.array(tug_at, float) + c @ np.asarray(tug_rot, float), tug_rot, q, fade=fade)
def held(tug_at, tug_rot): X, Y, Z = np.asarray(tug_rot, float); return np.array(tug_at, float) + X * T.LOAD[0] + Z * T.LOAD[2], np.array([Y, -X, Z])                                                   # where the load is, and its axes, while it is in the hands
@njit(parallel=True, fastmath=True)
def _find(O, B, C, W, H, eps):
    I = np.full((H, W), -1, np.int32); Z = np.full((H, W), 1e9, np.float32); N = O.shape[0]
    for j in prange(H):
        for n in range(N):
            if j < B[n, 1] or j >= B[n, 3]: continue
            o = O[n]; kind = int(o[0]); rr = o[13]; wx, wy, wz = C[0] - o[1], C[1] - o[2], C[2] - o[3]; q = o[Q0:]
            ex, ey, ez = o[4] * wx + o[5] * wy + o[6] * wz, o[7] * wx + o[8] * wy + o[9] * wz, o[10] * wx + o[11] * wy + o[12] * wz
            for i in range(int(B[n, 0]), int(B[n, 2])):
                sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W
                dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
                l = ln(dx, dy, dz); dx /= l; dy /= l; dz /= l
                vx, vy, vz = o[4] * dx + o[5] * dy + o[6] * dz, o[7] * dx + o[8] * dy + o[9] * dz, o[10] * dx + o[11] * dy + o[12] * dz
                b = ex * vx + ey * vy + ez * vz; c = ex * ex + ey * ey + ez * ez - rr * rr; D = b * b - c
                if D <= 0: continue
                D = math.sqrt(D); t = max(-b - D, .05); end = min(-b + D, float(Z[j, i]))
                for _ in range(260):
                    if t > end: break
                    d, m = field(kind, ex + vx * t, ey + vy * t, ez + vz * t, q)
                    if d < eps * t + 1e-4:
                        Z[j, i] = t; I[j, i] = n; break
                    t += d * .88
    return I, Z
@njit(fastmath=True)
def blocked(O, n0, N, wx, wy, wz, lx, ly, lz, D, e, near, self_only):
    for k in range(N):
        n = n0 if k == 0 else (k - 1 if k - 1 < n0 else k)
        if n >= N or (self_only and n != n0): continue
        o = O[n]; ax, ay, az = wx - o[1], wy - o[2], wz - o[3]; b = ax * lx + ay * ly + az * lz; c = ax * ax + ay * ay + az * az - o[13] * o[13]; q = b * b - c
        if q <= 0: continue
        q = math.sqrt(q); s = max(-b - q, 4 * e); end = min(-b + q, D - near)
        if s >= end: continue
        ex, ey, ez = o[4] * ax + o[5] * ay + o[6] * az, o[7] * ax + o[8] * ay + o[9] * az, o[10] * ax + o[11] * ay + o[12] * az
        vx, vy, vz = o[4] * lx + o[5] * ly + o[6] * lz, o[7] * lx + o[8] * ly + o[9] * lz, o[10] * lx + o[11] * ly + o[12] * lz
        for _ in range(120):
            if s > end: break
            d, m = field(int(o[0]), ex + vx * s, ey + vy * s, ez + vz * s, o[Q0:])
            if d < .004 + e * .3: return True
            s += max(d * .9, .01 + e)
    return False
@njit(parallel=True, fastmath=True)
def _light(O, I, Z, C, W, H, eps, L, amb, haze, casters, capt, glow, ao):
    """L rows: 0 sun (direction toward it) or 1 lamp; x y z; power; class; reach; aim xyz; cos inner; cos outer; near; the lamp's up xyz; the sine above which nothing leaves it (2: no lid); a kind, if it is for that kind of thing only"""
    M = np.full((H, W), -1, np.int16); T_ = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); K = np.full((H, W), -1, np.int8); N = O.shape[0]
    for j in prange(H):
        for i in range(W):
            n = I[j, i]
            if n < 0: continue
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; t = float(Z[j, i])
            dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; l = ln(dx, dy, dz); dx /= l; dy /= l; dz /= l
            wx, wy, wz = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; o = O[n]; kind = int(o[0]); q = o[Q0:]; ax, ay, az = wx - o[1], wy - o[2], wz - o[3]
            x, y, z = o[4] * ax + o[5] * ay + o[6] * az, o[7] * ax + o[8] * ay + o[9] * az, o[10] * ax + o[11] * ay + o[12] * az; e = max(4e-3, t * eps * 1.2)
            m = field(kind, x, y, z, q)[1]
            a = field(kind, x + e, y - e, z - e, q)[0]; b = field(kind, x - e, y - e, z + e, q)[0]; c = field(kind, x - e, y + e, z - e, q)[0]; g = field(kind, x + e, y + e, z + e, q)[0]
            u, v, w = a - b - c + g, -a - b + c + g, -a + b - c + g; l = ln(u, v, w) + 1e-12; u /= l; v /= l; w /= l
            nx, ny, nz = o[4] * u + o[7] * v + o[10] * w, o[5] * u + o[8] * v + o[11] * w, o[6] * u + o[9] * v + o[12] * w
            oc = 0.; k = 1.; ah = ao * (.18 if kind == MINI else 1.)
            for h in range(1, 5):
                hh = ah * h; oc += max(hh - field(kind, x + u * hh, y + v * hh, z + w * hh, q)[0], 0.) / hh * k; k *= .6
            occ = clamp(1 - .45 * oc, .15, 1.); fade = math.exp(-t / haze) * o[14]; tone = amb * occ * fade; best = 0.; cls = -1; kept = 0.
            for l_ in range(L.shape[0]):
                p = L[l_]
                if p[4] <= 0 or (p[17] > 0 and p[17] != kind): continue
                if p[0] == 0: lx, ly, lz, D = p[1], p[2], p[3], 3000.; at = fade
                else:
                    lx, ly, lz = p[1] - wx, p[2] - wy, p[3] - wz; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D; reach = p[6] * (3.2 if m == RETRO else 1.)
                    at = 1. / (1. + (D / reach) ** 2); co = -(lx * p[7] + ly * p[8] + lz * p[9])
                    if co < p[11]: continue
                    s = clamp((co - p[11]) / (p[10] - p[11]), 0., 1.); at *= s * s * (3 - 2 * s)
                    if p[16] < 1.5:
                        s = clamp((p[16] + (lx * p[13] + ly * p[14] + lz * p[15])) / .012 + .5, 0., 1.); at *= s
                        if s <= 0: continue
                nl = nx * lx + ny * ly + nz * lz
                if m == RETRO and p[0] == 1: nl = max(nl, .75)
                if nl <= 0: continue
                s = p[4] * at * nl
                if s < .01: continue
                if blocked(O, n, N, wx + nx * e * 3, wy + ny * e * 3, wz + nz * e * 3, lx, ly, lz, D, e, p[12], casters == 0): continue
                s *= .5 + .5 * occ
                if p[5] == 15: kept += s; continue
                tone += s
                if s > best: best = s; cls = int(p[5])
            tone = min(tone, capt[m]) + kept                                                       # what the kept light adds is the last thing cut, so its pool has an engraved edge
            if kept > .004: cls = 15
            elif best < .3 * tone: cls = -1
            if glow[m]: tone = 1.
            elif kind >= TUGX:
                s = shine(kind, m, x, y, z, o[4] * dx + o[5] * dy + o[6] * dz, o[7] * dx + o[8] * dy + o[9] * dz, o[10] * dx + o[11] * dy + o[12] * dz, q)
                if s >= 0: tone = max(min(tone, capt[m]), s); cls = -1
            M[j, i] = m; T_[j, i] = tone; K[j, i] = cls; F[j, i] = phase(kind, x, y, z, u, v, w, m, q)
    return M, T_, F, K
# ------------------------------------------------------------------ lights
def sun(d, power, cls=10, only=0): d = np.array(d, float); d /= np.linalg.norm(d); return [0, *d, power, cls, 1., 0, 0, 0, 0, 0, 0., 0, 0, 0, 2., only]
def lampl(at, aim, power, reach, half=14., soft=7., cls=15, near=.7, up=(0, 0, 1), top=None):
    a = np.array(aim, float); a /= np.linalg.norm(a); return [1, *at, power, cls, reach, *a, math.cos(math.radians(min(half, 180.))), math.cos(math.radians(min(half + soft, 180.))) - 1e-6, near, *up, 2. if top is None else math.sin(math.radians(top)), 0]
def glow_at(at, power, reach, cls=14, near=.7): return lampl(at, (0, 0, -1), power, reach, 180., 0., cls, near)[:10] + [-1.5, -2., near, 0, 0, 1, 2., 0]
def lamp_of(at, rot, A, power=1.9, reach=30., half=9., soft=10., near=T.NEAR):
    """the tug's own lamp as it stands: where it points, how far the lid is down, whether the hand lamp is in it"""
    f, u, _ = T.lamp_axes(A[T.YAW], A[T.PITCH]); rot = np.asarray(rot, float); e = T.edge(A[T.LID]) / T.MOUTH; return lampl(T.lamp_at(at, rot), f @ rot, power * A[T.LIT], reach, half, soft, 15, near, u @ rot, None if e >= 1 else (half + soft) * max(e, -1.))
def tank_lights(at, rot, A, power=.55, reach=5., loose_=False):
    """the light of the tanks that are on, E"""
    at, rot = np.array(at, float), np.asarray(rot, float)
    if not loose_: at, rot = held(at, rot)
    return [glow_at(at + rot[0] * 3.7 * (k - 1), power * A[T.T0 + k], reach, 14, 1.95) for k in range(3) if A[T.T0 + k] > 0]
# ------------------------------------------------------------------ pictures
def _raw(things, cam, L, w, h, amb, haze, casters, pitch, lines_from, ao, px):
    O = np.array(things) if len(things) else np.zeros((0, Q0 + NQ)); C = cam.row(); B, S = windows(O, cam, w, h); keep = (B[:, 2] > B[:, 0]) & (B[:, 3] > B[:, 1])
    if not casters: O, B, S = O[keep], B[keep], S[keep]
    eps = .45 / cam.mm * 36 / w; I, Z = _find(O, B, C, w, h, eps); M, T_, F, K = _light(O, I, Z, C, w, h, eps, np.array(L, float), amb, haze, int(casters), CAPT, GLOW, ao)
    size = S * np.array([o[13] for o in O]) / px if len(O) else np.zeros(1); pit = np.where(size < lines_from, 0., np.clip(size / 14., 3.4, pitch)) * px; P = np.where(I >= 0, pit[np.maximum(I, 0)] if len(O) else 0., pitch * 1.5 * px).astype(np.float32)
    return I, Z, M, T_, F, K, P
def layer(things, cam, L, W, H, ss=2, amb=.05, haze=1e6, casters=True, pitch=6.5, lines_from=26., ao=.22):
    """(colour times cover, cover, depth) at the size of the page, linear. pitch: engraved lines, in pixels of a page 1920 wide"""
    w, h = W * ss, H * ss; I, Z, M, T_, F, K, P = _raw(things, cam, L, w, h, amb, haze, casters, pitch, lines_from, ao, w / 1920); im = cut(M, T_, F, K, P, R, NR, OWN, .08, LIN); a = (I >= 0).astype(np.float32); im *= a[..., None]
    f = lambda q: q.reshape(H, ss, W, ss, -1).mean((1, 3)); return f(im), f(a)[..., 0], Z.reshape(H, ss, W, ss).min((1, 3))
def to_lin(img): x = np.asarray(img, np.float32) / 255; return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4).astype(np.float32)
def over(img, cam, things, L, Z=None, halo=0., **kw):
    """lay the things over a picture. halo: pixels (of 1920) of dark round them, to lift them off what is behind"""
    u8 = img.dtype == np.uint8; H, W = img.shape[:2]; base = to_lin(img) if u8 else img; rgb, a, z = layer(things, cam, L, W, H, **kw)
    if Z is not None: k = (Z > z).astype(np.float32); rgb, a = rgb * k[..., None], a * k
    if halo > 0: r = max(1, round(halo * W / 1920)); b = cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)); base = base * (1 - b[..., None]) + LIN[0] * b[..., None]
    out = base * (1 - a[..., None]) + rgb; return burin.down(out, 1) if u8 else out
def draw(things, cam, L, W, H, ss=2, amb=.05, haze=1e6, casters=True, behind=None, pitch=6.5, lines_from=26., after=None, ao=.22, raw=False):
    """a whole picture. behind(M, T, F, K, C): fills what is a long way off (see far.py); after(img, Z, w, h): lays the beam and the rings on"""
    w, h = W * ss, H * ss; I, Z, M, T_, F, K, P = _raw(things, cam, L, w, h, amb, haze, casters, pitch, lines_from, ao, w / 1920)
    if behind: behind(M, T_, F, K, cam.row())
    img = cut(M, T_, F, K, P, R, NR, OWN, .08, LIN)
    if after: after(*(img, Z, w, h, I)[:after.__code__.co_argcount])
    return img if raw else burin.down(img, ss)
@njit(parallel=True, fastmath=True)
def _rim(img, Z, sx, sy, a, b, gap, far, ca, cb, I, only):
    H, W = Z.shape
    for j in prange(H):
        for i in range(W):
            z = Z[j, i]
            if z > far or (only >= 0 and I[j, i] != only): continue
            dx, dy = sx - i, sy - j; l = math.sqrt(dx * dx + dy * dy) + 1e-6; dx /= l; dy /= l; k = 1.
            while k <= b + 1:
                u, v = int(i + dx * k + .5), int(j + dy * k + .5)
                if u < 0 or v < 0 or u >= W or v >= H: break
                if Z[v, u] > z + gap:
                    if k <= a:
                        for c in range(3): img[j, i, c] = ca[c]
                    else:
                        f = clamp(b + 1 - k, 0., 1.)
                        for c in range(3): img[j, i, c] = img[j, i, c] * (1 - f) + cb[c] * f
                    break
                k += 1.
def rim(img, Z, at, wide=2.6, inner=1.6, gap=1., far=1e8, regs=(14, 13), I=None, only=-1):
    """a hard edge of light on whatever stands between us and something bright low in the sky: a line along every outline that faces `at` (a place on the page, pixels of a 1920 frame), `wide` of the first register and then
    `inner` of the second. gap: how much farther off the next thing must be, metres. I, only: for one thing alone (its place in the list; `after` may take I as a fifth argument). Call it from `after`"""
    k = Z.shape[1] / 1920; _rim(img, Z, at[0] * k, at[1] * k, wide * k, (wide + inner) * k, gap, far, LIN[regs[0]], LIN[regs[1]], np.zeros((1, 1), np.int32) if I is None else I, only)
def save(name, img): cv2.imwrite(str(WIP / f'{name}.png'), img[..., ::-1])
