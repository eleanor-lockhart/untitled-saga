"""How the yard is drawn, and how anybody can put the tug into a picture. A picture is a list of separate things, each with its own axes; each is looked for only in its own window of the page.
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
    Y.loose(at, R, A)  the load let go;   Y.fan(...), Y.lamp(...)  the beam's ruled lines and the engraved rings round the lamp, laid on afterwards at any size. Y.rim(...) a hard edge of light along outlines"""
import sys, os, math, pathlib, importlib.util
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[2]
for _p in (str(ROOT / 'saga'), str(HERE.parent / 'common'), str(HERE)):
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
WIP = ROOT / 'out/shift/wip/yard'; WIP.mkdir(parents=True, exist_ok=True)
TUGX, LOADX, MINI = 20, 21, 22; XM = 40; NM = 80; Q0 = 16; NQ = 60                                      # what is new: kinds, and where tugx's materials start
R = np.zeros((NM, 8), np.int64); NR = np.full(NM, 2, np.int64); OWN = np.zeros(NM, np.int64); GLOW = np.zeros(NM, np.int64); CAPT = np.full(NM, 9.)
R[:40], NR[:40], OWN[:40], GLOW[:40], CAPT[:40] = K0.R, K0.NR, K0.OWN, K0.GLOW, K0.CAPT
_r, _n, _o = T.tables(40); R[XM:], NR[XM:], OWN[XM:] = _r, _n, _o
for _k, _v in T.CAP.items(): CAPT[XM + _k] = _v
for _k in (T.MINI0 + props.SLEEVE, T.MINI0 + props.CLOTH, T.MINI0 + props.SNOUT): CAPT[XM + _k] = .8
@njit(fastmath=True)
def field(kind, x, y, z, q):
    if kind < 10: return cargo(kind, x, y, z, q[0])
    if kind == TUGX: d, m = T.tugx(x, y, z, q); return d, XM + m
    if kind == LOADX: d, m = T.loose(x, y, z, q); return d, XM + m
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
    if kind == TUGX: return T.phase(x, y, z, nx, ny, nz, m - XM)
    if kind == LOADX: return x * 3.4
    if kind == MINI: return z * 22. + x * 4.
    if kind == GANTRY: return x * 2.2 + z * .9 if m != HP else z * 3.
    if kind == ENGINE:
        if m == HP or m == HE or m == HQ: return z * 1.7 + .1 * x if abs(nz) < .75 else y * 1.7
        return z * 2 + x * .8
    return x * 3
@njit(fastmath=True)
def shine(kind, m, x, y, z, vx, vy, vz, q):
    if kind == TUGX: return T.shine(m - XM, x, y, z, vx, vy, vz, q)
    if kind == LOADX: return T.loose_shine(m - XM, x, y, z, vx, vy, vz, q)
    if kind == MINI: return 1. if m == XM + T.MINI0 + 13 else -1.
    return -1.
# ------------------------------------------------------------------ a thing: kind, where, its axes (rows), a radius that holds it, fade, up to sixty numbers of its own
RAD = {TUGX: 13.4, LOADX: 7.9, MINI: 1.35}
def thing(kind, at, rot=None, q=(), rad=None, fade=1.):
    M = np.eye(3) if rot is None else np.array(rot, float); M[0] /= np.linalg.norm(M[0]); M[1] -= M[0] * (M[1] @ M[0]); M[1] /= np.linalg.norm(M[1]); M[2] = np.cross(M[0], M[1])      # a far thing whose axes are a degree out of true is missed altogether
    v = np.zeros(Q0 + NQ); v[0] = kind; v[1:4] = at; v[4:13] = M.ravel(); v[13] = rad or RAD.get(kind, 7.8); v[14] = fade; v[Q0:Q0 + len(q)] = q; return v
def tug(at, rot, A, fade=1., scale=1.): return thing(TUGX, at, rot, A, fade=fade)
def loose(at, rot, A, fade=1.): return thing(LOADX, at, rot, A, fade=fade)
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
    """L rows: 0 sun (direction toward it) or 1 lamp; x y z; power; class; reach; aim xyz; cos inner; cos outer; near; the lamp's up xyz; the sine above which nothing leaves it (2: no lid); a kind, if it is for that kind of thing only (-1: for cargo only; -2: for what is more than 200 m off)"""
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
                if p[4] <= 0 or (p[17] > 0 and p[17] != kind) or (p[17] == -1 and kind >= 10) or (p[17] == -2 and t < 200): continue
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
def lampl(at, aim, power, reach, half=14., soft=7., cls=15, near=.7, up=(0, 0, 1), top=None, only=0):
    a = np.array(aim, float); a /= np.linalg.norm(a); return [1, *at, power, cls, reach, *a, math.cos(math.radians(min(half, 180.))), math.cos(math.radians(min(half + soft, 180.))) - 1e-6, near, *up, 2. if top is None else math.sin(math.radians(top)), only]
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
def _fan(img, Z, C, S, A, B, tanh, k, n, reach, col, near, stop, tail):
    """the kit's beam, as a true fan: straight lines in one plane through the lamp, the plane that faces us most (A along the beam, B across it), so that it holds when the beam points away from us or at us"""
    H, W = Z.shape; nx, ny, nz = A[1] * B[2] - A[2] * B[1], A[2] * B[0] - A[0] * B[2], A[0] * B[1] - A[1] * B[0]; wx, wy, wz = S[0] - C[0], S[1] - C[1], S[2] - C[2]; h = wx * nx + wy * ny + wz * nz
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx, dy, dz = C[3] * C[12] + C[6] * sx + C[9] * sy, C[4] * C[12] + C[7] * sx + C[10] * sy, C[5] * C[12] + C[8] * sx + C[11] * sy; l = ln(dx, dy, dz); dx /= l; dy /= l; dz /= l
            den = dx * nx + dy * ny + dz * nz
            if abs(den) < 1e-6: continue
            t = h / den
            if t <= 0 or t > Z[j, i]: continue
            px, py, pz = dx * t - wx, dy * t - wy, dz * t - wz; u = px * A[0] + py * A[1] + pz * A[2]
            if u <= near or u > stop: continue
            q = (px * B[0] + py * B[1] + pz * B[2]) / (u * tanh)
            if abs(q) >= 1: continue
            c = k * math.sqrt(1 - q * q) * math.exp(-u / reach) * clamp((stop - u) / (tail * stop), 0., 1.); f = (math.asin(q) / math.pi + .5) * n; r = abs(f - math.floor(f) - .5); w = n * (t / (C[12] * W)) / (u * tanh * 3.14) + 1e-9
            a = clamp((c * .5 - r) / w + .5, 0., 1.) * min(1., c * 9.) if w < .5 else c
            for g in range(3): img[j, i, g] = img[j, i, g] * (1 - a) + col[g] * a
def fan(img, Z, cam, at, aim, half=9., k=.45, n=9, reach=30., near=.8, stop=60., reg=15, tail=.75):
    """a lamp's beam seen from the side: n straight ruled lines, `half` degrees to either side of `aim`, thinning over the last `tail` of their length and gone at `stop` metres; hidden by whatever is nearer (Z)"""
    a = np.array(aim, float); a /= np.linalg.norm(a); at = np.array(at, float); b = np.cross(a, at - cam.eye); b /= np.linalg.norm(b); _fan(img, Z, cam.row(), at, a, b, math.tan(math.radians(half)), k, n, reach, LIN[reg], near, stop, tail)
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
def outline(img, I, px=2., reg=0):
    """a line of dark round everything that stands in front of a busy sky. I: from `after`"""
    k = (I >= 0).astype(np.uint8); r = max(1, round(px * I.shape[1] / 1920)); m = (cv2.dilate(k, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0) & (k == 0); img[m] = LIN[reg]
def save(name, img): cv2.imwrite(str(WIP / f'{name}.png'), img[..., ::-1])
