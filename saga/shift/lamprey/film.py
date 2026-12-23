"""The thing in the tunnel, five shots: H3 (one ring of the wall is moving), H4 (the way out), H7 (being looked for), H8 (letting go), D5 (what would have happened).
The creature is beast.py; the place is ../tunnel/bore.py; the tug and its load are ../tunnel/tkit.py (the yard's kit, with the end of the cage that was bent open in H2). Units: radii of the way in H3 and H4 (METRE = .0062), metres in H7, H8 and D5."""
import sys, os, copy, math, pathlib, functools
HERE = pathlib.Path(__file__).resolve().parent
for _p in (HERE.parent / 'yard', HERE.parent / 'tunnel', HERE.parent / 'common', HERE):
    if str(_p) not in sys.path: sys.path.insert(0, str(_p))
from beast import *
import beast
import bore, clock, tkit as Y, tugx as T                               # tkit: the yard's kit with the broken cage in it, and no orange but what shines
from numba import njit, prange
from tools import sm, mix, two, keys
M_ = bore.METRE; cue = clock.cue
def unit(v): v = np.array(v, float); return v / np.linalg.norm(v)
def axes(nose, up=(0, 0, 1), bank=0.):
    f = unit(nose); y = unit(np.cross(up, f)); z = np.cross(f, y); c, s = math.cos(bank), math.sin(bank); return np.array([f, y * c + z * s, z * c - y * s])
class In:
    """a camera in radii, seen in metres"""
    def __init__(s, cam, k=1 / M_): s.eye, s.f, s.r, s.u, s.mm = cam.eye * k, cam.f, cam.r, cam.u, cam.mm
    def row(s): return np.concatenate([s.eye, s.f, s.r, s.u, [s.mm / 36.]])
def put(im, cam, things, L, Z=None, **k):
    """the yard's things into a finished picture. Z: metres, any whole number of times too big"""
    if Z is not None: q = Z.shape[0] // im.shape[0]; Z = Z[q // 2::q, q // 2::q]
    return Y.over(im, cam, things, L, Z=Z, **k)
LEFT = (0, 1, 1)                                                       # the tanks as H2 leaves them: the end one gone, its end of the cage bent open; two alight side by side
def load(at, rot, on=1., bend=1., side=.9): return Y.load_(at, rot, T.state(tanks=[on * q for q in LEFT]), bend, side)
def towed(at, R, eye, A, swing=0.):
    """the tug pulling what is left of its load behind it on two lines, as in H2 and H5. metres -> things, where the load is, its axes"""
    F = axes(R[0] + R[1] * swing); l = at + np.array((-19., 0., -4.2)) @ F; v = eye - l; v = unit(v - F[0] * (v @ F[0])); LR = np.array([F[0], v, np.cross(F[0], v)]); f = l + LR[0] * 6.9
    return [Y.tug(at, R, A), load(l, LR)] + [Y.cord(at + np.array((5.6, q * 6.9, -2.7)) @ R, f, .1) for q in (-1, 1)], l, LR
BLUES = np.array([0, 1, 2, 2, 11, 11, 11, 11, 11, 12, 12, 11, 12, 11, 11, 12])                   # what each register becomes where only the seven lights fall
def touched(im, cam, things, L, Z=None):
    """the seven lights on the yard's things: printed in 1, 2, B and C whatever the thing is painted, and only where that is lighter than what is there; what shines by itself (E) is left alone"""
    if not L: return im
    H, W = im.shape[:2]; rgb, a, z = Y.layer(things, cam, L, W * 2, H * 2, ss=1, amb=0.); y, x = np.flatnonzero(a.any(1)), np.flatnonzero(a.any(0))
    if not len(y): return im
    y0, y1, x0, x1 = y[0] // 2, y[-1] // 2 + 1, x[0] // 2, x[-1] // 2 + 1; big = (slice(2 * y0, 2 * y1), slice(2 * x0, 2 * x1)); sm_ = (slice(y0, y1), slice(x0, x1)); rgb, a, z = rgb[big], a[big], z[big]
    c = rgb / np.maximum(a, 1e-6)[..., None]; k = ((c[:, :, None] - LIN[None, None]) ** 2).sum(-1).argmin(-1); c = LIN[BLUES[k]] * (a > .5)[..., None]
    if Z is not None: q = Z.shape[0] // (2 * H); c = c * (z < (Z[q // 2::q, q // 2::q] if q > 1 else Z)[big])[..., None]
    c = c.reshape(y1 - y0, 2, x1 - x0, 2, 3).mean((1, 3)); x = Y.to_lin(im[sm_]); g = np.array([.2126, .7152, .0722]); on = (c @ g > x @ g) & (x[..., 0] <= x[..., 2] * 1.05 + .002); x[on] = c[on]; im = im.copy(); im[sm_] = burin.down(x.astype(np.float32), 1); return im
def shine(img, cam, p, reg=14, r=3.4, rings=2, step_=5., amt=1., fat=1.2):
    class O: pass
    o = O(); o.img = img; bore.flame(o, cam, p, amt, reg, r, rings, step_, fat)

# ------------------------------------------------------------------ H3
_REST = {}
RING = .0698                                                          # half as thick as this it lies in the wall, one ring among the rings; off it, half as thick again
def H3(t, W, H):
    tm, tp = cue('ring_moves'), cue('pores'); at = 7.4; k0 = 11; st = bore.state('wrong', d=.36, at=at, bend=.15, lean=0., black=(11., .9), turn=.2, skip=(k0,), haze=.22)
    tw = t if t < 3.4 else 3.4 + (min(t, 5.4) - 3.4) - (min(t, 5.4) - 3.4) ** 2 / 4.                                       # everything but the seven lights has come to rest by 5.4
    cam = Cam((-.47, 0, .03), (-.47 - math.sin(math.radians(15)) * 2 + .02 * sm(0, 7, tw), math.cos(math.radians(15)) * 2, 0.), 24)
    y0 = (k0 - at) * bore.S + bore.TH / 2; c = np.array([bore.axis(st, y0)[0], y0, bore.axis(st, y0)[1]]); u = t - tm
    turned = .55 * max(u, 0) ** 1.6 / 4 if u < 1.2 else .55 * (1.2 ** 1.6 / 4 + .446 * .85 * (1 - (1 - min((u - 1.2) / .85 / 2, 1)) ** 2)); away = sm(.8, 2.75, u); wave = lambda f, a, b: sm(a, b, u - .18 * abs(f))
    fh = math.pi + 1.15 + turned; s = np.linspace(0, 5.2, 110); f = fh - s / (1 + RING); rel = f - math.pi               # rel: 0 at the middle of the left wall, + down
    big = np.array([mix(RING / R0, 1., wave(q, .8, 2.5)) for q in rel]); d = np.array([away * .36 * math.exp(-(q - .10) ** 2 / .75) for q in rel]); rad = 1 + R0 * big - d; P = np.stack([c[0] + rad * np.cos(f), c[1] - .22 * d, c[2] + rad * np.sin(f)], -1)
    ds = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))] / R0; q_rel = lambda q: np.interp(q, ds, rel); row = np.interp(-.02, -rel, ds) - 3 * beast.PSTEP                             # the row of seven in the middle of what we see of it
    gulp = row + mix(-5.5, 11.5, (t - 2.9) / 2.5)                                                                       # something goes down it, away from its head
    b = Beast(P, R0, side=np.array(cam.eye) - P, awake=lambda q: np.array([wave(a, .1, 1.6) for a in q_rel(q)]), flat=lambda q: 1 - np.array([wave(a, .8, 2.4) for a in q_rel(q)]), thick=lambda q: np.interp(q, ds, big) + .25 * sm(.8, 1.6, u) * np.exp(-((np.asarray(q, float) - gulp) / 1.25) ** 2), pores=[sm(0, .32, t - tp - .25 * k) for k in range(7)], pore0=row)
    tug = np.array([-.13 + .012 * tw, 1.6, -.17]); R = axes((.75, .65, -.05)); nose = unit((.62, .70, -.35)); A = T.state(load=0., yaw=.1, pitch=-.3); lam = tug + np.array(T.LAMP) @ R * M_
    if t < 5.4 or (W, H) not in _REST: pic = bore.view(cam, st, W, H, lights=[bore.lamp(lam, nose, 9, 1., 1.6)])
    if t >= 5.4:                                                      # from here on the wall is the same picture every time: made once
        if (W, H) not in _REST: _REST.clear(); _REST[W, H] = (copy.copy(pic), pic.img.copy(), pic.Z.copy())
        q, img, Z = _REST[W, H]; pic = copy.copy(q); pic.img, pic.Z = img.copy(), Z.copy()
    draw(pic.img, pic.Z, cam, b, st=st, halo=7 * away)
    bore.beam(pic, cam, lam, nose, 8.5, .62, 7, .75); im = bore.done(pic)
    th, l, LR = towed(tug / M_, R, cam.eye / M_, A, -.55); return put(im, In(cam), th, [Y.sun((-.5, -.6, .4), .7, 10), *Y.tank_lights(l, LR, T.state(tanks=LEFT), loose_=True)], pic.Z / M_, halo=2.)

# ------------------------------------------------------------------ H4
STARS = [(.10, .3, .9), (.22, 1.5, .7), (.29, 2.7, .5), (.17, 3.6, 1.1), (.30, 4.5, .5), (.07, 5.2, 1.2), (.26, 5.9, .6), (.20, .75, .8)]      # points deep in its throat (share of the disc, angle, how deep): from far off, stars
def H4(t, W, H):
    tm, tv = cue('mouth'), cue('veer'); at = 20 + 1.7 * t + .12 * t * t; st = bore.state('wrong', d=.42, at=at, bend=.12, lean=0., black=(16., .9), turn=.4 + .1 * t, haze=.2, rate=(1.7 + .24 * t) / 24,
                    up=lambda q: 1 - .74 * sm(tv - .75, tv, t) * (round(q + at) % 3 != 1))      # as it swings away the rings go by fast: from just before, two in three are left almost dark (register 1), or the swing flashes (saga/flash.py: 99% of a window with all of them lit, 19% so)
    v = t - tv; sw = sm(0, .75, v) if v > 0 else 0.; far = 2.6 * (.283 / 2.6) ** min((t / (tv + .1)) ** 1.25, 1.35); cx, cz = bore.axis(st, 13.)
    px, pz = cx * far / 13., cz * far / 13.; cam = Cam((0, 0, 0), (math.sin(1.25 * sw) * 2 + .02 * math.sin(t), math.cos(1.25 * sw) * 2, .02 * math.cos(t * 1.3) + .5 * sw), 24, roll=-38 * sw)
    # straight behind its own mouth, so that nothing shows but the way out; it only begins to bend when it is close
    s = np.linspace(0, 3.4, 40); d = unit((px, far, pz)); P = np.outer(far / d[1] + s, d) + np.outer(s ** 1.6 * sm(2.6, 4., t), (-.16, 0, .06)); m = t - tm
    g = [1.60 - 1.02 * sm(0, 1.75, m - .05 * (6 - k)) + .35 * sm(1.75, 2.5, m) for k in range(7)]; lamp = [sm(0, .22, t - 1.35 - .10 * k) * (1 - sm(0, .20, t - tv - .045 * (6 - k))) for k in range(7)]; lit = sm(1.35, 2.2, t)          # the lamp is the tug's: as it turns away its light leaves the teeth, the inmost first
    b = Beast(P, R0, side=(1, -.2, .1), gape=g, turn=.25 + .16 * t, tilt=(.05 * math.sin(t * 1.1) * lit, .05 * math.cos(t * .9) * lit))
    pic = bore.view(cam, st, W, H); draw(pic.img, pic.Z, cam, b, st=st, mouth=.62 - .30 * lit, teeth=.25 * lit, deeper=.42 * (1 - sm(.2, 1.7, t)), catch=lamp, lights=[light((0, 0, .02), 1.7, 2., 15)])
    h, w = pic.Z.shape; k = w / 1920
    for rho, phi, dep in STARS:                                       # they are the points of the teeth inside, and go behind the others as it shuts
        q = b.C0 + b.r * (rho * b.D * (math.cos(phi) * b.N + math.sin(phi) * b.U) - dep * b.F); x, y = bore.project(cam, q, w, h); i, j = int(x), int(y)
        if not (0 <= i < w and 0 <= j < h) or pic.Z[j, i] < np.linalg.norm(q - cam.eye) - .002: continue
        r = (1.7 + 1.1 * h2v(rho * 10, 3)) * k * (1 - .9 * sm(1.6, 2.4, t)); r0 = int(r + 2); jj, ii = np.mgrid[j - r0:j + r0 + 1, i - r0:i + r0 + 1]; ok = (jj >= 0) & (jj < h) & (ii >= 0) & (ii < w); a = np.clip(r - np.hypot(ii[ok] + .5 - x, jj[ok] + .5 - y) + .5, 0, 1)[:, None]; pic.img[jj[ok], ii[ok]] = pic.img[jj[ok], ii[ok]] * (1 - a) + LIN[10] * a
    return bore.done(pic)

# ------------------------------------------------------------------ in the dark: metres. R1 is half its thickness
R1 = 13.
_WALL = {}
def wall7(W, H):
    """the wall behind H7, only just: registers 0 and 1. Nothing in it moves, so it is made once for each size and kept in cache/"""
    if (W, H) not in _WALL:
        f = HERE / f'cache/H7_wall_{W}x{H}.png'; a = cv2.imread(str(f), 0) if f.exists() else None
        if a is None:
            c = In(Cam((0, 0, 0), (0, 100, 0), 35), M_); st = bore.state('violet', d=.30, at=3.2, bright=.10, black=None, glow=0., bend=.2); q = bore.view(c, st, W, H).img.sum(-1); a = np.clip((q - LIN[0].sum()) / (LIN[1].sum() - LIN[0].sum()) * 255 + .5, 0, 255).astype(np.uint8)
            f.parent.mkdir(exist_ok=True); g = f.with_name(f'{os.getpid()}_{f.name}'); cv2.imwrite(str(g), a); os.replace(g, f)
        _WALL[W, H] = a
    a = _WALL[W, H]; return (LIN[0] + (LIN[1] - LIN[0]) * (a[..., None] * np.float32(1 / 255))).astype(np.float32), np.full(a.shape, 1e9, np.float32)
def H7(t, W, H):
    ts, tb = cue('stops'), cue('turns_back'); cam = Cam((0, 0, 0), (0, 100, 0), 35); r = R1; ax = 104.; v0 = 14.4; e = 1.5       # the middle of the row: comes in from the left at an even pace, takes a second and a half to stop
    mid = 11. - v0 * (max(ts - e - t, 0) + .5 * e * (1 - min(max(t - ts + e, 0) / e, 1)) ** 2); back = max(t - tb, 0); mid -= 17. * sm(0, 3.4, back); low = 16.5 * sm(-.1, 2.9, back)
    X = np.linspace(mid + r * (beast.PORE0 + 3 * beast.PSTEP), mid - 240, 90); P = np.stack([X, ax + .0010 * (X - 6) ** 2, 10.5 - low * (.72 + .42 * np.exp(-((X - 1) / 34) ** 2)) + .0018 * X * X], -1)
    live = 1 - sm(ts - .5, ts, t) + sm(tb, tb + .8, t); b = Beast(P, r, side=(0, -1, -.10), pores=[.90 + .10 * live * math.sin(t * 2.0 - k * .7) for k in range(7)], gape=.8)
    at = np.array([-1.5, 80., -15.9]); R = axes((.42, -.91, -.02), (.02, .13, 1)); A = T.state(arm=(.75, 0.), hood=1., load=0., left=0., right=0., lit=0., crew=0.)
    # what is left of the load is square to us, so that each tank alight sits whole between its own uprights; the broken end hangs out on the left, open towards us as in H2, dark on the glow. One hand has it; there is nothing at that end for the other
    lp = Y.held(at, R)[0] + np.array((-2.9, -1.5, .4)); X_ = unit((1., .07, 0.)); v = unit(np.array((0., -1., .12)) - X_ * -.07); lr = np.array([X_, v, np.cross(X_, v)])
    tk = [lp + lr[0] * q for q in (3.7, .6, -2.6, -5.8)]; pool = lambda clear: halo_(img, cam, tk, .34, 6.6, floor=.06, ramp=np.array([0, 1, 2, 3, 3]), clear=clear)
    img, Z = wall7(W, H); pool(True); draw(img, Z, cam, b, pore=1.5); pool(False); im = burin.down(img, 2)
    im = put(im, cam, [Y.tug(at, R, A), load(lp, lr, .62, side=1.3)], Y.tank_lights(lp, lr, T.state(tanks=[.62 * q for q in LEFT]), power=.95, reach=7.5, loose_=True), Z, amb=.0); L = []
    for k in range(7):                                                                    # what they light as they come down over it
        c, n, _ = b.pore(k); q = c + n * 1.5; pw = 2.6 * b.pores[k] * (1 - sm(20, 38, np.linalg.norm(q - lp)))
        if pw > .02: L.append(Y.glow_at(q, pw, 12., 12))
    return touched(im, cam, [Y.tug(at, R, A), load(lp, lr, 0., side=1.3)], L, Z)
@njit(parallel=True, fastmath=True)
def _air(F, E, M, q, power, floor, k):
    H, W = F.shape
    for j in prange(H):
        for i in range(W):
            t = 0.
            for n in range(q.shape[0]): t += power / (1 + ((i + .5 - q[n, 0]) ** 2 + (j + .5 - q[n, 1]) ** 2) / q[n, 2] ** 2) ** 1.5
            if t > floor: M[j, i] = 1; F[j, i] = math.log(t) * k; E[j, i] = min(t - floor, 1.)
@njit(parallel=True, fastmath=True)
def _over(img, g, M, how):
    """g into img where M: 0 only where it is lighter, 1 everywhere"""
    H, W = M.shape
    for j in prange(H):
        for i in range(W):
            if M[j, i] > 0 and (how or g[j, i, 0] * .2126 + g[j, i, 1] * .7152 + g[j, i, 2] * .0722 > img[j, i, 0] * .2126 + img[j, i, 1] * .7152 + img[j, i, 2] * .0722):
                for c in range(3): img[j, i, c] = g[j, i, c]
def halo_(img, cam, pts, power, reach, floor=.02, ramp=TANKR, k=9., clear=False):
    """the glow in the air round some lights: engraved lines of equal light, as the ground is cut in rings about a lamp. pts, reach in the camera's unit. clear: what is there gives way to it (a wall whose lines would cross these); else only what is darker"""
    H, W = img.shape[:2]; f = W * cam.mm / 36; q = np.array([[*bore.project(cam, p, W, H), reach * f / ((np.array(p) - cam.eye) @ cam.f)] for p in pts]); z = np.zeros((H, W), np.float32); F, E, M = z.copy(), z.copy(), np.full((H, W), -1, np.int32); _air(F, E, M, q, power, floor, k)
    g = np.zeros((H, W, 3), np.float32); beast._engrave(g, M, F, z, z, z, z, E, z, 8. * W / 1920, .08, LIN, OWNR[:, None], np.array([0.]), ramp, BLUER); _over(img, g, M, clear)
R8 = 15.6
def along(Q, h, n=90, back=0.):
    """points of a body that follows a path as a train does, head first. Q: the path, in the order it is travelled; h: how far along it the head is; back: how much of it behind the head to give (all of it)"""
    L, f = beast._spline(Q); u = np.linspace(h, max(h - back, 0.) if back else 0., n); return f(np.clip(u, 0, L)) + np.maximum(u - L, 0)[:, None] * unit(f(L) - f(L - 1.)) + np.minimum(u, 0)[:, None] * unit(f(1.) - f(0.))
def right_of(P): T_ = np.gradient(P, axis=0); F_ = -T_ / np.linalg.norm(T_, axis=1, keepdims=True); return np.cross(F_, (0., 0., 1.))
def ease(t, *k):
    """through the keys (time, value) without stopping at any of them"""
    from scipy.interpolate import PchipInterpolator
    k = np.array(k, float); return float(PchipInterpolator(k[:, 0], k[:, 1])(np.clip(t, k[0, 0], k[-1, 0])))
def H8(t, W, H):
    tg, ts = cue('grip_opens'), cue('swallow'); u = max(t - tg, 0); cam = Cam((0, 0, 0), (0, 100, 0), 70); up = unit((-.22, -.95, .20)); R = axes((.97, -.14, -.08), up); at0 = np.array([-9., 110., -1.]); at = at0 + np.array([-7.5, -3., 7.5]) * sm(.4, 3.8, u)
    A = T.state(arm=1 + sm(0, .75, u), hood=1., lit=0., left=0., right=0., crew=0., load=0.); lp0, lr = Y.held(at0, R); v = max(u - .35, 0); down = np.array([.11, 1., -.005]); fall = ease(v, (0, 0), (.5, 4), (1.2, 17), (2.05, 34), (2.75, 41), (3.05, 45), (3.6, 54))
    lp = lp0 + down * fall; a = .42 * v; B = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]); C_ = np.array([[1, 0, 0], [0, math.cos(a * .5), math.sin(a * .5)], [0, -math.sin(a * .5), math.cos(a * .5)]]); lr = lr @ B @ C_; line = lambda q: lp0 + down * q
    img, Z = blank(W, H); on = 1 - sm(ts - .02, ts + .06, t); tk = [lp + lr[0] * 3.7 * q for q in (0, 1)]
    if t < ts + .10:                                                  # it comes from the left, far below; bends after what falls; and is there, face on, before it
        Q = np.array([(-520, 470, -52), (-330, 450, -52), (-190, 425, -50), (-90, 398, -46), (-10, 358, -38), line(178) + (24, 0, -22), line(120) + (13, 0, -7), line(80), line(52), line(20)]); L = beast._spline(Q)[0]
        h = L - ease(t, (0, 292), (1.2, 250), (2.0, 176), (2.7, 76), (3.2, 18), (3.55, 14.5), (4.4, 12)); P = along(Q, h)
        shut = [sm(ts - .40 + .044 * k, ts - .12 + .038 * k, t) for k in range(7)]
        b = Beast(P, R8, side=right_of(P), gape=[(1. + .8 * sm(1.7, 2.5, u)) * (1 - q) for q in shut], turn=.2 + .12 * t, pores=1 - sm(ts - .45, ts - .1, t))
        draw(img, Z, cam, b, lights=[light(p, 1.7 * on, 17., 14, shadow=True) for p in tk]); glow = .55 * (1 - sm(1.3, 2.35, u))
        if glow > .01: halo_(img, cam, tk, glow, 7.)
    else:                                                             # it has what it wanted
        Q = np.array([(-190, 226, -14), (-110, 214, -8), (-50, 214, -2), (0, 228, 4), (34, 262, 11), (50, 312, 18), (54, 370, 24), (40, 430, 28), (0, 480, 30), (-60, 510, 30)]); L = beast._spline(Q)[0]
        q = np.linspace(0, L, 400); X = beast._spline(Q)[1](q); F_ = np.gradient(X, axis=0); turned = ((np.cross(F_, (0., 0., 1.)) * -X).sum(1) / np.linalg.norm(F_, axis=1) / np.linalg.norm(X, axis=1)); s0 = q[np.argmax((turned < .06) & (q > 60))]          # from here on that side of it looks away from us
        near = lambda k: s0 + R8 * (beast.PORE0 + beast.PSTEP * k); h = ease(t, (ts + .1, near(0) - 80), (4.62, near(0) - 58), (5.08, near(0)), (5.80, near(6)), (6., near(6) + 24)); P = along(Q, h)
        b = Beast(P, R8, side=right_of(P), gape=0., pores=[sm(ts + .14 + .03 * k, ts + .38 + .03 * k, t) * (1 - sm(near(k) - 3, near(k) + 5, h)) for k in range(7)]); draw(img, Z, cam, b)
    im = burin.down(img, 2); AL = T.state(tanks=[on * q for q in LEFT]); L = [*Y.tank_lights(lp, lr, AL, power=.9, reach=9., loose_=True)] or [Y.sun((0, 0, 1), 0.)]
    return put(im, cam, [Y.tug(at, R, A)] + ([load(lp, lr, on)] if on > 0 else []), L, Z, amb=.0)
def eye7(img, x, y, r):
    """one of the seven from far off, as it is seen near: a full disc of C with a rim of B, a dark lip with one wet line on it. img linear; x, y, r in pixels"""
    H, W = img.shape[:2]; m = int(r * 1.6 + 3)
    if r < .3 or not (-m < x < W + m and -m < y < H + m): return
    sl = (slice(max(int(y) - m, 0), min(int(y) + m + 1, H)), slice(max(int(x) - m, 0), min(int(x) + m + 1, W))); j, i = np.mgrid[sl]
    if j.size == 0: return
    dx, dy = i + .5 - x, j + .5 - y; d = np.hypot(dx, dy); part = img[sl].copy(); lay = lambda c, k: part.__iadd__((LIN[c] - part) * np.clip(k, 0, 1)[..., None])
    lay(0, r * 1.40 - d + .5); lay(11, r - d + .5); lay(12, r * .82 - np.hypot(dx - .09 * r, dy) + .5)
    if r > 6: lay(10, np.minimum(r * .06 + .25 - abs(d - r * 1.17) + .5, 1) * (np.cos(np.arctan2(dy, dx) + 2.35) > .78))
    img[sl] = part
@njit(parallel=True, fastmath=True)
def _coil(K, F, M, cx, cy, R, B, R2, at, a0, own, rim, lit, run):
    """its body in one closed loop, seen from above; from under it the rest goes off, a long way. Pixels, page angles. R: the loop, B: half its thickness, R2: the bend of the rest, at: where that leaves the loop, a0: the first pore, run: how far the rest has been drawn out"""
    H, W = K.shape; sp = TAU / 7; x2, y2 = cx + (R - R2) * math.cos(at), cy + (R - R2) * math.sin(at)
    for j in prange(H):
        for i in range(W):
            x, y = i + .5 - cx, j + .5 - cy; q = math.sqrt(x * x + y * y); v = (q - R) / B; on = 0; k = 0.; dj = 1e9; sg = 0.; u = 0.; fade = 1.
            if abs(v) < 1.06:
                s = (math.atan2(y, x) - a0) / sp; s -= 7 * math.floor(s / 7); k = math.floor(s + .5); u = s - k + .02 * v * v; k = k % 7; ur, ul = .24 + .09 * h2(k, 1.), -.24 - .09 * h2(k, 2.); on = 1
                hm = k if u > 0 else (k - 1) % 7; um = (.5 if u > 0 else -.5) + .10 * (h2(hm, 3.) - .5); sg = k * 3 + (1. if u > ur else (2. if u < ul else 0.)); dj = min(abs(u - ur), abs(u - ul), abs(u - um)) * sp * R; b_ = math.floor((v + 1) * 3.5); wj = (.022 + .05 * h2(math.floor(u * 3 + 9), k + 5.)) * B * (.25 if h2(b_, sg + 7) < .25 else 1.)
            else:
                x, y = i + .5 - x2, j + .5 - y2; q = math.sqrt(x * x + y * y); v = (q - R2) / B
                if abs(v) < 1.06 and R2 > 0:
                    s = math.atan2(y, x) - at; s -= TAU * math.floor(s / TAU + .5); s *= R2
                    if s > 0:
                        v /= 1 - .16 * math.exp(-(s / (2.6 * B)) ** 2); on = 2; fade = clamp(1 - .45 * s / (.5 * W), .3, 1.); q = s / (.46 * B) + run; sg = math.floor(q); f = q - sg; e0, e1 = .30 * h2(sg, 21.), .30 * h2(sg + 1, 21.); dj = min(abs(f - e0), abs(1 + e1 - f)) * .46 * B; sg += 40 - (f < e0); b_ = math.floor((v + 1) * 3.5); wj = .04 * B * (.25 if h2(b_, sg + 7) < .25 else 1.)
            if on == 0: continue
            v /= 1 + .09 * (h2(sg, 11.) - .5) - .07 * math.exp(-(dj / (.10 * B)) ** 2)
            if abs(v) >= 1: continue
            w = math.sqrt(1 - v * v); t = own * (.35 + .65 * w) * fade; t = max(t, rim * step(abs(v), .885, .965) * fade * (1. if on == 1 else .8))
            if on == 1:
                for d in (-1, 0, 1):
                    l = u - d; lx, ly, lz = l * sp * R / B, v, 1.5 - w; q = math.sqrt(lx * lx + ly * ly + lz * lz); nl = (1.5 * w - 1) / q
                    if nl > 0: t = max(t, lit * min(1.75 * nl / (1 + (q / .66) ** 2.6), .70))
            if dj < wj: t *= .1
            M[j, i] = on; F[j, i] = math.asin(v) * 60 / TAU; K[j, i] = t
def D5(t, W, H):
    tw = cue('windows_out'); cam = Cam((0, 0, 0), (0, 0.001, -1), 32); dep = 60 + 34 * t + 5 * t * t; at = np.array([4 - 1.2 * t, -3 + .8 * t, -dep]); f = cam.mm / 36 * W * 2
    # it falls on its back, turning, its face to us
    th = math.radians(ease(t, (0, 80), (1.1, 40), (2.4, 22), (4.0, 15), (6, 24))); fi = 2.6 + .62 * t; n = np.array([math.sin(th) * math.cos(fi), math.sin(th) * math.sin(fi), math.cos(th)]); u0 = unit(np.array([0, 0, 1.]) - n * n[2]); ro = .55 * math.sin(.9 * t + .4); up = u0 * math.cos(ro) + np.cross(n, u0) * math.sin(ro); R = axes(n, up)
    A = lambda on: T.state(arm=1.5, hood=1., lit=0., load=0., left=on * (t < tw), right=on * (t < tw + .45), crew=0.); im = burin.down(blank(W, H)[0], 2); ring = .55 * dep * ease(t, (0, 1.10), (1.2, .95), (2.4, .62), (3.4, .35), (4.4, .205), (4.95, .10), (5.5, .02)); q = [TAU * k / 7 + .3 + .16 * t for k in range(7)]
    if t < 5.05:
        im = put(im, cam, [Y.tug(at, R, A(1.))], [Y.sun((-.3, .4, .9), .25 * (1 - sm(1.5, 4., t)), 11)], None, amb=.10 * (1 - sm(2., 4.4, t))); pw = .85 * sm(.4, 3.4, t) * (1 - sm(tw + .4, 5.0, t))                                         # what comes off them reaches it before they do
        if pw > .02: im = touched(im, cam, [Y.tug(at, R, A(0.))], [Y.glow_at(at + ring * np.array([math.cos(a), math.sin(a), .10]), pw, ring * 1.1, 12) for a in q])
    big = Y.to_lin(cv2.resize(im, (W * 2, H * 2), interpolation=cv2.INTER_NEAREST)); x0, y0 = bore.project(cam, at, W * 2, H * 2); go = 1 - sm(4.95, 5.55, t); px = ring / dep * f; B_ = min(.088 * W * 2, R8 / dep * f) * go; px *= go                          # when it has closed it is only a knot in the dark, going away
    if B_ > 1.5:
        z = np.zeros((H * 2, W * 2), np.float32); K = z.copy(); F = z.copy(); M = np.full(z.shape, -1, np.int32); am = sm(.3, 1.8, t) * (1 - sm(5.0, 5.35, t)); _coil(K, F, M, x0, y0, px, B_, px + .45 * W * 2, 1.75, -q[0], .125 * am, .62 * am, 1. - .75 * sm(5.0, 5.4, t), -5.2 * ring / R8)
        beast._engrave(big, M, F, z, z, z, z, z, K, 8. * W * 2 / 1920, .08, LIN, OWNR[:, None], np.array([0.]), TANKR, BLUER)
    r = min(.185 * min(.088 * W * 2, R8 / dep * f), .30 * px)
    for a in q: eye7(big, x0 + px * math.cos(a), y0 - px * math.sin(a), r)
    one = .0050 * W * 2 * sm(5.25, 5.5, t) * (1 - sm(5.68, 5.80, t))                                          # one blue light; then not even that
    if one > .3: eye7(big, x0, y0, one)
    return burin.down(big, 2)
# ------------------------------------------------------------------ draft 2: C2, C4, K5. Metres
from sparks import Sparks
import torn as K_                                                       # the yard's kit once more, with the torn tug, and flames
R2 = 15.6
def air_beam(img, Z, cam, p, aim, **k):
    class O: pass
    o = O(); o.img, o.Z = img, Z; bore.beam(o, cam, p, aim, **k)
def pulled(h, w, y0, y1, x1, z1, rho=34., S=460., n=170):
    """its way round the tug, and out: a loop open to the right, whose lowest point is 0; h is where its head has got to. w: 0 the loop .. 1 pulled out straight, from left to right, y1 away. Head first"""
    u = h - np.linspace(0, S, n); g = np.arange(-S - 40, 620, 1.5); th = np.interp(g, (-400, -rho * 3.05, 0, 16, 60, 120), (-3.42, -3.02, 0, .40, .12, 0)); th = cv2.GaussianBlur(th[None].astype(np.float32), (0, 0), 6, borderType=cv2.BORDER_REPLICATE)[0] * (1 - w); i0 = int((S + 40) / 1.5)
    X, Zz = np.cumsum(np.cos(th)) * 1.5, np.cumsum(np.sin(th)) * 1.5; X += mix(-4., x1, w) - X[i0]; Zz += mix(-rho, z1, w) - Zz[i0]; Y = mix(y0 - .10 * g, y1 - .02 * g, w); return np.stack([np.interp(u, g, q) for q in (X, Y, Zz)], -1)
def ribbon(img, Z, cam, q, r, reg):
    """a streak through the points q (metres), r metres half as wide at each, with a hard edge; where something nearer stands in front of it it is not drawn"""
    h, w = img.shape[:2]; f = w * cam.mm / 36; D = (q - cam.eye) @ cam.f; X = np.stack([w / 2 + f * ((q - cam.eye) @ cam.r) / D, h / 2 - f * ((q - cam.eye) @ cam.u) / D], 1); r = np.asarray(r) * f / D; a = np.linspace(0, TAU, 17)[:-1]; c = np.stack([np.cos(a), np.sin(a)], 1); m = np.zeros((h, w), np.uint8)
    for i in range(len(q) - 1): cv2.fillConvexPoly(m, np.round(cv2.convexHull(np.vstack([X[i] + c * r[i], X[i + 1] + c * r[i + 1]]).astype(np.float32)) * 16).astype(np.int32), 255, cv2.LINE_AA, 4)
    j, i = np.nonzero(m); k = Z[j, i] > np.linalg.norm(q - cam.eye, axis=1).min() - 2.; j, i = j[k], i[k]; a = (m[j, i] / 255.)[:, None].astype(np.float32); img[j, i] = img[j, i] * (1 - a) + LIN[reg] * a
def flare(im, cam, p, **k):
    """the lamp itself, on top of everything: a disc and two rings"""
    x = Y.to_lin(im); shine(x, cam, p, 15, **k); return burin.down(x, 1)
def C2(t, W, H):
    tl, te, tg = cue('lamp_blazes'), cue('engines'), cue('gone_by'); cam = Cam((0, 0, 0), (0, 100, 0), 35); on = 0. if t < tl - .02 else 1 + 1.1 * math.exp(-(t - tl) / .09); g0 = te + .17; u = max(t - g0, 0.); gather = sm(te, g0, t) * (1 - sm(g0, g0 + .15, t))
    out = 96 / (tg - g0) ** 2 * u * u; at = np.array([-6. - 2.4 * gather + out, 138. - .22 * out, 1. + .03 * out]); R = axes((1, -.24, .05 - .09 * gather + .03 * sm(0, .3, u)), bank=-.10 * sm(0, .3, u)); burn = sm(te, te + .12, t) * (.55 + .45 * sm(g0 - .04, g0 + .08, t))
    A = T.state(arm=0., hood=0., load=0., lit=float(on > 0), yaw=-.1, pitch=-.12); lam = T.lamp_at(at, R); aim = T.lamp_axes(-.1, -.12)[0] @ axes((1, -.24, .05)); back = at - R[0] * 13      # (the lamp holds its line while the tug rears: a beam that swings back and forth flickers)
    # it comes after them late, and is still getting faster when the shot ends
    run = lambda q: 25. * np.maximum(q - tg + .46, 0.) ** 2.8; w = sm(tg - .36, tg + .62, t); P = pulled(22 + run(t), w, 150., 70., -20., -1.); step_m = (run(t + .5 / 24) - run(t - .5 / 24)); fast = sm(1.2, 4.5, step_m); very = sm(4.6, 7.2, step_m); lids = .46 * fast + .16 * very
    b = Beast(P, R2, side=(0, -1, 0), gape=.55, pores=[.9 + .1 * math.sin(2 * t - k * .7) for k in range(7)]); img, Z = blank(W, H)
    # what the tug leaves behind of its light: gold, then orange, sliding off along it to the right
    s_ = t - (tg - .22); go = sm(-.24, .04, s_) * (1 - sm(.34, .72, s_)); here = 1 - sm(tg - .16, tg + .04, t); q = np.array([40 + 125 * max(s_, 0) ** 1.5, P[0][1] - 40, 9.])
    L = [light(lam, 1.75 * on * here, mix(21., 32., sm(.2, .6, u)), 15), light(lam, 2.0 * on * here, 70., 15, aim=aim, half=9, soft=8), light(back, 1.5 * burn * here, 17., 14), light(q, 2.4 * go, 32., 15), light(q - (25., -8, 13.), 2.2 * go, 20., 14)]
    draw(img, Z, cam, b, lights=L, own=mix(.10, .21, w), pore=mix(1.5, 1.2, fast), cut=.13, dim=.8 * fast, nth=140 if w > 0 else 72, solid=True, rings=[0.] * 7, squint=lids, every=6)
    if step_m > .6:                                                   # its lights, as they go by: each with the way it has come since the last frame behind it. At the end they are one line (seven alike, half their distance apart from frame to frame, would seem to stand and flicker)
        for k in range(7):
            s0 = b.pore0 + beast.PSTEP * k; e = np.linspace(0, 1, 13); C_, _, N_, _ = b.at(s0 + e * (mix(1.6, 2.1, fast) + very) * step_m / b.r); q = C_ + N_ * b.r * b.wide(s0 + e)[:, None] * 1.01
            front = C_[0] + N_[0] * b.r * b.wide(s0) * 1.01 + (q[0] - q[1]) / (np.linalg.norm(q[0] - q[1]) + 1e-9) * beast.PSIZE * b.r * .5 * fast
            if ((q - cam.eye) @ cam.f).min() > 2: r_ = beast.PSIZE * b.r * (1 - e) ** (mix(.7, 1.25, fast) - .85 * very) * (1 - lids); ribbon(img, Z, cam, q, r_ * .96, 11); ribbon(img, Z, cam, np.vstack([front, q]), np.r_[r_[0], r_] * .74, 12)
    seen = t < tg + .1
    if seen:
        if on > 0: air_beam(img, Z, cam, lam, aim, half=8.5, k=.62, reach=60., near=1.4)
        K_.fire(img, Z, cam, at, R, burn, 17., t)
    im = burin.down(img, 2)
    if not seen: return im
    im = put(im, cam, [Y.tug(at, R, A)], [Y.lamp_of(at, R, A), Y.sun((-.35, -.75, .55), .34 * min(on, 1.3), -1), Y.glow_at(back, .9 * burn, 14., 14), *[Y.glow_at(b.pore(k)[0] + b.pore(k)[1] * 3, .5, 22., 12) for k in range(7)]], Z, amb=.03)
    return flare(im, cam, lam, r=3.6 * min(on, 1.5), rings=2, step_=4.6) if on > 0 else im
R4 = 24.
def spun(v, k, a):
    """v turned by a radians round k"""
    k = unit(k); v = np.array(v, float); return v * math.cos(a) + np.cross(k, v) * math.sin(a) + k * (k @ v) * (1 - math.cos(a))
CROSS4 = 2.33                                                          # when its lamp looks us in the eye, once
TURN4 = ((1.65, 0.), (1.80, .13), (1.95, .42), (2.10, .72), (2.23, .862), (CROSS4, .918), (2.44, .985), (2.58, 1.07), (2.80, 1.25), (3.2, 1.50))        # turns
def tug4(t, turn=None):
    """C4: where the tug is and how it lies. It comes straight at us; at `jaws` something has hold of it and it stops dead; at `tears` it is let go, and turns over, once, on its way past us, to the right and below"""
    tj, tt, ts = cue('jaws'), cue('tears'), cue('spin'); at = np.array([ease(t, (0, 1.), (tj, .5), (tt, .5), (2.3, 6.), (2.75, 14.), (3.2, 28.)), ease(t, (0, 96.), (.8, 71.), (tj, 45.), (tt, 45.6), (tt + .12, 43.), (2.3, 27.), (2.75, 16.), (3.2, 8.)), ease(t, (0, 2.5), (tj, 1.), (tt, 1.), (2.3, -4.6), (2.75, -7.5), (3.2, -13.))])
    pull = sm(tj - .02, tj + .05, t) * (1 - sm(tt - .01, tt + .03, t)); a = TAU * (ease(t, *TURN4) if turn is None else turn); k = (.30, .22, 1.); n0, u0 = unit((.05, -1., -.03)), np.array((.02 - .16 * pull, .05, 1.)); return at, axes(spun(unit(n0 + np.array((-.10 * pull, 0, .02 * pull))), k, a), spun(u0, k, a)), pull
AIM4 = (.19, -.16)                                                     # its lamp's yaw and pitch: so that it looks us in the eye at CROSS4
@functools.lru_cache(1)
def torn4():
    """what comes off it: at the tear, and from the stump while it turns"""
    tt = cue('tears'); at = lambda q: K_.stump(*tug4(q)[:2])[0]; out = lambda q: K_.stump(*tug4(q)[:2])[1]; vel = lambda q: (at(q + .01) - at(q - .01)) / .02
    return [Sparks(21, 1100, tt, at=at(tt), aim=(-.55, -.62, .35), cone=70, speed=(6, 46), life=(.22, 1.25), g=(0, 0, -4.), size=.10), Sparks(22, 1500, tt + .05, 3.15, at=at, vel=vel, aim=out, cone=20, speed=(5, 22), life=(.15, .75), g=(0, 0, -4.), size=.075, when=lambda q: q ** 1.25)]
def C4(t, W, H):
    tj, tt, ts = cue('jaws'), cue('tears'), cue('spin'); cam = Cam((0, 0, 0), (0, 100, 0), 35); at, R, pull = tug4(t); A = T.state(arm=0., hood=0., load=0., yaw=AIM4[0], pitch=AIM4[1]); lam = T.lamp_at(at, R); aim = T.lamp_axes(*AIM4)[0] @ R; back = at - R[0] * 12; whole = t < tt
    # the mouth keeps just behind them, and comes faster than they do: a dark throat round them, two rings of teeth lit hard. Then it shuts: the flames are inside it now and light the throat, and black teeth close over that, in four frames
    ym = ease(t, (0, 108.), (.8, 80.), (tj - .2, 56.), (tj, 54.5), (tt, 54.), (3.2, 60.)); near = ease(t, (0, 5.4), (.6, 5.2), (tj - .1, 4.0), (3.2, 4.0)); shut = [sm(tj - .185 + .003 * k, tj - .010, t) for k in range(7)]; inside = sm(tj - .23, tj - .17, t) * (t < tj)
    lit = [max(0., 1 - abs(k - near - .5) / 1.6) ** 1.2 * (1 - sm(tj - .21, tj - .16, t)) for k in range(7)] if t < tj else [0., 0., 0., .45, .75, .75, .75]
    b = Beast([(.0, ym + s, .0004 * s * s) for s in np.linspace(0, 300, 40)], R4, side=(1, 0, 0), gape=[(1.5 + .45 * sm(.3, tj - .3, t)) * (1 - q) for q in shut], turn=.15 + .20 * min(t, tj), tilt=(.03 * math.sin(min(t, tj) * 3), .03)); img, Z = blank(W, H); L = []
    if t < tj: L = [light(back, 2.3, 26., 14, shadow=True)] if inside < 1 else []
    if inside > 0: L.append(light((0., ym + 20., 0.), 3.4 * inside, 40., 14))
    pod = K_.limb_at(*tug4(tt)[:2]) + np.array((-.3, 1.4, .1)); gut = 0.
    if not whole:                                                     # what the sparks light; the lost engine in the teeth, still burning, until it is not; and the lamp where it lands
        p, pw = torn4()[0].light(t); L.append(light(p, 1.5 * min(pw, 1.) ** .6, 21., 14)); b12 = math.floor(t * 12); gut = max(0., (.55 + .45 * h2v(b12, 5)) * (1 - sm(2.72, 2.96, t)) * (h2v(b12, 9) > .16)); L.append(light(pod + (-1., -3., 1.), 1.5 * gut, 7.5, 14)); L.append(light(lam, 2.2, 70., 15, aim=aim, half=8, soft=5))
    draw(img, Z, cam, b, lights=L, own=.035, cut=.16, rings=lit)
    if gut > 0: K_.tongue(img, Z, cam, pod + (0, -.5, .2), (-.75, -.35, .55), 1.7, 7.5 * gut, wag=b12 * 2.3)
    burn = 1. if whole else max(0., (1 - sm(tt + .1, 2.15, t)) * (h2v(math.floor(t * 12), 2) > .25 or t < tt + .1)); K_.fire(img, Z, cam, at, R, burn, mix(13., 5., pull), t, skip=() if whole else (3,))
    if t < tj + .05:                                                  # while it comes, its beam goes a little past us and lies still on the page (one that turns with the tug sweeps its lines over the same place again and again)
        see = unit(cam.eye - lam); aim = unit(mix(unit(see + .27 * (math.cos(.26) * cam.r + math.sin(.26) * cam.u)), aim, sm(tj - .02, tj + .05, t)))
    face = float(-aim @ unit(lam - cam.eye)) if (lam - cam.eye) @ cam.f > 2 else -1.; end_on = sm(.90, .996, face) if t > ts else 0.
    if face < .9955 or t < ts: air_beam(img, Z, cam, lam, aim, half=7.5, k=.60, reach=40., near=1.4, n=5)
    im = burin.down(img, 2); L = [Y.lamp_of(at, R, A), Y.sun((-.35, -.75, .55), .26, -1), Y.glow_at(back, .9 * burn, 12., 14)]
    if whole: im = put(im, cam, [Y.tug(at, R, A)], L, Z, amb=.03)
    else: s_at, s_out = K_.stump(at, R); L.append(Y.glow_at(s_at + s_out * 1.6, 1.0 * (1 - sm(2.6, 3.1, t)), 7., 14)); im = K_.over(im, cam, [K_.limb(pod, axes((.35, -.80, .30), (.3, .2, 1)), A), K_.torn(at, R, A, 1.)], L + [Y.glow_at(p, .9 * min(pw, 1.), 16., 14)], Z=Z[1::2, 1::2], amb=.03)
    if not whole:
        for q in torn4(): q.draw8(im, cam, t)
    return flare(im, cam, lam, r=3.4 + 62 * end_on, rings=2 + int(4 * end_on), step_=5. + 17 * end_on, fat=1.2 + 6. * end_on) if (lam - cam.eye) @ cam.f > 2 else im
# ------------------------------------------------------------------ K5. The set is ../derelict/crash.py: x the way they came, y into the picture, z up; the open edge is at y = -26 and has one long tooth
sys.path.append(str(HERE.parent / 'derelict'))
import crash
R5 = 12.5; LINE5 = 1.2; WAVE = 420.                                                 # metres a second: how fast what its head does runs back along it
def paced(b, H, t, c=None, crowd=0.):
    """each ring does what the head did a moment ago: when the head goes back, the rest has not heard yet. H: how far along its way the head is at a second. crowd: how far (in r) the rings behind have run on after it stopped, up into each other"""
    f, r = b.f, b.r; c = c or WAVE; far = lambda q: np.asarray(q, float) + (H(t) - H(t - np.maximum(np.asarray(q, float), 0) * r / c)) / r - crowd * (1 - np.exp(-(np.maximum(np.asarray(q, float), 0) / 2.6) ** 2))
    g = np.linspace(0, 40, 400); st = np.gradient(far(g), g); b.f = lambda q: f(np.maximum(far(q), 0)); fat = np.clip(st, .5, 1.5) ** -.5 * (1 - np.exp(-g / .8)) + np.exp(-g / .8); b.thick = lambda q: np.interp(q, g, fat); return b
@functools.lru_cache(1)
def nook():
    """the place of the crash. Its edge can be seen from the long tooth on; left of that it is black"""
    PO, VE, SL = (q.copy() for q in crash.place(ground=(.36, .0, 27.)).arrays()); x0, x1 = -23., -19.
    for r in PO:
        if int(r[34]) == 11: r[36:40] = [1 / (x1 - x0), 0, 0, -x0 / (x1 - x0)]; r[40:42] = 0., 1.
    return PO, VE, SL
E5 = np.array([-30.3, -54., 12.]); Q5 = E5 + np.array([(98, 190, -230), (64, 118, -150), (36, 62, -90), (14, 28, -52), (-4, 11, -34), (-24.5, 3.5, -25.5), (-36, .8, -13), (-31, -.6, -1.5), (-17, -.8, 1.8), (0, 0, 0)], float)       # from under the plane, up round the left, and over: the loop of C2 again, open on the side where they are
def glide(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def head5(t):
    """how far it is from the line where it stops, metres. It comes faster and faster and stops in one frame. It jerks back most of a head's length (never faster than WAVE, or it runs through its own neck); creeps; leans in once more, slower, to the same line; hangs there; sinks"""
    ts, tf, ta, tg = (cue(k) for k in ('stops_short', 'flinches', 'tries_again', 'goes_away')); t = np.asarray(t, float); u = ts - t; come = -(36.5 * u - 4. * u * u + 9 * (1 - np.exp(-u / .13))) - LINE5
    f = np.maximum(t - tf, 0.); rest = -LINE5 * (1 - np.exp(-np.maximum(t - ts, 0) / .05)) + LINE5 - 20. * (1 - np.exp(-f / .062)) + 3.5 * glide((t - tf - .25) / .6) + 16.5 * glide((t - ta) / .46) ** 1.15 - LINE5
    w = np.maximum(t - tg, 0.); back = -10. * (1 - np.exp(-w / .07)) - 36. * w - 60. * w * w; return np.where(t < ts, come + LINE5, rest + back)
def path5(t):
    """the way it comes; the second time its head is lower"""
    q = glide((t - cue('flinches') - .3) / .9); Q = Q5.copy(); Q[-4:, 2] -= np.array([.8, 2.6, 4.2, 4.6]) * q + np.array([0, .2, .7, 1.]) * glide((t - cue('tries_again') - .5) / .9); return Q
def under(img, Z, cam):
    """what of the tug is beneath the sheet (its left arm goes through it) is not seen from here; and left of the long tooth the edge stays black, whatever comes near it: that gap is what it does not cross"""
    h, w = Z.shape; f = w * cam.mm / 36; j, i = np.nonzero(Z < 1e8); d = cam.f + ((i + .5 - w / 2) / f)[:, None] * cam.r + ((h / 2 - j - .5) / f)[:, None] * cam.u; q = cam.eye + d * (Z[j, i] / np.linalg.norm(d, axis=1))[:, None]
    k = (q[:, 1] > -20) & (np.abs(q[:, 0]) < 16) & ((q[:, 2] < -.05) | ((q[:, 0] > q[:, 2] / math.tan(math.radians(crash.FOLD)) + .1) & (q[:, 2] < crash.RISE - crash.THIN - .1))) | (q[:, 0] < -21.2) & (q[:, 1] < -24); img[j[k], i[k]] = LIN[0]; Z[j[k], i[k]] = 1e9
@functools.lru_cache(1)
def late():
    """what is still going off in the wreck: some of it in the air when the shot begins, and one spit when all is empty again"""
    p = crash.place_of((-6.4, -3.2, 2.2)); return [Sparks(k, n, t0, t1, at=p, aim=(-.35, -.45, 1), cone=40, speed=(4, v), life=(.7, 2.0), planes=crash.PLANES, size=.13) for k, n, t0, t1, v in ((51, 22, -1.1, .9, 13), (53, 7, 6.5, 6.8, 11))]
# What it is afraid of. It lives on light, and so does the wreck: when it leans in, its lights are drawn out of it, one after another, straight across the gap, and run along the open edge inside the sheet, between its two skins. They stay blue: that is how one knows whose they were. When it jerks away it gets them back; the second time the wreck keeps them
EDGE5 = [np.array(q, float) for q in ((crash.TOOTH[0] - .2, crash.TOOTH[1] + .107, 0), (crash.TOOTH[0], crash.TOOTH[1], 0), (-17.6, crash.OPEN + 1., 0), (-6., crash.OPEN - 1.8, 0), (0., crash.OPEN, 0), (crash.RUN, crash.OPEN, crash.RISE), (crash.RUN + 13., crash.OPEN + 1.6, crash.RISE), (crash.RUN + 21., crash.OPEN - 5.5, crash.RISE), (crash.RUN + 24.5, crash.OPEN + .8, crash.RISE), (crash.RUN + 220., crash.OPEN + .8, crash.RISE))]
ALONG5 = np.r_[0., np.cumsum([np.linalg.norm(b_ - a_) for a_, b_ in zip(EDGE5, EDGE5[1:])])]; STEP5 = (0., 8.2, 16.7, 28., 34.9, 48., 66.2, ALONG5[-1])          # how far it has run, metres, when so many are out. 4 and 5 of EDGE5 are the creases
BLUE5 = 11
def edge5(s_): return np.array([np.interp(s_, ALONG5, [q[k] for q in EDGE5]) for k in range(3)])
def taken5(img, cam, had, th):
    """the light in the edge. had: how much of each of the seven it has, 0..1; th: how much of the sheet's thickness it fills"""
    h, w = img.shape[:2]; f = w * cam.mm / 36; at = lambda q: ((w / 2 + f * ((q - cam.eye) @ cam.r) / ((q - cam.eye) @ cam.f)), (h / 2 - f * ((q - cam.eye) @ cam.u) / ((q - cam.eye) @ cam.f)))
    for k, g in enumerate(had):
        if g <= .02 or th <= .04: continue
        a_, b_ = STEP5[k], mix(STEP5[k], STEP5[k + 1], g); cuts = [a_, *[c for c in ALONG5 if a_ + .01 < c < b_ - .01], b_]; m = np.zeros((h, w), np.uint8)
        for c0, c1 in zip(cuts, cuts[1:]):
            dn = -crash.NW if ALONG5[4] < .5 * (c0 + c1) < ALONG5[5] else np.array([0, 0, -1.]); d0, d1 = (crash.MITRE if min(abs(c - ALONG5[4]), abs(c - ALONG5[5])) < 1e-6 else dn for c in (c0, c1)); o, u_ = crash.THIN * (.5 - .5 * th), crash.THIN * (.5 + .5 * th); P = [at(edge5(c0) + d0 * o), at(edge5(c1) + d1 * o), at(edge5(c1) + d1 * u_), at(edge5(c0) + d0 * u_)]
            cv2.fillConvexPoly(m, np.round(np.array(P) * 16).astype(np.int32), 255, cv2.LINE_AA, 4)
        a = (m / 255.)[..., None].astype(np.float32); img[:] = img * (1 - a) + LIN[12] * a
def drawn5(img, cam, b, us):
    """what crosses: three straight lines from the hole to the point of the longest tooth, closing on it. us: for each of the seven, 0 it is all in the thing .. 1 it is all in the wreck"""
    h, w = img.shape[:2]; f = w * cam.mm / 36; at = lambda q: np.array(((w / 2 + f * ((q - cam.eye) @ cam.r) / ((q - cam.eye) @ cam.f)), (h / 2 - f * ((q - cam.eye) @ cam.u) / ((q - cam.eye) @ cam.f)))); px = w / 1920; m = np.zeros((h, w), np.uint8); e = at(EDGE5[1] - np.array([0, 0, crash.THIN * .5]))
    for k, q in enumerate(us):
        hd, tl = np.clip(q / .35, 0, 1) ** 1.5, np.clip((q - .60) / .40, 0, 1) ** 1.5         # it is tied at both ends while the hole empties: it is pulled, not thrown
        if hd - tl < .01: continue
        a_ = at(b.pore(k)[0]); d = e - a_; n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
        for j in (-1, 0, 1):
            wide = lambda x: n * j * px * mix(15., 1.5, x); th = lambda x: n * px * mix(1.9, 1.3, x); lo, hi = tl + .05 * abs(j) * (hd - tl), hd - .10 * abs(j) * (hd - tl); c0, c1 = a_ + d * lo + wide(lo), a_ + d * hi + wide(hi); cv2.fillConvexPoly(m, np.round(np.array([c0 - th(lo), c1 - th(hi), c1 + th(hi), c0 + th(lo)]) * 16).astype(np.int32), 255, cv2.LINE_AA, 4)
    a = (m / 255.)[..., None].astype(np.float32); img[:] = img * (1 - a) + LIN[12] * a
def K5(t, W, H, cam=None):
    tc, ts, tg = cue('comes_up'), cue('stops_short'), cue('goes_away'); cam = cam or crash.Aim((-20., -147., 15.), (-35., 0., 3.5), mm=37)
    tf, ta = cue('flinches'), cue('tries_again'); Q = path5(t); L_, f = beast._spline(Q); Hd = lambda q: np.maximum(L_ + head5(q), 60.); there = t < tg + 1.05; P = along(Q, float(Hd(t)), n=130); w = t - tg; v = t - ts
    # its lights: they are on before it comes, and rise into the picture one after another. There is a line, and where the lip comes to it they are drawn out, from the lip backwards: five of them, and when it has jerked away they come back, back to front; and once more, all of them, and those stay in the wreck
    of = lambda t0, d: float(np.clip((t - t0) / d, 0, 1)); us = [max(min(of(ts + .05 + .085 * k, .34), 1 - of(tf + .06 + .06 * (4 - k), .30)) if k < 5 else 0., of(ta + .34 + .08 * k, .36)) for k in range(7)]; lit = [1 - sm(.25, .75, q) for q in us]; had = [sm(.35, 1., q) for q in us]; th = 1 - sm(tg + .85, tg + 1.5, t); full = sum(had) / 7 * th
    crowd = .85 * sm(0, .13, v) * math.exp(-max(v - .13, 0) / .16) * math.cos(max(v - .13, 0) * 5.) if v > 0 else 0.
    gape = 1. + .75 * sm(ts - 1., ts - .1, t) - .85 * sm(tf, tf + .10, t) + .6 * sm(ta - .2, ta + .4, t) - 1.2 * sm(-.15, .25, w)
    b = paced(Beast(P, R5, side=(.10, -1, .30), gape=gape, turn=.35 * sm(1., ts, t) + .02 * t, lit=lit), Hd, t, crowd=crowd)
    dark = float(np.mean(lit)); near = sm(26, 3, np.linalg.norm(P[0] - Q5[-1])); up = sum(q * sm(-34, -16, b.pore(k)[0][2]) for k, q in enumerate(lit)); li = [crash.lamp((-23. + 8 * min(up / 3, 1.), -41., -3.5), 3.2 * min(up / 4, 1.) ** 1.2, 11., cls=12, only=2)] if up > .02 else []       # they light the edge, blue; and it is pale again when they are out
    li += [crash.lamp(edge5(.5 * (STEP5[k] + min(STEP5[k + 1], STEP5[k] + 26))) + np.array((0, 3., 2.2)), 1.3 * g * th, 9., cls=BLUE5) for k, g in enumerate(had) if g * th > .02]
    glow = [crash.lamp(e + crash.FACE * .5, .9, 2.2, cls=14, near=.6) for e in crash.EYES] + [crash.lamp(e + crash.FACE * 3.2 + (-1., 0, .5), .42, 7., cls=14, near=.6, only=2) for e in crash.EYES]
    img, Z = crash.draw(cam, W, H, lights=glow + li, far=.5 + .7 * full, edge=mix(1., .45, min(up / 3, 1.)), model=nook()); under(img, Z, cam)
    seen = sm(ts - 1.1, ts - .2, t) * (1 - sm(tg + .35, tg + .9, t)); taken5(img, cam, had, .62 * th)
    if there: draw(img, Z, cam, b, own=.05 * seen, pore=.88, nth=120, tight=2.0, lights=[light(P[0] + np.array((5., -5., 6.)), 4. * near * dark, 7., 12), light(P[0] + np.array((60., -90., 120.)), (.27 + .17 * dark) * seen, 400., 12)] + ([light(EDGE5[0] + np.array((0, -1., 1.)), 5. * full + 1.6 * had[0] * th, 17., 10)] if had[0] * th > .02 else []))
    if there: drawn5(img, cam, b, us)
    for q in late(): q.draw(img, Z, cam, t, tail=2.2 / 24)
    return burin.down(img, crash.SS)
if __name__ == '__main__':
    if sys.argv[1:] == ['bake']:
        for w in (640, 1280, 1920): wall7(w, w * 9 // 16); print('lamprey: the wall of H7 at', w)
