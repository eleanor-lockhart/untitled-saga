"""Four pictures of one yard. uv run python saga/designs/yard/plates.py 1 2 3 4 [--small | --mid]"""
import sys, math, time, inspect, os
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import numpy as np, cv2
from numba import njit
import burin, planet, kit, ships
from burin import Cam, light, ln, clamp
from kit import person, yard, bx, hyp, C0, C3, HULL, ROOF, METAL, HOOP, HOLE, PANE
from ships import elevator, train, shuttle, lampbearer
def hard_sun():
    """burin's tracer with one line changed. Raw sun in vacuum has no soft edge, and the repeated stacks report short safe steps, which its soft
    edge would take for near misses and darken; so a directional light here only asks whether something is in the way"""
    src = inspect.getsource(burin.trace); a, b = "sh = min(sh, 26 * d / s)", "for _ in range(90)"; assert a in src and b in src
    ns = dict(vars(burin)); exec(src.replace("if mm != q[12]: " + a, "if mm != q[12] and q[0] != 0: " + a).replace(b, "for _ in range(200)"), ns); return ns["trace"]
trace = hard_sun()
SUN = (-.80, -.34, .42); DOWN = planet.centre()
CAP = np.full(64, 9., np.float32)
for k_, v_ in kit.CAP.items(): CAP[k_] = v_
TRY = [float(a) for a in os.environ.get('SKY', '').split()]                   # SKY="du dv": slide the ground under the yard, to choose a moment
TWIN = 32                                                                   # material + 32: the same thing with only the planet to light it
RAMP = {**planet.RAMP, **kit.RAMP}; R = np.zeros((64, 8), np.int64); NR = np.full(64, 2, np.int64); OWN = np.zeros(64, np.int64); OWN[planet.OWN + kit.OWN] = 1
for k_, v_ in RAMP.items():
    R[k_, :len(v_)] = v_; NR[k_] = len(v_)
    if k_ >= 10: g_ = [0, 1, 2, 14]; R[k_ + TWIN, :4] = g_; NR[k_ + TWIN] = 4; OWN[k_ + TWIN] = 1
# ---------------------------------------------------------------- where each ship is
@njit(fastmath=True)
def scene1(x, y, z, P):
    d, m = yard(x, y, z, P)
    if x > 90 and x < 222:                                                      # the queue at its foot
        i = math.floor(x / 19.); t = min(bx(x - (i + .5) * 19, y - 4, z - 2.0, 6.095, 1.22, 1.295), hyp(max(9.5 - abs(x - (i + .5) * 19), 0.), hyp(max(abs(y - 4) - 1.3, 0.), max(abs(z - 2) - 1.4, 0.))) + .4)
        if t < d: d = t; m = C0 + int(i) % 3
    t, mm = elevator(x - 268, y - 4, z)
    if t < d: d = t; m = mm
    return d, m
@njit(fastmath=True)
def bend(x, y, P):
    """the line the train lies on: straight along the pier, then a bend of radius P[12] about (P[10], P[11]) toward us. s from the nose"""
    qx, qy = x - P[10], y - P[11]; r = P[12]; end = r * (math.pi / 2 - P[13])
    if qx < 0: return end - qx, qy - r
    return (math.pi / 2 - math.atan2(qx, qy) - P[13]) * r, hyp(qx, qy) - r
@njit(fastmath=True)
def scene2(x, y, z, P):
    d, m = yard(x, y, z, P); s, l = bend(x, y, P); t, mm = person(l + 3.2, s - 5.5, z - P[14] - 11.3)
    if t < d: d = t; m = mm
    t, mm = train(s, l, z - P[14], P[15])
    if t < d: d = t; m = mm
    return d, m
@njit(fastmath=True)
def scene3(x, y, z, P):
    d, m = yard(x, y, z, P); x -= P[10]; y -= P[11]; z -= P[12]
    u, v, w = x * P[13] + y * P[14] + z * P[15], x * P[16] + y * P[17] + z * P[18], x * P[19] + y * P[20] + z * P[21]
    t, mm = shuttle(u, v, w)
    if t < d: d = t; m = mm
    return d, m
@njit(fastmath=True)
def scene4(x, y, z, P):
    d, m = yard(x, y, z, P); m = HOLE if m == PANE else m; x -= P[10]; y -= P[11]; z -= P[12]
    u, v, w = x * P[13] + y * P[14] + z * P[15], x * P[16] + y * P[17] + z * P[18], x * P[19] + y * P[20] + z * P[21]
    t, mm = person((v + 6) * .7 - (u - 17) * .7, (v + 6) * .7 + (u - 17) * .7, w - 11.5)
    if t < d: d = t; m = mm
    t, mm = lampbearer(u, v, w)
    if t < d: d = t; m = mm
    return d, m
@njit(fastmath=True)
def phase1(x, y, z, nx, ny, nz, m, P):
    if x > 206 and m == HULL: return z * 1.1
    if x > 206 and m == ROOF: return x * 1.1
    return kit.phase(x, y, z, nx, ny, nz, m, P)
@njit(fastmath=True)
def phase2(x, y, z, nx, ny, nz, m, P):
    if m >= C0 and m <= C0 + 4 and y < -20 and x > P[10] - 260:
        s, l = bend(x, y, P); return s * 3.4
    if m == HULL: return z * 2.2 + .6 * math.sin(math.hypot(x, y) * .5)
    return kit.phase(x, y, z, nx, ny, nz, m, P)
@njit(fastmath=True)
def local(x, y, z, P): x -= P[10]; y -= P[11]; z -= P[12]; return x * P[13] + y * P[14] + z * P[15], x * P[16] + y * P[17] + z * P[18], x * P[19] + y * P[20] + z * P[21]
@njit(fastmath=True)
def phase3(x, y, z, nx, ny, nz, m, P):
    u, v, w = local(x, y, z, P)
    if m == HULL: k = max(1 - min(abs(u) / 122., 1.) ** 2.3, .02); return math.atan2(w / (12.5 * k ** .72 + .9), abs(v) / (18.5 * k + .9)) * 24                          # the grain runs from point to point
    if abs(u) < 70 and abs(v) < 13 and abs(w) < 9 and m >= C0 and m <= C0 + 4: return u * 3.4
    return kit.phase(x, y, z, nx, ny, nz, m, P)
@njit(fastmath=True)
def phase4(x, y, z, nx, ny, nz, m, P):
    u, v, w = local(x, y, z, P)
    if m == HULL: return u * 2.2
    if m == HOOP: r = hyp(v, w); return math.atan2(u - math.floor(u / 23. + .5) * 23., r - 31.) * 3 if r > 29 else r * 3
    if hyp(u, hyp(v, w)) < 40 and m >= C0 and m <= C0 + 4: return u * 3.4
    return kit.phase(x, y, z, nx, ny, nz, m, P)
def turn(yaw, pitch, roll):
    """rows: the ship's own x, y, z axes in the yard; yaw from +x toward +y, nose up, rolled about its length"""
    a, b, c = (math.radians(q) for q in (yaw, pitch, roll)); X = np.array([math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b)]); Y = np.array([-math.sin(a), math.cos(a), 0.]); Z = np.cross(X, Y)
    return np.array([X, Y * math.cos(c) + Z * math.sin(c), Z * math.cos(c) - Y * math.sin(c)])
def put(P, at, rot): P[10:13] = at; P[13:22] = rot.ravel(); return P
def yardP(person=(150, -8, 0, 0), c1=(-30, -40, 24), c2=(-140, 1.25), bare=120): P = np.zeros(24); P[:4] = person; P[4:7] = c1; P[7:9] = c2; P[9] = bare; return P
def lamps(P): return [light(1, (P[4], -20, 40), .9, 14, 26), light(1, (168, -24, 16), .9, 14, 22), light(1, (60, -34, 8), .7, 14, 26), light(1, (-90, -34, 8), .7, 14, 26)]
def glow_rings(img, Z, cam, at, r0, r1, n, W, H, reg=15):
    """a lamp in a vacuum has no halo; an engraver gives it one"""
    x, y = press_project(cam, at, W, H); far = np.linalg.norm(np.array(at) - cam.eye); px = W * cam.mm / 36 / far; j, i = np.mgrid[:H, :W].astype(np.float32); r = np.hypot(i - x, j - y) / px
    a0 = np.arctan2(j - y, i - x) / (2 * np.pi); ring = np.floor((r - r0) / ((r1 - r0) / n)); cut = (np.sin(a0 * 2 * np.pi * 3 + ring * 2.4) + .8 * np.sin(a0 * 2 * np.pi * 7 + ring * 5.1)) * .5        # the farther out, the more the burin skips
    pitch = (r1 - r0) / n; f = np.abs((r - r0) / pitch % 1 - .5) * pitch; k = np.clip(1 - (r - r0) / (r1 - r0), 0, 1); a = np.clip((pitch * .30 * k ** .8 * np.clip(1.25 - np.maximum(cut - .55 + .16 * ring, 0) * 3, 0, 1) - f) * px + .5, 0, 1) * (r > r0) * (r < r1) * (Z > far - 40); a = a[..., None]; return img * (1 - a) + burin.LIN[reg] * a
def press_project(cam, p, W, H):
    v = np.array(p, float) - cam.eye; d = v @ cam.f; f = W * cam.mm / 36; return W / 2 + f * (v @ cam.r) / d, H / 2 - f * (v @ cam.u) / d
def shoot(scene, phase, cam, P, L, W, H, ss, hull=.8, sky=(0., 0., planet.TILT), az=0., thru=-1, amb=.05, sun=1.6, earth=.62, far=2500., after=None):
    if TRY: sky = (*TRY, sky[2])
    w, h = W * ss, H * ss; C = cam.row(); L = [light(0, SUN, sun, 10, skip=thru), light(0, DOWN, earth, 14)] + L
    M, T, F, K, Z = trace(scene, phase, w, h, C, P, np.array(L, float), far, amb, .5 / cam.mm * 36 / w)
    T[M == HULL] *= hull
    T = np.minimum(T, CAP[np.maximum(M, 0)])
    lit = (M >= 10) & (K == 14) & (OWN[np.maximum(M, 0)] == 0); M[lit] += TWIN
    T[OWN[np.maximum(M, 0)] * (M < 32) == 1] = 1.
    planet.prairie(M, T, F, K, Z, planet.swing(C, az), planet.params(cam, w, *sky))
    img = burin.engrave(M, T, F, K, R, NR, OWN, 6.5 * ss * W / 1920, .10, burin.LIN)
    if after: img = after(img, Z, w, h)
    return burin.down(img.astype(np.float32), ss)
def elevator_plate(W, H, ss):
    P = yardP(person=(204, -10.5, 0, .3), c1=(62, -38, 26), c2=(-60, 1.2), bare=50)
    cam = Cam((64, -272, 30), (188, 0, 34), 28)
    return shoot(scene1, phase1, cam, P, lamps(P), W, H, ss, hull=1., sky=(.075, .115, 32.5), az=-7., thru=kit.TRUSS)
def train_plate(W, H, ss):
    P = yardP(person=(0, 0, -900, 0), c1=(66, -44, 14), c2=(-90, 1.2)); P[10:16] = 60, -300, 255, .18, -13, 44
    cam = Cam((281, -340, 10), (273, -230, 1), 27)
    return shoot(scene2, phase2, cam, P, lamps(P), W, H, ss, hull=1.15)
def shuttle_plate(W, H, ss):
    rot = turn(24, 10, 44); at = np.array([16, -130, 6.]); P = put(yardP(person=(*(at - rot[0] * 76 - rot[1] * 5 + rot[2] * 4.1), .4)), at, rot)
    cam = Cam((-30, -354, 40), (6, -80, 6), 28)
    return shoot(scene3, phase3, cam, P, lamps(P), W, H, ss, hull=1.7, sky=(.10, 0., 27.))
def lamp_plate(W, H, ss):
    rot = turn(-22, 7, 0); at = np.array([16, -190, 52.]); P = put(yardP(person=(0, 0, -900, 0), c1=(161, -36, 20), c2=(-150, 1.25)), at, rot); lamp = at + rot[0] * 61.6 + rot[2] * 7
    cam = Cam((48, -342, 28), (42, -200, 37), 26)
    return shoot(scene4, phase4, cam, P, lamps(P) + [light(1, lamp, 2.6, 15, 34, skip=kit.FLAME, near=5.)], W, H, ss, hull=.85, sky=(.20, 0., 31.), after=lambda i, Z, w, h: glow_rings(i, Z, cam, lamp, 5, 17, 6, w, h))
PLATES = {1: elevator_plate, 2: train_plate, 3: shuttle_plate, 4: lamp_plate}
if __name__ == '__main__':
    W, H, ss = (640, 360, 2) if '--small' in sys.argv else (960, 540, 2) if '--mid' in sys.argv else (1920, 1080, 2)
    out = ROOT / 'out/designs'; out.mkdir(parents=True, exist_ok=True)
    for a in sys.argv[1:]:
        if a.isdigit():
            t = time.time(); im = PLATES[int(a)](W, H, ss)[..., ::-1]; name = out / (f'yard_{a}.png' if W == 1920 else f'yard_{a}_test.png'); cv2.imwrite(str(name), im); print(name, W, round(time.time() - t, 1), 's')
