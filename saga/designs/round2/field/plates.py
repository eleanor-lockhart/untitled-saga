"""Four pictures of the cargo field. uv run python saga/designs/round2/field/plates.py 1 2 3 4 [--small | --mid]"""
from kit import *
import time
def rng(*a): return float(h2(*a))
FAM = [POD, DRUM, TANKS, SLAB, PIPES, NET]
def row(at, n0, n1, pitch, face, r, bend=lambda s: (0., 0.), keep=lambda k: True, blocks=9, fam=None, wild=.06):
    """a row is one orbit: things that go round together, one behind another, stay where they were left. Away along y, bent by `bend`"""
    out = []
    for k in range(n0, n1):
        if not keep(k): continue
        s = k * pitch; bx, bz = bend(s); b = math.floor((k + 40 + 3 * r) / blocks); kind = FAM[int(rng(b, r * 2.7 + 1) * 5.999)] if fam is None else fam
        loose = rng(k, r + 11.) < wild; j = 60. if loose else 5.
        out.append(thing(kind, (at[0] + bx, s, at[1] + bz), turn(face[0] + j * (rng(k, r) - .5), face[1] + j * (rng(k, r + 3) - .5), face[2] + (rng(k, r + 5) - .5) * j * 1.5 + 25 * b), (math.floor(b * 7 + r * 13) + (0 if rng(k, r + 8) < .75 else k),)))
    return out
PICK = (0, 4)
def field_1(W, H, ss):
    bend = lambda s: (1.6e-5 * s * s, -4.0e-5 * s * s)
    o = []; pitch = 54.; rows = [(-46 - 104 * i + 30 * (j % 2), 104 * j + 14 * i - 30, i * 10 + j) for i in range(4) for j in range(-1, 3)]; pick = PICK
    for x, z, r in rows:
        o += row((x, z), 0, 120, pitch, (10 + 4 * (r % 3), 6 * (r % 5) - 10, 37 * r), r, bend, keep=lambda k: rng(k, r + 21.) > .07 and (r, k) != pick, blocks=11)
    cam = Cam((52, -10, 26), (-62, 300, 4), 30, roll=-12)
    V1 = (toward(cam, 1660, 1830), 38., (.96, .16, .22), 1.28, .24, cam.u + .16 * cam.r, 80)
    x, z, r = next(q for q in rows if q[2] == pick[0]); k = pick[1]; bx_, bz_ = bend(k * pitch); g = np.array([x + bx_, k * pitch, z + bz_]); r = pick[0]; o.append(thing(POD, g, turn(-14, 12, 20), (1.,)))
    R_ = turn(196, -38, 10); pos = g - R_[0] * 30 + R_[2] * 3 + R_[1] * 2; ya, pi, v = aim_angles(pos, R_, g); o.append(thing(TUGK, pos, R_, (1.7, ya, pi))); lp = lamp_at(pos, R_)
    tx, ty, _ = project(cam, pos, 1920, 1080); o = [v_ for v_ in o if v_[0] == TUGK or np.allclose(v_[1:4], g) or np.hypot(project(cam, v_[1:4], 1920, 1080)[0] - tx, project(cam, v_[1:4], 1920, 1080)[1] - ty) > 95]      # room round it
    L = [sun((.80, -.34, .50), 1.15), sun((.3, .8, -.5), .16, -1), lampl(lp, v, 4., 60, 15, 6)]
    pl = planet(*V1)
    n_, ar = pl[:3], pl[3]; hid = lambda v_: v_[2] > 900 and math.acos(np.clip((v_[1:4] - cam.eye) @ n_ / np.linalg.norm(v_[1:4] - cam.eye), -1, 1)) < ar * .935; o = [v_ for v_ in o if not hid(v_)]      # they go round behind it
    def after(img, Z, w, h): beamlines(img, Z, cam, lp, v, 12, .6, 7, 40, stop=29); lamp(img, Z, cam, lp, 3.2, 3, 5., 1.6)
    return draw(o, cam, L, W, H, ss, amb=.04, haze=1400., casters=False, pl=pl, stars=.10, after=after)
def field_2(W, H, ss):
    """the taking: hands shut behind the discs, and the row it came out of going on without it"""
    at = np.array([0., 0., 0.]); R_ = turn(-46, -4, 15); g = at + R_[0] * LOAD[0] + R_[2] * LOAD[2]; ya, pi, v = aim_angles(at, R_, g + R_[1] * -.6 + R_[0] * 1.8 + R_[2] * 1.4); lp = lamp_at(at, R_)
    o = [thing(TUGK, at, R_, (1., ya, pi)), held(at, R_, POD, 3., .3)]
    d = np.array([-.93, .36, .06]); d /= np.linalg.norm(d); base = np.array([5., 52, 17.])
    for k in range(-3, 60):
        for q, (off, fam) in enumerate((((0, 0, 0), POD), ((58, 60, 40), DRUM), ((60, 120, -50), TANKS), ((-10, 190, 62), SLAB), ((160, 260, 4), PIPES))):
            if q == 0 and k == 0: continue
            p = base + d * k * (33 if q == 0 else 40) + np.array(off, float) + np.array([0, 0, -6e-3 * k * k]); o.append(thing(fam, p, turn(30 + 5 * rng(k, q), 6 * q - 9 + 5 * rng(k, q + 3), 40 * q + 9 * rng(k, q + 5)), (3. if q == 0 and rng(k, 2.) < .7 else q * 3. + 1,)))
    cam = Cam((-5.4, -57, 9.3), (.3, 0, 1.2), 42, roll=-8)
    L = [sun((.62, -.42, .62), 1.15), sun((-.8, -.3, -.4), .36, -1), lampl(lp, v, .62, 12, 12, 24, near=4.5)]
    pl = planet((.42, 1., -.46), 15., (.9, -.3, .5), .80, .7, (.3, .1, .95), 40)
    def after(img, Z, w, h): lamp(img, Z, cam, lp, 0, 3, 9., 2.2, disc=False)
    return draw(o, cam, L, W, H, ss, amb=.10, haze=420., casters=True, pl=pl, stars=.10, after=after, pitch=7.)
def train(at, R_, bays, full, seed=0., first=18.):
    """a train being made up: six strings of cargo round a bare lattice, thinner toward the tail. Its engine's middle is at `at`"""
    X, Y, Z = R_; o = [thing(ENGINE, at, R_, rad=27.)]; mid = first + 14.4 * bays / 2; o.append(thing(SPINE, at - X * mid, np.array([X, Y, Z]), (7.2 * bays,), rad=7.2 * bays + 9))
    for b in range(bays):
        for k in range(6):
            fam = FAM[[0, 1, 2, 4, 0, 1][(k + b // 3) % 6]]
            if h2(b * 1.7 + seed, k * 3.1) > full(b): continue
            a = k * math.pi / 3; U = Y * math.cos(a) + Z * math.sin(a); o.append(thing(fam, at - X * (first + 14.4 * (b + .5)) + U * 6.2, np.array([X, U, np.cross(X, U)]), (math.floor((b + k * 5) / 2) * 3. + seed + k,)))
    return o
def hands(at, R_, s, roll, L, x1, x2, load, queue, first=18.):
    """a gantry clamped on the train s metres behind the engine, turned about it by roll; and what is waiting at either end of its beam, coming in out of the dark"""
    X, Y, Z = R_; c, q = math.cos(math.radians(roll)), math.sin(math.radians(roll)); U = Y * c + Z * q; V = np.cross(U, X); G = np.array([U, X, np.cross(U, X)]); p = at - X * (first + s); o = [thing(GANTRY, p, G, (L, x1, x2), rad=math.hypot(L + 3, 34))]
    for x, k in ((x1, load[0]), (x2, load[1])):
        if k is not None: o.append(thing(k, p + U * x + G[2] * 8., np.array([X, U, np.cross(X, U)]), (3. if x == x1 else 9.,)))
    for side, n, fam, sd in queue:
        for i in range(n): o.append(thing(fam, p + U * side * (L + 16 + 27 * i) + G[2] * 8 + X * (1.5 * math.sin(i * 2.)), np.array([X, U, np.cross(X, U)]) @ turn(3 * math.sin(i), 4 * math.sin(i * 1.7), 0).T, (sd,)))
    return o
def field_3(W, H, ss):
    """a train being made up. Nothing here is under anything: the beams stand out from it at every angle, and what they hand along keeps coming until somebody stops it"""
    v = [float(q) for q in os.environ.get('V3', '110 60 52 150 40 -146 150 0').split()]
    at = np.array([-44., -20., -14.]); R_ = turn(v[5], -12, 28); full = lambda b: 1. if b < 5 else (.80 if b < 8 else (.30 if b < 10 else .0))
    o = train(at, R_, 13, full, 4.)
    o += hands(at, R_, v[3], v[0], 42., 31., -28., (TANKS, DRUM), ((1, 9, TANKS, 9.), (-1, 9, POD, 3.)))
    o += hands(at, R_, v[4], v[1], 42., 24., -20., (PIPES, POD), ((1, 9, PIPES, 2.), (-1, 9, SLAB, 14.)))
    c = o.pop(-18 + int(v[7])); U = c[4:13].reshape(3, 3)[1]; T_ = np.array([-U, R_[0], np.cross(-U, R_[0])]); pos = c[1:4] - T_[0] * LOAD[0] - T_[2] * LOAD[2]; o += [thing(TUGK, pos, T_, (1., 0., -.5)), held(pos, T_, PIPES, 2.)]; lp = lamp_at(pos, T_)      # the tug bringing the next one
    cam = Cam((-40, -v[6], -10), (6, 20, 12), 26, roll=v[4])
    L = [sun((-.62, -.60, .50), 1.2), sun((.5, -.5, -.6), .30, -1)]
    L.append(lampl(lp, T_[0] - .5 * T_[2], 3., 16, 30, 10, near=1.2)); pl = planet(toward(cam, 40, 1420), 24., (-.92, .22, .20), 1.25, .35, cam.u * .9 + cam.r * .4 + cam.f * .1, 60)
    def after(img, Z, w, h): lamp(img, Z, cam, lp, 2.6, 3, 4.5, 1.5, hide=6)
    return draw(o, cam, L, W, H, ss, amb=.06, haze=520., casters=True, pl=pl, stars=.10, after=after, pitch=6.5)
def field_4(W, H, ss):
    """where a tug sleeps: in the row, in the slot of the one it took away, with its lamp left on"""
    v = [float(q) for q in os.environ.get('V4', '-60 .96 0').split()]
    A_ = np.array([.30, -.94, -.08]); A_ /= np.linalg.norm(A_); d = np.array([.80, .52, .24]); d /= np.linalg.norm(d); o = []; pitch = 23.; me = 1; fams = [DRUM, None, TANKS, POD, POD, SLAB, DRUM, DRUM, PIPES, TANKS, TANKS, POD]
    def frame_of(k, r=0.): Y = np.cross([0, 0, 1.], A_); Y /= np.linalg.norm(Y); Z = np.cross(A_, Y); a = math.radians(r); return np.array([A_, Y * math.cos(a) + Z * math.sin(a), Z * math.cos(a) - Y * math.sin(a)])
    P0 = np.array([-22., 0., -9.]); ends = []
    for k in range(-1, 46):
        p = P0 + d * pitch * k + np.array([0, 0, -.0035 * pitch * k * k * .3]); p = p + 1.2 * np.array([rng(k, 1.) - .5, rng(k, 2.) - .5, rng(k, 3.) - .5]); F_ = frame_of(k, 360 * rng(k, 5.) if k != me else v[0]) @ turn(8 * (rng(k, 7.) - .5), 8 * (rng(k, 8.) - .5)).T
        if k == me: T_ = F_; at = p - T_[0] * 0; ends.append((at - T_[0] * 9.4, at - T_[0] * 9.4)); continue
        o.append(thing(fams[(k - 0) % 12], p, F_, (3. * (k // 3) + 1,))); ends.append((p - F_[0] * 6.9, p + F_[0] * 6.9))
    for k in range(min(len(ends) - 1, 16)): o.append(line(ends[k][0], ends[k + 1][0], k * 1.3, 3.2))
    for q, (x, y, z, f) in enumerate(((60, 150, 70, PIPES), (-150, 300, -70, SLAB), (150, 260, -40, DRUM), (-20, 330, 40, TANKS))):
        for k in range(-8, 40): o.append(thing(f, np.array([x, y, z]) + d * pitch * 1.5 * k + np.array([0, 0, -.0035 * pitch * k * k * .5]), frame_of(k, 60 * q), (q * 3. + 2,)))
    nb = next(q for q in o if q[0] == fams[me + 1]); ya, pi, u = aim_angles(at, T_, nb[1:4] + nb[4:7] * 1.5); lp = lamp_at(at, T_); o.append(thing(TUGK, at, T_, (v[1], ya, pi)))
    cam = Cam((-30, -56, 0), (4, 4, 0), 32, roll=-5)
    L = [sun((-.80, .20, .55), 1.1), sun((.3, -.8, -.4), .16, -1), lampl(lp, u, 1.35, 26, 17, 13, near=1.2)]
    pl = planet(toward(cam, 1250, 1500), 30., (-.55, -.45, .55), .75, .6, (.2, .1, .95), 60)
    def after(img, Z, w, h): beamlines(img, Z, cam, lp, u, 16, .4, 7, 30, near=1.3, stop=float(np.linalg.norm(nb[1:4] - lp)) - 1); lamp(img, Z, cam, lp, 4., 3, 7., 1.8)
    return draw(o, cam, L, W, H, ss, amb=.05, haze=330., casters=True, pl=pl, stars=.12, after=after, pitch=6.5)
PLATES = {1: field_1, 2: field_2, 3: field_3, 4: field_4}
if __name__ == '__main__':
    W, H, ss = (640, 360, 3) if '--small' in sys.argv else (960, 540, 2) if '--mid' in sys.argv else (1920, 1080, 2)
    for a in sys.argv[1:]:
        if a.isdigit():
            t = time.time(); im = PLATES[int(a)](W, H, ss)
            if W == 1920: save(OUT / f'field_{a}.png', im)
            small(f'field_{a}', im); print(a, W, round(time.time() - t, 1), 's')
