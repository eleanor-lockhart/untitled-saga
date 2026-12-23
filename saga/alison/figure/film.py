"""G1 to G7: the bodies. PAGE.md, "figure"."""
import crimson, math, sys
import numpy as np
from people import *
from burin import Cam, light
from ease import sm, mix, keys, two
import clock, engine as E
C = clock.cue
def on2(t): return two(t)
# ------------------------------------------------------------------ G1: the corridor. Everybody's floor is below; the right wall is hers
WALL, FLOOR, LAMP, DOOR, FURN, RIBM, RAIL = range(1, 8)
CR = {WALL: [0, 1, 2, 3], FLOOR: [0, 0, 1, 2, 3], LAMP: [14, 15], DOOR: [15, 15], FURN: [0, 1, 2, 8], RIBM: [0, 1, 2, 3], RAIL: [0, 1, 8, 9]}
XR, XL, ZF, ZC, YD = 1.35, -3.0, -1.25, 1.45, 8.5
@njit(fastmath=True)
def corridor(x, y, z, P):
    k = y / 1.5; f = abs(k - math.floor(k) - .5) * 1.5; rib = clamp((f - .62) * 14, 0., 1.) * .08; wx = min(XR - x, x - XL); pan = .014 * clamp((abs(abs(z) - .62) - .012) * 200, -1., 0.); d = wx - (rib if x < 0 else rib * .25) - pan; m = RIBM if rib > .02 else WALL
    c = (min(XR - x, x - XL) + (ZC - z)) * .7071 - .30 - rib * .6; d = min(d, c, ZC - z - rib)
    g = y * 8; g = abs(g - math.floor(g) - .5); h = x * 8; h = abs(h - math.floor(h) - .5); q = z - ZF + .012 * clamp((.30 - min(g, h)) * 9, 0., 1.)
    if q < d: d = q; m = FLOOR
    q = box(x + .5, 0., z - ZC + .03, .055, 1., .035, .01); k2 = y / 3.; q = max(q, abs(k2 - math.floor(k2) - .5) * 3. - 1.05)
    if q < d: d = q; m = LAMP
    q = max(YD - y, -box(x + 1.7, y - YD, z - ZF - 1.05, .62, .5, 1.05, .12))
    if q < d: d = q; m = WALL
    q = YD + .45 - y
    if q < d: d = q; m = DOOR
    q = min(box(x - XL - .30, y - 3.4, z - ZF - .44, .26, .9, .03, .012), box(x - XL - .30, abs(y - 3.4) - .7, z - ZF - .21, .03, .03, .21, .004), box(x - XL - .06, y - 3.4, z - ZF - .82, .03, .9, .14, .01))       # a bench that stands on the floor
    if q < d: d = q; m = FURN
    q = max(math.hypot(x - XL - .10, z + .15) - .022, -9.)
    if q < d: d = q; m = RAIL
    q, mm = people(x, y, z, P)
    if q < d: d = q; m = mm
    return d * .92, m
@njit(fastmath=True)
def corridor_ph(x, y, z, nx, ny, nz, m, P):
    if m >= 32: return people_phase(x, y, z, m, P)
    if m == FLOOR: return y * 46
    if abs(nz) > .8: return x * 60
    if m == FURN: return z * 150 + y * 20
    return z * 56 + (x * 40 if abs(nx) < .9 else 0.)
WA = frame((0, -1, 0), (-1, 0, 0)); Y0, ZW = 3.55, .10
def g1_her(t):
    w, y = walk(t, step=.62, T=.92, lead=.35)
    return pose('alison', (XR - .02, Y0 - y, ZW), WA, look=(-1.4, -1.5, .1) if t < C('passer') - .3 or t > C('passer') + 1.3 else (-2.2, 2.6, .1), turnmax=38, act={}, **w)
def g1_him(t):
    w, y = walk(t, step=.58, T=1.0, lead=.1, who='engineer', float_arms=.3); u = C('passer'); w['head'] = (keys(t, (u - .5, 0), (u - .2, -62), (u + .9, -62), (u + 1.3, 0)), keys(t, (u, 4), (u + .22, 26), (u + .5, 2)), 0); w['gripr'] *= .6; w['gripl'] *= .6
    return pose('engineer', (-2.05, 1.35 + y, ZF), frame((0, 1, 0)), **w)
def G1(t, W, H):
    t = on2(t); a, b = g1_her(t), g1_him(t); cam = Cam((-1.5, -1.75, .10), (.06, 1.55, -.02), 25)
    L = [light(1, (-.5, -.4, 1.3), 1.5, 15, 1.5), light(1, (-.5, 3.6, 1.3), 1.6, 15, 1.7), light(1, (-1.7, 8.2, -.2), 1.5, 15, 2.6), light(1, (-1.9, .2, .5), .8, -1, 2.0, skip=-2)]
    def over(img, Z, cm):                                                        # step, glint: what the heels hold with, seen at the edge
        for p, up in ((a, np.array([-1., 0, 0])), (b, np.array([0, 0, 1.]))):
            for k in 'rl':
                g = p['P'][160 + (8 if k == 'r' else 9)]
                if g > .1: h = p['heel'][k] + up * .012; f = p['A'][1]; w = .007 + .020 * max(g - .55, 0) / .45; glow(img, Z, cm, [h - f * .055, h + f * .055], [w, w], 12 if g > .6 else 11, 10 if g > .8 else 12 if g > .6 else 11)
    return picture(corridor, corridor_ph, cam, pack([a, b]), L, [(a, lambda s: heads(g1_her(t - s))), (b, None)], CR, W, H, t=t, far=20., own=(FLOOR, LAMP, DOOR, WALL, RIBM), over=over, key=(-.6, -.4, .6), rims=(((-.35, .9, -.1), .97, 15, .5), ((-.9, -.1, -.3), .9, 14, .5)))
# ------------------------------------------------------------------ G2: the long tube, from behind her
TUBE, RINGL, LADDER = 1, 2, 3
TR = {TUBE: [0, 0, 1, 2, 3], RINGL: [14, 15], LADDER: [0, 1, 2, 3, 9]}
@njit(fastmath=True)
def tube(x, y, z, P):
    r = math.hypot(x, z); yy = y + P[2]; a = math.atan2(z, x); k = yy / 2.6; f = (k - math.floor(k) - .5) * 2.6; g = a * 12 / (2 * math.pi); g = abs(g - math.floor(g) - .5)
    d = 1.25 - r - .035 * clamp((abs(f) - 1.10) * 20, 0., 1.) + .02 * clamp((g - .42) * 30, 0., 1.); m = TUBE
    q = math.hypot(max(abs(f) - .05, 0.), r - 1.20) - .028
    if q < d: d = q; m = RINGL
    q = min(math.hypot(x - .25, z + 1.08) - .022, math.hypot(x + .25, z + 1.08) - .022); u = yy / .42; u = (u - math.floor(u) - .5) * .42; q = min(q, max(math.hypot(u, z + 1.08) - .018, abs(x) - .25))
    if q < d: d = q; m = LADDER
    q, mm = people(x, y, z, P)
    if q < d: d = q; m = mm
    return d * .9, m
@njit(fastmath=True)
def tube_ph(x, y, z, nx, ny, nz, m, P):
    if m >= 32: return people_phase(x, y, z, m, P)
    return math.atan2(z, x) * 34 if m == TUBE else (y + P[2]) * 60
PULL = [.25, 1.75, 3.25]                                                        # her hands take a rung
def g2_far(t): return sum(1.75 * (1 - math.exp(-max(t - a, 0.) * 1.0)) for a in PULL) + 1.0 * t
def g2_her(t):
    A = frame((0, .28, -1), (0, 1, .20)); A = spin(A, (0, 0, 1), 14 * math.sin(t * .8)); k = max([a for a in PULL if a <= t + .45], default=PULL[0]); u = t - k
    reach = sm(-.45, -.05, u) * (1 - sm(.0, .55, u)); right = PULL.index(k) % 2 == 0; back = sm(.05, .6, u) * (1 - sm(1.0, 1.4, u))
    hi, lo, rest = (.16, .30, 1.98), (.30, .10, .82), (.36, .12, 1.10); f = lambda on: tuple(mix(mix(c, a, reach if on else 0), b, back if on else .5) for a, b, c in zip(hi, lo, rest)); m = lambda v: (-v[0], v[1], v[2])
    s = math.sin(t * 2.2)
    return pose('alison', (.05 * math.sin(t), 2.25, -.20 + .05 * math.sin(t * 1.3)), A, hips=(0, 0, -.02), chest=(8 * reach * (1 if right else -1), -6 - 8 * reach, 0), head=(0, -34, 0), footr=(.10, -.10 - .10 * s, .02, 6, 42), footl=(-.10, -.10 + .10 * s, .06, 6, 42), handr=f(right), handl=m(f(not right)), curlr=.6, curll=.6)
def G2(t, W, H):
    a = g2_her(on2(t)); y = g2_far(t); cam = Cam((-.36, .12, .44), (.05, 4.0, -.20), 25, roll=-6 + 3 * math.sin(t * .5)); L = [light(1, (-.4, -1.2, .9), .30, -1, 1.6, skip=-2)]
    for k in range(-1, 5): yr = (math.floor(y / 2.6) + k + .5) * 2.6 - y; L.append(light(1, (0, yr, .85), 1.25 * float(np.clip((yr + 2.6) / 1.5, 0, 1)), 15, 1.0))
    r = [y]; return picture(tube, tube_ph, cam, pack([a], r), L, [(a, None)], TR, W, H, t=t, far=40., own=(TUBE, RINGL, LADDER), key=(0, .4, .9), amb=.05, rims=(((-.7, .6, -.3), .97, 14, .35), ((.8, .4, -.3), .95, 14, .5)))
# ------------------------------------------------------------------ the engine room
def stand(who, x, y, face, **kw): return pose(who, (x, y, 0), frame(face), **{**dict(gripr=.5, gripl=.5), **kw})
def arc(t, *ks):
    """((time, pose dict), ...): held, then quick. A third item is how many seconds the move INTO that pose takes, before its time"""
    d = ks[0][1]
    for a, b in zip(ks, ks[1:]):
        w = b[2] if len(b) > 2 else .17
        if t >= b[0]: d = b[1]
        elif t > b[0] - w: u = (t - b[0] + w) / w; return blend(a[1], b[1], u * u * (3 - 2 * u))
        else: return a[1]
    return d
def G3(t, W, H):
    t = on2(t); u, k = C('spanner_goes'), C('skin_rings'); v0 = np.array([-.66, -.80, 1.46]); v1 = np.array([3.0, -.1, 1.62])
    let = sm(u - .10, u + .20, t); hand = np.array([-.76, -.80, 1.40]) + np.array([.10, 0, .04]) * sm(u - .5, u, t) - np.array([.02, 0, .16]) * sm(u + .7, u + 1.4, t)
    her = stand('alison', -1.22, -.55, (1, -.30, 0), handr=(.30, .16, .98), handl=(-.28, .1, 1.0), handr_w=hand, elbr=(.8, -.3, -.8), fr=(.1, 1, .25), nr=(-.3, .2, 1), curlr=.85 * (1 - let) + .02, act=dict(corner=.0), chest=(-12, 3, 0), hips=(.02, 0, 0), look=(v0 if t < u + .25 else v0 + (v1 - v0) * min((t - u) / (k - u), 1)) + (0, 0, .05))
    s = (t - u) / (k - u); p = hand + (.12, .0, .05) if s < 0 else v0 + (v1 - v0) * s; an = max(t - u, 0) * 2.4; ax = np.array([math.cos(.5 + an) * .5, -.35, math.sin(.5 + an)]); obj = (*p, *ax)
    if s > 1: p = v1 + np.array([2.6, .0, .1]) * (t - k); obj = (*p, *ax) if t < k + 1.4 else None
    L = E.lights(t); L.append(light(1, (.6, -1.8, 2.7), 1.3, -1, 1.6, skip=-2)); return E.shot(E.cam((-.95, -3.55, 1.42), (.40, .4, 1.28), 25), [her], t, W, H, hits=[(v1[1], v1[2], k, 1.15)], obj=obj, L=L, hist=[None])
# ------------------------------------------------------------------ things in the engine room's air (common/arms.py): [kind, 13 numbers, a number] behind the people in P
import arms as AR
ION, BATON, INHALER, BTAG, TAGK = 1, 2, 3, 4, 5; AM = 14                                  # their materials begin at 14
ARAMP = {AM + k: v for k, v in AR.RAMPS.items()}; ARAMP[AM + AR.BURNT] = [1, 2, 8, 9]; AOWN = tuple(AM + k for k in (AR.RING, AR.BULB, AR.LIVE, AR.BAND, AR.BURNT))
HOLM, HOLT = 26, 27; HRAMP = {HOLM: [0, 1, 2, 3], HOLT: [0, 1, 8, 9, 10]}               # the holster on her thigh
@njit(fastmath=True, cache=True)
def holster(x, y, z, a):
    """open at the top (+z), the front along +x, its back against the thigh at -y. a 1: as in O7, longer, its outer side (-y) open down to a cup at the foot"""
    if a > .5: z = (z + .062) / 1.12 - .062
    d = max(box(x, y, z + .062, .040, .0255, .095, .010), -box(x, y, z + .02, .034, .0200, .110, .005)); m = HOLM; q = max(box(x, y, z - .026, .043, .0285, .008, .009), -box(x, y, z - .02, .034, .0200, .110, .005))
    if q < d: d = q; m = HOLT
    if a > .5: d = max(d, -box(x, y + .034, z + .046, .030, .026, .066, .006))
    q = box(x + .010, y + (.024 if a < .5 else -.024), z + .095, .046, .012, .009, .004)
    if q < d: d = q; m = HOLT
    return d, m
@njit(fastmath=True)
def things(x, y, z, P):
    d = 1e9; m = 0; o = PO + N * int(P[0] + P[1])
    while o + 14 < P.shape[0]:
        s = P[o + 13]; q = ln(x - P[o + 1], y - P[o + 2], z - P[o + 3]) - .56 * s
        if q > .1:
            if q < d: d = q
        else:
            X, Y, Z = AR.loc(x, y, z, P, o + 1); k = P[o]; mm = 0
            if k == 1: q, mm = AR.ion(X, Y, Z, P[o + 14])
            elif k == 2: q, mm = AR.baton(X, Y, Z, P[o + 14])
            elif k == 3: q, mm = AR.inhaler(X, Y, Z)
            elif k == 6: q, mm = holster(X, Y, Z, P[o + 14]); mm -= AM
            else: q, mm = AR.tag(X, Y, Z, 5. - k)
            q *= s
            if q < d: d = q; m = AM + mm
        o += 15
    return d, m
@njit(fastmath=True)
def fscene(x, y, z, P):
    d, m = E.scene(x, y, z, P); q, mm = things(x, y, z, P)
    if q < d: d = q; m = mm
    return d, m
@njit(fastmath=True)
def fphase(x, y, z, nx, ny, nz, m, P): return (x + z) * 260 if AM <= m < 32 else E.phase(x, y, z, nx, ny, nz, m, P)
def thing(kind, at, fwd, up, k=0., scale=1.): return np.concatenate([[kind], AR.put(at, fwd, up, scale), [k]])
def held(p, kind, k=0., scale=1.):
    """in her right hand: a baton lies across the palm and points past the thumb; a pistol points where the fingers do"""
    o, X = p['handR']; at = o + (X[1] * .080 + X[2] * .026) * p['s']; return thing(kind, at, X[0], X[1], k, scale) if kind == BATON else thing(kind, at, X[1] * .97 - X[2] * .1, X[0], k, scale)
def hold(T, F):
    """the palm's normal for a right hand whose fingers go F and whose thumb goes T"""
    f = unit(F); T = np.asarray(T, float); T = unit(T - f * (T @ f)); return tuple(np.cross(T, f))
def room_shot(cam, ps, t, W, H, th=(), live=(), L=None, **kw):
    """live: the baton (or the bolt) as a light: [(point, power, reach)]"""
    L = list(L if L is not None else E.lights(t)); L += [light(1, tuple(p), w, 12, r) for p, w, r in live]
    ex = kw.pop('extra', None)
    def extra(M, T, F, K, Z, c):
        for g in AR.GLOWS: T[M == AM + g] = .93 if live and g == AR.LIVE else .55
        g = M == AM + AR.BURNT; T[g] = np.clip(T[g] * 1.6 + .25, 0, .95)
        if ex: ex(M, T, F, K, Z, c)
    return E.shot(cam, ps, t, W, H, L=L, sc=fscene, ph=fphase, tail=np.concatenate(th) if len(th) else np.zeros(0), mine={**ARAMP, **HRAMP}, own=AOWN + (HOLM,), extra=extra, **kw)
def glow(img, Z, cam, pts, rad, reg=12, core=10, a=1.):
    """a streak of light through points of the world: a hard line with a white middle"""
    import cv2
    H, W = Z.shape; C_ = cam.row(); f = C_[12] * W; v = np.asarray(pts, float) - C_[:3]; d = v @ C_[3:6]
    if d.min() < .05: return
    q = np.stack([W / 2 + f * (v @ C_[6:9]) / d, H / 2 - f * (v @ C_[9:12]) / d], 1); r = np.asarray(rad) * f / d
    for k, c in ((1., reg), (.45, core)):
        m = np.zeros((H, W), np.uint8)
        for i in range(len(q) - 1):
            n = np.array([-(q[i + 1] - q[i])[1], (q[i + 1] - q[i])[0]]); n = n / (np.linalg.norm(n) + 1e-6); poly = np.array([q[i] + n * r[i] * k, q[i + 1] + n * r[i + 1] * k, q[i + 1] - n * r[i + 1] * k, q[i] - n * r[i] * k]); cv2.fillConvexPoly(m, np.round(poly * 16).astype(np.int32), 1, cv2.LINE_8, 4)
        cv2.circle(m, tuple(int(x) for x in np.round(q[-1])), int(max(r[-1] * k, 1)), 1, -1); h = (m > 0) & (Z > d.mean() - .3); img[h] = img[h] * (1 - a) + burin.LIN[c] * a
BACK = dict(fall=.72, down=(0, -.80, .60), loose=.7)                            # her hair streams up and back, so that in profile her face is free
# ------------------------------------------------------------------ the hiding place (common/niche.py). H1 H2 H3
import niche as NI
FZ = NI.FLOOR
@njit(fastmath=True)
def hthings(x, y, z, P, o, add):
    """a list of things that begins at o: how many, then 15 numbers each. 6: the holster"""
    d = 1e9; m = 0; n = int(P[o]); o += 1
    for i in range(n):
        s = P[o + 13]; q = ln(x - P[o + 1], y - P[o + 2], z - P[o + 3]) - .56 * s
        if q > .1:
            if q < d: d = q
        else:
            X, Y, Z = AR.loc(x, y, z, P, o + 1); k = P[o]
            if k == 1: q, mm = AR.ion(X, Y, Z, P[o + 14]); mm += add
            elif k == 6: q, mm = holster(X, Y, Z, P[o + 14])
            else: q, mm = AR.tag(X, Y, Z, 5. - k); mm += add
            q *= s
            if q < d: d = q; m = mm
        o += 15
    return d, m
@njit(fastmath=True)
def nscene(x, y, z, P):
    o = PO + N * int(P[0] + P[1]); d, m = NI.sdf(x, y, z, P, o); q, mm = hthings(x, y, z, P, o + 40, 12)
    if q < d: d = q; m = mm
    q, mm = people(x, y, z, P)
    if q < d: d = q; m = mm
    return d, m
@njit(fastmath=True)
def nphase(x, y, z, nx, ny, nz, m, P):
    if m >= 32: return people_phase(x, y, z, m, P)
    return NI.ruling(x, y, z, nx, ny, nz, m) * P[2] if m < 12 else (x + z) * 260
def hiding(cam, ps, t, W, H, Q, L, th=(), lines=110., mine=None, hist=None, extra=None, over=None, key=(-.8, -.3, .3), rims=(((-.95, -.1, .1), .97, 15, .45),)):
    P = np.concatenate([pack(ps, [lines]), Q, [len(th)], *th])
    def sky(M, T, F, K, Z, c):
        T[M == NI.LAMP] = .80
        for g in AR.GLOWS: T[M == 12 + g] = .55
        if extra: extra(M, T, F, K, Z, c)
    return picture(nscene, nphase, cam, P, L, list(zip(ps, hist or [None] * len(ps))), {**NI.RAMPS, **HRAMP, **(mine or {})}, W, H, ss=2, t=t, far=16., amb=.05, own=(NI.LAMP, NI.FLOORM, NI.WALL, NI.SCRATCH, NI.HOLE, HOLM), sky=sky, over=over, key=key, rims=rims)
def on_thigh(p):
    """where the holster is on her right thigh, and the pistol when it is in it: (at, front, up), (at, fwd, up)"""
    j = p['j']; up = unit(j['hr'] - j['kr']); out = p['Px'][0]; out = unit(out - up * (out @ up)); f = np.cross(up, out); at = j['hr'] * .72 + j['kr'] * .28 + out * .118 * p['s']; return (at, f, up), (at + up * .040 - f * .083, -up, f)
def hol(p, a_=0.): (a, f, u), _ = on_thigh(p); return thing(6, a, f, u, a_, 1.12)
def heel_glints(p, img, Z, cm, up=(0, 0, 1.)):
    for k in 'rl':
        g = p['P'][160 + (8 if k == 'r' else 9)]
        if g > .1: h = p['heel'][k] + np.array(up) * .012; f = p['A'][1]; w = .007 + .020 * max(g - .55, 0) / .45; glow(img, Z, cm, [h - f * .055, h + f * .055], [w, w], 12 if g > .6 else 11, 10 if g > .8 else 12 if g > .6 else 11)
def h1_path(s):
    """s metres on: out of the corridor, round the corner, into the dark"""
    if s < .75: return np.array([-7.15, -1.50 + s, FZ]), np.array([0., 1., 0])
    r, q = .42, (s - .75) / .42
    if q < math.pi / 2: return np.array([-7.15 + r * (1 - math.cos(q)), -.75 + r * math.sin(q), FZ]), np.array([math.sin(q), math.cos(q), 0.])
    return np.array([-6.73 + (s - .75 - r * math.pi / 2), -.33 + .07 * min(s - .75 - r * math.pi / 2, 1.), FZ]), np.array([1., 0, 0])
def h1_her(t):
    a, b = C('she_stops'), C('goes_on'); T = .80; u = min(t, a) + max(t - b, 0.); w, y = walk(u, step=.66, T=T, lead=.0); at, f = h1_path(y + .42)
    k = sm(a - .10, a + .22, t) * (1 - sm(b - .20, b + .10, t)); q = sm(a + .15, a + .55, t) * (1 - sm(b - .36, b - .02, t)); st = dict(hips=(0, -.02, -.02), pelvis=(8, 0, 0), chest=(26 * q, 3, 0), footr=(.11, .10, 0, 10, 0), footl=(-.11, -.12, 0, 14, 0), handr=(.33, .05, .98), handl=(-.30, .20, 1.10), gripr=.55, gripl=.55, curlr=.3, curll=.2, head=(0, 0, 0))
    d = blend({**STAND, **w}, st, k); ahead = at + f * 3 + (0, 0, 1.6); back_ = np.array([-7.9, -1.05, FZ + 1.6]); hh = at + (0, 0, 1.6); e = unit(ahead - hh) * (1 - q) + unit(back_ - hh) * q + np.array([0, -.9, 0]) * math.sin(q * math.pi)
    return pose('alison', at, frame(f), look=hh + 2 * unit(e), turnmax=88, act=dict(gaze=tuple(back_ if q > .5 else ahead)), **d)
def H1(t, W, H):
    t = on2(t); a = h1_her(t); v = t - C('shadow_by'); ps = [a]; hs = [lambda s: heads(h1_her(t - s))]
    if -.9 < v < 2.2: w, y = walk(v + 1.2, step=.66, T=.62, lead=.3, who='engineer'); ps.append(pose('engineer', (-7.6, -2.30 + y, FZ), frame((0, 1, 0)), **w)); hs.append(None)
    cam = Cam((-1.55, -.86, .06), (-6.6, -.60, -.22), 34); L = NI.lights(.5, 0.); L[0] = light(1, (-8.35, -.62, .45), 2.2, 15, 1.9); L.append(light(1, (-2.6, -.8, .6), .42, -1, 1.6, skip=-2)); L.append(light(1, (-4.9, -1.0, .7), .30, -1, 1.0, skip=-2))
    return hiding(cam, ps, t, W, H, NI.state(t=t), L, [hol(a)], lines=60., hist=hs, over=lambda im, Z, c: heel_glints(a, im, Z, c))
DIM = {NI.PLATE: [0, 1, 2, 3], NI.PANEL: [0, 1, 2, 3], NI.SCREW: [0, 1, 2, 3, 8]}      # nobody has lit this wall
def H2(t, W, H):
    t = on2(t); m = C('finds_mark'); hx = keys(t, (-.3, -1.02), (2.25, .20), (2.50, .22), (m, -.040)); by = keys(t, (-.3, -1.42), (2.1, -.50), (m, -.56)); bob = .010 * math.sin(t * 5) * (1 - sm(1.8, 2.3, t)); dz = .012 * math.sin(hx * 14.3); seen = sm(m - .05, m + .25, t); tilt = 13 * sm(m + .25, m + .75, t)
    hw = np.array([hx, -.066 + .010 * math.sin(t * 2.1) * (1 - seen), .015 + dz * (1 - seen)]); touch = sm(m + .35, m + .7, t); hw = hw + np.array([.012, .016, .010]) * touch; eye = np.array([hx + .12, 0, .10]) if t < m - .3 else np.array(NI.MARK)
    a = pose('alison', (by, -.50, FZ), frame((1, .26, 0)), look=eye, turnmax=70, head=(0, 0, tilt), handl_w=hw, fl=(-.22, .86, .52), nl=(-1, -.22, .1), elbl=(-.7, -.4, -1), curll=.10, idxl=.02, handr=(.34, .06, 1.0), curlr=.3, hips=(0, .02, -.02 + bob), chest=(8, 7, 0), footr=(.11, .16, 0, 10, 0), footl=(-.11, -.16, 0, 12, 12), gripr=.5, gripl=.5, act=dict(gaze=tuple(eye), lid=1.02, browin=2 * seen, corner=.12 * tilt / 13))
    cam = Cam((.92, -.80, .27), (-.42, -.16, .06), 27); L = NI.lights(1., 1., at=(.10, -.62, .42)); L.append(light(1, (.35, -.95, .5), .8, -1, .7, skip=-2))
    def extra(M, T, F, K, Z, c): T[(M >= 1) & (M < 12) & (M != NI.LAMP)] *= .50; q = M == NI.SCRATCH; T[q] = .22 + .76 * sm(m - .10, m + .12, t)
    return hiding(cam, [a], t, W, H, NI.state(t=t), L, [hol(a, 1.)], lines=170., mine=DIM, extra=extra, key=(.35, -.75, .45))
def H3(t, W, H):
    """the plate is shut: its screws go home; the pistol goes where O7 will take it from; she goes back the way she came"""
    t = on2(t); h = C('holster'); go = 2.22; w, y = walk(max(t - go, 0.), step=.68, T=.48, lead=0.); turn_ = sm(go - .32, go + .30, t); A0_ = frame((.95, .30, 0)); A = spin(A0_, (0, 0, 1), 156 * turn_); at = np.array([-.40, -.46, FZ]) + np.array([-1., -.02, 0]) * y
    st = dict(hips=(0, -.02, -.02), chest=(-6 * (1 - turn_), 7, 0), pelvis=(-4, 0, 0), footr=(.12, .10, 0, 10, 0), footl=(-.12, -.10, 0, 12, 0), handl=(-.24, .42, 1.22), curll=.12, fl=(.1, 1, .3), nl=(.2, .2, -1), gripr=.55, gripl=.55, elbr=(.6, -1, .1)); base = pose('alison', at, A, **st); _, (g0, gf, gu) = on_thigh(base); up = -gf
    k = sm(.45, h - .42, t); k2 = sm(h - .36, h, t); hi = g0 + up * .25 + A[0] * .02; start = np.array([-.02, -.62, -.04]); gp = (start * (1 - k) + hi * k) * (1 - k2) + g0 * k2 + A[1] * .08 * math.sin(k * math.pi); f0 = unit((.90, .25, .35)); gF = unit(f0 * (1 - k) + gf * k + A[1] * .8 * math.sin(k * math.pi)); gU = unit(np.array([-.3, 0, 1.]) * (1 - k) + gu * k)
    grip_ = dict(handr=tuple(A @ (gp - gF * .060 - gU * .020 + A[0] * .022 - at)), fr=tuple(A @ unit(gF * .9 - gU * .25)), nr=tuple(A @ (-A[0])), curlr=.85, idxr=.4)
    if t > h: q = sm(h + .06, h + .30, t); r_ = np.array(grip_['handr']); grip_ = dict(handr=tuple(r_ * (1 - q) + np.array([.33, .27, 1.13]) * q), fr=tuple(np.array(grip_['fr']) * (1 - q) + np.array([.05, .5, -1]) * q), nr=(-1, .1, 0), curlr=.85 - .60 * q)
    d = {**st, **grip_}
    if t > go: q = sm(go, go + .22, t); kp = {k_: v for k_, v in d.items() if k_ not in ('fr', 'nr', 'fl', 'nl')}; d = blend({**STAND, **kp}, {**STAND, **w}, q)
    mark = np.array([.55, -.36, .12]); eye = mark if t < .55 else g0 if t < h + .02 else mark if t < go - .15 else at + np.array([-3., 0, 1.6]); a = pose('alison', at, A, look=eye, turnmax=72, act=dict(**BACK, gaze=tuple(eye), lid=.95), **d); th = [hol(a, 1.)]
    th.append(thing(ION, gp, gF, gU, 0, 1.12) if t < h else thing(ION, *on_thigh(a)[1], 0, 1.12)); s_ = sm(-.25, .62, t)
    Q = NI.state(turn=5.2 * (s_ - 1), out=.024 * (1 - s_), t=t, other=0); cam = Cam((.14, -2.90, .02), (-.14, 0, -.06), 31); L = NI.lights(.40, 1., at=(-.55, -1.2, .55)); L.append(light(1, (-.2, -1.5, -.1), .9, -1, .9, skip=-2))
    def extra(M, T, F, K, Z, c): T[(M >= 1) & (M < 12)] *= .72; z = M == NI.SCRATCH; T[z] = .45 + .5 * math.exp(-((t - 3.3) / .22) ** 2)
    return hiding(cam, [a], t, W, H, Q, L, th, lines=190., extra=extra, key=(-.45, -.8, .3), over=lambda im, Z, c: heel_glints(a, im, Z, c))
# ------------------------------------------------------------------ G4: the inhaler between them
def G4(t, W, H):
    t = on2(t); u = C('inhaler_out'); s = max(t - u, 0.); p0, p1 = np.array([-.50, -.34, 1.02]), np.array([-.02, -.30, 1.46]); q = 1 - math.exp(-s * 1.5); p = p0 + (p1 - p0) * q
    seen_a, seen_n = sm(u + .75, u + .92, t), sm(u + .45, u + .60, t); 
    ga = tuple(np.array([.62, 0, 1.68]) * (1 - seen_a) + p * seen_a); up_ = sm(2.50, 2.66, t); gn = tuple(np.array([-.56, -.05, 1.64]) * (1 - seen_n + up_ * seen_n) + p * seen_n * (1 - up_))
    reach = sm(2.3, 2.55, t); a = stand('alison', -.62, .02, (1, -.52, 0), handr=(.26, .10, .97), handl=(-.30, .08, 1.0), look=np.array(ga) * .5 + np.array([.62, 0, 1.6]) * .5, act=dict(**BACK, gaze=ga, corner=.55 * (1 - sm(u + .95, u + 1.12, t)), cheek=.4 * (1 - sm(u + .95, u + 1.12, t)), lid=.85 + .25 * seen_a, browin=2 * seen_a), chest=(0, 2 + 5 * reach, 0), handr_w=None)
    if reach > 0: g = np.array(a['j']['wr']); a = stand('alison', -.62, .02, (1, -.52, 0), handr_w=g + (p - (.16, .03, .02) - g) * reach * .62, handl=(-.30, .08, 1.0), curlr=.15, look=p, act=dict(**BACK, gaze=tuple(p), lid=1.1, browin=2), chest=(0, 7 * reach, 0))
    b = stand('navigator', .56, .06, (-1, -.60, 0), handr=(.30, .12, 1.0), handl=(-.33, .10, 1.0), look=np.array(gn) * .6 + np.array([-.75, 0, 1.55]) * .4, act=dict(gaze=gn, lid=1., wide=1.6 * seen_n, browin=5 * seen_n, browout=3 * seen_n, part=2.5 * seen_n, corner=.25 * (1 - seen_n)), hips=(0, -.05 * sm(2.0, 2.4, t), 0), chest=(0, -7 * sm(2.0, 2.4, t), 0))
    an = s * 1.1; f = np.array([math.cos(.6 + an), -.35 * math.sin(an * .7), math.sin(.6 + an)]); up = np.array([-math.sin(.6 + an), .3, math.cos(.6 + an)])
    L = E.lights(t, back=1.15, bx=-.1, off=.45); L.append(light(1, (-.3, -1.7, 1.8), 1.15, -1, 1.4, skip=-2)); L.append(light(1, tuple(p + (-.25, -.45, .40)), 1.5, -1, .42, skip=-2))
    def extra(M, T, F, K, Z, c): T[M == AM + AR.BAND] = .97; q = M == AM + AR.SHELL; T[q] = np.clip(T[q] * 1.25 + .12, 0, .97)
    return room_shot(Cam((-.08, -2.40, 1.54), (-.03, .3, 1.51), 43), [a, b], t, W, H, [thing(INHALER, p, f, up, 0, 2.3)], L=L, extra=extra)
# ------------------------------------------------------------------ G5: the fight. Four held pictures: raised, caught, turning, thrown. Quick moves between
CQ = np.array([.78, -.30, 1.36])                                                # they turn round this point: their hands
def grip(T, F): return dict(fr=F, nr=hold(T, F), curlr=.95)
A0 = dict(footr=(.13, -.18, 0, 25, 0), footl=(-.12, .16, 0, 5, 0), handr=(.30, -.20, .95), handl=(-.33, .10, 1.02), chest=(-10, 2, 0), **grip((0, -.4, -1), (-.2, .6, -.7)))
A1 = {**A0, 'handr': (.46, .30, 1.14), 'handl': (-.38, -.05, 1.05), 'chest': (18, 6, 0), 'hips': (0, .03, -.05), **grip((.35, .55, .8), (.2, .9, .1))}
A2 = {**A0, 'handr': (.36, -.22, 1.84), 'handl': (-.22, .48, 1.40), 'chest': (-34, -14, 6), 'hips': (0, -.12, -.10), 'footl': (-.12, .30, .08, 0, -14), **grip((.1, -.9, .55), (0, .35, 1))}
A3 = {**A0, 'handr': (.10, .60, 1.93), 'handl': (-.42, -.16, 1.08), 'chest': (20, 14, -4), 'hips': (0, .24, -.10), 'footl': (-.10, .52, 0, 0, 0), 'footr': (.13, -.30, .03, 25, 40), 'elbr': (1, -.2, -.5), **grip((-.05, .30, .95), (-.1, 1, .1))}
AS = dict(hips=(0, .10, -.10), pelvis=(0, -12, 0), chest=(0, -16, 0), footr=(.12, -.62, .62, 5, 55), footl=(-.10, -.34, .28, 5, 55), kneer=(.1, 1, 0), kneel=(-.1, 1, 0), handl=(-.20, .30, 1.70), elbr=(1, .3, 0), gripr=0., gripl=0., **grip((.7, .7, .3), (0, .2, 1)))       # one half of the S
TH = dict(footr=(.20, .52, .50, 10, 20), footl=(-.20, .40, .30, 10, 25), handr=(.60, .36, 1.60), handl=(-.62, .30, 1.55), chest=(0, 26, 0), hips=(0, -.22, -.05), pelvis=(0, 26, 0), curlr=.1, curll=.1, gripr=0., gripl=0.)
WL = {**TH, 'handr': (.66, .02, 1.46), 'handl': (-.68, .04, 1.62), 'chest': (0, -12, 6), 'pelvis': (0, 6, 0), 'footr': (.24, .30, .26, 15, 25), 'footl': (-.12, .16, .04, 10, 30), 'hips': (0, -.02, -.16)}
W2 = {**WL, 'handr': (.46, .06, 1.00), 'handl': (-.52, .08, 1.12), 'chest': (0, 12, 4)}
B0 = dict(handr=(.28, .30, 1.12), handl=(-.28, .32, 1.10), curlr=.1, curll=.1, footr=(.12, .06, 0, 10, 0), footl=(-.13, -.12, 0, 18, 0), chest=(0, -3, 0))
B1 = {**B0, 'handr': (.34, .36, 1.40), 'handl': (-.42, .34, 1.36), 'curlr': 0., 'curll': 0., 'fr': (.2, .35, 1), 'nr': (0, 1, 0), 'fl': (-.2, .35, 1), 'nl': (0, 1, 0), 'chest': (0, -12, 0), 'hips': (0, -.10, -.04), 'footl': (-.14, -.34, 0, 25, 0)}
B3 = dict(handr=(.36, .20, 1.20), handl=(-.2, .5, 1.6), hips=(0, .06, -.08), chest=(-22, 4, 0), footr=(.13, .24, 0, 5, 0), footl=(-.14, -.42, 0, 25, 0), curlr=.3)
BS = {k: v for k, v in AS.items() if k not in ('fr', 'nr', 'curlr')}
KI = dict(handr=(.24, .64, 1.40), handl=(-.24, .64, 1.40), fr=(0, .5, 1), nr=(0, 1, -.2), fl=(0, .5, 1), nl=(0, 1, -.2), curlr=0., curll=0., chest=(0, 16, 0), footr=(.13, -.30, .04, 5, 40), footl=(-.13, .16, 0, 10, 0))
RC = dict(handr=(.50, .30, 1.20), handl=(-.50, .30, 1.30), chest=(0, 4, 4), curlr=.1, curll=.1, footr=(.14, .06, 0, 10, 0), footl=(-.14, -.20, 0, 18, 0), hips=(0, -.05, -.08))
R2 = {**RC, 'handr': (.36, .10, 1.02), 'handl': (-.16, .74, 1.24), 'chest': (16, 13, 0), 'hips': (0, .06, -.08)}
ANG = dict(knit=3.5, browin=-2.5, lid=.85)
PA, PB = np.array([-.14, -.32, 0]), np.array([.88, -.28, 0]); FA, FB = frame((1, -.42, 0)), frame((-1, -.46, 0))      # where the two stand when her wrist is caught
def g_act(g, **k): return dict(gaze=tuple(g), **k)
def lit_baton(q, k=2.2, reach=.95):
    """the light it gives, the edge it draws on people, the streak of it"""
    mid = q[1:4] + q[4:7] * .32; return (mid, k, reach), [('at', tuple(mid), 1.15, .97, 12, .22)]
def streak(img, Z, cm, q, w=(.024, .018)): o, f = q[1:4], q[4:7]; glow(img, Z, cm, [o + f * .10, o + f * .56], list(w))
def worn(a, gun=True):
    """what she wears since H3: the holster, and the pistol in it"""
    (o, f, u), (g, gf, gu) = on_thigh(a); return [thing(6, o, f, u, 0, 1.12)] + ([thing(ION, g, gf, gu, 0, 1.12)] if gun else [])
def nape(b):
    """the back of the navigator's head and neck is hair: her body's own skin shows through there from behind"""
    def f(M, T, F, K, Z, c):
        H, W = M.shape; o, X = b['H'], b['Hx']; R = c.row(); v = o - R[:3]; d = v @ R[3:6]
        if d < .1: return
        g = R[12] * W / d; x, y, r = W / 2 + g * (v @ R[6:9]), H / 2 - g * (v @ R[9:12]), .24 * g; y0, y1, x0, x1 = [int(np.clip(q, 0, l)) for q, l in ((y - r, H), (y + r, H), (x - r, W), (x + r, W))]
        if y1 <= y0 or x1 <= x0: return
        s_ = np.s_[y0:y1, x0:x1]; jj, ii = np.mgrid[y0:y1, x0:x1]; dr = R[3:6] * R[12] + ((ii + .5 - W / 2) / W)[..., None] * R[6:9] + ((H / 2 - jj - .5) / W)[..., None] * R[9:12]; p = R[:3] + dr / np.linalg.norm(dr, axis=-1, keepdims=True) * Z[s_][..., None] - o
        q = (M[s_] == 56) & (p @ X[1] < .035) & (p @ X[2] > -.17); M[s_][q] = 152; T[s_][q] = .16 + .30 * T[s_][q]; K[s_][q] = -1
    return f
CYAN = 28; HRAMP[CYAN] = [0, 1, 11, 12]
def blue_room(M, T, K, Z, c, pools):
    """what an unseen baton lights in the room is blue: soft pools, [(point, reach, strength), ...], that end in the dark of the wall"""
    H, W = M.shape; R = c.row(); jj, ii = np.mgrid[:H, :W].astype(np.float32); dr = R[3:6] * R[12] + ((ii + .5 - W / 2) / W)[..., None] * R[6:9] + ((H / 2 - jj - .5) / W)[..., None] * R[9:12]; p = R[:3] + dr / np.linalg.norm(dr, axis=-1, keepdims=True) * np.minimum(Z, 50)[..., None]; w = np.zeros(M.shape)
    for o, r, k in pools: u = np.clip(1 - np.linalg.norm(p - o, axis=-1) / r, 0, 1); w = np.maximum(w, k * u * u * (3 - 2 * u))
    q = (M >= 1) & (M <= 10) & (M != E.LAMPM) & (w > .10); M[q] = CYAN; T[q] = np.clip(.31 + .62 * w[q], 0, .95); K[q] = -1
PLAIN = [((-.85, .25, -.25), .97, 15, .5), ((.80, .5, -.35), .97, 9, .5)]
# ------------------------------------------------------------------ G5: over the navigator's shoulder. A light behind a back; open palms; two hard steps; the swing
def G5(t, W, H):
    t = on2(t); b0, sw = C('baton2'), C('swing'); hid = {**A0, 'handr': (.06, -.24, 1.02), 'handl': (-.34, .16, 1.04), 'chest': (-16, 2, 0), **grip((.35, -.55, .75), (-.95, -.1, -.1)), 'elbr': (1, -.6, 0)}
    s1 = {**hid, 'footr': (.13, .34, 0, 5, 0), 'footl': (-.12, -.24, 0, 10, 24), 'hips': (0, .06, -.07), 'chest': (14, 12, 0), 'handl': (-.40, .30, 1.10), 'handr': (.34, -.24, 1.02), 'gripr': 1., **grip((.2, -.8, .5), (.2, .3, -.9))}
    s2 = {**A2, 'footl': (-.12, .36, 0, 5, 0), 'footr': (.13, -.26, 0, 10, 26), 'hips': (0, .02, -.08), 'chest': (-34, -8, 6), 'handl': (-.20, .52, 1.42), 'gripl': 1., **grip((.62, -.10, .80), (-.35, .9, .35))}
    s3 = {**A3, 'handr': (.06, .62, 1.70), 'chest': (24, 18, -4), **grip((-.06, .80, .55), (-.1, .6, -.75))}
    d = arc(t, (0, hid), (2.20, s1, .34), (2.95, s2, .36), (sw + .42, s3, .30)); x = keys(t, (1.86, -1.22), (2.20, -.80), (2.59, -.80), (2.95, -.42), (sw + .12, -.42), (sw + .42, PA[0])); lift = lambda a, w: math.sin(math.pi * clamp((t - a + w) / w, 0., 1.)) * .11
    r_, l_ = d['footr'], d['footl']; d = {**d, 'footr': (r_[0], r_[1], r_[2] + lift(2.20, .34), *r_[3:]), 'footl': (l_[0], l_[1], l_[2] + lift(2.95, .36), *l_[3:])}; jolt = .012 * sum(math.exp(-(t - a) * 9) * (t >= a) for a in (2.20, 2.95))
    pa = np.array([x, PA[1] + .02, 0]); hb = PB + (-.05, 0, 1.62); ha = pa + (0, 0, 1.6); fierce = sm(1.5, 1.75, t)
    a = pose('alison', pa, FA, look=hb, turnmax=60, act=g_act(hb, **{k: v * fierce + (1 - fierce) * (1. if k == 'lid' else 0) for k, v in ANG.items()}, **BACK, corner=.35 * (1 - sm(b0 - .1, b0 + .3, t))), gripr=.55, gripl=.55, **{k: v for k, v in d.items() if k not in ('gripr', 'gripl')})
    P1 = {**B1, 'handl': (-.40, .13, 1.16), 'handr': (.36, .40, 1.44)}; bd = arc(t, (0, B0), (b0 + .75, P1, .24), (sw + .40, {**P1, 'chest': (0, -18, 0), 'hips': (0, -.16, -.08)}, .22)); b = pose('navigator', PB, FB, look=ha, act=g_act(ha, wide=2, browin=5), gripr=.55, gripl=.55, **bd)
    q = held(a, BATON, sm(b0 - .12, b0 + .04, t), 1.2); th = [q, *worn(a)]; on = t >= b0; live, rims = [], PLAIN
    if on: fl = 1.15 if t < b0 + .10 else 1.; lv, rims = lit_baton(q, 2.6 * fl, 1.25); live = [lv]; rims = rims + PLAIN[:1]
    L = E.lights(t, off=.8, back=1.5, bx=-1.2); L.append(light(1, (.3, -2.3, 2.5), .75, -1, 1.7, skip=-2))
    glow_ = (.35 + .65 * sm(b0, b0 + .5, t)) * (1 - sm(1.95, 2.35, t)) * on
    def both(M, T, F, K, Z, c): nape(b)(M, T, F, K, Z, c); glow_ > .02 and blue_room(M, T, K, Z, c, [((-3.7, -.30, 1.25), 2.0, .95 * glow_), (tuple(pa + (-.55, .15, 1.0)), 1.25, .8 * glow_)])
    return room_shot(Cam((2.62, -1.36, 1.50 + jolt), (-.60, .14, 1.42), 28), [a, b], t, W, H, th, live, L=L, rims=rims, extra=both, over=(lambda im, Z, c: streak(im, Z, c, q)) if on else None)
# ------------------------------------------------------------------ G8: caught. A hand's breadth from her face; and she looks down
def caught(t, press=0., down=0., tremble=1.):
    """the two of them locked. press: how far the baton has come nearer to the navigator's face"""
    w = tremble * np.array([.006 * math.sin(t * 31), .004 * math.sin(t * 23 + 1), .006 * math.sin(t * 27 + 2)]); la, lb = PB + (-.05, -.05, 1.62), PA + (.05, -.05, 1.6)
    a = pose('alison', PA, FA, look=la, act=g_act(la, **ANG, **BACK, part=2 * press, stretch=3 * press), gripr=.55, gripl=.55, **{**A3, 'handr': tuple(np.array([.10, .60 + .035 * press, 1.93 - .05 * press]) + w), 'chest': (20, 14 + 3 * press, -4), **grip((-.42, .62, -.50 - .20 * press), (-.4, .2, -.9))})
    hl = PA + (.02, .02, .02); g = lb * (1 - down) + hl * down; lk = lb * (1 - .55 * down) + hl * .55 * down
    b = pose('navigator', PB, FB, look=lk, act=g_act(g, browin=-3 + 1.5 * down, knit=5 - 3 * down, part=3 * (1 - down), jaw=3 * (1 - down), stretch=2.5 * (1 - down), lid=1. - .12 * down), gripr=.55, gripl=.55, **{**B3, 'handl_w': a['j']['wr'] + (a['j']['er'] - a['j']['wr']) * .22 + np.array([.075, -.055, .01]), 'fl': (.25, 1, .35), 'nl': (-.9, .1, .3), 'curll': .6, 'chest': (-22, 4 - 6 * press, 0)})
    return a, b
def G8(t, W, H):
    t = on2(t); c, e = C('caught'), C('eyes_heels'); k = clamp(t / c, 0., 1.); rec = math.exp(-max(t - c, 0) * 11) * math.sin(max(t - c, 0) * 34) * .5; press = -.9 * (1 - k) - rec * .5 + sm(.5, 2.0, t) * 1.; a, b = caught(t, press, sm(e, e + .13, t), 1. if t > c else 0.)
    q = held(a, BATON, 1., 1.2); lv, rims = lit_baton(q, 2.7 + .10 * math.sin(t * 7), .80); L = E.lights(t, off=.5, back=1.9, bx=1.0); L.append(light(1, (-.4, -2.4, 2.4), .7, -1, 1.7, skip=-2))
    return room_shot(Cam((.27, -2.20, 1.60), (.39, -.1, 1.68), 38), [a, b], t, W, H, [q, *worn(a)], [lv], L=L, rims=rims, extra=nape(b), over=lambda im, Z, c_: streak(im, Z, c_, q))
# ------------------------------------------------------------------ G9: at the floor, the heel; then round
CUT9 = 1.62; NV = np.array([.62, .05, 0])                                       # the navigator, rooted
def swing_at(t):
    """how far round the girl is, radians from +x, seen from above: left, behind, right, in front"""
    return math.radians(200 - 82 * (t - 1.12))
def swing_pair(t):
    th = swing_at(t); r = np.array([math.cos(th), math.sin(th), 0]); tn = np.array([math.sin(th), -math.cos(th), 0]); W_ = NV + r * .66 + (0, 0, 1.46); up = unit(-r + np.array([0, 0, .12]) + tn * .22); f = unit(np.array([0, 0, -.55]) - tn * .35 + np.array([0, -.75, 0]))
    A = frame(f, up); f, up = A[1], A[2]; at = W_ - up * 2.02 - A[0] * .10; loose = t >= C('baton_loose'); opn = sm(C('baton_loose') - .02, C('baton_loose') + .14, t)
    a = pose('alison', at, A, look=NV + (0, 0, 1.6), turnmax=65, handr_w=W_, handl=(-.56, -.06, 1.20), chest=(0, -10, 0), pelvis=(0, 6, 8), hips=(-.06, -.04, -.03), footr=(.22, -.30, .16, 5, 50), footl=(-.20, -.10, .02, 5, 50), kneer=(.2, 1, 0), kneel=(-.2, 1, 0), gripr=0., gripl=0., act=g_act(NV + (0, 0, 1.6), wide=1.5, part=4, jaw=4, browin=3, **BACK), **{**grip(tuple(A @ unit(tn * .9 + np.array([0, 0, .35]))), (0, .2, 1)), 'curlr': .95 * (1 - opn) + .05})
    B = frame(r); b = pose('navigator', NV, B, look=W_ + r * .5, turnmax=50, handl_w=W_ - r * .07 + (0, 0, .03), handr_w=W_ - r * .10 - (0, 0, .05), curlr=.8, curll=.8, chest=(0, -16, 0), pelvis=(0, -8, 0), hips=(0, -.20, -.16), footr=(.19, .20, 0, 14, 0), footl=(-.19, -.06, 0, 20, 0), gripr=1., gripl=1., act=g_act(W_ + r * .5, browin=-3, knit=5, part=3, jaw=4, stretch=3))
    return a, b, W_, r, tn
def G9(t, W, H):
    t = on2(t); m, lo, go = C('magnet_off'), C('baton_loose'), C('baton_gone')
    if t < CUT9:                                                                # low, at the floor
        a, b = caught(t, 1., 1.); up_ = sm(m + .06, CUT9, t) ** .8; kn = sm(m - .02, m + .12, t); rear = 1 - sm(m + .20, m + .26, t)
        A = {**A3, 'footl': (-.12 + .16 * kn, .52 + .03 * kn, .34 * up_, 0 - 38 * kn, 34 * kn), 'footr': (.13, -.30 + .10 * up_, .03 + .30 * sm(m + .22, CUT9 + .1, t), 25, 40), 'hips': (0, .24, -.10 + .22 * up_), 'handr_w': a['j']['wr']}
        a = pose('alison', PA, FA, look=PB + (0, 0, 1.6), gripl=1. - kn, gripr=.8 * rear, **{**A, 'act': g_act(PB + (0, 0, 1.6), **ANG, **BACK)})
        heel = np.array([.36, -.42, .0]); X = FB @ (np.array([.60, -.30, .10]) - PB); hitp = FB @ (np.array([.47, -.40, .055]) - PB); thru = FB @ (np.array([.30, -.62, .07]) - PB); rest = FB @ (np.array([.66, -.50, 0.]) - PB); f0 = np.array([.13, .24, 0])
        p = np.array(keys(t, (.18, tuple(f0)), (.50, (.20, .05, .16)), (m - .14, (.20, .05, .16)), (m, tuple(hitp)), (m + .12, tuple(thru)), (m + .26, tuple(thru)), (m + .55, tuple(rest)))); air = sm(.18, .3, t) * (1 - sm(m + .45, m + .55, t))
        b = pose('navigator', PB, FB, look=PA, gripl=.8, gripr=.9 * (1 - air), **{**B3, 'footr': (*p, 5 + 30 * air, -8 * air), 'handl_w': a['j']['wr'], 'act': {}})
        L = E.lights(t, off=.6, back=1.6, bx=.4); L.append(light(1, (-.2, -1.5, 1.0), 1.0, -1, 1.1, skip=-2)); L.append(light(1, (1.5, -1.2, .5), 1.2, 15, .9, skip=-2)); live = [(tuple(a['heel']['l'] + (0, -.06, .02)), .8 * (1 - kn), .16)] if kn < 1 else []
        def over(img, Z, c):
            heel_glints(a, img, Z, c); heel_glints(b, img, Z, c); v = t - m
            if 0 <= v < .30:                                                    # what holds, torn off: a few short lines
                o = np.array([.40, -.52, .03])
                for k in range(7): an = -.3 + k * .62; e = np.array([math.cos(an), -.25, abs(math.sin(an)) + .1]); r0 = .05 + .62 * v; glow(img, Z, c, [o + e * r0, o + e * (r0 + .09 * (1 - v / .3) + .01)], [.0035, .0035], 12, 10)
        return room_shot(Cam((.16, -1.62, .20), (.18, 0, .205), 37), [a, b], t, W, H, [], live, L=L, rims=PLAIN, over=over)
    a, b, W_, r, tn = swing_pair(t); fly = None; live = []; rims = PLAIN; hits = [(-.10, 1.72, go, 1.1)]
    if t < lo: q = held(a, BATON, 1., 1.2)
    else:
        q0 = held(swing_pair(lo - .001)[0], BATON, 1., 1.2)[1:4]; q1 = np.array([3.0, -.10, 1.72]); u = (t - lo) / (go - lo); w = 7. * (t - lo); q = thing(BATON, q0 + (q1 - q0) * u, unit((math.cos(w), -.35, math.sin(w))), (0, 1, .1), 1., 1.2)
    lit = t < go + .30
    if lit: lv, rims = lit_baton(q, 2.2 if t < go else .6); live = [lv]; rims = rims + PLAIN
    L = E.lights(t, off=.3, back=2.3, bx=.6, panel=.55); L.append(light(1, (.4, -2.8, 2.9), 1.0, -1, 2.0, skip=-2))
    def over(img, Z, c):
        if lit: streak(img, Z, c, q)
        heel_glints(b, img, Z, c)
    return room_shot(Cam((.42, -3.55, 2.62), (.72, .15, 1.12), 23), [a, b], t, W, H, [q] * lit + worn(a), live, L=L, rims=rims, over=over, hits=hits, extra=nape(b))
# ------------------------------------------------------------------ G10: thrown; and an open hand
BACKP = E.PANEL + E.PFACE * .42; FL = frame(unit(E.PFACE + np.array([.55, 0, 0])))                                    # her place against the panel, and which way she looks from there
LIE = dict(footr=(.22, .42, .18, 15, 25), footl=(-.12, .22, .02, 10, 20), handl=(-.58, -.02, 1.05), chest=(0, -6, 5), pelvis=(0, 6, 0), hips=(0, -.02, -.34), curll=.2, kneer=(.3, 1, .1), kneel=(-.3, 1, 0))
OFFER = dict(handr=(.44, .56, 1.27), fr=(.40, 1, .12), nr=(-.12, -.12, 1), curlr=.10, idxr=.02, elbr=(.5, -.6, -1), handl=(-.29, .10, .93), curll=.25, chest=(14, 5, 0), hips=(0, .05, -.03), footr=(.12, .20, 0, 10, 0), footl=(-.13, -.14, 0, 18, 0))
NO = np.array([.98, -.42, 0]); FO = frame((-1, .10, 0)); INH = np.array([-.50, -.10, 1.56])                            # where the navigator offers it; the inhaler, still in the air
def inhaler_at(t): return INH + np.array([.006 * t, .01 * math.sin(t * .5), .012 * math.sin(t * .8)])
def an_inhaler(t): p = inhaler_at(t); an = 1.9 + .5 * t; f = np.array([math.cos(an), -.35 * math.sin(an * .7), math.sin(an)]); return thing(INHALER, p, f, (-math.sin(an), .3, math.cos(an)), 0, 1.9)
def G10(t, W, H):
    t = on2(t); h, o = C('thrown'), C('offers'); v = max(t - h, 0.); k = clamp(t / h, 0., 1.); end = np.array([BACKP[0], BACKP[1], -.02]); st = np.array([.15, .10, .22]); at = st + (end - st) * k + np.array([.10, -.13, 0]) * (1 - math.exp(-v * 1.1)) * (t > h) * .55
    A = slerp(spin(FL, (0, 1, 0), -26), FL, k); wl = {**LIE, 'handr': (.62, -.02, 1.52), 'handl': (-.64, -.02, 1.56), 'chest': (0, -16, 5), 'footr': (.26, .50, .34, 15, 25), 'footl': (-.16, .40, .20, 10, 20), 'curlr': 0., 'curll': 0.}
    fl_ = {**TH, 'handr': (.52, .56, 1.58), 'handl': (-.54, .54, 1.52)}; hang = {**LIE, 'handr': (.44, .10, 1.02), 'curlr': .2, 'handl': (-.52, .08, 1.10)}; d = arc(t, (0, fl_), (h + .02, wl, .10), (h + 1.25, hang, .85)); d = {k_: v_ for k_, v_ in d.items() if k_ not in ('fr', 'nr', 'gripr', 'gripl')}
    up_ = sm(1.75, 2.05, t); nh = NO + (0, 0, 1.62); hurt = h - .04 < t < h + .62; g = nh if t > h + .7 else end + (1, 0, 1.2)
    a = pose('alison', at, A, look=nh if t > h + .62 else at + A[1] * 2 + (0, 0, 1.25), turnmax=60, head=(0, 0, 0), gripr=0., gripl=0., act=g_act(g, **BACK, lid=.05, knit=5, part=4, jaw=6) if hurt else g_act(g, **BACK, lid=.95, browin=2 * (1 - up_), part=2 * (1 - up_)), **d)
    br = math.sin(t * 4.2) * math.exp(-t * .28); ih = inhaler_at(t); see = sm(1.55, 1.68, t) * (1 - sm(2.45, 2.60, t)); ga = np.array(a['H']) * (1 - see) + ih * see; k2 = sm(o - .52, o, t); soft = sm(2.4, 3.0, t)
    b0 = {**RC, 'chest': (0, 30 + 6 * br, 3), 'handr': (.24, .22, .80), 'handl': (-.26, .24, .80), 'curlr': .35, 'curll': .35, 'elbr': (1, -.1, .2), 'elbl': (-1, -.1, .2), 'hips': (0, -.12, -.10)}; more = sm(o + 1.0, o + 1.4, t); bd = blend(blend(b0, OFFER, k2), {**OFFER, 'handr': (.45, .63, 1.31), 'chest': (17, 10, 0), 'hips': (0, .10, -.05)}, more * k2); of = {q_: OFFER[q_] for q_ in ('fr', 'nr')} if k2 > .02 else {}
    b = pose('navigator', NO, FO, look=ga, turnmax=60, gripr=.55, gripl=.55, act=g_act(ga, browin=6 * soft - 2 * (1 - soft), browout=2 * soft, knit=3 * (1 - soft), part=2.5 * (1 - soft) + 1 * soft, corner=.10 * soft), **{**bd, **of})
    dead = (E.DEAD[0], E.DEAD[1], .12 + .24 * min(v / .5, 1)) if t >= h else None; th = [an_inhaler(t), *worn(a)]; L = E.lights(t, off=.30, back=1.25, bx=1.6, panel=.75 - .25 * sm(0, .4, v)); L.append(light(1, (-.5, -2.0, 2.3), .95, -1, 1.7, skip=-2)); L.append(light(1, (.15, -.95, 1.75), 1.15 * k2, 15, .62, skip=-2))
    def over(img, Z, c):
        heel_glints(b, img, Z, c)
        if t >= h:                                                              # the glass of the lamps goes out from her, and does not fall
            for i in range(22):
                an = i * 2.4; e = E.PFACE * (.5 + .5 * math.sin(i * 1.3) ** 2) + np.array([.78, .62, 0]) * math.cos(an) * .9 + np.array([0, 0, 1]) * math.sin(an) * .9; s_ = .55 * (1 - math.exp(-v * 2.2)) + .05 * v; p = E.PANEL + E.PFACE * .14 + e * s_ * (.5 + .5 * ((i * 7) % 5) / 4); z = np.array([math.cos(an + v * 2), 0, math.sin(an + v * 2)]) * .016; glow(img, Z, c, [p - z, p + z], [.0045, .0015], 15 if v < .5 or i % 3 else 9, 10 if v < .25 else 15 if i % 3 else 9)
    return room_shot(Cam((-2.42, -1.18, 1.34), (-.70, -.12, 1.26), 25), [a, b], t, W, H, th, [], L=L, rims=PLAIN, over=over, dead=dead, extra=nape(b))
# ------------------------------------------------------------------ G6: one shot, slowly: past the gun; beside the bolt; and what it does
FOLD = dict(chest=(0, 52, 0), pelvis=(0, 30, 0), hips=(0, -.42, -.10), footr=(.12, .36, .12, 5, 30), footl=(-.14, .46, .28, 12, 30), handr=(.34, .62, 1.12), handl=(-.30, .70, 1.30), curlr=.03, curll=.03, gripr=0., gripl=0.)
CUT6 = (.32, .24)                                                               # seconds after the shot, seconds before the hit
def nav_goes(u):
    """the navigator, u seconds after she is hit: her hand is still open"""
    d = blend({**OFFER, 'handr': (.45, .63, 1.31), 'chest': (17, 10, 0), 'hips': (0, .10, -.05), 'gripr': .5, 'gripl': .5}, FOLD, 1 - math.exp(-max(u, 0) * 3.2)); s = max(u, 0); A = spin(slerp(FO, frame((-1, -.45, 0)), sm(0, 1.6, s)), (1, 0, 0), 5 * s); of = {q_: OFFER[q_] for q_ in ('fr', 'nr')} if u < .12 else {}; return {**d, **of}, NO + np.array([.36 * (s - .35 * (1 - math.exp(-s * 2.5))) + .10 * (1 - math.exp(-s * 6)), .46 * sm(0, 2.4, s), .10 * s]), A
def g6_her(t, p):
    s0 = C('shot'); rec = math.exp(-max(t - s0, 0) * 5) * (t >= s0); aim = sm(s0 - 1.25, s0 - .85, t); at = np.array([BACKP[0] + .055, BACKP[1] - .07, -.02]); breast = np.array([.87, -.42, 1.38]); la = unit(FL @ (breast - (at + (0, 0, 1.0)))); hr = np.array([.30, .22, .92]) * aim + np.array([.34, .02, .80]) * (1 - aim) + np.array([0, -.10, .05]) * rec; fr = unit(la * aim + np.array([0, .75, -.65]) * (1 - aim)) + np.array([0, 0, .30]) * rec
    return pose('alison', at, FL, look=p + (0, 0, 1.55), handr=tuple(hr), fr=tuple(fr), nr=hold((0, 0, 1), fr), curlr=.9, idxr=.55, act=g_act(p + (0, 0, 1.6), **BACK, lid=.95), **LIE), breast
def G6(t, W, H):
    tt = on2(t); s0, h0 = C('shot'), C('hit'); d, p, B = nav_goes(tt - h0); a, breast = g6_her(tt, p); g = held(a, ION, 3. * sm(s0 - .8, s0 - .55, tt), 1.12); muz = g[1:4] + g[4:7] * .31 + g[10:13] * .08; near = math.exp(-((tt - h0 + .10) / .22) ** 2)
    if tt >= s0: g_ = held(g6_her(s0, p)[0], ION, 3., 1.12); muz = g_[1:4] + g_[4:7] * .31 + g_[10:13] * .08
    lk = np.array(a['H']) if tt < h0 + .1 else p + B[1] * 1. + (0, 0, .7); knows = sm(s0 - .7, s0 - .4, tt); hurt = sm(h0, h0 + .1, tt)
    b = pose('navigator', p, B, look=lk, burnt=1. if tt < h0 + .28 else 0., act=g_act(lk, wide=1.2 * knows * (1 - hurt), browin=6, browout=2, part=1 + 2 * knows, corner=.10 * (1 - knows), jaw=9 * hurt * (1 - sm(h0 + .6, h0 + 1.3, tt)), lid=1 - .55 * sm(h0 + .5, h0 + 1.4, tt), push=near), **d)
    th = [g, *worn(a, False)]; live = []; s = (t - s0) / (h0 - s0); dr = unit(breast - muz); q = muz + (breast - muz) * clamp(s, 0., 1.)
    if tt > h0 + .28: k = tt - h0 - .28; tp = np.array([.90, -.42, 1.80]) + np.array([-.62, -.75, -.40]) * (1 - math.exp(-k * .75)); th.append(thing(BTAG, tp, (math.sin(.5 * k - .3), .15, math.cos(.5 * k - .3)), unit((math.sin(k * 1.7) * .8, 0, .3)), 0, 2.6))
    ip = inhaler_at(5.5); dodge = np.array([.10, -.10, .16]) * sm(.12, .5, s); th.append(np.concatenate([[INHALER], an_inhaler(5.5 + .3 * tt)[1:]])); th[-1][1:4] = ip + dodge
    if 0 <= s < 1.12: live.append((q, 1.0, .50))
    c1, c2 = s0 + CUT6[0], h0 - CUT6[1]
    if t < c1: cam = Cam((-1.98, -.62, 1.12), (.62, -.02, 1.20), 30)
    elif t < c2: z_ = muz + (breast - muz) * (.26 + .30 * s); cam = Cam(z_ + (-.66, -.62, .16), z_ + (.62, .06, .04), 25)      # a third as fast as the bolt, which draws ahead of us: a camera that kept beside it flashed (35% in one window)
    else: cam = Cam((-.86, -2.30, 1.02), (.98, .15, 1.24), 25)
    def over(img, Z, cm):
        heel_glints(b, img, Z, cm)
        if 0 <= s <= 1.05:
            e = min(s, 1.); tail = max(0., s - .16); glow(img, Z, cm, [muz + (breast - muz) * tail, muz + (breast - muz) * (tail * .4 + e * .6), q], [.004, .014, .026])
            for k in range(1, 6):                                                # where it has been the air keeps a ring
                w = k / 6.; u = (s - w) * (h0 - s0)
                if 0 < u < .9: c0 = muz + (breast - muz) * w; e1 = unit(np.cross(dr, (0, 0, 1))); e2 = np.cross(dr, e1); an = np.linspace(0, 2 * math.pi, 40); rr = .05 + .24 * u ** .6; glow(img, Z, cm, [c0 + (e1 * math.cos(z) + e2 * math.sin(z)) * rr for z in an], [.006 * (1 - u / .9) + .0015] * 40, 11, 12)
        if tt > h0 + .28:                                                        # the red cord, broken: a piece goes with her, a piece stays on the tag
            k = tt - h0 - .28; i_ = [n for n, z in enumerate(th) if z[0] == BTAG][0]; tp = th[i_][1:4]; f = th[i_][4:7]; z0 = tp + f * .055; glow(img, Z, cm, [z0 + np.array([.05 * math.sin(i * 1.1 + k), 0, .035 * i + .02 * math.cos(i + k)]) for i in range(5)], [.009] * 5, 13, 13)
    L = E.lights(tt, off=.30, back=1.5, bx=1.3); L.append(light(1, (-.2, -2.6, 2.4), 1.2, -1, 1.9, skip=-2)); L.append(light(1, (.15, -.95, 1.75), 1.0 * (1 - sm(h0, h0 + .5, tt)), 15, .62, skip=-2))
    return room_shot(cam, [a, b], tt, W, H, th, live, L=L, over=over, dead=E.DEAD, extra=nape(b))
# ------------------------------------------------------------------ G7: through, and out
def G7(t, W, H):
    t = on2(t); u = C('through'); g = C('gone'); x = 1.75 + (3.0 - 1.75) * t / u if t < u else 3.0 + .9 * (t - u) + 3.4 * max(t - u - .1, 0) ** 2.0
    A = spin(spin(frame((-1, -.45, 0)), (1, 0, 0), -14 * t), (0, 0, 1), 12 * t); d = {**FOLD, 'chest': (0, 34, 0), 'handr': (.44, .62, 1.30), 'handl': (-.42, .66, 1.42)}; c = np.array([x, 0, 1.50]); at = c - np.array([0, -.30, 1.0]) @ A
    b = pose('navigator', at, A, head=(8, 30, 6), burnt=0., act=dict(lid=.25, part=2, browin=3), **d)
    L = E.lights(t); L.append(light(1, (.6, -1.4, 2.6), .7, -1, 1.8, skip=-2)); L.append(light(1, (x - 1.2, -1.0, 2.6), .75, -1, 1.6, skip=-2))
    ps = [b] if x < 26 else []; pel = b['pelvis'] - A[1] * .14; hit = [(pel[1], pel[2], u - .12, .75), (b['heel']['l'][1], b['heel']['l'][2], u + .22, .5), (b['heel']['r'][1], b['heel']['r'][2], u + .36, .4)] if False else [(.10, 1.36, u - .06, .85), (-.42, .98, u + .24, .45)]; th = []
    for i, (y, z) in enumerate(((.18, 1.98), (-.30, 1.74), (.42, 1.62), (-.06, 2.18), (.12, 1.30), (-.36, 2.04))):       # the ships she has left go after her, one by one
        ti = u + .42 + .27 * i; xi = 3.0 + (t - ti) * (1.25 if t < ti else 1.25 + 1.6 * (t - ti)); a_ = t * (1.3 + .3 * i) + i * 2.; zz = z - .10 + .04 * t
        if xi > .9 and xi < 14: th.append(thing(TAGK, (xi, y, zz), (math.cos(a_), .6 * math.sin(a_ * .7), math.sin(a_)), (-math.sin(a_), .5, math.cos(a_)), 0, 2.4))
        hit.append((y, z - .10 + .04 * ti, ti, .16))
    return room_shot(Cam((-.35, -1.05, 1.62), (3.0, .02, 1.40), 31), ps, t, W, H, th, L=L, hits=hit)
for _g in (H1, H2, H3, G1, G3, G4, G5, G8, G9, G10, G7): _g.on = 2                                   # figures change on twos and these cameras do not travel
