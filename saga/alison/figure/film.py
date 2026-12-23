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
    return E.shot(cam, ps, t, W, H, L=L, sc=fscene, ph=fphase, tail=np.concatenate(th) if len(th) else np.zeros(0), mine=ARAMP, own=AOWN, extra=extra, **kw)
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
C5 = {k: C(k) for k in ('baton2', 'swing', 'caught', 'baton_loose', 'baton_gone', 'thrown')}
FLING = 7.08                                                                    # her hands open against the girl
def fight(t):
    c = C5; ANG = dict(knit=3.5, browin=-2.5, lid=.85, **BACK); fa, fb = frame((1, -.42, 0)), frame((-1, -.46, 0)); act = lambda g, **k: dict(gaze=tuple(g), **k); fly = None
    if t < 3.10:                                                                # raised; caught
        k = sm(c['caught'] - .33, c['caught'], t); pa = np.array([-.62 + .26 * sm(1.6, 1.8, t) + .22 * k, -.32, 0]); pb = np.array([.88 + .10 * sm(.9, 1.1, t) - .10 * k, -.28, 0])
        da = arc(t, (0, A0), (c['baton2'], A1, .13), (1.70, A2, .20), (c['caught'], A3, .33)); db = arc(t, (0, B0), (c['baton2'] + .17, B1, .17), (c['caught'], B3, .15)); la, lb = pb + (-.05, -.05, 1.62), pa + (.05, -.05, 1.6)
        sc = sm(.85, .95, t) * (1 - k); a = pose('alison', pa, fa, look=la, act=act(la, **ANG), gripr=.5, gripl=.5, **da)
        ex = dict(handl_w=a['j']['wr'] + (a['j']['er'] - a['j']['wr']) * .22 + np.array([.075, -.055, .01]), fl=(.25, 1, .35), nl=(-.9, .1, .3), curll=.6) if t >= c['caught'] - .05 else {}
        return a, pose('navigator', pb, fb, look=lb, act=act(lb, wide=2.2 * sc, browin=6 * sc - 3 * (1 - sc), knit=5 * k, part=3, jaw=2 + 3 * k), gripr=.5, gripl=.5, **{**db, **ex}), None
    if t < 6.75:                                                                # the S
        th = keys(t, (3.10, 38), (3.27, 0), (4.0, -9), (4.17, -160), (c['baton_loose'], -166), (6.7, -206)); R = turn((0, 1, 0), th); far = .30 + .10 * sm(c['baton_loose'], 5.2, t)
        out = []
        for who, sgn, d in (('alison', 1, AS), ('navigator', -1, BS)):
            up = np.array([.94, 0, -.34]) * sgn; f = np.array([-.34, -.30, -.94]) * np.array([sgn, 1, sgn]); A_ = frame(f, up) @ R.T; s = WHO[who]['size']; hd = CQ + R @ (np.array([-.16, 0, .30]) * sgn * (far / .30)); at = hd - A_[2] * 1.62 * s - A_[1] * .06; out.append((who, at, A_, d, hd))
        hub = CQ + R @ np.array([.10, -.10, .02]); (w1, at1, A1_, d1, h1), (w2, at2, A2_, d2, h2) = out; loose = t >= c['baton_loose']; opn = sm(c['baton_loose'], c['baton_loose'] + .2, t)
        T_ = A1_ @ (R @ unit((.55, -.25, .85))); F_ = A1_ @ unit(hub - h1); d1 = {**d1, **grip(tuple(T_), tuple(F_))}
        if loose: d1['curlr'] = .05
        a = pose(w1, at1, A1_, look=h2, turnmax=60, handr_w=hub + (R @ np.array([.0, 0, .10])) * (1 + opn), act=act(h2, **ANG), **d1)
        o, X = a['handR']; b = pose(w2, at2, A2_, look=h1, turnmax=60, handl_w=a['j']['wr'] + (a['j']['er'] - a['j']['wr']) * .1 if not loose else hub - R @ np.array([.05, 0, .12]), handr_w=hub - R @ np.array([.06, .0, .16]), curll=.8 * (1 - opn) + .1, curlr=.4, act=act(h1, browin=-3, knit=5, part=3, jaw=5, stretch=3), **{k: v for k, v in d2.items() if k not in ('handl',)})
        if loose:
            k = c['baton_loose']; q0 = np.array([1.05, -.42, 1.42]); q1 = np.array([3.0, -.15, 1.72]); s = (t - k) / (c['baton_gone'] - k); p = q0 + (q1 - q0) * s; w = 7.0 * (t - k); fly = (p, unit((math.cos(w), -.2, math.sin(w))), unit(q1 - q0))
        return a, b, fly
    c0 = np.array([-.02, -.12, .0]); hit = E.PANEL + E.PFACE * .40; k = clamp((t - FLING) / (c['thrown'] - FLING), 0., 1.); v = max(t - c['thrown'], 0)
    pa = c0 + (np.array([hit[0], hit[1], .10 - .10 * (1 - math.exp(-v * 2))]) - c0) * k + np.array([0, 0, .12]) * math.sin(math.pi * k); pb = np.array([.72, -.10, 0]) + np.array([.42, .10, 0]) * (1 - math.exp(-max(t - FLING, 0) * 1.7)); f = slerp(fa, spin(frame(unit(E.PFACE + np.array([.25, 0, 0]))), (0, 1, 0), 9), k)
    da = arc(t, (6, {**TH, 'chest': (0, 6, 0), 'hips': (0, 0, 0), 'pelvis': (0, 0, 0), 'handr': (.34, .40, 1.30), 'handl': (-.34, .40, 1.34), 'footr': (.12, -.2, .1, 5, 40), 'footl': (-.12, .1, .06, 5, 20)}), (FLING + .09, TH, .10), (c['thrown'], WL, .08), (8.35, W2, .6)); db = arc(t, (6, {**KI, 'handr': (.18, .34, 1.40), 'handl': (-.18, .34, 1.40), 'chest': (0, -10, 0)}), (FLING + .04, KI, .10), (c['thrown'] + .4, RC, .4), (8.45, R2, .45))
    la, lb = pb + (0, 0, 1.6), pa + (0, 0, 1.4); pity = sm(8.1, 8.4, t); hurt = c['thrown'] - .02 < t < c['thrown'] + .55
    return pose('alison', pa, f, look=la, turnmax=60, act=act(la, **ANG) if not hurt else dict(lid=.05, knit=5, part=4, jaw=6, **BACK), **da), pose('navigator', pb, fb, look=lb, gripr=.6, gripl=.6, act=act(lb, browin=6 * pity - 3 * (1 - pity), knit=5 * (1 - .6 * pity), part=3, jaw=5 * (1 - pity), stretch=3 * (1 - pity)), **db), None
def G5(t, W, H):
    t = on2(t); c = C5; a, b, fly = fight(t); on = c['baton2'] <= t; th, live, rims = [], [], []; gone = t - c['baton_gone']; q = None; fl = {}
    if fly is not None: q = thing(BATON, fly[0], fly[1], np.cross(fly[1], (0, 1, 0)), 1., 1.2)
    elif t < 6.75: q = held(a, BATON, sm(c['baton2'] - .15, c['baton2'], t), 1.2)
    if q is not None: th.append(q); mid = q[1:4] + q[4:7] * .32
    lit = on and gone < .3 and q is not None
    if lit: live.append((mid, 2.2 if gone < 0 else .6, .95)); rims = [('at', tuple(mid), 1.15 if fly is None else .9, .97, 12, .22)]
    v = t - c['thrown']; dead = E.DEAD if v > .3 else (E.DEAD[0], E.DEAD[1], .12 + .24 * max(v, 0) / .3) if v >= 0 else None; dark = sm(0, .15, gone)
    if t < c['caught'] - .04: cam = Cam((-.05, -2.78, 1.42), (.10, .2, 1.30), 25)
    elif t < 3.10: cam = Cam((.12, -2.45, 1.66), (.45, .1, 1.72), 31)
    elif t < 6.75: cam = Cam((.05, -2.85, 1.40), (1.02, .3, 1.36), 24)
    else: cam = Cam((-.62, -2.85, 1.12), (-.40, .3, 1.10), 23, roll=-3)
    L = E.lights(t, off=.8 if t < 6.75 else .4, back=2.9 * (1 - .55 * dark), bx=1.1 if t > c['caught'] - .04 and t < 6.75 else .3, tunnel=1.2 - .3 * dark); L.append(light(1, (-.2, -2.6, 2.6), .8 if t < 6.75 else 1.5, -1, 1.9, skip=-2))
    if not lit: rims = [((-.85, .25, -.25), .97, 15, .5), ((.80, .5, -.35), .97, 9, .5)]
    def over(img, Z, cm):
        if not lit: return
        o, f = q[1:4], q[4:7]; glow(img, Z, cm, [o + f * .10, o + f * .56], [.024, .018])
        if fly is not None and gone < 0:                                         # its way through the air
            n = 10; tr = []
            for i in range(n):
                u = t - .60 * (1 - i / (n - 1))
                if u >= c['baton_loose']: z = fight_fly(u); tr.append(z[0])
            if len(tr) > 1: glow(img, Z, cm, tr, np.linspace(.002, .022, len(tr)), 11, 12)
    return room_shot(cam, [a, b], t, W, H, th, live, L=L, hits=[(-.15, 1.72, c['baton_gone'], 1.1)], over=over, rims=rims, dead=dead)
def fight_fly(t): k, g = C5['baton_loose'], C5['baton_gone']; q0 = np.array([1.05, -.42, 1.42]); q1 = np.array([3.0, -.15, 1.72]); w = 7.0 * (t - k); return q0 + (q1 - q0) * (t - k) / (g - k), unit((math.cos(w), -.2, math.sin(w)))
# ------------------------------------------------------------------ G6: one shot, slowly
FOLD = dict(chest=(0, 52, 0), pelvis=(0, 30, 0), hips=(0, -.42, -.10), footr=(.12, .36, .12, 5, 30), footl=(-.14, .46, .28, 12, 30), handr=(.34, .62, 1.12), handl=(-.30, .70, 1.30), curlr=.03, curll=.03, gripr=0., gripl=0.)
def nav_goes(u, x0=1.15):
    """the navigator, u seconds after she is hit"""
    st = dict(handr=(.36, .30, 1.22), handl=(-.36, .34, 1.26), curlr=.05, curll=.05, footr=(.12, .06, 0, 10, 0), footl=(-.13, -.12, 0, 18, 0), chest=(0, 2, 0), gripr=.5, gripl=.5)
    d = blend(st, FOLD, 1 - math.exp(-max(u, 0) * 3.2)); s = max(u, 0); x = x0 + .52 * (s - .35 * (1 - math.exp(-s * 2.5))) ; A = spin(frame((-1, -.50, 0)), (1, 0, 0), 5 * s); return d, np.array([x, .04, .10 * s]), A
def G6(t, W, H):
    t = on2(t); s0, h0 = C('shot'), C('hit'); back = E.PANEL + E.PFACE * .42; rec = math.exp(-max(t - s0, 0) * 5) * (t >= s0); aim = sm(s0 - .85, s0 - .62, t)
    d, p, B = nav_goes(t - h0); breast = np.array([1.0, -.05, 1.36]); lie = dict(footr=(.22, .42, .18, 15, 25), footl=(-.12, .22, .02, 10, 20), handl=(-.58, -.02, 1.05), chest=(0, -6, 5), pelvis=(0, 6, 0), hips=(0, -.02, -.34), curll=.2, kneer=(.3, 1, .1), kneel=(-.3, 1, 0))
    F = frame(unit(E.PFACE + np.array([.55, 0, 0]))); at = np.array([back[0], back[1], -.02]); la = F @ (breast - (at + (0, 0, .95))); la = unit(la); hr = np.array([.30, .22, .92]) * aim + np.array([.34, .02, .78]) * (1 - aim) + np.array([0, -.10, .05]) * rec
    a = pose('alison', at, F, look=p + (0, 0, 1.5), handr=hr, fr=tuple(la + np.array([0, 0, .30]) * rec), nr=hold((0, 0, 1), la), curlr=.9, idxr=.55, act=dict(**BACK, gaze=tuple(p + (0, 0, 1.55)), lid=.95), **lie)
    lk = np.array(a['H']) if t < h0 + .1 else p + B[1] * 1.0 + (0, 0, .7); fear = 1 - sm(h0, h0 + .1, t); near = math.exp(-((t - h0 + .10) / .22) ** 2)
    b = pose('navigator', p, B, look=lk, burnt=1. if t < h0 + .28 else 0., act=dict(gaze=tuple(lk), wide=1.5 * fear, browin=6, part=3, jaw=4 * fear + 9 * (1 - fear) * (1 - sm(h0 + .6, h0 + 1.3, t)), lid=1 - .55 * sm(h0 + .5, h0 + 1.4, t), push=near), **d)
    g = held(a, ION, 3. if t > s0 - .5 else 1., 1.35); muz = g[1:4] + g[4:7] * .33 + (0, 0, .07); th = [g]; live = []; s = (t - s0) / (h0 - s0); q = muz + (breast - muz) * clamp(s, 0., 1.)
    if t > h0 + .28: k = t - h0 - .28; tp = np.array([.98, -.50, 1.86]) + np.array([-.84, -1.15, -.55]) * (1 - math.exp(-k * .75)); th.append(thing(BTAG, tp, (math.sin(.5 * k - .3), .15, math.cos(.5 * k - .3)), unit((math.sin(k * 1.7) * .8, 0, .3)), 0, 3.0))
    if 0 <= s < 1.12: live.append((q, 1.5, .55))
    dr = unit(breast - muz)
    def over(img, Z, cm):
        if 0 <= s <= 1.05:
            e = min(s, 1.); tail = max(0., s - .16); glow(img, Z, cm, [muz + (breast - muz) * tail, muz + (breast - muz) * (tail * .4 + e * .6), q], [.006, .024, .048])
            for k in range(1, 6):                                                # where it has been the air keeps a ring
                w = k / 6.; u = (s - w) * (h0 - s0)
                if 0 < u < .9: c0 = muz + (breast - muz) * w; e1 = unit(np.cross(dr, (0, 0, 1))); e2 = np.cross(dr, e1); an = np.linspace(0, 2 * math.pi, 40); rr = .07 + .26 * u ** .6; glow(img, Z, cm, [c0 + (e1 * math.cos(z) + e2 * math.sin(z)) * rr for z in an], [.007 * (1 - u / .9) + .0015] * 40, 11, 12)
        if t > h0 + .28:                                                         # the red cord, broken: a piece goes with her, a piece stays on the tag
            k = t - h0 - .28; tp = th[1][1:4]; f = th[1][4:7]; z0 = tp + f * .062; glow(img, Z, cm, [z0 + np.array([.05 * math.sin(i * 1.1 + k), 0, .040 * i + .02 * math.cos(i + k)]) for i in range(5)], [.010] * 5, 13, 13)
    L = E.lights(t, off=.30, back=2.4, bx=.7); L.append(light(1, (-.2, -2.6, 2.4), 1.35, -1, 1.9, skip=-2))
    return room_shot(Cam((-.40, -3.10, 1.05), (-.14, .3, 1.17), 27), [a, b], t, W, H, th, live, L=L, over=over, dead=E.DEAD)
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
for _g in (G1, G3, G4, G5, G6, G7): _g.on = 2                                   # figures change on twos and these cameras do not travel
