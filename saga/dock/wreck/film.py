"""D1 to D6: one masked person alone with a lamp inside an enormous folded thing. Writing, a memory that breaks in twice, a passage, a curve."""
import crimson, old; old.use('dock/wreck', '!shift/common', 'shift/window')
import sys, math, pathlib, functools
import numpy as np, cv2
import clock, burin
from burin import Cam, LIN
from tools import sm, mix, two, keys, blink
from props import stance
import inside as I
from clock import cue
def unit(v): v = np.asarray(v, float); return v / np.linalg.norm(v)
# ------------------------------------------------------------------ somebody who walks
def walk(p, stride=1.25, lift=.11, hr=(.24, .34, 1.02), hl=None, swing=.0, lean=5., look=(0., 0.), hips=.0, k=1., **kw):
    """the small figure at phase p of its walk (1 = two steps). k: how much it walks, 0 stands"""
    def foot(q):
        q = q % 1.; a = .3 * stride
        if q < .6: return a * (1 - 2 * q / .6), 0.
        u = (q - .6) / .4; e = u * u * (3 - 2 * u); return a * (2 * e - 1), lift * math.sin(math.pi * u) ** .8
    (yr, zr), (yl, zl) = foot(p), foot(p + .5); s = math.sin(2 * math.pi * p + .6); c = math.cos(4 * math.pi * p)
    hl = hl or (-.27, .04 - .24 * s * k, .84 + .03 * abs(s) * k); return dict(footr=(.09, yr * k), footl=(-.09, yl * k), rise_r=zr * k, rise_l=zl * k, hips=hips + k * (.030 + .018 * c), hr=(hr[0], hr[1] + swing * s, hr[2] + .012 * c * k), hl=hl, lean=lean, look=look, twist=4. * s * k, lamp=1, er=(.7, -.7, -.5), **kw)
# ------------------------------------------------------------------ D1: a very high hall, folded unevenly out of one sheet, and somebody very small at the foot of it
FOLDS = [((-44., 16.), (-52., 9.)), ((-31., 9.), (-27., 23.)), ((-22.5, 18.), (-31., 6.)), ((-14., 8.), (-8., 25.)), ((-8.5, 18.), (-13.5, 8.)), ((-1.5, 6.5), (4., 21.)), ((3.4, 19.), (-1.5, 7.))], [((6.5, 20.), (12., 25.)), ((9.5, 13.5), (5.5, 14.)), ((13., 24.), (18., 28.)), ((20.5, 9.), (17., 16.)), ((24., 24.), (30., 20.)), ((36., 10.), (33., 19.)), ((44., 24.), (50., 12.))]
@functools.lru_cache(1)
def hall1():
    """the back wall: pleats that all lean another way, and go up out of the picture (their tops are 46 m up). Between its two halves a slit, and nothing behind it"""
    S = I.Sheet(rule=.05); n = 0; gains = {4: .16, 5: .16}
    for run in FOLDS:
        f = [np.array([*a, 0.]) for a, _ in run]; g = [np.array([*b, 46.]) for _, b in run]; last = None
        for k in range(len(run) - 1):
            A, B, C, D_ = f[k], f[k + 1], g[k + 1], g[k]; two_ = ((A, B, D_), (B, C, D_)) if k % 2 == 0 else ((A, B, C), (A, C, D_))
            if k % 2: two_ = (two_[1], two_[0])
            for q in two_: S.leaf(f'w{n}', list(q), gain=gains.get(n, 1.), **(dict(angle=62. if n == 0 else 28.) if last is None else dict(of=last))); last = f'w{n}'; n += 1
    # one that has come loose and stands far in front of the others: from this side it is black, only its edge is not
    S.leaf('near', [(10.4, -13., 0.), (13.6, -14.778, 0.), (3.4, -5.0, 34.), (.6, -3.444, 34.)], angle=70., gain=.9)
    # one that is broken off
    a, b, up = np.array([-20.6, 2.4, 0.]), np.array([-13.4, 4.6, 0.]), np.array([-.05, .16, 1.]); at = lambda s, z: a + (b - a) * s + up * z
    S.leaf('broken', [at(0, 0), at(1, 0), at(1.0, 5.4), at(.74, 9.6), at(.80, 11.0), at(.34, 17.2), at(.27, 15.2), at(-.10, 18.4)], angle=40.)
    S.leaf('floor', [(-90., -70., 0), (90., -70., 0), (90., 40., 0), (-90., 40., 0)], angle=9., mat=I.FLOOR, edge=0.); return S
def D1_man(t):
    t2 = two(t); go = cue('looks_up'); stop = go - .15; T = 1.12; v = 1.22; x = lambda t: -11.6 + v * (min(t, stop) - max(0., .0)); k = 1 - sm(stop - .25, stop + .15, t2); p = min(t2, stop) / T
    up = sm(go, go + .55, t2); q = walk(p, hr=(mix(.24, .20, up), mix(.36, .42, up), mix(1.02, 1.62, up)), look=(mix(0., 24., up), mix(-6., 42., up)), lean=mix(5., -4., up), k=k); return stance(at=(x(t2), 1.0, 0.), yaw=-90. + 10. * up, **q)
def D1(t, W, H):
    P = D1_man(t); lp = I.lamp_of(P); S = hall1(); arr = S.arrays(); up = sm(cue('looks_up') + .1, cue('looks_up') + 1.5, t); cam = Cam((0., -40. + .10 * t, 3.2), (0., 0., 3.2 + 40 * math.tan(math.radians(7.0))), 37)
    L = [I.lamp(lp, mix(1.16, 1.16, up), mix(11., 30., up), only=2), I.lamp(lp, 1.3, 2.2, only=1), I.lamp(lp, .8, 1.6, only=2)]
    img, Z = I.press(arr, cam, W, H, lights=L, men=[P], amb=.16, far=3.); I.edges(img, Z, cam, S, arr, L[:1], k=1.2, tol=.0010); I.kept(img, Z, cam, lp, 3.4); return burin.down(img, 2)
# ------------------------------------------------------------------ near things: a hand, a lamp, a wall with writing on it
import cast, hand as HN, nearby as N, marks as MK, lift
from burin import light
cast.HERE = pathlib.Path(__file__).resolve().parent                                    # the clothes we hang are kept here, not in the first film's folder
def over(img, Z, L): k = L.Z < Z; img[k] = L.img[k]; Z[k] = L.Z[k]
# ------------------------------------------------------------------ D2: a plain wall; the lamp comes along flat against it, and it is written on
E2 = np.array([math.cos(math.radians(5.)), 0., math.sin(math.radians(5.))]); UP2 = np.array([-E2[2], 0., E2[0]])
def leaf_way(up, back): a = math.radians(back); return unit(up * math.cos(a) + np.array([0, 1., 0]) * math.sin(a))
CU2, CL2 = leaf_way(UP2, 17.), leaf_way(-UP2, 25.)
def wall2(deep=1.):
    S = I.Sheet(rule=.0085); p = lambda x: E2 * x; a, b = MK.find('ssl', 1, 0)
    S.leaf('up', [p(-5.), p(16.), p(16.) + CU2 * 1.9, p(-5.) + CU2 * 1.9], angle=27., edge=(1, 0, 0, 0)); S.leaf('low', [p(16.), p(-5.), p(-5.) + CL2 * 2.2, p(16.) + CL2 * 2.2], of='up', edge=0); S.marks('up', 'low', row=0, u0=a - 5. - .50, deep=.011 * deep); return S
CAM2 = Cam((.12, -.98, .115), (.43, 0., .045), 30)
def D2_lamp(t):
    m = cue('marks_appear'); return np.array(keys(t, (0., (.34, -1.25, .42)), (m - .60, (.26, -1.18, .40)), (m + .10, (-.20, -.46, .16)), (m + .75, (-.115, -.105, .03)), (cue('hand_near'), (-.045, -.092, .030)), (5., (-.035, -.090, .032))))
def D2(t, W, H):
    lp = D2_lamp(t); flat = sm(-.80, -.14, lp[1]); S = wall2(mix(.10, 1., flat)); arr = S.arrays(); cam = CAM2; t2 = two(t)
    L = [I.lamp(lp, mix(.98, 1.7, flat), mix(1.5, 1.0, flat), only=2, fall=mix(2., 1.5, flat), near=.10)]
    h = cue('hand_near'); u = sm(h - .80, h + .20, t2); tip = np.array([.64, -.050 - .16 * (1 - u), -.005 - .20 * (1 - u)]) + np.array([.26, -.10, -.26]) * (1 - u); f = unit((-.66, .20, .52)); HP = HN.pose(at=tip - f * .175, f=f, n=(-.30, .93, -.10), shape=HN.blend(HN.RELAXED, HN.FLAT, .40 + .25 * u), right=True, wrap=1., scale=1.05, fore=(.52, -.44, -.62), forelen=.12)
    wr = HP[:3]; a = unit((.52, -.44, -.62)); sl = N.sleeve(wr + a * .05, wr + a * .55, .047, .080); lt = [light(1, lp, 1.9, 15, .75)]
    img, Z = I.press(arr, cam, W, H, lights=L, amb=.0, shade=(lambda Z, M: N.shade_on(cam, Z, M >= 14, lp, HP, sl, near=.11)) if u > .02 else None, floor_=.12); I.edges(img, Z, cam, S, arr, L, k=.9, wide=1.5)
    if u > .0: over(img, Z, N.hand(cam, W, H, HP, lt, sleeve=sl))
    over(img, Z, N.lampbody(cam, W, H, lp, tilt=(4., -3.))); return burin.down(img, 2)
# ------------------------------------------------------------------ the mask, in the wreck's own registers: no violet, their lamp and what the bone walls give back of it
def _ramps():
    c = cast; warm, cold = {}, {}
    for m in (c.CAPM, c.BANDM): warm[m] = [0, 1, 1, 8, 14, 15]; cold[m] = [0, 1, 1, 8, 8, 9]
    warm[c.DARN] = [0, 1, 8, 14, 15]; cold[c.DARN] = [0, 1, 8, 8, 9]; warm[c.PLATE] = [1, 8, 9, 14, 15, 15]; cold[c.PLATE] = [0, 1, 8, 9, 10, 10]; warm[c.RIMG] = [0, 1, 8, 14, 15]; cold[c.RIMG] = [0, 1, 8, 9, 10]
    for m in (c.RUBBER, c.BARREL, c.BOOTM): warm[m] = [0, 0, 1, 1, 8, 14]; cold[m] = [0, 0, 1, 1, 8]
    for m in (c.CAN, c.CANC, c.HOSEM, c.SOLEM): warm[m] = [0, 0, 1, 8, 14, 15]; cold[m] = [0, 0, 1, 8, 9]
    for m in (c.ORING, c.CL + c.SLEEVER, c.CL + c.BLANKET): warm[m] = [0, 1, 14, 14, 14, 15]; cold[m] = [0, 1, 14, 14, 14]
    for m in (c.CL + c.SCARF, c.CL + c.JACKET, c.CL + c.SLEEVEL): warm[m] = [0, 1, 1, 8, 14, 15]; cold[m] = [0, 1, 1, 8, 9, 9]
    warm[c.CL + c.TROUSER] = [0, 1, 1, 8, 14]; cold[c.CL + c.TROUSER] = [0, 0, 1, 1, 8]; warm[c.CL + 20 + c.TROUSER] = [0, 1, 8, 14, 14]; cold[c.CL + 20 + c.TROUSER] = [0, 1, 8, 8, 9]
    for m in (c.SKINM, c.LIDM): warm[m] = [0, 1, 1, 8, 14, 14]; cold[m] = [0, 0, 1, 1, 8]
    warm[c.WHITEM] = [1, 8, 9, 10, 10]; cold[c.WHITEM] = [0, 1, 8, 9, 9]; warm[c.IRISM] = [0, 0, 1, 8]; cold[c.IRISM] = [0, 0, 1, 1]
    for k in range(9): warm[c.CL + 10 + k] = cold[c.CL + 10 + k] = [0, 0, 1, 1]
    warm[c.HANDRM] = [0, 1, 1, 8, 14, 15]; cold[c.HANDRM] = [0, 1, 1, 8, 9]; warm[c.HANDLM] = [0, 1, 8, 14, 14, 15]; cold[c.HANDLM] = [0, 1, 8, 8, 9]
    return {0: cold, 2: warm}
RAMPSW = _ramps()
def writing_in(L, k, u0, row=0, k0=.9, size=5.2, tilt=-.10, low=-.05, wide=.030, own=True):
    """the strokes, small, in the glass of both lenses: gold on the dark one, and only beside the eye in the lit one. u0: which part of the writing (metres) is at the middle"""
    for n, (j, i, u, v, *_ ) in enumerate(cast.glass(L)):
        q = 1 + .22 * (u * u + v * v); x, y = u * q, v * q - low - tilt * u; a = np.zeros(len(u)); s = -x / size * 5.2 + u0 if not own else -x * .20 + u0
        for K in MK.strokes(u0 - .30, u0 + .30, row):
            c = (K[0] - u0) / .20; w = wide * (.8 + .4 * abs(math.sin(K[0] * 91.))); hit = np.clip((w - np.abs(-x - c + .06 * y)) / .012 + .5, 0, 1) * (y > K[1] * 3.4) * (y < K[2] * 3.4); a = np.maximum(a, hit)
        m = L.M[j, i]; eye = (m == cast.LIDM) | (m == cast.LASH) | (m == cast.CATCH) | ((m >= cast.WHITEM) & (m <= cast.PUPILM)); a = np.where(eye, 0., a) * k * np.clip((1 - np.hypot(u, v)) / .12, 0, 1); yield n, j, i, a
def D3(t, W, H):
    t2 = two(t); kn, sb = cue('eye_knows'), cue('starts_back'); back = sm(sb - .06, sb + .20, t2)
    g = keys(t2, (0., (.95, .02)), (.30, (.95, .02)), (.42, (.55, -.02)), (.80, (.55, -.02)), (.92, (.20, .0)), (1.30, (.20, .0)), (1.42, (-.18, .02)), (1.72, (-.18, .02)), (1.84, (-.62, .03)), (sb, (-.62, .03)), (sb + .10, (-.50, .10)), (4.5, (-.55, .06)))
    o = keys(t2, (0., (.78, .0)), (kn - .04, (.72, .0)), (kn + .16, (1.20, -.020)), (sb - .05, (1.16, -.018)), (sb + .08, (1.42, -.040)), (4.5, (1.30, -.034))); b = keys(t2, (0., (.10, .0)), (kn, (.10, .0)), (kn + .20, (.55, .040)), (sb, (.55, .036)), (sb + .10, (.85, .062)), (4.5, (.80, .056)))
    hd = keys(t2, (0., (6, -4, 0)), (1.7, (0, -3, 0)), (kn, (-2, -2, 0)), (sb - .05, (-3, -2, 1)), (sb + .18, (7, 9, 4)), (4.5, (5, 7, 4)))
    cam = Cam((0., 2., .03), (0., 0., .0), 36 * 2 / .50); at = np.array([-.035, -.10 * back, .004 - .012 * back]); lp = np.array([-.33, .50, -.13]); lt = [light(1, lp, 1.65, 15, .60), light(0, (.85, .30, .25), .34, -1)]
    L = cast.close(cam, W, H, head=at, pose='STAND', yaw=-24, look=hd, open=o[0] * blink(t2, sb + .02, .05, .04, .12), lower=o[1], gaze=g, brow=b[0], lift=b[1], lights=lt, amb=.10, darn=False, eyelight=1.0, eyes=1.35, eyehard=1., seal=1, glint=.021, catch=(-.032, .030), breath=.4, ramps=RAMPSW)
    img = np.zeros_like(L.img) + LIN[0]; u0 = keys(t2, (0., 2.05), (1.75, 2.55), (4.5, 2.55))
    for n, j, i, a in writing_in(L, 1., u0): a = (a * (1. if n == 0 else .55))[:, None].astype(np.float32); L.img[j, i] = L.img[j, i] * (1 - a) + LIN[15] * a
    k = L.M >= 0; img[k] = L.img[k]; return burin.down(img, 2)
D3.on = 2
# ------------------------------------------------------------------ D4: a narrow fold, written on from end to end; they come along it toward us, faster
@functools.lru_cache(1)
def fold4():
    """two walls that lean together a long way up. Each is folded lengthwise three times, and the creases are written on"""
    S = I.Sheet(rule=.022); y0, y1 = -2.5, 34.; Q = [(.86, 0.), (.66, .92), (.98, 1.62), (.60, 2.55), (.84, 3.6), (.30, 6.4), (.0, 9.)]
    S.leaf('floor', [(-.86, y0, 0), (.86, y0, 0), (.86, y1, 0), (-.86, y1, 0)], angle=78., mat=I.FLOOR, edge=(0, 0, 0, 0))
    for sg, nm in ((-1, 'l'), (1, 'r')):
        q = [(sg * a, z) for a, z in Q]
        for k in range(len(q) - 1): S.leaf(f'{nm}{k}', [(q[k][0], y0, q[k][1]), (q[k][0], y1, q[k][1]), (q[k + 1][0], y1, q[k + 1][1]), (q[k + 1][0], y0, q[k + 1][1])], edge=(1, 0, 1, 0), **(dict(angle=38. * sg) if k == 0 else dict(of=f'{nm}{k - 1}')))
        S.marks(f'{nm}0', f'{nm}1', row=1 + (sg > 0), k=1.5, u0=3.); S.marks(f'{nm}2', f'{nm}3', row=3 + (sg > 0), k=1.7, u0=5.); S.marks(f'{nm}1', f'{nm}2', row=5 + (sg > 0), k=1.3, u0=1.)
    return S
import gait
CUT4 = clock.CUT and 2.25                                                                # where the flash P4 stands: after it they are nearer
def D4_way(t):
    """how far away they are, and the phase of their walk (1 = two steps)"""
    f, st = cue('faster'), cue('stumbles'); n = 200; a = CUT4 if t >= CUT4 else 0.; g = lambda u: np.interp(u, (0., f, f + .4, st, st + .40, 9.), (1.25, 1.3, 2.05, 2.1, .25, .0)); u = np.linspace(a, max(t, a), n); w = np.linspace(0, t, n)
    u0 = np.linspace(0, CUT4 or 0., n); far = 4.62 + float(np.trapezoid(g(u0), u0)) + .10 if CUT4 else 5.65      # the flash takes no time: they go on from where they were
    return (4.62 if t >= CUT4 else far) - float(np.trapezoid(g(u), u)), .30 + float(np.trapezoid(np.interp(g(w), (0., 1.2, 2.1), (.6, .95, 1.22)), w))
def glint_on(L, side=0, k=1., reg=15, at=(-.62, -.42), r=.36):
    """the lamp in one lens: a hard bright piece at the edge of the glass. side 0: their right"""
    for n, (j, i, u, v, *_) in enumerate(cast.glass(L)):
        if n != side: continue
        rr = np.hypot(u, v); a = (np.clip((rr - .60) / .05, 0, 1) * np.clip((.93 - rr) / .05, 0, 1) * np.clip((np.cos(np.arctan2(v, u) - math.atan2(at[1], at[0])) - .55) / .06, 0, 1) * k)[:, None].astype(np.float32); L.img[j, i] = L.img[j, i] * (1 - a) + LIN[reg] * a
SKIN4 = N.HR.copy(), N.HRN; SKIN4[0][0][SKIN4[0][0] == 15] = 14; SKIN4[0][1][SKIN4[0][1] == 15] = 9          # the bare hand on the wall: the lamp's own yellow stays with the lamp
def D4(t, W, H):
    t2 = two(t); st = cue('stumbles'); y, _ = D4_way(t); _, ph = D4_way(t2); hurry = sm(cue('faster'), cue('faster') + .4, t2); c = math.sin(2 * math.pi * ph); cam = Cam((-.06, 0., 1.30), (.03, 8., 1.40), 27) if t < CUT4 else Cam((.02, 0., 1.20), (.16, 8., 1.62), 27)
    q = sm(st - .03, st + .22, t2); pose = gait.STEP[int(ph * 8) % 8] if t2 < st else gait.TRIP if t2 < st + .165 else gait.CATCH; x = .06 * c * (1 - q) + (.10 if pose is gait.TRIP else .215 * q); late = sm(st + .22, st + .7, t2)
    look = (mix(26., 0., sm(cue('faster') - .15, cue('faster') + .12, t2)), 2. * hurry, 0.) if t2 < st else (6. * late, 8. * late, -3. * late); swing = (9. * math.sin(4 * math.pi * ph) + 14. * q * math.cos((t2 - st) * 9.) * (1 - .5 * late), (9. + 9. * hurry) * math.sin(2 * math.pi * ph + .7))
    kw = dict(pose=pose, at=(x, y, 0.), yaw=180. + 3. * c * (1 - q), look=look, hands=('wrap', 'bare'), breath=.5 + .5 * math.sin(t2 * 9.), amb=.05, ramps=RAMPSW, open=mix(.95, 1.25, hurry), gaze=(.55 * (1 - hurry), -.1), eyes=1.3, eyelight=1., eyehard=.8, seal=1, darn=True); lp = lamp_at(cam, tilt=swing, **kw)
    g = stance(at=(x, y, 0.), yaw=180., **{**walk(ph, stride=1.3, hr=(.34, .26, 1.05), hl=(-.24, .02, .90), lean=10., k=1 - q), 'footr': (.09, 0.), 'rise_r': 0.}); S = fold4()      # what throws the shadows. Its right leg does not swing: the lamp hangs beside it, and each time it came forward the right wall went dark for one drawing
    arr = S.arrays(); L = [I.lamp(lp, 1.45, 1.35, only=2, fall=1.8, near=.12)]
    img, Z = I.press(arr, cam, W, H, lights=L, men=[g], amb=.05, ghost=True, far=2.4); I.edges(img, Z, cam, S, arr, L, k=.9)
    lt = [light(1, lp, 1.7, 15, .85), light(0, (-.94, .26, .22), .95, 15), light(0, (.62, -.50, -.60), .30 * q, -1)]; M = cast.person(cam, W, H, lights=lt, **{**kw, 'hands': ('wrap', None if pose is gait.CATCH else 'bare')}); glint_on(M)
    if pose is gait.CATCH:                                                              # they lean on the wall and the elbow would be inside it: nothing of the wall is ever in front of them. The hand is one whose wrist goes back into the sleeve
        w = M.joint('handl'); A = N.hand(cam, W, H, HN.pose(at=w, f=M.R.T @ np.array(pose['handl']['f']), n=M.R.T @ np.array(pose['handl']['n']), shape=HN.FLAT, right=False, fore=M.joint('elbowl') - w, forelen=.21), [light(1, lp, .55, 15, .85), light(0, (-.94, .26, .22), .60, 15), lt[2]], amb=.05, ramps=SKIN4); Z[(M.M >= 0) | (A.M >= 0)] = 1e9
    over(img, Z, M)
    if pose is gait.CATCH: over(img, Z, A)
    over(img, Z, N.lampbody(cam, W, H, lp, tilt=swing, spin=24.)); return burin.down(img, 2)
# ------------------------------------------------------------------ D5: the scratching is a wall under their hand; they look back, and there is nothing; they look ahead, and they know this passage
from ruled import ruled, passage, corners
def people_on(palm, out, up, yaw, look, base, mask):
    """this body with its mask at `mask` when it looks `look`, and its left palm flat at `palm` on something that faces `out` -> pose for the clothes, where the feet go, how the hand lies (as in the first film's window)"""
    a = math.radians(yaw) + math.pi; c, s = math.cos(a), math.sin(a); R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.]]); P = cast.bones(**{**cast.EASY, **base}); l = base['look']; piv = P[cast.C7:cast.C7 + 3] + np.array([0, 0, .05]); A0 = P[cast.HM:cast.HM + 9].reshape(3, 3); A1 = cast._axes(l[0] + look[0], l[1] + look[1], l[2] + look[2]); q = P[cast.HED:cast.HED + 3] - piv; hd = piv + (A1.T @ A0 @ q) * .55 + q * .45
    at = np.asarray(mask, float) - R.T @ (hd + cast.SK * (A1[1] * .72 - A1[2] * .16)); k = HN.on_wall(palm, out, up, right=False); r3 = lambda v: tuple(round(float(x), 3) for x in v)
    return {**base, 'wl': r3(R @ (k['at'] - at)), 'handl': dict(f=r3(R @ k['f']), n=r3(R @ k['n']), curl=(.02, .03, .02), step=0.)}, at, k
MASK5 = np.array([0., 0., 1.70]); FAR5, WIDE5, FACE5, PALM5 = 2.0, .66, (.335, .47), (.695, .50); WALL5 = -.20
EYE5 = MASK5 + np.array([(FACE5[0] - .5) * WIDE5, FAR5, (FACE5[1] - .5) * WIDE5 * 9 / 16]); CAM5 = Cam(EYE5, EYE5 + np.array([0, -1., 0]), 36 * FAR5 / WIDE5)
def frame5(x, y, depth): k = WIDE5 / FAR5 * (EYE5[1] - depth); return np.array([EYE5[0] - (x - .5) * k, depth, EYE5[2] - (y - .5) * k * 9 / 16])
YAW5, LOOK5 = 40., (12, -8, 0); BASE5 = {**cast.POSES['STAND'], 'pc': (0, -.03, .966), 'pel': (0, -6, 0), 'che': (8, 15, 3), 'neck': (0, 26, -2), 'look': (0, -2, -2), 'polel': (.30, -.45, -1.), 'shl': (0, -.02, .015)}
P5W = frame5(*PALM5, WALL5); POSE_D5, BODY5, KW5 = people_on(P5W, (0, 1., 0), (-.03, 0, 1), YAW5, LOOK5, BASE5, MASK5)
REGS5 = np.array([[.05, 1], [.16, 8], [.40, 9], [.80, 14], [1.10, 15]])
def wall5(W, H, T, m):
    """the wall: P8's picture where m is 0, the lamp's light on the same lines where it is 1. T: that light"""
    h, w = H * 2, W * 2; x = np.arange(w, dtype=np.float32) + .5 - w / 2; y = (np.arange(h, dtype=np.float32) + .5 - h / 2)[:, None]; g = clock.SCORE['gap'] * h; f = (y - clock.SCORE['slope'] * x) / g; d = np.abs(f - np.round(f)) * 2; wide = .42 * (1 - m) + np.interp(T, (0, .05, .2, .5, 1., 1.6), (.10, .22, .34, .52, .74, .97)).astype(np.float32) * m
    a = np.clip((wide - d) * g / 2 + .5, 0, 1)[..., None]; reg = np.where(m > .5, 0, 9)
    for v, r in REGS5: reg = np.where((m > .5) & (T >= v), int(r), reg)
    lo = np.where((m > .5) & (T > .55), 1, 0); return (LIN[lo] * (1 - a) + LIN[reg] * a).astype(np.float32)
def D5_close(t, W, H):
    t2 = two(t); c, b = cue('comes_to'), cue('looks_back'); w, h = W * 2, H * 2; take = sm(c + .75, c + 1.10, t2); turn = sm(b + .08, b + .50, t2); go = sm(b + .25, b + .85, t)
    g = keys(t2, (0., (.30, .30)), (c - .02, (.30, .30)), (c + .10, (.75, -.18)), (c + .60, (.75, -.18)), (c + 1.0, (.60, -.45)), (b - .06, (.55, -.40)), (b + .06, (-.80, .02)), (b + .55, (-.62, .05)), (9., (-.62, .05))); o = keys(t2, (0., (1.22, -.03)), (c - .1, (1.15, -.02)), (c + .28, (.95, .0)), (b - .05, (.90, .0)), (b + .15, (1.25, -.03)), (9., (1.25, -.03)))
    br = keys(t2, (0., (.70, .03)), (c, (.6, .02)), (c + .3, (.35, .0)), (b, (.4, .01)), (b + .2, (.8, .05)), (9., (.8, .05))); hd = keys(t2, (0., (0, -4, -4)), (c, (0, -4, -4)), (c + .22, (8, 0, 0)), (c + 1.1, (4, -6, 0)), (b, (4, -4, 0)), (b + .50, (-52, 6, 3)), (9., (-54, 6, 3)))
    bl = blink(t2, c - .02, .05, .08, .14); lp = MASK5 + np.array([-.06 + .24 * turn, .34, -.40 - .10 * go]); pw = 1. - .85 * go; off = np.array([-.02, .10, -.36]) * take ** 1.2 + np.array([0, .02, 0]) * sm(c + .70, c + .85, t2)
    a = math.radians(YAW5) + math.pi; cs, sn = math.cos(a), math.sin(a); offl = (cs * off[0] + sn * off[1], -sn * off[0] + cs * off[1], off[2]); lt = [light(1, lp, 1.9 * pw, 15, .55), light(0, (-.55, .75, .45), .16, -1)]
    L = cast.person(CAM5, W, H, pose=POSE_D5, at=BODY5, yaw=YAW5, look=(LOOK5[0] + hd[0], LOOK5[1] + hd[1], hd[2]), open=o[0] * bl, lower=o[1], gaze=g, brow=br[0], lift=br[1], eyehard=1., eyelight=1.1, eyes=1.4, seal=1, darn=False, glint=.020, breath=.5 + .5 * math.sin(t2 * 5.), lights=lt, amb=.10, hands=('wrap', None), arml=offl, ramps=RAMPSW)
    k = {**KW5, 'at': np.array(KW5['at']) + off, 'shape': HN.blend(HN.FLAT, HN.RELAXED, sm(c + .70, c + 1.0, t2))}; hp = HN.pose(**k, fore=L.joint('elbowl') - L.joint('handl'), forelen=.09); A = N.hand(CAM5, W, H, hp, lt[:1])
    # the wall: a plane that faces us
    D = burin.rays(CAM5, w, h); Zw = ((WALL5 - CAM5.eye[1]) / D[..., 1]).astype(np.float32); X = CAM5.eye + D * Zw[..., None]; q = lp - X; r = np.linalg.norm(q, axis=-1); T = (1.75 * pw * q[..., 1] / r / (1 + (r / .42) ** 2)).astype(np.float32); near = np.minimum(L.Z, A.Z) < Zw
    if take < .999: T = T * (.10 + .90 * N.shade_on(CAM5, Zw, ~near, lp, hp))
    pc = I.project(CAM5, P5W, w, h); jj, ii = np.mgrid[0:h, 0:w].astype(np.float32); rr = np.hypot(ii - pc[0], jj - pc[1]) / h; m = np.clip((sm(.08, 1.05, t) * 1.9 - rr) / .22 + .5 * 0, 0, 1).astype(np.float32); img = wall5(W, H, T, m)
    P = np.zeros_like(img); Z = np.full((h, w), 1e9, np.float32); over(P, Z, L); over(P, Z, A); on = (Z < Zw) * 1.; al = (on * m)[..., None].astype(np.float32); img = np.where(on[..., None] > 0, np.where((m[..., None] > .5), P, LIN[0]), img).astype(np.float32);      # black against the lines until the light has grown as far as they are: a hand is never cut
    return img * (1 - sm(b + .55, b + .95, t))
def lamp_at(cam, tilt=(0., 0.), drop=(.0, .03, -.03), **kw):
    """where the glass of the lamp in their right hand is, for cast.person(cam, W, H, **kw)"""
    P = cast.person(cam, 32, 18, **kw); return P.joint('handr') + np.array(drop) - N.ring_top((0, 0, 0), tilt)
@functools.lru_cache(2)
def pass5(a=-3, b=None, worn=True):
    """clock.PASSAGE, but folded: every frame is a crease that stands in, and between two of them the sheet goes out again. Its lines run the way the passage goes"""
    p = clock.PASSAGE; sl = math.tan(math.radians(p['slope'])); b = p['n'] + 4 if b is None else b; S = I.Sheet(rule=.030); out = .36; way = (0., 1., sl); F = lambda k: corners(p['step'] * k, sl * p['step'] * k)
    def M(k): y = p['step'] * (k + .5); z = sl * y; q = corners(y, z); d = np.array([out, 0, 0]); s = (p['floor'] - p['top']) / p['high']; q[0] -= d; q[3] += d; q[1] = q[0] + [s * (p['high'] + out), 0, p['high'] + out]; q[2] = q[3] + [-s * (p['high'] + out), 0, p['high'] + out]; return q
    ya, yb = p['step'] * a, p['step'] * b; X = p['floor'] + out; S.leaf('floor', [(-X, ya, sl * ya), (X, ya, sl * ya), (X, yb, sl * yb), (-X, yb, sl * yb)], ruled=way, mat=I.FLOOR, edge=0.)
    for k in range(a, b):
        A, B, C = F(k), M(k), F(k + 1)
        for n, (P, Q) in enumerate(((A, B), (B, C))):
            S.leaf(f'l{k}{n}', [P[0], Q[0], Q[1], P[1]], ruled=way); S.leaf(f't{k}{n}', [P[1], Q[1], Q[2], P[2]], ruled=way); S.leaf(f'r{k}{n}', [P[3], Q[3], Q[2], P[2]], ruled=way)
    if worn:
        for k in (1, 2): S.marks(f'r{k}1', f'r{k + 1}0', row=2 + k, k=3.4, u0=4.2 + k, deep=.0075)
    return S
def D5_ahead(t, W, H):
    hw = cue('hallway'); cam, _ = passage(); S = pass5(); arr = S.arrays(); u = sm(hw - .45, hw + .75, t); u2 = sm(hw - .45, hw + .75, two(t)); f = sm(hw - .45, hw - .1, t); dim = light(0, (.3, .9, .2), .10 * f, -1); kw = dict(pose='HOLD', at=(-.72, 1.72, -.24), yaw=mix(70., 8., u2), armr=(-.12 * u2, -.10 * u2, .06 * u2), amb=.05, ramps=RAMPSW)
    lp = lamp_at(cam, **kw); L = [I.lamp(lp, 1.10 * f, 2.9, only=2, fall=3., near=.05)]
    img, Z = I.press(arr, cam, W, H, lights=L, amb=.0); I.edges(img, Z, cam, S, arr, L, k=1.1)
    over(img, Z, cast.person(cam, W, H, lights=[light(1, lp, 1.5 * f, 15, .7), light(0, (.92, .22, .10), .36 * f * u, -1), dim], **kw)); over(img, Z, N.lampbody(cam, W, H, lp)); return img * sm(hw - .6, hw - .2, t)
def D5(t, W, H): return burin.down(D5_close(t, W, H) if t < cue('looks_back') + .95 else D5_ahead(t, W, H), 2)
# ------------------------------------------------------------------ D6: the passage ends, and there is no wall any more. They hold the lamp up, and far in there a line of light runs along something, and it bends
def D7_first(t=.9):
    """the camera of D7 (saga/dock/sickle/film.py) when the first stone there takes the light: the line that is drawn here is, to the pixel, the inner edge of the ship as it is seen a moment after the cut"""
    q = sm(-.6, 7.6, t); m = lambda a, b: tuple(mix(x, y, q) for x, y in zip(a, b)); return Cam(m((-12.5, -63., 2.6), (0., -106., 2.2)), m((3., 0., 15.), (-1., 0., 25.)), 28.)
@functools.lru_cache(4)
def line6(w, h, n=300):
    """the ship's inner edge, from the hood to the broken tip, in pixels of a picture w wide"""
    import sickle; c = D7_first(); E = sickle.edge(n * 4); P = np.array([I.project(c, e, w, h)[:2] for e in E]); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; v = np.linspace(0, d[-1], n); return np.c_[np.interp(v, d, P[:, 0]), np.interp(v, d, P[:, 1])]
def seg(img, p0, p1, wd, reg):
    """a short straight stroke, wd pixels wide, in one register, over whatever is darker"""
    h, w = img.shape[:2]; x0, x1 = max(int(min(p0[0], p1[0]) - wd - 2), 0), min(int(max(p0[0], p1[0]) + wd + 3), w); y0, y1 = max(int(min(p0[1], p1[1]) - wd - 2), 0), min(int(max(p0[1], p1[1]) + wd + 3), h)
    if x1 <= x0 or y1 <= y0: return
    jj, ii = np.mgrid[y0:y1, x0:x1]; d = p1 - p0; l = d @ d + 1e-9; g = np.clip(((ii + .5 - p0[0]) * d[0] + (jj + .5 - p0[1]) * d[1]) / l, 0, 1); r = np.hypot(ii + .5 - p0[0] - g * d[0], jj + .5 - p0[1] - g * d[1]); al = np.clip(wd / 2 - r + .5, 0, 1)[..., None]; img[y0:y1, x0:x1] = np.maximum(img[y0:y1, x0:x1], al * LIN[reg])
def run_line(img, t, W, H):
    """the light on it: a line drawn by a brighter point that goes along it; behind the point the ribs of the thing are seen for a moment, as short strokes that stand on the line"""
    a, b = cue('arc_runs'), cue('arc_done'); u = np.clip((t - a) / (b - a), 0, 1); s = u * u * (3 - 2 * u) * .45 + u * .55; h, w = img.shape[:2]; P = line6(w, h); n = len(P); e = s * (n - 1); q = h / 1080
    if t < a: return
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; N_ = np.c_[-T[:, 1], T[:, 0]]                                  # to the outside of the bend: where its body is
    for k in range(int(e) + 1):
        if k >= n - 1: break
        f = min(e - k, 1.); p0, p1 = P[k], P[k] + (P[k + 1] - P[k]) * f; back = (e - k) / n; hot = math.exp(-back / .10)
        if k % 2 == 0:
            l = (5. + 26. * hot) * (.75 + .25 * math.sin(k * 2.4)) * q; seg(img, p0 + N_[k] * 4 * q, p0 + N_[k] * (4 * q + l), (1.3 + 1.0 * hot) * q, 9 if hot > .62 else 8 if hot > .30 else 1)
        seg(img, p0, p1, (2.4 + 3.4 * math.exp(-back / .02)) * q, 15 if back < .015 else 10)
CAM6 = lambda t: Cam((.06, mix(-1.15, .02, sm(-.6, 1.9, t)), 1.50), (.10, 2.2, mix(1.40, 1.50, sm(-.6, 1.9, t))), 30)
def D6(t, W, H):
    t2 = two(t); lu, ad = cue('lamp_up'), cue('arc_done'); up = sm(lu - .05, lu + .75, t) - .24 * sm(ad + .30, ad + .90, t); S = pass5(-3, 1, False); arr = S.arrays(); cam = CAM6(t)
    kw = dict(pose='HOLD', at=(-.60, 1.62, -.23), yaw=2. - 10. * up, look=(-8. * up, 10. * up, 0), armr=(-.12 - .17 * up, -.10 - .12 * up, .02 + .42 * up), amb=.05, ramps=RAMPSW, breath=.5 + .5 * math.sin(t2 * 2.2)); lp = lamp_at(cam, **kw)
    L = [I.lamp(lp, .86, 2.3, only=2, fall=3., near=.05)]; img, Z = I.press(arr, cam, W, H, lights=L, amb=.0); I.edges(img, Z, cam, S, arr, L, k=1.1); run_line(img, t, W, H)
    lt = [light(1, lp, 1.6, 15, .7), light(0, (.95, .30, .05), .56, -1)]
    if up > 0:                                                                          # the lamp goes where it went; the arm is a hung one, and the hand holds the bow
        k = lift.hold(N.ring_top(lp), up); kw.update(pose=lift.pose(up, lift.body(k['at'], kw['at'], kw['yaw'])), armr=(0, 0, 0), hands=(None, 'wrap'))
    M = cast.person(cam, W, H, lights=lt, **kw); over(img, Z, M)
    if up > .05: over(img, Z, N.hand(cam, W, H, HN.pose(**k, wrap=1., fore=M.joint('elbowr') - k['at'], forelen=.12), lt, amb=.05))
    e = sm(.02, .34, up); over(img, Z, N.lampbody(cam, W, H, lp, spin=24., lights=[light(0, (.95, .30, .05), .80 * e, -1), light(0, (-.90, -.25, .30), .34 * e, -1)], bow=.92 * e)); return burin.down(img, 2)      # an edge of light on cap and bow, when they leave the shadow of the coat
# ------------------------------------------------------------------ S0, D0: the wreck from outside, and whoever is on it (outside.py; it is loaded only when they are drawn: it brings the ship and the tunnel with it)
def S0(t, W, H): import outside; return outside.S0(t, W, H)
def D0(t, W, H): import outside; return outside.D0(t, W, H)
# ------------------------------------------------------------------ S2: before them: the mouth of the tunnel, far from any dock (mouth.py)
def S2(t, W, H): import mouth; return mouth.S2(t, W, H)
# ------------------------------------------------------------------ S1: the lost box, and a line of cyan that goes over it (tank.py)
def S1(t, W, H): import tank; return tank.S1(t, W, H)
