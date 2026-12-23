"""The derelict, and the press that prints it. Metres; x right, y away, z up.

It is one sheet, really folded: it starts flat, and everything beyond a crease is turned about that crease, again and again (Soup.fold), so its leaves meet exactly and a ruled line that reaches a crease goes on from it. There is no curve in it anywhere, so nothing in it is marched to: every surface is a
flat polygon and a ray meets it exactly, whether it is a hand away or twenty kilometres. The sheet is THICK metres thick and hollow: two skins and three thinner sheets inside, and
nothing between them. The whole sheet was ruled in one direction before it was folded, so each leaf now has its own; the finest ruling is RULE metres apart, so close to it the lines stand far apart on the page.

    folded(...) -> Soup            the sheet, folded. SITE = (0, 0, 0) is where they step off: on the leaf that lies level (z = 0), at its front edge (y = 0), CORNER metres left of the corner where the sheet turns under.
                                   Under that leaf is the split: it opens to the left (-x), GAP(x) metres high at the front edge
    lit_by(soup, ...) -> Model     tones, one straight gradation to a leaf
    corner(...) -> Model           the same place with only the level leaf and the one under it; fan(model, thick, D) adds the great leaves whose creases all run down to it (D7, and film.derelict(D, W) for the whole thing from any distance)
    way(at, axis, ...)             the tunnel's broken rings, for press(rg=)
    lantern(at), blade(at, across, ..., mouth=), lamp, sun        rows for press(lights=)
    ray, thread, point             drawn on top (press(after=)): one line of light, a blade of light seen from the side, a lamp a long way off with its rings
    press(model, cam, W, H, ...)   one engraved frame, with the tug and the small figure in it if you give them (`thing`)
    PALE = [0, 1, 8, 9, 10]        its registers; the lamp adds F as the last step"""
import sys, os, math, pathlib
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[2]
for q_ in (HERE, HERE.parent / 'common', ROOT / 'saga', HERE.parent / 'yard'):
    if str(q_) not in sys.path: sys.path.append(str(q_))
import numpy as np, cv2
from numba import njit, prange
import burin
from burin import LIN, Cam, ln, clamp
from props import mini, stance, MINI_RAMPS
import tugx as TUG
from tugx import tugx, beam as TUG_beam, phase as TUG_phase
# ------------------------------------------------------------------ registers
MINI, TUGM, BREAK, PLANE, RIM, HOLE, INSIDE, RING = 0, 14, 33, 40, 41, 42, 43, 44           # the small figure's 14 materials, then the tug's 19, then the sheet's
PALE = [0, 1, 8, 9, 10]
R = np.zeros((48, 8), np.int64); NR = np.full(48, 2, np.int64); OWN = np.zeros(48, np.int64)
for k_, v_ in {**{MINI + a: b for a, b in MINI_RAMPS.items()}, **{TUGM + a: b for a, b in TUG.RAMP.items() if a < 19}, BREAK: [0, 1, 13, 14], PLANE: PALE, RIM: PALE, HOLE: [0, 0], INSIDE: [0, 1, 8, 9], RING: [0, 1, 2]}.items(): R[k_, :len(v_)] = v_; NR[k_] = len(v_)
SHINES = [13] + [TUGM + q for q in TUG.OWN if q < 19]; OWN[SHINES] = 1
# ------------------------------------------------------------------ the sheet, flat: x along its front edge, y back from it, z = 0 its upper face (A), z = -THICK its under face (B)
THICK = 3.2; RULE = .025; CORNER = 44.
SHEETS = ((0., .22), (.92, .98), (1.62, 1.68), (2.32, 2.38), (2.98, 3.2))          # how deep each sheet lies under face A
def GAP(x, open_=16.): t = math.tan(math.radians(open_)); return (CORNER - THICK / math.tan(math.radians(open_ / 2)) - x) * t          # height of the split under the front edge
def unit(v): v = np.array(v, float); return v / np.linalg.norm(v)
class Soup:
    """flat polygons that remember the leaf they belong to: N, s0 (face A of that leaf is N.x = s0), and their ruling, a linear function of place: line number = w.x + c"""
    def __init__(s): s.P = []
    def add(s, pts, kind, w, c, side='', N=(0, 0, 1), s0=0., mask=0, slots=(), sheet=0): s.P.append(dict(p=np.array(pts, float), kind=kind, w=np.array(w, float), c=c, N=np.array(N, float), s0=s0, mask=mask, side=side, slots=[tuple(np.array(q, float) for q in S) for S in slots], sheet=sheet))
    def fold(s, at, along, angle, only=None, packet=True):
        """turn everything beyond a crease about it. at: a point of the crease; along: its direction. What moves is on the right of `along`, seen from above face A of the leaf the crease is on (N); angle: degrees, + up toward A, - down.
        only: a mask test. Every layer of every leaf the crease plane meets is folded. packet: they go together, those underneath round the outside, as a folded letter does (False: each about its own middle, which turns a fold inside out)"""
        p0, c, N = np.array(at[0], float), unit(along), np.array(at[1], float); e = np.cross(c, N); w = math.radians(angle); e2 = e * math.cos(w) + N * math.sin(w); n = unit(e - e2); d0 = n @ p0; out = []; bit = 1 << s.folds; s.folds += 1; sN = N @ p0
        for q in s.P:
            if only is not None and not only(q): out.append(q); continue
            M, S0 = (N, sN) if packet else (q['N'], q['s0']); a = M @ n; a = a if abs(a) > .02 else math.copysign(.02, a); g = n - M / a; h = -d0 + S0 / a; f = q['p'] @ g + h                                    # f > 0: beyond the crease (the plane that halves the fold)
            for sg in (-1, 1):
                P = []; F = f * sg; V = q['p']
                for i in range(len(V)):
                    j = (i + 1) % len(V)
                    if F[i] >= 0: P.append(V[i])
                    if (F[i] > 0) != (F[j] > 0) and abs(F[i] - F[j]) > 1e-12: P.append(V[i] + (V[j] - V[i]) * F[i] / (F[i] - F[j]))
                if len(P) < 3: continue
                P = np.array(P); ar = np.linalg.norm(sum(np.cross(P[k] - P[0], P[k + 1] - P[0]) for k in range(1, len(P) - 1)))
                if ar < 1e-4: continue
                r = dict(q); r['p'] = P
                if sg > 0:                                                             # x -> x - 2 f(x) n, which is a turn about the crease
                    T = np.eye(3) - 2 * np.outer(n, g); v = -2 * h * n; Ti = np.linalg.inv(T); mv = lambda x: T @ x + v; r['p'] = np.array([mv(x) for x in P]); r['w'] = q['w'] @ Ti; r['c'] = q['c'] - r['w'] @ v
                    N2 = unit(T @ np.cross(*_basis(q['N']))) if False else unit(np.cross(T @ _basis(q['N'])[0], T @ _basis(q['N'])[1])); x0 = q['N'] * q['s0']; r['N'] = N2; r['s0'] = N2 @ mv(x0); r['mask'] = q['mask'] | bit
                    r['slots'] = [(mv(S[0]), T @ S[1], T @ S[2], S[3]) for S in q['slots']]
                out.append(r)
        s.P = out
    folds = 0
    def cut(s, n, d, only=None):
        """throw away what lies where n.x > d"""
        n = np.array(n, float); out = []
        for q in s.P:
            if only is not None and not only(q): out.append(q); continue
            V_ = q['p']; F = d - V_ @ n; P = []
            for i in range(len(V_)):
                j = (i + 1) % len(V_)
                if F[i] >= 0: P.append(V_[i])
                if (F[i] > 0) != (F[j] > 0) and abs(F[i] - F[j]) > 1e-12: P.append(V_[i] + (V_[j] - V_[i]) * F[i] / (F[i] - F[j]))
            if len(P) >= 3: out.append({**q, 'p': np.array(P)})
        s.P = out
def _basis(n): a = unit(np.cross(n, [0., 1., 0.] if abs(n[1]) < .9 else [1., 0., 0.])); return a, np.cross(n, a)
def flat(x0=-9000., x1=8000., y1=12000., ruling=24., hole=(-150., 170.), deep=60., rows=(), thick=THICK, line=0.):
    """the sheet before it was folded. ruling: degrees from the front edge. hole: where its front edge has been torn open. line: metres; no sheet's edge is drawn thinner (so far off they close up into one)"""
    THICK = thick; near = thick <= 3.21; hole = hole if near else (0., 0.); a = math.radians(ruling); w = np.array([-math.sin(a), math.cos(a), 0.]) / RULE; s = Soup(); s.folds = 0; q = lambda x, y, o: (x, y, -o)
    for o, sd in ((0., 'A'), (THICK, 'B')): s.add([q(x0, 0, o), q(x1, 0, o), q(x1, y1, o), q(x0, y1, o)], 'face', w, 0., sd, slots=rows)
    rim = lambda x, X, o, O, k=0, y=0., Y=0.: s.add([q(x, y, o), q(X, Y, o), q(X, Y, O), q(x, y, O)], 'rim', (0, 0, 1 / RULE), 0., 'R', sheet=k)
    rim(x0, hole[0], 0, THICK); rim(hole[1], x1, 0, THICK)
    for x in (x0, x1): s.add([q(x, 0, 0), q(x, y1, 0), q(x, y1, THICK), q(x, 0, THICK)], 'rim', (0, 0, 1 / RULE), 0., 'R')
    s.add([q(x0, y1, 0), q(x1, y1, 0), q(x1, y1, THICK), q(x0, y1, THICK)], 'rim', (0, 0, 1 / RULE), 0., 'R')
    if not near: return s                                                                  # from far off its hollowness is not seen, and its edge is drawn as a line
    xs = [hole[0], -46., -13., 12., 40., 74., hole[1]]; Y = {1: [.4, 2.4, .7, 1.2, 2.2, .3, .5], 2: [2.2, .5, 1.6, .6, .9, 2.0, 2.6], 3: [.8, 1.9, 2.5, 1.9, .4, 1.1, .9]}
    for k, (o1, o2) in enumerate(SHEETS):
        g = max(line - (o2 - o1), 0.); o1, o2 = (o1, o2 + g) if k == 0 else (o1 - g, o2) if k == 4 else (o1 - g / 2, o2 + g / 2)
        for i in range(len(xs) - 1):
            a, b = xs[i], xs[i + 1]; ya, yb = (Y[k][i], Y[k][i + 1]) if k in Y else (0., 0.); rim(a, b, o1, o2, k, ya, yb)
            for o in ((o1, o2) if k in Y else ((o2,) if k == 0 else (o1,))): s.add([q(a, ya, o), q(b, yb, o), q(b, deep, o), q(a, deep, o)], 'inside', w, 0., 'I', sheet=k)
    return s
class Model:
    def __init__(s): s.po, s.ve, s.sl = [], [], []
    def poly(s, pts, mat, w, c, tone=(.5, .5), g=None, tone2=(1., 1.), g2=None, tag=0, slots=(), tone3=(1., 1.), g3=None):
        """a flat polygon. Its lines are the whole values of w.x + c. tone runs from tone[0] at point g[0] to tone[1] at g[1]; tone2 and tone3 multiply it the same way"""
        P = np.array(pts, float); n = unit(sum(np.cross(P[k] - P[0], P[k + 1] - P[0]) for k in range(1, len(P) - 1))); w = np.array(w, float); w = w - n * (w @ n); k = np.linalg.norm(w); V = w / k; U = np.cross(V, n); o = P.mean(0)
        q = np.stack([(P - o) @ U, (P - o) @ V], 1); m = (q.min(0) + q.max(0)) / 2; r = np.zeros(48); r[0:3] = o; r[3:6] = n; r[6:9] = U; r[9:12] = V; r[12] = len(P); r[13] = mat; r[14:16] = m; r[16] = (np.linalg.norm(q - m, axis=1).max() * 1.0001) ** 2; r[17] = k; r[18] = w @ o + c
        for k, (t, h) in enumerate(((tone, g), (tone2, g2), (tone3, g3))):
            j = (20, 26, 36)[k]; r[j + 4:j + 6] = t if h is not None else (t[0], t[0])
            if h is not None: a, b = np.array(h[0], float), np.array(h[1], float); d = b - a; d /= d @ d; r[j:j + 3] = d; r[j + 3] = -d @ a
        r[32] = len(s.sl); r[34] = tag
        for S in slots: a, b = S[1], S[2]; st, count, wide, tall, deep = S[3][:5]; f = lambda v: (v @ U, v @ V); s.sl.append([*f(S[0] - o), *f(unit(a)), st, count, wide, tall, deep, *f(unit(b)), *(S[3][5:] if len(S[3]) > 5 else (0., 0.))]); r[33] += 1      # the last two: how far the row begins from the place we go back from, and how much of its distance from there a slot is smeared over
        v = np.zeros((10, 2)); v[:len(q)] = q; s.po.append(r); s.ve.append(v); return len(s.po) - 1
    def arrays(s): return np.array(s.po), np.array(s.ve), np.array(s.sl if s.sl else [[0.] * 13])
def leaves(soup):
    """N, s0 of every leaf by mask, and how many"""
    L = {}
    for q in soup.P:
        if q['kind'] == 'face' and q['side'] == 'A' and q['mask'] not in L: L[q['mask']] = (q['N'], q['s0'])
    return L
def on(soup, mask, x, y):
    """where the point (x, y) of the flat sheet went, if leaf `mask` is where it lies: solved from the polygon's own ruling-free copy"""
    raise NotImplementedError
def lit_by(soup, l=(-.45, -.62, .35), low=.02, high=1.05, power=1.2, rim=.9, table=None, rise=None, fall=None, corner=None):
    """soup -> Model. How pale a leaf is depends on how it is turned (l: toward a light nobody sees); then the light comes up out of the dark and goes away into it again, in straight bands that bend only at a crease:
    rise, fall = (direction, from, to, value): the tone is multiplied by a number that goes from `value` to 1 (rise) or 1 to `value` (fall) between two heights along a direction.
    table[(mask, side)] = (tone, tone at the other end, from, to) replaces all that for one face of one leaf; side: 'A' or 'B'. corner: (tone left, from point, to point): everything is multiplied by a number that goes from that to 1"""
    m = Model(); l = unit(l); T = table or {}
    def band(q, B, up):
        if B is None: return (1., 1.), None
        d = unit(B[0]); o = d * B[1]; e = d * B[2]; return ((B[3], 1.) if up else (1., B[3])), (o, e)
    for q in soup.P:
        k = q['kind']; n = q['N'] if q['side'] == 'A' else -q['N']; t = low + (high - low) * max(0., n @ l) ** power; key = (q['mask'], q['side']); v2, g2 = (1., 1.), None
        if k == 'face' and key in T: a, b, g0, g1 = T[key]; tone, g = (a, b), (g0, g1)
        elif k == 'face': v, g = band(q, rise, True); tone = (t * v[0], t * v[1]); v2, g2 = band(q, fall, False)
        elif k == 'rim': v, g = band(q, rise, True) if not isinstance(rim, float) else ((1., 1.), None); r = rim if isinstance(rim, float) else rim[0]; tone = (r * v[0], r * v[1]); v2, g2 = band(q, fall, False) if not isinstance(rim, float) else ((1., 1.), None)
        else: tone, g = (.16, .16), None
        m.poly(q['p'], {'face': PLANE, 'rim': RIM, 'inside': INSIDE}[k], q['w'], q['c'], tone=tone, g=g, tone2=v2, g2=g2, tag=q['mask'], slots=q['slots'], **(dict(tone3=(corner[0], 1.), g3=corner[1:]) if corner else {}))
    return m
def folded(c1=(CORNER, 8., 164.), c2=(700., 4., 84.), more=((-600., 2200., 150., -60.),), ruling=24., rows=(), size=(-9000., 8000., 12000.), thick=THICK):
    """THE FOLDS. c1: where along the front edge the first crease starts, which way it runs (degrees from straight back, + to the right), how far that end is folded under. c2: how far back the second crease is, its slant, how far everything beyond it is folded up.
    more: creases on what stands up: (sideways metres, metres up it, slant in degrees from level, angle: + toward us - away, which leaf). SITE never moves: whatever is on its side of a crease stays"""
    s = flat(*size, ruling=ruling, rows=rows, thick=thick); a = math.radians(c1[1]); s.fold(((c1[0], 0, 0), (0, 0, 1)), (math.sin(a), math.cos(a), 0), -c1[2])
    if c2: a = math.radians(c2[1]); s.fold(((0, c2[0], 0), (0, 0, 1)), (-math.cos(a), -math.sin(a), 0), c2[2])
    for c in more:
        N, s0 = leaves(s)[c[4] if len(c) > 4 else 2]; up = np.array([0, 0, 1.]); up = unit(up - N * (up @ N)); right = np.array([1., 0, 0]); right = unit(right - N * (right @ N) - up * (right @ up)); sg = 1 if N[1] < 0 else -1
        p = N * s0; p = p - up * (p @ up) - right * (p @ right) + right * c[0] + up * (np.array([0., c2[0], 0.]) @ up + c[1]); a = math.radians(c[2]); al = right * math.cos(a) + up * math.sin(a); al = al if -p @ np.cross(al, N) < 0 else -al; s.fold((p, N), al, c[3] * sg)
    return s
# ------------------------------------------------------------------ the great leaves: a fan of creases that all run down to one corner, given as they look from the last frame of D7
V = np.array([CORNER, 0., 0.]); LAMP_END, YPR, PXY, FAR = np.array([.2, .7, 1.0]), (0., -12., -3.), (.667, .72), 5200.
FLOOR_CREASE = 28.                                                                      # degrees from the front edge at which the level leaf ends and the first standing one begins
O = V + 47. * np.array([-math.cos(math.radians(FLOOR_CREASE)), math.sin(math.radians(FLOOR_CREASE)), 0.])      # where all the creases would meet if they went on: on that first crease, just behind the place where they stand
# one row to a crease, from the first above the level leaf round to the free edge at the right: angle on the page (degrees, from the right, anticlockwise), how much it goes away from us (+) or comes (-) for each metre across, metres from O at which it begins
FAN = [(None, None, 33.), (166., .55, 62.), (153., -.75, 74.), (133., .10, 128.), (125., -.50, 150.), (110., .40, 236.), (98., -.35, 300.)]
# one row to a leaf: register tone near O and far from it (0 .25 .5 .75 1 are 0 1 8 9 A), which way it is ruled (degrees from its lower crease), tone at its lower crease times this .. at its upper crease times this
LEAF = [(.36, .60, 66., 1., .8), (.04, .22, 118., 1., .6), (.56, .96, 6., .9, 1.), (.0, .17, 40., 1., .5), (.40, .72, 78., 1., .82), (.06, .36, 52., .7, 1.)]
SLOTROW = (2, .14, 120., 20., 800., 26)                                                 # which leaf carries the slots, how far up it from its lower crease (a share of its angle), step, width, height, how many; the first stands where the leaf is just wide enough for it
def rays():
    c = View(*YPR, 35, LAMP_END, *PXY, FAR); out = [unit(O - V)]; u0, v0, _ = project(c, O, 1280, 720)
    for phi, m, _ in FAN[1:]:
        p = math.radians(phi); t = c.r * math.cos(p) + c.u * math.sin(p); q = unit(t + m * c.f)
        for _ in range(4): u, v, d = project(c, O + q * 2500., 1280, 720); e = math.radians(phi) - math.atan2(-(v - v0), u - u0); p += (e + math.pi) % (2 * math.pi) - math.pi; t = c.r * math.cos(p) + c.u * math.sin(p); q = unit(t + m * c.f)      # so that it has that angle on that page, perspective and all
        out.append(q)
    return out
def fan(m, thick, D=FAR, long=26000., tones=None, slots=SLOTROW, gain=1., corner=1., smear=0.):
    """add the standing leaves to a Model. thick: how wide the line along a free edge is, metres; D: how far off we are (the leaves are darkest near O and come up out of the dark in proportion to that); corner: how much of their tone is left right at O; smear: how much further off, as a share, we get while the shutter is open. The ruling is set for FAR and shrinks with D: all the leaves run through O, and so its lines stand still on the page while we go back from there (ruled in metres they went by half a line a frame, over a fifth of the picture, and that crawls)"""
    R_ = rays(); start = [f[2] for f in FAN]; tones = tones or LEAF
    for i in range(len(R_) - 1):
        a, b = R_[i], R_[i + 1]; A, B = O + a * start[i], O + b * start[i + 1]; n = unit(np.cross(a, b)); t0, t1, rl, k0, k1 = tones[i]; side = np.cross(n, a); ang = math.acos(np.clip(a @ b, -1, 1)); at = lambda q: a * math.cos(q) + side * math.sin(q); w = np.cross(n, at(math.radians(rl))) / RULE * (FAR / D); mid = at(ang / 2); sl = ()
        if slots and slots[0] == i: _, up, st, wd, tl, cnt = slots; d0 = at(ang * up); r1 = tl * 1.06 / math.tan(ang * (1 - up)); sl = ((O + d0 * r1, d0, np.cross(n, d0), (st, cnt, wd, tl, .9, r1, smear)),)
        e = unit(B - A); hem = thick / max(abs(np.cross(e, a) @ n), .15), thick / max(abs(np.cross(e, b) @ n), .15); A2, B2 = A + a * hem[0], B + b * hem[1]
        m.poly([A2, O + a * long, O + b * long, B2], PLANE, w, -w @ O, tone=(t0 * gain, t1 * gain), g=(O + mid * .06 * D, O + mid * .85 * D), tone2=(k0, k1), g2=(O, O + np.cross(n, a) * D * .35), tag=100 + i, slots=sl, tone3=(corner, 1.), g3=(O + mid * .012 * D, O + mid * .10 * D))
        m.poly([A, B, B2, A2], RIM, w, 0., tone=(.8 * gain, .8 * gain), tag=200 + i, tone3=(corner, 1.), g3=(O + mid * .012 * D, O + mid * .10 * D))      # its free edge, a line
    return m
def corner(tone=.34, reach=46., rim=.75, thick=THICK, tilt=8., size=(-26000., 26000., 16000.), under=((.05, .0), (.22, .0)), table=None, line=0., dark=None):
    """the level leaf and the one under it, with the split between them: everything that is near. The level one ends at the first crease of the fan"""
    s = flat(*size, ruling=24., thick=thick, line=line); a = math.radians(tilt); s.fold(((CORNER, 0, 0), (0, 0, 1)), (math.sin(a), math.cos(a), 0), -164.); a = math.radians(FLOOR_CREASE)
    s.fold(((CORNER, 0, 0), (0, 0, 1)), (-math.cos(a), math.sin(a), 0.), 60., only=lambda q: q['mask'] == 0); s.P = [q for q in s.P if not q['mask'] & 2]; s.cut((math.sin(a), math.cos(a), 0.), CORNER * math.sin(a) + .01, only=lambda q: q['mask'] == 1)
    T_ = {(0, 'A'): (tone, 0., (0, 0, 0), (0, reach, 0)), (0, 'B'): (0., 0., (0, 0, 0), (0, 1, 0)), (1, 'A'): (*under[0], (0, 0, 0), (0, 20, 0)), (1, 'B'): (*under[1], (0, 0, 0), (0, reach * .4, 0))}; T_.update(table or {})
    return lit_by(s, table=T_, rim=rim, low=0., high=0., corner=dark)
# ------------------------------------------------------------------ separate things that stand on it or float: the small figure, the tug
MINIK, TUGK, ARMK = 0, 1, 2
def thing(kind, pos, axes=None, q=(), rad=None):
    """kind MINIK: q = stance(at=(0, 0, 0), yaw=0...), pos the ground between the feet; kind TUGK: q = tugx.state(...), and what `field` says about arms; kind ARMK: an arm by itself. axes: rows, its own x, y, z in the world"""
    v = np.zeros(80); A = np.eye(3) if axes is None else np.asarray(axes, float); q = np.array(q, float)
    if kind == MINIK: pos = np.array(pos, float) + q[:3] @ A; q[:3] = 0.                # it stands where its stance says; the ball round it goes with it
    v[0] = kind; v[1:4] = pos; v[4:13] = A.ravel(); v[13] = rad or (1.35, 13.2, 6.6)[kind]; v[14:14 + len(q)] = q
    v[78], v[79] = (0., .95) if kind == MINIK else (0., 0.); return v                # where the middle of its ball is, along x and z
DARKM, CASEM = TUGM + TUG.DARK, TUGM + TUG.CASE
@njit(fastmath=True, cache=True)
def wound(x, y, z, d, m, hot):
    """the tug after C4: its right upper engine has been torn off. What `bite` takes away, the ragged face it leaves (which glows: BREAK) and three bent pipes. From ../lamprey/torn.py (bite, torn_), so that it is the same wound"""
    c = -burin.box(x + 5.4, y + 5.15, z - 2.55, 3.1, 1.95 + .16 * math.sin(x * 5.1 + z * 3.) + .12 * math.sin(z * 7.7 - x * 2.), 1.75, .05); c = max(c, -burin.box(x + 5.4, y + 4.5, z - 3.35, 3.1, 1.2, 1.15, .02))      # and what of its skin would be left hanging on nothing
    if c > d: d = c * .8; m = BREAK if hot > 0 else DARKM
    t = min(burin.cap(x, y, z, -5.9, -2.7, 1.5, -6.5, -3.9, 1.9, .10, .08), burin.cap(x, y, z, -6.5, -3.9, 1.9, -6.3, -4.4, 1.2, .08, .06)); t = min(t, min(burin.cap(x, y, z, -5.3, -2.8, 1.9, -4.9, -3.7, 2.7, .09, .07), burin.cap(x, y, z, -4.9, -3.7, 2.7, -5.2, -4.3, 3.1, .07, .05))); t = min(t, burin.cap(x, y, z, -5.7, -2.9, 1.7, -5.6, -4.1, 1.9, .13, .05))
    return (t, CASEM) if t < d else (d, m)
SHOULDER = (.5, 3.9, -.9); UPPER, FORE = 4.58, 3.54; LIMB = (3.2, 6.4, -1.2)          # the tug's arm: where it hangs (y counted outward), the lengths of its two halves, and the middle of a loose one
@njit(fastmath=True, cache=True)
def limb(x, y, z, q, k):
    """an arm of the tug with its elbow at q[k..k+2] and its wrist at q[k+3..k+5] (the tug's axes, y counted outward), hand and all"""
    ex, ey, ez, wx, wy, wz = q[k], q[k + 1], q[k + 2], q[k + 3], q[k + 4], q[k + 5]; m = 8
    d = TUG_beam(x, y, z, .5, 3.9, -.9, ex, ey, ez, .48, .62, .12); d = min(d, TUG_beam(x, y, z, ex, ey, ez, wx, wy, wz, .36, .46, .1)); t = burin.cyl(x - ex, y - ey, z - ez, .72, .8, .12)
    if t < d: d = t; m = 2
    ux, uy, uz = wx - ex, wy - ey, wz - ez; l = ln(ux, uy, uz) + 1e-9; ux /= l; uy /= l; uz /= l; sx, sy = -uy, ux; n = math.sqrt(sx * sx + sy * sy) + 1e-9; sx /= n; sy /= n; tx, ty, tz = -sy * uz, sx * uz, sy * ux - sx * uy
    a, b, c = x - wx, y - wy, z - wz; hu, hs, ht = a * ux + b * uy + c * uz, a * sx + b * sy, a * tx + b * ty + c * tz       # the hand lies across the end of it: a palm and two fingers
    t = burin.box(hu - .2, hs, ht, .38, 1.35, .70, .12); t = min(t, burin.box(hu - 1.1, abs(hs) - 1.15, ht, .95, .24, .56, .08))
    if t < d: d = t; m = 4
    return d, m + TUGM
@njit(fastmath=True, cache=True)
def field(k, x, y, z, q):
    """k 0 the small figure, 1 the tug, 2 a torn-off arm by itself (its middle at LIMB of the tug's axes; q its elbow and wrist).
    Beyond tugx's own numbers a tug has q[14] for its right arm and q[15] for its left: 0 as tugx has it, 1 torn off at the shoulder, 2 bent as q[16..21] (right) or q[22..27] (left) say; and q[28] 1 if its right upper engine has been torn off, q[29] how hot the stump is, 1..0"""
    if k == 0:
        d, m = mini(x, y, z, q); return d, m
    if k == 2: d, m = limb(x + 3.2, y + 6.4, z - 1.2, q, 0); return max(d, 4.55 - (y + 6.4)), m
    d, m = tugx(x, y, z, q); m += TUGM; s = q[14] if y < 0 else q[15]
    if s > 0:
        ay = abs(y); d = max(d, min(min(x + 2.6, ay - 4.45), 1.3 - z))                      # what sticks out past the shoulder is not there
        if s > 1:
            t, n = limb(x, ay, z, q, 16 if y < 0 else 22)
            if t < d: d = t; m = n
    if q[28] > 0 and y < -2. and x < -1.5: d, m = wound(x, y, z, d, m, q[29])
    return d, m
@njit(fastmath=True, cache=True)
def fphase(k, x, y, z, nx, ny, nz, m):
    if k == 0: return (z if m not in (7, 9) else z + x) * 150.
    if k == 2: return z * 3.4 + x * .8
    if m == BREAK: return z * 4.6 + x * 2.1
    return TUG_phase(x, y, z, nx, ny, nz, m - TUGM)
# ------------------------------------------------------------------ meeting a flat polygon
@njit(fastmath=True, cache=True)
def inside(V, n, u, v):
    c = False; j = n - 1
    for i in range(n):
        if (V[i, 1] > v) != (V[j, 1] > v) and u < (V[j, 0] - V[i, 0]) * (v - V[i, 1]) / (V[j, 1] - V[i, 1]) + V[i, 0]: c = not c
        j = i
    return c
@njit(fastmath=True, cache=True)
def slot(SL, a, n, u, v):
    """the row and the slot this point falls in, or -1"""
    for k in range(a, a + n):
        s = SL[k]; p, q = u - s[0], v - s[1]; r, t = p * s[2] + q * s[3], p * s[9] + q * s[10]
        if t <= 0 or t >= s[7] or s[12] > 0: continue
        i = math.floor(r / s[4])
        if i < 0 or i >= s[5]: continue
        if r - i * s[4] < s[6]: return k
    return -1
@njit(fastmath=True, cache=True)
def smeared(SL, a, n, u, v, px):
    """while we rush back from it a row of slots is no row of holes but what a shutter makes of it: how much of this point's light is gone, 0..1. px: the size of a pixel there, metres"""
    c = 0.
    for k in range(a, a + n):
        s = SL[k]; p, q = u - s[0], v - s[1]; r, t = p * s[2] + q * s[3], p * s[9] + q * s[10]
        if s[12] <= 0 or t <= 0 or t >= s[7]: continue
        b = max(s[12] * (s[11] + max(r, 0.)), px); I0 = 0.; I1 = 0.
        for h in range(2):
            x = clamp(r + (h - .5) * b, 0., s[5] * s[4]); i = math.floor(x / s[4]); y = i * s[6] + min(x - i * s[4], s[6])
            if h == 0: I0 = y
            else: I1 = y
        c = max(c, (I1 - I0) / b)
    return c
@njit(fastmath=True, cache=True)
def meet(PO, VE, SL, ox, oy, oz, dx, dy, dz, t0, t1, skip=-1):
    """nearest polygon between t0 and t1: (t, which). A slot is a hole"""
    best = t1; w = -1
    for k in range(PO.shape[0]):
        if k == skip: continue
        p = PO[k]; den = dx * p[3] + dy * p[4] + dz * p[5]
        if abs(den) < 1e-14: continue
        t = ((p[0] - ox) * p[3] + (p[1] - oy) * p[4] + (p[2] - oz) * p[5]) / den
        if t <= t0 or t >= best: continue
        x, y, z = ox + dx * t - p[0], oy + dy * t - p[1], oz + dz * t - p[2]; u = x * p[6] + y * p[7] + z * p[8]; v = x * p[9] + y * p[10] + z * p[11]
        if (u - p[14]) ** 2 + (v - p[15]) ** 2 > p[16] or not inside(VE[k], int(p[12]), u, v): continue
        best = t; w = k
    return best, w
@njit(fastmath=True, cache=True)
def shade_grad(p, x, y, z):
    g = clamp(p[20] * x + p[21] * y + p[22] * z + p[23], 0., 1.); h = clamp(p[26] * x + p[27] * y + p[28] * z + p[29], 0., 1.); g = g * g * (3 - 2 * g); h = h * h * (3 - 2 * h)
    k = clamp(p[36] * x + p[37] * y + p[38] * z + p[39], 0., 1.); k = k * k * (3 - 2 * k); return (p[24] + (p[25] - p[24]) * g) * (p[30] + (p[31] - p[30]) * h) * (p[40] + (p[41] - p[40]) * k)
@njit(fastmath=True, cache=True)
def blocked(PO, VE, SL, OB, x, y, z, lx, ly, lz, D, e, own, near, skipm):
    """0 .. 1: how much of a light D metres off gets to this point. skipm: how much harder than usual the edge of the shadow is"""
    t, w = meet(PO, VE, SL, x, y, z, lx, ly, lz, e, D - near, own)
    if w >= 0: return 0.
    sh = 1.
    for n in range(OB.shape[0]):
        o = OB[n]; k = int(o[0])
        if k < 0: continue
        a, b, c = x - o[1], y - o[2], z - o[3]; X, Y, Z = o[4] * a + o[5] * b + o[6] * c, o[7] * a + o[8] * b + o[9] * c, o[10] * a + o[11] * b + o[12] * c; u, v, q = o[4] * lx + o[5] * ly + o[6] * lz, o[7] * lx + o[8] * ly + o[9] * lz, o[10] * lx + o[11] * ly + o[12] * lz
        a, c = X - o[78], Z - o[79]; b = a * u + Y * v + c * q; g = b * b - (a * a + Y * Y + c * c - o[13] * o[13])
        if g <= 0: continue
        g = math.sqrt(g); s = max(-b - g, 3 * e); end = min(-b + g, D - near)
        for _ in range(110):
            if s > end: break
            d, m = field(k, X + u * s, Y + v * s, Z + q * s, o[14:78])
            if k == 0 and (m == 12 or m == 13): d = max(d, .02)
            elif d < .0008 + e * .1: return 0.
            else: sh = min(sh, (30 + skipm) * d / s)
            s += max(d * .9, .004 + e * .5)
    return clamp(sh, 0., 1.)
# ------------------------------------------------------------------ the camera's pass
@njit(parallel=True, fastmath=True, cache=True)
def trace(W, H, C, PO, VE, SL, OB, BB, L, X, RG):
    """X: 0 how much of the far-off light there is, 1 same for the edges, 2 how many metres of plane before the dark, 3 rings on (0..1), 4 light on separate things from nowhere, 5-7 where that comes from
    L rows: 0 kind (1 lamp, 2 a blade out of a slit, 0 direction) 1-3 place 4 power 5 class 6 reach 7-9 aim (for a blade: across it) 10 cos inner / half-thickness 11 cos outer / softness 12 ignore what is this near 13 on things only (1), on planes only (2), on the level leaf only (3), on everything separate but the tug (4), on every other leaf (5), on the tug only (6) 14-17 a blade's mouth: which way it looks, cos of how far round it throws"""
    M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float64); G = np.full((H, W), -1., np.float32); K = np.full((H, W), -1, np.int8); Z = np.full((H, W), 1e9, np.float32)
    ex, ey, ez = C[0], C[1], C[2]; mm = C[12]; NO = OB.shape[0]
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W
            Dx = C[3] * mm + C[6] * sx + C[9] * sy; Dy = C[4] * mm + C[7] * sx + C[10] * sy; Dz = C[5] * mm + C[8] * sx + C[11] * sy; dl = ln(Dx, Dy, Dz); dx, dy, dz = Dx / dl, Dy / dl, Dz / dl; pix = 1. / (mm * W)
            t, w = meet(PO, VE, SL, ex, ey, ez, dx, dy, dz, 1e-3, 1e9); ob = -1; m = -1
            for n in range(NO):
                if j < BB[n, 1] or j >= BB[n, 3] or i < BB[n, 0] or i >= BB[n, 2]: continue
                o = OB[n]; a, b, c = ex - o[1], ey - o[2], ez - o[3]; x, y, z = o[4] * a + o[5] * b + o[6] * c, o[7] * a + o[8] * b + o[9] * c, o[10] * a + o[11] * b + o[12] * c
                u, v, q = o[4] * dx + o[5] * dy + o[6] * dz, o[7] * dx + o[8] * dy + o[9] * dz, o[10] * dx + o[11] * dy + o[12] * dz; a, c = x - o[78], z - o[79]; b = a * u + y * v + c * q; g = b * b - (a * a + y * y + c * c - o[13] * o[13])
                if g <= 0: continue
                g = math.sqrt(g); s = max(-b - g, .02); end = min(-b + g, t); k = int(o[0])
                for _ in range(240):
                    if s > end: break
                    d, mk = field(k, x + u * s, y + v * s, z + q * s, o[14:78])
                    if d < .4 * pix * s + 1e-5: t = s; ob = n; m = mk; break
                    s += d * .86
            if ob < 0 and w < 0: continue
            x, y, z = ex + dx * t, ey + dy * t, ez + dz * t; tone = 0.; best = 0.; cls = -1; e = max(2e-4, t * pix * 1.2); occ = 1.; own = -1
            if ob >= 0:
                o = OB[ob]; k = int(o[0]); q = o[14:78]; a, b, c = x - o[1], y - o[2], z - o[3]; u, v, r = o[4] * a + o[5] * b + o[6] * c, o[7] * a + o[8] * b + o[9] * c, o[10] * a + o[11] * b + o[12] * c
                f0 = field(k, u + e, v - e, r - e, q)[0]; f1 = field(k, u - e, v - e, r + e, q)[0]; f2 = field(k, u - e, v + e, r - e, q)[0]; f3 = field(k, u + e, v + e, r + e, q)[0]; a, b, c = f0 - f1 - f2 + f3, -f0 - f1 + f2 + f3, -f0 + f1 - f2 + f3; g = ln(a, b, c) + 1e-12; a /= g; b /= g; c /= g
                nx, ny, nz = o[4] * a + o[7] * b + o[10] * c, o[5] * a + o[8] * b + o[11] * c, o[6] * a + o[9] * b + o[12] * c; ss = .03 if k == 0 else .2; oc = 0.; g = 1.
                for h in range(1, 4): hh = ss * h; oc += max(hh - field(k, u + a * hh, v + b * hh, r + c * hh, q)[0], 0.) / hh * g; g *= .6
                occ = clamp(1 - .5 * oc, .15, 1.); F[j, i] = fphase(k, u, v, r, a, b, c, m); tone = X[4] * occ * (.55 + .45 * (nx * X[5] + ny * X[6] + nz * X[7])); rx, ry, rz = x + nx * e * 3, y + ny * e * 3, z + nz * e * 3
                if m == BREAK: tone += q[29] * clamp(1.32 - .42 * ln((u + 5.7) * .7, 0., r - 1.8), .35, 1.05)      # it glows by itself, most in the middle
            else:
                p = PO[w]; m = int(p[13]); f = 1. if dx * p[3] + dy * p[4] + dz * p[5] < 0 else -1.; nx, ny, nz = p[3] * f, p[4] * f, p[5] * f; hx, hy, hz = x - p[0], y - p[1], z - p[2]; u = hx * p[6] + hy * p[7] + hz * p[8]; v = hx * p[9] + hy * p[10] + hz * p[11]; own = w
                if p[33] > 0:
                    k = slot(SL, int(p[32]), int(p[33]), u, v)
                    if k >= 0:                                                                    # in a slot: one side of its cut, or nothing
                        s = SL[k]; r1, r2 = (u - s[0]) * s[2] + (v - s[1]) * s[3], (u - s[0]) * s[9] + (v - s[1]) * s[10]; r1 -= math.floor(r1 / s[4]) * s[4]; a = dx * p[6] + dy * p[7] + dz * p[8]; b = dx * p[9] + dy * p[10] + dz * p[11]; c = abs(dx * p[3] + dy * p[4] + dz * p[5]) + 1e-9
                        a1, a2 = (a * s[2] + b * s[3]) / c, (a * s[9] + b * s[10]) / c; q1 = ((s[6] - r1) / a1 if a1 > 0 else -r1 / a1) if a1 != 0 else 1e9; q2 = ((s[7] - r2) / a2 if a2 > 0 else -r2 / a2) if a2 != 0 else 1e9; q = min(q1, q2)
                        if q > s[8]: M[j, i] = HOLE; Z[j, i] = t; G[j, i] = 0.; continue
                        t += q / c; x, y, z = ex + dx * t, ey + dy * t, ez + dz * t; g = 1. if q1 < q2 else 0.; f1 = -g if a1 > 0 else g; f2 = -(1 - g) if a2 > 0 else (1 - g); b1, b2 = s[2] * f1 + s[9] * f2, s[3] * f1 + s[10] * f2
                        nx, ny, nz = p[6] * b1 + p[9] * b2, p[7] * b1 + p[10] * b2, p[8] * b1 + p[11] * b2; m = RIM; F[j, i] = q * p[17]; G[j, i] = .0
                den = Dx * p[3] + Dy * p[4] + Dz * p[5]; tau = t / dl; a = (C[6] * p[3] + C[7] * p[4] + C[8] * p[5]) / den; b = (C[9] * p[3] + C[10] * p[4] + C[11] * p[5]) / den
                g1 = tau * ((C[6] - Dx * a) * p[9] + (C[7] - Dy * a) * p[10] + (C[8] - Dz * a) * p[11]); g2 = tau * ((C[9] - Dx * b) * p[9] + (C[10] - Dy * b) * p[10] + (C[11] - Dz * b) * p[11]); F[j, i] = v * p[17] + p[18]; G[j, i] = math.sqrt(g1 * g1 + g2 * g2) * p[17] / W
                tone = shade_grad(p, x, y, z) * (X[1] if m == RIM else X[0]) * (math.exp(-t / X[2]) if X[2] > 0 else 1.) * (1. - (smeared(SL, int(p[32]), int(p[33]), u, v, t * pix) if p[33] > 0 and m == PLANE else 0.)); rx, ry, rz = x + nx * e, y + ny * e, z + nz * e
            for l in range(L.shape[0]):
                q = L[l]
                if q[4] <= 0 or (q[13] == 1 and ob < 0) or (q[13] == 2 and ob >= 0) or (q[13] == 6 and (ob < 0 or OB[ob, 0] != 1)) or (q[13] == 4 and (ob < 0 or OB[ob, 0] == 1)) or ((q[13] == 3 or q[13] == 5) and (ob >= 0 or (PO[w, 34] == 0) != (q[13] == 3))): continue
                if q[0] == 0: lx, ly, lz = q[1], q[2], q[3]; D = 4e4; at_ = 1.
                else:
                    lx, ly, lz = q[1] - x, q[2] - y, q[3] - z; D = ln(lx, ly, lz) + 1e-9; lx /= D; ly /= D; lz /= D; at_ = 1. / (1. + (D / q[6]) ** 2)
                    if q[0] == 1 and q[11] > -1:
                        co = -(lx * q[7] + ly * q[8] + lz * q[9])
                        if co < q[11]: continue
                        s = clamp((co - q[11]) / (q[10] - q[11]), 0., 1.); at_ *= s * s * (3 - 2 * s)
                    elif q[0] == 2:
                        co = abs(lx * q[7] + ly * q[8] + lz * q[9]); s = clamp((q[10] + q[11] - co) / q[11], 0., 1.); at_ *= s * s * (3 - 2 * s)
                        if q[17] > -1: co = -(lx * q[14] + ly * q[15] + lz * q[16]); s = clamp((co - q[17]) / min(.22, .6 * (1 - q[17])), 0., 1.); at_ *= s * s * (3 - 2 * s)
                nl = nx * lx + ny * ly + nz * lz
                if nl <= 0: continue
                v = q[4] * at_ * nl
                if v < .004: continue
                v *= blocked(PO, VE, SL, OB, rx, ry, rz, lx, ly, lz, D, e, own, q[12], q[14] if q[0] == 1 else 0.) * (.5 + .5 * occ); tone += v
                if v > best: best = v; cls = int(q[5])
            M[j, i] = m; T[j, i] = tone; Z[j, i] = t; K[j, i] = cls if best > .3 * tone else -1
    return M, T, F, G, K, Z
# ------------------------------------------------------------------ the tunnel's rings, broken, a long way behind
@njit(parallel=True, fastmath=True, cache=True)
def rings(M, T, F, G, K, Z, C, RG, A):
    """RG rows: 0-2 middle, 3-5 axis, 6-8 a direction to count angles from, 9 radius, 10 half its width, 11 from angle, 12 to angle, 13 tone, 14 seed. A: haze (metres), strength"""
    H, W = M.shape; mm = C[12]
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * mm + C[6] * sx + C[9] * sy; dy = C[4] * mm + C[7] * sx + C[10] * sy; dz = C[5] * mm + C[8] * sx + C[11] * sy; l = ln(dx, dy, dz); dx /= l; dy /= l; dz /= l; best = float(Z[j, i])
            for k in range(RG.shape[0]):
                r = RG[k]; ox, oy, oz = C[0] - r[0], C[1] - r[1], C[2] - r[2]; od = ox * r[3] + oy * r[4] + oz * r[5]; dd = dx * r[3] + dy * r[4] + dz * r[5]; ax, ay, az = ox - od * r[3], oy - od * r[4], oz - od * r[5]; bx, by, bz = dx - dd * r[3], dy - dd * r[4], dz - dd * r[5]
                a = bx * bx + by * by + bz * bz; b = ax * bx + ay * by + az * bz; c = ax * ax + ay * ay + az * az - r[9] * r[9]; q = b * b - a * c
                if q <= 0 or a < 1e-14: continue
                q = math.sqrt(q)
                for s in (-1., 1.):
                    t = (-b + s * q) / a
                    if t <= 0 or t >= best: continue
                    h = od + dd * t
                    if abs(h) > r[10]: continue
                    px, py, pz = ax + bx * t, ay + by * t, az + bz * t; u = (px * r[6] + py * r[7] + pz * r[8]) / r[9]; cx, cy, cz = r[4] * r[8] - r[5] * r[7], r[5] * r[6] - r[3] * r[8], r[3] * r[7] - r[4] * r[6]; v = (px * cx + py * cy + pz * cz) / r[9]; th = math.atan2(v, u)
                    if th < 0: th += 2 * math.pi
                    if not (th >= r[11] and th <= r[12]): continue
                    best = t; Z[j, i] = t; M[j, i] = RING; F[j, i] = h / r[10] * 7. + r[14]; G[j, i] = -1.; K[j, i] = -1; T[j, i] = A[1] * r[13] * math.exp(-t / A[0]) * (1. if s > 0 else .35) * (.55 + .45 * math.cos(th - 2.2 + .4 * math.sin(r[14])))
def way(at, axis, R=5000., n=26, step=900., first=-2, half=230., gone=(), seed=3., tilt=2.):
    """rows for rings=: the tunnel's rings from here on, each in a few arcs with joints between; `gone`: (from, to, k0, k1) angles (degrees) knocked out of rings k0..k1. Angles count from the right, turning up"""
    ax = unit(axis); e1 = unit(np.cross([0, 0, 1.], ax)) * -1; e2 = np.cross(ax, e1); e1, e2 = (e1, e2) if e1[0] > 0 else (-e1, -e2); out = []; h = lambda a, b: float(burin.h2(a * 1.37 + seed, b * 2.11 + 5.))
    if e2[2] < 0: e2 = -e2
    for k in range(first, first + n):
        cuts = sorted((h(k, j) * 360. for j in range(3))); a0 = cuts[0]
        for j in range(3):
            a, b = cuts[j], (cuts[j + 1] if j < 2 else cuts[0] + 360.)
            t1, t2 = math.radians(tilt * (h(k, j + 10) - .5)), math.radians(tilt * (h(k, j + 20) - .5)); A = unit(ax + e1 * t1 + e2 * t2); E = unit(e1 - A * (e1 @ A)); c = np.array(at, float) + ax * step * k + (e1 * (h(k, j + 30) - .5) + e2 * (h(k, j + 40) - .5)) * R * .012
            spans = [(a + .5, b - .5)]
            for g0, g1, k0, k1 in gone:
                if not k0 <= k <= k1: continue
                nx = []
                for p, q in spans:
                    for s in (-360, 0, 360):
                        lo, hi = g0 + s + 14 * (h(k, 50) - .5), g1 + s + 14 * (h(k, 51) - .5)
                        if hi <= p or lo >= q: continue
                        if lo > p: nx.append((p, lo))
                        p = max(p, hi)
                    if p < q: nx.append((p, q))
                spans = nx
            for p, q in spans:
                for s in (0, 360):
                    p1, q1 = max(p - s, 0.), min(q - s, 360.)
                    if q1 - p1 > 2.5: out.append([*c, *A, *E, R * (1 + .01 * (h(k, 60) - .5)), half * (.85 + .3 * h(k, 61)), math.radians(p1), math.radians(q1), .55 + .45 * h(k, j + 70), h(k, j) * 9.])
    return np.array(out)
# ------------------------------------------------------------------ the printer's pass: burin.engrave, told how close the lines stand (G) where that is known, and never finer than the sheet's own ruling
@njit(parallel=True, fastmath=True, cache=True)
def engrave(M, T, F, G, K, ramps, nr, own, pitch, gap, lin):
    H, W = M.shape; out = np.zeros((H, W, 3), np.float32)
    for j in prange(H):
        for i in range(W):
            m = M[j, i]
            if m < 0:
                for c in range(3): out[j, i, c] = lin[0, c]
                continue
            n = nr[m]; f = F[j, i]; g = float(G[j, i]); fix = g >= 0
            if g < 0:
                gx = 1e9; gy = 1e9
                if i > 0 and M[j, i - 1] == m: gx = abs(f - F[j, i - 1])
                if i < W - 1 and M[j, i + 1] == m: gx = min(gx, abs(f - F[j, i + 1]))
                if j > 0 and M[j - 1, i] == m: gy = abs(f - F[j - 1, i])
                if j < H - 1 and M[j + 1, i] == m: gy = min(gy, abs(f - F[j + 1, i]))
                if gx > 1e8: gx = 0.
                if gy > 1e8: gy = 0.
                g = math.sqrt(gx * gx + gy * gy)
            g += 1e-9; u = clamp(T[j, i], 0., .9999) * (n - 1); k = int(u); u -= k; u = clamp((u - gap) / (1 - 2 * gap), 0., 1.); lo = ramps[m, k]; hi = ramps[m, k + 1]
            if k == n - 2 and K[j, i] >= 0 and own[m] == 0: hi = K[j, i]
            if u <= 0: a = 0.
            elif u >= 1: a = 1.
            else:
                lv = math.log2(g * pitch)
                if fix and lv < 0.: lv = 0.
                o = math.floor(lv); fr = lv - o; s = f / 2.0 ** o * .5; r = s - math.floor(s); px = g / 2.0 ** o * .5; wide = min(u * .25 * (1 + fr), .5); thin = u * .25 * (1 - fr)
                a1 = clamp((wide - min(r, 1 - r)) / px + .5, 0., 1.); a2 = clamp((thin - abs(r - .5)) / px + .5, 0., 1.) if thin > .15 * px else 0.; a = max(a1, a2)
                if px > .45: a = u
            for c in range(3): out[j, i, c] = lin[lo, c] * (1 - a) + lin[hi, c] * a
    return out
# ------------------------------------------------------------------ lights, cameras, a frame
def lamp(at, power, reach, cls=15, aim=None, half=180., soft=1., near=.05, only=0, hard=0.):
    """hard: 0 the soft edge that shadows have here; 100 and more: cut with a knife"""
    x = [hard] if hard else []
    if aim is None: return [1, *at, power, cls, reach, 0, 0, -1, 1., -2., near, only, *x]
    a = unit(aim); return [1, *at, power, cls, reach, *a, math.cos(math.radians(half)), math.cos(math.radians(half + soft)), near, only, *x]
def lantern(at, on=1., s=1., plane=2.4, body=.95, reach=1.9, up=None, leaves=0., front=None, fill=0.):
    """the hand lamp: what it does to the leaf they stand on, and (more gently, so that their own colours show) to them and the tug. s: how many times larger its pool is than it should be, for when it is far away; leaves: how much it does to the other leaves; fill, front: a second share of it for them alone, from a step nearer to us (a vector), so that the side we see has light on it"""
    p = np.array(at, float); q = p + np.array(up if up is not None else (0., .4, .5)) * (s - 1); off = float(np.linalg.norm(q - p)); L = [lamp(q, plane * on, reach * s, near=.05 + .5 * off, only=3), lamp(p, body * on, 3.2, only=1)]
    if fill > 0: L.append(lamp(p + np.array(front, float), fill * on, 3.2, near=.12, only=1))
    if leaves > 0: L.append(lamp(p + np.array([-.1, -.75, .45]) * (s - 1), leaves * on, reach * s, only=5))
    return L
def blade(at, across, power, reach, thick, soft, cls=15, near=.05, only=0, mouth=None, half=90.):
    """a flat sheet of light, `across` its normal. mouth, half: it only leaves within `half` degrees of that direction"""
    return [2, *at, power, cls, reach, *unit(across), math.sin(math.radians(thick)), math.sin(math.radians(soft)), near, only, *((0., 0., 0., -2.) if mouth is None else (*unit(mouth), math.cos(math.radians(half))))]
def sun(d, power, cls=-1, only=0): return [0, *unit(d), power, cls, 1., 0, 0, 0, 0, 0, 0., only]
def project(cam, p, W, H): v = np.array(p, float) - cam.eye; d = v @ cam.f; f = W * cam.mm / 36; return W / 2 + f * (v @ cam.r) / d, H / 2 - f * (v @ cam.u) / d, d
class View:
    """a camera given by where it looks (yaw from +y toward +x, pitch up, roll; degrees) and what it must see at a place on the page: point p, at (px, py) of the frame, dist metres off along the axis"""
    def __init__(s, yaw, pitch, roll, mm, p, px, py, dist):
        a, b, c = (math.radians(v) for v in (yaw, pitch, roll)); s.f = np.array([math.sin(a) * math.cos(b), math.cos(a) * math.cos(b), math.sin(b)]); r = np.array([math.cos(a), -math.sin(a), 0.]); u = np.cross(r, s.f); s.r = r * math.cos(c) + u * math.sin(c); s.u = u * math.cos(c) - r * math.sin(c)
        s.mm = mm; k = 36. / mm; s.eye = np.array(p, float) - dist * (s.f + s.r * (px - .5) * k + s.u * (.5 - py) * k * 9 / 16)
    def row(s): return np.concatenate([s.eye, s.f, s.r, s.u, [s.mm / 36.0]])
def boxes(OB, cam, W, H):
    B = np.zeros((len(OB), 4), np.int64); f = W * cam.mm / 36
    for n, o in enumerate(OB):
        A = o[4:13].reshape(3, 3); v = o[1:4] + A[0] * o[78] + A[2] * o[79] - cam.eye; d = v @ cam.f; r = o[13]
        if d < r: B[n] = (0, 0, W, H) if d > -r else (0, 0, 0, 0); continue
        k = f * r / math.sqrt(d * d - r * r) * 1.3 + 2; X, Y = W / 2 + f * (v @ cam.r) / d, H / 2 - f * (v @ cam.u) / d; B[n] = max(int(X - k), 0), max(int(Y - k), 0), max(min(int(X + k) + 1, W), 0), max(min(int(Y + k) + 1, H), 0)
        if k < 2.6: B[n] = 0
    return B
def press(model, cam, W, H, things=(), lights=(), far=1., edge=None, dark=0., rg=None, haze=9000., rgs=1., amb=0., amb_from=(-.3, -.5, .8), ss=2, pitch=5.6, gap=.08, after=None, ramps=None, paint=1.):
    """far: the light that has no lamp, on the planes (0 in the close shots, 1 in the last wide); edge: the same on the thin edges; dark: metres after which the planes go into the dark"""
    PO, VE, SL = model if isinstance(model, tuple) else model.arrays(); w, h = W * ss, H * ss; OB = np.array(things) if len(things) else np.zeros((0, 80)); BB = boxes(OB, cam, w, h); L = np.array([[*q, 0., 0., 0., -2.][:18] for q in lights], float) if len(lights) else np.zeros((0, 18)); C = cam.row()
    X = np.array([far, far if edge is None else edge, dark, rgs, amb, *unit(amb_from)], float); RA, NA, OA = ramps or (R, NR, OWN)
    M, T, F, G, K, Z = trace(w, h, C, PO, VE, SL, OB, BB, L, X, np.zeros((1, 1)))
    if rg is not None and rgs > 0: rings(M, T, F, G, K, Z, C, rg, np.array([haze, rgs]))
    T[np.isin(M, SHINES)] = 1.
    if paint != 1.: q = np.isin(M, [TUGM + TUG.PATCH, TUGM + TUG.ARM]); T[q] = np.minimum(T[q] * paint, .77)      # the tug's orange takes the light sooner than its hull does
    img = engrave(M, T, F, G, K, RA, NA, OA, pitch * ss * W / 1280, gap, LIN)
    if after: after(img, Z, w, h)
    return burin.down(img, ss)
@njit(parallel=True, fastmath=True, cache=True)
def _thread(img, Z, C, S, A, B, n, half, start, reach, end, k, lin, reg):
    H, W = Z.shape; N0, N1, N2 = A[1] * B[2] - A[2] * B[1], A[2] * B[0] - A[0] * B[2], A[0] * B[1] - A[1] * B[0]; g = (S[0] - C[0]) * N0 + (S[1] - C[1]) * N1 + (S[2] - C[2]) * N2
    for j in prange(H):
        for i in range(W):
            f0 = 0.; r = 0.; q0 = 0.; px = 0.; ok = True
            for h in range(3):
                sx, sy = (i + .5 + (h == 1) - W / 2) / W, (H / 2 - j - .5 - (h == 2)) / W; vx, vy, vz = C[3] * C[12] + C[6] * sx + C[9] * sy, C[4] * C[12] + C[7] * sx + C[10] * sy, C[5] * C[12] + C[8] * sx + C[11] * sy; b = vx * N0 + vy * N1 + vz * N2
                if abs(b) < 1e-9: ok = False; break
                t = g / b
                if t <= 0: ok = False; break
                x, y, z = C[0] + vx * t - S[0], C[1] + vy * t - S[1], C[2] + vz * t - S[2]; a = x * A[0] + y * A[1] + z * A[2]; c = x * B[0] + y * B[1] + z * B[2]; q = math.atan2(c, a) / half; f = (q * .5 + .5) * n
                if h == 0:
                    f0 = f; q0 = q; r = math.sqrt(a * a + c * c)
                    if abs(q) >= 1 or r < start or r > end or t * ln(vx, vy, vz) > Z[j, i]: ok = False; break
                else: px += (f - f0) ** 2
            if not ok: continue
            px = math.sqrt(px) + 1e-9; c = k * math.sqrt(1 - q0 * q0) * math.exp(-(r - start) / reach) * min(1., 1.8 * (1 - r / end)); s = abs(f0 - math.floor(f0) - .5); a = clamp((c * .5 - s) / px + .5, 0., 1.) * min(c / px, 1.) if px < .5 else c
            for h in range(3): img[j, i, h] = img[j, i, h] * (1 - a) + lin[reg, h] * a
def thread(img, Z, cam, at, aim, across, n=7, half=50., wide=.35, reach=1.6, end=9., k=.6, reg=15):
    """a blade seen from the side, as the tunnel's beam is drawn (bore.beam): n ruled lines that leave a slit 2 `wide` metres long and thin out. across: the blade's normal; reach: where a third of them is left; end: where they come to points"""
    if k <= 0: return
    N = unit(across); A = np.array(aim, float); A = unit(A - N * (A @ N)); h = math.radians(half); back = wide / math.tan(h) if h < 1.5 else 0.; _thread(img, Z, cam.row(), np.array(at, float) - A * back, A, np.cross(N, A), n, h, back + .02, reach, end, k, LIN, reg)
def fanned(img, Z, cam, at, aim, half=8.5, k=.62, n=7, reach=40., near=1.4, end=170., reg=15, ground=None):
    """the film's beam (bore.beam) out of straight wedges: it can also be looked along. n rays, k of the beam covered at the lamp, reach: where half of that is left; ground: a height at which they stop"""
    if k <= 0: return
    a = unit(aim); v = np.cross(a, unit(np.array(at) - cam.eye)); v = unit(v if np.linalg.norm(v) > .05 else cam.r); N = np.cross(a, v); h, w = Z.shape; f = w * cam.mm / 36; m = np.zeros((h, w), np.uint8)
    for i in range(n):
        c = math.radians(half) * ((i + .5) * 2 / n - 1); d = math.radians(half) / n * k * math.sqrt(1 - (c / math.radians(half)) ** 2 * .96); S = end
        if ground is not None: g = a * math.cos(c) + v * math.sin(c); S = min(end, (ground - at[2]) / g[2]) if g[2] < -1e-3 else end
        if S <= near: continue
        q = near + (S - near) * np.linspace(0, 1, 26) ** 2; z = d / (1 + (q / reach) ** 1.5) * (1 - (q / end) ** 2); L = np.concatenate([[[u, c + e] for u, e in zip(q, z)], [[u, c - e] for u, e in zip(q[::-1], z[::-1])]]); X = np.array(at) + L[:, :1] * (np.cos(L[:, 1:]) * a + np.sin(L[:, 1:]) * v) - cam.eye; D = X @ cam.f
        if D.min() < .3: X = X[D > .3]; D = D[D > .3]
        if len(D) > 2: cv2.fillPoly(m, [np.clip(np.stack([w / 2 + f * (X @ cam.r) / D, h / 2 - f * (X @ cam.u) / D], 1) * 16, -2 ** 22, 2 ** 22).round().astype(np.int32)], 255, cv2.LINE_AA, 4)
    j, i = np.nonzero(m)
    if not len(j): return
    d = cam.f + ((i + .5 - w / 2) / f)[:, None] * cam.r + ((h / 2 - j - .5) / f)[:, None] * cam.u; d /= np.linalg.norm(d, axis=1)[:, None]; b = d @ N; t = ((np.array(at) - cam.eye) @ N) / np.where(abs(b) < 1e-6, 1e-6, b); q = (t > 0) & (t < Z[j, i] * 1.02 + .3); j, i = j[q], i[q]; c = (m[j, i] / 255.)[:, None].astype(np.float32); img[j, i] = img[j, i] * (1 - c) + LIN[reg] * c
def ray(img, Z, cam, a, b, wa=2.6, wb=1.2, reg=15, k=1.):
    """one straight line of light from a to b in the world, wa pixels (of 1280) wide where it begins and wb where it ends, behind whatever is nearer"""
    H, W = Z.shape; q = W / 1280; (x0, y0, z0), (x1, y1, z1) = project(cam, a, W, H), project(cam, b, W, H); l = math.hypot(x1 - x0, y1 - y0)
    if min(z0, z1) <= 0 or l < 1 or k <= 0: return
    m = int(max(wa, wb) * q) + 3; X0, X1, Y0, Y1 = max(int(min(x0, x1)) - m, 0), min(int(max(x0, x1)) + m, W), max(int(min(y0, y1)) - m, 0), min(int(max(y0, y1)) + m, H)
    if X1 <= X0 or Y1 <= Y0: return
    jj, ii = np.mgrid[Y0:Y1, X0:X1]; u, v = ii + .5 - x0, jj + .5 - y0; s = (u * (x1 - x0) + v * (y1 - y0)) / l; d = np.abs(u * (y1 - y0) - v * (x1 - x0)) / l; t = np.clip(s / l, 0, 1); w = (wa + (wb - wa) * t) * q; c = np.clip(w / 2 - d + .5, 0, 1) * np.clip(np.minimum(s, l - s) + .5, 0, 1)
    c = c * k * (1 / (1 / z0 + (1 / z1 - 1 / z0) * t) < Z[Y0:Y1, X0:X1] * 1.01); img[Y0:Y1, X0:X1] = img[Y0:Y1, X0:X1] * (1 - c[..., None]) + LIN[reg] * c[..., None]
def point(img, Z, cam, at, r, n=2, step=5., fat=1.4, k=1., hide=3., reg=15, moat=0.):
    """the kept lamp a long way off: a disc of r pixels (of 1280) and n rings ruled round it (1.4: one, and one that is only just there). k 0..1: how much of it is lit. moat: how many pixels round the disc are kept dark"""
    H, W = img.shape[:2]; q = W / 1280; x, y, d = project(cam, at, W, H)
    if d < 0 or k <= 0: return
    m = int((r + step * (math.ceil(n) + 1)) * q) + 3; x0, x1, y0, y1 = max(int(x) - m, 0), min(int(x) + m, W), max(int(y) - m, 0), min(int(y) + m, H)
    if x1 <= x0 or y1 <= y0: return
    jj, ii = np.mgrid[y0:y1, x0:x1]; e = np.hypot(ii + .5 - x, jj + .5 - y) / q; a = np.clip((r - e) * q + .5, 0, 1) if r > 0 else np.zeros_like(e)
    if moat > 0: b = np.clip((r + moat - e) * q + .5, 0, 1) * k * (Z[y0:y1, x0:x1] > d - hide); img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - b[..., None]) + LIN[0] * b[..., None]
    for i in range(1, math.ceil(n) + 1): f = fat * (1 - .35 * (i - 1)) * min(1., n - i + 1); a = np.maximum(a, np.clip(f * q, 0, 1) * np.clip((f / 2 - abs(e - r - i * step)) * q + .5, 0, 1))
    a = a * k * (Z[y0:y1, x0:x1] > d - hide); img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a[..., None]) + LIN[reg] * a[..., None]
def save(p, im): p = pathlib.Path(p); p.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(p), im[..., ::-1]); return p
WIP = ROOT / 'out/shift/wip'
