"""The Anarchist's body: 1.86 m in boots, tall and narrow, and one pose vector P that everything reads.

Measured from the usual anthropometry, as fractions of height: head 1/7.9; shoulder joints 0.19 apart; upper arm 0.165, forearm 0.146,
hand 0.105; hip joints 0.095 apart; thigh and shank 0.245 each; crotch at 0.47; the elbow falls at the waist, the wrist at the hip joint.
The figure faces -y, z is up, +x is their LEFT. flesh(...) is what cloth rests on; hands, boots and head are drawn, the rest is only felt."""
from pilot_body import *
PELF, CHEF, W0, C7, LUMP, LUMP2, LR, FLOOR, CURV, PLN = 400, 409, 418, 421, 424, 427, 430, 431, 442, 820                                             # pelvis axes, chest axes, waist, neck base, the hand in a pocket
SKU = .1165
def rot(yaw=0, pitch=0, roll=0):
    """columns: their left, backward, up. pitch: lean forward. roll: their left side up"""
    a, b, c = [math.radians(q) for q in (yaw, pitch, roll)]
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]); Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    Ry = np.array([[math.cos(c), 0, -math.sin(c)], [0, 1, 0], [math.sin(c), 0, math.cos(c)]]); return Rz @ Rx @ Ry
EASY = dict(pc=(0, 0, .975), pel=(0, 0, 0), che=(0, 4, 0), neck=(0, 14, 0), look=(0, 0, 0), footr=(-.17, .02, .105), footl=(.17, .02, .105), toer=-12, toel=12, kneer=(-.2, -1, 0), kneel=(.2, -1, 0),
            wr=(-.56, -.03, 1.08), wl=(.56, -.03, 1.08), poler=(-.3, .6, -.6), polel=(.3, .6, -.6), handr=dict(f=(-.66, -.05, -.75), n=(.75, .2, -.66)), handl=dict(f=(.66, -.05, -.75), n=(-.75, .2, -.66)), shr=(0, 0, 0), shl=(0, 0, 0), pocket=0., side=-1, curv=0., floor=0., tipr=0., tipl=0.)
def bones(**k):
    d = {**EASY, **k}; P = np.zeros(PLN); put = lambda i, v: P.__setitem__(slice(i, i + 3), v); Rp, Rc = rot(*d['pel']), rot(*d['che']); pc = V(*d['pc']); X, B, U = Rp.T; x, b, u = Rc.T
    P[PELF:PELF + 9] = Rp.T.ravel(); P[CHEF:CHEF + 9] = Rc.T.ravel(); put(PEL, pc); hr, hl = pc - X * .088, pc + X * .088
    w = pc + U * .11 + (U + u) / 2 * .09; put(W0, w); put(WAI, w); put(CHE, w + u * .19); c7 = w + u * .385 + b * .030; put(C7, c7)
    sr, sl = w + u * .330 - x * .176 + b * .008 + V(*d['shr']), w + u * .330 + x * .176 + b * .008 + V(*d['shl']); put(SHR, sr); put(SHL, sl); put(NCK, c7)
    for hip, foot, pole, a, b_, c in ((hr, d['footr'], d['kneer'], HIPR, KNR, ANR), (hl, d['footl'], d['kneel'], HIPL, KNL, ANL)):
        kn, an = bend(hip, V(*foot), .455, .455, V(*pole)); put(a, hip); put(b_, kn); put(c, an)
    P[CURV], P[FLOOR], P[432], P[433] = d['curv'], d['floor'], math.radians(d['tipr']), math.radians(d['tipl'])
    for q, a in ((FR, d['toer']), (FL, d['toel'])): P[q:q + 2] = math.sin(math.radians(a)), math.cos(math.radians(a))
    n = rot(*d['neck']); hc = c7 + n[:, 2] * .195 - n[:, 1] * .012; put(HED, hc)
    ya, pi_, ro = [math.radians(q) for q in d['look']]; F = V(math.sin(ya) * math.cos(pi_), -math.cos(ya) * math.cos(pi_), math.sin(pi_)); Xh = V(math.cos(ya), math.sin(ya), 0); Uh = np.cross(Xh, -F); Uh = Uh if Uh[2] > 0 else -Uh
    Xh, Uh = Xh * math.cos(ro) + Uh * math.sin(ro), Uh * math.cos(ro) - Xh * math.sin(ro); put(HM, Xh); put(HM + 3, F); put(HM + 6, Uh)
    for sh, wr, pole, e, w_, h, right, o, s0 in ((sr, d['wr'], d['poler'], ELR, WRR, d['handr'], True, HAR, SHR), (sl, d['wl'], d['polel'], ELL, WRL, d['handl'], False, HAL, SHL)):
        el, wi = bend(sh, V(*wr), .307, .272, V(*pole)); put(e, el); put(w_, wi); a = dict(f=wi - el, n=(1 if right else -1, .2, 0)); a.update(h); q = hand(wi, right=right, **a); P[o:o + len(q)] = q
        if d['pocket'] > 0 and right == (d['side'] < 0): f = unit(V(*[float(t) for t in a['f']])); put(LUMP, wi + f * .03); put(LUMP2, wi + f * .13); P[LR] = d['pocket']
    return P
def blend(a, b, t):
    """between two pose dictionaries"""
    A, B = {**EASY, **a}, {**EASY, **b}; o = {}
    for k in A:
        if k == 'side': o[k] = B[k]
        elif k in ('handr', 'handl'): o[k] = {q: tuple(np.array(A[k].get(q, B[k].get(q)), float) * (1 - t) + np.array(B[k].get(q, A[k].get(q)), float) * t) if np.ndim(A[k].get(q, B[k].get(q))) else A[k].get(q, B[k].get(q)) * (1 - t) + B[k].get(q, A[k].get(q)) * t for q in {**A[k], **B[k]}}
        else: o[k] = tuple(np.array(A[k], float) * (1 - t) + np.array(B[k], float) * t) if np.ndim(A[k]) else A[k] * (1 - t) + B[k] * t
    return o
def walk(poses, n=14):
    """pose vectors on the way through a list of pose dictionaries"""
    out = []
    for a, b in zip(poses[:-1], poses[1:]):
        for i in range(n): t = i / n; out.append(bones(**blend(a, b, t * t * (3 - 2 * t))))
    return np.array(out + [bones(**poses[-1])])
def pinframe(P, name):
    if name == 'pelvis': return P[PEL:PEL + 3].copy(), P[PELF:PELF + 9].reshape(3, 3)
    if name == 'chest': return P[W0:W0 + 3].copy(), P[CHEF:CHEF + 9].reshape(3, 3)
    if name == 'head': return P[HED:HED + 3].copy(), P[HM:HM + 9].reshape(3, 3) * np.array([[1], [-1], [1]])
    if name in ('handr', 'handl'):
        o = WRR if name == 'handr' else WRL; e = ELR if name == 'handr' else ELL; f = unit(P[o:o + 3] - P[e:e + 3]); a = unit(np.cross(f, V(0, 0, 1))); return P[o:o + 3].copy(), np.array([a, f, np.cross(a, f)])
@njit(**J)
def local(x, y, z, P, o, f):
    x -= P[o]; y -= P[o + 1]; z -= P[o + 2]; return x * P[f] + y * P[f + 1] + z * P[f + 2], x * P[f + 3] + y * P[f + 4] + z * P[f + 5], x * P[f + 6] + y * P[f + 7] + z * P[f + 8]
@njit(fastmath=True, cache=True)
def hips(x, y, z, P, g):
    a, b, c = local(x, y, z, P, PEL, PELF); d = ell(a, b - .000, c - .045, .148 + g, .100 + g, .120 + g); d = smin(d, ell(abs(a) - .070, b - .052, c + .005, .078 + g, .072 + g, .085 + g), .05)
    k = min(limb(x, y, z, P, HIPR, KNR, .080 + g, .054 + g), limb(x, y, z, P, HIPL, KNL, .080 + g, .054 + g)); d = smin(d, k, .05)
    for h, q in ((KNR, ANR), (KNL, ANL)):
        s = limb(x, y, z, P, h, q, .052 + g, .038 + g); mx, my, mz = P[h] * .70 + P[q] * .30, P[h + 1] * .70 + P[q + 1] * .30 + .018, P[h + 2] * .70 + P[q + 2] * .30; d = min(d, smin(s, ell(x - mx, y - my, z - mz, .050 + g, .052 + g, .13), .04))
    return d
@njit(fastmath=True, cache=True)
def trunk(x, y, z, P, g):
    a, b, c = local(x, y, z, P, W0, CHEF); d = ell(a, b - .006, c - .205, .150 + g, .104 + g, .215 + g); d = smin(d, ell(a, b, c, .122 + g, .090 + g, .15 + g), .06)
    d = smin(d, min(limb(x, y, z, P, C7, SHR, .050 + g, .052 + g), limb(x, y, z, P, C7, SHL, .050 + g, .052 + g)), .06)
    d = smin(d, cap(a, b, c, -.10, .045, .30, .10, .045, .30, .055 + g, .055 + g), .06)                                   # shoulder blades: a back is not flat
    return smin(d, cap(x, y, z, P[C7], P[C7 + 1], P[C7 + 2], P[HED], P[HED + 1] + .012, P[HED + 2] - .07, .057 + g, .055 + g), .06)
@njit(fastmath=True, cache=True)
def arms(x, y, z, P, g):
    d = 1e9
    for s, e, w in ((SHR, ELR, WRR), (SHL, ELL, WRL)): d = min(d, smin(limb(x, y, z, P, s, e, .048 + g, .037 + g), limb(x, y, z, P, e, w, .038 + g, .026 + g), .03))
    return d
@njit(fastmath=True, cache=True)
def seat(y, z, P):
    """what they stand or sit on: a level floor, or the inside of a round window (CURV: one over its radius; its lowest point is at y = 0)"""
    if P[CURV] <= 1e-4: return z - P[FLOOR]
    R = 1 / P[CURV]; return R - math.hypot(y, z - P[FLOOR] - R)
@njit(fastmath=True, cache=True)
def mitten(x, y, z, P, w, o):
    """a hand as a sleeve feels it: one blunt shape, nothing a thread could catch on"""
    return cap(x, y, z, P[w], P[w + 1], P[w + 2], P[o] * 1.35 - P[w] * .35, P[o + 1] * 1.35 - P[w + 1] * .35, P[o + 2] * 1.35 - P[w + 2] * .35, .030, .042)
@njit(fastmath=True, cache=True)
def flesh(x, y, z, P, kind):
    """what cloth of a kind rests on. 0 trousers; 1 a jacket; 2 a scarf, on top of a jacket; 3 a hood, on top of everything; 4 a blanket"""
    if kind == 0:
        d = hips(x, y, z, P, .0)
        if z < 1e9: d = min(d, boots(x, y, z, P)[0])
        if P[LR] > 0: d = smin(d, limb(x, y, z, P, LUMP, LUMP2, .036 * P[LR], .030 * P[LR]), .03)
        return min(d, seat(y, z, P)) if y < P[PEL + 1] - .20 or P[CURV] <= 0 else d                                                 # nothing to fight over between a seat and the person on it
    g = 0. if kind == 1 else (.012 if kind < 4 else .022)
    d = min(trunk(x, y, z, P, g if kind != 3 else .024), arms(x, y, z, P, g)); d = min(d, min(mitten(x, y, z, P, WRR, HAR), mitten(x, y, z, P, WRL, HAL)) - g * .5)
    if kind == 1 or kind == 4: d = min(d, hips(x, y, z, P, .014 + g))
    if P[CURV] > 0: d = min(d, seat(y, z, P))
    if kind >= 2:
        X, Y, Z = to_head(x, y, z, P); q = ell(X, Y + .12, Z - .22, .80, .96, .88); q = smin(q, ell(X, Y - .30, Z + .42, .66, .66, .74), .2); d = min(d, q * SK)
    return d
