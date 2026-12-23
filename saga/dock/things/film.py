"""Things: B3, B5, B6 (the admiral's table: table.py), W1, W2 (Alison's hiding place and her rifle), A10 (the lock)."""
import crimson, old; old.use('alison/common')
import sys, math, numpy as np, cv2, burin, functools
from burin import Cam, light
from ease import sm, mix, two, keys
from clock import cue
import hand as HD, sign, table as TB
A_ = np.array; lerp = lambda a, b, u: A_(a, float) * (1 - u) + A_(b, float) * u
def unit(v): v = A_(v, float); return v / np.linalg.norm(v)
def rot(v, ax, a): v = A_(v, float); k = unit(ax); return v * math.cos(a) + np.cross(k, v) * math.sin(a) + k * (k @ v) * (1 - math.cos(a))
def ease_out(u, p=2.2): return 1 - (1 - min(max(u, 0.), 1.)) ** p

# ------------------------------------------------------------------ B3, B5: the table from above
ABOVE = Cam((-.03, -.38, 1.11), (-.03, .418, 0), 32)
SIGN = (.135, .255, .074)                                                                # where the wanted one turns: x, y and half its side, as shares of the picture's width and height (of the width)
KEYS = [light(0, (-.84, .10, .52), .98, 10), light(0, (.10, .98, .16), .95, 10, near=1e9), light(0, (.7, -.5, .5), .10, -1, near=1e9)]
def turning(t, rest=.85, go=.75):
    """the sign turns by halves and rests between: it is never edge-on for long"""
    u = t / (rest + go); n = math.floor(u); return math.pi * (n + sm(rest / (rest + go), 1., u - n))
def wanted(img, t, w, h, a=1., x=SIGN[0], y=SIGN[1], r=SIGN[2]): return sign.draw(img, x * w, y * h, r * w * .5, 13, 10, yaw=turning(t), a=a)
START = .118                                                                             # the head of a row
UPW = math.pi / 2; HELD = A_((0, -.036, .0660))                                        # her darts point away from her; and where she holds one: by its fin
SLOT = 1                                                                                 # hers to fill
BIG = dict(right=True, scale=1.34, thick=1.14)                                           # her hand
SIDE = {k: v.copy() for k, v in HD.FLAT.items()}; SIDE['spread'] = A_((1.5, 0, -1.2, -2.5)); SIDE['curl'] = A_(((9, 8, 6), (9, 8, 6), (9, 8, 6), (10, 9, 7)), float); SIDE['thumb'] = A_((60, -6, 44, -4, -10), float)      # fingers together, the thumb by itself
def laid(y, z=.040, x=-.112, up=0., shape=None, n=(0, -.66, -.75)):
    """her whole forearm, laid across the table like a ruler: the hand on its edge, thumb up, leaning a little over what it pushes, so that one sees its back, the four fingers and the thumb; the elbow at the right, and her bare arm going out of the picture. y: where; up: 0 lying, 1 lifted off"""
    e = A_((x + .420 + .05 * up, y - .020 - .07 * up, z + .012 + .06 * up)); at = A_((x + .05 * up, y, z + .16 * up)); return HD.pose(at=at, f=unit((-1, .03, -.05 - .25 * up)), n=n, shape=shape or SIDE, fore=e - at, forelen=np.linalg.norm(e - at) / BIG['scale'], **BIG), (e, e + A_((.26, -.44, .13)), .050)
def missing(img, x, y, w, h, a=.0345, b=.0320, l=.50, wd=.0100):
    """four white corners on the glass round an empty place, as round the wanted one"""
    for sx in (-1, 1):
        for sy in (-1, 1):
            for p in (((a, b), (a * (1 - l), b), (a * (1 - l), b - wd), (a, b - wd)), ((a, b), (a, b * (1 - l)), (a - wd, b * (1 - l)), (a - wd, b))): cv2.fillPoly(img, [np.round(A_([TB.proj(ABOVE, (x + sx * u, y + sy * v, .001), w, h) for u, v in p]) * 16).astype(np.int32)], tuple(map(float, burin.LIN[10])), cv2.LINE_8, 4)
def B3(t, W, H):
    t = two(t); pw, sd = cue('pawn'), cue('sends'); u = t - sd; push = .092 * ease_out(u / .24, 1.6) if u > 0 else 0.
    run = lambda k: START + push + max(u - .16, 0.) * .345
    pcs = []; lines = []
    for k, x in enumerate(TB.LANES):
        if k == SLOT and t < pw: continue
        y = run(k); pcs.append((TB.DART, x, y, 0, UPW, 1.))
        if u > 0: lines.append((x, START, y - .012, 10, 5.))
    gx, gy = TB.box_at(*TB.GAP)[:2]; g0 = sd + .16 + (gy - .222 - START - .092) / .345                                             # just before their light comes to the place where nothing stands
    S = np.full((TB.NX, TB.NY), .86); Y = TB.Y0 + np.arange(TB.NY) * TB.DY
    if u > 0:
        for k in range(TB.NL): d = run(k) - Y; S[2 * k] = S[2 * k + 1] = np.where(d > -.034, .26, np.where(d > -.102, 1.6, np.where(d > -.170, 1.2, .86)))      # their lamps light what is before them; where they have been it is dark
        if t >= g0: near = ((A_([TB.col(i) for i in range(TB.NX)])[:, None] - gx) / .10) ** 2 + ((Y - gy) / .08) ** 2 < 1; S[near & (S < 1.5)] = .26      # round the empty place it goes dark first: the bracket is the last thing that is lit
    hands = []; arm = None; x0 = TB.LANES[SLOT]
    if t < 2.35:                                                                         # she sets the last one down
        a = sm(-.1, 1.15, t); b = sm(1.25, pw, t); out = sm(pw + .16, pw + .72, t); open_ = sm(pw + .06, pw + .26, t)
        tip = lerp((x0 + .16, -.20, .17), (x0, START - .028, .112), a); tip = lerp(tip, A_((x0, START, 0)) + HELD, b); tip = lerp(tip, (x0 + .20, -.36, .15), out); f = unit((-.30, .62, -.72)); n = unit((-.62, -.50, -.60)); sh = HD.blend(HD.PINCH, HD.RELAXED, .8 * open_)
        k = dict(f=f, n=n, shape=sh, fore=(.42, -.86, .30), forelen=.60, **BIG); P = HD.pose(at=(0, 0, 0), **k); g = (HD.where(P, 4, 'pad') + HD.where(P, 1, 'pad')) * .5; hands.append(HD.pose(at=tip - g, **k))
        if t < pw: q = .80 * (1 - sm(1.18, pw - .04, t)); pcs.append((TB.DART, *(tip - rot(HELD, (0, 0, 1), q)), UPW + q, 1.))      # she brings it turned to the left, so that its nose is seen beside her fingers, and turns it into line as she sets it down
    if t > 2.3: a = sm(2.35, 3.05, t); h, arm = laid(START - .062 + push - .12 * (1 - a) - .012 * sm(sd + .5, sd + 1.3, t), x=-.112 + .25 * (1 - a), up=1 - a); hands.append(h)
    def over(img, Z, M, w, h):
        if 0 <= t - g0 < 8 / 24: k = (2.1, 1.5, 1.25, 1.25)[min(int((t - g0) * 12 + .01), 3)]; missing(img, gx, gy, w, h, .040 * k, .035 * k)      # the four corners close on it
        return wanted(img, t + .55, w, h)                                                # (it faces us when she sends them, and while the empty place is marked: this one, and it is not there)
    return TB.shot(ABOVE, W, H, pcs, hands, KEYS, S, None, lines, over=over, arm=arm, pale=.30)
def B5(t, W, H):
    t = two(t); q, fi = cue('rows_dark'), cue('fist'); Y = np.arange(TB.NY); n = (t - q) / (1.50 - q) * (TB.NY + 1); S = np.full((TB.NX, TB.NY), .86); S[:, Y < n] = 0.; S[:, (Y >= n) & (Y < n + 1)] = .45
    e = TB.Y0 + (TB.NY - .15) * TB.DY; pcs = [(TB.DART, x, e, 0, UPW, 1.) for x in TB.LANES]; c = sm(fi, fi + .30, t); sh = HD.blend(HD.FLAT, HD.FIST, c)
    at = A_((-.165, .215, .032 + .022 * c)); h = HD.pose(at=at, f=unit((-.16, .98, .04 * c)), n=unit(lerp((0, 0, -1), (-.92, 0, -.42), c)), shape=sh, fore=(.30, -.95, .08), forelen=.70, press=None if c > .02 else .0205, **BIG); red = turning(t); face = abs(math.cos(red))
    L = KEYS + [light(1, (-.47, .56, .16), 1.1 * (.35 + .65 * face) * sm(q, 1.45, t), 13, .34, near=1e9)]
    gone = sm(1.22, 1.55, t); pcs = pcs if gone < .93 else []
    def tone(M, T, K, X, Y): b = M == TB.PIECE; T[b] *= 1 - gone
    return TB.shot(ABOVE, W, H, pcs, [h], L, S, None, [(x, START, e - .012, 10 if n < 3 else 8 if n < 9 else 1, 5.) for x in TB.LANES] if n < TB.NY else (), tone=tone, over=lambda img, Z, M, w, h_: wanted(img, t, w, h_))
# ------------------------------------------------------------------ B6: the same table, from low down
LOW = Cam((-.80, -.50, .56), (.06, .70, .035), 31)
STN = A_((.21, 1.16, .165))                                                              # where the station turns on the table
def B6(t, W, H):
    """heavy pieces, and slowly: two complete rows go the length of the table, swords before, coffins behind, and close round the small thing with three arms, every head toward it. We go in after them"""
    g, c = cue('domes_go'), cue('closed_in'); t = two(t) if t < g or t > c + .54 else t; a = sm(.30, 1.15, t); u = keys(t, (g, 0.), (g + .45, .10), (c - .35, .90), (c, 1.)) if t > g else 0.; pcs = []; N = 9; up = STN * (1, 1, 0)
    for i in range(N):                                                                   # five coffins with a cross on the lid, four black swords
        s = (i - 4) / 4; sw = i % 2; p0 = A_((-.34 + .70 * (s * .5 + .5), .350 if sw else .185, 0)); an = math.radians(-92 + 128 * s); p1 = up + (.255 if sw else .250) * A_((math.cos(an), math.sin(an), 0)); m = up + (.56 * s - .03, -.36, 0); p = p0 * (1 - u) ** 2 + 2 * u * (1 - u) * m + p1 * u ** 2
        v = 2 * (1 - u) * (m - p0) + 2 * u * (p1 - m); wa = UPW * (1 - sm(0, .15, u)) + math.atan2(v[1], v[0]) * sm(0, .15, u); wb = math.atan2(STN[1] - p[1], STN[0] - p[0]); wb += 2 * math.pi * round((wa - wb) / (2 * math.pi)); k = sm(.55, .97, u); pcs.append((TB.SWORD if sw else TB.COFFIN, *p[:2], 0., wa * (1 - k) + wb * k, 1.))
    y = .185 - .165 + (.44 * min(u / .5, 1.) if u > 0 else 0) - .30 * (1 - a) - .36 * sm(.50, .85, u); h, arm = laid(y, z=.046, x=-.150 + .2 * (1 - a), up=1 - a); q = sm(g + .2, c + .5, t); cam = Cam(lerp((-.80, -.50, .56), (-.44, .30, .50), q), lerp((.06, .70, .035), (.17, 1.07, .075), q), 31)
    L = [light(0, (-.80, .30, .52), 1.0, 10, near=1e9), light(0, (.25, .95, .22), .80, 10, near=1e9), light(1, tuple(STN + (0, -.02, .02)), .9, 10, .20)]
    return TB.shot(cam, W, H, pcs, [h], L, None, (*STN, -math.radians(26) * t + .5, .150, .22), (), arm=arm, far=4., side=(-.30, .80, .52), soft=.95, top=.50)
# ------------------------------------------------------------------ W1, W2: her hiding place, from inside; and the rifle
import bits as B, niche, arms, crew5 as CR, jacket as JK
from bits import part, NI
U = (0, 0, 1)
for k_, r_ in {niche.PLATE: [0, 1, 2, 3, 8, 9], niche.PANEL: [0, 1, 2, 3, 8, 9], niche.SCREW: [0, 1, 2, 8, 9, 10], niche.WALL: [0, 1, 2, 3, 8], niche.HOLE: [0, 0, 1, 2, 3, 8]}.items(): B.ramp(NI + k_, r_, 0 if k_ != niche.WALL else 1)
def cuff(P, a=.045, off=.095, L=.26, folds=.0035):
    """her sleeve: a stiff cuff with a steel edge, and folds behind it"""
    f = P[16] * P[3:6] + P[17] * P[6:9] + P[18] * P[9:12]; at = lambda q: P[0:3] + f * q; up = (0, .1, 1) if abs(f[2]) < .9 else (1, 0, 0)
    return [part(B.LIMB, at(off + .05 + L), f, up, 1, a * .92, a * 1.02, L, folds, m=B.LEATHER), part(B.TUBE, at(off + .022), f, up, 1, a * 1.10, .026, .004, m=B.LEATHER), part(B.TORUS, at(off - .004), f, up, 1, a * 1.04, .0050, m=B.TRIM)]
def star(img, p, r, reg=10, wd=1.):
    """one hard glint: four thin points"""
    h, w = img.shape[:2]
    if r < 2: return img
    for a, k in ((0, 1.), (math.pi / 2, .62)):
        d = A_((math.cos(a), math.sin(a))) * r * k; e = A_((-math.sin(a), math.cos(a))) * max(r * .030, 1.) * wd; cv2.fillPoly(img, [np.int32([p - d, p + e, p + d, p - e])], tuple(map(float, burin.LIN[reg])))
    return img
def head5(M, T, F, K, Z, cam, at, p, **kw):
    """Alison's real face in a picture of bits.py"""
    import act5; old_ = dict(act5.SLOT)
    try:
        act5.SLOT.update(alison=176); R_, N_, O_ = act5.tables(); B.RA[176:192], B.NR[176:192], B.OWN[176:192] = R_[176:192], N_[176:192], O_[176:192]; act5.put(M, T, F, K, Z, cam, 'alison', at, act5.pose(**p), **kw)
    finally: act5.SLOT.clear(); act5.SLOT.update(old_)
# her right hand over the top of the closed rifle, four fingers down the side that looks at us, the thumb on hers. In the rifle's own axes; every finger was fitted to it (nothing of it is more than half a millimetre inside)
OVER = dict(at=A_((.108, -.092, .147)), f=rot((0, 1, 0), U, math.radians(8)), n=A_((0, 0, -1.)), shape=HD.shape((2.7, -.7, -3.1, -7.2), ((23.2, 66.3, 6.), (34.5, 64.3, -2.9), (26.9, 66.9, 2.3), (8.3, 60.3, 18.2)), (47.9, 15.6, -18.5, 4.1, -29.1)))
OPEN = {k: v.copy() for k, v in OVER['shape'].items()}; OPEN['curl'] = A_(((4, 14, 8), (6, 15, 8), (5, 15, 8), (0, 16, 10)), float); OPEN['thumb'] = A_((24, 14, 8, 10, 12), float)
def axes(f, n): f = unit(f); n = A_(n, float); n = unit(n - f * (n @ f)); return A_([np.cross(f, n), f, n])
def way(ts, ps, t):
    """a smooth way through points: (time, place)"""
    ts, ps = A_(ts, float), A_(ps, float); i = int(np.clip(np.searchsorted(ts, t) - 1, 0, len(ts) - 2)); h = ts[i + 1] - ts[i]; u = min(max((t - ts[i]) / h, 0.), 1.); m = np.zeros_like(ps)
    for k in range(1, len(ts) - 1): m[k] = (ps[k + 1] - ps[k - 1]) / (ts[k + 1] - ts[k - 1])
    return (2 * u ** 3 - 3 * u * u + 1) * ps[i] + (u ** 3 - 2 * u * u + u) * h * m[i] + (3 * u * u - 2 * u ** 3) * ps[i + 1] + (u ** 3 - u * u) * h * m[i + 1]
def taking(tt):
    """what moves in W1: the tag, the rifle, her hand and the body behind it. The hand: in; stops a finger's breadth before the tag; under it, so that its back sets the tag turning; over the case; closes; takes it away"""
    op, sp, tk = cue('plate_open'), cue('tag_spins'), cue('takes_rifle'); near = lambda a, b: sm(a, b, tt)
    rest = A_([.058, .105, .092]); v = max(tt - sp, 0.); an = .5 * tt + 2 * math.pi * 1.9 * (1 - math.exp(-v * 1.15)); fw = unit((-.88, .10, .22)); up = rot((.10, -.95, .10), fw, .25 + an); tp = rest + A_([.004, .026, .024]) * (1 - math.exp(-v * 4)); T_ = part(B.TAG, tp, fw, up, 1.45)
    # the rifle: straight back until it is out of the hole, then with her, down at her side
    a, b = near(tk + .10, tk + .50), near(tk + .36, tk + .86); gp = A_([-.045, .215 - .305 * a, -.108]) + b * A_((.50, -.30, -.46)); fr = rot((1, 0, 0), U, -.70 * b); rf = part(B.RIFLE, gp, fr, U, 1., 0.); RX = A_([fr, np.cross(U, fr), U])
    on = lambda q: gp + A_(q, float) @ RX
    al = unit((-.86, .42, .02)); hv = HD.on_sheet(rest - al * .010, (.25, -.95, .15), al, right=True, shape=HD.blend(HD.PINCH, HD.RELAXED, .42)); hv = dict(at=hv['at'] + A_([.034, -.040, -.012]), f=hv['f'], n=hv['n'], shape=hv['shape']); H0 = axes(hv['f'], hv['n']); HO = axes(OVER['f'] @ RX, OVER['n'] @ RX)
    tip = hv['at'] + hv['f'] * .125; H0 = A_([rot(q, U, -.085) for q in H0]); hv['at'] = tip + rot(hv['at'] - tip, U, -.085)      # (turned a little about the fingertips: the heel of her hand is clear of the edge of the hole)
    far_ = hv['at'] + A_([.16, -.42, -.10]); t0, t1, t2, t3, t4 = sp - .24, sp, sp + .20, sp + .38, tk - .02
    if tt < t0: at = lerp(far_, hv['at'], near(op + .22, 1.12)); X = H0; sh = hv['shape']
    elif tt < t4: at = way((t0, t1, t2, t3, t4), (hv['at'], (.150, .004, .052), (.092, .060, .060), on(OVER['at'] + (.004, .002, .017)), on(OVER['at'])), tt) + A_(U) * .012 * math.sin(math.pi * near(t3 - .06, t4 + .02)); X = CR.slerp(H0, HO, near(t0, t3 - .17)); sh = HD.blend(HD.blend(hv['shape'], OPEN, near(t0, t2 - .04)), OVER['shape'], near(t3 - .02, t4))
    else: at = on(OVER['at']); X = HO; sh = OVER['shape']
    leaves = near(tk + .22, tk + .95); head = A_((-.052, -.300, .112)) + leaves * A_((.46, -.24, -.03)); yaw = 32 * near(tk + .16, tk + .74); p = JK.body(head, yaw, hand=at, elbow=lerp((1., -.30, -.30), (.45, -.45, -1.), near(t0, t2) - near(tk + .10, tk + .40))); e = JK.elbow(p); P = HD.pose(at=at, f=X[1], n=X[2], shape=sh, right=True, fore=e - at, forelen=.16)
    return dict(tag=T_, rifle=rf, P=P, p=p, head=head, yaw=yaw, leaves=leaves, gp=gp, at=at)
def W1(t, W, H):
    """from far inside: a dark box, the lit opening at its end, her in it; the rifle across it, and her friend's blank tag still turning where she left it. Her hand goes in, stops before the tag, passes under it (its back sets it turning), and closes over the top of the rifle"""
    tt = two(t); op, sp, tk = cue('plate_open'), cue('tag_spins'), cue('takes_rifle'); near = lambda a, b: sm(a, b, tt); o = near(op, op + .30)
    if o < .01: return np.zeros((H, W, 3), np.uint8)                                     # shut: black, and nothing to work out
    s = taking(tt); P, p, head, yaw, leaves = s['P'], s['p'], s['head'], s['yaw'], s['leaves']; rest = A_([.058, .105, .092])
    Q = niche.state(pose=((.46 * o, -.028 * min(o * 6, 1), 0), (1, 0, 0), U), plate=1, screws=0, ion=0, plasma=0, rifle=0, baton=0, straps=(0, 0, 0, 0), t=tt); cam = Cam((.030, .80, .085), (.0, -.10, .006), 38)
    L = [light(1, (-.42, -.85, .62), 3.6, 15, .9), light(1, (.10, -.75, .20), 2.4 * o, -1, .75), light(1, (.05, .42, .14), .9 * o, -1, .22, near=1e9)]
    def tone(M, T, K, Z):
        far_w = Z > .84; T[far_w & (M >= NI)] *= .30; k = (M == NI + niche.WALL) & ~far_w; T[k] *= .62; k = (M >= 0) & (M < 5); T[k] = np.minimum(T[k] * 2.2 + .10, .86); M[M == NI + niche.SCRATCH] = NI + niche.PANEL; k = M == 18; T[k] = np.maximum(T[k], .985 * min(1., o * 1.8))
        k = (K == 15) & ~far_w & (M >= NI); T[k] *= .60; K[k] = -1
    eye = keys(tt, (0, 0.), (sp - .30, 0.), (sp - .12, 1.), (tk + .30, 1.), (tk + .42, 2.)); sp_ = [rest, s['gp'] + (.03, 0, .10), A_((1.6, -.2, .1))]; i = min(int(eye), 1); gz = lerp(sp_[i], sp_[i + 1], eye - i)
    def heads(M, T, F, K, Z):
        JK.wear(M, T, F, K, Z, cam, p, [light(0, (-.45, .62, .50), .34 * o, -1), light(1, (-.42, -.85, .62), 3.6 * o, 15, .9, skip=-2), light(0, (.75, -.40, .10), .42 * o, -1, skip=-2)])
        head5(M, T, F, K, Z, cam, head, dict(gaze=tuple(gz), lid=.90 - .10 * near(1.0, 1.3), yaw=5 - 9 * near(sp - .2, sp + .1) - 34 * leaves, pitch=-3 - 5 * near(sp - .2, sp + .1), roll=-4 + 2 * near(1., 1.4), browin=1.4 * near(.9, 1.2) * (1 - near(sp - .1, sp + .2)), corner=0., press=.15, time=tt, body=-yaw), facing=(0, 1, 0), key=(-.45, .62, .50), kp=1.0 * o, fill=(.75, -.40, .1), fp=.42 * o, amb=.13, rim=((-.80, -.55, .20), .95 * o, 15), stub=CR.STUB)
    return B.shoot(cam, [part(B.NICHE, (0, 0, 0), a=1.), s['tag'], s['rifle'], *cuff(P)[1:]], [(0, P)], L, W, H, 2, .05 * o, f=420., tone=tone, place=Q, heads=heads)
CLICKS = ('click1', 'click2', 'click3', 'click4')
JOINT = ((-.125, .02, .060), (.215, .02, .082), (.50, .02, .082), (.03, .016, .140))         # where each click glints, in the rifle's own axes
def W2(t, W, H):
    """black; the rifle comes a little toward us, so that it is near enough to have three sides"""
    tt = two(t); c = [cue(n) for n in CLICKS]; k = sum(sm(a - .10, a, tt) * .999 for a in c); k = k + .01 if k > 3.9 else k; on = sm(c[3] + .10, c[3] + .30, tt); kick = sum(math.exp(-(tt - a) * 15) for a in c if tt >= a)
    fw = unit((-1, -.50, .035)); up = unit(np.cross(np.cross(fw, (0, .10, 1)), fw)); at = A_([.065, .0, -.045 + .008 * kick]); rf = part(B.RIFLE, at, fw, up, 1., k); lx = lambda q: at + fw * q[0] + np.cross(up, fw) * q[1] + up * q[2]
    kw = HD.on_bar(lx((-.0, 0, -.008)), unit(up - fw * -.34), unit(np.cross(up, fw) * -.35 + fw * .94), r=.0175, right=True); P = HD.pose(at=kw['at'], f=kw['f'], n=kw['n'], shape=kw['shape'], right=True, fore=(.62, .10, -.78), forelen=.26); hit = max([math.exp(-(tt - a) * 9) for a in c if tt >= a] or [0.])
    L = [light(0, (.12, -.66, .74), .70 + .34 * hit, 10), light(0, (-.10, .55, .83), .34 + .25 * hit, 10, near=1e9), light(0, (-.92, .25, .10), .40, 10), light(1, tuple(lx((.06, -.13, .10))), 1.0 * on, 12, .16, near=1e9)]; cam = Cam((-.185, -1.20, .160), (-.185, 0, .022), 35.5)
    def tone(M, T, K, Z): k = (M == B.LEATHER) | (M == B.TRIM); T[k] = T[k] * np.where(M[k] == B.TRIM, .8, .40); k = (M >= 0) & (M < 5); T[k] *= .58
    def over(im, Z, M, w, h):
        for a, j in zip(c, JOINT):
            if 0 <= tt - a < .24: star(im, B.proj(cam, lx(j), w, h), w * .105 * (1 - (tt - a) / .26), 10)
        return im
    return B.shoot(cam, [rf, *cuff(P)], [(0, P)], L, W, H, 2, .03, f=420., over=over, tone=tone)
# ------------------------------------------------------------------ W3, F4: what the ship saw. One frame, two hands
import slip as SL, plate5 as P5, seen as SE
E_ = P5.ONE
ONE_ = HD.shape((2.5, 0, -2, -4), ((9, 14, 2), (58, 84, 42), (64, 90, 46), (68, 90, 46)), (30, 44, 6, 30, 34))                  # one finger out, the others loosely closed
LONG = HD.shape((3, 0, -3, -7), ((8, 20, 10), (42, 52, 30), (50, 56, 32), (54, 58, 32)), (34, 24, 6, 14, 16))
def W3(t, W, H):
    """she wipes one picture out of the row, as one wipes a crumb off a table"""
    tt = two(t); on, wi = cue('finger_on'), cue('wiped'); u = min(max((tt - on - .10) / (wi - on - .10), 0.), 1.); w = .4 * u + .6 * sm(0, 1, u); x0 = SL.HOLE - .5 * E_
    a, b = sm(on - .46, on, tt), sm(wi + .42, wi + .92, tt); x = x0 + P5.edge(w) * E_; at = lerp((x0 + 2.35 * E_, -.030, .060), (x, .005, 0.), a) + b * A_((1.7 * E_, -.045, .050)) + A_((0, .010, .012)) * math.sin(math.pi * a) * (a < 1); P = None
    if 0 < a and b < 1: P = SL.touch(at, unit((-.42 - .05 * u, .44, .80)), unit((-.40, .74, -.50)), ONE_, fore=unit((.52 + .08 * u, -.30, -.80)), right=True, scale=.93, thick=.84, forelen=.2)
    up = min(max((tt - cue('whose')) / .42, 0.), 1.)                                             # and in the dark glass that is left stands she herself
    def glass(bw, bh):
        im = SE.hers(bw // 2 * 2, bh // 2 * 2, tt, sm(cue('whose') + .92, cue('whose') + 1.05, tt), 2, W * 2); y = np.arange(im.shape[0], dtype=np.float32) / (6.6 * 2 * W / 1920); q = np.clip((max(up * 1.5 - .42, 0.) - np.abs(y - np.floor(y) - .5) * 2) * 3.3 * W / 960 + .5, 0, 1)[:, None] * (up > .3) * np.ones((1, im.shape[1]), np.float32); red = (np.abs(im - burin.LIN[13]).sum(2) < .02) * min(up * 3.2, 1.); return im, np.maximum(q, red)
    return SL.shot(W, H, P, SL.HERS, wiped=w if tt > on + .10 else 0., s=tt + .6, key=.42, fill=.60, glass=glass if up > 0 else None)
def F4(t, W, H):
    """another hand goes along the same row: a woman; a piece that is gone; nobody. And who is standing in the dark of it. (Ten frames of nothing but the row: the teeth of D7 before it have the same gap)"""
    tt = two(t); ru, ho, se, ou = (cue(n) for n in ('finger_runs', 'at_the_hole', 'sees_her', 'plate_out')); M_ = P5.middle; h_ = (SL.HOLE - .455 * E_, -.0190)
    K_ = [(0., -.135, -.030), (ru - .10, -.135, -.030), (ru + .06, M_(1) + .28 * E_, -.0185), (ru + .20, M_(1) + .28 * E_, -.0185), (ru + .44, M_(2) - .30 * E_, -.0190), (ho - .44, M_(2) - .30 * E_, -.0190), (ho, *h_), (ho + .20, *h_), (ho + .36, M_(4) - .03 * E_, -.0185), (ho + .56, M_(4) - .03 * E_, -.0185), (ho + .76, *h_), (ou - .34, *h_), (ou - .02, -.165, -.030)]
    i = max(k for k, q in enumerate(K_) if q[0] <= tt); q0, q1 = K_[i], K_[min(i + 1, len(K_) - 1)]; v = sm(q0[0], q1[0], tt) if q1[0] > q0[0] else 0.; x, z = q0[1] * (1 - v) + q1[1] * v, q0[2] * (1 - v) + q1[2] * v; goes = i >= len(K_) - 2; off = .020 * v if goes else .004 * math.sin(math.pi * v) + .020 * sm(ru + .06, ru - .10, tt); caught = sm(se + .84, se + .92, tt) * sm(ou - .02, ou - .30, tt); off += .006 * caught; x -= .007 * caught
    d = -.5 * 1.25 * max(tt - ou, 0.) ** 2; lit = [.50 + .46 * g for g in (0., sm(ru - .02, ru + .06, tt) * sm(ru + .32, ru + .20, tt), sm(ru + .32, ru + .44, tt) * sm(ho - .18, ho - .34, tt), 0., sm(ho + .26, ho + .36, tt) * sm(ho + .70, ho + .58, tt))]
    P = SL.touch((x + d, z, off), unit((.80, .37, .47)), unit((-.30, .42, -.86)), LONG, fore=unit((-.985, -.12, -.06)), right=False, scale=1.02, thick=.94, forelen=.3) if tt > ru - .10 else None; up = min(max((tt - se + .24) / .28, 0.), 1.); tu = sm(se + .48, se + .80, tt)
    def glass(bw, bh):                                                                   # as when one's eye finds it: first her hair, then the rest, line by line
        im = SE.seen(bw // 2 * 2, bh // 2 * 2, tu, tt, 2, W * 2); y = np.arange(im.shape[0], dtype=np.float32) / (6.6 * 2 * W / 1920); q = np.clip((max(up * 1.5 - .42, 0.) - np.abs(y - np.floor(y) - .5) * 2) * 3.3 * W / 960 + .5, 0, 1)[:, None] * (up > .3) * np.ones((1, im.shape[1]), np.float32); red = (np.abs(im - burin.LIN[13]).sum(2) < .02) * min(up * 3.2, 1.); return im, np.maximum(q, red)
    return SL.shot(W, H, P, SL.THEIRS, wiped=1., lit=lit, off=(d, 0.), glass=glass if up > 0 else None)
# ------------------------------------------------------------------ A10: the empty hook, again
import lock as LK
CX_ = -.10                                                                               # the middle of the picture; it is WIDE_ metres wide at the wall, and laid out as K1 is: hook at .66 .43, its shadow at .53 .30, the head at .80
WIDE_, MIDZ, LOW_ = 2.20, 1.50, -.245                                                   # (LOW_: her floor. It is not in the picture; her head has to be where the keeper's is)
HOME = A_((CX_ + .315, .10, MIDZ + .095)); POOL = A_((CX_ + .000, MIDZ + .215))                                                      # the round pool of her light on the wall
def A10(t, W, H):
    """a mask with a small lamp at the mouth; the hook lifted into that light, and its big shadow on the wall; then the door"""
    tt = two(t); mk, hu, go = cue('mask_on'), cue('hook_up'), cue('goes'); near = lambda a, b: sm(a, b, tt); on = near(mk - .50, mk); up = near(hu - .70, hu); g = max(tt - go, 0.); off = 1 - math.exp(-g * 2.0) if g > 0 else 0.; door = near(hu + .95, go - .05)
    X0 = CX_ + .715; tl = .58 * near(go - .22, go + .25) + .42 * near(go + .45, go + 1.0); A = LK.frame((-1, -.30 + .75 * tl, 0), (-.60 * tl, .12 * tl, 1)); fw, rt, uu = A[1], A[0], A[2]
    k_ = near(go - .12, go + .32); v_ = min(max(tt - go - .24, 0.) / .86, 1.); v_ = 1 - (1 - v_ * v_ * 1.05 / (v_ + .05)) ** 1.4; T0 = A_((X0, -.10, LOW_)) + uu * 1.25      # her way out, of a point in her chest: along the wall to the door, then straight out through it. (A straight line went through the wall; further left her head leaves the picture, further right her elbow is in the frame)
    T_ = lerp(T0, (-.77, -.15, T0[2]), k_) + A_((-.233 * near(go + .45, go + 1.1), 2.62 * v_, 0)); T_[2] = lerp(T0[2], 1.052, near(go, go + 1.1)); at = T_ - uu * 1.25 + fw * .058; own = lambda p: A @ (A_(p, float) - at)
    pinw = lerp(HOME + (.10, -.05, -.62), HOME, up) if k_ <= 0 else T_ + lerp(HOME - T0, (-.105, .027, .700), k_)
    mouth = A_((0, .165, 1.560)); chest = A_((.0, .32, 1.30)); hm = lerp(chest, mouth, on); away_ = near(mk + .16, mk + .62)
    hr = lerp(own(pinw - fw * .080 + uu * .012), hm + (.060, -.012, -.02), 1 - away_) if tt > mk else hm + (.060, -.012, -.02); hl = lerp(hm + (-.060, -.012, -.02), (-.13, .20, 1.03), near(mk + .20, mk + .72)); hl = lerp(hl, (-.30, -.02, 1.02), near(hu - .55, hu - .05)); hl = lerp(hl, (-.44, -.22, 1.20), min(g * 2, 1))
    eyes = keys(tt, (0, 0.), (.30, 0.), (.52, 1.), (mk + .1, 1.), (mk + .35, 2.), (hu - .45, 2.), (hu - .2, 3.), (3.45, 3.), (3.70, 4.)); spots = [A_((-3., -1.2, 1.30)), at + fw * .3 + uu * 1.2, at + fw * .3 + uu * .95, A_((CX_ - .25, -.42, MIDZ + .10)), A_((-3., -1.0, 1.42))]; i = min(int(eyes), 3); gz = lerp(spots[i], spots[i + 1], eyes - i)
    p = LK.pose('alison', at=at, A=A, handr=tuple(hr), handl=tuple(hl), elbr=(.7, .1, -1.), elbl=(-.9, .1, -.8), curlr=.95, curll=.65, fr=None if tt < mk + .3 else (0, 1, .12), nr=None if tt < mk + .3 else (-.1, .15, -1), look=tuple(at + A_((-1.0, -.78 + .75 * tl, LOW_ + 1.62 - .10 * near(.3, .55) + .12 * near(mk, mk + .3)))), turnmax=80, act=dict(gaze=tuple(gz), part=1.2 * (1 - on), lid=.92), hips=(0, 0, 0), footr=(.10, .10 * off, .0, 12, 30 * off), footl=(-.10, -.25 * off, .06 * off, 12, 50 * off), kneer=(.15, 1, 0), kneel=(-.15, 1, 0))
    # the hook swings; when she goes it trails behind her: to the right, and clear of her hair
    swing = .17 * math.sin((tt - hu) * 3.3 + .7) * math.exp(-max(tt - hu, 0) * .45) if tt > hu else .17 * math.sin(.7) + .30 * (1 - up); upv = unit((math.sin(swing) - .52 * near(go - .04, go + .16), 0, math.cos(swing))); side = unit(np.cross((0, 1., 0), upv)); X = p['handR']; pin = X[0] + (X[1][1] * .082 + X[1][2] * .022) * p['s'] if tt > mk + .62 else pinw * 0 + (9, 9, 9)
    hd, Hx, sc = p['H'], p['Hx'], p['s']; e_ = hd + Hx[1] * .070 * sc; m1 = e_ + (Hx[1] * .012 - Hx[2] * .056) * sc; mid = (p['handR'][0] + p['handL'][0]) / 2; m0 = mid + Hx[1] * .02 + Hx[2] * .03; mp = m1 if tt >= mk - .02 else lerp(m0, m1, near(mk - .20, mk)); worn = 1. if tt >= mk - .02 else 0.; lit = near(mk, mk + .10)
    room = [*pin, *upv, *side, LK.HS, *mp, *Hx[0], *Hx[1], *Hx[2], worn + (lit > .5), door]; cam = Cam((CX_, -5.0, MIDZ), (CX_, 0, MIDZ), 36 * 5.46 / WIDE_); lp = mp + Hx[1] * .058 * sc
    L = [light(1, tuple(lp + A_((-.06, 0, 0))), .55 * lit, 12, .34, near=.09), light(0, (-.80, -.52, .32), .62 + .10 * door, -1), light(0, (.75, .10, .55), .50, -1), light(1, (CX_ - 1.35, 4.6, 2.3), 5.2 * door, -1, 3.4)]
    def sky(M, T, F, K, Z, cam):
        h, w = M.shape; b = M < 0; T_, F_ = LK.tunnel(cam, w, h, tt, 1.); M[b] = LK.OUT; T[b] = np.clip(T_[b], 0, .97) * max(door, .62); F[b] = F_[b]; K[b] = -1
        k = M == LK.HOOK; T[k] = np.minimum(T[k] * 1.5 + .16 + .10 * lit + .45 * off, .97); k = M == LK.MASK; T[k] = np.minimum(T[k] * (1 - .3 * off) + .42 * off, .97); T[M == LK.MLAMP] = .62
        LK.thrown(M, T, F, K, Z, cam.row(), pin if k_ <= 0 else A_((pin[0], HOME[1], pin[2])), upv, side, lit * (1 - .55 * door) * (1 - near(go - .05, go + .30)), POOL, .405, HOME)
    def over(img, Z, cam):
        LK.rope(img, Z, cam, p['pelvis'] + p['Px'][2] * .06 * sc - p['Px'][1] * .02 + p['Px'][0] * -.10, tt, near(mk + .60, mk + .80), g, off, W, (CX_ + 1.4, .30, 1.12))
    return LK.shot(cam, LK.pack([p], room), L, p, W, H, tt, (-.80, -.55, .35), [((.8, .1, .5), .8, 8, .5)], sky, over)
B3.on = B5.on = W1.on = W2.on = W3.on = F4.on = A10.on = 2                                   # (B6 not: its camera moves, on ones)
