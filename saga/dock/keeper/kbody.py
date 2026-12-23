"""(Copied from saga/shift/lamps/keeper.py; new: `end`, `slats`.)  The keeper of the lamps. A wide pale plate, worn and a little domed, with a shuttered lamp where a mouth would be; round it a quilted hood, under it a big scarf of undyed wool with a stripe or two, a loose grey smock with the
sleeves pushed up, thick bare hands. Nothing orange: what turns orange on them, turns orange because they speak. A head shorter than the Anarchist, round, old in how they stand. There are no eyes: it is all in the tilt of the plate, the light, and the hands. One chip is out of the plate's edge, on their left.

    P = keeper(yaw..)      see its docstring; local axes as in props.stance (x their right, y the way they face, z up), at SIZE times life
    trace_keeper           the tracer; RAMPS, LIT(v) for the printer; mouth_of(P, at, yaw) -> where the light comes out, which way, which way is up"""
from kbase import *
from props import _ik
import hand as HN
from hand import hand, hand_phase
SIZE = .885
SMOCK, SCARF, HOOD, PLATE, FRAME, SLAT, MLIT, EDGE, BELT, STRIPE, FORE, MCORE, HR0, HL0 = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 17
PEL, CHE, SHR, SHL, ELR, ELL, WRR, WRL, HED, HX, HF, HU, OPT, OPN = 0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 37
HNR = 50; HNL = HNR + HN.N; END = HNL + HN.N; SL = END + 1; NP = SL + 4                                        # END: 1 the scarf's end hangs in front, 0 it is somewhere else (krib.py); SL: how far each of the four slats is open, from the top one down
PA, PB, PZ = .152, .121, .008                                                                             # the plate: half as wide, half as high, its middle above the head's
def keeper(lean=9., bend=0., twist=0., sway=0., hips=.015, look=(0., 0., 0.), hd=(0., 0., 0.), handr=None, handl=None, poler=(.75, -.8, -.35), polel=(-.75, -.8, -.35), breath=0., hands=True, open=0., slats=None, end=1., pushl=(0., 0., 0.), longl=1.):
    """look: turn to their left, nod up, tilt (left ear up), degrees; hd: the head moved, metres. handr, handl: keywords for hand.pose in the keeper's own axes ('at' is the wrist); breath 0..1; open: the shutter in the plate, 0 shut and black .. 1 they speak
    pushl, longl: for a left hand that reaches far (K1): its shoulder moved (right, forward, up), metres; its arm so much longer"""
    R = math.radians; P = np.zeros(NP); pel = np.array([sway, 0., .945 - hips]); ax = np.array([math.sin(R(bend)), math.sin(R(lean)), math.cos(R(lean))]); ax /= np.linalg.norm(ax); ch = pel + ax * (.485 + .008 * breath); c, s = math.cos(R(twist)), math.sin(R(twist)); X = np.array([c, s, 0.]); X -= ax * (X @ ax); X /= np.linalg.norm(X)
    shr, shl = ch + X * .185 + ax * (-.012 + .012 * breath), ch - X * .185 + ax * (-.012 + .012 * breath) + np.array(pushl, float); h = ch + ax * .232 + np.array([0, .078, .010]) + np.array(hd, float)
    ya, pi_, ro = R(look[0] + twist * .5), R(look[1]), R(look[2]); F = np.array([-math.sin(ya) * math.cos(pi_), math.cos(ya) * math.cos(pi_), math.sin(pi_)]); r = np.array([math.cos(ya), math.sin(ya), 0.]); u = np.cross(r, F); r, u = r * math.cos(ro) - u * math.sin(ro), u * math.cos(ro) + r * math.sin(ro)
    for i, v in ((PEL, pel), (CHE, ch), (SHR, shr), (SHL, shl), (HED, h), (HX, r), (HF, F), (HU, u)): P[i:i + 3] = v
    for q, sh, pole, e, w, o, right in ((handr, shr, poler, ELR, WRR, HNR, True), (handl, shl, polel, ELL, WRL, HNL, False)):
        q = dict(q or dict(at=(.24, .22, .98) if right else (-.24, .22, .98), f=(0, 1, -.15), n=(-.2 if right else .2, .1, -1), shape=HN.RELAXED)); q.setdefault('right', right); at = np.array(q['at'], float); k = 1. if right else longl; el, wr = _ik(sh, at, .285 * k, .275 * k, pole); P[e:e + 3] = el; P[w:w + 3] = wr; q['at'] = wr
        q.setdefault('thick', 1.16); q.setdefault('scale', 1.10); q.setdefault('forelen', .10); P[o:o + HN.N] = HN.pose(**q, fore=el - wr)
    P[OPT] = 1. if hands else 0.; P[OPN] = open; P[END] = end; P[SL:SL + 4] = open if slats is None else slats; return P
@njit(fastmath=True)
def head_sd(a, f, u, P):
    """hood, plate and lamp in the head's own axes, metres"""
    aa = abs(a); v = u - PZ; e = ((aa / PA) ** 2.6 + (abs(v) / PB) ** 2.6) ** (1 / 2.6); surf = .118 - a * a / .30 - v * v / .42
    # the hood: quilted in rows, open in front, with a fat padded edge
    lon = math.atan2(a, u + .03); lat = math.atan2(math.hypot(a, u + .02), -(f - .03)); q = ell(a, f + .035, u - .008, .182, .178, .180); q = smin(q, ell(a, f + .075, u + .105, .155, .130, .110), .06)
    q -= .0050 * abs(math.cos(lat * 8.5)) ** .7 * ss(.10, .02, f) * ss(.35, .95, lat); q = smax(q, -max((e - 1.05) * .125, .0 - f), .03); q = max(q, f - .052 + .5 * max(-v - .06, 0.)); m = HOOD; d = q
    w = math.hypot((e - 1.115) * .126, f - surf + .052 - .01) - .0215 - .0032 * abs(math.sin(lon * 11.)) ** .6 * ss(-.09, .0, v)
    if w < d + .02: d = smin(d, w, .012)
    # the plate, its lip, and what is missing from it
    t = abs(f - surf) * .80 - .0065; p = smax(t, (e - 1.) * .118, .006); l = max(abs(f - surf) * .8 - .0095, abs(e - .955) * .118 - .0052); p = smin(p, l, .004)
    k = ln(a + .1235, (f - surf) * .5, v - .0800) - .0300; k = min(k, ln(a + .098, (f - surf) * .5, v - .1010) - .0150); hit = -k > p; p = max(p, -k)
    cr = math.hypot((a + .085) * .86 + (v - .058) * .50, f - surf - .006) ; al = (a + .085) * -.50 + (v - .058) * .86; cr = max(cr - .0022, abs(al - .004 + .02 * a) - .030); p = max(p, -cr)
    if p < d: d = p; m = EDGE if hit else PLATE
    # the lamp in it: a frame, a lit back with a hot middle, and a shutter of four slats. To speak, the slats turn on edge and draw apart, up and down, as lips do
    x, y, z = a, f - .112, v + .046; fr = box(x, y + .004, z, .0600, .030, .0390, .008); well = box(x, y - .016, z, .0525, .030, .0318, .003)
    if fr < d + .05:
        d = max(d, -well); fr = max(fr, -well)
        if fr < d: d = fr; m = FRAME
        o = P[OPN]; q = box(x, y + .006 - .014 * o, z, .0525, .006, .0318, .001)                             # (the glass comes forward as it opens, so that it is seen from the side too)
        if q < d: d = q; m = MCORE if (x / .037) ** 2 + (z / .0200) ** 2 < 1 - .35 * abs(math.sin(z * 442.)) else MLIT
        for k in range(4):                                                                                 # four slats, each by itself: k = 0 is the top one
            o = P[SL + k]; th = 1.40 * (1 - o); c, s = math.cos(th), math.sin(th); g = y - .012 - .0065 * o; sg = 1. if k < 2 else -1.; zz = z * sg; h1 = zz - .0079 - .0100 * o if k in (1, 2) else zz - .0237 - .0085 * o; r = .0088 - .0050 * o
            q = box(x, g * c + h1 * s, h1 * c - g * s, .0520, r, .0011, .0007)
            if q < d: d = q; m = SLAT
    return d, m
@njit(fastmath=True)
def sleeve_(x, y, z, P, s, e, w):
    """a wide sleeve pushed up over the elbow: three soft rolls where it stops"""
    d = cap(x, y, z, P[s], P[s + 1], P[s + 2], P[e], P[e + 1], P[e + 2], .090, .082); ux, uy, uz = P[w] - P[e], P[w + 1] - P[e + 1], P[w + 2] - P[e + 2]; L = ln(ux, uy, uz) + 1e-9; ux /= L; uy /= L; uz /= L
    px, py, pz = x - P[e], y - P[e + 1], z - P[e + 2]; t = px * ux + py * uy + pz * uz; r = ln(px - ux * t, py - uy * t, pz - uz * t); an = math.atan2(px * uy - py * ux, pz)
    for k in range(3): c = .030 + .034 * k; d = smin(d, math.hypot(r - .046 + .004 * k, t - c - .006 * math.sin(an * 3 + k * 1.7)) - (.031 - .003 * k), .016)
    d += (.0030 * math.sin(x * 23 + z * 41 + y * 17 + 2.2 * math.sin(z * 13 + x * 9)) + .0014 * math.sin(x * 71 - z * 38 + y * 52)) * ss(.02, .10, ln(x - P[s], y - P[s + 1], z - P[s + 2])); return d
@njit(fastmath=True)
def robe_sd(x, y, z, P, best):
    """the smock and its two sleeves. A sleeve that is too far away to touch it, or to be nearer than `best`, is not worked out"""
    px, py, pz = P[PEL], P[PEL + 1], P[PEL + 2]; cx, cy, cz = P[CHE], P[CHE + 1], P[CHE + 2]; ux, uy, uz = cx - px, cy - py, cz - pz; L = ln(ux, uy, uz); ux /= L; uy /= L; uz /= L; q = (x - px) * ux + (y - py) * uy + (z - pz) * uz; q1 = clamp(q, -.55, L - .05)
    X, Y, Z = x - px - ux * q1, y - py - uy * q1, z - pz - uz * q1; an = math.atan2(X, Y); low = ss(.40, .05, q); hw = .200 + .050 * ss(.42, .12, q1) + .055 * ss(.05, -.5, q1); belly = .030 * ss(.30, .10, q1) * ss(-.30, .05, q1)
    fold = .0035 * math.sin(q * 60 + 1.5 * math.sin(an * 3)) * ss(.02, -.02, abs(q + .02) - .05) if abs(q + .02) < .0701 else 0.
    if low > 0: fold += low * (.0095 * math.sin(an * 11 + 1.1 * math.sin(q * 5)) + .0055 * math.sin(an * 5 + 1.) + .004 * math.sin(an * 23 + q * 3))
    r = math.sqrt((X / 1.0) ** 2 + ((Y - belly * .4) * 1.18) ** 2 + Z * Z); d = (r - hw - belly * ss(-.4, .8, math.cos(an)) - fold) * .78; d = max(d, -(q + .60)); d = smin(d, cap(x, y, z, P[SHR], P[SHR + 1], P[SHR + 2], P[SHL], P[SHL + 1], P[SHL + 2], .090, .090), .09)
    d = smin(d, ell(x - cx, y - cy + .055, z - cz + .02, .175, .120, .165), .08)                         # a rounded back
    q = 1e9
    for k in range(2):
        s, e, w = (SHR, ELR, WRR) if k == 0 else (SHL, ELL, WRL)
        lo = min(cap(x, y, z, P[s], P[s + 1], P[s + 2], P[e], P[e + 1], P[e + 2], .090, .082), ln(x - P[e], y - P[e + 1], z - P[e + 2]) - .150) - .012
        if lo < min(d, best) + .036: q = min(q, sleeve_(x, y, z, P, s, e, w))
    return smin(d, q, .035) if q < 1e8 else d
@njit(fastmath=True)
def scarf_sd(x, y, z, P):
    """two soft turns, a little askew, and an end hanging in front"""
    cx, cy, cz = P[CHE], P[CHE + 1], P[CHE + 2]; nx, ny, nz = x - P[HED] * .62 - cx * .38, y - P[HED + 1] * .62 - (cy + .035) * .38, z - P[HED + 2] + .200; t = 1e9; an = math.atan2(nx, ny)
    for k in range(2):
        R = .104 + .024 * k; c = .030 - .054 * k + (.014 - .020 * k) * math.sin(an + 2.1 * k + .6) - (.020 + .008 * k) * math.cos(an); a, e = math.hypot(nx, ny * 1.03) - R, nz - c; th = math.atan2(e, a); wr = abs(math.sin(th * 1.5 + an * (1.5 - k) + k * 1.3)); s = .041 + .0085 * wr + .0050 * math.sin(an * 5 + k * 2.4) * math.sin(th + .7 * k); t = smin(t, math.hypot(a * .94, e) - s, .005)
    v = clamp((P[CHE + 2] + .02 - z) / .36, 0., 1.); e = 1e9 if P[END] < .5 else box(x - cx + .085 + .025 * v + .006 * math.sin(v * 8), y - cy - .232 - .045 * ss(0., .5, v) + .06 * ss(.45, 1., v) - .0042 * math.sin((x - cx) * 88 + v * 2), z - cz + .14, .050 + .018 * v, .012, .19, .008) * .8; t = smin(t, e, .02) * .80
    q = z - cz; m = SCARF
    if e <= t / .80 + .004 and q < .0: m = STRIPE if abs(q + .235) < .013 or abs(q + .275) < .013 else SCARF
    elif abs(nz + .046 + .028 * math.cos(an) - .006 * math.sin(an + 2.7)) < .008: m = STRIPE
    return t, m
@njit(fastmath=True)
def keeper_sd(x, y, z, P):
    """her head first, because most rays that matter end there; then what is cheap; then the scarf and the robe, but only where they could be nearer than what is already found. (Before 22 December 22:45 all of it was worked out everywhere: the same distances, two to three times as slow)"""
    b = ln(x, (y - .05) * .95, (z - 1.15) * .72) - .66
    if b > .30: return b, SMOCK
    px, py, pz = P[PEL], P[PEL + 1], P[PEL + 2]; cx, cy, cz = P[CHE], P[CHE + 1], P[CHE + 2]; hx, hy, hz = x - P[HED], y - P[HED + 1], z - P[HED + 2]; d = 1e9; m = SMOCK
    # a belt of cord
    X, Y, Z = x - px, y - py, z - pz; e = max(abs(ln(X * .98, (Y - .012) * 1.16, 0.) - .262) - .010, abs(Z - .055) - .011)
    if e < d: d = e; m = BELT
    # head
    a = hx * P[HX] + hy * P[HX + 1] + hz * P[HX + 2]; f = hx * P[HF] + hy * P[HF + 1] + hz * P[HF + 2]; u = hx * P[HU] + hy * P[HU + 1] + hz * P[HU + 2]; q = ln(a, f, u) - .235; far = 1e9
    if q > .05: far = q                                                                                  # (only a distance: it has no material)
    else:
        q, mm = head_sd(a, f, u, P); q *= .85
        if q < d: d = q; m = mm
    for k in range(2):
        e, w, o = (ELR, WRR, HNR) if k == 0 else (ELL, WRL, HNL); q = cap(x, y, z, P[e], P[e + 1], P[e + 2], P[w], P[w + 1], P[w + 2], .045, .031)
        if q < d: d = q; m = FORE
        q = ln(x - P[w], y - P[w + 1], z - P[w + 2]) - .235 * max(1., P[o + 12] / 1.10)
        if q > .03: far = min(far, q); continue
        q, mm = hand(x, y, z, P[o:o + HN.N])
        if q < d: d = q; m = (HR0 if k == 0 else HL0) + mm
    # the scarf
    nx, ny, nz = x - P[HED] * .62 - cx * .38, y - P[HED + 1] * .62 - (cy + .035) * .38, hz + .200; g = math.hypot(nx, ny)
    if g < .36 and abs(nz) < .24:
        lo = ln(max(g - .200, 0.), max(abs(nz) - .135, 0.), 0.) * .74
        if P[END] > .5: lo = min(lo, ln(max(abs(x - cx + .10) - .085, 0.), max(abs(y - cy - .235) - .085, 0.), max(abs(z - cz + .14) - .195, 0.)) * .60)
        if lo - .005 < d:
            t, mm = scarf_sd(x, y, z, P)
            if t < d: d = t; m = mm
    # the smock: gathered on a yoke, wide below. Nothing of it is higher than its yoke, its shoulders or its elbows
    top = max(max(cz + .060, P[SHR + 2], P[SHL + 2]), max(max(P[ELR + 2], P[ELL + 2]), max(P[WRR + 2], P[WRL + 2])) + .02) + .135
    if (z - top) * .60 < min(d, far):
        q = robe_sd(x, y, z, P, min(d, far))
        if q < d: d = q; m = SMOCK
    return min(d, far) * .92, m
@njit(fastmath=True)
def keeper_ph(x, y, z, m, P):
    if HOOD <= m <= EDGE or m == MCORE:
        hx, hy, hz = x - P[HED], y - P[HED + 1], z - P[HED + 2]; a = hx * P[HX] + hy * P[HX + 1] + hz * P[HX + 2]; f = hx * P[HF] + hy * P[HF + 1] + hz * P[HF + 2]; u = hx * P[HU] + hy * P[HU + 1] + hz * P[HU + 2]
        if m == HOOD: return math.atan2(math.hypot(a, u + .02), -(f - .03)) * 44
        if m == PLATE or m == EDGE: return (u - .22 * f + a * a * .9) * 330
        return u * 520
    if m == SCARF or m == STRIPE:
        nx, ny = x - P[HED] * .62 - P[CHE] * .38, y - P[HED + 1] * .62 - (P[CHE + 1] + .035) * .38; an = math.atan2(nx, ny); return (z - .35 * math.hypot(nx, ny) + .026 * math.cos(an) + .010 * math.sin(an + 1.5)) * 300
    if m >= HL0: return hand_phase(x, y, z, 0., 0., 0., m - HL0, P[HNL:HNL + HN.N])
    if m >= HR0: return hand_phase(x, y, z, 0., 0., 0., m - HR0, P[HNR:HNR + HN.N])
    return (z + .012 * math.sin(math.atan2(x - P[PEL], y - P[PEL + 1]) * 5)) * 185
tracer('keeper', 'keeper_sd', 'keeper_ph', globals())
BOX = ((-.62, -.40, .30), (.62, .92, 1.95))
def mouth_of(P, at, yaw, s=SIZE):
    """where the keeper's light comes out, which way it goes, which way is up"""
    g = lambda i: P[i:i + 3]; p = g(HED) + g(HF) * .128 + g(HU) * (PZ - .046); return out(p, at, yaw, s), out(g(HF), yaw=yaw), out(g(HU), yaw=yaw)
def caps_of(P, at, yaw, owner, s=SIZE):
    g = lambda i, d=(0, 0, 0): out(P[i:i + 3] + np.array(d), at, yaw, s); r = [[*g(PEL, (0, 0, -.45)), *g(CHE), .30 * s, .20 * s, owner], [*g(SHR), *g(SHL), .09 * s, .09 * s, owner], [*g(HED, (0, -.02, 0)), *g(HED, (0, -.04, -.10)), .185 * s, .17 * s, owner]]
    for a, b, c in ((SHR, ELR, WRR), (SHL, ELL, WRL)): r += [[*g(a), *g(b), .088 * s, .08 * s, owner], [*g(b), *g(c), .05 * s, .035 * s, owner]]
    return r
CLOTH_ = ([0, 0, 1, 2, 2], [0, 1, 2, 2, 14], [0, 1, 2, 2, 8, 8, 14, 15]); WOOL = ([0, 1, 8, 8, 9], [0, 1, 2, 14, 14], [0, 1, 8, 9, 14, 15]); DARK = ([0, 0, 1, 1], [0, 0, 1, 2, 14], [0, 0, 1, 2, 3, 15]); SHELL = ([0, 1, 8, 9, 10], [0, 1, 2, 14, 14], [0, 1, 8, 9, 10, 15]); STEEL = ([0, 0, 1], [0, 1, 2, 8, 14], [0, 1, 2, 8, 15]); SKIN_ = ([0, 1, 2], [0, 1, 2, 14, 14], [0, 1, 2, 14, 14, 15])
RAMPS = {SMOCK: CLOTH_, SCARF: WOOL, STRIPE: ([0, 1, 2, 3], [0, 1, 2, 2, 3], [0, 1, 2, 3, 3]), HOOD: DARK, PLATE: SHELL, EDGE: ([0, 1, 2], [0, 1, 8, 9], [0, 1, 8, 9]), FRAME: STEEL, SLAT: STEEL, MLIT: ([0, 1, 2, 14, 14],), MCORE: ([0, 1, 14, 15, 15],), BELT: STEEL, FORE: SKIN_}
for q in (HR0, HL0): RAMPS.update({q: SKIN_, q + 1: ([0, 1, 2], [0, 2, 14, 9], [0, 2, 14, 9]), q + 2: DARK, q + 3: ([0, 0, 1], [0, 1, 2], [0, 1, 2]), q + 4: SKIN_})
