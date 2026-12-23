"""R11, R12: the seam of the great bearing, near. x runs along it to the right, y into the steel, z up. The seam at the top of the wheel is z = 0; the wheel's middle is RAD below. Above the seam is what turns, below it what stands still.
Also the charge (chn: near, all of it) and a black sleeve."""
from rk import *
jitdir(SAGA / 'burin.py', LAMPS / 'glim.py', __file__)
RAD, SP = 5.80, .1467                                                                                    # one bolt head every SP metres: at 3 SP a second one goes by every eight frames
STILL_, LIP, TURNS, BOLT, GLOW, PAD = range(6)
ZC = -.046                                                                                                # the middle of the charge: its foot covers the seam and ends under the bolt heads
GAM = (math.radians(4.), math.radians(176.), math.radians(270.))                                         # where its claws are
BITES = np.array([[.254 * math.cos(g), ZC + .254 * math.sin(g)] for g in GAM])                            # and where they bite
@njit(fastmath=True)
def bx(a, b, a0, a1, b0, b1): p, q = abs(a - (a0 + a1) * .5) - (a1 - a0) * .5, abs(b - (b0 + b1) * .5) - (b1 - b0) * .5; return math.hypot(max(p, 0.), max(q, 0.)) + min(max(p, q), 0.)
@njit(fastmath=True)
def seam_sd(x, y, z, P):
    """P[0]: how far the ring above has gone (metres). P[1]: how deep the claws of the charge have bitten, 0..1"""
    p = math.hypot(x, z + RAD) - RAD; s = math.atan2(x, z + RAD) * RAD; m = STILL_
    # what stands still: a broad face, a lip along the seam, a step lower down with studs, joints between its plates
    j = s + .47 - 1.10 * math.floor((s + .47) / 1.10 + .5); d = bx(p, y, -1.2, -.03, 0., .7); d = max(d, -max(abs(j) - .0035, -y - .0001 + .0, y - .012)); t = bx(p, y, -1.2, -.262, -.034, .1) - .003; d = min(d, t)
    v = s - .29 * math.floor(s / .29 + .5); t = max(math.hypot(v, p + .325) - .0195, abs(y + .036) - .013); d = min(d, t)
    t = bx(p, y, -.066, -.0055, -.024, .2) - .002
    if t < d: d = t; m = LIP
    # what turns
    t = bx(p, y, .03, 1.2, 0., .7); u = s - P[0]
    if t < d: d = t; m = TURNS
    t = bx(p, y, .0055, .058, -.024, .2) - .002
    if t < d: d = t; m = LIP
    t = bx(p, y, .262, .318, -.022, .1) - .003
    if t < d: d = t; m = TURNS
    k = math.floor(u / (4 * SP) + .5); w = u - k * 4 * SP; t = max(bx(w, p, -.235, .235, .385, .90), abs(y + .02) - .024); t = max(t, (abs(w) - .235 + abs(p - .64) - .255 + .05) * .707)
    if t < d: d = t; m = PAD
    k = math.floor(u / SP + .5); w = u - k * SP; b = p - .158; r = math.hypot(w, b)
    t = max(r - .0640, abs(y + .005) - .009)
    if t < d: d = t; m = BOLT
    if r < .13:
        a = h2(k, 3.) * 1.047; c, q = math.cos(a), math.sin(a); e, f = abs(w * c + b * q), abs(b * c - w * q); t = max(max(e, e * .5 + f * .866) - .0475, abs(y + .032) - .026); t = max(t, (max(e, e * .5 + f * .866) + (-y) - .0475 - .049) * .707); t = max(t, -max(r - .017, -y - .080 + .034))
        if t < d: d = t; m = BOLT
    # the warm light in between
    t = bx(p, y, -.0070, .0070, -.004, .05)
    if t < d: d = t; m = GLOW
    if P[1] > 0:
        for i in range(3):
            q = math.hypot(x - BITES[i, 0], z - BITES[i, 1])
            if q < .09: d += P[1] * (.0150 * math.exp(-(q / .0190) ** 2) - .0062 * math.exp(-((q - .0400) / .0105) ** 2))
        return d * .72, m
    return d * .96, m
@njit(fastmath=True)
def seam_ph(x, y, z, m, P):
    p = math.hypot(x, z + RAD) - RAD
    if m == BOLT: s = math.atan2(x, z + RAD) * RAD - P[0]; k = math.floor(s / SP + .5); a = h2(k, 3.) * 1.047; w = s - k * SP; b = p - .158; return (w * math.cos(a) + b * math.sin(a) + y * .9) * 260
    if m == LIP: return (p + y * .9) * 300
    return (p + y) * 210
tracer('seam', 'seam_sd', 'seam_ph', globals())
JOINT = 6
@njit(fastmath=True)
def wall_sd(x, y, z, P):
    """the same, for a shot in which the claws bite: ONE scale before and after (seam_sd has two, and the occlusion is measured with it: all the wall lost a quarter of its light in one frame), and the joint between two plates is a black line of its own (there it was black by a rounding error only)"""
    d, m = seam_sd(x, y, z, P)
    if P[1] <= 0: d *= .75
    if m == STILL_ and y > -.003:
        s = math.atan2(x, z + RAD) * RAD + .47
        if abs(s - 1.10 * math.floor(s / 1.10 + .5)) < .0035: m = JOINT
    return d, m
tracer('wall', 'wall_sd', 'seam_ph', globals())
# ------------------------------------------------------------------ the charge: a bone casing with six flat sides, like a small helmet; a black foot with twelve ticks; three claws; a key at its crown. Its own axes are the seam's: it looks at us (-y), and its foot is at y = 0
CASE, FOOT, KEY, CLAW, TON, TOFF = range(6)
HB = .194                                                                                                # how far in front of the steel the bar of the key is
@njit(fastmath=True)
def chn_sd(x, y, z, P):
    """P: how far the key has been turned (radians, clockwise as we see it); how open the claws are 0..1; the first tick that burns, the last + 1 (0..12, clockwise from the top)"""
    h = -y; r = math.hypot(x, z); far = max(r - .290, h - .235)
    if far > .05: return far, CASE
    d = max(math.hypot(max(r - .1505, 0.), 0.) if r > .1505 else r - .1505, abs(h - .022) - .014); m = FOOT
    g = math.atan2(x, z); g += 0. if g >= 0 else 2 * math.pi; k = min(math.floor(g / (math.pi / 6)), 11.); u = (g - (k + .5) * math.pi / 6) * r; t = max(max(abs(u) - .0105, abs(r - .1330) - .0135), abs(h - .036) - .004)
    if t < d: d = t; m = TON if P[2] <= k < P[3] else TOFF
    c, s = math.cos(P[0]), math.sin(P[0]); a, b = x * c - z * s, x * s + z * c; e, f = abs(b), abs(a); q = max(e, e * .5 + f * .8660)                                                                     # (a flat side at the top)
    t = max(q * .990 + (h - .036) * .141 - .1075 * .990, q * .690 + (h - .094) * .724 - .0992 * .690); t = smax(t, h - .146, .004); t = max(t, -max(abs(h - .066) - .0032, .0985 - q)); t = max(t, .030 - h)
    if t < d: d = t; m = CASE
    t = max(q - .046, abs(h - .149) - .005) - .001
    if t < d: d = t; m = CASE
    t = max(math.hypot(a, b) - .0150, abs(h - .170) - .028); q2 = math.hypot(b, h - HB); t = min(t, max(q2 - .0142, abs(a) - .070)); t = min(t, max(q2 - .0225, abs(abs(a) - .0680) - .0062) - .0010)
    if t < d: d = t; m = KEY
    o = P[1] * .95; co, so = math.cos(o), math.sin(o)
    for i in range(3):
        cg, sg = math.cos(GAM[i]), math.sin(GAM[i]); e = x * cg + z * sg
        if e < .06: continue
        e -= .140; f = h - .020; E, F = e * co + f * so, f * co - e * so + .020; l = abs(z * cg - x * sg)       # turned about its hinge
        q = clamp(E / .118, 0., 1.); hi = .054 * math.sqrt(max(1 - q * q, 0.)) + .002; wd = .0370 * (1 - q) ** .58 + .0024; t = max((l / wd + F / hi - 1.) * min(wd, hi) * .62, max(E - .1185, -E - .004)); t = max(t, -F - .004); lo = .030 * math.sqrt(max(1 - (q * 1.12) ** 2, 0.)) if q < .89 else 0.; t = max(t, (lo - F) * .7 if q > .14 else -F)
        t = min(t, max(math.hypot(e, f - .010) - .0165, l - .0310))
        if t < d: d = t; m = CLAW
    return d * .93, m
@njit(fastmath=True)
def chn_ph(x, y, z, m, P):
    h = -y
    if m == CASE: c, s = math.cos(P[0]), math.sin(P[0]); a, b = x * c - z * s, x * s + z * c; e, f = abs(b), abs(a); return (max(e, e * .5 + f * .8660) * .8 - h) * 250
    if m == KEY: return (h + x + z) * 260
    if m == CLAW:
        k = 0; best = -9.
        for i in range(3):
            e = x * math.cos(GAM[i]) + z * math.sin(GAM[i])
            if e > best: best = e; k = i
        return (abs(z * math.cos(GAM[k]) - x * math.sin(GAM[k])) * 1.6 + h * .4) * 330
    return (math.hypot(x, z) + h) * 260
@njit(fastmath=True)
def _own(x, y, z, P): a, b, c = x - P[13], y - P[14], z - P[15]; return P[4] * a + P[5] * b + P[6] * c, P[7] * a + P[8] * b + P[9] * c, P[10] * a + P[11] * b + P[12] * c
@njit(fastmath=True)
def chr_sd(x, y, z, P): a, b, c = _own(x, y, z, P); return chn_sd(a, b, c, P)
@njit(fastmath=True)
def chr_ph(x, y, z, m, P): a, b, c = _own(x, y, z, P); return chn_ph(a, b, c, m, P)
tracer('chr', 'chr_sd', 'chr_ph', globals())
def put_charge(G, cam, at, R=None, key=0., claws=0., burn=(0, 0), base=30, own=7, scale=1.):
    """at: the middle of its foot. R: its axes as rows (None: set on the steel, its crown toward us). key: how far the key is turned, degrees clockwise. claws: 1 open, 0 shut. burn: first tick that burns, last + 1"""
    R = np.eye(3) if R is None else R; at = np.asarray(at, float); P = np.concatenate([[math.radians(key), claws, burn[0], burn[1]], np.asarray(R, float).ravel(), (0, 0, 0)]); G.add(trace_chr, cam, P, (-.33,) * 3, (.33,) * 3, tuple(at), 0., scale, base=base, owner=own); return P
# ------------------------------------------------------------------ a black sleeve: P: where it begins, where it ends, its half-widths there
@njit(fastmath=True)
def slv_sd(x, y, z, P):
    ux, uy, uz = P[3] - P[0], P[4] - P[1], P[5] - P[2]; L = ln(ux, uy, uz); t = ((x - P[0]) * ux + (y - P[1]) * uy + (z - P[2]) * uz) / (L * L); q = clamp(t, 0., 1.); r = P[6] + (P[7] - P[6]) * q; w = q * L
    r += .0045 * math.sin(w * 62. + 5 * math.sin(w * 13. + x * 9)) * clamp(w * 9, 0., 1.) + .006 * math.exp(-(w / .018) ** 2); d = ln(x - P[0] - ux * q, y - P[1] - uy * q, z - P[2] - uz * q) - r; return max(d, -(t * L + .004)) * .86, 0
@njit(fastmath=True)
def slv_ph(x, y, z, m, P): ux, uy, uz = P[3] - P[0], P[4] - P[1], P[5] - P[2]; L = ln(ux, uy, uz); return ((x - P[0]) * ux + (y - P[1]) * uy + (z - P[2]) * uz) / L * 230 + x * 40
tracer('slv', 'slv_sd', 'slv_ph', globals())
