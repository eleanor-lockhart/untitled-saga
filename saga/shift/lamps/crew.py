"""The six who come for their lamps. Seen for two seconds each, against the light, from the hips up: an outline, one lit edge, and a lamp.

    who(kind, t) numbers: worker(kind, at, yaw, reach..) -> P.   Local axes as in props.stance: x their right, y the way they face, z up.
kinds: 0 ROUND a round helmet; 1 TALL a tall square helmet; 2 BRIM a hood with a drooping brim, long behind (a flat one would be the man in the picture); 3 SHORT somebody short with a pack; 4 BROAD somebody broad with a scarf that flies; 5 SLIM cap, mask and cowl"""
from glim import *
jitdir(SAGA / 'burin.py', SHIFT / 'common/props.py', HERE / 'glim.py', __file__)
from props import handlamp, stance
ROUND, TALL, BRIM, SHORT, BROAD, SLIM = range(6)
COATW, HEADW, DARKW, SCARFW, HANDW, WLI, WLG, PLATEW = range(8)
SCALE = (.97, .97, .95, .80, 1.0, .96); WIDE = (1.12, .94, 1.0, 1.10, 1.26, .92)
KIND, BULK, L2, SWAY = 60, 61, 62, 70                                                                   # past the end of stance(): kind, breadth, a second lamp (flag, place, hood), the scarf's tail
@njit(fastmath=True)
def crew_sd(x, y, z, P):
    b = ln(x, y * .9, (z - 1.35) * .62) - .74
    if b > .35: return b, COATW
    kind = int(P[KIND]); w = P[BULK]; px, py, pz = P[4], P[5], P[6]; cx, cy, cz = P[7], P[8], P[9]
    # the coat: a loose bell from the shoulders to below the picture
    ux, uy, uz = cx - px, cy - py, cz - pz; L = ln(ux, uy, uz); ux /= L; uy /= L; uz /= L; q = (x - px) * ux + (y - py) * uy + (z - pz) * uz; q1 = clamp(q, -.42, L - .05); a, e, o = x - px - ux * q1, (y - py - uy * q1) * 1.28, z - pz - uz * q1
    flare = .03 * clamp((.05 - q1) / .45, 0., 1.); d = (ln(a / w, e, o) - (.178 + flare - .045 * clamp(q1 + .10, 0., .30) / .30 + .035 * clamp((q1 - .18) / .25, 0., 1.))) * .8; d = max(d, -(q + .46)); m = COATW
    d = smin(d, cap(x, y, z, P[10] * w, P[11], P[12] - .01, P[13] * w, P[14], P[15] - .01, .072, .072), .08)
    if q < .25: d += .004 * math.sin(math.atan2(a, e) * 9) * clamp((.25 - q) / .3, 0., 1.)
    sl = .010 * (kind == BROAD) + .008 * (kind == ROUND)
    t = smin(cap(x, y, z, P[10] * w, P[11], P[12], P[16], P[17], P[18], .072 + sl, .062 + sl), cap(x, y, z, P[16], P[17], P[18], P[22], P[23], P[24], .060 + sl, .046 + sl), .03)
    t = min(t, smin(cap(x, y, z, P[13] * w, P[14], P[15], P[19], P[20], P[21], .072 + sl, .062 + sl), cap(x, y, z, P[19], P[20], P[21], P[25], P[26], P[27], .060 + sl, .046 + sl), .03)); d = smin(d, t, .035)
    t = min(ell(x - P[22], y - P[23], z - P[24] + .015, .040, .046, .058), ell(x - P[25], y - P[26], z - P[27] + .015, .040, .046, .058))
    if t < d: d = t; m = HANDW
    # the head's own axes: a their right, f the way they look, u up
    hx, hy, hz = x - P[40], y - P[41], z - P[42]; f0, f1, f2 = P[43], P[44], P[45]; rx, ry = f1, -f0; n = math.hypot(rx, ry) + 1e-9; rx /= n; ry /= n; vx, vy, vz = ry * f2, -rx * f2, rx * f1 - ry * f0; a = hx * rx + hy * ry; f = hx * f0 + hy * f1 + hz * f2; u = hx * vx + hy * vy + hz * vz; aa = abs(a)
    if kind == ROUND:
        t = ln(a, f, u - .035) - .192; g = max(t - .012, abs(math.hypot(aa, u - .03) - .118) - .014); t2 = cyl(hx, hy, hz + .150, .165, .035, .012); r = cap(a, f, u, .0, -.10, .20, .0, -.17, .13, .030, .030)
        if t < d: d = t; m = HEADW
        if max(g, -f) < d: d = max(g, -f); m = PLATEW
        if min(t2, r) < d: d = min(t2, r); m = DARKW
        t = box(x - cx, y - cy + .235, z - cz + .03, .150, .085, .200, .04)                                                 # what they breathe from
        if t < d: d = t; m = DARKW
    elif kind == TALL:
        t = box(a, f + .01, u - .045, .138, .150, .205, .042); g = box(a, f - .16, u - .010, .098, .040, .048, .012); t = smax(t, -g, .006); t = min(t, box(hx, hy + .01, hz + .185, .175, .180, .026, .02)); t2 = box(a, f - .115, u - .010, .096, .012, .046, .006)
        if t < d: d = t; m = HEADW
        if t2 < d: d = t2; m = PLATEW
    elif kind == BRIM:
        g = f + .055; r = math.hypot(a * 1.10, g * .86); t = max(abs(u - .060 + .62 * (r - .09) + .10 * clamp(-g * 6, 0., 1.)) * .82 - .008, r - .215); t = smin(t, ell(a, f + .020, u - .070, .132, .152, .112), .05); t2 = smin(ell(a, f, u + .03, .100, .118, .135), cap(hx, hy, hz, 0., -.055, -.02, 0., -.080, -.22, .115, .175), .06)
        if t < d: d = t * .9; m = HEADW
        if t2 < d: d = t2; m = DARKW
    elif kind == SHORT:
        t = ell(a, f + .01, u - .02, .150, .165, .160); t = smin(t, max(abs(math.hypot(a, (f + .01) * .92) - .150) - .016, abs(u - .035) - .036), .015); t = smin(t, ell(aa - .135, f + .01, u + .07, .035, .060, .095), .03); t2 = ell(a, f - .05, u + .045, .100, .110, .120)
        if t < d: d = t; m = HEADW
        if t2 < d: d = t2; m = DARKW
        t = box(x - cx, y - cy + .275, z - cz - .010, .190, .125, .270, .05); t = min(t, cap(x, y, z, cx - .17, cy - .28, cz + .33, cx + .17, cy - .28, cz + .33, .060, .060))    # a pack, and a roll on top of it
        if t < d: d = t; m = COATW
    elif kind == BROAD:
        t = ell(a, f + .005, u, .138, .155, .168); t2 = max(ell(a, f - .055, u - .012, .098, .110, .050), -f)
        if t < d: d = t; m = HEADW
        if t2 < d: d = t2; m = DARKW
        t = 1e9
        for k in range(3): r = math.hypot(hx + .012 * math.sin(k * 2.2), (hy + .02) * 1.05) - (.128 + .026 * k); t = smin(t, math.hypot(r, (hz + .135 + .052 * k + .25 * (hy) * .3) * 1.05) - .046, .02)
        v = clamp((-(hy) - .10) / .62, 0., 1.); t = smin(t, box(hx - .06 - P[SWAY] * v, hy + .42, hz + .20 + .22 * v * v + .035 * math.sin(v * 7 + P[SWAY + 1]), .055 + .035 * v, .33, .020, .015) * .8, .03)
        if t < d: d = t; m = SCARFW
    else:
        t = ell(a, f + .005, u, .092, .118, .132); q = ell(a, f + .012, u - .030, .103, .130, .124); q = max(q, -(u - .035 + .30 * f)); mm = DARKW if u < -.005 else PLATEW
        if q < t: t = q; mm = HEADW
        if t < d: d = t; m = mm
        t = min(cyl(aa - .042, u - .002, f - .108, .034, .020, .004), cap(a, f, u, 0., .08, -.05, 0., .165, -.074, .050, .032)); t = min(t, cyl(f - .035, u + .062, aa - .098, .036, .024, .006))
        if t < d: d = t; m = DARKW
        t = ell(hx, hy + .025, hz + .185, .165, .155, .100); t = smin(t, ell(hx, hy + .07, hz + .14, .130, .120, .100), .05)
        if t < d: d = t; m = HEADW
    for k in range(2):
        o = 46 if k == 0 else L2
        if P[o] > 0:
            a, e, u = x - P[o + 1], y - P[o + 2], z - P[o + 3]; t = ln(a, e, u - .07) - .19
            if t < d + .02:
                if t > .06: d = min(d, t)
                else:
                    t, mm = handlamp(a, e, u, P[o + 4] if k else P[50])
                    if t < d: d = t; m = WLI + mm
    return d * .88, m
@njit(fastmath=True)
def crew_ph(x, y, z, m, P):
    if m == HEADW or m == PLATEW: return math.atan2(math.hypot(x - P[40], z - P[42]), y - P[41] + .05) * 26 + (z - P[42]) * 60
    if m == SCARFW: return (z - .35 * y) * 190
    if m in (WLI, WLG): return z * 210
    return (z + .02 * math.sin(math.atan2(x, y) * 5)) * 120
tracer('crew', 'crew_sd', 'crew_ph', globals())
def worker(kind, lamp=0, lamp2=0, hood=0., tail=(0., 0.), **pose):
    """pose: what props.stance takes. lamp: 1 their right hand holds one, -1 the left. lamp2: the other hand holds one too"""
    p = stance(lamp=lamp, hood=hood, **pose); P = np.zeros(80); P[:len(p)] = p; P[:4] = 0; P[KIND], P[BULK] = kind, WIDE[kind]; P[SWAY:SWAY + 2] = tail
    if lamp2: h = P[25:28] if lamp > 0 else P[22:25]; P[L2] = 1; P[L2 + 1:L2 + 4] = h - (0, 0, .235)
    return P
BOX = ((-.62, -.95, .30), (.62, .85, 2.35))
def caps_of(P, at, yaw, s, owner):
    """a body as the shadow it throws"""
    g = lambda i: out(P[i:i + 3], at, yaw, s); sh, w = lambda i: out(P[i:i + 3] * (P[BULK], 1, 1), at, yaw, s), P[BULK]; c, h = out(P[7:10], at, yaw, s), g(40); pe = out(P[4:7] - (0, 0, .4), at, yaw, s); hr = (.19, .14, .15, .16, .15, .12)[int(P[KIND])] * s
    r = [[*pe, *c, .20 * s * w, .165 * s * w, owner], [*sh(10), *sh(13), .07 * s, .07 * s, owner], [*h, *(h + (0, 0, .02)), hr, hr, owner], [*sh(10), *g(16), .07 * s, .06 * s, owner], [*g(16), *g(22), .06 * s, .045 * s, owner], [*sh(13), *g(19), .07 * s, .06 * s, owner], [*g(19), *g(25), .06 * s, .045 * s, owner]]
    if P[KIND] == TALL: r.append([*out(P[40:43] + (0, 0, -.06), at, yaw, s), *out(P[40:43] + (0, 0, .14), at, yaw, s), .15 * s, .15 * s, owner])
    if P[KIND] == BRIM: r.append([*out(P[40:43] + (-.20, 0, .05), at, yaw, s), *out(P[40:43] + (.20, 0, .05), at, yaw, s), .07 * s, .07 * s, owner])
    return r
BLACK = [0, 0, 1]
RAMPS = {COATW: (BLACK, [0, 0, 1, 2, 14, 14], [0, 0, 1, 2, 14, 15]), HEADW: (BLACK, [0, 0, 1, 2, 14, 14], [0, 0, 1, 2, 14, 15]), DARKW: ([0, 0], [0, 0, 1, 2, 14], [0, 0, 1, 2, 15]), SCARFW: ([0, 0, 2], [0, 0, 2, 14, 14], [0, 0, 2, 14, 15]), HANDW: ([0, 0, 1], [0, 1, 2, 14, 14], [0, 1, 2, 14, 15]), PLATEW: ([0, 0, 1], [0, 1, 8, 14, 14], [0, 1, 8, 14, 15]), WLI: ([0, 0], [0, 0, 1, 14], [0, 0, 1, 14]), WLG: ([14, 14],)}
