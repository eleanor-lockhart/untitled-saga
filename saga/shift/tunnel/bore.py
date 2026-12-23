"""bore.py: the tunnel, as a place you can put other things into. Copied out of designs/round2/depths/well.py and made general: the camera may look
any way (down it, across it, along the wall, back), and loose rings and bodies made of the SAME ring can stand in it.

UNITS. The radius of the way is 1. A metre is METRE = .0062 of that (so the way is 320 m across, the tug is .097 long). x right, y along the way (deeper, outward), z up.
y = 0 is "here", which is ring number st['at']; ring k stands at y = (k - at) * S. Making `at` grow is flying down it. Put the camera near the origin.

    S .25 from one ring to the next      TH .115 how wide a ring is, along the way (18.5 m: as wide as the tug is long)
    N 180 blocks in a ring (so a block is TAU / N = .0349 of arc, 5.6 m)      LINES 90 engraved lines to a radius (so ten across a ring's width)

    st  = state('violet' | 'wrong', d=.45, at=12.3, ...)     what the place is like here. Every key is in state() below, with its meaning
    pic = view(cam, st, W, H, hoops=[...], lights=[...], scars=[...])   -> Pic: .img the engraved picture (linear light, SS times too big), .Z how far the wall (or a hoop) is along
                                                             the ray, in radii, 1e9 where there is nothing. cam is burin.Cam
    ring(st, k) -> Ring: .y .c (its middle, xyz) .n (its axis) .r(th) (radius of the hole at angle th: 1 give or take 2%) .w (= TH) .joints (the N angles where two blocks meet) .d (its colour depth) .turn
    hoop(c, axis, r, ...) -> a row for hoops=: one ring loose from the wall, drawn from any side with the wall's own width, joints, line and colours
    body(points, r, ...)  -> rows for hoops=: a long thing made of such rings, S apart, TH wide, dark between. points: a curve (n, 3). r: a number, or one for each point
    wall(st, y, th, off)  -> a point on the wall at y and angle th, `off` radii in from it; use it to lay a body along the wall
    lamp(pos, aim, half, power, reach, reg) -> a row for lights=: a cone (half its angle, degrees) that prints register reg on whatever it reaches; half=180 for a bare light. Hoops throw shadows in it.
                                                             wrap 1: only as far as a surface faces it; core: how much of its width is at full strength
    spot(pos, st, y, th, along, across, power, rake) -> a row for lights=: a soft ellipse of light lying along the wall, its middle at y and angle th. It comes in low: reg on what leans to it, then 3, 2 and black
    scar(y, th, r, n, seed, deep, gone, over) -> a row for scars=: a round mark of n cuts in the wall, healed badly: some gone, some closed, the wall's own lines drawn toward the rest
    beam(pic, cam, pos, aim, half, ..., end, taper)     the same light seen from the side, as ruled lines; `end` radii from the lamp they have run out to points      flame(pic, cam, pos, amt, reg)  the light itself, a disc and two rings
    paste(pic, img, Z, a)  lay another picture (linear, same size as pic.img) into it, nearest wins      done(pic) -> uint8 picture, W x H
    cut(...) the engraver, if you want to give it your own surfaces: see view() for how it is called.
    view(..., Rows=)  the rings of the wall, when you want to change them one by one: take rows(st), 16 numbers a ring (the list is above edge()), and give them back. Number 14 is how wide it is (three rings can
                      grow into one smooth place), 15 where a joint runs round such a one, 12 and 13 how far the light has got round it and from which angle, 10 how bright it is

WORKED EXAMPLE (uv run python saga/shift/tunnel/bore.py writes out/shift/wip/bore_example.png): a thing lying along the wall. Its rings are the wall's rings.

    st  = state('wrong', d=.45, at=7.4)
    y   = np.arange(-1.5, 7, .05); P = np.array([wall(st, q, 3.5, .17) for q in y])          # along the wall, at the lower left, its middle .17 in from it
    H   = body(P, .20, st=st, turn=.6)                                                       # its rings stand where the wall's stand, because they start from the same `at`
    cam = Cam((.25, -.3, .1), (-.35, 2.2, -.1), 24)
    pic = view(cam, st, 1280, 720, hoops=H, lights=[lamp((.1, .2, 0), (-.6, 1., -.25), 9)]); im = done(pic)

A picture with sixty rings costs about .3 s at 1280 with 8 threads; forty hoops add about half as much again."""
import sys, os, math, pathlib
from collections import namedtuple
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[2]
if str(ROOT / 'saga') not in sys.path: sys.path.insert(0, str(ROOT / 'saga'))
import numpy as np, cv2
from numba import njit, prange
import burin
from burin import Cam, ln, clamp, h2, vn, LIN, J
TAU = 2 * math.pi; METRE = .0062; SS = 2
S, TH, N, LINES = .25, .115, 180, 90.
RIN, NL, NH = .86, 6, 26          # nothing of a ring comes nearer the middle than RIN; steps in a ramp; numbers in a hoop
# ------------------------------------------------------------------ registers: for each stage of depth, dark to light. front: the face turned along the way; inner: the edge turned to the middle
def _pal(front, inner, stage): return np.stack([np.array(front), np.array(inner), np.array(inner)]).astype(np.int64), np.array(stage, float)
PALETTE = {
 # violet, magenta from .7, red to orange past .9 (round 2's, without its pale edge)
 'violet': _pal([[0, 1, 2, 3, 3, 3], [0, 1, 2, 3, 3, 3], [0, 1, 2, 3, 13, 13], [0, 1, 1, 2, 3, 13], [0, 1, 1, 2, 3, 13], [0, 1, 1, 2, 3, 13]],
                [[0, 0, 1, 2, 3, 3], [0, 0, 1, 2, 3, 13], [0, 1, 1, 2, 13, 13], [0, 1, 13, 13, 13, 14], [0, 1, 13, 13, 13, 14], [0, 13, 13, 14, 14, 14]], [.28, .57, .77, .84, .89, 1.42]),
 # the same place gone wrong: cream near, then red-magenta, then orange, all of it on black
 'wrong':  _pal([[0, 0, 1, 9, 9, 10], [0, 0, 1, 9, 9, 10], [0, 0, 1, 13, 13, 9], [0, 0, 1, 1, 13, 13], [0, 0, 1, 1, 13, 14]],
                [[0, 0, 1, 13, 13, 13], [0, 0, 13, 13, 13, 14], [0, 0, 13, 13, 13, 14], [0, 1, 13, 13, 14, 14], [0, 13, 13, 14, 14, 14]], [.20, .48, .66, .84, 1.30])}
ODD = np.array([12, 13, 11, 3, 9, 12, 11])
@njit(**J)
def step(x, a, b): q = clamp((x - a) / (b - a), 0., 1.); return q * q * (3 - 2 * q)
@njit(**J)
def rn(th, a, s): return vn(a * math.cos(th) + s * 7.3 + 90, a * math.sin(th) + s * 3.1 + 90)       # hand noise round a ring, a turns of it a radian
@njit(**J)
def block(a, i, s, d):
    """how far what stands on a ring reaches toward the middle, 0..1; a across its block (-.5..: .5)"""
    q = h2(i, s); e = abs(a); m = step(d, .25, .62); flat = 1. - .10 * q * q - .5 * step(e, .43, .5)
    if m <= 0: return flat
    if h2(i, s + 13) < .10 or h2(i // 4, s + 14) < .22: return flat * (1 - m)
    x = a + .34 * (h2(i, s + 7) - .5); tall = .58 + .52 * h2(i, s + 3); w = .23 + .11 * h2(i, s + 17); e = abs(x) / w
    sh = .70 * (1 - e ** 4) ** .5 if e < 1 else 0.; e = abs(x + .10 * (q - .5)) / .125
    hd = .74 + .24 * math.sqrt(1 - e * e) if e < 1 else 0.
    return flat * (1 - m) + max(sh, hd) * tall * m
# rows of the wall: 0 y, 1 cx, 2 cz, 3 tx, 4 tz (its tilt), 5 angle, 6 depth offset, 7 seed, 8 wear, 9 height of what stands on it (0: nothing), 10 bright, 11 wobble phase, 12 how far round it the light has got (radians each way), 13 from which angle, 14 how wide it is along the way (TH), 15 how far along that a joint runs round it (0: none; two rings grown together)
@njit(**J)
def edge(th, R, k):
    """radius of the hole at an angle, which block, where in it"""
    a = (th - R[k, 5]) / TAU * N; a += .30 * math.sin(3 * th + R[k, 11]) + .22 * math.sin(7 * th - 2 * R[k, 11]); i = math.floor(a); f = a - i - .5; i = i % N; s = R[k, 7]
    r = 1. + .006 * math.sin(2 * th + R[k, 11]) + .004 * math.sin(5 * th - R[k, 11] * 3); w = R[k, 8]
    if w > 0: q = th - R[k, 5]; r += w * (.030 * max(rn(q, 9., s) - .62, 0.) + .020 * max(rn(q, 45., s) - .80, 0.))
    return r, i, f
# old wounds: 0 y, 1 angle, 2 radius, 3 how many cuts there were, 4 seed, 5 how deep 0..1, 6 the cuts that are gone and 7 the ones that have grown over (a bit for each)
@njit(**J)
def wound(x, y, Sc, k, s):
    """a round bite that healed badly, seen at x along the way and y round it, in its own radii from its middle; s: the size of a sample.
    -> how far the skin stands up, how far the wall's lines are drawn along the way (toward the cuts), how much of the sample is the black bottom of a cut, how far things are drawn round it"""
    n = int(Sc[k, 3]); sd = Sc[k, 4]; r = math.sqrt(x * x + y * y) + 1e-9; a = math.atan2(y, x); q = r / (1 + .070 * math.cos(2 * a + sd) + .045 * math.cos(3 * a + 2.3 * sd)); X, Y = x * q / r, y * q / r
    H = .085 * (1 - step(q, .38, .78)) * (.70 + .6 * vn(x * 2.3 + sd, y * 2.3 + 9.)) - .030 * math.exp(-((q - 1.20) / .20) ** 2); pull = 0.; round_ = 0.; core = 0.; m0 = int(math.floor(a / TAU * n))
    for j in range(m0 - 1, m0 + 2):
        m = j % n
        if (int(Sc[k, 6]) >> m) & 1: continue
        over = (int(Sc[k, 7]) >> m) & 1; h1, h2_, h3, h4 = h2(m, sd), h2(m, sd + 3), h2(m, sd + 9), h2(m, sd + 13)
        al = (j + .5 + .38 * (h1 - .5)) / n * TAU; c0 = .86 + .11 * (h2_ - .5); L = .085 + .155 * h3 * h3 + .03 * h1; w = .030 + .024 * h4; g = (.55 + .45 * h2_) * Sc[k, 5]; be = al + .75 * (h4 - .5)
        ca, sa = math.cos(be), math.sin(be); u, v = X - c0 * math.cos(al), Y - c0 * math.sin(al); l = u * ca + v * sa; c = -u * sa + v * ca + (h1 - .5) * 2.2 * (l * l - .3 * L * L)
        if over: g *= .45
        e = max(abs(l) - .55 * L, 0.) / (.55 * L); A = math.exp(-e * e); H += g * .080 * A * (.62 * math.exp(-((abs(c) - 3.0 * w) / (1.5 * w)) ** 2) - math.exp(-(c / (1.9 * w)) ** 2))
        H -= g * .020 * math.exp(-(c / .055) ** 2) * step(l, .5 * L, L) * (1 - step(q, 1.15, 1.62))                                                   # the pucker goes on outward for a way
        dl = l - clamp(l, -L, L); de = math.sqrt(dl * dl + c * c) + 1e-9; f = .085 * g * de / .14 * math.exp(.5 - .5 * (de / .14) ** 2); pull -= f * (dl * ca - c * sa) / de; round_ -= f * (dl * sa + c * ca) / de
        if not over and abs(l) < L: core = max(core, clamp((w * g * math.sqrt(1 - (l / L) ** 2) * (1 + .35 * l / L) - abs(c)) / s + .5, 0., 1.))
    return H, pull, core, round_
# hoops: 0-2 middle, 3-5 axis, 6-8 e1, 9-11 e2, 12 inner radius, 13 outer radius, 14 half width, 15 seed, 16 turn, 17 depth offset, 18 bright, 19 blocks, 20 bounding radius, 21 plain (1: no line, no joint, black: the dark between two rings),
#        22 own light 0..1 (how much of its tone does not come from the place), 23 notch depth at a joint (radii), 24 how much brighter its flat sides are than the rest (0: as they come), 25 reserved
@njit(**J)
def hoop_hit(H, k, ox, oy, oz, dx, dy, dz, best):
    """nearest crossing of hoop k before `best`: (t, face 0 flat side / 1 inner / 2 outer, angle, along -1..1)"""
    px, py, pz = ox - H[k, 0], oy - H[k, 1], oz - H[k, 2]; b = px * dx + py * dy + pz * dz; c = px * px + py * py + pz * pz - H[k, 20] ** 2
    if b * b - c <= 0 or (c > 0 and b > 0): return 1e9, -1, 0., 0.
    pa, qa = px * H[k, 3] + py * H[k, 4] + pz * H[k, 5], dx * H[k, 3] + dy * H[k, 4] + dz * H[k, 5]
    pu, qu = px * H[k, 6] + py * H[k, 7] + pz * H[k, 8], dx * H[k, 6] + dy * H[k, 7] + dz * H[k, 8]
    pv, qv = px * H[k, 9] + py * H[k, 10] + pz * H[k, 11], dx * H[k, 9] + dy * H[k, 10] + dz * H[k, 11]
    r1, r2, h, nb, cut_ = H[k, 12], H[k, 13], H[k, 14], H[k, 19], H[k, 23]; t0 = best; fc = -1; an = 0.; al = 0.
    for s in (-1., 1.):                                                             # the two flat sides
        if abs(qa) < 1e-9: break
        t = (s * h - pa) / qa
        if t <= 1e-4 or t >= t0: continue
        u, v = pu + qu * t, pv + qv * t; r = math.sqrt(u * u + v * v)
        if r < r1 or r > r2: continue
        a = math.atan2(v, u)
        if cut_ > 0:
            f = (a - H[k, 16]) / TAU * nb; f -= math.floor(f + .5)
            if abs(f) < .07 and (r > r2 - cut_ or r < r1 + cut_): continue
        t0 = t; fc = 0; an = a; al = s
    A = qu * qu + qv * qv; B = pu * qu + pv * qv
    if A > 1e-12:
        C2 = pu * pu + pv * pv - r2 * r2; q = B * B - A * C2
        if q > 0:                                                                   # outside of it
            t = (-B - math.sqrt(q)) / A; a = pa + qa * t
            if 1e-4 < t < t0 and abs(a) <= h: t0 = t; fc = 2; an = math.atan2(pv + qv * t, pu + qu * t); al = a / h
        if r1 > 0:
            C1 = pu * pu + pv * pv - r1 * r1; q = B * B - A * C1
            if q > 0:                                                               # inside of it
                t = (-B + math.sqrt(q)) / A; a = pa + qa * t
                if 1e-4 < t < t0 and abs(a) <= h: t0 = t; fc = 1; an = math.atan2(pv + qv * t, pu + qu * t); al = a / h
    return (t0, fc, an, al) if fc >= 0 else (1e9, -1, 0., 0.)

@njit(parallel=True, fastmath=True, cache=True)
def look(H, W, C, R, V, Lt, Hp, Sc):
    """every ray: the nearest of the rings of the wall, the hoops and the black. V: 0 depth at the eye, 1 depth gained a radius, 2 the black's distance (0: none), 3 its radius, 4-5 its middle, 6 rings a frame, 7 turn of the light,
    8 the least of it that gets everywhere, 9 lines, 10-11 how the burning falls off and its strength, 12 haze, 13 the deepest colour that can be seen, 14 odd, 15 calm, 16 bright, 17 where the light comes from (angle)"""
    M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); K = np.zeros((H, W), np.float32); G = np.full((H, W), 15, np.int16); Z = np.full((H, W), 1e9, np.float32)
    P = np.ones((H, W), np.float32); D = np.zeros((H, W), np.float32); Q = np.zeros((H, W), np.float32); B = np.zeros((H, W), np.float32)
    n = R.shape[0]; nh = Hp.shape[0]; ns = Sc.shape[0]; foc = C[12] * W; i0 = 0
    while i0 < n - 1 and R[i0, 0] + R[i0, 14] < C[1]: i0 += 1
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W
            dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; g = ln(dx, dy, dz); dx /= g; dy /= g; dz /= g; zc = 1 / g * C[12]   # zc: how much of a step goes straight ahead
            # ---- hoops first: whatever they leave is the wall's
            th_ = 1e9; hk = -1; hf = -1; ha = 0.; hl = 0.
            for k in range(nh):
                t, fc, a, al = hoop_hit(Hp, k, C[0], C[1], C[2], dx, dy, dz, th_)
                if fc >= 0 and t < th_: th_ = t; hk = k; hf = fc; ha = a; hl = al
            # ---- the wall
            tb = 1e9
            if V[2] > 0 and dy > 1e-6:
                t = (V[2] - C[1]) / dy; u, v = C[0] + dx * t - V[4], C[2] + dz * t - V[5]
                if t > 0 and u * u + v * v < V[3] ** 2: tb = t
            tw = 1e9; wk = -1; face = 0; th = 0.; w = 0.; up = 0.; rho = 1.; b = 0; f = 0.; up1 = dy >= 0; k = i0 if up1 else min(i0 + 1, n - 1); q2 = dx * dx + dz * dz
            while 0 <= k < n:
                tx, tz = R[k, 3], R[k, 4]; den = dy - tx * dx - tz * dz
                if abs(den) < 1e-7: den = 1e-7 if up1 else -1e-7
                e0 = (R[k, 0] + tx * (C[0] - R[k, 1]) + tz * (C[2] - R[k, 2]) - C[1]) / den; e1 = e0 + R[k, 14] / den; ta, tz_ = min(e0, e1), max(e0, e1)
                if ta > tb or ta > th_: break
                if tz_ <= 0: k += 1 if up1 else -1; continue
                pu, pv = C[0] - R[k, 1], C[2] - R[k, 2]; t0 = max(ta, 0.); u, v = pu + dx * t0, pv + dz * t0; r2 = u * u + v * v; up = 0.
                if ta > 0 and r2 > RIN * RIN:                                                       # the face
                    rho = math.sqrt(r2); th = math.atan2(v, u); e, b, f = edge(th, R, k); w = rho - e; d = V[0] + V[1] * ta + R[k, 6]
                    if w < 0 and R[k, 9] > 0 and w > -R[k, 9] * 1.1: up = R[k, 9] * block(f, b, R[k, 7], d)
                    if w + up >= 0: tw = ta; wk = k; face = 0; break
                if q2 > 1e-12:                                                                      # the edge turned to the middle
                    bb = pu * dx + pv * dz; e = 1.; t = 0.
                    for _ in range(3):
                        cc = pu * pu + pv * pv - e * e; q = bb * bb - q2 * cc
                        if q < 0: q = 0.
                        t = (-bb + math.sqrt(q)) / q2; u, v = pu + dx * t, pv + dz * t; th = math.atan2(v, u); e, b, f = edge(th, R, k)
                    if t <= tz_ and t > 1e-4: tw = max(t, t0); wk = k; face = 1; rho = e; w = clamp((tw - e0) / (e1 - e0), 0., 1.); break
                k += 1 if up1 else -1
            if tb < tw and tb < th_: M[j, i] = -2; Z[j, i] = tb; continue
            if wk < 0 and hk < 0: continue
            hoopy = th_ < tw; t = th_ if hoopy else tw; x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; px = t / foc / zc if zc > 0 else t / foc
            far_ = abs(y - C[1]) if not hoopy else t
            if hoopy:
                # the light is the place's own: take it from the nearest ring of the wall
                m = min(max(int((y - R[0, 0]) / S), 0), n - 1); th = math.atan2(z - R[m, 2], x - R[m, 1]); d = V[0] + V[1] * t + Hp[hk, 17]
            else: d = V[0] + V[1] * (t if hoopy else max(far_, t * .8)) + R[wk, 6]
            far = step(d, .62, .98); arm = .5 + .5 * math.cos(th - V[17] + V[7] + (.55 + .35 * far) * far_); arm = V[8] + (1 - V[8]) * arm
            glow = math.exp(-max(V[2] - y, 0.) * V[10]) * V[11] if V[2] > 0 else math.exp(-max(6. - t, 0.) * V[10]) * V[11]; fog = math.exp(-max(t - 1.4, 0.) * V[12])
            spw = V[6] * S * math.sqrt(max(1 - dy * dy, 0.)) / t * C[12]                               # how far the wall moves on the page in one frame, in widths of the picture
            litf = (1.35 - .06 * step(d, .15, .4) - 1.0 * step(d, .55, 1.)) * (.40 - .34 * far + (.66 + .20 * far) * arm) * fog + .20 * glow * arm
            liti = (.20 + .22 * step(d, .1, .5) + .30 * step(d, .5, 1.)) * ((.45 + .6 * (1 - arm)) * (1 - far) + (.04 + .92 * arm) * far) * (fog * .8 + .2) + glow * ((.36 + .46 * arm) * (1 - far) + (.03 + .85 * arm) * far)
            nx = ny = nz = 0.; bent = 1.
            if hoopy:
                sd = Hp[hk, 15]; ro = Hp[hk, 13] if hf == 2 else Hp[hk, 12]; nb = Hp[hk, 19]; a = (ha - Hp[hk, 16]) / TAU * nb; b = math.floor(a); f = a - b - .5; b = int(b % nb); cu, cv = math.cos(ha), math.sin(ha)
                ex, ey, ez = cu * Hp[hk, 6] + cv * Hp[hk, 9], cu * Hp[hk, 7] + cv * Hp[hk, 10], cu * Hp[hk, 8] + cv * Hp[hk, 11]
                if hf == 0:
                    qx, qy, qz = x - Hp[hk, 0], y - Hp[hk, 1], z - Hp[hk, 2]; rho = ln(qx, qy, qz); nx, ny, nz = hl * Hp[hk, 3], hl * Hp[hk, 4], hl * Hp[hk, 5]; w = abs(rho - Hp[hk, 12]); tone = litf * (.06 + math.exp(-w / (S * .6))); ph = rho * V[9]; arc = rho
                    if Hp[hk, 12] <= 0: tone = litf * .8
                else:
                    sg = 1. if hf == 2 else -1.; nx, ny, nz = sg * ex, sg * ey, sg * ez; w = .5 + .5 * hl; ph = w * TH * V[9] * Hp[hk, 14] * 2 / TH; arc = ro
                    m = min(max(int((y - R[0, 0]) / S), 0), n - 1); qx, qz = R[m, 1] - x, R[m, 2] - z; q = math.sqrt(qx * qx + qz * qz) + 1e-9; fac = clamp((nx * qx + nz * qz) / q, 0., 1.); tone = liti * (.35 + .75 * fac) * (.80 + .3 * w)
                    if hf == 2: tone += litf * .35 * max(-ny * (1. if dy >= 0 else -1.), 0.)
                if hf == 0 and Hp[hk, 24] > 0: tone *= Hp[hk, 24]
                tone = (tone * (1 - Hp[hk, 22]) + Hp[hk, 22]) * Hp[hk, 18] * (1. + .07 * (h2(b // 12, sd + 23) - .5) + .30 * (rn(ha, 5., sd) * .6 + rn(ha, 17., sd) * .4 - .5))
                if Hp[hk, 21] > 0: tone *= 1 - Hp[hk, 21]
                M[j, i] = (int(sd) % 4000) * 4 + (0 if hf == 0 else 2)
            else:
                sd = R[wk, 7]; arc = rho
                if face == 0:
                    tone = litf * (.06 + 1.0 * math.exp(-max(w, 0.) / (S * (.60 + .25 * step(d, .2, .45))))); ph = (rho - 1 + (up if w < 0 else 0.)) * V[9] + 1.5 * h2(b // 12, sd + 5) * step(d, .1, .6); ny = -1. if dy >= 0 else 1.
                    if w < 0: q = step(d, .2, .5); tone *= 1 - q * (.10 + .34 * h2(b, sd + 41)); ph = rho * V[9]
                else: tone = liti * (.80 + .3 * w) if R[wk, 14] < TH * 1.5 else min(liti * (.80 + .3 * w) + .80 * litf * math.exp(-w * R[wk, 14] / .085), .79); ph = w * R[wk, 14] * V[9]; nx, nz = -math.cos(th), -math.sin(th)
                tone *= R[wk, 10] * (1. + .07 * (h2(b // 12, sd + 23) - .5) + (.10 + .30 * step(d, .15, .5) - .22 * step(d, .75, 1.)) * (rn(th, 5., sd) * .6 + rn(th, 17., sd) * .4 - .5))
                if R[wk, 14] > TH * 1.5 and face == 1: tone = min(tone, .76)
                if R[wk, 12] < 4: a = th - R[wk, 13]; a -= TAU * math.floor(a / TAU + .5); tone *= step(R[wk, 12] - abs(a), 0., .55)
                if V[14] > 0 and face == 1: Q[j, i] = V[14] * step(d, .50, .58) * step(-d, -.84, -.74) * (.25 + .75 * arm)
                M[j, i] = (int(sd) % 4000) * 4 + face
            tone *= V[16]
            # ---- old wounds: the wall's own lines are drawn toward the cuts, and what has healed stands a little proud
            mark = 0.; hx = 0.; hy = 0.; jt = 1e9; drawn = 0.
            if face == 1 and not hoopy: jt = w * R[wk, 14] - R[wk, 15] if R[wk, 15] > 0 else 1e9
            if ns > 0 and not hoopy:
                for k in range(ns):
                    rs = Sc[k, 2]; a0 = (y - Sc[k, 0]) / rs; b0 = th - Sc[k, 1]; b0 -= TAU * math.floor(b0 / TAU + .5); b0 *= rho / rs
                    if a0 * a0 + b0 * b0 > 3.2 or (face == 0 and w > .05): continue
                    e = max(.02, px / rs); h0, a, mark, drawn = wound(a0, b0, Sc, k, px / rs + 1e-9); h1, a1, q, u = wound(a0 + e, b0, Sc, k, 1.); h2_, a2, q, u = wound(a0, b0 + e, Sc, k, 1.); drawn *= rs; hx = (h1 - h0) / e; hy = (h2_ - h0) / e
                    ph += V[9] * rs * (h0 - a); jt += rs * (h0 - a); q = math.sqrt((1 + hx - (a1 - a) / e) ** 2 + .5 * (hy - (a2 - a) / e) ** 2); bent = clamp(q, .4, 2.5)
                    tone = min(tone * clamp(1 + .5 * hx, .5, 1.4), max(tone, .77)) * (1 - .5 * mark); break
            # ---- the joint between two blocks: some are tight, some have opened
            if jt < 1e8 and jt > 0: b = (b + 77) % N; ph += .5
            q = h2(b, sd + 31); gap = (.5 - f) * TAU / N * (arc if not hoopy else 1.) + drawn; wide = .0010 + .012 * max(q - .85, 0.) if q > .72 else -1.; seam = (gap < wide and gap > -.004 and TAU / N / px > 9) or abs(jt) < .0036
            if seam: tone *= .3
            # ---- the lights that people and other things carry
            for k in range(Lt.shape[0]):
                if Lt[k, 8] <= 0: continue
                lx, ly, lz = Lt[k, 0] - x, Lt[k, 1] - y, Lt[k, 2] - z; q = ln(lx, ly, lz) + 1e-9; lx /= q; ly /= q; lz /= q
                if Lt[k, 12] > 0:                                                                            # a spot that lies along the wall: 3-5 its middle, 6 its reach along the way, 7 round it, 13 the angle it is at
                    cu, cv = math.cos(Lt[k, 13]), math.sin(Lt[k, 13]); e = -(lx * cu + lz * cv)
                    if e < .02: continue
                    e = ((Lt[k, 3] - Lt[k, 0]) * cu + (Lt[k, 5] - Lt[k, 2]) * cv) / e; a = (Lt[k, 1] - ly * e - Lt[k, 4]) / Lt[k, 6]; e = ((Lt[k, 2] - lz * e - Lt[k, 5]) * cu - (Lt[k, 0] - lx * e - Lt[k, 3]) * cv) / Lt[k, 7]; a = 1 - step(math.sqrt(a * a + e * e), .25, 1.)
                else: co = -(lx * Lt[k, 3] + ly * Lt[k, 4] + lz * Lt[k, 5]); a = step(co, Lt[k, 6], Lt[k, 7]) if Lt[k, 6] > -1 else 1.
                if a <= 0: continue
                nl = nx * lx + ny * ly + nz * lz
                if not hoopy and face == 0 and w > .004:                                                    # deep in the gap between two rings the nearer one stands in the way
                    m = wk - 1 if Lt[k, 1] < y else wk + 1
                    if 0 <= m < n:
                        a = R[m, 0] + (R[m, 14] if Lt[k, 1] < y else 0.)
                        if (a - y) * (a - Lt[k, 1]) < 0:
                            a = (a - y) / (Lt[k, 1] - y); u, v = x + a * (Lt[k, 0] - x) - R[m, 1], z + a * (Lt[k, 2] - z) - R[m, 2]
                            if u * u + v * v > 1.: continue
                if nl <= 0 and Lt[k, 11] + Lt[k, 12] > 0: continue
                lam = Lt[k, 8] * a / (1 + (q / Lt[k, 9]) ** 2) * (1 - Lt[k, 11] + Lt[k, 11] * max(nl, 0.))
                if Lt[k, 12] > 0:                                                                            # what of it a surface takes depends on how it leans
                    e = -math.sin(th) * lx + math.cos(th) * lz; e = -(hx * ly + hy * e) / (math.sqrt(ly * ly + e * e) + .12) if not hoopy else 0.
                    lam = a * clamp(.78 * Lt[k, 8] + Lt[k, 12] * e * (1. if e > 0 else 1.6), 0., 1.) * (1. if face == 1 or hoopy else step(nl, .08, .5))
                    if mark > 0: tone *= 1 - mark * min(lam * 2 + a, 1.)
                if lam < .04: continue
                hid = False
                for m in range(nh):
                    if m == hk and hoopy: continue
                    if hoop_hit(Hp, m, x, y, z, lx, ly, lz, q - .004)[1] >= 0: hid = True; break
                if hid: continue
                if seam: lam *= .3
                lam *= 1 - mark
                if lam > K[j, i]: K[j, i] = min(lam, 1.); G[j, i] = int(Lt[k, 10]) + (100 if Lt[k, 12] > 0 else 0)
            T[j, i] = max(tone, 0.); F[j, i] = ph; Z[j, i] = t; D[j, i] = min(d, V[13]); P[j, i] = (1 + .35 * spw * 1280 + .8 * math.exp(-((t - .9) / .9) ** 2)) / bent; B[j, i] = step(spw * V[15] * .5, .0026, .0050)
    return M, T, F, K, G, Z, P, D, Q, B

@njit(**J)
def ruled(x, r, fr, px):
    """how much of a sample the line covers, when lines cover x of the page; every second line is on its way out (fr)"""
    if x <= 0: return 0.
    if x >= 1: return 1.
    if px > .45: return x
    a = clamp((min(x * .25 * (1 + fr), .5) - min(r, 1 - r)) / px + .5, 0., 1.); thin = x * .25 * (1 - fr)
    return max(a, clamp((thin - abs(r - .5)) / px + .5, 0., 1.)) if thin > .15 * px else a
@njit(parallel=True, fastmath=True, cache=True)
def cut(M, T, F, K, G, D, P, Q, B, base, gap, lin, ramps, stage, full=.72):
    """the printer's pass. M surface (id * 4 + kind; -1 nothing), T tone 0..1, F phase in lines, K how much a carried light covers and G its register, D depth of colour, P pitch, B 0 lines .. 1 flat bands. full: how much of the page a carried light covers where it is strongest; what is between its lines is black"""
    H, W = M.shape; out = np.zeros((H, W, 3), np.float32); ns = len(stage)
    for j in prange(H):
        for i in range(W):
            m = M[j, i]
            if m < 0:
                for c in range(3): out[j, i, c] = lin[0, c]
                continue
            f = F[j, i]; gx = 1e9; gy = 1e9
            if i > 0 and M[j, i - 1] == m: gx = abs(f - F[j, i - 1])
            if i < W - 1 and M[j, i + 1] == m: gx = min(gx, abs(f - F[j, i + 1]))
            if j > 0 and M[j - 1, i] == m: gy = abs(f - F[j - 1, i])
            if j < H - 1 and M[j + 1, i] == m: gy = min(gy, abs(f - F[j + 1, i]))
            if gx > 1e8: gx = 0.
            if gy > 1e8: gy = 0.
            g = math.sqrt(gx * gx + gy * gy) + 1e-7
            lv = math.log2(g * P[j, i] * base); o = math.floor(lv); fr = lv - o; s = f / 2.0 ** o * .5; r = s - math.floor(s); px = g / 2.0 ** o * .5
            u = clamp(T[j, i], 0., .9999) * (NL - 1); k = int(u); u = clamp((u - k - gap) / (1 - 2 * gap), 0., 1.); d = D[j, i]; q = 0
            while q < ns - 2 and d > stage[q + 1]: q += 1
            mix = clamp((d - stage[q]) / (stage[q + 1] - stage[q]), 0., 1.); face = m & 3; sh = 1 + 40 * B[j, i] ** 2; u = clamp((u - .5) * sh + .5, 0., 1.); mix = clamp((mix - .5) * sh + .5, 0., 1.); odd = clamp((Q[j, i] - .5 * min(B[j, i] * 2, 1.)) * sh, 0., 1.)
            kk = K[j, i]; o2 = G[j, i]; a5 = 0.
            if o2 >= 100:                                                                 # a raking light: 2, 3 and then its own colour as a surface turns to it; where it ends, lines of 2 that run out to points over the wall's own
                e = clamp(T[j, i], 0., 1.) * 5; e = e / 6 if e < 2 else min(1 / 3. + (e - 2) / 3, 2 / 3.); v = min(kk, .9999); o2 -= 100; kk = 0.
                if v > e and v >= 1 / 3.:
                    top = v >= 2 / 3.; a5 = ruled(clamp((v * 3 - (2 if top else 1) - gap) / (1 - 2 * gap), 0., 1.), r, fr, px); o1 = 3 if top else 2; o2 = o2 if top else 3
                    for c in range(3): out[j, i, c] = lin[o1, c] * (1 - a5) + lin[o2, c] * a5
                    continue
                if v > e: a5 = ruled((v - e) / (1 / 3. - e), r, fr, px)
            a0, a1, a2, a3 = ruled(u, r, fr, px), ruled(mix, r, fr, px), ruled(min(kk * full, 1.), r, fr, px), ruled(odd, r, fr, px); a4 = max(a2, ruled(min(kk * 2.2, 1.), r, fr, px)); o3 = ODD[(m >> 2) % 7]
            for c in range(3):
                h0 = lin[ramps[face, q, k + 1], c]; h1 = lin[ramps[face, q + 1, k + 1], c]
                x0 = lin[ramps[face, q, k], c] * (1 - a0) + h0 * a0; x1 = lin[ramps[face, q + 1, k], c] * (1 - a0) + h1 * a0
                out[j, i, c] = (((x0 * (1 - a1) + x1 * a1) * (1 - a3) + lin[o3, c] * a3) * (1 - a4) + lin[0, c] * (a4 - a2) + lin[o2, c] * a2) * (1 - a5) + lin[2, c] * a5
    return out

# ------------------------------------------------------------------ the place
def hs(i, s): v = math.sin(i * 127.1 + s * 311.7) * 43758.5453; return v - math.floor(v)
def sm(x, a, b): q = min(max((x - a) / (b - a), 0), 1); return q * q * (3 - 2 * q)
def state(look='violet', d=.45, at=0., **kw):
    """what the place is like here. Give any of these by name:"""
    st = dict(look=look, d=d, at=at,
              gain=.09,                         # how much deeper the colour gets with every radius of distance
              cap=9.,                           # the deepest colour allowed (.77 keeps red and orange out of 'violet')
              lean=1., bend=1.,                 # how the way curves off to the right (- left) and down, ahead. 0, 0: straight
              sway=0.,                          # turns: the slipped rings drift round their places as this grows
              spin=0.,                          # radians: rings with things standing on them turn, every other one the other way
              slip=1.,                          # 0: all rings on one middle and square to the way .. 1 as round 2 .. 2: broken, out of step
              black=(9., .9),                   # the black middle: how far, how big (radii). None: no black, only distance
              glow=.55, fall=.55,               # the burning that comes from the middle, and how fast it falls off
              haze=.19,                         # how soon distance takes the light
              turn=.5, side=2.2,                # radians: where round the way the light lies
              fill=0.,                          # 0: one side of the way is dark .. 1 lit all round
              bright=1.,                        # all of its tone
              rate=0., calm=2.,                 # rings a frame going past, and how readily fast lines close into flat bands (never above 3 flashes a second: leave it at 2)
              odd=0.,                           # the passage of other colours between violet and red
              up=None,                          # a function of (rings ahead of here) -> 0..1, how far that ring is lit
              ahead=15., back=1.2,              # how far along the way rings are made, radii
              skip=())                          # numbers of rings that are not there (one that has come out of the wall)
    for k in kw: assert k in st, k
    st.update(kw); return st
def axis(st, y): return .0035 * st['lean'] * y * abs(y), -.030 * st['bend'] * y * abs(y)
def _row(st, k):
    q = k - st['at']; y = q * S; d = st['d'] + st['gain'] * abs(y); near = min(1., 2.4 / max(abs(y), .1)); slip = sm(d, .20, .55) * st['slip']; stand = k % 3 == 1
    a = TAU * (hs(k, 1) + st['sway'] * (1 if hs(k, 2) > .5 else -1)); r = (.115 - .045 * sm(d, .6, 1.)) * slip * near * (.35 + .65 * hs(k, 3)); cx, cz = axis(st, y)
    tl = .10 * slip * near * hs(k, 12); b = TAU * (hs(k, 4) + st['sway']); way = (1. if k % 2 else -1.) if stand else (.25 * (hs(k, 5) - .5)); up = st['up'](q) if st['up'] else 1.
    return [y, cx + r * math.cos(a), cz + r * math.sin(a), tl * math.cos(b), tl * math.sin(b), way * st['spin'] * min(slip, 1.) + slip * hs(k, 6) * TAU / N, .04 * (hs(k, 8) - .5) * slip, k % 4000 + 1, max(1 - sm(d, .15, .5), 0.), .050 if stand else 0., (.92 + .16 * hs(k, 9)) * up, TAU * hs(k, 10), 9., 0., TH, 0.]
def rows(st): return np.array([_row(st, k) for k in range(math.ceil(st['at'] - st['back'] / S), math.ceil(st['at'] + st['ahead'] / S)) if k not in st['skip']], float)
Ring = namedtuple('Ring', 'k y c n r w joints d turn')
def ring(st, k):
    """ring number k of the wall, as it stands now"""
    w = np.array([_row(st, k)], float); n = np.array([-w[0, 3], 1., -w[0, 4]]); n /= np.linalg.norm(n); r = lambda th: edge(float(th), w, 0)[0]
    th = w[0, 5] + (np.arange(N) + .0) * TAU / N                                                    # joints: where a + the hand's error is a whole number
    for _ in range(4): th = w[0, 5] + (np.arange(N) - .30 * np.sin(3 * th + w[0, 11]) - .22 * np.sin(7 * th - 2 * w[0, 11])) * TAU / N
    return Ring(k, w[0, 0], np.array([w[0, 1], w[0, 0], w[0, 2]]), n, r, TH, th, st['d'] + st['gain'] * abs(w[0, 0]) + w[0, 6], w[0, 5])
def wall(st, y, th, off=0.):
    """a point `off` in from the wall, at y along the way and angle th round it (0 right, TAU/4 up)"""
    cx, cz = axis(st, y); return np.array([cx + (1 - off) * math.cos(th), y, cz + (1 - off) * math.sin(th)])
def hoop(c, axis_=(0, 1, 0), r=1., thick=.06, width=TH, seed=7, turn=0., d=0., bright=1., plain=0., own=0., notch=0., up=(0, 0, 1), sides=0.):
    """c its middle, axis_ the way through it, r its outer radius, thick how thick its wall is (>= r: a solid drum), turn radians round its axis, d deeper (+) or shallower than the place, bright times the place's light, notch: how deep its joints are cut in silhouette, sides: how much brighter its flat sides are than its inner and outer face (0: as they come)"""
    a = np.array(axis_, float); a /= np.linalg.norm(a); u = np.array(up, float); u -= a * (u @ a)
    if np.linalg.norm(u) < 1e-6: u = np.array([1., 0, 0]); u -= a * (u @ a)
    e1 = np.cross(a, u); e1 /= np.linalg.norm(e1); e2 = np.cross(a, e1); return [*c, *a, *e1, *(-e2), max(r - thick, 0.), r, width / 2, seed, turn, d, bright, max(round(N * r), 5), math.hypot(r, width / 2), plain, own, notch, sides, 0.]
def body(points, r, st=None, turn=0., phase=None, thick=None, core=.93, d=0., bright=1., seed=300, notch=0., own=0.):
    """a long thing: rings TH wide and S apart along a curve, darkness between them. With st, its rings stand where the wall's stand (when it runs along the way). turn: radians, a number or f(k)"""
    p = np.array(points, float); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]); R_ = np.full(len(p), r, float) if np.isscalar(r) else np.array(r, float)
    if phase is None: phase = 0. if st is None else (-(p[0, 1] + st['at'] * S) % S) + TH / 2
    at = np.arange(phase, s[-1], S); g = lambda q: np.array([np.interp(q, s, p[:, c]) for c in range(3)]); out = []; k0 = 0 if st is None else math.floor(p[0, 1] / S + st['at'] + .5)
    for i, q in enumerate(at):
        k = k0 + i; e = .02; a = g(min(q + e, s[-1])) - g(max(q - e, 0)); rr = float(np.interp(q, s, R_)); tk = rr if thick is None else thick
        if rr <= .004: continue
        out.append(hoop(g(q), a, rr, tk, TH, seed + k, turn(k) if callable(turn) else turn * (hs(k, 5) - .5) * 2, d, bright * (.92 + .16 * hs(k, 9)), 0., own, notch))
        m = q + S / 2
        if m < s[-1]: a = g(min(m + e, s[-1])) - g(max(m - e, 0)); out.append(hoop(g(m), a, float(np.interp(m, s, R_)) * core, 9., S - TH + .004, seed + k + 1500, 0., d, bright, .8))
    return out
def lamp(pos, aim=(0, 1, 0), half=8.5, power=1., reach=1.6, reg=15, wrap=0., core=.55):
    """wrap 0: it prints evenly on whatever it reaches (round 2's lamp) .. 1: only as far as a surface faces it. core: how much of its width is at full strength"""
    a = np.array(aim, float); a /= np.linalg.norm(a); c = (-2., -2.) if half >= 180 else (math.cos(math.radians(half * 1.15)), math.cos(math.radians(half * core))); return [*pos, *a, *c, power, reach, reg, wrap, 0., 0.]
def spot(pos, st, y, th, along, across, power=1., rake=.6, reg=15):
    """a row for lights=: a soft ellipse of light lying along the wall, its middle at y and angle th. It comes in low: what leans to it is reg, then 3, 2 and black as things lean away. Old wounds show in it"""
    return [*pos, *wall(st, y, th), along, across, power, 9., reg, 0., rake, th]
def scar(y, th, r, n=22, seed=1, deep=1., gone=(), over=()):
    """a row for scars=: a round bite in the wall that healed badly, its middle at y and angle th; n cuts once, those in `gone` are not there any more, those in `over` have closed"""
    return [y, th, r, n, seed, deep, sum(1 << k for k in gone), sum(1 << k for k in over)]
class Pic: pass
def view(cam, st, W, H, hoops=(), lights=(), scars=(), ss=SS, pitch=8., Rows=None):
    """Rows: the rings of the wall if you have changed them yourself (rows(st), 16 numbers each, nearest y first)"""
    w, h = W * ss, H * ss; o = Pic(); o.W, o.H, o.ss, o.st, o.cam = W, H, ss, st, cam; bk = st['black'] or (0., 0.); cx, cz = axis(st, bk[0]); ramps, stage = PALETTE[st['look']]
    V = np.array([st['d'], st['gain'], bk[0], bk[1], cx, cz, st['rate'], st['turn'], st['fill'], LINES, st['fall'], st['glow'], st['haze'], st['cap'], st['odd'], st['calm'], st['bright'], st['side']], float)
    arr = lambda q, n: np.array(q, float).reshape(-1, n); M, T, F, K, G, Z, P, D, Q, B = look(h, w, cam.row(), rows(st) if Rows is None else np.asarray(Rows, float), V, arr(lights, 14), arr(hoops, NH), arr(scars, 8))
    o.img = cut(M, T, F, K, G, D, P, Q, B, pitch * w / 1920, .08, LIN, ramps, stage); o.Z = Z; o.M = M; o.T = T; return o
def project(cam, p, W, H):
    v = np.array(p, float) - cam.eye; d = v @ cam.f; f = W * cam.mm / 36; return W / 2 + f * (v @ cam.r) / d, H / 2 - f * (v @ cam.u) / d
def paste(pic, img, Z, a=None):
    """another picture into this one, nearest wins. a: how much of each sample it covers"""
    k = (Z < pic.Z).astype(np.float32) * (1. if a is None else a); pic.img = pic.img * (1 - k[..., None]) + img * k[..., None]; pic.Z = np.where((k > .5), Z, pic.Z)
def done(pic): return burin.down(pic.img, pic.ss)
def flame(pic, cam, pos, amt=1., reg=15, r=3.4, rings=2, step_=5., fat=1.2):
    """a kept light: a disc and engraved rings round it, thinning (pixels of a 1920 frame)"""
    img = pic.img; H, W = img.shape[:2]; x, y = project(cam, pos, W, H); k = W / 1920; m = int((r + step_ * (rings + 1)) * k) + 2; x0, x1, y0, y1 = max(int(x) - m, 0), min(int(x) + m, W), max(int(y) - m, 0), min(int(y) + m, H)
    if x1 <= x0 or y1 <= y0 or amt <= 0: return
    jj, ii = np.mgrid[y0:y1, x0:x1]; d = np.hypot(ii + .5 - x, jj + .5 - y) / k; a = np.clip((r * amt - d) * k + .5, 0, 1)
    for q in range(1, rings + 1): a = np.maximum(a, np.clip((fat * (amt - (q - 1) / rings) / 2 - abs(d - r - q * step_)) * k + .5, 0, 1))
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a[..., None]) + LIN[reg] * a[..., None]
@njit(parallel=True, fastmath=True, cache=True)
def _beam(img, Z, C, S0, A, tanh, k, n, reach, lin, near, reg, end, taper):
    H, W = Z.shape
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; vx, vy, vz = C[3] * C[12] + C[6] * sx + C[9] * sy, C[4] * C[12] + C[7] * sx + C[10] * sy, C[5] * C[12] + C[8] * sx + C[11] * sy
            q = ln(vx, vy, vz); dx, dy, dz = vx / q, vy / q, vz / q; wx, wy, wz = C[0] - S0[0], C[1] - S0[1], C[2] - S0[2]
            b = dx * A[0] + dy * A[1] + dz * A[2]; d0 = dx * wx + dy * wy + dz * wz; e = A[0] * wx + A[1] * wy + A[2] * wz; den = 1 - b * b
            if den < 1e-6: continue
            t = (b * e - d0) / den; u = (e - b * d0) / den
            if u <= near or t <= 0 or t > Z[j, i] or u > min(reach * 14, end): continue
            cx, cy, cz = dy * A[2] - dz * A[1], dz * A[0] - dx * A[2], dx * A[1] - dy * A[0]; D = (cx * wx + cy * wy + cz * wz) / math.sqrt(den); q = D / (u * tanh)
            if abs(q) >= 1: continue
            c = k * math.sqrt(1 - q * q) * math.exp(-u / reach) * min(1., taper * (1 - u / end)); f = (math.asin(q) / math.pi + .5) * n; r = abs(f - math.floor(f) - .5); px = n * (t / (C[12] * W)) / (u * tanh * 3.14 * max(math.sqrt(1 - q * q), .1)) + 1e-9
            a = clamp((c * .5 - r) / px + .5, 0., 1.) * min(c / px, 1.) if px < .5 else c
            for h in range(3): img[j, i, h] = img[j, i, h] * (1 - a) + lin[reg, h] * a
def beam(pic, cam, pos, aim, half=8.5, k=.62, n=7, reach=.75, near=.02, reg=15, end=1e6, taper=1.6):
    """n lines, k how much of the beam they cover at the lamp, reach: where a third of that is left, end: where they have come to points, taper: how suddenly (1.6 slowly, 2.5 only near the end)"""
    a = np.array(aim, float); a /= np.linalg.norm(a); _beam(pic.img, pic.Z, cam.row(), np.array(pos, float), a, math.tan(math.radians(half)), k, n, reach, LIN, near, reg, end, taper)

if __name__ == '__main__':
    import time
    st = state('wrong', d=.45, at=7.4); y = np.arange(-1.5, 7, .05); P = np.array([wall(st, q, 3.5, .17) for q in y]); H = body(P, .20, st=st, turn=.6); cam = Cam((.25, -.3, .1), (-.35, 2.2, -.1), 24); L = [lamp((.1, .2, 0), (-.6, 1., -.25), 9)]
    for _ in range(2): t = time.time(); pic = view(cam, st, 1280, 720, hoops=H, lights=L); im = done(pic); print('%.2f s, %d hoops' % (time.time() - t, len(H)))
    st = state('violet', d=.45, at=7.4, black=None, glow=0.); cam = Cam((0, -.2, -.55), (.6, .5, .2), 24); im2 = done(view(cam, st, 1280, 720, hoops=[hoop((.1, .75, .1), (.5, .8, .25), .62, .07, seed=9)], lights=[lamp((-.2, .4, .1), (.6, .5, .3), 10)], scars=[scar(.55, .6, .05, 15, 3)]))
    out = ROOT / 'out/shift/wip/bore_example.png'; out.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(out), np.vstack([im, im2])[..., ::-1]); print(out)
