"""The warship's people go out. B4 the lamps, Y2 the rays, Y3 the search, Y5 nothing found, Y6 the domes. The machines are ../common/empire.py; the soldiers' moving hands are lampmen.py."""
import crimson, old; old.use('!shift/common', 'shift/host')
import math, numpy as np, burin, empire as E
from burin import Cam, light, clamp, LIN
from numba import njit
from clock import cue, SUN
from ease import sm, mix, two, keys
import lampmen as M, hkit
V = lambda *a: np.array(a, float)
def unit(v): v = np.array(v, float); return v / np.linalg.norm(v)
Level = E.Level
# ------------------------------------------------------------------ B4: the lamps
GAP, MOUTH, HIGH, ASIDE = 4.4, .37, 1.45, .30                                                                  # from fighter to fighter; how far the mouth of the drum is before him; the height of its middle; how far he stands to our side of it
FLOORM, OFF = 6, 10
@njit(fastmath=True)
def b4_cell(y): k = clamp(math.floor(y / GAP + .5), 0., 3.); return y - k * GAP, k                               # four of everything, all alike: one is worked out, and is there four times
@njit(fastmath=True)
def b4_sd(x, y, z, P):
    d = z; m = FLOORM; v, k = b4_cell(y); b = GAP * .5 - abs(v) + .6 if (v > 0 and k < 3) or (v < 0 and k > 0) else 1e9
    t, mm = M.body(*M.into(x, v + ASIDE, z, P), P)
    if t < d: d = t; m = mm
    t, mm = E.ray_sd(MOUTH - x, -v, z - HIGH, -1., 64., 0., 0.)
    if t < d: d = t; m = OFF + mm
    return min(d, b), m
@njit(fastmath=True)
def b4_ph(x, y, z, nx, ny, nz, m, P):
    v = b4_cell(y)[0]
    if m == FLOORM: return y * 5.
    if m >= OFF: return E.phase(E.RAY, MOUTH - x, -v, z - HIGH, -nx, -ny, nz, m - OFF, P[16:20])
    return M.lines(x, v + ASIDE, z, nx, ny, nz, m, P)
@njit(fastmath=True)
def b4_own(x, y, z, nx, ny, nz, m, P):
    v = b4_cell(y)[0]
    if m < FLOORM: return M.glow(x, v + ASIDE, z, nx, ny, nz, m, P)
    return P[16] * clamp(1.05 - .30 * math.hypot(v, z - HIGH) / 1.2, 0., 1.) if m == OFF + E.BOWL else 0.
B4_R = {M.HELM: [0, 1, 8, 9, 10, 10], M.COAT: [0, 0, 1, 8, 9], M.GLOVE: [0, 0, 1, 8, 9], M.IRON: [0, 0, 1, 8], M.GLASS: [0, 1, 10, 10], M.BOOT: [0, 0, 1], M.SOCK: [0, 0, 0, 1], FLOORM: [0, 0, 0, 1, 8, 9], **{OFF + k: v for k, v in E.RAMPS.items() if k < 10}}
B4_CAM = Level((-4.6, -7.4, 1.62), 63., 37, -.025, .045)
def b4_man(q):
    """they stand half turned to us, the lamp in their chests; draw it out; turn to the machine with it; set it in, a quarter turn. -> one of them, where his lamp is in the world"""
    a, b, c = cue('lamp_out_of_chest'), cue('lamp_set'), cue('nose_lit'); out, face, go = sm(a - .04, a + .32, q), sm(a + .24, b - .04, q), sm(a + .44, b + .02, q); yaw = mix(-186., -90., face)
    r = (ASIDE * go, mix(mix(-.095, .06, out), MOUTH + .25 - .30, go), .05 * out + (HIGH - 1.295) * go); Q = M.man((0, 0, 0), yaw, r, 90 * sm(b + .10, c - .08, q), 1.); c_, s_ = Q[3], Q[4]; x, y = r[0], -.30 - r[1]; return Q, V(c_ * x - s_ * y, s_ * x + c_ * y - ASIDE, 1.245 + r[2])
def B4(t, W, H):
    q = two(t); c = cue('nose_lit'); lit = sm(c - .04, c + .13, t); Q, lp = b4_man(q); P = np.concatenate([Q, [lit, 64., 0., 0., 0.]])
    L = [light(1, lp + V(0, k * GAP, 0), mix(1.7, .9, lit), 10, mix(.62, .75, lit), near=.24) for k in range(4)] + [light(0, (.5, -.55, .8), .42, 10), light(0, (-.75, -.42, .55), .70 * (1 - lit), 10)]
    if lit > 0: L += [light(1, V(MOUTH + .35, k * GAP, HIGH), 2.2 * lit, 10, 4., (-1, 0, 0), (75, 88), near=.75) for k in range(4)]
    S = hkit.see(b4_sd, b4_ph, W, H, B4_CAM, P, L, far=90., own=b4_own); S.S[5][S.M >= FLOORM] *= .16; S.S[4][S.M == FLOORM] *= .5; T = S.tone(None, .05); im = S.cut(B4_R, T).img; im[S.M < 0] = LIN[0]
    far = 80. * sm(c - .02, c + .22, t)
    if far > 2.:                                                                                                # not before: shorter than that they are only dashes in front of the bowl
        for k in range(3, -1, -1): E.bar(im, S.Z, B4_CAM, (MOUTH, k * GAP, HIGH), (-1, 0, 0), 1.14, 0., 6, .17, .02, far + .1, tail=.35)
    return burin.down(im, S.ss)
B4.on = 2
# ------------------------------------------------------------------ Y2: the rays
FACE = E.turn(-90.)                                                                                            # the warship looks at us
def y2_go(k): j = min(k, 96 - k); return cue('rays_go') + (cue('rays_gone') - .45 - cue('rays_go')) * math.sqrt(j / 48.)
def y2_ray(k, t):
    """where ray k is: the middle of its nose, its axes, its length, how white it still is. It slides out of its place, swings its nose round to us, and comes, along its own ray of the picture"""
    at, R_, L = E.socket((0, 0, 0), FACE, k); u = t - y2_go(k)
    if u <= 0: return None
    out, us = -R_[0], FACE[0]; near = 13. if k == 0 else 34. + 30. * float(E.h2(k, 3.)); slide = 17. * sm(0., .50, u) + 10. * sm(.3, 1., u); f = math.radians(90.) * sm(.34, .98, u); d = -out * math.cos(f) + us * math.sin(f)
    y = 760. * max(u - .50, 0.) ** 2.1; rho = E.RROOT + L / 2 + slide; rho = mix(rho, near, sm(.7, 1.45, u)); c = out * rho + us * y; side = np.cross(us, out); return c + d * L / 2, np.array([d, side, np.cross(d, side)]), L, 1 - sm(.4, .8, f)
def y2_cam(t):
    u = sm(-.7, 2.5, t); r = SUN[2] * (.50 ** u); D = E.RDISC * 50 / 36 / r; o = sm(2.5, 5.6, t); az, el = math.radians(-30. * o), math.radians(-9. * o)
    return E.framed((0, 0, 0), V(math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), -math.sin(el)), D, 50, mix(.50, .46, o), mix(SUN[1], .47, u))
def Y2(t, W, H):
    cam = y2_cam(t); things = [E.warship((0, 0, 0), FACE, E.left(gone=[k for k in range(96) if y2_go(k) < t]))]
    for k in range(96):
        r = y2_ray(k, t)
        if r is not None and (r[0] - cam.eye) @ cam.f > -10.: things.append(E.fighter(r[0], r[1], 1., r[2], white=r[3]))
    return E.draw(things, cam, [E.sun((-.55, -.62, .56), .95, self_only=True), E.sun((.9, .1, .3), .35, self_only=True), E.sun((.80, -.30, .52), .95 * sm(2.9, 4.5, t), E.SHIP, self_only=True)], W, H, amb=.10, casters=False, behind=E.night(.22))
# ------------------------------------------------------------------ Y3, Y5: the rows
STEP, ROWS = 18., (0., 27., 54., 81.); FAM = [E.POD, E.DRUM, E.TANKS, E.SLAB, E.PIPES]
FIRST = 1.                                                                                                      # the box they begin with
def y3_cam(go=0.): return Cam((-34., -52. + go, 34.), (26., 32. + go, -4.), 32)                                      # go: how far we have come along with them, metres
Y3_CAM = y3_cam()
Y3_GO = 9.                                                                                                       # metres a second that we come along with them in Y3 (they do 15), so that the four lit boxes stay large. 0: we stand still, as on the first strip
Y3_PL = dict(at=E.limb(Y3_CAM, 820, 74, 62., -3.), radius=62., rim=.42, lit=E.toward(Y3_CAM, 520, 84), run=17., dawn=.24)
def rnd(*a): return float(E.h2(*a))
def yard():
    o = []
    for r, x in enumerate(ROWS + (108., 135., 162., -27.)):
        for k in range(-4, 15):
            o.append(E.box_(FAM[int(rnd(math.floor((k + 3 * r) / 5.), r * 2.7 + 1) * 4.999)], (x, k * STEP, 0.), E.turn(4 * (rnd(k, r) - .5), 5 * (rnd(k, r + 3) - .5), 40 * r + 12 * (rnd(k, r + 7) - .5)), math.floor(rnd(k // 3, r) * 40), fade=1. if r < 4 else .7))
    return o
YARD = yard()
def y3_ships(p, lamps, aims):
    """fighters over the four rows. p: how many boxes they have come. aims: how many boxes along the one is that each looks at"""
    o, L, B = [], [], []
    for r, x in enumerate(ROWS):
        nose = V(x - 8., p * STEP - 15., 16.); R_ = E.turn(90.); box_ = V(x, aims * STEP, 0.); d = unit(box_ - nose); look = (math.degrees(math.atan2(d @ R_[1], d @ R_[0])), math.degrees(math.asin(d[2]))); at, d = E.lampat(nose, R_, look); n = np.linalg.norm(box_ - at)
        o.append(E.fighter(nose, R_, lamps[r], 33., look))
        if lamps[r] > 0: L.append(E.bar_light(at, d, (0, 0, 1), 1.25 * lamps[r], 8.2 / n, 3.6 / n)); B.append((at, d, n, lamps[r]))
    return o, L, B
def y3_draw(p, lamps, aims, W, H, dim=1., go=0.):
    cam = y3_cam(go); o, L, B = y3_ships(p, lamps, aims); L += [E.sun((-.6, -.35, .75), .24 * dim, -1, self_only=True), E.sun((-.6, -.35, .75), .80 * dim, -2, self_only=True)]
    def after(img, Z, w, h):
        for at, d, n, l in B: E.fan(img, Z, cam, at, d, math.degrees(math.atan(3.9 / n)), 7, .42 * l, .4, n + 1., tail=.05, along=(1, 0, 0))
    return E.draw(YARD + o, cam, L, W, H, amb=.04, haze=-230., casters=True, behind=E.night(.2, planet=Y3_PL), after=after)
def Y3(t, W, H):
    c = [cue(f'beam{k}') for k in (1, 2, 3, 4)]; p = (t - c[0] - .25) / 1.2 + FIRST; k = min(max(round((t - .25 - c[0]) / 1.2), 0), 3); on = sm(c[k] - .03, c[k] + .06, t) * (1 - sm(c[k] + .56, c[k] + .66, t)); return y3_draw(p, [on] * 4, float(k) + FIRST, W, H, go=Y3_GO * (t - 1.6))
def Y5(t, W, H):
    k = [cue(f'out{n}') for n in (4, 3, 2, 1)]; l = [1 - sm(c, c + .10, t) for c in k]; return y3_draw(FIRST + 1.12, l, FIRST + 1., W, H, mix(.35, 1., sum(l) / 4))
# ------------------------------------------------------------------ Y6: the domes
WIDE, FAST = 40., 46.                                                                                            # from helmet to helmet; metres a second
Y6_CAM = Level((0, 0, 0), 90., 30, 0., -.12)
Y6_MEN = 2.                                                                                                     # frozen with 1: the lamps of the front rank come through the flat front of the helmets. With 2 the fronts are blank (stills of both: out/dock/wip/fleet/cure)
def Y6(t, W, H):
    adv = FAST * t; o = []; z = 24.; red = sm(cue('slits'), cue('slits') + .35, t)
    for x in (-2.5, -1.5, -.5, .5, 1.5, 2.5): o.append(E.trooper((x * WIDE, 128. - adv, z), FACE, 40., Y6_MEN))
    for x in (-3, -2, -1, 0, 1, 2, 3): o.append(E.trooper((x * WIDE, 402. - adv, z), FACE, 40., Y6_MEN))
    for x in (-2, -1, 0, 1, 2): o.append(E.escort((x * WIDE, 376. - adv, z + 1.), FACE, red))
    return E.draw(o, Y6_CAM, [E.sun((-.60, -.62, .50), 1.15)], W, H, amb=.05, haze=330., casters=False, behind=E.night(.2))
