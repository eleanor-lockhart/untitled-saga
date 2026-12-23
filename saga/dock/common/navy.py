"""The empire's machines, second design (Ellie, 23 December: "more angular/menacing", "a bit more traditional space opera", "you can still include the scary shining light"). One family: from in front each of them is a cross, with a light or a red slit in its heart.
The warship (a split prow with the great lamp in the cleft, ribbed decks like a church outside, a tower that carries the bridge, a fang below), its fighters (a dart with hanging wings, two claws, a soldier's lamp for a nose), the escort (a black sword that flies upright, a thin red cross
for a face), the troop ship (a coffin of steel with a cross on its lid; the door is at its head, and in the hold stand soldiers in rows). And the cargo of the yard, by white light. The first design was empire.py; four other warships are in out/dock/wip/navy/.
One model each, with states. Metres. Everything is a `thing` with its own axes, as in saga/shift/yard/ykit.py, and `layer`, `over`, `draw`, `sun`, `lampl`, `fan`, `rim`, `turn`, `toward`, `project`, `framed` work the same way here.

    import crimson, navy as E
    R = E.turn(yaw, pitch, roll)                 degrees. Rows: where it points (its nose), its left, its up. yaw -90 looks at a camera that looks along +y; yaw 0 points along +x.   E.along(d, up) the same from a direction
    E.warship(at, R, lamp=1., bay=1.)            at: the middle of the great lamp (radius 30). 1600 m long: the points of the prow are 290 m before the lamp, the stern 1120 behind it; 820 wide at the barbs, the tower's top at +447, the tip of the fang at -372.
                                                 lamp 0 dark .. 1. bay 0 shut .. 1: the slot of white light in its belly (x -257 to -73, 44 m wide, opens downward at about z -30): fighters drop out of it
    E.fighter(at, R, lamp=1., burn=1.)           at: the middle of the glass in its nose. 19 m long and 22 wide; its claws reach 6 m before the lamp, its fin 8 m up. lamp 0 out .. 1. burn: its engines, 0..1
    E.escort(at, R, slits=1., burn=1.)           at: its middle. 40 m high, 26 across, 27 long. slits 0 shut .. 1 (red)
    E.trooper(at, R, door=0., burn=1., men=1., up=1)   at: its middle. up=-1: the cross on its lid turned round, so that it stands upright while the ship hangs or flies head down. 65 m long, 32 across the shoulders (50 with its fins), 14 high. Its lid (the cross) is up. door 0 shut .. 1 let down; behind it the hold, men 1: rows of them, one sees only their lamps. Four claws round the door, to hold on with
    E.box_(kind, at, R, seed)                    a container of the yard (E.DRUM TANKS POD SLAB NET PIPES), axis along R[0], 13.8 m from disc to disc; in the empire's registers. For the violet ones use ykit and lay one over the other by depth
INTO YOUR PICTURE
    img = E.over(img, cam, things, L, Z=depth)           img (H, W, 3) uint8 or linear float; cam: burin.Cam. What is nearer (Z, metres along the ray) hides it.    rgb, a, z = E.layer(things, cam, L, W, H) for doing it yourself
    E.into(img, Z, cam, things, L)                       into a linear picture at TWICE its final size, in place, by depth (with station.draw, boom, ykit)
    img = E.draw(things, cam, L, W, H, behind=E.night(...), after=)  a whole picture. after(img, Z, w, h, I) lays windows, beams and the glare on, on the linear picture at twice the size:
        E.windows_lit(img, Z, cam, at, R)                some eight hundred lit windows of the warship. Always, when it is nearer than about 6 km. They do not flicker
        x, y, d = E.project(cam, at); E.glare(img, x, y, r, across, up, down)        the great lamp when it looks at us: a hard disc and ruled hair lines in a cross. r: 31 * 1920 * cam.mm / 36 / d, or more. Also for a fighter's lamp that points at us, small (r 5 to 26, n=2, rings=1)
        E.bar(img, Z, cam, at, aim, ...), E.fan(...)     a beam, ruled.   E.lampat(at, R) -> where a fighter's lamp is and where it points
        E.wake(img, Z, cam, at, R, back, wide, long)     what an engine leaves behind: a few ruled lines that run out
    L: rows of E.sun(direction_towards_it, power), E.lampl(at, aim, power, reach, half, soft), E.bar_light(...).
LIGHT IT LIKE THIS (it is what makes it look big and bad): one lamp off to the side and above, not a sun: E.lampl(at + (-100, -1700, 900), towards it, 3.0 to 4.0, 1500., 180., 1.), so that the light dies along the hull; one weak one from below or behind; amb .06. Half of it stays black. Never from the front.
Things that shine by themselves (lamp, bay, engines, slits) need no light. White is register 10, never anything else; red is the cross. Nothing on these ships blinks. About 2.6 s a frame at 1920 with 4 threads."""
import sys, math, pathlib, functools
ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / 'saga/burin.py').exists())
if str(ROOT / 'saga') not in sys.path: sys.path.append(str(ROOT / 'saga'))
import numpy as np, cv2, burin
from numba import njit, prange
from burin import Cam, ln, clamp, smin, smax, box, cyl, cap, ell, h2, vn, LIN
DRUM, TANKS, POD, SLAB, NET, PIPES = range(6); SHIP, RAY, CROSS, DOME = 10, 11, 12, 13                              # the warship, the fighter, the escort, the troop ship
HULL, GLOWM, DISCM, BLACKM, SOCKM, BONE, CROSSM, SLITM, BOWL, IRON, C0, C1, C2, C3, C4, STEEL, RETRO, KNOB, ROCK, CORD, STAR, EARTH, DAWN = range(23); NM = 30
RAMPS = {HULL: [0, 0, 1, 8, 9, 10], GLOWM: [10, 10], DISCM: [8, 9, 10, 10], BLACKM: [0, 0, 0, 1, 8], SOCKM: [0, 0, 1], BONE: [0, 1, 8, 9, 10, 10, 10], CROSSM: [0, 0, 0, 1, 8, 9], SLITM: [13, 13], BOWL: [0, 0, 1, 8, 9, 10], IRON: [0, 0, 1, 8],
         C0: [0, 1, 8, 9, 10, 10], C1: [0, 1, 1, 8, 9, 10], C2: [0, 1, 8, 9, 10, 10], C3: [0, 1, 8, 8, 9, 10], C4: [0, 0, 1, 8, 9, 10], STEEL: [0, 1, 8, 9, 10], RETRO: [0, 1, 9, 10], KNOB: [0, 1, 8, 9, 10], ROCK: [0, 1, 8, 9, 10], CORD: [0, 1, 8, 9], STAR: [9, 10], EARTH: [0, 1, 8], DAWN: [0, 1, 13, 14]}
R = np.zeros((NM, 8), np.int64); NR = np.full(NM, 2, np.int64)
for _k, _v in RAMPS.items(): R[_k, :len(_v)] = _v; NR[_k] = len(_v)
RLAMP = 27.  #                              # the proportions of pastor.sun: ring 1.155, rays from 1.29 to 2.81 (or 2.08), 96 of them, each .30 of its share of the circle wide where it begins
Q0, NQ = 22, 12
AOK = np.ones(20); AOK[SHIP] = 34.; AOK[DOME] = 3.; AOK[CROSS] = 2.
@njit(fastmath=True, cache=True)
def hyp(a, b): return math.sqrt(a * a + b * b)
# ------------------------------------------------------------------ plates and blades: the words this fleet is made of
@njit(fastmath=True, cache=True)
def hyp(a, b): return math.sqrt(a * a + b * b)
@njit(fastmath=True, cache=True)
def hp(x, y, ax, ay, bx, by):
    """how far outside the line a to b (the inside is on its left)"""
    ux, uy = bx - ax, by - ay; return ((x - ax) * uy - (y - ay) * ux) / math.sqrt(ux * ux + uy * uy)
@njit(fastmath=True, cache=True)
def tri(x, y, ax, ay, bx, by, cx, cy): return max(hp(x, y, ax, ay, bx, by), max(hp(x, y, bx, by, cx, cy), hp(x, y, cx, cy, ax, ay)))
@njit(fastmath=True, cache=True)
def quad(x, y, ax, ay, bx, by, cx, cy, dx, dy): return max(max(hp(x, y, ax, ay, bx, by), hp(x, y, bx, by, cx, cy)), max(hp(x, y, cx, cy, dx, dy), hp(x, y, dx, dy, ax, ay)))
@njit(fastmath=True, cache=True)
def blade(p, t, h, k):
    """a flat thing whose outline is p (a distance), t across it: h thick to either side at the most, and ground to an edge all round, k the slope of the grinding"""
    return max(max(p, abs(t) - h), (abs(t) + p * k) / math.sqrt(1 + k * k))
@njit(fastmath=True, cache=True)
def rep(v, s): return v - math.floor(v / s + .5) * s
@njit(fastmath=True, cache=True)
def relief(u, v, s, deep):
    """plates of different thickness: u along, v across"""
    a, b = math.floor(u / s), math.floor(v / (s * .62))
    if h2(a * 1.3, b * 2.1) > .60: return deep * h2(a + 5., b + 3.)
    a, b = math.floor(u / (s * .37)), math.floor(v / (s * .29)); return deep * .55 * h2(a + 9., b + 17.)
# ------------------------------------------------------------------ the warships. x: forward, y: its left, z: its up. The lamp is at the origin and looks along x
@njit(fastmath=True, cache=True)
def lampwork(x, y, z, r, d, m):
    """the great lamp: a short black tube, and the glass deep in it"""
    q = hyp(y, z)
    if q > r * 2. or abs(x) > r * 2.5: return min(d, max(q - r * 1.3, abs(x) - r * 1.2)), m
    t = max(max(q - r * 1.30, abs(x + r * .25) - r * .80), -max(q - r, -(x + r * .3)))
    if t < d: d = t; m = BLACKM
    t = max(q - r * 1.02, abs(x + r * .36) - r * .06)
    if t < d: d = t; m = DISCM
    return d, m
@njit(fastmath=True, cache=True)
def tower(x, y, z, x0, z0, h, arm, d, m):
    """a blade that stands up and leans back, and widens to carry the bridge: a heavy flat head lying across it, cut off in front. That face looks forward and down, black, one row of windows under a brow. x0: the tower's middle at the foot; z0 the foot; h how high the blade would stand; arm: half the head"""
    c = z - z0
    if c < -45.: return d, m
    a = x - x0; ay = abs(y); t = max(blade(quad(a, c, -h * .52, -30., h * .34, -30., -h * .05, h, -h * .22, h), y, h * .065, .34), c - h * .68)
    f = a - h * .13 + .10 * (c - h * .40); t = min(t, max(max((ay - 10. - .36 * (c - h * .41)) / 1.063, (ay - 7. + .7 * f) / 1.23), max(-h * .335 - a, c - h * .68)))      # its neck
    if t < d: d = t; m = HULL
    u, w = a - h * .25, c - h * .77; top = (w - .06 * u) * .9982; end = (ay - arm - .15 * u - .50 * w) / 1.128                                                     # u, w: from the upper edge of the face
    t = max(max(top + 2., (-36. - .12 * (u + 16.4) - w) * .9929), max((u + 16.4) * .910 - (w + 36.) * .414, max(end, -122. - u)))
    if t < d: d = t; m = BLACKM
    t = max(max(top, -top - 10.), max(max((u - 8.) * .910 - (w + 5.) * .414, (u - 8.) * .640 + (w + 5.) * .768), max(end - 5., -122. - u)))                         # the brow; its upper edge is ground off, that is the one bright line
    if t < d: d = t; m = HULL
    t = min(max(max(abs(u + 14.) - 1.3, abs(y + 24.) - 1.3), max(w - 54., -12. - w)), max(max(abs(u + 24.) - 1.2, abs(y + 37.) - 1.2), max(w - 31., -12. - w)))         # two masts, off the middle
    if t < d: d = t; m = HULL
    return d, m
@njit(fastmath=True, cache=True)
def engines(x, y, z, xs, d, m, n, step, r):
    """six-sided mouths across the stern, a white plate in each"""
    if x > xs + 45.: return d, m
    k = clamp(math.floor(y / step + .5), -(n // 2), n // 2); v = abs(y - k * step); r = r * (1.25 if k == 0 else 1.); a = max(v, max(abs(v * .5 + z * .866), abs(v * .5 - z * .866)))
    t = max(max(a - r * 1.14 - (x - xs) * .12, abs(x - xs + 6.) - 30.), min(r * .94 - a, xs - 20. - x)) * .95                          # a tube, open behind
    if t < d: d = t; m = BLACKM
    t = max(a - r * .90, abs(x - xs + 18.) - 3.)
    if t < d: d = t; m = GLOWM
    return d, m
@njit(fastmath=True, cache=True)
def dart(x, y, z, X1, X2, k, a, b):
    """X1 its point, X2 its stern, k how fast it widens, a and b the slopes of its top and its bottom"""
    v = k * (X1 - x) - abs(y); return max(max((z - a * v) / math.sqrt(1 + a * a * (1 + k * k)), (-z - b * v) / math.sqrt(1 + b * b * (1 + k * k))), X2 - x)
@njit(fastmath=True, cache=True)
def terrace(x, y, z, X1, X2, k, w0, z0, zt, s, lean, big):
    """a smaller dart standing on the big one, with steep walls: zt its top at the point, s how the top rises toward the stern, lean of the walls"""
    v = k * (X1 - x) + w0 - abs(y); t = (z - zt - s * (X1 - x)) / math.sqrt(1 + s * s); w = -(v - (z - z0) * lean) / math.sqrt(1 + k * k + lean * lean); f = (x - X1 + (z - z0) * lean * 2.2) / math.sqrt(1 + 4.84 * lean * lean); e = max(max(t, w), max(f, max(X2 - x, z0 - z)))
    if e < 5. and big > 0: e += relief(x, y if t > w and t > f else z * 1.7 + (y if f > w else 0.), big, big * .05)
    return e
@njit(fastmath=True, cache=True)
def guns(x, y, z, d, m, x0, step, n, y0, yk, z0, zk, s):
    """turrets in a row along the deck, two barrels each"""
    k = clamp(math.floor((x0 - x) / step + .5), 0., n - 1.); a = x - (x0 - k * step); b = abs(y) - (y0 + yk * k); c = z - (z0 + zk * k)
    if abs(a) > 60. * s or abs(b) > 40. * s or abs(c) > 30. * s: return min(d, max(max(abs(a) - 45. * s, abs(b) - 16. * s), abs(c) - 14. * s)), m
    t = max(max(abs(a) - 13. * s + c * .7, abs(b) - 11. * s + c * .45), abs(c - 3. * s) - 5.5 * s) * .8
    if t < d: d = t; m = HULL
    t = cap(a, abs(b) - 4.5 * s, c, 6. * s, 0., 4. * s, 40. * s, 0., 8. * s, 1.8 * s, 1.4 * s)
    if t < d: d = t; m = BLACKM
    return d, m
@njit(fastmath=True, cache=True)
def ship_sd(x, y, z, bay):
    """a dart split at the point, with the lamp in the cleft; barbs behind, a tower that carries the bridge, a fang under it. bay: how far its belly is open"""
    ay = abs(y); d = dart(x, y, z, 470., -1120., .190, .250, .32); m = HULL; v = .190 * (470. - x) - ay
    if d < 6.: d += relief(x, v, 74., 2.6) if z > 0 else relief(x + 31., v, 92., 2.6)
    if abs(z) < 14.:
        t = max(abs(z + 1.) - 5.2, max(v - 11., x - 210.))                                                                      # the trench along its edge
        if -t > d: d = -t; m = BLACKM
    p = quad(x, ay, -1010., 150., -520., 150., -1215., 410., -1180., 330.); t = blade(p, z + 3., 24., .16)                         # the barbs
    if t < 6.: t += relief(x, ay, 52., 1.8)
    if t < d: d = t; m = HULL
    s = max(ay - 38., -20. - x)                                                                                                # the cleft
    if -s > d: d = -s; m = BLACKM
    d, m = lampwork(x + 4., y, z, 30., d, m)
    if z > -5.:
        t = terrace(x, y, z, -78., -1100., .138, 14., 0., 40., .070, .30, 0.)
        if t < 14.:                                                                                                            # its walls stand in ribs
            q = abs(rep(x + 20., 29.)); u = max(t - 6.5, q - 2.6); u = max(u, z - 37. - .070 * (-78. - x)); t = min(t + relief(x, y if z > 33. + .070 * (-78. - x) else 0., 46., 1.6), u * .9)
        if t < d: d = t; m = HULL
        t = terrace(x, y, z, -430., -1090., .098, 16., 44., 92., .090, .26, 0.)
        if t < 12.: q = abs(rep(x, 21.)); u = max(max(t - 5., q - 2.), z - 90. - .090 * (-430. - x)); t = min(t + relief(x + 9., y if z > 85. + .090 * (-430. - x) else 0., 36., 1.4), u * .9)
        if t < d: d = t; m = HULL
        t = terrace(x, y, z, -760., -1078., .02, 42., 100., 172., .05, .20, 27.)
        if t < d: d = t; m = HULL
        d, m = tower(x, y, z, -930., 185., 262., 81., d, m)
        for k in range(2):                                                                                                     # two lesser spires before it
            t = blade(quad(x + 700. - 150. * k, z, -40., 80., 24., 80., -10., 214. - 52. * k, -18., 214. - 52. * k), y, 7., .4)
            if t < d: d = t; m = HULL
        d, m = guns(x, y, z, d, m, -160., 112., 9., 76., 17.2, 27., .9, 1.05)
    if z < 5.:
        t = blade(tri(x, z, -285., -40., -1080., -60., -350., -372.), y, 27., .20)
        if t < d: d = t; m = HULL
        w = 22. * clamp(bay, 0., 1.)                                                                                               # the bay: a slot of light in its belly, 184 m long and 44 wide
        if w > .3:
            t = max(max(ay - w, abs(x + 165.) - 92.), -z - 90.)
            if -t > d and z < -13.: d = -t; m = SOCKM
            t = max(max(ay - w - 1., abs(x + 165.) - 94.), abs(z + 14.) - 1.)
            if t < d: d = t; m = GLOWM
    return engines(x, y, z + 4., -1120., d, m, 5, 100., 36.)
# ------------------------------------------------------------------ the fighter: x where it points, the lamp in its nose at the origin
@njit(fastmath=True, cache=True)
def fighter_sd(x, y, z, lit):
    ay = abs(y); w = 1.36 - (x + .5) * .085; d = max(max(ay * .80 + abs(z) * .60 - w, abs(z) - .98 + min(x + 9., 0.) * .05), max(x + .2, -15.4 - x)) * .96; m = HULL                                     # its body: a dart, blunt where the lamp is
    zw = z + .24 * (ay - 1.) + .1; t = blade(quad(x, ay, -14.8, .6, -4.2, .6, -13.2, 11.2, -16.0, 11.2), zw, .52, .22) * .96                                                                         # wings that hang
    if t < d: d = t; m = HULL
    t = blade(tri(x, zw, -18.6, -.7, 6.4, .0, -16.2, 1.0), ay - 11.0, .40, .7) * .96                                                                                                                 # a long gun on the end of each, like a claw
    if t < d: d = t; m = HULL
    t = blade(quad(x, z, -15.4, .5, -5.6, .5, -15.2, 8.4, -17.2, 8.4), y, .30, .2)
    if t < d: d = t; m = HULL
    t = blade(tri(x, z, -13.8, -.5, -15.6, -5.4, -6.2, -.5), y, .30, .2)
    if t < d: d = t; m = HULL
    if x < -14.:
        t = max(max(ay - 1.35, abs(z) - .46), x + 15.0)
        if -t > d: d = -t; m = GLOWM
    q = hyp(y, z)
    if x > -2.6 and q < 2.8:                                                                                                                                                                      # the lamp: a drum, a deep bowl, a white glass
        c = max(q - 1.12, -(x + .5)); d = max(d, -c)
        t = max(max(q - 1.40, abs(x + .5) - 1.1), -c)
        if t < d: d = t; m = BLACKM
        t = max(q - 1.14, abs(x + .56) - .08)
        if t < d: d = t; m = DISCM if lit > .02 else BOWL
    t = max(max(ay - .80, abs(x + 5.0) - 1.9), abs(z - 1.06 + (x + 5.0) * -.07) - .20)                                                                                                             # a slit to see by
    if t < d: d = t; m = BLACKM
    return d, m
# ------------------------------------------------------------------ the escort: a black sword that flies upright, a red cross for a face
@njit(fastmath=True, cache=True)
def cross_sd(x, y, z, slit):
    ay = abs(y); d = max(max(ay * .8 + abs(z) * .6 - 3.1, abs(z) - 3.4), max(x + ay * .75 + abs(z) * .60 - 7.4, -19. - x)) * .80; m = CROSSM
    t = min(blade(quad(x, z, -15., 1., 4., 1., -11., 14.5, -18., 14.5), y, .95, .30), blade(quad(x, z, -12., -25., -6., -25., 5., -1., -16., -1.), y, .95, .30))
    if t < d: d = t; m = CROSSM
    zw = z - .10 * (ay - 3.); t = blade(quad(x, ay, -16., 1., 3., 1., -8., 13., -15., 13.), zw, .85, .30)
    if t < d: d = t; m = CROSSM
    t = min(cap(x, ay - 12.6, zw, -14., 0., 0., 7., 0., 0., .62, .40), cap(x, y, z + 24., -11., 0., 0., 8., 0., 0., .62, .40))
    if t < d: d = t; m = CROSSM
    if x < -17.:
        t = max(max(ay - 1.9, abs(z) - 1.9), x + 18.7)
        if -t > d: d = -t; m = GLOWM
    if x > 2. and slit > .02 and d < .10 and (max(abs(z - .35) - .17 * slit, ay - 1.25) < 0 or max(ay - .17 * slit, max(z - 1.25, -z - 2.1)) < 0): m = SLITM
    return d, m
# ------------------------------------------------------------------ the troop ship: a coffin sixty metres long. Its lid is its back; it opens at the head
@njit(fastmath=True, cache=True)
def coffin_sd(x, y, z, open_, lit):
    ay = abs(y); p = max(max(hp(x, ay, 32., 8.5, 15., 16.), hp(x, ay, 15., 16., -33., 9.)), max(x - 32., -33. - x)); d = max(max(p, abs(z) - 7.), max((p + abs(z) * .9 - 4.6) * .743, -1e3)); m = BONE
    if d < 1.5: d += relief(x, y if abs(z) > 5.5 else z * 1.6, 8., .36)
    t = max(max(ay - 1.3, abs(x + 2.) - 19.), max(-(z - 6.2), z - 7.7)); t = min(t, max(max(abs(x - (10. if lit >= 0 else -14.)) - 1.3, ay - 8.), max(-(z - 6.2), z - 7.7)))                                               # the cross on the lid
    if t < d: d = t; m = BONE
    t = blade(tri(x, ay, -31., 7., -14., 7., -36., 25.), z - 2.5, .9, .3)
    if t < d: d = t; m = BONE
    t = max(max(abs(ay - 9.) - 3.1, abs(z) - 3.8), max(x + 20., -39. - x))
    if t < d: d = t; m = BLACKM
    if x < -36.:
        t = max(max(abs(ay - 9.) - 2.5, abs(z) - 3.1), x + 37.6)
        if -t > d: d = -t; m = GLOWM
    if x > 12.:
        c = max(max(ay - 7.4, abs(z) - 4.9), 13. - x)                                                                                                                                             # the hold
        if open_ > .02:
            if -c > d: d = -c; m = SOCKM
            if abs(lit) > .01 and c < .2:                                                                                                                                                              # the men in it: only their lamps
                a, b = rep(y, 2.1), rep(x - .7, 2.3); q = ln(b, a, z + 1.5) - .22
                if q < d: d = q; m = GLOWM
                q = max(max(abs(b) - .34, abs(a) - .42), abs(z + 2.4) - 2.3)
                if q < d and x < 30.: d = q; m = BLACKM
            f = open_ * 1.75; c_, s_ = math.cos(f), math.sin(f); a, b = x - 32., z + 5.; u, v = b * c_ + a * s_, a * c_ - b * s_; t = max(max(abs(u - 5.) - 5., abs(v - .5) - .5), ay - 7.6)                             # the door, let down
            if t < d: d = t; m = BONE
        else:
            t = max(max(ay - 7.6, abs(z) - 5.1), abs(x - 32.2) - .5)
            if t < d: d = t; m = BLACKM
        t = max(max(abs(ay - 9.9) - .8 + (x - 30.) * .05, abs(abs(z) - 5.6) - .8 + (x - 30.) * .05), max(26. - x, x - 41.)) * .98                                                                         # four claws, to hold on with
        if t < d: d = t; m = BLACKM
    return d, m
# ------------------------------------------------------------------ the cargo: saga/designs/round2/field/kit.py, copied so that this file stands alone
@njit(fastmath=True, cache=True)
def paint(s): q = h2(s * 3.1, s * 1.7 + 2.); return C0 if q < .34 else (C1 if q < .54 else (C2 if q < .74 else (C3 if q < .92 else C4)))
@njit(fastmath=True, cache=True)
def ngon(y, z, n, r): w = 2 * math.pi / n; a = math.atan2(z, y); a -= math.floor(a / w + .5) * w; return hyp(y, z) * math.cos(a) - r
@njit(fastmath=True, cache=True)
def cargo(kind, x, y, z, s):
    ax = abs(x); r = hyp(y, z); m = paint(s); d = 1e9
    bd = max(ax - 7.1, r - 4.7)
    if bd > 2.: return bd, m
    if kind == DRUM:
        d = cyl(y, z, x, 2.35, 5.3, .55); t = max(abs(r - 2.42) - .13, abs(ax - math.floor(ax / 2.2 + .5) * 2.2) - .16)
        if ax < 4.9:
            if t < d: d = t; m = STEEL
        if ax > 2.45 and ax < 4.15 and x > 0: m = C2 if m == C0 else C0
    elif kind == TANKS:
        u = x - clamp(math.floor(x / 3.7 + .5), -1., 1.) * 3.7; d = ln(u, y, z) - 1.82; m = C2 if m == C4 else m
        t = hyp(y, z) - .5; t = max(t, ax - 5.6); d = min(d, t)
        q = hyp(abs(y) - 1.72, abs(z) - 1.72) - .19; t = max(q, ax - 5.7)
        v = ax - clamp(math.floor(ax / 3.7), 0., 1.) * 3.7 - 1.85
        t = min(t, max(max(abs(max(abs(y), abs(z)) - 1.72) - .16, abs(v) - .17), 0. * v)); e = max(max(abs(max(abs(y), abs(z)) - 1.72) - .19, abs(ax - 5.55) - .2), -9.); t = min(t, e)
        t = min(t, max(hyp((abs(y) - abs(z)) * .7071, ax - 5.55) - .17, max(abs(y), abs(z)) - 1.8))
        if t < d: d = t; m = STEEL
    elif kind == POD:
        d = -9.; f = 0
        for k in range(6):
            c, w = math.cos(k * math.pi / 3 + .26), math.sin(k * math.pi / 3 + .26); py = y * c + z * w; e = 1. if k & 1 else -1.
            t = max(py - (2.55 if k % 3 else 2.3), max(py * .74 + x * e * .673 - 4.55, py * .60 - x * e * .80 - 5.35))
            if t > d: d = t; f = k
        d = max(d, ax - 5.62)
        if f % 3 == 0 and ax < 1.7: m = C2 if m == C0 else C0
        if abs(ax - 1.7) < .10: m = C4
    elif kind == SLAB:
        d = box(x, y, z, 5.5, 3.9, .95, .22); d = max(d, (ax + abs(y) - 8.6) * .7071)
        u = x - clamp(math.floor(x / 2.1 + .5), -2., 2.) * 2.1; d = max(d, -box(u, y, abs(z) - 1.0, .78, 3.2, .22, .05))
        t = min(cyl(x, y, abs(z) - 1.6, .32, .8, .05), cyl(x, y, abs(z) - 2.3, .72, .12, .04))
        if t < d: d = t; m = KNOB
    elif kind == NET:
        l = 1e9
        for k in range(5):
            cx = (k - 2) * 1.9 + .5 * (h2(k + s, 3.) - .5); cy, cz = 1.1 * (h2(k + s, 5.) - .5), 1.1 * (h2(k + s, 7.) - .5); rr = 1.45 + .75 * h2(k, s + 1.) * (1 - abs(k - 2) * .25)
            px, py, pz = x - cx, y - cy, z - cz; q = ln(px, py, pz); f = max(abs(px * .8 + py * .6), max(abs(py * .8 - px * .5 + pz * .33), max(abs(pz * .9 + px * .3), (abs(px) + abs(py) + abs(pz)) * .62)))
            l = smin(l, max(q - rr, f - rr * .86), .25)
        m = ROCK; d = l; a = math.atan2(z, y) / (2 * math.pi) * 10
        g1, g2 = a + x * .62, a - x * .62; g = min(abs(g1 - math.floor(g1) - .5), abs(g2 - math.floor(g2) - .5)); t = max(abs(l - .10) - .07, (g - .055) * 1.0)
        if t < d: d = t; m = CORD
        d *= .85
        t = cap(ax, y, z, 3.6, 0., 0., 5.8, 0., 0., .9, .35)
        if t < d: d = t; m = CORD
    elif kind == PIPES:
        d = 1e9; a = math.atan2(z, y); w = math.pi / 3; b = a - math.floor(a / w + .5) * w; py, pz = r * math.cos(b), r * math.sin(b)
        d = min(r, hyp(py - 1.62, pz)) - .80; d = max(d, ax - 5.2); d = max(d, -(min(r, hyp(py - 1.62, pz)) - .56 + max(5.0 - ax, 0.)))
        t = max(max(abs(ngon(y, z, 6, 2.36)) - .12, abs(ax - 3.1) - .42), -1.)
        if t < d: d = t; m = STEEL
        t = max(max(ngon(y, z, 6, 1.0), abs(ax - 5.25) - .18), -1.); d = min(d, t)
    t = cyl(y, z, ax - 6.1, .34, .9, .05)
    if t < d: d = t; m = STEEL
    t = cyl(y, z, ax - 6.9, .80, .13, .05)
    if t < d: d = t; m = RETRO
    t = max(abs(r - .95) - .28, abs(ax - 5.62) - .14)
    if t < d: d = t; m = RETRO
    return d, m
@njit(fastmath=True, cache=True)
def field(kind, x, y, z, q):
    if kind < 10: return cargo(kind, x, y, z, q[0])
    if kind == RAY: return fighter_sd(x, y, z, q[0])
    if kind == DOME: return coffin_sd(x, y, z, q[0], q[2])
    if kind == CROSS: return cross_sd(x, y, z, q[0])
    if kind == SHIP: d, m = ship_sd(x, y, z, q[1]); return d * .86, m
    return 1e9, 0
@njit(fastmath=True, cache=True)
def phase(kind, x, y, z, nx, ny, nz, m, q):
    """which engraved line: along the form, fixed to it"""
    if kind == SHIP:
        if m == DISCM: return hyp(y, z) * 1.2
        if abs(nz) > .55: return (.205 * x + abs(y)) * .5 if abs(nz) > .92 or z < 0 or True else y * .5
        return z * .5 if abs(ny) > .25 or abs(nx) > .5 else x * .5
    if kind == RAY: return (abs(y) * .55 + x * .84) * 5. if abs(nz) > .5 else z * 7.
    if kind == CROSS: return x * 3.2 if abs(ny) > .5 else y * 3.2 + z * .6
    if kind == DOME: return y * 2.2 if abs(nz) > .5 else z * 2.6
    if m == STEEL or m == RETRO or m == CORD: return x * 3.
    if kind == DRUM: return x * 2.2 if abs(nx) < .8 else hyp(y, z) * 3
    if kind == TANKS: return math.atan2(z, y) * 4 if m != STEEL else x * 3
    if kind == POD: return x * 1.6 + .5 * hyp(y, z)
    if kind == SLAB: return y * 2.4 if abs(nz) > .5 else x * 2.4
    if kind == NET: return (x * .5 + y * .8 + z * .4) * 3.2
    return x * 1.2 if kind == PIPES else x * 3
@njit(fastmath=True, cache=True)
def shine(kind, m, x, y, z, nx, nz, q, e):
    """what shines by itself -> its tone, -1 if it does not. e: half a sample, in metres"""
    if m == GLOWM: return 1. if kind == SHIP else (q[1] if kind != DOME or x < -20. else 1.)
    if m == SLITM: return 1.
    if m == DISCM: return q[0]
    return -1.
@njit(fastmath=True, cache=True)
def _line(v, s, w, e): g = abs(rep(v, s)); return clamp((w - g) / (2 * e) + .5, 0., 1.) * clamp(w / e, 0., 1.)
@njit(fastmath=True, cache=True)
def seam(kind, m, x, y, z, nx, ny, nz, e):
    """the joints between its plates: how dark, 0..1. They thin out with distance and do not flicker"""
    if kind < 10 or (m != HULL and m != BONE and m != CROSSM): return 0.
    s = 37. if kind == SHIP else (6. if kind == DOME else 2.6); w = s * .011; u, v = x, (y if abs(nz) > .5 else z); c = 0.
    for k in range(3):
        b = math.floor(v / (s * .56)); c = max(c, max(_line(v - s * .28, s * .56, w, e), _line(u + s * .5 * h2(b, k + 3.), s, w, e)) * (1. - .22 * k)); s *= .34; w *= .42
    return c
# ------------------------------------------------------------------ a thing: kind, where, its axes (rows), the box that holds it (middle and half sides, in its own axes), fade, group, its own numbers
def turn(yaw=0., pitch=0., roll=0.):
    a, b, c = (math.radians(v) for v in (yaw, pitch, roll)); X = np.array([math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b)]); Y = np.array([-math.sin(a), math.cos(a), 0.]); Z = np.cross(X, Y)
    return np.array([X, Y * math.cos(c) + Z * math.sin(c), Z * math.cos(c) - Y * math.sin(c)])
def along(d, up=(0, 0, 1)):
    """axes of something that points along d and keeps its up as near to `up` as it can"""
    X = np.array(d, float); X /= np.linalg.norm(X); Y = np.cross(up, X); Y /= np.linalg.norm(Y); return np.array([X, Y, np.cross(X, Y)])
def thing(kind, at, rot=None, q=(), mid=(0, 0, 0), half=(7.2, 4.1, 4.1), fade=1., group=0.):
    M = np.eye(3) if rot is None else np.array(rot, float); M[0] /= np.linalg.norm(M[0]); M[1] -= M[0] * (M[1] @ M[0]); M[1] /= np.linalg.norm(M[1]); M[2] = np.cross(M[0], M[1])
    v = np.zeros(Q0 + NQ); v[0] = kind; v[1:4] = at; v[4:13] = M.ravel(); v[13:16] = mid; v[16:19] = half; v[19] = fade; v[20] = group; v[Q0:Q0 + len(q)] = q; return v
def warship(at, rot, lamp=1., bay=1., fade=1.): return thing(SHIP, at, rot, (lamp, bay), (-375., 0, 40.), (855., 415., 425.), fade)
def fighter(at, rot, lamp=1., burn=1., fade=1.): return thing(RAY, at, rot, (lamp, burn), (-6.1, 0, 1.5), (12.8, 11.7, 7.3), fade)
def escort(at, rot, slits=1., burn=1., fade=1.): return thing(CROSS, at, rot, (slits, burn), (-5.5, 0, -5.2), (14., 13.4, 20.2), fade)
def trooper(at, rot, door=0., burn=1., men=1., fade=1., up=1): return thing(DOME, at, rot, (door, burn, men if up > 0 else -max(men, .001)), (1.5, 0, 0), (41.5, 25.5, 16.), fade)
def lampat(at, rot): rot = np.asarray(rot, float); return np.asarray(at, float) + rot[0] * .4, rot[0]
def box_(kind, at, rot, seed=0., fade=1.): return thing(kind, at, rot, (seed,), (0, 0, 0), {DRUM: (7.2, 2.7, 2.7), TANKS: (7.2, 2.1, 2.1), POD: (7.2, 2.9, 2.9), SLAB: (7.2, 4.0, 2.6), NET: (7.2, 2.9, 2.9), PIPES: (7.2, 2.8, 2.8)}[kind], fade)
# ------------------------------------------------------------------ first pass: who is nearest
@njit(fastmath=True, cache=True)
def _slab(e, v, c, h, t0, t1):
    p = e - c
    if abs(v) < 1e-9: return (t0, t1) if abs(p) <= h else (1., 0.)
    a, b = (-h - p) / v, (h - p) / v
    if a > b: a, b = b, a
    return max(t0, a), min(t1, b)
@njit(parallel=True, fastmath=True, cache=True)
def _find(O, B, C, W, H, eps):
    I = np.full((H, W), -1, np.int32); Z = np.full((H, W), 1e9, np.float32); N = O.shape[0]
    for j in prange(H):
        for n in range(N):
            if j < B[n, 1] or j >= B[n, 3]: continue
            o = O[n]; kind = int(o[0]); wx, wy, wz = C[0] - o[1], C[1] - o[2], C[2] - o[3]; q = o[Q0:]
            ex, ey, ez = o[4] * wx + o[5] * wy + o[6] * wz, o[7] * wx + o[8] * wy + o[9] * wz, o[10] * wx + o[11] * wy + o[12] * wz
            for i in range(int(B[n, 0]), int(B[n, 2])):
                sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W
                dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
                l = ln(dx, dy, dz); dx /= l; dy /= l; dz /= l
                vx, vy, vz = o[4] * dx + o[5] * dy + o[6] * dz, o[7] * dx + o[8] * dy + o[9] * dz, o[10] * dx + o[11] * dy + o[12] * dz
                g = 0.; t, end = _slab(ex, vx, o[13], o[16], .05, float(Z[j, i])); t, end = _slab(ey, vy, o[14], o[17], t, end); t, end = _slab(ez, vz, o[15], o[18], t, end)
                if t > end: continue
                for _ in range(300):
                    d, m = field(kind, ex + vx * t, ey + vy * t, ez + vz * t, q)
                    if d < eps * t + 1e-4:
                        Z[j, i] = t; I[j, i] = n; break
                    t += d * .92
                    if t > end: break
    return I, Z
@njit(fastmath=True, cache=True)
def blocked(O, n0, N, wx, wy, wz, lx, ly, lz, D, e, near, self_only):
    for k in range(N):
        n = n0 if k == 0 else (k - 1 if k - 1 < n0 else k)
        if n >= N or (self_only and n != n0) or O[n, 20] != O[n0, 20]: continue
        o = O[n]; ax, ay, az = wx - o[1], wy - o[2], wz - o[3]
        ex, ey, ez = o[4] * ax + o[5] * ay + o[6] * az, o[7] * ax + o[8] * ay + o[9] * az, o[10] * ax + o[11] * ay + o[12] * az
        vx, vy, vz = o[4] * lx + o[5] * ly + o[6] * lz, o[7] * lx + o[8] * ly + o[9] * lz, o[10] * lx + o[11] * ly + o[12] * lz
        s, end = _slab(ex, vx, o[13], o[16], 4 * e, D - near); s, end = _slab(ey, vy, o[14], o[17], s, end); s, end = _slab(ez, vz, o[15], o[18], s, end)
        if s >= end: continue
        for _ in range(120):
            if s > end: break
            d, m = field(int(o[0]), ex + vx * s, ey + vy * s, ez + vz * s, o[Q0:])
            if d < .004 + e * .3: return True
            s += max(d * .92, .01 + e)
    return False
@njit(parallel=True, fastmath=True, cache=True)
def _light(O, I, Z, C, W, H, eps, L, amb, haze, casters, ao):
    """L rows as in ykit: 0 sun or 1 lamp or 2 a square beam; x y z; power; class; reach; aim xyz; cos inner, cos outer (2: the tangents of its half width and half height); near (a sun with near < 0: a thing shades only itself); up xyz; lid; a kind it is for alone (-1: cargo only; -2: all but cargo)"""
    M = np.full((H, W), -1, np.int16); T_ = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); K = np.full((H, W), -1, np.int8); N = O.shape[0]
    for j in prange(H):
        for i in range(W):
            n = I[j, i]
            if n < 0: continue
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; t = float(Z[j, i])
            dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; l = ln(dx, dy, dz); dx /= l; dy /= l; dz /= l
            wx, wy, wz = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; o = O[n]; kind = int(o[0]); q = o[Q0:]; ax, ay, az = wx - o[1], wy - o[2], wz - o[3]
            x, y, z = o[4] * ax + o[5] * ay + o[6] * az, o[7] * ax + o[8] * ay + o[9] * az, o[10] * ax + o[11] * ay + o[12] * az; e = max(4e-3, t * eps * 1.2)
            m = field(kind, x, y, z, q)[1]
            a = field(kind, x + e, y - e, z - e, q)[0]; b = field(kind, x - e, y - e, z + e, q)[0]; c = field(kind, x - e, y + e, z - e, q)[0]; g = field(kind, x + e, y + e, z + e, q)[0]
            u, v, w = a - b - c + g, -a - b + c + g, -a + b - c + g; l = ln(u, v, w) + 1e-12; u /= l; v /= l; w /= l
            M[j, i] = m; F[j, i] = phase(kind, x, y, z, u, v, w, m, q); s = shine(kind, m, x, y, z, u, w, q, e); white = -1.
            if s >= 0:
                T_[j, i] = s * min(1., o[19]); continue
            nx, ny, nz = o[4] * u + o[7] * v + o[10] * w, o[5] * u + o[8] * v + o[11] * w, o[6] * u + o[9] * v + o[12] * w
            oc = 0.; k = 1.; ah = ao * AOK[kind]
            for h in range(1, 5):
                hh = ah * h; oc += max(hh - field(kind, x + u * hh, y + v * hh, z + w * hh, q)[0], 0.) / hh * k; k *= .6
            occ = clamp(1 - .45 * oc, .15, 1.); fade = (math.exp(-t / haze) if haze > 0 else (math.exp(t / haze) if kind < 10 else 1.)) * o[19]; tone = amb * occ * fade
            for l_ in range(L.shape[0]):
                p = L[l_]
                if p[4] <= 0 or (p[17] > 0 and p[17] != kind) or (p[17] == -1 and kind >= 10) or (p[17] == -2 and kind < 10): continue
                if p[0] == 0: lx, ly, lz, D = p[1], p[2], p[3], 3000.; at = fade
                else:
                    lx, ly, lz = p[1] - wx, p[2] - wy, p[3] - wz; D = ln(lx, ly, lz); lx /= D; ly /= D; lz /= D
                    at = 1. / (1. + (D / p[6]) ** 2); co = -(lx * p[7] + ly * p[8] + lz * p[9])
                    if p[0] == 2:
                        if co <= .02: continue
                        ux, uy, uz = p[13], p[14], p[15]; rx, ry, rz = p[8] * uz - p[9] * uy, p[9] * ux - p[7] * uz, p[7] * uy - p[8] * ux; fa, fb = abs(lx * rx + ly * ry + lz * rz) / co / p[10], abs(lx * ux + ly * uy + lz * uz) / co / p[11]
                        s = clamp((1. - max(fa, fb)) / .06 + .5, 0., 1.)
                        if s <= 0: continue
                        at *= s
                    else:
                        if co < p[11]: continue
                        s = clamp((co - p[11]) / (p[10] - p[11] + 1e-9), 0., 1.); at *= s * s * (3 - 2 * s)
                nl = nx * lx + ny * ly + nz * lz
                if m == RETRO and p[0] > 0: nl = max(nl, .75)
                if nl <= 0: continue
                s = p[4] * at * nl
                if s < .01: continue
                if blocked(O, n, N, wx + nx * e * 3, wy + ny * e * 3, wz + nz * e * 3, lx, ly, lz, D, e, max(p[12], 0.), casters == 0 or p[12] < 0): continue
                tone += s * (.5 + .5 * occ)
            T_[j, i] = tone * (1. - .62 * seam(kind, m, x, y, z, u, v, w, e))
    return M, T_, F, K
# ------------------------------------------------------------------ lights
def sun(d, power, only=0, self_only=False): d = np.array(d, float); d /= np.linalg.norm(d); return [0, *d, power, 10, 1., 0, 0, 0, 0, 0, -1. if self_only else 0., 0, 0, 0, 2., only]
def lampl(at, aim, power, reach, half=14., soft=7., near=.7, only=0): a = np.array(aim, float); a /= np.linalg.norm(a); return [1, *at, power, 10, reach, *a, math.cos(math.radians(min(half, 180.))), math.cos(math.radians(min(half + soft, 180.))) - 1e-6, near, 0, 0, 1, 2., only]
def bar_light(at, aim, up, power, across, high, reach=1e5, near=3., only=0): a = np.array(aim, float); a /= np.linalg.norm(a); u = np.array(up, float); u -= a * (u @ a); u /= np.linalg.norm(u); return [2, *at, power, 10, reach, *a, across, high, near, *u, 2., only]
# ------------------------------------------------------------------ the page
def toward(cam, px, py, W=1920, H=1080): v = cam.f * cam.mm / 36 + cam.r * ((px - W / 2) / W - getattr(cam, 'sx', 0.)) + cam.u * ((H / 2 - py) / W - getattr(cam, 'sy', 0.)); return v / np.linalg.norm(v)
class Level:
    """a camera that looks dead level (or up by `up` degrees at the most), with its film moved: what is upright stays upright. yaw: 90 looks along +y. x, y: the middle of what it looks at comes to lie so far right and up, in widths of the frame"""
    def __init__(s, eye, yaw=90., mm=35, x=0., y=0.): a = math.radians(yaw); f = np.array([math.cos(a), math.sin(a), 0.]); c = Cam(eye, np.array(eye, float) + f, mm); s.eye, s.f, s.r, s.u, s.mm, s.sx, s.sy = c.eye, c.f, c.r, c.u, mm, x, y
    def row(s): F = s.mm / 36; return np.concatenate([s.eye, s.f - (s.r * s.sx + s.u * s.sy) / F, s.r, s.u, [F]])
def project(cam, p, W=1920, H=1080): v = np.array(p, float) - cam.eye; d = v @ cam.f; f = W * cam.mm / 36; return W * (.5 + getattr(cam, 'sx', 0.)) + f * (v @ cam.r) / d, H / 2 - W * getattr(cam, 'sy', 0.) - f * (v @ cam.u) / d, d
def framed(p, d, dist, mm, fx, fy, roll=0.):
    """a camera `dist` from p, looking along d, that has p at (fx, fy) of the page (from the left, from the top)"""
    d = np.array(d, float); d /= np.linalg.norm(d); eye = np.array(p, float) - d * dist; look = np.array(p, float)
    for _ in range(12): c = Cam(eye, look, mm, roll); x, y, z = project(c, p); f = 1920 * mm / 36; look = look + (c.r * (x - fx * 1920) - c.u * (y - fy * 1080)) * z / f; look = eye + (look - eye) / np.linalg.norm(look - eye) * dist
    return Cam(eye, look, mm, roll)
def windows(O, cam, W, H):
    """each thing's window of the page (the box that holds it, seen from here), and how many samples across a metre is there"""
    B = np.zeros((len(O), 4), np.int64); S = np.zeros(len(O)); f = W * cam.mm / 36; G = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)
    for n, o in enumerate(O):
        A = o[4:13].reshape(3, 3); P = o[1:4] + (o[13:16] + G * o[16:19]) @ A - cam.eye; d = P @ cam.f; S[n] = f / max(np.linalg.norm(o[1:4] + o[13:16] @ A - cam.eye), 1.)
        if d.max() <= .05: continue
        if d.min() < .05:                                                                                             # it reaches behind us: cut its edges at the eye
            Q = [P[d > .05]]; ed = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.abs(G[a] - G[b]).sum() == 2 and (d[a] - .05) * (d[b] - .05) < 0]; Q.append(np.array([P[a] + (P[b] - P[a]) * (.05 - d[a]) / (d[b] - d[a]) for a, b in ed]).reshape(-1, 3)); P = np.concatenate(Q); d = np.maximum(P @ cam.f, .05)
        X, Y = W * (.5 + getattr(cam, 'sx', 0.)) + f * (P @ cam.r) / d, H / 2 - W * getattr(cam, 'sy', 0.) - f * (P @ cam.u) / d; b = np.clip([X.min() - 2, Y.min() - 2, X.max() + 3, Y.max() + 3], -1e6, 1e6); B[n] = max(int(b[0]), 0), max(int(b[1]), 0), min(int(b[2]), W), min(int(b[3]), H)
        if B[n, 0] >= B[n, 2] or B[n, 1] >= B[n, 3]: B[n] = 0
    return B, S
@njit(parallel=True, fastmath=True, cache=True)
def cut(M, T, F, K, P, ramps, nr, gap, lin):
    H, W = M.shape; out = np.zeros((H, W, 3), np.float32)
    for j in prange(H):
        for i in range(W):
            m = M[j, i]
            if m < 0:
                for c in range(3): out[j, i, c] = lin[0, c]
                continue
            n = nr[m]; f = F[j, i]; gx = 1e9; gy = 1e9
            if i > 0 and M[j, i - 1] == m: gx = abs(f - F[j, i - 1])
            if i < W - 1 and M[j, i + 1] == m: gx = min(gx, abs(f - F[j, i + 1]))
            if j > 0 and M[j - 1, i] == m: gy = abs(f - F[j - 1, i])
            if j < H - 1 and M[j + 1, i] == m: gy = min(gy, abs(f - F[j + 1, i]))
            if gx > 1e8: gx = 0.
            if gy > 1e8: gy = 0.
            g = math.sqrt(gx * gx + gy * gy) + 1e-7; u = clamp(T[j, i], 0., .9999) * (n - 1); k = int(u); u -= k; u = clamp((u - gap) / (1 - 2 * gap), 0., 1.)
            lo = ramps[m, k]; hi = ramps[m, k + 1]
            if u <= 0: a = 0.
            elif u >= 1: a = 1.
            elif P[j, i] <= 0: a = 1. if u > .5 else 0.
            else:
                lv = math.log2(g * P[j, i]); o = math.floor(lv); fr = lv - o; s = f / 2.0 ** o * .5; r = s - math.floor(s); px = g / 2.0 ** o * .5
                wide = min(u * .25 * (1 + fr), .5); thin = u * .25 * (1 - fr); a1 = clamp((wide - min(r, 1 - r)) / px + .5, 0., 1.); a2 = clamp((thin - abs(r - .5)) / px + .5, 0., 1.) if thin > .15 * px else 0.; a = max(a1, a2)
                if px > .45: a = u
            for c in range(3): out[j, i, c] = lin[lo, c] * (1 - a) + lin[hi, c] * a
    return out
def _raw(things, cam, L, w, h, amb, haze, casters, pitch, lines_from, ao, px):
    O = np.array(things) if len(things) else np.zeros((0, Q0 + NQ)); C = cam.row(); B, S = windows(O, cam, w, h); keep = (B[:, 2] > B[:, 0]) & (B[:, 3] > B[:, 1])
    if not casters: O, B, S = O[keep], B[keep], S[keep]
    eps = .45 / cam.mm * 36 / w; I, Z = _find(O, B, C, w, h, eps); M, T_, F, K = _light(O, I, Z, C, w, h, eps, np.array(L, float).reshape(-1, 18), amb, haze, int(casters), ao)
    size = S * np.array([(np.sort(o[16:19])[1] if o[0] >= 10 else np.sort(o[16:19])[1]) for o in O]) / px if len(O) else np.zeros(1); pit = np.where(size < lines_from, 0., np.clip(size / 6., 3.4, pitch)) * px; P = np.where(I >= 0, pit[np.maximum(I, 0)] if len(O) else 0., pitch * 1.5 * px).astype(np.float32)
    return I, Z, M, T_, F, K, P
def layer(things, cam, L, W, H, ss=2, amb=.05, haze=1e6, casters=True, pitch=6.5, lines_from=8., ao=.22):
    """(colour times cover, cover, depth) at the size of the page, linear. haze: metres in which tone falls by e; negative: only that of the cargo"""
    w, h = W * ss, H * ss; I, Z, M, T_, F, K, P = _raw(things, cam, L, w, h, amb, haze, casters, pitch, lines_from, ao, w / 1920); im = cut(M, T_, F, K, P, R, NR, .08, LIN); a = (I >= 0).astype(np.float32); im *= a[..., None]
    f = lambda q: q.reshape(H, ss, W, ss, -1).mean((1, 3)); return f(im), f(a)[..., 0], Z.reshape(H, ss, W, ss).min((1, 3))
def to_lin(img): x = np.asarray(img, np.float32) / 255; return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4).astype(np.float32)
def over(img, cam, things, L, Z=None, halo=0., **kw):
    """lay the things over a picture. halo: pixels (of 1920) of dark round them"""
    u8 = img.dtype == np.uint8; H, W = img.shape[:2]; base = to_lin(img) if u8 else img; rgb, a, z = layer(things, cam, L, W, H, **kw)
    if Z is not None: k = (Z > z).astype(np.float32); rgb, a = rgb * k[..., None], a * k
    if halo > 0: r = max(1, round(halo * W / 1920)); b = cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)); base = base * (1 - b[..., None]) + LIN[0] * b[..., None]
    out = base * (1 - a[..., None]) + rgb; return burin.down(out, 1) if u8 else out
def draw(things, cam, L, W, H, ss=2, amb=.05, haze=1e6, casters=True, behind=None, pitch=6.5, lines_from=8., after=None, ao=.22, raw=False):
    w, h = W * ss, H * ss; I, Z, M, T_, F, K, P = _raw(things, cam, L, w, h, amb, haze, casters, pitch, lines_from, ao, w / 1920)
    if behind: behind(M, T_, F, K, cam.row())
    img = cut(M, T_, F, K, P, R, NR, .08, LIN)
    if after: after(*(img, Z, w, h, I)[:after.__code__.co_argcount])
    return img if raw else burin.down(img, ss)
# ------------------------------------------------------------------ beams
@njit(parallel=True, fastmath=True, cache=True)
def _ruled(img, Z, C, S, A, B, wide, tanh, n, k, col, near, stop, tail, fat):
    """n straight lines in the plane that holds the beam and faces us most: at u metres from the lamp the beam is wide + tanh * u to either side"""
    H, W = Z.shape; nx, ny, nz = A[1] * B[2] - A[2] * B[1], A[2] * B[0] - A[0] * B[2], A[0] * B[1] - A[1] * B[0]; wx, wy, wz = S[0] - C[0], S[1] - C[1], S[2] - C[2]; h = wx * nx + wy * ny + wz * nz
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx, dy, dz = C[3] * C[12] + C[6] * sx + C[9] * sy, C[4] * C[12] + C[7] * sx + C[10] * sy, C[5] * C[12] + C[8] * sx + C[11] * sy; l = ln(dx, dy, dz); dx /= l; dy /= l; dz /= l
            den = dx * nx + dy * ny + dz * nz
            if abs(den) < 1e-6: continue
            t = h / den
            if t <= 0 or t > Z[j, i]: continue
            px, py, pz = dx * t - wx, dy * t - wy, dz * t - wz; u = px * A[0] + py * A[1] + pz * A[2]
            if u <= near or u > stop: continue
            hw = wide + tanh * u; q = (px * B[0] + py * B[1] + pz * B[2]) / hw
            if abs(q) >= 1: continue
            f = (q * .5 + .5) * n; r = abs(f - math.floor(f) - .5); one = 2 * hw / n * (C[12] * W) / t                                    # one: samples from line to line
            c = k * clamp((stop - u) / (tail * stop + 1e-6), 0., 1.); half = max(c * .5 * one, min(fat, .42 * one)) if c > 0 else 0.
            a = clamp(half - r * one + .5, 0., 1.) if one > 2.2 else c
            for g in range(3): img[j, i, g] = img[j, i, g] * (1 - a) + col[g] * a
def _across(cam, at, a, along=None): b = np.cross(a, np.asarray(at, float) - cam.eye) if along is None else np.asarray(along, float) - a * (a @ np.asarray(along, float)); return b / np.linalg.norm(b)
def fan(img, Z, cam, at, aim, half=6., n=7, k=.34, near=1.4, stop=60., reg=10, tail=.6, fat=.8, along=None):
    """a beam as n ruled lines that part: half degrees to either side. It lies as it faces us most; with along=(x, y, z) it lies along that instead (a box's axis: then every line of it lands on the box)"""
    a = np.array(aim, float); a /= np.linalg.norm(a); _ruled(img, Z, cam.row(), np.array(at, float), a, _across(cam, at, a, along), .02, math.tan(math.radians(half)), n, k, LIN[reg], near, stop, tail, fat * img.shape[1] / 3840 * 2)
def bar(img, Z, cam, at, aim, wide=1.0, spread=0., n=5, k=.34, near=1.4, stop=60., reg=10, tail=.5, fat=.8):
    """the same as parallel lines: wide metres to either side, spread degrees more"""
    a = np.array(aim, float); a /= np.linalg.norm(a); _ruled(img, Z, cam.row(), np.array(at, float), a, _across(cam, at, a), wide, math.tan(math.radians(spread)), n, k, LIN[reg], near, stop, tail, fat * img.shape[1] / 3840 * 2)
@njit(parallel=True, fastmath=True, cache=True)
def _rim(img, Z, sx, sy, a, b, gap, far, ca, cb):
    H, W = Z.shape
    for j in prange(H):
        for i in range(W):
            z = Z[j, i]
            if z > far: continue
            dx, dy = sx - i, sy - j; l = math.sqrt(dx * dx + dy * dy) + 1e-6; dx /= l; dy /= l; k = 1.
            while k <= b + 1:
                u, v = int(i + dx * k + .5), int(j + dy * k + .5)
                if u < 0 or v < 0 or u >= W or v >= H: break
                if Z[v, u] > z + gap:
                    f = 1. if k <= a else clamp(b + 1 - k, 0., 1.); q = ca if k <= a else cb
                    for c in range(3): img[j, i, c] = img[j, i, c] * (1 - f) + q[c] * f
                    break
                k += 1.
def rim(img, Z, at, wide=2.6, inner=1.6, gap=1., far=1e8, regs=(10, 8)): k = Z.shape[1] / 1920; _rim(img, Z, at[0] * k, at[1] * k, wide * k, (wide + inner) * k, gap, far, LIN[regs[0]], LIN[regs[1]])
# ------------------------------------------------------------------ its windows: points on its skin, laid on afterwards as round spots, so that they never flicker
@njit(fastmath=True, cache=True)
def _march(kind, q, px, py, pz, dx, dy, dz, far):
    t = 0.
    for _ in range(400):
        d = field(kind, px + dx * t, py + dy * t, pz + dz * t, q)[0]
        if d < .08: return t
        t += d * .9
        if t > far: break
    return -1.
@functools.lru_cache(None)
def windows_of():
    """the warship's lit windows: places and the way they look, in its own axes"""
    q = np.zeros(NQ); q[0] = q[1] = 1.; P, N, r = [], [], np.random.default_rng(11)
    def put(p, d, far=700.):
        t = _march(SHIP, q, *p, *d, far)
        if t > 0: P.append(np.array(p, float) + np.array(d, float) * (t - .4)); N.append(-np.array(d, float))
    for s in (-1., 1.):
        for x in np.arange(190., -1090., -7.6):
            for z in (-3.6, 1.0):
                if r.random() < .50: put((x, s * 520., z), (0, -s, 0))
        for k in range(36):
            x = -20. - 14.5 - 29. * k; top = 40. + .070 * (-78. - x)
            for j in range(5):
                if x < -110. and r.random() < .55: put((x + 4. * (r.random() - .5), s * 420., top - 7. - 7.5 * j), (0, -s, 0))
        for k in range(32):
            x = -430. - 10.5 - 21. * k; top = 92. + .090 * (-430. - x)
            for j in range(6):
                if x > -1080. and r.random() < .50: put((x, s * 420., top - 6. - 7. * j), (0, -s, 0))
        for z in np.arange(192., 400., 8.5):
            for x in (-905., -935., -965., -990.):
                if r.random() < .33 and z < 292.: put((x, s * 300., z), (0, -s, 0))
        for x in np.arange(-770., -1070., -8.):
            for z in (112., 126., 140.):
                if r.random() < .42: put((x, s * 300., z), (0, -s, 0))
        for y in np.arange(2.6, 72., 5.2): put((-600., s * y, 370.), (-1., 0, 0))                                # the bridge: one row under the brow
    return np.array(P), np.array(N)
@njit(parallel=False, fastmath=True, cache=True)
def _spots(img, Z, C, P, N, rad, least, col, slack):
    H, W = Z.shape; F = C[12] * W
    for n in range(P.shape[0]):
        vx, vy, vz = P[n, 0] - C[0], P[n, 1] - C[1], P[n, 2] - C[2]; z = vx * C[3] + vy * C[4] + vz * C[5]
        if z < 1. or vx * N[n, 0] + vy * N[n, 1] + vz * N[n, 2] > 0: continue
        x, y = W / 2 + F * (vx * C[6] + vy * C[7] + vz * C[8]) / z, H / 2 - F * (vx * C[9] + vy * C[10] + vz * C[11]) / z; dist = math.sqrt(vx * vx + vy * vy + vz * vz)
        if not (0 <= x < W and 0 <= y < H): continue
        if Z[int(y), int(x)] < dist - slack - dist * .004: continue
        r = max(rad * F / z, least); k = min(1., .35 + rad * F / z / least)
        for j in range(max(int(y - r - 1), 0), min(int(y + r + 2), H)):
            for i in range(max(int(x - r - 1), 0), min(int(x + r + 2), W)):
                a = clamp(r + .5 - math.hypot(i + .5 - x, j + .5 - y), 0., 1.) * k
                for c in range(3): img[j, i, c] = img[j, i, c] * (1 - a) + col[c] * a
def windows_lit(img, Z, cam, at, rot, rad=.95, least=.62, reg=10, share=1.):
    """lay the lit windows on: call it in `after` (img linear, at the size of Z), before the beams"""
    P, N = windows_of(); n = int(len(P) * share); A = np.asarray(rot, float); _spots(img, Z, cam.row(), (P[:n] @ A + np.asarray(at, float)).astype(np.float64), (N[:n] @ A).astype(np.float64), rad, least * Z.shape[1] / 1920, LIN[reg], 6.)
# ------------------------------------------------------------------ the light itself
def poly(img, pts, reg, k=1.):
    """a hard-edged shape: places on a page 1920 wide"""
    h, w = img.shape[:2]; s = w / 1920; m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [np.int32(np.round(np.array(pts, float) * s * 16))], 255, cv2.LINE_AA, 4); j, i = np.nonzero(m); a = (m[j, i] / 255. * k)[:, None].astype(np.float32); img[j, i] = img[j, i] * (1 - a) + LIN[reg] * a
def disc(img, x, y, r, reg, k=1.):
    h, w = img.shape[:2]; s = w / 1920; x, y, r = x * s, y * s, max(r * s, .75); j0, j1, i0, i1 = max(int(y - r - 1), 0), min(int(y + r + 2), h), max(int(x - r - 1), 0), min(int(x + r + 2), w)
    if j1 <= j0 or i1 <= i0: return
    j, i = np.mgrid[j0:j1, i0:i1]; a = (np.clip(r + .5 - np.hypot(i + .5 - x, j + .5 - y), 0, 1) * k)[..., None].astype(np.float32); img[j0:j1, i0:i1] = img[j0:j1, i0:i1] * (1 - a) + LIN[reg] * a
def ring(img, x, y, r, wide, reg, k=1.):
    h, w = img.shape[:2]; s = w / 1920; m = np.zeros((h, w), np.uint8); cv2.circle(m, (int(round(x * s * 16)), int(round(y * s * 16))), int(round(r * s * 16)), 255, max(1, int(round(wide * s))), cv2.LINE_AA, 4); j, i = np.nonzero(m); a = (m[j, i] / 255. * k)[:, None].astype(np.float32); img[j, i] = img[j, i] * (1 - a) + LIN[reg] * a
def glare(img, x, y, r, across, up, down=None, rings=2, n=4, reg=10, lean=0., k=1.):
    """the great light looks at you: a hard white disc of radius r, and ruled hair lines that leave it in a cross: `across` long to either side, `up` and `down`; n to either side of the middle one, each shorter. Sizes in pixels of a 1920 page. No colour, no blinking"""
    down = up if down is None else down; c, s = math.cos(math.radians(lean)), math.sin(math.radians(lean)); f = lambda a, b: (x + a * c - b * s, y + a * s + b * c)
    for q in range(rings, 0, -1): ring(img, x, y, r * (1.30 + .34 * q), 1.0, 9 if q == 1 else 8, .8 * k)
    for L, dx, dy in ((across, 1, 0), (across, -1, 0), (up, 0, -1), (down, 0, 1)):
        for q in range(-n, n + 1):
            u = q / (n + .6); o = u * r * .92; a0 = r * math.sqrt(max(1 - (o / r) ** 2, 0.)) * .9; a1 = a0 + (L - r) * (1 - abs(u)) ** 2.2; w = max(1.5 * (1 - .55 * abs(u)), .7)
            poly(img, [f(dx * a0 - dy * (o - w), dy * a0 + dx * (o - w)), f(dx * a1 - dy * o, dy * a1 + dx * o), f(dx * a0 - dy * (o + w), dy * a0 + dx * (o + w))], reg, k)
    disc(img, x, y, r, reg, k)
def wake(img, Z, cam, at, rot, back=15., wide=1.2, long=40., n=5, k=.5, reg=10):
    """the light an engine leaves behind it: ruled lines, `long` metres, that run out. back: how far behind `at` its mouth is"""
    rot = np.asarray(rot, float); bar(img, Z, cam, np.asarray(at, float) - rot[0] * back, -rot[0], wide, -math.degrees(math.atan(wide * .8 / long)), n, k, .1, long, reg, tail=.95)
def into(img, Z, cam, things, L, amb=.06, casters=True, pitch=6.5):
    """into a linear picture at TWICE its final size, with its depth Z (metres along the ray, 1e9 where nothing is): what is nearer hides it, and it writes its own depth. (orbit/film.py's `steel`, for this fleet)"""
    h, w = Z.shape; I, D, M, T, F, K, P = _raw(things, cam, L, w, h, amb, 1e6, casters, pitch, 8., .22, w / 1920); im = cut(M, T, F, K, P, R, NR, .08, LIN); q = (I >= 0) & (D < Z); img[q] = im[q]; Z[q] = D[q]
# ------------------------------------------------------------------ the black behind them
@njit(parallel=True, fastmath=True, cache=True)
def _night(M, T_, F, C, dens, big, Q):
    """stars, by direction; Q: a planet's edge: unit direction of its middle 3, angular radius (0 none), how bright its rim, the place on its edge where it is brightest (unit vector) 3, how far that runs, how high the warm line of dawn stands there (radians, 0 none)"""
    H, W = M.shape
    for j in prange(H):
        for i in range(W):
            if M[j, i] >= 0: continue
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; l = ln(dx, dy, dz); dx /= l; dy /= l; dz /= l
            if Q[3] > 0:
                a = math.acos(clamp(dx * Q[0] + dy * Q[1] + dz * Q[2], -1., 1.)) - Q[3]
                if a >= 0 and Q[9] > 0:
                    co = clamp(dx * Q[5] + dy * Q[6] + dz * Q[7], -1., 1.); g = Q[9] * math.exp(-(math.acos(co) / Q[8]) ** 2)
                    if a < g: M[j, i] = DAWN; T_[j, i] = .34 + .64 * (1 - a / g); F[j, i] = a * 900.; continue
                if a < 0:
                    co = clamp(dx * Q[5] + dy * Q[6] + dz * Q[7], -1., 1.); g = math.exp(-(math.acos(co) / Q[8]) ** 2); M[j, i] = EARTH; T_[j, i] = Q[4] * math.exp(a / .10) * (.25 + .75 * g); F[j, i] = a * 420.; continue
            if dens <= 0: continue
            az = math.atan2(dx, dy); el = math.asin(clamp(dz, -1., 1.)); g = 26.; gi, gj = math.floor(az * g), math.floor(el * g)
            if h2(gi, gj) < dens and abs(el) < 1.3:
                ex = (gi + .2 + .6 * h2(gi + 7, gj)) / g; ey = (gj + .2 + .6 * h2(gi, gj + 9)) / g; b = h2(gi + 3, gj + 5)
                if math.hypot((az - ex) * math.cos(el), el - ey) < (.55 + 1.25 * b ** 6) * big: M[j, i] = STAR; T_[j, i] = 1. if b > .8 else 0.
def limb(cam, px, py, radius, lean=0.):
    """the direction of the middle of a planet of so many degrees' radius whose edge passes through this place of a 1920 page, level there (or leaning, degrees), with the planet below it"""
    d = toward(cam, px, py); u = cam.u * math.cos(math.radians(lean)) + cam.r * math.sin(math.radians(lean)); u = u - d * (u @ d); u /= np.linalg.norm(u); a = math.radians(radius); return d * math.cos(a) - u * math.sin(a)
def night(stars=.25, size=1., planet=None):
    """-> behind(M, T, F, K, C) for draw. planet: None or dict(at=direction of its middle, radius=degrees, rim=0..1, lit=direction of the brightest place on its edge, run=degrees, dawn=degrees: how high its thin warm line stands there, D and E)"""
    Q = np.zeros(10); n = lambda v: np.array(v, float) / np.linalg.norm(v)
    if planet: Q[:3] = n(planet['at']); Q[3] = math.radians(planet['radius']); Q[4] = planet.get('rim', .6); Q[5:8] = n(planet['lit']); Q[8] = math.radians(planet.get('run', 25.)); Q[9] = math.radians(planet.get('dawn', 0.))
    def behind(M, T_, F, K, C): _night(M, T_, F, C, stars, size * .82 / 1920 / C[12], Q)
    return behind
def save(p, img): p = pathlib.Path(p); p.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(p), img[..., ::-1])
