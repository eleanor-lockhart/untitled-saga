"""The hiding place: a dead side passage, its wall of plates all alike, the one with her mark, and the hole behind it. One model for H1 H2 W1 F16 W2 H3.

UNITS AND AXES. Metres. THE ORIGIN IS THE MIDDLE OF THE MARKED PLATE'S FACE. x along the passage (right, when you look at the wall), y INTO the wall (you stand at y < 0), z up.
    the wall's plates          each .42 square, one every PITCH = .44, rows at z = -.88, -.44, 0, .44; the marked one is column 0, row 0. Their faces are at y = 0, screws at (+-.178, 0, +-.178)
    the mark                   an epsilon, 5 cm high, scratched at MARK = (.120, 0, .128): the upper right corner
    the hole                   .37 wide and high, x and z -.185 .. .185, y 0 .. .50
    the floor                  z = FLOOR = -1.28 (a person: at = (x, y, FLOOR)); the ceiling z = .95; the other wall y = -1.15 (leave it out, other=0, when the camera must stand back)
    the mouth                  x = -6.6, far LEFT along the wall: there the bright corridor crosses (x -8.6 .. -6.6, along y), a big warm lamp in its far wall

STATE. Q = state(...): 40 numbers.
    plate=1                    0: it is not there (it has gone, or you draw it yourself)
    pose=(at, fwd, up)         where the marked plate is, home: ((0, 0, 0), (1, 0, 0), (0, 0, 1)). It carries its mark. It leaves towards y < 0
    turn, out, screws=1        its four screws: turned by so many radians, drawn out by so many metres; screws=0: no screws (draw your own: SCREW_AT)
    ion, plasma, rifle, baton  0 not in the hole, 1 strapped, 2 its strap floats loose. All four default to 1. They sit at SEAT[name] = (at, fwd, up) (arms.put), and are common/arms.py's own models, so new guns arrive here by themselves
    empty                      dict of the straps that float where no gun is: straps=(0, 1, 0, 0)
    t                          seconds, for what floats
    other=1, mouth=1           the opposite wall; the bright corridor
INSIDE NUMBA (put Q anywhere in your own vector, o = where it begins):
    d, m = niche.sdf(x, y, z, Q, o)                    m = 1 .. 23 (RAMPS[m]; GLOWS are light themselves). Add your own offset to m. d can be walked with as it is
    r = niche.ruling(x, y, z, nx, ny, nz, m)           metres along the ruling: times 90 for a wide shot, 300 to 700 for a close one
    d, m = niche.plate(x, y, z, 1)                     one loose plate in its own axes (as a part), its mark on it
  Do not put cache=True on a function that calls sdf: numba would keep the old guns when arms.py changes.
ALONE:  M, T, F, K, Z = niche.passes(cam, W, H, Q, L=None, lines=300)      the passes, not yet engraved (W, H in samples: twice the picture): put a face or hands into them (act.put). M is from 1; ramps: niche.RAMPS
        python saga/alison/common/niche.py [out.png]                       six views of it
LIGHT.  niche.lights(mouth=1., brought=1., hole=0.): the lamp at the mouth, warm, from far to the left along the wall, and the little cool light she brings (it throws no shadow); hole=1 when the plate is off and we should see what is in there

EXAMPLES
    from outside, the plate gone      Q = niche.state(plate=0, screws=0); cam = Cam((-.05, -.75, .05), (0, 0, 0), 40)
    from inside, looking out          Q = niche.state(plate=0, screws=0, other=1, rifle=0); cam = Cam((0, .46, .13), (0, -.6, .10), 24)     # her face at about (0, -.42, .12), facing (0, 1, 0). The rifle's seat is right under the lens: leave it out or raise the camera
    in kitbag, as one part            part(NICHE, (0, .06, 0)) with Q at the end of P, and in one(): d, m = niche.sdf(x, y, z, P, oq); return d, m + 40"""
import sys, math, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path[:0] = [p for p in (str(ROOT / 'saga'), str(ROOT / 'saga/alison/common')) if p not in sys.path]
import numpy as np, burin, arms
from numba import njit
from burin import ln, clamp, smin, box, cyl, cap, light, Cam
PLATE, PANEL, SCREW, SCRATCH, WALL, PIPE, FLOORM, RIB, HOLE, STRAP, LAMP = range(1, 12); ARMS = 12
RAMPS = {PLATE: [0, 1, 2, 8, 9], PANEL: [0, 1, 2, 8, 9], SCREW: [0, 1, 8, 9, 10], SCRATCH: [1, 9, 10, 10], WALL: [0, 0, 1, 2], PIPE: [0, 0, 1, 2, 3], FLOORM: [0, 0, 1, 2, 8], RIB: [0, 0, 1, 2, 3], HOLE: [0, 0, 1, 2], STRAP: [0, 1, 2, 3], LAMP: [14, 15, 15], **{ARMS + k: v for k, v in arms.RAMPS.items()}}
GLOWS = (LAMP,); PITCH = .44; FLOOR = -1.28; MARK = (.120, 0., .128); SCREW_AT = [(a * .178, 0., b * .178) for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
NAMES = ('ion', 'plasma', 'rifle', 'baton')
SEAT = dict(ion=((-.090, .085, -.110), (1, 0, 0), (0, 0, 1)), plasma=((.050, .195, -.060), (-1, 0, 0), (0, 0, 1)), rifle=((-.055, .330, .000), (1, 0, 0), (0, 0, 1)), baton=((.155, .200, -.080), (0, 0, 1), (1, 0, 0)))
_S = np.stack([arms.put(*SEAT[k]) for k in NAMES]); NQ = 40
def state(plate=1, pose=((0, 0, 0), (1, 0, 0), (0, 0, 1)), turn=0., out=0., screws=1, ion=1, plasma=1, rifle=1, baton=1, straps=(0, 0, 0, 0), t=0., other=1, mouth=1):
    Q = np.zeros(NQ); Q[0] = plate; Q[1:14] = arms.put(*pose); Q[14:17] = turn, out, screws; Q[17:21] = ion, plasma, rifle, baton; Q[21:25] = straps; Q[25] = t; Q[26] = other; Q[27] = mouth; return Q
@njit(fastmath=True, cache=True)
def _arc(x, z, cx, cz):                                                          # a bow open to the right
    X, Zz = (x - cx) / 1.35, z - cz; a = math.atan2(Zz, X)
    if abs(a) > .80: return abs(math.hypot(X, Zz) - .0125)
    s = 1. if Zz > 0 else -1.; return math.hypot(X - .0125 * .697, Zz - s * .0125 * .717)
@njit(fastmath=True, cache=True)
def scratch(x, z):
    """distance to the lines of the mark, in the plate's own plane. By hand, with something sharp, twice over"""
    x -= .120; z -= .128; x += .10 * z; d = min(_arc(x, z, 0., .0118), _arc(x, z, .0015, -.0122)) - .0016; return min(d, min(_arc(x + .0022, z - .0012, .0006, .0125), _arc(x - .0012, z + .0020, .001, -.0128)) - .0006)
@njit(fastmath=True, cache=True)
def _screw(x, y, z, turn, out, seed):
    """head on the face (y = 0), looking towards -y"""
    y += out; r = math.hypot(x, z); d = max(r - .0135, abs(y + .003) - .0035); a = turn + seed; c, s = math.cos(a), math.sin(a); d = max(d, -max(abs(x * c + z * s) - .0022, -y - .0100, y + .0030)); q = max(r - .0055 - .0007 * math.sin(y * 2600), abs(y - .018) - .018); return min(d, q)
@njit(fastmath=True, cache=True)
def plate(x, y, z, mark):
    """one plate, its face at y = 0 (looks to -y), .42 square, .016 thick"""
    d = box(x, y - .008, z, .208, .008, .208, .005); m = PLATE; q = max(abs(x), abs(z)); r = max(abs(q - .131) - .0035, abs(y) - .0045)
    d = max(d, -r)
    if q < .131: m = PANEL
    for a in (-1, 1): d = max(d, -(math.hypot(abs(x) - .178, z - a * .178) - .0050 if y > -.01 else 1.))
    if mark > .5 and d < .003:
        s = scratch(x, z)
        if s < 0: d += min(-s, .0008); m = SCRATCH
    return d, m
@njit(fastmath=True, cache=True)
def _strap(x, y, z, i, t):
    """a loose strap: fast at its lower end, the rest waves in the air. Local: x across the band, y out of the wall, z up"""
    u = clamp(z / .15, 0., 1.); w = math.sin(u * 5. - t * 1.3 + i * 1.7) * .020 * u; o = .050 * u * u + .028 * u * math.sin(t * .7 + i); return max(abs(y + o + w) * .80 - .0012, abs(x - .018 * u * math.sin(t * .9 + i * 2.)) - .011, abs(z - .075) - .075) * .75
@njit(fastmath=True)
def inside(x, y, z, Q, o):
    """what is in the hole"""
    d = 1e9; m = 0
    for i in range(4):
        g = Q[o + 17 + i]
        if g > .5:
            X, Y, Z = arms.loc(x, y, z, _S[i], 0); q = ln(X - .05, Y, Z - .03) - .24
            if q < d:
                if q > .02: d = q
                else:
                    if i == 0: q, mm = arms.ion(X, Y, Z, 0.)
                    elif i == 1: q, mm = arms.plasma(X, Y, Z)
                    elif i == 2: q, mm = arms.rifle(X, Y, Z, 0.)
                    else: q, mm = arms.baton(X, Y, Z, 0.)
                    if q < d: d = q; m = ARMS + mm
        loose = g > 1.5 or Q[o + 21 + i] > .5
        for k in range(2):
            if i == 0: sx, sy, sz, hy, hz = (.045 if k else -.120), .085, -.048 , .0290, .0400
            elif i == 1: sx, sy, sz, hy, hz = (-.060 if k else .075), .195, .010, .0350, .0440
            elif i == 2: sx, sy, sz, hy, hz = (.090 if k else -.070), .330, .088, .0320, .0480
            else: sx, sy, sz, hy, hz = .155, .200, (-.020 if k else -.130), .0240, .0240
            if loose:
                if i == 3: q = _strap(x - sx, y - sy, z - sz, i * 2 + k, Q[o + 25]) if k else 1e9
                else: q = _strap(x - sx, y - sy + .02, z - sz + hz, i * 2 + k, Q[o + 25])
            elif g > .5:
                if i == 3: q = max(abs(box(x - sx, y - sy, 0., hy, hz, 1., .012)) - .0014, abs(z - sz) - .010)
                else: q = max(abs(box(0., y - sy, z - sz, 1., hy, hz, .012)) - .0014, abs(x - sx) - .011)
            else: q = 1e9
            if q < d: d = q; m = STRAP
    return d, m
@njit(fastmath=True)
def sdf(x, y, z, Q, o):
    # the air: the passage, and the corridor that crosses its mouth
    a = min(.018 - y, z + 1.28, .95 - z, 3.2 - x, x + 7.4); 
    if Q[o + 26] > .5: a = min(a, y + 1.15)
    d = a; m = WALL
    if x < 3. and z + 1.28 < .1 + d:
        g = x * 9; g = abs(g - math.floor(g) - .5); h = y * 9; h = abs(h - math.floor(h) - .5); q = z + 1.28 + .012 * clamp((min(g, h) - .06) * -12 + .5, 0., 1.)
        if q <= d + 1e-6: d = q; m = FLOORM
    if x < -6.2 and Q[o + 27] > .5:
        c = min(x + 8.6, -6.6 - x, z + 1.28, 1.25 - z)
        if c > d:
            d = c; m = FLOORM if z + 1.28 <= c + 1e-6 else WALL
            q = max(-8.57 - x, abs(y + .55) - 1.25, abs(z + .05) - .80); q = max(x + 8.57, abs(y + .55) - 1.25, abs(z + .05) - .80)
            if q < d: d = max(q, 0.); m = LAMP
        f = max(abs(x + 6.6) - .07, min(min(-.05 - y, y + 1.10), .88 - z))                                             # the frame of the mouth
        if Q[o + 26] > .5 and f < d: d = f; m = RIB
    # the plates
    if y > -.35 and -1.12 - .2 < z < .9:
        u = math.floor(x / PITCH + .5); v = clamp(math.floor(z / PITCH + .5), -2., 1.); X, Zz = x - u * PITCH, z - v * PITCH; here = u == 0 and v == 0; room_ = u > -15
        if here:
            hole = -box(x, y - .25, z, .185, .25, .185, .012)
            if hole > d - .0 or (abs(x) < .185 and abs(z) < .185 and y > -.0): 
                q = max(d, hole)
                if q == hole or d < 0: m = HOLE
                d = q
        elif room_:
            q, mm = plate(X, y, Zz, 0.)
            if q < .02:
                e = _screw(abs(X) - .178, y, abs(Zz) - .178, 0., 0., (u * 1.7 + v * 2.9 + (1.3 if X > 0 else 0.) + (.6 if Zz > 0 else 0.)))
                if e < q: q = e; mm = SCREW
            if q < d: d = q; m = mm
        # a step into the next cell is never longer than to its border and a little
        if room_ and y > -.03: d = min(d, max(.22 - max(abs(X), abs(Zz)), 0.) + .006) if not here or max(abs(X), abs(Zz)) > .19 else d
    if Q[o] > .5 or Q[o + 16] > .5:
        X, Y, Zz = arms.loc(x, y, z, Q, o + 1); q = box(X, Y - .008, Zz, .21, .03, .21, .002)
        if q < d:
            if q > .02: d = q
            else:
                if Q[o] > .5:
                    q, mm = plate(X, Y, Zz, 1.)
                    if q < d: d = q; m = mm
                if Q[o + 16] > .5:
                    e = _screw(abs(X) - .178, Y, abs(Zz) - .178, Q[o + 14] * (1. if X * Zz > 0 else 1.), Q[o + 15], .5)
                    if e < d: d = e; m = SCREW
    if (Q[o] < .5 or abs(Q[o + 2]) > .002 or y > .017) and abs(x) < .4 and abs(z) < .4 and y > -.25:
        q, mm = inside(x, y, z, Q, o)
        if q < d: d = q; m = mm
    # skirting, pipes, ribs
    q = box(0., y - .02, z + 1.20, 1., .05, .085, .01)
    if q < d and x > -6.55: d = q; m = RIB
    q = min(math.hypot(y + .045, z - .735) - .036, math.hypot(y + .040, z - .845) - .052, math.hypot(y + .30, z - .90) - .030); k = x / 1.32; k = abs(k - math.floor(k) - .5) * 1.32; q = min(q, max(min(math.hypot(y + .045, z - .735) - .046, math.hypot(y + .040, z - .845) - .062), k - .035)); q = max(q, -6.5 - x)
    if q < d: d = q; m = PIPE
    if Q[o + 26] > .5:
        q = min(math.hypot(y + 1.08, z - .55) - .055, math.hypot(y + 1.10, z - .38) - .030, math.hypot(y + 1.06, z + .62) - .070); k = (x + .5) / 1.32; k = abs(k - math.floor(k) - .5) * 1.32; e = max(min(math.hypot(y + 1.08, z - .55) - .068, math.hypot(y + 1.06, z + .62) - .084), k - .04); q = max(min(q, e), -6.5 - x)
        if q < d: d = q; m = PIPE
        q = max(k - .05, -1.07 - y if y > -1.07 else -1., y + 1.09, -6.5 - x); q = max(k - .05, y + 1.09, -6.5 - x)
        if q < d: d = q; m = RIB
    return d * .90, m
@njit(fastmath=True, cache=True)
def ruling(x, y, z, nx, ny, nz, m):
    if m == FLOORM or abs(nz) > .8: return y
    if m == PIPE: return z * .8 - y
    if m >= ARMS or m == STRAP: return z + .30 * y + .15 * x
    if m == HOLE: return z + .6 * y if abs(nx) > .6 or abs(nz) < .6 else y + .3 * x
    return z
def lights(mouth=1., brought=1., at=(-.45, -.75, .35), hole=0.):
    """at: where the light she brings is. hole: how much of it falls into the hole (0: black in there)"""
    L = [light(1, (-6.0, -.62, .30), 8. * mouth, 15, 2.2), light(1, (-7.5, -.55, .40), 1.5 * mouth, 15, 2.0)]; return L + ([light(1, at, 1.7 * brought, -1, .75, skip=-2)] if brought > 0 else []) + ([light(1, (-.13, -.30, .20), 2.2 * hole, -1, .42)] if hole > 0 else [])
@njit(fastmath=True)
def _scene(x, y, z, P): return sdf(x, y, z, P, 1)
@njit(fastmath=True)
def _phase(x, y, z, nx, ny, nz, m, P): return ruling(x, y, z, nx, ny, nz, m) * P[0]
def passes(cam, W, H, Q, L=None, lines=300., far=12., amb=.06):
    M, T, F, K, Z = burin.trace(_scene, _phase, W, H, cam.row(), np.concatenate([[lines], Q]), np.array(L if L is not None else lights(), float), far, amb, .5 / cam.mm * 36 / W); T[M == LAMP] = .8; return M, T, F, K, Z
def tables(n=24):
    """RA, NR, OWN for burin.engrave"""
    RA = np.zeros((n, 8), np.int64); NR = np.full(n, 2, np.int64)
    for m, r in RAMPS.items(): RA[m, :len(r)] = r; NR[m] = len(r)
    return RA, NR, np.isin(np.arange(n), (LAMP, FLOORM, WALL, SCRATCH, HOLE)).astype(np.int64)
if __name__ == '__main__':
    import cv2, time; W, H = 1280, 720; o = []
    for cam, Q, n, L in ((Cam((2.2, -.60, .15), (-6, -.60, -.25), 26), state(), 60, lights()), (Cam((-.75, -1.6, .10), (.15, 0, -.02), 30), state(other=0), 160, lights()), (Cam((-.05, -.80, .05), (0, 0, 0), 40), state(plate=0, screws=0), 400, lights(hole=1.)), (Cam((0, .47, .13), (0, -.6, .08), 22), state(plate=0, screws=0, rifle=0), 300, lights()),
                         (Cam((-.25, -1.0, .10), (.05, 0, .03), 38), state(pose=((.10, -.22, .16), (1, .25, -.3), (.2, .3, 1)), turn=2., out=.05, ion=2, plasma=2, t=1.), 350, lights(hole=1.)), (Cam((-.30, -.62, .16), (.04, .1, -.03), 40), state(plate=0, screws=0, ion=0, plasma=2, straps=(1, 0, 0, 0), t=2.), 450, lights(hole=1.))):
        t0 = time.time(); M, T, F, K, Z = passes(cam, W, H, Q, L, lines=n); print(round(time.time() - t0, 2)); o.append(burin.down(burin.engrave(M, np.clip(T, 0, .999), F, K, *tables(), 6.6 * W / 1920, .10, burin.LIN), 2))
    cv2.imwrite(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / 'out/alison/p2/figure/niche.png'), np.vstack([np.hstack(o[:2]), np.hstack(o[2:4]), np.hstack(o[4:])])[..., ::-1])
