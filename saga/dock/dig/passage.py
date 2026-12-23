"""P3: down a passage. The props are clock.PASSAGE's; the camera ends exactly where PASSAGE says, so that D5 can be laid over it. She is ahead with the light."""
from memkit import *
from ruled import passage
from behind import follower
import people as PP
SL, STEP = math.tan(math.radians(clock.PASSAGE['slope'])), clock.PASSAGE['step']; FL, TP, HI, NF = (float(clock.PASSAGE[k]) for k in ('floor', 'top', 'high', 'n'))
@njit(fastmath=True)
def tunnel(x, y, z, P):
    zz = z - SL * y; X = abs(x); lean = FL - (FL - TP) * zz / HI; k = math.floor(y / STEP + .5); m = ROCK
    side = lean + .16 - X; q = side; roof = HI + .12 - zz
    if min(side, roof) < .5: b = .10 * vn(y * 1.7 + (5. if x > 0 else 0.), zz * 1.7) + .05 * vn(y * 6, zz * 6 + (9. if x > 0 else 0.)) + .018 * vn(y * 19, zz * 19 + x * 7); q = min(side + b - .06, roof + .12 * vn(x * 2.2, y * 1.6) + .05 * vn(x * 7, y * 7) - .06)
    else: q = min(side, roof) - .1
    d = q * .8
    q = zz + .012 - .035 * vn(x * 3.1, y * 3.1) - .010 * vn(x * 13, y * 13); q = min(q, box(X - .30, 0., zz - .02, .025, 1., .03, .008))                    # the floor, two rails of planks on it
    if q * .8 < d: d = q * .8
    if k >= 1 and k <= NF:                                                                  # two legs and a cap, knocked together out of round timber
        yy = y - k * STEP; t = .5 * (h2(k, 3.) - .5) * .05; s = 1. if x > 0 else -1.; q = max(math.hypot(X - lean - .085 + .008 * math.sin(zz * 3 + k + s), yy + t * s) - (.085 + .012 * h2(k, 4. + s)), zz - HI - .05); q = min(q, max(math.hypot(zz - HI - .085 - .012 * math.sin(x * 2 + k), yy) - .095, X - TP - .24)); q = min(q, box(X - lean - .02, yy, zz - HI + .17, .035, .05, .10, .01))
        if q * .9 < d: d = q * .9; m = WOOD
    e = STEP * .5 - abs(y - k * STEP) + .16; return min(d, max(e, .06)), m
@njit(fastmath=True)
def scene3(x, y, z, P):
    d, m = tunnel(x, y, z, P); q, mm = PP.people(x, y, z, P)
    if q < d: d = q; m = mm
    q = ln(x - P[2], y - P[3], z - P[4]) - .050
    if q < d: d = q; m = LAMP
    return d, m
@njit(fastmath=True)
def phase3(x, y, z, nx, ny, nz, m, P):
    if m >= 32: return PP.people_phase(x, y, z, m, P)
    if m == WOOD: return z * 40. + x * 40.
    return (y * 9. if abs(nx) > .5 else y * 9. + .6 * math.sin(x * 9)) + .8 * vn(y * 2, z * 2)
RA, NN, OO = PP.ramps({m: [int(v) for v in RAMP[m, :NR[m]]] for m in range(14)}, own=[m for m in range(14) if OWN[m]])
for m in range(32, 32 + 24): RA[m, :5] = [0, 0, 0, 1, 14]; NN[m] = 5; OO[m] = 1
RA[32 + PP.HAIR, :4] = [0, 13, 13, 13]; NN[32 + PP.HAIR] = 4; RA[32 + PP.SCALP, :4] = [0, 0, 13, 13]; NN[32 + PP.SCALP] = 4; RA[ROCK, :5] = [0, 0, 1, 8, 9]; RA[WOOD, :5] = [0, 0, 8, 9, 9]
def P3(t, W, H, ss=2):
    dur = clock.LEN['P3']; u = t / dur; back = STEP * .8 * (1 - u); bob = .022 * math.sin(2 * math.pi * 2.1 * t); cam, fr = passage(); d = np.array([.012 * math.sin(2 * math.pi * 1.05 * t), -back, -SL * 0 + bob * (1 - sm(.75, 1., u)) + SL * -back]); cam.eye = cam.eye + d
    y = 7.7 + 1.25 * t; at = (-.10, y, SL * y + .02); wk, _ = PP.walk(t + .2); wk['handr_w'] = (.27, y + .38, SL * y + 1.02); p = PP.pose('alison', at=at, A=PP.frame(fwd=(0, 1, 0), up=(0, 0, 1)), **wk); lamp = np.array([.33, y + .46, SL * y + .86]); P = PP.pack([p], room=lamp)
    L = [light(1, lamp, 3.4, 14, 2.3, skip=LAMP), light(1, tuple(cam.eye + np.array([-.45, .25, -.55])), 1.55, -1, 3.2)]; B = trace(scene3, phase3, cam, W, H, P, L, ss, far=26., amb=.02)
    PP.dress(B.M, B.T, B.F, B.K, B.Z, cam, [(p, None)], np.array(L, float), t, .0, (0, 0, -1), (.3, .8, -.2)); haze(B, cam, lamp, .80, .20); img = burin.engrave(B.M, B.T, B.F, B.K, RA, NN, OO, 6.5 * ss * H / 1080, .08, LIN); img[B.M < 0] = LIN[0]; glow(img, (B.M == LAMP) * 1., 14, ss, H, 1.3, ((8, .8), (34, .6), (120, .5)))
    F = follower(cam, W, H, cam.eye - np.array(clock.PASSAGE['eye'], float), two(t), tuple(lamp), ss); k = F.Z < B.Z; img[k] = F.img[k]; return burin.down(img, ss)
