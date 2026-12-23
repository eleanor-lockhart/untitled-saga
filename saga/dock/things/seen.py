"""What stands in the dark glass of the hole (F4): the room behind him, small, sharp, the other way round. The red-haired girl at the rail, the young one beside her, and at the edge the white half of a face that watches him look.
    im, a = seen(bw, bh, turn=0..1, up=0..1, t, ss, full)      the picture (linear) at bw x bh pixels, and how much of it there is. turn: her head comes round to us. full: how wide the whole frame is (for the lines)"""
import math, numpy as np, cv2, crimson, burin, crew5 as C5, act5, faces5
from numba import njit
from burin import Cam, light, cyl, box
from ease import sm
A_ = np.array
RAIL, POST, BACK = range(3); MINE = {RAIL: [0, 1, 8, 9, 10], POST: [0, 1, 8, 9], BACK: [0, 1, 2, 3]}
@njit(fastmath=True)
def scene(x, y, z, P):
    d, m = C5.people(x, y, z, P); q = math.hypot(y - .30, z - 1.02) - .020
    if q < d: d = q; m = RAIL
    s = x / .62; q = max(math.hypot((s - math.floor(s) - .5) * .62, y - .30) - .013, z - 1.02) * .9
    if q < d: d = q; m = POST
    return min(d, 20.) * .92, m
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    if m >= 32: return C5.people_phase(x, y, z, m, P)
    return z * 170 + x * 40
EYES = A_([.02, -2.05, 1.66])
def seen(bw, bh, turn=0., t=0., ss=2, full=1920, line=5.4):
    a = A_([.02, .02, 0]); yo = A_([.40, .12, 0]); st = A_([-.226, -.88, -.115]); k = turn * turn * (3 - 2 * turn); him = EYES + (.0, .0, .0)
    fa = A_([.50, .25, 1.60]) * (1 - k) + him * k
    A = C5.pose('alison', a, C5.frame((.28, -1, 0)), handr=(.28, .22, 1.05), handl=(-.30, .26, 1.04), look=tuple(fa), turnmax=80, act=dict(gaze=tuple(fa), corner=.35 * (1 - k), lid=.92, key=(-.45, -.75, .45), kp=1.0, fill=(.8, -.4, .1), fp=.35, amb=.16, burnt=1.))
    Y = C5.pose('apprentice', yo, C5.frame((-.50, -1, 0)), handr=(.26, .24, 1.06), handl=(-.20, .30, 1.12), look=tuple(A['H']), turnmax=70, act=dict(gaze=tuple(A['H']), corner=.6, cheek=.5, key=(-.45, -.75, .45), kp=.9, amb=.14))
    S = C5.pose('steward', st, C5.frame((.34, -1, 0)), handr=(.2, .3, 1.), handl=(-.2, .3, 1.), look=tuple(him), act=dict(gaze=tuple(him), key=(-.30, -.85, .35), kp=.52, amb=.10))      # in the shade: her red hair is to be seen before his white
    ps = [A, Y, S]; P = C5.pack(ps); L = [light(0, (-.45, -.75, .55), .62, -1, skip=-2), light(0, (.85, .10, .25), .40, 14, skip=-2)]; cam = Cam(EYES, (.02, 0, 1.590), 88)
    im = C5.picture(scene, phase, cam, P, L, [(p, None) for p in ps], MINE, bw // ss, bh // ss, ss, t=t, far=8., amb=.05, own=(), pitch=line * (full / ss / 1920) * 1920 / (bw // ss), raw=True, float_=1.)
    return np.maximum(im[:, ::-1], burin.LIN[0])
def hers(bw, bh, t=0., aside=0., ss=2, full=1920, line=5.4):
    """W3: the one who has just wiped it: near, alone, lit from below by the pictures that are left. Nothing in her face; then only her eyes go to the side (aside 0..1): has anybody seen it? (A stranger took the finger for the captain's; from here on everybody knows whose it was, and waits for him to find out.)"""
    a = A_([.02, .02, 0]); eye = A_([.07, -.84, 1.475]); A = C5.pose('alison', a, C5.frame((.02, -1, 0)), handr=(.30, .20, 1.02), handl=(-.30, .20, 1.02), look=tuple(eye + (0, 0, .04)), turnmax=80, act=dict(gaze=tuple((eye + (0., 0., -.01)) * (1 - aside) + A_([-1.05, -.62, 1.60]) * aside), corner=.30 * aside, lid=.90 - .06 * aside, key=(.30, -.66, -.66), kp=.84, light=14, fill=(-.8, -.35, .40), fp=.38, amb=.09, burnt=1.))
    P = C5.pack([A]); L = [light(0, (.30, -.66, -.66), .50, 14, skip=-2), light(0, (-.75, -.35, .55), .45, -1, skip=-2)]; cam = Cam(eye, (.02, 0, 1.622), 56)
    im = C5.picture(scene, phase, cam, P, L, [(A, None)], MINE, bw // ss, bh // ss, ss, t=t, far=8., amb=.05, own=(), pitch=line * (full / ss / 1920) * 1920 / (bw // ss), raw=True, float_=1.)
    return np.maximum(im[:, ::-1], burin.LIN[0])
