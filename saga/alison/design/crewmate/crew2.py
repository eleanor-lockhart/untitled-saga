"""Crewmate 2: somebody's boots come too.   ... uv run python saga/alison/design/crewmate/crew2.py [--small]"""
from head import *
import time
JACK, JIN, COLL, BELLY, TROU, BELT, RING, STUD, HAND_, NAILM, WLEA, WSOLE, WMAG, WTRIM, ELEA, ESOLE, EMAG, ETRIM, EHOLE, WALLM, RIBM, FLOORM, STRIP, SKYM, TIE = range(10, 35)
Q = face_pose(wide=.50, nose=.10, cheek=.19, lidl=1.12, lidr=1.12, gx=17, gz=-15, lift=.60, tilt=.42, smile=1.15, full=.9)
HC = (-.055, -.045, 1.735); HS = .150; HY, HP, HR = math.radians(24), math.radians(9), math.radians(-7)                # he looks down, and to the side, at them
#        ankle x, y, height of the sole, which way the toe goes (0 at us, + the picture's right), heel up
FEET = np.array([(-.20, .12, .0, .55, .32), (.13, -.12, .0, .62, .0), (.60, .10, .0, .60, .0), (.93, -.16, .035, .66, -.36)])       # his, his, and the two with nobody in them
HIP = ((-.115, .0, .985), (.085, .0, .985)); KNEE = ((-.115, -.07, .56), (.155, -.15, .555))
HL = hold((.440, -.14, .955), (.34, -.30, -.90), (.55, -.6, .25), HN.blend(HN.RELAXED, HN.FLAT, .45), False, forelen=.10, fore=(-.075, .16, .23))
HRR = hold((-.262, -.150, 1.045), (.75, -.25, -.55), (.2, .95, -.1), HN.blend(HN.RELAXED, HN.FIST, .35), True, forelen=.10, fore=(-.163, .18, .155))
BR = spline([(-.03, .10, 1.86), (-.12, .16, 1.985), (-.27, .15, 2.02), (-.42, .10, 1.95), (-.56, .06, 1.955), (-.68, .05, 2.05), (-.80, .04, 2.075)], 27)        # the plait, which nothing holds down
@njit(fastmath=True)
def feet(x, y, z, a, b):
    d = 9.; m = 0
    for i in range(a, b):
        f = FEET[i]; X = x - f[0]; Y = y - f[1]; Z = z - f[2]; c, s = math.cos(f[3]), math.sin(f[3]); X, Y = X * c + Y * s, -X * s + Y * c
        py = -.17 if f[4] > 0 else .05                                                                              # it rolls over the toe, or lands on the heel
        c, s = math.cos(f[4]), math.sin(f[4]); Y -= py; Y, Z = Y * c + Z * s, -Y * s + Z * c; Y += py
        q, k = boot(X, Y, Z, max(0., i - 1.), .43)
        if q < d: d = q; m = k + (WLEA if i < 2 else ELEA)
    return d, m
@njit(fastmath=True)
def body(x, y, z):
    d = 9.; m = 0
    hx, hy, hz = turn(x - HC[0], y - HC[1], z - HC[2], HY, HP, HR); hx /= HS; hy /= -HS; hz /= HS
    d, m = face(hx, hy, hz, Q); d *= HS
    # hair: close at the sides, a crest pulled back into the plait
    q = ell(hx, hy + .14, hz - .30, .775, .85, .77); q = max(q, hy - (.42 - .5 * abs(hx) ** 2 + .22 * hz)); q = max(q, -.02 - hz + .55 * (hy + .2) * (hy > -.2)) * HS
    if q < d: d = q; m = TIE
    q = ell(hx + .06, hy + .10, hz - .80, .40, .74, .42) + .022 * math.sin(hx * 26 + 3 * hy); q = max(q, hy - .50) * HS * .85
    if q < d: d = q; m = HAIR
    q = (math.hypot(math.hypot(abs(hx) - .81, hz + .27) - .075, hy + .02) - .024) * HS
    if q < d: d = q; m = RING
    for i in range(BR.shape[0] - 1):
        t = i / 26.; s = 1. if i % 2 else -1.; q = cap(x, y, z, BR[i, 0], BR[i, 1], BR[i, 2] + .012 * s, BR[i + 1, 0], BR[i + 1, 1], BR[i + 1, 2] - .012 * s, .040 - .016 * t, .030 - .016 * t)
        if q < d: d = q; m = HAIR if i < 22 else JACK
    # neck and bare middle
    c = cap(x, y, z, -.02, .01, 1.42, -.045, -.02, 1.62, .062, .056); w = ell(x + .01, y - .0, z - 1.13, .148, .105, .22)
    w = smax(w, -cap(x, y, z, -.012, -.125, 1.00, -.018, -.135, 1.26, .012, .016), .03); w = smax(w, -(ln(x + .010, y + .105, z - 1.075) - .012), .01)
    c = min(c, smin(w, ell(x + .01, y, z - 1.0, .165, .118, .10), .06))
    if c < d: d = c; m = BELLY
    # a short jacket, wide in the shoulder
    j = ell(x + .015, y - .005, z - 1.335, .205, .140, .20); j = smin(j, cap(abs(x + .02), y, z, .05, .01, 1.455, .235, .012, 1.452, .075, .080), .07)
    fold = .006 * math.sin(26 * z + 9 * x + 2 * math.sin(11 * x)) * clamp((1.46 - z) * 6, 0., 1.)
    hem = 1.215 + .10 * (x + .015); j = max(j + fold, hem - z); q = math.hypot(x + .015, (y - .005) * 1.35)
    k = COLL if y < 0 and abs(x + .02 - .32 * (z - 1.22)) < .008 else JACK; q2 = max(abs(math.hypot((x + .015) / 1.27, (y - .005) * 1.12) - .150) - .010, abs(z - hem - .012) - .022)
    j = min(j, q2 * .8)
    if j < d: d = j; m = k
    # the collar stands higher than it needs to
    q = math.hypot(x + .035, (y - .010) * 1.05); h = clamp((z - 1.47) / .17, 0., 1.); top = 1.625 + .075 * clamp((y + .02) / .1, -1., 1.) + .03 * abs(x + .035) / .1
    q = max(abs(q - .098 - .050 * h) - .008, max(1.45 - z, z - top)); 
    if y < 0: q = max(q, .042 + .05 * h - abs(x + .035))
    if q * .8 < d: d = q * .8; m = COLL if math.hypot(x + .035, (y - .010) * 1.05) < .098 + .050 * h else JACK
    # arms
    for i in range(2):
        if i == 0: ax, ay, az, ex, ey, ez, wx, wy, wz = -.262, .01, 1.445, -.425, .03, 1.200, -.274, -.137, 1.056
        else: ax, ay, az, ex, ey, ez, wx, wy, wz = .232, .01, 1.445, .365, .02, 1.185, .436, -.132, .967
        q = cap(x, y, z, ax, ay, az, ex, ey, ez, .080, .058); q = smin(q, cap(x, y, z, ex, ey, ez, wx * .8 + ex * .2, wy * .8 + ey * .2, wz * .8 + ez * .2, .060, .046), .03)
        t = (x - ex) * .6 + z; q += .006 * math.sin(t * 62 + 4 * math.sin(y * 17)) * (.4 + .6 * math.exp(-((z - ez) / .10) ** 2))
        if q < d: d = q; m = JACK
        ux, uy, uz = wx - ex, wy - ey, wz - ez; L = ln(ux, uy, uz); t = ((x - ex) * ux + (y - ey) * uy + (z - ez) * uz) / L; px, py, pz = x - ex - ux * t / L, y - ey - uy * t / L, z - ez - uz * t / L
        q = max(ln(px, py, pz) - .052, abs(t - L * .80) - .026) - .003
        if q < d: d = q; m = COLL
    # legs
    q = ell(x + .012, y - .012, z - .985, .180, .128, .125); q = max(q, z - 1.045 + .06 * abs(x))
    for i in range(2):
        f = FEET[i]; q = smin(q, cap(x, y, z, HIP[i][0], HIP[i][1], HIP[i][2] - .03, KNEE[i][0], KNEE[i][1], KNEE[i][2], .098, .062), .05); q = smin(q, cap(x, y, z, KNEE[i][0], KNEE[i][1], KNEE[i][2], f[0] + (.03 if i == 0 else 0.), f[1] - (.02 if i == 0 else 0.), .22, .062, .052), .03)
    q += .004 * math.sin(z * 55 + 8 * x) * math.exp(-((z - .57) / .09) ** 2) + .004 * math.sin(z * 50 + 14 * abs(x)) * math.exp(-((z - .90) / .06) ** 2)
    if q < d: d = q; m = TROU
    for k in range(3):
        rr = math.hypot((x + .012) / 1.38, y - .012); q = max(abs(rr - .128) - .009, abs(z - 1.030 - .02 * k * 0 + .16 * (x + .01) * (k == 1) - .0) - .018) if k < 2 else 9.
        if q * .7 < d: d = q * .7; m = BELT
    q = math.hypot(math.hypot(x - .150, z - .985) - .026, y + .085) - .0065
    if q < d: d = q; m = RING
    q = box(x + .012, y + .125, z - 1.03, .030, .010, .024, .004)
    if q < d: d = q; m = RING
    e, k = hnd(x, y, z, HL)
    if e < d: d = e; m = HAND_ if k != 1 else NAILM
    e, k = hnd(x, y, z, HRR)
    if e < d: d = e; m = HAND_ if k != 1 else NAILM
    return d, m
@njit(fastmath=True)
def scene(x, y, z, P):
    # a passage: ribs that meet overhead, a long window, a floor of plates
    d = z; m = FLOORM; g = min(abs((x + 50.2) % .9 - .45), abs((y + 20.) % .75 - .375)); 
    if z < .05: d = z + .010 * (g < .008)
    q = 1.75 - y
    if .80 < z < 2.02 and q < .3: q = max(q, min(min(z - .80, 2.02 - z), .3))
    if q < d: d = q; m = WALLM
    xr = (x + 50. + .62) % 1.9 - .95
    q = box(xr, y - 1.62, z - 1.4, .085, .16, 1.6, .02); q = min(q, box(xr, y - 1.50, z - 1.4, .030, .10, 1.6, .015))
    if q < d: d = q; m = RIBM
    q = min(box(x, y - 1.64, z - .78, 9., .09, .035, .01), box(x, y - 1.64, z - 2.05, 9., .09, .045, .01))
    if q < d: d = q; m = RIBM
    q = math.hypot(y - 1.36, z - .98) - .020
    if q < d: d = q; m = RIBM
    q = box(x, y - 1.72, z - .10, 9., .05, .016, .004)
    if q < d: d = q; m = STRIP
    b = max(max(abs(x + .15) - .75, abs(y) - .34), z - 2.22)
    if b > .25: d = min(d, b)
    else:
        e, k = body(x, y, z)
        if e < d: d = e; m = k
    b = max(max(abs(x - .30) - .95, abs(y) - .5), z - .60)
    if b > .15: d = min(d, max(b, .1))
    else:
        e, k = feet(x, y, z, 0, 4)
        if e < d: d = e; m = k
    return d, m
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    if m == FLOORM: return math.hypot(x - .75, y * 1.0) * 70
    if m in (WALLM,): return z * 80
    if m == RIBM: return (z if abs(nz) < .7 else x) * 100
    if m in (SKIN, LID, LIP): return (z - .35 * x + .3 * y) * 150
    if m == HAIR: return (x * .9 + z * .9 + y) * 170
    if m == TROU: return (z + .5 * abs(x) + .5 * y) * 110
    if m == JACK: return (z + .35 * x * (1. if x > 0 else -1.) + .4 * y) * 120
    return (z + .3 * x + .3 * y) * 130
R = {SKIN: [0, 2, 14, 14, 10], LID: [0, 2, 14, 14], WHITE: [8, 9, 10, 10], IRIS: [0, 11, 11], PUPIL: [0, 0], BROW: [0, 0, 1], LIP: [1, 2, 13, 13], LINE: [0, 0], HAIR: [0, 0, 1, 11, 12], GLINT: [10, 10], TIE: [0, 0, 1, 2, 8],
     JACK: [0, 0, 1, 11, 12], JIN: [0, 1], COLL: [0, 1, 8, 9, 10], BELLY: [0, 2, 14, 14, 10], TROU: [0, 0, 1, 2, 8, 9], BELT: [0, 1, 8, 9], RING: [1, 9, 10, 10], HAND_: [0, 2, 14, 14, 10], NAILM: [0, 0, 1, 11], WLEA: [0, 0, 1, 2, 8, 9], WSOLE: [0, 0, 1, 8],
     WMAG: [12, 12], WTRIM: [0, 1, 8, 9], ELEA: [0, 1, 11, 12, 12, 10], ESOLE: [1, 8, 9, 10], EMAG: [12, 12], ETRIM: [1, 8, 9, 10, 10], EHOLE: [0, 0, 0, 1], WALLM: [0, 0, 1, 2], RIBM: [0, 0, 1, 2, 3], FLOORM: [0, 0, 1, 2, 11], STRIP: [3, 9], SKYM: [0, 1, 2, 3, 9]}
def sky(cam, w, h):
    d = burin.rays(cam, w, h); x, z = d[..., 0] / d[..., 1], d[..., 2] / d[..., 1]; r = np.hypot((x - .62) * .55, z - .03) + 1e-4; a = np.arctan2(z - .03, x - .62); lr = np.log(r) + .06 * np.sin(3 * a + 1)
    return np.clip((.12 + .60 * (.5 + .5 * np.sin(lr * 8)) ** 1.4 + .2 * (.5 + .5 * np.sin(lr * 21 + 2))) * np.clip((r - .02) / .10, 0, 1), 0, .8), lr * 60
def main(small):
    t0 = time.time(); wd = 960 if small else 1920; ss = 2; w, h = wd * ss, wd * 9 // 16 * ss; cam = Cam((.12, -6.6, 1.22), (.13, 0, 1.09), mm=57); pitch = 5.5 * ss * wd / 1920
    lights = [light(0, (-.50, -.75, .55), .86, -1), light(0, (.90, .30, .35), .42, -1), light(1, (.72, -.35, .10), .55, 12, .30), light(1, (.0, -.35, .06), .22, 12, .22)]
    M, T, F, K, Z = burin.trace(scene, phase, w, h, cam.row(), np.zeros(1), np.array(lights, float), 14., .13, .5 / cam.mm * 36 / w)
    st, sf = sky(cam, w, h); s = (M < 0) | (Z > 9.); M = np.where(s, SKYM, M).astype(np.int16); T = np.where(s, st, T).astype(np.float32); F = np.where(s, sf, F).astype(np.float32); K = np.where(s, -1, K).astype(np.int8)
    img = burin.engrave(M, T, F, K, *tables(R, own=(WALLM, RIBM, FLOORM, SKYM, WHITE, PUPIL, LINE, GLINT, LIP, STRIP)), pitch, .10, burin.LIN)
    # the cord: slack, from the ring on the belt to a ring that joins the two boots
    def top(i, p=(0., -.075, .425)):                                                                            # the front of a boot's rim, wherever its step has put it
        f = FEET[i]; py = -.17 if f[4] > 0 else .05; X, Y, Z = p; c, s_ = math.cos(f[4]), math.sin(f[4]); Y -= py; Y, Z = Y * c - Z * s_, Y * s_ + Z * c; Y += py
        c, s_ = math.cos(f[3]), math.sin(f[3]); return np.array([X * c - Y * s_ + f[0], X * s_ + Y * c + f[1], Z + f[2]])
    J = np.array([.66, -.20, .66])
    for p in (spline([(.150, -.09, .96), (.21, -.20, .82), (.36, -.27, .70), (.50, -.25, .72), J]), spline([J, (.66, -.16, .56), top(2)]), spline([J, (.79, -.21, .625), top(3)])):
        tube(img, Z, cam, p, .0068, 0, ss); tube(img, Z, cam, p, .0040, 10, ss)
    save(img, ss, 'crew_2.png', small); print('%.0f s' % (time.time() - t0))
if __name__ == '__main__': main('--small' in sys.argv)
