"""The warship's people go out, second draft: B4 the lamps, Y2 the fighters come, Y3 the search, Y6 the troop ships, Y8 the tug. The machines are ../common/navy.py; the soldiers' moving hands are lampmen.py; the tug in pieces and the light of a fire are wreck.py. Draft 1 of this file is in out/dock/wip/fleet/draft1/."""
import crimson, old; old.use('!shift/common', 'shift/host', 'shift/yard')
import math, numpy as np, cv2, burin, navy as E
from burin import Cam, light, clamp, cap, LIN
from numba import njit, prange
from clock import cue, SUN, LEN
from ease import sm, mix, two, keys
import lampmen as M, hkit
V = lambda *a: np.array(a, float)
def unit(v): v = np.array(v, float); return v / np.linalg.norm(v)
Level = E.Level
def stars(img, cam, dens=.22, planet=None):
    """the night of navy.draw, into a picture that is still empty"""
    h, w = img.shape[:2]; M_ = np.full((h, w), -1, np.int16); T_ = np.zeros((h, w), np.float32); F_ = np.zeros_like(T_); K_ = np.full((h, w), -1, np.int8); E.night(dens, planet=planet)(M_, T_, F_, K_, cam.row()); im = E.cut(M_, T_, F_, K_, np.full((h, w), 9.75 * w / 1920, np.float32), E.R, E.NR, .08, LIN); q = M_ >= 0; img[q] = im[q]
def seen(Z, x, y, d): h, w = Z.shape; i, j = int(x * w / 1920), int(y * w / 1920); return 0 <= i < w and 0 <= j < h and Z[j, i] > d
# ------------------------------------------------------------------ B4: the lamps
# the hall runs along (EX, EY); the fighters hang in it one behind the other, STEPL apart, their noses NOSE metres over the piers, pointing along (NX, NY): towards us and a little to the left. In a fighter's own place: a metres before the glass of its nose, b metres to our left of it
EX, EY, STEPL, NX, NY, NOSE, B4_N = -.3714, .9285, 24.8, -.2756, -.9613, 1.72, 6
HALL, PIER, STRIP, CLAWM, FRAME, LENS = 6, 7, 8, 10, 11, 12; POST_A, STAND_A, STAND_B = .42, .88, .46                                 # where the lamp goes in; where the man stands
@njit(fastmath=True)
def rep12(s): return s - 4. * math.floor(s / 4. + .5)
@njit(fastmath=True)
def b4_cell(x, y): s = x * EX + y * EY; k = clamp(math.floor(s / STEPL + .5), 0., B4_N - 1.); return x - k * STEPL * EX, y - k * STEPL * EY, s, x * EY - y * EX
B4_LC, B4_LS = math.cos(math.radians(-241.)), math.sin(math.radians(-241.)); B4_PX, B4_PY = NX * STAND_A + NY * STAND_B, NY * STAND_A - NX * STAND_B; B4_LX, B4_LY = B4_PX + .65 * B4_LS, B4_PY - .65 * B4_LC      # how he stands when he lets go; where he leaves the lamp
@njit(fastmath=True)
def b4_sd(x, y, z, P):
    lx, ly, s, r = b4_cell(x, y); q = s - 12. * math.floor(s / 12. + .5); d = min(11.5 - z, max(abs(q) - .45, 10.3 - z)); m = HALL                         # the ceiling and its beams
    if d == 11.5 - z and abs(r + 5.6) < .38: m = STRIP
    t = min(max(r + 13., -2.6 - z), max(24. - r, -2.6 - z)); t = min(t, min(max(abs(q) - .6, max(r + 11.4, -2.6 - z)), max(abs(q) - .6, max(22.4 - r, -2.6 - z))))                    # walls that end above the open floor; pillars
    t = min(t, max(max(abs(q) - .45, min(r + 13. + 11.5 - z - 6., 24. - r + 11.5 - z - 6.) * .7071), max(max(-13.2 - r, r - 24.2), -z)))                                                          # and braces: it is a nave
    if t < d: d = t; m = HALL
    t = max(abs(r + 8.8) - 1.1, abs(z + .13) - .13)
    a, b = lx * NX + ly * NY, lx * NY - ly * NX; t = min(t, max(max(abs(a - 1.22) - .54, abs(z + .13) - .13), max(-.30 - b, b - 9.6)))                      # the long walk, and a pier to every nose
    if t < d: d = t; m = PIER
    t = max(19. - r, -(z + 2.9), z + 2.1, r - 24.); t = min(t, max(abs(r - 19.4) - .55, abs(z + 2.35) - .55)); q = rep12(s) if r > 16. else 9.; t = min(t, max(abs(q) - .35, abs(r - 20.6) - 1.7, abs(z + 1.9) - .35))      # the hull beside the open floor: its frame, a hard edge that cuts the planet
    if t < d: d = t; m = FRAME
    bb = max(max(abs(a + 4.3) - 1.1, abs(b) - 5.8), max(.6 - z, z - 11.6))                                        # what holds it: a column with two pairs of claws
    if bb > .5: d = min(d, bb + .2)
    else:
        c, w = math.cos(P[17]), math.sin(P[17]); u, v = abs(b) - .30, z - 5.3; u, v = u * c + v * w, -u * w + v * c; e = abs(abs(a + 4.3) - .55)
        t = min(max(max(abs(a + 4.3) - .42, abs(b) - .42), 5.3 - z), max(max(abs(a + 4.3) - .95, abs(b) - .55), abs(z - 5.5) - .35)); t = min(t, min(cap(u, v, e, 0., 0., 0., 1.75, -1.65, 0., .20, .17), cap(u, v, e, 1.75, -1.65, 0., 1.15, -3.55, 0., .17, .10)))
        if t < d: d = t; m = CLAWM
    w = z - P[19]; bb = math.sqrt((a + .05) ** 2 + b * b + (w - NOSE) ** 2) - .7                                  # the dark post in the bowl, that waits for a lamp. It falls with the nose it belongs to
    if bb > .4: d = min(d, bb + .1)
    else:
        t = max(math.hypot(b, w - NOSE) - .045, max(a - POST_A + .11, -.5 - a)); t = min(t, max(math.hypot(b, w - NOSE) - .13, abs(a - POST_A + .14) - .03))
        if t < d: d = t; m = M.IRON
        if P[18] > .5:                                                                                            # and the lamp stays there, as he left it: a pupil in the eye
            u, v = lx - B4_LX, ly - B4_LY; t, mm = M.lamp(u * B4_LC + v * B4_LS, -u * B4_LS + v * B4_LC, w - NOSE, 1.5707963)
            if t < d: d = t; m = LENS if mm == M.GLASS else mm
    t, mm = M.body(*M.into(lx, ly, z, P), P)
    if t < d: d = t; m = mm
    return min(d, STEPL * .5 - abs(s - math.floor(s / STEPL + .5) * STEPL) + 1.2), m
@njit(fastmath=True)
def b4_ph(x, y, z, nx, ny, nz, m, P):
    lx, ly, s, r = b4_cell(x, y)
    if m == PIER: return (lx * NY - ly * NX) * 4.
    if m == HALL or m == STRIP: return s * 1.6 if abs(nz) > .6 else z * 2.4
    if m == CLAWM: return z * 6.
    if m == FRAME: return r * 5. if abs(nz) > .6 else z * 7.
    if m == LENS or (m == M.IRON and P[18] > .5): return (z - P[19]) * 130 + ((lx - B4_PX) * B4_LC + (ly - B4_PY) * B4_LS) * 20
    return M.lines(lx, ly, z, nx, ny, nz, m, P)
@njit(fastmath=True)
def b4_own(x, y, z, nx, ny, nz, m, P):
    if m == STRIP: return 1.
    lx, ly, s, r = b4_cell(x, y)
    if m == M.IRON and math.hypot(lx, ly) < .6: return 0.
    if m == LENS: return P[26]
    if m == HALL or m == PIER or m == CLAWM:                                                                    # the white slot in the ceiling, as a line of light without shadows
        u, v = -5.6 - r, 11.3 - z; D = math.hypot(u, v) + 1e-6; g = .95 * max(((nx * EY - ny * EX) * u + nz * v) / D, 0.) / (1 + (D / 8.5) ** 2); return g
    if m == FRAME: return .74 * max(nz, 0.) * clamp(1.35 - (r - 19.) * .30, .1, 1.) + .30 * max(-(nx * EY - ny * EX), 0.)
    return M.glow(lx, ly, z, nx, ny, nz, m, P) if m < 6 or m == M.SOCK else 0.
B4_R = {M.HELM: [0, 1, 8, 9, 10, 10], M.COAT: [0, 0, 1, 8, 9], M.GLOVE: [0, 0, 1, 8, 9], M.IRON: [0, 0, 1, 8], M.GLASS: [0, 1, 10, 10], M.BOOT: [0, 0, 1], M.SOCK: [0, 0, 0, 1], HALL: [0, 0, 1, 8], PIER: [0, 1, 8, 9, 10], STRIP: [0, 0], LENS: [0, 0, 1, 10, 10], CLAWM: [0, 1, 8, 9, 10], FRAME: [0, 0, 1, 8, 9]}
B4_NOSE = np.array([V(k * STEPL * EX, k * STEPL * EY, NOSE) for k in range(B4_N)]); B4_AX = E.along((NX, NY, 0)); SIDE = V(NY, -NX, 0); NN = V(NX, NY, 0)
def b4_cam(t): u = sm(-.4, 4.2, t); return Level((1.95 - .2 * u, mix(-13.9, -12.1, u), 5.1 - .25 * u), 90., 32, 0., .150)
def b4_man(q):
    """facing us, the lamp in his chest; he draws it out, turns to the machine with it, lifts it, sets it on the post, a quarter turn. Then his hands come back empty, and he turns half to us: there is a hole in him"""
    a, b, c, e = cue('lamp_out_of_chest'), cue('lamp_set'), cue('nose_lit'), cue('let_go'); out, face, go, back = sm(a - .04, a + .34, q), sm(a + .26, b - .06, q), sm(a + .42, b + .02, q), sm(c + .30, e - .1, q); p = NN * STAND_A + SIDE * STAND_B
    yaw = mix(mix(-186., -61., face), -140., back); arm = sm(c + .42, e - .1, q); go *= 1 - arm; r = (0., mix(mix(-.095, .10, out), .35, go) * (1 - arm) + .02 * arm, .05 * out * (1 - arm) + (NOSE - 1.295) * go - .10 * arm); Q = M.man((p[0], p[1], 0), yaw, r, 90 * sm(b + .10, c - .06, q), 1. if q < c + .28 else -1.); c_, s_ = Q[3], Q[4]; x, y = r[0], -.30 - r[1]
    return Q, V(p[0] + c_ * x - s_ * y, p[1] + s_ * x + c_ * y, 1.245 + r[2])
def b4_free(q):
    """once he has let go: his left hand leaves first, the right one opens and stays a little. The numbers lampmen.body wants for that, and how bright the lamp still is that he left"""
    s = q - cue('nose_lit') - .30; k = sm(0, .47, s); g = 1 - k; return [-(mix(.10, .35, g) * g + .02 * k), .05 * g + (NOSE - 1.295) * g - .10 * k, sm(0, .17, s), sm(.36, .70, s), sm(0, .14, s), sm(.16, .50, s), B4_GLASS(s)]
B4_GLASS = lambda s: 1 - sm(.10, .60, s)
def uncrumb(img, old, where, least=12):
    """the white edge leaves single pixels on the steps of a steep outline: pieces of it that are smaller than `least` are taken back"""
    m = ((np.abs(img - old).max(2) > 1e-6) & where).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8); k = st[:, 4] < least; k[0] = False; k = k[lab]; img[k] = old[k]
def B4(t, W, H):
    q = two(t); c, e = cue('nose_lit'), cue('let_go'); lit = sm(c - .04, c + .10, t); Q, lp = b4_man(q); cam = b4_cam(t); u = max(t - e - .06, 0.); drop = V(0, 0, -15. * u * u - 2. * u); held = q < c + .28
    P = np.concatenate([Q, [lit, math.radians(48.) * sm(e - .02, e + .10, t), 0. if held else 1., drop[2], *b4_free(q)]]); near = [n + drop for n in B4_NOSE]; lamps = [lp + n - V(0, 0, NOSE) for n in B4_NOSE[:3]] if held and lit < 1 else []
    L = [light(0, (-.42, -.40, .8), .36, 10)] + [light(1, p, 1.5 * (1 - lit), 10, .75, near=.24) for p in lamps]
    if lit > 0: L += [light(1, n + NN * .45, 2.4 * lit, 10, 4.5, NN, (74, 88), near=.5) for n in near[:4]]
    S = hkit.see(b4_sd, b4_ph, W, H, cam, P, L, far=170., own=b4_own); T = S.tone(None, .05); im = S.cut(B4_R, T).img; Z = S.Z.astype(np.float32); sky = np.zeros_like(im) + LIN[0]
    stars(sky, cam, .3, dict(at=E.limb(cam, 1330, 800, 60., -8.), radius=60., rim=.62, lit=E.toward(cam, 1450, 790), run=26., dawn=.26)); im[S.M < 0] = sky[S.M < 0]; Z[S.M < 0] = 1e9
    F = [E.sun((.10, -.16, 1.), .60, self_only=True), E.sun((.8, -.5, .1), .22, self_only=True)] + [E.lampl(p, (0, 0, -1), 1.6 * (1 - lit), .8, 180., 1., .15, only=E.RAY) for p in lamps]
    E.into(im, Z, cam, [E.fighter(n, B4_AX, lit, 0.) for n in near], F, amb=.05, casters=False); old_ = im.copy(); E.rim(im, Z, (1500, -900), 2.0, 1.2, .8, 160.); own = Z == S.Z
    s = Z.shape[1] / 1920; k = np.zeros_like(own); k[:, int(1310 * s):int(1370 * s)] = True; uncrumb(im, old_, own & ((k & (S.M == HALL)) | ((S.M == M.COAT) & (Z < 20))))      # the far pillar; her skirt
    if not held:                                                                                                  # her gloves have the white edge too, but only on the dark: on the white disc it would eat her fingers
        n = int(math.ceil(4.6 * s)); K_ = np.zeros((2 * n + 1, 2 * n + 1), np.uint8)
        for r in np.linspace(.5, n, 3 * n): K_[int(round(n - .89 * r)), int(round(n + .45 * r))] = 1
        g = S.M == M.GLOVE; white = cv2.dilate(((old_.min(2) > LIN[9].min()) & ~g & (S.M != M.COAT)).astype(np.uint8), K_); k = own & g & (white > 0); im[k] = old_[k]
    return burin.down(im, S.ss)
# ------------------------------------------------------------------ Y2: they drop out of the ship
I3 = np.eye(3); SHIPL = lambda *a: np.array(a, float)                                                            # the ship lies along x, its prow towards +x, its lamp at 0
def far(at, aim, power, reach, only=0): return E.lampl(at, V(*aim) - V(*at), power, reach, 180., 1., only=only)
Y2_STILL = LEN['Y2'] - 10 / 24                                                                                   # from here on nothing moves: her portrait
Y2_N, Y2_FALL, Y2_FLY = 21, .26, 1.54                                                                            # how many pairs; how long they only fall; how long until they are level with the lens
Y2_END = [46., -10., 620., 24.0, .613, .372, 3.]                                                                  # where the camera comes to rest: round, up, how far, the lens, where the lamp stands on the page, leaning
def y2_cam(t):
    a, e, d, mm, fx, fy, ro = Y2_END; o = sm(cue('comes_round') - .1, cue('comes_round') + 2.25, t); az, el = math.radians(mix(3., a - 2.4, o) + 2.4 * sm(4.6, Y2_STILL, t)), math.radians(mix(-26., e, o)); D = mix(1000. - 22. * t, d, o)
    return E.framed((0, 0, 0), -V(math.cos(az) * math.cos(el), -math.sin(az) * math.cos(el), math.sin(el)), D, mix(35, mm, o), mix(SUN[0], fx, o), mix(.285, fy, o), mix(0., ro, o))
def y2_go(k): return cue('rays_go') + k * (cue('rays_gone') - .75 - cue('rays_go')) / (Y2_N - 1)
Y2_EYE = y2_cam(cue('crosses_lens')).eye
Y2_LANE = [(4, 0), (46, -16), (27, 24), (64, 8), (34, -26), (52, 34), (22, 12), (60, -20), (38, 20)]              # how far to either side of the lens, and over it, each pair goes by
def y2_one(k, side, t):
    """fighter `side` (-1, 1) of pair k: where the glass of its nose is, its axes; None before it lets go. It falls, then comes along its own ray of the picture, a little slower the nearer it is"""
    u = t - y2_go(k)
    if u <= 0: return None
    a = V(-236. + 34. * ((k * 2) % 5), side * 12.5, -30. - 58. * min(u, .7) ** 1.35); ly, lz = Y2_LANE[k % 9]
    if k == 0: b = Y2_EYE + (V(0, .8, 5.0) if side < 0 else V(0, 74., -8.))                                     # one goes right over us
    elif k < 10: b = Y2_EYE + V(0, side * ly - Y2_EYE[1] * .4, lz)
    else: b = V(Y2_EYE[0], side * (30. + 26. * (k % 3)), -190. - 34. * (k % 3))
    L_ = np.linalg.norm(b - a); T0 = cue('crosses_lens') + .6 / 24 if k == 0 else y2_go(k) + Y2_FALL + Y2_FLY; f = lambda q: a + (b - a) * q
    def go(t): r = T0 - t; v = 430.; g = (L_ - v * Y2_FLY) / Y2_FLY ** 2; return (1 - (v * r + (g * r * r if r > 0 else 0.)) / L_) * sm(0., .42, t - y2_go(k) - Y2_FALL * .6)
    q = go(t); p = f(q); d = f(go(t + .02)) - f(q); R_ = E.along(d * (1 if q > .004 else 0) + V(60. * (1 - sm(0., .06, q)), 0, 0))
    return p, R_
def y2_light(o):
    return [far((-700, mix(-1500, -900, o), mix(1250, 1750, o)), (-300, 0, 0), mix(2.7, 3.2, o), 1500., E.SHIP), far((300, -1500, -500), (-300, 0, 0), mix(1.15, .55, o), 1300., E.SHIP), E.sun((.25, -.55, -.80), .16 * o, E.SHIP, self_only=True), far((-180, -330, -330), (-400, 0, -200), 1.1 * o, 330., E.SHIP),
            far((-900, 1500, -200), (-600, 0, -100), 1.2, 900., E.SHIP), E.sun((-.35, -.80, .55), .62, E.RAY, self_only=True), far((-90, -40, -150), (-160, 0, -40), 7., 62., E.RAY)]
def Y2(t, W, H):
    cam = y2_cam(t); things, eyes = [E.warship((0, 0, 0), I3)], []; o = sm(cue('comes_round') - .1, cue('comes_round') + 2.25, t)
    for k in range(Y2_N):
        for side in (-1, 1):
            q = y2_one(k, side, t)
            if q is not None and (q[0] - cam.eye) @ cam.f > -14.: close = np.linalg.norm(q[0] - cam.eye) < 70.; things.append(E.fighter(q[0], q[1], 0. if close else 1.)); eyes.append(q)
    L = y2_light(o)
    def after(img, Z, w, h, I):
        E.windows_lit(img, Z, cam, (0, 0, 0), I3); x, y, d = E.project(cam, (0, 0, 0)); k = 1 - .5 * o; E.rim(img, Z, (x, y), 2.2, 1.4, 3., 420.)
        if o > .02: q = Z.copy(); q[I != 0] = 1e9; E.rim(img, q, (900, 5000), 2.4 * o, .8, 40., 1e8, (8, 1)); E.rim(img, q, (x, y), 2.4 * o, 1., 40., 1e8, (10, 8))      # her lower edge, and the edges that look at her own lamp
        r = 31 * 1920 * cam.mm / 36 / d; spots = [(0., 0.)] + [(.45 * r * math.cos(a), .45 * r * math.sin(a)) for a in np.arange(4) * math.pi / 2] + [(.85 * r * math.cos(a), .85 * r * math.sin(a)) for a in np.arange(8) * math.pi / 4 + .39]
        if np.mean([bool(seen(Z, x + u, y + v, d - 60.)) for u, v in spots]) > .4: E.glare(img, x, y, r, 620 * k, 210 * k, 260 * k)
        for p, R_ in sorted(eyes, key=lambda q: -np.linalg.norm(q[0] - cam.eye)):
            at = p + R_[0] * .5; x, y, d = E.project(cam, at)
            if d > 1 and R_[0] @ (cam.eye - at) > 0 and seen(Z, x, y, d - 4.): r = min(max(1920 * cam.mm / 36 * 1.25 / d, 1.5), 19.); E.disc(img, x, y, r, 10)
    return E.draw(things, cam, L, W, H, amb=.06, casters=True, behind=E.night(.25), after=after)
# ------------------------------------------------------------------ Y3: the search, as one sees it from between the boxes
STEP, ROW3, Y3_HIGH, Y3_LEAN, Y3_ROLL, Y3_X, Y3_D = 18., 27., 13.5, .22, 16., -14.8, 63.; FAM = [E.POD, E.DRUM, E.TANKS, E.SLAB, E.PIPES]          # the boxes lie along x, one behind the other along y; how high an eye hangs over its box, how far it leans; where the first one's third box lies, seen from us
Y3_HUNT = [(0, 0), (1, 2), (3, 5), (-6, 16), (5, 21), (0, 40)]                                                  # which row, which box (the one they look at last): one near, two that step down behind it, the others far off. No two of them ever touch in the picture
Y3_CAM = Cam((0, 0, 11.), (0, 100., 11. + 100 * 160 / (1920 * 32 / 36)), 32); Y3_AZ = math.radians(8.)
Y3_AWAY = V(math.sin(Y3_AZ), math.cos(Y3_AZ), 0); Y3_NOSE = unit(V(0, 0, -1) + Y3_LEAN * Y3_AWAY)               # their bellies toward us
def rnd(*a): return float(E.h2(*a))
def y3_box(r, k): return V(Y3_X + ROW3 * r, Y3_D + STEP * k, 0.)
def yard3():
    o = []; look = {(r, k + n) for r, k in Y3_HUNT for n in (-1, 0, 1, 2)}
    for r in range(-13, 15):
        for k in range(-2, 44):
            p = y3_box(r, k); x, y, D = E.project(Y3_CAM, p)
            if (k > 20 and (r, k) not in look) or abs(x - 960) > 960 + 9 * 1707 / D: continue
            if r == 0 and k in (0, 1, 2): o.append(E.box_(E.SLAB, p, E.turn(5 * (k - 1), 0, Y3_ROLL), 3. + k)); continue                 # the three it looks into: their lids lean toward us
            o.append(E.box_(FAM[int(rnd(math.floor((k + 3 * r) / 5.), r * 2.7 + 1) * 4.999)], p, E.turn(4 * (rnd(k, r) - .5), 5 * (rnd(k, r + 3) - .5), 40 * r + 12 * (rnd(k, r + 7) - .5)), math.floor(rnd(k // 3, r) * 40)))
    return o
YARD = yard3(); NEAR = Y3_CAM.eye + V(10.4, 11.5, -5.0)
def y3_at(t, i=0):
    """how many boxes they have come (all together; they stand while they look), how far the light of number i is on: one after the other, the far ones first, the nearest last, two drawings apart. They put it out together; the third time it stays"""
    c = [cue(f'beam{k}') for k in (1, 2, 3)]; p = -1.; on = 0.; late = (3 - min(i, 3)) / 12 - .10
    for n, b in enumerate(c): a = c[n - 1] + .70 if n else -.1; p += sm(a, b - .12, t); on = max(on, sm(b + late - .03, b + late + .05, t) * (1 - sm(b + .66, b + .72, t) * (n < 2)))
    return p, on
def claws(img, Z, cam, eye, R_):
    """the edge of its two long claws and the horn on top of each, drawn as one line that dies away toward the point: they are too thin and too upright for `rim`, which makes dots of them"""
    k = img.shape[1] / 1920
    for s in (1, -1):
        P = np.array([E.project(cam, eye + V(*c) @ R_) for c in ((6.4, 11. * s, -2.5), (-16.2, 11. * s, -1.5), (-18.6, 11. * s, -3.2))]); D = P[0, 2]; P = P[:, :2] * k; x0, y0 = np.maximum(np.floor(P.min(0)).astype(int) - 4, 0); x1, y1 = np.minimum(np.ceil(P.max(0)).astype(int) + 5, img.shape[1::-1])
        if x1 <= x0 or y1 <= y0: continue
        m = np.zeros((y1 - y0, x1 - x0), np.uint8); cv2.polylines(m, [np.round((P - (x0, y0)) * 16).astype(np.int32)], False, 255, max(int(round(k)), 1), cv2.LINE_AA, 4); c = img[y0:y1, x0:x1]
        f = (m / 255. * (Z[y0:y1, x0:x1] > D - 6.) * (1 - .72 * np.clip((np.arange(y0, y1) - P[1, 1]) / (P[0, 1] - P[1, 1]), 0, 1))[:, None])[..., None]; c[:] = c * (1 - f) + LIN[10] * f
def Y3(t, W, H):
    p = y3_at(t)[0]; cam = Y3_CAM; o, L, B = [], [], []; R_ = E.along(Y3_NOSE, Y3_AWAY)
    for i, (r, k) in enumerate(Y3_HUNT):
        on = y3_at(t, i)[1]; at = y3_box(r, k + 2 - p); n = Y3_HIGH / -Y3_NOSE[2]; eye = at - Y3_NOSE * n; o.append(E.fighter(eye, R_, .02 + .98 * on)); B.append((eye, n - 2.5, on))
        if on > 0:
            L.append(E.bar_light(eye, Y3_NOSE, (0, 1, .3), 1.3 * on, 8.2 / n, 4.4 / n))
            if i < 4: g = at + V(-3., -11., 1.); L.append(E.lampl(g, unit(eye + V(0, 0, 9.) - g), 1.5 * on, 26., 60., 25., 3., only=E.RAY))          # what the lid throws back: now one sees belly and claws
    L += [E.sun((-.6, -.35, .75), .24, -1, self_only=True)]
    def after(img, Z, w, h, I):
        Zb, Zf, C = Z.copy(), np.full_like(Z, 1e9), []; f = cam.mm / 36
        for i, (eye, n, on) in enumerate(B):                                                                     # the white edge goes round body and wings; the claws have a line of their own
            j_, i_ = np.nonzero(I == i); d = cam.f * f + cam.r * ((i_ + .5 - w / 2) / w)[:, None] + cam.u * ((h / 2 - j_ - .5) / w)[:, None]; d /= np.linalg.norm(d, axis=1)[:, None]; c = np.abs((cam.eye + d * Z[j_, i_][:, None] - eye) @ R_[1]) > 10.5
            Zf[j_, i_] = Z[j_, i_]; Zb[j_[c], i_[c]] = Zf[j_[c], i_[c]] = .1; C.append((j_[c], i_[c], img[j_[c], i_[c]]))
        E.rim(img, Zb, (300, -900), 2.4, 1.4, 1.2, 170.); E.rim(img, Zf, (300, -900), 2.4, 1.4, 1.2, 1500.)
        for j_, i_, c in C: img[j_, i_] = c
        for eye, n, on in B: claws(img, Z, cam, eye, R_)
        for eye, n, on in B:
            if on > 0: E.fan(img, Z, cam, eye + Y3_NOSE * .5, Y3_NOSE, math.degrees(math.atan(3.9 / n)), 7, .42 * on, .4, n + 3., tail=.05, along=(1, 0, 0))
        for eye, n, on in B:
            x, y, D = E.project(cam, eye)
            if seen(Z, x, y, D - 2.): E.disc(img, x, y, max(1920 * cam.mm / 36 * (.42 + .72 * on) / D, 1.6), 10)
    return E.draw(o + YARD + [E.box_(E.POD, NEAR, E.turn(-14, 0, 8), 5., fade=.01)], cam, L, W, H, amb=.04, haze=-230., casters=True, behind=E.night(.4), after=after)
# ------------------------------------------------------------------ Y6: the coffins
Y6_STEP, Y6_WIDE, Y6_FAST, Y6_LOW = 86., 70., 75., -80.                                                          # from row to row, from column to column, metres a second, how far under the belly they march
@njit(parallel=True, fastmath=True, cache=True)
def _belly(M, T, F, Z, O, C, half, end, gone, wide, step):
    """the ship's belly over us, a ceiling at z = 0: a slot of white light along x = 0 and complete rows of hatches beside it. Worked out ray by ray. gone: for each row, how empty its hatches are (0..1). O: like Z, but the walls of the hatches where they really are, for what still hangs in there"""
    H, W = M.shape
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; l = math.sqrt(dx * dx + dy * dy + dz * dz); dx /= l; dy /= l; dz /= l
            if dz <= 1e-4: continue
            s = -C[2] / dz; x, y = C[0] + dx * s, C[1] + dy * s; ax = abs(x)
            if y > end or y < -200. or ax > half - max(y - end + 300., 0.) * .5: continue
            n = math.floor(y / step + .5); v = y - n * step; m = 0; tone = .30 * math.exp(-max(ax - 22., 0.) / 95.) + .10; f = x * .9; Z[j, i] = s; O[j, i] = s
            if ax < 22.:                                                                                         # the slot, ribs across it
                if abs(v) > step * .5 - 2.6: m = 0; tone = .06; f = y
                else: m = 1; tone = 1.
            else:
                c = math.floor(ax / wide + .5); u = ax - c * wide; e = max(abs(u) - 26.5, abs(v) - 38.)
                if c >= 1 and e < 0:
                    s2 = (9. - C[2]) / dz; x2, y2 = C[0] + dx * s2, C[1] + dy * s2; u2, v2 = abs(x2) - c * wide, y2 - n * step       # nine metres deep
                    k = gone[min(max(n, 0), gone.shape[0] - 1)]
                    if abs(u2) < 26.5 and abs(v2) < 38.: m = 0; tone = .05 + .05 * k; f = v2 * 1.6; Z[j, i] = s2; O[j, i] = s2
                    else: m = 0; tone = .10 + .22 * k; f = y * 1.2; O[j, i] = min(((c * wide * (1. if x > 0 else -1.)) + (26.5 if dx > 0 else -26.5) - C[0]) / (dx if abs(dx) > 1e-6 else 1e-6), (n * step + (38. if dy > 0 else -38.) - C[1]) / (dy if abs(dy) > 1e-6 else 1e-6))
                elif c >= 1 and e < 1.5: m = 0; tone = .86
                elif abs(u + 35.) < .5 or abs(u - 35.) < .5: tone = .02
                elif ax < 24.: tone = .97
            M[j, i] = m; T[j, i] = tone; F[j, i] = f
def belly(img, Z, cam, gone, half=212., end=1300.):
    h, w = Z.shape; M = np.full((h, w), -1, np.int16); T = np.zeros((h, w), np.float32); F = np.zeros((h, w), np.float32); D = np.full((h, w), 1e9, np.float32); O = D.copy(); _belly(M, T, F, D, O, cam.row(), half, end, np.asarray(gone, float), Y6_WIDE, Y6_STEP); M = np.where(M == 1, E.GLOWM, np.where(M == 0, E.HULL, -1)).astype(np.int16)
    im = E.cut(M, T, F, np.full((h, w), -1, np.int8), np.full((h, w), 6.5 * w / 1920, np.float32), E.R, E.NR, .08, LIN); q = M >= 0; img[q] = im[q]; Z[q] = D[q]; return D, O
@njit(parallel=True, fastmath=True, cache=True)
def _hull(img, Z, ib, zb, O, dark, C, wide, low, black):
    """what still hangs in the hull, laid into the picture: over the deck (z > 0) it gets light only as far as it falls in past the edge of its hatch, from a line of light `low` metres under the deck along x = 0. dark: where it stays black"""
    H, W = Z.shape
    for j in prange(H):
        for i in range(W):
            s = zb[j, i]; dark[j, i] = 0
            if s >= O[j, i]: continue
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; l = math.sqrt(dx * dx + dy * dy + dz * dz); z = C[2] + dz / l * s; ax = abs(C[0] + dx / l * s)
            if z > 0 and ax * low / (low + z) < math.floor(ax / wide + .5) * wide - 26.5: dark[j, i] = 1
            for c in range(3): img[j, i, c] = black[c] if dark[j, i] else ib[j, i, c]
            Z[j, i] = s
Y6_SINK, Y6_NEXT = 50., 1.75                                                                                      # metres a second; how long until the next one comes out of the same hatch
Y6_LOAD, Y6_OVER = .80, 24.                                                                                       # the next one is let down into its hatch before it falls: how long that takes, from how far above
def y6_go(n, w=0): return cue('lids_drop') + .07 * n + Y6_NEXT * w
def y6_at(c, n, w, t):
    """coffin w of the hatch in column c, row n: where it is, its axes. It lies flat, falls, puts its head down, and sinks past us, upright, the cross on its lid turned to us"""
    u = t - y6_go(n, w); g = max(u, 0.); g = g - .30 * (1 - math.exp(-g / .30)); up = Y6_OVER * min(max(-.05 - u, 0.) / Y6_LOAD, 1.) ** 2 if w else 0.; return V(c * Y6_WIDE, Y6_STEP * (n + 1), 3. + up - Y6_SINK * g), E.turn(-90., -90. * sm(.12, 1.15, u) * .999, 0.)
def y6_cam(t): e = V(2.5, 9. * t, -112.); return Cam(e, e + V(-2.5, 100., 100 * math.tan(math.radians(mix(17., 9., sm(.9, 3.9, t))))), 22, mix(-1.5, 0., sm(0, 4., t)))
Y6_LENS1 = 2.02                                                                                                 # from here on it goes as it always went
def y6_lens(t):
    """the one that comes over the lens with its head open: out of the slot, and down at us"""
    b = cue('slits') - .10; t0, t1 = .70, Y6_LENS1
    if t < t0: return None
    if t < t1:                                                                                                   # still over the white slot, standing on its head: it comes down through the light, then raises its face to us
        P1, R1, _ = y6_lens(t1); P2 = y6_lens(t1 + .02)[0]; V1 = (P2 - P1) / .02; P0, V0 = V(0, 283, 44), V(0, -35, -60); T = t1 - t0; s = (t - t0) / T; m = 1 - sm(0, 1, s); D1 = R1[0]; D0 = V(0, -math.cos(math.radians(62)), -math.sin(math.radians(62)))
        return P0 * (2 * s ** 3 - 3 * s ** 2 + 1) + V0 * T * (s ** 3 - 2 * s ** 2 + s) + P1 * (3 * s ** 2 - 2 * s ** 3) + V1 * T * (s ** 3 - s ** 2), E.along(unit(D1 * (1 - m) + D0 * m)), .021
    T_, Q_ = (b - 2.05, b - .98, b - .32, b, b + .30), (0., .56, .84, 1., 1.30); q = sum(float(np.interp(t + d, T_, Q_)) for d in np.linspace(-.12, .12, 7)) / 7       # slower while one looks into the hold
    if q <= 0 or q > 1.28: return None
    e = y6_cam(b).eye; A, B = V(0, 236, 2.), e + V(1., 6., 15.); f = lambda q: A + (B - A) * V(q, q ** 1.35, q ** .85) if q > 0 else A; d = f(q + .01) - f(max(q - .01, 0.)); k = sm(0, .34, q); return f(q), E.along(V(0, -1, 0) * (1 - k) + unit(d) * k), max(sm(.25, .55, q), .021)                             # .021: shut, but already the door that will open (below .02 it is another, a black one)
def Y6(t, W, H):
    cam = y6_cam(t); img = np.zeros((2 * H, 2 * W, 3), np.float32) + LIN[0]; Z = np.full((2 * H, 2 * W), 1e9, np.float32); stars(img, cam); D, O = belly(img, Z, cam, [0.] + [sm(.15, .8, t - y6_go(n)) for n in range(16)]); o = []; hang = []; ey = cam.eye[1]; red = sm(cue('slits'), cue('slits') + .25, t)
    for w in range(3):
        for n in range(13):
            for c in (-2, -1, 1, 2):
                u = t - y6_go(n, w)
                if w and u < -.05 - Y6_LOAD: continue
                p, R_ = y6_at(c, n, w, t)
                if p[1] > ey - 40. and p[2] > -112. - 45. - .55 * (p[1] - ey): (hang if w and u < 1.3 else o).append(E.trooper(p, R_, up=-1))
    q = y6_lens(t); out_ = sm(Y6_LENS1 - .55, Y6_LENS1, t)                                                       # out_: how far the one in the middle has come out of the glare, in which it is black
    if q is not None: q = E.trooper(*q, men=float(q[2] > .69), up=-1)                                            # one sees the lamps in it when the door has sunk below them, not through it
    if q is not None and out_ >= 1.: o.append(q)
    for n in range(11):                                                                                          # the swords come down between them, and stay
        a = cue('domes_pass') - .1 + .07 * n; k = sm(a, a + 1.25, t)
        if k > 0:
            for c in (-.5, .5): p = V(c * Y6_WIDE, Y6_STEP * (n + 1.5), mix(40., -103., k)); d = cam.eye - p; o.append(E.escort(p, E.turn(-90. + (math.degrees(math.atan2(d[1], d[0])) + 90.) * sm(cue('slits') - .75, cue('slits') - .05, t)), red))       # and turn their faces to us before the cross opens
    L = [E.lampl((0, ey + y, -14.), (0, 0, -1), 1.5, 62., 180., 1.) for y in (30., 170., 340., 560.)]
    E.into(img, Z, cam, o, L, amb=.05, casters=False)
    if q is not None and out_ < 1.: E.into(img, Z, cam, [q], [E.lampl((0, ey + y, -14.), (0, 0, -1), 1.5 * out_, 62., 180., 1.) for y in (30., 170., 340., 560.)], amb=.05 * out_, casters=False)
    dark = np.zeros(Z.shape, np.uint8)
    if hang: O = np.where(Z < D, Z, O).astype(np.float32); ib, zb = np.zeros_like(img) + LIN[0], O.copy(); E.into(ib, zb, cam, hang, L, amb=.05, casters=False); _hull(img, Z, ib, zb, O, dark, cam.row(), Y6_WIDE, 9., LIN[0])
    E.rim(img, Z, (960, -900), 2.2, 1.4, 6., 700.); img[dark > 0] = LIN[0]; return burin.down(img, 2)
# ------------------------------------------------------------------ Y8: the tug
import ykit as Y, tugx as T, wreck as K, boom as X, whiteline as WL
fr = lambda name: round(cue(name) * 24)                                                                          # the drawing a cue falls on
def bez(a, b, c, s): return a * (1 - s) ** 2 + b * 2 * s * (1 - s) + c * s * s, unit((b - a) * (1 - s) + (c - b) * s)
Y8_P = V(-52, 116, -6), V(3, 116, -4), V(15, 80, 2)                                                              # out of the gap, and round towards us
Y8_T0 = fr('tug_bursts') / 24; Y8_BODY = Y8_T0 + 4 / 24                                                          # two drawings of pinch, two of the break, then the fire
Y8_ROWS = [(-30., 0.), (33., 0.), (-62., 4.), (66., 4.), (-47., -36.), (-15., -34.), (17., -34.), (50., -36.)]
Y8_FAM = [E.POD, E.DRUM, E.TANKS, E.SLAB, E.PIPES]; Y8_DOWN = E.along((0, 0, -1), (0, -1, 0))
Y8_SEARCH = [V(x, y, 40.) for y in (236., 326.) for x in (-94., -62., -30., 34., 66., 98.)]                  # the fighters over the rows behind, nose down, in step
def y8_yard():
    o = []
    for r, (x, z) in enumerate(Y8_ROWS):
        for k in range(1, 22):
            y = 8. + 18. * k
            if r == 0 and k == 6: continue                                                                      # where it breaks out
            h = lambda n: float(E.h2(k, r * 7. + n)); o.append(E.box_(Y8_FAM[int(float(E.h2(math.floor((k + 2 * r) / 4.), r * 2.7 + 1)) * 4.999)], (x, y, z), E.turn(90 + 3 * (h(1) - .5), 4 * (h(3) - .5), 40 * r + 10 * (h(5) - .5)), math.floor(h(8) * 40)))
    return o
Y8_YARD = y8_yard()
Y8_OUT = round(LEN['Y8'] * 24) - 3                                                                             # the lamp's last drawing: three before the cut
def y8_tug(t):
    a, b = cue('runs'), Y8_T0; f = lambda u: u - .42 * (1 - math.exp(-u / .42)); s = f(max(min(t, b) - a, 0.)) / f(b - a); p, d = bez(*Y8_P, s); lean = 34. * sm(.10, .45, s) * (1 - sm(.62, .95, s)); R_ = E.along(d); c, q = math.cos(math.radians(lean)), math.sin(math.radians(lean)); return p, np.array([R_[0], R_[1] * c + R_[2] * q, R_[2] * c - R_[1] * q])
Y8_C, Y8_R = y8_tug(Y8_T0)
Y8_S = V(-19, 134, 12)                                                                                          # where the sword stands
def y8_sword(t):
    a = math.degrees(math.atan2(Y8_C[1] - Y8_S[1], Y8_C[0] - Y8_S[0])) + 360.; yaw = mix(182., a, sm(cue('turns_to_it') - .05, cue('turns_to_it') + .62, t)) + 96. * sm(Y8_T0 + .15, Y8_T0 + 2.3, t); return E.turn(yaw, 0, 0), sm(cue('turns_to_it') + .24, cue('turns_to_it') + .42, t) * (1 - sm(Y8_T0 + .5, Y8_T0 + .9, t))
Y8_AIM = unit(Y8_C - Y8_S)
Y8_FIRE = [X.Boom(31, 0., Y8_C, 12.5, n=54, aim=Y8_AIM + V(0, 0, .3), cone=100.), X.Jet(33, 0., Y8_C, Y8_AIM + V(.35, .2, .1), 25., 5.2, n=40, dur=.35, slow=1.2), X.Jet(34, .02, Y8_C, V(-.75, .1, .55), 21., 4.2, n=34, dur=.3, slow=1.2), X.Jet(35, .03, Y8_C, V(.25, .1, 1.), 17., 3.6, n=30, dur=.3, slow=1.2)]
Y8_CH = X.Chunks(32, 46, Y8_BODY, Y8_C, (5., 34.), (.35, 3.2), aim=Y8_AIM + V(0, 0, .2), cone=140., spread=3.)
def y8_cam(t): u = sm(.6, 3.2, t); return Cam((-2. + 2.5 * u, 16, 9), mix(V(-15, 150, 15), V(8, 150, 13), u), 33, mix(-2., 1.5, u))
def star(img, Z, x, y, d, r, seed, reg, n=11, along=0., long=1.7):
    """a ragged star, hard, longer one way than the other (`along`, radians): sizes in pixels of a 1920 page; what is nearer than d hides it"""
    g = np.random.default_rng(seed); h, w = Z.shape; s = w / 1920; a = (np.arange(n) + .8 * (g.random(n) - .5)) / n * 2 * math.pi; q = []; c_, s_ = math.cos(along), math.sin(along); f = lambda u, v: (x + u * long * c_ - v * s_, y + u * long * s_ + v * c_)
    for k in range(n): b = (a[k] + (a[(k + 1) % n] + (2 * math.pi if k == n - 1 else 0))) / 2; R_ = r * (.45 + .75 * g.random()); r2 = r * (.24 + .10 * g.random()); q += [f(R_ * math.cos(a[k]), R_ * math.sin(a[k])), f(r2 * math.cos(b), r2 * math.sin(b))]
    m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [np.int32(np.round(np.array(q) * s * 16))], 255, cv2.LINE_AA, 4); m = (m / 255. * (Z > d))[..., None].astype(np.float32); img[:] = img * (1 - m) + LIN[reg] * m
def y8_glitter(n=420, seed=5):
    g = np.random.default_rng(seed); d = g.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); d = d + .5 * Y8_AIM; return d * (3. + 21. * g.random((n, 1)) ** 1.4), g.random(n)
Y8_G, Y8_GR = y8_glitter()
BLACKR = np.zeros_like(Y.R)
def spun(R_, ax, deg):
    """axes turned about a line of the world"""
    a = unit(ax); c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg)); Q = np.array([[c + a[0] ** 2 * (1 - c), a[0] * a[1] * (1 - c) - a[2] * s, a[0] * a[2] * (1 - c) + a[1] * s], [a[1] * a[0] * (1 - c) + a[2] * s, c + a[1] ** 2 * (1 - c), a[1] * a[2] * (1 - c) - a[0] * s], [a[2] * a[0] * (1 - c) - a[1] * s, a[2] * a[1] * (1 - c) + a[0] * s, c + a[2] ** 2 * (1 - c)]]); return np.asarray(R_) @ Q.T
def behind(img, Z, x, y, r, d, draw):
    """draw() paints round the place (x, y) of a 1920 page, r pixels far at the most; what is nearer than d stays as it was"""
    h, w = Z.shape; s = w / 1920; j0, j1, i0, i1 = max(int((y - r) * s) - 2, 0), min(int((y + r) * s) + 3, h), max(int((x - r) * s) - 2, 0), min(int((x + r) * s) + 3, w)
    if j1 <= j0 or i1 <= i0: return
    old = img[j0:j1, i0:i1].copy(); draw(); m = Z[j0:j1, i0:i1] < d; img[j0:j1, i0:i1][m] = old[m]
def Y8(t, W, H):
    j = round(t * 24); b = fr('tug_bursts'); cam = y8_cam(t); img = np.zeros((2 * H, 2 * W, 3), np.float32) + LIN[0]; Z = np.full((2 * H, 2 * W), 1e9, np.float32); u = max(t - Y8_BODY, 0.); stars(img, cam)
    p, R_ = y8_tug(t); pinch = b <= j < b + 2; brk = b + 2 <= j < b + 4; body = j >= b + 4; A = T.state(arm=0., load=0., hood=0., lit=1., yaw=0., pitch=-.06); lamp = T.lamp_at(p, R_)
    RS, slit = y8_sword(t); hunt = [E.fighter(q, Y8_DOWN) for q in Y8_SEARCH]; things = Y8_YARD + hunt
    L = [E.sun((-.40, .30, .86), .80, -1, self_only=True), E.sun((-.7, -.2, .6), .7, E.RAY, self_only=True)] + [E.bar_light(q, (0, 0, -1), (0, 1, 0), 1.2, .11, .22) for q in Y8_SEARCH]
    if not body and not brk: fire = [E.lampl(lamp, R_[0], 3.4, 7.5, 13., 11., 1.5, only=-1), E.lampl(lamp, (0, 0, -1), .55, 6., 180., 1., 1.5, only=-1)]
    elif brk: fire = [E.lampl(Y8_C, (0, 0, -1), 2.6, 34., 180., 1., 9.)]
    else: k = max(1 - u / (11 / 24), 0.); fire = [E.lampl(Y8_C, (0, 0, -1), 3.4 * k, 38., 180., 1., 9.)] if k > 0 else []
    K.fleet(img, Z, cam, things, L, fire, amb=.05, dark=.45 if pinch else 0.); sx, sy, sd = E.project(cam, Y8_S)
    K.edged(img, Z, cam, [E.escort(Y8_S, RS, slit)], [E.lampl(Y8_S + V(-44, -34, 46), (.6, .4, -.7), 3.4, 34., 180., 1.)], (sx - 900, sy - 700), fire, wide=3.6, amb=.05)
    if slit > .02: fx, fy, _ = E.project(cam, Y8_S + RS[0] * 8.); f_ = max(float(RS[0] @ unit(cam.eye - Y8_S)), 0.) ** 3 * slit; E.glare(img, fx, fy, 5., 52 * f_, 60 * f_, 118 * f_, rings=0, n=1, reg=13)
    for q in Y8_SEARCH:
        E.fan(img, Z, cam, q + V(0, 0, -.4), (0, 0, -1), 13., 7, .34 * (.5 if pinch else 1.), .4, 38., tail=.05, along=(0, 1, 0)); x, y, d = E.project(cam, q + V(0, 0, -.5))
        if seen(Z, x, y, d - 2.): E.disc(img, x, y, 1920 * cam.mm / 36 * 1.2 / d, 10)
    sunny = [Y.sun((-.75, -.25, .62), 1.0, 10), Y.sun((.6, -.7, .2), .22, 10)]; x, y, d = E.project(cam, p)
    if not brk and not body:
        Z0 = Z.copy(); K.tug(img, Z, cam, [K.part(K.WHOLE, p, R_, A)], sunny + [Y.glow_at(lamp, .8, 4., 15)], amb=.10); lx, ly, ld = E.project(cam, lamp); face = max(float(R_[0] @ unit(cam.eye - lamp)), 0.)
        def shine(): E.disc(img, lx, ly, 7 + 9 * face, 15); [E.ring(img, lx, ly, (17 + 12 * face) * n, 1.4, 14) for n in (1.1, 1.7)]
        behind(img, Z0, lx, ly, 54., ld - 2., shine)                                                             # the boxes it runs behind cut its lamp and its rings, bit by bit
    img = WL.line(img, Z, cam, Y8_S + RS[0] * 7., p, t, fr('white_line') / 24, n=3, wide=6., on=90.); lean = math.atan2(y - sy, x - sx)
    if pinch:                                                                                                    # short ruled lines run into one point
        g = np.random.default_rng(9)
        for k in range(26): a = (k + .5 * g.random()) / 26 * 2 * math.pi; r0 = (210 + 140 * g.random()) * (1 if j == b else .62); r1 = r0 - 80 - 40 * g.random(); E.poly(img, [(x + r0 * math.cos(a) - 1.5 * math.sin(a), y + r0 * math.sin(a) + 1.5 * math.cos(a)), (x + r1 * math.cos(a), y + r1 * math.sin(a)), (x + r0 * math.cos(a) + 1.5 * math.sin(a), y + r0 * math.sin(a) - 1.5 * math.cos(a))], 10)
        E.disc(img, x, y, 17 if j == b else 10, 10)
    if brk or body:
        v = max(j - b - 2, 0) / 24; o = []
        if brk: star(img, Z, x, y, d + 9., 360 if j == b + 2 else 445, 3 + j, 10, along=lean)
        for kind, vel, ax, w_ in ((K.HEAD, V(6., -5., 4.), (.3, 1, .2), 34.), (K.TAIL, V(-9., 3., -4.), (.2, -.5, 1), -27.)): o.append(K.part(kind, Y8_C + vel * (v + .06), spun(Y8_R, ax, w_ * v), A, 1. if u < 1.0 else 0.))
        if body: lit = 1. if j < Y8_OUT else 0.; lp = T.lamp_at(Y8_C, Y8_R) + V(-6.9, -7.8, 4.0) * v; LR = spun(Y8_R, (.12, .25, 1), 205. * v); o += [K.part(K.DOOR, Y8_C + V(5., -30., 3.) * v + V(*K.DOOR_AT) @ Y8_R, spun(Y8_R, (.4, .2, 1), 190. * v), A), K.part(K.DRUM, lp, LR, T.state(arm=0., load=0., lit=lit, pitch=0.))]
        K.tug(img, Z, cam, o, sunny + ([Y.glow_at(Y8_C, 3.2 * max(1 - u / .55, 0.), 26., 14)] if body else []), amb=0. if brk else .08, ramps=BLACKR if brk else None)
        if body:
            Y8_CH.draw(img, Z, cam, t, fire=None, sun=((-.55, .30, .72), .7)); tw = .34 * (1 - math.exp(-(u + 1 / 24) / .055)) + .56 * u + .8 * max(u - 1.1, 0.) ** 1.2
            for f in Y8_FIRE: f.draw(img, Z, cam, tw)
            for k in range(len(Y8_G)):
                X_, Y_, D_ = E.project(cam, Y8_C + Y8_G[k] * (u + .05))
                if D_ > 1 and seen(Z, X_, Y_, D_): E.disc(img, X_, Y_, .7 + 1.1 * Y8_GR[k], 15 if u < .25 else (14 if Y8_GR[k] < .5 - .5 * u else 9))
            lx, ly, ld = E.project(cam, lp)
            if lit:                                                                                              # it turns, and its little beam with it; it is the last light to go
                f_ = max(float(LR[0] @ unit(cam.eye - lp)), 0.); E.fan(img, Z, cam, lp, LR[0], 10., 4, .5, .5, 8.5, reg=15, tail=.8); E.disc(img, lx, ly, 6 + 11 * f_, 15); [E.ring(img, lx, ly, (15 + 14 * f_) * n, 1.4, 14) for n in (1.1, 1.7)]
    return burin.down(img, 2)
