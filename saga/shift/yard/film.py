"""The yard: Y1 the lamp goes in, Y3 the rounds, Y4 the taking, Y5 the hole."""
import sys, pathlib; sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1] / 'common')]
from yfar import *
from tools import sm as ease, mix, two, keys
from clock import cue, lung, LEN, GREET
V = lambda *a: np.array(a, float)
def rng(*a): return float(h2(*a))
# ------------------------------------------------------------------ Y1: the lamp goes in
FAM = [POD, DRUM, TANKS, SLAB, PIPES]
def framed(p, d, dist, mm, fx, fy, roll=0.):
    """a camera `dist` from p, looking along d, that has p at (fx, fy) of the page (from the left, from the top)"""
    d = np.array(d, float); d /= np.linalg.norm(d); eye = np.array(p, float) - d * dist; look = np.array(p, float)
    for _ in range(12): c = Cam(eye, look, mm, roll); x, y, z = project(c, p, 1920, 1080); f = 1920 * mm / 36; look = look + (c.r * (x - fx * 1920) - c.u * (y - fy * 1080)) * z / f; look = eye + (look - eye) / np.linalg.norm(look - eye) * dist
    return Cam(eye, look, mm, roll)
Y1_R = turn(-22, 2, -4); Y1_AT = V(0, 0, 0); Y1_D = V(-.42, .88, 0) / math.hypot(.42, .88); Y1_YAW, Y1_PITCH = -.21, -.10
_r, _f = Y1_R @ V(Y1_D[1], -Y1_D[0], 0), Y1_R @ Y1_D; Y1_IN = T.inside(Y1_YAW, Y1_PITCH); _s = V(*T.LAMP) + _r * -1.0 + _f * -.16; Y1_S = V(_s[0], _s[1], T.ROOF); Y1_F = math.degrees(math.atan2(-(Y1_IN[0] - Y1_S[0]), Y1_IN[1] - Y1_S[1]))
Y1_CLOSE = framed(V(*T.LAMP) @ Y1_R, Y1_D + V(0, 0, .02), 9.4, 42, .535, .53); Y1_PL = edge(toward(Y1_CLOSE, 460, 4500), 60., toward(Y1_CLOSE, 420, 560), 1.5, 24.); Y1_SUN = toward(Y1_CLOSE, 100, 560)
def y1_figure(q):
    """they stand with the lamp at their side; lift it and look at it; one step; bend, and put it in at the back of the drum; straighten. Everything here is in the tug's axes, then theirs"""
    L_in = cue('lamp_in'); a = math.radians(Y1_F); X, Y_ = V(math.cos(a), math.sin(a), 0), V(-math.sin(a), math.cos(a), 0); s1, s2 = 2.75, 3.75; k1, k2 = ease(s1, s1 + .5, q), ease(s1 + .5, s2, q); w = .5 * ease(s1, s1 + .6, q) + .5 * ease(s1 + .4, s2, q); STEP = -.52
    at = Y1_S + Y_ * STEP * (1 - w); own = lambda p: V((p - at) @ X, (p - at) @ Y_, (p - at)[2]); side = T.lamp_axes(Y1_YAW, Y1_PITCH)[2]; up = V(0, 0, .235)
    ho, be = own(Y1_IN + up), own(Y1_IN - side * .60 + up + V(0, 0, .06)); rest, look_ = (.29, .10, .82), (.17, .40, 1.27)
    hr = keys(q, (1.0, rest), (2.0, look_), (2.9, look_), (3.9, tuple(be)), (4.2, tuple(be)), (L_in - .15, tuple(ho)), (L_in + .35, tuple(ho)), (L_in + .9, tuple(be)), (L_in + 1.7, rest))
    b = ease(3.3, 4.0, q) * (1 - ease(L_in + .4, L_in + 1.5, q)); lean = 2 + 14 * b + 20 * ease(4., L_in - .15, q) * (1 - ease(L_in + .35, L_in + 1.2, q)); look = keys(q, (.7, (-48., 3.)), (1.5, (-26., -20.)), (2.8, (-24., -18.)), (3.5, (-6., -18.)), (L_in + .5, (-4., -20.)), (L_in + 1.5, (-30., 4.)))
    fr, fl = .12 + STEP * (k1 - w), -.12 + STEP * (k2 - w)                                                                                       # each foot stays where it is on the roof until it is its turn
    return props.stance(at=at, yaw=Y1_F, footr=(.12, fr), footl=(-.10, fl), rise_r=.07 * math.sin(math.pi * k1), rise_l=.07 * math.sin(math.pi * k2), hips=.015 + .0032 * lean + .02 * math.sin(math.pi * w), sway=.035 * (1 - w), lean=lean, look=look, hr=hr, hl=(-.25, .05 + .15 * b, .82), lamp=1 if q < L_in - .15 else 0, breath=lung('Y1', q), cloth=(-.03, -.05))
def y1_cam(u): return framed(V(*T.LAMP) @ Y1_R, Y1_D + V(0, 0, mix(.02, .10, u)), 9.4 * (33 / 9.4) ** u, 42, mix(.535, .46, u), mix(.53, .36, u), mix(0., -3., u))
def y1_rows():
    """four rows that begin somewhere behind the tug and run together at the right: laid out on the page of the last frame"""
    c = y1_cam(1.); go = toward(c, 2080, 520); o = []; side = math.degrees(math.atan2(c.r[1], c.r[0]))
    for r, (px, py, d, n, pi, back) in enumerate(((1090, 70, 170, 40, 50, 1), (1560, 330, 190, 36, 46, 0), (1330, 960, 150, 40, 46, 2), (700, 150, 420, 40, 56, 2))):
        p0 = c.eye + toward(c, px, py) * d
        for k in range(-back, n):
            if rng(k, r + 21.) < .08: continue
            b = math.floor((k + 3 * r + 60) / 8); s = k * pi; o.append(thing(FAM[int(rng(b, r * 2.7 + 1) * 4.999)], p0 + go * s, turn(side + 16 + 6 * r + 8 * (rng(k, r) - .5), 7 * r - 8 + 8 * (rng(k, r + 3) - .5), 37 * r + 25 * b), (math.floor(b * 7 + r * 13),)))
    return o
Y1_ROWS = y1_rows()
def Y1(t, W, H):
    q = two(t); L_in = cue('lamp_in'); inn = q >= L_in - .15; A = T.state(arm=1.1, yaw=Y1_YAW, pitch=Y1_PITCH, hood=.30, lit=ease(L_in - .05, L_in + .33, t), left=0., right=0., crew=0., load=0.); P = y1_figure(q)
    hand = Y1_AT + (V(*P[47:50]) @ np.array([[math.cos(P[3]), math.sin(P[3]), 0], [-math.sin(P[3]), math.cos(P[3]), 0], [0, 0, 1]]) + P[:3]) @ Y1_R if not inn else Y1_AT + Y1_IN @ Y1_R; lp = T.lamp_at(Y1_AT, Y1_R)
    u = ease(5.45, 7.75, t); cam = y1_cam(u); things = [tug(Y1_AT, Y1_R, A), figure(Y1_AT, Y1_R, P)] + Y1_ROWS
    ax = T.lamp_axes(Y1_YAW, Y1_PITCH)[0] @ Y1_R; g = A[T.LIT]; L = [sun((.45, -.5, .75), .34, -1), sun((.2, -.9, .3), .30, -1, MINI), sun((-.85, -.12, .30), .95, 14, -1), glow_at(hand, 1.7, 1.8, 15, .2 if not inn else .12)]
    if g > 0: L += [lamp_of(Y1_AT, Y1_R, A, 2.2, 14, 40, 30), glow_at(lp + ax * 1.2 - V(0, 0, .3), 1.5 * g, mix(5., 10.5, u), 15, .1)]
    if g > 0: near = Y1_AT + V(5., -7.6, -1.4) @ Y1_R - lp; L.append(lampl(lp, near, 1.5 * g, 15, 13, 10, near=7.))                # some of it is let through the cab, on to the near arm
    sunp = project(cam, cam.eye + Y1_SUN, 1920, 1080); px = 9.4 / float(np.linalg.norm(lp - cam.eye))
    def after(img, Z, w, h, I):
        rim(img, Z, sunp, 1.5, 0., 6.); rim(img, Z, sunp, 3.2, 2.0, 1.2, 60.); hx, hy, _ = project(cam, hand if g < .5 else lp, 1920, 1080); rim(img, Z, (hx, hy), 3.4 * (px ** .5), .1, .5, 60., (15, 15), I, 1)
        if not inn: lamp(img, Z, cam, hand, 19, 3, 9., 2.0, hide=.3, disc=False)
        if u > .5: lamp(img, Z, cam, lp + .45 * ax, 132 * px, int(1 + 1.99 * (u - .5) / .5), 6., 1.9, disc=False, hide=2.)
    return draw(things, cam, L, W, H, 2, amb=.08, haze=700., casters=False, behind=sky(Y1_PL, .8), after=after)
# ------------------------------------------------------------------ Y3: the rounds. After loop.py, going the other way; and one of the things the light finds is a person
P3 = 56.; FIRST = 23.
ROWS = [(-17., -9., .00, POD, 3., (100, 6, 10), 25.), (-22., 15.5, .25, DRUM, 1., (76, -8, 0), 40.), (-25., -12.5, .50, SLAB, 14., (106, 8, 118), 24.), (-15., 9., .75, TANKS, 9., (84, 8, 25), -30.)]
REST = [(-62., 38., .1, POD, 1., (90, 8, 0), 30.), (-90., 20., .85, TANKS, 2., (85, 0, 9), 30.), (-66., -40., .65, DRUM, 6., (94, 4, 0), 30.), (20., -14., .45, PIPES, 7., (96, -6, 40), 30.), (-125., 44., .2, DRUM, 4., (92, 0, 0), 30.)]
def where(row, k, p):
    x, z, a, fam, seed, lie, twist = row; s = k - p + a; return V(x, s * P3 + FIRST, z), turn(lie[0], lie[1], lie[2] + twist * s)
Y3_CAM = Cam((38, 33, 7), (-4, 8.5, 1.6), 30, roll=6)                                                                     # the tug and we go on at 5.6 m a second; what floats comes back past us
def y3_page(px, py, depth): c = Y3_CAM; return c.eye + (c.f + c.r * (px - 960) / 1600 + c.u * (540 - py) / 1600) * depth
def y3_place(t):
    """where that somebody stands: between their boots, their axes; and the container under them, its middle and axes. It drifts by, much nearer than the rows; as the tug climbs away it sinks out of the picture"""
    c = Y3_CAM; at = y3_page(1500 - 90 * (t - 4.8) + 330 * max(0., 3.4 - t) ** 2, 905 + 82 * max(0., t - 5.95) ** 2, 9.4); v = at - c.eye; v /= np.linalg.norm(v); a = math.radians(5.); U = c.u * math.cos(a) + c.r * math.sin(a); r = np.cross(v, U); r /= np.linalg.norm(r); U = np.cross(r, v); T1, A1, F1 = math.radians(10.), math.radians(20.), math.radians(62.)
    Z = U * math.cos(T1) - v * math.sin(T1); X = -r * math.cos(A1) + v * math.sin(A1); X -= Z * (X @ Z); X /= np.linalg.norm(X); Y_ = np.cross(Z, X); F = X * math.cos(F1) + Y_ * math.sin(F1); return at, np.array([np.cross(F, Z), F, Z]), at - X * 3.15 - Y_ * 3.4 - Z * .95, np.array([X, Y_, Z]), (r, U, v)
def y3_stand(q):
    """what they do. At work, the lamp hanging from their right hand; the light lands; they look up at it, lift the lamp to the height of their head and say the yard's hello; they stay like that; nothing; the arm comes down. -> how they stand, how far their lamp is open"""
    lit, h, end = cue('worker_lit'), two(cue('worker_hello')), cue('worker_hello') + GREET[2][1]                    # h: the drawing nearest the cue, or the first short word is a drawing shorter than the second
    up = ease(lit + .12, h - .04, q) * (1 - ease(end + .40, end + 1.45, q)); word = max(ease(a - .10, a + .06, q - h) * (1 - ease(b - .02, b + .20, q - h)) for a, b in GREET)
    o = 1 - ease(h - .22, h - .06, q) if q < h - .04 else M_says(q - h) if q < end + .2 else ease(end + .20, end + .36, q); see = ease(lit - .02, lit + .22, q); sad = ease(end + .55, end + 1.3, q)
    P = dict(footr=(.15, .15), footl=(-.13, -.12), hips=.02, sway=.03 * up, lean=3 + 2 * up, twist=-8 * up, look=(mix(-6, 34, see), mix(-22, 4 + 4 * word, see) - 16 * sad), hl=(-.29, .02, .82), hr=(mix(.31, .52, up), mix(.12, .36, up), mix(.80, 1.83, up) + .03 * word * up), er=(mix(.5, .5, up), mix(-1., -.5, up), mix(0., -.8, up)), lamp=1, hood=1 - o, breath=.4 + .3 * math.sin(q * 1.9)); return P, o
def y3_find(t, lp):
    """what the lamp is on. A pod; a drum; a person; and the cage of three tanks, which is the one they take. The person is far nearer to us than the tug: for the lamp they are where they seem to be on the page, as far off as itself -> the place; how much it is on something; how much on them; how much on the yard (while it is with them, and on its way from them, it touches nothing else); how much the drawn beam stops short, to leave room for their own"""
    p = (t + .15) / 10.; flat = lambda x, y: (lambda e, d: e + d * ((lp - e) @ d) / (d @ d))(Y3_CAM.eye, y3_page(x, y, 1.) - Y3_CAM.eye)
    def on(i, u): at, R_ = where(ROWS[i], 0, p); return at - R_[0] * np.interp(u, [0, 1], [-4.2, 4.2])
    lit, go = cue('worker_lit'), cue('beam_leaves'); at, X, *_ = y3_place(t); x, y, _ = project(Y3_CAM, at + X[2] * 1.15, 1920, 1080)
    a = ease(1.55, 2.6, t); b = ease(lit - .60, lit + .10, t); c = ease(go - .04, go + .62, t); d = ease(6.45, 7.45, t); q = on(0, p * 4) * (1 - a) + on(1, p * 4 - 1) * a; q = q * (1 - b) + flat(x, y) * b; q = q * (1 - c) + flat(1480, 240) * c; q = q * (1 - d) + on(3, min(p * 4 - 3, .5)) * d
    return q, 1 - max(ease(0., .55, a) * (1 - ease(.6, 1., a)), ease(0., .4, b) * (1 - ease(.6, 1., b)), ease(0., .4, c) * (1 - ease(.7, 1., d))), ease(.5, .8, b) * (1 - ease(.6, .95, c)), 1 - ease(.40, .65, b) * (1 - ease(.25, .7, d)), ease(.4, .9, b) * (1 - ease(.1, .8, c))
def M_says(u): import mate; return mate.says(u)
def Y3(t, W, H):
    import mate as M                                                                                                       # ykit, with somebody in it. Only here: the other three shots do not need to know
    p = (t + .15) / 10.; sn = lambda k, a=0.: math.sin(2 * math.pi * (k * p + a)); T_ = turn(90 - 2.5 * sn(1, .1), 1.5 * sn(1, .4), -3 * sn(1, .7)); at = V(-.8 * sn(1), 0., .6 * sn(1, .3)); cam = Y3_CAM; lp = T.lamp_at(at, T_); tgt, hit, them, yard, near_ = y3_find(t, lp)
    ya, pi, v = T.aim(at, T_, tgt); A = T.state(arm=1.25, yaw=ya, pitch=pi, load=0.); o = [M.tug(at, T_, A, fade=3.)]; reach = np.linalg.norm(tgt - lp)
    for r in ROWS: o += [M.thing(r[3], *where(r, k, p), (r[4],)) for k in range(-6, 6)]
    for r in REST: o += [M.thing(r[3], *where(r, k, p), (r[4],)) for k in range(-9, 6)]
    L = [M.lamp_of(at, T_, A, 1.9 * yard, 30, 9, 10), sun((-.45, -.5, .75), .20, -1), sun((.8, .5, .15), .075, -1), lampl(tgt * .75 + lp * .25, -v, .34 * hit, 15, 60, 40, cls=-1)]
    foot, X, mid, S, (r, U, w) = y3_place(t); q, say = y3_stand(two(t)); P = M.stand(**q); hand = M.point(foot, X, P, 47)
    if t > 1.9:
        o += [M.body(foot, X, P), M.apart(M.thing(SLAB, mid, S, (14.,)))]; chest = foot + X[2] * 1.15; x, y, _ = project(cam, tgt, 1920, 1080); spot = y3_page(x, y, (chest - cam.eye) @ cam.f)
        for kind, d, power, half, soft, mark in ((M.MATE, -r * .95 - w * .26 + U * .34, 1.2, 6.4, 4.5, chest), (SLAB, -r + w * .1 + U * 1.3, 1.25, 3.4, 3.4, foot)): d = d / np.linalg.norm(d); L.append(lampl(mark + d * 12, (spot - chest) * 1.75 - d * 12, power * them, 40, half, soft, only=kind))
        L.append(sun(-w + U * .3 + r * .2, .27 + .25 * them, -1, M.MATE))
        if say > 0: L += [glow_at(hand, 2.4 * say, .95, 14, .16)[:-1] + [M.MATE], glow_at(hand, .9 * say, .6, 14, .16)[:-1] + [SLAB]]        # their lamp: on them, and a little on the deck at their feet
    def after(img, Z, w, h):
        fan(img, Z, cam, lp, v, 11, .42, 7, 40, near=1.2, stop=(reach - 1) * (1 - .40 * near_)); lamp(img, Z, cam, lp, 5., 3, 7., 1.9)
        if two(cue('worker_hello')) <= two(t) < cue('worker_hello') + 2.2 and say > 0:                                                                 # said to the cab: just under the lamp, where somebody's head is in the window. When the beam has gone it reaches all the way
            x, y, _ = project(cam, lp, 1920, 1080); M.words(img, Z, cam, hand, y3_page(x - 30, y + 62, (hand - cam.eye) @ cam.f), say, X[2] * .045, mix(1.95, 2.85, ease(cue('beam_leaves') + .1, cue('beam_leaves') + .5, two(t))), wide=4.6)
    return M.draw(o, cam, L, W, H, 2, amb=.012, haze=170., casters=True, behind=lambda M_, T_2, F, K, C: K0._far(M_, T_2, F, K, C, planet((-1., -.83, -.215), 15.5, (.5, .7, .5), .66, .85, (-.1, .3, .95), 34), 0.), after=after, lines_from=24.)
# ------------------------------------------------------------------ Y4: the taking
def Y4(t, W, H):
    g = cue('grip'); R_ = turn(-46, -4, 15); come = 1 - ease(-.4, g - .5, t); shake = 0. if t < g else math.exp(-(t - g) * 4.5) * math.sin((t - g) * 27) * .30; at = -R_[0] * 5.5 * come + R_[2] * shake
    up = ease(g + .1, cue('tank1') - .05, t); pi = -.22 + .20 * up                                                # they have it: the lamp lifts from the load to the way ahead, and the load is dark before its own lights come on
    arm = keys(t, (.6, 2.), (g, 1.)); tanks = [ease(cue(f'tank{k}'), cue(f'tank{k}') + .30, t) for k in (1, 2, 3)]; home, HA = held(V(0, 0, 0), R_); A = T.state(arm=arm, yaw=-.20, pitch=pi, hood=.05, load=0. if t < g else 1., tanks=tanks); lp = T.lamp_at(at, R_); o = [tug(at, R_, A)]
    if t < g: o.append(loose(home, HA, A))
    else: home = home + R_[2] * shake
    d = V(-.93, .36, .06); d /= np.linalg.norm(d); base = V(5., 52, 17.)
    for k in range(-3, 60):
        for q, (off, fam) in enumerate((((0, 0, 0), TANKS), ((58, 60, 40), DRUM), ((60, 120, -50), TANKS), ((-10, 190, 62), SLAB), ((160, 260, 4), PIPES))):
            if q == 0 and k == 0: continue
            o.append(thing(fam, base + d * k * (33 if q == 0 else 40) + np.array(off, float) + V(0, 0, -6e-3 * k * k), turn(30 + 5 * rng(k, q), 6 * q - 9 + 5 * rng(k, q + 3), 40 * q + 9 * rng(k, q + 5)), (q * 3. + 1,)))
    cam = Cam((-5.4, -57, 9.3), (.6, 0, .4), 60, roll=-8); pool = home + R_[2] * 1.2 - lp
    L = [sun((.62, -.42, .62), .80), sun((-.8, -.3, -.4), .30, -1), lampl(lp, pool, .62 * (1 - up), 12, 9, 26, near=4.5), *([glow_at(home + HA[0] * 3.7 * (k - 1), .95 * tanks[k], 6.5, 14, 1.95) for k in range(3) if tanks[k] > 0])]
    def after(img, Z, w, h): lamp(img, Z, cam, lp + .5 * T.lamp_axes(-.20, pi)[0] @ R_, 26, 2, 7., 1.8, disc=False)
    return draw(o, cam, L, W, H, 2, amb=.08, haze=420., casters=True, behind=sky(NOPLANET, .3), after=after)
# ------------------------------------------------------------------ Y5: the hole
Y5_CAM = Cam((0, 0, 0), (0, 1, 0), 30); Y5_C, Y5_LAST = (1230., 600.), (84., 66.); _px = lambda r: math.atan(r / 1600.)                                     # 1600 pixels of a 1920 page to a radian, at this focal length
Y5_FAR = math.dist(Y5_C, Y5_LAST); Y5_STARS, Y5_RIVER = milky((230, 1060), (1960, 260), 430, 5, lambda x, y: np.hypot(x - Y5_C[0], y - Y5_C[1]) < Y5_FAR - 70); Y5_STARS = Y5_STARS[(np.hypot(Y5_STARS[:, 0] - Y5_C[0], Y5_STARS[:, 1] - Y5_C[1]) < Y5_FAR - 165) | np.isin(Y5_STARS[:, 3], (STAR1, STAR2))]      # the bright ones keep clear of the last
Y5_ANG = lambda t: mix(math.acos(np.clip(toward(Y5_CAM, *Y5_C) @ toward(Y5_CAM, Y5_C[0] - 236, Y5_C[1]), -1, 1)), math.acos(np.clip(toward(Y5_CAM, *Y5_C) @ toward(Y5_CAM, *Y5_LAST), -1, 1)), (max(t, 0) / cue('last_star')) ** 3.2)
def cord(a, b, fade=1., sag=.1):
    """one of the two lines the load is towed on"""
    n = np.linalg.norm(b - a); x = (b - a) / n; y = np.cross((0, 0, 1.), x); y /= np.linalg.norm(y); return thing(LINE, (a + b) / 2, np.array([x, y, np.cross(x, y)]), (n / 2, 0., -sag, 0., math.pi / 4), n / 2 + .6, fade)
def Y5(t, W, H):
    last = cue('last_star'); cam = Y5_CAM; c = toward(cam, *Y5_C); ring = next(m for a, m in ((7.4, (RINGC, RINGB)), (7.75, (RINGB, STAR3)), (8.05, (STAR3, STAR2)), (8.4, (STAR2, 0)), (99., (0, 0))) if t < a); k = ease(0., 7.6, t); p = toward(cam, mix(480, Y5_C[0] - 5, k), mix(720, Y5_C[1] + 5, k)) * mix(150, 560, ease(1.5, 8.2, t)); h = c * 900. - p; h /= np.linalg.norm(h); b = ease(2.5, 6.5, t); h = h * mix(.20, .75, b) + cam.r * mix(.98, .6, b) + cam.u * .03; h /= np.linalg.norm(h); y = np.cross([0, 0, 1.], h); y /= np.linalg.norm(y); z = np.cross(h, y); a = math.radians(-14); R_ = np.array([h, y * math.cos(a) + z * math.sin(a), z * math.cos(a) - y * math.sin(a)])
    A = T.state(yaw=0., pitch=.02, load=0.); lp = T.lamp_at(p, R_); x, y_, _ = project(cam, p, 1920, 1080); inside = ease(-40, 220, Y5_ANG(t) * 1600 - math.dist((x, y_), Y5_C)); goes = 1 - ease(7.6, 8.4, t); tugs = 1 - ease(7.1, 8.1, t); low = 1 - ease(5.2, 8.2, t)
    l = p - h * 19. - z * 4.2; v = -l - h * (-l @ h); v /= np.linalg.norm(v); LR = np.array([h, v, np.cross(h, v)])                                                                                # the load is in tow: where ../tunnel/film.py Rig hangs it, so T1 can carry on
    o = [tug(p, R_, A, fade=tugs), loose(l, LR, T.state(), fade=tugs), *(cord(p + np.array((5.6, q * 6.9, -2.7)) @ R_, l + h * 6.9, tugs) for q in (-1, 1))] if tugs > 0 else []; L = [sun((-.85, -.1, -.2), .9 * (1 - inside), 14), sun((-.2, -.7, .7), .17 * (1 - .6 * inside), -1), *tank_lights(l, LR, T.state(), .7 * tugs, 5., loose_=True)]
    pl = edge(toward(cam, -2050, 1720), 41., toward(cam, 60, 640), .95 * low, 13. * (.35 + .65 * low), night=0.); s = np.concatenate([Y5_STARS, [[*Y5_LAST, 3.2, STARA]]])
    def after(img, Z, w, h_, I):
        if t >= last - .33: return                                                                              # the lamp is a point to the end, and then the last star is alone
        outline(img, I, 2.6)
        rim(img, Z, (-200., 760.), 1.9 * (1 - inside), .9 * (1 - inside), 30.); fan(img, Z, cam, lp, R_[0], 9, .55 * goes, 5, 26, near=1.2, stop=60); lamp(img, Z, cam, lp, 2. + 1.2 * goes, round(3 * goes), 5., 1.5, hide=30.)
    return draw(o, cam, L, W, H, 2, amb=.03, haze=2e3, casters=False, behind=page_stars(sky(pl, 0., (), np.array([*c, Y5_ANG(t), 1.7 / 1600, *ring])), s, Y5_RIVER), after=after)
if __name__ == '__main__' and 'bake' in sys.argv: pass
