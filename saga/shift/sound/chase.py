"""They put the light on and run: C1 to C4. Then the wall: K1 to K4. Then what followed them stops at the edge of it: K5.

This is the only place in the film with a beat. The rings going by make it, four to a bar, and a bar is from one thing that happens to the next; each bar stands a step higher than the last (D, E flat, F, F sharp, A flat, A).
A dodge is a hole in it, and in the hole you hear them breathe. A smash is on the first of the bar. When the tunnel comes to pieces the beat does too, and the mouth swallows what is left.
The crash is made of holes: in the air between the touch and the coming down; ten frames with a mask in them; ten more in which everything is drawn back; then all of it; and then sparks, coming down."""
from base import *
import mind
BARS = ('dodge1', 'smash1', 'dodge2', 'lunge', 'dodge3', 'smash2'); NOTE = (38, 38, 39, 41, 42, 44, 45)       # the bar before the first of them, and then the bars they begin
QUIET = {'dodge1': (0, 1), 'dodge2': (0, 1, 3), 'lunge': (0, 1, 2), 'dodge3': (0, 1, 2), 'smash1': (0, 1), 'smash2': (0, 1, 3)}     # which of the four is not there
# where the pictures put things that the clock has no name for (each is a second of its own shot, or counted from a cue)
NEAR = (0., .42, .52, .61, .69, .78, .88)               # cab, C1: from `blue_in_lens`, the blue on the rim, and then the seven as they come into the glass
TOP = .125                                              # cab, C1: from `handle_up2`, the handle is against its stop, and there is light
LEAP = .17                                              # lamprey, C2: from `engines`: they have lit; now it goes
BY = (.634, .770, .883, .981, 1.069, 1.148, 1.221)     # lamprey, C2, from the geometry of the picture: from `gone_by`, its seven lights cross the middle, faster and faster
RATE = ((-.46, .5), (.1, 3.6), (.43, 8.3), (.77, 14.6), (1.1, 22.6), (1.6, 32.))     # and how many of its rings go by in a second
THIRD = within('C3', 3.11)                              # tunnel, C3: what was left of the second ring bursts too, as the mouth comes on
MOUTH = (within('C3', 2.92), .03, .17)                  # tunnel, C3: it begins to open; and from `lunge`, its teeth begin to come together, and how long that takes: five frames
PAST = within('C4', 2.70)                               # lamprey, C4: they go by us, close, on the right. After that there are only their sparks
OVER = ((-9, 0), (0, 0), (.15, .13), (.30, .42), (.45, .72), (.58, .862), (.68, .918), (.79, .985), (.93, 1.07), (1.15, 1.25), (1.55, 1.50))     # lamprey, C4: from `tears`, how far over they have gone, in turns: once, on their way past us
EYE4 = within('C4', seen('lamprey/film.py', 'CROSS4', 2.33))      # lamprey, C4: as they turn over, their lamp looks us in the eye, once
OUT4, GUT = within('C4', 2.15), within('C4', 2.96)      # lamprey, C4: their own fire has gone out; and so has the engine it tore off them, that was still burning in its teeth
CROSS = ((-.57, .21), (0., .40), (.76, None))           # derelict, K1: from `finds_it`: a dim piece of the wall, before anybody can know what it is; their light goes over it; and then it stays
CREASE = tuple(within('K2', r) for r in seen('derelict/film.py', 'RUNS', (.10, .60, 1.52, 1.98, 2.72, 3.12)) if within('K2', r) > Q('down_again') + .1)      # derelict, K2: a crease of the plane goes by under them: they hop, and the tail of sparks kicks
ROWS = (within('K2', 1.86), within('K2', 2.90)); ROW = .175                       # derelict, K2: and two rows of slots, fourteen metres long: it is hollow under them
CAUGHT = .375                                           # derelict, K2: before `arm_off`, the hand is on the ground
DROP = seen('derelict/film.py', 'DROP', .45); DROPS = (DROP, DROP + .14)      # derelict, K4: from `slam`, the tail, that has stood up against the wall, comes down, and jumps once
# lamprey, K5, from the geometry of the picture: when each of the seven is seen. 0 is at the lip
RISE = (.22, .60, .97, 1.28, 1.46, 1.54, 1.59)          # from `comes_up`: they come up into the picture, faster and faster. It stops with the last of them
LOST1, LOST2, GOT = (.05, .085, .34), (.34, .08, .36), (.06, .06, .30)        # lamprey, K5, its `us`: the first of them, one after another, and how long each is drawn. From `stops_short`, from `tries_again`; and how they come back, from `flinches`
OUT1 = tuple(LOST1[0] + LOST1[1] * k + .55 * LOST1[2] for k in range(5)) + (None, .66)        # from `stops_short`: the wreck draws them out of it, from the lip backwards. This is when each hole is half empty. One stays lit, low down, at the edge of the picture
BACK = tuple(GOT[0] + GOT[1] * (4 - k) + .45 * GOT[2] for k in range(5)) + (None, .15)        # from `flinches`: it has jerked away, and it gets them back, the farthest first
OUT2 = tuple(LOST2[0] + LOST2[1] * k + .55 * LOST2[2] for k in range(7))         # from `tries_again`: it leans in, slower, and now it loses all of them, and does not get them back
LAST_SPIT = within('K5', 6.52)                          # lamprey, K5: when it is all empty again the wreck spits once
HOLES = {'dodge1': (0., .36), 'dodge2': (0., .36), 'lunge': (.24, .46), 'dodge3': (0., .50)}          # from each: from when to when there is nothing but a breath, and what goes by
def holes(): return [(Q(b) + u, Q(b) + v) for b, (u, v) in HOLES.items()]
def turns(T):
    """how far round they are, in turns: a whole number is their tail to us, and the engine. lamprey, C4: OVER; derelict, K1: _spin, the same sum as theirs"""
    a, dt, k0 = [-118.], 1 / 960, None
    for k in range(1, int(2.6 / dt)):
        q = a[-1]; w = 505. * (1 - .42 * np.cos(np.radians(q)))
        if q > 720 - 66: k0 = k if k0 is None else k0; w = 292. * (1 - min((k - k0) * dt / .74, 1.)) ** 2 + 14.
        a.append(q + w * dt)
    T = np.asarray(T, float); return np.where(T < on('K1'), .5 + np.interp(T - Q('tears'), *zip(*OVER)), np.interp(T - on('K1'), np.arange(len(a)) * dt, a) / 360)
def beats():
    """(second, the bar's cue, which of the four, how long one is, the note)"""
    T = [Q(b) for b in BARS]; c3, jw = on('C3'), Q('jaws'); o = [(T[0] - .2 * k, None, (4 - k) % 4, .2, NOTE[0]) for k in range(5, 0, -1) if T[0] - .2 * k > c3 + .03]
    for j, b in enumerate(BARS): L = (T[j + 1] - T[j]) / 4 if j < 5 else .2; o += [(T[j] + L * i, b, i, L, NOTE[j + 1]) for i in range(4 if j < 5 else int((jw - .1 - T[j]) / L) + 1)]
    return o
def wide(x, p): p = np.asarray(p); return x * np.c_[np.cos((p + 1) * np.pi / 4), np.sin((p + 1) * np.pi / 4)] * 1.4142       # stereo, leaned to one side
def cab():
    """C1. It has come back. A breath in; the handle, up; the throttle"""
    c1, c2 = on('C1'), on('C2'); bl, hu, th = Q('blue_in_lens'), Q('handle_up2'), Q('throttle'); U = hu + TOP
    D.lay('places', K.ventilator(hu - c1, 31, 58., .83, .2), c1, [(c1, -60), (c1 + .15, -47), (hu - .02, -45), (hu, -72)], 0, 'hull', -10, 'the cab, with everything off')
    for j, k in enumerate(PORES): T = bl + NEAR[j]; x = K.pore(k, hu + .30 - T, 820 + j, .42); x = x + .35 * K.pore(k - 12, hu + .30 - T, 830 + j, .3); put('creature', x * line(len(x), (hu - .05 - T, 1), (hu + .25 - T, 0))[:, None], T, 0, -.75 + .15 * j, 'hull', -9, 'its seven notes come back, and they are near: they go over the mask from the left' if j == 0 else None, 'blue_in_lens' if j == 0 else None, j == 0, top=-25.5 + .3 * j)
    m = N(hu - bl + .2); D.lay('creature', falling(np.cumsum(np.full(m, .10)) / SR + .2, 250., .6, seed=9, bright=1.2), bl, [(bl, -60), (bl + 1.2, -33), (hu - .03, -31), (hu, -72)], -.3, 'hull', -10, 'and the one voice that turns is outside the window')
    x = K.shut_iron(); x = x[:N(.42)][::-1]; put('hits', x * (np.linspace(0, 1, len(x)) ** 1.6), hu - len(x) / SR, 0, .1, None, 0, 'the sound of the hood going home, backwards: it is drawn in, and', None, False, top=-20)
    put('hits', K.leather(.13, 416, .5, 1.1), hu - .16, 0, .35, 'hull', -9, 'a hand closes on it', None, False, top=-30)
    put('hits', K.ratchet(TOP + .02, 31, 5), hu, 0, .3, 'hull', -8, 'the handle, up, hard', 'handle_up2', top=-18); x = K.clink(36, 540, .4, .5); y = K.clink(23, 620, .5, .4); x = np.r_[x, np.zeros(max(0, len(y) - len(x)))]; x[:len(y)] += y; put('hits', x, U, 0, .2, 'hull', -7, 'and it is open', None, False, top=-19); put('hits', K.scrape(.24, 37, 900, 4600, 60, .3), U - .05, 0, 0, 'hull', -8, None, None, False, top=-21)
    put('notes', V.harp(50, 2.6) + V.harp(62, 2.6) + .8 * V.harp(69, 2.6) + .8 * V.harp(74, 2.6), U, 0, 0, 'hull', -5, 'light: all the strings of their lamp at once, for the first time', None, top=-18)
    # everything goes left
    put('hits', K.clink(361, 420, .22, .9), th, 0, .3, 'hull', -8, 'the throttle, to its stop', 'throttle', top=-18); put('hits', K.hull_thump(37), th + .02, 0, 0, 'hull', -7, top=-17.5); m = N(c2 - th); f = line(m, (0, 40), (.75, 118)); D.lay('places', K.engine(m / SR, 404, f, .8, line(m, (0, .2), (.6, 1.))), th, [(th, -34), (th + .18, -24), (c2 - .02, -16.5)], 0, 'hull', -14, 'the engine is asked for everything', 'throttle')
    u = np.arange(m) / SR; f = 210 * (1500 / 210) ** (u / u[-1]); D.lay('places', (np.sin(TAU * np.cumsum(f) / SR) + .5 * np.sin(TAU * 1.5 * np.cumsum(f) / SR))[:, None] * .7 * np.ones((1, 2)) + .7 * filt(np.stack([white(m, 405 + s) for s in (0, 1)], 1), 900, 5000, 1), th, [(th, -44), (th + .3, -29), (c2 - .02, -22.5)], 0, 'hull', -12, 'pressure, coming up')
    put('hits', K.leather(.13, 415, .4, 1.5), th + .03, 0, .1, 'hull', -9, 'the strap goes tight', None, False, top=-22)
    for j in range(7): put('hits', K.clink(410 + j, 640 + 170 * (j % 4), .22, .5), th + .13 + .085 * j, 0, .5 - .22 * j, 'hull', -7, 'everything loose goes to the left' if j == 0 else None, None, False, top=-23.5)
def away():
    """C2. Outside. Nothing; light, and it is all round them; the engines, from nothing to everything; and the body pours after them"""
    c2, c3, lb, en, gb = on('C2'), on('C3'), Q('lamp_blazes'), Q('engines'), Q('gone_by'); go = en + LEAP
    put('notes', V.harp(38, 3.) + V.harp(50, 3.) + V.harp(62, 3.) + .9 * V.harp(69, 3.) + .9 * V.harp(74, 3.), lb, 0, -.1, 'tunnel', -9, 'nothing; and their lamp comes on', 'lamp_blazes', top=-21.5); put('hits', K.dull(361, 70), lb, 0, -.1, 'tunnel', -10, top=-25)
    for j in range(15): put('creature', K.glint(PORES[j % 7] + 12, 540 + j, .4), lb + .03 + .026 * j, 0, -.2 + .75 * (-1) ** j * (.3 + j / 20), 'tunnel', -9, 'and lights ring after ring of it. It is all round them' if j == 0 else None, None, False, top=-31)
    x = K.grip(12); put('hits', x, en, 0, -.05, 'tunnel', -8, 'they catch', 'engines', top=-17); put('hits', K.slab(541, 120, .24, .7), go, 0, 0, 'tunnel', -10, 'and go', None, False, top=-16)
    m = N(c3 - en + .02); u = np.arange(m) / SR + en; f = np.interp(u, [en, en + .15, go, en + .50, gb - .10, gb + .30, c3], [44, 68, 80, 138, 148, 116, 112]); w = np.interp(u, [en, en + .05, go, go + .08, c3], [0, .45, .5, 1., .9]); p = np.interp(u, [en, go, go + .4, go + .56, go + .75, c3], [-.05, -.10, .25, .70, .95, .95])
    D.lay('places', wide(K.burn(m / SR, 420, f, w), p), en, [(en, -40), (en + .03, -23), (go - .02, -19.), (go + .03, -13.5), (go + .30, -11.4), (gb - .20, -12.4), (gb + .15, -24), (c3 - .02, -34)], 0, 'tunnel', -13, 'the engines, from nothing to everything in half a second; and they are gone to the right', 'engines')
    a = gb - .46; m = N(c3 - a); u = np.arange(m) / SR + a; D.lay('creature', K.pour(m / SR, 430, np.interp(u, [gb + p for p, _ in RATE], [q for _, q in RATE])), a, [(a, -36), (gb - .1, -21), (gb + .15, -15.5), (gb + .7, -14.2), (c3 - .03, -13.4), (c3 + .01, -30)], 0, 'tunnel', -15, 'and the body after them, late, and faster and faster: a train made of rings, without a gap', 'gone_by')
    m = N(c3 - c2 + .02); u = np.arange(m) / SR + c2; D.lay('creature', falling(np.cumsum(np.interp(u, [c2, en, c3], [.12, .3, 1.5])) / SR + .2, 330., .7, seed=9, bright=1.5), c2, [(c2, -36), (en, -33), (gb + .3, -25), (c3, -22)], 0, 'tunnel', -11, 'the one voice that turns, letting itself fall')
    for j, k in enumerate(PORES): T = gb + BY[j] - .14; x = K.pore(k, .5, 440 + j, .2); q = np.linspace(-1, 1, len(x)); put('creature', wide(x, q) * line(len(x), (.12, 1), (.42, 0))[:, None], T, 0, 0, 'tunnel', -9, 'its seven lights, going by, faster and faster' if j == 0 else None, None, False, top=-17.5)
def chase():
    c3, c4, jw, tr, sp = on('C3'), on('C4'), Q('jaws'), Q('tears'), Q('spin'); T = {b: Q(b) for b in BARS}; bt = beats()
    # the pulse
    for n, (t, b, i, L, note) in enumerate(bt):
        if i in QUIET.get(b, ()) and t < c4: continue
        sunk = np.clip((t - c4) / (jw - c4), 0, 1) if t > c4 else 0.; x = K.beat(450 + n, 1. if i % 4 == 0 else .75 if i % 4 == 2 else .45, note); x = filt(x, None, 1500 * (240 / 1500) ** sunk, 1) if t > c4 else x
        put('hits', x, t, 0, 0, 'tunnel', -18, 'a pulse at last: the rings go by, four to a bar' if n == 0 else 'the pulse goes on, further and further down the throat' if sunk and b == 'smash2' and i == 6 else None, None, False, top=((-14.2 if i % 4 == 0 else -16.2 if i % 4 == 2 else -19.) if t < c4 else -18.5 if i % 2 == 0 else -21.) - 11 * sunk)
    # the tug: its note goes up a step with every bar; in a dodge it leans over, and is nearly not there
    m = N(jw - c3); u = np.arange(m) / SR + c3; ks = [(c3, NOTE[0])]
    for b, note in zip(BARS, NOTE[1:]): ks += [(T[b] - .01, ks[-1][1]), (T[b] + .05, note)]
    p = np.interp(u, [k[0] for k in ks], [k[1] for k in ks]).astype(float); lv = [(c3, -24), (c3 + .05, -21.5)]; lean = []
    for b in BARS:
        if 'smash' in b: lv += [(T[b] - .03, -21), (T[b] + .02, -28), (T[b] + .38, -21)]; continue
        d = {'dodge1': .36, 'dodge2': .36, 'lunge': .46, 'dodge3': .54}[b]; lv += [(T[b] - .05, -21), (T[b] + .01, -36), (T[b] + d - .05, -34), (T[b] + d, -19.5)]; lean += [(T[b], d)]
    for a, d in lean: p += 3.2 * np.exp(-((u - a - .35 * d) / (.32 * d)) ** 2)
    p += np.interp(u, [c4, jw], [0, 2.5]); lv += [(c4 - .01, -20), (c4 + .01, -24), (c4 + .8, -22), (jw - .15, -22), (jw, -27)]; D.lay('places', wide(K.burn(m / SR, 460, hz(p + 12), .95), np.interp(u, [c3, c4 - .02, c4 + .02], [.35, .30, 0.])), c3, lv, 0, 'tunnel', -16, 'the tug, quick and light now that it has nothing to carry')
    # and behind it, on the left, the rest
    lv = [(c3, -27), (T['dodge1'] - .04, -26)]
    for b in BARS: lv += [(T[b] - .04, -25.5)] + ([(T[b] + .02, -39), (T[b] + .34, -37), (T[b] + .42, -25)] if 'smash' not in b else [])
    D.lay('creature', wide(K.pour(m / SR, 470, np.interp(u, [c3, c4], [13., 16.]), 150.), -.55), c3, lv + [(c4 - .01, -24), (c4 + .01, -27), (c4 + .8, -27), (jw, -33)], 0, 'tunnel', -14, 'and what is behind it: it does not get smaller')
    for j, (b, d, f) in enumerate((('dodge1', .75, 150), ('dodge2', .70, 128), ('dodge3', .95, 176))):
      with D.above(): put('places', K.passing(480 + 5 * j, d, f), T[b] - .22 * d, 0, 0, 'tunnel', -17, ('the first ring goes under them. The pulse is not there, and you hear them breathe', 'the next goes over', 'the last one they go through, on their side, with nothing to spare')[j], b, False, top=(-20, -20, -19)[j])
    x = K.clink(495, 930, .9, .1); y = K.scrape(.30, 496, 1800, 7000, 90, .4); x[:len(y)] += .8 * y
    with D.above(): put('hits', x, T['dodge3'] - .05, 0, .3, 'tunnel', -16, 'iron on iron, by a hand\'s breadth, and sparks', None, False, top=-18); m = N(.7); D.lay('hits', K.crackle(.7, 498, line(m, (0, 1600), (.15, 900), (.7, 30)), line(m, (0, .3), (.7, -.7)), .3), T['dodge3'] - .04, [(T['dodge3'] - .04, -22), (T['dodge3'] + .6, -38)], 0, 'tunnel', -16)
    put('hits', K.smash(5), T['smash1'], 0, -.15, 'tunnel', -13, 'it does not go round: it goes through. The ring comes apart, and the pieces go by on both sides', 'smash1', top=-11.); put('hits', K.smash(17, 9, .7), THIRD, 0, -.2, 'tunnel', -13, 'what was left of the second goes too', None, top=-14.5); put('hits', K.smash(29, 24, 1.2), T['smash2'], 0, -.10, 'tunnel', -12, 'and again, a bigger one', 'smash2', top=-10.2)
    # the lunge
    a, b, L = MOUTH; m = N(T['lunge'] + b + L - a); u = np.arange(m) / SR; q = np.interp(u, [0, .26, T['lunge'] - a, T['lunge'] + b - a + .03, u[-1]], [0, .75, .8, 1., .1]) ** 1.6; put('creature', filt(np.stack([white(m, 497 + s) for s in (0, 1)], 1), 160, 1500, 1) * q[:, None], a, 0, -.2, 'tunnel', -12, 'a mouth opens, and has its teeth round their tail', None, False, top=-19); put('hits', K.teeth(6, 14, L), T['lunge'] + b, 0, -.15, 'tunnel', -13, 'teeth, on nothing', 'lunge', top=-12)
    # C4. The mouth has a sound of its own: the hole in the stars, bent, and all the air going in
    m = N(jw - c4); u = np.arange(m) / SR; r = u / u[-1]; x = np.zeros((m, 2))
    for j, (k, a) in enumerate(((50, .8), (57, .7), (62, .8), (69, .6), (74, .5), (86, .8), (93, .45))):
        fr = hz(k - 5.5 * r ** 1.6 * (1 + .12 * (j % 3)))
        for s in (0, 1): w = TAU * np.cumsum(fr * (1 + .0013 * (2 * s - 1))) / SR; x[:, s] += a * (np.sin(w) + .3 * np.sin(2 * w + 1) + .12 * np.sin(3 * w)) * (1 + .25 * np.sin(TAU * (5 + 9 * r) * u + j + s))
    air = np.stack([filt(white(m, 510 + s), 90, 700, 1) + .8 * filt(white(m, 512 + s), 700, 3600, 1) * r for s in (0, 1)], 1); D.lay('creature', rms1(x) * .8 + rms1(air) * (.4 + .9 * r)[:, None], c4, [(c4, -27), (c4 + .5, -22), (jw - .25, -13.8), (jw - .04, -12.2), (jw, -72)], 0, 'tunnel', -12, 'the mouth, from in front. It has its own sound, and the beat goes down in it', 'jaws')
    for j in range(14): put('creature', K.glint(PORES[j % 7] + 7, 520 + j, .35), c4 + .25 + .085 * j, 0, .8 * (-1) ** j * (1 - j / 22), 'tunnel', -9, 'their light on its teeth' if j == 0 else None, None, False, top=-25 + .25 * j)
    put('hits', K.teeth(8, 16, .05, 1.3), jw, 0, 0, 'tunnel', -12, 'it shuts', 'jaws', top=-11.4); x = K.tear(.30, 9, 150, 900); put('hits', K.slab(361, 210, .22, 1.), tr, 0, .1, 'tunnel', -12, 'on something: an engine', 'tears', top=-15.5); put('hits', x, tr + .01, 0, .1, 'tunnel', -13, 'it holds, and then it does not', None, False, top=-14.5)
    # and a tail of sparks; round and round; they go by us; and there is only the tail
    k1, dead = on('K1'), Q('finds_it') + .95; m = N(k1 - tr - .05); u = np.arange(m) / SR + tr + .05; D.lay('hits', K.crackle(m / SR, 530, np.interp(u, [tr, tr + .5, PAST, PAST + .25, k1], [1600, 700, 420, 520, 60]), np.interp(u, [tr, PAST - .4, PAST, k1], [.1, .25, .8, .9]), .4), tr + .05, [(tr + .05, -23), (tr + .4, -25), (PAST, -25), (PAST + .2, -23.5), (k1 - .02, -37)], 0, 'tunnel', -16, 'and a tail of sparks')
    put('notes', V.harp(74, 1.6) + .8 * V.harp(69, 1.6) + .5 * V.harp(62, 1.6) + .35 * V.harp(86, 1.6), EYE4, 0, .5, 'tunnel', -7, 'it is still lit: as they turn over it looks at us, once', None, False, top=-18)
    a = tr + .06; m = N(GUT - a); u = np.arange(m) / SR + a; q = np.floor((u - c4) * 12); h2 = lambda j: np.mod(np.sin(q * 127.1 + j * 311.7) * 43758.5453, 1); g = filt((.55 + .45 * h2(5)) * (h2(9) > .16), None, 70, 1)      # it flickers when theirs does: the same sum
    D.lay('hits', filt(K.burn(m / SR, 545, np.interp(u, [a, GUT], [66, 43]), .7), None, 1700, 1) * g[:, None], a, [(a, -26), (a + .25, -23), (GUT - .24, -23), (GUT, -46)], -.05, 'tunnel', -13, 'what it got is still burning, in its teeth; and then it is not')
    m = N(dead - sp); u = np.arange(m) / SR + sp; f = np.interp(u, [sp, sp + .6, PAST - .05, PAST + .12, k1, Q('finds_it'), dead - .4, dead], [182, 152, 146, 118, 106, 84, 60, 34]); ph = TAU * turns(u); face = .5 + .5 * np.cos(ph)       # their tail is to us once in every turn; in K1 that is when their light is on the wall
    x = K.burn(m / SR, 540, f, np.interp(u, [sp, OUT4, k1, dead], [.95, .34, .26, .18])); x = x * (.30 + .70 * face)[:, None] + filt(x, None, 480, 1) * (.8 * (1 - face))[:, None]; q = np.floor((u - c4) * 12); cough = np.clip(np.interp(u, [sp, k1 + .1, dead], [1, 1, -.4]) + .9 * np.abs(wander(m, 9, 541)) * (u > k1), 0, 1) * filt(np.where((u < OUT4) & (np.mod(np.sin(q * 127.1 + 2 * 311.7) * 43758.5453, 1) <= .25), .15, 1.), None, 70, 1)
    D.lay('places', wide(x * cough[:, None], np.clip(np.interp(u, [sp, PAST - .4, PAST, k1 - .01, k1, dead], [.05, .22, .9, .95, -.25, -.15]) + .15 * np.sin(ph), -1, 1)), sp, [(sp, -18.5), (PAST - .30, -15.), (PAST - .02, -13.2), (PAST + .16, -19), (k1 - .02, -25), (k1 + .03, -21.5), (Q('finds_it'), -27.5), (dead - .1, -37), (dead, -60)], 0, 'tunnel', -12, 'the one that is left goes round and round, and its note comes down. They go by, on the right, and are behind us', 'spin')
def crash():
    k2, k3, k4 = on('K2'), on('K3'), on('K4'); fi, tc, bo, da, ao, sl, lo = (Q(c) for c in ('finds_it', 'touch', 'bounce', 'down_again', 'arm_off', 'slam', 'light_out'))
    # K1. The wall has one tone
    for j, (dt, d) in enumerate(CROSS): T = fi + dt; e = T + d if d else tc; put('creature', K.flat(e - T) * (1 if d else line(N(e - T), (0, .55), (e - T, 1.3))), T, 0, 0, None, 0, ('a dim piece of something, gone before it can be looked at: one flat tone. It has no overtones and no end, and nothing in the film has sounded like it', 'their light goes over it', 'and it stays')[j], 'finds_it' if j == 1 else None, j == 1, top=(-25, -24.5, -19)[j])
    # K2. Touch; and it is in the air; and down
    n = N(sl - da + .05); u = np.arange(n) / SR + da; SK = K.skid(n / SR, 31, np.interp(u, [da, ao, ao + .12, sl], [1., .86, .92, .62])); CR = K.crackle(n / SR, 550, np.interp(u, [da, da + .4, k3, sl], [2400, 1500, 1200, 900]), np.interp(u, [da, k3], [.15, -.55]), .55); over = np.clip(sum(np.interp(u, [r - .02, r, r + ROW, r + ROW + .03], [0, 1, 1, 0]) for r in ROWS), 0, 1)[:, None]; SK = SK * (1 - .35 * over) + .55 * over * K.res(SK, 236, 5)
    def both(*xs): o = np.zeros((max(N(d) + len(x) for d, _, x in xs), 2)); [o.__setitem__(slice(N(d), N(d) + len(x)), o[N(d):N(d) + len(x)] + g * (x if x.ndim == 2 else st(x))) for d, g, x in xs]; return peak1(np.tanh(1.3 * o))
    x = both((0, 1., K.grip(13)), (0, .8, K.slab(560, 175, .22, .8)), (.02, .5, K.crunch(.18, 561, 70, 150))); put('hits', to(x, tc, bo + .01, .0004, .03), tc, 0, .1, None, 0, 'they touch it', 'touch', top=-14.5); m = N(bo - tc); put('hits', to(K.skid(bo - tc, 33, .9), tc, bo, .006, .02), tc + .015, 0, .1, None, 0, 'and it takes the paint off', None, False, top=-17.5); put('hits', to(K.crackle(bo - tc, 562, 1500, 0., .6), tc, bo), tc + .01, 0, 0, None, 0, None, None, False, top=-22)
    x = both((0, 1., K.grip(14)), (0, 1., K.slab(563, 140, .26, .9)), (.015, .9, K.crunch(.30, 564, 56, 170)), (.09, .5, K.crunch(.26, 565, 90, 210))); put('hits', to(x, da, da + 1.6, .0004, .5), da, 0, .05, None, 0, 'a hole: it is in the air. And down again, harder', 'down_again', top=-14.5)
    i = N(k3 - da); hop = [p for r in CREASE for p in ((r - .02, -17.2), (r + .02, -22), (r + .13, -15.6))]; D.lay('places', SK[:i], da, sorted([(da, -23), (da + .10, -15.4), *hop, (ao - .10, -16.6), (ao + .02, -23), (ao + .18, -15.2), (k3 - .005, -17.2)]), 0, None, 0, 'the slide: a ship on its belly, on something harder than it is', 'down_again'); D.lay('hits', CR[:i], da, [(da, -25), (da + .2, -20.5), (k3 - .005, -20.5)], 0, None, 0, 'and the sparks on top of it, falling behind to the left')
    for j, T in enumerate(CREASE): put('hits', K.slab(571 + 2 * j, 232 - 9 * j, .15, .9), T, 0, .1, None, 0, 'over a crease: the front of it, and the back; and it hops' if j == 0 else None, None, False, top=-18.5 - 3 * (j == 0)); put('hits', K.slab(572 + 2 * j, 176 - 7 * j, .17, .8), T + .115, 0, -.1, None, 0, None, None, False, top=-17.5 - 3 * (j == 0))
    put('hits', to(K.scrape(CAUGHT, 575, 2100, 8200, 120, .8), ao - CAUGHT, ao), ao - CAUGHT, 0, .45, None, 0, 'a hand on the ground', None, False, top=-21); x = K.tear(.24, 12, 120, 820); put('hits', x, ao - .24, 0, .2, None, 0, 'it is caught, and held, and torn off', None, False, top=-19.); put('hits', K.slab(566, 260, .22, 1.), ao, 0, .15, None, 0, 'the arm is off', 'arm_off', top=-18.)
    m = N(.80); u = np.arange(m) / SR; q = np.sin(TAU * 1500 / 360 * u * (1 - .28 * u) + .6); y = K.modes(np.array([1, 1.47, 2.3, 3.6, 5.1]) * 268, (1.6, 1.3, .9, .6, .4), (1, .9, .7, .45, .3), .80, 567, .003) * np.exp(1.6 * u) * (.22 + (.78 - .22 * (q < 0)) * np.abs(q) ** 1.6) * line(m, (0, 0), (.05, 1), (.55, 1), (.80, 0)); put('hits', wide(st(y), np.interp(u, [0, .55, .8], [.1, -.85, -1.])), ao + .06, 0, 0, None, 0, 'it goes over, end over end, and is gone on the left', None, False, top=-20.5)
    # K3. The same from inside
    j0, j1 = N(k3 - da), N(on('M1.2') - da); x = SK[j0:j1]; x = filt(x, None, 420, 2) + .5 * K.res(x, 335, 4) + .3 * K.res(x, 700, 6); D.lay('places', x, k3, [(k3, -20.5), (on('M1.2'), -19.5)], 0, 'hull', -12, 'the same from inside: a roar in the floor', None)
    for j, (T, g) in enumerate(((k3, -18), (A('K3') + .28, -26), (A('K3') + .46, -20.5), (A('K3') + .66, -27), (A('K3') + .84, -24))): put('hits', K.hull_thump(580 + j), T, 0, .4 * (-1) ** j, 'hull', -7, ('on the cut: thrown at the straps', None, 'and back in the seat')[j] if j < 3 else None, None, False, top=g)
    put('hits', K.leather(.30, 586, .4, 1.2), k3 + .004, 0, -.3, 'hull', -8, 'the straps take it', None, False, top=-25)
    # K4. It is drawn back, and then it is all there
    j0, j1 = N(k4 - da), N(sl - da); q = np.linspace(0, 1, j1 - j0)[:, None]; x = SK[j0:j1]; x = wide(x * (1 - q) + filt(x, 1400, None, 1) * q, np.linspace(-.85, -.1, len(x))); D.lay('places', x, k4, [(k4, -19), (k4 + .12, -20), (sl - .10, -34), (sl - .035, -60)], 0, None, 0, 'the slide again, and it is drawn back, ten frames of it, to nothing'); D.lay('hits', CR[j0:j1], k4, [(k4, -23), (k4 + .12, -25), (sl - .1, -40), (sl - .03, -60)], 0, None, 0)
    put('hits', K.slam(), sl, 0, 0, None, 0, 'all of it', 'slam', top=-8.2)
    # the sparks go up like water, and come down
    k5 = on('K5'); a = sl + .05; D.lay('hits', K.crackle(1.3, 590, line(N(1.3), (0, 3000), (.35, 1500), (1.3, 40)), 0, .9), a, [(a, -18), (a + .3, -20), (a + .8, -32), (a + 1.3, -44)], 0, 'dead', -22, 'one enormous burst of sparks')
    a = sl + .30; m = N(k5 - a); u = np.arange(m) / SR + a; put('hits', to(K.patter(m / SR, 591, np.interp(u, [a, sl + .85, sl + 1.25, k5], [3, 26, 22, 9]), .0, .8), a, k5), a, 0, 0, 'dead', -13, 'and they come down, each one: they land, and jump, and are out', None, False, top=-26.5)
    m = N(1.7); u = np.arange(m) / SR; put('hits', filt(K.patter(1.7, 593, np.interp(u, [0, .5, 1.3], [6, 2.6, .8]), .45, .15), None, 5200, 1), k5, 0, 0, 'dead', -11, 'the last of them, from a long way off', None, False, top=-37)
    # the tail
    put('hits', K.groan(.40, 594, 150., 84.), sl + .12, 0, -.15, 'dead', -14, 'the tail of it has stood up against the wall, and hangs there', None, False, top=-25)
    for j, (dt, g) in enumerate(zip(DROPS, (-14.5, -20.5))): x = K.slab(595 + j, 132, .30, .8); y = K.crunch(.26, 597 + j, 70, 180); n_ = max(len(x), len(y)); z = np.zeros(n_); z[:len(x)] += x; z[:len(y)] += .6 * y; put('hits', z, sl + dt, 0, -.15, 'dead', -12, 'and comes down' if j == 0 else None, None, j == 0, top=g)
    # the lamp
    a = sl + .30; e = lo + .06; m = N(e + .24 - a); u = np.arange(m) / SR + a; sag = np.interp(u, [e, e + .24], [0, -9.]); fl = np.interp(u, [lo - .06, lo - .045, lo - .006, lo + .004, e, e + .02], [1., .12, .12, 1.15, 1.15, .5]); x = np.stack([sum(g * np.sin(TAU * np.cumsum(hz(k + sag)) / SR * (1 + .0009 * c) + c) for k, g in ((50, .6), (62, 1.), (69, .6), (74, .6), (81, .25))) for c in (0, 1)], 1) * fl[:, None]; D.lay('notes', x, a, [(a, -60), (a + .20, -30), (e, -27.5), (e + .06, -36), (e + .22, -68)], .1, 'dead', -14, 'their lamp is still on. It dips, and flares, and it is out', 'light_out')
def edge():
    """K5. It has followed them, and it will not come on to that. Its lights are its notes. The pale thing draws them out of it, from the lip backwards: each note slides across to the wreck and becomes the one tone that is there. It jerks away, and gets them back; it tries once more, slower, and loses them all. Twice, so that one learns it. Then it goes, dark, and there is one tone left where there were seven notes"""
    up_, ss, fl, ta, ga = (Q(c) for c in ('comes_up', 'stops_short', 'flinches', 'tries_again', 'goes_away'))
    x = breath(LAST_Q, 1., LAST_SEED, **LAST, stretch=2.35, shift=2 ** -1.5); T = ss - (LAST_Q - LAST['cut']) * 2.35; u = np.arange(len(x)) / SR + T; put('creature', wide(x * np.interp(u, [T, T + .5, ss - .02, ss], [.2, 1, 1, 0])[:, None], np.interp(u, [T, ss], [-.7, -.1])), T, 0, 0, 'dead', -14, 'a low breath, coming: theirs, as it learned it', None, False, top=-24)
    def bent(y, s): q = np.cumsum(2 ** (s / 12)); return np.stack([np.interp(q, np.arange(len(y)), y[:, c], right=0.) for c in (0, 1)], 1)
    for j, k in enumerate(PORES):                       # 0 is at the lip: the first to come, and the first to go out
        lives = [(up_ + RISE[j], ta + OUT2[j])] if OUT1[j] is None else [(up_ + RISE[j], ss + OUT1[j]), (fl + BACK[j], ta + OUT2[j])]
        for n, (T, T1) in enumerate(lives):
            d = T1 - T + .05; y = K.pore(k, d + .15, 840 + 20 * n + j, .55) + .5 * K.pore(k - 12, d + .15, 850 + 20 * n + j, .5); q = np.arange(len(y)) / SR; first = 'seven notes come up over the edge, one after another, very near, and faster and faster. It stops; and the pale thing draws them out, from the lip backwards. One holds on, hardly' if j == 0 and n == 0 else None
            if True:                                    # a light that is taken sinks a little as it goes; one that comes back has to climb; and the one that holds on nearly goes
                s = -1.7 * np.clip((q - (T1 - T) + .06) / .10, 0, 1) - (1.7 * np.clip(1 - q / .09, 0, 1) if n else 0); g = np.clip((T1 - T + .035 - q) / .07, 0, 1) ** 1.4; what, cue, top = first or ('it has jerked away, and it gets them back, the farthest first. It tries again, slower; and now it loses them all' if (j, n) == (6, 1) else None), 'comes_up' if first else 'flinches' if (j, n) == (6, 1) else None, -26.5 + .5 * j * (n == 0)
                if OUT1[j] is None: u = q + T; h = np.interp(u, [ss + .22, ss + .44, fl + .04, fl + .30], [0, 1, 1, 0]); g = g * db(-11 * h); s = s - .8 * h
            put('creature', to(bent(y, s) * g[:, None], T, T + d, .002, .01), T, 0, -.10 - .07 * j, 'dead', -15, what, cue, False, top=top)
    def slide(k0, k1, d, p0, p1): q = np.arange(N(d)) / SR / d; e = q * q * (3 - 2 * q); return wide(st(np.sin(TAU * np.cumsum(hz(k0 + (k1 - k0) * e)) / SR) * np.clip(q / .12, 0, 1) * np.clip((1 - q) / .22, 0, 1) ** .7), p0 + (p1 - p0) * e)
    for j, k in enumerate(PORES):                       # what crosses the gap
        for T, d, back, top in ([(ss + LOST1[0] + LOST1[1] * j, LOST1[2], 0, -28), (fl + GOT[0] + GOT[1] * (4 - j), GOT[2], 1, -33)] if j < 5 else []) + [(ta + LOST2[0] + LOST2[1] * j, LOST2[2], 0, -27)]:
            put('creature', slide(K.FLAT, k, d, .42, -.35) if back else slide(k, K.FLAT, d, -.35, .42), T, 0, 0, 'dead', -15, 'and each note slides across, left to right, into the one tone of the wreck' if (j, back) == (0, 0) and T < fl else None, None, False, top=top)
    def air(d, k, p0, p1, w): m = N(d); q = np.linspace(0, 1, m); return wide(filt(np.stack([white(m, k + s) for s in (0, 1)], 1), 110, 900, 1) * (np.clip(q / w, 0, 1) * np.clip((1 - q) / (1 - w), 0, 1) ** 1.8)[:, None], np.linspace(p0, p1, m))      # what moves when it moves. w: when there is most of it
    for (T, d, k, g, p0, p1, w), what, cue in (((fl, .34, 858, -28, -.15, -.45, .14), 'the air it pulls after it', 'flinches'), ((ta - .04, .74, 859, -33, -.45, -.15, .62), 'it leans in', 'tries_again'), ((ga, 1.05, 860, -25, -.1, -.8, .16), 'and the air it leaves', 'goes_away')): put('creature', air(d, k, p0, p1, w), T, 0, 0, 'dead', -14, what, cue, False, top=g)
    put('hits', filt(K.spit(607, .2), None, 4200, 1), LAST_SPIT, 0, .45, 'dead', -9, 'nobody; and what they left there spits once', None, False, top=-38)
def dark_again(): return Q('tries_again') + OUT2[6] + .06, Q('goes_away') - .002                                  # K5: all of them are out, and there is only the wall
def cuts(): return [on('C2') - .002, Q('jaws') + .02, Q('bounce') + .012, Q('slam') - .02, Q('stops_short') + .015, dark_again()[0]]
