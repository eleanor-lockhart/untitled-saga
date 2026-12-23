"""The sound of The shift.   uv run python saga/shift/sound/score.py   -> out/shift/sound/mix.wav, stems/*.wav, and CUES.md beside this file

Every time comes from ../common/clock.py by name: move a cue there, run this again, and its sound has moved. Nothing is sampled.
Who sounds like what: a kept lamp is a harp. What comes looking is an organ and a 60 Hz hum, which sustain because machines do. She is a bell with a tritone in it.
The keeper is a soft electric piano. The tunnel is one falling voice for every ring. What is in the tunnel has no sound of its own: it has the tunnel's, and then it has theirs.
Things leave. The rack is a chord that loses a voice with every lamp; the load is three notes and then two and then none; the sun, the stars, the engine are heard when they stop."""
from base import *
import mind, chase
LEVEL = -18.5; CEIL = -1.7
# What the pictures do between the cues. Read in the builders' film.py; each is counted from a cue, so it moves when the cue does.
STARS = ((0., -.06), (.70, .70), (1., .06), (1.25, .80), (1.45, -.29))                  # window, stars1(): the five first stars, and where they are
MARK = (2.55, 3.93)                                                                     # hands, W4: the mark shrinks (seconds of the shot)
PADS = (.40, .44, .47, .51, .56)                                                        # hands, W4: the heel comes away at once, the finger ends one after another
def ring_on(k): a, b = Q('ring1'), Q('rings_all'); return a + (b - a) * (1 - .835 ** k) / (1 - .835 ** 26)   # tunnel, _on(): each ring gets its light
SLOWING = [(1.05 - (1.1025 - .248 * n) ** .5) / .124 for n in (.5, 1.5, 2.5, 3.5, 4.35)] # cab, T3: when a ring of light goes over the mask
RUN, RUN_IN = 2.4, 1.8                                                                  # tunnel, H5: rings a second; cab, H6: the same, through the window
PORE_GAP = .25                                                                          # lamprey, H3
ROOF = [k * .62 for k in range(4)]                                                      # cab, D3: the picture shakes with each step
ROOF4 = (.34, .70, 1.02)                                                                    # derelict, D4: three steps down the roof, seconds of the shot
DOWN = (0., .48, .78, 1.40, 1.86, 2.28, 2.56, 5.40)                                           # derelict, D4: off with one foot, it lands on the shelf; off with the other, it lands; another step; and they turn round on the spot, two small ones; and at the end one more, away from it
TOUCH = [(A('Y3') + .15, -.2), (A('Y3') + 2.35, .3), (Q('worker_lit'), .45), (A('Y3') + 7.20, .1), (A('Y4') + .85, 0.)]      # yard, Y3: the light arrives: a pod, a drum, somebody at work, the cage of tanks; Y4: and it is on it
HOOK = (3.70, .65)                                                                      # lamps, D8: from `keeper_asks`, the empty hook begins to swing; half a swing, seconds
MARKS = ((1.40, -.35), (4.50, .05))                                                      # tunnel, T2: their light finds the marks, and where
TEETH = (4.4, .09)                                                                      # tunnel, H5: their light falls on its teeth, ring by ring
SHUTTING = (-.26, .041)                                                                 # lamprey, H8: from `swallow`, its rings close one behind the other
SEVEN = ((.14, .03), (.88, .12), (.62, .50, .32, .11, -.13, -.40, -.66))                # lamprey, H8: from `swallow`, the seven come on, and go out of sight round the bend; and where each one is
def going_away(t):
    """derelict, D7, back(): how many times further off they are at second t of the shot"""
    go, even, slow, stop = .9, 3.3, 7.95, 8.9; f = lambda t, a, b: np.where(t <= a, 0., np.where(t >= b, t - (a + b) / 2, (b - a) * (lambda u: u ** 3 - u ** 4 / 2)(np.clip((t - a) / (b - a), 0, 1)))); g = lambda t: f(t, go, even) - f(t, slow, stop); t = np.asarray(t, float); return np.exp(np.log(5200. * .97 / 9.6) * g(t) / g(np.array(stop)))

# ============================================================================================================== the breath
def how(i, k, T, q):
    """(what the breath is like, fader, room, send, low cut) for the k-th breath that begins in shot i"""
    if i == 'W1': return [dict(shake=.12), dict(catch=[(.58, .075)], shake=.25)][k % 2], -9.5, 'room', -21, 0
    if i == 'W2': return [dict(shake=.15), dict(shake=.2, soft=.3, late=.10, catch=[(.70, .05)]), dict(tight=1., wet=0., catch=[(.34, 1., 0.)]), dict(shake=.75, tight=.4, catch=[(.30, .05), (.55, .06)]), dict(sob=3, broken=.7, shake=.6, voice=.4, sigh=.5)][k], (-9.5, -9.5, -12., -10., -12.)[k], 'room', -21, 0
    if i == 'W4': return dict(shake=.2, soft=.2), -10, 'room', -21, 0
    if i in ('L1', 'L2'):
        a, b = Q('keeper_hello') + C.GREET[-1][1] + .08, Q('lets_go'); m = [dict(shake=.1), dict(soft=.2), dict(catch=[(.7, .05)], shake=.2), dict(shake=.2, soft=.1)][k % 4]
        if T < a < T + .4 * q: m = dict(shake=.2, sigh=.5, wet=0., catch=[((a - T) / (.4 * q), T + .4 * q + .1 - a, 0.)])                       # the breath you take before you answer. It stops, and stays stopped till the lamp is let go
        return m, -10 if i == 'L1' else -11, 'lamps', -22, 0
    if i == 'L3': return dict(shake=.4, broken=.3, sigh=.8), -11, 'lamps', -22, 0
    if i in ('Y1', 'Y2', 'Y3', 'Y4'): return dict(soft=.15 + .05 * (k % 3), shake=.08, sigh=.15 * (k % 2)), -9 if i == 'Y4' else -10, 'hull', -20, 0
    if i == 'Y5': return dict(soft=.3), -8.5, 'hull', -20, 0
    if i in ('T1', 'T2'): return dict(soft=.5 + .15 * (k % 3)), -7.5, 'hull', -20, 0
    if i == 'T3': return dict(soft=1., sigh=.3, catch=[(1.42 / (.4 * q), .07, .15)]), -4, 'hull', -18, 0
    if i == 'H1': return (dict(tight=.7, catch=[(.24, .05)], creak=1., voice=.5) if k == 0 else dict(tight=.8, shake=.5, broken=.4)), -11.5, 'hull', -20, 0
    if i == 'H2': return dict(tight=.55, shake=.3 + .1 * (k % 2), sigh=.2 * (k % 2)), -14, 'hull', -20, 0
    if i == 'H3': return dict(tight=.4, shake=.45, catch=[(.6, .06)] if k == 1 else ()), -13.5, 'hull', -20, 0
    if i == 'H4': return dict(tight=.8, shake=.35, creak=.6 * (k == 2)), -11.5, 'hull', -20, 0
    if i == 'H5': return dict(tight=1., shake=.2 + .15 * (k % 3), catch=[(.35, .035)] if k % 3 == 1 else (), voice=(0, .30, 0, 0, .45, 0, .3)[k % 7], creak=.7 * (k % 3 == 0)), -11.5, 'hull', -20, 0
    if i == 'H6': return (LAST if abs(T - LAST_T) < .01 else dict(tight=1., shake=.4)), -9.5, 'hull', -20, 0
    if i == 'C1': return dict(tight=.9, shake=.3, creak=1., sigh=.6, voice=.5), -13.5, 'hull', -20, 0                                      # the first thing they have chosen
    if i in ('C2', 'C3', 'C4'): return dict(tight=1., shake=.2 + .15 * (k % 3), catch=[(.35, .035)] if k % 3 == 1 else (), voice=(.3, 0, .5, 0, .6, .3, 0, .5)[k % 8], sigh=.3), -10.5 if i == 'C3' else -12, 'hull', -20, 0
    if i == 'K1': return dict(tight=1., shake=.5, voice=.4), -13, 'hull', -20, 0
    if i == 'K3': return dict(tight=1., shake=.6, creak=.6, voice=.6), -15, 'hull', -18, 0
    if i == 'K5': return dict(body=0., shake=.5, soft=.2, broken=.5, catch=[((chase.LAST_SPIT + .05 - T) / (.4 * q), .15, 0.)]), -13, 'dead', -11, 380
    if i == 'D3': return dict(body=0., shake=.4, tight=.3, sob=2 if k == 0 else 0, voice=.55 if k == 0 else 0., sigh=.5 if k == 0 else .2), -14.5, 'dead', -9, 380
    if i == 'D4':                                                                                                                            # the last window goes while they are breathing in, and they stop to hear it
        m = dict(body=0., shake=.3, tight=.2, sigh=.2 * (k % 2)); w = Q('windows_out') - .05 - T; return {**m, 'catch': [(w / (.4 * q), .26, 0.)]} if 0 < w < .4 * q else m, -13.5, 'dead', -10.5, 380
    if i == 'D6': return dict(body=0., shake=.25 + .3 * k, soft=.1, broken=.4 if k else 0., sigh=.5 if k else 0., sob=2 if k else 0, voice=.25 if k else 0.), -11.5 if k == 0 else -13.5, 'dead', -10, 380
    return dict(body=0., shake=.15, soft=.3), -7.5, 'dead', -7, 380
def breaths():
    """the clock's breaths, (shot, second, how long, how deep), but for the few that a cut takes hold of, or that somebody means"""
    o = []; bars = [Q(b) for b in chase.BARS]
    for T, q, d in C.breaths():
        i, t = C.shot_at(T + 1e-6)
        if i == 'W2' and T > on('W2.5'): T, q = Q('opens_again') - .05, on('W4') - Q('opens_again') + .05                                     # the stamp leaves a hole; they come up out of it when the eyes open
        elif i == 'W2' and T > Q('flinch') + 1: q = 2.3                                                                                       # quicker in: they are fighting it
        elif T < Q('dark') <= T + q + .01: i, T = 'H6', LAST_T                                                                                      # H6: the flash is on the first half of it, so it is taken after
        elif i == 'C2' and T < Q('engines'): continue                                                                                         # they are holding the one they took at the handle
        elif i == 'C1': T, q = Q('handle_up2') - .42, 1.05                                                                                    # a breath in, and THEN the handle
        elif i == 'C3': continue                                                                                                              # in the chase they breathe with the beat (below)
        elif i == 'K5': T = Q('goes_away') + .75; q = on('D3') + .38 - T                                                                                    # not while it is there
        elif i == 'D7' and T > off('D7.1'): continue                                                                                          # five kilometres away
        o.append((i, T, q, d))
    o.append(('W2', Q('flinch') + .01, .8, .8)); c3 = on('C3'); o += [('C3', T, L, 1.) for T, L in ((c3 + .06, bars[0] - c3 - .1), *[(a, b - a - .02) for a, b in zip(bars, bars[1:])], (bars[-1], .98))]     # and at `flinch` one that stops before it has begun
    return sorted(o, key=lambda b: b[1])
def breathing():
    seen = {}
    for n, (i, T, q, d) in enumerate(breaths()):
        k = seen.get(i, 0); seen[i] = k + 1; m, g, room, send, cut = how(i, k, T, q)
        cut_ = min(abs(T - s[3]) for s in C.SEGS) < .04; x = breath(q, d, LAST_SEED if m is LAST else 900 + 7 * n, **{**dict(late=min(.13, .035 * q + .05) if cut_ else .012, ticks=.7 if cut_ else 1.), **m}); w = 'breath: %.2f s, depth %.2f%s' % (q, d, ' (' + ', '.join(a for a in m if m[a]) + ')')
        if cut: x = filt(x, cut, None, 2)
        if i == 'D7':                                                                                                             # we go away from them, as fast as the camera does
            t = np.arange(len(x)) / SR + T - A('D7'); far = 20 * np.log10(going_away(t)); gone = np.interp(t, [6.4, C.cue('far_hello') - .5], [1, 0]); q_ = np.clip(far / 26, 0, 1)[:, None]; near = x * (1 - q_) + filt(filt(x, None, 1700, 1), 500, None, 1) * 1.4 * q_
            put('breath', near * (db(-.80 * far) * gone)[:, None], T, g, 0, None, 0, w, None, False); put('breath', x * (db(-.42 * far) * gone)[:, None], T, g, 0, room, send, dry=0.); continue
        put('breath', x, T, g, 0, room, send, w, None, False)

# ============================================================================================================== W: the platform
def window():
    T0, T1 = A('W1'), A('L1'); n = T1 - T0; x = K.ventilator(n + .6, 21, 43., 1.9, .35); back = [k for name, v in (('M1.1', .34), ('M2.1', .17), ('M3', .08)) for k in ((off(name) + .02, 0), (off(name) + .85, v), (off(name) + 1.0, v))]
    e = line(len(x), (0, 0), (2.4, 1), (9.5, .85), (10.5, .6), (Q('lids'), .55), *back, (on('W2.5'), 0), (Q('opens_again') + .5, .03), (on('W4') + .6, .5), (n - 1, .5), (n + .6, 0))          # every time they come back there is less of the room; after the last there is none
    put('places', filt(x, None, 1700, 1) * e[:, None], T0, -40, 0, 'room', -6, 'the platform: a big quiet room, a ventilator two walls away', 'light_up', False)
    gone = Q('sun_gone'); m = N(gone + 1.0 - T0); t = np.arange(m) / SR; sun = np.stack([sum(a * np.sin(TAU * hz(k) * t * (1 + s * .0011) + s + c) for k, a in ((50, 1.), (57, .8), (62, .5), (66, .32), (69, .22)) for s in (-1, 1)) for c in (0., .7)], 1) * (1 + .1 * np.sin(TAU * t / 3.1))[:, None]
    put('places', sun * line(m, (.3, 0), (2.4, 1), (gone - T0 - .7, 1), (gone - T0 + .15, 0))[:, None], T0, -39, .15, 'room', -9, 'the sun: a warm fifth that nobody notices till it goes', 'sun_gone', False)
    put('places', K.iron_far(5, 196., 5), T0 + 2.3, -35, -.6, 'far', 2, 'far-off metal'); put('places', K.iron_far(9, 147., 5), T0 + 8.1, -39, -.7, 'far', 3, 'far-off metal, further')
    # the stars
    a, b = Q('first_star'), Q('stars_full'); r = rng(5); scale = [98, 101, 103, 105, 108, 110, 113]; first = [98, 105, 103, 110, 101]
    for j, ((dt, p), m) in enumerate(zip(STARS, first)): put('notes', K.star(m, 3.4, 40 + j), a + dt, -27 if j == 0 else -31, p, 'room', -2, 'the first star: one very high glass note' if j == 0 else 'the second, the third' if j == 1 else None, 'first_star' if j == 0 else None, j == 0)
    k = 15
    for j in range(k): T = a + 1.9 + (b - a - 1.9) * (j / (k - 1)) ** .72; put('notes', K.star(int(r.choice(scale)) if j < k - 1 else 98, 2.8, 60 + j), T, -34 - 3 * r.random(), r.uniform(-.8, .8), 'room', -1, 'all of them' if j == k - 1 else None, 'stars_full' if j == k - 1 else None, False)
    d = Q('lids') - b + 1.05; n = N(d); t = np.arange(n) / SR; x = np.stack([sum(np.sin(TAU * hz(m) * (1 + .0009 * (2 * c - 1)) * t + m) * (.5 + .5 * wander(n, 1.7, 900 + m + c)) for m in scale[:6]) for c in (0, 1)], 1); put('notes', x * line(n, (0, 0), (1.4, 1), (d - 1., .7), (d, .7))[:, None], b - 1., -52, 0, 'room', -3, 'they stay: a shimmer you could miss, until the first flash takes it', None, False)
    for j, (dt, p) in enumerate(((.7, -.3), (1.75, .3))): put('notes', K.star((105, 101, 98)[j], 2.6, 80 + j), A('W2') + dt, -36, p, 'room', -2, 'a star, in the lens' if j == 0 else None, None, False)
    put('places', K.cloth(.8, 31), Q('head_lifts') + .05, -34, -.15, 'room', -14, 'the cowl moves', 'head_lifts', False); put('places', K.cloth(.35, 32, 600, 4200, 2), Q('flinch') + .02, -33, -.1, 'room', -18, 'a start', 'flinch', False); put('places', K.cloth(.8, 33), Q('squeeze') - .05, -36, -.1, 'room', -18, 'the head goes down', 'squeeze', False)
    # the shift
    for cue, p, g in (('shift_light', -.45, -23), ('shift_light2', .1, -21)):
        put('hits', K.iron_far(77, 311., 3.2), Q(cue), g, p, 'far', -3, 'the shift: an iron rail struck, far down the dock', cue); m = N(1.3); x = filt(white(m, 88), 220, 1400, 1) * np.hanning(m) ** 2; put('places', pan2(peak1(x), np.linspace(-.9, .9, m)), Q(cue) + .27 - .65, -34, 0, 'room', -6, 'the light goes over' if cue == 'shift_light' else None, None, False)
    h = Q('hand_leaves'); put('places', K.scrape(PADS[0] + .06, 61, 700, 2600, 45, .15), h, 0, .3, 'room', -14, 'skin coming off cold glass', 'hand_leaves', top=-33)
    for j, dt in enumerate(PADS): put('places', K.glint(88 + 2 * (j % 3), 62 + j, .05) + .0, h + dt, 0, .3 + .04 * j, 'room', -16, 'the finger ends, one after another' if j == 0 else None, None, False, top=-42)
    T = h + .4; m0, m1 = A('W4') + MARK[0] - T, A('W4') + MARK[1] - T; m = N(m1); f = hz(98) * 2 ** (np.interp(np.arange(m) / SR, [0, m0, m1], [0, 0, 4]) / 12); put('notes', np.sin(TAU * np.cumsum(f) / SR) * line(m, (0, 0), (.3, 1), (m0, .8), (m1, 0)) ** 1.5, T, -40, .35, 'room', -4, 'the mark of the hand: a thread of the first star, shrinking to nothing', None, False)

# ============================================================================================================== L: the lamp room
def hello(T, g, room, send, cue, p=.15):
    for j, ((a, b), m) in enumerate(zip(C.GREET, HELLO)):
        put('hits', K.shutter(j), T + a, g + 1, p, room, send - 2, 'the keeper\'s iron shutter' if j == 0 else None, cue if j == 0 else None); put('notes', K.keeper_tone(m, b - a), T + a, g, p, room, send, 'the hello: %s' % ('short', 'short', 'long')[j], cue if j == 0 else None); put('hits', K.shutter(j, True), T + b, g - 3, p, room, send - 2)
def fan(T0, T1, *ks):
    """the lamp room's ventilator; ks: (film second, how much)"""
    x = K.ventilator(T1 - T0, 22, 51., 1.13, .5); put('places', x * line(len(x), *[(T - T0, v) for T, v in ks])[:, None], T0, -35.5, 0, 'lamps', -8, 'the lamp room\'s ventilator', None, False)
def lamps():
    T0, T1 = A('L1'), A('Y1'); kh, lg = Q('keeper_hello'), Q('lets_go'); he = kh + C.GREET[-1][1]
    fan(T0, T1 + .3, (T0, 0), (T0 + .25, 1), *[(Q('take%d' % j) + d, 1.03 - .05 * j - .05 * (d > 0)) for j in range(1, 7) for d in (0, .3)], (Q('last_one'), .66), (kh - .2, .5), (kh + 1.2, .22), (he + .1, .05), (lg - .05, .05), (lg + 1.4, .42), (Q('hood_down'), .42), (Q('half_word') - .1, .06), (Q('hood_up'), .05), (Q('hood_up') + 1., .42), (T1 - .5, .42), (T1 + .3, 0))
    hooks = (-1.02, -1.34, -1.02, -.66, -.42, -.06)
    # the rack hums: one very quiet voice for every lamp that is going to go, and one that is not
    r = rng(3); names = ['take%d' % j for j in range(1, 7)]
    for j, m in enumerate((*TAKES, OURS)):
        e = Q(names[j]) if j < 6 else Q('both_hold') - .4; n = N(e + .30 - T0); t = np.arange(n) / SR; x = np.stack([np.sin(TAU * hz(m) * t * (1 + .0008 * (2 * c - 1)) + c) + .5 * np.sin(TAU * hz(m - 12) * t + c) for c in (0, 1)], 1) * (.8 + .2 * wander(n, 1.3, 260 + j))[:, None]; D.lay('notes', x, T0, [(T0, -60), (T0 + .35, -37), (e, -36.5 if j < 6 else -39), (e + .28, -72)], hooks[j] * .55 if j < 6 else .35, 'lamps', -8, 'the rack: a held voice for every lamp, and each stops when its lamp is taken' if j == 0 else None)
    two_ = (0, 1, 1, 1, 1, 1); away = (2.35, 2.55, 2.30, 2.05, 1.75, 1.30)                        # lamps, SHIFT: where each one stops, whether they take two, how long they need to get out
    for j, c in enumerate(names):
        T = Q(c); p = hooks[j] * .55; k = 200 + 10 * j; put('hits', K.scrape(.14, k, 1500, 5200, 80, .85), T - .13, -27, p, 'lamps', -10); put('hits', K.clink(k + 1, 1500 - 60 * j, .5), T, -16, p, 'lamps', -8, 'iron off iron', c)
        if two_[j]: put('hits', K.clink(k + 2, 1720 - 60 * j, .4), T + .10, -21, p + .06, 'lamps', -8)
        put('notes', K.lamp_chime(TAKES[j], 2.4, j), T + .004, -20.5, p, 'lamps', -6, 'its chime, a step lower than the one before', c); put('places', K.cloth(1.7, k + 3), T - .8, -31, p, 'lamps', -10, 'heavy clothes' if j == 0 else None, None, False)
        for s, dt in enumerate((-1.18, -.62, .52, 1.0, 1.48, 1.96)):
            if dt < away[j]: where = np.interp(dt, [-1.25, -.4, .26, away[j]], [-1., p, p + .06, 1.]); put('places', K.boot(k + 4 + s, 'iron', r.uniform(.8, 1)), T + dt + r.uniform(-.03, .03), -25.5 - 3 * r.random() - (2 if j < 3 else 0), where, 'lamps', -7, 'boots, in from the left and out to the right' if j == 0 and s == 0 else None, None, False)
    for s in range(3): put('places', K.boot(300 + s), Q('last_one') + .5 * s - .1, -31 - 4 * s, .75 + .08 * s, 'lamps', -2, 'the last of them, in the passage' if s == 0 else None, 'last_one', False)
    # two hands and a lamp
    bh = Q('both_hold'); put('places', K.cloth(.9, 239), A('L2') + .5, -33, .1, 'lamps', -12, 'an arm held out', None, False); put('hits', K.clink(7, 1500, .3, .5), bh - .36, -25, 0, 'lamps', -10, 'their hand on the ring'); put('hits', K.clink(8, 1250, .35, .5), bh, -19, .05, 'lamps', -10, 'nobody lets go: the ring takes the strain', 'both_hold')
    hello(kh, -19.5, 'lamps', -9, 'keeper_hello'); put('hits', K.clink(12, 1400, .4, .3), lg, -18, 0, 'lamps', -10, 'the ring slips free', 'lets_go'); put('notes', K.lamp_chime(OURS, 2.8, 9), lg + .004, -20.5, 0, 'lamps', -8, 'their own lamp: D', 'lets_go'); put('places', K.cloth(.9, 240), lg + .25, -33, -.2, 'lamps', -12, None, None, False)
    # they begin to answer. The lamp is shut, for the dark before a word; one short; shut; and where the second one should be there is a hole, and as long again. Then the hood goes up, and that is not a word
    a, b, hs, hu = Q('hood_down'), Q('half_word'), Q('hood_stops'), Q('hood_up'); put('hits', K.scrape(.25, 250, 1200, 5200, 50, .8), a, 0, 0, 'lamps', -14, 'their hood, down', 'hood_down', False, top=-31); put('hits', K.clink(14, 1300, .12, .7), a + .25, 0, 0, 'lamps', -12, 'it is shut', None, False, top=-27)
    put('hits', K.clink(15, 1650, .07, .5), b, 0, 0, 'lamps', -16, top=-31); x = V.harp(HELLO[0], 2.4)[:N(hs - b)]; put('notes', x * line(len(x), (0, 1), (hs - b - .035, 1), (hs - b - .002, 0)), b, 0, 0, 'lamps', -21, 'their lamp says the first short one: the harp, A, and a hand on the string', 'half_word', top=-19); put('hits', K.clink(14, 1300, .12, .7), hs, 0, 0, 'lamps', -21, 'shut', 'hood_stops', top=-27)
    put('hits', K.scrape(.55, 251, 1000, 4200, 30, .55), hu, 0, 0, 'lamps', -14, 'the hood goes up, slowly. It is not a word', 'hood_up', False, top=-34); put('hits', K.clink(16, 1500, .10, .7), hu + .55, 0, 0, 'lamps', -14, top=-36)
    w = Q('turns_away'); put('places', K.cloth(1.1, 242), w - .05, -29, -.1, 'lamps', -10, 'they turn', 'turns_away', False)
    for s, dt in enumerate((.45, .86, 1.29, 1.70, 2.12)): put('places', K.boot(320 + s, 'iron'), w + dt, -24 - 2.0 * s, .1 + .18 * s, 'lamps', -7 + 1.5 * s, 'their boots, going' if s == 0 else None, None, False)
    k0, k1 = w + .15, Q('keeper_dims'); n = N(k1 - k0 + .8); t = np.arange(n) / SR; x = (np.sin(TAU * hz(62) * t) + .75 * np.sin(TAU * hz(74) * t) + .12 * np.sin(TAU * hz(86) * t)) * (1 + .06 * np.sin(TAU * 4.6 * t)); put('notes', x * line(n, (0, 0), (.80, 1), (k1 - k0, 1), (k1 - k0 + .66, 0)), k0, 0, -.35, 'lamps', -4, 'behind them the keeper\'s light is still on: a thread of their long note', None, False, top=-34); put('hits', K.shutter(3, True), k1, -14, -.35, 'lamps', -5, 'and then it is not', 'keeper_dims')

# ============================================================================================================== Y: the yard, from inside the tug
def yard():
    T0, T1 = A('Y1'), A('V1'); n = T1 - T0; m = N(n); L = lambda *ks: line(m, *[(T - T0, v) for T, v in ks]); y3, y4, y5, ls, es, gr, li_ = A('Y3'), A('Y4'), A('Y5'), Q('last_star'), Q('eyes_shut'), Q('grip'), Q('lamp_in')
    f = L((T0, 44), (y3 - .8, 45), (y3 + 1.5, 56), (y4, 54), (gr - .5, 47), (Q('tank3') + .5, 47), (y5 + .5, 54), (ls, 60), (A('T1') + 1, 47), (es, 43)); load = L((T0, 0), (y3 - .5, .05), (y3 + 1, .35), (y4 + 1, .15), (gr - .5, .02), (y5, .3), (ls, .2), (A('T1') + 1, .05), (es, 0))
    g = L((T0, 0), (T0 + .9, .36), (li_, .36), (li_ + .6, .44), (Q('handle_up'), .42), (Q('hood_open') + .5, .60), (y3 + 1, .72), (y4 + 1.5, .50), (gr, .36), (y5, .54), (y5 + 4, .60), (ls - .45, 0), (A('T1') + .2, 0), (A('T1') + 3, .26), (A('T3') - .3, .24), (A('T3') + .3, .40), (es, .30), (es + 1.5, 0)); x = K.engine(n, 401, f, .60, load)
    a, b = int((y5 - T0) * SR), int((ls - T0) * SR); seg = x[a:b].copy(); u = np.linspace(0, 1, b - a)[:, None]; thin = filt(filt(seg, 520, None), None, 1500); x[a:b] = seg * (1 - u) ** 1.4 + thin * 1.8 * u * (1 - u ** 4)                                 # drawn in, and thin
    put('places', x * g[:, None], T0, -29, 0, 'hull', -14, 'the tug from inside: a hum with gravel in it', None, False); r = rng(8)
    for T, gg in [(T0 + .9, -26), (y3 + 1.1, -24), (y3 + 7.9, -27), (y4 + .3, -25), (y5 + 1.3, -28), (A('T1') + 5.6, -33), (A('T2') + 3.1, -33)]: put('hits', K.hull_thump(int(T * 7)), T, gg, r.uniform(-.5, .5), 'hull', -6, 'a thump through the hull', None, False)
    for s, dt in enumerate((3.25, 3.75)): put('places', K.boot(400 + s, 'hull'), T0 + dt, -20 - s, .1 - .2 * s, 'hull', -5, 'one step, over our heads: magnet boots on the roof' if s == 0 else None, None, False)
    li = Q('lamp_in'); put('hits', K.clink(21, 1150, .7, .4), li, -17, .05, 'hull', -6, 'the small lamp is set inside the big one', 'lamp_in'); d = 5.; t = tt(d); x = np.stack([sum(a_ * np.sin(TAU * hz(k) * t * (1 + .0012 * s) + s + c) for k, a_ in ((50, .5), (62, 1.), (69, .4), (74, .7), (81, .22)) for s in (-1, 1)) for c in (0., .8)], 1)
    put('notes', x * line(len(x), (0, 0), (.7, 1), (2.4, .8), (5., 0))[:, None], li, -32, 0, 'hull', -6, 'the drum fills with light, and hums D', 'lamp_in', False); put('notes', V.harp(OURS, 2.4), li + .004, -22, 0, 'hull', -6, 'their lamp\'s string', 'lamp_in')
    hu, ho = Q('handle_up'), Q('hood_open'); put('hits', K.cloth(.3, 34, 300, 2600, 3), hu - .34, -25, .3, 'hull', -10, 'a wrapped hand takes the handle', None, False); put('hits', K.clink(35, 760, .14, .8), hu - .15, -25, .3, 'hull', -10); put('hits', K.ratchet(.30, 31, 7), hu, -15, .3, 'hull', -8, 'up: cable and ratchet', 'handle_up'); put('hits', K.clink(36, 540, .3, .7), hu + .30, -18, .3, 'hull', -7, 'the end of its travel')
    put('hits', K.scrape(.32, 37, 900, 4600, 60, .3), ho - .04, -22, 0, 'hull', -6, 'the slats of the big lamp', 'hood_open', False); put('hits', K.clink(23, 620, .5, .6), ho, -16, 0, 'hull', -6, 'iron, open', 'hood_open'); put('notes', V.harp(62, 3), ho, 0, 0, 'hull', -6, 'the lamp is open: harp, D and D, as when she opened hers in Found', 'hood_open', top=-21); put('notes', V.harp(50, 3), ho, 0, 0, 'hull', -6, top=-23)
    for j, ((T, p), k) in enumerate(zip(TOUCH, FIGURE)):
        put('notes', V.harp(k, 3.2), T, 0, p, 'hull', -3, 'the light finds a container: a harp note. The five of them are her lamp\'s figure, five times as slow' if j == 0 else 'and this one is a person' if j == 2 else None, 'worker_lit' if j == 2 else None, False, top=-23 if j == 2 else -21.5); put('notes', V.harp(k - 12, 3.2), T, 0, p, 'hull', -3, top=-30 if j == 2 else -28)
        if j: put('hits', K.puff(38 + j, .55), T - 1.15, -28, -p, 'hull', -6, 'a little gas, to turn her' if j == 1 else None, None, False)
    # they say hello. The keeper's word in a smaller voice, from across the dark; and the light has gone on before the long one is over
    wh, bl = Q('worker_hello'), Q('beam_leaves')
    for j, ((a, b), m) in enumerate(zip(C.GREET, HELLO)):
        x = filt(K.keeper_tone(m + 12, b - a), 450, 4500, 1); q = np.arange(len(x)) / SR + wh + a; put('notes', x * np.interp(q, [bl, bl + .4], [1., .5]), wh + a, 0, .45, 'hull', -2, 'somebody else at work says the hello: short, short, long' if j == 0 else None, 'worker_hello' if j == 0 else None, top=-24.5)
    d = gr - y4 - .45; put('hits', K.servo(d, 35), y4 + .5, -31.5, 0, 'hull', -6, 'the arms come round', None, False); put('hits', K.grip(), gr, 0, 0, 'hull', -5, 'they close on the load: big and dull', 'grip', top=-16.5)
    # three notes: on, and on, and on. They stay on, under everything, until something puts them out
    for j, k in enumerate(TANKS):
        T = Q('tank%d' % (j + 1)); x = K.tank(k, A('V1') - T, j); t = np.arange(len(x)) / SR + T; e = np.interp(t, [T, T + 1., y4 + 5.4, y5 + 3, ls - .6, ls - .1, A('T1') + 1, A('T1') + 4, A('T3'), es, es + 1.5], [1, .8, .65, .5, .12, 0, 0, .28, .26, .18, 0]); put('notes', x * e[:, None], T, 0, (-.25, .0, .25)[j], 'hull', -5, 'a tank comes on, and stays on: %s' % ('D', 'F sharp', 'A')[j], 'tank%d' % (j + 1), top=-24.5)
    # the hole in the stars
    d = ls - y5 - .5; x = sum(K.bowed(k, d, 500 + j) * a for j, (k, a) in enumerate(zip(HOLE, (1., .45)))); put('creature', x * line(len(x), (0, 0), (1.5, .35), (6., .95), (6.89, 1), (6.93, .60), (7.24, .60), (7.28, .32), (7.54, .32), (7.58, .15), (7.88, .15), (7.93, 0), (d, 0))[:, None], y5 + .5, -30, .2, 'tunnel', -10, 'the thin blue ring round the hole: glass, bowed', None, False)
    r = rng(5); k = 13; scale = [101, 103, 105, 108, 110, 113]; stars = [int(q) for q in r.choice(scale, k - 1)] + [98]
    for j, q in enumerate(stars): T = y5 + 1.6 + (ls - y5 - 1.6) * (j / (k - 1)) ** .62; x = K.star(q, 1.6, 40 + j)[::-1]; x = x * line(len(x), (0, 0), (1.56, 1), (1.6, 0)); put('notes', x, T - 1.6, -33 if j < k - 1 else -28, r.uniform(-.8, .8) * (1 - j / k), 'room', -16, 'the stars go out: each note backwards, and shut' if j == 0 else 'the last star: the note of the first one' if j == k - 1 else None, 'last_star' if j == k - 1 else None, False)

# ============================================================================================================== T and H: the tunnel
def ring_by(T, g, k, d=1.5, p=0., what=None, cue=None, top=None):
    """a ring going past: air, and nothing in it"""
    n = N(d); u = np.linspace(-1, 1, n); e = np.exp(-(u / .34) ** 2) * (1 - np.abs(u) ** 6); x = np.stack([filt(white(n, k + s), 130, 620, 1) + .18 * filt(white(n, k + 5 + s), 620, 2400, 1) for s in (0, 1)], 1) * e[:, None]; put('creature', peak1(x), T - d / 2, g, p, 'tunnel', -5, what, cue, False, top=top)
def tunnel():
    T0, T1 = Q('ring1') - .3, A('V1') + 2.4; m = N(T1 - T0); t = np.arange(m) / SR + T0; ra, es, t2, t3, v1 = Q('rings_all'), Q('eyes_shut'), A('T2'), A('T3'), A('V1'); rate = np.interp(t, [T0, t2, t3, v1], [.080, .080, .066, .034]); x = falling(np.cumsum(rate) / SR)
    # T1: a voice for every ring. The first ring has the highest; the next one the octave under it, and the next; it goes down like something dropped in a well, faster and faster, until it is one sound that has always been there
    V_ = {k: falling(np.cumsum(rate) / SR, voices=(k,)) for k in range(7)}; x = sum(V_.values()); a, b = N(ra - T0), N(t3 - T0); x0 = 10 ** (-K.lufs(x[a:b]) / 20); order = (5, 4, 3, 2, 1); g = {k: np.interp(t, [ring_on(8), ra + .4], [0, 1]) for k in range(7)}
    for j in range(16):
        k = order[j % 5]; u = t - ring_on(j) + .05; i = N(ring_on(j) - T0); own = 10 ** (-K.top400(V_[k][i:i + N(1.)]) / 20) / x0; bloom = np.clip(u / .16, 0, 1) ** 1.5 * np.where(u < .16, 1, .30 + .70 * np.exp(-np.maximum(u - .16, 0) / .55)); g[k] = np.maximum(g[k], bloom * np.interp(t, [ring_on(9), ra + .4], [1, 0]) * own * db(-1.5 - .35 * j))
    x = sum(V_[k] * g[k][:, None] for k in V_) * x0; e = db(np.interp(t, [T0, ra, t2, t2 + 2, t3 - 2., t3 - .6, es, v1, v1 + 1.5, T1 - .1], [-25, -25, -25, -25.5, -25.5, -28.5, -28.5, -31, -41, -70]) - D.out)
    # rings going by: T2 slow and even, T3 as they cross the mask, slower and slower
    by = [t2 + .6 + 1.9 * k for k in range(4)] + [C.T('T3', s) for s in SLOWING]; sw = np.interp(t, [ra, ra + 2], [1, .78])
    for T in by: sw += .62 * np.exp(-((t - T) / .45) ** 2)
    x = x * (e * sw)[:, None]; dull = filt(x, None, 520, 1); q = np.interp(t, [t3 - .1, t3 + .2, es, es + 1.4, v1 + 1.5], [0, .55, .55, .85, 1])[:, None]; x = x * (1 - q) + dull * q
    put('creature', x, T0, 0, 0, 'tunnel', -12, 'the tunnel: voices falling for ever. In T1 each ring that is lit brings the next voice, an octave down', 'ring1', False)
    for k in range(9): ring_by(ring_on(k) + .12, -35 - .6 * k, 600 + 2 * k, 1.3 * .94 ** k, (.3, .1, -.1)[k % 3], 'a ring' if k == 0 else None, 'ring1' if k == 0 else None)
    ring_by(ra, -34, 630, 1.8, 0, 'all of them', 'rings_all')
    for j, T in enumerate(by): ring_by(T, -32 if T < t3 else -36, 640 + 2 * j, 1.7 if T < t3 else 2.0, 0, 'a ring goes by, and another' if j == 0 else None)
    for (dt, p), k in zip(MARKS, (PORES[6], PORES[4])): put('creature', K.pore(k, 2.6, int(dt * 10), .1), t2 + dt, 0, p, 'tunnel', -4, 'their light finds a mark on the wall: a note that will come back' if dt < 3 else 'and another', None, False, top=-34)
    # the loose one: one voice, turning. They go through it
    a, b = t2 + 1., t3; n = N(b - a); u = np.arange(n) / SR; turn = (.5 + .5 * np.sin(TAU * .42 * u + .5 * np.sin(TAU * .42 * u))) ** 1.3; x = falling(.09 * u + .35, 330., .55, seed=9) * (.15 + .85 * turn)[:, None]; pa = .5 * np.sin(TAU * .42 * u); D.lay('creature', x * np.c_[1 - .5 * pa, 1 + .5 * pa], a, [(a, -46), (a + 2, -35), (b - 1.2, -31), (b - .12, -29), (b, -60)], .45, 'tunnel', -8, 'one ring has come loose, and turns: a single voice that comes and goes')
def hunt():
    """H1 to H6. A shock; then nearly still; then up, and up, and cut"""
    aw, rm, dk, td, po, h2, h3, h4, h5, h6, mo, vr, gb, hd = Q('awake'), Q('ring_moves'), Q('dark'), Q('tank_dies'), Q('pores'), A('H2'), A('H3'), A('H4'), A('H5'), A('H6'), Q('mouth'), Q('veer'), Q('grab'), Q('handle_down'); lay = D.lay; m = N(dk - aw + .02); u = np.arange(m) / SR; L = lambda *ks: line(m, *[(T - aw, v) for T, v in ks])
    # the tug
    f = L((aw, 50), (h2, 50), (h3, 47), (h4, 50), (vr, 55), (vr + .6, 88), (h5 + 4, 94), (h6, 90), (dk, 84)); load = L((aw, .35), (h2 + 1, .2), (h3, .08), (h4 + 1, .3), (vr, .4), (vr + .5, 1), (dk, 1))
    lay('places', K.engine(m / SR, 402, f, .75, load), aw, [(aw, -23), (aw + .8, -25), (h2, -28), (td - .5, -30), (td + .3, -44), (td + 1.3, -31), (h3 + 1, -32), (rm, -33), (rm + .5, -45), (h4, -40), (h4 + 1.5, -34), (vr, -29), (vr + .35, -20), (h5 + .4, -22), (h5 + 3.9, -22), (h5 + 4.4, -26), (h5 + 5.3, -26), (h5 + 5.9, -21), (h6 - .02, -21), (h6 + .04, -18.5), (gb, -19), (gb + .25, -23), (hd, -21), (dk, -17)], 0, 'hull', -14, 'the tug, rough now', 'awake')
    # the tunnel, wrong: its voices stand still, and beat
    x = np.zeros((m, 2))
    for j, (k, c, be, a) in enumerate(((38, 0, 1.3, .7), (45, 31, 2.1, .8), (51, -18, 3.2, .8), (56, 12, 1.7, .8), (62, 40, 4.3, .7), (68, -25, 2.6, .5))):
        fr = hz(k + c / 100)
        for s in (0, 1): x[:, s] += a * (np.sin(TAU * fr * u + j) + np.sin(TAU * (fr + be) * u + s) + .4 * np.sin(TAU * 2 * fr * u + 1) + .35 * np.sin(TAU * (2 * fr + be * 1.5) * u) + .15 * np.sin(TAU * 3 * fr * u + 2))
    lay('creature', x, aw, [(aw, -22), (aw + 1.2, -24), (h2 + .5, -28), (td - .7, -28), (td + .3, -40), (td + 1.5, -29), (rm - .04, -26.5), (rm + .12, -72), (dk, -72)], 0, 'tunnel', -15, 'the tunnel, wrong: its voices stand still and beat against each other. At `ring_moves` they stop', 'ring_moves')
    # and one of them goes on: the loose voice of T2. It does not fall behind
    rate = L((aw, .11), (rm, .11), (rm + 3, .13), (h4, .12), (h5, .22), (dk, .36)); tr = L((aw, .5), (rm, .5), (rm + 2, .72), (h4, .8), (vr, 1.0), (h5 + 4, 1.25), (h6, 1.5), (dk, 2.6)); ph = np.cumsum(tr) / SR; am = (.5 + .5 * np.sin(TAU * ph + .5 * np.sin(TAU * ph))) ** 1.3
    x = falling(np.cumsum(rate) / SR + .2, 340., .6, seed=9, bright=1.5) * (.30 + .70 * am)[:, None]; pp = L((aw, .5), (h2 + 2, .4), (td - .6, -.7), (td + 1.3, .8), (on('H3') - .02, .6), (on('H3') + .02, -.12), (on('H4') - .02, -.12), (on('H4') + .02, 0), (h5 - .02, 0), (h5 + .02, -.5), (h5 + 5, -.45), (h6 - .02, -.8), (h6 + .02, -.6), (dk, 0)); x = x * np.c_[np.cos((pp + 1) * np.pi / 4), np.sin((pp + 1) * np.pi / 4)] * 1.4142
    lay('creature', x, aw, [(aw, -38), (h2 + 1, -34), (td, -30), (td + 1.5, -31), (rm, -29), (rm + .5, -25), (po - .1, -20.5), (po + .5, -26), (h4, -34), (mo, -30), (vr, -24), (h5, -23), (h5 + 3.7, -21), (h5 + 4.35, -17), (h5 + 5.3, -17), (h5 + 5.8, -20), (h6, -20.5), (gb + .2, -22), (hd - .1, -20), (dk, -14)], 0, 'tunnel', -12, 'one of them goes on: the loose voice of T2. It turns, and it keeps up', 'ring_moves')
    ring_by(h2 + 3.0, 0, 702, 1.8, -.4, top=-27); ring_by(h2 + 7.2, 0, 704, 2.0, .2, top=-29)
    x = filt(np.stack([.7 * white(N(3.), 711) + .7 * white(N(3.), 712 + s) for s in (0, 1)], 1), 90, 520, 1); n = len(x); w = np.linspace(-1, 1, n); x = x * (np.exp(-(w / .40) ** 2) * (1 - np.abs(w) ** 6))[:, None]; p = np.linspace(-.8, .8, n); put('creature', x * np.c_[np.cos((p + 1) * np.pi / 4), np.sin((p + 1) * np.pi / 4)], td + .35 - 1.5, 0, 0, 'tunnel', -8, 'something the width of a ring goes across between us and them, and takes everything of theirs with it as it passes', 'tank_dies', False, top=-20)
    for j, k in enumerate(TANKS):                                                                                                       # three notes. Two of them come out on the other side
        T = aw + .2; x = K.tank(k, (td + .2 if j == 1 else dk) - T, j); ks = [(T, -60), (T + .9, -31), (h2 + 1, -29), (td - .5, -28.5), (td + .1, -72), (td + .2, -72)] if j == 1 else [(T, -60), (T + .9, -31), (h2 + 1, -29), (td - .5, -28.5), (td + .35, -46), (td + 1.4, -29), (h3 + 1, -31), (rm + .5, -33), (h4, -36), (vr, -30), (h5, -32), (h6, -34), (dk, -34)]; lay('notes', x, T, ks, (-.25, 0, .25)[j], 'hull', -5, ('the load: the D is there again', 'the F sharp is not', 'the load: the A is there again')[j], 'tank_dies' if j == 1 else None)
    for j, k in enumerate(PORES): T = po + PORE_GAP * j; put('creature', K.pore(k, max(2.2, h4 + .5 - T), 720 + j), T, 0, -.1, 'tunnel', -6, 'seven lights, seven even steps down, in the glass of the hole in the stars' if j == 0 else None, 'pores' if j == 0 else None, j == 0, top=-23.5 - .25 * j)
    # H3: a lump goes along it, away from its head. The note that went out in H2 is in there
    a, b = h3 + 2.9, h3 + 5.5; n = N(b - a); w_ = np.arange(n) / SR; ph = TAU * np.cumsum(hz(TANKS[1] + np.interp(w_, [0, 1.5, b - a], [0, -.1, -1.4]))) / SR; x = np.stack([(np.sin(ph * (1 + .0006 * s)) + .35 * np.sin(2 * ph + .4 * s) + .15 * np.sin(3 * ph + 1)) * (.75 + .25 * np.sin(TAU * 1.9 * w_ + .4 * s)) for s in (-1, 1)], 1); lay('creature', filt(x, None, 480, 2), a, [(a, -60), (a + .9, -33), (b - .8, -33), (b, -60)], -.12, 'tunnel', -4, 'something goes down it: the F sharp that went out, from inside')
    # H4: the way out. It sounds like the way in, and there are stars in it. They go out behind its teeth
    for j, (dt, k, p) in enumerate(((.54, 98, .1), (.76, 105, -.3), (.98, 101, .35), (1.20, 103, -.1))): x = K.star(k, 2.6, 90 + j); put('notes', x * line(len(x), (1.5 - dt, 1), (2.35 - dt, 0)), h4 + dt, 0, p, 'room', -4, 'the way out, and there are stars in it: the first one of all, and three more' if j == 0 else None, None, False, top=-28)
    for j, k in enumerate(PORES): put('creature', K.glint(k + 12, 95 + j), h4 + 1.35 + .10 * j, 0, -.5 + .17 * j, 'tunnel', -8, 'their light catches on the edges of it: seven' if j == 0 else None, None, False, top=-29)
    d = vr - h4 + .12; n = N(d); w_ = np.arange(n) / SR + h4; be = np.interp(w_, [h4, mo, mo + .45, mo + 1.3, mo + 1.75, vr + .1], [0, 0, -.7, -2.9, -3.4, -2.2]); x = np.zeros((n, 2))
    for j, (k, a) in enumerate(((62, .55), (69, .55), (74, .35), (86, 1.), (93, .45))):
        fr = hz(k + be * (1 if j != 1 else 1.4))
        for s in (0, 1): w = TAU * np.cumsum(fr * (1 + .0009 * (2 * s - 1))) / SR; x[:, s] += a * (np.sin(w) + .15 * np.sin(2 * w + 1) + .05 * np.sin(2.76 * w)) * (1 + .16 * np.sin(TAU * 5.1 * w_ + j + s))
    lay('creature', x, h4, [(on('H4') - .03, -60), (on('H4') + .12, -32), (on('H4') + .45, -27.5), (mo, -26), (mo + 1.75, -22), (vr - .02, -19.5), (vr + .1, -72)], 0, 'tunnel', -10, 'the hole again, as in Y5. Then it closes a little, and all of it bends down', 'mouth'); ring_by(mo + 1.15, 0, 730, 2.6, 0, 'the mouth: a ring that closes', 'mouth', top=-20)
    # veer
    put('hits', K.grip(5), vr, 0, -.2, 'hull', -6, 'the tug thrown over', 'veer', top=-12.5); put('hits', K.crunch(.35, 36, 90, 60), vr + .03, 0, .3, 'hull', -6, 'she does not like it', None, False, top=-20)
    for j in range(5): put('hits', K.clink(40 + j, 700 + 140 * j, .3, .5), vr + .14 + .13 * j, 0, .5 - .2 * j, 'hull', -6, 'everything loose' if j == 0 else None, None, False, top=-24 - j)
    # running. Ring after ring goes past and drops away behind; outside in H5, through the wall of the cab in H6
    T, k = vr + .30, 0
    while T < dk - .15:
        inn = T > h6; back = np.interp(T, [h5 + 3.6, h5 + 4.2, h5 + 5.3, h5 + 5.8], [0, 1, 1, 0]); x = K.passing(740 + 5 * k, 1.05 if inn else .95, 165 + 9 * np.sin(k * 2.1)); x = filt(x, None, 520, 2) if inn else x; put('places', x[:N(dk + .05 - T)], T - .34, 0, 0, None if inn else 'tunnel', -17, 'the rings, going past: each comes high, goes low, and is gone behind' if k == 0 else None, None, False, top=(-24 if inn else -20.5 - 5 * back + .8 * np.sin(k * 1.7))); k += 1; T += 1 / (np.interp(T, [vr, h5, h6 - .01, h6, dk], [1.9, RUN, RUN, RUN_IN, RUN_IN]))
    # a heart. It is there from the moment the walls stop
    T, k = rm + .45, 0
    while T < dk - .15: put('hits', K.heart(k), T, 0, 0, None, 0, 'a heart. It was always there; now there is nothing over it' if k == 0 else None, None, False, top=np.interp(T, [rm, rm + 1.2, po, h4, vr, vr + 1, h5 + 4, h6, dk], [-36, -30, -31, -30, -27, -23, -21.5, -20, -17.5])); k += 1; T += 1 / np.interp(T, [rm, h4, vr, h5 + 1, h6, dk], [1.35, 1.6, 2.0, 2.35, 2.45, 2.75])
    for j, k in enumerate(PORES): T = h5 + 2.6 + .14 * j; put('creature', K.pore(k, 1.6, 750 + j), T, 0, -.8 + .05 * j, 'tunnel', -6, 'its side, and the seven again, quick, behind on the left' if j == 0 else None, None, False, top=-23)
    for j, k in enumerate(PORES): put('creature', K.glint(k + 12, 770 + j), h5 + TEETH[0] + TEETH[1] * j, 0, -.45, 'tunnel', -8, 'their light falls on its teeth, ring by ring: seven' if j == 0 else None, None, False, top=-20.5)
def dark():
    dk, hd, gb = Q('dark'), Q('handle_down'), Q('grab'); put('hits', K.clink(51, 820, .16, .8), gb, -8, .3, 'hull', -10, 'the hand on the handle', 'grab'); put('hits', K.cloth(.25, 50, 300, 2600, 3), gb + .02, -17, .3, 'hull', -12, None, None, False)
    put('hits', K.ratchet(dk - hd - .02, 31, 7)[:N(dk - hd)], hd, -3, .2, None, 0, 'down: the cable', 'handle_down'); put('hits', K.iron_down(1), dk - .22, 5, -.1, None, 0, 'the iron, as hers came down'); x = K.shut_iron()[:N(.13)]; x = x + .5 * K.clink(52, 620, .3, .7)[:len(x)]; put('hits', fade(x, .0005, .07), dk, -3, 0, None, 0, 'shut: the same drum and the same click as hers', 'dark')
def lamprey():
    dk, sp, tb, go, sw = Q('dark'), Q('stops'), Q('turns_back'), Q('grip_opens'), Q('swallow'); q = LAST_Q; S, F = 3., 2 ** -1.5
    # it breathes: the last breath they took, with the same catch in the same place, and the second time it stops where theirs was stopped
    for T, what in ((sp - (LAST_LONG + q) * S, None), (sp - LAST_LONG * S, 'something breathes. It is the last breath they took, three times as slow and an octave and a half down, with the same catch in it, and it stops where theirs did'), (tb, 'it breathes again, nearer')):
        x = breath(q, 1., LAST_SEED, **LAST, stretch=S, shift=F); u = np.arange(len(x)) / SR + T; g = np.interp(u, [dk + 1.98, dk + 4.0, sp - .03, sp], [0, 1, 1, 0]) ** 1.4 if T < sp else np.interp(u, [tb, go - .1, go + .25], [1.5, 1.5, 0]); p = np.interp(u, [dk + 1.6, sp, tb, go], [-.7, .45, .35, -.15]); x = x * g[:, None] * np.c_[1 - .6 * np.maximum(p, 0), 1 + .6 * np.minimum(p, 0)]; put('creature', x, T, -23, 0, 'tunnel', -15, what, 'turns_back' if T == tb else None, False)
    for j, k in ((0, TANKS[0]), (2, TANKS[2])):                                                                                         # still shining. Then they fall, turning, and what is left of the chord goes down with them
        T = dk + 2.2; n = N(sw - T + .02); u = np.arange(n) / SR + T; e = np.interp(u, [T, T + 2.2, sp - .04, sp, tb, tb + .4, go, go + .9, sw - .4, sw - .03, sw], [0, 1, 1, 0, 0, 1, 1.5, 2.4, 2.4, 2.2, 0]); fall = np.interp(u, [go + .35, sw], [0, 1]) ** 1.7; f = hz(k - 1.6 * fall); turn = 1 + .45 * fall ** .5 * np.sin(TAU * np.cumsum(np.interp(u, [go, sw], [.5, 1.1])) / SR + j); x = np.zeros((n, 2))
        for s in (0, 1): w = TAU * np.cumsum(f * (1 + .0009 * (2 * s - 1))) / SR; x[:, s] = (np.sin(w) + .30 * np.sin(2 * w + .4) + .12 * np.sin(3 * w + 1) + .2 * np.sin(w / 2)) * .5
        put('notes', x * (e * turn)[:, None], T, -43, (-.2, 0, .2)[j], 'hull', -8, 'the two tanks, still on' if j == 0 else 'and both of them go', None if j == 0 else 'swallow', False)
    put('hits', K.grip(0), go, -17, 0, 'hull', -6, 'the arms let go', 'grip_opens'); put('hits', K.servo(.8, 53), go + .04, -31, 0, 'hull', -6, None, None, False)
    for j, k in enumerate(PORES): T = go + .8 + .28 * j; x = K.pore(k, sw - T, 720 + j, .5); e = line(len(x), (sw - .45 - T, 1), (sw - .10 - T, 0)); put('creature', x * e[:, None], T, 0, -.5 + .1 * j, 'tunnel', -7, 'the seven go after it' if j == 0 else None, None, False, top=-31)
    # it comes from the left and from below, fast; and is there; and is still
    T = A('H8') + 1.; n = N(2.7); u = np.arange(n) / SR; e = np.interp(u, [0, .6, 1., 1.45, 1.9, 2.25, 2.7], [0, .12, .35, 1, .5, .08, 0]) ** 1.2; p = np.interp(u, [0, 2.2], [-.85, .1]); x = np.stack([.75 * white(n, 56) + .65 * white(n, 57 + s) for s in (0, 1)], 1); x = (filt(x, 100, 420, 1) + .5 * filt(x, 420, 1300, 1) * e[:, None]) * e[:, None]; put('creature', x * np.c_[np.cos((p + 1) * np.pi / 4), np.sin((p + 1) * np.pi / 4)], T, 0, 0, 'tunnel', -8, 'it comes: a great deal of air, out of the way', None, False, top=-27)
    for j in range(7): put('creature', K.dull(780 + j, 330 - 26 * j), sw + SHUTTING[0] + SHUTTING[1] * j, 0, .3 * (-1) ** j, 'tunnel', -12, 'its rings close, one behind the other' if j == 0 else None, None, False, top=-32 + .8 * j)
    x = filt(K.grip(7), None, 900, 1); n = len(x); u = np.arange(n) / SR; x = peak1(x) + .55 * peak1(filt(white(n, 54), 170, 640, 1) * np.exp(-u * 9)) + .16 * peak1(filt(white(n, 55), 600, 1900, 1) * np.exp(-u * 16)); put('creature', peak1(x), sw, 0, 0, 'tunnel', -12, 'it shuts: a big soft door', 'swallow', top=-19)
    # it has them. Seven lights, all at once; they go away to the right, and round the bend, from the top; the last to go is D
    (a0, a1), (b0, b1), where = SEVEN
    for j, k in enumerate(PORES):
        a, b = sw + a0 + a1 * j, sw + b0 + b1 * j; n = N(b - a + .08); u = np.arange(n) / SR; p = np.interp(u, [.3, b - a], [where[j], .85]); w = TAU * hz(k) * u + j; x = np.stack([np.sin(w * (1 + .0007 * s)) + .13 * np.sin(2 * w + 1) + .05 * np.sin(2.76 * w) for s in (-1, 1)], 1) * line(n, (0, 0), (.24, 1), (b - a - .05, 1), (b - a + .05, 0))[:, None]
        put('creature', x * np.c_[np.cos((p + 1) * np.pi / 4), np.sin((p + 1) * np.pi / 4)], a, 0, 0, 'tunnel', -24, 'it has them. Seven lights at once, and they go away round the bend, one after another; the last one is a D' if j == 0 else None, None, False, top=-38)

# ============================================================================================================== V: Kaledathela
def vision():
    """five seconds of it, in three pieces"""
    T0, T1 = A('V1'), Q('her_dark'); T = T0 - .3; n = N(T1 - T + .05); put('places', mind.wind(T, T1 + .05)[:n] * line(n, (0, 0), (1.6, 1), (T1 - T, .95), (T1 - T + .04, 0))[:, None], T, -18, 0, 'nave', -8, 'the falling voices have turned into wind: the wind of Found', None, False); put('places', V.pad([26, 33], T1 - T, 'strings', a=1.6, r=.02), T, -26, 0, 'nave', -6, 'the low fifth under it', None, False)
    for k, q in enumerate(FIGURE): put('notes', V.harp(q, 2.2), T0 + .50 + .5 * k, 0, -.2 + .1 * k, 'nave', 0, 'her lamp, a long way off: the five notes' if k == 0 else None, None, False, top=-24.5 + 20 * np.log10(1 - .06 * k))
    for j, (dt, k, p) in enumerate(((1.55, 98, .4), (2.05, 105, -.3), (2.6, 103, .6))): put('notes', K.star(k, 3., 100 + j), T0 + dt, 0, p, 'nave', 0, 'stars again: the ones of W1' if j == 0 else None, None, False, top=-33)
    v2 = on('V2.1'); organ(v2 - .34, T1 - v2 + .345, -30, .1, .25, .004, 'before it is seen: what is looking for her. The organ, and the hum', None, 'nave', -8); put('notes', V.glass(86, 1.2), v2 - .06, -27, -.5, 'nave', -2, 'and the glint of it')
    hh = Q('her_hand'); put('hits', V.bodhran(True), hh + .02, -16, .1, 'nave', -6); put('hits', K.clink(70, 940, .22, .6), hh + .02, -16, .1, 'nave', -8, 'her hand on the iron', 'her_hand')
    for at, g in ((.72, .5), (.22, .9)): put('hits', K.iron_down(int(at * 100)), T1 - at, -1 + 20 * np.log10(g), -.1, 'nave', -10, 'the iron, down, and down' if at > .5 else None, None, False)
    put('hits', to(K.shut_iron(), T1, T1 + .26, .0004, .13), T1, 0, 0, 'nave', -5, 'her hood is shut: the sound of Found, and the wind stops with it', 'her_dark', top=-17.5); put('notes', mind.bell(), Q('sees_them'), 0, 0, 'nave', -10, 'one note of her bell, close, and it is let ring', 'sees_them', top=-17.5)

# ============================================================================================================== D: the derelict
def derelict():
    """D3 to D7, and V4. What is left goes out one thing at a time, and under it there is a tone"""
    d3, d4, d6, d7 = on('D3'), on('D4'), on('D6.1'), on('D7.1'); so, ll, w1, w2, pm, ss = Q('steps_off'), Q('lamp_lifted'), Q('window1'), Q('windows_out'), Q('palm'), Q('stops_short'); fl, ta, ga = Q('flinches'), Q('tries_again'), Q('goes_away')
    nearer = lambda T, outs, a, b: [p for o in (sorted(q for q in outs if q),) for k, dt in enumerate(o) for p in ((T + dt - .01, a + (b - a) * k / len(o)), (T + dt + .035, a + (b - a) * (k + 1) / len(o)))]                      # a step for every light that goes out
    with D.above(): D.lay('creature', st(K.flat(mind.LEAD['P1'] - ss + .05)), ss - .05, [(ss - .05, -70), *nearer(ss, chase.OUT1, -52, -34), (fl, -34), (fl + .66, -60), (ta, -60), *nearer(ta, chase.OUT2, -50, -29), (ga, -29), (ga + .45, -30), (ga + 1.45, -54), (d3, -53), (d3 + .3, -58), (d4, -53), (w1, -50), (w2, -45), (w2 + .6, -37), (d6 + .5, -39), (pm - .05, -36.5), (pm + .012, -72)], 0, None, 0, 'the wall\'s one tone. It comes a step nearer for each light that goes out in K5, and draws back when they come on: in the picture the light it draws out of the thing runs along its edge, a step for each. It is under everything from here on, so low that you hear it again only when the last window has gone out; and when a hand is laid on the wall it stops')
    # the cab, with nobody in it
    for j, c in enumerate(('spit1', 'spit2', 'spit3')): put('hits', K.spit(600 + 9 * j), Q(c), 0, .42, 'hull', -8, ('a torn panel spits, and for that long there is a room', 'again', 'and once more, when nobody is there')[j], c, top=(-21, -20.5, -25)[j])
    for j, dt in enumerate(ROOF): put('hits', K.boot(500 + j, 'hull'), Q('steps_on_roof') + dt, 0, .55 - .25 * j, 'hull', -7, 'boots on the roof of the empty cab, four steps, going to the lamp. In the picture they are only a tremor' if j == 0 else None, 'steps_on_roof' if j == 0 else None, j == 0, top=(-19.5, -19, -19, -20)[j])
    for j, (dt, f) in enumerate(((.55, 1900), (1.45, 1500), (2.35, 2100), (3.3, 1700))): put('hits', K.clink(605 + j, f, .16, .4), d3 + dt, 0, (-.2, .3)[j % 2], 'hull', -8, 'the buckles of a strap that is holding nobody' if j == 0 else None, None, False, top=-36)
    # its two windows: two notes of what was a chord. One, and then the other
    for j, (k, e, w) in enumerate(((57, w1, 'one window: a relay lets go'), (50, w2, 'and the other. It is quiet in a new way'))):
        x = K.tank(k, e - d3 + .01, 3 + j); x = x + .5 * filt(x ** 3, 200, None, 1); D.lay('places', x, d3, [(d3, -60), (d3 + .25, -39), (d4 - .02, -39), (d4 + .02, -36.5), (e - .03, -35.5), (e, -72)], (.12, -.12)[j], 'hull', -9, 'the tug\'s last hum: one note for each of its two windows' if j == 0 else None); put('hits', K.relay(610 + 4 * j), e, 0, (.12, -.12)[j], 'dead', -10, w, ('window1', 'windows_out')[j], top=-23.5)
    # their lamp
    put('hits', K.clink(64, 1750, .16, .3), ll - .42, 0, -.2, 'hull', -8, 'a hand has found it: it comes on', None, False, top=-31); put('hits', K.clink(65, 1200, .5, .4), ll, -17, -.2, 'hull', -5, 'the lamp off its bracket', 'lamp_lifted'); put('notes', K.lamp_chime(OURS, 2.8, 9), ll + .004, -20.5, -.1, 'hull', -5, 'its chime: D, as when it was handed to them', 'lamp_lifted')
    for j, dt in enumerate((.19, .55, .92)): put('hits', K.hinge(66 + j, .15, 1450), ll + dt, -27 - 2 * j, .1 + .2 * j, 'hull', -6, 'it swings on its handle' if j == 0 else None, None, False)
    glow = lambda T, T1: np.stack([sum(a * np.sin(TAU * hz(k) * (tt(T1 - T)) * (1 + .0009 * c) + c) for k, a in ((50, .8), (62, 1.), (69, .5), (74, .35))) for c in (0, 1)], 1)
    T = ll - .42; e = mind.LEAD['P1'] + .1; D.lay('places', glow(T, e), T, [(T, -60), (T + .12, -37), (ll + .5, -35), (d4 - .02, -40), (d4 + .02, -37), (d6, -37), (d6 + .05, -36), (e, -36)], .1, 'dead', -12, 'the hum of it, that has been there since Y1. It is lit again')
    T = on('D6.5') + .5; e = d7 + 6.; x = glow(T, e); D.lay('places', x * db(-.9 * 20 * np.log10(going_away(np.arange(len(x)) / SR + T - A('D7'))))[:, None], T, [(T, -60), (T + 1.2, -37), (d7, -35), (e - .1, -36), (e, -60)], .1, 'dead', -12, 'and again, when they have come back')
    for j, (dt, g) in enumerate(((.42, -31), (3.15, -34))): put('hits', K.spit(620 + 5 * j, .3), d4 + dt, 0, -.25, 'dead', -11, 'the last of it: two small spits' if j == 0 else None, None, False, top=g)
    for j, dt in enumerate(ROOF4): put('hits', K.boot(513 + j, 'hull'), d4 + dt, 0, -.30 + .06 * j, 'dead', -9, 'three steps down the roof, with the lamp' if j == 0 else None, None, False, top=-22)
    put('hits', K.hinge(77, .15, 1450), w2 + 1.27, 0, .05, 'dead', -10, 'the lamp is lifted, to what is there', None, False, top=-36)
    for (fl, g, w, c), dt in zip((('hull', -22, 'one foot off the hull', 'steps_off'), ('stone', -10.5, 'on the pale plane: dry, and nothing comes back', None), ('hull', -27, None, None), ('stone', -13, None, None), ('stone', -18, None, None), ('stone', -22, 'they turn round', None), ('stone', -24, None, None), ('stone', -21, 'they have looked long enough: they turn away from it', None)), DOWN): put('hits', K.boot(520 + int(dt * 10), fl), so + dt, g, -.1, 'dead', -9, w, c, c is not None)
    put('places', K.cloth(.75, 91, 700, 4200, 3), pm - .95, 0, .3, 'dead', -14, 'an arm lifted', None, False, top=-37); put('hits', K.palm(90), pm, 0, .4, 'dead', -9, 'a bare hand flat on something that is not glass', 'palm', top=-26)
    for j, dt in enumerate((.42, .67)): put('hits', K.leather(.16, 93 + j, .4, .8), on('D6.2') + dt, 0, .4, 'dead', -10, 'they pull at it, twice, and it does not let go of the hand' if j == 0 else None, None, False, top=-26 + 2 * j)
    T = Q('looks_down') + .14; put('hits', K.hinge(73, .15, 1450), T, 0, -.3, 'dead', -10, 'the other hand brings the lamp up', None, False, top=-33); put('places', K.cloth(.4, 95, 700, 4200, 2), T - .05, 0, -.3, 'dead', -14, None, None, False, top=-39)
    # the hello. The first two are theirs, tiny; the long one is hers
    T = Q('far_hello'); ll_, ef, v0, v1 = Q('long_lands'), Q('eyes_find'), on('V4'), off('V4')
    for j, ((a, b), m) in enumerate(zip(C.GREET[:2], HELLO)): x = V.harp(m, .36); put('notes', filt(x, 300, None, 1) + .8 * filt(x, 1100, None, 1), T + a, 0, .22, None, 0, 'the hello, whole, for the first time on the harp: tiny, dry, nothing round it. Short, short' if j == 0 else None, 'far_hello' if j == 0 else None, top=-26)
    with D.above():
        n = N(v1 - v0); put('places', to(mind.wind(v0, v1 + .1, 44), v0, v1, .10, .01), v0, 0, 0, None, 0, 'V4: her wind', None, False, top=-36); x = V.harp(HELLO[2], 1.75) + .25 * V.harp(HELLO[2] - 12, 1.75); u = np.arange(len(x)) / SR; x = x * np.interp(u, [0, C.GREET[2][1] - C.GREET[2][0], C.GREET[2][1] - C.GREET[2][0] + .10, 1.8], [1, 1, .30, .2]); put('notes', to(roomed(x, 'nave', -5), ll_, v1, .0005, .01), ll_, 0, .3, None, 0, 'and the long one, near, on her: it lasts as long as the light does', 'long_lands', top=-23.5)
        put('notes', to(roomed(mind.bell(2.), 'nave', -4), ef, v1, .0005, .01), ef, 0, -.2, None, 0, 'her bell answers, inside it, very soft', 'eyes_find', False, top=-29.5)
def last_room():
    """D8. The ventilator, the hello, and nothing; then a little air, and the hook that is empty moves in it. It creaks twice, and the film stops before the third"""
    T0, k, c = A('D8'), Q('keeper_asks'), Q('cut_black'); he = k + C.GREET[-1][1]; w = k + HOOK[0]; D.lay('places', K.ventilator(c - T0 + .004, 22, 51., 1.13, .5), T0, [(T0, -60), (T0 + .8, -27), (k - .1, -28.5), (k + 1.1, -36), (he + .1, -72), (w - .1, -72), (w + .4, -50), (c, -46)], 0, 'lamps', -8, 'the lamp room\'s ventilator', None); D.log.append((c, 'places', 'cut_black', 'the air stops with the picture', -46, False))
    hello(k, -19.5, 'lamps', -9, 'keeper_asks', .4); j = 0
    while w + HOOK[1] * (j + .5) < c - .1: put('hits', K.hinge(800 + j, .18, 1180 + 90 * (j % 2)), w + HOOK[1] * (j + .5) - .07, 0, .35 + .05 * (j % 2), 'lamps', -9, 'the empty hook moves on its own: a very small creak' if j == 0 else None, None, False, top=(-40, -37.5)[min(j, 1)]); j += 1
    put('notes', V.harp(HELLO[0], 3.0), A('END') + .9 + 16 * .045, 0, 0, 'room', -6, 'the strip is finished: the first note of the hello, on the harp, and this time it is let ring', None, top=-27)

# ============================================================================================================== the desk
def silences():
    """where there is nothing, there is nothing"""
    dk, sp = Q('dark'), Q('stops'); last = Q('swallow') + SEVEN[1][0] + 6 * SEVEN[1][1]; c1 = on('C1'); fh = Q('far_hello')
    for k in ('places', 'creature', 'hits', 'notes'): D.ride(k, (A('H5') - .5, 0), (A('H5') + .5, -2.2), (dk + .3, -2.2))                                    # draft 1's loudest place is not the loudest place any more
    for k in K.STEMS: D.ride(k, (Q('handle_up2') - .02, 0), (Q('handle_up2'), -1.), (on('C2') - .01, -2.), (on('C2'), -3.), (Q('tears'), -3.), (on('K1'), -1.), (on('K1') + .5, 0))                  # and the chase stands under the crash
    for a, b in chase.holes(): [D.ride(k, (a - .03, 0), (a + .012, -15), (b - .06, -15), (b - .012, 0)) for k in ('places', 'creature', 'hits', 'notes')]                      # a dodge is a hole: the echo goes too
    for a, b in mind.gone(): D.gate(a, b, .003, .003)
    c3, c4, k1, k3 = on('C3'), on('C4'), on('K1'), on('K3'); D.ride('breath', (c3 - .01, 0), (c3 + .04, -3.5), *[p for a, b in chase.holes() if c3 < a < c4 for p in ((a - .03, -3.5), (a + .02, 0), (b - .05, 0), (b, -3.5))], (c4 - .02, -3.5), (c4 + .3, -1.5), (k1 - .02, -1.5), (k1, 0))      # in the chase the breath gives way to the beat, and in the holes it is all there is
    en = Q('engines'); [D.ride(k, (en - .26, 0), (en - .10, -13), (en - .003, -16), (en - .001, 0)) for k in ('places', 'creature', 'notes')]                                                       # C2: it is all round them, and it holds still. So does everything
    for k in ('places', 'hits'): D.ride(k, (k3 - .002, 0), (k3, -1.5), (off('K3') - .002, -1.5), (off('K3'), 0))
    D.gate(off('M5') - .005, Q('opens_again') - .055, .003, .003); D.ride('breath', (A('Y5') + 5.4, 0), (Q('last_star') - .5, -9), (Q('last_star'), -16)); D.gate(Q('last_star') - .01, A('T1'), .04, .01); D.gate(A('H1') - .01, Q('awake'), .03, .003); D.gate(dk + .11, dk + 1.68, .04, .03); D.gate(sp - .005, Q('turns_back'), .03, .01)
    D.ride('creature', (last + .06, 0), (c1 - .03, -40), (c1 + .2, -40)); D.gate(c1 - .02, c1 + .02, .015, .01, ('creature', 'notes', 'hits')); D.gate(Q('bounce') + .012, Q('down_again') - .0015, .012, .0005); D.gate(Q('slam') - .03, Q('slam') - .0010, .012, .0003); D.gate(*chase.dark_again(), .02, .002)
    D.ride('breath', (A('D7') + 6.0, 0), (fh - 1.0, -14), (fh - .88, -40), (fh + 1., -40)); D.gate(fh - .86, on('D8'), .05, .05, ('breath',)); D.gate(off('V4') - .002, on('D8'), .004, .01); D.gate(Q('cut_black') - .002, A('END') + 1.2, .003, .01)
def room_tone():
    x = np.stack([filt(white(D.n, 90 + s), 120, 2400, 1) for s in (0, 1)], 1); D.stem['places'] += (rms1(x) * db(-73)).astype(np.float32)
def between(y):
    """the peak at each sample, and what the wave does between that sample and its neighbours (four times as fine)"""
    from scipy import signal; o = np.abs(y).max(1); H = 10 * SR
    for i in range(0, len(y), H): a, b = max(0, i - 64), min(len(y), i + H + 64); z = np.abs(signal.resample_poly(y[a:b], 4, 1, axis=0)).max(1).reshape(-1, 4).max(1); m = min(H, len(y) - i); o[i:i + m] = np.maximum(o[i:i + m], z[i - a:i - a + m])
    return o
def master():
    from scipy.ndimage import maximum_filter1d, uniform_filter1d; sd = K.sd; W = 2 * N(.010) + 1; x = np.zeros((D.n, 2))
    for k in K.STEMS: x += D.stem[k]
    pk = maximum_filter1d(between(x), size=W + 4); g0 = LEVEL - sd.loudness(x)
    for _ in range(5):                                                                                                            # the limiter: what it takes away is averaged over the same stretch it looks ahead, so no peak gets through
        g = uniform_filter1d(np.minimum(1., db(CEIL - .1 - g0) / np.maximum(pk, 1e-9)), size=W); y = x * (g * db(g0))[:, None]; miss = LEVEL - sd.loudness(y)
        if abs(miss) < .04: break
        g0 += miss
    over = min(0., CEIL - sd.true_peak(y)); G = g * db(g0 + over); print('gain %.1f dB (the desk counts on %.1f), limiter at most %.1f dB, over 1 dB for %.2f s, last trim %.2f dB' % (g0 + over, D.out, 20 * np.log10(g.min()), (g < db(-1)).mean() * D.n / SR, over))
    hard = 20 * np.log10(g); o = []
    for _ in range(8):
        i = int(np.argmin(hard)); 
        if hard[i] > -2.5: break
        o.append('%s %.2f: %.1f' % (*C.shot_at(i / SR), hard[i])); hard[max(0, i - N(.3)):i + N(.3)] = 0
    print('limiter hardest at', ', '.join(o) or 'nowhere')
    for k in K.STEMS: D.stem[k] *= G[:, None].astype(np.float32)
    return x * G[:, None]
def sheet():
    o = ['# What it sounds like, and when', '', 'Written by `score.py` when it runs: one line for each sound, with its time from `../common/clock.py`. The stems are breath, creature (the tunnel and what is in it), places, notes and hits.', '', '| film | shot | cue | stem | sound |', '|---|---|---|---|---|']
    quiet = [(off('M5'), '', 'the hole the stamp leaves: nobody breathes till `opens_again`'), (Q('last_star'), 'last_star', 'everything has been drawn in, and there is nothing until the next breath'), (Q('eyes_shut'), 'eyes_shut', 'the cab goes away; the rings go on'), (Q('her_dark') + .1, 'her_dark', 'nothing, till she looks at us'), (Q('dark') + .15, 'dark', 'silence, a second and a half'), (Q('stops'), 'stops', 'it stops, and everything stops'), (Q('bounce'), 'bounce', 'they are in the air: nothing'), (Q('slam') - .04, '', 'it has been drawn back to nothing'), (chase.dark_again()[0], '', 'all of them are out: there is only the wall\'s tone, under what you can hear'), (Q('keeper_hello') + 2.1, '', 'nobody answers: no people, no ventilator, a breath taken and held'), (Q('hood_stops') + .1, 'hood_stops', 'shut. The glove is next'), (Q('row_stops') + .13, 'row_stops', 'they stop dead'), (mind.DEAD + .3, '', 'it is out. Nothing at all, for longer than you would like'), (off('V4'), '', 'nobody answers'), (Q('keeper_asks') + 2.2, '', 'nobody answers')]
    rows = [(T, stem, c, w) for T, stem, c, w, *_ in D.log] + [(T, 'silence', c, w) for T, c, w in quiet]
    for T, stem, c, w in sorted(rows, key=lambda q: (round(q[0], 3), q[1])): i, t = C.shot_at(max(T, 0) + 1e-6); o.append('| %d:%05.2f | %s %.2f | %s | %s | %s |' % (T // 60, T % 60, i, t, '`' + c + '`' if c else '', stem, w))
    (HERE / 'CUES.md').write_text('\n'.join(o) + '\n'); import json; (OUT / 'log.json').write_text(json.dumps([dict(T=round(T, 4), stem=a, cue=c, what=w, gain=float(g), sharp=bool(q)) for T, a, c, w, g, q in D.log]))
def main():
    import time; t0 = time.time(); D.cuts = [Q('last_star') + .02, Q('her_dark') + .27, Q('swallow') - .004, on('C1') - .004, on('H1') - .01, Q('dark') + .11, Q('stops'), off('D7.1') - .004, Q('cut_black'), *[t for g in mind.gone() for t in g], *chase.cuts()]; D.cuts_over = mind.cuts(); breathing(); window(); lamps(); yard(); tunnel(); vision(); hunt(); dark(); lamprey(); chase.cab(); chase.away(); chase.chase(); chase.crash(); chase.edge(); derelict(); last_room(); mind.flashes(); mind.vision(); print('laid down %.0f s' % (time.time() - t0)); D.rooms(); D.flat(); mind.heard(); silences(); D.join(); room_tone(); x = master(); sd = K.sd; (OUT / 'stems').mkdir(parents=True, exist_ok=True)
    sd.write_wav(OUT / 'mix.tmp.wav', x); (OUT / 'mix.tmp.wav').replace(OUT / 'mix.wav')
    for k in K.STEMS: sd.write_wav(OUT / f'stems/{k}.wav', D.stem[k])
    sheet(); print(OUT / 'mix.wav', '%.1f LUFS, true peak %.1f dB, %.0f s' % (sd.loudness(x), sd.true_peak(x), time.time() - t0))
if __name__ == '__main__': main()
