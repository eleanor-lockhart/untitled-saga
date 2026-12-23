"""The sound of the third film.   uv run python saga/kit/make.py alison sound   -> out/alison/sound/mix.wav, stems/, marks.npz; check.py then measures it and writes CUES.md

Every time comes from ../clock.py by name. A shot that is taken out of the cut takes its sounds with it. Nothing is sampled.
What belongs to whom: Alison is three notes on glass (A, F, E) and never the fourth, D; her smile puts an E flat there. The navigator is a small concertina in F, in three, with a hole in the tune
where a D should be; her tags ring that D. The D comes once, four octaves down, when there is a down (F13). The Anarchist is a harp, as in The shift. What Alison moves without touching slides.
Loudness: every sound is laid down at the LUFS it is to have (its loudest 400 ms)."""
import sys, pathlib, time
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent), str(HERE)]
import clock as C
from alison_inst import *
import alison_inst as I
OUT = ROOT / 'out/alison/sound'; Q = C.cue_T; LEVEL, CEIL = -16., -1.4; CUTS = {s[0] for s in C.SEGS}; ORDER = C.ID
def on(i):
    """the second of the film at which shot i comes up (if it is not in the cut: where it would have been)"""
    for j in ORDER[ORDER.index(i):]:
        if j in CUTS: return C.uses(j)[0][3]
    return C.TOTAL
def off(i):
    if i not in CUTS: return on(i)
    s = C.uses(i)[-1]; return s[3] + s[2] - s[1]
class Desk(K.Desk):
    """the desk of The shift, which also remembers what was put down for each cue, so that check.py can ask whether it is heard"""
    def __init__(s, n): super().__init__(n); s.out = 0.; s.mark = {}; s.all = []
    def put(s, stem, x, T, gain=0., pan=0., room=None, send=-12., what=None, cue=None, sharp=True, dry=1., top=None):
        x = fade(x, .0004, .006); x = soft(x, 7000) if stem == 'hits' else x; s.all.append(T)
        if top is not None: y = roomed(x, pan, room, send, dry); gain = top - K.top400(y)
        super().put(stem, x, T, gain, pan, room, send, what, cue, sharp, dry)
        if cue: a = int(round(T * SR)); s.mark.setdefault(cue, []).append((max(a, 0), (roomed(x[:N(1.3)], pan, room, send, dry)[max(0, -a):N(1.3)] * db(gain)).astype(np.float32)))
def roomed(x, pan, room, send, dry=1.):
    x = pan2(x, pan) * 1.4142 if x.ndim == 1 else x * np.array([min(1, 1 - pan), min(1, 1 + pan)])
    if not room: return x * dry
    h = K.space(room)[:N(1.2)]; y = np.zeros((len(x) + len(h) - 1, 2)); y[:len(x)] = x * dry; return y + db(send) * np.c_[[signal.oaconvolve(x[:, c], h[:, c]) for c in (0, 1)]].T
D = Desk(C.TOTAL); put, lay = D.put, D.lay
# What the pictures do between the cues: read in the builders' films (seconds of the shot); T() moves them with the cut
HEELS = dict(first=.396, every=.92, hold=.312); HIS = dict(first=.68, every=1.0)         # G1: people.walk(T=.92, lead=.35), (T=1, lead=.1)
THROWS = (2.12, 3.02); CLICKS = (9.18, 9.78, 10.38); LAMPS3 = (.70, .87, 1.04)            # D1 spade; W2: the rifle's joints, the ion pistol's three lamps
COUNT = (); PUFF2 = 4.20; BOUNCES = (.255, .381, .432); DIALLED = .9          # O4, S2, O8 (after tag_lands), O5 (seconds the dial takes)
FEET = (4.35, 4.80, 5.25, 5.70, 6.15, 6.60, 7.05, 7.50, 7.95, 8.40); ROCK = 3.12           # A1_walk; F3: she laughs again from here
HERS1 = dict(times=(.624, 1.424, 2.224), on=.224, every=.80, hold=.272); OTHER = (-.90, -.28, .34, .96, 1.58)   # H1: walk(T=.80, lead=0), after `goes_on`; the shadow's steps after `shadow_by`: walk(v + 1.2, T=.62, lead=.3)
TIPS = dict(a=-.3, b=2.25, x0=-1.02, x1=.20, gaps=(-.625, -.185), screws=(-.667, -.583, -.227, -.143)); TOUCH = .5   # H2: where her fingertips are, metres along the wall; and what they pass
TURNS = ((0., .55), (.85, 1.40)); COUNTS = (.34, .80, 1.16, 1.62)                          # W1: two turns, after `screws`; F16: her eyes go over the four
ION = dict(apart=.85, spin=(3.05, 4.30), blow=3.12, shut=.42, sleep=4.95, go=5.12); PLA = dict(wakes=6.40, sleeps=7.25, go=7.55); RIFLE_FOLDS = (11.55, 11.72, 11.90)       # W2
SHUT = .75; HOME3 = .62; OFF3 = (2.737, 3.297, 3.857)                                      # W3: the plate is shut this long after `plate_home`; H3: the screws are home; her steps away
LOWER = .55; STEPS5 = (2.20, 2.95); ARC = 1.62; CORD = .28                                 # F17: it goes down, after `refuses`; G5: her two steps; G9: we are at the wide picture; G6: the cord breaks, after `hit`
def notes(ns, T, each, inst, top, room='far', send=-8, pan=0., cue=None, what=None, stem='notes'):
    for j, m in enumerate(ns): put(stem, inst(m), T + j * each, 0, pan, room, send, what if j == 0 else None, cue if j == 0 else None, top=top)
def tune(T, beat, top, a=0, b=99, thin=0., room='lamps', send=-10, pan=.15, slow=0., cue=None, what=None, hp=None):
    """the navigator's, from note a to note b, a being at T. Returns when it is over"""
    for j, (m, d) in enumerate(NAV):
        if not a <= j < b: continue
        d = d * beat * (1 + slow * (j - a))
        if m:
            x = reed(m, d * .93, thin, 200 + j); put('notes', x, T, 0, pan, room, send, what, cue, top=top - .8 * (j % 3)); put('notes', reed(m - 12, d * .8, thin, 230 + j), T, 0, pan - .1, room, send, top=top - 9) if not thin else None; what = cue = None
        T += d
    return T
def talk(who, a, b, k, top=-22, pan=0., room='lamps', send=-13, cue=None, what=None, ask=False, flat=False): put('breath', murmur(who, b - a, k, ask, flat), a, 0, pan, room, send, what, cue, False, top=top)
def step(T, k, top=-21, pan=0., room='hull', cue=None, what=None, go=.34):
    put('hits', heel(k), T - HEEL, 0, pan, room, -9, what, cue, top=top)
    if go: put('hits', release(k), T + go, 0, pan, room, -10, top=top - 8)
def paper(T, k, up=True, top=-29): put('hits', K.card(.16 if up else .11, k, 700, 4200, 70, (1.3, 2.2)), T, 0, .1, 'lamps', -14, top=top)
def smile(T, long, top, k=0, cue=None, what=None, pan=0.): put('notes', held(WRONG, long, k), T, 0, pan, 'lamps', -14, what, cue, top=top - 2); put('notes', fade(glass(WRONG, long, k), .001, .03), T, 0, pan, 'lamps', -14, cue=cue, top=top - 3)
def damp(T, k, top=-24, cue=None, what=None): put('hits', K.clink(k, 900, .09, .7), T, 0, 0, 'lamps', -16, what, cue, top=top)

# ------------------------------------------------------------------------------------------------------------------------ what goes on all the time
WHERE = dict(dig=('D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7'), out=('T1', 'S1', 'T2', 'S2', 'S3', 'S4', 'S5', 'A1'), room=('G3', 'O5', 'F8', 'F9', 'F10', 'G4', 'O6', 'F11', 'G5', 'G8', 'G9', 'G10', 'F12', 'O7', 'G6', 'G7'))
def place(i): return next((k for k, v in WHERE.items() if i in v), 'in')
AFTER = ORDER[ORDER.index('F13'):] if 'F13' in ORDER else []
def bed(sound, level, stem='creature', what=None, e=.03, dip=None):
    """a sound that is there from one end of the film to the other; level(shot) says how loud, LUFS (None: not). Neighbouring shots at different levels: the step is made on the cut"""
    ks = []
    for i, a, b, x, _ in C.SEGS: v = level(i); v = -90. if v is None else v; v, w = v if isinstance(v, tuple) else (v, v); ks += [(x + (e if ks else 0), v), (x + b - a - e, w)]                      # a pair: it goes from the one to the other
    if dip: a, b = dip; v = [q for q in ks if q[0] < a][-1][1]; w = [q for q in ks if q[0] > b][0][1]; ks = sorted([q for q in ks if not a <= q[0] <= b] + [(a, v), (a + 1.1, -80), (b - .02, -80), (b, w)])
    lay(stem, sound, 0., ks, what=what)
def beds():
    T = C.TOTAL; dip = (Q('slow'), on('G7')) if {'F12', 'G6', 'G7'} <= CUTS else None                                     # from `slow` the machine is not heard any more, till she goes through the light
    bed(prairie(T, 11), lambda i: {'D1': -25, 'D2': -24, 'D6': -26, 'D7': -40}.get(i, -25) if place(i) == 'dig' else None, 'places', 'the wind of the prairie')
    q = dict(F1=-31, O1=-32, F2=-33, G1=-29, G2=-27, O2=-29, F6=-34, M1=-30, H1=(-31, -39), H2=(-40, -43), W1=-43, F16=-42, W2=-41, F7=-39, O4=-39, F17=-41, W3=-43, H3=(-41, -37), G10=(-28, -33))
    bed(ship_hum(T, 21), lambda i: None if place(i) in ('dig', 'out') or i in AFTER else q.get(i, -27.5) if place(i) == 'room' else q.get(i, -31), 'creature', 'the machine, as long as they fall', dip=dip)
    bed(tunnel_air(T, 31), lambda i: {'T1': -25, 'S1': -27, 'T2': -24, 'S2': -26, 'S3': -30, 'S4': -28, 'S5': -29, 'A1': -40}.get(i) if place(i) == 'out' else -36 if place(i) == 'room' else None, 'creature', 'outside', dip=dip)
    bed(burning(T, 41, .6), lambda i: {'F13': -24, 'O8': -26, 'M2': -27, 'F14': -28, 'M3': -29, 'F15': -28, 'M4': -27}.get(i) if i in AFTER else None, 'creature', 'the engine, through the floor: there is a down')
    if {'G1', 'O3', 'G2'} <= CUTS: lay('places', K.ventilator(off('G2') - on('G1'), 5), on('G1'), [(on('G1'), -36), (on('O3'), -38), (on('H1'), -38), (off('H1'), -50), (on('G2') - .05, -48), (on('G2') + .05, -35), (off('G2') - .05, -34), (off('G2'), -80)], what='air in the ducts; there is none in the dead passage')
# ------------------------------------------------------------------------------------------------------------------------ the dream
def D1():
    b1, b2, d, z = Q('bite'), Q('bite2'), Q('dirt_covers'), off('D1'); a = on('D1'); n = N(z - a)
    put('hits', current(b1 - a + .1, 100, sweep(N(b1 - a + .1), (0, 88), (b1 - a, 176)), .8) * line(N(b1 - a + .1), (0, .08), (b1 - a - .25, .6), (b1 - a, 1))[:, None], a, 0, .1, 'far', -16, 'the electric spade comes down', None, False, top=-20)
    put('hits', digging(110), b1, 0, -.05, 'far', -13, 'it bites: a blow, current, earth', 'bite', top=-12); put('hits', dirt(111, .9), C.T('D1', THROWS[0]), 0, -.3, None, top=-16); put('creature', boom(112, 1.4, 44, .4), b1, 0, 0, None, top=-18)
    put('hits', current(b2 - b1 - .5, 113, 82, .9), b1 + .45, 0, .15, 'far', -16, top=-22)
    put('hits', digging(120), b2, 0, .08, 'far', -13, 'again', 'bite2', top=-11.5); put('hits', dirt(121, .8), C.T('D1', THROWS[1]), 0, .35, None, top=-17); put('creature', boom(122, 1.2, 41, .4), b2, 0, 0, None, top=-17)
    put('hits', dirt(130, 1.0), d - .16, 0, 0, None, 0, 'the dirt comes at us', 'dirt_covers', False, top=-11); put('hits', soft(boom(131, 1.8, 46, 2.5), 1600), d, 0, 0, 'far', -14, 'and covers us', 'dirt_covers', top=-11)
def D2():
    a, z = on('D2'), off('D2'); r = rng(5)
    for j in range(30): T = a + r.uniform(0, z - a - .1); put('hits', K.clink(300 + j, r.uniform(500, 1500), .2, .8), T, 0, r.uniform(-.8, .8), 'far', -4, 'forty people digging, far down' if j == 0 else None, None, False, top=r.uniform(-36, -29))
    put('notes', choir((38, 45, 50, 53), z - a + 1.6, .25, 1.7), Q('crane_down'), 0, 0, 'far', -9, 'the choir: a D minor, on one worn-out note', 'crane_down', False, top=-20)
def T1():
    a, s = on('T1'), Q('ship_in'); put('creature', boom(140, 3.4, 36.7, .1), a, 0, 0, 'tunnel', -10, 'the pit is a tunnel', None, top=-22)
    put('creature', soft(rumble(off('T1') - s, 141, 60, 420, 3), 900) * line(N(off('T1') - s), (0, 0), (.9, 1), (off('T1') - s, .4))[:, None], s, 0, .15, 'tunnel', -9, 'something large and quiet comes in', None, False, top=-23); put('notes', bell(50, 6), s, 0, .1, 'tunnel', -6, 'one bell, under water', 'ship_in', top=-21)
def D3():
    for j in range(3): put('hits', K.dust(.4, 150 + j, 26) * .5 + .8 * peak1(filt(white(N(.4), 155 + j), 700, 3800, 1) * np.sin(np.pi * np.arange(N(.4)) / N(.4)) ** 1.5), Q('brush') - .1 + .42 * j, 0, -.2 + .2 * j, None, 0, 'a brush, close' if j == 0 else None, 'brush' if j == 0 else None, top=-20 - j)
def D4():
    q = Q('looks_up'); put('breath', breath(1.5, .8, 160, shake=.2)[:N(off('D4') - on('D4') - .02)], on('D4'), 0, .05, None, 0, 'breath through a mask: that one', None, False, top=-21); put('notes', filt(V.harp(69, 1.2), None, 5000), q, 0, .1, 'far', -8, 'one harp note: the A of the hello', 'looks_up', top=-19)
def F1():
    w, f = Q('wakes'), Q('finds_self'); put('breath', sharp_breath(170, .45), w - .16, 0, 0, 'lamps', -14, 'she breathes in, and is awake', 'wakes', top=-19); put('breath', sigh(171, 1.2), w + .7, 0, 0, 'lamps', -16, top=-28)
    put('creature', boom(172, 1.2, 46, .1), on('F1'), 0, 0, None, top=-24); put('hits', K.cloth(.7, 173, 500, 3000), w + .35, 0, .2, 'lamps', -15, top=-30)
    notes(HERS, f, .52, glass, -21, 'nave', -7, cue='finds_self', what='three notes on glass: hers. The fourth does not come')
# ------------------------------------------------------------------------------------------------------------------------ the ship, and what she is there for
def O1():
    put('hits', K.dull(180, 240), Q('catches'), 0, -.1, 'lamps', -14, 'a tablet, caught out of the air', 'catches', top=-22); put('hits', ui(81, .10), Q('catches') + .16, 0, 0, 'lamps', -16, top=-26)
    m, t, c = Q('marks'), Q('target'), Q('crate_first'); k = 22
    for j in range(k): u = j / k; put('hits', ui(74 + int(12 * u), .05), m + (t - m) * .82 * u ** .8, 0, .1, 'lamps', -18, 'a number counts itself up' if j == 0 else None, 'marks', top=-31 + 3 * u + (0 if j else 5))
    put('notes', bell(38, 5), t, 0, 0, 'far', -6, 'a face with no face: a bell', 'target', top=-19); put('notes', choir((50, 51), c - t + .4, .1, .4), t, 0, 0, 'far', -8, 'and two notes too close together', 'target', False, top=-27)
    for j in range(3): put('hits', ui(69, .11), c + .5 * j, 0, 0, 'lamps', -14, 'the crate blinks: first this' if j == 0 else None, 'crate_first' if j == 0 else None, top=-22 - j)
def F2():
    g, s1, o1, s2, o2 = (Q(n) for n in ('glass_black', 'smile1', 'off1', 'smile2', 'off2')); put('hits', K.relay(190), g, 0, 0, 'lamps', -14, 'the screen goes off', 'glass_black', top=-25)
    notes(HERS, s1 - .84, .28, glass, -23, 'nave', -8); smile(s1, o1 - s1, -20, 3, 'smile1', 'the smile: the wrong fourth note, put on'); damp(o1, 191, -21, 'off1', 'off: a finger on the rim')
    notes(HERS, s2 - .66, .22, glass, -23, 'nave', -8); smile(s2, o2 - s2, -19, 5, 'smile2', 'again, and held too long: it begins to tremble'); damp(o2, 192, -21, 'off2', 'off')
def O2(): step(Q('heel1'), 200, -17, -.15, cue='heel1', what='a magnet takes hold: heel', go=0); step(Q('heel2'), 201, -16, .15, cue='heel2', what='and heel', go=.55)
def S1():
    a, z = on('S1'), off('S1'); r = rng(9); put('notes', choir((38, 45, 53, 57), z - a, 1.2, 1.6), a, 0, 0, 'far', -7, 'the Aurora Sunset: the choir a long way off, D minor with nothing under it', None, False, top=-20.5); put('notes', bell(50, 6), a + .28 * (z - a), 0, .25, 'tunnel', -5, 'the bell again', None, top=-22); put('notes', choir((34, 46, 53, 58), .52 * (z - a), .8, 1.1), a + .5 * (z - a), 0, 0, 'far', -7, top=-21)
    for j in range(9): put('hits', K.clink(210 + j, r.uniform(380, 900), .5, .5), a + r.uniform(.05, .95) * (z - a), 0, r.uniform(-.5, .5), 'tunnel', -5, 'metal cooling' if j == 0 else None, None, False, top=r.uniform(-35, -29))
def G1():
    p, z = Q('passer'), off('G1'); T = lambda d, j: C.T('G1', d['first'] + j * d['every'])
    for j in range(int((C.LEN['G1'] - HEELS['first']) / HEELS['every']) + 1): step(T(HEELS, j), 220 + j, -20 - 2.5 * (p - .3 < T(HEELS, j) < p + .7), -.3 + .1 * j, 'hull', what='she walks on the wall: click, release' if j == 0 else None, go=HEELS['hold'])
    talk('engineer', p, p + .6, 230, -16.5, .35, 'hull', cue='passer', what='the engineer, going by the right way up: good day')
    for j in range(int((C.LEN['G1'] - HIS['first']) / HIS['every']) + 1): put('hits', K.boot(235 + j, 'iron', .8), T(HIS, j), 0, .6 - .25 * j, 'hull', -8, 'his boots, on the floor' if j == 0 else None, top=-27)
def M1():
    a, l, e, z = on('M1'), Q('table_laugh'), Q('she_enters'), off('M1'); tune(a, .36, -24, room='lamps', what='somebody at the table has a small concertina: the navigator\'s tune, and there is a note missing in it'); talk('engineer', a + .2, l - .1, 240, -24, -.4); talk('captain', l + .9, e + 1.5, 241, -25, .4); talk('engineer', e + 1.6, z - .15, 242, -25, -.4)
    put('breath', laugh('navigator', 243, 6), l, 0, .15, 'lamps', -11, 'the navigator laughs, easily', 'table_laugh', top=-18); put('breath', laugh('engineer', 244, 4), l + .3, 0, -.4, 'lamps', -11, top=-25); step(e, 245, -17.5, -.6, 'lamps', cue='she_enters', what='heels on the wall', go=.35); step(e + .62, 246, -21, -.5, 'lamps')
    for j in range(3): put('hits', K.clink(247 + j, 1900 + 200 * j, .3, .6), a + .7 + 1.7 * j, 0, .3 - .3 * j, 'lamps', -14, top=-33)
def tags(T, k, m=5, top=-31, pan=.2, dur=.8, slow=1.):
    r = rng(k)
    for j in range(m): put('hits', tag(k + j, TAG + r.choice((-5, 0, 0, 3, 7)), .7 * slow), T + slow * dur * r.beta(1.2, 2) , 0, pan + r.uniform(-.3, .3), 'lamps', -12, top=top - r.uniform(0, 5))
def F3():
    a, l, b, p = on('F3'), Q('laugh'), Q('bubble1'), Q('pop1'); put('breath', laugh('navigator', 250, 7), l, 0, .15, 'lamps', -11, 'she laughs with her head back', 'laugh', top=-17); tags(l, 251, 7); paper(b, 260); hit = C.T('F3', ROCK); talk('navigator', b, hit - .05, 261, -20, .12, cue='bubble1', what='her story: low, warm, up and down'); talk('navigator', hit + 1.25, p - .1, 265, -21, .12); put('breath', laugh('navigator', 266, 6), hit + .12, 0, .15, 'lamps', -11, 'and she laughs about it', None, top=-19)
    tune(b, (p - b) / 12.6, -25, what='her tune under it'); put('creature', boom(262, .9, 62, .8), hit, 0, 0, 'lamps', -12, 'a small ship and a rock', None, top=-23); put('hits', K.snap(263), p, 0, .1, 'lamps', -12, 'the bubble goes', 'pop1', top=-21); put('breath', laugh('navigator', 264, 3), p + .06, 0, .15, 'lamps', -11, top=-23)
def F4():
    b, s, z = Q('bubble2'), Q('shadow2'), off('F4'); paper(b, 270); talk('alison', b, z - .35, 271, -21, -.1, cue='bubble2', what='Alison: level, clear, all on one note. It goes on a little after her mouth has stopped', flat=True)
    notes((69, 77, 76, 72), b, .46, lambda m: glass(m, 2.4), -24, 'nave', -8, what='the nice story: her notes, made sweet'); put('notes', choir((39, 51), z - s, .5, .3), s, 0, -.3, 'far', -6, 'and its shadow: E flat, very low', None, False, top=-21); x = K.groan(1.6, 272, 120, 62); put('creature', soft(x, 1400), s, 0, -.3, 'far', -8, 'a claw closes', 'shadow2', top=-20)
def F5():
    a, h, l, z = on('F5'), Q('touches_burnt'), Q('laughs_again'), off('F5'); beat = (h - a - .02) / 3.; tune(a + .02, beat, -20, 0, 3, what='F, A, C')
    put('hits', tag(280, TAG - 12, 1.2, .8), h, 0, .2, 'lamps', -10, 'and in the hole a finger on burnt metal: no note, only a tick. Everything stops', 'touches_burnt', top=-21); put('breath', sigh(281, 1.0), h + .7, 0, .1, 'lamps', -16, top=-29)
    put('breath', laugh('navigator', 282, 3), l, 0, .1, 'lamps', -11, 'she laughs again, smaller', 'laughs_again', top=-19); tune(l + .1, .30, -23, 4, 10, what='and the tune goes on after the hole')
def O3():
    g, f, z = Q('tag_given'), Q('fingers_close'), off('O3'); put('hits', tag(290, TAG, 2.4), g, 0, .05, 'nave', -7, 'the blank tag: a clear D. It is the note that is missing from the tune', 'tag_given', top=-18); tune(g + .5, .36, -26, 0, 3, what='and the tune comes up to it'); put('hits', tag(290, TAG, 1.6), g + .5 + 3 * .36, 0, .05, 'nave', -7, top=-23)
    put('hits', K.leather(.35, 291) , f - .1, 0, 0, 'lamps', -14, None, 'fingers_close', False, top=-24); put('hits', K.dull(292, 150), f, 0, 0, 'lamps', -14, 'fingers close on it', 'fingers_close', top=-21)
def F6():
    n, p, z = Q('no_face'), Q('puts_one_on'), off('F6'); notes(HERS[:2], n, .75, lambda m: glass(m, 2.6), -23, 'nave', -7, cue='no_face', what='two notes, and she does not know how it goes on'); smile(p, z - p - .1, -20, 7, 'puts_one_on', 'the polite one, too late')
# ------------------------------------------------------------------------------------------------------------------------ behind the panel, and down
def H1():
    """a passage where nobody goes. The hum stays behind; her heels; somebody else's steps, on the other side of everything; then nobody"""
    a, b, g, z = Q('she_stops'), Q('shadow_by'), Q('goes_on'), off('H1'); T = [C.T('H1', u) for u in HERS1['times']]
    for j, t in enumerate(T): step(t, 700 + j, -24 + 1.5 * j, -.25 + .08 * j, 'nave', what='she turns off, away from the lamps: click, release' if j == 0 else None, go=HERS1['hold'])
    step(a + .08, 704, -21.5, 0, 'nave', 'she_stops', 'and stops', go=0)
    for j, u in enumerate(OTHER): put('hits', filt(K.boot(710 + j, 'iron', 1.), None, 420, 2), b + u, 0, -.45 + .2 * j, 'far', -4, 'somebody goes by in the lit corridor: steps, through walls' if j == 1 else None, 'shadow_by' if j > 0 else None, False, top=(-29, -26, -19, -21, -28)[j])
    put('hits', release(706), g, 0, 0, 'nave', -11, 'nobody. She lets go of the floor, and comes on', 'goes_on', top=-20)
    t = g + HERS1['on']
    while t < z - .05: step(t, 707, -21, .1, 'nave', cue='goes_on' if t < g + .5 else None, go=HERS1['hold']); t += HERS1['every']
def H2():
    """nearly nothing: skin a millimetre from metal"""
    m, d = Q('finds_mark'), TIPS; when = lambda x: d['a'] + (d['b'] - d['a']) * float(np.interp((x - d['x0']) / (d['x1'] - d['x0']), (lambda u: u * u * (3 - 2 * u))(np.linspace(0, 1, 400)), np.linspace(0, 1, 400)))
    n = N(C.T('H2', d['b']) - on('H2')); put('hits', slide_(n / SR, 720, 900, 3600), on('H2'), 0, -.1, None, 0, 'fingertips, not quite touching', None, False, top=-37)
    for j, x in enumerate(d['gaps']): put('hits', snick(721 + j, 760, .03, .8), C.T('H2', when(x)), 0, -.3 + .3 * j, None, 0, 'the gap between one plate and the next' if j == 0 else None, None, top=-30)
    for j, x in enumerate(d['screws']): put('hits', snick(725 + j, 1900 + 60 * j, .012, .1), C.T('H2', when(x)), 0, -.4 + .15 * j, None, 0, 'the heads of screws' if j == 0 else None, None, top=-35)
    put('notes', glass(HERS[0], 3.2), m, 0, 0, 'nave', -7, 'her mark: one note of the three', 'finds_mark', top=-22); put('hits', snick(730, 980, .02, .9), m + TOUCH, 0, 0, None, 0, 'she touches it', None, top=-29)
def W1():
    """close and dry: two turns of a screwdriver that is not there, four screws as one; and the plate comes off its seat like the lid of a good box"""
    s, p = Q('screws'), Q('panel_off')
    for i, (a, b) in enumerate(TURNS):
        put('notes', drawn(b - a + .15, 300 + i, (150, 196)[i], (196, 294)[i]), s + a - .03, 0, 0, 'lamps', -14, 'nobody touches it: a soft tone turns' if i == 0 else 'and turns again, higher', 'screws' if i == 0 else None, False, top=-25)
        for j in range(4): put('hits', thread_(b - a, 301 + j + 5 * i, 1150 + 170 * j + 200 * i), s + a, 0, (-.5, .5, .4, -.4)[j], None, 0, 'four screws, by the same angle at the same moment' if i + j == 0 else None, 'screws' if i == 0 else None, top=-29)
        for j in range(4): put('hits', snick(312 + j + 5 * i, (1020, 1210, 1360, 1620)[j] * (1 + .12 * i), .03, .4), s + b - .02 + .004 * j, 0, (-.5, .5, .4, -.4)[j], None, 0, 'and all four stop' if i + j == 0 else None, None, top=-26)
    put('hits', snick(320, 420, .05, 1.), p - .22, 0, 0, 'lamps', -18, 'the plate lets go of its seat', None, top=-23); put('hits', slide_(.95, 321, 260, 1700), p - .02, 0, .2, 'lamps', -16, 'it slides away', 'panel_off', False, top=-21); put('hits', K.dull(322, 105), p + .02, 0, 0, 'nave', -8, 'and there is a room behind it, a small one', 'panel_off', top=-20)
def F16():
    """what is in there; and the one time the three notes are left alone"""
    r, z = Q('rests'), off('F16')
    for j, (u, m) in enumerate(zip(COUNTS, (93, 50, 74, 57))): put('notes', V.harp(m, .5) if j in (1, 3) else glass(m, .8, j, .4), C.T('F16', u), 0, -.4 + .27 * j, 'lamps', -14, 'her eyes go over them: one, two, three, four' if j == 0 else None, None, top=-29)
    notes(HERS, r, .50, lambda m: glass(m - 12, 3.4, 0, .6), -19.5, 'nave', -7, cue='rests', what='her three notes, low, and nothing after them: no fourth, no smile'); put('notes', choir((38, 45, 53), z - r + .5, .7, .5), r, 0, 0, 'far', -8, 'a chord she can sit down in', None, False, top=-26)
def kick(k=0): n = N(.34); t = np.arange(n) / SR; return peak1(fade(np.tanh(1.6 * (np.sin(TAU * np.cumsum(43 + 110 * np.exp(-t / .022)) / SR) * np.exp(-t / .10) + .3 * filt(white(n, k), 200, 2200, 1) * np.exp(-t / .008))), .001, .05))
def snare(k=0): n = N(.30); t = np.arange(n) / SR; return peak1(fade(soft(.7 * modes((182, 331), (.12, .08), (1, .6), .3, k) + rms1(filt(white(n, k), 500, 4200, 1)) * .35 * np.exp(-t / .055), 5200), .001, .06))
def beat2(a, b, base, k, top=-22., steps=8, snares=True):
    """the slow machine beat of draft 1, one bar from a to b"""
    q = (b - a) / steps
    for i in range(steps):
        if i in (0, 5): put('creature', kick(320 + i), a + i * q, 0, 0, None, 0, 'a slow machine beat: one bar for each of the others' if i == 0 and k == 0 else None, None, top=top)
        if i in (3, 7) and snares: put('hits', snare(330 + i), a + i * q, 0, .1, 'nave', -11, top=top - 5)
    n = N(b - a); t = np.arange(n) / SR; x = osc(np.full(n, hz(base)), [(1, 1), (2, .8), (3, .5), (4, .3), (5, .2)]) * sum(np.exp(-np.maximum(t - i * q, 0) / .16) * np.clip((t - i * q) / .006, 0, 1) * np.clip(((i + 1) * q - t) / .006, 0, 1) * (t < (i + 1) * q) for i in (0, 1, 3, 4, 6)); put('notes', fade(np.tanh(x), .004, .02), a, 0, 0, None, 0, 'and a bass' if k == 0 else None, None, False, top=top - 1)
def W2():
    """the ion pistol has a room to itself: no beat, only what it is made of. The other three have the beat of draft 1, and it grows"""
    i0, io, is_, pl, r0, r1, b0, b1 = (Q(n) for n in ('ion', 'ion_opens', 'ion_shuts', 'plasma', 'rifle', 'rifle_locks', 'baton_on', 'baton_off')); T = lambda u: C.T('W2', u); z = off('W2'); dry = dict(room='lamps', send=-22)
    # ion: glass, and high
    put('hits', slide_(.45, 340, 500, 2200), i0 - .50, 0, -.1, **dry, what='out of its straps', sharp=False, top=-31); put('hits', snick(341, 880, .05, .9), i0, 0, -.1, **dry, what='the ion pistol, into her palm', cue='ion', top=-19); put('notes', glass(86, 1.4, 1, .5), i0 + .01, 0, -.1, 'lamps', -14, None, 'ion', top=-24)
    for j, u in enumerate(LAMPS3): put('notes', glass((81, 86, 93)[j], .7, j, .2), T(u), 0, -.2 + .1 * j, 'lamps', -15, 'three small lights in it: A, D, A' if j == 0 else None, None, top=-25)
    P = (74, 77, 81, 84, 86, 89); d = ION['apart'] / 7
    for j, m in enumerate(P):
        t = io + j * d * (1 - .03 * j); put('hits', snick(350 + j, hz(m), .035, .5), t, 0, -.45 + .18 * j, **dry, what='it comes apart, plate from plate from plate' if j == 0 else None, cue='ion_opens', top=-19 if j == 0 else -21.5); put('hits', slide_(.16, 357 + j, 900, 3400), t, 0, -.45 + .18 * j, **dry, sharp=False, top=-33); put('notes', glass(m, 1.8, j, .3), t, 0, -.45 + .18 * j, 'nave', -9, cue='ion_opens', top=-28)
    put('notes', awake(is_ - io - .3, 364), io + .4, 0, 0, 'nave', -12, 'and hangs there, open: a thin chord on glass', None, False, top=-29)
    a, b = ION['spin']; m_ = 15
    for j in range(m_): u = 1 - (1 - (j + .3) / m_) ** (1 / 2.4); put('hits', snick(370 + j % 3, 1750 + 45 * (j % 3), .014, .25), T(a + u * (b - a)), 0, .12, **dry, what='one piece, turned with a finger: it runs, and slows, and stops' if j == 0 else None, top=-24.5 - .15 * j)
    put('breath', soft(K.puff(374, .42), 3000), T(ION['blow']), 0, -.1, **dry, what='she blows the dust off it', sharp=False, top=-28)
    for j, m in enumerate(P[::-1]): u = (j / 6) ** .75; put('hits', snick(380 + j, hz(m), .03, .5), is_ - ION['shut'] * (1 - u), 0, .4 - .16 * j, **dry, what='and it closes, the other way round, faster' if j == 0 else None, top=-23)
    put('hits', K.slab(387, 340, .13, .25), is_, 0, 0, 'lamps', -18, 'shut, round her hand', 'ion_shuts', top=-18); put('hits', snick(388, 1175, .06, 1.), is_ + .004, 0, 0, **dry, cue='ion_shuts', top=-19); put('notes', glass(86, 2., 5, .4), is_ + .01, 0, 0, 'nave', -9, None, 'ion_shuts', top=-25)
    put('notes', fade(soft(osc(sweep(N(.35), (0, 880), (.35, 587)), [(1, 1), (2, .2)]), 3000), .03, .2), T(ION['sleep']), 0, 0, 'lamps', -14, 'it sleeps', None, False, top=-31); put('hits', release(389), T(ION['go']), 0, -.1, **dry, what='and waits in the air', top=-30)
    # plasma: the same exactness, an octave and a half down, and warm
    put('hits', slide_(.4, 390, 180, 900), pl - .42, 0, .05, **dry, sharp=False, top=-29); put('hits', snick(391, 235, .07, 1.), pl, 0, .05, 'lamps', -16, 'the plasma pistol: heavy, into her palm', 'plasma', top=-20); put('hits', K.dull(392, 120), pl, 0, .05, 'lamps', -17, None, 'plasma', top=-20)
    w, s_ = T(PLA['wakes']), T(PLA['sleeps']); put('hits', snick(393, 330, .05, .8), w, 0, .1, **dry, what='its plates part, and there is a coal in there', top=-21); put('hits', snick(394, 392, .05, .8), w + .09, 0, 0, **dry, top=-22); put('creature', ember(s_ - w + .2, 395), w, 0, .05, 'lamps', -16, None, None, False, top=-19.5); put('hits', snick(396, 262, .06, 1.), s_ + .12, 0, .05, **dry, what='shut', top=-20)
    # rifle, baton
    put('hits', K.slab(344, 260, .2, .4), r0, 0, -.3, 'lamps', -14, 'the rifle, a brick as long as an arm', 'rifle', top=-16.5)
    for j, u in enumerate(CLICKS): put('hits', K.slab(345 + j, 420 + 110 * j, .14, .5), T(u), 0, -.3 + .25 * j, 'lamps', -15, 'it opens: three clicks, each a little higher' if j == 0 else None, None, top=-17); put('hits', snick(345 + j, 1100 + 200 * j, .04, .6), T(u) + .035, 0, -.3 + .25 * j, **dry, top=-21)
    put('hits', K.slab(350, 150, .25, .8), r1, 0, .3, 'lamps', -11, 'and locks', 'rifle_locks', top=-14.5)
    for j, u in enumerate(RIFLE_FOLDS): put('hits', snick(397 + j, 620 - 110 * j, .04, .8), T(u), 0, .2 - .2 * j, **dry, what='and folds itself away' if j == 0 else None, top=-22)
    beat2(pl, r0, 38, 0, -25., snares=False); beat2(r0, r1, 41, 1, -22.5); beat2(r1, b0, 36, 2, -21.5, 6); beat2(b0, b1, 39, 3, -20.5, 6, False)
    put('notes', choir((50, 53, 57), b0 - pl, 2.2, .1), pl, 0, 0, 'far', -7, 'the choir, under the beat', None, False, top=-27); put('notes', choir((51, 54, 58), b1 - b0, .1, .05), b0, 0, 0, 'far', -7, 'and up a semitone', None, False, top=-24)
    L = b1 - b0; put('hits', crack(351, 900, .6), b0, 0, 0, 'nave', -11, 'the baton', 'baton_on', top=-15.5); put('hits', current(L, 352, sweep(N(L), (0, 60), (.12, 110), (L, 108)), .6), b0, 0, 0, 'nave', -13, None, 'baton_on', False, top=-18.5); put('hits', K.relay(353), b1, 0, 0, 'nave', -8, 'off', 'baton_off', top=-16.5)
def F17():
    """a breath that is not taken. It begins, and stops; then nothing at all (silence() sees to that); then a little of it is given back"""
    a, r = Q('at_lips'), Q('refuses'); put('hits', K.clink(400, 1500, .06, .8), a - .10, 0, 0, None, 0, 'metal against a tooth', None, top=-30); x = sharp_breath(401, .62, 760); put('breath', x[:N(.40)], a - .30, 0, 0, None, 0, 'she begins to breathe in, and stops before there is any breath in it', 'at_lips', False, top=-23)
    put('breath', sigh(402, .75), r + LOWER, 0, 0, 'lamps', -17, 'it goes down: a very small breath out', 'refuses', False, top=-27); put('creature', K.heart(403), r + LOWER + .62, 0, 0, None, 0, 'and her heart, once', None, top=-27)
def W3():
    """from inside the hole. The tag plays three notes of somebody else's tune, and the plate shuts on the third"""
    l, h = Q('tag_left'), Q('plate_home'); shut = h + SHUT; put('hits', tag(410, TAG, 1.8), l, 0, .05, 'lamps', -13, 'she lets go of the tag: its D, tiny', 'tag_left', top=-22); t0 = l + .42; q = (shut - t0) / 3.25
    for m, b in ((65, 0), (69, 1.5), (72, 2.)): put('notes', filt(V.harp(m + 12, 1.2), None, 5000), t0 + b * q, 0, .05, 'lamps', -14, top=-28); put('notes', tag(411, m + 12, 2.6), t0 + b * q, 0, .05, 'lamps', -12, 'F, A, C, on the tag: the navigator\'s tune, as far as the hole in it' if b == 0 else None, None, top=-25)
    put('hits', slide_(SHUT, 414, 200, 1300), h, 0, .1, None, 0, 'the plate comes over', 'plate_home', False, top=-23); put('hits', K.slab(415, 170, .16, .1), shut, 0, 0, None, 0, 'and shuts. The note is cut in the middle', None, top=-20)
def H3():
    """the wall is a wall again"""
    h, a = Q('holster'), on('H3'); put('hits', thread_(C.T('H3', HOME3) - a, 420, 1300), a, 0, .1, 'lamps', -17, 'four screws, going home', None, False, top=-29); [put('hits', snick(421 + j, 1500 - 130 * j, .03, .5), C.T('H3', HOME3) - .02 + .005 * j, 0, .1 * j, 'lamps', -17, top=-26) for j in range(4)]
    put('hits', K.leather(.30, 426), h - .26, 0, .05, 'lamps', -16, None, None, False, top=-27); put('hits', snick(427, 700, .06, 1.), h, 0, .05, 'lamps', -14, 'the pistol, into its holster: one good click', 'holster', top=-17); put('notes', glass(86, 1.2, 2, .3), h + .01, 0, .05, 'nave', -10, None, 'holster', top=-27)
    for j, u in enumerate(OFF3): step(C.T('H3', u), 430 + j, -20 - 2.5 * j, -.15 * j, 'nave', what='and she goes' if j == 0 else None, go=.19)
def ringing(a, b, top, k, cue=None, what=None):
    """being without it: everything too sharp. A high thin pair of notes (2.5 kHz, not higher), beating"""
    n = N(b - a); t = np.arange(n) / SR; x = (np.sin(TAU * 2489 * t) + np.sin(TAU * (2489 + 7 + 3 * t / t[-1]) * t)) * np.sin(np.pi * np.clip(t / t[-1], 0, 1)) ** .7; put('creature', fade(x, .05, .05), a, 0, .1, None, 0, what, cue, False, top=top)
def F7():
    t, s, z = Q('tremor'), Q('steadies'), off('F7'); ringing(t, s + .15, -27, 360, 'tremor', 'something is wrong: a thin ringing, two notes beating')
    for j in range(4): put('creature', K.heart(361 + j), t + j * (s - t) / 4.2, 0, 0, None, 0, 'and her heart, quick' if j == 0 else None, 'tremor' if j == 0 else None, top=-20)
    put('breath', breath(1.3, .5, 365, shake=.9, body=0, ticks=0, wet=.2, tight=.6), t + .1, 0, 0, 'lamps', -16, top=-26); put('breath', sigh(366, .9), s, 0, 0, 'lamps', -15, 'she has it in hand', 'steadies', False, top=-22); put('notes', glass(HERS[0], 2.2), s, 0, 0, 'nave', -8, None, 'steadies', top=-22)
def O4():
    o, p = Q('one_left'), Q('pocket'); [put('hits', ui(77 - 2 * j, .09), C.T('O4', u), 0, 0, 'lamps', -14, 'the doses count down' if j == 0 else None, None, top=-25) for j, u in enumerate(COUNT)]; put('hits', K.clink(370, 1500, .12, .7), o - .3, 0, 0, 'lamps', -14, top=-26); put('notes', glass(82, 2.4), o, 0, 0, 'nave', -7, 'one left: one drop of glass, B flat', 'one_left', top=-20); put('breath', sharp_breath(371, .5, 700), o + .7, 0, 0, 'lamps', -16, 'she nearly', None, False, top=-28); put('hits', K.cloth(.45, 372, 400, 2800), p - .08, 0, .1, 'lamps', -14, 'into the pocket', 'pocket', False, top=-21); put('hits', K.dull(373), p + .2, 0, .1, 'lamps', -14, cue='pocket', top=-23)
def G2():
    a, z = on('G2'), off('G2'); m = 6
    for j in range(m): T = a + (j + .3) * (z - a) / m; put('creature', K.passing(380 + j, .8, 110), T - .29, 0, 0, 'hull', -14, 'down the tube: a lamp goes by, and a lamp' if j == 0 else None, None, False, top=-23 + .5 * j)
    lay('creature', soft(rumble(z - a, 387, 40, 200, 5), 600), a, [(a, -34), (z, -24)]); put('notes', choir((38, 45), z - a + .2, 1., .3), a, 0, 0, 'far', -7, top=-24)
def T2():
    a, z = on('T2'), off('T2'); r = rng(4); m = 7
    for j in range(m): x = current(.34, 390 + j, sweep(N(.34), (0, 150), (.34, 78)), .8); put('hits', filt(x, None, 1300), a + j * (z - a) / m, 0, -.5 + j / m, 'tunnel', -3, 'marks of a blade in the wall, one after another: the sound of the spade, long ago' if j == 0 else None, None, False, top=-24)
    put('creature', boom(398, 2.4, 41, .1), a, 0, 0, 'tunnel', -10, top=-24)
def G3():
    s, r = Q('spanner_goes'), Q('skin_rings'); a = on('G3'); put('creature', boom(400, 2.6, 36.7, .1), a, 0, 0, 'tunnel', -10, top=-26); put('notes', choir((38, 44, 50), off('G3') - a, 1., .5), a, 0, 0, 'far', -7, 'the engine room is open on one side: a chord with a hole through it', None, False, top=-25)
    put('hits', K.clink(401, 780, .7, .3), s, 0, -.1, 'nave', -9, 'a spanner, let go', 'spanner_goes', top=-20); put('hits', skin(402, .7), r, 0, .45, 'tunnel', -9, 'the skin of light takes it: rings, going outward', 'skin_rings', top=-17)
def O5():
    k, d, g, z = Q('key'), Q('dial'), Q('gyros'), off('O5'); put('hits', K.slab(410, 420, .16, .5), k, 0, -.2, 'lamps', -11, 'a key', 'key', top=-19); m = 7
    for j in range(m): u = j / m; put('hits', K.relay(411 + j), d + u * DIALLED, 0, -.2, 'lamps', -13, 'a dial: one click for each lamp' if j == 0 else None, 'dial', top=-22); put('hits', ui(62 + 2 * j, .16), d + u * DIALLED + .03, 0, -.3 + .08 * j, 'lamps', -13, top=-26)
    n = N(z - g + .02); put('creature', soft(osc(sweep(n, (0, 28), (n / SR, 74)), [(1, 1), (2, .9), (3, .6), (4, .4), (6, .25)]), 1200) * line(n, (0, .5), (n / SR, 1)), g, 0, 0, 'nave', -13, 'great wheels begin to turn', 'gyros', False, top=-19); put('creature', K.hull_thump(419), g, 0, 0, 'nave', -11, cue='gyros', top=-18)
def F8():
    r, z = Q('remembers'), off('F8'); put('places', prairie(z - r + .02, 420) * line(N(z - r + .02), (0, .1), (z - r, 1))[:, None], r, 0, 0, None, 0, 'wind, where there is none', 'remembers', False, top=-23); put('notes', bell(57, 3), r, 0, 0, 'nave', -7, None, 'remembers', top=-23)
def D5():
    a, t, m, z = on('D5'), Q('they_talk'), Q('mother_looks'), off('D5'); talk('anarchist', t, t + 1.5, 430, -20, .3, 'far', -18, 'they_talk', 'three people talking over one another: the one in the mask, quick'); talk('mother', t + 1.1, m - .15, 431, -22, .05, 'far', -18, what='the mother, slow and dark'); talk('alison', t + 1.7, z - .2, 432, -22, -.35, 'far', -18, what='and Alison, level', flat=True); talk('anarchist', m + .5, z - .3, 433, -23, .3, 'far', -18, ask=True)
    put('notes', choir((50, 57), m - a, .8, .4), a, 0, 0, 'far', -7, top=-26); put('notes', bell(51, 3.5), m, 0, 0, 'far', -6, 'she looks a moment too long: a bell on the wrong note', 'mother_looks', top=-17)
def D6():
    o, l, z = Q('opens'), Q('lamp_goes_down'), off('D6'); put('creature', soft(K.groan(1.5, 440, 95, 38), 1500), o, 0, 0, 'far', -9, 'the ground opens', 'opens', top=-16); put('hits', dirt(441, .8), o + .05, 0, 0, 'far', -13, top=-22)
    n = z - l; put('hits', K.ratchet(n, 442, 11), l, 0, .1, 'far', -11, 'a cable runs down, tooth by tooth', 'lamp_goes_down', top=-14.5); [put('notes', filt(V.harp(m, 1.6), None, 4000), l + j * n / 5, 0, .1, 'far', -4, top=-26) for j, m in enumerate((81, 76, 72, 69, 64))]
def D7():
    b, z = Q('bones'), off('D7'); put('notes', choir((26, 38, 39, 45), z - b + .1, .5, .25), b, 0, 0, 'tunnel', -8, 'bones: the choir as low as it goes, and slow, D against E flat', 'bones', False, top=-16); put('creature', boom(450, 2.6, 33, .1), b, 0, 0, 'tunnel', -10, None, 'bones', top=-21); put('creature', soft(K.groan(1.5, 451, 60, 34), 700), b + .5, 0, -.2, 'tunnel', -6, 'something very long settles', None, False, top=-21)
def S2():
    t, z = Q('turn_begins'), off('S2'); [put('creature', K.puff(460 + j, .5), t + .2 * j, 0, (-.6, .6)[j % 2], 'tunnel', -9, 'gas, to one side: the ship begins to turn' if j == 0 else None, 'turn_begins' if j == 0 else None, top=-18 - 2 * j) for j in range(2)]; [put('creature', K.puff(463 + j, .5), C.T('S2', PUFF2) + .06 * j, 0, (.6, -.6)[j], 'tunnel', -9, 'and to the other side: it stops turning' if j == 0 else None, None, top=-19 - 2 * j) for j in range(2)]
    n = N(z - t); p = line(n, (0, -.5), (n / SR, .6)); x = np.c_[[osc(np.full(n, hz(m)) * line(n, (0, 1), (n / SR, 1.5)), [(1, 1), (2, .6), (3, .4), (5, .2)]) for m in (26, 26.08)]].T; put('creature', soft(x, 900) * np.c_[1 - .5 * p, 1 + .5 * p] * line(n, (0, 0), (.8, .8), (n / SR, 1))[:, None], t, 0, 0, 'tunnel', -10, 'a very large thing goes round, end for end', None, False, top=-19)
    put('notes', choir((38, 45, 50, 53), z - t, 1., .3), t, 0, 0, 'far', -7, top=-22)
# ------------------------------------------------------------------------------------------------------------------------ found out
def F9():
    a, s, z = on('F9'), Q('sees_panel'), off('F9'); tune(a + .1, (s - a - .12) / 3, -20, 0, 3, what='she has come in: her tune, F, A, C'); put('hits', K.relay(470), s, 0, -.3, 'nave', -9, None, 'sees_panel', top=-22); put('notes', choir((45, 51), z - s, .15, .2), s, 0, -.2, 'far', -7, 'and where the hole is she sees the panel: two notes that do not go together', 'sees_panel', False, top=-19.5); tags(s, 471, 3, -31)
def F10():
    b, k, s, z = Q('bluff'), Q('bluff_breaks'), Q('smile_off'), off('F10'); paper(b, 480); talk('alison', b, s - .30, 481, -20.5, -.15, 'nave', cue='bluff', what='Alison explains, level as ever', flat=True); smile(b, k - b, -23, 11, 'bluff', 'with the smile under it')
    notes(HERS, b + .15, .30, lambda m: glass(m, 2.), -24, 'nave', -8); r = rng(12)
    for j in range(14): T = k + .66 * (s - k) * (j / 14) ** 1.2; put('notes', glass(r.choice((93, 88, 87, 81, 76, 75, 74, 70)), .5 + .3 * r.random(), j, 1.3), T, 0, r.uniform(-.6, .6), 'nave', -8, 'the glass cracks and comes down in pieces' if j == 0 else None, 'bluff_breaks' if j == 0 else None, top=(-18 if j == 0 else -23 - .3 * j)); 
    put('hits', K.snap(482), k, 0, 0, 'nave', -10, None, 'bluff_breaks', top=-18); put('hits', snick(484, 640, .05, .8), s, 0, 0, 'lamps', -14, None, 'smile_off', top=-20.5); damp(s, 483, -22, 'smile_off', 'off: the glass stops, the shadow does not'); put('notes', choir((38, 39), z - s + .2, .5, .3), s, 0, -.3, 'far', -7, 'the shadow stays', None, False, top=-24)
def G4():
    o = Q('inhaler_out'); [put('hits', K.clink(490 + j, 1350 + 90 * j, .22, .5), o + .37 * j, 0, .0, 'nave', -9, 'a small light thing turning over in the air' if j == 0 else None, 'inhaler_out' if j == 0 else None, top=-19 - 1.6 * j) for j in range(6)]; put('notes', glass(82, 2.4), o, 0, 0, 'nave', -7, 'the B flat of the one breath left', 'inhaler_out', top=-20)
def O6(): b = Q('band'); put('notes', choir((50, 56, 62), off('O6') - b + .1, .08, .2), b, 0, 0, 'far', -7, 'the red band: the choir, a tritone', 'band', False, top=-18); put('notes', bell(44, 3), b, 0, 0, 'far', -7, None, 'band', top=-20)
def F11():
    k, s, z = Q('knows_drug'), Q('steps_back'), off('F11'); put('breath', sharp_breath(500, .4, 800), k - .12, 0, .2, 'nave', -11, 'the navigator breathes in', 'knows_drug', top=-17); tags(k, 501, 6, -29, .3); talk('navigator', k + .5, s - .1, 502, -21, .2, 'nave', what='one word, not laughing', ask=True); step(s, 503, -18.5, .3, 'nave', cue='steps_back', what='a step back, and another', go=.3); step(s + .55, 504, -20, .4, 'nave', go=0)
    ringing(k, z, -33, 505)
def baton(T, x, pan, cue=None, what=None, top=-18.5): put('hits', x if x.ndim == 2 else st(x), T, 0, pan, 'nave', -14, what, cue, False, top=top)
def G5():
    """it is lit behind her back; two steps; and it comes at us"""
    b, s, z = Q('baton2'), Q('swing'), off('G5'); put('hits', crack(510, 900, .5), b, 0, -.3, 'nave', -10, 'the baton is lit, behind her back', 'baton2', top=-14.5)
    n = N(s - b); put('hits', current(s - b, 511, sweep(n, (0, 70), (.1, 110), (s - b - .3, 112), (s - b, 96)), .6) * line(n, (0, .7), (1.0, .5), (s - b - .1, 1.), (s - b, .6))[:, None], b, 0, -.2, 'nave', -13, 'it buzzes for as long as somebody holds it', None, False, top=-20)
    for j, u in enumerate(STEPS5): step(C.T('G5', u), 512 + j, -18 + j, -.2 + .1 * j, 'nave', what='two hard steps' if j == 0 else None, go=0); put('creature', kick(515 + j), C.T('G5', u), 0, 0, None, 0, top=-19)
    put('breath', sharp_breath(517, .30, 1000), s - .36, 0, -.1, 'nave', -13, top=-22)
    n = N(z - s); u = np.arange(n) / n; e = np.clip(u / .30, 0, 1) ** 1.2 * (1 - .35 * np.clip((u - .5) / .5, 0, 1)); w = (filt(white(n, 518), 260, 1500, 1) * (1 - u) + filt(white(n, 519), 500, 2800, 1) * u) * e; put('hits', w, s, 0, 0, 'nave', -12, 'the swing: air', 'swing', False, top=-14); put('hits', current(z - s, 520, sweep(n, (0, 100), (.55 * n / SR, 205), (n / SR, 150)), .6) * e[:, None], s, 0, 0, 'nave', -14, 'and current, coming at us', 'swing', False, top=-16.5)
def G8():
    """caught. Two people who do not move, and what it costs"""
    c, e, z = Q('caught'), Q('eyes_heels'), off('G8'); put('creature', boom(513, .7, 66, 1.2), c, 0, .1, 'nave', -12, 'a wrist, caught', 'caught', top=-16); put('hits', K.dull(514, 170), c, 0, .1, 'nave', -11, None, 'caught', top=-16); tags(c, 515, 8, -27, .3, .8)
    n = N(e - c + .12); x = current(n / SR, 521, sweep(n, (0, 104), (.3, 112), (n / SR, 116)) * (1 + .012 * wander(n, 7, 523)), .75) * line(n, (0, .5), (.3, .9), (e - c, 1.1), (n / SR, .0))[:, None]; put('hits', x, c, 0, 0, 'lamps', -18, 'the baton, a hand from her face: close', None, False, top=-18.5)
    for j in range(3): put('hits', K.leather(.55, 524 + j, .4 + .1 * j, .8), c + .30 + .60 * j, 0, (-.3, .3, -.1)[j], 'lamps', -14, 'leather, and joints: they strain' if j == 0 else None, None, False, top=-22 + j)
    for j, (w, u) in enumerate((('alison', .45), ('navigator', 1.05), ('alison', 1.60))): p = 1.5 if w == 'alison' else 1.25; q = .42; m = N(q); y = osc(np.full(m, WHO[w]['f0'] * p) * (1 + .05 * wander(m, 22, 530 + j)), [(h, h ** -1.1) for h in range(1, 9)]); put('breath', filt((.5 * rms1(y) + .8 * rms1(filt(white(m, 533 + j), 500, 2400, 1))) * np.sin(np.pi * np.arange(m) / m) ** .7, 220, 1700), c + u, 0, (-.3, .3, -.3)[j], 'lamps', -14, 'breath held behind teeth' if j == 0 else None, None, False, top=-24)
    put('notes', choir((38, 45, 51), e - c + .2, .5, .2), c, 0, 0, 'far', -7, top=-23)
    n = N(z - e); put('hits', filt(current(z - e, 536, 116, .5), 900, 3200) * line(n, (0, .7), (z - e, .45))[:, None], e, 0, 0, None, 0, 'the hum goes thin', None, False, top=-27); magnet(e, z - e, -17.5, 'eyes_heels', 'and there is another one under it: the magnet she stands by')
def magnet(T, d, top, cue=None, what=None): n = N(d); t = np.arange(n) / SR; put('creature', fade(osc(np.full(n, 293.7), [(1, 1), (2, .4), (3, .3), (.5, .5)]) * (1 + .25 * np.sin(TAU * 14.7 * t)) * np.clip(t / .06, 0, 1), .01, .012), T, 0, -.15, None, 0, what, cue, False, top=top)
def G9():
    """her heel; and after that there is no floor in the sound either: silence() takes everything low away till she is thrown"""
    a, m, l, g, z = on('G9'), Q('magnet_off'), Q('baton_loose'), Q('baton_gone'), off('G9'); w = C.T('G9', ARC); magnet(a, m - a, -17, None, 'the magnet, close'); put('hits', K.leather(.3, 540, .5, .8), C.T('G9', .2), 0, .2, 'lamps', -16, None, None, False, top=-27)
    put('hits', K.slab(541, 190, .22, .6), m, 0, .1, 'lamps', -12, 'a boot against a heel', 'magnet_off', top=-12.5); put('creature', boom(542, .5, 70, 1.), m, 0, .05, None, 0, None, 'magnet_off', top=-15); put('creature', powerdown(.75, 543), m + .02, 0, -.05, 'lamps', -14, 'and the magnet runs down. There is no floor', 'magnet_off', False, top=-16)
    n = N(l - w); u = np.arange(n) / n; e = np.sin(np.pi * np.clip(u * .62, 0, 1)); p = line(n, (0, -.7), (n / SR, .55)); y = (filt(white(n, 544), 320, 1300, 1) + .8 * res(white(n, 545), 700, 3)) * e; put('hits', np.c_[y * (1 - p), y * (1 + p)], w, 0, 0, 'nave', -11, 'round, by the wrist, in one arc: air, from the left to the right', None, False, top=-17)
    x = current(n / SR, 546, sweep(n, (0, 104), (n / SR, 168)), .6) * e[:, None]; put('hits', x * np.c_[1 - p, 1 + p], w, 0, 0, 'nave', -14, None, None, False, top=-20); put('notes', choir((62, 69, 74, 75), z - w + .1, .5, .1), w, 0, 0, 'far', -5, 'a choir with nothing under it', None, False, top=-22); put('breath', sharp_breath(547, .4, 1050), w + .05, 0, -.2, 'nave', -11, top=-22)
    put('hits', K.slab(548, 420, .16, .6), l, 0, .15, 'nave', -9, 'it is out of her hand', 'baton_loose', top=-13); n = N(g - l); t = np.arange(n) / SR; x = current(g - l, 549, sweep(n, (0, 150), (g - l, 128)), .6) * ((.45 + .55 * np.cos(TAU * 2.2 * t) ** 2) * line(n, (0, 1), (g - l, .45)))[:, None]; p = line(n, (0, .1), (g - l, .7)); put('hits', x * np.c_[1 - p, 1 + p], l, 0, 0, 'tunnel', -14, 'it turns over and over, going away', None, False, top=-20)
    put('hits', skin(550, 1.), g, 0, .55, 'tunnel', -9, 'gone, through the light', 'baton_gone', top=-14.5)
def G10():
    """there is a wall. Then two people breathing, and an open hand"""
    t, o, z = Q('thrown'), Q('offers'), off('G10'); put('creature', boom(560, 1.3, 50, 1.6), t, 0, -.2, 'nave', -11, 'she is thrown against the panel: everything low comes back at once', 'thrown', top=-13); put('hits', K.grip(561), t, 0, -.2, 'nave', -11, None, 'thrown', top=-13); put('hits', breaking(562), t + .015, 0, -.1, 'nave', -11, 'lamps break; the pieces do not fall', 'thrown', top=-17)
    for j, u in enumerate((.34, .62, 1.02)): put('hits', soft(K.spit(565 + j, .2), 4000), t + u, 0, -.4 + .3 * j, 'nave', -13, 'and go out, one after another' if j == 0 else None, None, top=-27 - 2 * j)
    put('breath', sigh(568, .5), t + .05, 0, -.2, 'nave', -12, top=-19); T, k = t + .75, 0
    while T < z - .5: put('breath', pant(570 + 2 * k, .72 + .05 * k), T, 0, .4, 'far', -8, 'the navigator, a long way off, getting her breath' if k == 0 else None, None, False, top=-26 - 1.2 * k); T += 1.22; k += 1
    T, k = t + 1.25, 0
    while T < o: put('breath', pant(580 + 2 * k, .6, 850), T, 0, -.3, 'lamps', -15, 'Alison, near' if k == 0 else None, None, False, top=-28); T += .95; k += 1
    q = (z - o) / 3.35
    for m, a, d in ((65, 0, 1.45), (69, 1.5, .48), (72, 2., 2.)): x = to_cut(reed(m, d * q, 0, 200), o + a * q, z); put('notes', x, o + a * q, 0, .25, 'lamps', -10, 'the warm tune: F, A, C. She means it' if a == 0 else None, 'offers' if a == 0 else None, top=-18.5); put('notes', to_cut(reed(m - 12, d * q, 0, 230), o + a * q, z), o + a * q, 0, .15, 'lamps', -10, top=-26)
def to_cut(x, T, T1): return fade(x[:max(1, N(T1 - T))], .0004, .008)
SLOWEST = 1.45                                           # seconds from one beat of her heart to the next, when it is slowest
def quiet():
    """F12 to the shot. The world goes away; her heart; the pistol comes; then not even that"""
    s, shot = Q('slow'), Q('shot'); a = s; j = 0; gap = 1.0
    n = N(1.1); put('creature', soft(osc(sweep(n, (0, 146), (1.1, 30)), [(1, 1), (2, .5), (3, .3)]), 900) * line(n, (0, 1), (1.1, .2)), s, 0, 0, 'nave', -12, 'everything runs down', 'slow', False, top=-22)
    while a < shot - 1.70: put('creature', K.heart(550 + j), a + .35, 0, 0, None, 0, 'her heart, and it gets slower' if j == 0 else None, 'slow' if j == 0 else None, top=-23 - .3 * j); a += gap; gap = min(SLOWEST, gap + .12); j += 1
def O7():
    m, h = Q('pistol_moves'), Q('pistol_home'); put('notes', drawn(h - m, 560, 98, 294), m, 0, .1, 'far', -9, 'the slide again: it comes to her by itself', 'pistol_moves', False, top=-26); put('hits', release(561), m, 0, .1, 'lamps', -13, None, 'pistol_moves', top=-26); put('hits', K.palm(562), h, 0, 0, 'lamps', -13, 'into the palm', 'pistol_home', top=-22); put('hits', K.clink(563, 900, .12, .8), h + .01, 0, 0, 'lamps', -14, None, 'pistol_home', top=-25)
def G6():
    s, h, z = Q('shot'), Q('hit'), off('G6'); d = h - s
    put('hits', crack(570, 1500, .7), s, 0, -.35, 'far', -10, 'one shot', 'shot', top=-10); put('creature', boom(571, 1.0, 58, 1.6), s, 0, -.2, 'far', -13, None, 'shot', top=-13)
    n = N(d); p = line(n, (0, -.6), (d, .4)); x = osc(sweep(n, (0, 620), (d, 210)), [(1, 1), (2, .5), (3, .35), (5, .15)]) * (1 + .4 * np.sin(TAU * np.cumsum(sweep(n, (0, 34), (d, 15))) / SR)); x = np.c_[x * (1 - p), x * (1 + p)] * line(n, (0, 1), (.4, .55), (d, .9))[:, None]; put('hits', soft(x, 3200), s, 0, 0, 'far', -10, 'the bolt goes across, slowly, and sinks as it goes', None, False, top=-18)
    for j in range(7): put('hits', tag(575 + j, TAG - 12 + (0, 3, -5, 7, 0, -2, 3)[j], 2.6), s + d * (.52 + .06 * j), 0, .3, 'far', -8, 'it pushes her tags aside, one after another' if j == 0 else None, None, False, top=-24)
    put('creature', boom(580, 1.9, 47, 1.), h, 0, .35, 'far', -9, 'it arrives: low, and soft', 'hit', top=-14); put('hits', K.dull(581, 110), h, 0, .35, 'far', -10, None, 'hit', top=-15); put('breath', sigh(582, 1.5), h + .12, 0, .35, 'far', -8, 'the air goes out of her', None, False, top=-21)
    c = h + CORD; put('hits', K.snap(583), c, 0, .2, 'far', -8, 'a cord breaks', None, top=-19); put('hits', tag(584, TAG - 12, 2., .6), c + .05, 0, .1, 'far', -7, top=-22); [put('notes', reed(m, 1.2, .4, 585), h + .5 + .55 * j, 0, .4, 'far', -5, 'F, A', None, False, top=-26) for j, m in enumerate((65, 69))]
def G7():
    t, g, z = Q('through'), Q('gone'), off('G7'); put('hits', skin(590, 1.3, 4.), t, 0, .3, 'tunnel', -8, 'through the light: the rings, large', 'through', top=-14); put('creature', boom(591, 2.4, 38, .1), t, 0, .3, 'tunnel', -10, None, 'through', top=-20); put('notes', choir((38, 45, 53), z - t + .1, .9, .4), t, 0, 0, 'far', -6, top=-22); put('hits', tag(592, TAG, 3.), g, 0, .4, 'tunnel', -4, 'a tag, far out: D', 'gone', top=-17)
def S3():
    a, b, h, z = on('S3'), Q('burn'), Q('body_ahead'), off('S3'); stop = Q('hair_falls') if 'F13' in CUTS else z
    n = N(b - a); put('creature', rumble(b - a, 600, 40, 300, 6) * (np.arange(n) / n)[:, None] ** 2.5, a, 0, 0, None, 0, 'the bell draws breath', None, False, top=-19); put('hits', K.relay(601), b - .22, 0, 0, 'tunnel', -10, top=-20)
    L = stop - b; x = burning(L, 602, 1.); lay('creature', x, b, [(b, -7), (b + 1.6, -7.5), (h - .25, -9), (h + .35, -14.5), (z - .4, -15.), (z, -12.), (stop, -12.)], room='tunnel', send=-17, what='the engine burns', cue='burn')
    put('creature', boom(603, 3.2, 36.7, 1.), b, 0, 0, 'tunnel', -11, 'ignition', 'burn', top=-13); put('notes', choir((38, 45, 50, 57), h - b + .6, .05, 1.), b, 0, 0, 'far', -9, 'with the choir in it', 'burn', False, top=-15)
    q = (z - h) / 7.2; tune(h, q, -13.5, 0, 6, .85, 'tunnel', -9, .3, what='her tune once more, thin, outside, going away. It does not get to the end', cue='body_ahead')
WEIGHT = .95                                             # the silence at `hair_falls` lasts this long
def F13():
    h, e, z = Q('hair_falls'), Q('eyes_down'), off('F13'); w = h + WEIGHT; put('creature', boom(610, 4.2, hz(WAITED), .15), w, 0, 0, 'far', -14, 'weight: the D that everybody was waiting for, four octaves too low', None, top=-14.5); put('hits', K.cloth(.5, 611, 300, 1800, 3), w - .03, 0, 0, None, 0, None, None, False, top=-24)
    put('creature', K.hull_thump(612), w + .55, 0, .3, 'hull', -9, 'the ship takes it up', None, top=-19); put('breath', sigh(613, 1.6), w + .9, 0, 0, 'lamps', -15, 'she lets a breath go', None, False, top=-25); notes(HERS, e, .55, lambda m: glass(m - 12, 3.), -19, 'nave', -7, cue='eyes_down', what='her three notes, an octave down: they have weight too')
def silence():
    """after the desk: what has to be nothing"""
    h = Q('hair_falls') if 'F13' in CUTS else None; s = Q('shot') if 'G6' in CUTS else None
    if h: D.gate(h - .012, h + WEIGHT - .035, .012, .004)
    if s: D.gate(s - .85, s - .0012, .09, .0008)
    if 'F17' in CUTS: D.gate(Q('at_lips') + .09, Q('refuses') + LOWER - .06, .03, .12)                                    # the breath that is not taken
    if 'W3' in CUTS: D.gate(Q('plate_home') + SHUT + .10, off('W3'), .05, .01)                                          # shut: we are inside
    if {'G9', 'G10'} <= CUTS:                                                                                            # no floor: nothing under 250 Hz from the magnet's last word to the wall
        a, b = Q('magnet_off') + .16, Q('thrown') - .001; i, j = int(a * SR), int(b * SR); n = j - i; w = np.clip(np.arange(n) / N(.25), 0, 1); w = (w * w * (3 - 2 * w))[:, None]
        for k in K.STEMS: y = D.stem[k][i:j].astype(float); D.stem[k][i:j] = y * (1 - w) + filt(filt(D.stem[k][max(0, i - SR):j].astype(float), 250, None, 4), 200, None, 4)[-n:] * w
# ------------------------------------------------------------------------------------------------------------------------ there is a down
def O8():
    l, t = Q('tag_lands'), Q('tag_taken'); [put('hits', tag(620 + j, TAG - 12, 1.4 * .7 ** j, .35) * (1 if j else 1), l + dt, 0, .05, 'hull', -8, 'the burnt tag falls on iron: D again, cracked. It bounces, and lies' if j == 0 else None, 'tag_lands' if j == 0 else None, top=-15 - 3.5 * j) for j, dt in enumerate((0, *BOUNCES))]; put('hits', K.clink(626, 620, .4, .4), l, 0, .05, 'hull', -9, None, 'tag_lands', top=-19)
    put('hits', K.scrape(.28, 627, 700, 3000, 60, .5), t - .1, 0, 0, 'hull', -10, 'fingers, metal on the floor', 'tag_taken', top=-19); tune(t + .35, .42, -27, 0, 3, .5, 'far', -5)
def M2():
    a, k, s, z = on('M2'), Q('they_ask'), Q('she_comes'), off('M2'); put('notes', choir((38, 43, 50, 58), z - a, .8, .6), a, 0, 0, 'far', -7, 'the bridge: G minor over the engine', None, False, top=-24); talk('engineer', k, s - .4, 630, -19.5, .35, cue='they_ask', what='the engineer asks: where is she?', ask=True); talk('captain', k + 1.0, s + .5, 631, -21, -.3, ask=True)
    for j in range(4): put('hits', K.boot(632 + j, 'iron', .7), s + .42 * j, 0, -.6 + .15 * j, 'lamps', -11, 'Alison\'s steps: she walks now, like anybody' if j == 0 else None, 'she_comes' if j == 0 else None, top=-17 - .7 * j)
    talk('engineer', s + 1.3, z - .1, 637, -21, .35, what='and they are glad to see her')
def F14():
    s, w, z = Q('studies'), Q('worry_on'), off('F14'); talk('engineer', on('F14') + .1, w - .5, 640, -23, .4); notes(HERS, s, (w - s) / 3.4, lambda m: glass(m - 12, 2.4), -20, 'nave', -7, cue='studies', what='her three notes: she looks how it is done')
    q = .42; put('notes', held(73, q, 13), w, 0, 0, 'nave', -11, 'worry, put on in two steps: not this one', 'worry_on', top=-19); put('notes', glass(73, 1.2), w, 0, 0, 'nave', -9, None, 'worry_on', top=-19); smile(w + q, z - w - q - .1, -20, 15, None, 'this one: E flat'); talk('alison', w + 1.0, z - .1, 641, -22, -.1, what='and says something', flat=True)
def M3():
    a, w, c, z = on('M3'), Q('screen_wreck'), Q('screen_crate'), off('M3'); m = 3
    for j in range(m): T = w + j * (c - w) / m; n = N(.9); t = np.arange(n) / SR; put('notes', soft(np.sin(TAU * 587.3 * t) * np.exp(-t / .2) * np.clip(t / .006, 0, 1) + .4 * np.sin(TAU * 440 * t) * np.exp(-t / .3) * np.clip(t / .006, 0, 1)), T, 0, .1, 'far', -5, 'the screen looks for something alive: a ping, and nothing comes back' if j == 0 else None, 'screen_wreck' if j == 0 else None, top=-19 - 2 * j)
    put('notes', choir((38, 39, 45), z - w, 1.4, .4), w, 0, 0, 'tunnel', -9, 'something huge and flat', None, False, top=-22); talk('captain', a + .15, w - .15, 650, -23, -.4)
    for j in range(3): put('hits', ui(69, .11), c + .5 * j, 0, .1, 'lamps', -13, 'one small square: the blink of the crate, as on her tablet' if j == 0 else None, 'screen_crate' if j == 0 else None, top=-18 - j)
def S4():
    a, c, z = on('S4'), Q('crate_lit'), off('S4'); put('creature', soft(K.groan(2.6, 660, 70, 40), 700), a + .3, 0, -.3, 'tunnel', -5, 'the wreck, somewhere', None, False, top=-25); put('notes', K.tank(50, z - c + .3, 1), c, 0, .1, 'tunnel', -9, 'one tank, whole: it hums D when light falls on it', 'crate_lit', top=-19); put('notes', bell(50, 5), c, 0, .1, 'tunnel', -7, None, 'crate_lit', top=-20)
def F15():
    l, d, z = Q('looks_at_backs'), Q('decides'), off('F15'); talk('captain', on('F15') + .1, d - .6, 670, -26, .5); talk('engineer', l + .3, d - .2, 671, -26, .35); notes(HERS, l, (d - l) / 3.2, lambda m: glass(m - 12, 2.6), -20, 'nave', -7, cue='looks_at_backs', what='A, F, E')
    put('creature', boom(672, 2.2, 36.7, .3), d, 0, 0, 'far', -11, 'and no fourth: a drum', 'decides', top=-14); put('notes', choir((38, 39), z - d + .1, .2, .1), d, 0, 0, 'far', -7, None, 'decides', False, top=-22)
def M4():
    """behind her back the ion pistol wakes: the sounds of the hiding place, in the same room as these two"""
    a, b, z = on('M4'), Q('baton_glow'), off('M4')
    for j, m in enumerate((74, 81, 86)): put('hits', snick(680 + j, hz(m), .045, .7), b + .11 * j, 0, .1, 'lamps', -14, 'behind her back plates part: the ion pistol' if j == 0 else None, 'baton_glow', top=-20 - j)
    n = N(z - b); put('notes', charge(z - b, 684, 293.7, 1174.7, .08), b, 0, .1, 'lamps', -12, 'and wakes', 'baton_glow', False, top=-19); put('notes', awake(z - b - .1, 685) * line(N(z - b - .1), (0, .2), (z - b - .1, 1))[:, None], b + .1, 0, .1, 'nave', -11, None, 'baton_glow', False, top=-22)
    for j, u in enumerate((2.15, 2.5)): put('hits', tag(686 + j, TAG, 1.2), C.T('M4', u), 0, -.4 + .25 * j, 'nave', -8, 'two tags of light in the glass: D, and D' if j == 0 else None, None, top=-24)
    put('notes', choir((38, 45, 51), z - a, 1.5, .05), a, 0, 0, 'far', -8, top=-19.5); talk('engineer', a + .2, b + .2, 682, -25, .35); talk('captain', b + .3, z - .2, 683, -26, -.35)
# ------------------------------------------------------------------------------------------------------------------------ and below
def S5():
    a, p, l, z = on('S5'), Q('pan_begins'), Q('lamp_seen'), off('S5'); talk('engineer', a + .1, p - .2, 690, -28, .2, 'far', -8, what='through the lit window: they are still talking'); q = (l - p) / 4
    for j, ch in enumerate(((50, 57, 62, 65), (46, 53, 58, 65), (43, 50, 58, 62), (39, 46, 55, 58))): put('notes', choir(ch, q + 1.0, .7 if j else 1., 1.0), p + j * q, 0, 0, 'far', -6, 'we go down: the choir, four chords, each one lower' if j == 0 else None, 'pan_begins' if j == 0 else None, False, top=(-20, -20, -20.5, -22)[j])
    put('notes', bell(50, 6), p, 0, -.1, 'tunnel', -6, None, 'pan_begins', top=-20); notes((81, 77, 76), p + 1.5 * q, q * .5, lambda m: glass(m - 12, 3.), -25, 'far', -4, what='her three notes, left behind above'); lay('creature', soft(rumble(l - a, 691, 32, 160, 4), 400), a, [(a, -24), (p + q, -26), (l, -45)], what='the engine gets further away')
    put('notes', filt(V.harp(69, 3.), None, 5500), l, 0, .1, 'far', -5, 'somebody has a lamp: one harp note, A', 'lamp_seen', top=-18.5); lay('places', prairie(z - p, 692), p, [(p, -70), (l, -37), (z, -36)])
HELLO, DOWN = (69, 69, 74), (84, 83, 81, 79, 77, 76, 74)  # the Anarchist's, from The shift: the hello of the yard; and the lamps taken one by one, down to their own, which is D
def A1():
    a, l, g, k, z = on('A1'), Q('lamp_lifts'), Q('goes_in'), Q('black'), off('A1'); h = lambda m, d=3.: filt(V.harp(m, d), None, 5500)
    e = (z - a) / 3
    for j in range(3): put('breath', breath(e, .5, 700 + j, shake=.25, sigh=.2), a + j * e, 0, .1, 'far', -14, 'breath through a mask: they are alive' if j == 0 else None, None, False, top=-24 - 3 * (j == 2))
    q = (g - l) / 6.2
    for j, (m, u) in enumerate(zip(HELLO, (0, 1, 2))): put('notes', h(m), l + u * q, 0, .1, 'far', -6, 'the lamp goes up to the wall: the hello, short, short, long' if j == 0 else None, 'lamp_lifts' if j == 0 else None, top=-17.5)
    put('notes', h(62, 4.), l + 2 * q, 0, .1, 'far', -6, top=-20); put('notes', choir((38, 50, 57), z - l, 2., 1.2), l, 0, 0, 'far', -7, top=-26); [put('hits', K.boot(705 + j, 'hull', .5), C.T('A1', u), 0, .03 * j, 'far', -9 + .8 * j, 'they walk in' if j == 0 else None, None, top=-25 - .8 * j) for j, u in enumerate(FEET)]
    v = (k - g) / 6.6
    for j, m in enumerate(DOWN): put('notes', h(m, 3.), g + j * v, 0, .1 + .04 * j, 'far', -5 + .5 * j, 'they go in: the old tune, down, C B A G F E, and D' if j == 0 else None, 'goes_in' if j == 0 else 'black' if j == 6 else None, top=-19 - .8 * j if j < 6 else -16.5)
    put('notes', h(50, 2.) + .5 * h(57, 2.), k, 0, .1, 'far', -8, 'the light is gone: D, very low', 'black', top=-20)
def master():
    x = sum(D.stem[k].astype(float) for k in K.STEMS); from scipy.ndimage import maximum_filter1d, uniform_filter1d
    x = x - .35 * filt(x, 6000, None, 1)                                                                                 # a little less of everything above 6 kHz
    W = 2 * N(.008) + 1; pk = np.abs(x).max(1)
    for i in range(0, len(x), 10 * SR): a, b = max(0, i - 64), min(len(x), i + 10 * SR + 64); u = np.abs(signal.resample_poly(x[a:b], 4, 1, axis=0)).max(1).reshape(-1, 4).max(1); m = min(10 * SR, len(x) - i); pk[i:i + m] = np.maximum(pk[i:i + m], u[i - a:i - a + m])
    pk = maximum_filter1d(pk, W + 4); g0 = LEVEL - K.sd.loudness(x)
    for _ in range(6):
        g = uniform_filter1d(np.minimum(1., db(CEIL - .1 - g0) / np.maximum(pk, 1e-9)), W); miss = LEVEL - K.sd.loudness(x * (g * db(g0))[:, None])
        if abs(miss) < .04: break
        g0 += miss
    G = g * db(g0); y = x * G[:, None]; o = min(0, CEIL - K.sd.true_peak(y)); print('gain %.1f dB, limiter at most %.1f dB, over 1 dB for %.2f s' % (g0 + o, 20 * np.log10(g.min()), (g < db(-1)).mean() * C.TOTAL)); w = 20 * np.log10(g)
    for _ in range(8):
        i = int(np.argmin(w)); 
        if w[i] > -2: break
        print('   limiter %.1f at %s %.2f' % (w[i], *C.shot_at(i / SR))); w[max(0, i - N(.3)):i + N(.3)] = 0
    return y * db(o), G * db(o)
def main():
    t0 = time.time(); beds()
    for i in ORDER:
        if i in CUTS and i in globals(): globals()[i]()
    if {'F12', 'G6'} <= CUTS: quiet()
    T = [Q(n) for n, s in (('hair_falls', 'F13'), ('shot', 'G6'), ('at_lips', 'F17')) if s in CUTS]; D.cuts = sorted([t - .002 for t in T] + [C.uses(i)[0][3] for i in ('T1', 'D3', 'F1', 'D5', 'S2', 'S3', 'F12', 'H3') if i in CUTS] + ([Q('plate_home') + SHUT + .1] if 'W3' in CUTS else []))
    D.rooms(); D.flat(27.); silence(); y, G = master(); n = int(round(C.TOTAL * SR)); f = N(.4); y[-f:] *= np.cos(np.linspace(0, np.pi / 2, f))[:, None]; y[:N(.004)] *= np.linspace(0, 1, N(.004))[:, None]
    assert len(y) == n; OUT.mkdir(parents=True, exist_ok=True); (OUT / 'stems').mkdir(exist_ok=True); K.sd.write_wav(OUT / 'mix.tmp.wav', y); (OUT / 'mix.tmp.wav').replace(OUT / 'mix.wav')
    for k in K.STEMS: K.sd.write_wav(OUT / f'stems/{k}.wav', D.stem[k] * G[:, None])
    if {'G9', 'G10'} <= CUTS:                                                                                            # what the check compares has no floor there either
        for c, v in D.mark.items():
            if Q('magnet_off') + .1 < Q(c) < Q('thrown'): D.mark[c] = [(a, filt(filt(x, 250, None, 4), 200, None, 4)) for a, x in v]
    import json, pickle; pickle.dump(dict(marks={c: [(a, x[:len(G) - a] * G[a:a + len(x), None].astype(np.float32)) for a, x in v] for c, v in D.mark.items()}, log=[tuple(l) for l in D.log], all=D.all), open(OUT / 'marks.pkl', 'wb'))
    print(OUT / 'mix.wav', '%.3f s (film %.3f), %.1f LUFS, true peak %.1f dBTP, made in %.0f s' % (n / SR, C.TOTAL, K.sd.loudness(y), K.sd.true_peak(y), time.time() - t0))
if __name__ == '__main__': main()
