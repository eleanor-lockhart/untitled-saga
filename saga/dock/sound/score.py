"""The sound of the fourth film.   uv run python saga/kit/make.py saga/dock sound   -> out/dock/sound/mix.wav; then check.py measures it and writes CUES.md

Every time comes from ../clock.py by name; what a picture does between two cues is a named number at the top. A shot that is taken out of the cut takes its sounds with it. Nothing is sampled.
What belongs to whom. The dock TURNS: a warm low D that swells and goes, from the first second to `stopped`; its people say A, A, D with a light (`hello`). The warship is STRAIGHT: one organ chord which never begins,
ends or trembles, only gets covered and uncovered, and it stands on an engine like a slow iron wheel (`wheel`); its fighters tear the air with a falling note, its swords have no sound at all; its people are clicks in step. Alison is A, F, E on glass and never the D; her smile is E flat. The young one plays her three notes on a clay whistle and adds the D.
The man of porcelain is a nursery tune in seven notes. The Anarchist is a harp. The old ship is stone, D E G A C, a note for every tooth.
So one note is missing all the way through, and it is D: the lamp that is not on the hook, what Alison never plays, what the fourth shot cuts off, where the keeper's hello breaks. The planet has it (K7), and then the ship says it; and when the lamp hangs on a hook again, the hum of the dock, which is that D, begins again (D13).
What blows up (`NIL`): nothing for four frames, then one blow, then a long time nothing. Outside it comes through the hull, inside it is a door slammed in the chest. Before each of them it is quiet: that is what makes them loud.
What has been wiped out leaves a hole in the sound of the room (`holes`); the wiping itself is one squeak, three times: W3, F5, A9.
Loudness: every sound is laid down at the LUFS it is to have (its loudest 400 ms). It runs in less than 3 GB: beds are made only as long as they are heard."""
import sys, pathlib, time, gc, traceback
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]
from dock_inst import *
OUT = ROOT / ('out/dock/sound' if pathlib.Path(__file__).stem == 'score' else 'out/dock/wip/sound/next'); LEVEL, CEIL = -16., -1.4; HAVE = {s[0] for s in C.SEGS}; ORDER = C.ID; GREET = C.GREET
has = lambda *ids: all(i in HAVE for i in ids)
def Q2(name):
    """the same for what is drawn on twos, a new picture in every second frame"""
    i, t = C.CUES[name]; return float(np.ceil(C.T(i, np.ceil(t * C.FPS / 2 - 1e-6) * 2 / C.FPS) * C.FPS - 1e-6) / C.FPS)
def Q(name):
    """the second of the film at which a cue is seen: the first frame in which it has happened (measured in the blocks: that is where the pictures change)"""
    return float(np.ceil(C.cue_T(name) * C.FPS - .02) / C.FPS)
def smooth_(t, ks):
    """0 at the first time, 1 at the second, 2 at the third ..: with the ease (kit.ease.sm) between each pair, as the builders' keys() move"""
    o = np.zeros(len(t))
    for (a, u), (b, v) in zip(ks, ks[1:]): q = np.clip((t - a) / (b - a), 0, 1); o = np.where(t >= a, u + (v - u) * q * q * (3 - 2 * q), o)
    return o
def on(i, j=0):
    """the second of the film at which the j-th piece of shot i comes up (if it is not in the cut: where it would have been)"""
    if i in HAVE: u = C.uses(i); return u[min(j, len(u) - 1)][3]
    return next((C.uses(k)[0][3] for k in ORDER[ORDER.index(i):] if k in HAVE), C.TOTAL)
def off(i, j=-1):
    if i not in HAVE: return on(i)
    u = C.uses(i); s = u[min(j, len(u) - 1)]; return s[3] + s[2] - s[1]
def roomed(x, pan, room, send, dry=1.):
    x = pan2(x, pan) * 1.4142 if x.ndim == 1 else x * np.array([min(1, 1 - pan), min(1, 1 + pan)])
    if not room: return x * dry
    h = K.space(room)[:N(1.2)]; y = np.zeros((len(x) + len(h) - 1, 2)); y[:len(x)] = x * dry; return y + db(send) * np.c_[[signal.oaconvolve(x[:, c], h[:, c]) for c in (0, 1)]].T
class Desk(K.Desk):
    """the desk of The shift without its upper layer, which also remembers what was put down for each cue, so that check.py can ask whether it is heard"""
    def __init__(s, n): super().__init__(n); s.out = 0.; s.mark = {}; s.all = []; s.short = []; s.over = {}
    def put(s, stem, x, T, gain=0., pan=0., room=None, send=-12., what=None, cue=None, sharp=True, dry=1., top=None, cap=-3.):
        """cap: a sound that is all edge would need a very high peak to be as loud as `top`. It gets this one, dBFS, and no more"""
        if len(x) < N(.004) or T >= C.TOTAL: return
        x = fade(x, .0004, .006); x = soft(x, 7000) if stem == 'hits' else x; s.all.append(T)
        if top is not None:
            y = roomed(x, pan, room, send, dry); gain = top - K.top400(y); most = cap - 20 * np.log10(np.abs(y).max() + 1e-9)
            if gain > most: s.short.append((gain - most, T, what or cue or stem)); gain = most
        super().put(stem, x, T, gain, pan, room, send, what, cue, sharp, dry); s.last = (stem, x, T, gain, pan, room, send, dry)
        if cue: s.remember(cue)
    def remember(s, cue):
        stem, x, T, gain, pan, room, send, dry = s.last; o = max(0, int((Q(cue) - T) * SR)); a = int(round(T * SR)); y = x[max(0, o - N(.6)):o + N(1.3)]; k = min(o, N(.6)); y = roomed(y, pan, room, send, dry)[k:k + N(1.3)] * db(gain); a += o; s.mark.setdefault(cue, []).append((max(a, 0), y[max(0, -a):].astype(np.float32)))
    def also(s, cue, what=None, sharp=False):
        """the sound that was put down last is what one hears at this cue too"""
        s.remember(cue); s.log.append((Q(cue), s.last[0], cue, what, s.last[3], sharp)) if what else None
    def flat(s, k):
        for a in K.STEMS: s.stem[a] = by_parts(s.stem[a], signal.butter(2, k, 'high', fs=SR, output='sos'))
def by_parts(x, sos):
    """a filter over something very long, in pieces, without a second copy of it in double precision"""
    z = np.zeros((len(sos), 2, 2))
    for i in range(0, len(x), 10 * SR): y, z = signal.sosfilt(sos, x[i:i + 10 * SR].astype(float), axis=0, zi=z); x[i:i + 10 * SR] = y
    return x
D = Desk(C.TOTAL)
def say(stem, x, T, top, pan=0., room=None, send=-12., cue=None, what=None, until=None, sharp=True, dry=1., cap=-3.):
    """x at second T of the film, its loudest 400 ms at `top` LUFS. until: it is stopped dead there"""
    if until is not None:
        if until - T < .004: return
        x = fade(x[:N(until - T)], .0004, .007)
    D.put(stem, x, T, 0., pan, room, send, what, cue, sharp, dry, top, cap)
def hit(*a, **k): say('hits', *a, **k)
def note(*a, **k): say('notes', *a, **{'sharp': False, **k})
def voice(*a, **k): say('breath', *a, **{'sharp': False, **k})
def low(*a, **k): say('creature', *a, **k)
def air(*a, **k): say('places', *a, **{'sharp': False, **k})
_REF = {}
def bed(name, make, levels, stem='creature', what=None, lids=None, room=None, send=-12., e=.02):
    """a sound that goes on. levels: how loud it is in each piece of the cut, LUFS: a number; (from, to); or [(second of the shot, LUFS), ...]. Where a piece is not named there is none of it, and it is not made.
    make(T0, seconds), or with lids (the same, 0..1) make(T0, seconds, lid). Neighbours are one sound; the steps between them are made on the cuts"""
    def keys(v, a, b, x):
        if not isinstance(v, (tuple, list)): v = (v, v)
        if isinstance(v, tuple): return [(x, v[0]), (x + b - a, v[1])]
        k = [(x + u - a, q) for u, q in v]; w = lambda t: float(np.interp(t, [q[0] for q in k], [q[1] for q in k])); return [(x, w(x))] + [q for q in k if x < q[0] < x + b - a] + [(x + b - a, w(x + b - a))]
    runs = []; was = None
    for i, a, b, x, nm in C.SEGS:
        v = levels.get(nm, levels.get(i))
        if v is None: was = None; continue
        ks = keys(v, a, b, x); ls = keys(lids.get(nm, lids.get(i, 1.)), a, b, x) if lids is not None else None
        if was is None: was = [ks, ls or []]; runs.append(was)
        else: was[0] += [(x + e, ks[0][1])] + ks[1:]; was[1] += [(x + e, ls[0][1])] + ls[1:] if ls else []
    if name not in _REF: _REF[name] = K.lufs(make(100., 3., 1.) if lids is not None else make(100., 3.))
    for j, (ks, ls) in enumerate(runs):
        T0, T1 = ks[0][0], ks[-1][0]; n = N(T1 - T0); y = make(T0, T1 - T0, line(n, *[(t - T0, v) for t, v in ls])) if lids is not None else make(T0, T1 - T0); y = y if y.ndim == 2 else st(y); g = line(n, *[(t - T0, v) for t, v in ks]); y = y[:n] * (db(g - _REF[name]) * np.clip((g + 78) / 8, 0, 1))[:, None]
        D.put(stem, y, T0, 0., 0., room, send, what if j == 0 else None, None, False); del y; gc.collect()
# ------------------------------------------------------------------------------------------------ what the pictures do between the cues (read in the builders' films; seconds of the shot, or after the cue)
WIPE = (0., .52); SWING = .80                                                              # K1: two strokes down the hook, after `wipes`; half a swing, after `swings`
WALK = dict(land=.78, off=.34); SLATS = [.10 + .30 * j for j in range(4)]                                                         # K4: four slats go down, after `shutter_down`
NIL = 4 / 24.                                                                               # what blows up outside is not heard for four frames
PROW1 = (.55, .60, 11)                                                                      # Y1: the first rib is over us so long after `prow_in`; from rib to rib; so many
SIGN = dict(rest=.85, go=.75)                                                               # B3, B5: the sign turns by halves
FAN = 5; ROWS = 1.5; ROW3 = (.16, -.122, .0565, .345); GAP3 = (9, .9325)                                                                        # B3: so many pieces go, in one rank; when their light is on row j, after `sends`: a + (b + c j) / d; which row has an empty place, and when four corners close on it; B5: the rows are dark at this second
DROP2 = (21, .75); COMES2 = 1.80; LENS2 = 1.3                                                # Y2: so many pairs, the last so long before `rays_gone`; how long one falls before it is beside us; how long the one that goes over the lens is heard
ROW6 = .07; NEXT6 = 1.75; SINK6 = 2.62; OVER6 = -.10                                         # Y6: from one row of coffins to the next one behind it; when the next ones come out of the same hatches; how long until the first row has sunk past us; one goes over the lens, before `slits`
WALK1 = dict(v=.84, x=(-1.72, -.90, .02, .56, 1.36, 2.12), slow=(.10, .22, .16, .04, .28, .34), stop=.30)    # R1: six people, where and when they stop
STRIPES = (-.15, 1.35)                                                                      # R1: a stripe is here from .15 before its cue, for so long
WALKD1 = .56                                                                                # D1: a step
DOOR3 = .62; FALL3 = .703; BODY3 = .70; GO3 = .42; STEP3 = .37                                             # R3: the leaves slide; the lamp falls; the seven start, after `cut_down`; their step
STEPS8 = (.24, .73, 1.21, 1.86); TOOTH6 = .60                                                # D8: footfalls; the lamp comes from the fifth stone to the sixth (seconds of the shot)
WALK10 = dict(go=-1.0, on=.5, slow=-.7, stop=-.35, u=.055, v=.93, far=7.5, step=.62)          # D10: after `steps_in` they start, are under way; before `seat` they slow down, stand; shares of the way; the way and a step in metres
CRACK7 = .10                                                                                # A7: so long is the crack
ROW4 = ((.04, 1), (.42, 2), (1.74, 4)); SIDE4 = {1: -.70, 2: -.45, 4: .75}; BACK4 = 2.16; LIFTS4 = .86                            # F4: when the finger is on which picture, after `finger_runs`; when it is back at the hole; when it starts back from the glass, after `sees_her`
SHOT3 = .50; WIPES3 = (.12, .03); SAID5 = 3.05; WIPE5 = .85; WIPE6 = (1.40, .68)                       # W3: she fires; from so long after `finger_on` to so long after `wiped` the picture goes; F5: she stops talking; how long the black hand wipes; F6: when it wipes, seconds of the shot
HAND5 = .74                                                                                 # D5: the hand leaves the wall, after `comes_to`
BACK6 = .34                                                                                 # K6: the foot is down again so long after `steps_back`
RANKS3 = ((-.095, -28, -.80, 7), (-.012, -24.5, .60, 4), (.072, -21, .16, 2), (.155, -17.5, -.28, 0)); DARK3 = .69     # Y3: when the light comes on in each rank, after `beam1..3`, how loud, on which side, which of their notes; and when all of them put it out
HOOD11 = -.26                                                                               # D11: the lamp is covered, before the hello
STAIR = (.25 / 1.9, 1 / 1.9)                                                                # R6: the first footfall; from one to the next
TURNS = 13.8 / 3                                                                            # B6: the thing with three arms: an arm goes by
TOOTH = {0: 38.0, 1: 40.3, 3: 46.9, 4: 50.6, 5: 53.9, 6: 57.3, 7: 60.8, 11: 82.3, 12: 88.3, 13: 94.0, 14: 98.9, 16: 107.9, 17: 112.1, 18: 115.9, 20: 121.9, 21: 124.4, 22: 126.5}    # the old ship, common/sickle.py: seventeen teeth, metres from the heel; which note of the scale each has
GONE = {2: 43.2, 8: 65.5, 9: 70.5, 10: 75.5, 15: 103.5, 19: 119.2}                         # and the holes. The wide one is three notes wide; and two of those that are missing are D
FRONT7 = (-.3, 26., -.2, 135.)                                                              # D7: the light starts so long before `ship_seen` at so many metres, and is through so long before `gaps_seen`
FRONT12 = ((1.0, -14.), (1.5, 30.), (3.9, 134.)); OUT12 = (6.65, 7.6)                       # D12, after `answers`: the same for the long one; and when it goes out. The two short ones light the first seven teeth
RISE5 = (0, .42, .72, .96, 1.16, 1.34, 1.50, 1.65, 1.79, 1.92, 2.04, 2.16); HOOK5 = (-.5, -.1, -.5, -.9, -.9, -.1, -1.3, -.1, -1.3, -1.3, -.5, -.9)     # R5: when each lamp leaves its hook, after `weight_gone`, and how far to the side that hook is
KNOCK5 = 4.51; KNOCK8 = ((1.36, .1), (1.92, -.1), (2.46, .15), (3.1, .3), (3.28, .2), (4.11, -.1)); DEAD8 = 1.92      # lamps that touch: R5, one another; R8, him (asked of lamproom's own swarm). The second of those goes out
PACE8 = (-.55, -.10, 5)                                                                     # R8: he walks from so long before `comes_in` to so long before `cross_seen`, in so many paces
EYE3 = (.34, .84, 1.34, 1.74)                                                               # D3: the eye jumps along the wall
BOLT = 8 / 24.; PAST = dict(R11=.2197, R4=.05, R12=.183)                                      # the bearing: a bolt goes by, and when the first one does in each shot
HIT7 = (.22, .42)                                                                           # R7: the light in a window is white, and so long after it come two lines
HERE7 = .10                                                                                 # X7: she is heard a moment before she comes down into the picture
SIGHT7 = (.55, 1.85)                                                                        # X7, after `hand_out`: a line of light comes to rest on the young one's forehead
RINGS11 = tuple(round(.7917 - (.178 + 3.4 * (i / 25.) ** 1.25) / 2.85, 3) for i in range(14, -1, -1)); RUN11 = (69, 71, 72, 76, 77, 79, 81, 83, 84, 88, 89, 91, 93, 95, 96)      # A11: when her head goes through which ring (figure/film.py: where they hang, and how her head comes); and their notes
CLIMB7 = -.16                                                                               # X7: the thin line is seen so long before `cyan_climbs`
QUIET10 = .115 + GREET[2][1] - GREET[2][0]                                                  # R10: the tick, and then nothing for exactly as long as the long one lasts
STEP_A3 = .6875; STEP_X8 = .92; GO_X8 = .125; SHUT_X8 = 2.30; ROWS_X8 = (.59, 1.17, 1.91, 2.62); LAMP_X8 = (2.49, 5.01)                                 # how long a step is: the captain in A3 (four of them), she in X8, who starts so long after `runs_on`; the round door in the drops shuts behind her, after `makes_way`; when the lamp in X8 turns back
RINGS5 = (0, .136, .254, .369, .475, .569, .654, .729, .797, .858)                          # X5: when the thread is through each of ten rings, as shares of the way from `through_rings` to `through_throat`
TURN = 2.4; PASS9 = 112.; NEAR12 = 1.06                                                      # her search goes round once in so many seconds, from `sweep1` on; there its hand stands at so many degrees on her clock (bullet/film.py: hand_at); so long after that it goes by on our side
ECHO9 = ((112, .35), (67, .44), (40.5, .551), (104, .62), (16, .82), (57, .97), (94, .90), (131, .78), (152, .60), (203, .5), (236, .75), (263, 1.02), (291, .62), (324, .9), (347, .44), (28, 1.22), (83, 1.27))      # A9: what answers it (degrees, how far out). The first three are those that she looks at
ASKS = .14; BEAD9 = -.70; TAG9 = .14; TAGS9 = (.48, .80); WIPE9 = .50; HOLE = .33                          # A3: the hole begins, after `shows_it`; A9: the drop lands, before `wipes_bead`; the first tag after `return1`, the second after `flick1`, the third after `wipes_bead`; how long she wipes. How long a hole is
# ------------------------------------------------------------------------------------------------ what goes on
LAMP0 = 1.33; FAR2 = 1.45; EYES3 = .92; LAST10 = .95; HELM8 = .58; EYE1 = .40; SWING13 = .68; BREAK10 = 25 / 24.; BARREL7 = (.35, .85); LAST8 = -3 / 24.; PIECE10 = (1.3, 1.98); REST10 = .72; COOL10 = (.80, 1.02, 1.34, 2.06); SPIN8 = (205., 328.8); BLOW5 = 5 / 24.; THUMB8 = ((.02, .52), (-.02, .54)); OPEN9 = (2 / 24., 14 / 24., 18 / 24.); LOW9 = 5.75; LIT1 = (.06, .45); RED11 = 22 / 24.   # S2: from here on one hears her engine; X1: so long there is nothing; W3: her eyes go to the side, after `whose`; F8: the helmet stands before her, after `helmet_in`; Y10: the last groan begins, before the cut; D0: one sees the lamp; D13: half a swing of it; Y10: the fire at the root of the arm; a piece of the ring comes at us, and goes by; how long there is nothing, after `stopped`; and when the iron ticks, cooling; Y8: the lamp goes out, before the cut; how fast it turns, and where it looks at us (degrees); A5: from `runs_again` to the fire (it flies, two frames of pinch, two of the break); F8: the two strokes, after their cues, and how long; R9: her slat is open, begins to close, is shut, after `she_looks`; he lets his plate down, second of the shot; S1: the sign is lit, after `scanned`; A11: the red is over the lens; once R9: how long that one slat is open
def turns(t):
    """how fast the dock turns at second t of the film: 1, and from the blast on less and less, until it stands"""
    if not has('Y10'): return np.where(t < (Q('blast') if has('Y7') else 1e9), 1., 0.)
    b, s = Q('blast') if has('Y7') else on('Y10'), Q('stopped'); q = max(b + .1, on('Y10')); return np.interp(t, [b, q, (q + s) / 2, s], [1., SPEED10[0], SPEED10[1], 0.])
SPEED10 = (1., .5)                                                                          # what is left of the turning when Y10 begins, and in the middle: it runs down evenly
def beds():
    stop = (Q('blast'), Q('stopped')) if has('Y7', 'Y10') else (1e9, 1e9)
    def dock(T0, d):
        n = N(d); t = T0 + np.arange(n) / SR; sp = turns(t); x = turning(T0, d, sp, 0.); by = [i for i in ('R11', 'R4', 'R12') if has(i) and T0 - .01 <= on(i) < T0 + d]      # beside the great bearing one hears its joints go by
        if by:
            for i in by: a, b = max(0, int((on(i) - T0) * SR)), int((off(i) - T0) * SR); x[a:b] = turning(T0, d, sp, .8, bolts=(BOLT, on(i) + PAST[i]))[a:b]
        return x
    bed('dock', dock, dict(K1=-28.5, K2=(-21.5, -22.5), K3=(-25.5, -28), K4=(-27.5, -30), Y1=[(0, -22), (.6, -22.5), (2., -26), (2.6, -31), (2.9, -44), (8, -50)], K5=-28.5, Y4=-38, R1=-25.5, R2=-27, K6=[(0, -37), (.7, -28), (3.65, -25), (3.75, -29), (7, -29)], Y9=-33, R3=-24, R11=(-19.5, -20.5), R4=(-21, -21), R12=[(0, -22), (.4, -23), (1.42, -30)],
             Y7=[(0, -26), (.5, -26), (.6, -40), (2.2, -38)], R13=[(0, -33), (.3, -44), (1.3, -36), (2.2, -27)], Y10=[(0, -20), (1.76, -20), (1.80, -80), (4, -80)]), what='the dock hums: a low D that goes round. It is in every shot of the dock until it stops')
    W = dict(K3=[(0, -78), (2.3, -78), (3., -52), (4.55, -39), (4.75, -26), (6, -21.5)], K4=[(0, -20), (.7, -19), (2.1, -17), (4.5, -15.5)], Y1=[(0, -80), (.55, -80), (.9, -38), (1.6, -26), (2.5, -21), (2.65, -15.5), (6, -14.5), (8, -14.5)], K5=[(0, -25), (4.4, -26), (4.8, -32), (6, -33)],
             B1=(-15.5, -14.5), B2=[(0, -21), (1., -20), (1.5, -17), (4, -17.5)], B3=-27, B4=[(0, -25), (2.65, -25), (2.75, -20.5), (3.75, -20), (3.85, -23), (4.5, -23)], Y2=[(0, -14.5), (3.3, -16.5), (3.45, -20), (6.5, -21)],
             Y3=-29, B5=[(0, -27), (1.5, -31), (3.2, -32)], K6=[(0, -80), (3.70, -80), (3.75, -36), (3.88, -23), (4.0, -13.5), (4.17, -11), (7, -12)], F8=[(0, -15.5), (1.6, -15.5), (3.5, -24), (6.6, -27)], B6=(-25, -21), Y6=[(0, -19.5), (2., -17), (3.50, -17), (3.62, -27), (4.05, -25), (4.6, -19), (5.5, -17)],
             Y8=[(0, -26), (1.4, -27), (2.3, -36), (2.42, -80), (4.5, -80)], Y9=(-27, -26), K8=[(0, -44), (1.2, -33), (1.9, -33), (2.9, -52), (3.4, -80), (4.2, -80)])
    lid = dict(K3=[(0, 0), (4.55, .1), (5., .62), (6, .7)], K4=[(0, .62), (.7, .66), (2.1, 1.), (4.5, 1.)], Y1=[(0, .0), (1.6, .25), (2.55, .35), (2.65, .9), (6, 1.), (8, 1.)], K5=[(0, .55), (4.4, .5), (4.7, .22), (6, .2)], B1=(.75, .95), B2=[(0, .12), (.95, .14), (1.45, .85), (4, .85)], B3=.35, B4=[(0, .2), (2.65, .2), (2.75, .8), (4.5, .7)],
               Y2=[(0, 1.), (3.4, .9), (4.4, .25), (6.5, .15)], Y3=.12, B5=[(0, .3), (1.5, .0), (3.2, 0)], K6=[(0, .4), (3.75, .4), (4.17, 1.), (7, 1.)], F8=[(0, .8), (1.6, .8), (3.5, .0), (6.6, 0)], B6=(.0, .1), Y6=[(0, .1), (2., .6), (3.6, .9), (5.5, .9)], Y8=(.2, .1), Y9=0., K8=.05)
    bed('white', straight, W, 'notes', 'the warship: one straight chord. It has no beginning: it is uncovered', lid, 'nave', -13)
    I = dict(K3=[(0, -80), (3.1, -80), (3.5, -46), (4.6, -33), (6, -28)], K4=[(0, -30), (2.7, -28), (3.2, -20.5), (4.5, -17.5)], Y1=[(0, -80), (.40, -80), (.65, -38), (1.3, -26), (2.6, -18.8), (4.5, -17), (8, -16.5)], K5=(-32, -35), B1=-23, B2=-26, B3=-31, B4=(-22, -20), Y2=[(0, -18.5), (3.3, -19.5), (3.45, -21), (6.5, -17.5)], B5=-34, K6=[(0, -80), (3.80, -80), (3.85, -36), (4.0, -23), (4.12, -21), (7, -23)], F8=(-25, -29), B6=-27, Y6=[(0, -18), (3.5, -18), (3.62, -24.5), (4.05, -22.5), (4.7, -19), (5.5, -18.5)], Y9=(-34, -34), K8=[(0, -46), (1.2, -35), (1.9, -36), (2.9, -54), (3.4, -80), (4.2, -80)])
    bed('iron', lambda T0, d: wheel(T0, d, rough=1.1), I, 'creature', 'and what it stands on: an engine that one feels rather than hears, and in it a slow iron wheel')
    bed('hang', hang, dict(Y3=-28, Y4=-36, K6=[(0, -36), (1.8, -44), (1.9, -80), (3.76, -80), (3.85, -36), (4.0, -26), (7, -26)], B4=[(0, -80), (2.6, -80), (2.8, -30), (3.75, -28), (3.8, -80), (4.5, -80)]), 'creature', 'their fighters, when they hang still: a torn note, held', room='tunnel', send=-14)
    A = dict(A1=[(0, -80), (.75, -80), (1.5, -31), (5.5, -31)], F1=-32, F2=-33, A2=-31, F3=-32, W3=-31, F4=-31, A3=-30, F5=-32, F6=-35, A4=-29, A11=-36, A8=-36, W1=-42, W2=-40, X1=[(0, -80), (EYE1, -80), (EYE1 + .3, -41), (1.6, -43), (3, -45)], X2=-46, X8=[(0, -80), (.35, -33), (6, -31)], F9=-34, F11=-37, A12=-33, A9=-32, F10=-34)
    bed('ship', lambda T0, d: ship_hum(d, 21), A, what='the Aurora, without its engine')
    bed('fire', lambda T0, d: sputter(d, 1300), dict(A5=[(0, -80), (4.3, -80), (4.45, -24), (4.9, -19), (5.6, -20)], A6=(-22, -24), A7=(-24, -26), A11=(-25, -24), A8=(-26, -33)), 'creature', 'where the shot went in, the wall goes on burning', room='nave', send=-13)
    c_ = lambda n, d=0.: Q(n) - on(C.CUES[n][0]) + d; V_ = {}
    if has('W3'): u = c_('wiped', WIPES3[1]); V_['W3'] = [(0, -36), (u - .9, -33), (u, -26.5), (u + HOLE + .1, -26.5), (3.2, -33)]
    if has('F4'): u = c_('at_the_hole'); V_['F4'] = [(0, -34), (u - .5, -30), (u, -27.5), (u + .33, -27.5), (u + .8, -27), (c_('sees_her'), -30), (5, -36)]
    if has('A3'): u = c_('shows_it', ASKS); V_['A3'] = [(0, -38), (u - .8, -33), (u, -26.5), (u + HOLE + .1, -26.5), (5, -33)]
    if has('F5'): u = c_('shadow_wipes', WIPE5); V_['F5'] = [(0, -40), (u - 1., -34), (u, -26), (u + HOLE + .1, -26), (6.58, -31)]
    if has('F6'): u = sum(WIPE6); V_['F6'] = [(0, -36), (u - .7, -33), (u, -27.5), (c_('knows') + .02, -27.5), (c_('knows') + .06, -38), (3.5, -40)]
    if has('A9'): u = c_('wipes_bead', WIPE9); V_['A9'] = [(0, -40), (u - .8, -33), (u, -26.5), (u + .4, -27), (5.6, -35)]
    bed('air', bridge_air, V_, 'places', 'the air of the bridge, that one stops hearing after a second; it comes up a little, so that one can miss it', room='lamps', send=-15)
    bed('plate', film_, dict(W3=[(0, -30), (1.9, -30), (1.95, -36), (3.0, -36), (3.25, -31), (3.7, -31)], F4=-34, A3=[(0, -46), (3.3, -34), (5, -34)], F5=-37, F6=-39), 'places', 'the ship\'s recording, running: a small yellow hum with twelve pictures a second in it', room='lamps', send=-12)
    if has('A1') or has('S0'):
        a, e = on('A1'), Q('engine_stops') if has('A1') else off('S0'); s0 = on('S0') if has('S0') else a; s = on('S2') + FAR2 if has('S2', 'S0') else s0; x = burning(e - s + .05, 41, .6); k = N(a - s) if s < a else 0
        if k: w = line(k, (0, 0), (max(s0 - s - .9, .01), .05), (max(s0 - s - .2, .02), .42), (s0 - s + .01, .62), (s0 - s + .5, 1.))[:, None] if s < s0 else 1.; x[:k] = filt(x[:k], None, 700, 1) * w + (filt(x[:k], None, 260, 2) * (1 - w) if s < s0 else 0.)                                                                                                                # from outside it is only its deep half
        D.lay('creature', x, s, (([(s, -62), (s + .35, -43), (s0 - .7, -31), (s0 - .02, -24), (s0 + .03, -22), (s0 + .7, -20)] if s < s0 else [(s, -20)]) + [(a - .004, -20.5), (a, -25)] if k else [(a, -25)]) + [(e - .02, -25), (e + .04, -80)], what='her engine: far down in the hole at first, and then deep and steady, for the last time')
    bed('wreck', lambda T0, d: hall(d, 61), {'S0': [(0, -80), (1.5, -80), (2.2, -42), (3.4, -38), (4.5, -34)], 'D0': [(0, -40), (.8, -38), (1.7, -28), (2.4, -26), (3.5, -29)], 'D1': -34, 'D2': -37, 'D3.1': (-38, -44), 'D3.2': -42, 'D4.1': (-38, -36), 'D4.2': -36, 'D5': [(0, -80), (1.5, -80), (3., -40), (6.5, -36)], 'D6': (-38, -36), 'D7': -36, 'D8': -36, 'D9': -46, 'D12': [(0, -50), (.8, -58), (1.4, -40), (9, -36)]}, 'places', 'the wreck: cold air that nothing moves')
    bed('inside', lambda T0, d: shell(d, 71), dict(D9=[(0, -37), (1.2, -34), (5, -31)], D10=(-29, -31), D11=[(0, -34), (1.4, -40), (3.7, -44), (6, -46)], D13=[(0, -46), (.8, -40), (4.5, -40)], END=-43), 'creature', 'inside the old ship: a shell held to the ear')
    bed('out', lambda T0, d: tunnel_air(d, 81), dict(S2=[(0, -80), (.10, -80), (.6, -40), (1.2, -39), (1.75, -34), (2.3, -32), (3., -31.5)], S0=-33, D0=(-29, -32), S1=(-26, -28), A12=-35, A9=-40, F10=-40), 'creature', 'the tunnel')
    bed('mouth', lambda T0, d: mouth(d, 1650), dict(S2=[(0, -80), (.08, -80), (.55, -36.5), (1.1, -35), (1.55, -31), (2.0, -42), (2.3, -80), (3., -80)]), 'creature', 'the mouth of the tunnel, from outside: octaves that fall for ever, at the end of a very long pipe')
    if has('D13'): h = Q('hung'); _REF['again'] = K.lufs(turning(100., 3.)); bed('again', lambda T0, d: turning(T0, d, smooth((T0 + np.arange(N(d)) / SR - h) / 2.6), 0.), dict(D13=[(0, -80), (h - on('D13'), -80), (h - on('D13') + .3, -44), (3., -31), (4.5, -26.5)], END=[(0, -26.5), (2., -26), (3., -34)]), what='the hum of the dock, very low: it begins to turn again')
    if has('K1'): D.lay('places', K.ventilator(off('K1') - on('K1'), 22, 51., 1.13, .5), on('K1'), [(on('K1'), -44), (on('K1') + .3, -38), (off('K1'), -38)], room='lamps', send=-8, what='the lamp room\'s ventilator')
    if has('R1', 'R2'): D.lay('places', K.ventilator(off('R2') - on('R1'), 23, 47., 1.31, .4), on('R1'), [(on('R1'), -39), (on('R2'), -41), (off('R2'), -43)], room='lamps', send=-8, what='a passage, and its ventilator')
    # the planet: the long one that was missing
    if has('K7'):
        a, z = on('K7'), off('K8') if has('K8') else off('K7'); d = Q('dawn_on_her'); n = N(z - a); s = on('K8') - a if has('K8') else z - a; x = planet(z - a, 91); D.lay('notes', x, a, [(a, -60), (a + .9, -33), (d, -26), (d + 1.5, -22), (a + s, -23), (z - .8, -25), (z, -34)], room='far', send=-9, what='the long one that was missing: D, very far, very low, like the planet', cue=None)
        third = line(n, (0, 66), (s - .05, 66), (min(s + .8, z - a - .1), 65), (z - a, 65)) if s < z - a - .5 else line(n, (0, 66), (z - a, 66)); y = dawn(a, z - a, third); D.lay('notes', y, a, [(a, -80), (d - .5, -50), (d + .8, -27), (d + 2.6, -23), (a + s, -24), (max(a + s + .1, z - 2.4), -25.5), (z, -33)], room='far', send=-8, what='the dawn: the sun\'s own chord with its glad third; and when one sees the station, the third goes down')
def planet(dur, k):
    """the keeper's own voice, three octaves down and as slow as a world: a soft electric piano that is not struck. RMS 1. What is low in it is in the middle"""
    n = N(dur); t = np.arange(n) / SR; f = hz(38) * (1 + .0006 * wander(n, .5, k)); p = TAU * np.cumsum(f) / SR; I = .85 + .15 * wander(n, .4, k + 2); m = np.sin(p + I * np.sin(p)) + .62 * np.sin(p / 2 + .5 * np.sin(p / 2))
    return rms1(np.c_[[(m + .40 * np.sin(2 * p + .7 * np.sin(2 * p) + .5 * s) + .16 * np.sin(4 * p + .6 * s) + .05 * np.sin(8 * p + s)) * (1 + .08 * np.sin(TAU * .21 * t + s)) for s in (0, 1)]].T)
def film_(T0, dur):
    """what the ship saw, running: a thing so small that it has no low notes. Twelve pictures a second. RMS 1"""
    n = N(dur); t = T0 + np.arange(n) / SR; w = (t * 12) % 1; return rms1(st(filt((np.sin(TAU * hz(65) * t) + .6 * np.sin(2 * TAU * hz(65) * t + 1) + .5 * np.sin(3 * TAU * hz(65) * t)) * (.75 + .25 * np.exp(-w * 5)) + .9 * rms1(filt(white(n, 1310), 700, 3000, 1)) * np.exp(-w * 9), 420, 3200, 1)))
def sub(T0, dur): t = T0 + np.arange(N(dur)) / SR; return st(np.sqrt(2) * np.sin(TAU * hz(26) * t))
# ------------------------------------------------------------------------------------------------ the hello
def hello(T, top, pan, room, send, cue, what, inst=None, n=3, shut=True, scale=1., tone=0.):
    """short, short, long. Somebody's voice for it: inst(note, seconds)"""
    inst = inst or K.keeper_tone
    for j, ((a, b), m) in enumerate(list(zip(GREET, HELLO))[:n]):
        a, b = a * scale, b * scale; note(inst(m + tone, b - a), T + a, top, pan, room, send, cue if j == 0 else None, '%s: %s' % (what, ('short', 'short', 'long')[j]), sharp=j == 0)
        if shut: hit(K.shutter(j), T + a, top - 8, pan, room, send - 2); hit(K.shutter(j, True), T + b, top - 11, pan, room, send - 2)
def creak(T, k, top, pan=0., room='lamps', what=None, cue=None): hit(K.hinge(k, .20, 1100 + 40 * (k % 5)), T, top, pan, room, -10, cue, what)
def K1():
    h, w, s = Q('hello_hook'), Q('wipes'), Q('swings'); hello(h, -19.5, .15, 'lamps', -9, 'hello_hook', 'the keeper says it to an empty hook')
    note(hook(3, 2.2, .25), h + GREET[2][0] + .04, -30, -.1, 'lamps', -7, what='the light lies on the hook, and the iron hums a little, D, by itself. Nobody else answers')
    for j, u in enumerate(WIPE): hit(K.cloth(.36, 10 + j, 500, 2800, 3), w + u - .03, -26 - j, 0, 'lamps', -14, 'wipes' if j == 0 else None, 'wool on iron: she wipes it' if j == 0 else None)
    hit(hook(4, 1.4, .8), w + .05, -31, -.05, 'lamps', -10, 'wipes'); hit(hook(5, 2.0, 1.), s, -26, -.05, 'lamps', -9, 'swings', 'she lets it go: iron, and its D')
    t = s + SWING / 2; j = 0
    while t < off('K1') - .05: creak(t - .06, 20 + j, -29 - j, -.05, what='it swings, and creaks' if j == 0 else None, cue='swings' if j == 0 else None); t += SWING; j += 1
def K2():
    a, p, z = on('K2'), Q('arm_passes'), off('K2'); low(boom(30, 3.4, 36.7, .15), a, -21, 0, 'far', -10, what='and the swing goes on into something enormous')
    for T, m, d, g in ((a + .30, 57, 1.1, -26), (a + 1.45, 57, 1.1, -26), (p, 62, 3.4, -23)): note(K.keeper_tone(m, d), T, g, 0, 'far', -4, None, 'the hello again, an octave down and very slow: it is the tune of the whole place' if T < p - 2 else None, until=z + .8)
    x = K.passing(31, 2.6, 46.); low(x, p - .36 * 2.6, -17.5, .1, 'far', -14, 'arm_passes', 'an arm goes by, as big as a street')
    for j, (who, u, d, q) in enumerate((('small', -.35, .9, .32), ('broad', .25, .8, .14), ('brim', .70, .9, -.10))): voice(filt(murmur(who, d, 32 + j, ask=j == 0), 330, 1500, 1), p + u, -29, q, 'hull', -8, None, 'through its windows: people, who have just got up' if j == 0 else None)
    for j, u in enumerate((.02, .52, .95)): hit(china(74 + 5 * j, .5, j, .3), p + u, -33, .26 - .16 * j, 'hull', -8, what='a cup' if j == 0 else None)
    D.lay('notes', dawn(a, z - a), a, [(a, -44), (a + 1.5, -36), (z, -36)], room='far', send=-8, what='on the edge of the planet, hardly there, the sun\'s chord')
def K3():
    a, o, g, b, r, z = on('K3'), Q('one_stands'), Q('grows'), Q('mass_seen'), Q('rays_out'), off('K3'); s = (86, 93, 91, 98, 88, 96, 89, 93, 86, 98, 91, 88); R = rng(5)
    for j, m in enumerate(s):                                                                # the stars go round: each sounds a little further round than the last; and those beside the new one go out
        T = a + .10 + .40 * j
        if b < T < b + .1 or T > b and j % 2: continue                                       # it is behind the black thing; the next one has come out again
        if T < r + .4: th = 1.1 * j + .4; note(K.star(m, 1.9, 40 + j), T, -30 - 3.5 * max(0, (T - g) / (r - g)) - 2 * R.random(), .85 * np.cos(th), 'far', -2, None, 'the stars go round' if j == 0 else None)
    n = N(r + .1 - o); t = np.arange(n) / SR; x = ray(2, o, n / SR, .02, 0.); x = x * line(n, (0, .0), (.35, .30), (g - o, .36), (r - o, 1.))[:, None] if x.ndim == 2 else x * line(n, (0, .0), (.35, .30), (g - o, .36), (r - o, 1.)); note(x, o, -23, 0, None, 0, 'one_stands', 'and one that does not: a tone with nothing moving in it'); D.also('grows', 'it grows; and the stars beside it go out')
    low(boom(47, 2.6, hz(26), .05), b, -21, 0, 'far', -9, 'mass_seen', 'and round it something takes the stars away. One does not hear a ship, one hears that there is something heavy: an engine, very low, a slow wheel', sharp=False); creak(o - .02, 45, -32, 0, 'lamps', 'her head stops'); hit(K.cloth(.8, 46, 300, 2200), a + .1, -33, .1, 'lamps', -14, what='she comes up to the glass')
    for j, k in enumerate((0, 4, 8)): note(ray(k, r + .04 * j, z - r - .04 * j, .004, .3), r + .04 * j, -21.5, (0, -.5, .5)[j], 'nave', -10, 'rays_out', 'a cross of ruled lines stands in it: tones with a hard edge, one after the other; the chord is open' if j == 0 else None, sharp=True)
def K4():
    a, s, d, z = on('K4'), Q('sun_on_her'), Q('shutter_down'), off('K4'); n = N(z - a); t = np.arange(n) / SR; dn = [d - a + u for u in SLATS]; g = line(n, (0, 1.), (dn[0], 1.), *[q for j, u in enumerate(dn) for q in ((u + .02, (4 - j) / 4.), (u + .16, (3 - j) / 4. + (.05 if j == 3 else 0)))], (z - a, .04)); x = K.tank(57, z - a, 3) * (1 + .12 * np.sin(TAU * 6.1 * t) * smooth((t - (s - a)) / 1.))[:, None]
    note((x * .75 + .25 * filt(x, 500, None, 1)) * g[:, None], a, -22, 0, 'lamps', -12, 'sun_on_her', 'her own light, a warm A; it trembles')
    for j, u in enumerate(SLATS): hit(slats(50, j, 4), d + u, -18.5 - .6 * j, 0, 'lamps', -14, 'shutter_down' if j == 0 else None, 'her shutter lets itself down, slat by slat, until there is a line' if j == 0 else None)
    f = Q('flank'); n = N(z - f); q = np.linspace(.8, -.55, n); y = ray(5, f, n / SR, .18, .3); note(np.c_[y * np.cos((q + 1) * np.pi / 4), y * np.sin((q + 1) * np.pi / 4)], f, -22.5, 0, 'lamps', -12, 'flank', 'a long black side goes across her face, with one white line on it: a straight tone, from the right to the left, and under it the engine. It has not gone by when the picture is over', sharp=True)
    note(ray(0, s - .1, z - s + .1, .5, .2), s - .1, -23, 0, 'nave', -10, 'sun_on_her', 'white comes up over her: her own A, but straight'); note(ray(2, s, z - s, .8, 0.), s, -27, 0, 'nave', -10, 'sun_on_her')
def rib(k, d=1.5):
    """a rib of its belly goes over us, as big as a house: shoved air and iron, high as it comes and low as it goes"""
    n = N(d); t = np.arange(n) / SR; u = (t - .45 * d) / (.16 * d); e = np.where(u < 0, np.exp(-.8 * u * u), np.exp(-.55 * u)); f = 2 ** (-.35 * np.tanh(.8 * u)); ph = np.cumsum(f) / SR; x = .9 * rms1(filt(white(n, k), 45, 210, 2)) + .75 * rms1(filt(white(n, k + 1), 210, 900, 1)) * np.exp(-(u / 1.1) ** 2) + sum(a * np.sin(TAU * q * ph + q) for q, a in ((73.4, .8), (110.1, .7), (146.8, .6), (220.2, .4), (311.1, .25))); return peak1(fade(np.tanh(.8 * x) * e, .02, .2))
def Y1():
    """half a second of peace; and then it comes over our heads from behind, and it does not stop coming"""
    a, p, w, d, z = on('Y1'), Q('prow_in'), Q('white_comes'), Q('dawn_drowned'), off('Y1'); D.lay('notes', dawn(a, d + .35 - a), a, [(a, -21.5), (p + .2, -22), (w, -25), (d - .4, -25), (d, -28), (d + .33, -78)], room='far', send=-9, what='the morning, before anybody has looked up: the sun\'s chord, and the dock turns in it, small and warm', cue=None)
    D.log.append((d, 'notes', 'dawn_drowned', 'the glad notes go, and do not come back: its body has covered the sun like a lid', -25, False)); e = p - .36; n = N(w - e + 1.2); u = np.arange(n) / n; x = np.c_[[rms1(filt(white(n, 60 + c), 32, 260, 2)) + .5 * rms1(filt(white(n, 62 + c), 260, 1100, 1)) * u for c in (0, 1)]].T * (np.sin(np.pi * np.clip(u * .92, 0, 1) ** 1.6) ** 1.2)[:, None]
    low(x, e, -18, 0, 'far', -12, 'prow_in', 'over our heads, from behind us, the point of a black blade: air, shoved aside by something that has no end. One hears it before one sees it', sharp=False); m_ = N(d + .34 - a); y = (K.tank(83, m_ / SR, 63) + .6 * K.tank(78, m_ / SR, 64)) * (1 + .16 * np.sin(TAU * 5.3 * np.arange(m_) / SR))[:, None]; note(y * line(m_, (0, 0), (.5, .7), (w - a, .75), (w - a + .3, 1.), (d - a, 1.), (d - a + .32, 0))[:, None], a, -18.5, .1, 'far', -9, None, 'and in it, as long as the sun is there, two warm high notes that tremble a little: over all that iron one still hears them'); r0, st_, m = PROW1
    for j in range(m):
        T = p + r0 + st_ * j
        if T < z - .3: low(rib(64 + 2 * j), T - .45 * 1.5, -21 + min(4.5, 1.1 * j), .22 * (-1) ** j, 'tunnel', -10, what='rib after rib goes over us, at one distance' if j == 0 else None, sharp=False)
    low(clamp(61, 1.3), w, -15, 0, 'nave', -8, 'white_comes', 'its lamp is over us now, and finds the dock: the chord opens all at once, and the hum of the dock is drowned in it'); hit(switch(62), w, -16, 0, 'nave', -8, 'white_comes')
    for j, q in ((0, 0), (2, -.5), (1, .5)): note(ray(j, w, z - w, .003, .5), w, -23.5, q, 'nave', -10, 'white_comes', sharp=True)
def K5():
    a, m, c, z = on('K5'), Q('gaps_meet'), Q('covers'), off('K5'); n = N(z - a); t = np.arange(n) / SR; i = min(n - 1, N(m - a)); f = hz(OURS)
    df = line(n, (0, 6.5), (.35 * (m - a), 5.0), (m - a, 0)); p1 = TAU * f * t; p2 = TAU * np.cumsum(f + df) / SR; p2 = p2 - p2[i] + p1[i]; tone = lambda p: np.sin(p) + .20 * np.sin(2 * p) + .45 * np.sin(p / 2) + .06 * np.sin(3 * p)
    w = .55 * (1 - smooth((t - .3) / (m - a - .3))); A, B = tone(p1), tone(p2); x = np.c_[A * (1 - .5 * w) + B * (1 - w), A * (1 - w) + B * (1 - .5 * w)] * line(n, (0, .0), (.5, .55), (m - a - .2, .85), (m - a + .15, 1.), (z - a, .85))[:, None]; q = smooth((t - (c - a)) / .22)[:, None]; x = x * (1 - q) + (filt(x, None, 330, 2) * 1.25) * q
    note(x, a, -20, 0, 'lamps', -9, None, 'two notes that are nearly one, and beat: the hook in the glass and the gap in the rows. Slower, slower; and then they are one note, D, and it stands still'); D.also('gaps_meet', 'they are one')
    note(hook(65, 2.4, .5), m, -24, 0, 'lamps', -7, 'gaps_meet', 'the empty hook hangs in the empty place'); hit(knuckle(66, 1.), c, -21, .05, 'lamps', -11, 'covers', 'her hand over it: wool on thick glass. The note goes dull'); hit(K.cloth(.5, 67, 300, 2000), c - .35, -32, .1, 'lamps', -14)
# ------------------------------------------------------------------------------------------------ the warship
PULSE = .6                                                                                  # it does everything at this distance: keys, beams, boots, windows
def B1():
    h, a, z = Q('heads_turn'), on('B1'), off('B1'); t = h - PULSE * int((h - a) / PULSE); j = 0
    while t < z - .02:
        if abs(t - h) > .01: hit(keys(70 + j % 3), t, -26, 0, 'nave', -5, what='two ranks of soldiers press the same key at the same time' if j == 0 else None)
        t += PULSE; j += 1
    hit(heads(74), h - HEADS, -15, 0, 'nave', -7, 'heads_turn', 'all the helmets turn: one click'); hit(heads(75), h + .32 - HEADS, -18, 0, 'nave', -7, what='and one when they have all arrived')
def B2():
    e, l = Q('eyes_out'), Q('looks_down'); note(ray(9, e, off('B2') - e, .25, 0.), e, -26, 0, 'nave', -11, 'eyes_out', 'the shadow goes up over her eyes, and the chord opens with it'); hit(K.leather(.4, 76, .4, .9), l, -27, 0, 'nave', -14, 'looks_down', 'a collar'); hit(keys(77, 3), l + .1, -26, .1, 'nave', -8, 'looks_down')
def sign(a, z, top, room='lamps', what=None):
    """the wanted one turns by halves: each time the blink of the crate, as on the Aurora's screen"""
    t = a + SIGN['rest']; j = 0
    while t < z - .05: hit(ui(69, .16), t, top, -.6, room, -13, None, what if j == 0 else None); t += SIGN['rest'] + SIGN['go']; j += 1
def B3():
    a, p, s, z = on('B3'), Q('pawn'), Q('sends'), off('B3'); hit(ui(69, .16), a + .04, -26, -.6, 'lamps', -13); sign(a - .55, z, -27, what='on the table one small sign turns: A, the blink of the lost box')
    hit(K.leather(.55, 70, .45, .8), a + .42, -28, -.15, 'lamps', -14, None, 'a long glove, with one more piece in it'); hit(snick(80, 1180, .05, .8), p, -17.5, -.25, 'nave', -13, 'pawn', 'she sets a piece down: glass on glass'); hit(china(81, .5, 80, 1.), p, -26, -.25, 'nave', -12, 'pawn'); hit(K.leather(.6, 82, .5, .8), s - 1.0, -29, .2, 'lamps', -14, what='a long glove')
    hit(heavy(.42, 83, 90), s - .06, -19, 0, 'nave', -13, 'sends', 'with the side of her hand she pushes all of them out')
    for j in range(FAN): q = -.6 + 1.2 * j / (FAN - 1); T = s + ROW3[0] + .003 * j; hit(snick(84 + j, 1500 + 90 * j, .02, .3), T, -27, q, 'nave', -14); note(ray((0, 1, 2, 4, 3)[j], T, z - T, .004, 0.), T, -28.5, q, 'nave', -12, 'sends' if j < 3 else None, 'and they go on by themselves, five in one rank, and each draws a straight line' if j == 0 else None)
    for j in range(3, 15):
        T = s + ROW3[0] + (ROW3[1] + ROW3[2] * j) / ROW3[3]
        if T < z - .06 and j != GAP3[0]: hit(keys(1620 + j, 10), T, -26.5 - .3 * j, .1 * (-1) ** j, 'nave', -11, what='row after row is looked at: ten boxes, a tick; ten boxes, a tick' if j == 3 else None)
    [hit(ui(m, .16 if i == 2 else .045), s + GAP3[1] + i / 12, -26.5 + (i == 2), .2, 'lamps', -13, what='four corners close on a place where nothing stands: down to A; and in that row there is no tick' if i == 2 else None) for i, m in enumerate((81, 76, 69)) if s + GAP3[1] + i / 12 < z - .1]
def B4():
    a, o, s, l, g, z = on('B4'), Q('lamp_out_of_chest'), Q('lamp_set'), Q('nose_lit'), Q('let_go'), off('B4'); P = ((-.34, .0, 4.5), (-.50, .003, .5), (-.62, .0012, -2.), (-.70, .002, -4.), (-.76, .0035, -5.5), (-.80, .0008, -7.)); CLAW = (.12, -.28, -.48, -.60, -.68, -.74); note(ray(0, a, o - a, .01), a, -25, 0, 'nave', -11, None, 'a row of lamps in a row of chests')
    for x, T, h, w in ((K.relay(90), o, -18, 'the lamps are taken out of the chests: one click'), (K.slab(91, 230, .16, .5), s, -17, 'set into the noses'), (K.ratchet(.24, 92, 4), s + .12, -21, 'a quarter turn')):
        for q, d, v in P: hit(x, T + d, h - 7 + v, q, 'nave', -11, {o: 'lamp_out_of_chest', s: 'lamp_set'}.get(T), w if d == 0 else None)
    hit(switch(93), l, -20, 0, 'nave', -10, 'nose_lit')
    for j, (q, d, v) in enumerate(P): note(ray((0, 1, 2, 4, 5, 3)[j], l, g - l + d, .002, .5), l, -21.5 + v, q, 'nave', -9, 'nose_lit' if j < 2 else None, 'a row of hard white eyes: on' if j == 0 else None, until=g + d)
    for j, (_, d, v) in enumerate(P):
        q = CLAW[j]; hit(clamp(94 + j, .9), g + 2 * d, -18.5 + .75 * v, q, 'nave', -8, 'let_go', 'the claws let go, all of them at once' if j == 0 else None)
        if j % 2 == 0: low(torn(1.25, q, 97 + j, (58, 59.5, 57)[j // 2], .5, .10, 15.), g + .05 + .02 * j, -20 + .6 * v, 0, 'nave', -9, 'let_go' if j == 0 else None, 'and the whole row drops: their note falls out of the room' if j == 0 else None, sharp=False)
def Y2():
    """they drop in pairs, in step, and pass us; and then one sees how long it is. One hears the first pair, and the one that goes over the lens. The others are many, and that is all they are"""
    g, c, r, e, z = Q('rays_go'), Q('crosses_lens'), Q('comes_round'), Q('rays_gone'), off('Y2'); m, late = DROP2; each = (e - late - g) / (m - 1); d = 1.15
    for j in range(m):
        T = g + each * j; q = .55 * (-1) ** j; t = T + COMES2; hit(clamp(150 + j % 4, 1. if j == 0 else .5), T, -15 if j == 0 else -27 - .12 * j, q * .6, 'nave' if j == 0 else 'far', -10, 'rays_go' if j == 0 else None, 'two claws let go, quite near us: a pair drops out of the light' if j == 0 else 'and the next, and the next, already further off, every one at the same distance' if j == 1 else None)
        if j and t < z - .1: hit(gust(d, .9 if j % 2 else -.9, 96 + 3 * j), t - .36 * d, -27.5 if j < 10 else -31, 0, 'tunnel', -12, what='and they come past us: air, and no note' if j == 1 else None, until=z, sharp=False)
    D.log.append((e, 'hits', 'rays_gone', 'the last pair is out: no claw any more', -25, False))
    hit(torn(LENS2, .12, 99, 64.5, 2.2, .30, 13.), c - .30 * LENS2, -12, 0, 'tunnel', -12, 'crosses_lens', 'one goes right over us: a black knife; and it has a note, torn as cloth is torn, and it falls', sharp=True); low(boom(98, .7, 46, .8), c, -15.5, 0, None, 0, 'crosses_lens')
    note(no_end(z - r), r, -13., 0, 'nave', -9, 'comes_round', 'and we see how long it is. The bass of its organ goes down a step, and a step, and a step, and never gets any lower', until=z, sharp=True)
# ------------------------------------------------------------------------------------------------ the Aurora
def glass3(T, each, top, ns=HERS, oct_=0, cue=None, what=None, dur=2.6, room='nave', until=None, pan=0.):
    for j, m in enumerate(ns): note(glass(m + oct_, dur), T + j * each, top, pan, room, -8, cue if j == 0 else None, what if j == 0 else None, until=until, sharp=True)
def smile(T, long, top, k=0, cue=None, what=None, pan=0.): note(held(WRONG, long, k), T, top - 2, pan, 'lamps', -14, cue, what, sharp=True); note(fade(glass(WRONG, long, k), .001, .03), T, top - 3, pan, 'lamps', -14, cue, sharp=True)
def damp(T, k, top=-24, cue=None, what=None): hit(K.clink(k, 900, .09, .7), T, top, 0, 'lamps', -16, cue, what)
def talk(who, a, b, k, top=-22, pan=0., room='lamps', send=-13, cue=None, what=None, ask=False, flat=False, until=None): voice(murmur(who, b - a, k, ask, flat), a, top, pan, room, send, cue, what, until=until)
def step(T, k, top=-21, pan=0., room='hull', cue=None, what=None, go=.34):
    hit(heel(k), T - HEEL, top, pan, room, -9, cue, what)
    if go: hit(release(k), T + go, top - 8, pan, room, -10)
def S2():
    """a door has shut on the war. Here is nothing: something very big and hollow, and a ring of glass round it as thin as a hair. Then we fall in: through the ring, which is one soft blow of air, and along the rings of the wall, which come slower and slower; and there is an engine, somebody's. It goes over the cut"""
    a, z = on('S2'), off('S2'); d = z - a; by = rings2(d); w = by[0] + .01; hit(filt(K.slab(1640, 62, .16, .25), None, 210, 2), a, -28, 0, 'far', -2, None, 'as if a door had shut: the organ, the wheel, the claws, all of it is gone. We are somewhere else')
    for m, g in ((86, -34), (93, -39)): x = passing(m, w + .75, w, 1641 + m); note(x * line(len(x), (0, 0), (.40, 0), (1.05, .62), (w - .04, 1.), (w + .16, .5), (w + .7, 0))[:, None], a, g, .05, 'far', -5, None, 'a hole in the stars, and a ring round it as thin as a hair: glass, bowed, as in the second film. It comes at us, and is gone' if m == 86 else None)
    D.lay('creature', hiss(w + .75, 1650) * np.array([1.22, .72]), a, [(a, -80), (a + .22, -80), (a + .5, -39), (a + 1.0, -35.5), (a + w - .06, -28), (a + w + .12, -31), (a + w + .5, -56), (a + w + .7, -80)], room='far', send=-12, what='her engine burns: a thin hiss, very far, and steady. It comes nearer until the ring; when she stands upright it is gone')
    low(whup(w + .9, w, 1660), a, -20.5, 0, 'far', -8, None, 'we go through it: the air gives way once, wide and soft and deep', sharp=False)
    air(rush(d + .3, by[1:], 1670, lambda t: -np.gradient(np.log(way2(t, d)), 1 / SR)), a, -29.5, 0, 'far', -14, None, 'and the rings of the wall go by, each a soft breath, slower and slower, until we hang before her window')
def S0():
    """her engine, near now; her three notes; and below her something pale, with one lamp on it"""
    h, l = Q('three_heads'), Q('lamp_below'); glass3(h, .40, -18.5, cue='three_heads', what='the Aurora: her glass motif, A, F, E', dur=2.8)
    note(drip(1301, FLAT, 1.9), l, -18.5, .15, 'far', -3, 'lamp_below', 'one drop of the wreck\'s own tone, between F and F sharp: there is somebody down there', sharp=True); b = Q('somebody'); note(harp(50, 3.), b, -18, .05, 'far', -7, 'somebody', 'and we see who: a mask, a sleeve, a lamp. The harp, D: from here on it is theirs', sharp=True); note(harp(57, 3.), b + .34, -20.5, .1, 'far', -7); voice(breath(1.2, .5, 1303, soft=.3), b - .1, -26, .05, 'dead', -13, None, 'breath, in a mask')
def A1():
    a, e, l, d, g, z = on('A1'), Q('engine_stops'), Q('lifts'), Q('door_opens'), Q('gun_sleeps'), off('A1')
    note(choir((38, 45, 51), e - a + .3, .02, .25), a, -20, 0, 'far', -8, None, 'where the last film stopped: the same chord, two people talking, and behind her back a pistol awake'); talk('engineer', a, e + .1, 682, -24, .35); talk('captain', a + .2, e + .15, 683, -25, -.35, ask=True)
    n = N(g - a + .4); note(awake(n / SR, 685) * line(n, (0, 1.), (e - a, 1.), (g - a, .8), (g - a + .35, 0))[:, None], a, -23, .1, 'nave', -11)
    low(powerdown(1.5, 101, 147., 27.), e, -14, 0, 'nave', -11, 'engine_stops', 'the engine stops: the floor goes out of the sound', sharp=True); low(boom(102, 1.2, 46, .6), e, -17, 0, 'far', -12, 'engine_stops')
    note(choir((62, 69, 76), d - l + .5, .7, .4), l, -26, 0, 'far', -7, 'lifts', 'nothing weighs anything: a high chord with no bottom to it'); note(glide(1.9, 103, (0, 62), (1.6, 74), (1.9, 74.3), rub=.6) * line(N(1.9), (0, 0), (.6, 1), (1.9, 0))[:, None], l, -25, 0, 'nave', -8, 'lifts', 'her hair comes up, all of it')
    for j, u in enumerate((.25, .62, .9, 1.35, 1.7)): hit(china((79, 86, 81, 88, 84)[j], .6, 104 + j, .4), l + u, -30 - j, (-.6, .4, -.2, .7, -.5)[j], 'lamps', -11, what='cups come off the desk' if j == 0 else None)
    hit(door(105, .55, .8), d - .04, -18, 0, 'lamps', -11, 'door_opens', 'a door behind her'); note(K.tank(58, z - d, 1) + .6 * K.tank(65, z - d, 2), d, -23, 0, 'lamps', -9, 'door_opens', 'warm light on her back, and two people in it', sharp=True); talk('apprentice', d + .45, d + 1.10, 106, -21, .2, ask=True, what='somebody young, glad'); hit(K.boot(107, 'iron', .7), d + .40, -26, .1, 'lamps', -12)
    note(charge(.55, 108, 1174.7, 200., .1)[::1] * line(N(.55), (0, 1), (.5, .2)), g, -21, .1, 'lamps', -12, 'gun_sleeps', 'the pistol goes to sleep behind her back', sharp=True); hit(snick(109, 900, .03, .6), g + .30, -24, .1, 'lamps', -14, 'gun_sleeps')
def kind(T, each, top, a=0, b=7, slow=0., pan=-.2, room='lamps', what=None, cue=None, tone=0., dur=1.1, stop=None):
    """his tune, from note a to note b"""
    for j in range(a, b): hit(china(KIND[j] + tone, dur, 110 + j), T, top - .5 * (j % 2), pan, room, -10, cue if j == a else None, what if j == a else None, until=stop); T += each * (1 + slow * (j - a))
    return T
def F1():
    a, g, s, z = on('F1'), Q('glint'), Q('sees_it'), off('F1'); note(pipe(69, .16, 1), a + .28, -20, .35, 'lamps', -11, None, 'the young one: a clay whistle, two notes up'); note(pipe(77, .5, 2), a + .50, -19, .35, 'lamps', -11)
    kind(a + 1.02, .40, -18, 0, 4, what='the man with half a face of porcelain: a nursery tune, on a cup'); note(glide(.62, 113, (0, 87), (.6, 99)) * line(N(.62), (0, 0), (.15, 1), (.62, 0))[:, None], g - .06, -22, -.1, 'nave', -9, 'glint', 'a thin light goes over the porcelain', sharp=True)
    note(choir((39, 51), z - s + .1, .10, .3), s, -19, 0, 'far', -7, 'sees_it', 'he has seen it: his tune does not go on. E flat, very low', sharp=True); hit(china(KIND[4] + .35, 1.6, 115), s + 1.35, -26, -.2, 'nave', -8, what='one more note, a little flat')
def F2():
    s, h, z = Q('smile_on'), Q('to_him'), off('F2'); note(glide(1.0, 116, (0, 69), (.9, 74)) * line(N(1.), (0, 0), (.7, 1), (1., .2))[:, None], on('F2'), -27, 0, 'nave', -8, None, 'her hair, still rising'); smile(s, z - s - .02, -17.5, 7, 'smile_on', 'the smile: E flat, too fast'); note(pipe(77, .35, 3), s + .25, -26, .4, 'lamps', -9, None, 'somebody is glad of it')
    note(choir((39, 45, 51), z - h + .1, .10, .2), h, -18.5, 0, 'far', -8, 'to_him', 'her eyes go to him, and the smile stays where it was: low voices under it', sharp=True)
def A2():
    a, g, c, n, z = on('A2'), Q('gives_cup'), Q('copies'), Q('notices'), off('A2'); talk('steward', a + .3, a + 1.6, 120, -31, .7, 'far', -6, what='far behind, he is saying something to the captain'); talk('captain', a + 2.0, a + 3.0, 121, -32, .5, 'far', -6); talk('steward', a + 3.1, z - .1, 122, -31, .7, 'far', -6)
    [hit(filt(K.boot(1610 + j, 'iron', .55), 130, 2600, 1), a + u, -27.5 - j, .45 - .25 * j, 'lamps', -11, what='two soft soles: she comes with something in her hand' if j == 0 else None) for j, u in enumerate((.25, .80))]; talk('apprentice', a + .25, g - .05, 123, -21, .10, ask=True, what='would you like some tea'); hit(china(79, .8, 124, .7), g, -20, -.3, 'lamps', -12, 'gives_cup', 'a cup'); hit(bead(125, 330, 1.6, .5), g + .12, -27, -.3, 'lamps', -12, what='and a globe of tea that wobbles over it')
    glass3(g + .62, .40, -21.5, what='she stands there: her three notes, A, F, E', dur=2.0, pan=-.4)
    for j, (m, d) in enumerate(((69, .26), (77, .26), (76, .30), (74, max(.2, n - c - .98)))): note(pipe(m, d, 126 + j, .8), c + (0, .30, .60, .98)[j], -19.5, -.10, 'lamps', -11, 'copies' if j == 0 else None, ('and beside her the same three notes on the whistle, a little wrong', None, None, 'and then the fourth, D, as if there were nothing to it. She has never played that one')[j], sharp=j == 0)
    note(glass(76, 2.4), n, -21, -.4, 'nave', -7, 'notices', 'she looks, and the whistle stops; her E again, alone: she has no face for this', sharp=True)
def F3():
    a, t, w, z = on('F3'), Q('tells'), Q('waved_off'), off('F3'); hit(K.card(.16, 260, 700, 4200, 70, (1.3, 2.2)), t, -26, -.2, 'lamps', -14, 'tells'); talk('steward', t - .05, w + .02, 132, -18.5, -.2, cue='tells', what='he tells it: low, exact, not loud', until=w + .03); note(choir((45, 57, 69), w - t + .02, .3, .05), t, -25, 0, 'far', -9, None, 'the bubble and its shadow are the same: one note in three octaves. It is true', until=w + .04); note(awake(w - t, 133), t, -31, .1, 'nave', -10, until=w + .04)
    hit(rings(134, 7, .4), w - .12, -17.5, .5, 'lamps', -11, 'waved_off', 'steel rings: the captain\'s hand moves it aside, like a branch'); n = N(.55); q = np.linspace(.75, -.35, n); x = slide_(.55, 135, 500, 2600); hit(np.c_[x * np.cos((q + 1) * np.pi / 4), x * np.sin((q + 1) * np.pi / 4)], w, -22, 0, 'lamps', -14, 'waved_off')
    for j in range(2): hit(K.dull(136 + j, 130), w + .62 + .30 * j, -22, -.35, 'lamps', -14, what='and pats his shoulder' if j == 0 else None); hit(rings(138 + j, 3, .12), w + .63 + .3 * j, -26, 0, 'lamps', -12)
    talk('captain', w + .45, w + 1.25, 139, -21, .5, what='there, there'); hit(china(KIND[3], 1.6, 113), z - .52, -22, -.2, 'nave', -8, what='C: his tune, where it stopped')
def shot_from_far(T, k, top, pan=.1, dull=1500, room='tunnel', stop=None):
    """what the recording shows: her gun, the skin of light, the tag. As small as the picture"""
    hit(filt(rifle(k), None, dull, 1), T, top, pan, room, -7, None, 'her gun, from very far away, as one remembers a thing', until=stop); hit(skin(k + 1, .6, 1.8), T + .32, top + 3, pan - .2, room, -8, until=stop) if stop is None or stop > T + .36 else None
def W3():
    """she wipes it out: the first of three. After it something is missing in the room"""
    a, f, w, z = on('W3'), Q('finger_on'), Q('wiped'), off('W3'); shot_from_far(a + SHOT3, 3902, -25, .1, 1700, 'lamps', stop=w); hit(tag(394, TAG, 1.6), a + SHOT3 + .30, -26, -.1, 'lamps', -8, None, 'the tag, D', until=w); hit(K.cloth(.5, 1400, 300, 1900), f - .45, -31, .5, 'lamps', -14, what='a sleeve; she is in no hurry')
    g, e = WIPES3; hit(wipe(w - f - g + e, 1401), f + g, -21.5, 0, 'lamps', -14, 'finger_on', 'a fingertip is set down, and rubs over wet glass, from the left to the right', until=w + e + .01); D.log.append((w, 'hits', 'wiped', 'and where the picture was there is a hole, in the sound of the room too', -80, False)); hit(snick(1402, 2300, .008, .1), w + .48, -31, .3, 'lamps', -13, what='the finger leaves the glass'); q = Q('whose'); e = q + EYES3; glass3(w + WIPES3[1] + HOLE + .012, .24, -27, cue='whose', what='in the glass that is left she stands herself: A, F, E, very quietly. There is no fourth', dur=.55, room='lamps', pan=.05)
    hit(K.hinge(1405, .15, 560), e + .10, -29.5, .55, 'lamps', -11, what='her eyes go to the side: nothing. Only the room, and the others in it: a chair'); voice(breath(.42, .3, 1406, soft=.6, sigh=.5, body=.4), e + .24, -29.5, -.5, 'lamps', -11, None, 'and somebody breathes. She is listening too')
# ------------------------------------------------------------------------------------------------ the search
def beamset(T, d, top, js=(0, 2, 4), pans=(-.6, 0, .6), room='tunnel', send=-12, cue=None, what=None, edge=.0015):
    """white lamps on something: on, and straight, and off"""
    hit(switch(140), T, top - 1, 0, room, send, cue); hit(switch(141, False), T + d, top - 4, 0, room, send)
    for j, p in zip(js, pans): note(ray(j, T, d, edge, .8), T, top - 4, p, room, send, cue if j == js[0] else None, what if j == js[0] else None, sharp=True)
def Y3():
    """not this one, not this one. The light comes at us along the rows: the far ones first, the nearest last; and all of them out together. The third time it stays"""
    a, z = on('Y3'), off('Y3')
    for k in range(4):
        T = Q(f'beam{k}') if k else a - DARK3 - .02
        if k < 3:
            for j in range(3): low(torn(.52, (-.35, .16, .62)[j], 1320 + 3 * k + j, (57, 58, 56.5)[j], .3, .3, 3.), max(T + DARK3 + .02 + .012 * j, a), -26.5 - j, 0, 'tunnel', -11, what='they move on to the next, all together' if k + j == 0 else None, sharp=False)
        if not k: continue
        e = T + DARK3 if k < 3 else z
        for j, (u, g, p, r) in enumerate(RANKS3):
            n_ = f'beam{k}' if j in (1, 3) else None; w = {(1, 0): 'the light comes on: far off, nearer, nearer, here. Each has its own click and its own note of their chord. Not this one', (2, 0): 'nor this one', (3, 0): 'nor this one; but now it stays on'}.get((k, j))
            hit(switch(140 + j), T + u, g, p, 'far' if j < 2 else 'tunnel', -10, n_, w); note(ray(r, T + u, e - T - u, .0015, .8), T + u, g - 2.5, p, 'far' if j < 2 else 'tunnel', -11, n_, until=z, sharp=j == 3)
        if k < 3: hit(switch(144, False), T + DARK3, -20.5, 0, 'tunnel', -11, None, 'and all of them out' if k == 1 else None)
        for j in range(2): hit(K.clink(142 + 3 * k + j, 520 + 60 * j, .5, .6), T + RANKS3[3][0] + .09 + .03 * j, -30, -.28, 'tunnel', -6, what='iron, warmed' if k + j == 1 else None)
def helmet(x): return filt(x, 300, 1500, 1)
def Y4():
    a, h, o, m, z = on('Y4'), Q('held'), Q('hello_worker'), Q('moves_on'), off('Y4')
    for u, g in ((.0, -30), (.46, -26)): beamset(a + u, .30, g, (0,), (-.7 + u,), what='it comes along the row' if u == 0 else None)
    beamset(h, m - h, -16.5, (0, 3), (-.1, .1), cue='held', what='it stops on somebody, and stays. It does not blink, whatever they do')
    voice(helmet(sharp_breath(150, .4, 800)), h + .05, -24, .1, 'hull', -8, what='somebody in a helmet'); voice(helmet(sharp_breath(151, .5, 700)), o - .62, -25, .1, 'hull', -8, what='a breath, to say it with')
    hello(o, -17.5, .1, 'hull', -4, 'hello_worker', 'and says the hello, small and warm', lambda m_, d: filt(K.keeper_tone(m_ + 12, d), 450, 4500, 1), shut=False); D.log.append((o + GREET[2][1] + .2, 'notes', None, 'nothing. The white tone goes on as if nobody had said anything', -17, False))
    voice(helmet(sigh(152, .9)), m + .16, -22, .1, 'hull', -8, 'moves_on', 'off; and somebody breathes out'); beamset(m + .10, .30, -25, (0,), (.6,), cue='moves_on', what='the next box'); beamset(m + .60, .30, -32, (0,), (.8,))
def R1():
    s = [Q(f'stripe{k}') for k in (1, 2)]; st_ = Q('stripe_stays'); a, z = on('R1'), off('R1'); w = WALK1; stop = s[1] + w['stop']
    for j in range(6):
        T = stop + w['slow'][j]; k = 0
        while T > a - .1: hit(K.boot(160 + 10 * j + k, 'iron', .8), max(T, a), -27 - 1.5 * (j % 3), min(w['x'][j] / 2.6 + .17 * k, .92), 'hull', -7, what='the morning shift: boots, no two alike' if j + k == 0 else None); T -= .5 * 1.30 / w['v'] * (1 + .05 * (j - 2.5) / 2.5); k += 1
    for j, (who, u, d, p) in enumerate((('broad', .15, 1.1, .7), ('small', .95, .75, .8), ('brim', 1.95, 1.2, -.1), ('tall', 2.5, .75, .7))): talk(who, a + u, a + u + d, 170 + j, -23 if j < 2 else -26, p, 'hull', -7, what='talk, about nothing' if j == 0 else None, until=s[1] + .32)
    for j, u in enumerate((.3, 1.1, 2.3, 2.9)): hit(tok(174 + j, (81, 79, 84, 77)[j]), a + u, -29, (.55, .35, .25, -.3)[j], 'hull', -8, what='their lamps' if j == 0 else None)
    for k, T in enumerate((*s, st_)):
        last = k == 2; d = (z - T - STRIPES[0]) if last else STRIPES[1]; n = N(d); t = np.arange(n) / SR; q = line(n, (0, -.9), (d if not last else .75, .9 if not last else .0)); e = (smooth(t / .22) if last else smooth(t / .25) * smooth((d - t) / .25)); y = ray((0, 1, 4)[k], T + STRIPES[0], d, .003, .6) * e; y2 = ray(2, T + STRIPES[0], d, .003, 0.) * e * .5; x = y + y2
        note(np.c_[x * np.cos((q + 1) * np.pi / 4), x * np.sin((q + 1) * np.pi / 4)] * 1.3, T + STRIPES[0], (-19.5, -18, -16.5)[k], 0, 'hull', -9, f'stripe{k + 1}' if not last else 'stripe_stays', ('white light goes over the wall and over them. Heads turn', 'again. They stop', 'and this one stays')[k], sharp=False)
    voice(sharp_breath(178, .3, 850), s[1] + .20, -25, .2, 'hull', -9); d = z - st_ - .1
    for j, p in enumerate((-.5, .3, .7)): hit(shaking(d, 180 + j), st_ + .1, -26 - j, p, 'hull', -9, what='in all their hands the lamps shake' if j == 0 else None)
def R2():
    a, t, h, z = on('R2'), Q('takes_hand'), Q('hooded'), off('R2'); note(ray(4, a, z - a, .003, .6) + .5 * ray(2, a, z - a, .003, 0.), a, -18, 0, 'hull', -10, None, 'the white tone, over everything'); n = N(h - a); hit(shaking(h - a, 184) * line(n, (0, 1.), (t - a + .1, 1.), (t - a + .7, .32), (h - a, .30)), a, -21, .2, 'hull', -10, None, 'one lamp shakes', until=h)
    voice(sharp_breath(185, .35, 1000), a + .22, -26, .25, 'hull', -10); hit(K.leather(.7, 186, .45, .75), t - .12, -19, -.15, 'hull', -11, 'takes_hand', 'a big glove closes on a small one; the lamp shakes less'); voice(sigh(187, .9), t + .55, -27, .2, 'hull', -10)
    note(K.tank(65, h - a + .2, 5) * line(N(h - a + .2), (0, .8), (h - a, .8), (h - a + .14, 0))[:, None], a, -29, .2, 'hull', -10, None, 'its own small light'); hit(K.scrape(.52, 188, 600, 2600, 50, .75), h - .52, -23, .2, 'hull', -11); hit(K.clink(189, 1150, .16, .6), h, -15.5, .2, 'hull', -10, 'hooded', 'the hood comes down over it, and there is only the white')
# ------------------------------------------------------------------------------------------------ the wreck, and what comes back
LEAD = .17                                                                                  # a flash is heard so long before it is seen
def harp(m, d=2.6): return filt(V.harp(m, d), None, 5500)
def rising(d, k):
    """light in a fold of something very big: one soft breath, that goes up"""
    n = N(d); u = np.arange(n) / n; f = 290 * 3.6 ** smooth(u / .85); p = TAU * np.cumsum(f) / SR; w = lambda j, b: filt(white(n, k + j), None, b, 2) + 1j * filt(white(n, k + 40 + j), None, b, 2); air = lambda j: rms1(np.real(w(j, 80) * np.exp(1j * p))) + .5 * rms1(np.real(w(j + 9, 170) * np.exp(1j * 2.6 * p)))
    m = air(0) + .55 * np.sin(p) + .3 * np.sin(p / 2); a, b = air(1), air(2); return peak1(np.c_[m + .45 * a, m + .45 * b] * (np.sin(np.pi * u ** .55) ** 1.1)[:, None])
def D0():
    """from their window straight down to the one who is alone: three notes on glass, very small; the dark side of the ship; the harp"""
    a, f, z = on('D0'), Q('goes_into_fold'), off('D0'); glass3(a + .06, .34, -26.5, what='the three in the window: A, F, E, small', dur=1.4); low(K.passing(1310, 1.9, 52.), a + .15, -23, 0, 'far', -10, what='the belly of the ship goes by', sharp=False); note(harp(50, 3.), a + LAMP0, -19, .05, 'far', -7, None, 'and below it, by themselves, with one lamp: the harp', sharp=True)
    note(rising(z - f + .25, 1311), f, -17.5, .05, 'far', -6, 'goes_into_fold', 'the lamp goes into a fold of the wreck, and the light in there takes one soft breath, upwards', sharp=True)
def D1():
    a, u, z = on('D1'), Q('looks_up'), off('D1'); t = a + .20; j = 0
    while t < u - .12: hit(K.boot(200 + j, 'stone', .7), t, -26 - (j % 2), -.5 + .05 * j, 'dead', -8, what='far away: one person, walking' if j == 0 else None); t += WALKD1; j += 1
    for j, (m, v) in enumerate(((50, .25), (57, 1.35), (64, 2.45), (62, 3.55))): note(harp(m, 3.), a + v, -21.5, -.2, 'far', -7, None, 'their harp: nothing is wrong yet' if j == 0 else None)
    for j, v in enumerate((.9, 2.75)): note(drip(j), a + v, -31, (.6, -.7)[j], 'dead', 0, what='tones fall off something high up' if j == 0 else None)
    note(choir((50, 57, 62, 64), z - u + .8, .9, .8), u, -20, 0, 'far', -5, 'looks_up', 'they look up: it is very high'); note(harp(76, 3.), u + .05, -21, .1, 'far', -6, 'looks_up', sharp=True); voice(breath(1.9, .5, 206, soft=.3, sigh=.4), u - .3, -25, -.1, 'dead', -12, what='breath, in a mask')
MARKS = ((1,), (3,), 'ssl', (2,), (5,), 'ssl', (4,), 'ssl', (1,))                           # D2: groups of strokes; one comes back oftener than the others
def D2():
    a, m, h, z = on('D2'), Q('marks_appear'), Q('hand_near'), off('D2'); t = m - .02; j = 0
    for g in MARKS:
        for d in ((.07, .07, .20) if g == 'ssl' else (.075,) * g[0]):
            if t > h - .1: break
            hit(stone(81 - (5 if g == 'ssl' else 0) - (j * 7) % 3, .20 + d * 2.2, 210 + j, .8) * (1. if d < .1 else 1.15), t, -26.5, -.5 + .9 * (t - m) / (h - m), 'dead', -9, 'marks_appear' if j < 4 else None, 'the lamp comes along the wall, and there are strokes in it: each a small tick of stone. In groups; one of them, two short and a long, comes back' if j == 0 else None); t += d; j += 1
        t += .14
    note(harp(57, 3.), a + .1, -24, 0, 'far', -7); note(sung(45, z - m, 211, 1.2, .3), m, -28, 0, 'dead', -8, None, 'the wall hums'); voice(breath(2.3, .45, 212, soft=.2, catch=[(.8, .4, 0.)]), a + .4, -26, 0, 'dead', -14, what='they hold their breath'); hit(K.cloth(.6, 213, 400, 2600), h - .5, -31, .3, 'dead', -14); note(harp(65, 3.), h, -23, .1, 'far', -7, 'hand_near', 'a hand comes near, and does not touch', sharp=True); note(sung(46, off('D2') - h, 214, .4, .1), h, -27, .1, 'dead', -9, 'hand_near')
def D3():
    a, k, s, c1, b2, c2 = on('D3'), Q('eye_knows'), Q('starts_back'), off('D3', 0), on('D3', 1), off('D3', 1)
    for j, g in enumerate(EYE3):
        for q, u in enumerate((0, .10, .21)): t = a + g + u; hit(stone(76 - (q == 2) * 5, .30 + .25 * (q == 2), 220 + 3 * j + q, .8), t, -24.5 - (q == 1), -.35 + .22 * j, 'dead', -9, what='the eye goes along them, in jumps, and each time it is the same: short, short, long' if j + q == 0 else None) if t < k - .05 else None
    note(sung(46, c1 - k, 221, .05, .02), k, -23, 0, 'dead', -9, 'eye_knows', 'the eye stops: a half tone up', until=c1, sharp=True); voice(breath(2.4, .7, 223, tight=.6, catch=[(.35, .9, 0.)]), k - .55, -23, 0, 'lamps', -18, until=c1, what='the breath stops')
    if len(C.uses('D3')) > 1: voice(sharp_breath(224, .34, 800), max(s - .02, b2), -17.5, 0, 'lamps', -16, 'starts_back', 'and they start back', until=c2); hit(K.boot(225, 'stone'), b2 + .22, -20, .1, 'dead', -9, until=c2); hit(K.boot(226, 'stone', .7), b2 + .47, -23, .2, 'dead', -9, until=c2)
def flash(i): return on(i) - LEAD, off(i)
def scr(T0, T1, top, k, rate=6.5, hard=1., cue=None, what=None, room=None): hit(burin(T1 - T0, k, rate, hard), T0, top, 0, room, -16, cue, what)
def P1():
    a, z = flash('P1'); o = on('P1'); scr(a, z, -19, 230, 5.5, what='one sees it, and has heard it already: a burin, scratching'); n = N(.26); hit(peak1(filt(white(n, 231), 400, 3200, 1) * np.sin(np.pi * (np.arange(n) / n) ** .7) ** 1.3), o + .01, -15.5, .15, None, until=z, what='a hand wipes the dust off')
    note(current(z - a, 233, 100., .2), a, -24, .2, None, what='an orange lamp, on a cable', until=z); note(glass(69, 1.), on('P1'), -22, 0, 'far', -8, until=z)
def P2():
    a, z = flash('P2'); scr(a, z, -22, 234, 5.); hit(rung(235), on('P2') - .10, -18, .1, 'lamps', -12, None, 'a ladder', until=z); hit(rung(236), on('P2') + .36, -15.5, .1, 'lamps', -12, until=z); note(glass(77, 1.6), on('P2') + .06, -18.5, 0, 'far', -8, None, 'and hers: F, with a smile on it', until=z); note(held(WRONG, .6, 3), on('P2') + .20, -20, 0, 'far', -9, until=z)
def P3():
    a, z = flash('P3'); scr(a, z, -22, 237, 5.5); note(choir((38, 44), z - a, .1, .02), a, -20, 0, 'far', -7, None, 'a passage, going down: air, and somebody ahead', until=z); [hit(K.boot(238 + j, 'stone'), on('P3') + (-.12, .36)[j], -19, 0, 'far', -5, until=z) for j in range(2)]; hit(bead(240, 480), a + .5, -20, .5, 'far', -4, until=z)
def D4():
    f, s = Q('faster'), Q('stumbles'); c1, b2, c2 = off('D4', 0), on('D4', 1), off('D4', 1); scr(on('D4'), c1, -29, 241, 5.); T = [f - .52, f]; gap = .42
    while T[-1] + gap < c1 - .05: T.append(T[-1] + gap); gap = max(.30, gap * .88)
    for j, t in enumerate(T): hit(K.boot(242 + j, 'stone'), t, -20 + min(3, j * .7), -.1 + .2 * (j % 2), 'dead', -9, 'faster' if t == f else None, 'they walk faster' if t == f else None) if t > on('D4') else None
    t = on('D4') + .3; k = 0
    while t < c1: hit(K.hinge(250 + k, .14, 1500), t, -29, .3, 'dead', -10, what='the lamp swings' if k == 0 else None, until=c1); t += .42; k += 1
    for j, u in enumerate((.0, .78, 1.50)): voice(breath(.76, .9, 255 + j, tight=.8, shake=.3), on('D4') + u, -21, 0, 'lamps', -18, until=c1, what='breath: they want to get away from it' if j == 0 else None)
    if len(C.uses('D4')) > 1: scr(b2, c2, -22, 258, 7.); t = b2 + .08; [hit(K.boot(259 + j, 'stone'), t + u, -19, .1, 'dead', -9, until=c2) for j, u in enumerate((0, .30, .56)) if t + u < s - .1]; hit(K.boot(262, 'stone'), s, -16, .1, 'dead', -9, 'stumbles', 'they stumble', until=c2); hit(K.palm(263), s + .10, -17, .2, 'dead', -10, 'stumbles', 'a hand on the wall', until=c2); voice(sharp_breath(264, .3, 900), s + .02, -18, 0, 'lamps', -17, until=c2)
def P4():
    a, z = flash('P4'); r = Q('runs_red'); scr(a, z, -17, 265, 7.); [hit(runs(.17, 266 + j), r + .135 * j, -16.5 + .8 * j, (-.3, .1, -.1, .3)[j], None, 0, 'runs_red' if j == 0 else None, 'something runs along a groove, and spills over into the next, and the next; and it is not water' if j == 0 else None, until=z) for j in range(4)]; note(choir((39, 45), z - a, .05, .02), a, -21, 0, 'far', -8, until=z)
def P5():
    a, z = flash('P5'); s = Q('scored'); scr(a, s, -18, 267, 7.5); scr(s, z, -12.5, 268, 10., 1.2, 'scored', 'there was something in the middle. It has been scratched out'); scr(s, z, -15, 269, 13., 1.); note(choir((38, 39, 45), z - a, .1, .02), a, -18, 0, 'far', -8, until=z)
def P6():
    a, z = flash('P6'); scr(a, z, -17, 270, 9.); note(glass(69, 1.4), on('P6') - .02, -15.5, 0, 'nave', -8, None, 'and she was only curious: her A, quite calm', until=z); note(glass(77, 1.), on('P6') + .28, -16.5, 0, 'nave', -8, until=z)
def P7():
    a, z = flash('P7'); scr(a, z, -16, 271, 10.); scr(a, z, -19, 272, 14.); hit(bead(273, 390, 1.1, 1.1), on('P7') + .36, -11.5, 0, 'far', -3, None, 'one drop', until=z)
def P8():
    a, z = on('P8'), off('P8'); n = N(z - a); u = np.arange(n) / n; s = Q('score_all')
    for j, (r0, r1, g) in enumerate(((9, 15, -11), (11, 19, -12.5), (7, 22, -14), (13, 26, -15))): hit(burin(z - a, 274 + j, r0 + (r1 - r0) * u, .35 + .9 * u, 1500 + 210 * j, 2300 + 190 * j), a, g, (-.4, .4, 0, .1)[j], None, 0, 'score_all', 'the scratching runs over everything, denser and denser, until nothing is left. And stops' if j == 0 else None, cap=0.)
    low(rumble(z - a, 279, 40, 200, 9) * (.3 + .7 * u)[:, None], a, -16, 0, None); note(choir((38, 39, 44, 45), z - a, .2, .01), a, -17, 0, None, until=z)
def D5():
    c, l, h, z = Q('comes_to'), Q('looks_back'), Q('hallway'), off('D5'); voice(breath(1.6, 1., 280, tight=.3, sigh=.6, sob=2, voice=.25), c - .05, -15.5, 0, 'dead', -13, 'comes_to', 'nothing at all; and then a breath, as if they had been under water', sharp=True); hit(K.scrape(.34, 281, 500, 2200, 40, .2), c + HAND5, -25, .1, 'dead', -12, what='a hand comes off the wall')
    note(drip(3), l, -23, -.6, 'dead', 0, 'looks_back', 'a tone falls, far behind them. They do not know that way', sharp=True); voice(breath(1.9, .8, 283, shake=.5, broken=.4), l + .15, -23, 0, 'dead', -14)
    note(choir((38, 44), z - h + .9, .7, .4), h - .6, -20, 0, 'far', -7, 'hallway', 'and here it is again: the sound of that other passage'); hit(bead(284, 480), h + .55, -26, .5, 'far', -4)
def arc_curve(u): return 38 + 43 * np.sin(np.pi * .62 * u) ** 1.15                         # the pitch goes the way the line of light goes: up, and bending over
def D6():
    a, l, r, d, z = on('D6'), Q('lamp_up'), Q('arc_runs'), Q('arc_done'), off('D6'); creak(l - .05, 290, -27, -.4, 'dead', 'the lamp is lifted'); note(harp(50, 3.4), l + .1, -20, -.3, 'far', -6, 'lamp_up', 'D, on the harp', sharp=True); voice(breath(1.8, .5, 291, shake=.3), a + .1, -26, -.3, 'dead', -14)
    n = N(z - r + .05); t = np.arange(n) / SR; u = np.clip(t / (d - r), 0, 1); m = np.interp(u, np.linspace(0, 1, 200), arc_curve(np.linspace(0, 1, 200))); f = hz(m); x = []
    for s in (0, 1): ph = TAU * np.cumsum(f * (1 + .001 * wander(n, 2, 292 + s))) / SR; x.append(np.sin(ph) + .30 * np.sin(2 * ph) + .16 * np.sin(2.71 * ph) + .08 * np.sin(4 * ph))
    q = line(n, (0, -.1), (d - r, .7), (z - r, .5)); x = np.c_[x[0] * (1 - .6 * np.clip(q, 0, 1)), x[1] * (1 - .6 * np.clip(-q, 0, 1))] * line(n, (0, 0), (.25, .5), (d - r, 1.), (z - r, .7))[:, None]; note(x, r, -19.5, 0, 'far', -7, 'arc_runs', 'a line of light runs along something and bends, and the note bends with it: nothing else in here is curved')
    for j, m in TOOTH.items(): v = (m - 38.) / 88.5; hit(stone(old_scale(j), .5, 300 + j, .4), r + (d - r) * (.05 + .9 * v), -26 + 4 * v, -.1 + .8 * v, 'far', -8, what='small knocks of stone, all the way round it' if j == 0 else None)
    note(choir((50, 57, 64, 69), z - d + .6, .35, .3), d, -21, 0, 'far', -6, 'arc_done', 'it is finished, and hangs there')
def lit(q, *ks):
    """the second at which a light that goes along something (ks: (second, metres), ..., eased as the pictures do it) is at q metres"""
    for (a, u), (b, v) in zip(ks, ks[1:]):
        if q < v: x = np.linspace(0, 1, 2001); return a + (b - a) * float(np.interp((q - u) / (v - u), x * x * (3 - 2 * x), x))
    return ks[-1][0]
side7 = lambda j: float(np.interp(j, (0, 7, 12, 16, 22), (-.22, .28, .58, .60, .22))); side12 = lambda v: float(np.interp(v, (0, .35, .55, 1.), (-.10, .22, .50, .30)))                 # where a tooth stands in the picture: D7, D12
def D7():
    s, g, z = Q('ship_seen'), Q('gaps_seen'), off('D7'); a = on('D7'); F_ = ((s + FRONT7[0], FRONT7[1]), (g + FRONT7[2], FRONT7[3])); first = lit(TOOTH[0], *F_); low(boom(330, 5., 36.7, .1), a + .05, -16, 0, 'far', -9, what='a room like a hand held round something')
    note(choir((38, 45, 50, 57, 62), s - a + .4, .4, .4), a, -21, 0, 'far', -7); note(choir((38, 45, 50, 57, 64, 69), g - s + .5, .5, .5), s, -17, 0, 'far', -7, 'ship_seen', 'the ship: a chord with no third in it, older than glad or sad'); note(sung(38, z - s, 331, .3, .3), s, -21, 0, 'far', -9, 'ship_seen'); note(sung(50, z - s, 332, .5, .3), s, -23, .1, 'far', -9)
    for i, (j, m) in enumerate(TOOTH.items()): q = side7(j); T = lit(m + 1., *F_); hit(stone(old_scale(j), 2.4, 340 + j, .7), T, -17 - .12 * j, q, 'far', -7, what='the light runs along its teeth: a note of stone for each, D E G A C, from the heel to the tip. Where one is missing its note is missing; and once, in the middle, there is a wide hole' if i == 0 else None)
    note(choir((43, 50, 55, 62, 67), z - g + .1, .5, .3), g, -18, 0, 'far', -7, 'gaps_seen', 'all of it')
    for i, j in enumerate((2, 10, 15, 19)): note(harp(old_scale(j), 3.), g + .10 + .42 * i, -19, side7(j), 'far', -6, 'gaps_seen' if i == 0 else None, 'and very softly, on the harp, the notes that are not there: G, D, D, C. Whoever looks at it hears them' if i == 0 else None, sharp=True)
# ------------------------------------------------------------------------------------------------ the bridge
def pff(k):
    """an inhaler, pressed once"""
    n = N(.13); t = np.arange(n) / SR; return peak1(filt(white(n, k), 1500, 5200, 2) * np.clip(t / .003, 0, 1) * np.where(t < .055, 1 - 6 * t, .67 * np.exp(-(t - .055) / .012)) + .5 * modes((1900, 3100), (.012, .008), (1, .6), .13, k, .0003))
def small(x): return filt(x, 480, 3200, 1)                                                   # what comes out of the recording: it is a small thing
def F4():
    """W3 again, with another hand. A woman; a piece that is gone; nobody. And in the hole stands somebody else"""
    a, f, h, s, p, z = on('F4'), Q('finger_runs'), Q('at_the_hole'), Q('sees_her'), Q('plate_out'), off('F4'); hit(rings(354, 5, .3), a + .10, -23, -.6, 'lamps', -11, None, 'steel rings: the captain is at the desk')
    for j, (u, k) in enumerate(ROW4):
        T = f + u - .02; hit(snick(1410 + j, 1750, .010, .15), T, -23.5, SIDE4[k], 'lamps', -13, 'finger_runs' if j == 0 else None); hit(rings(1414 + j, 2, .08), T + .02, -28, SIDE4[k], 'lamps', -12)
        if k < 3: note(small(reed(NAV[(0, 4)[j]][0], .40, .25, 1420 + j)), T, -18.5, SIDE4[k], 'lamps', -10, 'finger_runs' if j == 0 else None, ('a finger on glass; the picture under it gets bright, and has a note: a concertina, very small. She comes', 'she stands before the door')[j], sharp=True)
        else: hit(filt(K.puff(1424, .5), 300, 1500, 1), T, -26, SIDE4[k], 'lamps', -10, None, 'the last one: an open door, and nobody. No note')
    hit(snick(1426, 1400, .012, .2), h - .03, -22, .1, 'lamps', -13, 'at_the_hole', 'it comes to the empty place, and there it stops; and so does everything else, for a moment'); hit(wipe(.26, 1401, -1.), f + BACK4 - .24, -24, .5, 'lamps', -14, None, 'and back to it: his finger rubs over the glass, as hers did; and again something is missing in the room'); hit(snick(1427, 1400, .012, .2), f + BACK4, -24, .1, 'lamps', -13); hit(snick(1432, 1700, .010, .2), s + LIFTS4, -27, .1, 'lamps', -13, None, 'the finger starts back')
    note(glass(69, 2.6), s, -17, .15, 'nave', -8, 'sees_her', 'in the dark of the hole stands somebody with red hair: her A', sharp=True); talk('apprentice', s + .10, p - .1, 353, -29, .05, 'far', -6, what='and beside her, a long way off, the young one, at ease'); hit(china(KIND[0], 1., 1428, .3), s + .62, -26, .42, 'nave', -8, what='somebody with half a face of porcelain sees him look')
    hit(slide_(.5, 1429, 420, 2400), p - .06, -21, 0, 'lamps', -14, 'plate_out', 'he draws the plate out'); hit(snick(1430, 900, .03, .6), p, -17.5, 0, 'lamps', -13, 'plate_out'); hit(rings(1431, 4, .2), p + .10, -23, .1, 'lamps', -11)
def A3():
    a, r, s, z = on('A3'), Q('shadow_reaches'), Q('shows_it'), off('A3')
    for k in range(4): t = a + STEP_A3 * (k + WALK['land']); step(t, 360 + k, -17 + .7 * k, -.5 + .15 * k, 'hull', what='the captain comes, heel by heel' if k == 0 else None, go=WALK['off'] * STEP_A3); hit(rings(370 + k, 4, .16), t + .03, -23, -.5 + .15 * k, 'lamps', -12)
    for j, u in enumerate((.5, 1.15, 2.1, 2.7)): hit(china((81, 86, 79, 84)[j], .5, 380 + j, .4), a + u, -28, (-.4, .3, -.1, .5)[j], 'lamps', -11, what='things that float get out of the way' if j == 0 else None)
    talk('apprentice', a + .1, r + .25, 384, -22, .2, what='the young one is telling her something, and stops', until=r + .3); note(choir((39, 51), z - r + .1, .8, .2), r, -20, 0, 'far', -7, 'shadow_reaches', 'the shadow gets to her first: E flat, low')
    hit(rings(386, 5, .38), s - .54, -19, 0, 'lamps', -11, None, 'an arm of steel rings is stretched out'); hit(snick(387, 1300, .02, .4), s, -17.5, .05, 'lamps', -13, 'shows_it', 'the hand opens, and there stands the row with the hole in it. That is how he asks: the room is gone for a moment'); hit(rings(388, 3, .10), s + .02, -20, .05, 'lamps', -12, 'shows_it'); note(glass(69, 2.), s + ASKS + HOLE + .28, -23, .1, 'nave', -8, None, 'her A, and nothing after it')
def F5():
    """what she says, and what its shadow says. The three things of W3 come back: the shot, the tag, the finger on the glass"""
    a, g, s, w, z = on('F5'), Q('argues'), Q('shadow_tells'), Q('shadow_wipes'), off('F5'); e = C.T('F5', SAID5); smile(g - .12, z - g - .02, -20, 11, 'argues', 'the smile, too fast. It lasts longer than anything else in here'); talk('alison', g, e, 390, -17.5, -.1, cue='argues', what='she explains: clear, friendly, all on one note', flat=True); hit(K.card(.16, 391, 700, 4200, 70, (1.3, 2.2)), g + .05, -26, .1, 'lamps', -14)
    T = g + .22; q = NAV[:3] + NAV[4:8]; m_ = sum(d for _, d in q); k = 0
    for m, d in q: u = (T - g) / 2.; note(reed(m, d * .23 * .95, .3, 392 + k), T, -24.5 - (3 if u > .8 else 0), .45 - 1.1 * u, 'far', -9, None, 'under it a small concertina walks by, waves, and is gone: she only went past' if k == 0 else None); T += d * .23; k += 1
    note(choir((39, 51), w - s + .1, .3, .1), s, -17.5, 0, 'far', -7, 'shadow_tells', 'and its shadow: a girl with a gun, and somebody goes out through a round door', until=w + WIPE5); f = s + 1.10 / 1.3      # plate5: she fires at 1.10 of the scene, and it runs at 1.3
    hit(filt(rifle(3900), None, 1500, 1), f, -21, .1, 'tunnel', -7, None, 'her gun, as in W3, and from as far away'); hit(skin(393, .8, 2.), f + .32, -20, -.1, 'tunnel', -8, until=w + WIPE5); hit(tag(394, TAG, 2.), f + .62, -21, -.1, 'tunnel', -6, what='the tag, D', until=w + WIPE5)
    hit(filt(wipe(WIPE5, 1401), None, 1700, 1), w, -21.5, .1, 'lamps', -13, 'shadow_wipes', 'a black hand wipes it out: the same finger on the same glass, only duller'); D.log.append((w + WIPE5, 'hits', None, 'and the hole; and the smile is still there', -80, False))
def F6():
    a, r, k, z = on('F6'), Q('reads'), Q('knows'), off('F6'); hit(filt(wipe(WIPE6[1], 1401, -1.), None, 1700, 1), a + WIPE6[0], -27.5, -.2, 'far', -10, None, 'once more, very small, in his hand: she is wiped out; and once more the room is gone for a moment', until=k); note(choir((39, 51), k - r + .1, .2, .1), r, -23.5, 0, 'far', -8, 'reads', 'he reads it, and then her', until=k); hit(rings(396, 2, .1), r + .04, -28, 0, 'lamps', -12)
    low(boom(397, 2.2, 36.7, .3), k, -16, 0, 'far', -11, 'knows', 'the captain knows: a drum'); hit(rings(398, 4, .14), k + .50, -20, 0, 'lamps', -12); hit(K.cloth(.32, 399, 300, 2400, 3), k + .52, -23, 0, 'lamps', -13, what='and lays the row face down against his coat'); hit(K.dull(1435, 190), k + .84, -20, 0, 'lamps', -14)
def A4():
    a, g, p, f, z = on('A4'), Q('grabs'), Q('pistol_up'), Q('captain_fires'), off('A4'); hit(K.cloth(.28, 400, 400, 3600, 2), g - .08, -15, 0, 'lamps', -13, 'grabs', 'a hand in her collar'); hit(K.blow(401), g, -14, 0, 'lamps', -13, 'grabs'); hit(rings(402, 9, .3), g, -16, .2, 'lamps', -11, 'grabs'); talk('captain', g + .10, p - .05, 406, -17, -.2, what='and who was that?', ask=True, until=p + .02)
    hit(K.slab(404, 420, .12, .7), p, -17, .2, 'lamps', -12, 'pistol_up', 'a fat short pistol'); hit(K.ratchet(.2, 405, 4), p + .18, -18, .2, 'lamps', -12, 'pistol_up')
    hit(K.cloth(.34, 1630, 350, 2800, 2), p + .10, -21, .35, 'lamps', -12, what='somebody comes between them'); talk('apprentice', p + .13, p + .75, 403, -16.5, .3, what='no, says the young one, with her hand up; and then nobody says anything', ask=True); hit(K.dull(1631, 160), p + .40, -24, .15, 'lamps', -13)
    for j, u in enumerate((.17, 1.07, 1.97, 2.87)): note(glass(81 if j % 2 else 86, .6), a + u, -27, .1 * (-1) ** j, 'nave', -9, None, 'the plate turns between them, and at every half turn it is bright' if j == 0 else None) if a + u < f - .1 else None
    n = N(f - g); note(bowstroke(line(n, (0, 45), (f - g, 46)), f - g, 407, (np.arange(n) / n) ** 1.5), g, -15, 0, 'far', -10, None, 'a bow leans on its string', until=f); low(gun(408), f, -12, .1, 'lamps', -12, 'captain_fires', 'a shot'); hit(gun(409, 80, .5), f, -13.5, .1, None, 0, 'captain_fires')
# ------------------------------------------------------------------------------------------------ time goes slow
def F7():
    """from the shot to the end of A5 is one sound: what a bang is when it has six seconds"""
    a, s = on('F7'), Q('slow'); r = Q('runs_again') if has('A5') else off('F7'); p = Q('passes_over') if has('A5') else r; low(undertow(1.4, 410, 57., 27.), s, -13, 0, 'nave', -12, 'slow', 'the shot goes on, and gets slower and lower: time runs down', sharp=True)
    n = N(r - a); t = np.arange(n) / SR; x = slowfire(n / SR, 411); q = line(n, (0, .1), (p - a - 1.2, .35), (p - a, 0.), (p - a + 1.2, -.6), (r - a, -.8)); g = line(n, (0, 1.), (s - a, .9), (s - a + .5, .34), (p - a - .9, .42), (p - a, .9), (p - a + .75, .30), (r - a - .55, .10), (r - a - .30, .0), (r - a, .0)) if has('A5') else line(n, (0, 1.), (s - a, .9), (r - a, .4)); low(np.c_[x[:, 0] * np.sqrt(1 - q), x[:, 1] * np.sqrt(1 + q)] * g[:, None], a, -12.5, 0, 'nave', -12, None, 'a ball of fire crawls by', sharp=False)
    m = line(n, (0, 45), (s - a, 45), (s - a + .7, 41), (p - a - 1., 41), (p - a, 43), (p - a + 1.2, 38), (r - a, 38)); note(bowstroke(m, n / SR, 412, line(n, (0, .0), (s - a + .3, .55), (p - a - .8, .6), (p - a, 1.), (p - a + .7, .45), (r - a - .42, .12), (r - a - .25, 0.), (r - a, 0.))), a, -14.5, 0, 'far', -8, None, 'everything there was to hear is one long stroke of one bow')
    note(glass(69, 3.5), s + .10, -22, 0, 'nave', -6, 'slow', 'and she is bored: A')
    for j, u in enumerate((1.15, 3.0, 5.62)):
        if a + u < r - .2: low(K.heart(413 + j), a + u, -20, 0, None, 0, None, 'her heart: it is in no hurry' if j == 0 else None)
def A5():
    """round it, while it stands; and then it is quiet for a moment, and then it was a real one"""
    p, r, z = Q('passes_over'), Q('runs_again'), off('A5'); b = r + BLOW5; x = np.zeros((N(1.6), 2))
    for j in range(9): y = ringbell((86, 88, 93, 91, 98, 95, 86, 93, 100)[j], 1.6, 420 + j, 3.); i = N(.09 * j); x[i:] += .5 * y[:len(x) - i]
    note(x * line(len(x), (0, 1), (.7, .8), (1.15, 0), (1.6, 0))[:, None], p, -19.5, -.2, 'nave', -8, 'passes_over', 'it goes over her, and the ends of one lock of hair light up', sharp=True); low(boom(430, 1.1, 34, .1), p - .05, -15, 0, 'far', -12, 'passes_over')
    hit(torn(.16, .7, 431, 81, .2, .3, 5.), r - .04, -17, 0, None, 0, 'runs_again', 'time comes back: it flies. Then four frames of nothing', until=r + 1 / 24., sharp=True)
    hit(pressure(432), b, -8, .15, 'lamps', -11, 'runs_again', 'and it goes into the wall: a door is slammed in one\'s chest', cap=-.8); low(boom(433, 1.3, 40, .7), b, -13, .1, 'nave', -11, 'runs_again')
    for j, (u, f_, q) in enumerate(((.16, 132, .2), (.30, 205, -.2), (.47, 96, .5))): hit(K.slab(434 + j, f_, .34, .7), b + u, -16.5 - 1.2 * j, q, 'lamps', -10, what='two plates and a pipe come off it' if j == 0 else None)
    hit(K.clink(437, 330, .9, .5), b + .48, -19, .5, 'nave', -9); hit(bits(1.0, 438, 26, 600, 2700, (1.1, 2.), falls=False), b + .20, -20, 0, 'lamps', -11, what='small things, and they do not fall: each knocks once, and goes on'); note(ears(z - b - .05, 439), b + .10, -28, 0, None, 0, None, 'two thin tones that nobody is playing')
LADDER = (74, 76, 77)                                                                       # the rings: D E F; and under her palm, G
def A6():
    a, h, z = on('A6'), Q('holds_arm'), off('A6'); note(bowstroke(line(N(z - a), (0, 38), (z - a, 38)), z - a, 440, line(N(z - a), (0, .5), (h - a, .7), (z - a, 1.))), a, -19, 0, 'far', -9, None, 'slow again'); hit(K.leather(.5, 441, .3, .7), a, -26, 0, 'nave', -13)
    for j, m in enumerate(LADDER): T = Q(f'ring{j + 1}'); hit(ringbell(m + 12, 1.2, 460 + j, 2.), T + .06, -25, -.35 + .2 * j, 'nave', -8, until=z); note(ringbell(m, 4.2, 442 + j), T, -15.5 + .4 * j, -.4 + .2 * j, 'nave', -7, f'ring{j + 1}', ('her hand goes up the arm, and every ring it passes is a bell: D', 'E', 'F')[j], until=z, sharp=True)
    note(ringbell(79, 3., 470), h, -16.5, .3, 'nave', -8, 'holds_arm', 'and G, under her palm', until=z, sharp=True)
    hit(K.palm(448), h, -17, .2, 'nave', -12, 'holds_arm', 'it has the elbow'); hit(K.leather(z - h, 449, .8, .6), h + .03, -18, .2, 'nave', -13, what='something is being asked of it that it cannot do', until=z)
def crack(k):
    """an arm breaks, and with it everything one hears. A tenth of a second, and as full as it can be"""
    n = N(CRACK7); t = np.arange(n) / SR; x = bone(k)[:n] + .7 * ringbell(75, .5, 451, 7.)[:n, 0] + .42 * np.sin(TAU * (58 * t + 1.1 * (1 - np.exp(-t * 40)))) + .85 * rms1(filt(white(n, k + 1), 420, 3000, 1)) * np.exp(-t / .045); return peak1(fade(np.tanh(3. * x), .0002, .012))
def A7():
    """one feels it before one sees it. And then one sees it, and hears nothing"""
    b, g, z = Q2('break'), Q('rings_go'), off('A7'); hit(crack(450), b, -7., 0, None, 0, 'break', 'nothing; and the arm breaks: the loudest thing in this scene; and then nothing again, as long as it hangs there wrong', cap=-.5)
    note(ringbell(75, 2.6, 451, 7.), g, -14.5, 0, 'nave', -8, 'rings_go', 'and when one hears again, the next bell after D, E, F, G is the wrong one: E flat', sharp=True); note(ringbell(63, 2., 452, 6.), g, -17, 0, 'nave', -8, 'rings_go')
    hit(spring(454, 26), g + .02, -15, 0, 'nave', -10, 'rings_go', 'and the rings are coming off like a spring'); talk('captain', g + .06, z - .1, 455, -16, .1, cue=None, what='a voice', until=z); voice(sharp_breath(456, .3, 1100), g + .55, -21, .4, 'lamps', -13)
def A11():
    """straight up at us, out of the fire, through the rings: a run of small bright knocks that climbs, and is cut off when the red is over the lens"""
    a, l, z = on('A11'), Q('leaps'), off('A11'); r = min(a + RED11, z - .02); hit(K.blow(1440), l, -14, 0, 'lamps', -12, 'leaps', 'two heels, off his chest'); hit(K.dull(1441, 88), l, -15, 0, 'nave', -10, 'leaps'); n = N(r - l - .02); u = np.arange(n) / n
    y = K.cloth(r - l - .02, 1480, 330, 3600, 3); y = y[:n] * (.18 + .82 * u[:len(y)] ** 1.3); hit(y, l + .02, -19, 0, 'lamps', -16, None, 'cloth, and a great deal of hair', until=r, sharp=False)
    for j, (t, m) in enumerate(zip(RINGS11, RUN11)): hit(ringbell(m, .34, 1461 + j, 5.), a + t, -30.5 + .75 * j, (.62 - .03 * j) * (-1) ** j, 'nave', -13, None, 'she comes up through the rings, and each of them knocks: faster and higher, from her A to two octaves over it, and past every D' if j == 0 else None, until=r)
    voice(drawn_breath(r - l - .05, 1442), l + .05, -22.5, 0, 'lamps', -17, None, 'and under it, hardly there, a breath drawn in', until=r)
    n = N(r - l); u = np.arange(n) / n; f = 130 * 5 ** (u ** 1.5); p = TAU * np.cumsum(f) / SR; o = np.stack([rms1(np.real((filt(white(n, 1443 + j), None, 170, 2) + 1j * filt(white(n, 1453 + j), None, 170, 2)) * np.exp(1j * p))) for j in (0, 1)], 1) * (.06 + u ** 2.2)[:, None]; low(o, l, -20, 0, None, 0, None, 'and the air before her', until=r); D.log.append((r, 'hits', None, 'CUT: the red is over the lens', -40, False))
def A8():
    a, g, v, h, z = on('A8'), Q('grille_off'), Q('into_vent'), Q('grille_home'), off('A8')
    for j in range(16): u = rng(460 + j).uniform(0, z - a - .3); hit(ringbell(rng(460 + j).choice((74, 76, 77, 79, 81, 86, 88)) + rng(j).choice((-.15, 0, .1)), 1.4, 461 + j, 4.), a + u, -27 - 3 * (j % 3), rng(j).uniform(-.8, .8), 'nave', -8, what='rings, all over the air, touching each other' if j == 0 else None)
    note(drawn(.9, 477, 196, 588), g - .22, -19, .4, 'lamps', -12, 'grille_off', 'the grille comes out of the wall by itself, to meet her', sharp=True); hit(snick(478, 640, .05, .9), g, -16, .5, 'lamps', -12, 'grille_off'); n = N(.95); u = np.arange(n) / n; x = filt(white(n, 479), 260, 1500, 1) * np.sin(np.pi * u) ** 1.3; hit(np.c_[x * (1 - .8 * u), x * (.5 + .5 * u)], v - .75, -18, 0, 'lamps', -12, None, 'she is in the air')
    hit(K.dull(480, 95), v, -15.5, .5, 'nave', -8, 'into_vent', 'she is in the wall'); hit(K.cloth(.3, 481, 300, 2400, 2), v - .05, -21, .5, 'hull', -9, 'into_vent'); hit(snick(482, 420, .06, 1.), h, -16, .5, 'lamps', -11, 'grille_home', 'the grille is shut'); hit(K.clink(483, 700, .3, .6), h + .02, -22, .5, 'lamps', -11, 'grille_home'); voice(breath(1.6, .8, 484, body=.5, shake=.7, ticks=0.)[:N(1.4)], a + .4, -25, -.2, 'lamps', -13, None, 'somebody breathes, on both knees')
def W1():
    p, s, t, z = Q('plate_open'), Q('tag_spins'), Q('takes_rifle'), off('W1'); hit(snick(490, 420, .05, 1.), p, -19, 0, 'lamps', -18, 'plate_open', 'her hiding place'); hit(slide_(.5, 491, 260, 1700), p + .02, -22, .2, 'lamps', -16, 'plate_open'); note(glass(69 - 12, 2.4), p + .30, -24, 0, 'nave', -8, None, 'A, low: she is at home here')
    hit(tag(492, TAG, 2.2), s, -16.5, .1, 'nave', -9, 'tag_spins', 'the blank tag, brushed by a hand: D. It is not her note'); [hit(tag(493 + j, TAG, .9), s + .32 + .27 * j, -25 - 2 * j, .1, 'nave', -9) for j in range(4)]; hit(snick(498, 520, .05, .9), t, -14.5, 0, 'lamps', -16, 'takes_rifle', 'a hand closes on the rifle'); hit(K.leather(.3, 499, .5, .8), t - .05, -26, 0, 'lamps', -16); hit(snick(497, 900, .04, .5), t + .34, -21, .1, 'lamps', -14, what='and takes it out')
def W2():
    a, z = on('W2'), off('W2')
    for j, m in enumerate((57, 65, 64, 63)): T = Q(f'click{j + 1}'); hit(snick(500 + j, hz(m) * 2, .06, .9), T, -15.5 + .5 * j, (-.2, .1, .3, 0)[j], 'lamps', -16, f'click{j + 1}', ('it unfolds, in four clicks: A', 'F', 'E', 'E flat; and it is awake')[j]); hit(glass(m + 12, 1.4, j, .4), T, -23, 0, 'nave', -9, f'click{j + 1}')
    T = Q('click4'); note(awake(z - T, 505) * line(N(z - T), (0, 0), (.25, 1), (z - T, .9))[:, None], T + .05, -20, 0, 'nave', -10, 'click4'); note(ember(z - a, 506) * line(N(z - a), (0, .1), (z - a, 1)), a, -26, 0, 'lamps', -14)
# ------------------------------------------------------------------------------------------------ not found

def B5():
    a, r, f, z = on('B5'), Q('rows_dark'), Q('fist'), off('B5'); k = 15
    for j in range(k): u = j / (k - 1); hit(switch(520 + j % 3, False), r + (a + ROWS - r) * u, -18.5 - .25 * j, .25 * (-1) ** j, 'nave', -11, 'rows_dark' if j == 0 else None, 'row after row goes dark: each a click, and lower' if j == 0 else None); note(ray(3 if j < 5 else 0 if j < 10 else 1, r + (a + ROWS - r) * u, .065, .002, .3) * 1., r + (a + ROWS - r) * u, -27.5, 0, 'nave', -11)
    sign(a, z, -23, what='only the sign goes on turning: A'); hit(K.leather(.6, 531, .75, .7), f - .1, -16.5, .1, 'nave', -13, 'fist', 'a long glove closes'); hit(knuckle(532), f + .36, -17, .1, 'nave', -12, 'fist', 'and leans on the glass')
def _lamps6():
    """keeper/film.py, lamps6: where the white lamps hang out there (x of the page), how big they are, and when each of them comes on"""
    g = np.random.default_rng(3); o = []
    while len(o) < 30:
        x, y = g.uniform(.50, 1.0), g.uniform(.05, .74)
        if all(np.hypot((x - q[0]) * 16 / 9, y - q[1]) > .098 for q in o) and y < .30 + .62 * (x - .30): o.append((x, y, .0030 + .0060 * g.random() ** 1.8, g.random()))
    return [(q[0], q[2], q[3]) for q in o]
LAMPS6 = _lamps6()
def K6():
    """one, and one, and one: they are going. She leans to the glass, and for a second and a half there is a morning in it. Then all of them"""
    a, b, t, s, z = on('K6'), Q('leans'), Q('all_turn'), Q('steps_back'), off('K6')
    for j in range(3): T = Q(f'lamp{j + 1}_out'); note(ray((0, 4, 2)[j], a, T - a + .02, .02, .4), a, -25.5, (.80, .52, .30)[j], 'nave', -11, None, 'the last white lamps of the search, far out: three straight tones' if j == 0 else None, until=T + .02); hit(switch(510 + j, False), T, -19.5, (.80, .52, .30)[j], 'nave', -10, f'lamp{j + 1}_out', ('one of them goes out', 'and one', 'and the last')[j])
    hit(K.cloth(.6, 541, 300, 2000), b - .05, -27, 0, 'lamps', -13, 'leans'); hit(knuckle(540, 1.), b + .62, -27, 0, 'lamps', -11, what='her glove on the glass')
    for m, u in ((57, 0.), (62, .40), (66, .80)): x = K.keeper_tone(m + 12, t - b - u); note(filt(x, None, 2600, 1) * np.linspace(.8, 1., len(x)), b + u, -21.5 + 1.5 * (m == 66), 0, 'lamps', -9, 'leans' if m == 57 else None, 'are they going? Her own tones, hummed: A, D, and up to the glad third' if m == 57 else None, until=t, sharp=m == 57)
    D.lay('notes', dawn(b, t - b + .02), b, [(b, -50), (b + .5, -31), (t - .02, -20.5), (t + .02, -20.5)], room='lamps', send=-12, what='and under them the morning of Y1, which had been covered, comes back')
    for j, (x, r_, q) in enumerate(LAMPS6): hit(switch(542 + j % 5), t + .26 * q + .02, -23 + 700 * (r_ - .003), 1.5 * (x - .55), 'nave', -10, 'all_turn' if q < .4 else None, 'her chord is cut off in the middle. One of them comes on; and one, and three, and all' if q == min(l[2] for l in LAMPS6) else None)
    hit(K.lamps_on(542, .09), t + .20, -17, .3, 'nave', -10); hit(clamp(548, 1.3), t + .31, -14, .15, 'nave', -9, None, 'and every one is turned to her')
    hit(K.cloth(.5, 546, 300, 2200), s, -21, 0, 'lamps', -13, 'steps_back'); hit(K.boot(545, 'iron', .7), s + BACK6, -16.5, 0, 'lamps', -9, 'steps_back', 'one step back; that is all'); [hit(tok(547 + j, (76, 81, 79)[j]), s + BACK6 + .12 + .3 * j, -26, -.4 + .2 * j, 'lamps', -9, what='behind her the lamps on their rack ring a little' if j == 0 else None) for j in range(3)]
def F8():
    """no word. A wet thumb on china, twice; and what it draws has a note"""
    e, h, z = Q('eyes_covered'), Q('helmet_in'), off('F8'); (o1, d1), (o2, d2) = THUMB8; s1, s2 = Q('stroke1') + o1, Q('stroke2') + o2; D.log.append((e, 'notes', 'eyes_covered', 'the shadow of the peak comes down, and the chord is covered from the top, voice by voice, until only the lowest is left', -17, False)); hit(K.leather(.5, 550, .4, .8), e - .1, -28, 0, 'nave', -14, 'eyes_covered')
    hit(K.leather(.55, 5521, .55, .8), h + .12, -25.5, .3, 'lamps', -13, 'helmet_in', 'her arms come up'); h += HELM8
    hit(K.slab(551, 260, .22, .2), h, -18.5, 0, 'lamps', -12, None, 'a hollow thing is held up to her: a helmet, still blank'); hit(K.dull(552, 210), h + .01, -19, 0, 'lamps', -12); hit(china(56, .9, 557, .2), h + .012, -25, .05, 'lamps', -10, None, 'and it rings a little: it is china'); hit(K.leather(.45, 553, .5, .8), s1 - .52, -26, -.2, 'lamps', -13, what='a glove')
    hit(stroke(d1, 554), s1, -14, 0, 'lamps', -14, 'stroke1', 'a wet thumb on china, slowly: down. It is what her finger did on the glass, only heavier'); hit(stroke(d2, 555, 68., 68.4, .45, -.45), s2, -13.5, 0, 'lamps', -14, 'stroke2', 'and across')
    n = N(z - s1 - .1); y = slit(n / SR, 556)[:n] * line(n, (0, 0), (s2 - s1 - .1, .30), (s2 - s1 + d2 - .1, 1.), (n / SR, 1.)); note(y, s1 + .1, -21, 0, 'nave', -10, None, 'and under the thumb the red note wakes, A flat: it is hers. It is what will come through the keeper\'s door', until=z); q = z - 8 / 24. - .03; n = N(z - q); u = np.arange(n) / SR
    note(fade(sum(g * np.sin(TAU * hz(m) * u) for m, g in ((80, 1.), (87, .8), (92, .25))), .004, .003), q, -23, 0, 'nave', -11, None, 'she has two white eyes, and they are on us: two thin straight tones over the red one', until=z)
def toy(T0, dur):
    """the dock, as small as it is on her table: its hum, three octaves up"""
    n = N(dur); t = T0 + np.arange(n) / SR; o = [];
    for s in (0, 1): o.append(sum(a * np.sin(TAU * h * hz(74) * t + h) * (1 + .5 * np.sin(TAU * (t / TURNS + (h % 3) / 3 + .1 * s))) for h, a in ((1, 1.), (2, .5), (3, .2))))
    return peak1(fade(np.c_[o[0], o[1]], .01, .01))
def B6():
    a, g, c, z = on('B6'), Q('domes_go'), Q('closed_in'), off('B6'); note(toy(a, c - a + .02), a, -24, -.12, 'lamps', -12, None, 'a small thing with three arms turns at the end of the table: the hum of the dock, tiny', until=c + .02)
    hit(K.leather(.66, 565, .45, .8), a + .42, -26.5, .32, 'lamps', -14, None, 'the long glove again: it lies down behind them, from the wrist to the fingertips'); hit(K.dull(566, 150), a + 1.06, -27, .1, 'lamps', -12)
    hit(heavy(c - g + .1, 560, 58), g, -14.5, 0, 'nave', -11, 'domes_go', 'steel coffins, pushed slowly over glass', sharp=False); low(rumble(c - g, 561, 36, 120, 4) * np.sin(np.pi * np.arange(N(c - g)) / N(c - g))[:, None], g, -18, 0, 'far', -13)
    for j in range(5): hit(K.slab(562 + j, 150 + 12 * j, .2, .3), c - .16 + .045 * j, -20, -.5 + .25 * j, 'nave', -11, 'closed_in' if j > 2 else None, 'they close round it. It is not heard any more' if j == 3 else None)
    hit(K.slab(568, 120, .3, .3), c, -14.5, 0, 'nave', -10, 'closed_in'); low(boom(569, 1.6, 44, .4), c, -16, 0, 'far', -11, 'closed_in')
def columns(k, before, each, rows=13):
    """rows of big slow things go by on both sides, each a little further off than the one before: shoved air with a flutter in it. The first one is beside us after `before` seconds. Stereo"""
    n = N(before + each * rows + .5); t = np.arange(n) / SR; o = []
    for q in (0, 1):
        x = rms1(filt(white(n, k + q), 34, 330, 2)) + .55 * rms1(filt(white(n, k + 2 + q), 330, 1300, 1)); f = hz(26) * (1.06 - .20 * smooth((t - before + .1) / .5)); x += .8 * sum(np.sin(TAU * np.cumsum(f * h) / SR + h + q) / h for h in (2, 3, 4, 6)); e = sum((1 / (1 + .42 * j)) / (1 + ((t - before - each * j) / (.032 + .010 * j)) ** 2) for j in range(rows)) + .55 / (1 + ((t - before) / .28) ** 2); o.append(x * e)
    return peak1(fade(np.c_[o[0], o[1]], .05, .25))
def Y6():
    """an army going to church: a bell; one claw, near; and then so many that they are only a drum"""
    a, l, p, s, z = on('Y6'), Q('lids_drop'), Q('domes_pass'), Q('slits'), off('Y6'); note(bell(38, 6), a + .10, -18, 0, 'far', -5, None, 'a bell'); note(bell(50, 6), p, -13.5, 0, 'far', -6, 'domes_pass', 'the bell; and they are upon us', sharp=True); note(bell(38, 6), p, -17, 0, 'far', -5, 'domes_pass'); note(bell(38, 5), p + 2.4, -18, 0, 'far', -5)
    for w in range(3):
        t0 = l + NEXT6 * w                                                                                                                                   # a row of them, and behind it the next, and the next, away under the belly
        for n in range(13):
            if t0 + ROW6 * n < z - .05: one = n + w == 0; hit(clamp(570 + n, 1.5 - .06 * n), t0 + ROW6 * n, -12.5 if one else -24.5 - .45 * n - 1.5 * w, .35 * (-1) ** n, 'nave' if one else 'far', -9, 'lids_drop' if one else None, 'claws let go, near, and as thick as a man' if one else 'and behind them all the others, row after row, away into the dark: it runs off like a drum' if n == 1 and w == 0 else 'and again' if n == 0 and w == 1 else None)
        d = 1.25; T = t0 + SINK6 - d; x = columns(571 + 9 * w, d, ROW6); low(x * line(len(x), (0, 1), (s - T, 1), (s - T + .12, .22), (s - T + 1., .22))[:, None] if w == 0 else x, T, -21.5 - 1.5 * w, 0, 'far', -12, what='they go by, on both sides of us, row after row: like railings' if w == 0 else None, sharp=False, until=z) if T < z - .3 else None
    T = s + OVER6; x = rib(590, 1.7); low(x * line(len(x), (0, 1), (.79, 1), (.92, .20), (1.7, .06)), T - .77, -16, 0, 'far', -13, what='one goes over us, open at the head', sharp=False); [note(ray(r, T - .14, .42, .004, .4), T - .14, -25, (-.4, 0., .4)[i], 'nave', -11, None, 'and in it stand rows of small white lamps' if i == 0 else None) for i, r in enumerate((5, 7, 8))]
    x = torn(1.5, .25, 592, 52.5, 1.4, .48, 10.); hit(x * line(len(x), (0, 1), (.74, 1), (.86, .22), (1.5, .10))[:, None], T - .48 * 1.5, -15, 0, 'tunnel', -12, None, 'and it is the only one of them that has a note: torn, and it falls', until=z, sharp=False)
    note(slit(z - s, 598), s, -16., -.35, 'nave', -9, 'slits', 'the black swords beside them have made no sound at all; now in each a red cross opens: A flat, the one note that is not theirs', sharp=True); note(slit(z - s - .12, 599), s + .12, -16.5, .35, 'nave', -9, 'slits', sharp=True)
def Y8():
    """the only round thing and the only warm one"""
    a, r, t, w, b, z = on('Y8'), Q('runs'), Q('turns_to_it'), Q('white_line'), Q('tug_bursts'), off('Y8'); h = b + NIL; n = N(b - r); u = np.arange(n) / SR; q = line(n, (0, -.45), (n / SR, .30)); g = line(n, (0, 0), (.16, 1.), (t - r - .1, .9), (t - r + .35, .40), (w - r - .12, .15), (n / SR, .12)); f = line(n, (0, 36), (.35, 55), (n / SR, 61))
    x = K.engine(n / SR, 1470, f, .45, .6); low(np.c_[x[:, 0] * np.sqrt(1 - q), x[:, 1] * np.sqrt(1 + q)] * g[:, None], r, -15.5, 0, 'tunnel', -12, 'runs', 'somebody is running for it, in a tug: a round warm motor, and a panel rattles', sharp=True, until=b); y = K.tank(57, n / SR, 1471) + .6 * K.tank(69, n / SR, 1472); note(np.c_[y[:, 0] * np.sqrt(1 - q), y[:, 1] * np.sqrt(1 + q)] * g[:, None], r, -20, 0, 'tunnel', -10, 'runs', 'and its one lamp: A', until=b)
    m = N(b - t); note(slit(b - t, 1473)[:m] * line(m, (0, .03), (.22, .06), (.44, .35), (w - t - .30, .45), (w - t - .05, 1.), (b - t, 1.)), t, -19, -.35, 'nave', -9, 'turns_to_it', 'behind it something turns, upright, without a sound. But a red note begins', until=b, sharp=False); hit(snick(1474, 700, .03, .8), t, -21, -.4, 'tunnel', -9, 'turns_to_it')
    hit(ruler(1475), w, -12, -.1, None, 0, 'white_line', 'a ruler, laid down')
    low(through_hull(1476, z - h + .1, 43., .62), h, -12., .05, 'tunnel', -16, 'tug_bursts', 'four frames of nothing; and then one blow, as it comes through iron', cap=-1.); x = filt(K.smash(1477, 6, .8), 190, 1500, 2)[:N(1.2)]; hit(np.tanh(2.2 * x / np.abs(x).max()) * line(N(1.2), (0, 1), (.09, .8), (.5, .32), (1.2, 0))[:, None], h, -14.5, 0, 'tunnel', -12, 'tug_bursts', 'a chest of iron, burst from inside'); hit(K.slab(1482, 210, .30, .5), h, -17, .05, 'tunnel', -12, 'tug_bursts')
    low(tearing(.9, 1478, 260, 90, 1100), h + .30, -23, .3, 'far', -9, what='it tears, already far off', sharp=False); hit(filt(bits(1.3, 1479, 12, 420, 1300, (1.2, 1.6), falls=False), None, 1500, 1), h + .35, -25, 0, 'far', -7, what='half a hull. A door')
    e = z + LAST8; n = N(e - h - .10); t_ = np.arange(n) / SR + NIL / 2 + .10; y = K.tank(69, n / SR, 1480) * (.16 + .84 * np.clip(np.cos(np.radians(SPIN8[0] * t_ - SPIN8[1])), 0, 1) ** 1.6)[:, None] * line(n, (0, 0), (.3, .7), (n / SR, 1.))[:, None]; note(y, h + .10, -17, .1, 'tunnel', -8, None, 'and the lamp. It is still lit, and it turns away; and round; and looks at us once more: A', until=h + .10 + n / SR); hit(snick(1481, 520, .02, .6), e, -24, .1, 'far', -6, what='it goes out')
def Y9():
    """nobody does anything. It is only shown how big the one is, and how small the other"""
    a, d, z = on('Y9'), Q('down_the_light'), off('Y9'); note(still((50, 57, 62, 69, 74), z - a + .3, .9, .5), a, -18.5, 0, 'far', -6, None, 'very far up, voices that do not breathe and do not tremble: the chord of the ship, as if it were a mass'); note(still((75,), z - a - 1.2, 1.4, .5), a + 1.4, -29, 0, 'far', -6, None, 'and in it, hardly there, the wrong one, E flat'); hit(filt(in_step(1489, 22, .006, .5, 1.6), None, 420, 1), d, -25, 0, 'far', -5, 'down_the_light', 'all of them go, at once'); j = 0
    while d + .26 * j < z - .25:
        m = (93, 90, 86, 81, 78, 74, 69, 66, 62, 57, 54)[min(j, 10)]
        for q in (-1, 1): note(K.star(m, 1.7, 1490 + 2 * j + (q > 0)), d + .26 * j + .012 * (q > 0), -24 + .25 * j, .32 * q, 'far', -4, 'down_the_light' if j == 0 else None, 'down the light go the coffins, in two rows, small, and smaller: like dust in a sunbeam. D, B, F sharp, D ..., down and down' if j == 0 and q < 0 else None, sharp=j == 0)
        j += 1
    low(drops(z - d + .05, .26, 1670), d, -13.5, 0, 'far', -11, None, 'and each pair lights its engines, one after the other: far off, and more, and more of them, and all of them sink. On the cut they stop dead', until=z, sharp=False)
# ------------------------------------------------------------------------------------------------ the old ship
def D8():
    a, s, o, z = on('D8'), Q('ship_seam'), Q('own_seam'), off('D8')
    for j, u in enumerate(STEPS8): hit(K.boot(590 + j, 'stone', .6), a + u, -24 - .3 * j, .1 * (-1) ** j, 'dead', -9, what='they walk along it, on a ledge' if j == 0 else None)
    note(filt(sung(old_scale(5), a + TOOTH6 - a + .3, 600, .25, .5), None, 1800, 1), a, -20, -.3, 'far', -7, None, 'the stone beside them, as long as the lamp is on it'); hit(stone(old_scale(5), 2.4, 601, .35), a + .02, -20, -.3, 'far', -7)
    hit(stone(old_scale(6), 3., 602, .5), a + TOOTH6, -18, .1, 'far', -7, what='and the next one'); note(filt(sung(old_scale(6), s - a - TOOTH6 + .1, 603, .3, .25), None, 1800, 1), a + TOOTH6, -21, .1, 'far', -7)
    note(sung(38, z - a, 607, .5, .4), a, -26, 0, 'far', -9, None, 'it hums, or the lamp makes it'); note(harp(57, 3.), s, -18.5, -.1, 'far', -7, 'ship_seam', 'the mend: laced, like their own. The stone stops, and it is the harp', sharp=True); hit(K.leather(.6, 608, .5, .6), s + .1, -26, 0, 'dead', -12, 'ship_seam'); note(sung(45, 1.6, 609, .3, .6), s, -23, 0, 'far', -8, 'ship_seam')
    note(harp(62, 3.2), o, -18.5, .1, 'far', -7, 'own_seam', 'and a hand to their own temple: D', sharp=True); hit(K.dull(610, 330), o + .02, -25, .15, 'lamps', -16, 'own_seam'); voice(breath(2.0, .5, 611, soft=.4, sigh=.4), o + .25, -25, .1, 'dead', -15); note(choir((50, 57, 64), z - o + .3, .6, .4), o, -23, 0, 'far', -7)
def D9():
    a, l, k, z = on('D9'), Q('lamp_in'), Q('looks_in'), off('D9'); [hit(filt(K.boot(620 + j, 'stone'), None, 500, 1), a + .10 + .5 * j, -28 + j, .2, 'lamps', -8, what='from inside: somebody is walking up to it' if j == 0 else None) for j in range(2)]
    note(harp(62, 3.6), l + .06, -19, .15, 'nave', -7, 'lamp_in', 'a lamp comes up into the slit: a harp note, in a room that has not heard one', sharp=True); note(sung(50, z - l, 622, .8, .4), l, -22, 0, 'nave', -8, 'lamp_in', 'and the room takes it up'); hit(K.dust(1.4, 623, 60), l + .35, -28, 0, 'nave', -9, what='dust')
    for j, m in enumerate((45, 50, 52, 57)): hit(stone(m, 1.5, 624 + j, .3), l + .35 + .28 * j, -26, (-.4, .4, -.2, .2)[j], 'nave', -8)
    voice(breath(2.2, .8, 628, soft=.2, sigh=.3), k - .12, -20, .1, 'nave', -10, 'looks_in', 'and a mask, breathing. They are not afraid', sharp=True); note(harp(69, 3.), k + .05, -23, .1, 'nave', -7, 'looks_in')
    if has('K6'):
        T = k + .80; e = Q('leans') + .55; d = e - T; g = line(N(d), (0, 0), (1.1, 1), (z - T, .95), (z - T + .4, .8), (d - .6, .72), (d, 0))[:, None]
        for m, v in ((74, -22.5), (62, -25.5)): note(K.tank(m, d, 1660 + m)[:, :1] * np.ones((1, 2)) * g, T, v, 0, 'nave', -9, None, 'the lamp in the old ship hums: D. And it is still there when we are with her again, under the white tones, and when they have gone out. She does not know of it. But then she hopes' if m == 74 else None)
# ------------------------------------------------------------------------------------------------ hers
def X1():
    a, b, z = on('X1'), Q('breath_held'), off('X1'); voice(breath(b - a - EYE1 - .06, .42, 640, soft=.5, sigh=.5, body=.5), a + EYE1 + .02, -20, 0, 'hull', -13, None, 'one breath, close to iron: in, and all the way out'); glass3(a + EYE1 + .16, .55, -23.5, oct_=-12, what='her three notes, low', dur=3., until=b + .6)
    D.log.append((b, 'breath', 'breath_held', 'and does not take another one', -40, False)); low(K.heart(641), b + .10, -23, 0, None, 0, 'breath_held'); low(K.heart(642), b + 1.35, -24, 0, None)
STRINGS = (57, 65, 64, 63)                                                                  # what her four lines are tuned to: A, F, E, and the smile. The bow goes down with them two octaves lower, and the D it is going to is the one that is cut off
def X2():
    a, z = on('X2'), off('X2'); 
    for j in range(4): T = Q(f'tag_{j + 1}') + .04; note(glass((69, 77, 76, 75)[j], 2.6 if j < 3 else 1.), T, -19 if j < 3 else -22, (.2, 0., -.1, .02)[j], 'nave', -8, f'tag_{j + 1}', ('through the sight, a blank tag over a head: A', 'F', 'E', 'and, after a while, one more')[j], sharp=True); hit(snick(650 + j, 1900, .015, .2), T, -25 if j < 3 else -27, (.2, 0., -.1, .02)[j], None, 0, f'tag_{j + 1}')
    hit(snick(655, 2600, .01, .1), a + .05, -27, 0, None); [hit(snick(656 + j, 2300, .008, .1), a + .4 + .8 * j + .05, -34, 0, None, what='it goes from one to the next' if j == 0 else None) for j in range(3)]
    note(pipe(77, .9, 9, 1.), Q('tag_3') + .62, -28, .2, 'far', -5, None, 'the young one looks up'); low(K.heart(660), Q('tag_4') - .62, -25, 0, None)
def bullet():
    """X3 to X7: one bow under everything, going down by the notes of her tune; and over it a string for every line she draws, which goes on"""
    ids = [i for i in ('X3', 'X4', 'X5', 'X6') if i in HAVE]
    if not ids: return
    S = {'X3': 'shot1', 'X4': 'through_flask', 'X5': 'through_rings', 'X6': 'at_porcelain'}; T = [Q(S[i]) for i in ids]; z = off('X7') if has('X7') else off(ids[-1]); w = dict(X3='the first of her lines: a string, plucked where time stands nearly still, so that its overtones get up one by one. A. It goes on', X4='the second: F', X5='the third: E', X6='the fourth: E flat, her smile. Four strings are a chord')
    for j, (i, t) in enumerate(zip(ids, T)): m = STRINGS[j]; x = cyan(m, z - t, 670 + j, 1.3); n = len(x); note(x * line(n, (0, 1.), (1.2, .85), (3., .55), (n / SR, .55))[:, None], t, -13.5, (-.3, .3, -.15, .15)[j], 'nave', -9, S[i], w[i], until=z, sharp=True); note(cyan(m - 12, z - t, 675 + j, 1.6) * line(n, (0, 1), (2.5, .5), (n / SR, .4))[:, None], t, -19, 0, 'nave', -10, until=z)
    a = T[0]; n = N(z - a); ks = [(0, 45)]
    for m, t in zip((41, 40, 39), T[1:]): ks += [(t - a - .12, ks[-1][1]), (t - a + .25, m)]
    note(bowstroke(line(n, *ks), z - a, 680, line(n, (0, .1), (.6, .7), (z - a - 4., .75), (z - a, 1.))), a, -15.5, 0, 'far', -8, None, 'under them one long stroke of one bow: A, F, E, E flat; it is on its way to D', until=z)
def slowed(k, f, d=2.6):
    """a splash, when there is time to look at it: a slow round swell, and drops that take a second to be drops"""
    n = N(d); t = np.arange(n) / SR; return peak1(np.sin(TAU * np.cumsum(f * (1 - .35 * np.clip(t / .8, 0, 1))) / SR) * np.clip(t / .12, 0, 1) * np.exp(-t / .55) + .5 * rms1(filt(white(n, k), 120, 700, 1)) * np.clip(t / .15, 0, 1) * np.exp(-t / .5))
def X3():
    s, z = Q('shot1'), off('X3'); hit(rifle(690), s, -9, 0, 'nave', -11, 'shot1', 'she fires; and then everything stands'); note(ringbell(93, 4., 691, .7), s + .06, -20, .2, 'nave', -7, None, 'the flash is a flower of glass'); note(ringbell(88, 4., 692, .5), s + .16, -22, -.3, 'nave', -7); note(ringbell(81, 4., 693, .6), s + .28, -22, .1, 'nave', -7); low(undertow(1.1, 694, 57., 28.), s + .03, -15, 0, 'nave', -12)
def X4():
    f, z = Q('through_flask'), off('X4'); hit(slowed(700, 150), f, -16, -.1, 'nave', -9, 'through_flask', 'a flask, and a globe of tea that opens'); hit(beads(z - f - .6, 701, 34, (57, 60, 65, 69, 72), 4.5, (1., 1.6)), f + .10, -17.5, 0, 'nave', -8, None, 'drops: tea, and not tea. Each has a note'); hit(china(65, 2.2, 702, .2), f, -19, -.2, 'nave', -7, 'through_flask')
def X5():
    r, t, z = Q('through_rings'), Q('through_throat'), off('X5'); up = (74, 76, 77, 79, 81, 82, 84, 86, 88, 89)
    for j, m in enumerate(up): T = r + (t - r) * RINGS5[j]; note(ringbell(m, 3.6, 710 + j, 1.4), T, -17 - .35 * j, float(np.interp(T - on('X5'), (.8, 1.46, 1.88, 2.12, 2.54, 3.1), (.9, .7, .4, .24, 0., -.2))), 'nave', -8, 'through_rings' if j == 0 else None, 'it goes through one drifting ring, and the next, and the next: the same bells as before' if j == 0 else None, until=z, sharp=True)
    hit(slowed(720, 120), t, -15.5, -.15, 'nave', -9, 'through_throat'); note(ringbell(75, 3., 721, 1.), t, -16, -.15, 'nave', -7, 'through_throat', 'and the stacked rings of the throat open: the wrong one', until=z, sharp=True); hit(spring(722, 12, 1.4)[:N(1.8)], t + .10, -20, -.2, 'nave', -8, until=z); hit(beads(z - t - .3, 723, 26, (52, 59, 64, 67), 4.5, (1., 1.6)), t + .12, -18.5, -.2, 'nave', -8)
def X6():
    p, s, z = Q('at_porcelain'), Q('smile_leaves'), off('X6'); n = N(s - p); note(glide(s - p, 730, (0, 87), (s - p, 92)) * (np.arange(n) / n)[:, None], p, -23, .1, 'nave', -8, 'at_porcelain', 'it touches the porcelain, and cracks run', sharp=True)
    for j in range(9): hit(snick(731 + j, 1900 + 130 * j, .012, .1), p + (s - p) * (j / 9.) ** .7, -24 + .5 * j, .1 * (-1) ** j, 'nave', -10, 'at_porcelain' if j < 2 else None)
    T = s; [hit(china(m, 2.6, 740 + j, .4), s + (0, .24, .52, .86, 1.24, 1.68, 2.16)[j], -15 - .8 * j, (0., .14, -.16, .28, .38, .20, .48)[j], 'nave', -7, 'smile_leaves' if j == 0 else None, 'his face comes away in seven pieces, and they are the seven notes of his tune' if j == 0 else None, until=z + .02) for j, m in enumerate(KIND)]
    hit(slowed(748, 110), s + .15, -18, 0, 'nave', -9)
def aimed(d, close, climb=0.):
    """two tones a quarter tone either side of D, which come together in `close` seconds. climb: they come from so many semitones below"""
    n = N(d); t = np.arange(n) / SR; q = np.clip(t / close, 0, 1); c = 55 * (1 - q * q * (3 - 2 * q)); up = -climb * (1 - q) ** 1.3 / 12; return np.stack([np.sin(TAU * np.cumsum(hz(86) * 2 ** (s * c / 1200 + up)) / SR) + .12 * np.sin(2 * TAU * np.cumsum(hz(86) * 2 ** (s * c / 1200 + up)) / SR) for s in (-1, 1)], 1) @ np.array([[.8, .45], [.45, .8]]) * (np.clip(t / (.5 if not climb else .16), 0, 1) ** 1.5)[:, None]
def X7():
    a, g, h, y, z = on('X7'), Q('glad'), Q('hand_out'), Q('cyan_climbs') + CLIMB7, off('X7'); voice(fade(breath(1.5, .85, 756, soft=.1, body=.6, ticks=.3)[:N(.66)], .02, .07), a + HERE7, -16.5, -.25, 'hull', -14, None, 'she takes a breath: the first one since she held it. She is here, just behind us')
    for m, t, e in ((69, g, g + .42), (77, g + .46, g + .88), (76, g + .92, z)): note(pipe(m, e - t - .02, 750, .7), t, -15.5, .15, 'nave', -9, 'glad' if m == 69 else None, 'the young one is so glad: her three notes, on the whistle' if m == 69 else None, until=z, sharp=m == 69)
    hit(K.cloth(.6, 753, 400, 2600), h - .1, -27, .2, 'nave', -11, 'hand_out'); hit(filt(slide_(BARREL7[1] - BARREL7[0], 757, 260, 1300), None, 2800, 1), h + BARREL7[0], -22, .45, 'lamps', -14, None, 'steel comes in from our side, slowly, close by. She does not look at it', until=z); hit(snick(758, 520, .03, .7), h + BARREL7[1] - .02, -21, .4, 'lamps', -14, until=z); note(pipe(69, z - h, 754, .3), h, -20, .15, 'nave', -8, 'hand_out', 'a hand; the last note is held, and the fourth would come now'); note(aimed(z - y, z - y - 2.5 / 24, 7.), y, -20.5, .1, 'nave', -10, 'cyan_climbs', 'something climbs over the young face, thin as a thread: two high tones that go up, and close on one. It is D. The whistle does not notice', until=z, sharp=True); D.log.append((z, 'notes', None, 'CUT, two frames after it has got there: nothing. The fifth string is not heard', -90, False))
def X8():
    a, r, m, z = on('X8'), Q('runs_on'), Q('makes_way'), off('X8'); low(boom(760, 1.8, 41, .5), r, -14, 0, 'nave', -11, 'runs_on', 'time runs again'); hit(K.crackle(.35, 761, line(N(.35), (0, 300), (.35, 10)), 0, .6), r, -24, 0, 'nave', -11, 'runs_on')
    e = (Q('smile_ends') if has('F9') else z) - r
    for j, s in enumerate(STRINGS): x = cyan(s, e, 762 + j, .8); n = len(x); note(x * line(n, (0, 0), (.6, .9), (z - r, 1.), (e - .05, .55), (e, 0))[:, None], r, -21, (-.4, .4, -.2, .2)[j], 'nave', -8, None, 'the chord of her four strings: it is hers now' if j == 0 else None)
    t = r + GO_X8 + STEP_X8 * WALK['land']; j = 0
    while t < z - .02: step(t, 766 + j, -15.5 + .3 * j, .05 * (-1) ** j, 'nave', what='heel, heel: she walks through the middle' if j == 0 else None, go=WALK['off'] * STEP_X8 * (t + WALK['off'] * STEP_X8 < z - .10)); t += STEP_X8; j += 1
    for j, u in enumerate(LAMP_X8): creak(a + u - .08, 775 + j, -26, .5 * (-1) ** j, 'nave', 'one lamp swings' if j == 0 else None)
    hit(beads(m - a, 780, 16, (69, 72, 76, 77), 1.6), a + .4, -26, 0, 'nave', -8, None, 'hundreds of drops'); hit(beads(.55, 781, 30, (69, 72, 76, 77, 81), 1.2, (1., 1.6)), m, -17, 0, 'nave', -8, 'makes_way', 'she lifts a finger, and the curtain of drops opens before her')
    for j, u in enumerate(ROWS_X8):
        for q in (-1, 1): hit(beads(.42, 1640 + 2 * j + (q > 0), 11, ((69, 76, 81), (72, 77, 84), (69, 77, 81), (64, 72, 76))[j], 1., (1., 1.7)), m + u - .10, -23 - .4 * j, q * (.30 + .12 * j), 'nave', -8, None, 'and row after row steps aside, left and right, at her pace' if j == 0 and q < 0 else None, until=z)
    up = glide(1.3, 782, (0, 69), (.85, 81), (1.3, 81)) * line(N(1.3), (0, 0), (.3, 1), (.85, .8), (1.3, 0))[:, None]; note(up, m, -21, 0, 'nave', -8, 'makes_way'); glass3(m + .85, .40, -18.5, what='A, F, E', dur=3.2); u = m + SHUT_X8
    if u < z - .5: dn = glide(1.25, 783, (0, 81), (.9, 69), (1.25, 69)) * line(N(1.25), (0, 0), (.3, 1), (.9, .8), (1.25, 0))[:, None]; note(dn, u, -24, 0, 'nave', -8, what='and it shuts behind her, without touching her', until=z); [hit(beads(.6, 784 + q, 18, (57, 60, 64, 65, 69), 1.4, (1.4, 1.)), u + (.15, .62)[q], -21.5, (-.15, .15)[q], 'nave', -8, until=z) for q in (0, 1)]
def F9():
    a, s, e, t, w, z = on('F9'), Q('smile_nobody'), Q('smile_ends'), Q('takes_half'), Q('wears_half'), off('F9'); step(a + .12, 790, -17, 0, 'nave', what='she stops', go=0); smile(s, e - s, -16.5, 13, 'smile_nobody', 'the smile. For whom?'); damp(e, 791, -20, 'smile_ends', 'nobody. It goes, and the four strings with it')
    note(glass(69, 2.), e + .55, -26, 0, 'far', -5, None, 'A'); hit(china(KIND[6], 2.2, 792, .6), t, -17, .1, 'nave', -8, 'takes_half', 'a piece of porcelain, taken out of the air: the last note of his tune'); 
    for j, m in enumerate((KIND[0], KIND[1], KIND[2], KIND[3])): hit(china(m + .5, 1.8, 793 + j), w + .42 * j, -17.5 - .5 * j, .1, 'nave', -7, 'wears_half' if j == 0 else None, 'and she holds it to her own face: his tune, a quarter tone out. It fits badly' if j == 0 else None)
    note(held(WRONG, z - w - .02, 15), w, -20.5, 0, 'nave', -9, 'wears_half', 'over her E flat', sharp=True); note(choir((39, 46), z - w + .3, .5, .3), w, -23, 0, 'far', -8)
def F11():
    """what the smile finds. It goes on, and her chord goes on; and now the fifth string is there, the one that was cut off"""
    a, f, z = on('F11'), Q('finds_her'), off('F11'); note(cyan(62, z - f + .3, 1450, .9), f, -17.5, .12, 'nave', -7, 'finds_her', 'the fifth string: D. It was cut off, five shots ago; it has been standing here all the time', sharp=True); note(cyan(50, z - f + .3, 1451, 1.3), f, -22, .1, 'nave', -8, 'finds_her')
    for j, (m, u) in enumerate(((69, .55), (77, .85), (76, 1.15))): hit(bead(1452 + j, hz(m), 1.6, .25), f + u, -25, .15, 'nave', -5, None, 'three drops: A, F, E. That is how she stands' if j == 0 else None)
# ------------------------------------------------------------------------------------------------ the raid: nobody plays anything
def lamp_out(T, k, top=-26, pan=0., room='hull'): hit(peak1(filt(white(N(.22), k), 300, 1700, 1) * np.exp(-tt(.22) / .05)), T, top, pan, room, -12)
def R3():
    a, o, l, c, z = on('R3'), Q('lock_opens'), Q('lifts_lamp'), Q('cut_down'), off('R3'); hit(door(800, DOOR3, 1.), o, -14.5, 0, 'hull', -8, 'lock_opens', 'the lock: a door parts'); note(ray(4, o + .15, z - o - .15, .12, 1.), o + .15, -30, 0, 'hull', -12, None, 'seven lamps, and their one tone, hardly there')
    talk('tall', a + .05, o + .35, 801, -25, -.5, 'hull', -8, what='somebody who works here, humming'); hit(K.cloth(.35, 802, 400, 2600, 2), l - .05, -26, -.5, 'hull', -10, 'lifts_lamp'); creak(l + .08, 803, -22, -.5, 'hull', 'a lamp is lifted, to be polite', 'lifts_lamp'); voice(helmet(sharp_breath(804, .32, 760)), l + .30, -22, -.5, 'hull', -9, None, 'the breath one takes before one says it')
    hit(ruler(805), c, -11, 0, None, 0, 'cut_down', 'a ruler, laid down: one dry tick'); b = c + FALL3; hit(K.clink(806, 900, .3, .3), b, -15, -.2, 'hull', -8, None, 'the lamp falls; it still falls here'); hit(breaking(807, 9, .5), b + .01, -17, -.2, 'hull', -9, None, 'and breaks'); lamp_out(b + .05, 808, -24, -.2); hit(K.dull(809, 80), c + BODY3, -18, -.3, 'hull', -10)
    t = c + GO3; j = 0
    while t < z - .02: hit(in_step(810 + j, 7), t, -14.5 + .4 * j, 0, 'hull', -8, what='and they come on, in step' if j == 0 else None); t += STEP3; j += 1
def count():
    """when a light at the foot of the charges goes out, as the pictures count (r11.py, r4.py): two in R11, eight in R4 from `ring_a` on, one in R12: a third of a second each. That is eleven. The twelfth goes at `tick_gone`, and one does not hear it"""
    o = [(k, Q('first_tick') + k / 3.) for k in range(2)] if has('R11') else []; o += [(2 + k, Q('ring_a') + (k + 1) / 3.) for k in range(8)] if has('R4') else []; return o + ([(10, Q('last_tick'))] if has('R12') else [])
def R11():
    """half a second in which one hears what turns on what. Then a glove"""
    a, c, w, k, l, f, z = on('R11'), Q('charge_set'), Q('claws'), Q('key'), Q('ticks_lit'), Q('first_tick'), off('R11'); low(K.groan(z - a, 820, 92, 60), a, -27, 0, 'nave', -9, what='the great bearing, from very near: everything here turns on it. A joint goes by, and another', sharp=False)
    hit(K.leather(.55, 1500, .5, .7), c - .72, -24, .1, 'lamps', -13, what='a glove, and something heavy in it'); hit(K.slab(1501, 240, .2, .5), c, -15.5, .05, 'lamps', -12, 'charge_set', 'it is set over the seam: bone on iron'); hit(K.dull(1502, 120), c + .005, -17, 0, 'lamps', -12, 'charge_set')
    for j in range(3): hit(clack(1503 + j, 1.), w + (0, .011, .027)[j], -13.5, (-.25, .3, 0.)[j], 'nave', -11, 'claws', 'three claws bite' if j == 0 else None)
    hit(K.crackle(.16, 1506, line(N(.16), (0, 420), (.16, 30)), 0., .5), w + .01, -24, 0, 'lamps', -12, 'claws'); hit(K.ratchet(.24, 92, 4), k - .10, -16.5, .05, 'lamps', -12, 'key', 'a quarter turn of the hand: as they did it with their lamps, in B4'); hit(switch(1507), l, -18, .05, 'lamps', -12, 'ticks_lit', 'and twelve small lights run round its foot, and stand');
    for j in range(1, 12): hit(snick(1540 + j, 2300 + 45 * j, .006, .1), l + j * .0142, -27 + .25 * j, .05 + .22 * np.sin(j * np.pi / 6), 'lamps', -14, 'ticks_lit' if j == 1 else None)
    note(ray(4, l, z - l, .003, .1), l, -28, .05, 'lamps', -12, 'ticks_lit', sharp=True)
    hit(K.leather(.4, 1508, .3, .7), k + .28, -28, .1, 'lamps', -13)
    for q, T in count():
        if T < z - .02: hit(tick(), T, -14.5, .05, 'lamps', -17, 'first_tick' if q == 0 else None, 'the first of them goes out: one dry tick. It counts' if q == 0 else 'the second' if q == 1 else None)
def cloth_all(k, d):
    """several heavy coats, at once. Stereo"""
    y = [K.cloth(d, k + j, 180, 1500, 2) for j in range(4)]; n = min(map(len, y)); return peak1(np.c_[y[0][:n] + .6 * y[1][:n] + .4 * y[2][:n], y[3][:n] + .6 * y[2][:n] + .4 * y[1][:n]])
def R4():
    """all round it, in step. The beat of the count does not stop: boots, and then all of them together"""
    a, p, q, h, s, z = on('R4'), Q('ring_a'), Q('ring_b'), Q('halo'), Q('step_back'), off('R4'); low(K.groan(z - a, 819, 88, 56), a, -23, 0, 'nave', -9, what='the same, in the whole width of it', sharp=False)
    for j, T in enumerate((p, q)):
        hit(in_step(1510 + j, 6, .004, .6, .7), T - .15, -20, 0, 'nave', -8, what='they kneel, all together' if j == 0 else None)
        for i in range(6): hit(clack(821 + 6 * j + i, 1.), T + .0035 * i, -14, .85 * np.sin(TAU * (i + .5 * j) / 6), 'nave', -9, ('ring_a', 'ring_b')[j], ('six charges take hold of the iron, at once', 'one place further, and six more')[j] if i == 0 else None)
        for i, r in enumerate(((8, 1), (3, 9))[j]): note(ray(r, T, z - T, .003, .2), T, -28 + j, (-.6, .6)[i], 'nave', -11, ('ring_a', 'ring_b')[j], sharp=True)
    note(ray(2, h, z - h, .003, .3), h, -24, -.3, 'nave', -10, 'halo', 'the ring of them is shut: one more straight tone', sharp=True); note(ray(4, h, z - h, .003, .3), h, -25, .3, 'nave', -10, 'halo', sharp=True); hit(switch(1512), h, -19, 0, 'nave', -9, 'halo')
    hit(cloth_all(1514, .3), p - .30, -23, 0, 'nave', -9, what='six coats'); hit(in_step(1522, 6, .006, .6, .8), p + .38, -21, 0, 'nave', -8, what='one place further'); hit(in_step(1523, 6, .006, .6, .8), p + .60, -23, 0, 'nave', -8)
    hit(cloth_all(1632, .26), p + .06, -24, 0, 'nave', -9); hit(cloth_all(1515, .28), q + .15, -21, 0, 'nave', -9, None, 'they stand up'); hit(cloth_all(1633, .24), s - .02, -21, 0, 'nave', -9, 'step_back', 'they turn'); hit(in_step(1513, 6, .004, .6, 1.1), s + .23, -14.5, 0, 'nave', -8, 'step_back', 'on the heel, all six')
    for i, u in enumerate((.50, .76)): hit(in_step(1524 + i, 6), s + u, -18.5 - 2.5 * i, 0, 'nave', -7, what='and go' if i == 0 else None)
    for k, T in count():
        if a - .01 < T < z - .01: hit(tick(12), T, -12.5, 0, 'nave', -15, what='all twelve count, together, all round; it is the same tick' if k == 2 else None)
def R12():
    """near again. One. And"""
    a, l, g, z = on('R12'), Q('last_tick'), Q('tick_gone'), off('R12')
    for q, T in count():
        if T > a: hit(tick(), T, -13.5, .05, 'lamps', -17, 'last_tick', 'one more; and the light that is left stays longer than it should')
    D.log.append((g, 'hits', 'tick_gone', 'the twelfth is not heard. It is dark; a joint goes by; and another', -40, False))
def Y7():
    """half a second of the place as we know it. Then the four frames in which one sees it and does not hear it"""
    a, b, z = on('Y7'), Q('blast'), off('Y7'); h = b + NIL; hit(tok(1520, 81, .8), a + .14, -30, -.3, 'far', -6, None, 'a lamp, somewhere in it; somebody is hanging it up'); note(K.tank(62, b - a, 1521), a, -31, 0, 'far', -9, None, 'its windows, warm', until=b)
    low(through_hull(840, 3., 31., 1.1) * line(N(3.), (0, 1), (.42, 1.), (.85, .30), (1.3, .05), (3., .02))[:, None], h, -6.5, .10, 'nave', -16, 'blast', 'four frames of nothing; then one blow, so low that one has it in the soles of one\'s feet: it does not come through the air, there is none', cap=-.8, until=z - .02); hit(filt(K.smash(841, 8, 1.6), None, 700, 2)[:N(1.3)] * line(N(1.3), (0, 1), (.5, .6), (1.3, .0))[:, None], h, -15.5, .4, 'nave', -12, 'blast', until=z)
    low(tearing(1.15, 842, 170, 48, 1100), h + .42, -18.5, .15, 'far', -7, what='and a long way off iron tears', sharp=False, until=z)
def R13():
    """the same from inside, and from behind those who did it"""
    a, f, t, z = on('R13'), Q('fire_comes'), Q('seven_turn'), off('R13'); g_ = f + 2 / 24.; hit(pressure(1530), g_, -7., 0, 'lamps', -11, 'fire_comes', 'twelve points of the ring become stars, a crack each; two frames later a door is slammed in one\'s chest', cap=-.8)
    for j in range(12): hit(clack(1531 + j, .8), f - .001 + .0035 * j, -17.5, .9 * np.sin(TAU * (j / 12 + .5)), None, 0, 'fire_comes' if j < 3 else None)
    low(boom(1543, 1.2, 37, .8), g_, -11.5, 0, 'nave', -12, 'fire_comes'); x = round_ring(z - f + .2, 1544, gone=.55); g = line(len(x), (0, 0), (.07, .25), (.16, 1.), (.62, 1.), (1.05, 0))[:, None]; hit(x * (1 - g) + 1.5 * filt(x, None, 420, 2) * g, f + .12, -13, 0, 'lamps', -13, what='and the fire goes round the ring, twelve tongues of it, until it is shut, and round again: dull, because one\'s ears are shut', until=z); hit(K.cloth(.5, 1545, 250, 2200, 3), g_ + .10, -20, 0, 'lamps', -12, what='seven coats')
    hit(bits(1.6, 1546, 44, 560, 2900, (1.2, 2.0)), f + .52, -19, 0, 'lamps', -11, what='then the patter of small things; they still fall here'); note(ears(z - f - .15, 1547), f + .12, -26.5, 0, None, 0, None, 'and in it two thin tones that nobody is playing'); D.log.append((f + .75, 'hits', None, 'seven steps that do not come. They stand', -90, False))
    hit(cloth_all(1548, .34), t, -18, 0, 'lamps', -12, 'seven_turn', 'all seven turn round, at once'); hit(heads(1549), t + .32 - HEADS, -12.5, 0, 'lamps', -11, 'seven_turn', 'one click'); [note(ray(r, t + .16, z - t - .16, .07, .5), t + .16, -21.5, p, 'lamps', -11, 'seven_turn', 'and seven lamps look at us' if r == 0 else None, sharp=True) for r, p in ((0, 0.), (2, -.5), (4, .5))]
def Y10():
    """it runs down. One had stopped hearing it; now one hears it stop"""
    a, s, z = on('Y10'), Q('stopped'), off('Y10'); n = N(s - a + .03); r = a + BREAK10; hit(grind(s - a + .03, 1550, line(n, (0, 1.), (s - a, 0), (s - a + .03, 0))), a, -12, 0, 'nave', -11, what='ring grinds on ring, slower, and slower, until one can count the jerks')
    low(tearing(.62, 1551, 260, 120, 1500), r - .56, -18, .3, 'nave', -10, what='an arm shudders', sharp=False)
    for j, (u, g, f) in enumerate(((0., -10.5, 44.), (.30, -15, 58.), (.54, -18, 66.))): low(through_hull(1552 + j, 1.6 - .4 * j, f, .5 - .12 * j), r + u, g, .20 - .26 * j, 'nave', -13, what='and breaks at its root; and further out, and further' if j == 0 else None, until=s + .02)
    for j in range(14): u = .35 + (s - a - .40) * (j / 13) ** .87; hit(filt(switch(1556 + j, False), None, 1500, 1), a + u, -24.5 - .2 * j, .06 * j * (-1) ** j, 'far', -7, what='its windows go out, from the middle to the ends' if j == 0 else None)
    c, g = PIECE10; m = N(g - c + .5); w = (np.arange(m) / SR - (g - c)) / .20; x = np.c_[[rms1(filt(white(m, 1575 + q), 40, 260, 2)) + .5 * rms1(filt(white(m, 1577 + q), 260, 1100, 1)) for q in (0, 1)]].T / (1 + w ** 2)[:, None] ** .8; low(x, a + c, -9.5, .3, 'nave', -14, what='and a piece of it comes at us, as big as a house; one hears it come; and when it is there one hears nothing', sharp=False, until=s + .02)
    D.log.append((s, 'creature', 'stopped', 'NOTHING. It stands. The hum is gone, and now one hears that it was there', -90, False)); d = z - s - REST10 - .01
    note((K.tank(74, d, 1583) + .5 * K.tank(62, d, 1584)) * (1 + .10 * np.sin(TAU * 1.7 * np.arange(N(d)) / SR))[:, None] * line(N(d), (0, 0), (.6, 1), (d - .05, 1.), (d, 0))[:, None], s + REST10, -45.5, -.6, 'far', -6, None, 'then, very low, what is really there: one lamp, still lit, that floats away: D')
    for j, u in enumerate(COOL10):
        if s + u < (z - LAST10 if has('R5') else z - .05): hit(modes(np.array([1460, 2310, 3370]) * (1., .93, 1.05, .88)[j], (.030, .020, .012), (1, .6, .3), .08, 1585 + j, .0004), s + u, -41.5 - 1. * j, .35, 'far', -7, None, 'and iron that cools: a tick, a tick, and further and further apart' if j == 0 else None)
    if has('R5'):
        b = Q('jolt'); g = z - LAST10; d = b - g; low(tearing(d + .02, 1590, 56, 124, 1000) * line(N(d + .02), (0, 0), (.12, .015), (.5, .07), (z - g - .004, .30), (z - g + .004, .72), (d - .005, 1.), (d + .02, 0)), g, -18.5, 0, 'nave', -11, None, 'and then the last groan of it. It begins very low, out there in the dark; it goes under the cut, and is much nearer; and it ends in the lamps', sharp=False, until=b + .004)
TUNE5 = (76, 77, 79, 81, 83, 84, 86, 88, 89, 91, 93, 95)                                    # the first film took its lamps from their hooks with the first six of these
def R5():
    a, j_, w, z = on('R5'), Q('jolt'), Q('weight_gone'), off('R5')
    [creak(a + u, 850 + j, -33, -.4 + .3 * j, 'lamps', 'the lamps hang. One can hear them hang' if j == 0 else None) for j, u in enumerate((.004, .12, .45)) if a + u < j_ - .06 and not has('Y10')]
    low(boom(853, 1.6, 40, .8), j_, -12, -.2, 'lamps', -11, 'jolt', 'a jolt'); hit(K.slab(854, 95, .4, .4), j_, -14, 0, 'lamps', -10, 'jolt')
    for k in range(12): hit(tok(860 + k, TUNE5[k % 6], .2), j_ + .02 + .012 * (k % 4) + .030 * (k // 4), -17 - .3 * k, HOOK5[k], 'lamps', -9, 'jolt' if k < 3 else None, 'all the lamps are thrown out on their hooks, and do not come back' if k == 0 else None)
    creak(j_ + .20, 873, -17, .3, 'lamps', 'the big hook'); creak(j_ + .62, 874, -23, .3, 'lamps')
    for k, (m, u) in enumerate(zip(TUNE5, RISE5)): hit(K.clink(875 + k, 1300 + 50 * k, .3, .5), w + u, -24 - .3 * k, HOOK5[k], 'lamps', -9, 'weight_gone' if k == 0 else None); note(K.lamp_chime(m, 2.6, k), w + u + .004, -16.5 - .55 * k, HOOK5[k], 'lamps', -7, 'weight_gone' if k == 0 else None, 'one after another, and faster and faster, all twelve rise off their hooks: the tune with which they were taken once, and it goes up and up' if k == 0 else None, sharp=True)
    hit(K.cloth(.9, 885, 300, 2200), w + .3, -28, .5, 'lamps', -12, what='her feet have left the floor'); hit(tok(886, 88), C.T('R5', KNOCK5), -22, -.1, 'lamps', -7, what='two of them touch')
def R6():
    a, z, hp = on('R6'), off('R6'), Q('hands_part'); L = [Q(f'line{k}') for k in range(1, 5)]; P = (-.35, .35, .55, -.05); t = C.T('R6', STAIR[0]); j = 0
    while t < z - .01: hit(in_step(900 + j % 5, 16, .004, .7), t, -15.5, 0, 'room', -12, what='boots on a stair, all on the same foot. They do not stop and they do not hurry' if j == 0 else None); t += STAIR[1]; j += 1
    for k, (who, f, T0) in enumerate((('small', 900, a + .05), ('brim', 780, a + .2), ('slim', 1050, a + .1), ('broad', 620, a + .3))):                                                # somebody breathing for every line; and each is the end of one of them
        t = T0; q = 0
        while t < L[k] - .06: voice(breath(.92 + .07 * k, .8, 910 + 10 * k + q, body=.4, tight=.6, shake=.5, ticks=0., voice=.35 * (k % 2)) if k != 2 else np.r_[sharp_breath(940 + q, .36, f), .7 * sigh(950 + q, .5)], t, -23.5, P[k], 'room', -14, None, 'people who float, and have nothing to push against: frightened breath' if k + q == 0 else None, until=L[k]); t += .98 + .07 * k; q += 1
    for k in range(4): hit(ruler(960 + k), L[k], -10.5, P[k] * .6, None, 0, f'line{k + 1}', ('a line. One breath less', 'a line', 'a line', 'a line; nobody is breathing now')[k]); lamp_out(L[k] + .04, 965 + k, -27, P[k], 'room')
    hit(K.leather(.4, 970, .3, .7), hp - .03, -18, -.05, 'room', -14, 'hands_part', 'a big glove opens'); hit(bead(971, 520, 1.2, .9), hp + 1.15, -18, .2, 'room', -4, None, 'one drop, of nothing'); [hit(tok(972 + j, (74 + 5, 77)[j]), a + (2.1, 6.9)[j], -27, (.4, -.4)[j], 'room', -8) for j in range(2)]
def thud(k): return filt(K.slab(k, 88, .5, .1), None, 420, 2)
def R7():
    a, z = on('R7'), off('R7')
    for k in range(1, 5):
        T = Q(f'window{k}'); q = .18; note(filt(ray(4, T, .74, .003, 1.2), None, 700 + 150 * k, 1), T, -26 + k, q, 'room', -9, f'window{k}', 'in the next arm, a long way through iron: a window goes white' if k == 1 else 'the one above it', sharp=True); hit(filt(switch(980 + k), None, 1200, 1), T, -20 + k, q, 'room', -9, f'window{k}'); hit(filt(switch(1000 + k, False), None, 1000, 1), T + .74, -25 + k, q, 'room', -9)
        for j, u in enumerate(HIT7): hit(filt(ruler(984 + 2 * k + j), None, 1000, 1), T + u, -16 + k - 1.5 * j, q, 'room', -9, what='two dry ticks' if j + k == 1 else None); hit(thud(992 + 2 * k + j), T + u + .16, -20 + k - 2 * j, q, 'room', -9)
    for j, u in enumerate((.35, 1.7, 2.8, 4.0, 5.3)): hit(tok(995 + j, (81, 77, 84, 79, 76)[j]), a + u, -24, (-.8, -.6, -.8, -.5, -.75)[j], 'lamps', -8, what='her lamps drift, and touch' if j == 0 else None)
    T = Q('window4'); note(ray(4, T + .6, z - T - .6, .5, 1.), T + .6, -29, .75, 'lamps', -12, None, 'and one white tone, beside her door'); [hit(filt(clack(1000 + j), None, 1500, 1), z - .76 + .38 * j, -21 + j, .75, 'room', -9, what='boots' if j == 0 else None) for j in range(2)]
def R8():
    a, c, x, z = on('R8'), Q('comes_in'), Q('cross_seen'), off('R8'); hit(stroke(.40, 1520), a + .07, -25, 0, 'far', -11, None, 'he stands in the door, black, with a red cross on him; and quite small, from far off, the thumb: down'); hit(stroke(.40, 1521, 68., 68.4, .3, -.3), a + .55, -24.5, 0, 'far', -11, None, 'and across'); t0, t1, n = c + PACE8[0], x + PACE8[1], PACE8[2]; g = (t1 - t0) / n; note(ray(4, t0, z - t0, .25, 1.2) * line(N(z - t0), (0, .5), (x - t0, 1.), (z - t0, 1.)), t0, -28, .1, 'lamps', -12, None, 'his lamp: the straight tone, in her room, hardly there')
    for j in range(n):
        t = t0 + g * (j + .72); q = .10 - .02 * j; cu = 'comes_in' if 0 <= t - c < .7 else None; hit(K.boot(1010 + j, 'iron'), t, -14.5, q, 'lamps', -9, cu, 'step, click, step, click' if j == 0 else 'a magnet takes hold, and the other lets go' if cu else None, sharp=False); hit(clack(1015 + j), t + .012, -14, q, 'lamps', -10, cu); hit(filt(clack(1020 + j, .3), 500, None, 1), t + .38 * g, -20, q, 'lamps', -10)
    for k, (u, q) in enumerate(KNOCK8): hit(tok(1030 + k, (81, 76, 83, 79, 77, 74)[k], .3), C.T('R8', u), -18, q, 'lamps', -8, what='her lamps knock against him' if k == 0 else None)
    lamp_out(C.T('R8', DEAD8) + .02, 1026, -22, .2, 'lamps'); hit(clack(1027), x, -13, 0, 'lamps', -11, 'cross_seen', 'he stops. A blank face, and a red cross on it'); note(slit(z - x, 1028), x + .02, -26, 0, 'lamps', -12, 'cross_seen')
def R9():
    """where is it? She says nothing. But her light has looked"""
    a, s, l, c, t, z = on('R9'), Q('sign_shown'), Q('she_looks'), Q('cross_turns'), Q('she_turns'), off('R9'); w = min(C.T('R9', LOW9), z - .3); o, k0, k1 = OPEN9; note(ray(4, a, z - a, .01, 1.), a, -31, -.45, 'lamps', -12, None, 'his lamp'); hit(K.cloth(.55, 1029, 250, 2000), s - .72, -28, -.5, 'lamps', -13); hit(snick(1030, 1500, .015, .3), s - .03, -17, -.45, 'lamps', -13, 'sign_shown', 'he holds a small plate before it'); hit(switch(1031), s, -17, -.4, 'lamps', -13, 'sign_shown')
    y = ray(0, s, w - s, .003, .0); m = len(y); note(y * line(m, (0, 1), (l - s, 1), (l - s + o, .45), (l - s + k0, .45), (l - s + k1 + .3, 1), (m / SR, 1)), s, -24, 0, 'lamps', -12, 'sign_shown', 'and the sign stands on the wall: A, the blink of the lost box, and it does not blink: a white hum', sharp=True)
    hit(slats(1520, 5), l, -19.5, .55, 'lamps', -12, 'she_looks', 'a small click: one slat of her shutter. She does not mean to'); y = K.keeper_tone(OURS, k0); note(y[:N(k1 + .06)] * line(N(k1 + .06), (0, 1), (k0, 1), (k1, .12), (k1 + .06, 0)), l + .02, -18.5, .40, 'lamps', -10, 'she_looks', 'and her voice, once, one warm D, too short: her light lies on the empty hook. She has given it away', sharp=True)
    hit(hook(1032, 3.4, .5), l + o, -20, .35, 'lamps', -7, 'she_looks', 'and the iron hums, as in the first picture')
    for j in range(4): hit(slats(1521 + j, 5 + j, 9), l + k0 + j / 24., -29 + 1.6 * j, .5, 'lamps', -13, what='it closes, ray after ray; too late' if j == 0 else None)
    hit(K.leather(.95, 1523, .45, .6), c - .05, -23, -.55, 'lamps', -13, 'cross_turns', 'a stiff collar, slowly: his face goes from her to the hook. He has seen where she looked'); note(slit(w - c + .1, 1524), c, -23.5, -.5, 'lamps', -11, 'cross_turns', 'A flat', until=w + .1)
    creak(t - .05, 1033, -23, .5, 'lamps', 'she turns her face to him. It is shut', 'she_turns'); hit(K.cloth(.5, 1034, 300, 2200), t - .1, -26, .5, 'lamps', -13, 'she_turns')
    hit(snick(1525, 1150, .016, .35), w, -14, -.45, 'lamps', -14, None, 'a dry click: he lets the plate down, he has his answer; and the white hum stops'); hit(switch(1526, False), w, -16, -.4, 'lamps', -14); hit(K.cloth(.5, 1527, 250, 1900), w + .03, -28, -.5, 'lamps', -13)
    for j, u in enumerate((.6, 2.1, 4.45)): hit(tok(1035 + j, (79, 84, 77)[j]), a + u, -28, (.6, -.6, .4)[j], 'lamps', -8)
def R10():
    a, h, l, z = on('R10'), Q('hello_end'), Q('last_line'), off('R10'); note(ray(4, a, l - a, .01, 1.), a, -32, -.2, 'lamps', -12, None, 'his lamp', until=l); hello(h, -16.5, .05, 'lamps', -9, 'hello_end', 'she says it to him', n=2); hit(K.shutter(3), h + GREET[2][0], -20, .05, 'lamps', -11, until=l); note(K.keeper_tone(OURS, GREET[2][1] - GREET[2][0]), h + GREET[2][0], -16, .05, 'lamps', -9, None, 'the long one begins, D', until=l, sharp=True)
    hit(ruler(1040, 1.2), l, -9.5, 0, None, 0, 'last_line', 'a ruler, laid down'); D.log.append((l + .1, 'notes', None, 'nothing, for exactly as long as the long one would have gone on', -90, False)); hit(tok(1041, 77), l + QUIET10, -25, .4, 'lamps', -7, None, 'one of her lamps touches another')
# ------------------------------------------------------------------------------------------------ quiet
def K7():
    a, d, z = on('K7'), Q('dawn_on_her'), off('K7'); n = N(2.6); note(choir((62, 66, 69), 4.4, 1.4, 1.6), d, -22.5, 0, 'far', -6, 'dawn_on_her', 'it gets light: the sun\'s chord, whole, for the first and only time'); note(choir((50, 57), z - a + 1., 1.8, 1.5), a + .6, -25, 0, 'far', -6)
    for j, u in enumerate((1.2, 3.9, 6.2)): hit(tok(1050 + j, (81, 86, 78)[j], .8), a + u, -28, (.6, .8, .6)[j], 'far', -3, what='her lamps, far apart. One is still burning' if j == 0 else None)
    for j, m in enumerate((86, 81, 78, 74, 90)): note(K.star(m, 2.6, 1055 + j), d + .5 + .45 * j, -29, -.08 + .09 * j, 'far', -2, None, 'the light in every bead' if j == 0 else None)
def K8():
    a, c, z = on('K8'), Q('cross_passes'), off('K8'); note(bell(50, 5.), a + .25, -22, 0, 'far', -3, None, 'one bell; and there it is, before all that light: small, still, dark'); n = N(2.4); q = np.linspace(-.38, -.04, n); y = ray(2, c - .6, 2.4, .9, 0.) * line(n, (0, 0), (.8, 1), (1.5, 1), (2.4, 0)); note(np.c_[y * np.sqrt(1 - q), y * np.sqrt(1 + q)], c - .6, -27, 0, 'far', -9, 'cross_passes', 'a small black cross goes across the light: their chord, very small, straight, along the edge; and it has gone')
# ------------------------------------------------------------------------------------------------ the tunnel
def S1():
    """nobody is here. Something comes by, looks straight at it, has found it; and goes on"""
    a, s, z = on('S1'), Q('scanned'), off('S1'); u0, u1 = LIT1; note(bell(50, 5), a + .15, -24, .1, 'tunnel', -6); hit(K.clink(1061, 420, .9, .5), a + .75, -27, -.25, 'tunnel', -5, what='the lost box, turning'); note(look_round(1560, 1.5, turn=(TURN, 1.5 * np.pi, .25)), s - SWEEP, -19.5, 0, 'tunnel', -7, 'scanned', 'a thin cold light comes round, from far off; it is here; it goes on', sharp=False)
    for j in range(6): hit(ui(81 + (j % 3), .05), s - .42 + .078 * j, -26 + .6 * j, .12 - .11 * j, 'tunnel', -9, 'scanned' if j == 5 else None, 'strut after strut lights up' if j == 0 else None)
    d = u1 - u0; y = lambda m, q: (np.sin(TAU * hz(m) * q) + .42 * np.sin(TAU * hz(m) * 1.0031 * q) + .30 * np.sin(TAU * 2 * hz(m) * q) + .12 * np.sin(TAU * 2.756 * hz(m) * q)); n = N(d + .05); q = np.arange(n) / SR; e = line(n, (0, 0), (.006, 1), (d - .01, .86), (d + .05, 0))
    note(peak1(y(69, q) * e), s + u0, -17, -.2, 'tunnel', -9, 'scanned', 'the whole sign stands there, and her glass answers, A, straight, as if it had found something', sharp=True); note(peak1(y(74, q) * e * smooth((q - .12) / .02)), s + u0, -18, -.2, 'tunnel', -9, None, 'and over it D: the note that is missing on her bridge. Nobody hears it', sharp=True)
    hit(ui(57, .05), s + u1 + .06, -27, -.2, 'tunnel', -9, None, 'out'); d = 1.5; note((K.tank(50, d, 1) + .4 * K.tank(62, d, 2)) * line(N(d), (0, 0), (.25, 1.), (.8, .7), (d, 0))[:, None], s + u1 - .08, -18.5, -.2, 'tunnel', -9, None, 'and the box hums, as things do that have been called: D', until=z)
def nail(k):
    """a thing is flicked off a sheet of glass with a fingernail: a tick, and it is gone, downwards"""
    n = N(.16); t = np.arange(n) / SR; x = modes((2350, 3480, 5100), (.020, .013, .008), (1, .7, .4), .16, k, .0002) + .55 * np.sin(TAU * np.cumsum(520 + 1500 * np.exp(-t / .022)) / SR) * np.exp(-t / .030); return peak1(fade(x, .0003, .04))
def looking():
    """A12, A9, F10: her search goes round once in 2.4 seconds, over all three. With it her motif: A, F, and a place where the E should be. At `eyes_follow` everything holds its breath"""
    if not has('A12'): return
    t0 = Q('sweep1'); e = Q('eyes_follow') if has('F10') else off('A9') if has('A9') else off('A12'); z = off('F10') if has('F10') else e; T = [t0 + TURN * k for k in range(9) if t0 + TURN * k < e - 1.2] + ([e] if has('F10') else [])
    for k, t in enumerate(T):
        end = k == len(T) - 1 and has('F10'); near = t < off('A12'); face = has('F10') and t >= on('F10') - .1; cu = 'sweep1' if k == 0 else 'sweep2' if near else 'eyes_follow' if end else None; note(look_round(1570 + k, 1.75 if not face else 1.35, turn=None if face else TURN, fall=.40 if face else .62), t - SWEEP, (-16.5 if near else -20 if not end else -18), 0, 'nave', -8, cu, ('the light of her search leaves the glass and goes round the room, over the wall, the floor, us, the ceiling. A' if k == 0 else 'and again' if near else 'and this time her eyes go with it') if cu else None, until=(e - .001 if has('F10') and not end else t + .5 if end else None), sharp=False)
        if not end and (near or face): note(glass(77, 1.9), t + NEAR12, (-21.5 if near else -25), .1, 'nave', -8, None, 'F, as it goes by on our side; and there it stops. There ought to be an E' if k == 0 else None, until=e if has('F10') else None, sharp=True)
    if has('F10'): x = K.tank(50, .55, 1) + .5 * K.tank(62, .55, 2); note(x * line(len(x), (0, 0), (.12, 1), (.4, .8), (.55, 0))[:, None], e + .06, -24, .15, 'far', -8, 'eyes_follow', 'and under it, hardly there, the D of the lost box, as it hummed in S1. Then nothing. She has it')
def A12():
    """a lighthouse in a room of the dead. Each has a note left, at the moment when the light is on him"""
    a, z = on('A12'), off('A12')
    for i, T in enumerate((Q('sweep1'), Q('sweep2'))):
        hit(china(KIND[(2, 5)[i]], 1.3, 1584 + i, .3), T - .15, -26.5, .7, 'nave', -7, None, 'as the light passes them, the four: a cup' if i == 0 else None); note(ringbell((74, 77)[i], 1.4, 1582 + i, 3.), T - .03, -27.5, .5, 'nave', -7, None, 'steel rings' if i == 0 else None)
        hit(bead(1580 + i, 392, 1.7, .4), T + 1.03, -27, -.6, 'nave', -6, None, 'a drop' if i == 0 else None); u = T + (1.08, 1.24)[i]
        if u < z - .3: x = filt(white(N(.6), 1586 + i), None, 5000); note(rms1(res(x, hz(74), 40)) * np.sin(np.pi * np.arange(len(x)) / len(x)) ** 1.5, u - .2, -26 + 2 * i, (.12, .3)[i], 'nave', -9, None, 'and quite near us a red lock in the dark: the young one, her fourth note, D, and it is only air' if i == 0 else None)
    creak(a + 2.35, 1588, -30, -.4, 'nave', 'something turns, very slowly')
def A9():
    """she sorts dust, with the gesture she used on four people. Tag, flick; tag, flick"""
    a, r, f1, f2, w, f3, z = on('A9'), Q('return1'), Q('flick1'), Q('flick2'), Q('wipes_bead'), Q('flick3'), off('A9'); t0 = Q('sweep1') if has('A12') else r; out = (f1, f2, f3); first = True
    for k in range(-1, 9):
        for i, (deg, far) in enumerate(ECHO9):
            t = t0 + TURN * k + ((deg - PASS9) % 360) / 360 * TURN
            if a - .05 < t < z - .06 and not (i < 3 and t > out[i]): hit(ui((93, 89, 81, 77, 69)[min(int((far - .3) * 5), 4)], .04), t, -30.5 if i < 3 else -34 + 2 * (far < .7), .8 * np.sin(np.radians(deg)), 'lamps', -10, what='wherever the hand of her clock goes over a grain of dust, it answers, and fades' if first else None); first = False
    for j, T in enumerate((r + TAG9, f1 + TAGS9[0], w + TAGS9[1])):
        q = (-.15, .2, .05)[j]; hit(snick(650 + j, 1900, .015, .2), T, -22, q, None, 0, 'return1' if j == 0 else None, 'a blank tag over a grain of dust, as over their heads: A' if j == 0 else None)
        if j < 2: note(glass((69, 77)[j], 2.), T, -19.5, q, 'nave', -8, 'return1' if j == 0 else None, None if j == 0 else 'the next: F', until=(f1, f2)[j], sharp=True)
        else: D.log.append((T, 'hits', None, 'the third has no note any more', -30, False))
    for j, T in enumerate((f1, f2, f3)): hit(nail(1590 + j), T, -17.5, (-.15, .2, .05)[j], 'lamps', -13, f'flick{j + 1}', ('a fingernail on glass: not this one', 'nor this', 'nor this one')[j])
    hit(bead(1070, 700, 1.3, .7), w + BEAD9, -20, .1, 'lamps', -10, None, 'a drop comes down on the glass, just there'); hit(filt(K.leather(.12, 1071, .3, .3), 500, None, 1), w - .10, -30, .1, 'lamps', -13, what='two fingers, laid on it'); hit(wipe(WIPE9, 1401), w, -21, .4, 'lamps', -14, 'wipes_bead', 'and she wipes it off. It is the same finger, on the same wet glass, as in W3'); D.log.append((w + WIPE9, 'hits', None, 'the third hole', -80, False))
def F10():
    """she is patient. A hand comes that said no, and she moves it aside like a branch"""
    a, h, m, e, z = on('F10'), Q('hand_on_her'), Q('moves_it'), Q('eyes_follow'), off('F10'); hit(china(KIND[6], 1.5, 792, .25), a + .45, -29, .1, 'nave', -8, None, 'the half smile at her collar'); voice(breath(1.9, .35, 1600, soft=.6, sigh=.2), a + .55, -28, 0, 'lamps', -16, None, 'she breathes, quite calm', until=e)
    hit(K.dull(1601, 150), h, -19, .3, 'lamps', -13, 'hand_on_her', 'a hand on her shoulder'); hit(K.cloth(.35, 1602, 300, 2000, 2), h - .08, -23, .3, 'lamps', -12, 'hand_on_her'); hit(snick(1603, 760, .02, .7), m, -21, .25, 'lamps', -13, 'moves_it', 'with the back of one finger: away'); hit(K.cloth(.55, 1604, 350, 2400, 2), m + .02, -23.5, .35, 'lamps', -12, 'moves_it')

# ------------------------------------------------------------------------------------------------ the ship
def D10():
    a, s, e, z = on('D10'), Q('steps_in'), Q('seat'), off('D10'); 
    w = WALK10; u = np.arange(0., e - s + 1.5, .002) + s + w['go']; v = w['far'] * np.interp(smooth_(u, ((s + w['go'], 0.), (s + w['go'] + w['on'], 1.), (e + w['slow'], 2.), (e + w['stop'], 3.))), (0, 1, 2, 3), (0., w['u'], w['v'], 1.)); k = np.floor(v / w['step'] + 1e-6)
    for j, i in enumerate(np.flatnonzero(np.diff(k) > 0)):
        t = u[i + 1]; near = v[i + 1] / w['far']; hit(filt(K.boot(1101 + j, 'stone', .55 + .3 * near), None, 1700 + 2800 * near, 1), t, -26.5 + 5.5 * near, (.3 - .3 * near) * (-1) ** j, 'nave', -5 - 4 * near, 'steps_in' if abs(t - s) < .4 else None, 'somebody walks in here, for the first time in a very long while: from far off, and nearer' if j == 0 else None)
    note(harp(50, 3.6), s, -20, 0, 'nave', -7, 'steps_in', 'the lamp first: the harp', sharp=True)
    for j, (m, u) in enumerate(((57, 1.05), (62, 2.1), (64, 3.1), (57, 3.9))): note(harp(m, 3.4), s + u, -20.5, 0, 'nave', -7)
    for j, u in enumerate((.9, 2.0, 2.9, 3.7)): hit(stone(old_scale(2 + 2 * j), 1.8, 1110 + j, .3), s + u, -22.5, (-.5, .5, -.3, .3)[j], 'nave', -8, what='ribs, as the light passes them' if j == 0 else None)
    hit(K.hinge(1115, .5, 240), s + 2.4, -27, -.3, 'nave', -8, what='horn, or wood: it gives a little'); note(sung(45, z - e + .1, 1116, .6, .3), e, -20, 0, 'nave', -8, 'seat', 'a seat, for somebody not quite our shape'); note(harp(69, 3.4), e, -20, 0, 'nave', -7, 'seat', sharp=True); hit(K.dust(1., 1117, 40), e + .4, -30, .1, 'nave', -9)
def D11():
    a, h, z = on('D11'), Q('hello_ship'), off('D11'); voice(breath(1.35, .5, 1120, soft=.3, catch=[(.9, .3, 0.)]), a + .10, -25, 0, 'nave', -13, None, 'very quiet. A breath, and it is held'); creak(a + .45, 1121, -28, .1, 'nave', 'the lamp is lifted, because that is what one does where they come from'); hit(K.clink(1122, 1180, .05, .6), h + HOOD11, -27, .05, 'nave', -11, what='and covered')
    for j, ((b, e), m) in enumerate(zip(GREET, HELLO)): d = (e - b); x = harp(m, 3.6 if j == 2 else .9); n = len(x); t = np.arange(n) / SR; x = x * np.where(t < d, 1, np.exp(-(t - d) / (.10 if j < 2 else .9))); note(x + .35 * np.pad(harp(m - 12, .8 if j < 2 else 3.), (0, max(0, n - N(.8 if j < 2 else 3.))))[:n] * np.where(t < d, 1, np.exp(-(t - d) / (.10 if j < 2 else .9))), h + b, -15.5, .05, 'nave', -8, 'hello_ship' if j == 0 else None, ('and they say it, on the harp: short', 'short', 'long. It is the first time in this film that it is said to the end')[j], sharp=j == 0); hit(K.clink(1125 + j, 1500, .06, .6), h + b, -29, .05, 'nave', -12); hit(K.clink(1128 + j, 1250, .05, .7), h + e, -31, .05, 'nave', -12)
    voice(breath(1.9, .4, 1130, soft=.6, sigh=.3), h + GREET[2][1] + .9, -30, 0, 'nave', -14, None, 'they wait. Nothing')
def D12():
    """the answer: the same three, two octaves down, in stone, along the teeth. The two short ones at the pace at which they were said; and the long one is all of it"""
    t, z = Q('answers'), off('D12'); end = Q('hung') - .12 if has('D13') else off('END') if has('END') else z; sev = [j for j in TOOTH if j < 8]
    for k in (0, 1):
        T = t + GREET[k][0]; d = GREET[k][1] - GREET[k][0]
        for m, g in ((45, -17), (57, -17), (69, -19.5)): hit(stone(m, .62, 1140 + m + k, .8) * line(N(.62), (0, 1), (d, .8), (d + .14, 0), (.62, 0)), T, g, .05, 'far', -13, 'answers' if k == 0 else None, ('the first seven stones light up, all together. A, two octaves down: short' if k == 0 else 'short') if m == 45 else None)
        for m, g in ((45, -19), (57, -20)): note(sung(m, d + .06, 1144 + k + m, .02, .06), T, g, .05, 'far', -14, 'answers' if k == 0 else None)
        for i, j in enumerate(sev): hit(stone((57, 64, 69, 72, 76, 81, 84)[i], .4, 1150 + j, .4), T + .016 * i, -25, -.08 + .05 * j, 'far', -8)
    T = t + GREET[2][0]; low(boom(1160, 6., hz(26), .1), T, -14, 0, 'far', -9, what='LONG: D, and the light goes all the way round, from the heel to the broken tip')
    for m, g in ((38, -15.5), (50, -14), (62, -14), (74, -17.5)): hit(stone(m, 3.5, 1161 + m, .7), T, g, -.3, 'far', -8)
    F_ = [(t + a, m) for a, m in FRONT12]
    for i, (j, m) in enumerate(TOOTH.items()): v = j / 22.; hit(stone(old_scale(j), 3., 1170 + j, .7), lit(m + 1., *F_), -17.5 - .10 * j, side12(v), 'far', -7, what='tooth after tooth: the whole scale' if i == 0 else None)
    for i, (j, m) in enumerate(GONE.items()): v = j / 22.; note(harp(old_scale(j), 3.4), lit(m + 1., *F_), -16 - .2 * i, side12(v), 'far', -7, None, 'and where a tooth is missing the harp plays its note. There is somebody in it now, and nothing is missing' if i == 0 else None, sharp=True)
    L = end - T; n = N(L); o0, o1 = t + OUT12[0] - T, t + OUT12[1] - T; e = line(n, (0, 0), (.5, .75), (F_[-1][0] - T, 1.), (o0, .82), (o1, .16), (max(o1 + .1, L - .8), .05), (L, 0)); P = lambda x: x[:n] * e[:, None]
    note(P(sung(38, L + .1, 1200, .2, .2)), T, -18, 0, 'far', -9, None, 'it stays, and lights the hall; and goes out, slowly'); note(P(sung(50, L + .1, 1201, .2, .2)), T, -18, -.1, 'far', -9); note(P(choir((50, 57, 62, 69, 74), L + .1, .6, .2)), T + .1, -15.5, 0, 'far', -7, None, 'the choir: D and A, nothing else'); note(harp(74, 4.), F_[-1][0] + .25, -17.5, .2, 'far', -6, None, 'last of all, inside it, the harp: D', sharp=True)
def D13():
    """the first picture of the film, with the lamp in it. It was always this note that was missing"""
    a, h, l, z = on('D13'), Q('hung'), Q('lets_go'), off('END') if has('END') else off('D13'); hit(K.leather(.5, 1610, .4, .55), h - .62, -28, .1, 'nave', -11, what='a wrapped hand'); hit(stone(38, 2.4, 1611, .3), h, -17, .05, 'nave', -8, 'hung', 'a hook of horn, or stone'); hit(K.clink(1612, 900, .22, .7), h, -21, .05, 'nave', -9, 'hung')
    note(K.lamp_chime(OURS, 3.4, 1613), h + .012, -15, .05, 'nave', -7, 'hung', 'and the lamp hangs on it: D. The note that was missing in the first picture', sharp=True); note(harp(OURS - 12, 3.6), h + .02, -19, .05, 'nave', -7, 'hung'); D.log.append((h + .25, 'creature', None, 'and very low, a long way under it, something begins to turn', -44, False))
    hit(K.leather(.22, 1619, .3, .4), l - .03, -25, .1, 'nave', -13, 'lets_go', 'fingers open'); hit(K.clink(1613, 1250, .10, .5), h - .20, -29, .05, 'nave', -10, what='its ring finds the hook'); t = l + SWING13 / 2; k = 0
    while t < off('D13') + .4: creak(t - .06, 1614 + k, -21.5 - 2.6 * k, .15 * (-1) ** k, 'nave', 'and it swings, and creaks: as the empty one did' if k == 0 else None); t += SWING13; k += 1
def END():
    a, z = on('END'), off('END'); note(harp(74, 2.4), a + .9 + 16 * .045, -24, 0, 'far', -5, None, 'the strip is finished: the last note of the hello')
    for k in range(16): hit(snick(1210 + k, 1500 + 30 * k, .006, .2), a + .9 + .045 * k, -36, -.3 + .04 * k, None, 0, None, 'sixteen small ticks' if k == 0 else None)
# ------------------------------------------------------------------------------------------------ what has to be nothing
def quiet():
    """(from, to, how it goes out, how it comes back, name): the silences. check.py measures them"""
    o = []
    if has('Y10'): o.append((Q('stopped') + .03, Q('stopped') + REST10, .05, .02, 'the dock has stopped'))
    if has('Y7'): o.append((Q('blast'), Q('blast') + NIL - .0012, .003, .0008, 'four frames: the dock'))
    if has('Y8'): o.append((Q('tug_bursts'), Q('tug_bursts') + NIL - .0012, .003, .0008, 'four frames: the tug'))
    if has('A5'): o.append((Q('runs_again') + 1 / 24. - .002, Q('runs_again') + BLOW5 - .0012, .003, .0008, 'four frames: the wall'))
    if has('R13'): o.append((on('R13'), Q('fire_comes') - .0025, .004, .001, 'seven backs, before it comes'))
    if has('Y9', 'X1'): o.append((on('X1') - .0008, on('X1') + EYE1, .0008, .004, 'the coffins have gone down; an eye'))
    if has('R10'): o.append((Q('last_line') + .115, Q('last_line') + QUIET10 - .002, .015, .002, 'where the long one would have been'))
    if has('P8', 'D5'): o.append((on('D5'), Q('comes_to') - .10, .004, .03, 'it is all scratched out'))
    if has('A7'): o.append((on('A7'), Q2('break') - .0012, .004, .0008, 'before it breaks')); o.append((Q2('break') + CRACK7, Q('rings_go') - .002, .002, .001, 'after it has broken'))
    if has('X7', 'X8'): o.append((on('X8') - .0008, Q('runs_on') - .002, .0008, .002, 'the string that is not heard'))
    if has('D12'): o.append((Q('answers') - .60, Q('answers') - .0015, .35, .001, 'before the ship answers'))
    return o
def holes():
    """(from, to, how it goes out, how it comes back, name): where a picture has been wiped out, the room itself is gone for a moment; and what was sounding is still there when it comes back"""
    o = []
    if has('W3'): o.append((Q('wiped') + WIPES3[1] + .012, Q('wiped') + WIPES3[1] + HOLE, .010, .025, 'hole: she wipes it out'))
    if has('F4'): o.append((Q('at_the_hole') + .05, Q('at_the_hole') + .33, .02, .05, 'hole: he comes to it')); o.append((Q('finger_runs') + BACK4 + .05, Q('sees_her') - .0015 if Q('sees_her') - Q('finger_runs') - BACK4 > .12 else Q('finger_runs') + BACK4 + .11, .02, .001, 'hole: and back to it'))
    if has('A3'): o.append((Q('shows_it') + ASKS, Q('shows_it') + ASKS + HOLE, .010, .025, 'hole: he holds it out'))
    if has('F5'): o.append((Q('shadow_wipes') + WIPE5 + .012, Q('shadow_wipes') + WIPE5 + HOLE, .010, .025, 'hole: the black hand'))
    if has('F6') and Q('knows') - on('F6') - sum(WIPE6) > .08: o.append((on('F6') + sum(WIPE6) + .012, Q('knows') - .0015, .010, .001, 'hole: in his hand, and he knows'))
    if has('A9'): o.append((Q('wipes_bead') + WIPE9 + .012, Q('wipes_bead') + WIPE9 + .30, .012, .025, 'hole: the drop'))
    return o
def cuts():
    """where whatever still rings in a room is ended"""
    o = [on(i) for i in ('B1', 'S2' if has('S2') else 'S0', 'A1', 'Y3', 'D0' if has('D0') else 'D1', 'F4', 'B5', 'D8', 'X1', 'R3', 'S1', 'A12', 'D10', 'X8', 'A7', 'A6', 'W1', 'R11', 'R13', 'Y10', 'Y9') if i in HAVE]
    for i, j in (('P1', 0), ('P2', 0), ('P4', 0), ('P5', 0)): o += [on(i)] if i in HAVE else []
    for i in ('D3', 'D4'): o += [s[3] for s in C.uses(i)[1:]] if i in HAVE else []
    o += [on('D4')] if has('D4') else []; o += [q[0] for q in quiet()]; o += [Q('jolt') - .003] if has('R5') else []; o += [on('A11') + RED11] if has('A11') else []; o += [Q('last_line') - .001] if has('R10') else [];
    return sorted({round(max(.01, t - .001), 4) for t in o})
# ------------------------------------------------------------------------------------------------ the end of the desk
_KW = np.array([[1.53512485958697, -2.69169618940638, 1.19839281085285, 1., -1.69065929318241, .73248077421585], [1., -2., 1., 1., -1.99004745483398, .99007225036621]])
def energy(x, g=None):
    """mean square of every tenth of a second, as the ear weighs it"""
    z = np.zeros((2, 2, 2)); o = []; s = N(.1); L = 100 * s
    for i in range(0, len(x), L): y = x[i:i + L].astype(float); y = y * g[i:i + L, None] if g is not None else y; y, z = signal.sosfilt(_KW, y, axis=0, zi=z); m = len(y) // s * s; o.append((y[:m] ** 2).sum(1).reshape(-1, s).mean(1)) if m else None
    return np.concatenate(o)
def integrated(e):
    p = (e[:-3] + e[1:-2] + e[2:-1] + e[3:]) / 4; l = -.691 + 10 * np.log10(np.maximum(p, 1e-12)); p = p[l > -70]; r = -.691 + 10 * np.log10(p.mean()) - 10; return float(-.691 + 10 * np.log10(p[-.691 + 10 * np.log10(p) > r].mean()))
def peaks(x):
    """the true peak at every sample, both channels"""
    L = 10 * SR; o = np.empty(len(x), np.float32)
    for i in range(0, len(x), L): a, b = max(0, i - 64), min(len(x), i + L + 64); u = np.abs(signal.resample_poly(x[a:b].astype(float), 4, 1, axis=0)).max(1).reshape(-1, 4).max(1); m = min(L, len(x) - i); o[i:i + m] = np.maximum(u[i - a:i - a + m], np.abs(x[i:i + m]).max(1))
    return o
AIR = .04       # what is above 6 kHz, more or less. It was -.35, and the film was 3 dB darker up there than the last one (whose mix Ellie liked): the burin, the ticks and the glass live there
def master():
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    x = D.stem.pop(K.STEMS[0])
    for k in K.STEMS[1:]: x += D.stem.pop(k)
    gc.collect(); hp = signal.butter(1, 6000, 'high', fs=SR, output='sos'); z = np.zeros((len(hp), 2, 2))
    for i in range(0, len(x), 10 * SR): y, z = signal.sosfilt(hp, x[i:i + 10 * SR].astype(float), axis=0, zi=z); x[i:i + 10 * SR] += (AIR * y).astype(np.float32)
    W = 2 * N(.008) + 1; pk = maximum_filter1d(peaks(x), W + 4); g0 = LEVEL - integrated(energy(x)); g = None
    for _ in range(7):
        g = uniform_filter1d(np.minimum(1., db(CEIL - .1 - g0) / np.maximum(pk, 1e-9)), W).astype(np.float32); miss = LEVEL - g0 - integrated(energy(x, g))
        if abs(miss) < .04: break
        g0 += miss
    del pk; G = (g * db(g0)).astype(np.float32); x *= G[:, None]; o = min(0., CEIL - 20 * np.log10(peaks(x).max())); x *= np.float32(db(o)); G *= np.float32(db(o)); print('gain %.1f dB, limiter at most %.1f dB, over 1 dB for %.2f s' % (g0 + o, 20 * np.log10(g.min()), (g < db(-1)).mean() * C.TOTAL)); w = 20 * np.log10(g)
    for _ in range(10):
        i = int(np.argmin(w))
        if w[i] > -2: break
        print('   limiter %.1f at %s %.2f' % (w[i], *C.shot_at(i / SR))); w[max(0, i - N(.3)):i + N(.3)] = 0
    return x, G
def write(path, x):
    import wave; r = rng(1)
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        for i in range(0, len(x), 20 * SR): y = x[i:i + 20 * SR]; w.writeframes(np.clip(np.round((y + (r.random(y.shape) - r.random(y.shape)) / 32768. * (np.abs(y) > 1e-7)) * 32767), -32768, 32767).astype('<i2').tobytes())
def main():
    t0 = time.time(); beds(); gc.collect(); broken = []
    for i in ORDER:
        if i in HAVE and i in globals():
            try: globals()[i]()
            except Exception as e: broken.append(i); traceback.print_exc(limit=-3); print('!!', i, 'has lost a part of its sound:', e)                      # a cut can shorten a shot to less than what I counted on. The film is to have a sound all the same
    bullet(); looking(); t1 = time.time(); D.cuts = cuts(); D.rooms(); gc.collect(); D.flat(27.)
    for a, b, o, i, _ in quiet() + holes():
        if b > a + .01: D.gate(a, b, o, i)
    x, G = master(); n = int(round(C.TOTAL * SR)); f = N(.4); x[-f:] *= np.cos(np.linspace(0, np.pi / 2, f))[:, None].astype(np.float32); x[:N(.004)] *= np.linspace(0, 1, N(.004))[:, None].astype(np.float32)
    assert len(x) == n, (len(x), n); OUT.mkdir(parents=True, exist_ok=True); write(OUT / 'mix.tmp.wav', x); (OUT / 'mix.tmp.wav').replace(OUT / 'mix.wav')
    import pickle, resource; pickle.dump(dict(marks={c: [(a, x_[:len(G) - a] * G[a:a + len(x_), None]) for a, x_ in v if a < len(G)] for c, v in D.mark.items()}, log=[tuple(l) for l in D.log], all=D.all, total=C.TOTAL), open(OUT / 'marks.pkl', 'wb'))
    print('held back by their peaks: ' + '; '.join('%s %.1f %s -%.0f dB' % (*C.shot_at(min(t, C.TOTAL - .01)), w[:34], d) for d, t, w in sorted(D.short)[::-1][:24]) + ' .. %d in all' % len(D.short)); print(OUT / 'mix.wav', '%.3f s (film %.3f), %.1f LUFS, true peak %.1f dBTP; %d sounds; %.0f s to make them, %.0f s in all, %.1f GB at most' % (n / SR, C.TOTAL, integrated(energy(x)), 20 * np.log10(peaks(x).max()), len(D.all), t1 - t0, time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6))
if __name__ == '__main__': main()
