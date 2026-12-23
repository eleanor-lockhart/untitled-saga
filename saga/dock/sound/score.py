"""The sound of the fourth film.   uv run python saga/kit/make.py saga/dock sound   -> out/dock/sound/mix.wav; then check.py measures it and writes CUES.md

Every time comes from ../clock.py by name; what a picture does between two cues is a named number at the top. A shot that is taken out of the cut takes its sounds with it. Nothing is sampled.
What belongs to whom. The dock TURNS: a warm low D that swells and goes, from the first second to `stopped`; its people say A, A, D with a light (`hello`). The warship is STRAIGHT: one organ chord which never begins,
ends or trembles, only gets covered and uncovered; its people are clicks in step. Alison is A, F, E on glass and never the D; her smile is E flat. The young one plays her three notes on a clay whistle and adds the D.
The man of porcelain is a nursery tune in seven notes. The Anarchist is a harp. The old ship is stone, D E G A C, a note for every tooth.
So one note is missing all the way through, and it is D: the lamp that is not on the hook, what Alison never plays, what the fourth shot cuts off, where the keeper's hello breaks. The planet has it (K7), and then the ship says it.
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
    return float(np.ceil(C.cue_T(name) * C.FPS - 1e-6) / C.FPS)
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
FRONT1 = dict(far=1200., near=13., rest=.5, step=18., n=68)                                 # Y1: the light starts so many metres away at `white_comes` and is so near so long before `dawn_drowned`, always by the same share: far boxes go by quickly, near ones slowly
SIGN = dict(rest=.85, go=.75)                                                               # B3, B5: the sign turns by halves
FAN = 8; ROWS = 1.75                                                                        # B3: so many pieces go; B5: the rows are dark at this second
PEELS = 48; COMES = 1.63; EARLY = .45                                                       # Y2: so many pairs of rays; how long one takes from its place to us; the last goes so long before `rays_gone`
PASS6 = 2.78                                                                                # Y6: the first row of domes goes by us, seconds of the shot
LIGHT = .60                                                                                 # Y3: how long a beam stands on a box
WALK1 = dict(v=.84, x=(-1.72, -.90, .02, .56, 1.36, 2.12), slow=(.10, .22, .16, .04, .28, .34), stop=.30)    # R1: six people, where and when they stop
STRIPES = (-.15, 1.35)                                                                      # R1: a stripe is here from .15 before its cue, for so long
WALKD1 = .56                                                                                # D1: a step
DOOR3 = .62; FALL3 = .703; BODY3 = .70; GO3 = .42; STEP3 = .37                                             # R3: the leaves slide; the lamp falls; the seven start, after `cut_down`; their step
STEPS8 = (.24, .73, 1.22, 1.70, 2.19, 2.72); TOOTH6 = 1.83                                    # D8: footfalls; the lamp comes from the sixth stone to the next one, which is the mended one
WALK10 = dict(go=-1.0, on=.5, slow=-.7, stop=-.35, u=.055, v=.93, far=7.5, step=.62)          # D10: after `steps_in` they start, are under way; before `seat` they slow down, stand; shares of the way; the way and a step in metres
CRACK7 = .10                                                                                # A7: so long is the crack
PFF4 = .5; SAYS4 = (1.36, 1.98)                                                              # F4, after `holds_up`: he presses it; his mouth moves
HAND5 = .74                                                                                 # D5: the hand leaves the wall, after `comes_to`
BACK6 = .34                                                                                 # K6: the foot is down again so long after `steps_back`
HOOD11 = -.65                                                                               # D11: the lamp is covered, before the hello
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
CHARGES = (6, 3)                                                                            # R4: so many charges at one stroke, three times: at `charge1`, half way, and at `halo`; before each they walk, three steps
HIT7 = (.22, .42)                                                                           # R7: the light in a window is white, and so long after it come two lines
HERE7 = .10                                                                                 # X7: she is heard a moment before she comes down into the picture
SIGHT7 = (.55, 1.85)                                                                        # X7, after `hand_out`: a line of light comes to rest on the young one's forehead
QUIET10 = .115 + GREET[2][1] - GREET[2][0]                                                  # R10: the tick, and then nothing for exactly as long as the long one lasts
STEP_A3 = .6875; STEP_X8 = .92; LAMP_X8 = (1.01, 3.04, 5.07)                                 # how long a step is: the captain in A3 (four of them), she in X8; when the lamp in X8 turns back
RINGS5 = (0, .136, .254, .369, .475, .569, .654, .729, .797, .858)                          # X5: when the thread is through each of ten rings, as shares of the way from `through_rings` to `through_throat`
BLINK9 = (0., .25, .5); LAND9 = 1.05                                                        # A9, after `found`: the sign of the box is there, twice for a moment, and stays; the drop lands
# ------------------------------------------------------------------------------------------------ what goes on
def beds():
    stop = (Q('blast'), Q('stopped')) if has('Y7') else (1e9, 1e9)
    def dock(T0, d):
        n = N(d); t = T0 + np.arange(n) / SR; near = 1. if has('R4') and T0 <= on('R4') < T0 + d else 0.
        return turning(T0, d, np.interp(t, [stop[0], stop[0] + .10, stop[1]], [1, .86, 0]) if T0 + d > stop[0] else 1., 0.) if not near else _near(T0, d, t, stop)
    def _near(T0, d, t, stop):
        sp = np.interp(t, [stop[0], stop[0] + .10, stop[1]], [1, .86, 0]); x = turning(T0, d, sp, 0.); a, b = on('R4'), off('R4'); i, j = N(a - T0) if a > T0 else 0, N(b - T0); x[i:j] = turning(T0, d, sp, .8)[i:j]; return x
    bed('dock', dock, dict(K1=-28.5, K2=(-21.5, -22.5), K3=(-25.5, -28), K4=(-27.5, -30), Y1=-36, K5=-28.5, Y4=-38, R1=-25.5, R2=-27, K6=-27.5, R3=-24, R4=(-18, -17), Y7=-18), what='the dock hums: a low D that goes round. It is in every shot of the dock until it stops')
    W = dict(K3=[(0, -78), (2.9, -78), (3.6, -52), (5.15, -40), (5.35, -26), (6.5, -21.5)], K4=[(0, -20), (.7, -19), (2.1, -16.5), (4.5, -15.5)], Y1=[(0, -20), (1., -17.5), (4.2, -13.5), (6, -14)], K5=[(0, -25), (4.4, -26), (4.8, -32), (6, -33)],
             B1=(-15.5, -14.5), B2=[(0, -21), (1., -20), (1.5, -17), (4, -17.5)], B3=-27, B4=[(0, -25), (2.05, -25), (2.15, -20), (3.5, -20)], Y2=[(0, -12.5), (1.2, -12.5), (4., -19), (5, -20)],
             Y3=-29, Y5=[(0, -29), (2.7, -34), (2.75, -80), (4, -80)], B5=[(0, -27), (1.75, -31), (3.5, -32)], K6=[(0, -80), (2.17, -80), (2.2, -14), (2.45, -11), (5.5, -12)], F8=[(0, -15.5), (1.6, -15.5), (3.5, -22), (5, -23)], B6=(-25, -21), Y6=[(0, -19), (2., -15.5), (3.6, -14.5), (6, -15)])
    lid = dict(K3=[(0, 0), (5.15, .1), (5.6, .62), (6.5, .7)], K4=[(0, .62), (.7, .66), (2.1, 1.), (4.5, 1.)], Y1=[(0, .45), (1., .55), (4.2, 1.), (6, 1.)], K5=[(0, .55), (4.4, .5), (4.7, .22), (6, .2)], B1=(.75, .95), B2=[(0, .12), (.95, .14), (1.45, .85), (4, .85)], B3=.35, B4=[(0, .2), (2.05, .2), (2.15, .8), (3.5, .85)],
               Y2=[(0, 1.), (1.2, 1.), (4., .02), (5, 0)], Y3=.12, Y5=.1, B5=[(0, .3), (1.75, .0), (3.5, 0)], K6=[(0, .5), (2.2, .6), (2.45, 1.), (5.5, 1.)], F8=[(0, .8), (1.6, .8), (3.5, .0), (5, 0)], B6=(.0, .1), Y6=[(0, .1), (2., .6), (3.6, .9), (6, .9)])
    bed('white', straight, W, 'notes', 'the warship: one straight chord. It has no beginning: it is uncovered', lid, 'nave', -13)
    bed('sub', sub, dict(Y1=[(0, -80), (1., -34), (4.2, -22), (6, -21)], B1=-22, B2=[(0, -80), (1., -80), (1.5, -27), (4, -27)], Y2=[(0, -20), (4., -21), (5, -23)], K6=[(0, -80), (2.17, -80), (2.2, -18), (5.5, -19)], F8=[(0, -20), (4.2, -20), (5, -21)], B6=(-27, -22), Y6=(-19, -17)), 'notes', 'and an octave under it, where one has it more in the chest than in the ear: straight too')
    A = dict(A1=[(0, -80), (.75, -80), (1.5, -31), (5.5, -31)], F1=-32, F2=-33, A2=-31, F3=-32, F4=-32, A3=-30, F5=-33, F6=-36, A4=-29, A8=-36, W1=-42, W2=-40, X1=[(0, -38), (2.4, -43), (4, -45)], X2=-46, X8=[(0, -80), (.35, -33), (6, -31)], F9=-34, A9=-32, A10=-31)
    bed('ship', lambda T0, d: ship_hum(d, 21), A, what='the Aurora, without its engine')
    if has('A1') or has('S0'):
        a, e = on('A1'), Q('engine_stops') if has('A1') else off('S0'); s = on('S0') if has('S0') else a; x = burning(e - s + .05, 41, .6); k = N(a - s) if s < a else 0
        if k: x[:k] = filt(x[:k], None, 700, 1)                                                                                                                # from outside it is only its deep half
        D.lay('creature', x, s, ([(s, -20), (a - .004, -20.5), (a, -25)] if k else [(a, -25)]) + [(e - .02, -25), (e + .04, -80)], what='her engine, deep and steady, for the last time')
    bed('wreck', lambda T0, d: hall(d, 61), {'S0': [(0, -80), (1.5, -80), (2.2, -42), (3.5, -41)], 'D0': (-25, -29), 'D1': -34, 'D2': -37, 'D3.1': (-38, -44), 'D3.2': -42, 'D4.1': (-38, -36), 'D4.2': -36, 'D5': [(0, -80), (1.5, -80), (3., -40), (6.5, -36)], 'D6': (-38, -36), 'D7': -36, 'D8': -36, 'D9': -46, 'D12': [(0, -50), (.8, -58), (1.4, -40), (9, -36)]}, 'places', 'the wreck: cold air that nothing moves')
    bed('inside', lambda T0, d: shell(d, 71), dict(D9=[(0, -37), (1.2, -34), (5, -31)], D10=(-29, -31), D11=[(0, -34), (1.4, -40), (3.7, -44), (6, -46)]), 'creature', 'inside the old ship: a shell held to the ear')
    bed('out', lambda T0, d: tunnel_air(d, 81), dict(S0=-33, D0=(-29, -32), S1=-25, A9=-40, A10=[(0, -80), (4.3, -46), (4.5, -28), (5.5, -25)]), 'creature', 'the tunnel')
    if has('K1'): D.lay('places', K.ventilator(off('K1') - on('K1'), 22, 51., 1.13, .5), on('K1'), [(on('K1'), -44), (on('K1') + .3, -38), (off('K1'), -38)], room='lamps', send=-8, what='the lamp room\'s ventilator')
    if has('R1', 'R2'): D.lay('places', K.ventilator(off('R2') - on('R1'), 23, 47., 1.31, .4), on('R1'), [(on('R1'), -39), (on('R2'), -41), (off('R2'), -43)], room='lamps', send=-8, what='a passage, and its ventilator')
    # the planet: the long one that was missing
    if has('K7'):
        a, z = on('K7'), off('K8') if has('K8') else off('K7'); d = Q('dawn_on_her'); n = N(z - a); s = on('K8') - a if has('K8') else z - a; x = planet(z - a, 91); D.lay('notes', x, a, [(a, -60), (a + .9, -33), (d, -26), (d + 1.5, -22), (a + s, -23), (z - .8, -25), (z, -34)], room='far', send=-9, what='the long one that was missing: D, very far, very low, like the planet', cue=None)
        third = line(n, (0, 66), (s + 3.6, 66), (s + 4.6, 65), (z - a, 65)); y = dawn(a, z - a, third); D.lay('notes', y, a, [(a, -80), (d - .5, -50), (d + .8, -27), (d + 2.6, -23), (a + s, -24), (a + s + 3.6, -25.5), (z, -32)], room='far', send=-8, what='the dawn: the sun\'s own chord with its glad third; and when one sees the station, the third goes down')
def planet(dur, k):
    """the keeper's own voice, three octaves down and as slow as a world: a soft electric piano that is not struck. RMS 1. What is low in it is in the middle"""
    n = N(dur); t = np.arange(n) / SR; f = hz(38) * (1 + .0006 * wander(n, .5, k)); p = TAU * np.cumsum(f) / SR; I = .85 + .15 * wander(n, .4, k + 2); m = np.sin(p + I * np.sin(p)) + .62 * np.sin(p / 2 + .5 * np.sin(p / 2))
    return rms1(np.c_[[(m + .40 * np.sin(2 * p + .7 * np.sin(2 * p) + .5 * s) + .16 * np.sin(4 * p + .6 * s) + .05 * np.sin(8 * p + s)) * (1 + .08 * np.sin(TAU * .21 * t + s)) for s in (0, 1)]].T)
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
    for j, (who, u, d, q) in enumerate((('small', -.35, .9, -.5), ('broad', .25, .8, .0), ('brim', .70, .9, .55))): voice(filt(murmur(who, d, 32 + j, ask=j == 0), 330, 1500, 1), p + u, -29, q, 'hull', -8, None, 'through its windows: people, who have just got up' if j == 0 else None)
    for j, u in enumerate((.02, .52, .95)): hit(china(74 + 5 * j, .5, j, .3), p + u, -33, -.3 + .4 * j, 'hull', -8, what='a cup' if j == 0 else None)
    D.lay('notes', dawn(a, z - a), a, [(a, -44), (a + 1.5, -36), (z, -36)], room='far', send=-8, what='on the edge of the planet, hardly there, the sun\'s chord')
def K3():
    a, o, g, r, z = on('K3'), Q('one_stands'), Q('grows'), Q('rays_out'), off('K3'); s = (86, 93, 91, 98, 88, 96, 89, 93, 86, 98, 91, 88); R = rng(5)
    for j, m in enumerate(s):                                                                # the stars go round: each sounds a little further round than the last; and those beside the new one go out
        T = a + .10 + .40 * j
        if T < r - .2: th = 1.1 * j + .4; note(K.star(m, 1.9, 40 + j), T, -30 - 3.5 * max(0, (T - g) / (r - g)) - 2 * R.random(), .85 * np.cos(th), 'far', -2, None, 'the stars go round' if j == 0 else None)
    n = N(r + .1 - o); t = np.arange(n) / SR; x = ray(2, o, n / SR, .02, 0.); x = x * line(n, (0, .0), (.35, .30), (g - o, .36), (r - o, 1.))[:, None] if x.ndim == 2 else x * line(n, (0, .0), (.35, .30), (g - o, .36), (r - o, 1.)); note(x, o, -23, 0, None, 0, 'one_stands', 'and one that does not: a tone with nothing moving in it'); D.also('grows', 'it grows; and the stars beside it go out')
    creak(o - .02, 45, -32, 0, 'lamps', 'her head stops'); hit(K.cloth(.8, 46, 300, 2200), a + .1, -33, .1, 'lamps', -14, what='she comes up to the glass')
    for j, k in enumerate((0, 4, 8)): note(ray(k, r + .04 * j, z - r - .04 * j, .004, .3), r + .04 * j, -21.5, (0, -.5, .5)[j], 'nave', -10, 'rays_out', 'short straight rays stand round it: one after the other, tones with a hard edge; the chord is open' if j == 0 else None, sharp=True)
def K4():
    a, s, d, z = on('K4'), Q('sun_on_her'), Q('shutter_down'), off('K4'); n = N(z - a); t = np.arange(n) / SR; dn = [d - a + u for u in SLATS]; g = line(n, (0, 1.), (dn[0], 1.), *[q for j, u in enumerate(dn) for q in ((u + .02, (4 - j) / 4.), (u + .16, (3 - j) / 4. + (.05 if j == 3 else 0)))], (z - a, .04)); x = K.tank(57, z - a, 3) * (1 + .12 * np.sin(TAU * 6.1 * t) * smooth((t - (s - a)) / 1.))[:, None]
    note((x * .75 + .25 * filt(x, 500, None, 1)) * g[:, None], a, -22, 0, 'lamps', -12, 'sun_on_her', 'her own light, a warm A; it trembles')
    for j, u in enumerate(SLATS): hit(slats(50, j, 4), d + u, -18.5 - .6 * j, 0, 'lamps', -14, 'shutter_down' if j == 0 else None, 'her shutter lets itself down, slat by slat, until there is a line' if j == 0 else None)
    note(ray(0, s - .1, z - s + .1, .5, .2), s - .1, -23, 0, 'nave', -10, 'sun_on_her', 'white comes up over her: her own A, but straight'); note(ray(2, s, z - s, .8, 0.), s, -27, 0, 'nave', -10, 'sun_on_her')
def Y1():
    a, w, d, z = on('Y1'), Q('white_comes'), Q('dawn_drowned'), off('Y1'); D.lay('notes', dawn(a, d + .35 - a), a, [(a, -25), (w, -23), (d - .3, -23), (d, -26), (d + .33, -78)], room='far', send=-9, what='the real dawn: the sun\'s chord', cue=None)
    D.log.append((d, 'notes', 'dawn_drowned', 'the glad third goes, and does not come back: it is drowned in white', -25, False)); f = FRONT1; T1 = d - f['rest']; g = (T1 - w) / np.log(f['far'] / f['near'])       # g: seconds in which it comes e times nearer
    for n in range(f['n'])[::-1]:
        m = f['near'] + f['step'] * n; T = w + g * np.log(f['far'] / min(m / 1.06, f['far'])); near = (f['near'] / m) ** .5; crowd = 10 * np.log10(max(1., .4 * m / 1.06 / f['step'] / g)); q = (.2 + .7 * near) * (-1) ** n; x = K.slab(61 + n % 26, 128 + 12 * (n % 5), .07 + .2 * near, .3)
        hit(filt(x, None, 1300 + 5900 * near, 1), T, -19.5 + 4.5 * near - crowd, q, 'tunnel', -6 - 4 * near, 'white_comes' if T < w + .45 else None, 'the light comes down the rows, and every box it strikes gives a knock: far away they are so many that they purr; then one can tell them apart, and the last are slow and close' if n == f['n'] - 1 else None)
    note(ray(0, w - .05, z - w + .05, .35, 0.), w - .05, -24, 0, 'nave', -10, 'white_comes')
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
    a, p, s, z = on('B3'), Q('pawn'), Q('sends'), off('B3'); hit(ui(69, .16), a + .04, -26, -.6, 'lamps', -13); sign(a, z, -27, what='on the table one small sign turns: A, the blink of the lost box')
    hit(snick(80, 1180, .05, .8), p, -17.5, -.25, 'nave', -13, 'pawn', 'she sets a piece down: glass on glass'); hit(china(81, .5, 80, 1.), p, -26, -.25, 'nave', -12, 'pawn'); hit(K.leather(.6, 82, .5, .8), s - 1.0, -29, .2, 'lamps', -14, what='a long glove')
    hit(heavy(.42, 83, 90), s - .06, -19, 0, 'nave', -13, 'sends', 'with the side of her hand she pushes all of them out')
    for j in range(FAN): q = -.8 + 1.6 * j / (FAN - 1); T = s + .16 + .045 * j; hit(snick(84 + j, 1500 + 90 * j, .02, .3), T, -27, q, 'nave', -14); note(ray((0, 1, 4, 2, 5, 3, 6, 10)[j], T, z - T, .004, 0.), T, -29, q, 'nave', -12, 'sends' if j < 3 else None, 'and each goes on by itself and draws a straight line' if j == 0 else None)
def B4():
    a, o, s, l, z = on('B4'), Q('lamp_out_of_chest'), Q('lamp_set'), Q('nose_lit'), off('B4'); note(ray(0, a, o - a, .01), a, -24, 0, 'nave', -11, None, 'four lamps in four chests')
    for x, T, g, w in ((K.relay(90), o, -18, 'four lamps are taken out of four chests: one click'), (K.slab(91, 230, .16, .5), s, -17, 'set into four noses'), (K.ratchet(.26, 92, 4), s + .16, -21, 'a quarter turn')):
        for q, d in ((-.7, .0), (-.25, .003), (.25, .0015), (.7, .004)): hit(x, T + d, g - 5, q, 'nave', -11, {o: 'lamp_out_of_chest', s: 'lamp_set'}.get(T), w if q == -.7 else None)
    hit(switch(93), l, -20, 0, 'nave', -10, 'nose_lit')
    for j, q in enumerate((-.7, -.25, .25, .7)): note(ray((0, 1, 2, 4)[j], l, z - l, .002, .5), l, -20, q, 'nave', -9, 'nose_lit' if j < 2 else None, 'four long beams: on' if j == 0 else None)
def Y2():
    g, e, z = Q('rays_go'), Q('rays_gone'), off('Y2')
    for j in range(PEELS + 1):                                                                   # they leave in pairs, from the top round both sides to the bottom: at first one by one, at the end in a stream; and each is with us COMES later
        T = g + (e - EARLY - g) * (j / PEELS) ** .5
        if j < 9 or j % 3 == 0 or j == PEELS: hit(switch(150 + j, False), T, -21 + 3 * (j == 0), .7 * (-1) ** j, 'nave', -11, 'rays_go' if j == 0 else None, 'one ray comes loose: a click, and its tone goes out of the chord; the next' if j == 0 else None)
        d = 1.5 - .5 * j / PEELS; t = T + COMES - .62 * d
        if t < z - .15 and (j < 9 or j % 2 == 0): hit(flyby(j * 5, d, (-1) ** j * (.5 + .5 * abs(np.cos(1.7 * j))), 96 + j, .5), t, -23 + 3 * min(1, j / 14), 0, 'tunnel', -11, what='and it goes past us. More and more of them, till they break over us like a wave' if j == 0 else None, until=z)
    note(ray(4, g, e - g, .004, .8), g, -20, 0, 'nave', -9, 'rays_go'); hit(switch(98, False), e, -13, 0, 'nave', -8, 'rays_gone', 'the last: the longest of their tones stops'); D.log.append((e + .1, 'notes', None, 'what is left is a bald disc, and the lowest note', -20, False))
# ------------------------------------------------------------------------------------------------ the Aurora
def glass3(T, each, top, ns=HERS, oct_=0, cue=None, what=None, dur=2.6, room='nave', until=None):
    for j, m in enumerate(ns): note(glass(m + oct_, dur), T + j * each, top, 0, room, -8, cue if j == 0 else None, what if j == 0 else None, until=until, sharp=True)
def smile(T, long, top, k=0, cue=None, what=None, pan=0.): note(held(WRONG, long, k), T, top - 2, pan, 'lamps', -14, cue, what, sharp=True); note(fade(glass(WRONG, long, k), .001, .03), T, top - 3, pan, 'lamps', -14, cue, sharp=True)
def damp(T, k, top=-24, cue=None, what=None): hit(K.clink(k, 900, .09, .7), T, top, 0, 'lamps', -16, cue, what)
def talk(who, a, b, k, top=-22, pan=0., room='lamps', send=-13, cue=None, what=None, ask=False, flat=False, until=None): voice(murmur(who, b - a, k, ask, flat), a, top, pan, room, send, cue, what, until=until)
def step(T, k, top=-21, pan=0., room='hull', cue=None, what=None, go=.34):
    hit(heel(k), T - HEEL, top, pan, room, -9, cue, what)
    if go: hit(release(k), T + go, top - 8, pan, room, -10)
def S0():
    """another place, cut hard against the warship. Her engine; her three notes; and below her something pale, with one lamp on it"""
    h, l = Q('three_heads'), Q('lamp_below'); glass3(h, .40, -18.5, cue='three_heads', what='the Aurora: her glass motif, A, F, E', dur=2.8)
    note(drip(1301, FLAT, 1.9), l, -18.5, .15, 'far', -3, 'lamp_below', 'one drop of the wreck\'s own tone, between F and F sharp: there is somebody down there', sharp=True)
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
    a, g, c, n, z = on('A2'), Q('gives_cup'), Q('copies'), Q('notices'), off('A2'); talk('steward', a + .3, a + 1.6, 120, -31, -.5, 'far', -6, what='far behind, he is saying something to the captain'); talk('captain', a + 2.0, a + 3.0, 121, -32, -.4, 'far', -6); talk('steward', a + 3.1, z - .1, 122, -31, -.5, 'far', -6)
    talk('apprentice', a + .25, g - .05, 123, -21, .25, ask=True, what='would you like some tea'); hit(china(79, .8, 124, .7), g, -20, .1, 'lamps', -12, 'gives_cup', 'a cup'); hit(bead(125, 330, 1.6, .5), g + .12, -27, .1, 'lamps', -12, what='and a globe of tea that wobbles over it')
    glass3(g + .62, .40, -21.5, what='she stands there: her three notes, A, F, E', dur=2.0)
    for j, (m, d) in enumerate(((69, .26), (77, .26), (76, .30), (74, max(.2, n - c - .98)))): note(pipe(m, d, 126 + j, .8), c + (0, .30, .60, .98)[j], -19.5, .3, 'lamps', -11, 'copies' if j == 0 else None, ('and beside her the same three notes on the whistle, a little wrong', None, None, 'and then the fourth, D, as if there were nothing to it. She has never played that one')[j], sharp=j == 0)
    note(glass(76, 2.4), n, -21, -.1, 'nave', -7, 'notices', 'she looks, and the whistle stops; her E again, alone: she has no face for this', sharp=True)
def F3():
    a, t, w, z = on('F3'), Q('tells'), Q('waved_off'), off('F3'); hit(K.card(.16, 260, 700, 4200, 70, (1.3, 2.2)), t, -26, -.2, 'lamps', -14, 'tells'); talk('steward', t - .05, w + .02, 132, -18.5, -.2, cue='tells', what='he tells it: low, exact, not loud', until=w + .03); note(choir((45, 57, 69), w - t + .02, .3, .05), t, -25, 0, 'far', -9, None, 'the bubble and its shadow are the same: one note in three octaves. It is true', until=w + .04); note(awake(w - t, 133), t, -31, .1, 'nave', -10, until=w + .04)
    hit(rings(134, 7, .4), w - .12, -17.5, .35, 'lamps', -11, 'waved_off', 'steel rings: the captain\'s hand moves it aside, like a branch'); n = N(.55); q = np.linspace(.1, 1., n); x = slide_(.55, 135, 500, 2600); hit(np.c_[x * (1 - q), x * (.4 + q)], w, -22, 0, 'lamps', -14, 'waved_off')
    for j in range(2): hit(K.dull(136 + j, 130), w + .62 + .30 * j, -22, .2, 'lamps', -14, what='and pats his shoulder' if j == 0 else None); hit(rings(138 + j, 3, .12), w + .63 + .3 * j, -26, .3, 'lamps', -12)
    talk('captain', w + .45, w + 1.25, 139, -21, .35, what='there, there'); hit(china(KIND[3], 1.6, 113), z - .52, -22, -.2, 'nave', -8, what='C: his tune, where it stopped')
# ------------------------------------------------------------------------------------------------ the search
def beamset(T, d, top, js=(0, 2, 4), pans=(-.6, 0, .6), room='tunnel', send=-12, cue=None, what=None, edge=.0015):
    """white lamps on something: on, and straight, and off"""
    hit(switch(140), T, top - 1, 0, room, send, cue); hit(switch(141, False), T + d, top - 4, 0, room, send)
    for j, p in zip(js, pans): note(ray(j, T, d, edge, .8), T, top - 4, p, room, send, cue if j == js[0] else None, what if j == js[0] else None, sharp=True)
def Y3():
    for k in range(1, 4):
        T = Q(f'beam{k}'); beamset(T, LIGHT, -18, cue=f'beam{k}', what='three beams, on three boxes: half a second. Not this one' if k == 1 else 'not this one')
        for j in range(3): hit(K.clink(142 + 3 * k + j, 520 + 60 * j, .5, .6), T + .09 + .03 * j, -30, (-.6, 0, .6)[j], 'tunnel', -6, what='iron, warmed' if k + j == 1 else None)
    low(K.engine(off('Y3') - on('Y3'), 143, 73.4, .05), on('Y3'), -31, 0, 'tunnel', -14, what='they drift, in step')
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
        while T > a - .1: hit(K.boot(160 + 10 * j + k, 'iron', .8), max(T, a), -27 - 1.5 * (j % 3), w['x'][j] / 2.6 - .12 * k, 'hull', -7, what='the morning shift: boots, no two alike' if j + k == 0 else None); T -= .5 * 1.30 / w['v'] * (1 + .05 * (j - 2.5) / 2.5); k += 1
    for j, (who, u, d, p) in enumerate((('broad', .15, 1.1, 0.), ('small', .95, .75, .3), ('brim', 1.95, 1.2, -.5), ('tall', 2.5, .75, .5))): talk(who, a + u, a + u + d, 170 + j, -23 if j < 2 else -26, p, 'hull', -7, what='talk, about nothing' if j == 0 else None, until=s[1] + .32)
    for j, u in enumerate((.3, 1.1, 2.3, 2.9)): hit(tok(174 + j, (81, 79, 84, 77)[j]), a + u, -29, (-.4, .2, .5, -.1)[j], 'hull', -8, what='their lamps' if j == 0 else None)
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
    """out of a closed lamp straight into large air"""
    f, z = Q('goes_into_fold'), off('D0'); note(rising(z - f + .25, 1311), f, -17.5, .05, 'far', -6, 'goes_into_fold', 'the wreck from outside; the lamp goes into a fold of it, and the light in there takes one soft breath, upwards', sharp=True)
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
    a, z = flash('P4'); r = Q('runs_red'); scr(a, z, -17, 265, 7.); hit(runs(z - r, 266), r, -15, 0, None, 0, 'runs_red', 'something runs along the grooves, and it is not water', until=z); note(choir((39, 45), z - a, .05, .02), a, -21, 0, 'far', -8, until=z)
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
def D7():
    s, g, z = Q('ship_seen'), Q('gaps_seen'), off('D7'); a = on('D7'); F_ = ((s + FRONT7[0], FRONT7[1]), (g + FRONT7[2], FRONT7[3])); first = lit(TOOTH[0], *F_); low(boom(330, 5., 36.7, .1), a + .05, -16, 0, 'far', -9, what='a room like a hand held round something')
    note(choir((38, 45, 50, 57, 62), s - a + .4, .4, .4), a, -21, 0, 'far', -7); note(choir((38, 45, 50, 57, 64, 69), g - s + .5, .5, .5), s, -17, 0, 'far', -7, 'ship_seen', 'the ship: a chord with no third in it, older than glad or sad'); note(sung(38, z - s, 331, .3, .3), s, -21, 0, 'far', -9, 'ship_seen'); note(sung(50, z - s, 332, .5, .3), s, -23, .1, 'far', -9)
    for i, (j, m) in enumerate(TOOTH.items()): q = -.6 + 1.2 * j / 22; T = lit(m + 1., *F_); hit(stone(old_scale(j), 2.4, 340 + j, .7), T, -17 - .12 * j, q, 'far', -7, what='the light runs along its teeth: a note of stone for each, D E G A C, from the heel to the tip. Where one is missing its note is missing; and once, in the middle, there is a wide hole' if i == 0 else None)
    note(choir((43, 50, 55, 62, 67), z - g + .1, .5, .3), g, -18, 0, 'far', -7, 'gaps_seen', 'all of it')
    for i, j in enumerate((2, 10, 15, 19)): note(harp(old_scale(j), 3.), g + .10 + .42 * i, -19, (-.4, 0., .2, .4)[i], 'far', -6, 'gaps_seen' if i == 0 else None, 'and very softly, on the harp, the notes that are not there: G, D, D, C. Whoever looks at it hears them' if i == 0 else None, sharp=True)
# ------------------------------------------------------------------------------------------------ the bridge
def pff(k):
    """an inhaler, pressed once"""
    n = N(.13); t = np.arange(n) / SR; return peak1(filt(white(n, k), 1500, 5200, 2) * np.clip(t / .003, 0, 1) * np.where(t < .055, 1 - 6 * t, .67 * np.exp(-(t - .055) / .012)) + .5 * modes((1900, 3100), (.012, .008), (1, .6), .13, k, .0003))
def F4():
    a, h, t, z = on('F4'), Q('holds_up'), Q('takes_it'), off('F4'); hit(china(KIND[0], .9, 350), h - .02, -20, -.2, 'lamps', -11, 'holds_up', 'his cup, struck once: look at this'); hit(snick(351, 1500, .02, .4), h, -22, 0, 'lamps', -14, 'holds_up'); hit(pff(357), h + PFF4, -24.5, -.1, None, 0, what='he presses it once: a tiny dry pff'); talk('steward', h + SAYS4[0], h + SAYS4[1], 352, -19, -.15, what='he says one thing', ask=True); note(pipe(69, .2, 5), a + 1.5, -31, .5, 'far', -6, None, 'behind him, somebody is happy'); talk('apprentice', a + 1.7, a + 2.5, 353, -31, .5, 'far', -6)
    hit(rings(354, 7, .35), t - .10, -18, .25, 'lamps', -11, 'takes_it', 'rings: the captain takes it'); hit(rings(356, 4, .5), t + .34, -24, .3, 'lamps', -11, what='and away with it'); hit(K.dull(355, 220), t + .05, -23, .1, 'lamps', -14, 'takes_it'); note(choir((38, 45, 50), z - t + .2, .7, .2), t, -24, 0, 'far', -7)
def A3():
    a, r, s, z = on('A3'), Q('shadow_reaches'), Q('shows_it'), off('A3')
    for k in range(4): t = a + STEP_A3 * (k + WALK['land']); step(t, 360 + k, -17 + .7 * k, -.5 + .15 * k, 'hull', what='the captain comes, heel by heel' if k == 0 else None, go=WALK['off'] * STEP_A3); hit(rings(370 + k, 4, .16), t + .03, -23, -.5 + .15 * k, 'lamps', -12)
    for j, u in enumerate((.5, 1.15, 2.1, 2.7)): hit(china((81, 86, 79, 84)[j], .5, 380 + j, .4), a + u, -28, (-.4, .3, -.1, .5)[j], 'lamps', -11, what='things that float get out of the way' if j == 0 else None)
    talk('apprentice', a + .1, r + .25, 384, -22, .2, what='the young one is telling her something, and stops', until=r + .3); note(choir((39, 51), z - r + .1, .8, .2), r, -20, 0, 'far', -7, 'shadow_reaches', 'the shadow gets to her first: E flat, low')
    hit(rings(386, 5, .25), s - .08, -18, 0, 'lamps', -11, 'shows_it', 'the hand opens'); hit(snick(387, 1500, .02, .4), s + .02, -20, .05, 'lamps', -13, 'shows_it', 'the inhaler'); note(glass(69, 2.), s + .55, -24, .1, 'nave', -8, None, 'her A, and nothing after it')
def F5():
    a, g, s, z = on('F5'), Q('argues'), Q('shadow_tells'), off('F5'); smile(g - .12, z - g - .05, -20, 11, 'argues', 'the smile; it goes on after she has done talking'); talk('alison', g, C.T('F5', 4.35), 390, -17.5, -.1, cue='argues', what='Alison explains: clear, friendly, all on one note', flat=True); hit(K.card(.16, 391, 700, 4200, 70, (1.3, 2.2)), g + .05, -26, .1, 'lamps', -14)
    T = g + .1
    for m, d in NAV[:3] + NAV[4:7]:
        d *= .36; note(reed(m, d * .95, .3, 392), T, -26, .25, 'far', -7, None, 'under it a small concertina, made sweet: it was hers, she was ill' if T < g + .2 else None) if T < s + .2 else None; T += d
    note(choir((39, 51), z - s + .1, .3, .1), s, -17.5, -.2, 'far', -7, 'shadow_tells', 'and its shadow: a girl with a gun, and somebody goes out through a round door'); f = s + 1.10 / 1.3      # lie5.SHOT, at the pace at which F5 plays it
    hit(filt(rifle(3900), None, 1500, 1), f, -23, .25, 'tunnel', -7, None, 'her gun, from very far away, as one remembers a thing'); hit(skin(393, .8, 2.4), f + .42, -19, -.3, 'tunnel', -8); hit(tag(394, TAG, 2.4), f + 1.05, -21, -.35, 'tunnel', -5, what='a tag, far out: D')
def F6():
    a, r, k, z = on('F6'), Q('reads'), Q('knows'), off('F6'); f = a + .48 / 1.25; hit(filt(rifle(3901), None, 1100, 1), f, -29, 0, 'far', -7, None, 'the same, very small, in the palm of a hand'); hit(skin(395, .3, 1.6), f + .40, -25, 0, 'far', -9); hit(tag(396, TAG, 2.), f + 1.0, -24, 0, 'far', -6, what='D'); note(choir((39, 51), k - r + .1, .2, .1), r, -24, 0, 'far', -8, 'reads', 'and only the one with the gun is left there', until=k)
    low(boom(397, 2.2, 36.7, .3), k, -16, 0, 'far', -11, 'knows', 'the captain knows: a drum'); hit(rings(398, 4, .14), k + .58, -20, 0, 'lamps', -12); hit(K.slab(399, 330, .14, .4), k + .90, -16, 0, 'lamps', -13, what='and the hand shuts, on both')
def A4():
    a, g, p, f, z = on('A4'), Q('grabs'), Q('pistol_up'), Q('captain_fires'), off('A4'); hit(K.cloth(.28, 400, 400, 3600, 2), g - .08, -15, 0, 'lamps', -13, 'grabs', 'a hand in her collar'); hit(K.blow(401), g, -14, 0, 'lamps', -13, 'grabs'); hit(rings(402, 9, .3), g, -16, .2, 'lamps', -11, 'grabs'); talk('apprentice', g + .10, g + .72, 403, -17, .3, what='no, says the young one', ask=True)
    hit(K.slab(404, 420, .12, .7), p, -17, .2, 'lamps', -12, 'pistol_up', 'a fat short pistol'); hit(K.ratchet(.2, 405, 4), p + .18, -18, .2, 'lamps', -12, 'pistol_up'); talk('captain', p + .10, f - .1, 406, -17, .2, what='and where is she?', ask=True, until=f - .02)
    n = N(f - g); note(bowstroke(line(n, (0, 45), (f - g, 46)), f - g, 407, (np.arange(n) / n) ** 1.5), g, -15, 0, 'far', -10, None, 'a bow leans on its string', until=f); low(gun(408), f, -12, .1, 'lamps', -12, 'captain_fires', 'a shot'); hit(gun(409, 80, .5), f, -13.5, .1, None, 0, 'captain_fires')
# ------------------------------------------------------------------------------------------------ time goes slow
def F7():
    """from the shot to the end of A5 is one sound: what a bang is when it has six seconds"""
    a, s = on('F7'), Q('slow'); r = Q('runs_again') if has('A5') else off('F7'); p = Q('passes_over') if has('A5') else r; low(undertow(1.4, 410, 57., 27.), s, -13, 0, 'nave', -12, 'slow', 'the shot goes on, and gets slower and lower: time runs down', sharp=True)
    n = N(r - a); t = np.arange(n) / SR; x = slowfire(n / SR, 411); q = line(n, (0, .1), (p - a - 1.2, .35), (p - a, 0.), (p - a + 1.2, -.6), (r - a, -.8)); g = line(n, (0, 1.), (s - a, .9), (s - a + .5, .34), (p - a - .9, .42), (p - a, .9), (p - a + 1., .40), (r - a - .1, .30), (r - a, .6)); low(np.c_[x[:, 0] * np.sqrt(1 - q), x[:, 1] * np.sqrt(1 + q)] * g[:, None], a, -12.5, 0, 'nave', -12, None, 'a ball of fire crawls by', sharp=False)
    m = line(n, (0, 45), (s - a, 45), (s - a + .7, 41), (p - a - 1., 41), (p - a, 43), (p - a + 1.4, 39), (r - a - .25, 38), (r - a, 50)); note(bowstroke(m, n / SR, 412, line(n, (0, .0), (s - a + .3, .55), (p - a - .8, .6), (p - a, 1.), (p - a + 1., .6), (r - a, .9))), a, -14.5, 0, 'far', -8, None, 'everything there was to hear is one long stroke of one bow')
    note(glass(69, 3.5), s + .10, -22, 0, 'nave', -6, 'slow', 'and she is bored: A')
    for j, u in enumerate((1.15, 3.0, 4.85)):
        if a + u < r - .3: low(K.heart(413 + j), a + u, -20, 0, None, 0, None, 'her heart: it is in no hurry' if j == 0 else None)
def A5():
    p, r, z = Q('passes_over'), Q('runs_again'), off('A5'); x = np.zeros((N(1.6), 2)); 
    for j in range(9): y = ringbell((86, 88, 93, 91, 98, 95, 86, 93, 100)[j], 1.6, 420 + j, 3.); i = N(.09 * j); x[i:] += .5 * y[:len(x) - i]
    note(x, p, -19.5, -.2, 'nave', -8, 'passes_over', 'it goes over her, and the ends of one lock of hair light up', sharp=True); low(boom(430, 2., 34, .1), p - .05, -15, 0, 'far', -12, 'passes_over')
    hit(back_again(.42, 431), r - .42, -15, 0, 'nave', -12); low(gun(432, 70, 1.2), r, -9.5, -.5, 'lamps', -10, 'runs_again', 'time comes back: the rest of the bang, on the far wall'); hit(K.crackle(.6, 433, line(N(.6), (0, 900), (.1, 500), (.6, 20)), -.5, .5), r, -15, 0, 'lamps', -11, 'runs_again', 'sparks'); hit(K.cloth(.3, 434, 400, 3400, 2), r + .05, -20, .2, 'lamps', -13)
LADDER = (74, 76, 77, 79, 81)                                                               # the rings: D E F G A
def A6():
    a, h, z = on('A6'), Q('holds_arm'), off('A6'); note(bowstroke(line(N(z - a), (0, 38), (z - a, 38)), z - a, 440, line(N(z - a), (0, .5), (h - a, .7), (z - a, 1.))), a, -19, 0, 'far', -9, None, 'slow again'); hit(K.leather(.5, 441, .3, .7), a, -26, 0, 'nave', -13)
    for j, m in enumerate(LADDER): T = Q(f'ring{j + 1}'); hit(ringbell(m + 12, 1.2, 460 + j, 2.), T + .06, -25, -.35 + .2 * j, 'nave', -8, until=z); note(ringbell(m, 4.2, 442 + j), T, -15.5 + .4 * j, -.4 + .2 * j, 'nave', -7, f'ring{j + 1}', ('her hand goes up the arm, and every ring it passes is a bell: D', 'E', 'F', 'G', 'A')[j], until=z, sharp=True)
    hit(ringbell(LADDER[-1] + 12, .7, 470, 3.), h - .15, -23, .3, 'nave', -8, what='and one more, under her palm', until=z)
    hit(K.palm(448), h, -17, .2, 'nave', -12, 'holds_arm', 'it has the elbow'); hit(K.leather(z - h, 449, .8, .6), h + .03, -18, .2, 'nave', -13, what='something is being asked of it that it cannot do', until=z)
def crack(k):
    """an arm breaks, and with it everything one hears. A tenth of a second, and as full as it can be"""
    n = N(CRACK7); t = np.arange(n) / SR; x = bone(k)[:n] + .7 * ringbell(75, .5, 451, 7.)[:n, 0] + .42 * np.sin(TAU * (58 * t + 1.1 * (1 - np.exp(-t * 40)))) + .85 * rms1(filt(white(n, k + 1), 420, 3000, 1)) * np.exp(-t / .045); return peak1(fade(np.tanh(3. * x), .0002, .012))
def A7():
    b, z = Q2('break'), off('A7'); hit(crack(450), b, -7., 0, None, 0, 'break', 'nothing; and the arm breaks: the loudest thing in this scene; and then nothing again, for a third of a second', cap=-.5)
    note(ringbell(75, 2.6, 451, 7.), b + .02, -15, 0, 'nave', -8, None, 'and when one hears again, the next bell of the five is the wrong one'); note(ringbell(63, 2., 452, 6.), b + .02, -17, 0, 'nave', -8)
    hit(spring(454, 26), b + .06, -15, 0, 'nave', -10, None, 'and the rings are coming off like a spring'); talk('captain', b + .12, b + 1.05, 455, -16, .1, cue=None, what='a voice'); voice(sharp_breath(456, .3, 1100), b + .62, -21, .4, 'lamps', -13)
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
def Y5():
    a = on('Y5')
    for j in range(4): T = Q(f'out{j + 1}') + .03; note(ray((0, 2, 4, 1)[j], a, T - a, .003, .7), a, -23, (-.6, .6, 0, .1)[j], 'tunnel', -13, None, 'their lamps are on, over the rows' if j == 0 else None, until=T); hit(switch(510 + j, False), T, -18.5, (-.6, .6, 0, .1)[j], 'tunnel', -10, f'out{j + 1}', ('one goes out', 'one', 'one', 'the last. Nothing here')[j])
def B5():
    a, r, f, z = on('B5'), Q('rows_dark'), Q('fist'), off('B5'); k = 11
    for j in range(k): u = j / (k - 1); hit(switch(520 + j % 3, False), r + (a + ROWS - r) * u, -18.5 - .3 * j, .25 * (-1) ** j, 'nave', -11, 'rows_dark' if j == 0 else None, 'row after row goes dark: each a click, and lower' if j == 0 else None); note(ray(3 if j < 4 else 0 if j < 8 else 1, r + (a + ROWS - r) * u, .10, .002, .3) * 1., r + (a + ROWS - r) * u, -27, 0, 'nave', -11)
    sign(a, z, -23, what='only the sign goes on turning: A'); hit(K.leather(.6, 531, .75, .7), f - .1, -16.5, .1, 'nave', -13, 'fist', 'a long glove closes'); hit(knuckle(532), f + .36, -17, .1, 'nave', -12, 'fist', 'and leans on the glass')
def K6():
    a, t, s, z = on('K6'), Q('all_turn'), Q('steps_back'), off('K6'); hit(knuckle(540, 1.), a + .75, -27, 0, 'lamps', -11, what='she leans to the glass; it is dark out there'); hit(K.cloth(.6, 541, 300, 2000), a + .35, -32, 0, 'lamps', -14)
    hit(K.lamps_on(542, .11), t + .02, -13, 0, 'nave', -10, 'all_turn', 'all of them come on at once, and every one is turned to her'); hit(switch(543), t, -15, 0, None, 0, 'all_turn'); 
    hit(K.cloth(.5, 546, 300, 2200), s, -21, 0, 'lamps', -13, 'steps_back'); hit(K.boot(545, 'iron', .7), s + BACK6, -16.5, 0, 'lamps', -9, 'steps_back', 'one step back; that is all'); hit(K.cloth(.3, 544, 300, 1800), s + .1, -27, 0, 'lamps', -13, 'steps_back'); [hit(tok(547 + j, (76, 81, 79)[j]), s + BACK6 + .12 + .3 * j, -26, -.4 + .2 * j, 'lamps', -9, what='behind her the lamps on their rack ring a little' if j == 0 else None) for j in range(3)]
def F8():
    e = Q('eyes_covered'); D.log.append((e, 'notes', 'eyes_covered', 'the shadow of the peak comes down, and the chord is covered from the top, voice by voice, until only the lowest is left', -17, False)); hit(K.leather(.5, 550, .4, .8), e - .1, -28, 0, 'nave', -14, 'eyes_covered')
def toy(T0, dur):
    """the dock, as small as it is on her table: its hum, three octaves up"""
    n = N(dur); t = T0 + np.arange(n) / SR; o = [];
    for s in (0, 1): o.append(sum(a * np.sin(TAU * h * hz(74) * t + h) * (1 + .5 * np.sin(TAU * (t / TURNS + (h % 3) / 3 + .1 * s))) for h, a in ((1, 1.), (2, .5), (3, .2))))
    return peak1(fade(np.c_[o[0], o[1]], .01, .01))
def B6():
    a, g, c, z = on('B6'), Q('domes_go'), Q('closed_in'), off('B6'); note(toy(a, c - a + .02), a, -24, .35, 'lamps', -12, None, 'a small thing with three arms turns at the end of the table: the hum of the dock, tiny', until=c + .02)
    hit(heavy(c - g + .1, 560, 58), g, -14.5, 0, 'nave', -11, 'domes_go', 'heavy pieces, pushed slowly over glass', sharp=False); low(rumble(c - g, 561, 36, 120, 4) * np.sin(np.pi * np.arange(N(c - g)) / N(c - g))[:, None], g, -18, 0, 'far', -13)
    for j in range(5): hit(K.slab(562 + j, 150 + 12 * j, .2, .3), c - .16 + .045 * j, -20, -.5 + .25 * j, 'nave', -11, 'closed_in' if j > 2 else None, 'they close round it. It is not heard any more' if j == 3 else None)
    hit(K.slab(568, 120, .3, .3), c, -14.5, 0, 'nave', -10, 'closed_in'); low(boom(569, 1.6, 44, .4), c, -16, 0, 'far', -11, 'closed_in')
def Y6():
    a, p, s, z = on('Y6'), Q('domes_pass'), Q('slits'), off('Y6'); note(bell(38, 6), a + .25, -17, 0, 'far', -5, None, 'blank domes as big as houses; and a bell: an army going to church'); note(bell(50, 6), p, -14.5, 0, 'far', -6, 'domes_pass', 'the bell; and they are upon us', sharp=True); note(bell(38, 6), p, -17, 0, 'far', -5, 'domes_pass'); note(bell(38, 5), p + 2.4, -17.5, 0, 'far', -5)
    for j, (d, q, g) in enumerate(((1.5, -.55, -17), (1.6, .6, -17), (2.6, -.85, -18.5), (2.7, .85, -18.5), (3.6, -1., -20.5), (3.8, 1., -20.5))):      # six abreast go by at once: the near ones short and hard, the far ones long
        n = N(2 * d); v = (np.arange(n) - n / 2) / SR / (d / 5); f = np.interp(v, [-6, -1, 1, 6], [1.12, 1.06, .86, .80]); x = rms1(filt(white(n, 571 + j), 34, 330, 2)) + .8 * sum(np.sin(TAU * np.cumsum(f * h * hz(38) / 2) / SR + h + j) / h for h in (1, 2, 3, 4)); x *= 1. / (1 + v ** 2) ** 1.1; qq = np.clip(q * (.35 + .65 / (1 + np.exp(-v * 2.5))), -1, 1); T = a + PASS6 - d; c = max(0, N(a - T)); low((np.c_[x * np.sqrt((1 - qq) / 2), x * np.sqrt((1 + qq) / 2)])[c:], T + c / SR, g, 0, 'far', -12, what='six mountains go by, all at once' if j == 0 else None, sharp=False)
    note(slit(z - s, 580), s, -18.5, -.35, 'nave', -9, 'slits', 'two red eyes open in each cross: A flat, the one note that is not theirs', sharp=True); note(slit(z - s - .12, 581), s + .12, -19, .35, 'nave', -9, 'slits', sharp=True)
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
# ------------------------------------------------------------------------------------------------ hers
def X1():
    a, b, z = on('X1'), Q('breath_held'), off('X1'); voice(breath(b - a - .15, .42, 640, soft=.5, sigh=.5, body=.5), a + .12, -20, 0, 'hull', -13, None, 'one breath, close to iron: in, and all the way out'); glass3(a + .30, .62, -23.5, oct_=-12, what='her three notes, low', dur=3., until=b + .6)
    D.log.append((b, 'breath', 'breath_held', 'and does not take another one', -40, False)); low(K.heart(641), b + .10, -23, 0, None, 0, 'breath_held'); low(K.heart(642), b + 1.35, -24, 0, None)
STRINGS = (57, 65, 64, 63)                                                                  # what her four lines are tuned to: A, F, E, and the smile. The bow goes down with them two octaves lower, and the D it is going to is the one that is cut off
def X2():
    a, z = on('X2'), off('X2'); 
    for j in range(4): T = Q(f'tag_{j + 1}') + .04; note(glass((69, 77, 76, 75)[j], 2.6 if j < 3 else 1.), T, -19 if j < 3 else -22, (-.4, -.1, .3, .1)[j], 'nave', -8, f'tag_{j + 1}', ('through the sight, a blank tag over a head: A', 'F', 'E', 'and, after a while, one more')[j], sharp=True); hit(snick(650 + j, 1900, .015, .2), T, -25 if j < 3 else -27, (-.4, -.1, .3, .1)[j], None, 0, f'tag_{j + 1}')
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
    for j, m in enumerate(up): T = r + (t - r) * RINGS5[j]; note(ringbell(m, 3.6, 710 + j, 1.4), T, -17 - .35 * j, -.5 + .14 * j, 'nave', -8, 'through_rings' if j == 0 else None, 'it goes through one drifting ring, and the next, and the next: the same bells as before' if j == 0 else None, until=z, sharp=True)
    hit(slowed(720, 120), t, -15.5, 0, 'nave', -9, 'through_throat'); note(ringbell(75, 3., 721, 1.), t, -16, 0, 'nave', -7, 'through_throat', 'and the stacked rings of the throat open: the wrong one', until=z, sharp=True); hit(spring(722, 12, 1.4)[:N(1.8)], t + .10, -20, 0, 'nave', -8, until=z); hit(beads(z - t - .3, 723, 26, (52, 59, 64, 67), 4.5, (1., 1.6)), t + .12, -18.5, 0, 'nave', -8)
def X6():
    p, s, z = Q('at_porcelain'), Q('smile_leaves'), off('X6'); n = N(s - p); note(glide(s - p, 730, (0, 87), (s - p, 92)) * (np.arange(n) / n)[:, None], p, -23, .1, 'nave', -8, 'at_porcelain', 'it touches the porcelain, and cracks run', sharp=True)
    for j in range(9): hit(snick(731 + j, 1900 + 130 * j, .012, .1), p + (s - p) * (j / 9.) ** .7, -24 + .5 * j, .1 * (-1) ** j, 'nave', -10, 'at_porcelain' if j < 2 else None)
    T = s; [hit(china(m, 2.6, 740 + j, .4), s + (0, .24, .52, .86, 1.24, 1.68, 2.16)[j], -15 - .8 * j, (-.5, .4, -.2, .6, -.6, .2, 0.)[j], 'nave', -7, 'smile_leaves' if j == 0 else None, 'his face comes away in seven pieces, and they are the seven notes of his tune' if j == 0 else None, until=z + .02) for j, m in enumerate(KIND)]
    hit(slowed(748, 110), s + .15, -18, 0, 'nave', -9)
def aimed(d, close):
    """two tones a quarter tone either side of D, which come together in `close` seconds"""
    n = N(d); t = np.arange(n) / SR; q = np.clip(t / close, 0, 1); c = 55 * (1 - q * q * (3 - 2 * q)); return np.stack([np.sin(TAU * np.cumsum(hz(86) * 2 ** (s * c / 1200)) / SR) + .12 * np.sin(2 * TAU * np.cumsum(hz(86) * 2 ** (s * c / 1200)) / SR) for s in (-1, 1)], 1) @ np.array([[.8, .45], [.45, .8]]) * (np.clip(t / .5, 0, 1) ** 1.5)[:, None]
def X7():
    a, g, h, z = on('X7'), Q('glad'), Q('hand_out'), off('X7'); voice(fade(breath(1.5, .85, 756, soft=.1, body=.6, ticks=.3)[:N(.66)], .02, .07), a + HERE7, -16.5, -.25, 'hull', -14, None, 'she takes a breath: the first one since she held it. She is here, just behind us')
    for m, t, e in ((69, g, g + .42), (77, g + .46, g + .88), (76, g + .92, z)): note(pipe(m, e - t - .02, 750, .7), t, -15.5, .15, 'nave', -9, 'glad' if m == 69 else None, 'the young one is so glad: her three notes, on the whistle' if m == 69 else None, until=z, sharp=m == 69)
    hit(K.cloth(.6, 753, 400, 2600), h - .1, -27, .2, 'nave', -11, 'hand_out'); note(pipe(69, z - h, 754, .3), h, -20, .15, 'nave', -8, 'hand_out', 'a hand; the last note is held, and the fourth would come now'); note(aimed(z - h - SIGHT7[0], SIGHT7[1] - SIGHT7[0]), h + SIGHT7[0], -27, .1, 'nave', -9, None, 'something looks for a place on the young forehead: two thin high tones that close on one. It is D', until=z); D.log.append((z, 'notes', None, 'CUT: nothing. No fifth string, and no D', -90, False))
def X8():
    a, r, m, z = on('X8'), Q('runs_on'), Q('makes_way'), off('X8'); low(boom(760, 1.8, 41, .5), r, -14, 0, 'nave', -11, 'runs_on', 'time runs again'); hit(K.crackle(.35, 761, line(N(.35), (0, 300), (.35, 10)), 0, .6), r, -24, 0, 'nave', -11, 'runs_on')
    e = (Q('smile_ends') if has('F9') else z) - r
    for j, s in enumerate(STRINGS): x = cyan(s, e, 762 + j, .8); n = len(x); note(x * line(n, (0, 0), (.6, .9), (z - r, 1.), (e - .05, .55), (e, 0))[:, None], r, -21, (-.4, .4, -.2, .2)[j], 'nave', -8, None, 'the chord of her four strings: it is hers now' if j == 0 else None)
    t = a + STEP_X8 * WALK['land']; j = 0
    while t < z - .02: step(t, 766 + j, -15.5 + .3 * j, .05 * (-1) ** j, 'nave', what='heel, heel: she walks through the middle' if j == 0 else None, go=WALK['off'] * STEP_X8); t += STEP_X8; j += 1
    for j, u in enumerate(LAMP_X8): creak(a + u - .08, 775 + j, -26, .5 * (-1) ** j, 'nave', 'one lamp swings' if j == 0 else None)
    hit(beads(m - a, 780, 16, (69, 72, 76, 77), 1.6), a + .4, -26, 0, 'nave', -8, None, 'hundreds of drops'); x = beads(z - m - .3, 781, 70, (69, 72, 76, 77, 81), 1.5, (1., 1.3)); hit(x, m, -17.5, 0, 'nave', -8, 'makes_way', 'she lifts a finger, and they make way for her'); note(glide(1.6, 782, (0, 69), (1.4, 81)) * line(N(1.6), (0, 0), (.4, 1), (1.6, 0))[:, None], m, -22, 0, 'nave', -8, 'makes_way'); glass3(m + 1.1, .55, -18, what='A, F, E', dur=3.2)
def F9():
    a, s, e, t, w, z = on('F9'), Q('smile_nobody'), Q('smile_ends'), Q('takes_half'), Q('wears_half'), off('F9'); step(a + .12, 790, -17, 0, 'nave', what='she stops', go=0); smile(s, e - s, -16.5, 13, 'smile_nobody', 'the smile. For whom?'); damp(e, 791, -20, 'smile_ends', 'nobody. It goes, and the four strings with it')
    note(glass(69, 2.), e + .55, -26, 0, 'far', -5, None, 'A'); hit(china(KIND[6], 2.2, 792, .6), t, -17, .1, 'nave', -8, 'takes_half', 'a piece of porcelain, taken out of the air: the last note of his tune'); 
    for j, m in enumerate((KIND[0], KIND[1], KIND[2], KIND[3])): hit(china(m + .5, 1.8, 793 + j), w + .42 * j, -17.5 - .5 * j, .1, 'nave', -7, 'wears_half' if j == 0 else None, 'and she holds it to her own face: his tune, a quarter tone out. It fits badly' if j == 0 else None)
    note(held(WRONG, z - w - .02, 15), w, -20.5, 0, 'nave', -9, 'wears_half', 'over her E flat', sharp=True); note(choir((39, 46), z - w + .3, .5, .3), w, -23, 0, 'far', -8)
# ------------------------------------------------------------------------------------------------ the raid: nobody plays anything
def lamp_out(T, k, top=-26, pan=0., room='hull'): hit(peak1(filt(white(N(.22), k), 300, 1700, 1) * np.exp(-tt(.22) / .05)), T, top, pan, room, -12)
def R3():
    a, o, l, c, z = on('R3'), Q('lock_opens'), Q('lifts_lamp'), Q('cut_down'), off('R3'); hit(door(800, DOOR3, 1.), o, -14.5, 0, 'hull', -8, 'lock_opens', 'the lock: a door parts'); note(ray(4, o + .15, z - o - .15, .12, 1.), o + .15, -30, 0, 'hull', -12, None, 'seven lamps, and their one tone, hardly there')
    talk('tall', a + .05, o + .35, 801, -25, -.3, 'hull', -8, what='somebody who works here, humming'); hit(K.cloth(.35, 802, 400, 2600, 2), l - .05, -26, -.3, 'hull', -10, 'lifts_lamp'); creak(l + .08, 803, -22, -.3, 'hull', 'a lamp is lifted, to be polite', 'lifts_lamp'); voice(helmet(sharp_breath(804, .32, 760)), l + .30, -22, -.3, 'hull', -9, None, 'the breath one takes before one says it')
    hit(ruler(805), c, -11, 0, None, 0, 'cut_down', 'a ruler, laid down: one dry tick'); b = c + FALL3; hit(K.clink(806, 900, .3, .3), b, -15, -.2, 'hull', -8, None, 'the lamp falls; it still falls here'); hit(breaking(807, 9, .5), b + .01, -17, -.2, 'hull', -9, None, 'and breaks'); lamp_out(b + .05, 808, -24, -.2); hit(K.dull(809, 80), c + BODY3, -18, -.3, 'hull', -10)
    t = c + GO3; j = 0
    while t < z - .02: hit(in_step(810 + j, 7), t, -14.5 + .4 * j, 0, 'hull', -8, what='and they come on, in step' if j == 0 else None); t += STEP3; j += 1
def R4():
    a, c, h, z = on('R4'), Q('charge1'), Q('halo'), off('R4'); low(K.groan(2.6, 820, 92, 60), a, -23, 0, 'nave', -9, what='the great bearing: everything here turns on it', sharp=False); k, m = CHARGES
    for j in range(m):
        T = c + (h - c) * j / (m - 1)
        for i in range(3):
            t = T - 1.0 + .33 * i
            if t > a: hit(in_step(815 + 3 * j + i, 6, .004, .6, .7), t, -18, 0, 'nave', -8, what='three steps, all together' if j + i < 2 else None)
        for i in range(k): p = .85 * np.sin(TAU * (i + .3 * j) / k); hit(clack(821 + k * j + i, 1.), T + .0035 * i, -15, p, 'nave', -9, 'charge1' if j == 0 else 'halo' if j == m - 1 else None, 'and six charges take hold of the iron, at once' if i + j == 0 else None)
        for i, r in enumerate(((8, 1), (3, 9), (2, 4))[j % 3]): note(ray(r, T, z - T, .003, .2), T, -29 + 1.5 * j, (-.6, .6)[i], 'nave', -11, 'charge1' if j == 0 else 'halo' if j == m - 1 else None, ('and their light is one more straight tone. Three times' if j == 0 else 'the ring of them is shut' if j == m - 1 else None) if i == 0 else None, sharp=True)
    for i in range(2): hit(in_step(831 + i, 6), h + .70 + .33 * i, -16, 0, 'nave', -8, what='they step back, all together' if i == 0 else None)
def Y7():
    a, b, s = on('Y7'), Q('blast'), Q('stopped'); note(ray(2, a, b - a, .003, 0.), a, -25, 0, 'far', -9, until=b); low(boom(840, 1.2, 34, 1.6), b, -7.5, 0, None, 0, 'blast', 'it goes off'); hit(K.smash(841, 8, 1.6)[:N(.95)] * line(N(.95), (0, 1), (.4, .7), (.93, .0))[:, None], b, -9.5, 0, None, 0, 'blast'); low(K.groan(.9, 842, 150, 40), b, -11, 0, None, 0, what='the hum runs down with it')
    D.log.append((s, 'creature', 'stopped', 'NOTHING. The hum is gone, and now one hears that it was there', -90, False))
TUNE5 = (76, 77, 79, 81, 83, 84, 86, 88, 89, 91, 93, 95)                                    # the first film took its lamps from their hooks with the first six of these
def R5():
    a, j_, w, z = on('R5'), Q('jolt'), Q('weight_gone'), off('R5')
    for j in range(2): creak(a + .12 + .33 * j, 850 + j, -34, -.4 + .3 * j, 'lamps', 'the lamps hang. One can hear them hang' if j == 0 else None)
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
        T = Q(f'window{k}'); q = -.45 + .1 * k; note(filt(ray(4, T, .74, .003, 1.2), None, 700 + 150 * k, 1), T, -26 + k, q, 'room', -9, f'window{k}', 'in the next arm, a long way through iron: a window goes white' if k == 1 else 'the one above it', sharp=True); hit(filt(switch(980 + k), None, 1200, 1), T, -20 + k, q, 'room', -9, f'window{k}'); hit(filt(switch(1000 + k, False), None, 1000, 1), T + .74, -25 + k, q, 'room', -9)
        for j, u in enumerate(HIT7): hit(filt(ruler(984 + 2 * k + j), None, 1000, 1), T + u, -16 + k - 1.5 * j, q, 'room', -9, what='two dry ticks' if j + k == 1 else None); hit(thud(992 + 2 * k + j), T + u + .16, -20 + k - 2 * j, q, 'room', -9)
    for j, u in enumerate((.35, 1.7, 2.8, 4.0, 5.3)): hit(tok(995 + j, (81, 77, 84, 79, 76)[j]), a + u, -24, (.5, -.4, .2, .6, -.2)[j], 'lamps', -8, what='her lamps drift, and touch' if j == 0 else None)
    T = Q('window4'); note(ray(4, T + .6, z - T - .6, .5, 1.), T + .6, -29, .5, 'lamps', -12, None, 'and one white tone, beside her door'); [hit(filt(clack(1000 + j), None, 1500, 1), z - .76 + .38 * j, -21 + j, .6, 'room', -9, what='boots' if j == 0 else None) for j in range(2)]
def R8():
    a, c, x, z = on('R8'), Q('comes_in'), Q('cross_seen'), off('R8'); t0, t1, n = c + PACE8[0], x + PACE8[1], PACE8[2]; g = (t1 - t0) / n; note(ray(4, t0, z - t0, .25, 1.2) * line(N(z - t0), (0, .5), (x - t0, 1.), (z - t0, 1.)), t0, -28, .1, 'lamps', -12, None, 'his lamp: the straight tone, in her room, hardly there')
    for j in range(n):
        t = t0 + g * (j + .72); q = .35 - .07 * j; cu = 'comes_in' if 0 <= t - c < .7 else None; hit(K.boot(1010 + j, 'iron'), t, -14.5, q, 'lamps', -9, cu, 'step, click, step, click' if j == 0 else 'a magnet takes hold, and the other lets go' if cu else None, sharp=False); hit(clack(1015 + j), t + .012, -14, q, 'lamps', -10, cu); hit(filt(clack(1020 + j, .3), 500, None, 1), t + .38 * g, -20, q, 'lamps', -10)
    for k, (u, q) in enumerate(KNOCK8): hit(tok(1030 + k, (81, 76, 83, 79, 77, 74)[k], .3), C.T('R8', u), -18, q, 'lamps', -8, what='her lamps knock against him' if k == 0 else None)
    lamp_out(C.T('R8', DEAD8) + .02, 1026, -22, .2, 'lamps'); hit(clack(1027), x, -13, 0, 'lamps', -11, 'cross_seen', 'he stops. A blank face, and a red cross on it'); note(slit(z - x, 1028), x + .02, -26, 0, 'lamps', -12, 'cross_seen')
def R9():
    a, s, l, t, z = on('R9'), Q('sign_shown'), Q('she_looks'), Q('she_turns'), off('R9'); n = N(z - a); note(ray(4, a, z - a, .01, 1.), a, -31, -.3, 'lamps', -12, None, 'his lamp'); hit(K.cloth(.55, 1029, 250, 2000), s - .72, -28, -.35, 'lamps', -13); hit(snick(1030, 1500, .015, .3), s - .03, -17, -.3, 'lamps', -13, 'sign_shown', 'he holds a small plate before it'); hit(switch(1031), s, -17, -.2, 'lamps', -13, 'sign_shown'); note(ui(69, .5) if False else ray(0, s, t - s, .003, .0), s, -25, 0, 'lamps', -12, 'sign_shown', 'and the sign stands on the wall: A, the blink of the lost box, and it does not blink', sharp=True)
    hit(hook(1032, 3.4, .5), l, -19.5, .05, 'lamps', -7, 'she_looks', 'a lamp drifts against the empty hook: D. She knows whose it is'); creak(t - .05, 1033, -23, .3, 'lamps', 'she turns her face to him. It stays shut', 'she_turns'); hit(K.cloth(.5, 1034, 300, 2200), t - .1, -26, .3, 'lamps', -13, 'she_turns')
    for j, u in enumerate((.6, 2.3, 4.1)): hit(tok(1035 + j, (79, 84, 77)[j]), a + u, -28, (.6, -.6, .4)[j], 'lamps', -8)
def R10():
    a, h, l, z = on('R10'), Q('hello_end'), Q('last_line'), off('R10'); note(ray(4, a, l - a, .01, 1.), a, -32, -.2, 'lamps', -12, None, 'his lamp', until=l); hello(h, -16.5, .05, 'lamps', -9, 'hello_end', 'she says it to him', n=2); hit(K.shutter(3), h + GREET[2][0], -20, .05, 'lamps', -11, until=l); note(K.keeper_tone(OURS, GREET[2][1] - GREET[2][0]), h + GREET[2][0], -16, .05, 'lamps', -9, None, 'the long one begins, D', until=l, sharp=True)
    hit(ruler(1040, 1.2), l, -9.5, 0, None, 0, 'last_line', 'a ruler, laid down'); D.log.append((l + .1, 'notes', None, 'nothing, for exactly as long as the long one would have gone on', -90, False)); hit(tok(1041, 77), l + QUIET10, -25, .4, 'lamps', -7, None, 'one of her lamps touches another')
# ------------------------------------------------------------------------------------------------ quiet
def K7():
    a, d, z = on('K7'), Q('dawn_on_her'), off('K7'); n = N(2.6); note(choir((62, 66, 69), 4.4, 1.4, 1.6), d, -22.5, 0, 'far', -6, 'dawn_on_her', 'it gets light: the sun\'s chord, whole, for the first and only time'); note(choir((50, 57), z - a + 1., 1.8, 1.5), a + .6, -25, 0, 'far', -6)
    for j, u in enumerate((1.2, 3.9, 6.2)): hit(tok(1050 + j, (81, 86, 78)[j], .8), a + u, -28, (-.5, .3, .6)[j], 'far', -3, what='her lamps, far apart. One is still burning' if j == 0 else None)
    for j, m in enumerate((86, 81, 78, 74, 90)): note(K.star(m, 2.6, 1055 + j), d + .5 + .45 * j, -29, -.5 + .25 * j, 'far', -2, None, 'the light in every bead' if j == 0 else None)
def K8():
    a, z = on('K8'), off('K8'); note(bell(50, 5.), a + 4.0, -23, 0, 'far', -3, None, 'one bell, when one sees the station: small, still, dark'); note(ray(2, a + 4.4, z - a - 4.4, 1.2, 0.), a + 4.4, -38, .4, None, 0, None, 'and a white star going away: the straight tone, very small')
# ------------------------------------------------------------------------------------------------ the tunnel
def S1():
    a, s, z = on('S1'), Q('scanned'), off('S1'); note(bell(50, 5), a + .3, -23, .1, 'tunnel', -6); hit(K.clink(1061, 420, .9, .5), a + 1.4, -27, .1, 'tunnel', -5, what='the lost box, turning')
    for j in range(12): T = s - .9 + .1 * j; hit(ui(81 + (j % 3), .05), T, -26 + .4 * j, -.6 + .06 * j, 'tunnel', -9, 'scanned' if j > 8 else None, 'thin light goes over it, line by line' if j == 0 else None)
    note(K.tank(50, z - s + .2, 1) + .4 * K.tank(62, z - s + .2, 2), s, -17, .1, 'tunnel', -9, 'scanned', 'and it answers, as things do: it hums D', sharp=True)
def A9():
    a, f, w, z = on('A9'), Q('found'), Q('wipes_bead'), off('A9')
    for j, T in enumerate((a + .3, f - .5)): n = N(.8); t = np.arange(n) / SR; hit(soft(np.sin(TAU * 440 * t) * np.exp(-t / .22) * np.clip(t / .006, 0, 1)), T, -25, -.1, 'far', -5, what='the screen looks round' if j == 0 else None)
    for j, u in enumerate(BLINK9): q = j == len(BLINK9) - 1; x = ui(69, .10 if not q else w - f - u); hit(x, f + u, -17 + .5 * q, .05, 'lamps', -12, 'found' if j == 0 else None, 'a crossed box: it blinks, A, A' if j == 0 else 'and stays' if q else None)
    hit(bead(1070, 700, 1.3, .7), f + LAND9, -19, .1, 'lamps', -10, None, 'a drop comes down on the glass, just there'); x = K.bowed(88, .5, 1071, .3)[:, 0] * np.sin(np.pi * np.arange(N(.5)) / N(.5)); hit(x + .6 * slide_(.5, 1072, 700, 2600), w, -19, .1, 'lamps', -13, 'wipes_bead', 'a finger wipes it off: glass'); glass3(f + LAND9 + .35, .5, -21, what='her three notes: there it is', dur=2.8)
def A10():
    a, m, h, g, z = on('A10'), Q('mask_on'), Q('hook_up'), Q('goes'), off('A10'); hit(K.seat_mask(1080), m, -16, 0, 'lamps', -15, 'mask_on', 'a mask, over nose and mouth'); t = m + .5; j = 0
    while t < z - .5: voice(breath(1.5, .55, 1081 + j, soft=.2, body=.6), t, -23, 0, 'hull', -18, None, 'and now she breathes like that other one' if j == 0 else None); t += 1.5; j += 1
    hit(K.clink(1085, 1500, .2, .5), a + 1.95, -22, .1, 'hull', -10, what='a line, clipped on'); hit(hook(1086, 3.2, 1.), h, -15.5, 0, 'lamps', -8, 'hook_up', 'a big empty hook, lifted into the light: D, the hook of the first picture'); creak(h + .45, 1087, -24, 0, 'lamps')
    hit(door(1088, g - h - 1.0, 1.6), h + .95, -16, 0, 'hull', -9, None, 'the outer door'); hit(K.puff(1089, .6), g - .05, -17, 0, 'tunnel', -10, 'goes', 'she steps off'); hit(reel(z - g, 1090), g + .05, -20, .1, 'hull', -11, 'goes', 'and the line runs out after her'); note(choir((38, 45, 53), z - g + .2, .5, .2), g, -20, 0, 'tunnel', -8)
# ------------------------------------------------------------------------------------------------ the ship
def D10():
    a, s, e, z = on('D10'), Q('steps_in'), Q('seat'), off('D10'); 
    w = WALK10; u = np.arange(0., e - s + 1.5, .002) + s + w['go']; v = w['far'] * np.interp(smooth_(u, ((s + w['go'], 0.), (s + w['go'] + w['on'], 1.), (e + w['slow'], 2.), (e + w['stop'], 3.))), (0, 1, 2, 3), (0., w['u'], w['v'], 1.)); k = np.floor(v / w['step'] + 1e-6)
    for j, i in enumerate(np.flatnonzero(np.diff(k) > 0)):
        t = u[i + 1]; near = v[i + 1] / w['far']; hit(filt(K.boot(1101 + j, 'stone', .55 + .3 * near), None, 1300 + 2200 * near, 1), t, -27 + 5 * near, (.3 - .3 * near) * (-1) ** j, 'nave', -5 - 4 * near, 'steps_in' if abs(t - s) < .4 else None, 'somebody walks in here, for the first time in a very long while: from far off, and nearer' if j == 0 else None)
    note(harp(50, 3.6), s, -20, 0, 'nave', -7, 'steps_in', 'the lamp first: the harp', sharp=True)
    for j, (m, u) in enumerate(((57, 1.05), (62, 2.1), (64, 3.1), (57, 3.9))): note(harp(m, 3.4), s + u, -20.5, 0, 'nave', -7)
    for j, u in enumerate((.9, 2.0, 2.9, 3.7)): hit(stone(old_scale(2 + 2 * j), 1.8, 1110 + j, .3), s + u, -25, (-.5, .5, -.3, .3)[j], 'nave', -8, what='ribs, as the light passes them' if j == 0 else None)
    hit(K.hinge(1115, .5, 240), s + 2.4, -27, -.3, 'nave', -8, what='horn, or wood: it gives a little'); note(sung(45, z - e + .1, 1116, .6, .3), e, -20, 0, 'nave', -8, 'seat', 'a seat, for somebody not quite our shape'); note(harp(69, 3.4), e, -20, 0, 'nave', -7, 'seat', sharp=True); hit(K.dust(1., 1117, 40), e + .4, -30, .1, 'nave', -9)
def D11():
    a, h, z = on('D11'), Q('hello_ship'), off('D11'); voice(breath(1.35, .5, 1120, soft=.3, catch=[(.9, .3, 0.)]), a + .10, -25, 0, 'nave', -13, None, 'very quiet. A breath, and it is held'); creak(a + .45, 1121, -28, .1, 'nave', 'the lamp is lifted, because that is what one does where they come from'); hit(K.clink(1122, 1180, .05, .6), h + HOOD11, -27, .05, 'nave', -11, what='and covered')
    for j, ((b, e), m) in enumerate(zip(GREET, HELLO)): d = (e - b); x = harp(m, 3.6 if j == 2 else .9); n = len(x); t = np.arange(n) / SR; x = x * np.where(t < d, 1, np.exp(-(t - d) / (.10 if j < 2 else .9))); note(x + .35 * np.pad(harp(m - 12, .8 if j < 2 else 3.), (0, max(0, n - N(.8 if j < 2 else 3.))))[:n] * np.where(t < d, 1, np.exp(-(t - d) / (.10 if j < 2 else .9))), h + b, -15.5, .05, 'nave', -8, 'hello_ship' if j == 0 else None, ('and they say it, on the harp: short', 'short', 'long. It is the first time in this film that it is said to the end')[j], sharp=j == 0); hit(K.clink(1125 + j, 1500, .06, .6), h + b, -29, .05, 'nave', -12); hit(K.clink(1128 + j, 1250, .05, .7), h + e, -31, .05, 'nave', -12)
    voice(breath(1.9, .4, 1130, soft=.6, sigh=.3), h + GREET[2][1] + .9, -30, 0, 'nave', -14, None, 'they wait. Nothing')
def D12():
    """the answer: the same three, two octaves down, in stone, along the teeth. The two short ones at the pace at which they were said; and the long one is all of it"""
    t, z = Q('answers'), off('D12'); end = off('END') if has('END') else z; sev = [j for j in TOOTH if j < 8]
    for k in (0, 1):
        T = t + GREET[k][0]; d = GREET[k][1] - GREET[k][0]
        for m, g in ((45, -17), (57, -17), (69, -19.5)): hit(stone(m, .62, 1140 + m + k, .8) * line(N(.62), (0, 1), (d, .8), (d + .14, 0), (.62, 0)), T, g, -.4, 'far', -13, 'answers' if k == 0 else None, ('the first seven stones light up, all together. A, two octaves down: short' if k == 0 else 'short') if m == 45 else None)
        for m, g in ((45, -19), (57, -20)): note(sung(m, d + .06, 1144 + k + m, .02, .06), T, g, -.4, 'far', -14, 'answers' if k == 0 else None)
        for i, j in enumerate(sev): hit(stone((57, 64, 69, 72, 76, 81, 84)[i], .4, 1150 + j, .4), T + .016 * i, -25, -.6 + .05 * j, 'far', -8)
    T = t + GREET[2][0]; low(boom(1160, 6., hz(26), .1), T, -14, 0, 'far', -9, what='LONG: D, and the light goes all the way round, from the heel to the broken tip')
    for m, g in ((38, -15.5), (50, -14), (62, -14), (74, -17.5)): hit(stone(m, 3.5, 1161 + m, .7), T, g, -.3, 'far', -8)
    F_ = [(t + a, m) for a, m in FRONT12]
    for i, (j, m) in enumerate(TOOTH.items()): v = j / 22.; hit(stone(old_scale(j), 3., 1170 + j, .7), lit(m + 1., *F_), -17.5 - .10 * j, -.6 + 1.2 * v, 'far', -7, what='tooth after tooth: the whole scale' if i == 0 else None)
    for i, (j, m) in enumerate(GONE.items()): v = j / 22.; note(harp(old_scale(j), 3.4), lit(m + 1., *F_), -16 - .2 * i, -.6 + 1.2 * v, 'far', -7, None, 'and where a tooth is missing the harp plays its note. There is somebody in it now, and nothing is missing' if i == 0 else None, sharp=True)
    L = end - T; n = N(L); o0, o1 = t + OUT12[0] - T, t + OUT12[1] - T; e = line(n, (0, 0), (.5, .75), (F_[-1][0] - T, 1.), (o0, .82), (o1, .16), (L - .6, .04), (L, 0)); P = lambda x: x[:n] * e[:, None]
    note(P(sung(38, L + .1, 1200, .2, .2)), T, -18, 0, 'far', -9, None, 'it stays, and lights the hall; and goes out, slowly'); note(P(sung(50, L + .1, 1201, .2, .2)), T, -18, -.1, 'far', -9); note(P(choir((50, 57, 62, 69, 74), L + .1, .6, .2)), T + .1, -15.5, 0, 'far', -7, None, 'the choir: D and A, nothing else'); note(harp(74, 4.), F_[-1][0] + .25, -17.5, .2, 'far', -6, None, 'last of all, inside it, the harp: D', sharp=True)
def END():
    a, z = on('END'), off('END'); note(harp(74, 2.4), a + .9 + 16 * .045, -24, 0, 'far', -5, None, 'the strip is finished: the last note of the hello')
    for k in range(16): hit(snick(1210 + k, 1500 + 30 * k, .006, .2), a + .9 + .045 * k, -36, -.3 + .04 * k, None, 0, None, 'sixteen small ticks' if k == 0 else None)
# ------------------------------------------------------------------------------------------------ what has to be nothing
def quiet():
    """(from, to, how it goes out, how it comes back, name): the silences. check.py measures them"""
    o = []
    if has('Y7'): o.append((Q('stopped') + .03, on('R5') + .004 if has('R5') else off('Y7'), .05, .004, 'the dock has stopped'))
    if has('R10'): o.append((Q('last_line') + .115, Q('last_line') + QUIET10 - .002, .015, .002, 'where the long one would have been'))
    if has('P8', 'D5'): o.append((on('D5'), Q('comes_to') - .10, .004, .03, 'it is all scratched out'))
    if has('A7'): o.append((on('A7'), Q2('break') - .0012, .004, .0008, 'before it breaks')); o.append((Q2('break') + CRACK7, Q2('break') + CRACK7 + 1 / 3. + .08, .002, .08, 'after it has broken'))
    if has('Y5'): o.append((Q('out4') + .16, off('Y5'), .12, .004, 'nothing here'))
    if has('X7', 'X8'): o.append((on('X8') - .0008, Q('runs_on') - .002, .0008, .002, 'the string that is not heard'))
    if has('D12'): o.append((Q('answers') - .60, Q('answers') - .0015, .35, .001, 'before the ship answers'))
    return o
def cuts():
    """where whatever still rings in a room is ended"""
    o = [on(i) for i in ('B1', 'S0', 'A1', 'Y3', 'D0' if has('D0') else 'D1', 'F4', 'Y5', 'D8', 'X1', 'R3', 'S1', 'D10', 'X8', 'A7', 'A6', 'W1') if i in HAVE]
    for i, j in (('P1', 0), ('P2', 0), ('P4', 0), ('P5', 0)): o += [on(i)] if i in HAVE else []
    for i in ('D3', 'D4'): o += [s[3] for s in C.uses(i)[1:]] if i in HAVE else []
    o += [on('D4')] if has('D4') else []; o += [q[0] for q in quiet()]; o += [Q('jolt') - .003] if has('R5') else []; o += [Q('last_line') - .001] if has('R10') else []; o += [Q('gaps_seen')] if False else []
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
    bullet(); t1 = time.time(); D.cuts = cuts(); D.rooms(); gc.collect(); D.flat(27.)
    for a, b, o, i, _ in quiet():
        if b > a: D.gate(a, b, o, i)
    x, G = master(); n = int(round(C.TOTAL * SR)); f = N(.4); x[-f:] *= np.cos(np.linspace(0, np.pi / 2, f))[:, None].astype(np.float32); x[:N(.004)] *= np.linspace(0, 1, N(.004))[:, None].astype(np.float32)
    assert len(x) == n, (len(x), n); OUT.mkdir(parents=True, exist_ok=True); write(OUT / 'mix.tmp.wav', x); (OUT / 'mix.tmp.wav').replace(OUT / 'mix.wav')
    import pickle, resource; pickle.dump(dict(marks={c: [(a, x_[:len(G) - a] * G[a:a + len(x_), None]) for a, x_ in v if a < len(G)] for c, v in D.mark.items()}, log=[tuple(l) for l in D.log], all=D.all, total=C.TOTAL), open(OUT / 'marks.pkl', 'wb'))
    print('held back by their peaks: ' + '; '.join('%s %.1f %s -%.0f dB' % (*C.shot_at(min(t, C.TOTAL - .01)), w[:34], d) for d, t, w in sorted(D.short)[::-1][:24]) + ' .. %d in all' % len(D.short)); print(OUT / 'mix.wav', '%.3f s (film %.3f), %.1f LUFS, true peak %.1f dBTP; %d sounds; %.0f s to make them, %.0f s in all, %.1f GB at most' % (n / SR, C.TOTAL, integrated(energy(x)), 20 * np.log10(peaks(x).max()), len(D.all), t1 - t0, time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6))
if __name__ == '__main__': main()
