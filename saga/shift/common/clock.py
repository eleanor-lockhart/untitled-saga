"""The one clock. Every time in the film is here; nobody writes a time anywhere else.

Draft 2 cuts away and comes back, so a SHOT (something a builder draws, counted from its own second 0) and the CUT (which pieces of which shots, in what order) are now two lists.
A shot may be longer than what is used of it, may be used twice, and may be left and come back to. Builders think only about their shot. The director moves the cut.

    LEN[id] -> how long the shot runs        cue(name) -> seconds into its own shot        cue_T(name) -> second of the film
    T(id, t) -> second of the film at which second t of the shot is seen (its first use; if t is not used, the next cut after it)
    at(id) -> second of the film the shot begins (for a shot that is cut up: where its second 0 would be, reckoned from its first piece; use T for anything in it)
    SEGS -> the cut: rows of (shot, from, to, second of the film, name)        uses(id) -> its rows
    lung(id, t) -> 0 empty .. 1 full: how full their lungs are at second t of the shot (the sound of the breath uses the same table)
    greet(t) -> 0..1: the yard's hello, in light: short, short, long. t is seconds since it began; it lasts 2.1 s"""
import math
FPS = 24
#  id   seconds  folder      what the viewer knows at the end of it
SHOTS = [
 ('W1', 10.0, 'window',   'somebody tall and masked, alone, waiting for the sun to go so that they can see the stars'),
 ('W2',  8.6, 'window',   'who they are; that something they remember will not leave them alone'),
 ('M1',  2.0, 'mind',     'long ago: a woman in an orange coat puts their mask on for them, kindly'),
 ('M2',  1.2, 'mind',     'a black glove comes down on an orange shoulder, and grips'),
 ('M3',  2.0, 'mind',     'the same moment again, and he was behind her all the time'),
 ('M4',  1.6, 'host',     'the three of them together: his hand is on her, hers is on the child'),
 ('M5',  2.4, 'host',     'the same, from further off: behind them stands an army without faces'),
 ('W4',  4.0, 'hands',    'the shift is starting; they go; the mark of their hand stays on the glass a moment'),
 ('L1',  8.0, 'lamps',    'everybody here takes a lamp to work; the room gets darker with each one that goes; this one stands still'),
 ('L2',  8.0, 'lamps',    'the keeper of the lamps says hello in light, and holds on to theirs a second too long, because something is wrong'),
 ('L3',  6.0, 'lamps',    'they know how to answer. They start to; the glove closes; they do not'),
 ('Y1',  8.0, 'yard',     'the small lamp goes into the big one on the tug: it is the same light'),
 ('Y2',  3.0, 'cab',      'this handle opens and shuts the lamp: up is light'),
 ('Y3',  9.0, 'yard',     'the work: one light going down the rows, touching one thing after another'),
 ('Y4',  5.5, 'yard',     'they take a cage of three tanks; when the hands close, three lights come on in it'),
 ('Y5',  9.5, 'yard',     'there is a hole in the stars, and they are going into it'),
 ('T1', 10.0, 'tunnel',   'no stars. One lamp; a wall; another ring behind it, and another; it goes down for ever'),
 ('T2',  8.5, 'tunnel',   'how big it is, how small they are; it is beautiful; something has marked the wall'),
 ('T3',  7.0, 'cab',      'they are falling asleep at the wheel'),
 ('M6',  1.0, 'mind',     'her eyes were kind; now there is a white sun in each, with a black hat in it'),
 ('V1',  8.0, 'vision',   'the rings have become ribs under a night sky, and at the end of them somebody is keeping a lamp'),
 ('V2',  6.0, 'vision',   'whoever that is puts out her own light, with her own hand'),
 ('V3',  6.0, 'vision',   'and looks at them'),
 ('H1',  3.0, 'cab',      'awake. The light is the wrong colour'),
 ('H2',  8.0, 'tunnel',   'they have come too far down. There were three lights on the load; there are two'),
 ('H3',  7.0, 'lamprey',  'one of the rings of the wall is moving'),
 ('H4',  5.0, 'lamprey',  'that is not the way out, that is a mouth'),
 ('H5',  8.0, 'tunnel',   'they run, and it keeps up'),
 ('H6',  4.0, 'cab',      'it wants the light. They do what she did'),
 ('H7', 10.0, 'lamprey',  'it is still here, it is looking, and the load is still shining'),
 ('H8',  6.0, 'lamprey',  'they let go of what it can see; it takes that'),
 ('C1',  3.6, 'cab',      'it has found them anyway. No more hiding: light, and run'),
 ('C2',  3.2, 'lamprey',  'they go, all at once, and it comes after them'),
 ('C3',  6.0, 'tunnel',   'the tug is quick without its load: it threads broken rings, and the thing goes straight through them'),
 ('C4',  3.2, 'lamprey',  'it nearly has them. Something tears. They are spinning'),
 ('K1',  2.4, 'derelict', 'and then there is a wall where no wall can be, flat, pale and without an end'),
 ('K2',  3.6, 'derelict', 'they come down on it and slide, on their belly, in a storm of sparks'),
 ('K3',  1.0, 'cab',      'inside: thrown about; and they see what is ahead'),
 ('K4',  2.2, 'derelict', 'the wall folds, and they go into the fold'),
 ('K5',  7.0, 'lamprey',  'it has followed them to the edge of that pale thing. When it leans in, the pale thing draws its lights out of it, one by one, and keeps them: it is afraid of it, and goes away dark'),
 ('D3',  4.6, 'cab',      'the seat is empty; it spits sparks; boots on the roof; the lamp is what they take'),
 ('D4',  7.0, 'derelict', 'they step off; behind them the tug dies, one window and then the other'),
 ('D6',  9.8, 'window',   'the same hand flat on a different wall; and it comes, all of it'),
 ('P1',  1.0, 'vision',   'the same hand, the same face, on another world: hers'),
 ('F1',  2.0, 'found',    'somebody keeps one lamp under the ribs of something enormous'),
 ('F2',  2.4, 'found',    'something white is looking for her'),
 ('F3',  1.5, 'found',    'she has seen it'),
 ('P2',  2.0, 'host',     'it is him; and that is what the army is for'),
 ('F4',  2.0, 'found',    'she puts out her own lamp, to hide'),
 ('F5',  1.4, 'found',    'dark; only her eyes'),
 ('P3',  4.4, 'vision',   'seven white lamps go by her in a row, and stop'),
 ('F6',  1.3, 'found',    'and the light finds her anyway'),
 ('P4',  1.4, 'mind',     'the hand on the handle of that light is their mother\'s'),
 ('F7',  3.3, 'found',    'she turns, and looks it in the eye, and it goes out'),
 ('F8',  2.4, 'found',    'what was looking for her falls out of the sky'),
 ('F9',  3.8, 'found',    'her lamp comes back; and one by one, along the edge of the world, others answer'),
 ('D7', 14.0, 'derelict', 'how big it is; that nobody made it for people; they say hello at last'),
 ('V4',  2.4, 'vision',   'the end of the word arrives in another world, on her'),
 ('D8',  9.0, 'lamps',    'every lamp has come home but one, and somebody has noticed'),
 ('END', 4.0, 'end',      'the strip of sixteen'),
]
ID = [s[0] for s in SHOTS]; LEN = {s[0]: s[1] for s in SHOTS}; OWNER = {s[0]: s[2] for s in SHOTS}; KNOWS = {s[0]: s[3] for s in SHOTS}
# ------------------------------------------------------------------ the cut: (shot, from, to). None: from its beginning, to its end
CUT = [
 ('W1', None, None),
 ('W2', 0., 3.0), ('M1', .20, 1.0), ('W2', 3.0, 4.25), ('M2', .12, .54), ('W2', 4.25, 5.17), ('M3', .10, 1.20), ('W2', 5.17, 6.4), ('M4', .20, 1.05), ('M5', 0., 1.40), ('W2', 6.4, 8.6),
 ('W4', None, None), ('L1', None, None), ('L2', None, None), ('L3', 0., 2.46), ('M2', .66, 1.08), ('L3', 2.46, None),
 ('Y1', None, None), ('Y2', None, None), ('Y3', None, None), ('Y4', None, None), ('Y5', None, None),
 ('T1', None, 8.92), ('T2', .42, 6.58), ('T3', 0., 2.5), ('M6', .15, .70), ('T3', 2.5, None), ('V1', 0., 3.25), ('V2', 3.0, 4.10), ('V3', 2.7, 3.80),
 ('H1', None, None), ('H2', 1.25, None), ('H3', 1.0, None), ('H4', .5, None), ('H5', 0., 7.5), ('H6', 0., 2.35), ('V2', 3.1, 3.60), ('H6', 2.35, None), ('H7', .5, 9.75), ('H8', None, None),
 ('C1', None, None), ('C2', None, None), ('C3', None, None), ('C4', None, None),
 ('K1', None, None), ('K2', None, None), ('K3', .125, None), ('M1', .55, .95), ('K4', None, None), ('K5', None, None),
 ('D3', None, None), ('D4', None, None),
 ('D6', 0., 4.6), ('P1', .20, .75), ('D6', 4.6, 5.5), ('F1', .1, 1.8), ('F2', .3, 1.9), ('F3', .2, 1.3), ('P2', .2, 1.25), ('D6', 5.5, 6.17), ('F4', .2, 1.7), ('F5', .1, 1.0), ('P3', .4, 3.2),
 ('P4', .15, 1.25), ('F6', .1, 1.0), ('F7', .3, 2.9), ('D6', 6.17, 6.75), ('F9', None, None), ('D6', 6.75, None),
 ('D7', .8, 10.1), ('V4', None, 1.8), ('D7', 11.5, None), ('D8', None, None), ('END', None, None),
]
def _segs():
    out = []; n = 0; seen = {}
    for i, a, b in CUT:
        a, b = round((a or 0.) * FPS), round((LEN[i] if b is None else b) * FPS); seen[i] = seen.get(i, 0) + 1; many = sum(c[0] == i for c in CUT) > 1
        out.append((i, a / FPS, b / FPS, n / FPS, f'{i}.{seen[i]}' if many else i)); n += b - a
    return out, n / FPS
SEGS, TOTAL = _segs()
def uses(i): return [s for s in SEGS if s[0] == i]
def at(i): s = uses(i)[0]; return s[3] - s[1]
def T(i, t):
    """second of the film at which second t of shot i is seen"""
    u = uses(i)
    for _, a, b, x, _ in u:
        if a - 1e-6 <= t < b - 1e-6: return x + t - a
    later = [x for _, a, b, x, _ in u if a > t]
    return min(later) if later else u[-1][3] + u[-1][2] - u[-1][1]
def shot_at(x):
    """second x of the film -> (shot, second of the shot)"""
    for i, a, b, s, _ in SEGS:
        if x < s + b - a - 1e-9: return i, a + x - s
    return 'END', LEN['END']
# name: (shot, second in the shot). Picture and sound both read these. If one has to move, move it HERE and say so.
CUES = {
 'light_up': ('W1', .3), 'sun_gone': ('W1', 4.0), 'first_star': ('W1', 4.8), 'stars_full': ('W1', 9.0), 'head_lifts': ('W1', 6.6),
 'lids': ('W2', 2.6), 'softens': ('W2', 3.1), 'flinch': ('W2', 4.3), 'squeeze': ('W2', 5.65), 'opens_again': ('W2', 6.75),     # what each memory does to them: a slow blink; tenderness; a start; eyes shut tight; and the shift is about to begin
 'mask_on': ('M1', .60), 'glove': ('M2', .32), 'glove_grips': ('M2', .84), 'red_eyes': ('M3', .55), 'child_looks': ('M4', .50), 'host_lamps': ('M5', .45), 'suns': ('M6', .32),
 'shift_light': ('W4', .7), 'shift_light2': ('W4', 2.0), 'hand_leaves': ('W4', 1.6),
 'take1': ('L1', .8), 'take2': ('L1', 1.7), 'take3': ('L1', 2.5), 'take4': ('L1', 3.4), 'take5': ('L1', 4.3), 'take6': ('L1', 5.2), 'last_one': ('L1', 6.2),
 'both_hold': ('L2', 2.6), 'keeper_hello': ('L2', 3.6), 'lets_go': ('L2', 6.8),
 'hood_down': ('L3', 1.3), 'half_word': ('L3', 1.95), 'hood_stops': ('L3', 2.21), 'hood_up': ('L3', 3.0), 'turns_away': ('L3', 3.7), 'keeper_dims': ('L3', 5.0),   # they begin to answer: shut (1.3 to 1.55), one short (half_word, .26 s), shut again; where the second short belongs, the film cuts to the glove; hood_up is slow, and is not a word
 'lamp_in': ('Y1', 5.2), 'handle_up': ('Y2', 1.0), 'hood_open': ('Y2', 1.4),
 'worker_lit': ('Y3', 3.9), 'worker_hello': ('Y3', 4.35), 'beam_leaves': ('Y3', 5.7),   # somebody at work out there says the yard's hello (greet) to the light that has found them; the light moves on before they have finished the long one
 'grip': ('Y4', 2.6), 'tank1': ('Y4', 3.3), 'tank2': ('Y4', 3.8), 'tank3': ('Y4', 4.3), 'last_star': ('Y5', 8.8),
 'ring1': ('T1', 1.7), 'rings_all': ('T1', 7.6), 'eyes_shut': ('T3', 5.2),
 'her_hand': ('V2', 2.6), 'her_dark': ('V2', 4.0), 'her_eyes': ('V3', 1.4), 'sees_them': ('V3', 3.0),
 'awake': ('H1', .25), 'tank_dies': ('H2', 4.0), 'ring_moves': ('H3', 2.2), 'pores': ('H3', 4.4), 'mouth': ('H4', 1.8), 'veer': ('H4', 4.0),
 'grab': ('H6', 1.8), 'handle_down': ('H6', 2.8), 'dark': ('H6', 3.1), 'stops': ('H7', 6.0), 'turns_back': ('H7', 7.6), 'grip_opens': ('H8', .8), 'swallow': ('H8', 4.2),
 'blue_in_lens': ('C1', .5), 'looks_at_it': ('C1', 1.5), 'handle_up2': ('C1', 2.3), 'throttle': ('C1', 2.75),
 'lamp_blazes': ('C2', .10), 'engines': ('C2', .60), 'gone_by': ('C2', 1.6),
 'dodge1': ('C3', 1.1), 'smash1': ('C3', 1.9), 'dodge2': ('C3', 2.6), 'lunge': ('C3', 3.4), 'dodge3': ('C3', 4.2), 'smash2': ('C3', 5.0),
 'jaws': ('C4', 1.5), 'tears': ('C4', 1.65), 'spin': ('C4', 1.8),
 'finds_it': ('K1', .9), 'touch': ('K2', .30), 'bounce': ('K2', .85), 'down_again': ('K2', 1.30), 'arm_off': ('K2', 2.35), 'sees_fold': ('K3', .45), 'slam': ('K4', .55), 'light_out': ('K4', 1.45),
 'comes_up': ('K5', .8), 'stops_short': ('K5', 2.4), 'flinches': ('K5', 3.1), 'tries_again': ('K5', 4.0), 'goes_away': ('K5', 5.45),
 'spit1': ('D3', .35), 'spit2': ('D3', 1.75), 'spit3': ('D3', 4.0), 'steps_on_roof': ('D3', .9), 'lamp_lifted': ('D3', 2.7),
 'steps_off': ('D4', 1.2), 'window1': ('D4', 4.2), 'windows_out': ('D4', 5.2),
 'palm': ('D6', 4.0), 'widens': ('D6', 4.6), 'knows_him': ('D6', 5.5), 'holds': ('D6', 6.2), 'eyes_close': ('D6', 6.8), 'eyes_open': ('D6', 8.0), 'looks_down': ('D6', 8.7),
 'staff': ('P2', .50), 'row_stops': ('P3', 2.3), 'one_turns': ('P3', 2.8), 'her_handle': ('P4', .45),
 'far_hello': ('D7', 9.2), 'long_lands': ('V4', .12), 'eyes_find': ('V4', .55), 'keeper_asks': ('D8', 3.2), 'cut_black': ('D8', 8.2),
}
def cue(n): return CUES[n][1]
def cue_T(n): return T(*CUES[n])
GREET = ((0., .26), (.50, .76), (1.02, 2.0))
def greet(t):
    v = 0.
    for a, b in GREET: v = max(v, min(1., max(0., (t - a) / .05 + .5)) * min(1., max(0., (b - t) / .05 + .5)))
    return v
# how they breathe: from shot, from second, seconds a breath, depth 0..1. Depth 0 is held.
BREATH = [('W1', 0., 4.6, .55), ('W2', 0., 4.2, .55), ('W2', 3.0, 3.0, .45), ('W2', 4.3, 0, 0), ('W2', 5.65, 2.2, .9), ('W2', 6.6, 2.8, 1.), ('W4', 0., 4.2, .6), ('L1', 0., 4.0, .5), ('L3', 1.3, 0, 0), ('L3', 3.0, 4.2, .8), ('Y1', 0., 4.0, .5), ('Y5', 0., 4.6, .5), ('T1', 0., 5.0, .5), ('T2', 0., 5.6, .5),
          ('T3', 0., 6.4, .4), ('V1', 0., 0, 0), ('H1', .25, 1.5, 1.), ('H2', 0., 2.0, .8), ('H3', 0., 2.6, .6), ('H4', 0., 1.6, .9), ('H5', 0., 1.15, 1.), ('H6', 0., 1.2, 1.), ('H6', 3.1, 0, 0), ('C1', 2.3, 1.0, 1.), ('C2', 0., 1.1, 1.), ('C3', 0., 1.0, 1.), ('C4', 1.65, .8, 1.), ('K1', .9, 0, 0),
          ('K3', 0., .7, 1.), ('K3', .7, 0, 0), ('K5', 3.0, 3.4, .35), ('D3', .5, 2.2, .7), ('D4', 0., 2.6, .7), ('D6', 0., 3.6, .7), ('D6', 4.6, 0, 0), ('D6', 7.6, 3.0, 1.), ('D7', .8, 4.6, .5), ('V4', 0., 0, 0), ('D7', 11.6, 3.0, .35), ('D8', 0., 0, 0)]
def breaths():
    """every breath in the film: (second it begins, how long, how deep). The first four tenths of one is the breath in"""
    out = []; R = sorted((T(s, t), p, d) for s, t, p, d in BREATH) + [(TOTAL, 0, 0)]
    for (a, p, d), (b, _, _) in zip(R, R[1:]):
        if d <= 0 or b - a < .3: continue
        n = max(1, round((b - a) / p)); q = (b - a) / n; out += [(a + k * q, q, d) for k in range(n)]
    return out
_B = breaths()
def lung(i, t):
    x = T(i, t)
    for a, p, d in _B:
        if a <= x < a + p:
            u = (x - a) / p; v = u / .4 if u < .4 else 1 - (u - .4) / .6; return d * v * v * (3 - 2 * v)
    return 0.
# frames that have to match each other: x as a fraction of W, y of H, size of W
LENS = (.58, .42, .085)          # the lit lens (centre, radius) in T3 and in H1 (one camera). V1 starts as a disc of rings exactly here and grows. In V3 her screen-right eye is at the same point
FACE, PALM = (.36, .46), (.77, .47)   # W2, D6 and P1: the middle of the face, the middle of the palm
SUN = (.50, .36, .17)            # M4 and P2: the white disc behind his head (centre; radius as a share of W). M5 is the same axis from further back
if __name__ == '__main__':
    for i, a, b, x, n in SEGS: print('%-5s %7.2f  %5.2f  (%s %.2f to %.2f)  %-9s %s' % (n, x, b - a, i, a, b, OWNER[i], KNOWS[i]))
    print('total %.2f s, %d:%05.2f, %d frames, %d cuts' % (TOTAL, TOTAL // 60, TOTAL % 60, round(TOTAL * FPS), len(SEGS) - 1))
    unused = [i for i in ID if not uses(i)]; print('not in the cut:', unused or 'none')
