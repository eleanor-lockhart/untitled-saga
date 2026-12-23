"""What every part of the score shares: the clock, the notes, the desk, and a few ways of asking when."""
import sys, pathlib, ast
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / 'common'), str(HERE)]
import numpy as np
import clock as C, kit as K
from kit import V, SR, N, tt, db, hz, filt, line, wander, rms1, peak1, fade, pan2, st, white, rng, TAU
from breath import breath
OUT = K.ROOT / 'out/shift/sound'; A, Q = C.at, C.cue_T; D = K.Desk(C.TOTAL); put = D.put; FR = 1 / C.FPS
HELLO = (69, 69, 74)                                    # A A D. Also the second and third notes of her lamp's figure
FIGURE = (62, 69, 74, 72, 69)                           # her lamp, in Found: D A D C A. The light plays it on the containers in Y3, five times as slow, before anybody has met her
TAKES = (84, 83, 81, 79, 77, 76)                        # C B A G F E: the next one down is D, and it is theirs
OURS = 74
TANKS = (62, 66, 69)                                    # D, F sharp, A. The F sharp dies, and what is left is hollow
PORES = (86, 84, 82, 80, 78, 76, 74)                    # seven even steps down an octave: no key at all
HOLE = (86, 93)                                         # the ring round the mouth of the tunnel
HUM = 57                                                # their mother hums an A, low. It is the A in the middle of the organ's chord (D D A E flat), and the A the hello begins on
_P = {s[4]: s for s in C.SEGS}
def on(name): return _P[name][3]                        # the second of the film at which this piece of the cut comes up; names are as clock.py prints them (M1.1, W2.3, H6)
def off(name): s = _P[name]; return s[3] + s[2] - s[1]
def within(name, t): s = _P[name]; return s[3] + t - s[1]   # and at which second t of its shot is seen, in this use of it (or would be, just outside it)
def end(i): u = C.uses(i)[-1]; return u[3] + u[2] - u[1]
def seen(path, name, was):
    """something a picture keeps to itself, and the clock has no name for (when a crease goes by, when the tail comes down): read from the builder's file as it stands. was: what it was when I looked; it is used if the name is gone"""
    import re
    try: v = ast.literal_eval(re.search(rf'\b{name} = (\([-\d., ]+\)|-?[\d.]+)', (HERE.parent / path).read_text())[1])
    except Exception: v = None
    if type(v) is not type(was): print(f'{path}: there is no {name} any more; I go on with {was}'); return was
    if v != was: print(f'{path}: {name} is {v} now (it was {was})')
    return v
_FOUND = next(ast.literal_eval(n.value) for n in ast.parse((HERE.parent / 'found/film.py').read_text()).body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'TIME')
def found(i, x): a = np.array(_FOUND[i]); return within(i, float(np.interp(x, a[:, 1], a[:, 0])))   # when second x of Found is seen, in shot i (found/film.py squeezes time, and says how)
def to(x, T, T1, a=.0015, b=.004): return fade(x[:max(1, N(T1 - T))], a, b)                          # cut off dead at T1
def loud(x, L, room=None, send=-12.): """x with its room, scaled so that its loudest 400 ms are L LUFS in the finished mix"""; y = roomed(x, room, send) if room else (x if x.ndim == 2 else st(x)); return y * db(L - D.out - K.top400(y))
def roomed(x, room, send=-12.):
    from scipy import signal; x = x if x.ndim == 2 else st(x); h = K.space(room); y = np.zeros((len(x) + len(h) - 1, 2)); y[:len(x)] = x; return y + db(send) * np.c_[signal.oaconvolve(x[:, 0], h[:, 0]), signal.oaconvolve(x[:, 1], h[:, 1])]
def mains(n, a=.01, r=.01): t = np.arange(n) / SR; return sum(np.sin(TAU * 60 * k * t) / k for k in (1, 2, 3, 5, 7, 9)) * V.env(n, a, r)
def organ(T, d, g, p, a, r, what, cue, room='nave', send=-6, move=None, lid=None):
    """what comes looking: the chord of Found and mains hum. Two things that hold because nobody is holding them. lid: how much of it is uncovered, 0..1, a line"""
    x = V.pad([38, 50, 57, 63], d, 'organ', a=a, r=r); x = x + st(mains(len(x), a, r)) * .55
    if lid is not None: dim = filt(x, None, 260, 2); q = np.resize(lid, len(x))[:, None]; x = x * q + dim * (1 - q) * .7
    if move is not None: x = x * np.c_[np.cos((move + 1) * np.pi / 4), np.sin((move + 1) * np.pi / 4)] * 1.4142
    put('notes', x, T, g, p, room, send, what, cue, False)
def falling(p, centre=205., sigma=1.12, voices=range(7), seed=0, bright=1., detune=.0012):
    """octaves falling for ever. p: how many octaves it has fallen, a line. Each voice is quiet at the top, loud in the middle and gone at the bottom, where it goes back to the top"""
    n = len(p); o = np.zeros((n, 2)); lo = np.log2(31.); c = np.log2(centre)
    for k in voices:
        w = (k - p) % 7; lf = lo + w; a = np.exp(-.5 * ((lf - c) / sigma) ** 2) * np.clip(w / .4, 0, 1) * np.clip((7 - w) / .4, 0, 1); f = 2 ** lf
        for s in (0, 1): ph = TAU * np.cumsum(f * (1 + detune * (2 * s - 1))) / SR + seed + k; o[:, s] += a * (np.sin(ph) + .34 * bright * np.sin(2 * ph + 1) + .15 * bright * np.sin(3 * ph + 2) + .06 * bright * np.sin(5 * ph)) + .42 * a * np.sin(1.5 * ph + 3) + .12 * bright * a * np.sin(4.5 * ph)
    return o
# the last breath they take before the dark (H6). A flash cuts into it, so it is taken when the film comes back; and it is what the thing in the tunnel repeats: remember it
LAST = dict(tight=1., shake=.45, catch=[(.47, .055)], cut=.12, wet=0.); LAST_SEED = 4711; LAST_Q = [b for b in C.breaths() if b[0] < Q('dark')][-1][1]; LAST_T = on('H6.2') + .03; LAST_LONG = Q('dark') - LAST_T        # how much of it there was
