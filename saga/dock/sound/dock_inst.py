"""The instruments of the fourth film. Those of the two films before it (saga/shift/sound/kit.py, saga/alison/sound/alison_inst.py) are loaded, not changed; what is here is new.

    from dock_inst import *        brings all of them, and C, which is OUR clock (an older module that is loaded first would bring its own film's)
Every instrument gives mono (n,) or stereo (n, 2), peak about 1, unless its note says RMS 1. Two of them are told at which second of the film they begin (turning, straight): they are never new, only uncovered."""
import sys, pathlib, importlib.util
HERE = pathlib.Path(__file__).resolve().parent; FILM = HERE.parent; ROOT = next(p for p in HERE.parents if (p / 'saga/kit/wind.py').exists()); sys.path[:0] = [str(FILM)]
import clock as C
assert pathlib.Path(C.__file__).resolve().parent == FILM, C.__file__
_path = list(sys.path); _s = importlib.util.spec_from_file_location('alison_inst', ROOT / 'saga/alison/sound/alison_inst.py'); A3 = importlib.util.module_from_spec(_s); _s.loader.exec_module(A3); sys.path[:] = _path + [str(ROOT / 'saga/shift/sound')]
globals().update({k: v for k, v in vars(A3).items() if not k.startswith('__') and k not in ('HERE', 'ROOT', 'sys', 'pathlib')})
import numpy as np
from scipy import signal
smooth = lambda u: (lambda q: q * q * (3 - 2 * q))(np.clip(u, 0, 1))
_fade = K.fade
def fade(x, a=.004, b=.03):
    """the kit's; but in a cut that is shorter than I counted on, a sound may be asked for that has no length. Then it is nothing"""
    return _fade(x, a, b) if len(x) > 3 else np.zeros_like(np.array(x, float))
K.fade = A3.fade = fade
# ---------------------------------------------------------------------------------------------------------------- the tunes
HELLO = (69, 69, 74)                                     # the dock's: A, A, and D for as long as the light lasts
OURS = 74                                                # and D is also the note of the lamp that is missing from the hook
KIND = (77, 74, 70, 72, 74, 72, 70)                      # the man with half a face of porcelain: a nursery tune in B flat. Seven notes, and his face comes off in seven pieces
OLD = (0, 2, 5, 7, 10)                                   # the old ship: D E G A C. No third: neither glad nor sad, and older than either
def old_scale(j, base=38): return base + 12 * (j // 5) + OLD[j % 5]      # tooth j, from the heel (0) to the tip
WHO.update(steward=dict(f0=122, spread=1.5, rate=3.7, size=.93, air=.16, top=1350, level=.40, short=0.), apprentice=dict(f0=196, spread=3.3, rate=5.8, size=1.02, air=.24, top=1550, level=.60, short=.25),
           broad=dict(f0=84, spread=1.3, rate=3.1, size=.80, air=.14, top=900, level=.35, short=.4), small=dict(f0=172, spread=2.6, rate=4.8, size=1.03, air=.28, top=1200, level=.55, short=.3), tall=dict(f0=112, spread=2.0, rate=3.9, size=.90, air=.18, top=1050, level=.45, short=.3), brim=dict(f0=146, spread=2.4, rate=4.4, size=.96, air=.22, top=1150, level=.5, short=.2))
# ---------------------------------------------------------------------------------------------------------------- the dock: what turns
BEAT = 360. / C.TURN / 24                                # seconds. The station goes round once in 90; its hum swells 24 times on the way
def turning(T0, dur, speed=1., near=0., k=900):
    """the hum of the dock: a low D that goes round. Its overtones come up one third after the other, like three arms going past a lamp, and once a swell the great bearing passes a joint. It is warm, and one stops hearing it.
    speed: 1, or a line; at 0 it stands still and there is nothing. near: 0 in a room, 1 beside the bearing. RMS 1 at speed 1"""
    n = N(dur); sp = np.broadcast_to(np.asarray(speed, float), (n,)); ph = T0 + np.cumsum(sp) / SR; f = hz(38); w = ph / BEAT; o = []
    for s in (0, 1):
        y = np.zeros(n)
        for h, a in ((1, .70), (2, 1.), (3, .70), (4, .52), (5, .10), (6, .32), (8, .20), (10, .05), (12, .08)): y += a * np.sin(TAU * h * f * ph + .9 * h) * (1 + min(.70, .20 + .07 * h) * np.sin(TAU * (w + (h % 3) / 3. + .13 * s)))
        air = rms1(filt(white(n, k + s), 85, 430, 1)) * (.8 + .4 * np.sin(TAU * (w + .13 * s))); y = y / 1.12 + .42 * air
        if near: y = y + near * (.85 * rms1(filt(white(n, k + 5 + s), 180, 1300, 1)) * (.35 + .65 * np.exp(-((w * 8) % 1) * 3.5)) + .6 * rms1(filt(white(n, k + 7 + s), 45, 120, 2)))
        o.append(y)
    y = np.c_[o[0], o[1]]; j = np.flatnonzero(np.diff(np.floor(w)) > 0); r = rng(k); c = modes((93, 168, 311, 604), (.26, .20, .13, .07), (1, .9, .6, .3), .5, k, .003)
    for i in j: m = min(len(c), n - i); y[i:i + m] += (c[:m] * (.75 + .5 * near) * r.uniform(.85, 1.1))[:, None]
    return y * (np.clip(sp, 0, 1) ** .6)[:, None] * .80
def dawn(T0, dur, third=66., k=0):
    """the sun, as the first film had it: a wide chord on D with a third in it that is glad. third: 66 (F sharp), or a line that goes down to 65. RMS about 1"""
    n = N(dur); t = T0 + np.arange(n) / SR; q = hz(np.broadcast_to(np.asarray(third, float), (n,))); turn3 = np.cumsum(q) / SR + T0 * hz(66); o = []
    for c in (0, 1):
        y = np.zeros(n)
        for j, (m, a) in enumerate(((50, 1.), (57, .8), (62, .6), (0, .42), (69, .30), (74, .12))):
            for d in (-1, 1): p = TAU * (hz(m) * t if m else turn3) * (1 + d * .0010); y += a * (np.sin(p + j + c * .6 * d) + .22 * np.sin(2 * p + 2 * j) + .07 * np.sin(3 * p + j))
        o.append(y * (1 + .10 * np.sin(TAU * t / 5.3 + c)))
    return np.c_[o[0], o[1]] * .55
# ---------------------------------------------------------------------------------------------------------------- the warship: what does not
BASE = hz(38)
def _chord():
    o = {}
    for mult, g in ((1, 1.), (2, 1.), (3, .92)):          # D, D, A: whole multiples of one number, so nothing in it beats, trembles or swells
        for h, a in ((1, 1.), (2, .78), (3, .46), (4, .44), (6, .28), (8, .25), (12, .12), (16, .10)): o[mult * h * BASE] = o.get(mult * h * BASE, 0) + g * a
    for h, a in ((1, .85), (2, .55), (3, .34), (4, .30), (6, .18), (8, .15), (12, .06)): o[hz(63) * h] = a            # and the E flat that has always been in it
    for h, a in ((1, .30), (3, .16), (7, .07), (9, .08), (11, .05)): o[h * BASE] = o.get(h * BASE, 0) + a                  # the buzz of current, tuned to it, so that nothing in it trembles either
    return [(f, a * (f / 220.) ** -.12, .75 * np.sin(2.4 * j) * min(1., f / 700.)) for j, (f, a) in enumerate(sorted(o.items())) if f < 5600]
CHORD = _chord()
def straight(T0, dur, lid=1.):
    """the warship: one chord. No beginning, no end, no vibrato; it is only covered or uncovered. lid: how far it is open, 0..1, a line: 0 is the lowest notes alone. At any second of the film it is where it would have been if it had never stopped. RMS 1 when it is open"""
    n = N(dur); t = T0 + np.arange(n) / SR; q = np.broadcast_to(np.asarray(lid, float), (n,)); out = np.zeros((n, 2))
    for lo, hi, a, b in ((0, 170, 0, 0), (170, 420, -.10, .30), (420, 950, .20, .60), (950, 2100, .50, .85), (2100, 5600, .75, 1.)):
        w = smooth((q - a) / (b - a)) if b else np.ones(n)
        if not w.any(): continue
        y = np.zeros((n, 2))
        for f, g, p in CHORD:
            if lo <= f < hi: s = g * np.sin(TAU * f * t + f); y[:, 0] += s * np.cos((p + 1) * np.pi / 4); y[:, 1] += s * np.sin((p + 1) * np.pi / 4)
        out += y * w[:, None]
    return out * _NORM
_NORM = 1.; _NORM = 1. / np.sqrt((straight(3., 1.) ** 2).mean())
RAYS = [6, 8, 12, 16, 9, 18, 24, 32]; RAYS = [r * BASE for r in RAYS] + [hz(63) * h for h in (2, 3, 4, 6)]             # one for each fighter: tones that are in that chord already
def ray(j, T0, dur, edge=.0015, body=1.):
    """one white lamp of theirs: a tone with a hard edge, dead straight. It is on or it is off"""
    n = N(dur); t = T0 + np.arange(n) / SR; f = RAYS[j % len(RAYS)]; y = np.sin(TAU * f * t) + .30 * np.sin(TAU * 2 * f * t) * (2 * f < 6000) + .12 * np.sin(TAU * 3 * f * t) * (3 * f < 6000) + body * (.55 * np.sin(TAU * 120 * t) + .30 * np.sin(TAU * 180 * t) + .28 * np.sin(TAU * 300 * t) + .20 * np.sin(TAU * 420 * t)); return peak1(fade(y, edge, edge))
def switch(k, on=True):
    """such a lamp being put on: a contact, dry. Off is lower and has less in it"""
    z = 1. if on else .74; x = modes(np.array([1320, 2140, 3380, 640]) * z, (.016, .011, .006, .030), (1, .7, .35, .6), .07, k, .0002); m = N(.003); x[:m] += .7 * filt(white(m, k), 900, 5200) * np.linspace(1, 0, m); return peak1(fade(x, .0002, .01))
def ruler(k, hard=1.):
    """a white line, ruled across a picture: a steel ruler laid down on a table. One dry tick, no room round it, over before it has been heard"""
    n = N(.15); t = np.arange(n) / SR; x = modes((236, 415, 1120, 1935, 3010, 4240), (.090, .070, .040, .026, .014, .008), (.9, 1, 1, .8, .5 * hard, .3 * hard), .15, k, .00015) + 1.6 * filt(white(n, k), 350, 5200, 1) * np.exp(-t / .0022) + .6 * np.sin(TAU * 128 * t) * np.exp(-t / .016); return peak1(fade(np.tanh(3.4 * x / np.abs(x).max()), .0002, .05))
def clack(k, big=1.):
    """a magnet in a sole takes hold of iron: no foot in it, only iron"""
    n = N(.26); t = np.arange(n) / SR; r = rng(k); x = modes(np.array([212, 455, 780, 1290, 2060, 3150]) * r.uniform(.98, 1.02, 6), (.13, .10, .07, .045, .025, .014), (.8, 1, .8, .6, .38, .2), .26, k, .0003) + big * .5 * np.sin(TAU * (74 * t + .5 * (1 - np.exp(-t * 60)))) * np.exp(-t / .030) + 1.0 * filt(white(n, k), 300, 4200, 1) * np.exp(-t / .0035); return peak1(fade(x, .0003, .04))
def in_step(k, men=14, spread=.0045, wide=.8, big=1.):
    """so many of them, one step. They are not quite one man, but they would like to be. Stereo"""
    n = N(.34); o = np.zeros((n, 2)); r = rng(k); V_ = [clack(k + j, big) for j in range(4)]
    for j in range(men): y = V_[j % 4]; i = N(abs(r.normal(0, spread))); p = (-wide + 2 * wide * j / max(1, men - 1)) if men > 1 else 0; m = min(len(y), n - i); o[i:i + m] += (y[:m] * r.uniform(.55, 1))[:, None] * np.array([np.cos((p + 1) * np.pi / 4), np.sin((p + 1) * np.pi / 4)])
    return peak1(fade(np.tanh(1.5 * peak1(o)), .0003, .05))
def keys(k, men=40):
    """forty men press the same key. Stereo"""
    n = N(.10); o = np.zeros((n, 2)); r = rng(k); y = snick(k, 1750, .008, .5)[:N(.05)]
    for j in range(men): i = N(abs(r.normal(0, .004))); p = r.uniform(-1, 1); m = min(len(y), n - i); o[i:i + m] += (y[:m] * r.uniform(.3, 1))[:, None] * np.array([np.cos((p + 1) * np.pi / 4), np.sin((p + 1) * np.pi / 4)])
    return peak1(fade(o, .0003, .02))
def heads(k):
    """and turn their heads: collars, and one click"""
    n = N(.42); t = np.arange(n) / SR; c = in_step(k, 26, .006, .9, .5); x = np.zeros((n, 2)); m = min(len(c), n - N(.10)); x[N(.10):N(.10) + m] += c[:m]
    for s in (0, 1): x[:, s] += .35 * filt(white(n, k + s), 400, 3000, 1) * np.exp(-((t - .07) / .035) ** 2)
    return peak1(x)
HEADS = .10                                              # the click is this long after the start of it
def flyby(j, dur, side, k, near=1.):
    """a ray that has come loose, going past: its tone falls as it goes by, straight and thin, and there is some air. side: -1 .. 1, where it ends up. Stereo"""
    n = N(dur); t = np.arange(n) / SR; u = (t / dur - .62) / .10; f = RAYS[j % len(RAYS)] * .5; bend = 2 ** (-.16 * np.tanh(u)); ph = np.cumsum(f * bend) / SR; e = np.where(u < 0, np.exp(-(u / 3.2) ** 2), np.exp(-(u / 1.5) ** 2)); y = np.sin(TAU * ph) + .45 * np.sin(TAU * 2 * ph + 1) + .22 * np.sin(TAU * 3 * ph) + .10 * np.sin(TAU * 5 * ph)
    y = y * (.5 + .5 * e) + near * .9 * rms1(filt(white(n, k), 220, 1700, 1)) * e ** 2; p = side * np.clip(.08 + .92 * smooth((u + 2.5) / 3.5), 0, 1); return peak1(fade(np.c_[y * np.cos((p + 1) * np.pi / 4), y * np.sin((p + 1) * np.pi / 4)] * e[:, None], .02, .06))
def slit(dur, k):
    """a red eye opens in black iron: the one note that is not in their chord, A flat, low and narrow"""
    n = N(dur); t = np.arange(n) / SR; f = hz(56); y = sum(a * np.sin(TAU * f * h * t + h) for h, a in ((1, 1.), (2, .7), (3, .5), (5, .3), (7, .16))); return peak1(fade((y + .12 * rms1(filt(white(n, k), 900, 2600, 1))) * smooth(t / .18), .01, .2))
# ---------------------------------------------------------------------------------------------------------------- small things
def hook(k=0, dur=2.6, touch=1.):
    """the big empty hook, when something touches it: iron, and the D of the lamp that is not on it"""
    f = hz(OURS); x = modes((f / 2, f, f * 1.0032, f * 2.32, f * 3.41, f * 4.9), dur * np.array([.55, 1., .92, .34, .18, .08]), (.35, 1, .55, .34 * touch, .18 * touch, .08 * touch), dur, k, .0010); m = N(.004); x[:m] += .35 * touch * filt(white(m, k), 800, 4000) * np.linspace(1, 0, m); return peak1(fade(x, .0004, .2))
def tok(k, m=76, soft_=.5):
    """two lamps that float touch each other: iron and glass, small, and one of them says its note"""
    x = np.zeros(N(1.1)); a = modes(np.array([690, 1130, 1870, 2720]) * rng(k).uniform(.96, 1.04, 4), (.070, .050, .030, .018), (1, .8, .5 * (1 - .5 * soft_), .25 * (1 - soft_)), .2, k, .0006); x[:len(a)] += a; b = lamp_chime_(m, 1.0, k); x[:len(b)] += .42 * b; return peak1(fade(x, .0005, .1))
def lamp_chime_(m, dur, k): return K.lamp_chime(m, dur, k)
def bead(k, f=620., slow=1., rise=.8):
    """a drop, and there is nothing for it to fall into. slow: how stretched time is"""
    d = .055 * slow; n = N(d * 5 + .02); t = np.arange(n) / SR; q = f * (1 + rise * (1 - np.exp(-t / (.022 * slow)))); ph = TAU * np.cumsum(q) / SR; return peak1(fade((np.sin(ph) + .16 * np.sin(2 * ph)) * np.clip(t / (.0025 * slow ** .5), 0, 1) * np.exp(-t / d), .0008, .01))
def beads(dur, k, many, notes, slow=1., when=(1., 1.), low=0.):
    """a string of them, or a cloud: each has a note of the chord it hangs in. when: how they are spread over dur (a beta curve). Stereo"""
    n = N(dur + .6 * slow ** .5); o = np.zeros((n, 2)); r = rng(k)
    for j in range(many):
        m = notes[r.integers(len(notes))] + 12 * r.integers(0, 2); y = bead(k + j, hz(m) * .62, slow * r.uniform(.6, 1.5), .61); i = N(dur * r.beta(*when)); q = min(len(y), n - i); p = r.uniform(-.9, .9)
        if q > 8: o[i:i + q] += (fade(y[:q], .0008, .006) * r.uniform(.25, 1) ** 1.5)[:, None] * np.array([np.cos((p + 1) * np.pi / 4), np.sin((p + 1) * np.pi / 4)])
    return peak1(fade(o, .001, .1))
def china(m, dur=1.1, k=0, hard=.5):
    """a porcelain cup, struck with a fingernail: round, a little hollow, quickly over. An octave above what is written"""
    f = hz(m + 12); x = modes(np.array([1, 1.0055, 2.43, 4.21, .5]) * f, dur * np.array([.9, .8, .34, .15, .5]), (1, .5, .36 * (.5 + hard), .15 * hard, .30), dur, k, .0007); q = N(.0022); x[:q] += .28 * hard * filt(white(q, k), 1200, 5000) * np.linspace(1, 0, q); return peak1(fade(soft(x, 5500), .0004, .12))
def pipe(m, dur, k=0, shy=.5):
    """the young one: a small clay whistle, blown by somebody who likes to. It slides up into the note, and there is breath in it"""
    n = N(dur + .08); t = np.arange(n) / SR; f = hz(m) * 2 ** ((-.7 * np.exp(-t / .028) + .10 * wander(n, 5, k) * shy + .16 * np.sin(TAU * 5.2 * t) * smooth((t - .22) / .3)) / 12); ph = TAU * np.cumsum(f) / SR; e = smooth(t / .038) * (.86 + .14 * np.exp(-t / .12)) * np.where(t < dur, 1, np.exp(-(t - dur) / .022)); y = np.sin(ph) + .15 * np.sin(2 * ph) + .06 * np.sin(3 * ph) + .11 * rms1(res(white(n, k), hz(m) * 1.01, 7)) + .05 * rms1(filt(white(n, k + 1), 900, 4200, 1)); return peak1(fade(y * e, .002, .03))
def rings(k, many=5, dur=.35, top=1., f=1450.):
    """the captain moves: stacked steel rings slide on each other"""
    n = N(dur + .5); x = np.zeros(n); r = rng(k)
    for j in range(many): y = modes(f * r.uniform(.72, 1.35) * np.array([1, 2.83, 1.0045]), (.28, .10, .24), (1, .28 * top, .5), .5, k + j, .0008); i = N(dur * (j + r.uniform(0, .7)) / many); m = min(len(y), n - i); x[i:i + m] += y[:m] * r.uniform(.35, 1)
    return peak1(fade(soft(x, 5200), .0006, .08))
def ringbell(m, dur=5., k=0, spin=2.2):
    """one steel ring, turned by a finger, in a time that hardly moves: a bell with nothing round it. It turns, so it comes and goes"""
    f = hz(m); n = N(dur); t = np.arange(n) / SR; x = modes(np.array([1, 1.0021, 2.83, 5.42, .5]) * f, dur * np.array([1., .95, .5, .22, .7]), (1, .7, .34, .12, .30), dur, k, .004); w = 1 - .30 * (.5 - .5 * np.cos(TAU * spin * t)) * np.clip(t / .3, 0, 1); p = .5 * np.sin(TAU * spin / 2 * t + k); y = soft(x * w, 6000); return peak1(fade(np.c_[y * np.cos((p + 1) * np.pi / 4), y * np.sin((p + 1) * np.pi / 4)], .003, .3))
def spring(k, many=24, dur=1.6):
    """a stack of rings that has been let go of: it unwinds, and every ring flies off with a note of its own. Stereo"""
    n = N(dur + 1.6); o = np.zeros((n, 2)); r = rng(k); z = N(.30); t = np.arange(z) / SR; ph = np.cumsum(95 * np.exp(-t / .16) + 14) / SR; g = np.exp(-(ph % 1) * 7); q = res(g - g.mean(), 940, 7) + .8 * res(g - g.mean(), 1610, 9); o[:z] += (peak1(q) * np.exp(-t / .13) * .9)[:, None]
    for j in range(many): i = N(.02 + dur * r.beta(.75, 2.6)); y = modes(hz(r.choice((74, 76, 77, 79, 81, 84, 86, 88))) * r.uniform(.985, 1.015) * np.array([1, 2.83, 1.004]), (r.uniform(.5, 1.5), .3, .8), (1, .3, .5), 1.5, k + j, .0008); y = y * (.6 + .4 * np.sin(TAU * r.uniform(5, 12) * np.arange(len(y)) / SR + r.uniform(0, 6))); m = min(len(y), n - i); p = r.uniform(-1, 1); o[i:i + m] += (fade(y[:m], .0008, .03) * r.uniform(.2, .8))[:, None] * np.array([np.cos((p + 1) * np.pi / 4), np.sin((p + 1) * np.pi / 4)])
    return peak1(fade(soft(o, 6000), .0006, .3))
def bone(k):
    """an arm that has a corner in it now. Short, dry, and nothing to be curious about"""
    n = N(.34); t = np.arange(n) / SR; x = 2.6 * filt(white(n, k), 260, 2600, 1) * (np.exp(-t / .006) + .75 * np.exp(-np.maximum(t - .022, 0) / .009) * (t > .022)) + 1.8 * modes((310, 540, 1180, 1900), (.06, .045, .03, .018), (1, .9, .6, .35), .34, k, .0002) + .75 * np.sin(TAU * (68 * t + .9 * (1 - np.exp(-t * 45)))) * np.exp(-t / .045); return peak1(fade(np.tanh(1.8 * x), .0003, .05))
def glide(dur, k, *ks, rub=.35):
    """a wet finger on glass that goes somewhere: ks are (second, note). Stereo"""
    n = N(dur); t = np.arange(n) / SR; m = line(n, *ks); f = hz(m); o = []
    for s in (0, 1): v = f * (1 + .0012 * wander(n, 2.1, k + s)); ph = TAU * np.cumsum(v) / SR; o.append((np.sin(ph) + .22 * np.sin(2 * ph + 1) + .10 * np.sin(3 * ph)) * (1 + .15 * wander(n, 1.7, k + 4 + s)) + rub * .25 * rms1(filt(white(n, k + 6 + s), 500, 2600, 1)) * (.5 + .5 * wander(n, 9, k + 8)))
    return peak1(np.c_[o[0], o[1]])
def knuckle(k, wool=0.):
    """a hand on thick glass. wool: with a mitten on it"""
    n = N(.5); t = np.arange(n) / SR; x = modes((118, 236, 391, 620, 905), (.16, .13, .10, .06, .04), (1, .8, .5 * (1 - .5 * wool), .3 * (1 - .8 * wool), .2 * (1 - wool)), .5, k, .0010 + .003 * wool) + .5 * filt(white(n, k), 150, 1500 - 900 * wool, 1) * np.exp(-t / .016); return peak1(fade(x, .0006, .1))
def slats(k, j, of=8):
    """a slat of an iron blind, letting itself down: each is lower than the last"""
    z = 1.12 - .42 * j / max(1, of - 1); return peak1(fade(modes(np.array([1080, 1770, 2660, 480]) * z, (.038, .026, .015, .05), (1, .7, .35, .5), .12, k + j, .0004), .0004, .02))
def heavy(dur, k, f=62.):
    """something heavy, pushed slowly over glass: it groans once a hand's breadth"""
    n = N(dur); u = np.arange(n) / n; e = np.sin(np.pi * np.clip(u, 0, 1) ** .8) ** .7; o = []
    for s in (0, 1): ph = np.cumsum(f * (1 + .08 * wander(n, 3, k + s)) * (.75 + .5 * e)) / SR; g = np.exp(-(ph % 1) * 4) * rng(k + 1).uniform(.6, 1, int(ph[-1]) + 3)[ph.astype(int)]; g = g - filt(g, None, 30); o.append(rms1(res(g, 187, 4) + .8 * res(g, 352, 5) + .35 * res(g, 690, 6)) + .55 * rms1(filt(white(n, k + 3 + s), 120, 900, 1)) + .7 * rms1(filt(white(n, k + 6 + s), 34, 110, 2)))
    return peak1(fade(np.c_[o[0], o[1]] * e[:, None], .05, .08))
def door(k, dur=.7, air=1.):
    """a plate that slides in a wall: a breath of air, a rail, a stop"""
    n = N(dur + .3); t = np.arange(n) / SR; m = N(dur); x = np.zeros(n); u = np.arange(m) / m; x[:m] += air * .5 * rms1(filt(white(m, k), 280, 1900, 1)) * np.sin(np.pi * u ** .6) ** 1.2 * .5 + .35 * rms1(filt(white(m, k + 1), 60, 260, 1)) * np.sin(np.pi * u) ** .5 * .5; b = K.slab(k + 2, 120, .26, .3); q = min(len(b), n - m); x[m:m + q] += .8 * b[:q]; return peak1(fade(x, .006, .05))
def reel(dur, k, a=34., b=16.):
    """a line running out after somebody: a pawl on a wheel, slower and slower"""
    n = N(dur); u = np.arange(n) / n; ph = np.cumsum(a * (b / a) ** u) / SR; g = np.exp(-(ph % 1) * 9); g = g - g.mean(); x = res(g, 760, 8) + .7 * res(g, 1490, 10) + .22 * rms1(filt(white(n, k), 500, 2400, 1)) * .1; return peak1(fade(x * (1 - .5 * u), .01, .08))
def shaking(dur, k, m=76, lo=9., hi=13.):
    """a lamp in a hand that is afraid. Stereo if you add two"""
    n = N(dur); r = rng(k); x = np.zeros(n); T = 0.
    while T < dur - .05: y = modes(np.array([1240, 1910, 2760]) * r.uniform(.97, 1.03), (.030, .020, .012), (1, .6, .3), .06, k, .0004); i = N(T); q = min(len(y), n - i); x[i:i + q] += y[:q] * r.uniform(.25, 1); T += 1 / r.uniform(lo, hi)
    return peak1(fade(x, .003, .02))
# ---------------------------------------------------------------------------------------------------------------- stone
def stone(m, dur=1.6, k=0, hard=.5):
    """one tooth of the old ship: a bar of flint, struck by light. It is not a bell and not wood"""
    f = hz(m); n = N(dur); t = np.arange(n) / SR; q = np.array([1, 2.71, 5.17, 8.42, 11.9]) * f; x = modes(q, dur * np.array([1., .46, .24, .13, .08]), (1, .52, .30, .16 * hard, .08 * hard), dur, k, .0009) + .20 * np.sin(TAU * f * 1.004 * t) * np.exp(-4 * t / dur); m_ = N(.02); x[:m_] += .55 * hard * filt(white(m_, k), 300, 3000, 1) * np.exp(-tt(.02) / .0035); return peak1(fade(soft(x, 5500), .0006, .15))
def sung(m, dur, k=0, a=.5, r=1.2):
    """stone that is rubbed till it sings: the same bar, held. Breath and grit in it. Stereo"""
    n = N(dur); t = np.arange(n) / SR; f = hz(m); o = []
    for s in (0, 1): v = f * (1 + .0008 * wander(n, 1.1, k + s)); ph = TAU * np.cumsum(v) / SR; o.append((np.sin(ph) + .34 * np.sin(2 * ph + 1) + .20 * np.sin(2.71 * ph) * (f < 900) + .13 * np.sin(3 * ph + 2) + .07 * np.sin(5.17 * ph) * (f < 500)) * (1 + .16 * wander(n, 1.5, k + 3 + s)) + .30 * rms1(res(white(n, k + 5 + s), min(f * 2, 4000), 12)) * .7)
    return peak1(fade(np.c_[o[0], o[1]], a, r))
def shell(dur, k, m=26):
    """the old ship, when one is inside it: a very large shell held to the ear. RMS 1"""
    n = N(dur); o = []
    for s in (0, 1):
        w = white(n, k + s); y = rms1(filt(w, 60, 500, 1)) * .6
        for h, g in ((2, 1.), (4, .8), (6, .55), (8, .3), (12, .15)): y = y + g * rms1(res(white(n, k + 9 * h + s), hz(m) * h, 26)) * (1 + .45 * wander(n, .5, k + h + s))
        o.append(y)
    return rms1(np.c_[o[0], o[1]])
def hall(dur, k):
    """inside the wreck: a great deal of cold air, and nothing that moves it. RMS 1"""
    n = N(dur); return rms1(np.c_[[rms1(filt(white(n, k + s), 70, 340, 1)) * (1 + .35 * wander(n, .35, k + 3 + s)) + .20 * rms1(res(white(n, k + 6 + s), 905, 6)) * (1 + wander(n, .4, k + 9)) for s in (0, 1)]].T)
FLAT = 65.5                                              # the wreck's own note, from the first film: between F and F sharp. Nothing else is on it
def drip(k, m=FLAT, dur=1.4):
    """a tone that falls off something high up, and lands somewhere else"""
    f = hz(m); t = tt(dur); return peak1(fade((np.sin(TAU * f * t) + .12 * np.sin(TAU * 2.71 * f * t) * np.exp(-9 * t)) * np.exp(-4.2 * t) * np.clip(t / .006, 0, 1), .002, .2))
# ---------------------------------------------------------------------------------------------------------------- what is remembered
def burin(dur, k, rate=6.5, hard=1., lo=1750., hi=2550.):
    """an engraver scratching a picture out: back and forth, steel in steel. rate: strokes a second, a number or a line; hard: how he leans on it, the same. Nothing over 5 kHz. Stereo, a little to one side and to the other"""
    n = N(dur); rate = np.broadcast_to(np.asarray(rate, float), (n,)); hard = np.broadcast_to(np.asarray(hard, float), (n,)); r = rng(k); ph = np.cumsum(rate) / SR; j = ph.astype(int); u = ph % 1; v = np.sin(np.pi * np.clip(u * 1.12, 0, 1)) ** .6; a = r.uniform(.55, 1, j[-1] + 2)[j]; q = np.cumsum((58 + 150 * v) * (1 + .15 * wander(n, 40, k + 1))) / SR; g = np.exp(-(q % 1) * 6) * r.uniform(.4, 1, int(q[-1]) + 2)[q.astype(int)]
    src = white(n, k + 2) * (.22 + .9 * g); up = np.where(j % 2, 1., 0.); up = signal.lfilter([.004], [1, -.996], up); y = res(src, lo, 4.5) * up + res(src, hi, 5.) * (1 - up) + .5 * res(src, lo * .52, 4) + .30 * res(g - g.mean(), 410, 5); y = filt(filt(y, 250, None, 1), None, 4300, 3) * v * a * hard; p = .35 * (2 * up - 1) * np.where(u < .5, 1, 1); return peak1(np.c_[y * np.cos((p + 1) * np.pi / 4), y * np.sin((p + 1) * np.pi / 4)])
def rung(k):
    """a foot on a rung of a ladder: wood that is wet"""
    n = N(.5); t = np.arange(n) / SR; c = K.hinge(k, .20, 620); x = modes((142, 268, 447), (.10, .08, .05), (1, .7, .4), .5, k, .002) + .4 * filt(white(n, k), 120, 1100, 1) * np.exp(-t / .02); x[N(.05):N(.05) + len(c)] += .7 * c; return peak1(fade(x, .001, .06))
def runs(dur, k):
    """something thin that runs along a groove. Low, close, wet"""
    n = N(dur); o = np.zeros(n + N(.2)); r = rng(k); T = 0.
    while T < dur: y = bead(int(T * 9999) + k, r.uniform(190, 420), r.uniform(.5, 1.1), .9); i = N(T); m = min(len(y), len(o) - i); o[i:i + m] += y[:m] * r.uniform(.3, 1); T += r.exponential(.028) + .008
    return peak1(fade(o[:n] + .25 * peak1(filt(white(n, k), 200, 900, 1)) * (.5 + .5 * wander(n, 11, k)), .01, .03))
# ---------------------------------------------------------------------------------------------------------------- bullet time
def cyan(m, dur, k=0, slow=1.):
    """a line of her light: a string, plucked where time stands nearly still. One hears the overtones get up one after another; and then it goes on, and does not die. Stereo"""
    f = hz(m); n = N(dur); t = np.arange(n) / SR; o = np.zeros((n, 2)); r = rng(k)
    for h in range(1, 17):
        q = h * f * np.sqrt(1 + .00035 * h * h)
        if q > 5200: break
        T = .022 * slow * (h - 1); u = np.maximum(t - T, 0); a = h ** -.85 * abs(np.sin(np.pi * h * .23)) + .02; e = np.clip(u / (.006 * slow), 0, 1) * (.30 * h ** -.35 + np.exp(-u * (.30 + .22 * h) / slow ** .3)); p = .8 * np.sin(1.9 * h + k)
        for d in (-1, 1): y = a * .5 * e * np.sin(TAU * q * (1 + d * .00055) * u + d * h) * (1 + .12 * np.sin(TAU * (.31 + .05 * h) * t + h)); w = (p + 1) * np.pi / 4; o[:, 0] += y * np.cos(w); o[:, 1] += y * np.sin(w)
    return peak1(fade(o, .002, .4))
def bowstroke(m, dur, k, force=None):
    """one stroke of one bow, as long as you like: one hears the hair catch and let go. m: a note, or a line of notes (it slides, and never leaves the string). force: a line 0..1. Stereo"""
    n = N(dur); t = np.arange(n) / SR; fo = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** .5 if force is None else force; m = np.broadcast_to(np.asarray(m, float), (n,)); f0 = hz(m); f = f0 * (1 + .0028 * wander(n, 1.6, k) + .0016 * wander(n, 23, k + 1)); ph = np.cumsum(f) / SR; g = rng(k + 2).uniform(.80, 1.2, int(ph[-1]) + 3)[ph.astype(int)]; y = np.zeros((n, 2)); step = 480; fc = f0[::step]
    for h in range(1, 26):
        c = h * fc
        if c.min() > 4200: break
        b = np.interp(np.arange(n), np.arange(len(c)) * step, (.35 + sum(a / np.sqrt(1 + (Q * (c / F - F / c)) ** 2) for F, Q, a in ((205, 3, 1.), (430, 3, .9), (760, 4, .5), (1350, 3, .45), (2500, 3, .28)))) * np.clip((4600 - c) / 600, 0, 1)); a = b / h ** .95 * (.45 + .55 * fo ** (.25 * h ** .5))
        for s in (0, 1): y[:, s] += a * np.sin(TAU * h * ph + .5 * h * h + s * .35 * h)
    r = np.sqrt((y ** 2).mean()); y = y * g[:, None] + .20 * r * np.c_[[rms1(res(white(n, k + 5 + s), min(3.1 * float(f0.mean()) + 700, 3200), 2.5)) for s in (0, 1)]].T * (.4 + .6 * g)[:, None]
    return peak1(y * (fo * np.clip(t / .05, 0, 1))[:, None])
def slowfire(dur, k):
    """a ball of fire that has all the time in the world: what is a bang elsewhere is here a low sheet of cloth being torn, thread by thread. RMS 1. Stereo"""
    n = N(dur); o = []
    for s in (0, 1): a = rms1(filt(white(n, k + s), 38, 170, 2)) * (1 + .55 * wander(n, 3.1, k + 2 + s)); b = rms1(filt(white(n, k + 4 + s), 170, 900, 1)) * np.clip(.45 + .8 * wander(n, 7.3, k + 6 + s), 0, 2); c = rms1(filt(white(n, k + 8 + s), 700, 2600, 1)) * np.clip(wander(n, 17, k + 10 + s) - .25, 0, 1) * 1.7; o.append(1.0 * a + .75 * b + .42 * c)
    return rms1(np.tanh(.8 * np.c_[o[0], o[1]]))
def gun(k, f=62., dur=1.6):
    """the captain's: a short fat pistol for signals, in a small room"""
    n = N(dur); t = np.arange(n) / SR; x = 1.0 * np.sin(TAU * (f * t + 1.9 * (1 - np.exp(-t * 22)))) * np.exp(-t / .13) + 2.8 * filt(white(n, k), 180, 1900, 1) * np.exp(-t / .050) + 1.2 * filt(white(n, k + 1), 1500, 5500, 1) * np.exp(-t / .013) + .55 * filt(white(n, k + 2), 90, 700, 1) * np.exp(-t / .30); return peak1(fade(np.tanh(1.9 * x), .0004, .2))
def rifle(k, dur=1.8):
    """hers: not a bang. Something thin goes through everything at once, and then what it went through moves"""
    n = N(dur); t = np.arange(n) / SR; f = 2300 * np.exp(-t / .020) + 180; x = 1.2 * np.sin(TAU * np.cumsum(f) / SR) * np.exp(-t / .045) + 1.1 * filt(white(n, k), 600, 5200, 1) * np.exp(-t / .007) + .9 * np.sin(TAU * (52 * t + 1.4 * (1 - np.exp(-t * 30)))) * np.exp(-t / .16) + .30 * filt(white(n, k + 1), 300, 2200, 1) * np.exp(-t / .12); return peak1(fade(np.tanh(1.6 * x), .0003, .2))
def back_again(dur, k):
    """time comes back: everything that was held is let go at once, up and gone. The end of it is the moment"""
    n = N(dur); u = np.arange(n) / n; f = sweep(n, (0, 46), (dur * .7, 150), (dur, 900)); x = osc(f, [(1, 1), (2, .5), (3, .3)]) + 1.1 * rms1(filt(white(n, k), 200, 3200, 1)) * u; return peak1(fade(x * u ** 2.2, .02, .003))
def undertow(dur, k, a=52., b=26.):
    """time goes: the world runs down by an octave and more, and stays down there"""
    n = N(dur); m = line(n, (0, a), (dur * .75, b + 1), (dur, b)); x = osc(hz(m), [(1, 1), (2, .8), (3, .5), (4, .35), (6, .2)]) * (1 + .2 * wander(n, 6, k)); return peak1(fade(st(x) + .3 * rms1(filt(np.c_[white(n, k), white(n, k + 1)], 80, 600, 1)), .004, .3))
