"""The instruments of the third film. The desk, the rooms, the heart, the iron, the breath are those of saga/shift/sound (imported, not changed); what is here is hers.
Every instrument gives mono (n,) or stereo (n, 2), peak about 1. Nothing here has much above 6 kHz on purpose."""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent; ROOT = next(p for p in HERE.parents if (p / 'saga/kit/wind.py').exists()); sys.path.insert(0, str(HERE.parent)); sys.path.append(str(ROOT / 'saga/shift/sound'))
import numpy as np
from scipy import signal
import kit as K
from kit import V, SR, N, tt, db, hz, filt, line, wander, rms1, peak1, fade, pan2, st, white, rng, TAU, modes, res
from breath import breath
def soft(x, top=6500): return filt(x, None, top, 2)
def sweep(n, *ks):
    """a frequency line, straight in pitch: (second, hertz), ..."""
    t = np.arange(n) / SR; return np.exp(np.interp(t, [k[0] for k in ks], [np.log(k[1]) for k in ks]))
def osc(f, amps): ph = TAU * np.cumsum(f) / SR; return sum(a * np.sin(h * ph + .7 * h) for h, a in amps)
# ---------------------------------------------------------------------------------------------------------------- the tunes
HERS = (69, 77, 76); WRONG = 75                          # A, up to F, down to E, and everybody waits for the D. The smile is E flat
WAITED = 26                                              # the D comes once: four octaves down, when there is a down
NAV = ((65, 1.5), (69, .5), (72, 1), (None, 1), (72, 1), (69, 1), (67, 1), (70, 1), (69, 1), (65, 3))      # F A C, (nothing), C A G B flat A F. In three. What is missing is a D: it is what the tags ring
TAG = 86                                                 # that D, on a small piece of metal
def glass(m, dur=3.2, k=0, bright=1.):
    """hers: a wine glass, struck, with a second one not quite the same"""
    f = hz(m); t = tt(dur); x = sum(np.sin(TAU * f * d * t + j) * np.exp(-1.35 * t) for j, d in enumerate((1, 1.0031))) + .5 * bright * np.sin(TAU * 2.756 * f * t) * np.exp(-4.5 * t) + .16 * bright * np.sin(TAU * 5.40 * f * t) * np.exp(-11 * t) * (5.4 * f < 6500) + .35 * np.sin(TAU * .5 * f * t) * np.exp(-1.9 * t)
    return peak1(fade(x * np.clip(t / .003, 0, 1), .002, .25))
def held(m, dur, k=0):
    """the smile: the same glass with a finger going round on it. It holds, and trembles more the longer it is held"""
    n = N(dur); t = np.arange(n) / SR; x = K.bowed(m, dur, k, .35); e = np.clip(t / .035, 0, 1) * (1 + .30 * (t / dur) * np.sin(TAU * np.cumsum(5 + 2.5 * t / dur) / SR)); return peak1(fade(x * e[:, None], .004, .03))
def reed(m, dur, thin=0., k=0):
    """the navigator: a small old concertina. Two reeds to a note, some air, and a little push at the start"""
    n = N(dur + .09); t = np.arange(n) / SR; f = hz(m) * (1 + .0016 * wander(n, 3, k) - .012 * np.exp(-t / .03)); y = np.zeros(n)
    for d, g in ((.9975, 1.), (1.0030, .8), (.5, .55)):
        y += g * osc(f * d, [(h, h ** -1.05 * (.4 + np.exp(-((h * hz(m) * d - 850) / 520.) ** 2))) for h in range(1, 14) if h * hz(m) * d < 5200])
    e = np.clip(t / .045, 0, 1) ** 1.2 * (.8 + .2 * np.exp(-t / .2)) * np.where(t < dur, 1, np.exp(-(t - dur) / .025)); y = y + .10 * rms1(filt(white(n, k + 3), 700, 3000, 1)); y = y * e * (1 + .06 * np.sin(TAU * 5.1 * t) * np.clip(t - .25, 0, 1) * 2)
    if thin: y = (1 - thin) * y + thin * 1.6 * filt(y, 620, 2300, 2)
    return peak1(fade(soft(y), .002, .03))
_S = {}
def _sample(kind):
    """one note, A3, made once and then played at every pitch and too long, as a console with no memory did it: the vowel goes up and down with the note"""
    if kind in _S: return _S[kind]
    L = 5.5; n = N(L); o = []; f = 220.
    for s in (0, 1):
        y = np.zeros(n)
        for v in range(5):
            q = f * (1 + .0045 * rng(40 + v + 9 * s).uniform(-1, 1)) * (1 + .0035 * wander(n, 4.5, 60 + v + 9 * s)); F = ((560, 5, 1.), (900, 6, .7), (2450, 7, .17), (3150, 8, .08)) if kind == 'choir' else ((420, 1.5, 1.), (1300, 1.6, .5), (2600, 2, .22))
            y += osc(q, [(h, h ** -.75 * sum(g / np.sqrt(1 + (Q * (h * f / c - c / (h * f))) ** 2) for c, Q, g in F)) for h in range(1, 20)])
        o.append(y + (.12 if kind == 'choir' else .04) * rms1(filt(white(n, 80 + s), 900, 3500, 1)) * rms1(y).std() * np.abs(y).std())
    y = np.c_[o[0], o[1]]; a, b = N(1.), N(5.); w = N(.8); u = np.linspace(0, 1, w)[:, None]; loop = y[a:b].copy(); loop[-w:] = loop[-w:] * np.cos(u * np.pi / 2) + y[a - w:a] * np.sin(u * np.pi / 2); y = (y[:a], loop); y = tuple(z / np.abs(loop).max() for z in y); _S[kind] = y; return y
def choir(ms, dur, a=.6, r=1.2, kind='choir'):
    """the chord ms on the one sample"""
    n = N(dur); out = np.zeros((n, 2)); h, loop = _sample(kind)
    for j, m in enumerate(ms):
        q = hz(m) / 220.; need = int(n * q) + 4; reps = int(np.ceil(max(0, need - len(h)) / len(loop))) + 1; y = np.concatenate([h] + [loop] * reps); p = np.arange(n) * q; out += np.c_[[np.interp(p, np.arange(len(y)), y[:, c]) for c in (0, 1)]].T * np.array([1 - .25 * (j % 2), .75 + .25 * (j % 2)])
    return peak1(fade(soft(out, 5500), a, r))
def bell(m, dur=6.):
    """a church a long way under water"""
    f = hz(m); return peak1(soft(modes(f * np.array([.5, 1, 1.19, 1.5, 2.0, 2.51, 3.01, 4.1]), dur * np.array([1., .8, .6, .45, .4, .25, .2, .12]), (.8, 1, .7, .4, .5, .25, .18, .1), dur, int(m), .003), 4500))
# ---------------------------------------------------------------------------------------------------------------- people
VOW = np.array([(620, 1180), (480, 1750), (360, 2050), (520, 950), (380, 820), (700, 1350), (440, 1400)])
WHO = {'alison': dict(f0=212, spread=.9, rate=5.0, size=1.04, air=.10, top=1500, level=.25, short=0.), 'navigator': dict(f0=172, spread=3.4, rate=4.4, size=.97, air=.22, top=1350, level=.55, short=0.), 'engineer': dict(f0=92, spread=1.7, rate=3.7, size=.84, air=.12, top=1050, level=.5, short=.5),
       'captain': dict(f0=128, spread=1.4, rate=2.9, size=.90, air=.06, top=1600, level=.2, short=0.), 'mother': dict(f0=186, spread=2.0, rate=3.4, size=1., air=.28, top=1150, level=.4, short=0.), 'anarchist': dict(f0=158, spread=2.6, rate=5.2, size=1., air=.35, top=1000, level=.5, short=.3)}
def murmur(who, dur, k, ask=False, flat=False):
    """somebody saying something through a wall. Syllables, a tune of speech, no words. ask: it goes up at the end. flat: nobody is behind it"""
    p = WHO[who]; r = rng(k); n = N(dur); t = np.arange(n) / SR; c = []; a = .03
    while a < dur - .10:
        d = r.uniform(.72, 1.35) / p['rate'] * (1.5 if r.random() < .16 else 1); d = min(d, dur - a - .02); c.append((a, d, r.integers(len(VOW)), r.uniform(.55, 1), r.uniform(-1, 1)));  a += d + (r.uniform(.12, .26) if r.random() < .13 + .14 * p['short'] else r.uniform(0, .02))
    mid = [x[0] + x[1] / 2 for x in c]; f1, f2 = (np.interp(t, mid, VOW[[x[2] for x in c], j]) * p['size'] for j in (0, 1)); acc = np.interp(t, mid, [x[4] for x in c]) * p['spread'] * (.35 if flat else 1)
    u = t / dur; st_ = acc + 1.6 * p['level'] * (1 - 2 * u) + (4.5 * np.clip((u - .72) / .28, 0, 1) ** 1.5 if ask else -2.2 * np.clip((u - .8) / .2, 0, 1)); f = p['f0'] * 2 ** (st_ / 12) * (1 + .006 * wander(n, 14, k)); e = np.zeros(n); h_ = np.zeros(n)
    for j, (a, d, v, g, _) in enumerate(c):
        q = np.clip((t - a) / d, 0, 1); e += g * np.sin(np.pi * q ** .7) ** .8 * ((t >= a) & (t < a + d)); 
        if j % 2 == k % 2: h_ += g * np.exp(-((t - a) / .018) ** 2)
    y = np.zeros(n); ph = TAU * np.cumsum(f) / SR; R = lambda fr, c_, Q: 1 / np.sqrt(1 + (Q * (fr / c_ - c_ / fr)) ** 2)
    for h in range(1, 22): y += h ** -.95 * (.12 + R(h * f, f1, 5) + .7 * R(h * f, f2, 7) + .15 * R(h * f, 2700 * p['size'], 8)) * np.sin(h * ph + h) * (h * f < 4500)
    y = rms1(y) * e; y += p['air'] * rms1(filt(white(n, k + 1), 500, 2600, 1)) * (.6 * e + 1.3 * h_)
    if who == 'captain': y = y + .5 * signal.lfilter([1], np.r_[1, np.zeros(N(.0052) - 1), -.62], y) * .6                  # she speaks up through all those rings
    if who == 'anarchist': y = K.mask_ear(st(y))[:, 0]
    return peak1(fade(filt(filt(y, 130, None, 1), None, p['top'], 2) + .10 * filt(y, 900, 3400, 1), .012, .05))
def laugh(who, k, many=6, dur=None):
    """h, h, h: each a little lower and further apart, and a breath in at the end"""
    p = WHO[who]; r = rng(k); T = [0.]; [T.append(T[-1] + .135 + .012 * j + r.uniform(-.012, .012)) for j in range(many)]; n = N(T[-1] + .5); y = np.zeros(n)
    for j, a in enumerate(T[:-1]):
        m = N(.125 + .06 * (j == many - 1)); t = np.arange(m) / SR; f = p['f0'] * 2 ** ((9.5 - 1.5 * j + 1.8 * np.exp(-t / .03) - 14 * t + r.uniform(-.5, .5)) / 12); s = osc(f, [(h, h ** -.9 * (.1 + sum(g / np.sqrt(1 + (Q * (h * p['f0'] * 1.4 / c - c / (h * p['f0'] * 1.4))) ** 2) for c, Q, g in ((640 * p['size'], 4, 1.), (1180 * p['size'], 5, .7), (2600, 7, .15))))) for h in range(1, 14)])
        i = N(a); y[i:i + m] += (rms1(s) * np.clip(t / .022, 0, 1) * np.exp(-t / .07) + .35 * rms1(filt(white(m, k + j), 600, 3000, 1)) * np.exp(-t / .03)) * (1 - .09 * j) * np.clip((m - np.arange(m)) / 400, 0, 1)
    a = N(T[-1] + .05); m = min(N(.3), n - a); y[a:a + m] += .22 * rms1(filt(white(m, k + 50), 900, 2800, 1)) * np.sin(np.pi * np.arange(m) / m); return peak1(fade(filt(y, 150, 2600, 1), .004, .05))
def sharp_breath(k, dur=.42, f=900):
    """air going in through a mouth: a fright, or a girl coming up out of a dream"""
    n = N(dur); u = np.arange(n) / n; x = filt(white(n, k), 500, 4200, 1) + 1.3 * res(white(n, k + 1), f, 4) + .8 * res(white(n, k + 2), 2.1 * f, 6); return peak1(fade(x * u ** 1.3 * np.clip((1 - u) / .10, 0, 1), .01, .02))
def sigh(k, dur=1.1):
    n = N(dur); u = np.arange(n) / n; x = filt(white(n, k), 300, 2400, 1) + 1.4 * res(white(n, k + 1), 620, 3); return peak1(fade(x * np.clip(u / .12, 0, 1) * (1 - u) ** 1.6, .02, .05))
# ---------------------------------------------------------------------------------------------------------------- things
def heel(k, weight=1.):
    """a magnet and a block heel: it is pulled the last centimetre, and it is iron"""
    x = np.zeros(N(.5)); a = modes(np.array([188, 402, 655, 1180, 1960]) * rng(k).uniform(.97, 1.03, 5), (.20, .15, .10, .06, .035), (1, .8, .6, .4, .25), .4, k, .0005); t = tt(.055); zip_ = np.sin(TAU * np.cumsum(120 + 90 * (t / .055) ** 2) / SR) * (t / .055) ** 2 * .3; i = len(zip_); x[:i] += zip_; x[i:i + len(a)] += a[:len(x) - i]; b = filt(white(N(.03), k), 250, 2600) * np.exp(-tt(.03) / .006) * .8; x[i:i + len(b)] += b; return peak1(fade(x * weight, .002, .06))
HEEL = .055                                              # the blow is this long after the start of it
def release(k):
    """and lets go: smaller, higher, the other way round"""
    n = N(.16); t = np.arange(n) / SR; return peak1(fade(np.sin(TAU * np.cumsum(260 - 110 * np.clip(t / .05, 0, 1)) / SR) * np.exp(-t / .018) + .6 * modes((910, 1540, 2300), (.03, .02, .012), (.8, .5, .3), .16, k) , .001, .03))
def current(dur, k, f=100., rough=.5, top=3800):
    """electricity that is being held on to: a buzz with a body, and spits in it. f may be a line"""
    n = N(dur); f = np.broadcast_to(np.asarray(f, float), (n,)) * (1 + .006 * wander(n, 12, k)); o = []
    for s in (0, 1): y = np.tanh(1.8 * osc(f, [(h, h ** -.8) for h in (1, 2, 3, 5, 7, 9, 12, 15, 18)]) * (1 + rough * wander(n, 31, k + 3 + s))); z = filt(white(n, k + 5 + s), 900, 4200, 1) * np.clip(wander(n, 60, k + 7 + s) - .35, 0, 1) * 3; o.append(rms1(y) + rough * .9 * z / max(z.std(), 1e-9) * .6)
    return peak1(fade(filt(np.c_[o[0], o[1]], 60, top, 2), .008, .02))
def crack(k, f=1500., dur=.5):
    """electricity arriving"""
    n = N(dur); t = np.arange(n) / SR; x = 1.2 * filt(white(n, k), 500, 5200, 1) * np.exp(-t / .016) + .7 * np.sin(TAU * np.cumsum(f * np.exp(-t / .05) + 90) / SR) * np.exp(-t / .09) + .5 * filt(white(n, k + 1), 300, 2600, 1) * np.exp(-t / .10) * (wander(n, 70, k) > 0); return peak1(fade(soft(np.tanh(1.5 * x)), .0008, .08))
def skin(k, big=1., dur=3.4, notes=(74, 81, 86, 88, 93)):
    """the skin of light, touched: a low knock, and rings going outward, each fainter, higher and later than the last"""
    n = N(dur); x = np.zeros((n, 2)); t = np.arange(n) / SR; x += st(.9 * big * np.sin(TAU * np.cumsum(70 + 60 * np.exp(-t / .05)) / SR) * np.exp(-t / .22))
    for j in range(9):
        i = N(.05 + .16 * j ** 1.12); m = n - i; 
        if m < 100: break
        u = t[:m]; f = hz(notes[j % len(notes)]) * (.5 if j < 5 else 1); w = np.clip(u / .05, 0, 1) * np.exp(-u / .55) * .82 ** j; y = (np.sin(TAU * f * u) + .5 * np.sin(TAU * f * 1.009 * u)) * (1 + .5 * np.sin(TAU * (23 - 1.5 * j) * u)) * w; p = (-1) ** j * j / 9.; x[i:] += pan2(y, p)
    return peak1(fade(x, .001, .4))
def tag(k, m=TAG, dur=1.6, dead=0.):
    """a small stamped plate of metal. dead: burnt"""
    f = hz(m); return peak1(soft(modes(f * np.array([1, 1.005, 2.32, 3.9, .5]), dur * np.array([1, .9, .4, .2, .5]) * (1 - .8 * dead), (1, .6, .35 * (1 - .6 * dead), .15 * (1 - dead), .15 + .6 * dead), dur, k, .0006)))
def rumble(dur, k, lo=28, hi=140, rate=9.):
    n = N(dur); return rms1(np.c_[[rms1(filt(white(n, k + s), lo, hi, 2)) * (1 + .35 * wander(n, rate, k + 4 + s)) for s in (0, 1)]].T)
def burning(dur, k, power=1.):
    """the engine of the Aurora Sunset. A D as low as it goes, its fifth, the air of a furnace, and the hull not liking it. RMS 1. Driven, so that a small speaker has the overtones of what it cannot give"""
    n = N(dur); t = np.arange(n) / SR; o = []
    low = osc(np.full(n, hz(26)) * (1 + .004 * wander(n, 5, k)), [(1, 1.), (2, 1.0), (3, .8), (4, .55), (6, .35), (8, .2)]) * (1 + .22 * wander(n, 11, k + 2))
    for s in (0, 1): a = rms1(filt(white(n, k + 5 + s), 30, 110, 2)) * (1 + .4 * wander(n, 13, k + 7 + s)); b = rms1(filt(white(n, k + 9 + s), 110, 620, 1)) * (1 + .5 * wander(n, 19, k + 11 + s)); c = rms1(filt(white(n, k + 13 + s), 600, 2600, 1)) * (1 + .5 * wander(n, 27, k + 15 + s)); o.append(np.tanh((.75 * rms1(low) + 1.05 * a + .62 * b + .20 * power * c) * .8))
    return rms1(np.tanh(1.15 * rms1(filt(np.c_[o[0], o[1]], 27, 5000, 1))))
def boom(k, dur=4., f=36.7, hit=1.):
    """weight arriving"""
    n = N(dur); t = np.arange(n) / SR; x = np.sin(TAU * np.cumsum(f * (1 + 2.6 * np.exp(-t / .045))) / SR) * np.exp(-t / (dur * .28)) + .45 * np.sin(TAU * np.cumsum(2 * f * (1 + 1.2 * np.exp(-t / .04))) / SR) * np.exp(-t / (dur * .16)) + hit * .55 * filt(white(n, k), 60, 700, 1) * np.exp(-t / .05); return peak1(fade(np.tanh(1.5 * x), .002, .4))
def digging(k, dur=1.3):
    """the blade goes in: a blow, current in wet earth, and what was cut loose falling"""
    n = N(dur); t = np.arange(n) / SR; x = st(1.2 * np.sin(TAU * np.cumsum(48 + 110 * np.exp(-t / .03)) / SR) * np.exp(-t / .13) + .9 * filt(white(n, k), 120, 1500, 1) * np.exp(-t / .07)); g = (wander(n, 90, k + 1) > .1) * np.exp(-t / .30); x += st(.6 * filt(white(n, k + 2), 400, 4200, 1) * g); x += 1.1 * current(dur, k + 3, sweep(n, (0, 190), (.12, 120), (dur, 70)), .9) * np.exp(-t / .26)[:, None]; return peak1(fade(np.tanh(1.7 * x), .001, .1))
def dirt(k, dur=1.0):
    """earth thrown: a rush, and then it lands, in lumps"""
    n = N(dur); t = np.arange(n) / SR; r = rng(k); x = np.c_[[filt(white(n, k + s), 160, 1900, 1) * np.exp(-((t - .28 * dur) / (.18 * dur)) ** 2) for s in (0, 1)]].T
    for a in r.beta(2.2, 2.2, int(34 * dur)) * dur * .9: i = N(a); m = min(N(.09), n - i); u = t[:m]; y = np.sin(TAU * r.uniform(75, 210) * u) * np.exp(-u / .018) + .5 * filt(white(m, int(a * 9999)), 200, 1800, 1) * np.exp(-u / .012); x[i:i + m] += pan2(y * r.uniform(.2, .9), r.uniform(-.7, .7))
    return peak1(fade(x, .02, .1))
def ui(m, dur=.12, k=0): t = tt(dur); f = hz(m); return peak1(fade((np.sin(TAU * f * t) + .3 * np.sign(np.sin(TAU * f * t)) * .5) * np.exp(-t / (dur * .5)), .002, .02))
def screw(dur, k, f=300.):
    """a thread coming out of its hole: it sings a little as it turns, faster and faster"""
    n = N(dur); u = np.arange(n) / n; ph = np.cumsum(7 + 16 * u) / SR; g = np.exp(-(ph % 1) * 4); y = res(white(n, k), 1500 + 200 * (k % 4), 14) * g + .8 * np.sin(TAU * np.cumsum(f * (1 + .9 * u)) / SR) * (.5 + .5 * g) * .4; return peak1(fade(y * (.4 + .6 * u), .03, .03))
def drawn(dur, k, a=180., b=620., reverse=False):
    """something moved by nobody: a soft tone that slides, with a shimmer on it. Hers, always"""
    n = N(dur); f = sweep(n, (0, a), (dur * .8, b), (dur, b * 1.02)); y = osc(f, [(1, 1), (2, .35), (3, .15)]) * (1 + .35 * np.sin(TAU * 7.3 * np.arange(n) / SR)); y2 = osc(f * 1.012, [(1, 1), (2, .3)]); u = np.arange(n) / n; e = np.sin(np.pi * u ** 1.3) ** .8; return peak1(fade(np.c_[y + .4 * y2, .4 * y + y2] * e[:, None], .02, .04))
def charge(dur, k, a, b, rough=.2):
    """a pistol waking up"""
    n = N(dur); t = np.arange(n) / SR; y = osc(sweep(n, (0, a), (.7 * dur, b), (dur, b)), [(1, 1), (2, .4), (3, .25), (5, .1)]) * (1 + rough * wander(n, 40, k)); return peak1(fade(soft(y, 4500) * np.clip(t / (.5 * dur), 0, 1) ** 1.4, .01, .05))
def prairie(dur, k):
    n = N(dur); t = np.arange(n) / SR; return rms1(np.c_[[filt(white(n, k + s), 170, 760, 1) * (1 + .6 * wander(n, .8, k + 3 + s)) + .35 * res(white(n, k + 6 + s), 640, 7) * (1 + wander(n, .6, k + 9)) for s in (0, 1)]].T)
def ship_hum(dur, k, m=38, gravel=0.):
    """the machine, as long as they fall: a low D with its fifth, soft, never quite still, and air in the ducts. RMS 1"""
    n = N(dur); o = []
    for s in (0, 1): y = osc(np.full(n, hz(m)) * (1 + .0025 * wander(n, .7, k + s)), [(1, .8), (2, .75), (3, .5), (4, .28), (5, .10), (6, .12)]) * (1 + .15 * wander(n, .6, k + 2 + s)); o.append(rms1(y) + .38 * rms1(filt(white(n, k + 5 + s), 160, 900, 1)) * (1 + .2 * wander(n, .5, k + 7 + s)))
    return rms1(np.c_[o[0], o[1]])
def tunnel_air(dur, k, m=50):
    """outside: nothing to hear with, and yet. Two notes that beat very slowly, and a breath of something wide. RMS 1"""
    n = N(dur); t = np.arange(n) / SR; o = []
    for s in (0, 1): f = hz(m); y = np.sin(TAU * f * t + s) + .8 * np.sin(TAU * f * 1.0028 * t) + .5 * np.sin(TAU * f * 1.4983 * t + s) * (1 + .5 * wander(n, .3, k)) + .22 * np.sin(TAU * f * 2.8284 * t) * (.5 + .5 * wander(n, .4, k + 1)); o.append(rms1(y) + .5 * rms1(filt(white(n, k + 3 + s), 200, 1100, 1)) * (1 + .5 * wander(n, .35, k + 5 + s)))
    return rms1(np.c_[o[0], o[1]])
# ---------------------------------------------------------------------------------------------------------------- draft 2: the hiding place, the guns, the fight
def snick(k, f=1400., ring=.03, body=.35):
    """a machined part meeting another: very short, exact, a little wood in it. Close to the ear and pleasant there"""
    n = N(.05 + 3 * ring); t = np.arange(n) / SR; x = modes(np.array([1, 1.62, 2.74, 4.1]) * f, np.array([1.6, 1.0, .6, .35]) * ring * 2, (1, .55, .35, .16), n / SR, k, .0005)[:n]; m = N(.012); x[:m] += .30 * filt(white(m, k), 700, 4200, 1) * np.exp(-tt(.012) / .003)
    return peak1(fade(soft(x + body * np.sin(TAU * f * .36 * t) * np.exp(-t / .014), 5500), .0006, .01))
def slide_(dur, k, lo=500, hi=2600):
    """a plate moving on its rail: felt and oil"""
    n = N(dur); u = np.arange(n) / n; return peak1(fade(filt(white(n, k), lo, hi, 1) * np.sin(np.pi * u) ** .8 * (.75 + .25 * wander(n, 45, k + 1)), .01, .02))
def thread_(dur, k, f=1500.):
    """a thread turning, seen close: fine, even, oiled. A tone rather than a scratch"""
    n = N(dur); u = np.arange(n) / n; v = np.sin(np.pi * u) ** .6; ph = np.cumsum(9 + 40 * v) / SR; return peak1(fade(res(white(n, k), f, 16) * (.35 + .65 * np.exp(-(ph % 1) * 5)) * v, .01, .03))
def awake(dur, k, m=86):
    """the ion family, awake: thin glass, held a long way off"""
    x = K.bowed(m, dur, k, .3) + .5 * K.bowed(m - 12, dur, k + 20, .2) + .3 * K.bowed(m + 7, dur, k + 40, .2); return peak1(fade(soft(x, 5000), .06, .10))
def ember(dur, k, m=38):
    """the plasma family: a coal somebody blows on. Low, round, with a fifth in it"""
    n = N(dur); t = np.arange(n) / SR; y = np.tanh(1.3 * osc(np.full(n, hz(m)), [(1, .8), (2, 1), (3, .7), (4, .45), (6, .25)]) * (1 + .22 * np.sin(TAU * 5.5 * t) + .12 * wander(n, 9, k))); return peak1(fade(filt(y, 50, 1500, 1) + .10 * rms1(filt(white(n, k + 1), 200, 900, 1)), .09, .12))
def powerdown(dur, k, a=294., b=36.):
    """a magnet that has lost its floor"""
    n = N(dur); t = np.arange(n) / SR; return peak1(fade(osc(sweep(n, (0, a), (.10, a * .8), (dur, b)), [(1, 1), (2, .6), (3, .35), (5, .15)]) * (1 - t / dur) ** .8 * (1 + .25 * np.sin(TAU * np.cumsum(30 - 22 * t / dur) / SR)), .001, .05))
def breaking(k, many=16, dur=1.3):
    """small lamps, broken: a burst, and the pieces go on ringing against each other, because nothing falls"""
    r = rng(k); n = N(dur + .6); x = np.zeros((n, 2)); b = N(.07); x[:b] += st(.8 * filt(white(b, k), 900, 5000, 1) * np.exp(-tt(.07) / .018))
    for j in range(many): i = N(dur * r.beta(1, 3.2)); f = r.uniform(1300, 3600); y = modes((f, 1.51 * f), (.16, .09), (1, .4), .3, k + j, .0006); m = min(len(y), n - i); x[i:i + m] += pan2(y[:m] * r.uniform(.12, .55), r.uniform(-.8, .5))
    return peak1(fade(soft(x, 5500), .0006, .15))
def pant(k, dur=.62, f=700):
    """in, and out: somebody who has just thrown somebody"""
    a, b = sharp_breath(k, .40 * dur, f * 1.25) * .55, sigh(k + 1, .60 * dur); return np.r_[a, b]
