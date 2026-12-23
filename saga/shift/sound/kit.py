"""The instruments of The shift, and the desk they are mixed on. The harp, the organ, the bell and the iron are Hex's (styles/hex/voices.py) and are used
as they are; everything else is here. An instrument gives an array: mono (n,), or stereo (n, 2). Peak about 1, unless its note says otherwise."""
import sys, pathlib, contextlib
import numpy as np
from scipy import signal
ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path[:0] = [str(ROOT / 'styles/hex'), str(ROOT)]
import voices as V
from backlot import sound as sd
SR = 48000; TAU = 2 * np.pi
db = lambda x: 10. ** (x / 20.)
hz = V.hz
def N(s): return max(1, int(round(s * SR)))
def tt(s): return np.arange(N(s)) / SR
def rng(k): return np.random.default_rng(k)
def white(n, k): return rng(k).normal(0, 1, n)
def filt(x, lo=None, hi=None, o=2):
    if lo and hi: s = signal.butter(o, [lo, hi], 'band', fs=SR, output='sos')
    elif lo: s = signal.butter(o, lo, 'high', fs=SR, output='sos')
    else: s = signal.butter(o, hi, 'low', fs=SR, output='sos')
    return signal.sosfilt(s, x, axis=0)
def peak1(x): return x / max(np.abs(x).max(), 1e-9)
def rms1(x): return x / max(np.sqrt((x ** 2).mean()), 1e-9)
def fade(x, a=.004, b=.03):
    x = np.array(x, float); a, b = min(N(a), len(x) // 2), min(N(b), len(x) // 2); w = np.linspace(0, 1, a) ** 2 * (3 - 2 * np.linspace(0, 1, a)); v = np.linspace(1, 0, b); v = v * v * (3 - 2 * v)
    x[:a] *= w if x.ndim == 1 else w[:, None]; x[-b:] *= v if x.ndim == 1 else v[:, None]; return x
def line(n, *ks):
    """an envelope from (second, value) pairs, eased"""
    t = np.arange(n) / SR; o = np.full(n, float(ks[-1][1])); o[t < ks[0][0]] = ks[0][1]
    for (a, u), (b, v) in zip(ks, ks[1:]):
        m = (t >= a) & (t < b); q = (t[m] - a) / max(b - a, 1e-9); q = q * q * (3 - 2 * q); o[m] = u + (v - u) * q
    return o
def wander(n, rate, k, lo=-1., hi=1.):
    r = rng(k); m = max(4, int(n / SR * rate) + 4); p = r.uniform(lo, hi, m); t = np.linspace(0, m - 1.001, n); i = t.astype(int); u = t - i; u = u * u * (3 - 2 * u); return p[i] * (1 - u) + p[np.minimum(i + 1, m - 1)] * u
def st(l, r=None): return np.c_[l, l if r is None else r]
def pan2(x, p):
    """mono to stereo, equal power. p: -1 left .. 1 right, a number or a line"""
    a = (np.clip(p, -1, 1) + 1) * np.pi / 4; return np.c_[x * np.cos(a), x * np.sin(a)] * 1.0
def res(x, f, Q): b, a = signal.iirpeak(f, Q, fs=SR); return signal.lfilter(b, a, x, axis=0)
def modes(fs, t60s, amps, dur, k=0, attack=.0008):
    t = tt(dur); r = rng(k); x = sum(a * np.sin(TAU * f * t + r.uniform(0, TAU)) * np.exp(-6.91 * t / d) for f, d, a in zip(fs, t60s, amps) if f < SR * .45); return x * np.clip(t / attack, 0, 1)

# --------------------------------------------------------------------------------------------------------------------------------- rooms
def ventilator(dur, k, f=47., tick=1.31, hiss=.5):
    """air pushed along a duct by a fan with a tired bearing. RMS 1"""
    n = N(dur); t = np.arange(n) / SR; o = []
    turn = 1 + .06 * np.sin(TAU * t / tick); tone = sum(a * np.sin(TAU * f * h * t + h) * (1 + .3 * wander(n, .7, k + 30 + h)) for h, a in ((1, .5), (2, .8), (4, .55), (5, .3), (8, .16), (12, .06)))
    for s in (0, 1): a = rms1(filt(white(n, k + s), 90, 620, 1)) + hiss * .32 * rms1(filt(white(n, k + 10 + s), 900, 4200, 1)); o.append(a * (1 + .16 * wander(n, .5, k + 20 + s)) * turn + .20 * tone)
    x = np.c_[o[0], o[1]]; c = _click(k)
    for b in np.arange(.4, dur - .1, tick): i = N(b + .03 * rng(int(b * 100) + k).uniform(-1, 1)); x[i:i + len(c)] += .55 * c[:max(0, len(x) - i), None][:len(x) - i]
    return rms1(x)
def _click(k): return modes((310, 720, 1340), (.05, .03, .02), (1, .5, .25), .07, k)
def iron_far(k, f=210., dur=5.):
    """a big piece of metal let down somewhere else in the building"""
    r = rng(k); q = np.array([1, 1.51, 2.07, 2.76, 3.42, 4.31, 5.40]) * r.uniform(.98, 1.02, 7); x = modes(f * q, dur * np.array([.9, .7, .62, .5, .36, .25, .18]), (.8, 1, .7, .6, .4, .3, .18), dur, k, .004); n = len(x)
    return peak1(filt(x + .4 * filt(white(n, k), 120, 700) * np.exp(-tt(dur) * 22), None, 1500, 1))
def cloth(dur, k, lo=700, hi=5200, n_folds=5):
    """heavy cloth moving"""
    n = N(dur); r = rng(k); t = np.arange(n) / SR; e = np.zeros(n)
    for _ in range(n_folds): c = r.uniform(.12, .85) * dur; w = r.uniform(.05, .16) * dur; e += r.uniform(.4, 1) * np.exp(-((t - c) / w) ** 2)
    g = .5 + .5 * np.abs(wander(n, 38, k + 1)); x = filt(white(n, k + 2), lo, hi, 1) + .5 * filt(white(n, k + 3), 220, 700, 1); return peak1(fade(x * e * g, .02, .05))
def boot(k, floor='iron', weight=1.):
    """one step in work boots: the heel, then the sole"""
    r = rng(k); x = np.zeros(N(.42)); n = len(x); t = np.arange(n) / SR; gap = r.uniform(.075, .12)
    def put(y, at, g): i = N(at); x[i:i + len(y)] += y[:n - i] * g
    thud = lambda f, d: np.sin(TAU * (f * tt(.16) + f * .012 * (1 - np.exp(-tt(.16) * 40)))) * np.exp(-tt(.16) / d)
    put(thud(92 * r.uniform(.9, 1.1), .022) + .8 * filt(white(N(.16), k), 130, 900) * np.exp(-tt(.16) / .012), 0, weight); put(.6 * thud(130, .012) + .7 * filt(white(N(.16), k + 1), 260, 1900) * np.exp(-tt(.16) / .020), gap, .6 * weight)
    if floor == 'iron': put(modes(np.array([233, 417, 688, 1020]) * r.uniform(.94, 1.06), (.16, .12, .08, .05), (.30, .26, .16, .08), .3, k), 0, .7)
    if floor == 'hull': put(modes(np.array([146, 301, 512, 830, 1490]) * r.uniform(.97, 1.03), (.30, .22, .15, .10, .05), (.7, .6, .45, .3, .2), .4, k), 0, .9); put(modes((1900, 2750), (.03, .02), (.3, .2), .05, k), gap, .6)
    if floor == 'stone': put(modes((1240, 2130), (.018, .010), (.35, .22), .05, k), .001, .8)
    return peak1(fade(x, .0005, .05))
# --------------------------------------------------------------------------------------------------------------------------------- iron and glass
def clink(k, f=1700., dur=.6, dull=0.):
    """iron on iron, small"""
    r = rng(k); q = np.array([1, 1.47, 2.09, 2.56, 3.39, 4.08]) * r.uniform(.97, 1.03, 6); x = modes(f * q, dur * np.array([.6, .5, .36, .28, .2, .14]), np.array([.7, 1, .6, .5, .3, .2]) * np.array([1, 1, 1 - .5 * dull, 1 - .7 * dull, 1 - .9 * dull, 1 - .9 * dull]), dur, k)
    x[:N(.0025)] += filt(white(N(.0025), k), 1500, 9000) * .5 * np.linspace(1, 0, N(.0025)); return peak1(fade(x, .0003, .05))
def scrape(dur, k, lo=1200, hi=5200, grain=60, tilt=.6):
    """iron dragged along iron. tilt: where the loudest part of it is"""
    n = N(dur); t = np.arange(n) / SR / dur; x = filt(white(n, k), lo, hi) ; x = x + 1.4 * res(white(n, k + 1), (lo * hi) ** .5 * .8, 18) + .9 * res(white(n, k + 2), (lo * hi) ** .5 * 1.37, 22)
    g = .35 + .65 * np.abs(wander(n, grain, k + 3)); a, b = 1.6 * tilt, 1.6 * (1 - tilt); e = t ** a * (1 - t) ** b; return peak1(fade(x * g * e / e.max(), .004, .01))
def lamp_chime(m, dur=2.0, k=0):
    """a lamp leaving its hook: the note of it. (The hook is clink().)"""
    f = hz(m); t = tt(dur); x = np.sin(TAU * f * t) * np.exp(-t * 2.6) + .5 * np.sin(TAU * f * 1.0035 * t) * np.exp(-t * 2.9) + .30 * np.sin(TAU * 2.76 * f * t) * np.exp(-t * 7) + .16 * np.sin(TAU * 2 * f * t) * np.exp(-t * 4.5) + .10 * np.sin(TAU * 5.4 * f * t) * np.exp(-t * 14)
    return peak1(fade(x, .0015, .1))
def shutter(k=0, close=False):
    """the keeper's mouth: a small iron leaf. Opening is two ticks, shutting is one and lower"""
    x = np.zeros(N(.12)); z = .78 if close else 1.; a = modes(np.array([1480, 2380, 3560, 5150]) * z, (.045, .032, .022, .014), (.8, 1, .6, .4), .08, 5); x[:len(a)] += a; c = filt(white(N(.0015), 6), 1500, 9000); x[:len(c)] += c * .5
    if not close: b = modes((1130, 1890, 2930), (.030, .022, .012), (.7, .6, .3), .06, 7); i = N(.021); x[i:i + len(b)] += b * .45
    return peak1(fade(x, .0003, .01))
def keeper_tone(m, dur):
    """the keeper's voice: a soft electric piano with an octave of warmth under it and a little glass over it; it lasts as long as the light does"""
    f = hz(m); tail = .55; n = N(dur + tail); t = np.arange(n) / SR; I = 1.05 * np.exp(-t / .35) + .32; x = np.sin(TAU * f * t + I * np.sin(TAU * f * t)); x += .50 * np.sin(TAU * f / 2 * t + .5 * np.sin(TAU * f / 2 * t)) + .10 * np.sin(TAU * 2 * f * 1.001 * t) * np.exp(-t / .5) + .05 * np.sin(TAU * 4 * f * t) * np.exp(-t / .12)
    e = np.clip(t / .014, 0, 1) ** 1.5 * (.72 + .28 * np.exp(-t / .22)) * np.exp(-t / 3.2); e *= np.where(t < dur, 1, np.exp(-(t - dur) / .085)); return peak1(fade(x * e * (1 + .035 * np.sin(TAU * 4.6 * t)), .001, .05))
def star(m, dur, k):
    f = hz(m) * (1 + rng(k).uniform(-.0015, .0015)); t = tt(dur); x = np.sin(TAU * f * t) * np.exp(-t * 2.2) + .4 * np.sin(TAU * f * 1.0028 * t + 1) * np.exp(-t * 1.6) + .12 * np.sin(TAU * 2.76 * f * t) * np.exp(-t * 9); return peak1(fade(x * np.clip(t / .010, 0, 1), .001, .2))
def bowed(m, dur, k=0, cold=.5):
    """the blue: glass with a wet finger going round on it. Holds as long as you like. Stereo, RMS about .5"""
    f = hz(m); n = N(dur); t = np.arange(n) / SR; o = []
    for s in (0, 1):
        v = 1 + .0011 * wander(n, 2.1, k + s) + .0007 * np.sin(TAU * 4.1 * t + s); ph = TAU * np.cumsum(f * v) / SR; a = 1 + .22 * wander(n, 1.4, k + 5 + s) + .10 * np.sin(TAU * 5.3 * t + 2 * s)
        x = np.sin(ph) + .13 * np.sin(2 * ph + 1) + .07 * cold * np.sin(2.76 * ph) + .05 * cold * np.sin(4.1 * ph + 2) + .06 * res(white(n, k + 9 + s), min(f * 1.5, 9000), 6); o.append(x * a)
    return np.c_[o[0], o[1]] * .6
def pore(m, dur, k=0, hold=.25):
    """one of the seven: the same glass, but breathed on: a soft start, and then it stays faintly on"""
    n = N(dur); t = np.arange(n) / SR; e = np.clip(t / .035, 0, 1) ** 1.3 * (hold + (1 - hold) * np.exp(-t / .55)); x = bowed(m, dur, k, .8) * e[:, None]; x += st(.30 * np.sin(TAU * hz(m) * .5 * t) * np.exp(-t / .5) * np.clip(t / .03, 0, 1)); return peak1(fade(x, .001, .12))
def tank(m, dur, k=0):
    """a tank coming on: warm, round, and it stays on, breathing very slightly. RMS about .4"""
    f = hz(m); n = N(dur); t = np.arange(n) / SR; o = []
    for s in (0, 1): d = 1 + .0012 * (s - .5) + .0006 * wander(n, .8, k + s); ph = TAU * np.cumsum(f * d) / SR; o.append((np.sin(ph) + .30 * np.sin(2 * ph + .4) + .11 * np.sin(3 * ph + 1) + .05 * np.sin(4 * ph) + .22 * np.sin(ph / 2)) * (1 + .13 * np.sin(TAU * (.62 + .05 * k) * t + k + s) + .06 * wander(n, 2.3, k + 7)))
    return np.c_[o[0], o[1]] * .5 * (np.clip(t / .028, 0, 1) ** 1.3 * (.62 + .38 * np.exp(-t / .7)))[:, None]
# --------------------------------------------------------------------------------------------------------------------------------- the tug
def engine(dur, k, f=54., gravel=.5, load=0.):
    """the tug's hum, from inside it. f and load may be lines. RMS 1. Three things: the hum, the gravel (each stroke a little stronger or weaker than the last), and a loose panel that answers it"""
    n = N(dur); f = np.broadcast_to(np.asarray(f, float), (n,)); load = np.broadcast_to(np.asarray(load, float), (n,)); f = f * (1 + .004 * wander(n, 1.1, k) + .002 * wander(n, 9, k + 1)); ph = np.cumsum(f) / SR; o = []
    m = int(ph[-1] * 2) + 3; g = rng(k + 3).uniform(-1, 1, m); jit = g[(ph * 2).astype(int)]; w = (ph * 2) % 1; stroke = np.exp(-w * 5.5) * np.clip(w / .05, 0, 1) * (1 + .75 * jit)
    amps = [(h, h ** -.80 * (.8 + 2.0 * np.exp(-((h * 54 - 235) / 75.) ** 2) + 1.7 * np.exp(-((h * 54 - 470) / 100.) ** 2) + 1.0 * np.exp(-((h * 54 - 860) / 130.) ** 2)) * np.exp(-h / 20.)) for h in range(1, 26)]
    for s in (0, 1):
        x = rms1(sum(a * (1 + load * .07 * h) * np.sin(TAU * h * ph + h * 1.7 + .25 * s * h) for h, a in amps) * (1 + .22 * gravel * jit)); grit = rms1(filt(white(n, k + 5 + s), 280, 1700, 1) * stroke); panel = rms1(res(filt(stroke - stroke.mean(), 200, None, 1), 690 + 25 * s, 9) * (1 + .5 * wander(n, 3, k + 11 + s)))
        o.append(x + gravel * (.50 + .55 * load) * grit + gravel * (.16 + .30 * load) * panel + (.06 + .30 * load) * rms1(filt(white(n, k + 8 + s), 300, 2600, 1)))
    return rms1(np.c_[o[0], o[1]])
def hull_thump(k, dur=.8):
    """something shifting, through the hull"""
    r = rng(k); f = r.uniform(58, 84); x = modes(np.array([f, 2.3 * f, 3.9 * f, 6.1 * f, 9.2 * f]), (.45, .30, .22, .14, .08), (1, .7, .5, .32, .16), dur, k, .003) + .4 * filt(white(N(dur), k), 110, 700) * np.exp(-tt(dur) * 38); return peak1(fade(x, .001, .1))
def ratchet(dur, k, n0=9):
    """an iron handle pulling a cable over a toothed wheel"""
    x = np.zeros(N(dur + .15)); r = rng(k)
    for j in range(n0):
        i = N(dur * (j / n0) ** .82 + r.uniform(0, .004)); c = modes(np.array([890, 1610, 2540, 3900]) * r.uniform(.95, 1.05), (.030, .022, .016, .010), (.7, 1, .6, .35), .07, k + j); x[i:i + len(c)] += c[:len(x) - i] * r.uniform(.5, 1) * (.6 + .5 * j / n0)
    y = scrape(dur, k + 50, 500, 2600, 90, .5); x[:len(y)] += .35 * y; c = filt(white(N(.004), k + 60), 2500, 11000); x[:len(c)] += 1.1 * c * np.linspace(1, 0, len(c)); return peak1(x)
def shut_iron(dry=False):
    """the hood going home. The sound of Found, 15.72 s: a drum and a click. Not normalised: put it at the level it had there"""
    V.rng = np.random.default_rng(1572); t = V.timp(38, 1.2) * .5; c = V.click() * .9; t[:len(c)] += c; return t
def iron_down(k):
    V.rng = np.random.default_rng(1500 + k); n = int(.22 * SR); return V.bp(V.nz(n), 1200, 5200) * np.hanning(n) * .16
def grip(k=0, back=False):
    """the arms closing on the load: big and dull. The blow is at 0; the iron settles after it"""
    dur = 2.6; x = modes((43, 71, 118, 163, 236, 341, 487, 702), (1.1, .9, .7, .55, .42, .30, .2, .12), (.8, 1, .9, .8, .75, .55, .35, .2), dur, k, .002) + .9 * filt(white(N(dur), k), 90, 800) * np.exp(-tt(dur) * 26); r = rng(k + 1); n = len(x)
    for j, a in enumerate((.17, .39, .78, 1.24)):
        i = N(a); c = modes(np.array([190, 330, 560, 940]) * r.uniform(.8, 1.2), (.35, .26, .18, .1), (.6, .8, .5, .3), .5, k + j + 2); x[i:i + len(c)] += c[:n - i] * .32 * .62 ** j
    return peak1(fade(x, .0008, .4))
def heart(k=0, hard=1.):
    """two knocks. There is some of it above 200 Hz, so that a small speaker has a heart too"""
    x = np.zeros(N(.42))
    for at, f, g in ((0, 58, 1.), (.135, 70, .62)): m = N(.2); t = np.arange(m) / SR; y = np.sin(TAU * (f * t + 1.1 * (1 - np.exp(-t * 34)))) * np.exp(-t * 21) + hard * .42 * filt(white(m, k + int(at * 100)), 190, 620) * np.exp(-t * 48); i = N(at); x[i:i + m] += y[:len(x) - i] * g * np.clip(t[:len(x) - i] / .002, 0, 1)
    return peak1(fade(x, .001, .05))
def slab(k, f=170., dur=.16, bright=.5, body=1.):
    """hard against hard, and dead: it stops as if somebody had put a hand on it"""
    r = rng(k); q = np.array([1, 1.83, 2.9, 4.2, 6.1, 9.3, 13.7, 19.1]) * r.uniform(.95, 1.05, 8); a = np.array([1, .9, .8, .7, .55 * bright + .2, bright * .5, bright * .35, bright * .2]); a[0] *= body; n = N(dur); t = np.arange(n) / SR
    x = modes(f * q, np.array([.30, .24, .2, .16, .12, .09, .06, .04]), a, dur, k, .0004) + 1.1 * filt(white(n, k), 200, 4500, 1) * np.exp(-t * 55) + bright * .8 * filt(white(n, k + 1), 2200, 9500) * np.exp(-t * 160); return peak1(fade(np.tanh(x * 1.6), .0004, .018))
def crunch(dur, k, f0=70., f1=150.):
    """iron folding: it gives way in jerks, and then it does not move any more"""
    n = N(dur); u = np.arange(n) / n; r = rng(k); ph = np.cumsum(f0 * (f1 / f0) ** u * (1 + .25 * wander(n, 30, k))) / SR; g = r.uniform(.2, 1, int(ph[-1]) + 3)[ph.astype(int)]; w = ph % 1; src = np.exp(-w * 9) * g; src = src - filt(src, None, 60)
    x = sum(a * res(src, f, Q) for f, Q, a in ((310, 5, 1.), (620, 7, .9), (1130, 9, .8), (2170, 10, .5), (3600, 10, .28))) + .20 * filt(white(n, k + 1), 700, 5000) * g * np.exp(-w * 4); return peak1(fade(np.tanh(2.2 * peak1(x)) * (1 - .45 * u), .0006, .012))
def strike(k, dur=.11):
    """iron across stone, with sparks in it"""
    n = N(dur); t = np.arange(n) / SR; x = modes((410, 1090, 2380, 3170, 4760, 6900), (.10, .09, .08, .07, .05, .03), (.8, .8, .8, .7, .5, .3), dur, k, .0003) + 1.4 * filt(white(n, k), 1800, 9000) * np.exp(-t * 48); return peak1(fade(x, .0003, .02))
def dull(k, f=120.):
    """something soft against something hard"""
    n = N(.14); t = np.arange(n) / SR; return peak1(fade(np.sin(TAU * (f * t + .9 * (1 - np.exp(-t * 50)))) * np.exp(-t * 42) + .9 * filt(white(n, k), 180, 900) * np.exp(-t * 70), .0006, .03))
def palm(k):
    """a bare hand laid flat on something that is not glass: the heel of it, the fingers, and the skin settling"""
    n = N(.6); t = np.arange(n) / SR; x = np.zeros(n)
    for at, g, f in ((0, 1., 215), (.034, .55, 260), (.052, .45, 290), (.066, .40, 310), (.081, .30, 330)): i = N(at); u = t[:n - i]; x[i:] += g * (np.sin(TAU * f * u) * np.exp(-u * 62) * np.clip(u / .003, 0, 1) + .55 * filt(white(n - i, k + int(at * 1000)), 260, 1700) * np.exp(-u * 85) * np.clip(u / .002, 0, 1))
    s = filt(white(n, k + 1), 900, 4200) * np.clip((t - .07) / .08, 0, 1) * np.exp(-np.maximum(t - .15, 0) * 11) * (.4 + .6 * np.abs(wander(n, 60, k + 2))); return peak1(fade(np.tanh(1.6 * x) + .12 * s, .001, .08))
def swallow(k):
    """a throat, when there was something to say"""
    n = N(.42); t = np.arange(n) / SR; x = np.zeros(n); a = modes((1350, 2300), (.012, .008), (1, .5), .03, k); x[N(.01):N(.01) + len(a)] += a * .5; u = np.clip((t - .045) / .10, 0, 1); f = 430 * (185 / 430) ** u; g = np.exp(-((t - .10) / .034) ** 2); y = np.sin(TAU * np.cumsum(f) / SR); x += .9 * (y + .45 * np.sin(2 * TAU * np.cumsum(f) / SR)) * g + .35 * filt(white(n, k), 350, 1500) * g; b = modes((980, 1750), (.016, .010), (1, .5), .04, k + 1); i = N(.215); x[i:i + len(b)] += b * .35; return peak1(fade(x, .001, .05))
def card(dur, k, lo=900, hi=6500, density=85, when=(1.5, 1.5)):
    """stiff old paper: friction, and the fibres giving way one at a time"""
    n = N(dur); r = rng(k); t = np.arange(n) / SR / dur; m = max(3, int(dur * density)); i = (n * .96 * r.beta(*when, m)).astype(int); z = np.zeros(n); z[i] = r.normal(0, 1, m) * (.15 + r.random(m) ** 3 * 2.2); x = filt(z, lo, hi, 1) + .7 * res(z, 1450, 5) + .5 * res(z, 2750, 6); a, b = when; e = t ** (a - 1) * (1 - t) ** (b - 1); return peak1(fade(np.tanh(4.5 * peak1(x)) + .30 * peak1(filt(white(n, k + 1), lo * 1.4, hi, 1)) * e / max(e.max(), 1e-9) * (.4 + .6 * np.abs(wander(n, 40, k + 2))), .002, .02))
def snap(k):
    """the card goes flat all at once: a tick, and a little air under it"""
    n = N(.16); t = np.arange(n) / SR; x = modes((620, 1540, 2850, 4300), (.030, .020, .013, .008), (.8, 1, .7, .45), .16, k, .0003) + 1.1 * filt(white(n, k), 700, 7000, 1) * np.exp(-t * 90) + .30 * filt(white(n, k + 1), 1800, 7000, 1) * np.exp(-t * 26); return peak1(fade(x, .0003, .04))
def puff(k, dur=.5):
    """a little gas let go, to turn her"""
    n = N(dur); t = np.arange(n) / SR; return peak1(fade((filt(white(n, k), 260, 1500, 1) + .4 * filt(white(n, k + 1), 1500, 5000, 1)) * np.clip(t / .025, 0, 1) * np.exp(-np.maximum(t - dur * .45, 0) * 14), .002, .06))
def servo(dur, k):
    """the arms coming round: a motor working against something heavy"""
    n = N(dur); u = np.arange(n) / n; f = 92 + 34 * np.minimum(u * 5, 1) - 26 * np.clip((u - .82) / .18, 0, 1) + 3 * wander(n, 4, k); ph = np.cumsum(f) / SR; x = sum(np.sin(TAU * h * ph + h) / h ** .7 * (1 + 1.6 * np.exp(-((h * 110 - 620) / 160.) ** 2)) for h in range(1, 14)) * (.8 + .2 * np.sin(TAU * ph / 7)); return peak1(fade(x + 1.2 * rms1(filt(white(n, k + 1), 300, 2200, 1)) * (.4 + .6 * np.abs(wander(n, 26, k + 2))), .08, .05))
def near_wall(x, d0, d1, g=.75):
    """x and its reflection from something flat that comes nearer: d0 and d1 are the delays at the start and the end, seconds"""
    n = len(x); t = np.arange(n, dtype=float); d = d0 * (d1 / d0) ** (np.arange(n) / n) * SR; out = np.array(x, float); lvl = np.linspace(.15, 1, n) * g
    for c in (0, 1): out[:, c] += np.interp(t - d, t, x[:, c], left=0.) * lvl
    return out
def passing(k, d=.95, f=172.):
    """a ring of the tunnel going past at speed: air and a hum, high as it comes, low as it goes, and gone to either side"""
    n = N(d); t = np.arange(n) / SR; u = (t - .36 * d) / (.15 * d); e = np.where(u < 0, np.exp(-.9 * u * u), np.exp(-.62 * u)); g = np.tanh(u * .9); dop = 2 ** (-.45 * g); ph = np.cumsum(dop); L = int(ph[-1]) + 9; air = lambda j: np.interp(ph, np.arange(L), filt(white(L, k + j), 260, 2100, 1)); mid = air(0); w = np.clip(.25 + .5 * u, 0, 1); o = []
    for c in (0, 1): p = TAU * f * ph / SR; o.append((mid * (1 - .75 * w) + air(1 + c) * w) + .55 * (np.sin(p + c * w) + .6 * np.sin(1.5 * p + 1 + c * w) + .35 * np.sin(2 * p + 2) + .2 * np.sin(3 * p)))
    return peak1(fade(np.c_[o[0], o[1]] * e[:, None], .02, .12))
def glint(m, k, d=.5):
    """light on the edge of something hard: a struck point, no body"""
    f = hz(m); return peak1(fade(modes((f, 2.41 * f, 4.2 * f), (d, d * .5, d * .25), (1, .45, .2), d, k, .0006), .0004, .08))
def hinge(k, d=.17, f=1240.):
    """an iron hook moving in its ring: a very small dry creak"""
    n = N(d); u = np.arange(n) / n; ph = np.cumsum((128 - 52 * u) * (1 + .10 * wander(n, 40, k))) / SR; q = np.exp(-(ph % 1) * 8) * (.55 + .45 * wander(n, 50, k + 1)); q = q - q.mean(); return peak1(fade((res(q, f, 9) + .7 * res(q, f * 1.71, 11) + .35 * res(q, f * 2.6, 12)) * np.sin(np.pi * u) ** .8, .004, .03))
def dust(dur, k, m=46):
    """grains coming down off a wall that nobody has touched"""
    n = N(dur); r = rng(k); x = np.zeros(n); g = _grain(k)
    for a in np.sort(r.beta(1.1, 2.4, m)) * dur * .96: i = int(a * SR); x[i:i + len(g)] += g[:n - i] * r.uniform(.15, 1) ** 2 * r.choice((-1, 1))
    return peak1(fade(x, .001, .05))
def _grain(k): return modes((3100, 4700, 6900), (.006, .004, .003), (1, .7, .4), .012, k)
def groan(dur, k, f0=210., f1=58.):
    """a great weight dragged off a hard edge: it sticks and slips, thousands of times, slower and slower"""
    n = N(dur); u = np.arange(n) / n; f = f0 * (f1 / f0) ** (u ** 1.15) * (1 + .05 * wander(n, 5, k) + .03 * wander(n, 23, k + 1)); ph = np.cumsum(f) / SR; m = int(ph[-1]) + 3; g = rng(k + 2).uniform(.45, 1, m)[ph.astype(int)]; w = ph % 1
    src = (1 - w) ** 3 * g - .25; src = src - src.mean(); y = np.zeros(n)
    for c, Q, a in ((1.9, 5, 1.), (3.4, 7, .8), (6.3, 8, .5), (10.5, 8, .26)):                                                                                                     # the hollow thing it is made of, sinking with it
        for j in range(12): i0, i1 = n * j // 12, n * (j + 1) // 12 + N(.05); seg = src[max(0, i0 - N(.05)):i1]; fr = min(f[min(n - 1, (i0 + i1) // 2)] ** .55 * 118 ** .45 * c, 9000); z = res(seg, fr, Q); w2 = np.ones(len(z)); r_ = min(N(.05), len(z)); w2[:r_] = np.linspace(0, 1, r_) if j else 1; w2[-r_:] = np.linspace(1, 0, r_) if j < 11 else 1; y[max(0, i0 - N(.05)):max(0, i0 - N(.05)) + len(z)] += (z * w2)[:n - max(0, i0 - N(.05))] * a
    y = rms1(y) + .22 * rms1(filt(white(n, k + 3), 300, 2400, 1)) * (.3 + .7 * np.abs(wander(n, 14, k + 4))); return peak1(fade(y, .06, .5))
# --------------------------------------------------------------------------------------------------------------------------------- draft 2: what they remember
def _r(f, f0, Q): return 1 / np.sqrt(1 + (Q * (f / f0 - f0 / f)) ** 2)
def hum(dur, m=57., k=5, to=(), scoop=.6, vib=1.):
    """somebody humming with their mouth shut: a woman's low note, warm, nearly all of it in the first two partials. to: ((second, note), ...), other notes, joined as a voice joins them"""
    n = N(dur); t = np.arange(n) / SR; r = rng(k); p = np.full(n, float(m)); was = float(m)
    for a, q in to: u = np.clip((t - a) / .15, 0, 1); p += (q - was) * u * u * (3 - 2 * u); was = q
    vb = np.sin(TAU * np.cumsum(5.0 + .35 * wander(n, 1.5, k + 2)) / SR) * np.clip((t - .30) / .6, 0, 1) * vib; p = p - scoop * np.exp(-t / .055) + .035 * wander(n, 6, k) + .08 * wander(n, 1.3, k + 1) + .19 * vb; f = hz(p); ph = TAU * np.cumsum(f) / SR; x = np.zeros(n)
    for h in range(1, 13): fh = h * f; x += h ** -1.15 * (_r(fh, 262, 1.5) + .22 * _r(fh, 1010, 5) + .10 * _r(fh, 2200, 7) + .015) * (1 - .65 * _r(fh, 710, 3)) * np.sin(h * ph + r.uniform(0, TAU))
    return peak1((x + .035 * filt(white(n, k + 3), 220, 900, 1)) * np.clip(t / .12, 0, 1) ** 1.3 * (1 + .06 * wander(n, 5, k + 4) + .05 * vb))
def mask_ear(x, f=630.):
    """the world from inside a mask: rubber over everything, and the canister's own note"""
    return filt(x, 100, 760, 2) + .75 * res(filt(x, 150, 2600, 1), f, 2.6) + .22 * res(x, 1330, 6)
def seat_mask(k=0):
    """a rubber mask put on a face, from inside it: the catch at the rim, the rubber meeting skin, a little air pushed out past the cheeks, and it holds"""
    n = N(.42); t = np.arange(n) / SR; x = np.zeros(n); r = rng(k)
    def lay(y, at, g): i = N(at); y = y[:n - i]; x[i:i + len(y)] += y * g
    lay(modes((1710, 2690, 4100, 6200), (.030, .022, .014, .009), (.8, 1, .6, .35), .06, k, .0002), 0, .85); m = N(.12); u = np.arange(m) / SR; lay(np.sin(TAU * (128 * u + .55 * (1 - np.exp(-u * 45)))) * np.exp(-u / .026) + .8 * filt(white(m, k + 1), 240, 1300) * np.exp(-u / .014), .010, 1.)
    m = N(.17); u = np.arange(m) / m; z = filt(white(m, k + 2), 300, 3200, 1); lay((z * (1 - u) + filt(z, None, 520, 2) * 2.2 * u) * np.sin(np.pi * u ** .55) ** 1.3 * (.55 + .45 * np.sin(TAU * np.cumsum(np.linspace(88, 46, m)) / SR)), .045, .42)
    lay(modes((610, 1240, 2080, 3300), (.030, .020, .013, .008), (.8, 1, .7, .3), .06, k + 3, .0003), .185, .60); return peak1(fade(x, .0002, .06))
def leather(dur, k, when=.6, f=1.):
    """a glove closing: hide drawn over hide. It sticks and lets go, almost slowly enough to count"""
    n = N(dur); u = np.arange(n) / n; ph = np.cumsum(np.maximum(16, 46 + 92 * np.exp(-((u - when) / .20) ** 2) + 26 * wander(n, 16, k))) / SR; g = rng(k + 1).uniform(.12, 1, int(ph[-1]) + 3)[ph.astype(int)]; q = np.exp(-(ph % 1) * 10) * g; q = q - filt(q, None, 40)
    x = sum(a * res(q, f * c, Q) for c, Q, a in ((340, 6, 1.), (620, 8, .95), (1090, 9, .75), (1880, 10, .5), (3050, 9, .25))); return peak1(fade((peak1(x) + .16 * peak1(filt(white(n, k + 2), 800, 4600, 1)) * (.3 + .7 * np.abs(wander(n, 34, k + 3)))) * np.sin(np.pi * np.clip(u, 0, 1) ** .8) ** .8, .006, .012))
def blow(k=0, dur=.19):
    """a gloved hand let fall on a shoulder. One low hit, and nothing after it"""
    n = N(dur); t = np.arange(n) / SR; x = 1.1 * np.sin(TAU * (56 * t + 1.25 * (1 - np.exp(-t * 32)))) * np.exp(-t / .062) + modes((141, 226, 338, 507), (.20, .17, .13, .08), (.9, 1.25, 1., .5), dur, k, .0012) + 1.7 * filt(white(n, k), 190, 1500) * np.exp(-t / .013); return peak1(fade(np.tanh(1.6 * x), .0008, .05))
def _wave(n, T, first=.035): t = np.arange(n) / SR; return ((t + first) / first) ** -.5 * np.exp(-t / T)
def stamp(k=0, T=.34, dur=1.4):
    """ten thousand boots, once. The first ranks are a blow; the others are further off, so they arrive later and darker, and it goes away from you like a wave. Stereo"""
    n = N(dur); t = np.arange(n) / SR; r = rng(k); m = N(.2); u = np.arange(m) / SR; o = []; body = .8 * np.sin(TAU * (47 * t + 1.5 * (1 - np.exp(-t * 26)))) * np.exp(-t / .10)
    for c in (0, 1):
        z = np.zeros(n)
        for a in np.abs(r.normal(.010, .009, 90)): z[N(a)] += r.uniform(.3, 1)
        foot = .7 * np.sin(TAU * (84 * u + .5 * (1 - np.exp(-u * 40)))) * np.exp(-u / .030) + 2.1 * filt(white(m, k + 40 + c), 190, 1100) * np.exp(-u / .024) + .8 * filt(white(m, k + 42 + c), 1100, 5200) * np.exp(-u / .008); near = signal.oaconvolve(z, foot)[:n]; y = near / np.abs(near).max() + .7 * body
        for j, (a, b, lo, hi, g) in enumerate(((0, .09, 90, 4200, 1.), (.05, .20, 90, 2300, 1.), (.14, .42, 80, 1200, 1.), (.30, 1.35, 70, 700, 2.4))): w = np.clip((t - a) / max(.6 * (b - a), .01), 0, 1) * np.clip((b - t) / (.5 * (b - a)), 0, 1) if a else np.clip((b - t) / .05, 0, 1); y += .62 * g * rms1(filt(white(n, k + 7 * j + c), max(lo, 130), hi, 1)) * w * _wave(n, T) * (1 + .35 * wander(n, 60, k + j + 3 * c))
        o.append(y)
    return peak1(fade(np.tanh(1.5 * np.c_[o[0], o[1]]), .0006, .25))
def lamps_on(k=0, T=.10, dur=.7, many=700):
    """ten thousand lamp shutters, just after: the same wave, in iron. Stereo"""
    n = N(dur); r = rng(k); o = np.zeros((n, 2)); at = np.r_[np.abs(r.normal(.006, .006, 60)), r.exponential(T, many) + .008]; kern = [peak1(modes(np.array([1380, 2240, 3400, 4900]) * z, (.050, .036, .024, .014), (.9, 1, .6, .35), .06, k + j, .0002)) for j, z in enumerate((1., .91, 1.08, .84))]
    for j, a in enumerate(at):
        i = N(a)
        if i < n - 1: y = kern[j % 4][:n - i] * (a + .02) ** -.5 * r.uniform(.3, 1) * .3; p = r.uniform(-1, 1) * min(1, .3 + a / .12); o[i:i + len(y)] += y[:, None] * np.array([np.cos((p + 1) * np.pi / 4), np.sin((p + 1) * np.pi / 4)])
    t = np.arange(n) / SR; return peak1(fade(o * (1 - np.clip(t / .5, 0, .6))[:, None] + .5 * filt(o, None, 1500, 1), .0003, .15))
def staff(k=0):
    """the iron foot of a tall staff, set down on hard ground by somebody who is not in a hurry"""
    n = N(1.1); t = np.arange(n) / SR; return peak1(fade(np.tanh(1.3 * (modes((88, 171, 396, 640, 1150, 2310, 3900), (.40, .36, .30, .22, .12, .06, .03), (1, .95, .8, .55, .4, .3, .2), 1.1, k, .0005) + .7 * filt(white(n, k), 180, 2800) * np.exp(-t / .009))), .0004, .2))
def tread(k, many=0., spread=.010):
    """one step of a row of seven, all in step; many 0..1: how much of the rest of them is behind it. Stereo, the row from left to right"""
    n = N(.5); o = np.zeros((n, 2)); r = rng(k)
    for j in range(7): y = boot(k + j, 'stone', r.uniform(.8, 1.)); i = N(abs(r.normal(0, spread))); y = y[:n - i]; p = -.75 + .25 * j; o[i:i + len(y)] += (y * r.uniform(.6, 1))[:, None] * np.array([np.cos((p + 1) * np.pi / 4), np.sin((p + 1) * np.pi / 4)])
    o = peak1(o); o = peak1(o + 2.6 * filt(o, 330, None, 1)); s = stamp(k + 90, .09, .5); s = peak1(s + 1.2 * filt(s, 300, None, 1)); return peak1(fade(np.tanh(1.7 * (o * (1 - .6 * many) + many * filt(s, None, 1300, 1))), .0004, .1))
def in_glass(x):
    """the organ, inside a lens: what is left of it is the partials that glass has too (the eighth of each of its notes), and a little of the rest through the rubber"""
    y = filt(x, 500, None, 1); return .10 * filt(mask_ear(x), 180, None, 1) + sum(a * res(y, f, 60) for f, a in ((hz(86), 1.6), (hz(93), 2.2), (hz(99), 2.6), (hz(105), 2.)))
# --------------------------------------------------------------------------------------------------------------------------------- draft 2: the chase
def burn(dur, k, f, power):
    """the engines from outside: fire, with the tug's own note in it. f and power (0..1) are lines. Stereo, RMS about .3 at full power"""
    n = N(dur); f = np.broadcast_to(np.asarray(f, float), (n,)); p = np.clip(np.broadcast_to(np.asarray(power, float), (n,)), 0, 1.2); ph = np.cumsum(f * (1 + .006 * wander(n, 8, k))) / SR; g = rng(k + 1).uniform(.55, 1.45, int(ph[-1] * 2) + 3)[(ph * 2).astype(int)]; w = (ph * 2) % 1; tone = rms1(sum(np.sin(TAU * h * ph + h) * h ** -.62 * (1 + 1.4 * np.exp(-((h * 110 - 460) / 170.) ** 2)) for h in range(1, 22))); o = []
    for c in (0, 1):
        z = white(n, k + 10 + c); low = rms1(filt(z, 70, 420, 1)); mid = rms1(filt(white(n, k + 12 + c), 420, 2100, 1)); high = rms1(filt(white(n, k + 14 + c), 2100, 9000, 1)); cr = np.maximum(wander(n, 420, k + 16 + c), 0) ** 3 * 2.2; o.append(tone * (.8 + .25 * (g - 1)) * p ** .7 + (.75 * low + .85 * mid * (.55 + .45 * np.exp(-w * 3) * g * 1.6) + .42 * high * p * (.5 + cr)) * p ** 1.2)
    return np.tanh(np.c_[o[0], o[1]] * .42) * .9
def arc(ratio, k, base=60.):
    """an arc lamp, close: mains, hard-edged, and the coals frying at twice that. ratio: its pitch, a line; at 1 it is the hum of everything in this film that looks"""
    n = len(ratio); ph = np.cumsum(base * ratio) / SR; x = sum(np.sin(TAU * j * ph + .7 * j * j) / j ** (.55 if j < 9 else .9) for j in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16)); f = filt(white(n, k), 2300, 7800, 1) * np.abs(np.sin(TAU * ph)) ** 5 * (.45 + .55 * np.abs(wander(n, 19, k + 1))); return peak1(rms1(x) + .30 * rms1(f))
def ring_iron(k, f=200., dur=.34, sweep=(-.95, .95)):
    """one ring of it going by the lens, very close: struck iron and shoved air, from one side to the other. Stereo"""
    r = rng(k); n = N(dur); u = np.arange(n) / n; e = np.where(u < .30, np.exp(-((u - .30) / .055) ** 2), np.exp(-(u - .30) * 7.5)); q = np.array([1, 1.52, 2.11, 2.83, 3.9]) * r.uniform(.96, 1.04, 5) * f; dop = np.cumsum(2 ** (-.22 * np.tanh((u - .33) * 9))) / SR; x = sum(a * np.sin(TAU * b * dop + r.uniform(0, 6)) for b, a in zip(q, (1, .85, .65, .45, .25))) + 1.5 * filt(white(n, k), 220, 2600, 1) * np.exp(-((u - .30) / .10) ** 2) + .5 * filt(white(n, k + 1), 60, 200, 1) * 2.
    p = sweep[0] + (sweep[1] - sweep[0]) * (.5 + .5 * np.tanh((u - .33) * 7)); return peak1(fade(np.c_[x * np.cos((p + 1) * np.pi / 4), x * np.sin((p + 1) * np.pi / 4)] * e[:, None], .004, .05))
def pour(dur, k, rate, f=196.):
    """a body made of rings, going past without a gap. rate: rings a second, a line. Stereo"""
    n = N(dur); rate = np.broadcast_to(np.asarray(rate, float), (n,)); ph = np.cumsum(rate) / SR; o = np.zeros((n + N(.5), 2)); V_ = [ring_iron(k + 3 * j, f * z, .34) for j, z in enumerate((1., 1.06, .94, 1.12, .98, 1.03, .90))]; r = rng(k)
    for j in range(int(ph[-1])): i = int(np.searchsorted(ph, j + 1)); y = V_[(j * 3) % 7]; o[i:i + len(y)] += y * r.uniform(.6, 1) * (1.35 if j % 4 == 0 else 1.)
    t = np.arange(n) / SR; w = ph % 1; bed = np.stack([rms1(filt(white(n, k + 50 + c), 55, 330, 1)) + .7 * rms1(filt(white(n, k + 52 + c), 330, 1900, 1)) * (.4 + .6 * np.exp(-w * 3.)) for c in (0, 1)], 1); return peak1(peak1(o[:n]) + .055 * bed)
def beat(k, hard=1., note=38):
    """the pulse: a ring gone by, and the push of the engine with it. From the right to the left. Stereo"""
    n = N(.24); t = np.arange(n) / SR; f = hz(note); kick_ = np.sin(TAU * (f * .72 * t + 1.35 * (1 - np.exp(-t * 34)))) * np.exp(-t / .052); body = modes((f * 2, f * 3.02, f * 4.1, f * 6.2, f * 9.1), (.16, .15, .12, .09, .05), (.7, 1., .9, .7, .45), .24, k, .0008); air = filt(white(n, k), 350, 3400, 1) * np.clip(t / .006, 0, 1) * np.exp(-t / (.030 + .018 * hard)); p = .7 - 1.5 * np.clip(t / .16, 0, 1); a = np.c_[np.cos((p + 1) * np.pi / 4), np.sin((p + 1) * np.pi / 4)]; return peak1(fade(np.tanh(1.4 * (st(.85 * kick_ + 1.05 * body) + 1.9 * hard * air[:, None] * a)), .0006, .06))
def smash(k, pieces=16, size=1.):
    """a ring as long as a street, met by something that does not slow down: the blow, the tearing, and then the pieces going away to both sides, turning, each with its own note. Stereo"""
    dur = 2.6; n = N(dur); t = np.arange(n) / SR; r = rng(k); x = modes(np.array([49, 83, 127, 186, 271, 398, 590, 871, 1290]) / size, np.array([.9, .8, .62, .5, .38, .28, .2, .13, .08]), (.9, 1, 1, .95, .85, .7, .5, .35, .2), dur, k, .0008) + 1.5 * filt(white(n, k), 110, 1500, 1) * np.exp(-t / .055) + .8 * filt(white(n, k + 1), 1500, 8000, 1) * np.exp(-t / .030); c = crunch(.34, k + 2, 58, 210); x[:len(c)] += .9 * c; o = st(np.tanh(1.9 * peak1(x)) * .9)
    for j in range(pieces):
        at = .02 + .42 * r.random() ** 1.6; d = r.uniform(.6, 1.7); m = N(d); u = np.arange(m) / SR; f = 170 * 2 ** (2.6 * r.random()); y = modes(np.array([1, 1.49, 2.31, 3.4, 4.6]) * f * r.uniform(.97, 1.03, 5), d * np.array([.95, .8, .55, .35, .22]), (1, .8, .55, .4, .25), d, k + 20 + j, .0008); y = y * (.55 + .45 * np.sin(TAU * r.uniform(2.2, 6.5) * u + r.uniform(0, 6))) / (1 + 1.5 * u) * r.uniform(.3, .9); s = 1 if j % 2 else -1; p = s * np.clip(.25 + 1.1 * u, 0, 1); i = N(at); y = np.c_[y * np.cos((p + 1) * np.pi / 4), y * np.sin((p + 1) * np.pi / 4)][:n - i]; o[i:i + len(y)] += .62 * y
    return peak1(fade(o, .0005, .5))
def teeth(k, many=9, spread=.055, hollow=1.):
    """rows of teeth come together: a run of hard clacks too quick to count, and the hollow they shut in"""
    n = N(.55); t = np.arange(n) / SR; x = np.zeros(n); r = rng(k)
    for j in range(many): i = N(spread * (j / many) ** .75 + r.uniform(0, .002)); y = slab(k + j, 300 * 1.16 ** (j % 5) * r.uniform(.94, 1.06), .10, .8); x[i:i + len(y)] += y * (1. if j == 0 else r.uniform(.45, .9))
    i = N(spread * .8); u = t[:n - i]; x[i:] += hollow * (1.1 * np.sin(TAU * (74 * u + .9 * (1 - np.exp(-u * 30)))) * np.exp(-u / .075) + modes((131, 204, 322), (.24, .18, .12), (1., .8, .5), len(u) / SR, k + 40, .001)[:len(u)] + .8 * filt(white(len(u), k + 41), 140, 900, 1) * np.exp(-u / .045)); return peak1(fade(np.tanh(1.5 * x), .0004, .12))
def tear(dur, k, f0=120., f1=640.):
    """iron torn off iron: it holds, and holds less, faster and faster, and lets go"""
    x = groan(dur, k, f0, f1); n = len(x); u = np.arange(n) / n; x = x * (.35 + .65 * u ** 1.4); c = crunch(min(.30, dur), k + 1, 90, 260); x[-len(c):] += .8 * c; h = filt(white(n, k + 2), 2500, 9000, 1) * u ** 3; return peak1(fade(np.tanh(1.8 * peak1(x)) + .25 * peak1(h), .004, .02))
def skid(dur, k, speed=1.):
    """a hull going on its belly over something harder than it is. speed: a line, 1 is fast. Stereo: a shriek that wanders, the grit under it, and the whole ship shaking"""
    n = N(dur); v = np.broadcast_to(np.asarray(speed, float), (n,)); o = []; t = np.arange(n) / SR; jolt = np.clip(.62 + .55 * wander(n, 21, k + 1) + .30 * wander(n, 57, k + 2), .12, 1.5); cry = 0
    for j, (f, a) in enumerate(((640, .8), (1130, 1.), (1870, .8), (2950, .5))): fr = f * (.55 + .45 * v) * (1 + .055 * wander(n, 7, k + 20 + j) + .03 * wander(n, 31, k + 30 + j)); ph = np.cumsum(fr) / SR; s = 2 * (ph % 1) - 1; cry = cry + a * (np.sin(TAU * ph) + .35 * np.sin(2 * TAU * ph + 1)) * np.clip(wander(n, 9, k + 40 + j) + .35, 0, 1.2)
    ph = np.cumsum((92 + 46 * v) * (1 + .22 * wander(n, 26, k + 5))) / SR; g = rng(k + 6).uniform(.15, 1, int(ph[-1]) + 3)[ph.astype(int)]; q = np.exp(-(ph % 1) * 8) * g; q = q - filt(q, None, 50); hull = sum(a * res(q, f, Q) for f, Q, a in ((185, 4, 1.), (310, 5, 1.), (560, 6, .9), (980, 7, .6)))
    for c in (0, 1): grit = rms1(filt(white(n, k + 60 + c), 500, 3600, 1)) * jolt + .55 * rms1(filt(white(n, k + 62 + c), 3600, 11000, 1)) * jolt ** 2; o.append(1.05 * rms1(cry) * (.35 + .65 * jolt) + .80 * grit + .62 * rms1(hull) * (.6 + .4 * jolt) + .35 * rms1(filt(white(n, k + 64 + c), 60, 240, 1)))
    return np.tanh(np.c_[o[0], o[1]] * .5 * (v ** .6)[:, None])
def crackle(dur, k, rate, pan=0., wide=.8, lo=1.):
    """sparks: each one a pop too short to have a note. rate: how many a second, a line; pan: where they are, a line. Stereo"""
    n = N(dur); rate = np.broadcast_to(np.asarray(rate, float), (n,)); r = rng(k); hit = np.flatnonzero(r.random(n) < rate / SR); a = r.random(len(hit)) ** 3 * r.choice((-1, 1), len(hit)); p = np.clip(np.broadcast_to(np.asarray(pan, float), (n,))[hit] + wide * r.uniform(-1, 1, len(hit)), -1, 1); o = np.zeros((n, 2)); which = r.integers(0, 4, len(hit))
    for j, (f0, f1, d) in enumerate(((1500, 5200, .0030), (2600, 8000, .0018), (4200, 12000, .0011), (850, 2600, .0055))):
        m = which == j; z = np.zeros((n, 2)); np.add.at(z, (hit[m], 0), a[m] * np.cos((p[m] + 1) * np.pi / 4)); np.add.at(z, (hit[m], 1), a[m] * np.sin((p[m] + 1) * np.pi / 4)); u = np.arange(N(d * 7)) / SR; kern = peak1(filt(rng(k + 70 + j).normal(0, 1, len(u)) * np.exp(-u / d), f0 * lo, f1, 1)); o += np.c_[signal.oaconvolve(z[:, 0], kern)[:n], signal.oaconvolve(z[:, 1], kern)[:n]]
    return o
def patter(dur, k, rate, pan=0., wide=.7):
    """sparks coming down on something hard: each lands, jumps, lands again closer, and is out. rate: a line. Stereo"""
    n = N(dur); rate = np.broadcast_to(np.asarray(rate, float), (n,)); r = rng(k); o = np.zeros((n, 2))
    for i in np.flatnonzero(r.random(n) < rate / SR):
        f = r.uniform(2100, 5200); g = r.random() ** 1.8 * .9 + .1; gap = r.uniform(.07, .17); p = np.clip(pan + wide * r.uniform(-1, 1), -1, 1); at = i
        for _ in range(r.integers(1, 5)):
            y = modes((f, f * 1.62, f * 2.4), (.012, .007, .004), (1, .6, .3), .018, int(i) % 9973, .0001); y = y[:max(0, n - at)]; o[at:at + len(y)] += (y * g)[:, None] * np.array([np.cos((p + 1) * np.pi / 4), np.sin((p + 1) * np.pi / 4)]); at += N(gap); g *= .52; gap *= .62; f *= 1.01
            if at >= n: break
    return o
FLAT = 65.5                                                 # between F and F sharp, on a D: neither one thing nor the other. Nothing else in the film is on it
def flat(dur):
    """the derelict: one tone. No overtones, no beginning to speak of, no end, no room"""
    t = tt(dur); return fade(np.sin(TAU * hz(FLAT) * t), .003, .003)
def relay(k):
    """a small relay letting go: two contacts and a spring, in the tin box it lives in"""
    x = np.zeros(N(.24)); tin = modes((590, 905, 1310, 1960), (.15, .13, .10, .06), (.7, 1., .8, .5), .22, k + 2, .0004) * .42; x[N(.0005):N(.0005) + len(tin)] += tin; a = modes((2150, 3420, 5200, 880), (.010, .007, .004, .016), (1, .8, .5, .6), .04, k, .0001); x[:len(a)] += a; b = modes((1760, 2900, 640), (.012, .008, .020), (.8, .5, .7), .05, k + 1, .0001); i = N(.013); x[i:i + len(b)] += b * .6; return peak1(fade(np.tanh(1.6 * x), .0002, .05))
def spit(k, dur=.34, at=((0., 1.), (.10, .62), (.206, .45))):
    """a torn cable spitting: most of it at once, and then twice more, less each time. An arc that strikes and buzzes, and what it throws"""
    n = N(dur); t = np.arange(n) / SR; ph = (t * 118 * (1 + .06 * wander(n, 22, k))) % 1; g = np.exp(-ph * 5) * np.clip(1.1 * wander(n, 27, k + 1) + .55, 0, 1.2); buzz = filt(white(n, k), 700, 7500, 1) * g + .8 * res(g - g.mean(), 236, 5) + .5 * res(g - g.mean(), 1420, 6); e = sum(g_ * np.exp(-np.maximum(t - a, 0) / (.030 + .045 * g_)) * (t >= a) for a, g_ in at); c = crackle(dur, k + 2, 1100 * np.minimum(e, 1), 0, .5); y = st(peak1(buzz) * e) + .8 * peak1(c)
    for a, g_ in at: i = N(a) if a else 0; q = filt(white(N(.004), k + 3), 1200, 9000)[:max(0, n - i)]; y[i:i + len(q)] += .9 * g_ * q[:, None]
    return peak1(fade(y, .0002, .03))
def slam(k=0):
    """all of it stopping, in four frames. The blow under everything, the hull folding, the sheet it has hit, which does not ring, and everything on board arriving a little later. Stereo"""
    dur = 2.8; n = N(dur); t = np.arange(n) / SR; o = []
    for c in (0, 1):
        x = 1.5 * np.sin(TAU * (34 * t + 2.6 * (1 - np.exp(-t * 17)))) * np.exp(-t / .22) + modes((61, 97, 139, 203, 287, 411, 605, 890, 1310), (1.1, .95, .8, .66, .5, .38, .27, .18, .1), (1.1, 1.1, 1.1, 1.05, 1., .85, .65, .45, .3), dur, k + c, .0006) * 1.2 + 2.6 * filt(white(n, k + 2 + c), 90, 1300, 1) * (np.exp(-t / .16) + .25 * np.exp(-t / .5)) + 1.7 * filt(white(n, k + 4 + c), 1300, 9500, 1) * (np.exp(-t / .07) + .22 * np.exp(-t / .32))
        for j, (at, g, d, f0, f1) in enumerate(((.03, 1.6, .42, 52, 170), (.17, 1.1, .38, 80, 240), (.40, .6, .42, 60, 130), (.74, .3, .5, 70, 110))): y = crunch(d, k + 10 + j, f0, f1); i = N(at); x[i:i + len(y)] += g * y
        r = rng(k + 30)
        for j in range(13): i = N(.10 + 1.1 * r.random() ** 1.5); y = clink(k + 40 + j, 330 * 2 ** (1.9 * r.random()), .5, .4); y = y[:n - i]; x[i:i + len(y)] += y * r.uniform(.12, .45) * (1. if (j % 2) == c else .4)
        o.append(np.tanh(1.15 * x * np.interp(t, [0, .13, .32, .75, 1.6], [1.25, 1.1, .58, .30, .22])))
    return peak1(fade(np.c_[o[0], o[1]], .0004, .6))
# --------------------------------------------------------------------------------------------------------------------------------- rooms you can hear things in
_IR = {}
def tail(t60, damp, wait, k, echoes=6):
    """noise that dies away, the treble first. Five bands, each with noise of its own: cut one noise into bands and they cancel where they meet (sd.reverb_ir has a hole at 500 Hz, which is where people breathe)"""
    n = N(t60 * 1.2); t = np.arange(n) / SR; o = np.zeros((n, 2)); r = rng(k)
    for c in (0, 1):
        for j, (lo, hi, m) in enumerate(((None, 240, 1.15), (240, 700, 1.08), (700, 2000, 1.), (2000, 5500, 1 - .5 * damp), (5500, None, 1 - damp))): o[:, c] += filt(white(n, 1000 * k + 10 * c + j), lo, hi, 2) * np.exp(-6.91 * t / (t60 * m + .03))
        e = np.zeros(n)
        for d, g in zip(r.uniform(.004, .06, echoes) * min(1, t60 / 1.2) ** .5, r.uniform(.3, .7, echoes)): e[N(d)] += g * 7
        o[:, c] = np.r_[np.zeros(N(wait)), o[:, c] + filt(e, None, 5000, 1)][:n]
    return o
def space(name):
    """impulse responses, energy 1. room: the platform. lamps: the lamp room. hull: inside the tug. tunnel. nave: the hall of Found. dead: the derelict (thin, high, long, and late)"""
    if name in _IR: return _IR[name]
    if name == 'room': x = tail(3.4, .6, .034, 11)
    elif name == 'lamps': x = tail(1.25, .6, .012, 12)
    elif name == 'tunnel': x = filt(tail(7.5, .8, .07, 13), 90, 3800, 1)
    elif name == 'far': x = filt(tail(5.0, .8, .09, 14), 120, 1600, 1)
    elif name == 'hull':                                                                                                          # a small box of thin iron: it has a colour, and no note
        x = tail(.36, .5, .003, 15, 9); n = len(x); t = np.arange(n) / SR
        for j, (f, d, a) in enumerate(((207, .22, 1.5), (335, .19, 1.3), (520, .15, 1.1), (700, .13, .9), (1130, .09, .6))): x += a * np.c_[res(white(n, 150 + j), f, 5), res(white(n, 160 + j), f * 1.03, 5)] * 3 * np.exp(-6.91 * t / d)[:, None]
    elif name == 'nave':
        r = np.random.default_rng(16); t = np.arange(int(1.7 * SR)) / SR; x = np.c_[V.lp(r.normal(size=len(t)), 5200), V.lp(r.normal(size=len(t)), 5200)] * np.exp(-t / .42)[:, None]; x[:int(.012 * SR)] = 0
    elif name == 'dead':
        r = np.random.default_rng(17); t = np.arange(N(7.5)) / SR; w = np.c_[r.normal(size=len(t)), r.normal(size=len(t))]; x = filt(w, 1500, 5200, 2) * np.exp(-6.91 * t / 7.5)[:, None] * np.clip((t - .16) / .5, 0, 1)[:, None]
        for d, g in ((.93, 34.), (1.71, 16.)): i = N(d); b = filt(np.r_[1., np.zeros(N(.02))], 1100, 4200); x[i:i + len(b)] += b[:, None] * g * np.array([1, .6] if d < 1 else [.5, 1])
    x = x / np.sqrt((x ** 2).sum(0).mean()); _IR[name] = x; return x

def _kw(x): y = signal.lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1.0, -1.69065929318241, .73248077421585], x, axis=0); return signal.lfilter([1.0, -2.0, 1.0], [1.0, -1.99004745483398, .99007225036621], y, axis=0)
def lufs(x): y = _kw(x if x.ndim == 2 else st(x)); return -.691 + 10 * np.log10(max((y ** 2).sum(1).mean(), 1e-12))
def top400(x):
    """the loudest 400 ms of it, LUFS"""
    x = x if x.ndim == 2 else st(x); x = np.r_[x, np.zeros((max(0, N(.42) - len(x)), 2))]; p = np.r_[0, np.cumsum((_kw(x) ** 2).sum(1))]; w = N(.4); return -.691 + 10 * np.log10(max((p[w:] - p[:-w]).max() / w, 1e-12))

STEMS = ('breath', 'creature', 'places', 'notes', 'hits')
class Desk:
    """Everything is laid down in film seconds, on one of five stems, in decibels, with a send to a room. A room belongs to the stem that is in it, so the stems add up to the mix."""
    def __init__(s, seconds): s.n = N(seconds); s.out = 4.4; s.cuts = []; s.cuts_over = []; s.stem = {k: np.zeros((s.n, 2), np.float32) for k in STEMS}; s.over = {k: np.zeros((s.n, 2), np.float32) for k in STEMS}; s.up = False; s.send = {}; s.log = []
    @contextlib.contextmanager
    def above(s):
        """what is laid down in here is on the upper layer: a flash. The gates cut the lower one, the present, dead under it"""
        s.up = True
        try: yield
        finally: s.up = False
    def put(s, stem, x, T, gain=0., pan=0., room=None, send=-12., what=None, cue=None, sharp=True, dry=1., top=None):
        """T: the second of the film at which x begins. sharp: it has an edge, and check.py holds it to the clock. dry=0: only the room is heard. top: instead of a gain, how loud its loudest 400 ms are to be in the finished mix, LUFS"""
        x = np.asarray(x); x = pan2(x, pan) * 1.4142 if x.ndim == 1 else x * np.array([min(1, 1 - pan), min(1, 1 + pan)]); i = int(round(T * SR)); a = max(0, -i); b = min(len(x), s.n - i)
        if top is not None:                                                                                                                   # measured as it will be heard: with its room, because a room can like one note better than another
            y = x
            if room: h = space(room)[:N(1.2)]; y = np.zeros((len(x) + len(h) - 1, 2)); y[:len(x)] = x * dry; y = y + db(send) * np.c_[signal.oaconvolve(x[:, 0], h[:, 0]), signal.oaconvolve(x[:, 1], h[:, 1])]
            gain = top - top400(y) - s.out
        if what: s.log.append((T, stem, cue, what, gain, sharp))
        if b <= a: return
        x = (x[a:b] * db(gain)).astype(np.float32); i += a
        if dry: (s.over if s.up else s.stem)[stem][i:i + len(x)] += x * np.float32(dry)
        if room: s.send.setdefault((stem, room, s.up), []).append((i, x * np.float32(db(send))))
    def lay(s, stem, x, T, ks, pan=0., room=None, send=-12., what=None, cue=None):
        """something long, whose loudness is drawn: ks is (film second, LUFS in the finished mix), ..."""
        x = x if x.ndim == 2 else st(x); e = line(len(x), *[(t - T, v) for t, v in ks]); x = x * (10 ** (-lufs(x) / 20) * db(e - s.out) * np.clip((e + 72) / 6, 0, 1))[:, None]; s.put(stem, x, T, 0., pan, room, send, what, cue, False)
    def flat(s, k=30.):
        """nothing under k on any stem. Before the gates, not after: a filter rings on into a silence"""
        for L in (s.stem, s.over):
            for a in STEMS: L[a] = filt(L[a], k, None, 2).astype(np.float32)
    def rooms(s):
        """what was sent to the rooms comes back. A cut (s.cuts, film seconds) ends whatever was still ringing: after a silence nothing from before it returns"""
        for (stem, room, up), L in s.send.items():
            cuts = [int(c * SR) for c in sorted(s.cuts_over if up else s.cuts)] + [s.n]; bus = s.over if up else s.stem; P = []
            for i, x in L:                                                                                                                                                        # what goes on sounding across a cut goes on in the room after it; what had stopped does not come back
                a = i
                while len(x):
                    z = next(c for c in cuts if a < c); y = x[:z - a]
                    if a > i: y = y.copy(); m = min(len(y), N(.02)); y[:m] *= np.linspace(0, 1, m)[:, None].astype(np.float32)
                    P.append((a, y, z)); x = x[z - a:]; a = z
            P.sort(key=lambda q: q[0]); groups = []                                                                                                                               # only the stretches where something is said
            for i, x, z in P:
                if groups and groups[-1][3] == z and i < groups[-1][1] + 3 * SR: groups[-1][1] = max(groups[-1][1], i + len(x)); groups[-1][2].append((i, x))
                else: groups.append([i, i + len(x), [(i, x)], z])
            h = space(room)
            for a, b, xs, z in groups:
                w = np.zeros((b - a, 2))
                for i, x in xs: w[i - a:i - a + len(x)] += x
                y = np.c_[signal.oaconvolve(w[:, 0], h[:, 0]), signal.oaconvolve(w[:, 1], h[:, 1])]; m = min(len(y), z - a); y = y[:m]; f = min(m, N(.02)) if a + m == z else 0
                if f: y[-f:] *= np.linspace(1, 0, f)[:, None]
                bus[stem][a:a + m] += y.astype(np.float32)
        s.send = {}
    def join(s):
        """the two layers become one"""
        for k in STEMS: s.stem[k] += s.over[k]
        s.over = {k: np.zeros((s.n, 2), np.float32) for k in STEMS}
    def muffle(s, T0, T1, how=None, stems=('notes', 'places', 'creature', 'hits'), g=1., edge=.006):
        """the upper layer from T0 to T1, heard from inside the mask (or whatever else how() does to it)"""
        a, b = max(0, int((T0 - .3) * SR)), min(s.n, int((T1 + .05) * SR)); w = np.zeros(b - a); i, j = int(T0 * SR) - a, int(T1 * SR) - a; w[i:j] = 1; m = min(N(edge), (j - i) // 2); w[i:i + m] = np.linspace(0, 1, m); w[j - m:j] = np.linspace(1, 0, m); w = w[:, None]
        for k in stems: y = s.over[k][a:b].astype(float); s.over[k][a:b] = (y * (1 - w) + (how or mask_ear)(y) * g * w).astype(np.float32)
    def gate(s, T0, T1, out=.01, into=.02, stems=STEMS, floor=0., both=False):
        """nothing at all from T0 to T1 (on the lower layer, the present; both: on both)"""
        a, b = int(T0 * SR), min(int(T1 * SR), s.n); o, i = N(out), N(into); g = np.full(b - a, floor); w = np.linspace(0, 1, o); g[:o] = np.maximum(floor, (1 - w * w * (3 - 2 * w)))[:len(g)]; w = np.linspace(0, 1, i); w = w * w * (3 - 2 * w)
        if b < s.n: g[-i:] = np.maximum(g[-i:], w)
        for L in ((s.stem, s.over) if both else (s.stem,)):
            for k in stems: L[k][a:b] *= g[:, None].astype(np.float32)
    def ride(s, stem, *ks, up=False):
        """a fader: (film second, dB), ..."""
        a, b = int(ks[0][0] * SR), min(int(ks[-1][0] * SR), s.n); t = np.arange(a, b) / SR; g = db(np.interp(t, [k[0] for k in ks], [k[1] for k in ks])); (s.over if up else s.stem)[stem][a:b] *= g[:, None].astype(np.float32)
