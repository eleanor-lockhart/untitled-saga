"""The breath: somebody breathing through a rubber respirator, heard from inside the mask. The only voice in the film.

    breath(q, depth, seed, ...)  -> (n, 2) samples: one breath. In for four tenths of q, out for the rest, as clock.lung() has it
    uv run python saga/shift/sound/breath.py       a row of test breaths, their spectrogram and their numbers -> out/shift/sound/breath_test.*

How it is made. White noise is given a shape, a few milliseconds at a time, by a row of resonances that move:
  in   a rubber flap ticks open behind each cheek (left, then right, some thousandths apart); air through the filter rings in the canister at
       600 Hz, sliding up to 840 as the lungs fill; the faster it goes the brighter it is; it swells and stops short
  out  a pause; the flap at the mouth lets go with a small puff and flutters; the air is slower, lower, darker, and runs down
Nothing here is regular on purpose: every breath has its own seed. A machine breathing is a machine because it does it the same way twice.

What a mood can change:
  shake  0..1  the air trembles, 6 to 9 times a second              catch  [(where 0..1, how long s, how much still gets by), ...] the breath in stops in the throat and goes on
  sob    n     the breath in comes in n pieces                       broken 0..1  the breath out comes in pieces
  soft   0..1  asleep: slower to start, darker, long rest at the end tight  0..1  fear: quicker to start, higher, thinner, no rest
  cut    s     the breath out is stopped in the throat s seconds before its time (they hold it)
  body   0..1  the chest under it (none on the derelict)             sigh   0..1  more of it comes out than went in: the breath out is the loud one
  voice  0..1  the throat is not quite open: a thread of voice in the breath out, never a word     creak  0..1  the rubber drawn on to the face by a hard breath in
  late   s     the flap ticks open this much after the air has begun to move (a tick on a cut sounds like a bad splice)
  wet    0..1  a mouth has spit in it                                stretch, shift: time and pitch of the whole thing: what H7 does with it"""
import sys, pathlib
import numpy as np
from scipy import signal
SR = 48000

def _res(f, f0, Q): return 1 / np.sqrt(1 + (Q * (f / f0 - f0 / f)) ** 2)

def shaped(noise, gains, nfft, hop):
    """noise with its spectrum multiplied, frame by frame, by gains[frame, bin]"""
    w = np.sqrt(signal.get_window('hann', nfft)); n = len(noise); pad = nfft; x = np.r_[np.zeros(pad), noise, np.zeros(pad + nfft)]; m = (n + pad) // hop + 1; out = np.zeros(len(x)); g = len(gains)
    idx = np.arange(nfft)[None] + hop * np.arange(m)[:, None]; F = np.fft.rfft(x[idx] * w, axis=1)
    fr = np.clip((np.arange(m) * hop + nfft / 2 - pad) / hop, 0, g - 1).astype(int); y = np.fft.irfft(F * gains[fr], nfft, axis=1) * w
    for k in range(m): out[k * hop:k * hop + nfft] += y[k]
    return out[pad:pad + n] * hop / (nfft / 2)

def _knock(freqs, decays, amps, dur, r, noise=0., lo=800, hi=6000):
    n = int(dur * SR); t = np.arange(n) / SR; x = sum(a * np.sin(2 * np.pi * f * t + r.uniform(0, 1)) * np.exp(-t / d) for f, d, a in zip(freqs, decays, amps))
    if noise: x = x + noise * signal.sosfilt(signal.butter(2, [lo, min(hi, 20000)], 'band', fs=SR, output='sos'), r.normal(0, 1, n)) * np.exp(-t / (decays[0] * .6))
    k = min(24, n // 4); x[:k] *= np.linspace(0, 1, k); return x

def _wander(n, rate, r, smooth=True):
    """a slow random line, about -1..1, that changes its mind `rate` times a second"""
    m = max(4, int(n / SR * rate) + 4); p = r.uniform(-1, 1, m); t = np.linspace(0, m - 1.001, n); i = t.astype(int); u = t - i; u = u * u * (3 - 2 * u) if smooth else u; return p[i] * (1 - u) + p[np.minimum(i + 1, m - 1)] * u

# the resonances: (where at the start, where at the end), how narrow, how strong. The first is the canister and the mask, the rest are a mouth and a throat: narrow, as they are in a whisper
IN = dict(f=((590, 850), (1330, 1690), (2480, 2820), (3650, 3950), (5700, 6100)), Q=(3.6, 6.5, 8., 6., 2.5), g=(1., .62, .36, .15, .055), fc=3000., hp=260., floor=.030)
OUT = dict(f=((530, 350), (1190, 960), (2360, 2120), (3400, 3200), (5000, 4800)), Q=(2.6, 5.5, 7., 6., 2.5), g=(1., .42, .15, .05, .012), fc=1500., hp=140., floor=.022)

def breath(q, depth, seed, shake=0., catch=(), sob=0, broken=0., soft=0., tight=0., cut=0., body=1., sigh=0., voice=0., creak=0., wet=.4, stretch=1., shift=1., ticks=1., late=0., flutter=1., tail=.35, parts=False):
    r = np.random.default_rng(seed); q = q * stretch; n = int((q + tail * stretch) * SR); t = np.arange(n) / SR
    nfft = 1024 if shift > .8 else 2048 if shift > .45 else 4096; hop = nfft // 4; ff = np.fft.rfftfreq(nfft, 1 / SR); ff[0] = ff[1]; fs = ff / shift                       # fs: the frequency it would be if nobody had slowed it
    rate = depth * stretch / q; amp = (rate / .11) ** .5; bright = (rate / .11) ** .22                                                                                   # how fast the air goes
    Ti = .4 * q; turn = min(.05 * q, .11 * stretch) * (1 - .6 * tight) * r.uniform(.8, 1.25); rest = q * (.03 + .07 * soft + .03 * r.random()) * (1 - .8 * tight); To = q - Ti - turn - rest
    # --- how the air moves
    ui = np.clip(t / Ti, 0, 1); pk = np.clip(.63 - .10 * tight - .06 * soft + r.uniform(-.05, .05), .4, .75); k = 1.55 + .5 * soft - .45 * tight; a, b = k * pk, k * (1 - pk) * (1.10 - .30 * tight)
    fi = ui ** a * (1 - ui) ** b; fi /= max(fi.max(), 1e-9); fi[t >= Ti] = 0
    uo = np.clip((t - Ti - turn) / To, 0, 1); po = np.clip(.21 + .05 * soft + r.uniform(-.04, .05), .1, .34); k = 1.06 - .10 * tight; a, b = k * po, k * (1 - po)
    fo = uo ** a * (1 - uo) ** b; fo /= max(fo.max(), 1e-9); fo[(t < Ti + turn) | (uo >= 1)] = 0
    fill = np.where(t < Ti, ui * ui * (3 - 2 * ui), 1 - uo ** .8)
    clicks = []
    def stop(f, at, long, leave, up=.012):
        """the throat shuts at `at` for `long` seconds, and opens again a little too hard"""
        d = t - at; g = np.ones(n); L = long * stretch; e = .007 * stretch; u = up * stretch
        g = np.where((d > 0) & (d < L), leave + (1 - leave) * np.exp(-d / e), g); g = np.where(d >= L, 1 - (1 - leave) * np.exp(-(d - L) / u) + .30 * np.exp(-(d - L) / (.05 * stretch)) * (1 - np.exp(-(d - L) / u)), g); clicks.append((at + .004 * stretch, .05)); clicks.append((at + L, .11)); return f * g
    for c in catch: fi = stop(fi, c[0] * Ti, c[1], c[2] if len(c) > 2 else .05)
    if sob:
        e = np.sort(r.uniform(-.05, .05, sob - 1) + np.arange(1, sob) / sob) if sob > 1 else []
        for w in e: fi = stop(fi, w * Ti, r.uniform(.045, .085), .10)
    if broken:
        w = r.uniform(.12, .2)
        while w < .85: fo = stop(fo, Ti + turn + w * To, r.uniform(.03, .07), 1 - .8 * broken * r.uniform(.6, 1)); w += r.uniform(.11, .24)
    if cut: d = t - (q - cut * stretch); fo = np.where(d > 0, fo * np.exp(-d / (.006 * stretch)), np.maximum(fo, 0)); clicks.append((q - cut * stretch, .10))
    tr = 1 + shake * .42 * np.sin(2 * np.pi * np.cumsum((7.4 + 1.6 * _wander(n, 3 / stretch, r)) / stretch) / SR) * (.55 + .45 * _wander(n, 2.2 / stretch, r)); small = 1 + .10 * _wander(n, 17 / stretch, r) + .07 * _wander(n, 43 / stretch, r)
    ai = fi ** (1.15 + .35 * soft) * np.clip(tr, .1, 2) * small; ao = fo ** (.96 + .1 * soft) * np.clip(1 + (tr - 1) * 1.2, .1, 2) * small
    # --- the flap at the mouth: flutters as it opens, and again just before it shuts
    d = np.maximum(t - Ti - turn, 0) / stretch; ph = 2 * np.pi * np.cumsum((57 - 13 * np.minimum(d / .25, 1) + 6 * _wander(n, 9 / stretch, r)) / stretch) / SR
    fl = flutter * (.42 * np.exp(-d / .085) + .26 * np.clip((uo - .80) / .14, 0, 1) * (uo < 1)) * r.uniform(.7, 1.2); ao = ao * (1 - np.clip(fl, 0, .8) * (.5 + .5 * np.cos(ph)))
    # --- the colour of it
    m = n // hop + 2; at = np.minimum(np.arange(m) * hop, n - 1); wob = [1 + .030 * _wander(n, 2.5 / stretch, r)[at][:, None] for _ in range(5)]; vowel = np.r_[r.uniform(.95, 1.06), r.uniform(.90, 1.10), r.uniform(.96, 1.05), 1., 1.]; up = 1 + .10 * tight - .06 * soft        # the mouth is never twice the same shape
    def colour(V, flow, along, side, k0=.42):
        F = fs[None]; al = along[at][:, None]; fw = flow[at][:, None]; g = V['floor']
        for (p, z), Q, a_, w_, vw in zip(V['f'], V['Q'], V['g'], wob, vowel): g = g + a_ * _res(F, (p + (z - p) * al) * vw * w_ * side * up, Q) ** 1.75
        fc = V['fc'] * bright * (k0 + (1.17 - k0) * fw) * (1 - .3 * soft) * (1 + .25 * tight); return g * (1 + (F / fc) ** 2) ** -.72 / (1 + (V['hp'] / F) ** 4) ** .5
    com = r.normal(0, 1, n); ch = []
    for s, own_n in ((.978, r.normal(0, 1, n)), (1.022, r.normal(0, 1, n))):                                                                                              # two canisters, not quite the same
        x = (.80 * com + .60 * own_n); y = shaped(x, colour(IN, fi, fill, s), nfft, hop) * ai * 1.0 + shaped(x[::-1], colour(OUT, fo, 1 - fill, s, .60), nfft, hop) * ao * (.80 + .72 * sigh)
        if body: y += body * .55 * shaped(com, (_res(fs, 175, 1.6) * .5)[None].repeat(m, 0), nfft, hop) * (ao * .8 + ai * .25)
        ch.append(y)
    y = np.c_[ch[0], ch[1]] * amp
    if voice:                                                                                                                                                              # a throat that is not quite open
        f0 = 206. * shift * r.uniform(.95, 1.06) * (1.10 - .20 * uo) * (1 + .014 * _wander(n, 11 / stretch, r) + .05 * shake * (tr - 1)); pv = 2 * np.pi * np.cumsum(f0) / SR; ev = np.clip(fo - .30, 0, 1) ** 1.3 * np.clip((t - Ti - turn) / (.07 * stretch), 0, 1) * np.clip(tr, .1, 2) * (1 + .22 * _wander(n, 26 / stretch, r)); x = np.zeros(n)
        for h in range(1, 13): fh = h * f0 / shift; x += h ** -1.15 * (.25 + _res(fh, 560 - 90 * uo, 3.5) + .5 * _res(fh, 1180 - 160 * uo, 6)) * np.sin(h * pv + r.uniform(0, 6.28) * .3)
        air = .5 + .5 * np.sin(pv - .6); y = y * (1 - .30 * voice * (np.clip(ev, 0, 1) * (1 - air))[:, None]); y += (x * ev * voice * .42 * amp)[:, None]
    if creak:                                                                                                                                                              # rubber sticking and slipping on skin
        d = r.uniform(.10, .17) * stretch; a = Ti * r.uniform(.50, .62); i = int(a * SR); m_ = int(d * SR); u = np.arange(m_) / m_; pc = np.cumsum((150 - 55 * u + 25 * _wander(m_, 20, r)) / stretch) / SR; pulse = np.exp(-(pc % 1) * 7) * (.6 + .4 * _wander(m_, 45, r)); z = signal.lfilter(*signal.iirpeak(920 * shift * r.uniform(.9, 1.1), 7, fs=SR), pulse - pulse.mean()) + .6 * signal.lfilter(*signal.iirpeak(1680 * shift, 9, fs=SR), pulse - pulse.mean()); z *= np.sin(np.pi * u) ** .7; e_ = min(n, i + m_); y[i:e_] += (z / max(np.abs(z).max(), 1e-9) * .085 * creak * amp)[:e_ - i, None] * np.array([1., .7])
    # --- rubber: small knocks. In opens (left, right), in shuts, out puffs, out shuts, and the throat
    def lay(x, when, gl, gr): i = int(max(when, 0) * SR); e = min(n, i + len(x)); y[i:e, 0] += x[:e - i] * gl; y[i:e, 1] += x[:e - i] * gr
    S = stretch; K = shift; g = ticks * amp ** .6 * .9; j = r.uniform(.006, .017) * S; v = r.uniform(.88, 1.14, 8)
    flap = lambda z, a_: _knock((1950 * v[0] * K * z, 3150 * v[1] * K * z, 720 * v[2] * K * z), (.0030 * S, .0017 * S, .0075 * S), (.8, .5, .75), .06 * S, r, .35, 1500 * K, 7000 * K) * a_
    o0 = (.004 + late) * S; lay(flap(1., .30), o0, g, g * .35); lay(flap(1.09, .24), o0 + j, g * .35, g)
    sh = next((c[0] * Ti for c in catch if c[0] * Ti < Ti * .985 < c[0] * Ti + c[1] * S), Ti * .985); lay(flap(.72, .10), sh, g, g * .6);                                  # it shuts when the air stops: if the breath is held, that is where it was caught
    lay(_knock((178 * v[3] * K, 390 * v[4] * K), (.020 * S, .010 * S), (1., .5), .1 * S, r, .5, 200 * K, 1100 * K) * .20 * (.4 + .6 * body), Ti + turn, g, g)
    lay(flap(.6, .07), Ti + turn + To * .985, g * .7, g * .7)
    for w, a_ in clicks: lay(_knock((880 * v[5] * K, 1420 * v[6] * K, 2600 * v[7] * K), (.005 * S, .003 * S, .0015 * S), (.7, .6, .4), .04 * S, r, .5, 900 * K, 5000 * K) * a_ * 1.6, w, g, g)
    for w in ([(.02 + late) * S, Ti + turn * .5, Ti + turn + To * .97] if wet else ()):
        for j_ in range(r.integers(0, 3)):
            if r.random() < wet: lay(_knock((r.uniform(1700, 3900) * K, r.uniform(3900, 6200) * K), (.0013 * S, .0008 * S), (1., .5), .02 * S, r, .25, 2500 * K, 9000 * K) * r.uniform(.03, .085), w + r.uniform(-.02, .07) * S, g * r.uniform(.5, 1), g * r.uniform(.5, 1))
    # --- the inside of the mask: a very small rubber room, always the same one
    L = int(.055 * S * SR); e = np.exp(-np.arange(L) / SR / (.0085 * S)); rm = np.random.default_rng(77); ir = np.c_[rm.normal(0, 1, L) * e, rm.normal(0, 1, L) * e]; ir = signal.sosfilt(signal.butter(1, [420 * K, 3000 * K], 'band', fs=SR, output='sos'), ir, axis=0); ir /= np.sqrt((ir ** 2).sum(0))
    y = y + .22 * np.c_[signal.fftconvolve(y[:, 0], ir[:, 0])[:n], signal.fftconvolve(y[:, 1], ir[:, 1])[:n]]; k = int(.02 * SR); y[-k:] *= np.linspace(1, 0, k)[:, None]
    return (y * .72, dict(t=t, flow_in=ai, flow_out=ao, Ti=Ti, turn=turn, To=To)) if parts else y * .72

# --- the test -------------------------------------------------------------------------------------------------------------------------------------------------
def _follow(y, a, b, win=.06):
    """loudness, centroid and strongest resonance of a stretch of sound, in a dozen steps"""
    out = []
    for c in np.linspace(a + win, b - win, 9):
        s = y[int((c - win) * SR):int((c + win) * SR)].mean(1); P = np.abs(np.fft.rfft(s * np.hanning(len(s)), 16384)) ** 2; f = np.fft.rfftfreq(16384, 1 / SR); k = np.ones(41) / 41; Ps = np.convolve(P, k, 'same'); w = (f > 100) & (f < 12000)
        z = (f > 250) & (f < 1300); out.append((20 * np.log10(np.sqrt((s ** 2).mean()) + 1e-9), (f[w] * P[w]).sum() / P[w].sum(), f[z][np.argmax(Ps[z])]))
    return np.array(out)

TEST = [('at rest', 5.0, .55, {}), ('a catch in it', 4.4, .6, dict(catch=[(.55, .07)], shake=.25)), ('he is there', 3.6, .9, dict(sob=3, broken=.8, shake=.6, voice=.5, sigh=.4)), ('nearly asleep', 7.0, .4, dict(soft=1.)),
        ('awake', 1.375, 1., dict(tight=.8, catch=[(.3, .04)], creak=1., voice=.7)), ('running', 1.143, 1., dict(tight=1., shake=.3)), ('running, next', 1.143, 1., dict(tight=1., shake=.3)), ('last, held', 1.033, 1., dict(tight=1., cut=.18, catch=[(.45, .05)])), ('small and dry', 5.0, .35, dict(body=0., shake=.35)),
        ('M1, a child', 1.5, .5, dict(shift=1.28, tight=.2, body=.3, shake=.15)), ('flinch', .8, .8, dict(tight=1., wet=0., catch=[(.34, 1., 0.)])), ('after the boots', 2.2, 1., dict(sob=3, broken=.7, shake=.6, voice=.4, sigh=.5)), ('at the handle', 1.05, 1., dict(tight=.9, shake=.3, creak=1., sigh=.6, voice=.5)), ('in the hole', .78, 1., dict(tight=1., shake=.2, voice=.3, sigh=.3)),
        ('thrown about', .7, 1., dict(tight=1., shake=.6, creak=.6, voice=.6)), ('it has gone', 1.65, .35, dict(body=0., shake=.5, soft=.2, broken=.5))]      # the second row: draft 2
def test():
    import cv2
    ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from backlot import sound as sd, ear
    out = ROOT / 'out/shift/sound'; out.mkdir(parents=True, exist_ok=True); X = []; marks = []; T = 0.
    print('%-15s %5s %6s | %-34s | %-34s | %s' % ('', 's', 'peak', 'IN  dB, centroid, resonance: start/mid/end', 'OUT', 'out/in length above -20 dB'))
    for k, (name, q, d, m) in enumerate(TEST):
        y, p = breath(q, d, 100 + k, parts=True, **m); marks.append((T, name)); a = _follow(y, 0, p['Ti']); b = _follow(y, p['Ti'] + p['turn'], p['Ti'] + p['turn'] + p['To']); s = lambda v: '  '.join('%5.1f %4.0f %4.0f' % tuple(v[i]) for i in (1, 4, 7))
        e = np.sqrt(signal.fftconvolve((y ** 2).mean(1), np.ones(960) / 960, 'same').clip(0)); on = e > e.max() * .1; i = int((p['Ti'] + p['turn'] * .5) * SR); print('%-15s %5.2f %6.3f | %s | %s | %.2f' % (name, q, np.abs(y).max(), s(a), s(b), on[i:].sum() / on[:i].sum()))
        X.append(y); X.append(np.zeros((int(.25 * SR), 2))); T += len(y) / SR + .25
    x = np.concatenate(X); sd.write_wav(out / 'breath_test.wav', x / np.abs(x).max() * .7)
    f, t, S = signal.stft(x.mean(1), SR, nperseg=2048, noverlap=2048 - 256, window='hann', padded=False, boundary=None); D = 20 * np.log10(np.abs(S) / np.abs(S).max() + 1e-6); W, H = 1900, 620; rows = np.geomspace(9000, 80, H)
    im = np.stack([np.interp(rows, f, D[:, j]) for j in range(D.shape[1])], 1); im = cv2.resize(np.clip((im + 68) / 68, 0, 1).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA); im = cv2.applyColorMap((im * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
    for fr in (100, 200, 500, 1000, 2000, 5000): yy = int(np.interp(np.log(fr), np.log(rows[::-1]), np.arange(H)[::-1])); cv2.line(im, (0, yy), (W, yy), (80, 80, 80), 1); cv2.putText(im, str(fr), (3, yy - 3), 0, .4, (230, 230, 220), 1, cv2.LINE_AA)
    for a, name in marks: xx = int(a / t[-1] * W); cv2.line(im, (xx, 0), (xx, H), (140, 160, 90), 1); cv2.putText(im, name, (xx + 4, 14), 0, .42, (255, 255, 255), 1, cv2.LINE_AA)
    n = len(x) // W; e = np.abs(x.mean(1)[:n * W]).reshape(W, n).max(1); e = e / e.max(); wf = np.full((130, W, 3), 20, np.uint8)
    for i, v in enumerate(e): cv2.line(wf, (i, 65 - int(v * 62)), (i, 65 + int(v * 62)), (150, 220, 255), 1)
    cv2.imwrite(str(out / 'breath_test.png'), np.vstack([wf, im])); print(out / 'breath_test.png')
if __name__ == '__main__': test()
