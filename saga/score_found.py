"""The score of FOUND. The voices are Hex's (styles/hex/voices.py). Who sounds like what:
the kept lamp is a harp; the waste is wind and a low fifth; what comes looking is an organ and a 60 Hz hum, which sustain
because machines do; she is a bell with a tritone in it; and when the light dies there is nothing at all for a second."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).parents[1]; sys.path[:0] = [str(ROOT / 'styles/hex'), str(ROOT)]
import voices as V
from backlot import sound as sd, ear
SR = V.SR; OUT = ROOT / 'out/found'; V.new_mix(32)
def swell(x, *ks): t = np.arange(len(x)) / SR; e = np.interp(t, [k[0] for k in ks], [k[1] for k in ks]); return x * (e[:, None] if x.ndim == 2 else e)
n = 32 * SR; t = np.arange(n) / SR
wind = V.bp(V.nz(n), 180, 700) * (.6 + .4 * np.sin(2 * np.pi * t / 7.3)) + .35 * V.bp(V.nz(n), 900, 1500) * (.5 + .5 * np.sin(2 * np.pi * t / 4.9 + 1)) ** 2
V.put(swell(wind, (0, 0), (2, 1), (18, .8), (21.98, .5), (22.02, 0), (23.2, 0), (25, .8), (32, .5)), 0, .16, wet=.4)
low = V.pad([26, 33], 22, 'strings', a=3, r=.02); V.put(low, 0, .10, wet=.5)
# the lamp: a figure that is always the same five notes
def figure(at, notes, step=.5, g=.3):
    for k, m in enumerate(notes): V.put(V.harp(m, 2.2), at + k * step, g * (1 - .06 * k), -.2 + .1 * k, .9)
figure(1.0, [62, 69, 74, 72, 69]); figure(4.5, [62, 69, 74, 75, 74])
# what comes looking
org = V.pad([50, 57, 63], 2.5, 'organ', a=.6, r=.1); V.put(org, 8.0, .10, .4, .6)
V.put(V.glass(86, 1.2), 8.0, .12, .5, .8)
V.put(V.ding('hers'), 11.5, .16, 0, .9); V.put(V.bodhran(True), 12.75, .5, 0, .5)
hum = V.pad([38, 50, 57, 63], 9.25, 'organ', a=5, r=.02); V.put(hum, 12.75, .10, .3, .6)
# the iron: down, and down
for at, g in ((15.0, .5), (15.5, .9)): V.put(V.bp(V.nz(int(.22 * SR)), 1200, 5200) * np.hanning(int(.22 * SR)), at, .16 * g, -.1, .3)
V.put(V.timp(38, 1.2), 15.72, .5, 0, .7); V.put(V.click(), 15.72, .9)
for k in range(5): V.put(V.kick(), 16.5 + k * 1.0, .16 + .04 * k, 0, .4)                                    # a heart, or a rotor
# found
full = V.pad([38, 45, 50, 57, 62, 63, 69], 3.98, 'organ', a=1.0, r=.01, trem=.25); V.put(full, 18.0, .17, 0, .5)
b60 = sum(np.sin(2 * np.pi * 60 * k * np.arange(int(3.98 * SR)) / SR) / k for k in (1, 2, 3, 5)); V.put(swell(b60, (0, 0), (1, 1), (3.98, 1)), 18.0, .07)
V.put(V.ding('hers'), 20.0, .22, 0, .4); V.put(V.whistle(80, .7, 81), 21.25, .035, 0, .8)
V.put(V.timp(26, 1.6), 22.0, .9, 0, 0); V.put(V.kick(), 22.0, .9); V.put(V.glass(56, .5), 22.0, .14)
# it falls, a long way off
m = int(1.75 * SR); f = 900 * (210 / 900) ** (np.arange(m) / m); V.put(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.linspace(.15, 1, m) * V.env(m, .1, .05), 23.25, .035, -.6, .9)
V.put(V.timp(26, 2.2), 25.0, .45, -.5, 1.2); V.put(V.lp(V.nz(int(1.6 * SR)), 260) * V.env(int(1.6 * SR), .02, .8, 1.8), 25.0, .5, -.5, .8)
# and the lamp is opened, and is answered
V.put(V.bp(V.nz(int(.3 * SR)), 1500, 5200) * np.hanning(int(.3 * SR)), 26.5, .07); V.put(V.harp(62, 3), 26.75, .42, 0, 1.); V.put(V.harp(50, 3), 26.75, .3, 0, 1.)
for k, (at, note, p) in enumerate(((28., 69, -.5), (28.5, 74, .6), (29., 77, -.7), (29.5, 76, .7), (30., 81, -.4))): V.put(V.harp(note, 3), at, .30, p, 1.2); V.put(V.glass(note + 12, 2), at, .05, p, 1.2)
V.put(V.pad([38, 50, 57, 62, 66], 4.5, 'choir', a=1.6, r=2.0), 27.5, .06, 0, 1.); V.put(V.harp(62, 2), 30.5, .3, 0, 1.); V.put(V.harp(66, 2), 30.5, .2, 0, 1.)
x = V.finish([(0, -4), (14, -2), (17.9, 0), (19, 3), (22, 3), (22.2, 0), (26.4, -1), (26.75, -6), (32, -7)], str(OUT / 'found.wav'), target=-16)
k = int(1.2 * SR); x[-k:] *= np.linspace(1, 0, k)[:, None]; sd.write_wav(str(OUT / 'found.wav'), x)
print(ear.report(str(OUT / 'found.wav'), str(OUT / 'found_score.jpg')))
