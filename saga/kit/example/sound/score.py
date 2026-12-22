"""The sound of Two lamps -> out/FILM/sound/mix.wav, which `make.py FILM join` puts under the picture. Every time comes from the clock.    uv run python saga/kit/example/sound/score.py
Silence is part of it: the sea stops for as long as the shutter moves, so that the lamp is heard as well as seen."""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent; FILM = HERE.parent; ROOT = next(p for p in HERE.parents if (p / 'saga/kit/wind.py').exists()); sys.path[:0] = [str(FILM), str(ROOT)]
import numpy as np, clock
from backlot import sound as sd
SR, on = sd.SR, {n: x for _, _, _, x, n in clock.SEGS}; Q = clock.cue_T; m = sd.Mix(clock.TOTAL)
sea = sd.lowpass(sd.sea(clock.TOTAL + 1, period=5.2, seed=2), 1400)[:int(clock.TOTAL * SR)]; t = np.arange(len(sea)) / SR
gate = np.interp(t, [on['B'] - .04, on['B'], on['A.2'] - .02, on['A.2'] + .5], [1, .16, .16, 1]); m.add(sea * gate, at=0, gain=-15, send=-24)
n = 11
for k in range(n):                                                                        # the shutter runs down its rack: a click for every tooth, quicker in the middle
    u = (k + .5) / n; at = Q('sinks') + (Q('open') - Q('sinks')) * (.5 - np.sin(np.arcsin(1 - 2 * u) / 3)); m.add(sd.partials(310 + 25 * (k % 3), .16, [1, .6, .4], [1, 2.31, 4.1], [.10, .06, .03]), at=at, gain=-15, pan_=-.05, send=-18)
m.add(sd.bell(146.83, 6, bright=.35), at=Q('open'), gain=-13, send=-10)                    # it is open: one low note, and it rings on over the cut
for name, long in (('answer1', .9), ('answer2', 4.)): m.add(sd.glass(587.33, long, t60=long), at=Q(name), gain=-19, pan_=.55, send=-7)      # far off, to the right, two octaves up: the same note
out = ROOT / 'out' / FILM.name / 'sound/mix.wav'; out.parent.mkdir(parents=True, exist_ok=True); x = sd.master(m.render(), target_lufs=-20, ceiling=-1.5)[:int(clock.TOTAL * SR)]; x = np.pad(x, ((0, int(round(clock.TOTAL * SR)) - len(x)), (0, 0))); sd.write_wav(str(out), x); print(out, '%.2f s, %.1f LUFS' % (len(x) / SR, sd.loudness(x)))
