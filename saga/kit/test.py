"""Does the kit still work?   uv run python saga/kit/test.py          under a minute. It makes the example film small, from clock to screening page, and looks at what came out
The page against a bad line is a test of its own, in a browser:  node saga/kit/room_test.mjs out/example/screening bad"""
import sys, json, re, subprocess, pathlib
KIT = pathlib.Path(__file__).resolve().parent; ROOT = KIT.parents[1]; sys.path[:0] = [str(KIT)]
from wind import wind
def refuses(*a):
    try: wind(*a)
    except SystemExit as e: return str(e)
    return ''
S = [('A', 4., 'x', 'one'), ('B', 2., 'x', 'two')]; C = wind(S, [('A', None, 2.), ('B', .5, None), ('A', 3., None)], {'hit': ('A', 3.5), 'miss': ('A', 2.5)}, 10)
assert C['TOTAL'] == 4.5 and [s[4] for s in C['SEGS']] == ['A.1', 'B', 'A.2'], C['SEGS']
assert abs(C['cue_T']('hit') - 4.) < 1e-9 and abs(C['cue_T']('miss') - 3.5) < 1e-9, 'a second that nobody sees counts as the next piece of its shot'
assert C['shot_at'](2.4)[0] == 'B' and all(abs(C['T'](*C['shot_at'](x)) - x) < 1e-6 for x in (0., 1.9, 2., 3.4, 4.4)), 'there and back'
for bad in ((S + S[:1], [('A', None, None)], {}), (S, [('Z', 0, 1)], {}), (S, [('A', 1., 9.)], {}), (S, [('A', 2., 1.)], {}), (S, [('A', None, None)], {'x': ('B', 3.)}), ([('A', 1., 'x', ' ')], [('A', None, None)], {})): assert refuses(*bad), bad
print('the clock: right, and it refuses six kinds of wrong')
import make, io, contextlib
def jobs(n, gb):
    make.open = lambda *_: io.StringIO(f'MemAvailable: {int(gb * 1048576)} kB\n')
    try:
        with contextlib.redirect_stdout(io.StringIO()): return make.safe(n)
    except SystemExit: return 'no'
assert [jobs(320, 30), jobs(0, 30), jobs(4, 30), jobs(4, 9), jobs(4, 5)] == ['no', 'no', 4, 2, 'no']; del make.open; print('renders: never more processes than the memory holds')
import desk, os, tempfile, cv2, numpy as np
with tempfile.TemporaryDirectory() as t:
    o = pathlib.Path(t); [(o / d).mkdir(parents=True) for d in ('final/1920/A', 'ready', 'done')]
    for k in range(12): a = np.full((180, 320, 3), 30, np.uint8); a[:, :k * 6] = 60; a[100:140, 200:260] = 30 if k in (5, 6) else 200; cv2.imwrite(str(o / f'final/1920/A/f_{k:04d}.png'), a)      # an edge that travels, and a light that goes out for two drawings
    f = desk._flips((o, 'A')); assert [(r[2], r[5]) for r in f] == [(2, 5)], f
    h = desk.finished(o, 'A'); t0 = h[0].stat().st_mtime; (o / 'ready/A').touch(); os.utime(o / 'ready/A', (t0 + 50,) * 2); assert desk.drawn(o, 'A', h) < t0 + 50, 'handed over again: it waits'
    (o / 'done/A').touch(); os.utime(o / 'done/A', (t0 + 60,) * 2); assert desk.drawn(o, 'A', h) > t0 + 50, 'drawn since, though not one frame had to be written again'
print('the desk: finds a light that goes out for two drawings, and knows what is drawn')
def run(*a): r = subprocess.run([sys.executable, *map(str, a)], cwd=ROOT, capture_output=True, text=True); assert r.returncode == 0, r.stdout[-600:] + r.stderr[-1500:]; return r.stdout
M = KIT / 'make.py'; out = ROOT / 'out/example'; run(KIT / 'example/sound/score.py')
assert 'not measured for flashing' in run(M, 'example', 'block', 'A', 320, 2) and 'frames over the limit none' in run(M, 'example', 'block', 'B', 320, 1); print('blocks: one on every second frame, one on every frame and measured')
run(M, 'example', 'join', 'test', '--w', 320, '--blocks'); j = json.loads((out / 'cuts/test.json').read_text()); assert j['frames'] == 289 and j['made'] == {'A.1': 'block on twos', 'B': 'block', 'A.2': 'block on twos'}, j
c = run(M, 'example', 'check', 'test'); assert '289 frames at 320 wide; as the clock says' in c and 'TOO KIND' in c and re.search(r'sound -2\d\.\d LUFS', c), c; print('joined: 289 frames, with sound, and the check says what it cannot know yet')
assert 'verdict' in subprocess.run([sys.executable, str(M), 'example', 'read', 'nobody'], cwd=ROOT, capture_output=True, text=True).stderr + subprocess.run([sys.executable, str(M), 'example', 'read', 'test'], cwd=ROOT, capture_output=True, text=True).stderr; print('no stranger before your own verdict')
r = run(M, 'example', 'room', '--w', 320, '--preset', 'ultrafast'); h = (out / 'screening/index.html').read_text(); D = json.loads(re.search(r'const D=(\{.*?\}),KEY=', h, re.S)[1]); assert '__' not in re.sub(r'<script>.*', '', h, flags=re.S) and len(D['reels']) == 2 and abs(sum(x['len'] for x in D['reels']) - D['total']) < 1e-3 and all((out / 'screening' / x['f']).stat().st_size == x['bytes'] for x in D['reels']), D['reels']
print('the screening page: two reels that add up to the film. All well')
