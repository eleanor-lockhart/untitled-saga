"""FOUND: a motion test for the saga. Thirty-two seconds, no words, no captions.
A light is kept. A light comes looking. She lets it find her.

    uv run python saga/film_found.py [--small] [--still 3.0 9.5 ...]"""
import sys, math, hashlib, pickle
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parents[1]))
from press import *; from coven import pose
FPS, DUR = 24, 32
OUT = Path(__file__).parents[1] / 'out/found'; SMALL = '--small' in sys.argv
W, H, SS = (960, 540, 1) if SMALL else (2560, 1440, 1)            # printed large, delivered at 1920 x 1080
def ez(t, a, b, x0=0., x1=1.):
    u = min(max((t - a) / (b - a), 0), 1); return x0 + (x1 - x0) * u * u * (3 - 2 * u)
def key(t, *ks):
    """poses held on twos, with a quick eased change between them: (time, value, seconds the change takes)"""
    v = ks[0][1]
    for a, b, d in ks[1:]: v = v + (b - v) * ez(t, a, a + d)
    return v
MOON = light(0, (-.62, .55, .42), .85, -1)
def lamp(s, p, r=1.3): return light(1, (0, -.70, .535 - .02 * (1 - s)), p * s, 15, r, skip=17, near=.24)
WIDE = dict(az=16, alt=9, r=17, baz=37)

# at, what happens, whose light, lamp / the other thing / she faces (screen sides), sound, the viewer now knows. Written AFTER the film, which is the fault it is here to show.
BOARD = [
    (0.0, 'A row of ribs on a waste. Under them one small lit figure. Slow push.', 'F, one point', 'right / none / right', 'wind; the low bell', 'someone keeps a light where there is nothing else'),
    (7.0, 'Nearer. A white beam comes in behind her.', 'F on her, A arriving', 'right / LEFT / right', 'the beam hums in at 8.0', 'something is searching, and it is behind her'),
    (10.5, 'Her face. The eyes open, then go to it.', 'F from below', 'right / LEFT / eyes LEFT', 'near silence', 'she has noticed; she is not afraid'),
    (14.0, 'Her hand brings the hood down over the lamp.', 'F, then none', 'centre / left / not seen', 'iron on iron', 'she put it out herself, to hide it'),
    (16.5, 'Dark. The beam finds her anyway. She turns her whole head to it and narrows her eyes.', 'none, then A', 'out / LEFT / turns LEFT', 'the organ under the hum', 'it has found her, and she has decided'),
    (22.0, 'The beam goes.', 'none', 'out / left / LEFT', 'everything stops', 'she did that'),
    (23.0, 'Wide. The searcher swings loose, burns, falls far off.', 'A stuttering, then embers', 'out / LEFT / left', 'one far thud', 'what looked at her is dead'),
    (26.5, 'Her lamp comes back. One by one, others answer along the horizon.', 'F, then many F', 'right / gone / right', 'a bell for each', 'she was never the only one hiding'),
]
PANELS = [5.0, 9.9, 13.4, 15.15, 21.0, 22.5, 23.4, 30.4]              # the instant each row is drawn at: the change, not the start

def fall(v): return (-560 + 230 * v, 1400, 470 - 440 * v ** 1.9)

def frame(t):
    """-> kwargs for shot(), or a cut. Figures on twos; the camera, in the two wides, on ones."""
    t2 = math.floor(t * 12 + 1e-6) / 12
    if t < 7:                                                       # 1. the waste, the nave, the lamp
        u = ez(t, -3, 10); c = Cam((-2.0 + .5 * u, -11.6 + 3.6 * u, .62 + .1 * u), (.75, 10, 4.35), 26)
        return dict(cam=c, P=pose(yaw=184, open=.3), lights=[MOON, lamp(1, 2.2, 1.8)], glow=.5, sky=WIDE)
    if t < 10.5:                                                    # 2. her; and something white, far off, looking
        a = ez(t, 8.0, 11.5); src = (34 + 14 * a, 150, 27); to = (4 + 46 * a, 78, 0)
        return dict(cam=Cam((-1.25, -1.95, 1.0), (-.02, -.1, 1.12), 44), P=pose(yaw=190, open=.28, gz=-10), lights=[MOON, lamp(1, 1.6)], glow=.4, sky=dict(az=30, alt=14),
                    shaft=dict(src=src, to=to, half=3.2, k=.8 * ez(t, 8.0, 8.3), n=16, lamp=9) if t >= 8 else None)
    if t < 14:                                                      # 3. she knows
        return dict(cam=Cam((-.42, -.72, 1.12), (-.02, -.02, 1.10), 62), P=pose(yaw=key(t2, (0, 188), (12.75, 202, .42)), open=key(t2, (0, .22), (11.5, .60, .25)), gx=key(t2, (0, 0), (12.75, 30, .17)), gz=key(t2, (0, -10), (11.5, 0, .25))),
                    lights=[MOON, lamp(1, 1.5)], eyes=.9, sky=dict(az=40))
    if t < 16.5:                                                    # 4. iron comes down
        s = key(t2, (0, 1.), (15.0, .55, .25), (15.5, .0, .25)); z = -.150 * (1 - s); g = key(t2, (0, .05), (14.0, 0., .5))
        return dict(cam=Cam((-.95, -1.55, .98), (.0, -.60, .72), 50), P=pose(yaw=184, hand=1, hax=0, hay=-.755, haz=.805 + z + g, shut=s, curl=.4), lights=[MOON, lamp(s, 1.3)], glow=.45 * s, sky=dict(az=25))
    if t < 23:                                                      # 5. it finds her
        x = key(t, (0, -7.5), (18., 0., 1.0)); dead = t >= 22.0
        src = np.array([-30., -40, 26]); hit = np.array([x * .13, 0, 1.1]); a = hit - src
        beam = light(1, src, 0 if dead or t < 18 else 2.6, 10, 60, aim=a, cone=(.62, .70))
        return dict(cam=Cam((-.42, -.72, 1.12), (-.02, -.02, 1.10), 62), P=pose(yaw=key(t2, (0, 202), (20.0, 228, .75)), shut=0, open=key(t2, (0, .6), (21.25, .34, .17)), gx=key(t2, (0, 0), (19.75, 30, .17), (20.25, 8, .5)), gz=key(t2, (0, 0), (20.0, 5, .5))),
                    lights=[MOON, beam], eyes=.9, sky=dict(az=40))
    u = ez(t, 22, 34); s = key(t2, (0, 0.), (26.5, 1., .5)); n = sum(t >= q for q in (28., 28.5, 29., 29.5, 30.))
    cam = Cam((-1.7 - .5 * u, -8.6 - 3.4 * u, .70 - .06 * u), (.75, 10, 4.35), 26); sh = None
    if t < 24.0 and not 23.75 <= t2 < 23.83:                        # what was looking at her is coming apart: its light swings loose, stutters, and is gone
        src = cam.eye + (np.array(fall(max(t - 23.25, 0) / 1.75)) - cam.eye) / 7; a = .5 + 1.5 * math.sin((t - 23) * 5.2)
        sh = dict(src=tuple(src), to=tuple(src + np.array([math.sin(a) * 60, 10., -math.cos(a) * 60])), half=4.5, k=.8, n=16, lamp=10)
    return dict(shaft=sh, cam=cam, P=pose(yaw=184, open=.3, shut=s, far=n), lights=[MOON, lamp(s, 2.2, 1.8)], glow=.5, sky=WIDE)

def over(img, t, cam):
    """the little that is drawn by hand on top: what fell out of the sky, and the sixteen registers at the end"""
    H, W = img.shape[:2]; k = W / 1920
    if 24.0 <= t < 25.0:                                          # it falls in the open sky left of the ribs, where nothing is in front of it
        at = lambda v: project(cam, fall(v), W, H); u = (t - 23.25) / 1.75
        for q in range(14, -1, -1):
            v = u - q * .012
            if v > 0: dot(img, *at(v), (5.2 - q * .33) * k, 14 if q else 10)
    if 25.0 <= t < 26.5:                                           # and burns on the horizon, unevenly, and goes out
        t2 = math.floor(t * 12 + 1e-6) / 12; x, y = project(cam, (-330, 1400, 24), W, H); d = (1 - (t2 - 25) / 1.5) ** .7
        for q in range(9):
            h = (30, 22, 58, 34, 72, 40, 50, 20, 28)[q] * d * (.8 + .4 * math.sin(q * 5 + t2 * 31)) * k; cx = x + (q - 4) * 10 * k; w = 11 * k
            cv2.fillPoly(img, [np.int32([(cx - w, y), (cx + 5 * k, y - h), (cx + w, y)])], tuple(int(v * 255 + .5) for v in burin.SRGB[14 if q % 3 else 13]), cv2.LINE_AA)
    if t >= 30.5:
        for q in range(16):
            if t >= 30.5 + q / 24:
                c = tuple(int(v * 255 + .5) for v in burin.SRGB[q]); img[int(H * .955):int(H * .955) + int(10 * k), int(W * .5 + (q - 8) * 18 * k):int(W * .5 + (q - 8) * 18 * k + 14 * k)] = c
    return img

def main():
    fr = OUT / ('small' if SMALL else 'frames'); fr.mkdir(parents=True, exist_ok=True); last = (None, None)
    if '--still' in sys.argv: ts = [float(a) for a in sys.argv[sys.argv.index('--still') + 1:]]; idx = [int(round(t * FPS)) for t in ts]
    else: idx = range(FPS * DUR)
    if '--part' in sys.argv:
        import numba; a, b = (int(v) for v in sys.argv[sys.argv.index('--part') + 1].split('/')); numba.set_num_threads(max(1, 32 // b)); idx = [i for i in idx if (i // 12) % b == a]
    for i in idx:
        p = fr / f'f_{i:04d}.png'
        if p.exists() and '--still' not in sys.argv and '--force' not in sys.argv: continue
        t = i / FPS; k = frame(t); cam = k['cam']; sig = hashlib.md5(pickle.dumps((cam.row(), {a: b for a, b in k.items() if a != 'cam'}))).hexdigest()
        if sig != last[0]: last = (sig, shot(W=W, H=H, ss=SS, **k))
        im = over(last[1].copy(), t, cam); save(p, im if SMALL else cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_AREA))
        if i % 24 == 0: print(i, flush=True)
if __name__ == '__main__': main()
