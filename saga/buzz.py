"""Do the lines of a film buzz? A ruled line that moves by about half its own spacing from one frame to the next has no direction: the stripes swap places
twelve times a second. Stills do not show it, and saga/flash.py does not see it, because the average brightness never changes.
  uv run python saga/buzz.py FILM ...                         where the picture is nearer to the frame before last than to the last one
  uv run python saga/buzz.py FILM --slice X,Y,T0,T1 OUT.png   one line of pixels laid out through time: honest motion slants, buzz is a checkerboard
  uv run python saga/buzz.py --test
A flag is a place to look at, not a verdict: teeth, rungs and grilles going past do it honestly. The cure for rulings: they stand still on the page, and the light or the thing moves under them."""
import sys, cv2, numpy as np
P = 36                                                                                                  # a patch, in pixels of a picture 960 wide
def frames(f):
    c = cv2.VideoCapture(f); fps = c.get(5) or 24
    while True:
        ok, x = c.read()
        if not ok: return
        yield fps, x
def measure(it):
    """-> seconds of each frame kept, change since the last (n, h, w), change since the one before last. Frames held on twos count once."""
    A, T, D1, D2 = [], [], [], []
    for k, (fps, x) in enumerate(it):
        g = cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (960, 540), interpolation=cv2.INTER_AREA).astype(np.float32)
        if A and np.abs(g - A[-1]).mean() < .02: continue
        if len(A) == 2: pool = lambda a: cv2.resize(np.abs(a), (960 // P, 540 // P), interpolation=cv2.INTER_AREA); D1.append(pool(g - A[1])); D2.append(pool(g - A[0])); T.append(k / fps)
        A = (A + [g])[-2:]
    return np.array(T), np.array(D1), np.array(D2)
def buzz(it, n=8, step=9., near=.7):
    """-> [(share of the picture, seconds, x, y in 1920ths)] for every second that has any, worst first. n frames together; step: how much a patch must change; near: 1 is a picture that only differs, 0 one that alternates"""
    T, a, b = measure(it)
    if len(T) < n: return []
    k = np.ones(n) / n; sm = lambda q: np.apply_along_axis(lambda v: np.convolve(v, k, 'valid'), 0, q); a, b = sm(a), sm(b); r = b / np.maximum(a, 1e-3); bad = (a > step) & (r < near); o = {}
    for t in np.where(bad.any((1, 2)))[0]:
        y, x = np.unravel_index(np.where(bad[t], a[t] * (1 - r[t]), -1).argmax(), r[t].shape); q = (100 * bad[t].mean(), T[t + n // 2], int(x * P * 2 + P), int(y * P * 2 + P)); s = int(q[1])
        if s not in o or q > o[s]: o[s] = q
    return sorted(o.values(), reverse=True)
def slices(f, x, y, t0, t1, out):
    H, V, r = [], [], 80
    for k, (fps, im) in enumerate(frames(f)):
        if t0 <= k / fps < t1: s = im.shape[1] / 1920; X, Y = int(np.clip(x * s, r, im.shape[1] - r - 1)), int(np.clip(y * s, r, im.shape[0] - r - 1)); H.append(im[Y, X - r:X + r]); V.append(im[Y - r:Y + r, X])
    w = max(1, 900 // len(H)); one = lambda K: np.repeat(np.repeat(np.stack(K, 1), w, 1), 2, 0); cv2.imwrite(out, np.hstack([one(H), np.full((4 * r, 8, 3), 255, np.uint8), one(V)])); print('across, then down; time runs to the right ->', out)
def test():
    """rulings 10 pixels apart: driven by half a spacing a frame they buzz; crawling, or standing still under a light that moves, they do not"""
    y, x = np.mgrid[:1080, :1920]
    def clip(move, light):
        for k in range(30): on = ((y + move * k) % 10 < 5) & ((x - 1920 * k / 30 < 0) if light else True); yield 24., np.repeat((on * 200).astype(np.uint8)[..., None], 3, 2)
    got = [bool(buzz(clip(*q))) for q in ((5, False), (1, False), (0, True))]; print('half a spacing', got[0], '| crawling', got[1], '| still under a moving light', got[2]); assert got == [True, False, False]
if __name__ == '__main__':
    a = sys.argv[1:]
    if '--test' in a: test()
    elif '--slice' in a: i = a.index('--slice'); slices(a[0], *map(float, a[i + 1].split(',')), a[i + 2])
    else:
        for f in a:
            o = buzz(frames(f)); print(f.split('/')[-1], 'nothing buzzes' if not o else f'{len(o)} places to look at')
            for s, t, x, y in o[:8]: print(f'   {s:4.1f}% of the picture at {t:6.2f} s, worst at ({x}, {y})     --slice {x},{y},{max(t - 1, 0):.1f},{t + 1:.1f} out.png')
