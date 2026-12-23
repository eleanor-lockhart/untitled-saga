"""F1 to F9: Found (saga/film_found.py), our earlier short, told again in twenty seconds. Nothing is redrawn: these are its own finished frames, with time squeezed.
Each shot is a line from its own seconds to Found's: ((shot second, Found second), ...). The only thing added is on F9: a thin ring round each lamp that answers, the mark a far lamp has in this film (D7), so that they can be seen at all at this size.
    uv run python saga/film_found.py     makes the frames, if out/found/frames is empty"""
import sys, pathlib, functools
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(HERE.parent / 'common'), str(ROOT / 'saga')]
import numpy as np, cv2, burin
FR = ROOT / 'out/found/frames'
TIME = {
 'F1': ((0., 3.3), (2., 7.2)),                                       # the nave, the planet, one lamp; the push twice as fast
 'F2': ((0., 7.80), (2.4, 11.1)),                                    # nearer; the white beam comes in behind her
 'F3': ((0., 12.05), (1.5, 13.55)),                                  # her face; her eyes go to it, then her head
 'F4': ((0., 14.38), (2., 16.38)),                                   # her hand brings the hood down
 'F5': ((0., 16.52), (1.4, 17.9)),                                   # dark
 'F6': ((0., 17.80), (1.3, 19.1)),                                   # it finds her
 'F7': ((0., 19.40), (.3, 19.70), (1.35, 21.0), (2.45, 22.02), (3.3, 22.9)),     # she turns to it, narrows her eyes, and it dies
 'F8': ((0., 23.02), (.2, 23.12), (.65, 23.80), (1.25, 24.98), (2.4, 26.3)),     # what was looking for her falls, and burns
 'F9': ((0., 26.40), (.75, 27.15), (1.15, 27.96), (1.70, 28.5), (2.10, 29.0), (2.42, 29.5), (2.68, 30.), (3.8, 30.45)),    # her lamp; then the others, faster and faster
}
LAST = {'F1': 6.96, 'F2': 10.46, 'F3': 13.96, 'F4': 16.46, 'F5': 17.96, 'F7': 22.96, 'F8': 26.46, 'F9': 30.46}       # Found's own cuts: never past them
@functools.lru_cache(2)
def frame(j): return cv2.imread(str(FR / f'f_{j:04d}.png'))[..., ::-1]
def at(i, t): a = np.array(TIME[i]); return min(float(np.interp(t, a[:, 0], a[:, 1])), LAST.get(i, 99.))
def far(im, t):
    """a ring round each lamp that has answered, as D7 rings the kept lamp when it is a long way off: it opens in four frames, and a second one, fainter, goes out from it once and is gone"""
    from film_found import ez
    from press import Cam, project
    from coven import FARS
    u = ez(t, 22, 34); cam = Cam((-1.7 - .5 * u, -8.6 - 3.4 * u, .70 - .06 * u), (.75, 10, 4.35), 26); x = im.astype(np.float32); c = burin.SRGB[15] * 255; c2 = burin.SRGB[14] * 255
    for k_, (fx, fy) in enumerate(FARS):
        a = t - (28. + .5 * k_)
        if a < 0: continue
        X, Y = project(cam, (fx, fy, .35 + fy * .004), 1920, 1080); jj, ii = np.mgrid[int(Y) - 70:int(Y) + 71, int(X) - 70:int(X) + 71]; ok = (ii >= 0) & (ii < 1920); d = np.hypot(ii + .5 - X, jj + .5 - Y)
        R1 = 15 * min(1., .55 + .45 * a / .16); k = np.clip(1.1 - np.abs(d - R1), 0, 1) + np.clip(5.2 - d + .5, 0, 1); q = min(a / .7, 1.); w = np.clip(1.0 - np.abs(d - (15 + 34 * (1 - (1 - q) ** 2))), 0, 1) * (1 - q)
        for kk, col in ((w, c2), (np.clip(k, 0, 1), c)): m = (kk * ok)[..., None]; jx = np.clip(ii, 0, 1919); x[jj, jx] = x[jj, jx] * (1 - m) + col * m
    return (x + .5).astype(np.uint8)
def make(i):
    def f(t, W, H):
        q = at(i, t); im = frame(int(q * 24 + 1e-6)).copy()
        if i == 'F9': im = far(im, q)
        return np.ascontiguousarray(im if (W, H) == (1920, 1080) else cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA))
    f.__name__ = i; return f
for _i in TIME: globals()[_i] = make(_i)
if __name__ == '__main__' and sys.argv[1:] == ['bake']: print('found: nothing to bake')
