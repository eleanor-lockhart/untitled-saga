"""The steady body of a tail of sparks, ruled. A storm of single streaks blinks in every patch of the picture and fails the flash check; filled in, the same shape reads as a flame. So it is engraved, as everything else here is: long fine lines that all run back from the one point, up and over, the way sparks fly.
At the point they have grown together (A); then A and E turn about, touching; then E with black between; then only single ones, and those end in D. The lines lie closer together than the patch the eye measures (and saga/flash.py: 12 px at 1920), so a patch keeps its brightness however the thing they hang on moves.
Their lengths breathe slowly; nothing in it is new from one frame to the next. A few moving streaks (common/sparks.py) make it live: draw them BEFORE it, so that they run behind it and out of it. Over its white they blink.

    P = Plume(seed=3, spans=[(1.30, 3.7)], back=57., rise=(1., 28.), g=44.)      spans: when it is being fed. Once; not in every frame
    P.draw(img, Z, cam, t, at=(x, y, z), k=1.)      into a linear picture, with depth, as Sparks.draw. at: the point it leaves now; k: how big it is now (1.2 when something kicks it: change it over four frames or more)

n: how many lines there are. In K2 the tail is a fifth of the picture high: with 19 leaving the point it failed the flash check (27%), with 33 it passes. at: let it follow the thing slowly (film.K2_root); tied to something that swings, it blinks again. back: how fast they are left behind, metres a second, towards -x. rise: how fast the lowest and the highest go up. life: how long the lowest and the highest are, seconds of flight. drift: towards -y, metres a second. floor: they come down no lower."""
import sys, math, pathlib
sys.path.append(str(pathlib.Path(__file__).resolve().parents[2]))
import numpy as np, cv2, burin
def _s(a, b, x): u = np.clip((x - a) / (b - a), 0, 1); return u * u * (3 - 2 * u)
class Plume:
    def __init__(s, seed, n=33, spans=((0., 9.),), back=57., rise=(1., 28.), g=44., life=(.24, .47), drift=2.5, floor=.04, breath=.07):
        r = np.random.default_rng(seed); s.m = n; i = np.arange(s.m); u = i / (s.m - 1.); s.spans, s.g, s.floor, s.back, s.drift, s.breath = spans, g, floor, back, drift, breath
        s.rise = rise[0] + (rise[1] - rise[0]) * (u + .22 / s.m * (r.random(s.m) - .5)) ** 1.12; s.life = life[0] + (life[1] - life[0]) * np.sin(np.pi * np.clip(.12 + .66 * u, 0, 1)) ** .8; s.long = np.where(r.random(s.m) < .42, .98 + .24 * r.random(s.m), .66 + .22 * r.random(s.m))      # most stop short; a few single ones go on
        s.per, s.ph, s.late = 1.1 + 1.1 * r.random(s.m), r.random(s.m) * 2 * math.pi, .045 * r.random(s.m); s.white = np.where(i % 2 == 0, .30 + .14 * r.random(s.m), .11 + .06 * r.random(s.m))
    def draw(s, img, Z, cam, t, at, k=1., regs=(13, 14, 10), M=33):
        h, w = Z.shape; f = w * cam.mm / 36; at = np.array(at, float); P = [np.zeros((h, w), np.uint8) for _ in range(3)]; q = np.linspace(0, 1, M)
        for t0, t1 in s.spans:
            if t < t0: continue
            T = s.life * k; end = T * s.long * (1 + s.breath * np.sin(2 * math.pi * t / s.per + s.ph)); hi = np.minimum(end, t - t0 - s.late); lo = np.maximum(t - t1 + s.late, 0.); a = q[None] * 1.32 * T[:, None]; W = (s.rise * math.sqrt(k))[:, None]      # every line is sampled at the same shares of its life, so that neighbours can be compared
            X = np.stack([at[0] - s.back * a, at[1] - s.drift * a, np.maximum(at[2] + W * a - s.g / 2 * a * a, s.floor)], -1) - cam.eye; D = np.maximum(X @ cam.f, .3); x, y = w / 2 + f * (X @ cam.r) / D, h / 2 - f * (X @ cam.u) / D
            dx, dy = np.gradient(x, axis=1), np.gradient(y, axis=1); l = np.hypot(dx, dy) + 1e-9; nx, ny = -dy / l, dx / l; gap = np.zeros_like(x); gap[1:-1] = np.abs((x[2:] - x[:-2]) * nx[1:-1] + (y[2:] - y[:-2]) * ny[1:-1]) / 2; gap[0], gap[-1] = gap[1], gap[-2]      # how far apart two lines are, all of them counted
            e = q * 1.32; cover = 1.25 - .25 * _s(.10, .24, e) - .46 * _s(.26, .50, e) - .16 * _s(.55, .95, e); one = w / 1920
            for i in range(s.m):
                full = np.maximum(cover * gap[i], 1.05 * one); full = np.maximum(full, .16 * f / D[i] * (1 - _s(.0, .16, e)))      # at the point itself it is a hand thick
                for m, stop in zip(P, (hi[i], min(hi[i], T[i] * .86), min(hi[i], T[i] * s.white[i]))):
                    b0, b1 = lo[i], stop
                    if b1 - b0 < .012: continue
                    c = np.linspace(b0, b1, 22); g = a[i]; tip = np.clip((b1 - c) / (.30 * T[i]), 0, 1) ** .75 * (np.clip((c - b0) / (.10 * T[i]), 0, 1) ** .6 if b0 > 0 else 1.); r = np.interp(c, g, full) / 2 * tip; X_, Y_, A_, B_ = (np.interp(c, g, v) for v in (x[i], y[i], nx[i], ny[i]))
                    cv2.fillPoly(m, [np.clip(np.concatenate([np.stack([X_ + A_ * r, Y_ + B_ * r], 1), np.stack([X_ - A_ * r, Y_ - B_ * r], 1)[::-1]]) * 16 - 8, -2 ** 21, 2 ** 21).round().astype(np.int32)], 255, cv2.LINE_AA, 4)
        j, i = np.nonzero(P[0] | P[1] | P[2])
        if not len(j): return
        d = cam.f + ((i + .5 - w / 2) / f)[:, None] * cam.r + ((h / 2 - j - .5) / f)[:, None] * cam.u; d /= np.linalg.norm(d, axis=1)[:, None]; far = (at[1] - .8 - cam.eye[1]) / np.where(abs(d[:, 1]) < 1e-3, 1e-3, d[:, 1]); q = (far > 0) & (far < Z[j, i] * 1.01 + .6); j, i = j[q], i[q]      # it is a sheet that stands at one y
        for m, c in zip(P, regs): a = (m[j, i] / 255.)[:, None].astype(np.float32); img[j, i] = img[j, i] * (1 - a) + burin.LIN[c] * a
