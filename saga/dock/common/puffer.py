"""The dead navigator's inhaler, drawn so that nobody takes it for a pistol (a stranger did: the last film's is long, with a black slot in its side). As wide as it is high: a short can in a fat bent sleeve, a wide open mouth, the red band.
    inside numba:   d, m = puffer.inhaler(x, y, z)        the same place, axes and materials as arms.inhaler: the mouth along +x, the can up (+z); put it where that one was (arms.put)
                                                          new: m == puffer.HOLE inside the mouth: black
    outside:        puffer.puff(t)                        what it breathes out when it is pressed, t seconds ago: rows x, y, z, radius in its own axes (metres), a small cloud that opens and hangs. Draw them as dots, A and 9"""
import math, numpy as np
from numba import njit
from burin import smin, box, cyl
import arms
from arms import STEEL, SHELL, BAND, HOLE
MOUTH = (.058, 0., -.0225)                                                             # the middle of its open mouth
@njit(fastmath=True, cache=True)
def inhaler(x, y, z):
    d = box(x, y, z + .010, .0185, .0155, .0270, .010); w = .0150 + .07 * max(0., x - .012); q = box(x - .035, y, z + .0225, .0230, w, .0125, .007); d = smin(d, q, .012)
    h = box(x - .062, y, z + .0225, .0200, w - .0036, .0088, .005); d = max(d, -h); m = HOLE if h < .0016 and x < .0565 else SHELL
    q = min(cyl(x, y, z - .0235, .0152, .0160, .004), cyl(x, y, z - .0405, .0095, .0035, .002))
    if q < d: d = q; m = STEEL
    q = box(x, y, z - .0115, .0200, .0170, .0046, .0045)
    if q < d: d = q; m = BAND
    return d, m
def puff(t, n=190, seed=5):
    """a stippled spray: dense and fine at the mouth, a round loose cloud after half a second, gone after 1.6 s"""
    r = np.random.default_rng(seed); u = max(float(t), 0.); a = r.uniform(0, 2 * np.pi, n); s = r.uniform(0, 1, n) ** .8; v = r.uniform(.30, 1., n) ** .8; go = 1 - math.exp(-u * 5.5); far = .078 * v * go + .010 * u; wide = (.10 + .36 * (1 - math.exp(-u * 3.2))) * s
    size = (.0005 + .0013 * r.uniform(0, 1, n) ** 2.5) * min(1., u * 18) * np.clip((1.6 - u) * 1.6 - .35 * r.uniform(0, 1, n), 0, 1)
    return np.stack([MOUTH[0] + far, MOUTH[1] + np.cos(a) * wide * far * 1.4, MOUTH[2] + np.sin(a) * wide * far + .004 * u, size], 1)
if __name__ == '__main__':                                                              # python puffer.py OUT.png : both of them, from three sides, and small
    import sys, cv2
    @njit
    def shot(W, H, az, el, which, fov):
        im = np.zeros((H, W, 3)); ca, sa, ce, se = math.cos(az), math.sin(az), math.cos(el), math.sin(el); f = (ca * ce, sa * ce, se); r = (-sa, ca, 0.); u = (-ca * se, -sa * se, ce)
        for j in range(H):
            for i in range(W):
                a = (i - W / 2) / W * fov; b = (H / 2 - j) / W * fov; ox = f[0] * .5 + r[0] * a + u[0] * b + .012; oy = f[1] * .5 + r[1] * a + u[1] * b; oz = f[2] * .5 + u[2] * b + .004; t = 0.
                for _ in range(120):
                    x, y, z = ox - f[0] * t, oy - f[1] * t, oz - f[2] * t; d, m = inhaler(x, y, z) if which else arms.inhaler(x, y, z)
                    if d < .0002 or t > 1.: break
                    t += d * .8
                if t < 1.:
                    e = .0005; g = lambda X, Y, Z: (inhaler(X, Y, Z) if which else arms.inhaler(X, Y, Z))[0]
                    nx, ny, nz = g(x + e, y, z) - g(x - e, y, z), g(x, y + e, z) - g(x, y - e, z), g(x, y, z + e) - g(x, y, z - e); l = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9; s = max(0., (nx * .3 + ny * -.5 + nz * .8) / l) * .8 + .2
                    c = (58 / 255, 31 / 255, 214 / 255) if m == BAND else (.02, .02, .02) if m == HOLE or m == arms.WINDOW else (.62, .58, .58) if m == STEEL else (.95, .93, .9)
                    im[j, i, 0] = c[0] * s; im[j, i, 1] = c[1] * s; im[j, i, 2] = c[2] * s
        return im
    V = [(-.6, .25), (-1.5, .1), (.35, .15)]; rows = [np.hstack([shot(360, 300, a, e, w, .15) for a, e in V]) for w in (0, 1)]; im = (np.vstack(rows) * 255).astype(np.uint8); s = cv2.resize(im, None, fx=.16, fy=.16, interpolation=cv2.INTER_AREA); im[:s.shape[0], :s.shape[1]] = s; cv2.imwrite(sys.argv[1], im)
