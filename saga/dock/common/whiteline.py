"""How the soldiers kill. A white line ruled straight across the picture, from a lamp to a person and on, for three frames, then gone. Exact and dry, like a ruler laid down: no glow, no sparks, nothing grows.

    import whiteline as WL
    img = WL.line(img, Z, cam, lamp, person, t, t0)      the picture with the line on it at second t. Before t0 and after its last frame img comes back untouched
        img     the page before burin.down (linear float32, any size), or a finished uint8 picture
        Z       how far off everything is ALONG THE RAY (glim's G.Z, hkit's L.Z, cast's Z, or what over() gives back), the size of img or a whole multiple of it. None: nothing hides the line
        cam     burin.Cam, hkit's View, or a camera's row of 13 numbers
        lamp, person   two points of the world: where it begins (army.lamps(Q)[k]), and the middle of whoever it goes through. It goes on past them, `on` metres; whatever is nearer hides it, so a wall behind them ends it
    k = WL.now(t, t0)            which drawing of it this is: 0, 1, 2; None when it is not there. At 0 whoever is hit has not moved yet; from 1 on the lamp is out and the body goes
    WL.after(t, t0)              seconds since it went through them, 0 before: for whatever they do then
More: n = how many frames (3); wide = pixels of a picture 1920 wide (5.); root = how much wider it is where it leaves the lamp (2.6); reg = 10, white; key = a line of ink along both sides, so that it can be seen on white (1.6 pixels, 0 for none); on = 60."""
import math
import numpy as np, burin
from numba import njit, prange
FPS = 24
def now(t, t0, n=3): k = int(math.floor((t - t0) * FPS + .5)); return k if 0 <= k < n else None
def after(t, t0): return max(t - t0 - .5 / FPS, 0.)
@njit(parallel=True, fastmath=True)
def _cover(A, B, Z, kz, f, r, u, F, x0, y0, d0, x1, y1, d1, half, root, foot, key):
    """A: how much of each sample is white, B: how much is the ink beside it. d: depth, x and y on the page"""
    h, w = A.shape; ux, uy = x1 - x0, y1 - y0; L = math.sqrt(ux * ux + uy * uy) + 1e-9; ux /= L; uy /= L; pad = half * root + key + 2
    for j in prange(h):
        y = j + .5
        if y < min(y0, y1) - pad or y > max(y0, y1) + pad: continue
        a, b = min(x0, x1) - pad, max(x0, x1) + pad
        if abs(uy) > 1e-3: c = x0 + (y - y0) * ux / uy; e = pad / abs(uy) + 1; a, b = max(a, c - e), min(b, c + e)
        for i in range(max(int(a), 0), min(int(b) + 1, w)):
            x = i + .5; s = (x - x0) * ux + (y - y0) * uy; v = abs((x - x0) * uy - (y - y0) * ux)
            if s < 0: v = math.sqrt(v * v + s * s); s = 0.
            if s > L: continue
            k = s / L; dep = 1. / (1. / d0 + (1. / d1 - 1. / d0) * k); sx, sy = (x - w * .5) / w, (h * .5 - y) / w
            if kz > 0:
                q0, q1, q2 = f[0] * F + r[0] * sx + u[0] * sy, f[1] * F + r[1] * sx + u[1] * sy, f[2] * F + r[2] * sx + u[2] * sy
                if dep / F * math.sqrt(q0 * q0 + q1 * q1 + q2 * q2) > Z[j * kz + kz // 2, i * kz + kz // 2] + .02: continue
            g = max(1. - s / foot, 0.); hw = half * (1. + (root - 1.) * g * g); A[j, i] = min(max(hw - v + .5, 0.), 1.); B[j, i] = min(max(hw + key - v + .5, 0.), 1.)
def line(img, Z, cam, a, b, t=0., t0=0., n=3, wide=5., root=2.6, on=60., reg=10, key=1.6):
    k = now(t, t0, n)
    if k is None: return img
    C = np.asarray(cam.row() if hasattr(cam, 'row') else cam, float); eye, f, r, u, F = C[:3], C[3:6], C[6:9], C[9:12], float(C[12]); a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; c = b + d / np.linalg.norm(d) * on; T = np.linalg.inv(np.stack([f * F, r, u], 1)); p, q = T @ (a - eye), T @ (c - eye)
    if p[0] < .08 * 1. and q[0] < .08: return img
    for m, o in ((p, q), (q, p)):                                                                       # what is behind the camera is cut off
        if m[0] < .08: m += (o - m) * (.08 - m[0]) / (o[0] - m[0])
    h, w = img.shape[:2]; g = lambda m: (w / 2 + w * m[1] / m[0], h / 2 - w * m[2] / m[0], m[0] * F); x0, y0, d0 = g(p); x1, y1, d1 = g(q); L = math.hypot(x1 - x0, y1 - y0) + 1e-9; far = 3. * w
    if L > far: s = far / L; e = 1 / (1 / d0 + (1 / d1 - 1 / d0) * s); x1, y1, d1 = x0 + (x1 - x0) * s, y0 + (y1 - y0) * s, e
    A, B = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32); s = w / 1920; thin = 1. if k < n - 1 else .55
    _cover(A, B, np.asarray(Z, np.float32) if Z is not None else np.zeros((1, 1), np.float32), Z.shape[0] // h if Z is not None else 0, f, r, u, F, x0, y0, d0, x1, y1, d1, wide * thin * .5 * s, root, .10 * w, key * s)
    j, i = np.nonzero(B > 0); o = img.copy(); e, v = B[j, i, None], A[j, i, None]
    if img.dtype == np.uint8:
        x = img[j, i] / 255.; x = np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)
    else: x = img[j, i]
    x = x * (1 - e) + burin.LIN[0] * e; x = x * (1 - v) + burin.LIN[reg] * v
    o[j, i] = (np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055) * 255 + .5).astype(np.uint8) if img.dtype == np.uint8 else x; return o
