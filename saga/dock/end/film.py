"""The only signature: the strip of sixteen, after the story, in the dark."""
import crimson
import numpy as np, burin
def sm(a, b, x): t = min(max((x - a) / (b - a), 0.), 1.); return t * t * (3 - 2 * t)
def END(t, W, H):
    S = burin.SRGB * 255; im = np.zeros((H, W, 3), np.uint8); im[:] = (S[0] + .5).astype(np.uint8); s = max(2, round(W / 160)); x0 = (W - 16 * s) // 2; y0 = round(H * .5 - s / 2)
    n = int(min(max((t - .9) / .045, 0), 16)); a = 1 - sm(2.4, 2.9, t)
    for k in range(n): im[y0:y0 + s, x0 + k * s:x0 + (k + 1) * s] = (S[k] * a + S[0] * (1 - a) + .5).astype(np.uint8)
    return im
