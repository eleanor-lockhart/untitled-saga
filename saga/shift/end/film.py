"""The only signature: the strip of sixteen, after the story, in the dark."""
import sys, pathlib
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / 'common')]
from tools import *
import numpy as np
import burin
def END(t, W, H):
    im = np.zeros((H, W, 3), np.uint8); im[:] = (burin.SRGB[0] * 255 + .5).astype(np.uint8); s = max(2, round(W / 160)); x0 = (W - 16 * s) // 2; y0 = round(H * .5 - s / 2)
    n = int(min(max((t - .9) / .045, 0), 16)); a = 1 - sm(3.2, 3.8, t)
    for k in range(n): im[y0:y0 + s, x0 + k * s:x0 + (k + 1) * s] = (burin.SRGB[k] * 255 * a + burin.SRGB[0] * 255 * (1 - a) + .5).astype(np.uint8)
    return im
