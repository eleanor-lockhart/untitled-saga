"""The smallest scene: one thing, the ground, a sky, one lamp. Copy it and change it.   uv run python saga/kit/scene.py [out.png]
A picture is made in three passes: burin.trace asks what is where and how light it is, burin.engrave cuts that into lines, burin.down makes pixels."""
import sys, math, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / 'saga'))
import numpy as np, cv2, burin
from numba import njit
from burin import Cam, light, box

STONE, GROUND, SKY = 0, 1, 2                                    # materials: any number from 0 to 31
RAMP = np.zeros((32, 8), np.int64)                              # a material's registers, from dark to light (0 #0a0a12 .. F #ffd870)
NR = np.full(32, 2, np.int64)                                   # how many of them count
OWN = np.zeros(32, np.int64)                                    # 0: the last step takes the light's register (STYLE rule 3). 1: it keeps its own
for m, r in {STONE: [0, 1, 2, 3, 9], GROUND: [0, 1, 2, 3], SKY: [0, 1, 2, 3]}.items(): RAMP[m, :len(r)] = r; NR[m] = len(r)
OWN[SKY] = 1; OWN[GROUND] = 1                                   # broad ground or water near a lamp goes flat yellow without this

@njit(fastmath=True)
def scene(x, y, z, P):
    """the distance from a point to the nearest thing (metres: x right, y away, z up), and its material. P: this frame's numbers, whatever moves"""
    a = P[0]; xx = x * math.cos(a) + y * math.sin(a); yy = -x * math.sin(a) + y * math.cos(a)
    d = box(xx, yy, z - 1., .5, .5, 1., .05)
    return (d, STONE) if d < z else (z, GROUND)
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    """where the engraved lines run: one pair of lines for every 2 this grows. Let it follow the form"""
    return z * 20 if m == STONE else math.hypot(x - 1.6, y + 1.2) * 14      # round the lamp

def frame(t, W, H, ss=2):
    w, h = W * ss, H * ss; cam = Cam((0, -7, 1.7), (0, 0, 1.1), mm=35); pitch = 7. * ss * W / 1920
    lights = [light(0, (-.6, .3, .7), .25, -1), light(1, (1.6, -1.2, 1.5), 1.5, 15, 2.5)]      # weak, from a direction, colours nothing (-1); a lamp at a place: power, register F, reach in metres
    M, T, F, K, Z = burin.trace(scene, phase, w, h, cam.row(), np.array([.5 + .3 * t]), np.array(lights, float), 200., .08, .5 / cam.mm * 36 / w)
    # M material (-1: nothing there), T how light 0..1, F the lines' phase, K the light's register for the last step (-1: none), Z the distance
    up = np.arcsin(np.clip(burin.rays(cam, w, h)[..., 2], -1, 1)); sky = M < 0; row = np.mgrid[:h, :w][0]
    M = np.where(sky, SKY, M).astype(np.int16); T = np.where(sky, .75 * np.exp(-np.maximum(up, 0) * 5), T).astype(np.float32); F = np.where(sky, row / pitch, F).astype(np.float32)
    return burin.down(burin.engrave(M, T, F, K, RAMP, NR, OWN, pitch, .10, burin.LIN), ss)

if __name__ == '__main__':
    p = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / 'out/scene.png'); p.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(p), frame(0., 960, 540)[..., ::-1]); print(p)
