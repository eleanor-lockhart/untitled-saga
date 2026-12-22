"""Plates off the film's own model: THE KEEPER (a face at close range, owed since Uptime), FOUND, and a turnaround."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from press import *; from coven import pose
from film_found import MOON, lamp
D = Path(__file__).parent / 'demos'; D.mkdir(exist_ok=True)
save(D / 'the_keeper.png', shot(Cam((-.52, -.80, 1.05), (.03, -.02, 1.155), 50), pose(yaw=186, pitch=4, open=.5, gx=-12), [MOON, lamp(1, 1.5)], eyes=.9, sky=dict(az=42, alt=12, r=19)))
beam = light(1, (-30, -40, 26), 2.6, 10, 60, aim=(30, 40, -24.9), cone=(.62, .70))
save(D / 'found.png', shot(Cam((-.42, -.72, 1.12), (-.02, -.02, 1.10), 62), pose(yaw=188, shut=0, open=.42, gx=-21, gz=7), [MOON, beam], eyes=.9, sky=dict(az=40)))
T = [shot(Cam((0, -1.5, 1.16), (0, 0, 1.18), 60), pose(yaw=180 + a, byaw=180 + a, pitch=2, open=.5, ly=-9, ribs=0), [MOON, light(1, (.35, -1.1, .55), 1.5, 15, 1.4)], W=640, H=720, eyes=.9, pitch=7 * 3 * .6, sky=dict(az=60)) for a in (0, 40, 90, 150)]
save(D / 'turnaround.png', np.concatenate(T, 1))
