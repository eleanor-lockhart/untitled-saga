import sys, pathlib, time; R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / 'common'), str(R.parent)]
import numpy as np, cv2
from act import *
r = []; C = (0, 1250, 0)
for w, P in (('alison', (pose(pitch=6, gaze=C, lid=.8), pose(yaw=-30, time=3), pose(gaze=C, fall=1), pose(yaw=35, fallt=.35))), ('navigator', (pose(gaze=C, corner=.3, cheek=.3), pose(yaw=-25, corner=1, cheek=1, part=6, jaw=4, time=2), pose(yaw=30, burnt=0), pose(pitch=-10)))):
    f = face(w); t = time.time(); a = [f.shot(480, 480, p, ss_=2, look=(0, 0, -30), mm=92) for p in P]; print(w, (time.time() - t) / 4); r.append(np.hstack(a))
cv2.imwrite(str(ROOT / 'out/alison/wip/look.png'), np.vstack(r)[..., ::-1])
