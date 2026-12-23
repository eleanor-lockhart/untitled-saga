import sys, pathlib, time; sys.path.insert(0, str(pathlib.Path(__file__).parent)); import numpy as np, cv2
from act import *
O = ROOT / 'out/alison/face/mesh/wip'; im = []; C = (0, 1250, 0)
for w, q in ((YOUNG, dict(pitch=6, gaze=C, lid=.88)), (OLDER, dict(gaze=C))):
    f = Face(w); t = time.time(); im.append(f.shot(800, 800, pose(**q))); print(time.time() - t); im.append(f.shot(800, 800, pose(yaw=-38)))
cv2.imwrite(str(O / f'{sys.argv[1]}.png'), np.hstack([np.vstack(im[:2]), np.vstack(im[2:])])[..., ::-1])
