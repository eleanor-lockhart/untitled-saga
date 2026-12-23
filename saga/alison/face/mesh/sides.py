import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent)); from six import *
r = []
for w in (YOUNG, OLDER): f = Face(w); r.append(np.hstack([f.shot(480, 480, pose(yaw=y, gaze=None, pitch=p, lift=l)) for y, p, l in ((-60, 0, 0), (-88, 0, 0), (60, 0, 0), (0, -22, 0), (15, 5, 1.))]))
cv2.imwrite(str(OUT / 'wip/sides.png'), np.vstack(r)[..., ::-1])
