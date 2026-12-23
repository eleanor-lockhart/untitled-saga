"""is put() right in somebody else's picture: the two of them, large, small, on a wall, far"""
import sys, pathlib, time; R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / 'common'), str(R.parent)]
import numpy as np, cv2, burin, act
from act import pose, put
W, H = 1280, 720; cam = burin.Cam((0, -2.2, 1.6), (0, 0, 1.55), 35)
M = np.zeros((H, W), np.int16); T = np.full((H, W), .5, np.float32); F = np.mgrid[:H, :W][0].astype(np.float32) / 6; K = np.full((H, W), -1, np.int8); Z = np.full((H, W), 1e9, np.float32); RA = np.zeros((32, 8), np.int64); RA[0, :2] = 1, 2; n = np.full(32, 2); TAB = act.tables(RA, n, n * 0)
put(M, T, F, K, Z, cam, 'alison', (-.3, 0, 1.6), pose(yaw=20, gaze=(.35, .1, 1.6)), facing=(.4, -1, 0), light=15); put(M, T, F, K, Z, cam, 'navigator', (.35, .1, 1.62), pose(yaw=-20, gaze=(-.3, 0, 1.6), corner=.5, cheek=.5), facing=(-.4, -1, 0), light=15)
for q in range(2):
    t = time.time(); put(M, T, F, K, Z, cam, 'alison', (-1.0, 1., 1.9), pose(time=2), facing=(.3, -1, 0), up=(1, 0, .2), rim=((-1, .5, 0), 1.2, 12)); t1 = time.time(); put(M, T, F, K, Z, cam, 'navigator', (.9, 6., 1.9), pose()); print('mid %.2f small %.2f s' % (t1 - t, time.time() - t1))
cv2.imwrite(str(act.ROOT / 'out/alison/wip/put.png'), burin.down(burin.engrave(M, T, F, K, *TAB, 6., .1, burin.LIN), 1)[..., ::-1])
