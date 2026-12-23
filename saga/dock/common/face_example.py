"""A person made with act5, for FACES5.md. python saga/dock/common/face_example.py out.png"""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R / p) for p in ('saga/dock/common', 'saga/dock', 'saga', 'saga/kit')]
import crimson, cv2, numpy as np, act5, time
from act5 import *
def hair(s, p):
    crop = lambda u, v: v - (24 + np.clip(60 - np.abs(u), 0, 40) * .9 - np.clip(np.abs(u) - 90, 0, 90) * .9)
    cross = lambda u, v: np.maximum(1.5 - np.abs(u + 30 + .10 * v), 0) * (np.abs(v + 6) < 48) + np.maximum(1.5 - np.abs(v + 13), 0) * (np.abs(u + 30) < 24) - .01
    return [patch(s, crop, HAIR, 2., .8, lambda u, v: u), patch(s, cross, MARK, .6)] + ears(.8) + peaked(38)
D = person(dict(name='admiral', epaulettes=0, coat=dict(gap=(4, -4), z0=-180, zf=-120, zb=-112, x0=60, x1=66, y0=62, y1=66, buckle=0), lower=.05, jaw=.10, cheekw=.0, open=.80, tilt=-.2, hood=1.4, brow=1.6, hair=hair,
  G=grade(SKIN=(.95, .9, .30), LIP=(.7, 1., .3), HAIR=(1., .9, .2), CAP=(1.1, .9, .2), PEAK=(.8, 1., .2), BAND=(.7, 1., .2), CLOTH=(.6, 1., .1)),
  **ramps({SKIN: [0, 1, 8, 9, 10], LIP: [0, 0, 1], BROW: [0, 1, 8], LASH: [0, 0], WHITE: [1, 1, 8, 8, 9, 10], IRIS: [0, 0, 1, 8, 9], HOLE: [0, 0], TOOTH: [8, 9], HAIR: [0, 8, 9], CLOTH: [0, 0, 1, 8], MARK: [13, 13], CAP: [1, 8, 9, 10], PEAK: [0, 0, 1, 8], BAND: [0, 1, 8], METAL: [1, 8, 10], TRIM: [1, 8, 9], CORD: [0, 13], SASH: [0, 1], CHAR: [0, 1]}, range(24))), like=OLDER)
if __name__ == '__main__':
    f = act5.face('admiral'); t0 = time.time(); a = f.shot(480, 480, pose(lid=.8, browin=-2, knit=1), ss_=2, mm=110, look=(0, 0, 0)); print(time.time() - t0); t0 = time.time(); b = f.shot(480, 480, pose(lid=.8, browin=-2, knit=1, yaw=38), ss_=2, mm=110, look=(0, 0, 0)); print(time.time() - t0)
    cv2.imwrite(sys.argv[1] if len(sys.argv) > 1 else str(R / 'out/dock/wip/faces/face_example.png'), np.hstack([a, b])[..., ::-1])
