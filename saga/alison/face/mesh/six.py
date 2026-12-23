import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent)); import numpy as np, cv2
from act import *
OUT = ROOT / 'out/alison/face/mesh'; CAM = (0, 1250, 0); FAR = (0, 9000, 0)
SIX_Y = [pose(pitch=6, gaze=CAM, lid=.80, browin=-1., browout=-.4), pose(corner=(.95, .98), cheek=(1., .9), lidlow=.7, part=4.4, jaw=2., browout=4.6, browin=7., roll=-4, gaze=CAM, lid=1.06),
         pose(corner=(.64, .58), stretch=1.5, gaze=FAR, drift=.8, spark=0, pitch=2, pupil=.85, lid=.96, browin=2.2, browout=2.2), pose(browin=9.5, browout=3., knit=3.4, wide=2.3, lidlow=.7, stretch=3.5, corner=-.25, part=2.5, jaw=5, pitch=-3, yaw=6, gaze=(-60, 1250, 60), pupil=.75),
         pose(lid=.50, drift=2.2, gaze=(60, 9000, -700), spark=0, part=1.6, jaw=1.5, roll=6, browout=-.6, pitch=-2, pupil=1.4), pose(lid=.9, lidlow=1.3, knit=1.8, browin=-1.8, press=.9, pitch=-4, yaw=-9, gaze=CAM, corner=(-.05, .06))]
SIX_O = [dict(p) for p in SIX_Y]; SIX_O[0] = pose(gaze=CAM, corner=.13, cheek=.15, browin=.4, browout=1.2, roll=2); SIX_O[1] = pose(corner=(1.1, 1.0), cheek=(1.1, 1.), lidlow=.5, part=7., jaw=4, browout=3.5, browin=3, roll=5, pitch=3, gaze=CAM, lid=.86)
def six(who, P, name, w=640):
    f = Face(who); im = [f.shot(w, w, p) for p in P]; s = np.vstack([np.hstack(im[:3]), np.hstack(im[3:])]); cv2.imwrite(str(name), s[..., ::-1]); return s
if __name__ == '__main__':
    tag = sys.argv[1] if len(sys.argv) > 1 else None
    for w, P, n in ((YOUNG, SIX_Y, 'six_young'), (OLDER, SIX_O, 'six_older')): six(w, P, OUT / 'wip' / f'{n}_{tag}.png' if tag else OUT / f'{n}.png')
