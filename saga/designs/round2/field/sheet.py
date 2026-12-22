"""Looking at the parts: the six families of cargo, and the tug from six sides. uv run python saga/designs/round2/field/sheet.py"""
from kit import *
import time
t = time.time(); W, H = 640, 480; a = []
for k in range(6):
    a.append(draw([thing(k, (0, 0, 0), turn(28, 14, 30), (k * 7 + 1.,)), thing(k, (4, 60, 12), turn(-50, 20, 80), (k * 5 + 3.,))], Cam((2, -26, 3), (1, 0, 1), 42), [sun((-.6, -.5, .6), 1.15), sun((.5, .1, -.9), .2, -1)], W, H))
save(WIP / 'cargo_sheet.png', np.vstack([np.hstack(a[:3]), np.hstack(a[3:])])); print('cargo', round(time.time() - t, 1)); t = time.time(); a = []
for eye, load, arm in (((24, -20, 8), POD, 1), ((26, 16, 4), TANKS, 1), ((-22, 18, 10), POD, 1), ((30, 0, 3), None, 1), ((3, -34, 2), PIPES, 1), ((14, -10, 26), None, 0)):
    o = [thing(TUGK, (0, 0, 0), None, (arm, 0., -.35))] + ([held((0, 0, 0), np.eye(3), load, 1., .5)] if load is not None else [])
    a.append(draw(o, Cam(eye, (0, 0, .5), 42), [sun((.5, -.6, .6), 1.15)], W, H, amb=.12))
save(WIP / 'tug_sheet.png', np.vstack([np.hstack(a[:3]), np.hstack(a[3:])])); print('tug', round(time.time() - t, 1))
t = time.time(); a = [draw([thing(GANTRY, (0, 0, 0), turn(30, 0, 0), (44., 30., -22.), rad=62)], Cam((-20, -190, 50), (0, 0, 8), 42), [sun((-.6, -.5, .6), 1.15)], 960, 540, amb=.1),
    draw([thing(ENGINE, (0, 0, 0), turn(-60, 0, 0), rad=27)], Cam((-6, -80, 12), (0, 0, 0), 42), [sun((.6, -.5, .6), 1.15)], 960, 540, amb=.1)]
save(WIP / 'yard_sheet.png', np.hstack(a)); print('yard', round(time.time() - t, 1))
