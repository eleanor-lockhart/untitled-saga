"""the tug of the film in several states, on one sheet"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ykit import *
import time
W, H = 640, 480; R_ = turn(0, 0, 0); at = np.zeros(3); base = np.zeros((H, W, 3), np.uint8) + (burin.SRGB[0] * 255).astype(np.uint8)
def pic(A, cam, P=None, sunp=.9, amb=.10, lp=.62):
    th = [tug(at, R_, A)] + ([figure(at, R_, P)] if P is not None else []); L = [sun((.5, -.6, .6), sunp), sun((-.8, -.3, .4), .3, -1), lamp_of(at, R_, A, lp, 12., 12, 24), *tank_lights(at, R_, A)]; return over(base, cam, th, L, amb=amb)
far = Cam((30, -44, 6), (1.5, 0, 0), 42); near = Cam((14., -8, 7.6), (4.2, .8, 5.0), 60); t = time.time()
P = props.stance(at=T.STAND, yaw=T.FACE, hr=(.30, .30, 1.05), lamp=1, look=(-10, -10)); Q = props.stance(at=T.STAND, yaw=T.FACE, hr=(.10, .52, 1.12), hl=(-.2, .4, .95), lean=22, hips=.06, lamp=1, look=(0, -35))
rows = [[pic(T.state(), far), pic(T.state(arm=2., load=0., tanks=(0, 0, 0)), far), pic(T.state(arm=0., load=0., lit=0., left=0., right=1., crew=0.), far), pic(T.state(hood=1., tanks=(1, 0, .5), right=0.), far)],
        [pic(T.state(load=0, lit=0., crew=0., pitch=-.1), near, P), pic(T.state(load=0, lit=.5, crew=0., pitch=-.1), near, Q), pic(T.state(load=0, lit=1., crew=0., pitch=-.1, hood=.5), near), pic(T.state(load=0, lit=1., crew=0., pitch=-.1, hood=.9), near)]]
save('tugx', np.vstack([np.hstack(r) for r in rows])); print(time.time() - t)
