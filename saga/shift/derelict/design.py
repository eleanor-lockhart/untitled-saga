"""The wreck by itself, before any shot: from a hand's breadth, from a hundred metres, from twenty kilometres. One model, the one the shots use (film.derelict).   uv run python saga/shift/derelict/design.py [w]  -> out/shift/wip/derelict/design_*.png"""
from film import *
W = int(sys.argv[1]) if len(sys.argv) > 1 else 1280; H = W * 9 // 16
for name, D, rim, cam, k in (('hand', .4, .45, View(-48., -34., -4., 35, (0., .16, 0.), .52, .52, .55), dict(lights=[lamp((-.50, .30, .42), .9, .75, only=2)], far=1.)),
                        ('hundred_metres', 110., .85, View(-4., -13., -2., 35, (0., 0., 1.), .667, .74, 110.), dict(far=1.)),
                        ('twenty_kilometres', 20000., .85, View(0., -12., -3., 35, (0., 0., 1.), .667, .72, 20000.), dict(far=1.))):
    im = press(derelict(D, W, rim=rim), cam, W, H, **k); print(save(WIP / f'derelict/design_{name}.png', im), f'black {(im.max(2) < 30).mean() * 100:.0f}%')
